import torch
from dataclasses import dataclass
from typing import Optional
import cupy as cp
from nvidia import nvcomp
from deepspeed.inference.quantization.utils import Quantizer, DeQuantizer

@dataclass
class EncodedChunk:
    payload: torch.Tensor       # 1D uint8 byte array
    actual_bytes: int
    anchor: Optional[torch.Tensor] = None

class Codec:
    def __init__(self, hidden_dim: int, chunk_tokens: int, num_layers: int):
        self.hidden_dim = hidden_dim
        self.chunk_tokens = chunk_tokens
        self.num_layers = num_layers

    def encode(self, chunk_to_compress: torch.Tensor, layer_idx: int, global_block_id: int) -> EncodedChunk:
        raise NotImplementedError
    
    def decode(self, compressed: torch.Tensor, anchor: Optional[torch.Tensor], layer_idx: int, global_block_id: int) -> torch.Tensor:
        raise NotImplementedError
    
    def reset(self):
        for attr in (
            "encode_prev_states",
            "decode_prev_states",
            "encode_quantized_states",
            "decode_quantized_states",
        ):
            state = getattr(self, attr, None)
            if isinstance(state, dict):
                state.clear()
    
def lz4_compress(int8_tensor: torch.Tensor) -> torch.Tensor:
    lz4_codec = nvcomp.Codec(algorithm="lz4", level=3)
    compressed_cp = lz4_codec.encode(cp.asarray(int8_tensor))
    compressed_pt = torch.from_dlpack(compressed_cp.to_dlpack()).clone()
    return compressed_pt.contiguous().view(torch.uint8).reshape(-1)

def lz4_decompress(compressed_tensor: torch.Tensor) -> torch.Tensor:
    lz4_codec = nvcomp.Codec(algorithm="lz4", level=3)
    decompressed_cp = lz4_codec.decode(cp.asarray(compressed_tensor))
    decompressed_pt = torch.from_dlpack(decompressed_cp.to_dlpack()).clone()
    return decompressed_pt.view(torch.int8)

def zstd_compress(int8_tensor: torch.Tensor) -> torch.Tensor:
    zstd_codec = nvcomp.Codec(algorithm="zstd", level=3)
    compressed_cp = zstd_codec.encode(cp.asarray(int8_tensor))
    compressed_pt = torch.from_dlpack(compressed_cp.to_dlpack()).clone()
    return compressed_pt.contiguous().view(torch.uint8).reshape(-1)

def zstd_decompress(compressed_tensor: torch.Tensor) -> torch.Tensor:
    zstd_codec = nvcomp.Codec(algorithm="zstd", level=3)
    decompressed_cp = zstd_codec.decode(cp.asarray(compressed_tensor))
    decompressed_pt = torch.from_dlpack(decompressed_cp.to_dlpack()).clone()
    return decompressed_pt.view(torch.int8)

"""
FP16 (Baseline)
"""
class FP16Codec(Codec):
    def encode(self, chunk_to_compress: torch.Tensor, layer_idx: int, global_block_id: int) -> EncodedChunk: 
        payload_1d = chunk_to_compress.contiguous().view(torch.uint8).reshape(-1)
        return EncodedChunk(payload=payload_1d, actual_bytes=payload_1d.numel())
    
    def decode(self, compressed: torch.Tensor, anchor: Optional[torch.Tensor], layer_idx: int, global_block_id: int) -> torch.Tensor:
        return compressed.contiguous().view(torch.float16).reshape(self.chunk_tokens, self.hidden_dim)

"""
INT8
"""
class Int8Codec(Codec):
    def encode(self, chunk_to_compress: torch.Tensor, layer_idx: int, global_block_id: int) -> EncodedChunk:
        # chunk_to_compress: [chunk_tokens, hidden_dim] fp16
        abs_max = chunk_to_compress.abs().amax(dim=1, keepdim=True)
        scale = (abs_max / 127.0).clamp(min=1e-5)
        quantized = torch.round(chunk_to_compress / scale).clamp(-128, 127).to(torch.int8)

        # Packing scale (FP16, 2 bytes) and quantized (INT8, 1 byte)
        scale_bytes = scale.contiguous().view(torch.uint8).reshape(-1)
        quantized_bytes = quantized.contiguous().view(torch.uint8).reshape(-1)
        
        payload = torch.cat([scale_bytes, quantized_bytes], dim=0)
        return EncodedChunk(payload=payload, actual_bytes=payload.numel())

    def decode(self, compressed: torch.Tensor, anchor: Optional[torch.Tensor], layer_idx: int, global_block_id: int) -> torch.Tensor:
        scale_bytes_len = self.chunk_tokens * 2 # FP16 occupies 2 bytes
        
        # Unpacking
        scale = compressed[:scale_bytes_len].contiguous().view(torch.float16).reshape(self.chunk_tokens, 1)
        quantized = compressed[scale_bytes_len:].contiguous().view(torch.int8).reshape(self.chunk_tokens, self.hidden_dim)
        
        # Dequantization
        dequantized = quantized.to(torch.float16) * scale
        return dequantized

"""
INT4
"""
class Int4Codec(Codec):
    def __init__(self, hidden_dim: int, chunk_tokens: int, num_layers: int):
        super().__init__(hidden_dim, chunk_tokens, num_layers)
        assert hidden_dim % 2 == 0, "hidden_dim must be even for INT4 packing"

    def encode(self, chunk_to_compress: torch.Tensor, layer_idx: int, global_block_id: int) -> EncodedChunk:
        abs_max = chunk_to_compress.abs().amax(dim=1, keepdim=True)
        scale = (abs_max / 7.0).clamp(min=1e-5)
        quantized = torch.round(chunk_to_compress / scale).clamp(-8, 7).to(torch.int8)

        high_4 = (quantized[:, :self.hidden_dim // 2].to(torch.uint8) & 0x0F) << 4
        low_4 = (quantized[:, self.hidden_dim // 2:].to(torch.uint8) & 0x0F)
        packed = high_4 | low_4

        scale_bytes = scale.contiguous().view(torch.uint8).reshape(-1)
        packed_bytes = packed.contiguous().view(torch.uint8).reshape(-1)
        payload = torch.cat([scale_bytes, packed_bytes], dim=0)
        return EncodedChunk(payload=payload, actual_bytes=payload.numel())

    def decode(self, compressed: torch.Tensor, anchor: Optional[torch.Tensor], layer_idx: int, global_block_id: int) -> torch.Tensor:
        scale_bytes_len = self.chunk_tokens * 2
        packed_bytes_len = self.chunk_tokens * (self.hidden_dim // 2)

        scale = compressed[:scale_bytes_len].contiguous().view(torch.float16).reshape(self.chunk_tokens, 1)
        packed = compressed[scale_bytes_len : scale_bytes_len + packed_bytes_len].contiguous().view(torch.uint8).reshape(self.chunk_tokens, self.hidden_dim // 2)

        high_unsigned = packed >> 4
        low_unsigned = packed & 0x0F
        high_signed = (high_unsigned.to(torch.int8) << 4) >> 4
        low_signed = (low_unsigned.to(torch.int8) << 4) >> 4

        quantized = torch.cat([high_signed, low_signed], dim=-1)
        return quantized.to(torch.float16) * scale
    
"""
Residual INT8
"""
class ResidualInt8Codec(Codec):
    def __init__(self, hidden_dim: int, chunk_tokens: int, num_layers: int):
        super().__init__(hidden_dim, chunk_tokens, num_layers)
        self.encode_prev_states = {}
        self.decode_prev_states = {}

    def encode(self, chunk_to_compress: torch.Tensor, layer_idx: int, global_block_id: int) -> EncodedChunk:
        state_key = int(global_block_id)
        if layer_idx == 0:
            self.encode_prev_states[state_key] = chunk_to_compress.clone()
            payload_1d = chunk_to_compress.contiguous().view(torch.uint8).reshape(-1)
            return EncodedChunk(payload=payload_1d, actual_bytes=payload_1d.numel())

        residual = chunk_to_compress - self.encode_prev_states[state_key]
        abs_max = residual.abs().amax(dim=1, keepdim=True)
        scale = (abs_max / 127.0).clamp(min=1e-5)
        quantized = torch.round(residual / scale).clamp(-128, 127).to(torch.int8)

        self.encode_prev_states[state_key] = chunk_to_compress.clone()

        scale_bytes = scale.contiguous().view(torch.uint8).reshape(-1)
        quantized_bytes = quantized.contiguous().view(torch.uint8).reshape(-1)
        payload = torch.cat([scale_bytes, quantized_bytes], dim=0)
        return EncodedChunk(payload=payload, actual_bytes=payload.numel())

    def decode(self, compressed: torch.Tensor, anchor: Optional[torch.Tensor], layer_idx: int, global_block_id: int) -> torch.Tensor:
        state_key = int(global_block_id)
        if layer_idx == 0:
            reconstructed = compressed.contiguous().view(torch.float16).reshape(self.chunk_tokens, self.hidden_dim)
            self.decode_prev_states[state_key] = reconstructed.clone()
            return reconstructed

        scale_bytes_len = self.chunk_tokens * 2
        scale = compressed[:scale_bytes_len].contiguous().view(torch.float16).reshape(self.chunk_tokens, 1)
        quantized = compressed[scale_bytes_len:].contiguous().view(torch.int8).reshape(self.chunk_tokens, self.hidden_dim)

        residual = quantized.to(torch.float16) * scale
        reconstructed = self.decode_prev_states[state_key] + residual
        self.decode_prev_states[state_key] = reconstructed.clone()
        return reconstructed
    
"""
Residual INT4
"""
class ResidualInt4Codec(Codec):
    def __init__(self, hidden_dim: int, chunk_tokens: int, num_layers: int):
        super().__init__(hidden_dim, chunk_tokens, num_layers)
        
        # Ensure hidden_dim is even because we need to pack two 4-bit halves into one 8-bit byte
        assert hidden_dim % 2 == 0, "hidden_dim must be even for INT4 packing"
        
        self.encode_prev_states = {}
        self.decode_prev_states = {}

    def encode(self, chunk_to_compress: torch.Tensor, layer_idx: int, global_block_id: int) -> EncodedChunk:
        """
        將 FP16 Tensor 轉為 INT4 Residual 並使用 Bit-packing 壓縮
        """
        state_key = int(global_block_id)

        # -----------------------------------------------------
        # Layer 0: Anchor Layer (不壓縮，存 FP16 當基準)
        # -----------------------------------------------------
        if layer_idx == 0:
            self.encode_prev_states[state_key] = chunk_to_compress.clone()
            payload_1d = chunk_to_compress.contiguous().view(torch.uint8).reshape(-1)
            
            return EncodedChunk(
                payload=payload_1d,
                actual_bytes=payload_1d.numel(),
                anchor=None
            )
        
        # -----------------------------------------------------
        # Layer > 0: Residual Layer
        # -----------------------------------------------------
        # 1. 算 Residual
        residual = chunk_to_compress - self.encode_prev_states[state_key]
        
        # 2. INT4 Quantization (-8 to 7)
        abs_max = residual.abs().amax(dim=1, keepdim=True)
        scale = (abs_max / 7.0).clamp(min=1e-5)
        quantized = torch.round(residual / scale).clamp(-8, 7).to(torch.int8)

        # 更新 prev_state 給下一層使用 (存原本真實的數值，避免量化誤差累積)
        self.encode_prev_states[state_key] = chunk_to_compress.clone()

        # 3. Bit-Packing (將左半部與右半部合併成 UINT8)
        half_dim = self.hidden_dim // 2
        high_4 = (quantized[:, :half_dim].to(torch.uint8) & 0x0F) << 4
        low_4 = (quantized[:, half_dim:].to(torch.uint8) & 0x0F)
        packed = high_4 | low_4

        # 4. 打包 Payload
        scale_bytes = scale.contiguous().view(torch.uint8).reshape(-1)
        packed_bytes = packed.contiguous().view(torch.uint8).reshape(-1)
        payload = torch.cat([scale_bytes, packed_bytes], dim=0)

        return EncodedChunk(payload=payload, actual_bytes=payload.numel())

    def decode(self, compressed: torch.Tensor, anchor: Optional[torch.Tensor], layer_idx: int, global_block_id: int) -> torch.Tensor:
        state_key = int(global_block_id)

        # -----------------------------------------------------
        # Layer 0: Anchor Layer (解回 FP16 基準)
        # -----------------------------------------------------
        if layer_idx == 0:
            reconstructed = compressed.contiguous().view(torch.float16).reshape(self.chunk_tokens, self.hidden_dim)
            self.decode_prev_states[state_key] = reconstructed.clone()
            return reconstructed

        # -----------------------------------------------------
        # Layer > 0: Residual Layer
        # -----------------------------------------------------
        scale_bytes_len = self.chunk_tokens * 2
        packed_bytes_len = self.chunk_tokens * (self.hidden_dim // 2)

        # 1. 解析 Scale 與 Packed INT4 資料
        scale = compressed[:scale_bytes_len].contiguous().view(torch.float16).reshape(self.chunk_tokens, 1)
        packed = compressed[scale_bytes_len : scale_bytes_len + packed_bytes_len].contiguous().view(torch.uint8).reshape(self.chunk_tokens, self.hidden_dim // 2)

        # 2. Bit-Unpacking & Sign Extension (轉回有符號的 INT8)
        high_unsigned = packed >> 4
        low_unsigned = packed & 0x0F
        
        # 利用 shift 技巧將最高位視為 sign bit 延伸
        high_signed = (high_unsigned.to(torch.int8) << 4) >> 4
        low_signed = (low_unsigned.to(torch.int8) << 4) >> 4
        
        # 將左右兩半接回來
        quantized = torch.cat([high_signed, low_signed], dim=-1)

        # 3. Dequantization
        residual = quantized.to(torch.float16) * scale

        # 4. 加上前一層的基準值
        reconstructed = self.decode_prev_states[state_key] + residual
        
        # 更新狀態字典
        self.decode_prev_states[state_key] = reconstructed.clone()

        return reconstructed
    
"""
Residual INT8 Zstd
"""
class ResidualInt8ZstdCodec(ResidualInt8Codec):
    """繼承 ResidualInt8，只在 Payload 打包前套用 ZSTD"""
    def encode(self, chunk_to_compress: torch.Tensor, layer_idx: int, global_block_id: int) -> EncodedChunk:
        state_key = int(global_block_id)
        if layer_idx == 0:
            self.encode_prev_states[state_key] = chunk_to_compress.clone()
            payload_1d = chunk_to_compress.contiguous().view(torch.uint8).reshape(-1)
            return EncodedChunk(payload=payload_1d, actual_bytes=payload_1d.numel())

        residual = chunk_to_compress - self.encode_prev_states[state_key]
        abs_max = residual.abs().amax(dim=1, keepdim=True)
        scale = (abs_max / 127.0).clamp(min=1e-5)
        quantized = torch.round(residual / scale).clamp(-128, 127).to(torch.int8)

        self.encode_prev_states[state_key] = chunk_to_compress.clone()

        scale_bytes = scale.contiguous().view(torch.uint8).reshape(-1)
        zstd_payload = zstd_compress(quantized)
        payload = torch.cat([scale_bytes, zstd_payload], dim=0)
        return EncodedChunk(payload=payload, actual_bytes=payload.numel())

    def decode(self, compressed: torch.Tensor, anchor: Optional[torch.Tensor], layer_idx: int, global_block_id: int) -> torch.Tensor:
        state_key = int(global_block_id)
        if layer_idx == 0:
            reconstructed = compressed.contiguous().view(torch.float16).reshape(self.chunk_tokens, self.hidden_dim)
            self.decode_prev_states[state_key] = reconstructed.clone()
            return reconstructed

        scale_bytes_len = self.chunk_tokens * 2
        scale = compressed[:scale_bytes_len].contiguous().view(torch.float16).reshape(self.chunk_tokens, 1)
        
        # Decompress ZSTD
        zstd_payload = compressed[scale_bytes_len:]
        quantized = zstd_decompress(zstd_payload).reshape(self.chunk_tokens, self.hidden_dim)

        residual = quantized.to(torch.float16) * scale
        reconstructed = self.decode_prev_states[state_key] + residual
        self.decode_prev_states[state_key] = reconstructed.clone()
        return reconstructed
    
"""
Residual INT8 LZ4
"""
class ResidualInt8LZ4Codec(Codec):
    def __init__(self, hidden_dim: int, chunk_tokens: int, num_layers: int):
        super().__init__(hidden_dim, chunk_tokens, num_layers)
        
        # 狀態字典：儲存上一層的基準值
        self.encode_prev_states = {}
        self.decode_prev_states = {}

    def encode(self, chunk_to_compress: torch.Tensor, layer_idx: int, global_block_id: int) -> EncodedChunk:
        state_key = int(global_block_id)

        # -----------------------------------------------------
        # Layer 0: Anchor Layer (存 FP16 當基準)
        # -----------------------------------------------------
        if layer_idx == 0:
            self.encode_prev_states[state_key] = chunk_to_compress.clone()
            payload_1d = chunk_to_compress.contiguous().view(torch.uint8).reshape(-1)
            
            return EncodedChunk(
                payload=payload_1d, 
                actual_bytes=payload_1d.numel(), 
                anchor=None
            )

        # -----------------------------------------------------
        # Layer > 0: Residual -> INT8 Quantize -> LZ4 Compress
        # -----------------------------------------------------
        # 1. 算 Residual
        residual = chunk_to_compress - self.encode_prev_states[state_key]
        
        # 2. 量化為 INT8
        abs_max = residual.abs().amax(dim=1, keepdim=True)
        scale = (abs_max / 127.0).clamp(min=1e-5)
        quantized = torch.round(residual / scale).clamp(-128, 127).to(torch.int8)

        # 刷新 prev_state 供下一層使用
        self.encode_prev_states[state_key] = chunk_to_compress.clone()

        # 3. 使用 NVCOMP 進行 LZ4 硬體壓縮
        lz4_payload = lz4_compress(quantized)

        # 4. 拼接 Scale 與 LZ4 Payload
        scale_bytes = scale.contiguous().view(torch.uint8).reshape(-1)
        payload = torch.cat([scale_bytes, lz4_payload], dim=0)
        
        return EncodedChunk(payload=payload, actual_bytes=payload.numel())

    def decode(self, compressed: torch.Tensor, anchor: Optional[torch.Tensor], layer_idx: int, global_block_id: int) -> torch.Tensor:
        state_key = int(global_block_id)

        # -----------------------------------------------------
        # Layer 0: Anchor Layer (解回 FP16)
        # -----------------------------------------------------
        if layer_idx == 0:
            reconstructed = compressed.contiguous().view(torch.float16).reshape(self.chunk_tokens, self.hidden_dim)
            self.decode_prev_states[state_key] = reconstructed.clone()
            return reconstructed

        # -----------------------------------------------------
        # Layer > 0: LZ4 Decompress -> Dequantize -> Add Residual
        # -----------------------------------------------------
        scale_bytes_len = self.chunk_tokens * 2
        
        # 1. 取出 Scale
        scale = compressed[:scale_bytes_len].contiguous().view(torch.float16).reshape(self.chunk_tokens, 1)
        
        # 2. 取出並解壓縮 LZ4 Payload
        lz4_payload = compressed[scale_bytes_len:]
        decompressed_lz4_1d = lz4_decompress(lz4_payload)
        quantized = decompressed_lz4_1d.reshape(self.chunk_tokens, self.hidden_dim)

        # 3. 反量化 (Dequantize)
        residual = quantized.to(torch.float16) * scale
        
        # 4. 加上上一層的基準值重建矩陣
        reconstructed = self.decode_prev_states[state_key] + residual
        
        # 刷新狀態
        self.decode_prev_states[state_key] = reconstructed.clone()
        
        return reconstructed
    
"""
Residual INT8 XOR ZSTD
"""
class ResidualInt8XORZstdCodec(Codec):
    def __init__(self, hidden_dim: int, chunk_tokens: int, num_layers: int):
        super().__init__(hidden_dim, chunk_tokens, num_layers)
        
        # Encoder 狀態字典 (儲存 FP16 基準 與 INT8 量化基準)
        self.encode_prev_states = {}
        self.encode_quantized_states = {}
        
        # Decoder 狀態字典
        self.decode_prev_states = {}
        self.decode_quantized_states = {}

    def encode(self, chunk_to_compress: torch.Tensor, layer_idx: int, global_block_id: int) -> EncodedChunk:
        state_key = int(global_block_id)

        # -----------------------------------------------------
        # Layer 0: Anchor Layer (存 FP16 基準，並初始化全 0 的 INT8 矩陣)
        # -----------------------------------------------------
        if layer_idx == 0:
            self.encode_prev_states[state_key] = chunk_to_compress.clone()
            self.encode_quantized_states[state_key] = torch.zeros(
                self.chunk_tokens, self.hidden_dim, 
                dtype=torch.int8, device=chunk_to_compress.device
            )
            
            payload_1d = chunk_to_compress.contiguous().view(torch.uint8).reshape(-1)
            return EncodedChunk(payload=payload_1d, actual_bytes=payload_1d.numel(), anchor=None)

        # -----------------------------------------------------
        # Layer > 0: Residual -> Quantize -> XOR -> ZSTD
        # -----------------------------------------------------
        # 1. 算 Residual
        residual = chunk_to_compress - self.encode_prev_states[state_key]
        
        # 2. 量化為 INT8
        abs_max = residual.abs().amax(dim=1, keepdim=True)
        scale = (abs_max / 127.0).clamp(min=1e-5)
        quantized = torch.round(residual / scale).clamp(-128, 127).to(torch.int8)

        # 3. XOR 神技：與上一層的量化結果進行位元互斥或 (製造大量 0)
        xor_quantized = torch.bitwise_xor(quantized, self.encode_quantized_states[state_key])

        # 更新狀態 (供下一層使用)
        self.encode_prev_states[state_key] = chunk_to_compress.clone()
        self.encode_quantized_states[state_key] = quantized.clone()

        # 4. ZSTD 壓縮 (ZSTD 對連續的 0 壓縮率極高)
        zstd_payload = zstd_compress(xor_quantized)

        # 5. 拼接 Scale 與 ZSTD Payload
        scale_bytes = scale.contiguous().view(torch.uint8).reshape(-1)
        payload = torch.cat([scale_bytes, zstd_payload], dim=0)

        return EncodedChunk(payload=payload, actual_bytes=payload.numel())

    def decode(self, compressed: torch.Tensor, anchor: Optional[torch.Tensor], layer_idx: int, global_block_id: int) -> torch.Tensor:
        state_key = int(global_block_id)

        # -----------------------------------------------------
        # Layer 0: Anchor Layer (解回 FP16 基準)
        # -----------------------------------------------------
        if layer_idx == 0:
            reconstructed = compressed.contiguous().view(torch.float16).reshape(self.chunk_tokens, self.hidden_dim)
            self.decode_prev_states[state_key] = reconstructed.clone()
            self.decode_quantized_states[state_key] = torch.zeros(
                self.chunk_tokens, self.hidden_dim, 
                dtype=torch.int8, device=compressed.device
            )
            return reconstructed

        # -----------------------------------------------------
        # Layer > 0: ZSTD Decompress -> XOR Undo -> Dequantize -> Add
        # -----------------------------------------------------
        scale_bytes_len = self.chunk_tokens * 2
        
        # 1. 取出 Scale
        scale = compressed[:scale_bytes_len].contiguous().view(torch.float16).reshape(self.chunk_tokens, 1)
        
        # 2. ZSTD 解壓縮
        zstd_payload = compressed[scale_bytes_len:]
        decompressed_zstd_1d = zstd_decompress(zstd_payload)
        xor_quantized = decompressed_zstd_1d.reshape(self.chunk_tokens, self.hidden_dim)

        # 3. 反轉 XOR (再度與上一層的 quantized XOR，就會還原本層的 quantized 值)
        quantized = torch.bitwise_xor(xor_quantized, self.decode_quantized_states[state_key])

        # 4. 反量化 (Dequantize)
        residual = quantized.to(torch.float16) * scale
        
        # 5. 加上上一層基準值
        reconstructed = self.decode_prev_states[state_key] + residual
        
        # 刷新狀態
        self.decode_prev_states[state_key] = reconstructed.clone()
        self.decode_quantized_states[state_key] = quantized.clone()
        
        return reconstructed

"""
DeepSpeed original INT8
"""
class DSInt8Codec(Codec):
    def __init__(self, hidden_dim: int, chunk_tokens: int, num_layers: int):
        super().__init__(hidden_dim, chunk_tokens, num_layers)
        self.quant_config = {
            'num_bits': 8,
            'group_size': self.hidden_dim, 
            'group_dim': 1,
            'symmetric': False
        }
        self.quantizer = Quantizer(self.quant_config)
        self.dequantizer = DeQuantizer(self.quant_config, dtype=torch.float16)

    def encode(self, chunk_to_compress: torch.Tensor, layer_idx: int, global_block_id: int) -> EncodedChunk:
        quantized, scale, quant_min = self.quantizer.quantize(chunk_to_compress)

        scale_bytes = scale.contiguous().view(torch.uint8).reshape(-1)
        min_bytes = quant_min.contiguous().view(torch.uint8).reshape(-1)
        quantized_bytes = quantized.contiguous().view(torch.uint8).reshape(-1)

        payload = torch.cat([scale_bytes, min_bytes, quantized_bytes], dim=0)
        return EncodedChunk(payload=payload, actual_bytes=payload.numel())

    def decode(self, compressed: torch.Tensor, anchor: Optional[torch.Tensor], layer_idx: int, global_block_id: int) -> torch.Tensor:
        num_groups = self.hidden_dim // self.quant_config['group_size']
        scale_bytes_len = self.chunk_tokens * num_groups * 2 
        min_bytes_len = self.chunk_tokens * num_groups * 2

        p_scale = scale_bytes_len
        p_min = p_scale + min_bytes_len

        scale = compressed[:p_scale].contiguous().view(torch.float16).reshape(self.chunk_tokens, num_groups)
        quant_min = compressed[p_scale:p_min].contiguous().view(torch.float16).reshape(self.chunk_tokens, num_groups)
        quantized = compressed[p_min:].contiguous().reshape(self.chunk_tokens, self.hidden_dim)

        return self.dequantizer.dequantize(quantized, scale, quant_min)
    
"""
DeepSpeed original INT4
"""
class DSInt4Codec(Codec):
    def __init__(self, hidden_dim: int, chunk_tokens: int, num_layers: int):
        super().__init__(hidden_dim, chunk_tokens, num_layers)
        self.quant_config = {
            'num_bits': 4,              
            'group_size': 128,         
            'group_dim': 1,              
            'symmetric': False           
        }
        self.quantizer = Quantizer(self.quant_config)
        self.dequantizer = DeQuantizer(self.quant_config, dtype=torch.float16)

    def encode(self, chunk_to_compress: torch.Tensor, layer_idx: int, global_block_id: int) -> EncodedChunk:
        quantized, scale, quant_min = self.quantizer.quantize(chunk_to_compress)

        scale_bytes = scale.contiguous().view(torch.uint8).reshape(-1)
        min_bytes = quant_min.contiguous().view(torch.uint8).reshape(-1)
        quantized_bytes = quantized.contiguous().view(torch.uint8).reshape(-1)

        payload = torch.cat([scale_bytes, min_bytes, quantized_bytes], dim=0)
        return EncodedChunk(payload=payload, actual_bytes=payload.numel())

    def decode(self, compressed: torch.Tensor, anchor: Optional[torch.Tensor], layer_idx: int, global_block_id: int) -> torch.Tensor:
        num_groups = self.hidden_dim // self.quant_config['group_size']
        scale_bytes_len = self.chunk_tokens * num_groups * 2 
        min_bytes_len = self.chunk_tokens * num_groups * 2

        p_scale = scale_bytes_len
        p_min = p_scale + min_bytes_len

        scale = compressed[:p_scale].contiguous().view(torch.float16).reshape(self.chunk_tokens, num_groups)
        quant_min = compressed[p_scale:p_min].contiguous().view(torch.float16).reshape(self.chunk_tokens, num_groups)
        
        quantized_dim = self.hidden_dim // 2
        quantized = compressed[p_min:].contiguous().reshape(self.chunk_tokens, quantized_dim)

        return self.dequantizer.dequantize(quantized, scale, quant_min)
    
"""
DeepSpeed original Residual INT8
"""
class DSResidualInt8Codec(Codec):
    def __init__(self, hidden_dim: int, chunk_tokens: int, num_layers: int):
        super().__init__(hidden_dim, chunk_tokens, num_layers)
        self.quant_config = {
            'num_bits': 8,             
            'group_size': self.hidden_dim,  
            'group_dim': 1,            
            'symmetric': False        
        }
        self.quantizer = Quantizer(self.quant_config)
        self.dequantizer = DeQuantizer(self.quant_config, dtype=torch.float16)

        self.encode_prev_states = {}
        self.decode_prev_states = {}

    def encode(self, chunk_to_compress: torch.Tensor, layer_idx: int, global_block_id: int) -> EncodedChunk:
        state_key = int(global_block_id)
        if layer_idx == 0:
            self.encode_prev_states[state_key] = chunk_to_compress.clone()
            payload_1d = chunk_to_compress.contiguous().view(torch.uint8).reshape(-1)
            return EncodedChunk(payload=payload_1d, actual_bytes=payload_1d.numel())

        residual = chunk_to_compress - self.encode_prev_states[state_key]
        quantized, scale, quant_min = self.quantizer.quantize(residual)
        self.encode_prev_states[state_key] = chunk_to_compress.clone()

        scale_bytes = scale.contiguous().view(torch.uint8).reshape(-1)
        min_bytes = quant_min.contiguous().view(torch.uint8).reshape(-1)
        quantized_bytes = quantized.contiguous().view(torch.uint8).reshape(-1)

        payload = torch.cat([scale_bytes, min_bytes, quantized_bytes], dim=0)
        return EncodedChunk(payload=payload, actual_bytes=payload.numel())

    def decode(self, compressed: torch.Tensor, anchor: Optional[torch.Tensor], layer_idx: int, global_block_id: int) -> torch.Tensor:
        state_key = int(global_block_id)
        if layer_idx == 0:
            reconstructed = compressed.contiguous().view(torch.float16).reshape(self.chunk_tokens, self.hidden_dim)
            self.decode_prev_states[state_key] = reconstructed.clone()
            return reconstructed

        num_groups = self.hidden_dim // self.quant_config['group_size']
        scale_bytes_len = self.chunk_tokens * num_groups * 2 
        min_bytes_len = self.chunk_tokens * num_groups * 2

        p_scale = scale_bytes_len
        p_min = p_scale + min_bytes_len

        scale = compressed[:p_scale].contiguous().view(torch.float16).reshape(self.chunk_tokens, num_groups)
        quant_min = compressed[p_scale:p_min].contiguous().view(torch.float16).reshape(self.chunk_tokens, num_groups)
        quantized = compressed[p_min:].contiguous().reshape(self.chunk_tokens, self.hidden_dim)

        residual = self.dequantizer.dequantize(quantized, scale, quant_min)
        reconstructed = self.decode_prev_states[state_key] + residual
        self.decode_prev_states[state_key] = reconstructed.clone()

        return reconstructed
    
"""
DeepSpeed original Residual INT4
"""
class DSResidualInt4Codec(Codec):
    def __init__(self, hidden_dim: int, chunk_tokens: int, num_layers: int):
        super().__init__(hidden_dim, chunk_tokens, num_layers)
        self.quant_config = {
            'num_bits': 4,             
            'group_size': 128,          
            'group_dim': 1,            
            'symmetric': False        
        }
        self.quantizer = Quantizer(self.quant_config)
        self.dequantizer = DeQuantizer(self.quant_config, dtype=torch.float16)

        self.encode_prev_states = {}
        self.decode_prev_states = {}

    def encode(self, chunk_to_compress: torch.Tensor, layer_idx: int, global_block_id: int) -> EncodedChunk:
        state_key = int(global_block_id)
        if layer_idx == 0:
            self.encode_prev_states[state_key] = chunk_to_compress.clone()
            payload_1d = chunk_to_compress.contiguous().view(torch.uint8).reshape(-1)
            return EncodedChunk(payload=payload_1d, actual_bytes=payload_1d.numel())

        residual = chunk_to_compress - self.encode_prev_states[state_key]
        quantized, scale, quant_min = self.quantizer.quantize(residual)
        self.encode_prev_states[state_key] = chunk_to_compress.clone()

        scale_bytes = scale.contiguous().view(torch.uint8).reshape(-1)
        min_bytes = quant_min.contiguous().view(torch.uint8).reshape(-1)
        quantized_bytes = quantized.contiguous().view(torch.uint8).reshape(-1)

        payload = torch.cat([scale_bytes, min_bytes, quantized_bytes], dim=0)
        return EncodedChunk(payload=payload, actual_bytes=payload.numel())

    def decode(self, compressed: torch.Tensor, anchor: Optional[torch.Tensor], layer_idx: int, global_block_id: int) -> torch.Tensor:
        state_key = int(global_block_id)
        if layer_idx == 0:
            reconstructed = compressed.contiguous().view(torch.float16).reshape(self.chunk_tokens, self.hidden_dim)
            self.decode_prev_states[state_key] = reconstructed.clone()
            return reconstructed

        num_groups = self.hidden_dim // self.quant_config['group_size']
        scale_bytes_len = self.chunk_tokens * num_groups * 2 
        min_bytes_len = self.chunk_tokens * num_groups * 2

        p_scale = scale_bytes_len
        p_min = p_scale + min_bytes_len

        scale = compressed[:p_scale].contiguous().view(torch.float16).reshape(self.chunk_tokens, num_groups)
        quant_min = compressed[p_scale:p_min].contiguous().view(torch.float16).reshape(self.chunk_tokens, num_groups)
        
        quantized_dim = self.hidden_dim // 2
        quantized = compressed[p_min:].contiguous().reshape(self.chunk_tokens, quantized_dim)

        residual = self.dequantizer.dequantize(quantized, scale, quant_min)
        reconstructed = self.decode_prev_states[state_key] + residual
        self.decode_prev_states[state_key] = reconstructed.clone()

        return reconstructed
    
"""
DeepSpeed original Outlier INT4
"""
class DSOutlierInt4Codec(Codec):
    def __init__(self, hidden_dim: int, chunk_tokens: int, num_layers: int, outlier_k: int = 32):
        super().__init__(hidden_dim, chunk_tokens, num_layers)
        self.outlier_k = outlier_k
        self.quant_config = {
            'num_bits': 4,              
            'group_size': 128,         
            'group_dim': 1,              
            'symmetric': False           
        }
        self.quantizer = Quantizer(self.quant_config)
        self.dequantizer = DeQuantizer(self.quant_config, dtype=torch.float16)

    def encode(self, chunk_to_compress: torch.Tensor, layer_idx: int, global_block_id: int) -> EncodedChunk:
        # 1. 抓出 Outlier
        abs_vals = chunk_to_compress.abs()
        _, outlier_indices = torch.topk(abs_vals, self.outlier_k, dim=1)
        outlier_vals = torch.gather(chunk_to_compress, 1, outlier_indices)

        # 2. 將 Outlier 的位置設為 0
        chunk_zeroed = chunk_to_compress.clone()
        chunk_zeroed.scatter_(1, outlier_indices, 0.0)

        # 3. 剩餘部分做 DeepSpeed INT4 量化
        quantized, scale, quant_min = self.quantizer.quantize(chunk_zeroed)

        # 4. 序列化打包
        scale_bytes = scale.contiguous().view(torch.uint8).reshape(-1)
        min_bytes = quant_min.contiguous().view(torch.uint8).reshape(-1)
        idx_bytes = outlier_indices.to(torch.int16).contiguous().view(torch.uint8).reshape(-1)
        val_bytes = outlier_vals.contiguous().view(torch.uint8).reshape(-1)
        quantized_bytes = quantized.contiguous().view(torch.uint8).reshape(-1)

        payload = torch.cat([scale_bytes, min_bytes, idx_bytes, val_bytes, quantized_bytes], dim=0)
        return EncodedChunk(payload=payload, actual_bytes=payload.numel())

    def decode(self, compressed: torch.Tensor, anchor: Optional[torch.Tensor], layer_idx: int, global_block_id: int) -> torch.Tensor:
        num_groups = self.hidden_dim // self.quant_config['group_size']
        scale_bytes_len = self.chunk_tokens * num_groups * 2
        min_bytes_len = self.chunk_tokens * num_groups * 2
        idx_bytes_len = self.chunk_tokens * self.outlier_k * 2  # INT16 = 2 bytes
        val_bytes_len = self.chunk_tokens * self.outlier_k * 2  # FP16 = 2 bytes

        # 標定切點
        p_scale = scale_bytes_len
        p_min = p_scale + min_bytes_len
        p_idx = p_min + idx_bytes_len
        p_val = p_idx + val_bytes_len

        scale = compressed[:p_scale].contiguous().view(torch.float16).reshape(self.chunk_tokens, num_groups)
        quant_min = compressed[p_scale:p_min].contiguous().view(torch.float16).reshape(self.chunk_tokens, num_groups)
        outlier_indices = compressed[p_min:p_idx].contiguous().view(torch.int16).reshape(self.chunk_tokens, self.outlier_k)
        outlier_vals = compressed[p_idx:p_val].contiguous().view(torch.float16).reshape(self.chunk_tokens, self.outlier_k)
        
        quantized_dim = self.hidden_dim // 2
        quantized = compressed[p_val:].contiguous().reshape(self.chunk_tokens, quantized_dim)

        # 1. Dequantize 主體
        dequantized = self.dequantizer.dequantize(quantized, scale, quant_min)

        # 2. 補回 Outliers
        dequantized.scatter_(1, outlier_indices.to(torch.int64), outlier_vals)
        
        return dequantized
    
"""
DeepSpeed Original Residual Outlier INT4
"""
import torch
from typing import Optional
from deepspeed.inference.quantization.utils import Quantizer, DeQuantizer

class DSResidualOutlierInt4Codec(Codec):
    def __init__(self, hidden_dim: int, chunk_tokens: int, num_layers: int, outlier_k: int = 32):
        super().__init__(hidden_dim, chunk_tokens, num_layers)
        
        self.outlier_k = outlier_k
        self.quant_config = {
            'num_bits': 4,              
            'group_size': 128,         
            'group_dim': 1,              
            'symmetric': False           
        }
        
        self.quantizer = Quantizer(self.quant_config)
        self.dequantizer = DeQuantizer(self.quant_config, dtype=torch.float16)

        self.encode_prev_states = {}
        self.decode_prev_states = {}

    def encode(self, chunk_to_compress: torch.Tensor, layer_idx: int, global_block_id: int) -> EncodedChunk:
        state_key = int(global_block_id)
        
        if layer_idx == 0:
            self.encode_prev_states[state_key] = chunk_to_compress.clone()
            payload_1d = chunk_to_compress.contiguous().view(torch.uint8).reshape(-1)
            return EncodedChunk(payload=payload_1d, actual_bytes=payload_1d.numel())

        # 1. 算殘差
        residual = chunk_to_compress - self.encode_prev_states[state_key]
        
        # 2. 抓出 Outlier (離群值)
        abs_vals = residual.abs()
        _, outlier_indices = torch.topk(abs_vals, self.outlier_k, dim=1)
        outlier_vals = torch.gather(residual, 1, outlier_indices)

        # 3. 將 Outlier 挖空為 0
        residual_zeroed = residual.clone()
        residual_zeroed.scatter_(1, outlier_indices, 0.0)

        # 4. 針對挖空後的資料進行 DeepSpeed INT4 量化
        quantized, scale, quant_min = self.quantizer.quantize(residual_zeroed)
        self.encode_prev_states[state_key] = chunk_to_compress.clone()

        # 5. 打包序列化
        scale_bytes = scale.contiguous().view(torch.uint8).reshape(-1)
        min_bytes = quant_min.contiguous().view(torch.uint8).reshape(-1)
        idx_bytes = outlier_indices.to(torch.int16).contiguous().view(torch.uint8).reshape(-1)
        val_bytes = outlier_vals.contiguous().view(torch.uint8).reshape(-1)
        quantized_bytes = quantized.contiguous().view(torch.uint8).reshape(-1)

        payload = torch.cat([scale_bytes, min_bytes, idx_bytes, val_bytes, quantized_bytes], dim=0)
        return EncodedChunk(payload=payload, actual_bytes=payload.numel())

    def decode(self, compressed: torch.Tensor, anchor: Optional[torch.Tensor], layer_idx: int, global_block_id: int) -> torch.Tensor:
        state_key = int(global_block_id)
        
        if layer_idx == 0:
            reconstructed = compressed.contiguous().view(torch.float16).reshape(self.chunk_tokens, self.hidden_dim)
            self.decode_prev_states[state_key] = reconstructed.clone()
            return reconstructed

        num_groups = self.hidden_dim // self.quant_config['group_size']
        scale_bytes_len = self.chunk_tokens * num_groups * 2
        min_bytes_len = self.chunk_tokens * num_groups * 2
        idx_bytes_len = self.chunk_tokens * self.outlier_k * 2  # INT16 (2 bytes)
        val_bytes_len = self.chunk_tokens * self.outlier_k * 2  # FP16 (2 bytes)

        p_scale = scale_bytes_len
        p_min = p_scale + min_bytes_len
        p_idx = p_min + idx_bytes_len
        p_val = p_idx + val_bytes_len

        scale = compressed[:p_scale].contiguous().view(torch.float16).reshape(self.chunk_tokens, num_groups)
        quant_min = compressed[p_scale:p_min].contiguous().view(torch.float16).reshape(self.chunk_tokens, num_groups)
        
        outlier_indices = compressed[p_min:p_idx].contiguous().view(torch.int16).reshape(self.chunk_tokens, self.outlier_k)
        outlier_vals = compressed[p_idx:p_val].contiguous().view(torch.float16).reshape(self.chunk_tokens, self.outlier_k)
        
        quantized_dim = self.hidden_dim // 2
        quantized = compressed[p_val:].contiguous().reshape(self.chunk_tokens, quantized_dim)

        # 1. DeepSpeed 反量化
        residual = self.dequantizer.dequantize(quantized, scale, quant_min)
        
        # 2. 補回 Outlier (離群值)
        residual.scatter_(1, outlier_indices.to(torch.int64), outlier_vals)

        # 3. 加上上一層的基準值
        reconstructed = self.decode_prev_states[state_key] + residual
        self.decode_prev_states[state_key] = reconstructed.clone()

        return reconstructed
    
"""
Deepspeed Original Residual INT8 LZ4
"""
class DSResidualInt8LZ4Codec(Codec):
    def __init__(self, hidden_dim: int, chunk_tokens: int, num_layers: int):
        super().__init__(hidden_dim, chunk_tokens, num_layers)
        
        self.quant_config = {
            'num_bits': 8,             
            'group_size': self.hidden_dim,  
            'group_dim': 1,            
            'symmetric': False        
        }
        
        self.quantizer = Quantizer(self.quant_config)
        self.dequantizer = DeQuantizer(self.quant_config, dtype=torch.float16)

        self.encode_prev_states = {}
        self.decode_prev_states = {}

    def encode(self, chunk_to_compress: torch.Tensor, layer_idx: int, global_block_id: int) -> EncodedChunk:
        state_key = int(global_block_id)
        
        if layer_idx == 0:
            self.encode_prev_states[state_key] = chunk_to_compress.clone()
            payload_1d = chunk_to_compress.contiguous().view(torch.uint8).reshape(-1)
            return EncodedChunk(payload=payload_1d, actual_bytes=payload_1d.numel())

        # 1. 計算殘差 (Residual)
        residual = chunk_to_compress - self.encode_prev_states[state_key]
        
        # 2. DeepSpeed INT8 量化
        quantized, scale, quant_min = self.quantizer.quantize(residual)
        self.encode_prev_states[state_key] = chunk_to_compress.clone()

        # 3. LZ4 壓縮 Quantized INT8
        lz4_payload = lz4_compress(quantized)

        scale_bytes = scale.contiguous().view(torch.uint8).reshape(-1)
        min_bytes = quant_min.contiguous().view(torch.uint8).reshape(-1)

        # 打包: Scale + Min + LZ4 Payload
        payload = torch.cat([scale_bytes, min_bytes, lz4_payload], dim=0)
        return EncodedChunk(payload=payload, actual_bytes=payload.numel())

    def decode(self, compressed: torch.Tensor, anchor: Optional[torch.Tensor], layer_idx: int, global_block_id: int) -> torch.Tensor:
        state_key = int(global_block_id)
        
        if layer_idx == 0:
            reconstructed = compressed.contiguous().view(torch.float16).reshape(self.chunk_tokens, self.hidden_dim)
            self.decode_prev_states[state_key] = reconstructed.clone()
            return reconstructed

        num_groups = self.hidden_dim // self.quant_config['group_size']
        scale_bytes_len = self.chunk_tokens * num_groups * 2 
        min_bytes_len = self.chunk_tokens * num_groups * 2

        p_scale = scale_bytes_len
        p_min = p_scale + min_bytes_len

        scale = compressed[:p_scale].contiguous().view(torch.float16).reshape(self.chunk_tokens, num_groups)
        quant_min = compressed[p_scale:p_min].contiguous().view(torch.float16).reshape(self.chunk_tokens, num_groups)
        
        # 1. 解壓 LZ4
        lz4_payload = compressed[p_min:]
        decompressed_q_1d = lz4_decompress(lz4_payload)
        quantized = decompressed_q_1d.reshape(self.chunk_tokens, self.hidden_dim)

        # 2. DeepSpeed 反量化
        residual = self.dequantizer.dequantize(quantized, scale, quant_min)
        
        # 3. 加上上一層的基準值
        reconstructed = self.decode_prev_states[state_key] + residual
        self.decode_prev_states[state_key] = reconstructed.clone()

        return reconstructed
    
"""
DeepSpeed Original Residual INT8 + ZSTD Codec
"""
class DSResidualInt8ZstdCodec(Codec):
    def __init__(self, hidden_dim: int, chunk_tokens: int, num_layers: int):
        super().__init__(hidden_dim, chunk_tokens, num_layers)
        
        self.quant_config = {
            'num_bits': 8,             
            'group_size': self.hidden_dim,  
            'group_dim': 1,            
            'symmetric': False        
        }
        self.quantizer = Quantizer(self.quant_config)
        self.dequantizer = DeQuantizer(self.quant_config, dtype=torch.float16)

        self.encode_prev_states = {}
        self.decode_prev_states = {}

    def encode(self, chunk_to_compress: torch.Tensor, layer_idx: int, global_block_id: int) -> EncodedChunk:
        state_key = int(global_block_id)
        
        if layer_idx == 0:
            self.encode_prev_states[state_key] = chunk_to_compress.clone()
            payload_1d = chunk_to_compress.contiguous().view(torch.uint8).reshape(-1)
            return EncodedChunk(payload=payload_1d, actual_bytes=payload_1d.numel())

        # 1. 算殘差
        residual = chunk_to_compress - self.encode_prev_states[state_key]
        
        # 2. DeepSpeed INT8 量化
        quantized, scale, quant_min = self.quantizer.quantize(residual)
        self.encode_prev_states[state_key] = chunk_to_compress.clone()

        # 3. ZSTD 壓縮 Quantized INT8
        zstd_payload = zstd_compress(quantized)

        # 4. 序列化打包
        scale_bytes = scale.contiguous().view(torch.uint8).reshape(-1)
        min_bytes = quant_min.contiguous().view(torch.uint8).reshape(-1)
        payload = torch.cat([scale_bytes, min_bytes, zstd_payload], dim=0)
        
        return EncodedChunk(payload=payload, actual_bytes=payload.numel())

    def decode(self, compressed: torch.Tensor, anchor: Optional[torch.Tensor], layer_idx: int, global_block_id: int) -> torch.Tensor:
        state_key = int(global_block_id)
        
        if layer_idx == 0:
            reconstructed = compressed.contiguous().view(torch.float16).reshape(self.chunk_tokens, self.hidden_dim)
            self.decode_prev_states[state_key] = reconstructed.clone()
            return reconstructed

        num_groups = self.hidden_dim // self.quant_config['group_size']
        scale_bytes_len = self.chunk_tokens * num_groups * 2 
        min_bytes_len = self.chunk_tokens * num_groups * 2

        p_scale = scale_bytes_len
        p_min = p_scale + min_bytes_len

        scale = compressed[:p_scale].contiguous().view(torch.float16).reshape(self.chunk_tokens, num_groups)
        quant_min = compressed[p_scale:p_min].contiguous().view(torch.float16).reshape(self.chunk_tokens, num_groups)
        
        # 1. ZSTD 解壓縮
        zstd_payload = compressed[p_min:]
        decompressed_q_1d = zstd_decompress(zstd_payload)
        quantized = decompressed_q_1d.reshape(self.chunk_tokens, self.hidden_dim)

        # 2. DeepSpeed 反量化
        residual = self.dequantizer.dequantize(quantized, scale, quant_min)
        
        # 3. 加上上一層的基準值
        reconstructed = self.decode_prev_states[state_key] + residual
        self.decode_prev_states[state_key] = reconstructed.clone()

        return reconstructed
    
"""
DeepSpeed Original Residual INT8 + XOR + ZSTD Codec
"""
class DSResidualInt8XORZstdCodec(Codec):
    def __init__(self, hidden_dim: int, chunk_tokens: int, num_layers: int):
        super().__init__(hidden_dim, chunk_tokens, num_layers)
        
        self.quant_config = {
            'num_bits': 8,             
            'group_size': self.hidden_dim,  
            'group_dim': 1,            
            'symmetric': False        
        }
        self.quantizer = Quantizer(self.quant_config)
        self.dequantizer = DeQuantizer(self.quant_config, dtype=torch.float16)

        # 狀態管理字典 (記錄 FP16 基準與 INT8 量化結果)
        self.encode_prev_states = {}
        self.encode_quantized_states = {}
        
        self.decode_prev_states = {}
        self.decode_quantized_states = {}

    def encode(self, chunk_to_compress: torch.Tensor, layer_idx: int, global_block_id: int) -> EncodedChunk:
        state_key = int(global_block_id)
        
        if layer_idx == 0:
            self.encode_prev_states[state_key] = chunk_to_compress.clone()
            self.encode_quantized_states[state_key] = torch.zeros(
                self.chunk_tokens, self.hidden_dim, 
                dtype=torch.int8, device=chunk_to_compress.device
            )
            
            payload_1d = chunk_to_compress.contiguous().view(torch.uint8).reshape(-1)
            return EncodedChunk(payload=payload_1d, actual_bytes=payload_1d.numel())

        # 1. 算殘差
        residual = chunk_to_compress - self.encode_prev_states[state_key]
        
        # 2. DeepSpeed INT8 量化
        quantized, scale, quant_min = self.quantizer.quantize(residual)
        
        # 3. XOR 神技：跟上一層的 INT8 做 XOR，大量刷 0
        xor_quantized = torch.bitwise_xor(quantized, self.encode_quantized_states[state_key])

        # 更新下一層要用的狀態
        self.encode_prev_states[state_key] = chunk_to_compress.clone()
        self.encode_quantized_states[state_key] = quantized.clone()

        # 4. ZSTD 壓縮 XOR 過後的資料
        zstd_payload = zstd_compress(xor_quantized)

        # 5. 打包序列化
        scale_bytes = scale.contiguous().view(torch.uint8).reshape(-1)
        min_bytes = quant_min.contiguous().view(torch.uint8).reshape(-1)
        payload = torch.cat([scale_bytes, min_bytes, zstd_payload], dim=0)
        
        return EncodedChunk(payload=payload, actual_bytes=payload.numel())

    def decode(self, compressed: torch.Tensor, anchor: Optional[torch.Tensor], layer_idx: int, global_block_id: int) -> torch.Tensor:
        state_key = int(global_block_id)
        
        if layer_idx == 0:
            reconstructed = compressed.contiguous().view(torch.float16).reshape(self.chunk_tokens, self.hidden_dim)
            self.decode_prev_states[state_key] = reconstructed.clone()
            self.decode_quantized_states[state_key] = torch.zeros(
                self.chunk_tokens, self.hidden_dim, 
                dtype=torch.int8, device=compressed.device
            )
            return reconstructed

        num_groups = self.hidden_dim // self.quant_config['group_size']
        scale_bytes_len = self.chunk_tokens * num_groups * 2 
        min_bytes_len = self.chunk_tokens * num_groups * 2

        p_scale = scale_bytes_len
        p_min = p_scale + min_bytes_len

        scale = compressed[:p_scale].contiguous().view(torch.float16).reshape(self.chunk_tokens, num_groups)
        quant_min = compressed[p_scale:p_min].contiguous().view(torch.float16).reshape(self.chunk_tokens, num_groups)
        
        # 1. ZSTD 解壓縮
        zstd_payload = compressed[p_min:]
        decompressed_zstd_1d = zstd_decompress(zstd_payload)
        xor_quantized = decompressed_zstd_1d.reshape(self.chunk_tokens, self.hidden_dim)

        # 2. 反轉 XOR：再跟上一層的 INT8 XOR 一次，還原回真實的 INT8 量化結果
        quantized = torch.bitwise_xor(xor_quantized, self.decode_quantized_states[state_key])

        # 3. DeepSpeed 反量化
        residual = self.dequantizer.dequantize(quantized, scale, quant_min)
        
        # 4. 加上上一層的基準值
        reconstructed = self.decode_prev_states[state_key] + residual
        
        # 刷新狀態
        self.decode_prev_states[state_key] = reconstructed.clone()
        self.decode_quantized_states[state_key] = quantized.clone()

        return reconstructed
    
CODEC_REGISTRY = {
    "fp16": FP16Codec,
    "int8": Int8Codec,
    "int4": Int4Codec,
    "residual_int8": ResidualInt8Codec,
    "residual_int4": ResidualInt4Codec,
    "residual_int8_zstd": ResidualInt8ZstdCodec,
    "residual_int8_lz4": ResidualInt8LZ4Codec,
    "residual_int8_xor_zstd": ResidualInt8XORZstdCodec,
    "ds_int8": DSInt8Codec,
    "ds_int4": DSInt4Codec,
    "ds_residual_int8": DSResidualInt8Codec,
    "ds_residual_int4": DSResidualInt4Codec,
    "ds_outlier_int4": DSOutlierInt4Codec,
    "ds_residual_outlier_int4": DSResidualOutlierInt4Codec,
    "ds_residual_int8_lz4": DSResidualInt8LZ4Codec,
    "ds_residual_int8_zstd": DSResidualInt8ZstdCodec,
    "ds_residual_int8_xor_zstd": DSResidualInt8XORZstdCodec,
}