import os
import torch
from dataclasses import dataclass
from typing import Optional
import cupy as cp
from nvidia import nvcomp
from deepspeed.inference.quantization.utils import Quantizer, DeQuantizer, get_quantizer_module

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

_GROUPED_ASYM_INT2_CUDA_MOD = None
_GROUPED_ASYM_INT2_CUDA_IMPORT_ERROR = None


def _load_grouped_asym_int2_cuda_module():
    global _GROUPED_ASYM_INT2_CUDA_MOD
    global _GROUPED_ASYM_INT2_CUDA_IMPORT_ERROR

    if _GROUPED_ASYM_INT2_CUDA_MOD is not None:
        return _GROUPED_ASYM_INT2_CUDA_MOD

    if _GROUPED_ASYM_INT2_CUDA_IMPORT_ERROR is not None:
        raise _GROUPED_ASYM_INT2_CUDA_IMPORT_ERROR

    try:
        import _grouped_asym_int2_outlier_cuda as mod
    except Exception as exc:
        _GROUPED_ASYM_INT2_CUDA_IMPORT_ERROR = exc
        raise

    _GROUPED_ASYM_INT2_CUDA_MOD = mod
    return mod


def _decode_grouped_asym_int2_outlier_cuda(
    compressed: torch.Tensor,
    chunk_tokens: int,
    hidden_dim: int,
    group_size: int,
    outlier_k: int,
) -> torch.Tensor:
    mod = _load_grouped_asym_int2_cuda_module()

    return mod.decode(
        compressed.contiguous(),
        int(chunk_tokens),
        int(hidden_dim),
        int(group_size),
        int(outlier_k),
    )
    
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


def _pack_uint2_sequential(codes: torch.Tensor) -> torch.Tensor:
    # Four 2-bit codes per byte: columns 4*j+0..3 map to bits 7:6, 5:4, 3:2, 1:0.
    q_u = codes.to(torch.uint8) & 0x03
    return ((q_u[:, 0::4] & 0x03) << 6) | ((q_u[:, 1::4] & 0x03) << 4) | \
        ((q_u[:, 2::4] & 0x03) << 2) | (q_u[:, 3::4] & 0x03)


def _pack_sign_int1_sequential(bits: torch.Tensor) -> torch.Tensor:
    # Eight sign bits per byte: columns 8*j+0..7 map to bits 7, 6, ..., 0.
    q_u = bits.to(torch.uint8) & 0x01
    return ((q_u[:, 0::8] & 0x01) << 7) | ((q_u[:, 1::8] & 0x01) << 6) | \
        ((q_u[:, 2::8] & 0x01) << 5) | ((q_u[:, 3::8] & 0x01) << 4) | \
        ((q_u[:, 4::8] & 0x01) << 3) | ((q_u[:, 5::8] & 0x01) << 2) | \
        ((q_u[:, 6::8] & 0x01) << 1) | (q_u[:, 7::8] & 0x01)


def _extract_token_outliers(tensor: torch.Tensor, outlier_k: int):
    if outlier_k == 0:
        empty_indices = torch.empty(tensor.size(0), 0, dtype=torch.int16, device=tensor.device)
        empty_values = torch.empty(tensor.size(0), 0, dtype=torch.float16, device=tensor.device)
        return tensor, empty_indices, empty_values

    _, outlier_indices = torch.topk(tensor.abs(), outlier_k, dim=1)
    outlier_vals = torch.gather(tensor, 1, outlier_indices).to(torch.float16)
    body = tensor.clone()
    body.scatter_(1, outlier_indices, 0.0)
    return body, outlier_indices.to(torch.int16), outlier_vals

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
    
"""
Custom Outlier INT2
"""
class OutlierInt2Codec(Codec):
    def __init__(self, hidden_dim: int, chunk_tokens: int, num_layers: int, outlier_k: int = 32):
        super().__init__(hidden_dim, chunk_tokens, num_layers)
        # 為了將 4 個 2-bit 塞進 1 個 byte，確保 hidden_dim 可以被 4 整除
        assert hidden_dim % 4 == 0, "hidden_dim must be divisible by 4 for INT2 packing"
        self.outlier_k = outlier_k

    def encode(self, chunk_to_compress: torch.Tensor, layer_idx: int, global_block_id: int) -> EncodedChunk:
        # 1. 抓出 Outlier
        abs_vals = chunk_to_compress.abs()
        _, outlier_indices = torch.topk(abs_vals, self.outlier_k, dim=1)
        outlier_vals = torch.gather(chunk_to_compress, 1, outlier_indices)

        # 2. 將 Outlier 的位置設為 0
        chunk_zeroed = chunk_to_compress.clone()
        chunk_zeroed.scatter_(1, outlier_indices, 0.0)

        # 3. 剩餘部分做 INT2 量化 (範圍為 -2 到 1)
        abs_max = chunk_zeroed.abs().amax(dim=1, keepdim=True)
        scale = (abs_max / 1.0).clamp(min=1e-5)
        quantized = torch.round(chunk_zeroed / scale).clamp(-2, 1).to(torch.int8)

        # 4. Bit-Packing (將 4 個 2-bit 合併成 1 個 UINT8)
        q_u = quantized.to(torch.uint8) & 0x03
        p0 = (q_u[:, 0::4] & 0x03) << 6
        p1 = (q_u[:, 1::4] & 0x03) << 4
        p2 = (q_u[:, 2::4] & 0x03) << 2
        p3 = (q_u[:, 3::4] & 0x03)
        packed = p0 | p1 | p2 | p3

        # 5. 打包 Payload
        scale_bytes = scale.contiguous().view(torch.uint8).reshape(-1)
        idx_bytes = outlier_indices.to(torch.int16).contiguous().view(torch.uint8).reshape(-1)
        val_bytes = outlier_vals.contiguous().view(torch.uint8).reshape(-1)
        packed_bytes = packed.contiguous().view(torch.uint8).reshape(-1)

        payload = torch.cat([scale_bytes, idx_bytes, val_bytes, packed_bytes], dim=0)
        return EncodedChunk(payload=payload, actual_bytes=payload.numel())

    def decode(self, compressed: torch.Tensor, anchor: Optional[torch.Tensor], layer_idx: int, global_block_id: int) -> torch.Tensor:
        scale_bytes_len = self.chunk_tokens * 2
        idx_bytes_len = self.chunk_tokens * self.outlier_k * 2  # INT16
        val_bytes_len = self.chunk_tokens * self.outlier_k * 2  # FP16
        packed_bytes_len = self.chunk_tokens * (self.hidden_dim // 4)

        p_scale = scale_bytes_len
        p_idx = p_scale + idx_bytes_len
        p_val = p_idx + val_bytes_len

        scale = compressed[:p_scale].contiguous().view(torch.float16).reshape(self.chunk_tokens, 1)
        outlier_indices = compressed[p_scale:p_idx].contiguous().view(torch.int16).reshape(self.chunk_tokens, self.outlier_k)
        outlier_vals = compressed[p_idx:p_val].contiguous().view(torch.float16).reshape(self.chunk_tokens, self.outlier_k)
        packed = compressed[p_val : p_val + packed_bytes_len].contiguous().view(torch.uint8).reshape(self.chunk_tokens, self.hidden_dim // 4)

        # 1. Bit-Unpacking
        p0 = (packed >> 6) & 0x03
        p1 = (packed >> 4) & 0x03
        p2 = (packed >> 2) & 0x03
        p3 = packed & 0x03

        # 2. Sign Extension (將無符號 2-bit 轉回有符號 INT8，利用 shift 技巧)
        q0 = (p0.to(torch.int8) << 6) >> 6
        q1 = (p1.to(torch.int8) << 6) >> 6
        q2 = (p2.to(torch.int8) << 6) >> 6
        q3 = (p3.to(torch.int8) << 6) >> 6

        # 將拆解出來的 4 組數值依序交錯疊合回去
        quantized = torch.stack([q0, q1, q2, q3], dim=-1).reshape(self.chunk_tokens, self.hidden_dim)

        # 3. Dequantization 主體
        dequantized = quantized.to(torch.float16) * scale

        # 4. 補回 Outliers
        dequantized.scatter_(1, outlier_indices.to(torch.int64), outlier_vals)

        return dequantized

"""
Custom Outlier INT1 (Binary Quantization)
"""
class OutlierInt1Codec(Codec):
    def __init__(self, hidden_dim: int, chunk_tokens: int, num_layers: int, outlier_k: int = 32):
        super().__init__(hidden_dim, chunk_tokens, num_layers)
        # 為了將 8 個 1-bit 塞進 1 個 byte，確保 hidden_dim 可以被 8 整除
        assert hidden_dim % 8 == 0, "hidden_dim must be divisible by 8 for INT1 packing"
        self.outlier_k = outlier_k

    def encode(self, chunk_to_compress: torch.Tensor, layer_idx: int, global_block_id: int) -> EncodedChunk:
        # 1. 抓出 Outlier
        abs_vals = chunk_to_compress.abs()
        _, outlier_indices = torch.topk(abs_vals, self.outlier_k, dim=1)
        outlier_vals = torch.gather(chunk_to_compress, 1, outlier_indices)

        # 2. 將 Outlier 的位置設為 0
        chunk_zeroed = chunk_to_compress.clone()
        chunk_zeroed.scatter_(1, outlier_indices, 0.0)

        # 3. 剩餘部分做 INT1 變換 (二元量化: >= 0 記為 1，< 0 記為 0)
        abs_max = chunk_zeroed.abs().amax(dim=1, keepdim=True)
        scale = abs_max.clamp(min=1e-5)
        quantized = (chunk_zeroed >= 0).to(torch.uint8)

        # 4. Bit-Packing (將 8 個 1-bit 合併成 1 個 UINT8)
        p0 = (quantized[:, 0::8] & 0x01) << 7
        p1 = (quantized[:, 1::8] & 0x01) << 6
        p2 = (quantized[:, 2::8] & 0x01) << 5
        p3 = (quantized[:, 3::8] & 0x01) << 4
        p4 = (quantized[:, 4::8] & 0x01) << 3
        p5 = (quantized[:, 5::8] & 0x01) << 2
        p6 = (quantized[:, 6::8] & 0x01) << 1
        p7 = (quantized[:, 7::8] & 0x01)
        packed = p0 | p1 | p2 | p3 | p4 | p5 | p6 | p7

        # 5. 打包 Payload
        scale_bytes = scale.contiguous().view(torch.uint8).reshape(-1)
        idx_bytes = outlier_indices.to(torch.int16).contiguous().view(torch.uint8).reshape(-1)
        val_bytes = outlier_vals.contiguous().view(torch.uint8).reshape(-1)
        packed_bytes = packed.contiguous().view(torch.uint8).reshape(-1)

        payload = torch.cat([scale_bytes, idx_bytes, val_bytes, packed_bytes], dim=0)
        return EncodedChunk(payload=payload, actual_bytes=payload.numel())

    def decode(self, compressed: torch.Tensor, anchor: Optional[torch.Tensor], layer_idx: int, global_block_id: int) -> torch.Tensor:
        scale_bytes_len = self.chunk_tokens * 2
        idx_bytes_len = self.chunk_tokens * self.outlier_k * 2  # INT16
        val_bytes_len = self.chunk_tokens * self.outlier_k * 2  # FP16
        packed_bytes_len = self.chunk_tokens * (self.hidden_dim // 8)

        p_scale = scale_bytes_len
        p_idx = p_scale + idx_bytes_len
        p_val = p_idx + val_bytes_len

        scale = compressed[:p_scale].contiguous().view(torch.float16).reshape(self.chunk_tokens, 1)
        outlier_indices = compressed[p_scale:p_idx].contiguous().view(torch.int16).reshape(self.chunk_tokens, self.outlier_k)
        outlier_vals = compressed[p_idx:p_val].contiguous().view(torch.float16).reshape(self.chunk_tokens, self.outlier_k)
        packed = compressed[p_val : p_val + packed_bytes_len].contiguous().view(torch.uint8).reshape(self.chunk_tokens, self.hidden_dim // 8)

        # 1. Bit-Unpacking (逐個 bit 拆解回來)
        q0 = (packed >> 7) & 0x01
        q1 = (packed >> 6) & 0x01
        q2 = (packed >> 5) & 0x01
        q3 = (packed >> 4) & 0x01
        q4 = (packed >> 3) & 0x01
        q5 = (packed >> 2) & 0x01
        q6 = (packed >> 1) & 0x01
        q7 = packed & 0x01

        # 2. 將拆解出來的 8 組數值依序交錯疊合回去
        quantized = torch.stack([q0, q1, q2, q3, q4, q5, q6, q7], dim=-1).reshape(self.chunk_tokens, self.hidden_dim)

        # 3. Dequantization 主體 (1-bit 還原：0 對應 -scale，1 對應 +scale)
        # 公式推導： quantized * 2.0 - 1.0 => (0 * 2 - 1 = -1), (1 * 2 - 1 = 1)
        dequantized = (quantized.to(torch.float16) * 2.0 - 1.0) * scale

        # 4. 補回 Outliers
        dequantized.scatter_(1, outlier_indices.to(torch.int64), outlier_vals)

        return dequantized

"""
HS Symmetric INT2
"""
class SymINT2Codec(Codec):
    def __init__(self, hidden_dim: int, chunk_tokens: int, num_layers: int):
        super().__init__(hidden_dim, chunk_tokens, num_layers)
        assert hidden_dim % 4 == 0, "hidden_dim must be divisible by 4 for INT2 packing"

    def _encode_body(self, body: torch.Tensor):
        scale = body.abs().amax(dim=1, keepdim=True).clamp(min=1e-5).to(torch.float16)
        ternary = torch.round(body / scale).clamp(-1, 1).to(torch.int8)

        # Ternary code map: 00 -> -1, 01 -> 0, 10 -> +1, 11 is reserved and never emitted.
        codes = (ternary + 1).to(torch.uint8)
        packed = _pack_uint2_sequential(codes)
        return scale, packed

    def _decode_body(self, scale: torch.Tensor, packed: torch.Tensor) -> torch.Tensor:
        return get_quantizer_module().dequantize_sym_int2_to_half_experimental(
            packed, scale, self.chunk_tokens, self.hidden_dim)

    def encode(self, chunk_to_compress: torch.Tensor, layer_idx: int, global_block_id: int) -> EncodedChunk:
        scale, packed = self._encode_body(chunk_to_compress)

        # Payload: [chunk_tokens FP16 scales][packed ternary INT2 body].
        scale_bytes = scale.contiguous().view(torch.uint8).reshape(-1)
        packed_bytes = packed.contiguous().view(torch.uint8).reshape(-1)
        payload = torch.cat([scale_bytes, packed_bytes], dim=0)
        return EncodedChunk(payload=payload, actual_bytes=payload.numel())

    def decode(self, compressed: torch.Tensor, anchor: Optional[torch.Tensor], layer_idx: int, global_block_id: int) -> torch.Tensor:
        scale_bytes_len = self.chunk_tokens * 2
        packed_bytes_len = self.chunk_tokens * (self.hidden_dim // 4)

        scale = compressed[:scale_bytes_len].contiguous().view(torch.float16).reshape(self.chunk_tokens)
        packed = compressed[scale_bytes_len : scale_bytes_len + packed_bytes_len].contiguous().view(
            torch.uint8).reshape(self.chunk_tokens, self.hidden_dim // 4)

        return self._decode_body(scale, packed)

"""
HS Asymmetric INT2
"""
class AsymINT2Codec(Codec):
    def __init__(self, hidden_dim: int, chunk_tokens: int, num_layers: int):
        super().__init__(hidden_dim, chunk_tokens, num_layers)
        assert hidden_dim % 4 == 0, "hidden_dim must be divisible by 4 for INT2 packing"

    def _encode_body(self, body: torch.Tensor):
        min_value = body.amin(dim=1, keepdim=True).to(torch.float16)
        max_value = body.amax(dim=1, keepdim=True).to(torch.float16)
        scale = ((max_value - min_value) / 3.0).clamp(min=1e-5).to(torch.float16)
        quantized = torch.round((body - min_value) / scale).clamp(0, 3).to(torch.uint8)
        packed = _pack_uint2_sequential(quantized)
        return scale, min_value, packed

    def _decode_body(self, scale: torch.Tensor, min_value: torch.Tensor, packed: torch.Tensor) -> torch.Tensor:
        return get_quantizer_module().dequantize_asym_int2_to_half_experimental(
            packed, scale, min_value, self.chunk_tokens, self.hidden_dim)

    def encode(self, chunk_to_compress: torch.Tensor, layer_idx: int, global_block_id: int) -> EncodedChunk:
        scale, min_value, packed = self._encode_body(chunk_to_compress)

        # Payload: [chunk_tokens FP16 scales][chunk_tokens FP16 mins][packed uint2 body].
        scale_bytes = scale.contiguous().view(torch.uint8).reshape(-1)
        min_bytes = min_value.contiguous().view(torch.uint8).reshape(-1)
        packed_bytes = packed.contiguous().view(torch.uint8).reshape(-1)
        payload = torch.cat([scale_bytes, min_bytes, packed_bytes], dim=0)
        return EncodedChunk(payload=payload, actual_bytes=payload.numel())

    def decode(self, compressed: torch.Tensor, anchor: Optional[torch.Tensor], layer_idx: int, global_block_id: int) -> torch.Tensor:
        scale_bytes_len = self.chunk_tokens * 2
        min_bytes_len = self.chunk_tokens * 2
        packed_bytes_len = self.chunk_tokens * (self.hidden_dim // 4)

        p_scale = scale_bytes_len
        p_min = p_scale + min_bytes_len

        scale = compressed[:p_scale].contiguous().view(torch.float16).reshape(self.chunk_tokens)
        min_value = compressed[p_scale:p_min].contiguous().view(torch.float16).reshape(self.chunk_tokens)
        packed = compressed[p_min : p_min + packed_bytes_len].contiguous().view(torch.uint8).reshape(
            self.chunk_tokens, self.hidden_dim // 4)

        return self._decode_body(scale, min_value, packed)

"""
HS Symmetric INT2 With Outliers
"""
class SymINT2OutlierCodec(SymINT2Codec):
    def __init__(self, hidden_dim: int, chunk_tokens: int, num_layers: int, outlier_k: int = 64):
        super().__init__(hidden_dim, chunk_tokens, num_layers)
        assert 0 <= outlier_k <= hidden_dim, "outlier_k must be in [0, hidden_dim]"
        assert hidden_dim <= torch.iinfo(torch.int16).max, "hidden_dim must fit int16 outlier indices"
        self.outlier_k = outlier_k

    def encode(self, chunk_to_compress: torch.Tensor, layer_idx: int, global_block_id: int) -> EncodedChunk:
        body, outlier_indices, outlier_vals = _extract_token_outliers(chunk_to_compress, self.outlier_k)
        scale, packed = self._encode_body(body)

        # Payload: [FP16 scale][INT16 outlier indices][FP16 outlier values][packed ternary INT2 body].
        scale_bytes = scale.contiguous().view(torch.uint8).reshape(-1)
        idx_bytes = outlier_indices.contiguous().view(torch.uint8).reshape(-1)
        val_bytes = outlier_vals.contiguous().view(torch.uint8).reshape(-1)
        packed_bytes = packed.contiguous().view(torch.uint8).reshape(-1)
        payload = torch.cat([scale_bytes, idx_bytes, val_bytes, packed_bytes], dim=0)
        return EncodedChunk(payload=payload, actual_bytes=payload.numel())

    def decode(self, compressed: torch.Tensor, anchor: Optional[torch.Tensor], layer_idx: int, global_block_id: int) -> torch.Tensor:
        scale_bytes_len = self.chunk_tokens * 2
        idx_bytes_len = self.chunk_tokens * self.outlier_k * 2
        val_bytes_len = self.chunk_tokens * self.outlier_k * 2
        packed_bytes_len = self.chunk_tokens * (self.hidden_dim // 4)

        p_scale = scale_bytes_len
        p_idx = p_scale + idx_bytes_len
        p_val = p_idx + val_bytes_len

        scale = compressed[:p_scale].contiguous().view(torch.float16).reshape(self.chunk_tokens)
        outlier_indices = compressed[p_scale:p_idx].contiguous().view(torch.int16).reshape(
            self.chunk_tokens, self.outlier_k)
        outlier_vals = compressed[p_idx:p_val].contiguous().view(torch.float16).reshape(
            self.chunk_tokens, self.outlier_k)
        packed = compressed[p_val : p_val + packed_bytes_len].contiguous().view(torch.uint8).reshape(
            self.chunk_tokens, self.hidden_dim // 4)

        dequantized = self._decode_body(scale, packed)
        dequantized.scatter_(1, outlier_indices.to(torch.int64), outlier_vals)
        return dequantized

"""
HS Symmetric INT2 With Outliers, Last 4 layers symmetric INT8
"""  
class SymINT2OutlierLast4Int8Codec(Codec):
    def __init__(
        self,
        hidden_dim: int,
        chunk_tokens: int,
        num_layers: int,
        outlier_k: int = 32,
        last_n_int8: int = 4,
    ):
        super().__init__(hidden_dim, chunk_tokens, num_layers)
        assert 0 <= last_n_int8 <= num_layers, "last_n_int8 must be in [0, num_layers]"

        self.last_n_int8 = last_n_int8

        # 大多數層：sym int2 + outlier
        self.int2_codec = SymINT2OutlierCodec(
            hidden_dim=hidden_dim,
            chunk_tokens=chunk_tokens,
            num_layers=num_layers,
            outlier_k=outlier_k,
        )

        # 最後幾層：sym int8
        self.int8_codec = DSSymInt8Codec(
            hidden_dim=hidden_dim,
            chunk_tokens=chunk_tokens,
            num_layers=num_layers,
        )

    def _use_int8(self, layer_idx: int) -> bool:
        return layer_idx >= (self.num_layers - self.last_n_int8)

    def encode(
        self,
        chunk_to_compress: torch.Tensor,
        layer_idx: int,
        global_block_id: int,
    ) -> EncodedChunk:
        if self._use_int8(layer_idx):
            return self.int8_codec.encode(chunk_to_compress, layer_idx, global_block_id)
        return self.int2_codec.encode(chunk_to_compress, layer_idx, global_block_id)

    def decode(
        self,
        compressed: torch.Tensor,
        anchor: Optional[torch.Tensor],
        layer_idx: int,
        global_block_id: int,
    ) -> torch.Tensor:
        if self._use_int8(layer_idx):
            return self.int8_codec.decode(compressed, anchor, layer_idx, global_block_id)
        return self.int2_codec.decode(compressed, anchor, layer_idx, global_block_id)

"""
HS Asymmetric INT2 With Outliers
"""
class AsymINT2OutlierCodec(AsymINT2Codec):
    def __init__(self, hidden_dim: int, chunk_tokens: int, num_layers: int, outlier_k: int = 64):
        super().__init__(hidden_dim, chunk_tokens, num_layers)
        assert 0 <= outlier_k <= hidden_dim, "outlier_k must be in [0, hidden_dim]"
        assert hidden_dim <= torch.iinfo(torch.int16).max, "hidden_dim must fit int16 outlier indices"
        self.outlier_k = outlier_k

    def encode(self, chunk_to_compress: torch.Tensor, layer_idx: int, global_block_id: int) -> EncodedChunk:
        body, outlier_indices, outlier_vals = _extract_token_outliers(chunk_to_compress, self.outlier_k)
        scale, min_value, packed = self._encode_body(body)

        # Payload: [FP16 scale][FP16 min][INT16 outlier indices][FP16 outlier values][packed uint2 body].
        scale_bytes = scale.contiguous().view(torch.uint8).reshape(-1)
        min_bytes = min_value.contiguous().view(torch.uint8).reshape(-1)
        idx_bytes = outlier_indices.contiguous().view(torch.uint8).reshape(-1)
        val_bytes = outlier_vals.contiguous().view(torch.uint8).reshape(-1)
        packed_bytes = packed.contiguous().view(torch.uint8).reshape(-1)
        payload = torch.cat([scale_bytes, min_bytes, idx_bytes, val_bytes, packed_bytes], dim=0)
        return EncodedChunk(payload=payload, actual_bytes=payload.numel())

    def decode(self, compressed: torch.Tensor, anchor: Optional[torch.Tensor], layer_idx: int, global_block_id: int) -> torch.Tensor:
        scale_bytes_len = self.chunk_tokens * 2
        min_bytes_len = self.chunk_tokens * 2
        idx_bytes_len = self.chunk_tokens * self.outlier_k * 2
        val_bytes_len = self.chunk_tokens * self.outlier_k * 2
        packed_bytes_len = self.chunk_tokens * (self.hidden_dim // 4)

        p_scale = scale_bytes_len
        p_min = p_scale + min_bytes_len
        p_idx = p_min + idx_bytes_len
        p_val = p_idx + val_bytes_len

        scale = compressed[:p_scale].contiguous().view(torch.float16).reshape(self.chunk_tokens)
        min_value = compressed[p_scale:p_min].contiguous().view(torch.float16).reshape(self.chunk_tokens)
        outlier_indices = compressed[p_min:p_idx].contiguous().view(torch.int16).reshape(
            self.chunk_tokens, self.outlier_k)
        outlier_vals = compressed[p_idx:p_val].contiguous().view(torch.float16).reshape(
            self.chunk_tokens, self.outlier_k)
        packed = compressed[p_val : p_val + packed_bytes_len].contiguous().view(torch.uint8).reshape(
            self.chunk_tokens, self.hidden_dim // 4)

        dequantized = self._decode_body(scale, min_value, packed)
        dequantized.scatter_(1, outlier_indices.to(torch.int64), outlier_vals)
        return dequantized

"""
HS Asymmetric INT2 with Outliers + Last 4 Layers FP16 with Outliers
"""
class AsymINT2OutlierLast4FP16Codec(AsymINT2Codec):
    def __init__(
        self,
        hidden_dim: int,
        chunk_tokens: int,
        num_layers: int,
        outlier_k: int = 32,
        last_n_fp16: int = 4,
    ):
        super().__init__(hidden_dim, chunk_tokens, num_layers)
        assert 0 <= outlier_k <= hidden_dim, "outlier_k must be in [0, hidden_dim]"
        assert hidden_dim <= torch.iinfo(torch.int16).max, "hidden_dim must fit int16 outlier indices"
        assert 0 <= last_n_fp16 <= num_layers, "last_n_fp16 must be in [0, num_layers]"

        self.outlier_k = outlier_k
        self.last_n_fp16 = last_n_fp16
        self.fp16_fallback = FP16Codec(hidden_dim, chunk_tokens, num_layers) if last_n_fp16 > 0 else None

    def _use_fp16(self, layer_idx: int) -> bool:
        return self.last_n_fp16 > 0 and layer_idx >= (self.num_layers - self.last_n_fp16)

    def encode(self, chunk_to_compress: torch.Tensor, layer_idx: int, global_block_id: int) -> EncodedChunk:
        if self._use_fp16(layer_idx):
            return self.fp16_fallback.encode(chunk_to_compress, layer_idx, global_block_id)

        body, outlier_indices, outlier_vals = _extract_token_outliers(chunk_to_compress, self.outlier_k)
        scale, min_value, packed = self._encode_body(body)

        # Payload: [FP16 scale][FP16 min][INT16 outlier indices][FP16 outlier values][packed uint2 body].
        scale_bytes = scale.contiguous().view(torch.uint8).reshape(-1)
        min_bytes = min_value.contiguous().view(torch.uint8).reshape(-1)
        idx_bytes = outlier_indices.contiguous().view(torch.uint8).reshape(-1)
        val_bytes = outlier_vals.contiguous().view(torch.uint8).reshape(-1)
        packed_bytes = packed.contiguous().view(torch.uint8).reshape(-1)
        payload = torch.cat([scale_bytes, min_bytes, idx_bytes, val_bytes, packed_bytes], dim=0)
        return EncodedChunk(payload=payload, actual_bytes=payload.numel())

    def decode(self, compressed: torch.Tensor, anchor: Optional[torch.Tensor], layer_idx: int, global_block_id: int) -> torch.Tensor:
        if self._use_fp16(layer_idx):
            return self.fp16_fallback.decode(compressed, anchor, layer_idx, global_block_id)

        scale_bytes_len = self.chunk_tokens * 2
        min_bytes_len = self.chunk_tokens * 2
        idx_bytes_len = self.chunk_tokens * self.outlier_k * 2
        val_bytes_len = self.chunk_tokens * self.outlier_k * 2
        packed_bytes_len = self.chunk_tokens * (self.hidden_dim // 4)

        p_scale = scale_bytes_len
        p_min = p_scale + min_bytes_len
        p_idx = p_min + idx_bytes_len
        p_val = p_idx + val_bytes_len

        scale = compressed[:p_scale].contiguous().view(torch.float16).reshape(self.chunk_tokens)
        min_value = compressed[p_scale:p_min].contiguous().view(torch.float16).reshape(self.chunk_tokens)
        outlier_indices = compressed[p_min:p_idx].contiguous().view(torch.int16).reshape(
            self.chunk_tokens, self.outlier_k
        )
        outlier_vals = compressed[p_idx:p_val].contiguous().view(torch.float16).reshape(
            self.chunk_tokens, self.outlier_k
        )
        packed = compressed[p_val:p_val + packed_bytes_len].contiguous().view(torch.uint8).reshape(
            self.chunk_tokens, self.hidden_dim // 4
        )

        dequantized = self._decode_body(scale, min_value, packed)
        dequantized.scatter_(1, outlier_indices.to(torch.int64), outlier_vals)
        return dequantized
"""
HS Sign INT1
"""
class SignCodec(Codec):
    def __init__(self, hidden_dim: int, chunk_tokens: int, num_layers: int):
        super().__init__(hidden_dim, chunk_tokens, num_layers)
        assert hidden_dim % 8 == 0, "hidden_dim must be divisible by 8 for INT1 packing"

    def _encode_body(self, body: torch.Tensor):
        scale = body.abs().amax(dim=1, keepdim=True).clamp(min=1e-5).to(torch.float16)

        # Sign bit map: 0 -> -1, 1 -> +1.
        bits = (body >= 0).to(torch.uint8)
        packed = _pack_sign_int1_sequential(bits)
        return scale, packed

    def _decode_body(self, scale: torch.Tensor, packed: torch.Tensor) -> torch.Tensor:
        return get_quantizer_module().dequantize_sign_int1_to_half_experimental(
            packed, scale, self.chunk_tokens, self.hidden_dim)

    def encode(self, chunk_to_compress: torch.Tensor, layer_idx: int, global_block_id: int) -> EncodedChunk:
        scale, packed = self._encode_body(chunk_to_compress)

        # Payload: [chunk_tokens FP16 scales][packed sign INT1 body].
        scale_bytes = scale.contiguous().view(torch.uint8).reshape(-1)
        packed_bytes = packed.contiguous().view(torch.uint8).reshape(-1)
        payload = torch.cat([scale_bytes, packed_bytes], dim=0)
        return EncodedChunk(payload=payload, actual_bytes=payload.numel())

    def decode(self, compressed: torch.Tensor, anchor: Optional[torch.Tensor], layer_idx: int, global_block_id: int) -> torch.Tensor:
        scale_bytes_len = self.chunk_tokens * 2
        packed_bytes_len = self.chunk_tokens * (self.hidden_dim // 8)

        scale = compressed[:scale_bytes_len].contiguous().view(torch.float16).reshape(self.chunk_tokens)
        packed = compressed[scale_bytes_len : scale_bytes_len + packed_bytes_len].contiguous().view(
            torch.uint8).reshape(self.chunk_tokens, self.hidden_dim // 8)

        return self._decode_body(scale, packed)

"""
HS Sign INT1 With Outliers
"""
class SignOutlierCodec(SignCodec):
    def __init__(self, hidden_dim: int, chunk_tokens: int, num_layers: int, outlier_k: int = 32):
        super().__init__(hidden_dim, chunk_tokens, num_layers)
        assert 0 <= outlier_k <= hidden_dim, "outlier_k must be in [0, hidden_dim]"
        assert hidden_dim <= torch.iinfo(torch.int16).max, "hidden_dim must fit int16 outlier indices"
        self.outlier_k = outlier_k

    def encode(self, chunk_to_compress: torch.Tensor, layer_idx: int, global_block_id: int) -> EncodedChunk:
        body, outlier_indices, outlier_vals = _extract_token_outliers(chunk_to_compress, self.outlier_k)
        scale, packed = self._encode_body(body)

        # Payload: [FP16 scale][INT16 outlier indices][FP16 outlier values][packed sign INT1 body].
        scale_bytes = scale.contiguous().view(torch.uint8).reshape(-1)
        idx_bytes = outlier_indices.contiguous().view(torch.uint8).reshape(-1)
        val_bytes = outlier_vals.contiguous().view(torch.uint8).reshape(-1)
        packed_bytes = packed.contiguous().view(torch.uint8).reshape(-1)
        payload = torch.cat([scale_bytes, idx_bytes, val_bytes, packed_bytes], dim=0)
        return EncodedChunk(payload=payload, actual_bytes=payload.numel())

    def decode(self, compressed: torch.Tensor, anchor: Optional[torch.Tensor], layer_idx: int, global_block_id: int) -> torch.Tensor:
        scale_bytes_len = self.chunk_tokens * 2
        idx_bytes_len = self.chunk_tokens * self.outlier_k * 2
        val_bytes_len = self.chunk_tokens * self.outlier_k * 2
        packed_bytes_len = self.chunk_tokens * (self.hidden_dim // 8)

        p_scale = scale_bytes_len
        p_idx = p_scale + idx_bytes_len
        p_val = p_idx + val_bytes_len

        scale = compressed[:p_scale].contiguous().view(torch.float16).reshape(self.chunk_tokens)
        outlier_indices = compressed[p_scale:p_idx].contiguous().view(torch.int16).reshape(
            self.chunk_tokens, self.outlier_k)
        outlier_vals = compressed[p_idx:p_val].contiguous().view(torch.float16).reshape(
            self.chunk_tokens, self.outlier_k)
        packed = compressed[p_val : p_val + packed_bytes_len].contiguous().view(torch.uint8).reshape(
            self.chunk_tokens, self.hidden_dim // 8)

        dequantized = self._decode_body(scale, packed)
        dequantized.scatter_(1, outlier_indices.to(torch.int64), outlier_vals)
        return dequantized

"""
DeepSpeed Symmetric INT8
"""
class DSSymInt8Codec(Codec):
    def __init__(self, hidden_dim: int, chunk_tokens: int, num_layers: int):
        super().__init__(hidden_dim, chunk_tokens, num_layers)

    def encode(self, chunk_to_compress: torch.Tensor, layer_idx: int, global_block_id: int) -> EncodedChunk:
        abs_max = chunk_to_compress.abs().amax(dim=1, keepdim=True)
        scale = (abs_max / 127.0).clamp(min=1e-5).to(torch.float16)
        quantized = torch.round(chunk_to_compress / scale).clamp(-128, 127).to(torch.int8)

        scale_bytes = scale.contiguous().view(torch.uint8).reshape(-1)
        quantized_bytes = quantized.contiguous().view(torch.uint8).reshape(-1)

        # Payload: [chunk_tokens FP16 scales][chunk_tokens * hidden_dim signed INT8 values].
        payload = torch.cat([scale_bytes, quantized_bytes], dim=0)
        return EncodedChunk(payload=payload, actual_bytes=payload.numel())

    def decode(self, compressed: torch.Tensor, anchor: Optional[torch.Tensor], layer_idx: int, global_block_id: int) -> torch.Tensor:
        scale_bytes_len = self.chunk_tokens * 2

        scale = compressed[:scale_bytes_len].contiguous().view(torch.float16).reshape(self.chunk_tokens)
        quantized = compressed[scale_bytes_len:].contiguous().view(torch.int8).reshape(self.chunk_tokens,
                                                                                       self.hidden_dim)

        return get_quantizer_module().dequantize_symmetric_int8_to_half_experimental(
            quantized, scale, self.chunk_tokens, self.hidden_dim)

"""
DeepSpeed Symmetric INT4
"""
class DSSymInt4Codec(Codec):
    def __init__(self, hidden_dim: int, chunk_tokens: int, num_layers: int):
        super().__init__(hidden_dim, chunk_tokens, num_layers)
        assert hidden_dim % 2 == 0, "hidden_dim must be even for INT4 packing"

    def encode(self, chunk_to_compress: torch.Tensor, layer_idx: int, global_block_id: int) -> EncodedChunk:
        abs_max = chunk_to_compress.abs().amax(dim=1, keepdim=True)
        scale = (abs_max / 7.0).clamp(min=1e-5).to(torch.float16)
        quantized = torch.round(chunk_to_compress / scale).clamp(-8, 7).to(torch.int8)

        half_dim = self.hidden_dim // 2
        # Packed signed INT4 layout per token:
        # byte j high nibble = q[j], low nibble = q[j + hidden_dim / 2].
        q_u = quantized.to(torch.uint8) & 0x0F
        packed = ((q_u[:, :half_dim] & 0x0F) << 4) | (q_u[:, half_dim:] & 0x0F)

        scale_bytes = scale.contiguous().view(torch.uint8).reshape(-1)
        packed_bytes = packed.contiguous().view(torch.uint8).reshape(-1)

        payload = torch.cat([scale_bytes, packed_bytes], dim=0)
        return EncodedChunk(payload=payload, actual_bytes=payload.numel())

    def decode(self, compressed: torch.Tensor, anchor: Optional[torch.Tensor], layer_idx: int, global_block_id: int) -> torch.Tensor:
        scale_bytes_len = self.chunk_tokens * 2
        packed_bytes_len = self.chunk_tokens * (self.hidden_dim // 2)

        scale = compressed[:scale_bytes_len].contiguous().view(torch.float16).reshape(self.chunk_tokens)
        packed = compressed[scale_bytes_len : scale_bytes_len + packed_bytes_len].contiguous().view(
            torch.uint8).reshape(self.chunk_tokens, self.hidden_dim // 2)

        return get_quantizer_module().dequantize_symmetric_int4_to_half_experimental(
            packed, scale, self.chunk_tokens, self.hidden_dim)
    
"""
HS Grouped Asymmetric INT2 With Outliers
"""
class GroupedAsymINT2OutlierCodec(Codec):
    def __init__(self, hidden_dim: int, chunk_tokens: int, num_layers: int, outlier_k: int = 64, group_size: int = 64):
        super().__init__(hidden_dim, chunk_tokens, num_layers)
        assert hidden_dim % 4 == 0, "hidden_dim must be divisible by 4 for INT2 packing"
        assert hidden_dim % group_size == 0, "hidden_dim must be divisible by group_size"
        self.outlier_k = outlier_k
        self.group_size = group_size
        self.num_groups = hidden_dim // group_size

    def encode(self, chunk_to_compress: torch.Tensor, layer_idx: int, global_block_id: int) -> EncodedChunk:
        body, outlier_indices, outlier_vals = _extract_token_outliers(chunk_to_compress, self.outlier_k)

        # body shape: [chunk_tokens, num_groups, group_size]
        body_grouped = body.view(self.chunk_tokens, self.num_groups, self.group_size)

        min_val = body_grouped.amin(dim=-1, keepdim=True).to(torch.float16)
        max_val = body_grouped.amax(dim=-1, keepdim=True).to(torch.float16)
        # INT2 range is 0~3, so divide by 3.0
        scale = ((max_val - min_val) / 3.0).clamp(min=1e-5).to(torch.float16)

        quantized_grouped = torch.round((body_grouped - min_val) / scale).clamp(0, 3).to(torch.uint8)

        quantized_flat = quantized_grouped.view(self.chunk_tokens, self.hidden_dim)
        packed = _pack_uint2_sequential(quantized_flat)

        scale_bytes = scale.contiguous().view(torch.uint8).reshape(-1)
        min_bytes = min_val.contiguous().view(torch.uint8).reshape(-1)
        idx_bytes = outlier_indices.contiguous().view(torch.uint8).reshape(-1)
        val_bytes = outlier_vals.contiguous().view(torch.uint8).reshape(-1)
        packed_bytes = packed.contiguous().view(torch.uint8).reshape(-1)

        # Payload structure: [Scale][Min][Outlier_Idx][Outlier_Val][Packed_INT2]
        payload = torch.cat([scale_bytes, min_bytes, idx_bytes, val_bytes, packed_bytes], dim=0)
        return EncodedChunk(payload=payload, actual_bytes=payload.numel())

    def decode(self, compressed: torch.Tensor, anchor: Optional[torch.Tensor], layer_idx: int, global_block_id: int) -> torch.Tensor:
        if (
            compressed.is_cuda
            and os.environ.get("HS_GROUPED_ASYM_INT2_CUDA_DECODE", "1") != "0"
        ):
            try:
                return _decode_grouped_asym_int2_outlier_cuda(
                    compressed=compressed,
                    chunk_tokens=self.chunk_tokens,
                    hidden_dim=self.hidden_dim,
                    group_size=self.group_size,
                    outlier_k=self.outlier_k,
                )
            except Exception as exc:
                if os.environ.get("HS_GROUPED_ASYM_INT2_CUDA_STRICT", "0") == "1":
                    raise RuntimeError(
                        "[HSOffload] grouped_asym_int2_outlier CUDA decode failed. "
                        "Set --no-hs-grouped-asym-int2-cuda-decode or unset "
                        "--hs-grouped-asym-int2-cuda-strict to fall back to the PyTorch decoder."
                    ) from exc
        # Calculate byte lengths for each section
        scale_bytes_len = self.chunk_tokens * self.num_groups * 2   # FP16
        min_bytes_len = self.chunk_tokens * self.num_groups * 2     # FP16
        idx_bytes_len = self.chunk_tokens * self.outlier_k * 2      # INT16
        val_bytes_len = self.chunk_tokens * self.outlier_k * 2      # FP16
        packed_bytes_len = self.chunk_tokens * (self.hidden_dim // 4)

        p_scale = scale_bytes_len
        p_min = p_scale + min_bytes_len
        p_idx = p_min + idx_bytes_len
        p_val = p_idx + val_bytes_len

        # 1. Parse Payload
        # [chunk_tokens, num_groups, 1]
        scale = compressed[:p_scale].contiguous().view(torch.float16).reshape(self.chunk_tokens, self.num_groups, 1)
        min_val = compressed[p_scale:p_min].contiguous().view(torch.float16).reshape(self.chunk_tokens, self.num_groups, 1)
        outlier_indices = compressed[p_min:p_idx].contiguous().view(torch.int16).reshape(self.chunk_tokens, self.outlier_k)
        outlier_vals = compressed[p_idx:p_val].contiguous().view(torch.float16).reshape(self.chunk_tokens, self.outlier_k)
        packed = compressed[p_val : p_val + packed_bytes_len].contiguous().view(torch.uint8).reshape(self.chunk_tokens, self.hidden_dim // 4)

        # 2. Bit-Unpacking
        q0 = (packed >> 6) & 0x03
        q1 = (packed >> 4) & 0x03
        q2 = (packed >> 2) & 0x03
        q3 = packed & 0x03

        quantized_flat = torch.empty((self.chunk_tokens, self.hidden_dim), dtype=torch.float16, device=packed.device)
        quantized_flat[:, 0::4] = q0.to(torch.float16)
        quantized_flat[:, 1::4] = q1.to(torch.float16)
        quantized_flat[:, 2::4] = q2.to(torch.float16)
        quantized_flat[:, 3::4] = q3.to(torch.float16)

        # 3. Dequantize
        quantized_grouped = quantized_flat.view(self.chunk_tokens, self.num_groups, self.group_size)
        dequantized_grouped = quantized_grouped * scale + min_val
        dequantized = dequantized_grouped.view(self.chunk_tokens, self.hidden_dim)

        # 4. Outliers
        if self.outlier_k > 0:
            dequantized.scatter_(1, outlier_indices.to(torch.int64), outlier_vals)

        return dequantized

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
    "outlier_int2": OutlierInt2Codec,
    "outlier_int1": OutlierInt1Codec,
    "sym_int2": SymINT2Codec,
    "asym_int2": AsymINT2Codec,
    "sym_int2_outlier": SymINT2OutlierCodec,
    "asym_int2_outlier": AsymINT2OutlierCodec,
    "sign": SignCodec,
    "sign_outlier": SignOutlierCodec,
    "ds_sym_int8": DSSymInt8Codec,
    "ds_sym_int4": DSSymInt4Codec,
    "sym_int2_outlier_last4_int8": SymINT2OutlierLast4Int8Codec,
    "asym_int2_outlier_last4_fp16": AsymINT2OutlierLast4FP16Codec,
    "grouped_asym_int2_outlier": GroupedAsymINT2OutlierCodec,
}
