import math
import os
import sys
import unittest
from contextlib import contextmanager
from pathlib import Path

import torch
import torch.nn.functional as F

_THIS = Path(__file__).resolve()
_DEEPSPEED_ROOT = _THIS.parents[4]
_REPO_ROOT = _THIS.parents[6]
sys.path.insert(0, str(_DEEPSPEED_ROOT))
sys.path.insert(0, str(_REPO_ROOT / "third-party" / "transformers" / "src"))

from deepspeed.runtime.hs_offload.anchor_delta import (
    AnchorDeltaLayerPolicy,
    anchor_delta_score_no_rope_reference,
    anchor_delta_value_p_delta_reference,
    dequantize_delta_int4,
    llama_rope_score_reference,
    pack_int4_twos_complement,
    quantize_delta_int4,
    tensor_error_metrics,
    unpack_int4_twos_complement,
)


@contextmanager
def patched_env(**updates):
    old = {key: os.environ.get(key) for key in updates}
    try:
        for key, value in updates.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = str(value)
        yield
    finally:
        for key, value in old.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


class AnchorDeltaInt4Tests(unittest.TestCase):
    def test_int4_twos_complement_pack_unpack_edges_and_odd_count(self):
        q = torch.tensor([-8, -7, -1, 0, 1, 6, 7], dtype=torch.int8)
        packed = pack_int4_twos_complement(q)

        self.assertEqual(packed.dtype, torch.uint8)
        self.assertEqual(packed.numel(), 4)
        self.assertEqual(unpack_int4_twos_complement(packed, q.numel()).tolist(), q.tolist())

        with self.assertRaises(ValueError):
            pack_int4_twos_complement(torch.tensor([-9], dtype=torch.int8))
        with self.assertRaises(ValueError):
            pack_int4_twos_complement(torch.tensor([8], dtype=torch.int8))

    def test_symmetric_block_quantization_shapes_range_and_zero_block(self):
        torch.manual_seed(7)
        delta = torch.randn(70, 67, dtype=torch.float32) * 0.2
        packed, scales = quantize_delta_int4(delta, token_block_size=64, dim_block_size=64)
        q = unpack_int4_twos_complement(packed, delta.numel())
        decoded = dequantize_delta_int4(
            packed,
            scales,
            token_count=70,
            hidden_dim=67,
            token_block_size=64,
            dim_block_size=64,
            dtype=torch.float32,
        )

        self.assertEqual(tuple(scales.shape), (2, 2))
        self.assertGreaterEqual(q.min().item(), -8)
        self.assertLessEqual(q.max().item(), 7)
        self.assertLessEqual(
            torch.max(torch.abs(decoded - delta)).item(),
            scales.float().max().item() * 0.6 + 1e-3,
        )

        zeros = torch.zeros(3, 5, dtype=torch.float32)
        packed_zero, scales_zero = quantize_delta_int4(zeros, token_block_size=64, dim_block_size=64)
        self.assertEqual(tuple(scales_zero.shape), (1, 1))
        self.assertGreater(scales_zero.item(), 0)
        self.assertEqual(
            torch.count_nonzero(unpack_int4_twos_complement(packed_zero, zeros.numel())).item(),
            0,
        )

    def test_anchor_policy_prefix_interval_explicit_last_and_nearest_ref(self):
        policy = AnchorDeltaLayerPolicy(
            num_layers=10,
            exact_prefix=2,
            anchor_interval=3,
            explicit_exact_layers=(6,),
            exact_last_layers=2,
        )

        self.assertEqual(policy.anchor_layers(), (0, 1, 2, 5, 6, 8, 9))
        self.assertTrue(policy.is_anchor_layer(0))
        self.assertTrue(policy.is_anchor_layer(8))
        self.assertFalse(policy.is_anchor_layer(7))
        self.assertEqual(policy.ref_layer_idx(7), 6)

    def test_anchor_delta_codec_roundtrip(self):
        try:
            from deepspeed.runtime.hs_offload import codecs
        except Exception as exc:
            self.skipTest(f"codec registry import unavailable in this environment: {exc}")

        with patched_env(
            HS_AD_EXACT_PREFIX="1",
            HS_AD_ANCHOR_INTERVAL="0",
            HS_AD_EXACT_LAST_LAYERS="0",
            HS_AD_EXACT_LAYERS="",
            HS_AD_TOKEN_BLOCK_SIZE="4",
            HS_AD_DIM_BLOCK_SIZE="4",
        ):
            codec_cls = codecs.CODEC_REGISTRY["anchor_delta_int4"]
            codec = codec_cls(hidden_dim=9, chunk_tokens=5, num_layers=4)

            torch.manual_seed(11)
            anchor = torch.randn(5, 9, dtype=torch.float16)
            delta = (torch.randn(5, 9, dtype=torch.float16) * 0.05).contiguous()
            current = (anchor + delta).contiguous()

            encoded_anchor = codec.encode(anchor, layer_idx=0, global_block_id=123)
            decoded_anchor = codec.decode(encoded_anchor.payload, None, layer_idx=0, global_block_id=123)
            self.assertTrue(torch.equal(decoded_anchor, anchor.contiguous()))

            encoded_delta = codec.encode(
                current,
                layer_idx=2,
                global_block_id=123,
                ref_chunk=anchor,
                ref_layer_idx=0,
            )
            decoded_current = codec.decode(encoded_delta.payload, anchor, layer_idx=2, global_block_id=123)
            metrics = tensor_error_metrics(decoded_current, current)

            self.assertEqual(encoded_anchor.codec_metadata["is_anchor"], 1)
            self.assertEqual(encoded_delta.codec_metadata["is_anchor"], 0)
            self.assertEqual(encoded_delta.codec_metadata["ref_layer_idx"], 0)
            self.assertLess(metrics["max_abs"], 0.02)
            self.assertLess(metrics["rel_l2"], 0.02)

    def test_value_p_delta_reference_shapes(self):
        torch.manual_seed(19)
        tokens = 7
        hidden_dim = 11
        heads = 3
        q_len = 2
        delta = torch.randn(tokens, hidden_dim, dtype=torch.float16)
        probs_3d = torch.softmax(torch.randn(heads, q_len, tokens, dtype=torch.float16), dim=-1)
        probs_4d = probs_3d.unsqueeze(0).repeat(2, 1, 1, 1).contiguous()

        got_3d = anchor_delta_value_p_delta_reference(probs_3d, delta)
        got_4d = anchor_delta_value_p_delta_reference(probs_4d, delta)

        self.assertEqual(tuple(got_3d.shape), (heads, q_len, hidden_dim))
        self.assertEqual(tuple(got_4d.shape), (2, heads, q_len, hidden_dim))
        self.assertTrue(torch.allclose(got_3d, torch.matmul(probs_3d.float(), delta.float())))
        self.assertTrue(torch.allclose(got_4d[0], got_3d))

    @unittest.skipIf(not torch.cuda.is_available(), "CUDA is not available")
    def test_cuda_value_p_delta_matches_torch_dequant_random_delta(self):
        try:
            from deepspeed.runtime.hs_offload.anchor_delta_cuda import load_anchor_delta_int4_cuda
        except Exception as exc:
            self.skipTest(f"anchor_delta CUDA loader import unavailable: {exc}")
        cuda_mod = load_anchor_delta_int4_cuda(verbose=True)
        if cuda_mod is None or not hasattr(cuda_mod, "anchor_delta_value_p_delta"):
            self.skipTest("anchor_delta_value_p_delta CUDA extension is not built")

        torch.manual_seed(23)
        tokens = 67
        hidden_dim = 257
        heads = 4
        q_len = 1
        delta = (torch.randn(tokens, hidden_dim, device="cuda", dtype=torch.float16) * 0.15).contiguous()
        packed, scales = quantize_delta_int4(delta, token_block_size=64, dim_block_size=64)
        probs = torch.softmax(torch.randn(1, heads, q_len, tokens, device="cuda", dtype=torch.float16), dim=-1).contiguous()
        delta_dequant = dequantize_delta_int4(
            packed,
            scales,
            token_count=tokens,
            hidden_dim=hidden_dim,
            token_block_size=64,
            dim_block_size=64,
            dtype=torch.float16,
        )

        got = cuda_mod.anchor_delta_value_p_delta(probs, packed, scales, tokens, hidden_dim, 64, 64)
        ref = anchor_delta_value_p_delta_reference(probs, delta_dequant)
        metrics = tensor_error_metrics(got, ref)
        self.assertLessEqual(metrics["max_abs"], 2e-3)
        self.assertLessEqual(metrics["rel_l2"], 5e-4)

    @unittest.skipIf(not torch.cuda.is_available(), "CUDA is not available")
    def test_cuda_value_p_delta_block64_fast_path_matches_torch_dequant(self):
        try:
            from deepspeed.runtime.hs_offload.anchor_delta_cuda import load_anchor_delta_int4_cuda
        except Exception as exc:
            self.skipTest(f"anchor_delta CUDA loader import unavailable: {exc}")
        cuda_mod = load_anchor_delta_int4_cuda(verbose=True)
        if cuda_mod is None or not hasattr(cuda_mod, "anchor_delta_value_p_delta"):
            self.skipTest("anchor_delta_value_p_delta CUDA extension is not built")

        torch.manual_seed(31)
        tokens = 70
        hidden_dim = 256
        heads = 8
        q_len = 1
        delta = (torch.randn(tokens, hidden_dim, device="cuda", dtype=torch.float16) * 0.1).contiguous()
        packed, scales = quantize_delta_int4(delta, token_block_size=64, dim_block_size=64)
        probs = torch.softmax(torch.randn(1, heads, q_len, tokens, device="cuda", dtype=torch.float16), dim=-1).contiguous()
        delta_dequant = dequantize_delta_int4(
            packed,
            scales,
            token_count=tokens,
            hidden_dim=hidden_dim,
            token_block_size=64,
            dim_block_size=64,
            dtype=torch.float16,
        )

        got = cuda_mod.anchor_delta_value_p_delta(probs, packed, scales, tokens, hidden_dim, 64, 64)
        ref = anchor_delta_value_p_delta_reference(probs, delta_dequant)
        metrics = tensor_error_metrics(got, ref)
        self.assertLessEqual(metrics["max_abs"], 2e-3)
        self.assertLessEqual(metrics["rel_l2"], 5e-4)

    @unittest.skipIf(not torch.cuda.is_available(), "CUDA is not available")
    def test_cuda_value_p_delta_matches_torch_real_codec_payload(self):
        try:
            from deepspeed.runtime.hs_offload import codecs
            from deepspeed.runtime.hs_offload.anchor_delta_cuda import load_anchor_delta_int4_cuda
        except Exception as exc:
            self.skipTest(f"anchor_delta imports unavailable: {exc}")
        cuda_mod = load_anchor_delta_int4_cuda(verbose=True)
        if cuda_mod is None or not hasattr(cuda_mod, "anchor_delta_value_p_delta"):
            self.skipTest("anchor_delta_value_p_delta CUDA extension is not built")

        with patched_env(
            HS_AD_EXACT_PREFIX="1",
            HS_AD_ANCHOR_INTERVAL="0",
            HS_AD_EXACT_LAST_LAYERS="0",
            HS_AD_EXACT_LAYERS="",
            HS_AD_TOKEN_BLOCK_SIZE="64",
            HS_AD_DIM_BLOCK_SIZE="64",
        ):
            torch.manual_seed(29)
            tokens = 65
            hidden_dim = 129
            heads = 2
            q_len = 1
            codec = codecs.CODEC_REGISTRY["anchor_delta_int4"](hidden_dim=hidden_dim, chunk_tokens=tokens, num_layers=4)
            anchor = torch.randn(tokens, hidden_dim, device="cuda", dtype=torch.float16)
            delta = (torch.randn(tokens, hidden_dim, device="cuda", dtype=torch.float16) * 0.05).contiguous()
            current = (anchor + delta).contiguous()
            encoded = codec.encode(current, layer_idx=2, global_block_id=7, ref_chunk=anchor, ref_layer_idx=0)
            meta = codec.payload_metadata(encoded.payload)
            scales = encoded.payload[meta.scale_offset: meta.scale_offset + meta.scale_bytes].contiguous().view(torch.float16).reshape(
                meta.num_token_blocks,
                meta.num_dim_blocks,
            )
            packed = encoded.payload[meta.q4_offset: meta.q4_offset + meta.q4_bytes].contiguous().view(torch.uint8)
            probs = torch.softmax(torch.randn(1, heads, q_len, tokens, device="cuda", dtype=torch.float16), dim=-1).contiguous()

            got = cuda_mod.anchor_delta_value_p_delta(
                probs,
                packed,
                scales,
                int(meta.token_count),
                int(meta.hidden_dim),
                int(meta.token_block_size),
                int(meta.dim_block_size),
            )
            ref = anchor_delta_value_p_delta_reference(probs, codec.decode_delta(encoded.payload))
            metrics = tensor_error_metrics(got, ref)
            self.assertLessEqual(metrics["max_abs"], 2e-3)
            self.assertLessEqual(metrics["rel_l2"], 5e-4)

    @unittest.skipIf(not torch.cuda.is_available(), "CUDA is not available")
    def test_cuda_score_no_rope_block64_fast_path_matches_torch_hidden_coeff(self):
        try:
            from deepspeed.runtime.hs_offload.anchor_delta_cuda import load_anchor_delta_int4_cuda
        except Exception as exc:
            self.skipTest(f"anchor_delta CUDA loader import unavailable: {exc}")
        cuda_mod = load_anchor_delta_int4_cuda(verbose=True)
        if cuda_mod is None or not hasattr(cuda_mod, "anchor_delta_score_no_rope"):
            self.skipTest("anchor_delta_score_no_rope CUDA extension is not built")

        torch.manual_seed(37)
        tokens = 70
        hidden_dim = 256
        heads = 8
        anchor = torch.randn(tokens, hidden_dim, device="cuda", dtype=torch.float16).contiguous()
        delta = (torch.randn(tokens, hidden_dim, device="cuda", dtype=torch.float16) * 0.1).contiguous()
        packed, scales = quantize_delta_int4(delta, token_block_size=64, dim_block_size=64)
        coeff = torch.randn(heads, hidden_dim, device="cuda", dtype=torch.float32).contiguous()
        delta_dequant = dequantize_delta_int4(
            packed,
            scales,
            token_count=tokens,
            hidden_dim=hidden_dim,
            token_block_size=64,
            dim_block_size=64,
            dtype=torch.float16,
        )

        got = cuda_mod.anchor_delta_score_no_rope(anchor, packed, scales, coeff, tokens, hidden_dim, 64, 64)
        ref = torch.matmul(coeff.float(), (anchor.float() + delta_dequant.float()).transpose(0, 1))
        metrics = tensor_error_metrics(got, ref)
        self.assertLessEqual(metrics["max_abs"], 2e-3)
        self.assertLessEqual(metrics["rel_l2"], 1e-4)

    def test_opt_no_rope_score_formula_matches_reconstructed_hidden_projection(self):
        torch.manual_seed(13)
        tokens = 6
        hidden_dim = 8
        num_heads = 2
        head_dim = 4
        anchor = torch.randn(tokens, hidden_dim)
        delta = torch.randn(tokens, hidden_dim) * 0.1
        wk = torch.randn(num_heads * head_dim, hidden_dim)
        bias = torch.randn(num_heads * head_dim)
        query = torch.randn(num_heads, head_dim)

        got = anchor_delta_score_no_rope_reference(anchor, delta, wk, query, num_heads, head_dim, bias=bias)

        reconstructed = anchor + delta
        k = F.linear(reconstructed, wk, bias).view(tokens, num_heads, head_dim).transpose(0, 1)
        ref = torch.einsum("hd,htd->ht", query, k)
        self.assertTrue(torch.allclose(got, ref, atol=1e-5, rtol=1e-5))

    def test_llama_rope_score_reference_matches_local_apply_rotary_semantics(self):
        from transformers.models.llama.modeling_llama import apply_rotary_pos_emb

        torch.manual_seed(17)
        batch = 1
        tokens = 5
        hidden_dim = 8
        num_heads = 2
        num_key_value_heads = 2
        num_key_value_groups = 1
        head_dim = 4

        hidden = torch.randn(batch, tokens, hidden_dim)
        wk = torch.randn(num_key_value_heads * head_dim, hidden_dim)
        query = torch.randn(batch, num_heads, 1, head_dim)
        position_ids = torch.arange(tokens).unsqueeze(0)

        inv_freq = 1.0 / (10000 ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        freqs = torch.einsum("i,j->ij", torch.arange(tokens, dtype=torch.float32), inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        cos = emb.cos()[None, None, :, :]
        sin = emb.sin()[None, None, :, :]

        got = llama_rope_score_reference(
            hidden,
            wk,
            query,
            cos,
            sin,
            position_ids,
            apply_rotary_pos_emb,
            num_heads=num_heads,
            num_key_value_heads=num_key_value_heads,
            num_key_value_groups=num_key_value_groups,
            head_dim=head_dim,
        )

        projected = F.linear(hidden, wk).view(batch, tokens, num_key_value_heads, head_dim).transpose(1, 2)
        _, k_rope = apply_rotary_pos_emb(projected, projected, cos, sin, position_ids)
        ref = torch.matmul(query, k_rope.transpose(2, 3)).float() / math.sqrt(head_dim)
        self.assertTrue(torch.allclose(got, ref, atol=1e-5, rtol=1e-5))


if __name__ == "__main__":
    unittest.main()
