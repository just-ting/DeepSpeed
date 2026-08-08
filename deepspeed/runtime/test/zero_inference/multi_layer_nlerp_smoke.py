#!/usr/bin/env python3
import torch

from deepspeed.runtime.hs_offload.codecs import (
    ML_NLERP_HEADER_BYTES,
    MultiLayerNLERPCodec,
)


def assert_close(actual, expected, msg):
    if not torch.allclose(actual, expected, atol=0, rtol=0):
        diff = (actual.float() - expected.float()).abs().max().item()
        raise AssertionError(f"{msg}: max_abs={diff}")


def test_codec_math():
    torch.manual_seed(7)
    t, d = 5, 16
    codec = MultiLayerNLERPCodec(d, t, num_layers=7, layer_group_size=4, prefix_layers=2)

    exact = torch.randn(t, d, dtype=torch.float16)
    encoded_exact = codec.encode(exact, layer_idx=1, global_block_id=0)
    decoded_exact = codec.decode(encoded_exact.payload, None, layer_idx=1, global_block_id=0)
    assert_close(decoded_exact, exact.contiguous(), "exact prefix decode")

    chunks = {layer: torch.randn(t, d, dtype=torch.float16) for layer in (2, 3, 4, 5)}
    encoded = codec.encode_layer_group(chunks, global_block_id=0)
    dirs = [torch.nn.functional.normalize(chunks[layer].float(), p=2, dim=-1, eps=codec.eps) for layer in (2, 3, 4, 5)]
    manual_dir = torch.nn.functional.normalize(sum(dirs) / len(dirs), p=2, dim=-1, eps=codec.eps).to(torch.float16)
    for layer in (2, 3, 4, 5):
        anchor = None if layer == 2 else encoded[2].payload
        decoded = codec.decode(encoded[layer].payload, anchor, layer_idx=layer, global_block_id=0)
        manual_norm = torch.linalg.vector_norm(chunks[layer].float(), ord=2, dim=-1).to(torch.float16)
        manual = (manual_norm.float()[:, None] * manual_dir.float()).to(torch.float16)
        assert_close(decoded, manual, f"manual nlerp layer {layer}")

    partial = {layer: torch.randn(t, d, dtype=torch.float16) for layer in (6,)}
    encoded_partial = codec.encode_layer_group(partial, global_block_id=1)
    decoded_partial = codec.decode(encoded_partial[6].payload, None, layer_idx=6, global_block_id=1)
    partial_dir = torch.nn.functional.normalize(partial[6].float(), p=2, dim=-1, eps=codec.eps).to(torch.float16)
    partial_norm = torch.linalg.vector_norm(partial[6].float(), ord=2, dim=-1).to(torch.float16)
    partial_manual = (partial_norm.float()[:, None] * partial_dir.float()).to(torch.float16)
    assert_close(decoded_partial, partial_manual, "last partial group")


def test_store_accounting_if_cuda():
    if not torch.cuda.is_available():
        print("[skip] HSHiddenStore accounting smoke requires CUDA")
        return

    from deepspeed.runtime.hs_offload.config import HSOffloadConfig
    from deepspeed.runtime.hs_offload.hidden_store import HSHiddenStore

    torch.manual_seed(11)
    t, d, num_layers = 4, 8, 5
    cfg = HSOffloadConfig(
        enabled=True,
        max_gen_len=16,
        device="cpu",
        block_size=t,
        codec_name="multi_layer_nlerp",
        hidden_dim=d,
        num_layers=num_layers,
        nlerp_prefix_layers=1,
        nlerp_layer_group_size=4,
        async_store=False,
        async_compression=False,
    )
    store = HSHiddenStore(cfg)
    for layer in range(num_layers):
        store.append_prefill(layer, torch.randn(1, t, d, dtype=torch.float16, device="cuda"))

    exact_bytes = ML_NLERP_HEADER_BYTES + 2 * t * d
    leader_bytes = ML_NLERP_HEADER_BYTES + 2 * t + 2 * t * d
    follower_bytes = ML_NLERP_HEADER_BYTES + 2 * t
    expected = exact_bytes + leader_bytes + 3 * follower_bytes
    actual = store.cpu_encoded_bytes()
    if actual != expected:
        raise AssertionError(f"cpu_encoded_bytes mismatch: actual={actual}, expected={expected}")

    leader = store.logical_chunks_by_batch[1][0][0]
    for layer in (2, 3, 4):
        follower = store.logical_chunks_by_batch[layer][0][0]
        if follower.anchor is not leader.payload:
            raise AssertionError(f"follower layer {layer} does not reference the leader payload")

    for prefix in (0, 2, 4):
        for group_size in (2, 4, 8):
            cfg = HSOffloadConfig(
                enabled=True,
                max_gen_len=16,
                device="cpu",
                block_size=t,
                codec_name="multi_layer_nlerp",
                hidden_dim=d,
                num_layers=9,
                nlerp_prefix_layers=prefix,
                nlerp_layer_group_size=group_size,
                async_store=False,
                async_compression=False,
            )
            matrix_store = HSHiddenStore(cfg)
            for layer in range(9):
                matrix_store.append_prefill(layer, torch.randn(1, t, d, dtype=torch.float16, device="cuda"))
            for layer in range(9):
                past = matrix_store.get_past_hiddens(layer)
                if past is None or int(past.past_lens[0].item()) != t:
                    raise AssertionError(f"prefix={prefix}, group={group_size}, layer={layer} did not produce past hiddens")
            matrix_store.reset()


if __name__ == "__main__":
    test_codec_math()
    test_store_accounting_if_cuda()
    print("multi_layer_nlerp smoke passed")
