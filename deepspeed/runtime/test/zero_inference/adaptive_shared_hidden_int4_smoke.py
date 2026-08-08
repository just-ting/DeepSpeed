import math
import os
from types import SimpleNamespace
from typing import Dict, Iterable, Optional, Sequence, Tuple

import torch

from deepspeed.runtime.hs_offload.ash_static import (
    ash_static_decode_all_layers,
    ash_static_decode_layer,
    encode_hidden_into_ash_static_layout,
    initialize_ash_static_storage,
    resolve_ash_source,
    select_split_group_indices_by_error,
    update_ash_static_block,
    _relative_layout_error,
)
from deepspeed.runtime.hs_offload.config import HSOffloadConfig
from deepspeed.runtime.hs_offload.hidden_store import HSHiddenStore
from deepspeed.runtime.hs_offload.staging import GPUStageManager


def require_cuda() -> torch.device:
    if not torch.cuda.is_available():
        raise RuntimeError("adaptive_shared_hidden_int4_smoke requires CUDA")
    return torch.device("cuda", torch.cuda.current_device())


def make_hidden(batch: int, layers: int, seq_len: int, hidden_dim: int, *, prefix_layers: int, base_group_size: int) -> torch.Tensor:
    g = torch.Generator(device="cpu")
    g.manual_seed(20260620 + batch * 13 + layers * 17 + seq_len)
    hidden = torch.empty((batch, layers, seq_len, hidden_dim), dtype=torch.float16, device="cpu")
    if prefix_layers > 0:
        hidden[:, :prefix_layers].normal_(mean=0.0, std=0.7, generator=g)
    for base_start in range(prefix_layers, layers, base_group_size):
        base_end = min(layers, base_start + base_group_size)
        direction = torch.randn((batch, seq_len, hidden_dim), dtype=torch.float32, generator=g)
        direction = direction / torch.linalg.vector_norm(direction, dim=-1, keepdim=True).clamp_min(1e-6)
        for layer in range(base_start, base_end):
            local = layer - base_start
            mag = (1.0 + 0.25 * local + 0.03 * torch.arange(seq_len, dtype=torch.float32)).reshape(1, seq_len, 1)
            noise = 0.01 * torch.randn((batch, seq_len, hidden_dim), dtype=torch.float32, generator=g)
            hidden[:, layer].copy_((mag * direction + noise).to(torch.float16))
    return hidden.to(require_cuda())


def assert_close(actual: torch.Tensor, expected: torch.Tensor, *, name: str, atol: float, rel_l2: float) -> Dict[str, float]:
    err = _relative_layout_error(actual, expected)
    if err["max_abs"] > atol or err["rel_l2"] > rel_l2:
        raise AssertionError(f"{name}: max_abs={err['max_abs']:.6g}, rel_l2={err['rel_l2']:.6g}")
    return err


def build_direct_layout(
    hidden: torch.Tensor,
    *,
    prefix_layers: int,
    base_group_size: int,
    split_group_size: int,
    split_group_indices: Optional[Sequence[int]],
    split_topk: int,
    block_tokens: int,
    quant_group_size: int,
    prefix_fp16: bool = False,
    direction_fp16: bool = False,
    max_seq_len: Optional[int] = None,
):
    if split_group_indices is None:
        split_group_indices = select_split_group_indices_by_error(
            hidden,
            prefix_layers=prefix_layers,
            base_group_size=base_group_size,
            split_group_size=split_group_size,
            split_topk=split_topk,
        )
    layout = initialize_ash_static_storage(
        batch_size=int(hidden.size(0)),
        num_layers=int(hidden.size(1)),
        seq_len=int(hidden.size(2)),
        hidden_dim=int(hidden.size(3)),
        prefix_layers=prefix_layers,
        base_group_size=base_group_size,
        split_group_size=split_group_size,
        split_group_indices=tuple(split_group_indices),
        block_tokens=block_tokens,
        quant_group_size=quant_group_size,
        prefix_fp16=prefix_fp16,
        direction_fp16=direction_fp16,
        max_seq_len=max_seq_len if max_seq_len is not None else int(hidden.size(2)),
        device=hidden.device,
    )
    encode_hidden_into_ash_static_layout(layout, hidden, seq_len=int(hidden.size(2)))
    return layout


def check_lookup(layout, *, expected_regions: Dict[int, str]) -> None:
    for layer, expected in expected_regions.items():
        region, physical_gid, local_layer = resolve_ash_source(layout, layer)
        if region != expected:
            raise AssertionError(f"layer {layer} expected {expected}, got {region}")
        if physical_gid < 0 or local_layer < 0:
            raise AssertionError(f"layer {layer} resolved invalid source {(region, physical_gid, local_layer)}")


def run_layout_case(
    name: str,
    *,
    batch: int,
    layers: int,
    seq_len: int,
    prefix_layers: int,
    base_group_size: int,
    split_group_size: int,
    split_group_indices: Optional[Tuple[int, ...]],
    split_topk: int = 0,
    block_tokens: int = 4,
    hidden_dim: int = 32,
    quant_group_size: int = 8,
    prefix_fp16: bool = False,
    direction_fp16: bool = False,
) -> Tuple[Dict[str, float], Dict[str, float], object]:
    hidden = make_hidden(batch, layers, seq_len, hidden_dim, prefix_layers=prefix_layers, base_group_size=base_group_size)
    layout = build_direct_layout(
        hidden,
        prefix_layers=prefix_layers,
        base_group_size=base_group_size,
        split_group_size=split_group_size,
        split_group_indices=split_group_indices,
        split_topk=split_topk,
        block_tokens=block_tokens,
        quant_group_size=quant_group_size,
        prefix_fp16=prefix_fp16,
        direction_fp16=direction_fp16,
    )
    layout.validate(require_cuda=True)
    if prefix_fp16 and layout.prefix_fp16.numel() == 0:
        raise AssertionError(f"{name}: exact prefix payload was not allocated")
    if direction_fp16 and (
        layout.normal_direction_fp16.numel() + layout.split_direction_fp16.numel() == 0
    ):
        raise AssertionError(f"{name}: exact direction payload was not allocated")
    py_all = ash_static_decode_all_layers(layout, use_cuda=False, output_dtype=torch.float16)
    if prefix_fp16:
        assert_close(py_all[:, :prefix_layers], hidden[:, :prefix_layers], name=f"{name} exact_prefix", atol=0.0, rel_l2=0.0)
    cu_all = ash_static_decode_all_layers(layout, use_cuda=True, output_dtype=torch.float16)
    cuda_err = assert_close(cu_all, py_all, name=f"{name} cuda_decode_vs_python_reference", atol=2e-3, rel_l2=2e-3)
    raw_err = assert_close(py_all, hidden, name=f"{name} static_decode_vs_raw_hidden_reference", atol=0.20, rel_l2=0.20)
    for layer in range(layers):
        cu_layer = ash_static_decode_layer(layout, layer, use_cuda=True, output_dtype=torch.float16)
        assert_close(cu_layer, py_all[:, layer], name=f"{name} layer {layer}", atol=2e-3, rel_l2=2e-3)
    return cuda_err, raw_err, layout


def test_lookup_and_decode_cases() -> Tuple[Dict[str, float], Dict[str, float]]:
    aggregate_cuda = {"max_abs": 0.0, "rel_l2": 0.0}
    aggregate_raw = {"max_abs": 0.0, "rel_l2": 0.0}

    def update(errs, err):
        errs["max_abs"] = max(errs["max_abs"], err["max_abs"])
        errs["rel_l2"] = max(errs["rel_l2"], err["rel_l2"])

    cases = [
        ("prefix_only", dict(batch=1, layers=3, seq_len=7, prefix_layers=3, base_group_size=4, split_group_size=2, split_group_indices=())),
        ("prefix_layers_0", dict(batch=1, layers=4, seq_len=9, prefix_layers=0, base_group_size=4, split_group_size=2, split_group_indices=())),
        ("no_split_normal", dict(batch=2, layers=7, seq_len=6, prefix_layers=1, base_group_size=3, split_group_size=1, split_group_indices=())),
        ("one_split", dict(batch=1, layers=8, seq_len=10, prefix_layers=2, base_group_size=4, split_group_size=2, split_group_indices=(0,))),
        ("multiple_split", dict(batch=2, layers=12, seq_len=13, prefix_layers=2, base_group_size=4, split_group_size=2, split_group_indices=(0, 1))),
        ("topk_split_selection", dict(batch=2, layers=10, seq_len=8, prefix_layers=2, base_group_size=4, split_group_size=2, split_group_indices=None, split_topk=1)),
        ("ablation_A_direction_fp16", dict(batch=1, layers=8, seq_len=10, prefix_layers=2, base_group_size=4, split_group_size=2, split_group_indices=(0,), direction_fp16=True)),
        ("ablation_B_prefix_fp16", dict(batch=1, layers=8, seq_len=10, prefix_layers=2, base_group_size=4, split_group_size=2, split_group_indices=(0,), prefix_fp16=True)),
        ("ablation_AB_fp16", dict(batch=1, layers=8, seq_len=10, prefix_layers=2, base_group_size=4, split_group_size=2, split_group_indices=(0,), prefix_fp16=True, direction_fp16=True)),
    ]
    for name, kwargs in cases:
        cuda_err, raw_err, layout = run_layout_case(name, **kwargs)
        update(aggregate_cuda, cuda_err)
        update(aggregate_raw, raw_err)

    _, _, layout = run_layout_case(
        "lookup_regions",
        batch=1,
        layers=8,
        seq_len=9,
        prefix_layers=2,
        base_group_size=4,
        split_group_size=2,
        split_group_indices=(0,),
    )
    check_lookup(layout, expected_regions={0: "prefix", 1: "prefix", 2: "split", 3: "split", 4: "split", 6: "normal"})
    if layout.normal_mag.numel() > 0:
        if torch.count_nonzero(layout.normal_mag[:, :, :, 0, :]) == 0:
            raise AssertionError("normal leader magnitude slot was not written")
    if layout.split_mag.numel() > 0:
        if torch.count_nonzero(layout.split_mag[:, :, :, 0, :]) == 0:
            raise AssertionError("split leader magnitude slot was not written")
        if torch.count_nonzero(layout.split_mag[:, :, :, 1, :]) == 0:
            raise AssertionError("split follower magnitude slot was not written")
    return aggregate_cuda, aggregate_raw


def test_direct_update_partial_block() -> Dict[str, float]:
    hidden = make_hidden(2, 6, 11, 32, prefix_layers=1, base_group_size=3)
    layout = initialize_ash_static_storage(
        batch_size=2,
        num_layers=6,
        seq_len=0,
        hidden_dim=32,
        prefix_layers=1,
        base_group_size=3,
        split_group_size=1,
        split_group_indices=(0,),
        block_tokens=4,
        quant_group_size=8,
        max_seq_len=11,
        device=hidden.device,
    )
    for block_idx in range(math.ceil(hidden.size(2) / 4)):
        start = block_idx * 4
        end = min(hidden.size(2), start + 4)
        update_ash_static_block(layout, hidden[:, :, start:end], block_idx=block_idx, valid_tokens=end - start)
    layout.seq_len = int(hidden.size(2))
    decoded = ash_static_decode_all_layers(layout, use_cuda=True, output_dtype=torch.float16)
    return assert_close(decoded, hidden, name="direct_static_update_vs_raw_hidden_reference", atol=0.20, rel_l2=0.20)


def test_hidden_store_and_staging() -> Tuple[Dict[str, float], Dict[str, float], Dict[str, float]]:
    os.environ["HS_ASH_STATIC_COMPARE"] = "1"
    os.environ["HS_ASH_STATIC_STRICT"] = "0"
    cfg = HSOffloadConfig(
        enabled=True,
        max_gen_len=16,
        store_dtype=torch.float16,
        device="cuda",
        block_size=4,
        codec_name="adaptive_shared_hidden_int4",
        hidden_dim=32,
        num_layers=6,
        ash_prefix_layers=1,
        ash_base_group_size=3,
        ash_split_group_size=1,
        ash_split_topk=1,
        ash_quant_group_size=8,
        compressed_staging=False,
    )
    store = HSHiddenStore(cfg)
    hidden = make_hidden(2, 6, 7, 32, prefix_layers=1, base_group_size=3)
    for layer in range(6):
        store.append_prefill(layer, hidden[:, layer])
    if store.ash_static_layout is None:
        raise AssertionError("hidden store did not initialize ASH static layout")
    if any(len(chunks) != 0 for batches in store.logical_chunks_by_batch.values() for chunks in batches):
        raise AssertionError("ASH static store should not create legacy encoded chunks")
    decoded_prefill = store.decode_ash_static_all_layers(use_cuda=True, output_dtype=torch.float16)
    prefill_err = assert_close(decoded_prefill, hidden, name="store_prefill_static_decode_vs_raw", atol=0.20, rel_l2=0.20)

    new_token = make_hidden(2, 6, 1, 32, prefix_layers=1, base_group_size=3)
    for layer in range(6):
        store.append_decode_token(layer, new_token[:, layer])
    full_hidden = torch.cat((hidden, new_token), dim=2)
    decoded_after_update = store.decode_ash_static_all_layers(use_cuda=True, output_dtype=torch.float16)
    update_err = assert_close(decoded_after_update, full_hidden, name="store_decode_update_vs_raw", atol=0.20, rel_l2=0.20)

    stage = GPUStageManager(cfg)
    past = store.get_past_hiddens(2)
    staged = stage.async_restore_and_decode(past, store.codec, decode_hidden=True)
    stage.sync_compute_stream(staged.slot_idx)
    torch.cuda.synchronize()
    layer_ref = ash_static_decode_layer(store.ash_static_layout, 2, use_cuda=True, output_dtype=torch.float16)
    stage_err = assert_close(staged.restored_hidden, layer_ref, name="staging_static_decode_layer", atol=2e-3, rel_l2=2e-3)
    summary = store.compression_summary()
    required = [
        "ash_static_blocks_encoded",
        "ash_static_prefix_blocks_encoded",
        "ash_static_normal_groups_encoded",
        "ash_static_split_groups_encoded",
        "ash_static_decode_layer_calls",
        "ash_static_decode_all_layers_calls",
        "ash_static_storage_bytes",
        "ash_static_input_hidden_bytes",
        "ash_static_compression_ratio",
        "ash_static_compare_count",
        "ash_static_compare_failures",
        "ash_static_compare_max_abs",
        "ash_static_compare_rel_l2",
    ]
    missing = [key for key in required if key not in summary]
    if missing:
        raise AssertionError(f"missing ASH static counters: {missing}")
    print("ash_static_profile_summary", {key: summary[key] for key in required})
    return prefill_err, update_err, stage_err


def main() -> None:
    torch.manual_seed(7)
    require_cuda()
    cuda_err, raw_err = test_lookup_and_decode_cases()
    direct_update_err = test_direct_update_partial_block()
    store_prefill_err, store_update_err, stage_err = test_hidden_store_and_staging()
    print(
        "cuda_decode_vs_python_reference "
        f"max_abs={cuda_err['max_abs']:.6g} rel_l2={cuda_err['rel_l2']:.6g}"
    )
    print(
        "static_decode_vs_raw_hidden_reference "
        f"max_abs={raw_err['max_abs']:.6g} rel_l2={raw_err['rel_l2']:.6g}"
    )
    print(
        "direct_static_update_vs_raw_hidden_reference "
        f"max_abs={direct_update_err['max_abs']:.6g} rel_l2={direct_update_err['rel_l2']:.6g}"
    )
    print(
        "hidden_store_static_decode_vs_raw_hidden_reference "
        f"prefill_max_abs={store_prefill_err['max_abs']:.6g} prefill_rel_l2={store_prefill_err['rel_l2']:.6g} "
        f"update_max_abs={store_update_err['max_abs']:.6g} update_rel_l2={store_update_err['rel_l2']:.6g}"
    )
    print(
        "staging_static_decode_layer "
        f"max_abs={stage_err['max_abs']:.6g} rel_l2={stage_err['rel_l2']:.6g}"
    )
    print("adaptive_shared_hidden_int4 static smoke passed")


if __name__ == "__main__":
    main()
