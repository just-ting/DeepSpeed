"""Phase 2.5 real-range verifier for hot INT4 hidden x INT4 W_K dots.

This script is verification-only. It JIT-loads the isolated Phase 2 CUDA
microkernel, then feeds it K=64 group pairs built from either:

* a caller-provided dump containing packed INT4 hidden/W_K groups, or
* an in-process OPT/LLaMA model pass where k_proj inputs are encoded through the
  active BlockW4A2 codec and k_proj.weight is quantized into the DeepSpeed INT4
  descriptor layout.

It does not modify the production BlockW4A2 kernels, default codec behavior, or
decode attention path.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import torch


TEST_DIR = Path(__file__).resolve().parent
DEEPSPEED_ROOT = Path(__file__).resolve().parents[4]
if str(TEST_DIR) not in sys.path:
    sys.path.insert(0, str(TEST_DIR))
if str(DEEPSPEED_ROOT) not in sys.path:
    sys.path.insert(0, str(DEEPSPEED_ROOT))

from test_hot_int4_integer_dot_cuda import (  # noqa: E402
    DEFAULT_BUILD_DIR,
    _compute_reference_bundle,
    _load_cuda_extension,
    _safe_rel_error,
    _with_metadata_dtype,
)
from test_hot_int4_integer_dot_production_layout import (  # noqa: E402
    GROUP_SIZE,
    QuantizedGroups,
    _bytes_to_fp16,
    _quantizer_config,
    _unpack_uint4_even_high_odd_low,
)
from deepspeed.inference.quantization.utils import Quantizer  # noqa: E402
from deepspeed.runtime.hs_offload.block_w4a2 import (  # noqa: E402
    build_block_w4a2_chunk_descriptor,
    build_reordered_ds_int4_descriptor,
)


DEFAULT_TEXT = (
    "DeepSpeed hidden-state offload verification prompt. "
    "The quick brown fox watches attention kernels, packed nibbles, and "
    "numerical cancellation with great patience. "
)


@dataclass
class GroupSources:
    layer_idx: torch.Tensor
    hidden_chunk_idx: torch.Tensor
    hidden_token_idx: torch.Tensor
    hidden_dim_group: torch.Tensor
    hidden_hot_block_ordinal: torch.Tensor
    weight_row: torch.Tensor
    weight_kv_head: torch.Tensor
    weight_head_offset: torch.Tensor
    weight_dim_group: torch.Tensor

    def to_cpu(self) -> "GroupSources":
        return GroupSources(
            layer_idx=self.layer_idx.detach().cpu(),
            hidden_chunk_idx=self.hidden_chunk_idx.detach().cpu(),
            hidden_token_idx=self.hidden_token_idx.detach().cpu(),
            hidden_dim_group=self.hidden_dim_group.detach().cpu(),
            hidden_hot_block_ordinal=self.hidden_hot_block_ordinal.detach().cpu(),
            weight_row=self.weight_row.detach().cpu(),
            weight_kv_head=self.weight_kv_head.detach().cpu(),
            weight_head_offset=self.weight_head_offset.detach().cpu(),
            weight_dim_group=self.weight_dim_group.detach().cpu(),
        )


@dataclass
class RealRangePairs:
    hidden: QuantizedGroups
    weight: QuantizedGroups
    sources: GroupSources
    data_source: str
    real_hidden_group_count: int
    real_weight_group_count: int
    layers_tested: tuple[int, ...]
    notes: tuple[str, ...] = ()


@dataclass
class RealRangeStats:
    compared_pairs: int
    max_abs_error: float
    mean_abs_error: float
    abs_p50: float
    abs_p95: float
    abs_p99: float
    abs_p999: float | str
    rel_mean: float
    rel_max: float
    rel_p95: float
    rel_p99: float
    max_abs_cuda_corr_fp32: float
    mean_abs_cuda_corr_fp32: float
    max_abs_corr_fp32_corr_fp64: float
    max_abs_corr_fp64_explicit_fp64: float
    cuda_matches_corr_fp32: bool
    passed: bool


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Verify the isolated hot INT4 CUDA dot microkernel on real model-range groups."
    )
    parser.add_argument("--model", type=Path, default=None, help="OPT/LLaMA model path for in-process sampling.")
    parser.add_argument(
        "--model-type",
        choices=("auto", "opt", "llama"),
        default="auto",
        help="Model family. auto uses config.model_type.",
    )
    parser.add_argument("--layer", type=int, default=0, help="Single layer index to sample when --layers is unset.")
    parser.add_argument(
        "--layers",
        type=str,
        default=None,
        help="Comma-separated layer indices to sample, for example '0,1,2'.",
    )
    parser.add_argument("--prompt-len", type=int, default=512)
    parser.add_argument("--prompt", type=str, default=DEFAULT_TEXT)
    parser.add_argument("--max-pairs", type=int, default=8192)
    parser.add_argument("--seed", type=int, default=202605)
    parser.add_argument("--outlier-k", type=int, default=1)
    parser.add_argument("--rescue-k", type=int, default=1)
    parser.add_argument("--metadata-dtype", choices=("fp16", "fp32"), default="fp16")
    parser.add_argument("--torch-dtype", choices=("fp16", "bf16", "fp32"), default="fp16")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument(
        "--model-device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="Where to load/run the model sampler. auto keeps the model on CPU to avoid CUDA OOM.",
    )
    parser.add_argument(
        "--activation-source",
        choices=("auto", "hook", "manual-layer0"),
        default="auto",
        help="How to obtain k_proj inputs. auto uses a light manual OPT layer-0 path when possible.",
    )
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--dump-path", type=Path, default=None, help="Load packed groups from a .pt dump.")
    parser.add_argument("--save-dump", type=Path, default=None, help="Optional .pt output for extracted real pairs.")
    parser.add_argument("--build-dir", type=Path, default=DEFAULT_BUILD_DIR)
    parser.add_argument("--clean-build", action="store_true")
    parser.add_argument("--verbose-build", action="store_true")
    parser.add_argument("--atol", type=float, default=1e-2)
    parser.add_argument("--rtol", type=float, default=1e-4)
    parser.add_argument("--cuda-corr-atol", type=float, default=1e-4)
    parser.add_argument("--cuda-corr-rtol", type=float, default=1e-5)
    return parser.parse_args()


def _torch_dtype(name: str) -> torch.dtype:
    if name == "fp16":
        return torch.float16
    if name == "bf16":
        return torch.bfloat16
    if name == "fp32":
        return torch.float32
    raise ValueError(f"Unsupported torch dtype: {name}")


def _resolve_model_device(args: argparse.Namespace, kernel_device: torch.device) -> torch.device:
    if args.model_device == "cpu":
        return torch.device("cpu")
    if args.model_device == "cuda":
        return kernel_device
    # The verifier kernel needs CUDA, but real model sampling does not. Keeping
    # the model on CPU makes the default opt-6.7b validation much less fragile.
    return torch.device("cpu")


def _parse_layers(args: argparse.Namespace) -> tuple[int, ...]:
    if args.layers is None:
        return (int(args.layer),)
    layers = tuple(int(part.strip()) for part in args.layers.split(",") if part.strip())
    if not layers:
        raise ValueError("--layers was provided but no layer indices were parsed.")
    return layers


def _as_meta(tensor: torch.Tensor, *, device: torch.device) -> torch.Tensor:
    return tensor.to(device=device).contiguous().view(-1, 1)


def _make_quantized_from_dump(prefix: str, dump: dict[str, Any], *, device: torch.device) -> QuantizedGroups:
    packed_key = f"{prefix}_packed"
    scale_key = f"{prefix}_stored_scale"
    min_key = f"{prefix}_min"
    for key in (packed_key, scale_key, min_key):
        if key not in dump:
            raise KeyError(f"Dump is missing required key {key!r}.")

    packed = dump[packed_key].to(device=device, dtype=torch.uint8).contiguous()
    if packed.dim() != 2 or int(packed.size(1)) != GROUP_SIZE // 2:
        raise ValueError(f"{packed_key} must have shape [N, {GROUP_SIZE // 2}], got {tuple(packed.shape)}.")

    return QuantizedGroups(
        q=_unpack_uint4_even_high_odd_low(packed),
        packed=packed,
        stored_scale=_as_meta(dump[scale_key], device=device),
        min_value=_as_meta(dump[min_key], device=device),
    )


def _empty_sources(num_pairs: int) -> GroupSources:
    values = torch.full((num_pairs,), -1, dtype=torch.int64)
    return GroupSources(
        layer_idx=values.clone(),
        hidden_chunk_idx=values.clone(),
        hidden_token_idx=values.clone(),
        hidden_dim_group=values.clone(),
        hidden_hot_block_ordinal=values.clone(),
        weight_row=values.clone(),
        weight_kv_head=values.clone(),
        weight_head_offset=values.clone(),
        weight_dim_group=values.clone(),
    )


def _sources_from_dump(dump: dict[str, Any], num_pairs: int) -> GroupSources:
    source = dump.get("sources")
    if not isinstance(source, dict):
        return _empty_sources(num_pairs)

    def field(name: str) -> torch.Tensor:
        value = source.get(name)
        if value is None:
            return torch.full((num_pairs,), -1, dtype=torch.int64)
        tensor = torch.as_tensor(value, dtype=torch.int64).view(-1)
        if int(tensor.numel()) < num_pairs:
            padded = torch.full((num_pairs,), -1, dtype=torch.int64)
            padded[: int(tensor.numel())] = tensor
            return padded
        return tensor[:num_pairs].contiguous()

    return GroupSources(
        layer_idx=field("layer_idx"),
        hidden_chunk_idx=field("hidden_chunk_idx"),
        hidden_token_idx=field("hidden_token_idx"),
        hidden_dim_group=field("hidden_dim_group"),
        hidden_hot_block_ordinal=field("hidden_hot_block_ordinal"),
        weight_row=field("weight_row"),
        weight_kv_head=field("weight_kv_head"),
        weight_head_offset=field("weight_head_offset"),
        weight_dim_group=field("weight_dim_group"),
    )


def _load_dump_pairs(args: argparse.Namespace, device: torch.device) -> RealRangePairs:
    if args.dump_path is None:
        raise ValueError("_load_dump_pairs requires --dump-path.")
    dump = torch.load(args.dump_path, map_location="cpu")
    if not isinstance(dump, dict):
        raise TypeError(f"Expected a dict dump from {args.dump_path}, got {type(dump)!r}.")

    hidden_all = _with_metadata_dtype(_make_quantized_from_dump("hidden", dump, device=device), args.metadata_dtype)
    weight_all = _with_metadata_dtype(_make_quantized_from_dump("weight", dump, device=device), args.metadata_dtype)
    total = min(int(hidden_all.packed.size(0)), int(weight_all.packed.size(0)))
    if total <= 0:
        raise ValueError("Dump contains no comparable group pairs.")
    count = min(total, int(args.max_pairs))

    hidden = QuantizedGroups(
        q=hidden_all.q[:count].contiguous(),
        packed=hidden_all.packed[:count].contiguous(),
        stored_scale=hidden_all.stored_scale[:count].contiguous(),
        min_value=hidden_all.min_value[:count].contiguous(),
    )
    weight = QuantizedGroups(
        q=weight_all.q[:count].contiguous(),
        packed=weight_all.packed[:count].contiguous(),
        stored_scale=weight_all.stored_scale[:count].contiguous(),
        min_value=weight_all.min_value[:count].contiguous(),
    )

    layers = dump.get("layers_tested", ())
    if isinstance(layers, torch.Tensor):
        layers_tuple = tuple(int(x) for x in layers.view(-1).tolist())
    else:
        layers_tuple = tuple(int(x) for x in layers) if layers else ()

    return RealRangePairs(
        hidden=hidden,
        weight=weight,
        sources=_sources_from_dump(dump, count),
        data_source=f"dump file: {args.dump_path}",
        real_hidden_group_count=int(hidden_all.packed.size(0)),
        real_weight_group_count=int(weight_all.packed.size(0)),
        layers_tested=layers_tuple,
        notes=("dump contents are caller-provided; this script verifies their packed q4/metadata numerics",),
    )


def _get_decoder_layers(model) -> list[Any]:
    if hasattr(model, "model") and hasattr(model.model, "decoder") and hasattr(model.model.decoder, "layers"):
        return list(model.model.decoder.layers)
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return list(model.model.layers)
    raise AttributeError("Unable to find decoder layers at model.model.decoder.layers or model.model.layers.")


def _resolve_model_type(model, requested: str) -> str:
    if requested != "auto":
        return requested
    model_type = str(getattr(getattr(model, "config", None), "model_type", "")).lower()
    if model_type.startswith("opt"):
        return "opt"
    if model_type.startswith("llama"):
        return "llama"
    raise ValueError(f"Could not infer supported model type from config.model_type={model_type!r}.")


def _make_inputs(tokenizer, args: argparse.Namespace, device: torch.device) -> dict[str, torch.Tensor]:
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token

    repeated = (args.prompt + " ") * max(4, int(args.prompt_len // 8) + 4)
    encoded = tokenizer(
        repeated,
        return_tensors="pt",
        truncation=True,
        max_length=int(args.prompt_len),
        padding="max_length",
    )
    input_ids = encoded["input_ids"][:, : int(args.prompt_len)].to(device=device)
    attention_mask = encoded.get("attention_mask")
    if attention_mask is not None:
        attention_mask = attention_mask[:, : int(args.prompt_len)].to(device=device)
    return {"input_ids": input_ids, "attention_mask": attention_mask}


def _capture_k_proj_input(model, layer, tokenizer, args: argparse.Namespace, device: torch.device) -> torch.Tensor:
    captures: list[torch.Tensor] = []

    def hook(_module, inputs) -> None:
        if not inputs:
            return
        captures.append(inputs[0].detach().to(device="cpu", dtype=torch.float16).contiguous())

    handle = layer.self_attn.k_proj.register_forward_pre_hook(hook)
    try:
        inputs = _make_inputs(tokenizer, args, device)
        kwargs = {"input_ids": inputs["input_ids"], "use_cache": False}
        if inputs["attention_mask"] is not None:
            kwargs["attention_mask"] = inputs["attention_mask"]
        with torch.no_grad():
            model(**kwargs)
    finally:
        handle.remove()

    if not captures:
        raise RuntimeError("k_proj forward_pre_hook did not capture any hidden states.")
    hidden = captures[0]
    if hidden.dim() == 3:
        hidden = hidden[0]
    if hidden.dim() != 2:
        raise RuntimeError(f"Expected captured k_proj input [seq, hidden], got shape={tuple(hidden.shape)}.")
    usable_tokens = (int(hidden.size(0)) // GROUP_SIZE) * GROUP_SIZE
    if usable_tokens <= 0:
        raise RuntimeError(
            f"Captured only {int(hidden.size(0))} tokens; need at least {GROUP_SIZE} for BlockW4A2 chunks."
        )
    return hidden[:usable_tokens].contiguous()


def _capture_opt_layer0_k_proj_input_manual(model, tokenizer, args: argparse.Namespace, device: torch.device) -> torch.Tensor:
    decoder = model.model.decoder
    layer0 = decoder.layers[0]
    inputs = _make_inputs(tokenizer, args, device)
    input_ids = inputs["input_ids"]
    attention_mask = inputs["attention_mask"]
    if attention_mask is None:
        attention_mask = torch.ones_like(input_ids)

    with torch.no_grad():
        inputs_embeds = decoder.embed_tokens(input_ids)
        pos_embeds = decoder.embed_positions(attention_mask, 0)
        if decoder.project_in is not None:
            inputs_embeds = decoder.project_in(inputs_embeds)
        hidden_states = inputs_embeds + pos_embeds
        if bool(getattr(layer0, "do_layer_norm_before", False)):
            hidden_states = layer0.self_attn_layer_norm(hidden_states)

    hidden = hidden_states[0].detach().to(device="cpu", dtype=torch.float16).contiguous()
    usable_tokens = (int(hidden.size(0)) // GROUP_SIZE) * GROUP_SIZE
    if usable_tokens <= 0:
        raise RuntimeError(
            f"Manual OPT layer-0 capture produced only {int(hidden.size(0))} tokens; "
            f"need at least {GROUP_SIZE}."
        )
    return hidden[:usable_tokens].contiguous()


def _capture_real_k_proj_input(
    *,
    model,
    model_type: str,
    layer,
    layer_idx: int,
    tokenizer,
    args: argparse.Namespace,
    model_device: torch.device,
) -> tuple[torch.Tensor, str]:
    source = args.activation_source
    if source == "auto":
        source = "manual-layer0" if model_type == "opt" and int(layer_idx) == 0 else "hook"
    if source == "manual-layer0":
        if model_type != "opt" or int(layer_idx) != 0:
            raise ValueError("--activation-source manual-layer0 is currently implemented only for OPT layer 0.")
        return _capture_opt_layer0_k_proj_input_manual(model, tokenizer, args, model_device), "manual OPT layer-0 k_proj input"
    return _capture_k_proj_input(model, layer, tokenizer, args, model_device), "forward hook k_proj input"


def _extract_hot_hidden_groups(
    hidden_states: torch.Tensor,
    *,
    layer_idx: int,
    num_layers: int,
    outlier_k: int,
    rescue_k: int,
    device: torch.device,
) -> tuple[QuantizedGroups, dict[str, torch.Tensor]]:
    from deepspeed.runtime.hs_offload.codecs import (  # noqa: WPS433,E402
        BlockAsymINT2Inner64DenseOutlierInt4Inner64TokenTop1FP16RescueCodec,
    )

    hidden_dim = int(hidden_states.size(1))
    if hidden_dim % GROUP_SIZE != 0:
        raise ValueError(f"hidden_dim={hidden_dim} must be divisible by {GROUP_SIZE}.")

    codec = BlockAsymINT2Inner64DenseOutlierInt4Inner64TokenTop1FP16RescueCodec(
        hidden_dim=hidden_dim,
        chunk_tokens=GROUP_SIZE,
        num_layers=max(1, int(num_layers)),
        group_size=GROUP_SIZE,
        token_block_size=GROUP_SIZE,
        outlier_k=int(outlier_k),
        rescue_k=int(rescue_k),
    )

    packed_groups: list[torch.Tensor] = []
    scales: list[torch.Tensor] = []
    mins: list[torch.Tensor] = []
    chunk_ids: list[int] = []
    token_ids: list[int] = []
    dim_groups: list[int] = []
    hot_ordinals: list[int] = []

    hidden_states = hidden_states.to(device=device, dtype=torch.float16).contiguous()
    num_chunks = int(hidden_states.size(0)) // GROUP_SIZE
    group_bytes = GROUP_SIZE // 2
    block_values = GROUP_SIZE * GROUP_SIZE

    for chunk_idx in range(num_chunks):
        token_start = chunk_idx * GROUP_SIZE
        chunk = hidden_states[token_start : token_start + GROUP_SIZE].contiguous()
        encoded = codec.encode(chunk, layer_idx=int(layer_idx), global_block_id=chunk_idx)
        payload = encoded.payload.contiguous()
        desc = build_block_w4a2_chunk_descriptor(
            payload=payload,
            actual_bytes=int(encoded.actual_bytes),
            hidden_dim=hidden_dim,
            chunk_tokens=GROUP_SIZE,
            outlier_k=int(codec.outlier_k),
            token_start=token_start,
            token_len=GROUP_SIZE,
            rescue_k=int(codec.rescue_k),
            token_block_size=GROUP_SIZE,
            dim_block_size=GROUP_SIZE,
        )
        if desc.num_int4_blocks <= 0:
            continue

        payload_scales = _bytes_to_fp16(
            payload[desc.int4_scale_offset : desc.int4_min_offset],
            desc.num_int4_blocks,
            GROUP_SIZE,
        )
        payload_mins = _bytes_to_fp16(
            payload[desc.int4_min_offset : desc.int4_payload_offset],
            desc.num_int4_blocks,
            GROUP_SIZE,
        )
        payload_packed = payload[
            desc.int4_payload_offset : desc.int2_scale_offset
        ].contiguous().view(torch.uint8).reshape(desc.num_int4_blocks, block_values // 2)

        hot_positions = torch.nonzero(desc.int4_block_ordinal[0] >= 0, as_tuple=False).flatten()
        for dim_group_tensor in hot_positions:
            dim_group = int(dim_group_tensor.item())
            hot_ordinal = int(desc.int4_block_ordinal[0, dim_group].item())
            block_packed = payload_packed[hot_ordinal]
            for token_offset in range(GROUP_SIZE):
                start = token_offset * group_bytes
                packed_groups.append(block_packed[start : start + group_bytes].view(1, group_bytes))
                scales.append(payload_scales[hot_ordinal, token_offset].view(1, 1))
                mins.append(payload_mins[hot_ordinal, token_offset].view(1, 1))
                chunk_ids.append(chunk_idx)
                token_ids.append(token_start + token_offset)
                dim_groups.append(dim_group)
                hot_ordinals.append(hot_ordinal)

    if not packed_groups:
        raise RuntimeError(
            "BlockW4A2 encoding produced no hot INT4 hidden groups. "
            "Try increasing --prompt-len or --outlier-k."
        )

    packed = torch.cat(packed_groups, dim=0).contiguous()
    hidden = QuantizedGroups(
        q=_unpack_uint4_even_high_odd_low(packed),
        packed=packed,
        stored_scale=torch.cat(scales, dim=0).contiguous(),
        min_value=torch.cat(mins, dim=0).contiguous(),
    )
    meta = {
        "chunk_idx": torch.tensor(chunk_ids, dtype=torch.int64),
        "token_idx": torch.tensor(token_ids, dtype=torch.int64),
        "dim_group": torch.tensor(dim_groups, dtype=torch.int64),
        "hot_block_ordinal": torch.tensor(hot_ordinals, dtype=torch.int64),
    }
    return hidden, meta


def _quantize_wk_descriptor(
    layer,
    config,
    *,
    device: torch.device,
) -> tuple[QuantizedGroups, dict[str, torch.Tensor]]:
    weight = layer.self_attn.k_proj.weight.detach().to(device=device, dtype=torch.float16).contiguous()
    if weight.dim() != 2:
        raise RuntimeError(f"k_proj.weight must be 2D, got shape={tuple(weight.shape)}.")
    out_dim = int(weight.size(0))
    hidden_dim = int(weight.size(1))
    if hidden_dim % GROUP_SIZE != 0:
        raise ValueError(f"k_proj input dim={hidden_dim} must be divisible by {GROUP_SIZE}.")

    num_attention_heads = int(getattr(config, "num_attention_heads"))
    num_key_value_heads = int(getattr(config, "num_key_value_heads", num_attention_heads))
    if out_dim % num_key_value_heads != 0:
        raise ValueError(f"k_proj out_dim={out_dim} is not divisible by num_key_value_heads={num_key_value_heads}.")
    head_dim = out_dim // num_key_value_heads

    quantizer = Quantizer(_quantizer_config())
    q_packed, q_scale, q_min = quantizer.quantize(weight)
    num_groups = hidden_dim // GROUP_SIZE
    q_packed = q_packed.contiguous().view(out_dim, num_groups * (GROUP_SIZE // 2))
    q_scale = q_scale.contiguous().view(out_dim, num_groups).to(torch.float16)
    q_min = q_min.contiguous().view(out_dim, num_groups).to(torch.float16)
    q = _unpack_uint4_even_high_odd_low(q_packed.reshape(-1, GROUP_SIZE // 2)).view(out_dim, num_groups, GROUP_SIZE)
    qsum = q.to(torch.int32).sum(dim=-1).contiguous()

    reordered = build_reordered_ds_int4_descriptor(
        q_packed=q_packed,
        q_scale=q_scale,
        q_min=q_min,
        qsum=qsum,
        num_key_value_heads=num_key_value_heads,
        head_dim=head_dim,
        group_size=GROUP_SIZE,
    )
    if reordered is None:
        raise RuntimeError("build_reordered_ds_int4_descriptor returned None for real k_proj.weight.")

    q_packed_reordered, q_scale_reordered, q_min_reordered, _qsum_reordered = reordered
    packed = q_packed_reordered.permute(0, 1, 3, 2).contiguous().reshape(-1, GROUP_SIZE // 2)
    scale = q_scale_reordered.contiguous().reshape(-1, 1)
    min_value = q_min_reordered.contiguous().reshape(-1, 1)

    kv_head = (
        torch.arange(num_key_value_heads, dtype=torch.int64)
        .view(num_key_value_heads, 1, 1)
        .expand(num_key_value_heads, num_groups, head_dim)
        .reshape(-1)
    )
    dim_group = (
        torch.arange(num_groups, dtype=torch.int64)
        .view(1, num_groups, 1)
        .expand(num_key_value_heads, num_groups, head_dim)
        .reshape(-1)
    )
    head_offset = (
        torch.arange(head_dim, dtype=torch.int64)
        .view(1, 1, head_dim)
        .expand(num_key_value_heads, num_groups, head_dim)
        .reshape(-1)
    )
    row = kv_head * head_dim + head_offset

    descriptor = QuantizedGroups(
        q=_unpack_uint4_even_high_odd_low(packed),
        packed=packed,
        stored_scale=scale,
        min_value=min_value,
    )
    meta = {
        "row": row,
        "kv_head": kv_head,
        "head_offset": head_offset,
        "dim_group": dim_group,
        "num_groups": torch.tensor([num_groups], dtype=torch.int64),
        "num_key_value_heads": torch.tensor([num_key_value_heads], dtype=torch.int64),
        "head_dim": torch.tensor([head_dim], dtype=torch.int64),
    }
    return descriptor, meta


def _sample_pairs(
    *,
    hidden: QuantizedGroups,
    hidden_meta: dict[str, torch.Tensor],
    weight: QuantizedGroups,
    weight_meta: dict[str, torch.Tensor],
    layer_idx: int,
    max_pairs: int,
    generator: torch.Generator,
    device: torch.device,
    metadata_dtype: str,
) -> RealRangePairs:
    hidden_count = int(hidden.packed.size(0))
    weight_count = int(weight.packed.size(0))
    if hidden_count <= 0 or weight_count <= 0:
        raise RuntimeError("Cannot sample pairs from empty hidden or weight groups.")

    hidden_dim_group = hidden_meta["dim_group"].view(-1).to(torch.int64)
    weight_dim_group = weight_meta["dim_group"].view(-1).to(torch.int64)
    by_dim_group: dict[int, torch.Tensor] = {}
    for dim_group in torch.unique(weight_dim_group).tolist():
        indices = torch.nonzero(weight_dim_group == int(dim_group), as_tuple=False).flatten()
        if int(indices.numel()) > 0:
            by_dim_group[int(dim_group)] = indices

    pair_count = min(int(max_pairs), max(1, hidden_count * max(1, weight_count // max(1, len(by_dim_group)))))
    hidden_perm = torch.randperm(hidden_count, generator=generator)
    hidden_indices: list[int] = []
    weight_indices: list[int] = []
    for pair_idx in range(pair_count):
        h_idx = int(hidden_perm[pair_idx % hidden_count].item())
        dim_group = int(hidden_dim_group[h_idx].item())
        choices = by_dim_group.get(dim_group)
        if choices is None or int(choices.numel()) == 0:
            continue
        w_choice = int(torch.randint(int(choices.numel()), (1,), generator=generator).item())
        hidden_indices.append(h_idx)
        weight_indices.append(int(choices[w_choice].item()))

    if not hidden_indices:
        raise RuntimeError("No hidden/W_K pairs could be sampled with matching dim_group ids.")

    h_idx = torch.tensor(hidden_indices, dtype=torch.long, device=device)
    w_idx = torch.tensor(weight_indices, dtype=torch.long, device=device)

    hidden_sample = _with_metadata_dtype(
        QuantizedGroups(
            q=hidden.q.to(device=device)[h_idx].contiguous(),
            packed=hidden.packed.to(device=device)[h_idx].contiguous(),
            stored_scale=hidden.stored_scale.to(device=device)[h_idx].contiguous(),
            min_value=hidden.min_value.to(device=device)[h_idx].contiguous(),
        ),
        metadata_dtype,
    )
    weight_sample = _with_metadata_dtype(
        QuantizedGroups(
            q=weight.q.to(device=device)[w_idx].contiguous(),
            packed=weight.packed.to(device=device)[w_idx].contiguous(),
            stored_scale=weight.stored_scale.to(device=device)[w_idx].contiguous(),
            min_value=weight.min_value.to(device=device)[w_idx].contiguous(),
        ),
        metadata_dtype,
    )

    h_idx_cpu = h_idx.detach().cpu()
    w_idx_cpu = w_idx.detach().cpu()
    sources = GroupSources(
        layer_idx=torch.full((len(hidden_indices),), int(layer_idx), dtype=torch.int64),
        hidden_chunk_idx=hidden_meta["chunk_idx"][h_idx_cpu].to(torch.int64),
        hidden_token_idx=hidden_meta["token_idx"][h_idx_cpu].to(torch.int64),
        hidden_dim_group=hidden_meta["dim_group"][h_idx_cpu].to(torch.int64),
        hidden_hot_block_ordinal=hidden_meta["hot_block_ordinal"][h_idx_cpu].to(torch.int64),
        weight_row=weight_meta["row"][w_idx_cpu].to(torch.int64),
        weight_kv_head=weight_meta["kv_head"][w_idx_cpu].to(torch.int64),
        weight_head_offset=weight_meta["head_offset"][w_idx_cpu].to(torch.int64),
        weight_dim_group=weight_meta["dim_group"][w_idx_cpu].to(torch.int64),
    )

    return RealRangePairs(
        hidden=hidden_sample,
        weight=weight_sample,
        sources=sources,
        data_source="in-process model sampling",
        real_hidden_group_count=hidden_count,
        real_weight_group_count=weight_count,
        layers_tested=(int(layer_idx),),
        notes=(),
    )


def _concat_pairs(parts: list[RealRangePairs], max_pairs: int) -> RealRangePairs:
    if not parts:
        raise RuntimeError("No real-range parts were collected.")

    hidden = QuantizedGroups(
        q=torch.cat([part.hidden.q for part in parts], dim=0),
        packed=torch.cat([part.hidden.packed for part in parts], dim=0),
        stored_scale=torch.cat([part.hidden.stored_scale for part in parts], dim=0),
        min_value=torch.cat([part.hidden.min_value for part in parts], dim=0),
    )
    weight = QuantizedGroups(
        q=torch.cat([part.weight.q for part in parts], dim=0),
        packed=torch.cat([part.weight.packed for part in parts], dim=0),
        stored_scale=torch.cat([part.weight.stored_scale for part in parts], dim=0),
        min_value=torch.cat([part.weight.min_value for part in parts], dim=0),
    )
    sources = GroupSources(
        layer_idx=torch.cat([part.sources.layer_idx for part in parts], dim=0),
        hidden_chunk_idx=torch.cat([part.sources.hidden_chunk_idx for part in parts], dim=0),
        hidden_token_idx=torch.cat([part.sources.hidden_token_idx for part in parts], dim=0),
        hidden_dim_group=torch.cat([part.sources.hidden_dim_group for part in parts], dim=0),
        hidden_hot_block_ordinal=torch.cat([part.sources.hidden_hot_block_ordinal for part in parts], dim=0),
        weight_row=torch.cat([part.sources.weight_row for part in parts], dim=0),
        weight_kv_head=torch.cat([part.sources.weight_kv_head for part in parts], dim=0),
        weight_head_offset=torch.cat([part.sources.weight_head_offset for part in parts], dim=0),
        weight_dim_group=torch.cat([part.sources.weight_dim_group for part in parts], dim=0),
    )

    total = int(hidden.packed.size(0))
    keep = min(total, int(max_pairs))
    if keep < total:
        hidden = QuantizedGroups(
            q=hidden.q[:keep].contiguous(),
            packed=hidden.packed[:keep].contiguous(),
            stored_scale=hidden.stored_scale[:keep].contiguous(),
            min_value=hidden.min_value[:keep].contiguous(),
        )
        weight = QuantizedGroups(
            q=weight.q[:keep].contiguous(),
            packed=weight.packed[:keep].contiguous(),
            stored_scale=weight.stored_scale[:keep].contiguous(),
            min_value=weight.min_value[:keep].contiguous(),
        )
        sources = GroupSources(
            layer_idx=sources.layer_idx[:keep].contiguous(),
            hidden_chunk_idx=sources.hidden_chunk_idx[:keep].contiguous(),
            hidden_token_idx=sources.hidden_token_idx[:keep].contiguous(),
            hidden_dim_group=sources.hidden_dim_group[:keep].contiguous(),
            hidden_hot_block_ordinal=sources.hidden_hot_block_ordinal[:keep].contiguous(),
            weight_row=sources.weight_row[:keep].contiguous(),
            weight_kv_head=sources.weight_kv_head[:keep].contiguous(),
            weight_head_offset=sources.weight_head_offset[:keep].contiguous(),
            weight_dim_group=sources.weight_dim_group[:keep].contiguous(),
        )

    layers = tuple(sorted({layer for part in parts for layer in part.layers_tested}))
    notes = tuple(note for part in parts for note in part.notes)
    return RealRangePairs(
        hidden=hidden,
        weight=weight,
        sources=sources,
        data_source="in-process model sampling",
        real_hidden_group_count=sum(part.real_hidden_group_count for part in parts),
        real_weight_group_count=sum(part.real_weight_group_count for part in parts),
        layers_tested=layers,
        notes=notes,
    )


def _load_model_pairs(args: argparse.Namespace, device: torch.device) -> RealRangePairs:
    if args.model is None:
        raise ValueError("Model mode requires --model, or use --dump-path for dump mode.")
    from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: WPS433,E402

    dtype = _torch_dtype(args.torch_dtype)
    tokenizer = AutoTokenizer.from_pretrained(
        str(args.model),
        trust_remote_code=bool(args.trust_remote_code),
    )
    model_device = _resolve_model_device(args, device)
    model = AutoModelForCausalLM.from_pretrained(
        str(args.model),
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
        trust_remote_code=bool(args.trust_remote_code),
    ).to(model_device)
    model.eval()

    model_type = _resolve_model_type(model, args.model_type)
    if model_type not in {"opt", "llama"}:
        raise ValueError(f"Unsupported model type for this verifier: {model_type}")

    layers = _get_decoder_layers(model)
    requested_layers = _parse_layers(args)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(args.seed))

    parts: list[RealRangePairs] = []
    capture_notes: list[str] = [f"model_device={model_device}", f"kernel_device={device}"]
    per_layer_pairs = max(1, (int(args.max_pairs) + len(requested_layers) - 1) // len(requested_layers))
    for layer_idx in requested_layers:
        if layer_idx < 0 or layer_idx >= len(layers):
            raise IndexError(f"layer {layer_idx} is outside available layer range [0, {len(layers) - 1}].")
        layer = layers[layer_idx]
        captured_hidden, capture_source = _capture_real_k_proj_input(
            model=model,
            model_type=model_type,
            layer=layer,
            layer_idx=layer_idx,
            tokenizer=tokenizer,
            args=args,
            model_device=model_device,
        )
        capture_notes.append(f"layer {layer_idx} activation_source={capture_source}")
        hidden_groups, hidden_meta = _extract_hot_hidden_groups(
            captured_hidden,
            layer_idx=layer_idx,
            num_layers=len(layers),
            outlier_k=int(args.outlier_k),
            rescue_k=int(args.rescue_k),
            device=model_device,
        )
        weight_groups, weight_meta = _quantize_wk_descriptor(layer, model.config, device=model_device)
        parts.append(
            _sample_pairs(
                hidden=hidden_groups,
                hidden_meta=hidden_meta,
                weight=weight_groups,
                weight_meta=weight_meta,
                layer_idx=layer_idx,
                max_pairs=per_layer_pairs,
                generator=generator,
                device=device,
                metadata_dtype=args.metadata_dtype,
            )
        )

    pairs = _concat_pairs(parts, int(args.max_pairs))
    return RealRangePairs(
        hidden=pairs.hidden,
        weight=pairs.weight,
        sources=pairs.sources,
        data_source=pairs.data_source,
        real_hidden_group_count=pairs.real_hidden_group_count,
        real_weight_group_count=pairs.real_weight_group_count,
        layers_tested=pairs.layers_tested,
        notes=tuple(capture_notes) + pairs.notes,
    )


def _quantile_value(values: torch.Tensor, q: float) -> float:
    if int(values.numel()) == 0:
        return 0.0
    return float(torch.quantile(values.float(), q).item())


def _fmt(value: float | str) -> str:
    if isinstance(value, str):
        return value
    return f"{value:.10e}"


def _range_behavior(max_abs: float, p99_abs: float) -> str:
    if max_abs <= 1e-3 and p99_abs <= 1e-4:
        return "realistic-synthetic-like"
    if max_abs >= 1e-2 or p99_abs >= 1e-3:
        return "stress-synthetic-like"
    return "between-realistic-and-stress"


def _compute_stats(bundle, args: argparse.Namespace) -> tuple[RealRangeStats, torch.Tensor, torch.Tensor]:
    abs_err = (bundle.corr_cuda.to(torch.float64) - bundle.ref_explicit_fp64).abs()
    rel_err = _safe_rel_error(abs_err, bundle.ref_explicit_fp64)
    cuda_corr_fp32 = (bundle.corr_cuda.float() - bundle.corr_fp32.float()).abs()
    corr_fp32_corr_fp64 = (bundle.corr_fp32.to(torch.float64) - bundle.corr_fp64).abs()
    corr_fp64_explicit_fp64 = (bundle.corr_fp64 - bundle.ref_explicit_fp64).abs()
    passed = bool(torch.allclose(bundle.corr_cuda.to(torch.float64), bundle.ref_explicit_fp64, atol=args.atol, rtol=args.rtol))
    cuda_matches_corr_fp32 = bool(
        torch.allclose(bundle.corr_cuda.float(), bundle.corr_fp32.float(), atol=args.cuda_corr_atol, rtol=args.cuda_corr_rtol)
    )

    abs_p999: float | str = _quantile_value(abs_err, 0.999) if int(abs_err.numel()) >= 1000 else "n/a"
    stats = RealRangeStats(
        compared_pairs=int(abs_err.numel()),
        max_abs_error=float(abs_err.max().item()) if int(abs_err.numel()) else 0.0,
        mean_abs_error=float(abs_err.mean().item()) if int(abs_err.numel()) else 0.0,
        abs_p50=_quantile_value(abs_err, 0.50),
        abs_p95=_quantile_value(abs_err, 0.95),
        abs_p99=_quantile_value(abs_err, 0.99),
        abs_p999=abs_p999,
        rel_mean=float(rel_err.mean().item()) if int(rel_err.numel()) else 0.0,
        rel_max=float(rel_err.max().item()) if int(rel_err.numel()) else 0.0,
        rel_p95=_quantile_value(rel_err, 0.95),
        rel_p99=_quantile_value(rel_err, 0.99),
        max_abs_cuda_corr_fp32=float(cuda_corr_fp32.max().item()) if int(cuda_corr_fp32.numel()) else 0.0,
        mean_abs_cuda_corr_fp32=float(cuda_corr_fp32.mean().item()) if int(cuda_corr_fp32.numel()) else 0.0,
        max_abs_corr_fp32_corr_fp64=float(corr_fp32_corr_fp64.max().item()) if int(corr_fp32_corr_fp64.numel()) else 0.0,
        max_abs_corr_fp64_explicit_fp64=float(corr_fp64_explicit_fp64.max().item())
        if int(corr_fp64_explicit_fp64.numel())
        else 0.0,
        cuda_matches_corr_fp32=cuda_matches_corr_fp32,
        passed=passed,
    )
    return stats, abs_err, rel_err


def _print_worst_case(bundle, pairs: RealRangePairs, abs_err: torch.Tensor, rel_err: torch.Tensor) -> None:
    idx = int(abs_err.argmax().item()) if int(abs_err.numel()) else 0
    sources = pairs.sources
    hs = float(pairs.hidden.stored_scale.view(-1)[idx].float().item())
    hm = float(pairs.hidden.min_value.view(-1)[idx].float().item())
    ws = float(pairs.weight.stored_scale.view(-1)[idx].float().item())
    wm = float(pairs.weight.min_value.view(-1)[idx].float().item())

    print("worst_case:")
    print(f"  group_index: {idx}")
    print(f"  layer_index: {int(sources.layer_idx[idx].item())}")
    print(f"  hidden_chunk_idx: {int(sources.hidden_chunk_idx[idx].item())}")
    print(f"  hidden_token_idx: {int(sources.hidden_token_idx[idx].item())}")
    print(f"  hidden_dim_group: {int(sources.hidden_dim_group[idx].item())}")
    print(f"  hidden_hot_block_ordinal: {int(sources.hidden_hot_block_ordinal[idx].item())}")
    print(f"  weight_row: {int(sources.weight_row[idx].item())}")
    print(f"  weight_kv_head: {int(sources.weight_kv_head[idx].item())}")
    print(f"  weight_head_offset: {int(sources.weight_head_offset[idx].item())}")
    print(f"  weight_dim_group: {int(sources.weight_dim_group[idx].item())}")
    print(f"  ref_explicit_fp64: {float(bundle.ref_explicit_fp64[idx].item()):.10e}")
    print(f"  corr_cuda: {float(bundle.corr_cuda[idx].item()):.10e}")
    print(f"  corr_fp32: {float(bundle.corr_fp32[idx].item()):.10e}")
    print(f"  corr_fp64: {float(bundle.corr_fp64[idx].item()):.10e}")
    print(f"  abs_error: {float(abs_err[idx].item()):.10e}")
    print(f"  rel_error: {float(rel_err[idx].item()):.10e}")
    print(f"  hidden_stored_scale: {hs:.10e}")
    print(f"  hidden_step: {(1.0 / hs):.10e}")
    print(f"  hidden_min: {hm:.10e}")
    print(f"  weight_stored_scale: {ws:.10e}")
    print(f"  weight_step: {(1.0 / ws):.10e}")
    print(f"  weight_min: {wm:.10e}")
    print(f"  int_dot: {int(bundle.int_dot[idx].item())}")
    print(f"  qh_sum: {int(bundle.qh_sum[idx].item())}")
    print(f"  qw_sum: {int(bundle.qw_sum[idx].item())}")
    print(f"  term_dot: {float(bundle.term_dot[idx].item()):.10e}")
    print(f"  term_qh: {float(bundle.term_qh[idx].item()):.10e}")
    print(f"  term_qw: {float(bundle.term_qw[idx].item()):.10e}")
    print(f"  term_const: {float(bundle.term_const[idx].item()):.10e}")
    print(f"  qh_first8: {bundle.qh[idx, :8].detach().cpu().tolist()}")
    print(f"  qw_first8: {bundle.qw[idx, :8].detach().cpu().tolist()}")


def _save_dump(path: Path, pairs: RealRangePairs) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sources = pairs.sources.to_cpu()
    torch.save(
        {
            "hidden_packed": pairs.hidden.packed.detach().cpu(),
            "hidden_stored_scale": pairs.hidden.stored_scale.detach().cpu().view(-1),
            "hidden_min": pairs.hidden.min_value.detach().cpu().view(-1),
            "weight_packed": pairs.weight.packed.detach().cpu(),
            "weight_stored_scale": pairs.weight.stored_scale.detach().cpu().view(-1),
            "weight_min": pairs.weight.min_value.detach().cpu().view(-1),
            "sources": {
                "layer_idx": sources.layer_idx,
                "hidden_chunk_idx": sources.hidden_chunk_idx,
                "hidden_token_idx": sources.hidden_token_idx,
                "hidden_dim_group": sources.hidden_dim_group,
                "hidden_hot_block_ordinal": sources.hidden_hot_block_ordinal,
                "weight_row": sources.weight_row,
                "weight_kv_head": sources.weight_kv_head,
                "weight_head_offset": sources.weight_head_offset,
                "weight_dim_group": sources.weight_dim_group,
            },
            "layers_tested": torch.tensor(pairs.layers_tested, dtype=torch.int64),
            "data_source": pairs.data_source,
            "notes": pairs.notes,
        },
        path,
    )


def main() -> None:
    args = _parse_args()
    if args.max_pairs <= 0:
        raise ValueError("--max-pairs must be positive.")
    if args.prompt_len < GROUP_SIZE and args.dump_path is None:
        raise ValueError(f"--prompt-len must be at least {GROUP_SIZE} in model mode.")

    device = torch.device(args.device)
    if device.type != "cuda":
        raise RuntimeError("Phase 2.5 uses the CUDA microkernel and requires --device cuda.")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required, but torch.cuda.is_available() is false.")

    ext = _load_cuda_extension(args)
    if args.dump_path is not None:
        pairs = _load_dump_pairs(args, device)
    else:
        pairs = _load_model_pairs(args, device)

    if args.save_dump is not None:
        _save_dump(args.save_dump, pairs)

    bundle = _compute_reference_bundle(ext, pairs.hidden, pairs.weight)
    stats, abs_err, rel_err = _compute_stats(bundle, args)

    print("Hot INT4 real-range CUDA integer-dot correction verification")
    print("cuda_microkernel_build: succeeded")
    print("kernel_mapping: one CUDA block per K=64 group pair, 32 threads per block")
    print(f"data_source: {pairs.data_source}")
    print(f"metadata_dtype: {args.metadata_dtype}")
    print(f"layers_tested: {list(pairs.layers_tested)}")
    print(f"real_hidden_hot_int4_group_count: {pairs.real_hidden_group_count}")
    print(f"real_wk_int4_group_count: {pairs.real_weight_group_count}")
    print(f"compared_group_pairs: {stats.compared_pairs}")
    if pairs.notes:
        for note in pairs.notes:
            print(f"note: {note}")
    print("real_range_error_summary_cuda_minus_explicit_fp64:")
    print(f"  mean_abs_error: {stats.mean_abs_error:.10e}")
    print(f"  max_abs_error: {stats.max_abs_error:.10e}")
    print(f"  p50_abs_error: {stats.abs_p50:.10e}")
    print(f"  p95_abs_error: {stats.abs_p95:.10e}")
    print(f"  p99_abs_error: {stats.abs_p99:.10e}")
    print(f"  p99_9_abs_error: {_fmt(stats.abs_p999)}")
    print("real_range_relative_error:")
    print(f"  mean_relative_error: {stats.rel_mean:.10e}")
    print(f"  max_relative_error: {stats.rel_max:.10e}")
    print(f"  p95_relative_error: {stats.rel_p95:.10e}")
    print(f"  p99_relative_error: {stats.rel_p99:.10e}")
    print("reference_breakdown:")
    print(f"  max_abs_cuda_minus_corr_fp32: {stats.max_abs_cuda_corr_fp32:.10e}")
    print(f"  mean_abs_cuda_minus_corr_fp32: {stats.mean_abs_cuda_corr_fp32:.10e}")
    print(f"  max_abs_corr_fp32_minus_corr_fp64: {stats.max_abs_corr_fp32_corr_fp64:.10e}")
    print(f"  max_abs_corr_fp64_minus_explicit_fp64: {stats.max_abs_corr_fp64_explicit_fp64:.10e}")
    print(f"  cuda_matches_pytorch_corr_fp32: {'yes' if stats.cuda_matches_corr_fp32 else 'no'}")
    print(f"range_behavior_vs_phase2_synthetic: {_range_behavior(stats.max_abs_error, stats.abs_p99)}")
    _print_worst_case(bundle, pairs, abs_err, rel_err)
    print(f"verification_passed: {'yes' if stats.passed else 'no'}")
    print("production_inference_path_changed: no")

    if not stats.passed:
        raise AssertionError(
            "Real-range CUDA correction mismatch exceeded tolerance: "
            f"max_abs={stats.max_abs_error:.10e}, atol={args.atol}, rtol={args.rtol}"
        )


if __name__ == "__main__":
    main()
