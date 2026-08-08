import math
import os
from typing import Dict, Optional, Sequence, Tuple

import torch

from deepspeed.runtime.hs_offload.ash_static import (
    ash_static_rebuild_attention_reference,
    encode_hidden_into_ash_static_layout,
    initialize_ash_static_storage,
    resolve_ash_source,
)
from deepspeed.runtime.hs_offload.ash_static_cuda import ash_fused_attn_ref


def require_cuda() -> torch.device:
    if not torch.cuda.is_available():
        raise RuntimeError("adaptive_shared_hidden_int4_fused_smoke requires CUDA")
    return torch.device("cuda", torch.cuda.current_device())


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = int(x.size(-1)) // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def make_rope(seq_len: int, head_dim: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    half = int(head_dim) // 2
    pos = torch.arange(seq_len, device=device, dtype=torch.float32)
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, half, device=device, dtype=torch.float32) / float(half)))
    freqs = torch.outer(pos, inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos().to(torch.float16).contiguous(), emb.sin().to(torch.float16).contiguous()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
    # x: [B, heads, 1, D], position_ids: [B, 1]
    cos_sel = cos.index_select(0, position_ids.reshape(-1)).view(x.size(0), 1, 1, x.size(-1))
    sin_sel = sin.index_select(0, position_ids.reshape(-1)).view(x.size(0), 1, 1, x.size(-1))
    return (x * cos_sel + rotate_half(x) * sin_sel).contiguous()


def make_hidden(batch: int, layers: int, seq_len: int, hidden_dim: int, *, prefix_layers: int, base_group_size: int) -> torch.Tensor:
    g = torch.Generator(device="cpu")
    g.manual_seed(20260621 + batch * 17 + layers * 19 + seq_len)
    hidden = torch.empty((batch, layers, seq_len, hidden_dim), dtype=torch.float16, device="cpu")
    if prefix_layers > 0:
        hidden[:, :prefix_layers].normal_(mean=0.0, std=0.4, generator=g)
    for base_start in range(prefix_layers, layers, base_group_size):
        base_end = min(layers, base_start + base_group_size)
        direction = torch.randn((batch, seq_len, hidden_dim), dtype=torch.float32, generator=g)
        direction = direction / torch.linalg.vector_norm(direction, dim=-1, keepdim=True).clamp_min(1e-6)
        for layer in range(base_start, base_end):
            local = layer - base_start
            mag = (0.7 + 0.12 * local + 0.01 * torch.arange(seq_len, dtype=torch.float32)).reshape(1, seq_len, 1)
            noise = 0.003 * torch.randn((batch, seq_len, hidden_dim), dtype=torch.float32, generator=g)
            hidden[:, layer].copy_((mag * direction + noise).to(torch.float16))
    return hidden.to(require_cuda())


def rel_error(actual: torch.Tensor, expected: torch.Tensor) -> Dict[str, float]:
    diff = actual.float() - expected.float()
    denom = torch.linalg.vector_norm(expected.float().reshape(-1), ord=2).clamp_min(1e-6)
    return {
        "max_abs": float(diff.abs().max().item()) if diff.numel() else 0.0,
        "rel_l2": float((torch.linalg.vector_norm(diff.reshape(-1), ord=2) / denom).item()) if diff.numel() else 0.0,
    }


def build_layout(
    hidden: torch.Tensor,
    *,
    prefix_layers: int,
    base_group_size: int,
    split_group_size: int,
    split_group_indices: Sequence[int],
    block_tokens: int,
    quant_group_size: int,
):
    layout = initialize_ash_static_storage(
        batch_size=int(hidden.size(0)),
        num_layers=int(hidden.size(1)),
        seq_len=int(hidden.size(2)),
        hidden_dim=int(hidden.size(3)),
        prefix_layers=int(prefix_layers),
        base_group_size=int(base_group_size),
        split_group_size=int(split_group_size),
        split_group_indices=tuple(int(x) for x in split_group_indices),
        block_tokens=int(block_tokens),
        quant_group_size=int(quant_group_size),
        max_seq_len=int(hidden.size(2)),
        device=hidden.device,
    )
    encode_hidden_into_ash_static_layout(layout, hidden, seq_len=int(hidden.size(2)))
    layout.validate(require_cuda=True)
    return layout


def run_case(
    name: str,
    *,
    batch: int,
    layers: int,
    seq_len: int,
    prefix_layers: int,
    base_group_size: int,
    split_group_size: int,
    split_group_indices: Sequence[int],
    layer_idx: int,
    num_heads: int,
    num_key_value_heads: int,
    include_current: bool,
    mask_kind: str = "none",
    block_tokens: int = 4,
    hidden_dim: int = 128,
    quant_group_size: int = 16,
) -> Dict[str, float]:
    device = require_cuda()
    head_dim = hidden_dim // num_heads
    if hidden_dim % num_heads != 0:
        raise AssertionError("hidden_dim must be divisible by num_heads in smoke")
    hidden = make_hidden(batch, layers, seq_len, hidden_dim, prefix_layers=prefix_layers, base_group_size=base_group_size)
    layout = build_layout(
        hidden,
        prefix_layers=prefix_layers,
        base_group_size=base_group_size,
        split_group_size=split_group_size,
        split_group_indices=split_group_indices,
        block_tokens=block_tokens,
        quant_group_size=quant_group_size,
    )

    g = torch.Generator(device=device)
    g.manual_seed(9900 + batch * 3 + layers * 5 + seq_len * 7 + num_heads)
    weight_shape = (num_key_value_heads * head_dim, hidden_dim)
    k_weight = (0.035 * torch.randn(weight_shape, generator=g, device=device, dtype=torch.float32)).to(torch.float16)
    v_weight = (0.035 * torch.randn(weight_shape, generator=g, device=device, dtype=torch.float32)).to(torch.float16)
    q_raw = (0.18 * torch.randn((batch, num_heads, 1, head_dim), generator=g, device=device, dtype=torch.float32)).to(torch.float16)
    cos, sin = make_rope(seq_len + 2, head_dim, device)
    position_ids = torch.full((batch, 1), seq_len, dtype=torch.long, device=device)
    query_rope = apply_rope(q_raw, cos, sin, position_ids)
    token_positions = torch.arange(seq_len, dtype=torch.long, device=device).view(1, seq_len).expand(batch, seq_len).contiguous()
    seq_lens = torch.full((batch,), seq_len, dtype=torch.long, device=device)

    current_key_rope = None
    current_value = None
    if include_current:
        current_key_raw = (0.13 * torch.randn((batch, num_key_value_heads, 1, head_dim), generator=g, device=device, dtype=torch.float32)).to(torch.float16)
        current_key_rope = apply_rope(current_key_raw, cos, sin, position_ids)
        current_value = (0.13 * torch.randn((batch, num_key_value_heads, 1, head_dim), generator=g, device=device, dtype=torch.float32)).to(torch.float16)

    kv_seq_len = seq_len + int(include_current)
    attention_mask = None
    if mask_kind == "current_only":
        if not include_current:
            raise AssertionError("current_only mask requires include_current=True")
        attention_mask = torch.full(
            (batch, 1, 1, kv_seq_len),
            torch.finfo(torch.float32).min,
            dtype=torch.float32,
            device=device,
        )
        attention_mask[..., -1] = 0.0
    elif mask_kind != "none":
        raise ValueError(f"unsupported mask_kind={mask_kind!r}")
    if mask_kind == "current_only":
        region, physical_gid, _ = resolve_ash_source(layout, layer_idx)
        scale_tensor = {
            "prefix": layout.prefix_scale,
            "normal": layout.normal_scale,
            "split": layout.split_scale,
        }[region]
        scale_tensor[:, physical_gid, 0, 0, :].fill_(float("nan"))

    scale = 1.0 / math.sqrt(float(head_dim))
    fused = ash_fused_attn_ref(
        layout,
        layer_idx=layer_idx,
        query_states=query_rope,
        k_weight=k_weight,
        v_weight=v_weight,
        cos=cos,
        sin=sin,
        position_ids=position_ids,
        token_positions=token_positions,
        seq_lens=seq_lens,
        current_key_states=current_key_rope,
        current_value_states=current_value,
        attention_mask=attention_mask,
        num_heads=num_heads,
        num_key_value_heads=num_key_value_heads,
        head_dim=head_dim,
        scale=scale,
    )
    ref = ash_static_rebuild_attention_reference(
        layout,
        layer_idx=layer_idx,
        query_states=query_rope,
        k_weight=k_weight,
        v_weight=v_weight,
        cos=cos,
        sin=sin,
        position_ids=position_ids,
        token_positions=token_positions,
        seq_lens=seq_lens,
        current_key_states=current_key_rope,
        current_value_states=current_value,
        attention_mask=attention_mask,
        num_heads=num_heads,
        num_key_value_heads=num_key_value_heads,
        head_dim=head_dim,
        scale=scale,
        use_cuda_decode=True,
        output_dtype=torch.float16,
    )
    torch.cuda.synchronize()
    err = rel_error(fused, ref)
    print(
        f"[ASHFusedSmoke] {name}: include_current={int(include_current)} "
        f"MHA_GQA={num_heads}/{num_key_value_heads} max_abs={err['max_abs']:.6g} rel_l2={err['rel_l2']:.6g}",
        flush=True,
    )
    if err["max_abs"] > 5e-2 or err["rel_l2"] > 5e-3:
        raise AssertionError(f"{name} fused output mismatch: {err}")
    if mask_kind == "current_only":
        repeated_current = current_value[:, :, None, :, :].expand(
            batch,
            num_key_value_heads,
            num_heads // num_key_value_heads,
            1,
            head_dim,
        ).reshape(batch, num_heads, 1, head_dim)
        current_err = rel_error(fused, repeated_current)
        if current_err["max_abs"] > 2e-3 or current_err["rel_l2"] > 2e-3:
            raise AssertionError(f"{name} masked output did not select the current value: {current_err}")
    return err


def make_runtime_attn_for_route_smoke(*, strict: int, compare: int = 1):
    from deepspeed.runtime.hs_offload.config import HSOffloadConfig
    from deepspeed.runtime.hs_offload.runtime import HSOffloadRuntime
    from transformers import LlamaConfig
    from transformers.models.llama.modeling_llama import LlamaAttention

    device = require_cuda()
    batch = 1
    layers = 4
    seq_len = 7
    hidden_dim = 128
    num_heads = 4
    num_kv_heads = 2
    layer_idx = 2
    cfg = HSOffloadConfig(
        enabled=True,
        max_gen_len=16,
        store_dtype=torch.float16,
        device="cuda",
        block_size=4,
        codec_name="adaptive_shared_hidden_int4",
        hidden_dim=hidden_dim,
        num_layers=layers,
        num_attention_heads=num_heads,
        num_key_value_heads=num_kv_heads,
        ash_prefix_layers=1,
        ash_base_group_size=3,
        ash_split_group_size=1,
        ash_split_topk=1,
        ash_quant_group_size=16,
        compressed_staging=False,
        decode_path="fused-kernel",
        decode_hidden_prefetch_overlap=True,
    )
    runtime = HSOffloadRuntime(cfg)
    hidden = make_hidden(batch, layers, seq_len, hidden_dim, prefix_layers=1, base_group_size=3)
    for layer in range(layers):
        runtime.store.append_prefill(layer, hidden[:, layer])
    if runtime.store.ash_static_layout is None:
        raise AssertionError("runtime ASH static layout was not initialized")

    llama_cfg = LlamaConfig(
        hidden_size=hidden_dim,
        intermediate_size=256,
        num_hidden_layers=layers,
        num_attention_heads=num_heads,
        num_key_value_heads=num_kv_heads,
        max_position_embeddings=64,
    )
    attn = LlamaAttention(llama_cfg).to(device=device, dtype=torch.float16)
    attn.layer_idx = layer_idx
    attn.hs_positional_policy = "rope"
    materialize_calls = {"count": 0}
    base_materialize = attn._hs_materialize_projection_weight

    def counting_materialize(weight):
        materialize_calls["count"] += 1
        return base_materialize(weight)

    attn._hs_materialize_projection_weight = counting_materialize
    runtime.position_ids_history = torch.arange(seq_len, device=device, dtype=torch.long).view(1, seq_len).expand(batch, seq_len).clone()
    position_ids = torch.full((batch, 1), seq_len, dtype=torch.long, device=device)
    os.environ["HS_ASH_FUSED_ATTN"] = "1"
    os.environ["HS_ASH_FUSED_COMPARE"] = "1" if compare else "0"
    os.environ["HS_ASH_FUSED_STRICT"] = "1" if strict else "0"
    return runtime, attn, position_ids, materialize_calls, {
        "batch": batch,
        "layers": layers,
        "seq_len": seq_len,
        "hidden_dim": hidden_dim,
        "num_heads": num_heads,
        "num_kv_heads": num_kv_heads,
        "layer_idx": layer_idx,
    }


def run_runtime_route_smoke() -> Dict[str, float]:
    from transformers.models.llama.modeling_llama import apply_rotary_pos_emb

    device = require_cuda()
    old_env = {key: os.environ.get(key) for key in ("HS_ASH_FUSED_ATTN", "HS_ASH_FUSED_COMPARE", "HS_ASH_FUSED_STRICT")}
    try:
        runtime, attn, position_ids, materialize_calls, meta = make_runtime_attn_for_route_smoke(strict=1, compare=1)
        batch = meta["batch"]
        seq_len = meta["seq_len"]
        hidden_dim = meta["hidden_dim"]
        num_heads = meta["num_heads"]
        num_kv_heads = meta["num_kv_heads"]
        attention_mask = torch.zeros((batch, 1, 1, seq_len + 1), dtype=torch.float16, device=device)
        attention_mask[..., :3] = torch.finfo(torch.float16).min
        runtime.on_model_forward_start(position_ids=position_ids, past_key_values_length=seq_len, is_decoding_stage=True)
        ticket = runtime.submit_decode_layer_work(
            attn_module=attn,
            bsz=batch,
            q_len=1,
            position_ids=position_ids,
            attention_mask=attention_mask,
            output_attentions=False,
        )
        if ticket.restore_ticket is not None:
            raise AssertionError("ASH fused runtime route should bypass restore_ticket/staging")
        context = runtime.consume_decode_layer_work(ticket, attn_module=attn)
        current_hidden = (0.25 * torch.randn((batch, 1, hidden_dim), device=device, dtype=torch.float32)).to(torch.float16)
        query_states = attn.q_proj(current_hidden).view(batch, 1, num_heads, hidden_dim // num_heads).transpose(1, 2).contiguous()
        key_states = attn.k_proj(current_hidden).view(batch, 1, num_kv_heads, hidden_dim // num_heads).transpose(1, 2).contiguous()
        value_states = attn.v_proj(current_hidden).view(batch, 1, num_kv_heads, hidden_dim // num_heads).transpose(1, 2).contiguous()
        state = runtime.finish_decode_attention(
            context=context,
            attn_module=attn,
            query_states=query_states,
            query_states_ticket=None,
            wait_query_fn=None,
            key_states=key_states,
            value_states=value_states,
            position_ids=position_ids,
            attention_mask=attention_mask,
            rope_apply_fn=apply_rotary_pos_emb,
            output_attentions=False,
            project_past_kv_fn=None,
            compute_dtype=torch.float16,
        )
        torch.cuda.synchronize()
        if state.attn_output is None or tuple(state.attn_output.shape) != (batch, num_heads, 1, hidden_dim // num_heads):
            raise AssertionError(f"unexpected runtime fused attn_output shape: {None if state.attn_output is None else tuple(state.attn_output.shape)}")
        stats = runtime.decode_backend_stats()
        if int(stats.get("ash_fused_kernel_calls", 0)) != 1:
            raise AssertionError(f"expected one ASH fused kernel call, got stats={stats}")
        if int(stats.get("ash_fused_compare_failures", 0)) != 0:
            raise AssertionError(f"ASH fused runtime compare failed: stats={stats}")
        if int(stats.get("ash_fused_preflight_pass", 0)) < 1:
            raise AssertionError(f"expected ASH fused preflight pass, got stats={stats}")
        if int(stats.get("ash_fused_weight_materialize_calls", 0)) < 4 or int(materialize_calls["count"]) < 4:
            raise AssertionError(
                "ASH fused route did not use _hs_materialize_projection_weight for both preflight and launch: "
                f"stats={stats}, materialize_calls={materialize_calls['count']}"
            )
        err = {
            "max_abs": float(stats.get("ash_fused_compare_max_abs", 0.0)),
            "rel_l2": float(stats.get("ash_fused_compare_rel_l2", 0.0)),
        }
        print(
            "[ASHFusedSmoke] runtime_route "
            f"kernel_calls={stats.get('ash_fused_kernel_calls', 0)} "
            f"fallbacks={stats.get('ash_fused_fallback_count', 0)} "
            f"preflight_pass={stats.get('ash_fused_preflight_pass', 0)} "
            f"materialize_calls={stats.get('ash_fused_weight_materialize_calls', 0)} "
            f"compare_max_abs={err['max_abs']:.6g} compare_rel_l2={err['rel_l2']:.6g}",
            flush=True,
        )
        runtime.on_model_forward_end(is_decoding_stage=True)
        return err
    finally:
        for key, value in old_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def run_preflight_fallback_smoke() -> None:
    old_env = {key: os.environ.get(key) for key in ("HS_ASH_FUSED_ATTN", "HS_ASH_FUSED_COMPARE", "HS_ASH_FUSED_STRICT")}
    try:
        runtime, attn, position_ids, _, meta = make_runtime_attn_for_route_smoke(strict=0, compare=0)
        runtime.on_model_forward_start(position_ids=position_ids, past_key_values_length=meta["seq_len"], is_decoding_stage=True)
        ticket = runtime.submit_decode_layer_work(
            attn_module=attn,
            bsz=meta["batch"],
            q_len=1,
            position_ids=position_ids,
            attention_mask=None,
            output_attentions=True,
        )
        if ticket.restore_ticket is None:
            raise AssertionError("non-strict unsupported ASH fused preflight must choose restore/rebuild fallback")
        stats = runtime.decode_backend_stats()
        if int(stats.get("ash_fused_preflight_fail", 0)) < 1 or int(stats.get("ash_fused_fallback_count", 0)) < 1:
            raise AssertionError(f"expected preflight fail/fallback counters, got {stats}")
        print(
            "[ASHFusedSmoke] preflight_fallback "
            f"preflight_fail={stats.get('ash_fused_preflight_fail', 0)} "
            f"fallbacks={stats.get('ash_fused_fallback_count', 0)} restore_ticket=1",
            flush=True,
        )
        runtime.on_model_forward_end(is_decoding_stage=True)
    finally:
        for key, value in old_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def run_preflight_strict_smoke() -> None:
    old_env = {key: os.environ.get(key) for key in ("HS_ASH_FUSED_ATTN", "HS_ASH_FUSED_COMPARE", "HS_ASH_FUSED_STRICT")}
    try:
        runtime, attn, position_ids, _, meta = make_runtime_attn_for_route_smoke(strict=1, compare=0)
        runtime.on_model_forward_start(position_ids=position_ids, past_key_values_length=meta["seq_len"], is_decoding_stage=True)
        try:
            runtime.submit_decode_layer_work(
                attn_module=attn,
                bsz=meta["batch"],
                q_len=1,
                position_ids=position_ids,
                attention_mask=None,
                output_attentions=True,
            )
        except RuntimeError as exc:
            if "[ASHFused] unsupported" not in str(exc) or "output_attentions=True" not in str(exc):
                raise AssertionError(f"strict ASH fused preflight raised the wrong error: {exc}") from exc
            print("[ASHFusedSmoke] preflight_strict raised=1 reason=output_attentions", flush=True)
            return
        raise AssertionError("strict ASH fused preflight should raise for output_attentions=True")
    finally:
        for key, value in old_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def main() -> None:
    require_cuda()
    aggregate = {"max_abs": 0.0, "rel_l2": 0.0}
    cases = [
        ("prefix_only_mha", dict(batch=1, layers=2, seq_len=7, prefix_layers=2, base_group_size=4, split_group_size=2, split_group_indices=(), layer_idx=1, num_heads=4, num_key_value_heads=4, include_current=False)),
        ("prefix_layers_0_gqa", dict(batch=1, layers=4, seq_len=9, prefix_layers=0, base_group_size=4, split_group_size=2, split_group_indices=(), layer_idx=2, num_heads=4, num_key_value_heads=2, include_current=True)),
        ("no_split_normal_batch2", dict(batch=2, layers=5, seq_len=6, prefix_layers=1, base_group_size=4, split_group_size=2, split_group_indices=(), layer_idx=3, num_heads=8, num_key_value_heads=4, include_current=True)),
        ("one_split", dict(batch=1, layers=6, seq_len=10, prefix_layers=1, base_group_size=4, split_group_size=2, split_group_indices=(0,), layer_idx=2, num_heads=4, num_key_value_heads=4, include_current=False)),
        ("multiple_split_batch2", dict(batch=2, layers=9, seq_len=11, prefix_layers=1, base_group_size=4, split_group_size=2, split_group_indices=(0, 1), layer_idx=6, num_heads=8, num_key_value_heads=2, include_current=True)),
        ("masked_current_only", dict(batch=2, layers=6, seq_len=10, prefix_layers=1, base_group_size=4, split_group_size=2, split_group_indices=(0,), layer_idx=2, num_heads=4, num_key_value_heads=2, include_current=True, mask_kind="current_only")),
    ]
    for name, kwargs in cases:
        err = run_case(name, **kwargs)
        aggregate["max_abs"] = max(aggregate["max_abs"], err["max_abs"])
        aggregate["rel_l2"] = max(aggregate["rel_l2"], err["rel_l2"])
    runtime_err = run_runtime_route_smoke()
    aggregate["max_abs"] = max(aggregate["max_abs"], runtime_err["max_abs"])
    aggregate["rel_l2"] = max(aggregate["rel_l2"], runtime_err["rel_l2"])
    run_preflight_fallback_smoke()
    run_preflight_strict_smoke()
    print(
        "[ASHFusedSmoke] aggregate cuda_fused_vs_static_rebuild_reference "
        f"max_abs={aggregate['max_abs']:.6g} rel_l2={aggregate['rel_l2']:.6g}",
        flush=True,
    )


if __name__ == "__main__":
    main()
