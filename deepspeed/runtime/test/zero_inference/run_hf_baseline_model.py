"""Pure-HuggingFace latency baseline (no DeepSpeed ZeRO-Inference engine).

Companion to run_hs_offload_model.py's qbclerp / ds_kv_offload_cpu_attn /
kv_gpu_attn bench modes. This script exercises plain `transformers`
`.generate()` on a single GPU with no DeepSpeed engine at all, under two
weight-placement regimes:

  --weight-placement gpu          whole model resident on GPU
  --weight-placement cpu_offload  weights resident in CPU RAM, streamed
                                   layer-by-layer to GPU just-in-time via
                                   accelerate.cpu_offload (the HF/accelerate
                                   analog of ZeRO-3's offload_param)

KV cache is always forced into CPU RAM via the vendored transformers fork's
`model.set_kv_cache_offload(...)` (same mechanism used by the DeepSpeed
kv_offload_gpu_attn / ds_kv_offload_cpu_attn bench modes, called here
directly on a bare AutoModelForCausalLM instance).

Output schema (metrics.json / profile.json) mirrors run_hs_offload_model.py
so research/parsers/extract_hs_profile_summary.py can read it unmodified.
"""

import argparse
import json
import shlex
import sys
import time
from pathlib import Path

import torch
from torch import nn
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from accelerate import cpu_offload as accelerate_cpu_offload

from deepspeed.inference.quantization.utils import (
    WEIGHT_QUANTIZATION_LAYERS,
    _quantize_param,
    wrap_quantized_functional,
)
from deepspeed.runtime.test.zero_inference.prompt_smoke import (
    build_smoke_prompts,
    validate_smoke_prompt_lengths,
)
from deepspeed.runtime.test.zero_inference.timer import timers
from deepspeed.runtime.test.zero_inference.utils import (
    add_model_hooks,
    cache_bytes,
    hidden_bytes,
    model_bytes,
)


def get_model_config(model_name):
    config = AutoConfig.from_pretrained(model_name, trust_remote_code=True)
    if "bloom" in model_name:
        config.model_type = "bloom"
    return config


def get_tokenizer(model_name, config):
    if config.model_type == "opt":
        tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side="left")
    else:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        tokenizer.padding_side = "left"
    tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def maybe_mkdir(path_str):
    if not path_str:
        return None
    path = Path(path_str).expanduser().resolve()
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_json(path_str, payload):
    path = Path(path_str)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def write_text(path_str, content):
    path = Path(path_str)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def maybe_float(value):
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def mean_or_none(values):
    if not values:
        return None
    return float(sum(values) / len(values))


def build_invocation_artifact():
    return shlex.join([sys.executable, *sys.argv]) + "\n"


def build_generated_text_report(full_texts, generated_texts, effective_prompt_lens):
    lines = []
    for idx, (full_text, generated_text, prompt_len) in enumerate(
        zip(full_texts, generated_texts, effective_prompt_lens)
    ):
        lines.extend(
            [
                f"[sample {idx}]",
                f"effective_prompt_len={int(prompt_len)}",
                "full_text:",
                full_text,
                "generated_text:",
                generated_text,
                "",
            ]
        )
    return "\n".join(lines).rstrip() + "\n"


def reserve_gpu_memory(gb: float):
    """Artificially reserve GPU memory to create controlled memory pressure.

    Mirrors run_hs_offload_model.reserve_gpu_memory so the two baselines are
    directly comparable under the same simulated memory-pressure knob.
    """
    if gb is None or float(gb) <= 0.0:
        return None, {"enabled": False, "requested_gb": float(gb or 0.0)}

    if not torch.cuda.is_available():
        return None, {"enabled": False, "requested_gb": float(gb), "reason": "cuda_not_available"}

    device = torch.device("cuda", torch.cuda.current_device())
    torch.cuda.synchronize(device)

    free_before, total = torch.cuda.mem_get_info(device)
    reserve_bytes = int(float(gb) * 1024**3)

    safety_bytes = 512 * 1024**2
    if reserve_bytes > max(0, free_before - safety_bytes):
        raise RuntimeError(
            f"[GPUReserve] requested {reserve_bytes / 1024**3:.2f} GiB, "
            f"but only {free_before / 1024**3:.2f} GiB free "
            f"with {safety_bytes / 1024**3:.2f} GiB safety margin."
        )

    numel = reserve_bytes // torch.tensor([], dtype=torch.float16).element_size()
    reserve = torch.empty(numel, dtype=torch.float16, device=device)
    reserve.zero_()
    torch.cuda.synchronize(device)

    free_after, _ = torch.cuda.mem_get_info(device)
    info = {
        "enabled": True,
        "requested_gb": float(gb),
        "requested_bytes": int(reserve_bytes),
        "free_before_bytes": int(free_before),
        "free_after_bytes": int(free_after),
        "total_bytes": int(total),
        "reserved_tensor_numel": int(numel),
        "dtype": "float16",
        "device": str(device),
    }
    return reserve, info


def quantize_module_weights_(model, bits, group_size):
    """In-place group-wise asymmetric INT4/INT8 weight quantization, matching
    DeepSpeed's zero.Init `quantized_initialization` path exactly
    (deepspeed/runtime/zero/partition_parameters.py `_post_init_method` calls
    the same `_quantize_param` on every nn.Linear/nn.Embedding weight). Reusing
    that function directly keeps the quantization math bit-for-bit identical
    to the qbclerp/ds_kv_offload_cpu_attn/kv_gpu_attn DeepSpeed sweep, so the
    two are comparable on the same basis.

    Must be called with the model already resident on its final placement
    device for the "gpu" case: `_quantize_param` stashes extra Python
    attributes (quantizer/dequantizer/deconcat) directly on the nn.Parameter
    object, and a later whole-model `.to(device)` would silently drop them
    (torch `.to()` returns a new tensor object). The "cpu_offload" case
    quantizes while CPU-resident by design; see attach_quantized_cpu_offload_hooks.
    """
    if bits == 16:
        return
    quant_config = {"num_bits": bits, "group_size": group_size, "group_dim": 1, "symmetric": False}
    seen_param_ids = set()
    for module in model.modules():
        if type(module) not in WEIGHT_QUANTIZATION_LAYERS:
            continue
        if module.weight.dtype != torch.float16:
            continue
        if id(module.weight) in seen_param_ids:
            continue
        seen_param_ids.add(id(module.weight))
        _quantize_param(module.weight, quant_config)


def enable_quantized_functional_dispatch():
    """Global monkeypatch mirroring DeepSpeed's zero.Init: F.linear/F.embedding
    transparently dequantize any weight carrying the `weight_quantized` marker
    set by quantize_module_weights_, and fall through unchanged otherwise."""
    torch.nn.functional.linear = wrap_quantized_functional(torch.nn.functional.linear)
    torch.nn.functional.embedding = wrap_quantized_functional(torch.nn.functional.embedding)


def find_quantized_modules(model):
    """Every module whose weight carries the weight_quantized marker -- NOT
    deduplicated by parameter identity. Tied weights (e.g. OPT/some LLaMA
    variants tie lm_head to embed_tokens) mean two distinct modules can share
    one underlying nn.Parameter; each module still needs its own hook, since
    hooks are attached per-module, not per-parameter. (Actual quantization in
    quantize_module_weights_ *does* dedupe by id() so a shared parameter is
    only quantized once; this function must not, or the second module sharing
    it would keep whatever generic/broken hook accelerate.cpu_offload gave it.)
    """
    quantized = []
    for module in model.modules():
        if type(module) not in WEIGHT_QUANTIZATION_LAYERS:
            continue
        if not getattr(module.weight, "weight_quantized", False):
            continue
        quantized.append(module)
    return quantized


def attach_quantized_cpu_offload_hooks(model, execution_device):
    """Quantization-aware analog of accelerate.cpu_offload for weight-placement
    cpu_offload + quant_bits < 16.

    accelerate.cpu_offload's AlignDevicesHook reassigns module.weight to a
    brand-new tensor object on every forward (via set_module_tensor_to_device),
    which silently drops the quantizer/dequantizer/deconcat attributes
    _quantize_param attached to the original nn.Parameter -- the dequantize
    path would then never trigger and the module would matmul directly against
    raw packed INT4 bytes reinterpreted as fp16 (wrong numbers, no error). Worse,
    AlignDevicesHook.init_hook immediately moves every tensor to the *meta*
    device as soon as the hook is attached (real data only lives in its
    captured weights_map from then on), so even just reading `module.weight`
    again afterwards no longer gives back the quantized data.

    So: snapshot the quantized (module, weight, bias) references *before*
    calling accelerate.cpu_offload on the whole model (which is still needed
    to stream every *non*-quantized tensor -- norms, rotary buffers, etc. --
    the normal way). Then, for just the quantized modules, detach accelerate's
    hook, restore the real quantized parameter/bias from the snapshot (undoing
    the meta-ification), and attach our own pre/post-forward hooks that
    copy+dequantize just that module's compressed weight (and bias, needed for
    OPT's biased linear layers) to GPU right before its forward call, then
    restore the CPU parameter right after.
    """
    from accelerate.hooks import remove_hook_from_module

    quantized_modules = find_quantized_modules(model)
    snapshot = [(module, module.weight, getattr(module, "bias", None)) for module in quantized_modules]

    model = accelerate_cpu_offload(model, execution_device=execution_device, offload_buffers=True)

    for module, cpu_weight, cpu_bias in snapshot:
        remove_hook_from_module(module)
        module.weight = cpu_weight
        if cpu_bias is not None:
            module.bias = cpu_bias
        _attach_quantized_offload_hook(module, cpu_weight, cpu_bias, execution_device)

    return model


def _attach_quantized_offload_hook(module, cpu_weight, cpu_bias, execution_device):
    def pre_forward(mod, inputs):
        compat_gpu = cpu_weight.data.to(execution_device, non_blocking=True)
        quantized_weight, quant_scale, quant_min = cpu_weight.deconcat(compat_gpu)
        dequantized = cpu_weight.dequantizer.dequantize(
            quantized_weight.view(torch.uint8), quant_scale, quant_min
        )
        mod.weight = nn.Parameter(dequantized, requires_grad=False)
        if cpu_bias is not None:
            mod.bias = nn.Parameter(cpu_bias.data.to(execution_device, non_blocking=True), requires_grad=False)

    def post_forward(mod, inputs, output):
        mod.weight = cpu_weight
        if cpu_bias is not None:
            mod.bias = cpu_bias

    module.register_forward_pre_hook(pre_forward)
    module.register_forward_hook(post_forward)


def load_model(model_path, weight_placement, quant_bits, quant_group_size):
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    )
    model.eval()

    execution_device = torch.device("cuda", torch.cuda.current_device())
    if weight_placement == "gpu":
        model = model.to(execution_device)
        quantize_module_weights_(model, quant_bits, quant_group_size)
        if quant_bits != 16:
            enable_quantized_functional_dispatch()
    elif weight_placement == "cpu_offload":
        quantize_module_weights_(model, quant_bits, quant_group_size)
        if quant_bits == 16:
            model = accelerate_cpu_offload(model, execution_device=execution_device, offload_buffers=True)
        else:
            model = attach_quantized_cpu_offload_hooks(model, execution_device)
    else:
        raise ValueError(f"Unknown weight_placement: {weight_placement}")
    return model


def run_generation(args):
    model_name = args.model
    config = get_model_config(model_name)
    tokenizer = get_tokenizer(model_name, config)

    artifact_root = maybe_mkdir(args.artifacts_dir)

    model = load_model(model_name, args.weight_placement, args.quant_bits, args.quant_group_size)
    model.set_kv_cache_offload(
        True,
        args.gen_len,
        bool(args.pin_kv_cache),
        False,
        attn_device=args.kv_offload_attn_device,
    )

    prompts, _ = build_smoke_prompts(args.prompt_mode, args.batch_size)
    input_tokens = tokenizer.batch_encode_plus(
        prompts,
        return_tensors="pt",
        padding="max_length" if args.prompt_mode == "default" else True,
        max_length=args.prompt_len,
        truncation=True,
    )
    execution_device = torch.device("cuda", torch.cuda.current_device())
    for key in input_tokens:
        if torch.is_tensor(input_tokens[key]):
            input_tokens[key] = input_tokens[key].to(execution_device)
    effective_prompt_lens = input_tokens.attention_mask.sum(dim=-1).to(dtype=torch.long)
    validate_smoke_prompt_lengths(args.prompt_mode, effective_prompt_lens)
    padded_prompt_len = int(input_tokens.input_ids.shape[1])

    _, gpu_reserve_info = reserve_gpu_memory(float(args.gpu_reserve_gb))

    add_model_hooks(model)

    def set_model_stage(stage):
        model.stage = stage

    generate_kwargs = dict(max_new_tokens=args.gen_len, do_sample=False, num_beams=1, use_cache=True)

    def run_generate_once():
        set_model_stage("prefill")
        with torch.no_grad():
            return model.generate(**input_tokens, **generate_kwargs)

    print(
        f"benchmark, prompt_len = {padded_prompt_len}, execute_gen_len = {args.gen_len}, "
        f"input_ids.shape = {input_tokens.input_ids.shape}",
        flush=True,
    )

    prefill_timings = []
    per_loop_token_latency_ms = []
    timer = timers("generate-forward")
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(torch.cuda.current_device())
    output_ids = None
    for _ in range(args.loops):
        timer.start(sync_func=torch.cuda.synchronize)
        output_ids = run_generate_once()
        prefill_timings.append(model.__duration__)
        per_loop_token_latency_ms.append(list(getattr(model, "_last_token_latency_ms", [])))
        timer.stop(sync_func=torch.cuda.synchronize)
    costs = timers("generate-forward").costs

    total_latency = costs[-1]
    prefill_latency = prefill_timings[-1]
    token_latency_ms = per_loop_token_latency_ms[-1] if per_loop_token_latency_ms else []
    ttft_ms = maybe_float(token_latency_ms[0]) if token_latency_ms else None
    tpot_ms = mean_or_none(token_latency_ms[1:]) if len(token_latency_ms) > 1 else None

    actual_generated_len = max(int(output_ids.shape[1]) - padded_prompt_len, 0)
    prefill_throughput = args.batch_size * padded_prompt_len / prefill_latency
    decode_latency = total_latency - prefill_latency
    decode_generated_tokens = max(actual_generated_len - 1, 0)
    decode_throughput = args.batch_size * decode_generated_tokens / max(decode_latency, 1e-10)
    num_generated_tokens = args.batch_size * actual_generated_len
    total_throughput = num_generated_tokens / total_latency

    gpu_peak_mem = torch.cuda.max_memory_allocated(execution_device)
    gpu_peak_reserved = torch.cuda.max_memory_reserved(execution_device)
    gpu_current_allocated = torch.cuda.memory_allocated(execution_device)
    gpu_current_reserved = torch.cuda.memory_reserved(execution_device)
    gpu_free_end, gpu_total_end = torch.cuda.mem_get_info(execution_device)

    effective_prompt_lens_list = [int(x) for x in effective_prompt_lens.detach().cpu().tolist()]
    full_texts = tokenizer.batch_decode(output_ids, skip_special_tokens=True)
    generated_texts = tokenizer.batch_decode(output_ids[:, padded_prompt_len:], skip_special_tokens=True)
    generated_token_ids = output_ids[:, padded_prompt_len:].detach().cpu().tolist()

    metrics_payload = {
        "success": True,
        "task": args.task_name,
        "method": args.method_name,
        "model": model_name,
        "codec": args.codec_name,
        "case_key": args.case_key,
        "prompt_mode": args.prompt_mode,
        "batch_size": int(args.batch_size),
        "ctx_len": int(args.prompt_len),
        "prompt_len": int(args.prompt_len),
        "padded_prompt_len": int(padded_prompt_len),
        "effective_prompt_lens": effective_prompt_lens_list,
        "gen_len": int(args.gen_len),
        "actual_generated_len": int(actual_generated_len),
        "generated_tokens": int(num_generated_tokens),
        "gpu_reserve_gb": float(args.gpu_reserve_gb),
        "gpu_reserve": gpu_reserve_info,
        "gpu_peak_reserved_mb": float(gpu_peak_reserved / (1024.0 * 1024.0)),
        "gpu_current_allocated_mb": float(gpu_current_allocated / (1024.0 * 1024.0)),
        "gpu_current_reserved_mb": float(gpu_current_reserved / (1024.0 * 1024.0)),
        "gpu_free_end_mb": float(gpu_free_end / (1024.0 * 1024.0)),
        "gpu_total_mb": float(gpu_total_end / (1024.0 * 1024.0)),
        "loops": int(args.loops),
        "e2e_latency_ms": float(total_latency * 1000.0),
        "prefill_latency_ms": float(prefill_latency * 1000.0),
        "decode_latency_ms": float(decode_latency * 1000.0),
        "ttft_ms": ttft_ms,
        "tpot_ms": tpot_ms,
        "token_latency_ms": token_latency_ms,
        "token_latency_ms_per_loop": per_loop_token_latency_ms,
        "tokens_per_s": float(total_throughput),
        "prefill_tokens_per_s": float(prefill_throughput),
        "decode_tokens_per_s": float(decode_throughput),
        "gpu_peak_mem_mb": float(gpu_peak_mem / (1024.0 * 1024.0)),
        "cpu_offload": args.weight_placement == "cpu_offload",
        "kv_offload": True,
        "hs_offload": False,
        "hf_baseline": True,
        "weight_placement": args.weight_placement,
        "pin_kv_cache": bool(args.pin_kv_cache),
        "async_kv_offload": False,
        "adapter.kv_offload_attn_device": str(args.kv_offload_attn_device),
        "quant_bits": int(args.quant_bits),
        "quant_group_size": int(args.quant_group_size),
        "resident_kv": False,
        "model_bytes": float(model_bytes(config)),
        "cache_bytes": float(cache_bytes(config, args.batch_size, padded_prompt_len + actual_generated_len)),
        "hidden_bytes": float(hidden_bytes(config, args.batch_size, padded_prompt_len + actual_generated_len)),
    }

    profile_payload = {
        "sections": {},
        "counters": {},
        "values": dict(metrics_payload),
    }
    profile_payload["values"]["run_model_metrics"] = metrics_payload
    profile_payload["values"]["run_model"] = {
        "task": args.task_name,
        "method": args.method_name,
        "model": model_name,
        "codec": args.codec_name,
        "case_key": args.case_key,
        "prompt_mode": args.prompt_mode,
        "batch_size": int(args.batch_size),
        "prompt_len": int(args.prompt_len),
        "ctx_len": int(args.prompt_len),
        "padded_prompt_len": int(padded_prompt_len),
        "gen_len": int(args.gen_len),
        "actual_generated_len": int(actual_generated_len),
        "generated_tokens": int(num_generated_tokens),
        "success": True,
        "weight_placement": args.weight_placement,
        "kv_offload_attn_device": args.kv_offload_attn_device,
        "loops": int(args.loops),
    }

    if artifact_root is not None:
        write_text(artifact_root / "command.txt", build_invocation_artifact())
        write_text(
            artifact_root / "generated_text.txt",
            build_generated_text_report(full_texts, generated_texts, effective_prompt_lens_list),
        )
        write_json(artifact_root / "generated_token_ids.json", {"generated_token_ids": generated_token_ids})
        write_json(artifact_root / "metrics.json", metrics_payload)
        write_json(artifact_root / "profile.json", profile_payload)

    print("Summary:")
    print(f"costs = {costs}, prefill_timings = {prefill_timings}")
    print(
        f"e2e_latency_ms={metrics_payload['e2e_latency_ms']:.2f} "
        f"ttft_ms={ttft_ms} tpot_ms={tpot_ms} "
        f"gpu_peak_mem_mb={metrics_payload['gpu_peak_mem_mb']:.2f}"
    )


def build_arg_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=str, required=True, help="model name or path")
    parser.add_argument("--loops", type=int, default=3, help="Number of token generation iterations")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--prompt-len", type=int, default=512, help="prompt length")
    parser.add_argument("--gen-len", type=int, default=32, help="number of tokens to generate")
    parser.add_argument(
        "--prompt-mode",
        type=str,
        default="default",
        choices=["default", "long_default", "mixed_length", "early_eos"],
    )
    parser.add_argument("--weight-placement", type=str, required=True, choices=["gpu", "cpu_offload"])
    parser.add_argument(
        "--quant-bits",
        type=int,
        default=4,
        choices=[4, 8, 16],
        help="model weight quantization bits; matches HS_WEIGHT_QUANT_BITS in the DeepSpeed sweep",
    )
    parser.add_argument(
        "--quant-group-size",
        type=int,
        default=64,
        help="model weight quantization group size; matches HS_WEIGHT_GROUP_SIZE in the DeepSpeed sweep",
    )
    parser.add_argument("--kv-offload-attn-device", type=str, default="cuda", choices=["cpu", "cuda"])
    parser.add_argument("--pin-kv-cache", type=int, default=1, choices=[0, 1])
    parser.add_argument("--gpu-reserve-gb", type=float, default=0.0)
    parser.add_argument("--artifacts-dir", type=str, default=None, help="Directory for structured output artifacts.")
    parser.add_argument("--task-name", type=str, default="hf_baseline_latency_sweep")
    parser.add_argument("--method-name", type=str, default="hf_baseline")
    parser.add_argument("--codec-name", type=str, default="none")
    parser.add_argument("--case-key", type=str, default=None)
    return parser


if __name__ == "__main__":
    parser = build_arg_parser()
    cli_args = parser.parse_args()
    run_generation(cli_args)
