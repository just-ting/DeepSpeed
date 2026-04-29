"""
Run OPT with huggingface or deepspeed.

Reference:
https://github.com/FMInference/FlexGen/blob/main/benchmark/hf_ds/hf_opt.py
"""

import argparse
import gc
import json
import os
import re
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F
import deepspeed
from deepspeed.accelerator import get_accelerator
import deepspeed.comm as dist
from accelerate import init_empty_weights
from transformers import (AutoConfig, AutoTokenizer, AutoModelForCausalLM, 
                          BloomForCausalLM, OPTForCausalLM, LlamaForCausalLM,
                        )
from transformers.generation.logits_process import LogitsProcessorList
from transformers.deepspeed import HfDeepSpeedConfig
from deepspeed.runtime.test.zero_inference.timer import timers
from deepspeed.runtime.test.zero_inference.prompt_smoke import (
    ForceBatchEosAfterStep,
    build_smoke_prompts,
    validate_smoke_prompt_lengths,
)
from deepspeed.runtime.test.zero_inference.utils import (
    GB,
    add_model_hooks,
    cache_bytes,
    get_filename,
    get_quant_config,
    hidden_bytes,
    meta_to_cpu,
    model_bytes,
    write_benchmark_log,
)

from deepspeed.runtime.hs_offload.profiler import nvtx_range as _hs_nvtx_range


def semantic_nvtx_range(name: str):
    return _hs_nvtx_range(name)


def semantic_nvtx_mark(name: str) -> None:
    if torch.cuda.is_available():
        torch.cuda.nvtx.mark(str(name))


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


def base_profile_payload():
    payload = {"sections": {}, "counters": {}, "values": {}}
    from deepspeed.runtime.hs_offload import profiler as hs_profiler

    if hs_profiler.enabled():
        payload = hs_profiler.get_profiler().summary()
    payload.setdefault("sections", {})
    payload.setdefault("counters", {})
    payload.setdefault("values", {})
    return payload


def get_runtime_profile_summary(runtime):
    if runtime is None:
        return None
    return runtime.profiler_summary()


def get_runtime_backend_policy(runtime):
    if runtime is None:
        return None
    return runtime.decode_backend_policy()


def get_nvme_swapper(model):
    from deepspeed.inference.quantization.utils import get_AsyncPartitionedParameterSwapper

    return get_AsyncPartitionedParameterSwapper(model)


def _append_unique_persistent_parameters(owner, params):
    if owner is None or not hasattr(owner, "persistent_parameters"):
        return

    current = list(getattr(owner, "persistent_parameters") or [])
    seen = {id(p) for p in current}

    for p in params:
        if id(p) not in seen:
            current.append(p)
            seen.add(id(p))

    setattr(owner, "persistent_parameters", current)


def _release_nvme_partitions_for_resident_params(params):
    try:
        from deepspeed.runtime.zero.offload_config import OffloadDeviceEnum
    except Exception:
        return

    nvme_params = []
    for p in params:
        ds_tensor = getattr(p, "ds_tensor", None)
        if (
            getattr(ds_tensor, "final_location", None) == OffloadDeviceEnum.nvme
            and getattr(p, "nvme_swapper", None) is not None
        ):
            nvme_params.append(p)

    if nvme_params:
        nvme_params[0].nvme_swapper.remove_partition_and_release_buffers(nvme_params)


def make_zero_kv_resident(
    ds_engine,
    pattern=r"\.self_attn\.(k_proj|v_proj)\.weight$",
    debug=False,
):
    """
    Keep Llama-family K/V projection weights resident under ZeRO-3 inference.
    Default pattern matches:
      model.layers.N.self_attn.k_proj.weight
      model.layers.N.self_attn.v_proj.weight
    """
    regex = re.compile(pattern)
    named = list(ds_engine.module.named_parameters())
    selected = [(name, p) for name, p in named if regex.search(name)]

    if not selected:
        sample_names = [name for name, _ in named[:20]]
        raise RuntimeError(
            f"--resident-kv did not match any parameters with pattern={pattern!r}. "
            f"First parameter names: {sample_names}"
        )

    non_zero = [name for name, p in selected if not hasattr(p, "ds_id")]
    if non_zero:
        raise RuntimeError(
            "--resident-kv must run after deepspeed.initialize() with ZeRO-3. "
            f"Matched non-ZeRO params: {non_zero[:8]}"
        )

    params = sorted(
        [p for _, p in selected],
        key=lambda p: int(getattr(p, "ds_id", -1)),
    )

    for name, p in selected:
        p.ds_persist = True
        p._hs_resident_kv = True
        p._hs_resident_kv_name = name

    optimizer = getattr(ds_engine, "optimizer", None)
    parameter_offload = getattr(optimizer, "parameter_offload", None)

    _append_unique_persistent_parameters(optimizer, params)
    _append_unique_persistent_parameters(parameter_offload, params)

    with torch.no_grad():
        params[0].all_gather(params)

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    _release_nvme_partitions_for_resident_params(params)

    total_numel = sum(int(getattr(p, "ds_numel", p.numel())) for p in params)
    total_live_bytes = sum(
        int(getattr(p, "ds_numel", p.numel())) * max(int(p.element_size()), 1)
        for p in params
    )

    info = {
        "enabled": True,
        "pattern": pattern,
        "param_count": len(selected),
        "param_names": [name for name, _ in selected],
        "param_numel": total_numel,
        "approx_live_bytes": total_live_bytes,
    }

    print(
        f"[ResidentKV] matched {len(selected)} params, "
        f"numel={total_numel:,}, "
        f"approx_live_bytes={total_live_bytes / (1024 ** 2):.2f} MiB",
        flush=True,
    )

    if debug:
        for name, p in selected:
            print(
                "[ResidentKV]",
                name,
                "ds_id=", getattr(p, "ds_id", None),
                "ds_status=", getattr(p, "ds_status", None),
                "ds_persist=", getattr(p, "ds_persist", None),
                "device=", getattr(getattr(p, "data", None), "device", None),
                "shape=", tuple(p.shape),
                "weight_quantized=", getattr(p, "weight_quantized", False),
                flush=True,
            )

    return info

def verify_resident_kv_after_generate(model):
    bad = []
    good = 0

    for name, p in model.named_parameters():
        if getattr(p, "_hs_resident_kv", False):
            ok = (
                getattr(p, "ds_persist", False)
                and str(getattr(p, "ds_status", "")) == "ZeroParamStatus.AVAILABLE"
                and p.data.device.type == "cuda"
            )
            if ok:
                good += 1
            else:
                bad.append(
                    {
                        "name": name,
                        "ds_status": str(getattr(p, "ds_status", None)),
                        "ds_persist": bool(getattr(p, "ds_persist", False)),
                        "device": str(p.data.device),
                    }
                )

    print(f"[ResidentKV:post-generate] good={good}, bad={len(bad)}", flush=True)
    return {"good": good, "bad": len(bad), "bad_params": bad[:16]}

def patch_zero_parameter_container_for_late_module(module):
    """
    DeepSpeed ZeRO-3 replaces module._parameters with ZeROOrderedDict during
    initialize(). Modules attached after deepspeed.initialize() still have plain
    dict _parameters, which breaks DeepSpeedEngine._forward_prologue.

    CPUQProjection has no nn.Parameter, but its _parameters container still must
    support _in_forward.
    """
    try:
        from deepspeed.runtime.zero.parameter_offload import ZeROOrderedDict
    except Exception as exc:
        raise RuntimeError(
            "Failed to import ZeROOrderedDict for late-added CPUQProjection."
        ) from exc

    for submodule in module.modules():
        if isinstance(getattr(submodule, "_parameters", None), ZeROOrderedDict):
            continue

        old_params = submodule._parameters
        new_params = ZeROOrderedDict(parent_module=submodule)

        for key, param in old_params.items():
            new_params[key] = param

        submodule._original_parameters = old_params
        submodule._parameters = new_params

def _infer_layer_idx_from_q_proj_name(name: str) -> int:
    # e.g. model.layers.12.self_attn.q_proj.weight
    m = re.search(r"\.layers\.(\d+)\.self_attn\.q_proj\.weight$", name)
    if m is None:
        m = re.search(r"model\.layers\.(\d+)\.self_attn\.q_proj\.weight$", name)
    return int(m.group(1)) if m is not None else -1

class CPUQProjection(nn.Module):
    """
    q_proj replacement:
      - owns no nn.Parameter, so ZeRO-3 will not fetch W_Q
      - keeps W_Q on CPU
      - moves only current hidden token to CPU and projected Q back to GPU
    """

    def __init__(
        self,
        weight_cpu: torch.Tensor,
        bias_cpu: torch.Tensor = None,
        compute_dtype: torch.dtype = torch.float32,
        name: str = "",
        kernel: str = "fp32",
        strict_int4: bool = False,
    ):
        super().__init__()
        self.name = name
        self.compute_dtype = compute_dtype
        self.kernel = kernel

        self.out_features = int(weight_cpu.shape[0])
        self.in_features = int(weight_cpu.shape[1])

        self.strict_int4 = bool(strict_int4)

        self.q4_forward_vectors = 0
        self.fp32_fallback_vectors = 0

        if kernel == "q4_0":
            import q4_cpu
            self.q4_cpu = q4_cpu

            weight_fp32 = weight_cpu.detach().to("cpu", dtype=torch.float32).contiguous()
            qret = q4_cpu.quantize_q4_0(weight_fp32)

            if isinstance(qret, (tuple, list)):
                if len(qret) != 2:
                    raise RuntimeError(
                        f"q4_cpu.quantize_q4_0() should return (qweight, qscales), got len={len(qret)}"
                    )
                qweight, qscales = qret
                self.register_buffer("q_weight", qweight.contiguous(), persistent=False)
                self.register_buffer("q_scales", qscales.contiguous(), persistent=False)
            else:
                self.register_buffer("q_weight", qret.contiguous(), persistent=False)
                self.q_scales = None

            if strict_int4:
                self.weight_cpu = None
            else:
                self.register_buffer("weight_cpu", weight_fp32, persistent=False)

            del weight_fp32

        elif kernel == "ggml_q4_0":
            import ggml_q4_cpu
            self.q4_cpu = ggml_q4_cpu

            weight_fp32 = weight_cpu.detach().to("cpu", dtype=torch.float32).contiguous()
            qret = ggml_q4_cpu.quantize_q4_0(weight_fp32)

            if isinstance(qret, (tuple, list)):
                if len(qret) != 2:
                    raise RuntimeError(
                        f"ggml_q4_cpu.quantize_q4_0() should return (qweight, qscales), got len={len(qret)}"
                    )
                qweight, qscales = qret
                self.register_buffer("q_weight", qweight.contiguous(), persistent=False)
                self.register_buffer("q_scales", qscales.contiguous(), persistent=False)
            else:
                self.register_buffer("q_weight", qret.contiguous(), persistent=False)
                self.q_scales = None

            if strict_int4:
                self.weight_cpu = None
            else:
                self.register_buffer("weight_cpu", weight_fp32, persistent=False)

            del weight_fp32

        else:
            self.q4_cpu = None
            self.q_scales = None
            self.q_weight = None

            self.register_buffer(
                "weight_cpu",
                weight_cpu.detach().to("cpu", dtype=compute_dtype).contiguous(),
                persistent=False,
            )
        # Always define bias_cpu for both kernels.
        if bias_cpu is not None:
            bias_dtype = torch.float32 if kernel in ("q4_0", "ggml_q4_0") else compute_dtype
            self.register_buffer(
                "bias_cpu",
                bias_cpu.detach().to("cpu", dtype=bias_dtype).contiguous(),
                persistent=False,
            )
        else:
            self.bias_cpu = None

        self._hs_cpu_q_projection = True

        self.forward_calls = 0
        self.forward_tokens = 0
        self.q4_forward_calls = 0
        self.fp32_fallback_calls = 0

        self.layer_idx = _infer_layer_idx_from_q_proj_name(name)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        self.forward_calls += 1
        self.forward_tokens += int(hidden_states.shape[0] * hidden_states.shape[1])

        out_device = hidden_states.device
        out_dtype = hidden_states.dtype

        if self.layer_idx >= 0:
            prefix = f"Q_PROJ_CPU_L{self.layer_idx}"
        else:
            prefix = "Q_PROJ_CPU"

        target_dtype = torch.float32 if self.kernel in ("q4_0", "ggml_q4_0") else self.compute_dtype
        
        with semantic_nvtx_range(f"{prefix}_D2H"):
            # Decode q_len=1, so this D2H payload is tiny relative to W_Q.
            hidden_cpu = hidden_states.detach().to("cpu", dtype=target_dtype).contiguous()

        with semantic_nvtx_range(f"{prefix}_LINEAR"):
            # q4_0       : q_weight + q_scales + fp32 activation
            # ggml_q4_0  : q_weight(block_q4_0 with d scale inside) + q8 activation
            if self.kernel == "q4_0" and hidden_cpu.dim() == 3 and hidden_cpu.shape[1] == 1:
                B = int(hidden_cpu.shape[0])
                x = hidden_cpu[:, 0, :].contiguous()  # [B, H]

                self.q4_forward_calls += 1
                self.q4_forward_vectors += B

                q_cpu = self.q4_cpu.q4_0_gemv_batched(
                    self.q_weight,
                    self.q_scales,
                    x,
                )

                q_cpu = q_cpu.view(B, 1, self.out_features)

                if self.bias_cpu is not None:
                    q_cpu = q_cpu + self.bias_cpu.view(1, 1, -1)

            elif self.kernel == "ggml_q4_0" and hidden_cpu.dim() == 3 and hidden_cpu.shape[1] == 1:
                B = int(hidden_cpu.shape[0])
                x = hidden_cpu[:, 0, :].contiguous()  # [B, H]

                self.q4_forward_calls += 1
                self.q4_forward_vectors += B

                q_cpu = self.q4_cpu.q4_0_gemv_batched(
                    self.q_weight,
                    x,
                )

                q_cpu = q_cpu.view(B, 1, self.out_features)

                if self.bias_cpu is not None:
                    q_cpu = q_cpu + self.bias_cpu.view(1, 1, -1)

            else:
                self.fp32_fallback_calls += 1
                self.fp32_fallback_vectors += int(hidden_cpu.shape[0] * hidden_cpu.shape[1])

                if self.kernel in ("q4_0", "ggml_q4_0") and self.strict_int4:
                    raise RuntimeError(
                        "[CPUQProjection] INT4-only mode hit unsupported fallback path: "
                        f"kernel={self.kernel}, hidden_cpu.shape={tuple(hidden_cpu.shape)}. "
                        "Current INT4 GEMV supports batched decode only: batch>=1, q_len=1. "
                        "Use --cpu-q-mode decode with q_len=1, or implement q_len>1 INT4 GEMM."
                    )

                q_cpu = F.linear(hidden_cpu, self.weight_cpu, self.bias_cpu)
        
        with semantic_nvtx_range(f"{prefix}_H2D"):
            # Only Q goes back to GPU.
            return q_cpu.to(device=out_device, dtype=out_dtype)

def _get_submodule_by_path(root, module_path: str):
    cur = root
    for part in module_path.split("."):
        if part.isdigit():
            cur = cur[int(part)]
        else:
            cur = getattr(cur, part)
    return cur


def _materialize_zero_weight_to_cpu(attn_module, param, dtype=torch.float16):
    """
    param must be AVAILABLE/full when this is called.
    Reuse LlamaAttention's quantized-weight materializer when present.
    """
    if hasattr(attn_module, "_hs_materialize_projection_weight"):
        live_weight = attn_module._hs_materialize_projection_weight(param)
    else:
        live_weight = param.data

    return live_weight.detach().to("cpu", dtype=dtype).contiguous()


def make_zero_q_cpu_resident(
    ds_engine,
    pattern=r"\.self_attn\.q_proj\.weight$",
    compute_dtype=torch.float32,
    store_dtype=torch.float16,
    debug=False,
    decode_only=False,
    cpu_q_kernel="fp32",
    cpu_q_strict_int4=False,
):
    """
    Replace Llama-family q_proj modules with CPU-only projection modules.

    This prevents W_Q from participating in ZeRO forward fetch, because the new
    q_proj has no nn.Parameter. The old ZeRO q_proj.weight is materialized once,
    copied to CPU, then removed from the live module graph.
    """
    regex = re.compile(pattern)
    model = ds_engine.module
    named = list(model.named_parameters())
    selected = [(name, p) for name, p in named if regex.search(name)]

    total_q4_weight_bytes = 0
    total_q4_scale_bytes = 0
    total_fp32_ref_bytes = 0

    if not selected:
        sample_names = [name for name, _ in named[:20]]
        raise RuntimeError(
            f"--cpu-q did not match any parameters with pattern={pattern!r}. "
            f"First parameter names: {sample_names}"
        )

    non_zero = [name for name, p in selected if not hasattr(p, "ds_id")]
    if non_zero:
        raise RuntimeError(
            "--cpu-q must run after deepspeed.initialize() with ZeRO-3. "
            f"Matched non-ZeRO params: {non_zero[:8]}"
        )

    params = sorted([p for _, p in selected], key=lambda p: int(getattr(p, "ds_id", -1)))

    # One-time gather W_Q so we can copy full weights to CPU.
    with torch.no_grad():
        params[0].all_gather(params)

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    replaced = []
    total_numel = 0
    total_cpu_bytes = 0

    with torch.no_grad():
        for name, p in selected:
            # name example:
            #   model.layers.0.self_attn.q_proj.weight
            module_path = name.rsplit(".", 2)[0]  # model.layers.0.self_attn
            attn_module = _get_submodule_by_path(model, module_path)

            weight_cpu = _materialize_zero_weight_to_cpu(
                attn_module,
                p,
                dtype=store_dtype,
            )

            bias_cpu = None
            old_q_proj = getattr(attn_module, "q_proj")
            old_bias = getattr(old_q_proj, "bias", None)
            if old_bias is not None:
                bias_cpu = old_bias.detach().to("cpu", dtype=store_dtype).contiguous()

            cpu_q_proj = CPUQProjection(
                weight_cpu=weight_cpu,
                bias_cpu=bias_cpu,
                compute_dtype=compute_dtype,
                name=name,
                kernel=cpu_q_kernel,
                strict_int4=cpu_q_strict_int4,
            )

            patch_zero_parameter_container_for_late_module(cpu_q_proj)

            if hasattr(cpu_q_proj, "q_weight") and cpu_q_proj.q_weight is not None:
                total_q4_weight_bytes += int(cpu_q_proj.q_weight.numel() * cpu_q_proj.q_weight.element_size())

            if hasattr(cpu_q_proj, "q_scales") and cpu_q_proj.q_scales is not None:
                total_q4_scale_bytes += int(cpu_q_proj.q_scales.numel() * cpu_q_proj.q_scales.element_size())

            if hasattr(cpu_q_proj, "weight_cpu") and cpu_q_proj.weight_cpu is not None:
                total_fp32_ref_bytes += int(cpu_q_proj.weight_cpu.numel() * cpu_q_proj.weight_cpu.element_size())

            if decode_only:
                # Keep original ZeRO q_proj for prefill.
                # Decode path will explicitly call q_proj_cpu.
                setattr(attn_module, "q_proj_cpu", cpu_q_proj)
                attn_module._hs_cpu_q_projection = True
                attn_module._hs_cpu_q_decode_only = True
                attn_module._hs_cpu_q_projection_name = name
            else:
                # Current Phase 1 behavior: replace q_proj for both prefill and decode.
                setattr(attn_module, "q_proj", cpu_q_proj)
                attn_module._hs_cpu_q_projection = True
                attn_module._hs_cpu_q_decode_only = False
                attn_module._hs_cpu_q_projection_name = name

            total_numel += int(weight_cpu.numel())
            if hasattr(cpu_q_proj, "weight_cpu") and cpu_q_proj.weight_cpu is not None:
                total_cpu_bytes += int(
                    cpu_q_proj.weight_cpu.numel() * cpu_q_proj.weight_cpu.element_size()
                )

            replaced.append(name)

            # Free the temporary full GPU copy of the old ZeRO param.
            try:
                if hasattr(p, "partition"):
                    p.partition(free_data=True)
            except Exception as exc:
                if debug:
                    print(f"[CPUQ] warning: failed to partition old {name}: {exc}", flush=True)

    info = {
        "enabled": True,
        "decode_only": bool(decode_only),
        "pattern": pattern,
        "param_count": len(replaced),
        "param_names": replaced,
        "param_numel": total_numel,
        "cpu_weight_bytes": total_cpu_bytes,
        "compute_dtype": str(compute_dtype),
        "store_dtype": str(store_dtype),
        "kernel": cpu_q_kernel,
        "q4_weight_bytes": total_q4_weight_bytes,
        "q4_scale_bytes": total_q4_scale_bytes,
        "fp32_ref_bytes": total_fp32_ref_bytes,
    }

    print(
        f"[CPUQ] replaced {len(replaced)} q_proj modules, "
        f"decode_only={decode_only}, "
        f"kernel={cpu_q_kernel}, "
        f"numel={total_numel:,}, "
        f"cpu_weight_bytes={total_cpu_bytes / (1024 ** 2):.2f} MiB, "
        f"compute_dtype={compute_dtype}",
        flush=True,
    )

    if debug:
        for name in replaced:
            print(f"[CPUQ] {name}", flush=True)

    return info


def verify_cpu_q_after_generate(model):
    good = 0
    bad = []

    for layer_idx, layer in enumerate(getattr(model.model, "layers", [])):
        q_proj = getattr(layer.self_attn, "q_proj", None)
        ok = (
            getattr(q_proj, "_hs_cpu_q_projection", False)
            and hasattr(q_proj, "weight_cpu")
            and q_proj.weight_cpu.device.type == "cpu"
            and len(list(q_proj.parameters(recurse=False))) == 0
        )
        if ok:
            good += 1
        else:
            bad.append(
                {
                    "layer": layer_idx,
                    "type": type(q_proj).__name__,
                    "has_cpu_weight": hasattr(q_proj, "weight_cpu"),
                    "param_count": len(list(q_proj.parameters(recurse=False))) if q_proj is not None else None,
                    "device": str(getattr(getattr(q_proj, "weight_cpu", None), "device", None)),
                }
            )

    print(f"[CPUQ:post-generate] good={good}, bad={len(bad)}", flush=True)
    return {"good": good, "bad": len(bad), "bad_modules": bad[:16]}


def verify_decode_only_cpu_q_after_generate(model):
    good = 0
    bad = []

    total_forward_calls = 0
    total_forward_tokens = 0
    total_q4_forward_calls = 0
    total_fp32_fallback_calls = 0
    total_q4_forward_vectors = 0
    total_fp32_fallback_vectors = 0

    total_fp32_ref_bytes = 0
    total_q4_weight_bytes = 0
    total_q4_scale_bytes = 0

    layers_with_fp32_ref = []
    layers_with_int4_weight = []
    layers_missing_int4_weight = []
    layers_strict_int4 = []
    layers_non_strict_int4 = []

    q_weight_devices = set()
    q_scale_devices = set()
    fp32_ref_devices = set()
    kernel_counts = {}

    for layer_idx, layer in enumerate(getattr(model.model, "layers", [])):
        attn = layer.self_attn
        q_proj_cpu = getattr(attn, "q_proj_cpu", None)
        q_proj = getattr(attn, "q_proj", None)

        if q_proj_cpu is not None:
            total_forward_calls += int(getattr(q_proj_cpu, "forward_calls", 0))
            total_forward_tokens += int(getattr(q_proj_cpu, "forward_tokens", 0))
            total_q4_forward_calls += int(getattr(q_proj_cpu, "q4_forward_calls", 0))
            total_fp32_fallback_calls += int(getattr(q_proj_cpu, "fp32_fallback_calls", 0))
            total_q4_forward_vectors += int(getattr(q_proj_cpu, "q4_forward_vectors", 0))
            total_fp32_fallback_vectors += int(getattr(q_proj_cpu, "fp32_fallback_vectors", 0))

        kernel = getattr(q_proj_cpu, "kernel", None)
        strict_int4 = bool(getattr(q_proj_cpu, "strict_int4", False))
        is_int4_kernel = kernel in ("q4_0", "ggml_q4_0")

        if kernel is not None:
            kernel_counts[kernel] = kernel_counts.get(kernel, 0) + 1

        q_weight = getattr(q_proj_cpu, "q_weight", None)
        q_scales = getattr(q_proj_cpu, "q_scales", None)
        fp32_ref = getattr(q_proj_cpu, "weight_cpu", None)

        has_int4_weight = torch.is_tensor(q_weight) and q_weight.device.type == "cpu"
        has_q_scales = torch.is_tensor(q_scales) and q_scales.device.type == "cpu"
        has_fp32_ref = torch.is_tensor(fp32_ref)

        if has_int4_weight:
            layers_with_int4_weight.append(layer_idx)
            q_weight_devices.add(str(q_weight.device))
            total_q4_weight_bytes += int(q_weight.numel() * q_weight.element_size())
        elif is_int4_kernel:
            layers_missing_int4_weight.append(layer_idx)

        if has_q_scales:
            q_scale_devices.add(str(q_scales.device))
            total_q4_scale_bytes += int(q_scales.numel() * q_scales.element_size())

        if has_fp32_ref:
            layers_with_fp32_ref.append(layer_idx)
            fp32_ref_devices.add(str(fp32_ref.device))
            total_fp32_ref_bytes += int(fp32_ref.numel() * fp32_ref.element_size())

        if is_int4_kernel and strict_int4:
            layers_strict_int4.append(layer_idx)
        elif is_int4_kernel:
            layers_non_strict_int4.append(layer_idx)

        q_proj_cpu_param_count = (
            len(list(q_proj_cpu.parameters(recurse=True)))
            if q_proj_cpu is not None
            else None
        )

        base_ok = (
            q_proj_cpu is not None
            and getattr(q_proj_cpu, "_hs_cpu_q_projection", False)
            and q_proj_cpu_param_count == 0
            and q_proj is not None
            and hasattr(q_proj, "weight")
        )

        if is_int4_kernel:
            if strict_int4:
                # Strict INT4-only success condition:
                #   - packed INT4 weight exists on CPU
                #   - no fp32 fallback W_Q copy exists
                #   - no nn.Parameter in CPUQProjection
                ok = base_ok and has_int4_weight and not has_fp32_ref
            else:
                # Non-strict q4 mode may keep fp32 fallback copy.
                ok = base_ok and has_int4_weight
        else:
            # fp32 CPU-Q mode should have weight_cpu.
            ok = base_ok and has_fp32_ref

        if ok:
            good += 1
        else:
            bad.append(
                {
                    "layer": layer_idx,
                    "kernel": kernel,
                    "strict_int4": strict_int4,
                    "q_proj_type": type(q_proj).__name__ if q_proj is not None else None,
                    "q_proj_cpu_type": type(q_proj_cpu).__name__ if q_proj_cpu is not None else None,
                    "q_proj_cpu_param_count": q_proj_cpu_param_count,
                    "q_proj_has_weight": hasattr(q_proj, "weight") if q_proj is not None else False,
                    "has_int4_weight": has_int4_weight,
                    "has_q_scales": has_q_scales,
                    "has_fp32_ref": has_fp32_ref,
                    "q_weight_device": str(getattr(q_weight, "device", None)),
                    "q_scales_device": str(getattr(q_scales, "device", None)),
                    "fp32_ref_device": str(getattr(fp32_ref, "device", None)),
                    "q_weight_shape": tuple(q_weight.shape) if torch.is_tensor(q_weight) else None,
                    "q_scales_shape": tuple(q_scales.shape) if torch.is_tensor(q_scales) else None,
                    "fp32_ref_shape": tuple(fp32_ref.shape) if torch.is_tensor(fp32_ref) else None,
                    "forward_calls": int(getattr(q_proj_cpu, "forward_calls", 0)) if q_proj_cpu is not None else 0,
                    "forward_tokens": int(getattr(q_proj_cpu, "forward_tokens", 0)) if q_proj_cpu is not None else 0,
                    "q4_forward_calls": int(getattr(q_proj_cpu, "q4_forward_calls", 0)) if q_proj_cpu is not None else 0,
                    "q4_forward_vectors": int(getattr(q_proj_cpu, "q4_forward_vectors", 0)) if q_proj_cpu is not None else 0,
                    "fp32_fallback_calls": int(getattr(q_proj_cpu, "fp32_fallback_calls", 0)) if q_proj_cpu is not None else 0,
                    "fp32_fallback_vectors": int(getattr(q_proj_cpu, "fp32_fallback_vectors", 0)) if q_proj_cpu is not None else 0,
                }
            )

    strict_int4_ok = (
        len(layers_strict_int4) > 0
        and total_q4_weight_bytes > 0
        and total_fp32_ref_bytes == 0
        and total_q4_forward_calls > 0
        and total_q4_forward_vectors > 0
        and total_fp32_fallback_calls == 0
        and total_fp32_fallback_vectors == 0
        and len(bad) == 0
    )

    print(
        f"[CPUQ:decode-only:post-generate] "
        f"good={good}, bad={len(bad)}, "
        f"total_forward_calls={total_forward_calls}, "
        f"total_forward_tokens={total_forward_tokens}, "
        f"total_q4_forward_calls={total_q4_forward_calls}, "
        f"total_q4_forward_vectors={total_q4_forward_vectors}, "
        f"total_fp32_fallback_calls={total_fp32_fallback_calls}, "
        f"total_fp32_fallback_vectors={total_fp32_fallback_vectors}, "
        f"total_fp32_ref_bytes={total_fp32_ref_bytes}, "
        f"total_q4_weight_bytes={total_q4_weight_bytes}, "
        f"total_q4_scale_bytes={total_q4_scale_bytes}, "
        f"strict_int4_ok={strict_int4_ok}",
        flush=True,
    )

    if layers_with_fp32_ref:
        print(
            f"[CPUQ:decode-only:fp32-ref-leftover] "
            f"layers={layers_with_fp32_ref[:16]} "
            f"count={len(layers_with_fp32_ref)}",
            flush=True,
        )

    if layers_missing_int4_weight:
        print(
            f"[CPUQ:decode-only:missing-int4-weight] "
            f"layers={layers_missing_int4_weight[:16]} "
            f"count={len(layers_missing_int4_weight)}",
            flush=True,
        )

    return {
        "good": good,
        "bad": len(bad),
        "bad_modules": bad[:16],

        "total_forward_calls": total_forward_calls,
        "total_forward_tokens": total_forward_tokens,
        "total_q4_forward_calls": total_q4_forward_calls,
        "total_q4_forward_vectors": total_q4_forward_vectors,
        "total_fp32_fallback_calls": total_fp32_fallback_calls,
        "total_fp32_fallback_vectors": total_fp32_fallback_vectors,

        "total_fp32_ref_bytes": total_fp32_ref_bytes,
        "total_q4_weight_bytes": total_q4_weight_bytes,
        "total_q4_scale_bytes": total_q4_scale_bytes,

        "layers_with_fp32_ref": layers_with_fp32_ref,
        "layers_with_int4_weight": layers_with_int4_weight,
        "layers_missing_int4_weight": layers_missing_int4_weight,
        "layers_strict_int4": layers_strict_int4,
        "layers_non_strict_int4": layers_non_strict_int4,

        "q_weight_devices": sorted(q_weight_devices),
        "q_scale_devices": sorted(q_scale_devices),
        "fp32_ref_devices": sorted(fp32_ref_devices),
        "kernel_counts": kernel_counts,

        "strict_int4_ok": strict_int4_ok,
    }

def verify_no_active_q_proj_parameters(model, pattern=r"\.self_attn\.q_proj\.weight$"):
    regex = re.compile(pattern)
    leftovers = [name for name, _ in model.named_parameters() if regex.search(name)]

    print(
        f"[CPUQ:active-param-check] leftover_q_proj_weight_params={len(leftovers)}",
        flush=True,
    )

    if leftovers:
        for name in leftovers[:16]:
            print(f"[CPUQ:active-param-leftover] {name}", flush=True)

    return {
        "leftover_count": len(leftovers),
        "leftovers": leftovers[:16],
    }


def get_tokenizer(model_name, config):
    if config.model_type == "opt":
        # opt175b is not available on HF (at this time),
        # so as a hack we use opt66b which has similar tokenizer. 
        tokenizer = AutoTokenizer.from_pretrained(
            model_name.replace("175b", "66b"), 
            padding_side="left" 
        )
    else:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        # Decoder-only generation expects left padding so HF can derive the
        # correct per-sample position_ids / attention_mask semantics.
        tokenizer.padding_side = "left"

    tokenizer.pad_token = tokenizer.eos_token

    return tokenizer


def get_model_config(model_name):
    if "175b" in model_name:
        config = AutoConfig.from_pretrained("facebook/opt-66b")
        config.hidden_size = 12288
        config.word_embed_proj_dim = 12288
        config.ffn_dim = 12288 * 4
        config.num_attention_heads = 96
        config.num_hidden_layers = 96
    else:
        config = AutoConfig.from_pretrained(model_name, trust_remote_code=True)

    if 'bloom' in model_name:
        config.model_type = 'bloom'

    return config


def get_ds_model(
    model_name,
    cpu_offload,
    disk_offload,
    offload_dir,
    dummy_weights,
    bits,
    group_size,
    batch_size,
    pin_memory,
    use_gds,
    resident_kv=False,
    resident_kv_pattern=r"\.self_attn\.(k_proj|v_proj)\.weight$",
    resident_kv_debug=False,
    cpu_q=False,
    cpu_q_pattern=r"\.self_attn\.q_proj\.weight$",
    cpu_q_debug=False,
    cpu_q_compute_dtype="fp32",
    cpu_q_mode="all",
    cpu_q_kernel="fp32",
    cpu_q_strict_int4=False,
):
    config = get_model_config(model_name)
    hidden_size = config.hidden_size
    deepspeed.init_distributed("nccl")

    if getattr(config, 'torch_dtype', None) is None:
        dtype = torch.float16
    else:
        dtype = config.torch_dtype

    ds_config = {
        "fp16": {
            "enabled": dtype == torch.float16,
        },
        "bf16": {
            "enabled": dtype == torch.bfloat16,
        },
        "zero_optimization": {
            "stage": 3,
            "stage3_prefetch_bucket_size": 2 * hidden_size * hidden_size, 
            "stage3_param_persistence_threshold": hidden_size,
            "stage3_max_live_parameters": 2 * hidden_size * hidden_size,
        },
        "steps_per_print": 2000,
        "train_batch_size": batch_size,
        "wall_clock_breakdown": False,
    }

    if bits not in (4, 8, 16):
        raise ValueError(f"Unsupported quant_bits={bits}; expected one of 4, 8, or 16.")

    if bits != 16:
        quant_config = get_quant_config(config, bits=bits, group_size=group_size)
        ds_config.update(quant_config)
    if cpu_offload:
        ds_config["zero_optimization"]["offload_param"] = dict(
            device="cpu", pin_memory=pin_memory
        )

    if disk_offload:
        if config.model_type == 'bloom':
            buffer_count = 3 if use_gds else 5
            buffer_size = 8*GB if use_gds else 9*GB

        elif config.model_type == 'mixtral':
            buffer_count = 10
            buffer_size = 1*GB
        else:
            buffer_count = 5
            buffer_size = 2*GB

        ds_config["zero_optimization"]["offload_param"] = dict(
            device="nvme",
            pin_memory=pin_memory,
            nvme_path=offload_dir,
            buffer_count=buffer_count,
            buffer_size=buffer_size,
        )
        ds_config["aio"] = {
            "block_size": 1048576*16,
            "queue_depth": 64,
            "thread_count": 8,
            "use_gds": use_gds,
            "single_submit": False,
            "overlap_events": True,
        }

    dschf = HfDeepSpeedConfig(
        ds_config
    )  # this tells from_pretrained to instantiate directly on gpus

    # clear cache / free memory
    get_accelerator().empty_cache()
    gc.collect()

    if config.model_type in ["bloom", "bloom-7b1"]:
        model = BloomForCausalLM.from_pretrained(
            dummy_weights or model_name, torch_dtype=dtype,
        )
    elif config.model_type == "opt":
        model = OPTForCausalLM.from_pretrained(
            dummy_weights or model_name, torch_dtype=dtype,
        )
    elif config.model_type == "llama":
        model = LlamaForCausalLM.from_pretrained(
            dummy_weights or model_name, torch_dtype=dtype,
        )
    elif config.model_type == "mixtral":
        model = AutoModelForCausalLM.from_pretrained(
            dummy_weights or model_name, torch_dtype=dtype,
        )
    else:
        raise ValueError(f"Unexpected model type: {config.model_type}")

    model = model.eval()

    ds_engine = deepspeed.initialize(model=model, config_params=ds_config)[0]
    ds_engine.module.eval()
    model = ds_engine.module

    resident_kv_info = {"enabled": False}
    if resident_kv:
        resident_kv_info = make_zero_kv_resident(
            ds_engine,
            pattern=resident_kv_pattern,
            debug=resident_kv_debug,
        )

    cpu_q_info = {"enabled": False}
    if cpu_q:
        dtype_map = {
            "fp32": torch.float32,
            "fp16": torch.float16,
            "bf16": torch.bfloat16,
        }
        q_cpu_dtype = dtype_map[cpu_q_compute_dtype]

        cpu_q_info = make_zero_q_cpu_resident(
            ds_engine,
            pattern=cpu_q_pattern,
            compute_dtype=q_cpu_dtype,
            store_dtype=q_cpu_dtype,
            debug=cpu_q_debug,
            decode_only=(cpu_q_mode == "decode"),
            cpu_q_kernel=cpu_q_kernel,
            cpu_q_strict_int4=cpu_q_strict_int4,
        )

    ds_engine._resident_kv_info = resident_kv_info
    ds_engine._cpu_q_info = cpu_q_info

    print(f"model.config = {model.config}")

    return ds_engine, model


def run_generation(
    model_name,
    batch_size,
    prompt_len,
    gen_len,
    cpu_offload,
    disk_offload,
    offload_dir,
    num_nodes,
    num_gpus_per_node,
    dummy,
    output_file,
    verbose,
    kv_offload,
    quant_bits,
    quant_group_size,
    pin_kv_cache,
    async_kv_offload,
    pin_memory,
    use_gds,
    loops,
    hs_offload=False, 
    hs_max_gen_len=None,
    hs_outlier_k=None,
    hs_codec_name="fp16",
    prompt_mode="default",
    local_rank=None,
    artifacts_dir=None,
    task_name="run_model",
    method_name=None,
    codec_name=None,
    git_commit=None,
    case_key=None,
    decode_trace_steps=0,
    decode_trace_dir=None,
    profile_last_decode_steps=0,
    resident_kv=False,
    resident_kv_pattern=r"\.self_attn\.(k_proj|v_proj)\.weight$",
    resident_kv_debug=False,
    cpu_q=False,
    cpu_q_pattern=r"\.self_attn\.q_proj\.weight$",
    cpu_q_debug=False,
    cpu_q_compute_dtype="fp32",
    cpu_q_mode="all",
    cpu_q_kernel="fp32",
    cpu_q_strict_int4=False,
):
    # Load tokenizer
    config = get_model_config(model_name)    
    tokenizer = get_tokenizer(model_name, config)
    artifact_root = maybe_mkdir(artifacts_dir)
    decode_trace_root = maybe_mkdir(decode_trace_dir) if decode_trace_dir else None

    if dummy:
        filename = os.path.join(
            offload_dir, f"{model_name.replace('/', '-')}-hf-weights/"
        )
        if not os.path.exists(filename):
            print("create dummy weights")
            with init_empty_weights():
                if config.model_type == 'opt':
                    model = OPTForCausalLM(config)
                elif config.model_type in ["bloom", "bloom-7b1"]:
                    model = BloomForCausalLM(config)
                elif config.model_type == "llama":
                    model = LlamaForCausalLM(config)
                elif config.model_type == "mixtral":
                    model = AutoModelForCausalLM(config)
                else:
                    raise ValueError(f"Unexpected model type: {config.model_type}")                    
            model.save_pretrained(
                filename, state_dict=meta_to_cpu(model.state_dict(), torch.float16)
            )
        dummy_weights = filename
    else:
        dummy_weights = None

    print("load model", flush=True)
    with torch.no_grad():
        ds_engine, model = get_ds_model(
            model_name,
            cpu_offload,
            disk_offload,
            offload_dir,
            dummy_weights,
            quant_bits,
            quant_group_size,
            batch_size,
            bool(pin_memory),
            bool(use_gds),
            bool(resident_kv),
            resident_kv_pattern,
            bool(resident_kv_debug),
            bool(cpu_q),
            cpu_q_pattern,
            bool(cpu_q_debug),
            cpu_q_compute_dtype,
            cpu_q_mode,
            cpu_q_kernel=cpu_q_kernel,
            cpu_q_strict_int4=cpu_q_strict_int4,
        )
    nvme_swapper = get_nvme_swapper(model)
    resident_kv_info = getattr(ds_engine, "_resident_kv_info", {"enabled": False})
    cpu_q_info = getattr(ds_engine, "_cpu_q_info", {"enabled": False})
    
    # ====================================================
    # 新增：初始化 HS Offload
    # ====================================================
    effective_hs_max_gen_len = hs_max_gen_len
    if hs_offload and effective_hs_max_gen_len is None:
        effective_hs_max_gen_len = int(prompt_len + gen_len)

    if hs_offload:
        from deepspeed.runtime.hs_offload.config import HSOffloadConfig
        hs_config = HSOffloadConfig(
            enabled=True, 
            max_gen_len=int(effective_hs_max_gen_len),
            device="cpu",
            outlier_k=hs_outlier_k,
            codec_name=hs_codec_name,
        )
        ds_engine.set_hidden_state_offload(enabled=True, config=hs_config)
        runtime = ds_engine.hs_runtime
    else:
        runtime = getattr(ds_engine, "hs_runtime", None)

    # Run generation
    local_batch_size = batch_size // dist.get_world_size()
    prompts, force_after_steps = build_smoke_prompts(prompt_mode, local_batch_size)

    def _batch_encode(prompts):
        if prompt_mode == "default":
            input_tokens = tokenizer.batch_encode_plus(
                prompts,
                return_tensors="pt",
                padding="max_length",
                max_length=prompt_len,
                truncation=True,
            )
        else:
            input_tokens = tokenizer.batch_encode_plus(
                prompts,
                return_tensors="pt",
                padding=True,
                max_length=prompt_len,
                truncation=True,
            )
        for t in input_tokens:
            if torch.is_tensor(input_tokens[t]):
                input_tokens[t] = input_tokens[t].to(torch.cuda.current_device())
        return input_tokens

    input_tokens = _batch_encode(prompts)
    effective_prompt_lens = input_tokens.attention_mask.sum(dim=-1).to(dtype=torch.long)
    validate_smoke_prompt_lengths(prompt_mode, effective_prompt_lens)
    padded_prompt_len = int(input_tokens.input_ids.shape[1])

    if kv_offload:
        model.set_kv_cache_offload(True, gen_len, pin_kv_cache, async_kv_offload)

    add_model_hooks(model)

    def set_model_stage(model, stage):
        model.stage = stage

    rank = dist.get_rank() if dist.is_initialized() else 0
    is_rank0 = rank == 0

    profile_last_decode_steps = int(profile_last_decode_steps)
    if profile_last_decode_steps < 0:
        raise ValueError(f"profile_last_decode_steps must be non-negative, got {profile_last_decode_steps}")
    if profile_last_decode_steps > gen_len:
        raise ValueError(
            f"profile_last_decode_steps={profile_last_decode_steps} exceeds gen_len={gen_len}"
        )
    model._profile_last_decode_steps = profile_last_decode_steps

    decode_trace_recorder = None
    if hs_offload and int(decode_trace_steps) > 0 and runtime is not None:
        from deepspeed.runtime.hs_offload.testing.trace_capture import DecodeTraceRecorder

        decode_trace_recorder = DecodeTraceRecorder(max_decode_steps=int(decode_trace_steps))
        runtime.set_decode_observer(decode_trace_recorder)

    def build_generate_kwargs():
        generate_kwargs = dict(max_new_tokens=gen_len, do_sample=False, num_beams=1, use_cache=True)
        if prompt_mode == "early_eos":
            generate_kwargs["logits_processor"] = LogitsProcessorList(
                [ForceBatchEosAfterStep(tokenizer.eos_token_id, force_after_steps)]
            )
        return generate_kwargs

    def run_generate_once(return_dict_in_generate=False, output_scores=False):
        set_model_stage(model, "prefill")
        with torch.no_grad():
            return model.generate(
                **input_tokens,
                **build_generate_kwargs(),
                return_dict_in_generate=return_dict_in_generate,
                output_scores=output_scores,
            )

    # Run
    print(f"benchmark, prompt_len = {padded_prompt_len}, execute_gen_len = {gen_len}, input_ids.shape = {input_tokens.input_ids.shape}", flush=True)

    prefill_timings = []
    per_loop_token_latency_ms = []
    timer = timers("generate-forward")
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(torch.cuda.current_device())
    for _ in range(loops):
        timer.start(sync_func=get_accelerator().synchronize)
        if hs_offload:
            runtime = ds_engine.hs_runtime
            runtime._default_triton_decode_enabled = True
            runtime.triton_decode_enabled = True
            runtime.allow_batched_triton_decode = False
        output_ids = run_generate_once()
        prefill_timings.append(model.__duration__)
        per_loop_token_latency_ms.append(list(getattr(model, "_last_token_latency_ms", [])))
        timer.stop(sync_func=get_accelerator().synchronize)
    costs = timers("generate-forward").costs
    
    resident_kv_post_generate = None
    if resident_kv:
        resident_kv_post_generate = verify_resident_kv_after_generate(model)

    cpu_q_post_generate = None
    cpu_q_active_param_check = None
    if cpu_q:
        if cpu_q_mode == "decode":
            cpu_q_post_generate = verify_decode_only_cpu_q_after_generate(model)
        else:
            cpu_q_post_generate = verify_cpu_q_after_generate(model)
            cpu_q_active_param_check = verify_no_active_q_proj_parameters(
                model, pattern=cpu_q_pattern
            )

    if not is_rank0:
        if runtime is not None and decode_trace_recorder is not None:
            runtime.clear_decode_observer()
        return

    def remove_model_hooks(module):
        if hasattr(module, "__start_time_hook_handle__"):
            module.__start_time_hook_handle__.remove()
            del module.__start_time_hook_handle__
        if hasattr(module, "__end_time_hook_handle__"):
            module.__end_time_hook_handle__.remove()
            del module.__end_time_hook_handle__
        if hasattr(module, "stage"):
            del module.stage
        if hasattr(module, "__duration__"):
            del module.__duration__

    # Log output
    print(f"Summary:")
    print(f"costs = {costs}, prefill_timings = {prefill_timings}")
    total_latency = costs[-1]
    prefill_latency = prefill_timings[-1]
    remove_model_hooks(model)
    token_latency_ms = per_loop_token_latency_ms[-1] if per_loop_token_latency_ms else []
    ttft_ms = maybe_float(token_latency_ms[0]) if token_latency_ms else None
    tpot_ms = mean_or_none(token_latency_ms[1:]) if len(token_latency_ms) > 1 else None

    actual_generated_len = max(int(output_ids.shape[1]) - padded_prompt_len, 0)
    prefill_throughput = batch_size * padded_prompt_len / prefill_latency
    decode_latency = total_latency - prefill_latency
    decode_generated_tokens = max(actual_generated_len - 1, 0)
    decode_throughput = batch_size * decode_generated_tokens / max(decode_latency, 1e-10)
    num_generated_tokens = batch_size * actual_generated_len
    total_throughput = num_generated_tokens / total_latency
    gpu_peak_mem = get_accelerator().max_memory_allocated(torch.device("cuda"))
    out_str = ""
    effective_prompt_lens_list = [int(x) for x in effective_prompt_lens.detach().cpu().tolist()]
    prompt_token_ids = input_tokens.input_ids.detach().cpu().tolist()
    sequence_token_ids = output_ids.detach().cpu().tolist()
    generated_token_ids = output_ids[:, padded_prompt_len:].detach().cpu().tolist()
    full_texts = tokenizer.batch_decode(output_ids, skip_special_tokens=True)
    generated_texts = tokenizer.batch_decode(output_ids[:, padded_prompt_len:], skip_special_tokens=True)

    if verbose >= 2:
        show_str = "Outputs:\n" + 70 * "-" + "\n"
        for i in [0, (len(full_texts) - 1) // 2, len(full_texts) - 1]:
            show_str += f"{i}: {full_texts[i]}\n"
            show_str += 70 * "-" + "\n"
        print(show_str)

        # Check lengths
        input_lens = [len(x) for x in input_tokens.input_ids]
        output_lens = [len(x) for x in output_ids]
        assert all(x == padded_prompt_len for x in input_lens)
        assert all(padded_prompt_len <= x <= padded_prompt_len + gen_len for x in output_lens)

    if output_file == "auto":
        filename = (
            get_filename(
                model_name,
                batch_size,
                padded_prompt_len,
                actual_generated_len,
                cpu_offload,
                disk_offload,
                num_nodes,
                num_gpus_per_node,
                kv_offload,
                quant_bits != 16,
            )
            + ".log"
        )
    else:
        filename = output_file

    if hs_offload:
        cache_size = 0
        hidden_size = 0
        staging = ds_engine.hs_runtime.staging
        # Record allocated hidden state memory usage in GPU
        if hasattr(staging, 'slots'):
            for slot in staging.slots:
                hidden_size += slot.buffer.numel() * slot.buffer.element_size()

    else:
        cache_size = cache_bytes(config, batch_size, padded_prompt_len + actual_generated_len)
        hidden_size = hidden_bytes(config, batch_size, padded_prompt_len + actual_generated_len)
    log_str = write_benchmark_log(
        filename,
        model_bytes(config),
        cache_size,
        hidden_size,
        gpu_peak_mem,
        prefill_latency,
        prefill_throughput,
        decode_latency,
        decode_throughput,
        total_latency,
        total_throughput,
    )
    if verbose >= 1:
        print(log_str)

    if hs_offload and hasattr(ds_engine, "hs_runtime") and ds_engine.hs_runtime is not None:
        cpu_encoded_bytes = 0
        gpu_active_bytes = 0

        cpu_store = ds_engine.hs_runtime.store
        staging = ds_engine.hs_runtime.staging
        num_layers = config.num_hidden_layers
        
        # Calculate encoded block memory usage
        for layer_idx, chunks in cpu_store.store.items():
            for chunk in chunks:
                cpu_encoded_bytes += chunk.actual_bytes
                    
        # Calculate uncompressed active block memory usage 
        for layer_idx, active_block_gpu in cpu_store.active_blocks_gpu.items():
            if active_block_gpu is not None:
                gpu_active_bytes += active_block_gpu.numel() * active_block_gpu.element_size()

        theoretical_hidden_bytes = hidden_bytes(
            config, batch_size, padded_prompt_len + actual_generated_len
        ) * config.num_hidden_layers
        actual_total_bytes = cpu_encoded_bytes + gpu_active_bytes
        compression_ratio = theoretical_hidden_bytes / max(actual_total_bytes, 1)

        cpu_mb = cpu_encoded_bytes / (1024 * 1024)
        gpu_mb = gpu_active_bytes / (1024 * 1024)
        total_mb = actual_total_bytes / (1024 * 1024)
        theoretical_mb = theoretical_hidden_bytes / (1024 * 1024)
        print("----------------------------------------------------------------------")
        print(f"[HSOffload Profiler]")
        print(f"Theoretical FP16 hidden : {theoretical_mb:.2f} MB")
        print(f"CPU Encoded Blocks Size : {cpu_mb:.2f} MB")
        print(f"GPU Active Blocks Size  : {gpu_mb:.2f} MB")
        print(f"Total Hidden Store Size : {total_mb:.2f} MB")
        print(f"Compression Ratio: {compression_ratio:.2f}x")
        print("----------------------------------------------------------------------")

    profile_values = base_profile_payload()
    profile_runtime_summary = get_runtime_profile_summary(runtime)
    profile_backend_policy = get_runtime_backend_policy(runtime)
    profile_payload = profile_values
    profile_payload["values"].update(
        {
            "adapter.pretrained": model_name,
            "adapter.hs_codec_name": hs_codec_name,
            "adapter.hs_outlier_k": hs_outlier_k,
            "adapter.quant_bits": int(quant_bits),
            "adapter.quant_group_size": int(quant_group_size),
            "adapter.kv_offload": bool(kv_offload),
            "adapter.pin_kv_cache": bool(pin_kv_cache),
            "adapter.async_kv_offload": bool(async_kv_offload),
            "resident_kv": resident_kv_info,
            "cpu_q": cpu_q_info,
            "run_model": {
                "task": task_name,
                "method": method_name or ("hs" if hs_offload else "kv"),
                "model": model_name,
                "codec": codec_name or (hs_codec_name if hs_offload else "none"),
                "git_commit": git_commit,
                "case_key": case_key,
                "prompt_mode": prompt_mode,
                "batch_size": int(batch_size),
                "prompt_len": int(prompt_len),
                "ctx_len": int(prompt_len),
                "padded_prompt_len": int(padded_prompt_len),
                "effective_prompt_lens": effective_prompt_lens_list,
                "gen_len": int(gen_len),
                "actual_generated_len": int(actual_generated_len),
                "generated_tokens": int(num_generated_tokens),
                "success": True,
                "cpu_offload": bool(cpu_offload),
                "disk_offload": bool(disk_offload),
                "offload_dir": offload_dir,
                "loops": int(loops),
                "profile_last_decode_steps": int(profile_last_decode_steps),
                "resident_kv": bool(resident_kv),
                "cpu_q": bool(cpu_q),
                "cpu_q_mode": cpu_q_mode,
            },
        }
    )
    if hs_offload:
        profile_payload["values"]["hs_config"] = {
            "enabled": True,
            "max_gen_len": int(effective_hs_max_gen_len),
            "device": "cpu",
            "codec_name": hs_codec_name,
            "outlier_k": hs_outlier_k,
            "cpu_q_kernel": cpu_q_kernel,
            "cpu_q_strict_int4": bool(cpu_q_strict_int4),
        }
    if profile_runtime_summary is not None:
        profile_payload["values"]["hs_runtime"] = profile_runtime_summary
    if profile_backend_policy is not None:
        profile_payload["values"]["hs_runtime.decode_backend_policy"] = profile_backend_policy

    metrics_payload = {
        "success": True,
        "task": task_name,
        "method": method_name or ("hs" if hs_offload else "kv"),
        "model": model_name,
        "codec": codec_name or (hs_codec_name if hs_offload else "none"),
        "git_commit": git_commit,
        "case_key": case_key,
        "prompt_mode": prompt_mode,
        "batch_size": int(batch_size),
        "ctx_len": int(prompt_len),
        "prompt_len": int(prompt_len),
        "padded_prompt_len": int(padded_prompt_len),
        "effective_prompt_lens": effective_prompt_lens_list,
        "gen_len": int(gen_len),
        "actual_generated_len": int(actual_generated_len),
        "generated_tokens": int(num_generated_tokens),
        "loops": int(loops),
        "profile_last_decode_steps": int(profile_last_decode_steps),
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
        "cpu_offload": bool(cpu_offload),
        "disk_offload": bool(disk_offload),
        "kv_offload": bool(kv_offload),
        "hs_offload": bool(hs_offload),
        "pin_kv_cache": bool(pin_kv_cache),
        "async_kv_offload": bool(async_kv_offload),
        "quant_bits": int(quant_bits),
        "quant_group_size": int(quant_group_size),
        "resident_kv": bool(resident_kv),
        "resident_kv_info": resident_kv_info,
        "resident_kv_post_generate": resident_kv_post_generate,
        "cpu_q": bool(cpu_q),
        "cpu_q_mode": cpu_q_mode,
        "cpu_q_info": cpu_q_info,
        "cpu_q_post_generate": cpu_q_post_generate,
        "cpu_q_active_param_check": cpu_q_active_param_check,
    }
    if profile_runtime_summary is not None:
        metrics_payload["hs_runtime"] = profile_runtime_summary
    if profile_backend_policy is not None:
        metrics_payload["hs_decode_backend_policy"] = profile_backend_policy
    if nvme_swapper is not None:
        metrics_payload["nvme_read_bytes"] = float(getattr(nvme_swapper, "nvme_read_bytes", 0.0))
        metrics_payload["nvme_read_aligned_bytes"] = float(getattr(nvme_swapper, "nvme_read_aligned_bytes", 0.0))
    profile_payload["values"]["run_model_metrics"] = metrics_payload
    if nvme_swapper is not None:
        profile_payload["values"]["zero_weight_offload"] = {
            "nvme_read_bytes": float(getattr(nvme_swapper, "nvme_read_bytes", 0.0)),
            "nvme_read_aligned_bytes": float(getattr(nvme_swapper, "nvme_read_aligned_bytes", 0.0)),
        }

    if artifact_root is not None:
        generated_text_path = artifact_root / "generated_text.txt"
        generated_token_ids_path = artifact_root / "generated_token_ids.json"
        metrics_path = artifact_root / "metrics.json"
        profile_filename = "hs_profile.json" if hs_offload else "profile.json"
        profile_path = artifact_root / profile_filename

        write_text(
            generated_text_path,
            build_generated_text_report(full_texts, generated_texts, effective_prompt_lens_list),
        )
        write_json(
            generated_token_ids_path,
            {
                "task": task_name,
                "method": method_name or ("hs" if hs_offload else "kv"),
                "model": model_name,
                "codec": codec_name or (hs_codec_name if hs_offload else "none"),
                "prompt_mode": prompt_mode,
                "padded_prompt_len": int(padded_prompt_len),
                "effective_prompt_lens": effective_prompt_lens_list,
                "prompt_token_ids": prompt_token_ids,
                "sequence_token_ids": sequence_token_ids,
                "generated_token_ids": generated_token_ids,
            },
        )
        write_json(metrics_path, metrics_payload)
        write_json(profile_path, profile_payload)

        if decode_trace_recorder is not None:
            trace_root = decode_trace_root or (artifact_root / "decode_trace")
            maybe_mkdir(trace_root)
            trace_path = Path(trace_root) / "decode_trace.pt"
            backend_stats_path = Path(trace_root) / "backend_stats.json"
            trace_metadata_path = Path(trace_root) / "metadata.json"
            trace_snapshot = decode_trace_recorder.snapshot()
            torch.save(trace_snapshot, trace_path)
            write_json(
                backend_stats_path,
                {
                    "decode_backend_policy": profile_backend_policy,
                    "decode_backend_stats": runtime.decode_backend_stats() if runtime is not None else {},
                },
            )
            write_json(
                trace_metadata_path,
                {
                    "max_decode_steps": int(decode_trace_steps),
                    "captured_entries": len(trace_snapshot),
                    "keys": [f"past{key[0]}_layer{key[1]}" for key in sorted(trace_snapshot.keys())],
                },
            )
            metrics_payload["decode_trace_dir"] = str(trace_root)
            write_json(metrics_path, metrics_payload)

    if runtime is not None and decode_trace_recorder is not None:
        runtime.clear_decode_observer()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="facebook/opt-1.3b", help="model name or path; currently only supports OPT and BLOOM models")
    parser.add_argument("--dummy", action="store_true", help="Use dummy weights for benchmark purposes.")
    parser.add_argument("--loops", type=int, default=3,  help="Number of token generation iterations")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--prompt-len", type=int, default=512,  help="prompt length")
    parser.add_argument("--gen-len", type=int, default=32,  help="number of tokens to generate")
    parser.add_argument("--local_rank", type=int, help="local rank for distributed inference")
    parser.add_argument("--pin-memory", type=int, default=0, help="whether to pinned CPU memory for ZeRO offloading")
    parser.add_argument("--cpu-offload", action="store_true", help="Use cpu offload.")
    parser.add_argument("--disk-offload", action="store_true", help="Use disk offload.")
    parser.add_argument("--offload-dir", type=str, default="~/offload_dir", help="Directory to store offloaded cache.")
    parser.add_argument("--kv-offload", action="store_true", help="Use kv cache cpu offloading.")
    parser.add_argument("--log-file", type=str, default="auto", help="log file name")
    parser.add_argument("--verbose", type=int, default=2, help="verbose level")
    parser.add_argument("--quant_bits", type=int, default=16, help="model weight quantization bits; one of 4, 8, or 16")
    parser.add_argument("--quant_group_size", type=int, default=64, help="model weight quantization group size")
    parser.add_argument("--pin_kv_cache", action="store_true", help="Allocate kv cache in pinned memory for offloading.")
    parser.add_argument("--async_kv_offload", action="store_true", help="Using non_blocking copy for kv cache offloading.")
    parser.add_argument("--use_gds", action="store_true", help="Use NVIDIA GPU DirectStorage to transfer between NVMe and GPU.")
    parser.add_argument("--hs-offload", action="store_true", help="Enable hidden-state offload prototype.")
    parser.add_argument(
        "--hs-max-gen-len",
        type=int,
        default=None,
        help="Max staged past-hidden sequence length for HS offload. "
             "Default = prompt_len + gen_len."
    )
    parser.add_argument(
        "--hs-outlier-k",
        type=int,
        default=None,
        help="Override HS offload codec outlier_k when the selected codec supports outliers.",
    )
    parser.add_argument(
        "--hs-codec-name",
        type=str,
        default="fp16",
        help="Hidden-state codec name for HS offload. Default keeps the stable correctness path.",
    )
    parser.add_argument(
        "--prompt-mode",
        type=str,
        default="default",
        choices=["default", "mixed_length", "early_eos"],
        help="Prompt harness mode. Use mixed_length / early_eos to exercise left-padded batch behavior.",
    )
    parser.add_argument("--artifacts-dir", type=str, default=None, help="Directory for structured output artifacts.")
    parser.add_argument("--task-name", type=str, default="run_model", help="Logical task label for metrics/profile output.")
    parser.add_argument("--method-name", type=str, default=None, help="Method label such as kv or hs.")
    parser.add_argument("--codec-name", type=str, default=None, help="Codec label written to structured output.")
    parser.add_argument("--git-commit", type=str, default=None, help="Composite git commit string captured by the wrapper.")
    parser.add_argument("--case-key", type=str, default=None, help="Compact case identifier written to structured output.")
    parser.add_argument("--decode-trace-steps", type=int, default=0, help="Capture this many HS decode steps into a structured trace bundle.")
    parser.add_argument("--decode-trace-dir", type=str, default=None, help="Directory for decode trace artifacts.")
    parser.add_argument("--profile-last-decode-steps", type=int, default=0, help="If > 0, enable cudaProfilerApi capture only for the last N decode steps.")
    parser.add_argument(
        "--resident-kv",
        action="store_true",
        help="Keep Llama-family self_attn.k_proj/v_proj weights resident on GPU under ZeRO-3.",
    )
    parser.add_argument(
        "--resident-kv-pattern",
        type=str,
        default=r"\.self_attn\.(k_proj|v_proj)\.weight$",
        help="Regex for parameters to keep resident. Default matches Llama k_proj/v_proj weights.",
    )
    parser.add_argument(
        "--resident-kv-debug",
        action="store_true",
        help="Print every matched resident K/V parameter and ZeRO status.",
    )
    parser.add_argument(
        "--cpu-q",
        action="store_true",
        help="Keep Llama-family self_attn.q_proj weight on CPU and run Q projection on CPU.",
    )
    parser.add_argument(
        "--cpu-q-mode",
        type=str,
        default="all",
        choices=["all", "decode"],
        help="all: replace q_proj for prefill+decode; decode: keep original q_proj for prefill and use CPU q_proj only during decode.",
    )
    parser.add_argument(
        "--cpu-q-pattern",
        type=str,
        default=r"\.self_attn\.q_proj\.weight$",
        help="Regex for q_proj weights to replace with CPU projection.",
    )
    parser.add_argument(
        "--cpu-q-debug",
        action="store_true",
        help="Print every replaced CPU Q parameter/module.",
    )
    parser.add_argument(
        "--cpu-q-compute-dtype",
        type=str,
        default="fp32",
        choices=["fp32", "fp16", "bf16"],
        help="CPU dtype used by CPU Q projection. fp32 is safest; fp16/bf16 may be faster if supported.",
    )
    parser.add_argument(
        "--cpu-q-kernel",
        type=str,
        default="fp32",
        choices=["fp32", "q4_0", "ggml_q4_0"],
        help="CPU Q projection kernel: fp32 reference or q4_0 packed GEMV.",
    )
    parser.add_argument(
        "--cpu-q-strict-int4",
        action="store_true",
        help="For q4_0/ggml_q4_0 CPU Q projection, do not keep fp32 fallback weight and raise if fallback path is hit.",
    )
    args = parser.parse_args()

    if args.hs_offload and args.kv_offload:
        raise ValueError("--hs-offload and standard --kv-offload cannot be enabled at the same time.")
    if args.prompt_mode != "default" and args.batch_size < 2:
        raise ValueError(f"--prompt-mode {args.prompt_mode} requires --batch-size >= 2.")
    
    deepspeed.init_distributed()    
    num_gpus_per_node = get_accelerator().device_count()
    num_nodes = dist.get_world_size() // num_gpus_per_node
    
    run_generation(
        args.model,
        args.batch_size,
        args.prompt_len,
        args.gen_len,
        args.cpu_offload,
        args.disk_offload,
        os.path.abspath(os.path.expanduser(args.offload_dir)),
        num_nodes,
        num_gpus_per_node,
        args.dummy,
        args.log_file,
        args.verbose,
        args.kv_offload,
        args.quant_bits,
        args.quant_group_size,
        args.pin_kv_cache,
        args.async_kv_offload,
        args.pin_memory,
        args.use_gds,
        args.loops,
        args.hs_offload,
        args.hs_max_gen_len,
        args.hs_outlier_k,
        args.hs_codec_name,
        args.prompt_mode,
        args.local_rank,
        args.artifacts_dir,
        args.task_name,
        args.method_name,
        args.codec_name,
        args.git_commit,
        args.case_key,
        args.decode_trace_steps,
        args.decode_trace_dir,
        args.profile_last_decode_steps,
        args.resident_kv,
        args.resident_kv_pattern,
        args.resident_kv_debug,
        args.cpu_q,
        args.cpu_q_pattern,
        args.cpu_q_debug,
        args.cpu_q_compute_dtype,
        args.cpu_q_mode,
        args.cpu_q_kernel,
        args.cpu_q_strict_int4,
    )
