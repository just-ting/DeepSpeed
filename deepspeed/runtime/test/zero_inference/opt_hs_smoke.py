"""
Smoke checks for OPT hidden-state offload decode rebuild.

Covers:
- baseline vs HS logits (prefill + 2 decode steps)
- HS cache sentinel shape
- q_proj_cpu hook usage in decode
- decoder stack resolver for OPT + LLaMA layouts
"""

import argparse
import os
from dataclasses import dataclass

import torch

from deepspeed.runtime.hs_offload.block_rescue_w4a2 import BLOCK_RESCUE_W4A2_CODEC_NAME
from deepspeed.runtime.hs_offload.config import HSOffloadConfig
from deepspeed.runtime.hs_offload.modeling_utils import get_decoder_stack, iter_decoder_layers
from deepspeed.runtime.hs_offload.runtime import HSOffloadRuntime
from transformers import AutoModelForCausalLM, AutoTokenizer, LlamaConfig, LlamaForCausalLM, OPTConfig, OPTForCausalLM


@dataclass
class StepLogits:
    prefill_last: torch.Tensor
    decode_1: torch.Tensor
    decode_2: torch.Tensor


class CountingCPUQ(torch.nn.Module):
    def __init__(self, q_proj: torch.nn.Module):
        super().__init__()
        self.q_proj = q_proj
        self.forward_calls = 0

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        self.forward_calls += 1
        return self.q_proj(hidden_states)


def _default_outlier_k(codec_name: str | None) -> int | None:
    if codec_name is None or codec_name == "fp16":
        return None
    if codec_name == BLOCK_RESCUE_W4A2_CODEC_NAME:
        return 1
    if codec_name == "grouped_asym_int2_outlier":
        return 64
    return 1


def _configure_hs_decode_path(
    path: str,
    max_layer: int,
    *,
    block_rescue_compare: bool = False,
    block_rescue_strict: bool = False,
) -> None:
    path = str(path)
    max_layer = str(int(max_layer))
    if path not in {"rebuild", "compressed-score", "int4-wk-score", "fused-kernel"}:
        raise ValueError(f"Unknown hs decode path: {path!r}")

    os.environ["HS_M3C_COMPRESSED_SCORE_V_REBUILD"] = "0"
    os.environ["HS_M3C_COMPRESSED_SCORE_V_REBUILD_MAX_LAYER"] = max_layer
    os.environ["HS_M3C_COMPRESSED_SCORE_V_REBUILD_COMPARE"] = "0"
    os.environ["HS_M3C_COMPRESSED_SCORE_V_REBUILD_STRICT"] = "0"
    os.environ["HS_M3C_COMPRESSED_SCORE_V_REBUILD_ATOL"] = "5e-2"

    os.environ["HS_M4_WK_DESCRIPTOR_SOURCE"] = "deepspeed"
    os.environ["HS_M4_INT4_WK_SCORE_ATTN"] = "0"
    os.environ["HS_M4_DS_DECONCAT_VALIDATE"] = "0"

    os.environ["HS_M5B_ENCODED_VALUE_ATTN"] = "0"
    os.environ["HS_M5B_ENCODED_VALUE_MAX_LAYER"] = max_layer
    os.environ["HS_M5B_ENCODED_VALUE_STRICT"] = "0"

    os.environ["HS_M5C_DS_INT4_WV_PROJ"] = "0"
    os.environ["HS_M5C_DS_V_DECONCAT_VALIDATE"] = "0"
    os.environ["HS_M3C_NO_FALLBACK"] = "0"
    os.environ["HS_DECODE_PATH_VERBOSE"] = "0"
    os.environ["HS_BLOCK_RESCUE_W4A2_FUSED_ATTN"] = "0"
    os.environ.setdefault("HS_BLOCK_RESCUE_W4A2_COMPARE", "1" if block_rescue_compare else "0")
    os.environ.setdefault("HS_BLOCK_RESCUE_W4A2_STRICT", "1" if block_rescue_strict else "0")
    os.environ.setdefault("HS_BLOCK_RESCUE_W4A2_VERBOSE", "0")
    os.environ.setdefault("HS_BLOCK_RESCUE_W4A2_MAX_LAYER", max_layer)

    if path == "compressed-score":
        os.environ["HS_M3C_COMPRESSED_SCORE_V_REBUILD"] = "1"
        os.environ["HS_M3C_NO_FALLBACK"] = "1"
    elif path == "int4-wk-score":
        os.environ["HS_M3C_COMPRESSED_SCORE_V_REBUILD"] = "1"
        os.environ["HS_M4_INT4_WK_SCORE_ATTN"] = "1"
        os.environ["HS_M3C_NO_FALLBACK"] = "1"
    elif path == "fused-kernel":
        os.environ["HS_M3C_COMPRESSED_SCORE_V_REBUILD"] = "1"
        os.environ["HS_M4_INT4_WK_SCORE_ATTN"] = "1"
        os.environ["HS_M5B_ENCODED_VALUE_ATTN"] = "1"
        os.environ["HS_M5C_DS_INT4_WV_PROJ"] = "1"
        os.environ["HS_M3C_NO_FALLBACK"] = "1"
        os.environ["HS_BLOCK_RESCUE_W4A2_FUSED_ATTN"] = "1"


def _run_prefill_decode_2(model, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> tuple[StepLogits, object]:
    with torch.no_grad():
        out0 = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=True,
            return_dict=True,
        )
        logits0 = out0.logits[:, -1, :].detach().float().cpu()
        next_token_1 = torch.argmax(logits0, dim=-1, keepdim=True).to(input_ids.device)

        attn1 = torch.cat([attention_mask, torch.ones_like(next_token_1, device=attention_mask.device)], dim=1)
        out1 = model(
            input_ids=next_token_1,
            attention_mask=attn1,
            past_key_values=out0.past_key_values,
            use_cache=True,
            return_dict=True,
        )
        logits1 = out1.logits[:, -1, :].detach().float().cpu()
        next_token_2 = torch.argmax(logits1, dim=-1, keepdim=True).to(input_ids.device)

        attn2 = torch.cat([attn1, torch.ones_like(next_token_2, device=attn1.device)], dim=1)
        out2 = model(
            input_ids=next_token_2,
            attention_mask=attn2,
            past_key_values=out1.past_key_values,
            use_cache=True,
            return_dict=True,
        )
        logits2 = out2.logits[:, -1, :].detach().float().cpu()

    return StepLogits(prefill_last=logits0, decode_1=logits1, decode_2=logits2), out2.past_key_values


def _max_abs(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a - b).abs().max().item())


def _assert_decoder_resolver_supports_opt_and_llama() -> None:
    opt = OPTForCausalLM(OPTConfig(vocab_size=128, hidden_size=32, num_hidden_layers=2, num_attention_heads=4, ffn_dim=64))
    llama = LlamaForCausalLM(
        LlamaConfig(
            vocab_size=128,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=4,
        )
    )

    opt_layers = get_decoder_stack(opt)
    llama_layers = get_decoder_stack(llama)
    assert len(opt_layers) == 2
    assert len(llama_layers) == 2
    assert len(list(iter_decoder_layers(opt))) == 2
    assert len(list(iter_decoder_layers(llama))) == 2


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="/home/share/models/opt-6.7b")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--prompt", type=str, default="The quick brown fox")
    parser.add_argument("--prompt-repeat", type=int, default=1)
    parser.add_argument("--dtype", type=str, default="fp16", choices=["fp16", "bf16", "fp32"])
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--atol", type=float, default=1e-2)
    parser.add_argument("--stagec-atol", type=float, default=8e-2)
    parser.add_argument("--hs-decode-path-max-layer", type=int, default=None)
    parser.add_argument("--hs-codec-name", type=str, default=None)
    parser.add_argument("--hs-outlier-k", type=int, default=None)
    parser.add_argument("--block-rescue-compare", action="store_true")
    parser.add_argument("--block-rescue-strict", action="store_true")
    parser.add_argument(
        "--hs-decode-path",
        type=str,
        default="rebuild",
        choices=["rebuild", "compressed-score", "int4-wk-score", "fused-kernel"],
    )
    args = parser.parse_args()

    _assert_decoder_resolver_supports_opt_and_llama()

    dtype_map = {
        "fp16": torch.float16,
        "bf16": torch.bfloat16,
        "fp32": torch.float32,
    }
    dtype = dtype_map[args.dtype]

    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype).to(args.device).eval()
    if getattr(model.config, "model_type", None) != "opt":
        raise ValueError(f"Expected model_type='opt', got {getattr(model.config, 'model_type', None)!r}")

    prompt_text = " ".join([args.prompt] * max(1, int(args.prompt_repeat)))
    inputs = tokenizer(prompt_text, return_tensors="pt")
    input_ids = inputs["input_ids"].to(args.device)
    attention_mask = inputs["attention_mask"].to(args.device)
    if int(args.batch_size) > 1:
        # Repeat the same prompt across batch to stress batched Stage-C logic.
        input_ids = input_ids.repeat(int(args.batch_size), 1)
        attention_mask = attention_mask.repeat(int(args.batch_size), 1)

    # Baseline.
    model.set_hidden_state_offload(False, runtime=None)
    baseline_logits, _ = _run_prefill_decode_2(model, input_ids, attention_mask)

    # HS offload path.
    codec_name = args.hs_codec_name
    if codec_name is None:
        codec_name = "grouped_asym_int2_outlier" if args.hs_decode_path != "rebuild" else "fp16"
    outlier_k = args.hs_outlier_k
    if outlier_k is None:
        outlier_k = _default_outlier_k(codec_name)

    hs_cfg = HSOffloadConfig(
        enabled=True,
        max_gen_len=max(int(input_ids.shape[1]) + 8, 32),
        hidden_dim=int(model.config.hidden_size),
        num_layers=int(model.config.num_hidden_layers),
        num_attention_heads=int(model.config.num_attention_heads),
        num_key_value_heads=int(getattr(model.config, "num_attention_heads", 0)),
        codec_name=codec_name,
        outlier_k=outlier_k,
    )
    max_layer = int(model.config.num_hidden_layers) - 1
    if args.hs_decode_path_max_layer is not None:
        max_layer = min(max_layer, int(args.hs_decode_path_max_layer))
    hs_rebuild_ref_logits = None
    first_layer = get_decoder_stack(model)[0]

    # For Stage-C smoke we compare against HS rebuild with the same codec, so
    # algorithmic differences are isolated from compression loss.
    if args.hs_decode_path != "rebuild":
        hs_runtime_ref = HSOffloadRuntime(hs_cfg)
        _configure_hs_decode_path("rebuild", max_layer=max_layer)
        model.set_hidden_state_offload(True, runtime=hs_runtime_ref)
        first_layer.self_attn.q_proj_cpu = None
        first_layer.self_attn._hs_cpu_q_projection = False
        hs_rebuild_ref_logits, _ = _run_prefill_decode_2(model, input_ids, attention_mask)

    hs_runtime = HSOffloadRuntime(hs_cfg)
    _configure_hs_decode_path(
        args.hs_decode_path,
        max_layer=max_layer,
        block_rescue_compare=bool(args.block_rescue_compare),
        block_rescue_strict=bool(args.block_rescue_strict),
    )
    model.set_hidden_state_offload(True, runtime=hs_runtime)

    # CPU-Q usage check: attach to first decoder layer only.
    cpu_q_counter = CountingCPUQ(first_layer.self_attn.q_proj)
    first_layer.self_attn.q_proj_cpu = cpu_q_counter
    first_layer.self_attn._hs_cpu_q_projection = True

    hs_logits, hs_past = _run_prefill_decode_2(model, input_ids, attention_mask)

    # Sentinel checks: no persistent KV cache tensors.
    sentinel = hs_past[0][0]
    assert sentinel.dim() == 4 and sentinel.shape[-1] == 0, f"Unexpected HS sentinel shape: {tuple(sentinel.shape)}"

    # Decoder logits checks.
    d0 = _max_abs(baseline_logits.prefill_last, hs_logits.prefill_last)
    d1 = _max_abs(baseline_logits.decode_1, hs_logits.decode_1)
    d2 = _max_abs(baseline_logits.decode_2, hs_logits.decode_2)

    print(f"max_abs_diff prefill={d0:.6e} decode1={d1:.6e} decode2={d2:.6e}")
    ref_d0 = ref_d1 = ref_d2 = None
    if hs_rebuild_ref_logits is not None:
        ref_d0 = _max_abs(hs_rebuild_ref_logits.prefill_last, hs_logits.prefill_last)
        ref_d1 = _max_abs(hs_rebuild_ref_logits.decode_1, hs_logits.decode_1)
        ref_d2 = _max_abs(hs_rebuild_ref_logits.decode_2, hs_logits.decode_2)
        print(
            "max_abs_diff_vs_hs_rebuild "
            f"prefill={ref_d0:.6e} decode1={ref_d1:.6e} decode2={ref_d2:.6e}"
        )
    print(f"q_proj_cpu_forward_calls={cpu_q_counter.forward_calls}")
    print(f"decode_backend_stats={hs_runtime.decode_backend_stats()}")

    if cpu_q_counter.forward_calls <= 0:
        raise AssertionError("Expected q_proj_cpu to be used in HS decode path, but forward_calls == 0")

    if args.hs_decode_path != "rebuild":
        stats = hs_runtime.decode_backend_stats()
        stage_c_hits = int(stats.get("m3c_compressed_score_v_rebuild_calls", 0)) + int(
            stats.get("m3c_compressed_score_v_rebuild_no_rope_calls", 0)
        ) + int(stats.get("block_rescue_w4a2_calls", 0))
        if stage_c_hits <= 0:
            raise AssertionError(
                f"Expected Stage-C compressed score path to run for hs_decode_path={args.hs_decode_path!r}, "
                f"but decode stats show no hits: {stats}"
            )

    if ref_d0 is not None:
        max_diff = max(ref_d0, ref_d1, ref_d2)
    else:
        max_diff = max(d0, d1, d2)
    atol = float(args.stagec_atol if args.hs_decode_path != "rebuild" else args.atol)
    if max_diff > atol:
        raise AssertionError(f"Logit mismatch exceeds atol={atol}: max_diff={max_diff}")

    # Backward-compat: disable HS and ensure model still runs standard path.
    model.set_hidden_state_offload(False, runtime=None)
    _run_prefill_decode_2(model, input_ids, attention_mask)

    print("OPT HS smoke: PASS")


if __name__ == "__main__":
    main()
