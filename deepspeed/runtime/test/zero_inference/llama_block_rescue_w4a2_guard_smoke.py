import os
import sys
from pathlib import Path
from types import SimpleNamespace

import torch


REPO_ROOT = Path(__file__).resolve().parents[6]
DEEPSPEED_ROOT = REPO_ROOT / "third-party" / "DeepSpeed"
TRANSFORMERS_ROOT = REPO_ROOT / "third-party" / "transformers" / "src"
for root in (DEEPSPEED_ROOT, TRANSFORMERS_ROOT):
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

from deepspeed.runtime.hs_offload.block_rescue_w4a2 import BLOCK_RESCUE_W4A2_CODEC_NAME  # noqa: E402
from deepspeed.runtime.hs_offload.config import HSOffloadConfig  # noqa: E402
from deepspeed.runtime.hs_offload.runtime import HSOffloadRuntime  # noqa: E402
from transformers import LlamaConfig, LlamaForCausalLM  # noqa: E402


def main() -> None:
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for llama_block_rescue_w4a2_guard_smoke.py")

    model = LlamaForCausalLM(
        LlamaConfig(
            vocab_size=128,
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=4,
        )
    ).to("cuda").eval()

    cfg = HSOffloadConfig(
        enabled=True,
        max_gen_len=16,
        hidden_dim=int(model.config.hidden_size),
        num_layers=int(model.config.num_hidden_layers),
        num_attention_heads=int(model.config.num_attention_heads),
        num_key_value_heads=int(model.config.num_key_value_heads),
        codec_name=BLOCK_RESCUE_W4A2_CODEC_NAME,
        outlier_k=1,
    )
    runtime = HSOffloadRuntime(cfg)
    attn_module = model.model.layers[0].self_attn
    query_states = torch.zeros(
        1,
        int(attn_module.num_heads),
        1,
        int(attn_module.head_dim),
        device="cuda",
        dtype=torch.float16,
    )
    key_states = torch.zeros(
        1,
        int(attn_module.num_key_value_heads),
        1,
        int(attn_module.head_dim),
        device="cuda",
        dtype=torch.float16,
    )
    value_states = torch.zeros_like(key_states)
    compressed_past = SimpleNamespace(codec_name=BLOCK_RESCUE_W4A2_CODEC_NAME)

    os.environ["HS_BLOCK_RESCUE_W4A2_FUSED_ATTN"] = "1"
    os.environ["HS_BLOCK_RESCUE_W4A2_COMPARE"] = "0"
    os.environ["HS_BLOCK_RESCUE_W4A2_STRICT"] = "0"
    os.environ["HS_BLOCK_RESCUE_W4A2_VERBOSE"] = "0"
    os.environ["HS_BLOCK_RESCUE_W4A2_MAX_LAYER"] = "0"
    os.environ["HS_M3C_NO_FALLBACK"] = "0"

    result = runtime._maybe_prepare_decode_attention_block_rescue_w4a2(
        attn_module=attn_module,
        compressed_past=compressed_past,
        query_states=query_states,
        key_states=key_states,
        value_states=value_states,
        h_gpu_past=None,
        attention_mask=None,
        kv_seq_len=1,
        past_len=0,
        positional_policy="rope",
        project_past_kv_fn=None,
        compute_dtype=torch.float16,
        output_attentions=False,
    )
    if result is not None:
        raise AssertionError("Expected Llama rope path to fall back for block_rescue_w4a2, but got a fused result")

    os.environ["HS_M3C_NO_FALLBACK"] = "1"
    try:
        runtime._maybe_prepare_decode_attention_block_rescue_w4a2(
            attn_module=attn_module,
            compressed_past=compressed_past,
            query_states=query_states,
            key_states=key_states,
            value_states=value_states,
            h_gpu_past=None,
            attention_mask=None,
            kv_seq_len=1,
            past_len=0,
            positional_policy="rope",
            project_past_kv_fn=None,
            compute_dtype=torch.float16,
            output_attentions=False,
        )
    except NotImplementedError as exc:
        message = str(exc)
        print(message)
        if "OPT/no-RoPE only" not in message:
            raise AssertionError(f"Unexpected NotImplementedError message: {message}") from exc
    else:
        raise AssertionError("Expected NotImplementedError when no-fallback is enabled for Llama rope path")

    print("llama block_rescue_w4a2 guard smoke: PASS")


if __name__ == "__main__":
    main()
