"""Run a small HS decode backend crossover microbenchmark.

Usage:
    Launch this script when you want to compare the short route and Triton
    route under the shared-control-plane HS decode pipeline without polluting
    `run_model.py`.

Example:
    PYTHONPATH=third-party/DeepSpeed:third-party/transformers/src \
    deepspeed --num_gpus 1 \
      third-party/DeepSpeed/deepspeed/runtime/test/zero_inference/benchmarks/run_hs_backend_crossover.py \
      --model /home/share/models/Llama-2-7b-hf/ \
      --batch-size 2 \
      --prompt-lens 8,16,32,64,128 \
      --gen-len 4
"""

import argparse
import gc
import os
import time

import deepspeed
import deepspeed.comm as dist
import torch
from deepspeed.accelerator import get_accelerator
from accelerate import init_empty_weights
from transformers import AutoModelForCausalLM, BloomForCausalLM, LlamaForCausalLM, OPTForCausalLM

from deepspeed.runtime.test.zero_inference.run_model import get_ds_model, get_model_config, get_tokenizer
from deepspeed.runtime.test.zero_inference.utils import add_model_hooks, meta_to_cpu


def build_crossover_prompts(batch_size: int):
    long_prompt = (
        "Paris is the capital city of France. "
        "It is known for art, food, architecture, and dense urban history. "
        "Explain the city in a factual, compact style. "
    ) * 256
    return [long_prompt] * batch_size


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


def set_model_stage(model, stage):
    model.stage = stage


def run_crossover(args):
    config = get_model_config(args.model)
    tokenizer = get_tokenizer(args.model, config)

    if args.dummy:
        filename = os.path.join(
            os.path.abspath(os.path.expanduser(args.offload_dir)),
            f"{args.model.replace('/', '-')}-hf-weights/",
        )
        if not os.path.exists(filename):
            with init_empty_weights():
                if config.model_type == "opt":
                    model = OPTForCausalLM(config)
                elif config.model_type in ["bloom", "bloom-7b1"]:
                    model = BloomForCausalLM(config)
                elif config.model_type == "llama":
                    model = LlamaForCausalLM(config)
                elif config.model_type == "mixtral":
                    model = AutoModelForCausalLM(config)
                else:
                    raise ValueError(f"Unexpected model type: {config.model_type}")
            model.save_pretrained(filename, state_dict=meta_to_cpu(model.state_dict(), torch.float16))
        dummy_weights = filename
    else:
        dummy_weights = None

    gc.collect()
    get_accelerator().empty_cache()

    with torch.no_grad():
        ds_engine, model = get_ds_model(
            args.model,
            args.cpu_offload,
            args.disk_offload,
            os.path.abspath(os.path.expanduser(args.offload_dir)),
            dummy_weights,
            args.quant_bits,
            args.quant_group_size,
            args.batch_size,
            bool(args.pin_memory),
            bool(args.use_gds),
        )

    from deepspeed.runtime.hs_offload.config import HSOffloadConfig

    hs_config = HSOffloadConfig(
        enabled=True,
        max_gen_len=args.hs_max_gen_len,
        device="cpu",
        codec_name=args.codec_name,
        hidden_dim=config.hidden_size,
    )
    ds_engine.set_hidden_state_offload(enabled=True, config=hs_config)
    runtime = ds_engine.hs_runtime

    local_batch_size = args.batch_size // dist.get_world_size()
    add_model_hooks(model)

    def _encode_crossover_inputs(target_prompt_len: int):
        prompts = build_crossover_prompts(local_batch_size)
        encoded = tokenizer.batch_encode_plus(
            prompts,
            return_tensors="pt",
            padding="max_length",
            max_length=target_prompt_len,
            truncation=True,
        )
        for key, value in encoded.items():
            if torch.is_tensor(value):
                encoded[key] = value.to(torch.cuda.current_device())
        effective_lens = encoded.attention_mask.sum(dim=-1).to(dtype=torch.long)
        if not torch.all(effective_lens == target_prompt_len):
            raise RuntimeError(
                "[run_hs_backend_crossover] crossover prompt builder did not saturate the requested prompt length: "
                f"target={target_prompt_len}, got={effective_lens.tolist()}."
            )
        return encoded

    prompt_lens = [int(item.strip()) for item in args.prompt_lens.split(",") if item.strip()]
    results = []
    original_policy = runtime.decode_backend_policy()
    original_triton_enabled = runtime.triton_decode_enabled
    original_allow_batched = runtime.allow_batched_triton_decode

    try:
        for target_prompt_len in prompt_lens:
            crossover_inputs = _encode_crossover_inputs(target_prompt_len)
            policy_inputs_len = int(crossover_inputs.input_ids.shape[1])
            for policy_mode in ("short_exact", "triton"):
                runtime.triton_decode_enabled = True
                runtime.allow_batched_triton_decode = bool(local_batch_size > 1 and policy_mode == "triton")
                runtime.set_decode_backend_policy(mode=policy_mode)

                total_latencies = []
                prefill_latencies = []
                decode_latencies = []
                decode_throughputs = []
                last_stats = None
                last_route = None

                for _ in range(args.repeats):
                    runtime.reset_decode_backend_stats()
                    set_model_stage(model, "prefill")
                    get_accelerator().synchronize()
                    start_time = time.perf_counter()
                    with torch.no_grad():
                        output_ids = model.generate(
                            **crossover_inputs,
                            max_new_tokens=args.gen_len,
                            do_sample=False,
                            num_beams=1,
                            use_cache=True,
                        )
                    get_accelerator().synchronize()
                    total_latency = time.perf_counter() - start_time
                    prefill_latency = float(model.__duration__)
                    decode_latency = max(total_latency - prefill_latency, 0.0)
                    actual_generated_len = max(int(output_ids.shape[1]) - policy_inputs_len, 0)
                    decode_generated_tokens = max(actual_generated_len - 1, 0)
                    decode_throughput = (
                        args.batch_size * decode_generated_tokens / max(decode_latency, 1e-10)
                        if decode_generated_tokens > 0 else 0.0
                    )

                    total_latencies.append(total_latency)
                    prefill_latencies.append(prefill_latency)
                    decode_latencies.append(decode_latency)
                    decode_throughputs.append(decode_throughput)
                    last_stats = runtime.decode_backend_stats()
                    if last_stats["short_exact_decode_calls"] > 0:
                        last_route = "short_exact"
                    elif last_stats["triton_kernel_decode_calls"] > 0:
                        last_route = "triton"
                    elif last_stats["rebuild_decode_calls"] > 0:
                        last_route = "rebuild"
                    else:
                        last_route = "unknown"

                results.append(
                    {
                        "prompt_len": target_prompt_len,
                        "policy_mode": policy_mode,
                        "observed_route": last_route,
                        "avg_prefill_latency_s": sum(prefill_latencies) / len(prefill_latencies),
                        "avg_decode_latency_s": sum(decode_latencies) / len(decode_latencies),
                        "avg_total_latency_s": sum(total_latencies) / len(total_latencies),
                        "avg_decode_throughput_toks": sum(decode_throughputs) / len(decode_throughputs),
                        "backend_stats": last_stats,
                    }
                )
    finally:
        runtime.triton_decode_enabled = original_triton_enabled
        runtime.allow_batched_triton_decode = original_allow_batched
        runtime.set_decode_backend_policy(
            mode=original_policy["mode"],
            short_context_exact_threshold=original_policy["short_context_exact_threshold"],
        )
        remove_model_hooks(model)

    if args.local_rank == 0:
        print("[run_hs_backend_crossover] HS backend crossover microbenchmark")
        for row in results:
            print(
                "[run_hs_backend_crossover] "
                f"prompt_len={row['prompt_len']}, policy={row['policy_mode']}, route={row['observed_route']}, "
                f"prefill_s={row['avg_prefill_latency_s']:.6f}, "
                f"decode_s={row['avg_decode_latency_s']:.6f}, "
                f"total_s={row['avg_total_latency_s']:.6f}, "
                f"decode_toks_per_s={row['avg_decode_throughput_toks']:.3f}, "
                f"backend_stats={row['backend_stats']}"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--local_rank", type=int, help="local rank for distributed inference")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--prompt-lens", type=str, default="8,16,32,64,128")
    parser.add_argument("--gen-len", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--dummy", action="store_true")
    parser.add_argument("--cpu-offload", action="store_true")
    parser.add_argument("--disk-offload", action="store_true")
    parser.add_argument("--offload-dir", type=str, default="~/offload_dir")
    parser.add_argument("--quant_bits", type=int, default=16)
    parser.add_argument("--quant_group_size", type=int, default=64)
    parser.add_argument("--pin-memory", type=int, default=0)
    parser.add_argument("--use_gds", action="store_true")
    parser.add_argument("--codec-name", type=str, default="fp16")
    parser.add_argument("--hs-max-gen-len", type=int, default=1024)
    args = parser.parse_args()

    deepspeed.init_distributed()
    run_crossover(args)
