"""
Run OPT with huggingface or deepspeed.

Reference:
https://github.com/FMInference/FlexGen/blob/main/benchmark/hf_ds/hf_opt.py
"""

import argparse
import gc
import multiprocessing as mp
import os

import torch
import deepspeed
from deepspeed.accelerator import get_accelerator
import deepspeed.comm as dist
from accelerate import init_empty_weights
from timer import timers
from transformers import (AutoConfig, AutoTokenizer, AutoModelForCausalLM, 
                          BloomForCausalLM, OPTForCausalLM, LlamaForCausalLM,
                        )
from transformers.deepspeed import HfDeepSpeedConfig
from deepspeed.runtime.test.zero_inference.utils import (GB, add_model_hooks, cache_bytes,
                   get_filename, get_quant_config, hidden_bytes, meta_to_cpu,
                   model_bytes, write_benchmark_log)
from packaging import version

assert version.parse(deepspeed.__version__) >= version.parse("0.10.3"), "ZeRO-Inference with weight quantization and kv cache offloading is available only in DeepSpeed 0.10.3+, please upgrade DeepSpeed"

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
):

    config = get_model_config(model_name)
    hidden_size = config.hidden_size
    deepspeed.init_distributed("nccl")
    pin_memory = bool(args.pin_memory)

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
        "train_batch_size": args.batch_size,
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
            buffer_count = 3 if args.use_gds else 5
            buffer_size = 8*GB if args.use_gds else 9*GB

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
            "use_gds": args.use_gds,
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
    loops,
    hs_offload=False, 
    hs_max_gen_len=1024,
    hs_outlier_k=None,
):
    # Load tokenizer
    config = get_model_config(model_name)    

    tokenizer = get_tokenizer(model_name, config)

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

    print("load model")
    with torch.no_grad():
        ds_engine, model = get_ds_model(
            model_name,
            cpu_offload,
            disk_offload,
            offload_dir,
            dummy_weights,
            quant_bits,
            quant_group_size,
        )
    
    # ====================================================
    # 新增：初始化 HS Offload
    # ====================================================
    if hs_offload:
        print("[HSOffload] Initializing Hidden-State Offload Runtime...")
        from deepspeed.runtime.hs_offload.config import HSOffloadConfig
        hs_config = HSOffloadConfig(
            enabled=True, 
            max_gen_len=hs_max_gen_len,
            device="cpu",
            outlier_k=hs_outlier_k,
            # codec_name="fp16",
            # codec_name="int8",
            # codec_name="int4",
            # codec_name="residual_int8",
            # codec_name="residual_int4",
            # codec_name="residual_int8_lz4",
            # codec_name="residual_int8_zstd",
            # codec_name="residual_int8_xor_zstd",
            # codec_name="ds_int8",
            # codec_name="ds_int4",
            # codec_name="ds_residual_int8",
            # codec_name="ds_residual_int4",
            # codec_name="ds_outlier_int4",
            # codec_name="ds_residual_outlier_int4",
            # codec_name="ds_residual_int8_lz4",
            # codec_name="ds_residual_int8_zstd",
            # codec_name="ds_residual_int8_xor_zstd",
            # codec_name="outlier_int2",
            # codec_name="outlier_int1",
            # codec_name="ds_sym_int8",
            # codec_name="ds_sym_int4",
            # codec_name="sym_int2",
            # codec_name="asym_int2",
            # codec_name="sym_int2_outlier",
            codec_name="asym_int2_outlier",
            # codec_name="sign",
            # codec_name="sign_outlier",
            # codec_name="sym_int2_outlier_last4_int8",
            # codec_name="asym_int2_outlier_last4_fp16",
        )
        ds_engine.set_hidden_state_offload(enabled=True, config=hs_config)

    # Run generation
    execute_gen_len = gen_len
    prompts = ["Paris is the capital city of"] * (batch_size // dist.get_world_size())

    def _batch_encode(prompts):
        input_tokens = tokenizer.batch_encode_plus(prompts, return_tensors="pt", padding="max_length", max_length=prompt_len)
        for t in input_tokens:
            if torch.is_tensor(input_tokens[t]):
                input_tokens[t] = input_tokens[t].to(torch.cuda.current_device())
        return input_tokens

    input_tokens = _batch_encode(prompts)

    if kv_offload:
        model.set_kv_cache_offload(True, gen_len, pin_kv_cache, async_kv_offload)

    # print(model, model.config)


    add_model_hooks(model)

    def set_model_stage(model, stage):
        model.stage = stage

    # Run
    print(f"benchmark, prompt_len = {prompt_len}, execute_gen_len = {execute_gen_len}, input_ids.shape = {input_tokens.input_ids.shape}")

    generate_kwargs = dict(max_new_tokens=execute_gen_len, do_sample=False, use_cache=True)
    prefill_timings = []
    timer = timers("generate-forward")
    for _ in range(loops):
        timer.start(sync_func=get_accelerator().synchronize)
        with torch.no_grad():
            set_model_stage(model, "prefill")
            if hs_offload and _ == 0:
                print("[run_model] Using shared-control-plane HS generation via model.generate()...")
            output_ids = model.generate(**input_tokens, **generate_kwargs)
            prefill_timings.append(model.__duration__)
        timer.stop(sync_func=get_accelerator().synchronize)
    costs = timers("generate-forward").costs

    if args.local_rank != 0:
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

    prefill_throughput = batch_size * prompt_len / prefill_latency
    decode_latency = total_latency - prefill_latency
    decode_throughput = batch_size * (gen_len - 1) / max(decode_latency, 1e-10)
    num_generated_tokens = batch_size * gen_len
    total_throughput = num_generated_tokens / total_latency
    gpu_peak_mem = get_accelerator().max_memory_allocated(torch.device("cuda"))
    out_str = ""

    if verbose >= 2:
        outputs = tokenizer.batch_decode(output_ids, skip_special_tokens=True)
        show_str = "Outputs:\n" + 70 * "-" + "\n"
        for i in [0, (len(outputs) - 1) // 2, len(outputs) - 1]:
            show_str += f"{i}: {outputs[i]}\n"
            show_str += 70 * "-" + "\n"
        print(show_str)

        # Check lengths
        input_lens = [len(x) for x in input_tokens.input_ids]
        output_lens = [len(x) for x in output_ids]
        assert all(x == prompt_len for x in input_lens)
        assert all(x == prompt_len + execute_gen_len for x in output_lens)

    if output_file == "auto":
        filename = (
            get_filename(
                model_name,
                batch_size,
                prompt_len,
                gen_len,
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
                hidden_size += slot.numel() * slot.element_size()

    else:
        cache_size = cache_bytes(config, batch_size, prompt_len + gen_len)
        hidden_size = hidden_bytes(config, batch_size, prompt_len + gen_len)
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

        theoretical_hidden_bytes = hidden_bytes(config, batch_size, prompt_len + gen_len) * config.num_hidden_layers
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
    parser.add_argument("--hs-max-gen-len", type=int, default=1024, help="Max generation length for HS offload.")
    parser.add_argument(
        "--hs-outlier-k",
        type=int,
        default=None,
        help="Override HS offload codec outlier_k when the selected codec supports outliers.",
    )
    args = parser.parse_args()

    if args.hs_offload and args.kv_offload:
        raise ValueError("--hs-offload and standard --kv-offload cannot be enabled at the same time.")
    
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
        args.loops,
        args.hs_offload,
        args.hs_max_gen_len,
        args.hs_outlier_k
    )
