#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM


DTYPE_MAP = {
    "float16": torch.float16,
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export per-layer, per-hidden-block W_K/W_V sensitivity scores for hs_offload codecs."
    )
    parser.add_argument("--model", required=True, help="HF model name or local path.")
    parser.add_argument("--output", required=True, help="Output .pt path.")
    parser.add_argument("--group-size", type=int, default=64, help="Hidden-dimension block size.")
    parser.add_argument("--lambda-v", type=float, default=0.5, help="Weight applied to V-projection sensitivity.")
    parser.add_argument(
        "--dtype",
        choices=sorted(DTYPE_MAP.keys()),
        default="float16",
        help="Torch dtype used when loading model weights.",
    )
    parser.add_argument("--device", default="cpu", help="Device used for norm computation, e.g. cpu or cuda:0.")
    return parser.parse_args()


def _get_decoder_layers(model) -> list:
    model_type = getattr(model.config, "model_type", None)
    if model_type == "llama" and hasattr(model, "model") and hasattr(model.model, "layers"):
        return list(model.model.layers)
    if model_type == "opt" and hasattr(model, "model") and hasattr(model.model, "decoder") and hasattr(model.model.decoder, "layers"):
        return list(model.model.decoder.layers)

    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return list(model.model.layers)
    if hasattr(model, "model") and hasattr(model.model, "decoder") and hasattr(model.model.decoder, "layers"):
        return list(model.model.decoder.layers)

    raise ValueError(
        "Unsupported model family. This script currently supports Hugging Face Llama and OPT causal LM models."
    )


def _get_attention_projection_weights(layer, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
    attn = getattr(layer, "self_attn", None)
    if attn is None:
        raise ValueError(f"Layer {layer_idx} is missing self_attn; unsupported architecture.")

    k_proj = getattr(attn, "k_proj", None)
    v_proj = getattr(attn, "v_proj", None)
    if k_proj is None or v_proj is None:
        raise ValueError(f"Layer {layer_idx} is missing k_proj/v_proj; unsupported architecture.")

    k_weight = getattr(k_proj, "weight", None)
    v_weight = getattr(v_proj, "weight", None)
    if not torch.is_tensor(k_weight) or k_weight.ndim != 2:
        raise ValueError(f"Layer {layer_idx} k_proj.weight must be a rank-2 tensor.")
    if not torch.is_tensor(v_weight) or v_weight.ndim != 2:
        raise ValueError(f"Layer {layer_idx} v_proj.weight must be a rank-2 tensor.")

    return k_weight, v_weight


def _projection_block_energy(weight: torch.Tensor, group_size: int, device: torch.device) -> torch.Tensor:
    if weight.ndim != 2:
        raise ValueError(f"Expected projection weight with rank 2, got shape {tuple(weight.shape)}.")

    input_dim = weight.size(1)
    if input_dim % group_size != 0:
        raise ValueError(
            f"Projection input dimension {input_dim} must be divisible by group_size={group_size}."
        )

    weight_fp32 = weight.detach().to(device=device, dtype=torch.float32)
    num_dim_blocks = input_dim // group_size
    grouped = weight_fp32.reshape(weight_fp32.size(0), num_dim_blocks, group_size)
    return grouped.pow(2).sum(dim=(0, 2))


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA device requested but torch.cuda.is_available() is False.")

    dtype = DTYPE_MAP[args.dtype]
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
    )
    model.eval()

    layers = _get_decoder_layers(model)
    if not layers:
        raise ValueError("No decoder layers were found in the loaded model.")

    first_k_weight, first_v_weight = _get_attention_projection_weights(layers[0], 0)
    hidden_dim = first_k_weight.size(1)
    if first_v_weight.size(1) != hidden_dim:
        raise ValueError("k_proj and v_proj input dimensions do not match in layer 0.")
    if hidden_dim % args.group_size != 0:
        raise ValueError(
            f"hidden_dim={hidden_dim} must be divisible by group_size={args.group_size}."
        )

    num_layers = len(layers)
    num_dim_blocks = hidden_dim // args.group_size
    sensitivity = torch.empty((num_layers, num_dim_blocks), dtype=torch.float32, device=device)

    with torch.no_grad():
        for layer_idx, layer in enumerate(layers):
            k_weight, v_weight = _get_attention_projection_weights(layer, layer_idx)
            if k_weight.size(1) != hidden_dim or v_weight.size(1) != hidden_dim:
                raise ValueError(
                    f"Layer {layer_idx} has inconsistent hidden_dim: "
                    f"k_proj={k_weight.size(1)}, v_proj={v_weight.size(1)}, expected {hidden_dim}."
                )

            k_energy = _projection_block_energy(k_weight, args.group_size, device)
            v_energy = _projection_block_energy(v_weight, args.group_size, device)
            sensitivity[layer_idx] = k_energy + float(args.lambda_v) * v_energy

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "sensitivity": sensitivity.cpu(),
        "group_size": int(args.group_size),
        "lambda_v": float(args.lambda_v),
        "num_layers": int(num_layers),
        "hidden_dim": int(hidden_dim),
        "num_dim_blocks": int(num_dim_blocks),
    }
    torch.save(payload, output_path)

    print(
        f"Saved WKV block sensitivity for {num_layers} layers and {num_dim_blocks} dim-blocks to {output_path}"
    )


if __name__ == "__main__":
    main()
