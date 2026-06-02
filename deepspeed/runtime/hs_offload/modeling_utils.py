from __future__ import annotations

import re
from typing import Iterable, Iterator, Optional, Sequence, Tuple


_DECODER_LAYER_PATTERNS = (
    ("model.decoder.layers", lambda m: getattr(getattr(getattr(m, "model", None), "decoder", None), "layers", None)),
    ("model.layers", lambda m: getattr(getattr(m, "model", None), "layers", None)),
    ("decoder.layers", lambda m: getattr(getattr(m, "decoder", None), "layers", None)),
    ("layers", lambda m: getattr(m, "layers", None)),
)

_LAYER_INDEX_PATTERNS = (
    re.compile(r"(?:^|\.)model\.decoder\.layers\.(\d+)\."),
    re.compile(r"(?:^|\.)model\.layers\.(\d+)\."),
    re.compile(r"(?:^|\.)decoder\.layers\.(\d+)\."),
    re.compile(r"(?:^|\.)layers\.(\d+)\."),
)


def _candidate_roots(model):
    # DeepSpeed engine/wrappers may expose the actual HF module under `.module`.
    yield model
    module = getattr(model, "module", None)
    if module is not None and module is not model:
        yield module


def resolve_decoder_stack(model) -> Tuple[object, Sequence[object], str]:
    """
    Resolve decoder layer owner + stack for decoder-only models.

    Supports both:
      - LLaMA-family: model.model.layers
      - OPT-family:   model.model.decoder.layers
    """
    for root in _candidate_roots(model):
        for path, getter in _DECODER_LAYER_PATTERNS:
            layers = getter(root)
            if layers is None:
                continue
            owner_path = path.rsplit(".", 1)[0] if "." in path else ""
            owner = _resolve_owner(root, owner_path) if owner_path else root
            return owner, layers, path

    raise RuntimeError(
        "[HSOffload] Unable to resolve decoder layers. "
        "Expected one of model.layers or model.decoder.layers style layouts."
    )


def get_decoder_stack(model) -> Sequence[object]:
    return resolve_decoder_stack(model)[1]


def iter_decoder_layers(model) -> Iterator[Tuple[int, object]]:
    layers = get_decoder_stack(model)
    for idx, layer in enumerate(layers):
        yield idx, layer


def get_layer_self_attn(layer):
    attn = getattr(layer, "self_attn", None)
    if attn is None:
        raise RuntimeError(
            f"[HSOffload] Decoder layer {type(layer).__name__} is missing self_attn."
        )
    return attn


def infer_decoder_layer_idx_from_param_name(name: str) -> int:
    for pattern in _LAYER_INDEX_PATTERNS:
        match = pattern.search(name)
        if match is not None:
            return int(match.group(1))
    return -1


def _resolve_owner(root, owner_path: str):
    if not owner_path:
        return root
    cur = root
    for part in owner_path.split("."):
        cur = getattr(cur, part)
    return cur


def has_attention_output_proj_name(param_names: Iterable[str]) -> bool:
    # LLaMA uses o_proj; OPT uses out_proj.
    return any((".o_proj." in name) or (".out_proj." in name) for name in param_names)


def has_decoder_mlp_name(param_names: Iterable[str]) -> bool:
    # LLaMA MLP uses gate/up/down_proj; OPT uses fc1/fc2.
    return any(
        (
            ".mlp." in name
            or ".gate_proj." in name
            or ".up_proj." in name
            or ".down_proj." in name
            or ".fc1." in name
            or ".fc2." in name
        )
        for name in param_names
    )
