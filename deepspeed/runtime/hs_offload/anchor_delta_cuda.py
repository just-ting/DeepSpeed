import importlib.util
import sys
from pathlib import Path
from typing import Optional


_ANCHOR_DELTA_CUDA_MOD = None
_ANCHOR_DELTA_CUDA_IMPORT_ERROR = None
_ANCHOR_DELTA_CUDA_MODULE_NAME = "_anchor_delta_int4_cuda"


def _local_binary_path() -> Optional[Path]:
    base_dir = Path(__file__).resolve().parent / "csrc" / "anchor_delta_int4"
    for pattern in ("_anchor_delta_int4_cuda*.so", "_anchor_delta_int4_cuda*.pyd"):
        candidates = sorted(base_dir.glob(pattern))
        if candidates:
            return candidates[0].resolve()
        build_candidates = sorted((base_dir / "build").rglob(pattern))
        if build_candidates:
            return build_candidates[0].resolve()
    return None


def load_anchor_delta_int4_cuda(verbose: bool = False):
    global _ANCHOR_DELTA_CUDA_MOD, _ANCHOR_DELTA_CUDA_IMPORT_ERROR
    if _ANCHOR_DELTA_CUDA_MOD is not None:
        return _ANCHOR_DELTA_CUDA_MOD
    if _ANCHOR_DELTA_CUDA_IMPORT_ERROR is not None:
        if verbose:
            print(f"[AnchorDeltaInt4] CUDA extension unavailable: {_ANCHOR_DELTA_CUDA_IMPORT_ERROR}", flush=True)
        return None

    try:
        binary = _local_binary_path()
        if binary is not None:
            spec = importlib.util.spec_from_file_location(_ANCHOR_DELTA_CUDA_MODULE_NAME, str(binary))
            if spec is None or spec.loader is None:
                raise ImportError(f"could not load spec for {binary}")
            module = importlib.util.module_from_spec(spec)
            sys.modules[_ANCHOR_DELTA_CUDA_MODULE_NAME] = module
            spec.loader.exec_module(module)
        else:
            module = __import__(_ANCHOR_DELTA_CUDA_MODULE_NAME)
        _ANCHOR_DELTA_CUDA_MOD = module
        return module
    except Exception as exc:
        _ANCHOR_DELTA_CUDA_IMPORT_ERROR = exc
        if verbose:
            print(f"[AnchorDeltaInt4] CUDA extension unavailable: {exc}", flush=True)
        return None


def anchor_delta_score_no_rope(*args, **kwargs):
    module = load_anchor_delta_int4_cuda(verbose=True)
    if module is None:
        raise RuntimeError("[AnchorDeltaInt4] CUDA extension _anchor_delta_int4_cuda is not available.")
    return module.anchor_delta_score_no_rope(*args, **kwargs)


def anchor_delta_value_p_delta(*args, **kwargs):
    module = load_anchor_delta_int4_cuda(verbose=True)
    if module is None:
        raise RuntimeError("[AnchorDeltaInt4] CUDA extension _anchor_delta_int4_cuda is not available.")
    if not hasattr(module, "anchor_delta_value_p_delta"):
        raise RuntimeError("[AnchorDeltaInt4] CUDA extension is missing anchor_delta_value_p_delta; rebuild csrc/anchor_delta_int4.")
    return module.anchor_delta_value_p_delta(*args, **kwargs)
