from __future__ import annotations

import os
import threading
from collections import OrderedDict
from typing import Any

import onnxruntime as ort
import torch
from rembg import new_session

# Serialize heavy ONNX / PyTorch neural inference calls to prevent CPU oversubscription
_NEURAL_SEMAPHORE = threading.Semaphore(1)
_SESSION_LOCK = threading.Lock()
_REMBG_SESSIONS: OrderedDict[str, Any] = OrderedDict()

_TORCH_CONFIGURED = False


def configure_cpu_threads() -> None:
    """Pin PyTorch intra-op threads once to avoid worker contention."""
    global _TORCH_CONFIGURED
    if _TORCH_CONFIGURED:
        return
    try:
        threads = max(1, int(os.environ.get("TORCH_NUM_THREADS", "2")))
        torch.set_num_threads(threads)
    except Exception:
        pass
    _TORCH_CONFIGURED = True


configure_cpu_threads()


def detect_runtime_devices() -> dict[str, Any]:
    """Detect GPU/CUDA availability with safe CPU fallbacks."""
    ort_providers = ort.get_available_providers()
    torch_cuda = False
    try:
        torch_cuda = bool(torch.cuda.is_available())
    except Exception:
        torch_cuda = False
    prefer_ort = (
        ["CUDAExecutionProvider", "CPUExecutionProvider"]
        if "CUDAExecutionProvider" in ort_providers and torch_cuda
        else ["CPUExecutionProvider"]
    )
    return {
        "torch_device": "cuda" if torch_cuda else "cpu",
        "ort_available_providers": ort_providers,
        "ort_selected_providers": prefer_ort,
    }


def _rembg_cache_capacity() -> int:
    try:
        return max(1, int(os.environ.get("REMBG_CACHE_SIZE", "2")))
    except ValueError:
        return 2


def get_rembg_session(model_name: str = "isnet-anime") -> Any:
    """Return an LRU-cached rembg ONNX session with pinned intra-op thread count."""
    with _SESSION_LOCK:
        if model_name in _REMBG_SESSIONS:
            _REMBG_SESSIONS.move_to_end(model_name)
            return _REMBG_SESSIONS[model_name]

    devices = detect_runtime_devices()
    sess_opts = ort.SessionOptions()
    try:
        sess_opts.intra_op_num_threads = max(1, int(os.environ.get("ORT_INTRA_OP_THREADS", "2")))
    except ValueError:
        sess_opts.intra_op_num_threads = 2
    sess_opts.inter_op_num_threads = 1

    try:
        sess = new_session(
            model_name,
            sess_opts=sess_opts,
            providers=devices["ort_selected_providers"],
        )
    except Exception:
        sess = new_session(
            model_name,
            sess_opts=sess_opts,
            providers=["CPUExecutionProvider"],
        )

    cap = _rembg_cache_capacity()
    with _SESSION_LOCK:
        _REMBG_SESSIONS[model_name] = sess
        _REMBG_SESSIONS.move_to_end(model_name)
        while len(_REMBG_SESSIONS) > cap:
            _REMBG_SESSIONS.popitem(last=False)
    return sess


def get_loaded_rembg_models() -> list[str]:
    """Return names of currently cached rembg models (MRU last)."""
    with _SESSION_LOCK:
        return list(_REMBG_SESSIONS.keys())


def clear_rembg_cache() -> None:
    """Clear cached rembg sessions (useful in tests)."""
    with _SESSION_LOCK:
        _REMBG_SESSIONS.clear()
