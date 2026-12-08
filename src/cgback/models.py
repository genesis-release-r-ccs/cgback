"""Checkpoint resolution, model loading, and lifecycle helpers for CGBack."""

from __future__ import annotations

import collections
import gc
import importlib.resources as resources
import importlib.util
import logging
import os
import pickle
import sys
import tempfile
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch

from cgback.config import MODEL_CONFIGS, CustomModelConfig
from cgback.diffuser import Diffuser
from cgback.egnn import _tiled_edge_chunk_fn
from cgback.exceptions import (
    CheckpointNotFoundError,
    DeviceError,
    ModelLoadError,
)

NUM_NODE_FEATURES = 60


def is_openmm_available() -> bool:
    if "openmm" in sys.modules:
        return sys.modules["openmm"] is not None
    try:
        return importlib.util.find_spec("openmm") is not None
    except (ModuleNotFoundError, ValueError):
        return False


def builtin_checkpoint_filename(
    num_timesteps: int, num_layers: int, dim_hidden: int, cutoff: float
) -> str:
    return (
        f"protein-carbon-alpha-cutoff-{int(cutoff):03}"
        f"-steps-{num_timesteps:03}-layers-{num_layers:03}-hidden-{dim_hidden:03}.pt"
    )


def _err_detail(exc: BaseException) -> str:
    return str(exc) or type(exc).__name__


def extract_state_dict(checkpoint: Any) -> collections.OrderedDict[str, torch.Tensor]:
    raw_state_dict: Any = None
    if isinstance(checkpoint, dict):
        model_entry = checkpoint.get("model")
        if isinstance(model_entry, dict) and "state_dict" in model_entry:
            raw_state_dict = model_entry["state_dict"]
        elif isinstance(checkpoint.get("model_state_dict"), dict):
            raw_state_dict = checkpoint["model_state_dict"]
        elif isinstance(checkpoint.get("state_dict"), dict):
            raw_state_dict = checkpoint["state_dict"]
        elif checkpoint and all(isinstance(v, torch.Tensor) for v in checkpoint.values()):
            raw_state_dict = checkpoint

    if not isinstance(raw_state_dict, dict):
        raise ModelLoadError("Checkpoint does not contain a valid model state_dict.")

    return collections.OrderedDict(
        (key[7:] if key.startswith("module.") else key, value)
        for key, value in raw_state_dict.items()
    )


def _load_checkpoint_file(
    checkpoint_path: Path,
    device: torch.device,
    *,
    allow_legacy_fallback: bool,
    logger: logging.Logger,
) -> Any:
    if not checkpoint_path.is_file():
        raise CheckpointNotFoundError(f"Checkpoint file not found: '{checkpoint_path}'")

    def _torch_load(weights_only: bool) -> Any:
        try:
            return torch.load(str(checkpoint_path), map_location=device, weights_only=weights_only)
        except FileNotFoundError as exc:
            raise CheckpointNotFoundError(f"Checkpoint file not found: '{checkpoint_path}'") from exc

    try:
        return _torch_load(True)
    except (pickle.UnpicklingError, RuntimeError) as exc:
        if not allow_legacy_fallback:
            raise ModelLoadError(
                f"Failed to load checkpoint '{checkpoint_path}': {_err_detail(exc)}"
            ) from exc
        logger.warning(
            "Loading custom checkpoint with weights_only=False (legacy format fallback); "
            "only load checkpoints from trusted sources."
        )
        try:
            return _torch_load(False)
        except CheckpointNotFoundError:
            raise
        except Exception as fb_exc:
            raise ModelLoadError(
                f"Failed to load custom checkpoint '{checkpoint_path}': {_err_detail(fb_exc)}"
            ) from fb_exc
    except (EOFError, ValueError, OSError) as exc:
        raise ModelLoadError(
            f"Failed to load checkpoint '{checkpoint_path}': {_err_detail(exc)}"
        ) from exc


def _is_compile_backend_error(exc: BaseException) -> bool:
    """Return True when ``exc`` originates from a torch.compile / Inductor backend failure."""
    seen: set[int] = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        mod = type(cur).__module__ or ""
        if mod.startswith(("torch._inductor", "torch._dynamo")):
            return True
        if isinstance(cur, (ModuleNotFoundError, FileNotFoundError, PermissionError)):
            return True
        cur = cur.__cause__ or cur.__context__
    return False


def _is_dir_writable(path: Path) -> bool:
    while not path.exists() and path != path.parent:
        path = path.parent
    return path.is_dir() and os.access(path, os.W_OK | os.X_OK)


def _ensure_writable_compile_caches() -> None:
    """Set writable TORCHINDUCTOR_CACHE_DIR / TRITON_CACHE_DIR when unset and home is non-writable."""
    home = Path.home()
    tmp_root = Path(tempfile.gettempdir())
    uid_suffix = f"-{os.getuid()}" if hasattr(os, "getuid") else ""

    for env_var, rel_parts, fallback_prefix in (
        ("TORCHINDUCTOR_CACHE_DIR", (".cache", "torch", "inductor"), "cgback-torchinductor-cache"),
        ("TRITON_CACHE_DIR", (".triton", "cache"), "cgback-triton-cache"),
    ):
        if os.environ.get(env_var) or _is_dir_writable(home.joinpath(*rel_parts)):
            continue
        fallback = tmp_root / f"{fallback_prefix}{uid_suffix}"
        try:
            fallback.mkdir(parents=True, exist_ok=True)
            os.environ[env_var] = str(fallback)
        except OSError:
            pass


class _SafeCompiledChunkFn:
    """Wrap a torch.compile'd tiled chunk callable with safe eager fallback on backend failures."""

    def __init__(
        self,
        eager_fn: Callable[..., None],
        compiled_fn: Callable[..., None],
        logger: logging.Logger,
    ) -> None:
        self._eager_fn = eager_fn
        self._compiled_fn: Callable[..., None] | None = compiled_fn
        self._logger = logger
        self._lock = threading.Lock()
        self._warned = False

    def __call__(self, *args: Any, **kwargs: Any) -> None:
        compiled = self._compiled_fn
        if compiled is None:
            self._eager_fn(*args, **kwargs)
            return
        try:
            compiled(*args, **kwargs)
        except Exception as exc:
            if not _is_compile_backend_error(exc):
                raise
            with self._lock:
                self._compiled_fn = None
                if not self._warned:
                    self._warned = True
                    self._logger.warning(
                        f"torch.compile execution failed ({exc}); falling back to eager mode."
                    )
            self._eager_fn(*args, **kwargs)


def _move_to_device(model: Diffuser, device: torch.device) -> Diffuser:
    try:
        return model.to(device)
    except (RuntimeError, AssertionError, ValueError) as exc:
        raise DeviceError(f"Device '{device}' is not available: {_err_detail(exc)}") from exc


def load_diffuser_model(
    model_name: str,
    device: torch.device,
    *,
    custom_model: CustomModelConfig | None = None,
    requested_timesteps: int | None = None,
    compile_model: bool = False,
    logger: logging.Logger | None = None,
) -> tuple[Diffuser, float, int]:
    """Instantiate and load a Diffuser model onto ``device``.

    Returns ``(model, cutoff, default_timesteps)``.
    """
    log = logger if logger is not None else logging.getLogger(__name__)

    if model_name == "C":
        if custom_model is None:
            raise ModelLoadError("Custom model 'C' requires a CustomModelConfig.")
        default_steps = custom_model.num_timesteps
        num_layers = custom_model.num_layers
        dim_hidden = custom_model.dim_hidden
        cutoff = custom_model.cutoff
        ckpt_path: Path | None = custom_model.checkpoint_path
    else:
        default_steps, num_layers, dim_hidden, cutoff = MODEL_CONFIGS[model_name]
        ckpt_path = None

    # Isolate nn.Module random weight init so lazy model loading never mutates caller's global RNG
    with torch.random.fork_rng(devices=[]):
        model = Diffuser(default_steps, NUM_NODE_FEATURES, dim_hidden, num_layers, "cosine")
    model = _move_to_device(model, device)

    if ckpt_path is not None:
        checkpoint = _load_checkpoint_file(
            ckpt_path, device, allow_legacy_fallback=True, logger=log
        )
    else:
        filename = builtin_checkpoint_filename(default_steps, num_layers, dim_hidden, cutoff)
        traversable = resources.files("cgback").joinpath("checkpoints").joinpath(filename)
        with resources.as_file(traversable) as resolved_path:
            checkpoint = _load_checkpoint_file(
                resolved_path, device, allow_legacy_fallback=False, logger=log
            )

    state_dict = extract_state_dict(checkpoint)
    try:
        model.load_state_dict(state_dict)
    except RuntimeError as exc:
        raise ModelLoadError(
            f"Model checkpoint is incompatible with the current version of CGBack: {_err_detail(exc)}"
        ) from exc

    if requested_timesteps is not None and requested_timesteps != default_steps:
        model.num_timesteps = int(requested_timesteps)
        model = _move_to_device(model, device)

    model.eval()

    if compile_model and hasattr(torch, "compile"):
        try:
            _ensure_writable_compile_caches()
            compiled_chunk = torch.compile(_tiled_edge_chunk_fn, dynamic=True)
            model.egnn._set_compiled_chunk(
                _SafeCompiledChunkFn(_tiled_edge_chunk_fn, compiled_chunk, log)
            )
            log.info("Compiled CompleteLocalFrameEGNN tiled edge chunk with torch.compile")
        except Exception as exc:
            log.warning(f"torch.compile failed ({exc}); falling back to eager mode.")

    log.info(f"Loaded model {model_name} on {device}")
    return model, cutoff, default_steps


def release_device_memory(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif (
        device.type == "mps"
        and hasattr(torch, "mps")
        and hasattr(torch.mps, "empty_cache")
        and torch.mps.is_available()
    ):
        torch.mps.empty_cache()
    gc.collect()


__all__ = [
    "NUM_NODE_FEATURES",
    "builtin_checkpoint_filename",
    "extract_state_dict",
    "is_openmm_available",
    "load_diffuser_model",
    "release_device_memory",
]
