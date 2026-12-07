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


def extract_state_dict(checkpoint: Any) -> collections.OrderedDict[str, torch.Tensor]:
    raw_state_dict: Any = None
    if isinstance(checkpoint, dict):
        if (
            "model" in checkpoint
            and isinstance(checkpoint["model"], dict)
            and "state_dict" in checkpoint["model"]
        ):
            raw_state_dict = checkpoint["model"]["state_dict"]
        elif "model_state_dict" in checkpoint and isinstance(checkpoint["model_state_dict"], dict):
            raw_state_dict = checkpoint["model_state_dict"]
        elif "state_dict" in checkpoint and isinstance(checkpoint["state_dict"], dict):
            raw_state_dict = checkpoint["state_dict"]
        elif checkpoint and all(isinstance(v, torch.Tensor) for v in checkpoint.values()):
            raw_state_dict = checkpoint

    if not isinstance(raw_state_dict, dict):
        raise ModelLoadError("Checkpoint does not contain a valid model state_dict.")

    cleaned: collections.OrderedDict[str, torch.Tensor] = collections.OrderedDict()
    for key, value in raw_state_dict.items():
        clean_key = key[7:] if key.startswith("module.") else key
        cleaned[clean_key] = value
    return cleaned


def _load_checkpoint_file(
    checkpoint_path: Path,
    device: torch.device,
    *,
    allow_legacy_fallback: bool,
    logger: logging.Logger,
) -> Any:
    if not checkpoint_path.is_file():
        raise CheckpointNotFoundError(f"Checkpoint file not found: '{checkpoint_path}'")

    try:
        return torch.load(str(checkpoint_path), map_location=device, weights_only=True)
    except FileNotFoundError as exc:
        raise CheckpointNotFoundError(f"Checkpoint file not found: '{checkpoint_path}'") from exc
    except (pickle.UnpicklingError, RuntimeError) as exc:
        if not allow_legacy_fallback:
            detail = str(exc) or type(exc).__name__
            raise ModelLoadError(f"Failed to load checkpoint '{checkpoint_path}': {detail}") from exc
        logger.warning(
            "Loading custom checkpoint with weights_only=False (legacy format fallback); "
            "only load checkpoints from trusted sources."
        )
        try:
            return torch.load(str(checkpoint_path), map_location=device, weights_only=False)
        except FileNotFoundError as fb_exc:
            raise CheckpointNotFoundError(
                f"Checkpoint file not found: '{checkpoint_path}'"
            ) from fb_exc
        except Exception as fb_exc:
            detail = str(fb_exc) or type(fb_exc).__name__
            raise ModelLoadError(
                f"Failed to load custom checkpoint '{checkpoint_path}': {detail}"
            ) from fb_exc
    except (EOFError, ValueError, OSError) as exc:
        detail = str(exc) or type(exc).__name__
        raise ModelLoadError(f"Failed to load checkpoint '{checkpoint_path}': {detail}") from exc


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
    if path.exists():
        return path.is_dir() and os.access(path, os.W_OK | os.X_OK)
    parent = path.parent
    while not parent.exists() and parent != parent.parent:
        parent = parent.parent
    return parent.is_dir() and os.access(parent, os.W_OK | os.X_OK)


def _ensure_writable_compile_caches() -> None:
    """Set writable TORCHINDUCTOR_CACHE_DIR / TRITON_CACHE_DIR when unset and home is non-writable."""
    home = Path.home()
    tmp_root = Path(tempfile.gettempdir())
    uid_suffix = f"-{os.getuid()}" if hasattr(os, "getuid") else ""

    if not os.environ.get("TORCHINDUCTOR_CACHE_DIR"):
        default_inductor = home / ".cache" / "torch" / "inductor"
        if not _is_dir_writable(default_inductor):
            fallback = tmp_root / f"cgback-torchinductor-cache{uid_suffix}"
            try:
                fallback.mkdir(parents=True, exist_ok=True)
                os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(fallback)
            except OSError:
                pass

    if not os.environ.get("TRITON_CACHE_DIR"):
        default_triton = home / ".triton" / "cache"
        if not _is_dir_writable(default_triton):
            fallback = tmp_root / f"cgback-triton-cache{uid_suffix}"
            try:
                fallback.mkdir(parents=True, exist_ok=True)
                os.environ["TRITON_CACHE_DIR"] = str(fallback)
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
        allow_legacy = True
        ckpt_path: Path | None = custom_model.checkpoint_path
    else:
        default_steps, num_layers, dim_hidden, cutoff = MODEL_CONFIGS[model_name]
        allow_legacy = False
        ckpt_path = None

    # Isolate nn.Module random weight init so lazy model loading never mutates caller's global RNG
    with torch.random.fork_rng(devices=[]):
        model = Diffuser(default_steps, NUM_NODE_FEATURES, dim_hidden, num_layers, "cosine")
    try:
        model = model.to(device)
    except (RuntimeError, AssertionError, ValueError) as exc:
        detail = str(exc) or type(exc).__name__
        raise DeviceError(f"Device '{device}' is not available: {detail}") from exc

    if ckpt_path is not None:
        checkpoint = _load_checkpoint_file(
            ckpt_path, device, allow_legacy_fallback=allow_legacy, logger=log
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
        detail = str(exc) or type(exc).__name__
        raise ModelLoadError(
            f"Model checkpoint is incompatible with the current version of CGBack: {detail}"
        ) from exc

    if requested_timesteps is not None and requested_timesteps != default_steps:
        model.num_timesteps = int(requested_timesteps)
        try:
            model = model.to(device)
        except (RuntimeError, AssertionError, ValueError) as exc:
            detail = str(exc) or type(exc).__name__
            raise DeviceError(f"Device '{device}' is not available: {detail}") from exc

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
