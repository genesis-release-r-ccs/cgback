"""Checkpoint resolution, model loading, and lifecycle helpers for CGBack."""

from __future__ import annotations

import collections
import gc
import importlib.resources as resources
import importlib.util
import logging
import pickle
import sys
import threading
from pathlib import Path
from typing import Any

import torch
from torch import nn

from cgback.config import MODEL_CONFIGS, CustomModelConfig
from cgback.diffuser import Diffuser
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


class _SafeCompiledModule(nn.Module):
    """Wrap a torch.compile'd module with safe eager fallback on compiler-backend failures."""

    def __init__(self, eager_mod: nn.Module, compiled_mod: Any, logger: logging.Logger) -> None:
        super().__init__()
        self._eager_mod = eager_mod
        self._compiled_mod: Any = compiled_mod
        self._logger = logger
        self._lock = threading.Lock()
        self._warned = False

    def __getattr__(self, name: str) -> Any:
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self._eager_mod, name)

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        compiled = self._compiled_mod
        if compiled is None:
            return self._eager_mod(*args, **kwargs)
        try:
            return compiled(*args, **kwargs)
        except Exception as exc:
            if not _is_compile_backend_error(exc):
                raise
            with self._lock:
                self._compiled_mod = None
                if not self._warned:
                    self._warned = True
                    self._logger.warning(
                        f"torch.compile execution failed ({exc}); falling back to eager mode."
                    )
            return self._eager_mod(*args, **kwargs)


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
            compiled_egnn = torch.compile(model.egnn, dynamic=True)
            model.egnn = _SafeCompiledModule(model.egnn, compiled_egnn, log)  # type: ignore[assignment]
            log.info("Compiled CompleteLocalFrameEGNN with torch.compile")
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
