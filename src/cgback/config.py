"""Validated configuration dataclasses and path/device helpers for CGBack."""

from __future__ import annotations

import math
import numbers
import os
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch

from cgback.exceptions import (
    ConfigurationError,
    DeviceError,
    InputFormatError,
    OutputFormatError,
)

SUPPORTED_STRUCTURE_EXTENSIONS: frozenset[str] = frozenset({".pdb", ".cif"})
SUPPORTED_TRAJECTORY_EXTENSIONS: frozenset[str] = frozenset(
    {".xtc", ".dcd", ".trr", ".nc", ".netcdf", ".h5", ".lh5", ".pdb", ".cif"}
)
MODEL_CONFIGS: dict[str, tuple[int, int, int, float]] = {
    "S": (20, 2, 128, 8.0),
    "M": (20, 3, 128, 8.0),
    "L": (20, 4, 128, 8.0),
}
VALID_PRECISIONS: frozenset[str] = frozenset({"fp32", "bf16", "fp16"})
VALID_MINIMIZATION_DEVICES: frozenset[str] = frozenset({"auto", "cpu", "cuda", "opencl"})
VALID_FORCE_FIELDS: frozenset[str] = frozenset({"amber14", "amber99sbildn"})
VALID_SOLVENTS: frozenset[str] = frozenset({"gbn2", "obc", "vacuum"})


_CA_FROZEN_ALIASES: frozenset[str] = frozenset(
    {"frozen", "freeze", "pin", "pinned", "inf", "+inf", "infinity", "+infinity"}
)
_CA_FREE_ALIASES: frozenset[str] = frozenset({"free", "none", "off"})


def _is_bool_like(value: Any) -> bool:
    if isinstance(value, bool):
        return True
    np_mod = sys.modules.get("numpy")
    if np_mod is not None and isinstance(value, np_mod.bool_):
        return True
    t = type(value)
    return t.__name__ == "bool_" and t.__module__ == "numpy"


def _is_int_ge(value: Any, minimum: int) -> bool:
    return (
        isinstance(value, numbers.Integral)
        and not _is_bool_like(value)
        and int(value) >= minimum
    )


def _is_real_ge(value: Any, minimum: float, *, strict: bool) -> bool:
    if _is_bool_like(value) or not isinstance(value, numbers.Real):
        return False
    val = float(value)
    return math.isfinite(val) and (val > minimum if strict else val >= minimum)


def is_positive_int(value: Any) -> bool:
    return _is_int_ge(value, 1)


def is_non_negative_int(value: Any) -> bool:
    return _is_int_ge(value, 0)


def is_positive_number(value: Any) -> bool:
    return _is_real_ge(value, 0.0, strict=True)


def is_non_negative_number(value: Any) -> bool:
    return _is_real_ge(value, 0.0, strict=False)


def validate_seed(seed: int | None) -> int | None:
    if seed is None:
        return None
    if _is_bool_like(seed) or not isinstance(seed, numbers.Integral):
        raise ConfigurationError(f"seed must be an integer or None, got {seed!r}.")
    seed_int = int(seed)
    if not (-(2**63) <= seed_int < 2**64):
        raise ConfigurationError(f"seed must be in [-2**63, 2**64 - 1], got {seed!r}.")
    return seed_int


def structure_format_from_path(path: Path) -> str | None:
    """Return canonical structure format ('pdb' or 'cif') supporting optional .gz suffix."""
    suffixes = [s.lower() for s in path.suffixes]
    if not suffixes:
        return None
    if suffixes[-1] == ".gz":
        if len(suffixes) < 2:
            return None
        base_ext = suffixes[-2]
    else:
        base_ext = suffixes[-1]
    if base_ext in SUPPORTED_STRUCTURE_EXTENSIONS:
        return base_ext[1:]
    return None


def _validate_structure_path(
    raw_path: str | Path,
    kind: str,
    exc_cls: type[InputFormatError] | type[OutputFormatError],
) -> Path:
    if raw_path is None or str(raw_path).strip() == "":
        raise exc_cls(
            f"Unsupported {kind} file format: {raw_path!r}. Expected '.pdb', '.cif', '.pdb.gz', or '.cif.gz'."
        )
    path = Path(raw_path)
    if structure_format_from_path(path) is None:
        raise exc_cls(
            f"Unsupported {kind} file format: '{path}'. Expected '.pdb', '.cif', '.pdb.gz', or '.cif.gz'."
        )
    return path


def validate_input_path(input_path: str | Path) -> Path:
    return _validate_structure_path(input_path, "input", InputFormatError)


def validate_writable_file_path(path: Path, role: str) -> None:
    """Validate that ``path`` can be written as a regular file."""
    if path.exists():
        if path.is_dir():
            raise ConfigurationError(f"{role} path is a directory: '{path}'.")
        if not os.access(path, os.W_OK):
            raise ConfigurationError(f"{role} path is not writable: '{path}'.")
        return

    check_path = path.resolve(strict=False) if path.is_symlink() else path
    parent = check_path.parent
    if not parent.exists():
        raise ConfigurationError(f"{role} parent directory does not exist: '{parent}'.")
    if not parent.is_dir():
        raise ConfigurationError(f"{role} parent is not a directory: '{parent}'.")
    if not os.access(parent, os.W_OK | os.X_OK):
        raise ConfigurationError(f"{role} parent directory is not writable: '{parent}'.")


def validate_output_path(output_path: str | Path) -> Path:
    path = _validate_structure_path(output_path, "output", OutputFormatError)
    if str(output_path).strip().endswith(("/", os.sep)):
        raise ConfigurationError(f"Output path is a directory: '{output_path}'.")
    validate_writable_file_path(path, "Output")
    return path


def validate_report_path(report_path: str | Path) -> Path:
    if report_path is None:
        raise ConfigurationError("Report path must be a non-empty file path, got None.")
    raw_str = str(report_path).strip()
    if raw_str in ("", "."):
        raise ConfigurationError(
            f"Report path must be a non-empty file path, got {report_path!r}."
        )
    if raw_str.endswith(("/", os.sep)):
        raise ConfigurationError(f"Report path is a directory: '{report_path}'.")
    path = Path(report_path)
    validate_writable_file_path(path, "Report")
    return path


def resolve_torch_device(device: str | torch.device | None) -> torch.device:
    """Resolve 'auto', 'cpu', 'cuda', 'cuda:N', 'mps', or torch.device."""
    import torch

    if device is None:
        return torch.device("cpu")

    raw_cuda_index: int | None = None
    if isinstance(device, torch.device):
        dev = device
    else:
        if not isinstance(device, str) or not device.strip():
            raise ConfigurationError(f"Invalid device {device!r}.")
        dev_str = device.strip().lower()
        if dev_str == "auto":
            if torch.cuda.is_available():
                return torch.device("cuda")
            if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                return torch.device("mps")
            return torch.device("cpu")
        try:
            dev = torch.device(dev_str)
        except (RuntimeError, ValueError, TypeError) as exc:
            raise ConfigurationError(f"Invalid device '{device}': {exc}") from exc
        if dev.type == "cuda" and ":" in dev_str:
            idx_part = dev_str.split(":", 1)[1].strip()
            try:
                raw_cuda_index = int(idx_part)
            except ValueError as exc:
                raise ConfigurationError(f"Invalid device '{device}': {exc}") from exc

    if dev.type not in ("cpu", "cuda", "mps"):
        raise ConfigurationError(
            f"Unsupported device '{dev}'. Expected 'cpu', 'cuda', 'mps', or 'auto'."
        )

    if dev.type == "cuda":
        if not torch.cuda.is_available():
            raise DeviceError(f"Device '{dev}' is not available: CUDA is not available.")
        device_count = torch.cuda.device_count()
        if raw_cuda_index is not None and raw_cuda_index != dev.index:
            raise DeviceError(
                f"Device '{device}' is not available: CUDA device index {raw_cuda_index} "
                f"out of range (available: {device_count})."
            )
        if dev.index is not None and (dev.index < 0 or dev.index >= device_count):
            raise DeviceError(
                f"Device '{dev}' is not available: CUDA device index {dev.index} "
                f"out of range (available: {device_count})."
            )
    elif dev.type == "mps":
        mps_avail = hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
        if not mps_avail:
            raise DeviceError(f"Device '{dev}' is not available: MPS is not available.")

    return dev


def parse_ca_restraint(value: str | float | int) -> str | float:
    """Normalize ca_restraint to 'frozen', 'free', or positive float kJ/(mol*nm^2)."""
    if isinstance(value, str):
        norm = value.strip().lower()
        if norm in _CA_FROZEN_ALIASES:
            return "frozen"
        if norm in _CA_FREE_ALIASES:
            return "free"
        try:
            num = float(norm)
        except ValueError as exc:
            raise ConfigurationError(
                f"ca_restraint must be 'frozen', 'free', or a non-negative number, got {value!r}."
            ) from exc
    elif isinstance(value, numbers.Real) and not _is_bool_like(value):
        num = float(value)
    else:
        raise ConfigurationError(
            f"ca_restraint must be 'frozen', 'free', or a non-negative number, got {value!r}."
        )
    if math.isinf(num) and num > 0.0:
        return "frozen"
    if not math.isfinite(num) or num < 0.0:
        raise ConfigurationError(
            f"ca_restraint must be non-negative and finite (or +inf/'frozen'), got {value!r}."
        )
    return "free" if num == 0.0 else num


def _require_int(value: Any, name: str, *, positive: bool) -> int:
    ok = is_positive_int(value) if positive else is_non_negative_int(value)
    if not ok:
        desc = "a positive integer" if positive else ">= 0"
        raise ConfigurationError(f"{name} must be {desc}, got {value!r}.")
    return int(value)


def _require_number(value: Any, name: str, *, positive: bool) -> float:
    ok = is_positive_number(value) if positive else is_non_negative_number(value)
    if not ok:
        desc = "a positive number" if positive else ">= 0"
        raise ConfigurationError(f"{name} must be {desc}, got {value!r}.")
    return float(value)


def _require_choice(value: Any, name: str, choices: frozenset[str]) -> str:
    if not isinstance(value, str) or value.lower() not in choices:
        raise ConfigurationError(
            f"Unsupported {name} '{value}'. Expected one of {sorted(choices)}."
        )
    return value.lower()


def _set_fields(obj: Any, **updates: Any) -> None:
    for attr, val in updates.items():
        object.__setattr__(obj, attr, val)


@dataclass(frozen=True)
class CustomModelConfig:
    checkpoint_path: Path
    num_timesteps: int
    num_layers: int
    dim_hidden: int
    cutoff: float

    def __post_init__(self) -> None:
        if self.checkpoint_path is None or str(self.checkpoint_path).strip() in ("", "."):
            raise ConfigurationError("custom_model.checkpoint_path must be a non-empty path.")
        _set_fields(
            self,
            checkpoint_path=Path(self.checkpoint_path),
            num_timesteps=_require_int(
                self.num_timesteps, "custom_model.num_timesteps", positive=True
            ),
            num_layers=_require_int(self.num_layers, "custom_model.num_layers", positive=True),
            dim_hidden=_require_int(self.dim_hidden, "custom_model.dim_hidden", positive=True),
            cutoff=_require_number(self.cutoff, "custom_model.cutoff", positive=True),
        )


@dataclass(frozen=True)
class RefinementConfig:
    enabled: bool = True
    model: str | None = None
    max_iterations: int = 1000
    check_clashes: bool = True
    check_hetatm: bool = True
    check_peptide_geometry: bool = True
    guided: bool = True
    guidance_strength: float = 0.25
    strict: bool = False

    def __post_init__(self) -> None:
        if self.model is not None and (
            not isinstance(self.model, str) or self.model not in {"S", "M", "L", "C"}
        ):
            raise ConfigurationError(
                f"Unsupported refinement.model '{self.model}'. Expected None or one of 'S', 'M', 'L', or 'C'."
            )
        _set_fields(
            self,
            max_iterations=_require_int(
                self.max_iterations, "refinement.max_iterations", positive=False
            ),
            guidance_strength=_require_number(
                self.guidance_strength, "refinement.guidance_strength", positive=False
            ),
        )


@dataclass(frozen=True)
class MinimizationConfig:
    enabled: bool = False
    device: str = "auto"
    force_field: str = "amber14"
    solvent: str = "gbn2"
    cutoff: float = 30.0
    tolerance: float = 10.0
    max_iterations: int = 0
    log_interval: int = 50
    ignore_existing: bool = False
    ca_restraint: str | float = "frozen"
    pbc: bool = False
    hetatm_obstacles: bool = True

    def __post_init__(self) -> None:
        _set_fields(
            self,
            device=_require_choice(self.device, "minimization.device", VALID_MINIMIZATION_DEVICES),
            force_field=_require_choice(
                self.force_field, "minimization.force_field", VALID_FORCE_FIELDS
            ),
            solvent=_require_choice(self.solvent, "minimization.solvent", VALID_SOLVENTS),
            cutoff=_require_number(self.cutoff, "minimization.cutoff", positive=True),
            tolerance=_require_number(self.tolerance, "minimization.tolerance", positive=True),
            max_iterations=_require_int(
                self.max_iterations, "minimization.max_iterations", positive=False
            ),
            log_interval=_require_int(
                self.log_interval, "minimization.log_interval", positive=False
            ),
            ca_restraint=parse_ca_restraint(self.ca_restraint),
        )


@dataclass(frozen=True)
class BackmapConfig:
    """Validated configuration for CGBack backmapping runs.

    Note:
        When ``seed`` is provided, deterministic reproducibility holds for a fixed
        ``(batch_size, max_edges)`` streaming schedule.
    """

    model: str = "M"
    num_timesteps: int | None = None
    device: str | torch.device = "cpu"
    batch_size: int = 1024
    max_edges: int | None = None
    precision: str = "fp32"
    compile_model: bool = False
    seed: int | None = 42
    ignore_existing: bool = False
    skip_sampling: bool = False
    skip_add_hydrogen: bool = False
    keep_intermediate_files: bool = False
    chain_break_cutoff: float = 4.5
    refinement: RefinementConfig = field(default_factory=RefinementConfig)
    minimization: MinimizationConfig = field(default_factory=MinimizationConfig)
    custom_model: CustomModelConfig | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.model, str) or self.model not in {"S", "M", "L", "C"}:
            raise ConfigurationError(
                f"Unsupported model '{self.model}'. Expected one of 'S', 'M', 'L', or 'C'."
            )
        num_timesteps = (
            _require_int(self.num_timesteps, "num_timesteps", positive=True)
            if self.num_timesteps is not None
            else None
        )
        batch_size = _require_int(self.batch_size, "batch_size", positive=True)
        max_edges = (
            _require_int(self.max_edges, "max_edges", positive=True)
            if self.max_edges is not None
            else None
        )
        precision = _require_choice(self.precision, "precision", VALID_PRECISIONS)
        seed = validate_seed(self.seed)
        chain_break_cutoff = _require_number(
            self.chain_break_cutoff, "chain_break_cutoff", positive=False
        )
        if (self.model == "C" or self.refinement.model == "C") and self.custom_model is None:
            raise ConfigurationError("Model 'C' requires a valid CustomModelConfig.")

        _set_fields(
            self,
            device=resolve_torch_device(self.device),
            batch_size=batch_size,
            num_timesteps=num_timesteps,
            max_edges=max_edges,
            precision=precision,
            seed=seed,
            chain_break_cutoff=chain_break_cutoff,
        )


_UNSET: Any = object()


def _resolve_backmap_config(
    config: BackmapConfig | None,
    *,
    model: Any = _UNSET,
    num_timesteps: Any = _UNSET,
    device: Any = _UNSET,
    batch_size: Any = _UNSET,
    max_edges: Any = _UNSET,
    precision: Any = _UNSET,
    compile_model: Any = _UNSET,
    seed: Any = _UNSET,
    ignore_existing: Any = _UNSET,
    skip_sampling: Any = _UNSET,
    skip_add_hydrogen: Any = _UNSET,
    keep_intermediate_files: Any = _UNSET,
    chain_break_cutoff: Any = _UNSET,
    refinement: Any = _UNSET,
    minimization: Any = _UNSET,
    custom_model: Any = _UNSET,
) -> BackmapConfig:
    params = locals()
    overrides: dict[str, Any] = {
        k: v
        for k, v in params.items()
        if k not in ("config", "refinement", "minimization") and v is not _UNSET
    }
    if refinement is not _UNSET:
        overrides["refinement"] = refinement if refinement is not None else RefinementConfig()
    if minimization is not _UNSET:
        overrides["minimization"] = (
            minimization if minimization is not None else MinimizationConfig()
        )
    if config is None:
        return BackmapConfig(**overrides)
    return replace(config, **overrides) if overrides else config


__all__ = [
    "BackmapConfig",
    "CustomModelConfig",
    "MODEL_CONFIGS",
    "MinimizationConfig",
    "RefinementConfig",
    "SUPPORTED_STRUCTURE_EXTENSIONS",
    "SUPPORTED_TRAJECTORY_EXTENSIONS",
    "VALID_FORCE_FIELDS",
    "VALID_MINIMIZATION_DEVICES",
    "VALID_PRECISIONS",
    "VALID_SOLVENTS",
    "is_non_negative_int",
    "is_non_negative_number",
    "is_positive_int",
    "is_positive_number",
    "parse_ca_restraint",
    "resolve_torch_device",
    "structure_format_from_path",
    "validate_input_path",
    "validate_output_path",
    "validate_report_path",
    "validate_seed",
    "validate_writable_file_path",
]
