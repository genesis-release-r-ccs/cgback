"""Validated configuration dataclasses and path/device helpers for CGBack."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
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


def is_positive_int(value: Any) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool) and int(value) > 0


def is_non_negative_int(value: Any) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool) and int(value) >= 0


def is_positive_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float, np.number))
        and not isinstance(value, bool)
        and bool(np.isfinite(float(value)))
        and float(value) > 0.0
    )


def is_non_negative_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float, np.number))
        and not isinstance(value, bool)
        and bool(np.isfinite(float(value)))
        and float(value) >= 0.0
    )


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


def validate_input_path(input_path: str | Path) -> Path:
    if input_path is None or str(input_path).strip() == "":
        raise InputFormatError(
            f"Unsupported input file format: {input_path!r}. Expected '.pdb', '.cif', '.pdb.gz', or '.cif.gz'."
        )
    path = Path(input_path)
    if structure_format_from_path(path) is None:
        raise InputFormatError(
            f"Unsupported input file format: '{path}'. Expected '.pdb', '.cif', '.pdb.gz', or '.cif.gz'."
        )
    return path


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
    if output_path is None or str(output_path).strip() == "":
        raise OutputFormatError(
            f"Unsupported output file format: {output_path!r}. Expected '.pdb', '.cif', '.pdb.gz', or '.cif.gz'."
        )
    raw_str = str(output_path).strip()
    path = Path(output_path)
    if structure_format_from_path(path) is None:
        raise OutputFormatError(
            f"Unsupported output file format: '{path}'. Expected '.pdb', '.cif', '.pdb.gz', or '.cif.gz'."
        )
    if raw_str.endswith(("/", os.sep)):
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
    if isinstance(value, bool):
        raise ConfigurationError(
            f"ca_restraint must be 'frozen', 'free', or a non-negative number, got {value!r}."
        )
    if isinstance(value, str):
        norm = value.strip().lower()
        if norm in {"frozen", "freeze", "pin", "pinned", "inf", "+inf", "infinity", "+infinity"}:
            return "frozen"
        if norm in {"free", "none", "off"}:
            return "free"
        try:
            num = float(norm)
        except ValueError as exc:
            raise ConfigurationError(
                f"ca_restraint must be 'frozen', 'free', or a non-negative number, got {value!r}."
            ) from exc
        if math.isinf(num) and num > 0.0:
            return "frozen"
        if not math.isfinite(num) or num < 0.0:
            raise ConfigurationError(
                f"ca_restraint must be non-negative and finite (or +inf/'frozen'), got {value!r}."
            )
        return "free" if num == 0.0 else float(num)
    if isinstance(value, (int, float, np.number)):
        num = float(value)
        if math.isinf(num) and num > 0.0:
            return "frozen"
        if not math.isfinite(num) or num < 0.0:
            raise ConfigurationError(
                f"ca_restraint must be non-negative and finite (or +inf/'frozen'), got {value!r}."
            )
        return "free" if num == 0.0 else num
    raise ConfigurationError(
        f"ca_restraint must be 'frozen', 'free', or a non-negative number, got {value!r}."
    )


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
        object.__setattr__(self, "checkpoint_path", Path(self.checkpoint_path))
        if not is_positive_int(self.num_timesteps):
            raise ConfigurationError(
                f"custom_model.num_timesteps must be a positive integer, got {self.num_timesteps!r}."
            )
        if not is_positive_int(self.num_layers):
            raise ConfigurationError(
                f"custom_model.num_layers must be a positive integer, got {self.num_layers!r}."
            )
        if not is_positive_int(self.dim_hidden):
            raise ConfigurationError(
                f"custom_model.dim_hidden must be a positive integer, got {self.dim_hidden!r}."
            )
        if not is_positive_number(self.cutoff):
            raise ConfigurationError(
                f"custom_model.cutoff must be a positive number, got {self.cutoff!r}."
            )
        object.__setattr__(self, "num_timesteps", int(self.num_timesteps))
        object.__setattr__(self, "num_layers", int(self.num_layers))
        object.__setattr__(self, "dim_hidden", int(self.dim_hidden))
        object.__setattr__(self, "cutoff", float(self.cutoff))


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
        if not is_non_negative_int(self.max_iterations):
            raise ConfigurationError(
                f"refinement.max_iterations must be >= 0, got {self.max_iterations!r}."
            )
        if not is_non_negative_number(self.guidance_strength):
            raise ConfigurationError(
                f"refinement.guidance_strength must be >= 0, got {self.guidance_strength!r}."
            )
        object.__setattr__(self, "max_iterations", int(self.max_iterations))
        object.__setattr__(self, "guidance_strength", float(self.guidance_strength))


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
        if not isinstance(self.device, str) or self.device.lower() not in VALID_MINIMIZATION_DEVICES:
            raise ConfigurationError(
                f"Unsupported minimization.device '{self.device}'. "
                f"Expected one of {sorted(VALID_MINIMIZATION_DEVICES)}."
            )
        if not isinstance(self.force_field, str) or self.force_field.lower() not in VALID_FORCE_FIELDS:
            raise ConfigurationError(
                f"Unsupported minimization.force_field '{self.force_field}'. "
                f"Expected one of {sorted(VALID_FORCE_FIELDS)}."
            )
        if not isinstance(self.solvent, str) or self.solvent.lower() not in VALID_SOLVENTS:
            raise ConfigurationError(
                f"Unsupported minimization.solvent '{self.solvent}'. "
                f"Expected one of {sorted(VALID_SOLVENTS)}."
            )
        if not is_positive_number(self.cutoff):
            raise ConfigurationError(
                f"minimization.cutoff must be a positive number, got {self.cutoff!r}."
            )
        if not is_positive_number(self.tolerance):
            raise ConfigurationError(
                f"minimization.tolerance must be a positive number, got {self.tolerance!r}."
            )
        if not is_non_negative_int(self.max_iterations):
            raise ConfigurationError(
                f"minimization.max_iterations must be >= 0, got {self.max_iterations!r}."
            )
        if not is_non_negative_int(self.log_interval):
            raise ConfigurationError(
                f"minimization.log_interval must be >= 0, got {self.log_interval!r}."
            )
        parsed_ca = parse_ca_restraint(self.ca_restraint)
        object.__setattr__(self, "device", self.device.lower())
        object.__setattr__(self, "force_field", self.force_field.lower())
        object.__setattr__(self, "solvent", self.solvent.lower())
        object.__setattr__(self, "cutoff", float(self.cutoff))
        object.__setattr__(self, "tolerance", float(self.tolerance))
        object.__setattr__(self, "max_iterations", int(self.max_iterations))
        object.__setattr__(self, "log_interval", int(self.log_interval))
        object.__setattr__(self, "ca_restraint", parsed_ca)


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
        if self.num_timesteps is not None and not is_positive_int(self.num_timesteps):
            raise ConfigurationError(
                f"num_timesteps must be a positive integer, got {self.num_timesteps!r}."
            )
        if not is_positive_int(self.batch_size):
            raise ConfigurationError(
                f"batch_size must be a positive integer, got {self.batch_size!r}."
            )
        if self.max_edges is not None and not is_positive_int(self.max_edges):
            raise ConfigurationError(
                f"max_edges must be a positive integer, got {self.max_edges!r}."
            )
        if not isinstance(self.precision, str) or self.precision.lower() not in VALID_PRECISIONS:
            raise ConfigurationError(
                f"Unsupported precision '{self.precision}'. Expected one of {sorted(VALID_PRECISIONS)}."
            )
        if self.seed is not None:
            if isinstance(self.seed, bool) or not isinstance(self.seed, (int, np.integer)):
                raise ConfigurationError(f"seed must be an integer or None, got {self.seed!r}.")
            seed_int = int(self.seed)
            if not (-(2**63) <= seed_int < 2**64):
                raise ConfigurationError(
                    f"seed must be in [-2**63, 2**64 - 1], got {self.seed!r}."
                )
        if not is_non_negative_number(self.chain_break_cutoff):
            raise ConfigurationError(
                f"chain_break_cutoff must be >= 0, got {self.chain_break_cutoff!r}."
            )
        if (self.model == "C" or self.refinement.model == "C") and self.custom_model is None:
            raise ConfigurationError("Model 'C' requires a valid CustomModelConfig.")

        resolved_dev = resolve_torch_device(self.device)
        object.__setattr__(self, "device", resolved_dev)
        object.__setattr__(self, "batch_size", int(self.batch_size))
        object.__setattr__(
            self, "num_timesteps", int(self.num_timesteps) if self.num_timesteps is not None else None
        )
        object.__setattr__(
            self, "max_edges", int(self.max_edges) if self.max_edges is not None else None
        )
        object.__setattr__(self, "precision", self.precision.lower())
        object.__setattr__(self, "seed", int(self.seed) if self.seed is not None else None)
        object.__setattr__(self, "chain_break_cutoff", float(self.chain_break_cutoff))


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
    "validate_writable_file_path",
]
