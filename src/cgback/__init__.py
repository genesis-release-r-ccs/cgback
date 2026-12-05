"""CGBack: Diffusion-based coarse-grained to all-atom protein backmapping."""

from __future__ import annotations

import importlib.metadata as metadata
import logging
from collections.abc import Sequence
from pathlib import Path

import torch

from cgback.backmapper import Backmapper
from cgback.config import (
    BackmapConfig,
    CustomModelConfig,
    MinimizationConfig,
    RefinementConfig,
    structure_format_from_path,
    validate_input_path,
    validate_output_path,
)
from cgback.exceptions import (
    CGBackError,
    CheckpointLoadError,
    CheckpointNotFoundError,
    ConfigurationError,
    DeviceError,
    EnergyMinimizationError,
    InputFileError,
    InputFormatError,
    MinimizationError,
    ModelLoadError,
    OutputFormatError,
    RefinementError,
    UnsupportedFormatError,
)
from cgback.parser import (
    system_from_cif_path,
    system_from_pdb_path,
    systems_from_cif_path,
    systems_from_pdb_path,
    write_cif_from_system,
    write_cif_models,
    write_pdb_from_system,
    write_pdb_models,
)
from cgback.refinement import BackmapReport, QualityReport, check_quality
from cgback.system import HetatmRecord, System

# Library-safe logging: never emit output unless configured by the caller or CLI
logging.getLogger("cgback").addHandler(logging.NullHandler())

try:
    __version__ = metadata.version("cgback")
except metadata.PackageNotFoundError:
    __version__ = "0.0.0+unknown"

__all__ = [
    "BackmapConfig",
    "BackmapReport",
    "Backmapper",
    "CGBackError",
    "CheckpointLoadError",
    "CheckpointNotFoundError",
    "ConfigurationError",
    "CustomModelConfig",
    "DeviceError",
    "EnergyMinimizationError",
    "HetatmRecord",
    "InputFileError",
    "InputFormatError",
    "MinimizationConfig",
    "MinimizationError",
    "ModelLoadError",
    "OutputFormatError",
    "QualityReport",
    "RefinementConfig",
    "RefinementError",
    "System",
    "UnsupportedFormatError",
    "__version__",
    "backmap",
    "backmap_trajectory",
    "check_quality",
    "load",
    "load_models",
    "write",
    "write_models",
]


def load(
    path: str | Path,
    *,
    chain_break_cutoff: float = 4.5,
    logger: logging.Logger | None = None,
) -> System:
    """Load a coarse-grained or all-atom protein structure from PDB/mmCIF (optionally .gz)."""
    in_path = validate_input_path(path)
    fmt = structure_format_from_path(in_path)
    try:
        if fmt == "pdb":
            system = system_from_pdb_path(
                in_path, logger=logger, chain_break_cutoff=chain_break_cutoff
            )
        else:
            system = system_from_cif_path(
                in_path, logger=logger, chain_break_cutoff=chain_break_cutoff
            )
    except FileNotFoundError as exc:
        raise InputFileError(f"No such file or directory: '{in_path}'") from exc

    if len(system) == 0:
        raise InputFileError(f"Input file contains no valid residues: '{in_path}'")
    return system


def load_models(
    path: str | Path,
    *,
    chain_break_cutoff: float = 4.5,
    logger: logging.Logger | None = None,
) -> list[System]:
    """Load all MODEL frames from a PDB/mmCIF (or .gz) file."""
    in_path = validate_input_path(path)
    fmt = structure_format_from_path(in_path)
    try:
        if fmt == "pdb":
            models = systems_from_pdb_path(
                in_path, logger=logger, all_models=True, chain_break_cutoff=chain_break_cutoff
            )
        else:
            models = systems_from_cif_path(
                in_path, logger=logger, all_models=True, chain_break_cutoff=chain_break_cutoff
            )
    except FileNotFoundError as exc:
        raise InputFileError(f"No such file or directory: '{in_path}'") from exc

    if not models or len(models[0]) == 0:
        raise InputFileError(f"Input file contains no valid residues: '{in_path}'")
    return models


def write(system: System, path: str | Path) -> Path:
    """Write a System to a PDB or mmCIF file (supports .gz)."""
    out_path = validate_output_path(path)
    fmt = structure_format_from_path(out_path)
    if fmt == "pdb":
        write_pdb_from_system(out_path, system)
    else:
        write_cif_from_system(out_path, system)
    return out_path


def write_models(systems: Sequence[System], path: str | Path) -> Path:
    """Write one or more System frames as a multi-MODEL PDB or mmCIF file."""
    out_path = validate_output_path(path)
    fmt = structure_format_from_path(out_path)
    if fmt == "pdb":
        write_pdb_models(out_path, systems)
    else:
        write_cif_models(out_path, systems)
    return out_path


def backmap(
    system_or_path: System | str | Path,
    output_path: str | Path | None = None,
    *,
    config: BackmapConfig | None = None,
    model: str = "M",
    num_timesteps: int | None = None,
    device: str | torch.device = "cpu",
    batch_size: int = 1024,
    max_edges: int | None = None,
    precision: str = "fp32",
    compile_model: bool = False,
    seed: int | None = 42,
    inplace: bool = False,
    ignore_existing: bool = False,
    skip_sampling: bool = False,
    skip_add_hydrogen: bool = False,
    keep_intermediate_files: bool = False,
    chain_break_cutoff: float = 4.5,
    refinement: RefinementConfig | None = None,
    minimization: MinimizationConfig | None = None,
    custom_model: CustomModelConfig | None = None,
    logger: logging.Logger | None = None,
) -> System:
    """Backmap a System or structure file (.pdb/.cif/.gz) into an all-atom System."""
    if output_path is not None:
        validate_output_path(output_path)

    cfg = config
    if cfg is None:
        cfg = BackmapConfig(
            model=model,
            num_timesteps=num_timesteps,
            device=device,
            batch_size=batch_size,
            max_edges=max_edges,
            precision=precision,
            compile_model=compile_model,
            seed=seed,
            ignore_existing=ignore_existing,
            skip_sampling=skip_sampling,
            skip_add_hydrogen=skip_add_hydrogen,
            keep_intermediate_files=keep_intermediate_files,
            chain_break_cutoff=chain_break_cutoff,
            refinement=refinement if refinement is not None else RefinementConfig(),
            minimization=minimization if minimization is not None else MinimizationConfig(),
            custom_model=custom_model,
        )

    if isinstance(system_or_path, (str, Path)):
        system = load(system_or_path, chain_break_cutoff=cfg.chain_break_cutoff, logger=logger)
        effective_inplace = True
    elif isinstance(system_or_path, System):
        if len(system_or_path) == 0:
            raise ConfigurationError("Input system contains no residues.")
        system = system_or_path
        effective_inplace = inplace
    else:
        raise TypeError(
            f"Expected a System or path to a PDB/CIF file, got {type(system_or_path).__name__}."
        )

    engine = Backmapper(config=cfg, logger=logger)
    return engine.backmap(system, inplace=effective_inplace, output_path=output_path)


def backmap_trajectory(
    topology_path: str | Path,
    output_path: str | Path,
    *,
    trajectory_path: str | Path | None = None,
    config: BackmapConfig | None = None,
    model: str = "M",
    num_timesteps: int | None = None,
    device: str | torch.device = "cpu",
    batch_size: int = 1024,
    max_edges: int | None = None,
    precision: str = "fp32",
    compile_model: bool = False,
    seed: int | None = 42,
    ignore_existing: bool = False,
    skip_sampling: bool = False,
    skip_add_hydrogen: bool = False,
    chain_break_cutoff: float = 4.5,
    start: int = 0,
    stop: int | None = None,
    stride: int = 1,
    temporal_coherence: bool = False,
    warm_start_step: int = 8,
    refinement: RefinementConfig | None = None,
    minimization: MinimizationConfig | None = None,
    custom_model: CustomModelConfig | None = None,
    logger: logging.Logger | None = None,
) -> tuple[list[System], BackmapReport]:
    """Backmap a multi-MODEL PDB/mmCIF or MD trajectory (.xtc/.dcd/.trr/.nc)."""
    cfg = config
    if cfg is None:
        cfg = BackmapConfig(
            model=model,
            num_timesteps=num_timesteps,
            device=device,
            batch_size=batch_size,
            max_edges=max_edges,
            precision=precision,
            compile_model=compile_model,
            seed=seed,
            ignore_existing=ignore_existing,
            skip_sampling=skip_sampling,
            skip_add_hydrogen=skip_add_hydrogen,
            chain_break_cutoff=chain_break_cutoff,
            refinement=refinement if refinement is not None else RefinementConfig(),
            minimization=minimization if minimization is not None else MinimizationConfig(),
            custom_model=custom_model,
        )
    engine = Backmapper(config=cfg, logger=logger)
    return engine.backmap_trajectory(
        topology_path,
        output_path,
        trajectory_path=trajectory_path,
        start=start,
        stop=stop,
        stride=stride,
        temporal_coherence=temporal_coherence,
        warm_start_step=warm_start_step,
    )
