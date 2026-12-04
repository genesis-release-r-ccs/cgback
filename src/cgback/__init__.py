import importlib.metadata as metadata
import logging
from pathlib import Path

import torch

from cgback.backmapper import (
    Backmapper,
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
    UnsupportedFormatError,
    validate_input_path,
    validate_output_path,
)
from cgback.parser import (
    system_from_cif_path,
    system_from_pdb_path,
    write_cif_from_system,
    write_pdb_from_system,
)
from cgback.system import System

try:
    __version__ = metadata.version("cgback")
except metadata.PackageNotFoundError:
    __version__ = "0.0.0+unknown"

__all__ = [
    "Backmapper",
    "CGBackError",
    "CheckpointLoadError",
    "CheckpointNotFoundError",
    "ConfigurationError",
    "DeviceError",
    "EnergyMinimizationError",
    "InputFileError",
    "InputFormatError",
    "MinimizationError",
    "ModelLoadError",
    "OutputFormatError",
    "System",
    "UnsupportedFormatError",
    "__version__",
    "backmap",
    "load",
    "write",
]


def load(path: str | Path, *, logger: logging.Logger | None = None) -> System:
    """Load a coarse-grained or all-atom protein structure from a PDB or mmCIF file."""
    in_path = validate_input_path(path)
    try:
        if in_path.suffix.lower() == ".pdb":
            system = system_from_pdb_path(in_path, logger=logger)
        else:
            system = system_from_cif_path(in_path, logger=logger)
    except FileNotFoundError as exc:
        raise InputFileError(f"No such file or directory: '{in_path}'") from exc

    if len(system) == 0:
        raise InputFileError(f"Input file contains no valid residues: '{in_path}'")
    return system


def write(system: System, path: str | Path) -> Path:
    """Write a System to a PDB or mmCIF file."""
    out_path = validate_output_path(path)
    if out_path.suffix.lower() == ".pdb":
        write_pdb_from_system(out_path, system)
    else:
        write_cif_from_system(out_path, system)
    return out_path


def backmap(
    system_or_path: System | str | Path,
    output_path: str | Path | None = None,
    *,
    model: str = "M",
    num_timesteps: int | None = None,
    device: str | torch.device | None = "cpu",
    batch: int = 1024,
    batch_size: int | None = None,
    seed: int | None = 42,
    inplace: bool = False,
    keep: bool = False,
    keep_intermediate_files: bool | None = None,
    energy_minimization: bool = False,
    ignore_existing: bool = False,
    verbose: bool = False,
    debug: bool = False,
    fix_structure: bool = True,
    fix_structure_model: str = "M",
    fix_structure_max_iterations: int = 1000,
    energy_minimization_device: str = "auto",
    energy_minimization_cutoff: float = 30.0,
    energy_minimization_tolerance: float = 10.0,
    energy_minimization_max_iterations: int = 0,
    energy_minimization_log_interval: int = 50,
    energy_minimization_ignore_existing: bool = False,
    skip_sampling: bool = False,
    skip_add_hydrogen: bool = False,
    skip_fix_structure: bool = False,
    skip_fix_structure_clashes: bool = False,
    custom_model_checkpoint_path: str | Path | None = None,
    custom_model_num_timesteps: int | None = None,
    custom_model_num_layers: int | None = None,
    custom_model_dim_hidden: int | None = None,
    custom_model_cutoff: float | None = None,
    logger: logging.Logger | None = None,
) -> System:
    """Backmap a System or structure file (.pdb/.cif) to an all-atom System."""
    if output_path is not None:
        validate_output_path(output_path)

    if isinstance(system_or_path, (str, Path)):
        system = load(system_or_path, logger=logger)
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

    engine = Backmapper(
        model=model,
        num_timesteps=num_timesteps,
        device=device,
        batch=batch,
        batch_size=batch_size,
        seed=seed,
        keep=keep,
        keep_intermediate_files=keep_intermediate_files,
        energy_minimization=energy_minimization,
        ignore_existing=ignore_existing,
        verbose=verbose,
        debug=debug,
        fix_structure=fix_structure,
        fix_structure_model=fix_structure_model,
        fix_structure_max_iterations=fix_structure_max_iterations,
        energy_minimization_device=energy_minimization_device,
        energy_minimization_cutoff=energy_minimization_cutoff,
        energy_minimization_tolerance=energy_minimization_tolerance,
        energy_minimization_max_iterations=energy_minimization_max_iterations,
        energy_minimization_log_interval=energy_minimization_log_interval,
        energy_minimization_ignore_existing=energy_minimization_ignore_existing,
        skip_sampling=skip_sampling,
        skip_add_hydrogen=skip_add_hydrogen,
        skip_fix_structure=skip_fix_structure,
        skip_fix_structure_clashes=skip_fix_structure_clashes,
        custom_model_checkpoint_path=custom_model_checkpoint_path,
        custom_model_num_timesteps=custom_model_num_timesteps,
        custom_model_num_layers=custom_model_num_layers,
        custom_model_dim_hidden=custom_model_dim_hidden,
        custom_model_cutoff=custom_model_cutoff,
        logger=logger,
    )
    return engine.backmap(system, inplace=effective_inplace, output_path=output_path)
