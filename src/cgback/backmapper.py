import collections
import gc
import getpass
import importlib.metadata as metadata
import importlib.resources as resources
import importlib.util
import logging
import pathlib
import pickle
import random
import socket
import sys
import time
from collections.abc import Sequence
from datetime import datetime
from typing import Any

import numpy as np
import torch
from scipy.spatial import cKDTree
from torch.utils.data import DataLoader

from cgback.clash import (
    build_clash_neighbor_list,
    build_hetatm_tree,
    find_clashes,
    update_clashes,
)
from cgback.dataloader import collate_fn
from cgback.dataset import ProteinDataset
from cgback.diffuser import Diffuser
from cgback.hydrogen import (
    calculate_num_chiral_centers,
    find_incorrect_chiral_centers,
    update_hydrogen_coordinates,
)
from cgback.minimization import MinimizationError as _BaseMinimizationError
from cgback.minimization import minimize_energy
from cgback.parser import (
    BACKBONE_ATOM_TYPE_ENCODER,
    RESIDUE_TYPE_DECODER,
    make_intermediate_path,
    system_from_cif_path,
    system_from_pdb_path,
    write_cif_from_system,
    write_pdb_from_system,
)
from cgback.penetration import (
    RingDescriptor,
    build_ring_neighbor_list,
    find_penetrations,
    find_residues_with_rings,
    initialize_ring_descriptors,
    update_penetrations,
    update_ring_descriptors,
)
from cgback.system import System


class CGBackError(Exception):
    """Base exception for all CGBack errors."""


class ConfigurationError(CGBackError, ValueError):
    """Invalid configuration, model selection, device, or custom model parameters."""


class UnsupportedFormatError(CGBackError, ValueError):
    """Unsupported input or output structure file format."""


class InputFormatError(UnsupportedFormatError):
    """Unsupported input structure file format."""


class OutputFormatError(UnsupportedFormatError):
    """Unsupported output structure file format."""


class InputFileError(CGBackError, FileNotFoundError):
    """Missing, unreadable, or empty input structure file."""


class ModelLoadError(CGBackError, RuntimeError):
    """Failed to load checkpoint or initialize model on target device."""


CheckpointLoadError = ModelLoadError


class CheckpointNotFoundError(ModelLoadError, FileNotFoundError):
    """Checkpoint file was not found on disk."""


class DeviceError(ModelLoadError):
    """Requested PyTorch device is invalid or unavailable."""


class EnergyMinimizationError(CGBackError, _BaseMinimizationError):
    """OpenMM minimization is unavailable or failed."""


MinimizationError = EnergyMinimizationError

_SUPPORTED_EXTENSIONS = frozenset({".pdb", ".cif"})
_MODEL_CONFIGS: dict[str, tuple[int, int, int, float]] = {
    "S": (20, 2, 128, 8.0),
    "M": (20, 3, 128, 8.0),
    "L": (20, 4, 128, 8.0),
}
_CA_SLOT = BACKBONE_ATOM_TYPE_ENCODER["CA"]
_NUM_NODE_FEATURES = 60


def _get_package_version() -> str:
    try:
        return metadata.version(__package__ or "cgback")
    except metadata.PackageNotFoundError:
        return "0.0.0+unknown"


def is_openmm_available() -> bool:
    if "openmm" in sys.modules:
        return sys.modules["openmm"] is not None
    try:
        return importlib.util.find_spec("openmm") is not None
    except (ModuleNotFoundError, ValueError):
        return False


_INITIAL_OPENMM_ENABLED = is_openmm_available()
openmm_enabled = _INITIAL_OPENMM_ENABLED


def _resolve_openmm_enabled() -> bool:
    if openmm_enabled != _INITIAL_OPENMM_ENABLED:
        return bool(openmm_enabled)
    return is_openmm_available()


def validate_input_path(input_path: str | pathlib.Path) -> pathlib.Path:
    if input_path is None or str(input_path).strip() == "":
        raise InputFormatError(
            f"Unsupported input file format: {input_path!r}. Expected '.pdb' or '.cif'."
        )
    path = pathlib.Path(input_path)
    if path.suffix.lower() not in _SUPPORTED_EXTENSIONS:
        raise InputFormatError(
            f"Unsupported input file format: '{path}'. Expected '.pdb' or '.cif'."
        )
    return path


def validate_output_path(output_path: str | pathlib.Path) -> pathlib.Path:
    if output_path is None or str(output_path).strip() == "":
        raise OutputFormatError(
            f"Unsupported output file format: {output_path!r}. Expected '.pdb' or '.cif'."
        )
    path = pathlib.Path(output_path)
    if path.suffix.lower() not in _SUPPORTED_EXTENSIONS:
        raise OutputFormatError(
            f"Unsupported output file format: '{path}'. Expected '.pdb' or '.cif'."
        )
    return path


def _is_positive_int(value: Any) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool) and int(value) > 0


def _is_non_negative_int(value: Any) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool) and int(value) >= 0


def _is_positive_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float, np.number))
        and not isinstance(value, bool)
        and np.isfinite(float(value))
        and float(value) > 0.0
    )


class Backmapper:
    def __init__(
        self,
        model: str | Any = "M",
        *,
        num_timesteps: int | None = None,
        device: str | torch.device | None = "cpu",
        batch: int = 1024,
        batch_size: int | None = None,
        seed: int | None = 42,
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
        custom_model_checkpoint_path: str | pathlib.Path | None = None,
        custom_model_num_timesteps: int | None = None,
        custom_model_num_layers: int | None = None,
        custom_model_dim_hidden: int | None = None,
        custom_model_cutoff: float | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self._legacy_input: str | pathlib.Path | None = None
        self._legacy_output: str | pathlib.Path | None = None

        if not isinstance(model, str) and hasattr(model, "model"):
            args = model
            model = getattr(args, "model")
            num_timesteps = getattr(args, "num_timesteps", num_timesteps)
            device = getattr(args, "device", device)
            batch = getattr(args, "batch", batch)
            seed = getattr(args, "seed", seed)
            keep = getattr(args, "keep", keep)
            energy_minimization = getattr(args, "energy_minimization", energy_minimization)
            ignore_existing = getattr(args, "ignore_existing", ignore_existing)
            verbose = getattr(args, "verbose", verbose)
            debug = getattr(args, "debug", debug)
            fix_structure_model = getattr(args, "fix_structure_model", fix_structure_model)
            fix_structure_max_iterations = getattr(
                args, "fix_structure_max_iterations", fix_structure_max_iterations
            )
            energy_minimization_device = getattr(
                args, "energy_minimization_device", energy_minimization_device
            )
            energy_minimization_cutoff = getattr(
                args, "energy_minimization_cutoff", energy_minimization_cutoff
            )
            energy_minimization_tolerance = getattr(
                args, "energy_minimization_tolerance", energy_minimization_tolerance
            )
            energy_minimization_max_iterations = getattr(
                args, "energy_minimization_max_iterations", energy_minimization_max_iterations
            )
            energy_minimization_log_interval = getattr(
                args, "energy_minimization_log_interval", energy_minimization_log_interval
            )
            energy_minimization_ignore_existing = getattr(
                args,
                "energy_minimization_ignore_existing",
                energy_minimization_ignore_existing,
            )
            skip_sampling = getattr(args, "skip_sampling", skip_sampling)
            skip_add_hydrogen = getattr(args, "skip_add_hydrogen", skip_add_hydrogen)
            skip_fix_structure = getattr(args, "skip_fix_structure", skip_fix_structure)
            skip_fix_structure_clashes = getattr(
                args, "skip_fix_structure_clashes", skip_fix_structure_clashes
            )
            custom_model_checkpoint_path = getattr(
                args, "custom_model_checkpoint_path", custom_model_checkpoint_path
            )
            custom_model_num_timesteps = getattr(
                args, "custom_model_num_timesteps", custom_model_num_timesteps
            )
            custom_model_num_layers = getattr(
                args, "custom_model_num_layers", custom_model_num_layers
            )
            custom_model_dim_hidden = getattr(
                args, "custom_model_dim_hidden", custom_model_dim_hidden
            )
            custom_model_cutoff = getattr(args, "custom_model_cutoff", custom_model_cutoff)
            self._legacy_input = getattr(args, "INPUT", None)
            self._legacy_output = getattr(args, "output", None)
            if self._legacy_output is not None:
                validate_output_path(self._legacy_output)

        resolved_batch = batch_size if batch_size is not None else batch
        resolved_keep = bool(keep_intermediate_files) if keep_intermediate_files is not None else bool(keep)
        resolved_skip_fix = bool(skip_fix_structure) or (not bool(fix_structure))

        # Up-front configuration validation (before loading weights)
        if not isinstance(model, str) or model not in {"S", "M", "L", "C"}:
            raise ConfigurationError(
                f"Unsupported model '{model}'. Expected one of 'S', 'M', 'L', or 'C'."
            )
        if not isinstance(fix_structure_model, str) or fix_structure_model not in _MODEL_CONFIGS:
            raise ConfigurationError(
                f"Unsupported fix_structure_model '{fix_structure_model}'. Expected one of 'S', 'M', or 'L'."
            )
        if not _is_positive_int(resolved_batch):
            raise ConfigurationError(
                f"Batch size must be a positive integer, got {resolved_batch!r}."
            )
        if not _is_non_negative_int(fix_structure_max_iterations):
            raise ConfigurationError(
                f"fix_structure_max_iterations must be >= 0, got {fix_structure_max_iterations!r}."
            )
        if num_timesteps is not None and not _is_positive_int(num_timesteps):
            raise ConfigurationError(
                f"Number of timesteps must be a positive integer, got {num_timesteps!r}."
            )

        if model == "C":
            missing_or_invalid: list[str] = []
            if custom_model_checkpoint_path is None or str(custom_model_checkpoint_path).strip() == "":
                missing_or_invalid.append("custom_model_checkpoint_path")
            if not _is_positive_int(custom_model_num_timesteps):
                missing_or_invalid.append("custom_model_num_timesteps")
            if not _is_positive_int(custom_model_num_layers):
                missing_or_invalid.append("custom_model_num_layers")
            if not _is_positive_int(custom_model_dim_hidden):
                missing_or_invalid.append("custom_model_dim_hidden")
            if not _is_positive_number(custom_model_cutoff):
                missing_or_invalid.append("custom_model_cutoff")
            if missing_or_invalid:
                raise ConfigurationError(
                    "Model 'C' requires valid positive custom model parameters: "
                    + ", ".join(missing_or_invalid)
                )

        try:
            resolved_device = torch.device(device or "cpu")
        except (RuntimeError, ValueError, TypeError) as exc:
            raise ConfigurationError(f"Invalid device '{device}': {exc}") from exc

        # Store validated configuration
        self.model_name = model
        self.requested_num_timesteps = int(num_timesteps) if num_timesteps is not None else None
        self.device = resolved_device
        self.batch = int(resolved_batch)
        self.seed = seed
        self.keep = resolved_keep
        self.energy_minimization_enabled = bool(energy_minimization)
        self.ignore_existing = bool(ignore_existing)
        self.verbose = bool(verbose)
        self.debug = bool(debug)
        self.fix_structure_model = fix_structure_model
        self.fix_structure_max_iterations = int(fix_structure_max_iterations)
        self.energy_minimization_device = energy_minimization_device
        self.energy_minimization_cutoff = float(energy_minimization_cutoff)
        self.energy_minimization_tolerance = float(energy_minimization_tolerance)
        self.energy_minimization_max_iterations = int(energy_minimization_max_iterations)
        self.energy_minimization_log_interval = int(energy_minimization_log_interval)
        self.energy_minimization_ignore_existing = bool(energy_minimization_ignore_existing)
        self.skip_sampling = bool(skip_sampling)
        self.skip_add_hydrogen = bool(skip_add_hydrogen)
        self.skip_fix_structure = resolved_skip_fix
        self.skip_fix_structure_clashes = bool(skip_fix_structure_clashes)

        self.custom_model_checkpoint_path = (
            pathlib.Path(custom_model_checkpoint_path)
            if custom_model_checkpoint_path is not None
            else None
        )
        self.custom_model_num_timesteps = (
            int(custom_model_num_timesteps) if custom_model_num_timesteps is not None else None
        )
        self.custom_model_num_layers = (
            int(custom_model_num_layers) if custom_model_num_layers is not None else None
        )
        self.custom_model_dim_hidden = (
            int(custom_model_dim_hidden) if custom_model_dim_hidden is not None else None
        )
        self.custom_model_cutoff = (
            float(custom_model_cutoff) if custom_model_cutoff is not None else None
        )

        # Setup logger
        self.logger: logging.Logger
        self.console_handler: logging.Handler | None = None
        self.logger_formatter: logging.Formatter | None = None
        self.setup_logger(logger=logger)

        self.log_run_info()

        # Setup RNGs if seed provided
        if self.seed is not None:
            self.setup_rng_seed(self.seed)

        # Setup primary model (never store self.checkpoint)
        self.dim_hidden: int | None = None
        self.num_timesteps: int | None = None
        self.num_layers: int | None = None
        self.cutoff: float | None = None
        self.checkpoint_path: pathlib.Path | None = None
        self.model: Diffuser | None = None

        # Cached fix-structure model when fix_structure_model != model_name
        self._fix_model: Diffuser | None = None
        self._fix_model_name: str | None = None
        self._fix_cutoff: float | None = None

        self._load_primary_model()

        if self.requested_num_timesteps is not None:
            self.set_model_timesteps(self.requested_num_timesteps)

        # Initialize timer variables
        self.setup_time: float = 0.0
        self.sampling_time: float = 0.0
        self.add_hydrogen_time: float = 0.0
        self.fix_structure_time: float = 0.0
        self.write_time: float = 0.0
        self.minimization_time: float = 0.0

    def log_run_info(self) -> None:
        self.logger.info(f"cgback {_get_package_version()}")
        self.logger.info(f"User: {getpass.getuser()}@{socket.gethostname()}")
        self.logger.info(f"Time: {datetime.now().strftime('%Y-%m-%d@%H:%M:%S')}")
        if self._legacy_input is not None:
            self.logger.info(f"Input: '{self._legacy_input}'")
        if self._legacy_output is not None:
            self.logger.info(f"Output: '{self._legacy_output}'")
        self.logger.info(f"Batch size: {self.batch}")
        self.logger.info(f"Seed: {self.seed}")
        self.logger.info(f"Ignore existing atoms: {self.ignore_existing}")
        if self.skip_sampling:
            self.logger.info(f"Skip sampling: {self.skip_sampling}")
        if self.skip_add_hydrogen:
            self.logger.info(f"Skip adding hydrogen atoms: {self.skip_add_hydrogen}")
        if self.skip_fix_structure:
            self.logger.info(f"Skip fixing structure artifacts: {self.skip_fix_structure}")

    def setup_logger(self, logger: logging.Logger | None = None) -> None:
        if logger is not None:
            self.logger = logger
            self.console_handler = None
            self.logger_formatter = None
            return

        self.logger = logging.getLogger(__name__)
        formatter = logging.Formatter(fmt="[{levelname}] {message}", style="{")
        managed = [h for h in self.logger.handlers if getattr(h, "_cgback_managed", False)]
        for extra in managed[1:]:
            self.logger.removeHandler(extra)

        handler: logging.Handler | None = managed[0] if managed else None
        if isinstance(handler, logging.StreamHandler):
            try:
                if getattr(handler.stream, "closed", False):
                    self.logger.removeHandler(handler)
                    handler = None
                else:
                    handler.setStream(sys.stdout)
            except ValueError:
                self.logger.removeHandler(handler)
                handler = None
        elif handler is not None:
            self.logger.removeHandler(handler)
            handler = None

        if handler is None:
            handler = logging.StreamHandler(sys.stdout)
            handler._cgback_managed = True  # type: ignore[attr-defined]
            self.logger.addHandler(handler)
        handler.setFormatter(formatter)
        self.console_handler = handler
        self.logger_formatter = formatter

        if self.debug:
            self.logger.setLevel("DEBUG")
        elif self.verbose:
            self.logger.setLevel("INFO")
        else:
            self.logger.setLevel("WARNING")

    def setup_rng_seed(self, seed: int | None = None) -> None:
        resolved_seed = self.seed if seed is None else seed
        if resolved_seed is None:
            return

        random.seed(resolved_seed)
        self.logger.debug(f"random seed set to {resolved_seed}")

        np.random.seed(resolved_seed)
        self.logger.debug(f"numpy seed set to {resolved_seed}")

        torch.manual_seed(resolved_seed)
        self.logger.debug(f"torch seed set to {resolved_seed}")

        if torch.cuda.is_available():
            torch.cuda.manual_seed(resolved_seed)
        self.logger.debug(f"cuda seed set to {resolved_seed}")

    def unload_model(self) -> None:
        if self.model is not None:
            del self.model
        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()

        self.num_timesteps = None
        self.num_layers = None
        self.cutoff = None
        self.checkpoint_path = None
        self.model = None
        self.logger.debug("Diffusion model unloaded")
        self.logger.info("Unloaded model")

    @staticmethod
    def _builtin_checkpoint_path(
        num_timesteps: int, num_layers: int, dim_hidden: int, cutoff: float
    ) -> pathlib.Path:
        filename = (
            f"protein-carbon-alpha-cutoff-{int(cutoff):03}"
            f"-steps-{num_timesteps:03}-layers-{num_layers:03}-hidden-{dim_hidden:03}.pt"
        )
        return pathlib.Path(str(resources.files(__package__).joinpath("checkpoints").joinpath(filename)))

    @staticmethod
    def _extract_state_dict(checkpoint: Any) -> collections.OrderedDict[str, torch.Tensor]:
        raw_state_dict: Any = None
        if isinstance(checkpoint, dict):
            if "model" in checkpoint and isinstance(checkpoint["model"], dict) and "state_dict" in checkpoint["model"]:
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

    def _fork_rng_context(self) -> Any:
        if self.device.type == "cuda" and torch.cuda.is_available():
            cuda_idx = (
                torch.cuda.current_device() if self.device.index is None else self.device.index
            )
            if 0 <= cuda_idx < torch.cuda.device_count():
                return torch.random.fork_rng(devices=[cuda_idx], device_type="cuda")
        elif (
            self.device.type == "mps"
            and hasattr(torch, "mps")
            and torch.mps.is_available()
        ):
            return torch.random.fork_rng(devices=[0], device_type="mps")
        return torch.random.fork_rng(devices=[])

    def _build_and_load_model(
        self,
        num_timesteps: int,
        num_layers: int,
        dim_hidden: int,
        cutoff: float,
        checkpoint_path: pathlib.Path,
        *,
        allow_legacy_fallback: bool,
    ) -> Diffuser:
        with self._fork_rng_context():
            model = Diffuser(num_timesteps, _NUM_NODE_FEATURES, dim_hidden, num_layers, "cosine")
            self.logger.debug("Diffuser model initialized")

            try:
                model = model.to(self.device)
                self.logger.info(f"Using device: {self.device}")
                self.logger.debug(f"model sent to device {self.device}")
            except (RuntimeError, AssertionError, ValueError) as exc:
                self.logger.error(f"Device '{self.device}' is not available")
                raise DeviceError(f"Device '{self.device}' is not available: {exc}") from exc

            if not checkpoint_path.is_file():
                self.logger.error(f"Checkpoint file not found: '{checkpoint_path}'")
                raise CheckpointNotFoundError(f"Checkpoint file not found: '{checkpoint_path}'")

            if not allow_legacy_fallback:
                try:
                    checkpoint = torch.load(
                        str(checkpoint_path), map_location=self.device, weights_only=True
                    )
                except FileNotFoundError as exc:
                    self.logger.error(f"Checkpoint file not found: '{checkpoint_path}'")
                    raise CheckpointNotFoundError(
                        f"Checkpoint file not found: '{checkpoint_path}'"
                    ) from exc
                except (pickle.UnpicklingError, RuntimeError, EOFError, ValueError, OSError) as exc:
                    self.logger.error(f"Failed to load checkpoint '{checkpoint_path}': {exc}")
                    raise ModelLoadError(
                        f"Failed to load checkpoint '{checkpoint_path}': {exc}"
                    ) from exc
            else:
                try:
                    checkpoint = torch.load(
                        str(checkpoint_path), map_location=self.device, weights_only=True
                    )
                except FileNotFoundError as exc:
                    self.logger.error(f"Checkpoint file not found: '{checkpoint_path}'")
                    raise CheckpointNotFoundError(
                        f"Checkpoint file not found: '{checkpoint_path}'"
                    ) from exc
                except (pickle.UnpicklingError, RuntimeError):
                    self.logger.warning(
                        "Loading custom checkpoint with weights_only=False (legacy format fallback); "
                        "only load checkpoints from trusted sources."
                    )
                    try:
                        checkpoint = torch.load(
                            str(checkpoint_path), map_location=self.device, weights_only=False
                        )
                    except FileNotFoundError as exc:
                        self.logger.error(f"Checkpoint file not found: '{checkpoint_path}'")
                        raise CheckpointNotFoundError(
                            f"Checkpoint file not found: '{checkpoint_path}'"
                        ) from exc
                    except Exception as fallback_exc:
                        self.logger.error(
                            f"Failed to load custom checkpoint '{checkpoint_path}': {fallback_exc}"
                        )
                        raise ModelLoadError(
                            f"Failed to load custom checkpoint '{checkpoint_path}': {fallback_exc}"
                        ) from fallback_exc
                except Exception as exc:
                    self.logger.error(f"Failed to load custom checkpoint '{checkpoint_path}': {exc}")
                    raise ModelLoadError(
                        f"Failed to load custom checkpoint '{checkpoint_path}': {exc}"
                    ) from exc

            self.logger.debug("checkpoint loaded")
            model_state_dict = self._extract_state_dict(checkpoint)
            self.logger.debug("checkpoint state dict reformatted")

            try:
                model.load_state_dict(model_state_dict)
                self.logger.debug("checkpoint state dict loaded")
            except RuntimeError as exc:
                self.logger.error("Model checkpoint is incompatible with the current version of CGBack")
                raise ModelLoadError(
                    f"Model checkpoint is incompatible with the current version of CGBack: {exc}"
                ) from exc

            model.eval()
            return model

    def _load_primary_model(self) -> None:
        if self.model_name == "C":
            assert self.custom_model_num_timesteps is not None
            assert self.custom_model_num_layers is not None
            assert self.custom_model_dim_hidden is not None
            assert self.custom_model_cutoff is not None
            assert self.custom_model_checkpoint_path is not None
            self.num_timesteps = self.custom_model_num_timesteps
            self.num_layers = self.custom_model_num_layers
            self.dim_hidden = self.custom_model_dim_hidden
            self.cutoff = self.custom_model_cutoff
            self.checkpoint_path = self.custom_model_checkpoint_path
            self.model = self._build_and_load_model(
                self.num_timesteps,
                self.num_layers,
                self.dim_hidden,
                self.cutoff,
                self.checkpoint_path,
                allow_legacy_fallback=True,
            )
            self.logger.info(f"Custom model checkpoint path: {self.checkpoint_path}")
            self.logger.info(f"Custom model number of time steps: {self.num_timesteps}")
            self.logger.info(f"Custom model number of layers: {self.num_layers}")
            self.logger.info(f"Custom model dimension of hidden layers: {self.dim_hidden}")
            self.logger.info(f"Custom model cutoff: {self.cutoff:.2f}")
            self.logger.info("Loaded model C")
        else:
            num_timesteps, num_layers, dim_hidden, cutoff = _MODEL_CONFIGS[self.model_name]
            self.num_timesteps = num_timesteps
            self.num_layers = num_layers
            self.dim_hidden = dim_hidden
            self.cutoff = cutoff
            self.checkpoint_path = self._builtin_checkpoint_path(
                num_timesteps, num_layers, dim_hidden, cutoff
            )
            self.model = self._build_and_load_model(
                num_timesteps,
                num_layers,
                dim_hidden,
                cutoff,
                self.checkpoint_path,
                allow_legacy_fallback=False,
            )
            self.logger.info(f"Loaded model {self.model_name}")

    def set_model_timesteps(self, num_timesteps: int) -> None:
        if not _is_positive_int(num_timesteps):
            self.logger.error("Number of steps must be positive")
            raise ConfigurationError("Number of steps must be positive")
        if self.model is None:
            raise ModelLoadError("Primary model is not loaded.")

        self.model.num_timesteps = int(num_timesteps)
        self.num_timesteps = int(num_timesteps)
        self.logger.debug(f"number of timesteps set to {self.model.num_timesteps}")

        try:
            self.model = self.model.to(self.device)
        except (RuntimeError, AssertionError, ValueError) as exc:
            self.logger.error(f"Device '{self.device}' is not available")
            raise DeviceError(f"Device '{self.device}' is not available: {exc}") from exc
        self.logger.debug(f"model sent to device {self.device}")

    def initialize_system(self, input_path: str | pathlib.Path | None = None) -> System:
        resolved_input = input_path if input_path is not None else self._legacy_input
        path = validate_input_path(resolved_input)  # type: ignore[arg-type]
        try:
            if path.suffix.lower() == ".pdb":
                system = system_from_pdb_path(path, self.logger)
            else:
                system = system_from_cif_path(path, self.logger)
        except FileNotFoundError as exc:
            self.logger.error(f"No such file or directory: '{path}'")
            raise InputFileError(f"No such file or directory: '{path}'") from exc

        if len(system) == 0:
            self.logger.error(f"Input file contains no valid residues: '{path}'")
            raise InputFileError(f"Input file contains no valid residues: '{path}'")

        self.logger.debug(f"system initialized from {path}")
        return system

    def denoise_graphs(self, dataloader: DataLoader, *, model: Diffuser | None = None) -> list[Any]:
        active_model = self.model if model is None else model
        if active_model is None:
            raise ModelLoadError("Diffusion model is not loaded.")
        batches = []
        total_batches = len(dataloader)
        for idx, data in enumerate(dataloader):
            bar_description = f"[INFO] Denoising graphs [BATCH {idx + 1}/{total_batches}]"
            data = active_model.sample(
                data,
                device=self.device,
                bar_description=bar_description,
                verbose=self.verbose,
            )
            data.xw = data.xw.detach().cpu()
            data.num_h = data.num_h.detach().cpu()
            data.num_u = data.num_u.detach().cpu()
            batches.append(data)

        return batches

    @staticmethod
    def coordinates_from_batches(batches: Sequence[Any], dataset: ProteinDataset | int) -> np.ndarray:
        num_residues = dataset if isinstance(dataset, int) else len(dataset)
        coordinates = np.full((num_residues, 15, 3), np.nan, dtype=np.float32)
        res_idx = 0
        for batch in batches:
            xw_np = batch.xw.detach().cpu().numpy()
            num_h_list = batch.num_h.detach().cpu().tolist()
            num_u_list = batch.num_u.detach().cpu().tolist()
            offset = 0
            for n_h, n_u in zip(num_h_list, num_u_list):
                lower = offset
                upper = offset + n_h
                ca_pos = xw_np[upper]
                # OXT (slot 4) is kept as NaN because it is added in later steps
                coordinates[res_idx, 0] = xw_np[lower] - ca_pos
                coordinates[res_idx, 1] = 0.0
                coordinates[res_idx, 2:4] = xw_np[lower + 1 : lower + 3] - ca_pos
                sidechain_len = n_h - 3
                if sidechain_len > 0:
                    coordinates[res_idx, 5 : 5 + sidechain_len] = xw_np[lower + 3 : upper] - ca_pos
                res_idx += 1
                offset += n_h + n_u

        return coordinates

    @staticmethod
    def _build_ca_tree(system: System) -> cKDTree | None:
        if len(system) == 0:
            return None
        ca_coords = np.ascontiguousarray(system.heavy_coordinates[:, _CA_SLOT, :], dtype=np.float32)
        if not np.isfinite(ca_coords).all():
            return None
        return cKDTree(ca_coords)

    @staticmethod
    def _apply_ignore_existing(system: System) -> None:
        system.heavy_coordinates[:, :_CA_SLOT, :] = np.nan
        system.heavy_coordinates[:, _CA_SLOT + 1 :, :] = np.nan
        system.hydrogen_coordinates.fill(np.nan)
        system.heavy_mask.fill(True)
        system.hydrogen_mask.fill(True)

    def setup_system(
        self,
        input_path: str | pathlib.Path | None = None,
        *,
        ignore_existing: bool | None = None,
    ) -> System:
        system = self.initialize_system(input_path)
        eff_ignore = self.ignore_existing if ignore_existing is None else ignore_existing
        if eff_ignore:
            self._apply_ignore_existing(system)
        return system

    def setup_data(
        self,
        system: System,
        *,
        ca_tree: cKDTree | None = None,
        indexes: Sequence[int] | np.ndarray | None = None,
    ) -> tuple[ProteinDataset, DataLoader]:
        sampling_indexes = np.flatnonzero(system.heavy_mask) if indexes is None else indexes
        dataset = self.build_dataset(system, indexes=sampling_indexes, ca_tree=ca_tree)
        dataloader = self.build_dataloader(dataset)
        return dataset, dataloader

    def sampling(
        self,
        system: System,
        dataset: ProteinDataset | None = None,
        dataloader: DataLoader | None = None,
        suffix: str | None = "#1-SAMPLING",
        *,
        ca_tree: cKDTree | None = None,
        output_path: str | pathlib.Path | None = None,
        keep: bool | None = None,
    ) -> None:
        sampling_indexes = np.flatnonzero(system.heavy_mask)
        if len(sampling_indexes) > 0:
            if dataset is None or dataloader is None:
                tree = ca_tree if ca_tree is not None else self._build_ca_tree(system)
                dataset, dataloader = self.setup_data(
                    system, ca_tree=tree, indexes=sampling_indexes
                )
            batches = self.denoise_graphs(dataloader, model=self.model)
            new_coordinates = self.coordinates_from_batches(batches, dataset)
            new_coordinates += system.heavy_coordinates[sampling_indexes, 1:2, :]
            system.heavy_coordinates[sampling_indexes] = new_coordinates

        self.logger.info("Sampling finished")

        eff_keep = self.keep if keep is None else keep
        if eff_keep and suffix is not None and output_path is not None:
            self.write_system(system, output_path=output_path, suffix=suffix)

    def add_hydrogen_atoms(
        self,
        system: System,
        suffix: str | None = "#2-ADD-HYDROGEN",
        *,
        residue_indexes: Sequence[int] | np.ndarray | None = None,
        output_path: str | pathlib.Path | None = None,
        keep: bool | None = None,
    ) -> None:
        update_hydrogen_coordinates(system, residue_indexes=residue_indexes)
        self.logger.info("Adding hydrogen atoms finished")

        eff_keep = self.keep if keep is None else keep
        if eff_keep and suffix is not None and output_path is not None:
            self.write_system(system, output_path=output_path, suffix=suffix)

    def _acquire_fix_model(self) -> tuple[Diffuser, float, bool, int | None]:
        fix_model_name = self.fix_structure_model
        default_steps, num_layers, dim_hidden, default_cutoff = _MODEL_CONFIGS[fix_model_name]

        if fix_model_name == self.model_name and self.model is not None and self.cutoff is not None:
            fix_model = self.model
            fix_cutoff = self.cutoff
            orig_timesteps: int | None = None
            if fix_model.num_timesteps != default_steps:
                orig_timesteps = fix_model.num_timesteps
                fix_model.num_timesteps = default_steps
                fix_model = fix_model.to(self.device)
            return fix_model, fix_cutoff, True, orig_timesteps

        if self._fix_model is None or self._fix_model_name != fix_model_name:
            ckpt_path = self._builtin_checkpoint_path(
                default_steps, num_layers, dim_hidden, default_cutoff
            )
            self._fix_model = self._build_and_load_model(
                default_steps,
                num_layers,
                dim_hidden,
                default_cutoff,
                ckpt_path,
                allow_legacy_fallback=False,
            )
            self._fix_model_name = fix_model_name
            self._fix_cutoff = default_cutoff
            self.logger.info(f"Loaded model {fix_model_name}")

        assert self._fix_model is not None
        assert self._fix_cutoff is not None
        return self._fix_model, self._fix_cutoff, False, None

    def fix_structure(
        self,
        system: System,
        *,
        ca_tree: cKDTree | None = None,
        skip_add_hydrogen: bool | None = None,
        skip_fix_structure_clashes: bool | None = None,
        keep: bool | None = None,
        output_path: str | pathlib.Path | None = None,
    ) -> None:
        if len(system) == 0:
            return

        eff_skip_h = self.skip_add_hydrogen if skip_add_hydrogen is None else skip_add_hydrogen
        eff_skip_clashes = (
            self.skip_fix_structure_clashes
            if skip_fix_structure_clashes is None
            else skip_fix_structure_clashes
        )
        eff_keep = self.keep if keep is None else keep
        max_iters = self.fix_structure_max_iterations
        hydrogens_active = not (eff_skip_h or bool(np.isnan(system.hydrogen_coordinates).all()))

        fix_model, fix_cutoff, reused_primary, orig_timesteps = self._acquire_fix_model()
        try:
            tree = ca_tree if ca_tree is not None else self._build_ca_tree(system)

            ring_residue_idxs = find_residues_with_rings(system)
            self.logger.info(f"Number of residues with rings: {len(ring_residue_idxs)}")

            num_chiral_centers = calculate_num_chiral_centers(system)
            self.logger.info(f"Number of chiral centers: {num_chiral_centers}")

            neighbor_clash_list: np.ndarray | None = None
            hetatm_tree = None
            if not eff_skip_clashes:
                neighbor_clash_list = build_clash_neighbor_list(system)
                hetatm_tree = build_hetatm_tree(system)

            ring_neighbor_list = build_ring_neighbor_list(system, ring_residue_idxs)
            ring_descriptors = initialize_ring_descriptors(system, ring_residue_idxs)

            num_residues = len(system)
            fix_mask = np.zeros(num_residues, dtype=bool)
            iterations = 0

            if eff_keep and output_path is not None:
                self.write_system(
                    system,
                    output_path=output_path,
                    suffix=f"#3-FIX-STRUCTURE-ITERATION-{iterations}",
                )

            penetrations: list[tuple[int, int]] = []
            incorrect_chiral_centers: list[tuple[int, str]] = []
            num_chiral_centers_with_wrong_chirality = 0
            clashes: list[tuple[int, int]] | None = None
            masked_bad_indexes: list[int] = []
            dirty_indexes: list[int] = []

            while True:
                if iterations == 0:
                    penetrations = find_penetrations(system, ring_descriptors, ring_neighbor_list)
                    incorrect_chiral_centers, num_chiral_centers_with_wrong_chirality = (
                        find_incorrect_chiral_centers(system)
                    )
                    if not eff_skip_clashes:
                        assert neighbor_clash_list is not None
                        clashes = find_clashes(
                            system,
                            neighbor_clash_list,
                            check_hetatm=True,
                            hetatm_tree=hetatm_tree,
                        )
                else:
                    penetrations = update_penetrations(
                        system,
                        ring_descriptors,
                        ring_neighbor_list,
                        penetrations,
                        dirty_indexes,
                    )
                    dirty_chiral_set = set(masked_bad_indexes)
                    kept_chiral = [
                        item for item in incorrect_chiral_centers if item[0] not in dirty_chiral_set
                    ]
                    rechecked_chiral, _ = find_incorrect_chiral_centers(
                        system, residue_indexes=masked_bad_indexes
                    )
                    incorrect_chiral_centers = sorted(
                        kept_chiral + rechecked_chiral, key=lambda item: item[0]
                    )
                    num_chiral_centers_with_wrong_chirality = len(incorrect_chiral_centers)

                    if not eff_skip_clashes:
                        assert neighbor_clash_list is not None
                        assert clashes is not None
                        clashes = update_clashes(
                            system,
                            neighbor_clash_list,
                            clashes,
                            dirty_indexes,
                            check_hetatm=True,
                            hetatm_tree=hetatm_tree,
                        )

                self.report_penetrations(system, ring_descriptors, penetrations)
                for p0, p1 in penetrations:
                    fix_mask[ring_descriptors[p0].residue_index] = True
                    if p1 >= 0:
                        fix_mask[p1] = True

                incorrect_chiral_centers_indexes = [index for index, _ in incorrect_chiral_centers]
                self.report_incorrect_chiral_centers(system, incorrect_chiral_centers)
                for idx in incorrect_chiral_centers_indexes:
                    fix_mask[idx] = True

                if not eff_skip_clashes:
                    assert clashes is not None
                    self.report_clashes(system, clashes)
                    for idx0, idx1 in clashes:
                        if idx0 >= 0:
                            fix_mask[idx0] = True
                        if idx1 >= 0:
                            fix_mask[idx1] = True

                num_residues_with_ring_penetration = len(
                    {ring_descriptors[item[0]].residue_index for item in penetrations}
                )
                num_residues_with_clashes: int | None = None
                if not eff_skip_clashes:
                    assert clashes is not None
                    num_residues_with_clashes = len(
                        {idx for pair in clashes for idx in pair if idx >= 0}
                    )

                num_residues_with_ring = len(ring_residue_idxs)
                ring_score = (
                    num_residues_with_ring_penetration / num_residues_with_ring * 100.0
                    if num_residues_with_ring > 0
                    else 0.0
                )
                clash_score: float | None = None
                if not eff_skip_clashes:
                    assert num_residues_with_clashes is not None
                    clash_score = (
                        num_residues_with_clashes / num_residues * 100.0
                        if num_residues > 0
                        else 0.0
                    )
                chirality_score = (
                    num_chiral_centers_with_wrong_chirality / num_chiral_centers * 100.0
                    if num_chiral_centers > 0
                    else 0.0
                )

                line = f"Iteration: {iterations:6} | Ring score: {ring_score:6.2f}%"
                if not eff_skip_clashes:
                    line += f" | Clash score: {clash_score:6.2f}%"
                line += f" | Chirality score: {chirality_score:6.2f}%"
                line += f" | Bad rings: {num_residues_with_ring_penetration:7}"
                if not eff_skip_clashes:
                    line += f" | Bad residues: {num_residues_with_clashes:7}"
                line += f" | Bad centers: {num_chiral_centers_with_wrong_chirality:7}"
                self.logger.info(line)

                bad_indexes = np.flatnonzero(fix_mask).tolist()

                if len(bad_indexes) == 0:
                    self.logger.info("Fixing structure artifacts finished")
                    break

                if iterations == max_iters:
                    self.logger.warning("Maximum number of iterations reached")
                    self.logger.warning(f"Number of unsolved penetrations: {len(penetrations)}")
                    if not eff_skip_clashes:
                        assert clashes is not None
                        self.logger.warning(f"Number of unsolved clashes: {len(clashes)}")
                    self.logger.warning(
                        f"Number of unsolved chirality centers: {len(incorrect_chiral_centers_indexes)}"
                    )
                    break

                masked_bad_indexes = [idx for idx in bad_indexes if system.heavy_mask[idx]]
                if len(masked_bad_indexes) == 0:
                    masked_bad_indexes = bad_indexes
                    system.heavy_mask[masked_bad_indexes] = True
                    self.report_regeneration_of_existing_residues(system, masked_bad_indexes)

                self.logger.info(f"Regenerating {len(masked_bad_indexes)} residues")

                # Draw fresh x_T noise on every iteration for masked_bad_indexes only
                try:
                    new_dataset = ProteinDataset(
                        system, fix_cutoff, indexes=masked_bad_indexes, noise=True, tree=tree
                    )
                except ValueError as exc:
                    self.logger.error(str(exc))
                    raise InputFileError(str(exc)) from exc
                new_dataloader = DataLoader(
                    new_dataset, self.batch, shuffle=False, drop_last=False, collate_fn=collate_fn
                )
                batches = self.denoise_graphs(new_dataloader, model=fix_model)
                new_coordinates = self.coordinates_from_batches(batches, new_dataset)
                new_coordinates += system.heavy_coordinates[masked_bad_indexes, 1:2, :]
                system.heavy_coordinates[masked_bad_indexes] = new_coordinates

                if hydrogens_active:
                    update_hydrogen_coordinates(system, residue_indexes=masked_bad_indexes)
                    self.logger.info("Adding hydrogen atoms finished")

                update_ring_descriptors(system, ring_descriptors, residue_indexes=masked_bad_indexes)

                if hydrogens_active:
                    dirty_indexes = sorted(
                        set(masked_bad_indexes)
                        | {i + 1 for i in masked_bad_indexes if i + 1 < num_residues}
                    )
                else:
                    dirty_indexes = sorted(set(masked_bad_indexes))

                fix_mask.fill(False)
                iterations += 1

                if eff_keep and output_path is not None:
                    if max_iters < 10:
                        suffix = f"#3-FIX-STRUCTURE-ITERATION-{iterations:01}"
                    elif max_iters < 100:
                        suffix = f"#3-FIX-STRUCTURE-ITERATION-{iterations:02}"
                    elif max_iters < 1000:
                        suffix = f"#3-FIX-STRUCTURE-ITERATION-{iterations:03}"
                    elif max_iters < 10000:
                        suffix = f"#3-FIX-STRUCTURE-ITERATION-{iterations:04}"
                    else:
                        suffix = f"#3-FIX-STRUCTURE-ITERATION-{iterations}"
                    self.write_system(system, output_path=output_path, suffix=suffix)
        finally:
            if reused_primary and orig_timesteps is not None and self.model is not None:
                self.model.num_timesteps = orig_timesteps
                self.model = self.model.to(self.device)

    def report_penetrations(
        self,
        system: System,
        ring_descriptors: list[RingDescriptor],
        penetration_residues: list[tuple[int, int]],
    ) -> None:
        for idx1, idx2 in penetration_residues:
            res_idx1 = ring_descriptors[idx1].residue_index
            seq1 = RESIDUE_TYPE_DECODER[system.residue_types[res_idx1]]
            seq2 = RESIDUE_TYPE_DECODER[system.residue_types[idx2]]
            self.logger.info(f"Penetration found between {seq1}:{res_idx1} and {seq2}:{idx2}")

    def report_clashes(self, system: System, clashes: list[tuple[int, int]]) -> None:
        for idx0, idx1 in clashes:
            seq0 = RESIDUE_TYPE_DECODER[system.residue_types[idx0]]
            if idx1 < 0:
                self.logger.info(f"Clash between {seq0}:{idx0} and HETATM")
            else:
                seq1 = RESIDUE_TYPE_DECODER[system.residue_types[idx1]]
                self.logger.info(f"Clash between {seq0}:{idx0} and {seq1}:{idx1}")

    def report_incorrect_chiral_centers(
        self, system: System, incorrect_chiral_centers: list[tuple[int, str]]
    ) -> None:
        for idx, center in incorrect_chiral_centers:
            seq = RESIDUE_TYPE_DECODER[system.residue_types[idx]]
            self.logger.info(f"Incorrect chirality in {seq}:{idx}:{center}")

    def report_regeneration_of_existing_residues(
        self, system: System, indexes: Sequence[int]
    ) -> None:
        for index in indexes:
            seq = RESIDUE_TYPE_DECODER[system.residue_types[index]]
            self.logger.info(f"Regenerating existing residue {seq}:{index}")

    def energy_minimization(
        self, system: System, *, skip_add_hydrogen: bool | None = None
    ) -> None:
        eff_skip_h = self.skip_add_hydrogen if skip_add_hydrogen is None else skip_add_hydrogen
        if eff_skip_h:
            self.logger.warning("Energy minimization requires hydrogen atoms to be added")
            return
        if not _resolve_openmm_enabled():
            msg = "Please install cgback with OpenMM support to perform energy minimization"
            self.logger.error(msg)
            raise EnergyMinimizationError(msg)

        self.logger.info("Performing energy minimization")
        try:
            minimize_energy(
                system,
                self.energy_minimization_cutoff,
                self.energy_minimization_max_iterations,
                self.energy_minimization_tolerance,
                self.energy_minimization_log_interval,
                self.energy_minimization_ignore_existing,
                self.energy_minimization_device,
                self.logger,
            )
        except _BaseMinimizationError as exc:
            self.logger.error(f"Energy minimization failed: {exc}")
            raise EnergyMinimizationError(str(exc)) from exc
        except Exception as exc:
            self.logger.error(f"Energy minimization failed: {exc}")
            raise EnergyMinimizationError(f"Energy minimization failed: {exc}") from exc
        self.logger.info("Energy minimization finished")

    def write_system(
        self,
        system: System,
        output_path: str | pathlib.Path | None = None,
        suffix: str = "",
    ) -> pathlib.Path:
        resolved_out = output_path if output_path is not None else self._legacy_output
        out_path = validate_output_path(resolved_out)  # type: ignore[arg-type]
        target = make_intermediate_path(out_path, suffix)
        if target.suffix.lower() == ".pdb":
            write_pdb_from_system(target, system)
        elif target.suffix.lower() == ".cif":
            write_cif_from_system(target, system)
        else:
            raise OutputFormatError(f"Unknown output file format: {out_path}")
        return target

    def build_dataset(
        self,
        system: System,
        *,
        indexes: Sequence[int] | np.ndarray | None = None,
        ca_tree: cKDTree | None = None,
    ) -> ProteinDataset:
        if self.model is None or self.cutoff is None:
            raise ModelLoadError("Primary model is not loaded.")
        self.logger.info("Building dataset")
        try:
            dataset = ProteinDataset(system, self.cutoff, indexes=indexes, noise=True, tree=ca_tree)
        except ValueError as exc:
            self.logger.error(str(exc))
            raise InputFileError(str(exc)) from exc
        self.logger.info("Dataset built")
        self.logger.info(f"Number of graphs in the dataset: {len(dataset)}")
        return dataset

    def build_dataloader(self, dataset: ProteinDataset) -> DataLoader:
        self.logger.info("Building dataloader")
        dataloader = DataLoader(
            dataset, self.batch, shuffle=False, drop_last=False, collate_fn=collate_fn
        )
        self.logger.info("Dataloader built")
        return dataloader

    def write_profiler(self) -> None:
        setup_time = self.setup_time or 0.0
        sampling_time = self.sampling_time or 0.0
        add_hydrogen_time = self.add_hydrogen_time or 0.0
        fix_structure_time = self.fix_structure_time or 0.0
        write_time = self.write_time or 0.0
        minimization_time = self.minimization_time or 0.0
        total_time = (
            setup_time
            + sampling_time
            + add_hydrogen_time
            + fix_structure_time
            + write_time
            + minimization_time
        )
        if total_time > 0.0:
            setup_pct = setup_time / total_time * 100.0
            sampling_pct = sampling_time / total_time * 100.0
            add_h_pct = add_hydrogen_time / total_time * 100.0
            fix_pct = fix_structure_time / total_time * 100.0
            write_pct = write_time / total_time * 100.0
            min_pct = minimization_time / total_time * 100.0
        else:
            setup_pct = sampling_pct = add_h_pct = fix_pct = write_pct = min_pct = 0.0

        self.logger.info(f"Time for setup:            {setup_time:>9.2f} s ({setup_pct:>6.2f}%)")
        self.logger.info(f"Time for sampling:         {sampling_time:>9.2f} s ({sampling_pct:>6.2f}%)")
        self.logger.info(f"Time for add hydrogen:     {add_hydrogen_time:>9.2f} s ({add_h_pct:>6.2f}%)")
        self.logger.info(f"Time for fixing structure: {fix_structure_time:>9.2f} s ({fix_pct:>6.2f}%)")
        if self.energy_minimization_enabled:
            self.logger.info(f"Time for minimization:     {minimization_time:>9.2f} s ({min_pct:>6.2f}%)")
        self.logger.info(f"Time for writing output:   {write_time:>9.2f} s ({write_pct:>6.2f}%)")
        self.logger.info(f"Total time:                {total_time:>9.2f} s ({100.0:>6.2f}%)")

    def backmap(
        self,
        system: System,
        *,
        inplace: bool = False,
        seed: int | None = None,
        ignore_existing: bool | None = None,
        skip_sampling: bool | None = None,
        skip_add_hydrogen: bool | None = None,
        skip_fix_structure: bool | None = None,
        skip_fix_structure_clashes: bool | None = None,
        energy_minimization: bool | None = None,
        keep: bool | None = None,
        output_path: str | pathlib.Path | None = None,
    ) -> System:
        if output_path is not None:
            validate_output_path(output_path)
        if len(system) == 0:
            raise ConfigurationError("Input system contains no residues.")

        eff_ignore_existing = self.ignore_existing if ignore_existing is None else bool(ignore_existing)
        eff_skip_sampling = self.skip_sampling if skip_sampling is None else bool(skip_sampling)
        eff_skip_add_hydrogen = (
            self.skip_add_hydrogen if skip_add_hydrogen is None else bool(skip_add_hydrogen)
        )
        eff_skip_fix_structure = (
            self.skip_fix_structure if skip_fix_structure is None else bool(skip_fix_structure)
        )
        eff_skip_clashes = (
            self.skip_fix_structure_clashes
            if skip_fix_structure_clashes is None
            else bool(skip_fix_structure_clashes)
        )
        eff_minimization = (
            self.energy_minimization_enabled
            if energy_minimization is None
            else bool(energy_minimization)
        )
        eff_keep = self.keep if keep is None else bool(keep)

        if seed is not None:
            self.setup_rng_seed(seed)

        working_system = system if inplace else system.clone()

        setup_start = time.time()
        if eff_ignore_existing:
            self._apply_ignore_existing(working_system)

        ca_tree: cKDTree | None = None
        if not eff_skip_sampling or not eff_skip_fix_structure:
            ca_tree = self._build_ca_tree(working_system)

        dataset: ProteinDataset | None = None
        dataloader: DataLoader | None = None
        sampling_indexes = np.flatnonzero(working_system.heavy_mask)
        if not eff_skip_sampling and len(sampling_indexes) > 0:
            dataset, dataloader = self.setup_data(
                working_system, ca_tree=ca_tree, indexes=sampling_indexes
            )
        self.setup_time = time.time() - setup_start

        s = time.time()
        if not eff_skip_sampling:
            self.sampling(
                working_system,
                dataset,
                dataloader,
                ca_tree=ca_tree,
                output_path=output_path,
                keep=eff_keep,
            )
        self.sampling_time = time.time() - s

        s = time.time()
        if not eff_skip_add_hydrogen:
            self.add_hydrogen_atoms(
                working_system,
                output_path=output_path,
                keep=eff_keep,
            )
        self.add_hydrogen_time = time.time() - s

        s = time.time()
        if not eff_skip_fix_structure:
            self.fix_structure(
                working_system,
                ca_tree=ca_tree,
                skip_add_hydrogen=eff_skip_add_hydrogen,
                skip_fix_structure_clashes=eff_skip_clashes,
                keep=eff_keep,
                output_path=output_path,
            )
        self.fix_structure_time = time.time() - s

        s = time.time()
        if eff_minimization:
            self.energy_minimization(working_system, skip_add_hydrogen=eff_skip_add_hydrogen)
        self.minimization_time = time.time() - s

        s = time.time()
        if output_path is not None:
            self.write_system(working_system, output_path=output_path)
        self.write_time = time.time() - s

        return working_system

    def backmap_file(
        self,
        input_path: str | pathlib.Path,
        output_path: str | pathlib.Path,
        *,
        seed: int | None = None,
        ignore_existing: bool | None = None,
        skip_sampling: bool | None = None,
        skip_add_hydrogen: bool | None = None,
        skip_fix_structure: bool | None = None,
        skip_fix_structure_clashes: bool | None = None,
        energy_minimization: bool | None = None,
        keep: bool | None = None,
    ) -> System:
        validated_out = validate_output_path(output_path)
        validated_in = validate_input_path(input_path)

        io_start = time.time()
        system = self.initialize_system(validated_in)
        io_elapsed = time.time() - io_start

        result = self.backmap(
            system,
            inplace=True,
            seed=seed,
            ignore_existing=ignore_existing,
            skip_sampling=skip_sampling,
            skip_add_hydrogen=skip_add_hydrogen,
            skip_fix_structure=skip_fix_structure,
            skip_fix_structure_clashes=skip_fix_structure_clashes,
            energy_minimization=energy_minimization,
            keep=keep,
            output_path=validated_out,
        )
        self.setup_time += io_elapsed
        self.write_profiler()
        return result

    def run(
        self,
        input_path: str | pathlib.Path | None = None,
        output_path: str | pathlib.Path | None = None,
    ) -> System:
        resolved_input = input_path if input_path is not None else self._legacy_input
        resolved_output = output_path if output_path is not None else self._legacy_output
        if resolved_input is None or resolved_output is None:
            raise ConfigurationError("Both input_path and output_path must be provided.")
        return self.backmap_file(resolved_input, resolved_output)
