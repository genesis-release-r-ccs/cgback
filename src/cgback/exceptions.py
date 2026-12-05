"""Canonical exception hierarchy for CGBack."""

from __future__ import annotations


class CGBackError(Exception):
    """Base exception for all CGBack errors."""


class ConfigurationError(CGBackError, ValueError):
    """Invalid configuration, model selection, device, or parameter value."""


class UnsupportedFormatError(CGBackError, ValueError):
    """Unsupported input or output structure or trajectory file format."""


class InputFormatError(UnsupportedFormatError):
    """Unsupported input structure or trajectory file format."""


class OutputFormatError(UnsupportedFormatError):
    """Unsupported output structure or trajectory file format."""


class InputFileError(CGBackError, FileNotFoundError):
    """Missing, unreadable, malformed, or empty input structure file."""


class ModelLoadError(CGBackError, RuntimeError):
    """Failed to load checkpoint or initialize model on the target device."""


CheckpointLoadError = ModelLoadError


class CheckpointNotFoundError(ModelLoadError, FileNotFoundError):
    """Checkpoint file was not found on disk."""


class DeviceError(ModelLoadError):
    """Requested PyTorch device is invalid or unavailable."""


class MinimizationError(CGBackError, RuntimeError):
    """OpenMM energy minimization is unavailable or failed."""


EnergyMinimizationError = MinimizationError


class RefinementError(CGBackError, RuntimeError):
    """Structure refinement failed to resolve artifacts under strict mode."""


__all__ = [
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
    "RefinementError",
    "UnsupportedFormatError",
]
