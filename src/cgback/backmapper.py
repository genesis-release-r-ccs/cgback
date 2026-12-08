"""Reusable, thread-safe Backmapper engine for CGBack."""

from __future__ import annotations

import contextlib
import copy
import dataclasses
import logging
import os
import socket
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from scipy.spatial import cKDTree
from torch.utils.data import DataLoader

from cgback.config import (
    _UNSET,
    BackmapConfig,
    CustomModelConfig,
    MinimizationConfig,
    RefinementConfig,
    _resolve_backmap_config,
    is_non_negative_int,
    is_positive_int,
    validate_input_path,
    validate_output_path,
    validate_seed,
)
from cgback.dataloader import (
    GraphDataloaderItem,
    collate_fn,
    collate_protein_batch,
    merge_graph_batches,
)
from cgback.dataset import EdgeBudgetBatchSampler, ProteinDataset
from cgback.diffuser import (
    Diffuser,
    GuidanceFn,
    _make_local_generator,
    _randn_like_with_generator,
    resolve_effective_precision,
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
from cgback.hydrogen import place_oxt_atoms, update_hydrogen_coordinates
from cgback.minimization import MinimizationResult, minimize_energy
from cgback.models import is_openmm_available, load_diffuser_model, release_device_memory
from cgback.parser import (
    BACKBONE_ATOM_TYPE_ENCODER,
    determine_hydrogen_mask,
    load_systems_from_path,
    make_intermediate_path,
    write_systems_to_path,
)
from cgback.refinement import (
    BackmapReport,
    QualityReport,
    _is_worse_quality,
    check_quality,
    run_refinement,
)
from cgback.system import System, apply_ignore_existing
from cgback.topology import (
    HEAVY_ATOM_TYPE_ENCODER,
    NUM_HEAVY_SLOTS,
    RESIDUE_TYPE_DECODER,
    TerminalCaps,
    detect_terminal_caps,
    find_isolated_single_residues,
)
from cgback.trajectory import align_previous_frame_to_ca, iter_trajectory_frames

_CA_SLOT = BACKBONE_ATOM_TYPE_ENCODER["CA"]
_INITIAL_OPENMM_ENABLED = is_openmm_available()
openmm_enabled = _INITIAL_OPENMM_ENABLED


def _build_target_heavy_slot_mask() -> NDArray[np.bool_]:
    mask = np.zeros((len(RESIDUE_TYPE_DECODER), NUM_HEAVY_SLOTS), dtype=bool)
    for r_idx, res_name in enumerate(RESIDUE_TYPE_DECODER):
        for atom_name, slot_idx in HEAVY_ATOM_TYPE_ENCODER[res_name].items():
            if atom_name not in ("CA", "OXT"):
                mask[r_idx, slot_idx] = True
    return mask


_TARGET_HEAVY_SLOT_MASK: NDArray[np.bool_] = _build_target_heavy_slot_mask()
_validate_seed = validate_seed

BatchStepCallback = Callable[[int, int, int, int], None]
StageCallback = Callable[[str, dict[str, Any]], None]


def _has_complete_hydrogens_for_minimization(
    system: System, *, skip_add_hydrogen: bool, terminal_caps: TerminalCaps | None = None
) -> tuple[bool, str | None]:
    if system.num_hydrogen_atoms == 0:
        return False, "Energy minimization skipped because structure contains no hydrogen atoms."
    non_single = (system.loc_types & 0b11) != 0b11
    has_finite_heavy = np.isfinite(system.heavy_coordinates).all(axis=-1).any(axis=-1)
    has_finite_h = np.isfinite(system.hydrogen_coordinates).all(axis=-1).any(axis=-1)
    if np.any(non_single & has_finite_heavy & (~has_finite_h)):
        return False, "Energy minimization skipped because one or more residues are missing hydrogen atoms."
    if skip_add_hydrogen:
        caps = terminal_caps if terminal_caps is not None else detect_terminal_caps(system)
        missing_h = determine_hydrogen_mask(
            system.residue_types, system.loc_types, system.hydrogen_coordinates,
            heavy_coordinates=system.heavy_coordinates, protonation_states=system.protonation_states,
            terminal_caps=caps,
        )
        if np.any(missing_h & non_single):
            return False, "Energy minimization skipped because structure is missing required hydrogen atoms."
    return True, None


def _resolve_openmm_enabled() -> bool:
    if openmm_enabled != _INITIAL_OPENMM_ENABLED:
        return bool(openmm_enabled)
    return is_openmm_available()


def _require_openmm_if_enabled(min_cfg: MinimizationConfig) -> None:
    if min_cfg.enabled and not _resolve_openmm_enabled():
        raise MinimizationError("Please install cgback with OpenMM support to perform energy minimization.")


def _safe_user() -> str:
    for key in ("USER", "LOGNAME", "USERNAME"):
        val = os.environ.get(key, "").strip()
        if val:
            return val
    try:
        import getpass

        return getpass.getuser()
    except Exception:
        return f"uid-{os.getuid()}" if hasattr(os, "getuid") else "unknown"


def _safe_hostname() -> str:
    try:
        return socket.gethostname()
    except Exception:
        return "unknown"


def _empty_timings(setup: float = 0.0, sample: float = 0.0) -> dict[str, float]:
    return {
        "setup": setup, "sample": sample, "hydrogens": 0.0,
        "refine": 0.0, "minimize": 0.0, "write": 0.0,
    }


def _offset_seed(base_seed: int | None, offset: int) -> int | None:
    return ((base_seed + offset) & 0xFFFFFFFFFFFFFFFF) if base_seed is not None else None


def _wrap_batch_step_cb(
    on_batch_step: BatchStepCallback | None, batch_idx: int, total_batches: int
) -> Callable[[int, int], None] | None:
    if on_batch_step is None:
        return None
    return lambda cur_s, tot_s: on_batch_step(batch_idx, total_batches, cur_s, tot_s)


def _pin_batch_for_cuda(batch: GraphDataloaderItem, device: torch.device) -> GraphDataloaderItem:
    if device.type != "cuda" or batch.xw.shape[0] < 1024:
        return batch
    return GraphDataloaderItem(
        hu=batch.hu.pin_memory() if batch.hu.device.type == "cpu" else batch.hu,
        xw=batch.xw.pin_memory() if batch.xw.device.type == "cpu" else batch.xw,
        e=batch.e.pin_memory() if batch.e.device.type == "cpu" else batch.e,
        num_h=batch.num_h, num_u=batch.num_u,
        mask=batch.mask.pin_memory() if batch.mask.device.type == "cpu" else batch.mask,
    )


def _build_sampling_dataset(
    system: System, cutoff: float, indexes: NDArray[np.intp], ca_tree: cKDTree | None,
    generator: torch.Generator, *, noise: bool = True, init_coords: NDArray[np.float32] | None = None,
) -> ProteinDataset:
    try:
        return ProteinDataset(
            system, cutoff, indexes=indexes, noise=noise,
            tree=ca_tree, generator=generator, init_coords=init_coords,
        )
    except ValueError as exc:
        raise InputFileError(str(exc)) from exc


def _apply_sampled_coords(
    system: System, sampling_indexes: NDArray[np.intp],
    local_coords: NDArray[np.float32], initial_caps: TerminalCaps,
) -> None:
    system.heavy_coordinates[sampling_indexes] = (
        local_coords + system.heavy_coordinates[sampling_indexes, 1:2, :]
    )
    place_oxt_atoms(system, residue_indexes=sampling_indexes, terminal_caps=initial_caps)


@dataclasses.dataclass(slots=True)
class _ReportAccumulator:
    total_timings: dict[str, float] = dataclasses.field(default_factory=_empty_timings)
    last_report: BackmapReport | None = None
    worst_quality: QualityReport | None = None
    total_iters: int = 0
    all_converged: bool = True
    all_warnings: list[str] = dataclasses.field(default_factory=list)
    any_min_ran: bool = False
    min_init_energies: list[float] = dataclasses.field(default_factory=list)
    min_final_energies: list[float] = dataclasses.field(default_factory=list)
    last_warm_step_used: int | None = None

    def add(self, rep: BackmapReport) -> None:
        self.last_report = rep
        if rep.warm_start_step_used is not None:
            self.last_warm_step_used = rep.warm_start_step_used
        if _is_worse_quality(rep.quality, self.worst_quality):
            self.worst_quality = rep.quality
        self.total_iters += rep.refinement_iterations
        self.all_converged = self.all_converged and rep.refinement_converged
        self.all_warnings.extend(rep.warnings)
        if rep.minimization_ran:
            self.any_min_ran = True
            if rep.minimization_initial_energy_kj is not None:
                self.min_init_energies.append(rep.minimization_initial_energy_kj)
            if rep.minimization_final_energy_kj is not None:
                self.min_final_energies.append(rep.minimization_final_energy_kj)
        for tk in ("setup", "sample", "hydrogens", "refine", "minimize"):
            self.total_timings[tk] += rep.timings_s.get(tk, 0.0)

    def build_report(
        self, *, model: str, fix_model: str, device: str, precision: str, seed: int | None,
        num_frames: int, warm_start_step_used: int | None = None,
        intermediate_files: list[str] | None = None,
    ) -> BackmapReport:
        assert self.worst_quality is not None
        init_e = self.min_init_energies
        final_e = self.min_final_energies
        return BackmapReport(
            model=model, fix_model=fix_model, device=device, precision=precision, seed=seed,
            warm_start_step_used=warm_start_step_used, num_frames=num_frames,
            refinement_iterations=self.total_iters, refinement_converged=self.all_converged,
            minimization_ran=self.any_min_ran,
            minimization_initial_energy_kj=(sum(init_e) / len(init_e) if init_e else None),
            minimization_final_energy_kj=(sum(final_e) / len(final_e) if final_e else None),
            timings_s={k: round(v, 4) for k, v in self.total_timings.items()},
            quality=self.worst_quality, warnings=self.all_warnings,
            intermediate_files=intermediate_files if intermediate_files is not None else [],
        )

    def finalize_output(
        self, out_path: Path, systems: Sequence[System], *, model: str, fix_model: str,
        device: str, precision: str, seed: int | None,
        warm_start_step_used: int | None = None, intermediate_files: list[str] | None = None,
    ) -> BackmapReport:
        w0 = time.perf_counter()
        write_systems_to_path(out_path, systems)
        self.total_timings["write"] = time.perf_counter() - w0
        return self.build_report(
            model=model, fix_model=fix_model, device=device, precision=precision, seed=seed,
            num_frames=len(systems), warm_start_step_used=warm_start_step_used,
            intermediate_files=intermediate_files,
        )


@dataclasses.dataclass(slots=True)
class _FrameWorkItem:
    pos: int
    system: System
    generator: torch.Generator
    seed: int | None
    initial_caps: TerminalCaps
    ca_tree: cKDTree | None
    sampling_indexes: NDArray[np.intp]
    dataset: ProteinDataset | None
    partition: tuple[list[list[int]], list[int]] | None
    warnings: list[str]
    setup_elapsed: float


class Backmapper:
    """Reusable, thread-safe coarse-grained to all-atom backmapping engine.

    Library-safe by default: does not mutate global RNGs or attach handlers to
    root/package loggers. Pass a :class:`BackmapConfig` or keyword arguments.

    Note:
        When ``seed`` is provided, seeded determinism holds for a fixed
        ``(batch_size, max_edges)`` streaming schedule.
    """

    _apply_ignore_existing = staticmethod(apply_ignore_existing)

    def __init__(
        self,
        config: BackmapConfig | None = None,
        *,
        model: str = _UNSET,
        num_timesteps: int | None = _UNSET,
        device: str | torch.device = _UNSET,
        batch_size: int = _UNSET,
        max_edges: int | None = _UNSET,
        precision: str = _UNSET,
        compile_model: bool = _UNSET,
        seed: int | None = _UNSET,
        ignore_existing: bool = _UNSET,
        skip_sampling: bool = _UNSET,
        skip_add_hydrogen: bool = _UNSET,
        keep_intermediate_files: bool = _UNSET,
        chain_break_cutoff: float = _UNSET,
        refinement: RefinementConfig | None = _UNSET,
        minimization: MinimizationConfig | None = _UNSET,
        custom_model: CustomModelConfig | None = _UNSET,
        logger: logging.Logger | None = None,
    ) -> None:
        config = _resolve_backmap_config(
            config, model=model, num_timesteps=num_timesteps, device=device,
            batch_size=batch_size, max_edges=max_edges, precision=precision,
            compile_model=compile_model, seed=seed, ignore_existing=ignore_existing,
            skip_sampling=skip_sampling, skip_add_hydrogen=skip_add_hydrogen,
            keep_intermediate_files=keep_intermediate_files,
            chain_break_cutoff=chain_break_cutoff, refinement=refinement,
            minimization=minimization, custom_model=custom_model,
        )

        self.config: BackmapConfig = config
        self.device: torch.device = (
            config.device if isinstance(config.device, torch.device) else torch.device(config.device)
        )
        self.logger: logging.Logger = logger if logger is not None else logging.getLogger(__name__)

        _require_openmm_if_enabled(config.minimization)

        # Lazily loaded models (skip loading weights completely if sampling & refinement disabled)
        self._lock = threading.RLock()
        self.model: Diffuser | None = None
        self.cutoff: float | None = None
        self._default_timesteps: int | None = None
        self._fix_model: Diffuser | None = None
        self._fix_model_name: str | None = None
        self._fix_cutoff: float | None = None
        self._fix_default_timesteps: int | None = None

        self.last_report: BackmapReport | None = None

        self.logger.debug(
            f"Backmapper initialized ({_safe_user()}@{_safe_hostname()} "
            f"{datetime.now().strftime('%Y-%m-%d@%H:%M:%S')})"
        )

    @staticmethod
    def _make_generator(
        seed: int | None, device: str | torch.device = "cpu"
    ) -> torch.Generator:
        validated = validate_seed(seed)
        if validated is not None:
            return torch.Generator(device="cpu").manual_seed(validated)
        dev = device if isinstance(device, torch.device) else torch.device(device)
        return _make_local_generator(dev)

    def _effective_precision(self, warnings_list: list[str] | None = None) -> str:
        effective = resolve_effective_precision(self.device, self.config.precision)
        if effective != self.config.precision and warnings_list is not None:
            msg = (
                f"Precision '{self.config.precision}' is not supported on device '{self.device.type}'; "
                f"falling back to '{effective}'."
            )
            self.logger.warning(msg)
            warnings_list.append(msg)
        return effective

    def _resolve_flags(
        self,
        ignore_existing: bool | None,
        skip_sampling: bool | None,
        skip_add_hydrogen: bool | None,
        refinement: RefinementConfig | None,
        minimization: MinimizationConfig | None,
    ) -> tuple[bool, bool, bool, RefinementConfig, MinimizationConfig]:
        return (
            self.config.ignore_existing if ignore_existing is None else bool(ignore_existing),
            self.config.skip_sampling if skip_sampling is None else bool(skip_sampling),
            self.config.skip_add_hydrogen if skip_add_hydrogen is None else bool(skip_add_hydrogen),
            self.config.refinement if refinement is None else refinement,
            self.config.minimization if minimization is None else minimization,
        )

    def _prepare_system(
        self,
        system: System,
        *,
        eff_ignore: bool,
        build_tree: bool = True,
        warnings_list: list[str] | None = None,
    ) -> tuple[TerminalCaps, cKDTree | None, float]:
        t0 = time.perf_counter()
        if eff_ignore:
            self._apply_ignore_existing(system)
        initial_caps = detect_terminal_caps(system)
        ca_tree = self._build_ca_tree(system) if build_tree else None
        setup_elapsed = time.perf_counter() - t0
        if build_tree and warnings_list is not None:
            self._warn_isolated_single_residues(system, ca_tree, warnings_list)
        return initial_caps, ca_tree, setup_elapsed

    def _effective_fix_model_name(self, refinement: RefinementConfig | None = None) -> str:
        if refinement is not None and refinement.model is not None:
            return refinement.model
        if self.config.refinement.model is not None:
            return self.config.refinement.model
        return self.config.model

    def _ensure_primary_model(self) -> tuple[Diffuser, float]:
        with self._lock:
            if self.model is None or self.cutoff is None:
                model, cutoff, default_steps = load_diffuser_model(
                    self.config.model, self.device, custom_model=self.config.custom_model,
                    requested_timesteps=self.config.num_timesteps,
                    compile_model=self.config.compile_model, logger=self.logger,
                )
                self.model, self.cutoff, self._default_timesteps = model, cutoff, default_steps
            return self.model, self.cutoff

    def _acquire_primary_model_info(self) -> tuple[Diffuser, float, int, bool]:
        with self._lock:
            model, cutoff = self._ensure_primary_model()
            steps = int(model.num_timesteps)
            mutates_steps = (
                self.config.num_timesteps is not None
                and self._default_timesteps is not None
                and self.config.num_timesteps != self._default_timesteps
            )
            return model, cutoff, steps, mutates_steps

    def _ensure_fix_model(
        self, refinement: RefinementConfig | None = None
    ) -> tuple[Diffuser, float, int]:
        fix_name = self._effective_fix_model_name(refinement)
        with self._lock:
            # Reuse primary model cleanly whenever fix_name matches primary model
            if fix_name == self.config.model:
                model, cutoff = self._ensure_primary_model()
                assert self._default_timesteps is not None
                return model, cutoff, self._default_timesteps

            if self._fix_model is None or self._fix_model_name != fix_name:
                model, cutoff, fix_steps = load_diffuser_model(
                    fix_name, self.device,
                    custom_model=self.config.custom_model if fix_name == "C" else None,
                    requested_timesteps=None, compile_model=self.config.compile_model,
                    logger=self.logger,
                )
                self._fix_model, self._fix_model_name = model, fix_name
                self._fix_cutoff, self._fix_default_timesteps = cutoff, fix_steps

            assert self._fix_model is not None and self._fix_cutoff is not None
            default_steps = (
                self._fix_default_timesteps
                if self._fix_default_timesteps is not None
                else self._fix_model.num_timesteps
            )
            return self._fix_model, self._fix_cutoff, default_steps

    def unload_model(self) -> None:
        """Unload primary and refinement diffusion models and release accelerator caches."""
        with self._lock:
            self.model = self.cutoff = self._default_timesteps = None
            self._fix_model = self._fix_model_name = self._fix_cutoff = self._fix_default_timesteps = None
            release_device_memory(self.device)
        self.logger.info("Unloaded diffusion model(s)")

    @staticmethod
    def _build_ca_tree(system: System) -> cKDTree | None:
        if len(system) == 0:
            return None
        ca_coords = np.ascontiguousarray(system.heavy_coordinates[:, _CA_SLOT, :], dtype=np.float32)
        return cKDTree(ca_coords) if np.isfinite(ca_coords).all() else None

    def _build_dataloader(self, dataset: ProteinDataset) -> DataLoader:
        pin = self.device.type == "cuda"
        # Pass an isolated Generator so PyTorch DataLoader never mutates the global torch RNG
        dl_gen = torch.Generator(device="cpu").manual_seed(0)
        if self.config.max_edges is not None:
            sampler = EdgeBudgetBatchSampler(
                dataset.edge_counts(), max_graphs=self.config.batch_size, max_edges=self.config.max_edges
            )
            return DataLoader(
                dataset, batch_sampler=sampler, collate_fn=collate_fn, pin_memory=pin, generator=dl_gen
            )
        return DataLoader(
            dataset, batch_size=self.config.batch_size, shuffle=False, drop_last=False,
            collate_fn=collate_fn, pin_memory=pin, generator=dl_gen,
        )

    @staticmethod
    def _scatter_nodes(
        xw_np: NDArray[np.float32],
        num_h_list: Sequence[int],
        num_u_list: Sequence[int],
        g_pos: int,
        offset: int,
        count: int,
        out_coords: NDArray[np.float32],
        start_idx: int,
    ) -> tuple[int, int, int]:
        res_idx = start_idx
        for _ in range(count):
            n_h = num_h_list[g_pos]
            n_u = num_u_list[g_pos]
            lower = offset
            upper = offset + n_h
            ca_pos = xw_np[upper]
            out_coords[res_idx, 0] = xw_np[lower] - ca_pos
            out_coords[res_idx, 1] = 0.0
            out_coords[res_idx, 2:4] = xw_np[lower + 1 : lower + 3] - ca_pos
            sidechain_len = n_h - 3
            if sidechain_len > 0:
                out_coords[res_idx, 5 : 5 + sidechain_len] = xw_np[lower + 3 : upper] - ca_pos
            res_idx += 1
            offset += n_h + n_u
            g_pos += 1
        return res_idx, g_pos, offset

    @staticmethod
    def _scatter_batch_coordinates(
        batch: GraphDataloaderItem, out_coords: NDArray[np.float32], start_idx: int
    ) -> int:
        xw_np = batch.xw.detach().cpu().numpy()
        num_h_list = batch.num_h.detach().cpu().tolist()
        res_idx, _, _ = Backmapper._scatter_nodes(
            xw_np, num_h_list, batch.num_u.detach().cpu().tolist(),
            0, 0, len(num_h_list), out_coords, start_idx,
        )
        return res_idx

    @staticmethod
    def _scatter_merged_coordinates(
        batch: GraphDataloaderItem,
        group: Sequence[tuple[int, int, list[int]]],
        out_coords_list: Sequence[NDArray[np.float32]],
    ) -> None:
        xw_np = batch.xw.detach().cpu().numpy()
        num_h_list = batch.num_h.detach().cpu().tolist()
        num_u_list = batch.num_u.detach().cpu().tolist()
        g_pos = offset = 0
        for item_slot, cursor, idxs in group:
            _, g_pos, offset = Backmapper._scatter_nodes(
                xw_np, num_h_list, num_u_list, g_pos, offset,
                len(idxs), out_coords_list[item_slot], cursor,
            )

    def _partition_protein_dataset(
        self, dataset: ProteinDataset
    ) -> tuple[list[list[int]], list[int]]:
        n_items = len(dataset)
        if n_items == 0:
            return [], []
        if self.config.max_edges is not None:
            item_edges = dataset.edge_counts()
            idx_lists = list(
                EdgeBudgetBatchSampler(
                    item_edges, max_graphs=self.config.batch_size, max_edges=self.config.max_edges
                )
            )
            return idx_lists, [sum(item_edges[i] for i in idxs) for idxs in idx_lists]
        bs = self.config.batch_size
        idx_lists = [list(range(start, min(start + bs, n_items))) for start in range(0, n_items, bs)]
        return idx_lists, [0] * len(idx_lists)

    def _denoise_dataset_streaming(
        self,
        dataset: ProteinDataset,
        *,
        model: Diffuser,
        generator: torch.Generator | None = None,
        precision: str | None = None,
        start_timestep: int | None = None,
        warm_start_noise: bool = False,
        guidance_factory: Callable[[Sequence[int], GraphDataloaderItem], GuidanceFn | None] | None = None,
        on_batch_step: BatchStepCallback | None = None,
    ) -> NDArray[np.float32]:
        """Denoise ``dataset`` streaming batch-by-batch into an ``O(N_masked)`` array (O(batch) graph RAM)."""
        n_items = len(dataset)
        out_coords = np.full((n_items, 15, 3), np.nan, dtype=np.float32)
        if n_items == 0:
            return out_coords

        eff_precision = resolve_effective_precision(
            self.device, precision if precision is not None else self.config.precision
        )
        all_indexes = dataset.indexes.tolist()

        batch_iter: Iterator[GraphDataloaderItem]
        if type(dataset) is ProteinDataset:
            batch_index_lists, _ = self._partition_protein_dataset(dataset)
            total_batches = len(batch_index_lists)
            batch_iter = (collate_protein_batch(dataset, idxs) for idxs in batch_index_lists)
        else:
            dataloader = self._build_dataloader(dataset)
            total_batches = len(dataloader)
            batch_iter = iter(dataloader)

        cursor = 0
        for batch_idx, batch in enumerate(batch_iter, start=1):
            batch_len = int(batch.num_h.shape[0])
            batch_res_indices = all_indexes[cursor : cursor + batch_len]
            if type(dataset) is ProteinDataset:
                batch = _pin_batch_for_cuda(batch, self.device)

            if warm_start_noise and start_timestep is not None:
                # Forward-noise aligned previous-frame coordinates to start_timestep (SDEdit)
                batch_xw_dev = batch.xw.to(self.device)
                eps = _randn_like_with_generator(batch_xw_dev, generator)
                batch.xw = model.scheduler.add_noise_step(
                    batch_xw_dev, start_timestep, eps, batch.mask.to(self.device)
                )

            guidance_fn = (
                guidance_factory(batch_res_indices, batch) if guidance_factory is not None else None
            )
            denoised = model.sample(
                batch, device=self.device, start_timestep=start_timestep, generator=generator,
                precision=eff_precision, guidance_fn=guidance_fn,
                progress_callback=_wrap_batch_step_cb(on_batch_step, batch_idx, total_batches),
            )
            cursor = self._scatter_batch_coordinates(denoised, out_coords, cursor)

        return out_coords

    def _sample_datasets_batched(
        self,
        datasets: Sequence[ProteinDataset],
        *,
        model: Diffuser,
        primary_steps: int,
        mutates_primary_steps: bool,
        effective_precision: str,
        seeded: bool,
        partitions: Sequence[tuple[list[list[int]], list[int]]] | None = None,
        on_batch_step: BatchStepCallback | None = None,
    ) -> list[NDArray[np.float32]]:
        """Batch sub-batches across copies/frames while preserving per-sub-batch RNG draw order."""
        out_coords_list: list[NDArray[np.float32]] = [
            np.full((len(ds), 15, 3), np.nan, dtype=np.float32) for ds in datasets
        ]
        if not datasets:
            return out_coords_list

        if partitions is None:
            partitions = [self._partition_protein_dataset(ds) for ds in datasets]

        exec_plan: list[list[tuple[int, int, list[int]]]] = []
        cur_group: list[tuple[int, int, list[int]]] = []
        cur_graphs = 0
        cur_edges = 0
        max_graphs = self.config.batch_size
        max_edges = self.config.max_edges
        for k, ds in enumerate(datasets):
            if len(ds) == 0:
                continue
            idx_lists, sub_edges = partitions[k]
            cursor = 0
            for idxs, s_edges in zip(idx_lists, sub_edges, strict=True):
                g_cnt = len(idxs)
                if cur_group and (
                    cur_graphs + g_cnt > max_graphs
                    or (max_edges is not None and cur_edges + s_edges > max_edges)
                ):
                    exec_plan.append(cur_group)
                    cur_group = []
                    cur_graphs = 0
                    cur_edges = 0
                cur_group.append((k, cursor, idxs))
                cur_graphs += g_cnt
                cur_edges += s_edges
                cursor += g_cnt
        if cur_group:
            exec_plan.append(cur_group)

        if not exec_plan:
            return out_coords_list

        total_exec_batches = len(exec_plan)
        num_noise_steps = primary_steps - 1
        sample_lock_ctx = self._lock if mutates_primary_steps else contextlib.nullcontext()
        with sample_lock_ctx:
            for exec_idx, group in enumerate(exec_plan, start=1):
                sub_batches: list[GraphDataloaderItem] = []
                step_noise_parts: list[torch.Tensor] = []
                for k, _cursor, idxs in group:
                    ds_k = datasets[k]
                    b_item = collate_protein_batch(ds_k, idxs)
                    sub_batches.append(b_item)
                    if seeded and num_noise_steps > 0:
                        gen_k = ds_k.generator
                        assert gen_k is not None
                        n_nodes = int(b_item.xw.shape[0])
                        noises = [
                            torch.randn((n_nodes, 3), dtype=b_item.xw.dtype, generator=gen_k)
                            for _ in range(num_noise_steps)
                        ]
                        step_noise_parts.append(torch.stack(noises, dim=0))

                merged_batch = _pin_batch_for_cuda(merge_graph_batches(sub_batches), self.device)
                step_noise: torch.Tensor | None = (
                    torch.cat(step_noise_parts, dim=1) if step_noise_parts else None
                )
                denoised = model.sample(
                    merged_batch, device=self.device, precision=effective_precision,
                    generator=None, step_noise=step_noise,
                    progress_callback=_wrap_batch_step_cb(on_batch_step, exec_idx, total_exec_batches),
                )
                self._scatter_merged_coordinates(denoised, group, out_coords_list)

        return out_coords_list

    def _warn_isolated_single_residues(
        self, working_system: System, ca_tree: cKDTree | None, warnings_list: list[str]
    ) -> None:
        if not bool(np.any(working_system.heavy_mask)):
            return
        check_cutoff = (
            self.config.custom_model.cutoff
            if self.config.model == "C" and self.config.custom_model is not None
            else 8.0
        )
        isolated_idxs = find_isolated_single_residues(
            working_system, check_cutoff, ca_tree,
            mask=working_system.heavy_mask, include_nonfinite_ca=False,
        )
        if isolated_idxs:
            iso_msg = (
                f"Detected {len(isolated_idxs)} isolated single-residue (NTER|CTER) "
                "segment(s) with no CA neighbors within cutoff; diffusion backmapping "
                "on isolated 1-residue graphs is out-of-distribution and may produce "
                "distorted geometry."
            )
            self.logger.warning(iso_msg)
            warnings_list.append(iso_msg)

    def _run_post_sampling_stages(
        self,
        working_system: System,
        *,
        gen: torch.Generator,
        ca_tree: cKDTree | None,
        initial_caps: TerminalCaps,
        effective_precision: str,
        used_seed: int | None,
        eff_skip_sampling: bool,
        eff_skip_h: bool,
        eff_ref: RefinementConfig,
        eff_min: MinimizationConfig,
        warnings_list: list[str],
        timings: dict[str, float],
        eff_keep: bool = False,
        out_path: Path | None = None,
        eff_start_step: int | None = None,
        intermediate_files: list[str] | None = None,
        write_intermediate_fn: Callable[[System, str], None] | None = None,
        on_stage: StageCallback | None = None,
        on_refine_iter: Callable[[dict[str, Any]], None] | None = None,
        min_session_cache: dict[Any, Any] | None = None,
    ) -> BackmapReport:
        def _quality(tree: cKDTree | None) -> QualityReport:
            return check_quality(
                working_system, check_clashes=eff_ref.check_clashes,
                check_hetatm=eff_ref.check_hetatm,
                check_peptide_geometry=eff_ref.check_peptide_geometry,
                ca_tree=tree, terminal_caps=initial_caps,
            )

        # 3. Hydrogen & OXT placement
        t0 = time.perf_counter()
        if not eff_skip_h:
            update_hydrogen_coordinates(
                working_system, place_oxt=True,
                overwrite_masked_oxt=not eff_skip_sampling, terminal_caps=initial_caps,
            )
            if write_intermediate_fn is not None:
                write_intermediate_fn(working_system, "#2-ADD-HYDROGEN")
        else:
            place_oxt_atoms(
                working_system, overwrite_masked=not eff_skip_sampling, terminal_caps=initial_caps
            )
        timings["hydrogens"] = time.perf_counter() - t0
        if on_stage is not None:
            on_stage("hydrogens", {
                "skipped": eff_skip_h, "num_hydrogens": working_system.num_hydrogen_atoms,
                "elapsed": timings["hydrogens"],
            })

        # 4. Iterative structure fixing
        t0 = time.perf_counter()
        refine_iters, refine_converged = 0, True
        quality: QualityReport
        if eff_ref.enabled:
            with self._lock:
                fix_model, fix_cutoff, fix_default_steps = self._ensure_fix_model(eff_ref)
                needs_step_lock = fix_model.num_timesteps != fix_default_steps or (
                    self._effective_fix_model_name(eff_ref) == self.config.model
                    and self.config.num_timesteps is not None
                    and self.config.num_timesteps != fix_default_steps
                )
            with (self._lock if needs_step_lock else contextlib.nullcontext()):
                prev_steps = fix_model.num_timesteps
                if prev_steps != fix_default_steps:
                    fix_model.num_timesteps = fix_default_steps
                try:
                    refine_iters, refine_converged, quality = run_refinement(
                        working_system, config=eff_ref, fix_model=fix_model, fix_cutoff=fix_cutoff,
                        device=self.device, batch_size=self.config.batch_size,
                        max_edges=self.config.max_edges, precision=effective_precision,
                        generator=gen, ca_tree=ca_tree, skip_add_hydrogen=eff_skip_h,
                        keep_intermediate=eff_keep, output_path=out_path,
                        write_intermediate=(
                            write_intermediate_fn if (eff_keep and out_path is not None) else None
                        ),
                        denoise_fn=lambda ds, model, guidance_factory=None: self._denoise_dataset_streaming(
                            ds, model=model, generator=gen, precision=effective_precision,
                            guidance_factory=guidance_factory,
                        ),
                        logger=self.logger, on_iteration=on_refine_iter, terminal_caps=initial_caps,
                    )
                finally:
                    if fix_model.num_timesteps != prev_steps:
                        fix_model.num_timesteps = prev_steps
            if not refine_converged:
                if refine_iters < eff_ref.max_iterations:
                    early_msg = (
                        f"Structure refinement stopped early after {refine_iters} iteration(s) "
                        "with unresolved unfixable artifact(s)."
                    )
                    self.logger.warning(early_msg)
                    warnings_list.append(early_msg)
                else:
                    warnings_list.append(
                        f"Refinement reached max_iterations={eff_ref.max_iterations} with "
                        f"{quality.total_artifacts} unresolved artifact(s)."
                    )
        else:
            quality = _quality(ca_tree)
        timings["refine"] = time.perf_counter() - t0
        if on_stage is not None:
            on_stage("refine", {
                "skipped": not eff_ref.enabled, "iterations": refine_iters,
                "converged": refine_converged, "quality": quality, "elapsed": timings["refine"],
            })

        # 5. OpenMM energy minimization
        t0 = time.perf_counter()
        min_ran = False
        min_result: MinimizationResult | None = None
        if eff_min.enabled:
            h_ok, h_reason = _has_complete_hydrogens_for_minimization(
                working_system, skip_add_hydrogen=eff_skip_h, terminal_caps=initial_caps
            )
            if not h_ok:
                assert h_reason is not None
                self.logger.warning(h_reason)
                warnings_list.append(h_reason)
            else:
                min_extra = (
                    {"_session_cache": min_session_cache} if min_session_cache is not None else {}
                )
                min_result = minimize_energy(
                    working_system, cutoff=eff_min.cutoff, iterations=eff_min.max_iterations,
                    tolerance=eff_min.tolerance, log_interval=eff_min.log_interval,
                    ignore_existing=eff_min.ignore_existing, device=eff_min.device,
                    logger=self.logger, force_field=eff_min.force_field, solvent=eff_min.solvent,
                    ca_restraint=eff_min.ca_restraint, pbc=eff_min.pbc,
                    hetatm_obstacles=eff_min.hetatm_obstacles, **min_extra,
                )
                min_ran = True
                if min_result.skipped_single_residues > 0:
                    warnings_list.append(
                        f"Excluded {min_result.skipped_single_residues} isolated single-residue "
                        "fragment(s) from OpenMM minimization (no single-residue AMBER template); "
                        "their coordinates remain fixed."
                    )
                quality = _quality(ca_tree if eff_min.ca_restraint == "frozen" else None)
        timings["minimize"] = time.perf_counter() - t0
        if on_stage is not None and eff_min.enabled:
            on_stage("minimize", {
                "ran": min_ran, "force_field": eff_min.force_field, "solvent": eff_min.solvent,
                "initial_energy_kj": min_result.initial_energy_kj if min_result else None,
                "final_energy_kj": min_result.final_energy_kj if min_result else None,
                "platform": min_result.platform if min_result else None,
                "elapsed": timings["minimize"],
            })

        if eff_ref.strict and not quality.is_clean:
            raise RefinementError(
                f"Structure quality check failed in strict mode with {quality.total_artifacts} "
                f"artifact(s) and {quality.num_unfixable_ca_clashes} unfixable CA clash(es) "
                f"(clashes={quality.num_clashes}, penetrations={quality.num_ring_penetrations}, "
                f"chirality={quality.num_chirality_errors}, peptide={quality.num_peptide_errors}, "
                f"bonds={quality.num_bond_errors})."
            )

        # 6. Write output
        t0 = time.perf_counter()
        if out_path is not None:
            self.write_system(working_system, out_path)
        timings["write"] = time.perf_counter() - t0
        if on_stage is not None and out_path is not None:
            on_stage("write", {"output_path": str(out_path), "elapsed": timings["write"]})

        return BackmapReport(
            model=self.config.model, fix_model=self._effective_fix_model_name(eff_ref),
            device=str(self.device), precision=effective_precision, seed=used_seed,
            warm_start_step_used=eff_start_step, num_frames=1,
            refinement_iterations=refine_iters, refinement_converged=refine_converged,
            minimization_ran=min_ran,
            minimization_initial_energy_kj=min_result.initial_energy_kj if min_result else None,
            minimization_final_energy_kj=min_result.final_energy_kj if min_result else None,
            timings_s={k: round(v, 4) for k, v in timings.items()}, quality=quality,
            warnings=warnings_list,
            intermediate_files=intermediate_files if intermediate_files is not None else [],
        )

    def load_system(self, input_path: str | Path) -> System:
        path = validate_input_path(input_path)
        if path.exists() and path.is_dir():
            raise InputFileError(f"Input path is a directory: '{path}'")
        try:
            system = load_systems_from_path(
                path, logger=self.logger, all_models=False,
                chain_break_cutoff=self.config.chain_break_cutoff,
            )[0]
        except InputFileError:
            raise
        except FileNotFoundError as exc:
            raise InputFileError(f"No such file or directory: '{path}'") from exc

        if len(system) == 0:
            raise InputFileError(f"Input file contains no valid residues: '{path}'")
        return system

    def write_system(self, system: System, output_path: str | Path, suffix: str = "") -> Path:
        target = make_intermediate_path(validate_output_path(output_path), suffix)
        return write_systems_to_path(target, system)

    def _sequential_min_cache_kw(
        self, min_session_cache: dict[Any, Any] | None
    ) -> dict[str, Any]:
        if "backmap_with_report" not in self.__dict__ and min_session_cache is not None:
            return {"_min_session_cache": min_session_cache}
        return {}

    def _resolve_keep(self, keep_intermediate_files: bool | None) -> bool:
        return (
            self.config.keep_intermediate_files
            if keep_intermediate_files is None
            else bool(keep_intermediate_files)
        )

    def backmap_with_report(
        self,
        system: System,
        *,
        inplace: bool = False,
        seed: int | None = None,
        ignore_existing: bool | None = None,
        skip_sampling: bool | None = None,
        skip_add_hydrogen: bool | None = None,
        refinement: RefinementConfig | None = None,
        minimization: MinimizationConfig | None = None,
        keep_intermediate_files: bool | None = None,
        output_path: str | Path | None = None,
        warm_start_from: System | None = None,
        warm_start_step: int | None = None,
        on_stage: StageCallback | None = None,
        on_batch_step: BatchStepCallback | None = None,
        on_refine_iter: Callable[[dict[str, Any]], None] | None = None,
        _min_session_cache: dict[Any, Any] | None = None,
    ) -> tuple[System, BackmapReport]:
        out_path = validate_output_path(output_path) if output_path is not None else None
        if len(system) == 0:
            raise ConfigurationError("Input system contains no residues.")
        if warm_start_step is not None and not is_positive_int(warm_start_step):
            raise ConfigurationError(
                f"warm_start_step must be a positive integer or None, got {warm_start_step!r}."
            )

        eff_ignore, eff_skip_sampling, eff_skip_h, eff_ref, eff_min = self._resolve_flags(
            ignore_existing, skip_sampling, skip_add_hydrogen, refinement, minimization
        )
        eff_keep = self._resolve_keep(keep_intermediate_files)

        # Upfront OpenMM availability check before spending time on sampling
        _require_openmm_if_enabled(eff_min)

        # Fresh per-call local generator (zero global RNG mutation, per-call determinism)
        used_seed: int | None = validate_seed(seed) if seed is not None else self.config.seed
        gen = self._make_generator(used_seed, device=self.device)

        working_system = system if inplace else system.clone()
        timings = _empty_timings()
        warnings_list: list[str] = []
        intermediate_files: list[str] = []
        effective_precision = self._effective_precision(warnings_list)

        # 1. Setup
        initial_caps, ca_tree, timings["setup"] = self._prepare_system(
            working_system, eff_ignore=eff_ignore,
            build_tree=(not eff_skip_sampling or eff_ref.enabled), warnings_list=warnings_list,
        )

        if eff_skip_sampling and bool(np.any(working_system.heavy_mask)) and eff_ref.enabled:
            skip_msg = (
                "skip_sampling=True on input with missing heavy atoms; refinement will still "
                "sample residues with incomplete geometry unless refinement is disabled."
            )
            self.logger.warning(skip_msg)
            warnings_list.append(skip_msg)

        def _write_inter(sys_obj: System, suffix: str) -> None:
            if eff_keep and out_path is not None:
                intermediate_files.append(str(self.write_system(sys_obj, out_path, suffix=suffix)))

        # 2. Sampling
        t0 = time.perf_counter()
        eff_start_step: int | None = None
        warm_started = False
        sampling_indexes = np.flatnonzero(working_system.heavy_mask)
        if not eff_skip_sampling and len(sampling_indexes) > 0:
            primary_model, primary_cutoff, primary_steps, mutates_primary_steps = (
                self._acquire_primary_model_info()
            )
            init_local = None
            warm_noise = False
            if warm_start_from is not None and warm_start_step is not None:
                requested_warm_step = int(warm_start_step)
                aligned = align_previous_frame_to_ca(warm_start_from, working_system, sampling_indexes)
                if aligned is not None:
                    slot_mask = _TARGET_HEAVY_SLOT_MASK[working_system.residue_types[sampling_indexes]]
                    if np.isfinite(aligned[slot_mask]).all():
                        init_local = aligned
                        if requested_warm_step > primary_steps:
                            ws_msg = (
                                f"warm_start_step={requested_warm_step} exceeds model "
                                f"num_timesteps={primary_steps}; clamping to {primary_steps}."
                            )
                            self.logger.warning(ws_msg)
                            warnings_list.append(ws_msg)
                            eff_start_step = primary_steps
                        else:
                            eff_start_step = requested_warm_step
                        warm_noise = warm_started = True
            dataset = _build_sampling_dataset(
                working_system, primary_cutoff, sampling_indexes, ca_tree, gen,
                noise=init_local is None, init_coords=init_local,
            )
            with (self._lock if mutates_primary_steps else contextlib.nullcontext()):
                new_coords = self._denoise_dataset_streaming(
                    dataset, model=primary_model, generator=gen, precision=effective_precision,
                    start_timestep=eff_start_step, warm_start_noise=warm_noise,
                    on_batch_step=on_batch_step,
                )
            _apply_sampled_coords(working_system, sampling_indexes, new_coords, initial_caps)
            _write_inter(working_system, "#1-SAMPLING")
        elif not eff_skip_sampling:
            # Ensure missing OXT on C-termini is still placed cleanly
            place_oxt_atoms(working_system, terminal_caps=initial_caps)
            _write_inter(working_system, "#1-SAMPLING")

        timings["sample"] = time.perf_counter() - t0
        if on_stage is not None:
            on_stage("sample", {
                "sampled_residues": int(len(sampling_indexes)) if not eff_skip_sampling else 0,
                "elapsed": timings["sample"], "model": self.config.model,
                "device": str(self.device), "warm_started": warm_started,
                "warm_start_step": eff_start_step,
            })

        report = self._run_post_sampling_stages(
            working_system, gen=gen, ca_tree=ca_tree, initial_caps=initial_caps,
            effective_precision=effective_precision, used_seed=used_seed,
            eff_skip_sampling=eff_skip_sampling, eff_skip_h=eff_skip_h, eff_ref=eff_ref,
            eff_min=eff_min, eff_keep=eff_keep, out_path=out_path, warnings_list=warnings_list,
            timings=timings, eff_start_step=eff_start_step, intermediate_files=intermediate_files,
            write_intermediate_fn=_write_inter, on_stage=on_stage, on_refine_iter=on_refine_iter,
            min_session_cache=_min_session_cache,
        )
        self.last_report = report
        return working_system, report

    def backmap(
        self,
        system: System,
        *,
        inplace: bool = False,
        seed: int | None = None,
        ignore_existing: bool | None = None,
        skip_sampling: bool | None = None,
        skip_add_hydrogen: bool | None = None,
        refinement: RefinementConfig | None = None,
        minimization: MinimizationConfig | None = None,
        keep_intermediate_files: bool | None = None,
        output_path: str | Path | None = None,
    ) -> System:
        return self.backmap_with_report(
            system, inplace=inplace, seed=seed, ignore_existing=ignore_existing,
            skip_sampling=skip_sampling, skip_add_hydrogen=skip_add_hydrogen,
            refinement=refinement, minimization=minimization,
            keep_intermediate_files=keep_intermediate_files, output_path=output_path,
        )[0]

    def backmap_file(
        self,
        input_path: str | Path,
        output_path: str | Path,
        *,
        seed: int | None = None,
        ignore_existing: bool | None = None,
        skip_sampling: bool | None = None,
        skip_add_hydrogen: bool | None = None,
        refinement: RefinementConfig | None = None,
        minimization: MinimizationConfig | None = None,
        keep_intermediate_files: bool | None = None,
        num_samples: int = 1,
        on_stage: StageCallback | None = None,
        on_batch_step: BatchStepCallback | None = None,
        on_refine_iter: Callable[[dict[str, Any]], None] | None = None,
        on_sample: Callable[[int, int, BackmapReport], None] | None = None,
    ) -> System:
        out_path = validate_output_path(output_path)
        in_path = validate_input_path(input_path)
        if not is_positive_int(num_samples):
            raise ConfigurationError(f"num_samples must be a positive integer, got {num_samples!r}")
        num_samples = int(num_samples)
        base_seed = validate_seed(seed) if seed is not None else self.config.seed

        io_t0 = time.perf_counter()
        system = self.load_system(in_path)
        io_elapsed = time.perf_counter() - io_t0

        if on_stage is not None:
            on_stage("load", {
                "input_path": str(in_path), "chains": system.num_chains,
                "residues": len(system),
                "hetatms": len(system.hetatm_records) if system.hetatm_records else 0,
                "elapsed": io_elapsed,
            })

        if num_samples == 1:
            result, report = self.backmap_with_report(
                system, inplace=True, seed=base_seed, ignore_existing=ignore_existing,
                skip_sampling=skip_sampling, skip_add_hydrogen=skip_add_hydrogen,
                refinement=refinement, minimization=minimization,
                keep_intermediate_files=keep_intermediate_files, output_path=out_path,
                on_stage=on_stage, on_batch_step=on_batch_step, on_refine_iter=on_refine_iter,
            )
            report.timings_s["setup"] = round(report.timings_s.get("setup", 0.0) + io_elapsed, 4)
            self.last_report = report
            return result

        # Ensemble generation: K distinct samples into a multi-MODEL output file
        if self._resolve_keep(keep_intermediate_files):
            self.logger.warning(
                "Intermediate files (-k/--keep) are not written in multi-sample (--num-samples > 1) mode."
            )
        eff_ignore, eff_skip_sampling, eff_skip_h, eff_ref, eff_min = self._resolve_flags(
            ignore_existing, skip_sampling, skip_add_hydrogen, refinement, minimization
        )
        _require_openmm_if_enabled(eff_min)

        samples: list[System] = []
        acc = _ReportAccumulator(total_timings=_empty_timings(setup=io_elapsed))
        has_sampling_targets = len(system) > 0 and (eff_ignore or bool(np.any(system.heavy_mask)))
        min_session_cache: dict[Any, Any] | None = {} if eff_min.enabled else None
        try:
            if (
                "backmap_with_report" in self.__dict__
                or eff_skip_sampling
                or not has_sampling_targets
            ):
                extra_kw = self._sequential_min_cache_kw(min_session_cache)
                for k in range(num_samples):
                    sys_k, rep_k = self.backmap_with_report(
                        system, inplace=False, seed=_offset_seed(base_seed, k),
                        ignore_existing=ignore_existing, skip_sampling=skip_sampling,
                        skip_add_hydrogen=skip_add_hydrogen, refinement=refinement,
                        minimization=minimization, keep_intermediate_files=False,
                        output_path=None, on_batch_step=on_batch_step, **extra_kw,
                    )
                    samples.append(sys_k)
                    acc.add(rep_k)
                    if on_sample is not None:
                        on_sample(k + 1, num_samples, rep_k)
            else:
                # Cross-sample batched Stage 2 sampling with exact per-sample RNG parity
                base_sys = system.clone()
                base_warnings: list[str] = []
                effective_precision = self._effective_precision(base_warnings)
                initial_caps, ca_tree, setup_elapsed = self._prepare_system(
                    base_sys, eff_ignore=eff_ignore, build_tree=True, warnings_list=base_warnings
                )

                sampling_indexes = np.flatnonzero(base_sys.heavy_mask)
                sample_seeds = [_offset_seed(base_seed, k) for k in range(num_samples)]
                sample_gens = [self._make_generator(s, device=self.device) for s in sample_seeds]

                t_samp0 = time.perf_counter()
                primary_model, primary_cutoff, primary_steps, mutates_primary_steps = (
                    self._acquire_primary_model_info()
                )
                template_ds = _build_sampling_dataset(
                    base_sys, primary_cutoff, sampling_indexes, ca_tree, sample_gens[0], noise=True
                )
                datasets: list[ProteinDataset] = [template_ds]
                for k in range(1, num_samples):
                    ds_k = copy.copy(template_ds)
                    ds_k.generator = sample_gens[k]
                    datasets.append(ds_k)
                coords_list = self._sample_datasets_batched(
                    datasets, model=primary_model, primary_steps=primary_steps,
                    mutates_primary_steps=mutates_primary_steps,
                    effective_precision=effective_precision, seeded=(base_seed is not None),
                    partitions=[self._partition_protein_dataset(template_ds)] * num_samples,
                    on_batch_step=on_batch_step,
                )
                sample_elapsed = time.perf_counter() - t_samp0

                for k in range(num_samples):
                    sys_k = base_sys.clone()
                    _apply_sampled_coords(sys_k, sampling_indexes, coords_list[k], initial_caps)
                    rep_k = self._run_post_sampling_stages(
                        sys_k, gen=sample_gens[k], ca_tree=ca_tree, initial_caps=initial_caps,
                        effective_precision=effective_precision, used_seed=sample_seeds[k],
                        eff_skip_sampling=eff_skip_sampling, eff_skip_h=eff_skip_h,
                        eff_ref=eff_ref, eff_min=eff_min, warnings_list=list(base_warnings),
                        timings=_empty_timings(
                            setup=setup_elapsed / num_samples, sample=sample_elapsed / num_samples
                        ),
                        min_session_cache=min_session_cache,
                    )
                    samples.append(sys_k)
                    acc.add(rep_k)
                    if on_sample is not None:
                        on_sample(k + 1, num_samples, rep_k)
        finally:
            if min_session_cache is not None:
                min_session_cache.clear()

        assert acc.last_report is not None
        last = acc.last_report
        self.last_report = acc.finalize_output(
            out_path, samples, model=last.model, fix_model=last.fix_model, device=last.device,
            precision=last.precision, seed=base_seed, warm_start_step_used=last.warm_start_step_used,
            intermediate_files=last.intermediate_files,
        )
        return samples[-1]

    def _flush_batched_work(
        self, items: Sequence[_FrameWorkItem], *, primary_model: Diffuser | None,
        primary_steps: int, mutates_primary_steps: bool, effective_precision: str,
        seeded: bool, eff_skip_sampling: bool, eff_skip_h: bool, eff_ref: RefinementConfig,
        eff_min: MinimizationConfig, min_session_cache: dict[Any, Any] | None,
        results: list[System], acc: _ReportAccumulator,
        on_frame: Callable[[int, int, BackmapReport], None] | None,
    ) -> None:
        sampled_items = [
            it for it in items if it.dataset is not None and it.partition is not None
        ]
        sampled_datasets = [it.dataset for it in sampled_items if it.dataset is not None]
        sampled_parts = [it.partition for it in sampled_items if it.partition is not None]
        total_sampled_graphs = sum(len(ds) for ds in sampled_datasets)

        chunk_sample_elapsed = 0.0
        if sampled_datasets:
            assert primary_model is not None
            t_samp0 = time.perf_counter()
            coords_list = self._sample_datasets_batched(
                sampled_datasets, model=primary_model, primary_steps=primary_steps,
                mutates_primary_steps=mutates_primary_steps,
                effective_precision=effective_precision, seeded=seeded, partitions=sampled_parts,
            )
            chunk_sample_elapsed = time.perf_counter() - t_samp0
            for item, coords in zip(sampled_items, coords_list, strict=True):
                _apply_sampled_coords(item.system, item.sampling_indexes, coords, item.initial_caps)

        for item in items:
            if len(item.sampling_indexes) == 0:
                t_oxt0 = time.perf_counter()
                place_oxt_atoms(item.system, terminal_caps=item.initial_caps)
                f_sample_elapsed = time.perf_counter() - t_oxt0
            else:
                f_sample_elapsed = chunk_sample_elapsed * (
                    len(item.sampling_indexes) / max(1, total_sampled_graphs)
                )

            rep = self._run_post_sampling_stages(
                item.system, gen=item.generator, ca_tree=item.ca_tree,
                initial_caps=item.initial_caps, effective_precision=effective_precision,
                used_seed=item.seed, eff_skip_sampling=eff_skip_sampling, eff_skip_h=eff_skip_h,
                eff_ref=eff_ref, eff_min=eff_min, warnings_list=item.warnings,
                timings=_empty_timings(setup=item.setup_elapsed, sample=f_sample_elapsed),
                min_session_cache=min_session_cache,
            )
            results.append(item.system)
            acc.add(rep)
            if on_frame is not None:
                on_frame(item.pos + 1, 0, rep)

    def backmap_trajectory(
        self,
        topology_path: str | Path,
        output_path: str | Path,
        *,
        trajectory_path: str | Path | None = None,
        start: int = 0,
        stop: int | None = None,
        stride: int = 1,
        temporal_coherence: bool = False,
        warm_start_step: int | None = 8,
        seed: int | None = None,
        ignore_existing: bool | None = None,
        skip_sampling: bool | None = None,
        skip_add_hydrogen: bool | None = None,
        refinement: RefinementConfig | None = None,
        minimization: MinimizationConfig | None = None,
        on_frame: Callable[[int, int, BackmapReport], None] | None = None,
    ) -> tuple[list[System], BackmapReport]:
        """Backmap all frames of a multi-MODEL structure or MD trajectory reusing loaded weights."""
        out_path = validate_output_path(output_path)
        if not is_non_negative_int(start):
            raise ConfigurationError(f"start must be an integer >= 0, got {start!r}")
        if not is_positive_int(stride):
            raise ConfigurationError(f"stride must be an integer >= 1, got {stride!r}")
        if stop is not None and not is_non_negative_int(stop):
            raise ConfigurationError(f"stop must be an integer >= 0 or None, got {stop!r}")
        if warm_start_step is not None and not is_positive_int(warm_start_step):
            raise ConfigurationError(
                f"warm_start_step must be a positive integer or None, got {warm_start_step!r}."
            )
        base_seed = validate_seed(seed) if seed is not None else self.config.seed
        eff_warm_step: int | None = (
            8
            if (temporal_coherence and warm_start_step is None)
            else (int(warm_start_step) if warm_start_step is not None else None)
        )
        eff_ignore, eff_skip_sampling, eff_skip_h, eff_ref, eff_min = self._resolve_flags(
            ignore_existing, skip_sampling, skip_add_hydrogen, refinement, minimization
        )
        if self.config.keep_intermediate_files:
            self.logger.warning(
                "Intermediate files (-k/--keep) are not written in trajectory (--all-models / -t) mode."
            )
        t_start = time.perf_counter()
        results: list[System] = []
        prev_sys: System | None = None
        acc = _ReportAccumulator()

        frame_iter = iter_trajectory_frames(
            topology_path, trajectory_path=trajectory_path, start=int(start),
            stop=int(stop) if stop is not None else None, stride=int(stride),
            chain_break_cutoff=self.config.chain_break_cutoff, logger=self.logger,
        )
        _require_openmm_if_enabled(eff_min)

        min_session_cache: dict[Any, Any] | None = {} if eff_min.enabled else None
        try:
            if (
                temporal_coherence
                or "backmap_with_report" in self.__dict__
                or eff_skip_sampling
            ):
                extra_kw = self._sequential_min_cache_kw(min_session_cache)
                for pos, (_frame_idx, frame_sys) in enumerate(frame_iter):
                    out_sys, rep = self.backmap_with_report(
                        frame_sys, inplace=True, seed=_offset_seed(base_seed, pos),
                        ignore_existing=ignore_existing, skip_sampling=skip_sampling,
                        skip_add_hydrogen=skip_add_hydrogen, refinement=refinement,
                        minimization=minimization, keep_intermediate_files=False, output_path=None,
                        warm_start_from=prev_sys if temporal_coherence else None,
                        warm_start_step=(
                            eff_warm_step if (temporal_coherence and prev_sys is not None) else None
                        ),
                        **extra_kw,
                    )
                    results.append(out_sys)
                    prev_sys = out_sys
                    acc.add(rep)
                    if on_frame is not None:
                        on_frame(pos + 1, 0, rep)
            else:
                effective_precision = self._effective_precision()
                primary_model: Diffuser | None = None
                primary_cutoff, primary_steps, mutates_primary_steps = 8.0, 0, False
                max_graphs, max_edges = self.config.batch_size, self.config.max_edges
                chunk: list[_FrameWorkItem] = []
                chunk_graphs = chunk_edges = 0

                def _flush() -> None:
                    nonlocal chunk, chunk_graphs, chunk_edges
                    self._flush_batched_work(
                        chunk, primary_model=primary_model, primary_steps=primary_steps,
                        mutates_primary_steps=mutates_primary_steps,
                        effective_precision=effective_precision, seeded=base_seed is not None,
                        eff_skip_sampling=eff_skip_sampling, eff_skip_h=eff_skip_h,
                        eff_ref=eff_ref, eff_min=eff_min, min_session_cache=min_session_cache,
                        results=results, acc=acc, on_frame=on_frame,
                    )
                    chunk, chunk_graphs, chunk_edges = [], 0, 0

                for pos, (_frame_idx, frame_sys) in enumerate(frame_iter):
                    if len(frame_sys) == 0:
                        raise ConfigurationError("Input system contains no residues.")
                    frame_seed = _offset_seed(base_seed, pos)
                    gen_k = self._make_generator(frame_seed, device=self.device)
                    frame_warnings: list[str] = []
                    self._effective_precision(frame_warnings)
                    initial_caps, ca_tree, setup_elapsed = self._prepare_system(
                        frame_sys, eff_ignore=eff_ignore, build_tree=True, warnings_list=frame_warnings
                    )

                    sampling_indexes = np.flatnonzero(frame_sys.heavy_mask)
                    ds_k: ProteinDataset | None = None
                    part_k: tuple[list[list[int]], list[int]] | None = None
                    frame_graphs, frame_edges = int(len(sampling_indexes)), 0
                    if frame_graphs > 0:
                        if primary_model is None:
                            primary_model, primary_cutoff, primary_steps, mutates_primary_steps = (
                                self._acquire_primary_model_info()
                            )
                        ds_k = _build_sampling_dataset(
                            frame_sys, primary_cutoff, sampling_indexes, ca_tree, gen_k, noise=True
                        )
                        part_k = self._partition_protein_dataset(ds_k)
                        frame_edges = sum(part_k[1])

                    if chunk and (
                        chunk_graphs + frame_graphs > max_graphs
                        or (max_edges is not None and chunk_edges + frame_edges > max_edges)
                        or len(chunk) >= max_graphs
                    ):
                        _flush()

                    chunk.append(_FrameWorkItem(
                        pos=pos, system=frame_sys, generator=gen_k, seed=frame_seed,
                        initial_caps=initial_caps, ca_tree=ca_tree,
                        sampling_indexes=sampling_indexes, dataset=ds_k, partition=part_k,
                        warnings=frame_warnings, setup_elapsed=setup_elapsed,
                    ))
                    chunk_graphs += frame_graphs
                    chunk_edges += frame_edges

                if chunk:
                    _flush()
        finally:
            if min_session_cache is not None:
                min_session_cache.clear()

        if not results:
            raise InputFileError("Selected trajectory slice contains zero frames.")
        loop_elapsed = time.perf_counter() - t_start
        non_setup = sum(
            acc.total_timings[k] for k in ("sample", "hydrogens", "refine", "minimize")
        )
        acc.total_timings["setup"] = max(acc.total_timings["setup"], loop_elapsed - non_setup)

        agg_report = acc.finalize_output(
            out_path, results, model=self.config.model,
            fix_model=self._effective_fix_model_name(eff_ref),
            device=str(self.device), precision=self._effective_precision(),
            seed=base_seed, warm_start_step_used=acc.last_warm_step_used,
        )
        self.last_report = agg_report
        return results, agg_report


__all__ = [
    "Backmapper", "CGBackError", "CheckpointLoadError", "CheckpointNotFoundError",
    "ConfigurationError", "DeviceError", "EnergyMinimizationError", "InputFileError",
    "InputFormatError", "MinimizationError", "ModelLoadError", "OutputFormatError",
    "RefinementError", "UnsupportedFormatError", "is_openmm_available", "openmm_enabled",
    "validate_input_path", "validate_output_path",
]
