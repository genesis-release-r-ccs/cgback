"""Reusable, thread-safe Backmapper engine for CGBack."""

from __future__ import annotations

import contextlib
import logging
import os
import socket
import threading
import time
from collections.abc import Callable, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from scipy.spatial import cKDTree
from torch.utils.data import DataLoader

from cgback.config import (
    BackmapConfig,
    CustomModelConfig,
    MinimizationConfig,
    RefinementConfig,
    structure_format_from_path,
    validate_input_path,
    validate_output_path,
)
from cgback.dataloader import GraphDataloaderItem, collate_fn
from cgback.dataset import EdgeBudgetBatchSampler, ProteinDataset
from cgback.diffuser import Diffuser, GuidanceFn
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
    make_intermediate_path,
    system_from_cif_path,
    system_from_pdb_path,
    write_cif_from_system,
    write_cif_models,
    write_pdb_from_system,
    write_pdb_models,
)
from cgback.refinement import BackmapReport, QualityReport, check_quality, run_refinement
from cgback.system import System
from cgback.topology import HEAVY_ATOM_TYPE_ENCODER, NUM_HEAVY_SLOTS, RESIDUE_TYPE_DECODER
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

BatchStepCallback = Callable[[int, int, int, int], None]
StageCallback = Callable[[str, dict[str, Any]], None]


def _resolve_openmm_enabled() -> bool:
    if openmm_enabled != _INITIAL_OPENMM_ENABLED:
        return bool(openmm_enabled)
    return is_openmm_available()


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


class Backmapper:
    """Reusable, thread-safe coarse-grained to all-atom backmapping engine.

    Library-safe by default: does not mutate global RNGs or attach handlers to
    root/package loggers. Pass a :class:`BackmapConfig` or keyword arguments.
    """

    def __init__(
        self,
        config: BackmapConfig | None = None,
        *,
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
        keep_intermediate_files: bool = False,
        chain_break_cutoff: float = 4.5,
        refinement: RefinementConfig | None = None,
        minimization: MinimizationConfig | None = None,
        custom_model: CustomModelConfig | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        if config is None:
            config = BackmapConfig(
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

        self.config: BackmapConfig = config
        self.device: torch.device = (
            config.device if isinstance(config.device, torch.device) else torch.device(config.device)
        )
        self.logger: logging.Logger = logger if logger is not None else logging.getLogger(__name__)

        # Fail fast if minimization is enabled but OpenMM is not installed
        if config.minimization.enabled and not _resolve_openmm_enabled():
            raise MinimizationError(
                "Please install cgback with OpenMM support to perform energy minimization."
            )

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
        self._generator: torch.Generator | None = self._make_generator(config.seed)

        self.logger.debug(
            f"Backmapper initialized ({_safe_user()}@{_safe_hostname()} "
            f"{datetime.now().strftime('%Y-%m-%d@%H:%M:%S')})"
        )

    @staticmethod
    def _make_generator(seed: int | None) -> torch.Generator | None:
        if seed is None:
            return None
        gen = torch.Generator(device="cpu")
        gen.manual_seed(int(seed))
        return gen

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
                    self.config.model,
                    self.device,
                    custom_model=self.config.custom_model,
                    requested_timesteps=self.config.num_timesteps,
                    compile_model=self.config.compile_model,
                    logger=self.logger,
                )
                self.model = model
                self.cutoff = cutoff
                self._default_timesteps = default_steps
            return self.model, self.cutoff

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
                    fix_name,
                    self.device,
                    custom_model=self.config.custom_model if fix_name == "C" else None,
                    requested_timesteps=None,
                    compile_model=self.config.compile_model,
                    logger=self.logger,
                )
                self._fix_model = model
                self._fix_model_name = fix_name
                self._fix_cutoff = cutoff
                self._fix_default_timesteps = fix_steps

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
            self.model = None
            self.cutoff = None
            self._default_timesteps = None
            self._fix_model = None
            self._fix_model_name = None
            self._fix_cutoff = None
            self._fix_default_timesteps = None
            release_device_memory(self.device)
        self.logger.info("Unloaded diffusion model(s)")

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

    def _build_dataloader(self, dataset: ProteinDataset) -> DataLoader:
        pin = self.device.type == "cuda"
        # Pass an isolated Generator so PyTorch DataLoader never mutates the global torch RNG
        dl_gen = torch.Generator(device="cpu").manual_seed(0)
        if self.config.max_edges is not None:
            sampler = EdgeBudgetBatchSampler(
                dataset.edge_counts(),
                max_graphs=self.config.batch_size,
                max_edges=self.config.max_edges,
            )
            return DataLoader(
                dataset,
                batch_sampler=sampler,
                collate_fn=collate_fn,
                pin_memory=pin,
                generator=dl_gen,
            )
        return DataLoader(
            dataset,
            batch_size=self.config.batch_size,
            shuffle=False,
            drop_last=False,
            collate_fn=collate_fn,
            pin_memory=pin,
            generator=dl_gen,
        )

    @staticmethod
    def _scatter_batch_coordinates(
        batch: GraphDataloaderItem,
        out_coords: NDArray[np.float32],
        start_idx: int,
    ) -> int:
        xw_np = batch.xw.detach().cpu().numpy()
        num_h_list = batch.num_h.detach().cpu().tolist()
        num_u_list = batch.num_u.detach().cpu().tolist()
        res_idx = start_idx
        offset = 0
        for n_h, n_u in zip(num_h_list, num_u_list, strict=True):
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
        return res_idx

    def _denoise_dataset_streaming(
        self,
        dataset: ProteinDataset,
        *,
        model: Diffuser,
        generator: torch.Generator | None = None,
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

        dataloader = self._build_dataloader(dataset)
        total_batches = len(dataloader)
        cursor = 0
        all_indexes = dataset.indexes.tolist()

        for batch_idx, batch in enumerate(dataloader, start=1):
            batch_len = int(batch.num_h.shape[0])
            batch_res_indices = all_indexes[cursor : cursor + batch_len]

            if warm_start_noise and start_timestep is not None:
                # Forward-noise aligned previous-frame coordinates to start_timestep (SDEdit)
                if generator is not None:
                    eps = torch.randn(batch.xw.shape, dtype=batch.xw.dtype, generator=generator)
                else:
                    eps = torch.randn_like(batch.xw)
                batch.xw = model.scheduler.add_noise_step(
                    batch.xw.to(self.device),
                    start_timestep,
                    eps.to(self.device),
                    batch.mask.to(self.device),
                )

            guidance_fn = (
                guidance_factory(batch_res_indices, batch) if guidance_factory is not None else None
            )
            step_cb = (
                (lambda cur_s, tot_s, b=batch_idx: on_batch_step(b, total_batches, cur_s, tot_s))
                if on_batch_step is not None
                else None
            )

            denoised = model.sample(
                batch,
                device=self.device,
                start_timestep=start_timestep,
                generator=generator,
                precision=self.config.precision,
                guidance_fn=guidance_fn,
                progress_callback=step_cb,
            )
            cursor = self._scatter_batch_coordinates(denoised, out_coords, cursor)

        return out_coords

    def load_system(self, input_path: str | Path) -> System:
        path = validate_input_path(input_path)
        fmt = structure_format_from_path(path)
        try:
            if fmt == "pdb":
                system = system_from_pdb_path(
                    path,
                    logger=self.logger,
                    chain_break_cutoff=self.config.chain_break_cutoff,
                )
            else:
                system = system_from_cif_path(
                    path,
                    logger=self.logger,
                    chain_break_cutoff=self.config.chain_break_cutoff,
                )
        except FileNotFoundError as exc:
            raise InputFileError(f"No such file or directory: '{path}'") from exc

        if len(system) == 0:
            raise InputFileError(f"Input file contains no valid residues: '{path}'")
        return system

    def write_system(
        self,
        system: System,
        output_path: str | Path,
        suffix: str = "",
    ) -> Path:
        out_path = validate_output_path(output_path)
        target = make_intermediate_path(out_path, suffix)
        fmt = structure_format_from_path(target)
        if fmt == "pdb":
            write_pdb_from_system(target, system)
        else:
            write_cif_from_system(target, system)
        return target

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
    ) -> tuple[System, BackmapReport]:
        if output_path is not None:
            out_path: Path | None = validate_output_path(output_path)
        else:
            out_path = None
        if len(system) == 0:
            raise ConfigurationError("Input system contains no residues.")

        eff_ignore = self.config.ignore_existing if ignore_existing is None else bool(ignore_existing)
        eff_skip_sampling = self.config.skip_sampling if skip_sampling is None else bool(skip_sampling)
        eff_skip_h = self.config.skip_add_hydrogen if skip_add_hydrogen is None else bool(skip_add_hydrogen)
        eff_ref = self.config.refinement if refinement is None else refinement
        eff_min = self.config.minimization if minimization is None else minimization
        eff_keep = (
            self.config.keep_intermediate_files
            if keep_intermediate_files is None
            else bool(keep_intermediate_files)
        )

        # Upfront OpenMM availability check before spending time on sampling
        if eff_min.enabled and not _resolve_openmm_enabled():
            raise MinimizationError(
                "Please install cgback with OpenMM support to perform energy minimization."
            )

        # Local per-call or instance generator (zero global RNG mutation!)
        if seed is not None:
            gen: torch.Generator | None = self._make_generator(seed)
            used_seed: int | None = int(seed)
        else:
            gen = self._generator
            used_seed = self.config.seed

        working_system = system if inplace else system.clone()
        timings: dict[str, float] = {
            "setup": 0.0,
            "sample": 0.0,
            "hydrogens": 0.0,
            "refine": 0.0,
            "minimize": 0.0,
            "write": 0.0,
        }
        warnings_list: list[str] = []
        intermediate_files: list[str] = []

        # 1. Setup
        t0 = time.perf_counter()
        if eff_ignore:
            self._apply_ignore_existing(working_system)

        ca_tree: cKDTree | None = None
        if not eff_skip_sampling or eff_ref.enabled:
            ca_tree = self._build_ca_tree(working_system)
        timings["setup"] = time.perf_counter() - t0

        def _write_inter(sys_obj: System, suffix: str) -> None:
            if eff_keep and out_path is not None:
                written_p = self.write_system(sys_obj, out_path, suffix=suffix)
                intermediate_files.append(str(written_p))

        # 2. Sampling
        t0 = time.perf_counter()
        uses_shared_gen = gen is not None and gen is self._generator
        sampling_indexes = np.flatnonzero(working_system.heavy_mask)
        if not eff_skip_sampling and len(sampling_indexes) > 0:
            with self._lock:
                primary_model, primary_cutoff = self._ensure_primary_model()
                primary_steps = int(primary_model.num_timesteps)
                mutates_primary_steps = (
                    self.config.num_timesteps is not None
                    and self._default_timesteps is not None
                    and self.config.num_timesteps != self._default_timesteps
                )
            init_local = None
            eff_start_step: int | None = None
            warm_noise = False
            if warm_start_from is not None and warm_start_step is not None:
                aligned = align_previous_frame_to_ca(warm_start_from, working_system, sampling_indexes)
                if aligned is not None:
                    slot_mask = _TARGET_HEAVY_SLOT_MASK[
                        working_system.residue_types[sampling_indexes]
                    ]
                    if np.isfinite(aligned[slot_mask]).all():
                        init_local = aligned
                        eff_start_step = max(
                            1, min(int(warm_start_step), primary_steps)
                        )
                        warm_noise = True
            try:
                dataset = ProteinDataset(
                    working_system,
                    primary_cutoff,
                    indexes=sampling_indexes,
                    noise=init_local is None,
                    tree=ca_tree,
                    generator=gen,
                    init_coords=init_local,
                )
            except ValueError as exc:
                raise InputFileError(str(exc)) from exc

            sample_lock_ctx = (
                self._lock
                if (uses_shared_gen or mutates_primary_steps)
                else contextlib.nullcontext()
            )
            with sample_lock_ctx:
                new_coords = self._denoise_dataset_streaming(
                    dataset,
                    model=primary_model,
                    generator=gen,
                    start_timestep=eff_start_step,
                    warm_start_noise=warm_noise,
                    on_batch_step=on_batch_step,
                )
            new_coords += working_system.heavy_coordinates[sampling_indexes, 1:2, :]
            working_system.heavy_coordinates[sampling_indexes] = new_coords
            # Always place C-terminal OXT heavy atoms right after heavy sampling
            place_oxt_atoms(working_system, residue_indexes=sampling_indexes)
            _write_inter(working_system, "#1-SAMPLING")
        elif not eff_skip_sampling:
            # Ensure missing OXT on C-termini is still placed cleanly
            place_oxt_atoms(working_system)
            _write_inter(working_system, "#1-SAMPLING")

        timings["sample"] = time.perf_counter() - t0
        if on_stage is not None:
            on_stage(
                "sample",
                {
                    "sampled_residues": int(len(sampling_indexes)) if not eff_skip_sampling else 0,
                    "elapsed": timings["sample"],
                    "model": self.config.model,
                    "device": str(self.device),
                    "warm_started": warm_start_from is not None and warm_start_step is not None,
                },
            )

        # 3. Hydrogen & OXT placement
        t0 = time.perf_counter()
        if not eff_skip_h:
            update_hydrogen_coordinates(working_system, place_oxt=True)
            _write_inter(working_system, "#2-ADD-HYDROGEN")
        else:
            place_oxt_atoms(working_system)
        timings["hydrogens"] = time.perf_counter() - t0
        if on_stage is not None:
            on_stage(
                "hydrogens",
                {
                    "skipped": eff_skip_h,
                    "num_hydrogens": working_system.num_hydrogen_atoms,
                    "elapsed": timings["hydrogens"],
                },
            )

        # 4. Iterative structure fixing
        t0 = time.perf_counter()
        refine_iters = 0
        refine_converged = True
        quality: QualityReport
        if eff_ref.enabled:
            with self._lock:
                fix_model, fix_cutoff, fix_default_steps = self._ensure_fix_model(eff_ref)
                needs_step_lock = fix_model.num_timesteps != fix_default_steps or (
                    self._effective_fix_model_name(eff_ref) == self.config.model
                    and self.config.num_timesteps is not None
                    and self.config.num_timesteps != fix_default_steps
                )
            refine_lock_ctx = (
                self._lock
                if (uses_shared_gen or needs_step_lock)
                else contextlib.nullcontext()
            )
            with refine_lock_ctx:
                prev_steps = fix_model.num_timesteps
                if prev_steps != fix_default_steps:
                    fix_model.num_timesteps = fix_default_steps
                try:
                    refine_iters, refine_converged, quality = run_refinement(
                        working_system,
                        config=eff_ref,
                        fix_model=fix_model,
                        fix_cutoff=fix_cutoff,
                        device=self.device,
                        batch_size=self.config.batch_size,
                        max_edges=self.config.max_edges,
                        precision=self.config.precision,
                        generator=gen,
                        ca_tree=ca_tree,
                        skip_add_hydrogen=eff_skip_h,
                        keep_intermediate=eff_keep,
                        output_path=out_path,
                        write_intermediate=_write_inter
                        if (eff_keep and out_path is not None)
                        else None,
                        denoise_fn=lambda ds, model, guidance_factory=None: self._denoise_dataset_streaming(
                            ds,
                            model=model,
                            generator=gen,
                            guidance_factory=guidance_factory,
                        ),
                        logger=self.logger,
                        on_iteration=on_refine_iter,
                    )
                finally:
                    if fix_model.num_timesteps != prev_steps:
                        fix_model.num_timesteps = prev_steps
            if not refine_converged:
                warnings_list.append(
                    f"Refinement reached max_iterations={eff_ref.max_iterations} with "
                    f"{quality.total_artifacts} unresolved artifact(s)."
                )
        else:
            quality = check_quality(
                working_system,
                check_clashes=eff_ref.check_clashes,
                check_hetatm=eff_ref.check_hetatm,
                check_peptide_geometry=eff_ref.check_peptide_geometry,
                ca_tree=ca_tree,
            )
        timings["refine"] = time.perf_counter() - t0
        if on_stage is not None:
            on_stage(
                "refine",
                {
                    "skipped": not eff_ref.enabled,
                    "iterations": refine_iters,
                    "converged": refine_converged,
                    "quality": quality,
                    "elapsed": timings["refine"],
                },
            )

        # 5. OpenMM energy minimization
        t0 = time.perf_counter()
        min_ran = False
        min_result: MinimizationResult | None = None
        if eff_min.enabled:
            has_hydrogens = working_system.num_hydrogen_atoms > 0
            if not has_hydrogens:
                msg = "Energy minimization skipped because structure contains no hydrogen atoms."
                self.logger.warning(msg)
                warnings_list.append(msg)
            else:
                min_result = minimize_energy(
                    working_system,
                    cutoff=eff_min.cutoff,
                    iterations=eff_min.max_iterations,
                    tolerance=eff_min.tolerance,
                    log_interval=eff_min.log_interval,
                    ignore_existing=eff_min.ignore_existing,
                    device=eff_min.device,
                    logger=self.logger,
                    force_field=eff_min.force_field,
                    solvent=eff_min.solvent,
                    ca_restraint=eff_min.ca_restraint,
                    pbc=eff_min.pbc,
                    hetatm_obstacles=eff_min.hetatm_obstacles,
                )
                min_ran = True
                # Refresh quality metrics after minimization
                quality = check_quality(
                    working_system,
                    check_clashes=eff_ref.check_clashes,
                    check_hetatm=eff_ref.check_hetatm,
                    check_peptide_geometry=eff_ref.check_peptide_geometry,
                    ca_tree=(ca_tree if eff_min.ca_restraint == "frozen" else None),
                )
        timings["minimize"] = time.perf_counter() - t0
        if on_stage is not None and eff_min.enabled:
            on_stage(
                "minimize",
                {
                    "ran": min_ran,
                    "force_field": eff_min.force_field,
                    "solvent": eff_min.solvent,
                    "initial_energy_kj": min_result.initial_energy_kj if min_result else None,
                    "final_energy_kj": min_result.final_energy_kj if min_result else None,
                    "platform": min_result.platform if min_result else None,
                    "elapsed": timings["minimize"],
                },
            )

        # 6. Write output
        t0 = time.perf_counter()
        if out_path is not None:
            self.write_system(working_system, out_path)
        timings["write"] = time.perf_counter() - t0
        if on_stage is not None and out_path is not None:
            on_stage("write", {"output_path": str(out_path), "elapsed": timings["write"]})

        report = BackmapReport(
            model=self.config.model,
            fix_model=self._effective_fix_model_name(eff_ref),
            device=str(self.device),
            precision=self.config.precision,
            seed=used_seed,
            num_frames=1,
            refinement_iterations=refine_iters,
            refinement_converged=refine_converged,
            minimization_ran=min_ran,
            minimization_initial_energy_kj=min_result.initial_energy_kj if min_result else None,
            minimization_final_energy_kj=min_result.final_energy_kj if min_result else None,
            timings_s={k: round(v, 4) for k, v in timings.items()},
            quality=quality,
            warnings=warnings_list,
            intermediate_files=intermediate_files,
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
        result, _ = self.backmap_with_report(
            system,
            inplace=inplace,
            seed=seed,
            ignore_existing=ignore_existing,
            skip_sampling=skip_sampling,
            skip_add_hydrogen=skip_add_hydrogen,
            refinement=refinement,
            minimization=minimization,
            keep_intermediate_files=keep_intermediate_files,
            output_path=output_path,
        )
        return result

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
        if num_samples < 1:
            raise ConfigurationError(f"num_samples must be >= 1, got {num_samples}")

        io_t0 = time.perf_counter()
        system = self.load_system(in_path)
        io_elapsed = time.perf_counter() - io_t0

        if on_stage is not None:
            on_stage(
                "load",
                {
                    "input_path": str(in_path),
                    "chains": system.num_chains,
                    "residues": len(system),
                    "hetatms": len(system.hetatm_records) if system.hetatm_records else 0,
                    "elapsed": io_elapsed,
                },
            )

        if num_samples == 1:
            result, report = self.backmap_with_report(
                system,
                inplace=True,
                seed=seed,
                ignore_existing=ignore_existing,
                skip_sampling=skip_sampling,
                skip_add_hydrogen=skip_add_hydrogen,
                refinement=refinement,
                minimization=minimization,
                keep_intermediate_files=keep_intermediate_files,
                output_path=out_path,
                on_stage=on_stage,
                on_batch_step=on_batch_step,
                on_refine_iter=on_refine_iter,
            )
            report.timings_s["setup"] = round(report.timings_s.get("setup", 0.0) + io_elapsed, 4)
            self.last_report = report
            return result

        # Ensemble generation: K distinct samples into a multi-MODEL output file
        eff_keep_ens = (
            self.config.keep_intermediate_files
            if keep_intermediate_files is None
            else bool(keep_intermediate_files)
        )
        if eff_keep_ens:
            self.logger.warning(
                "Intermediate files (-k/--keep) are not written in multi-sample (--num-samples > 1) mode."
            )
        samples: list[System] = []
        last_report: BackmapReport | None = None
        worst_quality: QualityReport | None = None
        base_seed = seed if seed is not None else self.config.seed
        total_timings: dict[str, float] = {
            "setup": io_elapsed,
            "sample": 0.0,
            "hydrogens": 0.0,
            "refine": 0.0,
            "minimize": 0.0,
            "write": 0.0,
        }
        total_iters = 0
        all_converged = True
        all_warnings: list[str] = []
        for k in range(num_samples):
            sample_seed = (base_seed + k) if base_seed is not None else None
            sys_k, rep_k = self.backmap_with_report(
                system,
                inplace=False,
                seed=sample_seed,
                ignore_existing=ignore_existing,
                skip_sampling=skip_sampling,
                skip_add_hydrogen=skip_add_hydrogen,
                refinement=refinement,
                minimization=minimization,
                keep_intermediate_files=False,
                output_path=None,
                on_batch_step=on_batch_step,
            )
            samples.append(sys_k)
            last_report = rep_k
            if (
                worst_quality is None
                or rep_k.quality.total_artifacts >= worst_quality.total_artifacts
            ):
                worst_quality = rep_k.quality
            total_iters += rep_k.refinement_iterations
            all_converged = all_converged and rep_k.refinement_converged
            all_warnings.extend(rep_k.warnings)
            for tk in ("setup", "sample", "hydrogens", "refine", "minimize"):
                total_timings[tk] += rep_k.timings_s.get(tk, 0.0)
            if on_sample is not None:
                on_sample(k + 1, num_samples, rep_k)

        w0 = time.perf_counter()
        fmt = structure_format_from_path(out_path)
        if fmt == "pdb":
            write_pdb_models(out_path, samples)
        else:
            write_cif_models(out_path, samples)
        total_timings["write"] = time.perf_counter() - w0

        assert last_report is not None and worst_quality is not None
        last_report.seed = base_seed
        last_report.num_frames = num_samples
        last_report.refinement_iterations = total_iters
        last_report.refinement_converged = all_converged
        last_report.quality = worst_quality
        last_report.warnings = all_warnings
        last_report.timings_s = {k: round(v, 4) for k, v in total_timings.items()}
        self.last_report = last_report
        return samples[-1]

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
        warm_start_step: int = 8,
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
        eff_ref = self.config.refinement if refinement is None else refinement

        if self.config.keep_intermediate_files:
            self.logger.warning(
                "Intermediate files (-k/--keep) are not written in trajectory (--all-models / -t) mode."
            )
        t_start = time.perf_counter()
        results: list[System] = []
        prev_sys: System | None = None
        base_seed = seed if seed is not None else self.config.seed
        total_timings: dict[str, float] = {
            "setup": 0.0,
            "sample": 0.0,
            "hydrogens": 0.0,
            "refine": 0.0,
            "minimize": 0.0,
            "write": 0.0,
        }
        total_iters = 0
        all_converged = True
        all_warnings: list[str] = []
        last_rep: BackmapReport | None = None
        worst_quality: QualityReport | None = None

        frame_iter = iter_trajectory_frames(
            topology_path,
            trajectory_path=trajectory_path,
            start=start,
            stop=stop,
            stride=stride,
            chain_break_cutoff=self.config.chain_break_cutoff,
            logger=self.logger,
        )
        for pos, (_frame_idx, frame_sys) in enumerate(frame_iter):
            frame_seed = (base_seed + pos) if base_seed is not None else None
            out_sys, rep = self.backmap_with_report(
                frame_sys,
                inplace=True,
                seed=frame_seed,
                ignore_existing=ignore_existing,
                skip_sampling=skip_sampling,
                skip_add_hydrogen=skip_add_hydrogen,
                refinement=refinement,
                minimization=minimization,
                keep_intermediate_files=False,
                output_path=None,
                warm_start_from=prev_sys if temporal_coherence else None,
                warm_start_step=warm_start_step if (temporal_coherence and prev_sys is not None) else None,
            )
            results.append(out_sys)
            prev_sys = out_sys
            last_rep = rep
            if (
                worst_quality is None
                or rep.quality.total_artifacts >= worst_quality.total_artifacts
            ):
                worst_quality = rep.quality
            total_iters += rep.refinement_iterations
            all_converged = all_converged and rep.refinement_converged
            all_warnings.extend(rep.warnings)
            for tk in ("setup", "sample", "hydrogens", "refine", "minimize"):
                total_timings[tk] += rep.timings_s.get(tk, 0.0)
            if on_frame is not None:
                on_frame(pos + 1, 0, rep)

        if not results:
            raise InputFileError("Selected trajectory slice contains zero frames.")
        loop_elapsed = time.perf_counter() - t_start
        non_setup = sum(
            total_timings[k] for k in ("sample", "hydrogens", "refine", "minimize")
        )
        total_timings["setup"] = max(total_timings["setup"], loop_elapsed - non_setup)

        w0 = time.perf_counter()
        fmt = structure_format_from_path(out_path)
        if fmt == "pdb":
            write_pdb_models(out_path, results)
        else:
            write_cif_models(out_path, results)
        total_timings["write"] = time.perf_counter() - w0

        n_frames = len(results)
        assert last_rep is not None and worst_quality is not None
        agg_report = BackmapReport(
            model=self.config.model,
            fix_model=self._effective_fix_model_name(eff_ref),
            device=str(self.device),
            precision=self.config.precision,
            seed=base_seed,
            num_frames=n_frames,
            refinement_iterations=total_iters,
            refinement_converged=all_converged,
            minimization_ran=last_rep.minimization_ran,
            minimization_initial_energy_kj=last_rep.minimization_initial_energy_kj,
            minimization_final_energy_kj=last_rep.minimization_final_energy_kj,
            timings_s={k: round(v, 4) for k, v in total_timings.items()},
            quality=worst_quality,
            warnings=all_warnings,
        )
        self.last_report = agg_report
        return results, agg_report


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
    "RefinementError",
    "UnsupportedFormatError",
    "is_openmm_available",
    "openmm_enabled",
    "validate_input_path",
    "validate_output_path",
]
