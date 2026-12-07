"""Optional in-memory OpenMM energy minimization bridge for CGBack."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from logging import Logger
from typing import Any

import numpy as np
from numpy.typing import NDArray

from cgback.config import (
    VALID_FORCE_FIELDS,
    VALID_MINIMIZATION_DEVICES,
    VALID_SOLVENTS,
    is_non_negative_int,
    is_positive_number,
    parse_ca_restraint,
)
from cgback.exceptions import ConfigurationError, MinimizationError
from cgback.hydrogen import calculate_u12
from cgback.system import System
from cgback.topology import (
    BACKBONE_ATOM_TYPE_ENCODER,
    ELEMENT_VDW_RADII,
    ELEMENT_XH_BOND_LENGTHS,
    HEAVY_ATOM_ELEMENTS,
    HEAVY_ATOM_TYPE_DECODER,
    HEAVY_ATOM_TYPE_ENCODER,
    HYDROGEN_ATOM_TYPE_DECODER,
    HYDROGEN_ATOM_TYPE_ENCODER,
    LOC_TYPE_ENCODER,
    PROTONATION_ALIAS_MAP,
    RESIDUE_HEAVY_HEAVY_BOND_INDEXES,
    RESIDUE_HEAVY_HYDROGEN_BOND_INDEXES,
    RESIDUE_TYPE_DECODER,
    detect_disulfide_bonds,
    detect_terminal_caps,
    infer_hetatm_element,
    is_hydrogen_hetatm_name,
    parse_cryst1_box,
)

_N_SLOT = BACKBONE_ATOM_TYPE_ENCODER["N"]
_CA_SLOT = BACKBONE_ATOM_TYPE_ENCODER["CA"]
_C_SLOT = BACKBONE_ATOM_TYPE_ENCODER["C"]
_O_SLOT = BACKBONE_ATOM_TYPE_ENCODER["O"]
_SG_SLOT = HEAVY_ATOM_TYPE_ENCODER["CYS"]["SG"]
_CB_SLOT = HEAVY_ATOM_TYPE_ENCODER["CYS"]["CB"]
_CYS_HG_SLOT = HYDROGEN_ATOM_TYPE_ENCODER["CYS"]["HG"]
_D_SH = ELEMENT_XH_BOND_LENGTHS["S"]
_NTER_FLAG = LOC_TYPE_ENCODER["NTER"]
_CTER_FLAG = LOC_TYPE_ENCODER["CTER"]
_SINGLE_RES_FLAGS = _NTER_FLAG | _CTER_FLAG

_OBSTACLE_VDW_SCALE = 0.85
_OBSTACLE_K_KJ_NM2 = 5000.0
_OBSTACLE_CUTOFF_NM = 0.5  # 5.0 A covers max scaled VdW pair sum
_PROTONATION_OUTPUT_NAMES: frozenset[str] = frozenset(PROTONATION_ALIAS_MAP.values())


@dataclass(frozen=True)
class MinimizationResult:
    initial_energy_kj: float | None = None
    final_energy_kj: float | None = None
    platform: str = "CPU"
    skipped_single_residues: int = 0


@lru_cache(maxsize=16)
def _load_cached_forcefield(ff_cls: Any, ff_files: tuple[str, ...]) -> Any:
    return ff_cls(*ff_files)


def _resolve_forcefield_files(force_field: str, solvent: str) -> tuple[str, ...]:
    ff = force_field.lower()
    solv = solvent.lower()
    if ff == "amber14":
        ff_xml = "amber14/protein.ff14SB.xml"
        if solv == "gbn2":
            return (ff_xml, "implicit/gbn2.xml")
        if solv == "obc":
            return (ff_xml, "implicit/obc2.xml")
        if solv == "vacuum":
            return (ff_xml,)
    elif ff == "amber99sbildn":
        ff_xml = "amber99sbildn.xml"
        if solv == "obc":
            return (ff_xml, "amber99_obc.xml")
        if solv == "gbn2":
            return (ff_xml, "implicit/gbn2.xml")
        if solv == "vacuum":
            return (ff_xml,)
    else:
        raise MinimizationError(f"Unsupported force field: '{force_field}'.")
    raise MinimizationError(f"Unsupported solvent model: '{solvent}'.")


def _create_reporter(reporter_base: type, interval: int, logger: Logger | None) -> Any:
    class CustomMinimizationReporter(reporter_base):
        def __init__(self) -> None:
            super().__init__()
            self.interval = interval
            self.logger = logger

        def report(self, iteration: int, x: Any, grad: Any, args: Mapping[str, Any] | None = None) -> bool:
            if (
                self.interval > 0
                and iteration > 0
                and iteration % self.interval == 0
                and self.logger is not None
            ):
                raw_e = args.get("system energy", float("nan")) if isinstance(args, Mapping) else float("nan")
                e_kj = float(raw_e) if raw_e is not None else float("nan")
                rms_force = float(np.sqrt(np.mean(np.square(grad)))) if grad is not None else float("nan")
                self.logger.info(
                    f"Iteration: {iteration:6d} | Energy: {e_kj:12.3f} kJ/mol | "
                    f"RMS force: {rms_force:9.3f} kJ/(mol*nm)"
                )
            return False

    return CustomMinimizationReporter()


def _extract_obstacle_atoms_with_map(
    cgback_system: System,
    *,
    skipped_single_res: Sequence[int] = (),
) -> tuple[NDArray[np.float64], list[float], dict[int, int]]:
    """Collect heavy HETATM / passthrough & skipped single-res obstacle positions (Å) and scaled VdW radii (nm)."""
    coords: list[list[float]] = []
    radii_nm: list[float] = []
    rec_to_obs_idx: dict[int, int] = {}
    if cgback_system.hetatm_records:
        for rec_idx, rec in enumerate(cgback_system.hetatm_records):
            if is_hydrogen_hetatm_name(rec.atom_name, rec.element):
                continue
            if not (np.isfinite(rec.x) and np.isfinite(rec.y) and np.isfinite(rec.z)):
                continue
            elem = infer_hetatm_element(rec.atom_name, rec.element, rec.res_name)
            rec_to_obs_idx[rec_idx] = len(coords)
            coords.append([float(rec.x), float(rec.y), float(rec.z)])
            vdw_ang = ELEMENT_VDW_RADII.get(elem, 1.70)
            radii_nm.append(vdw_ang * _OBSTACLE_VDW_SCALE * 0.1)
    elif cgback_system.hetatm_coordinates is not None and len(cgback_system.hetatm_coordinates) > 0:
        arr = cgback_system.hetatm_coordinates
        valid = np.isfinite(arr).all(axis=1)
        for pt in arr[valid]:
            coords.append([float(pt[0]), float(pt[1]), float(pt[2])])
            radii_nm.append(1.70 * _OBSTACLE_VDW_SCALE * 0.1)

    for res_idx in skipped_single_res:
        res_type = int(cgback_system.residue_types[res_idx])
        heavy_elems = HEAVY_ATOM_ELEMENTS[res_type]
        res_heavy_coords = cgback_system.heavy_coordinates[res_idx]
        for slot_idx, elem_sym in enumerate(heavy_elems):
            coord = res_heavy_coords[slot_idx]
            if not np.isfinite(coord).all():
                continue
            coords.append([float(coord[0]), float(coord[1]), float(coord[2])])
            vdw_ang = ELEMENT_VDW_RADII.get(elem_sym, 1.70)
            radii_nm.append(vdw_ang * _OBSTACLE_VDW_SCALE * 0.1)

    if not coords:
        return np.empty((0, 3), dtype=np.float64), [], rec_to_obs_idx
    return np.asarray(coords, dtype=np.float64), radii_nm, rec_to_obs_idx


def _extract_obstacle_atoms(cgback_system: System) -> tuple[NDArray[np.float64], list[float]]:
    """Collect heavy HETATM / passthrough obstacle positions (Å) and scaled VdW radii (nm)."""
    coords, radii_nm, _ = _extract_obstacle_atoms_with_map(cgback_system)
    return coords, radii_nm


def _canonicalize_pbc_box(
    box_vectors_ang: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Validate and canonicalize (3, 3) box vectors (Å) to right-handed lower-triangular reduced form.

    Returns ``(reduced_box_ang, rot_matrix)`` where ``rot_matrix`` is a proper
    orthogonal rotation (``det == +1``) mapping original coordinates to the
    canonical frame via ``coords @ rot_matrix``.
    """
    v = np.asarray(box_vectors_ang, dtype=np.float64).copy()
    if v.shape != (3, 3) or not np.isfinite(v).all():
        raise MinimizationError("Periodic box vectors must be a finite (3, 3) matrix.")

    norms = np.linalg.norm(v, axis=1)
    if np.any(norms <= 0.0):
        raise MinimizationError("Periodic box vectors must have positive lengths.")
    det = float(np.linalg.det(v))
    if abs(det) <= 1e-6 * float(np.prod(norms)):
        raise MinimizationError("Periodic box vectors are degenerate (near-zero volume).")

    if det < 0.0:
        v[2] = -v[2]

    already_lower_tri = (
        v[0, 1] == 0.0
        and v[0, 2] == 0.0
        and v[1, 2] == 0.0
        and v[0, 0] > 0.0
        and v[1, 1] > 0.0
        and v[2, 2] > 0.0
    )
    if already_lower_tri:
        rot = np.eye(3, dtype=np.float64)
        l_box = v
    else:
        e0 = v[0] / norms[0]
        v1_perp = v[1] - float(np.dot(v[1], e0)) * e0
        n1_perp = float(np.linalg.norm(v1_perp))
        if n1_perp <= 1e-12 * norms[1]:
            raise MinimizationError("Periodic box vectors are degenerate (collinear a and b).")
        e1 = v1_perp / n1_perp
        e2 = np.cross(e0, e1)
        rot = np.column_stack((e0, e1, e2))
        l_box = v @ rot
        l_box[0, 1] = 0.0
        l_box[0, 2] = 0.0
        l_box[1, 2] = 0.0

    if l_box[0, 0] <= 0.0 or l_box[1, 1] <= 0.0 or l_box[2, 2] <= 0.0:
        raise MinimizationError("Periodic box vectors must have positive perpendicular heights.")

    # Integer lattice reduction to OpenMM reduced form:
    # ax >= 2*|bx|, ax >= 2*|cx|, by >= 2*|cy|
    l_box[2] -= round(float(l_box[2, 1] / l_box[1, 1])) * l_box[1]
    if 2.0 * abs(l_box[2, 1]) > l_box[1, 1]:
        cand = l_box[2] - math.copysign(1.0, l_box[2, 1]) * l_box[1]
        if abs(cand[1]) < abs(l_box[2, 1]):
            l_box[2] = cand
    l_box[1, 2] = 0.0

    l_box[2] -= round(float(l_box[2, 0] / l_box[0, 0])) * l_box[0]
    if 2.0 * abs(l_box[2, 0]) > l_box[0, 0]:
        cand = l_box[2] - math.copysign(1.0, l_box[2, 0]) * l_box[0]
        if abs(cand[0]) < abs(l_box[2, 0]):
            l_box[2] = cand

    l_box[1] -= round(float(l_box[1, 0] / l_box[0, 0])) * l_box[0]
    if 2.0 * abs(l_box[1, 0]) > l_box[0, 0]:
        cand = l_box[1] - math.copysign(1.0, l_box[1, 0]) * l_box[0]
        if abs(cand[0]) < abs(l_box[1, 0]):
            l_box[1] = cand

    l_box[0, 1] = 0.0
    l_box[0, 2] = 0.0
    l_box[1, 2] = 0.0
    return l_box, rot


def _add_hetatm_obstacle_force(
    openmm_mod: Any,
    openmm_system: Any,
    protein_radii_nm: list[float],
    obstacle_radii_nm: list[float],
    pbc: bool,
    dalton: Any,
    cutoff_nm: float = _OBSTACLE_CUTOFF_NM,
    extra_exclusions: Sequence[tuple[int, int]] = (),
) -> None:
    """Add frozen neutral obstacle particles + smooth repulsive CustomNonbondedForce."""
    if not obstacle_radii_nm:
        return
    if not hasattr(openmm_mod, "CustomNonbondedForce"):
        return

    n_prot = len(protein_radii_nm)
    n_obs = len(obstacle_radii_nm)

    max_p = max(protein_radii_nm, default=0.0)
    max_o = max(obstacle_radii_nm, default=0.0)
    if max_p + max_o > cutoff_nm and (max_p + max_o) > 0.0:
        scale = cutoff_nm / (max_p + max_o)
        protein_radii_nm = [r * scale for r in protein_radii_nm]
        obstacle_radii_nm = [r * scale for r in obstacle_radii_nm]

    # Register frozen particles on the OpenMM system and keep every per-particle Force in sync
    for _ in range(n_obs):
        openmm_system.addParticle(0.0 * dalton)

    nb_exclusions: list[tuple[int, int]] = []
    custom_gb_cls = getattr(openmm_mod, "CustomGBForce", ())
    if hasattr(openmm_system, "getForces"):
        for force in openmm_system.getForces():
            cls_name = type(force).__name__
            if cls_name == "NonbondedForce" and hasattr(force, "addParticle"):
                if hasattr(force, "getNumExceptions") and hasattr(force, "getExceptionParameters"):
                    for exc_idx in range(force.getNumExceptions()):
                        p1, p2, *_ = force.getExceptionParameters(exc_idx)
                        nb_exclusions.append((int(p1), int(p2)))
                for _ in range(n_obs):
                    force.addParticle(0.0, 0.1, 0.0)
            elif cls_name == "GBSAOBCForce" and hasattr(force, "addParticle"):
                for _ in range(n_obs):
                    force.addParticle(0.0, 0.15, 0.0)
            elif (
                cls_name == "CustomGBForce"
                or (isinstance(custom_gb_cls, type) and isinstance(force, custom_gb_cls))
            ) and hasattr(force, "addParticle"):
                n_params = force.getNumPerParticleParameters()
                params = [0.0] * n_params
                matched_radius = False
                if hasattr(force, "getPerParticleParameterName"):
                    for p_idx in range(n_params):
                        if force.getPerParticleParameterName(p_idx) in ("or", "radius"):
                            params[p_idx] = 0.15
                            matched_radius = True
                if not matched_radius and n_params > 1:
                    params[1] = 0.15
                for _ in range(n_obs):
                    force.addParticle(list(params))

    obs_force = openmm_mod.CustomNonbondedForce(
        "0.5 * k_obs * step(r_cut - r) * (r_cut - r)^2; r_cut = r_vdw1 + r_vdw2"
    )
    obs_force.addGlobalParameter("k_obs", _OBSTACLE_K_KJ_NM2)
    obs_force.addPerParticleParameter("r_vdw")
    for r_nm in protein_radii_nm:
        obs_force.addParticle([r_nm])
    for r_nm in obstacle_radii_nm:
        obs_force.addParticle([r_nm])
    if hasattr(obs_force, "addExclusion"):
        seen_exclusions: set[tuple[int, int]] = set()
        for p1, p2 in nb_exclusions:
            key = (p1, p2) if p1 <= p2 else (p2, p1)
            if key not in seen_exclusions:
                seen_exclusions.add(key)
                obs_force.addExclusion(p1, p2)
        for prot_idx, obs_idx in extra_exclusions:
            p1 = int(prot_idx)
            p2 = n_prot + int(obs_idx)
            key = (p1, p2) if p1 <= p2 else (p2, p1)
            if key not in seen_exclusions:
                seen_exclusions.add(key)
                obs_force.addExclusion(p1, p2)

    obs_force.addInteractionGroup(set(range(n_prot)), set(range(n_prot, n_prot + n_obs)))
    method = (
        obs_force.CutoffPeriodic
        if pbc and hasattr(obs_force, "CutoffPeriodic")
        else getattr(obs_force, "CutoffNonPeriodic", 1)
    )
    obs_force.setNonbondedMethod(method)
    obs_force.setCutoffDistance(cutoff_nm)
    openmm_system.addForce(obs_force)


def minimize_energy(
    cgback_system: System,
    cutoff: float = 30.0,
    iterations: int = 0,
    tolerance: float = 10.0,
    log_interval: int = 50,
    ignore_existing: bool = False,
    device: str = "auto",
    logger: Logger | None = None,
    *,
    force_field: str = "amber14",
    solvent: str = "gbn2",
    ca_restraint: str | float = "frozen",
    pbc: bool = False,
    hetatm_obstacles: bool = True,
    _session_cache: dict[Any, Any] | None = None,
) -> MinimizationResult:
    """Minimize ``cgback_system`` in memory using OpenMM.

    Parameters
    ----------
    ignore_existing:
        When ``False`` (default), atoms belonging to already-complete input
        residues (``heavy_mask == False``) are pinned (mass 0). Freshly placed
        ``OXT`` or follower amide ``H`` atoms on unmasked residues follow the
        residue's ``heavy_mask`` / ``hydrogen_mask`` pinning policy. When
        ``True``, existing non-CA atoms are allowed to relax freely.
    ca_restraint:
        Controls CA atoms independently of ``ignore_existing``:
        ``"frozen"`` (default, mass 0), ``"free"`` / ``0.0`` (unrestrained), or
        a positive float ``K`` in ``kJ/(mol*nm^2)`` for harmonic position restraints.
    """
    if len(cgback_system) == 0:
        raise MinimizationError("Cannot minimize an empty system.")

    if not isinstance(force_field, str) or force_field.lower() not in VALID_FORCE_FIELDS:
        raise MinimizationError(f"Unsupported force field: '{force_field}'.")
    if not isinstance(solvent, str) or solvent.lower() not in VALID_SOLVENTS:
        raise MinimizationError(f"Unsupported solvent model: '{solvent}'.")
    if not isinstance(device, str) or device.lower() not in VALID_MINIMIZATION_DEVICES:
        raise MinimizationError(f"Unsupported minimization device: '{device}'")
    if not is_positive_number(cutoff):
        raise MinimizationError(f"minimization cutoff must be a positive finite number, got {cutoff!r}.")
    if not is_positive_number(tolerance):
        raise MinimizationError(f"minimization tolerance must be a positive finite number, got {tolerance!r}.")
    if not is_non_negative_int(iterations):
        raise MinimizationError(f"minimization iterations must be >= 0, got {iterations!r}.")
    if not is_non_negative_int(log_interval):
        raise MinimizationError(f"minimization log_interval must be >= 0, got {log_interval!r}.")

    try:
        parsed_ca = parse_ca_restraint(ca_restraint)
    except ConfigurationError as exc:
        raise MinimizationError(str(exc)) from exc

    ff_files = _resolve_forcefield_files(force_field, solvent)
    effective_cutoff = float(cutoff)
    tolerance_val = float(tolerance)
    iterations_val = int(iterations)
    log_interval_val = int(log_interval)

    try:
        import openmm
        from openmm import OpenMMException
        from openmm.app import CutoffNonPeriodic, CutoffPeriodic, Element, ForceField, Topology
        from openmm.openmm import (
            Context,
            LocalEnergyMinimizer,
            MinimizationReporter,
            Platform,
            VerletIntegrator,
        )
        from openmm.unit import angstroms, dalton, femtoseconds, kilojoules_per_mole, nanometers
    except ImportError as exc:
        raise MinimizationError("OpenMM is required for energy minimization.") from exc

    # Resolve and canonicalize periodic box if PBC requested (per-frame, never cached across frames)
    box_vectors_ang: NDArray[np.float64] | None = None
    frame_box_rot: NDArray[np.float64] | None = None
    if pbc:
        raw_box = (
            cgback_system.box_vectors
            if cgback_system.box_vectors is not None
            else parse_cryst1_box(cgback_system.cryst1)
        )
        if raw_box is None:
            raise MinimizationError(
                "PBC energy minimization requested, but System has no CRYST1 or box vectors."
            )
        box_vectors_ang, frame_box_rot = _canonicalize_pbc_box(raw_box)
        min_height_ang = float(min(box_vectors_ang[0, 0], box_vectors_ang[1, 1], box_vectors_ang[2, 2]))
        max_allowed = 0.49 * min_height_ang
        if max_allowed <= 1.0:
            raise MinimizationError(
                f"Periodic box is too small for minimization ({min_height_ang:.2f} Å)."
            )
        if effective_cutoff > max_allowed:
            if logger is not None:
                logger.warning(
                    f"Non-bonded cutoff {effective_cutoff:.1f} Å exceeds half the minimum periodic "
                    f"box height ({min_height_ang:.2f} Å); clamping cutoff to {max_allowed:.2f} Å."
                )
            effective_cutoff = max_allowed

    active_disulfides = detect_disulfide_bonds(cgback_system, exclude_single_residue=True)
    all_disulfides = detect_disulfide_bonds(cgback_system, exclude_single_residue=False)
    active_disulfide_res = {r for pair in active_disulfides for r in pair}
    all_disulfide_res = {r for pair in all_disulfides for r in pair}

    positions_ang: list[NDArray[np.float32]] = []
    protein_radii_nm: list[float] = []
    atom_mapping: list[tuple[int, bool, int]] = []
    res_heavy_indices: dict[int, dict[int, int]] = {}
    res_h_indices: dict[int, dict[int, int]] = {}
    ca_atom_indices: list[int] = []
    restored_cys_hg_res: list[int] = []
    included_cyx_res: list[int] = []
    skipped_single_res: list[int] = []

    residue_entries: list[tuple[int, int, str, str, str, str, str, bool]] = []
    omm_residue_sig_list: list[tuple[int, str, bool, str, str, str]] = []
    prev_res_idx = -1

    for idx in range(len(cgback_system)):
        loc = int(cgback_system.loc_types[idx])
        # AMBER XML templates lack single-residue zwitterion templates (NTER | CTER)
        if (loc & _SINGLE_RES_FLAGS) == _SINGLE_RES_FLAGS:
            skipped_single_res.append(idx)
            prev_res_idx = -1
            continue

        new_chain = (
            prev_res_idx < 0
            or cgback_system.chain_ids[idx] != cgback_system.chain_ids[prev_res_idx]
            or (loc & _NTER_FLAG) != 0
        )
        chain_label = (
            str(cgback_system.chain_names[idx])
            if cgback_system.chain_names is not None
            else str(int(cgback_system.chain_ids[idx]) + 1)
        )

        res_type = int(cgback_system.residue_types[idx])
        canonical_res_name = RESIDUE_TYPE_DECODER[res_type]
        omm_res_name = canonical_res_name
        prot = ""
        if cgback_system.protonation_states is not None:
            prot = str(cgback_system.protonation_states[idx] or "").strip().upper()
            if prot in _PROTONATION_OUTPUT_NAMES:
                omm_res_name = prot
        if prot == "CYX":
            included_cyx_res.append(idx)
        res_id_str = (
            str(int(cgback_system.residue_numbers[idx]))
            if cgback_system.residue_numbers is not None
            else str(idx + 1)
        )
        ins_code = (
            str(cgback_system.insertion_codes[idx]).strip()
            if cgback_system.insertion_codes is not None
            else ""
        )
        residue_entries.append(
            (idx, res_type, canonical_res_name, omm_res_name, chain_label, res_id_str, ins_code, new_chain)
        )
        omm_residue_sig_list.append((idx, omm_res_name, new_chain, chain_label, res_id_str, ins_code))

        heavy_idx_map: dict[int, int] = {}
        heavy_names = HEAVY_ATOM_TYPE_DECODER[res_type]
        heavy_elems = HEAVY_ATOM_ELEMENTS[res_type]
        res_heavy_coords = cgback_system.heavy_coordinates[idx]
        for slot_idx, (atom_name, elem_sym) in enumerate(zip(heavy_names, heavy_elems, strict=True)):
            coord = res_heavy_coords[slot_idx]
            if not np.isfinite(coord).all():
                continue
            atom_idx = len(positions_ang)
            heavy_idx_map[slot_idx] = atom_idx
            positions_ang.append(coord)
            protein_radii_nm.append(ELEMENT_VDW_RADII.get(elem_sym, 1.70) * _OBSTACLE_VDW_SCALE * 0.1)
            atom_mapping.append((idx, False, slot_idx))
            if atom_name == "CA":
                ca_atom_indices.append(atom_idx)

        h_idx_map: dict[int, int] = {}
        h_names = HYDROGEN_ATOM_TYPE_DECODER[res_type]
        res_h_coords = cgback_system.hydrogen_coordinates[idx]
        for slot_idx, _atom_name in enumerate(h_names):
            coord = res_h_coords[slot_idx]
            if not np.isfinite(coord).all():
                continue
            h_idx_map[slot_idx] = len(positions_ang)
            positions_ang.append(coord)
            protein_radii_nm.append(ELEMENT_VDW_RADII["H"] * _OBSTACLE_VDW_SCALE * 0.1)
            atom_mapping.append((idx, True, slot_idx))

        # Restore HG on a multi-res CYS whose disulfide partner was a skipped single-res CYS
        if (
            canonical_res_name == "CYS"
            and prot not in ("CYX", "CYM")
            and _CYS_HG_SLOT not in h_idx_map
            and idx in all_disulfide_res
            and idx not in active_disulfide_res
            and np.isfinite(res_heavy_coords[_CA_SLOT]).all()
            and np.isfinite(res_heavy_coords[_CB_SLOT]).all()
            and np.isfinite(res_heavy_coords[_SG_SLOT]).all()
        ):
            hg_coord = (
                res_heavy_coords[_SG_SLOT]
                + _D_SH * calculate_u12(res_heavy_coords[_CA_SLOT], res_heavy_coords[_CB_SLOT])
            ).astype(np.float32)
            if np.isfinite(hg_coord).all():
                h_idx_map[_CYS_HG_SLOT] = len(positions_ang)
                positions_ang.append(hg_coord)
                protein_radii_nm.append(ELEMENT_VDW_RADII["H"] * _OBSTACLE_VDW_SCALE * 0.1)
                atom_mapping.append((idx, True, _CYS_HG_SLOT))
                restored_cys_hg_res.append(idx)

        prev_res_idx = idx
        res_heavy_indices[idx] = heavy_idx_map
        res_h_indices[idx] = h_idx_map

    if not positions_ang:
        if skipped_single_res:
            raise MinimizationError(
                "Cannot minimize a system with no parameterizable residues "
                "(all residues are isolated single-residue fragments lacking AMBER templates)."
            )
        raise MinimizationError("Cannot minimize a system with no parameterizable residues.")

    if skipped_single_res and logger is not None:
        logger.warning(
            f"Excluded {len(skipped_single_res)} isolated single-residue fragment(s) from "
            "OpenMM minimization (no single-residue AMBER template); their coordinates remain fixed."
        )

    if restored_cys_hg_res and logger is not None:
        logger.warning(
            f"Restored thiol HG atom in OpenMM topology for CYS residue(s) {restored_cys_hg_res} "
            "whose disulfide partner was an excluded single-residue fragment."
        )

    # Disulfide bonds ONLY when both CYS residues are in Topology, lack HG, and neither is CYM
    bonded_disulfides: list[tuple[int, int]] = []
    bonded_disulfide_res: set[int] = set()
    for res_i, res_j in active_disulfides:
        if res_i not in res_heavy_indices or res_j not in res_heavy_indices:
            continue
        hg_i = _CYS_HG_SLOT in res_h_indices[res_i]
        hg_j = _CYS_HG_SLOT in res_h_indices[res_j]
        if hg_i or hg_j:
            continue
        if _SG_SLOT in res_heavy_indices[res_i] and _SG_SLOT in res_heavy_indices[res_j]:
            bonded_disulfides.append((res_i, res_j))
            bonded_disulfide_res.add(res_i)
            bonded_disulfide_res.add(res_j)

    unpaired_cyx = [r for r in included_cyx_res if r not in bonded_disulfide_res]
    if unpaired_cyx and logger is not None:
        logger.warning(
            f"Residue(s) {unpaired_cyx} are annotated as 'CYX' without an active SG-SG disulfide "
            "bond in the OpenMM topology."
        )

    # Collect frozen steric obstacle spheres for HETATM / non-protein atoms & skipped single-res fragments
    obs_coords_ang: NDArray[np.float64] = np.empty((0, 3), dtype=np.float64)
    obs_radii_nm: list[float] = []
    cap_exclusions: list[tuple[int, int]] = []
    if hetatm_obstacles:
        obs_coords_ang, obs_radii_nm, rec_to_obs_idx = _extract_obstacle_atoms_with_map(
            cgback_system,
            skipped_single_res=skipped_single_res,
        )
        if len(obs_radii_nm) > 0:
            hetatm_records = cgback_system.hetatm_records
            if hetatm_records:
                caps = detect_terminal_caps(cgback_system)
                for r_idx, ace_c_rec_idx in caps.ace_c_idx.items():
                    if r_idx not in res_heavy_indices or ace_c_rec_idx not in rec_to_obs_idx:
                        continue
                    c_obs = rec_to_obs_idx[ace_c_rec_idx]
                    prot_heavy_idx = res_heavy_indices[r_idx]
                    if _N_SLOT in prot_heavy_idx:
                        cap_exclusions.append((prot_heavy_idx[_N_SLOT], c_obs))
                    if _CA_SLOT in prot_heavy_idx:
                        cap_exclusions.append((prot_heavy_idx[_CA_SLOT], c_obs))
                    r_name = RESIDUE_TYPE_DECODER[int(cgback_system.residue_types[r_idx])]
                    if r_name == "PRO":
                        pro_cd_slot = HEAVY_ATOM_TYPE_ENCODER["PRO"]["CD"]
                        if pro_cd_slot in prot_heavy_idx:
                            cap_exclusions.append((prot_heavy_idx[pro_cd_slot], c_obs))
                    else:
                        h_slot = HYDROGEN_ATOM_TYPE_ENCODER[r_name]["H"]
                        prot_h_idx = res_h_indices.get(r_idx, {})
                        if h_slot in prot_h_idx:
                            cap_exclusions.append((prot_h_idx[h_slot], c_obs))
                    if _N_SLOT in prot_heavy_idx:
                        n_omm_idx = prot_heavy_idx[_N_SLOT]
                        for rec_idx in caps.ace_by_res.get(r_idx, ()):
                            if rec_idx in rec_to_obs_idx:
                                aname = hetatm_records[rec_idx].atom_name.strip().upper()
                                if aname in ("CH3", "O"):
                                    cap_exclusions.append((n_omm_idx, rec_to_obs_idx[rec_idx]))

                for r_idx, nme_n_rec_idx in caps.nme_n_idx.items():
                    if r_idx not in res_heavy_indices or nme_n_rec_idx not in rec_to_obs_idx:
                        continue
                    n_obs = rec_to_obs_idx[nme_n_rec_idx]
                    prot_heavy_idx = res_heavy_indices[r_idx]
                    if _C_SLOT in prot_heavy_idx:
                        cap_exclusions.append((prot_heavy_idx[_C_SLOT], n_obs))
                    if _CA_SLOT in prot_heavy_idx:
                        cap_exclusions.append((prot_heavy_idx[_CA_SLOT], n_obs))
                    if _O_SLOT in prot_heavy_idx:
                        cap_exclusions.append((prot_heavy_idx[_O_SLOT], n_obs))
                    if _C_SLOT in prot_heavy_idx:
                        c_omm_idx = prot_heavy_idx[_C_SLOT]
                        for rec_idx in caps.nme_by_res.get(r_idx, ()):
                            if rec_idx in rec_to_obs_idx:
                                aname = hetatm_records[rec_idx].atom_name.strip().upper()
                                if aname in ("C", "CH3"):
                                    cap_exclusions.append((c_omm_idx, rec_to_obs_idx[rec_idx]))

    if logger is not None:
        logger.info(f"Energy minimization force field: {force_field} + {solvent} ({', '.join(ff_files)})")
        logger.info(f"Non-bonded cutoff: {effective_cutoff:.1f} Å | PBC: {pbc} | CA: {parsed_ca}")

    # Rotate coordinates into canonical OpenMM box frame when PBC box required rotation
    prot_pos_ang = np.asarray(positions_ang, dtype=np.float64)
    rotate_coords = frame_box_rot is not None and not np.array_equal(frame_box_rot, np.eye(3))
    if rotate_coords:
        assert frame_box_rot is not None
        prot_pos_ang = prot_pos_ang @ frame_box_rot
        if len(obs_coords_ang) > 0:
            obs_coords_ang = obs_coords_ang @ frame_box_rot

    n_prot = len(atom_mapping)
    all_positions_ang = (
        np.concatenate((prot_pos_ang, obs_coords_ang), axis=0)
        if len(obs_coords_ang) > 0
        else prot_pos_ang
    )
    positions_qty = (all_positions_ang * 0.1) * nanometers

    def _build_context() -> tuple[Any, Any, str, Any, list[int]]:
        topology = Topology()
        elem_cache = {sym: Element.getBySymbol(sym) for sym in ("C", "N", "O", "S", "H")}
        res_heavy_atoms: dict[int, dict[int, Any]] = {}
        res_h_atoms: dict[int, dict[int, Any]] = {}
        omm_residues: list[tuple[int, Any]] = []
        current_chain = None
        prev_c_atom = None
        prev_built_idx = -1

        for (
            idx,
            res_type,
            canonical_res_name,
            omm_res_name,
            chain_label,
            res_id_str,
            ins_code,
            new_chain,
        ) in residue_entries:
            if new_chain or current_chain is None:
                current_chain = topology.addChain(id=chain_label)
                prev_c_atom = None

            omm_res = topology.addResidue(
                omm_res_name, current_chain, id=res_id_str, insertionCode=ins_code
            )
            omm_residues.append((idx, omm_res))

            heavy_atoms: dict[int, Any] = {}
            heavy_names = HEAVY_ATOM_TYPE_DECODER[res_type]
            heavy_elems = HEAVY_ATOM_ELEMENTS[res_type]
            heavy_idx_map = res_heavy_indices[idx]
            for slot_idx, (atom_name, elem_sym) in enumerate(
                zip(heavy_names, heavy_elems, strict=True)
            ):
                if slot_idx not in heavy_idx_map:
                    continue
                elem = elem_cache.get(elem_sym) or Element.getBySymbol(elem_sym)
                heavy_atoms[slot_idx] = topology.addAtom(atom_name, elem, omm_res)

            h_atoms: dict[int, Any] = {}
            h_names = HYDROGEN_ATOM_TYPE_DECODER[res_type]
            h_idx_map = res_h_indices[idx]
            for slot_idx, atom_name in enumerate(h_names):
                if slot_idx not in h_idx_map:
                    continue
                h_atoms[slot_idx] = topology.addAtom(atom_name, elem_cache["H"], omm_res)

            for s1, s2 in RESIDUE_HEAVY_HEAVY_BOND_INDEXES[canonical_res_name]:
                a1 = heavy_atoms.get(s1)
                a2 = heavy_atoms.get(s2)
                if a1 is not None and a2 is not None:
                    topology.addBond(a1, a2)

            for hs, ys in RESIDUE_HEAVY_HYDROGEN_BOND_INDEXES[canonical_res_name]:
                ha = heavy_atoms.get(hs)
                ya = h_atoms.get(ys)
                if ha is not None and ya is not None:
                    topology.addBond(ha, ya)

            # Gate inter-residue peptide bond on both chain_ids AND loc_types (matching penetration.py)
            if (
                prev_built_idx >= 0
                and idx == prev_built_idx + 1
                and cgback_system.chain_ids[idx] == cgback_system.chain_ids[prev_built_idx]
                and (int(cgback_system.loc_types[prev_built_idx]) & _CTER_FLAG) == 0
                and (int(cgback_system.loc_types[idx]) & _NTER_FLAG) == 0
                and prev_c_atom is not None
                and _N_SLOT in heavy_atoms
            ):
                topology.addBond(prev_c_atom, heavy_atoms[_N_SLOT])

            prev_c_atom = heavy_atoms.get(_C_SLOT)
            prev_built_idx = idx
            res_heavy_atoms[idx] = heavy_atoms
            res_h_atoms[idx] = h_atoms

        for res_i, res_j in bonded_disulfides:
            topology.addBond(res_heavy_atoms[res_i][_SG_SLOT], res_heavy_atoms[res_j][_SG_SLOT])

        if box_vectors_ang is not None and hasattr(topology, "setPeriodicBoxVectors"):
            try:
                if hasattr(openmm, "Vec3"):
                    vecs = tuple(
                        openmm.Vec3(float(v[0]) * 0.1, float(v[1]) * 0.1, float(v[2]) * 0.1)
                        * nanometers
                        for v in box_vectors_ang
                    )
                    topology.setPeriodicBoxVectors(vecs)
                else:
                    box_nm = (box_vectors_ang * 0.1) * nanometers
                    topology.setPeriodicBoxVectors(box_nm)
            except (OpenMMException, ValueError) as exc:
                raise MinimizationError(f"Failed to set OpenMM periodic box vectors: {exc}") from exc

        try:
            force_field_obj = _load_cached_forcefield(ForceField, ff_files)
        except (OpenMMException, ValueError) as exc:
            if logger is not None:
                logger.error(f"Failed to load OpenMM force field ({exc})")
            raise MinimizationError(f"Failed to load OpenMM force field: {exc}") from exc

        nonbonded_method = CutoffPeriodic if pbc else CutoffNonPeriodic
        try:
            omm_sys = force_field_obj.createSystem(
                topology,
                nonbondedMethod=nonbonded_method,
                nonbondedCutoff=effective_cutoff * angstroms,
                constraints=None,
            )
        except (OpenMMException, ValueError) as exc:
            if logger is not None:
                logger.error(f"Failed to create OpenMM system ({exc})")
            raise MinimizationError(f"Failed to create OpenMM system: {exc}") from exc

        if hetatm_obstacles and len(obs_radii_nm) > 0:
            _add_hetatm_obstacle_force(
                openmm,
                omm_sys,
                protein_radii_nm,
                obs_radii_nm,
                pbc,
                dalton,
                cutoff_nm=min(_OBSTACLE_CUTOFF_NM, effective_cutoff * 0.1),
                extra_exclusions=cap_exclusions,
            )

        # Option B pinning: existing residues (including CA) controlled by ignore_existing; masked CA by ca_restraint
        pinned_ca_indices: set[int] = set()
        pinned_protein_indices: set[int] = set()
        if not ignore_existing:
            for res_idx, omm_res in omm_residues:
                if cgback_system.heavy_mask[res_idx]:
                    continue
                h_mask = bool(cgback_system.hydrogen_mask[res_idx])
                for atom in omm_res.atoms():
                    if atom.name == "CA":
                        omm_sys.setParticleMass(atom.index, 0 * dalton)
                        pinned_ca_indices.add(atom.index)
                        pinned_protein_indices.add(atom.index)
                        continue
                    if atom.name.startswith("H") and h_mask:
                        continue
                    omm_sys.setParticleMass(atom.index, 0 * dalton)
                    pinned_protein_indices.add(atom.index)
            if pinned_ca_indices and parsed_ca != "frozen" and logger is not None:
                logger.warning(
                    f"Pinning CA atoms on {len(pinned_ca_indices)} unmasked existing residue(s) "
                    f"despite ca_restraint={parsed_ca!r} (pass ignore_existing=True to relax existing residues)."
                )

        built_restraint: Any = None
        built_restrained_cas: list[int] = []
        if parsed_ca == "frozen":
            for atom_idx in ca_atom_indices:
                if atom_idx not in pinned_ca_indices:
                    omm_sys.setParticleMass(atom_idx, 0 * dalton)
                    pinned_protein_indices.add(atom_idx)
        elif isinstance(parsed_ca, float) and parsed_ca > 0.0 and hasattr(openmm, "CustomExternalForce"):
            built_restrained_cas = [
                atom_idx for atom_idx in ca_atom_indices if atom_idx not in pinned_ca_indices
            ]
            if built_restrained_cas:
                expr = (
                    "0.5 * k_ca * periodicdistance(x, y, z, x0, y0, z0)^2"
                    if pbc
                    else "0.5 * k_ca * ((x - x0)^2 + (y - y0)^2 + (z - z0)^2)"
                )
                built_restraint = openmm.CustomExternalForce(expr)
                built_restraint.addGlobalParameter("k_ca", float(parsed_ca))
                built_restraint.addPerParticleParameter("x0")
                built_restraint.addPerParticleParameter("y0")
                built_restraint.addPerParticleParameter("z0")
                for atom_idx in built_restrained_cas:
                    coord_ang = prot_pos_ang[atom_idx]
                    built_restraint.addParticle(
                        atom_idx,
                        [float(coord_ang[0]) * 0.1, float(coord_ang[1]) * 0.1, float(coord_ang[2]) * 0.1],
                    )
                omm_sys.addForce(built_restraint)

        if len(pinned_protein_indices) == n_prot and logger is not None:
            logger.warning(
                f"All {n_prot} protein atoms in the OpenMM system are pinned (mass 0); "
                "energy minimization cannot move any atoms (pass ignore_existing=True or ca_restraint='free' to relax)."
            )

        platform_names = [
            Platform.getPlatform(i).getName() for i in range(Platform.getNumPlatforms())
        ]
        dev_l = device.lower()
        if dev_l == "auto":
            candidates = (
                [p for p in ("CUDA", "OpenCL", "CPU", "Reference") if p in platform_names]
                or ["CPU", "Reference"]
            )
        elif dev_l == "opencl":
            candidates = (
                [p for p in ("OpenCL", "CPU", "Reference") if p in platform_names]
                or ["CPU", "Reference"]
            )
            if "OpenCL" not in candidates and logger is not None:
                logger.warning(f"OpenCL not supported in OpenMM. Setting device to {candidates[0]}.")
        elif dev_l == "cuda":
            candidates = (
                [p for p in ("CUDA", "CPU", "Reference") if p in platform_names]
                or ["CPU", "Reference"]
            )
            if "CUDA" not in candidates and logger is not None:
                logger.warning(f"CUDA not supported in OpenMM. Setting device to {candidates[0]}.")
        elif dev_l == "cpu":
            candidates = (
                [p for p in ("CPU", "Reference") if p in platform_names]
                or ["CPU", "Reference"]
            )
            if "CPU" not in candidates and logger is not None:
                logger.warning(f"CPU platform not supported in OpenMM. Setting device to {candidates[0]}.")
        else:
            raise MinimizationError(f"Unsupported minimization device: '{device}'")

        built_ctx = None
        built_platform = candidates[-1]
        last_exc: Exception | None = None
        for cand_idx, cand_name in enumerate(candidates):
            try:
                platform = Platform.getPlatformByName(cand_name)
                integrator = VerletIntegrator(1.0 * femtoseconds)
                built_ctx = Context(omm_sys, integrator, platform)
                built_ctx.setPositions(positions_qty)
                built_platform = cand_name
                break
            except (OpenMMException, ValueError) as exc:
                last_exc = exc
                if cand_idx < len(candidates) - 1:
                    if logger is not None:
                        logger.warning(
                            f"OpenMM platform '{cand_name}' failed to initialize ({exc}); falling back."
                        )
                    continue
                if logger is not None:
                    logger.error(f"Failed to initialize OpenMM context ({exc})")
                raise MinimizationError(f"Failed to initialize OpenMM context: {exc}") from exc

        if built_ctx is None:
            raise MinimizationError(f"Failed to initialize OpenMM context: {last_exc}")

        return omm_sys, built_ctx, built_platform, built_restraint, built_restrained_cas

    cache_key: Any = None
    if _session_cache is not None:
        cache_key = (
            len(cgback_system),
            tuple(omm_residue_sig_list),
            cgback_system.chain_ids.tobytes(),
            cgback_system.loc_types.tobytes(),
            bool(ignore_existing),
            cgback_system.heavy_mask.tobytes(),
            cgback_system.hydrogen_mask.tobytes(),
            tuple(atom_mapping),
            tuple(restored_cys_hg_res),
            tuple(active_disulfides),
            force_field.lower(),
            solvent.lower(),
            parsed_ca,
            bool(pbc),
            effective_cutoff,
            bool(hetatm_obstacles),
            tuple(cap_exclusions),
            tuple(obs_radii_nm),
            tuple(skipped_single_res),
            device.lower(),
        )

    reused = False
    openmm_system: Any = None
    context: Any = None
    chosen_platform = "CPU"
    restraint_force: Any = None
    restrained_cas: list[int] = []

    if _session_cache is not None and cache_key in _session_cache:
        (
            cached_system,
            cached_context,
            cached_platform,
            cached_n_prot,
            cached_atom_mapping,
            cached_restraint_force,
            cached_restrained_cas,
        ) = _session_cache[cache_key]
        can_reuse = (
            cached_n_prot == n_prot
            and cached_atom_mapping == atom_mapping
            and (not pbc or hasattr(cached_context, "setPeriodicBoxVectors"))
            and (
                cached_restraint_force is None
                or (
                    hasattr(cached_restraint_force, "setParticleParameters")
                    and hasattr(cached_restraint_force, "updateParametersInContext")
                )
            )
        )
        if can_reuse:
            try:
                if pbc and box_vectors_ang is not None:
                    if hasattr(openmm, "Vec3"):
                        vecs = tuple(
                            openmm.Vec3(float(v[0]) * 0.1, float(v[1]) * 0.1, float(v[2]) * 0.1)
                            * nanometers
                            for v in box_vectors_ang
                        )
                    else:
                        vecs = tuple((v * 0.1) * nanometers for v in box_vectors_ang)
                    cached_context.setPeriodicBoxVectors(*vecs)
                if cached_restraint_force is not None and cached_restrained_cas:
                    for r_idx, atom_idx in enumerate(cached_restrained_cas):
                        coord_ang = prot_pos_ang[atom_idx]
                        cached_restraint_force.setParticleParameters(
                            r_idx,
                            atom_idx,
                            [
                                float(coord_ang[0]) * 0.1,
                                float(coord_ang[1]) * 0.1,
                                float(coord_ang[2]) * 0.1,
                            ],
                        )
                    cached_restraint_force.updateParametersInContext(cached_context)
                cached_context.setPositions(positions_qty)
                openmm_system = cached_system
                context = cached_context
                chosen_platform = cached_platform
                restraint_force = cached_restraint_force
                restrained_cas = cached_restrained_cas
                reused = True
            except OpenMMException:
                _session_cache.pop(cache_key, None)
                reused = False
        else:
            _session_cache.pop(cache_key, None)

    if not reused:
        openmm_system, context, chosen_platform, restraint_force, restrained_cas = _build_context()
        if _session_cache is not None:
            if len(_session_cache) >= 8:
                _session_cache.clear()
            _session_cache[cache_key] = (
                openmm_system,
                context,
                chosen_platform,
                n_prot,
                atom_mapping,
                restraint_force,
                restrained_cas,
            )

    initial_energy_kj: float | None = None
    final_energy_kj: float | None = None
    state: Any = None
    for attempt in (0, 1):
        if logger is not None:
            logger.info(f"Performing energy minimization with platform '{chosen_platform}'")
            logger.info(
                f"Max iterations: {iterations_val} | Tolerance: {tolerance_val} kJ/(mol*nm)"
            )
        initial_energy_kj = None
        final_energy_kj = None
        try:
            try:
                st0 = context.getState(getEnergy=True)
                if hasattr(st0, "getPotentialEnergy"):
                    raw_e0 = float(st0.getPotentialEnergy() / kilojoules_per_mole)
                    initial_energy_kj = raw_e0 if math.isfinite(raw_e0) else None
            except Exception:
                initial_energy_kj = None

            tol_qty = tolerance_val * kilojoules_per_mole / nanometers
            reporter = _create_reporter(MinimizationReporter, log_interval_val, logger)
            LocalEnergyMinimizer.minimize(context, tol_qty, iterations_val, reporter=reporter)

            state = context.getState(getPositions=True, getEnergy=True)
            try:
                if hasattr(state, "getPotentialEnergy"):
                    final_energy_kj = float(state.getPotentialEnergy() / kilojoules_per_mole)
            except Exception:
                final_energy_kj = None
            break
        except OpenMMException as exc:
            if reused and attempt == 0:
                if _session_cache is not None:
                    _session_cache.pop(cache_key, None)
                reused = False
                openmm_system, context, chosen_platform, restraint_force, restrained_cas = (
                    _build_context()
                )
                if _session_cache is not None:
                    if len(_session_cache) >= 8:
                        _session_cache.clear()
                    _session_cache[cache_key] = (
                        openmm_system,
                        context,
                        chosen_platform,
                        n_prot,
                        atom_mapping,
                        restraint_force,
                        restrained_cas,
                    )
                continue
            if logger is not None:
                logger.error(f"OpenMM energy minimization failed ({exc})")
            raise MinimizationError(f"OpenMM energy minimization failed: {exc}") from exc
        except ValueError as exc:
            if logger is not None:
                logger.error(f"OpenMM energy minimization failed ({exc})")
            raise MinimizationError(f"OpenMM energy minimization failed: {exc}") from exc

    minimized_positions = np.asarray(state.getPositions(asNumpy=True) / angstroms, dtype=np.float64)
    if rotate_coords:
        assert frame_box_rot is not None
        minimized_positions = minimized_positions @ frame_box_rot.T
    if (
        not np.isfinite(minimized_positions).all()
        or not np.isfinite(minimized_positions[:n_prot].astype(np.float32)).all()
    ):
        if logger is not None:
            logger.error("OpenMM energy minimization produced non-finite coordinates.")
        raise MinimizationError("OpenMM energy minimization produced non-finite coordinates.")
    if final_energy_kj is not None and not math.isfinite(final_energy_kj):
        if logger is not None:
            logger.error(f"OpenMM energy minimization produced non-finite energy ({final_energy_kj}).")
        raise MinimizationError(
            f"OpenMM energy minimization produced non-finite energy ({final_energy_kj})."
        )

    for omm_idx, (res_idx, is_hydrogen, atom_slot) in enumerate(atom_mapping):
        if is_hydrogen:
            cgback_system.hydrogen_coordinates[res_idx, atom_slot] = minimized_positions[omm_idx]
        else:
            cgback_system.heavy_coordinates[res_idx, atom_slot] = minimized_positions[omm_idx]

    return MinimizationResult(
        initial_energy_kj=initial_energy_kj,
        final_energy_kj=final_energy_kj,
        platform=chosen_platform,
        skipped_single_residues=len(skipped_single_res),
    )


energy_minimization = minimize_energy

__all__ = [
    "MinimizationError",
    "MinimizationResult",
    "energy_minimization",
    "minimize_energy",
]
