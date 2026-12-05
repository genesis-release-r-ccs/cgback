"""Optional in-memory OpenMM energy minimization bridge for CGBack."""

from __future__ import annotations

from dataclasses import dataclass
from logging import Logger
from typing import Any

import numpy as np
from numpy.typing import NDArray

from cgback.config import parse_ca_restraint
from cgback.exceptions import MinimizationError
from cgback.system import System
from cgback.topology import (
    BACKBONE_ATOM_TYPE_ENCODER,
    ELEMENT_VDW_RADII,
    HEAVY_ATOM_ELEMENTS,
    HEAVY_ATOM_TYPE_DECODER,
    HEAVY_ATOM_TYPE_ENCODER,
    HYDROGEN_ATOM_TYPE_DECODER,
    LOC_TYPE_ENCODER,
    PROTONATION_ALIAS_MAP,
    RESIDUE_HEAVY_HEAVY_BOND_INDEXES,
    RESIDUE_HEAVY_HYDROGEN_BOND_INDEXES,
    RESIDUE_TYPE_DECODER,
    detect_disulfide_bonds,
    parse_cryst1_box,
)

_N_SLOT = BACKBONE_ATOM_TYPE_ENCODER["N"]
_C_SLOT = BACKBONE_ATOM_TYPE_ENCODER["C"]
_SG_SLOT = HEAVY_ATOM_TYPE_ENCODER["CYS"]["SG"]
_CYS_HG_SLOT = 7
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

        def report(self, iteration: int, x: Any, grad: Any, args: dict[str, Any] | None = None) -> bool:
            if (
                self.interval > 0
                and iteration > 0
                and iteration % self.interval == 0
                and self.logger is not None
            ):
                e_kj = args.get("system energy", float("nan")) if isinstance(args, dict) else float("nan")
                rms_force = float(np.sqrt(np.mean(np.square(grad)))) if grad is not None else float("nan")
                self.logger.info(
                    f"Iteration: {iteration:6d} | Energy: {e_kj:12.3f} kJ/mol | "
                    f"RMS force: {rms_force:9.3f} kJ/(mol*nm)"
                )
            return False

    return CustomMinimizationReporter()


def _extract_obstacle_atoms(cgback_system: System) -> tuple[NDArray[np.float64], list[float]]:
    """Collect heavy HETATM / passthrough obstacle positions (Å) and scaled VdW radii (nm)."""
    coords: list[list[float]] = []
    radii_nm: list[float] = []
    if cgback_system.hetatm_records:
        for rec in cgback_system.hetatm_records:
            elem = (rec.element.strip() or (rec.atom_name[0] if rec.atom_name else "C")).upper()
            if elem in ("H", "D"):
                continue
            if not (np.isfinite(rec.x) and np.isfinite(rec.y) and np.isfinite(rec.z)):
                continue
            coords.append([float(rec.x), float(rec.y), float(rec.z)])
            vdw_ang = ELEMENT_VDW_RADII.get(elem, 1.70)
            radii_nm.append(vdw_ang * _OBSTACLE_VDW_SCALE * 0.1)
    elif cgback_system.hetatm_coordinates is not None and len(cgback_system.hetatm_coordinates) > 0:
        arr = cgback_system.hetatm_coordinates
        valid = np.isfinite(arr).all(axis=1)
        for pt in arr[valid]:
            coords.append([float(pt[0]), float(pt[1]), float(pt[2])])
            radii_nm.append(1.70 * _OBSTACLE_VDW_SCALE * 0.1)

    if not coords:
        return np.empty((0, 3), dtype=np.float64), []
    return np.asarray(coords, dtype=np.float64), radii_nm


def _add_hetatm_obstacle_force(
    openmm_mod: Any,
    openmm_system: Any,
    protein_radii_nm: list[float],
    obstacle_radii_nm: list[float],
    pbc: bool,
    dalton: Any,
    cutoff_nm: float = _OBSTACLE_CUTOFF_NM,
) -> None:
    """Add frozen neutral obstacle particles + smooth repulsive CustomNonbondedForce."""
    if not obstacle_radii_nm:
        return
    if not hasattr(openmm_mod, "CustomNonbondedForce"):
        return

    n_prot = len(protein_radii_nm)
    n_obs = len(obstacle_radii_nm)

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
    if nb_exclusions and hasattr(obs_force, "addExclusion"):
        for p1, p2 in nb_exclusions:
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
) -> MinimizationResult:
    """Minimize ``cgback_system`` in memory using OpenMM.

    Parameters
    ----------
    ignore_existing:
        When ``False`` (default), atoms belonging to already-complete input
        residues (``heavy_mask == False``) are pinned (mass 0). When ``True``,
        existing non-CA atoms are allowed to relax freely.
    ca_restraint:
        Controls CA atoms independently of ``ignore_existing``:
        ``"frozen"`` (default, mass 0), ``"free"`` / ``0.0`` (unrestrained), or
        a positive float ``K`` in ``kJ/(mol*nm^2)`` for harmonic position restraints.
    """
    if len(cgback_system) == 0:
        raise MinimizationError("Cannot minimize an empty system.")

    parsed_ca = parse_ca_restraint(ca_restraint)
    ff_files = _resolve_forcefield_files(force_field, solvent)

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

    # Resolve periodic box if PBC requested
    box_vectors_ang: NDArray[np.float64] | None = None
    effective_cutoff = float(cutoff)
    if pbc:
        box_vectors_ang = (
            cgback_system.box_vectors
            if cgback_system.box_vectors is not None
            else parse_cryst1_box(cgback_system.cryst1)
        )
        if box_vectors_ang is None:
            raise MinimizationError(
                "PBC energy minimization requested, but System has no CRYST1 or box vectors."
            )
        min_box_ang = float(min(np.linalg.norm(box_vectors_ang[i]) for i in range(3)))
        max_allowed = 0.49 * min_box_ang
        if max_allowed <= 1.0:
            raise MinimizationError(f"Periodic box is too small for minimization ({min_box_ang:.2f} Å).")
        if effective_cutoff > max_allowed:
            if logger is not None:
                logger.warning(
                    f"Non-bonded cutoff {effective_cutoff:.1f} Å exceeds half the minimum periodic "
                    f"box length ({min_box_ang:.2f} Å); clamping cutoff to {max_allowed:.2f} Å."
                )
            effective_cutoff = max_allowed

    topology = Topology()
    elem_cache = {sym: Element.getBySymbol(sym) for sym in ("C", "N", "O", "S", "H")}

    positions_ang: list[NDArray[np.float32]] = []
    protein_radii_nm: list[float] = []
    atom_mapping: list[tuple[int, bool, int]] = []
    res_heavy_atoms: dict[int, dict[int, Any]] = {}
    omm_residues: list[tuple[int, Any]] = []
    ca_atom_indices: list[tuple[int, NDArray[np.float32]]] = []

    current_chain = None
    prev_c_atom = None
    prev_res_idx = -1
    skipped_single_res: list[int] = []

    for idx in range(len(cgback_system)):
        loc = int(cgback_system.loc_types[idx])
        # AMBER XML templates lack single-residue zwitterion templates (NTER | CTER)
        if (loc & _SINGLE_RES_FLAGS) == _SINGLE_RES_FLAGS:
            skipped_single_res.append(idx)
            prev_c_atom = None
            prev_res_idx = -1
            continue

        new_chain = (
            current_chain is None
            or prev_res_idx < 0
            or cgback_system.chain_ids[idx] != cgback_system.chain_ids[prev_res_idx]
            or (loc & _NTER_FLAG) != 0
        )
        if new_chain:
            chain_label = (
                str(cgback_system.chain_names[idx])
                if cgback_system.chain_names is not None
                else str(int(cgback_system.chain_ids[idx]) + 1)
            )
            current_chain = topology.addChain(id=chain_label)
            prev_c_atom = None

        res_type = int(cgback_system.residue_types[idx])
        canonical_res_name = RESIDUE_TYPE_DECODER[res_type]
        omm_res_name = canonical_res_name
        if cgback_system.protonation_states is not None:
            prot = str(cgback_system.protonation_states[idx] or "").strip().upper()
            if prot in _PROTONATION_OUTPUT_NAMES:
                omm_res_name = prot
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
        omm_res = topology.addResidue(omm_res_name, current_chain, id=res_id_str, insertionCode=ins_code)
        omm_residues.append((idx, omm_res))

        heavy_atoms: dict[int, Any] = {}
        heavy_names = HEAVY_ATOM_TYPE_DECODER[res_type]
        heavy_elems = HEAVY_ATOM_ELEMENTS[res_type]
        res_heavy_coords = cgback_system.heavy_coordinates[idx]
        for slot_idx, (atom_name, elem_sym) in enumerate(zip(heavy_names, heavy_elems, strict=True)):
            coord = res_heavy_coords[slot_idx]
            if not np.isfinite(coord).all():
                continue
            elem = elem_cache.get(elem_sym) or Element.getBySymbol(elem_sym)
            omm_atom = topology.addAtom(atom_name, elem, omm_res)
            atom_idx = len(positions_ang)
            heavy_atoms[slot_idx] = omm_atom
            positions_ang.append(coord)
            protein_radii_nm.append(ELEMENT_VDW_RADII.get(elem_sym, 1.70) * _OBSTACLE_VDW_SCALE * 0.1)
            atom_mapping.append((idx, False, slot_idx))
            if atom_name == "CA":
                ca_atom_indices.append((atom_idx, coord))

        h_atoms: dict[int, Any] = {}
        h_names = HYDROGEN_ATOM_TYPE_DECODER[res_type]
        res_h_coords = cgback_system.hydrogen_coordinates[idx]
        for slot_idx, atom_name in enumerate(h_names):
            coord = res_h_coords[slot_idx]
            if not np.isfinite(coord).all():
                continue
            omm_atom = topology.addAtom(atom_name, elem_cache["H"], omm_res)
            h_atoms[slot_idx] = omm_atom
            positions_ang.append(coord)
            protein_radii_nm.append(ELEMENT_VDW_RADII["H"] * _OBSTACLE_VDW_SCALE * 0.1)
            atom_mapping.append((idx, True, slot_idx))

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
            prev_res_idx >= 0
            and idx == prev_res_idx + 1
            and cgback_system.chain_ids[idx] == cgback_system.chain_ids[prev_res_idx]
            and (int(cgback_system.loc_types[prev_res_idx]) & _CTER_FLAG) == 0
            and (loc & _NTER_FLAG) == 0
            and prev_c_atom is not None
            and _N_SLOT in heavy_atoms
        ):
            topology.addBond(prev_c_atom, heavy_atoms[_N_SLOT])

        prev_c_atom = heavy_atoms.get(_C_SLOT)
        prev_res_idx = idx
        res_heavy_atoms[idx] = heavy_atoms

    if skipped_single_res and logger is not None:
        logger.warning(
            f"Excluded {len(skipped_single_res)} isolated single-residue fragment(s) from "
            "OpenMM minimization (no single-residue AMBER template); their coordinates remain fixed."
        )

    # Wire disulfide bonds ONLY when both CYS residues are in Topology, lack HG, and neither is CYM
    for res_i, res_j in detect_disulfide_bonds(cgback_system):
        if res_i not in res_heavy_atoms or res_j not in res_heavy_atoms:
            continue
        if cgback_system.protonation_states is not None:
            prot_i = str(cgback_system.protonation_states[res_i] or "").strip().upper()
            prot_j = str(cgback_system.protonation_states[res_j] or "").strip().upper()
            if prot_i == "CYM" or prot_j == "CYM":
                continue
        hg_i = np.isfinite(cgback_system.hydrogen_coordinates[res_i, _CYS_HG_SLOT]).all()
        hg_j = np.isfinite(cgback_system.hydrogen_coordinates[res_j, _CYS_HG_SLOT]).all()
        if hg_i or hg_j:
            continue
        sg_i = res_heavy_atoms[res_i].get(_SG_SLOT)
        sg_j = res_heavy_atoms[res_j].get(_SG_SLOT)
        if sg_i is not None and sg_j is not None:
            topology.addBond(sg_i, sg_j)

    if not positions_ang:
        raise MinimizationError("Cannot minimize a system with no parameterizable residues.")

    if box_vectors_ang is not None and hasattr(topology, "setPeriodicBoxVectors"):
        if hasattr(openmm, "Vec3"):
            vecs = tuple(
                openmm.Vec3(float(v[0]) * 0.1, float(v[1]) * 0.1, float(v[2]) * 0.1) * nanometers
                for v in box_vectors_ang
            )
            topology.setPeriodicBoxVectors(vecs)
        else:
            box_nm = (box_vectors_ang * 0.1) * nanometers
            topology.setPeriodicBoxVectors(box_nm)

    force_field_obj = ForceField(*ff_files)
    nonbonded_method = CutoffPeriodic if pbc else CutoffNonPeriodic
    try:
        openmm_system = force_field_obj.createSystem(
            topology,
            nonbondedMethod=nonbonded_method,
            nonbondedCutoff=effective_cutoff * angstroms,
            constraints=None,
        )
    except OpenMMException as exc:
        if logger is not None:
            logger.error(f"Failed to create OpenMM system ({exc})")
        raise MinimizationError(f"Failed to create OpenMM system: {exc}") from exc

    # Add frozen steric obstacle spheres for HETATM / non-protein atoms
    obs_coords_ang: NDArray[np.float64] = np.empty((0, 3), dtype=np.float64)
    if hetatm_obstacles:
        obs_coords_ang, obs_radii_nm = _extract_obstacle_atoms(cgback_system)
        if len(obs_radii_nm) > 0:
            _add_hetatm_obstacle_force(
                openmm,
                openmm_system,
                protein_radii_nm,
                obs_radii_nm,
                pbc,
                dalton,
                cutoff_nm=min(_OBSTACLE_CUTOFF_NM, effective_cutoff * 0.1),
            )

    if logger is not None:
        logger.info(f"Energy minimization force field: {force_field} + {solvent} ({', '.join(ff_files)})")
        logger.info(f"Non-bonded cutoff: {effective_cutoff:.1f} Å | PBC: {pbc} | CA: {parsed_ca}")

    # Option B pinning: existing residues (including CA) controlled by ignore_existing; masked CA by ca_restraint
    pinned_ca_indices: set[int] = set()
    if not ignore_existing:
        for res_idx, omm_res in omm_residues:
            if cgback_system.heavy_mask[res_idx]:
                continue
            h_mask = bool(cgback_system.hydrogen_mask[res_idx])
            for atom in omm_res.atoms():
                if atom.name == "CA":
                    openmm_system.setParticleMass(atom.index, 0 * dalton)
                    pinned_ca_indices.add(atom.index)
                    continue
                if atom.name.startswith("H") and h_mask:
                    continue
                openmm_system.setParticleMass(atom.index, 0 * dalton)
        if pinned_ca_indices and parsed_ca != "frozen" and logger is not None:
            logger.warning(
                f"Pinning CA atoms on {len(pinned_ca_indices)} unmasked existing residue(s) "
                f"despite ca_restraint={parsed_ca!r} (pass ignore_existing=True to relax existing residues)."
            )

    if parsed_ca == "frozen":
        for atom_idx, _ in ca_atom_indices:
            if atom_idx not in pinned_ca_indices:
                openmm_system.setParticleMass(atom_idx, 0 * dalton)
    elif isinstance(parsed_ca, float) and parsed_ca > 0.0 and hasattr(openmm, "CustomExternalForce"):
        restrained_cas = [
            (atom_idx, coord_ang)
            for atom_idx, coord_ang in ca_atom_indices
            if atom_idx not in pinned_ca_indices
        ]
        if restrained_cas:
            expr = (
                "0.5 * k_ca * periodicdistance(x, y, z, x0, y0, z0)^2"
                if pbc
                else "0.5 * k_ca * ((x - x0)^2 + (y - y0)^2 + (z - z0)^2)"
            )
            restraint = openmm.CustomExternalForce(expr)
            restraint.addGlobalParameter("k_ca", float(parsed_ca))
            restraint.addPerParticleParameter("x0")
            restraint.addPerParticleParameter("y0")
            restraint.addPerParticleParameter("z0")
            for atom_idx, coord_ang in restrained_cas:
                restraint.addParticle(
                    atom_idx,
                    [float(coord_ang[0]) * 0.1, float(coord_ang[1]) * 0.1, float(coord_ang[2]) * 0.1],
                )
            openmm_system.addForce(restraint)

    # Combine protein + obstacle coordinates into nanometers
    all_positions_ang = (
        np.concatenate((np.asarray(positions_ang, dtype=np.float64), obs_coords_ang), axis=0)
        if len(obs_coords_ang) > 0
        else np.asarray(positions_ang, dtype=np.float64)
    )
    positions_qty = (all_positions_ang * 0.1) * nanometers

    platform_names = [
        Platform.getPlatform(i).getName() for i in range(Platform.getNumPlatforms())
    ]
    dev_l = device.lower()
    if dev_l == "auto":
        candidates = [p for p in ("CUDA", "OpenCL", "CPU") if p in platform_names] or ["CPU"]
    elif dev_l == "opencl":
        candidates = ["OpenCL", "CPU"] if "OpenCL" in platform_names else ["CPU"]
        if candidates[0] == "CPU" and logger is not None:
            logger.warning("OpenCL not supported in OpenMM. Setting device to CPU.")
    elif dev_l == "cuda":
        candidates = ["CUDA", "CPU"] if "CUDA" in platform_names else ["CPU"]
        if candidates[0] == "CPU" and logger is not None:
            logger.warning("CUDA not supported in OpenMM. Setting device to CPU.")
    elif dev_l == "cpu":
        candidates = ["CPU"]
    else:
        raise MinimizationError(f"Unsupported minimization device: '{device}'")

    context = None
    chosen_platform = candidates[-1]
    last_exc: Exception | None = None
    for cand_name in candidates:
        try:
            platform = Platform.getPlatformByName(cand_name)
            integrator = VerletIntegrator(1.0 * femtoseconds)
            context = Context(openmm_system, integrator, platform)
            context.setPositions(positions_qty)
            chosen_platform = cand_name
            break
        except OpenMMException as exc:
            last_exc = exc
            if dev_l == "auto" and cand_name != "CPU":
                if logger is not None:
                    logger.warning(
                        f"OpenMM platform '{cand_name}' failed to initialize ({exc}); falling back."
                    )
                continue
            if logger is not None:
                logger.error(f"Failed to initialize OpenMM context ({exc})")
            raise MinimizationError(f"Failed to initialize OpenMM context: {exc}") from exc

    if context is None:
        raise MinimizationError(f"Failed to initialize OpenMM context: {last_exc}")

    if logger is not None:
        logger.info(f"Performing energy minimization with platform '{chosen_platform}'")
        logger.info(
            f"Max iterations: {iterations} | Tolerance: {tolerance} kJ/(mol*nm)"
        )

    initial_energy_kj: float | None = None
    final_energy_kj: float | None = None
    try:
        try:
            st0 = context.getState(getEnergy=True)
            if hasattr(st0, "getPotentialEnergy"):
                initial_energy_kj = float(st0.getPotentialEnergy() / kilojoules_per_mole)
        except Exception:
            initial_energy_kj = None

        tol_qty = tolerance * kilojoules_per_mole / nanometers
        reporter = _create_reporter(MinimizationReporter, log_interval, logger)
        LocalEnergyMinimizer.minimize(context, tol_qty, iterations, reporter=reporter)

        state = context.getState(getPositions=True, getEnergy=True)
        try:
            if hasattr(state, "getPotentialEnergy"):
                final_energy_kj = float(state.getPotentialEnergy() / kilojoules_per_mole)
        except Exception:
            final_energy_kj = None
    except OpenMMException as exc:
        if logger is not None:
            logger.error(f"OpenMM energy minimization failed ({exc})")
        raise MinimizationError(f"OpenMM energy minimization failed: {exc}") from exc

    minimized_positions = state.getPositions(asNumpy=True) / angstroms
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
