from logging import Logger
from typing import Any

import numpy as np
from numpy.typing import NDArray

from cgback.system import System
from cgback.topology import (
    BACKBONE_ATOM_TYPE_ENCODER,
    HEAVY_ATOM_ELEMENTS,
    HEAVY_ATOM_TYPE_DECODER,
    HEAVY_ATOM_TYPE_ENCODER,
    HYDROGEN_ATOM_TYPE_DECODER,
    RESIDUE_HEAVY_HEAVY_BOND_INDEXES,
    RESIDUE_HEAVY_HYDROGEN_BOND_INDEXES,
    RESIDUE_TYPE_DECODER,
    detect_disulfide_bonds,
)


class MinimizationError(RuntimeError):
    """Raised when OpenMM minimization cannot be configured or fails."""


def _create_reporter(
    reporter_base: type, epsilon: float, interval: int, logger: Logger | None
) -> Any:
    class CustomMinimizationReporter(reporter_base):
        def __init__(self) -> None:
            super().__init__()
            self.interval = interval
            self.epsilon = epsilon
            self.logger = logger

        def report(self, iteration, x, grad, args=None):
            e_kj = args["system energy"]
            if (
                self.interval > 0
                and iteration % self.interval == 0
                and iteration > 0
                and self.logger is not None
            ):
                gnorm = np.sqrt(np.mean(np.square(grad)))
                xnorm = np.sqrt(np.mean(np.square(x)))
                xnorm = 1.0 if xnorm < 1.0 else xnorm
                judge = gnorm / xnorm
                self.logger.info(
                    f"Iteration: {iteration:6d} | Energy: {e_kj:12.3f} kJ/mol | Judge: {judge:9.3f}"
                )
            return False

    return CustomMinimizationReporter()


def minimize_energy(
    cgback_system: System,
    cutoff: float = 30.0,
    iterations: int = 0,
    tolerance: float = 10.0,
    log_interval: int = 50,
    ignore_existing: bool = False,
    device: str = "auto",
    logger: Logger | None = None,
) -> None:
    if len(cgback_system) == 0:
        raise MinimizationError("Cannot minimize an empty system.")

    try:
        from openmm import OpenMMException
        from openmm.app import CutoffNonPeriodic, Element, ForceField, Topology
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

    topology = Topology()
    elem_cache = {sym: Element.getBySymbol(sym) for sym in ("C", "N", "O", "S", "H")}

    positions_ang: list[NDArray] = []
    atom_mapping: list[tuple[int, bool, int]] = []
    res_heavy_atoms: list[dict[int, Any]] = []
    omm_residues: list[Any] = []

    n_slot = BACKBONE_ATOM_TYPE_ENCODER["N"]
    c_slot = BACKBONE_ATOM_TYPE_ENCODER["C"]
    current_chain = None
    prev_c_atom = None

    for idx in range(len(cgback_system)):
        if idx == 0 or cgback_system.chain_ids[idx] != cgback_system.chain_ids[idx - 1]:
            chain_label = (
                str(cgback_system.chain_names[idx])
                if cgback_system.chain_names is not None
                else str(int(cgback_system.chain_ids[idx]) + 1)
            )
            current_chain = topology.addChain(id=chain_label)
            prev_c_atom = None

        res_type = int(cgback_system.residue_types[idx])
        res_name = RESIDUE_TYPE_DECODER[res_type]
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
        omm_res = topology.addResidue(res_name, current_chain, id=res_id_str, insertionCode=ins_code)
        omm_residues.append(omm_res)

        heavy_atoms: dict[int, Any] = {}
        heavy_names = HEAVY_ATOM_TYPE_DECODER[res_type]
        heavy_elems = HEAVY_ATOM_ELEMENTS[res_type]
        res_heavy_coords = cgback_system.heavy_coordinates[idx]
        for slot_idx, (atom_name, elem_sym) in enumerate(zip(heavy_names, heavy_elems)):
            coord = res_heavy_coords[slot_idx]
            if not np.isfinite(coord).all():
                continue
            elem = elem_cache.get(elem_sym) or Element.getBySymbol(elem_sym)
            omm_atom = topology.addAtom(atom_name, elem, omm_res)
            heavy_atoms[slot_idx] = omm_atom
            positions_ang.append(coord)
            atom_mapping.append((idx, False, slot_idx))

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
            atom_mapping.append((idx, True, slot_idx))

        for s1, s2 in RESIDUE_HEAVY_HEAVY_BOND_INDEXES[res_name]:
            a1 = heavy_atoms.get(s1)
            a2 = heavy_atoms.get(s2)
            if a1 is not None and a2 is not None:
                topology.addBond(a1, a2)

        for hs, ys in RESIDUE_HEAVY_HYDROGEN_BOND_INDEXES[res_name]:
            ha = heavy_atoms.get(hs)
            ya = h_atoms.get(ys)
            if ha is not None and ya is not None:
                topology.addBond(ha, ya)

        if (
            idx > 0
            and cgback_system.chain_ids[idx] == cgback_system.chain_ids[idx - 1]
            and prev_c_atom is not None
            and n_slot in heavy_atoms
        ):
            topology.addBond(prev_c_atom, heavy_atoms[n_slot])

        prev_c_atom = heavy_atoms.get(c_slot)
        res_heavy_atoms.append(heavy_atoms)

    sg_slot = HEAVY_ATOM_TYPE_ENCODER["CYS"]["SG"]
    for res_i, res_j in detect_disulfide_bonds(cgback_system):
        sg_i = res_heavy_atoms[res_i].get(sg_slot)
        sg_j = res_heavy_atoms[res_j].get(sg_slot)
        if sg_i is not None and sg_j is not None:
            topology.addBond(sg_i, sg_j)

    if not positions_ang:
        raise MinimizationError("Cannot minimize a system with no finite atomic coordinates.")

    positions_nm = np.asarray(positions_ang, dtype=np.float64) * 0.1
    positions_qty = positions_nm * nanometers

    force_field = ForceField("amber99sbildn.xml", "amber99_obc.xml")
    try:
        openmm_system = force_field.createSystem(
            topology,
            nonbondedMethod=CutoffNonPeriodic,
            nonbondedCutoff=cutoff * angstroms,
            constraints=None,
        )
    except OpenMMException as exc:
        if logger is not None:
            logger.error(f"Failed to create OpenMM system ({str(exc)})")
        raise MinimizationError(f"Failed to create OpenMM system: {exc}") from exc

    if logger is not None:
        logger.info("Performing energy minimization with force fields 'AMBER99SB-ILDN' and 'AMBER99 OBC'")
        logger.info(f"Performing energy minimization with a non-bonded cutoff of {cutoff:.1f} Å")
        logger.info("Performing energy minimization without PBC")

    if not ignore_existing:
        for atom in topology.atoms():
            if atom.name == "CA":
                openmm_system.setParticleMass(atom.index, 0 * dalton)

        for omm_res, system_heavy_mask, system_hydrogen_mask in zip(
            omm_residues, cgback_system.heavy_mask, cgback_system.hydrogen_mask
        ):
            if system_heavy_mask:
                continue
            for atom in omm_res.atoms():
                if atom.name.startswith("H") and system_hydrogen_mask:
                    continue
                openmm_system.setParticleMass(atom.index, 0 * dalton)

    platform_names = [
        Platform.getPlatform(i).getName() for i in range(Platform.getNumPlatforms())
    ]
    if device == "auto":
        platform_name = (
            "CUDA" if "CUDA" in platform_names else "OpenCL" if "OpenCL" in platform_names else "CPU"
        )
    elif device == "opencl":
        platform_name = "OpenCL" if "OpenCL" in platform_names else "CPU"
        if platform_name == "CPU" and logger is not None:
            logger.warning("OpenCL not supported in OpenMM. Setting device to CPU.")
    elif device == "cuda":
        platform_name = "CUDA" if "CUDA" in platform_names else "CPU"
        if platform_name == "CPU" and logger is not None:
            logger.warning("CUDA not supported in OpenMM. Setting device to CPU.")
    elif device == "cpu":
        platform_name = "CPU"
    else:
        raise MinimizationError(f"Unsupported minimization device: '{device}'")

    platform = Platform.getPlatformByName(platform_name)
    if logger is not None:
        logger.info(f"Performing energy minimization with platform '{platform_name}'")

    try:
        integrator = VerletIntegrator(1.0 * femtoseconds)
        context = Context(openmm_system, integrator, platform)
        context.setPositions(positions_qty)
        if logger is not None:
            logger.info(
                f"Performing energy minimization with {iterations} max iterations and a tolerance of {tolerance} kJ/mol"
            )

        positions = context.getState(getPositions=True).getPositions(asNumpy=True) / nanometers
        mean = np.mean(np.sum(np.square(positions), axis=1))
        norm = 1.0 if mean < 1.0 else np.sqrt(mean)
        epsilon = float(tolerance / norm)
        if logger is not None:
            logger.info(f"Performing energy minimization with epsilon {epsilon:.3f}")

        tol_qty = tolerance * kilojoules_per_mole / nanometers
        reporter = _create_reporter(MinimizationReporter, epsilon, log_interval, logger)
        LocalEnergyMinimizer.minimize(context, tol_qty, iterations, reporter=reporter)
    except OpenMMException as exc:
        if logger is not None:
            logger.error(f"Failed to initialize OpenMM context ({str(exc)})")
        raise MinimizationError(f"Failed to initialize OpenMM context: {exc}") from exc

    state = context.getState(getPositions=True)
    minimized_positions = state.getPositions(asNumpy=True) / angstroms

    for omm_idx, (res_idx, is_hydrogen, atom_slot) in enumerate(atom_mapping):
        if is_hydrogen:
            cgback_system.hydrogen_coordinates[res_idx, atom_slot] = minimized_positions[omm_idx]
        else:
            cgback_system.heavy_coordinates[res_idx, atom_slot] = minimized_positions[omm_idx]


energy_minimization = minimize_energy

