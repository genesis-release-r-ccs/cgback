"""Multi-MODEL, MD trajectory streaming, and SDEdit temporal-coherence alignment."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from cgback.config import structure_format_from_path, validate_input_path
from cgback.exceptions import ConfigurationError, InputFileError
from cgback.parser import (
    systems_from_cif_path,
    systems_from_pdb_path,
)
from cgback.system import System
from cgback.topology import (
    BACKBONE_ATOM_TYPE_ENCODER,
    box_vectors_to_cell_params,
    format_cryst1_from_cell,
)

_CA_SLOT = BACKBONE_ATOM_TYPE_ENCODER["CA"]
_EPS = 1e-8


def _local_ca_frames(
    ca_coords: NDArray[np.float32], chain_ids: NDArray[np.uint32]
) -> NDArray[np.float32]:
    """Compute a right-handed (3, 3) orthonormal local CA frame for every residue.

    Uses ``(CA[i-1], CA[i], CA[i+1])`` on the same chain (or forward/backward
    triplets at chain termini), falling back to identity on chains of length < 3.
    """
    n = len(ca_coords)
    frames = np.broadcast_to(np.eye(3, dtype=np.float32), (n, 3, 3)).copy()
    if n < 3:
        return frames

    ca = ca_coords.astype(np.float64, copy=False)
    for i in range(n):
        cid = chain_ids[i]
        has_prev = i > 0 and chain_ids[i - 1] == cid
        has_next = i + 1 < n and chain_ids[i + 1] == cid
        if has_prev and has_next:
            p_prev, p_curr, p_next = ca[i - 1], ca[i], ca[i + 1]
        elif has_next and i + 2 < n and chain_ids[i + 2] == cid:
            p_prev, p_curr, p_next = ca[i], ca[i + 1], ca[i + 2]
        elif has_prev and i - 2 >= 0 and chain_ids[i - 2] == cid:
            p_prev, p_curr, p_next = ca[i - 2], ca[i - 1], ca[i]
        else:
            continue

        if not (np.isfinite(p_prev).all() and np.isfinite(p_curr).all() and np.isfinite(p_next).all()):
            continue

        v_fwd = p_next - p_curr
        v_bwd = p_prev - p_curr
        nf = float(np.linalg.norm(v_fwd))
        nb = float(np.linalg.norm(v_bwd))
        if nf <= _EPS or nb <= _EPS:
            continue
        u_fwd = v_fwd / nf
        u_bwd = v_bwd / nb

        e1 = u_fwd - u_bwd
        n1 = float(np.linalg.norm(e1))
        e1 = u_fwd if n1 <= _EPS else e1 / n1

        e3 = np.cross(u_fwd, u_bwd)
        n3 = float(np.linalg.norm(e3))
        if n3 <= _EPS:
            # Collinear fallback: deterministic orthogonal vector
            ref = np.array([1.0, 0.0, 0.0]) if abs(e1[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
            e3 = np.cross(e1, ref)
            n3 = float(np.linalg.norm(e3))
            if n3 <= _EPS:
                continue
        e3 = e3 / n3
        e2 = np.cross(e3, e1)

        frames[i, :, 0] = e1
        frames[i, :, 1] = e2
        frames[i, :, 2] = e3

    return frames


def align_previous_frame_to_ca(
    prev_system: System,
    curr_system: System,
    indexes: NDArray[np.intp],
) -> NDArray[np.float32] | None:
    """Rigidly transport frame ``t-1`` heavy atoms into frame ``t`` local CA frames.

    Returns an array of shape ``(len(indexes), 15, 3)`` with local coordinates
    centered at ``[0, 0, 0]`` for each target residue, or ``None`` if systems
    do not share the same residue layout or have non-finite previous heavy atoms.
    """
    if len(prev_system) != len(curr_system) or len(indexes) == 0:
        return None
    if not np.array_equal(prev_system.residue_types, curr_system.residue_types):
        return None

    r_prev = _local_ca_frames(prev_system.heavy_coordinates[:, _CA_SLOT], prev_system.chain_ids)
    r_curr = _local_ca_frames(curr_system.heavy_coordinates[:, _CA_SLOT], curr_system.chain_ids)

    # Q[i] = R_curr[i] @ R_prev[i].T transforms a vector from frame t-1 into frame t
    q_rot = np.einsum("nij,nkj->nik", r_curr[indexes], r_prev[indexes])
    prev_rel = (
        prev_system.heavy_coordinates[indexes] - prev_system.heavy_coordinates[indexes, 1:2, :]
    )
    aligned = np.einsum("nkj,naj->nak", q_rot, prev_rel).astype(np.float32)
    aligned[:, _CA_SLOT, :] = 0.0
    return aligned


def iter_trajectory_frames(
    topology_path: str | Path,
    trajectory_path: str | Path | None = None,
    *,
    start: int = 0,
    stop: int | None = None,
    stride: int = 1,
    chain_break_cutoff: float = 4.5,
    logger: logging.Logger | None = None,
) -> Iterator[tuple[int, System]]:
    """Yield ``(frame_index, System)`` pairs from multi-MODEL PDB/mmCIF or MD trajectory files.

    When ``trajectory_path`` is provided (e.g. ``.xtc``, ``.dcd``, ``.trr``, ``.nc``),
    uses ``mdtraj`` or ``MDAnalysis`` if installed. Multi-MODEL PDB/mmCIF files work
    with zero external dependencies.
    """
    log = logger if logger is not None else logging.getLogger(__name__)
    if start < 0:
        raise ConfigurationError(f"start must be >= 0, got {start}")
    if stride < 1:
        raise ConfigurationError(f"stride must be >= 1, got {stride}")
    if stop is not None and stop < 0:
        raise ConfigurationError(f"stop must be >= 0 or None, got {stop}")

    top_path = validate_input_path(topology_path)
    fmt = structure_format_from_path(top_path)

    if trajectory_path is None:
        if fmt == "pdb":
            frames = systems_from_pdb_path(
                top_path, logger=log, all_models=True, chain_break_cutoff=chain_break_cutoff
            )
        else:
            frames = systems_from_cif_path(
                top_path, logger=log, all_models=True, chain_break_cutoff=chain_break_cutoff
            )
        sl = slice(start, stop, stride)
        for frame_idx, sys_frame in zip(range(len(frames))[sl], frames[sl], strict=True):
            if len(sys_frame) == 0:
                raise InputFileError(f"Model {frame_idx + 1} in '{top_path}' contains no valid residues.")
            yield frame_idx, sys_frame
        return

    traj_path = Path(trajectory_path)
    if not traj_path.is_file():
        raise InputFileError(f"Trajectory file not found: '{traj_path}'")

    # If trajectory_path itself is a multi-MODEL PDB/mmCIF, read directly with zero deps
    traj_fmt = structure_format_from_path(traj_path)
    if traj_fmt in ("pdb", "cif"):
        if traj_fmt == "pdb":
            frames = systems_from_pdb_path(
                traj_path, logger=log, all_models=True, chain_break_cutoff=chain_break_cutoff
            )
        else:
            frames = systems_from_cif_path(
                traj_path, logger=log, all_models=True, chain_break_cutoff=chain_break_cutoff
            )
        sl = slice(start, stop, stride)
        for frame_idx, sys_frame in zip(range(len(frames))[sl], frames[sl], strict=True):
            yield frame_idx, sys_frame
        return

    # Load base topology System once
    if fmt == "pdb":
        base_system = systems_from_pdb_path(
            top_path, logger=log, all_models=False, chain_break_cutoff=chain_break_cutoff
        )[0]
    else:
        base_system = systems_from_cif_path(
            top_path, logger=log, all_models=False, chain_break_cutoff=chain_break_cutoff
        )[0]
    if len(base_system) == 0:
        raise InputFileError(f"Topology file contains no valid residues: '{top_path}'")

    # Try mdtraj, then MDAnalysis
    mdtraj = None
    try:
        import mdtraj as _mdtraj

        mdtraj = _mdtraj
    except ImportError:
        pass

    if mdtraj is not None:
        yield from _iter_with_mdtraj(mdtraj, top_path, traj_path, base_system, start, stop, stride)
        return

    mda = None
    try:
        import MDAnalysis as _mda

        mda = _mda
    except ImportError:
        pass

    if mda is not None:
        yield from _iter_with_mdanalysis(mda, top_path, traj_path, base_system, start, stop, stride)
        return

    raise ConfigurationError(
        f"Reading '{traj_path.suffix}' trajectories requires optional 'mdtraj' or 'MDAnalysis'. "
        "Install one (e.g. `pip install mdtraj` or `pip install MDAnalysis`) or convert to multi-MODEL PDB/mmCIF."
    )


def _iter_with_mdtraj(
    mdtraj: object,
    top_path: Path,
    traj_path: Path,
    base_system: System,
    start: int,
    stop: int | None,
    stride: int,
) -> Iterator[tuple[int, System]]:
    traj = mdtraj.load(str(traj_path), top=str(top_path))  # type: ignore[attr-defined]
    ca_atom_indices = traj.topology.select("name CA")
    if len(ca_atom_indices) != len(base_system):
        raise InputFileError(
            f"Trajectory CA atom count ({len(ca_atom_indices)}) does not match topology residue count ({len(base_system)})."
        )
    sl = slice(start, stop, stride)
    indices = range(traj.n_frames)[sl]
    for frame_idx in indices:
        frame_sys = base_system.clone()
        frame_sys.heavy_coordinates.fill(np.nan)
        frame_sys.hydrogen_coordinates.fill(np.nan)
        frame_sys.heavy_coordinates[:, _CA_SLOT, :] = (
            traj.xyz[frame_idx, ca_atom_indices, :] * 10.0  # nm -> Angstroms
        ).astype(np.float32)
        frame_sys.heavy_mask.fill(True)
        frame_sys.hydrogen_mask.fill(True)
        if traj.unitcell_vectors is not None:
            box_ang = np.asarray(traj.unitcell_vectors[frame_idx] * 10.0, dtype=np.float64)
            frame_sys.box_vectors = box_ang
            params = box_vectors_to_cell_params(box_ang)
            if params is not None:
                frame_sys.cryst1 = format_cryst1_from_cell(*params)
        yield frame_idx, frame_sys


def _iter_with_mdanalysis(
    mda: object,
    top_path: Path,
    traj_path: Path,
    base_system: System,
    start: int,
    stop: int | None,
    stride: int,
) -> Iterator[tuple[int, System]]:
    u = mda.Universe(str(top_path), str(traj_path))  # type: ignore[attr-defined]
    ca_atoms = u.select_atoms("name CA")
    if len(ca_atoms) != len(base_system):
        raise InputFileError(
            f"Trajectory CA atom count ({len(ca_atoms)}) does not match topology residue count ({len(base_system)})."
        )
    for ts in u.trajectory[start:stop:stride]:
        frame_sys = base_system.clone()
        frame_sys.heavy_coordinates.fill(np.nan)
        frame_sys.hydrogen_coordinates.fill(np.nan)
        frame_sys.heavy_coordinates[:, _CA_SLOT, :] = np.asarray(
            ca_atoms.positions, dtype=np.float32
        )
        frame_sys.heavy_mask.fill(True)
        frame_sys.hydrogen_mask.fill(True)
        if getattr(ts, "triclinic_dimensions", None) is not None:
            box_ang = np.asarray(ts.triclinic_dimensions, dtype=np.float64)
            frame_sys.box_vectors = box_ang
            params = box_vectors_to_cell_params(box_ang)
            if params is not None:
                frame_sys.cryst1 = format_cryst1_from_cell(*params)
        yield int(ts.frame), frame_sys


__all__ = [
    "align_previous_frame_to_ca",
    "iter_trajectory_frames",
]
