"""Multi-MODEL, MD trajectory streaming, and SDEdit temporal-coherence alignment."""

from __future__ import annotations

import contextlib
import importlib
import logging
from collections import deque
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from cgback.config import (
    is_non_negative_int,
    is_non_negative_number,
    is_positive_int,
    structure_format_from_path,
    validate_input_path,
)
from cgback.exceptions import ConfigurationError, InputFileError
from cgback.parser import (
    _is_hydrogen_hetatm,
    determine_loc_types,
    load_systems_from_path,
)
from cgback.system import System
from cgback.topology import (
    ALTERNATIVE_RESIDUE_NAME,
    BACKBONE_ATOM_TYPE_ENCODER,
    RESIDUE_TYPE_DECODER,
    RESIDUE_TYPE_ENCODER,
    box_vectors_to_cell_params,
    format_cryst1_from_cell,
)

_CA_SLOT = BACKBONE_ATOM_TYPE_ENCODER["CA"]
_EPS = 1e-8
_COLLINEAR_THRESHOLD = 0.05
_SENTINEL = object()


def _orthogonal_fallback(e1: NDArray[np.float64]) -> NDArray[np.float64] | None:
    ref = np.array([1.0, 0.0, 0.0]) if abs(e1[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    perp = np.cross(e1, ref)
    norm = float(np.linalg.norm(perp))
    return perp / norm if norm > _EPS else None


def _local_window_kabsch(
    ref_ca: NDArray[np.float64],
    cur_ca: NDArray[np.float64],
    chain_ids: NDArray[np.uint32],
    center_idx: int,
) -> NDArray[np.float64]:
    """Compute local same-chain Kabsch rotation over [i-2..i+2] when >= 3 non-collinear CAs exist."""
    n = len(cur_ca)
    cid = chain_ids[center_idx]
    win = [
        j
        for j in range(max(0, center_idx - 2), min(n, center_idx + 3))
        if chain_ids[j] == cid
        and np.isfinite(cur_ca[j]).all()
        and np.isfinite(ref_ca[j]).all()
    ]
    if len(win) < 3:
        return np.eye(3, dtype=np.float64)

    p_c = ref_ca[win] - ref_ca[win].mean(axis=0)
    q_c = cur_ca[win] - cur_ca[win].mean(axis=0)
    sp = np.linalg.svd(p_c, compute_uv=False)
    sq = np.linalg.svd(q_c, compute_uv=False)
    if (
        sp[0] <= _EPS
        or sp[1] <= _COLLINEAR_THRESHOLD * sp[0]
        or sq[0] <= _EPS
        or sq[1] <= _COLLINEAR_THRESHOLD * sq[0]
    ):
        return np.eye(3, dtype=np.float64)

    h_mat = q_c.T @ p_c
    u_mat, _, vt_mat = np.linalg.svd(h_mat)
    d_sign = 1.0 if np.linalg.det(u_mat @ vt_mat) >= 0.0 else -1.0
    return u_mat @ np.diag([1.0, 1.0, d_sign]) @ vt_mat


def _local_ca_frames(
    ca_coords: NDArray[np.float32],
    chain_ids: NDArray[np.uint32],
    *,
    reference_frames: NDArray[np.float32] | None = None,
    reference_ca: NDArray[np.float32] | None = None,
) -> NDArray[np.float32]:
    """Compute a right-handed (3, 3) orthonormal local CA frame for every residue.

    Uses ``(CA[i-1], CA[i], CA[i+1])`` on the same chain (or forward/backward
    triplets at chain termini), falling back to identity on chains of length < 3.
    When ``reference_frames`` is supplied and the triplet is near-collinear,
    transports the previous normal smoothly to prevent 180-degree sign flips.
    """
    n = len(ca_coords)
    frames = np.broadcast_to(np.eye(3, dtype=np.float32), (n, 3, 3)).copy()
    if n < 3:
        return frames

    ca = ca_coords.astype(np.float64, copy=False)
    ref_ca_f64 = reference_ca.astype(np.float64, copy=False) if reference_ca is not None else None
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

        cross_3 = np.cross(u_fwd, u_bwd)
        n3 = float(np.linalg.norm(cross_3))
        if n3 <= _COLLINEAR_THRESHOLD and reference_frames is not None:
            r_win = (
                _local_window_kabsch(ref_ca_f64, ca, chain_ids, i)
                if ref_ca_f64 is not None
                else np.eye(3, dtype=np.float64)
            )
            e3_t = r_win @ reference_frames[i, :, 2].astype(np.float64)
            e3_proj = e3_t - float(np.dot(e3_t, e1)) * e1
            n_proj = float(np.linalg.norm(e3_proj))
            if n_proj <= _EPS:
                e2_t = r_win @ reference_frames[i, :, 1].astype(np.float64)
                e3_proj = e2_t - float(np.dot(e2_t, e1)) * e1
                n_proj = float(np.linalg.norm(e3_proj))
            if n_proj <= _EPS:
                e3_pt_fb = _orthogonal_fallback(e1)
                if e3_pt_fb is None:
                    continue
                e3_pt = e3_pt_fb
            else:
                e3_pt = e3_proj / n_proj
            if n3 <= _EPS:
                e3 = e3_pt
            else:
                e3_raw = cross_3 / n3
                if float(np.dot(e3_raw, e3_pt)) < 0.0:
                    e3_raw = -e3_raw
                w = n3 / _COLLINEAR_THRESHOLD
                e3_blend = w * e3_raw + (1.0 - w) * e3_pt
                nb_e3 = float(np.linalg.norm(e3_blend))
                e3 = e3_blend / nb_e3 if nb_e3 > _EPS else e3_pt
        else:
            if n3 <= _EPS:
                e3_fb = _orthogonal_fallback(e1)
                if e3_fb is None:
                    continue
                e3 = e3_fb
            else:
                e3 = cross_3 / n3
        e2 = np.cross(e3, e1)
        n2 = float(np.linalg.norm(e2))
        if n2 > _EPS:
            e2 = e2 / n2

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

    prev_ca = prev_system.heavy_coordinates[:, _CA_SLOT]
    curr_ca = curr_system.heavy_coordinates[:, _CA_SLOT]
    r_prev = _local_ca_frames(prev_ca, prev_system.chain_ids)
    r_curr = _local_ca_frames(
        curr_ca,
        curr_system.chain_ids,
        reference_frames=r_prev,
        reference_ca=prev_ca,
    )

    # Q[i] = R_curr[i] @ R_prev[i].T transforms a vector from frame t-1 into frame t
    q_rot = np.einsum("nij,nkj->nik", r_curr[indexes], r_prev[indexes])
    prev_rel = (
        prev_system.heavy_coordinates[indexes] - prev_system.heavy_coordinates[indexes, 1:2, :]
    )
    aligned = np.einsum("nkj,naj->nak", q_rot, prev_rel).astype(np.float32)
    aligned[:, _CA_SLOT, :] = 0.0
    return aligned


def _check_regular_file(path: Path, *, dir_msg: str, missing_msg: str) -> None:
    if path.exists() and path.is_dir():
        raise InputFileError(dir_msg)
    if not path.is_file():
        raise InputFileError(missing_msg)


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
    if not is_non_negative_int(start):
        raise ConfigurationError(f"start must be an integer >= 0, got {start!r}")
    if not is_positive_int(stride):
        raise ConfigurationError(f"stride must be an integer >= 1, got {stride!r}")
    if stop is not None and not is_non_negative_int(stop):
        raise ConfigurationError(f"stop must be an integer >= 0 or None, got {stop!r}")
    if not is_non_negative_number(chain_break_cutoff):
        raise ConfigurationError(f"chain_break_cutoff must be >= 0, got {chain_break_cutoff!r}")

    top_path = validate_input_path(topology_path)
    _check_regular_file(
        top_path,
        dir_msg=f"Input path is a directory: '{top_path}'",
        missing_msg=f"No such file or directory: '{top_path}'",
    )

    traj_path: Path | None = None
    if trajectory_path is not None:
        if str(trajectory_path).strip() == "":
            raise InputFileError("Trajectory path must be a non-empty file path.")
        traj_path = Path(trajectory_path)
        _check_regular_file(
            traj_path,
            dir_msg=f"Trajectory path is a directory: '{traj_path}'",
            missing_msg=f"Trajectory file not found: '{traj_path}'",
        )

    return _iter_trajectory_frames_gen(
        top_path,
        traj_path,
        start=int(start),
        stop=int(stop) if stop is not None else None,
        stride=int(stride),
        chain_break_cutoff=float(chain_break_cutoff),
        log=log,
    )


def _load_systems(
    path: Path,
    *,
    all_models: bool,
    chain_break_cutoff: float,
    log: logging.Logger,
    missing_msg: str,
) -> list[System]:
    try:
        return load_systems_from_path(
            path, logger=log, all_models=all_models, chain_break_cutoff=chain_break_cutoff
        )
    except InputFileError:
        raise
    except FileNotFoundError as exc:
        raise InputFileError(missing_msg) from exc


def _try_import(module_name: str) -> Any | None:
    try:
        return importlib.import_module(module_name)
    except ImportError:
        return None


def _iter_trajectory_frames_gen(
    top_path: Path,
    traj_path: Path | None,
    *,
    start: int,
    stop: int | None,
    stride: int,
    chain_break_cutoff: float,
    log: logging.Logger,
) -> Iterator[tuple[int, System]]:
    # Multi-MODEL PDB/mmCIF (either topology-only or trajectory_path itself) works with zero deps
    if traj_path is None or structure_format_from_path(traj_path) in ("pdb", "cif"):
        model_path = top_path if traj_path is None else traj_path
        missing_msg = (
            f"No such file or directory: '{model_path}'"
            if traj_path is None
            else f"Trajectory file not found: '{model_path}'"
        )
        frames = _load_systems(
            model_path,
            all_models=True,
            chain_break_cutoff=chain_break_cutoff,
            log=log,
            missing_msg=missing_msg,
        )
        sl = slice(start, stop, stride)
        for frame_idx, sys_frame in zip(range(len(frames))[sl], frames[sl], strict=True):
            if len(sys_frame) == 0:
                raise InputFileError(
                    f"Model {frame_idx + 1} in '{model_path}' contains no valid residues."
                )
            yield frame_idx, sys_frame
        return

    base_system = _load_systems(
        top_path,
        all_models=False,
        chain_break_cutoff=chain_break_cutoff,
        log=log,
        missing_msg=f"No such file or directory: '{top_path}'",
    )[0]
    if len(base_system) == 0:
        raise InputFileError(f"Topology file contains no valid residues: '{top_path}'")

    for mod_name, runner in (
        ("mdtraj", _iter_with_mdtraj),
        ("MDAnalysis", _iter_with_mdanalysis),
    ):
        mod = _try_import(mod_name)
        if mod is not None:
            yield from runner(
                mod,
                top_path,
                traj_path,
                base_system,
                start,
                stop,
                stride,
                chain_break_cutoff=chain_break_cutoff,
            )
            return

    raise ConfigurationError(
        f"Reading '{traj_path.suffix}' trajectories requires optional 'mdtraj' or 'MDAnalysis'. "
        "Install one (e.g. `pip install mdtraj` or `pip install MDAnalysis`) or convert to multi-MODEL PDB/mmCIF."
    )


def _atom_element_upper(atom: object) -> str:
    try:
        elem = getattr(atom, "element", None)
    except Exception:
        return ""
    if elem is None:
        return ""
    sym = getattr(elem, "symbol", None)
    return str(sym if sym is not None else elem).strip().upper()


def _safe_chain_id(res: object, atom: object, *, is_mda: bool) -> str:
    if is_mda:
        for obj, attr in ((atom, "chainID"), (res, "chainID"), (res, "segid")):
            try:
                val = getattr(obj, attr, None)
            except Exception:
                val = None
            if val is not None:
                return str(val).strip()
        return ""
    chain_obj = getattr(res, "chain", None)
    cid = getattr(chain_obj, "chain_id", None) if chain_obj is not None else None
    if cid is not None:
        return str(cid).strip()
    return str(getattr(res, "chain_id", "") or "").strip()


def _extract_resnum(res: object) -> int | None:
    for attr in ("resSeq", "resnum", "resid"):
        try:
            val = getattr(res, attr, None)
        except Exception:
            val = None
        if val is not None:
            return int(val)
    return None


def _match_trajectory_atoms(
    residues: object,
    base_system: System,
    *,
    is_mda: bool,
) -> tuple[list[int], list[tuple[int, int]]]:
    """Match protein CA indices and non-protein HETATM/ATOM indices to ``base_system``."""
    ca_indices: list[int] = []
    unmatched_by_key: dict[tuple[str, str, int, str], deque[int]] = {}
    n_base = len(base_system)
    p_idx = 0

    for res in residues:  # type: ignore[attr-defined]
        resname = str(getattr(res, "resname", getattr(res, "name", ""))).strip().upper()
        if resname in RESIDUE_TYPE_ENCODER:
            canon_resname: str | None = resname
        elif resname in ALTERNATIVE_RESIDUE_NAME:
            canon_resname = ALTERNATIVE_RESIDUE_NAME[resname]
        else:
            canon_resname = None

        atoms_list = list(res.atoms)
        ca_atom_idx: int | None = None
        ca_atom_obj: object | None = None
        first_atom_obj: object | None = atoms_list[0] if atoms_list else None
        for atom in atoms_list:
            if str(getattr(atom, "name", "")).strip() == "CA" and _atom_element_upper(atom) != "CA":
                ca_atom_idx = int(atom.index)
                ca_atom_obj = atom
                break

        matched = False
        if p_idx < n_base and canon_resname is not None and ca_atom_idx is not None:
            base_resname = RESIDUE_TYPE_DECODER[int(base_system.residue_types[p_idx])]
            if canon_resname == base_resname:
                traj_resnum = _extract_resnum(res)
                resnum_ok = (
                    base_system.residue_numbers is None
                    or traj_resnum is None
                    or traj_resnum == int(base_system.residue_numbers[p_idx])
                )
                base_chain = (
                    str(base_system.chain_names[p_idx]).strip()
                    if base_system.chain_names is not None
                    else ""
                )
                ref_atom = ca_atom_obj if ca_atom_obj is not None else first_atom_obj
                traj_chain = (
                    _safe_chain_id(res, ref_atom, is_mda=is_mda) if ref_atom is not None else ""
                )
                chain_ok = (not base_chain) or (not traj_chain) or (traj_chain == base_chain)
                if resnum_ok and chain_ok:
                    ca_indices.append(ca_atom_idx)
                    p_idx += 1
                    matched = True

        if not matched:
            rn = _extract_resnum(res)
            resnum = rn if rn is not None else 0
            for atom in atoms_list:
                atom_name = str(getattr(atom, "name", "")).strip().upper()
                chain_id = _safe_chain_id(res, atom, is_mda=is_mda)
                key = (resname, chain_id, resnum, atom_name)
                unmatched_by_key.setdefault(key, deque()).append(int(atom.index))

    if len(ca_indices) != n_base:
        raise InputFileError(
            f"Trajectory CA atom count ({len(ca_indices)}) does not match topology residue count ({n_base})."
        )

    hetatm_map: list[tuple[int, int]] = []
    if base_system.hetatm_records:
        for k, rec in enumerate(base_system.hetatm_records):
            key = (
                rec.res_name.strip().upper(),
                rec.chain_name.strip(),
                int(rec.res_num),
                rec.atom_name.strip().upper(),
            )
            q = unmatched_by_key.get(key)
            if q:
                hetatm_map.append((k, q.popleft()))

    return ca_indices, hetatm_map


def _recompute_frame_chain_breaks(
    frame_sys: System,
    base_system: System,
    chain_break_cutoff: float,
) -> None:
    n = len(frame_sys)
    if n == 0:
        return
    chain_ids = np.empty(n, dtype=np.uint32)
    ter_after = np.zeros(n, dtype=bool)
    is_break_after = np.zeros(n, dtype=bool)
    chain_ids[0] = base_system.chain_ids[0]

    if n > 1:
        if base_system.is_chain_break_after is not None:
            topo_breaks = (base_system.chain_ids[1:] != base_system.chain_ids[:-1]) & (
                ~base_system.is_chain_break_after[:-1]
            )
        else:
            topo_breaks = base_system.chain_ids[1:] != base_system.chain_ids[:-1]

        check_breaks = chain_break_cutoff > 0.0
        ca_all = frame_sys.heavy_coordinates[:, _CA_SLOT, :]
        dists = np.linalg.norm(ca_all[1:] - ca_all[:-1], axis=-1)
        finite_pair: NDArray[np.bool_] = np.asarray(
            np.isfinite(ca_all[1:]).all(axis=-1) & np.isfinite(ca_all[:-1]).all(axis=-1),
            dtype=bool,
        )

        cur_cid = int(chain_ids[0])
        for i in range(n - 1):
            if bool(topo_breaks[i]):
                cur_cid += 1
                ter_after[i] = True
            elif check_breaks and bool(finite_pair[i]) and float(dists[i]) > chain_break_cutoff:
                cur_cid += 1
                ter_after[i] = True
                is_break_after[i] = True
            chain_ids[i + 1] = cur_cid

    ter_after[-1] = True
    frame_sys.chain_ids = chain_ids
    frame_sys.ter_after_residue = ter_after
    frame_sys.is_chain_break_after = is_break_after
    frame_sys.loc_types = determine_loc_types(chain_ids)


def _update_frame_hetatms(
    frame_sys: System,
    hetatm_map: list[tuple[int, int]],
    coords_ang: NDArray[np.floating],
) -> None:
    if not hetatm_map or frame_sys.hetatm_records is None:
        return
    for rec_idx, atom_idx in hetatm_map:
        rec = frame_sys.hetatm_records[rec_idx]
        xyz = coords_ang[atom_idx]
        rec.x = float(xyz[0])
        rec.y = float(xyz[1])
        rec.z = float(xyz[2])
    het_coords = [
        [rec.x, rec.y, rec.z]
        for rec in frame_sys.hetatm_records
        if not _is_hydrogen_hetatm(rec.atom_name, rec.element)
        and np.isfinite(rec.x)
        and np.isfinite(rec.y)
        and np.isfinite(rec.z)
    ]
    frame_sys.hetatm_coordinates = (
        np.asarray(het_coords, dtype=np.float32) if het_coords else None
    )


@contextlib.contextmanager
def _traj_read_context(traj_path: Path) -> Iterator[None]:
    try:
        yield
    except InputFileError:
        raise
    except (OSError, RuntimeError, ValueError) as exc:
        raise InputFileError(f"Failed to read trajectory '{traj_path}': {exc}") from exc


def _build_trajectory_frame(
    base_system: System,
    ca_coords_ang: NDArray[np.floating],
    chain_break_cutoff: float,
    hetatm_map: list[tuple[int, int]] | None = None,
    het_coords_ang: NDArray[np.floating] | None = None,
    box_vectors_ang: NDArray[np.floating] | None = None,
) -> System:
    frame_sys = base_system.clone()
    frame_sys.heavy_coordinates.fill(np.nan)
    frame_sys.hydrogen_coordinates.fill(np.nan)
    frame_sys.heavy_coordinates[:, _CA_SLOT, :] = np.asarray(ca_coords_ang, dtype=np.float32)
    frame_sys.heavy_mask.fill(True)
    frame_sys.hydrogen_mask.fill(True)
    _recompute_frame_chain_breaks(frame_sys, base_system, chain_break_cutoff)
    if hetatm_map and het_coords_ang is not None:
        _update_frame_hetatms(frame_sys, hetatm_map, het_coords_ang)
    if box_vectors_ang is not None:
        box_ang = np.asarray(box_vectors_ang, dtype=np.float64)
        params = box_vectors_to_cell_params(box_ang)
        if params is not None:
            frame_sys.box_vectors = box_ang
            frame_sys.cryst1 = format_cryst1_from_cell(*params)
    return frame_sys


def _iter_with_mdtraj(
    mdtraj: Any,
    top_path: Path,
    traj_path: Path,
    base_system: System,
    start: int,
    stop: int | None,
    stride: int,
    *,
    chain_break_cutoff: float = 4.5,
) -> Iterator[tuple[int, System]]:
    if stop is not None and stop <= start:
        return

    with _traj_read_context(traj_path):
        if hasattr(mdtraj, "iterload"):
            chunk_iter = iter(mdtraj.iterload(str(traj_path), top=str(top_path), chunk=100))
        else:
            chunk_iter = iter((mdtraj.load(str(traj_path), top=str(top_path)),))

    global_idx = 0
    ca_atom_indices: list[int] | None = None
    hetatm_map: list[tuple[int, int]] = []

    while True:
        with _traj_read_context(traj_path):
            chunk: Any = next(chunk_iter, _SENTINEL)
        if chunk is _SENTINEL:
            break

        if ca_atom_indices is None:
            ca_atom_indices, hetatm_map = _match_trajectory_atoms(
                chunk.topology.residues, base_system, is_mda=False
            )

        uc_vecs = getattr(chunk, "unitcell_vectors", None)
        for local_idx in range(int(chunk.n_frames)):
            if stop is not None and global_idx >= stop:
                return
            if global_idx >= start and (global_idx - start) % stride == 0:
                frame_xyz_ang = chunk.xyz[local_idx] * 10.0  # nm -> Angstroms
                box_ang = uc_vecs[local_idx] * 10.0 if uc_vecs is not None else None
                yield global_idx, _build_trajectory_frame(
                    base_system,
                    frame_xyz_ang[ca_atom_indices],
                    chain_break_cutoff,
                    hetatm_map,
                    frame_xyz_ang,
                    box_ang,
                )
            global_idx += 1
        if stop is not None and global_idx >= stop:
            return


def _iter_with_mdanalysis(
    mda: Any,
    top_path: Path,
    traj_path: Path,
    base_system: System,
    start: int,
    stop: int | None,
    stride: int,
    *,
    chain_break_cutoff: float = 4.5,
) -> Iterator[tuple[int, System]]:
    with _traj_read_context(traj_path):
        u = mda.Universe(str(top_path), str(traj_path))
        ca_indices, hetatm_map = _match_trajectory_atoms(u.residues, base_system, is_mda=True)
        ca_atoms = u.atoms[ca_indices]
        het_local_map = [(rec_idx, pos) for pos, (rec_idx, _) in enumerate(hetatm_map)]
        het_atoms = u.atoms[[atom_idx for _, atom_idx in hetatm_map]] if hetatm_map else None
        traj_iter = iter(u.trajectory[start:stop:stride])

    while True:
        with _traj_read_context(traj_path):
            ts: Any = next(traj_iter, _SENTINEL)
        if ts is _SENTINEL:
            break

        het_pos = (
            np.asarray(het_atoms.positions, dtype=np.float64) if het_atoms is not None else None
        )
        yield int(ts.frame), _build_trajectory_frame(
            base_system,
            ca_atoms.positions,
            chain_break_cutoff,
            het_local_map,
            het_pos,
            getattr(ts, "triclinic_dimensions", None),
        )


__all__ = [
    "align_previous_frame_to_ca",
    "iter_trajectory_frames",
]
