"""In-process ring penetration detection with 15 Å cutoff, signed winding, bounding-sphere culling, and reverse indexing."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Mapping, Sequence

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import cKDTree

from cgback.system import System
from cgback.topology import (
    BACKBONE_ATOM_TYPE_ENCODER,
    HEAVY_ATOM_TYPE_ENCODER,
    HYDROGEN_ATOM_TYPE_ENCODER,
    LOC_TYPE_ENCODER,
    RESIDUE_HEAVY_HEAVY_BOND_ATOM_INDEXES,
    RESIDUE_HEAVY_HEAVY_BOND_ATOM_NAMES,
    RESIDUE_HEAVY_HYDROGEN_BOND_ATOM_INDEXES,
    RESIDUE_HEAVY_HYDROGEN_BOND_ATOM_NAMES,
    RESIDUE_RING_GROUP,
    RESIDUE_TYPE_DECODER,
    RING_RESIDUE_NAMES,
    detect_disulfide_bonds,
    peptide_linked_mask,
)

__all__ = [
    "BACKBONE_ATOM_TYPE_ENCODER",
    "HEAVY_ATOM_TYPE_ENCODER",
    "HYDROGEN_ATOM_TYPE_ENCODER",
    "LOC_TYPE_ENCODER",
    "RESIDUE_HEAVY_HEAVY_BOND_ATOM_INDEXES",
    "RESIDUE_HEAVY_HEAVY_BOND_ATOM_NAMES",
    "RESIDUE_HEAVY_HYDROGEN_BOND_ATOM_INDEXES",
    "RESIDUE_HEAVY_HYDROGEN_BOND_ATOM_NAMES",
    "RESIDUE_RING_GROUP",
    "RESIDUE_TYPE_DECODER",
    "RING_RESIDUE_NAMES",
    "RingDescriptor",
    "bond_inside_ring",
    "bond_on_same_side",
    "build_ring_descs_by_res",
    "build_ring_neighbor_list",
    "build_ring_reverse_index",
    "calculate_centroid",
    "calculate_intersection",
    "calculate_normal_vector",
    "calculate_projections",
    "calculate_ring_descriptor",
    "compute_residue_aabbs",
    "find_dirty_penetrations",
    "find_penetration",
    "find_penetrations",
    "find_residues_with_rings",
    "initialize_ring_descriptors",
    "penetration_detected",
    "update_penetrations",
    "update_residue_aabbs",
    "update_ring_descriptors",
]

_CA_SLOT = BACKBONE_ATOM_TYPE_ENCODER["CA"]
_N_SLOT = BACKBONE_ATOM_TYPE_ENCODER["N"]
_C_SLOT = BACKBONE_ATOM_TYPE_ENCODER["C"]
_SG_SLOT = HEAVY_ATOM_TYPE_ENCODER["CYS"]["SG"]
_DENOM_EPS = 1e-12
_DEFAULT_RING_CUTOFF = 15.0
_PEPTIDE_BOND_MAX_LENGTH = 1.55

def _bond_pairs_by_type(
    table: Mapping[str, Sequence[Sequence[int]]],
) -> tuple[tuple[NDArray[np.intp], NDArray[np.intp]], ...]:
    return tuple(
        (
            np.asarray([pair[0] for pair in table[r]], dtype=np.intp),
            np.asarray([pair[1] for pair in table[r]], dtype=np.intp),
        )
        for r in RESIDUE_TYPE_DECODER
    )


_HH_BONDS_BY_TYPE = _bond_pairs_by_type(RESIDUE_HEAVY_HEAVY_BOND_ATOM_INDEXES)
_HY_BONDS_BY_TYPE = _bond_pairs_by_type(RESIDUE_HEAVY_HYDROGEN_BOND_ATOM_INDEXES)


@dataclasses.dataclass
class RingDescriptor:
    ring_index: int
    group_index: int
    residue_index: int
    descriptor_index: int
    centroid: NDArray[np.float32]
    normal_vector: NDArray[np.float32]
    projections: NDArray[np.float32]
    radius: float = 0.0
    h_ring: float = 0.0


def calculate_centroid(ring_coordinates: NDArray) -> NDArray:
    return np.mean(ring_coordinates, axis=0)


def calculate_normal_vector(ring_coordinates: NDArray, centroid: NDArray) -> NDArray:
    if not (np.isfinite(ring_coordinates).all() and np.isfinite(centroid).all()):
        return np.full(3, np.nan, dtype=ring_coordinates.dtype)
    centered = ring_coordinates - centroid
    try:
        eigenvalues, eigenvectors = np.linalg.eigh(centered.T @ centered)
    except np.linalg.LinAlgError:
        return np.full(3, np.nan, dtype=ring_coordinates.dtype)
    return eigenvectors[:, np.argmin(eigenvalues)]


def bond_on_same_side(normal_vector: NDArray, centroid: NDArray, bond: NDArray) -> bool:
    return bool(np.prod(np.dot(bond - centroid, normal_vector)) >= 0)


def calculate_intersection(normal_vector: NDArray, centroid: NDArray, bond: NDArray) -> NDArray:
    p0, p1 = bond[0], bond[1]
    d = p1 - p0
    denom = float(np.dot(normal_vector, d))
    if not np.isfinite(denom) or abs(denom) <= _DENOM_EPS:
        return np.full(3, np.nan, dtype=d.dtype)
    return p0 + (-float(np.dot(normal_vector, p0 - centroid)) / denom) * d


def calculate_projections(
    ring_coordinates: NDArray, normal_vector: NDArray, centroid: NDArray
) -> NDArray:
    if not (
        np.isfinite(ring_coordinates).all()
        and np.isfinite(normal_vector).all()
        and np.isfinite(centroid).all()
    ):
        return np.full_like(ring_coordinates, np.nan)
    ring_dists = np.dot(ring_coordinates - centroid, normal_vector)
    return ring_coordinates - np.outer(ring_dists, normal_vector)


def bond_inside_ring(
    intersection: NDArray,
    projections: NDArray,
    normal_vector: NDArray | None = None,
) -> bool:
    """Test if ``intersection`` lies strictly inside the planar polygon ``projections``.

    Uses signed winding angles around ``normal_vector`` so even non-convex / distorted
    rings never produce false positives on exterior bay points.
    """
    if not (np.isfinite(intersection).all() and np.isfinite(projections).all()):
        return False
    if normal_vector is None:
        if len(projections) < 3:
            return False
        n_vec = np.cross(projections[1] - projections[0], projections[2] - projections[0])
        n_norm = float(np.linalg.norm(n_vec))
        if n_norm <= _DENOM_EPS:
            return False
        normal = n_vec / n_norm
    else:
        normal = normal_vector

    v1 = np.roll(projections, 1, axis=0) - intersection
    v2 = projections - intersection
    total_signed_angle = float(np.sum(np.arctan2(np.cross(v1, v2) @ normal, np.sum(v1 * v2, axis=1))))
    return bool(np.isclose(abs(total_signed_angle), 2.0 * np.pi, rtol=0.01))


def penetration_detected(ring_descriptor: RingDescriptor, bond: NDArray) -> bool:
    n_vec, centroid, projections = (
        ring_descriptor.normal_vector,
        ring_descriptor.centroid,
        ring_descriptor.projections,
    )
    if not (
        np.isfinite(n_vec).all()
        and np.isfinite(centroid).all()
        and np.isfinite(projections).all()
        and np.isfinite(bond).all()
    ):
        return False
    if bond_on_same_side(n_vec, centroid, bond):
        return False
    intersection = calculate_intersection(n_vec, centroid, bond)
    return bool(np.isfinite(intersection).all() and bond_inside_ring(intersection, projections, n_vec))


def find_residues_with_rings(system: System) -> list[int]:
    return [
        idx
        for idx, residue_type in enumerate(system.residue_types)
        if RESIDUE_TYPE_DECODER[int(residue_type)] in RING_RESIDUE_NAMES
    ]


def build_ring_neighbor_list(
    system: System,
    indexes: list[int],
    cutoff: float = _DEFAULT_RING_CUTOFF,
    *,
    ca_tree: cKDTree | None = None,
) -> NDArray[np.int32]:
    if len(indexes) == 0:
        return np.empty((0, 0), dtype=np.int32)

    ca_all = system.heavy_coordinates[:, _CA_SLOT]
    valid_mask: NDArray[np.bool_] = np.asarray(np.isfinite(ca_all).all(axis=1), dtype=bool)
    valid_indices = np.flatnonzero(valid_mask)
    if len(valid_indices) == 0:
        return np.empty((len(indexes), 0), dtype=np.int32)

    all_valid = bool(valid_mask.all())
    tree = ca_tree if (ca_tree is not None and all_valid) else cKDTree(ca_all[valid_mask])
    valid_ring_positions = [pos for pos, idx in enumerate(indexes) if valid_mask[idx]]
    all_neighbors: list[list[int]] = [[] for _ in indexes]
    if valid_ring_positions:
        queried = tree.query_ball_point(ca_all[[indexes[pos] for pos in valid_ring_positions]], r=cutoff)
        for pos, raw_nbrs in zip(valid_ring_positions, queried, strict=True):
            ring_res = indexes[pos]
            mapped = raw_nbrs if all_valid else (int(valid_indices[j]) for j in raw_nbrs)
            all_neighbors[pos] = sorted(int(j) for j in mapped if int(j) != ring_res)

    max_neighbors = max((len(nbrs) for nbrs in all_neighbors), default=0)
    neighbor_list = np.full((len(indexes), max_neighbors), -1, dtype=np.int32)
    for pos, nbrs in enumerate(all_neighbors):
        if nbrs:
            neighbor_list[pos, : len(nbrs)] = nbrs
    return neighbor_list


def build_ring_reverse_index(
    num_residues: int,
    ring_descriptors: list[RingDescriptor],
    neighbor_list: NDArray[np.int32],
) -> dict[int, list[int]]:
    """Precompute residue_index -> sorted descriptor indices affected if that residue moves."""
    rev: dict[int, set[int]] = {}
    for rd in ring_descriptors:
        d_idx = rd.descriptor_index
        rev.setdefault(rd.residue_index, set()).add(d_idx)
        if rd.ring_index < len(neighbor_list):
            for raw_idx in neighbor_list[rd.ring_index]:
                if raw_idx == -1:
                    break
                nbr = int(raw_idx)
                rev.setdefault(nbr, set()).add(d_idx)
                if nbr > 0:
                    rev.setdefault(nbr - 1, set()).add(d_idx)
                if nbr + 1 < num_residues:
                    rev.setdefault(nbr + 1, set()).add(d_idx)
    return {res: sorted(descs) for res, descs in rev.items()}


def calculate_ring_descriptor(ring_coordinates: NDArray) -> tuple[NDArray, NDArray, NDArray]:
    centroid = calculate_centroid(ring_coordinates)
    normal_vector = calculate_normal_vector(ring_coordinates, centroid)
    return centroid, normal_vector, calculate_projections(ring_coordinates, normal_vector, centroid)


def _ring_radius(projections: NDArray, centroid: NDArray) -> float:
    if not (np.isfinite(projections).all() and np.isfinite(centroid).all()):
        return 0.0
    return float(np.max(np.linalg.norm(projections - centroid, axis=-1)))


def _ring_h(ring_coordinates: NDArray, centroid: NDArray, normal_vector: NDArray) -> float:
    if not (np.isfinite(ring_coordinates).all() and np.isfinite(centroid).all() and np.isfinite(normal_vector).all()):
        return 0.0
    val = float(np.max(np.abs((ring_coordinates - centroid) @ normal_vector)))
    return val if np.isfinite(val) else 0.0


def _refresh_ring_descriptor(system: System, rd: RingDescriptor) -> None:
    residue_name = RESIDUE_TYPE_DECODER[int(system.residue_types[rd.residue_index])]
    ring_coords = system.heavy_coordinates[rd.residue_index, RESIDUE_RING_GROUP[residue_name][rd.group_index]]
    centroid, normal_vector, projections = calculate_ring_descriptor(ring_coords)
    rd.centroid, rd.normal_vector, rd.projections = centroid, normal_vector, projections
    rd.radius = _ring_radius(projections, centroid)
    rd.h_ring = _ring_h(ring_coords, centroid, normal_vector)


def initialize_ring_descriptors(
    system: System, ring_residue_indexes: list[int]
) -> list[RingDescriptor]:
    ring_descriptors: list[RingDescriptor] = []
    empty3, empty_proj = np.empty(3, dtype=np.float32), np.empty((0, 3), dtype=np.float32)
    for ring_index, residue_index in enumerate(ring_residue_indexes):
        residue_name = RESIDUE_TYPE_DECODER[int(system.residue_types[residue_index])]
        for group_index in range(len(RESIDUE_RING_GROUP[residue_name])):
            rd = RingDescriptor(ring_index, group_index, residue_index, len(ring_descriptors), empty3, empty3, empty_proj)
            _refresh_ring_descriptor(system, rd)
            ring_descriptors.append(rd)
    return ring_descriptors


def build_ring_descs_by_res(
    ring_descriptors: Sequence[RingDescriptor],
) -> dict[int, list[RingDescriptor]]:
    """Group ring descriptors by residue index for O(|dirty|) updates."""
    by_res: dict[int, list[RingDescriptor]] = {}
    for rd in ring_descriptors:
        by_res.setdefault(rd.residue_index, []).append(rd)
    return by_res


def update_ring_descriptors(
    system: System,
    ring_descriptors: list[RingDescriptor],
    fix_mask: NDArray | None = None,
    residue_indexes: Sequence[int] | NDArray | None = None,
    *,
    ring_descs_by_res: dict[int, list[RingDescriptor]] | None = None,
) -> None:
    dirty_set = {int(i) for i in residue_indexes} if residue_indexes is not None else None
    if dirty_set is not None and ring_descs_by_res is not None:
        for residue_index in sorted(dirty_set):
            for rd in ring_descs_by_res.get(residue_index, ()):
                _refresh_ring_descriptor(system, rd)
        return
    for rd in ring_descriptors:
        if (rd.residue_index in dirty_set) if dirty_set is not None else (fix_mask is None or bool(fix_mask[rd.residue_index])):
            _refresh_ring_descriptor(system, rd)


def _aabb_minmax(
    heavy: NDArray[np.float32],
    hydro: NDArray[np.float32],
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    h_fin = np.asarray(np.isfinite(heavy).all(axis=-1), dtype=bool)[:, :, None]
    y_fin = np.asarray(np.isfinite(hydro).all(axis=-1), dtype=bool)[:, :, None]
    lo = np.minimum(np.where(h_fin, heavy, np.inf).min(axis=1), np.where(y_fin, hydro, np.inf).min(axis=1))
    hi = np.maximum(np.where(h_fin, heavy, -np.inf).max(axis=1), np.where(y_fin, hydro, -np.inf).max(axis=1))
    return lo.astype(np.float32, copy=False), hi.astype(np.float32, copy=False)


def compute_residue_aabbs(
    system: System,
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Compute per-residue [min, max] AABBs across all finite heavy and hydrogen atoms."""
    if len(system) == 0:
        empty = np.empty((0, 3), dtype=np.float32)
        return empty, empty.copy()
    return _aabb_minmax(system.heavy_coordinates, system.hydrogen_coordinates)


def update_residue_aabbs(
    system: System,
    res_min: NDArray[np.float32],
    res_max: NDArray[np.float32],
    residue_indexes: Sequence[int] | NDArray,
) -> None:
    """Incrementally refresh per-residue AABBs for ``residue_indexes`` in place."""
    n = len(system)
    idxs = np.asarray([int(i) for i in residue_indexes if 0 <= int(i) < n], dtype=np.intp)
    if n > 0 and len(idxs) > 0:
        res_min[idxs], res_max[idxs] = _aabb_minmax(system.heavy_coordinates[idxs], system.hydrogen_coordinates[idxs])


_compute_peptide_linked_mask = peptide_linked_mask


def _bond_penetrates_plane(
    normal_vector: NDArray,
    centroid: NDArray,
    projections: NDArray,
    radius: float,
    p0: NDArray,
    p1: NDArray,
    d0: float,
    d1: float,
) -> bool:
    if not (np.isfinite(d0) and np.isfinite(d1) and d0 * d1 < 0.0 and np.isfinite(p0).all() and np.isfinite(p1).all()):
        return False
    d = p1 - p0
    denom = float(np.dot(normal_vector, d))
    if not np.isfinite(denom) or abs(denom) <= _DENOM_EPS:
        return False
    intersection = p0 + (-float(np.dot(normal_vector, p0 - centroid)) / denom) * d
    if not np.isfinite(intersection).all():
        return False
    # Fast bounding-sphere cull on intersection point before polygon winding test
    if radius > 0.0 and float(np.sum((intersection - centroid) ** 2)) > (radius + 0.15) ** 2:
        return False
    return bond_inside_ring(intersection, projections, normal_vector)


def _slice_valid_neighbors(raw_neighbors: NDArray[np.int32]) -> NDArray[np.int32]:
    if len(raw_neighbors) > 0 and raw_neighbors[-1] == -1:
        pad_pos = int(np.searchsorted(raw_neighbors == -1, True))
        if pad_pos < len(raw_neighbors) and raw_neighbors[pad_pos] == -1:
            return raw_neighbors[:pad_pos]
        return raw_neighbors[raw_neighbors != -1]
    return raw_neighbors


def _aabb_box_overlap(
    lo_a: NDArray[np.floating],
    hi_a: NDArray[np.floating],
    lo_b: NDArray[np.floating],
    hi_b: NDArray[np.floating],
) -> NDArray[np.bool_] | np.bool_:
    return (
        (lo_a[..., 0] <= hi_b[..., 0]) & (hi_a[..., 0] >= lo_b[..., 0])
        & (lo_a[..., 1] <= hi_b[..., 1]) & (hi_a[..., 1] >= lo_b[..., 1])
        & (lo_a[..., 2] <= hi_b[..., 2]) & (hi_a[..., 2] >= lo_b[..., 2])
    )


def _check_intra_residue_bonds(
    r_type: int,
    heavy_coords: NDArray[np.float32],
    h_coords: NDArray[np.float32],
    rd: RingDescriptor,
    radius: float,
    cull_r2: float,
) -> tuple[bool, NDArray]:
    centroid, normal_vector, projections = rd.centroid, rd.normal_vector, rd.projections
    d_heavy = (heavy_coords - centroid) @ normal_vector
    h_pad = (rd.h_ring if np.isfinite(rd.h_ring) and rd.h_ring >= 0.0 else 0.0) + 1e-5

    for a1_arr, a2_arr, p1_coords, d1_arr in (
        (*_HH_BONDS_BY_TYPE[r_type], heavy_coords, d_heavy),
        (*_HY_BONDS_BY_TYPE[r_type], h_coords, (h_coords - centroid) @ normal_vector),
    ):
        s0, s1 = d_heavy[a1_arr], d1_arr[a2_arr]
        cand = ~(((s0 > h_pad) & (s1 > h_pad)) | ((s0 < -h_pad) & (s1 < -h_pad)))
        for b_i in np.flatnonzero(cand).tolist():
            d0, d1 = float(s0[b_i]), float(s1[b_i])
            if d0 * d1 < 0.0:
                p0, p1 = heavy_coords[int(a1_arr[b_i])], p1_coords[int(a2_arr[b_i])]
                if (
                    float(np.sum((p0 - centroid) ** 2)) <= cull_r2
                    or float(np.sum((p1 - centroid) ** 2)) <= cull_r2
                ) and _bond_penetrates_plane(normal_vector, centroid, projections, radius, p0, p1, d0, d1):
                    return True, d_heavy
    return False, d_heavy


def _check_peptide_bond_penetration(
    c_pt: NDArray[np.float32],
    n_pt: NDArray[np.float32],
    k: int,
    ring_is_pro: bool,
    rd: RingDescriptor,
    radius: float,
    *,
    d_c: float | None = None,
    d_n: float | None = None,
    ring_lo: NDArray | None = None,
    ring_hi: NDArray | None = None,
    primary_res: int,
    return_all: bool,
    add_hit: Callable[[int], None],
) -> int | None:
    if not (np.isfinite(c_pt).all() and np.isfinite(n_pt).all()):
        return None
    if ring_is_pro and (k + 1) == rd.residue_index and float(np.linalg.norm(c_pt - n_pt)) <= _PEPTIDE_BOND_MAX_LENGTH:
        return None
    centroid, normal_vector = rd.centroid, rd.normal_vector
    dc = float(np.dot(c_pt - centroid, normal_vector)) if d_c is None else d_c
    dn = float(np.dot(n_pt - centroid, normal_vector)) if d_n is None else d_n
    if not (dc * dn < 0.0):
        return None
    if (
        ring_lo is not None
        and ring_hi is not None
        and not _aabb_box_overlap(np.minimum(c_pt, n_pt), np.maximum(c_pt, n_pt), ring_lo, ring_hi)
    ):
        return None
    if _bond_penetrates_plane(normal_vector, centroid, rd.projections, radius, c_pt, n_pt, dc, dn):
        if return_all:
            add_hit(primary_res)
            add_hit((k + 1) if primary_res == k else k)
        else:
            return primary_res
    return None


def _check_disulfide_penetrations(
    heavy_all: NDArray[np.float32],
    ss_pairs: Sequence[tuple[int, int]],
    rd: RingDescriptor,
    radius: float,
    cull_r2: float,
    return_all: bool,
    add_hit: Callable[[int], None],
) -> int | None:
    ring_res, centroid, normal_vector, projections = rd.residue_index, rd.centroid, rd.normal_vector, rd.projections
    for res_a, res_b in ss_pairs:
        if res_a == ring_res or res_b == ring_res:
            continue
        sg_a, sg_b = heavy_all[res_a, _SG_SLOT], heavy_all[res_b, _SG_SLOT]
        if not (np.isfinite(sg_a).all() and np.isfinite(sg_b).all()):
            continue
        if float(np.sum((sg_a - centroid) ** 2)) > cull_r2 and float(np.sum((sg_b - centroid) ** 2)) > cull_r2:
            continue
        da, db = float(np.dot(sg_a - centroid, normal_vector)), float(np.dot(sg_b - centroid, normal_vector))
        if da * db < 0.0 and _bond_penetrates_plane(normal_vector, centroid, projections, radius, sg_a, sg_b, da, db):
            if return_all:
                add_hit(res_a)
                add_hit(res_b)
            else:
                return res_a
    return None


def _prepare_ring_check(
    system: System,
    rd: RingDescriptor,
    neighbor_list: NDArray[np.int32],
) -> tuple[
    float,
    bool,
    float,
    NDArray,
    NDArray,
    float,
    NDArray[np.bool_],
    NDArray[np.int32],
    list[int],
    Callable[[int], None],
] | None:
    normal_vector, centroid, projections = rd.normal_vector, rd.centroid, rd.projections
    if not (np.isfinite(normal_vector).all() and np.isfinite(centroid).all() and np.isfinite(projections).all()):
        return None
    radius = rd.radius if rd.radius > 0.0 else _ring_radius(projections, centroid)
    ring_res = rd.residue_index
    ring_is_pro = RESIDUE_TYPE_DECODER[int(system.residue_types[ring_res])] == "PRO"
    r_pad = radius + 0.16
    hits: list[int] = []
    hits_set: set[int] = set()

    def _add_hit(res_idx: int) -> None:
        if res_idx != ring_res and res_idx not in hits_set:
            hits_set.add(res_idx)
            hits.append(res_idx)

    return (
        radius,
        ring_is_pro,
        (radius + 3.0) ** 2,
        centroid - r_pad,
        centroid + r_pad,
        float(np.dot(centroid, normal_vector)),
        normal_vector >= 0.0,
        _slice_valid_neighbors(neighbor_list[rd.ring_index]),
        hits,
        _add_hit,
    )


def find_ring_penetrations(
    system: System,
    ring_descriptor: RingDescriptor,
    neighbor_list: NDArray[np.int32],
    *,
    disulfide_bonds: Sequence[tuple[int, int]] | None = None,
    return_all: bool = False,
    residue_aabbs: tuple[NDArray[np.float32], NDArray[np.float32]] | None = None,
    peptide_linked: NDArray[np.bool_] | None = None,
) -> list[tuple[int, int]]:
    """Detect all covalent bonds (intra, peptide, disulfide) piercing ``ring_descriptor``.

    For inter-residue peptide bonds ``C[k]-N[k+1]`` and disulfide ``SG[i]-SG[j]`` bonds,
    both participating residues are reported when ``return_all=True`` (so refinement marks
    both endpoints), while excluding ``PRO``'s normal shared-vertex ``C[r-1]-N[r]``
    peptide bond (length <= 1.55 Å).
    """
    prep = _prepare_ring_check(system, ring_descriptor, neighbor_list)
    if prep is None:
        return []
    radius, ring_is_pro, cull_r2, ring_lo, ring_hi, plane_offset, n_pos, valid_nbrs, hits, _add_hit = prep
    normal_vector, centroid = ring_descriptor.normal_vector, ring_descriptor.centroid
    checked_peptide_starts: set[int] = set()
    heavy_all = system.heavy_coordinates
    n_nbrs = len(valid_nbrs)
    if n_nbrs > 0:
        # Vectorized AABB + plane-straddle culling for intra-residue bonds
        if residue_aabbs is not None:
            res_min, res_max = residue_aabbs
            nb_min, nb_max = res_min[valid_nbrs], res_max[valid_nbrs]
            p_lo, p_hi = np.where(n_pos, nb_min, nb_max), np.where(n_pos, nb_max, nb_min)
            intra_cand = (
                _aabb_box_overlap(nb_min, nb_max, ring_lo, ring_hi)
                & ((p_lo @ normal_vector - plane_offset) < 1e-5)
                & ((p_hi @ normal_vector - plane_offset) > -1e-5)
            )
        else:
            intra_cand = np.ones(n_nbrs, dtype=bool)

        # Vectorized culling for backward (idx-1 -> idx) and forward (idx -> idx+1) peptide bonds
        linked = peptide_linked if peptide_linked is not None else peptide_linked_mask(system)
        n_sys = len(system)
        bwd_cand = np.zeros(n_nbrs, dtype=bool)
        fwd_cand = np.zeros(n_nbrs, dtype=bool)
        if n_sys >= 2:
            for valid_mask, start_offset, cand_out in (
                ((valid_nbrs > 0) & linked[np.maximum(valid_nbrs - 1, 0)], -1, bwd_cand),
                ((valid_nbrs + 1 < n_sys) & linked[np.minimum(valid_nbrs, n_sys - 2)], 0, fwd_cand),
            ):
                if np.any(valid_mask):
                    pos_arr = np.flatnonzero(valid_mask)
                    starts = valid_nbrs[pos_arr] + start_offset
                    c_pts, n_pts = heavy_all[starts, _C_SLOT], heavy_all[starts + 1, _N_SLOT]
                    straddle = (((c_pts - centroid) @ normal_vector) * ((n_pts - centroid) @ normal_vector)) < 0.0
                    if np.any(straddle):
                        cs, ns = c_pts[straddle], n_pts[straddle]
                        cand_out[pos_arr[straddle][_aabb_box_overlap(np.minimum(cs, ns), np.maximum(cs, ns), ring_lo, ring_hi)]] = True

        for pos in np.flatnonzero(intra_cand | bwd_cand | fwd_cand).tolist():
            idx = int(valid_nbrs[pos])
            heavy_coords = heavy_all[idx]
            d_heavy: NDArray | None = None

            if intra_cand[pos]:
                hit_res, d_heavy = _check_intra_residue_bonds(
                    int(system.residue_types[idx]), heavy_coords, system.hydrogen_coordinates[idx],
                    ring_descriptor, radius, cull_r2,
                )
                if hit_res:
                    _add_hit(idx)
                    if not return_all:
                        return [(ring_descriptor.descriptor_index, hits[0])]

            if bwd_cand[pos] and (idx - 1) not in checked_peptide_starts:
                checked_peptide_starts.add(idx - 1)
                early = _check_peptide_bond_penetration(
                    heavy_all[idx - 1, _C_SLOT], heavy_coords[_N_SLOT], idx - 1, ring_is_pro,
                    ring_descriptor, radius, d_n=float(d_heavy[_N_SLOT]) if d_heavy is not None else None,
                    primary_res=idx, return_all=return_all, add_hit=_add_hit,
                )
                if early is not None:
                    return [(ring_descriptor.descriptor_index, early)]

            if fwd_cand[pos] and idx not in checked_peptide_starts:
                checked_peptide_starts.add(idx)
                early = _check_peptide_bond_penetration(
                    heavy_coords[_C_SLOT], heavy_all[idx + 1, _N_SLOT], idx, ring_is_pro,
                    ring_descriptor, radius, d_c=float(d_heavy[_C_SLOT]) if d_heavy is not None else None,
                    primary_res=idx, return_all=return_all, add_hit=_add_hit,
                )
                if early is not None:
                    return [(ring_descriptor.descriptor_index, early)]

    if disulfide_bonds:
        early = _check_disulfide_penetrations(
            heavy_all, disulfide_bonds, ring_descriptor, radius, cull_r2, return_all, _add_hit
        )
        if early is not None:
            return [(ring_descriptor.descriptor_index, early)]

    return [(ring_descriptor.descriptor_index, h) for h in hits]


def find_penetration(
    system: System,
    ring_descriptor: RingDescriptor,
    neighbor_list: NDArray[np.int32],
    *,
    disulfide_bonds: Sequence[tuple[int, int]] | None = None,
) -> tuple[int, int]:
    """Scalar reference returning the first penetrating residue index (or -1 if none)."""
    hits = find_ring_penetrations(
        system, ring_descriptor, neighbor_list, disulfide_bonds=disulfide_bonds, return_all=False
    )
    return hits[0] if hits else (ring_descriptor.descriptor_index, -1)


def _affected_ring_descriptors(
    system: System,
    ring_descriptors: list[RingDescriptor],
    neighbor_list: NDArray[np.int32],
    dirty_indexes: Sequence[int] | NDArray,
    reverse_index: dict[int, list[int]] | None = None,
) -> list[RingDescriptor]:
    num_residues = len(system)
    dirty_set = {int(i) for i in dirty_indexes if 0 <= int(i) < num_residues}
    if not dirty_set:
        return []

    if reverse_index is not None:
        affected_ids: set[int] = set()
        for d in dirty_set:
            affected_ids.update(reverse_index.get(d, ()))
        return [ring_descriptors[i] for i in sorted(affected_ids)]

    effective_dirty = (
        dirty_set | {i - 1 for i in dirty_set if i > 0} | {i + 1 for i in dirty_set if i + 1 < num_residues}
    )
    affected: list[RingDescriptor] = []
    for rd in ring_descriptors:
        if rd.residue_index in dirty_set:
            affected.append(rd)
            continue
        for raw_idx in neighbor_list[rd.ring_index]:
            if raw_idx == -1:
                break
            if int(raw_idx) in effective_dirty:
                affected.append(rd)
                break
    return affected


def find_penetrations(
    system: System,
    ring_descriptors: list[RingDescriptor],
    neighbor_list: NDArray[np.int32],
    residue_indexes: Sequence[int] | NDArray | None = None,
    *,
    reverse_index: dict[int, list[int]] | None = None,
    disulfide_bonds: Sequence[tuple[int, int]] | None = None,
    return_all: bool = False,
    residue_aabbs: tuple[NDArray[np.float32], NDArray[np.float32]] | None = None,
    peptide_linked: NDArray[np.bool_] | None = None,
) -> list[tuple[int, int]]:
    ss_bonds = detect_disulfide_bonds(system) if disulfide_bonds is None else disulfide_bonds
    target_rds = (
        ring_descriptors
        if residue_indexes is None
        else _affected_ring_descriptors(system, ring_descriptors, neighbor_list, residue_indexes, reverse_index=reverse_index)
    )
    if not target_rds:
        return []
    aabbs = compute_residue_aabbs(system) if residue_aabbs is None else residue_aabbs
    linked = peptide_linked_mask(system) if peptide_linked is None else peptide_linked

    results: list[tuple[int, int]] = []
    for rd in target_rds:
        results.extend(find_ring_penetrations(
            system, rd, neighbor_list,
            disulfide_bonds=ss_bonds, return_all=return_all, residue_aabbs=aabbs, peptide_linked=linked,
        ))
    return results


def _dirty_cull_data(
    system: System,
    dirty_set: set[int],
    static_rings: list[RingDescriptor],
    aabbs: tuple[NDArray[np.float32], NDArray[np.float32]],
    linked: NDArray[np.bool_],
    ss_bonds: Sequence[tuple[int, int]],
) -> tuple[list[RingDescriptor], list[int], list[tuple[int, int]]]:
    """Return static rings whose padded AABB overlaps dirty residue/peptide/disulfide boxes."""
    num_residues = len(system)
    res_min, res_max = aabbs
    d_arr = np.asarray(sorted(dirty_set), dtype=np.intp)
    box_lo_parts: list[NDArray[np.float32]] = [res_min[d_arr]]
    box_hi_parts: list[NDArray[np.float32]] = [res_max[d_arr]]

    pep_starts: list[int] = []
    if num_residues >= 2:
        pep_starts = sorted(
            {i for i in dirty_set if i + 1 < num_residues and linked[i]}
            | {i - 1 for i in dirty_set if i > 0 and linked[i - 1]}
        )
        if pep_starts:
            ps = np.asarray(pep_starts, dtype=np.intp)
            c_pts, n_pts = system.heavy_coordinates[ps, _C_SLOT], system.heavy_coordinates[ps + 1, _N_SLOT]
            fin_p = np.isfinite(c_pts).all(axis=-1) & np.isfinite(n_pts).all(axis=-1)
            if np.any(fin_p):
                box_lo_parts.append(np.minimum(c_pts[fin_p], n_pts[fin_p]))
                box_hi_parts.append(np.maximum(c_pts[fin_p], n_pts[fin_p]))

    dirty_ss: list[tuple[int, int]] = []
    if ss_bonds:
        dirty_ss = [(a, b) for a, b in ss_bonds if a in dirty_set or b in dirty_set]
        if dirty_ss:
            ss_arr = np.asarray(dirty_ss, dtype=np.intp)
            sg_a, sg_b = system.heavy_coordinates[ss_arr[:, 0], _SG_SLOT], system.heavy_coordinates[ss_arr[:, 1], _SG_SLOT]
            fin_s = np.isfinite(sg_a).all(axis=-1) & np.isfinite(sg_b).all(axis=-1)
            if np.any(fin_s):
                box_lo_parts.append(np.minimum(sg_a[fin_s], sg_b[fin_s]))
                box_hi_parts.append(np.maximum(sg_a[fin_s], sg_b[fin_s]))

    if not static_rings:
        return [], pep_starts, dirty_ss

    box_lo, box_hi = np.concatenate(box_lo_parts, axis=0), np.concatenate(box_hi_parts, axis=0)
    r_centroids = np.asarray([rd.centroid for rd in static_rings], dtype=np.float32)
    r_pads = np.asarray(
        [(rd.radius if rd.radius > 0.0 else _ring_radius(rd.projections, rd.centroid)) + 0.16 for rd in static_rings],
        dtype=np.float32,
    )[:, None]
    ov = _aabb_box_overlap(
        (r_centroids - r_pads)[:, None, :], (r_centroids + r_pads)[:, None, :], box_lo[None, :, :], box_hi[None, :, :]
    )
    return [static_rings[r_pos] for r_pos in np.flatnonzero(np.any(ov, axis=1)).tolist()], pep_starts, dirty_ss


def _find_static_ring_dirty_penetrations(
    system: System,
    ring_descriptor: RingDescriptor,
    neighbor_list: NDArray[np.int32],
    dirty_sorted: list[int],
    pep_starts: list[int],
    dirty_ss: list[tuple[int, int]],
    *,
    return_all: bool,
    residue_aabbs: tuple[NDArray[np.float32], NDArray[np.float32]],
) -> list[tuple[int, int]]:
    """Check static ``ring_descriptor`` ONLY against intra, peptide, and disulfide bonds touching dirty residues."""
    prep = _prepare_ring_check(system, ring_descriptor, neighbor_list)
    if prep is None:
        return []
    radius, ring_is_pro, cull_r2, ring_lo, ring_hi, plane_offset, n_pos, valid_nbrs, hits, _add_hit = prep
    normal_vector = ring_descriptor.normal_vector
    valid_nbrs_set = set(valid_nbrs.tolist())
    heavy_all = system.heavy_coordinates
    res_min, res_max = residue_aabbs

    # 1. Intra-residue bonds of dirty neighbors
    if valid_nbrs_set:
        for idx in dirty_sorted:
            if idx not in valid_nbrs_set:
                continue
            nb_min, nb_max = res_min[idx], res_max[idx]
            if not _aabb_box_overlap(nb_min, nb_max, ring_lo, ring_hi):
                continue
            p_lo, p_hi = np.where(n_pos, nb_min, nb_max), np.where(n_pos, nb_max, nb_min)
            if (
                float(np.dot(p_lo, normal_vector)) - plane_offset >= 1e-5
                or float(np.dot(p_hi, normal_vector)) - plane_offset <= -1e-5
            ):
                continue
            hit_res, _ = _check_intra_residue_bonds(
                int(system.residue_types[idx]), heavy_all[idx], system.hydrogen_coordinates[idx],
                ring_descriptor, radius, cull_r2,
            )
            if hit_res:
                _add_hit(idx)
                if not return_all:
                    return [(ring_descriptor.descriptor_index, hits[0])]

    # 2. Peptide bonds touching dirty residues
    for k in pep_starts:
        if k not in valid_nbrs_set and (k + 1) not in valid_nbrs_set:
            continue
        early = _check_peptide_bond_penetration(
            heavy_all[k, _C_SLOT], heavy_all[k + 1, _N_SLOT], k, ring_is_pro, ring_descriptor, radius,
            ring_lo=ring_lo, ring_hi=ring_hi, primary_res=k if k in valid_nbrs_set else k + 1,
            return_all=return_all, add_hit=_add_hit,
        )
        if early is not None:
            return [(ring_descriptor.descriptor_index, early)]

    # 3. Disulfide SG-SG bonds touching dirty residues
    if dirty_ss:
        early = _check_disulfide_penetrations(
            heavy_all, dirty_ss, ring_descriptor, radius, cull_r2, return_all, _add_hit
        )
        if early is not None:
            return [(ring_descriptor.descriptor_index, early)]

    return [(ring_descriptor.descriptor_index, h) for h in hits]


def find_dirty_penetrations(
    system: System,
    ring_descriptors: list[RingDescriptor],
    neighbor_list: NDArray[np.int32],
    dirty_indexes: Sequence[int] | NDArray,
    *,
    reverse_index: dict[int, list[int]] | None = None,
    disulfide_bonds: Sequence[tuple[int, int]] | None = None,
    return_all: bool = True,
    residue_aabbs: tuple[NDArray[np.float32], NDArray[np.float32]] | None = None,
    peptide_linked: NDArray[np.bool_] | None = None,
) -> list[tuple[int, int]]:
    """Fast subset penetration check for ``dirty_indexes`` without scanning clean neighbors on static rings."""
    num_residues = len(system)
    dirty_set = {int(i) for i in dirty_indexes if 0 <= int(i) < num_residues}
    if not dirty_set or not ring_descriptors:
        return []

    dirty_sorted = sorted(dirty_set)
    ss_bonds = detect_disulfide_bonds(system) if disulfide_bonds is None else disulfide_bonds
    affected_rds = _affected_ring_descriptors(
        system, ring_descriptors, neighbor_list, dirty_sorted, reverse_index=reverse_index
    )
    if not affected_rds:
        return []

    aabbs = compute_residue_aabbs(system) if residue_aabbs is None else residue_aabbs
    linked = peptide_linked_mask(system) if peptide_linked is None else peptide_linked
    moving_rds = [rd for rd in affected_rds if rd.residue_index in dirty_set]
    static_rds = [rd for rd in affected_rds if rd.residue_index not in dirty_set]

    results: list[tuple[int, int]] = []
    for rd in moving_rds:
        results.extend(find_ring_penetrations(
            system, rd, neighbor_list,
            disulfide_bonds=ss_bonds, return_all=return_all, residue_aabbs=aabbs, peptide_linked=linked,
        ))

    if static_rds:
        hit_static, pep_starts, dirty_ss = _dirty_cull_data(system, dirty_set, static_rds, aabbs, linked, ss_bonds)
        for rd in hit_static:
            results.extend(_find_static_ring_dirty_penetrations(
                system, rd, neighbor_list, dirty_sorted, pep_starts, dirty_ss,
                return_all=return_all, residue_aabbs=aabbs,
            ))
    return results


def update_penetrations(
    system: System,
    ring_descriptors: list[RingDescriptor],
    neighbor_list: NDArray[np.int32],
    previous_penetrations: list[tuple[int, int]],
    dirty_indexes: Sequence[int] | NDArray,
    *,
    reverse_index: dict[int, list[int]] | None = None,
    disulfide_bonds: Sequence[tuple[int, int]] | None = None,
    return_all: bool = False,
    residue_aabbs: tuple[NDArray[np.float32], NDArray[np.float32]] | None = None,
    peptide_linked: NDArray[np.bool_] | None = None,
) -> list[tuple[int, int]]:
    num_residues = len(system)
    dirty_set = {int(i) for i in dirty_indexes if 0 <= int(i) < num_residues}
    if not dirty_set:
        return list(previous_penetrations)

    ss_bonds = detect_disulfide_bonds(system) if disulfide_bonds is None else disulfide_bonds
    affected_rds = _affected_ring_descriptors(
        system, ring_descriptors, neighbor_list, sorted(dirty_set), reverse_index=reverse_index
    )
    if not affected_rds:
        return list(previous_penetrations)

    aabbs = compute_residue_aabbs(system) if residue_aabbs is None else residue_aabbs
    linked = peptide_linked_mask(system) if peptide_linked is None else peptide_linked

    # Rings that moved or previously had a penetration always need full recheck.
    # Static clean rings can ONLY gain a penetration if their padded AABB overlaps
    # a dirty residue's AABB, a dirty peptide bond segment AABB, or a dirty disulfide AABB.
    prev_pen_descs = {p[0] for p in previous_penetrations}
    must_check = [rd for rd in affected_rds if rd.residue_index in dirty_set or rd.descriptor_index in prev_pen_descs]
    static_clean = [rd for rd in affected_rds if rd.residue_index not in dirty_set and rd.descriptor_index not in prev_pen_descs]
    if static_clean:
        hit_static, _, _ = _dirty_cull_data(system, dirty_set, static_clean, aabbs, linked, ss_bonds)
        must_check.extend(hit_static)

    recheck_desc_indexes = {rd.descriptor_index for rd in must_check}
    kept = [p for p in previous_penetrations if p[0] not in recheck_desc_indexes]
    rechecked: list[tuple[int, int]] = []
    for rd in must_check:
        rechecked.extend(find_ring_penetrations(
            system, rd, neighbor_list,
            disulfide_bonds=ss_bonds, return_all=return_all, residue_aabbs=aabbs, peptide_linked=linked,
        ))
    return sorted(set(kept + rechecked), key=lambda p: (p[0], p[1]))
