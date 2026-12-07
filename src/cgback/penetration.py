"""In-process ring penetration detection with 15 Å cutoff, signed winding, bounding-sphere culling, and reverse indexing."""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence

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
_CTER_FLAG = LOC_TYPE_ENCODER["CTER"]
_NTER_FLAG = LOC_TYPE_ENCODER["NTER"]
_DENOM_EPS = 1e-12
_DEFAULT_RING_CUTOFF = 15.0
_PEPTIDE_BOND_MAX_LENGTH = 1.55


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


def calculate_centroid(ring_coordinates: NDArray) -> NDArray:
    return np.mean(ring_coordinates, axis=0)


def calculate_normal_vector(ring_coordinates: NDArray, centroid: NDArray) -> NDArray:
    if not (np.isfinite(ring_coordinates).all() and np.isfinite(centroid).all()):
        return np.full(3, np.nan, dtype=ring_coordinates.dtype)
    centered = ring_coordinates - centroid
    h_mat = centered.T @ centered
    try:
        eigenvalues, eigenvectors = np.linalg.eigh(h_mat)
    except np.linalg.LinAlgError:
        return np.full(3, np.nan, dtype=ring_coordinates.dtype)
    return eigenvectors[:, np.argmin(eigenvalues)]


def bond_on_same_side(normal_vector: NDArray, centroid: NDArray, bond: NDArray) -> bool:
    distances = np.dot(bond - centroid, normal_vector)
    return bool(np.prod(distances) >= 0)


def calculate_intersection(normal_vector: NDArray, centroid: NDArray, bond: NDArray) -> NDArray:
    p0 = bond[0]
    p1 = bond[1]
    d = p1 - p0
    denom = float(np.dot(normal_vector, d))
    if not np.isfinite(denom) or abs(denom) <= _DENOM_EPS:
        return np.full(3, np.nan, dtype=d.dtype)
    t = -float(np.dot(normal_vector, p0 - centroid)) / denom
    return p0 + t * d


def calculate_projections(
    ring_coordinates: NDArray, normal_vector: NDArray, centroid: NDArray
) -> NDArray:
    if not (
        np.isfinite(ring_coordinates).all()
        and np.isfinite(normal_vector).all()
        and np.isfinite(centroid).all()
    ):
        return np.full_like(ring_coordinates, np.nan)
    ring_vecs = ring_coordinates - centroid
    ring_dists = np.dot(ring_vecs, normal_vector)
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
    cross_vecs = np.cross(v1, v2)
    signed_sin = cross_vecs @ normal
    dot_products = np.sum(v1 * v2, axis=1)
    total_signed_angle = float(np.sum(np.arctan2(signed_sin, dot_products)))
    return bool(np.isclose(abs(total_signed_angle), 2.0 * np.pi, rtol=0.01))


def penetration_detected(ring_descriptor: RingDescriptor, bond: NDArray) -> bool:
    if not (
        np.isfinite(ring_descriptor.normal_vector).all()
        and np.isfinite(ring_descriptor.centroid).all()
        and np.isfinite(ring_descriptor.projections).all()
        and np.isfinite(bond).all()
    ):
        return False
    if bond_on_same_side(ring_descriptor.normal_vector, ring_descriptor.centroid, bond):
        return False
    intersection = calculate_intersection(
        ring_descriptor.normal_vector, ring_descriptor.centroid, bond
    )
    if not np.isfinite(intersection).all():
        return False
    return bond_inside_ring(
        intersection, ring_descriptor.projections, ring_descriptor.normal_vector
    )


def find_residues_with_rings(system: System) -> list[int]:
    indexes: list[int] = []
    for idx, residue_type in enumerate(system.residue_types):
        residue_name = RESIDUE_TYPE_DECODER[int(residue_type)]
        if residue_name in RING_RESIDUE_NAMES:
            indexes.append(idx)
    return indexes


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

    if ca_tree is not None and valid_mask.all():
        tree = ca_tree
        map_direct = True
    else:
        tree = cKDTree(ca_all[valid_mask])
        map_direct = bool(valid_mask.all())

    valid_ring_positions = [pos for pos, idx in enumerate(indexes) if valid_mask[idx]]
    all_neighbors: list[list[int]] = [[] for _ in indexes]
    if valid_ring_positions:
        query_coords = ca_all[[indexes[pos] for pos in valid_ring_positions]]
        queried = tree.query_ball_point(query_coords, r=cutoff)
        for pos, raw_nbrs in zip(valid_ring_positions, queried, strict=True):
            ring_res = indexes[pos]
            if map_direct:
                all_neighbors[pos] = sorted(int(j) for j in raw_nbrs if int(j) != ring_res)
            else:
                all_neighbors[pos] = sorted(
                    int(valid_indices[j]) for j in raw_nbrs if int(valid_indices[j]) != ring_res
                )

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
    projections = calculate_projections(ring_coordinates, normal_vector, centroid)
    return centroid, normal_vector, projections


def _ring_radius(projections: NDArray, centroid: NDArray) -> float:
    if not (np.isfinite(projections).all() and np.isfinite(centroid).all()):
        return 0.0
    return float(np.max(np.linalg.norm(projections - centroid, axis=-1)))


def initialize_ring_descriptors(
    system: System, ring_residue_indexes: list[int]
) -> list[RingDescriptor]:
    ring_descriptors: list[RingDescriptor] = []
    descriptor_index = 0
    for ring_index, residue_index in enumerate(ring_residue_indexes):
        residue_name = RESIDUE_TYPE_DECODER[int(system.residue_types[residue_index])]
        ring_groups = RESIDUE_RING_GROUP[residue_name]
        for group_index, ring_group in enumerate(ring_groups):
            centroid, normal_vector, projections = calculate_ring_descriptor(
                system.heavy_coordinates[residue_index, ring_group]
            )
            ring_descriptors.append(
                RingDescriptor(
                    ring_index,
                    group_index,
                    residue_index,
                    descriptor_index,
                    centroid,
                    normal_vector,
                    projections,
                    radius=_ring_radius(projections, centroid),
                )
            )
            descriptor_index += 1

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
                residue_name = RESIDUE_TYPE_DECODER[int(system.residue_types[residue_index])]
                ring_group = RESIDUE_RING_GROUP[residue_name][rd.group_index]
                centroid, normal_vector, projections = calculate_ring_descriptor(
                    system.heavy_coordinates[residue_index, ring_group]
                )
                rd.centroid = centroid
                rd.normal_vector = normal_vector
                rd.projections = projections
                rd.radius = _ring_radius(projections, centroid)
        return

    for rd in ring_descriptors:
        residue_index = rd.residue_index
        if dirty_set is not None:
            if residue_index not in dirty_set:
                continue
        elif fix_mask is not None and not fix_mask[residue_index]:
            continue

        residue_name = RESIDUE_TYPE_DECODER[int(system.residue_types[residue_index])]
        ring_group = RESIDUE_RING_GROUP[residue_name][rd.group_index]
        centroid, normal_vector, projections = calculate_ring_descriptor(
            system.heavy_coordinates[residue_index, ring_group]
        )
        rd.centroid = centroid
        rd.normal_vector = normal_vector
        rd.projections = projections
        rd.radius = _ring_radius(projections, centroid)


def compute_residue_aabbs(
    system: System,
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Compute per-residue [min, max] AABBs across all finite heavy and hydrogen atoms."""
    n = len(system)
    if n == 0:
        empty = np.empty((0, 3), dtype=np.float32)
        return empty, empty.copy()
    heavy = system.heavy_coordinates
    hydro = system.hydrogen_coordinates
    h_fin_mask: NDArray[np.bool_] = np.asarray(np.isfinite(heavy).all(axis=-1), dtype=bool)
    y_fin_mask: NDArray[np.bool_] = np.asarray(np.isfinite(hydro).all(axis=-1), dtype=bool)
    h_fin = h_fin_mask[:, :, None]
    y_fin = y_fin_mask[:, :, None]
    h_lo = np.where(h_fin, heavy, np.inf).min(axis=1)
    y_lo = np.where(y_fin, hydro, np.inf).min(axis=1)
    h_hi = np.where(h_fin, heavy, -np.inf).max(axis=1)
    y_hi = np.where(y_fin, hydro, -np.inf).max(axis=1)
    res_min = np.minimum(h_lo, y_lo).astype(np.float32, copy=False)
    res_max = np.maximum(h_hi, y_hi).astype(np.float32, copy=False)
    return res_min, res_max


def update_residue_aabbs(
    system: System,
    res_min: NDArray[np.float32],
    res_max: NDArray[np.float32],
    residue_indexes: Sequence[int] | NDArray,
) -> None:
    """Incrementally refresh per-residue AABBs for ``residue_indexes`` in place."""
    n = len(system)
    if n == 0:
        return
    idxs = np.asarray(
        [int(i) for i in residue_indexes if 0 <= int(i) < n], dtype=np.intp
    )
    if len(idxs) == 0:
        return
    heavy = system.heavy_coordinates[idxs]
    hydro = system.hydrogen_coordinates[idxs]
    h_fin_mask: NDArray[np.bool_] = np.asarray(np.isfinite(heavy).all(axis=-1), dtype=bool)
    y_fin_mask: NDArray[np.bool_] = np.asarray(np.isfinite(hydro).all(axis=-1), dtype=bool)
    h_fin = h_fin_mask[:, :, None]
    y_fin = y_fin_mask[:, :, None]
    h_lo = np.where(h_fin, heavy, np.inf).min(axis=1)
    y_lo = np.where(y_fin, hydro, np.inf).min(axis=1)
    h_hi = np.where(h_fin, heavy, -np.inf).max(axis=1)
    y_hi = np.where(y_fin, hydro, -np.inf).max(axis=1)
    res_min[idxs] = np.minimum(h_lo, y_lo)
    res_max[idxs] = np.maximum(h_hi, y_hi)


def _compute_peptide_linked_mask(system: System) -> NDArray[np.bool_]:
    n = len(system)
    if n < 2:
        return np.empty(0, dtype=bool)
    return np.asarray(
        (system.chain_ids[:-1] == system.chain_ids[1:])
        & ((system.loc_types[:-1] & _CTER_FLAG) == 0)
        & ((system.loc_types[1:] & _NTER_FLAG) == 0),
        dtype=bool,
    )


def _has_peptide_bond(system: System, prev_idx: int, next_idx: int) -> bool:
    return (
        prev_idx >= 0
        and next_idx < len(system)
        and system.chain_ids[prev_idx] == system.chain_ids[next_idx]
        and (int(system.loc_types[prev_idx]) & _CTER_FLAG) == 0
        and (int(system.loc_types[next_idx]) & _NTER_FLAG) == 0
    )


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
    if not (
        np.isfinite(d0)
        and np.isfinite(d1)
        and d0 * d1 < 0.0
        and np.isfinite(p0).all()
        and np.isfinite(p1).all()
    ):
        return False
    d = p1 - p0
    denom = float(np.dot(normal_vector, d))
    if not np.isfinite(denom) or abs(denom) <= _DENOM_EPS:
        return False
    t = -float(np.dot(normal_vector, p0 - centroid)) / denom
    intersection = p0 + t * d
    if not np.isfinite(intersection).all():
        return False
    # Fast bounding-sphere cull on intersection point before polygon winding test
    if radius > 0.0:
        diff = intersection - centroid
        if float(np.dot(diff, diff)) > (radius + 0.15) ** 2:
            return False
    return bond_inside_ring(intersection, projections, normal_vector)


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
    normal_vector = ring_descriptor.normal_vector
    centroid = ring_descriptor.centroid
    projections = ring_descriptor.projections
    if not (
        np.isfinite(normal_vector).all()
        and np.isfinite(centroid).all()
        and np.isfinite(projections).all()
    ):
        return []

    radius = (
        ring_descriptor.radius
        if ring_descriptor.radius > 0.0
        else _ring_radius(projections, centroid)
    )
    ring_res = ring_descriptor.residue_index
    ring_is_pro = RESIDUE_TYPE_DECODER[int(system.residue_types[ring_res])] == "PRO"

    # Quick coarse cull radius around ring centroid (ring radius + max covalent bond ~2.5 A)
    cull_r2 = (radius + 3.0) ** 2

    raw_neighbors = neighbor_list[ring_descriptor.ring_index]
    # Slice off -1 padding cleanly
    if len(raw_neighbors) > 0 and raw_neighbors[-1] == -1:
        pad_pos = int(np.searchsorted(raw_neighbors == -1, True))
        # Handle arbitrary padding layout safely
        valid_nbrs = raw_neighbors[:pad_pos] if pad_pos < len(raw_neighbors) and raw_neighbors[pad_pos] == -1 else raw_neighbors[raw_neighbors != -1]
    else:
        valid_nbrs = raw_neighbors

    checked_peptide_starts: set[int] = set()
    hits: list[int] = []
    hits_set: set[int] = set()

    def _add_hit(res_idx: int) -> None:
        if res_idx != ring_res and res_idx not in hits_set:
            hits_set.add(res_idx)
            hits.append(res_idx)

    n_nbrs = len(valid_nbrs)
    if n_nbrs > 0:
        r_pad = radius + 0.16
        ring_lo = centroid - r_pad
        ring_hi = centroid + r_pad
        plane_offset = float(np.dot(centroid, normal_vector))
        n_pos = normal_vector >= 0.0

        # Vectorized AABB + plane-straddle culling for intra-residue bonds
        if residue_aabbs is not None:
            res_min, res_max = residue_aabbs
            nb_min = res_min[valid_nbrs]
            nb_max = res_max[valid_nbrs]
            aabb_hit = (
                (nb_min[:, 0] <= ring_hi[0])
                & (nb_max[:, 0] >= ring_lo[0])
                & (nb_min[:, 1] <= ring_hi[1])
                & (nb_max[:, 1] >= ring_lo[1])
                & (nb_min[:, 2] <= ring_hi[2])
                & (nb_max[:, 2] >= ring_lo[2])
            )
            p_lo = np.where(n_pos, nb_min, nb_max)
            p_hi = np.where(n_pos, nb_max, nb_min)
            d_lo = p_lo @ normal_vector - plane_offset
            d_hi = p_hi @ normal_vector - plane_offset
            intra_cand = aabb_hit & (d_lo < 1e-5) & (d_hi > -1e-5)
        else:
            intra_cand = np.ones(n_nbrs, dtype=bool)

        # Vectorized culling for backward (idx-1 -> idx) and forward (idx -> idx+1) peptide bonds
        linked = (
            peptide_linked
            if peptide_linked is not None
            else _compute_peptide_linked_mask(system)
        )
        n_sys = len(system)
        heavy_all = system.heavy_coordinates

        bwd_cand = np.zeros(n_nbrs, dtype=bool)
        fwd_cand = np.zeros(n_nbrs, dtype=bool)
        if n_sys >= 2:
            bwd_valid = (valid_nbrs > 0) & linked[np.maximum(valid_nbrs - 1, 0)]
            if np.any(bwd_valid):
                b_pos = np.flatnonzero(bwd_valid)
                b_idx = valid_nbrs[b_pos]
                c_pts = heavy_all[b_idx - 1, _C_SLOT]
                n_pts = heavy_all[b_idx, _N_SLOT]
                dc = (c_pts - centroid) @ normal_vector
                dn = (n_pts - centroid) @ normal_vector
                straddle = (dc * dn) < 0.0
                if np.any(straddle):
                    s_pos = b_pos[straddle]
                    cs = c_pts[straddle]
                    ns = n_pts[straddle]
                    lo = np.minimum(cs, ns)
                    hi = np.maximum(cs, ns)
                    box_ok = (
                        (lo[:, 0] <= ring_hi[0])
                        & (hi[:, 0] >= ring_lo[0])
                        & (lo[:, 1] <= ring_hi[1])
                        & (hi[:, 1] >= ring_lo[1])
                        & (lo[:, 2] <= ring_hi[2])
                        & (hi[:, 2] >= ring_lo[2])
                    )
                    bwd_cand[s_pos[box_ok]] = True

            fwd_valid = (valid_nbrs + 1 < n_sys) & linked[np.minimum(valid_nbrs, n_sys - 2)]
            if np.any(fwd_valid):
                f_pos = np.flatnonzero(fwd_valid)
                f_idx = valid_nbrs[f_pos]
                c_pts = heavy_all[f_idx, _C_SLOT]
                n_pts = heavy_all[f_idx + 1, _N_SLOT]
                dc = (c_pts - centroid) @ normal_vector
                dn = (n_pts - centroid) @ normal_vector
                straddle = (dc * dn) < 0.0
                if np.any(straddle):
                    s_pos = f_pos[straddle]
                    cs = c_pts[straddle]
                    ns = n_pts[straddle]
                    lo = np.minimum(cs, ns)
                    hi = np.maximum(cs, ns)
                    box_ok = (
                        (lo[:, 0] <= ring_hi[0])
                        & (hi[:, 0] >= ring_lo[0])
                        & (lo[:, 1] <= ring_hi[1])
                        & (hi[:, 1] >= ring_lo[1])
                        & (lo[:, 2] <= ring_hi[2])
                        & (hi[:, 2] >= ring_lo[2])
                    )
                    fwd_cand[s_pos[box_ok]] = True

        active_positions = np.flatnonzero(intra_cand | bwd_cand | fwd_cand)
        for pos in active_positions.tolist():
            idx = int(valid_nbrs[pos])
            heavy_coords = heavy_all[idx]
            d_heavy: NDArray | None = None

            if intra_cand[pos]:
                residue_name = RESIDUE_TYPE_DECODER[int(system.residue_types[idx])]
                h_coords = system.hydrogen_coordinates[idx]
                d_heavy = (heavy_coords - centroid) @ normal_vector

                hit_res = False
                for a1, a2 in RESIDUE_HEAVY_HEAVY_BOND_ATOM_INDEXES[residue_name]:
                    d0 = float(d_heavy[a1])
                    d1 = float(d_heavy[a2])
                    if d0 * d1 >= 0.0:
                        continue
                    p0 = heavy_coords[a1]
                    p1 = heavy_coords[a2]
                    if (
                        float(np.sum((p0 - centroid) ** 2)) > cull_r2
                        and float(np.sum((p1 - centroid) ** 2)) > cull_r2
                    ):
                        continue
                    if _bond_penetrates_plane(
                        normal_vector, centroid, projections, radius, p0, p1, d0, d1
                    ):
                        _add_hit(idx)
                        hit_res = True
                        break

                if not hit_res:
                    d_hydro = (h_coords - centroid) @ normal_vector
                    for a1, a2 in RESIDUE_HEAVY_HYDROGEN_BOND_ATOM_INDEXES[residue_name]:
                        d0 = float(d_heavy[a1])
                        d1 = float(d_hydro[a2])
                        if d0 * d1 >= 0.0:
                            continue
                        p0 = heavy_coords[a1]
                        p1 = h_coords[a2]
                        if (
                            float(np.sum((p0 - centroid) ** 2)) > cull_r2
                            and float(np.sum((p1 - centroid) ** 2)) > cull_r2
                        ):
                            continue
                        if _bond_penetrates_plane(
                            normal_vector, centroid, projections, radius, p0, p1, d0, d1
                        ):
                            _add_hit(idx)
                            hit_res = True
                            break

                if hit_res and not return_all:
                    return [(ring_descriptor.descriptor_index, hits[0])]

            # Backward peptide bond C[idx - 1] - N[idx]
            if bwd_cand[pos] and (idx - 1) not in checked_peptide_starts:
                checked_peptide_starts.add(idx - 1)
                c_prev = heavy_all[idx - 1, _C_SLOT]
                n_curr = heavy_coords[_N_SLOT]
                skip_pro_shared = (
                    ring_is_pro
                    and idx == ring_res
                    and np.isfinite(c_prev).all()
                    and np.isfinite(n_curr).all()
                    and float(np.linalg.norm(c_prev - n_curr)) <= _PEPTIDE_BOND_MAX_LENGTH
                )
                if not skip_pro_shared:
                    d_c = float(np.dot(c_prev - centroid, normal_vector))
                    d_n = (
                        float(d_heavy[_N_SLOT])
                        if d_heavy is not None
                        else float(np.dot(n_curr - centroid, normal_vector))
                    )
                    if d_c * d_n < 0.0 and _bond_penetrates_plane(
                        normal_vector, centroid, projections, radius, c_prev, n_curr, d_c, d_n
                    ):
                        _add_hit(idx)
                        if return_all:
                            _add_hit(idx - 1)
                        else:
                            return [(ring_descriptor.descriptor_index, idx)]

            # Forward peptide bond C[idx] - N[idx + 1]
            if fwd_cand[pos] and idx not in checked_peptide_starts:
                checked_peptide_starts.add(idx)
                c_curr = heavy_coords[_C_SLOT]
                n_next = heavy_all[idx + 1, _N_SLOT]
                skip_pro_shared = (
                    ring_is_pro
                    and idx + 1 == ring_res
                    and np.isfinite(c_curr).all()
                    and np.isfinite(n_next).all()
                    and float(np.linalg.norm(c_curr - n_next)) <= _PEPTIDE_BOND_MAX_LENGTH
                )
                if not skip_pro_shared:
                    d_c = (
                        float(d_heavy[_C_SLOT])
                        if d_heavy is not None
                        else float(np.dot(c_curr - centroid, normal_vector))
                    )
                    d_n = float(np.dot(n_next - centroid, normal_vector))
                    if d_c * d_n < 0.0 and _bond_penetrates_plane(
                        normal_vector, centroid, projections, radius, c_curr, n_next, d_c, d_n
                    ):
                        _add_hit(idx)
                        if return_all:
                            _add_hit(idx + 1)
                        else:
                            return [(ring_descriptor.descriptor_index, idx)]

    # Check disulfide SG-SG bonds that might pierce this ring
    if disulfide_bonds:
        for res_a, res_b in disulfide_bonds:
            if res_a == ring_res or res_b == ring_res:
                continue
            sg_a = system.heavy_coordinates[res_a, _SG_SLOT]
            sg_b = system.heavy_coordinates[res_b, _SG_SLOT]
            if not (np.isfinite(sg_a).all() and np.isfinite(sg_b).all()):
                continue
            if (
                float(np.sum((sg_a - centroid) ** 2)) > cull_r2
                and float(np.sum((sg_b - centroid) ** 2)) > cull_r2
            ):
                continue
            da = float(np.dot(sg_a - centroid, normal_vector))
            db = float(np.dot(sg_b - centroid, normal_vector))
            if da * db < 0.0 and _bond_penetrates_plane(
                normal_vector, centroid, projections, radius, sg_a, sg_b, da, db
            ):
                _add_hit(res_a)
                if return_all:
                    _add_hit(res_b)
                else:
                    return [(ring_descriptor.descriptor_index, res_a)]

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
        system,
        ring_descriptor,
        neighbor_list,
        disulfide_bonds=disulfide_bonds,
        return_all=False,
    )
    if hits:
        return hits[0]
    return ring_descriptor.descriptor_index, -1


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
            ids = reverse_index.get(d)
            if ids:
                affected_ids.update(ids)
        return [ring_descriptors[i] for i in sorted(affected_ids)]

    effective_dirty = (
        dirty_set
        | {i - 1 for i in dirty_set if i > 0}
        | {i + 1 for i in dirty_set if i + 1 < num_residues}
    )

    affected: list[RingDescriptor] = []
    for rd in ring_descriptors:
        if rd.residue_index in dirty_set:
            affected.append(rd)
            continue
        nbrs = neighbor_list[rd.ring_index]
        for raw_idx in nbrs:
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
    ss_bonds = (
        disulfide_bonds if disulfide_bonds is not None else detect_disulfide_bonds(system)
    )
    if residue_indexes is None:
        target_rds = ring_descriptors
    else:
        target_rds = _affected_ring_descriptors(
            system, ring_descriptors, neighbor_list, residue_indexes, reverse_index=reverse_index
        )
        if not target_rds:
            return []

    if not target_rds:
        return []
    aabbs = residue_aabbs if residue_aabbs is not None else compute_residue_aabbs(system)
    linked = (
        peptide_linked
        if peptide_linked is not None
        else _compute_peptide_linked_mask(system)
    )

    results: list[tuple[int, int]] = []
    for rd in target_rds:
        results.extend(
            find_ring_penetrations(
                system,
                rd,
                neighbor_list,
                disulfide_bonds=ss_bonds,
                return_all=return_all,
                residue_aabbs=aabbs,
                peptide_linked=linked,
            )
        )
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
            c_pts = system.heavy_coordinates[ps, _C_SLOT]
            n_pts = system.heavy_coordinates[ps + 1, _N_SLOT]
            fin_p = np.isfinite(c_pts).all(axis=-1) & np.isfinite(n_pts).all(axis=-1)
            if np.any(fin_p):
                box_lo_parts.append(np.minimum(c_pts[fin_p], n_pts[fin_p]))
                box_hi_parts.append(np.maximum(c_pts[fin_p], n_pts[fin_p]))

    dirty_ss: list[tuple[int, int]] = []
    if ss_bonds:
        dirty_ss = [(a, b) for a, b in ss_bonds if a in dirty_set or b in dirty_set]
        if dirty_ss:
            ss_a = np.asarray([a for a, _ in dirty_ss], dtype=np.intp)
            ss_b = np.asarray([b for _, b in dirty_ss], dtype=np.intp)
            sg_a = system.heavy_coordinates[ss_a, _SG_SLOT]
            sg_b = system.heavy_coordinates[ss_b, _SG_SLOT]
            fin_s = np.isfinite(sg_a).all(axis=-1) & np.isfinite(sg_b).all(axis=-1)
            if np.any(fin_s):
                box_lo_parts.append(np.minimum(sg_a[fin_s], sg_b[fin_s]))
                box_hi_parts.append(np.maximum(sg_a[fin_s], sg_b[fin_s]))

    if not static_rings:
        return [], pep_starts, dirty_ss

    box_lo = np.concatenate(box_lo_parts, axis=0)
    box_hi = np.concatenate(box_hi_parts, axis=0)

    r_centroids = np.asarray([rd.centroid for rd in static_rings], dtype=np.float32)
    r_pads = np.asarray(
        [
            (rd.radius if rd.radius > 0.0 else _ring_radius(rd.projections, rd.centroid)) + 0.16
            for rd in static_rings
        ],
        dtype=np.float32,
    )[:, None]
    r_lo = r_centroids - r_pads
    r_hi = r_centroids + r_pads

    ov = (
        (r_lo[:, None, 0] <= box_hi[None, :, 0])
        & (r_hi[:, None, 0] >= box_lo[None, :, 0])
        & (r_lo[:, None, 1] <= box_hi[None, :, 1])
        & (r_hi[:, None, 1] >= box_lo[None, :, 1])
        & (r_lo[:, None, 2] <= box_hi[None, :, 2])
        & (r_hi[:, None, 2] >= box_lo[None, :, 2])
    )
    hit_rings = np.flatnonzero(np.any(ov, axis=1))
    return [static_rings[r_pos] for r_pos in hit_rings.tolist()], pep_starts, dirty_ss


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
    normal_vector = ring_descriptor.normal_vector
    centroid = ring_descriptor.centroid
    projections = ring_descriptor.projections
    if not (
        np.isfinite(normal_vector).all()
        and np.isfinite(centroid).all()
        and np.isfinite(projections).all()
    ):
        return []

    radius = (
        ring_descriptor.radius
        if ring_descriptor.radius > 0.0
        else _ring_radius(projections, centroid)
    )
    ring_res = ring_descriptor.residue_index
    ring_is_pro = RESIDUE_TYPE_DECODER[int(system.residue_types[ring_res])] == "PRO"
    cull_r2 = (radius + 3.0) ** 2
    r_pad = radius + 0.16
    ring_lo = centroid - r_pad
    ring_hi = centroid + r_pad
    plane_offset = float(np.dot(centroid, normal_vector))
    n_pos = normal_vector >= 0.0

    raw_neighbors = neighbor_list[ring_descriptor.ring_index]
    if len(raw_neighbors) > 0 and raw_neighbors[-1] == -1:
        pad_pos = int(np.searchsorted(raw_neighbors == -1, True))
        valid_nbrs = (
            raw_neighbors[:pad_pos]
            if pad_pos < len(raw_neighbors) and raw_neighbors[pad_pos] == -1
            else raw_neighbors[raw_neighbors != -1]
        )
    else:
        valid_nbrs = raw_neighbors
    valid_nbrs_set = set(valid_nbrs.tolist())

    hits: list[int] = []
    hits_set: set[int] = set()

    def _add_hit(res_idx: int) -> None:
        if res_idx != ring_res and res_idx not in hits_set:
            hits_set.add(res_idx)
            hits.append(res_idx)

    heavy_all = system.heavy_coordinates
    res_min, res_max = residue_aabbs

    # 1. Intra-residue bonds of dirty neighbors
    if valid_nbrs_set:
        for idx in dirty_sorted:
            if idx not in valid_nbrs_set:
                continue
            nb_min = res_min[idx]
            nb_max = res_max[idx]
            if not (
                nb_min[0] <= ring_hi[0]
                and nb_max[0] >= ring_lo[0]
                and nb_min[1] <= ring_hi[1]
                and nb_max[1] >= ring_lo[1]
                and nb_min[2] <= ring_hi[2]
                and nb_max[2] >= ring_lo[2]
            ):
                continue
            p_lo = np.where(n_pos, nb_min, nb_max)
            p_hi = np.where(n_pos, nb_max, nb_min)
            if float(np.dot(p_lo, normal_vector)) - plane_offset >= 1e-5:
                continue
            if float(np.dot(p_hi, normal_vector)) - plane_offset <= -1e-5:
                continue

            heavy_coords = heavy_all[idx]
            h_coords = system.hydrogen_coordinates[idx]
            residue_name = RESIDUE_TYPE_DECODER[int(system.residue_types[idx])]
            d_heavy = (heavy_coords - centroid) @ normal_vector

            hit_res = False
            for a1, a2 in RESIDUE_HEAVY_HEAVY_BOND_ATOM_INDEXES[residue_name]:
                d0 = float(d_heavy[a1])
                d1 = float(d_heavy[a2])
                if d0 * d1 >= 0.0:
                    continue
                p0 = heavy_coords[a1]
                p1 = heavy_coords[a2]
                if (
                    float(np.sum((p0 - centroid) ** 2)) > cull_r2
                    and float(np.sum((p1 - centroid) ** 2)) > cull_r2
                ):
                    continue
                if _bond_penetrates_plane(
                    normal_vector, centroid, projections, radius, p0, p1, d0, d1
                ):
                    _add_hit(idx)
                    hit_res = True
                    break

            if not hit_res:
                d_hydro = (h_coords - centroid) @ normal_vector
                for a1, a2 in RESIDUE_HEAVY_HYDROGEN_BOND_ATOM_INDEXES[residue_name]:
                    d0 = float(d_heavy[a1])
                    d1 = float(d_hydro[a2])
                    if d0 * d1 >= 0.0:
                        continue
                    p0 = heavy_coords[a1]
                    p1 = h_coords[a2]
                    if (
                        float(np.sum((p0 - centroid) ** 2)) > cull_r2
                        and float(np.sum((p1 - centroid) ** 2)) > cull_r2
                    ):
                        continue
                    if _bond_penetrates_plane(
                        normal_vector, centroid, projections, radius, p0, p1, d0, d1
                    ):
                        _add_hit(idx)
                        hit_res = True
                        break

            if hit_res and not return_all:
                return [(ring_descriptor.descriptor_index, hits[0])]

    # 2. Peptide bonds touching dirty residues
    for k in pep_starts:
        if k not in valid_nbrs_set and (k + 1) not in valid_nbrs_set:
            continue
        c_pt = heavy_all[k, _C_SLOT]
        n_pt = heavy_all[k + 1, _N_SLOT]
        if not (np.isfinite(c_pt).all() and np.isfinite(n_pt).all()):
            continue
        if (
            ring_is_pro
            and (k + 1) == ring_res
            and float(np.linalg.norm(c_pt - n_pt)) <= _PEPTIDE_BOND_MAX_LENGTH
        ):
            continue
        dc = float(np.dot(c_pt - centroid, normal_vector))
        dn = float(np.dot(n_pt - centroid, normal_vector))
        if dc * dn >= 0.0:
            continue
        if (
            min(float(c_pt[0]), float(n_pt[0])) > ring_hi[0]
            or max(float(c_pt[0]), float(n_pt[0])) < ring_lo[0]
            or min(float(c_pt[1]), float(n_pt[1])) > ring_hi[1]
            or max(float(c_pt[1]), float(n_pt[1])) < ring_lo[1]
            or min(float(c_pt[2]), float(n_pt[2])) > ring_hi[2]
            or max(float(c_pt[2]), float(n_pt[2])) < ring_lo[2]
        ):
            continue
        if _bond_penetrates_plane(
            normal_vector, centroid, projections, radius, c_pt, n_pt, dc, dn
        ):
            if return_all:
                _add_hit(k)
                _add_hit(k + 1)
            else:
                primary = k if k in valid_nbrs_set else k + 1
                return [(ring_descriptor.descriptor_index, primary)]

    # 3. Disulfide SG-SG bonds touching dirty residues
    for res_a, res_b in dirty_ss:
        if res_a == ring_res or res_b == ring_res:
            continue
        sg_a = heavy_all[res_a, _SG_SLOT]
        sg_b = heavy_all[res_b, _SG_SLOT]
        if not (np.isfinite(sg_a).all() and np.isfinite(sg_b).all()):
            continue
        if (
            float(np.sum((sg_a - centroid) ** 2)) > cull_r2
            and float(np.sum((sg_b - centroid) ** 2)) > cull_r2
        ):
            continue
        da = float(np.dot(sg_a - centroid, normal_vector))
        db = float(np.dot(sg_b - centroid, normal_vector))
        if da * db < 0.0 and _bond_penetrates_plane(
            normal_vector, centroid, projections, radius, sg_a, sg_b, da, db
        ):
            if return_all:
                _add_hit(res_a)
                _add_hit(res_b)
            else:
                return [(ring_descriptor.descriptor_index, res_a)]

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
    ss_bonds = (
        disulfide_bonds if disulfide_bonds is not None else detect_disulfide_bonds(system)
    )
    affected_rds = _affected_ring_descriptors(
        system, ring_descriptors, neighbor_list, dirty_sorted, reverse_index=reverse_index
    )
    if not affected_rds:
        return []

    aabbs = residue_aabbs if residue_aabbs is not None else compute_residue_aabbs(system)
    linked = (
        peptide_linked
        if peptide_linked is not None
        else _compute_peptide_linked_mask(system)
    )

    moving_rds: list[RingDescriptor] = []
    static_rds: list[RingDescriptor] = []
    for rd in affected_rds:
        if rd.residue_index in dirty_set:
            moving_rds.append(rd)
        else:
            static_rds.append(rd)

    results: list[tuple[int, int]] = []
    for rd in moving_rds:
        results.extend(
            find_ring_penetrations(
                system,
                rd,
                neighbor_list,
                disulfide_bonds=ss_bonds,
                return_all=return_all,
                residue_aabbs=aabbs,
                peptide_linked=linked,
            )
        )

    if static_rds:
        hit_static, pep_starts, dirty_ss = _dirty_cull_data(
            system, dirty_set, static_rds, aabbs, linked, ss_bonds
        )
        for rd in hit_static:
            results.extend(
                _find_static_ring_dirty_penetrations(
                    system,
                    rd,
                    neighbor_list,
                    dirty_sorted,
                    pep_starts,
                    dirty_ss,
                    return_all=return_all,
                    residue_aabbs=aabbs,
                )
            )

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

    ss_bonds = (
        disulfide_bonds if disulfide_bonds is not None else detect_disulfide_bonds(system)
    )
    affected_rds = _affected_ring_descriptors(
        system, ring_descriptors, neighbor_list, sorted(dirty_set), reverse_index=reverse_index
    )
    if not affected_rds:
        return list(previous_penetrations)

    aabbs = residue_aabbs if residue_aabbs is not None else compute_residue_aabbs(system)
    linked = (
        peptide_linked
        if peptide_linked is not None
        else _compute_peptide_linked_mask(system)
    )

    # Rings that moved or previously had a penetration always need full recheck.
    # Static clean rings can ONLY gain a penetration if their padded AABB overlaps
    # a dirty residue's AABB, a dirty peptide bond segment AABB, or a dirty disulfide AABB.
    prev_pen_descs = {p[0] for p in previous_penetrations}
    must_check: list[RingDescriptor] = []
    static_clean: list[RingDescriptor] = []
    for rd in affected_rds:
        if rd.residue_index in dirty_set or rd.descriptor_index in prev_pen_descs:
            must_check.append(rd)
        else:
            static_clean.append(rd)

    if static_clean:
        hit_static, _, _ = _dirty_cull_data(
            system, dirty_set, static_clean, aabbs, linked, ss_bonds
        )
        must_check.extend(hit_static)

    recheck_desc_indexes = {rd.descriptor_index for rd in must_check}
    kept = [p for p in previous_penetrations if p[0] not in recheck_desc_indexes]
    rechecked: list[tuple[int, int]] = []
    for rd in must_check:
        rechecked.extend(
            find_ring_penetrations(
                system,
                rd,
                neighbor_list,
                disulfide_bonds=ss_bonds,
                return_all=return_all,
                residue_aabbs=aabbs,
                peptide_linked=linked,
            )
        )
    return sorted(set(kept + rechecked), key=lambda p: (p[0], p[1]))
