import dataclasses
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import KDTree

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
    "build_ring_neighbor_list",
    "calculate_centroid",
    "calculate_intersection",
    "calculate_normal_vector",
    "calculate_projections",
    "calculate_ring_descriptor",
    "find_penetration",
    "find_penetrations",
    "find_residues_with_rings",
    "initialize_ring_descriptors",
    "penetration_detected",
    "update_penetrations",
    "update_ring_descriptors",
]

_CA_SLOT = BACKBONE_ATOM_TYPE_ENCODER["CA"]
_N_SLOT = BACKBONE_ATOM_TYPE_ENCODER["N"]
_C_SLOT = BACKBONE_ATOM_TYPE_ENCODER["C"]
_CTER_FLAG = LOC_TYPE_ENCODER["CTER"]
_NTER_FLAG = LOC_TYPE_ENCODER["NTER"]
_DENOM_EPS = 1e-12


@dataclasses.dataclass
class RingDescriptor:
    ring_index: int
    group_index: int
    residue_index: int
    descriptor_index: int
    centroid: NDArray
    normal_vector: NDArray
    projections: NDArray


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


def bond_inside_ring(intersection: NDArray, projections: NDArray) -> bool:
    if not (np.isfinite(intersection).all() and np.isfinite(projections).all()):
        return False
    v1 = np.roll(projections, 1, axis=0) - intersection
    v2 = projections - intersection
    cross_norms = np.linalg.norm(np.cross(v1, v2), axis=1)
    dot_products = np.sum(v1 * v2, axis=1)
    total_angle = np.sum(np.arctan2(cross_norms, dot_products))
    return bool(np.isclose(total_angle, 2 * np.pi, rtol=0.01))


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
    return bond_inside_ring(intersection, ring_descriptor.projections)


def find_residues_with_rings(system: System) -> list[int]:
    indexes: list[int] = []
    for idx, residue_type in enumerate(system.residue_types):
        residue_name = RESIDUE_TYPE_DECODER[int(residue_type)]
        if residue_name in RING_RESIDUE_NAMES:
            indexes.append(idx)
    return indexes


def build_ring_neighbor_list(
    system: System, indexes: list[int], cutoff: float = 10.0
) -> NDArray:
    if len(indexes) == 0:
        return np.empty((0, 0), dtype=np.int32)

    ca_all = system.heavy_coordinates[:, _CA_SLOT]
    valid_mask = np.isfinite(ca_all).all(axis=1)
    valid_indices = np.flatnonzero(valid_mask)
    if len(valid_indices) == 0:
        return np.empty((len(indexes), 0), dtype=np.int32)

    tree = KDTree(ca_all[valid_mask])
    valid_ring_positions = [pos for pos, idx in enumerate(indexes) if valid_mask[idx]]
    all_neighbors: list[list[int]] = [[] for _ in indexes]
    if valid_ring_positions:
        query_coords = ca_all[[indexes[pos] for pos in valid_ring_positions]]
        queried = tree.query_ball_point(query_coords, r=cutoff)
        for pos, raw_nbrs in zip(valid_ring_positions, queried):
            ring_res = indexes[pos]
            all_neighbors[pos] = sorted(
                int(valid_indices[j]) for j in raw_nbrs if int(valid_indices[j]) != ring_res
            )

    max_neighbors = max((len(nbrs) for nbrs in all_neighbors), default=0)
    neighbor_list = np.full((len(indexes), max_neighbors), -1, dtype=np.int32)
    for pos, nbrs in enumerate(all_neighbors):
        if nbrs:
            neighbor_list[pos, : len(nbrs)] = nbrs

    return neighbor_list


def calculate_ring_descriptor(ring_coordinates: NDArray) -> tuple[NDArray, NDArray, NDArray]:
    centroid = calculate_centroid(ring_coordinates)
    normal_vector = calculate_normal_vector(ring_coordinates, centroid)
    projections = calculate_projections(ring_coordinates, normal_vector, centroid)
    return centroid, normal_vector, projections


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
                )
            )
            descriptor_index += 1

    return ring_descriptors


def update_ring_descriptors(
    system: System,
    ring_descriptors: list[RingDescriptor],
    fix_mask: NDArray | None = None,
    residue_indexes: Sequence[int] | NDArray | None = None,
) -> None:
    dirty_set = (
        {int(i) for i in residue_indexes} if residue_indexes is not None else None
    )
    for rd in ring_descriptors:
        residue_index = rd.residue_index
        if dirty_set is not None:
            if residue_index not in dirty_set:
                continue
        elif fix_mask is not None:
            if not fix_mask[residue_index]:
                continue

        residue_name = RESIDUE_TYPE_DECODER[int(system.residue_types[residue_index])]
        ring_group = RESIDUE_RING_GROUP[residue_name][rd.group_index]
        centroid, normal_vector, projections = calculate_ring_descriptor(
            system.heavy_coordinates[residue_index, ring_group]
        )
        rd.centroid = centroid
        rd.normal_vector = normal_vector
        rd.projections = projections


def _has_peptide_bond(system: System, prev_idx: int, next_idx: int) -> bool:
    return (
        0 <= prev_idx
        and next_idx < len(system)
        and system.chain_ids[prev_idx] == system.chain_ids[next_idx]
        and (int(system.loc_types[prev_idx]) & _CTER_FLAG) == 0
        and (int(system.loc_types[next_idx]) & _NTER_FLAG) == 0
    )


def _bond_penetrates_plane(
    normal_vector: NDArray,
    centroid: NDArray,
    projections: NDArray,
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
    return bond_inside_ring(intersection, projections)


def find_penetration(
    system: System, ring_descriptor: RingDescriptor, neighbor_list: NDArray
) -> tuple[int, int]:
    normal_vector = ring_descriptor.normal_vector
    centroid = ring_descriptor.centroid
    projections = ring_descriptor.projections
    if not (
        np.isfinite(normal_vector).all()
        and np.isfinite(centroid).all()
        and np.isfinite(projections).all()
    ):
        return ring_descriptor.descriptor_index, -1

    neighbors = neighbor_list[ring_descriptor.ring_index]
    checked_peptide_starts: set[int] = set()

    for raw_idx in neighbors:
        if raw_idx == -1:
            break
        idx = int(raw_idx)
        residue_name = RESIDUE_TYPE_DECODER[int(system.residue_types[idx])]
        heavy_coords = system.heavy_coordinates[idx]
        h_coords = system.hydrogen_coordinates[idx]

        d_heavy = (heavy_coords - centroid) @ normal_vector
        for a1, a2 in RESIDUE_HEAVY_HEAVY_BOND_ATOM_INDEXES[residue_name]:
            if _bond_penetrates_plane(
                normal_vector,
                centroid,
                projections,
                heavy_coords[a1],
                heavy_coords[a2],
                float(d_heavy[a1]),
                float(d_heavy[a2]),
            ):
                return ring_descriptor.descriptor_index, idx

        d_hydro = (h_coords - centroid) @ normal_vector
        for a1, a2 in RESIDUE_HEAVY_HYDROGEN_BOND_ATOM_INDEXES[residue_name]:
            if _bond_penetrates_plane(
                normal_vector,
                centroid,
                projections,
                heavy_coords[a1],
                h_coords[a2],
                float(d_heavy[a1]),
                float(d_hydro[a2]),
            ):
                return ring_descriptor.descriptor_index, idx

        # Backward peptide bond C[idx - 1] - N[idx]
        if (idx - 1) not in checked_peptide_starts and _has_peptide_bond(
            system, idx - 1, idx
        ):
            checked_peptide_starts.add(idx - 1)
            c_prev = system.heavy_coordinates[idx - 1, _C_SLOT]
            n_curr = heavy_coords[_N_SLOT]
            d_c = float(np.dot(c_prev - centroid, normal_vector))
            if _bond_penetrates_plane(
                normal_vector,
                centroid,
                projections,
                c_prev,
                n_curr,
                d_c,
                float(d_heavy[_N_SLOT]),
            ):
                return ring_descriptor.descriptor_index, idx

        # Forward peptide bond C[idx] - N[idx + 1]
        if idx not in checked_peptide_starts and _has_peptide_bond(system, idx, idx + 1):
            checked_peptide_starts.add(idx)
            c_curr = heavy_coords[_C_SLOT]
            n_next = system.heavy_coordinates[idx + 1, _N_SLOT]
            d_n = float(np.dot(n_next - centroid, normal_vector))
            if _bond_penetrates_plane(
                normal_vector,
                centroid,
                projections,
                c_curr,
                n_next,
                float(d_heavy[_C_SLOT]),
                d_n,
            ):
                return ring_descriptor.descriptor_index, idx

    return ring_descriptor.descriptor_index, -1


def _affected_ring_descriptors(
    system: System,
    ring_descriptors: list[RingDescriptor],
    neighbor_list: NDArray,
    dirty_indexes: Sequence[int] | NDArray,
) -> list[RingDescriptor]:
    num_residues = len(system)
    dirty_set = {int(i) for i in dirty_indexes if 0 <= int(i) < num_residues}
    if not dirty_set:
        return []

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
    neighbor_list: NDArray,
    residue_indexes: Sequence[int] | NDArray | None = None,
) -> list[tuple[int, int]]:
    if residue_indexes is None:
        target_rds = ring_descriptors
    else:
        target_rds = _affected_ring_descriptors(
            system, ring_descriptors, neighbor_list, residue_indexes
        )
        if not target_rds:
            return []

    results = [find_penetration(system, rd, neighbor_list) for rd in target_rds]
    return [result for result in results if result[1] != -1]


def update_penetrations(
    system: System,
    ring_descriptors: list[RingDescriptor],
    neighbor_list: NDArray,
    previous_penetrations: list[tuple[int, int]],
    dirty_indexes: Sequence[int] | NDArray,
) -> list[tuple[int, int]]:
    num_residues = len(system)
    dirty_set = {int(i) for i in dirty_indexes if 0 <= int(i) < num_residues}
    if not dirty_set:
        return list(previous_penetrations)

    affected_rds = _affected_ring_descriptors(
        system, ring_descriptors, neighbor_list, dirty_set
    )
    if not affected_rds:
        return list(previous_penetrations)

    affected_desc_indexes = {rd.descriptor_index for rd in affected_rds}
    kept = [p for p in previous_penetrations if p[0] not in affected_desc_indexes]
    rechecked = [
        res
        for rd in affected_rds
        if (res := find_penetration(system, rd, neighbor_list))[1] != -1
    ]
    return sorted(kept + rechecked, key=lambda p: p[0])
