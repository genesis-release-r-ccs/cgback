import numpy as np
from numpy.typing import NDArray
from scipy.spatial import KDTree
from cgback.parser import BACKBONE_ATOM_TYPE_ENCODER, RESIDUE_TYPE_ENCODER
from cgback.system import System

_CLASH_DISTANCE_CUTOFF = 1.2
_CLASH_DISTANCE_CUTOFF_SQUARED = _CLASH_DISTANCE_CUTOFF * _CLASH_DISTANCE_CUTOFF
_CLASH_BATCH_SIZE = 4096


def build_clash_neighbor_list(system: System, cutoff: float = 20.0) -> NDArray:
    ca_all = system.heavy_coordinates[:, BACKBONE_ATOM_TYPE_ENCODER["CA"]]
    tree = KDTree(ca_all)
    pairs = tree.query_pairs(r=cutoff)
    pairs = sorted(pairs, key=lambda x: (x[0], x[1]))
    neighbor_pairs = np.array(list(pairs), dtype=np.int32)

    return neighbor_pairs


def _has_clash(distance_squared: NDArray) -> bool:
    # NaN comparisons are False, matching the previous nan_to_num(..., inf) logic.
    return bool(np.any(distance_squared <= _CLASH_DISTANCE_CUTOFF_SQUARED))


def find_clash(system: System, i: int, j: int) -> tuple[int, int] | None:
    ri = system.heavy_coordinates[i, :, None, :]
    rj = system.heavy_coordinates[j, None, :, :]
    dr = np.sum((ri - rj) ** 2, axis=-1)
    if abs(i - j) == 1:
        dr[:5, :] = np.nan
        dr[:, :5] = np.nan
    if _has_clash(dr):
        return i, j

    hi = system.hydrogen_coordinates[i, :, None, :]
    hj = system.hydrogen_coordinates[j, None, :, :]
    dh = np.sum((hi - hj) ** 2, axis=-1)
    if abs(i - j) == 1:
        if system.residue_types[i] == RESIDUE_TYPE_ENCODER["GLY"]:
            dh[:, :] = np.nan
        elif system.residue_types[i] == RESIDUE_TYPE_ENCODER["PRO"]:
            dh[:3, :] = np.nan
        else:
            dh[:, :5] = np.nan
        if system.residue_types[j] == RESIDUE_TYPE_ENCODER["GLY"]:
            dh[:, :] = np.nan
        elif system.residue_types[j] == RESIDUE_TYPE_ENCODER["PRO"]:
            dh[:, :3] = np.nan
        else:
            dh[:, :5] = np.nan
    if _has_clash(dh):
        return i, j

    drh = np.sum((ri - hj) ** 2, axis=-1)
    if abs(i - j) == 1:
        drh[:5, :] = np.nan
        if system.residue_types[j] == RESIDUE_TYPE_ENCODER["GLY"]:
            drh[:, :] = np.nan
        elif system.residue_types[j] == RESIDUE_TYPE_ENCODER["PRO"]:
            drh[:, :3] = np.nan
        else:
            drh[:, :5] = np.nan
    if _has_clash(drh):
        return i, j

    dhr = np.sum((hi - rj) ** 2, axis=-1)
    if abs(i - j) == 1:
        if system.residue_types[i] == RESIDUE_TYPE_ENCODER["GLY"]:
            dhr[:, :] = np.nan
        elif system.residue_types[i] == RESIDUE_TYPE_ENCODER["PRO"]:
            dhr[:3, :] = np.nan
        else:
            dhr[:, :5] = np.nan
        dhr[:, :5] = np.nan
    if _has_clash(dhr):
        return i, j

    return None


def _mark_adjacent_heavy_heavy_mask(distance_squared: NDArray, adjacent: NDArray) -> None:
    if np.any(adjacent):
        distance_squared[adjacent, :5, :] = np.nan
        distance_squared[adjacent, :, :5] = np.nan


def _mark_adjacent_hydrogen_mask(distance_squared: NDArray, adjacent: NDArray, residue_types_i: NDArray, residue_types_j: NDArray) -> None:
    if not np.any(adjacent):
        return

    i_gly = adjacent & (residue_types_i == RESIDUE_TYPE_ENCODER["GLY"])
    i_pro = adjacent & (residue_types_i == RESIDUE_TYPE_ENCODER["PRO"])
    i_other = adjacent & ~(i_gly | i_pro)
    distance_squared[i_gly, :, :] = np.nan
    distance_squared[i_pro, :3, :] = np.nan
    distance_squared[i_other, :, :5] = np.nan

    j_gly = adjacent & (residue_types_j == RESIDUE_TYPE_ENCODER["GLY"])
    j_pro = adjacent & (residue_types_j == RESIDUE_TYPE_ENCODER["PRO"])
    j_other = adjacent & ~(j_gly | j_pro)
    distance_squared[j_gly, :, :] = np.nan
    distance_squared[j_pro, :, :3] = np.nan
    distance_squared[j_other, :, :5] = np.nan


def _mark_adjacent_heavy_hydrogen_mask(distance_squared: NDArray, adjacent: NDArray, residue_types_j: NDArray) -> None:
    if not np.any(adjacent):
        return

    distance_squared[adjacent, :5, :] = np.nan
    j_gly = adjacent & (residue_types_j == RESIDUE_TYPE_ENCODER["GLY"])
    j_pro = adjacent & (residue_types_j == RESIDUE_TYPE_ENCODER["PRO"])
    j_other = adjacent & ~(j_gly | j_pro)
    distance_squared[j_gly, :, :] = np.nan
    distance_squared[j_pro, :, :3] = np.nan
    distance_squared[j_other, :, :5] = np.nan


def _mark_adjacent_hydrogen_heavy_mask(distance_squared: NDArray, adjacent: NDArray, residue_types_i: NDArray) -> None:
    if not np.any(adjacent):
        return

    i_gly = adjacent & (residue_types_i == RESIDUE_TYPE_ENCODER["GLY"])
    i_pro = adjacent & (residue_types_i == RESIDUE_TYPE_ENCODER["PRO"])
    i_other = adjacent & ~(i_gly | i_pro)
    distance_squared[i_gly, :, :] = np.nan
    distance_squared[i_pro, :3, :] = np.nan
    distance_squared[i_other, :, :5] = np.nan
    distance_squared[adjacent, :, :5] = np.nan


def _find_clashes_batch(system: System, pairs: NDArray) -> list[tuple[int, int]]:
    if len(pairs) == 0:
        return []

    i = pairs[:, 0]
    j = pairs[:, 1]
    adjacent = np.abs(i - j) == 1
    residue_types_i = system.residue_types[i]
    residue_types_j = system.residue_types[j]

    ri = system.heavy_coordinates[i]
    rj = system.heavy_coordinates[j]
    hi = system.hydrogen_coordinates[i]
    hj = system.hydrogen_coordinates[j]

    dr = np.sum((ri[:, :, None, :] - rj[:, None, :, :]) ** 2, axis=-1)
    _mark_adjacent_heavy_heavy_mask(dr, adjacent)
    has_clash = np.any(dr <= _CLASH_DISTANCE_CUTOFF_SQUARED, axis=(1, 2))

    remaining = ~has_clash
    if np.any(remaining):
        idx = np.where(remaining)[0]
        dh = np.sum((hi[idx, :, None, :] - hj[idx, None, :, :]) ** 2, axis=-1)
        _mark_adjacent_hydrogen_mask(dh, adjacent[idx], residue_types_i[idx], residue_types_j[idx])
        has_clash[idx] = np.any(dh <= _CLASH_DISTANCE_CUTOFF_SQUARED, axis=(1, 2))

    remaining = ~has_clash
    if np.any(remaining):
        idx = np.where(remaining)[0]
        drh = np.sum((ri[idx, :, None, :] - hj[idx, None, :, :]) ** 2, axis=-1)
        _mark_adjacent_heavy_hydrogen_mask(drh, adjacent[idx], residue_types_j[idx])
        has_clash[idx] = np.any(drh <= _CLASH_DISTANCE_CUTOFF_SQUARED, axis=(1, 2))

    remaining = ~has_clash
    if np.any(remaining):
        idx = np.where(remaining)[0]
        dhr = np.sum((hi[idx, :, None, :] - rj[idx, None, :, :]) ** 2, axis=-1)
        _mark_adjacent_hydrogen_heavy_mask(dhr, adjacent[idx], residue_types_i[idx])
        has_clash[idx] = np.any(dhr <= _CLASH_DISTANCE_CUTOFF_SQUARED, axis=(1, 2))

    return [(int(i), int(j)) for i, j in pairs[has_clash]]


def find_clashes(system: System, neighbor_list: NDArray) -> list[tuple[int,int]]:
    if len(neighbor_list) == 0:
        return []

    clashes = []
    for start in range(0, len(neighbor_list), _CLASH_BATCH_SIZE):
        pairs = neighbor_list[start:start + _CLASH_BATCH_SIZE]
        clashes.extend(_find_clashes_batch(system, pairs))

    return clashes
