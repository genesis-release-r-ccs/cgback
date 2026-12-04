from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import KDTree

from cgback.system import System
from cgback.topology import (
    BACKBONE_ATOM_TYPE_ENCODER,
    BACKBONE_HYDROGEN_COUNT,
    RESIDUE_TYPE_ENCODER,
)

_CLASH_DISTANCE_CUTOFF = 1.2
_CLASH_DISTANCE_CUTOFF_SQUARED = _CLASH_DISTANCE_CUTOFF * _CLASH_DISTANCE_CUTOFF
_CLASH_BATCH_SIZE = 4096

_CA_SLOT = BACKBONE_ATOM_TYPE_ENCODER["CA"]
_NUM_BACKBONE_HEAVY = len(BACKBONE_ATOM_TYPE_ENCODER)
_GLY_TYPE = RESIDUE_TYPE_ENCODER["GLY"]
_PRO_TYPE = RESIDUE_TYPE_ENCODER["PRO"]
_PRO_H_COUNT = BACKBONE_HYDROGEN_COUNT["PRO"]
_OTHER_H_COUNT = BACKBONE_HYDROGEN_COUNT["ALA"]


def build_clash_neighbor_list(system: System, cutoff: float = 20.0) -> NDArray:
    if len(system) < 2:
        return np.empty((0, 2), dtype=np.int32)

    ca_all = system.heavy_coordinates[:, _CA_SLOT]
    valid_mask = np.isfinite(ca_all).all(axis=1)
    valid_indices = np.flatnonzero(valid_mask)
    if len(valid_indices) < 2:
        return np.empty((0, 2), dtype=np.int32)

    tree = KDTree(ca_all[valid_mask])
    raw_pairs = tree.query_pairs(r=cutoff)
    if not raw_pairs:
        return np.empty((0, 2), dtype=np.int32)

    pairs: list[tuple[int, int]] = []
    for a, b in raw_pairs:
        ia = int(valid_indices[a])
        ib = int(valid_indices[b])
        if ia > ib:
            ia, ib = ib, ia
        pairs.append((ia, ib))
    pairs.sort()
    return np.array(pairs, dtype=np.int32)


def build_hetatm_tree(system: System) -> tuple[KDTree, NDArray] | None:
    hetatm = getattr(system, "hetatm_coordinates", None)
    if hetatm is None or len(hetatm) == 0:
        return None
    valid_mask = np.isfinite(hetatm).all(axis=1)
    if not np.any(valid_mask):
        return None
    valid_coords = np.asarray(hetatm[valid_mask], dtype=np.float32)
    return KDTree(valid_coords), valid_coords


def _has_clash(distance_squared: NDArray) -> bool:
    # NaN comparisons are False, matching the previous nan_to_num(..., inf) logic.
    return bool(np.any(distance_squared <= _CLASH_DISTANCE_CUTOFF_SQUARED))


def find_clash(system: System, i: int, j: int) -> tuple[int, int] | None:
    is_adjacent = (abs(i - j) == 1) and (system.chain_ids[i] == system.chain_ids[j])

    ri = system.heavy_coordinates[i, :, None, :]
    rj = system.heavy_coordinates[j, None, :, :]
    dr = np.sum((ri - rj) ** 2, axis=-1)
    if is_adjacent:
        dr[:_NUM_BACKBONE_HEAVY, :] = np.nan
        dr[:, :_NUM_BACKBONE_HEAVY] = np.nan
    if _has_clash(dr):
        return i, j

    hi = system.hydrogen_coordinates[i, :, None, :]
    hj = system.hydrogen_coordinates[j, None, :, :]
    dh = np.sum((hi - hj) ** 2, axis=-1)
    if is_adjacent:
        if system.residue_types[i] == _GLY_TYPE:
            dh[:, :] = np.nan
        elif system.residue_types[i] == _PRO_TYPE:
            dh[:_PRO_H_COUNT, :] = np.nan
        else:
            dh[:_OTHER_H_COUNT, :] = np.nan
        if system.residue_types[j] == _GLY_TYPE:
            dh[:, :] = np.nan
        elif system.residue_types[j] == _PRO_TYPE:
            dh[:, :_PRO_H_COUNT] = np.nan
        else:
            dh[:, :_OTHER_H_COUNT] = np.nan
    if _has_clash(dh):
        return i, j

    drh = np.sum((ri - hj) ** 2, axis=-1)
    if is_adjacent:
        drh[:_NUM_BACKBONE_HEAVY, :] = np.nan
        if system.residue_types[j] == _GLY_TYPE:
            drh[:, :] = np.nan
        elif system.residue_types[j] == _PRO_TYPE:
            drh[:, :_PRO_H_COUNT] = np.nan
        else:
            drh[:, :_OTHER_H_COUNT] = np.nan
    if _has_clash(drh):
        return i, j

    dhr = np.sum((hi - rj) ** 2, axis=-1)
    if is_adjacent:
        if system.residue_types[i] == _GLY_TYPE:
            dhr[:, :] = np.nan
        elif system.residue_types[i] == _PRO_TYPE:
            dhr[:_PRO_H_COUNT, :] = np.nan
        else:
            dhr[:_OTHER_H_COUNT, :] = np.nan
        dhr[:, :_NUM_BACKBONE_HEAVY] = np.nan
    if _has_clash(dhr):
        return i, j

    return None


def find_hetatm_clash(system: System, i: int) -> tuple[int, int] | None:
    hetatm = getattr(system, "hetatm_coordinates", None)
    if hetatm is None or len(hetatm) == 0:
        return None
    valid_mask = np.isfinite(hetatm).all(axis=1)
    if not np.any(valid_mask):
        return None
    het_pts = hetatm[valid_mask]

    ri = system.heavy_coordinates[i]
    hi = system.hydrogen_coordinates[i]
    res_pts = np.concatenate([ri, hi], axis=0)
    res_pts = res_pts[np.isfinite(res_pts).all(axis=1)]
    if len(res_pts) == 0:
        return None

    dist_sq = np.sum((res_pts[:, None, :] - het_pts[None, :, :]) ** 2, axis=-1)
    if _has_clash(dist_sq):
        return int(i), -1
    return None


def find_hetatm_clashes(
    system: System,
    residue_indexes: Sequence[int] | NDArray | None = None,
    hetatm_tree: KDTree | tuple[KDTree, NDArray] | None = None,
) -> list[int]:
    num_residues = len(system)
    if num_residues == 0:
        return []

    if hetatm_tree is None:
        built = build_hetatm_tree(system)
        if built is None:
            return []
        tree, tree_data = built
    elif isinstance(hetatm_tree, tuple):
        tree, tree_data = hetatm_tree
    else:
        tree = hetatm_tree
        tree_data = np.asarray(tree.data)

    if len(tree_data) == 0:
        return []

    if residue_indexes is None:
        target_arr = np.arange(num_residues, dtype=np.intp)
    else:
        target_list = sorted({int(i) for i in residue_indexes if 0 <= int(i) < num_residues})
        if not target_list:
            return []
        target_arr = np.asarray(target_list, dtype=np.intp)

    heavy_sub = system.heavy_coordinates[target_arr]
    h_sub = system.hydrogen_coordinates[target_arr]
    all_pts = np.concatenate([heavy_sub, h_sub], axis=1)
    valid_pts_mask = np.isfinite(all_pts).all(axis=-1)
    if not np.any(valid_pts_mask):
        return []

    res_idx_grid = np.broadcast_to(target_arr[:, None], valid_pts_mask.shape)
    pts = all_pts[valid_pts_mask]
    pt_res = res_idx_grid[valid_pts_mask]

    cands_list = tree.query_ball_point(pts, r=_CLASH_DISTANCE_CUTOFF + 1e-6)
    clashing: set[int] = set()
    for pt, res_id, cands in zip(pts, pt_res, cands_list):
        if int(res_id) in clashing or not cands:
            continue
        diff = pt - tree_data[cands]
        if np.any(np.sum(diff * diff, axis=-1) <= _CLASH_DISTANCE_CUTOFF_SQUARED):
            clashing.add(int(res_id))

    return sorted(clashing)


def _mark_adjacent_heavy_heavy_mask(distance_squared: NDArray, adjacent: NDArray) -> None:
    if np.any(adjacent):
        distance_squared[adjacent, :_NUM_BACKBONE_HEAVY, :] = np.nan
        distance_squared[adjacent, :, :_NUM_BACKBONE_HEAVY] = np.nan


def _mark_adjacent_hydrogen_mask(
    distance_squared: NDArray,
    adjacent: NDArray,
    residue_types_i: NDArray,
    residue_types_j: NDArray,
) -> None:
    if not np.any(adjacent):
        return

    i_gly = adjacent & (residue_types_i == _GLY_TYPE)
    i_pro = adjacent & (residue_types_i == _PRO_TYPE)
    i_other = adjacent & ~(i_gly | i_pro)
    distance_squared[i_gly, :, :] = np.nan
    distance_squared[i_pro, :_PRO_H_COUNT, :] = np.nan
    distance_squared[i_other, :_OTHER_H_COUNT, :] = np.nan

    j_gly = adjacent & (residue_types_j == _GLY_TYPE)
    j_pro = adjacent & (residue_types_j == _PRO_TYPE)
    j_other = adjacent & ~(j_gly | j_pro)
    distance_squared[j_gly, :, :] = np.nan
    distance_squared[j_pro, :, :_PRO_H_COUNT] = np.nan
    distance_squared[j_other, :, :_OTHER_H_COUNT] = np.nan


def _mark_adjacent_heavy_hydrogen_mask(
    distance_squared: NDArray,
    adjacent: NDArray,
    residue_types_j: NDArray,
) -> None:
    if not np.any(adjacent):
        return

    distance_squared[adjacent, :_NUM_BACKBONE_HEAVY, :] = np.nan
    j_gly = adjacent & (residue_types_j == _GLY_TYPE)
    j_pro = adjacent & (residue_types_j == _PRO_TYPE)
    j_other = adjacent & ~(j_gly | j_pro)
    distance_squared[j_gly, :, :] = np.nan
    distance_squared[j_pro, :, :_PRO_H_COUNT] = np.nan
    distance_squared[j_other, :, :_OTHER_H_COUNT] = np.nan


def _mark_adjacent_hydrogen_heavy_mask(
    distance_squared: NDArray,
    adjacent: NDArray,
    residue_types_i: NDArray,
) -> None:
    if not np.any(adjacent):
        return

    i_gly = adjacent & (residue_types_i == _GLY_TYPE)
    i_pro = adjacent & (residue_types_i == _PRO_TYPE)
    i_other = adjacent & ~(i_gly | i_pro)
    distance_squared[i_gly, :, :] = np.nan
    distance_squared[i_pro, :_PRO_H_COUNT, :] = np.nan
    distance_squared[i_other, :_OTHER_H_COUNT, :] = np.nan
    distance_squared[adjacent, :, :_NUM_BACKBONE_HEAVY] = np.nan


def _find_clashes_batch(system: System, pairs: NDArray) -> list[tuple[int, int]]:
    if len(pairs) == 0:
        return []

    i = pairs[:, 0]
    j = pairs[:, 1]
    adjacent = (np.abs(i - j) == 1) & (system.chain_ids[i] == system.chain_ids[j])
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

    return [(int(a), int(b)) for a, b in pairs[has_clash]]


def find_clashes(
    system: System,
    neighbor_list: NDArray,
    check_hetatm: bool = True,
    residue_indexes: Sequence[int] | NDArray | None = None,
    hetatm_tree: KDTree | tuple[KDTree, NDArray] | None = None,
) -> list[tuple[int, int]]:
    num_residues = len(system)
    if num_residues == 0:
        return []

    dirty_list: list[int] | None = None
    if residue_indexes is not None:
        dirty_list = sorted({int(i) for i in residue_indexes if 0 <= int(i) < num_residues})
        if not dirty_list:
            return []

    clashes: list[tuple[int, int]] = []
    if len(neighbor_list) > 0:
        if dirty_list is None:
            pairs_to_check = neighbor_list
        else:
            dirty_mask = np.zeros(num_residues, dtype=bool)
            dirty_mask[dirty_list] = True
            pair_mask = dirty_mask[neighbor_list[:, 0]] | dirty_mask[neighbor_list[:, 1]]
            pairs_to_check = neighbor_list[pair_mask]

        for start in range(0, len(pairs_to_check), _CLASH_BATCH_SIZE):
            pairs = pairs_to_check[start : start + _CLASH_BATCH_SIZE]
            clashes.extend(_find_clashes_batch(system, pairs))

    if check_hetatm:
        for res_idx in find_hetatm_clashes(
            system, residue_indexes=dirty_list, hetatm_tree=hetatm_tree
        ):
            clashes.append((res_idx, -1))

    return clashes


def update_clashes(
    system: System,
    neighbor_list: NDArray,
    previous_clashes: list[tuple[int, int]],
    dirty_indexes: Sequence[int] | NDArray,
    check_hetatm: bool = True,
    hetatm_tree: KDTree | tuple[KDTree, NDArray] | None = None,
) -> list[tuple[int, int]]:
    num_residues = len(system)
    dirty_set = {int(i) for i in dirty_indexes if 0 <= int(i) < num_residues}
    if not dirty_set:
        return list(previous_clashes)

    kept = [
        (i, j)
        for (i, j) in previous_clashes
        if i not in dirty_set and (j < 0 or j not in dirty_set)
    ]
    rechecked = find_clashes(
        system,
        neighbor_list,
        check_hetatm=check_hetatm,
        residue_indexes=sorted(dirty_set),
        hetatm_tree=hetatm_tree,
    )
    return sorted(kept + rechecked, key=lambda p: (p[1] < 0, p[0], p[1]))
