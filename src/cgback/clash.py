"""Fast in-process steric clash detection (atom-level cKDTree, pair-class cutoffs, exact 1-2/1-3 exclusions)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from collections.abc import Set as AbstractSet

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import cKDTree

from cgback.system import System
from cgback.topology import (
    BACKBONE_ATOM_TYPE_ENCODER,
    CROSS_PEPTIDE_HH,
    CROSS_PEPTIDE_HY,
    HEAVY_ATOM_TYPE_ENCODER,
    INTRA_BONDED_HH,
    INTRA_BONDED_HY,
    INTRA_BONDED_YY,
    RESIDUE_TYPE_ENCODER,
    TerminalCaps,
    detect_disulfide_bonds,
    is_hydrogen_hetatm_name,
    iter_cap_exclusions,
    peptide_linked_mask,
)

# Pair-class steric clash cutoffs (Angstroms)
CLASH_CUTOFF_HEAVY_HEAVY = 1.6
CLASH_CUTOFF_HEAVY_HYDROGEN = 1.2
CLASH_CUTOFF_HYDROGEN_HYDROGEN = 1.2
CLASH_CUTOFF_HETATM_HEAVY = 1.6
CLASH_CUTOFF_HETATM_HYDROGEN = 1.2

_HH_SQ = CLASH_CUTOFF_HEAVY_HEAVY**2
_HY_SQ = CLASH_CUTOFF_HEAVY_HYDROGEN**2
_YY_SQ = CLASH_CUTOFF_HYDROGEN_HYDROGEN**2
_HET_H_SQ = CLASH_CUTOFF_HETATM_HEAVY**2
_HET_Y_SQ = CLASH_CUTOFF_HETATM_HYDROGEN**2
_MAX_CUTOFF = max(
    CLASH_CUTOFF_HEAVY_HEAVY,
    CLASH_CUTOFF_HEAVY_HYDROGEN,
    CLASH_CUTOFF_HYDROGEN_HYDROGEN,
    CLASH_CUTOFF_HETATM_HEAVY,
    CLASH_CUTOFF_HETATM_HYDROGEN,
)
_CLASH_BATCH_SIZE = 4096

_CA_SLOT = BACKBONE_ATOM_TYPE_ENCODER["CA"]
_SG_SLOT = HEAVY_ATOM_TYPE_ENCODER["CYS"]["SG"]
_CYS_TYPE = RESIDUE_TYPE_ENCODER["CYS"]


def _valid_ca(
    system: System,
) -> tuple[NDArray[np.float32], NDArray[np.bool_], NDArray[np.intp]]:
    ca_all = system.heavy_coordinates[:, _CA_SLOT]
    valid_mask = np.asarray(np.isfinite(ca_all).all(axis=1), dtype=bool)
    return ca_all, valid_mask, np.flatnonzero(valid_mask)


def _normalize_dirty_indexes(
    residue_indexes: Sequence[int] | NDArray | None,
    num_residues: int,
) -> list[int] | None:
    if residue_indexes is None:
        return None
    return sorted({int(i) for i in residue_indexes if 0 <= int(i) < num_residues})


def build_clash_neighbor_list(system: System, cutoff: float = 20.0) -> NDArray[np.int32]:
    """Build sorted CA-CA residue neighbor pairs within ``cutoff`` Å using fast ndarray query_pairs."""
    if len(system) < 2:
        return np.empty((0, 2), dtype=np.int32)

    ca_all, valid_mask, valid_indices = _valid_ca(system)
    if len(valid_indices) < 2:
        return np.empty((0, 2), dtype=np.int32)

    raw_pairs = cKDTree(ca_all[valid_mask]).query_pairs(r=cutoff, output_type="ndarray")
    if len(raw_pairs) == 0:
        return np.empty((0, 2), dtype=np.int32)

    mapped = valid_indices[raw_pairs].astype(np.int32, copy=False)
    lo, hi = np.minimum(mapped[:, 0], mapped[:, 1]), np.maximum(mapped[:, 0], mapped[:, 1])
    order = np.lexsort((hi, lo))
    return np.stack((lo[order], hi[order]), axis=1)


def build_hetatm_tree(system: System) -> tuple[cKDTree, NDArray[np.float32]] | None:
    hetatm = getattr(system, "hetatm_coordinates", None)
    if hetatm is None or len(hetatm) == 0:
        return None
    valid_mask = np.isfinite(hetatm).all(axis=1)
    if not np.any(valid_mask):
        return None
    valid_coords = np.ascontiguousarray(hetatm[valid_mask], dtype=np.float32)
    return cKDTree(valid_coords), valid_coords


def _hetatm_orig_indices(system: System, num_tree_pts: int) -> NDArray[np.intp]:
    """Map compressed ``build_hetatm_tree`` indices back to original ``hetatm_coordinates`` indices."""
    hetatm = getattr(system, "hetatm_coordinates", None)
    if hetatm is not None:
        valid_idx = np.flatnonzero(np.isfinite(hetatm).all(axis=1))
        if len(valid_idx) == num_tree_pts:
            return valid_idx
        if len(hetatm) == num_tree_pts:
            return np.arange(num_tree_pts, dtype=np.intp)
    return np.arange(num_tree_pts, dtype=np.intp)


def _resolve_hetatm_tree(
    system: System,
    hetatm_tree: cKDTree | tuple[cKDTree, NDArray[np.float32]] | None,
) -> tuple[cKDTree, NDArray[np.float32]] | None:
    if hetatm_tree is None:
        built = build_hetatm_tree(system)
    elif isinstance(hetatm_tree, tuple):
        built = hetatm_tree
    else:
        built = (hetatm_tree, np.asarray(hetatm_tree.data, dtype=np.float32))
    if built is None or len(built[1]) == 0:
        return None
    return built


def _hetatm_record_to_coord_index(system: System) -> dict[int, int]:
    """Map ``system.hetatm_records`` indices to ``system.hetatm_coordinates`` indices."""
    records = system.hetatm_records
    coords = getattr(system, "hetatm_coordinates", None)
    if not records or coords is None or len(coords) == 0:
        return {}
    if len(records) == len(coords):
        return {i: i for i in range(len(records))}

    def _scan_heavy(require_finite: bool) -> tuple[dict[int, int], int]:
        mapping: dict[int, int] = {}
        c_idx = 0
        for rec_idx, rec in enumerate(records):
            if is_hydrogen_hetatm_name(rec.atom_name, rec.element):
                continue
            if require_finite and not (
                math.isfinite(rec.x) and math.isfinite(rec.y) and math.isfinite(rec.z)
            ):
                continue
            if c_idx < len(coords):
                mapping[rec_idx] = c_idx
            c_idx += 1
        return mapping, c_idx

    mapping_finite, n_finite = _scan_heavy(True)
    if n_finite == len(coords):
        return mapping_finite
    mapping_all, n_all = _scan_heavy(False)
    return mapping_all if n_all == len(coords) else mapping_finite


def _build_cap_hetatm_exclusions(
    system: System,
    terminal_caps: TerminalCaps | None = None,
) -> tuple[dict[int, dict[int, set[int]]], dict[int, dict[int, set[int]]]]:
    """Build exact 1-2/1-3 (res_idx -> {orig_het_coord_idx: {atom_slots}}) cap exclusions."""
    excl_heavy: dict[int, dict[int, set[int]]] = {}
    excl_hydro: dict[int, dict[int, set[int]]] = {}
    if not system.hetatm_records:
        return excl_heavy, excl_hydro

    rec_to_coord = _hetatm_record_to_coord_index(system)
    if not rec_to_coord:
        return excl_heavy, excl_hydro

    for r_idx, het_idx, heavy_slots, hydro_slots in iter_cap_exclusions(
        system, terminal_caps=terminal_caps
    ):
        coord_idx = rec_to_coord.get(het_idx)
        if coord_idx is None:
            continue
        if heavy_slots:
            excl_heavy.setdefault(r_idx, {}).setdefault(coord_idx, set()).update(heavy_slots)
        if hydro_slots:
            excl_hydro.setdefault(r_idx, {}).setdefault(coord_idx, set()).update(hydro_slots)

    return excl_heavy, excl_hydro


def find_unfixable_ca_hetatm_pairs(
    system: System,
    *,
    ca_tree: cKDTree | None = None,
    hetatm_tree: cKDTree | tuple[cKDTree, NDArray[np.float32]] | None = None,
    terminal_caps: TerminalCaps | None = None,
) -> set[tuple[int, int]]:
    """Return exact ``(res_i, orig_het_idx)`` pairs where fixed CA[res_i] clashes with HETATM."""
    del ca_tree
    unfixable_het: set[tuple[int, int]] = set()
    n = len(system)
    if n == 0:
        return unfixable_het

    ca_all, _, valid_indices = _valid_ca(system)
    if len(valid_indices) == 0:
        return unfixable_het

    built = _resolve_hetatm_tree(system, hetatm_tree)
    if built is None:
        return unfixable_het

    htree, hdata = built
    orig_het_map = _hetatm_orig_indices(system, len(hdata))
    excl_heavy, _ = _build_cap_hetatm_exclusions(system, terminal_caps=terminal_caps)

    ca_valid = ca_all[valid_indices]
    cands_list = htree.query_ball_point(ca_valid, r=CLASH_CUTOFF_HETATM_HEAVY + 1e-6)
    for res_i, pt, cands in zip(valid_indices.tolist(), ca_valid, cands_list, strict=True):
        if not cands:
            continue
        res_excl = excl_heavy.get(res_i)
        for c_idx in cands:
            orig_h = int(orig_het_map[c_idx])
            if res_excl is not None and _CA_SLOT in res_excl.get(orig_h, ()):
                continue
            diff = pt - hdata[c_idx]
            if float(np.sum(diff * diff)) <= _HET_H_SQ:
                unfixable_het.add((res_i, orig_h))

    return unfixable_het


def find_unfixable_ca_clashes(
    system: System,
    *,
    ca_tree: cKDTree | None = None,
    hetatm_tree: cKDTree | tuple[cKDTree, NDArray[np.float32]] | None = None,
    check_hetatm: bool = True,
    terminal_caps: TerminalCaps | None = None,
) -> set[tuple[int, int]]:
    """Detect residue pairs whose fixed CA atoms already clash (cannot be resolved by resampling)."""
    unfixable: set[tuple[int, int]] = set()
    n = len(system)
    if n == 0:
        return unfixable

    ca_all, valid_mask, valid_indices = _valid_ca(system)

    if len(valid_indices) >= 2:
        tree = ca_tree if (ca_tree is not None and valid_mask.all()) else cKDTree(ca_all[valid_mask])
        raw_pairs = tree.query_pairs(r=CLASH_CUTOFF_HEAVY_HEAVY + 1e-6, output_type="ndarray")
        if len(raw_pairs) > 0:
            ia_arr = valid_indices[raw_pairs[:, 0]]
            ib_arr = valid_indices[raw_pairs[:, 1]]
            d2_arr = np.sum((ca_all[ia_arr] - ca_all[ib_arr]) ** 2, axis=-1)
            hit = d2_arr <= _HH_SQ
            for ia, ib in zip(ia_arr[hit].tolist(), ib_arr[hit].tolist(), strict=True):
                unfixable.add((ia, ib) if ia < ib else (ib, ia))

    if check_hetatm and len(valid_indices) > 0:
        unfixable.update(
            (res_i, -1)
            for res_i, _ in find_unfixable_ca_hetatm_pairs(
                system, ca_tree=ca_tree, hetatm_tree=hetatm_tree, terminal_caps=terminal_caps
            )
        )

    return unfixable


def find_intra_clash(system: System, i: int) -> tuple[int, int] | None:
    """Scalar reference check for nonbonded intra-residue steric clashes (excluding 1-2 & 1-3)."""
    r_type = int(system.residue_types[i])
    ri, hi = system.heavy_coordinates[i], system.hydrogen_coordinates[i]
    for a, b, tbl, cutoff_sq in (
        (ri, ri, INTRA_BONDED_HH, _HH_SQ),
        (ri, hi, INTRA_BONDED_HY, _HY_SQ),
        (hi, hi, INTRA_BONDED_YY, _YY_SQ),
    ):
        d2 = np.sum((a[:, None, :] - b[None, :, :]) ** 2, axis=-1)
        d2[tbl[r_type]] = np.nan
        if bool(np.any(d2 <= cutoff_sq)):
            return i, i
    return None


def find_clash(
    system: System,
    i: int,
    j: int,
    *,
    disulfide_pairs: AbstractSet[tuple[int, int]] | None = None,
) -> tuple[int, int] | None:
    """Scalar reference clash check between residues ``i`` and ``j`` (with exact 1-2/1-3 exclusions)."""
    if i == j:
        return find_intra_clash(system, i)
    if i > j:
        i, j = j, i

    is_linked = j == i + 1 and bool(peptide_linked_mask(system)[i])
    tj = int(system.residue_types[j])
    ss_set = disulfide_pairs if disulfide_pairs is not None else set(detect_disulfide_bonds(system))
    is_disulfide = (i, j) in ss_set

    ri, rj = system.heavy_coordinates[i, :, None, :], system.heavy_coordinates[j, None, :, :]
    hi, hj = system.hydrogen_coordinates[i, :, None, :], system.hydrogen_coordinates[j, None, :, :]
    for a, b, cutoff_sq, cross_tbl, check_ss in (
        (ri, rj, _HH_SQ, CROSS_PEPTIDE_HH, True),
        (hi, hj, _YY_SQ, None, False),
        (ri, hj, _HY_SQ, CROSS_PEPTIDE_HY, False),
        (hi, rj, _HY_SQ, None, False),
    ):
        d2 = np.sum((a - b) ** 2, axis=-1)
        if is_linked and cross_tbl is not None:
            d2[cross_tbl[tj]] = np.nan
        if check_ss and is_disulfide:
            d2[_SG_SLOT, _SG_SLOT] = np.nan
        if bool(np.any(d2 <= cutoff_sq)):
            return i, j

    return None


def find_hetatm_clash(
    system: System,
    i: int,
    *,
    excluded_hetatm_pairs: AbstractSet[tuple[int, int]] | None = None,
    terminal_caps: TerminalCaps | None = None,
) -> tuple[int, int] | None:
    hetatm = getattr(system, "hetatm_coordinates", None)
    if hetatm is None or len(hetatm) == 0:
        return None
    valid_mask = np.isfinite(hetatm).all(axis=1)
    if not np.any(valid_mask):
        return None
    orig_het_indices = np.flatnonzero(valid_mask)
    het_pts = hetatm[valid_mask]

    excl_heavy, excl_hydro = _build_cap_hetatm_exclusions(system, terminal_caps=terminal_caps)
    res_excl_h = excl_heavy.get(i, {})
    res_excl_y = excl_hydro.get(i, {})

    for coords, res_excl, cutoff_sq in (
        (system.heavy_coordinates[i], res_excl_h, _HET_H_SQ),
        (system.hydrogen_coordinates[i], res_excl_y, _HET_Y_SQ),
    ):
        if np.isfinite(coords).all(axis=1).any():
            d2 = np.sum((coords[:, None, :] - het_pts[None, :, :]) ** 2, axis=-1)
            for h_pos, orig_h in enumerate(orig_het_indices.tolist()):
                if excluded_hetatm_pairs and (i, orig_h) in excluded_hetatm_pairs:
                    d2[:, h_pos] = np.nan
                elif orig_h in res_excl:
                    for slot in res_excl[orig_h]:
                        d2[slot, h_pos] = np.nan
            if bool(np.any(d2 <= cutoff_sq)):
                return int(i), -1

    return None


def _scan_hetatm_pass(
    tree: cKDTree,
    tree_data: NDArray[np.float32],
    res_arr: NDArray[np.intp],
    atom_coords: NDArray[np.float32],
    cutoff: float,
    cutoff_sq: float,
    orig_het_map: NDArray[np.intp],
    excl_slots: dict[int, dict[int, set[int]]],
    excl_het_by_res: dict[int, set[int]],
    clashing: set[int],
) -> None:
    valid = np.isfinite(atom_coords).all(axis=-1)
    if not np.any(valid):
        return
    res_grid = np.broadcast_to(res_arr[:, None], valid.shape)
    slot_grid = np.broadcast_to(
        np.arange(atom_coords.shape[1], dtype=np.intp)[None, :], valid.shape
    )
    pts = atom_coords[valid]
    pt_res = res_grid[valid]
    pt_slot = slot_grid[valid]
    cands_list = tree.query_ball_point(pts, r=cutoff + 1e-6)
    for pt, res_id, slot_id, cands in zip(pts, pt_res, pt_slot, cands_list, strict=True):
        ri = int(res_id)
        if ri in clashing or not cands:
            continue
        res_excl_slots = excl_slots.get(ri)
        res_excl_hets = excl_het_by_res.get(ri)
        if res_excl_slots is not None or res_excl_hets is not None:
            si = int(slot_id)
            cands = [
                c
                for c in cands
                if (orig_h := int(orig_het_map[c])) not in (res_excl_hets or ())
                and (res_excl_slots is None or si not in res_excl_slots.get(orig_h, ()))
            ]
            if not cands:
                continue
        diff = pt - tree_data[cands]
        if bool(np.any(np.sum(diff * diff, axis=-1) <= cutoff_sq)):
            clashing.add(ri)


def find_hetatm_clashes(
    system: System,
    residue_indexes: Sequence[int] | NDArray | None = None,
    hetatm_tree: cKDTree | tuple[cKDTree, NDArray[np.float32]] | None = None,
    *,
    excluded_hetatm_pairs: AbstractSet[tuple[int, int]] | None = None,
    terminal_caps: TerminalCaps | None = None,
    orig_het_map: NDArray[np.intp] | None = None,
    cap_exclusions: tuple[dict[int, dict[int, set[int]]], dict[int, dict[int, set[int]]]] | None = None,
) -> list[int]:
    num_residues = len(system)
    if num_residues == 0:
        return []

    built = _resolve_hetatm_tree(system, hetatm_tree)
    if built is None:
        return []
    tree, tree_data = built

    dirty = _normalize_dirty_indexes(residue_indexes, num_residues)
    target_arr: NDArray[np.intp]
    if dirty is None:
        target_arr = np.arange(num_residues, dtype=np.intp)
    elif not dirty:
        return []
    else:
        target_arr = np.asarray(dirty, dtype=np.intp)

    het_map = orig_het_map if orig_het_map is not None else _hetatm_orig_indices(system, len(tree_data))
    excl_heavy, excl_hydro = (
        cap_exclusions
        if cap_exclusions is not None
        else _build_cap_hetatm_exclusions(system, terminal_caps=terminal_caps)
    )
    excl_het_by_res: dict[int, set[int]] = {}
    if excluded_hetatm_pairs:
        for r_i, h_i in excluded_hetatm_pairs:
            excl_het_by_res.setdefault(int(r_i), set()).add(int(h_i))

    clashing: set[int] = set()
    for coords_src, cutoff, cutoff_sq, excl_slots in (
        (system.heavy_coordinates, CLASH_CUTOFF_HETATM_HEAVY, _HET_H_SQ, excl_heavy),
        (system.hydrogen_coordinates, CLASH_CUTOFF_HETATM_HYDROGEN, _HET_Y_SQ, excl_hydro),
    ):
        rem = (
            target_arr
            if not clashing
            else np.asarray([int(r) for r in target_arr if int(r) not in clashing], dtype=np.intp)
        )
        if len(rem) == 0:
            break
        _scan_hetatm_pass(
            tree, tree_data, rem, coords_src[rem], cutoff, cutoff_sq,
            het_map, excl_slots, excl_het_by_res, clashing,
        )

    return sorted(clashing)


def _lookup_pair_exclusions(
    rt: NDArray[np.uint8],
    sa: NDArray[np.int16],
    sb: NDArray[np.int16],
    ha: NDArray[np.bool_],
    hb: NDArray[np.bool_],
    hh_tbl: NDArray[np.bool_],
    hy_tbl: NDArray[np.bool_],
    yy_tbl: NDArray[np.bool_] | None = None,
) -> NDArray[np.bool_]:
    ex = np.zeros(len(rt), dtype=bool)
    cases: list[tuple[NDArray[np.bool_], NDArray[np.bool_], NDArray[np.int16], NDArray[np.int16]]] = [
        ((~ha) & (~hb), hh_tbl, sa, sb),
        ((~ha) & hb, hy_tbl, sa, sb),
    ]
    if yy_tbl is not None:
        cases.extend(((ha & (~hb), hy_tbl, sb, sa), (ha & hb, yy_tbl, sa, sb)))
    for mask, tbl, s1, s2 in cases:
        if np.any(mask):
            ex[mask] = tbl[rt[mask], s1[mask], s2[mask]]
    return ex


def _find_clashes_atom_kdtree(
    system: System,
    disulfide_pairs: AbstractSet[tuple[int, int]],
) -> list[tuple[int, int]]:
    """Ultra-fast O(N log N) atom-level cKDTree clash scan for full systems (50k+ scaling)."""
    if len(system) == 0:
        return []

    res_h, slot_h = np.nonzero(np.isfinite(system.heavy_coordinates).all(axis=-1))
    res_y, slot_y = np.nonzero(np.isfinite(system.hydrogen_coordinates).all(axis=-1))
    pts_h, pts_y = system.heavy_coordinates[res_h, slot_h], system.hydrogen_coordinates[res_y, slot_y]
    n_h, n_y = len(pts_h), len(pts_y)
    if n_h + n_y < 2:
        return []

    all_pts = np.concatenate((pts_h, pts_y), axis=0)
    atom_res = np.concatenate((res_h, res_y), axis=0).astype(np.int32)
    atom_slot = np.concatenate((slot_h, slot_y), axis=0).astype(np.int16)
    atom_is_h = np.zeros(n_h + n_y, dtype=bool)
    atom_is_h[n_h:] = True

    pairs = cKDTree(all_pts, compact_nodes=False, balanced_tree=False).query_pairs(
        r=_MAX_CUTOFF + 1e-6, output_type="ndarray"
    )
    if len(pairs) == 0:
        return []

    a, b = pairs[:, 0], pairs[:, 1]
    d2 = np.sum((all_pts[a] - all_pts[b]) ** 2, axis=-1)
    is_ha, is_hb = atom_is_h[a], atom_is_h[b]
    thresh = np.where(is_ha & is_hb, _YY_SQ, np.where(is_ha | is_hb, _HY_SQ, _HH_SQ))
    close_mask = d2 <= thresh
    if not np.any(close_mask):
        return []

    a, b = a[close_mask], b[close_mask]
    ra, rb = atom_res[a], atom_res[b]
    sa, sb = atom_slot[a], atom_slot[b]
    ha, hb = atom_is_h[a], atom_is_h[b]

    # Canonicalize ordering so ra <= rb
    swap = ra > rb
    if np.any(swap):
        ra, rb = np.where(swap, rb, ra), np.where(swap, ra, rb)
        sa, sb = np.where(swap, sb, sa), np.where(swap, sa, sb)
        ha, hb = np.where(swap, hb, ha), np.where(swap, ha, hb)

    res_types = system.residue_types
    same = ra == rb
    excluded = np.zeros(len(ra), dtype=bool)
    if np.any(same):
        s_idx = np.flatnonzero(same)
        excluded[s_idx] = _lookup_pair_exclusions(
            res_types[ra[s_idx]],
            sa[s_idx],
            sb[s_idx],
            ha[s_idx],
            hb[s_idx],
            INTRA_BONDED_HH,
            INTRA_BONDED_HY,
            INTRA_BONDED_YY,
        )

    adj = (~same) & (rb == ra + 1)
    if np.any(adj):
        linked_mask = peptide_linked_mask(system)
        a_idx = np.flatnonzero(adj)
        a_idx = a_idx[linked_mask[ra[a_idx]]]
        if len(a_idx) > 0:
            excluded[a_idx] = _lookup_pair_exclusions(
                res_types[rb[a_idx]],
                sa[a_idx],
                sb[a_idx],
                ha[a_idx],
                hb[a_idx],
                CROSS_PEPTIDE_HH,
                CROSS_PEPTIDE_HY,
            )

    keep = ~excluded
    if disulfide_pairs and np.any(keep):
        sg_idx = np.flatnonzero(keep & (~ha) & (~hb) & (sa == _SG_SLOT) & (sb == _SG_SLOT))
        for k in sg_idx.tolist():
            if (int(ra[k]), int(rb[k])) in disulfide_pairs:
                keep[k] = False

    if not np.any(keep):
        return []
    return sorted(set(zip(ra[keep].tolist(), rb[keep].tolist(), strict=True)))


def _pairwise_sqdist_3d(a: NDArray[np.float32], b: NDArray[np.float32]) -> NDArray[np.float32]:
    """Compute (P, A, B) squared Euclidean distances without allocating (P, A, B, 3) temporaries."""
    dx = a[:, :, None, 0] - b[:, None, :, 0]
    d2 = dx * dx
    dy = a[:, :, None, 1] - b[:, None, :, 1]
    d2 += dy * dy
    dz = a[:, :, None, 2] - b[:, None, :, 2]
    d2 += dz * dz
    return d2


def _find_intra_clashes_batch(
    system: System,
    residue_indexes: Sequence[int] | NDArray[np.intp],
) -> list[tuple[int, int]]:
    """Vectorized intra-residue clash check matching scalar ``find_intra_clash``."""
    idxs = np.asarray(residue_indexes, dtype=np.intp)
    if len(idxs) == 0:
        return []
    heavy, hydro = system.heavy_coordinates, system.hydrogen_coordinates
    rt = system.residue_types[idxs]
    bad = np.zeros(len(idxs), dtype=bool)
    for coords_a, coords_b, intra_tbl, cutoff_sq in (
        (heavy, heavy, INTRA_BONDED_HH, _HH_SQ),
        (heavy, hydro, INTRA_BONDED_HY, _HY_SQ),
        (hydro, hydro, INTRA_BONDED_YY, _YY_SQ),
    ):
        sub = np.flatnonzero(~bad)
        if len(sub) == 0:
            break
        s_idx = idxs[sub]
        d2 = _pairwise_sqdist_3d(coords_a[s_idx], coords_b[s_idx])
        d2[intra_tbl[rt[sub]]] = np.nan
        bad[sub] = np.any(d2 <= cutoff_sq, axis=(1, 2))
    return [(int(x), int(x)) for x in idxs[bad].tolist()]


def _find_clashes_batch(
    system: System,
    pairs: NDArray[np.int32],
    disulfide_pairs: AbstractSet[tuple[int, int]],
) -> list[tuple[int, int]]:
    """Vectorized pair-batch clash check matching scalar ``find_clash``."""
    if len(pairs) == 0:
        return []

    i = np.minimum(pairs[:, 0], pairs[:, 1])
    j = np.maximum(pairs[:, 0], pairs[:, 1])
    linked = j == i + 1
    if np.any(linked):
        linked[linked] = peptide_linked_mask(system)[i[linked]]

    res_types = system.residue_types
    res_types_j = res_types[j]
    heavy, hydro = system.heavy_coordinates, system.hydrogen_coordinates
    has_clash = np.zeros(len(pairs), dtype=bool)

    for coords_a, idx_a, coords_b, idx_b, cutoff_sq, cross_tbl, check_ss in (
        (heavy, i, heavy, j, _HH_SQ, CROSS_PEPTIDE_HH, True),
        (hydro, i, hydro, j, _YY_SQ, None, False),
        (heavy, i, hydro, j, _HY_SQ, CROSS_PEPTIDE_HY, False),
        (hydro, i, heavy, j, _HY_SQ, None, False),
    ):
        idx = np.flatnonzero(~has_clash)
        if len(idx) == 0:
            break
        d2 = _pairwise_sqdist_3d(coords_a[idx_a[idx]], coords_b[idx_b[idx]])
        if cross_tbl is not None:
            sl = np.flatnonzero(linked[idx])
            if len(sl) > 0:
                d2[sl] = np.where(cross_tbl[res_types_j[idx[sl]]], np.nan, d2[sl])
        if check_ss and disulfide_pairs:
            cys_idx = np.flatnonzero(
                (res_types[i[idx]] == _CYS_TYPE) & (res_types_j[idx] == _CYS_TYPE)
            )
            for k in cys_idx.tolist():
                if (int(i[idx[k]]), int(j[idx[k]])) in disulfide_pairs:
                    d2[k, _SG_SLOT, _SG_SLOT] = np.nan
        has_clash[idx] = np.any(d2 <= cutoff_sq, axis=(1, 2))

    return [(int(a), int(b)) for a, b in zip(i[has_clash].tolist(), j[has_clash].tolist(), strict=True)]


def _run_clashes_batches(
    system: System,
    pairs_arr: NDArray[np.int32],
    ss_set: AbstractSet[tuple[int, int]],
) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for start in range(0, len(pairs_arr), _CLASH_BATCH_SIZE):
        out.extend(_find_clashes_batch(system, pairs_arr[start : start + _CLASH_BATCH_SIZE], ss_set))
    return out


def _compute_max_ca_radius_for(
    system: System,
    idxs: NDArray[np.intp] | slice,
) -> NDArray[np.float32]:
    ca_exp = system.heavy_coordinates[idxs, _CA_SLOT : _CA_SLOT + 1, :]
    max_d2 = np.zeros(len(ca_exp), dtype=np.float32)
    for coords in (system.heavy_coordinates[idxs], system.hydrogen_coordinates[idxs]):
        d2 = np.sum((coords - ca_exp) ** 2, axis=-1)
        max_d2 = np.maximum(max_d2, np.max(np.where(np.isfinite(d2), d2, 0.0), axis=1))
    return np.sqrt(max_d2).astype(np.float32, copy=False)


def _per_residue_max_ca_radius(system: System) -> NDArray[np.float32]:
    return _compute_max_ca_radius_for(system, slice(None))


def update_residue_max_ca_radius(
    system: System,
    res_max_r: NDArray[np.float32],
    residue_indexes: Sequence[int] | NDArray,
) -> None:
    """Incrementally refresh per-residue max CA-to-atom radii for ``residue_indexes`` in place."""
    n = len(system)
    if n == 0:
        return
    idxs = np.asarray(
        [int(i) for i in residue_indexes if 0 <= int(i) < n], dtype=np.intp
    )
    if len(idxs) == 0:
        return
    res_max_r[idxs] = _compute_max_ca_radius_for(system, idxs)


def _aabb_overlap_3d(
    lo_a: NDArray[np.float32],
    hi_a: NDArray[np.float32],
    lo_b: NDArray[np.float32],
    hi_b: NDArray[np.float32],
    pad: np.float32,
) -> NDArray[np.bool_]:
    return np.asarray(np.all((lo_a - pad <= hi_b) & (hi_a + pad >= lo_b), axis=-1), dtype=bool)


def _query_ca_tree_pairs(
    tree: cKDTree,
    ca_all: NDArray[np.float32],
    valid_dirty: list[int],
    radii: NDArray[np.float32],
    global_max_r: float,
    index_map: NDArray[np.intp] | None = None,
) -> set[tuple[int, int]]:
    pairs: set[tuple[int, int]] = set()
    if not valid_dirty:
        return pairs
    query_r = float(np.max(radii[valid_dirty])) + global_max_r + _MAX_CUTOFF + 1e-3
    for d_idx, nbrs in zip(
        valid_dirty, tree.query_ball_point(ca_all[valid_dirty], r=query_r), strict=True
    ):
        for n_idx in nbrs:
            ni = int(index_map[n_idx]) if index_map is not None else int(n_idx)
            if ni != d_idx:
                pairs.add((d_idx, ni) if d_idx < ni else (ni, d_idx))
    return pairs


def find_clashes(
    system: System,
    neighbor_list: NDArray[np.int32] | None = None,
    check_hetatm: bool = True,
    residue_indexes: Sequence[int] | NDArray | None = None,
    hetatm_tree: cKDTree | tuple[cKDTree, NDArray[np.float32]] | None = None,
    *,
    ca_tree: cKDTree | None = None,
    disulfide_pairs: AbstractSet[tuple[int, int]] | None = None,
    check_intra: bool = True,
    excluded_hetatm_pairs: AbstractSet[tuple[int, int]] | None = None,
    terminal_caps: TerminalCaps | None = None,
    res_max_r: NDArray[np.float32] | None = None,
    residue_aabbs: tuple[NDArray[np.float32], NDArray[np.float32]] | None = None,
    orig_het_map: NDArray[np.intp] | None = None,
    cap_exclusions: tuple[dict[int, dict[int, set[int]]], dict[int, dict[int, set[int]]]] | None = None,
) -> list[tuple[int, int]]:
    num_residues = len(system)
    if num_residues == 0:
        return []

    ss_set = disulfide_pairs if disulfide_pairs is not None else set(detect_disulfide_bonds(system))

    dirty_list = _normalize_dirty_indexes(residue_indexes, num_residues)
    if dirty_list is not None and not dirty_list:
        return []

    clashes: list[tuple[int, int]] = []
    pad = np.float32(_MAX_CUTOFF + 1e-3)

    if dirty_list is None:
        if neighbor_list is None:
            # Fast O(N log N) atom-level cKDTree path (includes intra-residue clashes)
            atom_clashes = _find_clashes_atom_kdtree(system, ss_set)
            clashes.extend(atom_clashes if check_intra else (p for p in atom_clashes if p[0] != p[1]))
        else:
            if len(neighbor_list) > 0:
                clashes.extend(_run_clashes_batches(system, neighbor_list, ss_set))
            if check_intra:
                clashes.extend(_find_intra_clashes_batch(system, np.arange(num_residues, dtype=np.intp)))
    else:
        if (
            residue_aabbs is not None
            and neighbor_list is None
            and len(dirty_list) * num_residues <= 2_000_000
        ):
            # Ultra-fast exact AABB overlap culling when per-residue AABBs are provided
            res_min, res_max = residue_aabbs
            d_arr = np.asarray(dirty_list, dtype=np.int32)
            ov = _aabb_overlap_3d(
                res_min[d_arr][:, None, :],
                res_max[d_arr][:, None, :],
                res_min[None, :, :],
                res_max[None, :, :],
                pad,
            )
            di_pos, j_idx = np.nonzero(ov)
            if len(di_pos) > 0:
                i_idx = d_arr[di_pos]
                dirty_mask_arr = np.zeros(num_residues, dtype=bool)
                dirty_mask_arr[d_arr] = True
                keep_pair = (i_idx != j_idx) & ((~dirty_mask_arr[j_idx]) | (i_idx < j_idx))
                if np.any(keep_pair):
                    ia, jb = i_idx[keep_pair], j_idx[keep_pair]
                    pairs_arr = np.stack(
                        (np.minimum(ia, jb), np.maximum(ia, jb)), axis=1
                    ).astype(np.int32, copy=False)
                    clashes.extend(_run_clashes_batches(system, pairs_arr, ss_set))
        else:
            # Incremental O(deg * |dirty|) check using ca_tree + per-pair bounding-sphere culling
            pairs_set: set[tuple[int, int]] = set()
            nan_ca_pairs_set: set[tuple[int, int]] = set()
            ca_all = system.heavy_coordinates[:, _CA_SLOT]
            radii: NDArray[np.float32] | None = None

            if ca_tree is not None:
                valid_dirty = [idx for idx in dirty_list if np.isfinite(ca_all[idx]).all()]
                if valid_dirty:
                    radii = res_max_r if res_max_r is not None else _per_residue_max_ca_radius(system)
                    pairs_set = _query_ca_tree_pairs(
                        ca_tree, ca_all, valid_dirty, radii, float(np.max(radii))
                    )
            elif neighbor_list is not None and len(neighbor_list) > 0:
                dirty_mask = np.zeros(num_residues, dtype=bool)
                dirty_mask[dirty_list] = True
                sub_pairs = neighbor_list[
                    dirty_mask[neighbor_list[:, 0]] | dirty_mask[neighbor_list[:, 1]]
                ]
                for a, b in sub_pairs.tolist():
                    pairs_set.add((a, b) if a < b else (b, a))
            else:
                # Build local CA tree on the fly, and include any CA=NaN residues that still carry finite atoms
                valid_mask = np.asarray(np.isfinite(ca_all).all(axis=1), dtype=bool)
                valid_indices = np.flatnonzero(valid_mask)
                if len(valid_indices) >= 2:
                    valid_dirty = [idx for idx in dirty_list if valid_mask[idx]]
                    if valid_dirty:
                        radii = (
                            res_max_r if res_max_r is not None else _per_residue_max_ca_radius(system)
                        )
                        pairs_set = _query_ca_tree_pairs(
                            cKDTree(ca_all[valid_mask]),
                            ca_all,
                            valid_dirty,
                            radii,
                            float(np.max(radii[valid_indices])),
                            index_map=valid_indices,
                        )

                has_finite_atoms = np.asarray(
                    np.isfinite(system.heavy_coordinates).all(axis=-1).any(axis=-1)
                    | np.isfinite(system.hydrogen_coordinates).all(axis=-1).any(axis=-1),
                    dtype=bool,
                )
                nan_ca_finite = [
                    k for k in np.flatnonzero(~valid_mask).tolist() if has_finite_atoms[k]
                ]
                if nan_ca_finite:
                    all_finite_residues = np.flatnonzero(has_finite_atoms).tolist()
                    for d_idx in dirty_list:
                        targets = (
                            nan_ca_finite
                            if valid_mask[d_idx]
                            else (all_finite_residues if has_finite_atoms[d_idx] else ())
                        )
                        for k in targets:
                            if k != d_idx:
                                nan_ca_pairs_set.add((d_idx, k) if d_idx < k else (k, d_idx))

            if pairs_set:
                pairs_arr = np.asarray(sorted(pairs_set), dtype=np.int32)
                p0, p1 = pairs_arr[:, 0], pairs_arr[:, 1]
                if residue_aabbs is not None:
                    res_min, res_max = residue_aabbs
                    pairs_arr = pairs_arr[
                        _aabb_overlap_3d(res_min[p0], res_max[p0], res_min[p1], res_max[p1], pad)
                    ]
                elif radii is not None:
                    ca_d2 = np.sum((ca_all[p0] - ca_all[p1]) ** 2, axis=-1)
                    max_d = radii[p0] + radii[p1] + pad
                    pairs_arr = pairs_arr[ca_d2 <= max_d * max_d]
                if len(pairs_arr) > 0:
                    clashes.extend(_run_clashes_batches(system, pairs_arr, ss_set))

            if nan_ca_pairs_set:
                clashes.extend(
                    _run_clashes_batches(
                        system, np.asarray(sorted(nan_ca_pairs_set), dtype=np.int32), ss_set
                    )
                )

        if check_intra:
            clashes.extend(_find_intra_clashes_batch(system, dirty_list))

    if check_hetatm:
        clashes.extend(
            (res_idx, -1)
            for res_idx in find_hetatm_clashes(
                system, residue_indexes=dirty_list, hetatm_tree=hetatm_tree,
                excluded_hetatm_pairs=excluded_hetatm_pairs, terminal_caps=terminal_caps,
                orig_het_map=orig_het_map, cap_exclusions=cap_exclusions,
            )
        )

    return sorted(set(clashes), key=lambda p: (p[1] < 0, p[0], p[1]))


def update_clashes(
    system: System,
    neighbor_list: NDArray[np.int32] | None,
    previous_clashes: list[tuple[int, int]],
    dirty_indexes: Sequence[int] | NDArray,
    check_hetatm: bool = True,
    hetatm_tree: cKDTree | tuple[cKDTree, NDArray[np.float32]] | None = None,
    *,
    ca_tree: cKDTree | None = None,
    disulfide_pairs: AbstractSet[tuple[int, int]] | None = None,
    check_intra: bool = True,
    excluded_hetatm_pairs: AbstractSet[tuple[int, int]] | None = None,
    terminal_caps: TerminalCaps | None = None,
    res_max_r: NDArray[np.float32] | None = None,
    residue_aabbs: tuple[NDArray[np.float32], NDArray[np.float32]] | None = None,
    orig_het_map: NDArray[np.intp] | None = None,
    cap_exclusions: tuple[dict[int, dict[int, set[int]]], dict[int, dict[int, set[int]]]] | None = None,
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
        system, neighbor_list, check_hetatm=check_hetatm, residue_indexes=sorted(dirty_set),
        hetatm_tree=hetatm_tree, ca_tree=ca_tree, disulfide_pairs=disulfide_pairs,
        check_intra=check_intra, excluded_hetatm_pairs=excluded_hetatm_pairs,
        terminal_caps=terminal_caps, res_max_r=res_max_r, residue_aabbs=residue_aabbs,
        orig_het_map=orig_het_map, cap_exclusions=cap_exclusions,
    )
    return sorted(set(kept + rechecked), key=lambda p: (p[1] < 0, p[0], p[1]))
