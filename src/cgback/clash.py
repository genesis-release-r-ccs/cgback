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
    LOC_TYPE_ENCODER,
    RESIDUE_TYPE_DECODER,
    TerminalCaps,
    detect_disulfide_bonds,
    detect_terminal_caps,
    is_hydrogen_hetatm_name,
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

_N_SLOT = BACKBONE_ATOM_TYPE_ENCODER["N"]
_CA_SLOT = BACKBONE_ATOM_TYPE_ENCODER["CA"]
_C_SLOT = BACKBONE_ATOM_TYPE_ENCODER["C"]
_O_SLOT = BACKBONE_ATOM_TYPE_ENCODER["O"]
_PRO_CD_SLOT = HEAVY_ATOM_TYPE_ENCODER["PRO"]["CD"]
_AMIDE_H_SLOT = 3
_SG_SLOT = HEAVY_ATOM_TYPE_ENCODER["CYS"]["SG"]
_CTER_FLAG = LOC_TYPE_ENCODER["CTER"]
_NTER_FLAG = LOC_TYPE_ENCODER["NTER"]


def _has_peptide_link(system: System, prev_idx: int, next_idx: int) -> bool:
    return (
        next_idx == prev_idx + 1
        and system.chain_ids[prev_idx] == system.chain_ids[next_idx]
        and (int(system.loc_types[prev_idx]) & _CTER_FLAG) == 0
        and (int(system.loc_types[next_idx]) & _NTER_FLAG) == 0
    )


def build_clash_neighbor_list(system: System, cutoff: float = 20.0) -> NDArray[np.int32]:
    """Build sorted CA-CA residue neighbor pairs within ``cutoff`` Å using fast ndarray query_pairs."""
    if len(system) < 2:
        return np.empty((0, 2), dtype=np.int32)

    ca_all = system.heavy_coordinates[:, _CA_SLOT]
    valid_mask = np.isfinite(ca_all).all(axis=1)
    valid_indices = np.flatnonzero(valid_mask)
    if len(valid_indices) < 2:
        return np.empty((0, 2), dtype=np.int32)

    tree = cKDTree(ca_all[valid_mask])
    raw_pairs = tree.query_pairs(r=cutoff, output_type="ndarray")
    if len(raw_pairs) == 0:
        return np.empty((0, 2), dtype=np.int32)

    mapped = valid_indices[raw_pairs].astype(np.int32, copy=False)
    # Ensure canonical (i < j) order and lexicographical sort
    lo = np.minimum(mapped[:, 0], mapped[:, 1])
    hi = np.maximum(mapped[:, 0], mapped[:, 1])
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


def _hetatm_record_to_coord_index(system: System) -> dict[int, int]:
    """Map ``system.hetatm_records`` indices to ``system.hetatm_coordinates`` indices."""
    records = system.hetatm_records
    coords = getattr(system, "hetatm_coordinates", None)
    if not records or coords is None or len(coords) == 0:
        return {}
    if len(records) == len(coords):
        return {i: i for i in range(len(records))}

    mapping: dict[int, int] = {}
    coord_idx = 0
    for rec_idx, rec in enumerate(records):
        if (
            not is_hydrogen_hetatm_name(rec.atom_name, rec.element)
            and math.isfinite(rec.x)
            and math.isfinite(rec.y)
            and math.isfinite(rec.z)
        ):
            if coord_idx < len(coords):
                mapping[rec_idx] = coord_idx
            coord_idx += 1
    if coord_idx == len(coords):
        return mapping

    mapping_all_heavy: dict[int, int] = {}
    c_idx = 0
    for rec_idx, rec in enumerate(records):
        if not is_hydrogen_hetatm_name(rec.atom_name, rec.element):
            if c_idx < len(coords):
                mapping_all_heavy[rec_idx] = c_idx
            c_idx += 1
    return mapping_all_heavy if c_idx == len(coords) else mapping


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

    caps = terminal_caps if terminal_caps is not None else detect_terminal_caps(system)
    hetatms = system.hetatm_records

    for r_idx in caps.ace_c_idx:
        is_pro = RESIDUE_TYPE_DECODER[int(system.residue_types[r_idx])] == "PRO"
        h_map = excl_heavy.setdefault(r_idx, {})
        y_map = excl_hydro.setdefault(r_idx, {})
        for het_idx in caps.ace_by_res.get(r_idx, ()):
            coord_idx = rec_to_coord.get(het_idx)
            if coord_idx is None:
                continue
            aname = hetatms[het_idx].atom_name.strip().upper()
            if aname == "C":
                h_slots = h_map.setdefault(coord_idx, set())
                h_slots.add(_N_SLOT)
                h_slots.add(_CA_SLOT)
                if is_pro:
                    h_slots.add(_PRO_CD_SLOT)
                else:
                    y_map.setdefault(coord_idx, set()).add(_AMIDE_H_SLOT)
            elif aname in ("CH3", "O"):
                h_map.setdefault(coord_idx, set()).add(_N_SLOT)

    for r_idx in caps.nme_n_idx:
        h_map = excl_heavy.setdefault(r_idx, {})
        for het_idx in caps.nme_by_res.get(r_idx, ()):
            coord_idx = rec_to_coord.get(het_idx)
            if coord_idx is None:
                continue
            aname = hetatms[het_idx].atom_name.strip().upper()
            if aname == "N":
                h_slots = h_map.setdefault(coord_idx, set())
                h_slots.add(_C_SLOT)
                h_slots.add(_CA_SLOT)
                h_slots.add(_O_SLOT)
            elif aname in ("C", "CH3", "H", "HN"):
                h_map.setdefault(coord_idx, set()).add(_C_SLOT)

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

    ca_all = system.heavy_coordinates[:, _CA_SLOT]
    valid_mask = np.isfinite(ca_all).all(axis=1)
    valid_indices = np.flatnonzero(valid_mask)
    if len(valid_indices) == 0:
        return unfixable_het

    if hetatm_tree is None:
        built = build_hetatm_tree(system)
    elif isinstance(hetatm_tree, tuple):
        built = hetatm_tree
    else:
        built = (hetatm_tree, np.asarray(hetatm_tree.data, dtype=np.float32))
    if built is None or len(built[1]) == 0:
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

    ca_all = system.heavy_coordinates[:, _CA_SLOT]
    valid_mask = np.isfinite(ca_all).all(axis=1)
    valid_indices = np.flatnonzero(valid_mask)

    if len(valid_indices) >= 2:
        tree = ca_tree if (ca_tree is not None and valid_mask.all()) else cKDTree(ca_all[valid_mask])
        raw_pairs = tree.query_pairs(r=CLASH_CUTOFF_HEAVY_HEAVY + 1e-6, output_type="ndarray")
        if len(raw_pairs) > 0:
            for a, b in raw_pairs:
                ia = int(valid_indices[a]) if not valid_mask.all() else int(a)
                ib = int(valid_indices[b]) if not valid_mask.all() else int(b)
                if ia > ib:
                    ia, ib = ib, ia
                d2 = float(np.sum((ca_all[ia] - ca_all[ib]) ** 2))
                if d2 <= _HH_SQ:
                    unfixable.add((ia, ib))

    if check_hetatm and len(valid_indices) > 0:
        for res_i, _ in find_unfixable_ca_hetatm_pairs(
            system, ca_tree=ca_tree, hetatm_tree=hetatm_tree, terminal_caps=terminal_caps
        ):
            unfixable.add((res_i, -1))

    return unfixable


def find_intra_clash(system: System, i: int) -> tuple[int, int] | None:
    """Scalar reference check for nonbonded intra-residue steric clashes (excluding 1-2 & 1-3)."""
    r_type = int(system.residue_types[i])
    ri = system.heavy_coordinates[i]
    hi = system.hydrogen_coordinates[i]

    dr = np.sum((ri[:, None, :] - ri[None, :, :]) ** 2, axis=-1)
    dr[INTRA_BONDED_HH[r_type]] = np.nan
    if bool(np.any(dr <= _HH_SQ)):
        return i, i

    drh = np.sum((ri[:, None, :] - hi[None, :, :]) ** 2, axis=-1)
    drh[INTRA_BONDED_HY[r_type]] = np.nan
    if bool(np.any(drh <= _HY_SQ)):
        return i, i

    dh = np.sum((hi[:, None, :] - hi[None, :, :]) ** 2, axis=-1)
    dh[INTRA_BONDED_YY[r_type]] = np.nan
    if bool(np.any(dh <= _YY_SQ)):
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

    is_linked = _has_peptide_link(system, i, j)
    tj = int(system.residue_types[j])

    ss_set = (
        disulfide_pairs
        if disulfide_pairs is not None
        else set(detect_disulfide_bonds(system))
    )
    is_disulfide = (i, j) in ss_set

    ri = system.heavy_coordinates[i, :, None, :]
    rj = system.heavy_coordinates[j, None, :, :]
    dr = np.sum((ri - rj) ** 2, axis=-1)
    if is_linked:
        dr[CROSS_PEPTIDE_HH[tj]] = np.nan
    if is_disulfide:
        dr[_SG_SLOT, _SG_SLOT] = np.nan
    if bool(np.any(dr <= _HH_SQ)):
        return i, j

    hi = system.hydrogen_coordinates[i, :, None, :]
    hj = system.hydrogen_coordinates[j, None, :, :]
    dh = np.sum((hi - hj) ** 2, axis=-1)
    if bool(np.any(dh <= _YY_SQ)):
        return i, j

    drh = np.sum((ri - hj) ** 2, axis=-1)
    if is_linked:
        drh[CROSS_PEPTIDE_HY[tj]] = np.nan
    if bool(np.any(drh <= _HY_SQ)):
        return i, j

    dhr = np.sum((hi - rj) ** 2, axis=-1)
    if bool(np.any(dhr <= _HY_SQ)):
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

    ri = system.heavy_coordinates[i]
    if np.isfinite(ri).all(axis=1).any():
        d2_h = np.sum((ri[:, None, :] - het_pts[None, :, :]) ** 2, axis=-1)
        for h_pos, orig_h in enumerate(orig_het_indices.tolist()):
            if excluded_hetatm_pairs and (i, orig_h) in excluded_hetatm_pairs:
                d2_h[:, h_pos] = np.nan
            elif orig_h in res_excl_h:
                for slot in res_excl_h[orig_h]:
                    d2_h[slot, h_pos] = np.nan
        if bool(np.any(d2_h <= _HET_H_SQ)):
            return int(i), -1

    hi = system.hydrogen_coordinates[i]
    if np.isfinite(hi).all(axis=1).any():
        d2_y = np.sum((hi[:, None, :] - het_pts[None, :, :]) ** 2, axis=-1)
        for h_pos, orig_h in enumerate(orig_het_indices.tolist()):
            if excluded_hetatm_pairs and (i, orig_h) in excluded_hetatm_pairs:
                d2_y[:, h_pos] = np.nan
            elif orig_h in res_excl_y:
                for slot in res_excl_y[orig_h]:
                    d2_y[slot, h_pos] = np.nan
        if bool(np.any(d2_y <= _HET_Y_SQ)):
            return int(i), -1

    return None


def find_hetatm_clashes(
    system: System,
    residue_indexes: Sequence[int] | NDArray | None = None,
    hetatm_tree: cKDTree | tuple[cKDTree, NDArray[np.float32]] | None = None,
    *,
    excluded_hetatm_pairs: AbstractSet[tuple[int, int]] | None = None,
    terminal_caps: TerminalCaps | None = None,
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
        tree_data = np.asarray(tree.data, dtype=np.float32)

    if len(tree_data) == 0:
        return []

    target_arr: NDArray[np.intp]
    if residue_indexes is None:
        target_arr = np.arange(num_residues, dtype=np.intp)
    else:
        target_list = sorted({int(i) for i in residue_indexes if 0 <= int(i) < num_residues})
        if not target_list:
            return []
        target_arr = np.asarray(target_list, dtype=np.intp)

    orig_het_map = _hetatm_orig_indices(system, len(tree_data))
    excl_heavy, excl_hydro = _build_cap_hetatm_exclusions(system, terminal_caps=terminal_caps)
    excl_het_by_res: dict[int, set[int]] = {}
    if excluded_hetatm_pairs:
        for r_i, h_i in excluded_hetatm_pairs:
            excl_het_by_res.setdefault(int(r_i), set()).add(int(h_i))

    clashing: set[int] = set()

    # Check protein heavy atoms vs HETATM (1.6 A)
    heavy_sub = system.heavy_coordinates[target_arr]
    heavy_valid = np.isfinite(heavy_sub).all(axis=-1)
    if np.any(heavy_valid):
        res_grid = np.broadcast_to(target_arr[:, None], heavy_valid.shape)
        slot_grid = np.broadcast_to(
            np.arange(heavy_sub.shape[1], dtype=np.intp)[None, :], heavy_valid.shape
        )
        pts = heavy_sub[heavy_valid]
        pt_res = res_grid[heavy_valid]
        pt_slot = slot_grid[heavy_valid]
        cands_list = tree.query_ball_point(pts, r=CLASH_CUTOFF_HETATM_HEAVY + 1e-6)
        for pt, res_id, slot_id, cands in zip(pts, pt_res, pt_slot, cands_list, strict=True):
            ri = int(res_id)
            if ri in clashing or not cands:
                continue
            res_excl_slots = excl_heavy.get(ri)
            res_excl_hets = excl_het_by_res.get(ri)
            if res_excl_slots is not None or res_excl_hets is not None:
                si = int(slot_id)
                cands = [
                    c
                    for c in cands
                    if (
                        (orig_h := int(orig_het_map[c]))
                        not in (res_excl_hets or ())
                    )
                    and (res_excl_slots is None or si not in res_excl_slots.get(orig_h, ()))
                ]
                if not cands:
                    continue
            diff = pt - tree_data[cands]
            if bool(np.any(np.sum(diff * diff, axis=-1) <= _HET_H_SQ)):
                clashing.add(ri)

    # Check protein hydrogens vs HETATM (1.2 A) for remaining non-clashing residues
    rem_arr = np.asarray([int(r) for r in target_arr if int(r) not in clashing], dtype=np.intp)
    if len(rem_arr) > 0:
        h_sub = system.hydrogen_coordinates[rem_arr]
        h_valid = np.isfinite(h_sub).all(axis=-1)
        if np.any(h_valid):
            res_grid = np.broadcast_to(rem_arr[:, None], h_valid.shape)
            slot_grid = np.broadcast_to(
                np.arange(h_sub.shape[1], dtype=np.intp)[None, :], h_valid.shape
            )
            pts = h_sub[h_valid]
            pt_res = res_grid[h_valid]
            pt_slot = slot_grid[h_valid]
            cands_list = tree.query_ball_point(pts, r=CLASH_CUTOFF_HETATM_HYDROGEN + 1e-6)
            for pt, res_id, slot_id, cands in zip(pts, pt_res, pt_slot, cands_list, strict=True):
                ri = int(res_id)
                if ri in clashing or not cands:
                    continue
                res_excl_slots = excl_hydro.get(ri)
                res_excl_hets = excl_het_by_res.get(ri)
                if res_excl_slots is not None or res_excl_hets is not None:
                    si = int(slot_id)
                    cands = [
                        c
                        for c in cands
                        if (
                            (orig_h := int(orig_het_map[c]))
                            not in (res_excl_hets or ())
                        )
                        and (res_excl_slots is None or si not in res_excl_slots.get(orig_h, ()))
                    ]
                    if not cands:
                        continue
                diff = pt - tree_data[cands]
                if bool(np.any(np.sum(diff * diff, axis=-1) <= _HET_Y_SQ)):
                    clashing.add(ri)

    return sorted(clashing)


def _find_clashes_atom_kdtree(
    system: System,
    disulfide_pairs: AbstractSet[tuple[int, int]],
) -> list[tuple[int, int]]:
    """Ultra-fast O(N log N) atom-level cKDTree clash scan for full systems (50k+ scaling)."""
    n = len(system)
    if n == 0:
        return []

    heavy = system.heavy_coordinates
    hydro = system.hydrogen_coordinates
    heavy_valid = np.isfinite(heavy).all(axis=-1)
    hydro_valid = np.isfinite(hydro).all(axis=-1)

    res_h, slot_h = np.nonzero(heavy_valid)
    res_y, slot_y = np.nonzero(hydro_valid)

    pts_h = heavy[res_h, slot_h]
    pts_y = hydro[res_y, slot_y]
    n_h = len(pts_h)
    n_y = len(pts_y)
    if n_h + n_y < 2:
        return []

    all_pts = np.concatenate((pts_h, pts_y), axis=0)
    atom_res = np.concatenate((res_h, res_y), axis=0).astype(np.int32)
    atom_slot = np.concatenate((slot_h, slot_y), axis=0).astype(np.int16)
    atom_is_h = np.zeros(n_h + n_y, dtype=bool)
    atom_is_h[n_h:] = True

    tree = cKDTree(all_pts)
    pairs = tree.query_pairs(r=_MAX_CUTOFF + 1e-6, output_type="ndarray")
    if len(pairs) == 0:
        return []

    a = pairs[:, 0]
    b = pairs[:, 1]
    diff = all_pts[a] - all_pts[b]
    d2 = np.sum(diff * diff, axis=-1)

    is_ha = atom_is_h[a]
    is_hb = atom_is_h[b]
    thresh = np.where(is_ha & is_hb, _YY_SQ, np.where(is_ha | is_hb, _HY_SQ, _HH_SQ))
    close_mask = d2 <= thresh
    if not np.any(close_mask):
        return []

    a = a[close_mask]
    b = b[close_mask]
    ra = atom_res[a]
    rb = atom_res[b]
    sa = atom_slot[a]
    sb = atom_slot[b]
    ha = atom_is_h[a]
    hb = atom_is_h[b]

    # Canonicalize ordering so ra <= rb
    swap = ra > rb
    if np.any(swap):
        ra_new = np.where(swap, rb, ra)
        rb_new = np.where(swap, ra, rb)
        sa_new = np.where(swap, sb, sa)
        sb_new = np.where(swap, sa, sb)
        ha_new = np.where(swap, hb, ha)
        hb_new = np.where(swap, ha, hb)
        ra, rb, sa, sb, ha, hb = ra_new, rb_new, sa_new, sb_new, ha_new, hb_new

    res_types = system.residue_types
    chain_ids = system.chain_ids
    loc_types = system.loc_types

    clashes: set[tuple[int, int]] = set()
    for ri_v, rj_v, si_v, sj_v, hi_v, hj_v in zip(
        ra.tolist(), rb.tolist(), sa.tolist(), sb.tolist(), ha.tolist(), hb.tolist(), strict=True
    ):
        pair = (ri_v, rj_v)
        if pair in clashes:
            continue
        if ri_v == rj_v:
            rt = int(res_types[ri_v])
            if not hi_v and not hj_v:
                if INTRA_BONDED_HH[rt, si_v, sj_v]:
                    continue
            elif not hi_v and hj_v:
                if INTRA_BONDED_HY[rt, si_v, sj_v]:
                    continue
            elif hi_v and not hj_v:
                if INTRA_BONDED_HY[rt, sj_v, si_v]:
                    continue
            else:
                if INTRA_BONDED_YY[rt, si_v, sj_v]:
                    continue
            clashes.add(pair)
            continue

        if (
            rj_v == ri_v + 1
            and chain_ids[ri_v] == chain_ids[rj_v]
            and (int(loc_types[ri_v]) & _CTER_FLAG) == 0
            and (int(loc_types[rj_v]) & _NTER_FLAG) == 0
        ):
            rt_next = int(res_types[rj_v])
            if not hi_v and not hj_v and CROSS_PEPTIDE_HH[rt_next, si_v, sj_v]:
                continue
            if not hi_v and hj_v and CROSS_PEPTIDE_HY[rt_next, si_v, sj_v]:
                continue

        if (
            not hi_v
            and not hj_v
            and si_v == _SG_SLOT
            and sj_v == _SG_SLOT
            and pair in disulfide_pairs
        ):
            continue

        clashes.add(pair)

    return sorted(clashes)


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

    linked = (
        (j == i + 1)
        & (system.chain_ids[i] == system.chain_ids[j])
        & ((system.loc_types[i] & _CTER_FLAG) == 0)
        & ((system.loc_types[j] & _NTER_FLAG) == 0)
    )
    residue_types_j = system.residue_types[j]

    ri = system.heavy_coordinates[i]
    rj = system.heavy_coordinates[j]
    hi = system.hydrogen_coordinates[i]
    hj = system.hydrogen_coordinates[j]

    dr = np.sum((ri[:, :, None, :] - rj[:, None, :, :]) ** 2, axis=-1)
    if np.any(linked):
        linked_idx = np.flatnonzero(linked)
        dr[linked_idx] = np.where(
            CROSS_PEPTIDE_HH[residue_types_j[linked_idx]], np.nan, dr[linked_idx]
        )
    if disulfide_pairs:
        for k, (ia, ib) in enumerate(zip(i.tolist(), j.tolist(), strict=True)):
            if (ia, ib) in disulfide_pairs:
                dr[k, _SG_SLOT, _SG_SLOT] = np.nan
    has_clash = np.any(dr <= _HH_SQ, axis=(1, 2))

    remaining = ~has_clash
    if np.any(remaining):
        idx = np.flatnonzero(remaining)
        dh = np.sum((hi[idx, :, None, :] - hj[idx, None, :, :]) ** 2, axis=-1)
        has_clash[idx] = np.any(dh <= _YY_SQ, axis=(1, 2))

    remaining = ~has_clash
    if np.any(remaining):
        idx = np.flatnonzero(remaining)
        drh = np.sum((ri[idx, :, None, :] - hj[idx, None, :, :]) ** 2, axis=-1)
        sub_linked = linked[idx]
        if np.any(sub_linked):
            sl = np.flatnonzero(sub_linked)
            drh[sl] = np.where(
                CROSS_PEPTIDE_HY[residue_types_j[idx[sl]]], np.nan, drh[sl]
            )
        has_clash[idx] = np.any(drh <= _HY_SQ, axis=(1, 2))

    remaining = ~has_clash
    if np.any(remaining):
        idx = np.flatnonzero(remaining)
        dhr = np.sum((hi[idx, :, None, :] - rj[idx, None, :, :]) ** 2, axis=-1)
        has_clash[idx] = np.any(dhr <= _HY_SQ, axis=(1, 2))

    return [(int(a), int(b)) for a, b in zip(i[has_clash].tolist(), j[has_clash].tolist(), strict=True)]


def _per_residue_max_ca_radius(system: System) -> NDArray[np.float64]:
    ca_all = system.heavy_coordinates[:, _CA_SLOT].astype(np.float64)
    ca_exp = ca_all[:, None, :]
    h_diff = system.heavy_coordinates.astype(np.float64) - ca_exp
    h_d2 = np.sum(h_diff * h_diff, axis=-1)
    h_d2 = np.where(np.isfinite(h_d2), h_d2, 0.0)
    y_diff = system.hydrogen_coordinates.astype(np.float64) - ca_exp
    y_d2 = np.sum(y_diff * y_diff, axis=-1)
    y_d2 = np.where(np.isfinite(y_d2), y_d2, 0.0)
    return np.sqrt(np.maximum(np.max(h_d2, axis=1), np.max(y_d2, axis=1)))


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
) -> list[tuple[int, int]]:
    num_residues = len(system)
    if num_residues == 0:
        return []

    ss_set = (
        disulfide_pairs
        if disulfide_pairs is not None
        else set(detect_disulfide_bonds(system))
    )

    dirty_list: list[int] | None = None
    if residue_indexes is not None:
        dirty_list = sorted({int(i) for i in residue_indexes if 0 <= int(i) < num_residues})
        if not dirty_list:
            return []

    clashes: list[tuple[int, int]] = []

    if dirty_list is None and neighbor_list is None:
        # Fast O(N log N) atom-level cKDTree path (includes intra-residue clashes)
        atom_clashes = _find_clashes_atom_kdtree(system, ss_set)
        if check_intra:
            clashes.extend(atom_clashes)
        else:
            clashes.extend(p for p in atom_clashes if p[0] != p[1])
    elif dirty_list is None and neighbor_list is not None:
        # Caller provided explicit neighbor_list: still use atom-level cKDTree when full scan
        # matches 20A coverage, or vectorized batch over exact neighbor_list
        if len(neighbor_list) > 0:
            for start in range(0, len(neighbor_list), _CLASH_BATCH_SIZE):
                pairs = neighbor_list[start : start + _CLASH_BATCH_SIZE]
                clashes.extend(_find_clashes_batch(system, pairs, ss_set))
        if check_intra:
            for idx in range(num_residues):
                ic = find_intra_clash(system, idx)
                if ic is not None:
                    clashes.append(ic)
        clashes.sort()
    else:
        assert dirty_list is not None
        # Incremental O(deg * |dirty|) check using ca_tree (no full neighbor_list scan!)
        pairs_set: set[tuple[int, int]] = set()
        if ca_tree is not None:
            ca_all = system.heavy_coordinates[:, _CA_SLOT]
            valid_dirty = [idx for idx in dirty_list if np.isfinite(ca_all[idx]).all()]
            if valid_dirty:
                res_max_r = _per_residue_max_ca_radius(system)
                dirty_max_r = float(np.max(res_max_r[valid_dirty]))
                global_max_r = float(np.max(res_max_r))
                query_r = max(20.0, dirty_max_r + global_max_r + _MAX_CUTOFF + 1e-5)
                nbr_lists = ca_tree.query_ball_point(ca_all[valid_dirty], r=query_r)
                for d_idx, nbrs in zip(valid_dirty, nbr_lists, strict=True):
                    for n_idx in nbrs:
                        ni = int(n_idx)
                        if ni == d_idx:
                            continue
                        a, b = (d_idx, ni) if d_idx < ni else (ni, d_idx)
                        pairs_set.add((a, b))
        elif neighbor_list is not None and len(neighbor_list) > 0:
            dirty_mask = np.zeros(num_residues, dtype=bool)
            dirty_mask[dirty_list] = True
            pair_mask = dirty_mask[neighbor_list[:, 0]] | dirty_mask[neighbor_list[:, 1]]
            sub_pairs = neighbor_list[pair_mask]
            for a, b in sub_pairs.tolist():
                pairs_set.add((a, b) if a < b else (b, a))
        else:
            # Build local CA tree on the fly, and include any CA=NaN residues that still carry finite atoms
            ca_all = system.heavy_coordinates[:, _CA_SLOT]
            valid_mask: NDArray[np.bool_] = np.asarray(np.isfinite(ca_all).all(axis=1), dtype=bool)
            valid_indices = np.flatnonzero(valid_mask)
            if len(valid_indices) >= 2:
                local_tree = cKDTree(ca_all[valid_mask])
                valid_dirty = [idx for idx in dirty_list if valid_mask[idx]]
                if valid_dirty:
                    res_max_r = _per_residue_max_ca_radius(system)
                    dirty_max_r = float(np.max(res_max_r[valid_dirty]))
                    global_max_r = float(np.max(res_max_r[valid_indices]))
                    query_r = max(20.0, dirty_max_r + global_max_r + _MAX_CUTOFF + 1e-5)
                    nbr_lists = local_tree.query_ball_point(ca_all[valid_dirty], r=query_r)
                    for d_idx, nbrs in zip(valid_dirty, nbr_lists, strict=True):
                        for raw_n in nbrs:
                            ni = int(valid_indices[raw_n])
                            if ni == d_idx:
                                continue
                            a, b = (d_idx, ni) if d_idx < ni else (ni, d_idx)
                            pairs_set.add((a, b))

            heavy = system.heavy_coordinates
            hydro = system.hydrogen_coordinates
            has_finite_atoms: NDArray[np.bool_] = np.asarray(
                np.isfinite(heavy).all(axis=-1).any(axis=-1)
                | np.isfinite(hydro).all(axis=-1).any(axis=-1),
                dtype=bool,
            )
            nan_ca_finite = [k for k in np.flatnonzero(~valid_mask).tolist() if has_finite_atoms[k]]
            if nan_ca_finite:
                all_finite_residues = np.flatnonzero(has_finite_atoms).tolist()
                for d_idx in dirty_list:
                    if not valid_mask[d_idx]:
                        if has_finite_atoms[d_idx]:
                            for k in all_finite_residues:
                                if k != d_idx:
                                    a, b = (d_idx, k) if d_idx < k else (k, d_idx)
                                    pairs_set.add((a, b))
                    else:
                        for k in nan_ca_finite:
                            if k != d_idx:
                                a, b = (d_idx, k) if d_idx < k else (k, d_idx)
                                pairs_set.add((a, b))

        if pairs_set:
            pairs_arr = np.asarray(sorted(pairs_set), dtype=np.int32)
            for start in range(0, len(pairs_arr), _CLASH_BATCH_SIZE):
                clashes.extend(
                    _find_clashes_batch(system, pairs_arr[start : start + _CLASH_BATCH_SIZE], ss_set)
                )

        if check_intra:
            for d_idx in dirty_list:
                ic = find_intra_clash(system, d_idx)
                if ic is not None:
                    clashes.append(ic)

    if check_hetatm:
        for res_idx in find_hetatm_clashes(
            system,
            residue_indexes=dirty_list,
            hetatm_tree=hetatm_tree,
            excluded_hetatm_pairs=excluded_hetatm_pairs,
            terminal_caps=terminal_caps,
        ):
            clashes.append((res_idx, -1))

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
        ca_tree=ca_tree,
        disulfide_pairs=disulfide_pairs,
        check_intra=check_intra,
        excluded_hetatm_pairs=excluded_hetatm_pairs,
        terminal_caps=terminal_caps,
    )
    return sorted(set(kept + rechecked), key=lambda p: (p[1] < 0, p[0], p[1]))
