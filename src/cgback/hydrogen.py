"""Vectorized geometric hydrogen/OXT placement, chirality checks, and peptide geometry checks."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet

import numpy as np
from numpy.typing import NDArray

from cgback.system import System
from cgback.topology import (
    BACKBONE_ATOM_TYPE_ENCODER,
    BOND_LENGTH_MAX,
    BOND_LENGTH_MIN,
    BOND_LENGTH_SULFUR_MAX,
    CHIRAL_CENTER_SPECS,
    CHIRAL_CENTERS,
    ELEMENT_XH_BOND_LENGTHS,
    HEAVY_ATOM_ELEMENTS,
    HEAVY_ATOM_TYPE_DECODER,
    HEAVY_ATOM_TYPE_ENCODER,
    HYDROGEN_ATOM_TYPE_ENCODER,
    LOC_TYPE_ENCODER,
    RESIDUE_HEAVY_HEAVY_BOND_INDEXES,
    RESIDUE_TYPE_DECODER,
    RESIDUE_TYPE_ENCODER,
    TerminalCaps,
    detect_disulfide_residues,
    detect_terminal_caps,
    peptide_linked_mask,
)

COS5475 = math.cos(math.pi * 54.75 / 180.0)
SIN5475 = math.sin(math.pi * 54.75 / 180.0)

_D_CH = ELEMENT_XH_BOND_LENGTHS["C"]
_D_NH = ELEMENT_XH_BOND_LENGTHS["N"]
_D_OH = ELEMENT_XH_BOND_LENGTHS["O"]
_D_SH = ELEMENT_XH_BOND_LENGTHS["S"]
_D_CO_OXT = 1.24
_NORM_EPS = 1e-12

_N_SLOT = BACKBONE_ATOM_TYPE_ENCODER["N"]
_CA_SLOT = BACKBONE_ATOM_TYPE_ENCODER["CA"]
_C_SLOT = BACKBONE_ATOM_TYPE_ENCODER["C"]
_O_SLOT = BACKBONE_ATOM_TYPE_ENCODER["O"]
_OXT_SLOT = BACKBONE_ATOM_TYPE_ENCODER["OXT"]
_NTER_FLAG = LOC_TYPE_ENCODER["NTER"]
_CTER_FLAG = LOC_TYPE_ENCODER["CTER"]
_GLY_TYPE = RESIDUE_TYPE_ENCODER["GLY"]
_PRO_TYPE = RESIDUE_TYPE_ENCODER["PRO"]
_CYS_TYPE = RESIDUE_TYPE_ENCODER["CYS"]
_CYS_CB_SLOT = HEAVY_ATOM_TYPE_ENCODER["CYS"]["CB"]
_CYS_SG_SLOT = HEAVY_ATOM_TYPE_ENCODER["CYS"]["SG"]
_CYS_HG_SLOT = HYDROGEN_ATOM_TYPE_ENCODER["CYS"]["HG"]

# Default peptide geometry thresholds
PEPTIDE_CN_MIN = 1.15
PEPTIDE_CN_MAX = 1.55
PEPTIDE_CIS_OMEGA_DEG = 90.0


def _build_bond_tables() -> tuple[
    tuple[NDArray[np.intp], NDArray[np.intp], NDArray[np.bool_], NDArray[np.bool_], tuple[str, ...]],
    ...,
]:
    tables = []
    for r_type, res_name in enumerate(RESIDUE_TYPE_DECODER):
        bonds = RESIDUE_HEAVY_HEAVY_BOND_INDEXES[res_name]
        names, elems = HEAVY_ATOM_TYPE_DECODER[r_type], HEAVY_ATOM_ELEMENTS[r_type]
        a1 = np.asarray([b[0] for b in bonds], dtype=np.intp)
        a2 = np.asarray([b[1] for b in bonds], dtype=np.intp)
        is_sulfur = np.asarray([elems[b[0]] == "S" or elems[b[1]] == "S" for b in bonds], dtype=bool)
        labels = tuple(f"{names[b[0]]}-{names[b[1]]}" for b in bonds)
        tables.append((a1, a2, (a1 == _OXT_SLOT) | (a2 == _OXT_SLOT), is_sulfur, labels))
    return tuple(tables)


_BOND_TABLES_BY_TYPE = _build_bond_tables()


def _orthogonal_unit(u: NDArray) -> NDArray:
    axis = np.array([1.0, 0.0, 0.0] if abs(float(u[0])) < 0.9 else [0.0, 1.0, 0.0], dtype=u.dtype)
    perp = np.cross(u, axis)
    norm = float(np.linalg.norm(perp))
    if norm <= _NORM_EPS:
        return np.array([0.0, 0.0, 1.0], dtype=u.dtype)
    return (perp / norm).astype(u.dtype, copy=False)


def _safe_normalize(vec: NDArray, fallback: NDArray | None = None) -> NDArray:
    if not np.isfinite(vec).all():
        return np.full(3, np.nan, dtype=vec.dtype)
    norm = float(np.linalg.norm(vec))
    if norm <= _NORM_EPS:
        if fallback is not None:
            return fallback.astype(vec.dtype, copy=False)
        return np.array([1.0, 0.0, 0.0], dtype=vec.dtype)
    return (vec / norm).astype(vec.dtype, copy=False)


def _cross3(a: NDArray[np.float32], b: NDArray[np.float32]) -> NDArray[np.float32]:
    out = np.empty_like(a)
    out[:, 0] = a[:, 1] * b[:, 2] - a[:, 2] * b[:, 1]
    out[:, 1] = a[:, 2] * b[:, 0] - a[:, 0] * b[:, 2]
    out[:, 2] = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    return out


def _batch_orthogonal_unit(u: NDArray[np.float32]) -> NDArray[np.float32]:
    # Choose (1,0,0) when |u_x| < 0.9 else (0,1,0) and compute u x axis directly
    use_x = np.abs(u[:, 0]) < 0.9
    perp = np.empty_like(u)
    perp[:, 0] = np.where(use_x, 0.0, -u[:, 2])
    perp[:, 1] = np.where(use_x, u[:, 2], 0.0)
    perp[:, 2] = np.where(use_x, -u[:, 1], u[:, 0])
    norms = np.sqrt(perp[:, 0] * perp[:, 0] + perp[:, 1] * perp[:, 1] + perp[:, 2] * perp[:, 2])
    ok = norms > _NORM_EPS
    if ok.all():
        return (perp / norms[:, None]).astype(u.dtype, copy=False)
    out = np.empty_like(u)
    out[ok] = perp[ok] / norms[ok, None]
    out[~ok] = np.array([0.0, 0.0, 1.0], dtype=u.dtype)
    return out


def _batch_safe_normalize(
    vec: NDArray[np.float32],
    fallback: NDArray[np.float32] | None = None,
    *,
    fallback_ortho: NDArray[np.float32] | None = None,
) -> NDArray[np.float32]:
    norm_sq = vec[:, 0] * vec[:, 0] + vec[:, 1] * vec[:, 1] + vec[:, 2] * vec[:, 2]
    ok = np.isfinite(norm_sq) & (norm_sq > (_NORM_EPS * _NORM_EPS))
    if ok.all():
        return (vec / np.sqrt(norm_sq)[:, None]).astype(vec.dtype, copy=False)
    finite = np.isfinite(norm_sq)
    out = np.full_like(vec, np.nan)
    if ok.any():
        out[ok] = vec[ok] / np.sqrt(norm_sq[ok])[:, None]
    deg = finite & ~ok
    if deg.any():
        if fallback is not None:
            out[deg] = fallback[deg]
        elif fallback_ortho is not None:
            out[deg] = _batch_orthogonal_unit(fallback_ortho[deg])
        else:
            out[deg] = np.array([1.0, 0.0, 0.0], dtype=vec.dtype)
    return out


def _batch_u12(r1: NDArray[np.float32], r2: NDArray[np.float32]) -> NDArray[np.float32]:
    return _batch_safe_normalize(r2 - r1)


def _batch_cx3h1(
    r1: NDArray[np.float32],
    r2: NDArray[np.float32],
    r3: NDArray[np.float32],
    r4: NDArray[np.float32],
    d: float,
) -> NDArray[np.float32]:
    u41 = _batch_safe_normalize(r1 - r4)
    u42 = _batch_safe_normalize(r2 - r4)
    u43 = _batch_safe_normalize(r3 - r4)
    a1 = -(u41 + u42 + u43)
    norm_sq = a1[:, 0] * a1[:, 0] + a1[:, 1] * a1[:, 1] + a1[:, 2] * a1[:, 2]
    ok = np.isfinite(norm_sq) & (norm_sq > (_NORM_EPS * _NORM_EPS))
    if ok.all():
        u1 = a1 / np.sqrt(norm_sq)[:, None]
        return (r4 + d * u1).astype(np.float32, copy=False)
    finite = np.isfinite(norm_sq)
    u1 = np.full_like(a1, np.nan)
    if ok.any():
        u1[ok] = a1[ok] / np.sqrt(norm_sq[ok])[:, None]
    deg = finite & ~ok
    if deg.any():
        plane_n = _cross3(u42[deg] - u41[deg], u43[deg] - u41[deg])
        u1[deg] = _batch_safe_normalize(plane_n, fallback_ortho=u41[deg])
    return (r4 + d * u1).astype(np.float32, copy=False)


def _batch_cx2h2(
    r1: NDArray[np.float32],
    r2: NDArray[np.float32],
    r3: NDArray[np.float32],
    d: float,
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    u12 = _batch_safe_normalize(r2 - r1)
    u13 = _batch_safe_normalize(r3 - r1)
    finite = np.isfinite(u12[:, 0]) & np.isfinite(u13[:, 0])
    if finite.all():
        u1 = _batch_safe_normalize(-(u12 + u13), fallback_ortho=u12)
        u2 = _batch_safe_normalize(_cross3(u12, u13), fallback_ortho=u1)
        u1_s, u2_s = np.float32(d * COS5475) * u1, np.float32(d * SIN5475) * u2
        return (
            (r1 + u1_s + u2_s).astype(np.float32, copy=False),
            (r1 + u1_s - u2_s).astype(np.float32, copy=False),
        )
    h1, h2 = np.full_like(r1, np.nan), np.full_like(r1, np.nan)
    if finite.any():
        u12_f, u13_f, r1_f = u12[finite], u13[finite], r1[finite]
        u1 = _batch_safe_normalize(-(u12_f + u13_f), fallback_ortho=u12_f)
        u2 = _batch_safe_normalize(_cross3(u12_f, u13_f), fallback_ortho=u1)
        h1[finite] = r1_f + d * (COS5475 * u1 + SIN5475 * u2)
        h2[finite] = r1_f + d * (COS5475 * u1 - SIN5475 * u2)
    return h1, h2


def _batch_cx2h1(
    r1: NDArray[np.float32],
    r2: NDArray[np.float32],
    r3: NDArray[np.float32],
    d: float,
) -> NDArray[np.float32]:
    u12 = _batch_safe_normalize(r2 - r1)
    u13 = _batch_safe_normalize(r3 - r1)
    finite = np.isfinite(u12[:, 0]) & np.isfinite(u13[:, 0])
    if finite.all():
        u1 = _batch_safe_normalize(-(u12 + u13), fallback_ortho=u12)
        return (r1 + np.float32(d) * u1).astype(np.float32, copy=False)
    out = np.full_like(r1, np.nan)
    if finite.any():
        u1 = _batch_safe_normalize(-(u12[finite] + u13[finite]), fallback_ortho=u12[finite])
        out[finite] = r1[finite] + d * u1
    return out


# Scalar public reference helpers (preserved for unit tests and direct callers)
def calculate_u12(r1: NDArray, r2: NDArray) -> NDArray:
    return _safe_normalize(r2 - r1)


def calculate_cx3h1(
    r1: NDArray, r2: NDArray, r3: NDArray, r4: NDArray, d: float = 1.0
) -> NDArray:
    u41 = _safe_normalize(r1 - r4)
    u42 = _safe_normalize(r2 - r4)
    u43 = _safe_normalize(r3 - r4)
    a1 = -(u41 + u42 + u43)
    if not np.isfinite(a1).all():
        return np.full(3, np.nan, dtype=a1.dtype)
    norm = float(np.linalg.norm(a1))
    if norm <= _NORM_EPS:
        plane_normal = np.cross(u42 - u41, u43 - u41)
        u1 = _safe_normalize(plane_normal, fallback=_orthogonal_unit(u41))
    else:
        u1 = a1 / norm
    return r4 + d * u1


def calculate_cx2h2(
    r1: NDArray, r2: NDArray, r3: NDArray, d: float = 1.0
) -> tuple[NDArray, NDArray]:
    u12 = _safe_normalize(r2 - r1)
    u13 = _safe_normalize(r3 - r1)
    if not (np.isfinite(u12).all() and np.isfinite(u13).all()):
        nan_vec = np.full(3, np.nan, dtype=u12.dtype)
        return nan_vec, nan_vec.copy()
    a1 = -(u12 + u13)
    norm1 = float(np.linalg.norm(a1))
    u1 = _orthogonal_unit(u12) if norm1 <= _NORM_EPS else a1 / norm1
    a2 = np.cross(u12, u13)
    norm2 = float(np.linalg.norm(a2))
    u2 = _orthogonal_unit(u1) if norm2 <= _NORM_EPS else a2 / norm2
    h1 = r1 + d * (COS5475 * u1 + SIN5475 * u2)
    h2 = r1 + d * (COS5475 * u1 - SIN5475 * u2)
    return h1, h2


def calculate_cx2h1(
    r1: NDArray, r2: NDArray, r3: NDArray, d: float = 1.0
) -> NDArray:
    u12 = _safe_normalize(r2 - r1)
    u13 = _safe_normalize(r3 - r1)
    if not (np.isfinite(u12).all() and np.isfinite(u13).all()):
        return np.full(3, np.nan, dtype=u12.dtype)
    a1 = -(u12 + u13)
    norm = float(np.linalg.norm(a1))
    u1 = _orthogonal_unit(u12) if norm <= _NORM_EPS else a1 / norm
    return r1 + d * u1


def _resolve_target_indexes(
    num_residues: int,
    residue_indexes: Sequence[int] | NDArray | None,
) -> NDArray[np.intp]:
    if residue_indexes is None:
        return np.arange(num_residues, dtype=np.intp)
    return np.asarray(
        sorted({int(i) for i in residue_indexes if 0 <= int(i) < num_residues}), dtype=np.intp
    )


def place_oxt_atoms(
    system: System,
    residue_indexes: Sequence[int] | NDArray | None = None,
    *,
    overwrite_masked: bool = True,
    terminal_caps: TerminalCaps | None = None,
) -> int:
    """Place C-terminal OXT on uncapped C-termini when masked or missing; return placed count."""
    n = len(system)
    cand = _resolve_target_indexes(n, residue_indexes) if n else np.empty(0, dtype=np.intp)
    cter_idx = cand[(system.loc_types[cand] & _CTER_FLAG) != 0] if len(cand) else cand
    if len(cter_idx) == 0:
        return 0
    caps = terminal_caps if terminal_caps is not None else detect_terminal_caps(system)
    if caps.nme_n_idx:
        cter_idx = cter_idx[
            np.array([int(r) not in caps.nme_n_idx for r in cter_idx.tolist()], dtype=bool)
        ]
        if len(cter_idx) == 0:
            return 0
    oxt_missing = ~np.isfinite(system.heavy_coordinates[cter_idx, _OXT_SLOT]).all(axis=-1)
    needs_oxt = (system.heavy_mask[cter_idx] | oxt_missing) if overwrite_masked else oxt_missing
    if not np.any(needs_oxt):
        return 0
    target = cter_idx[needs_oxt]
    hc = system.heavy_coordinates
    oxt = _batch_cx2h1(hc[target, _C_SLOT], hc[target, _O_SLOT], hc[target, _CA_SLOT], _D_CO_OXT)
    hc[target, _OXT_SLOT] = oxt
    return int(np.count_nonzero(np.isfinite(oxt).all(axis=-1)))


def _prot_tags_for(system: System, idxs: NDArray[np.intp]) -> list[str]:
    if system.protonation_states is None:
        return []
    return [str(system.protonation_states[r] or "").strip().upper() for r in idxs.tolist()]


def _resolve_acid_proton_mask(
    system: System,
    idxs: NDArray[np.intp],
    hydro: NDArray[np.float32],
    h_slot: int,
    prot_tag: str,
) -> NDArray[np.bool_]:
    present: NDArray[np.bool_] = np.asarray(np.isfinite(hydro[:, h_slot]).all(axis=-1), dtype=bool)
    tags = _prot_tags_for(system, idxs)
    return present if not tags else (present | np.array([t == prot_tag for t in tags], dtype=bool))


def sync_cys_hg_for_residues(
    system: System,
    candidate_indices: Sequence[int] | NDArray[np.intp],
    disulfide_residues: AbstractSet[int],
    *,
    skip_residues: AbstractSet[int] | None = None,
) -> list[int]:
    """Synchronize CYS thiol HG atoms for candidate residues; return sorted updated indices."""
    updated: list[int] = []
    n = len(system)
    seen: set[int] = set()
    idxs = candidate_indices.tolist() if isinstance(candidate_indices, np.ndarray) else candidate_indices
    for raw_idx in idxs:
        cys_idx = int(raw_idx)
        if cys_idx in seen or not (0 <= cys_idx < n):
            continue
        seen.add(cys_idx)
        if (skip_residues is not None and cys_idx in skip_residues) or int(system.residue_types[cys_idx]) != _CYS_TYPE:
            continue
        if not np.isfinite(system.hydrogen_coordinates[cys_idx]).any():
            continue
        has_hg = bool(np.isfinite(system.hydrogen_coordinates[cys_idx, _CYS_HG_SLOT]).all())
        tag = (
            str(system.protonation_states[cys_idx] or "").strip().upper()
            if system.protonation_states is not None
            else ""
        )
        should_have_hg = cys_idx not in disulfide_residues and tag not in ("CYX", "CYM")
        if has_hg and not should_have_hg:
            system.hydrogen_coordinates[cys_idx, _CYS_HG_SLOT] = np.nan
            updated.append(cys_idx)
        elif (not has_hg) and should_have_hg:
            hc = system.heavy_coordinates[cys_idx]
            system.hydrogen_coordinates[cys_idx, _CYS_HG_SLOT] = hc[_CYS_SG_SLOT] + _D_SH * calculate_u12(
                hc[_CA_SLOT], hc[_CYS_CB_SLOT]
            )
            updated.append(cys_idx)
    updated.sort()
    return updated


def _place_sidechain_hydrogens_for_type(
    system: System,
    res_name: str,
    idxs: NDArray[np.intp],
    disulfide_set: AbstractSet[int],
    ace_c_idx: Mapping[int, int] | None = None,
) -> None:
    """Vectorized sidechain + HA hydrogen placement for all target residues of one amino-acid type."""
    if len(idxs) == 0:
        return

    heavy = system.heavy_coordinates[idxs]
    hydro = system.hydrogen_coordinates[idxs]
    he = HEAVY_ATOM_TYPE_ENCODER[res_name]
    hy = HYDROGEN_ATOM_TYPE_ENCODER[res_name]

    # Save HIS/ASP/GLU protonation state before clearing
    his_hd1: NDArray[np.bool_] | None = None
    his_he2: NDArray[np.bool_] | None = None
    asp_hd2: NDArray[np.bool_] | None = None
    glu_he2: NDArray[np.bool_] | None = None
    if res_name == "HIS":
        hd1_present: NDArray[np.bool_] = np.asarray(
            np.isfinite(hydro[:, hy["HD1"]]).all(axis=-1), dtype=bool
        )
        he2_present: NDArray[np.bool_] = np.asarray(
            np.isfinite(hydro[:, hy["HE2"]]).all(axis=-1), dtype=bool
        )
        his_hd1, his_he2 = hd1_present.copy(), he2_present.copy()
        tags = _prot_tags_for(system, idxs) or [""] * len(idxs)
        for pos, tag in enumerate(tags):
            if tag == "HID":
                his_hd1[pos], his_he2[pos] = True, False
            elif tag == "HIE":
                his_hd1[pos], his_he2[pos] = False, True
            elif tag == "HIP":
                his_hd1[pos], his_he2[pos] = True, True
            elif not hd1_present[pos] and not he2_present[pos]:
                his_hd1[pos] = True
    elif res_name == "ASP":
        asp_hd2 = _resolve_acid_proton_mask(system, idxs, hydro, hy["HD2"], "ASH")
    elif res_name == "GLU":
        glu_he2 = _resolve_acid_proton_mask(system, idxs, hydro, hy["HE2"], "GLH")

    hydro.fill(np.nan)
    n, ca, c = heavy[:, _N_SLOT], heavy[:, _CA_SLOT], heavy[:, _C_SLOT]

    if res_name == "GLY":
        hydro[:, hy["HA2"]], hydro[:, hy["HA3"]] = _batch_cx2h2(ca, n, c, _D_CH)
    else:
        cb = heavy[:, he["CB"]]
        ha = _batch_cx3h1(cb, c, n, ca, _D_CH)
        hydro[:, hy["HA"]] = ha

        if res_name == "ALA":
            hb3 = cb + _D_CH * _batch_u12(ha, ca)
            hb1, hb2 = _batch_cx2h2(cb, hb3, ca, _D_CH)
            hydro[:, hy["HB1"]], hydro[:, hy["HB2"]], hydro[:, hy["HB3"]] = hb1, hb2, hb3

        elif res_name == "ARG":
            cg, cd, ne = heavy[:, he["CG"]], heavy[:, he["CD"]], heavy[:, he["NE"]]
            cz, nh1, nh2 = heavy[:, he["CZ"]], heavy[:, he["NH1"]], heavy[:, he["NH2"]]
            hydro[:, hy["HB2"]], hydro[:, hy["HB3"]] = _batch_cx2h2(cb, cg, ca, _D_CH)
            hydro[:, hy["HG2"]], hydro[:, hy["HG3"]] = _batch_cx2h2(cg, cb, cd, _D_CH)
            hydro[:, hy["HD2"]], hydro[:, hy["HD3"]] = _batch_cx2h2(cd, cg, ne, _D_CH)
            hydro[:, hy["HE"]] = _batch_cx2h1(ne, cz, cd, _D_NH)
            hydro[:, hy["HH11"]] = nh1 + _D_NH * _batch_u12(nh2, cz)
            hydro[:, hy["HH12"]] = nh1 + _D_NH * _batch_u12(ne, cz)
            hydro[:, hy["HH21"]] = nh2 + _D_NH * _batch_u12(nh1, cz)
            hydro[:, hy["HH22"]] = nh2 + _D_NH * _batch_u12(ne, cz)

        elif res_name == "ASN":
            cg, od1, nd2 = heavy[:, he["CG"]], heavy[:, he["OD1"]], heavy[:, he["ND2"]]
            hydro[:, hy["HB2"]], hydro[:, hy["HB3"]] = _batch_cx2h2(cb, cg, ca, _D_CH)
            hydro[:, hy["HD21"]] = nd2 + _D_NH * _batch_u12(cb, cg)
            hydro[:, hy["HD22"]] = nd2 + _D_NH * _batch_u12(od1, cg)

        elif res_name == "ASP":
            assert asp_hd2 is not None
            cg = heavy[:, he["CG"]]
            hydro[:, hy["HB2"]], hydro[:, hy["HB3"]] = _batch_cx2h2(cb, cg, ca, _D_CH)
            if np.any(asp_hd2):
                od2 = heavy[asp_hd2, he["OD2"]]
                hydro[asp_hd2, hy["HD2"]] = od2 + _D_OH * _batch_u12(cb[asp_hd2], cg[asp_hd2])

        elif res_name == "CYS":
            sg = heavy[:, he["SG"]]
            hydro[:, hy["HB2"]], hydro[:, hy["HB3"]] = _batch_cx2h2(cb, sg, ca, _D_CH)
            hg_all = sg + _D_SH * _batch_u12(ca, cb)
            tags = _prot_tags_for(system, idxs)
            keep_hg = np.array(
                [
                    r not in disulfide_set and (not tags or tags[p] not in ("CYX", "CYM"))
                    for p, r in enumerate(idxs.tolist())
                ],
                dtype=bool,
            )
            hydro[keep_hg, hy["HG"]] = hg_all[keep_hg]

        elif res_name == "GLN":
            cg, cd, oe1, ne2 = (
                heavy[:, he["CG"]], heavy[:, he["CD"]], heavy[:, he["OE1"]], heavy[:, he["NE2"]]
            )
            hydro[:, hy["HB2"]], hydro[:, hy["HB3"]] = _batch_cx2h2(cb, cg, ca, _D_CH)
            hydro[:, hy["HG2"]], hydro[:, hy["HG3"]] = _batch_cx2h2(cg, cb, cd, _D_CH)
            hydro[:, hy["HE21"]] = ne2 + _D_NH * _batch_u12(cg, cd)
            hydro[:, hy["HE22"]] = ne2 + _D_NH * _batch_u12(oe1, cd)

        elif res_name == "GLU":
            assert glu_he2 is not None
            cg, cd = heavy[:, he["CG"]], heavy[:, he["CD"]]
            hydro[:, hy["HB2"]], hydro[:, hy["HB3"]] = _batch_cx2h2(cb, cg, ca, _D_CH)
            hydro[:, hy["HG2"]], hydro[:, hy["HG3"]] = _batch_cx2h2(cg, cb, cd, _D_CH)
            if np.any(glu_he2):
                oe2 = heavy[glu_he2, he["OE2"]]
                hydro[glu_he2, hy["HE2"]] = oe2 + _D_OH * _batch_u12(cg[glu_he2], cd[glu_he2])

        elif res_name == "HIS":
            assert his_hd1 is not None and his_he2 is not None
            cg, nd1, ce1 = heavy[:, he["CG"]], heavy[:, he["ND1"]], heavy[:, he["CE1"]]
            ne2, cd2 = heavy[:, he["NE2"]], heavy[:, he["CD2"]]
            hydro[:, hy["HB2"]], hydro[:, hy["HB3"]] = _batch_cx2h2(cb, cg, ca, _D_CH)
            hydro[:, hy["HE1"]] = _batch_cx2h1(ce1, nd1, ne2, _D_CH)
            hydro[:, hy["HD2"]] = _batch_cx2h1(cd2, cg, ne2, _D_CH)
            if np.any(his_hd1):
                hydro[his_hd1, hy["HD1"]] = _batch_cx2h1(nd1[his_hd1], cg[his_hd1], ce1[his_hd1], _D_NH)
            if np.any(his_he2):
                hydro[his_he2, hy["HE2"]] = _batch_cx2h1(ne2[his_he2], cd2[his_he2], ce1[his_he2], _D_NH)

        elif res_name == "ILE":
            cg1, cd1, cg2 = heavy[:, he["CG1"]], heavy[:, he["CD1"]], heavy[:, he["CG2"]]
            hb = _batch_cx3h1(ca, cg2, cg1, cb, _D_CH)
            hg21 = cg2 + _D_CH * _batch_u12(hb, cb)
            hd11 = cd1 + _D_CH * _batch_u12(cb, cg1)
            hydro[:, hy["HB"]] = hb
            hydro[:, hy["HG12"]], hydro[:, hy["HG13"]] = _batch_cx2h2(cg1, cd1, cb, _D_CH)
            hydro[:, hy["HG21"]] = hg21
            hydro[:, hy["HG22"]], hydro[:, hy["HG23"]] = _batch_cx2h2(cg2, cb, hg21, _D_CH)
            hydro[:, hy["HD11"]] = hd11
            hydro[:, hy["HD12"]], hydro[:, hy["HD13"]] = _batch_cx2h2(cd1, cg1, hd11, _D_CH)

        elif res_name == "LEU":
            cg, cd1, cd2 = heavy[:, he["CG"]], heavy[:, he["CD1"]], heavy[:, he["CD2"]]
            hg = _batch_cx3h1(cb, cd1, cd2, cg, _D_CH)
            hd11 = cd1 + _D_CH * _batch_u12(hg, cg)
            hd21 = cd2 + _D_CH * _batch_u12(hg, cg)
            hydro[:, hy["HB2"]], hydro[:, hy["HB3"]] = _batch_cx2h2(cb, cg, ca, _D_CH)
            hydro[:, hy["HG"]] = hg
            hydro[:, hy["HD11"]] = hd11
            hydro[:, hy["HD12"]], hydro[:, hy["HD13"]] = _batch_cx2h2(cd1, hd11, cg, _D_CH)
            hydro[:, hy["HD21"]] = hd21
            hydro[:, hy["HD22"]], hydro[:, hy["HD23"]] = _batch_cx2h2(cd2, hd21, cg, _D_CH)

        elif res_name == "LYS":
            cg, cd, ce, nz = (
                heavy[:, he["CG"]], heavy[:, he["CD"]], heavy[:, he["CE"]], heavy[:, he["NZ"]]
            )
            hz1 = nz + _D_NH * _batch_u12(cd, ce)
            hz2, hz3 = _batch_cx2h2(nz, hz1, ce, _D_NH)
            hydro[:, hy["HB2"]], hydro[:, hy["HB3"]] = _batch_cx2h2(cb, cg, ca, _D_CH)
            hydro[:, hy["HG2"]], hydro[:, hy["HG3"]] = _batch_cx2h2(cg, cb, cd, _D_CH)
            hydro[:, hy["HD2"]], hydro[:, hy["HD3"]] = _batch_cx2h2(cd, cg, ce, _D_CH)
            hydro[:, hy["HE2"]], hydro[:, hy["HE3"]] = _batch_cx2h2(ce, cd, nz, _D_CH)
            hydro[:, hy["HZ1"]], hydro[:, hy["HZ2"]] = hz1, hz2
            # Neutral LYS (LYN) omits HZ3
            tags = _prot_tags_for(system, idxs)
            keep_hz3 = (
                np.array([t != "LYN" for t in tags], dtype=bool)
                if tags
                else np.ones(len(idxs), dtype=bool)
            )
            hydro[keep_hz3, hy["HZ3"]] = hz3[keep_hz3]

        elif res_name == "MET":
            cg, sd, ce = heavy[:, he["CG"]], heavy[:, he["SD"]], heavy[:, he["CE"]]
            he1 = ce + _D_CH * _batch_u12(cg, sd)
            hydro[:, hy["HB2"]], hydro[:, hy["HB3"]] = _batch_cx2h2(cb, cg, ca, _D_CH)
            hydro[:, hy["HG2"]], hydro[:, hy["HG3"]] = _batch_cx2h2(cg, cb, sd, _D_CH)
            hydro[:, hy["HE1"]] = he1
            hydro[:, hy["HE2"]], hydro[:, hy["HE3"]] = _batch_cx2h2(ce, he1, sd, _D_CH)

        elif res_name == "PHE":
            cg, cd1, ce1 = heavy[:, he["CG"]], heavy[:, he["CD1"]], heavy[:, he["CE1"]]
            cz, ce2, cd2 = heavy[:, he["CZ"]], heavy[:, he["CE2"]], heavy[:, he["CD2"]]
            hydro[:, hy["HB2"]], hydro[:, hy["HB3"]] = _batch_cx2h2(cb, cg, ca, _D_CH)
            hydro[:, hy["HD1"]] = _batch_cx2h1(cd1, cg, ce1, _D_CH)
            hydro[:, hy["HD2"]] = _batch_cx2h1(cd2, cg, ce2, _D_CH)
            hydro[:, hy["HE1"]] = _batch_cx2h1(ce1, cd1, cz, _D_CH)
            hydro[:, hy["HE2"]] = _batch_cx2h1(ce2, cd2, cz, _D_CH)
            hydro[:, hy["HZ"]] = _batch_cx2h1(cz, ce1, ce2, _D_CH)

        elif res_name == "PRO":
            cg, cd = heavy[:, he["CG"]], heavy[:, he["CD"]]
            hydro[:, hy["HB2"]], hydro[:, hy["HB3"]] = _batch_cx2h2(cb, cg, ca, _D_CH)
            hydro[:, hy["HG2"]], hydro[:, hy["HG3"]] = _batch_cx2h2(cg, cb, cd, _D_CH)
            hydro[:, hy["HD2"]], hydro[:, hy["HD3"]] = _batch_cx2h2(cd, cg, n, _D_CH)

        elif res_name == "SER":
            og = heavy[:, he["OG"]]
            hydro[:, hy["HB2"]], hydro[:, hy["HB3"]] = _batch_cx2h2(cb, og, ca, _D_CH)
            hydro[:, hy["HG"]] = og + _D_OH * _batch_u12(ca, cb)

        elif res_name == "THR":
            og1, cg2 = heavy[:, he["OG1"]], heavy[:, he["CG2"]]
            hg21 = cg2 + _D_CH * _batch_u12(ca, cb)
            hydro[:, hy["HB"]] = _batch_cx3h1(ca, cg2, og1, cb, _D_CH)
            hydro[:, hy["HG1"]] = og1 + _D_OH * _batch_u12(ca, cb)
            hydro[:, hy["HG21"]] = hg21
            hydro[:, hy["HG22"]], hydro[:, hy["HG23"]] = _batch_cx2h2(cg2, hg21, cb, _D_CH)

        elif res_name == "TRP":
            cg, cd1, ne1 = heavy[:, he["CG"]], heavy[:, he["CD1"]], heavy[:, he["NE1"]]
            ce2, cz2, ch2 = heavy[:, he["CE2"]], heavy[:, he["CZ2"]], heavy[:, he["CH2"]]
            cz3, ce3, cd2 = heavy[:, he["CZ3"]], heavy[:, he["CE3"]], heavy[:, he["CD2"]]
            hydro[:, hy["HB2"]], hydro[:, hy["HB3"]] = _batch_cx2h2(cb, cg, ca, _D_CH)
            hydro[:, hy["HD1"]] = _batch_cx2h1(cd1, ne1, cg, _D_CH)
            hydro[:, hy["HE1"]] = _batch_cx2h1(ne1, ce2, cd1, _D_NH)
            hydro[:, hy["HE3"]] = _batch_cx2h1(ce3, cd2, cz3, _D_CH)
            hydro[:, hy["HZ2"]] = _batch_cx2h1(cz2, ce2, ch2, _D_CH)
            hydro[:, hy["HZ3"]] = _batch_cx2h1(cz3, ce3, ch2, _D_CH)
            hydro[:, hy["HH2"]] = _batch_cx2h1(ch2, cz2, cz3, _D_CH)

        elif res_name == "TYR":
            cg, cd1, ce1, cz = (
                heavy[:, he["CG"]], heavy[:, he["CD1"]], heavy[:, he["CE1"]], heavy[:, he["CZ"]]
            )
            oh, ce2, cd2 = heavy[:, he["OH"]], heavy[:, he["CE2"]], heavy[:, he["CD2"]]
            hydro[:, hy["HB2"]], hydro[:, hy["HB3"]] = _batch_cx2h2(cb, cg, ca, _D_CH)
            hydro[:, hy["HD1"]] = _batch_cx2h1(cd1, cg, ce1, _D_CH)
            hydro[:, hy["HD2"]] = _batch_cx2h1(cd2, cg, ce2, _D_CH)
            hydro[:, hy["HE1"]] = _batch_cx2h1(ce1, cd1, cz, _D_CH)
            hydro[:, hy["HE2"]] = _batch_cx2h1(ce2, cd2, cz, _D_CH)
            hydro[:, hy["HH"]] = oh + _D_OH * _batch_u12(cg, cd1)

        elif res_name == "VAL":
            cg1, cg2 = heavy[:, he["CG1"]], heavy[:, he["CG2"]]
            hb = _batch_cx3h1(ca, cg1, cg2, cb, _D_CH)
            hg11 = cg1 + _D_CH * _batch_u12(hb, cb)
            hg21 = cg2 + _D_CH * _batch_u12(hb, cb)
            hydro[:, hy["HB"]] = hb
            hydro[:, hy["HG11"]] = hg11
            hydro[:, hy["HG12"]], hydro[:, hy["HG13"]] = _batch_cx2h2(cg1, hg11, cb, _D_CH)
            hydro[:, hy["HG21"]] = hg21
            hydro[:, hy["HG22"]], hydro[:, hy["HG23"]] = _batch_cx2h2(cg2, cb, hg21, _D_CH)

    # Backbone N-H / N-terminal hydrogens
    is_nter = (system.loc_types[idxs] & _NTER_FLAG) != 0
    if np.any(is_nter):
        ni_all = np.flatnonzero(is_nter)
        is_capped = (
            np.array([int(idxs[pos]) in ace_c_idx for pos in ni_all.tolist()], dtype=bool)
            if ace_c_idx
            else np.zeros(len(ni_all), dtype=bool)
        )
        ni, ni_capped = ni_all[~is_capped], ni_all[is_capped]

        if len(ni) > 0:
            if res_name == "PRO":
                hydro[ni, hy["H1"]], hydro[ni, hy["H2"]] = _batch_cx2h2(
                    n[ni], ca[ni], heavy[ni, he["CD"]], _D_NH
                )
            else:
                ref_h = hydro[ni, hy["HA2"]] if res_name == "GLY" else hydro[ni, hy["HA"]]
                h1 = n[ni] + _D_NH * _batch_u12(ref_h, ca[ni])
                h2, h3 = _batch_cx2h2(n[ni], h1, ca[ni], _D_NH)
                hydro[ni, hy["H1"]], hydro[ni, hy["H2"]], hydro[ni, hy["H3"]] = h1, h2, h3

        if len(ni_capped) > 0 and res_name != "PRO" and system.hetatm_records:
            assert ace_c_idx is not None
            recs = [system.hetatm_records[ace_c_idx[int(idxs[pos])]] for pos in ni_capped.tolist()]
            ace_c_coords = np.array([[r.x, r.y, r.z] for r in recs], dtype=np.float32)
            hydro[ni_capped, hy["H"]] = _batch_cx2h1(
                n[ni_capped], ca[ni_capped], ace_c_coords, _D_NH
            )

    if res_name != "PRO" and np.any(~is_nter):
        mi = np.flatnonzero(~is_nter)
        global_mi = idxs[mi]
        valid_prev = (global_mi > 0) & (
            system.chain_ids[np.maximum(global_mi - 1, 0)] == system.chain_ids[global_mi]
        )
        if np.any(valid_prev):
            v_local, v_global = mi[valid_prev], global_mi[valid_prev]
            hydro[v_local, hy["H"]] = _batch_cx2h1(
                n[v_local], ca[v_local], system.heavy_coordinates[v_global - 1, _C_SLOT], _D_NH
            )

    system.hydrogen_coordinates[idxs] = hydro


def update_hydrogen_coordinates(
    system: System,
    residue_indexes: Sequence[int] | NDArray | None = None,
    disulfide_residues: AbstractSet[int] | None = None,
    *,
    place_oxt: bool = True,
    overwrite_masked_oxt: bool = True,
    terminal_caps: TerminalCaps | None = None,
) -> list[int]:
    """Place idealized hydrogens (and optionally OXT) for masked or specified residues.

    Returns the sorted list of all residue indices whose coordinates were updated
    (including follower amide-H residues and synchronized disulfide CYS partners).
    """
    num_residues = len(system)
    if num_residues == 0:
        return []

    primary_arr = _resolve_target_indexes(num_residues, residue_indexes)
    if len(primary_arr) == 0:
        return []
    active_primary = primary_arr[system.heavy_mask[primary_arr] | system.hydrogen_mask[primary_arr]]
    active_set = set(active_primary.tolist())
    follower_source = active_set if (active_set or residue_indexes is None) else set(primary_arr.tolist())
    follower_list = sorted({i + 1 for i in follower_source if i + 1 < num_residues} - active_set)

    caps = terminal_caps if terminal_caps is not None else detect_terminal_caps(system)
    has_cys = len(active_primary) > 0 and bool(np.any(system.residue_types[active_primary] == _CYS_TYPE))
    disulfide_set: AbstractSet[int] = (
        disulfide_residues
        if disulfide_residues is not None
        else (detect_disulfide_residues(system) if has_cys else frozenset())
    )
    # Synchronize disulfide partner CYS HG atoms so OpenMM CYX never desyncs
    extra_cys_partners = (
        sync_cys_hg_for_residues(
            system, np.flatnonzero(system.residue_types == _CYS_TYPE), disulfide_set, skip_residues=active_set
        )
        if has_cys
        else []
    )

    # Vectorized placement grouped by residue type (<= 20 batches regardless of system size)
    if len(active_primary) > 0:
        res_types_active = system.residue_types[active_primary]
        for r_type in np.unique(res_types_active).tolist():
            _place_sidechain_hydrogens_for_type(
                system,
                RESIDUE_TYPE_DECODER[r_type],
                active_primary[res_types_active == r_type],
                disulfide_set,
                ace_c_idx=caps.ace_c_idx,
            )

    # Update follower amide H whenever residue i moved (even if follower i+1 was unmasked!)
    updated_followers: list[int] = []
    if follower_list:
        f_arr = np.asarray(follower_list, dtype=np.intp)
        valid_f = (
            ((system.loc_types[f_arr] & _NTER_FLAG) == 0)
            & (f_arr > 0)
            & (system.chain_ids[np.maximum(f_arr - 1, 0)] == system.chain_ids[f_arr])
            & (system.residue_types[f_arr] != _PRO_TYPE)
        )
        if np.any(valid_f):
            f_cand = f_arr[valid_f]
            # Update if masked OR if the follower already has finite hydrogens (prevents stale amide H)
            has_h = np.isfinite(system.hydrogen_coordinates[f_cand]).any(axis=(1, 2))
            should_upd = system.heavy_mask[f_cand] | system.hydrogen_mask[f_cand] | has_h
            if np.any(should_upd):
                f_upd = f_cand[should_upd]
                hc = system.heavy_coordinates
                # Amide H is slot 3 for every non-PRO amino acid
                system.hydrogen_coordinates[f_upd, 3] = _batch_cx2h1(
                    hc[f_upd, _N_SLOT], hc[f_upd, _CA_SLOT], hc[f_upd - 1, _C_SLOT], _D_NH
                )
                updated_followers = f_upd.tolist()

    if place_oxt:
        place_oxt_atoms(
            system,
            residue_indexes=residue_indexes,
            overwrite_masked=overwrite_masked_oxt,
            terminal_caps=caps,
        )

    return sorted(set(active_primary.tolist()) | set(updated_followers) | set(extra_cys_partners))


def calculate_num_chiral_centers(system: System) -> int:
    if len(system) == 0:
        return 0
    rt = system.residue_types
    return int(
        np.count_nonzero(rt != _GLY_TYPE)
        + np.count_nonzero((rt == RESIDUE_TYPE_ENCODER["ILE"]) | (rt == RESIDUE_TYPE_ENCODER["THR"]))
    )


def find_incorrect_chiral_centers(
    system: System,
    residue_indexes: Sequence[int] | NDArray | None = None,
) -> tuple[list[tuple[int, str]], int]:
    """Check CA (L-form), ILE CB (3S), and THR CB (3R) tetrahedral chirality.

    Non-finite (NaN) coordinates and degenerate planar centers (signed volume == 0)
    are consistently flagged as chirality errors.
    """
    num_residues = len(system)
    target = _resolve_target_indexes(num_residues, residue_indexes) if num_residues else np.empty(0, dtype=np.intp)
    if len(target) == 0:
        return [], 0

    incorrect: list[tuple[int, str]] = []
    res_types = system.residue_types[target]
    heavy = system.heavy_coordinates
    ile_e, thr_e = HEAVY_ATOM_TYPE_ENCODER["ILE"], HEAVY_ATOM_TYPE_ENCODER["THR"]
    checks = (
        (target[res_types != _GLY_TYPE], "CA", 5, _N_SLOT, _C_SLOT, _CA_SLOT, False),
        (target[res_types == RESIDUE_TYPE_ENCODER["ILE"]], "CB", ile_e["CG2"], _CA_SLOT, ile_e["CG1"], ile_e["CB"], False),
        (target[res_types == RESIDUE_TYPE_ENCODER["THR"]], "CB", thr_e["CG2"], thr_e["OG1"], _CA_SLOT, thr_e["CB"], True),
    )
    for idxs, label, s0, s1, s2, s3, reject_nonneg in checks:
        if len(idxs) == 0:
            continue
        p3 = heavy[idxs, s3]
        judge = np.einsum("ij,ij->i", heavy[idxs, s0] - p3, np.cross(heavy[idxs, s1] - p3, heavy[idxs, s2] - p3))
        bad = (~np.isfinite(judge)) | (judge >= 0.0 if reject_nonneg else judge <= 0.0)
        incorrect.extend((idx, label) for idx in idxs[bad].tolist())

    incorrect.sort(key=lambda item: (item[0], item[1]))
    return incorrect, len(incorrect)


def _dihedral_degrees(
    p0: NDArray[np.float32],
    p1: NDArray[np.float32],
    p2: NDArray[np.float32],
    p3: NDArray[np.float32],
) -> NDArray[np.float64]:
    b0, b1, b2 = (p0 - p1).astype(np.float64), (p2 - p1).astype(np.float64), (p3 - p2).astype(np.float64)
    b1_norm = np.linalg.norm(b1, axis=-1, keepdims=True)
    b1_u = np.divide(b1, b1_norm, out=np.zeros_like(b1), where=b1_norm > _NORM_EPS)
    v = b0 - np.sum(b0 * b1_u, axis=-1, keepdims=True) * b1_u
    w = b2 - np.sum(b2 * b1_u, axis=-1, keepdims=True) * b1_u
    return np.degrees(np.arctan2(np.sum(np.cross(b1_u, v) * w, axis=-1), np.sum(v * w, axis=-1)))


def calculate_num_peptide_bonds(system: System) -> int:
    return int(np.count_nonzero(peptide_linked_mask(system)))


def find_peptide_geometry_errors(
    system: System,
    residue_indexes: Sequence[int] | NDArray | None = None,
    *,
    min_cn: float = PEPTIDE_CN_MIN,
    max_cn: float = PEPTIDE_CN_MAX,
    cis_omega_deg: float = PEPTIDE_CIS_OMEGA_DEG,
    peptide_linked: NDArray[np.bool_] | None = None,
) -> list[tuple[int, int, str]]:
    """Detect inter-residue C[i]-N[i+1] length outliers and non-Pro cis peptide bonds."""
    n = len(system)
    if n < 2:
        return []

    if residue_indexes is not None:
        dirty = {int(i) for i in residue_indexes if 0 <= int(i) < n}
        raw_arr = np.asarray(
            sorted({i for i in dirty if i + 1 < n} | {i - 1 for i in dirty if i > 0}),
            dtype=np.intp,
        )
        if len(raw_arr) == 0:
            return []
        is_linked = (
            peptide_linked[raw_arr]
            if peptide_linked is not None
            else (
                (system.chain_ids[raw_arr] == system.chain_ids[raw_arr + 1])
                & ((system.loc_types[raw_arr] & _CTER_FLAG) == 0)
                & ((system.loc_types[raw_arr + 1] & _NTER_FLAG) == 0)
            )
        )
        prev_idx = raw_arr[is_linked]
    else:
        prev_idx = np.flatnonzero(peptide_linked if peptide_linked is not None else peptide_linked_mask(system))
    if len(prev_idx) == 0:
        return []

    next_idx = prev_idx + 1
    hc = system.heavy_coordinates
    ca0, c0 = hc[prev_idx, _CA_SLOT], hc[prev_idx, _C_SLOT]
    n1, ca1 = hc[next_idx, _N_SLOT], hc[next_idx, _CA_SLOT]
    cn_dist = np.linalg.norm(n1 - c0, axis=-1)
    omega = _dihedral_degrees(ca0, c0, n1, ca1)
    next_is_pro = system.residue_types[next_idx] == _PRO_TYPE

    errors: list[tuple[int, int, str]] = []
    for p_i, n_i, dist, om, is_pro in zip(
        prev_idx.tolist(), next_idx.tolist(), cn_dist.tolist(), omega.tolist(), next_is_pro.tolist(), strict=True
    ):
        if not np.isfinite(dist) or dist < min_cn or dist > max_cn:
            errors.append((p_i, n_i, f"cn_length:{dist:.2f}"))
        elif (not is_pro) and np.isfinite(om) and abs(om) < cis_omega_deg:
            errors.append((p_i, n_i, f"cis_omega:{om:.1f}"))
    return errors


def find_bond_length_errors(
    system: System,
    residue_indexes: Sequence[int] | NDArray | None = None,
    *,
    min_length: float = BOND_LENGTH_MIN,
    max_length: float = BOND_LENGTH_MAX,
    max_sulfur_length: float = BOND_LENGTH_SULFUR_MAX,
) -> list[tuple[int, str]]:
    """Detect missing/non-finite or out-of-range intra-residue heavy-heavy covalent bonds."""
    num_residues = len(system)
    target_arr = _resolve_target_indexes(num_residues, residue_indexes) if num_residues else np.empty(0, dtype=np.intp)
    if len(target_arr) == 0:
        return []

    errors: list[tuple[int, str]] = []
    heavy = system.heavy_coordinates
    res_types_t = system.residue_types[target_arr]
    loc_types_t = system.loc_types[target_arr]

    for r_type in np.unique(res_types_t).tolist():
        mask_r = res_types_t == r_type
        sub_idxs = target_arr[mask_r]
        a1, a2, is_oxt, is_sulfur, labels = _BOND_TABLES_BY_TYPE[r_type]
        coords = heavy[sub_idxs]
        has_oxt = ((loc_types_t[mask_r] & _CTER_FLAG) != 0) & np.isfinite(coords[:, _OXT_SLOT]).all(axis=-1)
        # Skip OXT bonds unless C-terminal with finite OXT
        active = (~is_oxt[None, :]) | has_oxt[:, None]
        p1, p2 = coords[:, a1, :], coords[:, a2, :]
        both_fin = np.isfinite(p1).all(axis=-1) & np.isfinite(p2).all(axis=-1)

        if np.any(nan_bad := active & (~both_fin)):
            rows, cols = np.nonzero(nan_bad)
            errors.extend(
                (int(sub_idxs[k]), f"{labels[b]}:nan")
                for k, b in zip(rows.tolist(), cols.tolist(), strict=True)
            )
        if np.any(check_len := active & both_fin):
            diff = p2.astype(np.float64) - p1.astype(np.float64)
            dist = np.sqrt(np.sum(diff * diff, axis=-1))
            hi_bounds = np.where(is_sulfur, max_sulfur_length, max_length)[None, :]
            if np.any(len_bad := check_len & ((~np.isfinite(dist)) | (dist < min_length) | (dist > hi_bounds))):
                rows, cols = np.nonzero(len_bad)
                errors.extend(
                    (int(sub_idxs[k]), f"{labels[b]}:{float(dist[k, b]):.2f}")
                    for k, b in zip(rows.tolist(), cols.tolist(), strict=True)
                )

    errors.sort(key=lambda item: (item[0], item[1]))
    return errors


def find_unfixable_peptide_bonds(
    system: System,
    max_ca_ca: float = 5.0,
) -> set[tuple[int, int]]:
    """Detect linked peptide pairs ``(i, i + 1)`` whose CA-CA distance exceeds ``max_ca_ca`` Å."""
    idxs = np.flatnonzero(peptide_linked_mask(system))
    if len(idxs) == 0:
        return set()
    ca0, ca1 = system.heavy_coordinates[idxs, _CA_SLOT], system.heavy_coordinates[idxs + 1, _CA_SLOT]
    fin = np.isfinite(ca0).all(axis=-1) & np.isfinite(ca1).all(axis=-1)
    if not np.any(fin):
        return set()
    diff = ca1[fin].astype(np.float64) - ca0[fin].astype(np.float64)
    dists = np.sqrt(np.sum(diff * diff, axis=-1))
    return {(int(i), int(i + 1)) for i in idxs[fin][dists > max_ca_ca].tolist()}


__all__ = [
    "CHIRAL_CENTERS",
    "CHIRAL_CENTER_SPECS",
    "COS5475",
    "PEPTIDE_CIS_OMEGA_DEG",
    "PEPTIDE_CN_MAX",
    "PEPTIDE_CN_MIN",
    "SIN5475",
    "calculate_cx2h1",
    "calculate_cx2h2",
    "calculate_cx3h1",
    "calculate_num_chiral_centers",
    "calculate_num_peptide_bonds",
    "calculate_u12",
    "find_bond_length_errors",
    "find_incorrect_chiral_centers",
    "find_peptide_geometry_errors",
    "find_unfixable_peptide_bonds",
    "place_oxt_atoms",
    "sync_cys_hg_for_residues",
    "update_hydrogen_coordinates",
]
