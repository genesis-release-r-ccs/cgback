import math
from collections.abc import Sequence
from collections.abc import Set as AbstractSet

import numpy as np
from numpy.typing import NDArray

from cgback.system import System
from cgback.topology import (
    BACKBONE_ATOM_TYPE_ENCODER,
    CHIRAL_CENTER_SPECS,
    CHIRAL_CENTERS,
    ELEMENT_XH_BOND_LENGTHS,
    HEAVY_ATOM_TYPE_ENCODER,
    HYDROGEN_ATOM_TYPE_ENCODER,
    LOC_TYPE_ENCODER,
    RESIDUE_TYPE_DECODER,
    RESIDUE_TYPE_ENCODER,
    detect_disulfide_residues,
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


def _orthogonal_unit(u: NDArray) -> NDArray:
    axis = (
        np.array([1.0, 0.0, 0.0], dtype=u.dtype)
        if abs(float(u[0])) < 0.9
        else np.array([0.0, 1.0, 0.0], dtype=u.dtype)
    )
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
    if norm1 <= _NORM_EPS:
        u1 = _orthogonal_unit(u12)
    else:
        u1 = a1 / norm1

    a2 = np.cross(u12, u13)
    norm2 = float(np.linalg.norm(a2))
    if norm2 <= _NORM_EPS:
        u2 = _orthogonal_unit(u1)
    else:
        u2 = a2 / norm2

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
    if norm <= _NORM_EPS:
        u1 = _orthogonal_unit(u12)
    else:
        u1 = a1 / norm
    return r1 + d * u1


def _place_residue_hydrogens(
    system: System, idx: int, disulfide_set: AbstractSet[int]
) -> None:
    if not (system.heavy_mask[idx] or system.hydrogen_mask[idx]):
        return

    residue_type = int(system.residue_types[idx])
    loc_type = int(system.loc_types[idx])
    heavy_coordinates = system.heavy_coordinates[idx]
    hydrogen_coordinates = system.hydrogen_coordinates[idx]

    residue_name = RESIDUE_TYPE_DECODER[residue_type]
    heavy_enc = HEAVY_ATOM_TYPE_ENCODER[residue_name]
    h_enc = HYDROGEN_ATOM_TYPE_ENCODER[residue_name]

    n = heavy_coordinates[_N_SLOT]
    ca = heavy_coordinates[_CA_SLOT]
    c = heavy_coordinates[_C_SLOT]

    # Histidine protonation flags (must be read before clearing)
    if residue_name == "HIS":
        his_hd1_flag = not np.isnan(hydrogen_coordinates[h_enc["HD1"]]).all()
        his_he2_flag = not np.isnan(hydrogen_coordinates[h_enc["HE2"]]).all()
        if not his_hd1_flag and not his_he2_flag:
            his_hd1_flag = True
    else:
        his_hd1_flag = False
        his_he2_flag = False

    # Initialize positions
    hydrogen_coordinates.fill(np.nan)

    # Add HA
    ha = None
    cb = None
    if residue_type != _GLY_TYPE:
        cb = heavy_coordinates[heavy_enc["CB"]]
        ha = calculate_cx3h1(cb, c, n, ca, _D_CH)
        hydrogen_coordinates[h_enc["HA"]] = ha

    if residue_name == "ALA":
        hb3 = cb + _D_CH * calculate_u12(ha, ca)
        hb1, hb2 = calculate_cx2h2(cb, hb3, ca, _D_CH)

        hydrogen_coordinates[h_enc["HB1"]] = hb1
        hydrogen_coordinates[h_enc["HB2"]] = hb2
        hydrogen_coordinates[h_enc["HB3"]] = hb3

    elif residue_name == "ARG":
        cg = heavy_coordinates[heavy_enc["CG"]]
        cd = heavy_coordinates[heavy_enc["CD"]]
        ne = heavy_coordinates[heavy_enc["NE"]]
        cz = heavy_coordinates[heavy_enc["CZ"]]
        nh1 = heavy_coordinates[heavy_enc["NH1"]]
        nh2 = heavy_coordinates[heavy_enc["NH2"]]

        hb2, hb3 = calculate_cx2h2(cb, cg, ca, _D_CH)
        hg2, hg3 = calculate_cx2h2(cg, cb, cd, _D_CH)
        hd2, hd3 = calculate_cx2h2(cd, cg, ne, _D_CH)
        he = calculate_cx2h1(ne, cz, cd, _D_NH)
        hh11 = nh1 + _D_NH * calculate_u12(nh2, cz)
        hh12 = nh1 + _D_NH * calculate_u12(ne, cz)
        hh21 = nh2 + _D_NH * calculate_u12(nh1, cz)
        hh22 = nh2 + _D_NH * calculate_u12(ne, cz)

        hydrogen_coordinates[h_enc["HB2"]] = hb2
        hydrogen_coordinates[h_enc["HB3"]] = hb3
        hydrogen_coordinates[h_enc["HG2"]] = hg2
        hydrogen_coordinates[h_enc["HG3"]] = hg3
        hydrogen_coordinates[h_enc["HD2"]] = hd2
        hydrogen_coordinates[h_enc["HD3"]] = hd3
        hydrogen_coordinates[h_enc["HE"]] = he
        hydrogen_coordinates[h_enc["HH11"]] = hh11
        hydrogen_coordinates[h_enc["HH12"]] = hh12
        hydrogen_coordinates[h_enc["HH21"]] = hh21
        hydrogen_coordinates[h_enc["HH22"]] = hh22

    elif residue_name == "ASN":
        cg = heavy_coordinates[heavy_enc["CG"]]
        od1 = heavy_coordinates[heavy_enc["OD1"]]
        nd2 = heavy_coordinates[heavy_enc["ND2"]]

        hb2, hb3 = calculate_cx2h2(cb, cg, ca, _D_CH)
        hd21 = nd2 + _D_NH * calculate_u12(cb, cg)
        hd22 = nd2 + _D_NH * calculate_u12(od1, cg)

        hydrogen_coordinates[h_enc["HB2"]] = hb2
        hydrogen_coordinates[h_enc["HB3"]] = hb3
        hydrogen_coordinates[h_enc["HD21"]] = hd21
        hydrogen_coordinates[h_enc["HD22"]] = hd22

    elif residue_name == "ASP":
        cg = heavy_coordinates[heavy_enc["CG"]]
        hb2, hb3 = calculate_cx2h2(cb, cg, ca, _D_CH)

        hydrogen_coordinates[h_enc["HB2"]] = hb2
        hydrogen_coordinates[h_enc["HB3"]] = hb3

    elif residue_name == "CYS":
        sg = heavy_coordinates[heavy_enc["SG"]]
        hb2, hb3 = calculate_cx2h2(cb, sg, ca, _D_CH)

        hydrogen_coordinates[h_enc["HB2"]] = hb2
        hydrogen_coordinates[h_enc["HB3"]] = hb3
        if idx not in disulfide_set:
            hg = sg + _D_SH * calculate_u12(ca, cb)
            hydrogen_coordinates[h_enc["HG"]] = hg

    elif residue_name == "GLN":
        cg = heavy_coordinates[heavy_enc["CG"]]
        cd = heavy_coordinates[heavy_enc["CD"]]
        oe1 = heavy_coordinates[heavy_enc["OE1"]]
        ne2 = heavy_coordinates[heavy_enc["NE2"]]

        hb2, hb3 = calculate_cx2h2(cb, cg, ca, _D_CH)
        hg2, hg3 = calculate_cx2h2(cg, cb, cd, _D_CH)
        he21 = ne2 + _D_NH * calculate_u12(cg, cd)
        he22 = ne2 + _D_NH * calculate_u12(oe1, cd)

        hydrogen_coordinates[h_enc["HB2"]] = hb2
        hydrogen_coordinates[h_enc["HB3"]] = hb3
        hydrogen_coordinates[h_enc["HG2"]] = hg2
        hydrogen_coordinates[h_enc["HG3"]] = hg3
        hydrogen_coordinates[h_enc["HE21"]] = he21
        hydrogen_coordinates[h_enc["HE22"]] = he22

    elif residue_name == "GLU":
        cg = heavy_coordinates[heavy_enc["CG"]]
        cd = heavy_coordinates[heavy_enc["CD"]]

        hb2, hb3 = calculate_cx2h2(cb, cg, ca, _D_CH)
        hg2, hg3 = calculate_cx2h2(cg, cb, cd, _D_CH)

        hydrogen_coordinates[h_enc["HB2"]] = hb2
        hydrogen_coordinates[h_enc["HB3"]] = hb3
        hydrogen_coordinates[h_enc["HG2"]] = hg2
        hydrogen_coordinates[h_enc["HG3"]] = hg3

    elif residue_name == "GLY":
        ha2, ha3 = calculate_cx2h2(ca, n, c, _D_CH)

        hydrogen_coordinates[h_enc["HA2"]] = ha2
        hydrogen_coordinates[h_enc["HA3"]] = ha3

    elif residue_name == "HIS":
        cg = heavy_coordinates[heavy_enc["CG"]]
        nd1 = heavy_coordinates[heavy_enc["ND1"]]
        ce1 = heavy_coordinates[heavy_enc["CE1"]]
        ne2 = heavy_coordinates[heavy_enc["NE2"]]
        cd2 = heavy_coordinates[heavy_enc["CD2"]]

        hb2, hb3 = calculate_cx2h2(cb, cg, ca, _D_CH)
        hd1 = calculate_cx2h1(nd1, cg, ce1, _D_NH)
        he1 = calculate_cx2h1(ce1, nd1, ne2, _D_CH)
        hd2 = calculate_cx2h1(cd2, cg, ne2, _D_CH)
        he2 = calculate_cx2h1(ne2, cd2, ce1, _D_NH)

        hydrogen_coordinates[h_enc["HB2"]] = hb2
        hydrogen_coordinates[h_enc["HB3"]] = hb3
        hydrogen_coordinates[h_enc["HE1"]] = he1
        hydrogen_coordinates[h_enc["HD2"]] = hd2
        if his_hd1_flag:
            hydrogen_coordinates[h_enc["HD1"]] = hd1
        if his_he2_flag:
            hydrogen_coordinates[h_enc["HE2"]] = he2

    elif residue_name == "ILE":
        cg1 = heavy_coordinates[heavy_enc["CG1"]]
        cd1 = heavy_coordinates[heavy_enc["CD1"]]
        cg2 = heavy_coordinates[heavy_enc["CG2"]]

        hb = calculate_cx3h1(ca, cg2, cg1, cb, _D_CH)
        hg12, hg13 = calculate_cx2h2(cg1, cd1, cb, _D_CH)
        hg21 = cg2 + _D_CH * calculate_u12(hb, cb)
        hg22, hg23 = calculate_cx2h2(cg2, cb, hg21, _D_CH)
        hd11 = cd1 + _D_CH * calculate_u12(cb, cg1)
        hd12, hd13 = calculate_cx2h2(cd1, cg1, hd11, _D_CH)

        hydrogen_coordinates[h_enc["HB"]] = hb
        hydrogen_coordinates[h_enc["HG12"]] = hg12
        hydrogen_coordinates[h_enc["HG13"]] = hg13
        hydrogen_coordinates[h_enc["HG21"]] = hg21
        hydrogen_coordinates[h_enc["HG22"]] = hg22
        hydrogen_coordinates[h_enc["HG23"]] = hg23
        hydrogen_coordinates[h_enc["HD11"]] = hd11
        hydrogen_coordinates[h_enc["HD12"]] = hd12
        hydrogen_coordinates[h_enc["HD13"]] = hd13

    elif residue_name == "LEU":
        cg = heavy_coordinates[heavy_enc["CG"]]
        cd1 = heavy_coordinates[heavy_enc["CD1"]]
        cd2 = heavy_coordinates[heavy_enc["CD2"]]

        hb2, hb3 = calculate_cx2h2(cb, cg, ca, _D_CH)
        hg = calculate_cx3h1(cb, cd1, cd2, cg, _D_CH)
        hd11 = cd1 + _D_CH * calculate_u12(hg, cg)
        hd12, hd13 = calculate_cx2h2(cd1, hd11, cg, _D_CH)
        hd21 = cd2 + _D_CH * calculate_u12(hg, cg)
        hd22, hd23 = calculate_cx2h2(cd2, hd21, cg, _D_CH)

        hydrogen_coordinates[h_enc["HB2"]] = hb2
        hydrogen_coordinates[h_enc["HB3"]] = hb3
        hydrogen_coordinates[h_enc["HG"]] = hg
        hydrogen_coordinates[h_enc["HD11"]] = hd11
        hydrogen_coordinates[h_enc["HD12"]] = hd12
        hydrogen_coordinates[h_enc["HD13"]] = hd13
        hydrogen_coordinates[h_enc["HD21"]] = hd21
        hydrogen_coordinates[h_enc["HD22"]] = hd22
        hydrogen_coordinates[h_enc["HD23"]] = hd23

    elif residue_name == "LYS":
        cg = heavy_coordinates[heavy_enc["CG"]]
        cd = heavy_coordinates[heavy_enc["CD"]]
        ce = heavy_coordinates[heavy_enc["CE"]]
        nz = heavy_coordinates[heavy_enc["NZ"]]

        hb2, hb3 = calculate_cx2h2(cb, cg, ca, _D_CH)
        hg2, hg3 = calculate_cx2h2(cg, cb, cd, _D_CH)
        hd2, hd3 = calculate_cx2h2(cd, cg, ce, _D_CH)
        he2, he3 = calculate_cx2h2(ce, cd, nz, _D_CH)
        hz1 = nz + _D_NH * calculate_u12(cd, ce)
        hz2, hz3 = calculate_cx2h2(nz, hz1, ce, _D_NH)

        hydrogen_coordinates[h_enc["HB2"]] = hb2
        hydrogen_coordinates[h_enc["HB3"]] = hb3
        hydrogen_coordinates[h_enc["HG2"]] = hg2
        hydrogen_coordinates[h_enc["HG3"]] = hg3
        hydrogen_coordinates[h_enc["HD2"]] = hd2
        hydrogen_coordinates[h_enc["HD3"]] = hd3
        hydrogen_coordinates[h_enc["HE2"]] = he2
        hydrogen_coordinates[h_enc["HE3"]] = he3
        hydrogen_coordinates[h_enc["HZ1"]] = hz1
        hydrogen_coordinates[h_enc["HZ2"]] = hz2
        hydrogen_coordinates[h_enc["HZ3"]] = hz3

    elif residue_name == "MET":
        cg = heavy_coordinates[heavy_enc["CG"]]
        sd = heavy_coordinates[heavy_enc["SD"]]
        ce = heavy_coordinates[heavy_enc["CE"]]

        hb2, hb3 = calculate_cx2h2(cb, cg, ca, _D_CH)
        hg2, hg3 = calculate_cx2h2(cg, cb, sd, _D_CH)
        he1 = ce + _D_CH * calculate_u12(cg, sd)
        he2, he3 = calculate_cx2h2(ce, he1, sd, _D_CH)

        hydrogen_coordinates[h_enc["HB2"]] = hb2
        hydrogen_coordinates[h_enc["HB3"]] = hb3
        hydrogen_coordinates[h_enc["HG2"]] = hg2
        hydrogen_coordinates[h_enc["HG3"]] = hg3
        hydrogen_coordinates[h_enc["HE1"]] = he1
        hydrogen_coordinates[h_enc["HE2"]] = he2
        hydrogen_coordinates[h_enc["HE3"]] = he3

    elif residue_name == "PHE":
        cg = heavy_coordinates[heavy_enc["CG"]]
        cd1 = heavy_coordinates[heavy_enc["CD1"]]
        ce1 = heavy_coordinates[heavy_enc["CE1"]]
        cz = heavy_coordinates[heavy_enc["CZ"]]
        ce2 = heavy_coordinates[heavy_enc["CE2"]]
        cd2 = heavy_coordinates[heavy_enc["CD2"]]

        hb2, hb3 = calculate_cx2h2(cb, cg, ca, _D_CH)
        hd1 = cd1 + _D_CH * calculate_u12(cd2, cg)
        hd2 = cd2 + _D_CH * calculate_u12(cd1, cg)
        he1 = ce1 + _D_CH * calculate_u12(cg, cd1)
        he2 = ce2 + _D_CH * calculate_u12(cg, cd2)
        hz = cz + _D_CH * calculate_u12(cb, cg)

        hydrogen_coordinates[h_enc["HB2"]] = hb2
        hydrogen_coordinates[h_enc["HB3"]] = hb3
        hydrogen_coordinates[h_enc["HD1"]] = hd1
        hydrogen_coordinates[h_enc["HD2"]] = hd2
        hydrogen_coordinates[h_enc["HE1"]] = he1
        hydrogen_coordinates[h_enc["HE2"]] = he2
        hydrogen_coordinates[h_enc["HZ"]] = hz

    elif residue_name == "PRO":
        cg = heavy_coordinates[heavy_enc["CG"]]
        cd = heavy_coordinates[heavy_enc["CD"]]

        hb2, hb3 = calculate_cx2h2(cb, cg, ca, _D_CH)
        hg2, hg3 = calculate_cx2h2(cg, cb, cd, _D_CH)
        hd2, hd3 = calculate_cx2h2(cd, cg, n, _D_CH)

        hydrogen_coordinates[h_enc["HB2"]] = hb2
        hydrogen_coordinates[h_enc["HB3"]] = hb3
        hydrogen_coordinates[h_enc["HG2"]] = hg2
        hydrogen_coordinates[h_enc["HG3"]] = hg3
        hydrogen_coordinates[h_enc["HD2"]] = hd2
        hydrogen_coordinates[h_enc["HD3"]] = hd3

    elif residue_name == "SER":
        og = heavy_coordinates[heavy_enc["OG"]]

        hb2, hb3 = calculate_cx2h2(cb, og, ca, _D_CH)
        hg = og + _D_OH * calculate_u12(ca, cb)

        hydrogen_coordinates[h_enc["HB2"]] = hb2
        hydrogen_coordinates[h_enc["HB3"]] = hb3
        hydrogen_coordinates[h_enc["HG"]] = hg

    elif residue_name == "THR":
        og1 = heavy_coordinates[heavy_enc["OG1"]]
        cg2 = heavy_coordinates[heavy_enc["CG2"]]

        hb = calculate_cx3h1(ca, cg2, og1, cb, _D_CH)
        hg1 = og1 + _D_OH * calculate_u12(ca, cb)
        hg21 = cg2 + _D_CH * calculate_u12(ca, cb)
        hg22, hg23 = calculate_cx2h2(cg2, hg21, cb, _D_CH)

        hydrogen_coordinates[h_enc["HB"]] = hb
        hydrogen_coordinates[h_enc["HG1"]] = hg1
        hydrogen_coordinates[h_enc["HG21"]] = hg21
        hydrogen_coordinates[h_enc["HG22"]] = hg22
        hydrogen_coordinates[h_enc["HG23"]] = hg23

    elif residue_name == "TRP":
        cg = heavy_coordinates[heavy_enc["CG"]]
        cd1 = heavy_coordinates[heavy_enc["CD1"]]
        ne1 = heavy_coordinates[heavy_enc["NE1"]]
        ce2 = heavy_coordinates[heavy_enc["CE2"]]
        cz2 = heavy_coordinates[heavy_enc["CZ2"]]
        ch2 = heavy_coordinates[heavy_enc["CH2"]]
        cz3 = heavy_coordinates[heavy_enc["CZ3"]]
        ce3 = heavy_coordinates[heavy_enc["CE3"]]
        cd2 = heavy_coordinates[heavy_enc["CD2"]]

        hb2, hb3 = calculate_cx2h2(cb, cg, ca, _D_CH)
        hd1 = calculate_cx2h1(cd1, ne1, cg, _D_CH)
        he1 = calculate_cx2h1(ne1, ce2, cd1, _D_NH)
        he3 = ce3 + _D_CH * calculate_u12(ce2, cd2)
        hz2 = cz2 + _D_CH * calculate_u12(cd2, ce2)
        hz3 = cz3 + _D_CH * calculate_u12(cd2, ce3)
        hh2 = ch2 + _D_CH * calculate_u12(ce3, cz3)

        hydrogen_coordinates[h_enc["HB2"]] = hb2
        hydrogen_coordinates[h_enc["HB3"]] = hb3
        hydrogen_coordinates[h_enc["HD1"]] = hd1
        hydrogen_coordinates[h_enc["HE1"]] = he1
        hydrogen_coordinates[h_enc["HE3"]] = he3
        hydrogen_coordinates[h_enc["HZ2"]] = hz2
        hydrogen_coordinates[h_enc["HZ3"]] = hz3
        hydrogen_coordinates[h_enc["HH2"]] = hh2

    elif residue_name == "TYR":
        cg = heavy_coordinates[heavy_enc["CG"]]
        cd1 = heavy_coordinates[heavy_enc["CD1"]]
        ce1 = heavy_coordinates[heavy_enc["CE1"]]
        oh = heavy_coordinates[heavy_enc["OH"]]
        ce2 = heavy_coordinates[heavy_enc["CE2"]]
        cd2 = heavy_coordinates[heavy_enc["CD2"]]

        hb2, hb3 = calculate_cx2h2(cb, cg, ca, _D_CH)
        hd1 = cd1 + _D_CH * calculate_u12(cd2, cg)
        hd2 = cd2 + _D_CH * calculate_u12(cd1, cg)
        he1 = ce1 + _D_CH * calculate_u12(cg, cd1)
        he2 = ce2 + _D_CH * calculate_u12(cg, cd2)
        hh = oh + _D_OH * calculate_u12(cg, cd1)

        hydrogen_coordinates[h_enc["HB2"]] = hb2
        hydrogen_coordinates[h_enc["HB3"]] = hb3
        hydrogen_coordinates[h_enc["HD1"]] = hd1
        hydrogen_coordinates[h_enc["HD2"]] = hd2
        hydrogen_coordinates[h_enc["HE1"]] = he1
        hydrogen_coordinates[h_enc["HE2"]] = he2
        hydrogen_coordinates[h_enc["HH"]] = hh

    elif residue_name == "VAL":
        cg1 = heavy_coordinates[heavy_enc["CG1"]]
        cg2 = heavy_coordinates[heavy_enc["CG2"]]

        hb = calculate_cx3h1(ca, cg1, cg2, cb, _D_CH)
        hg11 = cg1 + _D_CH * calculate_u12(hb, cb)
        hg12, hg13 = calculate_cx2h2(cg1, hg11, cb, _D_CH)
        hg21 = cg2 + _D_CH * calculate_u12(hb, cb)
        hg22, hg23 = calculate_cx2h2(cg2, cb, hg21, _D_CH)

        hydrogen_coordinates[h_enc["HB"]] = hb
        hydrogen_coordinates[h_enc["HG11"]] = hg11
        hydrogen_coordinates[h_enc["HG12"]] = hg12
        hydrogen_coordinates[h_enc["HG13"]] = hg13
        hydrogen_coordinates[h_enc["HG21"]] = hg21
        hydrogen_coordinates[h_enc["HG22"]] = hg22
        hydrogen_coordinates[h_enc["HG23"]] = hg23

    # Add H to N
    if loc_type & _NTER_FLAG != 0:
        if residue_name == "PRO":
            cd = heavy_coordinates[heavy_enc["CD"]]
            h1, h2 = calculate_cx2h2(n, ca, cd, _D_NH)

            hydrogen_coordinates[h_enc["H1"]] = h1
            hydrogen_coordinates[h_enc["H2"]] = h2

        elif residue_name == "GLY":
            ha2 = hydrogen_coordinates[h_enc["HA2"]]
            h1 = n + _D_NH * calculate_u12(ha2, ca)
            h2, h3 = calculate_cx2h2(n, h1, ca, _D_NH)

            hydrogen_coordinates[h_enc["H1"]] = h1
            hydrogen_coordinates[h_enc["H2"]] = h2
            hydrogen_coordinates[h_enc["H3"]] = h3

        else:
            h1 = n + _D_NH * calculate_u12(ha, ca)
            h2, h3 = calculate_cx2h2(n, h1, ca, _D_NH)

            hydrogen_coordinates[h_enc["H1"]] = h1
            hydrogen_coordinates[h_enc["H2"]] = h2
            hydrogen_coordinates[h_enc["H3"]] = h3
    else:
        if (
            residue_name != "PRO"
            and idx > 0
            and system.chain_ids[idx - 1] == system.chain_ids[idx]
        ):
            c_prev = system.heavy_coordinates[idx - 1, _C_SLOT]
            h = calculate_cx2h1(n, ca, c_prev, _D_NH)
            hydrogen_coordinates[h_enc["H"]] = h

    # Add OXT
    if (loc_type & _CTER_FLAG != 0) and (
        system.heavy_mask[idx] or not np.isfinite(heavy_coordinates[_OXT_SLOT]).all()
    ):
        o = heavy_coordinates[_O_SLOT]
        oxt = calculate_cx2h1(c, o, ca, _D_CO_OXT)
        heavy_coordinates[_OXT_SLOT] = oxt


def update_hydrogen_coordinates(
    system: System,
    residue_indexes: Sequence[int] | NDArray | None = None,
    disulfide_residues: AbstractSet[int] | None = None,
) -> None:
    num_residues = len(system)
    if num_residues == 0:
        return

    if residue_indexes is None:
        primary_indexes: Sequence[int] = range(num_residues)
        follower_indexes: list[int] = []
    else:
        primary_set = {int(i) for i in residue_indexes if 0 <= int(i) < num_residues}
        if not primary_set:
            return
        primary_indexes = sorted(primary_set)
        follower_indexes = sorted(
            {i + 1 for i in primary_set if i + 1 < num_residues} - primary_set
        )

    if disulfide_residues is None:
        if any(int(system.residue_types[idx]) == _CYS_TYPE for idx in primary_indexes):
            disulfide_set: AbstractSet[int] = detect_disulfide_residues(system)
        else:
            disulfide_set = ()
    else:
        disulfide_set = disulfide_residues

    for idx in primary_indexes:
        _place_residue_hydrogens(system, idx, disulfide_set)

    for idx in follower_indexes:
        if not (system.heavy_mask[idx] or system.hydrogen_mask[idx]):
            continue
        if (system.loc_types[idx] & _NTER_FLAG) != 0:
            continue
        if idx <= 0 or system.chain_ids[idx - 1] != system.chain_ids[idx]:
            continue
        residue_type = int(system.residue_types[idx])
        if residue_type == _PRO_TYPE:
            continue
        residue_name = RESIDUE_TYPE_DECODER[residue_type]
        n = system.heavy_coordinates[idx, _N_SLOT]
        ca = system.heavy_coordinates[idx, _CA_SLOT]
        c_prev = system.heavy_coordinates[idx - 1, _C_SLOT]
        h = calculate_cx2h1(n, ca, c_prev, _D_NH)
        system.hydrogen_coordinates[idx, HYDROGEN_ATOM_TYPE_ENCODER[residue_name]["H"]] = h


def calculate_num_chiral_centers(system: System) -> int:
    return sum(
        len(CHIRAL_CENTERS[RESIDUE_TYPE_DECODER[int(residue_type)]])
        for residue_type in system.residue_types
    )


def find_incorrect_chiral_centers(
    system: System,
    residue_indexes: Sequence[int] | NDArray | None = None,
) -> tuple[list[tuple[int, str]], int]:
    incorrect_chiral_centers: list[tuple[int, str]] = []
    num_chiral_centers_with_wrong_chirality = 0
    num_residues = len(system)
    target_indexes = (
        range(num_residues)
        if residue_indexes is None
        else sorted({int(i) for i in residue_indexes if 0 <= int(i) < num_residues})
    )

    for idx in target_indexes:
        residue_type = int(system.residue_types[idx])
        residue_name = RESIDUE_TYPE_DECODER[residue_type]
        specs = CHIRAL_CENTER_SPECS[residue_name]
        if not specs:
            continue
        heavy_coordinates = system.heavy_coordinates[idx]
        heavy_enc = HEAVY_ATOM_TYPE_ENCODER[residue_name]
        for center_name, (a0, a1, a2, a3), op in specs:
            p0 = heavy_coordinates[heavy_enc[a0]]
            p1 = heavy_coordinates[heavy_enc[a1]]
            p2 = heavy_coordinates[heavy_enc[a2]]
            p3 = heavy_coordinates[heavy_enc[a3]]
            judge = float(np.dot(p0 - p3, np.cross(p1 - p3, p2 - p3)))
            if (judge < 0.0) if op == "<" else (judge >= 0.0):
                num_chiral_centers_with_wrong_chirality += 1
                incorrect_chiral_centers.append((idx, center_name))

    return incorrect_chiral_centers, num_chiral_centers_with_wrong_chirality
