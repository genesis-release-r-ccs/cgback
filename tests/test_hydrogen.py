import numpy as np

from cgback.hydrogen import (
    calculate_cx2h1,
    calculate_cx2h2,
    calculate_cx3h1,
    calculate_num_chiral_centers,
    calculate_u12,
    find_incorrect_chiral_centers,
    update_hydrogen_coordinates,
)
from cgback.parser import (
    BACKBONE_ATOM_TYPE_ENCODER,
    HEAVY_ATOM_TYPE_ENCODER,
    HYDROGEN_ATOM_TYPE_ENCODER,
    LOC_TYPE_ENCODER,
    RESIDUE_TYPE_ENCODER,
)
from cgback.system import System
from cgback.topology import ELEMENT_XH_BOND_LENGTHS


def _make_residue_system(res_names: list[str], loc_types: list[int] | None = None) -> System:
    n = len(res_names)
    heavy = np.full((n, 15, 3), np.nan, dtype=np.float32)
    hydrogen = np.full((n, 16, 3), np.nan, dtype=np.float32)

    for idx, res_name in enumerate(res_names):
        base = np.array([idx * 10.0, 0.0, 0.0], dtype=np.float32)
        enc = HEAVY_ATOM_TYPE_ENCODER[res_name]
        heavy[idx, enc["N"]] = base + np.array([-1.45, 0.0, 0.0], dtype=np.float32)
        heavy[idx, enc["CA"]] = base + np.array([0.0, 0.0, 0.0], dtype=np.float32)
        heavy[idx, enc["C"]] = base + np.array([0.5, 1.4, 0.0], dtype=np.float32)
        heavy[idx, enc["O"]] = base + np.array([1.7, 1.6, 0.0], dtype=np.float32)
        if loc_types is not None and (loc_types[idx] & LOC_TYPE_ENCODER["CTER"]) != 0:
            heavy[idx, enc["OXT"]] = base + np.array([-0.2, 2.4, 0.0], dtype=np.float32)

        # Populate sidechain atoms in non-collinear 3D offsets
        sc_idx = 0
        for atom_name, slot in enc.items():
            if atom_name in ("N", "CA", "C", "O", "OXT"):
                continue
            sc_idx += 1
            heavy[idx, slot] = base + np.array(
                [0.4 * sc_idx, -1.1 * ((sc_idx % 3) + 1), 0.9 * (((sc_idx + 1) % 2) * 2 - 1)],
                dtype=np.float32,
            )

    return System(
        chain_ids=np.zeros(n, dtype=np.uint32),
        residue_types=np.array([RESIDUE_TYPE_ENCODER[r] for r in res_names], dtype=np.uint8),
        loc_types=np.array(
            loc_types if loc_types is not None else [LOC_TYPE_ENCODER["MIDDLE"]] * n,
            dtype=np.uint8,
        ),
        heavy_coordinates=heavy,
        hydrogen_coordinates=hydrogen,
        heavy_mask=np.ones(n, dtype=bool),
        hydrogen_mask=np.ones(n, dtype=bool),
    )


def test_element_accurate_xh_and_oxt_bond_lengths():
    residues = ["ALA", "SER", "CYS", "TYR", "LYS", "GLY", "PRO", "TRP", "HIS", "ARG"]
    locs = [LOC_TYPE_ENCODER["NTER"]] + [LOC_TYPE_ENCODER["MIDDLE"]] * (len(residues) - 2) + [
        LOC_TYPE_ENCODER["CTER"]
    ]
    system = _make_residue_system(residues, locs)
    update_hydrogen_coordinates(system)

    # Check N-H (1.01), C-H (1.09), O-H (0.96), S-H (1.34), and C-OXT (1.24)
    ala_h = HYDROGEN_ATOM_TYPE_ENCODER["ALA"]
    ala_r = HEAVY_ATOM_TYPE_ENCODER["ALA"]
    assert np.isclose(
        np.linalg.norm(system.hydrogen_coordinates[0, ala_h["H1"]] - system.heavy_coordinates[0, ala_r["N"]]),
        ELEMENT_XH_BOND_LENGTHS["N"],
        atol=1e-5,
    )
    assert np.isclose(
        np.linalg.norm(system.hydrogen_coordinates[0, ala_h["HA"]] - system.heavy_coordinates[0, ala_r["CA"]]),
        ELEMENT_XH_BOND_LENGTHS["C"],
        atol=1e-5,
    )

    ser_h = HYDROGEN_ATOM_TYPE_ENCODER["SER"]
    ser_r = HEAVY_ATOM_TYPE_ENCODER["SER"]
    assert np.isclose(
        np.linalg.norm(system.hydrogen_coordinates[1, ser_h["HG"]] - system.heavy_coordinates[1, ser_r["OG"]]),
        ELEMENT_XH_BOND_LENGTHS["O"],
        atol=1e-5,
    )

    cys_h = HYDROGEN_ATOM_TYPE_ENCODER["CYS"]
    cys_r = HEAVY_ATOM_TYPE_ENCODER["CYS"]
    assert np.isclose(
        np.linalg.norm(system.hydrogen_coordinates[2, cys_h["HG"]] - system.heavy_coordinates[2, cys_r["SG"]]),
        ELEMENT_XH_BOND_LENGTHS["S"],
        atol=1e-5,
    )

    tyr_h = HYDROGEN_ATOM_TYPE_ENCODER["TYR"]
    tyr_r = HEAVY_ATOM_TYPE_ENCODER["TYR"]
    assert np.isclose(
        np.linalg.norm(system.hydrogen_coordinates[3, tyr_h["HH"]] - system.heavy_coordinates[3, tyr_r["OH"]]),
        ELEMENT_XH_BOND_LENGTHS["O"],
        atol=1e-5,
    )

    lys_h = HYDROGEN_ATOM_TYPE_ENCODER["LYS"]
    lys_r = HEAVY_ATOM_TYPE_ENCODER["LYS"]
    assert np.isclose(
        np.linalg.norm(system.hydrogen_coordinates[4, lys_h["HZ1"]] - system.heavy_coordinates[4, lys_r["NZ"]]),
        ELEMENT_XH_BOND_LENGTHS["N"],
        atol=1e-5,
    )

    arg_r = HEAVY_ATOM_TYPE_ENCODER["ARG"]
    assert np.isclose(
        np.linalg.norm(system.heavy_coordinates[9, arg_r["OXT"]] - system.heavy_coordinates[9, arg_r["C"]]),
        1.24,
        atol=1e-5,
    )


def test_cx3h1_normalized_tetrahedral_and_zero_norm_guards():
    r4 = np.zeros(3)
    r1 = np.array([1.0, 0.0, 0.0])
    r2 = np.array([0.0, 1.0, 0.0])
    r3 = np.array([0.0, 0.0, 1.0])
    h_unit = calculate_cx3h1(r1, r2, r3, r4, d=1.09)
    # Scaling r1 by 100x must NOT distort the unit-vector tetrahedral direction
    h_scaled = calculate_cx3h1(r1 * 100.0, r2, r3, r4, d=1.09)
    assert np.allclose(h_unit, h_scaled, atol=1e-6)
    assert np.isclose(np.linalg.norm(h_unit - r4), 1.09, atol=1e-6)

    # Planar degenerate case (sum of unit vectors == 0)
    p1 = np.array([1.0, 0.0, 0.0])
    p2 = np.array([-0.5, np.sqrt(3) / 2.0, 0.0])
    p3 = np.array([-0.5, -np.sqrt(3) / 2.0, 0.0])
    h_planar = calculate_cx3h1(p1, p2, p3, r4, d=1.09)
    assert np.isfinite(h_planar).all()
    assert np.isclose(np.linalg.norm(h_planar - r4), 1.09, atol=1e-6)

    # Zero-norm / collinear guards on cx2h2, cx2h1, u12
    z = np.zeros(3)
    assert np.isfinite(calculate_u12(z, z)).all()
    h2a, h2b = calculate_cx2h2(z, np.array([1.0, 0.0, 0.0]), np.array([-1.0, 0.0, 0.0]), d=1.01)
    assert np.isfinite(h2a).all() and np.isfinite(h2b).all()
    assert np.isclose(np.linalg.norm(h2a), 1.01, atol=1e-6)
    assert np.isfinite(calculate_cx2h1(z, z, z, d=1.01)).all()


def test_asn_and_gln_consistent_amide_hydrogens():
    system = _make_residue_system(["ASN", "GLN"])
    update_hydrogen_coordinates(system)

    asn_r = HEAVY_ATOM_TYPE_ENCODER["ASN"]
    asn_h = HYDROGEN_ATOM_TYPE_ENCODER["ASN"]
    nd2 = system.heavy_coordinates[0, asn_r["ND2"]]
    cg = system.heavy_coordinates[0, asn_r["CG"]]
    cb = system.heavy_coordinates[0, asn_r["CB"]]
    od1 = system.heavy_coordinates[0, asn_r["OD1"]]
    assert np.allclose(
        system.hydrogen_coordinates[0, asn_h["HD21"]] - nd2,
        1.01 * calculate_u12(cb, cg),
        atol=1e-5,
    )
    assert np.allclose(
        system.hydrogen_coordinates[0, asn_h["HD22"]] - nd2,
        1.01 * calculate_u12(od1, cg),
        atol=1e-5,
    )

    gln_r = HEAVY_ATOM_TYPE_ENCODER["GLN"]
    gln_h = HYDROGEN_ATOM_TYPE_ENCODER["GLN"]
    ne2 = system.heavy_coordinates[1, gln_r["NE2"]]
    cd = system.heavy_coordinates[1, gln_r["CD"]]
    cg_q = system.heavy_coordinates[1, gln_r["CG"]]
    oe1 = system.heavy_coordinates[1, gln_r["OE1"]]
    assert np.allclose(
        system.hydrogen_coordinates[1, gln_h["HE21"]] - ne2,
        1.01 * calculate_u12(cg_q, cd),
        atol=1e-5,
    )
    assert np.allclose(
        system.hydrogen_coordinates[1, gln_h["HE22"]] - ne2,
        1.01 * calculate_u12(oe1, cd),
        atol=1e-5,
    )


def test_cys_disulfide_skips_hg_while_free_cys_places_hg():
    system = _make_residue_system(["CYS", "CYS", "CYS"])
    sg_slot = HEAVY_ATOM_TYPE_ENCODER["CYS"]["SG"]
    hg_slot = HYDROGEN_ATOM_TYPE_ENCODER["CYS"]["HG"]

    # Make CYS 0 and CYS 1 form a disulfide bond (2.03 A apart); CYS 2 stays far away
    system.heavy_coordinates[0, sg_slot] = np.array([0.0, 0.0, 0.0], dtype=np.float32)
    system.heavy_coordinates[1, sg_slot] = np.array([2.03, 0.0, 0.0], dtype=np.float32)
    system.heavy_coordinates[2, sg_slot] = np.array([20.0, 0.0, 0.0], dtype=np.float32)

    update_hydrogen_coordinates(system)
    assert np.isnan(system.hydrogen_coordinates[0, hg_slot]).all()
    assert np.isnan(system.hydrogen_coordinates[1, hg_slot]).all()
    assert np.isfinite(system.hydrogen_coordinates[2, hg_slot]).all()


def test_his_protonation_preservation_and_default():
    system = _make_residue_system(["HIS", "HIS", "HIS"])
    his_h = HYDROGEN_ATOM_TYPE_ENCODER["HIS"]
    hd1, he2 = his_h["HD1"], his_h["HE2"]

    # Res 0: HE2 only; Res 1: HD1 only; Res 2: neither -> defaults to HD1
    system.hydrogen_coordinates[0, he2] = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    system.hydrogen_coordinates[1, hd1] = np.array([1.0, 2.0, 3.0], dtype=np.float32)

    update_hydrogen_coordinates(system)
    assert np.isnan(system.hydrogen_coordinates[0, hd1]).all()
    assert np.isfinite(system.hydrogen_coordinates[0, he2]).all()

    assert np.isfinite(system.hydrogen_coordinates[1, hd1]).all()
    assert np.isnan(system.hydrogen_coordinates[1, he2]).all()

    assert np.isfinite(system.hydrogen_coordinates[2, hd1]).all()
    assert np.isnan(system.hydrogen_coordinates[2, he2]).all()


def test_incremental_update_hydrogen_coordinates_and_follower():
    system = _make_residue_system(
        ["ALA", "ALA", "PRO", "ALA"],
        [
            LOC_TYPE_ENCODER["NTER"],
            LOC_TYPE_ENCODER["MIDDLE"],
            LOC_TYPE_ENCODER["MIDDLE"],
            LOC_TYPE_ENCODER["CTER"],
        ],
    )
    update_hydrogen_coordinates(system)
    orig_h = system.hydrogen_coordinates.copy()

    # Move C of residue 0 -> updating residue 0 must update res 0 AND follower res 1's amide H,
    # leaving res 2 and res 3 untouched
    c_slot = BACKBONE_ATOM_TYPE_ENCODER["C"]
    system.heavy_coordinates[0, c_slot] += np.array([0.0, 0.5, 0.5], dtype=np.float32)
    update_hydrogen_coordinates(system, residue_indexes=[0])

    ala_h = HYDROGEN_ATOM_TYPE_ENCODER["ALA"]["H"]
    assert not np.allclose(system.hydrogen_coordinates[1, ala_h], orig_h[1, ala_h])
    assert np.allclose(system.hydrogen_coordinates[2], orig_h[2], equal_nan=True)
    assert np.allclose(system.hydrogen_coordinates[3], orig_h[3], equal_nan=True)

    # Moving C of residue 1 before PRO (res 2) must NOT write H to PRO
    system.heavy_coordinates[1, c_slot] += np.array([0.0, 0.5, 0.5], dtype=np.float32)
    update_hydrogen_coordinates(system, residue_indexes=[1])
    assert np.allclose(system.hydrogen_coordinates[2], orig_h[2], equal_nan=True)


def test_chirality_checks_and_incremental():
    system = _make_residue_system(["GLY", "ALA", "ILE", "THR"])
    # GLY=0, ALA=1 (CA), ILE=2 (CA, CB), THR=3 (CA, CB) -> total 5 chiral centers
    assert calculate_num_chiral_centers(system) == 5

    # Construct valid L-form CA and valid ILE/THR CB geometry
    for idx, res_name in enumerate(["GLY", "ALA", "ILE", "THR"]):
        enc = HEAVY_ATOM_TYPE_ENCODER[res_name]
        system.heavy_coordinates[idx, enc["N"]] = [1.45, 0.0, 0.0]
        system.heavy_coordinates[idx, enc["CA"]] = [0.0, 0.0, 0.0]
        system.heavy_coordinates[idx, enc["C"]] = [-0.5, 1.4, 0.0]
        if "CB" in enc:
            # dot(CB - CA, cross(N - CA, C - CA)) >= 0 for L-amino acid
            # cross([1.45,0,0], [-0.5,1.4,0]) = [0, 0, +2.03] -> z > 0 is valid
            system.heavy_coordinates[idx, enc["CB"]] = [0.0, 0.0, 1.5]

    ile = HEAVY_ATOM_TYPE_ENCODER["ILE"]
    # ILE CB: dot(CG2 - CB, cross(CA - CB, CG1 - CB)) >= 0
    # CA-CB = [0,0,-1.5]; CG1-CB = [1.5,0,0] -> cross = [0,-2.25,0] -> CG2-CB=[0,-1.5,0] gives > 0
    system.heavy_coordinates[2, ile["CG1"]] = [1.5, 0.0, 1.5]
    system.heavy_coordinates[2, ile["CG2"]] = [0.0, -1.5, 1.5]

    thr = HEAVY_ATOM_TYPE_ENCODER["THR"]
    # THR CB: dot(CG2 - CB, cross(OG1 - CB, CA - CB)) < 0
    # OG1-CB = [1.5,0,0], CA-CB = [0,0,-1.5] -> cross = [0, +2.25, 0] -> CG2-CB=[0,-1.5,0] gives < 0
    system.heavy_coordinates[3, thr["OG1"]] = [1.5, 0.0, 1.5]
    system.heavy_coordinates[3, thr["CG2"]] = [0.0, -1.5, 1.5]

    assert find_incorrect_chiral_centers(system) == ([], 0)

    # Flip ALA CB -> D-form error; flip ILE CG2 -> ILE CB error; flip THR CG2 -> THR CB error
    system.heavy_coordinates[1, HEAVY_ATOM_TYPE_ENCODER["ALA"]["CB"]] = [0.0, 0.0, -1.5]
    system.heavy_coordinates[2, ile["CG2"]] = [0.0, 1.5, 1.5]
    system.heavy_coordinates[3, thr["CG2"]] = [0.0, 1.5, 1.5]

    bad, count = find_incorrect_chiral_centers(system)
    assert count == 3
    assert bad == [(1, "CA"), (2, "CB"), (3, "CB")]
    assert find_incorrect_chiral_centers(system, residue_indexes=[2]) == ([(2, "CB")], 1)


def test_cter_preserves_unmasked_finite_oxt_and_places_when_missing_or_masked():
    gly_o = HEAVY_ATOM_TYPE_ENCODER["GLY"]["OXT"]
    gly_c = HEAVY_ATOM_TYPE_ENCODER["GLY"]["C"]
    gly_h = HYDROGEN_ATOM_TYPE_ENCODER["GLY"]

    # Case 1: heavy_mask=False, hydrogen_mask=True, finite custom OXT -> OXT preserved, H placed
    sys_keep = _make_residue_system(["GLY"], [LOC_TYPE_ENCODER["NTER"] | LOC_TYPE_ENCODER["CTER"]])
    custom_oxt = np.array([0.0, 3.0, 0.0], dtype=np.float32)
    sys_keep.heavy_coordinates[0, gly_o] = custom_oxt
    sys_keep.heavy_mask[0] = False
    sys_keep.hydrogen_mask[0] = True
    update_hydrogen_coordinates(sys_keep)
    assert np.allclose(sys_keep.heavy_coordinates[0, gly_o], custom_oxt, atol=1e-6)
    assert np.isfinite(sys_keep.hydrogen_coordinates[0, gly_h["HA2"]]).all()
    assert np.isfinite(sys_keep.hydrogen_coordinates[0, gly_h["H1"]]).all()

    # Case 2: heavy_mask=False, hydrogen_mask=True, OXT=NaN -> OXT placed at 1.24 A from C
    sys_nan = _make_residue_system(["GLY"], [LOC_TYPE_ENCODER["NTER"] | LOC_TYPE_ENCODER["CTER"]])
    sys_nan.heavy_coordinates[0, gly_o] = np.nan
    sys_nan.heavy_mask[0] = False
    sys_nan.hydrogen_mask[0] = True
    update_hydrogen_coordinates(sys_nan)
    assert np.isfinite(sys_nan.heavy_coordinates[0, gly_o]).all()
    assert np.isclose(
        np.linalg.norm(sys_nan.heavy_coordinates[0, gly_o] - sys_nan.heavy_coordinates[0, gly_c]),
        1.24,
        atol=1e-5,
    )

    # Case 3: heavy_mask=True, hydrogen_mask=True, finite custom OXT -> OXT recomputed at 1.24 A
    sys_masked = _make_residue_system(["GLY"], [LOC_TYPE_ENCODER["NTER"] | LOC_TYPE_ENCODER["CTER"]])
    sys_masked.heavy_coordinates[0, gly_o] = custom_oxt
    sys_masked.heavy_mask[0] = True
    sys_masked.hydrogen_mask[0] = True
    update_hydrogen_coordinates(sys_masked)
    assert not np.allclose(sys_masked.heavy_coordinates[0, gly_o], custom_oxt, atol=1e-3)
    assert np.isclose(
        np.linalg.norm(sys_masked.heavy_coordinates[0, gly_o] - sys_masked.heavy_coordinates[0, gly_c]),
        1.24,
        atol=1e-5,
    )


def test_ash_glh_and_protonation_states_placement():
    # A1 & A2: ASH (HD2), ASP (no HD2), GLH (HE2), GLU (no HE2), LYN (no HZ3), CYM (no HG), HID/HIE/HIP
    res = ["ASP", "ASP", "GLU", "GLU", "LYS", "LYS", "CYS", "HIS", "HIS", "HIS"]
    system = _make_residue_system(res)
    system.protonation_states = np.array(
        ["ASH", "", "GLH", "", "LYN", "", "CYM", "HID", "HIE", "HIP"],
        dtype=object,
    )
    # Give planar carboxylate geometry for ASP/ASH and GLU/GLH to verify clash-free 120 deg placement
    for idx in (0, 1):
        asp_e = HEAVY_ATOM_TYPE_ENCODER["ASP"]
        cb = system.heavy_coordinates[idx, asp_e["CB"]]
        cg = cb + np.array([1.52, 0.0, 0.0], dtype=np.float32)
        system.heavy_coordinates[idx, asp_e["CG"]] = cg
        system.heavy_coordinates[idx, asp_e["OD1"]] = cg + np.array([0.62, 1.08, 0.0], dtype=np.float32)
        system.heavy_coordinates[idx, asp_e["OD2"]] = cg + np.array([0.62, -1.08, 0.0], dtype=np.float32)
    for idx in (2, 3):
        glu_e = HEAVY_ATOM_TYPE_ENCODER["GLU"]
        cg = system.heavy_coordinates[idx, glu_e["CG"]]
        cd = cg + np.array([1.52, 0.0, 0.0], dtype=np.float32)
        system.heavy_coordinates[idx, glu_e["CD"]] = cd
        system.heavy_coordinates[idx, glu_e["OE1"]] = cd + np.array([0.62, 1.08, 0.0], dtype=np.float32)
        system.heavy_coordinates[idx, glu_e["OE2"]] = cd + np.array([0.62, -1.08, 0.0], dtype=np.float32)

    # Pre-set conflicting ring H on HIS 7 (HID) and HIS 8 (HIE) -> protonation_states must take precedence
    his_h = HYDROGEN_ATOM_TYPE_ENCODER["HIS"]
    system.hydrogen_coordinates[7, his_h["HE2"]] = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    system.hydrogen_coordinates[8, his_h["HD1"]] = np.array([1.0, 2.0, 3.0], dtype=np.float32)

    update_hydrogen_coordinates(system)

    # ASH places HD2 at 0.96 A from OD2; canonical ASP leaves HD2 as NaN
    asp_h = HYDROGEN_ATOM_TYPE_ENCODER["ASP"]
    asp_e = HEAVY_ATOM_TYPE_ENCODER["ASP"]
    assert np.isfinite(system.hydrogen_coordinates[0, asp_h["HD2"]]).all()
    assert np.isclose(
        np.linalg.norm(
            system.hydrogen_coordinates[0, asp_h["HD2"]] - system.heavy_coordinates[0, asp_e["OD2"]]
        ),
        ELEMENT_XH_BOND_LENGTHS["O"],
        atol=1e-5,
    )
    assert np.isnan(system.hydrogen_coordinates[1, asp_h["HD2"]]).all()

    # GLH places HE2 at 0.96 A from OE2; canonical GLU leaves HE2 as NaN
    glu_h = HYDROGEN_ATOM_TYPE_ENCODER["GLU"]
    glu_e = HEAVY_ATOM_TYPE_ENCODER["GLU"]
    assert np.isfinite(system.hydrogen_coordinates[2, glu_h["HE2"]]).all()
    assert np.isclose(
        np.linalg.norm(
            system.hydrogen_coordinates[2, glu_h["HE2"]] - system.heavy_coordinates[2, glu_e["OE2"]]
        ),
        ELEMENT_XH_BOND_LENGTHS["O"],
        atol=1e-5,
    )
    assert np.isnan(system.hydrogen_coordinates[3, glu_h["HE2"]]).all()

    # LYN omits HZ3 while LYS places HZ1/HZ2/HZ3
    lys_h = HYDROGEN_ATOM_TYPE_ENCODER["LYS"]
    assert np.isfinite(system.hydrogen_coordinates[4, lys_h["HZ1"]]).all()
    assert np.isfinite(system.hydrogen_coordinates[4, lys_h["HZ2"]]).all()
    assert np.isnan(system.hydrogen_coordinates[4, lys_h["HZ3"]]).all()
    assert np.isfinite(system.hydrogen_coordinates[5, lys_h["HZ3"]]).all()

    # CYM omits HG
    assert np.isnan(system.hydrogen_coordinates[6, HYDROGEN_ATOM_TYPE_ENCODER["CYS"]["HG"]]).all()

    # HID / HIE / HIP unconditional precedence over pre-existing ring H
    assert np.isfinite(system.hydrogen_coordinates[7, his_h["HD1"]]).all()
    assert np.isnan(system.hydrogen_coordinates[7, his_h["HE2"]]).all()
    assert np.isnan(system.hydrogen_coordinates[8, his_h["HD1"]]).all()
    assert np.isfinite(system.hydrogen_coordinates[8, his_h["HE2"]]).all()
    assert np.isfinite(system.hydrogen_coordinates[9, his_h["HD1"]]).all()
    assert np.isfinite(system.hydrogen_coordinates[9, his_h["HE2"]]).all()


def test_full_update_hydrogen_coordinates_syncs_follower_and_disulfide_partner():
    # A10: update_hydrogen_coordinates(system, residue_indexes=None) updates unmasked follower amide-H
    # and syncs unmasked disulfide partner HG
    system = _make_residue_system(
        ["CYS", "ALA", "CYS"],
        [
            LOC_TYPE_ENCODER["NTER"],
            LOC_TYPE_ENCODER["MIDDLE"],
            LOC_TYPE_ENCODER["CTER"],
        ],
    )
    sg_slot = HEAVY_ATOM_TYPE_ENCODER["CYS"]["SG"]
    hg_slot = HYDROGEN_ATOM_TYPE_ENCODER["CYS"]["HG"]
    # Start far apart so CYS 2 gets HG initially
    system.heavy_coordinates[0, sg_slot] = np.array([0.0, 0.0, 0.0], dtype=np.float32)
    system.heavy_coordinates[2, sg_slot] = np.array([25.0, 0.0, 0.0], dtype=np.float32)
    update_hydrogen_coordinates(system)
    assert np.isfinite(system.hydrogen_coordinates[2, hg_slot]).all()

    orig_h1 = system.hydrogen_coordinates[1].copy()
    # Mark only residue 0 as active (1 and 2 are unmasked), move C[0], and bring SG[0] into disulfide range of SG[2]
    system.heavy_mask[:] = np.array([True, False, False])
    system.hydrogen_mask[:] = np.array([True, False, False])
    system.heavy_coordinates[0, BACKBONE_ATOM_TYPE_ENCODER["C"]] += np.array([0.0, 0.6, 0.6], dtype=np.float32)
    system.heavy_coordinates[0, sg_slot] = system.heavy_coordinates[2, sg_slot] + np.array([2.03, 0.0, 0.0], dtype=np.float32)

    updated = update_hydrogen_coordinates(system)
    assert updated == [0, 1, 2]
    ala_h_slot = HYDROGEN_ATOM_TYPE_ENCODER["ALA"]["H"]
    assert not np.allclose(system.hydrogen_coordinates[1, ala_h_slot], orig_h1[ala_h_slot])
    assert np.isnan(system.hydrogen_coordinates[2, hg_slot]).all()


def test_bug04_find_bond_length_errors_and_re06_unfixable_peptide_bonds():
    from cgback.hydrogen import find_bond_length_errors, find_unfixable_peptide_bonds

    sys_ok = _make_residue_system(
        ["ALA", "CYS", "GLY"],
        [LOC_TYPE_ENCODER["NTER"], LOC_TYPE_ENCODER["MIDDLE"], LOC_TYPE_ENCODER["CTER"]],
    )
    # _make_residue_system sets generic offsets; set exact valid core heavy-heavy distances
    for r_idx, rname in enumerate(["ALA", "CYS", "GLY"]):
        enc = HEAVY_ATOM_TYPE_ENCODER[rname]
        x0 = r_idx * 10.0
        sys_ok.heavy_coordinates[r_idx, enc["N"]] = [x0 - 1.45, 0.0, 0.0]
        sys_ok.heavy_coordinates[r_idx, enc["CA"]] = [x0, 0.0, 0.0]
        sys_ok.heavy_coordinates[r_idx, enc["C"]] = [x0 + 0.5, 1.42, 0.0]
        sys_ok.heavy_coordinates[r_idx, enc["O"]] = [x0 + 1.6, 1.9, 0.0]
        if "CB" in enc:
            sys_ok.heavy_coordinates[r_idx, enc["CB"]] = [x0, -1.52, 0.0]
        if rname == "CYS":
            # S-bond CB-SG = 1.82 A <= BOND_LENGTH_SULFUR_MAX (2.15), > BOND_LENGTH_MAX? (1.82 < 1.90, test 1.95!)
            sys_ok.heavy_coordinates[r_idx, enc["SG"]] = [x0, -3.47, 0.0]
        if rname == "GLY":
            sys_ok.heavy_coordinates[r_idx, enc["OXT"]] = [x0 + 0.0, 2.55, 0.0]

    assert find_bond_length_errors(sys_ok) == []

    # Distort ALA CB (20 A explosion) and CYS SG (2.5 A > 2.15) -> both caught
    sys_bad = sys_ok.clone()
    sys_bad.heavy_coordinates[0, HEAVY_ATOM_TYPE_ENCODER["ALA"]["CB"]] = [20.0, 0.0, 0.0]
    sys_bad.heavy_coordinates[1, HEAVY_ATOM_TYPE_ENCODER["CYS"]["SG"]] = [10.0, -4.5, 0.0]
    errs = find_bond_length_errors(sys_bad)
    assert any(r == 0 and "CA-CB:" in tag for r, tag in errs)
    assert any(r == 1 and "CB-SG:" in tag for r, tag in errs)

    # RE-06: Linked peptide pair with CA-CA > 5.0 A flagged by find_unfixable_peptide_bonds
    assert find_unfixable_peptide_bonds(sys_ok, max_ca_ca=5.0) == {(0, 1), (1, 2)}
    sys_ok.heavy_coordinates[1, BACKBONE_ATOM_TYPE_ENCODER["CA"]] = [3.8, 0.0, 0.0]
    assert find_unfixable_peptide_bonds(sys_ok, max_ca_ca=5.0) == {(1, 2)}


def test_bug18_covalent_caps_hydrogen_and_oxt():
    from cgback.system import HetatmRecord

    sys_cap = _make_residue_system(
        ["ALA", "GLY"],
        [LOC_TYPE_ENCODER["NTER"], LOC_TYPE_ENCODER["CTER"]],
    )
    sys_cap.chain_names = np.array(["A", "A"], dtype=object)
    n0 = sys_cap.heavy_coordinates[0, BACKBONE_ATOM_TYPE_ENCODER["N"]]
    c1 = sys_cap.heavy_coordinates[1, BACKBONE_ATOM_TYPE_ENCODER["C"]]
    ace_c = n0 + np.array([-1.33, 0.0, 0.0], dtype=np.float32)
    nme_n = c1 + np.array([1.33, 0.0, 0.0], dtype=np.float32)
    sys_cap.heavy_coordinates[1, BACKBONE_ATOM_TYPE_ENCODER["OXT"]] = np.nan
    sys_cap.hetatm_records = [
        HetatmRecord("C", " ", "ACE", "A", 0, " ", float(ace_c[0]), float(ace_c[1]), float(ace_c[2]), record_type="ATOM", before_residue_idx=0),
        HetatmRecord("N", " ", "NME", "A", 3, " ", float(nme_n[0]), float(nme_n[1]), float(nme_n[2]), record_type="ATOM", before_residue_idx=2),
    ]
    sys_cap.hetatm_coordinates = np.asarray([ace_c, nme_n], dtype=np.float32)

    update_hydrogen_coordinates(sys_cap, place_oxt=True)
    ala_h = HYDROGEN_ATOM_TYPE_ENCODER["ALA"]
    # N-capped ALA gets single amide H, NOT H1/H2/H3
    assert np.isfinite(sys_cap.hydrogen_coordinates[0, ala_h["H"]]).all()
    assert np.isnan(sys_cap.hydrogen_coordinates[0, ala_h["H2"]]).all()
    assert np.isnan(sys_cap.hydrogen_coordinates[0, ala_h["H3"]]).all()
    # C-capped GLY omits OXT
    assert np.isnan(sys_cap.heavy_coordinates[1, BACKBONE_ATOM_TYPE_ENCODER["OXT"]]).all()

    # N-capped PRO gets 0 N-terminal hydrogens
    sys_pro = _make_residue_system(["PRO"], [LOC_TYPE_ENCODER["NTER"] | LOC_TYPE_ENCODER["CTER"]])
    sys_pro.chain_names = np.array(["A"], dtype=object)
    ace_p = sys_pro.heavy_coordinates[0, BACKBONE_ATOM_TYPE_ENCODER["N"]] + np.array([-1.33, 0.0, 0.0], dtype=np.float32)
    sys_pro.hetatm_records = [
        HetatmRecord("C", " ", "ACE", "A", 0, " ", float(ace_p[0]), float(ace_p[1]), float(ace_p[2]), record_type="ATOM", before_residue_idx=0),
    ]
    sys_pro.hetatm_coordinates = np.asarray([ace_p], dtype=np.float32)
    update_hydrogen_coordinates(sys_pro)
    pro_h = HYDROGEN_ATOM_TYPE_ENCODER["PRO"]
    assert np.isnan(sys_pro.hydrogen_coordinates[0, pro_h["H1"]]).all()
    assert np.isnan(sys_pro.hydrogen_coordinates[0, pro_h["H2"]]).all()


def test_bug20_follower_h_sync_with_unmasked_follower_in_residue_indexes_and_bug23_oxt():
    from cgback.hydrogen import place_oxt_atoms

    # BUG-20: residue_indexes=[0, 1] with heavy_mask=[True, False] updates res 1's amide H
    sys_f = _make_residue_system(
        ["ALA", "ALA"],
        [LOC_TYPE_ENCODER["NTER"], LOC_TYPE_ENCODER["CTER"]],
    )
    update_hydrogen_coordinates(sys_f)
    h_slot = HYDROGEN_ATOM_TYPE_ENCODER["ALA"]["H"]
    old_h1 = sys_f.hydrogen_coordinates[1, h_slot].copy()
    sys_f.heavy_mask[:] = [True, False]
    sys_f.hydrogen_mask[:] = [True, False]
    sys_f.heavy_coordinates[0, BACKBONE_ATOM_TYPE_ENCODER["C"]] += np.array([0.0, 0.5, 0.5], dtype=np.float32)
    update_hydrogen_coordinates(sys_f, residue_indexes=[0, 1])
    assert not np.allclose(sys_f.hydrogen_coordinates[1, h_slot], old_h1)

    # BUG-23: overwrite_masked=False / overwrite_masked_oxt=False preserves pre-existing OXT on masked CTER
    sys_oxt = _make_residue_system(["GLY"], [LOC_TYPE_ENCODER["NTER"] | LOC_TYPE_ENCODER["CTER"]])
    custom_oxt = np.array([0.0, 3.0, 0.0], dtype=np.float32)
    sys_oxt.heavy_coordinates[0, BACKBONE_ATOM_TYPE_ENCODER["OXT"]] = custom_oxt
    sys_oxt.heavy_mask[0] = True
    place_oxt_atoms(sys_oxt, overwrite_masked=False)
    assert np.allclose(sys_oxt.heavy_coordinates[0, BACKBONE_ATOM_TYPE_ENCODER["OXT"]], custom_oxt)
    update_hydrogen_coordinates(sys_oxt, place_oxt=True, overwrite_masked_oxt=False)
    assert np.allclose(sys_oxt.heavy_coordinates[0, BACKBONE_ATOM_TYPE_ENCODER["OXT"]], custom_oxt)
