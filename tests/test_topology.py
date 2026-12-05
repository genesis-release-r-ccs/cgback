import numpy as np

from cgback.system import System
from cgback.topology import (
    ALTERNATIVE_HEAVY_ATOM_NAME,
    ALTERNATIVE_RESIDUE_NAME,
    ATOM_ENCODER,
    BACKBONE_ATOM_TYPE_ENCODER,
    BACKBONE_HYDROGEN_COUNT,
    CHIRAL_CENTER_SPECS,
    CONNECTIVITY_ENCODER,
    ELEMENT_XH_BOND_LENGTHS,
    HEAVY_ATOM_ELEMENTS,
    HEAVY_ATOM_TYPE_DECODER,
    HEAVY_ATOM_TYPE_ENCODER,
    HYDROGEN_ATOM_ELEMENTS,
    HYDROGEN_ATOM_TYPE_DECODER,
    HYDROGEN_ATOM_TYPE_ENCODER,
    INTRA_BONDED_HY,
    NUM_HEAVY_SLOTS,
    NUM_HYDROGEN_SLOTS,
    PROTONATION_OUTPUT_NAMES,
    RESIDUE_ENCODER,
    RESIDUE_HEAVY_HEAVY_BOND_NAMES,
    RESIDUE_HEAVY_HYDROGEN_BOND_NAMES,
    RESIDUE_RING_ATOM_NAMES,
    RESIDUE_TYPE_DECODER,
    RESIDUE_TYPE_ENCODER,
    detect_disulfide_bonds,
    detect_disulfide_residues,
)


def test_encoders_and_slot_constants():
    assert NUM_HEAVY_SLOTS == 15
    assert NUM_HYDROGEN_SLOTS == 16
    assert len(RESIDUE_TYPE_ENCODER) == 20
    assert list(RESIDUE_TYPE_ENCODER.values()) == list(range(20))
    assert sorted(RESIDUE_TYPE_DECODER) == RESIDUE_TYPE_DECODER
    assert dict(BACKBONE_ATOM_TYPE_ENCODER) == {"N": 0, "CA": 1, "C": 2, "O": 3, "OXT": 4}
    assert len(ATOM_ENCODER) == 36
    assert len(RESIDUE_ENCODER) == 20
    assert len(CONNECTIVITY_ENCODER) == 4


def test_element_xh_bond_lengths_and_element_tables():
    assert ELEMENT_XH_BOND_LENGTHS == {"C": 1.09, "N": 1.01, "O": 0.96, "S": 1.34}
    assert len(HEAVY_ATOM_ELEMENTS) == 20
    assert len(HYDROGEN_ATOM_ELEMENTS) == 20
    for r_idx, (names, elems) in enumerate(zip(HEAVY_ATOM_TYPE_DECODER, HEAVY_ATOM_ELEMENTS, strict=True)):
        assert len(names) == len(elems)
        assert all(elem == name[0] for name, elem in zip(names, elems, strict=True)), RESIDUE_TYPE_DECODER[r_idx]
    for names, elems in zip(HYDROGEN_ATOM_TYPE_DECODER, HYDROGEN_ATOM_ELEMENTS, strict=True):
        assert len(names) == len(elems)
        assert all(elem == "H" for elem in elems)


def test_bond_ring_chirality_and_alias_tables():
    assert ["CD", "NE2"] in RESIDUE_HEAVY_HEAVY_BOND_NAMES["GLN"]
    assert ["CG", "NE2"] not in RESIDUE_HEAVY_HEAVY_BOND_NAMES["GLN"]
    assert ["OE1", "NE2"] not in RESIDUE_HEAVY_HEAVY_BOND_NAMES["GLN"]

    assert ["CD", "OE2"] in RESIDUE_HEAVY_HEAVY_BOND_NAMES["GLU"]
    assert ["CG", "OE2"] not in RESIDUE_HEAVY_HEAVY_BOND_NAMES["GLU"]
    assert ["OE1", "OE2"] not in RESIDUE_HEAVY_HEAVY_BOND_NAMES["GLU"]

    assert RESIDUE_RING_ATOM_NAMES["HIS"] == [["CG", "ND1", "CE1", "NE2", "CD2"]]
    assert RESIDUE_RING_ATOM_NAMES["PHE"] == [["CG", "CD1", "CE1", "CZ", "CE2", "CD2"]]
    assert RESIDUE_RING_ATOM_NAMES["TYR"] == [["CG", "CD1", "CE1", "CZ", "CE2", "CD2"]]
    assert RESIDUE_RING_ATOM_NAMES["PRO"] == [["N", "CA", "CB", "CG", "CD"]]
    assert RESIDUE_RING_ATOM_NAMES["TRP"] == [
        ["CG", "CD1", "NE1", "CE2", "CD2"],
        ["CE2", "CZ2", "CH2", "CZ3", "CE3", "CD2"],
    ]

    assert CHIRAL_CENTER_SPECS["GLY"] == ()
    assert [c[0] for c in CHIRAL_CENTER_SPECS["ILE"]] == ["CA", "CB"]
    assert [c[0] for c in CHIRAL_CENTER_SPECS["THR"]] == ["CA", "CB"]
    assert [c[0] for c in CHIRAL_CENTER_SPECS["ALA"]] == ["CA"]

    assert BACKBONE_HYDROGEN_COUNT["GLY"] == 6
    assert BACKBONE_HYDROGEN_COUNT["PRO"] == 3
    assert BACKBONE_HYDROGEN_COUNT["ALA"] == 5

    for alias, canon in [
        ("CYX", "CYS"),
        ("ASH", "ASP"),
        ("GLH", "GLU"),
        ("LYN", "LYS"),
        ("MSE", "MET"),
        ("HSD", "HIS"),
        ("HSE", "HIS"),
        ("HSP", "HIS"),
        ("HID", "HIS"),
        ("HIE", "HIS"),
        ("HIP", "HIS"),
    ]:
        assert ALTERNATIVE_RESIDUE_NAME[alias] == canon

    assert ALTERNATIVE_HEAVY_ATOM_NAME["MET"]["SE"] == "SD"
    assert ALTERNATIVE_HEAVY_ATOM_NAME["ILE"]["CD"] == "CD1"
    assert ALTERNATIVE_HEAVY_ATOM_NAME["ALA"]["OT1"] == "O"
    assert ALTERNATIVE_HEAVY_ATOM_NAME["ALA"]["OT2"] == "OXT"


def _cys_system(sg_positions: list[list[float] | None]) -> System:
    n = len(sg_positions)
    heavy = np.full((n, NUM_HEAVY_SLOTS, 3), np.nan, dtype=np.float32)
    sg_slot = HEAVY_ATOM_TYPE_ENCODER["CYS"]["SG"]
    for idx, pos in enumerate(sg_positions):
        if pos is not None:
            heavy[idx, sg_slot] = np.array(pos, dtype=np.float32)
    return System(
        chain_ids=np.zeros(n, dtype=np.uint32),
        residue_types=np.full(n, RESIDUE_TYPE_ENCODER["CYS"], dtype=np.uint8),
        loc_types=np.zeros(n, dtype=np.uint8),
        heavy_coordinates=heavy,
        hydrogen_coordinates=np.full((n, NUM_HYDROGEN_SLOTS, 3), np.nan, dtype=np.float32),
        heavy_mask=np.zeros(n, dtype=bool),
        hydrogen_mask=np.zeros(n, dtype=bool),
    )


def test_detect_disulfide_bonds_and_edge_cases():
    # Pair (0, 2) at 2.03 A, res 1 at 2.20 A (greedy closest pair picks (0, 2)),
    # res 3 too close (< 1.5), res 4 too far (> 2.5), res 5 NaN.
    sys1 = _cys_system([
        [0.0, 0.0, 0.0],
        [0.0, 2.20, 0.0],
        [2.03, 0.0, 0.0],
        [0.0, -1.0, 0.0],  # 1.0 A from res 0 -> < 1.5 min_distance
        [10.0, 0.0, 0.0],
        None,
    ])
    assert detect_disulfide_bonds(sys1) == [(0, 2)]
    assert detect_disulfide_residues(sys1) == {0, 2}

    assert detect_disulfide_bonds(sys1, max_distance=-1.0) == []
    assert detect_disulfide_bonds(sys1, min_distance=3.0, max_distance=2.5) == []
    assert detect_disulfide_bonds(_cys_system([[0.0, 0.0, 0.0]])) == []


def test_ash_glh_carboxylic_protons_and_protonation_output_names():
    # A1: ASP HD2 (slot 7) and GLU HE2 (slot 9)
    assert HYDROGEN_ATOM_TYPE_ENCODER["ASP"]["HD2"] == 7
    assert len(HYDROGEN_ATOM_TYPE_ENCODER["ASP"]) == 8 <= NUM_HYDROGEN_SLOTS
    assert ["OD2", "HD2"] in RESIDUE_HEAVY_HYDROGEN_BOND_NAMES["ASP"]

    assert HYDROGEN_ATOM_TYPE_ENCODER["GLU"]["HE2"] == 9
    assert len(HYDROGEN_ATOM_TYPE_ENCODER["GLU"]) == 10 <= NUM_HYDROGEN_SLOTS
    assert ["OE2", "HE2"] in RESIDUE_HEAVY_HYDROGEN_BOND_NAMES["GLU"]

    asp_idx = RESIDUE_TYPE_ENCODER["ASP"]
    asp_he = HEAVY_ATOM_TYPE_ENCODER["ASP"]
    asp_hy = HYDROGEN_ATOM_TYPE_ENCODER["ASP"]
    assert INTRA_BONDED_HY[asp_idx, asp_he["OD2"], asp_hy["HD2"]]
    assert INTRA_BONDED_HY[asp_idx, asp_he["CG"], asp_hy["HD2"]]

    glu_idx = RESIDUE_TYPE_ENCODER["GLU"]
    glu_he = HEAVY_ATOM_TYPE_ENCODER["GLU"]
    glu_hy = HYDROGEN_ATOM_TYPE_ENCODER["GLU"]
    assert INTRA_BONDED_HY[glu_idx, glu_he["OE2"], glu_hy["HE2"]]
    assert INTRA_BONDED_HY[glu_idx, glu_he["CD"], glu_hy["HE2"]]

    # A2: Canonical protonation output residue names
    assert frozenset({"HID", "HIE", "HIP", "CYX", "CYM", "ASH", "GLH", "LYN"}) == PROTONATION_OUTPUT_NAMES
