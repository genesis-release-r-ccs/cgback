import numpy as np

from cgback.clash import (
    build_clash_neighbor_list,
    build_hetatm_tree,
    find_clash,
    find_clashes,
    find_hetatm_clash,
    find_hetatm_clashes,
    update_clashes,
)
from cgback.parser import (
    BACKBONE_ATOM_TYPE_ENCODER,
    HEAVY_ATOM_TYPE_ENCODER,
    HYDROGEN_ATOM_TYPE_ENCODER,
    RESIDUE_TYPE_ENCODER,
)
from cgback.system import HetatmRecord, System


def _empty_system(num_residues: int, res_name: str = "ALA") -> System:
    heavy_atoms = max(max(atoms.values()) for atoms in HEAVY_ATOM_TYPE_ENCODER.values()) + 1
    hydrogen_atoms = 16
    return System(
        chain_ids=np.zeros(num_residues, dtype=np.int32),
        residue_types=np.full(num_residues, RESIDUE_TYPE_ENCODER[res_name], dtype=np.int32),
        loc_types=np.zeros(num_residues, dtype=np.int32),
        heavy_coordinates=np.full((num_residues, heavy_atoms, 3), np.nan, dtype=np.float64),
        hydrogen_coordinates=np.full((num_residues, hydrogen_atoms, 3), np.nan, dtype=np.float64),
        heavy_mask=np.zeros(num_residues, dtype=bool),
        hydrogen_mask=np.zeros(num_residues, dtype=bool),
    )


def test_find_clashes_matches_pairwise_find_clash_for_neighbor_list():
    system = _empty_system(3)
    ca = BACKBONE_ATOM_TYPE_ENCODER["CA"]
    n = HEAVY_ATOM_TYPE_ENCODER["ALA"]["N"]

    system.heavy_coordinates[:, ca] = np.array([
        [0.0, 0.0, 0.0],
        [100.0, 0.0, 0.0],
        [0.0, 0.0, 5.0],
    ])
    system.heavy_coordinates[0, n] = np.array([0.0, 0.0, 0.0])
    system.heavy_coordinates[2, n] = np.array([0.0, 0.0, 1.0])

    neighbor_list = build_clash_neighbor_list(system, cutoff=20.0)
    expected = [
        result for i, j in neighbor_list if (result := find_clash(system, int(i), int(j))) is not None
    ]

    assert find_clashes(system, neighbor_list) == expected == [(0, 2)]


def test_adjacent_backbone_atoms_are_ignored_for_clash_detection():
    system = _empty_system(2)
    ca = BACKBONE_ATOM_TYPE_ENCODER["CA"]
    n = HEAVY_ATOM_TYPE_ENCODER["ALA"]["N"]

    system.heavy_coordinates[:, ca] = np.array([
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
    ])
    system.heavy_coordinates[0, n] = np.array([0.0, 0.0, 0.0])
    system.heavy_coordinates[1, n] = np.array([0.0, 0.0, 0.5])

    assert find_clash(system, 0, 1) is None
    assert find_clashes(system, np.array([[0, 1]], dtype=np.int32)) == []


def test_adjacent_backbone_axis_swap_fix():
    """Backbone slots [:5] on either adjacent residue must be masked against all atoms of neighbor."""
    ca = BACKBONE_ATOM_TYPE_ENCODER["CA"]
    oxt = BACKBONE_ATOM_TYPE_ENCODER["OXT"]
    n_slot = BACKBONE_ATOM_TYPE_ENCODER["N"]
    cb = HEAVY_ATOM_TYPE_ENCODER["ALA"]["CB"]
    nl = np.array([[0, 1]], dtype=np.int32)

    # Case 1: res 0 sidechain CB (slot 5) near res 1 backbone OXT (slot 4) -> masked
    s1 = _empty_system(2)
    s1.heavy_coordinates[:, ca] = [[0.0, 0.0, 0.0], [3.8, 0.0, 0.0]]
    s1.heavy_coordinates[0, cb] = [1.5, 0.0, 0.0]
    s1.heavy_coordinates[1, oxt] = [1.8, 0.0, 0.0]
    assert find_clash(s1, 0, 1) is None
    assert find_clashes(s1, nl) == []

    # Case 2: res 0 backbone N (slot 0) near res 1 sidechain CB (slot 5) -> masked
    s2 = _empty_system(2)
    s2.heavy_coordinates[:, ca] = [[0.0, 0.0, 0.0], [3.8, 0.0, 0.0]]
    s2.heavy_coordinates[0, n_slot] = [1.5, 0.0, 0.0]
    s2.heavy_coordinates[1, cb] = [1.8, 0.0, 0.0]
    assert find_clash(s2, 0, 1) is None
    assert find_clashes(s2, nl) == []

    # Case 3: both sidechain CB (slot 5) near each other -> MUST clash
    s3 = _empty_system(2)
    s3.heavy_coordinates[:, ca] = [[0.0, 0.0, 0.0], [3.8, 0.0, 0.0]]
    s3.heavy_coordinates[0, cb] = [1.5, 0.0, 0.0]
    s3.heavy_coordinates[1, cb] = [1.8, 0.0, 0.0]
    assert find_clash(s3, 0, 1) == (0, 1)
    assert find_clashes(s3, nl) == [(0, 1)]


def test_adjacent_hydrogen_heavy_axis_orientations():
    """Verify scalar and vectorized masking across GLY/PRO/ALA hydrogen & heavy slots."""
    ca = BACKBONE_ATOM_TYPE_ENCODER["CA"]
    nl = np.array([[0, 1]], dtype=np.int32)

    # PRO (residue 0) sidechain HB2 (slot 3 >= 3) vs ALA (residue 1) sidechain CB (slot 5 >= 5) -> CLASH
    s = _empty_system(2)
    s.residue_types[:] = [RESIDUE_TYPE_ENCODER["PRO"], RESIDUE_TYPE_ENCODER["ALA"]]
    s.heavy_coordinates[:, ca] = [[0.0, 0.0, 0.0], [3.8, 0.0, 0.0]]
    s.hydrogen_coordinates[0, HYDROGEN_ATOM_TYPE_ENCODER["PRO"]["HB2"]] = [2.0, 0.0, 0.0]
    s.heavy_coordinates[1, HEAVY_ATOM_TYPE_ENCODER["ALA"]["CB"]] = [2.4, 0.0, 0.0]
    assert find_clash(s, 0, 1) == (0, 1)
    assert find_clashes(s, nl) == [(0, 1)]

    # PRO (residue 0) backbone HA (slot 2 < 3) vs ALA (residue 1) sidechain CB (slot 5) -> MASKED
    s_mask = _empty_system(2)
    s_mask.residue_types[:] = [RESIDUE_TYPE_ENCODER["PRO"], RESIDUE_TYPE_ENCODER["ALA"]]
    s_mask.heavy_coordinates[:, ca] = [[0.0, 0.0, 0.0], [3.8, 0.0, 0.0]]
    s_mask.hydrogen_coordinates[0, HYDROGEN_ATOM_TYPE_ENCODER["PRO"]["HA"]] = [2.0, 0.0, 0.0]
    s_mask.heavy_coordinates[1, HEAVY_ATOM_TYPE_ENCODER["ALA"]["CB"]] = [2.4, 0.0, 0.0]
    assert find_clash(s_mask, 0, 1) is None
    assert find_clashes(s_mask, nl) == []

    # ALA (residue 0) sidechain HB1 (slot 5 >= 5) vs GLY (residue 1) HA2 (all GLY H masked) -> MASKED
    s_gly = _empty_system(2)
    s_gly.residue_types[:] = [RESIDUE_TYPE_ENCODER["ALA"], RESIDUE_TYPE_ENCODER["GLY"]]
    s_gly.heavy_coordinates[:, ca] = [[0.0, 0.0, 0.0], [3.8, 0.0, 0.0]]
    s_gly.hydrogen_coordinates[0, HYDROGEN_ATOM_TYPE_ENCODER["ALA"]["HB1"]] = [2.0, 0.0, 0.0]
    s_gly.hydrogen_coordinates[1, HYDROGEN_ATOM_TYPE_ENCODER["GLY"]["HA2"]] = [2.2, 0.0, 0.0]
    assert find_clash(s_gly, 0, 1) is None
    assert find_clashes(s_gly, nl) == []


def test_adjacent_different_chain_ids_are_not_masked():
    system = _empty_system(2)
    system.chain_ids[:] = [0, 1]
    ca = BACKBONE_ATOM_TYPE_ENCODER["CA"]
    n = BACKBONE_ATOM_TYPE_ENCODER["N"]
    system.heavy_coordinates[:, ca] = [[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
    system.heavy_coordinates[0, n] = [0.0, 0.0, 0.0]
    system.heavy_coordinates[1, n] = [0.0, 0.0, 0.5]

    assert find_clash(system, 0, 1) == (0, 1)
    assert find_clashes(system, np.array([[0, 1]], dtype=np.int32)) == [(0, 1)]


def test_hetatm_clash_detection_and_flag():
    system = _empty_system(2)
    ca = BACKBONE_ATOM_TYPE_ENCODER["CA"]
    cb = HEAVY_ATOM_TYPE_ENCODER["ALA"]["CB"]
    system.heavy_coordinates[:, ca] = [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]]
    system.heavy_coordinates[0, cb] = [1.0, 0.0, 0.0]
    system.heavy_coordinates[1, cb] = [11.0, 0.0, 0.0]
    system.hetatm_records = [HetatmRecord("ZN", " ", "ZN", "A", 99, " ", 1.5, 0.0, 0.0)]
    system.hetatm_coordinates = np.array([[1.5, 0.0, 0.0]], dtype=np.float32)

    tree = build_hetatm_tree(system)
    assert tree is not None
    assert find_hetatm_clash(system, 0) == (0, -1)
    assert find_hetatm_clash(system, 1) is None
    assert find_hetatm_clashes(system, hetatm_tree=tree) == [0]

    nl = build_clash_neighbor_list(system)
    assert find_clashes(system, nl, check_hetatm=True, hetatm_tree=tree) == [(0, -1)]
    assert find_clashes(system, nl, check_hetatm=False, hetatm_tree=tree) == []


def test_incremental_residue_indexes_and_update_clashes():
    system = _empty_system(4)
    ca = BACKBONE_ATOM_TYPE_ENCODER["CA"]
    cb = HEAVY_ATOM_TYPE_ENCODER["ALA"]["CB"]
    system.heavy_coordinates[:, ca] = [
        [0.0, 0.0, 0.0],
        [4.0, 0.0, 0.0],
        [8.0, 0.0, 0.0],
        [12.0, 0.0, 0.0],
    ]
    # Pair (0, 2) clashes and res 3 clashes with HETATM
    system.heavy_coordinates[0, cb] = [3.0, 0.0, 0.0]
    system.heavy_coordinates[2, cb] = [3.5, 0.0, 0.0]
    system.heavy_coordinates[3, cb] = [20.0, 0.0, 0.0]
    system.hetatm_coordinates = np.array([[20.5, 0.0, 0.0]], dtype=np.float32)

    nl = build_clash_neighbor_list(system, cutoff=20.0)
    het_tree = build_hetatm_tree(system)
    clashes_0 = find_clashes(system, nl, check_hetatm=True, hetatm_tree=het_tree)
    assert clashes_0 == [(0, 2), (3, -1)]
    assert find_clashes(system, nl, residue_indexes=[0], hetatm_tree=het_tree) == [(0, 2)]

    # Fix residue 0 only; residue 3 HETATM clash remains
    system.heavy_coordinates[0, cb] = [-1.0, 0.0, 0.0]
    clashes_1 = update_clashes(system, nl, clashes_0, [0], check_hetatm=True, hetatm_tree=het_tree)
    assert clashes_1 == find_clashes(system, nl, check_hetatm=True, hetatm_tree=het_tree) == [(3, -1)]

    # Fix residue 3 HETATM clash, move residue 2 away, and introduce (1, 3) clash
    system.heavy_coordinates[2, cb] = [-5.0, 0.0, 0.0]
    system.heavy_coordinates[3, cb] = [4.2, 0.0, 0.0]
    system.heavy_coordinates[1, cb] = [4.0, 0.0, 0.0]
    clashes_2 = update_clashes(system, nl, clashes_1, [1, 2, 3], check_hetatm=True, hetatm_tree=het_tree)
    assert clashes_2 == find_clashes(system, nl, check_hetatm=True, hetatm_tree=het_tree) == [(1, 3)]
