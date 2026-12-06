import numpy as np
from scipy.spatial import cKDTree

from cgback.clash import (
    CLASH_CUTOFF_HEAVY_HEAVY,
    CLASH_CUTOFF_HEAVY_HYDROGEN,
    CLASH_CUTOFF_HYDROGEN_HYDROGEN,
    build_clash_neighbor_list,
    build_hetatm_tree,
    find_clash,
    find_clashes,
    find_hetatm_clash,
    find_hetatm_clashes,
    find_intra_clash,
    find_unfixable_ca_clashes,
    update_clashes,
)
from cgback.system import HetatmRecord, System
from cgback.topology import (
    BACKBONE_ATOM_TYPE_ENCODER,
    HEAVY_ATOM_TYPE_ENCODER,
    HYDROGEN_ATOM_TYPE_ENCODER,
    LOC_TYPE_ENCODER,
    RESIDUE_TYPE_ENCODER,
)


def _empty_system(num_residues: int, res_name: str = "ALA") -> System:
    heavy_atoms = max(max(atoms.values()) for atoms in HEAVY_ATOM_TYPE_ENCODER.values()) + 1
    hydrogen_atoms = 16
    return System(
        chain_ids=np.zeros(num_residues, dtype=np.int32),
        residue_types=np.full(num_residues, RESIDUE_TYPE_ENCODER[res_name], dtype=np.uint8),
        loc_types=np.zeros(num_residues, dtype=np.uint8),
        heavy_coordinates=np.full((num_residues, heavy_atoms, 3), np.nan, dtype=np.float32),
        hydrogen_coordinates=np.full((num_residues, hydrogen_atoms, 3), np.nan, dtype=np.float32),
        heavy_mask=np.zeros(num_residues, dtype=bool),
        hydrogen_mask=np.zeros(num_residues, dtype=bool),
    )


def test_find_clashes_matches_pairwise_find_clash_for_neighbor_list_and_kdtree():
    system = _empty_system(3)
    ca = BACKBONE_ATOM_TYPE_ENCODER["CA"]
    n = HEAVY_ATOM_TYPE_ENCODER["ALA"]["N"]

    system.heavy_coordinates[:, ca] = np.array([
        [0.0, 0.0, 0.0],
        [100.0, 0.0, 0.0],
        [0.0, 0.0, 5.0],
    ])
    system.heavy_coordinates[0, n] = np.array([0.0, 0.0, 0.0])
    system.heavy_coordinates[2, n] = np.array([0.0, 0.0, 1.4])  # < 1.6 A heavy-heavy

    neighbor_list = build_clash_neighbor_list(system, cutoff=20.0)
    expected = [
        result for i, j in neighbor_list if (result := find_clash(system, int(i), int(j))) is not None
    ]

    assert find_clashes(system, neighbor_list) == expected == [(0, 2)]
    assert find_clashes(system) == expected == [(0, 2)]


def test_pair_class_cutoffs_heavy_vs_hydrogen():
    """Heavy-heavy uses 1.6 A; heavy-H and H-H use 1.2 A."""
    assert CLASH_CUTOFF_HEAVY_HEAVY == 1.6
    assert CLASH_CUTOFF_HEAVY_HYDROGEN == 1.2
    assert CLASH_CUTOFF_HYDROGEN_HYDROGEN == 1.2

    ca = BACKBONE_ATOM_TYPE_ENCODER["CA"]
    cb = HEAVY_ATOM_TYPE_ENCODER["ALA"]["CB"]
    hb1 = HYDROGEN_ATOM_TYPE_ENCODER["ALA"]["HB1"]
    nl = np.array([[0, 1]], dtype=np.int32)

    # Heavy-heavy at 1.45 A -> CLASH (< 1.6)
    s_hh = _empty_system(2)
    s_hh.heavy_coordinates[:, ca] = [[0.0, 0.0, 0.0], [8.0, 0.0, 0.0]]
    s_hh.heavy_coordinates[0, cb] = [4.0, 0.0, 0.0]
    s_hh.heavy_coordinates[1, cb] = [5.45, 0.0, 0.0]
    assert find_clash(s_hh, 0, 1) == (0, 1)
    assert find_clashes(s_hh, nl) == [(0, 1)]
    assert find_clashes(s_hh) == [(0, 1)]

    # Heavy-H at 1.45 A -> OK (> 1.2), at 1.05 A -> CLASH (< 1.2)
    s_hy = _empty_system(2)
    s_hy.heavy_coordinates[:, ca] = [[0.0, 0.0, 0.0], [8.0, 0.0, 0.0]]
    s_hy.heavy_coordinates[0, cb] = [4.0, 0.0, 0.0]
    s_hy.hydrogen_coordinates[1, hb1] = [5.45, 0.0, 0.0]
    assert find_clash(s_hy, 0, 1) is None
    assert find_clashes(s_hy) == []

    s_hy.hydrogen_coordinates[1, hb1] = [5.05, 0.0, 0.0]
    assert find_clash(s_hy, 0, 1) == (0, 1)
    assert find_clashes(s_hy, nl) == [(0, 1)]
    assert find_clashes(s_hy) == [(0, 1)]


def test_exact_cross_peptide_exclusions_vs_real_backbone_clashes():
    """Exact 1-2/1-3 peptide pairs are excluded; non-bonded adjacent collisions are caught."""
    ca = BACKBONE_ATOM_TYPE_ENCODER["CA"]
    c = BACKBONE_ATOM_TYPE_ENCODER["C"]
    o = BACKBONE_ATOM_TYPE_ENCODER["O"]
    n = BACKBONE_ATOM_TYPE_ENCODER["N"]
    cb = HEAVY_ATOM_TYPE_ENCODER["ALA"]["CB"]
    h = HYDROGEN_ATOM_TYPE_ENCODER["ALA"]["H"]
    nl = np.array([[0, 1]], dtype=np.int32)

    # 1-2 peptide bond C[0]-N[1] at 1.33 A and 1-3 C[0]-H[1] at 1.15 A -> EXCLUDED
    s_ok = _empty_system(2)
    s_ok.heavy_coordinates[:, ca] = [[0.0, 0.0, 0.0], [3.8, 0.0, 0.0]]
    s_ok.heavy_coordinates[0, c] = [1.5, 0.0, 0.0]
    s_ok.heavy_coordinates[0, o] = [1.5, 1.23, 0.0]
    s_ok.heavy_coordinates[1, n] = [2.83, 0.0, 0.0]
    s_ok.hydrogen_coordinates[1, h] = [2.5, -0.5, 0.0]  # ~1.12 A from C[0]
    assert find_clash(s_ok, 0, 1) is None
    assert find_clashes(s_ok, nl) == []
    assert find_clashes(s_ok) == []

    # Non-bonded N[0]-N[1] at 0.5 A MUST be detected (no more blind [:5, :] hiding!)
    s_nn = _empty_system(2)
    s_nn.heavy_coordinates[:, ca] = [[0.0, 0.0, 0.0], [3.8, 0.0, 0.0]]
    s_nn.heavy_coordinates[0, n] = [1.0, 0.0, 0.0]
    s_nn.heavy_coordinates[1, n] = [1.5, 0.0, 0.0]
    assert find_clash(s_nn, 0, 1) == (0, 1)
    assert find_clashes(s_nn, nl) == [(0, 1)]
    assert find_clashes(s_nn) == [(0, 1)]

    # Non-bonded CB[0]-CA[1] at 1.0 A MUST be detected
    s_cb_ca = _empty_system(2)
    s_cb_ca.heavy_coordinates[:, ca] = [[0.0, 0.0, 0.0], [3.8, 0.0, 0.0]]
    s_cb_ca.heavy_coordinates[0, cb] = [2.8, 0.0, 0.0]
    assert find_clash(s_cb_ca, 0, 1) == (0, 1)
    assert find_clashes(s_cb_ca, nl) == [(0, 1)]
    assert find_clashes(s_cb_ca) == [(0, 1)]

    # PRO CD[1] is 1-3 to C[0] across the peptide bond -> excluded
    s_pro = _empty_system(2)
    s_pro.residue_types[:] = [RESIDUE_TYPE_ENCODER["ALA"], RESIDUE_TYPE_ENCODER["PRO"]]
    s_pro.heavy_coordinates[:, ca] = [[0.0, 0.0, 0.0], [3.8, 0.0, 0.0]]
    s_pro.heavy_coordinates[0, c] = [1.5, 0.0, 0.0]
    s_pro.heavy_coordinates[1, HEAVY_ATOM_TYPE_ENCODER["PRO"]["CD"]] = [2.9, 0.0, 0.0]
    assert find_clash(s_pro, 0, 1) is None
    assert find_clashes(s_pro, nl) == []

    # Chain break (CTER on res 0 / NTER on res 1): C[0]-N[1] is NOT peptide-bonded -> CLASH
    s_brk = _empty_system(2)
    s_brk.loc_types[:] = [LOC_TYPE_ENCODER["CTER"], LOC_TYPE_ENCODER["NTER"]]
    s_brk.heavy_coordinates[:, ca] = [[0.0, 0.0, 0.0], [6.0, 0.0, 0.0]]
    s_brk.heavy_coordinates[0, c] = [2.0, 0.0, 0.0]
    s_brk.heavy_coordinates[1, n] = [3.3, 0.0, 0.0]
    assert find_clash(s_brk, 0, 1) == (0, 1)
    assert find_clashes(s_brk, nl) == [(0, 1)]


def test_intra_residue_clash_detection():
    """Non-1-2/1-3 intra-residue collisions (e.g. folded ARG NH1 onto O) are detected."""
    s = _empty_system(1, res_name="ARG")
    ca = BACKBONE_ATOM_TYPE_ENCODER["CA"]
    o = BACKBONE_ATOM_TYPE_ENCODER["O"]
    nh1 = HEAVY_ATOM_TYPE_ENCODER["ARG"]["NH1"]
    s.heavy_coordinates[0, ca] = [0.0, 0.0, 0.0]
    s.heavy_coordinates[0, o] = [2.0, 0.0, 0.0]
    s.heavy_coordinates[0, nh1] = [2.5, 0.0, 0.0]  # 0.5 A from O (far > 1-3)
    assert find_intra_clash(s, 0) == (0, 0)
    assert find_clashes(s) == [(0, 0)]

    # Bonded CA-CB at 1.53 A must NOT trigger an intra-residue clash
    s_ok = _empty_system(1, res_name="ALA")
    s_ok.heavy_coordinates[0, ca] = [0.0, 0.0, 0.0]
    s_ok.heavy_coordinates[0, HEAVY_ATOM_TYPE_ENCODER["ALA"]["CB"]] = [1.53, 0.0, 0.0]
    assert find_intra_clash(s_ok, 0) is None
    assert find_clashes(s_ok) == []


def test_adjacent_different_chain_ids_are_not_masked():
    system = _empty_system(2)
    system.chain_ids[:] = [0, 1]
    ca = BACKBONE_ATOM_TYPE_ENCODER["CA"]
    c = BACKBONE_ATOM_TYPE_ENCODER["C"]
    n = BACKBONE_ATOM_TYPE_ENCODER["N"]
    system.heavy_coordinates[:, ca] = [[0.0, 0.0, 0.0], [5.0, 0.0, 0.0]]
    system.heavy_coordinates[0, c] = [2.0, 0.0, 0.0]
    system.heavy_coordinates[1, n] = [3.3, 0.0, 0.0]

    assert find_clash(system, 0, 1) == (0, 1)
    assert find_clashes(system, np.array([[0, 1]], dtype=np.int32)) == [(0, 1)]


def test_hetatm_clash_detection_and_unfixable_ca_clashes():
    system = _empty_system(3)
    ca = BACKBONE_ATOM_TYPE_ENCODER["CA"]
    cb = HEAVY_ATOM_TYPE_ENCODER["ALA"]["CB"]
    system.heavy_coordinates[:, ca] = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [10.0, 0.0, 0.0]]
    system.heavy_coordinates[2, cb] = [11.0, 0.0, 0.0]
    system.hetatm_records = [
        HetatmRecord("ZN", " ", "ZN", "A", 99, " ", 11.4, 0.0, 0.0),
        HetatmRecord("MG", " ", "MG", "A", 100, " ", 10.5, 0.0, 0.0),
    ]
    system.hetatm_coordinates = np.array([[11.4, 0.0, 0.0], [10.5, 0.0, 0.0]], dtype=np.float32)

    tree = build_hetatm_tree(system)
    assert tree is not None
    assert find_hetatm_clash(system, 2) == (2, -1)
    assert find_hetatm_clash(system, 0) is None
    assert find_hetatm_clashes(system, hetatm_tree=tree) == [2]

    # (0, 1) have CA-CA = 1.0 A <= 1.6 A (unfixable), and res 2 has CA-HETATM = 0.5 A <= 1.6 A
    unfixable = find_unfixable_ca_clashes(system, check_hetatm=True, hetatm_tree=tree)
    assert (0, 1) in unfixable
    assert (2, -1) in unfixable
    assert (2, -1) not in find_unfixable_ca_clashes(system, check_hetatm=False)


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
    # Place CBs away from CA[1] (y=3.0) so ONLY (0, 2) clashes and res 3 clashes with HETATM
    system.heavy_coordinates[0, cb] = [4.0, 3.0, 0.0]
    system.heavy_coordinates[2, cb] = [4.5, 3.0, 0.0]
    system.heavy_coordinates[3, cb] = [20.0, 0.0, 0.0]
    system.hetatm_coordinates = np.array([[20.5, 0.0, 0.0]], dtype=np.float32)

    nl = build_clash_neighbor_list(system, cutoff=20.0)
    ca_tree = cKDTree(system.heavy_coordinates[:, ca])
    het_tree = build_hetatm_tree(system)
    clashes_0 = find_clashes(system, nl, check_hetatm=True, hetatm_tree=het_tree)
    assert clashes_0 == [(0, 2), (3, -1)]
    assert find_clashes(system, check_hetatm=True, hetatm_tree=het_tree) == clashes_0
    assert find_clashes(system, nl, residue_indexes=[0], hetatm_tree=het_tree) == [(0, 2)]

    # Fix residue 0 only; residue 3 HETATM clash remains
    system.heavy_coordinates[0, cb] = [-1.0, 3.0, 0.0]
    clashes_1 = update_clashes(
        system, nl, clashes_0, [0], check_hetatm=True, hetatm_tree=het_tree, ca_tree=ca_tree
    )
    assert clashes_1 == find_clashes(system, check_hetatm=True, hetatm_tree=het_tree) == [(3, -1)]

    # Fix residue 3 HETATM clash, move residue 2 away, and introduce (1, 3) clash
    system.heavy_coordinates[2, cb] = [8.0, 5.0, 0.0]
    system.heavy_coordinates[3, cb] = [10.0, 3.0, 0.0]
    system.heavy_coordinates[1, cb] = [9.5, 3.0, 0.0]
    clashes_2 = update_clashes(
        system, nl, clashes_1, [1, 2, 3], check_hetatm=True, hetatm_tree=het_tree, ca_tree=ca_tree
    )
    assert clashes_2 == find_clashes(system, check_hetatm=True, hetatm_tree=het_tree) == [(1, 3)]


def test_incremental_find_and_update_clashes_with_nan_ca_residues():
    """B12: find_clashes(..., residue_indexes=...) / update_clashes with ca_tree=None catch CA=NaN clashes."""
    ca = BACKBONE_ATOM_TYPE_ENCODER["CA"]
    cb = HEAVY_ATOM_TYPE_ENCODER["ALA"]["CB"]

    # Case 1: 3 residues, res 0 has CA=NaN + finite CB clashing with res 1 CB
    sys3 = _empty_system(3)
    sys3.heavy_coordinates[0, ca] = [np.nan, np.nan, np.nan]
    sys3.heavy_coordinates[0, cb] = [4.0, 0.0, 0.0]
    sys3.heavy_coordinates[1, ca] = [4.0, 3.0, 0.0]
    sys3.heavy_coordinates[1, cb] = [4.5, 0.0, 0.0]  # 0.5 A from res 0 CB
    sys3.heavy_coordinates[2, ca] = [20.0, 0.0, 0.0]
    sys3.heavy_coordinates[2, cb] = [20.0, 1.5, 0.0]

    full = find_clashes(sys3)
    assert full == [(0, 1)]
    assert find_clashes(sys3, residue_indexes=[1], ca_tree=None) == full
    assert find_clashes(sys3, residue_indexes=[0], ca_tree=None) == full
    assert update_clashes(sys3, None, [], [1], ca_tree=None) == full

    # Moving res 0 CB away clears clash via update_clashes
    sys3.heavy_coordinates[0, cb] = [-10.0, 0.0, 0.0]
    assert update_clashes(sys3, None, full, [0], ca_tree=None) == []

    # Case 2: only 1 finite-CA residue + 1 CA=NaN residue carrying finite CB
    sys2 = _empty_system(2)
    sys2.heavy_coordinates[0, ca] = [np.nan, np.nan, np.nan]
    sys2.heavy_coordinates[0, cb] = [0.0, 0.0, 0.0]
    sys2.heavy_coordinates[1, ca] = [3.0, 0.0, 0.0]
    sys2.heavy_coordinates[1, cb] = [0.5, 0.0, 0.0]
    assert find_clashes(sys2) == [(0, 1)]
    assert find_clashes(sys2, residue_indexes=[1], ca_tree=None) == [(0, 1)]
    assert update_clashes(sys2, None, [], [1], ca_tree=None) == [(0, 1)]


def test_bug18_covalent_cap_hetatm_exclusions():
    """ACE/NME 1-2 & 1-3 pairs are excluded from HETATM clashes while distant overlaps still clash."""
    ca = BACKBONE_ATOM_TYPE_ENCODER["CA"]
    n_slot = BACKBONE_ATOM_TYPE_ENCODER["N"]
    c_slot = BACKBONE_ATOM_TYPE_ENCODER["C"]
    o_slot = BACKBONE_ATOM_TYPE_ENCODER["O"]
    cb = HEAVY_ATOM_TYPE_ENCODER["ALA"]["CB"]

    s = _empty_system(2)
    s.loc_types[:] = [LOC_TYPE_ENCODER["NTER"], LOC_TYPE_ENCODER["CTER"]]
    s.chain_names = np.array(["A", "A"], dtype=object)
    s.heavy_coordinates[0, n_slot] = [0.0, 0.0, 0.0]
    s.heavy_coordinates[0, ca] = [1.45, 0.0, 0.0]
    s.heavy_coordinates[0, c_slot] = [2.0, 1.4, 0.0]
    s.heavy_coordinates[1, n_slot] = [3.3, 1.4, 0.0]
    s.heavy_coordinates[1, ca] = [4.0, 2.5, 0.0]
    s.heavy_coordinates[1, c_slot] = [5.4, 2.5, 0.0]
    s.heavy_coordinates[1, o_slot] = [6.0, 1.4, 0.0]

    # ACE.C at 1.33 A from N[0] (1-2 bond) and 1.33 A NME.N from C[1] (1-2 bond)
    ace_c = np.array([-1.33, 0.0, 0.0], dtype=np.float32)
    nme_n = np.array([6.73, 2.5, 0.0], dtype=np.float32)
    s.hetatm_records = [
        HetatmRecord("C", " ", "ACE", "A", 0, " ", float(ace_c[0]), float(ace_c[1]), float(ace_c[2]), record_type="ATOM", before_residue_idx=0),
        HetatmRecord("N", " ", "NME", "A", 3, " ", float(nme_n[0]), float(nme_n[1]), float(nme_n[2]), record_type="ATOM", before_residue_idx=2),
    ]
    s.hetatm_coordinates = np.asarray([ace_c, nme_n], dtype=np.float32)

    assert find_hetatm_clash(s, 0) is None
    assert find_hetatm_clash(s, 1) is None
    assert find_hetatm_clashes(s) == []
    assert find_unfixable_ca_clashes(s, check_hetatm=True) == set()

    # Non-bonded CB[0] overlapping ACE.C (0.5 A) MUST still be detected
    s.heavy_coordinates[0, cb] = [-1.0, 0.0, 0.0]
    assert find_hetatm_clash(s, 0) == (0, -1)
    assert find_hetatm_clashes(s) == [0]


def test_bug21_unfixable_ca_hetatm_only_suppresses_that_hetatm_and_bug44_far_sidechain_clash():
    from cgback.clash import find_unfixable_ca_hetatm_pairs

    ca = BACKBONE_ATOM_TYPE_ENCODER["CA"]
    cb = HEAVY_ATOM_TYPE_ENCODER["ALA"]["CB"]

    # BUG-21: HETATM[0] overlaps CA[0] (unfixable), HETATM[1] clashes with CB[0] (fixable)
    s = _empty_system(1)
    s.heavy_coordinates[0, ca] = [0.0, 0.0, 0.0]
    s.heavy_coordinates[0, cb] = [5.0, 0.0, 0.0]
    s.hetatm_records = [
        HetatmRecord("ZN", " ", "ZN", "Z", 1, " ", 0.2, 0.0, 0.0),
        HetatmRecord("MG", " ", "MG", "Z", 2, " ", 5.4, 0.0, 0.0),
    ]
    s.hetatm_coordinates = np.array([[0.2, 0.0, 0.0], [5.4, 0.0, 0.0]], dtype=np.float32)

    unfix_pairs = find_unfixable_ca_hetatm_pairs(s)
    assert unfix_pairs == {(0, 0)}
    # Excluding ONLY (0, 0) still detects the fixable clash with HETATM[1]
    assert find_hetatm_clash(s, 0, excluded_hetatm_pairs=unfix_pairs) == (0, -1)
    assert find_hetatm_clashes(s, excluded_hetatm_pairs=unfix_pairs) == [0]
    assert find_clashes(s, check_hetatm=True, excluded_hetatm_pairs=unfix_pairs) == [(0, -1)]

    # Moving CB[0] away clears the fixable clash while HETATM[0] remains excluded
    s.heavy_coordinates[0, cb] = [0.0, 1.5, 0.0]
    assert find_clashes(s, check_hetatm=True, excluded_hetatm_pairs=unfix_pairs) == []

    # BUG-44: Exploded sidechain > 20 A CA-CA distance caught by incremental update_clashes
    s_far = _empty_system(2)
    s_far.chain_ids[:] = [0, 1]
    s_far.heavy_coordinates[:, ca] = [[0.0, 0.0, 0.0], [25.0, 0.0, 0.0]]
    s_far.heavy_coordinates[0, cb] = [12.5, 0.0, 0.0]
    s_far.heavy_coordinates[1, cb] = [13.0, 0.0, 0.0]  # 0.5 A apart despite CA-CA = 25 A
    t_far = cKDTree(s_far.heavy_coordinates[:, ca])
    assert find_clashes(s_far, ca_tree=t_far) == [(0, 1)]
    assert find_clashes(s_far, residue_indexes=[1], ca_tree=t_far) == [(0, 1)]
    assert update_clashes(s_far, None, [], [1], ca_tree=t_far) == [(0, 1)]


def test_bug18_cap_exclusions_with_preceding_hydrogen_hetatms():
    """Cap 1-2/1-3 clash exclusions must still align when hydrogen records precede ACE.C/NME.N."""
    ca = BACKBONE_ATOM_TYPE_ENCODER["CA"]
    n_slot = BACKBONE_ATOM_TYPE_ENCODER["N"]
    c_slot = BACKBONE_ATOM_TYPE_ENCODER["C"]
    o_slot = BACKBONE_ATOM_TYPE_ENCODER["O"]

    s = _empty_system(2)
    s.loc_types[:] = [LOC_TYPE_ENCODER["NTER"], LOC_TYPE_ENCODER["CTER"]]
    s.chain_names = np.array(["A", "A"], dtype=object)
    s.heavy_coordinates[0, n_slot] = [0.0, 0.0, 0.0]
    s.heavy_coordinates[0, ca] = [1.45, 0.0, 0.0]
    s.heavy_coordinates[0, c_slot] = [2.0, 1.4, 0.0]
    s.heavy_coordinates[1, n_slot] = [3.3, 1.4, 0.0]
    s.heavy_coordinates[1, ca] = [4.0, 2.5, 0.0]
    s.heavy_coordinates[1, c_slot] = [5.4, 2.5, 0.0]
    s.heavy_coordinates[1, o_slot] = [6.0, 1.4, 0.0]

    ace_ch3 = np.array([-2.0, 1.2, 0.0], dtype=np.float32)
    ace_c = np.array([-1.33, 0.0, 0.0], dtype=np.float32)
    nme_n = np.array([6.73, 2.5, 0.0], dtype=np.float32)
    # Standard all-atom ACE/NME includes hydrogens in hetatm_records, omitted from hetatm_coordinates
    s.hetatm_records = [
        HetatmRecord("HH31", " ", "ACE", "A", 0, " ", -2.5, 2.0, 0.0, element="H", record_type="ATOM", before_residue_idx=0),
        HetatmRecord("CH3", " ", "ACE", "A", 0, " ", float(ace_ch3[0]), float(ace_ch3[1]), float(ace_ch3[2]), element="C", record_type="ATOM", before_residue_idx=0),
        HetatmRecord("HH32", " ", "ACE", "A", 0, " ", -2.5, 0.4, 0.0, element="H", record_type="ATOM", before_residue_idx=0),
        HetatmRecord("C", " ", "ACE", "A", 0, " ", float(ace_c[0]), float(ace_c[1]), float(ace_c[2]), element="C", record_type="ATOM", before_residue_idx=0),
        HetatmRecord("N", " ", "NME", "A", 3, " ", float(nme_n[0]), float(nme_n[1]), float(nme_n[2]), element="N", record_type="ATOM", before_residue_idx=2),
    ]
    s.hetatm_coordinates = np.asarray([ace_ch3, ace_c, nme_n], dtype=np.float32)

    assert find_hetatm_clash(s, 0) is None
    assert find_hetatm_clash(s, 1) is None
    assert find_hetatm_clashes(s) == []
    assert find_unfixable_ca_clashes(s, check_hetatm=True) == set()
