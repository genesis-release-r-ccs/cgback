from pathlib import Path

import numpy as np
import pytest

from cgback.parser import (
    BACKBONE_ATOM_TYPE_ENCODER,
    HEAVY_ATOM_TYPE_ENCODER,
    LOC_TYPE_ENCODER,
    RESIDUE_TYPE_ENCODER,
    system_from_pdb_path,
)
from cgback.penetration import (
    RESIDUE_RING_GROUP,
    bond_inside_ring,
    build_ring_descs_by_res,
    build_ring_neighbor_list,
    build_ring_reverse_index,
    find_dirty_penetrations,
    find_penetration,
    find_penetrations,
    find_residues_with_rings,
    initialize_ring_descriptors,
    update_penetrations,
    update_residue_aabbs,
    update_ring_descriptors,
)
from cgback.system import System


@pytest.fixture
def system(tmp_path):
    tmp_file = tmp_path / "test.pdb"
    tmp_file.write_text(
        "ATOM      1  N   SER A   1       0.000   0.000   0.000  1.00  0.00           N  \n"
        "ATOM      2  CA  SER A   1       0.000   0.000   0.000  1.00  0.00           C  \n"
        "ATOM      3  C   SER A   1       0.000   0.000   0.000  1.00  0.00           C  \n"
        "ATOM      4  O   SER A   1       0.000   0.000   0.000  1.00  0.00           O  \n"
        "ATOM      5  H   SER A   1       0.000   0.000   0.000  1.00  0.00           H  \n"
        "ATOM      6  N   THR A   2       0.000   0.000   0.000  1.00  0.00           N  \n"
        "ATOM      7  CA  THR A   2       0.000   0.000   0.000  1.00  0.00           C  \n"
        "ATOM      8  C   THR A   2       0.000   0.000   0.000  1.00  0.00           C  \n"
        "ATOM      9  O   THR A   2       0.000   0.000   0.000  1.00  0.00           O  \n"
        "ATOM     10  H   THR A   2       0.000   0.000   0.000  1.00  0.00           H  \n"
        "ATOM     11  N   PHE A   3       0.000   0.000   0.000  1.00  0.00           N  \n"
        "ATOM     12  CA  PHE A   3       0.000   0.000   0.000  1.00  0.00           C  \n"
        "ATOM     13  C   PHE A   3       0.000   0.000   0.000  1.00  0.00           C  \n"
        "ATOM     14  O   PHE A   3       0.000   0.000   0.000  1.00  0.00           O  \n"
        "ATOM     15  H   PHE A   3       0.000   0.000   0.000  1.00  0.00           H  \n"
        "ATOM      1  N   ALA B   1       0.000   0.000   0.000  1.00  0.00           N  \n"
        "ATOM      2  CA  ALA B   1       0.000   0.000   0.000  1.00  0.00           C  \n"
        "ATOM      3  C   ALA B   1       0.000   0.000   0.000  1.00  0.00           C  \n"
        "ATOM      4  O   ALA B   1       0.000   0.000   0.000  1.00  0.00           O  \n"
        "ATOM      5  H   ALA B   1       0.000   0.000   0.000  1.00  0.00           H  \n"
        "ATOM      6  N   PRO B   2       0.000   0.000   0.000  1.00  0.00           N  \n"
        "ATOM      7  CA  PRO B   2       0.000   0.000   0.000  1.00  0.00           C  \n"
        "ATOM      8  C   PRO B   2       0.000   0.000   0.000  1.00  0.00           C  \n"
        "ATOM      9  O   PRO B   2       0.000   0.000   0.000  1.00  0.00           O  \n"
        "ATOM     10  HD3 PRO B   2       0.000   0.000   0.000  1.00  0.00           H  \n"
        "ATOM     11  N   CYS B   3       0.000   0.000   0.000  1.00  0.00           N  \n"
        "ATOM     12  CA  CYS B   3       0.000   0.000   0.000  1.00  0.00           C  \n"
        "ATOM     13  C   CYS B   3       0.000   0.000   0.000  1.00  0.00           C  \n"
        "ATOM     14  O   CYS B   3       0.000   0.000   0.000  1.00  0.00           O  \n"
        "ATOM     15  H   CYS B   3       0.000   0.000   0.000  1.00  0.00           H  \n"
    )
    return system_from_pdb_path(tmp_file)


def test_find_residues_with_rings(system):
    indexes = find_residues_with_rings(system)
    assert np.array_equal(indexes, np.array([2, 4], dtype=np.uint64))


def test_find_penetrations_matches_pairwise_find_penetration():
    system = system_from_pdb_path(Path(__file__).parent / "data" / "aa_1a0s_with_penetration.pdb")
    ring_indexes = find_residues_with_rings(system)
    neighbor_list = build_ring_neighbor_list(system, ring_indexes)
    ring_descriptors = initialize_ring_descriptors(system, ring_indexes)

    expected = [
        result
        for ring_descriptor in ring_descriptors
        if (result := find_penetration(system, ring_descriptor, neighbor_list))[1] != -1
    ]

    assert find_penetrations(system, ring_descriptors, neighbor_list) == expected == [(6, 9)]


def _make_phe_ring_coords(center=(0.0, 0.0, 0.0), radius=1.4):
    cx, cy, cz = center
    angles = np.linspace(0.0, 2.0 * np.pi, 6, endpoint=False)
    return np.array(
        [[cx + radius * np.cos(a), cy + radius * np.sin(a), cz] for a in angles],
        dtype=np.float32,
    )


def _blank_system(res_names: list[str], chain_ids: list[int] | None = None) -> System:
    n = len(res_names)
    return System(
        chain_ids=np.array(chain_ids if chain_ids is not None else [0] * n, dtype=np.uint32),
        residue_types=np.array([RESIDUE_TYPE_ENCODER[r] for r in res_names], dtype=np.uint8),
        loc_types=np.full(n, LOC_TYPE_ENCODER["MIDDLE"], dtype=np.uint8),
        heavy_coordinates=np.full((n, 15, 3), np.nan, dtype=np.float32),
        hydrogen_coordinates=np.full((n, 16, 3), np.nan, dtype=np.float32),
        heavy_mask=np.zeros(n, dtype=bool),
        hydrogen_mask=np.zeros(n, dtype=bool),
    )


@pytest.mark.parametrize(("res_name", "atom_b"), [("GLN", "NE2"), ("GLU", "OE2")])
def test_gln_and_glu_sidechain_bond_penetration(res_name, atom_b):
    system = _blank_system(["PHE", res_name])
    ca = BACKBONE_ATOM_TYPE_ENCODER["CA"]
    system.heavy_coordinates[:, ca] = [[0.0, 0.0, 0.0], [3.8, 0.0, 0.0]]

    ring_atoms = ["CG", "CD1", "CE1", "CZ", "CE2", "CD2"]
    ring_coords = _make_phe_ring_coords()
    for name, coord in zip(ring_atoms, ring_coords, strict=True):
        system.heavy_coordinates[0, HEAVY_ATOM_TYPE_ENCODER["PHE"][name]] = coord

    enc = HEAVY_ATOM_TYPE_ENCODER[res_name]
    system.heavy_coordinates[1, enc["CD"]] = [0.0, 0.0, -1.0]
    system.heavy_coordinates[1, enc[atom_b]] = [0.0, 0.0, 1.0]

    ring_idxs = find_residues_with_rings(system)
    nl = build_ring_neighbor_list(system, ring_idxs)
    rds = initialize_ring_descriptors(system, ring_idxs)

    assert find_penetration(system, rds[0], nl) == (0, 1)
    assert find_penetrations(system, rds, nl) == [(0, 1)]


def test_inter_residue_peptide_bond_penetration_and_chain_guards():
    # Res 0: PHE ring at origin; Res 1..2: ALA-ALA whose C[1]-N[2] pierces the ring
    system = _blank_system(["PHE", "ALA", "ALA"], chain_ids=[0, 1, 1])
    system.loc_types[:] = [
        LOC_TYPE_ENCODER["NTER"] | LOC_TYPE_ENCODER["CTER"],
        LOC_TYPE_ENCODER["NTER"],
        LOC_TYPE_ENCODER["CTER"],
    ]
    ca = BACKBONE_ATOM_TYPE_ENCODER["CA"]
    c_slot = BACKBONE_ATOM_TYPE_ENCODER["C"]
    n_slot = BACKBONE_ATOM_TYPE_ENCODER["N"]
    system.heavy_coordinates[:, ca] = [[0.0, 0.0, 0.0], [3.5, 0.0, 0.0], [7.0, 0.0, 0.0]]

    for name, coord in zip(["CG", "CD1", "CE1", "CZ", "CE2", "CD2"], _make_phe_ring_coords(), strict=True):
        system.heavy_coordinates[0, HEAVY_ATOM_TYPE_ENCODER["PHE"][name]] = coord

    system.heavy_coordinates[1, c_slot] = [0.0, 0.0, -1.0]
    system.heavy_coordinates[2, n_slot] = [0.0, 0.0, 1.0]

    ring_idxs = find_residues_with_rings(system)
    nl = build_ring_neighbor_list(system, ring_idxs)
    rds = initialize_ring_descriptors(system, ring_idxs)
    pens = find_penetrations(system, rds, nl)
    assert len(pens) == 1 and pens[0][0] == 0 and pens[0][1] in (1, 2)

    # Across a chain break (different chain_ids) -> NO peptide bond penetration
    system.chain_ids[2] = 2
    assert find_penetrations(system, rds, nl) == []

    # Same chain_id but CTER on res 1 -> NO peptide bond penetration
    system.chain_ids[2] = 1
    system.loc_types[1] = LOC_TYPE_ENCODER["CTER"]
    assert find_penetrations(system, rds, nl) == []


def test_explicit_cyclic_ring_vertex_order_not_sorted():
    # TRP 6-ring: CE2(9), CZ2(10), CH2(11), CZ3(12), CE3(13), CD2(14) — wait:
    # PHE CG(6), CD1(7), CE1(8), CZ(9), CE2(10), CD2(11) — CD2(11) is adjacent to CG(6),
    # whereas sorted would put CE2(10) between CZ(9) and CD2(11) OK, EXCEPT look at PRO or HIS:
    # Actually test non-monotone vertex indices: e.g. TRP 5-ring is [6, 7, 8, 9, 14] and
    # PRO is [0, 1, 5, 6, 7], and check hexagon vertex order in bond_inside_ring:
    # If vertices are placed in cyclic polygon order (0, 2, 4, 1, 3, 5 indices scrambled),
    # sorted index order creates a self-intersecting bowtie whose total angle != 2*pi!
    assert RESIDUE_RING_GROUP["PHE"][0].tolist() == [6, 7, 8, 9, 10, 11]
    # TYR has OH at slot 10, so ring is CG(6)-CD1(7)-CE1(8)-CZ(9)-CE2(11)-CD2(12)
    assert RESIDUE_RING_GROUP["TYR"][0].tolist() == [6, 7, 8, 9, 11, 12]
    assert RESIDUE_RING_GROUP["HIS"][0].tolist() == [6, 7, 8, 9, 10]
    assert RESIDUE_RING_GROUP["PRO"][0].tolist() == [0, 1, 5, 6, 7]
    assert [g.tolist() for g in RESIDUE_RING_GROUP["TRP"]] == [
        [6, 7, 8, 9, 14],
        [9, 10, 11, 12, 13, 14],
    ]

    # Pentagon in cyclic order vs scrambled order
    angles = np.linspace(0.0, 2.0 * np.pi, 5, endpoint=False)
    pentagon = np.stack([np.cos(angles), np.sin(angles), np.zeros(5)], axis=1)
    assert bond_inside_ring(np.zeros(3), pentagon) is True
    # Star/non-cyclic permutation [0, 2, 4, 1, 3] has winding 4*pi != 2*pi
    assert bond_inside_ring(np.zeros(3), pentagon[[0, 2, 4, 1, 3]]) is False


def test_incremental_find_penetrations_and_update_penetrations():
    system = _blank_system(["PHE", "ALA", "ALA"])
    system.loc_types[:] = [
        LOC_TYPE_ENCODER["NTER"] | LOC_TYPE_ENCODER["CTER"],
        LOC_TYPE_ENCODER["NTER"],
        LOC_TYPE_ENCODER["CTER"],
    ]
    ca = BACKBONE_ATOM_TYPE_ENCODER["CA"]
    c_slot = BACKBONE_ATOM_TYPE_ENCODER["C"]
    n_slot = BACKBONE_ATOM_TYPE_ENCODER["N"]
    system.heavy_coordinates[:, ca] = [[0.0, 0.0, 0.0], [3.5, 0.0, 0.0], [7.0, 0.0, 0.0]]
    for name, coord in zip(["CG", "CD1", "CE1", "CZ", "CE2", "CD2"], _make_phe_ring_coords(), strict=True):
        system.heavy_coordinates[0, HEAVY_ATOM_TYPE_ENCODER["PHE"][name]] = coord

    # Initially no penetration
    ring_idxs = find_residues_with_rings(system)
    nl = build_ring_neighbor_list(system, ring_idxs)
    rds = initialize_ring_descriptors(system, ring_idxs)
    pens0 = find_penetrations(system, rds, nl)
    assert pens0 == []

    # Move C[1] and N[2] so peptide bond C[1]-N[2] pierces PHE[0]
    system.heavy_coordinates[1, c_slot] = [0.0, 0.0, -1.0]
    system.heavy_coordinates[2, n_slot] = [0.0, 0.0, 1.0]
    # Moving residue 2 affects ring 0 via neighbor 1/2
    assert find_penetrations(system, rds, nl, residue_indexes=[2]) == find_penetrations(system, rds, nl)
    pens1 = update_penetrations(system, rds, nl, pens0, [2])
    assert pens1 == find_penetrations(system, rds, nl)
    assert len(pens1) == 1

    # Move PHE[0] ring away -> penetration clears via update_ring_descriptors + update_penetrations
    for name, coord in zip(
        ["CG", "CD1", "CE1", "CZ", "CE2", "CD2"],
        _make_phe_ring_coords(center=(0.0, 10.0, 0.0)),
        strict=True,
    ):
        system.heavy_coordinates[0, HEAVY_ATOM_TYPE_ENCODER["PHE"][name]] = coord
    update_ring_descriptors(system, rds, residue_indexes=[0])
    pens2 = update_penetrations(system, rds, nl, pens1, [0])
    assert pens2 == find_penetrations(system, rds, nl) == []


def test_trp_two_ring_incremental_update_penetrations():
    # Res 0: TRP with 2 RingDescriptors (descriptor 0 = 5-ring, descriptor 1 = 6-ring)
    # Res 1 & Res 2: ALA residues whose C-O bonds can pierce 5-ring or 6-ring
    system = _blank_system(["TRP", "ALA", "ALA"], chain_ids=[0, 1, 2])
    system.loc_types[:] = LOC_TYPE_ENCODER["NTER"] | LOC_TYPE_ENCODER["CTER"]
    ca = BACKBONE_ATOM_TYPE_ENCODER["CA"]
    c_slot = BACKBONE_ATOM_TYPE_ENCODER["C"]
    o_slot = BACKBONE_ATOM_TYPE_ENCODER["O"]
    system.heavy_coordinates[:, ca] = [[0.0, 0.0, 0.0], [1.0, 0.0, 2.0], [3.5, 0.0, 2.0]]

    trp = HEAVY_ATOM_TYPE_ENCODER["TRP"]
    # Planar fused indole in z=0: 5-ring centered near (0, 0, 0), 6-ring centered near (2.2, 0, 0)
    trp_coords = {
        "CG": [-0.8, 0.7, 0.0],
        "CD1": [-1.2, -0.6, 0.0],
        "NE1": [0.0, -1.3, 0.0],
        "CE2": [1.0, -0.5, 0.0],
        "CD2": [0.6, 0.8, 0.0],
        "CZ2": [2.4, -1.0, 0.0],
        "CH2": [3.4, 0.0, 0.0],
        "CZ3": [3.0, 1.3, 0.0],
        "CE3": [1.7, 1.6, 0.0],
    }
    for name, coord in trp_coords.items():
        system.heavy_coordinates[0, trp[name]] = coord

    ring_idxs = find_residues_with_rings(system)
    nl = build_ring_neighbor_list(system, ring_idxs)
    rds = initialize_ring_descriptors(system, ring_idxs)
    assert len(rds) == 2
    assert (rds[0].ring_index, rds[0].descriptor_index) == (0, 0)
    assert (rds[1].ring_index, rds[1].descriptor_index) == (0, 1)

    # Both ALA[1] (into 5-ring) and ALA[2] (into 6-ring) pierce TRP
    system.heavy_coordinates[1, c_slot] = [0.0, 0.0, -1.0]
    system.heavy_coordinates[1, o_slot] = [0.0, 0.0, 1.0]
    system.heavy_coordinates[2, c_slot] = [2.2, 0.2, -1.0]
    system.heavy_coordinates[2, o_slot] = [2.2, 0.2, 1.0]
    pens_both = find_penetrations(system, rds, nl)
    assert pens_both == [(0, 1), (1, 2)]

    # Clear only ALA[1] (5-ring) -> incremental update keeps (1, 2) on 6-ring
    system.heavy_coordinates[1, c_slot] = [0.0, 0.0, 2.0]
    system.heavy_coordinates[1, o_slot] = [0.0, 0.0, 3.2]
    pens_six_only = update_penetrations(system, rds, nl, pens_both, [1])
    assert pens_six_only == find_penetrations(system, rds, nl) == [(1, 2)]

    # Move TRP ring away -> updating TRP descriptors clears remaining 6-ring penetration
    for name, coord in trp_coords.items():
        system.heavy_coordinates[0, trp[name]] = [coord[0], coord[1] + 8.0, coord[2]]
    update_ring_descriptors(system, rds, residue_indexes=[0])
    pens_cleared = update_penetrations(system, rds, nl, pens_six_only, [0])
    assert pens_cleared == find_penetrations(system, rds, nl) == []


def test_pro_ring_vs_preceding_peptide_bond():
    # Res 0: ALA, Res 1: PRO on same chain -> check C[0]-N[1] against PRO ring [N, CA, CB, CG, CD]
    system = _blank_system(["ALA", "PRO"], chain_ids=[0, 0])
    system.loc_types[:] = [LOC_TYPE_ENCODER["NTER"], LOC_TYPE_ENCODER["CTER"]]
    ca = BACKBONE_ATOM_TYPE_ENCODER["CA"]
    c_slot = BACKBONE_ATOM_TYPE_ENCODER["C"]
    pro = HEAVY_ATOM_TYPE_ENCODER["PRO"]

    system.heavy_coordinates[0, ca] = [-3.0, 0.0, 0.0]
    system.heavy_coordinates[1, ca] = [0.0, 0.0, 0.0]

    # Slightly puckered PRO pentagon in xy-plane with N[1] at (-1.2, 0.0, +0.15)
    system.heavy_coordinates[1, pro["N"]] = [-1.2, 0.0, 0.15]
    system.heavy_coordinates[1, pro["CA"]] = [0.0, 0.0, 0.0]
    system.heavy_coordinates[1, pro["CB"]] = [0.6, 1.3, 0.0]
    system.heavy_coordinates[1, pro["CG"]] = [-0.5, 2.1, -0.1]
    system.heavy_coordinates[1, pro["CD"]] = [-1.6, 1.3, 0.0]

    ring_idxs = find_residues_with_rings(system)
    nl = build_ring_neighbor_list(system, ring_idxs)
    rds = initialize_ring_descriptors(system, ring_idxs)

    # Normal external C[0] outside the ring -> no false penetration with PRO ring
    system.heavy_coordinates[0, c_slot] = [-2.4, -0.6, -0.4]
    assert find_penetrations(system, rds, nl) == []

    # Invalid folded C[0] placed on opposite side across the interior of PRO ring -> detected
    system.heavy_coordinates[0, c_slot] = [0.0, 1.1, -1.2]
    assert find_penetrations(system, rds, nl) == [(0, 0)]


def test_bug42_pro_shared_vertex_peptide_bond_excluded():
    """PRO's normal shared-vertex C[r-1]-N[r] bond (<= 1.55 A) is excluded even across ring plane."""
    system = _blank_system(["ALA", "PRO"], chain_ids=[0, 0])
    system.loc_types[:] = [LOC_TYPE_ENCODER["NTER"], LOC_TYPE_ENCODER["CTER"]]
    ca = BACKBONE_ATOM_TYPE_ENCODER["CA"]
    c_slot = BACKBONE_ATOM_TYPE_ENCODER["C"]
    pro = HEAVY_ATOM_TYPE_ENCODER["PRO"]

    system.heavy_coordinates[0, ca] = [-1.5, 1.0, -1.2]
    system.heavy_coordinates[1, ca] = [0.0, 0.0, 0.0]
    # Puckered PRO ring where N[1] sits at +z and C[0] sits at -z (<= 1.55 A from N[1])
    system.heavy_coordinates[1, pro["N"]] = [0.0, 1.1, 0.5]
    system.heavy_coordinates[1, pro["CA"]] = [0.0, 0.0, 0.0]
    system.heavy_coordinates[1, pro["CB"]] = [1.2, 0.6, 0.0]
    system.heavy_coordinates[1, pro["CG"]] = [1.0, 2.0, 0.0]
    system.heavy_coordinates[1, pro["CD"]] = [-0.4, 2.2, 0.0]
    system.heavy_coordinates[0, c_slot] = [0.0, 1.1, -0.8]  # d(C[0]-N[1]) = 1.30 A <= 1.55 A

    ring_idxs = find_residues_with_rings(system)
    nl = build_ring_neighbor_list(system, ring_idxs)
    rds = initialize_ring_descriptors(system, ring_idxs)
    assert find_penetrations(system, rds, nl) == []


def test_ring_descs_by_res_and_find_dirty_penetrations_equivalence():
    from cgback.penetration import compute_residue_aabbs

    # 1. Real 1A0S structure with penetration (ring residue vs neighbor residue vs unrelated residue)
    sys_1a0s = system_from_pdb_path(Path(__file__).parent / "data" / "aa_1a0s_with_penetration.pdb")
    ring_idxs = find_residues_with_rings(sys_1a0s)
    nl = build_ring_neighbor_list(sys_1a0s, ring_idxs)
    rds = initialize_ring_descriptors(sys_1a0s, ring_idxs)
    by_res = build_ring_descs_by_res(rds)
    rev_idx = build_ring_reverse_index(len(sys_1a0s), rds, nl)
    aabbs = compute_residue_aabbs(sys_1a0s)

    assert sum(len(v) for v in by_res.values()) == len(rds)
    ring_res = rds[6].residue_index
    # Dirty = ring_res (moving ring) and dirty = [9] (static ring, moving neighbor)
    for dirty in ([ring_res], [9], [ring_res, 9]):
        for ret_all in (False, True):
            got = sorted(
                find_dirty_penetrations(
                    sys_1a0s,
                    rds,
                    nl,
                    dirty,
                    reverse_index=rev_idx,
                    return_all=ret_all,
                    residue_aabbs=aabbs,
                )
            )
            full = sorted(
                find_penetrations(
                    sys_1a0s,
                    rds,
                    nl,
                    dirty,
                    reverse_index=rev_idx,
                    return_all=ret_all,
                    residue_aabbs=aabbs,
                )
            )
            assert got == full == [(6, 9)]

    # 2. Synthetic multi-ring + intra + peptide + disulfide fixture:
    #    - Ring 0 (PHE): pierced by clean intra ALA[1] AND dirty disulfide CYS[4]-CYS[5]
    #    - Ring 1 (PHE): pierced by dirty peptide C[2]-N[3]
    #    When only dirty=[2, 4] are checked, static Ring 0 must ONLY report dirty disulfide (4/5), NOT clean ALA[1]!
    sys_syn = _blank_system(["PHE", "ALA", "ALA", "ALA", "CYS", "CYS"], chain_ids=[0, 1, 2, 2, 3, 4])
    sys_syn.loc_types[:] = [
        LOC_TYPE_ENCODER["NTER"] | LOC_TYPE_ENCODER["CTER"],
        LOC_TYPE_ENCODER["NTER"] | LOC_TYPE_ENCODER["CTER"],
        LOC_TYPE_ENCODER["NTER"],
        LOC_TYPE_ENCODER["CTER"],
        LOC_TYPE_ENCODER["NTER"] | LOC_TYPE_ENCODER["CTER"],
        LOC_TYPE_ENCODER["NTER"] | LOC_TYPE_ENCODER["CTER"],
    ]
    ca = BACKBONE_ATOM_TYPE_ENCODER["CA"]
    c_slot = BACKBONE_ATOM_TYPE_ENCODER["C"]
    o_slot = BACKBONE_ATOM_TYPE_ENCODER["O"]
    n_slot = BACKBONE_ATOM_TYPE_ENCODER["N"]
    sg_slot = HEAVY_ATOM_TYPE_ENCODER["CYS"]["SG"]
    sys_syn.heavy_coordinates[:, ca] = [
        [0.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        [4.0, 0.0, 0.0],
        [7.5, 0.0, 0.0],
        [2.5, 2.5, 0.0],
        [4.5, 2.5, 0.0],
    ]
    for name, coord in zip(["CG", "CD1", "CE1", "CZ", "CE2", "CD2"], _make_phe_ring_coords(), strict=True):
        sys_syn.heavy_coordinates[0, HEAVY_ATOM_TYPE_ENCODER["PHE"][name]] = coord
    # Clean neighbor ALA[1] pierces Ring 0
    sys_syn.heavy_coordinates[1, c_slot] = [0.0, 0.0, -1.0]
    sys_syn.heavy_coordinates[1, o_slot] = [0.0, 0.0, 1.0]
    # Dirty peptide C[2]-N[3] pierces Ring 0
    sys_syn.heavy_coordinates[2, c_slot] = [0.4, 0.0, -1.0]
    sys_syn.heavy_coordinates[3, n_slot] = [0.4, 0.0, 1.0]
    # Dirty disulfide SG[4]-SG[5] (length 2.0 A) pierces Ring 0
    sys_syn.heavy_coordinates[4, sg_slot] = [-0.4, 0.0, -1.0]
    sys_syn.heavy_coordinates[5, sg_slot] = [-0.4, 0.0, 1.0]

    r_idx_s = find_residues_with_rings(sys_syn)
    nl_s = build_ring_neighbor_list(sys_syn, r_idx_s)
    rds_s = initialize_ring_descriptors(sys_syn, r_idx_s)
    by_res_s = build_ring_descs_by_res(rds_s)
    rev_s = build_ring_reverse_index(len(sys_syn), rds_s, nl_s)
    aabbs_s = compute_residue_aabbs(sys_syn)

    dirty_pens = sorted(
        find_dirty_penetrations(
            sys_syn,
            rds_s,
            nl_s,
            [2, 4],
            reverse_index=rev_s,
            disulfide_bonds=[(4, 5)],
            return_all=True,
            residue_aabbs=aabbs_s,
        )
    )
    # Must report peptide (2, 3) and disulfide (4, 5), and MUST NOT report clean ALA[1]!
    assert (0, 1) not in dirty_pens
    assert set(dirty_pens) == {(0, 2), (0, 3), (0, 4), (0, 5)}

    # update_ring_descriptors with ring_descs_by_res moves Ring 0 cleanly
    for name, coord in zip(
        ["CG", "CD1", "CE1", "CZ", "CE2", "CD2"],
        _make_phe_ring_coords(center=(0.0, 12.0, 0.0)),
        strict=True,
    ):
        sys_syn.heavy_coordinates[0, HEAVY_ATOM_TYPE_ENCODER["PHE"][name]] = coord
    update_ring_descriptors(sys_syn, rds_s, residue_indexes=[0], ring_descs_by_res=by_res_s)
    update_residue_aabbs(sys_syn, aabbs_s[0], aabbs_s[1], [0])
    assert (
        find_dirty_penetrations(
            sys_syn,
            rds_s,
            nl_s,
            [0],
            reverse_index=rev_s,
            disulfide_bonds=[(4, 5)],
            return_all=True,
            residue_aabbs=aabbs_s,
        )
        == []
    )
    # Verify ring_descs_by_res update matches full initialize_ring_descriptors
    rds_fresh = initialize_ring_descriptors(sys_syn, r_idx_s)
    assert np.allclose(rds_s[0].centroid, rds_fresh[0].centroid)
    assert np.allclose(rds_s[0].normal_vector, rds_fresh[0].normal_vector)
