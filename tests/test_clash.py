import numpy as np

from cgback.clash import build_clash_neighbor_list, find_clash, find_clashes
from cgback.parser import BACKBONE_ATOM_TYPE_ENCODER, HEAVY_ATOM_TYPE_ENCODER, RESIDUE_TYPE_ENCODER
from cgback.system import System


def _empty_system(num_residues: int) -> System:
    heavy_atoms = max(max(atoms.values()) for atoms in HEAVY_ATOM_TYPE_ENCODER.values()) + 1
    hydrogen_atoms = 16
    return System(
        chain_ids=np.zeros(num_residues, dtype=np.int32),
        residue_types=np.full(num_residues, RESIDUE_TYPE_ENCODER["ALA"], dtype=np.int32),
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
    expected = [result for i, j in neighbor_list if (result := find_clash(system, int(i), int(j))) is not None]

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
