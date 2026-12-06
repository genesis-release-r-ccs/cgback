import numpy as np
import pytest
import torch
from scipy.spatial import cKDTree

from cgback.dataloader import collate_fn
from cgback.dataset import (
    ATOM_ENCODER,
    CONNECTIVITY_ENCODER,
    RESIDUE_ENCODER,
    GraphDatasetItem,
    ProteinDataset,
    build_dataset,
    process_mask,
)
from cgback.parser import BACKBONE_ATOM_TYPE_ENCODER, HEAVY_ATOM_TYPE_ENCODER, RESIDUE_TYPE_ENCODER
from cgback.system import System


def test_process_mask():
    assert np.array_equal(process_mask("----"), np.array([False, False, False, False]))
    assert np.array_equal(process_mask("++++"), np.array([True, True, True, True]))
    assert np.array_equal(process_mask("-+++"), np.array([False, False, True, True]))
    assert np.array_equal(process_mask("+-++"), np.array([False, False, False, True]))
    assert np.array_equal(process_mask("++-+"), np.array([True, False, False, False]))
    assert np.array_equal(process_mask("+++-"), np.array([True, True, False, False]))


def _make_lipid_coords():
    np.random.seed(42)
    crd = [np.full((5, 15, 3), np.nan)]
    # L
    for idx in (0, 1, 2, 3, 5, 6, 7, 8):
        crd[0][0][idx] = np.random.randn(3)
    # I
    for idx in (0, 1, 2, 3, 5, 6, 7, 8):
        crd[0][1][idx] = np.random.randn(3)
    # P
    for idx in (0, 1, 2, 3, 5, 6, 7):
        crd[0][2][idx] = np.random.randn(3)
    # I
    for idx in (0, 1, 2, 3, 5, 6, 7, 8):
        crd[0][3][idx] = np.random.randn(3)
    # D
    for idx in (0, 1, 2, 3, 5, 6, 7, 8):
        crd[0][4][idx] = np.random.randn(3)
    return crd


def test_build_dataset():
    crd = _make_lipid_coords()
    seq = ["LIPID"]
    msk = ["+++++"]
    dataset = build_dataset(crd, seq, msk, 10.0)
    assert np.allclose(dataset["w"][0], crd[0][0][1])
    assert np.allclose(dataset["w"][5], crd[0][1][1])
    assert np.allclose(dataset["w"][10], crd[0][2][1])
    assert np.allclose(dataset["w"][15], crd[0][3][1])
    assert np.allclose(dataset["w"][20], crd[0][4][1])
    assert np.array_equal(dataset["h_offset"], np.array([0, 7, 14, 20, 27, 34]))
    assert np.array_equal(dataset["u_offset"], np.array([0, 5, 10, 15, 20, 25]))


def test_build_dataset_respects_mask():
    crd = _make_lipid_coords()
    seq = ["LIPID"]

    # "-++++" -> process_mask yields [False, False, True, True, True] => 3 graphs (P, I, D)
    ds_partial = build_dataset(crd, seq, ["-++++"], 10.0)
    assert len(ds_partial["h_offset"]) - 1 == 3
    # P has 6 target atoms, I has 7, D has 7 -> 6, 13, 20
    assert np.array_equal(ds_partial["h_offset"], np.array([0, 6, 13, 20]))
    assert np.allclose(ds_partial["w"][0], crd[0][2][1])

    # All masked out -> 0 graphs
    ds_empty = build_dataset(crd, seq, ["-----"], 10.0)
    assert len(ds_empty["h"]) == 0
    assert len(ds_empty["u"]) == 0
    assert np.array_equal(ds_empty["h_offset"], np.array([0]))
    assert np.array_equal(ds_empty["u_offset"], np.array([0]))


def _sample_system() -> System:
    heavy = np.full((4, 15, 3), np.nan, dtype=np.float32)
    ca = BACKBONE_ATOM_TYPE_ENCODER["CA"]
    heavy[0, ca] = [0.0, 0.0, 0.0]
    heavy[1, ca] = [3.8, 0.0, 0.0]
    heavy[2, ca] = [7.6, 0.0, 0.0]
    heavy[3, ca] = [10.0, 0.0, 0.0]  # chain 1, within 8A of res 2
    for i, res_name in enumerate(["ALA", "GLY", "SER", "PRO"]):
        for name, slot in HEAVY_ATOM_TYPE_ENCODER[res_name].items():
            if name not in ("CA", "OXT"):
                heavy[i, slot] = heavy[i, ca] + np.array([0.5, 0.1 * slot, 0.0], dtype=np.float32)

    return System(
        chain_ids=np.array([0, 0, 0, 1], dtype=np.uint32),
        residue_types=np.array(
            [RESIDUE_TYPE_ENCODER[r] for r in ("ALA", "GLY", "SER", "PRO")], dtype=np.uint8
        ),
        loc_types=np.array([0b01, 0b00, 0b10, 0b11], dtype=np.uint8),
        heavy_coordinates=heavy,
        hydrogen_coordinates=np.full((4, 16, 3), np.nan, dtype=np.float32),
        heavy_mask=np.ones(4, dtype=bool),
        hydrogen_mask=np.ones(4, dtype=bool),
    )


def test_protein_dataset_lazy_indexes_negative_and_bounds():
    system = _sample_system()
    ds = ProteinDataset(system, cutoff=8.0, indexes=[1, -1])
    assert len(ds) == 2
    assert list(ds.indexes) == [1, 3]

    ds_empty = ProteinDataset(system, cutoff=8.0, indexes=[])
    assert len(ds_empty) == 0

    with pytest.raises(IndexError):
        ProteinDataset(system, cutoff=8.0, indexes=[4])
    with pytest.raises(IndexError):
        ProteinDataset(system, cutoff=8.0, indexes=[-5])


def test_protein_dataset_features_connectivity_noise_false_and_shared_tree():
    system = _sample_system()
    ca_coords = np.ascontiguousarray(system.heavy_coordinates[:, 1, :], dtype=np.float32)
    tree = cKDTree(ca_coords)

    # Center on residue 1 (GLY, chain 0): neighbors within 8.0 A are 0 (N_TER), 1 (CENTRAL), 2 (C_TER), 3 (DISCONNECTED, chain 1, dist 6.2A)
    ds_no_tree = ProteinDataset(system, cutoff=8.0, indexes=[1], noise=False, tree=None)
    ds_with_tree = ProteinDataset(system, cutoff=8.0, indexes=[1], noise=False, tree=tree)

    item = ds_no_tree[0]
    item_t = ds_with_tree[0]

    assert item.hu.dtype == torch.float32
    assert item.hu.shape[1] == 60
    assert item.xw.dtype == torch.float32
    assert item.e.dtype == torch.int64
    assert item.e.shape[0] == 2
    assert torch.equal(item.hu, item_t.hu)
    assert torch.equal(item.xw, item_t.xw)
    assert torch.equal(item.e, item_t.e)

    # GLY target atoms: N, C, O -> num_h = 3; context: res 1, 0, 2, 3 -> num_u = 4
    assert item.num_h == 3
    assert item.num_u == 4
    num_nodes = item.num_h + item.num_u
    assert item.e.shape[1] == num_nodes * (num_nodes - 1)
    assert bool(torch.all(item.e[0] != item.e[1]))

    # Check noise=False puts exact relative coordinates in xw[:num_h]
    center_ca = system.heavy_coordinates[1, 1]
    expected_n = system.heavy_coordinates[1, 0] - center_ca
    assert torch.allclose(item.xw[0], torch.from_numpy(expected_n))

    # Check 60-dim features and connectivity on context rows (num_h .. num_h+3)
    res_offset = len(ATOM_ENCODER)
    conn_offset = res_offset + len(RESIDUE_ENCODER)
    assert item.hu[3, ATOM_ENCODER["CA"]] == 1.0
    assert item.hu[3, res_offset + RESIDUE_ENCODER["G"]] == 1.0
    assert item.hu[3, conn_offset + CONNECTIVITY_ENCODER["central"]] == 1.0
    assert item.hu[4, conn_offset + CONNECTIVITY_ENCODER["n_terminal"]] == 1.0
    assert item.hu[5, conn_offset + CONNECTIVITY_ENCODER["c_terminal"]] == 1.0
    assert item.hu[6, conn_offset + CONNECTIVITY_ENCODER["disconnected"]] == 1.0


def test_collate_fn_int32_large_counts_and_empty_batch():
    empty = collate_fn([])
    assert empty.hu.shape == (0, 60)
    assert empty.xw.shape == (0, 3)
    assert empty.e.shape == (2, 0)
    assert empty.num_h.dtype == torch.int32
    assert empty.num_u.dtype == torch.int32
    assert empty.mask.shape == (0, 1)

    item1 = GraphDatasetItem(
        hu=torch.zeros((5, 60), dtype=torch.float32),
        xw=torch.zeros((5, 3), dtype=torch.float32),
        e=torch.tensor([[0, 1], [1, 0]], dtype=torch.int64),
        num_h=3,
        num_u=2,
    )
    item2 = GraphDatasetItem(
        hu=torch.zeros((700, 60), dtype=torch.float32),
        xw=torch.zeros((700, 3), dtype=torch.float32),
        e=torch.tensor([[0, 1], [1, 0]], dtype=torch.int64),
        num_h=300,
        num_u=400,
    )
    batch = collate_fn([item1, item2])
    assert batch.num_h.dtype == torch.int32
    assert batch.num_u.dtype == torch.int32
    assert batch.num_h.tolist() == [3, 300]
    assert batch.num_u.tolist() == [2, 400]
    # Second graph's edge indices must be offset by 5
    assert batch.e[:, 2:].tolist() == [[5, 6], [6, 5]]
    assert int(batch.mask.sum().item()) == 303


def test_protein_dataset_missing_ca_target_vs_non_target():
    system = _sample_system()
    # Set residue 0 CA to NaN (non-target when indexes=[1, 2])
    system.heavy_coordinates[0, 1] = np.nan

    # Target residue 0 has NaN CA -> clear ValueError
    with pytest.raises(ValueError, match="missing or non-finite CA"):
        ProteinDataset(system, cutoff=8.0, indexes=[0])

    # Target residue 0 with Inf CA -> clear ValueError
    system.heavy_coordinates[0, 1] = [np.inf, 0.0, 0.0]
    with pytest.raises(ValueError, match="missing or non-finite CA"):
        ProteinDataset(system, cutoff=8.0, indexes=[0])
    system.heavy_coordinates[0, 1] = np.nan

    # Non-target residue 0 has NaN CA -> succeeds for target residues [1, 2]
    ds = ProteinDataset(system, cutoff=8.0, indexes=[1, 2], noise=False)
    assert len(ds) == 2
    assert ds.neighbor_lists[0] == [1, 2, 3]
    assert ds.neighbor_lists[1] == [1, 2, 3]
    item = ds[0]
    assert item.num_u == 3
    assert torch.isfinite(item.xw).all()


def test_build_dataset_with_nonfinite_ca_on_masked_residue():
    crd = _make_lipid_coords()
    crd[0][0, 1] = np.nan  # residue 0 masked out by "-++++"
    ds = build_dataset(crd, ["LIPID"], ["-++++"], 10.0)
    assert len(ds["h_offset"]) - 1 == 3
    assert np.isfinite(ds["x"]).all()
    assert np.isfinite(ds["w"]).all()


def test_graph_dataloader_item_pin_memory(monkeypatch):
    item1 = GraphDatasetItem(
        hu=torch.ones((3, 60), dtype=torch.float32),
        xw=torch.ones((3, 3), dtype=torch.float32),
        e=torch.tensor([[0, 1], [1, 0]], dtype=torch.int64),
        num_h=2,
        num_u=1,
    )
    batch = collate_fn([item1])

    pinned_calls = []
    orig_pin = torch.Tensor.pin_memory

    def spy_pin(self, device=None):
        pinned_calls.append((tuple(self.shape), self.dtype))
        if torch.cuda.is_available():
            return orig_pin(self)
        return self.clone()

    monkeypatch.setattr(torch.Tensor, "pin_memory", spy_pin)
    pinned = batch.pin_memory()
    assert len(pinned_calls) == 6
    assert pinned is not batch
    assert torch.equal(pinned.hu, batch.hu)
    assert torch.equal(pinned.xw, batch.xw)
    assert torch.equal(pinned.e, batch.e)
    assert torch.equal(pinned.num_h, batch.num_h)
    assert torch.equal(pinned.num_u, batch.num_u)
    assert torch.equal(pinned.mask, batch.mask)


def test_re11_protein_dataset_connectivity_respects_loc_types_chain_break():
    """Same chain_id with CTER/NTER break flags must encode DISCONNECTED, not N/C_TERMINAL."""
    system = _sample_system()
    # Put all 4 residues on chain_id=0, but insert a chain break between res 1 (CTER) and res 2 (NTER)
    system.chain_ids[:] = 0
    system.loc_types[:] = [0b01, 0b10, 0b01, 0b10]
    ds = ProteinDataset(system, cutoff=8.0, indexes=[1, 2], noise=False)
    conn_offset = len(ATOM_ENCODER) + len(RESIDUE_ENCODER)

    item_1 = ds[0]  # center=1 (CTER): neighbor 0 is N_TERMINAL, neighbor 2 is DISCONNECTED
    other_1 = [j for j in ds.neighbor_lists[0] if j != 1]
    assert item_1.hu[item_1.num_h + 1 + other_1.index(0), conn_offset + CONNECTIVITY_ENCODER["n_terminal"]] == 1.0
    assert item_1.hu[item_1.num_h + 1 + other_1.index(2), conn_offset + CONNECTIVITY_ENCODER["disconnected"]] == 1.0

    item_2 = ds[1]  # center=2 (NTER): neighbor 1 is DISCONNECTED, neighbor 3 is C_TERMINAL
    other_2 = [j for j in ds.neighbor_lists[1] if j != 2]
    assert item_2.hu[item_2.num_h + 1 + other_2.index(1), conn_offset + CONNECTIVITY_ENCODER["disconnected"]] == 1.0
    assert item_2.hu[item_2.num_h + 1 + other_2.index(3), conn_offset + CONNECTIVITY_ENCODER["c_terminal"]] == 1.0
