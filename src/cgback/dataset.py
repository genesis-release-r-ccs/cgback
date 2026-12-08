"""Local residue graph dataset and dynamic edge-budget batching for CGBack."""

from __future__ import annotations

import os
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import torch
from numpy.typing import NDArray
from scipy.spatial import cKDTree
from torch import Tensor

from cgback.system import System
from cgback.topology import (
    ATOM_DECODER,
    ATOM_ENCODER,
    ATOM_NAME_DICT,
    ATOM_NAME_LIST,
    CONNECTIVITY_DECODER,
    CONNECTIVITY_ENCODER,
    LOC_TYPE_ENCODER,
    RESIDUE_DECODER,
    RESIDUE_ENCODER,
    RESIDUE_NAME_LIST,
    RESIDUE_ONE_TO_NUM_ATOMS,
    RESIDUE_TYPE_321,
    RESIDUE_TYPE_DECODER,
    Connectivity,
)

__all__ = [
    "ATOM_DECODER",
    "ATOM_ENCODER",
    "ATOM_NAME_DICT",
    "ATOM_NAME_LIST",
    "CONNECTIVITY_DECODER",
    "CONNECTIVITY_ENCODER",
    "Connectivity",
    "EdgeBudgetBatchSampler",
    "GraphDatasetItem",
    "ProteinDataset",
    "RESIDUE_DECODER",
    "RESIDUE_ENCODER",
    "RESIDUE_NAME_LIST",
    "RESIDUE_ONE_TO_NUM_ATOMS",
    "RESIDUE_TYPE_321",
    "RESIDUE_TYPE_DECODER",
    "build_dataset",
    "process_mask",
]

_NUM_ATOM_CLASSES = len(ATOM_ENCODER)
_NUM_RESIDUE_CLASSES = len(RESIDUE_ENCODER)
_NUM_CONNECTIVITY_CLASSES = len(CONNECTIVITY_ENCODER)
_NUM_NODE_FEATURES = _NUM_ATOM_CLASSES + _NUM_RESIDUE_CLASSES + _NUM_CONNECTIVITY_CLASSES
_RESIDUE_OFFSET = _NUM_ATOM_CLASSES
_CONNECTIVITY_OFFSET = _NUM_ATOM_CLASSES + _NUM_RESIDUE_CLASSES
_CA_ATOM_IDX = ATOM_ENCODER["CA"]
_NTER_FLAG = LOC_TYPE_ENCODER["NTER"]
_CTER_FLAG = LOC_TYPE_ENCODER["CTER"]

_RESIDUE_TYPE_TO_ONE_LETTER: tuple[str, ...] = tuple(
    RESIDUE_TYPE_321[res3] for res3 in RESIDUE_TYPE_DECODER
)
_RESIDUE_TYPE_TO_DATASET_IDX: tuple[int, ...] = tuple(
    RESIDUE_ENCODER[res1] for res1 in _RESIDUE_TYPE_TO_ONE_LETTER
)
_RESIDUE_TYPE_TO_DATASET_IDX_ARR: NDArray[np.intp] = np.asarray(
    _RESIDUE_TYPE_TO_DATASET_IDX, dtype=np.intp
)

_RESIDUE_TARGET_SLOT_INDICES: tuple[NDArray[np.intp], ...] = tuple(
    np.array(
        [kdx for kdx, name in enumerate(ATOM_NAME_DICT[res1]) if name not in ("CA", "OXT", "PAD")],
        dtype=np.intp,
    )
    for res1 in _RESIDUE_TYPE_TO_ONE_LETTER
)
_RESIDUE_TARGET_ATOM_INDICES: tuple[tuple[int, ...], ...] = tuple(
    tuple(ATOM_ENCODER[name] for name in ATOM_NAME_DICT[res1] if name not in ("CA", "OXT", "PAD"))
    for res1 in _RESIDUE_TYPE_TO_ONE_LETTER
)
_RESIDUE_NUM_TARGET_ATOMS: tuple[int, ...] = tuple(len(idxs) for idxs in _RESIDUE_TARGET_ATOM_INDICES)


def _build_residue_h_template_np(r_type: int) -> NDArray[np.float32]:
    atom_idxs = _RESIDUE_TARGET_ATOM_INDICES[r_type]
    template = np.zeros((len(atom_idxs), _NUM_NODE_FEATURES), dtype=np.float32)
    if atom_idxs:
        rows = np.arange(len(atom_idxs), dtype=np.intp)
        template[rows, np.asarray(atom_idxs, dtype=np.intp)] = 1.0
        template[:, _RESIDUE_OFFSET + _RESIDUE_TYPE_TO_DATASET_IDX[r_type]] = 1.0
        template[:, _CONNECTIVITY_OFFSET + Connectivity.CENTRAL.value] = 1.0
    return template


_RESIDUE_H_TEMPLATE_NP: tuple[NDArray[np.float32], ...] = tuple(
    _build_residue_h_template_np(r_type) for r_type in range(len(RESIDUE_TYPE_DECODER))
)


def _build_complete_graph_edges(num_nodes: int) -> Tensor:
    if num_nodes < 2:
        return torch.empty((2, 0), dtype=torch.int64)
    nodes = torch.arange(num_nodes, dtype=torch.int64)
    gi, gj = torch.meshgrid(nodes, nodes, indexing="ij")
    mask = gi != gj
    return torch.stack((gi[mask], gj[mask]), dim=0).contiguous()


@lru_cache(maxsize=256)
def _complete_graph_edges_cached(num_nodes: int) -> Tensor:
    return _build_complete_graph_edges(num_nodes)


def _complete_graph_edges(num_nodes: int) -> Tensor:
    if num_nodes <= 96:
        return _complete_graph_edges_cached(num_nodes)
    return _build_complete_graph_edges(num_nodes)


def _complete_graph_edges_np(num_nodes: int) -> NDArray[np.int64]:
    return _complete_graph_edges(num_nodes).numpy()


@dataclass
class GraphDatasetItem:
    hu: Tensor
    xw: Tensor
    e: Tensor
    num_h: int | NDArray
    num_u: int | NDArray


def process_mask(mask: str) -> NDArray[np.bool_]:
    num_elem = len(mask)
    pad_mask = "+" + mask + "+"
    new_mask = np.full(num_elem, True)
    for idx in range(num_elem):
        if "-" in pad_mask[idx : idx + 3]:
            new_mask[idx] = False
    return new_mask


def build_dataset(
    coordinates: list[NDArray],
    sequences: list[str],
    masks: Sequence[str | NDArray] | None,
    cutoff: float,
    chains: list[NDArray] | None = None,
) -> dict[str, NDArray]:
    if chains is None:
        chains = [np.ones(len(seq), dtype=np.uint64) for seq in sequences]
    if masks is None:
        masks = ["+" * len(seq) for seq in sequences]

    total_h = 0
    total_u = 0
    total_g = 0
    active_indices_list: list[NDArray[np.intp]] = []
    neighbor_lists: list[list[list[int]] | NDArray] = []
    for crd, seq, msk in zip(coordinates, sequences, masks, strict=True):
        proc_msk = process_mask(msk) if isinstance(msk, str) else np.asarray(msk, dtype=bool)
        crd_ca = crd[:, 1, :]
        valid_mask = np.isfinite(crd_ca).all(axis=1)
        active_idx = np.flatnonzero(proc_msk & valid_mask)
        active_indices_list.append(active_idx)
        num_graphs = len(active_idx)
        if num_graphs == 0:
            neighbor_lists.append([])
            continue

        if valid_mask.all():
            tree = cKDTree(crd_ca)
            neighbor_list = tree.query_ball_point(crd_ca[active_idx], r=cutoff, return_sorted=True)
        else:
            valid_indices = np.flatnonzero(valid_mask)
            tree = cKDTree(crd_ca[valid_mask])
            raw_neighbors = tree.query_ball_point(crd_ca[active_idx], r=cutoff, return_sorted=True)
            neighbor_list = [[int(valid_indices[j]) for j in nbrs] for nbrs in raw_neighbors]
        neighbor_lists.append(neighbor_list)
        total_u += sum(len(neighbors) for neighbors in neighbor_list)
        num_atoms = np.array([RESIDUE_ONE_TO_NUM_ATOMS[res] for res in seq], dtype=np.intp)
        total_h += int(num_atoms[active_idx].sum()) - 2 * num_graphs
        total_g += num_graphs

    all_h = np.zeros((total_h, 3), dtype=np.uint8)
    all_u = np.zeros((total_u, 3), dtype=np.uint8)
    all_x = np.zeros((total_h, 3), dtype=np.float32)
    all_w = np.zeros((total_u, 3), dtype=np.float32)
    all_h_offset = np.zeros((total_g + 1,), dtype=np.uint64)
    all_u_offset = np.zeros((total_g + 1,), dtype=np.uint64)
    current_h = 0
    current_u = 0
    current_g = 0
    for crd, seq, active_idx, ngh, chn in zip(
        coordinates, sequences, active_indices_list, neighbor_lists, chains, strict=True
    ):
        if len(active_idx) == 0:
            continue
        for idx, neighbors in zip(active_idx.tolist(), ngh, strict=True):
            atm_f: list[NDArray[np.intp]] = []
            atm_x: list[NDArray[np.float32]] = []
            ctx_f: list[NDArray[np.intp]] = []
            ctx_x: list[NDArray[np.float32]] = []
            for jdx in neighbors:
                if idx == jdx:
                    for kdx, name in enumerate(ATOM_NAME_DICT[seq[jdx]]):
                        if name == "OXT" or name == "PAD":
                            continue
                        a = ATOM_ENCODER[name]
                        r = RESIDUE_ENCODER[seq[jdx]]
                        c = Connectivity.CENTRAL.value
                        f = np.array([a, r, c]).reshape((-1, 3))
                        x = crd[jdx][kdx].reshape((-1, 3))
                        if name == "CA":
                            ctx_f.insert(0, f)
                            ctx_x.insert(0, x)
                        else:
                            atm_f.append(f)
                            atm_x.append(x)
                else:
                    a = ATOM_ENCODER["CA"]
                    r = RESIDUE_ENCODER[seq[jdx]]
                    if idx == jdx + 1 and chn[idx] == chn[jdx]:
                        c = Connectivity.N_TERMINAL.value
                    elif idx == jdx - 1 and chn[idx] == chn[jdx]:
                        c = Connectivity.C_TERMINAL.value
                    else:
                        c = Connectivity.DISCONNECTED.value
                    f = np.array([a, r, c]).reshape((-1, 3))
                    x = crd[jdx][1].reshape((-1, 3))
                    ctx_f.append(f)
                    ctx_x.append(x)

            h = np.concatenate(atm_f)
            x = np.concatenate(atm_x)
            u = np.concatenate(ctx_f)
            w = np.concatenate(ctx_x)
            num_h = len(h)
            num_u = len(u)

            if np.isnan(x).any() or np.isnan(w).any():
                continue

            all_h[current_h : current_h + num_h] = h
            all_x[current_h : current_h + num_h] = x
            all_u[current_u : current_u + num_u] = u
            all_w[current_u : current_u + num_u] = w

            current_h += num_h
            current_u += num_u
            current_g += 1

            all_h_offset[current_g] = current_h
            all_u_offset[current_g] = current_u

    return {
        "h": all_h[:current_h],
        "u": all_u[:current_u],
        "x": all_x[:current_h],
        "w": all_w[:current_u],
        "h_offset": all_h_offset[: current_g + 1],
        "u_offset": all_u_offset[: current_g + 1],
    }


class ProteinDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        system: System,
        cutoff: float,
        indexes: Sequence[int] | NDArray | None = None,
        noise: bool = True,
        tree: cKDTree | None = None,
        *,
        generator: torch.Generator | None = None,
        init_coords: NDArray[np.float32] | None = None,
    ) -> None:
        self.system = system
        self.cutoff = cutoff
        self.noise = noise
        self.generator = generator
        self.init_coords = init_coords

        num_residues = len(system)
        self.indexes: NDArray[np.intp]
        if indexes is None:
            self.indexes = np.arange(num_residues, dtype=np.intp)
        else:
            idx_arr: NDArray[np.intp] = np.asarray(indexes, dtype=np.intp).reshape(-1)
            if len(idx_arr) > 0:
                idx_arr = np.asarray(
                    np.where(idx_arr < 0, idx_arr + num_residues, idx_arr), dtype=np.intp
                )
                if np.any((idx_arr < 0) | (idx_arr >= num_residues)):
                    raise IndexError(
                        f"Residue index out of bounds for system of length {num_residues}"
                    )
            self.indexes = idx_arr

        if num_residues > 0:
            self.ca_coords = np.ascontiguousarray(system.heavy_coordinates[:, 1, :], dtype=np.float32)
        else:
            self.ca_coords = np.empty((0, 3), dtype=np.float32)
        self.chain_ids = system.chain_ids
        self.loc_types = system.loc_types
        self.residue_types = system.residue_types

        if len(self.indexes) > 0:
            target_ca = self.ca_coords[self.indexes]
            if not np.isfinite(target_ca).all():
                bad_mask = ~np.isfinite(target_ca).all(axis=1)
                bad_idxs = self.indexes[bad_mask].tolist()
                raise ValueError(
                    f"Target residue(s) {bad_idxs} have missing or non-finite CA coordinates."
                )

            if tree is not None:
                self.neighbor_lists = tree.query_ball_point(
                    target_ca, r=cutoff, return_sorted=True
                )
            else:
                valid_mask = np.isfinite(self.ca_coords).all(axis=1)
                if valid_mask.all():
                    ca_tree = cKDTree(self.ca_coords)
                    self.neighbor_lists = ca_tree.query_ball_point(
                        target_ca, r=cutoff, return_sorted=True
                    )
                else:
                    valid_indices = np.flatnonzero(valid_mask)
                    ca_tree = cKDTree(self.ca_coords[valid_mask])
                    raw_neighbors = ca_tree.query_ball_point(
                        target_ca, r=cutoff, return_sorted=True
                    )
                    self.neighbor_lists = [
                        [int(valid_indices[j]) for j in nbrs] for nbrs in raw_neighbors
                    ]
        else:
            self.neighbor_lists = []

        self.meta = {
            "atom_encoder": ATOM_ENCODER,
            "atom_decoder": ATOM_DECODER,
            "residue_encoder": RESIDUE_ENCODER,
            "residue_decoder": RESIDUE_DECODER,
            "connectivity_encoder": CONNECTIVITY_ENCODER,
            "connectivity_decoder": CONNECTIVITY_DECODER,
            "num_node_features": _NUM_NODE_FEATURES,
            "num_graphs": len(self.indexes),
        }

    def edge_counts(self) -> list[int]:
        """Return directed edge count N*(N-1) for each item in this dataset."""
        counts: list[int] = []
        for item_idx, res_idx in enumerate(self.indexes.tolist()):
            r_type = int(self.residue_types[res_idx])
            num_h = _RESIDUE_NUM_TARGET_ATOMS[r_type]
            nbrs = self.neighbor_lists[item_idx]
            num_u = len(nbrs) if res_idx in nbrs else len(nbrs) + 1
            n = num_h + num_u
            counts.append(n * (n - 1))
        return counts

    def __len__(self) -> int:
        return len(self.indexes)

    def __getitem__(self, item_idx: int) -> GraphDatasetItem:
        hu_np, xw_np, _, num_h_list, num_u_list, _ = _assemble_protein_graphs_np(
            self, (item_idx,), include_edges=False, include_mask=False
        )
        num_h = num_h_list[0]
        num_u = num_u_list[0]
        # Shared read-only template: collate_fn concatenates into a fresh tensor before offsetting
        e = _complete_graph_edges(num_h + num_u)
        return GraphDatasetItem(
            hu=torch.from_numpy(hu_np),
            xw=torch.from_numpy(xw_np),
            e=e,
            num_h=num_h,
            num_u=num_u,
        )


def _assemble_protein_graphs_np(
    dataset: ProteinDataset,
    item_indices: Sequence[int],
    *,
    include_edges: bool = True,
    include_mask: bool = True,
) -> tuple[
    NDArray[np.float32],
    NDArray[np.float32],
    NDArray[np.int64] | None,
    list[int],
    list[int],
    NDArray[np.int64] | None,
]:
    """Assemble concatenated NumPy graph arrays for selected ``ProteinDataset`` items."""
    indexes = dataset.indexes
    res_types = dataset.residue_types
    chain_ids = dataset.chain_ids
    loc_types = dataset.loc_types
    ca_coords = dataset.ca_coords
    neighbor_lists = dataset.neighbor_lists
    init_coords = dataset.init_coords
    use_noise = dataset.noise
    gen = dataset.generator
    heavy_coords = dataset.system.heavy_coordinates

    res_idx_list: list[int] = []
    r_type_list: list[int] = []
    num_h_list: list[int] = []
    num_u_list: list[int] = []
    ctx_nbrs_flat: list[int] = []
    ctx_owners_flat: list[int] = []

    total_nodes = 0
    total_h = 0
    total_edges = 0

    for item_idx in item_indices:
        idx = int(indexes[item_idx])
        r_type = int(res_types[idx])
        n_h = _RESIDUE_NUM_TARGET_ATOMS[r_type]
        nbrs = neighbor_lists[item_idx]
        other = [jdx for jdx in nbrs if jdx != idx]
        n_u = 1 + len(other)
        n_nodes = n_h + n_u

        res_idx_list.append(idx)
        r_type_list.append(r_type)
        num_h_list.append(n_h)
        num_u_list.append(n_u)

        ctx_nbrs_flat.append(idx)
        ctx_nbrs_flat.extend(other)
        ctx_owners_flat.extend([idx] * n_u)

        total_nodes += n_nodes
        total_h += n_h
        if include_edges:
            total_edges += n_nodes * (n_nodes - 1)

    hu_np = np.zeros((total_nodes, _NUM_NODE_FEATURES), dtype=np.float32)
    xw_np = np.empty((total_nodes, 3), dtype=np.float32)
    e_np = np.empty((2, total_edges), dtype=np.int64) if include_edges else None
    mask_np = np.zeros((total_nodes, 1), dtype=np.int64) if include_mask else None

    total_u = total_nodes - total_h
    ctx_rows = np.empty(total_u, dtype=np.intp)

    # Pre-draw bulk random noise when no CPU generator is provided (single os.urandom seed)
    use_cpu_gen = gen is not None and gen.device.type == "cpu"
    bulk_noise_np = None
    if init_coords is None and use_noise and not use_cpu_gen and total_h > 0:
        local_gen = torch.Generator(device="cpu")
        local_gen.manual_seed(int.from_bytes(os.urandom(8), "little"))
        bulk_noise_np = torch.randn((total_h, 3), dtype=torch.float32, generator=local_gen).numpy()

    node_off = 0
    edge_off = 0
    ctx_off = 0
    h_off = 0

    for item_idx, idx, r_type, n_h, n_u in zip(
        item_indices, res_idx_list, r_type_list, num_h_list, num_u_list, strict=True
    ):
        n_nodes = n_h + n_u

        if n_h > 0:
            hu_np[node_off : node_off + n_h] = _RESIDUE_H_TEMPLATE_NP[r_type]
            if mask_np is not None:
                mask_np[node_off : node_off + n_h, 0] = 1
            if init_coords is not None:
                slots = _RESIDUE_TARGET_SLOT_INDICES[r_type]
                xw_np[node_off : node_off + n_h] = init_coords[item_idx, slots, :]
            elif use_noise:
                if use_cpu_gen:
                    assert gen is not None
                    xw_np[node_off : node_off + n_h] = torch.randn(
                        (n_h, 3), dtype=torch.float32, generator=gen
                    ).numpy()
                else:
                    assert bulk_noise_np is not None
                    xw_np[node_off : node_off + n_h] = bulk_noise_np[h_off : h_off + n_h]
            else:
                slots = _RESIDUE_TARGET_SLOT_INDICES[r_type]
                xw_np[node_off : node_off + n_h] = heavy_coords[idx, slots, :] - ca_coords[idx]
            h_off += n_h

        ctx_rows[ctx_off : ctx_off + n_u] = np.arange(node_off + n_h, node_off + n_nodes, dtype=np.intp)
        ctx_off += n_u

        if e_np is not None:
            n_edges = n_nodes * (n_nodes - 1)
            if n_edges > 0:
                tpl = _complete_graph_edges_np(n_nodes)
                np.add(tpl, node_off, out=e_np[:, edge_off : edge_off + n_edges])
                edge_off += n_edges

        node_off += n_nodes

    if total_u > 0:
        ctx_nbrs = np.asarray(ctx_nbrs_flat, dtype=np.intp)
        ctx_owners = np.asarray(ctx_owners_flat, dtype=np.intp)

        hu_np[ctx_rows, _CA_ATOM_IDX] = 1.0
        hu_np[ctx_rows, _RESIDUE_OFFSET + _RESIDUE_TYPE_TO_DATASET_IDX_ARR[res_types[ctx_nbrs]]] = 1.0

        is_central = ctx_nbrs == ctx_owners
        same_chain = chain_ids[ctx_nbrs] == chain_ids[ctx_owners]
        loc_o = loc_types[ctx_owners]
        loc_n = loc_types[ctx_nbrs]
        is_n_term = (
            (ctx_owners == ctx_nbrs + 1)
            & same_chain
            & ((loc_n & _CTER_FLAG) == 0)
            & ((loc_o & _NTER_FLAG) == 0)
        )
        is_c_term = (
            (ctx_owners == ctx_nbrs - 1)
            & same_chain
            & ((loc_o & _CTER_FLAG) == 0)
            & ((loc_n & _NTER_FLAG) == 0)
        )
        conn = np.where(
            is_central,
            Connectivity.CENTRAL.value,
            np.where(
                is_n_term,
                Connectivity.N_TERMINAL.value,
                np.where(
                    is_c_term,
                    Connectivity.C_TERMINAL.value,
                    Connectivity.DISCONNECTED.value,
                ),
            ),
        )
        hu_np[ctx_rows, _CONNECTIVITY_OFFSET + conn] = 1.0
        xw_np[ctx_rows] = ca_coords[ctx_nbrs] - ca_coords[ctx_owners]

    return hu_np, xw_np, e_np, num_h_list, num_u_list, mask_np


class EdgeBudgetBatchSampler(torch.utils.data.Sampler[list[int]]):
    """Order-preserving dynamic batch sampler capped by both max_graphs and max_edges."""

    def __init__(
        self,
        edge_counts: Sequence[int],
        max_graphs: int,
        max_edges: int,
    ) -> None:
        self._batches: list[list[int]] = []
        current: list[int] = []
        current_edges = 0
        for idx, edges in enumerate(edge_counts):
            if current and (len(current) >= max_graphs or current_edges + edges > max_edges):
                self._batches.append(current)
                current = []
                current_edges = 0
            current.append(idx)
            current_edges += edges
        if current:
            self._batches.append(current)

    def __iter__(self) -> Iterator[list[int]]:
        return iter(self._batches)

    def __len__(self) -> int:
        return len(self._batches)
