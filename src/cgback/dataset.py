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


def _build_residue_h_template(r_type: int) -> Tensor:
    atom_idxs = _RESIDUE_TARGET_ATOM_INDICES[r_type]
    template = torch.zeros((len(atom_idxs), _NUM_NODE_FEATURES), dtype=torch.float32)
    if atom_idxs:
        rows = torch.arange(len(atom_idxs), dtype=torch.int64)
        template[rows, torch.tensor(atom_idxs, dtype=torch.int64)] = 1.0
        template[:, _RESIDUE_OFFSET + _RESIDUE_TYPE_TO_DATASET_IDX[r_type]] = 1.0
        template[:, _CONNECTIVITY_OFFSET + Connectivity.CENTRAL.value] = 1.0
    return template


_RESIDUE_H_TEMPLATE: tuple[Tensor, ...] = tuple(
    _build_residue_h_template(r_type) for r_type in range(len(RESIDUE_TYPE_DECODER))
)
_RESIDUE_H_TEMPLATE_NP: tuple[NDArray[np.float32], ...] = tuple(
    t.numpy() for t in _RESIDUE_H_TEMPLATE
)


@lru_cache(maxsize=256)
def _complete_graph_edges(num_nodes: int) -> Tensor:
    if num_nodes < 2:
        return torch.empty((2, 0), dtype=torch.int64)
    nodes = torch.arange(num_nodes, dtype=torch.int64)
    gi, gj = torch.meshgrid(nodes, nodes, indexing="ij")
    mask = gi != gj
    return torch.stack((gi[mask], gj[mask]), dim=0).contiguous()


@lru_cache(maxsize=256)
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
        idx = int(self.indexes[item_idx])
        r_type = int(self.residue_types[idx])
        neighbors = self.neighbor_lists[item_idx]
        other_neighbors = [jdx for jdx in neighbors if jdx != idx]

        num_h = _RESIDUE_NUM_TARGET_ATOMS[r_type]
        num_u = 1 + len(other_neighbors)
        num_nodes = num_h + num_u

        hu = torch.zeros((num_nodes, _NUM_NODE_FEATURES), dtype=torch.float32)
        hu[:num_h].copy_(_RESIDUE_H_TEMPLATE[r_type])
        hu[num_h:, _CA_ATOM_IDX] = 1.0
        hu[num_h, _RESIDUE_OFFSET + _RESIDUE_TYPE_TO_DATASET_IDX[r_type]] = 1.0
        hu[num_h, _CONNECTIVITY_OFFSET + Connectivity.CENTRAL.value] = 1.0

        if other_neighbors:
            chn_idx = self.chain_ids[idx]
            loc_idx = int(self.loc_types[idx])
            for row, jdx in enumerate(other_neighbors, start=num_h + 1):
                j_res_idx = _RESIDUE_TYPE_TO_DATASET_IDX[int(self.residue_types[jdx])]
                loc_jdx = int(self.loc_types[jdx])
                if (
                    idx == jdx + 1
                    and chn_idx == self.chain_ids[jdx]
                    and (loc_jdx & _CTER_FLAG) == 0
                    and (loc_idx & _NTER_FLAG) == 0
                ):
                    c_val = Connectivity.N_TERMINAL.value
                elif (
                    idx == jdx - 1
                    and chn_idx == self.chain_ids[jdx]
                    and (loc_idx & _CTER_FLAG) == 0
                    and (loc_jdx & _NTER_FLAG) == 0
                ):
                    c_val = Connectivity.C_TERMINAL.value
                else:
                    c_val = Connectivity.DISCONNECTED.value
                hu[row, _RESIDUE_OFFSET + j_res_idx] = 1.0
                hu[row, _CONNECTIVITY_OFFSET + c_val] = 1.0

        ctx_indices = [idx, *other_neighbors]
        center_ca = self.ca_coords[idx]
        w = torch.from_numpy(self.ca_coords[ctx_indices] - center_ca)

        if self.init_coords is not None:
            slots = _RESIDUE_TARGET_SLOT_INDICES[r_type]
            x = torch.from_numpy(
                np.ascontiguousarray(self.init_coords[item_idx, slots, :], dtype=np.float32)
            )
        elif self.noise:
            if self.generator is not None and self.generator.device.type == "cpu":
                x = torch.randn((num_h, 3), dtype=torch.float32, generator=self.generator)
            else:
                local_gen = torch.Generator(device="cpu")
                local_gen.manual_seed(int.from_bytes(os.urandom(8), "little"))
                x = torch.randn((num_h, 3), dtype=torch.float32, generator=local_gen)
        else:
            slots = _RESIDUE_TARGET_SLOT_INDICES[r_type]
            x = torch.from_numpy(
                self.system.heavy_coordinates[idx, slots, :].astype(np.float32) - center_ca
            )
        xw = torch.cat((x, w), dim=0)

        # Shared read-only template: collate_fn concatenates into a fresh tensor before offsetting
        e = _complete_graph_edges(num_nodes)
        return GraphDatasetItem(hu, xw, e, num_h, num_u)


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
