"""Batch collation for CGBack residue graphs."""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

from cgback.dataset import (
    _CA_ATOM_IDX,
    _CONNECTIVITY_OFFSET,
    _CTER_FLAG,
    _NTER_FLAG,
    _NUM_NODE_FEATURES,
    _RESIDUE_H_TEMPLATE_NP,
    _RESIDUE_NUM_TARGET_ATOMS,
    _RESIDUE_OFFSET,
    _RESIDUE_TARGET_SLOT_INDICES,
    _RESIDUE_TYPE_TO_DATASET_IDX_ARR,
    Connectivity,
    GraphDatasetItem,
    ProteinDataset,
    _complete_graph_edges_np,
)


@dataclass
class GraphDataloaderItem:
    hu: Tensor
    xw: Tensor
    e: Tensor
    num_h: Tensor
    num_u: Tensor
    mask: Tensor

    def pin_memory(self) -> GraphDataloaderItem:
        return GraphDataloaderItem(
            hu=self.hu.pin_memory() if self.hu.device.type == "cpu" else self.hu,
            xw=self.xw.pin_memory() if self.xw.device.type == "cpu" else self.xw,
            e=self.e.pin_memory() if self.e.device.type == "cpu" else self.e,
            num_h=self.num_h.pin_memory() if self.num_h.device.type == "cpu" else self.num_h,
            num_u=self.num_u.pin_memory() if self.num_u.device.type == "cpu" else self.num_u,
            mask=self.mask.pin_memory() if self.mask.device.type == "cpu" else self.mask,
        )


def merge_graph_batches(batches: Sequence[GraphDataloaderItem]) -> GraphDataloaderItem:
    """Merge multiple ``GraphDataloaderItem`` batches into a single batch with shifted edge offsets."""
    if not batches:
        return collate_fn([])
    if len(batches) == 1:
        return batches[0]

    hu = torch.cat([b.hu for b in batches], dim=0)
    xw = torch.cat([b.xw for b in batches], dim=0)
    num_h = torch.cat([b.num_h for b in batches], dim=0)
    num_u = torch.cat([b.num_u for b in batches], dim=0)
    mask = torch.cat([b.mask for b in batches], dim=0)

    total_edges = sum(int(b.e.shape[1]) for b in batches)
    e = torch.empty((2, total_edges), dtype=batches[0].e.dtype, device=batches[0].e.device)
    node_offset = 0
    edge_offset = 0
    for b in batches:
        n_nodes = int(b.xw.shape[0])
        n_edges = int(b.e.shape[1])
        if n_edges > 0:
            if node_offset == 0:
                e[:, edge_offset : edge_offset + n_edges].copy_(b.e)
            else:
                torch.add(b.e, node_offset, out=e[:, edge_offset : edge_offset + n_edges])
            edge_offset += n_edges
        node_offset += n_nodes

    return GraphDataloaderItem(hu=hu, xw=xw, e=e, num_h=num_h, num_u=num_u, mask=mask)


def _extract_node_count(
    value: int | np.integer | np.ndarray | Tensor | list[int] | tuple[int, ...]
) -> int:
    if isinstance(value, (np.ndarray, Tensor, list, tuple)):
        return int(value[0])
    return int(value)


def collate_fn(batch: list[GraphDatasetItem]) -> GraphDataloaderItem:
    if not batch:
        return GraphDataloaderItem(
            hu=torch.empty((0, 60), dtype=torch.float32),
            xw=torch.empty((0, 3), dtype=torch.float32),
            e=torch.empty((2, 0), dtype=torch.int64),
            num_h=torch.empty((0,), dtype=torch.int32),
            num_u=torch.empty((0,), dtype=torch.int32),
            mask=torch.empty((0, 1), dtype=torch.int64),
        )

    hu = torch.cat([data.hu for data in batch], dim=0)
    xw = torch.cat([data.xw for data in batch], dim=0)
    e = torch.cat([data.e for data in batch], dim=1)
    num_h_list = [_extract_node_count(data.num_h) for data in batch]
    num_u_list = [_extract_node_count(data.num_u) for data in batch]

    mask = torch.zeros((xw.shape[0], 1), dtype=torch.int64)

    offset_node = 0
    offset_edge = 0
    for data, n_h, n_u in zip(batch, num_h_list, num_u_list, strict=True):
        num_node = n_h + n_u
        num_edge = data.e.shape[1]
        if num_edge > 0:
            e[:, offset_edge : offset_edge + num_edge] += offset_node
        if n_h > 0:
            mask[offset_node : offset_node + n_h] = 1
        offset_node += num_node
        offset_edge += num_edge

    num_h = torch.tensor(num_h_list, dtype=torch.int32)
    num_u = torch.tensor(num_u_list, dtype=torch.int32)

    return GraphDataloaderItem(hu, xw, e, num_h, num_u, mask)


def collate_protein_batch(
    dataset: ProteinDataset, item_indices: Sequence[int]
) -> GraphDataloaderItem:
    """Vectorized batch construction directly from a ProteinDataset.

    Produces a GraphDataloaderItem bit-for-bit identical to
    ``collate_fn([dataset[i] for i in item_indices])`` while eliminating
    per-residue PyTorch tensor allocations and DataLoader Python overhead.
    """
    n_items = len(item_indices)
    if n_items == 0:
        return collate_fn([])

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
        total_edges += n_nodes * (n_nodes - 1)

    hu_np = np.zeros((total_nodes, _NUM_NODE_FEATURES), dtype=np.float32)
    xw_np = np.empty((total_nodes, 3), dtype=np.float32)
    e_np = np.empty((2, total_edges), dtype=np.int64)
    mask_np = np.zeros((total_nodes, 1), dtype=np.int64)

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

    for pos, (item_idx, idx, r_type, n_h, n_u) in enumerate(
        zip(item_indices, res_idx_list, r_type_list, num_h_list, num_u_list, strict=True)
    ):
        del pos
        n_nodes = n_h + n_u
        n_edges = n_nodes * (n_nodes - 1)

        if n_h > 0:
            hu_np[node_off : node_off + n_h] = _RESIDUE_H_TEMPLATE_NP[r_type]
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

    return GraphDataloaderItem(
        hu=torch.from_numpy(hu_np),
        xw=torch.from_numpy(xw_np),
        e=torch.from_numpy(e_np),
        num_h=torch.tensor(num_h_list, dtype=torch.int32),
        num_u=torch.tensor(num_u_list, dtype=torch.int32),
        mask=torch.from_numpy(mask_np),
    )
