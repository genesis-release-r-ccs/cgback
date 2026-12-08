"""Batch collation for CGBack residue graphs."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

from cgback.dataset import (
    GraphDatasetItem,
    ProteinDataset,
    _assemble_protein_graphs_np,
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
    if not item_indices:
        return collate_fn([])

    hu_np, xw_np, e_np, num_h_list, num_u_list, mask_np = _assemble_protein_graphs_np(
        dataset, item_indices, include_edges=True, include_mask=True
    )
    assert e_np is not None and mask_np is not None
    return GraphDataloaderItem(
        hu=torch.from_numpy(hu_np),
        xw=torch.from_numpy(xw_np),
        e=torch.from_numpy(e_np),
        num_h=torch.tensor(num_h_list, dtype=torch.int32),
        num_u=torch.tensor(num_u_list, dtype=torch.int32),
        mask=torch.from_numpy(mask_np),
    )
