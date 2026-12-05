"""Batch collation for CGBack residue graphs."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

from cgback.dataset import GraphDatasetItem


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
            hu=self.hu.pin_memory(),
            xw=self.xw.pin_memory(),
            e=self.e.pin_memory(),
            num_h=self.num_h.pin_memory(),
            num_u=self.num_u.pin_memory(),
            mask=self.mask.pin_memory(),
        )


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
