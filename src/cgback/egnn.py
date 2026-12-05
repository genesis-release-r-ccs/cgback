"""Equivariant Graph Neural Network layers (EGNN and CompleteLocalFrameEGNN)."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.nn import LayerNorm, Linear, Module, ModuleList, Sequential, SiLU

_SQRT_EPS = 1e-12


class MessageLayer(Module):
    def __init__(self, dim_h: int) -> None:
        super().__init__()
        self.dim_h = dim_h
        self.phi = Sequential(
            Linear(2 * dim_h + 1, dim_h),
            SiLU(),
            LayerNorm(dim_h),
            Linear(dim_h, dim_h),
            SiLU(),
        )

    def forward(self, hi: Tensor, hj: Tensor, d2: Tensor) -> Tensor:
        msg = torch.cat((hi, hj, d2), dim=-1)
        return self.phi(msg)

    def forward_hoisted(self, h: Tensor, ei: Tensor, ej: Tensor, d2: Tensor) -> Tensor:
        """Mathematically identical to forward(h[ei], h[ej], d2) with node-hoisted first linear."""
        lin0 = self.phi[0]
        assert isinstance(lin0, Linear)
        dim_h = self.dim_h
        w = lin0.weight
        hi_proj = F.linear(h, w[:, :dim_h])
        hj_proj = F.linear(h, w[:, dim_h : 2 * dim_h])
        w_d2 = w[:, -1]
        msg = hi_proj[ei] + hj_proj[ej] + d2 * w_d2
        if lin0.bias is not None:
            msg = msg + lin0.bias
        for layer in self.phi[1:]:
            msg = layer(msg)
        return msg


class InvariantUpdateLayer(Module):
    def __init__(self, dim_h: int) -> None:
        super().__init__()
        self.message_layer = MessageLayer(dim_h)
        self.phi = Sequential(
            Linear(2 * dim_h, dim_h),
            SiLU(),
            Linear(dim_h, dim_h),
        )

    def forward(self, h: Tensor, e: Tensor, d2: Tensor) -> Tensor:
        ei = e[0]
        ej = e[1]
        msg: Tensor = self.message_layer.forward_hoisted(h, ei, ej, d2)
        agg = torch.zeros_like(h).index_add_(0, ei, msg.to(h.dtype))
        new_h = torch.cat((h, agg), dim=-1)
        return h + self.phi(new_h)


class EquivariantUpdateLayer(Module):
    def __init__(self, dim_h: int) -> None:
        super().__init__()
        self.message_layer = MessageLayer(dim_h)
        self.phi = Sequential(
            Linear(dim_h, dim_h),
            SiLU(),
            Linear(dim_h, 1),
        )

    def forward(self, h: Tensor, x: Tensor, e: Tensor, dx: Tensor, d2: Tensor) -> Tensor:
        ei = e[0]
        ej = e[1]
        msg = self.message_layer.forward_hoisted(h, ei, ej, d2)
        msg = dx * self.phi(msg)
        agg = torch.zeros_like(x).index_add_(0, ei, msg.to(x.dtype))
        return x + agg


class EGCL(Module):
    def __init__(
        self, dim_h: int, equivariant_update: bool = True, invariant_update: bool = True
    ) -> None:
        super().__init__()
        self.equ_layer = EquivariantUpdateLayer(dim_h) if equivariant_update else None
        self.inv_layer = InvariantUpdateLayer(dim_h) if invariant_update else None

    def forward(self, h: Tensor, x: Tensor, e: Tensor) -> tuple[Tensor, Tensor]:
        if e.shape[1] == 0:
            return h, x
        ei = e[0]
        ej = e[1]
        dx = x[ei] - x[ej]
        d2 = torch.sum(dx * dx, dim=-1, keepdim=True)
        dx = dx / torch.sqrt(d2 + _SQRT_EPS)

        new_x = self.equ_layer(h, x, e, dx, d2) if self.equ_layer is not None else x
        new_h = self.inv_layer(h, e, d2) if self.inv_layer is not None else h
        return new_h, new_x


class EGNN(Module):
    def __init__(self, dim_features: int, num_layers: int) -> None:
        super().__init__()
        if num_layers < 1:
            raise ValueError("num_layers must be greater than 0")
        layers = [EGCL(dim_features) for _ in range(num_layers - 1)]
        layers.append(EGCL(dim_features, invariant_update=False))
        self.layers = ModuleList(layers)

    def forward(self, h: Tensor, x: Tensor, e: Tensor) -> tuple[Tensor, Tensor]:
        if x.shape[0] == 0:
            return h, x
        for layer in self.layers:
            h, x = layer(h, x, e)
        return h, x


class CompleteLocalFrameEquivariantUpdateLayer(Module):
    def __init__(self, dim_h: int) -> None:
        super().__init__()
        self.dim_h = dim_h
        self.message_layer = MessageLayer(dim_h)
        self.phi_u1 = Sequential(
            Linear(dim_h, dim_h),
            SiLU(),
            Linear(dim_h, 1),
        )
        self.phi_u2 = Sequential(
            Linear(dim_h, dim_h),
            SiLU(),
            Linear(dim_h, 1),
        )
        self.phi_u3 = Sequential(
            Linear(dim_h, dim_h),
            SiLU(),
            Linear(dim_h, 1),
        )

    def forward(
        self,
        h: Tensor,
        x: Tensor,
        e: Tensor,
        u1: Tensor,
        u2: Tensor,
        u3: Tensor,
        d2: Tensor,
        *,
        target_mask: Tensor | None = None,
    ) -> Tensor:
        ei = e[0]
        ej = e[1]
        msg = self.message_layer.forward_hoisted(h, ei, ej, d2)

        # Fused evaluation of phi_u1, phi_u2, phi_u3 (preserves exact state_dict keys)
        l1_0 = self.phi_u1[0]
        l2_0 = self.phi_u2[0]
        l3_0 = self.phi_u3[0]
        l1_2 = self.phi_u1[2]
        l2_2 = self.phi_u2[2]
        l3_2 = self.phi_u3[2]
        assert isinstance(l1_0, Linear) and isinstance(l2_0, Linear) and isinstance(l3_0, Linear)
        assert isinstance(l1_2, Linear) and isinstance(l2_2, Linear) and isinstance(l3_2, Linear)

        w0 = torch.cat((l1_0.weight, l2_0.weight, l3_0.weight), dim=0)
        b0 = torch.cat((l1_0.bias, l2_0.bias, l3_0.bias), dim=0)
        hid = F.silu(F.linear(msg, w0, b0)).view(-1, 3, self.dim_h)

        w2 = torch.cat((l1_2.weight, l2_2.weight, l3_2.weight), dim=0)  # (3, dim_h)
        b2 = torch.cat((l1_2.bias, l2_2.bias, l3_2.bias), dim=0)  # (3,)
        coeffs = torch.einsum("ekd,kd->ek", hid, w2) + b2

        edge_vec = (
            u1 * coeffs[:, 0:1] + u2 * coeffs[:, 1:2] + u3 * coeffs[:, 2:3]
        )
        agg = torch.zeros_like(x).index_add_(0, ei, edge_vec.to(x.dtype))
        if target_mask is not None:
            agg = agg * (target_mask.reshape(-1, 1) != 0).to(agg.dtype)
        return x + agg


class CompleteLocalFrameEGCL(Module):
    def __init__(
        self, dim_h: int, equivariant_update: bool = True, invariant_update: bool = True
    ) -> None:
        super().__init__()
        self.equ_layer = (
            CompleteLocalFrameEquivariantUpdateLayer(dim_h) if equivariant_update else None
        )
        self.inv_layer = InvariantUpdateLayer(dim_h) if invariant_update else None

    def forward(
        self,
        h: Tensor,
        x: Tensor,
        e: Tensor,
        *,
        target_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        if e.shape[1] == 0:
            return h, x

        ei = e[0]
        ej = e[1]
        xi = x[ei]
        xj = x[ej]

        dx = xi - xj
        d2 = torch.sum(dx * dx, dim=-1, keepdim=True)
        u1 = dx / torch.sqrt(d2 + _SQRT_EPS)
        u2 = torch.cross(xi, xj, dim=-1)
        u2_norm = torch.sqrt(torch.sum(u2 * u2, dim=-1, keepdim=True) + _SQRT_EPS)
        u2 = u2 / u2_norm
        # u1 is orthogonal to u2 identically: (xi - xj) . (xi x xj) == 0
        u3 = torch.cross(u1, u2, dim=-1)

        eff_target_mask = target_mask if (self.inv_layer is None and target_mask is not None) else None
        new_x = (
            self.equ_layer(h, x, e, u1, u2, u3, d2, target_mask=eff_target_mask)
            if self.equ_layer is not None
            else x
        )
        new_h = self.inv_layer(h, e, d2) if self.inv_layer is not None else h
        return new_h, new_x


class CompleteLocalFrameEGNN(Module):
    """SE(3)-equivariant (chirality-aware) GNN using per-edge complete local frames.

    Because each residue graph in CGBack is already centered on its central CA at
    ``[0, 0, 0]``, ``center_batch=False`` (default in v1.3.0+) avoids batch-level
    mean shifts that previously caused small-batch (``batch=1`` / ``fix_structure``)
    drift and chirality errors while remaining fully compatible with trained
    ``S``/``M``/``L`` weights.
    """

    def __init__(
        self, dim_features: int, num_layers: int, *, center_batch: bool = False
    ) -> None:
        super().__init__()
        if num_layers < 1:
            raise ValueError("num_layers must be greater than 0")
        self.center_batch = center_batch
        layers = [CompleteLocalFrameEGCL(dim_features) for _ in range(num_layers - 1)]
        layers.append(CompleteLocalFrameEGCL(dim_features, invariant_update=False))
        self.layers = ModuleList(layers)

    def forward(
        self,
        h: Tensor,
        x: Tensor,
        e: Tensor,
        *,
        target_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        if x.shape[0] == 0:
            return h, x
        last_idx = len(self.layers) - 1
        if self.center_batch:
            m = torch.mean(x, dim=0, keepdim=True)
            c = x - m
            for idx, layer in enumerate(self.layers):
                h, c = layer(h, c, e, target_mask=target_mask if idx == last_idx else None)
            x = c + m
            return h, x

        for idx, layer in enumerate(self.layers):
            h, x = layer(h, x, e, target_mask=target_mask if idx == last_idx else None)
        return h, x
