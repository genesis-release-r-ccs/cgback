"""Equivariant Graph Neural Network layers (EGNN and CompleteLocalFrameEGNN)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.nn import LayerNorm, Linear, Module, ModuleList, Sequential, SiLU

_SQRT_EPS = 1e-12
_GEOM_BLOCK_EDGES = 65536
_MLP_TILE_FP32 = 4096
_MLP_TILE_LOWP = 8192


def _is_compiling() -> bool:
    compiler = getattr(torch, "compiler", None)
    if compiler is not None and hasattr(compiler, "is_compiling"):
        return bool(compiler.is_compiling())
    return False


def _cast_opt(t: Tensor | None, device: torch.device, dtype: torch.dtype) -> Tensor | None:
    if t is None:
        return None
    if t.device == device and t.dtype == dtype and t.is_contiguous():
        return t
    return t.to(device=device, dtype=dtype).contiguous()


def _tiled_edge_chunk_fn(
    ei: Tensor,
    ej: Tensor,
    hi_eq: Tensor,
    hj_eq: Tensor,
    eq_wd2: Tensor,
    eq_ln_w: Tensor | None,
    eq_ln_b: Tensor | None,
    eq_ln_eps: float,
    eq_w1: Tensor,
    eq_b1: Tensor | None,
    eq_wu0: Tensor,
    eq_bu0: Tensor | None,
    eq_wu2: Tensor,
    eq_bu2: Tensor | None,
    d2_c: Tensor,
    u1: Tensor,
    u2: Tensor,
    u3: Tensor,
    agg_x: Tensor,
    hi_inv: Tensor | None,
    hj_inv: Tensor | None,
    inv_wd2: Tensor | None,
    inv_ln_w: Tensor | None,
    inv_ln_b: Tensor | None,
    inv_ln_eps: float,
    inv_w1: Tensor | None,
    inv_b1: Tensor | None,
    agg_h: Tensor | None,
) -> None:
    dim_h = hi_eq.shape[1]
    m = hi_eq[ei]
    m.add_(hj_eq[ej])
    m.addcmul_(d2_c, eq_wd2)
    F.silu(m, inplace=True)
    m = F.layer_norm(m, (dim_h,), eq_ln_w, eq_ln_b, eq_ln_eps)
    m = F.linear(m, eq_w1, eq_b1)
    F.silu(m, inplace=True)

    hid = F.linear(m, eq_wu0, eq_bu0)
    F.silu(hid, inplace=True)
    hid3 = hid.view(-1, 3, dim_h)
    hid3.mul_(eq_wu2)
    coeffs = hid3.sum(dim=-1)
    if eq_bu2 is not None:
        coeffs.add_(eq_bu2)

    coeffs_x = coeffs if coeffs.dtype == u1.dtype else coeffs.to(u1.dtype)
    edge_vec = u1 * coeffs_x[:, 0:1] + u2 * coeffs_x[:, 1:2] + u3 * coeffs_x[:, 2:3]
    agg_x.index_add_(
        0,
        ei,
        edge_vec if edge_vec.dtype == agg_x.dtype else edge_vec.to(agg_x.dtype),
    )

    if (
        hi_inv is not None
        and hj_inv is not None
        and inv_wd2 is not None
        and inv_w1 is not None
        and agg_h is not None
    ):
        mi = hi_inv[ei]
        mi.add_(hj_inv[ej])
        mi.addcmul_(d2_c, inv_wd2)
        F.silu(mi, inplace=True)
        mi = F.layer_norm(mi, (dim_h,), inv_ln_w, inv_ln_b, inv_ln_eps)
        mi = F.linear(mi, inv_w1, inv_b1)
        F.silu(mi, inplace=True)
        agg_h.index_add_(
            0,
            ei,
            mi if mi.dtype == agg_h.dtype else mi.to(agg_h.dtype),
        )


@dataclass(frozen=True)
class _TiledEquWeights:
    w_all: Tensor
    w_d2: Tensor
    b0: Tensor | None
    ln_weight: Tensor | None
    ln_bias: Tensor | None
    ln_eps: float
    w1: Tensor
    b1: Tensor | None
    wu0: Tensor
    bu0: Tensor | None
    wu2: Tensor
    bu2: Tensor | None


@dataclass(frozen=True)
class _TiledInvWeights:
    w_d2: Tensor
    b0: Tensor | None
    ln_weight: Tensor | None
    ln_bias: Tensor | None
    ln_eps: float
    w1: Tensor
    b1: Tensor | None
    ip0_h: Tensor
    ip0_a: Tensor
    ip0_b: Tensor | None
    ip2_w: Tensor
    ip2_b: Tensor | None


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
        self._tiled_weights_cache: (
            tuple[Any, list[tuple[_TiledEquWeights, _TiledInvWeights | None]]] | None
        ) = None
        self._compiled_chunk_fn: Callable[..., None] | None = None

    def _set_compiled_chunk(self, fn: Callable[..., None] | None) -> None:
        self._compiled_chunk_fn = fn

    def _can_use_tiled_inference(self) -> bool:
        if self.training or self.center_batch or torch.is_grad_enabled() or _is_compiling():
            return False
        for layer in self.layers:
            if not isinstance(layer, CompleteLocalFrameEGCL) or layer.equ_layer is None:
                return False
            eq = layer.equ_layer
            if not (
                isinstance(eq.message_layer.phi[0], Linear)
                and isinstance(eq.message_layer.phi[2], LayerNorm)
                and isinstance(eq.message_layer.phi[3], Linear)
                and isinstance(eq.phi_u1[0], Linear)
                and isinstance(eq.phi_u2[0], Linear)
                and isinstance(eq.phi_u3[0], Linear)
                and isinstance(eq.phi_u1[2], Linear)
                and isinstance(eq.phi_u2[2], Linear)
                and isinstance(eq.phi_u3[2], Linear)
            ):
                return False
            if layer.inv_layer is not None:
                inv = layer.inv_layer
                if not (
                    isinstance(inv.message_layer.phi[0], Linear)
                    and isinstance(inv.message_layer.phi[2], LayerNorm)
                    and isinstance(inv.message_layer.phi[3], Linear)
                    and isinstance(inv.phi[0], Linear)
                    and isinstance(inv.phi[2], Linear)
                ):
                    return False
        return True

    def _get_tiled_weights(
        self, device: torch.device, compute_dtype: torch.dtype
    ) -> list[tuple[_TiledEquWeights, _TiledInvWeights | None]]:
        versions = tuple(p._version for p in self.parameters())
        sig: tuple[Any, ...] = (device, compute_dtype, versions)
        cached = getattr(self, "_tiled_weights_cache", None)
        if cached is not None and cached[0] == sig:
            return cached[1]

        packed: list[tuple[_TiledEquWeights, _TiledInvWeights | None]] = []
        for layer in self.layers:
            assert isinstance(layer, CompleteLocalFrameEGCL) and layer.equ_layer is not None
            eq = layer.equ_layer
            ml = eq.message_layer
            dim_h = ml.dim_h
            l0 = ml.phi[0]
            ln = ml.phi[2]
            l3 = ml.phi[3]
            assert isinstance(l0, Linear) and isinstance(ln, LayerNorm) and isinstance(l3, Linear)
            w = l0.weight
            eq_w_hi = w[:, :dim_h]
            eq_w_hj = w[:, dim_h : 2 * dim_h]

            l1_0, l2_0, l3_0 = eq.phi_u1[0], eq.phi_u2[0], eq.phi_u3[0]
            l1_2, l2_2, l3_2 = eq.phi_u1[2], eq.phi_u2[2], eq.phi_u3[2]
            assert isinstance(l1_0, Linear) and isinstance(l2_0, Linear) and isinstance(l3_0, Linear)
            assert isinstance(l1_2, Linear) and isinstance(l2_2, Linear) and isinstance(l3_2, Linear)

            wu0 = torch.cat((l1_0.weight, l2_0.weight, l3_0.weight), dim=0).to(
                device=device, dtype=compute_dtype
            ).contiguous()
            bu0 = (
                torch.cat((l1_0.bias, l2_0.bias, l3_0.bias), dim=0)
                .to(device=device, dtype=compute_dtype)
                .contiguous()
                if (l1_0.bias is not None and l2_0.bias is not None and l3_0.bias is not None)
                else None
            )
            wu2 = torch.cat((l1_2.weight, l2_2.weight, l3_2.weight), dim=0).to(
                device=device, dtype=compute_dtype
            ).contiguous()
            bu2 = (
                torch.cat((l1_2.bias, l2_2.bias, l3_2.bias), dim=0)
                .to(device=device, dtype=compute_dtype)
                .contiguous()
                if (l1_2.bias is not None and l2_2.bias is not None and l3_2.bias is not None)
                else None
            )

            inv_w: _TiledInvWeights | None = None
            if layer.inv_layer is not None:
                inv = layer.inv_layer
                mli = inv.message_layer
                li0 = mli.phi[0]
                lni = mli.phi[2]
                li3 = mli.phi[3]
                ip0 = inv.phi[0]
                ip2 = inv.phi[2]
                assert (
                    isinstance(li0, Linear)
                    and isinstance(lni, LayerNorm)
                    and isinstance(li3, Linear)
                    and isinstance(ip0, Linear)
                    and isinstance(ip2, Linear)
                )
                wi = li0.weight
                w_all = (
                    torch.cat((eq_w_hi, eq_w_hj, wi[:, :dim_h], wi[:, dim_h : 2 * dim_h]), dim=0)
                    .to(device=device, dtype=compute_dtype)
                    .contiguous()
                )
                inv_w = _TiledInvWeights(
                    w_d2=wi[:, -1].to(device=device, dtype=compute_dtype).contiguous(),
                    b0=_cast_opt(li0.bias, device, compute_dtype),
                    ln_weight=_cast_opt(lni.weight, device, compute_dtype),
                    ln_bias=_cast_opt(lni.bias, device, compute_dtype),
                    ln_eps=float(lni.eps),
                    w1=li3.weight.to(device=device, dtype=compute_dtype).contiguous(),
                    b1=_cast_opt(li3.bias, device, compute_dtype),
                    ip0_h=ip0.weight[:, :dim_h].to(device=device, dtype=compute_dtype).contiguous(),
                    ip0_a=ip0.weight[:, dim_h:].to(device=device, dtype=compute_dtype).contiguous(),
                    ip0_b=_cast_opt(ip0.bias, device, compute_dtype),
                    ip2_w=ip2.weight.to(device=device, dtype=compute_dtype).contiguous(),
                    ip2_b=_cast_opt(ip2.bias, device, compute_dtype),
                )
            else:
                w_all = (
                    torch.cat((eq_w_hi, eq_w_hj), dim=0)
                    .to(device=device, dtype=compute_dtype)
                    .contiguous()
                )

            eq_w = _TiledEquWeights(
                w_all=w_all,
                w_d2=w[:, -1].to(device=device, dtype=compute_dtype).contiguous(),
                b0=_cast_opt(l0.bias, device, compute_dtype),
                ln_weight=_cast_opt(ln.weight, device, compute_dtype),
                ln_bias=_cast_opt(ln.bias, device, compute_dtype),
                ln_eps=float(ln.eps),
                w1=l3.weight.to(device=device, dtype=compute_dtype).contiguous(),
                b1=_cast_opt(l3.bias, device, compute_dtype),
                wu0=wu0,
                bu0=bu0,
                wu2=wu2,
                bu2=bu2,
            )
            packed.append((eq_w, inv_w))

        self._tiled_weights_cache = (sig, packed)
        return packed

    def _forward_inference_tiled(
        self,
        h: Tensor,
        x: Tensor,
        e: Tensor,
        *,
        target_mask: Tensor | None = None,
        e_last: Tensor | None = None,
        l0_proj: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        device = x.device
        compute_dtype = (
            torch.get_autocast_dtype(device.type)
            if torch.is_autocast_enabled(device.type)
            else h.dtype
        )
        packed = self._get_tiled_weights(device, compute_dtype)
        dim_h = h.shape[1]
        last_idx = len(packed) - 1
        mlp_tile = _MLP_TILE_LOWP if compute_dtype.itemsize <= 2 else _MLP_TILE_FP32
        chunk_fn = (
            self._compiled_chunk_fn if self._compiled_chunk_fn is not None else _tiled_edge_chunk_fn
        )

        for idx, (eq_w, inv_w) in enumerate(packed):
            use_pruned = idx == last_idx and e_last is not None
            e_cur = e_last if use_pruned else e
            assert e_cur is not None
            num_edges = int(e_cur.shape[1])
            if num_edges == 0:
                continue

            ei_all = e_cur[0]
            ej_all = e_cur[1]

            h_c = h if h.dtype == compute_dtype else h.to(compute_dtype)
            if idx == 0 and l0_proj is not None:
                proj = l0_proj if l0_proj.dtype == compute_dtype else l0_proj.to(compute_dtype)
                if inv_w is not None:
                    hi_eq, hj_eq, hi_inv, hj_inv = proj.split(dim_h, dim=-1)
                else:
                    hi_eq, hj_eq = proj.split(dim_h, dim=-1)
                    hi_inv = None
                    hj_inv = None
            else:
                proj = F.linear(h_c, eq_w.w_all)
                if inv_w is not None:
                    hi_eq, hj_eq, hi_inv, hj_inv = proj.split(dim_h, dim=-1)
                else:
                    hi_eq, hj_eq = proj.split(dim_h, dim=-1)
                    hi_inv = None
                    hj_inv = None
                if eq_w.b0 is not None:
                    hi_eq = hi_eq + eq_w.b0
                if inv_w is not None and inv_w.b0 is not None:
                    hi_inv = hi_inv + inv_w.b0

            agg_x = torch.zeros_like(x)
            agg_h = (
                torch.zeros(h.shape, device=device, dtype=compute_dtype)
                if inv_w is not None
                else None
            )

            for g_start in range(0, num_edges, _GEOM_BLOCK_EDGES):
                g_end = min(g_start + _GEOM_BLOCK_EDGES, num_edges)
                ei_blk = ei_all[g_start:g_end]
                ej_blk = ej_all[g_start:g_end]

                xi = x[ei_blk]
                xj = x[ej_blk]
                dx = xi - xj
                d2 = torch.sum(dx * dx, dim=-1, keepdim=True)
                u1 = dx * torch.rsqrt(d2 + _SQRT_EPS)
                u2 = torch.cross(xi, xj, dim=-1)
                u2 = u2 * torch.rsqrt(torch.sum(u2 * u2, dim=-1, keepdim=True) + _SQRT_EPS)
                u3 = torch.cross(u1, u2, dim=-1)
                d2_c = d2 if d2.dtype == compute_dtype else d2.to(compute_dtype)

                g_len = g_end - g_start
                for m_start in range(0, g_len, mlp_tile):
                    m_end = min(m_start + mlp_tile, g_len)
                    chunk_fn(
                        ei_blk[m_start:m_end],
                        ej_blk[m_start:m_end],
                        hi_eq,
                        hj_eq,
                        eq_w.w_d2,
                        eq_w.ln_weight,
                        eq_w.ln_bias,
                        eq_w.ln_eps,
                        eq_w.w1,
                        eq_w.b1,
                        eq_w.wu0,
                        eq_w.bu0,
                        eq_w.wu2,
                        eq_w.bu2,
                        d2_c[m_start:m_end],
                        u1[m_start:m_end],
                        u2[m_start:m_end],
                        u3[m_start:m_end],
                        agg_x,
                        hi_inv,
                        hj_inv,
                        inv_w.w_d2 if inv_w is not None else None,
                        inv_w.ln_weight if inv_w is not None else None,
                        inv_w.ln_bias if inv_w is not None else None,
                        inv_w.ln_eps if inv_w is not None else 1e-5,
                        inv_w.w1 if inv_w is not None else None,
                        inv_w.b1 if inv_w is not None else None,
                        agg_h,
                    )

            if idx == last_idx and not use_pruned and target_mask is not None:
                agg_x = agg_x * (target_mask.reshape(-1, 1) != 0).to(agg_x.dtype)
            x = x + agg_x

            if inv_w is not None:
                assert agg_h is not None
                z_inv = F.linear(h_c, inv_w.ip0_h, inv_w.ip0_b)
                z_inv.add_(F.linear(agg_h, inv_w.ip0_a))
                F.silu(z_inv, inplace=True)
                dh = F.linear(z_inv, inv_w.ip2_w, inv_w.ip2_b)
                h = h + (dh if dh.dtype == h.dtype else dh.to(h.dtype))

        return h, x

    def forward(
        self,
        h: Tensor,
        x: Tensor,
        e: Tensor,
        *,
        target_mask: Tensor | None = None,
        e_last: Tensor | None = None,
        l0_proj: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        if x.shape[0] == 0:
            return h, x
        if self._can_use_tiled_inference():
            return self._forward_inference_tiled(
                h, x, e, target_mask=target_mask, e_last=e_last, l0_proj=l0_proj
            )
        last_idx = len(self.layers) - 1
        if self.center_batch:
            m = torch.mean(x, dim=0, keepdim=True)
            c = x - m
            for idx, layer in enumerate(self.layers):
                is_last = idx == last_idx
                e_cur = e_last if (is_last and e_last is not None) else e
                layer_mask = None if (is_last and e_last is not None) else (target_mask if is_last else None)
                h, c = layer(h, c, e_cur, target_mask=layer_mask)
            x = c + m
            return h, x

        for idx, layer in enumerate(self.layers):
            is_last = idx == last_idx
            e_cur = e_last if (is_last and e_last is not None) else e
            layer_mask = None if (is_last and e_last is not None) else (target_mask if is_last else None)
            h, x = layer(h, x, e_cur, target_mask=layer_mask)
        return h, x
