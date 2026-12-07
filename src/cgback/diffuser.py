"""Denoising diffusion model wrapper for CGBack (zero UI dependencies)."""

from __future__ import annotations

import contextlib
import enum
import os
from collections.abc import Callable

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.nn import Linear

from cgback.dataloader import GraphDataloaderItem
from cgback.egnn import CompleteLocalFrameEGNN
from cgback.schedulers import BaseScheduler, CosineScheduler, LinearScheduler

GuidanceFn = Callable[[Tensor, Tensor, int, Tensor], Tensor]
ProgressCallback = Callable[[int, int], None]


class Scheduler(enum.Enum):
    LINEAR = "linear"
    COSINE = "cosine"


def _same_device(a: torch.device, b: torch.device) -> bool:
    if a.type != b.type:
        return False
    if a.type == "cpu":
        return True
    if a.type == "cuda":
        a_idx = a.index if a.index is not None else torch.cuda.current_device()
        b_idx = b.index if b.index is not None else torch.cuda.current_device()
        return a_idx == b_idx
    return (a.index or 0) == (b.index or 0)


def resolve_effective_precision(device: str | torch.device, precision: str) -> str:
    """Return the effective precision used on ``device`` (falling back to 'fp32' when unsupported)."""
    dev = device if isinstance(device, torch.device) else torch.device(device)
    prec = precision.lower()
    if prec == "fp32":
        return "fp32"
    if dev.type == "cuda":
        if prec == "bf16":
            return "bf16" if torch.cuda.is_bf16_supported() else "fp32"
        if prec == "fp16":
            return "fp16"
    if dev.type == "cpu" and prec == "bf16":
        return "bf16"
    return "fp32"


def _autocast_context(device: torch.device, precision: str):
    prec = resolve_effective_precision(device, precision)
    if prec == "fp32":
        return contextlib.nullcontext()
    dtype = torch.bfloat16 if prec == "bf16" else torch.float16
    if device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=dtype)
    if device.type == "cpu" and prec == "bf16":
        return torch.autocast(device_type="cpu", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def _randn_like_with_generator(
    tensor: Tensor, generator: torch.Generator | None
) -> Tensor:
    if generator is None:
        if tensor.device.type in ("cuda", "mps"):
            gen_dev = (
                torch.device(
                    "cuda",
                    tensor.device.index
                    if tensor.device.index is not None
                    else torch.cuda.current_device(),
                )
                if tensor.device.type == "cuda"
                else torch.device("mps")
            )
            local_gen = torch.Generator(device=gen_dev)
            local_gen.manual_seed(int.from_bytes(os.urandom(8), "little"))
            return torch.randn(
                tensor.shape, dtype=tensor.dtype, device=tensor.device, generator=local_gen
            )
        local_gen = torch.Generator(device="cpu")
        local_gen.manual_seed(int.from_bytes(os.urandom(8), "little"))
        return torch.randn(
            tensor.shape, dtype=tensor.dtype, device=tensor.device, generator=local_gen
        )
    if _same_device(generator.device, tensor.device):
        return torch.randn(
            tensor.shape, dtype=tensor.dtype, device=tensor.device, generator=generator
        )
    return torch.randn(
        tensor.shape, dtype=tensor.dtype, device=generator.device, generator=generator
    ).to(tensor.device, non_blocking=tensor.device.type == "cuda")


class Diffuser(nn.Module):
    def __init__(
        self,
        num_timesteps: int,
        dim_features: int,
        dim_embedding: int,
        num_layers: int,
        scheduler_type: str,
        *,
        center_batch: bool = False,
    ) -> None:
        super().__init__()
        self._num_timesteps = num_timesteps
        self.dim_features = dim_features
        self.dim_embedding = dim_embedding
        self.num_layers = num_layers
        self.scheduler_type = scheduler_type

        self.scheduler: BaseScheduler
        match Scheduler(scheduler_type):
            case Scheduler.LINEAR:
                self.scheduler = LinearScheduler(num_timesteps=num_timesteps)
            case Scheduler.COSINE:
                self.scheduler = CosineScheduler(num_timesteps=num_timesteps)

        self.features_embedding = Linear(dim_features + 1, dim_embedding)
        self.egnn = CompleteLocalFrameEGNN(
            dim_features=dim_embedding, num_layers=num_layers, center_batch=center_batch
        )

    @property
    def num_timesteps(self) -> int:
        return self._num_timesteps

    @num_timesteps.setter
    def num_timesteps(self, num_timesteps: int) -> None:
        self._num_timesteps = int(num_timesteps)
        match Scheduler(self.scheduler_type):
            case Scheduler.LINEAR:
                self.scheduler = LinearScheduler(num_timesteps=self._num_timesteps)
            case Scheduler.COSINE:
                self.scheduler = CosineScheduler(num_timesteps=self._num_timesteps)
        self.scheduler = self.scheduler.to(self.features_embedding.weight.device)

    def forward(
        self, data: GraphDataloaderItem, device: str | torch.device = "cpu"
    ) -> tuple[Tensor, int]:
        dev = torch.device(device)
        hu = data.hu.to(device=dev, dtype=self.features_embedding.weight.dtype)
        xw = data.xw.to(dev)
        e = data.e.to(dev)
        num_h = data.num_h
        num_u = data.num_u
        mask = data.mask.to(dev)

        noise = torch.randn_like(xw)

        # Sample one timestep per graph in the batch (lower training variance than 1 scalar/batch)
        counts = (num_h + num_u).to(device=dev, dtype=torch.int64)
        num_graphs = int(counts.shape[0])
        if num_graphs > 0:
            t_graphs = torch.randint(1, self.num_timesteps + 1, (num_graphs,), device=dev)
            t_nodes = torch.repeat_interleave(t_graphs, counts)
        else:
            t_nodes = torch.empty((0,), dtype=torch.int64, device=dev)

        xw_noisy = self.scheduler.add_noise(xw, t_nodes, noise, mask)

        hu_proj = F.linear(hu, self.features_embedding.weight[:, :-1], self.features_embedding.bias)
        w_t = self.features_embedding.weight[:, -1]
        t_frac = (t_nodes.to(w_t.dtype) / self.num_timesteps).unsqueeze(-1)
        hut_embedding = hu_proj + t_frac * w_t

        _, noise_predicted = self.egnn(hut_embedding, xw_noisy, e, target_mask=mask)

        noise = noise * mask
        noise_predicted = noise_predicted * mask

        loss_sum = F.mse_loss(noise, noise_predicted, reduction="sum")
        loss_cnt = int(torch.sum(num_h).item()) * 3

        return loss_sum, loss_cnt

    @torch.inference_mode()
    def sample(
        self,
        data: GraphDataloaderItem,
        device: str | torch.device = "cpu",
        *,
        num_timesteps: int | None = None,
        scheduler: BaseScheduler | None = None,
        start_timestep: int | None = None,
        generator: torch.Generator | None = None,
        step_noise: Tensor | None = None,
        precision: str = "fp32",
        guidance_fn: GuidanceFn | None = None,
        progress_callback: ProgressCallback | None = None,
        verbose: bool = False,
        bar_description: str | None = None,
    ) -> GraphDataloaderItem:
        del verbose, bar_description  # UI progress is driven via progress_callback
        dev = torch.device(device)
        non_blocking = dev.type == "cuda"
        eff_prec = resolve_effective_precision(dev, precision)

        n_steps = self.num_timesteps if num_timesteps is None else int(num_timesteps)
        if n_steps < 1:
            raise ValueError(f"num_timesteps must be >= 1, got {n_steps}.")
        sched = self.scheduler if scheduler is None else scheduler
        t_start = n_steps if start_timestep is None else int(start_timestep)
        if not (1 <= t_start <= n_steps):
            raise ValueError(f"start_timestep must be in [1, {n_steps}], got {t_start}.")

        # Prune final-layer edges on CPU (zero GPU syncs)
        e_last_cpu: Tensor | None = None
        if data.e.device.type == "cpu" and data.mask.device.type == "cpu" and data.e.shape[1] > 0:
            e_last_cpu = data.e[:, data.mask[data.e[0], 0] != 0]

        hu = data.hu.to(device=dev, dtype=self.features_embedding.weight.dtype, non_blocking=non_blocking)
        xw = data.xw.to(device=dev, non_blocking=non_blocking)
        e = data.e.to(device=dev, non_blocking=non_blocking)
        mask = data.mask.to(device=dev, non_blocking=non_blocking)
        if e_last_cpu is not None:
            e_last = e_last_cpu.to(device=dev, non_blocking=non_blocking)
        elif e.shape[1] > 0:
            e_last = e[:, mask[e[0], 0] != 0]
        else:
            e_last = e

        # Hoist static node feature projection outside the denoising loop
        hu_proj = F.linear(hu, self.features_embedding.weight[:, :-1], self.features_embedding.bias)
        w_t = self.features_embedding.weight[:, -1]

        # Hoist Layer-0 static projection when CompleteLocalFrameEGNN tiled inference is active
        l0_proj_static: Tensor | None = None
        l0_proj_t: Tensor | None = None
        if (
            isinstance(self.egnn, CompleteLocalFrameEGNN)
            and self.egnn._can_use_tiled_inference()
            and hu.shape[0] > 0
        ):
            with _autocast_context(dev, eff_prec):
                compute_dtype = (
                    torch.get_autocast_dtype(hu.device.type)
                    if torch.is_autocast_enabled(hu.device.type)
                    else hu_proj.dtype
                )
                packed = self.egnn._get_tiled_weights(hu.device, compute_dtype)
                eq_w0, inv_w0 = packed[0]
                hu_proj_c = (
                    hu_proj if hu_proj.dtype == compute_dtype else hu_proj.to(compute_dtype)
                )
                w_t_c = w_t if w_t.dtype == compute_dtype else w_t.to(compute_dtype)
                dim_h = hu_proj.shape[1]
                l0_proj_static = F.linear(hu_proj_c, eq_w0.w_all)
                if eq_w0.b0 is not None:
                    l0_proj_static[:, :dim_h].add_(eq_w0.b0)
                if inv_w0 is not None and inv_w0.b0 is not None:
                    l0_proj_static[:, 2 * dim_h : 3 * dim_h].add_(inv_w0.b0)
                l0_proj_t = F.linear(w_t_c, eq_w0.w_all)

        # Pre-generate reverse-step noise in one batched transfer to eliminate per-step H2D syncs
        # while preserving exact per-step RNG draw order when generator is provided.
        noise_stack: Tensor | None = None
        num_noise_steps = t_start - 1
        if num_noise_steps > 0:
            if step_noise is not None:
                expected_shape = (num_noise_steps, xw.shape[0], 3)
                if step_noise.ndim != 3 or tuple(step_noise.shape) != expected_shape:
                    raise ValueError(
                        f"step_noise must have shape {expected_shape}, got {tuple(step_noise.shape)}."
                    )
                noise_stack = step_noise.to(
                    device=dev, dtype=xw.dtype, non_blocking=non_blocking
                )
            elif generator is None:
                if dev.type in ("cuda", "mps"):
                    gen_dev = (
                        torch.device(
                            "cuda",
                            dev.index if dev.index is not None else torch.cuda.current_device(),
                        )
                        if dev.type == "cuda"
                        else torch.device("mps")
                    )
                    local_gen = torch.Generator(device=gen_dev)
                    local_gen.manual_seed(int.from_bytes(os.urandom(8), "little"))
                    noise_stack = torch.randn(
                        (num_noise_steps, *xw.shape),
                        dtype=xw.dtype,
                        device=dev,
                        generator=local_gen,
                    )
                else:
                    local_gen = torch.Generator(device="cpu")
                    local_gen.manual_seed(int.from_bytes(os.urandom(8), "little"))
                    noise_stack = torch.randn(
                        (num_noise_steps, *xw.shape), dtype=xw.dtype, generator=local_gen
                    ).to(dev, non_blocking=non_blocking)
            elif _same_device(generator.device, dev) and dev.type != "cpu":
                noise_stack = torch.randn(
                    (num_noise_steps, *xw.shape),
                    dtype=xw.dtype,
                    device=dev,
                    generator=generator,
                )
            elif not _same_device(generator.device, dev):
                cpu_noises = [
                    torch.randn(
                        xw.shape, dtype=xw.dtype, device=generator.device, generator=generator
                    )
                    for _ in range(num_noise_steps)
                ]
                noise_stack = torch.stack(cpu_noises, dim=0).to(dev, non_blocking=non_blocking)

        guidance_start = int(getattr(guidance_fn, "_start_step", t_start)) if guidance_fn is not None else 0
        guidance_min = int(getattr(guidance_fn, "_min_step", 1)) if guidance_fn is not None else 1

        for step_idx, i in enumerate(range(t_start, 0, -1), start=1):
            if i > 1:
                if noise_stack is not None:
                    noise = noise_stack[step_idx - 1]
                else:
                    noise = _randn_like_with_generator(xw, generator)
            else:
                noise = None
            hut_embedding = hu_proj + (i / n_steps) * w_t
            l0_proj = (
                l0_proj_static + (i / n_steps) * l0_proj_t
                if l0_proj_static is not None and l0_proj_t is not None
                else None
            )

            with _autocast_context(dev, eff_prec):
                if l0_proj is not None:
                    _, noise_inference = self.egnn(
                        hut_embedding, xw, e, target_mask=mask, e_last=e_last, l0_proj=l0_proj
                    )
                else:
                    _, noise_inference = self.egnn(
                        hut_embedding, xw, e, target_mask=mask, e_last=e_last
                    )
            noise_inf_f32 = noise_inference.float()

            if guidance_fn is not None and guidance_min <= i <= guidance_start:
                x0_hat = sched.predict_x0_step(xw, i, noise_inf_f32)
                xw = sched.remove_noise_step(xw, i, noise_inf_f32, noise, mask)
                xw = guidance_fn(x0_hat, xw, i, mask)
            else:
                xw = sched.remove_noise_step(xw, i, noise_inf_f32, noise, mask)

            if progress_callback is not None:
                progress_callback(step_idx, t_start)

        return GraphDataloaderItem(
            hu=data.hu,
            xw=xw,
            e=data.e,
            num_h=data.num_h,
            num_u=data.num_u,
            mask=data.mask,
        )
