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


def resolve_effective_precision(device: str | torch.device, precision: str) -> str:
    """Return the effective precision used on ``device`` (falling back to 'fp32' when unsupported)."""
    dev = device if isinstance(device, torch.device) else torch.device(device)
    prec = precision.lower()
    if prec == "fp32":
        return "fp32"
    if dev.type == "cuda" and prec in ("bf16", "fp16"):
        return prec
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
        local_gen = torch.Generator(device="cpu")
        local_gen.manual_seed(int.from_bytes(os.urandom(8), "little"))
        if tensor.device.type == "cpu":
            return torch.randn(tensor.shape, dtype=tensor.dtype, device=tensor.device, generator=local_gen)
        return torch.randn(tensor.shape, dtype=tensor.dtype, generator=local_gen).to(tensor.device)
    if generator.device == tensor.device:
        return torch.randn(tensor.shape, dtype=tensor.dtype, device=tensor.device, generator=generator)
    return torch.randn(tensor.shape, dtype=tensor.dtype, generator=generator).to(tensor.device)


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
        precision: str = "fp32",
        guidance_fn: GuidanceFn | None = None,
        progress_callback: ProgressCallback | None = None,
        verbose: bool = False,
        bar_description: str | None = None,
    ) -> GraphDataloaderItem:
        del verbose, bar_description  # UI progress is driven via progress_callback
        dev = torch.device(device)
        non_blocking = dev.type == "cuda"

        hu = data.hu.to(device=dev, dtype=self.features_embedding.weight.dtype, non_blocking=non_blocking)
        xw = data.xw.to(device=dev, non_blocking=non_blocking)
        e = data.e.to(device=dev, non_blocking=non_blocking)
        mask = data.mask.to(device=dev, non_blocking=non_blocking)

        n_steps = self.num_timesteps if num_timesteps is None else int(num_timesteps)
        if n_steps < 1:
            raise ValueError(f"num_timesteps must be >= 1, got {n_steps}.")
        sched = self.scheduler if scheduler is None else scheduler
        t_start = n_steps if start_timestep is None else int(start_timestep)
        if not (1 <= t_start <= n_steps):
            raise ValueError(f"start_timestep must be in [1, {n_steps}], got {t_start}.")

        # Hoist static node feature projection outside the denoising loop
        hu_proj = F.linear(hu, self.features_embedding.weight[:, :-1], self.features_embedding.bias)
        w_t = self.features_embedding.weight[:, -1]

        for step_idx, i in enumerate(range(t_start, 0, -1), start=1):
            noise = _randn_like_with_generator(xw, generator) if i > 1 else None
            hut_embedding = hu_proj + (i / n_steps) * w_t
            with _autocast_context(dev, precision):
                _, noise_inference = self.egnn(hut_embedding, xw, e, target_mask=mask)
            noise_inf_f32 = noise_inference.float()

            if guidance_fn is not None:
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
