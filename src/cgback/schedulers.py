"""Diffusion noise schedulers with precomputed reverse-step buffers and zero GPU syncs."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod

import torch
from torch import Tensor
from torch.nn import Module


class BaseScheduler(ABC, Module):
    _betas: Tensor
    _alphas: Tensor
    _alpha_bars: Tensor
    _sqrt_alpha_bars: Tensor
    _sqrt_one_minus_alpha_bars: Tensor
    _inv_sqrt_alphas: Tensor
    _noise_coeffs: Tensor
    _posterior_stds: Tensor

    def __init__(self, num_timesteps: int, beta_start: float, beta_end: float) -> None:
        super().__init__()
        if num_timesteps < 1:
            raise ValueError(f"num_timesteps must be >= 1, got {num_timesteps}")
        self._num_timesteps = int(num_timesteps)
        self._beta_start = beta_start
        self._beta_end = beta_end

    @abstractmethod
    def calculate_parameters(self) -> None:
        pass

    def _register_schedule_buffers(self, betas: Tensor) -> None:
        alphas = 1.0 - betas
        alpha_bars = torch.cumprod(alphas, dim=0)
        sqrt_alpha_bars = torch.sqrt(alpha_bars)
        sqrt_one_minus_alpha_bars = torch.sqrt((1.0 - alpha_bars).clamp(min=1e-12))
        inv_sqrt_alphas = 1.0 / torch.sqrt(alphas)
        noise_coeffs = (1.0 - alphas) / sqrt_one_minus_alpha_bars

        alpha_bars_prev = torch.cat(
            (torch.ones(1, dtype=alpha_bars.dtype, device=alpha_bars.device), alpha_bars[:-1]),
            dim=0,
        )
        posterior_vars = (1.0 - alphas) * (1.0 - alpha_bars_prev) / (1.0 - alpha_bars).clamp(min=1e-12)
        posterior_stds = torch.sqrt(posterior_vars.clamp(min=0.0))
        posterior_stds[0] = 0.0

        self.register_buffer("_betas", betas)
        self.register_buffer("_alphas", alphas)
        self.register_buffer("_alpha_bars", alpha_bars)
        # Non-persistent buffers avoid polluting state_dict while eliminating per-step recomputation
        self.register_buffer("_sqrt_alpha_bars", sqrt_alpha_bars, persistent=False)
        self.register_buffer("_sqrt_one_minus_alpha_bars", sqrt_one_minus_alpha_bars, persistent=False)
        self.register_buffer("_inv_sqrt_alphas", inv_sqrt_alphas, persistent=False)
        self.register_buffer("_noise_coeffs", noise_coeffs, persistent=False)
        self.register_buffer("_posterior_stds", posterior_stds, persistent=False)

    @property
    def betas(self) -> Tensor:
        return self._betas

    @property
    def alphas(self) -> Tensor:
        return self._alphas

    @property
    def alpha_bars(self) -> Tensor:
        return self._alpha_bars

    def _validate_cpu_timesteps(self, t: Tensor) -> None:
        # Validate only on CPU tensors so CUDA/MPS loops never stall with host-device syncs
        if t.device.type == "cpu" and not bool(torch.all((t >= 1) & (t <= self._num_timesteps))):
            raise ValueError(
                f"Timesteps must lie in [1, {self._num_timesteps}], got min={int(t.min())}, max={int(t.max())}."
            )

    def add_noise(
        self, x: Tensor, t: Tensor, noise: Tensor, mask: Tensor | None = None
    ) -> Tensor:
        self._validate_cpu_timesteps(t)
        t_idx = t - 1
        sqrt_ab = self._sqrt_alpha_bars[t_idx].view(-1, 1)
        sqrt_omab = self._sqrt_one_minus_alpha_bars[t_idx].view(-1, 1)
        noisy = sqrt_ab * x + sqrt_omab * noise
        if mask is not None:
            return (1 - mask) * x + mask * noisy
        return noisy

    def add_noise_step(
        self, x: Tensor, step: int, noise: Tensor, mask: Tensor | None = None
    ) -> Tensor:
        """Fast scalar-step forward noising (1-indexed step, zero GPU syncs)."""
        if not (1 <= step <= self._num_timesteps):
            raise ValueError(f"step must be in [1, {self._num_timesteps}], got {step}.")
        idx = step - 1
        noisy = self._sqrt_alpha_bars[idx] * x + self._sqrt_one_minus_alpha_bars[idx] * noise
        if mask is not None:
            return (1 - mask) * x + mask * noisy
        return noisy

    def predict_x0_step(self, x: Tensor, step: int, noise_inference: Tensor) -> Tensor:
        """Estimate clean x_0 from noisy x_t and predicted noise via Tweedie's formula."""
        idx = step - 1
        return (x - self._sqrt_one_minus_alpha_bars[idx] * noise_inference) / self._sqrt_alpha_bars[idx].clamp(min=1e-6)

    def remove_noise(
        self,
        x: Tensor,
        t: Tensor,
        noise_inference: Tensor,
        noise_sampling: Tensor,
        mask: Tensor | None = None,
    ) -> Tensor:
        self._validate_cpu_timesteps(t)
        t_idx = t - 1
        inv_sqrt_a = self._inv_sqrt_alphas[t_idx].view(-1, 1)
        noise_coeff = self._noise_coeffs[t_idx].view(-1, 1)
        std = self._posterior_stds[t_idx].view(-1, 1)

        mu = (x - noise_coeff * noise_inference) * inv_sqrt_a
        denoised = mu + noise_sampling * std
        if mask is not None:
            return (1 - mask) * x + mask * denoised
        return denoised

    def remove_noise_step(
        self,
        x: Tensor,
        step: int,
        noise_inference: Tensor,
        noise_sampling: Tensor | None,
        mask: Tensor | None = None,
    ) -> Tensor:
        """Fast scalar-step reverse denoising (1-indexed step, zero GPU syncs)."""
        idx = step - 1
        mu = (x - self._noise_coeffs[idx] * noise_inference) * self._inv_sqrt_alphas[idx]
        if step > 1 and noise_sampling is not None:
            denoised = mu + noise_sampling * self._posterior_stds[idx]
        else:
            denoised = mu
        if mask is not None:
            return (1 - mask) * x + mask * denoised
        return denoised


class LinearScheduler(BaseScheduler):
    def __init__(
        self, num_timesteps: int = 1000, beta_start: float = 0.0001, beta_end: float = 0.02
    ) -> None:
        super().__init__(num_timesteps, beta_start, beta_end)
        self.calculate_parameters()

    def calculate_parameters(self) -> None:
        betas = torch.linspace(self._beta_start, self._beta_end, self._num_timesteps)
        self._register_schedule_buffers(betas)


class CosineScheduler(BaseScheduler):
    def __init__(
        self,
        num_timesteps: int = 1000,
        max_beta: float = 0.999,
        offset: float = 8e-3,
        exponent: int = 2,
    ) -> None:
        super().__init__(num_timesteps, 0.0, max_beta)
        self._offset = offset
        self._exponent = exponent
        self.calculate_parameters()

    def calculate_parameters(self) -> None:
        def alpha_bar_fn(t: float) -> float:
            return math.cos((t + self._offset) / (1.0 + self._offset) * math.pi / 2) ** self._exponent

        betas = []
        max_beta = self._beta_end
        for i in range(self._num_timesteps):
            t1 = i / self._num_timesteps
            t2 = (i + 1) / self._num_timesteps
            beta = min(1.0 - alpha_bar_fn(t2) / alpha_bar_fn(t1), max_beta)
            betas.append(beta)

        self._register_schedule_buffers(torch.tensor(betas, dtype=torch.float32))
