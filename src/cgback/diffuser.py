import enum
import sys

import torch
import torch.nn.functional as F
from rich.console import Console
from rich.progress import Progress
from torch import Tensor, nn
from torch.nn import Linear

from cgback.dataloader import GraphDataloaderItem
from cgback.egnn import CompleteLocalFrameEGNN
from cgback.schedulers import CosineScheduler, LinearScheduler


class Scheduler(enum.Enum):
    LINEAR = "linear"
    COSINE = "cosine"


class Diffuser(nn.Module):
    def __init__(self, num_timesteps: int, dim_features: int, dim_embedding: int, num_layers: int, scheduler_type: str) -> None:
        super().__init__()
        self._num_timesteps = num_timesteps
        self.dim_features = dim_features
        self.dim_embedding = dim_embedding
        self.num_layers = num_layers
        self.scheduler_type = scheduler_type

        match Scheduler(scheduler_type):
            case Scheduler.LINEAR:
                self.scheduler = LinearScheduler(num_timesteps=num_timesteps)
            case Scheduler.COSINE:
                self.scheduler = CosineScheduler(num_timesteps=num_timesteps)

        self.features_embedding = Linear(dim_features + 1, dim_embedding)
        self.egnn = CompleteLocalFrameEGNN(dim_features=dim_embedding, num_layers=num_layers)

    @property
    def num_timesteps(self) -> int:
        return self._num_timesteps

    @num_timesteps.setter
    def num_timesteps(self, num_timesteps: int) -> None:
        self._num_timesteps = num_timesteps
        match Scheduler(self.scheduler_type):
            case Scheduler.LINEAR:
                self.scheduler = LinearScheduler(num_timesteps=self.num_timesteps)
            case Scheduler.COSINE:
                self.scheduler = CosineScheduler(num_timesteps=self.num_timesteps)
        self.scheduler = self.scheduler.to(self.features_embedding.weight.device)

    def forward(self, data: GraphDataloaderItem, device: str | torch.device = "cpu") -> tuple[Tensor, int]:
        # Unpack data
        hu = data.hu.to(device=device, dtype=self.features_embedding.weight.dtype)
        xw = data.xw.to(device)
        e = data.e.to(device)
        num_h = data.num_h
        mask = data.mask.to(device)

        # Calculate noise
        noise = torch.randn_like(xw)

        # Sample a time step
        t = torch.randint(1, self.num_timesteps + 1, (1,), device=device)

        # Add noise
        xw_noisy = self.scheduler.add_noise(xw, t, noise, mask)

        # Encode static node features once and add time embedding
        hu_proj = F.linear(hu, self.features_embedding.weight[:, :-1], self.features_embedding.bias)
        w_t = self.features_embedding.weight[:, -1]
        hut_embedding = hu_proj + (t.to(w_t.dtype) / self.num_timesteps) * w_t

        # Predict noise
        _, noise_predicted = self.egnn(hut_embedding, xw_noisy, e)

        # Mask noise
        noise = noise * mask
        noise_predicted = noise_predicted * mask

        # Calculate loss
        loss_sum = F.mse_loss(noise, noise_predicted, reduction="sum")
        loss_cnt = int(torch.sum(num_h).item()) * 3

        return loss_sum, loss_cnt

    @torch.inference_mode()
    def sample(self, data: GraphDataloaderItem, device: str | torch.device = "cpu", verbose: bool = False, bar_description: str | None = None) -> GraphDataloaderItem:
        # Unpack data
        hu = data.hu.to(device=device, dtype=self.features_embedding.weight.dtype)
        xw = data.xw.to(device)
        e = data.e.to(device)
        mask = data.mask.to(device)

        # Initialize the time step
        t = torch.zeros(1, device=device, dtype=torch.int64)

        # Hoist static node feature projection outside the denoising loop
        hu_proj = F.linear(hu, self.features_embedding.weight[:, :-1], self.features_embedding.bias)
        w_t = self.features_embedding.weight[:, -1]

        # Denoise positions
        if verbose:
            description = bar_description if bar_description else "[cyan]Denoising graphs..."
            with Progress(console=Console(file=sys.stderr)) as progress:
                task = progress.add_task(description, total=self.num_timesteps)
                for i in range(self.num_timesteps, 0, -1):
                    noise = torch.randn_like(xw)
                    t.fill_(i)
                    hut_embedding = hu_proj + (i / self.num_timesteps) * w_t
                    _, noise_inference = self.egnn(hut_embedding, xw, e)
                    xw = self.scheduler.remove_noise(xw, t, noise_inference, noise, mask)
                    progress.update(task, advance=1)
        else:
            for i in range(self.num_timesteps, 0, -1):
                noise = torch.randn_like(xw)
                t.fill_(i)
                hut_embedding = hu_proj + (i / self.num_timesteps) * w_t
                _, noise_inference = self.egnn(hut_embedding, xw, e)
                xw = self.scheduler.remove_noise(xw, t, noise_inference, noise, mask)

        return GraphDataloaderItem(
            hu=data.hu,
            xw=xw,
            e=data.e,
            num_h=data.num_h,
            num_u=data.num_u,
            mask=data.mask,
        )
