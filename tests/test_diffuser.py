import inspect

import pytest
import torch

import cgback.diffuser as diffuser_mod
from cgback.dataloader import GraphDataloaderItem
from cgback.diffuser import Diffuser
from cgback.schedulers import CosineScheduler, LinearScheduler


@pytest.fixture
def sample_diffuser():
    return Diffuser(
        num_timesteps=10,
        dim_features=60,
        dim_embedding=64,
        num_layers=3,
        scheduler_type="cosine",
    )


@pytest.fixture
def sample_graph():
    data = {
        "hu": torch.tensor(
            [
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0,
                 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0,
                 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],
                [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0,
                 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0,
                 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],
                [0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0,
                 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0,
                 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],
                [0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0,
                 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],
                [0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0,
                 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],
                [0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0,
                 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],
                [0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0],
                [0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0],
                [0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0,
                 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0,
                 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],
                [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],
                [0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],
                [0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],
                [0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0,
                 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0],
                [0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0,
                 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0],
                [0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
                [0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0,
                 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1],
            ],
            dtype=torch.float32,
        ),
        "xw": torch.tensor(
            [
                [-2.9000e-02, 9.4500e-01, 1.1280e+00],
                [1.3960e+00, -1.8700e-01, -6.2900e-01],
                [2.4320e+00, 6.1000e-02, -1.0000e-03],
                [-9.6700e-01, 4.5700e-01, -1.1000e+00],
                [-4.7400e-01, 1.5900e+00, -2.0130e+00],
                [-1.2920e+00, 1.6340e+00, -3.2930e+00],
                [-5.0200e-01, 2.9220e+00, -1.2860e+00],
                [0.0000e+00, 0.0000e+00, 0.0000e+00],
                [-5.2200e-01, 1.7000e+00, 3.4290e+00],
                [2.6430e+00, -8.5800e-01, -2.6070e+00],
                [4.3670e+00, 1.6720e+00, -4.8660e+00],
                [-1.2370e+00, 2.0100e-01, 7.3500e-01],
                [1.5700e-01, 1.1370e+00, -1.0080e+00],
                [-8.2900e-01, 1.6750e+00, -1.5190e+00],
                [-1.0000e-02, -1.3550e+00, -7.0500e-01],
                [1.3510e+00, -1.7390e+00, -1.2530e+00],
                [1.9080e+00, -9.8800e-01, -2.0760e+00],
                [1.8660e+00, -2.8080e+00, -8.7500e-01],
                [0.0000e+00, 0.0000e+00, 0.0000e+00],
                [-2.6430e+00, 8.5800e-01, 2.6070e+00],
                [1.7240e+00, 2.5300e+00, -2.2590e+00],
                [-3.1650e+00, 2.5580e+00, 6.0360e+00],
                [4.4160e+00, 2.9000e+00, -5.0350e+00],
            ],
            dtype=torch.float32,
        ),
        "e": torch.tensor(
            [
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
                 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3,
                 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5,
                 5, 5, 5, 5, 5, 5, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 7, 7,
                 7, 7, 7, 7, 7, 7, 7, 7, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8,
                 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 10, 10, 10, 10, 10, 10, 10, 10,
                 10, 10, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 12, 12, 12, 12, 12,
                 12, 12, 12, 12, 12, 12, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 14,
                 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 15, 15, 15, 15, 15, 15, 15, 15,
                 15, 15, 15, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 17, 17, 17, 17,
                 17, 17, 17, 17, 17, 17, 17, 18, 18, 18, 18, 18, 18, 18, 18, 18, 18, 18,
                 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 20, 20, 20, 20, 20, 20, 20,
                 20, 20, 20, 20, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 22, 22, 22,
                 22, 22, 22, 22, 22, 22, 22, 22],
                [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 0, 2, 3, 4, 5, 6, 7, 8,
                 9, 10, 0, 1, 3, 4, 5, 6, 7, 8, 9, 10, 0, 1, 2, 4, 5, 6,
                 7, 8, 9, 10, 0, 1, 2, 3, 5, 6, 7, 8, 9, 10, 0, 1, 2, 3,
                 4, 6, 7, 8, 9, 10, 0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 0, 1,
                 2, 3, 4, 5, 6, 8, 9, 10, 0, 1, 2, 3, 4, 5, 6, 7, 9, 10,
                 0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 0, 1, 2, 3, 4, 5, 6, 7,
                 8, 9, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 11, 13, 14, 15, 16,
                 17, 18, 19, 20, 21, 22, 11, 12, 14, 15, 16, 17, 18, 19, 20, 21, 22, 11,
                 12, 13, 15, 16, 17, 18, 19, 20, 21, 22, 11, 12, 13, 14, 16, 17, 18, 19,
                 20, 21, 22, 11, 12, 13, 14, 15, 17, 18, 19, 20, 21, 22, 11, 12, 13, 14,
                 15, 16, 18, 19, 20, 21, 22, 11, 12, 13, 14, 15, 16, 17, 19, 20, 21, 22,
                 11, 12, 13, 14, 15, 16, 17, 18, 20, 21, 22, 11, 12, 13, 14, 15, 16, 17,
                 18, 19, 21, 22, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 22, 11, 12, 13,
                 14, 15, 16, 17, 18, 19, 20, 21],
            ],
            dtype=torch.int64,
        ),
        "num_h": torch.tensor([7, 7], dtype=torch.int32),
        "num_u": torch.tensor([4, 5], dtype=torch.int32),
        "mask": torch.tensor(
            [[1], [1], [1], [1], [1], [1], [1], [0], [0], [0], [0],
             [1], [1], [1], [1], [1], [1], [1], [0], [0], [0], [0], [0]],
            dtype=torch.int64,
        ),
    }
    return GraphDataloaderItem(
        data["hu"], data["xw"], data["e"], data["num_h"], data["num_u"], data["mask"]
    )


def test_no_ddim_or_abc():
    assert not hasattr(diffuser_mod, "DDIM")
    assert not hasattr(diffuser_mod, "DDPM")
    assert not hasattr(diffuser_mod, "BaseDiffuser")
    assert not inspect.isabstract(Diffuser)


def test_diffuser_initialization(sample_diffuser):
    assert sample_diffuser.num_timesteps == 10
    assert sample_diffuser.dim_features == 60
    assert sample_diffuser.dim_embedding == 64
    assert sample_diffuser.num_layers == 3
    assert sample_diffuser.scheduler_type == "cosine"
    assert isinstance(sample_diffuser.scheduler, CosineScheduler)
    assert sample_diffuser.egnn is not None


def test_diffuser_linear_and_cosine_schedulers():
    lin = Diffuser(8, 60, 32, 2, "linear")
    cos = Diffuser(8, 60, 32, 2, "cosine")
    assert isinstance(lin.scheduler, LinearScheduler)
    assert isinstance(cos.scheduler, CosineScheduler)


def test_diffuser_num_timesteps_setter(sample_diffuser):
    sample_diffuser.num_timesteps = 5
    assert sample_diffuser.num_timesteps == 5
    assert sample_diffuser.scheduler._num_timesteps == 5
    assert sample_diffuser.scheduler.betas.shape == (5,)
    assert sample_diffuser.scheduler.betas.device == sample_diffuser.features_embedding.weight.device


def test_diffuser_forward(sample_diffuser, sample_graph):
    loss_sum, loss_cnt = sample_diffuser(sample_graph)
    assert isinstance(loss_sum, torch.Tensor)
    assert loss_sum.ndim == 0
    assert torch.isfinite(loss_sum)
    assert isinstance(loss_cnt, int)
    assert loss_cnt == int(sample_graph.num_h.sum().item()) * 3


def test_diffuser_sample(sample_diffuser, sample_graph):
    sample_diffuser.eval()
    sampled = sample_diffuser.sample(sample_graph, verbose=False)
    assert sampled.xw.shape == sample_graph.xw.shape
    assert torch.isfinite(sampled.xw).all()
    assert not sampled.xw.requires_grad
    context_mask = sample_graph.mask.squeeze(-1) == 0
    assert torch.equal(sampled.xw[context_mask], sample_graph.xw[context_mask])


def test_diffuser_hoisted_hu_projection_equivalence(sample_diffuser, sample_graph):
    hu = sample_graph.hu
    w = sample_diffuser.features_embedding.weight
    b = sample_diffuser.features_embedding.bias
    hu_proj = torch.nn.functional.linear(hu, w[:, :-1], b)
    w_t = w[:, -1]

    for step in (1, 5, sample_diffuser.num_timesteps):
        t_col = torch.full((hu.shape[0], 1), step / sample_diffuser.num_timesteps, dtype=hu.dtype)
        naive = sample_diffuser.features_embedding(torch.cat((hu, t_col), dim=-1))
        hoisted = hu_proj + (step / sample_diffuser.num_timesteps) * w_t
        assert torch.allclose(hoisted, naive, atol=1e-6)


def test_diffuser_has_no_rich_and_supports_callbacks_generator_sdedit_guidance(
    sample_diffuser, sample_graph
):
    assert not hasattr(diffuser_mod, "Progress")

    steps_seen: list[tuple[int, int]] = []
    gen1 = torch.Generator().manual_seed(123)
    gen2 = torch.Generator().manual_seed(123)

    # Local generator must produce deterministic samples without perturbing global RNG
    torch.manual_seed(999)
    global_before = torch.get_rng_state()
    s1 = sample_diffuser.sample(
        sample_graph,
        generator=gen1,
        progress_callback=lambda cur, tot: steps_seen.append((cur, tot)),
    )
    assert torch.equal(torch.get_rng_state(), global_before)
    assert steps_seen == [(i, sample_diffuser.num_timesteps) for i in range(1, sample_diffuser.num_timesteps + 1)]

    s2 = sample_diffuser.sample(sample_graph, generator=gen2)
    assert torch.equal(s1.xw, s2.xw)

    # SDEdit warm start runs exactly start_timestep reverse steps
    sdedit_steps: list[tuple[int, int]] = []
    s3 = sample_diffuser.sample(
        sample_graph,
        start_timestep=4,
        generator=torch.Generator().manual_seed(7),
        progress_callback=lambda cur, tot: sdedit_steps.append((cur, tot)),
    )
    assert sdedit_steps == [(1, 4), (2, 4), (3, 4), (4, 4)]
    assert torch.isfinite(s3.xw).all()

    s_bf16 = sample_diffuser.sample(
        sample_graph,
        generator=torch.Generator().manual_seed(123),
        precision="bf16",
    )
    assert s_bf16.xw.shape == sample_graph.xw.shape
    assert torch.isfinite(s_bf16.xw).all()

    # Guidance callback is called at every reverse step and can nudge masked atoms
    guided_steps: list[int] = []

    def _guide(x0_hat, xw_next, step, mask):
        guided_steps.append(step)
        return xw_next + 0.01 * mask

    s_guided = sample_diffuser.sample(
        sample_graph,
        generator=torch.Generator().manual_seed(123),
        guidance_fn=_guide,
    )
    assert guided_steps == list(range(sample_diffuser.num_timesteps, 0, -1))
    assert not torch.equal(s_guided.xw, s1.xw)
    context_mask = sample_graph.mask.squeeze(-1) == 0
    assert torch.equal(s_guided.xw[context_mask], sample_graph.xw[context_mask])


def test_invalid_scheduler_type():
    with pytest.raises(ValueError):
        Diffuser(
            num_timesteps=10,
            dim_features=32,
            dim_embedding=64,
            num_layers=3,
            scheduler_type="invalid_type",
        )


def test_gradient_numerical_stability(sample_diffuser, sample_graph):
    sample_graph.xw.requires_grad_()
    loss_sum, _ = sample_diffuser(sample_graph)
    loss_sum.backward()

    assert sample_graph.xw.grad is not None
    assert torch.isfinite(sample_graph.xw.grad).all(), "Gradients are unstable."
    for param in sample_diffuser.parameters():
        if param.grad is not None:
            assert torch.isfinite(param.grad).all()


def test_resolve_effective_precision_cuda_bf16_guard(monkeypatch):
    from cgback.diffuser import resolve_effective_precision

    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: False)
    assert resolve_effective_precision(torch.device("cuda"), "bf16") == "fp32"
    assert resolve_effective_precision(torch.device("cuda"), "fp16") == "fp16"

    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    assert resolve_effective_precision(torch.device("cuda"), "bf16") == "bf16"


def test_diffuser_step_noise_validation_and_rng_parity(sample_diffuser, sample_graph):
    sample_diffuser.eval()
    n_nodes = sample_graph.xw.shape[0]
    t_start = 5

    # Invalid step_noise shape or ndim raises ValueError
    bad_shape = torch.zeros((t_start - 1, n_nodes + 1, 3), dtype=sample_graph.xw.dtype)
    with pytest.raises(ValueError, match="step_noise must have shape"):
        sample_diffuser.sample(sample_graph, start_timestep=t_start, step_noise=bad_shape)

    bad_ndim = torch.zeros((t_start - 1, n_nodes, 3, 1), dtype=sample_graph.xw.dtype)
    with pytest.raises(ValueError, match="step_noise must have shape"):
        sample_diffuser.sample(sample_graph, start_timestep=t_start, step_noise=bad_ndim)

    # Exact parity between generator-drawn noise and pre-drawn step_noise
    gen_ref = torch.Generator(device="cpu").manual_seed(31415)
    out_gen = sample_diffuser.sample(sample_graph, start_timestep=t_start, generator=gen_ref)

    gen_copy = torch.Generator(device="cpu").manual_seed(31415)
    pre_noise = torch.stack(
        [
            torch.randn(sample_graph.xw.shape, dtype=sample_graph.xw.dtype, generator=gen_copy)
            for _ in range(t_start - 1)
        ],
        dim=0,
    )
    out_pre = sample_diffuser.sample(sample_graph, start_timestep=t_start, step_noise=pre_noise)
    assert torch.equal(out_gen.xw, out_pre.xw)
