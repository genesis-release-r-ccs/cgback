import pytest
import torch

from cgback.schedulers import BaseScheduler, CosineScheduler, LinearScheduler


@pytest.fixture
def linear_scheduler():
    """Fixture for initializing a LinearScheduler for tests."""
    return LinearScheduler(num_timesteps=100, beta_start=0.1, beta_end=0.2)


def test_base_scheduler_abstract_instantiation():
    """Ensure that the BaseScheduler cannot be instantiated directly."""
    with pytest.raises(TypeError) as excinfo:
        BaseScheduler(1000, 0.01, 0.02)

    assert "Can't instantiate abstract class" in str(excinfo.value)


def test_base_scheduler_abstract_method():
    """Ensure the abstract method calculate_parameters raises an error if called."""

    class DummyScheduler(BaseScheduler):
        def __init__(self):
            super().__init__(1000, 0.01, 0.02)

    with pytest.raises(TypeError) as excinfo:
        DummyScheduler()

    assert "instantiate abstract class" in str(excinfo.value)


def test_linear_scheduler_initialization():
    """Test that LinearScheduler initializes correctly and computes betas, alphas, and alpha_bars."""
    num_timesteps = 100
    beta_start = 0.001
    beta_end = 0.02

    scheduler = LinearScheduler(num_timesteps, beta_start, beta_end)

    assert scheduler.betas.shape == (num_timesteps,)
    assert scheduler.alphas.shape == (num_timesteps,)
    assert scheduler.alpha_bars.shape == (num_timesteps,)

    assert torch.all(scheduler.betas >= beta_start)
    assert torch.all(scheduler.betas <= beta_end)


def test_cosine_scheduler_initialization():
    """Test that CosineScheduler initializes correctly and computes betas, alphas, and alpha_bars."""
    num_timesteps = 100
    max_beta = 0.99
    scheduler = CosineScheduler(num_timesteps, max_beta)

    assert scheduler.betas.shape == (num_timesteps,)
    assert scheduler.alphas.shape == (num_timesteps,)
    assert scheduler.alpha_bars.shape == (num_timesteps,)
    assert torch.all(scheduler.betas <= max_beta)


def test_linear_scheduler_extreme_values():
    """Test LinearScheduler with extreme values."""
    scheduler = LinearScheduler(num_timesteps=1, beta_start=0.1, beta_end=0.1)
    assert scheduler.betas.shape == (1,)
    assert scheduler.betas[0] == 0.1


def test_cosine_scheduler_extreme_values():
    """Test CosineScheduler with edge cases for small timesteps and large values."""
    scheduler = CosineScheduler(num_timesteps=1, max_beta=0.999)
    assert scheduler.betas.shape == (1,)
    assert scheduler.betas[0] <= 0.999


def test_add_noise(linear_scheduler):
    """Test the `add_noise` function to ensure it correctly adds noise to the input tensor."""
    scheduler = linear_scheduler
    x = torch.ones((5, 5), dtype=torch.float32)
    noise = torch.randn_like(x)
    t = torch.tensor([10])

    x_noisy = scheduler.add_noise(x, t, noise)
    alpha_bar_t = scheduler.alpha_bars[t.item() - 1]
    expected = torch.sqrt(alpha_bar_t) * x + torch.sqrt(1 - alpha_bar_t) * noise

    assert x_noisy.shape == x.shape
    assert torch.allclose(x_noisy, expected)


def test_add_remove_noise_with_node_wise_timesteps(linear_scheduler):
    """Test the `add_noise` and `remove_noise` functions with node-wise timesteps."""
    scheduler = linear_scheduler
    n_nodes = 10

    x = torch.rand((n_nodes, 3), dtype=torch.float32)
    t = torch.randint(1, scheduler._num_timesteps + 1, (n_nodes,))
    noise_inference = torch.randn((n_nodes, 3), dtype=torch.float32)
    noise_sampling = torch.randn((n_nodes, 3), dtype=torch.float32)

    x_noisy = scheduler.add_noise(x, t, noise_inference)
    x_noisy_expected = torch.cat(
        [scheduler.add_noise(x[i : i + 1], t[i : i + 1], noise_inference[i : i + 1]) for i in range(n_nodes)],
        dim=0,
    )
    assert torch.allclose(x_noisy, x_noisy_expected)

    x_denoised = scheduler.remove_noise(x, t, noise_inference, noise_sampling)
    x_denoised_expected = torch.cat(
        [
            scheduler.remove_noise(
                x[i : i + 1], t[i : i + 1], noise_inference[i : i + 1], noise_sampling[i : i + 1]
            )
            for i in range(n_nodes)
        ],
        dim=0,
    )
    assert torch.allclose(x_denoised, x_denoised_expected)


def test_add_noise_edge_cases(linear_scheduler):
    """Test the `add_noise` function for edge cases like the first and last timestep."""
    scheduler = linear_scheduler
    x = torch.ones((4, 4), dtype=torch.float32)
    noise = torch.randn_like(x)

    t = torch.tensor([1])
    x_noisy_first = scheduler.add_noise(x, t, noise)
    alpha_bar_t_first = scheduler.alpha_bars[t.item() - 1]
    assert x_noisy_first.shape == x.shape
    assert torch.allclose(
        x_noisy_first, torch.sqrt(alpha_bar_t_first) * x + torch.sqrt(1 - alpha_bar_t_first) * noise
    )

    t = torch.tensor([scheduler._num_timesteps])
    x_noisy_last = scheduler.add_noise(x, t, noise)
    alpha_bar_t_last = scheduler.alpha_bars[t.item() - 1]
    assert x_noisy_last.shape == x.shape
    assert torch.allclose(
        x_noisy_last, torch.sqrt(alpha_bar_t_last) * x + torch.sqrt(1 - alpha_bar_t_last) * noise
    )


def test_add_noise_invalid_timestep(linear_scheduler):
    """Verify that `add_noise` raises ValueError if given an invalid timestep on CPU."""
    scheduler = linear_scheduler
    x = torch.ones((4, 4), dtype=torch.float32)
    noise = torch.randn_like(x)

    with pytest.raises(ValueError, match="Timesteps must lie"):
        scheduler.add_noise(x, torch.tensor([0]), noise)

    with pytest.raises(ValueError, match="Timesteps must lie"):
        scheduler.add_noise(x, torch.tensor([scheduler._num_timesteps + 1]), noise)


def test_remove_noise_edge_cases(linear_scheduler):
    """Test the `remove_noise` function for edge cases like the first timestep."""
    scheduler = linear_scheduler
    x = torch.ones((3, 3), dtype=torch.float32)
    noise_inference = torch.randn_like(x)
    noise_sampling = torch.randn_like(x)

    t = torch.tensor([1])
    x_noisy = scheduler.add_noise(x, t, noise_inference)
    x_denoised = scheduler.remove_noise(x_noisy, t, noise_inference, noise_sampling)
    assert torch.allclose(x_denoised, x, atol=1e-5)


def test_remove_noise_invalid_timestep(linear_scheduler):
    """Verify that `remove_noise` raises ValueError if given an invalid timestep on CPU."""
    scheduler = linear_scheduler
    x = torch.ones((4, 4), dtype=torch.float32)
    noise_inference = torch.randn_like(x)
    noise_sampling = torch.randn_like(x)

    with pytest.raises(ValueError, match="Timesteps must lie"):
        scheduler.remove_noise(x, torch.tensor([0]), noise_inference, noise_sampling)

    with pytest.raises(ValueError, match="Timesteps must lie"):
        scheduler.remove_noise(x, torch.tensor([scheduler._num_timesteps + 1]), noise_inference, noise_sampling)


@pytest.mark.parametrize(
    "scheduler",
    [
        LinearScheduler(num_timesteps=20, beta_start=0.001, beta_end=0.02),
        CosineScheduler(num_timesteps=20, max_beta=0.999),
    ],
)
def test_remove_noise_t_equals_1_alpha_bar_prev_and_zero_stochastic(scheduler):
    """At t == 1, alpha_bar_prev == 1.0 (not alpha_bars[-1]) and noise_sampling is ignored."""
    x = torch.tensor([[1.0, -2.0, 0.5], [0.2, 0.4, -1.5]], dtype=torch.float32)
    noise_inf = torch.tensor([[0.3, -0.1, 0.7], [-0.4, 0.2, 0.1]], dtype=torch.float32)

    t_mixed = torch.tensor([1, 5], dtype=torch.int64)
    huge_noise = torch.full_like(x, 1e6)
    zero_noise = torch.zeros_like(x)

    out_huge = scheduler.remove_noise(x, t_mixed, noise_inf, huge_noise)
    out_zero = scheduler.remove_noise(x, t_mixed, noise_inf, zero_noise)

    # Row 0 (t == 1) must be strictly independent of noise_sampling (alpha_bar_prev = 1.0 => std = 0)
    assert torch.equal(out_huge[0], out_zero[0])
    # Row 1 (t == 5) must reflect huge_noise
    assert not torch.allclose(out_huge[1], out_zero[1])


def test_remove_noise_does_not_mutate_buffers_or_t(linear_scheduler):
    scheduler = linear_scheduler
    betas_before = scheduler._betas.clone()
    alphas_before = scheduler._alphas.clone()
    alpha_bars_before = scheduler._alpha_bars.clone()

    x = torch.randn((4, 3), dtype=torch.float32)
    noise_inf = torch.randn_like(x)
    noise_samp = torch.randn_like(x)
    t = torch.tensor([1, 2, 5, 10], dtype=torch.int64)
    t_before = t.clone()

    _ = scheduler.remove_noise(x, t, noise_inf, noise_samp)

    assert torch.equal(scheduler._betas, betas_before)
    assert torch.equal(scheduler._alphas, alphas_before)
    assert torch.equal(scheduler._alpha_bars, alpha_bars_before)
    assert torch.equal(t, t_before)


def test_cosine_scheduler_remove_noise_t_1():
    scheduler = CosineScheduler(num_timesteps=20, max_beta=0.999)
    x = torch.tensor([[1.5, -0.5, 2.0]], dtype=torch.float32)
    noise_inf = torch.tensor([[0.25, -0.75, 0.5]], dtype=torch.float32)
    t = torch.tensor([1], dtype=torch.int64)

    x_noisy = scheduler.add_noise(x, t, noise_inf)
    x_rec = scheduler.remove_noise(x_noisy, t, noise_inf, torch.full_like(x, 999.0))
    assert torch.allclose(x_rec, x, atol=1e-5)


def test_precomputed_step_methods_and_non_persistent_buffers():
    torch.manual_seed(0)
    scheduler = CosineScheduler(num_timesteps=20, max_beta=0.999)
    # Derived reverse-step buffers must NOT pollute state_dict (preserves checkpoint compat)
    sd_keys = set(scheduler.state_dict().keys())
    assert sd_keys == {"_betas", "_alphas", "_alpha_bars"}

    x0 = torch.randn((8, 3), dtype=torch.float32)
    eps = torch.randn_like(x0)
    z = torch.randn_like(x0)
    mask = torch.tensor([[1], [1], [1], [1], [0], [0], [0], [0]], dtype=torch.int64)

    for step in (1, 5, 20):
        t = torch.full((8,), step, dtype=torch.int64)
        noisy_t = scheduler.add_noise(x0, t, eps, mask=mask)
        noisy_s = scheduler.add_noise_step(x0, step, eps, mask=mask)
        assert torch.allclose(noisy_s, noisy_t, atol=1e-6)

        den_t = scheduler.remove_noise(noisy_t, t, eps, z, mask=mask)
        den_s = scheduler.remove_noise_step(noisy_t, step, eps, z if step > 1 else None, mask=mask)
        assert torch.allclose(den_s, den_t, atol=1e-6)

        x0_hat = scheduler.predict_x0_step(noisy_t, step, eps)
        assert torch.allclose(x0_hat[:4], x0[:4], atol=1e-4)
