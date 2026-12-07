import pytest
import torch

from cgback.egnn import EGNN, CompleteLocalFrameEGCL, CompleteLocalFrameEGNN


@pytest.fixture
def egnn_instance():
    """Fixture to initialize an EGNN instance for testing."""
    return EGNN(dim_features=5, num_layers=3)


@pytest.fixture
def clf_egnn_instance():
    """Fixture to initialize a CompleteLocalFrameEGNN instance for testing."""
    torch.manual_seed(42)
    return CompleteLocalFrameEGNN(dim_features=8, num_layers=3)


def test_egnn_initialization():
    """Test if the EGNN class initializes correctly."""
    EGNN(dim_features=5, num_layers=3)


def test_egnn_forward_basic(egnn_instance):
    """Test if the forward method runs successfully with valid inputs."""
    num_nodes = 4
    num_edges = 3

    x = torch.rand(num_nodes, 3)
    h = torch.rand(num_nodes, 5)
    e = torch.randint(0, num_nodes, (2, num_edges))

    new_h, new_x = egnn_instance(h, x, e)
    assert new_h.shape == h.shape
    assert new_x.shape == x.shape


def test_egnn_large_graph(egnn_instance):
    """Test that the model can handle larger graphs without crashing."""
    num_nodes = 1000
    num_edges = 3000

    x = torch.rand(num_nodes, 3)
    h = torch.rand(num_nodes, 5)
    e = torch.randint(0, num_nodes, (2, num_edges))

    new_h, new_x = egnn_instance(h, x, e)
    assert new_h.shape == h.shape
    assert new_x.shape == x.shape


def test_egnn_with_large_inputs(egnn_instance):
    """Test if the model handles very large input values without numerical instability."""
    num_nodes = 4
    num_edges = 3

    h = torch.full((num_nodes, 5), 1e6, dtype=torch.float32)
    x = torch.full((num_nodes, 3), 1e6, dtype=torch.float32)
    e = torch.randint(0, num_nodes, (2, num_edges))

    new_h, new_x = egnn_instance(h, x, e)
    assert torch.isfinite(new_h).all()
    assert torch.isfinite(new_x).all()


def test_egnn_with_small_inputs(egnn_instance):
    """Test if the model handles very small input values (close to zero) without numerical instability."""
    num_nodes = 4
    num_edges = 3

    x = torch.full((num_nodes, 3), 1e-6, dtype=torch.float32)
    h = torch.full((num_nodes, 5), 1e-6, dtype=torch.float32)
    e = torch.randint(0, num_nodes, (2, num_edges))

    new_h, new_x = egnn_instance(h, x, e)
    assert torch.isfinite(new_h).all()
    assert torch.isfinite(new_x).all()


def test_egnn_with_zero_inputs(egnn_instance):
    """Test if the model can handle inputs being all zeros."""
    num_nodes = 4
    num_edges = 3

    h = torch.zeros((num_nodes, 5), dtype=torch.float32)
    x = torch.zeros((num_nodes, 3), dtype=torch.float32)
    e = torch.randint(0, num_nodes, (2, num_edges))

    new_h, new_x = egnn_instance(h, x, e)
    assert torch.isfinite(new_h).all()
    assert torch.isfinite(new_x).all()


def test_egnn_inf_check(egnn_instance):
    """Test if the model avoids producing infinities when edge distances are zero."""
    num_nodes = 4
    num_edges = 3

    h = torch.rand((num_nodes, 5), dtype=torch.float32)
    x = torch.zeros((num_nodes, 3), dtype=torch.float32)
    e = torch.randint(0, num_nodes, (2, num_edges))

    new_h, new_x = egnn_instance(h, x, e)
    assert torch.isfinite(new_h).all()
    assert torch.isfinite(new_x).all()


def test_egnn_zero_distances_stability(egnn_instance):
    """Test numerical stability when coordinates of connected nodes are identical."""
    num_nodes = 4
    h = torch.rand((num_nodes, 5), dtype=torch.float32)
    x = torch.zeros((num_nodes, 3), dtype=torch.float32)
    e = torch.stack([torch.arange(num_nodes), torch.arange(num_nodes)])

    new_h, new_x = egnn_instance(h, x, e)
    assert torch.isfinite(new_h).all()
    assert torch.isfinite(new_x).all()


def test_egnn_translation_equivariance(egnn_instance):
    """Test translation equivariance."""
    num_nodes = 4
    num_edges = 3

    x = torch.rand(num_nodes, 3)
    h = torch.rand(num_nodes, 5)
    e = torch.randint(0, num_nodes, (2, num_edges))
    t = torch.rand(1, 3)

    new_h1, new_x1 = egnn_instance(h, x, e)
    new_x1 = new_x1 + t
    new_h2, new_x2 = egnn_instance(h, x + t, e)

    assert torch.allclose(new_h1, new_h2)
    assert torch.allclose(new_x1, new_x2)


def test_egnn_rotation_equivariance(egnn_instance):
    """Test rotation equivariance."""
    num_nodes = 4
    num_edges = 3

    x = torch.rand(num_nodes, 3)
    h = torch.rand(num_nodes, 5)
    e = torch.randint(0, num_nodes, (2, num_edges))

    q = torch.randn(4)
    q /= q.norm()
    q0, q1, q2, q3 = q
    R = torch.tensor([
        [1 - 2 * (q2 ** 2 + q3 ** 2), 2 * (q1 * q2 - q0 * q3), 2 * (q1 * q3 + q0 * q2)],
        [2 * (q1 * q2 + q0 * q3), 1 - 2 * (q1 ** 2 + q3 ** 2), 2 * (q2 * q3 - q0 * q1)],
        [2 * (q1 * q3 - q0 * q2), 2 * (q2 * q3 + q0 * q1), 1 - 2 * (q1 ** 2 + q2 ** 2)],
    ])

    new_h1, new_x1 = egnn_instance(h, x, e)
    new_x1 = torch.matmul(new_x1, R.T)
    new_h2, new_x2 = egnn_instance(h, torch.matmul(x, R.T), e)

    assert torch.allclose(new_h1, new_h2)
    assert torch.allclose(new_x1, new_x2)


def test_complete_local_frame_egnn_invalid_num_layers():
    with pytest.raises(ValueError, match="num_layers must be greater than 0"):
        CompleteLocalFrameEGNN(dim_features=8, num_layers=0)


def test_complete_local_frame_egcl_variants():
    h = torch.rand(5, 8)
    x = torch.rand(5, 3)
    e = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 4]], dtype=torch.int64)

    layer_no_eq = CompleteLocalFrameEGCL(dim_h=8, equivariant_update=False, invariant_update=True)
    nh, nx = layer_no_eq(h, x, e)
    assert torch.equal(nx, x)
    assert nh.shape == h.shape

    layer_no_inv = CompleteLocalFrameEGCL(dim_h=8, equivariant_update=True, invariant_update=False)
    nh, nx = layer_no_inv(h, x, e)
    assert torch.equal(nh, h)
    assert nx.shape == x.shape


def test_complete_local_frame_egnn_equivariance_and_zero_distance(clf_egnn_instance):
    torch.manual_seed(7)
    x = torch.randn(6, 3)
    h = torch.randn(6, 8)
    e = torch.tensor([[0, 1, 2, 3, 4, 5], [1, 2, 3, 4, 5, 0]], dtype=torch.int64)

    # Default center_batch=False (m=0) is strictly SO(3)-equivariant around CA origin (0,0,0)
    q = torch.tensor([0.5, -0.5, 0.5, 0.5])
    q0, q1, q2, q3 = q
    rot = torch.tensor([
        [1 - 2 * (q2 ** 2 + q3 ** 2), 2 * (q1 * q2 - q0 * q3), 2 * (q1 * q3 + q0 * q2)],
        [2 * (q1 * q2 + q0 * q3), 1 - 2 * (q1 ** 2 + q3 ** 2), 2 * (q2 * q3 - q0 * q1)],
        [2 * (q1 * q3 - q0 * q2), 2 * (q2 * q3 + q0 * q1), 1 - 2 * (q1 ** 2 + q2 ** 2)],
    ])
    nh_r1, nx_r1 = clf_egnn_instance(h, x, e)
    nh_r2, nx_r2 = clf_egnn_instance(h, x @ rot.T, e)
    assert torch.allclose(nh_r1, nh_r2, atol=1e-5)
    assert torch.allclose(nx_r1 @ rot.T, nx_r2, atol=1e-5)

    # Legacy center_batch=True preserves global translation equivariance
    clf_centered = CompleteLocalFrameEGNN(dim_features=8, num_layers=3, center_batch=True)
    t = torch.tensor([[5.0, -3.0, 2.5]])
    nh1, nx1 = clf_centered(h, x, e)
    nh2, nx2 = clf_centered(h, x + t, e)
    assert torch.allclose(nh1, nh2, atol=1e-5)
    assert torch.allclose(nx1 + t, nx2, atol=1e-5)

    # Zero-distance stability (forward AND backward gradients must stay finite, no 1/0 NaN)
    x_zero = torch.zeros_like(x, requires_grad=True)
    nh_z, nx_z = clf_egnn_instance(h, x_zero, e)
    assert torch.isfinite(nh_z).all()
    assert torch.isfinite(nx_z).all()
    (nh_z.sum() + nx_z.sum()).backward()
    assert x_zero.grad is not None
    assert torch.isfinite(x_zero.grad).all()


def test_complete_local_frame_egnn_batch_independence_and_target_mask(clf_egnn_instance):
    """Default center_batch=False makes disconnected graphs strictly batch-size independent."""
    torch.manual_seed(11)
    x1 = torch.randn(3, 3)
    x2 = torch.randn(3, 3)
    x_base = torch.cat([x1, x2], dim=0)
    h = torch.randn(6, 8)
    e1 = torch.tensor([[0, 0, 1, 1, 2, 2], [1, 2, 0, 2, 0, 1]], dtype=torch.int64)
    e_both = torch.cat([e1, e1 + 3], dim=1)

    _, out_single = clf_egnn_instance(h[:3], x1, e1)
    _, out_batched = clf_egnn_instance(h, x_base, e_both)
    assert torch.allclose(out_single, out_batched[:3], atol=1e-5)

    # Shifting graph 2 cannot perturb graph 1
    x_shifted_g2 = torch.cat([x1, x2 + torch.tensor([[10.0, 0.0, 0.0]])], dim=0)
    _, out_shifted_g2 = clf_egnn_instance(h, x_shifted_g2, e_both)
    assert torch.allclose(out_batched[:3], out_shifted_g2[:3], atol=1e-5)

    # Final-layer target_mask pruning must produce identical updates on masked nodes
    target_mask = torch.tensor([[1], [1], [0], [1], [0], [0]], dtype=torch.int64)
    _, out_pruned = clf_egnn_instance(h, x_base, e_both, target_mask=target_mask)
    active = target_mask.squeeze(-1) == 1
    assert torch.allclose(out_pruned[active], out_batched[active], atol=1e-5)


def test_complete_local_frame_egnn_dynamo_no_graph_breaks_and_exact_mask(clf_egnn_instance, monkeypatch, tmp_path):
    """C-05: CompleteLocalFrameEGNN with target_mask compiles with 0 graph breaks and exact active outputs."""
    clf_egnn_instance.eval()
    torch.manual_seed(17)
    h = torch.randn(8, 8)
    x = torch.randn(8, 3)
    e = torch.tensor(
        [[0, 0, 1, 1, 2, 2, 3, 4, 5, 6], [1, 2, 0, 2, 0, 1, 4, 3, 6, 7]],
        dtype=torch.int64,
    )
    mask = torch.tensor([[1], [1], [0], [1], [0], [1], [0], [0]], dtype=torch.int64)
    active = mask.squeeze(-1) == 1

    with torch.inference_mode():
        h_eager, x_eager = clf_egnn_instance(h, x, e, target_mask=mask)
        _, x_unmasked = clf_egnn_instance(h, x, e, target_mask=None)
        assert torch.equal(x_eager[active], x_unmasked[active])

        # Verify final CompleteLocalFrameEGCL leaves non-target nodes strictly unchanged
        last_layer = clf_egnn_instance.layers[-1]
        _, x_last = last_layer(h_eager, x, e, target_mask=mask)
        assert torch.equal(x_last[~active], x[~active])

    explanation = torch._dynamo.explain(clf_egnn_instance)(h, x, e, target_mask=mask)
    assert explanation.graph_break_count == 0, explanation.break_reasons

    # Verify torch.compile(dynamic=True) across varying node/edge shapes.
    # Always verify full Dynamo + AOTAutograd symbolic tracing via aot_eager (cross-platform),
    # and also verify inductor when setuptools + POSIX C++ toolchain are available.
    import importlib.util
    import sys

    cache_dir = tmp_path / "inductor_cache"
    triton_dir = tmp_path / "triton_cache"
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(cache_dir))
    monkeypatch.setenv("TRITON_CACHE_DIR", str(triton_dir))

    backends = ["aot_eager"]
    if sys.platform != "win32" and importlib.util.find_spec("setuptools") is not None:
        backends.append("inductor")

    h2 = torch.randn(10, 8)
    x2 = torch.randn(10, 3)
    e2 = torch.tensor([[0, 1, 2, 8, 9], [1, 2, 0, 9, 8]], dtype=torch.int64)
    mask2 = torch.tensor([[1], [0], [1], [0], [0], [0], [0], [0], [1], [0]], dtype=torch.int64)
    with torch.inference_mode():
        h2_e, x2_e = clf_egnn_instance(h2, x2, e2, target_mask=mask2)

    for backend in backends:
        compiled = torch.compile(clf_egnn_instance, dynamic=True, backend=backend)
        with torch.inference_mode():
            h_comp, x_comp = compiled(h, x, e, target_mask=mask)
            assert torch.allclose(h_comp, h_eager, atol=1e-5)
            assert torch.allclose(x_comp, x_eager, atol=1e-5)

            h2_c, x2_c = compiled(h2, x2, e2, target_mask=mask2)
            assert torch.allclose(h2_c, h2_e, atol=1e-5)
            assert torch.allclose(x2_c, x2_e, atol=1e-5)


def test_tiled_egnn_equivalence_with_hoisting_geom_blocks_and_bf16():
    """Tiled EGNN (b0 folding, w_all, l0_proj hoisting, 65536 geom block, 4096/8192 tiles, e_last, bf16) matches untiled EGCL."""
    import torch.nn.functional as F

    torch.manual_seed(101)
    egnn = CompleteLocalFrameEGNN(dim_features=16, num_layers=3)
    egnn.eval()

    num_nodes = 5000
    num_edges = 70000  # > _GEOM_BLOCK_EDGES (65536) and > _MLP_TILE_FP32 (4096) / _MLP_TILE_LOWP (8192)
    h = torch.randn(num_nodes, 16)
    x = torch.randn(num_nodes, 3)
    raw_e = torch.randint(0, num_nodes, (2, num_edges + 1000), dtype=torch.int64)
    e = raw_e[:, raw_e[0] != raw_e[1]][:, :num_edges]
    mask = (torch.arange(num_nodes) % 2 == 0).to(torch.int64).unsqueeze(-1)
    e_last = e[:, mask[e[0], 0] != 0]

    def _untiled_forward(h_in, x_in, e_in, *, target_mask=None, pruned_e_last=None):
        hc, xc = h_in, x_in
        last_idx = len(egnn.layers) - 1
        for idx, layer in enumerate(egnn.layers):
            is_last = idx == last_idx
            e_cur = pruned_e_last if (is_last and pruned_e_last is not None) else e_in
            l_mask = None if (is_last and pruned_e_last is not None) else (target_mask if is_last else None)
            hc, xc = layer(hc, xc, e_cur, target_mask=l_mask)
        return hc, xc

    with torch.inference_mode():
        assert egnn._can_use_tiled_inference()

        # 0. Exact atol=1e-5 fp32 equivalence on multi-tile (> 8192) graph
        h_s = torch.randn(800, 16)
        x_s = torch.randn(800, 3)
        raw_es = torch.randint(0, 800, (2, 9500), dtype=torch.int64)
        e_s = raw_es[:, raw_es[0] != raw_es[1]][:, :9000]
        mask_s = (torch.arange(800) % 2 == 0).to(torch.int64).unsqueeze(-1)
        h_ref_s, x_ref_s = _untiled_forward(h_s, x_s, e_s, target_mask=mask_s)
        h_til_s, x_til_s = egnn(h_s, x_s, e_s, target_mask=mask_s)
        assert torch.allclose(h_til_s, h_ref_s, atol=1e-5)
        assert torch.allclose(x_til_s, x_ref_s, atol=1e-5)

        # 1. fp32 without e_last + with Layer-0 static hoisting (l0_proj) across > 65536 geom block
        h_ref, x_ref = _untiled_forward(h, x, e, target_mask=mask)
        h_tiled, x_tiled = egnn(h, x, e, target_mask=mask)
        assert torch.allclose(h_tiled, h_ref, atol=1e-5)
        assert torch.allclose(x_tiled, x_ref, atol=2e-5)

        packed = egnn._get_tiled_weights(x.device, h.dtype)
        eq_w0, inv_w0 = packed[0]
        l0_proj = F.linear(h, eq_w0.w_all)
        if eq_w0.b0 is not None:
            l0_proj[:, :16].add_(eq_w0.b0)
        if inv_w0 is not None and inv_w0.b0 is not None:
            l0_proj[:, 32:48].add_(inv_w0.b0)
        h_hoist, x_hoist = egnn(h, x, e, target_mask=mask, l0_proj=l0_proj)
        assert torch.allclose(h_hoist, h_ref, atol=1e-5)
        assert torch.allclose(x_hoist, x_ref, atol=2e-5)

        # 2. fp32 with e_last edge pruning
        h_ref_p, x_ref_p = _untiled_forward(h, x, e, target_mask=mask, pruned_e_last=e_last)
        h_tiled_p, x_tiled_p = egnn(h, x, e, target_mask=mask, e_last=e_last, l0_proj=l0_proj)
        assert torch.allclose(h_tiled_p, h_ref_p, atol=1e-5)
        assert torch.allclose(x_tiled_p, x_ref_p, atol=2e-5)
        active = mask.squeeze(-1) != 0
        assert torch.allclose(x_tiled_p[active], x_ref[active], atol=2e-5)
        assert torch.allclose(x_tiled_p[~active], x_ref_p[~active], atol=2e-5)

        # 3. bf16 autocast (exercises _MLP_TILE_LOWP=8192 and pre-cast weights)
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            h_ref_bf, x_ref_bf = _untiled_forward(h, x, e, target_mask=mask, pruned_e_last=e_last)
            packed_bf = egnn._get_tiled_weights(x.device, torch.bfloat16)
            eq_w0_bf, inv_w0_bf = packed_bf[0]
            l0_proj_bf = F.linear(h.to(torch.bfloat16), eq_w0_bf.w_all)
            if eq_w0_bf.b0 is not None:
                l0_proj_bf[:, :16].add_(eq_w0_bf.b0)
            if inv_w0_bf is not None and inv_w0_bf.b0 is not None:
                l0_proj_bf[:, 32:48].add_(inv_w0_bf.b0)
            h_t_bf, x_t_bf = egnn(h, x, e, target_mask=mask, e_last=e_last, l0_proj=l0_proj_bf)
        assert torch.isfinite(h_t_bf).all() and torch.isfinite(x_t_bf).all()
        assert torch.allclose(h_t_bf, h_ref_bf, rtol=5e-2, atol=5e-2)
        assert (x_t_bf - x_ref_bf).abs().mean() < 1e-2
        assert torch.allclose(x_t_bf, x_ref_bf, rtol=5e-2, atol=0.2)
