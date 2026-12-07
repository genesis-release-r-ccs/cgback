import logging
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
import torch

import cgback
import cgback.backmapper as backmapper_mod
import cgback.refinement as refinement_mod
from cgback import BackmapConfig, Backmapper, MinimizationConfig, RefinementConfig, check_quality
from cgback.clash import find_clashes
from cgback.hydrogen import find_incorrect_chiral_centers, find_peptide_geometry_errors
from cgback.minimization import MinimizationResult
from cgback.penetration import (
    build_ring_neighbor_list,
    find_penetrations,
    find_residues_with_rings,
    initialize_ring_descriptors,
)
from cgback.schedulers import CosineScheduler
from cgback.system import HetatmRecord, System
from cgback.topology import BACKBONE_ATOM_TYPE_ENCODER, RESIDUE_TYPE_ENCODER

DATA_DIR = Path(__file__).parent / "data"


def _assert_pdb_matches(out_path: Path, ref_path: Path, abs_tol: float) -> None:
    out_lines = out_path.read_text(encoding="utf-8").splitlines()
    ref_lines = ref_path.read_text(encoding="utf-8").splitlines()
    assert len(out_lines) == len(ref_lines)
    for out, ref in zip(out_lines, ref_lines, strict=True):
        if out.startswith("ATOM"):
            assert out[:30] == ref[:30]
            assert math.isclose(float(out[30:38].strip()), float(ref[30:38].strip()), abs_tol=abs_tol)
            assert math.isclose(float(out[38:46].strip()), float(ref[38:46].strip()), abs_tol=abs_tol)
            assert math.isclose(float(out[46:54].strip()), float(ref[46:54].strip()), abs_tol=abs_tol)
            assert out[54:] == ref[54:]
        else:
            assert out == ref


def _assert_cif_matches(out_path: Path, ref_path: Path, abs_tol: float) -> None:
    out_lines = out_path.read_text(encoding="utf-8").splitlines()
    ref_lines = ref_path.read_text(encoding="utf-8").splitlines()
    assert len(out_lines) == len(ref_lines)
    for out, ref in zip(out_lines, ref_lines, strict=True):
        if out.startswith("ATOM"):
            out_toks = out.split()
            ref_toks = ref.split()
            assert len(out_toks) == len(ref_toks)
            assert out_toks[:10] == ref_toks[:10]
            for c_idx in (10, 11, 12):
                assert math.isclose(float(out_toks[c_idx]), float(ref_toks[c_idx]), abs_tol=abs_tol)
            assert out_toks[13:] == ref_toks[13:]
        else:
            assert out == ref


def _assert_physical_invariants(out_path: Path, *, check_clashes: bool = True) -> None:
    system = cgback.load(out_path)
    q = check_quality(system, check_clashes=check_clashes)
    assert q.num_ring_penetrations == 0
    assert q.num_chirality_errors == 0
    if check_clashes:
        assert q.num_clashes == 0
        assert q.num_peptide_errors == 0

    c_slot = BACKBONE_ATOM_TYPE_ENCODER["C"]
    n_slot = BACKBONE_ATOM_TYPE_ENCODER["N"]
    for i in range(len(system) - 1):
        if system.chain_ids[i] == system.chain_ids[i + 1]:
            c_coord = system.heavy_coordinates[i, c_slot]
            n_coord = system.heavy_coordinates[i + 1, n_slot]
            if np.isfinite(c_coord).all() and np.isfinite(n_coord).all():
                dist = float(np.linalg.norm(n_coord - c_coord))
                assert 1.15 <= dist <= 1.55, f"Bad C[{i}]-N[{i + 1}] distance: {dist:.3f}"


def test_backmapper_config_initialization():
    cfg = BackmapConfig(model="S", device="cpu", seed=42)
    bm = Backmapper(config=cfg)
    assert bm.config == cfg
    assert bm.model is None  # lazy loading


GOLDEN_CASES = [
    pytest.param("cg_2lcn.pdb", "aa_2lcn.pdb", {}, 1e-2, True, id="default_2lcn"),
    pytest.param("cg_2lcn.pdb", "aa_2lcn_model_s.pdb", {"model": "S"}, 1e-2, True, id="model_s"),
    pytest.param("cg_2lcn.pdb", "aa_2lcn_model_m.pdb", {"model": "M"}, 1e-2, True, id="model_m"),
    pytest.param("cg_2lcn.pdb", "aa_2lcn_model_l.pdb", {"model": "L"}, 1e-2, True, id="model_l"),
    pytest.param("cg_1yiw.cif", "aa_1yiw.cif", {"model": "S"}, 1e-2, True, id="cif_format"),
    pytest.param(
        "cg_1a0s.pdb",
        "aa_1a0s.pdb",
        {"refinement": RefinementConfig(check_clashes=False)},
        1e-2,
        False,
        id="ring_penetration_1a0s",
    ),
    pytest.param(
        "cg_2lcn.pdb", "aa_2lcn_seed_0.pdb", {"model": "S", "seed": 0}, 1e-2, True, id="seed_0"
    ),
    pytest.param(
        "cg_2lcn.pdb", "aa_2lcn_seed_1.pdb", {"model": "S", "seed": 1}, 1e-2, True, id="seed_1"
    ),
    pytest.param(
        "aa_2lcn.pdb",
        "aa_2lcn.pdb",
        {
            "skip_sampling": True,
            "skip_add_hydrogen": True,
            "refinement": RefinementConfig(enabled=False),
        },
        1e-3,
        True,
        id="skip_all",
    ),
    pytest.param("aa_2lcn.pdb", "aa_2lcn.pdb", {}, 1e-3, True, id="identity"),
    pytest.param(
        "aa_ignore.pdb", "aa_ignore.pdb", {"ignore_existing": True}, 1e-2, True, id="ignore_aa"
    ),
    pytest.param(
        "cg_ignore.pdb", "aa_ignore.pdb", {"ignore_existing": True}, 1e-2, True, id="ignore_cg"
    ),
    pytest.param("cg_partial.pdb", "aa_partial.pdb", {}, 1e-2, True, id="partial"),
    pytest.param(
        "aa_1a0s_with_penetration.pdb",
        "aa_1a0s_without_penetration.pdb",
        {"refinement": RefinementConfig(check_clashes=False)},
        1e-2,
        False,
        id="fix_aa_penetration",
    ),
    pytest.param("cg_his.pdb", "aa_his.pdb", {}, 1e-2, True, id="histidine_variants"),
]


@pytest.mark.parametrize(
    ("inp_name", "ref_name", "kwargs", "abs_tol", "check_clashes"),
    GOLDEN_CASES,
)
def test_cgback_golden_regression(tmp_path, inp_name, ref_name, kwargs, abs_tol, check_clashes):
    inp_file = DATA_DIR / inp_name
    ref_file = DATA_DIR / ref_name
    out_file = tmp_path / f"out{ref_file.suffix}"

    app = Backmapper(device="cpu", **kwargs)
    app.backmap_file(inp_file, out_file)

    if ref_file.suffix == ".cif":
        _assert_cif_matches(out_file, ref_file, abs_tol)
    else:
        _assert_pdb_matches(out_file, ref_file, abs_tol)

    _assert_physical_invariants(out_file, check_clashes=check_clashes)


def test_1a0s_full_clash_fixing_invariants(tmp_path):
    out_file = tmp_path / "aa_1a0s_full.pdb"
    app = Backmapper(model="M", device="cpu", seed=42)
    app.backmap_file(DATA_DIR / "cg_1a0s.pdb", out_file)
    _assert_physical_invariants(out_file, check_clashes=True)


def test_batch_size_one_no_chirality_collapse():
    """With center_batch=False (m=0), batch_size=1 achieves clean chirality on cg_2lcn."""
    sys_b1 = cgback.backmap(DATA_DIR / "cg_2lcn.pdb", model="S", device="cpu", batch_size=1, seed=42)
    sys_b1024 = cgback.backmap(DATA_DIR / "cg_2lcn.pdb", model="S", device="cpu", batch_size=1024, seed=42)
    assert sys_b1.check_quality().is_clean
    assert sys_b1024.check_quality().is_clean


def test_fix_structure_draws_fresh_noise_across_iterations(monkeypatch):
    system = cgback.load(DATA_DIR / "aa_1a0s_with_penetration.pdb")
    app = Backmapper(model="S", device="cpu", seed=42)

    system.heavy_coordinates[0, 5] = system.heavy_coordinates[2, 5]
    captured_noise = []
    orig_denoise = app._denoise_dataset_streaming

    def spy_denoise(dataset, *, model, **kwargs):
        item = dataset[0]
        captured_noise.append(item.xw[: int(item.num_h)].clone())
        return orig_denoise(dataset, model=model, **kwargs)

    monkeypatch.setattr(app, "_denoise_dataset_streaming", spy_denoise)

    orig_update_clashes = refinement_mod.update_clashes
    call_count = {"n": 0}

    def wrapped_update_clashes(*args, **kwargs):
        call_count["n"] += 1
        res = orig_update_clashes(*args, **kwargs)
        if call_count["n"] == 1:
            return [(0, 2)]
        return res

    monkeypatch.setattr(refinement_mod, "update_clashes", wrapped_update_clashes)
    app.backmap(system, skip_sampling=True, skip_add_hydrogen=True, inplace=True)

    assert len(captured_noise) >= 2
    assert not torch.equal(captured_noise[0], captured_noise[1])


def test_fix_structure_reuses_primary_model_and_restores_timesteps(monkeypatch):
    app = Backmapper(model="S", num_timesteps=5, device="cpu", seed=42)
    app._ensure_primary_model()
    assert app.model is not None
    assert app.model.num_timesteps == 5

    load_calls = []
    orig_load = cgback.backmapper.load_diffuser_model

    def spy_load(*args, **kwargs):
        load_calls.append(args)
        return orig_load(*args, **kwargs)

    monkeypatch.setattr(cgback.backmapper, "load_diffuser_model", spy_load)

    observed_fix_timesteps = []
    orig_denoise = app._denoise_dataset_streaming

    def spy_denoise(dataset, *, model, **kwargs):
        observed_fix_timesteps.append(model.num_timesteps)
        assert model is app.model
        return orig_denoise(dataset, model=model, **kwargs)

    monkeypatch.setattr(app, "_denoise_dataset_streaming", spy_denoise)

    system = cgback.load(DATA_DIR / "aa_1a0s_with_penetration.pdb")
    app.backmap(
        system,
        skip_sampling=True,
        skip_add_hydrogen=True,
        refinement=RefinementConfig(check_clashes=False),
        inplace=True,
    )

    assert load_calls == []
    assert observed_fix_timesteps and all(t == 20 for t in observed_fix_timesteps)
    assert app.model.num_timesteps == 5

    # Even if an error occurs mid-refinement, finally restores timesteps
    def fail_denoise(dataset, *, model, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(app, "_denoise_dataset_streaming", fail_denoise)
    system2 = cgback.load(DATA_DIR / "aa_1a0s_with_penetration.pdb")
    with pytest.raises(RuntimeError, match="boom"):
        app.backmap(
            system2,
            skip_sampling=True,
            skip_add_hydrogen=True,
            refinement=RefinementConfig(check_clashes=False),
            inplace=True,
        )
    assert app.model.num_timesteps == 5


def test_fix_structure_caches_separate_fix_model_without_clobbering_primary():
    app = Backmapper(
        model="S",
        device="cpu",
        seed=42,
        refinement=RefinementConfig(model="M"),
    )
    sys1 = cgback.load(DATA_DIR / "cg_2lcn.pdb")
    app.backmap(sys1, inplace=True)
    primary_model = app.model
    assert primary_model is not None
    assert primary_model.num_layers == 2
    assert app._fix_model is not None
    assert app._fix_model is not primary_model
    assert app._fix_model.num_layers == 3

    cached_fix_model = app._fix_model
    sys2 = cgback.load(DATA_DIR / "cg_2lcn.pdb")
    app.backmap(sys2, inplace=True)
    assert app._fix_model is cached_fix_model
    assert app.model is primary_model


def test_fix_structure_warns_on_unsolved_clashes_at_max_iterations(caplog):
    logger = logging.getLogger("cgback.test.unsolved_clashes")
    logger.setLevel(logging.INFO)
    app = Backmapper(
        model="S",
        device="cpu",
        seed=42,
        refinement=RefinementConfig(max_iterations=0),
        logger=logger,
    )
    system = cgback.load(DATA_DIR / "aa_2lcn.pdb")
    system.heavy_coordinates[0, 5] = np.array([0.0, 0.0, 0.0], dtype=np.float32)
    system.heavy_coordinates[5, 5] = np.array([0.1, 0.0, 0.0], dtype=np.float32)

    with caplog.at_level(logging.WARNING, logger="cgback.test.unsolved_clashes"):
        app.backmap(system, skip_sampling=True, skip_add_hydrogen=True, inplace=True)

    assert "Maximum refinement iterations" in caplog.text
    assert "clashes" in caplog.text


def test_fix_structure_incremental_matches_full_system():
    system = cgback.load(DATA_DIR / "cg_1a0s.pdb")
    app = Backmapper(model="S", device="cpu", seed=42)
    app.backmap(system, inplace=True)

    ring_indexes = find_residues_with_rings(system)
    ring_nl = build_ring_neighbor_list(system, ring_indexes)
    ring_ds = initialize_ring_descriptors(system, ring_indexes)
    assert find_penetrations(system, ring_ds, ring_nl) == []
    assert find_incorrect_chiral_centers(system)[1] == 0
    assert find_clashes(system) == []
    assert find_peptide_geometry_errors(system) == []


def test_fix_structure_handles_hetatm_clash(caplog):
    logger = logging.getLogger("cgback.test.hetatm_clash")
    logger.setLevel(logging.DEBUG)
    app = Backmapper(
        model="S",
        device="cpu",
        seed=42,
        refinement=RefinementConfig(max_iterations=1),
        logger=logger,
    )
    system = System(
        chain_ids=np.array([0], dtype=np.uint32),
        residue_types=np.array([RESIDUE_TYPE_ENCODER["ALA"]], dtype=np.uint8),
        loc_types=np.array([0b11], dtype=np.uint8),
        heavy_coordinates=np.full((1, 15, 3), np.nan, dtype=np.float32),
        hydrogen_coordinates=np.full((1, 16, 3), np.nan, dtype=np.float32),
        heavy_mask=np.array([True], dtype=bool),
        hydrogen_mask=np.array([True], dtype=bool),
        hetatm_records=[
            HetatmRecord("ZN", " ", "ZN", "A", 10, " ", 2.0, 0.0, 0.0, element="ZN")
        ],
        hetatm_coordinates=np.array([[2.0, 0.0, 0.0]], dtype=np.float32),
    )
    system.heavy_coordinates[0, 0] = np.array([-1.4, 0.0, 0.0], dtype=np.float32)
    system.heavy_coordinates[0, 1] = np.array([0.0, 0.0, 0.0], dtype=np.float32)
    system.heavy_coordinates[0, 2] = np.array([0.5, 1.4, 0.0], dtype=np.float32)
    system.heavy_coordinates[0, 3] = np.array([1.7, 1.5, 0.0], dtype=np.float32)
    system.heavy_coordinates[0, 4] = np.array([-0.2, 2.4, 0.0], dtype=np.float32)
    system.heavy_coordinates[0, 5] = np.array([1.5, 0.0, 0.0], dtype=np.float32)

    with caplog.at_level(logging.DEBUG, logger="cgback.test.hetatm_clash"):
        app.backmap(system, skip_sampling=True, skip_add_hydrogen=True, inplace=True)

    assert "Clash between ALA:0 and HETATM" in caplog.text


def test_c01_thread_safe_backmapper_and_diffuser_sample_override():
    sys_partial = cgback.load(DATA_DIR / "cg_partial.pdb")

    # 1. Concurrent runs with num_timesteps=5 and seed=None (shared model timestep switching)
    bm_rand = Backmapper(model="S", num_timesteps=5, device="cpu", seed=None)

    def _run_rand(_i: int):
        out, rep = bm_rand.backmap_with_report(sys_partial)
        return out.check_quality().is_clean, rep.model

    with ThreadPoolExecutor(max_workers=4) as pool:
        results_rand = list(pool.map(_run_rand, range(6)))
    assert all(clean and m == "S" for clean, m in results_rand)
    assert bm_rand.model is not None and bm_rand.model.num_timesteps == 5

    # 2. Concurrent runs with shared instance generator (seed=42)
    bm_det = Backmapper(model="S", device="cpu", seed=42)

    def _run_det(_i: int):
        out, rep = bm_det.backmap_with_report(sys_partial)
        return out.check_quality().is_clean, np.isfinite(out.heavy_coordinates[:, :4]).all(), rep.seed

    with ThreadPoolExecutor(max_workers=4) as pool:
        results_det = list(pool.map(_run_det, range(6)))
    assert all(clean and fin and s == 42 for clean, fin, s in results_det)

    # 3. Diffuser.sample supports explicit num_timesteps / scheduler without mutating self
    model = bm_det.model
    assert model is not None
    orig_steps = model.num_timesteps
    orig_sched = model.scheduler
    alt_sched = CosineScheduler(num_timesteps=4)
    from cgback.dataloader import collate_fn
    from cgback.dataset import ProteinDataset

    ds = ProteinDataset(sys_partial, cutoff=8.0, indexes=[0], generator=torch.Generator().manual_seed(1))
    batch = collate_fn([ds[0]])
    out_alt = model.sample(
        batch,
        device="cpu",
        num_timesteps=4,
        scheduler=alt_sched,
        generator=torch.Generator().manual_seed(2),
    )
    assert torch.isfinite(out_alt.xw).all()
    assert model.num_timesteps == orig_steps
    assert model.scheduler is orig_sched


def test_c03_per_call_refinement_model_override():
    bm = Backmapper(model="S", device="cpu", seed=42)
    sys_in = cgback.load(DATA_DIR / "cg_2lcn.pdb")
    out, rep = bm.backmap_with_report(sys_in, refinement=RefinementConfig(model="L"))
    assert out.check_quality().is_clean
    assert rep.fix_model == "L"
    assert bm._fix_model is not None
    assert bm._fix_model.num_layers == 4
    assert bm.model is not None and bm.model.num_layers == 2


def test_c05_compile_model_varying_batch_sizes(monkeypatch, tmp_path):
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(tmp_path / "inductor"))
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "triton"))
    bm = Backmapper(model="S", device="cpu", seed=42, compile_model=True)
    out_small = bm.backmap(cgback.load(DATA_DIR / "cg_partial.pdb"))
    out_larger = bm.backmap(cgback.load(DATA_DIR / "cg_2lcn.pdb"))
    assert out_small.check_quality().is_clean
    assert out_larger.check_quality().is_clean


def test_c05_compile_model_backend_error_falls_back_to_eager(monkeypatch, caplog):
    def _failing_compile(mod, **_kwargs):
        def _boom(*_args, **_kw):
            raise ModuleNotFoundError("No module named 'setuptools'")

        return _boom

    monkeypatch.setattr(torch, "compile", _failing_compile)
    logger = logging.getLogger("cgback.test.compile_fallback")
    bm = Backmapper(model="S", device="cpu", seed=42, compile_model=True, logger=logger)
    with caplog.at_level(logging.WARNING, logger="cgback.test.compile_fallback"):
        out = bm.backmap(cgback.load(DATA_DIR / "cg_partial.pdb"))
    assert out.check_quality().is_clean
    assert "falling back to eager mode" in caplog.text


def test_c07_post_minimization_check_quality_fresh_ca_tree(monkeypatch):
    monkeypatch.setattr(backmapper_mod, "_resolve_openmm_enabled", lambda: True)
    monkeypatch.setattr(
        backmapper_mod,
        "minimize_energy",
        lambda *a, **kw: MinimizationResult(initial_energy_kj=10.0, final_energy_kj=5.0, platform="CPU"),
    )

    seen_ca_trees = []
    orig_check_quality = backmapper_mod.check_quality

    def spy_check_quality(system, **kwargs):
        seen_ca_trees.append(kwargs.get("ca_tree"))
        return orig_check_quality(system, **kwargs)

    monkeypatch.setattr(backmapper_mod, "check_quality", spy_check_quality)

    sys_aa = cgback.load(DATA_DIR / "aa_2lcn.pdb")
    bm = Backmapper(model="S", device="cpu", seed=42, skip_sampling=True, refinement=RefinementConfig(enabled=False))

    seen_ca_trees.clear()
    bm.backmap_with_report(sys_aa, minimization=MinimizationConfig(enabled=True, ca_restraint="free"))
    assert seen_ca_trees[-1] is None

    seen_ca_trees.clear()
    bm.backmap_with_report(sys_aa, minimization=MinimizationConfig(enabled=True, ca_restraint="frozen"))
    assert seen_ca_trees[-1] is None  # refinement disabled -> initial ca_tree was None

    bm_ref = Backmapper(model="S", device="cpu", seed=42, skip_sampling=True)
    seen_ca_trees.clear()
    bm_ref.backmap_with_report(sys_aa, minimization=MinimizationConfig(enabled=True, ca_restraint="frozen"))
    assert seen_ca_trees[-1] is not None

    seen_ca_trees.clear()
    bm_ref.backmap_with_report(sys_aa, minimization=MinimizationConfig(enabled=True, ca_restraint="free"))
    assert seen_ca_trees[-1] is None


def test_c09_warm_start_incomplete_cb_falls_back_to_noise(monkeypatch):
    prev = cgback.load(DATA_DIR / "aa_2lcn.pdb")
    # Residue 1 is TRP (has CB at slot 5); corrupt CB to NaN while keeping N/CA finite
    prev.heavy_coordinates[1, 5] = np.nan
    curr = cgback.load(DATA_DIR / "cg_2lcn.pdb")

    bm = Backmapper(model="S", device="cpu", seed=42)
    seen_warm = []
    orig_denoise = bm._denoise_dataset_streaming

    def spy_denoise(dataset, **kwargs):
        seen_warm.append((kwargs.get("warm_start_noise"), kwargs.get("start_timestep")))
        return orig_denoise(dataset, **kwargs)

    monkeypatch.setattr(bm, "_denoise_dataset_streaming", spy_denoise)
    out, _ = bm.backmap_with_report(curr, warm_start_from=prev, warm_start_step=8)
    assert seen_warm[0] == (False, None)
    assert out.check_quality().is_clean
    assert np.isfinite(out.heavy_coordinates[1, 5]).all()


def test_c10_backmap_file_num_samples_preserves_base_seed_and_aggregates_warnings(monkeypatch, tmp_path):
    bm = Backmapper(model="S", device="cpu", seed=100)
    orig_bwr = bm.backmap_with_report
    counter = {"k": 0}

    def wrapped_bwr(system, **kwargs):
        res, rep = orig_bwr(system, **kwargs)
        counter["k"] += 1
        rep.warnings.append(f"sample_warn_{counter['k']}")
        return res, rep

    monkeypatch.setattr(bm, "backmap_with_report", wrapped_bwr)
    out_pdb = tmp_path / "ensemble.pdb"
    bm.backmap_file(DATA_DIR / "cg_partial.pdb", out_pdb, seed=50, num_samples=3)
    assert bm.last_report is not None
    assert bm.last_report.seed == 50
    assert bm.last_report.num_frames == 3
    assert bm.last_report.warnings == ["sample_warn_1", "sample_warn_2", "sample_warn_3"]


def test_c01_concurrent_warm_start_and_refinement_timesteps_race():
    sys_cg = cgback.load(DATA_DIR / "cg_partial.pdb")
    sys_aa = cgback.load(DATA_DIR / "aa_partial.pdb")
    bm = Backmapper(model="S", num_timesteps=5, device="cpu", seed=None)
    bm._ensure_primary_model()
    assert bm.model is not None and bm.model.num_timesteps == 5

    observed_start_steps: list[int] = []
    orig_denoise = bm._denoise_dataset_streaming

    def spy_denoise(dataset, *, model, start_timestep=None, **kwargs):
        if start_timestep is not None:
            observed_start_steps.append(int(start_timestep))
        return orig_denoise(dataset, model=model, start_timestep=start_timestep, **kwargs)

    bm._denoise_dataset_streaming = spy_denoise  # type: ignore[method-assign]

    def _worker(i: int):
        if i % 2 == 0:
            # Concurrent primary sampling with warm_start_step=8 > num_timesteps=5
            out, _ = bm.backmap_with_report(
                sys_cg,
                seed=i + 1,
                warm_start_from=sys_aa,
                warm_start_step=8,
                refinement=RefinementConfig(enabled=False),
            )
            return bool(np.isfinite(out.heavy_coordinates[:, :4]).all())
        # Concurrent refinement temporarily switching fix_model.num_timesteps to 20
        bad = sys_aa.clone()
        bad.heavy_coordinates[0, 5] = bad.heavy_coordinates[2, 5]
        out, _ = bm.backmap_with_report(bad, seed=i + 100, skip_sampling=True)
        return out.check_quality().is_clean

    with ThreadPoolExecutor(max_workers=4) as pool:
        outcomes = list(pool.map(_worker, range(8)))

    assert all(outcomes)
    assert len(observed_start_steps) == 4
    assert all(1 <= s <= 5 for s in observed_start_steps)
    assert bm.model.num_timesteps == 5


def test_bug04_bug05_bug07_bug23_bug33_bug46_re01_re05_re07_re08_re09(monkeypatch, tmp_path, caplog):
    from cgback.exceptions import ConfigurationError, RefinementError
    from cgback.refinement import QualityReport
    from cgback.topology import BACKBONE_ATOM_TYPE_ENCODER

    # RE-08: Backmapper(config=cfg, model="S") honors explicit kwargs over cfg
    cfg_m = BackmapConfig(model="M", device="cpu", seed=11)
    bm_override = Backmapper(config=cfg_m, model="S", seed=42)
    assert bm_override.config.model == "S"
    assert bm_override.config.seed == 42

    # RE-05: seed=None does NOT mutate global PyTorch RNG
    torch.manual_seed(98765)
    state_before = torch.get_rng_state()
    bm_rand = Backmapper(model="S", device="cpu", seed=None)
    out_r1 = bm_rand.backmap(cgback.load(DATA_DIR / "cg_partial.pdb"))
    assert torch.equal(torch.get_rng_state(), state_before)
    assert np.isfinite(out_r1.heavy_coordinates[:, :4]).all()

    # BUG-33: fp16 on CPU warns and falls back to fp32 in BackmapReport
    bm_fp16 = Backmapper(model="S", device="cpu", precision="fp16", seed=42)
    _, rep_fp16 = bm_fp16.backmap_with_report(cgback.load(DATA_DIR / "cg_partial.pdb"))
    assert rep_fp16.precision == "fp32"
    assert any("fp16" in w and "fp32" in w for w in rep_fp16.warnings)

    # BUG-04: Isolated 1-residue (NTER|CTER) warns and terminates cleanly within stagnation guard
    sys_1res = System.from_ca_coords(np.array([[0.0, 0.0, 0.0]], dtype=np.float32), "A")
    _, rep_1res = Backmapper(model="S", device="cpu", seed=42, refinement=RefinementConfig(max_iterations=30)).backmap_with_report(sys_1res)
    assert any("isolated" in w.lower() for w in rep_1res.warnings)
    assert rep_1res.refinement_iterations <= 21

    # BUG-05: skip_sampling=True on CG input warns and still populates hydrogens during refinement
    sys_cg = cgback.load(DATA_DIR / "cg_partial.pdb")
    out_b05, rep_b05 = Backmapper(model="S", device="cpu", seed=42, skip_sampling=True).backmap_with_report(sys_cg)
    assert any("skip_sampling" in w for w in rep_b05.warnings)
    assert out_b05.num_hydrogen_atoms > 0

    # BUG-07: strict=True raises RefinementError even when refinement.enabled=False
    sys_pen = cgback.load(DATA_DIR / "aa_1a0s_with_penetration.pdb")
    bm_strict_off = Backmapper(
        model="S",
        device="cpu",
        seed=42,
        skip_sampling=True,
        skip_add_hydrogen=True,
        refinement=RefinementConfig(enabled=False, strict=True),
    )
    with pytest.raises(RefinementError):
        bm_strict_off.backmap(sys_pen)

    # BUG-23: skip_sampling + skip_add_hydrogen + refinement=False preserves pre-existing OXT on masked CTER
    sys_oxt = cgback.load(DATA_DIR / "aa_partial.pdb")
    oxt_slot = BACKBONE_ATOM_TYPE_ENCODER["OXT"]
    custom_oxt = np.array([99.0, 99.0, 99.0], dtype=np.float32)
    sys_oxt.heavy_coordinates[-1, oxt_slot] = custom_oxt
    sys_oxt.heavy_mask[-1] = True
    out_oxt = Backmapper(
        model="S",
        device="cpu",
        seed=42,
        skip_sampling=True,
        skip_add_hydrogen=True,
        refinement=RefinementConfig(enabled=False),
    ).backmap(sys_oxt)
    assert np.allclose(out_oxt.heavy_coordinates[-1, oxt_slot], custom_oxt)

    # BUG-46 & RE-01: warm_start_step clamping, validation, and warm_started=False on mismatch
    stage_events: list[tuple[str, dict]] = []
    bm_ws = Backmapper(model="S", num_timesteps=5, device="cpu", seed=42)
    sys_aa_2lcn = cgback.load(DATA_DIR / "aa_2lcn.pdb")
    sys_cg_2lcn = cgback.load(DATA_DIR / "cg_2lcn.pdb")
    _, rep_clamp = bm_ws.backmap_with_report(
        sys_cg_2lcn,
        warm_start_from=sys_aa_2lcn,
        warm_start_step=99,
        refinement=RefinementConfig(enabled=False),
        on_stage=lambda name, info: stage_events.append((name, info)),
    )
    assert rep_clamp.warm_start_step_used == 5
    assert any("clamping to 5" in w for w in rep_clamp.warnings)
    sample_ev = [info for name, info in stage_events if name == "sample"][0]
    assert sample_ev["warm_started"] is True and sample_ev["warm_start_step"] == 5

    # Mismatched warm_start_from (wrong residue count) -> warm_started=False
    stage_events.clear()
    _, rep_no_ws = bm_ws.backmap_with_report(
        sys_cg_2lcn,
        warm_start_from=sys_cg,  # 3 residues vs 19 residues -> align returns None
        warm_start_step=3,
        refinement=RefinementConfig(enabled=False),
        on_stage=lambda name, info: stage_events.append((name, info)),
    )
    sample_ev2 = [info for name, info in stage_events if name == "sample"][0]
    assert sample_ev2["warm_started"] is False and sample_ev2["warm_start_step"] is None

    for bad_ws in (0, -2, True, 1.5):
        with pytest.raises(ConfigurationError):
            bm_ws.backmap_with_report(sys_cg, warm_start_step=bad_ws)  # type: ignore[arg-type]

    # RE-01: backmap_trajectory with temporal_coherence=True and warm_start_step=None defaults to 8
    traj_in = tmp_path / "traj2.pdb"
    cgback.write_models([sys_cg, sys_cg.clone()], traj_in)
    _, rep_traj_ws = bm_ws.backmap_trajectory(
        traj_in, tmp_path / "traj2_out.pdb", temporal_coherence=True, warm_start_step=None
    )
    assert rep_traj_ws.warm_start_step_used == 5  # clamped from default 8 to num_timesteps=5

    # BUG-32: seed=2**64 - 1 with num_samples=2 wraps cleanly without OverflowError
    bm_max_seed = Backmapper(model="S", device="cpu", seed=(2**64 - 1))
    bm_max_seed.backmap_file(DATA_DIR / "cg_partial.pdb", tmp_path / "max_seed_ens.pdb", num_samples=2)

    # RE-07: _is_worse_quality preserves frame with unfixable CA clashes
    q_clean = QualityReport(num_residues=1, num_chains=1)
    q_ca = QualityReport(num_residues=1, num_chains=1, num_unfixable_ca_clashes=1)
    assert backmapper_mod._is_worse_quality(q_ca, q_clean) is True
    assert backmapper_mod._is_worse_quality(q_clean, q_ca) is False

    # RE-09: Multi-frame minimization_ran & mean energy aggregation
    monkeypatch.setattr(backmapper_mod, "_resolve_openmm_enabled", lambda: True)
    energies = iter([(100.0, -20.0), (200.0, -40.0)])
    monkeypatch.setattr(
        backmapper_mod,
        "minimize_energy",
        lambda *a, **kw: MinimizationResult(*next(energies), platform="CPU"),
    )
    bm_min_multi = Backmapper(
        model="S",
        device="cpu",
        seed=42,
        minimization=MinimizationConfig(enabled=True, device="cpu"),
    )
    _, rep_mm = bm_min_multi.backmap_trajectory(traj_in, tmp_path / "traj2_min.pdb")
    assert rep_mm.minimization_ran is True
    assert rep_mm.minimization_initial_energy_kj == pytest.approx(150.0)
    assert rep_mm.minimization_final_energy_kj == pytest.approx(-30.0)


def test_gate2_cg_hetatm_ace_nme_caps_without_before_residue_idx():
    from cgback.topology import (
        BACKBONE_ATOM_TYPE_ENCODER,
        HYDROGEN_ATOM_TYPE_ENCODER,
        RESIDUE_TYPE_DECODER,
    )

    sys_cg = cgback.load(DATA_DIR / "cg_2lcn.pdb")
    ca0 = sys_cg.heavy_coordinates[0, 1]
    ca1 = sys_cg.heavy_coordinates[1, 1]
    u_start = (ca0 - ca1) / np.linalg.norm(ca0 - ca1)
    ace_c = ca0 + 2.4 * u_start
    ace_ch3 = ace_c + 1.5 * u_start

    ca_last = sys_cg.heavy_coordinates[-1, 1]
    ca_prev = sys_cg.heavy_coordinates[-2, 1]
    u_end = (ca_last - ca_prev) / np.linalg.norm(ca_last - ca_prev)
    nme_n = ca_last + 2.4 * u_end
    nme_ch3 = nme_n + 1.5 * u_end

    sys_cg.chain_names = np.array(["A"] * len(sys_cg), dtype=object)
    sys_cg.hetatm_records = [
        HetatmRecord("CH3", " ", "ACE", "A", 0, " ", float(ace_ch3[0]), float(ace_ch3[1]), float(ace_ch3[2]), before_residue_idx=None),
        HetatmRecord("C", " ", "ACE", "A", 0, " ", float(ace_c[0]), float(ace_c[1]), float(ace_c[2]), before_residue_idx=None),
        HetatmRecord("N", " ", "NME", "A", 99, " ", float(nme_n[0]), float(nme_n[1]), float(nme_n[2]), before_residue_idx=None),
        HetatmRecord("CH3", " ", "NME", "A", 99, " ", float(nme_ch3[0]), float(nme_ch3[1]), float(nme_ch3[2]), before_residue_idx=None),
    ]
    sys_cg.hetatm_coordinates = np.asarray([ace_ch3, ace_c, nme_n, nme_ch3], dtype=np.float32)

    out, rep = Backmapper(model="S", device="cpu", seed=42).backmap_with_report(sys_cg)
    assert rep.quality.is_clean is True

    r0_name = RESIDUE_TYPE_DECODER[int(out.residue_types[0])]
    h_map0 = HYDROGEN_ATOM_TYPE_ENCODER[r0_name]
    assert np.isfinite(out.hydrogen_coordinates[0, h_map0["H"]]).all()
    assert np.isnan(out.hydrogen_coordinates[0, h_map0["H1"]]).all()
    assert np.isnan(out.heavy_coordinates[-1, BACKBONE_ATOM_TYPE_ENCODER["OXT"]]).all()


def test_cross_sample_and_cross_frame_batching_exact_rng_parity(tmp_path):
    # 1. Cross-sample batching: num_samples=3 with multi-sub-batch batch_size=8 on 19-residue cg_2lcn
    cg_2lcn = cgback.load(DATA_DIR / "cg_2lcn.pdb")
    bm_ens = Backmapper(model="S", device="cpu", batch_size=8, seed=42)
    ens_cif = tmp_path / "ens_b8.cif"
    bm_ens.backmap_file(DATA_DIR / "cg_2lcn.pdb", ens_cif, num_samples=3, seed=42)
    ens_models = cgback.load_models(ens_cif)
    assert len(ens_models) == 3

    for k in range(3):
        sep = bm_ens.backmap(cg_2lcn, seed=42 + k)
        assert sep.check_quality().is_clean
        # CIF stores 4 decimal places (max quantization <= 5e-5 A)
        assert np.allclose(ens_models[k].heavy_coordinates, sep.heavy_coordinates, atol=1e-4, equal_nan=True)
        assert np.allclose(ens_models[k].hydrogen_coordinates, sep.hydrogen_coordinates, atol=1e-4, equal_nan=True)

    # 2. Cross-frame batching: temporal_coherence=False with batch_size=8 (multi-batch per frame)
    #    and batch_size=40 (multiple frames packed together into one batched model.sample call)
    f0 = cg_2lcn.clone()
    f1 = cg_2lcn.clone()
    f1.heavy_coordinates[:, 1, 0] += 0.25
    f2 = cg_2lcn.clone()
    f2.heavy_coordinates[:, 1, 1] -= 0.25
    traj_cif = tmp_path / "traj_3f.cif"
    cgback.write_models([f0, f1, f2], traj_cif)
    loaded_frames = cgback.load_models(traj_cif)

    for bsize in (8, 40):
        bm_traj = Backmapper(model="S", device="cpu", batch_size=bsize, seed=42)
        out_frames, rep = bm_traj.backmap_trajectory(
            traj_cif,
            tmp_path / f"traj_out_b{bsize}.cif",
            temporal_coherence=False,
            seed=42,
        )
        assert len(out_frames) == 3 and rep.num_frames == 3
        for pos in range(3):
            sep_f = bm_traj.backmap(loaded_frames[pos], seed=42 + pos)
            assert np.allclose(out_frames[pos].heavy_coordinates, sep_f.heavy_coordinates, atol=1e-5, equal_nan=True)
            assert np.allclose(out_frames[pos].hydrogen_coordinates, sep_f.hydrogen_coordinates, atol=1e-5, equal_nan=True)
