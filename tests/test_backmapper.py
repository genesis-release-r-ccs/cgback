import logging
import math
from pathlib import Path

import numpy as np
import pytest
import torch

import cgback
import cgback.refinement as refinement_mod
from cgback import BackmapConfig, Backmapper, RefinementConfig, check_quality
from cgback.clash import find_clashes
from cgback.hydrogen import find_incorrect_chiral_centers, find_peptide_geometry_errors
from cgback.penetration import (
    build_ring_neighbor_list,
    find_penetrations,
    find_residues_with_rings,
    initialize_ring_descriptors,
)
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
    pytest.param("cg_2lcn.pdb", "aa_2lcn_model_l.pdb", {"model": "L"}, 1e-3, True, id="model_l"),
    pytest.param("cg_1yiw.cif", "aa_1yiw.cif", {"model": "S"}, 1e-3, True, id="cif_format"),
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
    pytest.param("cg_partial.pdb", "aa_partial.pdb", {}, 1e-3, True, id="partial"),
    pytest.param(
        "aa_1a0s_with_penetration.pdb",
        "aa_1a0s_without_penetration.pdb",
        {"refinement": RefinementConfig(check_clashes=False)},
        1e-3,
        False,
        id="fix_aa_penetration",
    ),
    pytest.param("cg_his.pdb", "aa_his.pdb", {}, 1e-3, True, id="histidine_variants"),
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
