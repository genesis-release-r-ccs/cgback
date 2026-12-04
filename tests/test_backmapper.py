import logging
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import cgback
from cgback.backmapper import Backmapper
from cgback.clash import build_clash_neighbor_list, find_clashes
from cgback.hydrogen import find_incorrect_chiral_centers
from cgback.parser import BACKBONE_ATOM_TYPE_ENCODER, RESIDUE_TYPE_ENCODER
from cgback.penetration import (
    build_ring_neighbor_list,
    find_penetrations,
    find_residues_with_rings,
    initialize_ring_descriptors,
)
from cgback.system import HetatmRecord, System

DATA_DIR = Path(__file__).parent / "data"


def _legacy_args(**overrides):
    defaults = dict(
        INPUT=None,
        output="out.pdb",
        model="M",
        num_timesteps=None,
        device="cpu",
        batch=1024,
        seed=42,
        keep=False,
        energy_minimization=False,
        ignore_existing=False,
        verbose=False,
        help=False,
        fix_structure_model="M",
        fix_structure_max_iterations=1000,
        energy_minimization_cutoff=30.0,
        energy_minimization_tolerance=10.0,
        energy_minimization_max_iterations=0,
        energy_minimization_log_interval=50,
        energy_minimization_ignore_existing=False,
        skip_sampling=False,
        skip_add_hydrogen=False,
        skip_fix_structure=False,
        skip_fix_structure_clashes=False,
        custom_model_checkpoint_path=None,
        custom_model_num_timesteps=None,
        custom_model_num_layers=None,
        custom_model_dim_hidden=None,
        custom_model_cutoff=None,
        debug=False,
    )
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


def _assert_pdb_matches(out_path: Path, ref_path: Path, abs_tol: float) -> None:
    out_lines = out_path.read_text(encoding="utf-8").splitlines()
    ref_lines = ref_path.read_text(encoding="utf-8").splitlines()
    assert len(out_lines) == len(ref_lines)
    for out, ref in zip(out_lines, ref_lines):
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
    for out, ref in zip(out_lines, ref_lines):
        if out.startswith("ATOM"):
            assert out[:40] == ref[:40]
            assert math.isclose(float(out[40:50].strip()), float(ref[40:50].strip()), abs_tol=abs_tol)
            assert math.isclose(float(out[51:61].strip()), float(ref[51:61].strip()), abs_tol=abs_tol)
            assert math.isclose(float(out[62:72].strip()), float(ref[62:72].strip()), abs_tol=abs_tol)
            assert out[72:] == ref[72:]
        else:
            assert out == ref


def _assert_physical_invariants(out_path: Path, *, check_clashes: bool = True) -> None:
    system = cgback.load(out_path)
    ring_indexes = find_residues_with_rings(system)
    ring_nl = build_ring_neighbor_list(system, ring_indexes)
    ring_ds = initialize_ring_descriptors(system, ring_indexes)
    assert find_penetrations(system, ring_ds, ring_nl) == []

    _, num_wrong_chiral = find_incorrect_chiral_centers(system)
    assert num_wrong_chiral == 0

    if check_clashes:
        clash_nl = build_clash_neighbor_list(system)
        assert find_clashes(system, clash_nl) == []

    c_slot = BACKBONE_ATOM_TYPE_ENCODER["C"]
    n_slot = BACKBONE_ATOM_TYPE_ENCODER["N"]
    for i in range(len(system) - 1):
        if system.chain_ids[i] == system.chain_ids[i + 1]:
            c_coord = system.heavy_coordinates[i, c_slot]
            n_coord = system.heavy_coordinates[i + 1, n_slot]
            if np.isfinite(c_coord).all() and np.isfinite(n_coord).all():
                dist = float(np.linalg.norm(n_coord - c_coord))
                assert 0.9 <= dist <= 1.7, f"Bad C[{i}]-N[{i + 1}] distance: {dist:.3f}"


def test_cgback_app_initialization():
    args = _legacy_args(INPUT="foo")
    Backmapper(args)


GOLDEN_CASES = [
    pytest.param("cg_2lcn.pdb", "aa_2lcn.pdb", {}, 1e-2, True, id="default_2lcn"),
    pytest.param("cg_2lcn.pdb", "aa_2lcn_model_s.pdb", {"model": "S"}, 1e-2, True, id="model_s"),
    pytest.param("cg_2lcn.pdb", "aa_2lcn_model_m.pdb", {"model": "M"}, 1e-2, True, id="model_m"),
    pytest.param("cg_2lcn.pdb", "aa_2lcn_model_l.pdb", {"model": "L"}, 1e-3, True, id="model_l"),
    pytest.param("cg_1yiw.cif", "aa_1yiw.cif", {"model": "S"}, 1e-3, True, id="cif_format"),
    pytest.param(
        "cg_1a0s.pdb",
        "aa_1a0s.pdb",
        {"skip_fix_structure_clashes": True},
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
        {"skip_sampling": True, "skip_add_hydrogen": True, "skip_fix_structure": True},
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
        {"skip_fix_structure_clashes": True},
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
    app = Backmapper(model="M", device="cpu", seed=42, skip_fix_structure_clashes=False)
    app.backmap_file(DATA_DIR / "cg_1a0s.pdb", out_file)
    _assert_physical_invariants(out_file, check_clashes=True)


def test_fix_structure_draws_fresh_noise_across_iterations(monkeypatch):
    system = cgback.load(DATA_DIR / "aa_1a0s_with_penetration.pdb")
    app = Backmapper(model="S", fix_structure_model="S", device="cpu", seed=42)

    # Create an artificial clash on two non-adjacent residues and force 2 iterations
    system.heavy_coordinates[0, 5] = system.heavy_coordinates[2, 5]
    captured_noise = []
    orig_denoise = app.denoise_graphs

    def spy_denoise(dataloader, *, model=None):
        batch = next(iter(dataloader))
        mask = batch.mask.squeeze(-1) == 1
        captured_noise.append(batch.xw[mask].clone())
        # Keep the clash alive after iteration 0 so iteration 1 must resample with fresh noise
        result = orig_denoise(dataloader, model=model)
        return result

    monkeypatch.setattr(app, "denoise_graphs", spy_denoise)

    # Force clash after iteration 0 by placing residue 5 and 7 CB atoms together twice
    orig_update_clashes = cgback.backmapper.update_clashes

    call_count = {"n": 0}

    def wrapped_update_clashes(*args, **kwargs):
        call_count["n"] += 1
        res = orig_update_clashes(*args, **kwargs)
        if call_count["n"] == 1:
            return [(0, 2)]
        return res

    monkeypatch.setattr(cgback.backmapper, "update_clashes", wrapped_update_clashes)
    app.fix_structure(system)

    assert len(captured_noise) >= 2
    assert not torch.equal(captured_noise[0], captured_noise[1])


def test_fix_structure_reuses_primary_model_and_restores_timesteps(monkeypatch):
    app = Backmapper(
        model="S",
        num_timesteps=5,
        fix_structure_model="S",
        device="cpu",
        seed=42,
    )
    assert app.model is not None
    assert app.model.num_timesteps == 5

    load_calls = []
    orig_build = app._build_and_load_model

    def spy_build(*args, **kwargs):
        load_calls.append(args)
        return orig_build(*args, **kwargs)

    monkeypatch.setattr(app, "_build_and_load_model", spy_build)

    observed_fix_timesteps = []
    orig_denoise = app.denoise_graphs

    def spy_denoise(dataloader, *, model=None):
        observed_fix_timesteps.append(model.num_timesteps)
        assert model is app.model
        return orig_denoise(dataloader, model=model)

    monkeypatch.setattr(app, "denoise_graphs", spy_denoise)

    system = cgback.load(DATA_DIR / "aa_1a0s_with_penetration.pdb")
    app.fix_structure(system, skip_fix_structure_clashes=True)

    assert load_calls == []
    assert observed_fix_timesteps and all(t == 20 for t in observed_fix_timesteps)
    assert app.model.num_timesteps == 5

    # Even if an error occurs mid-fix_structure, finally restores timesteps
    def fail_denoise(dataloader, *, model=None):
        raise RuntimeError("boom")

    monkeypatch.setattr(app, "denoise_graphs", fail_denoise)
    system2 = cgback.load(DATA_DIR / "aa_1a0s_with_penetration.pdb")
    with pytest.raises(RuntimeError, match="boom"):
        app.fix_structure(system2, skip_fix_structure_clashes=True)
    assert app.model.num_timesteps == 5


def test_fix_structure_caches_separate_fix_model_without_clobbering_primary():
    app = Backmapper(model="S", fix_structure_model="M", device="cpu", seed=42)
    primary_model = app.model
    assert primary_model is not None
    assert primary_model.num_layers == 2

    sys1 = cgback.load(DATA_DIR / "cg_2lcn.pdb")
    app.backmap(sys1, inplace=True)
    assert app.model is primary_model
    assert app.model.num_layers == 2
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
        fix_structure_model="S",
        fix_structure_max_iterations=0,
        device="cpu",
        seed=42,
        logger=logger,
    )
    system = cgback.load(DATA_DIR / "aa_2lcn.pdb")
    # Force an obvious sidechain clash between residues 0 and 5
    system.heavy_coordinates[0, 5] = np.array([0.0, 0.0, 0.0], dtype=np.float32)
    system.heavy_coordinates[5, 5] = np.array([0.1, 0.0, 0.0], dtype=np.float32)

    with caplog.at_level(logging.WARNING, logger="cgback.test.unsolved_clashes"):
        app.fix_structure(system)

    assert "Maximum number of iterations reached" in caplog.text
    assert "Number of unsolved clashes:" in caplog.text


def test_fix_structure_incremental_matches_full_system():
    system = cgback.load(DATA_DIR / "cg_1a0s.pdb")
    app = Backmapper(model="S", fix_structure_model="S", device="cpu", seed=42)
    app.sampling(system)
    app.add_hydrogen_atoms(system)
    app.fix_structure(system)

    ring_indexes = find_residues_with_rings(system)
    ring_nl = build_ring_neighbor_list(system, ring_indexes)
    ring_ds = initialize_ring_descriptors(system, ring_indexes)
    assert find_penetrations(system, ring_ds, ring_nl) == []
    assert find_incorrect_chiral_centers(system)[1] == 0
    assert find_clashes(system, build_clash_neighbor_list(system)) == []


def test_fix_structure_handles_hetatm_clash(caplog):
    logger = logging.getLogger("cgback.test.hetatm_clash")
    logger.setLevel(logging.INFO)
    app = Backmapper(
        model="S",
        fix_structure_model="S",
        fix_structure_max_iterations=1,
        device="cpu",
        seed=42,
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
            HetatmRecord("ZN", " ", "ZN", "A", 10, " ", 1.5, 0.0, 0.0, element="ZN")
        ],
        hetatm_coordinates=np.array([[1.5, 0.0, 0.0]], dtype=np.float32),
    )
    system.heavy_coordinates[0, 0] = np.array([-1.4, 0.0, 0.0], dtype=np.float32)
    system.heavy_coordinates[0, 1] = np.array([0.0, 0.0, 0.0], dtype=np.float32)
    system.heavy_coordinates[0, 2] = np.array([0.5, 1.4, 0.0], dtype=np.float32)
    system.heavy_coordinates[0, 3] = np.array([1.7, 1.5, 0.0], dtype=np.float32)
    system.heavy_coordinates[0, 4] = np.array([-0.2, 2.4, 0.0], dtype=np.float32)
    # CB clashing directly with HETATM at [1.5, 0.0, 0.0]
    system.heavy_coordinates[0, 5] = np.array([1.5, 0.0, 0.0], dtype=np.float32)

    with caplog.at_level(logging.INFO, logger="cgback.test.hetatm_clash"):
        app.fix_structure(system)

    assert "Clash between ALA:0 and HETATM" in caplog.text
