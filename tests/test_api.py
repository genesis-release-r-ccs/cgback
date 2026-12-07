import importlib.metadata as metadata
import inspect
import json
import logging
import pickle
import random
import subprocess
import sys
from dataclasses import fields
from pathlib import Path

import numpy as np
import pytest
import torch

import cgback
from cgback import (
    BackmapConfig,
    Backmapper,
    BackmapReport,
    CGBackError,
    CheckpointLoadError,
    CheckpointNotFoundError,
    ConfigurationError,
    CustomModelConfig,
    DeviceError,
    EnergyMinimizationError,
    InputFileError,
    InputFormatError,
    MinimizationConfig,
    MinimizationError,
    ModelLoadError,
    OutputFormatError,
    QualityReport,
    RefinementConfig,
    RefinementError,
    System,
    UnsupportedFormatError,
    __version__,
    backmap,
    backmap_trajectory,
    check_quality,
    load,
    load_models,
    write,
    write_models,
)
from cgback.backmapper_app import _build_parser, main

DATA_DIR = Path(__file__).parent / "data"


def test_public_exports_and_exception_hierarchy():
    assert isinstance(__version__, str)
    assert callable(backmap_trajectory)
    assert callable(load_models)
    assert callable(write_models)
    assert callable(check_quality)
    assert issubclass(ConfigurationError, (CGBackError, ValueError))
    assert issubclass(UnsupportedFormatError, (CGBackError, ValueError))
    assert issubclass(InputFormatError, UnsupportedFormatError)
    assert issubclass(OutputFormatError, UnsupportedFormatError)
    assert issubclass(InputFileError, (CGBackError, FileNotFoundError))
    assert issubclass(ModelLoadError, (CGBackError, RuntimeError))
    assert CheckpointLoadError is ModelLoadError
    assert issubclass(CheckpointNotFoundError, (ModelLoadError, FileNotFoundError))
    assert issubclass(DeviceError, ModelLoadError)
    assert issubclass(EnergyMinimizationError, CGBackError)
    assert MinimizationError is EnergyMinimizationError
    assert issubclass(RefinementError, CGBackError)


def test_system_convenience_constructors_properties_and_strings():
    ca = np.array([[0.0, 0.0, 0.0], [3.8, 0.0, 0.0], [7.6, 0.0, 0.0]], dtype=np.float32)
    sys_ca = System.from_ca_coords(ca, "AGS", chain_ids=[0, 0, 0])
    assert len(sys_ca) == 3
    assert sys_ca.sequence == "AGS"
    assert sys_ca.sequences == ["AGS"]
    assert sys_ca.num_chains == 1
    assert sys_ca.num_atoms == 3
    assert "System(residues=3, chains=1" in repr(sys_ca)
    assert "ATOM" in sys_ca.to_pdb_string()
    assert "data_cgback" in sys_ca.to_cif_string()

    # Shape validation in __post_init__
    with pytest.raises(ValueError, match="heavy_coordinates"):
        System(
            chain_ids=np.zeros(2, dtype=np.uint32),
            residue_types=np.zeros(2, dtype=np.uint8),
            loc_types=np.zeros(2, dtype=np.uint8),
            heavy_coordinates=np.zeros((3, 15, 3), dtype=np.float32),
            hydrogen_coordinates=np.zeros((2, 16, 3), dtype=np.float32),
            heavy_mask=np.zeros(2, dtype=bool),
            hydrogen_mask=np.zeros(2, dtype=bool),
        )


def test_load_write_backmap_validation_and_inplace(tmp_path):
    with pytest.raises(InputFormatError):
        load(tmp_path / "bad.xyz")
    with pytest.raises(InputFileError):
        load(tmp_path / "missing.pdb")

    empty_pdb = tmp_path / "empty.pdb"
    empty_pdb.write_text("END\n")
    with pytest.raises(InputFileError, match="no valid residues"):
        load(empty_pdb)

    sys_2lcn = load(DATA_DIR / "cg_2lcn.pdb")
    with pytest.raises(OutputFormatError):
        write(sys_2lcn, tmp_path / "bad.xyz")
    with pytest.raises(OutputFormatError):
        backmap(sys_2lcn, tmp_path / "bad.xyz", model="S")

    empty_sys = System(
        chain_ids=np.empty(0, dtype=np.uint32),
        residue_types=np.empty(0, dtype=np.uint8),
        loc_types=np.empty(0, dtype=np.uint8),
        heavy_coordinates=np.empty((0, 15, 3), dtype=np.float32),
        hydrogen_coordinates=np.empty((0, 16, 3), dtype=np.float32),
        heavy_mask=np.empty(0, dtype=bool),
        hydrogen_mask=np.empty(0, dtype=bool),
    )
    with pytest.raises(ConfigurationError, match="no residues"):
        backmap(empty_sys, model="S")
    with pytest.raises(TypeError):
        backmap(12345, model="S")  # type: ignore[arg-type]

    # inplace=False preserves caller's System; inplace=True mutates it
    orig_heavy = sys_2lcn.heavy_coordinates.copy()
    out_new = backmap(sys_2lcn, model="S", inplace=False)
    assert out_new is not sys_2lcn
    assert np.array_equal(sys_2lcn.heavy_coordinates, orig_heavy, equal_nan=True)
    assert np.isfinite(out_new.heavy_coordinates[:, :4]).all()
    q = out_new.check_quality()
    assert isinstance(q, QualityReport)
    assert q.is_clean

    out_in = backmap(sys_2lcn, model="S", inplace=True)
    assert out_in is sys_2lcn
    assert np.isfinite(sys_2lcn.heavy_coordinates[:, :4]).all()

    written = write(out_new, tmp_path / "written.pdb")
    assert written == tmp_path / "written.pdb" and written.is_file()


def test_reusable_backmapper_lazy_loading_library_safe_logging_and_no_global_rng_mutation(monkeypatch):
    # Library logging uses NullHandler only — never attaches StreamHandler to cgback loggers
    pkg_logger = logging.getLogger("cgback")
    assert any(isinstance(h, logging.NullHandler) for h in pkg_logger.handlers)

    # Lazy loading: weights are NOT loaded at __init__ time
    engine = Backmapper(model="S", device="cpu", seed=42)
    assert engine.model is None

    # First call loads weights once in eval() mode and does not perturb global RNGs
    random.seed(777)
    np.random.seed(777)
    torch.manual_seed(777)
    py_before = random.getstate()
    np_before = np.random.get_state()[1].copy()
    torch_before = torch.get_rng_state()

    res_a, rep_a = engine.backmap_with_report(load(DATA_DIR / "cg_2lcn.pdb"))
    assert isinstance(rep_a, BackmapReport)
    assert rep_a.quality.is_clean
    assert engine.model is not None
    assert engine.model.training is False
    assert not hasattr(engine, "checkpoint")
    assert random.getstate() == py_before
    assert np.array_equal(np.random.get_state()[1], np_before)
    assert torch.equal(torch.get_rng_state(), torch_before)

    # Subsequent calls reuse loaded weights without calling load_diffuser_model again
    monkeypatch.setattr(
        cgback.backmapper,
        "load_diffuser_model",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("should not reload weights")),
    )
    res_b = engine.backmap(load(DATA_DIR / "cg_partial.pdb"))
    assert len(res_a) == 19 and np.isfinite(res_a.heavy_coordinates[:, :4]).all()
    assert len(res_b) == 3 and np.isfinite(res_b.heavy_coordinates[:, :4]).all()

    # Completely skipping sampling + refinement never loads weights at all
    skip_engine = Backmapper(
        config=BackmapConfig(
            model="S",
            device="cpu",
            skip_sampling=True,
            refinement=RefinementConfig(enabled=False),
        )
    )
    skip_out = skip_engine.backmap(load(DATA_DIR / "aa_2lcn.pdb"))
    assert skip_engine.model is None
    assert len(skip_out) == 19


def test_backmapper_local_rng_determinism_and_fix_model_inheritance():
    sys_2lcn = load(DATA_DIR / "cg_2lcn.pdb")

    # Local seed determinism across calls and between Backmapper() and cgback.backmap()
    reused = Backmapper(model="S", device="cpu", seed=42)
    res_engine_1 = reused.backmap(sys_2lcn, seed=42)
    res_engine_2 = reused.backmap(sys_2lcn, seed=42)
    res_fn = backmap(sys_2lcn, model="S", device="cpu", seed=42)
    assert np.allclose(res_engine_1.heavy_coordinates, res_fn.heavy_coordinates, equal_nan=True)
    assert np.allclose(res_engine_1.heavy_coordinates, res_engine_2.heavy_coordinates, equal_nan=True)
    # Default refinement.model=None inherits primary model="S" (no separate _fix_model loaded)
    assert reused._fix_model is None

    # Separate refinement.model="M" preserves determinism and caches cleanly
    cfg_diff = BackmapConfig(model="S", device="cpu", seed=42, refinement=RefinementConfig(model="M"))
    eng_diff_1 = Backmapper(config=cfg_diff)
    eng_diff_2 = Backmapper(config=cfg_diff)
    out1 = eng_diff_1.backmap(sys_2lcn, seed=42)
    out2 = eng_diff_2.backmap(sys_2lcn, seed=42)
    out1_repeat = eng_diff_1.backmap(sys_2lcn, seed=42)
    assert np.allclose(out1.heavy_coordinates, out2.heavy_coordinates, equal_nan=True)
    assert np.allclose(out1.heavy_coordinates, out1_repeat.heavy_coordinates, equal_nan=True)


def test_custom_model_validation_weights_only_and_legacy_fallback(monkeypatch, tmp_path, caplog):
    with pytest.raises(ConfigurationError, match="CustomModelConfig"):
        BackmapConfig(model="C")

    with pytest.raises(ConfigurationError, match="num_layers"):
        CustomModelConfig(
            checkpoint_path=tmp_path / "fake.pt",
            num_timesteps=10,
            num_layers=0,
            dim_hidden=64,
            cutoff=8.0,
        )

    with pytest.raises(CheckpointNotFoundError):
        eng_missing = Backmapper(
            model="C",
            device="cpu",
            custom_model=CustomModelConfig(
                checkpoint_path=tmp_path / "does_not_exist.pt",
                num_timesteps=10,
                num_layers=2,
                dim_hidden=64,
                cutoff=8.0,
            ),
        )
        eng_missing.backmap(load(DATA_DIR / "cg_2lcn.pdb"))

    # Builtin S/M/L strictly uses weights_only=True
    seen_weights_only = []
    orig_torch_load = torch.load

    def spy_load(path, *args, **kwargs):
        seen_weights_only.append(kwargs.get("weights_only"))
        return orig_torch_load(path, *args, **kwargs)

    monkeypatch.setattr(torch, "load", spy_load)
    base_s = Backmapper(model="S", device="cpu")
    base_s._ensure_primary_model()
    assert seen_weights_only == [True]
    assert base_s.model is not None

    # Custom model -m C: simulate UnpicklingError on weights_only=True -> fallback to weights_only=False
    prefixed_sd = {f"module.{k}": v.clone() for k, v in base_s.model.state_dict().items()}
    custom_ckpt = tmp_path / "custom.pt"
    torch.save({"model": {"state_dict": prefixed_sd}}, custom_ckpt)

    call_flags = []

    def fallback_load(path, *args, **kwargs):
        wo = kwargs.get("weights_only")
        call_flags.append(wo)
        if wo is True:
            raise pickle.UnpicklingError("legacy custom object")
        return orig_torch_load(path, *args, **kwargs)

    monkeypatch.setattr(torch, "load", fallback_load)
    logger = logging.getLogger("cgback.test.legacy_ckpt")
    with caplog.at_level(logging.WARNING, logger="cgback.test.legacy_ckpt"):
        custom_engine = Backmapper(
            model="C",
            custom_model=CustomModelConfig(
                checkpoint_path=custom_ckpt,
                num_timesteps=20,
                num_layers=2,
                dim_hidden=128,
                cutoff=8.0,
            ),
            device="cpu",
            logger=logger,
        )
        custom_engine._ensure_primary_model()
    assert call_flags == [True, False]
    assert "weights_only=False" in caplog.text
    assert custom_engine.model is not None


def test_cli_v13_flags_errors_check_only_report_and_keep_intermediates(tmp_path, capsys):
    parser = _build_parser()
    option_strings = {opt for action in parser._actions for opt in action.option_strings}

    # Removed legacy flag must stay absent
    assert "--diffuser" not in option_strings

    # Key v1.3.0 CLI flags must be present
    for expected in (
        "--precision",
        "--compile",
        "--max-edges",
        "--report",
        "--check-only",
        "--strict",
        "--num-samples",
        "--all-models",
        "--trajectory",
        "--temporal-coherence",
        "--warm-start-step",
        "--chain-break-cutoff",
        "--no-guided-fixing",
        "--guidance-strength",
        "--energy-minimization-force-field",
        "--energy-minimization-solvent",
        "--energy-minimization-ca-restraint",
        "--energy-minimization-pbc",
        "--no-color",
        "--ascii",
        "--quiet",
    ):
        assert expected in option_strings

    # --version exits 0 with package version
    with pytest.raises(SystemExit) as exc_ver:
        main(["--version"])
    assert exc_ver.value.code == 0
    assert metadata.version("cgback") in capsys.readouterr().out

    # --diffuser rejected by argparse (exit code 2)
    with pytest.raises(SystemExit) as exc_diff:
        main([str(DATA_DIR / "cg_2lcn.pdb"), "--diffuser", "DDPM"])
    assert exc_diff.value.code == 2
    capsys.readouterr()

    # Invalid output format -> exit 1 with error message on stderr, stdout empty
    with pytest.raises(SystemExit) as exc_bad_out:
        main([str(DATA_DIR / "cg_2lcn.pdb"), "-o", str(tmp_path / "bad.xyz"), "--no-color"])
    assert exc_bad_out.value.code == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "Unsupported" in captured.err

    # Missing input file -> exit 1 with error message on stderr
    with pytest.raises(SystemExit) as exc_missing:
        main([str(tmp_path / "missing.pdb"), "-o", str(tmp_path / "out.pdb"), "--no-color"])
    assert exc_missing.value.code == 1
    assert "no such file" in capsys.readouterr().err.lower()

    # Subprocess CLI run: -k, --report FILE, --ascii, stdout strictly empty
    out_pdb = tmp_path / "kept.pdb"
    report_json = tmp_path / "kept_report.json"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "cgback.backmapper_app",
            str(DATA_DIR / "cg_2lcn.pdb"),
            "-o",
            str(out_pdb),
            "-m",
            "S",
            "-d",
            "cpu",
            "-k",
            "--report",
            str(report_json),
            "--ascii",
            "--no-color",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout == ""
    assert all(ord(ch) < 128 for ch in proc.stderr)
    assert out_pdb.is_file()
    assert (tmp_path / "kept_#1-SAMPLING.pdb").is_file()
    assert (tmp_path / "kept_#2-ADD-HYDROGEN.pdb").is_file()
    assert report_json.is_file()
    payload = json.loads(report_json.read_text(encoding="utf-8"))
    assert payload["quality"]["total_artifacts"] == 0

    # --check-only --strict succeeds on clean output without loading neural model
    chk = subprocess.run(
        [
            sys.executable,
            "-m",
            "cgback.backmapper_app",
            str(out_pdb),
            "--check-only",
            "--strict",
            "--quiet",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert chk.returncode == 0, chk.stderr
    assert chk.stdout == ""


def test_unload_model_and_missing_ca_handling(tmp_path):
    engine = Backmapper(model="S", device="cpu", seed=42)
    cg_sys = load(DATA_DIR / "cg_2lcn.pdb")
    engine._ensure_primary_model()
    assert engine.model is not None
    engine.unload_model()
    assert engine.model is None
    # Lazy architecture reloads cleanly on next call
    reloaded = engine.backmap(cg_sys)
    assert engine.model is not None and len(reloaded) == 19

    # 1. Target residue missing CA in PDB -> InputFileError (not raw cKDTree ValueError)
    missing_ca_pdb = tmp_path / "missing_ca.pdb"
    missing_ca_pdb.write_text(
        "ATOM      1  N   ALA A   1       0.000   1.000   0.000  1.00  0.00           N  \n"
        "ATOM      2  C   ALA A   1       1.500   0.000   0.000  1.00  0.00           C  \n"
        "ATOM      3  CA  GLY A   2       3.800   0.000   0.000  1.00  0.00           C  \n"
    )
    with pytest.raises(InputFileError, match="missing or non-finite CA"):
        engine.backmap_file(missing_ca_pdb, tmp_path / "out.pdb")

    # 2. Non-target unmasked residue (heavy_mask=False) with NaN CA does not crash cKDTree
    sys_partial = load(DATA_DIR / "cg_2lcn.pdb")
    sys_partial.heavy_mask[:] = False
    sys_partial.heavy_mask[1] = True
    sys_partial.heavy_coordinates[0, 1] = np.nan
    out_sys = engine.backmap(
        sys_partial,
        skip_add_hydrogen=True,
        refinement=RefinementConfig(enabled=False),
    )
    assert np.isfinite(out_sys.heavy_coordinates[1, :4]).all()

    # 3. Invalid MinimizationConfig fails validation cleanly
    with pytest.raises(ConfigurationError):
        MinimizationConfig(enabled=True, force_field="invalid_ff")


def test_c10_backmap_trajectory_forwards_all_backmap_config_fields(monkeypatch, tmp_path):
    sig = inspect.signature(backmap_trajectory)
    cfg_fields = {f.name for f in fields(BackmapConfig)} - {"keep_intermediate_files"}
    assert cfg_fields.issubset(set(sig.parameters))

    captured_cfgs = []

    class FakeEngine:
        def __init__(self, *, config, logger=None):
            captured_cfgs.append(config)

        def backmap_trajectory(self, *args, **kwargs):
            return [], None

    monkeypatch.setattr(cgback, "Backmapper", FakeEngine)
    custom_ckpt = tmp_path / "c.pt"
    custom_cfg = CustomModelConfig(
        checkpoint_path=custom_ckpt, num_timesteps=10, num_layers=2, dim_hidden=64, cutoff=8.0
    )
    backmap_trajectory(
        DATA_DIR / "cg_2lcn.pdb",
        tmp_path / "traj_out.pdb",
        model="C",
        num_timesteps=7,
        device="cpu",
        batch_size=32,
        max_edges=1500,
        precision="bf16",
        compile_model=True,
        seed=99,
        ignore_existing=True,
        skip_sampling=True,
        skip_add_hydrogen=True,
        chain_break_cutoff=5.5,
        custom_model=custom_cfg,
    )
    assert len(captured_cfgs) == 1
    c = captured_cfgs[0]
    assert c.model == "C"
    assert c.num_timesteps == 7
    assert c.batch_size == 32
    assert c.max_edges == 1500
    assert c.precision == "bf16"
    assert c.compile_model is True
    assert c.seed == 99
    assert c.ignore_existing is True
    assert c.skip_sampling is True
    assert c.skip_add_hydrogen is True
    assert c.chain_break_cutoff == 5.5
    assert c.custom_model == custom_cfg


def test_b9_backmap_trajectory_streams_without_list_and_tot_f_zero(monkeypatch, tmp_path):
    import cgback.backmapper as bm_mod
    from cgback.trajectory import iter_trajectory_frames

    base = load(DATA_DIR / "cg_partial.pdb")
    f2 = base.clone()
    f2.heavy_coordinates[:, 1, 0] += 0.2
    in_pdb = tmp_path / "two.pdb"
    write_models([base, f2], in_pdb)

    yielded_seq = []

    def tracking_iter_seq(*args, **kwargs):
        for item in iter_trajectory_frames(*args, **kwargs):
            yielded_seq.append(item[0])
            yield item

    monkeypatch.setattr(bm_mod, "iter_trajectory_frames", tracking_iter_seq)

    # 1. temporal_coherence=True streams strictly 1 frame at a time
    bm_seq = Backmapper(model="S", device="cpu", seed=42)
    seq_callbacks = []

    def _on_frame_seq(cur_f: int, tot_f: int, rep: BackmapReport) -> None:
        seq_callbacks.append((cur_f, tot_f, len(yielded_seq)))

    frames_seq, rep_seq = bm_seq.backmap_trajectory(
        in_pdb, tmp_path / "out_seq.pdb", temporal_coherence=True, on_frame=_on_frame_seq
    )
    assert len(frames_seq) == 2
    assert rep_seq.num_frames == 2
    # Streaming: on frame 1 callback, frame 2 has NOT been pulled from iterator yet!
    assert seq_callbacks == [(1, 0, 1), (2, 0, 2)]

    # 2. temporal_coherence=False streams in bounded chunks without materializing list()
    f3 = base.clone()
    f3.heavy_coordinates[:, 1, 0] += 0.4
    f4 = base.clone()
    f4.heavy_coordinates[:, 1, 0] += 0.6
    four_pdb = tmp_path / "four.pdb"
    write_models([base, f2, f3, f4], four_pdb)

    yielded_chunked = []

    def tracking_iter_chunked(*args, **kwargs):
        for item in iter_trajectory_frames(*args, **kwargs):
            yielded_chunked.append(item[0])
            yield item

    monkeypatch.setattr(bm_mod, "iter_trajectory_frames", tracking_iter_chunked)

    # ignore_existing=True masks all 3 residues per frame -> batch_size=6 fits 2 frames per chunk
    bm_chunk = Backmapper(model="S", device="cpu", batch_size=6, ignore_existing=True, seed=42)
    chunk_callbacks = []

    def _on_frame_chunk(cur_f: int, tot_f: int, rep: BackmapReport) -> None:
        chunk_callbacks.append((cur_f, tot_f, len(yielded_chunked)))

    frames_chunk, rep_chunk = bm_chunk.backmap_trajectory(
        four_pdb, tmp_path / "out_chunk.pdb", temporal_coherence=False, on_frame=_on_frame_chunk
    )
    assert len(frames_chunk) == 4
    assert rep_chunk.num_frames == 4
    # Chunk 1 (frames 1 & 2) flushes when frame 3 triggers the batch_size=6 boundary:
    # frame 4 has NOT been pulled from the iterator yet during frames 1 & 2 callbacks.
    assert chunk_callbacks == [(1, 0, 3), (2, 0, 3), (3, 0, 4), (4, 0, 4)]

    # CLI trajectory run formats "frame {cur_f}" (not "frame 1/0") when tot_f == 0
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "cgback.backmapper_app",
            str(in_pdb),
            "-o",
            str(tmp_path / "cli_traj.pdb"),
            "-m",
            "S",
            "-d",
            "cpu",
            "--all-models",
            "--no-color",
            "--ascii",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "frame 1/0" not in proc.stderr


def test_phase0_no_triton_and_seed_none_native_rng_no_global_mutation():
    import importlib.util

    assert importlib.util.find_spec("cgback.egnn_triton") is None

    cg_sys = load(DATA_DIR / "cg_partial.pdb")

    # CPU seed=None must not mutate global CPU RNG state
    torch.manual_seed(12345)
    cpu_before = torch.get_rng_state()
    bm_cpu = Backmapper(model="S", device="cpu", seed=None)
    out_cpu = bm_cpu.backmap(cg_sys, ignore_existing=True)
    assert out_cpu.check_quality().is_clean
    assert torch.equal(torch.get_rng_state(), cpu_before)

    # CUDA seed=None must use native CUDA generator cleanly without CPU/CUDA mismatch or global state mutation
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(12345)
        cuda_before = torch.cuda.get_rng_state()
        cpu_before2 = torch.get_rng_state()
        bm_cuda = Backmapper(model="S", device="cuda", seed=None)
        gen_cuda = bm_cuda._make_generator(None, device=bm_cuda.device)
        assert gen_cuda.device.type == "cuda"
        out_cuda = bm_cuda.backmap(cg_sys, ignore_existing=True)
        assert out_cuda.check_quality().is_clean
        assert torch.equal(torch.cuda.get_rng_state(), cuda_before)
        assert torch.equal(torch.get_rng_state(), cpu_before2)


def test_bug02_bug32_bug38_bug47_re03_re08_re11_api_validation(tmp_path):
    from cgback.config import resolve_torch_device, validate_output_path

    # BUG-02: InputFileError does NOT subclass FileNotFoundError; parse/dir errors preserve real cause
    assert not issubclass(InputFileError, FileNotFoundError)
    bad_pdb = tmp_path / "bad_coords.pdb"
    bad_pdb.write_text("ATOM      1  CA  ALA A   1     notanumb  0.000   0.000  1.00  0.00           C  \n")
    with pytest.raises(InputFileError, match="Malformed coordinates"):
        load(bad_pdb)
    with pytest.raises(InputFileError, match="Malformed coordinates"):
        load_models(bad_pdb)
    dir_pdb = tmp_path / "dir_as_input.pdb"
    dir_pdb.mkdir()
    with pytest.raises(InputFileError, match="directory"):
        load(dir_pdb)
    with pytest.raises(InputFileError, match="directory"):
        Backmapper(model="S", device="cpu").load_system(dir_pdb)

    # BUG-38: load_models rejects HETATM-only MODEL 2
    het_m2 = tmp_path / "het_m2.pdb"
    het_m2.write_text(
        "MODEL        1\nATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C  \nENDMDL\n"
        "MODEL        2\nHETATM    2  ZN  ZN  Z 501      10.000   0.000   0.000  1.00  0.00          ZN  \nENDMDL\n"
    )
    with pytest.raises(InputFileError, match="no valid residues"):
        load_models(het_m2)

    # BUG-32 & RE-11: seed / int validation rejects out-of-range, bool, float
    for bad_seed in (2**64, -(2**63) - 1, True):
        with pytest.raises(ConfigurationError):
            BackmapConfig(seed=bad_seed)  # type: ignore[arg-type]
    with pytest.raises(ConfigurationError):
        Backmapper(model="S", device="cpu").backmap_file(DATA_DIR / "cg_partial.pdb", tmp_path / "o.pdb", num_samples=True)  # type: ignore[arg-type]
    with pytest.raises(ConfigurationError):
        Backmapper(model="S", device="cpu").backmap_file(DATA_DIR / "cg_partial.pdb", tmp_path / "o.pdb", num_samples=1.5)  # type: ignore[arg-type]

    # BUG-47: CustomModelConfig(Path("")) / Path(".") rejected
    for empty_p in (Path(""), Path("."), ""):
        with pytest.raises(ConfigurationError):
            CustomModelConfig(checkpoint_path=empty_p, num_timesteps=10, num_layers=2, dim_hidden=64, cutoff=8.0)

    # RE-03: Upfront output path validation (directory / missing parent)
    with pytest.raises(ConfigurationError):
        validate_output_path(tmp_path / "missing_dir" / "out.pdb")
    dir_pdb = tmp_path / "dir.pdb"
    dir_pdb.mkdir()
    with pytest.raises(ConfigurationError):
        validate_output_path(dir_pdb)
    with pytest.raises(ConfigurationError):
        backmap(load(DATA_DIR / "cg_partial.pdb"), tmp_path / "missing_dir" / "out.pdb", model="S")

    # RE-08: config=cfg honors explicit kwargs in backmap() & backmap_trajectory()
    cfg_m = BackmapConfig(model="M", device="cpu", seed=11)
    out_over = backmap(load(DATA_DIR / "cg_partial.pdb"), config=cfg_m, model="S", seed=42)
    assert out_over.check_quality().is_clean
    out_traj, rep_traj = backmap_trajectory(
        DATA_DIR / "cg_partial.pdb", tmp_path / "re08_traj.pdb", config=cfg_m, model="S", seed=42
    )
    assert len(out_traj) == 1 and rep_traj.model == "S" and rep_traj.seed == 42

    # RE-11: resolve_torch_device("meta") -> ConfigurationError; 0-byte .pt -> clean CheckpointLoadError
    with pytest.raises(ConfigurationError):
        resolve_torch_device("meta")
    empty_pt = tmp_path / "zero.pt"
    empty_pt.write_bytes(b"")
    bm_zero = Backmapper(
        model="C",
        device="cpu",
        custom_model=CustomModelConfig(
            checkpoint_path=empty_pt, num_timesteps=10, num_layers=2, dim_hidden=64, cutoff=8.0
        ),
    )
    with pytest.raises(CheckpointLoadError) as exc_zero:
        bm_zero._ensure_primary_model()
    assert not str(exc_zero.value).rstrip().endswith(":")


def test_gate2_cli_report_rejects_input_or_output_path_collision(tmp_path):
    in_pdb = tmp_path / "input.pdb"
    in_text = (DATA_DIR / "cg_partial.pdb").read_text(encoding="utf-8")
    in_pdb.write_text(in_text, encoding="utf-8")

    # --report == INPUT fails upfront (rc=1) without modifying INPUT
    p_in = subprocess.run(
        [
            sys.executable,
            "-m",
            "cgback.backmapper_app",
            str(in_pdb),
            "-o",
            str(tmp_path / "out.pdb"),
            "--report",
            str(in_pdb),
            "--no-color",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_in.returncode == 1
    assert "input path" in p_in.stderr.lower()
    assert "═══" not in p_in.stderr
    assert in_pdb.read_text(encoding="utf-8") == in_text

    # --report == -o fails upfront (rc=1) without modifying INPUT or writing output
    out_pdb = tmp_path / "same_out.pdb"
    p_out = subprocess.run(
        [
            sys.executable,
            "-m",
            "cgback.backmapper_app",
            str(in_pdb),
            "-o",
            str(out_pdb),
            "--report",
            str(out_pdb),
            "--no-color",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_out.returncode == 1
    assert "output path" in p_out.stderr.lower()
    assert "═══" not in p_out.stderr
    assert not out_pdb.exists()
    assert in_pdb.read_text(encoding="utf-8") == in_text
