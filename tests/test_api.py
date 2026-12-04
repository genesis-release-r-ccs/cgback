import importlib.metadata as metadata
import logging
import pickle
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from cgback import (
    Backmapper,
    CGBackError,
    CheckpointLoadError,
    CheckpointNotFoundError,
    ConfigurationError,
    DeviceError,
    EnergyMinimizationError,
    InputFileError,
    InputFormatError,
    MinimizationError,
    ModelLoadError,
    OutputFormatError,
    System,
    UnsupportedFormatError,
    __version__,
    backmap,
    load,
    write,
)
from cgback.backmapper_app import _build_parser, main

DATA_DIR = Path(__file__).parent / "data"


def test_public_exports_and_exception_hierarchy():
    assert isinstance(__version__, str)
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
        backmap(sys_2lcn, tmp_path / "bad.xyz", model="S", fix_structure_model="S")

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
        backmap(empty_sys, model="S", fix_structure_model="S")
    with pytest.raises(TypeError):
        backmap(12345, model="S", fix_structure_model="S")  # type: ignore[arg-type]

    # inplace=False preserves caller's System; inplace=True mutates it
    orig_heavy = sys_2lcn.heavy_coordinates.copy()
    out_new = backmap(sys_2lcn, model="S", fix_structure_model="S", inplace=False)
    assert out_new is not sys_2lcn
    assert np.array_equal(sys_2lcn.heavy_coordinates, orig_heavy, equal_nan=True)
    assert np.isfinite(out_new.heavy_coordinates[:, :4]).all()

    out_in = backmap(sys_2lcn, model="S", fix_structure_model="S", inplace=True)
    assert out_in is sys_2lcn
    assert np.isfinite(sys_2lcn.heavy_coordinates[:, :4]).all()

    written = write(out_new, tmp_path / "written.pdb")
    assert written == tmp_path / "written.pdb" and written.is_file()


def test_reusable_backmapper_engine_eval_no_checkpoint_and_logger_leak(monkeypatch):
    engine = Backmapper(model="S", fix_structure_model="S", device="cpu", seed=42)
    assert engine.model is not None
    assert engine.model.training is False
    assert not hasattr(engine, "checkpoint")

    # Ensure second Backmapper does not leak duplicate _cgback_managed handlers
    default_logger = logging.getLogger("cgback.backmapper")
    managed_before = [h for h in default_logger.handlers if getattr(h, "_cgback_managed", False)]
    engine2 = Backmapper(model="S", fix_structure_model="S", device="cpu", seed=42)
    managed_after = [h for h in default_logger.handlers if getattr(h, "_cgback_managed", False)]
    assert len(managed_before) == 1
    assert len(managed_after) == 1
    assert engine2.model is not None

    # Custom logger untouched
    custom_logger = logging.getLogger("cgback.test.custom_api")
    custom_handlers_before = list(custom_logger.handlers)
    _ = Backmapper(model="S", fix_structure_model="S", device="cpu", logger=custom_logger)
    assert custom_logger.handlers == custom_handlers_before

    # Multiple structures without reloading weights
    monkeypatch.setattr(
        engine,
        "_build_and_load_model",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("should not reload weights")),
    )
    res_a = engine.backmap(load(DATA_DIR / "cg_2lcn.pdb"))
    res_b = engine.backmap(load(DATA_DIR / "cg_partial.pdb"))
    assert len(res_a) == 19 and np.isfinite(res_a.heavy_coordinates[:, :4]).all()
    assert len(res_b) == 3 and np.isfinite(res_b.heavy_coordinates[:, :4]).all()


def test_backmapper_rng_determinism_and_setup_logger_closed_stream_recovery():
    import contextlib
    import io

    # 1. Closed-stream recovery: bind _cgback_managed handler to a stream, close it, then re-init
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        _ = Backmapper(model="S", fix_structure_model="S", device="cpu", seed=42)
    buf.close()
    reused = Backmapper(model="S", fix_structure_model="S", device="cpu", seed=42)
    assert reused.model is not None

    # 2. RNG determinism: Backmapper(seed=42).backmap(...) matches cgback.backmap(..., seed=42),
    #    and model loading (_fork_rng_context) does not perturb caller RNG stream
    sys_2lcn = load(DATA_DIR / "cg_2lcn.pdb")
    res_engine_1 = reused.backmap(sys_2lcn, seed=42)
    res_engine_2 = reused.backmap(sys_2lcn, seed=42)
    res_fn = backmap(sys_2lcn, model="S", fix_structure_model="S", device="cpu", seed=42)
    assert np.allclose(res_engine_1.heavy_coordinates, res_fn.heavy_coordinates, equal_nan=True)
    assert np.allclose(res_engine_1.heavy_coordinates, res_engine_2.heavy_coordinates, equal_nan=True)

    # Also check when fix_structure_model != model_name (separate _fix_model load preserves RNG)
    eng_diff_1 = Backmapper(model="S", fix_structure_model="M", device="cpu", seed=42)
    eng_diff_2 = Backmapper(model="S", fix_structure_model="M", device="cpu", seed=42)
    out1 = eng_diff_1.backmap(sys_2lcn, seed=42)
    out2 = eng_diff_2.backmap(sys_2lcn, seed=42)
    out1_repeat = eng_diff_1.backmap(sys_2lcn, seed=42)
    assert np.allclose(out1.heavy_coordinates, out2.heavy_coordinates, equal_nan=True)
    assert np.allclose(out1.heavy_coordinates, out1_repeat.heavy_coordinates, equal_nan=True)


def test_custom_model_validation_weights_only_and_legacy_fallback(monkeypatch, tmp_path, caplog):
    with pytest.raises(ConfigurationError, match="Model 'C' requires"):
        Backmapper(model="C")

    with pytest.raises(ConfigurationError, match="custom_model_num_layers"):
        Backmapper(
            model="C",
            custom_model_checkpoint_path=tmp_path / "fake.pt",
            custom_model_num_timesteps=10,
            custom_model_num_layers=0,
            custom_model_dim_hidden=64,
            custom_model_cutoff=8.0,
        )

    with pytest.raises(CheckpointNotFoundError):
        Backmapper(
            model="C",
            custom_model_checkpoint_path=tmp_path / "does_not_exist.pt",
            custom_model_num_timesteps=10,
            custom_model_num_layers=2,
            custom_model_dim_hidden=64,
            custom_model_cutoff=8.0,
        )

    # Builtin S/M/L strictly uses weights_only=True
    seen_weights_only = []
    orig_torch_load = torch.load

    def spy_load(path, *args, **kwargs):
        seen_weights_only.append(kwargs.get("weights_only"))
        return orig_torch_load(path, *args, **kwargs)

    monkeypatch.setattr(torch, "load", spy_load)
    _ = Backmapper(model="S", device="cpu")
    assert seen_weights_only == [True]

    # Custom model -m C: simulate UnpicklingError on weights_only=True -> fallback to weights_only=False
    base_s = Backmapper(model="S", device="cpu")
    assert base_s.model is not None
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
            custom_model_checkpoint_path=custom_ckpt,
            custom_model_num_timesteps=20,
            custom_model_num_layers=2,
            custom_model_dim_hidden=128,
            custom_model_cutoff=8.0,
            device="cpu",
            logger=logger,
        )
    assert call_flags == [True, False]
    assert "weights_only=False" in caplog.text
    assert custom_engine.model is not None


def test_cli_flags_errors_and_keep_intermediates(tmp_path, capsys):
    parser = _build_parser()
    option_strings = {opt for action in parser._actions for opt in action.option_strings}

    # --diffuser and excluded stretch flags must NOT exist
    for forbidden in (
        "--diffuser",
        "--precision",
        "--compile",
        "--torch-compile",
        "--report",
        "--best-of",
        "--force-field",
        "--restraints",
        "--pbc",
    ):
        assert forbidden not in option_strings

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

    # Invalid output format -> exit 1 with [ERROR] on stderr
    with pytest.raises(SystemExit) as exc_bad_out:
        main([str(DATA_DIR / "cg_2lcn.pdb"), "-o", str(tmp_path / "bad.xyz")])
    assert exc_bad_out.value.code == 1
    assert "[ERROR]" in capsys.readouterr().err

    # Missing input file -> exit 1 with [ERROR] on stderr
    with pytest.raises(SystemExit) as exc_missing:
        main([str(tmp_path / "missing.pdb"), "-o", str(tmp_path / "out.pdb")])
    assert exc_missing.value.code == 1
    assert "[ERROR]" in capsys.readouterr().err

    # -k intermediate files placed before extension (run in subprocess so capsys doesn't close StreamHandler)
    import subprocess

    out_pdb = tmp_path / "kept.pdb"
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
            "-k",
            "--skip-fix-structure",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert out_pdb.is_file()
    assert (tmp_path / "kept_#1-SAMPLING.pdb").is_file()
    assert (tmp_path / "kept_#2-ADD-HYDROGEN.pdb").is_file()


def test_unload_model_then_backmap_raises_model_load_error():
    engine = Backmapper(model="S", fix_structure_model="S", device="cpu", seed=42)
    cg_sys = load(DATA_DIR / "cg_2lcn.pdb")
    engine.unload_model()
    with pytest.raises(ModelLoadError, match="not loaded"):
        engine.backmap(cg_sys)


def test_missing_ca_target_vs_non_target_in_backmapper(tmp_path):
    engine = Backmapper(model="S", fix_structure_model="S", device="cpu", seed=42)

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
    out_sys = engine.backmap(sys_partial, skip_add_hydrogen=True, skip_fix_structure=True)
    assert np.isfinite(out_sys.heavy_coordinates[1, :4]).all()
