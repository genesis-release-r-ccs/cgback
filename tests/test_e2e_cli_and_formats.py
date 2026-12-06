"""End-to-end CLI and cross-format I/O tests for CGBack."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from cgback import (
    BackmapConfig,
    Backmapper,
    CustomModelConfig,
    load,
    load_models,
    write,
    write_models,
)
from cgback.topology import RESIDUE_TYPE_ENCODER

DATA_DIR = Path(__file__).parent / "data"


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "cgback.backmapper_app", *args],
        capture_output=True,
        text=True,
        check=False,
    )


def test_e2e_cli_models_determinism_keep_report_and_check_only(tmp_path: Path) -> None:
    out_a = tmp_path / "run_a.pdb"
    out_b = tmp_path / "run_b.pdb"
    report_a = tmp_path / "report_a.json"
    res_a = _run_cli(
        str(DATA_DIR / "cg_2lcn.pdb"),
        "-o",
        str(out_a),
        "-m",
        "S",
        "-d",
        "cpu",
        "-s",
        "123",
        "-k",
        "--report",
        str(report_a),
        "--max-edges",
        "2000",
    )
    res_b = _run_cli(
        str(DATA_DIR / "cg_2lcn.pdb"),
        "-o",
        str(out_b),
        "-m",
        "S",
        "-d",
        "cpu",
        "-s",
        "123",
        "--max-edges",
        "2000",
    )
    assert res_a.returncode == 0, res_a.stderr
    assert res_b.returncode == 0, res_b.stderr
    assert res_a.stdout == "" and res_b.stdout == ""
    assert out_a.read_text(encoding="utf-8") == out_b.read_text(encoding="utf-8")
    assert (tmp_path / "run_a_#1-SAMPLING.pdb").is_file()
    assert (tmp_path / "run_a_#2-ADD-HYDROGEN.pdb").is_file()

    assert report_a.is_file()
    rep = json.loads(report_a.read_text(encoding="utf-8"))
    assert rep["model"] == "S"
    assert rep["quality"]["total_artifacts"] == 0
    assert rep["refinement_converged"] is True

    # --check-only --strict with explicit --report path
    chk_json = tmp_path / "check_report.json"
    res_chk = _run_cli(
        str(out_a),
        "--check-only",
        "--strict",
        "--report",
        str(chk_json),
        "--ascii",
        "--no-color",
    )
    assert res_chk.returncode == 0, res_chk.stderr
    assert res_chk.stdout == ""
    assert all(ord(c) < 128 for c in res_chk.stderr)
    chk_data = json.loads(chk_json.read_text(encoding="utf-8"))
    assert chk_data["total_artifacts"] == 0


def test_e2e_cross_format_pdb_cif_gzip_metadata_roundtrip(tmp_path: Path) -> None:
    """PDB <-> mmCIF <-> .gz preserves chain IDs, resnums, icodes, CRYST1, B-factors, HETATM, and DNA."""
    cryst = "CRYST1   60.000   70.000   80.000  90.00  90.00  90.00 P 1           1"
    in_pdb = tmp_path / "complex_in.pdb"
    in_pdb.write_text(
        f"{cryst}\n"
        "ATOM      1  CA  ALA A  -2       0.000   0.000   0.000  1.00 94.50           C  \n"
        "ATOM      2  CA  GLY A  -1       3.800   0.000   0.000  1.00 88.20           C  \n"
        "ATOM      3  CA  SER A  -1A      7.600   0.000   0.000  1.00 76.10           C  \n"
        "ATOM      4  CA  CYX A   1      11.400   0.000   0.000  1.00 91.00           C  \n"
        "ATOM      5  CA  ASH A   2      15.200   0.000   0.000  1.00 90.00           C  \n"
        "ATOM      6  CA  GLH A   3      19.000   0.000   0.000  1.00 90.00           C  \n"
        "ATOM      7  CA  LYN A   4      22.800   0.000   0.000  1.00 90.00           C  \n"
        "HETATM    8  CA  MSE A   5      26.600   0.000   0.000  1.00 85.00           C  \n"
        "TER\n"
        "ATOM      9  P   DA  D   1      40.000  40.000  40.000  1.00 45.00           P  \n"
        "HETATM   10  ZN  ZN  Z 501      45.000  45.000  45.000  1.00 12.00          ZN  \n"
    )

    out_cif_gz = tmp_path / "complex_out.cif.gz"
    res = _run_cli(
        str(in_pdb),
        "-o",
        str(out_cif_gz),
        "-m",
        "S",
        "-d",
        "cpu",
        "-q",
    )
    assert res.returncode == 0, res.stderr
    assert out_cif_gz.is_file()

    sys_cif = load(out_cif_gz)
    assert len(sys_cif) == 8
    assert sys_cif.check_quality().is_clean
    assert list(sys_cif.residue_numbers) == [-2, -1, -1, 1, 2, 3, 4, 5]
    assert [c.strip() for c in sys_cif.insertion_codes] == ["", "", "A", "", "", "", "", ""]
    assert list(sys_cif.residue_types) == [
        RESIDUE_TYPE_ENCODER[r] for r in ("ALA", "GLY", "SER", "CYS", "ASP", "GLU", "LYS", "MET")
    ]
    assert sys_cif.box_vectors is not None
    assert np.allclose(np.diag(sys_cif.box_vectors), [60.0, 70.0, 80.0], atol=1e-2)
    assert sys_cif.heavy_b_factors is not None
    assert np.isclose(sys_cif.heavy_b_factors[0, 1], 94.50, atol=1e-2)
    assert sys_cif.hetatm_records is not None
    assert {(r.res_name, r.atom_name) for r in sys_cif.hetatm_records} == {("DA", "P"), ("ZN", "ZN")}

    # Write back to .pdb.gz and verify clean round-trip
    out_pdb_gz = tmp_path / "complex_rt.pdb.gz"
    write(sys_cif, out_pdb_gz)
    sys_rt = load(out_pdb_gz)
    assert len(sys_rt) == 8
    assert sys_rt.cryst1 is not None
    assert sys_rt.check_quality().is_clean


def test_e2e_cli_error_paths_and_chain_break_cutoff(tmp_path: Path) -> None:
    # Stretched CA-CA = 5.5 A: default splits chains, --chain-break-cutoff 0 keeps single chain
    stretched = tmp_path / "stretched.pdb"
    stretched.write_text(
        "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C  \n"
        "ATOM      2  CA  GLY A   2       5.500   0.000   0.000  1.00  0.00           C  \n"
    )
    out_split = tmp_path / "split.pdb"
    out_join = tmp_path / "join.pdb"
    r1 = _run_cli(str(stretched), "-o", str(out_split), "-m", "S", "-d", "cpu", "-q", "--skip-fix-structure")
    r2 = _run_cli(
        str(stretched),
        "-o",
        str(out_join),
        "-m",
        "S",
        "-d",
        "cpu",
        "-q",
        "--skip-fix-structure",
        "--chain-break-cutoff",
        "0",
    )
    assert r1.returncode == 0 and r2.returncode == 0
    assert load(out_split).num_chains == 2
    assert load(out_join, chain_break_cutoff=0.0).num_chains == 1

    # Invalid custom model flags, invalid timesteps, bad extension -> clean exit 1 on stderr
    assert _run_cli(str(DATA_DIR / "cg_2lcn.pdb"), "-m", "C", "-o", str(tmp_path / "x.pdb")).returncode == 1
    assert _run_cli(str(DATA_DIR / "cg_2lcn.pdb"), "-t", "0", "-o", str(tmp_path / "x.pdb")).returncode == 1
    assert _run_cli(str(DATA_DIR / "cg_2lcn.pdb"), "-o", str(tmp_path / "x.xyz")).returncode == 1

    # Random seed mode (-s none) succeeds cleanly
    out_rand = tmp_path / "rand.pdb"
    r_none = _run_cli(str(DATA_DIR / "cg_2lcn.pdb"), "-o", str(out_rand), "-m", "S", "-d", "cpu", "-s", "none", "-q")
    assert r_none.returncode == 0, r_none.stderr
    assert load(out_rand).check_quality().is_clean


def test_e2e_cli_custom_model_inherits_for_refinement(tmp_path: Path) -> None:
    """When -m C is passed without --fix-structure-model, refinement inherits custom model C cleanly."""
    import torch

    base = Backmapper(model="S", device="cpu")
    base._ensure_primary_model()
    assert base.model is not None
    ckpt = tmp_path / "custom_s.pt"
    torch.save(base.model.state_dict(), ckpt)

    out_pdb = tmp_path / "custom_out.pdb"
    bm = Backmapper(
        config=BackmapConfig(
            model="C",
            device="cpu",
            seed=42,
            custom_model=CustomModelConfig(
                checkpoint_path=ckpt,
                num_timesteps=20,
                num_layers=2,
                dim_hidden=128,
                cutoff=8.0,
            ),
        )
    )
    sys_out = bm.backmap_file(DATA_DIR / "cg_2lcn.pdb", out_pdb)
    assert sys_out.check_quality().is_clean
    assert bm._fix_model is None  # reused primary custom model directly!
    assert len(load_models(out_pdb)) == 1


def test_bug01_r2_report_flag_and_re01_re02_re03_re04_re11_cli_validation(tmp_path: Path) -> None:
    # BUG-01 / R2: `--report` requires explicit FILE (`--report a.pdb` or `a.pdb --report` fails rc=2 without touching a.pdb)
    a_pdb = tmp_path / "a.pdb"
    a_text = (DATA_DIR / "cg_partial.pdb").read_text(encoding="utf-8")
    a_pdb.write_text(a_text, encoding="utf-8")

    r_trap1 = _run_cli("--report", str(a_pdb), "-o", str(tmp_path / "out.pdb"), "-m", "S", "-d", "cpu")
    r_trap2 = _run_cli(str(a_pdb), "--report", "-o", str(tmp_path / "out.pdb"), "-m", "S", "-d", "cpu")
    assert r_trap1.returncode == 2 and r_trap2.returncode == 2
    assert a_pdb.read_text(encoding="utf-8") == a_text

    rep_json = tmp_path / "explicit_report.json"
    r_ok_rep = _run_cli(str(a_pdb), "-o", str(tmp_path / "out_ok.pdb"), "-m", "S", "-d", "cpu", "--report", str(rep_json), "-q")
    assert r_ok_rep.returncode == 0, r_ok_rep.stderr
    assert a_pdb.read_text(encoding="utf-8") == a_text
    assert rep_json.is_file() and json.loads(rep_json.read_text(encoding="utf-8"))["quality"]["is_clean"] is True

    # `--report=""`, directory, missing parent fail upfront before printing wordmark
    for bad_rep in ("", str(tmp_path), str(tmp_path / "no_such_dir" / "rep.json")):
        r_bad = _run_cli(str(a_pdb), "-o", str(tmp_path / "out.pdb"), "--report", bad_rep, "--no-color")
        assert r_bad.returncode == 1
        assert "Backmapping" not in r_bad.stderr

    # Literal `--report AUTO` writes `./AUTO` (resolved in cwd) without magic sentinel
    auto_proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "cgback.backmapper_app",
            str(a_pdb),
            "--check-only",
            "--report",
            "AUTO",
            "--no-color",
        ],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        check=False,
    )
    assert auto_proc.returncode == 0, auto_proc.stderr
    assert (tmp_path / "AUTO").is_file()
    assert json.loads((tmp_path / "AUTO").read_text(encoding="utf-8"))["num_residues"] == 3

    # RE-02: incompatible flag combinations fail cleanly
    for bad_flags in (
        ["--all-models", "--num-samples", "2"],
        ["--temporal-coherence"],
        ["--check-only", "--num-samples", "2"],
        ["--check-only", "--temporal-coherence"],
        ["--num-samples", "0"],
        ["--warm-start-step", "0"],
    ):
        r_inc = _run_cli(str(a_pdb), "-o", str(tmp_path / "out.pdb"), *bad_flags, "--no-color")
        assert r_inc.returncode == 1

    # RE-03 & RE-11: upfront path & missing input failures do not print wordmark
    r_miss = _run_cli(str(tmp_path / "missing.pdb"), "-o", str(tmp_path / "out.pdb"), "--no-color")
    assert r_miss.returncode == 1 and "═══" not in r_miss.stderr
    r_nodir = _run_cli(str(a_pdb), "-o", str(tmp_path / "no_dir" / "out.pdb"), "--no-color")
    assert r_nodir.returncode == 1 and "═══" not in r_nodir.stderr

    # RE-04: --check-only ignores irrelevant -e, -o bad.txt, -m C, -d bogus
    r_chk_ign = _run_cli(
        str(DATA_DIR / "aa_2lcn.pdb"),
        "--check-only",
        "-e",
        "-o",
        "bad.txt",
        "-m",
        "C",
        "-d",
        "bogus",
        "--no-color",
    )
    assert r_chk_ign.returncode == 0, r_chk_ign.stderr

    # RE-01: CLI displays clamped warm_start_step when --warm-start-step > -n
    multi_pdb = tmp_path / "m2.pdb"
    sys_cg_p = load(DATA_DIR / "cg_partial.pdb")
    write_models([sys_cg_p, sys_cg_p.clone()], multi_pdb)
    r_ws = _run_cli(
        str(multi_pdb),
        "-o",
        str(tmp_path / "m2_out.pdb"),
        "-m",
        "S",
        "-n",
        "5",
        "-d",
        "cpu",
        "--all-models",
        "--temporal-coherence",
        "--warm-start-step",
        "99",
        "--no-color",
    )
    assert r_ws.returncode == 0, r_ws.stderr
    assert "SDEdit t=5" in r_ws.stderr and "SDEdit t=99" not in r_ws.stderr


def test_bug06_bug07_bug16_re11_cli_check_only_strict_and_live_openmm_progress(tmp_path: Path) -> None:
    import pytest

    pytest.importorskip("openmm")

    # BUG-06: --check-only --all-models --strict catches artifact in MODEL 2; --ignore-existing masks input
    sys_clean = load(DATA_DIR / "aa_2lcn.pdb")
    sys_bad = sys_clean.clone()
    # Residue 1 is TRP (has CB at slot 5), residue 3 is SER (has CB at slot 5)
    sys_bad.heavy_coordinates[1, 5] = sys_bad.heavy_coordinates[3, 5]
    bad_m2 = tmp_path / "bad_m2.pdb"
    write_models([sys_clean, sys_bad], bad_m2)
    r_m2 = _run_cli(str(bad_m2), "--check-only", "--all-models", "--strict", "--no-color")
    assert r_m2.returncode == 1

    r_ign = _run_cli(str(DATA_DIR / "aa_2lcn.pdb"), "--check-only", "--ignore-existing", "--no-color")
    assert r_ign.returncode == 0

    # BUG-07 & RE-11: --strict with --skip-fix-structure fails; next_hint omits --model L when -m L or --skip-fix-structure
    r_strict_off = _run_cli(
        str(DATA_DIR / "aa_1a0s_with_penetration.pdb"),
        "-o",
        str(tmp_path / "strict_off.pdb"),
        "-m",
        "S",
        "-d",
        "cpu",
        "--skip-sampling",
        "--skip-add-hydrogen",
        "--skip-fix-structure",
        "--strict",
        "--no-color",
    )
    assert r_strict_off.returncode == 1
    assert "--model L" not in r_strict_off.stderr

    # BUG-16: CLI -e -v passes OpenMM Iteration / RMS force lines to stderr
    r_min_v = _run_cli(
        str(DATA_DIR / "cg_partial.pdb"),
        "-o",
        str(tmp_path / "min_v.pdb"),
        "-m",
        "S",
        "-d",
        "cpu",
        "-e",
        "--energy-minimization-device",
        "cpu",
        "--energy-minimization-max-iterations",
        "10",
        "--energy-minimization-log-interval",
        "5",
        "-v",
        "--no-color",
    )
    assert r_min_v.returncode == 0, r_min_v.stderr
    assert "RMS force:" in r_min_v.stderr
