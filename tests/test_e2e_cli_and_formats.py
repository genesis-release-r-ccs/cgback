"""End-to-end CLI and cross-format I/O tests for CGBack."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from cgback import BackmapConfig, Backmapper, CustomModelConfig, load, load_models, write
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

    rep = json.loads((tmp_path / "run_a.json").read_text(encoding="utf-8"))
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
