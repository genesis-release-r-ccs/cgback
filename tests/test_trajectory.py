from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np

import cgback
from cgback import BackmapConfig, Backmapper, load_models, write_models
from cgback.trajectory import align_previous_frame_to_ca, iter_trajectory_frames

DATA_DIR = Path(__file__).parent / "data"


def test_align_previous_frame_to_ca_exact_rigid_se3_transport():
    """Rigid rotation + translation of CA backbone transports heavy atoms with near-zero error."""
    sys_prev = cgback.load(DATA_DIR / "aa_2lcn.pdb")

    # Construct an arbitrary 3D rotation matrix (90 deg around [1, 1, 1]/sqrt(3)) + translation
    axis = np.array([1.0, 1.0, 1.0], dtype=np.float64)
    axis /= np.linalg.norm(axis)
    theta = np.deg2rad(73.0)
    k = np.array(
        [
            [0.0, -axis[2], axis[1]],
            [axis[2], 0.0, -axis[0]],
            [-axis[1], axis[0], 0.0],
        ],
        dtype=np.float64,
    )
    rot = np.eye(3) + np.sin(theta) * k + (1.0 - np.cos(theta)) * (k @ k)
    shift = np.array([15.2, -8.4, 22.1], dtype=np.float64)

    sys_curr = sys_prev.clone()
    valid = np.isfinite(sys_prev.heavy_coordinates).all(axis=-1)
    transformed = np.full_like(sys_prev.heavy_coordinates, np.nan)
    transformed[valid] = (sys_prev.heavy_coordinates[valid].astype(np.float64) @ rot.T + shift).astype(
        np.float32
    )
    sys_curr.heavy_coordinates = transformed

    indexes = np.arange(len(sys_prev), dtype=np.intp)
    aligned_local = align_previous_frame_to_ca(sys_prev, sys_curr, indexes)
    assert aligned_local is not None
    expected_local = sys_curr.heavy_coordinates - sys_curr.heavy_coordinates[:, 1:2, :]
    assert np.allclose(aligned_local[valid], expected_local[valid], atol=1e-4)


def test_multimodel_trajectory_slicing_and_sdedit_temporal_coherence(tmp_path):
    base = cgback.load(DATA_DIR / "cg_2lcn.pdb")
    frames_in = []
    rng = np.random.default_rng(123)
    for k in range(4):
        f = base.clone()
        # Small realistic CGMD thermal jitter (0.15 A) around previous CA trace
        jitter = rng.normal(0.0, 0.15, size=(len(f), 3)).astype(np.float32) if k > 0 else 0.0
        f.heavy_coordinates[:, 1, :] = base.heavy_coordinates[:, 1, :] + jitter
        frames_in.append(f)

    traj_pdb = tmp_path / "cg_traj.pdb"
    write_models(frames_in, traj_pdb)

    # Test stride slicing via iter_trajectory_frames
    sliced = list(iter_trajectory_frames(traj_pdb, start=0, stop=4, stride=2))
    assert [idx for idx, _ in sliced] == [0, 2]

    # Backmap full trajectory with SDEdit temporal coherence enabled
    out_traj = tmp_path / "aa_traj.pdb"
    bm = Backmapper(config=BackmapConfig(model="S", device="cpu", seed=42))
    out_frames, report = bm.backmap_trajectory(
        traj_pdb,
        out_traj,
        temporal_coherence=True,
        warm_start_step=8,
    )
    assert len(out_frames) == 4
    assert report.num_frames == 4
    assert out_traj.is_file()
    reloaded = load_models(out_traj)
    assert len(reloaded) == 4
    for frame in reloaded:
        assert frame.check_quality().is_clean


def test_cli_all_models_opt_in_and_num_samples_ensemble(tmp_path):
    base = cgback.load(DATA_DIR / "cg_2lcn.pdb")
    f2 = base.clone()
    f2.heavy_coordinates[:, 1, 0] += 0.2
    multi_pdb = tmp_path / "two_models.pdb"
    write_models([base, f2], multi_pdb)

    # Default (no --all-models): outputs only the first model
    out_single = tmp_path / "single.pdb"
    p1 = subprocess.run(
        [
            sys.executable,
            "-m",
            "cgback.backmapper_app",
            str(multi_pdb),
            "-o",
            str(out_single),
            "-m",
            "S",
            "-d",
            "cpu",
            "-q",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p1.returncode == 0, p1.stderr
    assert len(load_models(out_single)) == 1

    # With --all-models --temporal-coherence: outputs both models cleanly
    out_all = tmp_path / "all.pdb"
    p2 = subprocess.run(
        [
            sys.executable,
            "-m",
            "cgback.backmapper_app",
            str(multi_pdb),
            "-o",
            str(out_all),
            "-m",
            "S",
            "-d",
            "cpu",
            "--all-models",
            "--temporal-coherence",
            "-q",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p2.returncode == 0, p2.stderr
    loaded_all = load_models(out_all)
    assert len(loaded_all) == 2
    assert all(m.check_quality().is_clean for m in loaded_all)

    # With --num-samples 2: writes 2 distinct clean MODEL conformers
    out_ens = tmp_path / "ensemble.cif"
    p3 = subprocess.run(
        [
            sys.executable,
            "-m",
            "cgback.backmapper_app",
            str(DATA_DIR / "cg_2lcn.pdb"),
            "-o",
            str(out_ens),
            "-m",
            "S",
            "-d",
            "cpu",
            "--num-samples",
            "2",
            "-q",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p3.returncode == 0, p3.stderr
    ens = load_models(out_ens)
    assert len(ens) == 2
    assert not np.allclose(ens[0].heavy_coordinates[:, 5], ens[1].heavy_coordinates[:, 5], equal_nan=True)
    assert all(m.check_quality().is_clean for m in ens)
