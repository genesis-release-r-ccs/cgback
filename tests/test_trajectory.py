from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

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


def test_align_previous_frame_to_ca_collinear_continuity_and_se3_invariance():
    """B11: Near-collinear 3-residue chain crossing 180 deg transports CB smoothly (< 0.1 A jump)."""
    from cgback.system import System
    from cgback.topology import HEAVY_ATOM_TYPE_ENCODER, RESIDUE_TYPE_ENCODER

    def _make_3ala(ca1_y: float) -> System:
        heavy = np.full((3, 15, 3), np.nan, dtype=np.float32)
        hydro = np.full((3, 16, 3), np.nan, dtype=np.float32)
        heavy[0, 1] = [-3.8, 0.0, 0.0]
        heavy[1, 1] = [0.0, ca1_y, 0.0]
        heavy[2, 1] = [3.8, 0.0, 0.0]
        cb_slot = HEAVY_ATOM_TYPE_ENCODER["ALA"]["CB"]
        heavy[:, cb_slot] = heavy[:, 1] + np.array([0.0, 0.0, 1.5], dtype=np.float32)
        return System(
            chain_ids=np.array([0, 0, 0], dtype=np.uint32),
            residue_types=np.full(3, RESIDUE_TYPE_ENCODER["ALA"], dtype=np.uint8),
            loc_types=np.array([0b01, 0b00, 0b10], dtype=np.uint8),
            heavy_coordinates=heavy,
            hydrogen_coordinates=hydro,
            heavy_mask=np.ones(3, dtype=bool),
            hydrogen_mask=np.ones(3, dtype=bool),
        )

    sys_prev = _make_3ala(+0.01)
    sys_curr = _make_3ala(-0.01)
    cb_slot = HEAVY_ATOM_TYPE_ENCODER["ALA"]["CB"]
    aligned = align_previous_frame_to_ca(sys_prev, sys_curr, np.array([0, 1, 2], dtype=np.intp))
    assert aligned is not None
    # Without stabilization, CB flipped 180 deg (~3.0 A jump); with B11, jump < 0.1 A
    cb_jump = np.linalg.norm(aligned[1, cb_slot] - np.array([0.0, 0.0, 1.5], dtype=np.float32))
    assert cb_jump < 0.1

    # Also verify exact rigid SE(3) invariance on a 5-residue chain containing a near-collinear center
    heavy5 = np.full((5, 15, 3), np.nan, dtype=np.float32)
    heavy5[:, 1] = [
        [-7.0, 2.0, 0.0],
        [-3.8, 0.0, 0.0],
        [0.0, 0.01, 0.0],  # near-collinear triplet (1, 2, 3) within non-collinear window [0..4]
        [3.8, 0.0, 0.0],
        [7.0, 0.0, 2.5],
    ]
    heavy5[:, cb_slot] = heavy5[:, 1] + np.array([0.3, -1.1, 0.9], dtype=np.float32)
    sys5_prev = System(
        chain_ids=np.zeros(5, dtype=np.uint32),
        residue_types=np.full(5, RESIDUE_TYPE_ENCODER["ALA"], dtype=np.uint8),
        loc_types=np.array([0b01, 0, 0, 0, 0b10], dtype=np.uint8),
        heavy_coordinates=heavy5,
        hydrogen_coordinates=np.full((5, 16, 3), np.nan, dtype=np.float32),
        heavy_mask=np.ones(5, dtype=bool),
        hydrogen_mask=np.ones(5, dtype=bool),
    )
    theta = np.deg2rad(65.0)
    rot = np.array(
        [
            [np.cos(theta), -np.sin(theta), 0.0],
            [np.sin(theta), np.cos(theta), 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    sys5_curr = sys5_prev.clone()
    valid5 = np.isfinite(sys5_prev.heavy_coordinates).all(axis=-1)
    sys5_curr.heavy_coordinates[valid5] = (
        sys5_prev.heavy_coordinates[valid5].astype(np.float64) @ rot.T + np.array([5.0, -3.0, 2.0])
    ).astype(np.float32)
    aligned5 = align_previous_frame_to_ca(sys5_prev, sys5_curr, np.arange(5, dtype=np.intp))
    assert aligned5 is not None
    expected5 = sys5_curr.heavy_coordinates - sys5_curr.heavy_coordinates[:, 1:2, :]
    assert np.allclose(aligned5[valid5], expected5[valid5], atol=1e-4)


def test_trajectory_ca_selection_hetatm_update_streaming_and_zero_box(tmp_path, monkeypatch):
    """B7, B8, B9-partial, B10-partial: mock mdtraj (iterload) and MDAnalysis backends."""
    import types

    import pytest

    from cgback.exceptions import InputFileError

    top_pdb = tmp_path / "top_with_ions_and_ptm.pdb"
    top_pdb.write_text(
        "\n".join(
            [
                "CRYST1   50.000   50.000   50.000  90.00  90.00  90.00 P 1           1",
                "ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00  0.00           N",
                "ATOM      2  CA  ALA A   1       1.450   0.000   0.000  1.00  0.00           C",
                "ATOM      3  C   ALA A   1       2.000   1.400   0.000  1.00  0.00           C",
                "ATOM      4  O   ALA A   1       1.300   2.400   0.000  1.00  0.00           O",
                "ATOM      5  CB  ALA A   1       1.900  -0.700   1.200  1.00  0.00           C",
                "ATOM      6  N   GLY A   2       3.300   1.400   0.000  1.00  0.00           N",
                "ATOM      7  CA  GLY A   2       4.000   2.600   0.000  1.00  0.00           C",
                "ATOM      8  C   GLY A   2       5.500   2.500   0.000  1.00  0.00           C",
                "ATOM      9  O   GLY A   2       6.100   1.400   0.000  1.00  0.00           O",
                "ATOM     10  CA  SEP A   3       7.000   2.500   0.000  1.00  0.00           C",
                "TER",
                "HETATM   11  CA   CA A 101      10.000  10.000  10.000  1.00  0.00          CA",
                "HETATM   12  O   HOH A 102      12.000  12.000  12.000  1.00  0.00           O",
                "HETATM   13  H1  HOH A 102      12.900  12.000  12.000  1.00  0.00           H",
                "END",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    traj_xtc = tmp_path / "traj.xtc"
    traj_xtc.write_bytes(b"mock-xtc")

    # Shared mock topology description: 2 protein residues (ALA, GLY) + SEP PTM (CA) + Ca2+ (CA) + HOH (O, H1)
    class _MockElem:
        def __init__(self, symbol: str):
            self.symbol = symbol

    class _MockChain:
        def __init__(self, chain_id: str):
            self.chain_id = chain_id

    class _MockAtom:
        def __init__(self, index: int, name: str, elem: str, chain_id: str):
            self.index = index
            self.name = name
            self.element = _MockElem(elem)
            self.chainID = chain_id

    class _MockRes:
        def __init__(self, name: str, chain_id: str, resseq: int, atoms: list[_MockAtom]):
            self.name = name
            self.resname = name
            self.chain = _MockChain(chain_id)
            self.resSeq = resseq
            self.resnum = resseq
            self.atoms = atoms

    def _build_mock_residues(include_hetatm: bool = True) -> list[_MockRes]:
        res = [
            _MockRes("ALA", "A", 1, [_MockAtom(0, "CA", "C", "A")]),
            _MockRes("GLY", "A", 2, [_MockAtom(1, "CA", "C", "A")]),
            _MockRes("SEP", "A", 3, [_MockAtom(2, "CA", "C", "A")]),
        ]
        if include_hetatm:
            res.extend(
                [
                    _MockRes("CA", "A", 101, [_MockAtom(3, "CA", "Ca", "A")]),
                    _MockRes(
                        "HOH",
                        "A",
                        102,
                        [_MockAtom(4, "O", "O", "A"), _MockAtom(5, "H1", "H", "A")],
                    ),
                ]
            )
        return res

    # --- 1. Mock mdtraj with iterload ---
    iterload_calls: list[tuple[str, str, int]] = []
    chunks_yielded = 0

    class _MockChunk:
        def __init__(self, xyz: np.ndarray, unitcell_vectors: np.ndarray | None):
            self.xyz = xyz
            self.n_frames = xyz.shape[0]
            self.unitcell_vectors = unitcell_vectors
            self.topology = types.SimpleNamespace(residues=_build_mock_residues(include_hetatm=True))

    def _mock_iterload(traj_p: str, top: str, chunk: int = 100):
        nonlocal chunks_yielded
        iterload_calls.append((traj_p, top, chunk))
        # Chunk 0: frames 0, 1 (frame 1 has all-zero box!)
        xyz0 = np.array(
            [
                [[0.1, 0.0, 0.0], [0.4, 0.2, 0.0], [9.9, 9.9, 9.9], [2.0, 2.0, 2.0], [3.0, 3.0, 3.0], [3.1, 3.0, 3.0]],
                [[0.2, 0.0, 0.0], [0.5, 0.2, 0.0], [9.9, 9.9, 9.9], [2.5, 2.0, 2.0], [3.5, 3.0, 3.0], [3.6, 3.0, 3.0]],
            ],
            dtype=np.float32,
        )
        uc0 = np.array(
            [
                np.diag([6.0, 6.0, 6.0]),
                np.zeros((3, 3)),  # zero box must NOT overwrite base_system's CRYST1/box!
            ],
            dtype=np.float64,
        )
        chunks_yielded += 1
        yield _MockChunk(xyz0, uc0)
        # Chunk 1: should NOT be consumed when stop=2!
        chunks_yielded += 1
        yield _MockChunk(xyz0, uc0)

    def _fail_load(*args, **kwargs):
        raise AssertionError("mdtraj.load must not be called when iterload is present")

    fake_mdtraj = types.ModuleType("mdtraj")
    fake_mdtraj.iterload = _mock_iterload  # type: ignore[attr-defined]
    fake_mdtraj.load = _fail_load  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mdtraj", fake_mdtraj)

    frames = list(iter_trajectory_frames(top_pdb, traj_xtc, start=0, stop=2, stride=1))
    assert len(frames) == 2
    assert chunks_yielded == 1  # B9-partial: stopped before consuming chunk 1!
    assert iterload_calls and iterload_calls[0][2] == 100

    # B7: CA coordinates come from ALA(0) and GLY(1), NOT SEP(2) or Ca2+(3)
    assert np.allclose(frames[0][1].heavy_coordinates[:, 1], [[1.0, 0.0, 0.0], [4.0, 2.0, 0.0]])
    assert np.allclose(frames[1][1].heavy_coordinates[:, 1], [[2.0, 0.0, 0.0], [5.0, 2.0, 0.0]])

    # B8: hetatm_records and hetatm_coordinates updated (nm -> A, excluding H1 & SEP)
    assert frames[0][1].hetatm_records is not None
    assert frames[1][1].hetatm_records is not None
    # Note: SEP ATOM record is at index 0 of hetatm_records, Ca2+ at 1, HOH O at 2, HOH H1 at 3
    assert np.allclose(
        [frames[1][1].hetatm_records[1].x, frames[1][1].hetatm_records[2].x], [25.0, 35.0]
    )
    assert frames[1][1].hetatm_coordinates is not None
    assert np.allclose(frames[1][1].hetatm_coordinates[1], [25.0, 20.0, 20.0])
    assert np.allclose(frames[1][1].hetatm_coordinates[2], [35.0, 30.0, 30.0])

    # B10-partial: Frame 0 got 60 A box; Frame 1 (zero box) preserved base_system's 50 A box!
    assert frames[0][1].cryst1 is not None and "60.000" in frames[0][1].cryst1
    assert frames[1][1].cryst1 is not None and "50.000" in frames[1][1].cryst1
    assert frames[1][1].box_vectors is not None and np.allclose(np.diag(frames[1][1].box_vectors), [50.0, 50.0, 50.0])

    # B7 mismatch check raises InputFileError
    class _BadChunk:
        n_frames = 1
        xyz = np.zeros((1, 1, 3), dtype=np.float32)
        unitcell_vectors = None
        topology = types.SimpleNamespace(residues=[_MockRes("ALA", "A", 1, [_MockAtom(0, "CA", "C", "A")])])

    fake_mdtraj.iterload = lambda *a, **kw: iter([_BadChunk()])  # type: ignore[attr-defined]
    with pytest.raises(InputFileError):
        list(iter_trajectory_frames(top_pdb, traj_xtc))

    # --- 2. Mock MDAnalysis (with missing HETATM in mock topology + zero-box guard) ---
    monkeypatch.setitem(sys.modules, "mdtraj", None)  # force ImportError -> MDAnalysis path

    class _MockAtomGroup:
        def __init__(self, indices: list[int], positions_ref: np.ndarray):
            self._indices = indices
            self._pos_ref = positions_ref

        @property
        def positions(self) -> np.ndarray:
            return self._pos_ref[self._indices]

    class _MockAtomsSeq:
        def __init__(self, positions_ref: np.ndarray):
            self._pos_ref = positions_ref

        def __getitem__(self, indices: list[int]) -> _MockAtomGroup:
            return _MockAtomGroup(indices, self._pos_ref)

    pos_buf = np.zeros((6, 3), dtype=np.float32)

    class _MockTimestep:
        def __init__(self, frame: int, pos: np.ndarray, box: np.ndarray):
            self.frame = frame
            self._pos = pos
            self.triclinic_dimensions = box

    class _MockTraj:
        def __init__(self):
            self._steps = [
                _MockTimestep(
                    0,
                    np.array([[1.0, 0.0, 0.0], [4.0, 2.0, 0.0], [9.0, 9.0, 9.0], [21.0, 20.0, 20.0], [31.0, 30.0, 30.0], [32.0, 30.0, 30.0]], dtype=np.float32),
                    np.zeros((3, 3), dtype=np.float64),  # zero box must preserve 50 A
                )
            ]

        def __getitem__(self, sl):
            for ts in self._steps[sl]:
                pos_buf[:] = ts._pos
                yield ts

    class _MockUniverse:
        def __init__(self, top_p: str, traj_p: str):
            self.residues = _build_mock_residues(include_hetatm=True)
            self.atoms = _MockAtomsSeq(pos_buf)
            self.trajectory = _MockTraj()

    fake_mda = types.ModuleType("MDAnalysis")
    fake_mda.Universe = _MockUniverse  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "MDAnalysis", fake_mda)

    mda_frames = list(iter_trajectory_frames(top_pdb, traj_xtc))
    assert len(mda_frames) == 1
    assert np.allclose(mda_frames[0][1].heavy_coordinates[:, 1], [[1.0, 0.0, 0.0], [4.0, 2.0, 0.0]])
    assert mda_frames[0][1].hetatm_coordinates is not None
    assert np.allclose(mda_frames[0][1].hetatm_coordinates[1], [21.0, 20.0, 20.0])
    assert np.allclose(mda_frames[0][1].hetatm_coordinates[2], [31.0, 30.0, 30.0])
    assert mda_frames[0][1].cryst1 is not None and "50.000" in mda_frames[0][1].cryst1

    # Graceful handling when mock topology omits HETATM atoms completely
    class _MockUniverseNoHet(_MockUniverse):
        def __init__(self, top_p: str, traj_p: str):
            super().__init__(top_p, traj_p)
            self.residues = _build_mock_residues(include_hetatm=False)

    fake_mda.Universe = _MockUniverseNoHet  # type: ignore[attr-defined]
    mda_nohet = list(iter_trajectory_frames(top_pdb, traj_xtc))
    assert len(mda_nohet) == 1
    assert np.allclose(mda_nohet[0][1].heavy_coordinates[:, 1], [[1.0, 0.0, 0.0], [4.0, 2.0, 0.0]])


def test_live_mdtraj_bug30_free_aa_hetatm_bug31_chain_break_and_bug38_re11(tmp_path):
    mdtraj = pytest.importorskip("mdtraj")
    from cgback.exceptions import ConfigurationError, InputFileError

    # Build topology PDB with protein ALA A 1, GLY A 2 + free HETATM GLY B 501 + HETATM ALA B 502
    top_pdb = tmp_path / "top_free_aa.pdb"
    top_pdb.write_text(
        "\n".join(
            [
                "CRYST1   50.000   50.000   50.000  90.00  90.00  90.00 P 1           1",
                "ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00  0.00           N  ",
                "ATOM      2  CA  ALA A   1       1.450   0.000   0.000  1.00  0.00           C  ",
                "ATOM      3  C   ALA A   1       2.000   1.400   0.000  1.00  0.00           C  ",
                "ATOM      4  O   ALA A   1       1.300   2.400   0.000  1.00  0.00           O  ",
                "ATOM      5  CB  ALA A   1       1.900  -0.700   1.200  1.00  0.00           C  ",
                "ATOM      6  N   GLY A   2       3.300   1.400   0.000  1.00  0.00           N  ",
                "ATOM      7  CA  GLY A   2       4.000   2.600   0.000  1.00  0.00           C  ",
                "ATOM      8  C   GLY A   2       5.500   2.500   0.000  1.00  0.00           C  ",
                "ATOM      9  O   GLY A   2       6.100   1.400   0.000  1.00  0.00           O  ",
                "TER",
                "HETATM   10  N   GLY B 501      20.000  20.000  20.000  1.00  0.00           N  ",
                "HETATM   11  CA  GLY B 501      21.400  20.000  20.000  1.00  0.00           C  ",
                "HETATM   12  CA  ALA B 502      25.000  20.000  20.000  1.00  0.00           C  ",
                "END",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    t_base = mdtraj.load_pdb(str(top_pdb))
    assert t_base.n_atoms == 12
    # Frame 0: CA[0]-CA[1] ~ 3.6 A (1 chain); Frame 1: CA[1] jumps +15 A in x (2 chains!)
    xyz0 = t_base.xyz[0].copy()  # nm
    xyz1 = t_base.xyz[0].copy()
    xyz1[6] = xyz1[1] + np.array([1.2, 0.0, 0.0], dtype=np.float32)  # 12.0 A in nm
    xyz1[10:] += np.array([0.2, 0.0, 0.0], dtype=np.float32)  # HETATMs move +2 A

    traj_xtc = tmp_path / "live.xtc"
    t_traj = mdtraj.Trajectory(
        xyz=np.stack([xyz0, xyz1], axis=0),
        topology=t_base.topology,
        unitcell_lengths=np.array([[5.0, 5.0, 5.0], [6.0, 6.0, 6.0]], dtype=np.float32),
        unitcell_angles=np.array([[90.0, 90.0, 90.0], [90.0, 90.0, 90.0]], dtype=np.float32),
    )
    t_traj.save_xtc(str(traj_xtc))

    # BUG-30 + BUG-31 + BUG-17 via live mdtraj
    frames = list(iter_trajectory_frames(top_pdb, traj_xtc, chain_break_cutoff=4.5))
    assert len(frames) == 2
    assert len(frames[0][1]) == 2 and len(frames[1][1]) == 2
    assert frames[0][1].num_chains == 1
    assert list(frames[0][1].loc_types) == [0b01, 0b10]
    # Frame 1 recomputes chain_break_cutoff -> splits into 2 chains!
    assert frames[1][1].num_chains == 2
    assert list(frames[1][1].loc_types) == [0b11, 0b11]
    assert frames[1][1].hetatm_records is not None
    assert [r.res_name for r in frames[1][1].hetatm_records] == ["GLY", "GLY", "ALA"]
    assert frames[1][1].hetatm_records[1].x == pytest.approx(23.4, abs=0.05)
    assert frames[0][1].cryst1 is not None and "50.000" in frames[0][1].cryst1
    assert frames[1][1].cryst1 is not None and "60.000" in frames[1][1].cryst1

    # chain_break_cutoff=0.0 disables per-frame break splitting
    frames_no_brk = list(iter_trajectory_frames(top_pdb, traj_xtc, chain_break_cutoff=0.0))
    assert frames_no_brk[1][1].num_chains == 1

    # BUG-38 & RE-11: validation and error wrapping
    with pytest.raises(InputFileError):
        iter_trajectory_frames(tmp_path / "missing_top.pdb", top_pdb)
    corrupt_xtc = tmp_path / "corrupt.xtc"
    corrupt_xtc.write_bytes(b"not-a-valid-xtc-binary-stream")
    with pytest.raises(InputFileError):
        list(iter_trajectory_frames(top_pdb, corrupt_xtc))
    for bad_kw in (
        {"start": True},
        {"start": 1.5},
        {"stride": 0},
        {"stride": True},
        {"stop": -1},
        {"chain_break_cutoff": -1.0},
    ):
        with pytest.raises(ConfigurationError):
            iter_trajectory_frames(top_pdb, **bad_kw)  # type: ignore[arg-type]

    # Empty HETATM-only MODEL 2 rejected by iter_trajectory_frames
    het_m2 = tmp_path / "het_m2.pdb"
    het_m2.write_text(
        "MODEL        1\nATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C  \nENDMDL\n"
        "MODEL        2\nHETATM    2  ZN  ZN  Z 501      10.000   0.000   0.000  1.00  0.00          ZN  \nENDMDL\n"
    )
    with pytest.raises(InputFileError, match="no valid residues"):
        list(iter_trajectory_frames(het_m2))


def test_bug17_per_frame_cryst1_multi_model_backmap_trajectory_roundtrip(tmp_path):
    base = cgback.load(DATA_DIR / "cg_2lcn.pdb")
    f1 = base.clone()
    f1.cryst1 = "CRYST1   50.000   50.000   50.000  90.00  90.00  90.00 P 1           1"
    f2 = base.clone()
    f2.cryst1 = "CRYST1   60.000   60.000   60.000  90.00  90.00  90.00 P 1           1"
    in_multi = tmp_path / "multi_cryst.pdb"
    out_multi = tmp_path / "out_multi_cryst.pdb"
    write_models([f1, f2], in_multi)

    bm = Backmapper(config=BackmapConfig(model="S", device="cpu", seed=42))
    out_frames, _ = bm.backmap_trajectory(in_multi, out_multi)
    assert len(out_frames) == 2
    reloaded = load_models(out_multi)
    assert [m.cryst1 for m in reloaded] == [f1.cryst1, f2.cryst1]
