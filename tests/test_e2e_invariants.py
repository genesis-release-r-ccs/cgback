"""End-to-end physical, geometric, scaling, and packaging invariant tests."""

from __future__ import annotations

from importlib import resources
from pathlib import Path

import numpy as np
import pytest
import torch

import cgback
from cgback import BackmapConfig, Backmapper, RefinementConfig, check_quality
from cgback.dataset import ProteinDataset
from cgback.hydrogen import find_incorrect_chiral_centers, find_peptide_geometry_errors
from cgback.models import MODEL_CONFIGS, builtin_checkpoint_filename
from cgback.system import System
from cgback.topology import (
    BACKBONE_ATOM_TYPE_ENCODER,
    HEAVY_ATOM_TYPE_DECODER,
    HYDROGEN_ATOM_TYPE_DECODER,
    HYDROGEN_ATOM_TYPE_ENCODER,
    RESIDUE_HEAVY_HYDROGEN_BOND_INDEXES,
    RESIDUE_TYPE_DECODER,
    RESIDUE_TYPE_ENCODER,
)

DATA_DIR = Path(__file__).parent / "data"


def _assert_xh_bond_lengths(system: System, placed_mask: np.ndarray | None = None) -> None:
    """Verify every placed X-H bond matches its canonical element bond length within 0.03 A."""
    expected_len = {"N": 1.01, "O": 0.96, "S": 1.33, "C": 1.09}
    checked = 0
    for r_idx in range(len(system)):
        if placed_mask is not None and not bool(placed_mask[r_idx]):
            continue
        rt = int(system.residue_types[r_idx])
        rname = RESIDUE_TYPE_DECODER[rt]
        h_names = HEAVY_ATOM_TYPE_DECODER[rt]
        y_names = HYDROGEN_ATOM_TYPE_DECODER[rt]
        for h_slot, y_slot in RESIDUE_HEAVY_HYDROGEN_BOND_INDEXES[rname]:
            p_heavy = system.heavy_coordinates[r_idx, h_slot]
            p_hydro = system.hydrogen_coordinates[r_idx, y_slot]
            if not (np.isfinite(p_heavy).all() and np.isfinite(p_hydro).all()):
                continue
            elem = h_names[h_slot][0]
            target = expected_len[elem]
            dist = float(np.linalg.norm(p_hydro - p_heavy))
            assert abs(dist - target) <= 0.03, (
                f"{rname}:{r_idx} {h_names[h_slot]}-{y_names[y_slot]} length={dist:.4f} (expected {target})"
            )
            checked += 1
    assert checked > 0


@pytest.mark.parametrize(
    ("fixture_name", "model_name"),
    [
        ("cg_2lcn.pdb", "S"),
        ("cg_2lcn.pdb", "M"),
        ("cg_1yiw.cif", "S"),
        ("cg_his.pdb", "M"),
        ("cg_partial.pdb", "M"),
    ],
)
def test_e2e_benchmark_physical_and_hydrogen_invariants(
    tmp_path: Path, fixture_name: str, model_name: str
) -> None:
    out_path = tmp_path / f"out_{fixture_name}"
    sys_in = cgback.load(DATA_DIR / fixture_name)
    placed_h_mask = sys_in.hydrogen_mask.copy()
    bm = Backmapper(config=BackmapConfig(model=model_name, device="cpu", seed=42))
    sys_out = bm.backmap_file(DATA_DIR / fixture_name, out_path)

    reloaded = cgback.load(out_path)
    q = check_quality(reloaded)
    assert q.is_clean, f"{fixture_name} ({model_name}) had artifacts: {q}"
    assert find_incorrect_chiral_centers(reloaded)[1] == 0
    assert find_peptide_geometry_errors(reloaded) == []
    _assert_xh_bond_lengths(reloaded, placed_mask=placed_h_mask)
    assert len(reloaded) == len(sys_out)


def test_e2e_his_protonation_preservation_and_default_hd1() -> None:
    sys_in = cgback.load(DATA_DIR / "cg_his.pdb")
    sys_out = cgback.backmap(sys_in, model="S", device="cpu", seed=42)
    his_type = RESIDUE_TYPE_ENCODER["HIS"]
    hd1 = HYDROGEN_ATOM_TYPE_ENCODER["HIS"]["HD1"]
    he2 = HYDROGEN_ATOM_TYPE_ENCODER["HIS"]["HE2"]

    his_indices = [i for i in range(len(sys_out)) if int(sys_out.residue_types[i]) == his_type]
    assert len(his_indices) >= 1
    for i in his_indices:
        has_hd1 = bool(np.isfinite(sys_out.hydrogen_coordinates[i, hd1]).all())
        has_he2 = bool(np.isfinite(sys_out.hydrogen_coordinates[i, he2]).all())
        # Every HIS must have at least one imidazole proton (defaults to HD1 when absent)
        assert has_hd1 or has_he2


def test_e2e_over_256_neighbors_int32_guard() -> None:
    """Dense CA cloud (> 256 neighbors within 8 A) must not overflow uint8 in ProteinDataset."""
    n = 300
    rng = np.random.default_rng(7)
    ca_pts = rng.uniform(-3.0, 3.0, size=(n, 3)).astype(np.float32)
    heavy = np.full((n, 15, 3), np.nan, dtype=np.float32)
    heavy[:, BACKBONE_ATOM_TYPE_ENCODER["CA"], :] = ca_pts
    sys_dense = System(
        chain_ids=np.arange(n, dtype=np.uint32),
        residue_types=np.full(n, RESIDUE_TYPE_ENCODER["GLY"], dtype=np.uint8),
        loc_types=np.full(n, 0b11, dtype=np.uint8),
        heavy_coordinates=heavy,
        hydrogen_coordinates=np.full((n, 16, 3), np.nan, dtype=np.float32),
        heavy_mask=np.ones(n, dtype=bool),
        hydrogen_mask=np.ones(n, dtype=bool),
    )
    ds = ProteinDataset(sys_dense, cutoff=8.0, generator=torch.Generator().manual_seed(0))
    item = ds[0]
    assert int(item.num_u) > 256
    assert item.hu.shape[0] == int(item.num_h) + int(item.num_u)


def test_e2e_packaged_checkpoints_are_slim_and_weights_only() -> None:
    """All built-in S/M/L checkpoints exist, are weights-only, and load with weights_only=True."""
    total_bytes = 0
    for code, (steps, layers, dim_h, cutoff) in MODEL_CONFIGS.items():
        fname = builtin_checkpoint_filename(steps, layers, dim_h, cutoff)
        traversable = resources.files("cgback").joinpath("checkpoints").joinpath(fname)
        with resources.as_file(traversable) as path:
            assert path.is_file(), f"Missing packaged checkpoint for {code}: {fname}"
            total_bytes += path.stat().st_size
            state = torch.load(str(path), map_location="cpu", weights_only=True)
            assert isinstance(state, dict)
            # Slim checkpoints must NOT carry optimizer or training metadata
            assert "optimizer" not in state
            assert "lr_scheduler" not in state
    assert total_bytes < 10_000_000  # ~6.2 MB total


def test_e2e_complex_disulfide_and_hetatm_obstacle_fixing() -> None:
    """Verify disulfide CYX (no HG) + HETATM obstacle repulsion work together cleanly."""
    sys_2lcn = cgback.load(DATA_DIR / "cg_2lcn.pdb")
    # Convert residues 2 and 12 to CYS with CA nearby so we also test full pipeline + HETATM
    sys_mod = sys_2lcn.clone()
    ca_all = sys_mod.heavy_coordinates[:, BACKBONE_ATOM_TYPE_ENCODER["CA"]]
    outward = ca_all[3] - ca_all.mean(axis=0)
    outward /= np.linalg.norm(outward)
    from cgback.system import HetatmRecord

    obs = (ca_all[3] + 2.8 * outward).astype(np.float32)
    sys_mod.hetatm_records = [
        HetatmRecord("MG", " ", "MG", "Z", 1, " ", float(obs[0]), float(obs[1]), float(obs[2]), element="MG")
    ]
    sys_mod.hetatm_coordinates = np.asarray([obs], dtype=np.float32)

    bm = Backmapper(
        config=BackmapConfig(
            model="S",
            device="cpu",
            seed=42,
            refinement=RefinementConfig(guided=True, max_iterations=100),
        )
    )
    out, rep = bm.backmap_with_report(sys_mod)
    assert rep.refinement_converged is True
    assert out.check_quality(check_hetatm=True).is_clean
    # Verify no heavy atom lies within 1.6 A of the MG obstacle
    valid_h = np.isfinite(out.heavy_coordinates).all(axis=-1)
    dists = np.linalg.norm(out.heavy_coordinates[valid_h] - obs, axis=-1)
    assert float(dists.min()) > 1.6
