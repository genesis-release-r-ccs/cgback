from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pytest

import cgback
from cgback import (
    BackmapConfig,
    Backmapper,
    QualityReport,
    RefinementConfig,
    RefinementError,
    check_quality,
)
from cgback.hydrogen import (
    find_peptide_geometry_errors,
    place_oxt_atoms,
    update_hydrogen_coordinates,
)
from cgback.system import HetatmRecord, System
from cgback.topology import (
    BACKBONE_ATOM_TYPE_ENCODER,
    HEAVY_ATOM_TYPE_ENCODER,
    HYDROGEN_ATOM_TYPE_ENCODER,
    RESIDUE_TYPE_ENCODER,
)

DATA_DIR = Path(__file__).parent / "data"


def test_quality_report_json_and_peptide_geometry_checks(tmp_path):
    sys_clean = cgback.load(DATA_DIR / "aa_2lcn.pdb")
    q = check_quality(sys_clean)
    assert isinstance(q, QualityReport)
    assert q.is_clean
    assert q.total_artifacts == 0
    assert q.num_peptide_errors == 0

    out_json = tmp_path / "quality.json"
    q.write_json(out_json)
    parsed = json.loads(out_json.read_text(encoding="utf-8"))
    assert parsed["total_artifacts"] == 0
    assert parsed["num_residues"] == len(sys_clean)

    # 1. Stretch peptide C[0]-N[1] > 1.55 A -> detected as cn_length error
    sys_stretch = sys_clean.clone()
    c_slot = BACKBONE_ATOM_TYPE_ENCODER["C"]
    n_slot = BACKBONE_ATOM_TYPE_ENCODER["N"]
    sys_stretch.heavy_coordinates[0, c_slot] = sys_stretch.heavy_coordinates[1, n_slot] + np.array(
        [2.0, 0.0, 0.0], dtype=np.float32
    )
    errs = find_peptide_geometry_errors(sys_stretch)
    assert any(p == 0 and n == 1 and "cn_length" in reason for p, n, reason in errs)

    # 2. Construct cis-omega (|omega| ~ 0 deg) for non-PRO (flagged) vs PRO (allowed)
    def _make_dipeptide(res2: str, cis: bool) -> System:
        heavy = np.full((2, 15, 3), np.nan, dtype=np.float32)
        hydro = np.full((2, 16, 3), np.nan, dtype=np.float32)
        heavy[0, BACKBONE_ATOM_TYPE_ENCODER["CA"]] = [0.0, 1.5, 0.0]
        heavy[0, c_slot] = [0.0, 0.0, 0.0]
        heavy[1, n_slot] = [1.33, 0.0, 0.0]
        # cis: CA1 on same +y side as CA0 (omega = 0 deg); trans: CA1 on -y side (omega = 180 deg)
        heavy[1, BACKBONE_ATOM_TYPE_ENCODER["CA"]] = [1.33, 1.5 if cis else -1.5, 0.0]
        return System(
            chain_ids=np.array([0, 0], dtype=np.uint32),
            residue_types=np.array(
                [RESIDUE_TYPE_ENCODER["ALA"], RESIDUE_TYPE_ENCODER[res2]], dtype=np.uint8
            ),
            loc_types=np.array([0b01, 0b10], dtype=np.uint8),
            heavy_coordinates=heavy,
            hydrogen_coordinates=hydro,
            heavy_mask=np.array([True, True], dtype=bool),
            hydrogen_mask=np.array([True, True], dtype=bool),
        )

    cis_ala = _make_dipeptide("ALA", cis=True)
    trans_ala = _make_dipeptide("ALA", cis=False)
    cis_pro = _make_dipeptide("PRO", cis=True)
    assert any("cis_omega" in r for _, _, r in find_peptide_geometry_errors(cis_ala))
    assert find_peptide_geometry_errors(trans_ala) == []
    assert find_peptide_geometry_errors(cis_pro) == []  # cis-PRO is biochemically valid


def test_disulfide_partner_hg_sync_and_unmasked_follower_h_sync_and_oxt_decoupling():
    # 1. OXT placement is decoupled from skip_add_hydrogen
    sys_cg = cgback.load(DATA_DIR / "cg_2lcn.pdb")
    bm = Backmapper(
        config=BackmapConfig(
            model="S",
            device="cpu",
            seed=42,
            skip_add_hydrogen=True,
            refinement=RefinementConfig(enabled=False),
        )
    )
    out_no_h = bm.backmap(sys_cg)
    # C-terminal OXT (slot 4) MUST still be placed even when skip_add_hydrogen=True
    assert np.isfinite(out_no_h.heavy_coordinates[-1, BACKBONE_ATOM_TYPE_ENCODER["OXT"]]).all()
    assert not np.isfinite(out_no_h.hydrogen_coordinates).any()

    # 2. Disulfide partner HG sync on incremental update_hydrogen_coordinates
    sys_cys = System(
        chain_ids=np.array([0, 0], dtype=np.uint32),
        residue_types=np.full(2, RESIDUE_TYPE_ENCODER["CYS"], dtype=np.uint8),
        loc_types=np.array([0b01, 0b10], dtype=np.uint8),
        heavy_coordinates=np.full((2, 15, 3), np.nan, dtype=np.float32),
        hydrogen_coordinates=np.full((2, 16, 3), np.nan, dtype=np.float32),
        heavy_mask=np.array([False, True], dtype=bool),
        hydrogen_mask=np.array([True, True], dtype=bool),
    )
    cys = HEAVY_ATOM_TYPE_ENCODER["CYS"]
    hg_slot = HYDROGEN_ATOM_TYPE_ENCODER["CYS"]["HG"]
    for i, x_off in enumerate((0.0, 3.8)):
        sys_cys.heavy_coordinates[i, cys["N"]] = [x_off - 1.2, 0.0, 0.0]
        sys_cys.heavy_coordinates[i, cys["CA"]] = [x_off, 0.0, 0.0]
        sys_cys.heavy_coordinates[i, cys["C"]] = [x_off + 1.2, 0.0, 0.0]
        sys_cys.heavy_coordinates[i, cys["O"]] = [x_off + 1.5, 1.1, 0.0]
        sys_cys.heavy_coordinates[i, cys["CB"]] = [x_off, -1.5, 0.0]
        sys_cys.heavy_coordinates[i, cys["SG"]] = [x_off, -3.3, 0.0]  # far apart (3.8 A)
    place_oxt_atoms(sys_cys)
    update_hydrogen_coordinates(sys_cys)
    assert np.isfinite(sys_cys.hydrogen_coordinates[0, hg_slot]).all()
    assert np.isfinite(sys_cys.hydrogen_coordinates[1, hg_slot]).all()

    # Move ONLY residue 1's SG within 2.03 A of residue 0's SG -> incremental update on [1] MUST strip HG from res 0 too!
    sys_cys.heavy_coordinates[1, cys["SG"]] = [2.03, -3.3, 0.0]
    update_hydrogen_coordinates(sys_cys, [1])
    assert np.isnan(sys_cys.hydrogen_coordinates[0, hg_slot]).all()
    assert np.isnan(sys_cys.hydrogen_coordinates[1, hg_slot]).all()

    # 3. Unmasked follower amide-H sync when preceding residue's C/O moves
    sys_aa = cgback.load(DATA_DIR / "aa_2lcn.pdb")
    sys_aa.heavy_mask[:] = False
    sys_aa.hydrogen_mask[:] = False
    h_slot = HYDROGEN_ATOM_TYPE_ENCODER["GLY"]["H"]  # slot 0 on non-PRO
    old_h1 = sys_aa.hydrogen_coordinates[1, h_slot].copy()
    # Perturb residue 0's C atom and incrementally refresh residue [0]
    sys_aa.heavy_coordinates[0, BACKBONE_ATOM_TYPE_ENCODER["C"]] += np.array([0.0, 0.4, 0.0], dtype=np.float32)
    update_hydrogen_coordinates(sys_aa, [0])
    assert not np.allclose(sys_aa.hydrogen_coordinates[1, h_slot], old_h1)


def test_unfixable_ca_clash_anti_starvation_and_strict_refinement_error(caplog):
    # Two residues with CA-CA = 0.8 A (impossible to fix because CA is fixed)
    sys_bad = System(
        chain_ids=np.array([0, 1], dtype=np.uint32),
        residue_types=np.array([RESIDUE_TYPE_ENCODER["GLY"], RESIDUE_TYPE_ENCODER["GLY"]], dtype=np.uint8),
        loc_types=np.array([0b11, 0b11], dtype=np.uint8),
        heavy_coordinates=np.full((2, 15, 3), np.nan, dtype=np.float32),
        hydrogen_coordinates=np.full((2, 16, 3), np.nan, dtype=np.float32),
        heavy_mask=np.array([True, True], dtype=bool),
        hydrogen_mask=np.array([True, True], dtype=bool),
    )
    sys_bad.heavy_coordinates[0, 1] = [0.0, 0.0, 0.0]
    sys_bad.heavy_coordinates[1, 1] = [0.8, 0.0, 0.0]

    logger = logging.getLogger("cgback.test.unfixable_ca")
    bm = Backmapper(
        config=BackmapConfig(
            model="S",
            device="cpu",
            seed=42,
            refinement=RefinementConfig(max_iterations=25),
        ),
        logger=logger,
    )
    with caplog.at_level(logging.WARNING, logger="cgback.test.unfixable_ca"):
        _, rep = bm.backmap_with_report(sys_bad)
    # Anti-starvation: terminates well before max_iterations=25 and warns about unfixable CA clash
    assert rep.refinement_iterations < 25
    assert "unfixable" in caplog.text.lower()

    # strict=True raises RefinementError when unresolved artifacts remain at max_iterations=0
    sys_clash = cgback.load(DATA_DIR / "aa_2lcn.pdb")
    sys_clash.heavy_coordinates[0, 5] = [0.0, 0.0, 0.0]
    sys_clash.heavy_coordinates[5, 5] = [0.2, 0.0, 0.0]
    bm_strict = Backmapper(
        config=BackmapConfig(
            model="S",
            device="cpu",
            seed=42,
            skip_sampling=True,
            skip_add_hydrogen=True,
            refinement=RefinementConfig(max_iterations=0, strict=True),
        )
    )
    with pytest.raises(RefinementError):
        bm_strict.backmap(sys_clash)


def test_guided_fixing_converges_cleanly_on_obstacle_and_cif():
    # Place a HETATM obstacle near an exposed sidechain (outward from CA centroid) so it is solvable
    sys_obs = cgback.load(DATA_DIR / "cg_2lcn.pdb")
    ca_all = sys_obs.heavy_coordinates[:, 1]
    centroid = ca_all.mean(axis=0)
    outward = ca_all[3] - centroid
    outward /= np.linalg.norm(outward)
    obs_pt = (ca_all[3] + 2.8 * outward).astype(np.float32)
    sys_obs.hetatm_records = [
        HetatmRecord("ZN", " ", "ZN", "Z", 1, " ", float(obs_pt[0]), float(obs_pt[1]), float(obs_pt[2]), element="ZN")
    ]
    sys_obs.hetatm_coordinates = np.asarray([obs_pt], dtype=np.float32)

    bm = Backmapper(
        config=BackmapConfig(
            model="S",
            device="cpu",
            seed=42,
            refinement=RefinementConfig(guided=True, guidance_strength=0.25, max_iterations=50),
        )
    )
    out_sys, rep = bm.backmap_with_report(sys_obs)
    assert rep.refinement_converged is True
    assert out_sys.check_quality(check_hetatm=True).is_clean


def _make_guidance_system(res_names: list[str], *, chain_ids: list[int] | None = None) -> System:
    n = len(res_names)
    cids = np.asarray(chain_ids if chain_ids is not None else [0] * n, dtype=np.uint32)
    loc = np.zeros(n, dtype=np.uint8)
    for i in range(n):
        if i == 0 or cids[i] != cids[i - 1]:
            loc[i] |= 0b01
        if i == n - 1 or cids[i] != cids[i + 1]:
            loc[i] |= 0b10
    return System(
        chain_ids=cids,
        residue_types=np.asarray([RESIDUE_TYPE_ENCODER[r] for r in res_names], dtype=np.uint8),
        loc_types=loc,
        heavy_coordinates=np.full((n, 15, 3), np.nan, dtype=np.float32),
        hydrogen_coordinates=np.full((n, 16, 3), np.nan, dtype=np.float32),
        heavy_mask=np.ones(n, dtype=bool),
        hydrogen_mask=np.zeros(n, dtype=bool),
    )


def test_guidance_zero_host_sync_on_cpu_and_cuda():
    """B1: _guidance performs zero aten::_local_scalar_dense or cudaStreamSynchronize host syncs."""
    import torch
    from scipy.spatial import cKDTree
    from torch.profiler import ProfilerActivity, profile

    from cgback.clash import build_hetatm_tree
    from cgback.dataloader import collate_fn
    from cgback.dataset import ProteinDataset
    from cgback.refinement import build_guidance_fn

    sys_g = _make_guidance_system(["ALA", "CYS", "PRO"])
    sys_g.heavy_mask[2] = False
    sys_g.heavy_coordinates[0, 1] = [0.0, 0.0, 0.0]
    sys_g.heavy_coordinates[1, 1] = [3.8, 0.0, 0.0]
    sys_g.heavy_coordinates[2, 1] = [7.6, 0.0, 0.0]
    sys_g.heavy_coordinates[2, 0] = [6.3, 0.0, 0.0]
    sys_g.heavy_coordinates[2, 2] = [8.9, 0.0, 0.0]
    sys_g.heavy_coordinates[2, 3] = [9.2, 1.1, 0.0]
    sys_g.heavy_coordinates[2, 5] = [7.6, 1.5, 0.0]
    sys_g.hetatm_records = [HetatmRecord("ZN", " ", "ZN", "Z", 1, " ", 1.5, 0.5, 0.0, element="ZN")]
    sys_g.hetatm_coordinates = np.array([[1.5, 0.5, 0.0]], dtype=np.float32)

    ds = ProteinDataset(sys_g, 8.0, indexes=[0, 1], noise=True)
    batch = collate_fn([ds[0], ds[1]])

    devices = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices.append(torch.device("cuda"))

    for dev in devices:
        fn = build_guidance_fn(
            sys_g,
            [0, 1],
            batch,
            all_resampled_set={0, 1},
            ca_tree=cKDTree(sys_g.heavy_coordinates[:, 1]),
            hetatm_tree=build_hetatm_tree(sys_g),
            device=dev,
            strength=0.25,
            start_step=10,
        )
        assert fn is not None
        x0_hat = batch.xw.to(dev)
        xw_next = batch.xw.to(dev)
        mask = batch.mask.to(dev)
        _ = fn(x0_hat, xw_next, 10, mask)
        if dev.type == "cuda":
            torch.cuda.synchronize()

        acts = [ProfilerActivity.CPU]
        if dev.type == "cuda":
            acts.append(ProfilerActivity.CUDA)
        with profile(activities=acts) as prof:
            for step in range(10, 1, -1):
                _ = fn(x0_hat, xw_next, step, mask)

        keys = [e.key for e in prof.key_averages()]
        assert not any("local_scalar_dense" in k for k in keys), keys
        if dev.type == "cuda":
            assert not any("cudaStreamSynchronize" in k or "cudaMemcpyAsync" in k for k in keys), keys


def test_guidance_resampled_ca_repulsion_and_cross_batch_tethers():
    """B2 & B3-partial: fixed CA of resampled neighbors repels; cross-batch neighbors also tether."""
    import torch
    from scipy.spatial import cKDTree

    from cgback.dataloader import collate_fn
    from cgback.dataset import ProteinDataset
    from cgback.refinement import build_guidance_fn

    # B2: 2-residue ALA, both {0, 1} resampled in same batch; CB[0] near fixed CA[1]
    sys2 = _make_guidance_system(["ALA", "ALA"])
    sys2.heavy_coordinates[0, 1] = [0.0, 0.0, 0.0]
    sys2.heavy_coordinates[1, 1] = [3.8, 0.0, 0.0]
    ds = ProteinDataset(sys2, 8.0, indexes=[0, 1], noise=True)
    batch = collate_fn([ds[0], ds[1]])
    ca_tree = cKDTree(sys2.heavy_coordinates[:, 1])

    fn = build_guidance_fn(
        sys2,
        [0, 1],
        batch,
        all_resampled_set={0, 1},
        ca_tree=ca_tree,
        hetatm_tree=None,
        device=torch.device("cpu"),
        strength=0.25,
        start_step=10,
    )
    assert fn is not None
    x0_hat = torch.zeros_like(batch.xw)
    # Place residue 0 target atoms (N=0, C=1, O=2, CB=3) far from CA[1] except CB[0] at 0.5 A from CA[1]
    x0_hat[0] = torch.tensor([-1.5, 0.0, 0.0])
    x0_hat[1] = torch.tensor([1.0, 1.5, 0.0])
    x0_hat[2] = torch.tensor([1.0, 2.5, 0.0])
    x0_hat[3] = torch.tensor([3.3, 0.0, 0.0])  # 0.5 A from CA[1]=[3.8, 0, 0]
    # Place residue 1 target atoms far away so coupled repulsion & tether do not act on CB[0]
    r1_off = int(batch.num_h[0].item() + batch.num_u[0].item())
    x0_hat[r1_off + 0] = torch.tensor([-1.5, 1.5, 0.0])
    x0_hat[r1_off + 1] = torch.tensor([1.5, 1.5, 0.0])
    x0_hat[r1_off + 2] = torch.tensor([2.0, 2.5, 0.0])
    x0_hat[r1_off + 3] = torch.tensor([3.0, 3.0, 0.0])

    xw_next = torch.zeros_like(x0_hat)
    out = fn(x0_hat, xw_next, 10, batch.mask)
    assert out[3, 0].item() < -0.05  # CB[0] repelled in -x away from CA[1]

    # B3-partial: cross-batch all_resampled_set={0, 1} with batch=[0] only
    ds0 = ProteinDataset(sys2, 8.0, indexes=[0], noise=True)
    batch0 = collate_fn([ds0[0]])
    # Give res 1 a finite N[1] at [2.5, 0, 0] so C[0] at [0.5, 0, 0] (2.0 A apart) gets tethered toward N[1]
    sys2.heavy_coordinates[1, BACKBONE_ATOM_TYPE_ENCODER["N"]] = [2.5, 0.0, 0.0]
    fn_cross = build_guidance_fn(
        sys2,
        [0],
        batch0,
        all_resampled_set={0, 1},
        ca_tree=ca_tree,
        hetatm_tree=None,
        device=torch.device("cpu"),
        strength=0.25,
        start_step=10,
    )
    assert fn_cross is not None
    x0_b0 = torch.zeros_like(batch0.xw)
    x0_b0[0] = torch.tensor([-1.5, 0.0, 0.0])
    x0_b0[1] = torch.tensor([0.5, 0.0, 0.0])  # C[0] stretched 2.0 A from N[1]=[2.5, 0, 0]
    x0_b0[2] = torch.tensor([0.5, 2.0, 0.0])
    x0_b0[3] = torch.tensor([3.3, 0.0, 0.0])  # CB[0] 0.5 A from CA[1]=[3.8, 0, 0]
    out_b0 = fn_cross(x0_b0, torch.zeros_like(x0_b0), 10, batch0.mask)
    assert out_b0[3, 0].item() < -0.05  # Repelled from cross-batch CA[1]
    assert out_b0[1, 0].item() > 0.05  # Tethered toward cross-batch finite N[1]


def test_guidance_exclusions_pro_disulfide_chain_break_cb_and_none_tree():
    """B5: exact CROSS_PEPTIDE_HH, disulfide SG-SG, chain-break repulsion, and ca_tree=None fallback."""
    import torch

    from cgback.dataloader import collate_fn
    from cgback.dataset import ProteinDataset
    from cgback.refinement import build_guidance_fn

    # (a) PRO CD[1] 1-3 does NOT repel C[0], while (d) CB[1] vs C[0] DOES repel
    sys_pro = _make_guidance_system(["ALA", "PRO"])
    sys_pro.heavy_mask[1] = False
    sys_pro.heavy_coordinates[0, 1] = [0.0, 0.0, 0.0]
    sys_pro.heavy_coordinates[1, 1] = [3.8, 0.0, 0.0]
    sys_pro.heavy_coordinates[1, HEAVY_ATOM_TYPE_ENCODER["PRO"]["CD"]] = [1.8, 0.0, 0.0]  # 0.5 A from C[0] at [1.3,0,0]
    ds_p = ProteinDataset(sys_pro, 8.0, indexes=[0], noise=True)
    b_p = collate_fn([ds_p[0]])
    fn_p = build_guidance_fn(
        sys_pro, [0], b_p, all_resampled_set={0}, ca_tree=None, hetatm_tree=None,
        device=torch.device("cpu"), strength=0.25, start_step=10,
    )
    assert fn_p is not None
    x0_p = torch.zeros_like(b_p.xw)
    x0_p[1] = torch.tensor([1.3, 0.0, 0.0])  # C[0]
    x0_p[0] = torch.tensor([-1.5, 0.0, 0.0])
    x0_p[2] = torch.tensor([1.3, 2.5, 0.0])
    x0_p[3] = torch.tensor([0.0, -2.5, 0.0])
    out_p = fn_p(x0_p, torch.zeros_like(x0_p), 10, b_p.mask)
    assert torch.allclose(out_p[1], torch.zeros(3), atol=1e-6)  # PRO CD[1] did NOT repel C[0]

    # Now place CB[1] 0.5 A from C[0] -> DOES repel C[0]
    sys_pro.heavy_coordinates[1, HEAVY_ATOM_TYPE_ENCODER["PRO"]["CD"]] = [5.0, 5.0, 0.0]
    sys_pro.heavy_coordinates[1, HEAVY_ATOM_TYPE_ENCODER["PRO"]["CB"]] = [1.8, 0.0, 0.0]
    fn_cb = build_guidance_fn(
        sys_pro, [0], b_p, all_resampled_set={0}, ca_tree=None, hetatm_tree=None,
        device=torch.device("cpu"), strength=0.25, start_step=10,
    )
    assert fn_cb is not None
    out_cb = fn_cb(x0_p, torch.zeros_like(x0_p), 10, b_p.mask)
    assert out_cb[1, 0].item() < -0.05  # CB[1] repelled C[0] in -x

    # (b) Disulfide SG-SG does NOT repel (both fixed neighbor and coupled resampled)
    sys_ss = _make_guidance_system(["CYS", "CYS"], chain_ids=[0, 1])
    sys_ss.heavy_mask[1] = False
    sys_ss.heavy_coordinates[0, 1] = [0.0, 0.0, 0.0]
    sys_ss.heavy_coordinates[1, 1] = [5.0, 0.0, 0.0]
    sys_ss.heavy_coordinates[0, HEAVY_ATOM_TYPE_ENCODER["CYS"]["SG"]] = [1.5, 0.0, 0.0]
    sys_ss.heavy_coordinates[1, HEAVY_ATOM_TYPE_ENCODER["CYS"]["SG"]] = [3.53, 0.0, 0.0]  # 2.03 A disulfide
    ds_ss = ProteinDataset(sys_ss, 8.0, indexes=[0], noise=True)
    b_ss = collate_fn([ds_ss[0]])
    fn_ss = build_guidance_fn(
        sys_ss, [0], b_ss, all_resampled_set={0}, ca_tree=None, hetatm_tree=None,
        device=torch.device("cpu"), strength=0.25, start_step=10,
    )
    assert fn_ss is not None
    x0_ss = torch.zeros_like(b_ss.xw)
    x0_ss[4] = torch.tensor([1.7, 0.0, 0.0])  # SG[0] at 1.83 A (< 2.0 A) from SG[1]=[3.53, 0, 0]
    out_ss = fn_ss(x0_ss, torch.zeros_like(x0_ss), 10, b_ss.mask)
    assert torch.allclose(out_ss[4], torch.zeros(3), atol=1e-6)

    # Coupled disulfide SG-SG
    sys_ss.heavy_mask[1] = True
    ds_ss2 = ProteinDataset(sys_ss, 8.0, indexes=[0, 1], noise=True)
    b_ss2 = collate_fn([ds_ss2[0], ds_ss2[1]])
    fn_ss2 = build_guidance_fn(
        sys_ss, [0, 1], b_ss2, all_resampled_set={0, 1}, ca_tree=None, hetatm_tree=None,
        device=torch.device("cpu"), strength=0.25, start_step=10,
    )
    assert fn_ss2 is not None
    x0_ss2 = torch.zeros_like(b_ss2.xw)
    r1_off = int(b_ss2.num_h[0].item() + b_ss2.num_u[0].item())
    x0_ss2[0:4] = torch.tensor([[0.0, 10.0, 0.0], [0.0, 11.0, 0.0], [0.0, 12.0, 0.0], [0.0, 13.0, 0.0]])
    x0_ss2[4] = torch.tensor([1.8, 0.0, 0.0])
    x0_ss2[r1_off : r1_off + 4] = torch.tensor([[0.0, -10.0, 0.0], [0.0, -11.0, 0.0], [0.0, -12.0, 0.0], [0.0, -13.0, 0.0]])
    x0_ss2[r1_off + 4] = torch.tensor([-1.5, 0.0, 0.0])  # world 3.5, 1.7 A from world 1.8
    out_ss2 = fn_ss2(x0_ss2, torch.zeros_like(x0_ss2), 10, b_ss2.mask)
    assert torch.allclose(out_ss2[4], torch.zeros(3), atol=1e-6)

    # (c) Same-chain break (CTER/NTER on same chain_id=0) C[0]-N[1] DOES repel
    # (e) Also include an unrelated residue 2 with CA=NaN to verify ca_tree=None works!
    sys_brk = _make_guidance_system(["ALA", "ALA", "ALA"], chain_ids=[0, 0, 1])
    sys_brk.loc_types[0] = 0b11  # CTER
    sys_brk.loc_types[1] = 0b11  # NTER (same chain_id=0, but chain break!)
    sys_brk.heavy_mask[1] = False
    sys_brk.heavy_coordinates[0, 1] = [0.0, 0.0, 0.0]
    sys_brk.heavy_coordinates[1, 1] = [3.8, 0.0, 0.0]
    sys_brk.heavy_coordinates[1, 0] = [2.0, 0.0, 0.0]  # N[1]
    sys_brk.heavy_coordinates[2, 1] = [np.nan, np.nan, np.nan]  # unrelated CA=NaN
    ds_brk = ProteinDataset(sys_brk, 8.0, indexes=[0], noise=True)
    b_brk = collate_fn([ds_brk[0]])
    fn_brk = build_guidance_fn(
        sys_brk, [0], b_brk, all_resampled_set={0}, ca_tree=None, hetatm_tree=None,
        device=torch.device("cpu"), strength=0.25, start_step=10,
    )
    assert fn_brk is not None
    x0_brk = torch.zeros_like(b_brk.xw)
    x0_brk[1] = torch.tensor([1.0, 0.0, 0.0])  # C[0] at 1.0 A from N[1]=[2.0, 0, 0]
    x0_brk[0] = torch.tensor([-1.5, 0.0, 0.0])
    x0_brk[2] = torch.tensor([0.0, 2.5, 0.0])
    x0_brk[3] = torch.tensor([0.0, -2.5, 0.0])
    out_brk = fn_brk(x0_brk, torch.zeros_like(x0_brk), 10, b_brk.mask)
    assert out_brk[1, 0].item() < -0.05  # C[0] repelled from N[1] across chain break


def test_run_refinement_dynamic_start_step_and_local_anti_starvation():
    """B4 & B6: dynamic start_step=max(1, T//2) and local per-artifact anti-starvation."""
    import torch

    from cgback.dataloader import collate_fn
    from cgback.refinement import run_refinement

    # B4: verify start_step = max(1, T // 2) for T=4 (start_step=2) and T=2 (start_step=1)
    for t_steps, expected_start in ((4, 2), (2, 1)):
        sys_b4 = _make_guidance_system(["GLY", "GLY"], chain_ids=[0, 1])
        sys_b4.heavy_mask[:] = [True, False]
        sys_b4.heavy_coordinates[0, 1] = [0.0, 0.0, 0.0]
        sys_b4.heavy_coordinates[1, 1] = [3.8, 0.0, 0.0]
        sys_b4.heavy_coordinates[1, 0] = [2.5, 0.0, 0.0]
        sys_b4.heavy_coordinates[1, 2] = [5.1, 0.0, 0.0]
        sys_b4.heavy_coordinates[1, 3] = [5.5, 1.1, 0.0]
        # Force an intra-residue clash on res 0 so run_refinement enters denoise_fn
        sys_b4.heavy_coordinates[0, 0] = [1.0, 0.0, 0.0]
        sys_b4.heavy_coordinates[0, 2] = [1.1, 0.0, 0.0]
        sys_b4.heavy_coordinates[0, 3] = [1.0, 1.2, 0.0]

        class _FakeModel:
            num_timesteps = t_steps

        captured_deltas: list[tuple[int, float]] = []

        def _fake_denoise(ds, model, guidance_factory=None, _cap=captured_deltas):
            b = collate_fn([ds[0]])
            gfn = guidance_factory(ds.indexes.tolist(), b)
            assert gfn is not None
            x0 = torch.zeros_like(b.xw)
            x0[0] = torch.tensor([-2.0, 0.0, 0.0])
            x0[1] = torch.tensor([1.5, 0.0, 0.0])  # 1.0 A from res 1 N=[2.5, 0, 0] -> overlap=1.0
            x0[2] = torch.tensor([0.0, 2.0, 0.0])
            xw = torch.zeros_like(b.xw)
            for s in range(model.num_timesteps, 0, -1):
                res = gfn(x0, xw, s, b.mask)
                _cap.append((s, float((res - xw).abs().max().item())))
            out = np.full((len(ds), 15, 3), np.nan, dtype=np.float32)
            out[0, 0] = [-1.45, 0.0, 0.0]
            out[0, 1] = [0.0, 0.0, 0.0]
            out[0, 2] = [1.45, 0.0, 0.0]
            out[0, 3] = [1.45, 1.23, 0.0]
            return out

        run_refinement(
            sys_b4,
            config=RefinementConfig(guided=True, guidance_strength=0.25, max_iterations=1, check_peptide_geometry=False),
            fix_model=_FakeModel(),  # type: ignore[arg-type]
            fix_cutoff=8.0,
            device=torch.device("cpu"),
            batch_size=32,
            max_edges=None,
            precision="fp32",
            generator=None,
            ca_tree=None,
            skip_add_hydrogen=True,
            keep_intermediate=False,
            output_path=None,
            write_intermediate=None,
            denoise_fn=_fake_denoise,
            logger=logging.getLogger("cgback.test.b4"),
        )
        delta_by_step = dict(captured_deltas)
        if t_steps == 4:
            import inspect

            from cgback.refinement import build_guidance_fn

            assert inspect.signature(build_guidance_fn).parameters["obstacle_cutoff"].default == 2.5
            assert delta_by_step[3] == 0.0  # step > start_step=2
            # obstacle_cutoff=2.5 -> overlap=1.5 -> 0.25*1.5=0.375, clamped to max_step_norm=0.35
            assert abs(delta_by_step[2] - 0.35) < 1e-5  # clamped at start_step=2
        else:
            # T=2 -> start_step=max(1, 2//2)=1 (does not divide by 10); step <= 1 returns xw_next
            assert expected_start == 1
            assert delta_by_step[2] == 0.0

    # B6: Local anti-starvation resolves stuck (masked 0, unmasked 1) even while distant 4/5/6 cycle
    sys_b6 = _make_guidance_system(["GLY"] * 7, chain_ids=[0, 1, 2, 3, 4, 5, 6])
    for i in range(7):
        sys_b6.heavy_coordinates[i, 1] = [i * 20.0, 0.0, 0.0]
        sys_b6.heavy_coordinates[i, 0] = [i * 20.0 - 1.45, 0.0, 0.0]
        sys_b6.heavy_coordinates[i, 2] = [i * 20.0 + 1.45, 0.0, 0.0]
        sys_b6.heavy_coordinates[i, 3] = [i * 20.0 + 1.45, 1.23, 0.0]
    # Stuck clash between masked 0 and unmasked 1 (unmasked 1's O overlaps masked 0's CA)
    sys_b6.heavy_mask[:] = [True, False, False, False, True, True, True]
    sys_b6.heavy_coordinates[1, 3] = [0.2, 0.0, 0.0]  # O[1] at 0.2 A from CA[0]=[0,0,0]!
    # Place 4, 5, 6 close enough (< 20 A CA) to cycle (4,5) -> (5,6) -> (6,4) without OXT overlap
    for idx, x_ca in ((4, 80.0), (5, 86.0), (6, 92.0)):
        sys_b6.heavy_coordinates[idx, 1] = [x_ca, 0.0, 0.0]
        sys_b6.heavy_coordinates[idx, 0] = [x_ca - 1.45, 0.0, 0.0]
        sys_b6.heavy_coordinates[idx, 2] = [x_ca + 1.45, 0.0, 0.0]
        sys_b6.heavy_coordinates[idx, 3] = [x_ca + 1.45, 1.23, 0.0]
    # Initial clash (4, 5)
    sys_b6.heavy_coordinates[4, 2] = [84.5, 0.0, 0.0]
    sys_b6.heavy_coordinates[5, 0] = [84.6, 0.0, 0.0]

    call_it = [0]
    unmasked_one = [False]

    def _oscillating_denoise(ds, model, guidance_factory=None):
        call_it[0] += 1
        idxs = ds.indexes.tolist()
        if 1 in idxs:
            unmasked_one[0] = True
        out = np.full((len(idxs), 15, 3), np.nan, dtype=np.float32)
        phase = call_it[0] % 3
        for pos, r_idx in enumerate(idxs):
            out[pos, 0] = [-1.45, 0.0, 0.0]
            out[pos, 1] = [0.0, 0.0, 0.0]
            out[pos, 2] = [1.45, 0.0, 0.0]
            out[pos, 3] = [1.45, 1.23, 0.0]
            if r_idx in (4, 5, 6) and not unmasked_one[0]:
                # Cycle (5,6) -> (6,4) -> (4,5) so stagnant_counts on {4,5,6} never reaches 20
                if phase == 1:  # res 4 clears; res 5 clashes with res 6
                    if r_idx == 5:
                        out[pos, 2] = [4.5, 0.0, 0.0]
                elif phase == 2:  # res 5 clears; res 6 clashes with res 4
                    if r_idx == 6:
                        out[pos, 2] = [-12.0, 0.0, 0.0]
                else:  # phase == 0: res 6 clears; res 4 clashes with res 5
                    if r_idx == 4:
                        out[pos, 2] = [4.5, 0.0, 0.0]
        return out

    class _FakeModel20:
        num_timesteps = 20

    iters, converged, qrep = run_refinement(
        sys_b6,
        config=RefinementConfig(guided=False, max_iterations=30, check_peptide_geometry=False),
        fix_model=_FakeModel20(),  # type: ignore[arg-type]
        fix_cutoff=8.0,
        device=torch.device("cpu"),
        batch_size=32,
        max_edges=None,
        precision="fp32",
        generator=None,
        ca_tree=None,
        skip_add_hydrogen=True,
        keep_intermediate=False,
        output_path=None,
        write_intermediate=None,
        denoise_fn=_oscillating_denoise,
        logger=logging.getLogger("cgback.test.b6"),
    )
    assert converged is True
    assert bool(sys_b6.heavy_mask[1]) is True
    assert qrep.total_artifacts == 0
    assert iters <= 22


def test_bug04_bond_errors_check_quality_refinement_and_isolated_stagnation_guard(caplog):
    import torch

    from cgback.refinement import run_refinement

    # 1. check_quality catches distorted bond and includes it in total_artifacts & bond_score_pct
    sys_clean = cgback.load(DATA_DIR / "aa_2lcn.pdb")
    sys_bad_bond = sys_clean.clone()
    # Residue 0 is ALA/TRP/etc; explode O (slot 3) far from C (slot 2)
    sys_bad_bond.heavy_coordinates[0, 3] = [100.0, 0.0, 0.0]
    q_bad = check_quality(sys_bad_bond)
    assert q_bad.num_bond_errors >= 1
    assert q_bad.bond_score_pct > 0.0
    assert q_bad.total_artifacts >= q_bad.num_bond_errors
    assert not q_bad.is_clean

    # 2. run_refinement fixes distorted bond when denoise produces valid coordinates
    class _FakeModel20:
        num_timesteps = 20

    def _fix_bond_denoise(ds, model, guidance_factory=None):
        out = np.full((len(ds), 15, 3), np.nan, dtype=np.float32)
        for pos, r_idx in enumerate(ds.indexes.tolist()):
            ca = sys_clean.heavy_coordinates[r_idx, 1]
            out[pos] = sys_clean.heavy_coordinates[r_idx] - ca
        return out

    sys_to_fix = sys_bad_bond.clone()
    sys_to_fix.heavy_mask[0] = True
    iters, conv, q_fixed = run_refinement(
        sys_to_fix,
        config=RefinementConfig(guided=False, max_iterations=5, strict=True),
        fix_model=_FakeModel20(),  # type: ignore[arg-type]
        fix_cutoff=8.0,
        device=torch.device("cpu"),
        batch_size=32,
        max_edges=None,
        precision="fp32",
        generator=None,
        ca_tree=None,
        skip_add_hydrogen=True,
        keep_intermediate=False,
        output_path=None,
        write_intermediate=None,
        denoise_fn=_fix_bond_denoise,
        logger=logging.getLogger("cgback.test.bug04.fix"),
    )
    assert conv is True
    assert q_fixed.num_bond_errors == 0
    assert iters == 1

    # 3. Isolated single-residue (NTER|CTER) OOD stagnation guard stops around 20 iterations instead of 50
    sys_iso = _make_guidance_system(["ARG"], chain_ids=[0])
    sys_iso.loc_types[0] = 0b11
    sys_iso.heavy_mask[0] = True
    sys_iso.heavy_coordinates[0, 1] = [0.0, 0.0, 0.0]
    sys_iso.heavy_coordinates[0, 0] = [-1.45, 0.0, 0.0]
    sys_iso.heavy_coordinates[0, 2] = [1.45, 0.0, 0.0]
    sys_iso.heavy_coordinates[0, 3] = [1.45, 1.23, 0.0]
    sys_iso.heavy_coordinates[0, 4] = [2.2, -0.8, 0.0]
    sys_iso.heavy_coordinates[0, 5] = [0.0, -1.5, 0.0]
    # Explode CG far away (bond error persists every iteration)
    sys_iso.heavy_coordinates[0, 6] = [0.0, -25.0, 0.0]

    def _still_broken_denoise(ds, model, guidance_factory=None):
        out = np.full((len(ds), 15, 3), np.nan, dtype=np.float32)
        out[0] = sys_iso.heavy_coordinates[0]
        return out

    logger_iso = logging.getLogger("cgback.test.bug04.iso")
    with caplog.at_level(logging.WARNING, logger="cgback.test.bug04.iso"):
        iters_iso, conv_iso, q_iso = run_refinement(
            sys_iso,
            config=RefinementConfig(guided=False, max_iterations=50, strict=False),
            fix_model=_FakeModel20(),  # type: ignore[arg-type]
            fix_cutoff=8.0,
            device=torch.device("cpu"),
            batch_size=32,
            max_edges=None,
            precision="fp32",
            generator=None,
            ca_tree=None,
            skip_add_hydrogen=True,
            keep_intermediate=False,
            output_path=None,
            write_intermediate=None,
            denoise_fn=_still_broken_denoise,
            logger=logger_iso,
        )
    assert conv_iso is False
    assert iters_iso <= 21
    assert q_iso.num_bond_errors >= 1
    assert "isolated single-residue" in caplog.text.lower()

    # strict=True raises RefinementError on unresolved bond errors
    with pytest.raises(RefinementError):
        run_refinement(
            sys_iso.clone(),
            config=RefinementConfig(guided=False, max_iterations=2, strict=True),
            fix_model=_FakeModel20(),  # type: ignore[arg-type]
            fix_cutoff=8.0,
            device=torch.device("cpu"),
            batch_size=32,
            max_edges=None,
            precision="fp32",
            generator=None,
            ca_tree=None,
            skip_add_hydrogen=True,
            keep_intermediate=False,
            output_path=None,
            write_intermediate=None,
            denoise_fn=_still_broken_denoise,
            logger=logger_iso,
        )


def test_bug05_hydrogens_active_and_bug08_disulfide_sync_and_bug22_peptide_margin():
    import torch

    from cgback.refinement import run_refinement

    class _FakeModel20:
        num_timesteps = 20

    # BUG-05: All-NaN hydrogens on input still get populated when skip_add_hydrogen=False
    sys_h = _make_guidance_system(["GLY", "GLY"], chain_ids=[0, 0])
    sys_h.heavy_mask[:] = [True, False]
    sys_h.hydrogen_mask[:] = [True, True]
    sys_h.heavy_coordinates[0, 1] = [0.0, 0.7, 0.0]
    sys_h.heavy_coordinates[0, 0] = [0.5, 0.7, 0.0]  # intra clash triggers 1 resample
    sys_h.heavy_coordinates[0, 2] = [0.6, 0.7, 0.0]
    sys_h.heavy_coordinates[0, 3] = [0.5, 1.9, 0.0]
    sys_h.heavy_coordinates[1, 0] = [2.53, 0.0, 0.0]
    sys_h.heavy_coordinates[1, 1] = [3.2, -1.25, 0.0]
    sys_h.heavy_coordinates[1, 2] = [4.7, -1.25, 0.0]
    sys_h.heavy_coordinates[1, 3] = [5.3, -2.3, 0.0]
    sys_h.heavy_coordinates[1, 4] = [5.3, -0.2, 0.0]
    assert np.isnan(sys_h.hydrogen_coordinates).all()

    def _clean_gly_denoise(ds, model, guidance_factory=None):
        out = np.full((len(ds), 15, 3), np.nan, dtype=np.float32)
        out[0, 0] = [-1.45, 0.0, 0.0]
        out[0, 1] = [0.0, 0.0, 0.0]
        out[0, 2] = [1.2, -0.7, 0.0]  # world [1.2, 0.0, 0.0], d(CA-C)=1.39 A, d(C-N)=1.33 A
        out[0, 3] = [1.2, -1.93, 0.0]  # world [1.2, -1.23, 0.0], d(C-O)=1.23 A
        return out

    _, conv_h, q_h = run_refinement(
        sys_h,
        config=RefinementConfig(guided=False, max_iterations=5),
        fix_model=_FakeModel20(),  # type: ignore[arg-type]
        fix_cutoff=8.0,
        device=torch.device("cpu"),
        batch_size=32,
        max_edges=None,
        precision="fp32",
        generator=None,
        ca_tree=None,
        skip_add_hydrogen=False,
        keep_intermediate=False,
        output_path=None,
        write_intermediate=None,
        denoise_fn=_clean_gly_denoise,
        logger=logging.getLogger("cgback.test.bug05"),
    )
    assert conv_h is True and q_h.is_clean
    assert np.isfinite(sys_h.hydrogen_coordinates[0, HYDROGEN_ATOM_TYPE_ENCODER["GLY"]["HA2"]]).all()

    # BUG-08: Resampling masked CYS 2 shifts greedy disulfide from (1, 2) to (0, 1);
    # unmasked CYS 0 and CYS 1 must NOT be overwritten due to stale clash!
    sys_ss = _make_guidance_system(["CYS", "CYS", "CYS"], chain_ids=[0, 1, 2])
    cys = HEAVY_ATOM_TYPE_ENCODER["CYS"]
    sys_ss.heavy_mask[:] = [False, False, True]
    sys_ss.hydrogen_mask[:] = [False, False, False]
    for idx, pos_ca in ((0, [0.0, 0.0, 0.0]), (1, [3.8, 0.0, 0.0])):
        ca_v = np.array(pos_ca, dtype=np.float32)
        sys_ss.heavy_coordinates[idx, cys["N"]] = ca_v + [-1.45, 0.0, 0.0]
        sys_ss.heavy_coordinates[idx, cys["CA"]] = ca_v
        sys_ss.heavy_coordinates[idx, cys["C"]] = ca_v + [0.5, 1.4, 0.0]
        sys_ss.heavy_coordinates[idx, cys["O"]] = ca_v + [1.6, 1.8, 0.0]
        sys_ss.heavy_coordinates[idx, cys["OXT"]] = ca_v + [-0.1, 2.4, 0.0]
    sys_ss.heavy_coordinates[2, cys["CA"]] = [6.5, -4.5, -1.5]
    sys_ss.heavy_coordinates[2, cys["N"]] = [6.5, -5.95, -1.5]
    sys_ss.heavy_coordinates[2, cys["C"]] = [7.9, -4.5, -1.5]
    sys_ss.heavy_coordinates[2, cys["O"]] = [8.5, -5.6, -1.5]
    sys_ss.heavy_coordinates[2, cys["OXT"]] = [8.5, -3.4, -1.5]
    sys_ss.heavy_coordinates[0, cys["CB"]] = [0.3, -1.0, -0.9]
    sys_ss.heavy_coordinates[1, cys["CB"]] = [3.5, -1.0, -0.9]
    sys_ss.heavy_coordinates[2, cys["CB"]] = [5.2, -3.5, -1.0]
    # Initially SG[1]-SG[2] = 1.55 A (closer disulfide) while SG[0]-SG[1] = 1.58 A (clashes!)
    sys_ss.heavy_coordinates[0, cys["SG"]] = [1.17, -2.0, -0.5]
    sys_ss.heavy_coordinates[1, cys["SG"]] = [2.75, -2.0, -0.5]
    sys_ss.heavy_coordinates[2, cys["SG"]] = [4.30, -2.0, -0.5]

    def _move_cys2_away(ds, model, guidance_factory=None):
        assert ds.indexes.tolist() == [2]  # CYS 0 and 1 must never be unmasked/resampled!
        out = np.full((1, 15, 3), np.nan, dtype=np.float32)
        out[0] = sys_ss.heavy_coordinates[2] - sys_ss.heavy_coordinates[2, 1]
        out[0, cys["SG"]] = [-1.7, 2.5, -0.3]  # world [4.8, -2.0, -1.8], far away so (0, 1) becomes disulfide
        return out

    iters_ss, conv_ss, q_ss = run_refinement(
        sys_ss,
        config=RefinementConfig(guided=False, max_iterations=5, check_peptide_geometry=False),
        fix_model=_FakeModel20(),  # type: ignore[arg-type]
        fix_cutoff=8.0,
        device=torch.device("cpu"),
        batch_size=32,
        max_edges=None,
        precision="fp32",
        generator=None,
        ca_tree=None,
        skip_add_hydrogen=True,
        keep_intermediate=False,
        output_path=None,
        write_intermediate=None,
        denoise_fn=_move_cys2_away,
        logger=logging.getLogger("cgback.test.bug08"),
    )
    assert conv_ss is True and q_ss.disulfide_bonds == [(0, 1)]
    assert bool(sys_ss.heavy_mask[0]) is False and bool(sys_ss.heavy_mask[1]) is False
    assert iters_ss <= 2

    # BUG-22: 1.548 A peptide bond (within [1.15, 1.55], outside [1.155, 1.545]) passes strict & is_clean
    sys_p = _make_guidance_system(["GLY", "GLY"], chain_ids=[0, 0])
    sys_p.heavy_mask[:] = [False, False]
    sys_p.heavy_coordinates[0, 1] = [0.0, 1.5, 0.0]
    sys_p.heavy_coordinates[0, 0] = [-1.45, 1.5, 0.0]
    sys_p.heavy_coordinates[0, 2] = [0.0, 0.0, 0.0]
    sys_p.heavy_coordinates[0, 3] = [-1.0, -0.7, 0.0]
    sys_p.heavy_coordinates[1, 0] = [1.548, 0.0, 0.0]
    sys_p.heavy_coordinates[1, 1] = [1.548, -1.5, 0.0]
    sys_p.heavy_coordinates[1, 2] = [3.0, -1.5, 0.0]
    sys_p.heavy_coordinates[1, 3] = [3.5, -2.5, 0.0]
    sys_p.heavy_coordinates[1, 4] = [3.5, -0.4, 0.0]
    _, conv_p, q_p = run_refinement(
        sys_p,
        config=RefinementConfig(guided=False, max_iterations=0, strict=True),
        fix_model=_FakeModel20(),  # type: ignore[arg-type]
        fix_cutoff=8.0,
        device=torch.device("cpu"),
        batch_size=32,
        max_edges=None,
        precision="fp32",
        generator=None,
        ca_tree=None,
        skip_add_hydrogen=True,
        keep_intermediate=False,
        output_path=None,
        write_intermediate=None,
        denoise_fn=lambda *a, **kw: np.empty((0, 15, 3), dtype=np.float32),
        logger=logging.getLogger("cgback.test.bug22"),
    )
    assert conv_p is True and q_p.num_peptide_errors == 0 and q_p.is_clean


def test_bug18_cap_guidance_bug21_dual_hetatm_bug34_json_nan_re06_re07(tmp_path):
    import torch

    from cgback.clash import build_hetatm_tree
    from cgback.dataloader import collate_fn
    from cgback.dataset import ProteinDataset
    from cgback.refinement import BackmapReport, build_guidance_fn, run_refinement

    # BUG-18: ACE/NME guidance excludes 1-2/1-3 cap collisions and tethers N-ACE.C / C-NME.N toward 1.33 A
    sys_cap = _make_guidance_system(["ALA"], chain_ids=[0])
    sys_cap.loc_types[0] = 0b11
    sys_cap.chain_names = np.array(["A"], dtype=object)
    sys_cap.heavy_coordinates[0, 1] = [0.0, 0.0, 0.0]
    ace_c = np.array([-2.8, 0.0, 0.0], dtype=np.float32)  # C=0, N at -1.0 -> dist 1.80 A (tethered toward 1.33 in -x!)
    sys_cap.hetatm_records = [
        HetatmRecord("C", " ", "ACE", "A", 0, " ", float(ace_c[0]), float(ace_c[1]), float(ace_c[2]), record_type="ATOM", before_residue_idx=0),
    ]
    sys_cap.hetatm_coordinates = np.asarray([ace_c], dtype=np.float32)
    ds_cap = ProteinDataset(sys_cap, 8.0, indexes=[0], noise=True)
    b_cap = collate_fn([ds_cap[0]])
    fn_cap = build_guidance_fn(
        sys_cap,
        [0],
        b_cap,
        all_resampled_set={0},
        ca_tree=None,
        hetatm_tree=build_hetatm_tree(sys_cap),
        device=torch.device("cpu"),
        strength=0.25,
        start_step=10,
    )
    assert fn_cap is not None
    x0_cap = torch.zeros_like(b_cap.xw)
    x0_cap[0] = torch.tensor([-1.0, 0.0, 0.0])  # N[0] stretched to 1.8 A from ACE.C=[-2.8, 0, 0]
    x0_cap[1] = torch.tensor([1.0, 1.0, 0.0])
    x0_cap[2] = torch.tensor([1.0, 2.0, 0.0])
    x0_cap[3] = torch.tensor([0.0, -1.5, 0.0])
    out_cap = fn_cap(x0_cap, torch.zeros_like(x0_cap), 10, b_cap.mask)
    assert out_cap[0, 0].item() < -0.02  # tethered toward ACE.C (-x), NOT repelled (+x)!

    # BUG-21: Dual HETATM (one unfixable at CA[0], one fixable clashing with CB[0])
    sys_dual = _make_guidance_system(["ALA"], chain_ids=[0])
    sys_dual.loc_types[0] = 0b11
    sys_dual.heavy_mask[0] = True
    sys_dual.heavy_coordinates[0, 1] = [0.0, 0.0, 0.0]
    sys_dual.heavy_coordinates[0, 0] = [-1.45, 0.0, 0.0]
    sys_dual.heavy_coordinates[0, 2] = [0.5, 1.4, 0.0]
    sys_dual.heavy_coordinates[0, 3] = [1.6, 1.8, 0.0]
    sys_dual.heavy_coordinates[0, 4] = [-0.1, 2.4, 0.0]
    sys_dual.heavy_coordinates[0, 5] = [0.0, -1.5, 0.0]
    sys_dual.hetatm_records = [
        HetatmRecord("ZN", " ", "ZN", "Z", 1, " ", 0.2, 0.0, 0.0),
        HetatmRecord("MG", " ", "MG", "Z", 2, " ", 0.0, -1.8, 0.0),
    ]
    sys_dual.hetatm_coordinates = np.array([[0.2, 0.0, 0.0], [0.0, -1.8, 0.0]], dtype=np.float32)
    q_dual = check_quality(sys_dual, check_hetatm=True)
    assert q_dual.num_unfixable_ca_clashes == 1
    assert q_dual.num_clashes == 1  # fixable CB-MG clash NOT masked by unfixable ZN-CA!
    # RE-07: QualityReport.is_clean is False when num_unfixable_ca_clashes > 0 even with total_artifacts == 0
    q_only_ca = QualityReport(num_residues=1, num_chains=1, num_unfixable_ca_clashes=1)
    assert q_only_ca.total_artifacts == 0
    assert q_only_ca.is_clean is False

    # BUG-34: write_json rejects NaN / Inf
    with pytest.raises(ValueError):
        QualityReport(ring_score_pct=float("nan")).write_json(tmp_path / "bad_q.json")
    with pytest.raises(ValueError):
        BackmapReport(minimization_initial_energy_kj=float("inf")).write_json(tmp_path / "bad_b.json")

    # RE-06: Linked peptide pair with CA-CA = 20 A stops immediately without spinning max_iterations
    sys_gap = _make_guidance_system(["GLY", "GLY"], chain_ids=[0, 0])
    sys_gap.heavy_mask[:] = False
    sys_gap.heavy_coordinates[0, 1] = [0.0, 0.0, 0.0]
    sys_gap.heavy_coordinates[0, 0] = [-1.45, 0.0, 0.0]
    sys_gap.heavy_coordinates[0, 2] = [1.45, 0.0, 0.0]
    sys_gap.heavy_coordinates[0, 3] = [1.45, 1.23, 0.0]
    sys_gap.heavy_coordinates[1, 1] = [20.0, 0.0, 0.0]
    sys_gap.heavy_coordinates[1, 0] = [18.55, 0.0, 0.0]
    sys_gap.heavy_coordinates[1, 2] = [21.45, 0.0, 0.0]
    sys_gap.heavy_coordinates[1, 3] = [21.45, 1.23, 0.0]
    sys_gap.heavy_coordinates[1, 4] = [22.0, -1.0, 0.0]

    class _FakeModel20:
        num_timesteps = 20

    iters_gap, conv_gap, q_gap = run_refinement(
        sys_gap,
        config=RefinementConfig(guided=False, max_iterations=25, strict=False),
        fix_model=_FakeModel20(),  # type: ignore[arg-type]
        fix_cutoff=8.0,
        device=torch.device("cpu"),
        batch_size=32,
        max_edges=None,
        precision="fp32",
        generator=None,
        ca_tree=None,
        skip_add_hydrogen=True,
        keep_intermediate=False,
        output_path=None,
        write_intermediate=None,
        denoise_fn=lambda *a, **kw: (_ for _ in ()).throw(AssertionError("should not resample")),
        logger=logging.getLogger("cgback.test.re06"),
    )
    assert iters_gap == 0
    assert conv_gap is False
    assert q_gap.num_peptide_errors == 1 and not q_gap.is_clean


def test_gate2_on_iteration_callback_receives_bad_bonds():
    import torch

    from cgback.refinement import run_refinement

    sys_clean = cgback.load(DATA_DIR / "aa_2lcn.pdb")
    sys_bad = sys_clean.clone()
    sys_bad.heavy_mask[0] = True
    sys_bad.heavy_coordinates[0, 3] = [100.0, 0.0, 0.0]  # C-O bond explosion

    class _FakeModel20:
        num_timesteps = 20

    def _fix_denoise(ds, model, guidance_factory=None):
        out = np.full((len(ds), 15, 3), np.nan, dtype=np.float32)
        for pos, r_idx in enumerate(ds.indexes.tolist()):
            out[pos] = sys_clean.heavy_coordinates[r_idx] - sys_clean.heavy_coordinates[r_idx, 1]
        return out

    seen_iters: list[dict] = []
    _, conv, q = run_refinement(
        sys_bad,
        config=RefinementConfig(guided=False, max_iterations=5, strict=True),
        fix_model=_FakeModel20(),  # type: ignore[arg-type]
        fix_cutoff=8.0,
        device=torch.device("cpu"),
        batch_size=32,
        max_edges=None,
        precision="fp32",
        generator=None,
        ca_tree=None,
        skip_add_hydrogen=True,
        keep_intermediate=False,
        output_path=None,
        write_intermediate=None,
        denoise_fn=_fix_denoise,
        on_iteration=seen_iters.append,
        logger=logging.getLogger("cgback.test.gate2.bad_bonds"),
    )
    assert conv is True and q.is_clean
    assert seen_iters and "bad_bonds" in seen_iters[0]
    assert seen_iters[0]["bad_bonds"] >= 1
    assert seen_iters[-1]["bad_bonds"] == 0


def test_phase1_partition_independent_components_and_phase2_short_circuit_recombination():
    import torch

    from cgback.refinement import _partition_independent_components, run_refinement

    # 1. _partition_independent_components: small (<= 32) and large (> 32 cKDTree) paths
    chain_ids_part = [0, 0] + list(range(1, 39))
    sys_part = _make_guidance_system(["CYS"] * 40, chain_ids=chain_ids_part)
    sys_part.loc_types[:] = 0b11
    sys_part.loc_types[0] = 0b01
    sys_part.loc_types[1] = 0b10
    for i in range(40):
        sys_part.heavy_coordinates[i, 1] = [i * 30.0, 0.0, 0.0]
    # Put res 2 and 3 within 10 A (< 16 A cutoff)
    sys_part.heavy_coordinates[3, 1] = [65.0, 0.0, 0.0]
    # Make res 4 and 5 CA=NaN (grouped together)
    sys_part.heavy_coordinates[4, 1] = [np.nan, 0.0, 0.0]
    sys_part.heavy_coordinates[5, 1] = [np.nan, 0.0, 0.0]
    # Disulfide (6, 7) grouped together even if CA > 16 A
    comps_small = _partition_independent_components(
        sys_part, [0, 1, 2, 3, 4, 5, 6, 7], ss_set={(6, 7)}, cutoff=16.0
    )
    assert [sorted(c) for c in comps_small] == [[0, 1], [2, 3], [4, 5], [6, 7]]

    comps_large = _partition_independent_components(
        sys_part, list(range(36)), ss_set={(6, 7)}, cutoff=16.0
    )
    comp_sets = [set(c) for c in comps_large]
    assert {0, 1} in comp_sets
    assert {2, 3} in comp_sets
    assert {4, 5} in comp_sets
    assert {6, 7} in comp_sets
    assert sum(len(c) for c in comps_large) == 36

    # 2. Multi-component Phase 2 recombination + unary short-circuiting:
    #    Two independent pairs (0,1) and (2,3) separated by 50 A.
    #    Iter 0 keeps all 4 bad so Iter 1 enters K=4 (m_bad=4 <= 16).
    #    In Iter 1, candidate 0 fixes res 0 & 2 (but breaks bond on res 1 & 3 -> unary short-circuit skips clash/pen),
    #    while candidate 1 fixes res 1 & 3 (but breaks bond on res 0 & 2).
    #    Phase 2 coordinate descent recombines cand 0 for {0,2} and cand 1 for {1,3} -> 0 artifacts!
    sys_comb = _make_guidance_system(["GLY", "GLY", "GLY", "GLY"], chain_ids=[0, 1, 2, 3])
    sys_comb.loc_types[:] = 0b11
    sys_comb.heavy_mask[:] = True
    for idx, x_ca in enumerate((0.0, 5.2, 50.0, 55.2)):
        sys_comb.heavy_coordinates[idx, 1] = [x_ca, 0.0, 0.0]
        sys_comb.heavy_coordinates[idx, 0] = [x_ca - 1.45, 0.0, 0.0]
        sys_comb.heavy_coordinates[idx, 2] = [x_ca + 1.45, 0.0, 0.0]
        sys_comb.heavy_coordinates[idx, 3] = [x_ca + 1.45, 1.23, 0.0]
    # Initial pairwise clashes (0,1) and (2,3)
    sys_comb.heavy_coordinates[0, 3] = [2.5, 0.0, 0.0]
    sys_comb.heavy_coordinates[1, 0] = [2.6, 0.0, 0.0]
    sys_comb.heavy_coordinates[2, 3] = [52.5, 0.0, 0.0]
    sys_comb.heavy_coordinates[3, 0] = [52.6, 0.0, 0.0]

    call_n = [0]

    def _recombine_denoise(ds, model, guidance_factory=None):
        call_n[0] += 1
        idxs = ds.indexes.tolist()
        out = np.full((len(idxs), 15, 3), np.nan, dtype=np.float32)
        if call_n[0] == 1:
            # Iter 0 (K=1): leave all 4 clashing so Iter 1 enters K=4
            for pos, r in enumerate(idxs):
                out[pos] = sys_comb.heavy_coordinates[r] - sys_comb.heavy_coordinates[r, 1]
            return out
        # Iter 1 (K=4, len == 16): cand 0 fixes {0,2} & breaks {1,3} bonds; cand 1 fixes {1,3} & breaks {0,2} bonds;
        # cand 2 & 3 break all bonds
        assert len(idxs) == 16
        for pos, r in enumerate(idxs):
            k_cand = pos // 4
            out[pos, 0] = [-1.45, 0.0, 0.0]
            out[pos, 1] = [0.0, 0.0, 0.0]
            out[pos, 2] = [1.45, 0.0, 0.0]
            out[pos, 3] = [1.45, 1.23, 0.0]
            good_for_r = (k_cand == 0 and r in (0, 2)) or (k_cand == 1 and r in (1, 3))
            if not good_for_r:
                # Exploded C-O bond (5.0 A) AND close to neighbor -> unary bond check short-circuits
                out[pos, 3] = [1.45, 6.0, 0.0]
        return out

    class _FakeModel20:
        num_timesteps = 20

    iters_c, conv_c, q_c = run_refinement(
        sys_comb,
        config=RefinementConfig(guided=False, max_iterations=5, check_peptide_geometry=False),
        fix_model=_FakeModel20(),  # type: ignore[arg-type]
        fix_cutoff=8.0,
        device=torch.device("cpu"),
        batch_size=32,
        max_edges=None,
        precision="fp32",
        generator=None,
        ca_tree=None,
        skip_add_hydrogen=True,
        keep_intermediate=False,
        output_path=None,
        write_intermediate=None,
        denoise_fn=_recombine_denoise,
        logger=logging.getLogger("cgback.test.phase2.recombine"),
    )
    assert conv_c is True and q_c.is_clean and iters_c == 2


def test_phase2_stagnant_pocket_expansion_k1_rollback_and_device_agnostic_policy():
    import torch

    from cgback.refinement import run_refinement

    class _FakeModel20:
        num_timesteps = 20

    # 1. Stagnant pocket expansion at stagnant == 4:
    #    - Res 0 (masked) is stubbornly clashing with fixed Res 1 (unmasked) for 4 iterations.
    #    - Res 2 is flexible (initial_heavy_mask=True) within 4.0 A heavy-atom distance of Res 0 -> MUST be added at iter 3 (stagnant=4)!
    #    - Res 3 is unmasked (initial_heavy_mask=False) within 4.0 A of Res 0 -> MUST NOT be added by pocket expansion!
    #    - Res 4 is flexible (initial_heavy_mask=True) at 20.0 A (> 5.0 A) -> MUST NOT be added!
    sys_pkt = _make_guidance_system(["GLY"] * 5, chain_ids=[0, 1, 2, 3, 4])
    sys_pkt.loc_types[:] = 0b11
    sys_pkt.heavy_mask[:] = [True, False, True, False, True]
    for idx, pos in enumerate(([0.0, 0.0, 0.0], [5.2, 0.0, 0.0], [0.0, 3.8, 0.0], [0.0, -3.8, 0.0], [20.0, 0.0, 0.0])):
        ca = np.array(pos, dtype=np.float32)
        sys_pkt.heavy_coordinates[idx, 1] = ca
        sys_pkt.heavy_coordinates[idx, 0] = ca + [-1.45, 0.0, 0.0]
        sys_pkt.heavy_coordinates[idx, 2] = ca + [1.45, 0.0, 0.0]
        sys_pkt.heavy_coordinates[idx, 3] = ca + [1.45, 1.23, 0.0]
    # Make Res 0 clash with Res 1 initially (until pocket expansion runs): O[0]=[2.30,0,0] vs N[1]=[3.75,0,0] (d=1.45 < 1.60)
    # When cleared, C[0]=[1.45,0,0] and OXT[0]~=[2.07,-1.07,0] are both > 1.60 A from N[1]=[3.75,0,0]!
    sys_pkt.heavy_coordinates[0, 3] = [2.30, 0.0, 0.0]

    seen_batches: list[list[int]] = []

    def _pocket_denoise(ds, model, guidance_factory=None):
        idxs = ds.indexes.tolist()
        seen_batches.append(idxs)
        out = np.full((len(idxs), 15, 3), np.nan, dtype=np.float32)
        # Keep Res 0 clashing with Res 1 for the first 4 iterations (stagnant 1, 2, 3, 4), then clear on iter with pocket expansion!
        expanded = 2 in idxs
        for pos, r in enumerate(idxs):
            if r == 0 and not expanded:
                out[pos] = sys_pkt.heavy_coordinates[0] - sys_pkt.heavy_coordinates[0, 1]
            else:
                out[pos, 0] = [-1.45, 0.0, 0.0]
                out[pos, 1] = [0.0, 0.0, 0.0]
                out[pos, 2] = [1.45, 0.0, 0.0]
                out[pos, 3] = [1.45, 1.23, 0.0]
        return out

    _, conv_p, q_p = run_refinement(
        sys_pkt,
        config=RefinementConfig(guided=False, max_iterations=10, check_peptide_geometry=False),
        fix_model=_FakeModel20(),  # type: ignore[arg-type]
        fix_cutoff=8.0,
        device=torch.device("cpu"),
        batch_size=1,  # Keep K=1 so seen_batches directly reflects masked_bad_indexes
        max_edges=None,
        precision="fp32",
        generator=None,
        ca_tree=None,
        skip_add_hydrogen=True,
        keep_intermediate=False,
        output_path=None,
        write_intermediate=None,
        denoise_fn=_pocket_denoise,
        logger=logging.getLogger("cgback.test.phase2.pocket"),
    )
    assert conv_p is True and q_p.is_clean
    # Iter 0..2 have stagnant 1..3 (only [0]); Iter 3 reaches stagnant=4 -> expands to [0, 2] (not 3 or 4)
    assert seen_batches[0] == [0]
    assert seen_batches[3] == [0, 2]
    assert all(3 not in b and 4 not in b for b in seen_batches)

    # 2. K=1 greedy rollback + stagnation escape hatch + no NaN revert on initial CG slots:
    #    - Res 0 has valid finite coords (1 clash with Res 1), iter 0 proposes worse coords (score 1 -> 4) -> REVERTED!
    #    - Iter 0..4 (stagnant 1..5): worse moves are reverted; at iter 5 (stagnant == 6, escape hatch),
    #      an uphill move IS accepted!
    sys_rb = _make_guidance_system(["GLY", "GLY"], chain_ids=[0, 1])
    sys_rb.loc_types[:] = 0b11
    sys_rb.heavy_mask[:] = [True, False]
    sys_rb.heavy_coordinates[0, 1] = [0.0, 0.0, 0.0]
    sys_rb.heavy_coordinates[0, 0] = [-1.45, 0.0, 0.0]
    sys_rb.heavy_coordinates[0, 2] = [1.45, 0.0, 0.0]
    sys_rb.heavy_coordinates[0, 3] = [2.40, 0.0, 0.0]  # d(C-O)=0.95 valid; 1 clash with res 1 N=[3.75, 0, 0] (d=1.35 < 1.60)
    sys_rb.heavy_coordinates[1, 1] = [5.20, 0.0, 0.0]
    sys_rb.heavy_coordinates[1, 0] = [3.75, 0.0, 0.0]
    sys_rb.heavy_coordinates[1, 2] = [6.65, 0.0, 0.0]
    sys_rb.heavy_coordinates[1, 3] = [6.65, 1.23, 0.0]

    rb_call = [0]
    observed_o_x: list[float] = []

    def _rollback_denoise(ds, model, guidance_factory=None):
        rb_call[0] += 1
        observed_o_x.append(float(sys_rb.heavy_coordinates[0, 3, 0]))
        out = np.full((1, 15, 3), np.nan, dtype=np.float32)
        out[0, 0] = [-1.45, 0.0, 0.0]
        out[0, 1] = [0.0, 0.0, 0.0]
        if rb_call[0] <= 6:
            # Worse pose: explodes O to [2.50, 10, 0] (adds bond error score=3 > before=1!)
            out[0, 2] = [1.45, 0.0, 0.0]
            out[0, 3] = [2.50, 10.0, 0.0]
        else:
            # Clean pose after escape hatch accepted on stagnant == 6
            out[0, 2] = [1.45, 0.0, 0.0]
            out[0, 3] = [1.45, 1.23, 0.0]
        return out

    _, conv_rb, q_rb = run_refinement(
        sys_rb,
        config=RefinementConfig(guided=False, max_iterations=10, check_peptide_geometry=False),
        fix_model=_FakeModel20(),  # type: ignore[arg-type]
        fix_cutoff=8.0,
        device=torch.device("cpu"),
        batch_size=1,  # Force K=1 across all iterations
        max_edges=None,
        precision="fp32",
        generator=None,
        ca_tree=None,
        skip_add_hydrogen=True,
        keep_intermediate=False,
        output_path=None,
        write_intermediate=None,
        denoise_fn=_rollback_denoise,
        logger=logging.getLogger("cgback.test.phase2.rollback"),
    )
    assert conv_rb is True and q_rb.is_clean
    # Calls 1..6 saw O.x reverted back to 2.40; call 6 (iter 5, stagnant=6) accepted uphill 2.50, so call 7 saw 2.50!
    assert all(abs(x - 2.40) < 1e-4 for x in observed_o_x[:6])
    assert abs(observed_o_x[6] - 2.50) < 1e-4

    # Never revert initial CG NaN slots back to NaN on K=1
    sys_cg_nan = _make_guidance_system(["ALA", "GLY"], chain_ids=[0, 1])
    sys_cg_nan.loc_types[:] = 0b11
    sys_cg_nan.heavy_mask[:] = [True, False]
    sys_cg_nan.heavy_coordinates[0, 1] = [0.0, 0.0, 0.0]
    # Leave ALA[0] N/C/O/CB as NaN (initial CG input); only CA is finite (creates bond error? No, CA-only has no finite bond pairs except missing heavy triggers refinement via chirality/missing? Let's make N/C/O finite and CB=NaN with an intra clash, OR bad chirality)
    sys_cg_nan.heavy_coordinates[0, 0] = [-1.45, 0.0, 0.0]
    sys_cg_nan.heavy_coordinates[0, 2] = [2.0, 0.0, 0.0]  # bond error -> triggers iter 0
    sys_cg_nan.heavy_coordinates[0, 3] = [2.0, 1.23, 0.0]
    # Leave CB (slot 5) as NaN initially
    sys_cg_nan.heavy_coordinates[1, 1] = [3.5, 0.0, 0.0]
    sys_cg_nan.heavy_coordinates[1, 0] = [2.05, 0.0, 0.0]
    sys_cg_nan.heavy_coordinates[1, 2] = [4.95, 0.0, 0.0]
    sys_cg_nan.heavy_coordinates[1, 3] = [4.95, 1.23, 0.0]

    def _cg_nan_worse_denoise(ds, model, guidance_factory=None):
        out = np.full((1, 15, 3), np.nan, dtype=np.float32)
        out[0, 0] = [-1.45, 0.0, 0.0]
        out[0, 1] = [0.0, 0.0, 0.0]
        out[0, 2] = [1.45, 0.0, 0.0]
        out[0, 3] = [1.45, 1.23, 0.0]
        out[0, 5] = [0.0, -5.0, 0.0]  # Finite CB even if bad bond -> must NOT revert CB back to NaN!
        return out

    run_refinement(
        sys_cg_nan,
        config=RefinementConfig(guided=False, max_iterations=1, check_peptide_geometry=False),
        fix_model=_FakeModel20(),  # type: ignore[arg-type]
        fix_cutoff=8.0,
        device=torch.device("cpu"),
        batch_size=1,
        max_edges=None,
        precision="fp32",
        generator=None,
        ca_tree=None,
        skip_add_hydrogen=True,
        keep_intermediate=False,
        output_path=None,
        write_intermediate=None,
        denoise_fn=_cg_nan_worse_denoise,
        logger=logging.getLogger("cgback.test.phase2.nannan"),
    )
    assert np.isfinite(sys_cg_nan.heavy_coordinates[0, 5]).all()

    # 3. Unified device-agnostic K=2..4 policy triggers identically on cpu and non-cpu device
    k_observed: dict[str, list[int]] = {}
    for dev_str in ("cpu", "cuda"):
        sys_dev = _make_guidance_system(["GLY", "GLY"], chain_ids=[0, 1])
        sys_dev.loc_types[:] = 0b11
        sys_dev.heavy_mask[:] = [True, False]
        sys_dev.heavy_coordinates[0, 1] = [0.0, 0.0, 0.0]
        sys_dev.heavy_coordinates[0, 0] = [-1.45, 0.0, 0.0]
        sys_dev.heavy_coordinates[0, 2] = [2.2, 0.0, 0.0]  # unary bond error on Res 0 only (unmasked_bad_indexes == [])
        sys_dev.heavy_coordinates[0, 3] = [2.2, 1.23, 0.0]
        sys_dev.heavy_coordinates[1, 1] = [10.0, 0.0, 0.0]
        sys_dev.heavy_coordinates[1, 0] = [8.55, 0.0, 0.0]
        sys_dev.heavy_coordinates[1, 2] = [11.45, 0.0, 0.0]
        sys_dev.heavy_coordinates[1, 3] = [11.45, 1.23, 0.0]
        lens: list[int] = []

        def _dev_denoise(ds, model, guidance_factory=None, _lens=lens):
            _lens.append(len(ds.indexes))
            out = np.full((len(ds), 15, 3), np.nan, dtype=np.float32)
            for pos in range(len(ds)):
                out[pos, 0] = [-1.45, 0.0, 0.0]
                out[pos, 1] = [0.0, 0.0, 0.0]
                if len(_lens) == 1:
                    out[pos, 2] = [2.2, 0.0, 0.0]
                    out[pos, 3] = [2.2, 1.23, 0.0]
                else:
                    out[pos, 2] = [1.45, 0.0, 0.0]
                    out[pos, 3] = [1.45, 1.23, 0.0]
            return out

        run_refinement(
            sys_dev,
            config=RefinementConfig(guided=False, max_iterations=5, check_peptide_geometry=False),
            fix_model=_FakeModel20(),  # type: ignore[arg-type]
            fix_cutoff=8.0,
            device=torch.device(dev_str),
            batch_size=32,
            max_edges=None,
            precision="fp32",
            generator=None,
            ca_tree=None,
            skip_add_hydrogen=True,
            keep_intermediate=False,
            output_path=None,
            write_intermediate=None,
            denoise_fn=_dev_denoise,
            logger=logging.getLogger(f"cgback.test.phase2.dev.{dev_str}"),
        )
        k_observed[dev_str] = lens
    # Iter 0 uses K=1 (len=1); Iter 1 uses K=4 (len=4) identically on both cpu and cuda!
    assert k_observed["cpu"] == [1, 4]
    assert k_observed["cuda"] == [1, 4]


def test_phase2_k1_rollback_multi_cys_resyncs_accepted_cys_and_disulfide_partners():
    """Regression: K=1 rollback with >=2 masked CYS must re-sync HG on accepted CYS and flipped outside partners."""
    import torch

    from cgback.hydrogen import find_bond_length_errors, update_hydrogen_coordinates
    from cgback.refinement import run_refinement
    from cgback.topology import HEAVY_ATOM_TYPE_ENCODER, HYDROGEN_ATOM_TYPE_ENCODER

    cys_enc = HEAVY_ATOM_TYPE_ENCODER["CYS"]
    cys_h_enc = HYDROGEN_ATOM_TYPE_ENCODER["CYS"]
    hg_slot = cys_h_enc["HG"]
    sg_slot = cys_enc["SG"]

    class _FakeModel20:
        num_timesteps = 20

    def _set_clean_cys(sys_obj: System, r_idx: int, ca_xyz: tuple[float, float, float]) -> None:
        ca = np.array(ca_xyz, dtype=np.float32)
        sys_obj.heavy_coordinates[r_idx, cys_enc["N"]] = ca + [-1.45, 0.0, 0.0]
        sys_obj.heavy_coordinates[r_idx, cys_enc["CA"]] = ca
        sys_obj.heavy_coordinates[r_idx, cys_enc["C"]] = ca + [0.52, 1.42, 0.0]
        sys_obj.heavy_coordinates[r_idx, cys_enc["O"]] = ca + [1.72, 1.68, 0.0]
        sys_obj.heavy_coordinates[r_idx, cys_enc["OXT"]] = ca + [-0.25, 2.38, 0.0]
        sys_obj.heavy_coordinates[r_idx, cys_enc["CB"]] = ca + [0.52, -0.75, -1.21]
        sys_obj.heavy_coordinates[r_idx, cys_enc["SG"]] = ca + [2.30, -0.75, -1.21]

    # Case 1: 2 masked CYS (Res 0 reverts, Res 1 accepts with SG moved > 3 A and keeps finite HG)
    sys1 = _make_guidance_system(["CYS", "CYS"], chain_ids=[0, 1])
    sys1.loc_types[:] = 0b11
    sys1.heavy_mask[:] = [True, True]
    sys1.hydrogen_mask[:] = [True, True]
    _set_clean_cys(sys1, 0, (0.0, 0.0, 0.0))
    _set_clean_cys(sys1, 1, (25.0, 0.0, 0.0))
    # Give Res 0 one bad bond (before_score=3) and Res 1 one bad SG bond (before_score=3)
    sys1.heavy_coordinates[0, cys_enc["O"]] = [4.0, 1.68, 0.0]
    sys1.heavy_coordinates[1, sg_slot] = [25.52, -3.50, -1.21]  # ~2.75 A from CB -> bond error
    update_hydrogen_coordinates(sys1)

    prev_res0_heavy = sys1.heavy_coordinates[0].copy()
    prev_res0_hg = sys1.hydrogen_coordinates[0, hg_slot].copy()
    prev_res1_sg = sys1.heavy_coordinates[1, sg_slot].copy()
    prev_res1_hg = sys1.hydrogen_coordinates[1, hg_slot].copy()
    assert np.isfinite(prev_res0_hg).all() and np.isfinite(prev_res1_hg).all()

    def _case1_denoise(ds, model, guidance_factory=None):
        idxs = ds.indexes.tolist()
        assert idxs == [0, 1]
        out = np.full((2, 15, 3), np.nan, dtype=np.float32)
        # Res 0 proposes strictly worse pose (O exploded + SG exploded -> after_score > 3 -> REVERTS)
        out[0] = sys1.heavy_coordinates[0] - sys1.heavy_coordinates[0, 1]
        out[0, cys_enc["O"]] = [12.0, 0.0, 0.0]
        out[0, sg_slot] = [12.0, -5.0, 0.0]
        # Res 1 proposes clean pose with SG moved > 3 A (after_score=0 -> ACCEPTS)
        out[1, cys_enc["N"]] = [-1.45, 0.0, 0.0]
        out[1, cys_enc["CA"]] = [0.0, 0.0, 0.0]
        out[1, cys_enc["C"]] = [0.52, 1.42, 0.0]
        out[1, cys_enc["O"]] = [1.72, 1.68, 0.0]
        out[1, cys_enc["CB"]] = [0.52, -0.75, -1.21]
        out[1, sg_slot] = [2.30, -0.75, -1.21]
        return out

    run_refinement(
        sys1,
        config=RefinementConfig(guided=False, max_iterations=1, check_peptide_geometry=False),
        fix_model=_FakeModel20(),  # type: ignore[arg-type]
        fix_cutoff=8.0,
        device=torch.device("cpu"),
        batch_size=32,
        max_edges=None,
        precision="fp32",
        generator=None,
        ca_tree=None,
        skip_add_hydrogen=False,
        keep_intermediate=False,
        output_path=None,
        write_intermediate=None,
        denoise_fn=_case1_denoise,
        logger=logging.getLogger("cgback.test.phase2.multi_cys_k1.case1"),
    )

    # Res 0 reverted to prior heavy/HG geometry
    assert np.allclose(sys1.heavy_coordinates[0, :sg_slot + 1], prev_res0_heavy[:sg_slot + 1], atol=1e-5, equal_nan=True)
    assert np.allclose(sys1.hydrogen_coordinates[0, hg_slot], prev_res0_hg, atol=1e-5)

    # Res 1 accepted new SG (> 1 A away) AND HG is attached to new SG (~1.33 A), not stale prev_res1_hg!
    new_sg1 = sys1.heavy_coordinates[1, sg_slot]
    new_hg1 = sys1.hydrogen_coordinates[1, hg_slot]
    assert float(np.linalg.norm(new_sg1 - prev_res1_sg)) > 1.0
    assert np.isfinite(new_hg1).all()
    assert float(np.linalg.norm(new_hg1 - prev_res1_hg)) > 1.0
    assert float(np.linalg.norm(new_hg1 - new_sg1)) == pytest.approx(1.33, abs=0.02)
    assert find_bond_length_errors(sys1, residue_indexes=[1]) == []

    # Case 2: 2 masked CYS + outside unmasked CYS partner (Res 2).
    # Res 0 reverts; Res 1 accepts and breaks its disulfide with Res 2 -> both Res 1 and Res 2 get thiol HG!
    sys2 = _make_guidance_system(["CYS", "CYS", "CYS"], chain_ids=[0, 1, 2])
    sys2.loc_types[:] = 0b11
    sys2.heavy_mask[:] = [True, True, False]
    sys2.hydrogen_mask[:] = [True, True, True]
    _set_clean_cys(sys2, 0, (0.0, 0.0, 0.0))
    _set_clean_cys(sys2, 1, (25.0, 0.0, 0.0))
    _set_clean_cys(sys2, 2, (31.5, 0.0, 0.0))
    # Place Res 2 CB/SG so SG[2] forms a 2.03 A disulfide with initial SG[1]=[27.30, -0.75, -1.21]
    sys2.heavy_coordinates[2, cys_enc["CB"]] = [31.0, -0.75, -1.21]
    sys2.heavy_coordinates[2, sg_slot] = [29.33, -0.75, -1.21]
    # Give Res 0 & Res 1 initial O bond errors (before_score=3 each)
    sys2.heavy_coordinates[0, cys_enc["O"]] = [4.0, 1.68, 0.0]
    sys2.heavy_coordinates[1, cys_enc["O"]] = [29.0, 1.68, 0.0]
    update_hydrogen_coordinates(sys2)
    sys2.hydrogen_mask[2] = False
    assert np.isfinite(sys2.hydrogen_coordinates[2, cys_h_enc["HA"]]).all()
    assert np.isnan(sys2.hydrogen_coordinates[1, hg_slot]).all()
    assert np.isnan(sys2.hydrogen_coordinates[2, hg_slot]).all()

    prev2_res0_heavy = sys2.heavy_coordinates[0].copy()
    prev2_res0_hg = sys2.hydrogen_coordinates[0, hg_slot].copy()
    prev2_res1_sg = sys2.heavy_coordinates[1, sg_slot].copy()

    def _case2_denoise(ds, model, guidance_factory=None):
        idxs = ds.indexes.tolist()
        assert idxs == [0, 1]
        out = np.full((2, 15, 3), np.nan, dtype=np.float32)
        # Res 0 worse -> REVERTS
        out[0] = sys2.heavy_coordinates[0] - sys2.heavy_coordinates[0, 1]
        out[0, cys_enc["O"]] = [12.0, 0.0, 0.0]
        out[0, sg_slot] = [12.0, -5.0, 0.0]
        # Res 1 fixes O and swings SG downward ([0.52, -2.55, -1.21]), breaking disulfide with Res 2!
        out[1, cys_enc["N"]] = [-1.45, 0.0, 0.0]
        out[1, cys_enc["CA"]] = [0.0, 0.0, 0.0]
        out[1, cys_enc["C"]] = [0.52, 1.42, 0.0]
        out[1, cys_enc["O"]] = [1.72, 1.68, 0.0]
        out[1, cys_enc["CB"]] = [0.52, -0.75, -1.21]
        out[1, sg_slot] = [0.52, -2.55, -1.21]
        return out

    run_refinement(
        sys2,
        config=RefinementConfig(guided=False, max_iterations=1, check_peptide_geometry=False),
        fix_model=_FakeModel20(),  # type: ignore[arg-type]
        fix_cutoff=8.0,
        device=torch.device("cpu"),
        batch_size=32,
        max_edges=None,
        precision="fp32",
        generator=None,
        ca_tree=None,
        skip_add_hydrogen=False,
        keep_intermediate=False,
        output_path=None,
        write_intermediate=None,
        denoise_fn=_case2_denoise,
        logger=logging.getLogger("cgback.test.phase2.multi_cys_k1.case2"),
    )

    # Res 0 reverted cleanly
    assert np.allclose(sys2.heavy_coordinates[0, :sg_slot + 1], prev2_res0_heavy[:sg_slot + 1], atol=1e-5, equal_nan=True)
    assert np.allclose(sys2.hydrogen_coordinates[0, hg_slot], prev2_res0_hg, atol=1e-5)

    # Res 1 moved SG > 2 A, broke disulfide, and got HG synced to its new SG
    sg2_1 = sys2.heavy_coordinates[1, sg_slot]
    hg2_1 = sys2.hydrogen_coordinates[1, hg_slot]
    assert float(np.linalg.norm(sg2_1 - prev2_res1_sg)) > 2.0
    assert np.isfinite(hg2_1).all()
    assert float(np.linalg.norm(hg2_1 - sg2_1)) == pytest.approx(1.33, abs=0.02)

    # Outside unmasked partner Res 2 also got its thiol HG restored (~1.33 A from SG[2])
    sg2_2 = sys2.heavy_coordinates[2, sg_slot]
    hg2_2 = sys2.hydrogen_coordinates[2, hg_slot]
    assert np.isfinite(hg2_2).all()
    assert float(np.linalg.norm(hg2_2 - sg2_2)) == pytest.approx(1.33, abs=0.02)
    assert find_bond_length_errors(sys2, residue_indexes=[1, 2]) == []
