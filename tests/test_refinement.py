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
