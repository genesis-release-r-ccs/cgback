"""Structure validation, structured reports, obstacle-guided diffusion, and iterative refinement."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from scipy.spatial import cKDTree
from torch import Tensor

from cgback.clash import (
    build_hetatm_tree,
    find_clashes,
    find_unfixable_ca_clashes,
    update_clashes,
)
from cgback.config import RefinementConfig
from cgback.dataloader import GraphDataloaderItem
from cgback.dataset import ProteinDataset
from cgback.diffuser import Diffuser, GuidanceFn
from cgback.exceptions import InputFileError, RefinementError
from cgback.hydrogen import (
    calculate_num_chiral_centers,
    calculate_num_peptide_bonds,
    find_incorrect_chiral_centers,
    find_peptide_geometry_errors,
    place_oxt_atoms,
    update_hydrogen_coordinates,
)
from cgback.penetration import (
    build_ring_neighbor_list,
    build_ring_reverse_index,
    find_penetrations,
    find_residues_with_rings,
    initialize_ring_descriptors,
    update_penetrations,
    update_ring_descriptors,
)
from cgback.system import System
from cgback.topology import (
    BACKBONE_ATOM_TYPE_ENCODER,
    CROSS_PEPTIDE_HH,
    HEAVY_ATOM_TYPE_ENCODER,
    LOC_TYPE_ENCODER,
    RESIDUE_TYPE_DECODER,
    detect_disulfide_bonds,
)

_CA_SLOT = BACKBONE_ATOM_TYPE_ENCODER["CA"]
_N_SLOT = BACKBONE_ATOM_TYPE_ENCODER["N"]
_C_SLOT = BACKBONE_ATOM_TYPE_ENCODER["C"]
_SG_SLOT = HEAVY_ATOM_TYPE_ENCODER["CYS"]["SG"]
_SG_LOC = _SG_SLOT - 2  # Local target layout: 0=N, 1=C, 2=O, 3=CB, 4=SG
_CTER_FLAG = LOC_TYPE_ENCODER["CTER"]
_NTER_FLAG = LOC_TYPE_ENCODER["NTER"]

RefinementCallback = Callable[[dict[str, Any]], None]


@dataclass
class QualityReport:
    num_residues: int = 0
    num_chains: int = 0
    num_heavy_atoms: int = 0
    num_hydrogen_atoms: int = 0
    num_hetatm_records: int = 0
    num_disulfide_bonds: int = 0
    num_ring_penetrations: int = 0
    num_clashes: int = 0
    num_unfixable_ca_clashes: int = 0
    num_chirality_errors: int = 0
    num_peptide_errors: int = 0
    ring_score_pct: float = 0.0
    clash_score_pct: float = 0.0
    chirality_score_pct: float = 0.0
    peptide_score_pct: float = 0.0
    disulfide_bonds: list[tuple[int, int]] = field(default_factory=list)
    penetrations: list[tuple[int, int]] = field(default_factory=list)
    clashes: list[tuple[int, int]] = field(default_factory=list)
    unfixable_ca_clashes: list[tuple[int, int]] = field(default_factory=list)
    chirality_errors: list[tuple[int, str]] = field(default_factory=list)
    peptide_errors: list[tuple[int, int, str]] = field(default_factory=list)

    @property
    def total_artifacts(self) -> int:
        return (
            self.num_ring_penetrations
            + self.num_clashes
            + self.num_chirality_errors
            + self.num_peptide_errors
        )

    @property
    def is_clean(self) -> bool:
        return self.total_artifacts == 0

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["total_artifacts"] = self.total_artifacts
        d["is_clean"] = self.is_clean
        return d

    def write_json(self, path: str | Path) -> Path:
        out = Path(path)
        out.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        return out


@dataclass
class BackmapReport:
    model: str = "M"
    fix_model: str = "M"
    device: str = "cpu"
    precision: str = "fp32"
    seed: int | None = 42
    num_frames: int = 1
    refinement_iterations: int = 0
    refinement_converged: bool = True
    minimization_ran: bool = False
    minimization_initial_energy_kj: float | None = None
    minimization_final_energy_kj: float | None = None
    timings_s: dict[str, float] = field(default_factory=dict)
    quality: QualityReport = field(default_factory=QualityReport)
    warnings: list[str] = field(default_factory=list)
    intermediate_files: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["quality"] = self.quality.to_dict()
        return d

    def write_json(self, path: str | Path) -> Path:
        out = Path(path)
        out.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        return out


def check_quality(
    system: System,
    *,
    check_clashes: bool = True,
    check_hetatm: bool = True,
    check_peptide_geometry: bool = True,
    ca_tree: cKDTree | None = None,
) -> QualityReport:
    """Compute a complete physical-invariant QualityReport for a System."""
    n = len(system)
    if n == 0:
        return QualityReport()

    if ca_tree is None:
        ca = np.ascontiguousarray(system.heavy_coordinates[:, _CA_SLOT, :], dtype=np.float32)
        ca_tree = cKDTree(ca) if np.isfinite(ca).all() else None

    disulfides = detect_disulfide_bonds(system)
    ss_set = set(disulfides)

    ring_res = find_residues_with_rings(system)
    ring_nbrs = build_ring_neighbor_list(system, ring_res, ca_tree=ca_tree)
    ring_descs = initialize_ring_descriptors(system, ring_res)
    penetrations = find_penetrations(
        system, ring_descs, ring_nbrs, disulfide_bonds=disulfides, return_all=True
    )

    chiral_errs, num_chiral_bad = find_incorrect_chiral_centers(system)
    num_chiral_total = calculate_num_chiral_centers(system)

    het_tree = build_hetatm_tree(system) if check_hetatm else None
    unfixable_set = (
        find_unfixable_ca_clashes(
            system, ca_tree=ca_tree, hetatm_tree=het_tree, check_hetatm=check_hetatm
        )
        if check_clashes
        else set()
    )
    all_clashes = (
        find_clashes(
            system,
            check_hetatm=check_hetatm,
            hetatm_tree=het_tree,
            ca_tree=ca_tree,
            disulfide_pairs=ss_set,
        )
        if check_clashes
        else []
    )
    fixable_clashes = [c for c in all_clashes if c not in unfixable_set]

    peptide_errs = (
        find_peptide_geometry_errors(system) if check_peptide_geometry else []
    )
    num_peptide_bonds = calculate_num_peptide_bonds(system)

    bad_rings = len({ring_descs[p[0]].residue_index for p in penetrations})
    bad_clash_res = len({idx for pair in fixable_clashes for idx in pair if idx >= 0})

    ring_score = (bad_rings / len(ring_res) * 100.0) if ring_res else 0.0
    clash_score = (bad_clash_res / n * 100.0) if n > 0 else 0.0
    chiral_score = (num_chiral_bad / num_chiral_total * 100.0) if num_chiral_total > 0 else 0.0
    peptide_score = (
        (len(peptide_errs) / num_peptide_bonds * 100.0) if num_peptide_bonds > 0 else 0.0
    )

    return QualityReport(
        num_residues=n,
        num_chains=system.num_chains,
        num_heavy_atoms=system.num_heavy_atoms,
        num_hydrogen_atoms=system.num_hydrogen_atoms,
        num_hetatm_records=len(system.hetatm_records) if system.hetatm_records else 0,
        num_disulfide_bonds=len(disulfides),
        num_ring_penetrations=len(penetrations),
        num_clashes=len(fixable_clashes),
        num_unfixable_ca_clashes=len(unfixable_set),
        num_chirality_errors=num_chiral_bad,
        num_peptide_errors=len(peptide_errs),
        ring_score_pct=round(ring_score, 3),
        clash_score_pct=round(clash_score, 3),
        chirality_score_pct=round(chiral_score, 3),
        peptide_score_pct=round(peptide_score, 3),
        disulfide_bonds=disulfides,
        penetrations=[(ring_descs[p[0]].residue_index, p[1]) for p in penetrations],
        clashes=fixable_clashes,
        unfixable_ca_clashes=sorted(unfixable_set),
        chirality_errors=chiral_errs,
        peptide_errors=peptide_errs,
    )


def build_guidance_fn(
    system: System,
    batch_res_indices: Sequence[int],
    batch: GraphDataloaderItem,
    *,
    all_resampled_set: set[int],
    ca_tree: cKDTree | None,
    hetatm_tree: tuple[cKDTree, NDArray[np.float32]] | None,
    device: torch.device,
    strength: float = 0.25,
    start_step: int = 10,
    obstacle_cutoff: float = 2.0,
    max_step_norm: float = 0.35,
) -> GuidanceFn | None:
    """Build a lightweight zero-retrain analytical potential guidance callback for late denoising steps.

    Steers resampled target atoms away from both:
    - fixed neighboring heavy atoms and HETATM obstacles, AND
    - other simultaneously resampled neighbors in the same batch (coupled mutual repulsion),
    while gently tethering inter-residue peptide C-N bonds (fixed or coupled) toward 1.33 Å.
    """
    if strength <= 0.0 or len(batch_res_indices) == 0:
        return None

    num_h_list = batch.num_h.tolist()
    num_u_list = batch.num_u.tolist()
    n_res_sys = len(system)
    batch_res_set = set(batch_res_indices)
    ss_set = set(detect_disulfide_bonds(system))

    valid_ca_indices: NDArray[np.intp] | None = None
    if ca_tree is None:
        ca_all = system.heavy_coordinates[:, _CA_SLOT]
        valid_ca_mask = np.isfinite(ca_all).all(axis=1)
        valid_ca_indices = np.flatnonzero(valid_ca_mask)
        if len(valid_ca_indices) > 0:
            ca_tree = cKDTree(np.ascontiguousarray(ca_all[valid_ca_mask], dtype=np.float32))

    # Precompute obstacle atom clouds, pair exclusion masks & peptide anchors in each graph's local CA frame
    obs_target_starts: list[int] = []
    obs_target_ends: list[int] = []
    obs_clouds: list[Tensor] = []
    obs_pair_masks: list[Tensor] = []

    tether_node_idxs: list[int] = []
    tether_anchor_pts: list[NDArray[np.float32]] = []

    # Track spans & world CA centers for intra-batch coupled repulsion + peptide tethering
    res_spans: dict[int, tuple[int, int, Tensor]] = {}
    ca_np_list: list[NDArray[np.float32]] = []

    offset = 0
    for res_idx, n_h, n_u in zip(batch_res_indices, num_h_list, num_u_list, strict=True):
        ca_center = system.heavy_coordinates[res_idx, _CA_SLOT]
        ca_np_list.append(ca_center)
        res_spans[res_idx] = (
            offset,
            offset + n_h,
            torch.from_numpy(np.ascontiguousarray(ca_center, dtype=np.float32)).to(device),
        )
        local_obs: list[NDArray[np.float32]] = []
        local_masks: list[NDArray[np.float32]] = []
        target_slots = [0, 2, 3, *range(5, 5 + max(0, n_h - 3))][:n_h]
        ca_is_finite = bool(np.isfinite(ca_center).all())

        # Collect heavy atoms of fixed neighbors + fixed CA of resampled neighbors within 9 A
        if ca_tree is not None and ca_is_finite and n_h > 0:
            nbrs = ca_tree.query_ball_point(ca_center, r=9.0)
            for nb in nbrs:
                nb_i = int(valid_ca_indices[nb]) if valid_ca_indices is not None else int(nb)
                if nb_i == res_idx:
                    continue
                nb_heavy = system.heavy_coordinates[nb_i]
                if nb_i in all_resampled_set:
                    if not np.isfinite(nb_heavy[_CA_SLOT]).all():
                        continue
                    obs_slots = [_CA_SLOT]
                    obs_pts = nb_heavy[_CA_SLOT : _CA_SLOT + 1] - ca_center
                else:
                    valid_slots = np.flatnonzero(np.isfinite(nb_heavy).all(axis=-1))
                    if len(valid_slots) == 0:
                        continue
                    obs_slots = valid_slots.tolist()
                    obs_pts = nb_heavy[valid_slots] - ca_center

                excl = np.zeros((n_h, len(obs_slots)), dtype=bool)
                if (
                    nb_i == res_idx - 1
                    and system.chain_ids[nb_i] == system.chain_ids[res_idx]
                    and (int(system.loc_types[nb_i]) & _CTER_FLAG) == 0
                    and (int(system.loc_types[res_idx]) & _NTER_FLAG) == 0
                ):
                    rt_curr = int(system.residue_types[res_idx])
                    excl |= CROSS_PEPTIDE_HH[rt_curr][np.ix_(obs_slots, target_slots)].T
                elif (
                    nb_i == res_idx + 1
                    and system.chain_ids[res_idx] == system.chain_ids[nb_i]
                    and (int(system.loc_types[res_idx]) & _CTER_FLAG) == 0
                    and (int(system.loc_types[nb_i]) & _NTER_FLAG) == 0
                ):
                    rt_next = int(system.residue_types[nb_i])
                    excl |= CROSS_PEPTIDE_HH[rt_next][np.ix_(target_slots, obs_slots)]

                ss_pair = (res_idx, nb_i) if res_idx < nb_i else (nb_i, res_idx)
                if ss_pair in ss_set and _SG_SLOT in target_slots and _SG_SLOT in obs_slots:
                    excl[target_slots.index(_SG_SLOT), obs_slots.index(_SG_SLOT)] = True

                local_obs.append(obs_pts)
                local_masks.append((~excl).astype(np.float32))

        # Collect nearby HETATM obstacle atoms within 9 A of CA
        if hetatm_tree is not None and ca_is_finite and n_h > 0:
            htree, hdata = hetatm_tree
            hcands = htree.query_ball_point(ca_center, r=9.0)
            if hcands:
                local_obs.append(hdata[hcands] - ca_center)
                local_masks.append(np.ones((n_h, len(hcands)), dtype=np.float32))

        if local_obs and n_h > 0:
            cloud_np = np.concatenate(local_obs, axis=0).astype(np.float32, copy=False)
            mask_np = np.concatenate(local_masks, axis=1).astype(np.float32, copy=False)
            obs_target_starts.append(offset)
            obs_target_ends.append(offset + n_h)
            obs_clouds.append(torch.from_numpy(cloud_np).to(device))
            obs_pair_masks.append(torch.from_numpy(mask_np).to(device))

        # Fixed (or cross-batch) peptide-bond anchors: N is local node 0, C is local node 1
        if (
            ca_is_finite
            and res_idx > 0
            and (res_idx - 1) not in batch_res_set
            and system.chain_ids[res_idx - 1] == system.chain_ids[res_idx]
            and (int(system.loc_types[res_idx - 1]) & _CTER_FLAG) == 0
            and (int(system.loc_types[res_idx]) & _NTER_FLAG) == 0
        ):
            c_prev = system.heavy_coordinates[res_idx - 1, _C_SLOT]
            if np.isfinite(c_prev).all():
                tether_node_idxs.append(offset)  # N atom
                tether_anchor_pts.append((c_prev - ca_center).astype(np.float32))

        if (
            ca_is_finite
            and res_idx + 1 < n_res_sys
            and (res_idx + 1) not in batch_res_set
            and system.chain_ids[res_idx] == system.chain_ids[res_idx + 1]
            and (int(system.loc_types[res_idx]) & _CTER_FLAG) == 0
            and (int(system.loc_types[res_idx + 1]) & _NTER_FLAG) == 0
        ):
            n_next = system.heavy_coordinates[res_idx + 1, _N_SLOT]
            if np.isfinite(n_next).all():
                tether_node_idxs.append(offset + 1)  # C atom
                tether_anchor_pts.append((n_next - ca_center).astype(np.float32))

        offset += n_h + n_u

    # Build coupled intra-batch pairs (within 13 A CA) for mutual repulsion + peptide tether
    coupled_pairs: list[tuple[int, int, Tensor, int, int, Tensor, Tensor | None]] = []
    coupled_peptides: list[tuple[int, Tensor, int, Tensor]] = []
    if len(batch_res_indices) >= 2 and ca_tree is not None:
        seen_pairs: set[tuple[int, int]] = set()
        for r1, ca1 in zip(batch_res_indices, ca_np_list, strict=True):
            if not np.isfinite(ca1).all():
                continue
            for nb in ca_tree.query_ball_point(ca1, r=13.0):
                r2 = int(valid_ca_indices[nb]) if valid_ca_indices is not None else int(nb)
                if r2 <= r1 or r2 not in batch_res_set:
                    continue
                if (r1, r2) in seen_pairs:
                    continue
                seen_pairs.add((r1, r2))
                lo1, hi1, ca1_t = res_spans[r1]
                lo2, hi2, ca2_t = res_spans[r2]
                is_linked = (
                    r2 == r1 + 1
                    and system.chain_ids[r1] == system.chain_ids[r2]
                    and (int(system.loc_types[r1]) & _CTER_FLAG) == 0
                    and (int(system.loc_types[r2]) & _NTER_FLAG) == 0
                )
                next_is_pro = RESIDUE_TYPE_DECODER[int(system.residue_types[r2])] == "PRO"
                is_disulfide = (r1, r2) in ss_set
                n1 = hi1 - lo1
                n2 = hi2 - lo2
                coupled_mask_t: Tensor | None = None
                if (is_linked or is_disulfide) and n1 > 0 and n2 > 0:
                    cmask = np.ones((n1, n2), dtype=np.float32)
                    if is_linked:
                        # Local target layout: 0=N, 1=C, 2=O, 3+=sidechain (PRO CD is local idx 5)
                        if n1 > 1 and n2 > 0:
                            cmask[1, 0] = 0.0  # C[r1] - N[r2] (1-2)
                        if n1 > 2 and n2 > 0:
                            cmask[2, 0] = 0.0  # O[r1] - N[r2] (1-3)
                        if next_is_pro and n1 > 1 and n2 > 5:
                            cmask[1, 5] = 0.0  # C[r1] - CD[PRO r2] (1-3)
                    if is_disulfide and n1 > _SG_LOC and n2 > _SG_LOC:
                        cmask[_SG_LOC, _SG_LOC] = 0.0  # SG[r1] - SG[r2]
                    coupled_mask_t = torch.from_numpy(cmask).to(device)
                coupled_pairs.append((lo1, hi1, ca1_t, lo2, hi2, ca2_t, coupled_mask_t))
                if is_linked:
                    # C[r1] is local node lo1 + 1; N[r2] is local node lo2 + 0
                    coupled_peptides.append((lo1 + 1, ca1_t, lo2, ca2_t))

    if not obs_clouds and not tether_node_idxs and not coupled_pairs:
        return None

    tether_idx_t = (
        torch.tensor(tether_node_idxs, dtype=torch.int64, device=device)
        if tether_node_idxs
        else None
    )
    tether_pts_t = (
        torch.from_numpy(np.stack(tether_anchor_pts, axis=0)).to(device)
        if tether_anchor_pts
        else None
    )

    def _guidance(x0_hat: Tensor, xw_next: Tensor, step: int, mask: Tensor) -> Tensor:
        if step > start_step or step <= 1:
            return xw_next

        step_scale = strength * (step / float(start_step))
        delta = torch.zeros_like(xw_next)

        # 1. Repulsion from fixed neighboring heavy atoms, fixed CAs & HETATM obstacles
        for lo, hi, cloud, pmask in zip(
            obs_target_starts, obs_target_ends, obs_clouds, obs_pair_masks, strict=True
        ):
            pts = x0_hat[lo:hi]
            diff = pts[:, None, :] - cloud[None, :, :]
            dist = torch.sqrt(torch.sum(diff * diff, dim=-1) + 1e-8)
            overlap = (obstacle_cutoff - dist).clamp(min=0.0) * pmask
            direction = diff / dist.unsqueeze(-1)
            delta[lo:hi] += step_scale * torch.sum(overlap.unsqueeze(-1) * direction, dim=1)

        # 2. Coupled mutual repulsion between simultaneously resampled neighbors
        for lo1, hi1, ca1_t, lo2, hi2, ca2_t, coupled_mask_t in coupled_pairs:
            p1 = x0_hat[lo1:hi1] + ca1_t
            p2 = x0_hat[lo2:hi2] + ca2_t
            diff = p1[:, None, :] - p2[None, :, :]  # (n1, n2, 3)
            dist = torch.sqrt(torch.sum(diff * diff, dim=-1) + 1e-8)
            overlap = (obstacle_cutoff - dist).clamp(min=0.0)
            if coupled_mask_t is not None:
                overlap = overlap * coupled_mask_t
            direction = diff / dist.unsqueeze(-1)
            force = (0.5 * step_scale) * overlap.unsqueeze(-1) * direction
            delta[lo1:hi1] += torch.sum(force, dim=1)
            delta[lo2:hi2] -= torch.sum(force, dim=0)

        # 3. Fixed peptide-bond tethers
        if tether_idx_t is not None and tether_pts_t is not None:
            pts = x0_hat[tether_idx_t]
            diff = tether_pts_t - pts
            dist = torch.sqrt(torch.sum(diff * diff, dim=-1, keepdim=True) + 1e-8)
            err = dist - 1.33
            active = (err.abs() > 0.12).to(pts.dtype)
            pull = active * err * (diff / dist)
            delta.index_add_(0, tether_idx_t, (0.5 * step_scale) * pull)

        # 4. Coupled peptide-bond tethers between adjacent resampled residues
        for c_node, ca1_t, n_node, ca2_t in coupled_peptides:
            p_c = x0_hat[c_node] + ca1_t
            p_n = x0_hat[n_node] + ca2_t
            diff = p_n - p_c
            dist = torch.sqrt(torch.sum(diff * diff) + 1e-8)
            err = dist - 1.33
            active = (err.abs() > 0.10).to(delta.dtype)
            u = diff / dist
            nudge = (0.5 * step_scale * active * err) * u
            delta[c_node] += nudge
            delta[n_node] -= nudge

        norms = torch.sqrt(torch.sum(delta * delta, dim=-1, keepdim=True) + 1e-12)
        clamp_ratio = (max_step_norm / norms).clamp(max=1.0)
        return xw_next + (delta * clamp_ratio) * mask

    return _guidance


def _find_refinement_peptide_errors(
    system: System,
    *,
    residue_indexes: Sequence[int] | None = None,
) -> list[tuple[int, int, str]]:
    """Use a 0.005 A PDB-rounding margin for mutable peptide bonds, canonical bounds for fixed ones."""
    candidates = find_peptide_geometry_errors(
        system,
        residue_indexes=residue_indexes,
        min_cn=1.155,
        max_cn=1.545,
    )
    if not candidates:
        return []
    canonical: set[tuple[int, int]] | None = None
    out: list[tuple[int, int, str]] = []
    for p_i, n_i, reason in candidates:
        if system.heavy_mask[p_i] or system.heavy_mask[n_i]:
            out.append((p_i, n_i, reason))
        else:
            if canonical is None:
                canonical = {
                    (a, b)
                    for a, b, _ in find_peptide_geometry_errors(
                        system, residue_indexes=residue_indexes
                    )
                }
            if (p_i, n_i) in canonical:
                out.append((p_i, n_i, reason))
    return out


def run_refinement(
    system: System,
    *,
    config: RefinementConfig,
    fix_model: Diffuser,
    fix_cutoff: float,
    device: torch.device,
    batch_size: int,
    max_edges: int | None,
    precision: str,
    generator: torch.Generator | None,
    ca_tree: cKDTree | None,
    skip_add_hydrogen: bool,
    keep_intermediate: bool,
    output_path: Path | None,
    write_intermediate: Callable[[System, str], None] | None,
    denoise_fn: Callable[..., NDArray[np.float32]],
    logger: logging.Logger,
    on_iteration: RefinementCallback | None = None,
) -> tuple[int, bool, QualityReport]:
    """Run incremental iterative structure refinement on ``system`` in place.

    Returns ``(iterations_run, converged, final_quality_report)``.
    """
    num_residues = len(system)
    if num_residues == 0:
        return 0, True, QualityReport()

    hydrogens_active = not (
        skip_add_hydrogen or bool(np.isnan(system.hydrogen_coordinates).all())
    )
    max_iters = config.max_iterations
    check_clashes = config.check_clashes
    check_hetatm = config.check_hetatm
    check_peptide = config.check_peptide_geometry

    if ca_tree is None:
        ca = np.ascontiguousarray(system.heavy_coordinates[:, _CA_SLOT, :], dtype=np.float32)
        ca_tree = cKDTree(ca) if np.isfinite(ca).all() else None

    ring_residue_idxs = find_residues_with_rings(system)
    logger.info(f"Number of residues with rings: {len(ring_residue_idxs)}")

    num_chiral_centers = calculate_num_chiral_centers(system)
    logger.info(f"Number of chiral centers: {num_chiral_centers}")

    num_peptide_bonds = calculate_num_peptide_bonds(system)

    hetatm_tree = build_hetatm_tree(system) if (check_clashes and check_hetatm) else None
    unfixable_ca_clashes = (
        find_unfixable_ca_clashes(
            system, ca_tree=ca_tree, hetatm_tree=hetatm_tree, check_hetatm=check_hetatm
        )
        if check_clashes
        else set()
    )
    if unfixable_ca_clashes:
        logger.warning(
            f"Detected {len(unfixable_ca_clashes)} unfixable CA clash(es); "
            "excluding them from resampling to prevent stagnation."
        )

    ring_neighbor_list = build_ring_neighbor_list(system, ring_residue_idxs, ca_tree=ca_tree)
    ring_descriptors = initialize_ring_descriptors(system, ring_residue_idxs)
    ring_reverse_index = build_ring_reverse_index(num_residues, ring_descriptors, ring_neighbor_list)

    fix_mask = np.zeros(num_residues, dtype=bool)
    iterations = 0
    converged = True

    def _iter_suffix(it: int) -> str:
        width = max(1, len(str(max(1, max_iters))))
        return f"#3-FIX-STRUCTURE-ITERATION-{it:0{width}d}"

    if keep_intermediate and output_path is not None and write_intermediate is not None:
        write_intermediate(system, _iter_suffix(0))

    disulfides = detect_disulfide_bonds(system)
    ss_set = set(disulfides)
    penetrations: list[tuple[int, int]] = []
    incorrect_chiral_centers: list[tuple[int, str]] = []
    clashes: list[tuple[int, int]] = []
    peptide_errors: list[tuple[int, int, str]] = []
    masked_bad_indexes: list[int] = []
    dirty_indexes: list[int] = []

    # Anti-starvation tracker: count consecutive iterations each residue fails
    stagnant_counts: dict[int, int] = {}
    stagnation_threshold = 20

    while True:
        if iterations == 0:
            penetrations = find_penetrations(
                system,
                ring_descriptors,
                ring_neighbor_list,
                disulfide_bonds=disulfides,
                return_all=True,
            )
            incorrect_chiral_centers, num_chiral_bad = find_incorrect_chiral_centers(system)
            if check_clashes:
                raw_clashes = find_clashes(
                    system,
                    check_hetatm=check_hetatm,
                    hetatm_tree=hetatm_tree,
                    ca_tree=ca_tree,
                    disulfide_pairs=ss_set,
                )
                clashes = [c for c in raw_clashes if c not in unfixable_ca_clashes]
            if check_peptide:
                peptide_errors = _find_refinement_peptide_errors(system)
        else:
            disulfides = detect_disulfide_bonds(system)
            ss_set = set(disulfides)
            penetrations = update_penetrations(
                system,
                ring_descriptors,
                ring_neighbor_list,
                penetrations,
                dirty_indexes,
                reverse_index=ring_reverse_index,
                disulfide_bonds=disulfides,
                return_all=True,
            )
            dirty_chiral_set = set(masked_bad_indexes)
            kept_chiral = [
                item for item in incorrect_chiral_centers if item[0] not in dirty_chiral_set
            ]
            rechecked_chiral, _ = find_incorrect_chiral_centers(
                system, residue_indexes=masked_bad_indexes
            )
            incorrect_chiral_centers = sorted(
                kept_chiral + rechecked_chiral, key=lambda item: (item[0], item[1])
            )
            num_chiral_bad = len(incorrect_chiral_centers)

            if check_clashes:
                raw_clashes = update_clashes(
                    system,
                    None,
                    clashes,
                    dirty_indexes,
                    check_hetatm=check_hetatm,
                    hetatm_tree=hetatm_tree,
                    ca_tree=ca_tree,
                    disulfide_pairs=ss_set,
                )
                clashes = [c for c in raw_clashes if c not in unfixable_ca_clashes]

            if check_peptide:
                dirty_pep_set = set(dirty_indexes)
                kept_pep = [
                    e for e in peptide_errors if e[0] not in dirty_pep_set and e[1] not in dirty_pep_set
                ]
                rechecked_pep = _find_refinement_peptide_errors(
                    system, residue_indexes=dirty_indexes
                )
                peptide_errors = sorted(set(kept_pep + rechecked_pep), key=lambda e: (e[0], e[1]))

        # Populate fix_mask
        for p0, p1 in penetrations:
            fix_mask[ring_descriptors[p0].residue_index] = True
            if p1 >= 0:
                fix_mask[p1] = True
        for idx, _ in incorrect_chiral_centers:
            fix_mask[idx] = True
        for idx0, idx1 in clashes:
            if idx0 >= 0:
                fix_mask[idx0] = True
            if idx1 >= 0:
                fix_mask[idx1] = True
        for p_i, n_i, _ in peptide_errors:
            fix_mask[p_i] = True
            fix_mask[n_i] = True

        # Detailed logging at DEBUG/INFO
        for idx1, idx2 in penetrations:
            res_idx1 = ring_descriptors[idx1].residue_index
            seq1 = RESIDUE_TYPE_DECODER[int(system.residue_types[res_idx1])]
            seq2 = RESIDUE_TYPE_DECODER[int(system.residue_types[idx2])]
            logger.debug(f"Penetration found between {seq1}:{res_idx1} and {seq2}:{idx2}")
        for idx, center in incorrect_chiral_centers:
            seq = RESIDUE_TYPE_DECODER[int(system.residue_types[idx])]
            logger.debug(f"Incorrect chirality in {seq}:{idx}:{center}")
        for idx0, idx1 in clashes:
            seq0 = RESIDUE_TYPE_DECODER[int(system.residue_types[idx0])]
            if idx1 < 0:
                logger.debug(f"Clash between {seq0}:{idx0} and HETATM")
            else:
                seq1 = RESIDUE_TYPE_DECODER[int(system.residue_types[idx1])]
                logger.debug(f"Clash between {seq0}:{idx0} and {seq1}:{idx1}")
        for p_i, n_i, reason in peptide_errors:
            seq0 = RESIDUE_TYPE_DECODER[int(system.residue_types[p_i])]
            seq1 = RESIDUE_TYPE_DECODER[int(system.residue_types[n_i])]
            logger.debug(f"Peptide geometry error between {seq0}:{p_i} and {seq1}:{n_i} ({reason})")

        bad_ring_count = len({ring_descriptors[item[0]].residue_index for item in penetrations})
        bad_clash_res = len({idx for pair in clashes for idx in pair if idx >= 0})
        ring_score = (bad_ring_count / len(ring_residue_idxs) * 100.0) if ring_residue_idxs else 0.0
        clash_score = (bad_clash_res / num_residues * 100.0) if num_residues > 0 else 0.0
        chirality_score = (num_chiral_bad / num_chiral_centers * 100.0) if num_chiral_centers > 0 else 0.0
        peptide_score = (len(peptide_errors) / num_peptide_bonds * 100.0) if num_peptide_bonds > 0 else 0.0

        line = f"Iteration: {iterations:6} | Ring: {ring_score:5.2f}%"
        if check_clashes:
            line += f" | Clash: {clash_score:5.2f}%"
        line += f" | Chiral: {chirality_score:5.2f}%"
        if check_peptide:
            line += f" | Peptide: {peptide_score:5.2f}%"
        line += f" | Bad rings: {bad_ring_count} | Bad res: {bad_clash_res} | Bad chiral: {num_chiral_bad}"
        if check_peptide:
            line += f" | Bad pep: {len(peptide_errors)}"
        logger.info(line)

        if on_iteration is not None:
            on_iteration(
                {
                    "iteration": iterations,
                    "ring_score": ring_score,
                    "clash_score": clash_score,
                    "chirality_score": chirality_score,
                    "peptide_score": peptide_score,
                    "bad_rings": bad_ring_count,
                    "bad_clashes": len(clashes),
                    "bad_chiral": num_chiral_bad,
                    "bad_peptide": len(peptide_errors),
                }
            )

        bad_indexes = np.flatnonzero(fix_mask).tolist()

        if len(bad_indexes) == 0:
            logger.info("Fixing structure artifacts finished")
            converged = True
            break

        if iterations >= max_iters:
            converged = False
            unresolved = [
                f"{cnt} {name}"
                for name, cnt in (
                    ("clashes", len(clashes) if check_clashes else 0),
                    ("ring penetrations", len(penetrations)),
                    ("chirality errors", num_chiral_bad),
                    ("peptide errors", len(peptide_errors) if check_peptide else 0),
                )
                if cnt > 0
            ]
            summary_txt = ", ".join(unresolved) if unresolved else "artifacts"
            logger.warning(
                f"Maximum refinement iterations ({max_iters}) reached with unresolved: {summary_txt}"
            )
            break

        # Update stagnation counters and avoid starving unmasked residues
        bad_set = set(bad_indexes)
        stagnant_counts = {idx: stagnant_counts.get(idx, 0) + 1 for idx in bad_set}

        masked_bad_indexes = [idx for idx in bad_indexes if system.heavy_mask[idx]]
        unmasked_bad_indexes = [idx for idx in bad_indexes if not system.heavy_mask[idx]]

        if len(masked_bad_indexes) == 0:
            masked_bad_indexes = unmasked_bad_indexes
            system.heavy_mask[masked_bad_indexes] = True
            for idx in masked_bad_indexes:
                seq = RESIDUE_TYPE_DECODER[int(system.residue_types[idx])]
                logger.info(f"Regenerating existing residue {seq}:{idx}")
        elif unmasked_bad_indexes:
            # Local per-residue / per-artifact anti-starvation
            unary_bad: set[int] = set()
            binary_partners: dict[int, set[int]] = {}
            for idx0, idx1 in clashes:
                if idx0 >= 0 and idx1 >= 0:
                    if idx0 == idx1:
                        unary_bad.add(idx0)
                    else:
                        binary_partners.setdefault(idx0, set()).add(idx1)
                        binary_partners.setdefault(idx1, set()).add(idx0)
                elif idx0 >= 0:
                    unary_bad.add(idx0)
            for p0, p1 in penetrations:
                r0 = ring_descriptors[p0].residue_index
                if p1 < 0 or p1 == r0:
                    unary_bad.add(r0)
                else:
                    binary_partners.setdefault(r0, set()).add(p1)
                    binary_partners.setdefault(p1, set()).add(r0)
            for p_i, n_i, _ in peptide_errors:
                if p_i == n_i:
                    unary_bad.add(p_i)
                else:
                    binary_partners.setdefault(p_i, set()).add(n_i)
                    binary_partners.setdefault(n_i, set()).add(p_i)
            for idx, _ in incorrect_chiral_centers:
                unary_bad.add(idx)

            masked_bad_set = set(masked_bad_indexes)
            binary_u_threshold = max(2, stagnation_threshold // 2)
            to_unmask = [
                u
                for u in unmasked_bad_indexes
                if (
                    u in unary_bad
                    and stagnant_counts.get(u, 0) >= stagnation_threshold
                )
                or (
                    stagnant_counts.get(u, 0) >= binary_u_threshold
                    and any(
                        m in masked_bad_set and stagnant_counts.get(m, 0) >= stagnation_threshold
                        for m in binary_partners.get(u, ())
                    )
                )
            ]
            if to_unmask:
                system.heavy_mask[to_unmask] = True
                for idx in to_unmask:
                    seq = RESIDUE_TYPE_DECODER[int(system.residue_types[idx])]
                    logger.info(f"Regenerating existing residue {seq}:{idx} (anti-starvation)")
                masked_bad_indexes = sorted(masked_bad_set | set(to_unmask))

        logger.info(f"Regenerating {len(masked_bad_indexes)} residues")

        try:
            new_dataset = ProteinDataset(
                system,
                fix_cutoff,
                indexes=masked_bad_indexes,
                noise=True,
                tree=ca_tree,
                generator=generator,
            )
        except ValueError as exc:
            logger.error(str(exc))
            raise InputFileError(str(exc)) from exc

        resampled_set = set(masked_bad_indexes)
        guidance_factory = None
        if config.guided and config.guidance_strength > 0.0:
            guidance_start_step = max(1, fix_model.num_timesteps // 2)

            def _make_guidance(
                batch_res: Sequence[int],
                batch_item: GraphDataloaderItem,
                _rset: set[int] = resampled_set,
                _start_step: int = guidance_start_step,
            ) -> GuidanceFn | None:
                return build_guidance_fn(
                    system,
                    batch_res,
                    batch_item,
                    all_resampled_set=_rset,
                    ca_tree=ca_tree,
                    hetatm_tree=hetatm_tree,
                    device=device,
                    strength=config.guidance_strength,
                    start_step=_start_step,
                )

            guidance_factory = _make_guidance

        new_coordinates = denoise_fn(
            new_dataset,
            model=fix_model,
            guidance_factory=guidance_factory,
        )
        new_coordinates += system.heavy_coordinates[masked_bad_indexes, 1:2, :]
        system.heavy_coordinates[masked_bad_indexes] = new_coordinates

        # Always keep C-terminal OXT up to date even when hydrogens are inactive
        place_oxt_atoms(system, residue_indexes=masked_bad_indexes)

        if hydrogens_active:
            updated_h_residues = update_hydrogen_coordinates(
                system, residue_indexes=masked_bad_indexes, place_oxt=False
            )
            dirty_indexes = sorted(set(masked_bad_indexes) | set(updated_h_residues))
        else:
            dirty_indexes = sorted(resampled_set)

        update_ring_descriptors(system, ring_descriptors, residue_indexes=masked_bad_indexes)

        fix_mask.fill(False)
        iterations += 1

        if keep_intermediate and output_path is not None and write_intermediate is not None:
            write_intermediate(system, _iter_suffix(iterations))

    report = QualityReport(
        num_residues=num_residues,
        num_chains=system.num_chains,
        num_heavy_atoms=system.num_heavy_atoms,
        num_hydrogen_atoms=system.num_hydrogen_atoms,
        num_hetatm_records=len(system.hetatm_records) if system.hetatm_records else 0,
        num_disulfide_bonds=len(disulfides),
        num_ring_penetrations=len(penetrations),
        num_clashes=len(clashes),
        num_unfixable_ca_clashes=len(unfixable_ca_clashes),
        num_chirality_errors=len(incorrect_chiral_centers),
        num_peptide_errors=len(peptide_errors),
        ring_score_pct=round(ring_score, 3),
        clash_score_pct=round(clash_score, 3),
        chirality_score_pct=round(chirality_score, 3),
        peptide_score_pct=round(peptide_score, 3),
        disulfide_bonds=disulfides,
        penetrations=[(ring_descriptors[p[0]].residue_index, p[1]) for p in penetrations],
        clashes=clashes,
        unfixable_ca_clashes=sorted(unfixable_ca_clashes),
        chirality_errors=incorrect_chiral_centers,
        peptide_errors=peptide_errors,
    )

    if config.strict and not converged:
        raise RefinementError(
            f"Refinement reached max_iterations={max_iters} with {report.total_artifacts} "
            f"unresolved artifact(s) (clashes={report.num_clashes}, "
            f"penetrations={report.num_ring_penetrations}, "
            f"chirality={report.num_chirality_errors}, peptide={report.num_peptide_errors})."
        )

    return iterations, converged, report


__all__ = [
    "BackmapReport",
    "QualityReport",
    "build_guidance_fn",
    "check_quality",
    "run_refinement",
]
