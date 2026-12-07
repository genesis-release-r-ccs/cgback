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
    _build_cap_hetatm_exclusions,
    _hetatm_orig_indices,
    _per_residue_max_ca_radius,
    build_hetatm_tree,
    find_clashes,
    find_unfixable_ca_clashes,
    find_unfixable_ca_hetatm_pairs,
    update_clashes,
    update_residue_max_ca_radius,
)
from cgback.config import RefinementConfig
from cgback.dataloader import GraphDataloaderItem
from cgback.dataset import ProteinDataset
from cgback.diffuser import Diffuser, GuidanceFn
from cgback.exceptions import InputFileError, RefinementError
from cgback.hydrogen import (
    calculate_num_chiral_centers,
    calculate_num_peptide_bonds,
    calculate_u12,
    find_bond_length_errors,
    find_incorrect_chiral_centers,
    find_peptide_geometry_errors,
    find_unfixable_peptide_bonds,
    place_oxt_atoms,
    update_hydrogen_coordinates,
)
from cgback.penetration import (
    _compute_peptide_linked_mask,
    build_ring_descs_by_res,
    build_ring_neighbor_list,
    build_ring_reverse_index,
    compute_residue_aabbs,
    find_dirty_penetrations,
    find_penetrations,
    find_residues_with_rings,
    initialize_ring_descriptors,
    update_penetrations,
    update_residue_aabbs,
    update_ring_descriptors,
)
from cgback.system import System
from cgback.topology import (
    BACKBONE_ATOM_TYPE_ENCODER,
    CROSS_PEPTIDE_HH,
    ELEMENT_XH_BOND_LENGTHS,
    HEAVY_ATOM_TYPE_ENCODER,
    HYDROGEN_ATOM_TYPE_ENCODER,
    LOC_TYPE_ENCODER,
    RESIDUE_TYPE_DECODER,
    RESIDUE_TYPE_ENCODER,
    TerminalCaps,
    detect_disulfide_bonds,
    detect_terminal_caps,
)

_CA_SLOT = BACKBONE_ATOM_TYPE_ENCODER["CA"]
_N_SLOT = BACKBONE_ATOM_TYPE_ENCODER["N"]
_C_SLOT = BACKBONE_ATOM_TYPE_ENCODER["C"]
_CB_SLOT = HEAVY_ATOM_TYPE_ENCODER["CYS"]["CB"]
_SG_SLOT = HEAVY_ATOM_TYPE_ENCODER["CYS"]["SG"]
_SG_LOC = _SG_SLOT - 2  # Local target layout: 0=N, 1=C, 2=O, 3=CB, 4=SG
_CYS_TYPE = RESIDUE_TYPE_ENCODER["CYS"]
_CYS_HG_SLOT = HYDROGEN_ATOM_TYPE_ENCODER["CYS"]["HG"]
_D_SH = ELEMENT_XH_BOND_LENGTHS["S"]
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
    num_bond_errors: int = 0
    ring_score_pct: float = 0.0
    clash_score_pct: float = 0.0
    chirality_score_pct: float = 0.0
    peptide_score_pct: float = 0.0
    bond_score_pct: float = 0.0
    disulfide_bonds: list[tuple[int, int]] = field(default_factory=list)
    penetrations: list[tuple[int, int]] = field(default_factory=list)
    clashes: list[tuple[int, int]] = field(default_factory=list)
    unfixable_ca_clashes: list[tuple[int, int]] = field(default_factory=list)
    chirality_errors: list[tuple[int, str]] = field(default_factory=list)
    peptide_errors: list[tuple[int, int, str]] = field(default_factory=list)
    bond_errors: list[tuple[int, str]] = field(default_factory=list)

    @property
    def total_artifacts(self) -> int:
        return (
            self.num_ring_penetrations
            + self.num_clashes
            + self.num_chirality_errors
            + self.num_peptide_errors
            + self.num_bond_errors
        )

    @property
    def is_clean(self) -> bool:
        return self.total_artifacts == 0 and self.num_unfixable_ca_clashes == 0

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["total_artifacts"] = self.total_artifacts
        d["is_clean"] = self.is_clean
        return d

    def write_json(self, path: str | Path) -> Path:
        out = Path(path)
        out.write_text(
            json.dumps(self.to_dict(), indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        return out


@dataclass
class BackmapReport:
    model: str = "M"
    fix_model: str = "M"
    device: str = "cpu"
    precision: str = "fp32"
    seed: int | None = 42
    warm_start_step_used: int | None = None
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
        out.write_text(
            json.dumps(self.to_dict(), indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        return out


def check_quality(
    system: System,
    *,
    check_clashes: bool = True,
    check_hetatm: bool = True,
    check_peptide_geometry: bool = True,
    check_bond_lengths: bool = True,
    ca_tree: cKDTree | None = None,
    terminal_caps: TerminalCaps | None = None,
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
    caps = terminal_caps if terminal_caps is not None else detect_terminal_caps(system)

    ring_res = find_residues_with_rings(system)
    ring_nbrs = build_ring_neighbor_list(system, ring_res, ca_tree=ca_tree)
    ring_descs = initialize_ring_descriptors(system, ring_res)
    penetrations = find_penetrations(
        system, ring_descs, ring_nbrs, disulfide_bonds=disulfides, return_all=True
    )

    chiral_errs, num_chiral_bad = find_incorrect_chiral_centers(system)
    num_chiral_total = calculate_num_chiral_centers(system)

    het_tree = build_hetatm_tree(system) if check_hetatm else None
    unfixable_het_pairs = (
        find_unfixable_ca_hetatm_pairs(
            system, ca_tree=ca_tree, hetatm_tree=het_tree, terminal_caps=caps
        )
        if (check_clashes and check_hetatm)
        else set()
    )
    unfixable_set = (
        find_unfixable_ca_clashes(
            system,
            ca_tree=ca_tree,
            hetatm_tree=het_tree,
            check_hetatm=check_hetatm,
            terminal_caps=caps,
        )
        if check_clashes
        else set()
    )
    unfixable_ca_ca = {c for c in unfixable_set if c[1] >= 0}
    all_clashes = (
        find_clashes(
            system,
            check_hetatm=check_hetatm,
            hetatm_tree=het_tree,
            ca_tree=ca_tree,
            disulfide_pairs=ss_set,
            excluded_hetatm_pairs=unfixable_het_pairs,
            terminal_caps=caps,
        )
        if check_clashes
        else []
    )
    fixable_clashes = [c for c in all_clashes if c not in unfixable_ca_ca]

    peptide_errs = (
        find_peptide_geometry_errors(system) if check_peptide_geometry else []
    )
    num_peptide_bonds = calculate_num_peptide_bonds(system)

    bond_errs = find_bond_length_errors(system) if check_bond_lengths else []

    bad_rings = len({ring_descs[p[0]].residue_index for p in penetrations})
    bad_clash_res = len({idx for pair in fixable_clashes for idx in pair if idx >= 0})
    bad_bond_res = len({r_idx for r_idx, _ in bond_errs})

    ring_score = (bad_rings / len(ring_res) * 100.0) if ring_res else 0.0
    clash_score = (bad_clash_res / n * 100.0) if n > 0 else 0.0
    chiral_score = (num_chiral_bad / num_chiral_total * 100.0) if num_chiral_total > 0 else 0.0
    peptide_score = (
        (len(peptide_errs) / num_peptide_bonds * 100.0) if num_peptide_bonds > 0 else 0.0
    )
    bond_score = (bad_bond_res / n * 100.0) if n > 0 else 0.0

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
        num_bond_errors=len(bond_errs),
        ring_score_pct=round(ring_score, 3),
        clash_score_pct=round(clash_score, 3),
        chirality_score_pct=round(chiral_score, 3),
        peptide_score_pct=round(peptide_score, 3),
        bond_score_pct=round(bond_score, 3),
        disulfide_bonds=disulfides,
        penetrations=[(ring_descs[p[0]].residue_index, p[1]) for p in penetrations],
        clashes=fixable_clashes,
        unfixable_ca_clashes=sorted(unfixable_set),
        chirality_errors=chiral_errs,
        peptide_errors=peptide_errs,
        bond_errors=bond_errs,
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
    obstacle_cutoff: float = 2.5,
    max_step_norm: float = 0.35,
    terminal_caps: TerminalCaps | None = None,
    disulfide_pairs: set[tuple[int, int]] | None = None,
    excl_heavy_cap: dict[int, dict[int, set[int]]] | None = None,
    orig_het_map: NDArray[np.intp] | None = None,
    min_step: int = 2,
    fixed_pep_tol: float = 0.12,
    coupled_pep_tol: float = 0.10,
    pep_boost: float = 1.0,
    num_copies: int = 1,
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

    # When sampling K identical-topology candidate copies in one batch, build guidance once
    # for the first copy (M items) and replicate index offsets across the K independent copies.
    eff_copies = 1
    if num_copies > 1 and len(batch_res_indices) % num_copies == 0:
        single_len = len(batch_res_indices) // num_copies
        if single_len > 0:
            eff_copies = num_copies
            single_res_indices: Sequence[int] = batch_res_indices[:single_len]
            single_num_h = num_h_list[:single_len]
            single_num_u = num_u_list[:single_len]
        else:
            single_res_indices = batch_res_indices
            single_num_h = num_h_list
            single_num_u = num_u_list
    else:
        single_res_indices = batch_res_indices
        single_num_h = num_h_list
        single_num_u = num_u_list

    batch_res_set = set(single_res_indices)
    ss_set = (
        disulfide_pairs
        if disulfide_pairs is not None
        else set(detect_disulfide_bonds(system))
    )
    caps = terminal_caps if terminal_caps is not None else detect_terminal_caps(system)
    if excl_heavy_cap is None:
        excl_heavy_cap, _ = _build_cap_hetatm_exclusions(system, terminal_caps=caps)
    if orig_het_map is None:
        orig_het_map = (
            _hetatm_orig_indices(system, len(hetatm_tree[1]))
            if hetatm_tree is not None
            else np.empty(0, dtype=np.intp)
        )

    heavy_all = system.heavy_coordinates
    ca_all = heavy_all[:, _CA_SLOT]
    valid_ca_indices: NDArray[np.intp] | None = None
    if ca_tree is None:
        valid_ca_mask = np.isfinite(ca_all).all(axis=1)
        valid_ca_indices = np.flatnonzero(valid_ca_mask)
        if len(valid_ca_indices) > 0:
            ca_tree = cKDTree(np.ascontiguousarray(ca_all[valid_ca_mask], dtype=np.float32))

    # Batch cKDTree queries once instead of per-residue Python queries
    single_res_arr = np.asarray(single_res_indices, dtype=np.intp)
    single_cas = ca_all[single_res_arr]
    single_ca_fin: NDArray[np.bool_] = np.asarray(np.isfinite(single_cas).all(axis=-1), dtype=bool)
    fin_positions = np.flatnonzero(single_ca_fin)
    nbrs_9_by_pos: dict[int, list[int]] = {}
    nbrs_13_by_pos: dict[int, list[int]] = {}
    if ca_tree is not None and len(fin_positions) > 0:
        fin_cas = single_cas[fin_positions]
        q9 = ca_tree.query_ball_point(fin_cas, r=9.0)
        for pos, nbrs in zip(fin_positions.tolist(), q9, strict=True):
            nbrs_9_by_pos[pos] = nbrs
        if len(single_res_indices) >= 2:
            q13 = ca_tree.query_ball_point(fin_cas, r=13.0)
            for pos, nbrs in zip(fin_positions.tolist(), q13, strict=True):
                nbrs_13_by_pos[pos] = nbrs

    het_nbrs_by_pos: dict[int, list[int]] = {}
    if hetatm_tree is not None and len(fin_positions) > 0:
        htree, _ = hetatm_tree
        qh = htree.query_ball_point(single_cas[fin_positions], r=9.0)
        for pos, hcands in zip(fin_positions.tolist(), qh, strict=True):
            if hcands:
                het_nbrs_by_pos[pos] = hcands

    # Cache valid heavy atom slot arrays per visited fixed neighbor
    valid_slots_cache: dict[int, NDArray[np.intp]] = {}

    # Flat obstacle arrays storing unique obstacle points + index mapping (8x less copy/H2D)
    obs_tgt_idx_parts: list[NDArray[np.int64]] = []
    obs_pt_idx_parts: list[NDArray[np.int64]] = []
    obs_cloud_parts: list[NDArray[np.float32]] = []
    obs_cloud_cursor = 0

    tether_node_idxs: list[int] = []
    tether_anchor_pts: list[NDArray[np.float32]] = []

    # Track spans & world CA centers for intra-batch coupled repulsion + peptide tethering
    res_spans_np: dict[int, tuple[int, int, NDArray[np.float32]]] = {}

    offset = 0
    for pos, (res_idx, n_h, n_u) in enumerate(
        zip(single_res_indices, single_num_h, single_num_u, strict=True)
    ):
        ca_center = single_cas[pos]
        res_spans_np[res_idx] = (offset, offset + n_h, ca_center)
        ca_is_finite = bool(single_ca_fin[pos])
        target_slots = (0, 2, 3, *range(5, 5 + max(0, n_h - 3)))[:n_h]

        if ca_is_finite and n_h > 0:
            local_unmasked_pts: list[NDArray[np.float32]] = []
            local_masked_pts: list[NDArray[np.float32]] = []
            local_masked_excl: list[NDArray[np.bool_]] = []

            nbrs = nbrs_9_by_pos.get(pos)
            if nbrs:
                res_chain = system.chain_ids[res_idx]
                res_loc = int(system.loc_types[res_idx])
                for nb in nbrs:
                    nb_i = int(valid_ca_indices[nb]) if valid_ca_indices is not None else int(nb)
                    if nb_i == res_idx:
                        continue
                    nb_heavy = heavy_all[nb_i]
                    if nb_i in all_resampled_set:
                        if not np.isfinite(nb_heavy[_CA_SLOT]).all():
                            continue
                        obs_slots_arr: NDArray[np.intp] | None = None
                        obs_pts = nb_heavy[_CA_SLOT : _CA_SLOT + 1] - ca_center
                        n_obs = 1
                    else:
                        vslots = valid_slots_cache.get(nb_i)
                        if vslots is None:
                            vslots = np.flatnonzero(np.isfinite(nb_heavy).all(axis=-1))
                            valid_slots_cache[nb_i] = vslots
                        if len(vslots) == 0:
                            continue
                        obs_slots_arr = vslots
                        obs_pts = nb_heavy[vslots] - ca_center
                        n_obs = len(vslots)

                    is_prev = (
                        nb_i == res_idx - 1
                        and system.chain_ids[nb_i] == res_chain
                        and (int(system.loc_types[nb_i]) & _CTER_FLAG) == 0
                        and (res_loc & _NTER_FLAG) == 0
                    )
                    is_next = (
                        nb_i == res_idx + 1
                        and res_chain == system.chain_ids[nb_i]
                        and (res_loc & _CTER_FLAG) == 0
                        and (int(system.loc_types[nb_i]) & _NTER_FLAG) == 0
                    )
                    ss_pair = (res_idx, nb_i) if res_idx < nb_i else (nb_i, res_idx)
                    is_ss = bool(ss_set) and (ss_pair in ss_set)

                    if not (is_prev or is_next or is_ss):
                        local_unmasked_pts.append(obs_pts)
                    else:
                        obs_slots_list = (
                            [_CA_SLOT] if obs_slots_arr is None else obs_slots_arr.tolist()
                        )
                        excl = np.zeros((n_h, n_obs), dtype=bool)
                        if is_prev:
                            rt_curr = int(system.residue_types[res_idx])
                            excl |= CROSS_PEPTIDE_HH[rt_curr][np.ix_(obs_slots_list, target_slots)].T
                        elif is_next:
                            rt_next = int(system.residue_types[nb_i])
                            excl |= CROSS_PEPTIDE_HH[rt_next][np.ix_(target_slots, obs_slots_list)]
                        if is_ss and _SG_SLOT in target_slots and _SG_SLOT in obs_slots_list:
                            excl[target_slots.index(_SG_SLOT), obs_slots_list.index(_SG_SLOT)] = True
                        local_masked_pts.append(obs_pts)
                        local_masked_excl.append(~excl)

            # Collect nearby HETATM obstacle atoms within 9 A of CA
            hcands = het_nbrs_by_pos.get(pos)
            if hcands and hetatm_tree is not None:
                _, hdata = hetatm_tree
                res_excl_slots = excl_heavy_cap.get(res_idx)
                if res_excl_slots:
                    hmask = np.ones((n_h, len(hcands)), dtype=bool)
                    for col_pos, c_idx in enumerate(hcands):
                        orig_h = int(orig_het_map[c_idx])
                        slots = res_excl_slots.get(orig_h)
                        if slots:
                            for t_pos, t_slot in enumerate(target_slots):
                                if t_slot in slots:
                                    hmask[t_pos, col_pos] = False
                    local_masked_pts.append(hdata[hcands] - ca_center)
                    local_masked_excl.append(hmask)
                else:
                    local_unmasked_pts.append(hdata[hcands] - ca_center)

            if local_unmasked_pts:
                u_cloud = np.concatenate(local_unmasked_pts, axis=0).astype(np.float32, copy=False)
                n_u_obs = len(u_cloud)
                obs_cloud_parts.append(u_cloud)
                obs_tgt_idx_parts.append(
                    np.repeat(np.arange(offset, offset + n_h, dtype=np.int64), n_u_obs)
                )
                obs_pt_idx_parts.append(
                    np.tile(
                        np.arange(obs_cloud_cursor, obs_cloud_cursor + n_u_obs, dtype=np.int64),
                        n_h,
                    )
                )
                obs_cloud_cursor += n_u_obs

            if local_masked_pts:
                m_cloud = np.concatenate(local_masked_pts, axis=0).astype(np.float32, copy=False)
                m_mask = np.concatenate(local_masked_excl, axis=1)
                t_rel, o_col = np.nonzero(m_mask)
                if len(t_rel) > 0:
                    obs_cloud_parts.append(m_cloud)
                    obs_tgt_idx_parts.append((t_rel + offset).astype(np.int64, copy=False))
                    obs_pt_idx_parts.append((o_col + obs_cloud_cursor).astype(np.int64, copy=False))
                    obs_cloud_cursor += len(m_cloud)

        # Fixed (or cross-batch) peptide-bond anchors: N is local node 0, C is local node 1
        if (
            ca_is_finite
            and res_idx > 0
            and (res_idx - 1) not in batch_res_set
            and system.chain_ids[res_idx - 1] == system.chain_ids[res_idx]
            and (int(system.loc_types[res_idx - 1]) & _CTER_FLAG) == 0
            and (int(system.loc_types[res_idx]) & _NTER_FLAG) == 0
        ):
            ca_prev = ca_all[res_idx - 1]
            c_prev = heavy_all[res_idx - 1, _C_SLOT]
            if (
                np.isfinite(ca_prev).all()
                and np.isfinite(c_prev).all()
                and float(np.sum((ca_center - ca_prev) ** 2)) <= 25.0
            ):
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
            ca_next = ca_all[res_idx + 1]
            n_next = heavy_all[res_idx + 1, _N_SLOT]
            if (
                np.isfinite(ca_next).all()
                and np.isfinite(n_next).all()
                and float(np.sum((ca_next - ca_center) ** 2)) <= 25.0
            ):
                tether_node_idxs.append(offset + 1)  # C atom
                tether_anchor_pts.append((n_next - ca_center).astype(np.float32))

        # Terminal cap peptide-bond anchors (N-ACE.C and C-NME.N toward 1.33 A)
        if (
            ca_is_finite
            and n_h >= 1
            and res_idx in caps.ace_c_idx
            and system.hetatm_records
        ):
            ace_rec = system.hetatm_records[caps.ace_c_idx[res_idx]]
            ace_c = np.array([ace_rec.x, ace_rec.y, ace_rec.z], dtype=np.float32)
            if np.isfinite(ace_c).all() and float(np.sum((ace_c - ca_center) ** 2)) <= 25.0:
                tether_node_idxs.append(offset)  # N atom
                tether_anchor_pts.append((ace_c - ca_center).astype(np.float32))

        if (
            ca_is_finite
            and n_h >= 2
            and res_idx in caps.nme_n_idx
            and system.hetatm_records
        ):
            nme_rec = system.hetatm_records[caps.nme_n_idx[res_idx]]
            nme_n = np.array([nme_rec.x, nme_rec.y, nme_rec.z], dtype=np.float32)
            if np.isfinite(nme_n).all() and float(np.sum((nme_n - ca_center) ** 2)) <= 25.0:
                tether_node_idxs.append(offset + 1)  # C atom
                tether_anchor_pts.append((nme_n - ca_center).astype(np.float32))

        offset += n_h + n_u

    single_node_stride = offset

    # Build vectorized coupled intra-batch pairs (within 13 A CA) for mutual repulsion + peptide tether
    cp_n1_parts: list[NDArray[np.int64]] = []
    cp_n2_parts: list[NDArray[np.int64]] = []
    cp_dca_parts: list[NDArray[np.float32]] = []
    cpep_c_idxs: list[int] = []
    cpep_n_idxs: list[int] = []
    cpep_dca_list: list[NDArray[np.float32]] = []

    if len(single_res_indices) >= 2 and nbrs_13_by_pos:
        seen_pairs: set[tuple[int, int]] = set()
        for pos, r1 in enumerate(single_res_indices):
            nbrs13 = nbrs_13_by_pos.get(pos)
            if not nbrs13:
                continue
            ca1 = single_cas[pos]
            for nb in nbrs13:
                r2 = int(valid_ca_indices[nb]) if valid_ca_indices is not None else int(nb)
                if r2 <= r1 or r2 not in batch_res_set:
                    continue
                if (r1, r2) in seen_pairs:
                    continue
                seen_pairs.add((r1, r2))
                lo1, hi1, ca1_np = res_spans_np[r1]
                lo2, hi2, ca2_np = res_spans_np[r2]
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
                if n1 > 0 and n2 > 0:
                    if not is_linked and not is_disulfide:
                        cp_n1_parts.append(np.repeat(np.arange(lo1, hi1, dtype=np.int64), n2))
                        cp_n2_parts.append(np.tile(np.arange(lo2, hi2, dtype=np.int64), n1))
                        dca12 = (ca1_np - ca2_np).astype(np.float32)
                        cp_dca_parts.append(np.broadcast_to(dca12, (n1 * n2, 3)).copy())
                    else:
                        cmask = np.ones((n1, n2), dtype=bool)
                        if is_linked:
                            if n1 > 1 and n2 > 0:
                                cmask[1, 0] = False  # C[r1] - N[r2] (1-2)
                            if n1 > 2 and n2 > 0:
                                cmask[2, 0] = False  # O[r1] - N[r2] (1-3)
                            if next_is_pro and n1 > 1 and n2 > 5:
                                cmask[1, 5] = False  # C[r1] - CD[PRO r2] (1-3)
                        if is_disulfide and n1 > _SG_LOC and n2 > _SG_LOC:
                            cmask[_SG_LOC, _SG_LOC] = False  # SG[r1] - SG[r2]
                        i_rel, j_rel = np.nonzero(cmask)
                        if len(i_rel) > 0:
                            cp_n1_parts.append((lo1 + i_rel).astype(np.int64, copy=False))
                            cp_n2_parts.append((lo2 + j_rel).astype(np.int64, copy=False))
                            dca12 = (ca1_np - ca2_np).astype(np.float32)
                            cp_dca_parts.append(np.broadcast_to(dca12, (len(i_rel), 3)).copy())
                if is_linked:
                    ca2 = ca_all[r2]
                    if np.isfinite(ca2).all() and float(np.sum((ca2 - ca1) ** 2)) <= 25.0:
                        cpep_c_idxs.append(lo1 + 1)
                        cpep_n_idxs.append(lo2)
                        cpep_dca_list.append((ca2 - ca1).astype(np.float32))

    if not obs_tgt_idx_parts and not tether_node_idxs and not cp_n1_parts and not cpep_c_idxs:
        return None

    non_blocking = device.type == "cuda"
    copy_offsets = (
        torch.arange(eff_copies, dtype=torch.int64, device=device) * single_node_stride
        if eff_copies > 1
        else None
    )

    def _tile_node_idx(t: Tensor) -> Tensor:
        if copy_offsets is None:
            return t
        return (t.unsqueeze(0) + copy_offsets.unsqueeze(1)).reshape(-1)

    obs_tgt_t = (
        _tile_node_idx(
            torch.from_numpy(np.concatenate(obs_tgt_idx_parts, axis=0)).to(
                device, non_blocking=non_blocking
            )
        )
        if obs_tgt_idx_parts
        else None
    )
    obs_pt_idx_t = (
        torch.from_numpy(np.concatenate(obs_pt_idx_parts, axis=0))
        .to(device, non_blocking=non_blocking)
        .repeat(eff_copies)
        if obs_pt_idx_parts
        else None
    )
    obs_cloud_t = (
        torch.from_numpy(np.concatenate(obs_cloud_parts, axis=0)).to(
            device, non_blocking=non_blocking
        )
        if obs_cloud_parts
        else None
    )
    cp_n1_t = (
        _tile_node_idx(
            torch.from_numpy(np.concatenate(cp_n1_parts, axis=0)).to(
                device, non_blocking=non_blocking
            )
        )
        if cp_n1_parts
        else None
    )
    cp_n2_t = (
        _tile_node_idx(
            torch.from_numpy(np.concatenate(cp_n2_parts, axis=0)).to(
                device, non_blocking=non_blocking
            )
        )
        if cp_n2_parts
        else None
    )
    cp_dca_t = (
        torch.from_numpy(np.concatenate(cp_dca_parts, axis=0))
        .to(device, non_blocking=non_blocking)
        .repeat(eff_copies, 1)
        if cp_dca_parts
        else None
    )
    tether_idx_t = (
        _tile_node_idx(torch.tensor(tether_node_idxs, dtype=torch.int64, device=device))
        if tether_node_idxs
        else None
    )
    tether_pts_t = (
        torch.from_numpy(np.stack(tether_anchor_pts, axis=0))
        .to(device, non_blocking=non_blocking)
        .repeat(eff_copies, 1)
        if tether_anchor_pts
        else None
    )
    cpep_c_t = (
        _tile_node_idx(torch.tensor(cpep_c_idxs, dtype=torch.int64, device=device))
        if cpep_c_idxs
        else None
    )
    cpep_n_t = (
        _tile_node_idx(torch.tensor(cpep_n_idxs, dtype=torch.int64, device=device))
        if cpep_n_idxs
        else None
    )
    cpep_dca_t = (
        torch.from_numpy(np.stack(cpep_dca_list, axis=0))
        .to(device, non_blocking=non_blocking)
        .repeat(eff_copies, 1)
        if cpep_dca_list
        else None
    )

    def _guidance(x0_hat: Tensor, xw_next: Tensor, step: int, mask: Tensor) -> Tensor:
        if step > start_step or step < min_step:
            return xw_next

        step_scale = strength * (step / float(start_step))
        delta = torch.zeros_like(xw_next)

        # 1. Repulsion from fixed neighboring heavy atoms, fixed CAs & HETATM obstacles
        if obs_tgt_t is not None and obs_cloud_t is not None and obs_pt_idx_t is not None:
            diff = x0_hat[obs_tgt_t] - obs_cloud_t[obs_pt_idx_t]
            dist = torch.sqrt(torch.sum(diff * diff, dim=-1) + 1e-8)
            overlap = (obstacle_cutoff - dist).clamp(min=0.0)
            force = (step_scale * overlap / dist).unsqueeze(-1) * diff
            delta.index_add_(0, obs_tgt_t, force)

        # 2. Coupled mutual repulsion between simultaneously resampled neighbors
        if cp_n1_t is not None and cp_n2_t is not None and cp_dca_t is not None:
            diff = x0_hat[cp_n1_t] - x0_hat[cp_n2_t] + cp_dca_t
            dist = torch.sqrt(torch.sum(diff * diff, dim=-1) + 1e-8)
            overlap = (obstacle_cutoff - dist).clamp(min=0.0)
            force = ((0.5 * step_scale) * overlap / dist).unsqueeze(-1) * diff
            delta.index_add_(0, cp_n1_t, force)
            delta.index_add_(0, cp_n2_t, -force)

        # 3. Fixed peptide-bond tethers
        if tether_idx_t is not None and tether_pts_t is not None:
            pts = x0_hat[tether_idx_t]
            diff = tether_pts_t - pts
            dist = torch.sqrt(torch.sum(diff * diff, dim=-1, keepdim=True) + 1e-8)
            err = dist - 1.33
            active = (err.abs() > fixed_pep_tol).to(pts.dtype)
            pull = active * err * (diff / dist)
            delta.index_add_(0, tether_idx_t, (0.5 * step_scale * pep_boost) * pull)

        # 4. Coupled peptide-bond tethers between adjacent resampled residues
        if cpep_c_t is not None and cpep_n_t is not None and cpep_dca_t is not None:
            diff = x0_hat[cpep_n_t] - x0_hat[cpep_c_t] + cpep_dca_t
            dist = torch.sqrt(torch.sum(diff * diff, dim=-1, keepdim=True) + 1e-8)
            err = dist - 1.33
            active = (err.abs() > coupled_pep_tol).to(delta.dtype)
            nudge = ((0.5 * step_scale * pep_boost) * active * err / dist) * diff
            delta.index_add_(0, cpep_c_t, nudge)
            delta.index_add_(0, cpep_n_t, -nudge)

        norms = torch.sqrt(torch.sum(delta * delta, dim=-1, keepdim=True) + 1e-12)
        clamp_ratio = (max_step_norm / norms).clamp(max=1.0)
        return xw_next + (delta * clamp_ratio) * mask

    _guidance._start_step = start_step  # type: ignore[attr-defined]
    _guidance._min_step = min_step  # type: ignore[attr-defined]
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


def _partition_independent_components(
    system: System,
    res_indices: Sequence[int],
    ss_set: set[tuple[int, int]],
    cutoff: float = 16.0,
) -> list[list[int]]:
    """Partition ``res_indices`` into independent connected components for coordinate descent."""
    res = [int(r) for r in res_indices]
    m = len(res)
    if m <= 1:
        return [res] if m == 1 else []

    parent = list(range(m))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[rb] = ra

    pos_of = {r: i for i, r in enumerate(res)}
    chain_ids = system.chain_ids

    # Group adjacent same-chain residues |ra - rb| <= 1
    for i, r in enumerate(res):
        nxt = pos_of.get(r + 1)
        if nxt is not None and chain_ids[r] == chain_ids[r + 1]:
            _union(i, nxt)

    # Group disulfide-linked pairs
    for a, b in ss_set:
        ia = pos_of.get(a)
        ib = pos_of.get(b)
        if ia is not None and ib is not None:
            _union(ia, ib)

    # Group CA=NaN residues and CA-CA <= cutoff pairs
    ca = system.heavy_coordinates[np.asarray(res, dtype=np.intp), _CA_SLOT]
    fin_mask: NDArray[np.bool_] = np.asarray(np.isfinite(ca).all(axis=-1), dtype=bool)
    nan_pos = np.flatnonzero(~fin_mask)
    if len(nan_pos) > 1:
        first_nan = int(nan_pos[0])
        for p in nan_pos[1:].tolist():
            _union(first_nan, int(p))

    fin_pos = np.flatnonzero(fin_mask)
    if len(fin_pos) >= 2:
        fin_ca = ca[fin_pos]
        if m > 32:
            tree = cKDTree(fin_ca)
            for a_i, b_i in tree.query_pairs(r=cutoff):
                _union(int(fin_pos[a_i]), int(fin_pos[b_i]))
        else:
            diff = fin_ca[:, None, :] - fin_ca[None, :, :]
            d2 = np.sum(diff * diff, axis=-1)
            c2 = float(cutoff * cutoff)
            rows, cols = np.nonzero(np.triu(d2 <= c2, k=1))
            for a_i, b_i in zip(rows.tolist(), cols.tolist(), strict=True):
                _union(int(fin_pos[a_i]), int(fin_pos[b_i]))

    groups: dict[int, list[int]] = {}
    for i, r in enumerate(res):
        groups.setdefault(_find(i), []).append(r)
    return list(groups.values())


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
    terminal_caps: TerminalCaps | None = None,
) -> tuple[int, bool, QualityReport]:
    """Run incremental iterative structure refinement on ``system`` in place.

    Returns ``(iterations_run, converged, final_quality_report)``.
    """
    num_residues = len(system)
    if num_residues == 0:
        return 0, True, QualityReport()

    hydrogens_active = not skip_add_hydrogen
    max_iters = config.max_iterations
    check_clashes = config.check_clashes
    check_hetatm = config.check_hetatm
    check_peptide = config.check_peptide_geometry
    initial_heavy_mask = system.heavy_mask.copy()
    caps = terminal_caps if terminal_caps is not None else detect_terminal_caps(system)

    if ca_tree is None:
        ca = np.ascontiguousarray(system.heavy_coordinates[:, _CA_SLOT, :], dtype=np.float32)
        ca_tree = cKDTree(ca) if np.isfinite(ca).all() else None

    ring_residue_idxs = find_residues_with_rings(system)
    logger.info(f"Number of residues with rings: {len(ring_residue_idxs)}")

    num_chiral_centers = calculate_num_chiral_centers(system)
    logger.info(f"Number of chiral centers: {num_chiral_centers}")

    num_peptide_bonds = calculate_num_peptide_bonds(system)

    hetatm_tree = build_hetatm_tree(system) if (check_clashes and check_hetatm) else None
    unfixable_het_pairs = (
        find_unfixable_ca_hetatm_pairs(
            system, ca_tree=ca_tree, hetatm_tree=hetatm_tree, terminal_caps=caps
        )
        if (check_clashes and check_hetatm)
        else set()
    )
    unfixable_ca_clashes = (
        find_unfixable_ca_clashes(
            system,
            ca_tree=ca_tree,
            hetatm_tree=hetatm_tree,
            check_hetatm=check_hetatm,
            terminal_caps=caps,
        )
        if check_clashes
        else set()
    )
    unfixable_ca_ca = {c for c in unfixable_ca_clashes if c[1] >= 0}
    if unfixable_ca_clashes:
        logger.warning(
            f"Detected {len(unfixable_ca_clashes)} unfixable CA clash(es); "
            "excluding them from resampling to prevent stagnation."
        )

    unfixable_peptide_bonds: set[tuple[int, int]] = (
        find_unfixable_peptide_bonds(system) if check_peptide else set()
    )
    if unfixable_peptide_bonds:
        logger.warning(
            f"Detected {len(unfixable_peptide_bonds)} unfixable peptide bond(s) "
            "(CA-CA > 5.0 A); excluding them from resampling."
        )

    isolated_ood_candidates: set[int] = set()
    ca_coords_all = system.heavy_coordinates[:, _CA_SLOT]
    for r_idx in range(num_residues):
        if (int(system.loc_types[r_idx]) & 0b11) != 0b11:
            continue
        ca_r = ca_coords_all[r_idx]
        if not np.isfinite(ca_r).all():
            isolated_ood_candidates.add(r_idx)
            continue
        if ca_tree is not None:
            nbrs = ca_tree.query_ball_point(ca_r, r=fix_cutoff)
            has_nbr = any(int(nb) != r_idx for nb in nbrs)
        else:
            diff = ca_coords_all - ca_r
            d2 = np.sum(diff * diff, axis=-1)
            finite_d2 = np.isfinite(d2)
            finite_d2[r_idx] = False
            has_nbr = bool(np.any(d2[finite_d2] <= fix_cutoff * fix_cutoff))
        if not has_nbr:
            isolated_ood_candidates.add(r_idx)

    masked_isolated = sum(1 for i in isolated_ood_candidates if system.heavy_mask[i])
    if masked_isolated > 0:
        logger.warning(
            f"Detected {masked_isolated} isolated single-residue (NTER|CTER) fragment(s) "
            "with 0 CA neighbors within cutoff; single-residue graphs are out-of-distribution "
            "for the backmapping model."
        )

    ring_neighbor_list = build_ring_neighbor_list(system, ring_residue_idxs, ca_tree=ca_tree)
    ring_descriptors = initialize_ring_descriptors(system, ring_residue_idxs)
    ring_descs_by_res = build_ring_descs_by_res(ring_descriptors)
    ring_reverse_index = build_ring_reverse_index(num_residues, ring_descriptors, ring_neighbor_list)

    # Cached incremental geometry structures (updated only for dirty_indexes each iteration)
    peptide_linked = _compute_peptide_linked_mask(system)
    residue_aabbs = compute_residue_aabbs(system)
    res_max_r = _per_residue_max_ca_radius(system) if check_clashes else None
    has_any_cys = bool(np.any(system.residue_types == _CYS_TYPE))
    excl_heavy_cap, _ = _build_cap_hetatm_exclusions(system, terminal_caps=caps)
    orig_het_map = (
        _hetatm_orig_indices(system, len(hetatm_tree[1]))
        if hetatm_tree is not None
        else np.empty(0, dtype=np.intp)
    )

    fix_mask = np.zeros(num_residues, dtype=bool)
    iterations = 0
    converged = True

    def _iter_suffix(it: int) -> str:
        width = max(1, len(str(max(1, max_iters))))
        return f"#3-FIX-STRUCTURE-ITERATION-{it:0{width}d}"

    if keep_intermediate and output_path is not None and write_intermediate is not None:
        write_intermediate(system, _iter_suffix(0))

    disulfides = detect_disulfide_bonds(system) if has_any_cys else []
    ss_set = set(disulfides)
    prev_ss_set = set(ss_set)
    penetrations: list[tuple[int, int]] = []
    incorrect_chiral_centers: list[tuple[int, str]] = []
    clashes: list[tuple[int, int]] = []
    peptide_errors: list[tuple[int, int, str]] = []
    bond_errors: list[tuple[int, str]] = []
    masked_bad_indexes: list[int] = []
    dirty_indexes: list[int] = []

    # Anti-starvation tracker: count consecutive iterations each residue fails
    stagnant_counts: dict[int, int] = {}
    isolated_resample_counts: dict[int, int] = {}
    unfixable_isolated_res: set[int] = set()
    stagnation_threshold = 20
    cap_tether_attempts: dict[int, int] = {}
    exhausted_cap_tethers: set[int] = set()
    cap_tether_max_attempts = 10

    def _find_unattached_cap_residues() -> set[int]:
        out_caps: set[int] = set()
        if not system.hetatm_records:
            return out_caps
        for r_idx in caps.ace_c_idx:
            if not initial_heavy_mask[r_idx] or r_idx in exhausted_cap_tethers:
                continue
            rec = system.hetatm_records[caps.ace_c_idx[r_idx]]
            ace_c = np.array([rec.x, rec.y, rec.z], dtype=np.float64)
            n_pos = system.heavy_coordinates[r_idx, _N_SLOT].astype(np.float64)
            if np.isfinite(ace_c).all() and (
                not np.isfinite(n_pos).all()
                or float(np.linalg.norm(n_pos - ace_c)) > 1.8
            ):
                out_caps.add(r_idx)
        for r_idx in caps.nme_n_idx:
            if not initial_heavy_mask[r_idx] or r_idx in exhausted_cap_tethers:
                continue
            rec = system.hetatm_records[caps.nme_n_idx[r_idx]]
            nme_n = np.array([rec.x, rec.y, rec.z], dtype=np.float64)
            c_pos = system.heavy_coordinates[r_idx, _C_SLOT].astype(np.float64)
            if np.isfinite(nme_n).all() and (
                not np.isfinite(c_pos).all()
                or float(np.linalg.norm(c_pos - nme_n)) > 1.8
            ):
                out_caps.add(r_idx)
        return out_caps

    while True:
        if iterations == 0:
            penetrations = find_penetrations(
                system,
                ring_descriptors,
                ring_neighbor_list,
                disulfide_bonds=disulfides,
                return_all=True,
                residue_aabbs=residue_aabbs,
                peptide_linked=peptide_linked,
            )
            incorrect_chiral_centers, num_chiral_bad = find_incorrect_chiral_centers(system)
            if check_clashes:
                raw_clashes = find_clashes(
                    system,
                    check_hetatm=check_hetatm,
                    hetatm_tree=hetatm_tree,
                    ca_tree=ca_tree,
                    disulfide_pairs=ss_set,
                    excluded_hetatm_pairs=unfixable_het_pairs,
                    terminal_caps=caps,
                )
                clashes = [c for c in raw_clashes if c not in unfixable_ca_ca]
            if check_peptide:
                peptide_errors = [
                    e
                    for e in _find_refinement_peptide_errors(system)
                    if (e[0], e[1]) not in unfixable_peptide_bonds
                ]
            bond_errors = find_bond_length_errors(system)
        else:
            if has_any_cys and any(int(system.residue_types[d]) == _CYS_TYPE for d in dirty_indexes):
                disulfides = detect_disulfide_bonds(system)
                ss_set = set(disulfides)
                if ss_set != prev_ss_set:
                    changed_ss = sorted({r for pair in (ss_set ^ prev_ss_set) for r in pair})
                    dirty_indexes = sorted(set(dirty_indexes) | set(changed_ss))
                    if hydrogens_active:
                        ss_residues = {r for pair in ss_set for r in pair}
                        for cys_idx in changed_ss:
                            if int(system.residue_types[cys_idx]) != _CYS_TYPE:
                                continue
                            if not np.isfinite(system.hydrogen_coordinates[cys_idx]).any():
                                continue
                            has_hg = bool(
                                np.isfinite(system.hydrogen_coordinates[cys_idx, _CYS_HG_SLOT]).all()
                            )
                            should_have_hg = cys_idx not in ss_residues
                            if system.protonation_states is not None:
                                tag = str(system.protonation_states[cys_idx] or "").strip().upper()
                                if tag in ("CYX", "CYM"):
                                    should_have_hg = False
                            if has_hg and not should_have_hg:
                                system.hydrogen_coordinates[cys_idx, _CYS_HG_SLOT] = np.nan
                            elif (not has_hg) and should_have_hg:
                                ca_c = system.heavy_coordinates[cys_idx, _CA_SLOT]
                                cb_c = system.heavy_coordinates[cys_idx, _CB_SLOT]
                                sg_c = system.heavy_coordinates[cys_idx, _SG_SLOT]
                                system.hydrogen_coordinates[cys_idx, _CYS_HG_SLOT] = (
                                    sg_c + _D_SH * calculate_u12(ca_c, cb_c)
                                )
                    prev_ss_set = set(ss_set)

            update_residue_aabbs(system, residue_aabbs[0], residue_aabbs[1], dirty_indexes)
            if res_max_r is not None:
                update_residue_max_ca_radius(system, res_max_r, dirty_indexes)

            penetrations = update_penetrations(
                system,
                ring_descriptors,
                ring_neighbor_list,
                penetrations,
                dirty_indexes,
                reverse_index=ring_reverse_index,
                disulfide_bonds=disulfides,
                return_all=True,
                residue_aabbs=residue_aabbs,
                peptide_linked=peptide_linked,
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
                    excluded_hetatm_pairs=unfixable_het_pairs,
                    terminal_caps=caps,
                    res_max_r=res_max_r,
                    residue_aabbs=residue_aabbs,
                )
                clashes = [c for c in raw_clashes if c not in unfixable_ca_ca]

            if check_peptide:
                dirty_pep_set = set(dirty_indexes)
                kept_pep = [
                    e for e in peptide_errors if e[0] not in dirty_pep_set and e[1] not in dirty_pep_set
                ]
                rechecked_pep = [
                    e
                    for e in _find_refinement_peptide_errors(
                        system, residue_indexes=dirty_indexes
                    )
                    if (e[0], e[1]) not in unfixable_peptide_bonds
                ]
                peptide_errors = sorted(set(kept_pep + rechecked_pep), key=lambda e: (e[0], e[1]))

            dirty_bond_set = set(masked_bad_indexes)
            kept_bond = [item for item in bond_errors if item[0] not in dirty_bond_set]
            rechecked_bond = find_bond_length_errors(
                system, residue_indexes=masked_bad_indexes
            )
            bond_errors = sorted(kept_bond + rechecked_bond, key=lambda item: (item[0], item[1]))

        unary_geom_bad = (
            {idx for idx, _ in bond_errors}
            | {idx for idx, _ in incorrect_chiral_centers}
            | {idx0 for idx0, idx1 in clashes if idx0 == idx1 and idx0 >= 0}
        )
        for idx in isolated_ood_candidates:
            if idx not in unary_geom_bad:
                isolated_resample_counts.pop(idx, None)
            elif (
                isolated_resample_counts.get(idx, 0) >= stagnation_threshold
                and idx not in unfixable_isolated_res
            ):
                unfixable_isolated_res.add(idx)
                seq = RESIDUE_TYPE_DECODER[int(system.residue_types[idx])]
                logger.warning(
                    f"Isolated single-residue {seq}:{idx} (NTER|CTER, 0 CA neighbors) "
                    f"remained unresolvable after {stagnation_threshold} resampling attempts; "
                    "halting resampling for it."
                )

        unattached_caps = _find_unattached_cap_residues()
        for r_idx in list(cap_tether_attempts):
            if r_idx not in unattached_caps:
                cap_tether_attempts.pop(r_idx, None)
            elif cap_tether_attempts[r_idx] >= cap_tether_max_attempts:
                exhausted_cap_tethers.add(r_idx)
                unattached_caps.discard(r_idx)
                seq = RESIDUE_TYPE_DECODER[int(system.residue_types[r_idx])]
                logger.warning(
                    f"Terminal cap tether on {seq}:{r_idx} remained > 1.8 A after "
                    f"{cap_tether_max_attempts} attempts; stopping cap-distance resampling."
                )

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
        for idx, _ in bond_errors:
            fix_mask[idx] = True
        for idx in unattached_caps:
            fix_mask[idx] = True
        for idx in unfixable_isolated_res:
            fix_mask[idx] = False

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
        for idx, reason in bond_errors:
            seq = RESIDUE_TYPE_DECODER[int(system.residue_types[idx])]
            logger.debug(f"Bond length error in {seq}:{idx}:{reason}")

        bad_ring_count = len({ring_descriptors[item[0]].residue_index for item in penetrations})
        bad_clash_res = len({idx for pair in clashes for idx in pair if idx >= 0})
        bad_bond_res = len({idx for idx, _ in bond_errors})
        ring_score = (bad_ring_count / len(ring_residue_idxs) * 100.0) if ring_residue_idxs else 0.0
        clash_score = (bad_clash_res / num_residues * 100.0) if num_residues > 0 else 0.0
        chirality_score = (num_chiral_bad / num_chiral_centers * 100.0) if num_chiral_centers > 0 else 0.0
        peptide_score = (len(peptide_errors) / num_peptide_bonds * 100.0) if num_peptide_bonds > 0 else 0.0
        bond_score = (bad_bond_res / num_residues * 100.0) if num_residues > 0 else 0.0

        line = f"Iteration: {iterations:6} | Ring: {ring_score:5.2f}%"
        if check_clashes:
            line += f" | Clash: {clash_score:5.2f}%"
        line += f" | Chiral: {chirality_score:5.2f}%"
        if check_peptide:
            line += f" | Peptide: {peptide_score:5.2f}%"
        line += f" | Bond: {bond_score:5.2f}%"
        line += f" | Bad rings: {bad_ring_count} | Bad res: {bad_clash_res} | Bad chiral: {num_chiral_bad}"
        if check_peptide:
            line += f" | Bad pep: {len(peptide_errors)}"
        line += f" | Bad bond: {len(bond_errors)}"
        logger.info(line)

        if on_iteration is not None:
            on_iteration(
                {
                    "iteration": iterations,
                    "ring_score": ring_score,
                    "clash_score": clash_score,
                    "chirality_score": chirality_score,
                    "peptide_score": peptide_score,
                    "bond_score": bond_score,
                    "bad_rings": bad_ring_count,
                    "bad_clashes": len(clashes),
                    "bad_chiral": num_chiral_bad,
                    "bad_peptide": len(peptide_errors),
                    "bad_bonds": len(bond_errors),
                }
            )

        bad_indexes = np.flatnonzero(fix_mask).tolist()

        if len(bad_indexes) == 0:
            if unfixable_isolated_res or unfixable_peptide_bonds:
                converged = False
            else:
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
                    ("bond length errors", len(bond_errors)),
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
            for idx, _ in bond_errors:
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

        for idx in masked_bad_indexes:
            if idx in isolated_ood_candidates and idx in unary_geom_bad:
                isolated_resample_counts[idx] = isolated_resample_counts.get(idx, 0) + 1
            if idx in unattached_caps:
                cap_tether_attempts[idx] = cap_tether_attempts.get(idx, 0) + 1

        # Stagnant pocket expansion (stagnant >= 4, cadence every 4 steps):
        # temporarily include up to 4 nearest flexible (initial_heavy_mask == True)
        # neighbors within <= 5.0 A heavy-atom distance for one coupled guided step.
        stagnant_triggers = [
            r
            for r in masked_bad_indexes
            if (sc_r := stagnant_counts.get(r, 0)) >= 4 and (sc_r - 4) % 4 == 0
        ]
        if stagnant_triggers:
            aabb_min, aabb_max = residue_aabbs
            heavy_all = system.heavy_coordinates
            masked_bad_set = set(masked_bad_indexes)
            eligible_mask = initial_heavy_mask.copy()
            eligible_mask[masked_bad_indexes] = False
            for iso_r in unfixable_isolated_res:
                eligible_mask[iso_r] = False
            if np.any(eligible_mask):
                pocket_additions: set[int] = set()
                r_heavy_fin_all: NDArray[np.bool_] = np.asarray(
                    np.isfinite(heavy_all).all(axis=-1), dtype=bool
                )
                for r in stagnant_triggers:
                    r_fin = r_heavy_fin_all[r]
                    if not np.any(r_fin):
                        continue
                    r_pts = heavy_all[r, r_fin]
                    r_lo = aabb_min[r] - 5.0
                    r_hi = aabb_max[r] + 5.0
                    cand_mask = (
                        eligible_mask
                        & np.all(aabb_max >= r_lo, axis=1)
                        & np.all(aabb_min <= r_hi, axis=1)
                    )
                    cand_idxs = np.flatnonzero(cand_mask)
                    if len(cand_idxs) == 0:
                        continue
                    dist_pairs: list[tuple[float, int]] = []
                    for nb in cand_idxs.tolist():
                        nb_fin = r_heavy_fin_all[nb]
                        if not np.any(nb_fin):
                            continue
                        nb_pts = heavy_all[nb, nb_fin]
                        diff = r_pts[:, None, :] - nb_pts[None, :, :]
                        min_d2 = float(np.min(np.sum(diff * diff, axis=-1)))
                        if min_d2 <= 25.0:
                            dist_pairs.append((min_d2, nb))
                    if dist_pairs:
                        dist_pairs.sort()
                        for _d2, nb in dist_pairs[:4]:
                            pocket_additions.add(nb)
                if pocket_additions:
                    masked_bad_indexes = sorted(masked_bad_set | pocket_additions)
                    logger.info(
                        f"Stagnant pocket expansion added {len(pocket_additions)} flexible neighbor(s)"
                    )

        logger.info(f"Regenerating {len(masked_bad_indexes)} residues")

        # Unified device-agnostic multi-candidate (Best-of-K) policy for small residual sets
        m_bad = len(masked_bad_indexes)
        num_candidates = 1
        if m_bad > 0 and not unmasked_bad_indexes and iterations >= 1 and m_bad <= 16:
            k_cand = min(4, max(2, 32 // m_bad))
            if batch_size > 0:
                k_cand = min(k_cand, max(1, batch_size // m_bad))
            if max_edges is not None:
                # Keep all K copies inside a single edge-budget batch
                k_cand = min(k_cand, max(1, max_edges // max(1, m_bad * 500)))
            if k_cand >= 2:
                num_candidates = k_cand

        dataset_indexes = (
            masked_bad_indexes * num_candidates if num_candidates > 1 else masked_bad_indexes
        )

        try:
            new_dataset = ProteinDataset(
                system,
                fix_cutoff,
                indexes=dataset_indexes,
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
            # Gentle adaptive peptide tightening only after stagnation_threshold iterations
            # (leaving iterations 0..19 completely unchanged).
            if iterations >= stagnation_threshold:
                over = iterations - stagnation_threshold
                eff_strength = config.guidance_strength * min(2.0, 1.2 + 0.15 * over)
                eff_min_step = 2
                eff_fixed_pep_tol = 0.06
                eff_coupled_pep_tol = 0.06
                eff_pep_boost = 1.4
                eff_max_step = 0.40
            else:
                eff_strength = config.guidance_strength
                eff_min_step = 2
                eff_fixed_pep_tol = 0.12
                eff_coupled_pep_tol = 0.10
                eff_pep_boost = 1.0
                eff_max_step = 0.35

            def _make_guidance(
                batch_res: Sequence[int],
                batch_item: GraphDataloaderItem,
                _rset: set[int] = resampled_set,
                _start_step: int = guidance_start_step,
                _strength: float = eff_strength,
                _min_step: int = eff_min_step,
                _f_tol: float = eff_fixed_pep_tol,
                _c_tol: float = eff_coupled_pep_tol,
                _p_boost: float = eff_pep_boost,
                _max_step: float = eff_max_step,
                _ss: set[tuple[int, int]] = ss_set,
                _ncopies: int = num_candidates,
                _exp_len: int = m_bad * num_candidates,
            ) -> GuidanceFn | None:
                return build_guidance_fn(
                    system,
                    batch_res,
                    batch_item,
                    all_resampled_set=_rset,
                    ca_tree=ca_tree,
                    hetatm_tree=hetatm_tree,
                    device=device,
                    strength=_strength,
                    start_step=_start_step,
                    max_step_norm=_max_step,
                    terminal_caps=caps,
                    disulfide_pairs=_ss,
                    excl_heavy_cap=excl_heavy_cap,
                    orig_het_map=orig_het_map,
                    min_step=_min_step,
                    fixed_pep_tol=_f_tol,
                    coupled_pep_tol=_c_tol,
                    pep_boost=_p_boost,
                    num_copies=_ncopies if len(batch_res) == _exp_len else 1,
                )

            guidance_factory = _make_guidance

        new_coordinates = denoise_fn(
            new_dataset,
            model=fix_model,
            guidance_factory=guidance_factory,
        )

        def _score_cap_tether(r: int, active_unattached_caps: set[int]) -> int:
            if r not in active_unattached_caps:
                return 0
            pen = 0
            if r in caps.ace_c_idx and system.hetatm_records:
                rec = system.hetatm_records[caps.ace_c_idx[r]]
                n_pt = system.heavy_coordinates[r, _N_SLOT]
                if not np.isfinite(n_pt).all() or float(
                    np.linalg.norm(
                        n_pt - np.array([rec.x, rec.y, rec.z], dtype=np.float32)
                    )
                ) > 1.8:
                    pen += 2
            if r in caps.nme_n_idx and system.hetatm_records:
                rec = system.hetatm_records[caps.nme_n_idx[r]]
                c_pt = system.heavy_coordinates[r, _C_SLOT]
                if not np.isfinite(c_pt).all() or float(
                    np.linalg.norm(
                        c_pt - np.array([rec.x, rec.y, rec.z], dtype=np.float32)
                    )
                ) > 1.8:
                    pen += 2
            return pen

        already_synced_end = False
        if num_candidates == 1:
            prev_heavy = system.heavy_coordinates[masked_bad_indexes].copy()
            can_revert: list[bool] = []
            eligible_rollback = False
            for pos, r in enumerate(masked_bad_indexes):
                new_fin = np.isfinite(new_coordinates[pos]).all(axis=-1)
                new_fin[4] = False
                rev_ok = (
                    bool(np.any(new_fin))
                    and bool(np.isfinite(prev_heavy[pos, :4]).all())
                    and bool(np.isfinite(prev_heavy[pos, new_fin]).all())
                )
                can_revert.append(rev_ok)
                if rev_ok:
                    sc_r = stagnant_counts.get(r, 0)
                    if not (sc_r >= 6 and (sc_r - 6) % 5 == 0):
                        eligible_rollback = True

            if not eligible_rollback:
                new_coordinates += system.heavy_coordinates[masked_bad_indexes, 1:2, :]
                system.heavy_coordinates[masked_bad_indexes] = new_coordinates
            else:
                k1_set = set(masked_bad_indexes)
                k1_owner_map: dict[int, int] = {r: r for r in masked_bad_indexes}
                if hydrogens_active:
                    for r in masked_bad_indexes:
                        nxt = r + 1
                        if (
                            nxt < num_residues
                            and nxt not in k1_owner_map
                            and system.chain_ids[r] == system.chain_ids[nxt]
                            and (int(system.loc_types[nxt]) & _NTER_FLAG) == 0
                            and RESIDUE_TYPE_DECODER[int(system.residue_types[nxt])] != "PRO"
                            and (
                                bool(system.heavy_mask[nxt])
                                or bool(system.hydrogen_mask[nxt])
                                or bool(np.isfinite(system.hydrogen_coordinates[nxt]).any())
                            )
                        ):
                            k1_owner_map[nxt] = r

                before_scores: dict[int, int] = dict.fromkeys(masked_bad_indexes, 0)
                for r, _ in bond_errors:
                    if r in before_scores:
                        before_scores[r] += 3
                for r, _ in incorrect_chiral_centers:
                    if r in before_scores:
                        before_scores[r] += 3
                if unattached_caps:
                    for r in masked_bad_indexes:
                        if r in unattached_caps:
                            before_scores[r] += _score_cap_tether(r, unattached_caps)
                if check_peptide:
                    for p_i, n_i, _ in peptide_errors:
                        if p_i in before_scores:
                            before_scores[p_i] += 3
                        if n_i in before_scores and n_i != p_i:
                            before_scores[n_i] += 3
                if check_clashes:
                    for i0, i1 in clashes:
                        o0 = k1_owner_map.get(i0)
                        o1 = k1_owner_map.get(i1) if i1 >= 0 else None
                        if o0 is not None:
                            before_scores[o0] += 1
                        if o1 is not None and o1 != o0:
                            before_scores[o1] += 1
                for p0, p1 in penetrations:
                    r0 = ring_descriptors[p0].residue_index
                    o0 = k1_owner_map.get(r0)
                    o1 = k1_owner_map.get(p1) if p1 >= 0 else None
                    if o0 is not None:
                        before_scores[o0] += 3
                    if o1 is not None and o1 != o0:
                        before_scores[o1] += 3

                k1_has_cys = has_any_cys and any(
                    int(system.residue_types[r]) == _CYS_TYPE for r in masked_bad_indexes
                )
                k1_cys_indices = (
                    np.flatnonzero(system.residue_types == _CYS_TYPE)
                    if (k1_has_cys and hydrogens_active)
                    else None
                )
                prev_cys_hg = (
                    system.hydrogen_coordinates[k1_cys_indices, _CYS_HG_SLOT].copy()
                    if (k1_cys_indices is not None and len(k1_cys_indices) > 0)
                    else None
                )

                new_coordinates += system.heavy_coordinates[masked_bad_indexes, 1:2, :]
                system.heavy_coordinates[masked_bad_indexes] = new_coordinates

                place_oxt_atoms(system, residue_indexes=masked_bad_indexes, terminal_caps=caps)
                if k1_has_cys:
                    after_disulfides = detect_disulfide_bonds(system)
                    after_ss_set = set(after_disulfides)
                    after_ss_res_set = {x for pair in after_ss_set for x in pair}
                else:
                    after_disulfides = disulfides
                    after_ss_set = ss_set
                    after_ss_res_set = {x for pair in after_ss_set for x in pair}

                if hydrogens_active:
                    h_eval_res = (
                        sorted(
                            k1_set | {x for pair in (after_ss_set ^ ss_set) for x in pair}
                        )
                        if (k1_has_cys and after_ss_set != ss_set)
                        else masked_bad_indexes
                    )
                    updated_h_k1 = update_hydrogen_coordinates(
                        system,
                        residue_indexes=h_eval_res,
                        disulfide_residues=after_ss_res_set,
                        place_oxt=False,
                        terminal_caps=caps,
                    )
                    eval_dirty_k1 = sorted(k1_set | set(updated_h_k1))
                else:
                    eval_dirty_k1 = sorted(k1_set)

                update_ring_descriptors(
                    system,
                    ring_descriptors,
                    residue_indexes=masked_bad_indexes,
                    ring_descs_by_res=ring_descs_by_res,
                )
                update_residue_aabbs(system, residue_aabbs[0], residue_aabbs[1], eval_dirty_k1)
                if res_max_r is not None:
                    update_residue_max_ca_radius(system, res_max_r, eval_dirty_k1)

                after_scores: dict[int, int] = dict.fromkeys(masked_bad_indexes, 0)
                for r, _ in find_bond_length_errors(system, residue_indexes=masked_bad_indexes):
                    if r in after_scores:
                        after_scores[r] += 3
                ch_after, _ = find_incorrect_chiral_centers(
                    system, residue_indexes=masked_bad_indexes
                )
                for r, _ in ch_after:
                    if r in after_scores:
                        after_scores[r] += 3
                if unattached_caps:
                    for r in masked_bad_indexes:
                        if r in unattached_caps:
                            after_scores[r] += _score_cap_tether(r, unattached_caps)
                if check_peptide:
                    for p_i, n_i, _ in _find_refinement_peptide_errors(
                        system, residue_indexes=masked_bad_indexes
                    ):
                        if (p_i, n_i) in unfixable_peptide_bonds:
                            continue
                        if p_i in after_scores:
                            after_scores[p_i] += 3
                        if n_i in after_scores and n_i != p_i:
                            after_scores[n_i] += 3
                if check_clashes:
                    after_clashes = find_clashes(
                        system,
                        None,
                        check_hetatm=check_hetatm,
                        residue_indexes=eval_dirty_k1,
                        hetatm_tree=hetatm_tree,
                        ca_tree=ca_tree,
                        disulfide_pairs=after_ss_set,
                        excluded_hetatm_pairs=unfixable_het_pairs,
                        terminal_caps=caps,
                        res_max_r=res_max_r,
                        residue_aabbs=residue_aabbs,
                    )
                    for i0, i1 in after_clashes:
                        if (i0, i1) in unfixable_ca_ca:
                            continue
                        o0 = k1_owner_map.get(i0)
                        o1 = k1_owner_map.get(i1) if i1 >= 0 else None
                        if o0 is not None:
                            after_scores[o0] += 1
                        if o1 is not None and o1 != o0:
                            after_scores[o1] += 1
                after_pens = find_dirty_penetrations(
                    system,
                    ring_descriptors,
                    ring_neighbor_list,
                    eval_dirty_k1,
                    reverse_index=ring_reverse_index,
                    disulfide_bonds=after_disulfides,
                    return_all=True,
                    residue_aabbs=residue_aabbs,
                    peptide_linked=peptide_linked,
                )
                for p0, p1 in after_pens:
                    r0 = ring_descriptors[p0].residue_index
                    o0 = k1_owner_map.get(r0)
                    o1 = k1_owner_map.get(p1) if p1 >= 0 else None
                    if o0 is not None:
                        after_scores[o0] += 3
                    if o1 is not None and o1 != o0:
                        after_scores[o1] += 3

                reverted_positions: list[int] = []
                reverted_res: list[int] = []
                for pos, r in enumerate(masked_bad_indexes):
                    if not can_revert[pos]:
                        continue
                    sc_r = stagnant_counts.get(r, 0)
                    if sc_r >= 6 and (sc_r - 6) % 5 == 0:
                        continue
                    if after_scores[r] > before_scores[r]:
                        reverted_positions.append(pos)
                        reverted_res.append(r)

                if reverted_res:
                    reverted_has_cys = k1_has_cys and any(
                        int(system.residue_types[r]) == _CYS_TYPE for r in reverted_res
                    )
                    after_cys_hg = (
                        system.hydrogen_coordinates[k1_cys_indices, _CYS_HG_SLOT].copy()
                        if (reverted_has_cys and k1_cys_indices is not None and prev_cys_hg is not None)
                        else None
                    )
                    system.heavy_coordinates[reverted_res] = prev_heavy[reverted_positions]
                    place_oxt_atoms(system, residue_indexes=reverted_res, terminal_caps=caps)
                    extra_rev_dirty: set[int] = set(reverted_res)
                    if hydrogens_active:
                        if (
                            reverted_has_cys
                            and k1_cys_indices is not None
                            and prev_cys_hg is not None
                        ):
                            system.hydrogen_coordinates[k1_cys_indices, _CYS_HG_SLOT] = prev_cys_hg
                            final_ss_k1 = set(detect_disulfide_bonds(system))
                            final_ss_res_k1: set[int] | None = {
                                x for pair in final_ss_k1 for x in pair
                            }
                            h_sync_res = sorted(
                                set(reverted_res)
                                | {
                                    r
                                    for r in masked_bad_indexes
                                    if int(system.residue_types[r]) == _CYS_TYPE
                                }
                                | {x for pair in (final_ss_k1 ^ ss_set) for x in pair}
                            )
                        else:
                            final_ss_res_k1 = after_ss_res_set if k1_has_cys else None
                            h_sync_res = reverted_res
                        upd_rev_h = update_hydrogen_coordinates(
                            system,
                            residue_indexes=h_sync_res,
                            disulfide_residues=final_ss_res_k1,
                            place_oxt=False,
                            terminal_caps=caps,
                        )
                        extra_rev_dirty.update(upd_rev_h)
                        if (
                            reverted_has_cys
                            and k1_cys_indices is not None
                            and after_cys_hg is not None
                        ):
                            final_cys_hg = system.hydrogen_coordinates[
                                k1_cys_indices, _CYS_HG_SLOT
                            ]
                            diff_hg = ~np.isclose(
                                final_cys_hg, after_cys_hg, equal_nan=True
                            ).all(axis=-1)
                            if np.any(diff_hg):
                                extra_rev_dirty.update(
                                    int(c) for c in k1_cys_indices[diff_hg].tolist()
                                )
                    update_ring_descriptors(
                        system,
                        ring_descriptors,
                        residue_indexes=reverted_res,
                        ring_descs_by_res=ring_descs_by_res,
                    )
                    dirty_indexes = sorted(set(eval_dirty_k1) | extra_rev_dirty)
                else:
                    dirty_indexes = eval_dirty_k1
                already_synced_end = True
        else:
            # Phase 1: Lockstep greedy freezing across K candidates.
            # Any residue in active_res that achieves 0 local artifacts (including via followers)
            # is immediately frozen so subsequent candidates only test still-conflicting residues.
            ca_offsets = system.heavy_coordinates[masked_bad_indexes, 1:2, :]
            cand_coords = (
                new_coordinates.reshape(num_candidates, m_bad, 15, 3) + ca_offsets[None, :, :, :]
            )
            local_pos_map = {r: pos for pos, r in enumerate(masked_bad_indexes)}
            ss_res_set = {r for pair in ss_set for r in pair}
            cys_indices = (
                np.flatnonzero(system.residue_types == _CYS_TYPE)
                if (
                    has_any_cys
                    and hydrogens_active
                    and any(int(system.residue_types[r]) == _CYS_TYPE for r in masked_bad_indexes)
                )
                else None
            )
            base_cys_hg = (
                system.hydrogen_coordinates[cys_indices, _CYS_HG_SLOT].copy()
                if cys_indices is not None and len(cys_indices) > 0
                else None
            )
            dirty_cys_partners: set[int] = set()
            phase_disulfides: list[tuple[int, int]] = list(disulfides)
            phase_ss_set: set[tuple[int, int]] = set(ss_set)
            phase_ss_res_set: set[int] = set(ss_res_set)

            def _sync_cys_hg_for_partners(
                partner_idxs: Sequence[int], ss_res: set[int]
            ) -> None:
                for cys_idx in partner_idxs:
                    if int(system.residue_types[cys_idx]) != _CYS_TYPE:
                        continue
                    if not np.isfinite(system.hydrogen_coordinates[cys_idx]).any():
                        continue
                    has_hg = bool(
                        np.isfinite(system.hydrogen_coordinates[cys_idx, _CYS_HG_SLOT]).all()
                    )
                    should_have_hg = cys_idx not in ss_res
                    if system.protonation_states is not None:
                        tag = str(system.protonation_states[cys_idx] or "").strip().upper()
                        if tag in ("CYX", "CYM"):
                            should_have_hg = False
                    if has_hg and not should_have_hg:
                        system.hydrogen_coordinates[cys_idx, _CYS_HG_SLOT] = np.nan
                    elif (not has_hg) and should_have_hg:
                        ca_c = system.heavy_coordinates[cys_idx, _CA_SLOT]
                        cb_c = system.heavy_coordinates[cys_idx, _CB_SLOT]
                        sg_c = system.heavy_coordinates[cys_idx, _SG_SLOT]
                        system.hydrogen_coordinates[cys_idx, _CYS_HG_SLOT] = (
                            sg_c + _D_SH * calculate_u12(ca_c, cb_c)
                        )

            def _sync_pose_state(
                eval_res: list[int],
                ref_ss_set: set[tuple[int, int]],
                ref_disulfides: list[tuple[int, int]],
                ref_ss_res_set: set[int],
                tracked_cys_partners: set[int],
            ) -> tuple[
                list[int],
                dict[int, int],
                list[tuple[int, int]],
                set[tuple[int, int]],
                set[int],
            ]:
                eval_set = set(eval_res)
                if has_any_cys and any(int(system.residue_types[r]) == _CYS_TYPE for r in eval_res):
                    eval_disulfides = detect_disulfide_bonds(system)
                    eval_ss_set = set(eval_disulfides)
                    eval_ss_res_set = {r for pair in eval_ss_set for r in pair}
                else:
                    eval_disulfides = ref_disulfides
                    eval_ss_set = ref_ss_set
                    eval_ss_res_set = ref_ss_res_set

                place_oxt_atoms(system, residue_indexes=eval_res, terminal_caps=caps)
                if hydrogens_active:
                    upd_h = update_hydrogen_coordinates(
                        system,
                        residue_indexes=eval_res,
                        disulfide_residues=eval_ss_res_set,
                        place_oxt=False,
                        terminal_caps=caps,
                    )
                    extra_ss: set[int] = set()
                    if eval_ss_set != ref_ss_set:
                        changed_ss = {r for pair in (eval_ss_set ^ ref_ss_set) for r in pair}
                        partner_ss = sorted(changed_ss - eval_set)
                        if partner_ss:
                            _sync_cys_hg_for_partners(partner_ss, eval_ss_res_set)
                            extra_ss.update(partner_ss)
                    eval_dirty = sorted(eval_set | set(upd_h) | extra_ss | tracked_cys_partners)
                    tracked_cys_partners.clear()
                    tracked_cys_partners.update(extra_ss)
                else:
                    eval_dirty = sorted(eval_set)

                # Attribute any unmasked follower residue back to its preceding active residue
                owner_map: dict[int, int] = {r: r for r in eval_res}
                for r in eval_dirty:
                    if r not in owner_map and (r - 1) in eval_set:
                        owner_map[r] = r - 1

                update_ring_descriptors(
                    system,
                    ring_descriptors,
                    residue_indexes=eval_res,
                    ring_descs_by_res=ring_descs_by_res,
                )
                update_residue_aabbs(system, residue_aabbs[0], residue_aabbs[1], eval_dirty)
                if res_max_r is not None:
                    update_residue_max_ca_radius(system, res_max_r, eval_dirty)

                return eval_dirty, owner_map, eval_disulfides, eval_ss_set, eval_ss_res_set

            def _eval_subset_scores(
                eval_res: list[int],
                ref_disulfides: list[tuple[int, int]],
                ref_ss_set: set[tuple[int, int]],
                ref_ss_res_set: set[int],
                tracked_cys_partners: set[int],
                active_unattached_caps: set[int],
            ) -> tuple[
                dict[int, int],
                list[tuple[int, int]],
                set[tuple[int, int]],
                set[int],
            ]:
                (
                    eval_dirty,
                    owner_map,
                    eval_disulfides,
                    eval_ss_set,
                    eval_ss_res_set,
                ) = _sync_pose_state(
                    eval_res,
                    ref_ss_set,
                    ref_disulfides,
                    ref_ss_res_set,
                    tracked_cys_partners,
                )

                scores: dict[int, int] = dict.fromkeys(eval_res, 0)

                for r, _ in find_bond_length_errors(system, residue_indexes=eval_res):
                    if r in scores:
                        scores[r] += 3
                ch_errs, _ = find_incorrect_chiral_centers(system, residue_indexes=eval_res)
                for r, _ in ch_errs:
                    if r in scores:
                        scores[r] += 3

                if active_unattached_caps:
                    for r in eval_res:
                        if r in active_unattached_caps:
                            scores[r] += _score_cap_tether(r, active_unattached_caps)

                if check_peptide:
                    eval_set = set(eval_res)
                    for p_i, n_i, _ in _find_refinement_peptide_errors(
                        system, residue_indexes=eval_res
                    ):
                        if (p_i, n_i) in unfixable_peptide_bonds:
                            continue
                        if p_i in eval_set:
                            scores[p_i] += 3
                        if n_i in eval_set and n_i != p_i:
                            scores[n_i] += 3

                if check_clashes:
                    cand_clashes = find_clashes(
                        system,
                        None,
                        check_hetatm=check_hetatm,
                        residue_indexes=eval_dirty,
                        hetatm_tree=hetatm_tree,
                        ca_tree=ca_tree,
                        disulfide_pairs=eval_ss_set,
                        excluded_hetatm_pairs=unfixable_het_pairs,
                        terminal_caps=caps,
                        res_max_r=res_max_r,
                        residue_aabbs=residue_aabbs,
                    )
                    for i0, i1 in cand_clashes:
                        if (i0, i1) in unfixable_ca_ca:
                            continue
                        o0 = owner_map.get(i0)
                        o1 = owner_map.get(i1) if i1 >= 0 else None
                        if o0 is not None:
                            scores[o0] += 1
                        if o1 is not None and o1 != o0:
                            scores[o1] += 1

                cand_pens = find_dirty_penetrations(
                    system,
                    ring_descriptors,
                    ring_neighbor_list,
                    eval_dirty,
                    reverse_index=ring_reverse_index,
                    disulfide_bonds=eval_disulfides,
                    return_all=True,
                    residue_aabbs=residue_aabbs,
                    peptide_linked=peptide_linked,
                )
                for p0, p1 in cand_pens:
                    r0 = ring_descriptors[p0].residue_index
                    o0 = owner_map.get(r0)
                    o1 = owner_map.get(p1) if p1 >= 0 else None
                    if o0 is not None:
                        scores[o0] += 3
                    if o1 is not None and o1 != o0:
                        scores[o1] += 3

                return scores, eval_disulfides, eval_ss_set, eval_ss_res_set

            def _score_unary_single(
                r: int, cutoff_sc: int, active_unattached_caps: set[int]
            ) -> int:
                sc = 3 * len(find_bond_length_errors(system, residue_indexes=[r]))
                if sc >= cutoff_sc:
                    return sc
                _, n_ch = find_incorrect_chiral_centers(system, residue_indexes=[r])
                sc += 3 * n_ch
                if sc >= cutoff_sc:
                    return sc
                if active_unattached_caps and r in active_unattached_caps:
                    sc += _score_cap_tether(r, active_unattached_caps)
                    if sc >= cutoff_sc:
                        return sc
                if check_peptide:
                    for p_i, n_i, _ in _find_refinement_peptide_errors(
                        system, residue_indexes=[r]
                    ):
                        if (p_i, n_i) not in unfixable_peptide_bonds:
                            sc += 3
                return sc

            def _follower_dirty_for(r: int) -> list[int]:
                if (
                    hydrogens_active
                    and r + 1 < num_residues
                    and system.chain_ids[r] == system.chain_ids[r + 1]
                    and (int(system.loc_types[r + 1]) & _NTER_FLAG) == 0
                    and RESIDUE_TYPE_DECODER[int(system.residue_types[r + 1])] != "PRO"
                    and (
                        bool(system.heavy_mask[r + 1])
                        or bool(system.hydrogen_mask[r + 1])
                        or bool(np.isfinite(system.hydrogen_coordinates[r + 1]).any())
                    )
                ):
                    return [r, r + 1]
                return [r]

            def _eval_already_synced_single(
                r: int,
                cur_disulfides: list[tuple[int, int]],
                cur_ss_set: set[tuple[int, int]],
                active_unattached_caps: set[int],
            ) -> int:
                sc = _score_unary_single(r, 10**9, active_unattached_caps)
                eval_dirty = _follower_dirty_for(r)
                owner_set = set(eval_dirty)
                if check_clashes:
                    cand_clashes = find_clashes(
                        system,
                        None,
                        check_hetatm=check_hetatm,
                        residue_indexes=eval_dirty,
                        hetatm_tree=hetatm_tree,
                        ca_tree=ca_tree,
                        disulfide_pairs=cur_ss_set,
                        excluded_hetatm_pairs=unfixable_het_pairs,
                        terminal_caps=caps,
                        res_max_r=res_max_r,
                        residue_aabbs=residue_aabbs,
                    )
                    for i0, i1 in cand_clashes:
                        if (i0, i1) in unfixable_ca_ca:
                            continue
                        if i0 in owner_set or (i1 >= 0 and i1 in owner_set):
                            sc += 1
                cand_pens = find_dirty_penetrations(
                    system,
                    ring_descriptors,
                    ring_neighbor_list,
                    eval_dirty,
                    reverse_index=ring_reverse_index,
                    disulfide_bonds=cur_disulfides,
                    return_all=True,
                    residue_aabbs=residue_aabbs,
                    peptide_linked=peptide_linked,
                )
                for p0, p1 in cand_pens:
                    r0 = ring_descriptors[p0].residue_index
                    if r0 in owner_set or (p1 >= 0 and p1 in owner_set):
                        sc += 3
                return sc

            active_res = list(masked_bad_indexes)
            best_total_active = 10**9
            best_active_coords: NDArray[np.float32] | None = None
            best_active_scores: dict[int, int] = {}
            best_active_k = -1
            best_active_cys_hg: NDArray[np.float32] | None = None
            best_active_ss: tuple[
                list[tuple[int, int]], set[tuple[int, int]], set[int]
            ] | None = None
            last_eval_k = -1

            for k in range(num_candidates):
                if not active_res:
                    break
                if cys_indices is not None and base_cys_hg is not None:
                    cur_hg = system.hydrogen_coordinates[cys_indices, _CYS_HG_SLOT]
                    diff_hg = ~np.isclose(cur_hg, base_cys_hg, equal_nan=True).all(axis=-1)
                    if np.any(diff_hg):
                        dirty_cys_partners.update(int(c) for c in cys_indices[diff_hg].tolist())
                    system.hydrogen_coordinates[cys_indices, _CYS_HG_SLOT] = base_cys_hg
                eval_local = [local_pos_map[r] for r in active_res]
                system.heavy_coordinates[active_res] = cand_coords[k, eval_local]
                scores, eval_disulfides, eval_ss_set, eval_ss_res_set = _eval_subset_scores(
                    active_res,
                    phase_disulfides,
                    phase_ss_set,
                    phase_ss_res_set,
                    dirty_cys_partners,
                    unattached_caps,
                )
                last_eval_k = k

                still_bad = [r for r in active_res if scores[r] > 0]
                if len(still_bad) < len(active_res):
                    # Progress made: newly clean residues are now frozen in system!
                    active_res = still_bad
                    best_active_scores = {r: scores[r] for r in active_res}
                    best_total_active = sum(best_active_scores.values())
                    best_active_k = k
                    best_active_coords = (
                        system.heavy_coordinates[active_res].copy() if active_res else None
                    )
                    phase_disulfides = eval_disulfides
                    phase_ss_set = eval_ss_set
                    phase_ss_res_set = eval_ss_res_set
                    best_active_ss = (phase_disulfides, phase_ss_set, phase_ss_res_set)
                    if cys_indices is not None and len(cys_indices) > 0:
                        base_cys_hg = system.hydrogen_coordinates[cys_indices, _CYS_HG_SLOT].copy()
                        best_active_cys_hg = base_cys_hg.copy()
                else:
                    tot_sc = sum(scores.values())
                    if tot_sc < best_total_active:
                        best_total_active = tot_sc
                        best_active_scores = dict(scores)
                        best_active_k = k
                        best_active_coords = system.heavy_coordinates[active_res].copy()
                        best_active_ss = (eval_disulfides, eval_ss_set, eval_ss_res_set)
                        if cys_indices is not None and len(cys_indices) > 0:
                            best_active_cys_hg = (
                                system.hydrogen_coordinates[cys_indices, _CYS_HG_SLOT].copy()
                            )

            # Restore best snapshot for any remaining active residues before coordinate descent
            if active_res:
                if last_eval_k != best_active_k and best_active_coords is not None:
                    if cys_indices is not None and best_active_cys_hg is not None:
                        cur_hg = system.hydrogen_coordinates[cys_indices, _CYS_HG_SLOT]
                        diff_hg = ~np.isclose(cur_hg, best_active_cys_hg, equal_nan=True).all(
                            axis=-1
                        )
                        if np.any(diff_hg):
                            dirty_cys_partners.update(
                                int(c) for c in cys_indices[diff_hg].tolist()
                            )
                        system.hydrogen_coordinates[cys_indices, _CYS_HG_SLOT] = best_active_cys_hg
                    system.heavy_coordinates[active_res] = best_active_coords
                    if best_active_ss is not None:
                        phase_disulfides, phase_ss_set, phase_ss_res_set = best_active_ss
                    _sync_pose_state(
                        active_res,
                        phase_ss_set,
                        phase_disulfides,
                        phase_ss_res_set,
                        dirty_cys_partners,
                    )
                elif best_active_ss is not None:
                    phase_disulfides, phase_ss_set, phase_ss_res_set = best_active_ss

                cur_scores: dict[int, int] = dict(best_active_scores)
                chosen_k: dict[int, int] = dict.fromkeys(active_res, best_active_k)

                # Phase 2: Partition into independent spatial/topological clusters and run
                # single-residue coordinate-descent recombination across the K pre-sampled poses
                # with two-stage short-circuiting.
                components = _partition_independent_components(
                    system, active_res, phase_ss_set, cutoff=16.0
                )
                score_stale: set[int] = set()
                for comp in components:
                    if len(comp) > 24:
                        continue
                    comp_active = list(comp)
                    for _sweep in range(2):
                        if not comp_active:
                            break
                        improved_any = False
                        for r in list(comp_active):
                            r_is_cys = has_any_cys and int(system.residue_types[r]) == _CYS_TYPE
                            if r_is_cys:
                                cur_disulfides = detect_disulfide_bonds(system)
                                cur_ss_set = set(cur_disulfides)
                                cur_ss_res_set = {x for pair in cur_ss_set for x in pair}
                            else:
                                cur_disulfides = phase_disulfides
                                cur_ss_set = phase_ss_set
                                cur_ss_res_set = phase_ss_res_set

                            if r in score_stale:
                                cur_sc = _eval_already_synced_single(
                                    r, cur_disulfides, cur_ss_set, unattached_caps
                                )
                                cur_scores[r] = cur_sc
                                score_stale.discard(r)
                            else:
                                cur_sc = cur_scores[r]

                            if cur_sc == 0:
                                comp_active.remove(r)
                                continue

                            lpos = local_pos_map[r]
                            cur_k = chosen_k.get(r, -1)
                            cur_pose = system.heavy_coordinates[r].copy()
                            cur_cys_hg = (
                                system.hydrogen_coordinates[cys_indices, _CYS_HG_SLOT].copy()
                                if r_is_cys and cys_indices is not None and len(cys_indices) > 0
                                else None
                            )

                            best_r_sc = cur_sc
                            best_r_k = cur_k
                            best_r_pose = cur_pose
                            best_r_cys_hg = cur_cys_hg
                            last_written_k = cur_k
                            last_synced_k = cur_k
                            dirty_cys_partners.clear()
                            touched_cys_partners: set[int] = set()

                            for k in range(num_candidates):
                                if k == cur_k:
                                    continue
                                system.heavy_coordinates[r] = cand_coords[k, lpos]
                                last_written_k = k

                                # Stage 1: Heavy-atom unary geometry short-circuit BEFORE OXT/H/AABBs/clashes/pens
                                partial_sc = _score_unary_single(r, best_r_sc, unattached_caps)
                                if partial_sc >= best_r_sc:
                                    continue

                                # Stage 2: OXT + H + descriptors + AABBs + res_max_r + clashes
                                if r_is_cys and cys_indices is not None and cur_cys_hg is not None:
                                    cur_hg = system.hydrogen_coordinates[
                                        cys_indices, _CYS_HG_SLOT
                                    ]
                                    diff_hg = ~np.isclose(
                                        cur_hg, cur_cys_hg, equal_nan=True
                                    ).all(axis=-1)
                                    if np.any(diff_hg):
                                        dirty_cys_partners.update(
                                            int(c) for c in cys_indices[diff_hg].tolist()
                                        )
                                    system.hydrogen_coordinates[cys_indices, _CYS_HG_SLOT] = (
                                        cur_cys_hg
                                    )
                                (
                                    eval_dirty,
                                    owner_map,
                                    eval_disulfides,
                                    eval_ss_set,
                                    _eval_ss_res_set,
                                ) = _sync_pose_state(
                                    [r],
                                    cur_ss_set,
                                    cur_disulfides,
                                    cur_ss_res_set,
                                    dirty_cys_partners,
                                )
                                if dirty_cys_partners:
                                    touched_cys_partners.update(dirty_cys_partners)
                                last_synced_k = k

                                if check_clashes:
                                    cand_clashes = find_clashes(
                                        system,
                                        None,
                                        check_hetatm=check_hetatm,
                                        residue_indexes=eval_dirty,
                                        hetatm_tree=hetatm_tree,
                                        ca_tree=ca_tree,
                                        disulfide_pairs=eval_ss_set,
                                        excluded_hetatm_pairs=unfixable_het_pairs,
                                        terminal_caps=caps,
                                        res_max_r=res_max_r,
                                        residue_aabbs=residue_aabbs,
                                    )
                                    for i0, i1 in cand_clashes:
                                        if (i0, i1) in unfixable_ca_ca:
                                            continue
                                        if i0 in owner_map or (i1 >= 0 and i1 in owner_map):
                                            partial_sc += 1
                                if partial_sc >= best_r_sc:
                                    continue

                                # Stage 3: Single-residue penetration fast path
                                cand_pens = find_dirty_penetrations(
                                    system,
                                    ring_descriptors,
                                    ring_neighbor_list,
                                    eval_dirty,
                                    reverse_index=ring_reverse_index,
                                    disulfide_bonds=eval_disulfides,
                                    return_all=True,
                                    residue_aabbs=residue_aabbs,
                                    peptide_linked=peptide_linked,
                                )
                                for p0, p1 in cand_pens:
                                    r0 = ring_descriptors[p0].residue_index
                                    if r0 in owner_map or (p1 >= 0 and p1 in owner_map):
                                        partial_sc += 3

                                if partial_sc < best_r_sc:
                                    best_r_sc = partial_sc
                                    best_r_k = k
                                    best_r_pose = system.heavy_coordinates[r].copy()
                                    best_r_cys_hg = (
                                        system.hydrogen_coordinates[
                                            cys_indices, _CYS_HG_SLOT
                                        ].copy()
                                        if (
                                            r_is_cys
                                            and cys_indices is not None
                                            and len(cys_indices) > 0
                                        )
                                        else None
                                    )
                                    improved_any = True
                                    if best_r_sc == 0:
                                        break

                            if last_written_k != best_r_k:
                                system.heavy_coordinates[r] = best_r_pose
                            if last_synced_k != best_r_k:
                                if (
                                    r_is_cys
                                    and cys_indices is not None
                                    and best_r_cys_hg is not None
                                ):
                                    cur_hg = system.hydrogen_coordinates[
                                        cys_indices, _CYS_HG_SLOT
                                    ]
                                    diff_hg = ~np.isclose(
                                        cur_hg, best_r_cys_hg, equal_nan=True
                                    ).all(axis=-1)
                                    if np.any(diff_hg):
                                        touched_cys_partners.update(
                                            int(c) for c in cys_indices[diff_hg].tolist()
                                        )
                                    system.hydrogen_coordinates[cys_indices, _CYS_HG_SLOT] = (
                                        best_r_cys_hg
                                    )
                                _sync_pose_state(
                                    [r],
                                    cur_ss_set,
                                    cur_disulfides,
                                    cur_ss_res_set,
                                    touched_cys_partners,
                                )
                            dirty_cys_partners.clear()

                            if best_r_k != cur_k:
                                cur_scores[r] = best_r_sc
                                chosen_k[r] = best_r_k
                                score_stale.update(comp_active)
                                score_stale.discard(r)
                                if r_is_cys:
                                    phase_disulfides = detect_disulfide_bonds(system)
                                    phase_ss_set = set(phase_disulfides)
                                    phase_ss_res_set = {x for pair in phase_ss_set for x in pair}
                            if best_r_sc == 0:
                                comp_active.remove(r)
                        if not improved_any:
                            break

        if not already_synced_end:
            # Always keep C-terminal OXT up to date even when hydrogens are inactive
            place_oxt_atoms(system, residue_indexes=masked_bad_indexes, terminal_caps=caps)

            if hydrogens_active:
                updated_h_residues = update_hydrogen_coordinates(
                    system,
                    residue_indexes=masked_bad_indexes,
                    place_oxt=False,
                    terminal_caps=caps,
                )
                dirty_indexes = sorted(set(masked_bad_indexes) | set(updated_h_residues))
            else:
                dirty_indexes = sorted(resampled_set)

            update_ring_descriptors(
                system,
                ring_descriptors,
                residue_indexes=masked_bad_indexes,
                ring_descs_by_res=ring_descs_by_res,
            )

        fix_mask.fill(False)
        iterations += 1

        if keep_intermediate and output_path is not None and write_intermediate is not None:
            write_intermediate(system, _iter_suffix(iterations))

    final_peptide_errors = find_peptide_geometry_errors(system) if check_peptide else []
    final_peptide_score = (
        (len(final_peptide_errors) / num_peptide_bonds * 100.0)
        if num_peptide_bonds > 0
        else 0.0
    )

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
        num_peptide_errors=len(final_peptide_errors),
        num_bond_errors=len(bond_errors),
        ring_score_pct=round(ring_score, 3),
        clash_score_pct=round(clash_score, 3),
        chirality_score_pct=round(chirality_score, 3),
        peptide_score_pct=round(final_peptide_score, 3),
        bond_score_pct=round(bond_score, 3),
        disulfide_bonds=disulfides,
        penetrations=[(ring_descriptors[p[0]].residue_index, p[1]) for p in penetrations],
        clashes=clashes,
        unfixable_ca_clashes=sorted(unfixable_ca_clashes),
        chirality_errors=incorrect_chiral_centers,
        peptide_errors=final_peptide_errors,
        bond_errors=bond_errors,
    )

    converged = (
        report.total_artifacts == 0
        and len(unfixable_isolated_res) == 0
        and len(unfixable_peptide_bonds) == 0
    )

    if config.strict and not converged:
        raise RefinementError(
            f"Refinement reached max_iterations={max_iters} with {report.total_artifacts} "
            f"unresolved artifact(s) (clashes={report.num_clashes}, "
            f"penetrations={report.num_ring_penetrations}, "
            f"chirality={report.num_chirality_errors}, peptide={report.num_peptide_errors}, "
            f"bond={report.num_bond_errors})."
        )

    return iterations, converged, report


__all__ = [
    "BackmapReport",
    "QualityReport",
    "build_guidance_fn",
    "check_quality",
    "run_refinement",
]
