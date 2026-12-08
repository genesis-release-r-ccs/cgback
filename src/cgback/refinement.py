"""Structure validation, structured reports, obstacle-guided diffusion, and iterative refinement."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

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
from cgback.exceptions import InputFileError, RefinementError

if TYPE_CHECKING:
    import torch
    from scipy.spatial import cKDTree
    from torch import Tensor

    from cgback.dataloader import GraphDataloaderItem
    from cgback.diffuser import Diffuser, GuidanceFn
from cgback.hydrogen import (
    calculate_num_chiral_centers,
    calculate_num_peptide_bonds,
    find_bond_length_errors,
    find_incorrect_chiral_centers,
    find_peptide_geometry_errors,
    find_unfixable_peptide_bonds,
    place_oxt_atoms,
    sync_cys_hg_for_residues,
    update_hydrogen_coordinates,
)
from cgback.penetration import (
    RingDescriptor,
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
    HEAVY_ATOM_TYPE_ENCODER,
    HYDROGEN_ATOM_TYPE_ENCODER,
    LOC_TYPE_ENCODER,
    RESIDUE_TYPE_DECODER,
    RESIDUE_TYPE_ENCODER,
    TerminalCaps,
    detect_disulfide_bonds,
    detect_terminal_caps,
    find_isolated_single_residues,
    peptide_linked_mask,
)

_CA_SLOT = BACKBONE_ATOM_TYPE_ENCODER["CA"]
_N_SLOT = BACKBONE_ATOM_TYPE_ENCODER["N"]
_C_SLOT = BACKBONE_ATOM_TYPE_ENCODER["C"]
_SG_SLOT = HEAVY_ATOM_TYPE_ENCODER["CYS"]["SG"]
_SG_LOC = _SG_SLOT - 2  # Local target layout: 0=N, 1=C, 2=O, 3=CB, 4=SG
_CYS_TYPE = RESIDUE_TYPE_ENCODER["CYS"]
_CYS_HG_SLOT = HYDROGEN_ATOM_TYPE_ENCODER["CYS"]["HG"]
_CTER_FLAG = LOC_TYPE_ENCODER["CTER"]
_NTER_FLAG = LOC_TYPE_ENCODER["NTER"]

RefinementCallback = Callable[[dict[str, Any]], None]


def _write_json_dict(data: dict[str, Any], path: str | Path) -> Path:
    out = Path(path)
    out.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return out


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
        return _write_json_dict(self.to_dict(), path)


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
        return _write_json_dict(self.to_dict(), path)


def _is_worse_quality(candidate: QualityReport, current: QualityReport | None) -> bool:
    if current is None:
        return True
    return (
        candidate.total_artifacts + candidate.num_unfixable_ca_clashes,
        candidate.num_unfixable_ca_clashes,
    ) >= (
        current.total_artifacts + current.num_unfixable_ca_clashes,
        current.num_unfixable_ca_clashes,
    )


def _compute_quality_metrics(
    num_residues: int,
    num_ring_res: int,
    num_chiral_centers: int,
    num_peptide_bonds: int,
    ring_descriptors: list[RingDescriptor],
    penetrations: Sequence[tuple[int, int]],
    clashes: Sequence[tuple[int, int]],
    num_chiral_bad: int,
    peptide_errs: Sequence[tuple[int, int, str]],
    bond_errs: Sequence[tuple[int, str]],
) -> tuple[int, int, int, float, float, float, float, float]:
    bad_rings = len({ring_descriptors[p[0]].residue_index for p in penetrations})
    bad_clash_res = len({idx for pair in clashes for idx in pair if idx >= 0})
    bad_bond_res = len({r_idx for r_idx, _ in bond_errs})
    return (
        bad_rings,
        bad_clash_res,
        bad_bond_res,
        (bad_rings / num_ring_res * 100.0) if num_ring_res > 0 else 0.0,
        (bad_clash_res / num_residues * 100.0) if num_residues > 0 else 0.0,
        (num_chiral_bad / num_chiral_centers * 100.0) if num_chiral_centers > 0 else 0.0,
        (len(peptide_errs) / num_peptide_bonds * 100.0) if num_peptide_bonds > 0 else 0.0,
        (bad_bond_res / num_residues * 100.0) if num_residues > 0 else 0.0,
    )


def _build_quality_report(
    system: System,
    *,
    ring_descriptors: list[RingDescriptor],
    num_ring_res: int,
    num_chiral_centers: int,
    num_peptide_bonds: int,
    disulfides: list[tuple[int, int]],
    penetrations: list[tuple[int, int]],
    clashes: list[tuple[int, int]],
    unfixable_ca_clashes: Sequence[tuple[int, int]] | set[tuple[int, int]],
    chiral_errs: list[tuple[int, str]],
    peptide_errs: list[tuple[int, int, str]],
    bond_errs: list[tuple[int, str]],
) -> QualityReport:
    n = len(system)
    num_chiral_bad = len(chiral_errs)
    _, _, _, ring_sc, clash_sc, chiral_sc, pep_sc, bond_sc = _compute_quality_metrics(
        n,
        num_ring_res,
        num_chiral_centers,
        num_peptide_bonds,
        ring_descriptors,
        penetrations,
        clashes,
        num_chiral_bad,
        peptide_errs,
        bond_errs,
    )
    return QualityReport(
        num_residues=n,
        num_chains=system.num_chains,
        num_heavy_atoms=system.num_heavy_atoms,
        num_hydrogen_atoms=system.num_hydrogen_atoms,
        num_hetatm_records=len(system.hetatm_records) if system.hetatm_records else 0,
        num_disulfide_bonds=len(disulfides),
        num_ring_penetrations=len(penetrations),
        num_clashes=len(clashes),
        num_unfixable_ca_clashes=len(unfixable_ca_clashes),
        num_chirality_errors=num_chiral_bad,
        num_peptide_errors=len(peptide_errs),
        num_bond_errors=len(bond_errs),
        ring_score_pct=round(ring_sc, 3),
        clash_score_pct=round(clash_sc, 3),
        chirality_score_pct=round(chiral_sc, 3),
        peptide_score_pct=round(pep_sc, 3),
        bond_score_pct=round(bond_sc, 3),
        disulfide_bonds=disulfides,
        penetrations=[(ring_descriptors[p[0]].residue_index, p[1]) for p in penetrations],
        clashes=clashes,
        unfixable_ca_clashes=sorted(unfixable_ca_clashes),
        chirality_errors=chiral_errs,
        peptide_errors=peptide_errs,
        bond_errors=bond_errs,
    )


def _default_ca_tree(system: System, ca_tree: cKDTree | None) -> cKDTree | None:
    if ca_tree is not None:
        return ca_tree
    ca = np.ascontiguousarray(system.heavy_coordinates[:, _CA_SLOT, :], dtype=np.float32)
    if not np.isfinite(ca).all():
        return None
    from scipy.spatial import cKDTree

    return cKDTree(ca)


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
    if len(system) == 0:
        return QualityReport()

    ca_tree = _default_ca_tree(system, ca_tree)
    disulfides = detect_disulfide_bonds(system)
    ss_set = set(disulfides)
    caps = terminal_caps if terminal_caps is not None else detect_terminal_caps(system)

    ring_res = find_residues_with_rings(system)
    ring_nbrs = build_ring_neighbor_list(system, ring_res, ca_tree=ca_tree)
    ring_descs = initialize_ring_descriptors(system, ring_res)
    penetrations = find_penetrations(
        system, ring_descs, ring_nbrs, disulfide_bonds=disulfides, return_all=True
    )

    chiral_errs, _ = find_incorrect_chiral_centers(system)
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
            system, ca_tree=ca_tree, hetatm_tree=het_tree,
            check_hetatm=check_hetatm, terminal_caps=caps,
        )
        if check_clashes
        else set()
    )
    unfixable_ca_ca = {c for c in unfixable_set if c[1] >= 0}
    all_clashes = (
        find_clashes(
            system, check_hetatm=check_hetatm, hetatm_tree=het_tree, ca_tree=ca_tree,
            disulfide_pairs=ss_set, excluded_hetatm_pairs=unfixable_het_pairs, terminal_caps=caps,
        )
        if check_clashes
        else []
    )
    fixable_clashes = [c for c in all_clashes if c not in unfixable_ca_ca]

    peptide_errs = find_peptide_geometry_errors(system) if check_peptide_geometry else []
    bond_errs = find_bond_length_errors(system) if check_bond_lengths else []

    return _build_quality_report(
        system, ring_descriptors=ring_descs, num_ring_res=len(ring_res),
        num_chiral_centers=num_chiral_total, num_peptide_bonds=calculate_num_peptide_bonds(system),
        disulfides=disulfides, penetrations=penetrations, clashes=fixable_clashes,
        unfixable_ca_clashes=unfixable_set, chiral_errs=chiral_errs,
        peptide_errs=peptide_errs, bond_errs=bond_errs,
    )


def _append_fixed_tether(
    node_idx: int,
    anchor_pt: NDArray[np.float32],
    ref_pt: NDArray[np.float32],
    ca_center: NDArray[np.float32],
    tether_node_idxs: list[int],
    tether_anchor_pts: list[NDArray[np.float32]],
) -> None:
    if (
        np.isfinite(ref_pt).all()
        and np.isfinite(anchor_pt).all()
        and float(np.sum((ref_pt - ca_center) ** 2)) <= 25.0
    ):
        tether_node_idxs.append(node_idx)
        tether_anchor_pts.append((anchor_pt - ca_center).astype(np.float32))


def _to_dev_tiled(
    arr: NDArray[Any] | None,
    device: torch.device,
    non_blocking: bool,
    copy_offsets: Tensor | None,
    eff_copies: int,
    tile_mode: str,
) -> Tensor | None:
    if arr is None:
        return None
    import torch

    t = torch.from_numpy(arr).to(device, non_blocking=non_blocking)
    if eff_copies <= 1:
        return t
    if tile_mode == "offset":
        assert copy_offsets is not None
        return (t.unsqueeze(0) + copy_offsets.unsqueeze(1)).reshape(-1)
    if tile_mode == "repeat1d":
        return t.repeat(eff_copies)
    if tile_mode == "repeat2d":
        return t.repeat(eff_copies, 1)
    return t


def _is_pep_linked(system: System, r_prev: int, r_next: int) -> bool:
    return (
        system.chain_ids[r_prev] == system.chain_ids[r_next]
        and (int(system.loc_types[r_prev]) & _CTER_FLAG) == 0
        and (int(system.loc_types[r_next]) & _NTER_FLAG) == 0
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
    """Build an analytical repulsion + peptide-tether guidance callback for late denoising."""
    if strength <= 0.0 or len(batch_res_indices) == 0:
        return None

    import torch

    num_h_list = batch.num_h.tolist()
    num_u_list = batch.num_u.tolist()
    n_res_sys = len(system)

    single_len = (
        len(batch_res_indices) // num_copies
        if num_copies > 1 and len(batch_res_indices) % num_copies == 0
        else 0
    )
    eff_copies = num_copies if single_len > 0 else 1
    single_res_indices = batch_res_indices[:single_len] if eff_copies > 1 else batch_res_indices
    single_num_h = num_h_list[:single_len] if eff_copies > 1 else num_h_list
    single_num_u = num_u_list[:single_len] if eff_copies > 1 else num_u_list

    batch_res_set = set(single_res_indices)
    ss_set = disulfide_pairs if disulfide_pairs is not None else set(detect_disulfide_bonds(system))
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
            from scipy.spatial import cKDTree

            ca_tree = cKDTree(np.ascontiguousarray(ca_all[valid_ca_mask], dtype=np.float32))

    # Single batched cKDTree query per call (query r=13.0 when len>=2 and filter d2<=81.0 for 9 A)
    single_res_arr = np.asarray(single_res_indices, dtype=np.intp)
    single_cas = ca_all[single_res_arr]
    single_ca_fin: NDArray[np.bool_] = np.asarray(np.isfinite(single_cas).all(axis=-1), dtype=bool)
    fin_positions = np.flatnonzero(single_ca_fin)
    nbrs_9_by_pos: dict[int, list[int]] = {}
    nbrs_13_by_pos: dict[int, list[int]] = {}
    if ca_tree is not None and len(fin_positions) > 0:
        fin_cas = single_cas[fin_positions]
        use_13 = len(single_res_indices) >= 2
        q_res = ca_tree.query_ball_point(fin_cas, r=13.0 if use_13 else 9.0)
        for pos, nbrs in zip(fin_positions.tolist(), q_res, strict=True):
            if not use_13:
                nbrs_9_by_pos[pos] = nbrs
                continue
            nbrs_13_by_pos[pos] = nbrs
            if nbrs:
                nb_arr = np.asarray(nbrs, dtype=np.intp)
                nb_sys = valid_ca_indices[nb_arr] if valid_ca_indices is not None else nb_arr
                diff = ca_all[nb_sys] - single_cas[pos]
                nbrs_9_by_pos[pos] = nb_arr[np.sum(diff * diff, axis=-1) <= 81.0].tolist()
            else:
                nbrs_9_by_pos[pos] = []

    het_nbrs_by_pos: dict[int, list[int]] = {}
    if hetatm_tree is not None and len(fin_positions) > 0:
        qh = hetatm_tree[0].query_ball_point(single_cas[fin_positions], r=9.0)
        het_nbrs_by_pos = {
            pos: hcands for pos, hcands in zip(fin_positions.tolist(), qh, strict=True) if hcands
        }

    valid_slots_cache: dict[int, NDArray[np.intp]] = {}
    obs_tgt_idx_parts: list[NDArray[np.int64]] = []
    obs_pt_idx_parts: list[NDArray[np.int64]] = []
    obs_cloud_parts: list[NDArray[np.float32]] = []
    obs_cloud_cursor = 0

    tether_node_idxs: list[int] = []
    tether_anchor_pts: list[NDArray[np.float32]] = []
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

            for nb in nbrs_9_by_pos.get(pos, ()):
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

                is_prev = nb_i == res_idx - 1 and _is_pep_linked(system, nb_i, res_idx)
                is_next = nb_i == res_idx + 1 and _is_pep_linked(system, res_idx, nb_i)
                ss_pair = (res_idx, nb_i) if res_idx < nb_i else (nb_i, res_idx)
                is_ss = bool(ss_set) and (ss_pair in ss_set)

                if not (is_prev or is_next or is_ss):
                    local_unmasked_pts.append(obs_pts)
                else:
                    obs_slots_list = [_CA_SLOT] if obs_slots_arr is None else obs_slots_arr.tolist()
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
                        slots = res_excl_slots.get(int(orig_het_map[c_idx]))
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
                t_rel, o_col = np.nonzero(np.concatenate(local_masked_excl, axis=1))
                if len(t_rel) > 0:
                    obs_cloud_parts.append(m_cloud)
                    obs_tgt_idx_parts.append((t_rel + offset).astype(np.int64, copy=False))
                    obs_pt_idx_parts.append((o_col + obs_cloud_cursor).astype(np.int64, copy=False))
                    obs_cloud_cursor += len(m_cloud)

        # Fixed (or cross-batch) peptide-bond and terminal-cap anchors (N=offset, C=offset+1)
        if ca_is_finite:
            for tgt_off, nbr_idx, slot in ((0, res_idx - 1, _C_SLOT), (1, res_idx + 1, _N_SLOT)):
                if 0 <= nbr_idx < n_res_sys and nbr_idx not in batch_res_set:
                    r_prev, r_next = (nbr_idx, res_idx) if tgt_off == 0 else (res_idx, nbr_idx)
                    if _is_pep_linked(system, r_prev, r_next):
                        _append_fixed_tether(
                            offset + tgt_off, heavy_all[nbr_idx, slot], ca_all[nbr_idx],
                            ca_center, tether_node_idxs, tether_anchor_pts,
                        )
            if system.hetatm_records:
                for slot_off, cap_map, min_h in ((0, caps.ace_c_idx, 1), (1, caps.nme_n_idx, 2)):
                    if n_h >= min_h and res_idx in cap_map:
                        rec = system.hetatm_records[cap_map[res_idx]]
                        pt = np.array([rec.x, rec.y, rec.z], dtype=np.float32)
                        _append_fixed_tether(
                            offset + slot_off, pt, pt, ca_center, tether_node_idxs, tether_anchor_pts
                        )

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
            ca1 = single_cas[pos]
            for nb in nbrs_13_by_pos.get(pos, ()):
                r2 = int(valid_ca_indices[nb]) if valid_ca_indices is not None else int(nb)
                if r2 <= r1 or r2 not in batch_res_set or (r1, r2) in seen_pairs:
                    continue
                seen_pairs.add((r1, r2))
                lo1, hi1, ca1_np = res_spans_np[r1]
                lo2, hi2, ca2_np = res_spans_np[r2]
                is_linked = r2 == r1 + 1 and _is_pep_linked(system, r1, r2)
                is_disulfide = (r1, r2) in ss_set
                n1, n2 = hi1 - lo1, hi2 - lo2
                if n1 > 0 and n2 > 0:
                    dca12 = (ca1_np - ca2_np).astype(np.float32)
                    if not is_linked and not is_disulfide:
                        cp_n1_parts.append(np.repeat(np.arange(lo1, hi1, dtype=np.int64), n2))
                        cp_n2_parts.append(np.tile(np.arange(lo2, hi2, dtype=np.int64), n1))
                        cp_dca_parts.append(np.broadcast_to(dca12, (n1 * n2, 3)).copy())
                    else:
                        cmask = np.ones((n1, n2), dtype=bool)
                        if is_linked:
                            if n1 > 1 and n2 > 0:
                                cmask[1, 0] = False  # C[r1] - N[r2] (1-2)
                            if n1 > 2 and n2 > 0:
                                cmask[2, 0] = False  # O[r1] - N[r2] (1-3)
                            if RESIDUE_TYPE_DECODER[int(system.residue_types[r2])] == "PRO" and n1 > 1 and n2 > 5:
                                cmask[1, 5] = False  # C[r1] - CD[PRO r2] (1-3)
                        if is_disulfide and n1 > _SG_LOC and n2 > _SG_LOC:
                            cmask[_SG_LOC, _SG_LOC] = False  # SG[r1] - SG[r2]
                        i_rel, j_rel = np.nonzero(cmask)
                        if len(i_rel) > 0:
                            cp_n1_parts.append((lo1 + i_rel).astype(np.int64, copy=False))
                            cp_n2_parts.append((lo2 + j_rel).astype(np.int64, copy=False))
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
    raw_specs: list[tuple[NDArray[Any] | None, str]] = [
        (np.concatenate(obs_tgt_idx_parts, axis=0) if obs_tgt_idx_parts else None, "offset"),
        (np.concatenate(obs_pt_idx_parts, axis=0) if obs_pt_idx_parts else None, "repeat1d"),
        (np.concatenate(obs_cloud_parts, axis=0) if obs_cloud_parts else None, "none"),
        (np.concatenate(cp_n1_parts, axis=0) if cp_n1_parts else None, "offset"),
        (np.concatenate(cp_n2_parts, axis=0) if cp_n2_parts else None, "offset"),
        (np.concatenate(cp_dca_parts, axis=0) if cp_dca_parts else None, "repeat2d"),
        (np.asarray(tether_node_idxs, dtype=np.int64) if tether_node_idxs else None, "offset"),
        (np.stack(tether_anchor_pts, axis=0) if tether_anchor_pts else None, "repeat2d"),
        (np.asarray(cpep_c_idxs, dtype=np.int64) if cpep_c_idxs else None, "offset"),
        (np.asarray(cpep_n_idxs, dtype=np.int64) if cpep_n_idxs else None, "offset"),
        (np.stack(cpep_dca_list, axis=0) if cpep_dca_list else None, "repeat2d"),
    ]
    (
        obs_tgt_t, obs_pt_idx_t, obs_cloud_t, cp_n1_t, cp_n2_t, cp_dca_t,
        tether_idx_t, tether_pts_t, cpep_c_t, cpep_n_t, cpep_dca_t,
    ) = [
        _to_dev_tiled(arr, device, non_blocking, copy_offsets, eff_copies, mode)
        for arr, mode in raw_specs
    ]

    def _guidance(x0_hat: Tensor, xw_next: Tensor, step: int, mask: Tensor) -> Tensor:
        if step > start_step or step < min_step:
            return xw_next

        step_scale = strength * (step / float(start_step))
        delta = torch.zeros_like(xw_next)

        # 1. Repulsion from fixed neighboring heavy atoms, fixed CAs & HETATM obstacles
        if obs_tgt_t is not None and obs_cloud_t is not None and obs_pt_idx_t is not None:
            diff = x0_hat[obs_tgt_t] - obs_cloud_t[obs_pt_idx_t]
            inv_dist = torch.rsqrt(torch.sum(diff * diff, dim=-1) + 1e-8)
            coeff = step_scale * (obstacle_cutoff * inv_dist - 1.0).clamp(min=0.0)
            delta.index_add_(0, obs_tgt_t, coeff.unsqueeze(-1) * diff)

        # 2. Coupled mutual repulsion between simultaneously resampled neighbors
        if cp_n1_t is not None and cp_n2_t is not None and cp_dca_t is not None:
            diff = x0_hat[cp_n1_t] - x0_hat[cp_n2_t] + cp_dca_t
            inv_dist = torch.rsqrt(torch.sum(diff * diff, dim=-1) + 1e-8)
            coeff = (0.5 * step_scale) * (obstacle_cutoff * inv_dist - 1.0).clamp(min=0.0)
            force = coeff.unsqueeze(-1) * diff
            delta.index_add_(0, cp_n1_t, force)
            delta.index_add_(0, cp_n2_t, -force)

        # 3. Fixed peptide-bond tethers
        if tether_idx_t is not None and tether_pts_t is not None:
            diff = tether_pts_t - x0_hat[tether_idx_t]
            d2 = torch.sum(diff * diff, dim=-1, keepdim=True) + 1e-8
            inv_dist = torch.rsqrt(d2)
            active = ((d2 * inv_dist - 1.33).abs() > fixed_pep_tol).to(diff.dtype)
            pull = ((0.5 * step_scale * pep_boost) * active * (1.0 - 1.33 * inv_dist)) * diff
            delta.index_add_(0, tether_idx_t, pull)

        # 4. Coupled peptide-bond tethers between adjacent resampled residues
        if cpep_c_t is not None and cpep_n_t is not None and cpep_dca_t is not None:
            diff = x0_hat[cpep_n_t] - x0_hat[cpep_c_t] + cpep_dca_t
            d2 = torch.sum(diff * diff, dim=-1, keepdim=True) + 1e-8
            inv_dist = torch.rsqrt(d2)
            active = ((d2 * inv_dist - 1.33).abs() > coupled_pep_tol).to(delta.dtype)
            nudge = ((0.5 * step_scale * pep_boost) * active * (1.0 - 1.33 * inv_dist)) * diff
            delta.index_add_(0, cpep_c_t, nudge)
            delta.index_add_(0, cpep_n_t, -nudge)

        inv_norm = torch.rsqrt(torch.sum(delta * delta, dim=-1, keepdim=True) + 1e-12)
        clamp_ratio = (max_step_norm * inv_norm).clamp(max=1.0)
        return xw_next + (delta * clamp_ratio) * mask

    _guidance._start_step = start_step  # type: ignore[attr-defined]
    _guidance._min_step = min_step  # type: ignore[attr-defined]
    return _guidance


def _find_refinement_peptide_errors(
    system: System,
    *,
    residue_indexes: Sequence[int] | None = None,
    peptide_linked: NDArray[np.bool_] | None = None,
) -> list[tuple[int, int, str]]:
    """Use a 0.005 A PDB-rounding margin for mutable peptide bonds, canonical bounds for fixed ones."""
    candidates = find_peptide_geometry_errors(
        system,
        residue_indexes=residue_indexes,
        min_cn=1.155,
        max_cn=1.545,
        peptide_linked=peptide_linked,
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
                        system, residue_indexes=residue_indexes, peptide_linked=peptide_linked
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
        if (ia := pos_of.get(a)) is not None and (ib := pos_of.get(b)) is not None:
            _union(ia, ib)

    # Group CA=NaN residues and CA-CA <= cutoff pairs
    ca = system.heavy_coordinates[np.asarray(res, dtype=np.intp), _CA_SLOT]
    fin_mask: NDArray[np.bool_] = np.asarray(np.isfinite(ca).all(axis=-1), dtype=bool)
    nan_pos = np.flatnonzero(~fin_mask)
    if len(nan_pos) > 1:
        for p in nan_pos[1:].tolist():
            _union(int(nan_pos[0]), int(p))

    fin_pos = np.flatnonzero(fin_mask)
    if len(fin_pos) >= 2:
        fin_ca = ca[fin_pos]
        if m > 32:
            from scipy.spatial import cKDTree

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


def _detect_ss_state(
    system: System,
) -> tuple[list[tuple[int, int]], set[tuple[int, int]], set[int]]:
    disulfides = detect_disulfide_bonds(system)
    ss_set = set(disulfides)
    return disulfides, ss_set, {r for pair in ss_set for r in pair}


class _RefinementEvaluator:
    """Encapsulates cached incremental geometry/topology state and pose-scoring helpers."""

    def __init__(
        self,
        system: System,
        *,
        caps: TerminalCaps,
        ca_tree: cKDTree | None,
        hetatm_tree: tuple[cKDTree, NDArray[np.float32]] | None,
        check_clashes: bool,
        check_hetatm: bool,
        check_peptide: bool,
        hydrogens_active: bool,
        initial_heavy_mask: NDArray[np.bool_],
        ring_residue_idxs: list[int],
        ring_neighbor_list: NDArray[np.int32],
        ring_descriptors: list[RingDescriptor],
        unfixable_het_pairs: set[tuple[int, int]],
        unfixable_ca_clashes: set[tuple[int, int]],
        unfixable_peptide_bonds: set[tuple[int, int]],
    ) -> None:
        self.system = system
        self.num_residues = len(system)
        self.caps = caps
        self.ca_tree = ca_tree
        self.hetatm_tree = hetatm_tree
        self.check_clashes = check_clashes
        self.check_hetatm = check_hetatm
        self.check_peptide = check_peptide
        self.hydrogens_active = hydrogens_active
        self.initial_heavy_mask = initial_heavy_mask
        self.has_any_cys = bool(np.any(system.residue_types == _CYS_TYPE))
        self.cys_indices: NDArray[np.intp] | None = (
            np.flatnonzero(system.residue_types == _CYS_TYPE) if self.has_any_cys else None
        )

        self.ring_residue_idxs = ring_residue_idxs
        self.ring_neighbor_list = ring_neighbor_list
        self.ring_descriptors = ring_descriptors
        self.ring_descs_by_res = build_ring_descs_by_res(ring_descriptors)
        self.ring_reverse_index = build_ring_reverse_index(
            self.num_residues, ring_descriptors, ring_neighbor_list
        )
        self.peptide_linked = peptide_linked_mask(system)
        self.residue_aabbs = compute_residue_aabbs(system)
        self.res_max_r = _per_residue_max_ca_radius(system) if check_clashes else None

        excl_heavy_cap, excl_hydro_cap = _build_cap_hetatm_exclusions(system, terminal_caps=caps)
        self.excl_heavy_cap = excl_heavy_cap
        self.cap_exclusions = (excl_heavy_cap, excl_hydro_cap)
        self.orig_het_map = (
            _hetatm_orig_indices(system, len(hetatm_tree[1]))
            if hetatm_tree is not None
            else np.empty(0, dtype=np.intp)
        )

        self.unfixable_het_pairs = unfixable_het_pairs
        self.unfixable_ca_clashes = unfixable_ca_clashes
        self.unfixable_ca_ca = {c for c in unfixable_ca_clashes if c[1] >= 0}
        self.unfixable_peptide_bonds = unfixable_peptide_bonds

    def snapshot_cys_hg(self) -> NDArray[np.float32] | None:
        if self.cys_indices is None or len(self.cys_indices) == 0:
            return None
        return self.system.hydrogen_coordinates[self.cys_indices, _CYS_HG_SLOT].copy()

    def restore_cys_hg(
        self,
        saved_hg: NDArray[np.float32] | None,
        dirty_out: set[int] | None = None,
    ) -> None:
        if self.cys_indices is None or saved_hg is None:
            return
        if dirty_out is not None:
            dirty_out.update(self.diff_cys_hg(saved_hg))
        self.system.hydrogen_coordinates[self.cys_indices, _CYS_HG_SLOT] = saved_hg

    def diff_cys_hg(self, saved_hg: NDArray[np.float32] | None) -> set[int]:
        if self.cys_indices is None or saved_hg is None:
            return set()
        cur_hg = self.system.hydrogen_coordinates[self.cys_indices, _CYS_HG_SLOT]
        diff_hg = ~np.isclose(cur_hg, saved_hg, equal_nan=True).all(axis=-1)
        if not np.any(diff_hg):
            return set()
        return {int(c) for c in self.cys_indices[diff_hg].tolist()}

    def follower_dirty_for(self, r: int) -> list[int]:
        system = self.system
        nxt = r + 1
        if (
            self.hydrogens_active
            and nxt < self.num_residues
            and system.chain_ids[r] == system.chain_ids[nxt]
            and (int(system.loc_types[nxt]) & _NTER_FLAG) == 0
            and RESIDUE_TYPE_DECODER[int(system.residue_types[nxt])] != "PRO"
            and (
                bool(system.heavy_mask[nxt])
                or bool(system.hydrogen_mask[nxt])
                or bool(np.isfinite(system.hydrogen_coordinates[nxt]).any())
            )
        ):
            return [r, nxt]
        return [r]

    def cap_tether_penalty(self, r_idx: int) -> int:
        system = self.system
        if not system.hetatm_records:
            return 0
        pen = 0
        for cap_map, slot in ((self.caps.ace_c_idx, _N_SLOT), (self.caps.nme_n_idx, _C_SLOT)):
            if r_idx in cap_map:
                rec = system.hetatm_records[cap_map[r_idx]]
                cap_pt = np.array([rec.x, rec.y, rec.z], dtype=np.float64)
                atm_pt = system.heavy_coordinates[r_idx, slot].astype(np.float64)
                if np.isfinite(cap_pt).all() and (
                    not np.isfinite(atm_pt).all() or float(np.linalg.norm(atm_pt - cap_pt)) > 1.8
                ):
                    pen += 2
        return pen

    def find_unattached_cap_residues(self, exhausted_cap_tethers: set[int]) -> set[int]:
        if not self.system.hetatm_records:
            return set()
        return {
            r_idx
            for r_idx in (self.caps.ace_c_idx.keys() | self.caps.nme_n_idx.keys())
            if self.initial_heavy_mask[r_idx]
            and r_idx not in exhausted_cap_tethers
            and self.cap_tether_penalty(r_idx) > 0
        }

    def sync_pose_state(
        self,
        eval_res: Sequence[int],
        ref_ss_set: set[tuple[int, int]],
        ref_disulfides: list[tuple[int, int]],
        ref_ss_res_set: set[int],
        tracked_cys_partners: set[int] | None = None,
    ) -> tuple[
        list[int], dict[int, int], list[tuple[int, int]], set[tuple[int, int]], set[int],
    ]:
        system = self.system
        eval_set = set(eval_res)
        if self.has_any_cys and any(int(system.residue_types[r]) == _CYS_TYPE for r in eval_res):
            eval_disulfides, eval_ss_set, eval_ss_res_set = _detect_ss_state(system)
        else:
            eval_disulfides, eval_ss_set, eval_ss_res_set = ref_disulfides, ref_ss_set, ref_ss_res_set

        place_oxt_atoms(system, residue_indexes=eval_res, terminal_caps=self.caps)
        if self.hydrogens_active:
            upd_h = update_hydrogen_coordinates(
                system,
                residue_indexes=eval_res,
                disulfide_residues=eval_ss_res_set,
                place_oxt=False,
                terminal_caps=self.caps,
            )
            extra_ss: set[int] = set()
            if eval_ss_set != ref_ss_set:
                changed_ss = {r for pair in (eval_ss_set ^ ref_ss_set) for r in pair}
                partner_ss = sorted(changed_ss - eval_set)
                if partner_ss:
                    sync_cys_hg_for_residues(system, partner_ss, eval_ss_res_set)
                    extra_ss.update(partner_ss)
            tracked = tracked_cys_partners if tracked_cys_partners is not None else set()
            eval_dirty = sorted(eval_set | set(upd_h) | extra_ss | tracked)
            if tracked_cys_partners is not None:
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
            self.ring_descriptors,
            residue_indexes=eval_res,
            ring_descs_by_res=self.ring_descs_by_res,
        )
        update_residue_aabbs(system, self.residue_aabbs[0], self.residue_aabbs[1], eval_dirty)
        if self.res_max_r is not None:
            update_residue_max_ca_radius(system, self.res_max_r, eval_dirty)

        return eval_dirty, owner_map, eval_disulfides, eval_ss_set, eval_ss_res_set

    def tally_scores(
        self,
        eval_res: Sequence[int],
        owner_map: dict[int, int],
        bond_errs: Sequence[tuple[int, str]],
        chiral_errs: Sequence[tuple[int, str]],
        unattached_caps: set[int],
        pep_errs: Sequence[tuple[int, int, str]],
        clash_list: Sequence[tuple[int, int]],
        pen_list: Sequence[tuple[int, int]],
    ) -> dict[int, int]:
        scores: dict[int, int] = dict.fromkeys(eval_res, 0)
        for err_seq in (bond_errs, chiral_errs):
            for r, _ in err_seq:
                if r in scores:
                    scores[r] += 3
        if unattached_caps:
            for r in eval_res:
                if r in unattached_caps:
                    scores[r] += self.cap_tether_penalty(r)
        if self.check_peptide:
            for p_i, n_i, _ in pep_errs:
                if (p_i, n_i) not in self.unfixable_peptide_bonds:
                    if p_i in scores:
                        scores[p_i] += 3
                    if n_i in scores and n_i != p_i:
                        scores[n_i] += 3
        if self.check_clashes:
            for i0, i1 in clash_list:
                if (i0, i1) not in self.unfixable_ca_ca:
                    o0, o1 = owner_map.get(i0), (owner_map.get(i1) if i1 >= 0 else None)
                    if o0 is not None:
                        scores[o0] += 1
                    if o1 is not None and o1 != o0:
                        scores[o1] += 1
        for p0, p1 in pen_list:
            o0 = owner_map.get(self.ring_descriptors[p0].residue_index)
            o1 = owner_map.get(p1) if p1 >= 0 else None
            if o0 is not None:
                scores[o0] += 3
            if o1 is not None and o1 != o0:
                scores[o1] += 3
        return scores

    def _clash_kwargs(
        self, ss_set: set[tuple[int, int]], *, include_bounds: bool = True
    ) -> dict[str, Any]:
        kw: dict[str, Any] = {
            "check_hetatm": self.check_hetatm,
            "hetatm_tree": self.hetatm_tree,
            "ca_tree": self.ca_tree,
            "disulfide_pairs": ss_set,
            "excluded_hetatm_pairs": self.unfixable_het_pairs,
            "terminal_caps": self.caps,
            "orig_het_map": self.orig_het_map,
            "cap_exclusions": self.cap_exclusions,
        }
        if include_bounds:
            kw["res_max_r"] = self.res_max_r
            kw["residue_aabbs"] = self.residue_aabbs
        return kw

    def _pen_kwargs(self, disulfides: list[tuple[int, int]]) -> dict[str, Any]:
        return {
            "disulfide_bonds": disulfides,
            "return_all": True,
            "residue_aabbs": self.residue_aabbs,
            "peptide_linked": self.peptide_linked,
        }

    def score_subset(
        self,
        eval_res: Sequence[int],
        ref_disulfides: list[tuple[int, int]],
        ref_ss_set: set[tuple[int, int]],
        ref_ss_res_set: set[int],
        tracked_cys_partners: set[int],
        unattached_caps: set[int],
    ) -> tuple[
        dict[int, int],
        list[tuple[int, int]],
        set[tuple[int, int]],
        set[int],
        list[int],
    ]:
        eval_dirty, owner_map, eval_disulfides, eval_ss_set, eval_ss_res_set = self.sync_pose_state(
            eval_res, ref_ss_set, ref_disulfides, ref_ss_res_set, tracked_cys_partners
        )
        bond_errs = find_bond_length_errors(self.system, residue_indexes=eval_res)
        chiral_errs, _ = find_incorrect_chiral_centers(self.system, residue_indexes=eval_res)
        pep_errs = (
            _find_refinement_peptide_errors(
                self.system, residue_indexes=eval_res, peptide_linked=self.peptide_linked
            )
            if self.check_peptide
            else []
        )
        cand_clashes = (
            find_clashes(
                self.system, None, residue_indexes=eval_dirty, **self._clash_kwargs(eval_ss_set)
            )
            if self.check_clashes
            else []
        )
        cand_pens = find_dirty_penetrations(
            self.system,
            self.ring_descriptors,
            self.ring_neighbor_list,
            eval_dirty,
            reverse_index=self.ring_reverse_index,
            **self._pen_kwargs(eval_disulfides),
        )
        scores = self.tally_scores(
            eval_res, owner_map, bond_errs, chiral_errs, unattached_caps,
            pep_errs, cand_clashes, cand_pens,
        )
        return scores, eval_disulfides, eval_ss_set, eval_ss_res_set, eval_dirty

    def _score_unary_single(
        self, r: int, cutoff_sc: int, unattached_caps: set[int]
    ) -> int:
        sc = 3 * len(find_bond_length_errors(self.system, residue_indexes=[r]))
        if sc >= cutoff_sc:
            return sc
        _, n_ch = find_incorrect_chiral_centers(self.system, residue_indexes=[r])
        sc += 3 * n_ch
        if sc >= cutoff_sc:
            return sc
        if unattached_caps and r in unattached_caps:
            sc += self.cap_tether_penalty(r)
            if sc >= cutoff_sc:
                return sc
        if self.check_peptide:
            for p_i, n_i, _ in _find_refinement_peptide_errors(
                self.system, residue_indexes=[r], peptide_linked=self.peptide_linked
            ):
                if (p_i, n_i) not in self.unfixable_peptide_bonds:
                    sc += 3
        return sc

    def _score_binary_for_owner(
        self,
        eval_dirty: Sequence[int],
        owner_keys: set[int] | dict[int, int],
        cur_disulfides: list[tuple[int, int]],
        cur_ss_set: set[tuple[int, int]],
        base_sc: int,
        cutoff_sc: int,
    ) -> int:
        sc = base_sc
        if self.check_clashes:
            for i0, i1 in find_clashes(
                self.system, None, residue_indexes=eval_dirty, **self._clash_kwargs(cur_ss_set)
            ):
                if (i0, i1) not in self.unfixable_ca_ca and (
                    i0 in owner_keys or (i1 >= 0 and i1 in owner_keys)
                ):
                    sc += 1
        if sc >= cutoff_sc:
            return sc
        for p0, p1 in find_dirty_penetrations(
            self.system,
            self.ring_descriptors,
            self.ring_neighbor_list,
            eval_dirty,
            reverse_index=self.ring_reverse_index,
            **self._pen_kwargs(cur_disulfides),
        ):
            r0 = self.ring_descriptors[p0].residue_index
            if r0 in owner_keys or (p1 >= 0 and p1 in owner_keys):
                sc += 3
        return sc

    def eval_already_synced_single(
        self,
        r: int,
        cur_disulfides: list[tuple[int, int]],
        cur_ss_set: set[tuple[int, int]],
        unattached_caps: set[int],
    ) -> int:
        sc = self._score_unary_single(r, 10**9, unattached_caps)
        eval_dirty = self.follower_dirty_for(r)
        return self._score_binary_for_owner(
            eval_dirty, set(eval_dirty), cur_disulfides, cur_ss_set, sc, 10**9
        )

    def score_single_phase2(
        self,
        r: int,
        cutoff_sc: int,
        r_is_cys: bool,
        cur_cys_hg: NDArray[np.float32] | None,
        cur_disulfides: list[tuple[int, int]],
        cur_ss_set: set[tuple[int, int]],
        cur_ss_res_set: set[int],
        dirty_cys_partners: set[int],
        touched_cys_partners: set[int],
        unattached_caps: set[int],
        eval_dirty_acc: set[int],
    ) -> tuple[int, bool]:
        # Stage 1: Heavy-atom unary geometry short-circuit BEFORE OXT/H/AABBs/clashes/pens
        partial_sc = self._score_unary_single(r, cutoff_sc, unattached_caps)
        if partial_sc >= cutoff_sc:
            return partial_sc, False

        # Stage 2: OXT + H + descriptors + AABBs + res_max_r + clashes -> Stage 3: penetrations
        if r_is_cys:
            self.restore_cys_hg(cur_cys_hg, dirty_cys_partners)
        eval_dirty, owner_map, eval_disulfides, eval_ss_set, _ = self.sync_pose_state(
            [r], cur_ss_set, cur_disulfides, cur_ss_res_set, dirty_cys_partners
        )
        eval_dirty_acc.update(eval_dirty)
        if dirty_cys_partners:
            touched_cys_partners.update(dirty_cys_partners)

        partial_sc = self._score_binary_for_owner(
            eval_dirty, owner_map, eval_disulfides, eval_ss_set, partial_sc, cutoff_sc
        )
        return partial_sc, True


def _merge_residue_errors(
    current: list[tuple[int, str]],
    dirty_set: set[int],
    rechecked: list[tuple[int, str]],
) -> list[tuple[int, str]]:
    kept = [item for item in current if item[0] not in dirty_set]
    return sorted(kept + rechecked, key=lambda item: (item[0], item[1]))


def _log_debug_artifacts(
    logger: logging.Logger,
    system: System,
    ring_descriptors: list[RingDescriptor],
    penetrations: Sequence[tuple[int, int]],
    incorrect_chiral_centers: Sequence[tuple[int, str]],
    clashes: Sequence[tuple[int, int]],
    peptide_errors: Sequence[tuple[int, int, str]],
    bond_errors: Sequence[tuple[int, str]],
) -> None:
    def _name(idx: int) -> str:
        return RESIDUE_TYPE_DECODER[int(system.residue_types[idx])]

    for idx1, idx2 in penetrations:
        r1 = ring_descriptors[idx1].residue_index
        logger.debug(f"Penetration found between {_name(r1)}:{r1} and {_name(idx2)}:{idx2}")
    for idx, center in incorrect_chiral_centers:
        logger.debug(f"Incorrect chirality in {_name(idx)}:{idx}:{center}")
    for idx0, idx1 in clashes:
        other = "HETATM" if idx1 < 0 else f"{_name(idx1)}:{idx1}"
        logger.debug(f"Clash between {_name(idx0)}:{idx0} and {other}")
    for p_i, n_i, reason in peptide_errors:
        logger.debug(f"Peptide geometry error between {_name(p_i)}:{p_i} and {_name(n_i)}:{n_i} ({reason})")
    for idx, reason in bond_errors:
        logger.debug(f"Bond length error in {_name(idx)}:{idx}:{reason}")


def _run_k1_step(
    ev: _RefinementEvaluator,
    system: System,
    masked_bad_indexes: list[int],
    new_coordinates: NDArray[np.float32],
    stagnant_counts: dict[int, int],
    hydrogens_active: bool,
    bond_errors: list[tuple[int, str]],
    incorrect_chiral_centers: list[tuple[int, str]],
    unattached_caps: set[int],
    peptide_errors: list[tuple[int, int, str]],
    clashes: list[tuple[int, int]],
    penetrations: list[tuple[int, int]],
    disulfides: list[tuple[int, int]],
    ss_set: set[tuple[int, int]],
    ss_res_set: set[int],
) -> tuple[bool, list[int]]:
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
        return False, []

    k1_owner_map: dict[int, int] = {r: r for r in masked_bad_indexes}
    if hydrogens_active:
        for r in masked_bad_indexes:
            for d in ev.follower_dirty_for(r):
                k1_owner_map.setdefault(d, r)

    before_scores = ev.tally_scores(
        masked_bad_indexes, k1_owner_map, bond_errors, incorrect_chiral_centers,
        unattached_caps, peptide_errors, clashes, penetrations,
    )
    k1_has_cys = ev.has_any_cys and any(
        int(system.residue_types[r]) == _CYS_TYPE for r in masked_bad_indexes
    )
    prev_cys_hg = ev.snapshot_cys_hg() if (k1_has_cys and hydrogens_active) else None

    new_coordinates += system.heavy_coordinates[masked_bad_indexes, 1:2, :]
    system.heavy_coordinates[masked_bad_indexes] = new_coordinates

    after_scores, after_disulfides, after_ss_set, after_ss_res_set, eval_dirty_k1 = ev.score_subset(
        masked_bad_indexes, disulfides, ss_set, ss_res_set, set(), unattached_caps
    )

    reverted_positions: list[int] = []
    reverted_res: list[int] = []
    for pos, r in enumerate(masked_bad_indexes):
        sc_r = stagnant_counts.get(r, 0)
        if (
            can_revert[pos]
            and not (sc_r >= 6 and (sc_r - 6) % 5 == 0)
            and after_scores[r] > before_scores[r]
        ):
            reverted_positions.append(pos)
            reverted_res.append(r)

    if not reverted_res:
        return True, eval_dirty_k1

    reverted_has_cys = k1_has_cys and any(
        int(system.residue_types[r]) == _CYS_TYPE for r in reverted_res
    )
    after_cys_hg = ev.snapshot_cys_hg() if (reverted_has_cys and hydrogens_active) else None
    system.heavy_coordinates[reverted_res] = prev_heavy[reverted_positions]
    if reverted_has_cys and hydrogens_active and prev_cys_hg is not None:
        ev.restore_cys_hg(prev_cys_hg)
        final_ss_k1 = set(detect_disulfide_bonds(system))
        h_sync_res = sorted(
            set(reverted_res)
            | {r for r in masked_bad_indexes if int(system.residue_types[r]) == _CYS_TYPE}
            | {x for pair in (final_ss_k1 ^ ss_set) for x in pair}
        )
        rev_dirty, _, _, _, _ = ev.sync_pose_state(h_sync_res, ss_set, disulfides, ss_res_set)
    else:
        rev_dirty, _, _, _, _ = ev.sync_pose_state(
            reverted_res, after_ss_set, after_disulfides, after_ss_res_set
        )
    extra_rev = ev.diff_cys_hg(after_cys_hg) if (reverted_has_cys and hydrogens_active) else set()
    return True, sorted(set(eval_dirty_k1) | set(rev_dirty) | extra_rev)


def _run_multicand_step(
    ev: _RefinementEvaluator,
    system: System,
    masked_bad_indexes: list[int],
    new_coordinates: NDArray[np.float32],
    num_candidates: int,
    hydrogens_active: bool,
    disulfides: list[tuple[int, int]],
    ss_set: set[tuple[int, int]],
    ss_res_set: set[int],
    unattached_caps: set[int],
) -> list[int]:
    m_bad = len(masked_bad_indexes)
    ca_offsets = system.heavy_coordinates[masked_bad_indexes, 1:2, :]
    cand_coords = new_coordinates.reshape(num_candidates, m_bad, 15, 3) + ca_offsets[None, :, :, :]
    local_pos_map = {r: pos for pos, r in enumerate(masked_bad_indexes)}
    k_has_cys = ev.has_any_cys and any(
        int(system.residue_types[r]) == _CYS_TYPE for r in masked_bad_indexes
    )
    base_cys_hg = ev.snapshot_cys_hg() if (k_has_cys and hydrogens_active) else None
    dirty_cys_partners: set[int] = set()
    eval_dirty_acc: set[int] = set(masked_bad_indexes)
    phase_disulfides, phase_ss_set, phase_ss_res_set = list(disulfides), set(ss_set), set(ss_res_set)

    active_res = list(masked_bad_indexes)
    best_total_active = 10**9
    best_active_coords: NDArray[np.float32] | None = None
    best_active_scores: dict[int, int] = {}
    best_active_k, last_eval_k, last_freeze_k = -1, -1, -1
    best_active_cys_hg: NDArray[np.float32] | None = None
    best_active_ss: tuple[list[tuple[int, int]], set[tuple[int, int]], set[int]] | None = None

    # Phase 1: Lockstep greedy freezing across K candidates
    for k in range(num_candidates):
        if not active_res:
            break
        if k_has_cys and hydrogens_active:
            ev.restore_cys_hg(base_cys_hg, dirty_cys_partners)
        system.heavy_coordinates[active_res] = cand_coords[k, [local_pos_map[r] for r in active_res]]
        scores, eval_disulfides, eval_ss_set, eval_ss_res_set, eval_dirty = ev.score_subset(
            active_res, phase_disulfides, phase_ss_set, phase_ss_res_set,
            dirty_cys_partners, unattached_caps,
        )
        eval_dirty_acc.update(eval_dirty)
        last_eval_k = k

        still_bad = [r for r in active_res if scores[r] > 0]
        if len(still_bad) < len(active_res):
            last_freeze_k = k
            active_res = still_bad
            best_active_scores = {r: scores[r] for r in active_res}
            best_total_active = sum(best_active_scores.values())
            best_active_k = k
            best_active_coords = system.heavy_coordinates[active_res].copy() if active_res else None
            phase_disulfides, phase_ss_set, phase_ss_res_set = (
                eval_disulfides, eval_ss_set, eval_ss_res_set
            )
            best_active_ss = (phase_disulfides, phase_ss_set, phase_ss_res_set)
            if k_has_cys and hydrogens_active:
                base_cys_hg = ev.snapshot_cys_hg()
                best_active_cys_hg = base_cys_hg.copy() if base_cys_hg is not None else None
        elif (tot_sc := sum(scores.values())) < best_total_active:
            best_total_active = tot_sc
            best_active_scores = dict(scores)
            best_active_k = k
            best_active_coords = system.heavy_coordinates[active_res].copy()
            best_active_ss = (eval_disulfides, eval_ss_set, eval_ss_res_set)
            if k_has_cys and hydrogens_active:
                best_active_cys_hg = ev.snapshot_cys_hg()

    # Restore best snapshot for any remaining active residues
    if active_res:
        if last_eval_k != best_active_k and best_active_coords is not None:
            if k_has_cys and hydrogens_active:
                ev.restore_cys_hg(best_active_cys_hg, dirty_cys_partners)
            system.heavy_coordinates[active_res] = best_active_coords
            if best_active_ss is not None:
                phase_disulfides, phase_ss_set, phase_ss_res_set = best_active_ss
            restored_dirty, _, _, _, _ = ev.sync_pose_state(
                active_res, phase_ss_set, phase_disulfides, phase_ss_res_set, dirty_cys_partners
            )
            eval_dirty_acc.update(restored_dirty)
        elif best_active_ss is not None:
            phase_disulfides, phase_ss_set, phase_ss_res_set = best_active_ss

        # Council-2 Skip Rule: skip Phase 2 only when len(active_res)==0 or (len==1 and last_freeze_k<=0)
        if not (len(active_res) == 1 and last_freeze_k <= 0):
            cur_scores = dict(best_active_scores)
            chosen_k = dict.fromkeys(active_res, best_active_k)
            score_stale: set[int] = set()
            for comp in _partition_independent_components(system, active_res, phase_ss_set, cutoff=16.0):
                if len(comp) > 24:
                    continue
                comp_active = list(comp)
                for _sweep in range(2):
                    if not comp_active:
                        break
                    improved_any = False
                    for r in list(comp_active):
                        r_is_cys = ev.has_any_cys and int(system.residue_types[r]) == _CYS_TYPE
                        cur_disulfides, cur_ss_set, cur_ss_res_set = (
                            _detect_ss_state(system)
                            if r_is_cys
                            else (phase_disulfides, phase_ss_set, phase_ss_res_set)
                        )

                        if r in score_stale:
                            cur_sc = ev.eval_already_synced_single(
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
                        best_r_sc, best_r_k = cur_sc, cur_k
                        best_r_pose = system.heavy_coordinates[r].copy()
                        cur_cys_hg = ev.snapshot_cys_hg() if (r_is_cys and hydrogens_active) else None
                        best_r_cys_hg = cur_cys_hg
                        last_written_k = last_synced_k = cur_k
                        dirty_cys_partners.clear()
                        touched_cys_partners: set[int] = set()

                        for k in range(num_candidates):
                            if k == cur_k:
                                continue
                            system.heavy_coordinates[r] = cand_coords[k, lpos]
                            last_written_k = k
                            partial_sc, synced = ev.score_single_phase2(
                                r, best_r_sc, r_is_cys and hydrogens_active, cur_cys_hg,
                                cur_disulfides, cur_ss_set, cur_ss_res_set,
                                dirty_cys_partners, touched_cys_partners, unattached_caps, eval_dirty_acc,
                            )
                            if synced:
                                last_synced_k = k
                            if synced and partial_sc < best_r_sc:
                                best_r_sc, best_r_k = partial_sc, k
                                best_r_pose = system.heavy_coordinates[r].copy()
                                best_r_cys_hg = (
                                    ev.snapshot_cys_hg() if (r_is_cys and hydrogens_active) else None
                                )
                                improved_any = True
                                if best_r_sc == 0:
                                    break

                        if last_written_k != best_r_k:
                            system.heavy_coordinates[r] = best_r_pose
                        if last_synced_k != best_r_k:
                            if r_is_cys and hydrogens_active:
                                ev.restore_cys_hg(best_r_cys_hg, touched_cys_partners)
                            rest_dirty, _, _, _, _ = ev.sync_pose_state(
                                [r], cur_ss_set, cur_disulfides, cur_ss_res_set, touched_cys_partners
                            )
                            eval_dirty_acc.update(rest_dirty)
                        dirty_cys_partners.clear()

                        if best_r_k != cur_k:
                            cur_scores[r] = best_r_sc
                            chosen_k[r] = best_r_k
                            score_stale.update(comp_active)
                            score_stale.discard(r)
                            if r_is_cys:
                                phase_disulfides, phase_ss_set, phase_ss_res_set = _detect_ss_state(system)
                        if best_r_sc == 0:
                            comp_active.remove(r)
                    if not improved_any:
                        break

    return sorted(eval_dirty_acc)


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
    ca_tree = _default_ca_tree(system, ca_tree)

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
            system, ca_tree=ca_tree, hetatm_tree=hetatm_tree,
            check_hetatm=check_hetatm, terminal_caps=caps,
        )
        if check_clashes
        else set()
    )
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

    isolated_ood_candidates = set(
        find_isolated_single_residues(
            system, fix_cutoff, ca_tree, mask=None, include_nonfinite_ca=True
        )
    )
    masked_isolated = sum(1 for i in isolated_ood_candidates if system.heavy_mask[i])
    if masked_isolated > 0:
        logger.warning(
            f"Detected {masked_isolated} isolated single-residue (NTER|CTER) fragment(s) "
            "with 0 CA neighbors within cutoff; single-residue graphs are out-of-distribution "
            "for the backmapping model."
        )

    ring_neighbor_list = build_ring_neighbor_list(system, ring_residue_idxs, ca_tree=ca_tree)
    ring_descriptors = initialize_ring_descriptors(system, ring_residue_idxs)
    ev = _RefinementEvaluator(
        system, caps=caps, ca_tree=ca_tree, hetatm_tree=hetatm_tree,
        check_clashes=check_clashes, check_hetatm=check_hetatm, check_peptide=check_peptide,
        hydrogens_active=hydrogens_active, initial_heavy_mask=initial_heavy_mask,
        ring_residue_idxs=ring_residue_idxs, ring_neighbor_list=ring_neighbor_list,
        ring_descriptors=ring_descriptors, unfixable_het_pairs=unfixable_het_pairs,
        unfixable_ca_clashes=unfixable_ca_clashes, unfixable_peptide_bonds=unfixable_peptide_bonds,
    )

    fix_mask = np.zeros(num_residues, dtype=bool)
    iterations = 0
    converged = True

    def _iter_suffix(it: int) -> str:
        width = max(1, len(str(max(1, max_iters))))
        return f"#3-FIX-STRUCTURE-ITERATION-{it:0{width}d}"

    if keep_intermediate and output_path is not None and write_intermediate is not None:
        write_intermediate(system, _iter_suffix(0))

    disulfides = detect_disulfide_bonds(system) if ev.has_any_cys else []
    ss_set = set(disulfides)
    prev_ss_set = set(ss_set)
    penetrations: list[tuple[int, int]] = []
    incorrect_chiral_centers: list[tuple[int, str]] = []
    clashes: list[tuple[int, int]] = []
    peptide_errors: list[tuple[int, int, str]] = []
    bond_errors: list[tuple[int, str]] = []
    masked_bad_indexes: list[int] = []
    dirty_indexes: list[int] = []

    stagnant_counts: dict[int, int] = {}
    isolated_resample_counts: dict[int, int] = {}
    unfixable_isolated_res: set[int] = set()
    stagnation_threshold = 20
    cap_tether_attempts: dict[int, int] = {}
    exhausted_cap_tethers: set[int] = set()
    cap_tether_max_attempts = 10

    while True:
        if iterations == 0:
            penetrations = find_penetrations(
                system, ring_descriptors, ring_neighbor_list, **ev._pen_kwargs(disulfides)
            )
            incorrect_chiral_centers, num_chiral_bad = find_incorrect_chiral_centers(system)
            if check_clashes:
                raw_clashes = find_clashes(
                    system, **ev._clash_kwargs(ss_set, include_bounds=False)
                )
                clashes = [c for c in raw_clashes if c not in ev.unfixable_ca_ca]
            if check_peptide:
                peptide_errors = [
                    e
                    for e in _find_refinement_peptide_errors(system, peptide_linked=ev.peptide_linked)
                    if (e[0], e[1]) not in unfixable_peptide_bonds
                ]
            bond_errors = find_bond_length_errors(system)
        else:
            if ev.has_any_cys and any(int(system.residue_types[d]) == _CYS_TYPE for d in dirty_indexes):
                disulfides = detect_disulfide_bonds(system)
                ss_set = set(disulfides)
                if ss_set != prev_ss_set:
                    changed_ss = sorted({r for pair in (ss_set ^ prev_ss_set) for r in pair})
                    dirty_indexes = sorted(set(dirty_indexes) | set(changed_ss))
                    if hydrogens_active:
                        sync_cys_hg_for_residues(
                            system, changed_ss, {r for pair in ss_set for r in pair}
                        )
                    prev_ss_set = set(ss_set)

            update_residue_aabbs(system, ev.residue_aabbs[0], ev.residue_aabbs[1], dirty_indexes)
            if ev.res_max_r is not None:
                update_residue_max_ca_radius(system, ev.res_max_r, dirty_indexes)

            penetrations = update_penetrations(
                system, ring_descriptors, ring_neighbor_list, penetrations, dirty_indexes,
                reverse_index=ev.ring_reverse_index, **ev._pen_kwargs(disulfides),
            )
            dirty_bad_set = set(masked_bad_indexes)
            rechecked_chiral, _ = find_incorrect_chiral_centers(
                system, residue_indexes=masked_bad_indexes
            )
            incorrect_chiral_centers = _merge_residue_errors(
                incorrect_chiral_centers, dirty_bad_set, rechecked_chiral
            )
            num_chiral_bad = len(incorrect_chiral_centers)

            if check_clashes:
                # Keep module-global update_clashes lookup for test monkeypatching
                raw_clashes = update_clashes(
                    system, None, clashes, dirty_indexes, **ev._clash_kwargs(ss_set)
                )
                clashes = [c for c in raw_clashes if c not in ev.unfixable_ca_ca]

            if check_peptide:
                dirty_pep_set = set(dirty_indexes)
                kept_pep = [
                    e for e in peptide_errors if e[0] not in dirty_pep_set and e[1] not in dirty_pep_set
                ]
                rechecked_pep = [
                    e
                    for e in _find_refinement_peptide_errors(
                        system, residue_indexes=dirty_indexes, peptide_linked=ev.peptide_linked
                    )
                    if (e[0], e[1]) not in unfixable_peptide_bonds
                ]
                peptide_errors = sorted(set(kept_pep + rechecked_pep), key=lambda e: (e[0], e[1]))

            bond_errors = _merge_residue_errors(
                bond_errors, dirty_bad_set, find_bond_length_errors(system, residue_indexes=masked_bad_indexes)
            )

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

        unattached_caps = ev.find_unattached_cap_residues(exhausted_cap_tethers)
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

        for p0, p1 in penetrations:
            fix_mask[ring_descriptors[p0].residue_index] = True
            if p1 >= 0:
                fix_mask[p1] = True
        for idx0, idx1 in clashes:
            if idx0 >= 0:
                fix_mask[idx0] = True
            if idx1 >= 0:
                fix_mask[idx1] = True
        for p_i, n_i, _ in peptide_errors:
            fix_mask[p_i] = fix_mask[n_i] = True
        for err_list in (incorrect_chiral_centers, bond_errors):
            for idx, _ in err_list:
                fix_mask[idx] = True
        if unattached_caps:
            fix_mask[list(unattached_caps)] = True
        if unfixable_isolated_res:
            fix_mask[list(unfixable_isolated_res)] = False

        _log_debug_artifacts(
            logger, system, ring_descriptors, penetrations, incorrect_chiral_centers,
            clashes, peptide_errors, bond_errors,
        )

        (
            bad_ring_count, bad_clash_res, _,
            ring_score, clash_score, chirality_score, peptide_score, bond_score,
        ) = _compute_quality_metrics(
            num_residues, len(ring_residue_idxs), num_chiral_centers, num_peptide_bonds,
            ring_descriptors, penetrations, clashes, num_chiral_bad, peptide_errors, bond_errors,
        )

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
            converged = not (unfixable_isolated_res or unfixable_peptide_bonds)
            if converged:
                logger.info("Fixing structure artifacts finished")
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
            logger.warning(
                f"Maximum refinement iterations ({max_iters}) reached with unresolved: "
                f"{', '.join(unresolved) if unresolved else 'artifacts'}"
            )
            break

        # Update stagnation counters and avoid starving unmasked residues
        stagnant_counts = {idx: stagnant_counts.get(idx, 0) + 1 for idx in bad_indexes}
        masked_bad_indexes = [idx for idx in bad_indexes if system.heavy_mask[idx]]
        unmasked_bad_indexes = [idx for idx in bad_indexes if not system.heavy_mask[idx]]

        if len(masked_bad_indexes) == 0:
            masked_bad_indexes = unmasked_bad_indexes
            system.heavy_mask[masked_bad_indexes] = True
            for idx in masked_bad_indexes:
                logger.info(f"Regenerating existing residue {RESIDUE_TYPE_DECODER[int(system.residue_types[idx])]}:{idx}")
        elif unmasked_bad_indexes:
            unary_bad: set[int] = {idx for idx, _ in incorrect_chiral_centers} | {
                idx for idx, _ in bond_errors
            }
            binary_partners: dict[int, set[int]] = {}
            all_pairs = (
                [(i0, i1) for i0, i1 in clashes if i0 >= 0]
                + [(ring_descriptors[p0].residue_index, p1) for p0, p1 in penetrations]
                + [(p_i, n_i) for p_i, n_i, _ in peptide_errors]
            )
            for a, b in all_pairs:
                if b < 0 or a == b:
                    unary_bad.add(a)
                else:
                    binary_partners.setdefault(a, set()).add(b)
                    binary_partners.setdefault(b, set()).add(a)

            masked_bad_set = set(masked_bad_indexes)
            binary_u_threshold = max(2, stagnation_threshold // 2)
            to_unmask = [
                u
                for u in unmasked_bad_indexes
                if (u in unary_bad and stagnant_counts.get(u, 0) >= stagnation_threshold)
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
                    logger.info(
                        f"Regenerating existing residue {RESIDUE_TYPE_DECODER[int(system.residue_types[idx])]}:{idx} (anti-starvation)"
                    )
                masked_bad_indexes = sorted(masked_bad_set | set(to_unmask))

        for idx in masked_bad_indexes:
            if idx in isolated_ood_candidates and idx in unary_geom_bad:
                isolated_resample_counts[idx] = isolated_resample_counts.get(idx, 0) + 1
            if idx in unattached_caps:
                cap_tether_attempts[idx] = cap_tether_attempts.get(idx, 0) + 1

        # Stagnant pocket expansion (stagnant >= 4, cadence every 4 steps)
        stagnant_triggers = [
            r
            for r in masked_bad_indexes
            if (sc_r := stagnant_counts.get(r, 0)) >= 4 and (sc_r - 4) % 4 == 0
        ]
        if stagnant_triggers:
            aabb_min, aabb_max = ev.residue_aabbs
            heavy_all = system.heavy_coordinates
            masked_bad_set = set(masked_bad_indexes)
            eligible_mask = initial_heavy_mask.copy()
            eligible_mask[masked_bad_indexes] = False
            if unfixable_isolated_res:
                eligible_mask[list(unfixable_isolated_res)] = False
            if np.any(eligible_mask):
                pocket_additions: set[int] = set()
                r_heavy_fin_all: NDArray[np.bool_] = np.asarray(
                    np.isfinite(heavy_all).all(axis=-1), dtype=bool
                )
                for r in stagnant_triggers:
                    if not np.any(r_heavy_fin_all[r]):
                        continue
                    r_pts = heavy_all[r, r_heavy_fin_all[r]]
                    cand_idxs = np.flatnonzero(
                        eligible_mask
                        & np.all(aabb_max >= (aabb_min[r] - 5.0), axis=1)
                        & np.all(aabb_min <= (aabb_max[r] + 5.0), axis=1)
                    )
                    if len(cand_idxs) == 0:
                        continue
                    dist_pairs: list[tuple[float, int]] = []
                    for nb in cand_idxs.tolist():
                        if not np.any(r_heavy_fin_all[nb]):
                            continue
                        diff = r_pts[:, None, :] - heavy_all[nb, r_heavy_fin_all[nb]][None, :, :]
                        if (min_d2 := float(np.min(np.sum(diff * diff, axis=-1)))) <= 25.0:
                            dist_pairs.append((min_d2, nb))
                    if dist_pairs:
                        dist_pairs.sort()
                        pocket_additions.update(nb for _d2, nb in dist_pairs[:4])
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
                k_cand = min(k_cand, max(1, max_edges // max(1, m_bad * 500)))
            if k_cand >= 2:
                num_candidates = k_cand

        dataset_indexes = (
            masked_bad_indexes * num_candidates if num_candidates > 1 else masked_bad_indexes
        )

        try:
            from cgback.dataset import ProteinDataset

            new_dataset = ProteinDataset(
                system, fix_cutoff, indexes=dataset_indexes, noise=True,
                tree=ca_tree, generator=generator,
            )
        except ValueError as exc:
            logger.error(str(exc))
            raise InputFileError(str(exc)) from exc

        resampled_set = set(masked_bad_indexes)
        guidance_factory = None
        if config.guided and config.guidance_strength > 0.0:
            stagnant_boost = iterations >= stagnation_threshold
            over = max(0, iterations - stagnation_threshold)
            g_kw: dict[str, Any] = {
                "all_resampled_set": resampled_set,
                "ca_tree": ca_tree,
                "hetatm_tree": hetatm_tree,
                "device": device,
                "start_step": max(1, fix_model.num_timesteps // 2),
                "terminal_caps": caps,
                "disulfide_pairs": ss_set,
                "excl_heavy_cap": ev.excl_heavy_cap,
                "orig_het_map": ev.orig_het_map,
                "min_step": 2,
                "strength": config.guidance_strength * (min(2.0, 1.2 + 0.15 * over) if stagnant_boost else 1.0),
                "fixed_pep_tol": 0.06 if stagnant_boost else 0.12,
                "coupled_pep_tol": 0.06 if stagnant_boost else 0.10,
                "pep_boost": 1.4 if stagnant_boost else 1.0,
                "max_step_norm": 0.40 if stagnant_boost else 0.35,
            }
            exp_len = m_bad * num_candidates

            def _make_guidance(
                batch_res: Sequence[int],
                batch_item: GraphDataloaderItem,
                _kw: dict[str, Any] = g_kw,
                _ncopies: int = num_candidates,
                _exp_len: int = exp_len,
            ) -> GuidanceFn | None:
                return build_guidance_fn(
                    system, batch_res, batch_item, **_kw,
                    num_copies=_ncopies if len(batch_res) == _exp_len else 1,
                )

            guidance_factory = _make_guidance

        new_coordinates = denoise_fn(new_dataset, model=fix_model, guidance_factory=guidance_factory)

        ss_res_set = {r for pair in ss_set for r in pair}
        if num_candidates == 1:
            already_synced_end, dirty_indexes = _run_k1_step(
                ev, system, masked_bad_indexes, new_coordinates, stagnant_counts,
                hydrogens_active, bond_errors, incorrect_chiral_centers, unattached_caps,
                peptide_errors, clashes, penetrations, disulfides, ss_set, ss_res_set,
            )
        else:
            dirty_indexes = _run_multicand_step(
                ev, system, masked_bad_indexes, new_coordinates, num_candidates,
                hydrogens_active, disulfides, ss_set, ss_res_set, unattached_caps,
            )
            already_synced_end = True

        if not already_synced_end:
            place_oxt_atoms(system, residue_indexes=masked_bad_indexes, terminal_caps=caps)
            if hydrogens_active:
                updated_h = update_hydrogen_coordinates(
                    system, residue_indexes=masked_bad_indexes, place_oxt=False, terminal_caps=caps
                )
                dirty_indexes = sorted(set(masked_bad_indexes) | set(updated_h))
            else:
                dirty_indexes = sorted(resampled_set)
            update_ring_descriptors(
                system, ring_descriptors, residue_indexes=masked_bad_indexes,
                ring_descs_by_res=ev.ring_descs_by_res,
            )

        fix_mask.fill(False)
        iterations += 1

        if keep_intermediate and output_path is not None and write_intermediate is not None:
            write_intermediate(system, _iter_suffix(iterations))

    final_peptide_errors = (
        find_peptide_geometry_errors(system, peptide_linked=ev.peptide_linked)
        if check_peptide
        else []
    )
    report = _build_quality_report(
        system,
        ring_descriptors=ring_descriptors,
        num_ring_res=len(ring_residue_idxs),
        num_chiral_centers=num_chiral_centers,
        num_peptide_bonds=num_peptide_bonds,
        disulfides=disulfides,
        penetrations=penetrations,
        clashes=clashes,
        unfixable_ca_clashes=unfixable_ca_clashes,
        chiral_errs=incorrect_chiral_centers,
        peptide_errs=final_peptide_errors,
        bond_errs=bond_errors,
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
