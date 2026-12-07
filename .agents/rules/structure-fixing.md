---
trigger: glob
globs: "**/src/cgback/clash.py, **/src/cgback/penetration.py, **/src/cgback/hydrogen.py, **/src/cgback/refinement.py, **/src/cgback/topology.py, **/tests/test_clash.py, **/tests/test_penetration.py, **/tests/test_hydrogen.py, **/tests/test_refinement.py"
description: "Invariants for clash detection, HETATM clash obstacles, ring-penetration detection, hydrogen/OXT placement, peptide geometry, chirality checks, and guided refinement."
---

# Structure-Fixing & Geometry Rules

- **Stay in-process and deterministic**: Do not reintroduce `multiprocessing.Pool` in `clash.py`, `penetration.py`, `hydrogen.py`, or `refinement.py`.
- **Maintain scalar-vs-vectorized and incremental equivalence**: Keep `find_clash`/`find_intra_clash` (`clash.py`) and `find_penetration` (`penetration.py`) as clear reference paths. Any optimization to `find_clashes` (atom-level `cKDTree`), `update_clashes`, `find_penetrations`, or `update_penetrations` (bounding spheres + reverse index) must produce identical ordered outputs on matching inputs.
- **Preserve exact clash exclusions, pair-class cutoffs, `HETATM` obstacles, and anti-starvation**:
  - Use pair-class squared cutoffs (`1.6 Å` heavy–heavy, `1.2 Å` heavy–H and H–H) so `NaN` entries evaluate to `False`.
  - Exclude only exact topological 1–2/1–3 pairs (`INTRA_BONDED_*` and `CROSS_PEPTIDE_*` in `topology.py`, gated by `chain_ids` AND `loc_types` CTER/NTER), covalently bonded `ACE`/`NME` terminal-cap atoms (`TerminalCaps`, mapped cleanly between `hetatm_records` and `hetatm_coordinates`), and disulfide `SG–SG` bonds.
  - Detect unfixable `CA`–`CA`, per-obstacle `(res_i, orig_het_idx)` `CA`–`HETATM` clashes, and `> 5.0 Å` unfixable peptide gaps upfront (`find_unfixable_ca_clashes`) and exclude them from resampling to prevent stagnation; sync disulfide symmetric-difference pairs into `dirty_indexes` on each refinement iteration.
- **Preserve ring, bond-length, peptide-bond, and chirality definitions**:
  - `RESIDUE_RING_GROUP` defines explicit cyclic vertex order; ring checks use `15.0 Å` CA cutoff, signed winding `bond_inside_ring`, `GLN`/`GLU` `CD–NE2`/`CD–OE2`, disulfide `SG–SG`, `PRO` shared-vertex `C[r-1]–N[r]` exclusion, and both endpoints of inter-residue `C[i]–N[i+1]` peptide bonds (`return_all=True`).
  - `find_bond_length_errors` checks intra-residue covalent heavy-atom bonds (`[0.85, 1.90] Å`, `2.15 Å` for sulfur bonds) in both `check_quality` and `run_refinement`, and isolated single-residue (`NTER | CTER`) fragments emit explicit warnings and stagnation guards.
  - `find_peptide_geometry_errors` checks canonical `C–N` in `[1.15, 1.55] Å` (with an internal `0.005 Å` refinement margin never leaked to final `QualityReport` or `--strict`) and non-`PRO` *cis*-`ω` (`|ω| < 90°`). Enforce `--strict` even when `--skip-fix-structure` is set and after Stage 5 minimization.
  - `find_incorrect_chiral_centers` flags planar (`== 0`) or `NaN` chiral centers for non-`GLY` `CA`, `ILE CB(S)`, and `THR CB(R)`.
- **Preserve hydrogen/OXT geometry and coupled guided refinement**:
  - Decouple `place_oxt_atoms` (`1.24 Å`, skipped for `NME`-capped termini and preserved under `--skip-sampling`) from `--skip-add-hydrogen`; sync disulfide-partner `HG` (`CYM`/single-residue-aware) and unmasked follower amide-`H` during incremental `update_hydrogen_coordinates`; preserve explicit protonation (`HID/HIE/HIP/CYX/CYM/ASH/GLH/LYN`).
  - Keep coupled intra-batch + H-protrusion-aware fixed-obstacle (`obstacle_cutoff = 2.5 Å`) + cap-tether + peptide-tether guidance (`build_guidance_fn`) toggleable via `RefinementConfig(guided=...)`, and emit strict RFC 8259 JSON (`allow_nan=False`) from `BackmapReport.write_json`.
  - Keep refinement **device-agnostic** (no CPU-vs-GPU algorithmic forks): preserve stagnant pocket expansion (`stagnant >= 4`, flexible neighbors `<= 5.0 Å` only), unified `K=2..4` multi-candidate batching (`m_bad <= 16` after iter 0, bounded by `batch_size`/`max_edges`), and `K=1` greedy rollback (with `stagnant >= 6` escape hatch and `NaN` revert guard).
  - Inside candidate scoring (`_eval_subset_scores`), always keep `res_max_r`, `residue_aabbs`, ring descriptors (`build_ring_descs_by_res` / `find_dirty_penetrations`), and dynamic disulfide `ss_set`/partner `HG` synchronized; never leave stale spatial radii or disulfide tables across candidate poses.
