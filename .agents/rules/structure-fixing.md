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
  - Exclude only exact topological 1–2/1–3 pairs (`INTRA_BONDED_*` and `CROSS_PEPTIDE_*` in `topology.py`, gated by `chain_ids` AND `loc_types` CTER/NTER) plus disulfide `SG–SG` bonds.
  - Detect unfixable `CA`–`CA` and `CA`–`HETATM` clashes upfront (`find_unfixable_ca_clashes`) and exclude them from resampling to prevent stagnation.
- **Preserve ring, peptide-bond, and chirality definitions**:
  - `RESIDUE_RING_GROUP` defines explicit cyclic vertex order; ring checks use `15.0 Å` CA cutoff, signed winding `bond_inside_ring`, `GLN`/`GLU` `CD–NE2`/`CD–OE2`, disulfide `SG–SG`, and both endpoints of inter-residue `C[i]–N[i+1]` peptide bonds (`return_all=True`).
  - `find_peptide_geometry_errors` checks `C–N` in `[1.15, 1.55] Å` (with a `0.005 Å` PDB-rounding margin for mutable bonds during refinement) and non-`PRO` *cis*-`ω` (`|ω| < 90°`).
  - `find_incorrect_chiral_centers` flags planar (`== 0`) or `NaN` chiral centers for non-`GLY` `CA`, `ILE CB(S)`, and `THR CB(R)`.
- **Preserve hydrogen/OXT geometry and coupled guided refinement**:
  - Decouple `place_oxt_atoms` (`1.24 Å`) from `--skip-add-hydrogen`; sync disulfide-partner `HG` and unmasked follower amide-`H` during incremental `update_hydrogen_coordinates`; preserve explicit protonation (`HID/HIE/HIP/CYX/CYM/LYN`).
  - Keep coupled intra-batch + fixed-obstacle + peptide-tether guidance (`build_guidance_fn`) toggleable via `RefinementConfig(guided=...)`.
