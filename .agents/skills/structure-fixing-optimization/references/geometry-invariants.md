# Structure-Fixing Geometry & Invariants Reference

## Clash Detection (`src/cgback/clash.py`)

- **Pair-class cutoffs**: Heavy–heavy `1.6 Å` (`2.56 Å²`), heavy–H and H–H `1.2 Å` (`1.44 Å²`), compared via squared Euclidean distance without `sqrt`. `NaN` coordinates yield `NaN` distances, which evaluate to `False`.
- **Atom-level `cKDTree` & incremental updates**: `find_clashes` uses atom-level `cKDTree` queries (including intra-residue clashes), while `update_clashes` re-evaluates neighbor pairs touching dirty residues (using an expanded incremental CA cutoff so long sidechain clashes are never missed).
- **Exact topological exclusions (`src/cgback/topology.py`)**:
  - Excludes only exact 1–2 and 1–3 bonded pairs (`INTRA_BONDED_*` intra-residue and `CROSS_PEPTIDE_*` across same-chain adjacent residues gated by `chain_ids` AND `loc_types` CTER/NTER), plus detected disulfide `SG–SG` bonds.
  - Excludes covalently bonded `ACE`/`NME` terminal-cap atoms (`TerminalCaps`, mapped cleanly from `hetatm_records` to `hetatm_coordinates`).
- **`HETATM` steric obstacles & anti-starvation**: `build_hetatm_tree`, `find_hetatm_clash`, `find_hetatm_clashes`, and `find_unfixable_ca_clashes` detect clashes between protein atoms and passthrough `System.hetatm_coordinates`, isolating unfixable `CA–HETATM` masks per obstacle `(res_i, orig_het_idx)` so fixable sidechain clashes on the same residue are not hidden.

## Ring Penetration Detection (`src/cgback/penetration.py`, `src/cgback/topology.py`)

- **Ring-bearing residues (`RESIDUE_RING_GROUP` in `topology.py`, explicit cyclic polygon order)**:
  - `HIS`: 1 ring (`CG, ND1, CE1, NE2, CD2`)
  - `PHE`: 1 ring (`CG, CD1, CE1, CZ, CE2, CD2`)
  - `PRO`: 1 ring (`N, CA, CB, CG, CD`)
  - `TRP`: 2 rings (`CG, CD1, NE1, CE2, CD2` and `CD2, CE2, CZ2, CH2, CZ3, CE3`)
  - `TYR`: 1 ring (`CG, CD1, CE1, CZ, CE2, CD2`)
- **Neighbor list & culling**: `build_ring_neighbor_list(system, indexes, cutoff=15.0)` performs batched `cKDTree.query_ball_point` with bounding-sphere culling and a reverse neighbor index.
- **Bonds checked per neighbor**: All intra-residue heavy-heavy bonds (including `GLN` `CD–NE2` and `GLU` `CD–OE2`), heavy-hydrogen bonds, disulfide `SG–SG` bonds, and both endpoints of inter-residue same-chain peptide bonds `C[i]–N[i+1]` (excluding `PRO`'s shared-vertex `C[r-1]–N[r]` bond), skipping any bond containing `NaN`.
- **Incremental updates**: `update_penetrations` re-evaluates only ring descriptors whose ring residue or neighbor residues are in the dirty set.

## Hydrogen/OXT Placement, Bond Lengths, Peptide Geometry & Chirality (`src/cgback/hydrogen.py`, `src/cgback/topology.py`)

- **Trigger & incremental mode**: `update_hydrogen_coordinates(system, residue_indexes=None)` processes masked residues or specified `residue_indexes`, syncing disulfide-partner `HG` atoms and unmasked follower (`idx + 1`) amide `H` atoms.
- **Geometry & chemistry**:
  - Element-accurate X–H bond lengths (`C–H 1.09 Å`, `N–H 1.01 Å`, `O–H 0.96 Å`, `S–H 1.34 Å`), unit-normalized tetrahedral `calculate_cx3h1`, and zero-norm guards.
  - Preserves explicit protonation states (`HID`/`HIE`/`HIP`/`CYX`/`CYM`/`ASH`/`GLH`/`LYN`) and respects covalently bonded `ACE`/`NME` caps (skipping N-term `H1–H3` on `ACE`-capped termini and `OXT` on `NME`-capped termini).
  - Protonation-aware disulfide detection excludes `CYM` (and single-residue cysteines when excluded from OpenMM) from `HG` stripping.
  - `place_oxt_atoms` (`1.24 Å`) is decoupled from `--skip-add-hydrogen` and preserves existing finite `OXT` when `--skip-sampling` is active.
- **Quality checks**:
  - **Covalent bond lengths (`find_bond_length_errors`)**: Flags intra-residue heavy-atom bonds outside `[0.85, 1.90] Å` (`2.15 Å` for sulfur bonds); evaluated in both `check_quality` and `run_refinement`.
  - **Chirality (`find_incorrect_chiral_centers`)**: Skips `GLY`; checks `CA(L)` for non-`GLY`, `ILE CB(S)`, and `THR CB(R)` with planar (`== 0`) and `NaN` guards.
  - **Peptide geometry (`find_peptide_geometry_errors`)**: Checks canonical `C–N` in `[1.15, 1.55] Å` (refinement uses an internal `0.005 Å` margin on mutable bonds, never leaked to final `QualityReport` or `--strict`) and non-`PRO` *cis*-`ω` (`|ω| < 90°`).

## Iterative Guided Refinement (`src/cgback/refinement.py`)

1. Reuses the already-loaded model when `fix_structure_model == model` (otherwise loads `fix_structure_model`).
2. Detects unfixable `CA–CA`, per-obstacle `CA–HETATM`, and `> 5.0 Å` peptide gaps upfront; emits explicit warnings and stagnation guards for isolated single-residue (`NTER | CTER`) fragments.
3. Runs full detection on iteration 0, then incremental dirty-set updates (including disulfide symmetric-difference sync `prev_ss ^ curr_ss`) on subsequent iterations.
4. Prefers regenerating masked bad residues (`system.heavy_mask[index] == True`); if none are masked, unlocks `bad_indexes`.
5. Draws fresh `x_T` noise for `masked_bad_indexes`, runs lazy subset `ProteinDataset` + `Diffuser.sample` with coupled obstacle, cap-tether & peptide-tether guidance (`build_guidance_fn`, toggleable via `RefinementConfig(guided=...)`), updates `system`, and refreshes hydrogens and affected descriptors.
6. Computes final `QualityReport` with canonical bounds and enforces `--strict` (`RefinementError`) even when `--skip-fix-structure` is set or after Stage 5 minimization.
