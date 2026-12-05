# Structure-Fixing Geometry & Invariants Reference

## Clash Detection (`src/cgback/clash.py`)

- **Cutoff**: `_CLASH_DISTANCE_CUTOFF = 1.2` Å (`_CLASH_DISTANCE_CUTOFF_SQUARED = 1.44`), compared via squared Euclidean distance (`<= 1.44`) without `sqrt`. `NaN` coordinates yield `NaN` distances, and `NaN <= 1.44` evaluates to `False`.
- **Neighbor list**: `build_clash_neighbor_list(system, cutoff=20.0)` queries `scipy.spatial.KDTree` on `CA` coordinates (`BACKBONE_ATOM_TYPE_ENCODER["CA"] == 1`) and returns `int32` pairs sorted lexicographically by `(i, j)`.
- **Batching & incremental updates**: `find_clashes` processes `neighbor_list` in chunks of `_CLASH_BATCH_SIZE = 4096` and short-circuits across heavy-heavy (`dr`), hydrogen-hydrogen (`dh`), heavy-hydrogen (`drh`), and hydrogen-heavy (`dhr`). `update_clashes` re-evaluates only neighbor pairs touching dirty residues.
- **Chain-aware adjacent-residue masking** (`abs(i - j) == 1 and chain_ids[i] == chain_ids[j]`, identical in scalar `find_clash` and vectorized `_mark_adjacent_*_mask`):
  - **Heavy-heavy (`dr`)**: masks `[:5, :]` and `[:, :5]` (backbone `N, CA, C, O, OXT`).
  - **Hydrogen-hydrogen (`dh`)**:
    - For `i`: `GLY` masks `[:, :]`; `PRO` masks `[:3, :]`; other residues mask `[:5, :]`.
    - For `j`: `GLY` masks `[:, :]`; `PRO` masks `[:, :3]`; other residues mask `[:, :5]`.
  - **Heavy-hydrogen (`drh`)**: masks `[:5, :]` on `i`, plus for `j`: `GLY` masks `[:, :]`, `PRO` masks `[:, :3]`, other residues mask `[:, :5]`.
  - **Hydrogen-heavy (`dhr`)**: for `i`: `GLY` masks `[:, :]`, `PRO` masks `[:3, :]`, other residues mask `[:5, :]`; plus `[:, :5]` on `j`.
- **`HETATM` steric obstacles**: `build_hetatm_tree`, `find_hetatm_clash`, and `find_hetatm_clashes` detect clashes between protein heavy/hydrogen atoms and passthrough `System.hetatm_coordinates` within `1.2 Å` by default.

## Ring Penetration Detection (`src/cgback/penetration.py`, `src/cgback/topology.py`)

- **Ring-bearing residues (`RESIDUE_RING_GROUP` in `topology.py`, explicit cyclic polygon order)**:
  - `HIS`: 1 ring (`CG, ND1, CE1, NE2, CD2`)
  - `PHE`: 1 ring (`CG, CD1, CE1, CZ, CE2, CD2`)
  - `PRO`: 1 ring (`N, CA, CB, CG, CD`)
  - `TRP`: 2 rings (`CG, CD1, NE1, CE2, CD2` and `CD2, CE2, CZ2, CH2, CZ3, CE3`)
  - `TYR`: 1 ring (`CG, CD1, CE1, CZ, CE2, CD2`)
- **Neighbor list**: `build_ring_neighbor_list(system, indexes, cutoff=10.0)` performs a single batched `KDTree.query_ball_point(ca_ring, r=cutoff)`, excludes self (`jdx != idx`), sorts neighbor residue indices, and pads rows with `-1` (`int32`).
- **Bonds checked per neighbor**: All intra-residue heavy-heavy bonds (including `GLN` `CD–NE2` and `GLU` `CD–OE2`), heavy-hydrogen bonds, and inter-residue same-chain peptide bonds `C[i]–N[i+1]` (`_has_peptide_bond`), skipping any bond containing `NaN`.
- **Incremental updates**: `update_penetrations` re-evaluates only ring descriptors whose ring residue or neighbor residues are in the dirty set.

## Hydrogen/OXT Placement & Chirality (`src/cgback/hydrogen.py`, `src/cgback/topology.py`)

- **Trigger & incremental mode**: `update_hydrogen_coordinates(system, indexes=None)` processes masked residues (or only the specified `indexes`, including `idx + 1` same-chain amide neighbors when called from `fix_structure`).
- **Geometry & chemistry**:
  - Element-accurate X–H bond lengths (`C–H 1.09 Å`, `N–H 1.01 Å`, `O–H 0.96 Å`, `S–H 1.34 Å`).
  - Unit-normalized tetrahedral `calculate_cx3h1`, zero-norm guards (`_safe_normalize`), and consistent `ASN`/`GLN` amide hydrogen placement.
  - Histidine preserves existing `HD1`/`HE2` presence (defaulting to `HD1` if neither is present).
  - Disulfide-bonded cysteines (`detect_disulfide_residues`) skip `HG`.
  - Non-`NTER` non-`PRO` residues place amide `H` using `idx - 1` backbone `C` on the same chain; `CTER` places `OXT` at `1.24 Å`.
- **Chirality checks (`find_incorrect_chiral_centers(system, indexes=None)`)**:
  - Skips `GLY`. Checks `CA(L)` for all non-`GLY`, `ILE CB(S)`, and `THR CB(R)` (handling `NaN` safely and supporting incremental `indexes`).

## Iterative `Backmapper.fix_structure` Loop (`src/cgback/backmapper.py`)

1. Reuses the already-loaded model when `fix_structure_model == model` (otherwise loads `fix_structure_model`).
2. Precomputes `ring_residue_idxs`, `num_chiral_centers`, `neighbor_clash_list`, `hetatm_tree`, `ring_neighbor_list`, and `ring_descriptors`.
3. Runs full detection on iteration 0, then incremental dirty-set updates (`update_penetrations`, incremental chirality, `update_clashes` + `HETATM` clashes) on subsequent iterations.
4. Stops when `bad_indexes` is empty or `iterations == fix_structure_max_iterations` (warning on unsolved penetrations, chirality centers, and clashes).
5. Prefers regenerating masked bad residues (`system.heavy_mask[index] == True`); if none are masked, unlocks `bad_indexes`.
6. Draws fresh `x_T` noise for `masked_bad_indexes`, runs lazy subset `ProteinDataset` + `self.sampling`, updates `system`, incrementally refreshes hydrogens (for regenerated residues + same-chain `idx + 1` amide neighbors) and affected `ring_descriptors`.
