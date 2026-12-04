# Structure-Fixing Geometry & Invariants Reference

## Clash Detection (`src/cgback/clash.py`)

- **Cutoff**: `_CLASH_DISTANCE_CUTOFF = 1.2` Å (`_CLASH_DISTANCE_CUTOFF_SQUARED = 1.44`), compared via squared Euclidean distance (`<= 1.44`) without `sqrt`. `NaN` coordinates yield `NaN` distances, and `NaN <= 1.44` evaluates to `False`.
- **Neighbor list**: `build_clash_neighbor_list(system, cutoff=20.0)` queries `scipy.spatial.KDTree` on `CA` coordinates (`BACKBONE_ATOM_TYPE_ENCODER["CA"] == 1`) and returns `int32` pairs sorted lexicographically by `(i, j)`.
- **Batching**: `find_clashes` processes `neighbor_list` in chunks of `_CLASH_BATCH_SIZE = 4096` and short-circuits remaining pairs across four checks in order: heavy-heavy (`dr`), hydrogen-hydrogen (`dh`), heavy-hydrogen (`drh`), hydrogen-heavy (`dhr`).
- **Adjacent-residue (`abs(i - j) == 1`) masking** (preserved identically in both scalar `find_clash` and vectorized `_mark_adjacent_*_mask`):
  - **Heavy-heavy (`dr`)**: masks `[:5, :]` and `[:, :5]` (backbone `N, CA, C, O, OXT`).
  - **Hydrogen-hydrogen (`dh`)**:
    - For `i`: `GLY` masks `[:, :]`; `PRO` masks `[:3, :]`; other residues mask `[:, :5]`.
    - For `j`: `GLY` masks `[:, :]`; `PRO` masks `[:, :3]`; other residues mask `[:, :5]`.
  - **Heavy-hydrogen (`drh`)**: masks `[:5, :]` on `i`, plus for `j`: `GLY` masks `[:, :]`, `PRO` masks `[:, :3]`, other residues mask `[:, :5]`.
  - **Hydrogen-heavy (`dhr`)**: for `i`: `GLY` masks `[:, :]`, `PRO` masks `[:3, :]`, other residues mask `[:, :5]`; plus `[:, :5]` on `j`.
  - Note: Do not "clean up" the asymmetric `[:, :5]` slices in `dh`/`dhr` without explicitly intending to change clash behavior and re-validating every golden fixture.

## Ring Penetration Detection (`src/cgback/penetration.py`)

- **Ring-bearing residues (`RESIDUE_RING_GROUP`)**:
  - `HIS`: 1 ring (`CG, ND1, CE1, NE2, CD2`)
  - `PHE`: 1 ring (`CG, CD1, CE1, CD2, CE2, CZ`)
  - `PRO`: 1 ring (`CA, CB, CG, CD, N`)
  - `TRP`: 2 rings (`CG, CD1, NE1, CE2, CD2` and `CD2, CE2, CE3, CZ2, CZ3, CH2`)
  - `TYR`: 1 ring (`CG, CD1, CE1, CD2, CE2, CZ`)
  - Indices within each ring array are sorted (`uint64`).
- **Neighbor list**: `build_ring_neighbor_list(system, indexes, cutoff=10.0)` performs a single batched `KDTree.query_ball_point(ca_ring, r=cutoff)`, excludes self (`jdx != idx`), sorts neighbor residue indices, and pads rows with `-1` (`int32`).
- **`RingDescriptor` fields**: `ring_index`, `group_index`, `residue_index`, `descriptor_index`, `centroid`, `normal_vector` (eigenvector of smallest eigenvalue of centered covariance via `np.linalg.eigh`), `projections` (ring atoms projected onto the plane).
- **Winding test (`bond_inside_ring`)**: Vectorized angle sum over adjacent projected vertices using `np.roll`, `np.cross`, `np.arctan2`; returns `np.isclose(total_angle, 2 * np.pi, rtol=0.01)`.
- **Bonds checked per neighbor**: All intra-residue heavy-heavy bonds (`RESIDUE_HEAVY_HEAVY_BOND_ATOM_INDEXES`) and heavy-hydrogen bonds (`RESIDUE_HEAVY_HYDROGEN_BOND_ATOM_INDEXES`), skipping any bond containing `NaN`. First detected penetrating neighbor per `RingDescriptor` is returned as `(descriptor_index, neighbor_residue_idx)`.

## Hydrogen/OXT Placement & Chirality (`src/cgback/hydrogen.py`)

- **Trigger**: `update_hydrogen_coordinates(system)` skips residues where `not (heavy_mask or hydrogen_mask)`. For processed residues it clears `hydrogen_coordinates` to `np.nan` before rebuilding.
- **Histidine protonation**: Before clearing, checks whether `HD1` and/or `HE2` are already non-`NaN`. If neither is present, defaults to `HD1` (`his_hd1_flag = True`).
- **Backbone & terminal atoms**:
  - Non-`GLY`: `HA` placed via `calculate_cx3h1(cb, c, n, ca)` (`d=1.0`).
  - `NTER` (`loc_type & 0b01 != 0`): `PRO` gets `H1, H2`; `GLY` and all others get `H1, H2, H3`.
  - Non-`NTER`: non-`PRO` gets amide `H` from `calculate_cx2h1(n, ca, c_prev)` using residue `idx - 1`'s `C`.
  - `CTER` (`loc_type & 0b10 != 0`): writes `OXT` into `heavy_coordinates` via `calculate_cx2h1(c, o, ca, 1.24)`.
- **Chirality checks (`find_incorrect_chiral_centers`)**:
  - Skips `GLY`.
  - All non-`GLY` `CA(L)`: `dot(cb - ca, cross(n - ca, c - ca)) < 0.0` -> `(idx, "CA")`.
  - `ILE CB(S)`: `dot(cg2 - cb, cross(ca - cb, cg1 - cb)) < 0.0` -> `(idx, "CB")`.
  - `THR CB(R)`: `dot(cg2 - cb, cross(og1 - cb, ca - cb)) >= 0.0` -> `(idx, "CB")`.

## Iterative `Backmapper.fix_structure` Loop (`src/cgback/backmapper.py`)

1. Unloads sampling model, loads `--fix-structure-model`, builds fresh `ProteinDataset(system, self.cutoff)`.
2. Precomputes `ring_residue_idxs`, `num_chiral_centers`, `neighbor_clash_list`, `ring_neighbor_list`, `ring_descriptors`.
3. Each iteration flags residues in `fix_mask` from penetrations, chirality errors, and (unless `--skip-fix-structure-clashes`) clashes.
4. Stops when `bad_indexes` is empty or `iterations == fix_structure_max_iterations`.
5. Prefers regenerating only bad residues with `system.heavy_mask[index] == True`; if none are masked (e.g., repairing an input all-atom structure), unlocks all `bad_indexes` by setting `system.heavy_mask[index] = True`.
6. Extracts subsystem via `subsystem_from_indexes`, randomizes non-`CA` coordinates with `np.random.normal(0.0, 1.0, ...)`, runs `self.sampling(..., suffix=None)`, writes back with `update_system_from_subsystem`, updates hydrogens (unless skipped or all `NaN`), and calls `update_ring_descriptors`.
