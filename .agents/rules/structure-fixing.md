---
trigger: glob
globs: "**/src/cgback/clash.py, **/src/cgback/penetration.py, **/src/cgback/hydrogen.py, **/src/cgback/topology.py, **/tests/test_clash.py, **/tests/test_penetration.py, **/tests/test_hydrogen.py"
description: "Invariants for clash detection, HETATM clash obstacles, ring-penetration detection, hydrogen placement, and chirality checks."
---

# Structure-Fixing & Geometry Rules

- **Stay in-process and deterministic**: Do not reintroduce `multiprocessing.Pool` in `clash.py`, `penetration.py`, or `hydrogen.py`.
- **Maintain scalar-vs-vectorized and incremental equivalence**: Keep `find_clash` (`clash.py`) and `find_penetration` (`penetration.py`) as clear reference paths. Any optimization to `find_clashes`, `update_clashes`, `find_penetrations`, or `update_penetrations` must produce identical ordered outputs on matching inputs and be backed by equivalence tests.
- **Preserve clash masking, chain awareness, `HETATM` obstacles, and `NaN` semantics**:
  - In `clash.py`, keep squared-distance comparison (`<= 1.2 ** 2`) so `NaN` entries evaluate to `False`.
  - Adjacent-residue masking requires **both** `abs(i - j) == 1` **and** `chain_ids[i] == chain_ids[j]`, with symmetric axis masking (`[:5, :]` for residue `i`, `[:, :5]` for residue `j`, `:3` for `PRO`, all for `GLY`).
  - Check passthrough `HETATM` coordinates as steric clash obstacles by default (`find_hetatm_clash` / `find_hetatm_clashes`).
- **Preserve ring, peptide-bond, and chirality definitions**:
  - `RESIDUE_RING_GROUP` in `topology.py` defines explicit cyclic vertex order (never accidental `sorted(...)`) for `HIS`, `PHE`, `PRO`, `TRP` (2 rings), and `TYR`; `build_ring_neighbor_list` pads rows with `-1` and keeps neighbor indices sorted.
  - Bond checks include `GLN` `CD–NE2`, `GLU` `CD–OE2`, and inter-residue `C[i]–N[i+1]` peptide bonds on the same chain (within peptide-bond distance).
  - `find_incorrect_chiral_centers` checks `CA` L-chirality for non-`GLY`, `ILE CB(S)`, and `THR CB(R)` (supporting incremental `indexes` updates).
- **Preserve hydrogen geometry, disulfide, and histidine rules**: `update_hydrogen_coordinates` supports incremental `indexes` updates, uses element-accurate X–H bond lengths (`C–H 1.09 Å`, `N–H 1.01 Å`, `O–H 0.96 Å`, `S–H 1.34 Å`), unit-normalized tetrahedral `cx3h1`, zero-norm guards, consistent `ASN`/`GLN` amide hydrogens, histidine `HD1`/`HE2` preservation (default `HD1`), automatic disulfide (`CYX`) `HG` skipping, and C-terminal `OXT` placement (`1.24 Å`).
