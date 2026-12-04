---
trigger: glob
globs: "**/src/cgback/clash.py, **/src/cgback/penetration.py, **/src/cgback/hydrogen.py, **/tests/test_clash.py, **/tests/test_penetration.py"
description: "Invariants for clash detection, ring-penetration detection, hydrogen placement, and chirality checks."
---

# Structure-Fixing & Geometry Rules

- **Stay in-process and deterministic**: Do not reintroduce `multiprocessing.Pool` in `clash.py` or `penetration.py`. Both modules were intentionally moved to deterministic in-process execution to avoid process startup/serialization overhead.
- **Maintain scalar-vs-vectorized equivalence**: Keep `find_clash` (`clash.py`) and `find_penetration` (`penetration.py`) as clear reference paths. Any optimization to `find_clashes` or `find_penetrations` must produce identical ordered outputs on matching neighbor lists and be backed by pairwise equivalence tests.
- **Preserve clash masking and `NaN` semantics**: In `clash.py`, keep squared-distance comparison (`<= 1.2 ** 2`) so `NaN` entries evaluate to `False`. Preserve the exact `abs(i - j) == 1` masking rules for `GLY`, `PRO`, and other residues across heavy-heavy, hydrogen-hydrogen, heavy-hydrogen, and hydrogen-heavy checks unless explicitly changing and testing the physical specification.
- **Preserve ring and chirality definitions**:
  - `RESIDUE_RING_GROUP` covers `HIS`, `PHE`, `PRO`, `TRP` (2 rings), and `TYR`; `build_ring_neighbor_list` pads neighbor rows with `-1` and keeps neighbor indices sorted.
  - `find_incorrect_chiral_centers` checks `CA` L-chirality (`judge < 0.0`) for all non-`GLY` residues, `ILE CB(S)` (`judge < 0.0`), and `THR CB(R)` (`judge >= 0.0`).
- **Preserve histidine protonation and terminal rules**: `update_hydrogen_coordinates` clears and regenerates hydrogens only when `heavy_mask or hydrogen_mask` is `True`, preserves existing `HIS` `HD1`/`HE2` presence (defaulting to `HD1` if neither exists), uses `idx - 1` backbone `C` for non-N-terminal amide `H`, and places C-terminal `OXT` at `1.24 Å`.
