---
name: structure-fixing-optimization
description: >-
  Safely modify, debug, or optimize CGBack's structure-fixing pipeline
  (clash detection, ring penetration detection, hydrogen/OXT placement,
  chirality checks, and Backmapper.fix_structure). Use this skill when editing
  src/cgback/clash.py, src/cgback/penetration.py, src/cgback/hydrogen.py, or
  the fix_structure loop in src/cgback/backmapper.py.
---

# Structure-Fixing & Geometry Optimization Workflow

Follow this procedure when modifying or optimizing `clash.py`, `penetration.py`, `hydrogen.py`, or `Backmapper.fix_structure`. Consult [geometry-invariants.md](./references/geometry-invariants.md) for exact index masks, ring atom groups, chirality formulas, and hydrogen placement rules.

## 1. Inspect the Reference Path First

Before editing any hot path:
1. Read `src/cgback/clash.py`, `src/cgback/penetration.py`, `src/cgback/hydrogen.py`, and `Backmapper.fix_structure` in `src/cgback/backmapper.py`.
2. Identify the scalar reference routine (`find_clash` in `clash.py`, `find_penetration` in `penetration.py`) and the corresponding equivalence tests in `tests/test_clash.py` and `tests/test_penetration.py`.

## 2. Respect Core Constraints

- **No multiprocessing pools**: Keep `clash.py` and `penetration.py` purely in-process. Per-call `multiprocessing.Pool` creation was removed in v1.1.0 for startup/serialization performance and determinism.
- **Preserve pair ordering and RNG order**: `fix_structure` consumes NumPy and PyTorch RNG states in a deterministic sequence across iterations. Changing which residues are flagged or their sorted order changes downstream golden outputs in `tests/test_backmapper.py`.
- **Keep scalar and vectorized logic identical**:
  - In `clash.py`, `_find_clashes_batch` and `_mark_adjacent_*_mask` must remain strictly equivalent to `find_clash` (including exact `NaN` propagation and `abs(i - j) == 1` masking for `GLY`, `PRO`, and other residues).
  - In `penetration.py`, `find_penetrations` must match iterating `find_penetration` over `ring_descriptors` and filtering `result[1] != -1`.
  - In `hydrogen.py`, preserve `HIS` `HD1`/`HE2` detection, amide `H` dependence on residue `idx - 1`, and C-terminal `OXT` placement (`1.24 Å`).

## 3. Add Equivalence and Edge-Case Tests

Whenever optimizing or changing detection/placement code, add or expand unit tests covering:
- Vectorized vs. scalar pairwise equivalence on synthetic systems and real fixtures (`tests/data/aa_1a0s_with_penetration.pdb`, `tests/data/aa_2lcn.pdb`).
- Adjacent residues (`abs(i - j) == 1`) involving `GLY`, `PRO`, and standard residues.
- Empty neighbor lists, single-residue chains (`NTER | CTER`), missing (`NaN`) atoms, and `TRP` double-ring descriptors.

## 4. Validate

Run focused tests, full regression suite, and a penetration-heavy smoke check:

```bash
uv run pytest tests/test_clash.py tests/test_penetration.py
uv run pytest tests/test_backmapper.py -k "penetration or histidine or app_run"
uv run pytest
uv run cgback tests/data/cg_1a0s.pdb -o /tmp/cgback_1a0s.pdb -d cpu -v
```

Verify all 64 tests pass and remove any temporary `/tmp` files if no longer needed.
