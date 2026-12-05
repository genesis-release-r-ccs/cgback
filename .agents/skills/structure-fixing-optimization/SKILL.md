---
name: structure-fixing-optimization
description: >-
  Safely modify, debug, or optimize CGBack's structure-fixing pipeline
  (clash detection including HETATM obstacles, ring penetration detection,
  hydrogen/OXT placement, chirality checks, and Backmapper.fix_structure).
  Use this skill when editing src/cgback/clash.py, src/cgback/penetration.py,
  src/cgback/hydrogen.py, src/cgback/topology.py, or the fix_structure loop
  in src/cgback/backmapper.py.
---

# Structure-Fixing & Geometry Optimization Workflow

Follow this procedure when modifying or optimizing `clash.py`, `penetration.py`, `hydrogen.py`, or `Backmapper.fix_structure`. Consult [geometry-invariants.md](./references/geometry-invariants.md) for exact index masks, cyclic ring groups, peptide-bond checks, chirality formulas, and hydrogen placement rules.

## 1. Inspect the Reference Path First

Before editing any hot path:
1. Read `src/cgback/topology.py`, `src/cgback/clash.py`, `src/cgback/penetration.py`, `src/cgback/hydrogen.py`, and `Backmapper.fix_structure` in `src/cgback/backmapper.py`.
2. Identify the scalar reference routines (`find_clash`, `find_hetatm_clash`, `find_penetration`) and the corresponding equivalence tests in `tests/test_clash.py`, `tests/test_penetration.py`, and `tests/test_hydrogen.py`.

## 2. Respect Core Constraints

- **No multiprocessing pools**: Keep `clash.py`, `penetration.py`, and `hydrogen.py` purely in-process.
- **Preserve pair ordering and RNG order**: `fix_structure` draws fresh `x_T` noise per iteration and consumes NumPy/PyTorch RNG states deterministically. Changing which residues are flagged or their sorted order changes downstream golden outputs in `tests/test_backmapper.py`.
- **Keep scalar, vectorized, and incremental logic identical**:
  - In `clash.py`, `find_clashes` and incremental `update_clashes` must remain strictly equivalent to `find_clash` (including chain-aware `abs(i - j) == 1` symmetric masks, `NaN` propagation, and `HETATM` clash checks).
  - In `penetration.py`, `find_penetrations` and incremental `update_penetrations` must match iterating `find_penetration` over `ring_descriptors` (including `GLN`/`GLU` `CD–NE2`/`CD–OE2`, explicit cyclic ring order, and inter-residue `C[i]–N[i+1]` peptide bonds).
  - In `hydrogen.py`, keep incremental `indexes` updates equivalent to full-system updates, preserving element-accurate X–H lengths, `HIS` `HD1`/`HE2`, `CYX` disulfide skipping, amide `H` dependence on residue `idx - 1` (same chain), and C-terminal `OXT` placement (`1.24 Å`).

## 3. Add Equivalence and Edge-Case Tests

Whenever optimizing or changing detection/placement code, add or expand unit tests covering:
- Vectorized and incremental vs. scalar pairwise equivalence on synthetic systems and real fixtures.
- Adjacent residues (`abs(i - j) == 1`) on the same chain vs. across chain boundaries (`chain_ids[i] != chain_ids[j]`), involving `GLY`, `PRO`, and standard residues.
- `HETATM` clash obstacles, `GLN`/`GLU` and peptide-bond ring penetrations, disulfide `CYS` pairs, empty neighbor lists, single-residue chains (`NTER | CTER`), and `TRP` double-ring descriptors.

## 4. Validate

Run linting, focused tests, full regression suite, and a penetration-heavy smoke check:

```bash
uvx ruff check src/ tests/
uv run pytest tests/test_topology.py tests/test_clash.py tests/test_penetration.py tests/test_hydrogen.py
uv run pytest tests/test_backmapper.py -k "penetration or histidine or app_run"
uv run pytest
uv run cgback tests/data/cg_1a0s.pdb -o /tmp/cgback_1a0s.pdb -d cpu -v
```

Verify all tests pass and remove any temporary `/tmp` files if no longer needed.
