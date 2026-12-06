---
name: structure-fixing-optimization
description: >-
  Safely modify, debug, or optimize CGBack's structure-fixing pipeline
  (clash detection including HETATM obstacles, ring penetration detection,
  hydrogen/OXT placement, bond-length/peptide/chirality checks, and guided
  refinement in refinement.py). Use this skill when editing src/cgback/clash.py,
  src/cgback/penetration.py, src/cgback/hydrogen.py, src/cgback/refinement.py,
  src/cgback/topology.py, or the refinement hooks in src/cgback/backmapper.py.
---

# Structure-Fixing & Geometry Optimization Workflow

Follow this procedure when modifying or optimizing `clash.py`, `penetration.py`, `hydrogen.py`, or `refinement.py`. Consult [geometry-invariants.md](./references/geometry-invariants.md) for exact exclusion masks, cyclic ring groups, bond-length/peptide/chirality formulas, and hydrogen placement rules.

## 1. Inspect the Reference Path First

Before editing any hot path:
1. Read `src/cgback/topology.py`, `src/cgback/clash.py`, `src/cgback/penetration.py`, `src/cgback/hydrogen.py`, and `src/cgback/refinement.py`.
2. Identify the scalar reference routines (`find_clash`, `find_intra_clash`, `find_hetatm_clash`, `find_penetration`) and the corresponding equivalence tests in `tests/test_clash.py`, `tests/test_penetration.py`, `tests/test_hydrogen.py`, and `tests/test_refinement.py`.

## 2. Respect Core Constraints

- **No multiprocessing pools**: Keep `clash.py`, `penetration.py`, `hydrogen.py`, and `refinement.py` purely in-process.
- **Preserve pair ordering and RNG order**: `run_refinement` draws fresh `x_T` noise per iteration via the local `torch.Generator`. Changing which residues are flagged or their sorted order changes downstream golden outputs in `tests/test_backmapper.py`.
- **Keep scalar, vectorized, and incremental logic identical**:
  - In `clash.py`, `find_clashes` and incremental `update_clashes` must remain strictly equivalent to `find_clash`/`find_intra_clash` (including exact 1–2/1–3 exclusions, pair-class cutoffs `1.6 Å` heavy–heavy and `1.2 Å` heavy–H/H–H, disulfide `SG–SG` exclusions, `ACE`/`NME` cap exclusions, `NaN` propagation, and `HETATM` clash checks).
  - In `penetration.py`, `find_penetrations` and incremental `update_penetrations` must match iterating `find_penetration` over `ring_descriptors` (including `15.0 Å` signed-winding checks, `GLN`/`GLU` `CD–NE2`/`CD–OE2`, `SG–SG`, `PRO` shared-vertex exclusion, explicit cyclic ring order, and inter-residue `C[i]–N[i+1]` peptide bonds).
  - In `hydrogen.py`, keep incremental `residue_indexes` updates equivalent to full-system updates, preserving element-accurate X–H lengths, explicit protonation (`HID`/`HIE`/`HIP`/`CYX`/`CYM`/`ASH`/`GLH`/`LYN`), `CYM`/single-residue-aware disulfide skipping, amide `H` sync on unmasked followers (`idx + 1`), `ACE`/`NME` cap handling, and C-terminal `OXT` placement (`1.24 Å`).
  - Keep `find_bond_length_errors` (`[0.85, 1.90] Å`, `2.15 Å` sulfur), isolated 1-residue warnings/stagnation guards, per-obstacle `(res_i, orig_het_idx)` unfixable `CA–HETATM` masking, disulfide dirty-set sync, and canonical `[1.15, 1.55] Å` final QC reporting consistent between `check_quality` and `run_refinement`.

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
