---
name: cgback-verification
description: >-
  Run targeted and full pytest suites, golden-file checks, CLI smoke tests,
  and wheel/sdist packaging checks for CGBack. Use this skill when validating
  any code, CLI, parser, model, or structure-fixing change in CGBack.
---

# CGBack Verification Workflow

Run verification from narrowest to broadest scope while keeping the repository clean of generated outputs.

## 1. Environment Check

Ensure the development environment is synced (OpenMM is not needed unless testing `minimization.py`):

```bash
uv sync --dev
# Fallback without uv (PEP 735 dependency group):
pip install -e . --group dev
```

## 2. Targeted Unit Tests

Match edited modules to their focused test suites first:

| Modified module(s) | Focused test command |
| :----------------- | :------------------- |
| `parser.py`, `system.py` | `uv run pytest tests/test_parser.py` |
| `clash.py` | `uv run pytest tests/test_clash.py` |
| `penetration.py` | `uv run pytest tests/test_penetration.py` |
| `dataset.py`, `dataloader.py` | `uv run pytest tests/test_dataset.py` |
| `schedulers.py` | `uv run pytest tests/test_schedulers.py` |
| `egnn.py` | `uv run pytest tests/test_egcl.py tests/test_egnn.py` |
| `diffuser.py` | `uv run pytest tests/test_diffuser.py` |
| `backmapper.py`, `backmapper_app.py`, `hydrogen.py` | `uv run pytest tests/test_backmapper.py` |

## 3. Full Test Suite

Run the entire CPU test suite (64 tests across 9 files):

```bash
uv run pytest
```

### Golden-File Tolerance Notes

`tests/test_backmapper.py` compares generated outputs against fixtures in `tests/data/`:
- Non-coordinate columns (`[:30]` and `[54:]` for PDB; `[:40]` and `[72:]` for mmCIF) and non-`ATOM` records (`TER`, `END`, mmCIF headers) are compared for **exact** string equality.
- Coordinates use `abs_tol=1e-2` in `test_cgback_app_run`, `test_cgback_app_run_with_model_s`, `test_cgback_app_run_with_model_m`, `test_cgback_app_run_with_ring_penetration`, `test_cgback_app_run_with_different_seeds`, and `test_cgback_app_run_ignore`, and `abs_tol=1e-3` in `model_l`, `cif_format`, `skip`, `identity`, `pdb_partial`, `fix_aa_penetration`, and `histidine_variants`.
- Do not loosen tolerances or regenerate `tests/data/` fixtures to hide unintended numerical drift.

## 4. CLI Smoke Tests

When modifying `backmapper_app.py`, `backmapper.py`, `parser.py`, or structure fixing, run CLI smoke checks writing strictly to `/tmp`:

```bash
uv run cgback tests/data/cg_2lcn.pdb -o /tmp/cgback_smoke.pdb -m S -d cpu -v
uv run cgback tests/data/cg_1yiw.cif -o /tmp/cgback_smoke.cif -m S -d cpu
uv run cgback --version
```

Optional OpenMM smoke test (only when `openmm` extra is installed):

```bash
uv run cgback tests/data/cg_2lcn.pdb -o /tmp/cgback_min.pdb -m S -d cpu -e --energy-minimization-device cpu -v
```

## 5. Packaging Sanity Check (When Touching Packaging or Checkpoints)

```bash
uv build
python3 -m zipfile -l dist/cgback-*.whl | grep checkpoints
tar -tzf dist/cgback-*.tar.gz | grep checkpoints
rm -rf dist/
```

Confirm all four `.pt` checkpoints under `src/cgback/checkpoints/` are packaged in both wheel and sdist, and verify `git status` shows no untracked artifacts (`out.pdb`, `dist/`, `build/`).
