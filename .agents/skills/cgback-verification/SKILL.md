---
name: cgback-verification
description: >-
  Run targeted and full pytest suites, ruff linting, golden-file and
  physical-invariant checks, CLI smoke tests, and wheel/sdist packaging checks
  for CGBack. Use this skill when validating any code, CLI, Python API, parser,
  model, or structure-fixing change in CGBack.
---

# CGBack Verification Workflow

Run verification from narrowest to broadest scope while keeping the repository clean of generated outputs.

## 1. Environment Check

Ensure the development environment is synced (OpenMM is not needed unless testing live OpenMM minimization):

```bash
uv sync --dev
# Fallback without uv (PEP 735 dependency group):
pip install -e . --group dev
```

## 2. Linting, Type Checking & Targeted Unit Tests

Run `ruff`, `mypy`, and match edited modules to their focused test suites first:

```bash
uv run ruff check src/ tests/
uv run mypy src/cgback
```

| Modified module(s) | Focused test command |
| :----------------- | :------------------- |
| `topology.py` | `uv run pytest tests/test_topology.py` |
| `parser.py`, `system.py` | `uv run pytest tests/test_parser.py` |
| `minimization.py` | `uv run pytest tests/test_minimization.py` |
| `hydrogen.py` | `uv run pytest tests/test_hydrogen.py` |
| `clash.py` | `uv run pytest tests/test_clash.py` |
| `penetration.py` | `uv run pytest tests/test_penetration.py` |
| `refinement.py` | `uv run pytest tests/test_refinement.py` |
| `trajectory.py` | `uv run pytest tests/test_trajectory.py` |
| `ui.py` | `uv run pytest tests/test_ui.py` |
| `dataset.py`, `dataloader.py` | `uv run pytest tests/test_dataset.py` |
| `schedulers.py` | `uv run pytest tests/test_schedulers.py` |
| `egnn.py` | `uv run pytest tests/test_egcl.py tests/test_egnn.py` |
| `diffuser.py` | `uv run pytest tests/test_diffuser.py` |
| `__init__.py`, `config.py`, `models.py`, `backmapper.py`, `backmapper_app.py` | `uv run pytest tests/test_api.py tests/test_backmapper.py` |
| End-to-end CLI / formats / invariants | `uv run pytest tests/test_e2e_cli_and_formats.py tests/test_e2e_invariants.py` |

## 3. Full Test Suite

Run the entire CPU test suite (unit, API, golden, physical-invariant, and E2E tests):

```bash
uv run pytest
```

> **Concurrency note**: Do not run multiple full-thread `pytest` or PyTorch CPU benchmark processes concurrently on the same machine—OpenMP thread oversubscription can cause severe spin-wait stalls. Run CPU test suites sequentially (or cap thread counts per concurrent worker).

### Golden-File Tolerance Notes

`tests/test_backmapper.py` compares generated outputs against fixtures in `tests/data/`:
- Non-coordinate columns and non-`ATOM` records (`TER`, `END`, `CRYST1`, `HETATM`, mmCIF headers) are compared for **exact** string equality.
- Neural full-pipeline golden cases use `abs_tol=1e-2` (to tolerate 0.001 Å cross-CPU/BLAS rounding across Linux/macOS/Windows CI), while deterministic geometry-only cases (e.g. `skip_backmapping`) use `abs_tol=1e-3`, alongside physical-invariant assertions (0 clashes, 0 penetrations, 0 chirality errors, 0 covalent bond-length errors, 0 peptide errors, valid `C[i]-N[i+1]` peptide bond lengths).
- Do not loosen tolerances or regenerate `tests/data/` fixtures to hide unintended numerical drift.

## 4. CLI & Python API Smoke Tests

When modifying `backmapper_app.py`, `backmapper.py`, `__init__.py`, `parser.py`, or structure fixing, run smoke checks writing strictly to `/tmp`:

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
python3 -m zipfile -l dist/cgback-*.whl
tar -tzf dist/cgback-*.tar.gz
rm -rf dist/
```

Confirm only the three slimmed `S`/`M`/`L` `.pt` checkpoints under `src/cgback/checkpoints/` are packaged, `.agents/`, `AGENTS.md`, and `assets/` are excluded from both wheel and sdist, and `git status` shows no untracked artifacts (`out.pdb`, `dist/`, `build/`).
