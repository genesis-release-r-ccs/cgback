# AGENTS.md

Guidance for AI coding agents working on CGBack.

## Project overview

CGBack is a Python package and CLI for backmapping coarse-grained protein structures into all-atom models with a diffusion-based generative model. It also includes structure repair helpers for hydrogen placement, clash/penetration fixing, chirality checks, and optional OpenMM energy minimization.

Package metadata lives in `pyproject.toml`:
- Package name: `cgback`
- Python: `>=3.10.0` (`.python-version` is `3.10`)
- Runtime deps: `numpy`, `scipy`, `torch`, `rich`
- Optional deps: `openmm`, `openmm-cuda12`
- CLI entry point: `cgback = cgback.backmapper_app:main`
- Build backend: Hatchling

## Repository layout

- `src/cgback/backmapper_app.py` — argparse CLI entry point.
- `src/cgback/backmapper.py` — main `Backmapper` orchestration pipeline.
- `src/cgback/diffuser.py` — DDPM/DDIM diffusion models.
- `src/cgback/egnn.py` — EGNN and complete-local-frame model layers.
- `src/cgback/schedulers.py` — diffusion noise schedulers.
- `src/cgback/dataset.py`, `dataloader.py` — graph/protein dataset construction and collation.
- `src/cgback/parser.py` — PDB/mmCIF parsing and writing.
- `src/cgback/hydrogen.py` — hydrogen placement and chirality utilities.
- `src/cgback/clash.py`, `penetration.py` — structural artifact detection/fixing helpers.
- `src/cgback/minimization.py` — optional OpenMM energy minimization.
- `src/cgback/system.py` — core molecular system container and subsystem helpers.
- `src/cgback/checkpoints/*.pt` — packaged model checkpoints; keep these included in releases.
- `tests/` — pytest suite and golden structure files under `tests/data/`.

## Environment setup

Use `uv` when available; this repository has `uv.lock` and `pylock.toml`.

```bash
uv sync --dev
```

If `uv` is not available, use a normal Python 3.10+ virtual environment and install editable dev dependencies:

```bash
python3.10 -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'
```

Optional OpenMM support is not required for the default test suite unless you are changing minimization behavior:

```bash
uv sync --dev --extra openmm
# or, for CUDA 12 OpenMM builds:
uv sync --dev --extra openmm-cuda12
```

## Common commands

Run the full test suite:

```bash
uv run pytest
```

Run a focused test file or test:

```bash
uv run pytest tests/test_parser.py
uv run pytest tests/test_backmapper.py::test_cgback_app_run
```

Collect tests without running them:

```bash
uv run pytest --collect-only -q
```

Run the CLI from the working tree:

```bash
uv run cgback tests/data/cg_2lcn.pdb -o /tmp/out.pdb
uv run cgback tests/data/cg_2lcn.pdb -o /tmp/out.pdb -m S -d cpu -v
```

Build/package check:

```bash
uv build
```

## Testing notes

- The suite currently collects 61 pytest tests.
- Many tests compare generated PDB/mmCIF coordinates against golden files with tight tolerances (`abs_tol=1e-3`). Preserve deterministic behavior unless deliberately updating goldens.
- `Backmapper` tests load packaged `.pt` checkpoints from `src/cgback/checkpoints/`; do not move or rename checkpoints without updating model-loading code and package data.
- Tests are CPU-friendly by default. Do not require CUDA/MPS/OpenMM for ordinary changes.
- Prefer adding focused unit tests for parser, scheduler, EGNN, diffusion, or structure-fixing changes. For output-format changes, update/add golden files under `tests/data/` intentionally.

## Code style and conventions

- Keep imports simple and local to the existing style; this project does not currently enforce a formatter/linter in `pyproject.toml`.
- Existing code uses type hints selectively. Add type hints for new public helpers when they improve clarity, but avoid large mechanical rewrites.
- Preserve public CLI flags and defaults in `backmapper_app.py` unless the task explicitly changes CLI behavior.
- Preserve fixed-width PDB/mmCIF formatting in `parser.py`; small spacing changes can break tests and downstream tooling.
- Be careful with tensor shapes and device handling in `egnn.py`, `diffuser.py`, and `backmapper.py`. Keep CPU behavior deterministic.
- Avoid broad refactors in scientific/numerical code unless backed by tests comparing numerical behavior.
- Keep optional OpenMM imports optional. `cgback.backmapper` should continue to import and run without OpenMM installed.

## Data and artifact rules

- Do not commit generated outputs such as `out.pdb`, temporary result directories, caches, or `.venv/`.
- `tests/data/` files are intentional fixtures; only change them when updating expected behavior.
- Checkpoint binaries in `src/cgback/checkpoints/` are intentional package data and are included by `MANIFEST.in`.
- If adding new package data, update packaging configuration and tests so installed-package behavior matches editable installs.

## Safe workflow for agents

1. Inspect the relevant module and matching tests before editing.
2. Make the smallest change that satisfies the task.
3. Run focused tests first, then `uv run pytest` when feasible.
4. For CLI behavior, also run a smoke command with a fixture input and write output to `/tmp`.
5. Check `git diff` before finishing and mention any tests you ran.

## Current repository facts from inspection

- Branch at inspection time: `dev`.
- Approximate codebase size excluding `.git`, `.venv`, caches, build artifacts: 21 Python files and about 3.4k lines of Python code.
- No existing `AGENTS.md` was present before this file was created.
