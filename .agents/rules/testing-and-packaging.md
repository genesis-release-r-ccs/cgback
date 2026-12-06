---
trigger: glob
globs: "**/tests/**, **/pyproject.toml, **/CHANGES.md, **/README.md, **/.github/workflows/**"
description: "Rules for pytest tests, golden fixtures, physical invariants, ruff linting, mypy, CI, lockfiles, docs, and package data."
---

# Testing & Packaging Rules

- **Keep the default test suite CPU-only and OpenMM-free**: Ordinary tests must pass on CPU without CUDA, MPS, `openmm`, `mdtraj`, or `MDAnalysis` installed (OpenMM minimization tests mock/stub OpenMM when absent; CI runs a dedicated real-OpenMM job on Linux CPU).
- **Treat `tests/data/` fixtures carefully**: Do not modify golden PDB/mmCIF files unless intentionally changing output behavior. Keep `tests/test_backmapper.py` checking exact non-coordinate columns, coordinate tolerances (`abs_tol=1e-2` for neural backmapping cases for cross-CPU BLAS/Torch stability; `abs_tol=1e-3` for deterministic geometry-only cases), and physical invariants (0 clashes, 0 penetrations, 0 chirality errors, 0 covalent bond-length errors, 0 peptide errors, valid `[1.15, 1.55] Å` C–N peptide bonds).
- **Prefer focused unit, equivalence, and modular E2E tests**: Keep `uvx ruff check src/ tests/` (`select = ["E", "F", "W", "I", "UP", "B", "SIM", "C4"]`) and `mypy src/cgback` clean. Never shell out to `ruff` or `uv build` from inside pytest tests.
- **Keep packaging, CI, and lockfiles consistent**:
  - Dev dependencies (`pytest`, `mypy`) belong in `[dependency-groups] dev` (PEP 735), not `[project.optional-dependencies]`.
  - Keep `openmm` and `openmm-cuda12` mutually exclusive under `[tool.uv] conflicts`; optional `traj` extra provides `mdtraj`.
  - Keep the core runtime dependency footprint minimal (`numpy`, `scipy`, `torch` — zero `rich` or UI deps) and preserve `src/cgback/py.typed`.
  - Keep `[tool.hatch.build.targets.sdist]` excluding `/.agents`, `/AGENTS.md`, and `/assets`, and verify wheel/sdist contents with `uv build` (only the 3 slimmed `S`/`M`/`L` `.pt` checkpoints under `src/cgback/checkpoints/`).
  - When bumping versions or changing dependencies in `pyproject.toml`, keep `uv.lock`, `pylock.toml` (`uv export -o pylock.toml`), and `CHANGES.md` in sync.
- **Keep `CHANGES.md` and `README.md` concise and verified**:
  - Write `CHANGES.md` as short, user-facing bullet points; live-test any CLI or Python API snippets added to `README.md`.
  - Point raw media/GIF URLs in `README.md` to the **public** release mirror `https://raw.githubusercontent.com/genesis-release-r-ccs/cgback/main/...` (private development remotes return 404 on GitHub/PyPI).
