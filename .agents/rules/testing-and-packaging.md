---
trigger: glob
globs: "**/tests/**, **/pyproject.toml, **/MANIFEST.in, **/CHANGES.md"
description: "Rules for pytest tests, golden fixtures, tolerances, dependency groups, lockfiles, and package data."
---

# Testing & Packaging Rules

- **Keep the default test suite CPU-only and OpenMM-free**: Ordinary tests must pass on CPU without CUDA, MPS, or OpenMM installed.
- **Treat `tests/data/` fixtures carefully**: Do not modify golden PDB/mmCIF files unless intentionally changing output behavior. In `tests/test_backmapper.py`, preserve exact non-coordinate column assertions alongside coordinate tolerances (`abs_tol=1e-2` on selected full-pipeline tests, `abs_tol=1e-3` on others).
- **Prefer focused unit and equivalence tests**: Add targeted unit tests for parser, scheduler, EGNN, diffusion, and geometry changes. For performance refactors in structure fixing, test equivalence against scalar reference paths.
- **Keep packaging and lockfiles consistent**:
  - Dev dependencies belong in `[dependency-groups] dev` (PEP 735), not `[project.optional-dependencies]`.
  - Keep `openmm` and `openmm-cuda12` mutually exclusive under `[tool.uv] conflicts`.
  - Keep `src/cgback/checkpoints/*.pt` included via `MANIFEST.in` and verify wheel/sdist contents with `uv build` when touching packaging.
  - When bumping versions or changing dependencies in `pyproject.toml`, keep `uv.lock`, `pylock.toml` (`uv export -o pylock.toml`), and `CHANGES.md` in sync.
