---
trigger: glob
globs: "**/tests/**, **/pyproject.toml, **/CHANGES.md, **/.github/workflows/**"
description: "Rules for pytest tests, golden fixtures, physical invariants, ruff linting, CI, lockfiles, and package data."
---

# Testing & Packaging Rules

- **Keep the default test suite CPU-only and OpenMM-free**: Ordinary tests must pass on CPU without CUDA, MPS, or OpenMM installed (OpenMM minimization tests mock/stub OpenMM when absent).
- **Treat `tests/data/` fixtures carefully**: Do not modify golden PDB/mmCIF files unless intentionally changing output behavior. Keep `tests/test_backmapper.py` checking exact non-coordinate columns, coordinate tolerances, and physical invariants (0 clashes, 0 penetrations, 0 chirality errors, valid peptide bond lengths).
- **Prefer focused unit, equivalence, and E2E tests**: Add targeted unit tests for topology, parser, scheduler, EGNN (`CompleteLocalFrameEGNN` & `EGNN`), diffuser, hydrogen, minimization, Python API, and geometry changes. Keep `uvx ruff check src/ tests/` clean.
- **Keep packaging, CI, and lockfiles consistent**:
  - Dev dependencies belong in `[dependency-groups] dev` (PEP 735), not `[project.optional-dependencies]`.
  - Keep `openmm` and `openmm-cuda12` mutually exclusive under `[tool.uv] conflicts`.
  - Keep `[tool.hatch.build.targets.sdist]` excluding `/.agents` and `/AGENTS.md`, and verify wheel/sdist contents with `uv build` (only the 3 slimmed `S`/`M`/`L` `.pt` checkpoints under `src/cgback/checkpoints/`).
  - When bumping versions or changing dependencies in `pyproject.toml`, keep `uv.lock`, `pylock.toml` (`uv export -o pylock.toml`), and `CHANGES.md` in sync.
