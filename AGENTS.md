# AGENTS.md

Repository guidance for AI coding agents working on **CGBack**.

## Project Overview

CGBack (`cgback`) is a Python package, library API, and CLI that backmaps coarse-grained protein structures (C-alpha traces or partially complete structures) into all-atom models using a diffusion-based equivariant graph neural network (`CompleteLocalFrameEGNN`). It also performs idealized hydrogen/OXT placement with automatic disulfide detection, iterative structure refinement (ring penetrations, chirality, steric clashes including `HETATM` obstacles), and optional in-memory OpenMM energy minimization.

Authoritative package metadata lives in `pyproject.toml`:
- **Package**: `cgback` (CLI entry point: `cgback = cgback.backmapper_app:main`, public Python API in `cgback/__init__.py`)
- **Python**: `>=3.10.0` (`.python-version` is `3.10`)
- **Build backend**: Hatchling (`hatchling.build`); packaged checkpoints live under `src/cgback/checkpoints/`, and `.agents`/`AGENTS.md` are excluded from sdists via `[tool.hatch.build.targets.sdist]`
- **Runtime dependencies**: `numpy>=2.1.0`, `scipy>=1.15.0`, `torch>=2.5.0`, `rich>=13.9.4`
- **Optional extras**: `openmm` (`openmm>=8.2.0`) and `openmm-cuda12` (`openmm[cuda12]>=8.2.0`) — mutually exclusive in `[tool.uv] conflicts`
- **Dev dependencies**: PEP 735 `[dependency-groups] dev` (`pytest>=8.3.5`)
- **Linting & CI**: `[tool.ruff]` in `pyproject.toml` (`select = ["E", "F", "W", "I", "UP"]`, `ignore = ["E501"]`) and `.github/workflows/ci.yml` (`ubuntu-latest`, `macos-latest`, `windows-latest`)

## Architecture & Pipeline

`Backmapper.backmap()` / `Backmapper.backmap_file()` in `src/cgback/backmapper.py` orchestrates six sequential stages:

1. **System setup** (`parser.py`, `system.py`, `topology.py`): Parses `.pdb` or `.cif` in-process (no `multiprocessing.Pool`) into a `System` dataclass (`chain_ids`, `residue_types`, `loc_types`, `heavy_coordinates (N, 15, 3)`, `hydrogen_coordinates (N, 16, 3)`, `heavy_mask`, `hydrogen_mask`, plus preserved metadata: `chain_names`, `residue_numbers`, `insertion_codes`, `ter_after_residue`, `cryst1`, `hetatm_records`, `hetatm_coordinates`). Handles RCSB mmCIF `group_PDB == "ATOM"`, altlocs (preferring `' '`/`'A'`), insertion codes, first-`MODEL` parsing with warning on extra models, chain breaks (`CA-CA > 4.5 Å`), and residue/atom aliases (`HSD/HSE/HSP/HID/HIE/HIP -> HIS`, `CYX -> CYS`, `ASH -> ASP`, `GLH -> GLU`, `LYN -> LYS`, `MSE -> MET`, `OT1/OT2`, `HN -> H`, etc.). `--ignore-existing` wipes all non-CA coordinates and marks all residues for regeneration.
2. **Dataset & sampling** (`dataset.py`, `dataloader.py`, `diffuser.py`, `egnn.py`, `schedulers.py`): Lazily builds per-residue local graphs for masked residues using batched `cKDTree.query_ball_point` (`cutoff = 8.0 Å` for standard models) and cached complete-graph edge templates, encodes 60-dim one-hot node features (`36` heavy atom types + `20` residues + `4` connectivity states), and runs reverse diffusion with `Diffuser`, `CosineScheduler`, hoisted static `hu` projection, and `CompleteLocalFrameEGNN`.
3. **Hydrogen & OXT placement** (`hydrogen.py`, `topology.py`): Deterministically places idealized hydrogens (element-accurate X–H bond lengths, unit-normalized tetrahedral `cx3h1`, zero-norm guards) and C-terminal `OXT` (`1.24 Å`) for masked residues, preserves existing histidine `HD1`/`HE2` protonation (defaulting to `HD1`), and skips `HG` on disulfide-bonded cysteines (`CYX`).
4. **Iterative structure fixing** (`penetration.py`, `hydrogen.py`, `clash.py`, `backmapper.py`): Reuses the loaded model when `--fix-structure-model == --model` (otherwise loads `--fix-structure-model`) and loops up to `--fix-structure-max-iterations` using incremental dirty-set updates for:
   - aromatic/proline ring penetrations (`penetration.py`, `10.0 Å` CA KDTree, explicit cyclic ring order, `GLN`/`GLU` `CD–NE2`/`CD–OE2`, and inter-residue `C[i]–N[i+1]` peptide bonds),
   - chirality errors (`hydrogen.py`: `CA` L-form for non-`GLY`, `CB(S)` for `ILE`, `CB(R)` for `THR`),
   - steric clashes (`clash.py`, `20.0 Å` CA KDTree, `1.2 Å` cutoff, vectorized in-process NumPy, chain-aware adjacent masking, and passthrough `HETATM` clash obstacles).
   Affected residues are selectively resampled with fresh `x_T` noise via `subsystem_from_indexes` / `update_system_from_subsystem`, with incremental hydrogen and ring-descriptor refreshes.
5. **Energy minimization** (`minimization.py`, optional): When `-e` is enabled and OpenMM is installed (and `--skip-add-hydrogen` is not set), builds an `openmm.app.Topology` directly in memory (with disulfide bonds and no temp-file round-trip) and runs AMBER99SB-ILDN + AMBER99 OBC minimization (`CutoffNonPeriodic`), keeping `CA` and unmasked atoms fixed unless `--energy-minimization-ignore-existing` is passed.
6. **Output writing** (`parser.py`): Writes metadata-preserving `.pdb` or `.cif` output (with `CRYST1`, `HETATM`, `occupancy=1.0` in mmCIF, and `-k` intermediate suffixes placed before the extension such as `out_#1-SAMPLING.pdb`).

## Repository Layout

- `src/cgback/__init__.py` — public Python library API (`Backmapper`, `System`, `load`, `backmap`, `write`, `__version__`, typed `CGBackError` exceptions).
- `src/cgback/topology.py` — single source of truth for residue/atom/hydrogen encoders, bond tables, cyclic ring groups, X–H bond lengths, aliases, and disulfide detection.
- `src/cgback/backmapper_app.py` — `argparse` CLI entry point (including hidden `--debug` and `--custom-model-*` flags); exits with status `1` on errors.
- `src/cgback/backmapper.py` — reusable `Backmapper` engine, RNG seeding, checkpoint loading (`S`, `M`, `L`, `C`, `weights_only=True` with legacy custom fallback), and profiling.
- `src/cgback/system.py` — `System` and `HetatmRecord` dataclasses, `clone()`, and subsystem slicing/update helpers.
- `src/cgback/parser.py` — in-process metadata-preserving PDB/mmCIF readers & writers and intermediate filename helper.
- `src/cgback/dataset.py`, `src/cgback/dataloader.py` — local graph construction (`ProteinDataset`, cached edge templates) and batch collation (`collate_fn`, `int32` counts).
- `src/cgback/diffuser.py` — single `Diffuser` class (no `DDIM` or `ABC` boilerplate) with hoisted static `hu` projection.
- `src/cgback/egnn.py` — `EGCL`/`EGNN` and `CompleteLocalFrameEGCL`/`CompleteLocalFrameEGNN`.
- `src/cgback/schedulers.py` — `BaseScheduler`, `LinearScheduler`, and `CosineScheduler`.
- `src/cgback/hydrogen.py` — geometric hydrogen/OXT placement (full and incremental) and chirality verification.
- `src/cgback/clash.py` — KDTree neighbor search, scalar `find_clash` reference, batch-vectorized `find_clashes`, `HETATM` clash detection, and incremental `update_clashes`.
- `src/cgback/penetration.py` — `RingDescriptor`, `find_penetration` reference, `find_penetrations`, and incremental `update_penetrations`.
- `src/cgback/minimization.py` — optional in-memory OpenMM minimization (`minimize_energy` / `energy_minimization`, `MinimizationError`).
- `src/cgback/checkpoints/*.pt` — slimmed model-weight-only checkpoints (`S`: 2L/20T, `M`: 3L/20T, `L`: 4L/20T; ~6.2 MB total).
- `tests/` — pytest suite (`test_api.py`, `test_backmapper.py`, `test_clash.py`, `test_dataset.py`, `test_diffuser.py`, `test_e2e_v120.py`, `test_egcl.py`, `test_egnn.py`, `test_hydrogen.py`, `test_minimization.py`, `test_parser.py`, `test_penetration.py`, `test_schedulers.py`, `test_topology.py`) and golden fixtures in `tests/data/`.
- `.github/workflows/ci.yml` — cross-platform CI (`ubuntu-latest`, `macos-latest`, `windows-latest`).
- `.agents/` — scoped workspace rules (`.agents/rules/`) and domain-specific runbook skills (`.agents/skills/`).
- `CHANGES.md`, `pyproject.toml`, `uv.lock`, `pylock.toml` — release notes, packaging, and lockfiles.

## Environment Setup & Common Commands

Prefer `uv` (repo tracks both `uv.lock` and `pylock.toml`):

```bash
uv sync --dev
# Optional OpenMM support (choose at most one; they conflict):
uv sync --dev --extra openmm
uv sync --dev --extra openmm-cuda12
```

Without `uv`, install editable with PEP 735 dependency groups (note `--group dev`, not `.[dev]`):

```bash
python3.10 -m venv .venv
source .venv/bin/activate
pip install -e . --group dev
```

Common verification commands:

```bash
# Lint with ruff
uvx ruff check src/ tests/

# Run full test suite (CPU-only, no OpenMM required)
uv run pytest

# Run a single module or test case
uv run pytest tests/test_parser.py
uv run pytest tests/test_backmapper.py::test_cgback_app_run

# Collect tests without executing
uv run pytest --collect-only -q

# CLI smoke test (always write outputs to /tmp)
uv run cgback tests/data/cg_2lcn.pdb -o /tmp/out.pdb -m S -d cpu -v

# Build sdist and wheel
uv build
```

## Core Invariants & Engineering Conventions

- **Determinism & golden tolerances**: `Backmapper.setup_rng_seed` seeds `random`, `numpy`, `torch`, and `torch.cuda`. Golden tests in `tests/test_backmapper.py` check exact header/column formatting, coordinate tolerances (`abs_tol=1e-2` or `1e-3`), and physical invariants (0 clashes, 0 penetrations, 0 chirality errors, valid peptide bond lengths). Preserve deterministic execution order and RNG consumption unless intentionally updating goldens.
- **Single-source-of-truth topology**: `src/cgback/topology.py` owns all canonical residue/atom/hydrogen encoders, bond tables, cyclic ring groups, and X–H lengths. Keep `dataset.py`, `backmapper.py` (`coordinates_from_batches`), `hydrogen.py`, `clash.py`, `penetration.py`, `parser.py`, and `minimization.py` synchronized with `topology.py`.
- **Metadata-preserving PDB/mmCIF formats**: Preserve original chain IDs, residue numbering, insertion codes, `TER` breaks, `CRYST1`, and passthrough `HETATM` records. In PDB inputs with multiple proteins, `TER` records delimit separate chains even when chain letters repeat.
- **In-process structure fixing**: `parser.py`, `clash.py`, and `penetration.py` run in-process without `multiprocessing.Pool`. Keep vectorized and incremental paths (`find_clashes`/`update_clashes`, `find_penetrations`/`update_penetrations`) strictly equivalent to their scalar reference paths (`find_clash`, `find_penetration`).
- **Checkpoint & CLI compatibility**: Do not change `CompleteLocalFrameEGNN` (including its batch-mean centering for `v1.2.x` weight fidelity) or `Diffuser` parameter names/shapes or checkpoint filenames without migrating weights. Packaged `S`/`M`/`L` checkpoints store weights only and load with `weights_only=True` (with legacy fallback for `-m C`). Preserve public CLI flags, Python API signatures, and typed exceptions unless explicitly tasked to change them.
- **Optional OpenMM boundary**: `cgback` and `cgback.backmapper` must continue to import and run cleanly without `openmm` installed.
- **Code quality & style**: Follow `[tool.ruff]` in `pyproject.toml` (`uvx ruff check src/ tests/`). Add type hints to new public helpers without unnecessary churn.
- **Clean workspace & artifacts**: Never commit generated outputs (`out.pdb`, intermediate files, `dist/`, `build/`, `.venv/`, caches). Only modify `tests/data/` fixtures when intentionally updating expected behavior.
- **Git & branching conventions**: Use very short lowercase conventional commit messages (`feat: ...`, `fix: ...`, `perf: ...`, `docs: ...`, `test: ...`); never amend commits already pushed to `origin`. If `git commit` reports missing author identity on this host, pass `-c user.name="Diego Ugarte" -c user.email="diego.ugarte@outlook.com"`. Develop on `work`, keep `work` across releases, fast-forward merge `work` into `main` for releases, and keep `AGENTS.md`/`.agents/` refreshed when architecture or workflows change.

## Workspace Customizations (`.agents/`)

Specialized rules and procedural runbooks live under `.agents/`:
- `.agents/rules/` — file-scoped constraints automatically applied when editing parser/formats, structure fixing, diffusion/checkpoints, or tests/packaging.
- `.agents/skills/` — on-demand runbooks (`cgback-verification`, `structure-fixing-optimization`, `parser-and-system-changes`, `model-and-checkpoint-changes`, `release-cgback`) with detailed reference tables under `references/`.

## Safe Agent Workflow

1. Read the target module, its matching `tests/test_*.py`, and any relevant `.agents/skills/` runbook before editing.
2. Make the smallest change that satisfies the task.
3. Run focused unit tests and `uvx ruff check src/ tests/` first, then the full `uv run pytest` suite (plus a `/tmp` CLI smoke test when touching CLI, parser, or pipeline code).
4. Review `git status` and `git diff` before finishing, and report exact commands run and results.
