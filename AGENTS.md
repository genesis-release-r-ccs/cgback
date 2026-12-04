# AGENTS.md

Repository guidance for AI coding agents working on **CGBack**.

## Project Overview

CGBack (`cgback`) is a Python package and CLI that backmaps coarse-grained protein structures (C-alpha traces or partially complete structures) into all-atom models using a diffusion-based equivariant graph neural network (`CompleteLocalFrameEGNN`). It also performs idealized hydrogen/OXT placement, iterative structure refinement (ring penetrations, chirality, steric clashes), and optional OpenMM energy minimization.

Authoritative package metadata lives in `pyproject.toml`:
- **Package**: `cgback` (CLI entry point: `cgback = cgback.backmapper_app:main`)
- **Python**: `>=3.10.0` (`.python-version` is `3.10`)
- **Build backend**: Hatchling (`hatchling.build`) with checkpoint package data declared in `MANIFEST.in`
- **Runtime dependencies**: `numpy>=2.1.0`, `scipy>=1.15.0`, `torch>=2.5.0`, `rich>=13.9.4`
- **Optional extras**: `openmm` (`openmm>=8.2.0`) and `openmm-cuda12` (`openmm[cuda12]>=8.2.0`) — mutually exclusive in `[tool.uv] conflicts`
- **Dev dependencies**: PEP 735 `[dependency-groups] dev` (`pytest>=8.3.5`)

## Architecture & Pipeline

`Backmapper.run()` in `src/cgback/backmapper.py` orchestrates six sequential stages:

1. **System setup** (`parser.py`, `system.py`): Parses `.pdb` or `.cif` into a `System` dataclass (`chain_ids`, `residue_types`, `loc_types`, `heavy_coordinates (N, 15, 3)`, `hydrogen_coordinates (N, 16, 3)`, `heavy_mask`, `hydrogen_mask`). Normalizes CHARMM/AMBER residue and atom aliases (`HSD/HSE/HSP/HID/HIE/HIP -> HIS`, `OT1/OT2`, `HN -> H`, etc.) and marks missing heavy/hydrogen atoms via masks. `--ignore-existing` wipes all non-CA coordinates and marks all residues for regeneration.
2. **Dataset & sampling** (`dataset.py`, `dataloader.py`, `diffuser.py`, `egnn.py`, `schedulers.py`): Builds per-residue local graphs around `CA` neighbors within `cutoff` (`8.0 Å` for standard models), encodes 60-dim one-hot node features (`36` heavy atom types + `20` residues + `4` connectivity states), and runs `DDPM` or `DDIM` reverse diffusion with `CosineScheduler` and `CompleteLocalFrameEGNN` to reconstruct heavy atoms relative to each residue's `CA`.
3. **Hydrogen & OXT placement** (`hydrogen.py`): Deterministically places idealized hydrogens and C-terminal `OXT` (`1.24 Å`) for masked residues, preserving existing histidine `HD1`/`HE2` protonation when present (defaulting to `HD1`).
4. **Iterative structure fixing** (`penetration.py`, `hydrogen.py`, `clash.py`, `backmapper.py`): Loads `--fix-structure-model` and loops up to `--fix-structure-max-iterations` detecting:
   - aromatic/proline ring penetrations (`penetration.py`, `10.0 Å` CA KDTree),
   - chirality errors (`hydrogen.py`: `CA` L-form for non-`GLY`, `CB(S)` for `ILE`, `CB(R)` for `THR`),
   - steric clashes (`clash.py`, `20.0 Å` CA KDTree, `1.2 Å` cutoff, vectorized in-process NumPy).
   Affected residues are selectively resampled via `subsystem_from_indexes` / `update_system_from_subsystem`, hydrogens refreshed, and ring descriptors updated in place.
5. **Energy minimization** (`minimization.py`, optional): When `-e` is enabled and OpenMM is installed (and `--skip-add-hydrogen` is not set), writes a temporary mmCIF, runs AMBER99SB-ILDN + AMBER99 OBC minimization (`CutoffNonPeriodic`), keeping `CA` and unmasked atoms fixed unless `--energy-minimization-ignore-existing` is passed.
6. **Output writing** (`parser.py`): Writes fixed-width `.pdb` or `.cif` output (and intermediate `#1-*`, `#2-*`, `#3-*` files when `-k` is set).

## Repository Layout

- `src/cgback/backmapper_app.py` — `argparse` CLI entry point (including hidden `--debug` and `--custom-model-*` flags).
- `src/cgback/backmapper.py` — `Backmapper` orchestration, RNG seeding, model loading (`S`, `M`, `L`, `C`), and profiling.
- `src/cgback/system.py` — `System` dataclass and subsystem slicing/update helpers.
- `src/cgback/parser.py` — PDB/mmCIF readers & fixed-width writers, residue/atom/location encoders, alt-name maps.
- `src/cgback/dataset.py`, `src/cgback/dataloader.py` — local graph construction (`ProteinDataset`) and batch collation (`collate_fn`).
- `src/cgback/diffuser.py` — `BaseDiffuser`, `DDPM`, and `DDIM`.
- `src/cgback/egnn.py` — `EGCL`/`EGNN` and `CompleteLocalFrameEGCL`/`CompleteLocalFrameEGNN`.
- `src/cgback/schedulers.py` — `BaseScheduler`, `LinearScheduler`, and `CosineScheduler`.
- `src/cgback/hydrogen.py` — geometric hydrogen/OXT placement and chirality verification.
- `src/cgback/clash.py` — KDTree neighbor search, scalar `find_clash` reference, and batch-vectorized `find_clashes`.
- `src/cgback/penetration.py` — ring/bond topology tables, `RingDescriptor`, `find_penetration` reference, and `find_penetrations`.
- `src/cgback/minimization.py` — optional OpenMM minimization integration.
- `src/cgback/checkpoints/*.pt` — packaged model weights (`S`: 2L/20T, `M`: 3L/20T, `L`: 4L/20T, plus 3L/10T custom checkpoint).
- `tests/` — pytest suite (`test_backmapper.py`, `test_clash.py`, `test_dataset.py`, `test_diffuser.py`, `test_egcl.py`, `test_egnn.py`, `test_parser.py`, `test_penetration.py`, `test_schedulers.py`) and golden fixtures in `tests/data/`.
- `.agents/` — scoped workspace rules (`.agents/rules/`) and domain-specific runbook skills (`.agents/skills/`).
- `CHANGES.md`, `MANIFEST.in`, `pyproject.toml`, `uv.lock`, `pylock.toml` — release notes, packaging, and lockfiles.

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

- **Determinism & golden tolerances**: `Backmapper.setup_rng_seed` seeds `random`, `numpy`, `torch`, and `torch.cuda`. Golden tests in `tests/test_backmapper.py` check exact header/column formatting and compare coordinates with `abs_tol=1e-2` (for several full-pipeline runs) or `abs_tol=1e-3`. Preserve deterministic execution order and RNG consumption unless intentionally updating goldens.
- **Cross-module atom-index sync**: `BACKBONE_ATOM_TYPE_ENCODER` and `HEAVY_ATOM_TYPE_ENCODER` (`parser.py`) must remain synchronized with `ATOM_NAME_DICT` (`dataset.py`), `Backmapper.coordinates_from_batches` (`backmapper.py`), `hydrogen.py`, `clash.py`, `penetration.py`, and `minimization.py`.
- **Fixed-width PDB/mmCIF formats**: Small column/spacing changes in `parser.py` break golden tests, downstream molecular tools, and OpenMM's `PDBxFile` loader in `minimization.py`. In PDB inputs with multiple proteins, `TER` records delimit separate chains even when chain letters repeat.
- **In-process structure fixing**: `clash.py` and `penetration.py` deliberately run in-process without `multiprocessing.Pool` to avoid startup/serialization overhead and maintain determinism. Keep vectorized/aggregate paths (`find_clashes`, `find_penetrations`) strictly equivalent to their scalar reference paths (`find_clash`, `find_penetration`).
- **Checkpoint & CLI compatibility**: Do not change `CompleteLocalFrameEGNN` / `BaseDiffuser` parameter names/shapes or checkpoint filenames without maintaining weight compatibility and packaging (`MANIFEST.in`). Preserve public CLI flags and defaults in `backmapper_app.py` unless explicitly tasked to change them.
- **Optional OpenMM boundary**: `cgback.backmapper` must continue to import and run cleanly without `openmm` installed.
- **Minimal, local style**: Match existing code style; no formatter/linter is configured in `pyproject.toml`. Add type hints to new public helpers without broad mechanical rewrites.
- **Clean workspace & artifacts**: Never commit generated outputs (`out.pdb`, intermediate files, `dist/`, `build/`, `.venv/`, caches). Only modify `tests/data/` fixtures when intentionally updating expected behavior.

## Workspace Customizations (`.agents/`)

Specialized rules and procedural runbooks live under `.agents/`:
- `.agents/rules/` — file-scoped constraints automatically applied when editing parser/formats, structure fixing, diffusion/checkpoints, or tests/packaging.
- `.agents/skills/` — on-demand runbooks (`cgback-verification`, `structure-fixing-optimization`, `parser-and-system-changes`, `model-and-checkpoint-changes`, `release-cgback`) with detailed reference tables under `references/`.

## Safe Agent Workflow

1. Read the target module, its matching `tests/test_*.py`, and any relevant `.agents/skills/` runbook before editing.
2. Make the smallest change that satisfies the task.
3. Run focused unit tests first, then the full `uv run pytest` suite (plus a `/tmp` CLI smoke test when touching CLI, parser, or pipeline code).
4. Review `git status` and `git diff` before finishing, and report exact commands run and results.
