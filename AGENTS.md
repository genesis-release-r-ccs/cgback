# AGENTS.md

Repository guidance for AI coding agents working on **CGBack**.

## Project Overview

CGBack (`cgback`) is a Python package, library API, and CLI that backmaps coarse-grained protein structures (C-alpha traces or partially complete structures) into all-atom models using a diffusion-based equivariant graph neural network (`CompleteLocalFrameEGNN`). It also performs idealized hydrogen/OXT placement with automatic disulfide detection, iterative structure refinement (ring penetrations, chirality, steric clashes including `HETATM` obstacles), and optional in-memory OpenMM energy minimization.

Authoritative package metadata lives in `pyproject.toml`:
- **Package**: `cgback` (CLI entry point: `cgback = cgback.backmapper_app:main`, public Python API in `cgback/__init__.py`, PEP 561 `src/cgback/py.typed`)
- **Python**: `>=3.10.0` (tested on `3.10–3.13`; `.python-version` is `3.10`)
- **Build backend**: Hatchling (`hatchling.build`); packaged checkpoints live under `src/cgback/checkpoints/`, and `.agents`/`AGENTS.md`/`assets`/`uv.lock`/`pylock.toml` are excluded from sdists via `[tool.hatch.build.targets.sdist]`
- **Runtime dependencies**: `numpy>=1.26.0`, `scipy>=1.13.0`, `torch>=2.4.0` (zero `rich`/UI dependencies; custom `isolf`-style terminal UI in `src/cgback/ui.py`)
- **Optional extras**: `openmm` (`openmm>=8.2.0`), `openmm-cuda12` (`openmm[cuda12]>=8.2.0`) — mutually exclusive in `[tool.uv] conflicts` — and `traj` (`mdtraj>=1.10.0`)
- **Dev dependencies**: PEP 735 `[dependency-groups] dev` (`pytest>=8.3.5`, `mypy>=1.11.0`, pinned `ruff==0.17.6`)
- **Linting & CI**: `[tool.ruff]` (`select = ["E", "F", "W", "I", "UP", "B", "SIM", "C4"]`, `ignore = ["E501"]`), `[tool.mypy]`, and manual-only `.github/workflows/ci.yml` (`workflow_dispatch` on `work`/`main`; disabled on private `origin`, so local verification is the primary gate)

## Architecture & Pipeline

`Backmapper.backmap()` / `Backmapper.backmap_with_report()` / `Backmapper.backmap_file()` / `Backmapper.backmap_trajectory()` in `src/cgback/backmapper.py` orchestrate six sequential stages:

1. **System setup** (`parser.py`, `system.py`, `topology.py`, `trajectory.py`): Parses `.pdb`, `.cif`, `.pdb.gz`, or `.cif.gz` in-process (no `multiprocessing.Pool`) into validated `System` dataclasses (`chain_ids`, `residue_types`, `loc_types`, `heavy_coordinates (N, 15, 3)`, `hydrogen_coordinates (N, 16, 3)`, `heavy_mask`, `hydrogen_mask`, plus preserved metadata: `chain_names`, `residue_numbers`, `insertion_codes`, `ter_after_residue`, `is_chain_break_after`, `cryst1`, `box_vectors`, `protonation_states`, `heavy_b_factors`, `hydrogen_b_factors`, `heavy_occupancies`, `hetatm_records`, `hetatm_coordinates`). Handles case-insensitive RCSB mmCIF STAR keywords/tags, wrapped rows & `;` blocks, multi-`data_` blocks, ESD uncertainties, reserved-token quoting, distinct `label_asym_id`, `_cell`/`_symmetry` & per-frame multi-`MODEL` `CRYST1` round-trips, altlocs, insertion codes, non-protein `ATOM` passthrough (DNA/RNA, covalently bonded `ACE`/`NME` caps via `TerminalCaps`, PTMs, solvent/lipids), digit-prefixed and blank-element hydrogens (`HG`/`1HG`/`HE`/`1HB`/`1H`), `OXT`-safe heavy masking, disulfide-aware `CYX` hydrogen masking, Hybrid-36 resnums/serials, wwPDB col-14 alignment, `NaN`/overflow/corrupt-`.gz` guards, configurable `--chain-break-cutoff` (`4.5 Å`, `0` disables), first-`MODEL` default with `--all-models` opt-in, and optional `mdtraj`/`MDAnalysis` trajectories (with per-frame `chain_break_cutoff` updates). `--ignore-existing` wipes all non-CA coordinates and marks all residues for regeneration.
2. **Dataset & streaming sampling** (`dataset.py`, `dataloader.py`, `diffuser.py`, `egnn.py`, `schedulers.py`, `models.py`): Lazily loads checkpoints via `importlib.resources.as_file` (`weights_only=True`, `fork_rng` isolated) and builds per-residue local graphs via vectorized `collate_protein_batch` and batched `cKDTree.query_ball_point` (`cutoff = 8.0 Å`), encoding 60-dim node features. Runs 100% pure-PyTorch streaming `O(batch)` reverse diffusion (`EdgeBudgetBatchSampler` via `--max-edges`, `--precision {fp32,bf16,fp16}` with `is_bf16_supported()` and CPU/MPS fallback guards, tiled `--compile` with writable cache fallback, local `torch.Generator` with native on-device RNG when `seed=None`, precomputed non-persistent scheduler buffers with zero GPU syncs, `CompleteLocalFrameEGNN` with `center_batch=False` (`m = 0`), `sqrt(u + 1e-12)` backward stability, hoisted fused `w_all` / Layer-0 static projections, decoupled geometry/MLP tiling, and final-layer edge pruning). Supports cross-sample (`--num-samples K`) and non-coherent trajectory batching with per-frame seed parity, plus SDEdit warm-start (`--temporal-coherence`, `--warm-start-step`).
3. **Hydrogen & OXT placement** (`hydrogen.py`, `topology.py`): Decouples C-terminal `OXT` (`1.24 Å`, skipped on `NME`-capped termini and preserved when `--skip-sampling` is set) from `--skip-add-hydrogen`; residue-type-vectorized deterministic placement with element-accurate X–H lengths, unit-normalized tetrahedral `cx3h1`, zero-norm guards, explicit protonation preservation (`HID/HIE/HIP/CYX/CYM/ASH/GLH/LYN`), `CYM`/single-residue-aware disulfide `HG` sync, `ACE`-cap-aware N-terminal placement, and unmasked follower amide-`H` sync.
4. **Iterative guided structure fixing** (`refinement.py`, `penetration.py`, `hydrogen.py`, `clash.py`): Inherits primary `--model` (including `"C"`) when `--fix-structure-model` is unset, detects unfixable `CA`–`CA`, per-obstacle `CA`–`HETATM`, and `> 5.0 Å` peptide gaps upfront (anti-starvation), warns on and guards isolated single-residue (`NTER | CTER`) fragments, and loops up to `--fix-structure-max-iterations` using incremental dirty-set updates (including disulfide symmetric-difference sync) for:
   - aromatic/proline ring penetrations (`penetration.py`, `15.0 Å` signed-winding, bounding-sphere culling + reverse index, `GLN`/`GLU`, disulfide `SG–SG`, `PRO` shared-vertex exclusion, and both endpoints of `C[i]–N[i+1]` peptide bonds),
   - chirality errors (`hydrogen.py`: non-`GLY` `CA`, `ILE CB(S)`, `THR CB(R)` with planar/`NaN` guards),
   - intra-residue covalent bond-length errors (`hydrogen.py`: `[0.85, 1.90] Å`, `2.15 Å` for sulfur bonds),
   - peptide geometry errors (`hydrogen.py`: canonical `C–N` in `[1.15, 1.55] Å` with `0.005 Å` internal refinement margin, non-`PRO` *cis*-`ω`),
   - steric clashes (`clash.py`, pair-class cutoffs `1.6 Å` heavy–heavy and `1.2 Å` heavy–H/H–H, exact 1–2/1–3 intra & cross-peptide exclusions, `ACE`/`NME` cap exclusions, intra-residue clashes, atom-level `cKDTree`, and passthrough `HETATM`/non-protein obstacles).
   Affected residues are selectively resampled with fresh `x_T` noise using **coupled H-protrusion-aware obstacle (`2.5 Å`), cap-tether & peptide-bond guidance** (`--no-guided-fixing`, `--guidance-strength`), stagnant pocket expansion (`stagnant >= 4`), and a **unified device-agnostic policy** (`K=1` greedy rollback with stagnation escape + `K=2..4` candidate batching for `m_bad <= 16` after iter 0 with fast short-circuit scoring). Final `QualityReport` and `--strict` use canonical bounds (enforced even with `--skip-fix-structure` and after minimization).
5. **Energy minimization** (`minimization.py`, optional): When `-e` is enabled and OpenMM is installed, builds an `openmm.app.Topology` directly in memory using **AMBER14SB (`amber14`) + GBn2 (`gbn2`)** by default (with `amber99sbildn`, `obc`, `vacuum` selectable), Option B pinning (`--energy-minimization-ignore-existing` unpins existing non-`CA` atoms; `--energy-minimization-ca-restraint {frozen,free,<K>}` controls `CA` independently), frozen steric obstacle spheres for `HETATM`/non-protein atoms (excluding covalently bonded `ACE`/`NME` cap atoms, with full element inference), optional `--energy-minimization-pbc` with triclinic lattice reduction and perpendicular-height cutoff clamping, safe exclusion of isolated single-residue (`NTER | CTER`) fragments with a warning, `CYX`/`CYM` disulfide gating, per-residue hydrogen completeness verification, `CUDA`/`OpenCL`/`CPU`/`Reference` fallback, `NaN` and `ValueError`-to-`MinimizationError` guards, real RMS force reporting, and initial/final energy in `BackmapReport`.
6. **Output & reporting** (`parser.py`, `ui.py`, `backmapper_app.py`): Writes metadata-preserving `.pdb`/`.cif`/`.gz` output (single or multi-`MODEL`), optional `--report FILE` (explicit path required; RFC 8259 strict JSON with `allow_nan=False`) (`QualityReport`/`BackmapReport`), `--check-only` auditing (supporting `--all-models` and `-t`), and zero-dependency `isolf`-style terminal output strictly on `stderr`.

## Repository Layout

- `src/cgback/__init__.py` — public Python library API (PEP 562 lazy exports deferring `torch`/`scipy`; `Backmapper`, `BackmapConfig`, `RefinementConfig`, `MinimizationConfig`, `CustomModelConfig`, `QualityReport`, `BackmapReport`, `System`, `load`, `load_models`, `backmap`, `backmap_trajectory`, `write`, `write_models`, `check_quality`, `__version__`, typed `CGBackError` exceptions, `NullHandler` logging).
- `src/cgback/exceptions.py` — canonical `CGBackError` exception hierarchy (`InputFileError` inherits directly from `CGBackError`, unified `MinimizationError = EnergyMinimizationError`, `RefinementError`).
- `src/cgback/config.py` — frozen validated configuration dataclasses, device resolution, and `.gz`-aware path validators.
- `src/cgback/topology.py` — single source of truth for encoders, bond tables, exact 1–2/1–3 intra & cross-peptide masks, cyclic ring groups, X–H lengths, VDW radii, aliases, box/CRYST1 helpers, and disulfide detection.
- `src/cgback/ui.py` & `src/cgback/backmapper_app.py` — zero-dependency `isolf`-style terminal UI (TrueColor/256/16/plain, `--no-color`, `--ascii`, `-q`, thread-safe spinner) and `argparse` CLI entry point.
- `src/cgback/backmapper.py`, `src/cgback/models.py`, `src/cgback/refinement.py`, `src/cgback/trajectory.py` — modular `Backmapper` engine, checkpoint loading, guided refinement/reporting, and trajectory/SDEdit frame transport.
- `src/cgback/system.py` & `src/cgback/parser.py` — validated `System`/`HetatmRecord` dataclasses (`from_ca_coords`, `.sequence`, `.check_quality`, string serializers) and metadata-preserving PDB/mmCIF/.gz I/O.
- `src/cgback/dataset.py`, `src/cgback/dataloader.py`, `src/cgback/diffuser.py`, `src/cgback/egnn.py`, `src/cgback/schedulers.py` — local graph construction, `EdgeBudgetBatchSampler`, `Diffuser`, `CompleteLocalFrameEGNN` (`m=0`), and precomputed schedulers.
- `src/cgback/hydrogen.py`, `src/cgback/clash.py`, `src/cgback/penetration.py`, `src/cgback/minimization.py` — hydrogen/OXT/chirality/peptide geometry, exact atom-level clash detection, 15 Å signed-winding ring penetration, and optional in-memory OpenMM minimization.
- `src/cgback/checkpoints/*.pt`, `src/cgback/py.typed` — slimmed model-weight-only checkpoints (`S`, `M`, `L`; ~6.2 MB total) and PEP 561 typing marker.
- `tests/` — modular pytest suite (`test_api.py`, `test_backmapper.py`, `test_clash.py`, `test_dataset.py`, `test_diffuser.py`, `test_e2e_cli_and_formats.py`, `test_e2e_invariants.py`, `test_egcl.py`, `test_egnn.py`, `test_hydrogen.py`, `test_minimization.py`, `test_parser.py`, `test_penetration.py`, `test_refinement.py`, `test_schedulers.py`, `test_topology.py`, `test_trajectory.py`, `test_ui.py`) and golden fixtures in `tests/data/`.
- `.github/workflows/ci.yml` — manual `workflow_dispatch`-only CI definition (disabled on private `origin`).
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
# Lint with ruff (pinned in dev group)
uv run ruff check src/ tests/

# Static type check
uv run mypy src/cgback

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

- **Determinism & golden tolerances**: `Backmapper` uses an isolated local `torch.Generator` (seeded via `os.urandom` when `seed=None`, including on `DataLoader`) and `torch.random.fork_rng` on model init so global RNG state is never mutated. Golden tests in `tests/test_backmapper.py` check exact header/column formatting, coordinate tolerances (`abs_tol=1e-2` for neural backmapping cases across CPUs; `abs_tol=1e-3` for deterministic geometry-only cases), and physical invariants (0 clashes, 0 penetrations, 0 chirality errors, 0 covalent bond-length errors, 0 peptide errors). Preserve deterministic execution order and RNG consumption unless intentionally updating goldens.
- **Single-source-of-truth topology**: `src/cgback/topology.py` owns all canonical residue/atom/hydrogen encoders, bond tables, cyclic ring groups, and X–H lengths. Keep `dataset.py`, `backmapper.py` (`_scatter_batch_coordinates`), `hydrogen.py`, `clash.py`, `penetration.py`, `parser.py`, and `minimization.py` synchronized with `topology.py`.
- **Metadata-preserving PDB/mmCIF formats**: Preserve original chain IDs, residue numbering, insertion codes, `TER` breaks, `CRYST1`, and passthrough `HETATM` records. In PDB inputs with multiple proteins, `TER` records delimit separate chains even when chain letters repeat.
- **In-process structure fixing**: `parser.py`, `clash.py`, and `penetration.py` run in-process without `multiprocessing.Pool`. Keep vectorized and incremental paths (`find_clashes`/`update_clashes`, `find_penetrations`/`update_penetrations`) strictly equivalent to their scalar reference paths (`find_clash`, `find_penetration`).
- **Checkpoint & CLI compatibility**: Do not change `CompleteLocalFrameEGNN` (`center_batch=False` CA-centered default for strict batch-size invariance) or `Diffuser` parameter names/shapes or checkpoint filenames without migrating weights. Packaged `S`/`M`/`L` checkpoints store weights only and load with `weights_only=True` (with legacy fallback for `-m C`). Preserve public CLI flags, Python API signatures, and typed exceptions unless explicitly tasked to change them.
- **Optional OpenMM boundary**: `cgback` and `cgback.backmapper` must continue to import and run cleanly without `openmm` installed.
- **General, hardware-agnostic pure-PyTorch optimizations**: Keep all CPU and GPU optimizations portable across Linux, macOS (Apple Silicon/MPS), Windows (CPU/CUDA), x86/ARM, and older/newer GPUs. Do **not** introduce custom Triton/CUDA/C++/AVX-512 kernels, binary wheels (`cibuildwheel`), host-specific SRAM/warp/chunk tuning, private framework internals, or CPU-vs-GPU algorithmic forks; keep `cgback` a pure-Python `py3-none-any` wheel.
- **Code quality & style**: Follow `[tool.ruff]` in `pyproject.toml` (`uv run ruff check src/ tests/`). Add type hints to new public helpers without unnecessary churn.
- **Clean workspace & artifacts**: Never commit generated outputs (`out.pdb`, intermediate files, `dist/`, `build/`, `.venv/`, caches). Only modify `tests/data/` fixtures when intentionally updating expected behavior.
- **Git & branching conventions**: Use short lowercase conventional commit messages (`feat: ...`, `fix: ...`, `perf: ...`, `docs: ...`, `test: ...`); never amend commits already pushed to a remote, and never push to remotes unless explicitly requested. Develop on `work`, keep `work` across releases, fast-forward merge `work` into `main` for releases, mirror `main` and release tags to the public release remote (`sugitalab`, `genesis-release-r-ccs/cgback`, also `pyproject.toml` `Repository` and raw `README.md` media URLs), **leave branch `v2.0` completely untouched** (owned by another team), and keep `AGENTS.md`/`.agents/` general, secret-free, and refreshed when architecture or workflows change.

## Workspace Customizations (`.agents/`)

Specialized rules and procedural runbooks live under `.agents/`:
- `.agents/rules/` — file-scoped constraints automatically applied when editing parser/formats, structure fixing, diffusion/checkpoints, or tests/packaging.
- `.agents/skills/` — on-demand runbooks (`cgback-verification`, `structure-fixing-optimization`, `parser-and-system-changes`, `model-and-checkpoint-changes`, `release-cgback`) with detailed reference tables under `references/`.

## Safe Agent Workflow

1. Read the target module, its matching `tests/test_*.py`, and any relevant `.agents/skills/` runbook before editing.
2. Make the smallest change that satisfies the task.
3. Run focused unit tests, `uv run ruff check src/ tests/`, and `uv run mypy src/cgback` first, then the full `uv run pytest` suite (plus a `/tmp` CLI smoke test when touching CLI, parser, or pipeline code).
4. Review `git status` and `git diff` before finishing, and report exact commands run and results.
