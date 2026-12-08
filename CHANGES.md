# Changes

## 1.3.4 - 2026-12-08

Changes since version 1.3.3:

### Fixes

- **OpenMM `-v` iteration energy logging**: Fixed `MinimizationReporter` printing `nan kJ/mol` during verbose OpenMM energy minimization by indexing `args["system energy"]` directly on OpenMM's SWIG `mapstringdouble` proxy instead of requiring `collections.abc.Mapping` / `.get()`.
- **Sdist packaging hygiene**: Switched `[tool.hatch.build.targets.sdist]` to an explicit `include` allowlist so untracked local files can never leak into source distributions.

## 1.3.3 - 2026-12-08

Changes since version 1.3.2:

### Performance

- **Faster pure-PyTorch inference & lower memory**: Reworked tiled `CompleteLocalFrameEGNN` inference with hoisted weight packing, algebraic Layer-0 static projection, `autocast`-free mixed precision with `fp32` invariant accumulation, and trimmed intermediate tensor lifetimes — accelerating both CPU and CUDA denoising while lowering peak VRAM without custom kernels.
- **Lazy startup & lightweight imports**: Deferred `torch` and `scipy` imports via PEP 562 lazy exports in `cgback` and deferred CLI sub-imports, dramatically cutting startup latency and RSS memory for `--help`, `--version`, and I/O-only calls.
- **Cross-sample & trajectory batching**: Batched `--num-samples` ensembles and non-coherent multi-model/trajectory frames through diffusion simultaneously while preserving exact per-frame seed parity.
- **Faster I/O & OpenMM minimization**: Vectorized PDB/mmCIF writers and mmCIF row parsing, padded ring-penetration pre-filtering, cached HETATM/cap clash exclusions, and added OpenMM `ForceField` caching and trajectory `Context` reuse.

### Refinement & fixes

- **Guided refinement & candidate search**: Added H-protrusion-aware obstacle guidance (`2.5 Å`), stagnant pocket neighbor expansion, and a unified device-agnostic refinement policy (`K=1` greedy rollback with stagnation escape plus `K=2..4` candidate batching with fast short-circuit scoring).
- **Compatibility & stability fixes**: Fixed `bf16` capability detection via `is_bf16_supported()`, restored `--compile` compatibility with tiled inference and read-only cache environments, guarded PyTorch 2.4 MPS `fp16` reductions, capped `_complete_graph_edges` cache growth, and fixed incremental disulfide and `seed=None` RNG edge cases.

### Packaging & maintenance

- **Smaller codebase & cleaner sdist**: Consolidated parser, refinement, and backmapper internals (~14.5% fewer lines of source code), updated the package `Repository` URL to the public mirror, pinned `ruff` in dev dependencies, and excluded lockfiles (`uv.lock`, `pylock.toml`) from source distributions.

## 1.3.2 - 2026-12-06

Changes since version 1.3.1:

### Breaking changes

- **`--report FILE` requires an explicit path**: Removed bare `--report` auto-naming so `--report` can no longer consume or overwrite positional input files, and added upfront validation for empty, unwritable, or colliding report/output paths.
- **`InputFileError` hierarchy**: Stopped subclassing `FileNotFoundError` so malformed-file and directory errors report the true parser diagnostic instead of a misleading "No such file or directory" message.

### Fixes

- **Quality checks & isolated residues**: Added intra-residue covalent bond-length checks (`[0.85, 1.90] Å`, `2.15 Å` for sulfur) to `check_quality` and structure refinement, plus explicit warnings and stagnation guards for isolated single-residue (`NTER | CTER`) fragments; aligned final reports and `--strict` with canonical `[1.15, 1.55] Å` peptide bounds and enforced `--strict` even with `--skip-fix-structure` or after energy minimization.
- **PDB/mmCIF I/O & metadata**: Preserved `HG`/`1HG`/`HE` protein hydrogens in element-less PDBs; fixed mmCIF reserved-token quoting, case-insensitive STAR keywords/tags, ESD uncertainties, multi-`data_` block separation, and non-protein `ATOM` passthrough ordering; preserved per-frame `CRYST1` unit cells across multi-`MODEL` PDB I/O; guarded against `NaN`/`Inf`, PDB fixed-width overflows, truncated/corrupt `.gz` streams, free `HETATM MSE` ligands, altloc microheterogeneity, pre-`MODEL` atoms, and `System.from_ca_coords()` protonation/validation edge cases.
- **Refinement, chemistry & terminal caps**: Recognized covalently bonded `ACE`/`NME` caps across clash detection, guided refinement, hydrogen/OXT placement, and OpenMM obstacles; synchronized incremental disulfide dirty sets and unmasked follower amide hydrogens; isolated unfixable `CA–HETATM` masks per obstacle; fixed `--skip-sampling` hydrogen placement, pre-existing `OXT` preservation, `PRO` shared-vertex ring exclusion, expanded incremental clash radii, and `> 5.0 Å` unfixable peptide-gap guards.
- **Trajectories, SDEdit & Python API**: Fixed `--check-only` with `--all-models`/`-t`, trajectory residue matching alongside free amino-acid `HETATM` ligands, per-frame `chain_break_cutoff` updates for `mdtraj`/`MDAnalysis`, `--warm-start-step` validation/reporting, `seed=None` RNG isolation, 64-bit seed validation, `config=` + keyword conflict checks, and multi-model error consistency.
- **OpenMM minimization**: Fixed triclinic PBC cutoff clamping via perpendicular box heights with lattice reduction and box validation; prevented `CYM` and skipped single-residue cysteines from losing `HG` without a disulfide bond; checked per-residue hydrogen completeness with `--skip-add-hydrogen`; fixed blank-element obstacle VdW inference, `CUDA`/`OpenCL`/`Reference` fallback, singular-overlap `NaN` guards, direct `minimize_energy()` validation, OpenMM `ValueError` wrapping, and `-v` iteration logging.
- **CLI & terminal UI**: Added upfront validation for output paths, device targets, and incompatible flag combinations (`--all-models` with `--num-samples`, `--temporal-coherence` without trajectory); warned when `--precision fp16` falls back on CPU/MPS; fixed `--ascii` panel alignment on wide/Unicode filenames, narrow terminal layout, and timing percentage edge cases.

## 1.3.1 - 2026-12-05

Changes since version 1.3.0:

### Fixes

- **Protonation & chemistry**: Added carboxylic proton (`HD2`/`HE2`) support for `ASH`/`GLH` and preserved explicit protonation states (`HID`, `HIE`, `HIP`, `CYX`, `CYM`, `ASH`, `GLH`, `LYN`) across hydrogen masking, sidechain placement, PDB/mmCIF output, and OpenMM minimization (including skipping `CYM` disulfide wiring).
- **PDB/mmCIF I/O**: Implemented Hybrid-36 5-character PDB atom serial encoding/decoding above `99,999`, clamped >3-character `HETATM` residue names to preserve fixed PDB columns, assigned distinct mmCIF `label_asym_id` chains for `HETATM`/water records, and preserved relative ordering and `TER` boundaries for non-protein `ATOM` passthrough records.
- **Hydrogen sync**: Fixed full-system hydrogen updates (`residue_indexes=None`) to synchronize follower amide-`H` and disulfide-partner `HG` atoms.
- **Refinement & guidance**: Eliminated CUDA stream-sync stalls during guided refinement, included fixed `CA` atoms and finite cross-batch peptide anchors of resampled residues in guidance, applied exact 1–2/1–3 and disulfide `SG–SG` pair exclusions, scaled guidance start steps dynamically with model timesteps, switched anti-starvation to per-artifact locality, and handled `CA=NaN` residues in incremental clash updates.
- **Trajectories & SDEdit**: Streamed `mdtraj` trajectories via `iterload` without materializing all frames, filtered trajectory `CA` selection strictly to protein residues (excluding `Ca2+` ions and PTMs), updated passthrough `HETATM` coordinates per frame, guarded against all-zero trajectory boxes, and stabilized collinear local-frame transport (`< 0.1 Å` continuous motion across 180° bends).
- **Thread safety**: Made shared `Backmapper` instances thread-safe across lazy model loading, shared RNG sampling, `warm_start_from`, and temporary refinement timestep switching.
- **Torch compile & batching**: Removed the `aten.nonzero.default` Dynamo graph break in `CompleteLocalFrameEGNN` (0 graph breaks), enabled dynamic-shape `torch.compile`, and implemented `pin_memory()` on collated graph batches.
- **OpenMM minimization**: Fixed `HETATM` obstacle parameters on `CustomGBForce` (`gbn2`/`obc2` non-zero offset radius `or = 0.15 nm`), clamped obstacle cutoffs for small PBC boxes, pinned unmasked existing `CA` atoms when `ignore_existing=False`, and refreshed the post-minimization `CA` neighbor tree when `CA`s relax.
- **Python API & ensembles**: Honored per-call `refinement.model` overrides, validated all target heavy-atom slots before SDEdit warm-start, forwarded all `BackmapConfig` options in `cgback.backmap_trajectory()`, and preserved base `seed` while aggregating warnings across multi-sample ensembles.
- **CI**: Added `tests/test_minimization.py` and real OpenMM CPU `HETATM` smoke tests under both `gbn2` and `obc` to GitHub Actions CI.

## 1.3.0 - 2026-12-05

Changes since version 1.2.0:

### Breaking changes

- Replaced flat `Backmapper` keyword soup with structured frozen configs (`BackmapConfig`, `RefinementConfig`, `MinimizationConfig`, `CustomModelConfig`) and lazy model loading; unified `cgback.MinimizationError` and `cgback.minimization.MinimizationError` into one class.
- Switched default `CompleteLocalFrameEGNN` local-frame origin to CA-centered (`center_batch=False`, `m = 0`), making inference strictly batch-size invariant and eliminating small-batch chirality collapse (existing `S`/`M`/`L` checkpoints remain fully compatible; regenerated golden fixtures).
- Upgraded default OpenMM energy minimization force field from AMBER99SB-ILDN + OBC to **AMBER14SB (`amber14`) + GBn2 (`gbn2`)**, and decoupled `--energy-minimization-ignore-existing` (unpins existing non-CA atoms only) from `--energy-minimization-ca-restraint` (`frozen`, `free`, or harmonic `K` in `kJ/(mol*nm^2)`).
- Dropped the `rich` runtime dependency in favor of a zero-dependency terminal UI (`--no-color`, `--ascii`, `-q/--quiet`); CLI output now writes strictly to `stderr`.

### Features

- **Coupled guided refinement**: Added differentiable obstacle & peptide-bond guidance during `fix_structure` resampling (`--no-guided-fixing`, `--guidance-strength`), dramatically accelerating convergence on dense complexes.
- **Trajectories & ensembles**: Added `--all-models`, `-t/--trajectory` (optional `mdtraj`/`MDAnalysis` support for `.xtc`/`.dcd`/`.trr`/`.nc`), `--start`/`--stop`/`--stride`, SDEdit temporal coherence (`--temporal-coherence`, `--warm-start-step`), and `--num-samples K` ensemble generation.
- **Real-world I/O**: Preserved non-protein `ATOM` residues (DNA/RNA, `ACE`/`NME`, PTMs, solvent/lipids) as rigid steric obstacles, protein B-factors/pLDDT & occupancies, protonation states, digit-prefixed hydrogens (`1HB`/`1H`), wwPDB col-14 alignment, Hybrid-36 residue numbers, `.pdb.gz`/`.cif.gz`, mmCIF `_cell`/`_symmetry` round-trips, and configurable `--chain-break-cutoff`.
- **Quality & reporting**: Added `--check-only`, `--strict`, `--report [FILE]` JSON output (`QualityReport`, `BackmapReport`), peptide `C–N` (`[1.15, 1.55] Å`) and non-Pro *cis*-`ω` checks, `System.from_ca_coords()`, `.sequence`, and `py.typed` typing marker.
- **OpenMM enhancements**: Added frozen steric obstacle spheres for `HETATM`/non-protein atoms, `--energy-minimization-pbc` with automatic cutoff clamping, safe skipping of isolated single-residue (`NTER | CTER`) fragments, selectable `--energy-minimization-force-field` / `--energy-minimization-solvent`, and real RMS force & initial/final energy reporting.

### Performance & fixes

- Added streaming `O(batch)` denoising, dynamic edge-budget batching (`--max-edges`), `--precision {fp32,bf16,fp16}`, `--compile`, precomputed non-persistent reverse-step scheduler buffers (zero GPU syncs), hoisted `MessageLayer` projections, fused `phi_u1/u2/u3`, final-layer edge pruning, and `sqrt(u + 1e-12)` backward stability.
- Fixed `OXT` missing-atom heavy-mask destruction, decoupled `OXT` placement from `--skip-add-hydrogen`, fixed `CYX` hydrogen masking and disulfide-partner `HG` / follower amide-`H` incremental sync, replaced over-broad `[:5, :]` adjacent clash masking with exact 1–2/1–3 exclusions + pair-class cutoffs (`1.6 Å` heavy–heavy, `1.2 Å` heavy–H/H–H) + intra-residue clashes + atom-level `cKDTree`, upgraded ring penetration to `15 Å` signed-winding with bounding-sphere culling + reverse index + `SG–SG` checks, fixed planar/`NaN` chirality handling, and added unfixable `CA`-clash anti-starvation.
- Eliminated global RNG mutation via local `torch.Generator` + `fork_rng`, adopted library-safe `NullHandler` logging, relaxed `numpy`/`scipy`/`torch` lower bounds, refactored E2E tests into modular suites, and expanded CI across Python 3.10–3.13 + real OpenMM CPU integration.

## 1.2.0 - 2026-12-05

Changes since version 1.1.1:

### Breaking changes

- Removed `DDIM` and the `--diffuser` CLI flag; diffusion now uses a single `Diffuser` implementation.

### Features

- Added a public Python API (`cgback.load`, `cgback.backmap`, `cgback.write`, reusable `Backmapper`, and typed exceptions).
- Preserved original chain IDs, residue numbering, insertion codes, `CRYST1`, and `HETATM` records across PDB/mmCIF I/O, treating `HETATM` atoms as clash obstacles by default.
- Improved PDB/mmCIF parsing for real-world structures (mmCIF `ATOM` filtering, altlocs, insertion codes, first-`MODEL` parsing with warnings, chain-break detection, and common residue aliases).
- Unified residue/atom/bond topology with automatic disulfide (`CYX`) detection and improved hydrogen placement geometry.
- Built OpenMM `Topology` directly in memory for energy minimization, removing the temporary mmCIF file round-trip.

### Performance

- Removed `multiprocessing.Pool` overhead from PDB/mmCIF parsing.
- Added incremental dirty-set updates in structure fixing and avoided redundant model reloads.
- Optimized graph construction, neighbor queries, and static feature projections during diffusion.

### Fixes and packaging

- Fixed silent correctness issues in structure-fixing resampling, adjacent-residue clash masking, `GLN`/`GLU` and peptide-bond ring penetration checks, scheduler `t == 1` handling, dataset masking, and CLI error exit codes.
- Placed `-k` intermediate suffixes before the file extension and fixed mmCIF occupancy (`1.0`) and PDB formatting.
- Slimmed packaged `S`/`M`/`L` checkpoints (~24.9 MB to ~6.2 MB), removed unused `steps-010` and `MANIFEST.in`, and loaded weights with `weights_only=True`.
- Expanded unit/E2E tests with physical-invariant checks, regenerated golden fixtures, and added `ruff` and cross-platform GitHub Actions CI.

## 1.1.0 - 2026-05-22

Changes since version 1.0.3:

### Performance

- Improved the structure-fixing bottlenecks in `src/cgback/clash.py` and `src/cgback/penetration.py`.
- Replaced per-call multiprocessing pools in clash and penetration detection with deterministic in-process logic to avoid process startup and serialization overhead.
- Added batch-vectorized NumPy clash detection while keeping the scalar `find_clash` routine as a reference path.
- Avoided unnecessary square-root and flattening work in clash distance checks by comparing squared distances directly.
- Batched ring-neighbor KDTree queries and vectorized the ring angle calculation used in penetration detection.

### Correctness and testing

- Added focused tests for clash detection that compare the vectorized clash path against the scalar reference path.
- Added a penetration-detection test that compares aggregate penetration detection against pairwise reference detection on fixture data.
- Relaxed backmapper golden-coordinate comparisons from `1e-3` to `1e-2` absolute tolerance to accommodate small platform- and dependency-level floating-point differences while preserving structural identity checks.

### Documentation

- Documented that coarse-grained PDB files containing multiple proteins should include `TER` records so CGBack can identify where each protein starts and ends.
- Added a disclosure that an AI coding agent assisted with the structure-fixing performance improvements in this version.
- Added repository guidance for AI coding agents in `AGENTS.md`.
