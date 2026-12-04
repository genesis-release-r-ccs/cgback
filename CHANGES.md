# Changes

## 1.2.0 - 2026-12-04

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
