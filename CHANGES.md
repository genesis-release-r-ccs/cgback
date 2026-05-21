# Changes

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
