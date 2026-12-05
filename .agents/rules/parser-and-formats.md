---
trigger: glob
globs: "**/src/cgback/parser.py, **/src/cgback/system.py, **/src/cgback/topology.py, **/src/cgback/minimization.py, **/tests/test_parser.py, **/tests/test_topology.py, **/tests/test_minimization.py"
description: "Constraints for unified topology, metadata-preserving PDB/mmCIF parsing and writing, System array invariants, and in-memory OpenMM minimization."
---

# Topology, Parser, System & Minimization Rules

- **Preserve `System` contracts**: Keep core array shapes and dtypes stable across `System`: `chain_ids (N,) uint32`, `residue_types (N,) uint8`, `loc_types (N,) uint8` (`NTER=0b01`, `CTER=0b10`, `MIDDLE=0b00`), `heavy_coordinates (N, 15, 3) float32`, `hydrogen_coordinates (N, 16, 3) float32`, `heavy_mask (N,) bool`, `hydrogen_mask (N,) bool`, plus optional metadata fields (`chain_names`, `residue_numbers`, `insertion_codes`, `ter_after_residue`, `cryst1`, `hetatm_records`, `hetatm_coordinates`). Keep `System.clone()`, `subsystem_from_indexes`, and `update_system_from_subsystem` synchronized with all fields.
- **Keep parsing in-process and metadata-preserving**: Never introduce `multiprocessing.Pool` in `parser.py`. Preserve original chain IDs, residue numbering, insertion codes, `TER` boundaries, `CRYST1`, and passthrough `HETATM` records; handle RCSB mmCIF `group_PDB == "ATOM"`, altlocs (preferring `' '`/`'A'`), chain breaks (`CA-CA > 4.5 Å`), single-residue chains (`NTER | CTER`), and first-`MODEL` parsing with a warning on extra models.
- **Keep output formatting intact**: Do not alter PDB/mmCIF output formatting, mmCIF `occupancy=1.0`, or pre-extension `-k` intermediate naming (`make_intermediate_path`) unless deliberately updating golden files and format tests.
- **Single source of truth in `topology.py`**: Define residue/atom/hydrogen encoders, bond tables, cyclic ring groups, X–H bond lengths, aliases, and disulfide detection in `src/cgback/topology.py` and re-export/import rather than duplicating tables.
- **Keep OpenMM strictly optional and in-memory**: Lazily import `openmm` inside `minimization.py` so `cgback` and `cgback.backmapper` import and run cleanly without OpenMM installed. Construct `openmm.app.Topology` directly in memory (no temporary mmCIF disk round-trips), support `logger=None`, wire detected disulfide bonds, pin `CA` and unmasked atoms when `ignore_existing=False`, and raise `MinimizationError` (never `sys.exit`).
