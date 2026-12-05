---
name: parser-and-system-changes
description: >-
  Safely modify CGBack's unified topology, PDB/mmCIF parsers and writers,
  System dataclass, or in-memory OpenMM minimization bridge. Use this skill
  when editing src/cgback/topology.py, src/cgback/parser.py,
  src/cgback/system.py, or src/cgback/minimization.py.
---

# Topology, Parser, Format & System Changes Workflow

Use this runbook whenever changing residue/atom tables, PDB/mmCIF reading or writing, metadata/`HETATM` preservation, chain/`TER`/chain-break detection, `System` fields, or OpenMM minimization. Consult [format-and-encoders.md](./references/format-and-encoders.md) for exact dtypes, metadata fields, masks, and cross-module dependencies.

## 1. Audit Cross-Module Dependencies Before Editing

`src/cgback/topology.py` is the single source of truth for canonical encoders, bond tables, ring groups, aliases, and disulfide detection. Before changing any table, `System` field, or mask semantics, check all consumers:
- `src/cgback/system.py`: `System`, `HetatmRecord`, `clone()`, `subsystem_from_indexes`, `update_system_from_subsystem`
- `src/cgback/parser.py`: PDB/mmCIF readers & writers, `make_intermediate_path`, mask determination
- `src/cgback/dataset.py`: `ATOM_NAME_DICT` (derived from `topology.py`)
- `src/cgback/backmapper.py`: `coordinates_from_batches` (backbone slots `0..4`, sidechain start `5`), `--ignore-existing`, `write_system`
- `src/cgback/hydrogen.py`: backbone/sidechain/hydrogen indices, `HIS` `HD1`/`HE2`, `CYX` disulfide skipping, `OXT` placement
- `src/cgback/clash.py`: backbone index `1` (`CA`), chain-aware adjacent masks, and `HETATM` clash obstacles
- `src/cgback/penetration.py`: explicit cyclic `RESIDUE_RING_GROUP`, bond index tables, and `C[i]–N[i+1]` peptide bonds
- `src/cgback/minimization.py`: in-memory `openmm.app.Topology` builder, disulfide bonding, pinning of `CA` and unmasked atoms

## 2. Format & Parsing Rules

1. **In-process parsing & real-world structures**: Keep `parser.py` strictly in-process (no `multiprocessing.Pool`). Handle RCSB mmCIF `group_PDB == "ATOM"`, altlocs (preferring `' '`/`'A'`), insertion codes, first-`MODEL` parsing with warning on extra models, single-residue chain boundaries, and `CA–CA > 4.5 Å` chain-break detection.
2. **Metadata & `HETATM` preservation**: Preserve original chain IDs, residue numbering, insertion codes, `TER` breaks, `CRYST1`, and passthrough non-protein `HETATM` records (and store heavy `HETATM` coordinates on `System.hetatm_coordinates` for clash detection).
3. **Output formatting**: Keep PDB serial/resnum formatting, mmCIF `occupancy=1.0`, and pre-extension `-k` intermediate naming (`make_intermediate_path`, e.g., `out_#1-SAMPLING.pdb`) intact unless intentionally updating golden tests.
4. **Alternative names**: Add force-field residue/atom aliases in `src/cgback/topology.py` (`ALTERNATIVE_RESIDUE_NAME`, `ALTERNATIVE_HEAVY_ATOM_NAME`, `ALTERNATIVE_HYDROGEN_ATOM_NAME`).
5. **Optional in-memory OpenMM boundary**: Keep `openmm` lazily imported inside `minimization.py`, build `openmm.app.Topology` directly in memory (no temporary file round-trips), support `logger=None`, and raise `MinimizationError` on failure.

## 3. Add Tests & Validate

Add unit tests in `tests/test_topology.py`, `tests/test_parser.py`, or `tests/test_minimization.py`, then run:

```bash
uvx ruff check src/ tests/
uv run pytest tests/test_topology.py tests/test_parser.py tests/test_minimization.py
uv run pytest tests/test_backmapper.py -k "cif or partial or histidine or identity or skip"
uv run pytest
uv run cgback tests/data/cg_2lcn.pdb -o /tmp/cgback_pdb_check.pdb -m S -d cpu
uv run cgback tests/data/cg_1yiw.cif -o /tmp/cgback_cif_check.cif -m S -d cpu
```
