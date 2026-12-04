---
name: parser-and-system-changes
description: >-
  Safely modify CGBack's PDB/mmCIF parsers, writers, System dataclass,
  residue/atom encoders, or OpenMM minimization bridge. Use this skill when
  editing src/cgback/parser.py, src/cgback/system.py, or src/cgback/minimization.py.
---

# Parser, Format & System Changes Workflow

Use this runbook whenever changing PDB/mmCIF reading or writing, alternative atom/residue normalization, chain/`TER` detection, `System` fields, or OpenMM I/O. Consult [format-and-encoders.md](./references/format-and-encoders.md) for exact column offsets, dtypes, masks, and cross-module dependencies.

## 1. Audit Cross-Module Dependencies Before Editing

`parser.py` defines canonical index tables shared across the entire package. Before changing any encoder, array shape, or mask semantics, check all consumers:
- `src/cgback/system.py`: `System`, `subsystem_from_indexes`, `update_system_from_subsystem`
- `src/cgback/dataset.py`: `ATOM_NAME_DICT` (must match `HEAVY_ATOM_TYPE_ENCODER` heavy-atom order)
- `src/cgback/backmapper.py`: `coordinates_from_batches` (hard-codes backbone slots `0..4` and sidechain start `5`), `--ignore-existing`, `write_system`
- `src/cgback/hydrogen.py`: backbone/sidechain/hydrogen indices, `HIS` `HD1`/`HE2`, `OXT` placement
- `src/cgback/clash.py`: backbone index `1` (`CA`) and adjacent-residue slices (`:5`, `:3`)
- `src/cgback/penetration.py`: `RESIDUE_RING_GROUP`, bond index tables
- `src/cgback/minimization.py`: calls `write_cif_from_system` -> `openmm.app.PDBxFile`, pins `CA` and unmasked atoms, maps N-terminal `H -> H1`

## 2. Format & Parsing Rules

1. **Fixed-width PDB columns**: Preserve exact column slices on read (`12:16`, `17:20`, `21`, `22:26`, `30:38`, `38:46`, `46:54`) and fixed-width formatting on write (including `% 100000` atom serial and `% 10000` residue index wrapping, `TER`, and `END`).
2. **Multi-protein PDB inputs**: Keep `TER` resetting `current_chain_id` and `current_residue_id` so consecutive proteins split into separate chains even when chain letters match, and keep single-residue chains tagged `NTER | CTER`.
3. **Fixed-width mmCIF output**: Preserve `_atom_site.*` header order and coordinate column positions (`[40:50]`, `[51:61]`, `[62:72]`), which are checked by `test_cgback_app_run_with_cif_format` and parsed by OpenMM's `PDBxFile`.
4. **Alternative names**: Add new CHARMM/AMBER/force-field aliases in `ALTERNATIVE_RESIDUE_NAME`, `ALTERNATIVE_HEAVY_ATOM_NAME`, or `ALTERNATIVE_HYDROGEN_ATOM_NAME` rather than duplicating entries in the canonical encoders.
5. **Optional OpenMM boundary**: Keep all `openmm` imports strictly inside `minimization.py` so `cgback.backmapper` imports and runs when OpenMM is absent.

## 3. Add Tests & Validate

Add unit tests in `tests/test_parser.py` covering any new input edge case (e.g., `TER` boundaries, alt atom names, partially complete residues, single-residue chains, mmCIF headers), then run:

```bash
uv run pytest tests/test_parser.py
uv run pytest tests/test_backmapper.py -k "cif or partial or histidine or identity or skip"
uv run pytest
uv run cgback tests/data/cg_2lcn.pdb -o /tmp/cgback_pdb_check.pdb -m S -d cpu
uv run cgback tests/data/cg_1yiw.cif -o /tmp/cgback_cif_check.cif -m S -d cpu
```
