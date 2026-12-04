---
trigger: glob
globs: "**/src/cgback/parser.py, **/src/cgback/system.py, **/src/cgback/minimization.py, **/tests/test_parser.py"
description: "Constraints for PDB/mmCIF parsing and writing, System array invariants, and optional OpenMM minimization."
---

# Parser, System & Minimization Rules

- **Preserve `System` contracts**: Keep array shapes and dtypes stable across `System`: `chain_ids (N,) uint32`, `residue_types (N,) uint8`, `loc_types (N,) uint8` (`NTER=0b01`, `CTER=0b10`, `MIDDLE=0b00`), `heavy_coordinates (N, 15, 3) float32`, `hydrogen_coordinates (N, 16, 3) float32`, `heavy_mask (N,) bool`, `hydrogen_mask (N,) bool`. Represent absent/padding atoms with `np.nan`.
- **Keep fixed-width formatting intact**: Do not alter column widths or spacing in `write_pdb_from_system` or `write_cif_from_system` unless deliberately updating golden files and format tests. `minimization.py` also feeds `write_cif_from_system` directly into OpenMM's `PDBxFile`.
- **Respect `TER` chain boundaries**: In PDB parsing, `TER` starts a new chain even when chain letters repeat, and single-residue chains must receive `LOC_TYPE_ENCODER["NTER"] | LOC_TYPE_ENCODER["CTER"]`.
- **Keep atom encoders synchronized**: Any change to `BACKBONE_ATOM_TYPE_ENCODER`, `HEAVY_ATOM_TYPE_ENCODER`, or `HYDROGEN_ATOM_TYPE_ENCODER` must be audited against `dataset.py` (`ATOM_NAME_DICT`), `backmapper.py` (`coordinates_from_batches`), `hydrogen.py`, `clash.py`, `penetration.py`, and `minimization.py`.
- **Keep OpenMM strictly optional**: Never introduce top-level `openmm` imports outside `minimization.py`. `cgback.backmapper` must import and run without OpenMM installed, and `minimization.py` must preserve N-terminal `H -> H1` coordinate write-back and zero-mass pinning of `CA` and unmasked atoms when `ignore_existing=False`.
