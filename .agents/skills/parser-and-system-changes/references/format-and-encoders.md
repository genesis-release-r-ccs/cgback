# Topology, Parser, Formats & System Reference

## `System` & `HetatmRecord` Dataclasses (`src/cgback/system.py`)

| Field | Shape | Dtype / Type | Semantics |
| :---- | :---- | :----------- | :-------- |
| `chain_ids` | `(N,)` | `uint32` | 0-based sequential chain index (incremented on chain change, PDB `TER`, or `CA–CA > 4.5 Å` chain break) |
| `residue_types` | `(N,)` | `uint8` | Index into `RESIDUE_TYPE_ENCODER` (`0..19`, alphabetical 3-letter codes) |
| `loc_types` | `(N,)` | `uint8` | Bitmask: `MIDDLE=0b00`, `NTER=0b01`, `CTER=0b10`, single-residue chain=`0b11` |
| `heavy_coordinates` | `(N, 15, 3)` | `float32` | Slots `0..4`: `N, CA, C, O, OXT`; slots `5..14`: residue-specific sidechain (`np.nan` if absent) |
| `hydrogen_coordinates` | `(N, 16, 3)` | `float32` | Residue-specific hydrogen order in `HYDROGEN_ATOM_TYPE_ENCODER` (`np.nan` if absent) |
| `heavy_mask` | `(N,)` | `bool` | `True` when any required heavy atom is `NaN` (needs sampling/regeneration) |
| `hydrogen_mask` | `(N,)` | `bool` | `True` when any required hydrogen is `NaN` (needs hydrogen placement) |
| `chain_names` | `(N,)` or `None` | object/str | Preserved original chain labels |
| `residue_numbers` | `(N,)` or `None` | `int32` | Preserved original residue sequence numbers |
| `insertion_codes` | `(N,)` or `None` | object/str | Preserved original PDB/mmCIF insertion codes |
| `ter_after_residue` | `(N,)` or `None` | `bool` | Tracks explicit `TER` breaks after residues |
| `cryst1` | `str \| None` | `str \| None` | Preserved `CRYST1` record line |
| `hetatm_records` | `list[HetatmRecord] \| None` | dataclass list | Preserved non-protein `HETATM` records for round-trip output |
| `hetatm_coordinates` | `(M, 3)` or `None` | `float32` | Coordinates of non-protein `HETATM` atoms used as steric clash obstacles |

## Mask Determination (`src/cgback/parser.py`)

- **`determine_heavy_mask`**:
  - `CTER` residues require `0:num_atoms` (including `OXT` at index `4`).
  - Non-`CTER` residues require `0:4` (`N, CA, C, O`) and `5:num_atoms` (ignoring `OXT` slot `4`).
- **`determine_hydrogen_mask`**:
  - `HIS`: requires `H1..H3` (`0:3`) if `NTER` else `H` (`3`), plus `HA, HB2, HB3` (`4:7`), `HE1, HD2` (`8:10`), and at least one of `HD1` (`7`) or `HE2` (`10`).
  - `PRO`: requires `0:num_atoms` if `NTER`, else `2:num_atoms`.
  - `CYS`: disulfide-bonded cysteines (`detect_disulfide_residues`) do not require `HG`.
  - All other residues: require `0:3` + `4:num_atoms` if `NTER`, else `3:num_atoms`.

## PDB & mmCIF Format Contracts (`src/cgback/parser.py`)

- **In-process readers (`system_from_pdb_path`, `system_from_cif_path`)**:
  - No `multiprocessing.Pool` usage.
  - Handle multi-`MODEL` files by parsing the first `MODEL` only and logging a warning for additional models.
  - Handle altlocs (preferring `' '`, then `'A'`, then alphabetical), insertion codes, single-residue chain boundaries, and `CA–CA > 4.5 Å` chain breaks.
  - mmCIF filters `_atom_site.group_PDB == "ATOM"` for protein residues and preserves `HETATM` records.
- **Metadata-preserving writers (`write_pdb_from_system`, `write_cif_from_system`)**:
  - Preserve original `chain_names`, `residue_numbers`, `insertion_codes`, `TER` records, `CRYST1`, and `HETATM` records when present.
  - mmCIF writer outputs `occupancy = 1.0`.
  - `make_intermediate_path(output_path, suffix)` places `-k` suffixes before the extension (e.g., `out_#1-SAMPLING.pdb`).

## Alternative Name Normalization (`src/cgback/topology.py`)

- **`ALTERNATIVE_RESIDUE_NAME`**: `HSD/HSE/HSP/HID/HIE/HIP -> HIS`, `CYX -> CYS`, `ASH -> ASP`, `GLH -> GLU`, `LYN -> LYS`, `MSE -> MET`.
- **`ALTERNATIVE_HEAVY_ATOM_NAME`**: `OT1 -> O`, `OT2 -> OXT` for all 20 residues; `CD -> CD1` for `ILE`; `SE -> SD` for `MET`.
- **`ALTERNATIVE_HYDROGEN_ATOM_NAME`**: CHARMM/AMBER hydrogen aliases (`HN -> H`, `HT1..3 -> H1..3`, etc.).

## In-Memory OpenMM Minimization Bridge (`src/cgback/minimization.py`)

- Lazily imports `openmm` inside `minimize_energy` (`energy_minimization` alias kept) and raises `MinimizationError` (never `sys.exit`) on failure; safely handles `logger=None`.
- Constructs `openmm.app.Topology` directly in memory (zero temp files, Windows-safe, full floating-point precision) with intra-residue bonds, peptide bonds, and detected disulfide `SG–SG` bonds.
- Force fields: `amber99sbildn.xml` and `amber99_obc.xml`, `CutoffNonPeriodic`, `constraints=None`.
- When `ignore_existing=False`: pins all `CA` atoms and all atoms of unmasked residues (`not heavy_mask`, except hydrogens when `hydrogen_mask=True`) with `0 * dalton`.
- Device selection: `auto` prefers `CUDA -> OpenCL -> CPU`; explicit `cuda` or `opencl` falls back to `CPU` with a warning if unavailable.
