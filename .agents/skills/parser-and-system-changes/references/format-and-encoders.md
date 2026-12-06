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
| `is_chain_break_after` | `(N,)` or `None` | `bool` | Tracks distance-based chain breaks after residues |
| `cryst1` | `str \| None` | `str \| None` | Preserved `CRYST1` record line |
| `box_vectors` | `(3, 3)` or `None` | `float64` | Unit cell box vectors in Å |
| `protonation_states` | `(N,)` or `None` | object/str | Explicit protonation variants (`HID`/`HIE`/`HIP`/`CYX`/`CYM`/`ASH`/`GLH`/`LYN`) |
| `heavy_b_factors` | `(N, 15)` or `None` | `float32` | Preserved heavy-atom B-factors / pLDDT |
| `hydrogen_b_factors` | `(N, 16)` or `None` | `float32` | Preserved hydrogen B-factors |
| `heavy_occupancies` | `(N, 15)` or `None` | `float32` | Preserved heavy-atom occupancies |
| `hetatm_records` | `list[HetatmRecord] \| None` | dataclass list | Preserved `HETATM` and non-protein `ATOM` passthrough records (`record_type`, `chain_group_id`) |
| `hetatm_coordinates` | `(M, 3)` or `None` | `float32` | Coordinates of heavy non-protein obstacle atoms used in clash detection and minimization |

## Mask Determination (`src/cgback/parser.py`)

- **`determine_heavy_mask`**:
  - Always requires backbone `0:4` (`N, CA, C, O`) and residue sidechain `5:num_atoms`, ignoring `OXT` slot `4` (`OXT` is placed deterministically in `hydrogen.py` without triggering full sidechain resampling).
- **`determine_hydrogen_mask`**:
  - `HIS` / `HID` / `HIE` / `HIP`: requires `H1..H3` (`0:3`) if uncapped `NTER` else `H` (`3`), plus `HA, HB2, HB3`, `HE1, HD2`, and protonation-specific `HD1`/`HE2`.
  - `PRO`: requires `0:num_atoms` if uncapped `NTER`, else `2:num_atoms`.
  - `CYS` / `CYX` / `CYM`: disulfide-bonded cysteines (`detect_disulfide_residues`, excluding `CYM`) and `CYX`/`CYM` do not require `HG`.
  - `ASH` / `GLH` / `LYN`: preserve explicit protonation-state hydrogens (`HD2`/`HE2` for `ASH`/`GLH`; two terminal `HZ` for `LYN`).
  - `ACE`-capped `NTER` residues require amide `H` rather than `H1..H3`.
  - All other residues: require `0:3` + `4:num_atoms` if uncapped `NTER`, else `3:num_atoms`.

## PDB & mmCIF Format Contracts (`src/cgback/parser.py`)

- **In-process readers (`system_from_pdb_path`, `systems_from_pdb_path`, `system_from_cif_path`, `systems_from_cif_path`)**:
  - No `multiprocessing.Pool` usage; supports `.pdb`, `.cif`, `.pdb.gz`, and `.cif.gz`.
  - Single-model loaders parse the first `MODEL` only and warn if additional models are present; multi-model loaders preserve per-frame `CRYST1` and split multiple mmCIF `data_` blocks cleanly.
  - Handle altlocs (preferring `' '`, then `'A'`, then alphabetical), insertion codes, Hybrid-36 serials/resnums, blank-element protein hydrogens (`HG`/`1HG`/`HE`), single-residue chain boundaries, configurable `chain_break_cutoff` (`4.5 Å` default, `0` disables), case-insensitive STAR keywords/tags, ESD uncertainties, and `NaN`/overflow/corrupt-`.gz` errors (raising `InputFileError`, which inherits directly from `CGBackError`).
- **Metadata-preserving writers (`write_pdb_from_system`, `write_pdb_models`, `write_cif_from_system`, `write_cif_models`)**:
  - Preserve original `chain_names`, `residue_numbers`, `insertion_codes`, `TER` records, per-frame `CRYST1`/`box_vectors`, B-factors/occupancies, protonation names, and passthrough `HETATM`/non-protein `ATOM` records (with CIF reserved-token quoting and `label_asym_id` separation).
  - `make_intermediate_path(output_path, suffix)` places `-k` suffixes before the extension (including `.pdb.gz`/`.cif.gz`, e.g., `out_#1-SAMPLING.pdb.gz`).

## Alternative Name Normalization (`src/cgback/topology.py`)

- **`ALTERNATIVE_RESIDUE_NAME`**: `HSD/HSE/HSP/HID/HIE/HIP -> HIS`, `CYX/CYM -> CYS`, `ASH -> ASP`, `GLH -> GLU`, `LYN -> LYS`, `MSE -> MET`.
- **`ALTERNATIVE_HEAVY_ATOM_NAME`**: `OT1 -> O`, `OT2 -> OXT` for all 20 residues; `CD -> CD1` for `ILE`; `SE -> SD` for `MET`.
- **`ALTERNATIVE_HYDROGEN_ATOM_NAME`**: CHARMM/AMBER hydrogen aliases (`HN -> H`, `HT1..3 -> H1..3`, etc.).

## In-Memory OpenMM Minimization Bridge (`src/cgback/minimization.py`)

- Lazily imports `openmm` inside `minimize_energy` (`energy_minimization` alias kept) and wraps all failures (including OpenMM `ValueError` and non-finite results) into unified `MinimizationError` (never `sys.exit`); safely handles `logger=None`.
- Constructs `openmm.app.Topology` directly in memory (zero temp files, Windows-safe, full floating-point precision) with intra-residue bonds, peptide bonds, and protonation-aware disulfide `SG–SG` bonds, excluding isolated single-residue (`NTER | CTER`) fragments with a warning.
- Force fields: default **AMBER14SB (`amber14`) + GBn2 (`gbn2`)**, with `amber99sbildn`, `obc`, and `vacuum` selectable; optional PBC (`--energy-minimization-pbc`) with triclinic lattice reduction and perpendicular-height cutoff clamping.
- Option B pinning: `ignore_existing=False` pins existing non-`CA` atoms, while `ca_restraint` controls `CA` atoms independently (`"frozen"`, `"free"`, or harmonic `K` in `kJ/(mol*nm^2)`).
- Adds frozen steric obstacle spheres for `HETATM`/non-protein atoms (excluding covalently bonded `ACE`/`NME` cap atoms, using shared element inference for VdW radii).
- Device selection: `auto` prefers `CUDA -> OpenCL -> CPU -> Reference`; explicit `cuda` or `opencl` falls back to `CPU`/`Reference` with a warning if unavailable.
