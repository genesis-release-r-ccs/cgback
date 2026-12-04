# Parser, Formats & System Reference

## `System` Dataclass (`src/cgback/system.py`)

| Field | Shape | Dtype | Init sentinel | Semantics |
| :---- | :---- | :---- | :------------ | :-------- |
| `chain_ids` | `(N,)` | `uint32` | `4294967295` | 0-based sequential chain index (incremented on chain change or PDB `TER`) |
| `residue_types` | `(N,)` | `uint8` | `255` | Index into `RESIDUE_TYPE_ENCODER` (`0..19`, alphabetical 3-letter codes) |
| `loc_types` | `(N,)` | `uint8` | `255` | Bitmask: `MIDDLE=0b00`, `NTER=0b01`, `CTER=0b10`, single-residue chain=`0b11` |
| `heavy_coordinates` | `(N, 15, 3)` | `float32` | `np.nan` | Slots `0..4`: `N, CA, C, O, OXT`; slots `5..14`: residue-specific sidechain |
| `hydrogen_coordinates` | `(N, 16, 3)` | `float32` | `np.nan` | Residue-specific hydrogen order in `HYDROGEN_ATOM_TYPE_ENCODER` |
| `heavy_mask` | `(N,)` | `bool` | `False` | `True` when any required heavy atom is `NaN` (needs sampling/regeneration) |
| `hydrogen_mask` | `(N,)` | `bool` | `False` | `True` when any required hydrogen is `NaN` (needs hydrogen placement) |

## Mask Determination (`src/cgback/parser.py`)

- **`determine_heavy_mask`**:
  - `CTER` residues require all `0:num_atoms` (including `OXT` at index `4`).
  - Non-`CTER` residues require `0:4` (`N, CA, C, O`) and `5:num_atoms` (ignoring `OXT` slot `4`).
- **`determine_hydrogen_mask`**:
  - `HIS`: requires `H1..H3` (`0:3`) if `NTER` else `H` (`3`), plus `HA, HB2, HB3` (`4:7`), `HE1, HD2` (`8:10`), and **at least one** of `HD1` (`7`) or `HE2` (`10`).
  - `PRO`: requires `0:num_atoms` (`H1, H2, HA, ...`) if `NTER`, else `2:num_atoms` (`HA, ...`).
  - All other residues: require `0:3` (`H1..H3`) + `4:num_atoms` if `NTER`, else `3:num_atoms` (`H, HA, ...`).

## PDB Format Contract (`src/cgback/parser.py`)

- **Reader (`system_from_pdb_path`)**:
  - Filters lines starting with `"ATOM  "` or `"TER"`.
  - Counts residues via `count_ca_in_pdb_atom_records` (checks `line[12:16].strip() == "CA"`).
  - Column slices: atom `12:16`, resname `17:20`, chain `21`, resseq `22:26`, `x` `30:38`, `y` `38:46`, `z` `46:54`.
  - `TER` resets `current_chain_id` and `current_residue_id`, forcing the next `ATOM  ` record to start a new chain even if the chain letter repeats.
- **Writer (`write_pdb_from_system`)**:
  - Format: `ATOM  {(atom_id + 1) % 100000:>5} {atom_name:<4} {residue_name:<3} {chain_name[0]}{(residue_id + 1) % 10000:>4}    {x:>8.3f}{y:>8.3f}{z:>8.3f}  1.00  0.00           {atom_name[0]}  \n`
  - Emits `TER\n` on chain transitions and `TER\nEND\n` at EOF.
  - Golden tests assert exact equality on `line[:30]` and `line[54:]` and numeric closeness on `[30:38]`, `[38:46]`, `[46:54]`.

## mmCIF Format Contract (`src/cgback/parser.py`)

- **Reader (`system_from_cif_path`)**:
  - Reads the `_atom_site.*` loop and uses `_atom_site.label_atom_id`, `label_comp_id`, `label_asym_id`, `label_seq_id`, `Cartn_x`, `Cartn_y`, `Cartn_z`.
  - Counts residues via `count_ca_in_cif_atom_records` (`_atom_site.label_atom_id == "CA"`).
- **Writer (`write_cif_from_system`)**:
  - Emits 26 `_atom_site.*` header tags (`data_\nloop_\n...`) and `10.4f` coordinates.
  - Golden test `test_cgback_app_run_with_cif_format` asserts exact equality on `line[:40]` and `line[72:]`, and numeric closeness (`abs_tol=1e-3`) on `[40:50]`, `[51:61]`, `[62:72]`.
  - Consumed directly by `openmm.app.PDBxFile` inside `src/cgback/minimization.py`.

## Alternative Name Normalization

- **`ALTERNATIVE_RESIDUE_NAME`**: `HSD`, `HSE`, `HSP`, `HID`, `HIE`, `HIP` -> `HIS`.
- **`ALTERNATIVE_HEAVY_ATOM_NAME`**: `OT1 -> O`, `OT2 -> OXT` for all 20 residues; `CD -> CD1` for `ILE`.
- **`ALTERNATIVE_HYDROGEN_ATOM_NAME`**: CHARMM/AMBER aliases (`HN -> H`, `HT1..3 -> H1..3`, `HB1 -> HB3`, `HG1 -> HG3`, `HD1 -> HD3`, `HE1 -> HE3`, `GLY HA1 -> HA3`, `ILE HG11 -> HG13` & `HD1..3 -> HD11..13`, `SER HG1 -> HG`).

## OpenMM Minimization Bridge (`src/cgback/minimization.py`)

- Force fields: `amber99sbildn.xml` and `amber99_obc.xml`, `CutoffNonPeriodic`, `constraints=None`.
- When `ignore_existing=False`: pins all `CA` atoms and all atoms of unmasked residues (`not heavy_mask`, except hydrogens when `hydrogen_mask=True`) by setting particle mass to `0 * dalton`.
- Device selection: `auto` prefers `CUDA -> OpenCL -> CPU`; explicit `cuda` or `opencl` falls back to `CPU` with a warning if unavailable.
- Coordinate write-back maps OpenMM's N-terminal amide `H` to CGBack's `H1` slot when `loc_types[idx] & NTER == NTER`.
