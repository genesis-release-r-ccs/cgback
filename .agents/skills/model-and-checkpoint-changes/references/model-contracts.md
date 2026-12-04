# Diffusion Model, Graph & Checkpoint Reference

## Packaged Checkpoints (`src/cgback/checkpoints/`)

Loaded via `importlib.resources.files(__package__).joinpath("checkpoints")`:
`protein-carbon-alpha-cutoff-{cutoff:03}-steps-{steps:03}-layers-{layers:03}-hidden-{hidden:03}.pt`

| CLI `-m` | Checkpoint file | Timesteps | Layers | Hidden | Cutoff (Å) |
| :------- | :-------------- | :-------- | :----- | :----- | :--------- |
| `S` | `protein-carbon-alpha-cutoff-008-steps-020-layers-002-hidden-128.pt` | 20 | 2 | 128 | 8.0 |
| `M` (default) | `protein-carbon-alpha-cutoff-008-steps-020-layers-003-hidden-128.pt` | 20 | 3 | 128 | 8.0 |
| `L` | `protein-carbon-alpha-cutoff-008-steps-020-layers-004-hidden-128.pt` | 20 | 4 | 128 | 8.0 |
| `C` (custom) | Includes extra packaged `...-steps-010-layers-003-hidden-128.pt` or any user path | via `--custom-model-*` | via `--custom-model-*` | via `--custom-model-*` | via `--custom-model-*` |

`Backmapper.prepare_model` loads checkpoints with `torch.load(..., map_location=self.device, weights_only=False)` and strips leading `"module."` prefixes from `checkpoint["model"]["state_dict"]`.

## Graph Feature Schema (`src/cgback/dataset.py`)

Each node feature vector `hu` has **60 dimensions** (one-hot concatenation):
1. **Atom type** (`ATOM_ENCODER`, **36 dims**): alphabetically sorted unique heavy atom names across all 20 amino acids excluding `OXT` and `PAD`.
2. **Residue type** (`RESIDUE_ENCODER`, **20 dims**): alphabetically sorted 1-letter amino acid codes (`A..Y`).
3. **Connectivity** (`CONNECTIVITY_ENCODER`, **4 dims**): `n_terminal=0`, `central=1`, `c_terminal=2`, `disconnected=3`.

`BaseDiffuser` appends 1 scalar time channel (`t / num_timesteps`) before `self.features_embedding = Linear(60 + 1, dim_embedding)`.

## Per-Residue Graph Layout & Unpacking

- `ProteinDataset.__init__` initializes non-`CA` coordinates with `np.random.randn(...) + CA`, keeping `CA` exact, then calls `build_dataset(..., cutoff, chains=[system.chain_ids])`.
- For each residue `idx`, neighbors within `cutoff` of `CA` (via `KDTree.query_ball_point`, sorted):
  - Target atoms (`h`, `x`, count `num_h`): all heavy atoms of residue `idx` in `ATOM_NAME_DICT` order except `CA` and `OXT` -> `[N, C, O, sidechain...]`, `Connectivity.CENTRAL`.
  - Context atoms (`u`, `w`, count `num_u`): central residue `CA` inserted at index `0` (`Connectivity.CENTRAL`), followed by neighbor `CA` atoms tagged `N_TERMINAL` (`idx == jdx + 1`, same chain), `C_TERMINAL` (`idx == jdx - 1`, same chain), or `DISCONNECTED`.
  - Coordinates `x` and `w` are translated by subtracting `w[0]` (central `CA`).
  - Edges `e`: all ordered pairs `permutations(range(num_h + num_u), 2)` (fully connected directed graph without self-loops).
- `Backmapper.coordinates_from_batches` unpacks each residue relative to `batch.xw[upper]` (central `CA`):
  - `slot 0` (`N`) <- `xw[lower]`
  - `slot 1` (`CA`) <- `0` (then shifted back by input `CA` in `Backmapper.sampling`)
  - `slots 2..3` (`C, O`) <- `xw[lower+1 : lower+3]`
  - `slot 4` (`OXT`) <- stays `NaN` (placed later in `hydrogen.py` for `CTER`)
  - `slots 5..` (sidechain) <- `xw[lower+3 : upper]`

## Neural Architecture & Diffusers (`egnn.py`, `diffuser.py`, `schedulers.py`)

- **`CompleteLocalFrameEGNN`** (active in `BaseDiffuser`):
  - Centers coordinates (`c = x - mean(x)`), passes through `num_layers - 1` full `CompleteLocalFrameEGCL` layers + 1 final layer with `invariant_update=False`, then adds back the mean.
  - Builds edge-wise orthonormal-like frame `(u1, u2, u3)` from `dx = xi - xj`, `xi x xj`, and `u1 x u2` (regularized with `1e-8`).
- **`EGNN` / `EGCL`** (kept and unit-tested in `test_egcl.py`, `test_egnn.py`):
  - Normalizes `dx` by `sqrt(d2) + 1e2` and uses single scalar edge MLP `EquivariantUpdateLayer`.
- **`DDPM` vs `DDIM`**:
  - `DDPM.get_noise(xw)` returns `torch.randn_like(xw)`.
  - `DDIM.get_noise(xw)` returns `torch.zeros_like(xw)`.
- **`LinearScheduler` & `CosineScheduler`**:
  - Register `_betas`, `_alphas`, `_alpha_bars` as module buffers; `Backmapper` uses `"cosine"`.
  - Support both scalar `t` (shape `(1,)`) and node-wise `t` (shape `(N,)`).
