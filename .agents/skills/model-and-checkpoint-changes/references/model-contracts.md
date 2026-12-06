# Diffusion Model, Graph & Checkpoint Reference

## Packaged Checkpoints (`src/cgback/checkpoints/`)

Loaded via `importlib.resources.files(__package__).joinpath("checkpoints")`:
`protein-carbon-alpha-cutoff-{cutoff:03}-steps-{steps:03}-layers-{layers:03}-hidden-{hidden:03}.pt`

| CLI `-m` | Checkpoint file | Timesteps | Layers | Hidden | Cutoff (Å) |
| :------- | :-------------- | :-------- | :----- | :----- | :--------- |
| `S` | `protein-carbon-alpha-cutoff-008-steps-020-layers-002-hidden-128.pt` | 20 | 2 | 128 | 8.0 |
| `M` (default) | `protein-carbon-alpha-cutoff-008-steps-020-layers-003-hidden-128.pt` | 20 | 3 | 128 | 8.0 |
| `L` | `protein-carbon-alpha-cutoff-008-steps-020-layers-004-hidden-128.pt` | 20 | 4 | 128 | 8.0 |
| `C` (custom) | Any user path via `--custom-model-*` | via `--custom-model-*` | via `--custom-model-*` | via `--custom-model-*` | via `--custom-model-*` |

Packaged `S`/`M`/`L` checkpoints store model weights only (~6.2 MB total) and load with `torch.load(..., map_location=self.device, weights_only=True)`, stripping leading `"module."` prefixes from `state_dict`. Custom `-m C` checkpoints fall back to legacy `weights_only=False` loading with a warning if needed. Loaded models are placed in `.eval()` mode and raw checkpoint dicts are not retained in memory.

## Graph Feature Schema (`src/cgback/dataset.py`, `src/cgback/topology.py`)

Each node feature vector `hu` has **60 dimensions** (one-hot concatenation):
1. **Atom type** (`ATOM_ENCODER`, **36 dims**): alphabetically sorted unique heavy atom names across all 20 amino acids excluding `OXT` and `PAD`.
2. **Residue type** (`RESIDUE_ENCODER`, **20 dims**): alphabetically sorted 1-letter amino acid codes (`A..Y`).
3. **Connectivity** (`CONNECTIVITY_ENCODER`, **4 dims**): `n_terminal=0`, `central=1`, `c_terminal=2`, `disconnected=3`.

`Diffuser` appends 1 scalar time channel (`t / num_timesteps`) before `self.features_embedding = Linear(60 + 1, dim_embedding)` (with the static `hu` projection hoisted out of the denoising loop).

## Per-Residue Graph Layout & Unpacking

- `ProteinDataset` supports lazy/indexed construction (`indexes`, optional prebuilt `ca_tree`) and batched `cKDTree.query_ball_point`, initializing non-`CA` coordinates with Gaussian noise around `CA` while keeping `CA` exact.
- For each residue `idx`, neighbors within `cutoff` of `CA` (sorted):
  - Target atoms (`h`, `x`, count `num_h`): all heavy atoms of residue `idx` in `ATOM_NAME_DICT` order except `CA` and `OXT` -> `[N, C, O, sidechain...]`, `Connectivity.CENTRAL`.
  - Context atoms (`u`, `w`, count `num_u`): central residue `CA` inserted at index `0` (`Connectivity.CENTRAL`), followed by neighbor `CA` atoms tagged `N_TERMINAL` (`idx == jdx + 1`, same chain), `C_TERMINAL` (`idx == jdx - 1`, same chain), or `DISCONNECTED`.
  - Coordinates `x` and `w` are translated by subtracting `w[0]` (central `CA`).
  - Edges `e`: fully connected directed graph without self-loops, looked up from cached complete-graph edge templates by node count.
- `collate_fn` converts `num_h` and `num_u` to `torch.int32`.
- `Backmapper._scatter_batch_coordinates` unpacks each residue relative to `batch.xw[upper]` (central `CA`):
  - `slot 0` (`N`) <- `xw[lower]`
  - `slot 1` (`CA`) <- `0` (then shifted back by input `CA` in `Backmapper.sampling`)
  - `slots 2..3` (`C, O`) <- `xw[lower+1 : lower+3]`
  - `slot 4` (`OXT`) <- stays `NaN` (placed later in `hydrogen.py` for `CTER`)
  - `slots 5..` (sidechain) <- `xw[lower+3 : upper]`

## Neural Architecture & Diffuser (`egnn.py`, `diffuser.py`, `schedulers.py`)

- **`CompleteLocalFrameEGNN`** (active in `Diffuser`):
  - Uses CA-centered coordinates by default (`center_batch=False`, `m = 0`, introduced in `v1.3.0`) for strict batch-size invariance, passes through `num_layers - 1` full `CompleteLocalFrameEGCL` layers + 1 final layer with `invariant_update=False` (with final-layer edge pruning and fused `phi_u1/u2/u3`), and uses `sqrt(u + 1e-12)` backward stability.
  - Builds edge-wise frame `(u1, u2, u3)` from `dx = xi - xj`, `xi x xj`, and `u1 x u2` (regularized with `1e-8`) and aggregates messages with `index_add_` (casting messages to accumulator dtype under autocast).
- **`EGNN` / `EGCL`** (retained and unit-tested in `test_egcl.py`, `test_egnn.py`).
- **`Diffuser`**: single DDPM reverse-diffusion module (`DDIM` and `--diffuser` were removed in `v1.2.0`) supporting streaming `O(batch)` sampling, SDEdit warm-start, and coupled reverse-diffusion guidance.
- **`LinearScheduler` & `CosineScheduler`**:
  - Register `_betas`, `_alphas`, `_alpha_bars` as module buffers plus non-persistent precomputed reverse-step buffers (`persistent=False`, zero GPU syncs); `Backmapper` uses `"cosine"`.
  - Support scalar `t` (`(1,)`) and node-wise `t` (`(N,)`) with safe `t == 1` (`alpha_bar_prev = 1.0`) and non-mutating noise handling.
