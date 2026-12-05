---
trigger: glob
globs: "**/src/cgback/diffuser.py, **/src/cgback/egnn.py, **/src/cgback/schedulers.py, **/src/cgback/dataset.py, **/src/cgback/dataloader.py, **/src/cgback/backmapper.py, **/src/cgback/backmapper_app.py, **/src/cgback/__init__.py"
description: "Constraints for diffusion models, EGNN layers, noise schedulers, graph datasets, Backmapper engine, Python API, and CLI flags."
---

# Diffusion, Model, API & CLI Rules

- **Preserve checkpoint compatibility**: Packaged model-weight-only checkpoints (`S`, `M`, `L`) in `src/cgback/checkpoints/*.pt` load into `Diffuser` wrapping `CompleteLocalFrameEGNN` with `dim_features=60` (`Linear(61, dim_embedding)` with hoisted static `hu` projection) using `weights_only=True` (with logged legacy fallback for custom `-m C` checkpoints). Do not rename parameters, alter layer structure, remove `CompleteLocalFrameEGNN` batch-mean centering (until retraining in v2.0), or break `module.` prefix stripping without migrating checkpoints.
- **Keep graph layout synchronized**: Each `ProteinDataset` item stores `num_h` target heavy atoms first (`N`, `C`, `O`, then sidechain atoms in `topology.py`/`ATOM_NAME_DICT` order; `CA` and `OXT` excluded), followed by `num_u` fixed context `CA` nodes starting with the central residue `CA` shifted to the origin. `Backmapper.coordinates_from_batches` relies directly on this layout.
- **Watch tensor dtypes, devices, and timesteps**:
  - `BaseScheduler` timesteps are 1-indexed (`1 <= t <= num_timesteps`); keep buffer registration via `register_buffer`, safe `t == 1` handling (`alpha_bar_prev = 1.0`), and no in-place mutation of caller `noise_sampling`.
  - Setting `model.num_timesteps` recreates `self.scheduler` and moves it to the model's current device.
  - `collate_fn` casts `num_h` and `num_u` to `torch.int32` (never `uint8`) and offsets edge indices `e` safely.
- **Preserve determinism and library/CLI boundaries**:
  - Do not alter RNG seeding in `Backmapper.setup_rng_seed` or random draw ordering in `ProteinDataset` / `fix_structure` / `Diffuser.sample` unless intentionally updating golden tests.
  - Keep `Backmapper` reusable without `argparse.Namespace` or `sys.exit`: raise typed `CGBackError` subclasses in library code and translate errors to non-zero `sys.exit(1)` only at the CLI boundary in `backmapper_app.py`.
  - Always call `model.eval()`, avoid retaining raw `self.checkpoint`, and avoid leaking duplicate logger handlers across `Backmapper` instances.
- **Preserve public CLI flags and Python API**: Keep `cgback.load`, `cgback.backmap`, `cgback.write`, `Backmapper`, and CLI flags/defaults in `backmapper_app.py` backward-compatible unless explicitly tasked to change them (`--diffuser` and `DDIM` were removed in `v1.2.0`).
