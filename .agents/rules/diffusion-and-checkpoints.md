---
trigger: glob
globs: "**/src/cgback/diffuser.py, **/src/cgback/egnn.py, **/src/cgback/schedulers.py, **/src/cgback/dataset.py, **/src/cgback/dataloader.py, **/src/cgback/backmapper.py, **/src/cgback/backmapper_app.py"
description: "Constraints for diffusion models, EGNN layers, noise schedulers, graph datasets, Backmapper orchestration, and CLI flags."
---

# Diffusion, Model & CLI Rules

- **Preserve checkpoint compatibility**: Packaged weights in `src/cgback/checkpoints/*.pt` load into `DDPM`/`DDIM` wrapping `CompleteLocalFrameEGNN` with `dim_features=60` (`Linear(61, dim_embedding)` after appending normalized timestep). Do not rename parameters, alter layer structure, or break `module.` prefix stripping without migrating checkpoints.
- **Keep graph layout synchronized**: Each `ProteinDataset` item stores `num_h` target heavy atoms first (`N`, `C`, `O`, then sidechain atoms in `ATOM_NAME_DICT` order; `CA` and `OXT` excluded), followed by `num_u` fixed context `CA` nodes starting with the central residue `CA` shifted to the origin. `Backmapper.coordinates_from_batches` relies directly on this layout.
- **Watch tensor dtypes, devices, and timesteps**:
  - `BaseScheduler` timesteps are 1-indexed (`1 <= t <= num_timesteps`); keep buffer registration via `register_buffer`.
  - Setting `model.num_timesteps` recreates `self.scheduler` on CPU, so always move the model back with `.to(self.device)`.
  - `collate_fn` casts `num_h` and `num_u` to `torch.uint8` and offsets edge indices `e` in place.
- **Preserve CPU determinism and RNG order**: Do not alter RNG seeding in `Backmapper.setup_rng_seed` or random draw ordering in `ProteinDataset` / `fix_structure` / `DDPM.sample` unless intentionally updating golden tests.
- **Preserve public CLI flags and defaults**: Keep flags, choices, and defaults in `backmapper_app.py` backward-compatible unless the task explicitly changes CLI behavior; keep `tests/test_backmapper.py`'s `args` fixture aligned when adding new CLI options used in `Backmapper`.
