---
name: model-and-checkpoint-changes
description: >-
  Safely modify CGBack's diffusion model (Diffuser), EGNN / CompleteLocalFrameEGNN
  layers, noise schedulers, graph dataset/dataloader, model loading, Python API,
  or CLI flags. Use this skill when editing diffuser.py, egnn.py, schedulers.py,
  dataset.py, dataloader.py, backmapper.py, backmapper_app.py, __init__.py, or
  src/cgback/checkpoints/.
---

# Diffusion Model, Graph Dataset & Checkpoint Workflow

Consult [model-contracts.md](./references/model-contracts.md) for the exact 60-dim feature schema, graph node ordering, packaged checkpoint catalog, and custom-model CLI flags.

## 1. Check Checkpoint & Graph Compatibility First

Before changing any model, scheduler, or graph-building code:
1. Verify whether the change affects `state_dict` keys or tensor shapes in `Diffuser` (`features_embedding`, `egnn`) or `CompleteLocalFrameEGNN`. Packaged slim `.pt` files in `src/cgback/checkpoints/` must load cleanly with `weights_only=True` without `RuntimeError`.
2. Note that `Diffuser` uses `CompleteLocalFrameEGNN` with `center_batch=False` (`m = 0`, CA-centered origin since `v1.3.0`) for strict batch-size invariance and `sqrt(u + 1e-12)` backward stability, while `tests/test_egcl.py` and `tests/test_egnn.py` cover both `EGCL`/`EGNN` and `CompleteLocalFrameEGCL`/`CompleteLocalFrameEGNN`. Keep both families numerically stable and tested.
3. Verify graph node ordering: `ProteinDataset` places `num_h` target heavy atoms first (`N`, `C`, `O`, sidechain; no `CA` or `OXT`) and `num_u` fixed `CA` context nodes second (central `CA` at `w[0]`, shifted to origin). `Backmapper._scatter_batch_coordinates` unpacks `batch.xw` assuming this exact layout.

## 2. Device, Dtype & Determinism Checklist

- **1-indexed timesteps**: `BaseScheduler.add_noise` and `remove_noise` assert `1 <= t <= num_timesteps` and index `t - 1`. At `t == 1`, `remove_noise` uses `alpha_bar_prev = 1.0` and avoids mutating caller `noise_sampling`.
- **Scheduler device placement**: Assigning `model.num_timesteps = N` recreates `self.scheduler` and moves it onto the model's device.
- **Batch collation**: `collate_fn` concatenates graphs, offsets `e`, builds binary `mask` (`1` for target atoms, `0` for `CA` context), and stores `num_h`/`num_u` as `torch.int32` (never `uint8`).
- **Hoisted static projection**: `Diffuser` projects static `hu` features once per sampling call and adds the per-step time contribution inside the denoising loop.
- **Library & CLI boundaries**: Keep `Backmapper` reusable without `argparse.Namespace` or `sys.exit`; raise typed `CGBackError` subclasses in library code and exit with code `1` only in `backmapper_app.py`.
- **RNG stability**: Use a local `torch.Generator` (seeded via `os.urandom` when `seed=None`) and avoid introducing extra random draws in `ProteinDataset`, `Diffuser.sample`, or `refinement.py`, as they shift golden coordinates.

## 3. Validate

Run linting, focused model/API tests, and end-to-end golden tests across all model sizes (`S`, `M`, `L`) and seeds:

```bash
uvx ruff check src/ tests/
uv run pytest tests/test_dataset.py tests/test_schedulers.py tests/test_egcl.py tests/test_egnn.py tests/test_diffuser.py
uv run pytest tests/test_api.py tests/test_backmapper.py
uv run cgback tests/data/cg_2lcn.pdb -o /tmp/cgback_model_check.pdb -m S -d cpu -v
```

If testing a custom checkpoint via `-m C`, pass all five hidden custom-model flags (`--custom-model-checkpoint-path`, `--custom-model-num-timesteps`, `--custom-model-num-layers`, `--custom-model-dim-hidden`, `--custom-model-cutoff`).
