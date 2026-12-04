---
name: model-and-checkpoint-changes
description: >-
  Safely modify CGBack's diffusion models (DDPM/DDIM), EGNN / CompleteLocalFrameEGNN
  layers, noise schedulers, graph dataset/dataloader, model loading, or CLI flags.
  Use this skill when editing diffuser.py, egnn.py, schedulers.py, dataset.py,
  dataloader.py, backmapper.py, backmapper_app.py, or src/cgback/checkpoints/.
---

# Diffusion Model, Graph Dataset & Checkpoint Workflow

Consult [model-contracts.md](./references/model-contracts.md) for the exact 60-dim feature schema, graph node ordering, packaged checkpoint catalog, and custom-model CLI flags.

## 1. Check Checkpoint & Graph Compatibility First

Before changing any model, scheduler, or graph-building code:
1. Verify whether the change affects `state_dict` keys or tensor shapes in `BaseDiffuser` (`features_embedding`, `egnn`) or `CompleteLocalFrameEGNN`. Packaged `.pt` files in `src/cgback/checkpoints/` must load cleanly without `RuntimeError`.
2. Note that `BaseDiffuser` uses `CompleteLocalFrameEGNN`, while `tests/test_egcl.py` and `tests/test_egnn.py` test `EGCL`/`EGNN` directly. Keep both families numerically stable (finite outputs on zero/small/large/identical coordinates) and equivariant.
3. Verify graph node ordering: `ProteinDataset` places `num_h` target heavy atoms first (`N`, `C`, `O`, sidechain; no `CA` or `OXT`) and `num_u` fixed `CA` context nodes second (central `CA` at `w[0]`, shifted to origin). `Backmapper.coordinates_from_batches` unpacks `batch.xw` assuming this exact layout.

## 2. Device, Dtype & Determinism Checklist

- **1-indexed timesteps**: `BaseScheduler.add_noise` and `remove_noise` assert `1 <= t <= num_timesteps` and index `t - 1`. At `t == 1`, `remove_noise` zeroes `noise_sampling`.
- **Scheduler device placement**: Assigning `model.num_timesteps = N` recreates `self.scheduler` on CPU; always follow with `model = model.to(device)` (as in `Backmapper.set_model_timesteps`).
- **Batch collation**: `collate_fn` concatenates graphs, offsets `e` in place, builds binary `mask` (`1` for target atoms, `0` for `CA` context), and converts `num_h`/`num_u` to `torch.uint8`.
- **CLI & test fixture alignment**: If adding a CLI option to `backmapper_app.py` that `Backmapper` reads from `self.args`, update the `args` fixture in `tests/test_backmapper.py` as well.
- **RNG stability**: Avoid introducing extra `np.random` or `torch.randn` calls in `ProteinDataset.__init__`, `DDPM.sample`, or `Backmapper.fix_structure`, as they shift golden coordinates.

## 3. Validate

Run focused model tests first, then end-to-end golden tests across all model sizes (`S`, `M`, `L`) and seeds:

```bash
uv run pytest tests/test_dataset.py tests/test_schedulers.py tests/test_egcl.py tests/test_egnn.py tests/test_diffuser.py
uv run pytest tests/test_backmapper.py
uv run cgback tests/data/cg_2lcn.pdb -o /tmp/cgback_model_check.pdb -m S -d cpu -v
```

If testing a custom checkpoint via `-m C`, pass all five hidden custom-model flags (`--custom-model-checkpoint-path`, `--custom-model-num-timesteps`, `--custom-model-num-layers`, `--custom-model-dim-hidden`, `--custom-model-cutoff`).
