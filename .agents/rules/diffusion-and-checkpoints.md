---
trigger: glob
globs: "**/src/cgback/diffuser.py, **/src/cgback/egnn.py, **/src/cgback/schedulers.py, **/src/cgback/dataset.py, **/src/cgback/dataloader.py, **/src/cgback/models.py, **/src/cgback/config.py, **/src/cgback/backmapper.py, **/src/cgback/backmapper_app.py, **/src/cgback/__init__.py"
description: "Constraints for diffusion models, EGNN layers, noise schedulers, graph datasets, Backmapper engine, Python API, and CLI flags."
---

# Diffusion, Model, API & CLI Rules

- **Preserve checkpoint compatibility**: Packaged model-weight-only checkpoints (`S`, `M`, `L`) in `src/cgback/checkpoints/*.pt` load via `models.py` (`importlib.resources.as_file`, `weights_only=True`, with logged legacy fallback for custom `-m C` checkpoints) into `Diffuser` wrapping `CompleteLocalFrameEGNN` (`dim_features=60`, `center_batch=False` CA-centered default for strict batch-size invariance, `sqrt(u + 1e-12)` backward stability, hoisted static `hu` projection). Do not rename parameters, alter layer structure, or break `module.` prefix stripping without migrating checkpoints.
- **Keep graph layout synchronized**: Each `ProteinDataset` item stores `num_h` target heavy atoms first (`N`, `C`, `O`, then sidechain atoms in `topology.py`/`ATOM_NAME_DICT` order; `CA` and `OXT` excluded), followed by `num_u` fixed context `CA` nodes starting with the central residue `CA` shifted to the origin. `Backmapper._scatter_batch_coordinates` relies directly on this layout.
- **Watch tensor dtypes, devices, and timesteps**:
  - `BaseScheduler` timesteps are 1-indexed (`1 <= t <= num_timesteps`); keep non-persistent precomputed reverse-step buffers (`persistent=False` so `state_dict()` stays checkpoint-compatible), zero GPU syncs in reverse loops, safe `t == 1` handling (`alpha_bar_prev = 1.0`), and no in-place mutation of caller `noise_sampling`.
  - Setting `model.num_timesteps` recreates `self.scheduler` and moves it to the model's current device.
  - `collate_fn` casts `num_h` and `num_u` to `torch.int32` (never `uint8`) and offsets edge indices `e` safely; streaming denoising keeps `O(batch)` graph memory and supports `EdgeBudgetBatchSampler` (`--max-edges`).
  - Under `torch.autocast` (`bf16`/`fp16`), cast scattered message tensors to match the destination accumulator dtype before `index_add_` (e.g. `msg.to(h.dtype)` / `msg.to(x.dtype)` in `egnn.py`).
- **Keep inference 100% pure-PyTorch and hardware-agnostic**:
  - Do **not** add Triton, custom CUDA/C++/AVX-512 kernels, private oneDNN/Triton internal APIs, or host-calibrated chunk/SRAM/CUDA-Graph tables.
  - Guard CUDA `bf16` with `torch.cuda.is_bf16_supported()` in `diffuser.py`; keep pinned async H2D/D2H gated strictly on `device.type == "cuda"`.
  - In `egnn.py`, keep hoisted/fused `w_all` + Layer-0 static projections, universal byte-budgeted MLP tiling (`4096` for 4-byte / `8192` for 2-byte dtypes) decoupled from the `65,536`-edge geometry block, and `--compile` compiling only the pure-tensor tiled edge chunk with writable cache-dir fallback.
  - In cross-sample (`--num-samples`) and cross-frame (`backmap_trajectory(temporal_coherence=False)`) batching, preserve exact per-frame/per-sample `Generator(base_seed + k)` draw-order parity, and use native on-device RNG when `seed=None`.
- **Preserve determinism and library/CLI boundaries**:
  - Use a local `torch.Generator` (seeded via `os.urandom` when `seed=None`, including explicit `generator=...` on `DataLoader`) + `torch.random.fork_rng` on model init so `Backmapper` never mutates global Python/NumPy/PyTorch RNGs.
  - Validate 64-bit seeds, output/report paths, device indices, and incompatible CLI/config combinations upfront; require an explicit file path for `--report FILE` (no optional bare auto-naming) and warn when `--precision fp16` falls back on CPU/MPS.
  - Keep `Backmapper` reusable, lazily loaded, and library-safe (`NullHandler` logging, no `sys.exit`): raise typed `CGBackError` subclasses in library code and translate errors to non-zero `sys.exit(1)` only at the CLI boundary in `backmapper_app.py`.
  - All CLI terminal output (zero-dependency `isolf`-style `ui.py`, ASCII/narrow-terminal safe) writes strictly to `stderr`; never depend on `rich`.
