---
name: release-cgback
description: >-
  Prepare, verify, and publish a CGBack package release, including version bumps,
  concise changelog updates, README verification, lockfile regeneration,
  local pre-release verification gates, work-to-main fast-forward merges,
  wheel/sdist builds and offline wheel smoke tests, TestPyPI/PyPI publishing,
  and release tagging. Use this skill when bumping CGBack's version or preparing
  a release.
---

# CGBack Release & Packaging Workflow

## 1. Update Version, Release Notes, README, and Agent Docs

1. Bump `version` in `pyproject.toml`.
2. Add a concise, dated release section in `CHANGES.md` (~10–15 short user-facing bullets grouped by Breaking changes, Features, Performance, Fixes and packaging; avoid exhaustive internal filenames or symbol lists).
3. Audit `README.md` (which renders as the PyPI project page): verify dependency floors, extras, CLI examples, and any Python API snippets by executing them live. Match existing heading/emoji style and keep the AI-assisted development disclosure brief and version-agnostic. Ensure any embedded raw image/GIF URLs point to the **public** mirror `https://raw.githubusercontent.com/genesis-release-r-ccs/cgback/main/...` (not a private development remote) and verify HTTP 200 with `curl -sI` once `main` is pushed to `sugitalab`.
4. If CLI flags, banner output, or version changed, update `assets/demo.tape` and regenerate `assets/demo.gif` after bumping and syncing the release version into the local environment.
5. Refresh `AGENTS.md` and `.agents/` if architecture, CLI flags, checkpoints, or workflows changed, keeping them general and free of credentials or host-specific details. Confirm `[tool.hatch.build.targets.sdist]` still excludes `/.agents`, `/AGENTS.md`, `/assets`, `/uv.lock`, and `/pylock.toml`.

## 2. Synchronize Lockfiles

Regenerate both lockfiles so `uv.lock` and `pylock.toml` match `pyproject.toml`:

```bash
uv lock
uv export -o pylock.toml
```

Check `git diff pyproject.toml uv.lock pylock.toml` and `uv lock --check` to confirm only intended version/dependency changes appear.

## 3. Run Local Verification (Standardized Pre-Release Gate)

Run the full local pre-release verification gate before merging or publishing:

1. **Lint (`ruff`)**:
   ```bash
   uv run ruff check src/ tests/
   # (or: uvx ruff check src/ tests/)
   ```
2. **Static type check (`mypy`)**:
   ```bash
   uv run mypy src/cgback
   ```
3. **Full test suite (`pytest`)**:
   ```bash
   uv run pytest
   ```
4. **CLI smoke checks**:
   ```bash
   uv run cgback --version
   uv run cgback tests/data/cg_2lcn.pdb -o /tmp/cgback_release_check.pdb -m S -d cpu -v
   ```
5. **OpenMM CPU energy minimization smoke test** (requires `--extra openmm`):
   ```bash
   uv run cgback tests/data/cg_2lcn.pdb -o /tmp/cgback_release_omm.pdb -m S -d cpu -e --energy-minimization-device cpu --report /tmp/cgback_release_omm.json -q
   uv run python -c "
   import json, math, cgback
   rep = json.loads(open('/tmp/cgback_release_omm.json', encoding='utf-8').read())
   assert rep['minimization_ran'] is True
   assert rep['minimization_final_energy_kj'] is not None and math.isfinite(rep['minimization_final_energy_kj'])
   assert rep['minimization_final_energy_kj'] <= rep['minimization_initial_energy_kj']
   assert cgback.load('/tmp/cgback_release_omm.pdb').check_quality().is_clean
   "
   rm -f /tmp/cgback_release_check.pdb /tmp/cgback_release_omm.pdb /tmp/cgback_release_omm.json
   ```
6. **Build, inspect wheel/sdist, and run clean-venv wheel smoke test** (see Section 5 below).

## 4. Merge `work` into `main` (Keeping `work`) and Mirror to Public `sugitalab`

Only push when explicitly requested by the user, and **never touch branch `v2.0`** (maintained by another team). Develop on `work`, fast-forward `main` without deleting `work`, switch back to `work`, and push `main`/`work` plus the public `sugitalab` mirror so updated `README.md` / `assets/` URLs resolve with HTTP 200 before publishing:

```bash
git checkout main
git merge --ff-only work
git checkout work
git push origin main work
git push sugitalab main
```

Automated CI is disabled on private `origin` (`bondrewd/cgback`) and `.github/workflows/ci.yml` uses manual `workflow_dispatch:` only; rely on the Section 3 local verification gate before publishing (or optionally trigger a manual `workflow_dispatch` run on public `genesis-release-r-ccs/cgback` if desired).

## 5. Build, Inspect, and Smoke-Test Distribution Artifacts

```bash
rm -rf dist/ build/
uv build
```

Verify `METADATA` inside the wheel (`Version`, `Author-email`, `Project-URL: Repository, https://github.com/genesis-release-r-ccs/cgback`, no `rich` dependency, public `genesis-release-r-ccs` README media URLs), confirm only the three slimmed `S`/`M`/`L` `.pt` checkpoints and `cgback/py.typed` are shipped, and confirm `.agents/`, `AGENTS.md`, `tests/`, and `assets/` (plus `uv.lock` and `pylock.toml` from the sdist) are excluded from wheel and sdist as configured:
- `protein-carbon-alpha-cutoff-008-steps-020-layers-002-hidden-128.pt`
- `protein-carbon-alpha-cutoff-008-steps-020-layers-003-hidden-128.pt`
- `protein-carbon-alpha-cutoff-008-steps-020-layers-004-hidden-128.pt`

Smoke-test the built wheel in a clean temp venv without re-downloading PyTorch:

```bash
rm -rf /tmp/cgback_whl_test /tmp/cgback_whl_out.pdb
uv venv /tmp/cgback_whl_test --python 3.10
uv pip install --python /tmp/cgback_whl_test/bin/python --no-deps dist/cgback-*.whl
PYTHONPATH=/tmp/cgback_whl_test/lib/python3.10/site-packages:.venv/lib/python3.10/site-packages \
  /tmp/cgback_whl_test/bin/cgback --version
PYTHONPATH=/tmp/cgback_whl_test/lib/python3.10/site-packages:.venv/lib/python3.10/site-packages \
  /tmp/cgback_whl_test/bin/cgback tests/data/cg_2lcn.pdb -o /tmp/cgback_whl_out.pdb -m S -d cpu
PYTHONPATH=/tmp/cgback_whl_test/lib/python3.10/site-packages:.venv/lib/python3.10/site-packages \
  /tmp/cgback_whl_test/bin/python -c "import cgback; assert '/tmp/cgback_whl_test/' in cgback.__file__; print(cgback.__version__)"
rm -rf /tmp/cgback_whl_test /tmp/cgback_whl_out.pdb
```

## 6. Publish, Tag, and Clean Up

1. Dry-run publish to TestPyPI, then publish to PyPI (prefer having the user run `UV_PUBLISH_TOKEN=... uv publish` in their own terminal so tokens stay out of chat transcripts and VCS; if invoked directly, pass `--token` without writing tokens to files or echoing them in replies):
   ```bash
   uv publish --publish-url https://test.pypi.org/legacy/
   uv publish
   ```
2. Tag `main` and push the release tag to both `origin` and `sugitalab` (staying on `work`, ensuring `sugitalab/main` is up to date):
   ```bash
   git tag vX.Y.Z main
   git push origin vX.Y.Z
   git push sugitalab main vX.Y.Z
   ```
   *(If a metadata/docs fix lands before PyPI upload and the user approves moving the tag forward, rebuild `dist/` from the new `main` commit and update the tag on both `origin` and `sugitalab`.)*
3. Remove build artifacts (`rm -rf dist/ build/`) and verify `git status` is clean on branch `work`.
