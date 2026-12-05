---
name: release-cgback
description: >-
  Prepare, verify, and publish a CGBack package release, including version bumps,
  concise changelog updates, README verification, lockfile regeneration,
  work-to-main fast-forward merges, GitHub Actions CI monitoring via gh,
  wheel/sdist builds and offline wheel smoke tests, TestPyPI/PyPI publishing,
  and release tagging. Use this skill when bumping CGBack's version or preparing
  a release.
---

# CGBack Release & Packaging Workflow

## 1. Update Version, Release Notes, README, and Agent Docs

1. Bump `version` in `pyproject.toml`.
2. Add a concise, dated release section in `CHANGES.md` (~10–15 short user-facing bullets grouped by Breaking changes, Features, Performance, Fixes and packaging; avoid exhaustive internal filenames or symbol lists).
3. Audit `README.md` (which renders as the PyPI project page): verify dependency floors, extras, CLI examples, and any Python API snippets by executing them live. Match existing heading/emoji style and keep the AI-assisted development disclosure brief and version-agnostic. Ensure any embedded raw image/GIF URLs point to the **public** mirror `https://raw.githubusercontent.com/genesis-release-r-ccs/cgback/main/...` (not private `bondrewd/cgback`) and verify HTTP 200 with `curl -sI` once `main` is pushed to `sugitalab`.
4. Refresh `AGENTS.md` and `.agents/` if architecture, CLI flags, checkpoints, or workflows changed. Confirm `[tool.hatch.build.targets.sdist]` still excludes `/.agents`, `/AGENTS.md`, and `/assets`.

## 2. Synchronize Lockfiles

Regenerate both lockfiles so `uv.lock` and `pylock.toml` match `pyproject.toml`:

```bash
uv lock
uv export -o pylock.toml
```

Check `git diff pyproject.toml uv.lock pylock.toml` and `uv lock --check` to confirm only intended version/dependency changes appear.

## 3. Run Local Verification

```bash
uvx ruff check src/ tests/
uv run mypy src/cgback
uv run pytest
uv run cgback --version
uv run cgback tests/data/cg_2lcn.pdb -o /tmp/cgback_release_check.pdb -m S -d cpu -v
```

## 4. Merge `work` into `main` (Keeping `work`) and Verify Cross-Platform CI

Develop on `work`, fast-forward `main` without deleting `work`, push both branches, and switch back to `work`:

```bash
git checkout main
git merge --ff-only work
git checkout work
git push origin main work
```

Wait for `.github/workflows/ci.yml` (`ubuntu-latest`, `macos-latest`, `windows-latest`, and `openmm-integration`) to pass before publishing to PyPI. Because the workspace has two remotes (`origin` = private `bondrewd/cgback`, the default; `sugitalab` = public `genesis-release-r-ccs/cgback`), pass `-R bondrewd/cgback` to `gh` (or run `gh repo set-default bondrewd/cgback` once). With a minimal Fine-Grained PAT (`Actions: Read-only`, `Metadata: Read-only`), **use `--json` rather than bare `gh run view <id>`** (bare `gh run view` queries `/check-runs/.../annotations` and fails with HTTP 403):

```bash
gh run list -R bondrewd/cgback --branch main --limit 5 --json databaseId,status,conclusion,headSha,url
gh run view <RUN_ID> -R bondrewd/cgback --json jobs,status,conclusion
```

Once CI is green on `main`, mirror `main` to the public `sugitalab` remote so any updated `README.md` / `assets/` URLs resolve with HTTP 200 before publishing:

```bash
git push sugitalab main
```

## 5. Build, Inspect, and Smoke-Test Distribution Artifacts

```bash
rm -rf dist/ build/
uv build
```

Verify `METADATA` inside the wheel (`Version`, `Author-email`, no `rich` dependency, public `genesis-release-r-ccs` README media URLs), confirm only the three slimmed `S`/`M`/`L` `.pt` checkpoints are shipped, and confirm `.agents/`, `AGENTS.md`, and `assets/` are excluded from both wheel and sdist:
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
