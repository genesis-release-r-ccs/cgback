---
name: release-cgback
description: >-
  Prepare and verify a CGBack package release, including version bumps,
  lockfile regeneration, changelog updates, wheel/sdist builds, and checkpoint
  verification. Use this skill when bumping CGBack's version or preparing a
  new release.
---

# CGBack Release & Packaging Workflow

## 1. Update Version and Release Notes

1. Bump `version` in `pyproject.toml`.
2. Add a dated release section in `CHANGES.md` summarizing performance, correctness, CLI, and documentation changes since the previous release.
3. Update `README.md` if installation instructions, dependencies, CLI flags, or usage examples changed.

## 2. Synchronize Lockfiles

Regenerate both lockfiles so `uv.lock` and `pylock.toml` match `pyproject.toml`:

```bash
uv lock
uv export -o pylock.toml
```

Check `git diff pyproject.toml uv.lock pylock.toml` to confirm only intended version/dependency changes appear.

## 3. Run Full Verification

Run the complete test suite and a CLI smoke test writing to `/tmp`:

```bash
uv run pytest
uv run cgback --version
uv run cgback tests/data/cg_2lcn.pdb -o /tmp/cgback_release_check.pdb -m S -d cpu -v
```

Confirm `--version` prints the new version string from `pyproject.toml`.

## 4. Build and Inspect Distribution Artifacts

Build both sdist and wheel with Hatchling via `uv`:

```bash
rm -rf dist/
uv build
```

Verify that all four `.pt` checkpoints (matching `MANIFEST.in`) and package sources are present, and that `.agents/` or generated temp files are not accidentally shipped inside `cgback/` package data:

```bash
python3 -m zipfile -l dist/cgback-*.whl
tar -tzf dist/cgback-*.tar.gz
```

Expected checkpoints in wheel and sdist:
- `protein-carbon-alpha-cutoff-008-steps-010-layers-003-hidden-128.pt`
- `protein-carbon-alpha-cutoff-008-steps-020-layers-002-hidden-128.pt`
- `protein-carbon-alpha-cutoff-008-steps-020-layers-003-hidden-128.pt`
- `protein-carbon-alpha-cutoff-008-steps-020-layers-004-hidden-128.pt`

## 5. Clean Up

Remove build artifacts (`rm -rf dist/ build/`) and verify `git status` contains only intentional tracked changes before committing or tagging.
