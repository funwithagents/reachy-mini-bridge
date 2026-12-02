# Faster CI: the system packages each job uses, cached

**Status:** In progress

Implements `specs/testing/ci.md` ("The runner", "System packages"; "Downloads, cached"). Delivers Linux jobs that install only the system packages they use — the static gate nothing on a uv cache hit, the build headers only on a miss — through a composite action that reads the `.deb` files from a weekly Actions cache instead of the archive mirror, whose slow spells cost the static gate over two minutes of apt on a green `main` run; and a uv cache that survives other dependency bumps and uv releases. The fast tier keeps GStreamer: its Linux entries run it.

## Scope

- `.github/actions/apt-install/action.yml` — new: a list installed through a weekly cache of its `.deb` files
- `.github/workflows/ci.yml` — `APT_BASE` split into `APT_RUNTIME` and `APT_BUILD`, `APT_LIVE` kept; `SOURCE_BUILDS` (PyGObject, pycairo) and `UV_VERSION` as the uv cache key; `setup-uv` given an `id`, pinned and moved ahead of the system packages; each job's install through the action, `APT_BUILD` only on a uv cache miss
- `specs/testing/ci.md`, `specs/_index.md` — the three lists, the `.deb` cache, the uv cache key; `Updated`, then `Implemented`
- `AGENTS.md` — `.github/actions/` in the layout table

## Steps

1. The composite action: a key from the image, the sorted list's hash and the ISO week; `actions/cache/restore` with the list's earlier weeks as fallback; `apt-get update`, `apt-get install --no-install-recommends` into the action's own `Dir::Cache::Archives`; `apt-get autoclean`; the directory handed back to the runner's user; `actions/cache/save` when the restore was not an exact hit.
2. The workflow: the lists in `env`; the cache-key step writing the sdist-only packages' locked entries and uv's version to `.ci-source-builds`; `setup-uv` pinned to `UV_VERSION` and keyed on that file; every Linux job installs `APT_BUILD` only on a miss, in a step of its own so its other lists keep their `.deb` cache key; the Linux fast tier `APT_RUNTIME`; each live job `APT_RUNTIME` and `APT_LIVE`.
3. The spec and the map, as scoped.

## Verification

- On the pull request: every job green, the expected skips only. The first run is cold (the new uv key): `APT_BUILD` installed, PyGObject and pycairo built. A second run restores both caches: the static gate installs nothing, every apt-install line reads as many files restored as cached.
- The Linux fast tier runs the GStreamer tests (`test_sound_duration_reads_other_files_through_gstreamer`, the discarded-output and device-lookup tests of `tests/test_audio_devices.py`) and does not skip them.
- `uv run pytest tests/test_project_map.py tests/test_docs_consistency.py`.

Mark this plan `Done` (here and in [_index.md](_index.md)) only once all pass; then `specs/testing/ci.md` returns to `Implemented`.
