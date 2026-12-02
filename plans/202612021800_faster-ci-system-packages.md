# Faster CI: the system packages each job uses, cached

**Status:** Done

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

**Result (2026-12-02):** a cold run, a run with the uv cache back and the `.deb` caches new, a warm rerun — every job green on the first two. The cold runs met the mirror at its slowest, 132 kB/s: a live entry's install took 12 to 15 minutes, the case the cache is for. The first run's single list (the build headers folded into a job's other list on a uv miss) changed its hash, and so its `.deb` key, whenever the uv cache came back; the build headers moved to a step of their own. Warm: every list restored whole (as many files restored as cached), every sync 2 to 4 s, the build step skipped everywhere; the static gate 24 s end to end against 150 s on `main` (its 128 s of apt gone), the Linux fast tiers' and live entries' installs 20 to 40 s (`apt-get update` and the unpack) with no download. The Linux fast tier ran 1157 passed and 1 skipped, as on `main`: the GStreamer tests ran. The warm rerun's Placo entry failed `test_a_face_gone_for_good_hands_over_to_the_other_then_the_head_is_released` on the head engaging the other face's track, a test that passed on the same commit the run before; the system packages and caches are not in its path. Pull-request caches are not readable from `main`, so `main`'s first run after the merge is cold once.
