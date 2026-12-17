# Bridge lifecycle: connect, then start

**Status:** In progress

Implements the lifecycle of `specs/core/bridge.md` ("Lifecycle"): `connect()` / `disconnect()` around `start()` / `stop()`, the checks at connect published as `bridge.capabilities`, and what the pieces under it need for that — the mic feed started by the bridge with its backlog discarded (`specs/audio/microphone.md`, `specs/audio/audio.md`), the camera's first-frame check (`specs/vision/camera.md`), a detector built at connect and kept across sessions (`specs/vision/perception.md`), the harness reading the bridge's capabilities (`specs/testing/testing.md`, `specs/testing/testing_support.md`). It leaves the setup contract's `probe` and the examples on the `start()` / `stop()` pair, which behaves as before for a caller that never calls `connect()`.

## Scope

- `src/reachy_mini_bridge/bridge.py` — `connect()`, `disconnect()`, `connected`, `capabilities`; `start()` / `stop()` over a session stack of their own; the checks; the emotions library loaded at connect
- `src/reachy_mini_bridge/face_detection.py` — `build_detector(...)`; the loop's `start()` taking a built detector; `stop(keep_detector=True)`
- `src/reachy_mini_bridge/camera.py` — `first_frame(read_frame, timeout)`, `CAMERA_CHECK_S`
- `src/reachy_mini_bridge/microphone.py` — `first_chunk(read_sample, timeout)`, `MIC_CHECK_S`; the backlog discarded at `start()`, `MIC_BACKLOG_S`
- `src/reachy_mini_bridge/audio.py` — `MediaSession.start()` binds the mic feed and leaves its start to the bridge
- `src/reachy_mini_bridge/fake_reachy_mini.py` — only if the checks need it (`media.camera` readable for the "no camera" answer)
- `src/reachy_mini_bridge/testing/fixtures.py` — `motion`, `audio`, `camera` taken from `bridge.capabilities`; the feed-based probes removed
- `src/reachy_mini_bridge/__init__.py` — nothing new to export unless the capability names become constants
- `tests/test_bridge.py`, `tests/test_face_detection.py`, `tests/test_camera.py`, `tests/test_microphone.py`, `tests/test_audio.py`, `tests/test_testing_support.py` — the tests below
- `tests-e2e/test_motion.py`, `tests-e2e/test_audio.py` — one live test each (below)
- `docs/reference/api.md`, `docs/getting-started.md`, `docs/guides/testing.md`, `docs/guides/troubleshooting.md` — the lifecycle, `connected`, `capabilities`, reading a missing capability
- `AGENTS.md` — the `bridge.py`, `camera.py`, `microphone.py` rows of the project map
- `specs/_index.md` and the seven specs — back to `Implemented`

## Steps

1. **The detector, built apart from the loop** (`face_detection.py`). Move the build — the factory call on a worker thread, the `detect` check, the release of a bad build — into `build_detector(...)`. `FaceDetection.start(detector=None)` uses the one it is handed, else calls `build_detector`. `FaceDetection.stop(keep_detector=False)`: with `True` the loop stops and returns its detector instead of closing it. Both stay under the loop's one lock, and `stop()` stays owned. Tests: a handed detector means the factory is never called by the loop; `stop(keep_detector=True)` leaves `close()` uncalled and a following `start(detector=...)` samples with the same object; a `start()` with none builds as today.
2. **The camera's check** (`camera.py`). `first_frame(read_frame, timeout)` on a worker thread, paced by `CAMERA_EMPTY_S`, `None` at once when told the client holds no camera (the bridge passes that in; `frame_reader` stays the one place that touches `robot.media`). Tests: a reader returning a frame on its third call; one that never does returns `None` after the timeout and not before; nothing is published on the feed.
3. **The microphone's check and backlog** (`microphone.py`). `first_chunk(read_sample, timeout)` likewise. In the reader thread, before the first publish, drop reads that return a chunk in under `MIC_BACKLOG_S`, at most `MIC_RING_CHUNKS`. Tests: a reader with fifty queued chunks then live ones — the first chunk a subscriber gets is the first live one, `seq` continuous with the previous session's; the fake's paced capture still publishes 100 chunks a second.
4. **The media session binds only** (`audio.py`). `MediaSession.start()` keeps `mic.bind(...)` and drops the feed's start and its stop from the session's stack. Adjust the audio tests that read the feed over a bare `MediaSession` to start the feed themselves.
5. **`connect()` / `disconnect()`** (`bridge.py`). Split today's `start()` at the media session: the first half becomes `connect()` on a connection stack (`_connection_stack`), followed by `_start_daemon_info`, the checks, the emotions library's load (the existing once-per-connection future, a failure logged and leaving `"emotions"` out) and `build_detector` when the config's switches ask. `disconnect()` stops a running session, then closes the connection stack under `owned`. `connected` reads the connection stack; `capabilities` the checked set; `robot` / `raw` / `daemon` are gated on `connected`. The two config refusals at the top of today's `start()` (no detector, a bad custom detector) move to `connect()`.
6. **`start()` / `stop()` over the connection** (`bridge.py`). `start()` calls `connect()` when not connected and remembers that it did (`_connected_by_start`); then the second half of today's bring-up on the session stack, with the mic feed's start first and the built detector handed to the loop. Its failure or cancel unwinds the session stack, then the connection when it made it. `stop()` closes the session stack under `owned` — the loop stopped with `keep_detector=True` when the detector is the one `connect()` built — resets the modes, then disconnects when `_connected_by_start`. The `_require_*` messages name `start()` for verbs and `connect()` for the robot.
7. **Tests on the fake** (`tests/test_bridge.py`), each through the public surface:
   - after `connect()`: `connected` and not `running`; `capabilities` holds `motion`, `audio`, `camera`, `emotions`; the fake recorded no target, no motor command and no played sound; `camera.latest()` and `mic.latest()` are `None`; `say`, `play_emotion`, `set_presence`, `get_motors_state` raise `BridgeError`; `robot` is the fake.
   - `connect()` → `start()` → `stop()` leaves the bridge connected, the same robot object, the media session opened once; a second `start()` runs a session with the config's modes; `disconnect()` closes it all.
   - `start()` → `stop()` with no `connect()` leaves the bridge constructed, as `async with` does.
   - `disconnect()` on a running bridge stops the session first (the head eased, the feeds ended), then disconnects; `disconnect()` twice and `stop()` on a connected bridge are no-ops; `connect()` twice raises.
   - a configured detector with detection on: built once at `connect()`, used by the session, not rebuilt by `stop()` / `start()`, closed once at `disconnect()`; with detection off at connect, built by `set_face_detection(True)` and closed by `stop()`.
   - a fake with no camera, and one whose capture stays silent: `connect()` returns, the capability is absent, one warning is logged, and `start()` still runs.
   - a detector whose build raises fails `connect()` with everything unwound.
   - cancellation, mid-flight: `connect()` cancelled during a check's wait leaves the bridge constructed and reusable; `start()` cancelled on a connected bridge leaves it connected and a later `start()` works; a cancel during `disconnect()` is absorbed until it has finished.
8. **The harness** (`testing/fixtures.py`). `_probe_capabilities` takes `motion`, `audio`, `camera` from `bridge.capabilities` and keeps its own probes for the rest; `_probe_audio` / `_probe_camera` go. Update the harness's tests.
9. **Live tests.** `tests-e2e/test_motion.py`: on a bridge of its own, `connect()`, sample the head pose over a second — it does not move — then `start()` and the idle move shows. `tests-e2e/test_audio.py`: `connect()`, wait, `start()` — the first chunk's time is after `start()`. Measure what the camera check adds to each module's bring-up on a macOS headless sim, where no frame ever comes: if it is the full `CAMERA_CHECK_S` per module, have the harness reuse the run's first answer through a shorter path before merging, and record the number in the plan.
   - **Measured (2026-12-17, macOS headless sim):** the full 5 s per bridge session — five sessions open (`test_audio`, `test_motion`, `test_motors`, the two of `test_lifecycle`), the files gated on `camera` skipping before theirs — about 25 s on a run of 2 min 29 s. Linux headless (CI) and the viewer sim render a camera, so their first frame ends the wait. No shortcut added: it would be a bridge option for a check timeout, an API for one local target; revisit if the macOS headless run becomes a habit.
10. **Docs.** `docs/reference/api.md` "Lifecycle": the three states, the two pairs, what a connected bridge exposes, `capabilities` in the properties table, `connect()` in the errors table beside `start()`. `docs/getting-started.md`: one paragraph on connecting ahead. `docs/guides/testing.md` and `troubleshooting.md`: a missing capability read from `bridge.capabilities` and its warning. `AGENTS.md`: the three module rows.
11. **Statuses.** The seven specs and their index rows back to `Implemented`; this plan `Done`.

## Verification

- `uv run ruff check .`, `uv run ruff format src tests tests-e2e examples`, `uv run pyright`, `uv run pytest` — all green, the new tests of steps 1–8 included.
- `uv run pytest tests-e2e -rs` on the headless sim, and `REACHY_MINI_E2E_SIM_VIEWER=1 uv run pytest tests-e2e -rs` on the viewer sim: the same skips as before the change, the two new live tests passing, the `live target` summary listing the same capabilities.
- `REACHY_MINI_E2E_TARGET=real uv run pytest tests-e2e -rs` on the Lite over USB: `connect()` leaves the head where the daemon's wake-up put it.
- CI green on both engines.

Mark this plan `Done` (here and in [_index.md](_index.md)) only once all pass.
