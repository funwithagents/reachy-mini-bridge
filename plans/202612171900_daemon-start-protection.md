# Daemon start protection

**Status:** Done

Implements the settled behavior in `specs/daemon/daemon.md` ("Readiness means the backend is up", "A start that cannot finish"), the daemon spawn's place in `specs/core/bridge.md` ("Bring-up is cancellable") and the controller's interrupt in `specs/examples/control_panel.md` ("Lifecycle"). It delivers a start that ends early and stops its daemon on every path: a daemon reporting a failed start, a cancel, an interpreter exit with a daemon still running. A parent-death watchdog for a bridge process that runs no exit hook (`SIGKILL`, an unhandled `SIGTERM`) stays deferred.

## Scope

- `src/reachy_mini_bridge/daemon.py` — the status read as ready / failed start / not yet (`_read_startup`, `_StartFailed`), the `cancel` parameter of `start_daemon`, the registry of spawned daemons and the `atexit` hook that stops them
- `src/reachy_mini_bridge/audio.py` — `cancel_safe_step` takes an `interrupt` callable, called as the cancel arrives
- `src/reachy_mini_bridge/bridge.py` — `connect()` passes a `cancel` event to `start_daemon` and sets it on a cancel
- `examples/control_panel/controller.py` — an interrupt while `start()` waits on the bring-up cancels it
- `tests/test_daemon.py`, `tests/test_bridge.py`, `tests/test_control_panel.py` — functional tests for each path

## Steps

1. `daemon.py`: `_read_startup(host, port)` returns `True` (a `backend_status`), `_StartFailed(error)` (`state` `"error"`, no backend) or `False`; `is_daemon_ready` is `_read_startup(...) is True`. The `_ready` seam returns the same three values.
2. `_wait_until_ready` raises `DaemonError` on a `_StartFailed`, naming the daemon's reason and, for `real`, what to check on the robot; a spawned daemon is stopped by `start_daemon`'s existing `except BaseException`.
3. `start_daemon(..., cancel=None)`: the wait checks `cancel` before each poll and `_sleep(seconds, cancel)` waits on it, so a set event ends the start within a poll with `DaemonError("... start cancelled ...")`.
4. A module registry of spawned processes: added at spawn, removed once `_stop` has seen the process exit (an interrupted stop leaves it registered). `_stop_left_behind`, registered with `atexit`, sends every exit request first, then waits for each up to the grace and kills it after, logging a warning with the pids.
5. `cancel_safe_step(enter, undo, *, interrupt=None)`: `interrupt()` is called on the cancel before the wait-and-undo; the step's failure in answer is logged at `DEBUG`. The bridge's daemon step passes `interrupt=cancel_start.set`.
6. `ControlPanelController.start()`: on an exception while the ready future is not done, `stop()` (which cancels the bring-up) rather than a bare join.
7. Specs: `daemon.md`, `control_panel.md` set to `Updated` with the design change and back to `Implemented` once verified; `bridge.md` keeps the status it has (its connect-lifecycle plan is still open).

## Verification

- `tests/test_daemon.py`: a failed start ends the wait on the first such read and stops the spawned daemon; a borrowed daemon in that state is an error and left running; the probe reads upstream's error status; a `cancel` set from another thread ends the start within a poll and stops the child; the exit hook stops a daemon whose stop was cut short and leaves stopped and borrowed daemons alone; a real child process is stopped gracefully when its parent exits with a start still waiting in a thread (POSIX).
- `tests/test_bridge.py`: cancelling `connect()` during the daemon start sets its `cancel` and returns at once, nothing left to undo.
- `tests/test_control_panel.py`: a `KeyboardInterrupt` in `start()` during bring-up cancels it within the bound and leaves no connection.
- Manual: with no robot plugged in, `backend: real`, `spawn: always` fails within a few seconds naming the missing serial port, and repeated Ctrl+C during a start leaves no daemon (`pgrep -fl real_daemon` empty).
- `uv run ruff check src tests tests-e2e examples`, `uv run pyright`, `uv run pytest`.
