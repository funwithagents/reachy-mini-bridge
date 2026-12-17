"""Daemon lifecycle: bring up / tear down a local ``reachy-mini-daemon`` (specs/daemon/daemon.md).

Upstream's ``ReachyMini`` is a client that connects to a separately running daemon in
its constructor. ``managed_daemon`` sits between "a config that says ``sim``" (or a
USB-attached ``real`` robot) and "a daemon ready to accept that client": own it or borrow
it, wait for *readiness* (the backend is up, not merely the port), launch headless by
default, scrub the GStreamer environment the child inherits, forward the child's own log
lines into the bridge's, and stop exactly what was started. Shared by
``ReachyMiniBridge`` and the testing harness (``reachy_mini_bridge.testing``).

The process-spawning and readiness-probing steps are module-private callables
(``_spawn``, ``_ready``, ``_sleep``, ``_port_open``, ``_placo_available``) resolved at
call time, so the deterministic tests script them without a daemon.

A start is protected on every path (specs/daemon/daemon.md "A start that cannot finish"):
a daemon that reports its start failed ends the wait at once, a ``cancel`` event set
from another thread ends it within a poll, and every daemon spawned and not yet stopped
is stopped when the interpreter exits.
"""

from __future__ import annotations

import atexit
import importlib.util
import json
import logging
import os
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from collections import deque
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, Any, NamedTuple, Protocol

from .config import (
    DAEMON_BACKENDS,
    UPSTREAM_KINEMATICS_ENGINES,
    DaemonConfig,
    SimAudioSettings,
    SimCameraSettings,
)
from .errors import DaemonError

__all__ = [
    "DaemonHandle",
    "DaemonInfo",
    "daemon_differences",
    "describe_audio_output",
    "describe_camera",
    "is_daemon_ready",
    "launch_command",
    "managed_daemon",
    "scrubbed_env",
    "status_url",
]


@dataclass(frozen=True)
class DaemonInfo:
    """How the daemon a session runs on is running (specs/daemon/daemon.md "What the daemon
    reports"): ``kinematics_engine`` from upstream's API, for any daemon; the rest from
    a bridge launcher. ``None`` is unknown: a daemon that does not say."""

    kinematics_engine: str | None = None  # upstream's name, e.g. "AnalyticalKinematics"
    launcher: str | None = None  # "sim" | "real"; None: not a bridge launcher
    camera: SimCameraSettings | None = None
    audio: SimAudioSettings | None = None
    scene: str | None = None
    headless: bool | None = None
    preload_datasets: bool | None = None
    sim_displays: tuple[str, ...] | None = None

    @classmethod
    def from_report(cls, report: Any, kinematics_engine: str | None) -> DaemonInfo:
        """From a launcher's answer, ``None`` for a daemon with no such route. Raises on
        a malformed answer and ignores fields it does not know, so the report can grow."""
        if report is None:
            return cls(kinematics_engine=kinematics_engine)
        launcher = report["launcher"]
        if launcher == "real":
            return cls(kinematics_engine=kinematics_engine, launcher=launcher)
        if launcher != "sim":
            raise ValueError(f"unknown launcher {launcher!r}")
        camera = report["camera"]
        fields = {"source": camera["source"]}
        if camera["source"] == "webcam":
            fields["hfov_deg"] = camera["hfov_deg"]
        audio = report.get("audio") or {}
        return cls(
            kinematics_engine=kinematics_engine,
            launcher=launcher,
            camera=SimCameraSettings.from_dict(fields),
            audio=SimAudioSettings.from_dict(
                {
                    "input_device": audio.get("input_device"),
                    "output_device": audio.get("output_device"),
                    # absent from an older launcher's report: it discarded nothing
                    "discard_output": bool(audio.get("discard_output", False)),
                }
            ),
            scene=str(report["scene"]),
            headless=bool(report["headless"]),
            preload_datasets=bool(report["preload_datasets"]),
            sim_displays=tuple(report["sim_displays"]),
        )


def describe_camera(camera: SimCameraSettings) -> str:
    if camera.source == "webcam":
        return f"webcam ({camera.hfov_deg:g}° hfov)"
    return camera.source


def describe_audio_output(audio: SimAudioSettings) -> str:
    """The robot's speaker in a phrase: discarded, a device's name, or the default."""
    if audio.discard_output:
        return "discarded"
    return audio.output_device or "default"


def _same_camera(a: SimCameraSettings, b: SimCameraSettings) -> bool:
    """Whether the two give one camera model: ``device`` plays no part in it, and
    ``hfov_deg`` none for a ``sim`` source."""
    if a.source != b.source:
        return False
    return a.source != "webcam" or a.hfov_deg == b.hfov_deg


def _the(output: str) -> str:
    return "the default" if output == "default" else output


def _scene_stem(scene: str) -> str:
    """A scene's name: a file's stem, since a launcher reports a file by the upstream
    scene name that resolves to it."""
    return Path(scene).stem


def daemon_differences(info: DaemonInfo, config: DaemonConfig) -> list[str]:
    """Where a known value of ``info`` contradicts ``config``, one phrase each
    (specs/daemon/daemon.md "What the daemon reports"). A scene the config does not name
    is no opinion; a display counts when the config turns it on and the daemon does not
    run it; ``headless`` and ``preload_datasets`` change nothing for a session."""
    differences = []
    wanted_engine = UPSTREAM_KINEMATICS_ENGINES[config.kinematics_engine]
    if info.kinematics_engine not in (None, wanted_engine):
        differences.append(
            f"kinematics engine is {info.kinematics_engine}, "
            f"the config says {wanted_engine}"
        )
    if info.camera is not None and not _same_camera(info.camera, config.camera):
        differences.append(
            f"camera is {describe_camera(info.camera)}, "
            f"the config says {describe_camera(config.camera)}"
        )
    if info.audio is not None:
        wanted_in, running_in = config.audio.input_device, info.audio.input_device
        if wanted_in is not None and wanted_in != running_in:
            differences.append(
                f"audio input is {running_in or 'the default'}, "
                f"the config says {wanted_in}"
            )
        # The output: a config naming a device or discarding has an opinion.
        wanted_out = describe_audio_output(config.audio)
        running_out = describe_audio_output(info.audio)
        if (
            config.audio.output_device is not None or config.audio.discard_output
        ) and wanted_out != running_out:
            differences.append(
                f"audio output is {_the(running_out)}, the config says {wanted_out}"
            )
    if (
        info.scene is not None
        and config.scene is not None
        and _scene_stem(info.scene) != _scene_stem(config.scene)
    ):
        differences.append(f"scene is {info.scene}, the config says {config.scene}")
    if info.sim_displays is not None:
        missing = [
            name
            for name, on in vars(config.sim_displays).items()
            if on and name not in info.sim_displays
        ]
        if missing:
            differences.append(
                f"display(s) {', '.join(missing)} off, the config turns them on"
            )
    return differences


_POLL_INTERVAL_S = 1.0
# One readiness probe's HTTP timeout: a daemon that answers slower than this is polled again.
_PROBE_TIMEOUT_S = 3.0
_TERMINATE_GRACE_S = 10.0

# The child's own log lines (specs/daemon/daemon.md "The child's output reaches the bridge's log"):
# re-emitted under this logger, at the level the line carries when it carries one — the
# daemon logs `name - LEVEL - message` — and at DEBUG otherwise, so a working daemon is
# quiet while a problem inside it reaches whoever is running the bridge. The last lines ride
# along on the DaemonError of a launch that never becomes ready.
logger = logging.getLogger(__name__)
_child_logger = logging.getLogger(f"{__name__}.child")
_CHILD_LEVELS = {
    "CRITICAL": logging.CRITICAL,
    "ERROR": logging.ERROR,
    "WARNING": logging.WARNING,
}
_CHILD_TAIL_LINES = 12
# How long a reader gets to finish draining a pipe that has ended before its lines are
# quoted or its thread let go: a stopped daemon's pipe is at EOF, so this is slack, not a
# wait — a daemon still running (the readiness timeout) spends it once, on the error path.
_CHILD_DRAIN_S = 0.5

# GStreamer-bundle env vars that `reachy_mini`'s `gstreamer_bundle.pth` *prepends* to at
# every Python startup. A parent that has imported `reachy_mini` (every bridge process)
# already has them set; the child's own `.pth` would prepend again, producing doubled
# single-value paths (`scanner:scanner`) GStreamer can't exec, so the external plugin
# scanner fails and the in-process fallback segfaults on `libgstpython.dylib`. Scrubbing
# lets the child set fresh, correct values — what upstream's own app launcher does.
_GST_BUNDLE_ENV = (
    "GST_PLUGIN_PATH_1_0",
    "GST_PLUGIN_SYSTEM_PATH_1_0",
    "GST_REGISTRY_1_0",
    "GST_PLUGIN_SCANNER_1_0",
    "GI_TYPELIB_PATH",
    "PYGI_DLL_DIRS",
    "XDG_DATA_DIRS",
    "XDG_CONFIG_DIRS",
)

_VIEWER_HINT = (
    " — the viewer (daemon.headless = false) needs an unlocked GUI session with a "
    "display; a locked screen makes the viewer hang or crash"
)
# The likeliest cause of a spawned daemon that is not ready in time: its first start
# after an install, when GStreamer builds its plugin registry (minutes on macOS, the
# bundle's libraries checked one by one) — named first, before the display hint.
_FIRST_START_HINT = (
    ": a first start after an install is the usual cause (GStreamer building its "
    "plugin registry can take minutes; prepare the setup's media item, or raise "
    "daemon.startup_timeout, and start again)"
)


@dataclass(frozen=True)
class DaemonHandle:
    """What ``start_daemon`` returns (and ``managed_daemon`` yields): where the daemon is,
    whether we own it, and — when we do — the ``stop()`` that ends it."""

    host: str
    port: int
    # True when start_daemon spawned the process; stop() then stops it
    owned: bool
    # the spawned process, when owned
    pid: int | None
    # the owned process and the reader of its output; None when borrowed, and once stopped
    _proc: _Process | None = field(default=None, repr=False, compare=False)
    _output: _ChildOutput | None = field(default=None, repr=False, compare=False)

    def stop(self) -> None:
        """Stop an owned daemon — terminate, grace, kill — and stop draining its output.
        A no-op on a borrowed daemon, and on a second call."""
        proc, output = self._proc, self._output
        if proc is None:
            return
        object.__setattr__(self, "_proc", None)
        object.__setattr__(self, "_output", None)
        try:
            _stop(proc)
        finally:
            if output is not None:
                output.stop()


class _Process(Protocol):
    """The slice of ``subprocess.Popen`` the lifecycle uses (tests script a stand-in)."""

    @property
    def pid(self) -> int: ...
    @property
    def stdout(self) -> IO[bytes] | None: ...
    def poll(self) -> int | None: ...
    def terminate(self) -> None: ...
    def send_signal(self, sig: int) -> None: ...
    def kill(self) -> None: ...
    def wait(self, timeout: float | None = None) -> int: ...


# --- pure pieces -------------------------------------------------------------------


def scrubbed_env(base: Mapping[str, str] | None = None) -> dict[str, str]:
    """The child's environment: ``base`` (default ``os.environ``) minus the GStreamer-bundle
    vars (see the module note)."""
    env = dict(os.environ if base is None else base)
    for key in _GST_BUNDLE_ENV:
        env.pop(key, None)
    return env


def child_line_level(line: str) -> int:
    """The level a child's log line carries — the daemon logs ``name - LEVEL - message`` —
    or ``DEBUG``, which is where an unrecognised line belongs until it proves otherwise."""
    for name, level in _CHILD_LEVELS.items():
        if f" - {name} - " in line:
            return level
    return logging.DEBUG


class _ChildOutput:
    """Drains a spawned daemon's merged stdout/stderr into the bridge's log, in its own
    thread, keeping the last lines for the error of a launch that fails.

    A ``None`` stream (a scripted process in the tests) forwards nothing.
    """

    def __init__(self, stream: IO[bytes] | None) -> None:
        self._stream = stream
        self._lines: deque[str] = deque(maxlen=_CHILD_TAIL_LINES)
        self._thread: threading.Thread | None = None
        if stream is not None:
            self._thread = threading.Thread(
                target=self._drain, name="daemon-output", daemon=True
            )
            self._thread.start()

    def _drain(self) -> None:
        stream = self._stream
        assert stream is not None
        try:
            for raw in stream:
                line = raw.decode("utf-8", "replace").rstrip()
                if not line:
                    continue
                self._lines.append(line)
                _child_logger.log(child_line_level(line), "%s", line)
        except (OSError, ValueError):
            pass  # the pipe closed under the read: the daemon was stopped

    def tail(self) -> str:
        """The daemon's last lines, ready to append to a ``DaemonError`` (empty if none).

        A daemon that has just died still has words in flight: give the reader the moment
        it needs to finish the pipe before quoting it.
        """
        self._settle(_CHILD_DRAIN_S)
        lines = list(self._lines)
        if not lines:
            return ""
        return "; the daemon's last output:\n  " + "\n  ".join(lines)

    def _settle(self, timeout: float) -> None:
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=timeout)

    def stop(self) -> None:
        """Let the reader finish the pipe, then close it if it never ends.

        Draining before closing is what keeps a dying daemon's last lines — closing first
        cuts the read off mid-stream and loses exactly the words that explain the failure.
        """
        self._settle(_CHILD_DRAIN_S)
        alive = self._thread is not None and self._thread.is_alive()
        if alive and self._stream is not None:
            try:
                self._stream.close()  # unblock a read on a pipe that will not end
            except OSError:
                pass
            self._settle(1.0)


def launch_command(
    config: DaemonConfig,
    *,
    backend: str = "sim",
    host: str = "127.0.0.1",
    port: int = 8000,
    system: str | None = None,
) -> list[str]:
    """The argv for a ``backend`` daemon per ``config``, bound to ``host:port``.

    Every recipe ends with the address flags ``--fastapi-host <host> --fastapi-port
    <port>`` (specs/daemon/daemon.md "The launch command"): upstream's daemon binds its
    HTTP API where they say, and ``start_daemon`` polls that same address for readiness.
    Without them it binds upstream's defaults (port 8000) whatever the caller asked.

    ``sim`` (docs/guides/running-daemons.md) — every recipe runs the bridge's sim daemon
    launcher (specs/daemon/sim_daemon.md: upstream's daemon with the ``config.camera``
    source and the sim displays): headless ``<this interpreter> -m
    reachy_mini_bridge.sim_daemon --headless --[no-]preload-datasets --kinematics-engine
    E [--scene S] [camera flags] [audio flags]`` — on Linux with the eye camera rendered offscreen, on macOS camera-less
    (specs/daemon/sim_daemon.md "The headless camera"); viewer ``<viewer interpreter> -m
    reachy_mini_bridge.sim_daemon [...] [display flags]`` (the window's GL context; needs
    a GUI session; ``--sim-display <name>`` per display on in ``config.sim_displays``),
    the viewer interpreter being ``mjpython`` on macOS — the passive viewer runs only
    under it there — and this interpreter elsewhere (``system`` is ``sys.platform``'s
    word, read when omitted). A ``config.scene`` ending in ``.xml`` is a scene *file*,
    run by the test scene's launcher (``reachy_mini_bridge.testing.sim_scene``,
    specs/testing/sim_scene.md) built on it. ``real`` — a USB-attached robot: ``<this interpreter>
    -m reachy_mini_bridge.real_daemon --[no-]preload-datasets --kinematics-engine E``
    — the bridge's real daemon launcher (specs/daemon/real_daemon.md: upstream's hardware daemon
    with the macOS camera check). The engine flag is on every recipe, sim and real
    alike, always explicit, ``E`` being upstream's name for ``config.kinematics_engine``
    (specs/core/config.md "Kinematics engines"); the sim solves its targets through it as
    the robot does. Media stays on. Raises ``DaemonError`` when a sim launcher is not on
    ``PATH``, and when the engine is ``placo`` with no ``placo`` package importable
    (the ``placo`` extra) — before anything is spawned, the child being this
    interpreter's environment.
    """
    _check_backend(backend)
    engine = _engine_flags(config)
    if backend == "real":
        cmd = [sys.executable, "-m", "reachy_mini_bridge.real_daemon"]
        cmd.append(_preload_flag(config))
        return cmd + engine + _address_flags(host, port)
    if shutil.which("reachy-mini-daemon") is None:
        raise DaemonError(
            "no 'reachy-mini-daemon' launcher on PATH — install the sim extra "
            "(reachy-mini-bridge[sim])"
        )
    exe = sys.executable if config.headless else _viewer_interpreter(system)
    if config.scene is not None and _scene_is_path(config.scene):
        cmd = [exe, "-m", "reachy_mini_bridge.testing.sim_scene", "--scene-path"]
        cmd.append(os.path.abspath(config.scene))
    else:
        cmd = [exe, "-m", "reachy_mini_bridge.sim_daemon"]
        if config.scene is not None:
            cmd += ["--scene", config.scene]
    if config.headless:
        cmd.append("--headless")
    cmd.append(_preload_flag(config))
    cmd += (
        engine + _camera_flags(config) + _audio_flags(config) + _display_flags(config)
    )
    return cmd + _address_flags(host, port)


def _viewer_interpreter(system: str | None) -> str:
    """The interpreter the viewer daemon runs under: ``mjpython`` on macOS, where
    MuJoCo's passive viewer runs only under it, and this interpreter elsewhere."""
    system = sys.platform if system is None else system
    if system != "darwin":
        return sys.executable
    exe = shutil.which("mjpython")
    if exe is None:
        raise DaemonError(
            "no 'mjpython' launcher on PATH for the viewer daemon — install the sim "
            "extra (reachy-mini-bridge[sim])"
        )
    return exe


def _address_flags(host: str, port: int) -> list[str]:
    """The address every daemon binds to, forwarded by the launchers to upstream."""
    return ["--fastapi-host", host, "--fastapi-port", str(port)]


def _engine_flags(config: DaemonConfig) -> list[str]:
    """``--kinematics-engine <upstream name>`` for ``config.kinematics_engine``, on every
    recipe (specs/daemon/daemon.md "The launch command"): always explicit, so a spawned
    daemon runs the config's engine whatever upstream's default becomes. ``placo`` with
    no ``placo`` package importable is a ``DaemonError`` naming the extra, raised here
    before any spawn — the same shape as the missing-sim-extra error."""
    if config.kinematics_engine == "placo" and not _placo_available():
        raise DaemonError(
            "'daemon.kinematics_engine' is 'placo' but the placo package is not "
            "installed — install the placo extra (reachy-mini-bridge[placo])"
        )
    return [
        "--kinematics-engine",
        UPSTREAM_KINEMATICS_ENGINES[config.kinematics_engine],
    ]


def _preload_flag(config: DaemonConfig) -> str:
    # Always explicit: the daemon's own default is not to preload.
    return "--preload-datasets" if config.preload_datasets else "--no-preload-datasets"


def _display_flags(config: DaemonConfig) -> list[str]:
    """The launcher's viewer displays: ``--sim-display <name>`` per display enabled in
    ``daemon.sim_displays`` (the config guarantees the viewer for any of them)."""
    flags: list[str] = []
    for name in config.sim_displays.enabled():
        flags += ["--sim-display", name]
    return flags


def _audio_flags(config: DaemonConfig) -> list[str]:
    """The sim daemon launcher's audio devices (specs/daemon/sim_daemon.md "Audio
    devices"): a flag per device the config names, none for upstream's choice."""
    flags: list[str] = []
    if config.audio.input_device is not None:
        flags += ["--audio-input-device", config.audio.input_device]
    if config.audio.output_device is not None:
        flags += ["--audio-output-device", config.audio.output_device]
    if config.audio.discard_output:
        flags.append("--discard-audio-output")
    return flags


def _camera_flags(config: DaemonConfig) -> list[str]:
    """The sim daemon launcher's camera flags: none for the rendered eye camera."""
    camera = config.camera
    if camera.source != "webcam":
        return []
    flags = ["--camera", "webcam"]
    if camera.device is not None:
        flags += ["--webcam-device", str(camera.device)]
    return [*flags, "--webcam-hfov", f"{camera.hfov_deg:g}"]


def _scene_is_path(scene: str) -> bool:
    """A ``DaemonConfig.scene`` ending in ``.xml`` is a scene *file* the bridge's own
    launcher loads (specs/testing/sim_scene.md); anything else is an upstream scene name."""
    return scene.endswith(".xml")


# --- probes and process seams (patched by tests) -----------------------------------


def status_url(host: str, port: int) -> str:
    """The daemon's status endpoint at ``host:port`` (``GET /api/daemon/status``)."""
    return f"http://{host}:{port}/api/daemon/status"


class _StartFailed(NamedTuple):
    """A daemon whose status says its start failed: ``state`` ``"error"`` and no backend.
    ``error`` is the daemon's own reason (``None`` when it gives none)."""

    error: str | None


def _read_startup(host: str, port: int) -> bool | _StartFailed:
    """Where the daemon at ``host:port`` is in its start, from one status read: ``True``
    ready (a ``backend_status`` is set), ``_StartFailed`` when it reports its start failed
    (``state`` ``"error"`` with no backend — upstream's daemon stays up then, so the
    failure is final), ``False`` otherwise (not serving, booting, a body that is not a
    JSON object)."""
    try:
        with urllib.request.urlopen(
            status_url(host, port), timeout=_PROBE_TIMEOUT_S
        ) as response:
            status = json.load(response)
    except Exception:  # noqa: BLE001  (not serving, or not ready, yet)
        return False
    if not isinstance(status, dict):
        return False
    if status.get("backend_status") is not None:
        return True
    if status.get("state") == "error":
        error = status.get("error")
        return _StartFailed(str(error) if error else None)
    return False


def is_daemon_ready(host: str, port: int) -> bool:
    """True once the daemon's *backend* is up: ``GET /api/daemon/status`` answers with a
    ``backend_status`` that is set.

    Stronger than an open port: the daemon serves nothing until it has woken, and its
    status carries a ``backend_status`` only once the backend runs — a MuJoCo backend
    that failed to start (no GL context) leaves it ``None``. A plain HTTP read, with no
    side effect on the daemon: an SDK client built with ``media_backend="no_media"``
    (upstream 1.10 / 1.11) makes the daemon release and re-acquire its media, rebuilding
    its camera and audio pipelines (specs/daemon/daemon.md "Readiness means the backend is
    up"). Any failure ⇒ False.
    """
    return _read_startup(host, port) is True


def _port_open(host: str, port: int, timeout: float = 1.0) -> bool:
    sock = socket.socket()
    sock.settimeout(timeout)
    try:
        sock.connect((host, port))
        return True
    except OSError:
        return False
    finally:
        sock.close()


def _check_backend(backend: str) -> None:
    if backend not in DAEMON_BACKENDS:
        raise ValueError(
            f"daemon backend must be one of {DAEMON_BACKENDS}, got {backend!r}"
        )


def _placo_available() -> bool:
    return importlib.util.find_spec("placo") is not None


def _spawn(cmd: list[str], env: dict[str, str]) -> _Process:
    if sys.platform == "win32":
        # Windows has no sessions: a process group of its own keeps the console's Ctrl+C
        # away from the daemon, and makes it the target `_stop`'s CTRL_BREAK reaches.
        return subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            env=env,
            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP,
        )
    return subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        # One pipe for both, drained by `_ChildOutput` into the bridge's log: a daemon that
        # cannot open a camera or a port says so, and someone hears it.
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        env=env,
        # Own session => own process group (specs/daemon/daemon.md "The child runs in its own
        # session"): a terminal's Ctrl+C is a SIGINT to the whole foreground group, and a
        # daemon sharing it would die *with* the bridge instead of last — the bridge's
        # teardown would then run against a dead server (a warning per motion tick,
        # wobbler tracebacks, the robot left wherever it dropped). Detached, the daemon
        # sees no terminal signal; only `_stop` ends it, after the robot session closed.
        start_new_session=True,
    )


def _ready(host: str, port: int) -> bool | _StartFailed:
    return _read_startup(host, port)


def _sleep(seconds: float, cancel: threading.Event | None) -> None:
    """The pause between two readiness polls, cut short by ``cancel``."""
    if cancel is None:
        time.sleep(seconds)
    else:
        cancel.wait(seconds)


# --- the last-resort stop (specs/daemon/daemon.md "A start that cannot finish") ----------

# Every daemon spawned and not yet stopped. A teardown that never ran — a second Ctrl+C
# that cut the unwind short, a thread left behind — leaves its daemon here, and the exit
# hook below stops it before the interpreter is gone.
_live: set[_Process] = set()
_live_lock = threading.Lock()


def _track(proc: _Process) -> None:
    with _live_lock:
        _live.add(proc)


def _untrack(proc: _Process) -> None:
    with _live_lock:
        _live.discard(proc)


def _stop_left_behind() -> None:
    """Stop every daemon still running at interpreter exit: every request to exit sent
    first, so an interrupt during the waits that follow still leaves each daemon on its
    way down, then each waited for the grace and killed after it. Registered with
    ``atexit``."""
    with _live_lock:
        procs = list(_live)
        _live.clear()
    running = [proc for proc in procs if proc.poll() is None]
    if not running:
        return
    logger.warning(
        "stopping %d daemon(s) the bridge started and never stopped (pid %s)",
        len(running),
        ", ".join(str(proc.pid) for proc in running),
    )
    for proc in running:
        try:
            _ask_to_exit(proc)
        except OSError:
            pass  # gone meanwhile
    deadline = time.monotonic() + _TERMINATE_GRACE_S
    for proc in running:
        try:
            proc.wait(timeout=max(deadline - time.monotonic(), 0.0))
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


atexit.register(_stop_left_behind)


# --- the lifecycle ------------------------------------------------------------------


def start_daemon(
    config: DaemonConfig,
    *,
    host: str = "127.0.0.1",
    port: int = 8000,
    backend: str = "sim",
    env: Mapping[str, str] | None = None,
    cancel: threading.Event | None = None,
) -> DaemonHandle:
    """A ready daemon at ``host:port`` per ``config.spawn`` (``auto`` | ``always``), as a
    handle whose ``stop()`` ends what this call started.

    ``backend`` picks the launch recipe: ``sim`` (MuJoCo) or ``real`` (a USB-attached robot).
    ``env``: variables set in a spawned daemon's environment, over this process's
    (``scrubbed_env()``) — the testing harness turns upstream's usage reporting off this
    way; a borrowed daemon keeps its own.

    ``auto``: borrow a daemon already ready (or still booting) at the address, else
    spawn one and own it. ``always``: spawn and own; the port already open is an error.
    A spawned daemon that fails to become ready — it exits, it reports its start failed,
    the timeout passes, ``cancel`` is set from another thread — is stopped before the
    ``DaemonError`` propagates; a ``cancel`` set ends the wait within one poll.
    Synchronous (subprocess and socket work) — the bridge runs it, and the
    handle's ``stop()``, off the event loop; ``managed_daemon`` is the context-manager
    form over the pair.
    """
    if config.spawn not in ("auto", "always"):
        raise ValueError(
            f"start_daemon needs spawn 'auto' or 'always', got {config.spawn!r}"
        )
    _check_backend(backend)
    if _port_open(host, port):
        if config.spawn == "always":
            raise DaemonError(
                f"port {port} on {host} is already in use, and daemon.spawn is 'always'"
            )
        _wait_until_ready(
            host, port, config, backend, proc=None, cmd=None, cancel=cancel
        )
        return DaemonHandle(host=host, port=port, owned=False, pid=None)

    cmd = launch_command(config, backend=backend, host=host, port=port)
    proc = _spawn(cmd, {**scrubbed_env(), **(env or {})})
    _track(proc)
    output = _ChildOutput(proc.stdout)
    try:
        _wait_until_ready(
            host,
            port,
            config,
            backend,
            proc=proc,
            cmd=cmd,
            output=output,
            cancel=cancel,
        )
    except BaseException:
        try:
            _stop(proc)
        finally:
            output.stop()
        raise
    return DaemonHandle(
        host=host, port=port, owned=True, pid=proc.pid, _proc=proc, _output=output
    )


@contextmanager
def managed_daemon(
    config: DaemonConfig,
    *,
    host: str = "127.0.0.1",
    port: int = 8000,
    backend: str = "sim",
    env: Mapping[str, str] | None = None,
) -> Iterator[DaemonHandle]:
    """``start_daemon`` on entry, the handle's ``stop()`` on exit — on every exit path.
    The context-manager form of the pair, for the testing harness and any synchronous
    caller."""
    handle = start_daemon(config, host=host, port=port, backend=backend, env=env)
    try:
        yield handle
    finally:
        handle.stop()


def _wait_until_ready(
    host: str,
    port: int,
    config: DaemonConfig,
    backend: str,
    *,
    proc: _Process | None,
    cmd: list[str] | None,
    output: _ChildOutput | None = None,
    cancel: threading.Event | None = None,
) -> None:
    hint = _VIEWER_HINT if backend == "sim" and not config.headless else ""
    tail = output.tail if output is not None else str
    deadline = time.perf_counter() + config.startup_timeout
    what = (
        f"spawned {backend} daemon" if proc is not None else f"daemon at {host}:{port}"
    )
    while True:
        if cancel is not None and cancel.is_set():
            raise DaemonError(f"{what}: start cancelled before it was ready")
        if proc is not None and (code := proc.poll()) is not None:
            raise DaemonError(
                f"{backend} daemon exited during startup (exit {code}); command: "
                f"{' '.join(cmd or [])}{hint}{tail()}"
            )
        state = _ready(host, port)
        if isinstance(state, _StartFailed):
            reason = state.error or "no reason given"
            raise DaemonError(
                f"{what} reports its start failed: {reason}{_real_hint(backend)}"
            )
        if state:
            return
        if time.perf_counter() >= deadline:
            what = (
                f"spawned {backend} daemon did not become ready"
                if proc is not None
                else f"port {port} on {host} is open but no ready Reachy Mini daemon answers"
            )
            first = _FIRST_START_HINT if proc is not None else ""
            raise DaemonError(
                f"{what} within {config.startup_timeout:g}s{first}{hint}{tail()}"
            )
        _sleep(_POLL_INTERVAL_S, cancel)


def _real_hint(backend: str) -> str:
    """What to check when a hardware daemon reports a failed start: the robot itself."""
    if backend != "real":
        return ""
    return " — is the robot plugged in over USB and powered on, and no other daemon using it?"


def _stop(proc: _Process) -> None:
    _ask_to_exit(proc)
    try:
        proc.wait(timeout=_TERMINATE_GRACE_S)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
    # Only once it is gone: a stop cut short (an interrupt in the wait) leaves the daemon
    # to the exit hook.
    _untrack(proc)


def _ask_to_exit(proc: _Process) -> None:
    """The graceful half of the stop: ``SIGTERM`` on POSIX; on Windows, where
    ``terminate()`` is ``TerminateProcess`` and no shutdown runs, ``CTRL_BREAK_EVENT`` to
    the child's process group — uvicorn's ``SIGBREAK``, a shutdown like ``SIGTERM``'s. A
    bridge with no console to send it through falls back to ``terminate()``."""
    if sys.platform == "win32":
        try:
            proc.send_signal(signal.CTRL_BREAK_EVENT)
            return
        except OSError:
            pass
    proc.terminate()
