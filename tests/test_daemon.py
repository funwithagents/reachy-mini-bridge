"""Functional tests for the daemon lifecycle (specs/daemon/daemon.md) — no daemon, no mujoco.

`managed_daemon` resolves its process and probe seams (`_spawn`, `_ready`, `_sleep`,
`_port_open`, `_placo_available`) at call time, so these tests script them: a `_FakeProc` stands in for the
child process and a scripted readiness sequence drives the own-or-borrow decisions, the
readiness loop, the error paths, and the teardown.
"""

from __future__ import annotations

import http.server
import io
import itertools
import json
import logging
import os
import socket
import subprocess
import sys
import textwrap
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Self

import pytest

from reachy_mini_bridge import daemon
from reachy_mini_bridge.config import (
    UPSTREAM_KINEMATICS_ENGINES,
    DaemonConfig,
    SimAudioSettings,
    SimCameraSettings,
    SimDisplaySettings,
)
from reachy_mini_bridge.errors import DaemonError

_AUTO = DaemonConfig(spawn="auto")
# The real pause between polls, before a harness scripts it.
_REAL_SLEEP = daemon._sleep
_REAL_LAUNCHER = [sys.executable, "-m", "reachy_mini_bridge.real_daemon"]
# Every recipe ends with the address the daemon binds to (specs/daemon/daemon.md).
_ADDRESS = ["--fastapi-host", "127.0.0.1", "--fastapi-port", "8000"]
# The engine flag every recipe carries, at the default engine (specs/daemon/daemon.md).
_ENGINE = ["--kinematics-engine", "AnalyticalKinematics"]


# How `_stop` asks the child to exit before the grace: SIGTERM on POSIX, the CTRL_BREAK the
# child's process group receives on Windows (specs/daemon/daemon.md "Teardown").
_EXIT_REQUEST = "break" if sys.platform == "win32" else "terminate"


class _FakeProc:
    def __init__(
        self,
        polls: list[int | None] | None = None,
        hang: bool = False,
        output: bytes = b"",
    ):
        self.pid = 4242
        self._polls = iter(polls or [])
        self.hang = hang
        self.calls: list[str] = []
        self.stdout = io.BytesIO(output) if output else None

    def poll(self) -> int | None:
        return next(self._polls, None)

    def terminate(self) -> None:
        self.calls.append("terminate")

    def send_signal(self, sig: int) -> None:
        self.calls.append("break")

    def kill(self) -> None:
        self.calls.append("kill")

    def wait(self, timeout: float | None = None) -> int:
        self.calls.append("wait")
        if self.hang and timeout is not None:
            raise subprocess.TimeoutExpired(cmd="fake", timeout=timeout)
        return 0


class _Harness:
    """Installs scripted seams; records spawns and sleeps."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.spawned: list[tuple[list[str], dict[str, str]]] = []
        self.sleeps: list[float] = []
        self.proc = _FakeProc()
        self.ready: Iterator[bool | daemon._StartFailed] = iter([])
        self.port_open = False
        monkeypatch.setattr(daemon, "_spawn", self._spawn)
        monkeypatch.setattr(
            daemon, "_ready", lambda host, port: next(self.ready, False)
        )
        monkeypatch.setattr(
            daemon, "_sleep", lambda seconds, cancel: self.sleeps.append(seconds)
        )
        monkeypatch.setattr(daemon, "_port_open", lambda host, port: self.port_open)
        monkeypatch.setattr(
            daemon.shutil, "which", lambda name: f"/bin/{name}"
        )  # launchers present
        monkeypatch.setattr(daemon, "_placo_available", lambda: False)

    def _spawn(self, cmd: list[str], env: dict[str, str]) -> _FakeProc:
        self.spawned.append((cmd, env))
        return self.proc


@pytest.fixture
def harness(monkeypatch: pytest.MonkeyPatch) -> Iterator[_Harness]:
    yield _Harness(monkeypatch)
    # A test's scripted processes never outlive it in the exit hook's registry.
    with daemon._live_lock:
        daemon._live.clear()


# --- pure pieces -------------------------------------------------------------------


def test_launch_command_headless_and_viewer(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every sim daemon runs the bridge's sim daemon launcher (specs/daemon/sim_daemon.md) —
    this interpreter headless, the viewer interpreter for the viewer: mjpython on macOS,
    this interpreter elsewhere (specs/daemon/daemon.md "The launch command")."""
    monkeypatch.setattr(daemon.shutil, "which", lambda name: f"/bin/{name}")
    launcher = [sys.executable, "-m", "reachy_mini_bridge.sim_daemon"]
    # Preloading is the default and always explicit: the daemon's own default is off.
    assert daemon.launch_command(DaemonConfig()) == [
        *launcher,
        "--headless",
        "--preload-datasets",
        *_ENGINE,
        *_ADDRESS,
    ]
    assert daemon.launch_command(DaemonConfig(preload_datasets=False)) == [
        *launcher,
        "--headless",
        "--no-preload-datasets",
        *_ENGINE,
        *_ADDRESS,
    ]
    assert daemon.launch_command(DaemonConfig(scene="minimal")) == [
        *launcher,
        "--scene",
        "minimal",
        "--headless",
        "--preload-datasets",
        *_ENGINE,
        *_ADDRESS,
    ]
    viewer = DaemonConfig(headless=False, scene="minimal")
    assert daemon.launch_command(viewer, system="darwin") == [
        "/bin/mjpython",
        "-m",
        "reachy_mini_bridge.sim_daemon",
        "--scene",
        "minimal",
        "--preload-datasets",
        *_ENGINE,
        *_ADDRESS,
    ]
    assert daemon.launch_command(viewer, system="linux") == [
        *launcher,
        "--scene",
        "minimal",
        "--preload-datasets",
        *_ENGINE,
        *_ADDRESS,
    ]
    # Omitted, the platform is this one's.
    assert daemon.launch_command(viewer) == daemon.launch_command(
        viewer, system=sys.platform
    )


def test_launch_command_passes_the_webcam_camera_source(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """`daemon.camera` becomes the launcher's camera flags — none for the rendered eye
    camera, on the plain and the scene-file recipes alike."""
    monkeypatch.setattr(daemon.shutil, "which", lambda name: f"/bin/{name}")
    webcam = SimCameraSettings(source="webcam")
    assert daemon.launch_command(
        DaemonConfig(headless=False, camera=webcam), system="darwin"
    ) == [
        "/bin/mjpython",
        "-m",
        "reachy_mini_bridge.sim_daemon",
        "--preload-datasets",
        *_ENGINE,
        "--camera",
        "webcam",
        "--webcam-hfov",
        "70",
        *_ADDRESS,
    ]
    chosen = SimCameraSettings(source="webcam", device=1, hfov_deg=62.5)
    assert daemon.launch_command(DaemonConfig(camera=chosen))[-13:-4] == [
        "--preload-datasets",
        *_ENGINE,
        "--camera",
        "webcam",
        "--webcam-device",
        "1",
        "--webcam-hfov",
        "62.5",
    ]
    scene = str(tmp_path / "scene.xml")
    assert daemon.launch_command(DaemonConfig(scene=scene, camera=webcam))[-11:-4] == [
        "--preload-datasets",
        *_ENGINE,
        "--camera",
        "webcam",
        "--webcam-hfov",
        "70",
    ]
    # device and field of view play no part for the rendered camera
    rendered = SimCameraSettings(source="sim", device=1, hfov_deg=62.5)
    assert "--camera" not in daemon.launch_command(DaemonConfig(camera=rendered))


def test_launch_command_passes_the_named_audio_devices(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """`daemon.audio` becomes the launcher's audio flags, after the camera's — a flag per
    named device, none for upstream's choice — on the plain and the scene-file recipes."""
    monkeypatch.setattr(daemon.shutil, "which", lambda name: f"/bin/{name}")
    named = SimAudioSettings(input_device="BlackHole 2ch", output_device="Null Output")
    webcam = SimCameraSettings(source="webcam")
    cmd = daemon.launch_command(DaemonConfig(audio=named, camera=webcam))
    camera_at = cmd.index("--camera")
    assert cmd[camera_at:-4] == [
        "--camera",
        "webcam",
        "--webcam-hfov",
        "70",
        "--audio-input-device",
        "BlackHole 2ch",
        "--audio-output-device",
        "Null Output",
    ]
    scene = str(tmp_path / "scene.xml")
    output_only = SimAudioSettings(output_device="Null Output")
    assert daemon.launch_command(DaemonConfig(scene=scene, audio=output_only))[
        -6:-4
    ] == ["--audio-output-device", "Null Output"]
    assert not any("--audio" in arg for arg in daemon.launch_command(DaemonConfig()))
    # A sim knob: the hardware recipe takes none of it.
    real = daemon.launch_command(DaemonConfig(audio=named), backend="real")
    assert not any("--audio" in arg for arg in real)


def test_a_daemon_on_other_audio_devices_than_the_config_names_is_a_difference() -> (
    None
):
    """A named device the daemon does not open is a contradiction; a config that names
    none has no opinion."""
    info = daemon.DaemonInfo.from_report(
        {
            "launcher": "sim",
            "camera": {"source": "sim", "hfov_deg": None},
            "audio": {"input_device": "BlackHole 2ch", "output_device": None},
            "scene": "empty",
            "headless": True,
            "preload_datasets": True,
            "sim_displays": [],
        },
        None,
    )
    assert info.audio == SimAudioSettings(input_device="BlackHole 2ch")
    assert daemon.daemon_differences(info, DaemonConfig()) == []
    wanted = DaemonConfig(
        audio=SimAudioSettings(input_device="BlackHole 2ch", output_device="Null")
    )
    assert daemon.daemon_differences(info, wanted) == [
        "audio output is the default, the config says Null"
    ]


def test_launch_command_discards_the_audio_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`daemon.audio.discard_output` becomes `--discard-audio-output` beside the named
    microphone; the hardware recipe takes none of it."""
    monkeypatch.setattr(daemon.shutil, "which", lambda name: f"/bin/{name}")
    discard = SimAudioSettings(input_device="CABLE Output", discard_output=True)
    cmd = daemon.launch_command(DaemonConfig(audio=discard))
    at = cmd.index("--audio-input-device")
    assert cmd[at : at + 3] == [
        "--audio-input-device",
        "CABLE Output",
        "--discard-audio-output",
    ]
    assert "--audio-output-device" not in cmd
    assert "--discard-audio-output" not in daemon.launch_command(DaemonConfig())
    real = daemon.launch_command(DaemonConfig(audio=discard), backend="real")
    assert "--discard-audio-output" not in real


def _sim_report(audio: dict[str, object]) -> daemon.DaemonInfo:
    return daemon.DaemonInfo.from_report(
        {
            "launcher": "sim",
            "camera": {"source": "sim", "hfov_deg": None},
            "audio": audio,
            "scene": "empty",
            "headless": True,
            "preload_datasets": True,
            "sim_displays": [],
        },
        None,
    )


def test_a_daemon_that_discards_or_not_against_the_config_is_a_difference() -> None:
    """The report says whether the daemon discards its output (an older launcher's report,
    without the key, did not); a config that discards and a daemon that plays — or the
    other way round with a named speaker — contradict each other."""
    discarding = _sim_report(
        {"input_device": None, "output_device": None, "discard_output": True}
    )
    assert discarding.audio == SimAudioSettings(discard_output=True)
    older = _sim_report({"input_device": None, "output_device": "Null"})
    assert older.audio == SimAudioSettings(output_device="Null")
    wants_discard = DaemonConfig(audio=SimAudioSettings(discard_output=True))
    wants_null = DaemonConfig(audio=SimAudioSettings(output_device="Null"))
    assert daemon.daemon_differences(discarding, wants_discard) == []
    assert daemon.daemon_differences(discarding, DaemonConfig()) == []  # no opinion
    assert daemon.daemon_differences(older, wants_discard) == [
        "audio output is Null, the config says discarded"
    ]
    assert daemon.daemon_differences(discarding, wants_null) == [
        "audio output is discarded, the config says Null"
    ]
    default = _sim_report({"input_device": None, "output_device": None})
    assert daemon.daemon_differences(default, wants_discard) == [
        "audio output is the default, the config says discarded"
    ]


def test_launch_command_turns_on_the_viewer_displays(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """`daemon.sim_displays` becomes one `--sim-display <name>` per display that is on,
    after the camera flags, on every sim recipe; nothing when every display is off."""
    monkeypatch.setattr(daemon.shutil, "which", lambda name: f"/bin/{name}")
    overlay = SimDisplaySettings(camera_overlay=True)
    assert daemon.launch_command(
        DaemonConfig(headless=False, sim_displays=overlay), system="darwin"
    ) == [
        "/bin/mjpython",
        "-m",
        "reachy_mini_bridge.sim_daemon",
        "--preload-datasets",
        *_ENGINE,
        "--sim-display",
        "camera_overlay",
        *_ADDRESS,
    ]
    webcam = SimCameraSettings(source="webcam")
    assert daemon.launch_command(
        DaemonConfig(headless=False, camera=webcam, sim_displays=overlay)
    )[-10:-4] == [
        "--camera",
        "webcam",
        "--webcam-hfov",
        "70",
        "--sim-display",
        "camera_overlay",
    ]
    scene = str(tmp_path / "scene.xml")
    assert daemon.launch_command(
        DaemonConfig(headless=False, scene=scene, sim_displays=overlay)
    )[-9:-4] == ["--preload-datasets", *_ENGINE, "--sim-display", "camera_overlay"]
    assert "--sim-display" not in daemon.launch_command(DaemonConfig(headless=False))
    # Every display that is on, in SIM_DISPLAYS order.
    views = SimDisplaySettings(face_markers=True, robot_gaze=True)
    assert daemon.launch_command(DaemonConfig(headless=False, sim_displays=views))[
        -8:-4
    ] == ["--sim-display", "robot_gaze", "--sim-display", "face_markers"]


def test_launch_command_runs_a_scene_file_through_the_bridge_launcher(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A `scene` ending in `.xml` is a scene *file* (specs/testing/sim_scene.md): the test scene's
    launcher module runs the sim daemon on it — under mjpython for the viewer, this
    interpreter headless — with the path made absolute."""
    monkeypatch.setattr(daemon.shutil, "which", lambda name: f"/bin/{name}")
    monkeypatch.chdir(tmp_path)
    scene = tmp_path / "scene.xml"
    assert daemon.launch_command(DaemonConfig(scene="scene.xml")) == [
        sys.executable,
        "-m",
        "reachy_mini_bridge.testing.sim_scene",
        "--scene-path",
        str(scene),
        "--headless",
        "--preload-datasets",
        *_ENGINE,
        *_ADDRESS,
    ]
    assert daemon.launch_command(
        DaemonConfig(headless=False, scene=str(scene), preload_datasets=False),
        system="darwin",
    ) == [
        "/bin/mjpython",
        "-m",
        "reachy_mini_bridge.testing.sim_scene",
        "--scene-path",
        str(scene),
        "--no-preload-datasets",
        *_ENGINE,
        *_ADDRESS,
    ]


@pytest.mark.parametrize("scene", [None, "/tmp/scene.xml"])
def test_launch_command_requires_the_launcher(
    monkeypatch: pytest.MonkeyPatch, scene: str | None
) -> None:
    """The sim extra (which ships `reachy-mini-daemon` and MuJoCo) is required for every
    sim recipe, a scene file's included; the viewer also needs `mjpython` — on macOS,
    where alone the passive viewer runs under it."""
    monkeypatch.setattr(daemon.shutil, "which", lambda name: None)
    with pytest.raises(DaemonError, match=r"reachy-mini-bridge\[sim\]"):
        daemon.launch_command(DaemonConfig(scene=scene))
    with pytest.raises(DaemonError, match=r"reachy-mini-bridge\[sim\]"):
        daemon.launch_command(DaemonConfig(headless=False, scene=scene))
    monkeypatch.setattr(
        daemon.shutil, "which", lambda name: "/bin/x" if name != "mjpython" else None
    )
    viewer = DaemonConfig(headless=False, scene=scene)
    with pytest.raises(DaemonError, match="mjpython"):
        daemon.launch_command(viewer, system="darwin")
    assert daemon.launch_command(viewer, system="linux")[0] == sys.executable


@pytest.mark.parametrize(
    ("config", "flags"),
    [
        # the sim-only knobs (headless, scene — a scene file too — camera) play no part
        (
            DaemonConfig(
                headless=False,
                scene="scene.xml",
                camera=SimCameraSettings(source="webcam"),
            ),
            ["--preload-datasets", *_ENGINE],
        ),
        (DaemonConfig(preload_datasets=False), ["--no-preload-datasets", *_ENGINE]),
        (
            DaemonConfig(kinematics_engine="placo"),
            ["--preload-datasets", "--kinematics-engine", "Placo"],
        ),
    ],
)
def test_launch_command_real_robot(
    monkeypatch: pytest.MonkeyPatch,
    config: DaemonConfig,
    flags: list[str],
) -> None:
    """The bridge's real daemon launcher in this interpreter, no --sim, the engine the
    config names. `reachy_mini` is a base dependency, so nothing on PATH is required (the
    sim recipes still need the extra)."""
    monkeypatch.setattr(daemon.shutil, "which", lambda name: None)
    monkeypatch.setattr(daemon, "_placo_available", lambda: True)
    assert daemon.launch_command(config, backend="real") == [
        *_REAL_LAUNCHER,
        *flags,
        *_ADDRESS,
    ]


@pytest.mark.parametrize("engine", ["analytical", "placo"])
def test_launch_command_passes_the_configured_engine_on_every_recipe(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, engine: str
) -> None:
    """`daemon.kinematics_engine` becomes `--kinematics-engine <upstream name>` right after
    the preload flag on every recipe — headless, viewer, scene file and real alike,
    since the MuJoCo backend solves through the same engine as the hardware one — and
    never follows from what is installed (specs/daemon/daemon.md "The launch command")."""
    monkeypatch.setattr(daemon.shutil, "which", lambda name: f"/bin/{name}")
    monkeypatch.setattr(daemon, "_placo_available", lambda: True)
    expected = [
        "--preload-datasets",
        "--kinematics-engine",
        UPSTREAM_KINEMATICS_ENGINES[engine],
    ]
    scene = str(tmp_path / "scene.xml")
    recipes = [
        daemon.launch_command(DaemonConfig(kinematics_engine=engine)),
        daemon.launch_command(
            DaemonConfig(headless=False, kinematics_engine=engine), system="linux"
        ),
        daemon.launch_command(DaemonConfig(scene=scene, kinematics_engine=engine)),
        daemon.launch_command(DaemonConfig(kinematics_engine=engine), backend="real"),
    ]
    for cmd in recipes:
        assert cmd[-7:-4] == expected, cmd
    # The install decides nothing: placo importable or not, the default stays analytical.
    monkeypatch.setattr(daemon, "_placo_available", lambda: False)
    assert daemon.launch_command(DaemonConfig(), backend="real")[-7:-4] == [
        "--preload-datasets",
        *_ENGINE,
    ]


@pytest.mark.parametrize("backend", ["sim", "real"])
def test_launch_command_placo_needs_the_placo_package(
    monkeypatch: pytest.MonkeyPatch, backend: str
) -> None:
    """`placo` with no `placo` package importable is a `DaemonError` naming the extra,
    before anything is spawned (specs/daemon/daemon.md) — the same shape as the missing
    sim extra; `analytical` needs nothing beyond base reachy-mini."""
    monkeypatch.setattr(daemon.shutil, "which", lambda name: f"/bin/{name}")
    monkeypatch.setattr(daemon, "_placo_available", lambda: False)
    with pytest.raises(DaemonError, match=r"reachy-mini-bridge\[placo\]"):
        daemon.launch_command(DaemonConfig(kinematics_engine="placo"), backend=backend)
    daemon.launch_command(DaemonConfig(kinematics_engine="analytical"), backend=backend)


def test_launch_command_binds_the_daemon_to_the_address_it_is_given(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The address flags carry the caller's host and port on every recipe, so a daemon
    spawned for port 8010 listens on 8010 — not upstream's default 8000, where the
    readiness poll on 8010 would never find it (specs/daemon/daemon.md)."""
    monkeypatch.setattr(daemon.shutil, "which", lambda name: f"/bin/{name}")
    monkeypatch.setattr(daemon, "_placo_available", lambda: False)
    address = ["--fastapi-host", "0.0.0.0", "--fastapi-port", "8010"]
    assert daemon.launch_command(DaemonConfig(), host="0.0.0.0", port=8010)[-4:] == (
        address
    )
    assert (
        daemon.launch_command(
            DaemonConfig(
                headless=False, sim_displays=SimDisplaySettings(robot_gaze=True)
            ),
            host="0.0.0.0",
            port=8010,
        )[-4:]
        == address
    )
    assert daemon.launch_command(
        DaemonConfig(), backend="real", host="0.0.0.0", port=8010
    ) == [*_REAL_LAUNCHER, "--preload-datasets", *_ENGINE, *address]


def test_launch_command_rejects_an_unknown_backend() -> None:
    with pytest.raises(ValueError, match="fake"):
        daemon.launch_command(DaemonConfig(), backend="fake")


def test_scrubbed_env_drops_the_gstreamer_bundle_vars() -> None:
    base = {name: "x:x" for name in daemon._GST_BUNDLE_ENV}
    base["PATH"] = "/usr/bin"
    base["HOME"] = "/home/me"
    env = daemon.scrubbed_env(base)
    assert env == {"PATH": "/usr/bin", "HOME": "/home/me"}
    assert base["GST_REGISTRY_1_0"] == "x:x"  # input untouched


def test_scrubbed_env_defaults_to_the_process_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GST_PLUGIN_PATH_1_0", "doubled:doubled")
    monkeypatch.setenv("RMB_KEEP_ME", "1")
    env = daemon.scrubbed_env()
    assert "GST_PLUGIN_PATH_1_0" not in env
    assert env["RMB_KEEP_ME"] == "1"


# --- the real spawn seam (specs/daemon/daemon.md "The child runs in its own session") -------

_SLEEPER = [sys.executable, "-c", "import time; time.sleep(30)"]


# --- the readiness probe -----------------------------------------------------------


class _StatusServer:
    """A daemon's `GET /api/daemon/status` stand-in: one scripted response."""

    def __init__(self, body: bytes, code: int = 200) -> None:
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                outer.paths.append(self.path)
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format: str, *args: Any) -> None:
                pass

        self.paths: list[str] = []
        self._server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
        self.port = self._server.server_address[1]
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    def __enter__(self) -> Self:
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._server.shutdown()
        self._server.server_close()


def _status(
    backend_status: object, state: str = "running", error: str | None = None
) -> bytes:
    return json.dumps(
        {
            "type": "daemon_status",
            "state": state,
            "error": error,
            "backend_status": backend_status,
        }
    ).encode()


# What upstream's hardware daemon answers when no robot is plugged in: it stays up, its
# start failed for good.
_NO_SERIAL_PORT = (
    "No Reachy Mini serial port found. Check USB connection and permissions. Or "
    "directly specify the serial port using --serialport."
)


def test_is_daemon_ready_reads_the_status_endpoint_without_touching_media() -> None:
    """Ready means the status carries a backend: the probe is one plain GET (an SDK client
    built with `no_media` would make the daemon rebuild its whole media pipeline)."""
    with _StatusServer(_status({"motor_control_mode": "enabled"})) as server:
        assert daemon.is_daemon_ready("127.0.0.1", server.port) is True
        assert server.paths == ["/api/daemon/status"]
    with _StatusServer(_status(None)) as server:
        assert daemon.is_daemon_ready("127.0.0.1", server.port) is False


@pytest.mark.parametrize(
    ("body", "code"),
    [(b"not json", 200), (b'"a string"', 200), (b'{"detail": "no"}', 404)],
)
def test_is_daemon_ready_reads_anything_else_as_not_ready(
    body: bytes, code: int
) -> None:
    with _StatusServer(body, code) as server:
        assert daemon.is_daemon_ready("127.0.0.1", server.port) is False


def test_the_probe_reads_a_daemon_whose_start_failed() -> None:
    """A daemon that stays up after its start failed — `state` `error`, no backend — reads
    as a failed start with its own reason; an error state with a backend (a wake-up that
    failed on a running backend) is still ready."""
    with _StatusServer(_status(None, "error", _NO_SERIAL_PORT)) as server:
        assert daemon._read_startup("127.0.0.1", server.port) == daemon._StartFailed(
            _NO_SERIAL_PORT
        )
        assert daemon.is_daemon_ready("127.0.0.1", server.port) is False
    with _StatusServer(_status({"error": "wake up"}, "error", "wake up")) as server:
        assert daemon._read_startup("127.0.0.1", server.port) is True
    with _StatusServer(_status(None, "starting")) as server:
        assert daemon._read_startup("127.0.0.1", server.port) is False


def test_is_daemon_ready_is_false_on_a_closed_port() -> None:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    assert daemon.is_daemon_ready("127.0.0.1", port) is False


# --- the spawn seam ------------------------------------------------------------------


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX sessions / process groups")
def test_spawn_puts_the_child_in_its_own_session() -> None:
    proc = daemon._spawn(_SLEEPER, daemon.scrubbed_env())
    try:
        assert os.getsid(proc.pid) != os.getsid(0)
        assert os.getpgid(proc.pid) != os.getpgid(0)
    finally:
        proc.terminate()
        proc.wait()


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX sessions / process groups")
def test_terminal_sigint_does_not_reach_the_child() -> None:
    """The bug itself: a terminal's Ctrl+C is a SIGINT to the whole foreground process
    group. The harness below plays the bridge process: it spawns a child through the
    real seam, then interrupts its own process group as a terminal would — the child
    must survive it (only `_stop` ends a daemon, after the robot session closed)."""
    harness = textwrap.dedent(
        f"""
        import os, signal, sys, time
        from reachy_mini_bridge import daemon
        # A handler, not SIG_IGN: an ignored disposition is inherited across exec,
        # which would shield the child whatever the seam does.
        signal.signal(signal.SIGINT, lambda *_: None)
        child = daemon._spawn({_SLEEPER!r}, daemon.scrubbed_env())
        time.sleep(0.2)
        os.killpg(os.getpgrp(), signal.SIGINT)  # what the terminal does on Ctrl+C
        time.sleep(0.5)
        print(child.poll())
        child.terminate()
        child.wait()
        """
    )
    # In its own session, so the killpg cannot reach this pytest process.
    result = subprocess.run(
        [sys.executable, "-c", harness],
        capture_output=True,
        text=True,
        timeout=60,
        start_new_session=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "None", (
        f"the child died of the group SIGINT (poll={result.stdout.strip()})"
    )


def test_stop_lets_the_child_shut_down_gracefully() -> None:
    """`_stop` asks before it kills, on every platform: the spawned child receives the
    signal uvicorn shuts down on — SIGTERM on POSIX, SIGBREAK (the CTRL_BREAK sent to its
    process group) on Windows, where `terminate()` would end it with no shutdown at all —
    and runs its handler. A real daemon spends that grace putting the robot to sleep."""
    child = textwrap.dedent(
        """
        import os, signal, sys, time
        def shut_down(*_):
            # os.write, not print: the signal can land while print("ready") still holds
            # stdout's buffer, and a print from the handler would re-enter it
            os.write(1, b"graceful\\n")
            sys.exit(0)
        signal.signal(getattr(signal, "SIGBREAK", signal.SIGTERM), shut_down)
        print("ready", flush=True)
        while True:
            time.sleep(0.05)
        """
    )
    proc = daemon._spawn([sys.executable, "-c", child], daemon.scrubbed_env())
    assert proc.stdout is not None
    assert proc.stdout.readline().strip() == b"ready"
    daemon._stop(proc)
    assert proc.stdout.read().split() == [b"graceful"]
    assert proc.wait() == 0


# --- own it or borrow it -----------------------------------------------------------


def test_auto_borrows_a_ready_daemon(harness: _Harness) -> None:
    harness.port_open = True
    harness.ready = iter([True])
    with daemon.managed_daemon(_AUTO, host="127.0.0.1", port=8000) as handle:
        assert handle == daemon.DaemonHandle("127.0.0.1", 8000, owned=False, pid=None)
    assert harness.spawned == []
    assert harness.proc.calls == []  # nothing to stop


def test_auto_waits_for_a_booting_daemon(harness: _Harness) -> None:
    harness.port_open = True
    harness.ready = iter([False, False, True])
    with daemon.managed_daemon(_AUTO) as handle:
        assert handle.owned is False
    assert harness.spawned == []
    assert harness.sleeps == [daemon._POLL_INTERVAL_S] * 2


def test_auto_spawns_when_the_port_is_free(harness: _Harness) -> None:
    harness.ready = iter([False, True])
    with daemon.managed_daemon(DaemonConfig(spawn="auto", scene="minimal")) as handle:
        assert handle == daemon.DaemonHandle("127.0.0.1", 8000, owned=True, pid=4242)
        assert harness.proc.calls == []  # still running inside the block
    (cmd, env), *_ = harness.spawned
    assert cmd[1:3] == ["-m", "reachy_mini_bridge.sim_daemon"] and "--scene" in cmd
    assert cmd[-4:] == _ADDRESS  # bound to the address the handle reports
    assert not any(k in env for k in daemon._GST_BUNDLE_ENV)
    assert harness.proc.calls == [_EXIT_REQUEST, "wait"]


def test_auto_spawns_the_real_recipe_for_a_real_backend(harness: _Harness) -> None:
    harness.ready = iter([False, True])
    with daemon.managed_daemon(_AUTO, backend="real") as handle:
        assert handle.owned is True
    (cmd, env), *_ = harness.spawned
    assert cmd == [*_REAL_LAUNCHER, "--preload-datasets", *_ENGINE, *_ADDRESS]
    assert not any(k in env for k in daemon._GST_BUNDLE_ENV)
    assert harness.proc.calls == [_EXIT_REQUEST, "wait"]


def test_spawn_sets_the_callers_variables_over_this_process_environment(
    harness: _Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`env` reaches the spawned daemon over this process's environment — how the testing
    harness turns upstream's usage reporting off (specs/daemon/daemon.md "The
    lifecycle") — and a spawn without it inherits this process's value unchanged."""
    monkeypatch.setenv("REACHY_MINI_TELEMETRY", "1")
    harness.ready = iter([False, True, False, True])
    with daemon.managed_daemon(_AUTO, env={"REACHY_MINI_TELEMETRY": "0"}):
        pass
    with daemon.managed_daemon(_AUTO):
        pass
    (_, with_env), (_, without) = harness.spawned
    assert with_env["REACHY_MINI_TELEMETRY"] == "0"
    assert without["REACHY_MINI_TELEMETRY"] == "1"
    assert with_env["PATH"] == without["PATH"]  # the rest of the environment is kept


def test_real_startup_errors_name_the_real_daemon(harness: _Harness) -> None:
    harness.proc = _FakeProc(polls=[1])
    with (
        pytest.raises(
            DaemonError, match=r"^real daemon exited during startup \(exit 1\)"
        ),
        daemon.managed_daemon(
            DaemonConfig(spawn="auto", headless=False), backend="real"
        ),
    ):
        pass
    clock = iter([0.0, 5.0])
    harness.proc = _FakeProc()
    with (
        pytest.MonkeyPatch.context() as mp,
        pytest.raises(
            DaemonError, match="spawned real daemon did not become ready"
        ) as excinfo,
    ):
        mp.setattr(daemon.time, "perf_counter", lambda: next(clock))
        with daemon.managed_daemon(
            DaemonConfig(spawn="auto", headless=False, startup_timeout=1.0),
            backend="real",
        ):
            pass
    assert "GUI session" not in str(excinfo.value)  # the viewer hint is sim-only


def test_always_spawns_on_a_free_port_and_errors_on_a_busy_one(
    harness: _Harness,
) -> None:
    harness.ready = iter([True])
    with daemon.managed_daemon(DaemonConfig(spawn="always")) as handle:
        assert handle.owned is True
    assert len(harness.spawned) == 1

    harness.port_open = True
    with (
        pytest.raises(DaemonError, match="already in use"),
        daemon.managed_daemon(DaemonConfig(spawn="always")),
    ):
        pass
    assert len(harness.spawned) == 1  # no second spawn


def test_never_is_not_a_managed_mode(harness: _Harness) -> None:
    with (
        pytest.raises(ValueError, match="never"),
        daemon.managed_daemon(DaemonConfig()),
    ):
        pass


# --- the child's output ---------------------------------------------------------------


def test_the_daemons_own_log_lines_reach_the_bridges_log(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A problem inside the daemon (this is the real line a webcam that cannot open
    produces) surfaces at its own level; ordinary chatter stays at DEBUG."""
    output = (
        b"reachy_mini.daemon.daemon - INFO - Daemon version: 1.10.0\n"
        b"__main__ - ERROR - webcam relay (the default camera): Internal data stream "
        b"error.; retrying every 5 s\n"
        b"uvicorn.error - WARNING - something to know about\n"
        b"a line in no particular format\n"
    )
    with caplog.at_level(logging.DEBUG, logger="reachy_mini_bridge.daemon.child"):
        child = daemon._ChildOutput(io.BytesIO(output))
        child.stop()  # joins the reader: every line is through by here
    levels = [(r.levelno, r.getMessage()) for r in caplog.records]
    assert [level for level, _ in levels] == [
        logging.DEBUG,  # the daemon's own INFO is chatter to the bridge
        logging.ERROR,
        logging.WARNING,
        logging.DEBUG,  # a line in no recognised format
    ]
    assert "webcam relay" in levels[1][1]
    assert levels[2][1] == "uvicorn.error - WARNING - something to know about"
    assert "Daemon version" in levels[0][1]


def test_a_failed_launch_carries_the_daemons_own_words(harness: _Harness) -> None:
    """The `DaemonError` of a daemon that exits during startup quotes what it printed,
    so the reason is in the error rather than in a stream nobody kept."""
    harness.proc = _FakeProc(
        polls=[None, 1],
        output=b"reachy_mini.daemon.daemon - ERROR - Address already in use\n",
    )
    harness.ready = iter([False, False])
    with (
        pytest.raises(DaemonError) as excinfo,
        daemon.managed_daemon(_AUTO, backend="sim"),
    ):
        pass  # pragma: no cover - never reached
    message = str(excinfo.value)
    assert "exited during startup (exit 1)" in message
    assert "Address already in use" in message


# --- failure paths -----------------------------------------------------------------


def test_spawn_exit_during_startup_raises_with_exit_code(harness: _Harness) -> None:
    harness.proc = _FakeProc(polls=[None, 139])
    harness.ready = iter([False, False])
    with (
        pytest.raises(DaemonError, match=r"exit 139.*reachy_mini_bridge.sim_daemon"),
        daemon.managed_daemon(_AUTO),
    ):
        pass
    assert harness.proc.calls == [_EXIT_REQUEST, "wait"]


def test_spawn_timeout_stops_the_child(harness: _Harness) -> None:
    clock = iter([0.0, 0.0, 0.5, 1.0, 1.5])
    with (
        pytest.MonkeyPatch.context() as mp,
        pytest.raises(DaemonError, match="did not become ready"),
    ):
        mp.setattr(daemon.time, "perf_counter", lambda: next(clock))
        with daemon.managed_daemon(DaemonConfig(spawn="auto", startup_timeout=1.0)):
            pass
    assert harness.proc.calls == [_EXIT_REQUEST, "wait"]


def test_viewer_timeout_names_a_first_start_then_the_gui_session(
    harness: _Harness,
) -> None:
    clock = iter([0.0, 5.0])
    with (
        pytest.MonkeyPatch.context() as mp,
        pytest.raises(DaemonError, match="GUI session") as excinfo,
    ):
        mp.setattr(daemon.time, "perf_counter", lambda: next(clock))
        with daemon.managed_daemon(
            DaemonConfig(spawn="auto", headless=False, startup_timeout=1.0)
        ):
            pass
    message = str(excinfo.value)
    first = message.index("first start after an install")
    assert first < message.index("GUI session")
    assert "startup_timeout" in message[first:]


def test_the_default_startup_timeout_outlasts_a_first_start() -> None:
    assert DaemonConfig().startup_timeout == 120.0
    assert DaemonConfig.from_dict({}).startup_timeout == 120.0


def test_booting_daemon_timeout_names_the_port(harness: _Harness) -> None:
    harness.port_open = True
    clock = iter([0.0, 5.0])
    with (
        pytest.MonkeyPatch.context() as mp,
        pytest.raises(DaemonError, match="port 8000") as excinfo,
    ):
        mp.setattr(daemon.time, "perf_counter", lambda: next(clock))
        with daemon.managed_daemon(DaemonConfig(spawn="auto", startup_timeout=1.0)):
            pass
    assert harness.spawned == []
    assert "first start" not in str(excinfo.value)  # nothing was spawned


def test_teardown_kills_after_terminate_timeout(harness: _Harness) -> None:
    harness.proc = _FakeProc(hang=True)
    harness.ready = iter([True])
    with daemon.managed_daemon(_AUTO):
        pass
    assert harness.proc.calls == [_EXIT_REQUEST, "wait", "kill", "wait"]


def test_teardown_runs_when_the_body_raises(harness: _Harness) -> None:
    harness.ready = iter([True])
    with pytest.raises(RuntimeError, match="body"), daemon.managed_daemon(_AUTO):
        raise RuntimeError("body")
    assert harness.proc.calls == [_EXIT_REQUEST, "wait"]


# --- the pair under managed_daemon ---------------------------------------------------


def test_start_daemon_returns_an_owned_handle_whose_stop_ends_the_child(
    harness: _Harness,
) -> None:
    harness.ready = iter([False, True])
    handle = daemon.start_daemon(_AUTO)
    assert handle == daemon.DaemonHandle("127.0.0.1", 8000, owned=True, pid=4242)
    assert harness.proc.calls == []  # running until stopped
    handle.stop()
    assert harness.proc.calls == [_EXIT_REQUEST, "wait"]
    handle.stop()  # a second stop is a no-op
    assert harness.proc.calls == [_EXIT_REQUEST, "wait"]


# --- a start that cannot finish (specs/daemon/daemon.md "A start that cannot finish") --


def test_a_spawned_daemon_that_reports_a_failed_start_ends_the_wait_at_once(
    harness: _Harness,
) -> None:
    """A hardware daemon with no robot stays up and reports its start failed: the start
    raises at once with the daemon's reason and what to check, rather than polling for
    `startup_timeout`, and stops the daemon it spawned."""
    harness.ready = iter([False, daemon._StartFailed(_NO_SERIAL_PORT)])
    with (
        pytest.raises(DaemonError) as excinfo,
        daemon.managed_daemon(_AUTO, backend="real"),
    ):
        pass  # pragma: no cover - never reached
    message = str(excinfo.value)
    assert message.startswith("spawned real daemon reports its start failed: No Reachy")
    assert "plugged in over USB" in message
    assert harness.sleeps == [daemon._POLL_INTERVAL_S]  # one poll, not the timeout
    assert harness.proc.calls == [_EXIT_REQUEST, "wait"]


def test_a_borrowed_daemon_whose_start_failed_is_an_error_and_left_running(
    harness: _Harness,
) -> None:
    harness.port_open = True
    harness.ready = iter([daemon._StartFailed(None)])
    with (
        pytest.raises(
            DaemonError, match=r"daemon at 127.0.0.1:8000 reports its start "
        ),
        daemon.managed_daemon(_AUTO),
    ):
        pass  # pragma: no cover - never reached
    assert harness.spawned == []
    assert harness.sleeps == []


def test_a_cancel_set_from_another_thread_ends_the_start_within_a_poll(
    harness: _Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The bridge's cancel of `connect()` sets `cancel`: the readiness wait — here a daemon
    that would never be ready within its 60 s — ends within the pause it is in, the
    spawned daemon is stopped, and the start raises."""
    monkeypatch.setattr(daemon, "_sleep", _REAL_SLEEP)
    harness.ready = itertools.repeat(False)
    cancel = threading.Event()
    threading.Timer(0.2, cancel.set).start()
    t0 = time.perf_counter()
    with pytest.raises(DaemonError, match="start cancelled"):
        daemon.start_daemon(
            DaemonConfig(spawn="auto", startup_timeout=60.0), cancel=cancel
        )
    assert time.perf_counter() - t0 < daemon._POLL_INTERVAL_S
    assert harness.proc.calls == [_EXIT_REQUEST, "wait"]


class _InterruptedWait(_FakeProc):
    """A daemon whose stop is cut short: the first wait is interrupted (a second Ctrl+C)."""

    def wait(self, timeout: float | None = None) -> int:
        if "wait" not in self.calls:
            self.calls.append("wait")
            raise KeyboardInterrupt
        return super().wait(timeout)


def test_the_exit_hook_stops_a_daemon_whose_stop_was_cut_short(
    harness: _Harness,
) -> None:
    harness.proc = _InterruptedWait()
    harness.ready = iter([True])
    handle = daemon.start_daemon(_AUTO)
    with pytest.raises(KeyboardInterrupt):
        handle.stop()
    daemon._stop_left_behind()  # what the interpreter runs at exit
    assert harness.proc.calls == [_EXIT_REQUEST, "wait", _EXIT_REQUEST, "wait"]


def test_the_exit_hook_leaves_stopped_and_borrowed_daemons_alone(
    harness: _Harness,
) -> None:
    harness.ready = iter([True, True])
    daemon.start_daemon(_AUTO).stop()
    harness.port_open = True
    daemon.start_daemon(_AUTO)  # borrowed: never the bridge's to stop
    daemon._stop_left_behind()
    assert harness.proc.calls == [_EXIT_REQUEST, "wait"]  # the one stop, nothing more


@pytest.mark.skipif(
    sys.platform == "win32", reason="the graceful request is SIGTERM on POSIX"
)
def test_a_daemon_left_behind_is_stopped_when_the_interpreter_exits(
    tmp_path: Path,
) -> None:
    """The case itself: a process whose daemon start is still waiting in a thread when
    the program exits (nobody stops it) — the daemon is asked to exit and shuts down
    gracefully as the interpreter goes, instead of outliving it."""
    child = textwrap.dedent(
        f"""
        import pathlib, signal, sys, time
        out = pathlib.Path({str(tmp_path)!r})
        def shut_down(*_):
            (out / "graceful").write_text("yes")
            sys.exit(0)
        signal.signal(signal.SIGTERM, shut_down)
        (out / "pid").write_text(str(__import__("os").getpid()))
        while True:
            time.sleep(0.05)
        """
    )
    parent = textwrap.dedent(
        f"""
        import pathlib, sys, threading, time
        from reachy_mini_bridge import daemon
        from reachy_mini_bridge.config import DaemonConfig
        daemon._port_open = lambda host, port: False
        daemon._ready = lambda host, port: False  # never ready
        daemon.launch_command = lambda *a, **k: [sys.executable, "-c", {child!r}]
        config = DaemonConfig(spawn="auto", startup_timeout=600.0)
        threading.Thread(
            target=daemon.start_daemon, args=(config,), daemon=True
        ).start()
        pid = pathlib.Path({str(tmp_path)!r}) / "pid"
        while not pid.exists():
            time.sleep(0.05)
        sys.exit(0)  # the program ends with the start still waiting
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", parent],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "graceful").read_text() == "yes"
    assert "never stopped" in result.stderr
