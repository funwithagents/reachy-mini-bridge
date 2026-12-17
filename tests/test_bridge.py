"""Functional tests for ReachyMiniBridge on the fake backend (specs/core/bridge.md).

Drives the public bridge the way a caller would and asserts through the escape hatch
(`bridge.robot`, the FakeReachyMini) and its recorded commands. No network, no daemon,
no hardware. Async runs via `asyncio.run` (fast-tier convention).
"""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import itertools
import json
import logging
import math
import sys
import threading
import time
import types
import urllib.error
import wave
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import replace
from email.message import Message
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Self

import numpy as np
import numpy.typing as npt
import pytest

from reachy_mini_bridge import audio_devices
from reachy_mini_bridge import bridge as bridge_module
from reachy_mini_bridge import face_detection as face_detection_module
from reachy_mini_bridge import head_tracking as head_tracking_module
from reachy_mini_bridge import robot as robot_module
from reachy_mini_bridge.bridge import ReachyMiniBridge
from reachy_mini_bridge.config import (
    ApproachSettings,
    BaseFollowingSettings,
    DaemonConfig,
    FaceDetectionSettings,
    MotionSettings,
    ReachyMiniConfig,
    SimAudioSettings,
    SimCameraSettings,
    SimDisplaySettings,
    TrackingSettings,
)
from reachy_mini_bridge.daemon import DaemonInfo
from reachy_mini_bridge.errors import (
    AudioInterruptedError,
    BridgeError,
    ConfigError,
    DaemonError,
    GravityCompensationUnsupportedError,
    MotorsNotEnabledError,
    SoundInterruptedError,
    SpeechInterruptedError,
)
from reachy_mini_bridge.face_detection import (
    FaceReport,
    PeopleReport,
    PersonDeparture,
    PixelFace,
)
from reachy_mini_bridge.fake_reachy_mini import FAKE_FRAME_HZ, FakeReachyMini
from reachy_mini_bridge.head_tracking import CameraModel, HeadTrackingReport
from reachy_mini_bridge.motion import (
    BLEND_S,
    GAZE_FADE_S,
    NEUTRAL_HEAD,
    HoldMove,
    IdleMove,
    IdleOffsets,
)
from reachy_mini_bridge.sim_displays import FACE_BOX_HEIGHT_M


class _ToneSynth:
    sample_rate = 16000

    async def synthesize(self, text: str) -> AsyncIterator[npt.NDArray[np.float32]]:
        yield np.full(400, 0.2, dtype=np.float32)


def _fake(bridge: ReachyMiniBridge) -> FakeReachyMini:
    robot = bridge.robot
    assert isinstance(robot, FakeReachyMini)
    return robot


def _command_names(bridge: ReachyMiniBridge) -> list[str]:
    return [name for name, _ in _fake(bridge).commands]


def _wav(directory: Path, seconds: float) -> Path:
    """Write ``seconds`` of 16 kHz mono silence as a WAV file."""
    path = directory / "sound.wav"
    with wave.open(str(path), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(16000)
        out.writeframes(b"\x00\x00" * int(16000 * seconds))
    return path


def _yaw_deg(head: npt.NDArray[np.float64]) -> float:
    return float(np.degrees(np.arctan2(head[1, 0], head[0, 0])))


def _head_z(bridge: ReachyMiniBridge) -> list[float]:
    return [float(h[2, 3]) for h, _, _ in _fake(bridge).targets if h is not None]


# --- construction / escape hatch ---------------------------------------------------


def test_string_shorthand_builds_a_config() -> None:
    bridge = ReachyMiniBridge("fake")
    assert bridge.config == ReachyMiniConfig(backend="fake")
    assert ReachyMiniBridge().config.backend == "real"


def test_from_dict_from_json_from_json_file(tmp_path: Path) -> None:
    data = {"backend": "fake"}
    text = json.dumps(data)
    path = tmp_path / "robot.json"
    path.write_text(text)
    synth = _ToneSynth()
    for bridge in (
        ReachyMiniBridge.from_dict(data, synthesizer=synth),
        ReachyMiniBridge.from_json(text, synthesizer=synth),
        ReachyMiniBridge.from_json_file(path, synthesizer=synth),
    ):
        assert bridge.config.backend == "fake"
        assert bridge._synthesizer is synth
    with pytest.raises(ConfigError):
        ReachyMiniBridge.from_json("{not json")


@pytest.mark.parametrize(
    "call",
    [
        pytest.param(lambda b: b.robot, id="robot"),
        pytest.param(lambda b: b.raw, id="raw"),
        # Raised at call time, not at the first `async for`.
        pytest.param(lambda b: b.audio_input(), id="audio_input"),
        pytest.param(lambda b: b.say("hi", _ToneSynth()), id="say"),
        pytest.param(lambda b: b.play_sound("wake_up.wav"), id="play_sound"),
        pytest.param(lambda b: b.set_wobbling(True), id="set_wobbling"),
        pytest.param(lambda b: b.set_face_detection(True), id="set_face_detection"),
        pytest.param(lambda b: b.start_head_tracking(), id="start_head_tracking"),
        pytest.param(lambda b: b.set_idle("hold"), id="set_idle"),
        pytest.param(lambda b: b.set_idle_move(None), id="set_idle_move"),
        # set_presence: test_set_presence_outside_a_session_raises_and_changes_nothing
    ],
)
def test_the_session_api_raises_before_entry_and_after_exit(
    call: Callable[[ReachyMiniBridge], object],
) -> None:
    bridge = ReachyMiniBridge("fake")

    async def attempt() -> None:
        with pytest.raises(BridgeError):
            result = call(bridge)
            if inspect.isawaitable(result):
                await result

    async def run() -> None:
        await attempt()
        async with bridge:
            pass
        await attempt()

    asyncio.run(run())


def test_double_start_raises_and_the_session_still_works() -> None:
    async def run() -> str:
        async with ReachyMiniBridge("fake") as bridge:
            with pytest.raises(BridgeError):
                await bridge.start()
            await bridge.set_motors_state("enabled")
            return await bridge.get_motors_state()

    assert asyncio.run(run()) == "enabled"


def test_package_front_door_drives_the_fake() -> None:
    import reachy_mini_bridge as rmb

    assert set(rmb.__all__) == {
        "ApproachSettings",
        "AudioInterruptedError",
        "BaseFollowingSettings",
        "BridgeError",
        "CameraFrame",
        "ConfigError",
        "DaemonInfo",
        "Face",
        "FaceDetector",
        "FaceReport",
        "GravityCompensationUnsupportedError",
        "HeadTrackingReport",
        "IdleMove",
        "IdleOffsets",
        "MicChunk",
        "MotorsNotEnabledError",
        "Observable",
        "SoundInterruptedError",
        "SpeechInterruptedError",
        "PeopleReport",
        "Person",
        "PersonDeparture",
        "PixelFace",
        "ReachyMiniBridge",
        "ReachyMiniConfig",
        "SpeechSynthesizer",
        "StreamingSpeechSynthesizer",
        "TTSEngineSynthesizer",
        "MirroringSettings",
        "PersonalSpaceSettings",
        "TrackingSettings",
    }
    assert all(hasattr(rmb, name) for name in rmb.__all__)
    assert isinstance(_ToneSynth(), rmb.SpeechSynthesizer)

    async def run() -> str:
        config = rmb.ReachyMiniConfig.from_dict({"backend": "fake"})
        async with rmb.ReachyMiniBridge(config, synthesizer=_ToneSynth()) as bridge:
            await bridge.set_motors_state("enabled")
            await bridge.say("hi")
            return await bridge.get_motors_state()

    assert asyncio.run(run()) == "enabled"


# --- default synthesizer from the config's `tts` block ------------------------------


def test_explicit_synthesizer_wins_over_tts_block(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def boom(_block: object) -> object:
        raise AssertionError("tts block must not be consumed")

    monkeypatch.setattr(bridge_module, "TTSEngineSynthesizer", boom)
    config = ReachyMiniConfig(backend="fake", tts={"module": {"type": "x"}})
    bridge = ReachyMiniBridge(config, synthesizer=_ToneSynth())
    assert bridge.synthesizer_error is None

    async def run() -> int:
        async with bridge:
            await bridge.say("hi")
            return sum(
                1 for n in _command_names(bridge) if n == "media.push_audio_sample"
            )

    assert asyncio.run(run()) >= 1


def test_tts_block_builds_the_default_synthesizer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    built: list[object] = []

    class _Adapter(_ToneSynth):
        def __init__(self, block: object, **_: object) -> None:
            built.append(block)

    monkeypatch.setattr(bridge_module, "TTSEngineSynthesizer", _Adapter)
    block = {"module": {"type": "x"}}
    bridge = ReachyMiniBridge(ReachyMiniConfig(backend="fake", tts=block))
    assert bridge.synthesizer_error is None

    async def run() -> int:
        async with bridge:
            await bridge.say("hi")
            return sum(
                1 for n in _command_names(bridge) if n == "media.push_audio_sample"
            )

    assert asyncio.run(run()) >= 1
    assert built == [block]


def test_tts_block_for_an_uninstalled_provider_degrades_to_no_voice() -> None:
    """A real block for a provider whose extra is missing: tts-engine's ConfigError
    is recorded, the bridge comes up, and `say` names the extra to install."""
    from tts_engine.config import ConfigError as TTSEngineConfigError

    bridge = ReachyMiniBridge(
        ReachyMiniConfig(backend="fake", tts={"module": {"type": "no-such-provider"}})
    )
    assert isinstance(bridge.synthesizer_error, TTSEngineConfigError)

    async def run() -> None:
        async with bridge:
            with pytest.raises(BridgeError, match="no-such-provider"):
                await bridge.say("hi")

    asyncio.run(run())


def test_tts_block_for_a_missing_provider_names_the_bridge_extra(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A registered provider whose library is absent: the recorded error names the
    `reachy-mini-bridge[tts-<extra>]` extra, chained to tts-engine's own error."""
    from tts_engine.config import ConfigError as TTSEngineConfigError

    monkeypatch.setitem(sys.modules, "gradium", None)  # importing it now fails
    block = {"module": {"type": "gradium", "voice_id": "v"}}
    bridge = ReachyMiniBridge(ReachyMiniConfig(backend="fake", tts=block))
    error = bridge.synthesizer_error
    assert isinstance(error, BridgeError)
    assert "reachy-mini-bridge[tts-gradium]" in str(error)
    assert isinstance(error.__cause__, TTSEngineConfigError)

    async def run() -> None:
        async with bridge:
            with pytest.raises(BridgeError, match=r"tts-gradium"):
                await bridge.say("hi")

    asyncio.run(run())


def test_a_missing_provider_is_named_by_the_extra_its_module_declares(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`openai-speech-compatible` installs through its extra, `openai-compatible`."""
    monkeypatch.setitem(sys.modules, "openai", None)
    block = {
        "module": {
            "type": "openai-speech-compatible",
            "base_url": "http://127.0.0.1:8880/v1",
            "voice": "af_heart",
        }
    }
    bridge = ReachyMiniBridge(ReachyMiniConfig(backend="fake", tts=block))

    assert "reachy-mini-bridge[tts-openai-compatible]" in str(bridge.synthesizer_error)


def test_tts_block_build_failure_degrades_to_no_voice(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cause = ValueError("environment variable 'X' is unset")

    def failing(_block: object, **_: object) -> object:
        raise cause

    monkeypatch.setattr(bridge_module, "TTSEngineSynthesizer", failing)
    block = {"module": {"type": "x"}}
    bridge = ReachyMiniBridge(ReachyMiniConfig(backend="fake", tts=block))
    assert bridge.synthesizer_error is cause

    async def run() -> list[str]:
        async with bridge:
            with pytest.raises(BridgeError, match="X") as exc_info:
                await bridge.say("hi")
            assert exc_info.value.__cause__ is cause
            return await bridge.list_emotions()  # the robot is still up

    assert asyncio.run(run()) == ["happy", "sad", "curious"]


# --- lifecycle order: daemon -> robot -> media --------------------------------------


class _Handle:
    """What the scripted `start_daemon` returns: a `stop()` that records the exit."""

    def __init__(self, events: list[str]) -> None:
        self._events = events

    def stop(self) -> None:
        self._events.append("daemon-exit")


class _Recorder:
    """Records lifecycle events; a scripted `start_daemon` + a build_robot stand-in."""

    def __init__(self) -> None:
        self.events: list[str] = []
        self.fake = FakeReachyMini()

    def start_daemon(
        self,
        config: object,
        *,
        host: str,
        port: int,
        backend: str,
        cancel: threading.Event | None = None,
    ) -> _Handle:
        self.events.append(f"daemon-enter {backend} {host}:{port}")
        return _Handle(self.events)

    def build_robot(self, backend: str, **opts: object) -> FakeReachyMini:
        self.events.append(f"build {backend} {sorted(opts)}")
        return self.fake


def _install(monkeypatch: pytest.MonkeyPatch, rec: _Recorder) -> None:
    monkeypatch.setattr(bridge_module._daemon, "start_daemon", rec.start_daemon)
    monkeypatch.setattr(bridge_module, "build_robot", rec.build_robot)


_SPAWNING = ReachyMiniConfig(backend="sim", daemon=DaemonConfig(spawn="auto"))


def test_the_daemon_starts_before_the_robot_and_stops_after(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rec = _Recorder()
    _install(monkeypatch, rec)

    async def run() -> None:
        async with ReachyMiniBridge(_SPAWNING) as bridge:
            assert bridge.robot is rec.fake
            assert bridge.raw is rec.fake
            rec.events.append("body")

    asyncio.run(run())
    names = [n for n, _ in rec.fake.commands]
    assert rec.events == [
        "daemon-enter sim 127.0.0.1:8000",
        "build sim ['connection_mode', 'host', 'media_backend', 'port']",
        "body",
        "daemon-exit",
    ]
    assert names[0] == "media.start_recording"  # the robot is entered, then media opens
    assert names.index("media.stop_playing") < names.index("__exit__")


def test_a_real_config_spawns_the_real_daemon_before_the_robot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rec = _Recorder()
    _install(monkeypatch, rec)
    config = ReachyMiniConfig.from_dict(
        {"backend": "real", "daemon": {"spawn": "always"}, "robot": {"port": 9100}}
    )

    async def run() -> None:
        async with ReachyMiniBridge(config):
            rec.events.append("body")

    asyncio.run(run())
    assert rec.events == [
        "daemon-enter real 127.0.0.1:9100",
        "build real ['connection_mode', 'host', 'media_backend', 'port']",
        "body",
        "daemon-exit",
    ]


def test_a_cancel_during_the_daemon_start_interrupts_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancelling `connect()` while the daemon starts sets the start's `cancel`: the
    readiness wait ends at once (here a start that would otherwise take 30 s), the start
    stops its own daemon, and the cancel propagates with nothing left to undo."""
    rec = _Recorder()
    _install(monkeypatch, rec)
    entered = threading.Event()

    def start_daemon(
        config: object,
        *,
        host: str,
        port: int,
        backend: str,
        cancel: threading.Event | None = None,
    ) -> _Handle:
        assert cancel is not None
        entered.set()
        if cancel.wait(30):
            rec.events.append("start cancelled")
            raise DaemonError("start cancelled before it was ready")
        return _Handle(rec.events)  # pragma: no cover - the cancel comes first

    monkeypatch.setattr(bridge_module._daemon, "start_daemon", start_daemon)
    bridge = ReachyMiniBridge(_SPAWNING)

    async def run() -> float:
        task = asyncio.create_task(bridge.connect())
        await asyncio.to_thread(entered.wait, 5)
        t0 = time.perf_counter()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        return time.perf_counter() - t0

    assert asyncio.run(run()) < 2.0
    assert rec.events == ["start cancelled"]  # no robot built, no handle to stop
    assert bridge.connected is False


def test_robot_build_failure_exits_the_daemon(monkeypatch: pytest.MonkeyPatch) -> None:
    rec = _Recorder()
    _install(monkeypatch, rec)

    def failing(backend: str, **opts: object) -> FakeReachyMini:
        raise ConnectionError("no daemon")

    monkeypatch.setattr(bridge_module, "build_robot", failing)
    bridge = ReachyMiniBridge(_SPAWNING)

    async def run() -> None:
        async with bridge:
            pass

    with pytest.raises(ConnectionError):
        asyncio.run(run())
    assert rec.events == ["daemon-enter sim 127.0.0.1:8000", "daemon-exit"]
    assert bridge.running is False
    with pytest.raises(BridgeError):
        _ = bridge.robot


def test_media_open_failure_exits_the_robot_and_daemon(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rec = _Recorder()
    _install(monkeypatch, rec)

    def broken() -> None:
        raise RuntimeError("no audio")

    monkeypatch.setattr(rec.fake.media, "start_recording", broken)
    bridge = ReachyMiniBridge(_SPAWNING)

    async def run() -> None:
        async with bridge:
            pass

    with pytest.raises(RuntimeError, match="no audio"):
        asyncio.run(run())
    # The robot was entered (the fake records only its exit) and unwound; media never
    # got past the failing start, so nothing else was recorded.
    assert [n for n, _ in rec.fake.commands] == ["__exit__"]
    assert rec.events[-1] == "daemon-exit"
    with pytest.raises(BridgeError):
        _ = bridge.robot


def test_exit_tears_down_everything_even_if_media_teardown_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rec = _Recorder()
    _install(monkeypatch, rec)

    def broken() -> None:
        raise RuntimeError("stop failed")

    monkeypatch.setattr(rec.fake.media, "stop_playing", broken)
    bridge = ReachyMiniBridge(_SPAWNING)

    async def run() -> None:
        async with bridge:
            pass

    with pytest.raises(RuntimeError, match="stop failed"):
        asyncio.run(run())
    names = [n for n, _ in rec.fake.commands]
    assert "media.stop_recording" in names and names[-1] == "__exit__"
    assert rec.events[-1] == "daemon-exit"
    with pytest.raises(BridgeError):
        _ = bridge.robot


# --- motors ------------------------------------------------------------------------


def test_motor_state_round_trips_through_the_daemon() -> None:
    async def run() -> list[str]:
        async with ReachyMiniBridge("fake") as bridge:
            seen = [await bridge.get_motors_state()]
            await bridge.set_motors_state("enabled")
            seen.append(await bridge.get_motors_state())
            await bridge.set_motors_state("gravity_compensation")
            seen.append(await bridge.get_motors_state())
            await bridge.set_motors_state("disabled")
            seen.append(await bridge.get_motors_state())
            return seen

    assert asyncio.run(run()) == [
        "disabled",
        "enabled",
        "gravity_compensation",
        "disabled",
    ]


def test_set_motors_state_rejects_unknown_state() -> None:
    async def run() -> None:
        async with ReachyMiniBridge("fake") as bridge:
            with pytest.raises(ValueError, match="unknown motor state"):
                await bridge.set_motors_state("asleep")

    asyncio.run(run())


def test_motors_disabled_pauses_the_loop_and_enabled_resumes_anchored() -> None:
    async def run() -> tuple[int, int, list[float]]:
        async with ReachyMiniBridge("fake") as bridge:
            await bridge.set_motors_state("enabled")
            await asyncio.sleep(0.3)
            await bridge.set_motors_state("disabled")
            await asyncio.sleep(0.2)
            count_after_disable = len(_fake(bridge).targets)
            await asyncio.sleep(0.2)
            count_still = len(_fake(bridge).targets)  # nothing sent while paused
            head = np.eye(4)
            head[2, 3] = 0.05
            bridge.robot.set_target(head=head)  # a caller driving the head directly
            marker = len(_fake(bridge).targets)
            await bridge.set_motors_state("enabled")
            await asyncio.sleep(0.1)
            return count_after_disable, count_still, _head_z(bridge)[marker:]

    count_after_disable, count_still, resumed_zs = asyncio.run(run())
    assert count_still == count_after_disable
    assert resumed_zs
    assert resumed_zs[0] == pytest.approx(0.05, abs=0.01)


def test_gravity_compensation_is_refused_off_placo_without_sending() -> None:
    async def run() -> None:
        async with ReachyMiniBridge("fake") as bridge:
            await bridge.set_motors_state("enabled")
            _fake(bridge).client.kinematics_engine = "AnalyticalKinematics"
            with pytest.raises(GravityCompensationUnsupportedError) as excinfo:
                await bridge.set_motors_state("gravity_compensation")
            message = str(excinfo.value)
            assert "AnalyticalKinematics" in message
            # both fixes: the config field for a spawned daemon, the flag for one by hand
            assert "'daemon.kinematics_engine' to 'placo'" in message
            assert "--kinematics-engine Placo" in message
            assert "enable_gravity_compensation" not in _command_names(bridge)
            assert await bridge.get_motors_state() == "enabled"  # untouched

    asyncio.run(run())


def test_gravity_compensation_is_refused_when_the_engine_cannot_be_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unreachable(robot: object) -> str:
        raise OSError("connection refused")

    monkeypatch.setattr(bridge_module, "_daemon_kinematics_engine", unreachable)

    async def run() -> None:
        async with ReachyMiniBridge("fake") as bridge:
            with pytest.raises(GravityCompensationUnsupportedError) as excinfo:
                await bridge.set_motors_state("gravity_compensation")
            assert isinstance(excinfo.value.__cause__, OSError)
            assert "enable_gravity_compensation" not in _command_names(bridge)

    asyncio.run(run())


def test_gravity_compensation_is_sent_unchecked_to_a_simulation() -> None:
    async def run() -> list[str]:
        async with ReachyMiniBridge("fake") as bridge:
            client = _fake(bridge).client
            client.kinematics_engine = "AnalyticalKinematics"
            for flag in ("simulation_enabled", "mockup_sim_enabled"):
                client.simulation_enabled = flag == "simulation_enabled"
                client.mockup_sim_enabled = flag == "mockup_sim_enabled"
                await bridge.set_motors_state("gravity_compensation")
            return _command_names(bridge)

    assert asyncio.run(run()).count("enable_gravity_compensation") == 2


def test_daemon_kinematics_engine_reads_the_daemon_http_api(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fetched: list[str] = []

    def fetch(robot: object, path: str) -> object:
        fetched.append(path)
        return {"info": {"engine": "Placo", "collision check": False}}

    monkeypatch.setattr(robot_module, "fetch_daemon_json", fetch)
    robot = SimpleNamespace(client=SimpleNamespace(host="192.168.1.5", port=8000))
    assert bridge_module._daemon_kinematics_engine(robot) == "Placo"  # pyright: ignore[reportArgumentType]
    assert fetched == ["/api/kinematics/info"]


# --- motor precondition on movement verbs ------------------------------------------


def test_play_emotion_requires_motors_enabled() -> None:
    async def run() -> None:
        async with ReachyMiniBridge("fake") as bridge:
            await bridge.set_motors_state("disabled")
            with pytest.raises(MotorsNotEnabledError):
                await bridge.play_emotion("happy")
            # nothing was sent downstream
            assert "async_play_move" not in _command_names(bridge)

    asyncio.run(run())


def test_start_head_tracking_needs_no_motors() -> None:
    async def run() -> tuple[bool, bool, list[str]]:
        async with ReachyMiniBridge(
            _custom_config(_Scene([]), tracking=False)
        ) as bridge:
            await bridge.set_motors_state("gravity_compensation")
            before = len(_fake(bridge).commands)
            await bridge.start_head_tracking()
            await _until(lambda: bridge.faces.value.active)  # the first observation
            await asyncio.sleep(0.1)  # a moment more for anything sent to the robot
            return (
                bridge.tracking.enabled,
                bridge.faces.value.active,
                _command_names(bridge)[before:],
            )

    tracking, detecting, sent = asyncio.run(run())
    assert tracking is True
    assert detecting is True  # tracking started the detection loop
    assert (
        sent == []
    )  # nothing to the robot: the tracker steers through the motion loop


def test_focus_holds_the_head_on_the_face_without_the_breath(
    fast_attention: None,
) -> None:
    """`start_head_tracking(focus=True)` reaches the motion loop; the breath composed
    around an aim without focus is test_motion's to pin."""

    async def run() -> tuple[bool, float]:
        scene = _Scene([_pixel_face(0.1, 0.0)])
        async with ReachyMiniBridge(
            _custom_config(scene)
        ) as bridge:  # breathing by default
            await bridge.set_motors_state("enabled")
            await bridge.start_head_tracking(focus=True)
            # From the engagement, not the call: the gaze and focus fades start when the
            # first aim arrives, and a slow runner can take most of a second to get one.
            await asyncio.wait_for(
                bridge.head_tracking.wait_for(lambda r: r.attention == "engaged"), 5.0
            )
            await asyncio.sleep(GAZE_FADE_S + 0.3)
            marker = len(_fake(bridge).targets)
            await asyncio.sleep(1.0)  # the first breath rises over these seconds
            zs = _head_z(bridge)[marker:]
            return bridge.tracking_focus, max(zs) - min(zs)

    focused, z_range = asyncio.run(run())
    assert focused is True
    assert z_range < 1e-4  # the head holds on the face


def test_play_emotion_resolves_name_and_plays_it() -> None:
    async def run() -> list[tuple[str, dict[str, Any]]]:
        async with ReachyMiniBridge("fake") as bridge:
            await bridge.set_motors_state("enabled")
            await bridge.play_emotion("curious")
            return list(_fake(bridge).commands)

    commands = asyncio.run(run())
    assert ("media.play_sound", {"sound_file": "curious.ogg"}) in commands


def test_play_emotion_unknown_name_raises() -> None:
    async def run() -> None:
        async with ReachyMiniBridge("fake") as bridge:
            await bridge.set_motors_state("enabled")
            with pytest.raises(ValueError, match="not found"):
                await bridge.play_emotion("nonexistent")

    asyncio.run(run())


# --- audio ------------------------------------------------------------------------


def test_play_emotion_on_the_fake_takes_the_moves_duration() -> None:
    async def run() -> float:
        async with ReachyMiniBridge("fake") as bridge:
            await bridge.set_motors_state("enabled")
            t0 = time.perf_counter()
            await bridge.play_emotion("curious")
            return time.perf_counter() - t0

    # The entry blend (BLEND_S) precedes the move's own trajectory.
    assert asyncio.run(run()) >= BLEND_S + 0.25


async def _cancel_emotion_mid_flight(name: str) -> tuple[float, list[str]]:
    async with ReachyMiniBridge("fake", synthesizer=_ToneSynth()) as bridge:
        await bridge.set_motors_state("enabled")
        task = asyncio.create_task(bridge.play_emotion(name))
        if name == "sad":  # soundless: nothing to wait on but the entry blend
            await asyncio.sleep(BLEND_S + 0.1)
        else:
            while "media.play_sound" not in _command_names(bridge):
                await asyncio.sleep(0)
        t0 = time.perf_counter()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        elapsed = time.perf_counter() - t0
        await bridge.say("still here")  # the session is usable right after
        return elapsed, _command_names(bridge)


@pytest.mark.realtime
def test_cancelled_play_emotion_stops_the_sound_and_keeps_the_session() -> None:
    elapsed, names = asyncio.run(_cancel_emotion_mid_flight("happy"))

    assert elapsed < 0.05
    i = names.index("media.play_sound")
    assert names[i + 1 : i + 3] == ["media.stop_sound", "audio.clear_player"]
    assert "media.push_audio_sample" in names[i + 3 :]
    assert _wobbling_calls(names)[-1] == "enable_wobbling"  # restored past the cancel


def test_cancelled_emotion_still_in_its_entry_blend_stops_no_sound() -> None:
    """The sound starts with the trajectory, after the blend: a cancel before that has
    no sound to stop (the loop stops only what it started)."""

    async def run() -> list[str]:
        async with ReachyMiniBridge("fake") as bridge:
            await bridge.set_motors_state("enabled")
            task = asyncio.create_task(bridge.play_emotion("happy"))
            await asyncio.sleep(0.1)  # inside the BLEND_S entry blend
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            return _command_names(bridge)

    names = asyncio.run(run())
    assert "media.play_sound" not in names and "media.stop_sound" not in names


def test_cancelling_a_queued_emotion_leaves_the_playing_ones_sound_alone() -> None:
    """specs/core/bridge.md "Cancellation": a play_emotion cancelled while it waits in
    the queue has no effect to undo — the emotion ahead of it plays on, sound included."""

    async def run() -> tuple[list[str], list[str]]:
        async with ReachyMiniBridge("fake") as bridge:
            await bridge.set_motors_state("enabled")
            first = asyncio.create_task(bridge.play_emotion("happy"))
            await asyncio.sleep(0.05)
            second = asyncio.create_task(bridge.play_emotion("happy"))
            while "media.play_sound" not in _command_names(bridge):
                await asyncio.sleep(0)
            second.cancel()
            with pytest.raises(asyncio.CancelledError):
                await second
            at_cancel = _command_names(bridge)
            await first
            await bridge.play_emotion("curious")  # the session plays on
            return at_cancel, _command_names(bridge)

    at_cancel, final = asyncio.run(run())
    assert "media.stop_sound" not in at_cancel
    assert "media.stop_sound" not in final
    assert (
        final.count("media.play_sound") == 2
    )  # the first and the third, never the second


def test_cancelled_soundless_emotion_does_not_stop_a_sound() -> None:
    _elapsed, names = asyncio.run(_cancel_emotion_mid_flight("sad"))

    assert "media.stop_sound" not in names
    assert "media.push_audio_sample" in names


def test_completed_play_emotion_does_not_stop_the_sound() -> None:
    # A completed move's sound plays to its natural end.
    async def run() -> list[str]:
        async with ReachyMiniBridge("fake") as bridge:
            await bridge.set_motors_state("enabled")
            await bridge.play_emotion("happy")
            return _command_names(bridge)

    assert "media.stop_sound" not in asyncio.run(run())


@pytest.mark.realtime
def test_play_emotion_under_a_tracked_face_plays_as_recorded(
    fast_attention: None,
) -> None:
    config = _custom_config(_Scene([_pixel_face(0.5, 0.0)]), idle="hold")

    async def run() -> tuple[str | None, list[tuple[float, float]], list[str]]:
        async with ReachyMiniBridge(config) as bridge:
            await bridge.set_motors_state("enabled")
            robot = _fake(bridge)
            await asyncio.sleep(1.0)  # the head has turned toward the face
            engaged = bridge.attention
            before = len(robot.commands)
            marker = len(robot.targets)
            await bridge.play_emotion("sad")
            heads = [h for h, _, _ in robot.targets[marker:] if h is not None]
            return (
                engaged,
                [(_yaw_deg(h), float(h[2, 3])) for h in heads],
                [n for n, _ in robot.commands[before:]],
            )

    engaged, poses, names = asyncio.run(run())
    assert engaged == "engaged"
    assert not any(n.endswith("head_tracking") for n in names)
    # the trajectory itself, between the entry blend (turning back from the face) and
    # the idle re-entry (the gaze fading in again, which the loop may already have begun
    # by the time the verb returns): the recorded nod, straight ahead — the longest run
    # of straight-ahead targets (the move's exact poses under an aim are test_motion's)
    runs: list[list[tuple[float, float]]] = [[]]
    for yaw, z in poses:
        if abs(yaw) < 1e-6:
            runs[-1].append((yaw, z))
        elif runs[-1]:
            runs.append([])
    played = max(runs, key=len)
    assert len(played) >= int(0.2 * 60)
    assert max(z for _, z in played) <= 0.01 + 1e-9


def test_play_emotion_pauses_wobbling_and_restores_it() -> None:
    async def run() -> tuple[list[str], bool]:
        async with ReachyMiniBridge("fake") as bridge:  # wobbling on by default
            await bridge.set_motors_state("enabled")
            await bridge.play_emotion("happy")
            return _command_names(bridge), bridge.wobbling

    names, wobbling = asyncio.run(run())
    sound_i = names.index("media.play_sound")
    assert "disable_wobbling" in names[:sound_i]
    assert "enable_wobbling" in names[sound_i:]
    assert wobbling is True


def test_wobbling_is_paused_once_across_queued_emotions() -> None:
    """One lease across consecutive emotions: disabled when the first begins, restored
    when the last one ends — never re-enabled between the two."""

    async def run() -> list[str]:
        async with ReachyMiniBridge("fake") as bridge:  # wobbling on by default
            await bridge.set_motors_state("enabled")
            first = asyncio.create_task(bridge.play_emotion("happy"))
            await asyncio.sleep(0.05)
            second = asyncio.create_task(bridge.play_emotion("sad"))
            await asyncio.gather(first, second)
            return _command_names(bridge)

    names = asyncio.run(run())
    calls = [n for n in names if n in ("enable_wobbling", "disable_wobbling")]
    assert calls == ["enable_wobbling", "disable_wobbling", "enable_wobbling"]


@pytest.mark.realtime
def test_a_cancel_caught_inside_the_wobbling_pause_still_restores_it() -> None:
    """The disable call runs in its thread past the cancel; the release waits for it,
    so the restore comes after and wobbling is not left off."""

    async def run() -> list[str]:
        async with ReachyMiniBridge("fake") as bridge:
            await bridge.set_motors_state("enabled")
            robot = _fake(bridge)
            original = robot.disable_wobbling
            disabling = threading.Event()

            def slow_disable() -> None:
                disabling.set()
                time.sleep(0.2)
                original()

            robot.disable_wobbling = slow_disable  # type: ignore[method-assign]
            task = asyncio.create_task(bridge.play_emotion("happy"))
            while not disabling.is_set():  # inside the disable call
                await asyncio.sleep(0.005)
            t0 = time.perf_counter()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert time.perf_counter() - t0 < 0.1  # the cancel returned promptly
            # the disable thread finishes, the release restores
            await _wait_until(
                lambda: _command_names(bridge).count("enable_wobbling") == 2
            )
            return _command_names(bridge)

    names = asyncio.run(run())
    calls = [n for n in names if n in ("enable_wobbling", "disable_wobbling")]
    assert calls == ["enable_wobbling", "disable_wobbling", "enable_wobbling"]
    assert "media.play_sound" not in names  # the move never started


def test_cancelled_library_load_is_reused_by_the_next_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The library loads at connect; one that fails there is loaded again by the first
    # verb that needs it, and a cancel of that verb leaves the load for the next.
    loads = 0
    started, release = threading.Event(), threading.Event()

    def slow_load(self: ReachyMiniBridge) -> Any:
        nonlocal loads
        loads += 1
        if loads == 1:
            raise OSError("offline")
        started.set()
        release.wait()
        return bridge_module._FakeRecordedMoves()

    monkeypatch.setattr(ReachyMiniBridge, "_load_recorded_moves", slow_load)

    async def run() -> list[str]:
        async with ReachyMiniBridge("fake") as bridge:
            assert "emotions" not in bridge.capabilities
            task = asyncio.create_task(bridge.list_emotions())
            while not started.is_set():
                await asyncio.sleep(0.01)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            release.set()
            return await bridge.list_emotions()

    assert asyncio.run(run()) == ["happy", "sad", "curious"]
    assert loads == 2


def test_cancel_during_bring_up_exits_the_robot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    started, release = threading.Event(), threading.Event()

    class _SlowEnter(FakeReachyMini):
        def __enter__(self) -> Self:
            started.set()
            release.wait()
            return super().__enter__()

    robot = _SlowEnter()
    monkeypatch.setattr(bridge_module, "build_robot", lambda backend, **kw: robot)
    bridge = ReachyMiniBridge("fake")

    async def run() -> None:
        task = asyncio.create_task(bridge.start())
        while not started.is_set():
            await asyncio.sleep(0.01)
        task.cancel()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(run())
    assert robot.commands[-1][0] == "__exit__"
    assert "media.start_recording" not in [n for n, _ in robot.commands]
    with pytest.raises(BridgeError):
        _ = bridge.robot


def test_say_without_any_synthesizer_raises_bridge_error() -> None:
    async def run() -> None:
        async with ReachyMiniBridge("fake") as bridge:
            with pytest.raises(BridgeError, match="SpeechSynthesizer"):
                await bridge.say("hello")

    asyncio.run(run())


async def _pieces(*pieces: str) -> AsyncIterator[str]:
    for piece in pieces:
        yield piece


def test_say_stream_resolves_its_synthesizer_like_say() -> None:
    async def run() -> list[int]:
        async with ReachyMiniBridge("fake") as bridge:
            with pytest.raises(
                BridgeError, match="say_stream requires a SpeechSynthesizer"
            ):
                await bridge.say_stream(_pieces("hello"))
            await bridge.say_stream(_pieces("hel", "lo"), _ToneSynth())
            pushed = [
                args["frames"]
                for name, args in _fake(bridge).commands
                if name == "media.push_audio_sample"
            ]
        async with ReachyMiniBridge("fake", synthesizer=_ToneSynth()) as bridge:
            await bridge.say_stream(_pieces("hello"))  # the default synthesizer
            pushed += [
                args["frames"]
                for name, args in _fake(bridge).commands
                if name == "media.push_audio_sample"
            ]
        return pushed

    assert asyncio.run(run()) == [400, 400]


def test_a_cancelled_play_sound_stops_the_sound_and_keeps_the_session(
    tmp_path: Path,
) -> None:
    path = _wav(tmp_path, 3.0)

    async def run() -> tuple[float, list[str]]:
        async with ReachyMiniBridge("fake", synthesizer=_ToneSynth()) as bridge:
            task = asyncio.create_task(bridge.play_sound(str(path)))
            while "media.play_sound" not in _command_names(bridge):
                await asyncio.sleep(0.01)
            t0 = time.perf_counter()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            elapsed = time.perf_counter() - t0
            await bridge.say("still here")
            return elapsed, _command_names(bridge)

    elapsed, names = asyncio.run(run())
    assert elapsed < 0.05
    i = names.index("media.play_sound")
    assert names[i + 1] == "media.stop_sound"
    assert "media.push_audio_sample" in names[i + 1 :]


def test_a_play_sound_during_an_emotion_survives_the_emotion_cancel(
    tmp_path: Path,
) -> None:
    path = _wav(tmp_path, 1.0)

    async def run() -> list[tuple[str, dict[str, Any]]]:
        async with ReachyMiniBridge("fake") as bridge:
            await bridge.set_motors_state("enabled")
            emotion = asyncio.create_task(bridge.play_emotion("happy"))
            while "media.play_sound" not in _command_names(bridge):
                await asyncio.sleep(0)
            sound = asyncio.create_task(bridge.play_sound(str(path)))
            while _command_names(bridge).count("media.play_sound") < 2:
                await asyncio.sleep(0.01)
            emotion.cancel()
            with pytest.raises(asyncio.CancelledError):
                await emotion
            await sound  # plays to its end: the emotion's stop was not ours
            return list(_fake(bridge).commands)

    commands = asyncio.run(run())
    names = [n for n, _ in commands]
    user_start = max(i for i, n in enumerate(names) if n == "media.play_sound")
    assert commands[user_start][1]["sound_file"] == str(path)
    assert "media.stop_sound" not in names[user_start:]


def test_an_emotion_sound_interrupts_the_play_sound_in_flight(tmp_path: Path) -> None:
    path = _wav(tmp_path, 3.0)

    async def run() -> None:
        async with ReachyMiniBridge("fake") as bridge:
            await bridge.set_motors_state("enabled")
            sound = asyncio.create_task(bridge.play_sound(str(path)))
            while "media.play_sound" not in _command_names(bridge):
                await asyncio.sleep(0.01)
            emotion = asyncio.create_task(bridge.play_emotion("happy"))
            with pytest.raises(SoundInterruptedError):
                await sound
            await emotion  # the emotion plays as usual

    asyncio.run(run())


def test_an_emotion_cancelled_during_a_say_leaves_the_utterance_playing() -> None:
    class _LongTone:
        sample_rate = 16000

        async def synthesize(self, text: str) -> AsyncIterator[npt.NDArray[np.float32]]:
            yield np.full(16000, 0.2, dtype=np.float32)  # one second

    async def run() -> tuple[list[str], int]:
        async with ReachyMiniBridge("fake", synthesizer=_LongTone()) as bridge:
            await bridge.set_motors_state("enabled")
            emotion = asyncio.create_task(bridge.play_emotion("happy"))
            while "media.play_sound" not in _command_names(bridge):
                await asyncio.sleep(0)
            say = asyncio.create_task(bridge.say("one second of speech"))
            while "media.push_audio_sample" not in _command_names(bridge):
                await asyncio.sleep(0)
            emotion.cancel()
            with pytest.raises(asyncio.CancelledError):
                await emotion
            at_cancel = _command_names(bridge)
            await say  # returns normally, its audio never flushed
            return at_cancel, _command_names(bridge).count("audio.clear_player")

    at_cancel, flushes = asyncio.run(run())
    assert "media.stop_sound" in at_cancel
    assert flushes == 0


def test_audio_input_streams_mic_bytes_and_exposes_format() -> None:
    async def run() -> tuple[int, int, bytes]:
        async with ReachyMiniBridge("fake") as bridge:
            chunk = b""
            async for c in bridge.audio_input():
                chunk = c
                break
            return bridge.mic_sample_rate, bridge.mic_channels, chunk

    sr, ch, chunk = asyncio.run(run())
    assert sr == 16000
    assert ch == 2
    assert len(chunk) > 0 and len(chunk) % 2 == 0  # whole int16 samples


# --- audio-reactive motion (head wobbling) ----------------------------------------


@pytest.mark.parametrize(
    ("at_entry", "sets", "expected"),
    [
        pytest.param(True, [], ["enable", "disable"], id="on-by-default"),
        pytest.param(False, [], [], id="off-in-the-config-never-touched"),
        pytest.param(False, [True], ["enable", "disable"], id="enabled-at-runtime"),
        pytest.param(True, [False], ["enable", "disable"], id="off-not-disabled-again"),
        pytest.param(
            True, [False, True], ["enable", "disable", "enable", "disable"], id="both"
        ),
    ],
)
def test_wobbling_is_enabled_from_the_config_switched_and_off_at_exit(
    at_entry: bool, sets: list[bool], expected: list[str]
) -> None:
    """The `wobbling` property tracks the switch; each change is one command, sent
    after media opens; exit disables it only when it is on, before media closes — and a
    `say` never touches it."""
    config = ReachyMiniConfig(backend="fake", motion=MotionSettings(wobbling=at_entry))
    bridge = ReachyMiniBridge(config, synthesizer=_ToneSynth())

    async def run() -> FakeReachyMini:
        async with bridge:
            assert bridge.wobbling is at_entry
            await bridge.say("hello")
            for enabled in sets:
                await bridge.set_wobbling(enabled)
                assert bridge.wobbling is enabled
                assert (
                    _command_names(bridge)[-1]
                    == f"{'en' if enabled else 'dis'}able_wobbling"
                )
            return _fake(bridge)

    names = [name for name, _ in asyncio.run(run()).commands]
    assert _wobbling_calls(names) == [f"{call}_wobbling" for call in expected]
    if expected:
        last = len(names) - 1 - names[::-1].index("disable_wobbling")
        assert names.index("media.start_playing") < names.index("enable_wobbling")
        assert last < names.index("media.stop_recording") < names.index("__exit__")
    assert bridge.wobbling is False


def test_failing_wobbling_enable_unwinds_the_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_enable = FakeReachyMini.enable_wobbling

    def boom(self: FakeReachyMini) -> None:
        original_enable(self)  # a delivered command can fail before acknowledgment
        raise RuntimeError("no wobbler")

    monkeypatch.setattr(FakeReachyMini, "enable_wobbling", boom)
    bridge = ReachyMiniBridge("fake")  # wobbling on by default
    robots: list[FakeReachyMini] = []
    original_enter = FakeReachyMini.__enter__

    def spy_enter(self: FakeReachyMini) -> FakeReachyMini:
        robots.append(self)
        return original_enter(self)

    monkeypatch.setattr(FakeReachyMini, "__enter__", spy_enter)

    async def run() -> None:
        async with bridge:
            pass

    with pytest.raises(RuntimeError, match="no wobbler"):
        asyncio.run(run())
    names = [name for name, _ in robots[0].commands]
    assert names.index("enable_wobbling") < names.index("disable_wobbling")
    assert "media.stop_playing" in names and names[-1] == "__exit__"
    assert bridge.wobbling is False
    with pytest.raises(BridgeError):
        _ = bridge.robot


# --- attention / gaze: opt-in, needing a detector (specs/core/bridge.md, specs/core/config.md) ----


def test_the_default_config_runs_no_detector_and_the_switches_refuse() -> None:
    """specs/vision/perception.md "Detectors": with `face_detection.detector` null nothing is
    detected and nothing tracks; the switches raise, and the session works otherwise."""
    bridge = ReachyMiniBridge("fake")
    assert bridge.face_detector is None

    async def run() -> tuple[FaceReport, str | None, bool, bool, list[str]]:
        async with bridge:
            await asyncio.sleep(0.2)
            report = bridge.faces.value
            with pytest.raises(ValueError, match=r"face_detection\.detector is null"):
                await bridge.start_head_tracking()
            with pytest.raises(ValueError, match=r"face_detection\.detector is null"):
                await bridge.set_face_detection(True)
            await bridge.set_face_detection(False)  # off is fine
            await bridge.stop_head_tracking()
            await bridge.set_motors_state("enabled")
            return (
                report,
                bridge.attention,
                bridge.tracking.enabled,
                bridge.face_detection,
                _command_names(bridge),
            )

    report, attention, tracking, detection, names = asyncio.run(run())
    assert report == FaceReport.inactive(None)
    assert (attention, tracking, detection) == (None, False, False)
    assert "enable_motors" in names and not any("tracking" in n for n in names)


_NOT_CALLABLE: Any = 42


@pytest.mark.parametrize(
    ("face_detection", "motion", "match"),
    [
        pytest.param(
            FaceDetectionSettings(),
            MotionSettings(tracking=TrackingSettings(enabled=True)),
            r"face_detection\.detector is null",
            id="tracking-without-a-detector",
        ),
        pytest.param(
            FaceDetectionSettings(enabled=True),
            MotionSettings(),
            r"face_detection\.detector is null",
            id="detection-without-a-detector",
        ),
        pytest.param(
            FaceDetectionSettings(detector="custom"),
            MotionSettings(),
            "no face detector is registered",
            id="custom-with-nothing-registered",
        ),
        pytest.param(
            FaceDetectionSettings(detector="custom", face_detector=_NOT_CALLABLE),
            MotionSettings(),
            "zero-argument callable",
            id="custom-not-callable",
        ),
    ],
)
def test_a_detection_config_entry_cannot_run_fails_before_anything_starts(
    face_detection: FaceDetectionSettings, motion: MotionSettings, match: str
) -> None:
    """A config assembled in code can say what `from_dict` refuses — a switch on with no
    detector, `custom` with nothing registered or a bad factory
    (specs/vision/perception.md "Custom detectors"): entry refuses it at the top of
    bring-up — no daemon, no robot."""
    robots: list[FakeReachyMini] = []

    def build(backend: str, **kw: object) -> FakeReachyMini:
        robots.append(FakeReachyMini())
        return robots[-1]

    bridge = ReachyMiniBridge(
        ReachyMiniConfig(backend="fake", face_detection=face_detection, motion=motion)
    )
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(bridge_module, "build_robot", build)
        with pytest.raises(ValueError, match=match):
            asyncio.run(bridge.start())
    assert robots == []  # nothing was built, nothing to unwind
    with pytest.raises(BridgeError):
        _ = bridge.robot
    assert bridge.faces.value == FaceReport.inactive(face_detection.detector)


class _BrokenFactory:
    """Callable, so registration accepts it; every build fails — a model that could not
    be loaded when the loop starts."""

    def __init__(self) -> None:
        self.builds = 0

    def __call__(self) -> _StubDetector:
        self.builds += 1
        raise OSError("no network: the model could not be downloaded")


def test_a_detector_that_cannot_be_built_fails_bring_up_and_unwinds() -> None:
    factory = _BrokenFactory()
    config = ReachyMiniConfig(
        backend="fake",
        face_detection=FaceDetectionSettings(
            detector="custom", enabled=True, face_detector=factory
        ),
    )
    robots: list[Any] = []
    real_build = bridge_module.build_robot

    def build(backend: str, **kw: object) -> Any:
        robot = real_build(backend, **kw)
        robots.append(robot)
        return robot

    bridge = ReachyMiniBridge(config)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(bridge_module, "build_robot", build)
        with pytest.raises(BridgeError, match="could not be built.*no network") as info:
            asyncio.run(bridge.start())
    assert isinstance(info.value.__cause__, OSError)
    assert (
        factory.builds == 1
    )  # built once, at the loop's start — never at registration
    (robot,) = robots
    assert robot.commands[-1][0] == "__exit__"  # everything started was unwound
    with pytest.raises(BridgeError):
        _ = bridge.robot
    assert bridge.faces.value == FaceReport.inactive("custom")


@pytest.mark.parametrize(
    "error",
    [
        pytest.param(OSError("no network: the model could not be downloaded"), id="os"),
        # A ValueError from the factory is a build failure too, never the caller's.
        pytest.param(ValueError("invalid model configuration"), id="value"),
    ],
)
def test_a_detector_that_cannot_be_built_leaves_a_switch_as_it_was(
    error: Exception,
) -> None:
    """specs/vision/perception.md "Building the detector": what the factory raises
    is a build failure whatever its type — a `BridgeError` chaining it — while only a
    build the loop cannot run is the caller's `ValueError`; the switches stay off and
    the session works."""
    config = _custom_config(_Scene([]), detection=False, tracking=False)

    def failing() -> Any:
        raise error

    async def run() -> tuple[BaseException | None, tuple[bool, bool, bool]]:
        async with ReachyMiniBridge(config) as bridge:
            await bridge.set_face_detector(failing)  # callable: accepted
            with pytest.raises(BridgeError, match=f"could not be built.*{error}"):
                await bridge.set_face_detection(True)
            detection = bridge.face_detection
            with pytest.raises(BridgeError, match="could not be built") as info:
                await bridge.start_head_tracking(focus=True)
            await bridge.set_motors_state("enabled")  # the session still works
            switches = (detection, bridge.tracking.enabled, bridge.tracking_focus)
            return info.value.__cause__, switches

    cause, switches = asyncio.run(run())
    assert cause is error
    assert switches == (False, False, False)


# --- attention (specs/core/bridge.md "Attention"), derived from the tracker -----------------


@pytest.fixture
def fast_attention(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(face_detection_module, "TRACK_LOST_S", 0.3)
    monkeypatch.setattr(head_tracking_module, "TRACKING_SWITCH_S", 0.15)
    monkeypatch.setattr(face_detection_module, "FACE_POLL_HZ", 20.0)


@pytest.mark.parametrize("score_threshold", [None, 0.8])
def test_the_configured_width_and_threshold_reach_the_shipped_detector(
    monkeypatch: pytest.MonkeyPatch, fast_faces: None, score_threshold: float | None
) -> None:
    """`face_detection.width` and `face_detection.score_threshold` are handed to the
    shipped detector's constructor (specs/vision/perception.md "Configuration"); the
    `target_fps` ceiling is test_face_detection's to pin."""
    scene = _Scene([_pixel_face(0.0)])
    built: list[tuple[int | None, float | None]] = []

    def shipped(
        width: int | None = None, score_threshold: float | None = None
    ) -> _StubDetector:
        built.append((width, score_threshold))
        return _StubDetector(scene)

    monkeypatch.setattr(face_detection_module, "_yunet_factory", shipped)
    config = ReachyMiniConfig(
        backend="fake",
        face_detection=FaceDetectionSettings(
            detector="yunet", enabled=True, width=640, score_threshold=score_threshold
        ),
    )

    async def run() -> None:
        async with ReachyMiniBridge(config) as bridge:
            await bridge.faces.wait_for(lambda r: bool(r.faces))

    asyncio.run(run())
    assert built == [(640, score_threshold)]


# --- the head tracking report (specs/motion/head_tracking.md "The head tracking report") ----


def _state(report: HeadTrackingReport) -> tuple[bool, bool, str | None, int | None]:
    return (report.active, report.focus, report.attention, report.track_id)


def test_the_head_tracking_report_wakes_on_each_change_of_state(
    fast_attention: None,
) -> None:
    """`bridge.head_tracking.changes()` wakes on tracking starting, engaging a face (its
    track_id, the one `bridge.faces` reports), a focus switch, the loss, and tracking
    stopping — each once, and never while the face merely moves; `bridge.attention`
    reads the same state."""
    scene = _Scene([])
    bridge = ReachyMiniBridge(_custom_config(scene, tracking=False))
    assert bridge.head_tracking.value == HeadTrackingReport.inactive()
    assert bridge.attention is None

    async def run() -> tuple[
        list[HeadTrackingReport], list[str | None], int, float, float
    ]:
        woken: list[HeadTrackingReport] = []
        attention: list[str | None] = []

        async def subscribe() -> None:
            # every change in order: the stop follows the loss within a loop step
            async for report in bridge.head_tracking.changes(every=True):
                woken.append(report)

        subscriber = asyncio.create_task(subscribe())
        await asyncio.sleep(0)
        async with bridge:
            await bridge.start_head_tracking()
            attention.append(bridge.attention)
            scene.show(0.0)
            await _until(lambda: bridge.attention == "engaged")  # once a person
            attention.append(bridge.attention)
            face_id = bridge.faces.value.faces[0].track_id
            ts_before = bridge.head_tracking.value.ts
            for x in (0.1, 0.2, 0.3):  # the face moves: fresh ts, no wake
                scene.show(x)
                await asyncio.sleep(0.15)
            ts_after = bridge.head_tracking.value.ts
            await bridge.start_head_tracking(focus=True)
            await asyncio.sleep(0.05)
            scene.hide()
            await _until(lambda: bridge.attention == "watching")  # they left
            attention.append(bridge.attention)
            await bridge.stop_head_tracking()
            attention.append(bridge.attention)
            await asyncio.sleep(0.05)
        await asyncio.sleep(0)
        subscriber.cancel()
        return woken, attention, face_id, ts_before, ts_after

    woken, attention, face_id, ts_before, ts_after = asyncio.run(run())
    assert attention == ["watching", "engaged", "watching", None]
    assert face_id >= 1
    assert [_state(r) for r in woken] == [
        (True, False, "watching", None),  # tracking started
        (True, False, "engaged", face_id),  # the face engaged
        (True, True, "engaged", face_id),  # focus switched
        (True, True, "watching", None),  # the loss
        (False, False, None, None),  # tracking stopped
    ]
    assert ts_after > ts_before
    assert bridge.head_tracking.value == HeadTrackingReport.inactive()


def test_the_head_tracking_report_outlives_sessions(fast_attention: None) -> None:
    """The observable is the bridge's: tracking on from the config publishes the active
    report at every entry and the inactive one at every exit, to the same subscriber."""
    bridge = ReachyMiniBridge(_custom_config(_Scene([])))
    assert bridge.tracking.enabled is True  # outside a session: the config's value

    async def run() -> list[tuple[bool, bool, str | None, int | None]]:
        woken: list[HeadTrackingReport] = []

        async def subscribe() -> None:
            async for report in bridge.head_tracking.changes():
                woken.append(report)

        subscriber = asyncio.create_task(subscribe())
        await asyncio.sleep(0)
        for _ in range(2):
            async with bridge:
                await asyncio.sleep(0.05)
            await asyncio.sleep(0)
        subscriber.cancel()
        return [_state(r) for r in woken]

    assert (
        asyncio.run(run())
        == [
            (True, False, "watching", None),
            (False, False, None, None),
        ]
        * 2
    )


def test_the_head_turns_toward_a_face_and_back_once_it_is_gone(
    fast_attention: None,
) -> None:
    """The whole pipeline on the fake: feed → stub detector → selection → report with
    the frame's pose → the tracker's aim → the motion loop's gaze layer."""
    scene = _Scene([_pixel_face(0.5, 0.0)])  # to the robot's right
    config = _custom_config(scene, idle="hold")

    async def run() -> tuple[float, float, float]:
        async with ReachyMiniBridge(config) as bridge:
            await bridge.set_motors_state("enabled")
            robot = _fake(bridge)
            await asyncio.sleep(1.5)
            # The stub's face never moves in the image, so the head keeps turning toward
            # it: the first clear turn says the direction, before it runs on.
            turned = next(
                yaw
                for head, _, _ in robot.targets
                if head is not None and abs(yaw := _yaw_deg(head)) > 5.0
            )
            tracker = bridge._tracker
            assert tracker is not None
            delay = tracker.delay_s
            scene.hide()
            await asyncio.sleep(0.3 + BLEND_S + 0.4)  # the loss, then the fade-out
            return turned, delay, _yaw_deg(robot.last_target[0])

    turned, delay, back = asyncio.run(run())
    assert turned < -5.0  # toward the face's side (negative yaw is to the right)
    # The fake's frames carry their capture pose, so the tracker aims against it exactly
    # and the delay — 0 by default — is never used (specs/motion/head_tracking.md "The aim").
    assert delay == 0.0
    assert abs(back) < 1.0


def test_stopping_tracking_hands_the_head_back_and_ignores_faces(
    fast_attention: None,
) -> None:
    config = _custom_config(_Scene([_pixel_face(0.5, 0.0)]), idle="hold")

    async def run() -> tuple[float, float]:
        async with ReachyMiniBridge(config) as bridge:
            await bridge.set_motors_state("enabled")
            robot = _fake(bridge)
            await asyncio.sleep(1.0)
            turned = _yaw_deg(robot.last_target[0])
            await bridge.stop_head_tracking()
            await asyncio.sleep(BLEND_S + 0.3)  # the face still shown
            return turned, _yaw_deg(robot.last_target[0])

    turned, after = asyncio.run(run())
    assert turned < -5.0
    assert abs(after) < 1e-6


def test_tracking_started_without_motors_aims_once_they_are_enabled(
    fast_attention: None,
) -> None:
    config = _custom_config(
        _Scene([_pixel_face(0.5, 0.0)]), idle="hold", tracking=False
    )

    async def run() -> tuple[int, float]:
        async with ReachyMiniBridge(config) as bridge:
            await bridge.start_head_tracking()  # motors disabled on the fake
            robot = _fake(bridge)
            await asyncio.sleep(0.3)
            sent = len(robot.targets)  # the loop is paused: nothing moves
            await bridge.set_motors_state("enabled")
            await asyncio.sleep(1.0)
            return sent, _yaw_deg(robot.last_target[0])

    sent, yaw = asyncio.run(run())
    assert sent == 0
    assert yaw < -5.0


# --- faces (specs/vision/perception.md) -----------------------------------------------


@pytest.fixture
def fast_faces(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(face_detection_module, "FACE_POLL_HZ", 20.0)
    monkeypatch.setattr(face_detection_module, "FACE_ABSENT_S", 0.15)


def test_faces_are_inactive_outside_a_session_and_active_inside(
    fast_faces: None,
) -> None:
    bridge = ReachyMiniBridge(_custom_config(_Scene([]), tracking=False))
    before = bridge.faces.value

    async def run() -> bool:
        async with bridge:
            await _until(lambda: bridge.faces.value.active)  # the first observation
            return bridge.faces.value.active

    inside = asyncio.run(run())
    assert before == FaceReport.inactive("custom")
    assert inside is True
    assert bridge.faces.value == FaceReport.inactive("custom")


def test_people_arrive_inside_a_session_and_leave_as_stopped_at_its_exit(
    fast_faces: None,
) -> None:
    """`bridge.people` (specs/vision/perception.md "The people present"): inactive
    outside a session; the stub's face arrives once confirmed under the track id
    `faces` names; the exit lets them leave as stopped and resets the report."""
    scene = _Scene([_pixel_face(0.2)])
    bridge = ReachyMiniBridge(_custom_config(scene, tracking=False))
    before = bridge.people.value

    async def run() -> tuple[PeopleReport, int]:
        async with bridge:
            report = await asyncio.wait_for(
                bridge.people.wait_for(lambda r: bool(r.people)), 3.0
            )
            return report, bridge.faces.value.faces[0].track_id

    present, face_id = asyncio.run(run())
    assert before == PeopleReport.inactive()
    assert present.active and [p.track_id for p in present.people] == [face_id]
    assert present.arrived == (face_id,)
    after = bridge.people.value
    assert (after.active, after.people) == (False, ())
    assert after.left == (PersonDeparture(face_id, "stopped"),)


def test_set_face_detection_off_without_tracking_stops_the_loop(
    fast_faces: None,
) -> None:
    scene = _Scene([])

    async def run() -> tuple[bool, bool, int, bool, int]:
        async with ReachyMiniBridge(_custom_config(scene, tracking=False)) as bridge:
            await asyncio.sleep(0.15)
            await bridge.set_face_detection(False)
            off = (bridge.face_detection, bridge.faces.value.active)
            calls = scene.calls
            await asyncio.sleep(0.3)
            idle_calls = scene.calls - calls  # the detector no longer runs
            await bridge.set_face_detection(True)
            # the run's first observation, published: the detector is called before the
            # report it produces reaches `faces`
            await _until(lambda: scene.calls > calls and bridge.faces.value.active)
            return *off, idle_calls, bridge.faces.value.active, scene.calls - calls

    switch, active, idle_calls, active_again, calls_again = asyncio.run(run())
    assert (switch, active) == (False, False)
    assert idle_calls == 0
    assert active_again is True and calls_again > 0


def test_set_face_detection_off_with_tracking_on_changes_nothing(
    fast_faces: None,
) -> None:
    async def run() -> tuple[bool, bool, int, int]:
        async with ReachyMiniBridge(_custom_config(_Scene([]))) as bridge:
            await bridge.set_motors_state("enabled")
            await _until(lambda: bridge.faces.value.active)  # the first observation
            before = len(_fake(bridge).commands)
            await bridge.set_face_detection(False)
            await asyncio.sleep(0.15)
            return (
                bridge.face_detection,
                bridge.faces.value.active,
                before,
                len(_fake(bridge).commands),
            )

    switch, active, before, after = asyncio.run(run())
    assert switch is False
    assert active is True  # the tracker still needs the loop
    assert after == before  # nothing sent to the daemon


def test_stopping_tracking_stops_a_loop_nobody_else_wants(fast_faces: None) -> None:
    config = _custom_config(_Scene([]), detection=False)

    async def run() -> tuple[bool, bool]:
        async with ReachyMiniBridge(config) as bridge:
            await bridge.set_motors_state("enabled")
            await _until(lambda: bridge.faces.value.active)  # the first observation
            running = bridge.faces.value.active
            await bridge.stop_head_tracking()
            return running, bridge.faces.value.active

    assert asyncio.run(run()) == (True, False)


# --- presence & breathing (motion loop) ---------------------------------------------


def test_presence_from_the_config_and_set_presence_reach_the_loop() -> None:
    config = ReachyMiniConfig(backend="fake", motion=MotionSettings(presence=False))

    async def run() -> tuple[int, int]:
        async with ReachyMiniBridge(config) as bridge:
            await bridge.set_motors_state("enabled")
            await asyncio.sleep(0.3)
            quiet = len(_fake(bridge).targets)  # presence off: nothing sent when idle
            await bridge.set_presence(True)
            await asyncio.sleep(0.3)
            return quiet, len(_fake(bridge).targets)

    quiet, idling = asyncio.run(run())
    assert quiet == 0
    assert idling > 0


def test_base_following_from_the_config_and_set_base_following_reach_the_loop(
    fast_attention: None,
) -> None:
    """The config's `motion.base_following` turns the base toward the followed face
    (specs/motion/motion.md "The body yaw"); `body_yaw_deg` reads where the loop sends
    it; `set_base_following` off eases it back to the front; outside a session the
    reading is 0 and the settings the config's. The stub's face is shown for a second
    only: at a fixed pixel it runs the aim away with the head, and a withdrawn aim
    leaves the base its last goal to settle on."""
    following = BaseFollowingSettings(enabled=True, deadband_deg=3.0, hold_s=30.0)
    scene = _Scene([])
    config = _custom_config(scene, idle="hold", base_following=following)

    async def run() -> tuple[float, float, float, float, bool]:
        async with ReachyMiniBridge(config) as bridge:
            assert bridge.base_following == following
            before_motors = bridge.body_yaw_deg
            await bridge.set_motors_state("enabled")
            robot = _fake(bridge)
            scene.show(0.5, 0.0)
            # the head turned toward the face and, the lag over, the turn has begun
            await _until(lambda: bridge.body_yaw_deg < -1.0, timeout=5.0)
            scene.hide()
            await asyncio.sleep(3.5)  # the aim withdrawn, the base settled on its goal
            turned = bridge.body_yaw_deg
            _, _, sent = robot.last_target
            with pytest.raises(ValueError, match="BaseFollowingSettings"):
                await bridge.set_base_following(True)  # type: ignore[arg-type]
            await bridge.set_base_following(replace(following, enabled=False))
            off = bridge.base_following.enabled
            await _until(
                lambda: abs(bridge.body_yaw_deg) < 1.0, timeout=8.0
            )  # eased back
            return before_motors, turned, math.degrees(sent), bridge.body_yaw_deg, off

    before_motors, turned, sent, back, off = asyncio.run(run())
    assert before_motors == 0.0
    assert turned < -3.0  # toward the face's side (negative yaw is to the right)
    assert turned == pytest.approx(sent, abs=2.0)  # what the loop sends, a tick stale
    assert off is False
    assert abs(back) < 1.0
    bridge = ReachyMiniBridge(config)
    assert bridge.body_yaw_deg == 0.0
    assert bridge.base_following == following
    with pytest.raises(BridgeError):
        asyncio.run(bridge.set_base_following(following))


def test_the_default_config_breathes() -> None:
    """The config's default idle reaches the loop; the breath's shape and the antennas'
    range are test_motion's to pin."""

    async def run() -> list[float]:
        async with ReachyMiniBridge("fake") as bridge:
            await bridge.set_motors_state("enabled")
            await asyncio.sleep(BLEND_S + 1.0)
            return _head_z(bridge)[-20:]

    z = asyncio.run(run())
    # 1 s into the first breath z has risen ~1.7 mm, from ~0.8 mm twenty ticks earlier
    assert max(z) - min(z) > 0.0005


def test_set_idle_hold_while_breathing_eases_to_neutral() -> None:
    async def run() -> list[float]:
        async with ReachyMiniBridge("fake") as bridge:
            await bridge.set_motors_state("enabled")
            await asyncio.sleep(1.0)
            before = len(_fake(bridge).targets)
            await bridge.set_idle("hold")
            # A fade-out (playing the breathing plan on, its offsets fading to zero) precedes
            # the neutral blend, so this settles a full BLEND_S later than a plain one.
            await asyncio.sleep(2 * BLEND_S + 0.2)
            return _head_z(bridge)[before:]

    z = asyncio.run(run())
    assert z
    assert all(v == pytest.approx(0.0, abs=1e-3) for v in z[-5:])
    assert max(abs(b - a) for a, b in itertools.pairwise(z)) < 0.003


class _Lift(IdleMove):
    """A custom idle move: the head held 8 mm above neutral."""

    def offsets(self, t: float) -> IdleOffsets:
        return IdleOffsets(z_mm=8.0)


def test_custom_idle_move_from_the_config_plays() -> None:
    config = ReachyMiniConfig(
        backend="fake", motion=MotionSettings(idle="custom", idle_move=_Lift)
    )
    bridge = ReachyMiniBridge(config)
    assert (bridge.idle, bridge.idle_move) == ("custom", _Lift)  # readable before entry

    async def run() -> list[float]:
        async with bridge:
            await bridge.set_motors_state("enabled")
            await asyncio.sleep(BLEND_S + 0.3)
            return _head_z(bridge)

    z = asyncio.run(run())
    assert z[-1] == pytest.approx(0.008, abs=1e-6)


def test_set_idle_move_and_set_idle_reach_the_loop() -> None:
    async def run() -> tuple[list[float], str, object]:
        async with ReachyMiniBridge("fake") as bridge:
            await bridge.set_motors_state("enabled")
            await bridge.set_idle_move(_Lift)  # stored while breathing plays
            await bridge.set_idle("custom")
            await asyncio.sleep(2 * BLEND_S + 0.4)
            return _head_z(bridge), bridge.idle, bridge.idle_move

    z, idle, idle_move = asyncio.run(run())
    assert z[-1] == pytest.approx(0.008, abs=1e-6)
    assert (idle, idle_move) == ("custom", _Lift)


def test_set_idle_rejects_an_unknown_mode() -> None:
    async def run() -> str:
        async with ReachyMiniBridge("fake") as bridge:
            with pytest.raises(ValueError, match="idle mode"):
                await bridge.set_idle("sleeping")
            return bridge.idle

    assert asyncio.run(run()) == "breathing"


def test_a_bad_idle_move_in_the_config_fails_bring_up() -> None:
    config = ReachyMiniConfig(
        backend="fake",
        motion=MotionSettings(idle="custom", idle_move=HoldMove),  # type: ignore[arg-type]
    )

    async def run() -> None:
        async with ReachyMiniBridge(config):
            pass

    with pytest.raises(ValueError, match="idle move"):
        asyncio.run(run())


# --- perception (camera): the feed (specs/vision/camera.md) ---------------------------------


async def _until(predicate: Callable[[], bool], timeout: float = 3.0) -> None:
    deadline = time.perf_counter() + timeout
    while not predicate():
        assert time.perf_counter() < deadline, "condition not met in time"
        await asyncio.sleep(0.005)


async def _first_frame(bridge: ReachyMiniBridge, timeout: float = 0.5) -> Any:
    deadline = time.perf_counter() + timeout
    while bridge.camera.latest() is None:
        assert time.perf_counter() < deadline, "no frame within the wait"
        await asyncio.sleep(0.005)
    return bridge.camera.latest()


def test_camera_publishes_the_fakes_frames_while_entered() -> None:
    bridge = ReachyMiniBridge("fake")
    camera = (
        bridge.camera
    )  # exists from construction: a consumer wires to it before entry
    assert camera.latest() is None

    async def run() -> Any:
        async with bridge:
            assert bridge.camera is camera  # the same object inside
            # the check at connect took the fake's first frame: the feed's first is the
            # next one, a frame period on — the rest of the wait is for a slow host
            return await _first_frame(bridge, timeout=5.0 / FAKE_FRAME_HZ)

    frame = asyncio.run(run())
    assert camera.latest() is None  # after exit: no frame from a camera that is gone
    assert frame.frame_id >= 1
    assert frame.image.shape == (48, 64, 3) and frame.image.dtype == np.uint8
    assert frame.image.min() != frame.image.max()  # real structure, not a constant


def test_camera_frames_carry_the_head_pose_at_their_time() -> None:
    config = ReachyMiniConfig(
        backend="fake",
        motion=MotionSettings(tracking=TrackingSettings(), presence=False),
    )
    turned = np.eye(4)
    turned[:3, :3] = [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]  # 90° yaw

    async def run() -> tuple[Any, Any]:
        async with ReachyMiniBridge(config) as bridge:
            first = await _first_frame(bridge)
            robot = _fake(bridge)
            robot.set_target(head=turned)  # the fake's head is now at this pose
            turned_at = time.perf_counter()

            def turned_frame() -> bool:
                frame = bridge.camera.latest()
                return frame is not None and frame.ts > turned_at + 1.0 / FAKE_FRAME_HZ

            await _until(turned_frame)  # a frame taken a whole period after the turn
            return first, bridge.camera.latest()

    first, later = asyncio.run(run())
    assert first.head_pose is not None and _yaw_deg(first.head_pose) == 0.0
    assert later.head_pose is not None
    assert _yaw_deg(later.head_pose) == pytest.approx(90.0)
    assert later.ts > first.ts


def test_camera_frame_ids_count_on_across_sessions() -> None:
    bridge = ReachyMiniBridge("fake")

    async def run() -> int:
        async with bridge:
            await _first_frame(bridge)
        async with bridge:
            frame = await _first_frame(bridge)
            return frame.frame_id

    assert asyncio.run(run()) >= 2


def test_camera_followers_run_through_the_session_and_a_cancel_owns_only_itself() -> (
    None
):
    """specs/vision/camera.md "Followers": `bridge.camera.frames()` follows the fake's
    frames (with their head pose) at its rate; it is a spanning verb under the
    cancellation contract — a cancelled follower ends promptly, the other follower,
    `latest()` and the session go on; every follower ends on its own at exit."""
    bridge = ReachyMiniBridge("fake")
    with pytest.raises(BridgeError, match="not running"):
        bridge.camera.frames()

    async def run() -> tuple[Any, list[int], list[int], Any]:
        async with bridge:
            first = await asyncio.wait_for(
                bridge.camera.wait_for(lambda f: f.head_pose is not None), 1.0
            )
            a: list[int] = []
            b: list[int] = []

            async def follow(into: list[int]) -> None:
                async for frame in bridge.camera.frames():
                    into.append(frame.frame_id)

            cancelled = asyncio.create_task(follow(a))
            keeper = asyncio.create_task(follow(b))
            await _until(lambda: len(a) >= 2)  # a couple of frames in (10 fps)
            cancelled.cancel()
            with pytest.raises(asyncio.CancelledError):
                await cancelled
            await _until(lambda: len(b) >= len(a) + 2)
            latest, b_then = bridge.camera.latest(), list(b)
        await asyncio.wait_for(keeper, 1.0)  # ended with the session
        return first, a, b_then, latest

    first, a, b, latest = asyncio.run(run())
    assert first.frame_id >= 1 and first.head_pose is not None
    assert len(a) >= 2 and a == sorted(
        set(a)
    )  # in order; consecutive only when the loop keeps up
    assert b[-1] > a[-1] and b == sorted(set(b))
    assert latest is not None and latest.frame_id >= b[-1]
    with pytest.raises(BridgeError, match="not running"):
        bridge.camera.frames()  # after exit: no follower on a camera that is gone


# --- faces: the custom detection source (specs/vision/perception.md) --------------------


# --- what the daemon reports (specs/daemon/daemon.md "What the daemon reports") ---------------

_SIM = SimCameraSettings(source="sim")
_WEBCAM_70 = SimCameraSettings(source="webcam", hfov_deg=70.0)
_WEBCAM_40 = SimCameraSettings(source="webcam", hfov_deg=40.0)
_CAMERA_SIM = {"source": "sim", "hfov_deg": None}
_CAMERA_WEBCAM_40 = {"source": "webcam", "hfov_deg": 40.0}


def _report(camera: object = _CAMERA_SIM, **fields: object) -> dict[str, object]:
    """A sim launcher's answer."""
    report: dict[str, object] = {
        "launcher": "sim",
        "camera": camera,
        "scene": "empty",
        "headless": True,
        "preload_datasets": True,
        "sim_displays": [],
    }
    return report | fields


def _no_route() -> urllib.error.HTTPError:
    return urllib.error.HTTPError("http://daemon", 404, "Not Found", Message(), None)


def _on_daemon(
    monkeypatch: pytest.MonkeyPatch,
    answer: object,
    *,
    engine: str = "AnalyticalKinematics",
) -> None:
    """A fake robot on a daemon answering `answer` (raised when it is an exception) on
    the launcher's route."""
    fake = FakeReachyMini()
    fake.client.kinematics_engine = engine
    monkeypatch.setattr(bridge_module, "build_robot", lambda backend, **kw: fake)

    def fetch(host: str, port: int, path: str) -> object:
        assert path == "/api/bridge/daemon"
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(robot_module, "fetch_daemon_json_at", fetch)


def _sim_on_camera(
    monkeypatch: pytest.MonkeyPatch, configured: SimCameraSettings, answer: object
) -> ReachyMiniConfig:
    _on_daemon(monkeypatch, answer)
    return ReachyMiniConfig(backend="sim", daemon=DaemonConfig(camera=configured))


def _session_warnings(
    config: ReachyMiniConfig, caplog: pytest.LogCaptureFixture
) -> tuple[CameraModel, DaemonInfo | None, list[str]]:
    """Run a session: the tracker's camera, `bridge.daemon`, the bridge's warnings."""

    async def run() -> tuple[CameraModel, DaemonInfo | None]:
        async with ReachyMiniBridge(config) as bridge:
            tracker = bridge._tracker
            assert tracker is not None
            return tracker.camera, bridge.daemon

    with caplog.at_level(logging.INFO, logger="reachy_mini_bridge.bridge"):
        camera, info = asyncio.run(run())
    records = [r for r in caplog.records if r.name == "reachy_mini_bridge.bridge"]
    assert sum("daemon: launcher" in r.getMessage() for r in records) == 1
    warnings = [r.getMessage() for r in records if r.levelno == logging.WARNING]
    return camera, info, warnings


@pytest.mark.parametrize(
    ("configured", "answer", "used", "warning"),
    [
        # Same as the config: the daemon's, quietly; a `sim` source's hfov plays no part.
        (_SIM, _report(), _SIM, None),
        (SimCameraSettings(source="sim", hfov_deg=50.0), _report(), _SIM, None),
        (_WEBCAM_40, _report(_CAMERA_WEBCAM_40), _WEBCAM_40, None),
        # Differs from the config: the daemon's, naming both.
        (
            _SIM,
            _report(_CAMERA_WEBCAM_40),
            _WEBCAM_40,
            "camera is webcam (40° hfov), the config says sim",
        ),
        (
            _WEBCAM_40,
            _report(),
            _SIM,
            "camera is sim, the config says webcam (40° hfov)",
        ),
        (
            _WEBCAM_70,
            _report(_CAMERA_WEBCAM_40),
            _WEBCAM_40,
            "camera is webcam (40° hfov), the config says webcam (70° hfov)",
        ),
        # A report that grew: what the bridge does not know is ignored.
        (_WEBCAM_40, _report(_CAMERA_WEBCAM_40, later=1), _WEBCAM_40, None),
        (
            _WEBCAM_40,
            _report({**_CAMERA_WEBCAM_40, "effective_hfov_deg": 38.0}),
            _WEBCAM_40,
            None,
        ),
        # Upstream's daemon, or an older launcher: the config's, as a matter of course.
        (_WEBCAM_70, _no_route(), _WEBCAM_70, None),
        # Unreachable, or a broken daemon: the config's, and the session starts.
        (_WEBCAM_70, urllib.error.URLError("refused"), _WEBCAM_70, "could not read"),
        (
            _WEBCAM_70,
            urllib.error.HTTPError("http://daemon", 500, "Boom", Message(), None),
            _WEBCAM_70,
            "could not read",
        ),
        (_WEBCAM_70, TimeoutError("timed out"), _WEBCAM_70, "could not read"),
        (_WEBCAM_70, ["webcam"], _WEBCAM_70, "could not read"),
        (_WEBCAM_70, {"launcher": "sim"}, _WEBCAM_70, "could not read"),
        (_WEBCAM_70, {"launcher": "mars"}, _WEBCAM_70, "could not read"),
        (_WEBCAM_70, _report({"hfov_deg": 40.0}), _WEBCAM_70, "could not read"),
        (
            _WEBCAM_70,
            _report({"source": "stereo", "hfov_deg": 40.0}),
            _WEBCAM_70,
            "could not read",
        ),
        (
            _WEBCAM_70,
            _report({"source": "webcam", "hfov_deg": None}),
            _WEBCAM_70,
            "could not read",
        ),
    ],
)
def test_the_tracker_uses_the_camera_the_daemon_reports(
    configured: SimCameraSettings,
    answer: object,
    used: SimCameraSettings,
    warning: str | None,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """One row of the spec's table per case: the session starts on the camera model of
    `used`, logs one line about the daemon and warns only when the spec says so."""
    config = _sim_on_camera(monkeypatch, configured, answer)
    camera, _, warnings = _session_warnings(config, caplog)
    expected = CameraModel.for_sim(used)
    assert camera.fixed == expected.fixed
    assert camera.K == pytest.approx(expected.K)
    assert len(warnings) == (0 if warning is None else 1)
    if warning is not None:
        assert warning in warnings[0]


def test_every_contradiction_lands_in_one_warning(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The engine, the camera, a named scene and a display turned on: one warning names
    them all, and `bridge.daemon` holds what the daemon said."""
    _on_daemon(
        monkeypatch,
        _report(_CAMERA_WEBCAM_40, scene="minimal", headless=False),
        engine="Placo",
    )
    config = ReachyMiniConfig(
        backend="sim",
        daemon=DaemonConfig(
            headless=False,
            scene="empty",
            sim_displays=SimDisplaySettings(robot_gaze=True),
        ),
    )
    _, info, warnings = _session_warnings(config, caplog)
    assert len(warnings) == 1
    for phrase in (
        "kinematics engine is Placo, the config says AnalyticalKinematics",
        "camera is webcam (40° hfov), the config says sim",
        "scene is minimal, the config says empty",
        "display(s) robot_gaze off",
    ):
        assert phrase in warnings[0]
    assert info == DaemonInfo(
        kinematics_engine="Placo",
        launcher="sim",
        camera=SimCameraSettings(source="webcam", hfov_deg=40.0),
        audio=SimAudioSettings(),
        scene="minimal",
        headless=False,
        preload_datasets=True,
        sim_displays=(),
    )


def test_what_a_session_ignores_warns_of_nothing(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A viewer daemon under the config's default `headless`, a scene and a display the
    config says nothing about, a scene file reported by its upstream name."""
    _on_daemon(
        monkeypatch,
        _report(
            scene="../../../tmp/run/scene",
            headless=False,
            preload_datasets=False,
            sim_displays=["camera_overlay"],
        ),
    )
    silent = ReachyMiniConfig(backend="sim")
    assert _session_warnings(silent, caplog)[2] == []
    caplog.clear()
    named = ReachyMiniConfig(backend="sim", daemon=DaemonConfig(scene="/x/scene.xml"))
    assert _session_warnings(named, caplog)[2] == []


def test_a_real_daemon_reports_its_engine_whoever_started_it(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """On upstream's own daemon the engine is known and the rest is not; the bridge's
    launcher adds its name. The camera stays the client's calibration."""
    for answer, launcher in ((_no_route(), None), ({"launcher": "real"}, "real")):
        _on_daemon(monkeypatch, answer, engine="Placo")
        _, info, warnings = _session_warnings(ReachyMiniConfig(backend="real"), caplog)
        assert info == DaemonInfo(kinematics_engine="Placo", launcher=launcher)
        assert len(warnings) == 1 and "kinematics engine is Placo" in warnings[0]
        caplog.clear()


def test_the_daemon_info_lasts_as_long_as_the_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _on_daemon(monkeypatch, _report())
    bridge = ReachyMiniBridge(ReachyMiniConfig(backend="sim"))
    assert bridge.daemon is None

    async def run() -> None:
        async with bridge:
            assert bridge.daemon is not None
            assert bridge.daemon.launcher == "sim"

    asyncio.run(run())
    assert bridge.daemon is None


def _audio_daemon(
    monkeypatch: pytest.MonkeyPatch, audio: dict[str, str | bool | None]
) -> types.ModuleType:
    """A sim daemon reporting ``audio``, the host's devices scripted, and a stand-in for
    upstream's client audio module recording what its lookup answers."""
    _on_daemon(monkeypatch, _report(audio=audio))
    names = {
        "Source": {"MacBook Pro Microphone": "mic-id", "BlackHole 2ch": "bh-in"},
        "Sink": {"MacBook Pro Speakers": "speakers-id", "BlackHole 2ch": "bh-out"},
    }

    def listing(direction: str) -> list[object]:
        return [SimpleNamespace(display_name=n) for n in names[direction]]

    def match(device: Any, direction: str, name: str) -> str | None:
        return (
            names[direction][device.display_name]
            if name in device.display_name
            else None
        )

    monkeypatch.setattr(audio_devices, "_list_devices", listing)
    monkeypatch.setattr(audio_devices, "_platform_id", match)
    module = types.ModuleType("fake_client_audio")
    module.get_audio_device = lambda device_type="Source": None  # type: ignore[attr-defined]

    class GStreamerAudio:  # upstream's client audio, its speaker sink builder
        def _build_audiosink_element(self) -> str:
            return "the host's speaker"

    GStreamerAudio.__module__ = "fake_client_audio"
    module.GStreamerAudio = GStreamerAudio  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "fake_client_audio", module)
    monkeypatch.setattr(bridge_module, "_CLIENT_AUDIO_MODULE", "fake_client_audio")
    return module


_LOCAL_SIM = ReachyMiniConfig(
    backend="sim", robot={"connection_mode": "network", "host": "127.0.0.1"}
)


def test_a_session_opens_the_audio_devices_its_daemon_reports(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """specs/audio/audio.md "The robot's audio devices": the bridge's own client opens what
    the daemon on this machine reports, for the whole session, and `bridge.daemon` says
    so; the config names no device."""
    module = _audio_daemon(
        monkeypatch, {"input_device": "BlackHole", "output_device": None}
    )

    async def run() -> tuple[object, object, DaemonInfo | None]:
        async with ReachyMiniBridge(_LOCAL_SIM) as bridge:
            return (
                module.get_audio_device("Source"),
                module.get_audio_device("Sink"),
                bridge.daemon,
            )

    source, sink, info = asyncio.run(run())
    assert (source, sink) == ("bh-in", None)  # the unnamed direction stays upstream's
    assert info is not None and info.audio == SimAudioSettings(input_device="BlackHole")
    assert (
        module.get_audio_device("Source") is None
    )  # upstream's again after the session


def test_a_session_discards_its_output_when_its_daemon_does(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """specs/audio/audio.md "The robot's audio devices": a daemon that discards its
    output has the bridge's own client discard too — no process of the session opens a
    speaker — while the microphone follows the report; the session log says so, and
    upstream's sink builder is back after the session."""
    module = _audio_daemon(
        monkeypatch,
        {"input_device": "BlackHole", "output_device": None, "discard_output": True},
    )
    caplog.set_level(logging.INFO, logger="reachy_mini_bridge")

    async def run() -> tuple[object, object, DaemonInfo | None]:
        async with ReachyMiniBridge(_LOCAL_SIM) as bridge:
            return (
                module.get_audio_device("Source"),
                module.GStreamerAudio._build_audiosink_element,
                bridge.daemon,
            )

    source, builder, info = asyncio.run(run())
    assert source == "bh-in"
    assert builder is audio_devices.discarding_sink
    assert info is not None and info.audio == SimAudioSettings(
        input_device="BlackHole", discard_output=True
    )
    assert "audio BlackHole / discarded" in caplog.text
    assert module.GStreamerAudio()._build_audiosink_element() == "the host's speaker"


def test_a_reported_device_this_host_does_not_have_fails_the_bring_up(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Never a silent fallback to the host's own microphone."""
    module = _audio_daemon(
        monkeypatch, {"input_device": "Loopback", "output_device": None}
    )
    bridge = ReachyMiniBridge(_LOCAL_SIM)
    with pytest.raises(audio_devices.AudioDeviceError, match="BlackHole 2ch"):
        asyncio.run(bridge.start())
    assert not bridge.running
    assert module.get_audio_device("Source") is None


def test_a_remote_daemon_s_devices_are_not_this_host_s(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The report is applied only on a daemon on this machine: a remote one's devices
    are its own, and the client gets its audio from it."""
    module = _audio_daemon(
        monkeypatch, {"input_device": "Loopback", "output_device": None}
    )
    remote = ReachyMiniConfig(
        backend="sim", robot={"connection_mode": "network", "host": "192.168.1.35"}
    )

    async def run() -> object:
        async with ReachyMiniBridge(remote):
            return module.get_audio_device("Source")

    assert asyncio.run(run()) is None


def test_no_face_markers_are_sent_to_a_daemon_without_the_display(
    displays_daemon: _DisplaysDaemon, monkeypatch: pytest.MonkeyPatch
) -> None:
    scene = _Scene([_pixel_face(0.4, 0.0)])
    _on_daemon(monkeypatch, _report(headless=False))

    async def run() -> None:
        config = _sim_with_face_markers(scene, displays_daemon.port)
        async with ReachyMiniBridge(config) as bridge:
            await _wait_until(lambda: bool(bridge.faces.value.faces))
            await asyncio.sleep(0.3)

    asyncio.run(run())
    assert displays_daemon.requests == []


def _settled_yaw(config: ReachyMiniConfig, x: float) -> float:
    """Where the head ends up in a `sim` session with a face shown at `x`."""
    scene = _Scene([_pixel_face(x)])
    config.face_detection = FaceDetectionSettings(
        detector="custom", enabled=True, face_detector=scene.detector
    )
    config.motion = MotionSettings(tracking=TrackingSettings(enabled=True), idle="hold")

    async def run() -> list[float]:
        async with ReachyMiniBridge(config) as bridge:
            await bridge.set_motors_state("enabled")
            await asyncio.sleep(2.5)

            def last_yaws() -> list[float]:
                heads = [h for h, _, _ in _fake(bridge).targets if h is not None]
                return [_yaw_deg(h) for h in heads[-30:]]

            # The head converges in ticks and detection frames: on a host whose timers
            # run long (CI's macOS runner) it can still be on its way after 2.5 s, so
            # the reading waits for the last 30 targets to be still. A head run away
            # by its own motion stops only at a limit, which the angle checks reject.
            deadline = time.perf_counter() + 7.5
            yaws = last_yaws()
            while max(yaws) - min(yaws) >= 0.5 and time.perf_counter() < deadline:
                await asyncio.sleep(0.1)
                yaws = last_yaws()
            return yaws

    yaws = asyncio.run(run())
    assert max(yaws) - min(yaws) < 0.5  # it settled: no feedback runs it away
    return yaws[-1]


def test_a_silent_config_on_a_webcam_daemon_tracks_with_a_fixed_camera(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The failure the report removes: a config saying nothing about a daemon running a
    40° webcam. The head settles at the angle that webcam sees the face at, the same
    as under a config that names it, instead of running on as a head-mounted camera."""
    silent = _sim_on_camera(monkeypatch, _SIM, _report(_CAMERA_WEBCAM_40))
    named = _sim_on_camera(monkeypatch, _WEBCAM_40, _report(_CAMERA_WEBCAM_40))
    yaw = _settled_yaw(silent, 0.5)
    seen_at = math.degrees(math.atan(math.tan(math.radians(20.0)) * 0.5))
    assert abs(yaw) == pytest.approx(seen_at, abs=2.0)
    assert yaw == pytest.approx(_settled_yaw(named, 0.5), abs=0.5)


# --- the sim's face markers (specs/daemon/sim_displays.md) ------------------------------------


class _DisplaysDaemon:
    """Stands in for the sim daemon's HTTP port: records every request's method, path
    and JSON body, and answers 200 — after `hold` is released, when a test holds it."""

    def __init__(self) -> None:
        self.requests: list[tuple[str, str, Any]] = []
        self.entered = threading.Event()
        self.hold = threading.Event()
        self.hold.set()
        daemon = self

        class Handler(BaseHTTPRequestHandler):
            def do_PUT(self) -> None:
                length = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(length))
                daemon.requests.append(("PUT", self.path, body))
                daemon.entered.set()
                daemon.hold.wait(5.0)
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"markers": 0}')

            def log_message(self, format: str, *args: Any) -> None:
                pass

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self._server.server_address[1]
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    def marker_sets(self) -> list[list[dict[str, Any]]]:
        return [body["markers"] for _, _, body in self.requests]

    def close(self) -> None:
        self.hold.set()
        self._server.shutdown()
        self._server.server_close()


def _sim_with_face_markers(
    scene: _Scene, port: int, *, face_markers: bool = True
) -> ReachyMiniConfig:
    """A `sim` session on a daemon somebody else runs at `port`, with the face markers
    display on and a stub detector standing in for the person."""
    return ReachyMiniConfig(
        backend="sim",
        robot={"host": "127.0.0.1", "port": port},
        daemon=DaemonConfig(
            headless=False, sim_displays=SimDisplaySettings(face_markers=face_markers)
        ),
        face_detection=FaceDetectionSettings(
            detector="custom", enabled=True, face_detector=scene.detector
        ),
        motion=MotionSettings(tracking=TrackingSettings(enabled=True), idle="hold"),
    )


@pytest.fixture
def displays_daemon(monkeypatch: pytest.MonkeyPatch) -> Any:
    """A `sim` bridge whose robot is the fake and whose daemon port is a recorder."""
    monkeypatch.setattr(
        bridge_module, "build_robot", lambda backend, **kw: FakeReachyMini()
    )
    daemon = _DisplaysDaemon()
    yield daemon
    daemon.close()


async def _wait_until(predicate: Callable[[], bool], timeout: float = 3.0) -> None:
    deadline = time.perf_counter() + timeout
    while not predicate():
        assert time.perf_counter() < deadline, "timed out"
        await asyncio.sleep(0.01)


def test_the_sim_session_sends_its_faces_to_the_viewer(
    displays_daemon: _DisplaysDaemon,
) -> None:
    """With `sim_displays.face_markers` on, a `sim` session sends each face report to
    the daemon's displays route: the face placed ahead on the side it is seen, marked
    as followed once the head follows it; an empty set once nobody is there; and
    nothing after the session stops."""
    scene = _Scene([_pixel_face(0.4, 0.0)])

    async def run() -> int:
        config = _sim_with_face_markers(scene, displays_daemon.port)
        async with ReachyMiniBridge(config) as bridge:
            sets = displays_daemon.marker_sets
            # The head converging onto the face: seconds of tracking, longer on a loaded
            # runner — a deadline on a condition, not a bound on its rate.
            await _wait_until(
                lambda: any(m and m[0]["followed"] for m in sets()), timeout=10.0
            )
            assert bridge.head_tracking.value.track_id is not None
            scene.hide()
            await _wait_until(lambda: sets()[-1] == [])
        stopped = len(displays_daemon.requests)
        await asyncio.sleep(0.2)
        return stopped

    stopped = asyncio.run(run())
    assert len(displays_daemon.requests) == stopped
    assert {(method, path) for method, path, _ in displays_daemon.requests} == {
        ("PUT", "/api/sim/displays/face_markers")
    }
    (marker,) = next(m for m in displays_daemon.marker_sets() if m)
    x, y, _ = marker["pos"]
    # Seen to the image's right of a camera looking along +x: ahead, at negative y.
    assert x > 0.1 and y < -0.02
    assert marker["label"].isdigit()  # the face's track id
    # The rendered eye camera looks at the test scene's portrait: its box height.
    assert marker["size"][1] == pytest.approx(FACE_BOX_HEIGHT_M)


def test_no_face_markers_are_sent_with_the_display_off(
    displays_daemon: _DisplaysDaemon,
) -> None:
    scene = _Scene([_pixel_face(0.4, 0.0)])

    async def run() -> None:
        config = _sim_with_face_markers(scene, displays_daemon.port, face_markers=False)
        async with ReachyMiniBridge(config) as bridge:
            await _wait_until(lambda: len(bridge.faces.value.faces) == 1)
            await asyncio.sleep(0.2)

    asyncio.run(run())
    assert displays_daemon.requests == []


def test_stopping_the_session_mid_request_leaves_it_usable(
    displays_daemon: _DisplaysDaemon,
) -> None:
    """The daemon holding a face-markers request does not hold the session: `stop()`
    returns without waiting for it, and the same bridge starts and sends again."""
    scene = _Scene([_pixel_face(0.4, 0.0)])
    bridge = ReachyMiniBridge(_sim_with_face_markers(scene, displays_daemon.port))

    async def run() -> float:
        displays_daemon.hold.clear()
        await bridge.start()
        await _wait_until(displays_daemon.entered.is_set)
        started = time.perf_counter()
        await bridge.stop()
        took = time.perf_counter() - started
        displays_daemon.hold.set()
        before = len(displays_daemon.requests)
        async with bridge:
            await _wait_until(lambda: len(displays_daemon.requests) > before)
        return took

    took = asyncio.run(run())
    assert took < 2.0  # the daemon would have held the request for 5 s
    assert not bridge.running


class _Scene:
    """What a stub detector sees: pixel faces on the fake's 64x48 frame, shown and
    hidden by a test as a person would step in front of the robot and leave."""

    def __init__(self, faces: list[PixelFace]) -> None:
        self.faces = faces
        self.calls = 0
        self.raises = False  # a detector failing on every frame: no observation at all
        # The factory: one object, so identity checks on `bridge.face_detector` hold.
        self.detector: Callable[[], _StubDetector] = lambda: _StubDetector(self)

    def show(self, x: float = 0.0, y: float = 0.0) -> None:
        self.faces[:] = [_pixel_face(x, y)]

    def hide(self) -> None:
        self.faces.clear()


class _StubDetector:
    def __init__(self, scene: _Scene) -> None:
        self._scene = scene

    def detect(self, frame_bgr: npt.NDArray[np.uint8], ts: float) -> list[PixelFace]:
        self._scene.calls += 1
        if self._scene.raises:
            raise RuntimeError("model crashed")
        return list(self._scene.faces)


def _pixel_face(x_norm: float, y_norm: float = 0.0) -> PixelFace:
    """A face whose nose sits at the normalised (x, y) of the fake's frame."""
    u = (x_norm + 1.0) / 2.0 * 63
    v = (y_norm + 1.0) / 2.0 * 47
    return PixelFace(bbox=(u - 5, v - 8, 10, 16), nose=(u, v))


def _custom_config(
    scene: _Scene | _ProjectingScene | None, *, detection: bool = True, **motion: Any
) -> ReachyMiniConfig:
    """A fake with a stub detector registered through the `custom` path — the fake's
    stand-in for a person (specs/vision/perception.md "`fake` backend support"); detection
    and tracking on unless told otherwise."""
    tracking = motion.pop("tracking", True)
    if not isinstance(tracking, TrackingSettings):
        tracking = TrackingSettings(enabled=tracking)
    motion["tracking"] = tracking
    # The stub's face sits at a fixed pixel whatever the head does, so an aim built on
    # it runs away with the head; the base stays on the front unless a test says
    # otherwise (specs/motion/motion.md "The body yaw" is test_motion's to pin).
    motion.setdefault("base_following", BaseFollowingSettings(enabled=False))
    return ReachyMiniConfig(
        backend="fake",
        face_detection=FaceDetectionSettings(
            detector="custom",
            enabled=detection,
            face_detector=None if scene is None else scene.detector,
        ),
        motion=MotionSettings(**motion),
    )


async def _wait_for_face_x(
    bridge: ReachyMiniBridge, x: float, timeout: float = 1.0
) -> None:
    deadline = time.perf_counter() + timeout
    while True:
        faces = bridge.faces.value.faces
        if faces and abs(faces[0].x - x) < 0.02:
            return
        assert time.perf_counter() < deadline, f"no face at x={x}: {bridge.faces.value}"
        await asyncio.sleep(0.01)


def test_a_custom_config_enters_and_reports_the_stubs_faces() -> None:
    scene = _Scene([_pixel_face(0.5, -0.25)])

    async def run() -> tuple[FaceReport, list[str], int]:
        async with ReachyMiniBridge(_custom_config(scene, tracking=False)) as bridge:
            assert bridge.face_detector is scene.detector
            await _wait_for_face_x(bridge, 0.5)
            await _until(lambda: scene.calls >= 4)  # once per frame: it keeps running
            return bridge.faces.value, _command_names(bridge), scene.calls

    report, commands, calls = asyncio.run(run())
    face = report.faces[0]
    assert (report.source, report.active) == ("custom", True)
    assert face.y == pytest.approx(-0.25) and face.size == pytest.approx(16 / 48)
    assert report.head_pose is not None  # the frame's, on the fake
    assert not any(c.endswith("head_tracking") for c in commands)
    assert calls >= 4  # once per frame, frame after frame (waited for, not timed)


def test_set_face_detector_swaps_detectors_mid_session() -> None:
    left, right = _Scene([_pixel_face(-0.5)]), _Scene([_pixel_face(0.5)])

    async def run() -> tuple[int, Any]:
        async with ReachyMiniBridge(_custom_config(left, tracking=False)) as bridge:
            await _wait_for_face_x(bridge, -0.5)
            await bridge.set_face_detector(right.detector)
            await _wait_for_face_x(bridge, 0.5, timeout=2.5 / FAKE_FRAME_HZ)
            bad: Any = 42  # not callable: refused at registration
            with pytest.raises(ValueError, match="zero-argument callable"):
                await bridge.set_face_detector(bad)
            assert bridge.face_detector is right.detector  # the bad one left it alone
            calls_left = left.calls
            await asyncio.sleep(3.0 / FAKE_FRAME_HZ)
            assert left.calls == calls_left  # the old detector is never called again
            with pytest.raises(ValueError, match="cannot be cleared"):
                await bridge.set_face_detector(None)  # the loop runs it
            assert bridge.face_detector is right.detector
            await bridge.set_face_detection(False)  # nobody needs faces now
            await bridge.set_face_detector(None)  # cleared
            await asyncio.sleep(0.05)
            return left.calls, bridge.faces.value

    _calls, value = asyncio.run(run())
    assert value.active is False


# --- the modes outside a session: the config's values (specs/core/bridge.md) ----------


_CONFIGURED_SCENE, _OTHER_SCENE = _Scene([]), _Scene([])


async def _set_custom_idle(bridge: ReachyMiniBridge) -> None:
    await bridge.set_idle_move(_Lift)
    await bridge.set_idle("custom")


@pytest.mark.parametrize(
    ("config", "read", "change", "changed"),
    [
        pytest.param(
            ReachyMiniConfig(backend="fake", motion=MotionSettings(presence=False)),
            lambda b: b.presence,
            lambda b: b.set_presence(True),
            True,
            id="presence",
        ),
        pytest.param(
            ReachyMiniConfig(backend="fake", motion=MotionSettings(idle="hold")),
            lambda b: (b.idle, b.idle_move),
            _set_custom_idle,
            ("custom", _Lift),
            id="idle",
        ),
        pytest.param(
            _custom_config(_Scene([]), detection=False, tracking=False),
            lambda b: b.face_detection,
            lambda b: b.set_face_detection(True),
            True,
            id="face_detection",
        ),
        pytest.param(
            _custom_config(_Scene([])),
            lambda b: b.tracking.enabled,
            lambda b: b.stop_head_tracking(),
            False,
            id="tracking",
        ),
        pytest.param(
            _custom_config(_CONFIGURED_SCENE, tracking=False),
            lambda b: b.face_detector,
            lambda b: b.set_face_detector(_OTHER_SCENE.detector),
            _OTHER_SCENE.detector,
            id="face_detector",
        ),
    ],
)
def test_a_mode_reads_the_config_outside_a_session_and_resets_to_it_on_exit(
    config: ReachyMiniConfig,
    read: Callable[[ReachyMiniBridge], object],
    change: Callable[[ReachyMiniBridge], Awaitable[None]],
    changed: object,
) -> None:
    bridge = ReachyMiniBridge(config)
    configured = read(bridge)
    assert configured != changed

    async def run() -> tuple[object, object]:
        async with bridge:
            at_entry = read(bridge)
            await change(bridge)
            return at_entry, read(bridge)

    at_entry, inside = asyncio.run(run())
    assert at_entry == configured
    assert inside == changed
    assert read(bridge) == configured


# --- the lifecycle pair (specs/core/bridge.md "Lifecycle") ----------------------------


def _lifecycle_names(robot: FakeReachyMini) -> list[str]:
    return [name for name, _ in robot.commands if name != "set_target"]


def test_start_and_stop_are_the_block() -> None:
    """The pair and `async with` run the same session: the same commands reach the
    robot in the same order, wobbling is off at the end, the modes are the config's."""

    async def block() -> tuple[list[str], bool, bool]:
        async with ReachyMiniBridge("fake") as bridge:
            await bridge.set_presence(False)
            robot = _fake(bridge)
        return _lifecycle_names(robot), bridge.wobbling, bridge.presence

    async def pair() -> tuple[list[str], bool, bool]:
        bridge = ReachyMiniBridge("fake")
        await bridge.start()
        await bridge.set_presence(False)
        robot = _fake(bridge)
        await bridge.stop()
        return _lifecycle_names(robot), bridge.wobbling, bridge.presence

    names_block, wobbling_block, presence_block = asyncio.run(block())
    names_pair, wobbling_pair, presence_pair = asyncio.run(pair())
    assert names_pair == names_block
    assert "disable_wobbling" in names_pair and names_pair[-1] == "__exit__"
    assert (
        (wobbling_pair, presence_pair)
        == (wobbling_block, presence_block)
        == (False, True)
    )


def test_stop_before_start_is_a_noop(monkeypatch: pytest.MonkeyPatch) -> None:
    builds: list[str] = []

    def build(backend: str, **opts: object) -> FakeReachyMini:
        builds.append(backend)
        return FakeReachyMini()

    monkeypatch.setattr(bridge_module, "build_robot", build)
    bridge = ReachyMiniBridge("fake")
    asyncio.run(bridge.stop())
    assert bridge.running is False and builds == []


def test_stop_then_start_is_a_second_session_on_the_same_object() -> None:
    bridge = ReachyMiniBridge("fake")
    faces, camera = bridge.faces, bridge.camera

    async def run() -> tuple[str, bool]:
        await bridge.start()
        first = _fake(bridge)
        await bridge.stop()
        await bridge.start()
        second = _fake(bridge)
        await bridge.set_motors_state("enabled")
        state = await bridge.get_motors_state()
        await bridge.stop()
        return state, first is second

    state, same_robot = asyncio.run(run())
    assert state == "enabled" and same_robot is False  # a fresh robot per session
    assert bridge.faces is faces and bridge.camera is camera  # the same objects across
    assert bridge.running is False


# --- the detector built once, and only when someone needs faces --------------------------


def test_the_custom_factory_is_called_once_per_start_on_a_worker() -> None:
    scene = _Scene([])
    built: list[int] = []

    def factory() -> _StubDetector:
        built.append(threading.get_ident())
        return _StubDetector(scene)

    async def run() -> tuple[int, int, int, int]:
        config = _custom_config(scene, detection=False, tracking=False)
        async with ReachyMiniBridge(config) as bridge:
            await bridge.set_face_detector(factory)
            registered = len(built)
            await asyncio.sleep(0.05)
            idle = len(built)  # nobody needs faces: nothing is built
            await bridge.start_head_tracking()
            await asyncio.sleep(0.05)
            started = len(built)
            await bridge.stop_head_tracking()
            await bridge.set_face_detection(True)
            await asyncio.sleep(0.05)
            return registered, idle, started, len(built)

    assert asyncio.run(run()) == (0, 0, 1, 2)
    assert threading.get_ident() not in built  # on a worker thread, never the loop's


def test_a_factory_result_without_detect_fails_entry_and_the_verbs_alike() -> None:
    class NoDetect:
        pass

    no_detect: Any = (
        NoDetect  # callable, so the type checker and the check both pass it
    )
    config = ReachyMiniConfig(
        backend="fake",
        face_detection=FaceDetectionSettings(
            detector="custom", enabled=True, face_detector=no_detect
        ),
    )
    with pytest.raises(ValueError, match="NoDetect has no callable `detect"):
        asyncio.run(ReachyMiniBridge(config).start())

    async def run() -> tuple[bool, bool, bool]:
        config = _custom_config(_Scene([]), detection=False, tracking=False)
        async with ReachyMiniBridge(config) as bridge:
            await bridge.set_face_detector(no_detect)  # callable: accepted
            with pytest.raises(ValueError, match="no callable `detect"):
                await bridge.start_head_tracking()
            with pytest.raises(ValueError, match="no callable `detect"):
                await bridge.set_face_detection(True)
            await bridge.set_motors_state("enabled")  # the session still works
            return (
                bridge.tracking.enabled,
                bridge.face_detection,
                bridge.faces.value.active,
            )

    assert asyncio.run(run()) == (False, False, False)


def test_clearing_the_custom_detector_while_tracking_is_refused(
    fast_faces: None,
) -> None:
    scene = _Scene([_pixel_face(0.3)])

    async def run() -> tuple[
        str | None, tuple[bool, bool, str | None, bool], Any, bool
    ]:
        async with ReachyMiniBridge(_custom_config(scene, detection=False)) as bridge:
            await _wait_for_face_x(bridge, 0.3)
            await _until(lambda: bridge.attention == "engaged")  # once a person
            engaged = bridge.attention
            with pytest.raises(
                ValueError, match="stop head tracking and face detection"
            ):
                await bridge.set_face_detector(None)
            kept = (
                bridge.tracking.enabled,
                bridge.face_detector is scene.detector,
                bridge.attention,
                bridge.faces.value.active,
            )
            await bridge.stop_head_tracking()
            await bridge.set_face_detector(None)  # nobody needs faces: cleared
            with pytest.raises(ValueError, match="no face detector is registered"):
                await bridge.start_head_tracking()
            return engaged, kept, bridge.face_detector, bridge.tracking.enabled

    engaged, kept, cleared, tracking = asyncio.run(run())
    assert engaged == "engaged"
    assert kept == (True, True, "engaged", True)
    assert cleared is None and tracking is False


# --- a silent detector: the loss by time, the inactive report empty ------------------------


def test_a_silent_detector_releases_the_head_reads_inactive_and_re_engages(
    monkeypatch: pytest.MonkeyPatch, fast_attention: None
) -> None:
    """The detector fails on every frame, so no observation reaches the tracks at all:
    the person stands and the head holds on them until FACE_SOURCE_DOWN_S, when the loop
    reads its detector down — the report inactive and empty, the people leaving, the aim
    withdrawn — and the head re-engages once observations return."""
    monkeypatch.setattr(face_detection_module, "FACE_SOURCE_DOWN_S", 0.8)
    scene = _Scene([_pixel_face(0.5)])

    async def run() -> tuple[
        tuple[str | None, float], tuple[str | None, bool], FaceReport, float, str | None
    ]:
        async with ReachyMiniBridge(_custom_config(scene, idle="hold")) as bridge:
            await bridge.set_motors_state("enabled")
            # Each step waits for its outcome rather than a fixed time, so a slow machine
            # only makes the run longer; a step that never comes fails the wait.
            await _until(
                lambda: (
                    bridge.attention == "engaged"
                    and _yaw_deg(_fake(bridge).last_target[0]) < -5.0
                ),
                5.0,
            )
            engaged = (bridge.attention, _yaw_deg(_fake(bridge).last_target[0]))
            scene.raises = True
            await asyncio.sleep(0.5)  # past TRACK_LOST_S (0.3), before the source-down
            held = (bridge.attention, bridge.faces.value.active)
            await _until(
                lambda: not bridge.faces.value.active, 5.0
            )  # FACE_SOURCE_DOWN_S
            down = bridge.faces.value
            # The gaze layer fades out onto the neutral hold.
            await _until(lambda: abs(_yaw_deg(_fake(bridge).last_target[0])) < 1.0, 5.0)
            released = _yaw_deg(_fake(bridge).last_target[0])
            scene.raises = False
            await _until(lambda: bridge.attention == "engaged", 5.0)
            return engaged, held, down, released, bridge.attention

    engaged, held, down, released, again = asyncio.run(run())
    assert engaged[0] == "engaged" and engaged[1] < -5.0
    assert held == ("engaged", True)  # no observation: no evidence they left
    assert down == FaceReport.inactive("custom")  # no stale face while nobody looks
    assert abs(released) < 1.0
    assert again == "engaged"


# --- the modes outside a session (specs/core/bridge.md: no side effect on a failed call)


def test_set_presence_outside_a_session_raises_and_changes_nothing() -> None:
    bridge = ReachyMiniBridge("fake")
    with pytest.raises(BridgeError):
        asyncio.run(bridge.set_presence(False))
    assert bridge.presence is True  # the config's value, untouched by the failed call

    async def run() -> tuple[bool, int]:
        async with bridge:
            await bridge.set_motors_state("enabled")
            await asyncio.sleep(0.3)
            return bridge.presence, len(_fake(bridge).targets)

    presence, targets = asyncio.run(run())
    assert presence is True and targets > 0  # the next session idles: presence on


# --- one say at a time, the newest wins (specs/audio/audio.md "TTS out") -----------------


class _SecondSynth:
    """A SpeechSynthesizer whose utterance is one second of tone, synthesized at once."""

    sample_rate = 16000

    async def synthesize(self, text: str) -> AsyncIterator[npt.NDArray[np.float32]]:
        yield np.full(16000, 0.1, dtype=np.float32)


def test_a_new_say_interrupts_the_one_playing_and_the_session_plays_on() -> None:
    """The bridge's `say` surfaces the media session's interrupt; its timing and flush
    are test_audio's to pin."""

    async def run() -> list[str]:
        async with ReachyMiniBridge("fake", synthesizer=_SecondSynth()) as bridge:
            first = asyncio.create_task(bridge.say("first"))
            while "media.push_audio_sample" not in _command_names(bridge):
                await asyncio.sleep(0)
            second = asyncio.create_task(bridge.say("second", _ToneSynth()))
            with pytest.raises(SpeechInterruptedError):
                await first
            await second
            return _command_names(bridge)

    names = asyncio.run(run())
    assert names.count("audio.clear_player") == 1  # the first's audio flushed, once


def _pushed(bridge: ReachyMiniBridge) -> list[int]:
    return [
        args["frames"]
        for name, args in _fake(bridge).commands
        if name == "media.push_audio_sample"
    ]


async def _audio_chunks(
    *frames: int, then_stall: bool = False
) -> AsyncIterator[npt.NDArray[np.float32]]:
    for count in frames:
        yield np.full(count, 0.1, dtype=np.float32)
    if then_stall:
        await asyncio.Event().wait()


def test_play_audio_needs_a_session_and_no_synthesizer() -> None:
    samples = np.full(1600, 0.1, dtype=np.float32)  # 0.1 s at 16 kHz

    async def run() -> tuple[float, list[int]]:
        bridge = ReachyMiniBridge("fake")  # no `tts` block, no synthesizer
        with pytest.raises(BridgeError):
            await bridge.play_audio(samples, 16000)
        async with bridge:
            start = time.perf_counter()
            await bridge.play_audio(samples, 16000)
            await bridge.play_audio_stream(_audio_chunks(800, 800), 16000)
            return time.perf_counter() - start, _pushed(bridge)

    elapsed, pushed = asyncio.run(run())
    assert pushed == [1600, 800, 800]
    assert elapsed >= 0.2  # each call returned once its audio had been heard


@pytest.mark.parametrize("verb", ["play_audio", "play_audio_stream"])
def test_cancelling_play_audio_stops_the_audio_and_the_session_plays_on(
    verb: str,
) -> None:
    async def run() -> tuple[float, list[str], list[int]]:
        async with ReachyMiniBridge("fake") as bridge:
            if verb == "play_audio":
                call = bridge.play_audio(np.full(16000, 0.1, dtype=np.float32), 16000)
            else:
                call = bridge.play_audio_stream(
                    _audio_chunks(16000, then_stall=True), 16000
                )
            task = asyncio.create_task(call)
            while not _pushed(bridge):
                await asyncio.sleep(0)
            await asyncio.sleep(0.05)  # mid-flight: one second of audio is queued
            start = time.perf_counter()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            stopped_in = time.perf_counter() - start
            await bridge.say("after", _ToneSynth())
            return stopped_in, _command_names(bridge), _pushed(bridge)

    stopped_in, names, pushed = asyncio.run(run())
    assert stopped_in < 0.2
    flush = names.index("audio.clear_player")
    assert names.index("media.push_audio_sample") < flush  # the queued audio, flushed
    assert pushed == [16000, 400]  # and the say after it played


def test_a_say_takes_the_slot_from_play_audio_which_raises_the_audio_error() -> None:
    async def run() -> list[str]:
        async with ReachyMiniBridge("fake") as bridge:
            audio = asyncio.create_task(
                bridge.play_audio(np.full(16000, 0.1, dtype=np.float32), 16000)
            )
            while not _pushed(bridge):
                await asyncio.sleep(0)
            await bridge.say("now", _ToneSynth())
            with pytest.raises(AudioInterruptedError) as interrupted:
                await audio
            assert not isinstance(interrupted.value, SpeechInterruptedError)
            return _command_names(bridge)

    names = asyncio.run(run())
    assert names.count("audio.clear_player") == 1


@pytest.mark.parametrize("state", ["disabled", "gravity_compensation"])
def test_motor_pause_stops_emotion_sound_before_its_failure(state: str) -> None:
    async def run() -> None:
        async with ReachyMiniBridge("fake") as bridge:
            robot = _fake(bridge)
            await bridge.set_motors_state("enabled")
            emotion = asyncio.create_task(bridge.play_emotion("happy"))
            await _wait_until(lambda: "media.play_sound" in _command_names(bridge))
            await bridge.set_motors_state(state)
            with pytest.raises(BridgeError, match="motors left"):
                await emotion
            assert "media.stop_sound" in _command_names(bridge)
            count = len(robot.targets)
            await asyncio.sleep(0.05)
            assert len(robot.targets) == count
            await bridge.set_motors_state("enabled")
            await bridge.play_emotion("sad")

    asyncio.run(run())


def test_shutdown_stops_emotion_sound_before_media_and_allows_restart(
    caplog: pytest.LogCaptureFixture,
) -> None:
    async def run() -> None:
        bridge = ReachyMiniBridge("fake")
        await bridge.start()
        robot = _fake(bridge)
        await bridge.set_motors_state("enabled")
        emotion = asyncio.create_task(bridge.play_emotion("happy"))
        await _wait_until(lambda: "media.play_sound" in _command_names(bridge))
        await bridge.stop()
        with pytest.raises(asyncio.CancelledError):
            await emotion
        names = [name for name, _ in robot.commands]
        assert names.index("media.stop_sound") < names.index("media.stop_playing")
        assert not bridge.running
        async with bridge:
            await bridge.say("still works", _ToneSynth())

    asyncio.run(run())
    assert "could not stop the emotion's sound" not in caplog.text
    assert "could not restore wobbling" not in caplog.text


def test_motor_pause_spares_a_sound_replacing_the_emotion(tmp_path: Path) -> None:
    async def run() -> None:
        async with ReachyMiniBridge("fake") as bridge:
            await bridge.set_motors_state("enabled")
            emotion = asyncio.create_task(bridge.play_emotion("happy"))
            await _wait_until(lambda: "media.play_sound" in _command_names(bridge))
            sound = asyncio.create_task(bridge.play_sound(str(_wav(tmp_path, 0.15))))
            await _wait_until(
                lambda: _command_names(bridge).count("media.play_sound") == 2
            )
            await bridge.set_motors_state("disabled")
            with pytest.raises(BridgeError):
                await emotion
            await sound
            assert "media.stop_sound" not in _command_names(bridge)
            await bridge.say("speaker works", _ToneSynth())

    asyncio.run(run())


def test_motor_pause_stops_emotion_sound_without_flushing_concurrent_speech() -> None:
    async def run() -> None:
        first_chunk, continue_speech = asyncio.Event(), asyncio.Event()

        class Synth:
            sample_rate = 16000

            async def synthesize(
                self, text: str
            ) -> AsyncIterator[npt.NDArray[np.float32]]:
                yield np.full(400, 0.2, dtype=np.float32)
                first_chunk.set()
                await continue_speech.wait()
                yield np.full(800, 0.3, dtype=np.float32)

        async with ReachyMiniBridge("fake") as bridge:
            await bridge.set_motors_state("enabled")
            emotion = asyncio.create_task(bridge.play_emotion("happy"))
            await _wait_until(lambda: "media.play_sound" in _command_names(bridge))
            speech = asyncio.create_task(bridge.say("keep speaking", Synth()))
            try:
                await asyncio.wait_for(first_chunk.wait(), 2)
                await bridge.set_motors_state("disabled")
                with pytest.raises(BridgeError, match="motors left"):
                    await emotion
                assert "media.stop_sound" in _command_names(bridge)
                continue_speech.set()
                await asyncio.wait_for(speech, 2)
                frames = [
                    data["frames"]
                    for name, data in _fake(bridge).commands
                    if name == "media.push_audio_sample"
                ]
                assert frames == [400, 800]
                assert "audio.clear_player" not in _command_names(bridge)
            finally:
                continue_speech.set()
                speech.cancel()
                await asyncio.gather(speech, return_exceptions=True)

    asyncio.run(run())


class _OwnedFaceDetector:
    def __init__(self, x: float = 0) -> None:
        self.closed = 0
        self.x = x

    def detect(self, frame_bgr: npt.NDArray[np.uint8], ts: float) -> list[PixelFace]:
        assert not self.closed
        return [_pixel_face(self.x)]

    def close(self) -> None:
        self.closed += 1


@pytest.mark.parametrize("phase", ["start", "enable", "replacement"])
def test_cancelled_detector_construction_is_closed_and_session_recovers(
    phase: str,
) -> None:
    async def run() -> None:
        started, release = threading.Event(), threading.Event()
        built: list[_OwnedFaceDetector] = []

        def held_factory() -> _OwnedFaceDetector:
            started.set()
            assert release.wait(5)
            detector = _OwnedFaceDetector()
            built.append(detector)
            return detector

        originals: list[_OwnedFaceDetector] = []

        def original_factory() -> _OwnedFaceDetector:
            detector = _OwnedFaceDetector()
            originals.append(detector)
            return detector

        cfg = ReachyMiniConfig(
            backend="fake",
            face_detection=FaceDetectionSettings(
                detector="custom",
                enabled=phase != "enable",
                face_detector=held_factory if phase == "start" else original_factory,
            ),
            motion=MotionSettings(wobbling=False),
        )
        bridge = ReachyMiniBridge(cfg)
        pending: asyncio.Task[None] | None = None
        try:
            if phase == "start":
                pending = asyncio.create_task(bridge.start())
            else:
                await bridge.start()
                await bridge.set_face_detector(held_factory)
                if phase == "enable":
                    pending = asyncio.create_task(bridge.set_face_detection(True))
            await _wait_until(started.is_set)
            if phase == "replacement":
                pending = asyncio.create_task(bridge.stop())
            else:
                assert pending is not None
                pending.cancel()
            if phase == "enable":
                assert pending is not None
                # Runtime cancellation returns while the model worker is still held.
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(pending, 1)
                assert not bridge.face_detection and not bridge.faces.value.active
                await bridge.say("session stays usable", _ToneSynth())
                new = _OwnedFaceDetector(0.3)
                await bridge.set_face_detector(lambda: new)
                await bridge.set_face_detection(True)
                await _wait_until(lambda: bool(bridge.faces.value.faces))
                assert bridge.faces.value.faces[0].x == pytest.approx(0.3, abs=0.03)
            release.set()
            assert pending is not None
            if phase == "start":
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(pending, 3)
            elif phase == "replacement":
                await asyncio.wait_for(pending, 3)
                assert originals[0].closed == 1
            await _wait_until(lambda: bool(built) and built[0].closed == 1)
            if phase != "enable":
                assert not bridge.running and not bridge.faces.value.active
                async with bridge:
                    await _wait_until(lambda: bool(bridge.faces.value.faces))
            else:
                assert bridge.faces.value.faces[0].x == pytest.approx(0.3, abs=0.03)
        finally:
            release.set()
            if pending is not None:
                await asyncio.gather(pending, return_exceptions=True)
            await bridge.stop()
        assert built[0].closed == 1

    asyncio.run(run())


@pytest.mark.parametrize(
    "enabled,close_while_held", [(True, False), (False, False), (True, True)]
)
def test_cancelled_wobbling_command_keeps_completion_and_cleanup(
    monkeypatch: pytest.MonkeyPatch, enabled: bool, close_while_held: bool
) -> None:
    async def run() -> None:
        bridge = ReachyMiniBridge(
            ReachyMiniConfig(
                backend="fake", motion=MotionSettings(wobbling=not enabled)
            )
        )
        await bridge.start()
        robot = _fake(bridge)
        entered, release, completed = (threading.Event() for _ in range(3))
        original = robot.enable_wobbling if enabled else robot.disable_wobbling

        def held() -> None:
            entered.set()
            assert release.wait(5)
            original()
            completed.set()

        monkeypatch.setattr(
            robot, "enable_wobbling" if enabled else "disable_wobbling", held
        )
        caller = asyncio.create_task(bridge.set_wobbling(enabled))
        stopping: asyncio.Task[None] | None = None
        try:
            await _wait_until(entered.is_set)
            caller.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(caller, 1)
            assert not completed.is_set()
            if close_while_held:
                stopping = asyncio.create_task(bridge.stop())
                await _wait_until(lambda: not bridge.running)
                assert not stopping.done()
            release.set()
            await _wait_until(completed.is_set)
            if stopping is not None:
                await asyncio.wait_for(stopping, 3)
            else:
                await _wait_until(lambda: bridge.wobbling == enabled)
                await bridge.say("usable", _ToneSynth())
                await bridge.stop()
            names = [name for name, _ in robot.commands if "wobbling" in name]
            assert names == ["enable_wobbling", "disable_wobbling"]
            assert not bridge.wobbling
            async with bridge:
                await bridge.say("next session", _ToneSynth())
        finally:
            release.set()
            await asyncio.gather(
                caller,
                *([] if stopping is None else [stopping]),
                return_exceptions=True,
            )
            await bridge.stop()

    asyncio.run(run())


def test_cancelled_startup_wobbling_enable_is_disabled_before_restart(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    entered, release = threading.Event(), threading.Event()
    robots: list[FakeReachyMini] = []
    original = FakeReachyMini.enable_wobbling

    def held(robot: FakeReachyMini) -> None:
        robots.append(robot)
        entered.set()
        assert release.wait(5)
        original(robot)

    monkeypatch.setattr(FakeReachyMini, "enable_wobbling", held)

    async def run() -> None:
        bridge = ReachyMiniBridge("fake")
        starting = asyncio.create_task(bridge.start())
        try:
            await _wait_until(entered.is_set)
            starting.cancel()
            await asyncio.sleep(0)
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(starting, 3)
            assert [name for name, _ in robots[0].commands if "wobbling" in name] == [
                "enable_wobbling",
                "disable_wobbling",
            ]
            assert not bridge.running and not bridge.wobbling
            async with bridge:
                assert bridge.wobbling
                await bridge.say("restarted", _ToneSynth())
        finally:
            release.set()
            await asyncio.gather(starting, return_exceptions=True)
            await bridge.stop()

    asyncio.run(run())


def test_startup_cancelled_twice_still_disables_the_held_wobbling_enable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A second cancel while the bring-up cleanup waits on the held enable does not
    cut the wobbling session's stop short: the enable lands, the disable follows it,
    and only then does the connection exit (specs/core/bridge.md "Lifecycle" — nothing
    is leaked, a second cancel does not shorten the cleanup)."""
    entered, release = threading.Event(), threading.Event()
    robots: list[FakeReachyMini] = []
    original = FakeReachyMini.enable_wobbling

    def held(robot: FakeReachyMini) -> None:
        robots.append(robot)
        entered.set()
        assert release.wait(5)
        original(robot)

    monkeypatch.setattr(FakeReachyMini, "enable_wobbling", held)

    async def run() -> None:
        bridge = ReachyMiniBridge("fake")
        starting = asyncio.create_task(bridge.start())
        try:
            await _wait_until(entered.is_set)
            starting.cancel()
            await asyncio.sleep(0.05)  # the cleanup is now waiting on the held enable
            assert not starting.done()
            starting.cancel()
            await asyncio.sleep(0.05)
            assert not starting.done(), "the second cancel cut the cleanup short"
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(starting, 3)
            names = [name for name, _ in robots[0].commands]
            assert [n for n in names if "wobbling" in n] == [
                "enable_wobbling",
                "disable_wobbling",
            ]
            assert names.index("disable_wobbling") < names.index("__exit__")
            assert not bridge.running and not bridge.wobbling
            async with bridge:
                assert bridge.wobbling
                await bridge.say("restarted", _ToneSynth())
        finally:
            release.set()
            await asyncio.gather(starting, return_exceptions=True)
            await bridge.stop()

    asyncio.run(run())


def test_cancelled_enable_is_ordered_before_a_later_disable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run() -> None:
        async with ReachyMiniBridge(
            ReachyMiniConfig(backend="fake", motion=MotionSettings(wobbling=False))
        ) as bridge:
            robot = _fake(bridge)
            entered, release = threading.Event(), threading.Event()
            original = robot.enable_wobbling

            def held() -> None:
                entered.set()
                assert release.wait(5)
                original()

            monkeypatch.setattr(robot, "enable_wobbling", held)
            first = asyncio.create_task(bridge.set_wobbling(True))
            second: asyncio.Task[None] | None = None
            try:
                await _wait_until(entered.is_set)
                first.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(first, 1)
                second = asyncio.create_task(bridge.set_wobbling(False))
                await asyncio.sleep(0)
                release.set()
                await asyncio.wait_for(second, 3)
                assert not bridge.wobbling
                assert [name for name, _ in robot.commands if "wobbling" in name] == [
                    "enable_wobbling",
                    "disable_wobbling",
                ]
            finally:
                release.set()
                await asyncio.gather(
                    first, *([] if second is None else [second]), return_exceptions=True
                )

    asyncio.run(run())


def test_face_track_ids_continue_across_sessions_restarts_and_replacement() -> None:
    cfg = ReachyMiniConfig(
        backend="fake",
        face_detection=FaceDetectionSettings(
            detector="custom", enabled=True, face_detector=_OwnedFaceDetector
        ),
        motion=MotionSettings(wobbling=False),
    )

    async def face_id(bridge: ReachyMiniBridge) -> int:
        await _wait_until(lambda: bool(bridge.faces.value.faces))
        return bridge.faces.value.faces[0].track_id

    async def run() -> None:
        bridge = ReachyMiniBridge(cfg)
        ids: list[int] = []
        async with bridge:
            ids.append(await face_id(bridge))
            frame = bridge.faces.value.frame_id
            await bridge.set_face_detection(False)
            await bridge.set_face_detection(True)
            ids.append(await face_id(bridge))
            await bridge.set_face_detector(_OwnedFaceDetector)
            await _wait_until(
                lambda: (
                    bool(bridge.faces.value.faces)
                    and bridge.faces.value.faces[0].track_id > ids[-1]
                )
            )
            ids.append(await face_id(bridge))
        async with bridge:
            ids.append(await face_id(bridge))
            assert bridge.faces.value.frame_id > frame
        assert ids == sorted(set(ids)) and ids[0] == 1
        async with ReachyMiniBridge(cfg) as independent:
            assert await face_id(independent) == 1

    asyncio.run(run())


def test_overlapping_detection_starts_build_one_detector_and_stop_leaves_none() -> None:
    """set_face_detection(True) and start_head_tracking() scheduled together build one
    detector and run one loop; stop() leaves no loop and closes that one detector
    (specs/vision/perception.md "Lifecycle")."""

    async def run() -> None:
        started, release = threading.Event(), threading.Event()
        built: list[_OwnedFaceDetector] = []

        def held_factory() -> _OwnedFaceDetector:
            started.set()
            assert release.wait(5)
            detector = _OwnedFaceDetector()
            built.append(detector)
            return detector

        cfg = ReachyMiniConfig(
            backend="fake",
            face_detection=FaceDetectionSettings(
                detector="custom", face_detector=held_factory
            ),
            motion=MotionSettings(wobbling=False),
        )
        bridge = ReachyMiniBridge(cfg)
        try:
            await bridge.start()
            first = asyncio.create_task(bridge.set_face_detection(True))
            second = asyncio.create_task(bridge.start_head_tracking())
            await _wait_until(started.is_set)
            await asyncio.sleep(0.2)  # the second call has reached the sync by now
            release.set()
            await asyncio.wait_for(asyncio.gather(first, second), 3)
            assert len(built) == 1
            assert bridge.face_detection and bridge.tracking.enabled
            loops = [t for t in asyncio.all_tasks() if t.get_name() == "face-detection"]
            assert len(loops) == 1
            await _wait_until(lambda: bool(bridge.faces.value.faces))
        finally:
            release.set()
            await bridge.stop()
        assert len(built) == 1 and built[0].closed == 1
        assert not [t for t in asyncio.all_tasks() if t.get_name() == "face-detection"]
        assert not bridge.faces.value.active

    asyncio.run(run())


def test_a_stop_during_a_held_tracking_start_leaves_tracking_off() -> None:
    """stop_head_tracking() called while start_head_tracking() builds the detector:
    the last call's value stands as a whole — tracking off, the tracker inactive, no
    attention, the loop stopped — and tracking starts again afterwards
    (specs/core/bridge.md "Cancellation": one mode verb at a time per mode)."""

    async def run() -> None:
        started, release = threading.Event(), threading.Event()

        def held_factory() -> _OwnedFaceDetector:
            started.set()
            assert release.wait(5)
            return _OwnedFaceDetector()

        cfg = ReachyMiniConfig(
            backend="fake",
            face_detection=FaceDetectionSettings(
                detector="custom", face_detector=held_factory
            ),
            motion=MotionSettings(wobbling=False),
        )
        async with ReachyMiniBridge(cfg) as bridge:
            starting = asyncio.create_task(bridge.start_head_tracking())
            await _wait_until(started.is_set)
            stopping = asyncio.create_task(bridge.stop_head_tracking())
            await asyncio.sleep(0.05)
            release.set()
            await asyncio.gather(starting, stopping)
            await _wait_until(lambda: not bridge.faces.value.active)
            assert not bridge.tracking.enabled
            assert not bridge.head_tracking.value.active
            assert bridge.attention is None
            assert not bridge.faces.value.active
            await bridge.start_head_tracking()
            assert bridge.tracking.enabled and bridge.head_tracking.value.active
            assert bridge.attention == "watching"
            await _wait_until(lambda: bridge.faces.value.active)

    asyncio.run(run())


def _hold_motor_call(
    monkeypatch: pytest.MonkeyPatch, fake: FakeReachyMini, name: str
) -> tuple[threading.Event, threading.Event]:
    """Hold the fake's motor method ``name`` on a release event; returns (entered, release)."""
    entered, release = threading.Event(), threading.Event()
    original = getattr(fake, name)

    def held(*args: object, **kwargs: object) -> None:
        entered.set()
        assert release.wait(5)
        original(*args, **kwargs)

    monkeypatch.setattr(fake, name, held)
    return entered, release


@pytest.mark.parametrize("state", ["enabled", "disabled"])
def test_a_cancelled_motor_command_still_moves_the_loop(
    state: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A set_motors_state cancelled inside the SDK call completes as a whole: the torque
    changes *and* the loop resumes (enabled) or pauses (disabled) — specs/core/bridge.md
    "Cancellation", specs/motion/motion.md "Motors"."""

    async def run() -> None:
        async with ReachyMiniBridge("fake") as bridge:
            fake = _fake(bridge)
            if state == "disabled":
                await bridge.set_motors_state("enabled")
                await asyncio.sleep(0.2)
            method = "enable_motors" if state == "enabled" else "disable_motors"
            entered, release = _hold_motor_call(monkeypatch, fake, method)
            pending = asyncio.create_task(bridge.set_motors_state(state))
            await _wait_until(entered.is_set)
            pending.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(pending, 1)
            assert fake.client.motor_control_mode != state  # the call is still held
            release.set()
            await _wait_until(lambda: fake.client.motor_control_mode == state)
            await asyncio.sleep(0.2)  # the transition reaches the loop
            before = len(fake.targets)
            await asyncio.sleep(0.3)
            after = len(fake.targets)
            if state == "enabled":
                assert after > before  # the loop resumed with the accepted command
            else:
                assert after == before  # the loop paused with it
            await bridge.say("session stays usable", _ToneSynth())

    asyncio.run(run())


def test_motor_commands_apply_in_order_past_a_cancel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A "disabled" sent right after a cancelled "enabled" waits for it and lands after
    it: the state ends disabled and the loop paused."""

    async def run() -> None:
        async with ReachyMiniBridge("fake") as bridge:
            fake = _fake(bridge)
            entered, release = _hold_motor_call(monkeypatch, fake, "enable_motors")
            pending = asyncio.create_task(bridge.set_motors_state("enabled"))
            await _wait_until(entered.is_set)
            pending.cancel()
            with pytest.raises(asyncio.CancelledError):
                await pending
            follow = asyncio.create_task(bridge.set_motors_state("disabled"))
            await asyncio.sleep(0.2)
            assert not follow.done()  # queued behind the held command
            release.set()
            await asyncio.wait_for(follow, 2)
            names = _command_names(bridge)
            assert names.index("disable_motors") > names.index("enable_motors")
            assert await bridge.get_motors_state() == "disabled"
            await asyncio.sleep(0.2)
            count = len(fake.targets)
            await asyncio.sleep(0.3)
            assert len(fake.targets) == count  # paused

    asyncio.run(run())


def test_teardown_drains_a_held_motor_command(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """stop() waits for an accepted motor command before the motion session stops."""

    async def run() -> list[str]:
        bridge = ReachyMiniBridge("fake")
        await bridge.start()
        fake = _fake(bridge)
        entered, release = _hold_motor_call(monkeypatch, fake, "enable_motors")
        pending = asyncio.create_task(bridge.set_motors_state("enabled"))
        await _wait_until(entered.is_set)
        pending.cancel()
        with pytest.raises(asyncio.CancelledError):
            await pending
        stopping = asyncio.create_task(bridge.stop())
        await asyncio.sleep(0.3)
        assert not stopping.done()
        release.set()
        await asyncio.wait_for(stopping, 5)
        assert not bridge.running
        return [name for name, _args in fake.commands]

    names = asyncio.run(run())
    assert "enable_motors" in names


def _wobbling_calls(names: list[str]) -> list[str]:
    return [n for n in names if n in ("enable_wobbling", "disable_wobbling")]


@pytest.mark.parametrize("wobbling_at_entry", [True, False])
def test_set_wobbling_on_during_an_emotion_takes_effect_at_its_end(
    wobbling_at_entry: bool,
) -> None:
    """A set_wobbling(True) during the emotion's pause is recorded and sent only once
    the emotion ends (specs/motion/motion.md "Emotions through the loop") — whether the
    session entered with wobbling on (paused for the move) or off (never enabled)."""

    async def run() -> tuple[list[str], list[str], bool]:
        cfg = ReachyMiniConfig(
            backend="fake", motion=MotionSettings(wobbling=wobbling_at_entry)
        )
        async with ReachyMiniBridge(cfg) as bridge:
            await bridge.set_motors_state("enabled")
            task = asyncio.create_task(bridge.play_emotion("happy"))
            await _wait_until(lambda: "media.play_sound" in _command_names(bridge))
            await bridge.set_wobbling(True)  # lands while the emotion plays
            during = _command_names(bridge)
            assert not task.done()
            await task
            return during, _command_names(bridge), bridge.wobbling

    during, names, wobbling = asyncio.run(run())
    sound_i = during.index("media.play_sound")
    assert "enable_wobbling" not in during[sound_i:]  # nothing while the move plays
    assert _wobbling_calls(names)[-1] == "enable_wobbling"  # the release sends it
    assert wobbling is True


def test_set_wobbling_off_during_an_emotion_stays_off_after_it() -> None:
    async def run() -> tuple[list[str], bool]:
        async with ReachyMiniBridge("fake") as bridge:  # wobbling on by default
            await bridge.set_motors_state("enabled")
            task = asyncio.create_task(bridge.play_emotion("happy"))
            await _wait_until(lambda: "media.play_sound" in _command_names(bridge))
            await bridge.set_wobbling(False)
            await task
            return _command_names(bridge), bridge.wobbling

    names, wobbling = asyncio.run(run())
    sound_i = names.index("media.play_sound")
    assert "enable_wobbling" not in names[sound_i:]
    assert wobbling is False


# --- teardown and mode transitions owned past a cancel (specs/core/bridge.md "Lifecycle",
# "Cancellation"; specs/vision/perception.md "Lifecycle") ---------------------------


def test_a_cancelled_stop_joins_the_motion_thread_before_the_connection_closes() -> (
    None
):
    """`stop()` is owned once begun: a cancel during the exit blend is absorbed until
    every step has run — the blend played to neutral and the thread joined before the
    connection exits, so no target follows it — and propagates then; the bridge starts
    again afterwards."""

    async def run() -> tuple[list[str], int, int, bool]:
        cfg = ReachyMiniConfig(backend="fake", motion=MotionSettings(wobbling=False))
        bridge = ReachyMiniBridge(cfg)
        await bridge.start()
        robot = _fake(bridge)
        await bridge.set_motors_state("enabled")
        await _wait_until(lambda: len(robot.targets) > 5)  # commanding the idle move
        stop = asyncio.create_task(bridge.stop())
        await asyncio.sleep(0.1)  # inside the BLEND_S exit blend
        stop.cancel()
        with pytest.raises(asyncio.CancelledError):
            await stop
        names = [name for name, _ in robot.commands]
        sent_at_return = len(robot.targets)
        last_head = robot.targets[-1][0]
        assert last_head is not None
        assert np.allclose(last_head, NEUTRAL_HEAD, atol=1e-6)  # the blend ran out
        await asyncio.sleep(0.2)
        sent_after = len(robot.targets)
        await bridge.start()
        restarted = bridge.running
        await bridge.stop()
        return names, sent_at_return, sent_after, restarted

    names, sent_at_return, sent_after, restarted = asyncio.run(run())
    assert "__exit__" in names
    assert sent_after == sent_at_return  # nothing sent once stop() has returned
    assert restarted


def test_an_emotion_failing_at_its_entry_raises_and_restores_wobbling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """specs/motion/motion.md "Lifecycle": a move whose start pose cannot be evaluated
    fails the `play_emotion` that queued it — promptly, wobbling restored — and the
    session plays the next emotion."""

    class _BadMove(bridge_module._FakeRecordedMove):
        def evaluate(
            self, t: float
        ) -> tuple[
            npt.NDArray[np.float64] | None, npt.NDArray[np.float64] | None, float | None
        ]:
            raise RuntimeError("bad pose")

    real_get = bridge_module._FakeRecordedMoves.get

    def get(self: Any, name: str) -> Any:
        return _BadMove(name) if name == "sad" else real_get(self, name)

    monkeypatch.setattr(bridge_module._FakeRecordedMoves, "get", get)

    async def run() -> tuple[float, list[str]]:
        async with ReachyMiniBridge("fake") as bridge:
            await bridge.set_motors_state("enabled")
            t0 = time.perf_counter()
            with pytest.raises(RuntimeError, match="bad pose"):
                await asyncio.wait_for(bridge.play_emotion("sad"), 1.0)
            elapsed = time.perf_counter() - t0
            names = _command_names(bridge)
            await bridge.play_emotion("happy")  # the session plays on
            return elapsed, names

    elapsed, names = asyncio.run(run())
    assert elapsed < 0.5
    paused = names.index("disable_wobbling")
    assert "enable_wobbling" in names[paused + 1 :]  # restored on the failure path


def test_a_failed_enable_does_not_erase_a_later_enable() -> None:
    """specs/core/bridge.md "Cancellation": one detection transition at a time, the last
    call's value standing — the first enable's build fails after the second was called,
    and its rollback restores its own change only: the second builds and runs."""

    async def run() -> tuple[type[BaseException] | None, bool, float | None, int]:
        started, release = threading.Event(), threading.Event()
        builds = 0

        def factory() -> _OwnedFaceDetector:
            nonlocal builds
            builds += 1
            if builds == 1:
                started.set()
                assert release.wait(5)
                raise OSError("no network")
            return _OwnedFaceDetector(0.3)

        cfg = ReachyMiniConfig(
            backend="fake",
            face_detection=FaceDetectionSettings(
                detector="custom", face_detector=factory
            ),
            motion=MotionSettings(wobbling=False),
        )
        async with ReachyMiniBridge(cfg) as bridge:
            first = asyncio.create_task(bridge.set_face_detection(True))
            await _wait_until(started.is_set)
            second = asyncio.create_task(bridge.set_face_detection(True))
            await asyncio.sleep(0.05)  # queued behind the first
            release.set()
            first_error = None
            try:
                await first
            except BridgeError as e:
                first_error = type(e)
            await second
            await _wait_until(lambda: bool(bridge.faces.value.faces))
            x = bridge.faces.value.faces[0].x
            return first_error, bridge.face_detection, x, builds

    first_error, switch, x, builds = asyncio.run(run())
    assert first_error is BridgeError
    assert switch is True
    assert x == pytest.approx(0.3, abs=0.03)
    assert builds == 2


def test_a_cancelled_disable_completes_and_leaves_the_switch_off() -> None:
    """A disable, once begun, is owned: the cancel arriving while the detector's release
    waits on a `detect` in flight is absorbed until the release is done — the switch off,
    the loop stopped, the detector closed — and propagates then; detection then turns on
    again on a fresh detector."""

    class _HeldDetector:
        def __init__(self, gate: threading.Event, x: float) -> None:
            self.gate, self.x, self.closed, self.calls = gate, x, 0, 0

        def detect(
            self, frame_bgr: npt.NDArray[np.uint8], ts: float
        ) -> list[PixelFace]:
            self.calls += 1
            assert self.gate.wait(5)
            return [_pixel_face(self.x)]

        def close(self) -> None:
            self.closed += 1

    async def run() -> tuple[bool, bool, int, bool, float | None]:
        gate = threading.Event()
        gate.set()
        detectors: list[_HeldDetector] = []

        def factory() -> _HeldDetector:
            detector = _HeldDetector(gate, 0.1 * (len(detectors) + 1))
            detectors.append(detector)
            return detector

        cfg = ReachyMiniConfig(
            backend="fake",
            face_detection=FaceDetectionSettings(
                detector="custom", face_detector=factory
            ),
            motion=MotionSettings(wobbling=False),
        )
        async with ReachyMiniBridge(cfg) as bridge:
            await bridge.set_face_detection(True)
            await _wait_until(lambda: bool(bridge.faces.value.faces))
            gate.clear()
            held = detectors[0]
            calls = held.calls
            await _wait_until(lambda: held.calls > calls)  # a detect now blocks
            off = asyncio.create_task(bridge.set_face_detection(False))
            await asyncio.sleep(0.2)  # the release waits for that detect to return
            off.cancel()
            gate.set()
            cancelled = False
            try:
                await off
            except asyncio.CancelledError:
                cancelled = True
            switch, active, closed = (
                bridge.face_detection,
                bridge.faces.value.active,
                held.closed,
            )
            await bridge.set_face_detection(True)
            await _wait_until(lambda: bool(bridge.faces.value.faces))
            x = bridge.faces.value.faces[0].x
            return cancelled, switch, closed, active, x

    cancelled, switch, closed, active, x = asyncio.run(run())
    assert cancelled  # the cancel is neither swallowed nor served before the release
    assert switch is False and active is False
    assert closed == 1
    assert x == pytest.approx(0.2, abs=0.03)  # a fresh detector on the next enable


# --- the tracking posture (specs/motion/head_tracking.md "The posture") ------------------


def _head(head: npt.NDArray[np.float64] | None) -> npt.NDArray[np.float64]:
    assert head is not None
    return head


def _roll_of(head: npt.NDArray[np.float64]) -> float:
    """A head pose's roll about its own forward axis, in degrees (+: leaning right)."""
    from scipy.spatial.transform import Rotation

    return float(Rotation.from_matrix(head[:3, :3]).as_euler("ZYX", degrees=True)[2])


class _TiltedPerson:
    """A stub detector's person tilting their head ``roll_deg`` toward the robot's right,
    seen by the fake's head-mounted camera: the image roll is the person's less the
    head's own roll at the time, as a camera that turns with the head sees it."""

    def __init__(self, roll_deg: float, height_px: float = 16.0) -> None:
        self.roll_deg = roll_deg
        self.height_px = height_px
        self.robot: FakeReachyMini | None = None

    def detector(self) -> _TiltedPerson:
        return self

    def detect(self, frame_bgr: npt.NDArray[np.uint8], ts: float) -> list[PixelFace]:
        head_roll = 0.0
        if self.robot is not None and self.robot.last_target[0] is not None:
            head_roll = _roll_of(np.asarray(self.robot.last_target[0]))
        seen = math.radians(self.roll_deg - head_roll)
        u, v, half = 31.5, 23.5, 3.0
        dx, dy = half * math.cos(seen), half * math.sin(seen)
        h = self.height_px
        return [
            PixelFace(
                bbox=(u - h / 3, v - h / 2, 2 * h / 3, h),
                nose=(u, v),
                eyes=((u - dx, v - dy), (u + dx, v + dy)),
            )
        ]


def _tilted_config(
    person: _TiltedPerson, tracking: TrackingSettings
) -> ReachyMiniConfig:
    return ReachyMiniConfig(
        backend="fake",
        face_detection=FaceDetectionSettings(
            detector="custom", face_detector=person.detector
        ),
        motion=MotionSettings(idle="hold", tracking=tracking),
    )


def test_faces_carry_their_distance_from_the_session_camera_model() -> None:
    """`Face.distance_m` (specs/vision/perception.md "The face report"): the face's
    size through the session's camera model against the detector's box height."""

    class _HalfBox(_StubDetector):
        box_height_m = FACE_BOX_HEIGHT_M / 2

    async def run(factory: Callable[[_Scene], Any] | None) -> tuple[Any, CameraModel]:
        scene = _Scene([_pixel_face(0.0)])
        if factory is not None:
            scene.detector = lambda: factory(scene)
        async with ReachyMiniBridge(_custom_config(scene, tracking=False)) as bridge:
            report = await asyncio.wait_for(
                bridge.faces.wait_for(lambda r: bool(r.faces)), timeout=2.0
            )
            return report.faces[0], CameraModel.for_robot(bridge.robot)

    face, camera = asyncio.run(run(None))
    point = head_tracking_module.face_camera_point(face, camera, FACE_BOX_HEIGHT_M)
    assert point is not None
    assert face.distance_m == pytest.approx(float(np.linalg.norm(point)))
    assert face.distance_m is not None
    assert 0.3 < face.distance_m < 0.6  # 16 px of the fake's 48 is a face at desk range
    half, _ = asyncio.run(run(_HalfBox))
    assert half.distance_m == pytest.approx(face.distance_m / 2)


def _face_of_height(height_px: float) -> PixelFace:
    """A face at the centre of the fake's frame, its box ``height_px`` tall: the
    smaller, the farther."""
    return PixelFace(
        bbox=(27.0, 23.5 - height_px / 2, 10.0, height_px), nose=(31.5, 23.5)
    )


def test_a_face_beyond_the_range_is_neither_a_face_nor_a_person(
    fast_faces: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`face_detection.max_distance_m` (specs/vision/perception.md "The range"): a
    face farther than it is not reported and never arrives; one that comes within it
    does; a person stepping back into the exit margin stays, and leaves — as `"left"` —
    once beyond it."""
    monkeypatch.setattr(face_detection_module, "TRACK_LOST_S", 0.3)

    async def distance_of(height_px: float) -> float:
        scene = _Scene([_face_of_height(height_px)])
        async with ReachyMiniBridge(_custom_config(scene, tracking=False)) as bridge:
            report = await asyncio.wait_for(
                bridge.faces.wait_for(lambda r: bool(r.faces)), timeout=2.0
            )
            distance = report.faces[0].distance_m
            assert distance is not None
            return distance

    async def run(limit: float) -> None:
        # a distance is the inverse of the box's height: 16 px is `limit`
        far, margin, beyond = 16 / 2.0, 16 / 1.06, 16 / 1.25
        scene = _Scene([_face_of_height(far)])
        config = _custom_config(scene, tracking=False)
        config.face_detection.max_distance_m = limit * 1.01
        async with ReachyMiniBridge(config) as bridge:
            await asyncio.wait_for(bridge.faces.wait_for(lambda r: r.active), 2.0)
            seen = scene.calls
            while scene.calls < seen + 8:  # well past the confirmation of an arrival
                await asyncio.sleep(0.02)
            assert bridge.faces.value.faces == ()
            assert bridge.people.value.people == ()
            # in the margin without having been within the range: still nobody
            scene.faces[:] = [_face_of_height(margin)]
            seen = scene.calls
            while scene.calls < seen + 8:
                await asyncio.sleep(0.02)
            assert bridge.faces.value.faces == ()
            assert bridge.people.value.people == ()
            # within the range: a face, then a person
            scene.faces[:] = [_face_of_height(16)]
            arrived = await asyncio.wait_for(
                bridge.people.wait_for(lambda r: bool(r.people)), 3.0
            )
            person = arrived.people[0].track_id
            # back into the margin: the same person, still seen
            scene.faces[:] = [_face_of_height(margin)]
            seen = scene.calls
            while scene.calls < seen + 8:
                await asyncio.sleep(0.02)
            present = bridge.people.value.people
            assert [u.track_id for u in present] == [person]
            assert present[0].seen
            assert [f.track_id for f in bridge.faces.value.faces] == [person]
            # beyond the margin: gone from the frame's faces, and they leave
            scene.faces[:] = [_face_of_height(beyond)]
            left = await asyncio.wait_for(
                bridge.people.wait_for(lambda r: bool(r.left)), 3.0
            )
            assert left.left == (PersonDeparture(person, "left"),)
            assert bridge.faces.value.faces == ()

    limit = asyncio.run(distance_of(16))
    assert asyncio.run(distance_of(8)) == pytest.approx(2 * limit)
    asyncio.run(run(limit))


def test_the_head_mirrors_a_tilted_person_without_feeding_back_on_itself() -> None:
    """End to end on the fake: the stub's image roll follows the head's own roll, so a
    tracker reading the image angle would run to its clamp; the bridge's settles at the
    person's roll less the deadband."""

    async def run() -> tuple[float, float, float]:
        person = _TiltedPerson(roll_deg=9.0, height_px=12.0)  # beyond the bubble
        tracking = TrackingSettings(enabled=True, focus=True)
        async with ReachyMiniBridge(_tilted_config(person, tracking)) as bridge:
            person.robot = _fake(bridge)
            await bridge.set_motors_state("enabled")
            await asyncio.sleep(5.0)
            mirrored = _roll_of(_head(_fake(bridge).targets[-1][0]))
            reported = bridge.head_tracking.value.roll_deg
            # mirroring switched off mid-track: eased out, never a step
            await bridge.set_tracking(
                replace(
                    bridge.tracking,
                    mirroring=replace(bridge.tracking.mirroring, enabled=False),
                )
            )
            marker = len(_fake(bridge).targets)
            await asyncio.sleep(4.0)
            rolls = [_roll_of(_head(h)) for h, _, _ in _fake(bridge).targets[marker:]]
            steps = max(abs(b - a) for a, b in itertools.pairwise(rolls))
            return mirrored, reported, max(abs(rolls[-1]), steps)

    mirrored, reported, after = asyncio.run(run())
    assert mirrored == pytest.approx(
        9.0 - head_tracking_module.ROLL_DEADBAND_DEG, abs=1.0
    )
    assert reported == pytest.approx(mirrored, abs=1.0)
    assert after < 0.5  # level again, through steps of a fraction of a degree


def test_a_person_too_close_pushes_the_head_back_and_a_far_one_draws_it_in() -> None:
    async def run(height_px: float) -> tuple[float, float]:
        person = _TiltedPerson(roll_deg=0.0, height_px=height_px)
        tracking = TrackingSettings(enabled=True, focus=True)
        async with ReachyMiniBridge(_tilted_config(person, tracking)) as bridge:
            await bridge.set_motors_state("enabled")
            await asyncio.sleep(7.0)
            head = _head(_fake(bridge).targets[-1][0])
            return float(head[0, 3]) * 1000.0, bridge.head_tracking.value.offset_mm

    near_x, near_offset = asyncio.run(run(40.0))  # 40 px of 48: about 0.19 m away
    far_x, far_offset = asyncio.run(run(12.0))  # about 0.6 m away
    defaults = TrackingSettings()
    lean, back = defaults.approach.lean_mm, defaults.personal_space.max_back_mm
    assert near_offset == pytest.approx(lean - back, abs=1.0)  # the full retreat
    assert far_offset == pytest.approx(lean, abs=1.0)  # the lean alone
    assert near_x == pytest.approx(near_offset, abs=1.5)  # straight ahead: along x
    assert far_x == pytest.approx(far_offset, abs=1.5)


def test_set_tracking_starts_stops_and_refuses_what_it_cannot_apply() -> None:
    async def run() -> list[Any]:
        seen: list[Any] = []
        bridge = ReachyMiniBridge(_custom_config(_Scene([]), tracking=False))
        with pytest.raises(BridgeError):  # outside a session
            await bridge.set_tracking(TrackingSettings(enabled=True))
        async with bridge:
            with pytest.raises(ValueError, match="TrackingSettings"):
                await bridge.set_tracking(True)  # type: ignore[arg-type]
            wanted = TrackingSettings(
                enabled=True, focus=True, approach=ApproachSettings(lean_mm=5.0)
            )
            await bridge.set_tracking(wanted)
            seen.append((bridge.tracking, bridge.attention, bridge.tracking_focus))
            await bridge.start_head_tracking()  # focus kept from the settings
            seen.append(bridge.tracking_focus)
            await bridge.stop_head_tracking()  # the posture settings kept
            seen.append((bridge.tracking, bridge.attention))
        seen.append(bridge.tracking)  # outside: the config's again
        async with ReachyMiniBridge("fake") as plain:  # no detector configured
            with pytest.raises(ValueError, match="detector"):
                await plain.set_tracking(TrackingSettings(enabled=True))
            await plain.set_tracking(TrackingSettings(focus=True))  # off: fine
            seen.append(plain.tracking.focus)
        return seen

    on, focus_kept, off, outside, recorded = asyncio.run(run())
    wanted = TrackingSettings(
        enabled=True, focus=True, approach=ApproachSettings(lean_mm=5.0)
    )
    assert on == (wanted, "watching", True)
    assert focus_kept is True
    assert off == (replace(wanted, enabled=False), None)
    assert outside == TrackingSettings()
    assert recorded is True


# --- a pinned face (specs/motion/head_tracking.md "A pinned face") ------------------------


def _two_people() -> tuple[_Scene, PixelFace, PixelFace]:
    """A bigger face on the left, a smaller one on the right, for detection alone: the
    motors stay off, so the head never moves and the tracks hold."""
    big = _pixel_face(-0.6)
    big = PixelFace(bbox=(big.bbox[0] - 3, big.bbox[1] - 4, 16, 24), nose=big.nose)
    small = _pixel_face(0.6)
    return _Scene([big, small]), big, small


def _ids_by_side(bridge: ReachyMiniBridge) -> tuple[int, int]:
    faces = sorted(bridge.faces.value.faces, key=lambda f: f.x)
    return faces[0].track_id, faces[-1].track_id


type _PinState = tuple[str | None, int | None, int | None]  # attention, track, pin


def test_a_pinned_face_is_followed_alone_and_its_loss_leaves_tracking_watching(
    fast_attention: None,
) -> None:
    scene, big, _small = _two_people()
    bridge = ReachyMiniBridge(_custom_config(scene, tracking=False))

    async def run() -> tuple[list[_PinState], int, int]:
        states: list[_PinState] = []

        def state() -> _PinState:
            report = bridge.head_tracking.value
            return report.attention, report.track_id, report.pinned_track_id

        async with bridge:
            await _wait_until(lambda: len(bridge.people.value.people) == 2)
            left, right = _ids_by_side(bridge)
            await bridge.start_head_tracking(track_id=right)  # the smaller face
            await _wait_until(lambda: bridge.attention == "engaged")
            await asyncio.sleep(0.4)  # beside the bigger face, past the switch time
            states.append(state())
            scene.faces[:] = [big]  # the pinned person leaves
            await _wait_until(lambda: bridge.attention == "watching")
            await asyncio.sleep(0.4)  # the other face stays in view, not acquired
            states.append(state())
            await bridge.start_head_tracking()  # back to the automatic target
            await _wait_until(lambda: bridge.attention == "engaged")
            states.append(state())
        return states, left, right

    (pinned, lost, automatic), left, right = asyncio.run(run())
    assert pinned == ("engaged", right, right)
    assert lost == ("watching", None, right)
    assert automatic == ("engaged", left, None)


@pytest.mark.parametrize("keyed", [False, True])
def test_someone_stepping_into_the_followed_persons_spot(
    fast_attention: None, keyed: bool
) -> None:
    """Alice, followed, leaves as Bob steps into her spot in the same frame
    (specs/vision/perception.md "Tracks": "Recognised faces"). Without recognition
    the tracks cannot tell them apart: Bob continues Alice's track, the head stays on
    the same id and `people` says nothing. With a detector giving keys, Bob is someone
    else: he arrives under his own id, Alice leaves after the miss window, and the head
    switches to him."""
    alice = replace(_pixel_face(0.0), identity="alice" if keyed else None)
    bob = replace(_pixel_face(0.0), identity="bob" if keyed else None)
    scene = _Scene([alice])
    bridge = ReachyMiniBridge(_custom_config(scene, idle="hold"))

    async def run() -> tuple[int | None, int | None, list[PeopleReport]]:
        woken: list[PeopleReport] = []
        async with bridge:
            await _until(lambda: bridge.attention == "engaged")
            alice_id = bridge.head_tracking.value.track_id

            async def subscribe() -> None:
                async for report in bridge.people.changes(every=True):
                    woken.append(report)

            subscriber = asyncio.create_task(subscribe())
            await asyncio.sleep(0)
            scene.faces[:] = [bob]
            await asyncio.sleep(1.5)  # confirmation, miss window, switch: all past
            subscriber.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await subscriber
            return alice_id, bridge.head_tracking.value.track_id, woken

    alice_id, followed, woken = asyncio.run(run())
    changes = [(r.arrived, r.left) for r in woken]
    assert alice_id is not None
    if not keyed:
        assert followed == alice_id  # Bob took Alice's track
        assert changes == []
    else:
        assert followed is not None and followed != alice_id  # the head is on Bob
        # Bob's confirmation and Alice's miss window end about together (0.3 s each
        # here): either may be published first
        assert [a for r in woken for a in r.arrived] == [followed]
        assert [d for r in woken for d in r.left] == [PersonDeparture(alice_id, "left")]


def test_a_pin_is_checked_against_the_people_and_kept_or_cleared_by_the_verbs(
    fast_attention: None,
) -> None:
    scene, _big, _small = _two_people()
    bridge = ReachyMiniBridge(_custom_config(scene, tracking=False, detection=False))

    async def run() -> list[Any]:
        seen: list[Any] = []
        async with bridge:
            with pytest.raises(ValueError, match="no person 1"):  # detection off
                await bridge.start_head_tracking(track_id=1)
            seen.append(bridge.tracking.enabled)
            await bridge.set_face_detection(True)
            await _wait_until(lambda: len(bridge.people.value.people) == 2)
            _left, right = _ids_by_side(bridge)
            for wrong in (right + 100, True, "2"):
                with pytest.raises(ValueError, match="track_id|no person"):
                    await bridge.start_head_tracking(track_id=wrong)  # type: ignore[arg-type]
            seen.append(bridge.tracking.enabled)
            await bridge.start_head_tracking(track_id=right)
            await bridge.set_tracking(replace(bridge.tracking, focus=True))
            seen.append(bridge.head_tracking.value.pinned_track_id)  # kept
            await bridge.start_head_tracking(focus=False)  # no id: automatic
            seen.append(bridge.head_tracking.value.pinned_track_id)
            await bridge.start_head_tracking(focus=True, track_id=right)
            seen.append(
                (bridge.tracking_focus, bridge.head_tracking.value.pinned_track_id)
            )
            await bridge.stop_head_tracking()
            seen.append(bridge.head_tracking.value.pinned_track_id)
            await bridge.start_head_tracking()  # a new start: no pin left behind
            seen.append(bridge.head_tracking.value.pinned_track_id)
        return [*seen, right]

    *seen, right = asyncio.run(run())
    assert seen == [False, False, right, None, (True, right), None, None]


# --- the robot's own moves: a face the camera does not frame is not gone -------------------
# (specs/motion/head_tracking.md "Whom the head follows", specs/vision/perception.md
# "Tracks": the projecting stub of both specs' fake support)


class _ProjectingScene:
    """A person at a fixed place in the world, seen by the fake's camera where its head
    pose frames them — where `_Scene` shows a face at a fixed pixel whatever the head
    does. `robot` is set once the bridge runs; `unseen` counts the frames on which the
    camera did not frame the person."""

    def __init__(self, point: tuple[float, float, float] | None) -> None:
        self.point = point
        self.bridge: ReachyMiniBridge | None = None
        self.unseen = 0
        self.detector: Callable[[], _ProjectingDetector] = lambda: _ProjectingDetector(
            self
        )

    def faces(self, ts: float) -> list[PixelFace]:
        """The person on the frame taken at ``ts``, seen from the head pose the feed
        stamped that frame with — as a detector sees the image the camera took."""
        from reachy_mini.vision.look_at import default_head_to_camera_transform

        bridge = self.bridge
        if self.point is None or bridge is None:
            return []
        robot = _fake(bridge)
        camera = CameraModel.for_robot(robot)
        # The pose the feed stamped the frame with: the motion session's pose at ``ts``.
        # Not the current pose: on a slow machine the head has moved on by the time the
        # detector runs, and a person drawn from where the head is *now* disagrees with
        # the frame's pose the tracker judges by.
        pose = bridge._require_motion().head_pose_at(ts)
        cam = pose @ default_head_to_camera_transform()
        p = np.linalg.inv(cam) @ np.array([*self.point, 1.0])
        if p[2] <= 0.0:
            self.unseen += 1
            return []
        width, height = camera.size
        u = camera.K[0, 0] * p[0] / p[2] + camera.K[0, 2]
        v = camera.K[1, 1] * p[1] / p[2] + camera.K[1, 2]
        x, y = u / (width - 1) * 2 - 1, v / (height - 1) * 2 - 1
        if not (-1.0 <= x <= 1.0 and -1.0 <= y <= 1.0):
            self.unseen += 1
            return []
        return [_pixel_face(x, y)]


class _ProjectingDetector:
    def __init__(self, scene: _ProjectingScene) -> None:
        self._scene = scene

    def detect(self, frame_bgr: npt.NDArray[np.uint8], ts: float) -> list[PixelFace]:
        return self._scene.faces(ts)


def _person_at(yaw_deg: float, distance: float = 0.6) -> tuple[float, float, float]:
    """A person ``yaw_deg`` to the robot's left at the camera's height."""
    return (
        distance * math.cos(math.radians(yaw_deg)),
        distance * math.sin(math.radians(yaw_deg)),
        0.05,
    )


def _turning_emotions(
    monkeypatch: pytest.MonkeyPatch, yaw_deg: float, seconds: float
) -> None:
    """The fake's emotions turn the head ``yaw_deg`` away and back over ``seconds``."""
    monkeypatch.setattr(bridge_module, "_FAKE_MOVE_DURATION_S", seconds)

    def evaluate(self: Any, t: float) -> tuple[Any, Any, float]:
        angle = math.radians(yaw_deg) * math.sin(math.pi * t / seconds)
        head = np.eye(4)
        head[0, 0] = head[1, 1] = math.cos(angle)
        head[1, 0] = math.sin(angle)
        head[0, 1] = -math.sin(angle)
        return (
            head,
            bridge_module.NEUTRAL_ANTENNAS.copy(),
            bridge_module.NEUTRAL_BODY_YAW,
        )

    monkeypatch.setattr(bridge_module._FakeRecordedMove, "evaluate", evaluate)


def test_an_emotion_that_turns_the_head_away_keeps_the_person(
    monkeypatch: pytest.MonkeyPatch, fast_attention: None
) -> None:
    """The person 20 degrees to the left, the emotion turning the head 80 degrees to the
    right for longer than the loss time and the miss window: detection runs on and sees
    nobody, the tracker holds — engaged throughout, nothing published — the person
    stays present on `people`, no departure published, and once the head is back the
    person continues their track, the head on them again."""
    monkeypatch.setattr(face_detection_module, "TRACK_LOST_S", 0.2)
    _turning_emotions(monkeypatch, yaw_deg=-80.0, seconds=1.2)
    scene = _ProjectingScene(_person_at(20.0))
    config = _custom_config(scene, idle="hold")

    async def run() -> tuple[
        int | None, int | None, int, list[HeadTrackingReport], int, float, float
    ]:
        woken: list[HeadTrackingReport] = []
        async with ReachyMiniBridge(config) as bridge:
            scene.bridge = bridge
            await bridge.set_motors_state("enabled")
            await asyncio.wait_for(
                bridge.head_tracking.wait_for(lambda r: r.attention == "engaged"), 5.0
            )
            await asyncio.wait_for(
                bridge.people.wait_for(lambda r: bool(r.people)), 5.0
            )
            await asyncio.sleep(1.0)  # the head settles on the person
            before = bridge.head_tracking.value.track_id
            yaw_before = _yaw_deg(_fake(bridge).last_target[0])
            unseen_before = scene.unseen

            async def subscribe() -> None:
                async for report in bridge.head_tracking.changes():
                    woken.append(report)

            async def subscribe_people() -> None:
                async for report in bridge.people.changes(every=True):
                    people_woken.append(report)

            subscriber = asyncio.create_task(subscribe())
            people_subscriber = asyncio.create_task(subscribe_people())
            await asyncio.sleep(0)
            await bridge.play_emotion("sad")
            unseen = scene.unseen - unseen_before
            await asyncio.sleep(1.0)  # the gaze fades back in, the head returns
            for task in (subscriber, people_subscriber):
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task
            present.extend(p.track_id for p in bridge.people.value.people)
            return (
                before,
                bridge.head_tracking.value.track_id,
                bridge.faces.value.faces[0].track_id,
                woken,
                unseen,
                yaw_before,
                _yaw_deg(_fake(bridge).last_target[0]),
            )

    people_woken: list[PeopleReport] = []
    present: list[int] = []
    before, after, seen_as, woken, unseen, yaw_before, yaw_after = asyncio.run(run())
    assert unseen > 3  # the camera lost the person for longer than the miss window
    assert woken == []  # engaged on the same person throughout
    assert people_woken == []  # present throughout: no departure, no re-arrival
    assert present == [before]
    assert before is not None and after == before and seen_as == before
    assert yaw_before == pytest.approx(20.0, abs=3.0)
    assert yaw_after == pytest.approx(yaw_before, abs=3.0)


def test_a_person_who_leaves_during_an_emotion_is_lost_once_the_head_is_back(
    monkeypatch: pytest.MonkeyPatch, fast_attention: None
) -> None:
    """Gone while the camera could not see them: nothing says so until the head is back
    on their direction, and the loss follows the miss window (``TRACK_LOST_S``) of that — not sooner."""
    _turning_emotions(monkeypatch, yaw_deg=-80.0, seconds=1.2)
    scene = _ProjectingScene(_person_at(20.0))
    config = _custom_config(scene, idle="hold")

    async def run() -> float:
        async with ReachyMiniBridge(config) as bridge:
            scene.bridge = bridge
            await bridge.set_motors_state("enabled")
            await asyncio.wait_for(
                bridge.head_tracking.wait_for(lambda r: r.attention == "engaged"), 5.0
            )
            await asyncio.sleep(0.5)
            lost_at: list[float] = []

            def lost(report: HeadTrackingReport) -> bool:
                if report.attention == "watching" and not lost_at:
                    lost_at.append(time.perf_counter())
                return bool(lost_at)

            # Stamped when the loss is published, not when the test gets to read it: a
            # slow host's timers can only make that later, never earlier.
            watcher = asyncio.create_task(bridge.head_tracking.wait_for(lost))
            started = time.perf_counter()
            emotion = asyncio.create_task(bridge.play_emotion("sad"))
            await asyncio.sleep(0.6)  # the head is away
            scene.point = None  # they leave, unseen
            await emotion
            await asyncio.wait_for(watcher, 3.0)
            return lost_at[0] - started

    lost_after = asyncio.run(run())
    # Nothing says they left while the camera was away: the head frames their direction
    # again only in the move's last tenth of a second, and the loss follows
    # the miss window (TRACK_LOST_S, 0.3 here) of that — after the move, where counting from the
    # departure would have lost them 0.3 s into the head's absence.
    assert lost_after >= 1.2


# --- connect, then start (specs/core/bridge.md "Lifecycle") ---------------------------


_ACTING = {"set_target", "enable_motors", "disable_motors", "media.play_sound"}


def test_connect_gets_everything_ready_and_runs_nothing() -> None:
    async def run() -> ReachyMiniBridge:
        bridge = ReachyMiniBridge("fake")
        await bridge.connect()
        try:
            assert bridge.connected and not bridge.running
            assert bridge.capabilities == {"motion", "camera", "audio", "emotions"}
            assert isinstance(bridge.robot, FakeReachyMini)
            assert bridge.daemon is not None
            await asyncio.sleep(0.2)  # long enough for a loop, a feed, a breath
            names = _command_names(bridge)
            assert names[:2] == ["media.start_recording", "media.start_playing"]
            assert not _ACTING & set(names)
            assert bridge.camera.latest() is None and bridge.mic.latest() is None
            assert not bridge.faces.value.active
            for verb in (
                lambda: bridge.say("hello", _ToneSynth()),
                lambda: bridge.play_emotion("happy"),
                lambda: bridge.set_presence(False),
                lambda: bridge.get_motors_state(),
            ):
                with pytest.raises(BridgeError, match="while the bridge runs"):
                    await verb()
            with pytest.raises(BridgeError, match="while the bridge runs"):
                bridge.audio_input()
        finally:
            await bridge.disconnect()
        return bridge

    bridge = asyncio.run(run())
    assert not bridge.connected and bridge.capabilities == frozenset()
    assert bridge.daemon is None
    with pytest.raises(BridgeError, match="while the bridge is connected"):
        _ = bridge.robot


def test_a_connected_bridge_reads_the_emotion_names_and_the_mic_format() -> None:
    """What the connection has already read — the library ``connect()`` loaded, the
    format of the pipeline it opened — reads before ``start()`` and after ``stop()``,
    sending the robot nothing; the verbs that act stay refused."""

    async def run() -> tuple[list[object], list[str]]:
        bridge = ReachyMiniBridge("fake")
        await bridge.connect()
        try:
            before = _command_names(bridge)
            reads: list[object] = [
                await bridge.list_emotions(),
                bridge.mic_sample_rate,
                bridge.mic_channels,
            ]
            sent = _command_names(bridge)[len(before) :]
            with pytest.raises(BridgeError, match="while the bridge runs"):
                await bridge.play_emotion("happy")
            with pytest.raises(BridgeError, match="while the bridge runs"):
                bridge.audio_input()
            await bridge.start()
            await bridge.stop()
            reads += [await bridge.list_emotions(), bridge.mic_sample_rate]
        finally:
            await bridge.disconnect()
        return reads, sent

    reads, sent = asyncio.run(run())
    emotions = ["happy", "sad", "curious"]
    assert reads == [emotions, 16000, 2, emotions, 16000]
    assert sent == []


@pytest.mark.parametrize(
    "read",
    [
        pytest.param(lambda b: b.list_emotions(), id="list_emotions"),
        pytest.param(lambda b: b.mic_sample_rate, id="mic_sample_rate"),
        pytest.param(lambda b: b.mic_channels, id="mic_channels"),
    ],
)
def test_the_connection_reads_raise_before_connect_and_after_disconnect(
    read: Callable[[ReachyMiniBridge], object],
) -> None:
    bridge = ReachyMiniBridge("fake")

    async def attempt() -> None:
        with pytest.raises(BridgeError, match="while the bridge is connected"):
            result = read(bridge)
            if inspect.isawaitable(result):
                await result

    async def run() -> None:
        await attempt()
        await bridge.connect()
        await bridge.disconnect()
        await attempt()
        async with bridge:
            pass
        await attempt()

    asyncio.run(run())


def test_a_library_that_failed_at_connect_loads_on_a_connected_list_emotions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loads = 0

    def flaky_load(self: ReachyMiniBridge) -> Any:
        nonlocal loads
        loads += 1
        if loads == 1:
            raise OSError("offline")
        return bridge_module._FakeRecordedMoves()

    monkeypatch.setattr(ReachyMiniBridge, "_load_recorded_moves", flaky_load)

    async def run() -> tuple[frozenset[str], list[str]]:
        bridge = ReachyMiniBridge("fake")
        await bridge.connect()
        try:
            return bridge.capabilities, await bridge.list_emotions()
        finally:
            await bridge.disconnect()

    capabilities, names = asyncio.run(run())
    assert "emotions" not in capabilities
    assert names == ["happy", "sad", "curious"] and loads == 2


def test_a_client_holding_no_audio_connects_and_its_mic_format_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Upstream answers -1 for the format of a client with no audio system: the bridge
    raises instead, the connection otherwise as usual."""
    robot = FakeReachyMini()
    robot.media.audio = None  # type: ignore[assignment]  # a client holding no audio
    robot.media.get_input_audio_samplerate = lambda: -1  # type: ignore[method-assign]
    robot.media.get_input_channels = lambda: -1  # type: ignore[method-assign]
    monkeypatch.setattr(bridge_module, "build_robot", lambda backend, **kw: robot)

    async def run() -> frozenset[str]:
        bridge = ReachyMiniBridge("fake")
        await bridge.connect()
        try:
            for read in (lambda: bridge.mic_sample_rate, lambda: bridge.mic_channels):
                with pytest.raises(
                    BridgeError, match="the robot client holds no audio"
                ):
                    read()
            return bridge.capabilities
        finally:
            await bridge.disconnect()

    assert "audio" not in asyncio.run(run())


def test_sessions_over_one_connection_keep_it_and_reset_the_modes() -> None:
    """``stop()`` returns the bridge to where its ``start()`` found it: connected, the
    same robot and the same media session, the modes back to the config's; a second
    session runs over it, and ``disconnect()`` closes it once."""

    async def run() -> FakeReachyMini:
        bridge = ReachyMiniBridge("fake")
        await bridge.connect()
        robot = _fake(bridge)
        await bridge.start()
        assert bridge.running and bridge.connected
        assert await bridge.get_motors_state() in {
            "enabled",
            "disabled",
        }  # readable now
        await bridge.set_presence(False)
        await bridge.stop()
        assert bridge.connected and not bridge.running
        assert bridge.robot is robot and bridge.presence is True
        assert bridge.camera.latest() is None and bridge.mic.latest() is None
        await bridge.start()
        assert await bridge.list_emotions() == ["happy", "sad", "curious"]
        frame = await _first_frame(bridge, timeout=2.0)
        assert frame is not None
        await bridge.stop()
        assert "media.stop_recording" not in [n for n, _ in robot.commands]
        await bridge.disconnect()
        return robot

    robot = asyncio.run(run())
    names = [n for n, _ in robot.commands]
    assert names.count("media.start_recording") == 1
    assert names.count("media.stop_recording") == 1
    assert names[-1] == "__exit__"


def test_start_without_connect_connects_and_its_stop_disconnects() -> None:
    async def run() -> tuple[ReachyMiniBridge, FakeReachyMini]:
        async with ReachyMiniBridge("fake") as bridge:
            assert bridge.connected and bridge.running
            assert "camera" in bridge.capabilities
            robot = _fake(bridge)
        return bridge, robot

    bridge, robot = asyncio.run(run())
    assert not bridge.connected and bridge.capabilities == frozenset()
    assert robot.commands[-1][0] == "__exit__"


def test_disconnect_stops_a_running_session_and_the_calls_are_idempotent() -> None:
    async def run() -> tuple[ReachyMiniBridge, FakeReachyMini]:
        bridge = ReachyMiniBridge("fake")
        await bridge.stop()  # not running: a no-op
        await bridge.disconnect()  # not connected: a no-op
        await bridge.connect()
        with pytest.raises(BridgeError, match="already connected"):
            await bridge.connect()
        await bridge.stop()  # connected, not running: a no-op
        assert bridge.connected
        await bridge.start()
        with pytest.raises(BridgeError, match="already running"):
            await bridge.start()
        robot = _fake(bridge)
        await bridge.disconnect()  # the session first, then the connection
        await bridge.disconnect()
        return bridge, robot

    bridge, robot = asyncio.run(run())
    assert not bridge.running and not bridge.connected
    names = [n for n, _ in robot.commands]
    # The session's teardown — wobbling switched off — ran before the connection's.
    assert names.index("disable_wobbling") < names.index("media.stop_recording")
    assert names[-1] == "__exit__"


def test_the_detector_is_built_at_connect_and_kept_across_sessions() -> None:
    built: list[_OwnedFaceDetector] = []

    def factory() -> _OwnedFaceDetector:
        built.append(_OwnedFaceDetector())
        return built[-1]

    config = ReachyMiniConfig(
        backend="fake",
        face_detection=FaceDetectionSettings(
            detector="custom", enabled=True, face_detector=factory
        ),
    )

    async def run() -> None:
        bridge = ReachyMiniBridge(config)
        await bridge.connect()
        assert len(built) == 1 and not bridge.faces.value.active
        for _ in range(2):
            await bridge.start()
            await _until(
                lambda: bridge.faces.value.active and bool(bridge.faces.value.faces)
            )
            await bridge.stop()
            assert built[0].closed == 0  # kept for the next session
        assert len(built) == 1
        await bridge.disconnect()

    asyncio.run(run())
    assert len(built) == 1 and built[0].closed == 1


def test_a_detector_not_asked_for_at_connect_is_built_and_released_by_the_session() -> (
    None
):
    built: list[_OwnedFaceDetector] = []

    def factory() -> _OwnedFaceDetector:
        built.append(_OwnedFaceDetector())
        return built[-1]

    config = ReachyMiniConfig(
        backend="fake",
        face_detection=FaceDetectionSettings(
            detector="custom", enabled=False, face_detector=factory
        ),
    )

    async def run() -> None:
        bridge = ReachyMiniBridge(config)
        await bridge.connect()
        assert built == []
        await bridge.start()
        await bridge.set_face_detection(True)
        assert len(built) == 1
        await bridge.stop()
        assert built[0].closed == 1  # built by the session, released with it
        await bridge.disconnect()

    asyncio.run(run())
    assert len(built) == 1 and built[0].closed == 1


def test_a_failing_detector_fails_connect_with_everything_unwound(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    robot = FakeReachyMini()
    monkeypatch.setattr(bridge_module, "build_robot", lambda backend, **kw: robot)

    def broken() -> _OwnedFaceDetector:
        raise OSError("no model")

    config = ReachyMiniConfig(
        backend="fake",
        face_detection=FaceDetectionSettings(
            detector="custom", enabled=True, face_detector=broken
        ),
    )
    bridge = ReachyMiniBridge(config)
    with pytest.raises(BridgeError, match="could not be built"):
        asyncio.run(bridge.connect())
    assert not bridge.connected
    names = [n for n, _ in robot.commands]
    assert "media.stop_recording" in names and names[-1] == "__exit__"


def test_a_part_that_does_not_answer_is_left_out_and_the_session_still_runs(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(bridge_module._camera, "CAMERA_CHECK_S", 0.2)
    monkeypatch.setattr(bridge_module._microphone, "MIC_CHECK_S", 0.2)
    robot = FakeReachyMini()
    robot.media.camera = None  # type: ignore[assignment]  # a client holding no camera
    robot.media.get_audio_sample = lambda: None  # type: ignore[method-assign]  # silent
    monkeypatch.setattr(bridge_module, "build_robot", lambda backend, **kw: robot)

    async def run() -> frozenset[str]:
        bridge = ReachyMiniBridge("fake")
        with caplog.at_level(logging.WARNING, logger="reachy_mini_bridge.bridge"):
            await bridge.connect()
        capabilities = bridge.capabilities
        await bridge.start()  # a missing part is a fact about the setup, not a failure
        assert bridge.running
        await bridge.disconnect()
        return capabilities

    assert asyncio.run(run()) == {"motion", "emotions"}
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert any("holds no camera" in w for w in warnings)
    assert any("microphone delivered no chunk" in w for w in warnings)


def test_a_cancelled_connect_unwinds_and_the_bridge_connects_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A cancel during the camera's check — a thread waiting on a frame that never
    comes — returns once that wait ends, with everything unwound; the bridge is
    reusable."""
    monkeypatch.setattr(bridge_module._camera, "CAMERA_CHECK_S", 0.5)
    silent = FakeReachyMini()
    silent.media.get_frame = lambda: None  # type: ignore[method-assign, assignment]
    robots = iter([silent, FakeReachyMini()])
    monkeypatch.setattr(
        bridge_module, "build_robot", lambda backend, **kw: next(robots)
    )

    async def run() -> bool:
        bridge = ReachyMiniBridge("fake")
        task = asyncio.create_task(bridge.connect())
        await asyncio.sleep(0.2)  # inside the camera's check
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert not bridge.connected
        async with bridge:
            return "camera" in bridge.capabilities

    assert asyncio.run(run())
    assert silent.commands[-1][0] == "__exit__"


def test_a_cancelled_start_on_a_connected_bridge_leaves_it_connected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    entered, release = threading.Event(), threading.Event()

    class _SlowWobbling(FakeReachyMini):
        def enable_wobbling(self) -> None:
            if not release.is_set():
                entered.set()
                release.wait(5)
            super().enable_wobbling()

    robot = _SlowWobbling()
    monkeypatch.setattr(bridge_module, "build_robot", lambda backend, **kw: robot)

    async def run() -> None:
        bridge = ReachyMiniBridge("fake")
        await bridge.connect()
        task = asyncio.create_task(bridge.start())
        await asyncio.to_thread(entered.wait, 5)
        task.cancel()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert bridge.connected and not bridge.running
        assert bridge.mic.latest() is None and not bridge.mic.running
        await bridge.start()  # the connection serves the next session
        assert bridge.running
        await bridge.disconnect()

    asyncio.run(run())
    names = [n for n, _ in robot.commands]
    assert names.count("media.start_recording") == 1  # one connection throughout


def test_a_cancel_during_disconnect_is_absorbed_until_it_has_finished() -> None:
    async def run() -> tuple[ReachyMiniBridge, FakeReachyMini]:
        bridge = ReachyMiniBridge("fake")
        await bridge.connect()
        robot = _fake(bridge)
        task = asyncio.create_task(bridge.disconnect())
        await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        return bridge, robot

    bridge, robot = asyncio.run(run())
    assert not bridge.connected
    assert robot.commands[-1][0] == "__exit__"
