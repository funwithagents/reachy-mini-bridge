"""Functional tests for ReachyMiniConfig (specs/core/config.md).

Builds configs the way a caller would — from dicts, JSON strings, and files — and pins
the validation rules and the derived views the bridge consumes. Imports `reachy_mini` only
through the `robot` key check (no daemon).
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any

import pytest

from reachy_mini_bridge.config import (
    KINEMATICS_ENGINES,
    UPSTREAM_KINEMATICS_ENGINES,
    ApproachSettings,
    BaseFollowingSettings,
    DaemonConfig,
    FaceDetectionSettings,
    MirroringSettings,
    MotionSettings,
    PersonalSpaceSettings,
    ReachyMiniConfig,
    SimAudioSettings,
    SimCameraSettings,
    SimDisplaySettings,
    TrackingSettings,
)
from reachy_mini_bridge.errors import ConfigError
from reachy_mini_bridge.face_detection import DETECT_WIDTH

_REPO_ROOT = Path(__file__).resolve().parent.parent


def test_defaults() -> None:
    cfg = ReachyMiniConfig()
    assert ReachyMiniConfig.from_dict({}) == cfg
    # Detection is opt-in (specs/vision/user_perception.md): no detector, no detection, and
    # tracking off since it needs a detector.
    assert cfg.face_detection == FaceDetectionSettings(detector=None, enabled=False)
    # tracking off, its posture on for when it runs (specs/core/config.md "`motion.tracking`")
    tracking = cfg.motion.tracking
    assert tracking.enabled is False and tracking.focus is False
    # tuned with a person in front of a Lite (2026-11-03)
    assert tracking.mirroring == MirroringSettings(enabled=True, gain=1.0, max_deg=20.0)
    assert tracking.approach == ApproachSettings(enabled=True, lean_mm=15.0)
    assert tracking.personal_space == PersonalSpaceSettings(
        enabled=True, distance_m=0.40, max_back_mm=20.0, span_m=0.20, exit_margin_m=None
    )
    # the shipped detector's default width, twice upstream's 320; null is the full frame
    assert cfg.face_detection.width == DETECT_WIDTH == 640
    # the base follows the person by default (specs/core/config.md "`motion.base_following`")
    assert cfg.motion.base_following == BaseFollowingSettings(
        enabled=True, deadband_deg=20.0, hold_s=20.0, lag_s=0.8
    )
    # the frame delay: a frame aimed against the pose at its arrival
    assert cfg.motion.tracking.frame_delay_s == 0.0
    # the head's tilt limit, measured on a Lite (specs/motion/motion.md "The tilt limit")
    assert cfg.motion.max_tilt_deg == 25.0


def test_the_repo_example_parses() -> None:
    """`examples/configs/full.json` is a valid config; tests/test_docs_consistency.py checks it
    names every field."""
    cfg = ReachyMiniConfig.from_json_file(
        _REPO_ROOT / "examples" / "configs" / "full.json"
    )
    assert cfg.backend == "sim"


def test_from_json_and_from_json_file_delegate_to_from_dict(tmp_path: Path) -> None:
    data = {"backend": "fake", "daemon": {"headless": False}, "tts": None}
    text = json.dumps(data)
    path = tmp_path / "robot.json"
    path.write_text(text)
    assert (
        ReachyMiniConfig.from_dict(data)
        == ReachyMiniConfig.from_json(text)
        == ReachyMiniConfig.from_json_file(path)
        == ReachyMiniConfig.from_json_file(str(path))
    )
    assert ReachyMiniConfig.from_json(text).daemon.headless is False
    # The nested blocks carry the same trio.
    block = '{"spawn": "auto", "scene": "minimal"}'
    block_path = tmp_path / "daemon.json"
    block_path.write_text(block)
    assert (
        DaemonConfig.from_json(block)
        == DaemonConfig.from_json_file(block_path)
        == DaemonConfig(spawn="auto", scene="minimal")
    )

    bad = tmp_path / "bad.json"
    bad.write_text("{nope")
    with pytest.raises(ConfigError, match="bad.json"):
        ReachyMiniConfig.from_json_file(bad)
    with pytest.raises(ConfigError, match="Invalid JSON"):
        ReachyMiniConfig.from_json("{nope")


def test_config_error_is_a_value_error() -> None:
    with pytest.raises(ValueError):
        ReachyMiniConfig.from_dict({"backend": "bogus"})


@pytest.mark.parametrize(
    "data, fragment",
    [
        ({"backend": "bogus"}, "backend"),
        ({"backned": "fake"}, "backned"),
        ({"daemon": {"spwan": "auto"}}, "spwan"),
        ({"audio": {"profile": []}}, "profile"),
        ([], "object"),
        ({"robot": "x"}, "robot"),
        ({"daemon": []}, "daemon"),
        ({"audio": 3}, "audio"),
        ({"daemon": {"camera": "webcam"}}, r"daemon\.camera"),
        ({"face_detection": []}, "face_detection"),
        ({"motion": True}, "motion"),
        ({"motion": {"breathing": True}}, "breathing"),
        # the block is `face_detection` (specs/core/config.md); `faces` is unknown
        ({"faces": {"detector": "yunet", "detection": True}}, "faces"),
    ],
)
def test_shape_and_key_errors(data: object, fragment: str) -> None:
    with pytest.raises(ConfigError, match=fragment):
        ReachyMiniConfig.from_dict(data)  # type: ignore[arg-type]


def test_robot_keys_checked_against_upstream_signature() -> None:
    ok = {
        "host": "h",
        "port": 1,
        "connection_mode": "network",
        "media_backend": "local",
        "timeout": 2.0,
        "robot_name": "r",
    }
    assert ReachyMiniConfig.from_dict({"robot": ok}).robot == ok
    with pytest.raises(ConfigError, match="hots"):
        ReachyMiniConfig.from_dict({"robot": {"hots": "x"}})


def test_reserved_robot_keys_rejected() -> None:
    with pytest.raises(ConfigError, match="'backend'"):
        ReachyMiniConfig.from_dict({"backend": "sim", "robot": {"use_sim": True}})
    with pytest.raises(ConfigError, match="'daemon.spawn'"):
        ReachyMiniConfig.from_dict({"backend": "sim", "robot": {"spawn_daemon": True}})


def test_spawn_requires_a_backend_with_a_daemon() -> None:
    with pytest.raises(ConfigError, match="'fake' has no daemon"):
        ReachyMiniConfig.from_dict({"backend": "fake", "daemon": {"spawn": "auto"}})
    for backend in ("sim", "real"):
        cfg = ReachyMiniConfig.from_dict(
            {"backend": backend, "daemon": {"spawn": "always"}}
        )
        assert cfg.daemon.spawn == "always"
        assert cfg.manages_daemon
    with pytest.raises(ConfigError, match="daemon.spawn"):
        ReachyMiniConfig.from_dict({"backend": "sim", "daemon": {"spawn": "maybe"}})


def test_a_sim_config_switches_to_a_spawned_real_daemon_by_backend_alone() -> None:
    sim = {
        "backend": "sim",
        "daemon": {
            "spawn": "auto",
            "headless": False,
            "scene": "minimal",
            "preload_datasets": True,
            "startup_timeout": 60,
        },
    }
    real = ReachyMiniConfig.from_dict({**sim, "backend": "real"})
    assert real.backend == "real"
    assert real.daemon == ReachyMiniConfig.from_dict(sim).daemon


def test_spawn_requires_loopback_host() -> None:
    # A wireless robot runs its own daemon: the bridge never spawns one elsewhere.
    with pytest.raises(ConfigError, match="loopback"):
        ReachyMiniConfig.from_dict(
            {
                "backend": "real",
                "daemon": {"spawn": "auto"},
                "robot": {"host": "192.168.1.42"},
            }
        )
    base = {"backend": "sim", "daemon": {"spawn": "auto"}}
    with pytest.raises(ConfigError, match="loopback"):
        ReachyMiniConfig.from_dict({**base, "robot": {"host": "10.0.0.5"}})
    for host in ("127.0.0.1", "localhost"):
        assert ReachyMiniConfig.from_dict({**base, "robot": {"host": host}}).robot == {
            "host": host
        }
    # IPv6 loopback is refused: upstream's client cannot form a URL from it.
    with pytest.raises(ConfigError, match="127.0.0.1"):
        ReachyMiniConfig.from_dict({**base, "robot": {"host": "::1"}})
    # Without daemon management any host is fine.
    ReachyMiniConfig.from_dict({"backend": "sim", "robot": {"host": "10.0.0.5"}})


def test_effective_robot_options_fill_in_for_a_managed_daemon() -> None:
    managed = ReachyMiniConfig.from_dict(
        {"backend": "sim", "daemon": {"spawn": "auto"}}
    )
    assert managed.manages_daemon
    assert managed.effective_robot_options() == {
        "host": "127.0.0.1",
        "port": 8000,
        "connection_mode": "network",
        "media_backend": "local",
    }
    kept = ReachyMiniConfig.from_dict(
        {
            "backend": "sim",
            "daemon": {"spawn": "auto"},
            "robot": {"port": 9100, "media_backend": "no_media", "timeout": 1.0},
        }
    )
    assert kept.effective_robot_options() == {
        "host": "127.0.0.1",
        "port": 9100,
        "connection_mode": "network",
        "media_backend": "no_media",
        "timeout": 1.0,
    }
    real = ReachyMiniConfig.from_dict({"backend": "real", "daemon": {"spawn": "auto"}})
    assert real.effective_robot_options() == managed.effective_robot_options()
    plain = ReachyMiniConfig.from_dict({"backend": "sim", "robot": {"timeout": 1.0}})
    assert not plain.manages_daemon
    assert plain.effective_robot_options() == {"timeout": 1.0}


def test_tts_block_shape() -> None:
    block = {
        "module": {"type": "elevenlabs", "voice_id": "v"},
        "player": {"device": None},
    }
    cfg = ReachyMiniConfig.from_dict({"tts": block})
    assert cfg.tts == block
    assert cfg.tts is not block  # a copy, but verbatim
    assert ReachyMiniConfig.from_dict({"tts": None}).tts is None
    for bad in (
        {"tts": {}},
        {"tts": {"module": "elevenlabs"}},
        {"tts": {"module": {"type": ""}}},
        {"tts": {"module": {"type": 3}}},
        {"tts": "elevenlabs"},
    ):
        with pytest.raises(ConfigError, match="tts"):
            ReachyMiniConfig.from_dict(bad)


def test_audio_xvf3800_shape() -> None:
    profile = [["AEC_ENABLED", [1]], ["AGC_MAX_GAIN", [0.5, 1]]]
    cfg = ReachyMiniConfig.from_dict({"audio": {"xvf3800": profile}})
    assert cfg.audio.xvf3800 == profile
    for bad in (
        {"audio": {"xvf3800": "high"}},
        {"audio": {"xvf3800": [["AEC_ENABLED"]]}},
        {"audio": {"xvf3800": [[1, [1]]]}},
        {"audio": {"xvf3800": [["AEC_ENABLED", 1]]}},
    ):
        with pytest.raises(ConfigError, match="xvf3800"):
            ReachyMiniConfig.from_dict(bad)


@pytest.mark.parametrize(
    ("daemon", "fragment"),
    [
        ({"headless": "yes"}, "daemon"),
        ({"preload_datasets": 1}, "daemon"),
        ({"startup_timeout": 0}, "daemon"),
        ({"startup_timeout": True}, "daemon"),
        ({"startup_timeout": "45"}, "daemon"),
        # What Python's JSON parser makes of `Infinity`, `-Infinity` and `NaN`: a
        # deadline built from one is never reached (specs/core/config.md).
        ({"startup_timeout": float("inf")}, "startup_timeout.*finite"),
        ({"startup_timeout": float("-inf")}, "startup_timeout.*finite"),
        ({"startup_timeout": float("nan")}, "startup_timeout.*finite"),
        ({"scene": ""}, "daemon"),
        ({"scene": 3}, "daemon"),
        ({"kinematics_engine": "Placo"}, "kinematics_engine"),
        ({"kinematics_engine": 1}, "kinematics_engine"),
        ({"kinematics_engine": None}, "kinematics_engine"),
    ],
)
def test_daemon_field_types(daemon: dict[str, object], fragment: str) -> None:
    with pytest.raises(ConfigError, match=fragment):
        ReachyMiniConfig.from_dict({"backend": "sim", "daemon": daemon})


def test_daemon_kinematics_engine_is_a_config_choice() -> None:
    """`daemon.kinematics_engine` takes the bridge's three words, defaults to upstream's
    analytical engine, and maps each word onto the name upstream's flag takes
    (specs/core/config.md "Kinematics engines"); the choice loads whatever is installed."""
    assert ReachyMiniConfig.from_dict({"backend": "sim"}).daemon.kinematics_engine == (
        "analytical"
    )
    for engine in KINEMATICS_ENGINES:
        config = ReachyMiniConfig.from_dict(
            {
                "backend": "real",
                "daemon": {"spawn": "auto", "kinematics_engine": engine},
            }
        )
        assert config.daemon.kinematics_engine == engine
    assert set(UPSTREAM_KINEMATICS_ENGINES) == set(KINEMATICS_ENGINES)
    assert UPSTREAM_KINEMATICS_ENGINES == {
        "analytical": "AnalyticalKinematics",
        "placo": "Placo",
    }
    # `nn` left with upstream's NN engine (removed in reachy-mini 1.14).
    with pytest.raises(ConfigError, match="kinematics_engine.*analytical.*placo"):
        ReachyMiniConfig.from_dict(
            {"backend": "sim", "daemon": {"kinematics_engine": "nn"}}
        )
    # Upstream's own name is not a bridge word: the error names the field and the words.
    with pytest.raises(ConfigError, match="kinematics_engine.*analytical.*placo"):
        ReachyMiniConfig.from_dict(
            {"backend": "sim", "daemon": {"kinematics_engine": "AnalyticalKinematics"}}
        )


def test_daemon_camera_selects_a_webcam() -> None:
    cfg = ReachyMiniConfig.from_dict(
        {
            "backend": "sim",
            "daemon": {
                "spawn": "auto",
                "camera": {"source": "webcam", "device": 1, "hfov_deg": 62},
            },
        }
    )
    assert cfg.daemon.camera == SimCameraSettings(
        source="webcam", device=1, hfov_deg=62.0
    )
    assert isinstance(cfg.daemon.camera.hfov_deg, float)
    linux = SimCameraSettings.from_json('{"source": "webcam", "device": "/dev/video2"}')
    assert linux == SimCameraSettings(source="webcam", device="/dev/video2")


@pytest.mark.parametrize(
    ("camera", "key"),
    [
        ({"source": "usb"}, "source"),
        ({"device": ""}, "device"),
        ({"device": -1}, "device"),
        ({"device": True}, "device"),
        ({"device": 1.5}, "device"),
        ({"hfov_deg": 1}, "hfov_deg"),
        ({"hfov_deg": 179}, "hfov_deg"),
        ({"hfov_deg": "70"}, "hfov_deg"),
        ({"hfov_deg": True}, "hfov_deg"),
        ({"fov": 70}, "fov"),
    ],
)
def test_daemon_camera_rejects_bad_values(camera: dict[str, object], key: str) -> None:
    with pytest.raises(ConfigError, match=key):
        ReachyMiniConfig.from_dict({"backend": "sim", "daemon": {"camera": camera}})


def test_daemon_audio_names_the_sim_robot_s_devices() -> None:
    """specs/core/config.md `daemon.audio`: a name per direction, `null` for upstream's
    choice — the default for both."""
    assert ReachyMiniConfig().daemon.audio == SimAudioSettings()
    cfg = ReachyMiniConfig.from_dict(
        {"backend": "sim", "daemon": {"audio": {"input_device": "BlackHole 2ch"}}}
    )
    assert cfg.daemon.audio == SimAudioSettings(input_device="BlackHole 2ch")
    both = SimAudioSettings.from_json(
        '{"input_device": "BlackHole 2ch", "output_device": "Null Output"}'
    )
    assert both.output_device == "Null Output"


@pytest.mark.parametrize(
    ("audio", "key"),
    [
        ({"input_device": ""}, "input_device"),
        ({"output_device": 3}, "output_device"),
        ({"microphone": "BlackHole"}, "microphone"),
        ("BlackHole", "daemon.audio"),
        ({"discard_output": "yes"}, "discard_output"),
        ({"discard_output": 1}, "discard_output"),
        (
            {"discard_output": True, "output_device": "Null Output"},
            "contradict each other",
        ),
    ],
)
def test_daemon_audio_rejects_bad_values(audio: object, key: str) -> None:
    with pytest.raises(ConfigError, match=key):
        ReachyMiniConfig.from_dict({"backend": "sim", "daemon": {"audio": audio}})


def test_daemon_audio_discards_the_output_on_request() -> None:
    """specs/core/config.md `daemon.audio.discard_output`: off by default, on beside a
    named microphone, never beside a named speaker (tested above)."""
    assert ReachyMiniConfig().daemon.audio.discard_output is False
    cfg = ReachyMiniConfig.from_dict(
        {
            "backend": "sim",
            "daemon": {
                "audio": {"input_device": "CABLE Output", "discard_output": True}
            },
        }
    )
    assert cfg.daemon.audio == SimAudioSettings(
        input_device="CABLE Output", discard_output=True
    )
    off = SimAudioSettings.from_json('{"discard_output": false, "output_device": "X"}')
    assert off == SimAudioSettings(output_device="X")


def test_daemon_sim_displays_turn_on_a_viewer_display() -> None:
    cfg = ReachyMiniConfig.from_dict(
        {
            "backend": "sim",
            "daemon": {"headless": False, "sim_displays": {"camera_overlay": True}},
        }
    )
    assert cfg.daemon.sim_displays == SimDisplaySettings(camera_overlay=True)
    assert cfg.daemon.sim_displays.enabled() == ["camera_overlay"]
    # Every display parses, and the ones on are listed in SIM_DISPLAYS order whatever
    # the order they were written in.
    every = SimDisplaySettings.from_json(
        '{"face_markers": true, "robot_gaze": true, "camera_overlay": true}'
    )
    assert every == SimDisplaySettings(
        camera_overlay=True, robot_gaze=True, face_markers=True
    )
    assert every.enabled() == ["camera_overlay", "robot_gaze", "face_markers"]
    assert SimDisplaySettings.from_json('{"camera_overlay": true}').enabled() == [
        "camera_overlay"
    ]


def test_daemon_sim_displays_need_the_viewer() -> None:
    """A display is drawn in the viewer window; with the headless daemon (the default)
    there is none, so the config says so instead of silently showing nothing."""
    for name in ("robot_gaze", "face_markers"):
        with pytest.raises(ConfigError, match=rf"sim_displays\.{name}.*headless"):
            ReachyMiniConfig.from_dict(
                {"backend": "sim", "daemon": {"sim_displays": {name: True}}}
            )
    with pytest.raises(ConfigError, match=r"sim_displays\.camera_overlay.*headless"):
        ReachyMiniConfig.from_dict(
            {"backend": "sim", "daemon": {"sim_displays": {"camera_overlay": True}}}
        )
    off = ReachyMiniConfig.from_dict(
        {"backend": "sim", "daemon": {"sim_displays": {"camera_overlay": False}}}
    )
    assert off.daemon.headless and off.daemon.sim_displays.enabled() == []


@pytest.mark.parametrize(
    "displays",
    [{"camera_overlay": "yes"}, {"camera_overlay": 1}, {"hud": True}, "camera_overlay"],
)
def test_daemon_sim_displays_reject_bad_values(displays: object) -> None:
    with pytest.raises(ConfigError, match=r"daemon\.sim_displays"):
        ReachyMiniConfig.from_dict(
            {"backend": "sim", "daemon": {"headless": False, "sim_displays": displays}}
        )


def test_face_detection_block_sets_the_detector_the_switch_and_the_knobs() -> None:
    custom = ReachyMiniConfig.from_dict(
        {"face_detection": {"detector": "custom", "enabled": False}}
    )
    assert custom.face_detection == FaceDetectionSettings(
        detector="custom", enabled=False
    )
    yunet = ReachyMiniConfig.from_json(
        '{"face_detection": {"detector": "yunet", "enabled": true, "width": 640,'
        ' "score_threshold": 0.75, "target_fps": 2.5, "max_distance_m": 2}}'
    )
    assert yunet.face_detection == FaceDetectionSettings(
        detector="yunet",
        enabled=True,
        width=640,
        score_threshold=0.75,
        target_fps=2.5,
        max_distance_m=2.0,
    )
    whole = ReachyMiniConfig.from_dict({"face_detection": {"target_fps": 5}})
    assert whole.face_detection.target_fps == 5.0
    nulls = ReachyMiniConfig.from_dict(
        {
            "face_detection": {
                "detector": None,
                "width": None,
                "score_threshold": None,
                "target_fps": None,
                "max_distance_m": None,
            }
        }
    )
    assert nulls.face_detection.detector is None
    assert nulls.face_detection.width is None
    assert nulls.face_detection.score_threshold is None
    assert nulls.face_detection.target_fps is None
    assert nulls.face_detection.max_distance_m is None


@pytest.mark.parametrize(
    "data",
    [
        {"face_detection": {"enabled": True}},
        {"motion": {"tracking": {"enabled": True}}},
        {
            "face_detection": {"enabled": True},
            "motion": {"tracking": {"enabled": True}},
        },
        {"face_detection": {"detector": None, "enabled": True}},
    ],
)
def test_a_switch_on_without_a_detector_is_a_config_error(data: dict[str, Any]) -> None:
    """The cross-block rule (specs/core/config.md): detection and tracking need a detector."""
    with pytest.raises(ConfigError, match=r"face_detection\.detector") as info:
        ReachyMiniConfig.from_dict(data)
    message = str(info.value)
    if data.get("face_detection", {}).get("enabled"):
        assert "face_detection.enabled" in message
    if data.get("motion", {}).get("tracking", {}).get("enabled"):
        assert "motion.tracking.enabled" in message
    assert "yunet" in message  # the message points at the shipped detector
    # The same switches with a detector named are valid.
    block = {**data.get("face_detection", {}), "detector": "yunet"}
    cfg = ReachyMiniConfig.from_dict({**data, "face_detection": block})
    assert cfg.face_detection.detector == "yunet"


@pytest.mark.parametrize(
    ("block", "field"),
    [
        ({"detector": "local"}, r"face_detection\.detector"),
        ({"detector": "daemon"}, r"face_detection\.detector"),
        ({"detector": 1}, r"face_detection\.detector"),
        ({"detector": True}, r"face_detection\.detector"),
        ({"enabled": "yes"}, r"face_detection\.enabled"),
        ({"enabled": 1}, r"face_detection\.enabled"),
        ({"detection": True}, "detection"),
        ({"detecter": "yunet"}, "detecter"),
        ({"face_detector": "my.module:Yunet"}, r"face_detection\.face_detector"),
        ({"width": 0}, r"face_detection\.width"),
        ({"width": -1}, r"face_detection\.width"),
        ({"width": 320.0}, r"face_detection\.width"),
        ({"width": True}, r"face_detection\.width"),
        ({"width": "320"}, r"face_detection\.width"),
        ({"score_threshold": 0}, r"face_detection\.score_threshold"),
        ({"score_threshold": 1}, r"face_detection\.score_threshold"),
        ({"score_threshold": -0.5}, r"face_detection\.score_threshold"),
        ({"score_threshold": float("nan")}, r"face_detection\.score_threshold"),
        ({"score_threshold": True}, r"face_detection\.score_threshold"),
        ({"score_threshold": "0.7"}, r"face_detection\.score_threshold"),
        ({"target_fps": 0}, r"face_detection\.target_fps"),
        ({"target_fps": -2}, r"face_detection\.target_fps"),
        ({"target_fps": float("nan")}, r"face_detection\.target_fps"),
        ({"target_fps": float("inf")}, r"face_detection\.target_fps"),
        ({"target_fps": True}, r"face_detection\.target_fps"),
        ({"max_distance_m": 0}, r"face_detection\.max_distance_m"),
        ({"max_distance_m": -1.5}, r"face_detection\.max_distance_m"),
        ({"max_distance_m": float("inf")}, r"face_detection\.max_distance_m"),
        ({"max_distance_m": True}, r"face_detection\.max_distance_m"),
        ({"max_distance_m": "2"}, r"face_detection\.max_distance_m"),
        ({"target_fps": "5"}, r"face_detection\.target_fps"),
    ],
)
def test_face_detection_block_rejects_bad_values(
    block: dict[str, object], field: str
) -> None:
    with pytest.raises(ConfigError, match=field):
        ReachyMiniConfig.from_dict({"face_detection": block})


def test_motion_block_sets_the_switches() -> None:
    cfg = ReachyMiniConfig.from_dict(
        {
            "motion": {
                "presence": False,
                "idle": "hold",
                "wobbling": False,
                "tracking": {"enabled": False},
            }
        }
    )
    assert cfg.motion == MotionSettings(presence=False, idle="hold", wobbling=False)
    cfg = ReachyMiniConfig.from_dict({"motion": {"idle": "custom"}})
    assert cfg.motion == MotionSettings(presence=True, idle="custom", idle_move=None)
    cfg = ReachyMiniConfig.from_json('{"motion": {"wobbling": false}}')
    assert cfg.motion == MotionSettings(wobbling=False)
    cfg = ReachyMiniConfig.from_dict(
        {
            "face_detection": {"detector": "custom"},
            "motion": {
                "tracking": {
                    "enabled": True,
                    "focus": True,
                    "mirroring": {"gain": 1.5},
                    "approach": {"enabled": False},
                    "personal_space": {"distance_m": 0.5, "span_m": 0.2},
                }
            },
        }
    )
    # a sub-object given in part keeps the defaults of the rest
    assert cfg.motion == MotionSettings(
        tracking=TrackingSettings(
            enabled=True,
            focus=True,
            mirroring=MirroringSettings(gain=1.5),
            approach=ApproachSettings(enabled=False),
            personal_space=PersonalSpaceSettings(distance_m=0.5, span_m=0.2),
        )
    )


def test_tracking_is_an_object_and_a_boolean_points_at_it() -> None:
    """The clean break (specs/core/config.md "`motion.tracking`"): the boolean the block
    used to take is refused with the object it now means."""
    with pytest.raises(ConfigError, match=r'\{"enabled": true\}'):
        ReachyMiniConfig.from_dict({"motion": {"tracking": True}})
    with pytest.raises(ConfigError, match=r'\{"enabled": false\}'):
        ReachyMiniConfig.from_dict({"motion": {"tracking": False}})


def test_the_exit_margin_is_null_by_default_and_a_number_when_set() -> None:
    assert ReachyMiniConfig().motion.tracking.personal_space.exit_margin_m is None
    cfg = ReachyMiniConfig.from_dict(
        {"motion": {"tracking": {"personal_space": {"exit_margin_m": 0.08}}}}
    )
    assert cfg.motion.tracking.personal_space.exit_margin_m == 0.08
    explicit_null = ReachyMiniConfig.from_dict(
        {"motion": {"tracking": {"personal_space": {"exit_margin_m": None}}}}
    )
    assert explicit_null.motion.tracking.personal_space.exit_margin_m is None


def test_the_old_personal_distance_key_names_its_new_name() -> None:
    with pytest.raises(ConfigError, match=r"motion\.tracking\.personal_space"):
        ReachyMiniConfig.from_dict(
            {"motion": {"tracking": {"personal_distance": {"distance_m": 0.4}}}}
        )


def test_tracking_settings_are_frozen() -> None:
    """The runtime API's object: changed with `replace`, never mutated in place."""
    settings = TrackingSettings()
    with pytest.raises(dataclasses.FrozenInstanceError):
        settings.enabled = True  # type: ignore[misc]
    assert dataclasses.replace(settings, enabled=True).enabled


@pytest.mark.parametrize(
    ("tracking", "field"),
    [
        ({"enabled": 1}, r"motion\.tracking\.enabled"),
        ({"focus": "yes"}, r"motion\.tracking\.focus"),
        ({"mirror": {}}, "mirror"),
        ({"mirroring": True}, r"motion\.tracking\.mirroring"),
        ({"mirroring": {"enabled": "on"}}, r"mirroring\.enabled"),
        ({"mirroring": {"gain": -0.1}}, r"mirroring\.gain"),
        ({"mirroring": {"gain": True}}, r"mirroring\.gain"),
        ({"mirroring": {"max_deg": 0}}, r"mirroring\.max_deg"),
        ({"mirroring": {"max_deg": 31}}, r"mirroring\.max_deg"),
        ({"mirroring": {"deadband_deg": 3}}, "deadband_deg"),
        ({"approach": {"lean_mm": -1}}, r"approach\.lean_mm"),
        ({"approach": {"lean_mm": 40}}, r"approach\.lean_mm"),
        ({"approach": {"lean_mm": float("nan")}}, r"approach\.lean_mm"),
        ({"personal_space": {"distance_m": 0}}, r"personal_space\.distance_m"),
        ({"personal_space": {"max_back_mm": 31}}, r"max_back_mm"),
        ({"personal_space": {"span_m": 0}}, r"personal_space\.span_m"),
        ({"personal_space": {"span_m": float("inf")}}, r"span_m"),
        ({"personal_space": {"radius_m": 0.3}}, "radius_m"),
        ({"personal_space": {"exit_margin_m": 0}}, r"personal_space\.exit_margin_m"),
        ({"personal_space": {"exit_margin_m": -0.01}}, r"exit_margin_m"),
        ({"personal_space": {"exit_margin_m": "5cm"}}, r"exit_margin_m"),
    ],
)
def test_tracking_rejects_bad_values(tracking: dict[str, object], field: str) -> None:
    with pytest.raises(ConfigError, match=field):
        ReachyMiniConfig.from_dict({"motion": {"tracking": tracking}})


def test_base_following_parses_in_part_and_is_frozen() -> None:
    """`motion.base_following` (specs/core/config.md): a partial object keeps the rest
    of the defaults, a boolean is refused pointing at the object, and the object is
    the runtime API's, changed with `replace`."""
    cfg = ReachyMiniConfig.from_dict(
        {"motion": {"base_following": {"deadband_deg": 15, "hold_s": 0}}}
    )
    assert cfg.motion.base_following == BaseFollowingSettings(
        enabled=True, deadband_deg=15.0, hold_s=0.0
    )
    with pytest.raises(ConfigError, match=r'\{"enabled": false\}'):
        ReachyMiniConfig.from_dict({"motion": {"base_following": False}})
    settings = BaseFollowingSettings()
    with pytest.raises(dataclasses.FrozenInstanceError):
        settings.enabled = False  # type: ignore[misc]
    assert dataclasses.replace(settings, enabled=False).enabled is False


@pytest.mark.parametrize(
    ("block", "field"),
    [
        ({"enabled": "yes"}, r"motion\.base_following\.enabled"),
        ({"deadband_deg": 0}, r"base_following\.deadband_deg"),
        ({"deadband_deg": 61}, r"base_following\.deadband_deg"),
        ({"deadband_deg": float("nan")}, r"deadband_deg"),
        ({"hold_s": -1}, r"base_following\.hold_s"),
        ({"lag_s": -0.1}, r"base_following\.lag_s"),
        ({"lag_s": "soon"}, r"base_following\.lag_s"),
        ({"ease_s": 1.5}, "ease_s"),
    ],
)
def test_base_following_rejects_bad_values(
    block: dict[str, object], field: str
) -> None:
    with pytest.raises(ConfigError, match=field):
        ReachyMiniConfig.from_dict({"motion": {"base_following": block}})


@pytest.mark.parametrize(
    ("block", "field"),
    [
        ({"presence": "yes"}, r"motion\.presence"),
        ({"wobbling": "yes"}, r"motion\.wobbling"),
        ({"tracking": 1}, r"motion\.tracking"),
        ({"tracking": "on"}, r"motion\.tracking"),
        ({"idle": True}, r"motion\.idle"),
        ({"idle": "breathe"}, r"motion\.idle"),
        ({"idle": ""}, r"motion\.idle"),
        ({"idle": None}, r"motion\.idle"),
    ],
)
def test_motion_block_rejects_bad_values(block: dict[str, object], field: str) -> None:
    with pytest.raises(ConfigError, match=field):
        ReachyMiniConfig.from_dict({"motion": block})


def test_motion_idle_move_is_python_only() -> None:
    with pytest.raises(ConfigError, match="set from code"):
        ReachyMiniConfig.from_dict({"motion": {"idle_move": "my.module:Nod"}})

    def factory() -> object:
        raise AssertionError("the config layer never calls the factory")

    settings = MotionSettings(idle="custom", idle_move=factory)  # type: ignore[arg-type]
    assert ReachyMiniConfig(motion=settings).motion.idle_move is factory


def test_idle_modes_match_the_motion_loops_type() -> None:
    from typing import get_args

    from reachy_mini_bridge.config import IDLE_MODES
    from reachy_mini_bridge.motion import IdleMode

    assert get_args(IdleMode.__value__) == IDLE_MODES


@pytest.mark.parametrize("value", [0, -5, 35.5, "25", True, float("nan")])
def test_max_tilt_is_a_positive_number_up_to_upstream_s_cone(value: object) -> None:
    with pytest.raises(ConfigError, match=r"motion\.max_tilt_deg"):
        ReachyMiniConfig.from_dict({"motion": {"max_tilt_deg": value}})


def test_max_tilt_parses_up_to_upstream_s_cone() -> None:
    assert (
        ReachyMiniConfig.from_dict({"motion": {"max_tilt_deg": 35}}).motion.max_tilt_deg
        == 35.0
    )


@pytest.mark.parametrize("value", [0.12, 0.0, "estimate"])
def test_the_frame_delay_is_a_number_or_estimate(value: object) -> None:
    cfg = ReachyMiniConfig.from_dict({"motion": {"tracking": {"frame_delay_s": value}}})
    assert cfg.motion.tracking.frame_delay_s == value


@pytest.mark.parametrize("value", [-0.01, 0.6, "auto", True, None])
def test_a_frame_delay_is_within_the_estimate_s_range(value: object) -> None:
    with pytest.raises(ConfigError, match=r"motion\.tracking\.frame_delay_s"):
        ReachyMiniConfig.from_dict({"motion": {"tracking": {"frame_delay_s": value}}})


def _write_voice(folder: Path) -> None:
    import wave

    with wave.open(str(folder / "hi.wav"), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(16000)
        out.writeframes(b"\0\0" * 160)


def test_a_config_files_relative_paths_are_found_next_to_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """From another working directory, a relative scene file and a relative voice file
    of a config file resolve against the file's own folder."""
    from reachy_mini_bridge import ReachyMiniBridge

    folder = tmp_path / "robot"
    folder.mkdir()
    _write_voice(folder)
    (folder / "props.xml").write_text("<mujoco/>")
    data = {
        "backend": "sim",
        "daemon": {"scene": "props.xml"},
        "tts": {
            "module": {"type": "audiofile", "files": [{"text": "hi", "file": "hi.wav"}]}
        },
    }
    path = folder / "robot.json"
    path.write_text(json.dumps(data))
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)

    config = ReachyMiniConfig.from_json_file("../robot/robot.json")

    assert config.daemon.scene == str(folder.resolve() / "props.xml")
    assert config.tts is not None
    assert config.tts["module"]["base_dir"] == str(folder.resolve())
    bridge = ReachyMiniBridge.from_json_file(path)
    assert bridge.synthesizer_error is None  # hi.wav found next to the file
    # From a dict, the working directory: the voice file is not there.
    assert ReachyMiniConfig.from_dict(data).daemon.scene == "props.xml"
    assert ReachyMiniBridge.from_dict(data).synthesizer_error is not None


def test_an_explicit_base_dir_wins_over_the_files_folder(tmp_path: Path) -> None:
    from reachy_mini_bridge import ReachyMiniBridge

    elsewhere = tmp_path / "assets"
    elsewhere.mkdir()
    _write_voice(elsewhere)
    data = {
        "backend": "sim",
        "daemon": {"scene": "props.xml"},
        "tts": {
            "module": {"type": "audiofile", "files": [{"text": "hi", "file": "hi.wav"}]}
        },
    }
    path = tmp_path / "robot.json"
    path.write_text(json.dumps(data))

    config = ReachyMiniConfig.from_json_file(path, base_dir=elsewhere)

    assert config.daemon.scene == str(elsewhere.resolve() / "props.xml")
    assert ReachyMiniBridge.from_json_file(path).synthesizer_error is not None
    assert (
        ReachyMiniBridge.from_json_file(path, base_dir=elsewhere).synthesizer_error
        is None
    )
