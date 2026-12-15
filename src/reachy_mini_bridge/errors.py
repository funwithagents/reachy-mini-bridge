"""Exception types the bridge raises (specs/core/bridge.md, specs/core/robot.md, specs/core/config.md,
specs/daemon/daemon.md).

One small hierarchy so callers catch a single named base rather than guessing at
ad-hoc types. State errors (e.g. a movement verb called while motors are off) are
distinct from ``ValueError``, which the bridge reserves for out-of-range input
validation — and which ``ConfigError`` extends, since a malformed config is invalid
input data.
"""

from __future__ import annotations

__all__ = [
    "AudioInterruptedError",
    "BridgeError",
    "ConfigError",
    "DaemonError",
    "GravityCompensationUnsupportedError",
    "MotorsNotEnabledError",
    "SimSceneError",
    "SoundInterruptedError",
    "SpeechInterruptedError",
]


class BridgeError(RuntimeError):
    """Base for errors originating in the bridge's own logic (not upstream/validation)."""


class MotorsNotEnabledError(BridgeError):
    """A verb that moves the robot was called while motors were not ``enabled``.

    Raised fail-fast by the movement verb (``play_emotion``; the modes need no motors) after
    reading the live motor state, rather than silently enabling torque or sending a
    command that does nothing. The caller enables motors via
    ``set_motors_state("enabled")`` first (see specs/core/bridge.md "Motors").
    """


class GravityCompensationUnsupportedError(BridgeError):
    """``set_motors_state("gravity_compensation")`` on a daemon that cannot hold the mode.

    Raised before anything is sent, when the robot daemon's kinematics engine is not
    Placo (or cannot be read): upstream sends the mode fire-and-forget, and such a daemon
    rejects it by closing the client connection. The motor state and the connection are
    left as they were (see specs/core/bridge.md "Motors").
    """


class AudioInterruptedError(BridgeError):
    """The utterance was interrupted by a later one: ``say``, ``say_stream``,
    ``play_audio`` and ``play_audio_stream`` share the speaker's one slot for pushed
    audio, and the newest call wins. The running utterance is flushed and its call ends
    with this, in its own task at its next await — the bridge cancels no caller's task.
    An interrupted ``play_audio`` or ``play_audio_stream`` raises this class; an
    interrupted ``say`` or ``say_stream`` raises :class:`SpeechInterruptedError`, its
    subclass (see specs/audio/audio.md "One utterance at a time", specs/core/bridge.md
    "Cancellation").
    """


class SpeechInterruptedError(AudioInterruptedError):
    """The ``say`` or ``say_stream`` was interrupted by a later utterance — another
    ``say`` or ``say_stream``, or a ``play_audio`` / ``play_audio_stream``: the
    :class:`AudioInterruptedError` of the two verbs that speak text.
    """


class SoundInterruptedError(BridgeError):
    """The ``play_sound`` was interrupted by a later sound file: the robot plays one sound
    file at a time and the newest wins — another ``play_sound`` or an emotion's sound
    replaced this one, which ends with this in its own task at its next await (see
    specs/audio/audio.md "Sound files", specs/core/bridge.md "Cancellation").
    """


class DaemonError(BridgeError):
    """The bridge could not bring up, find, or stop a ``reachy-mini-daemon``.

    Raised by ``daemon.start_daemon`` (and so ``managed_daemon``) (see specs/daemon/daemon.md): a missing launcher, a
    busy port under ``spawn="always"``, a child that exits or never becomes ready
    within ``startup_timeout``.
    """


class ConfigError(ValueError):
    """A malformed ``ReachyMiniConfig`` (see specs/core/config.md).

    A ``ValueError`` — the same taxonomy tts-engine uses — so a caller can catch either
    ``ConfigError`` for the specific type or ``ValueError`` for any bad-config surface.
    """


class SimSceneError(BridgeError):
    """A sim-scene request failed: the daemon at the address does not serve the bridge's
    sim-scene endpoint (it was not launched through ``reachy_mini_bridge.testing.sim_scene``), it
    is unreachable, or it refused the request (an unknown body, a malformed pose). See
    specs/testing/sim_scene.md.
    """
