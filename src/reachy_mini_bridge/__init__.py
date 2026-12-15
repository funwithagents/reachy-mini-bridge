"""Reachy Mini Bridge — a stable layer between the Reachy Mini robot and whatever
drives it (a human, a service, an LLM/agent).

Two layers: the connection seam (``robot``, with a first-party ``fake`` backend) and
the human-units interaction bridge (``bridge`` and its sessions). Configure it with a ``ReachyMiniConfig`` (``config``) — a dict, a
JSON string, or a JSON file — and drive it through ``ReachyMiniBridge``::

    from reachy_mini_bridge import ReachyMiniBridge

    async with ReachyMiniBridge.from_json_file("robot.json") as bridge:
        await bridge.say("hello")

See specs/_overview.md for the architecture and specs/_index.md for each concept.
"""

from .audio import SpeechSynthesizer, StreamingSpeechSynthesizer, TTSEngineSynthesizer
from .bridge import ReachyMiniBridge
from .camera import CameraFrame
from .config import (
    ApproachSettings,
    BaseFollowingSettings,
    MirroringSettings,
    PersonalSpaceSettings,
    ReachyMiniConfig,
    TrackingSettings,
)
from .daemon import DaemonInfo
from .errors import (
    AudioInterruptedError,
    BridgeError,
    ConfigError,
    GravityCompensationUnsupportedError,
    MotorsNotEnabledError,
    SoundInterruptedError,
    SpeechInterruptedError,
)
from .face_detection import (
    Face,
    FaceDetector,
    FaceReport,
    PeopleReport,
    Person,
    PersonDeparture,
    PixelFace,
)
from .head_tracking import HeadTrackingReport
from .microphone import MicChunk
from .motion import IdleMove, IdleOffsets
from .observable import Observable

__all__ = [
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
    "MirroringSettings",
    "MotorsNotEnabledError",
    "Observable",
    "PeopleReport",
    "Person",
    "PersonDeparture",
    "PersonalSpaceSettings",
    "PixelFace",
    "ReachyMiniBridge",
    "ReachyMiniConfig",
    "SoundInterruptedError",
    "SpeechInterruptedError",
    "SpeechSynthesizer",
    "StreamingSpeechSynthesizer",
    "TTSEngineSynthesizer",
    "TrackingSettings",
]
