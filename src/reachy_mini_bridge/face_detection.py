"""Face detection: the detection loop running one detector over the camera feed and the
observable face report (specs/vision/perception.md).

The loop samples the camera feed ([camera](camera.py)) at ``FACE_POLL_HZ``, hands each
new frame to its detector — the shipped ``yunet`` ([yunet](yunet.py), upstream's model)
or a developer's ``custom`` ``FaceDetector`` — carries every face's ``track_id`` from
frame to frame, turns the result into a ``FaceReport``, ``update``s the bridge's
``Observable[FaceReport]`` on every observation and ``set``s it (wakes subscribers) only
when the set of faces in view changes — a new ``track_id`` at once, one gone from the
frame once its absence has held for ``FACE_ABSENT_S`` — or when ``active`` flips. From
the same tracks it keeps the people present — ``Observable[PeopleReport]``, ``set`` on an
arrival (a track confirmed), a departure (a track dropped, with its reason) or an
``active`` flip. Detection is opt-in: a config names the detector, and with none nothing
runs.
"""

from __future__ import annotations

import asyncio
import logging
import math
import threading
import time
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Literal, NamedTuple, Protocol, cast

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    import numpy as np
    import numpy.typing as npt

    from .camera import CameraFeed, CameraFrame
    from .head_tracking import CameraModel, TrackGeometry

from .concurrency import owned
from .errors import BridgeError
from .observable import Observable

__all__ = [
    "DETECT_WIDTH",
    "FACE_ABSENT_S",
    "FACE_BOX_HEIGHT_M",
    "FACE_COST_LOG_S",
    "FACE_DETECTOR_NAMES",
    "FACE_POLL_HZ",
    "FACE_SOURCE_DOWN_S",
    "PERSON_CONFIRM_OBSERVATIONS",
    "PERSON_CONFIRM_S",
    "TRACK_LOST_S",
    "TRACK_MAX_JUMP_FACES",
    "TRACK_MIN_MISSES",
    "UNOBSERVABLE_MAX_S",
    "Face",
    "FaceDetection",
    "FaceDetector",
    "FaceDetectorFactory",
    "FaceReport",
    "PeopleReport",
    "Person",
    "PersonDeparture",
    "PixelFace",
    "build_detector",
    "check_face_detector_factory",
    "close_detector",
    "detector_factory",
    "report_from_pixels",
]

_logger = logging.getLogger(__name__)

# The detection loop's timing (specs/vision/perception.md "The detection loop"). Module
# constants, not config; read at run time so tests can shorten them.
# Three polls per frame: a local daemon's camera feed is capped at 10 fps
# (media_server.IPC_FPS), and sampling it at 10 Hz would add up to a frame's worth of
# delay and alias; at 30 Hz a new frame is picked up within ~33 ms, and the detector
# runs once per new frame whatever the poll rate.
FACE_POLL_HZ = 30.0
FACE_ABSENT_S = 0.3  # a drop in the count is published once it has held this long
FACE_SOURCE_DOWN_S = 5.0  # a detector producing nothing this long reads as not looking
# The width the shipped detector works at by default (`face_detection.width`): frames are
# subsampled to about this width before detection — twice upstream's own 320, where
# YuNet's eye-line roll becomes usable for the tracker's mirror (specs/vision/perception.md
# "The shipped detector") — so the detector keeps up with the feed on one CPU thread of a
# laptop whatever the camera's resolution (1280 wide → stride 2, the Lite's 1920 → stride 3).
DETECT_WIDTH = 640
# The physical height a detector's box spans on an adult face — brow to chin for YuNet —
# for a detector that declares no `box_height_m`: the one ratio that turns a face's size
# into its distance (specs/vision/perception.md "The face report"). A population value.
FACE_BOX_HEIGHT_M = 0.18
# The detector's cost (mean detect time, observations per second) is logged once per run,
# this long after its first observation — the numbers `width` / `target_fps` are tuned by.
FACE_COST_LOG_S = 10.0
# The tracks' gates (specs/vision/perception.md "Tracks"): a face continues a track
# whose expected pixel lies within this many face sizes of its own centre (the smaller of
# the two boxes' larger sides, in pixels) — about 0.27 m of movement between two
# observations at any distance; a track whose face the camera framed and did not show is
# dropped once it has been missing in view this long, over at least this many
# observations — a time, so the window is the same at any frame rate, and a count, so a
# camera that barely looked does not decide. Whom the head follows is the head tracker's
# choice (specs/motion/head_tracking.md "Whom the head follows").
TRACK_MAX_JUMP_FACES = 1.5  # a face continues a track within this many of its sizes
TRACK_LOST_S = 2.0  # missing in view this long (upstream's lost-face timeout)...
TRACK_MIN_MISSES = 3  # ...and on at least this many observations: the track is dropped
# A track unseen this long is dropped whatever the view — the net under a direction the
# camera cannot be brought onto; longer than the longest recording of the emotions
# library (16 s), so a move of the robot's own never ends a track.
UNOBSERVABLE_MAX_S = 20.0
# A new track joins the people present once it has been seen on this many observations,
# and at least this long after its first sighting (specs/vision/perception.md "The
# people present"): a one-frame false detection never arrives, a detector's blink on a
# real face does not restart the count.
PERSON_CONFIRM_OBSERVATIONS = 3
PERSON_CONFIRM_S = 0.3
# The range's exit margin (specs/vision/perception.md "The range"): a face opens a
# track within `face_detection.max_distance_m` and continues one up to this share beyond
# it — the distance estimate wanders by about ±5 % of itself from frame to frame, so a
# person standing at the limit neither arrives and leaves in turns nor flickers.
MAX_DISTANCE_EXIT_SHARE = 0.125

# The detectors a config names (specs/vision/perception.md "Detectors"); `None` is none.
FACE_DETECTOR_NAMES = ("yunet", "custom")


@dataclass(frozen=True)
class Face:
    """One face in front of the robot (specs/vision/perception.md "The face report"): in
    the tracker's normalised image coordinates, under the track that follows it."""

    x: float  # [-1, 1], x right; the nose when known, else the bbox centre
    y: float  # [-1, 1], y down; (0, 0) is the image centre
    # head roll in radians: the detector's fitted orientation when it gives one, else from
    # the eye line; None when it gives neither
    roll: float | None
    size: float  # bbox height as a fraction of the frame height
    # the same positive integer for the same person from frame to frame, never reused
    # (0 only on a Face built outside the loop)
    track_id: int = 0
    # x, y, width, height in pixels of the report's frame
    bbox: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    # head pitch (positive down) / yaw (positive toward the image's right) in radians,
    # from a detector that fits a head; None otherwise
    pitch: float | None = None
    yaw: float | None = None
    # how far the face is from the robot's camera along its line of sight, in metres
    # (the face's size against the detector's box height); None without a camera model
    distance_m: float | None = None
    # the detector's recognition key for this face (PixelFace.identity), None without one
    identity: str | None = None


@dataclass(frozen=True)
class FaceReport:
    """Who the detection loop sees: the value of ``bridge.faces``."""

    faces: tuple[
        Face, ...
    ]  # every face the detector reports, by track_id (oldest first)
    ts: float  # the frame's time (the bridge's monotonic clock, specs/vision/camera.md)
    source: str | None  # the detector's name: "yunet" | "custom"; None when none is set
    active: bool  # a detector is running; False means "unknown", not "nobody"
    # The head pose the frame was captured from, when the camera feed could stamp it.
    head_pose: npt.NDArray[np.float64] | None = field(default=None, compare=False)
    # The camera frame the faces were found in (shared read-only, specs/vision/camera.md);
    # None while inactive. Kept by reference until the next observation.
    frame: CameraFrame | None = field(default=None, compare=False)

    @property
    def frame_id(self) -> int:
        """The frame's ``frame_id`` (0 without a frame): what a vision graph node
        stale-skips on when it samples the bridge's faces."""
        return 0 if self.frame is None else self.frame.frame_id

    @classmethod
    def inactive(cls, source: str | None) -> FaceReport:
        """The report while no detector is looking (before entry, after exit)."""
        return cls(faces=(), ts=0.0, source=source, active=False)


# --- the people present (specs/vision/perception.md "The people present") -----------------

# Why a person left the people present: "left" — the camera framed where they were and
# did not see them for the miss window; "unseen" — not seen for UNOBSERVABLE_MAX_S, the
# camera not looking (they may still be there); "stopped" — detection stopped, went down,
# or its detector was swapped, and every track with it.
DepartureReason = Literal["left", "unseen", "stopped"]


class PersonDeparture(NamedTuple):
    """One person dropped from the people present, and why."""

    track_id: int
    reason: DepartureReason


@dataclass(frozen=True)
class Person:
    """One person present: a confirmed track the detection loop holds — a track, not an
    identity (specs/vision/perception.md "The people present")."""

    track_id: int
    seen: bool  # detected on the latest observation
    # the camera framed where they were on the latest observation (the tracks' in-view
    # rule); False while a move of the robot's own has the camera looking elsewhere
    in_view: bool
    last_seen_ts: float  # the frame time of their last sighting (the bridge's clock)
    # the frame time of their track's first sighting, before it was confirmed: the
    # arrival's report comes PERSON_CONFIRM_S or more after it
    first_seen_ts: float
    # how long the camera has framed where they were without seeing them, since their
    # last sighting (the time out of view not counted); 0.0 while seen. They leave as
    # "left" at TRACK_LOST_S
    missing_s: float
    # their face at that last sighting; its bbox is in pixels of that sighting's frame
    face: Face
    # the recognition key their track holds (specs/vision/perception.md "Tracks":
    # "Recognised faces"): kept through sightings without one; None until identified
    identity: str | None = None


@dataclass(frozen=True)
class PeopleReport:
    """Who is in front of the robot: the value of ``bridge.people``."""

    people: tuple[Person, ...]  # every confirmed held track, in track_id order
    arrived: tuple[int, ...]  # the track_ids confirmed on this report; empty on most
    # the people dropped on this report; empty on most
    left: tuple[PersonDeparture, ...]
    ts: float  # the observation's frame time; 0.0 before any
    active: bool  # a detector is looking; False means "unknown", not "nobody"
    # the track_ids of people present whose recognition key appeared on this report
    # (an arrival already identified is in `arrived` only); empty on most
    identified: tuple[int, ...] = ()

    @classmethod
    def inactive(cls) -> PeopleReport:
        """The report while no detector is looking (before entry, after exit)."""
        return cls(people=(), arrived=(), left=(), ts=0.0, active=False)


class _People:
    """The people present, built from the tracks after each observation: a track joins
    once confirmed (``PERSON_CONFIRM_OBSERVATIONS`` sightings, ``PERSON_CONFIRM_S`` after
    its first), is identified when its track gains a key, leaves when the tracks drop
    it — with the reason they give — and every person leaves as ``"stopped"`` when the
    tracks are cleared. Pure state; the loop publishes."""

    def __init__(self) -> None:
        self._confirmed: set[int] = set()
        self._candidates: dict[int, tuple[float, int]] = {}  # first sighting, count
        self._last: dict[int, tuple[Face, float]] = {}  # last face and its frame time
        self._first: dict[int, float] = {}  # each confirmed person's first sighting
        self._identity: dict[int, str | None] = {}  # each confirmed person's key

    def observe(
        self, report: FaceReport, tracks: _FaceTracks
    ) -> tuple[PeopleReport, bool]:
        """The report after ``report``'s observation, ``tracks`` just updated with it,
        and whether it is a change (an arrival, an identification or a departure)."""
        ts = report.ts
        left: list[PersonDeparture] = []
        for track_id, reason in tracks.dropped:
            self._candidates.pop(track_id, None)
            self._last.pop(track_id, None)
            self._first.pop(track_id, None)
            self._identity.pop(track_id, None)
            if track_id in self._confirmed:
                self._confirmed.discard(track_id)
                left.append(PersonDeparture(track_id, reason))
        arrived: list[int] = []
        seen: set[int] = set()
        for face in report.faces:
            track_id = face.track_id
            seen.add(track_id)
            self._last[track_id] = (face, ts)
            if track_id in self._confirmed:
                continue
            first, count = self._candidates.get(track_id, (ts, 0))
            count += 1
            if count >= PERSON_CONFIRM_OBSERVATIONS and ts - first >= PERSON_CONFIRM_S:
                self._candidates.pop(track_id, None)
                self._confirmed.add(track_id)
                self._first[track_id] = first
                arrived.append(track_id)
            else:
                self._candidates[track_id] = (first, count)
        held = tracks.ids()
        for track_id in [t for t in self._candidates if t not in held]:
            del self._candidates[track_id]  # dropped before it was confirmed: nothing
        identified: list[int] = []
        for track_id in sorted(self._confirmed):
            key = tracks.identity.get(track_id)
            if track_id not in arrived and key != self._identity.get(track_id):
                identified.append(track_id)
            self._identity[track_id] = key
        people = tuple(
            Person(
                track_id=track_id,
                seen=track_id in seen,
                in_view=tracks.in_view.get(track_id, True),
                last_seen_ts=self._last[track_id][1],
                first_seen_ts=self._first[track_id],
                missing_s=tracks.missing_s.get(track_id, 0.0),
                face=self._last[track_id][0],
                identity=self._identity[track_id],
            )
            for track_id in sorted(self._confirmed)
        )
        changed = bool(arrived or left or identified)
        people_report = PeopleReport(
            people, tuple(arrived), tuple(left), ts, True, tuple(identified)
        )
        return people_report, changed

    def clear(self, ts: float, *, active: bool) -> PeopleReport:
        """Every person leaves as ``"stopped"``: the tracks were cleared."""
        left = tuple(PersonDeparture(t, "stopped") for t in sorted(self._confirmed))
        self._confirmed.clear()
        self._candidates.clear()
        self._last.clear()
        self._first.clear()
        self._identity.clear()
        return PeopleReport(people=(), arrived=(), left=left, ts=ts, active=active)

    @property
    def present(self) -> bool:
        """Whether anyone is confirmed."""
        return bool(self._confirmed)


# --- custom detectors (specs/vision/perception.md "Custom detectors") ---------------------


@dataclass(frozen=True)
class PixelFace:
    """A face as a custom detector returns it, in pixels of the frame it was given."""

    bbox: tuple[float, float, float, float]  # x, y, width, height
    nose: tuple[float, float] | None = None  # the point the head aims at
    eyes: tuple[tuple[float, float], tuple[float, float]] | None = None  # right, left
    # roll, pitch, yaw in radians from a detector that fits a head, in the report's
    # convention (specs/vision/perception.md "The face report"); preferred over the eyes
    orientation: tuple[float, float, float] | None = None
    # an opaque key from a detector that recognises people — a name, a gallery id — set
    # only when it is confident; the tracks never interpret it, only compare it
    # (specs/vision/perception.md "Tracks": "Recognised faces")
    identity: str | None = None


class FaceDetector(Protocol):
    """A developer's face detector for the ``custom`` source.

    ``detect`` runs on a worker thread once per new camera frame — the frame is the
    feed's, shared and read-only (copy before drawing) — and returns the faces it sees,
    in any order, within a frame period (a slower call skips frames, never queues them).
    It never touches the robot or the bridge; its dependencies are its own. A detector
    may also have a ``close()``, called on a worker thread when the loop lets go of it,
    and a ``box_height_m``: the physical height its box spans on an adult face, which
    turns its faces' sizes into ``distance_m`` (``FACE_BOX_HEIGHT_M`` without one).
    """

    def detect(
        self, frame_bgr: npt.NDArray[np.uint8], ts: float
    ) -> Sequence[PixelFace]: ...


type FaceDetectorFactory = Callable[[], FaceDetector]


def check_face_detector_factory(factory: object) -> None:
    """Registration-time check (specs/vision/perception.md "Custom detectors"):
    ``ValueError`` unless ``factory`` is callable. Nothing is built here — the loop
    builds the detector when it starts, on a worker thread, and validates it then
    (:meth:`FaceDetection.start`)."""
    if not callable(factory):
        # ValueError, not TypeError: the bridge's one error for bad input (specs/core/bridge.md)
        raise ValueError(  # noqa: TRY004
            "a face detector factory must be a zero-argument callable returning a "
            "FaceDetector (a class with a `detect(frame_bgr, ts)` method is one), got "
            f"{type(factory).__name__}"
        )


def _check_face_detector(detector: object) -> FaceDetector:
    """What a factory built, or ``ValueError`` when it has no callable ``detect``."""
    if not callable(getattr(detector, "detect", None)):
        raise ValueError(  # noqa: TRY004 - ValueError is the bridge's error for bad input
            f"invalid face detector: {type(detector).__name__} has no callable "
            "`detect(frame_bgr, ts)` method"
        )
    return cast("FaceDetector", detector)


def _normalised(u: float, v: float, size: tuple[int, int]) -> tuple[float, float]:
    """A pixel to the tracker's normalised image coordinates, [-1, 1] across the frame
    (the inverse of the tracker's ``u = (x + 1) / 2 * (width - 1)``)."""
    width, height = size
    return (
        u / max(width - 1, 1) * 2.0 - 1.0,
        v / max(height - 1, 1) * 2.0 - 1.0,
    )


def _pixel_centre(face: PixelFace) -> tuple[float, float]:
    """The point the head aims at: the nose when known, else the bbox centre."""
    if face.nose is not None:
        return face.nose
    x, y, w, h = face.bbox
    return (x + w / 2.0, y + h / 2.0)


def _box_height_m(detector: object) -> float:
    """The detector's declared box height, ``FACE_BOX_HEIGHT_M`` when it declares none
    (or something unusable)."""
    value = getattr(detector, "box_height_m", None)
    if isinstance(value, int | float) and not isinstance(value, bool) and value > 0:
        return float(value)
    return FACE_BOX_HEIGHT_M


def _dist2(a: tuple[float, float], b: tuple[float, float]) -> float:
    return (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2


@dataclass
class _Track:
    track_id: int
    centre: tuple[float, float]  # in pixels, on its last observation
    size: float  # the larger side of its box, in pixels, on its last observation
    misses: int = 0
    # the time the camera framed its direction without its face, since its last sighting,
    # and the frame time of the last observation it took part in
    missing_s: float = 0.0
    updated_at: float = 0.0
    # its face's direction in the world on its last observation, and that frame's time
    # (specs/vision/perception.md "Tracks": the anchor the expected pixel follows)
    direction: npt.NDArray[np.float64] | None = None
    seen_at: float = 0.0
    # the last recognition key a face of this track carried; kept through frames without
    # one (specs/vision/perception.md "Tracks": "Recognised faces")
    identity: str | None = None


def _pixel_size(face: PixelFace) -> float:
    return max(face.bbox[2], face.bbox[3], 1.0)


class _FaceTracks:
    """Every face's ``track_id`` (specs/vision/perception.md "Tracks"): each observation's
    faces continue the tracks whose **expected pixels** lie nearest — where the head's
    own motion has moved each track's world direction, through ``geometry``; its last
    centre without one — within ``TRACK_MAX_JUMP_FACES`` face sizes (a size is a box's
    larger side, in pixels; the smaller of the track's and the face's, so a small face
    near a large track's last place is held to its own size) — pairs taken fresh
    tracks first (a track seen on the previous observation before one with misses),
    nearest first within each, each track and face used once; an unmatched face opens a
    track with ``new_id()``; an unmatched track **in view** (its expected pixel on the
    frame) counts a miss and the time since the previous observation, and is dropped
    once missing ``TRACK_LOST_S`` over at least ``TRACK_MIN_MISSES``; one out of view
    counts neither — the camera is not framing where its face was — until
    ``UNOBSERVABLE_MAX_S`` without a sighting drops it whatever the view. Pure
    geometry, no smoothing, no face singled out — whom the head follows is the head
    tracker's choice."""

    def __init__(
        self,
        new_id: Callable[[], int],
        max_jump: float | None = None,
        min_misses: int | None = None,
        lost_s: float | None = None,
        geometry: TrackGeometry | None = None,
    ) -> None:
        self._new_id = new_id
        self._max_jump = max_jump
        self._min_misses = min_misses
        self._lost_s = lost_s
        self._geometry = geometry
        self._tracks: list[_Track] = []
        # The latest update's verdicts, for the people present: whether the camera framed
        # each held track, its missing time, its recognition key, and the tracks it
        # dropped with the rule that dropped them.
        self.in_view: dict[int, bool] = {}
        self.missing_s: dict[int, float] = {}
        self.identity: dict[int, str | None] = {}
        self.dropped: list[tuple[int, Literal["left", "unseen"]]] = []
        # The indexes of the latest update's faces that got no track: beyond the range
        # and continuing nobody ("The range").
        self.unplaced: frozenset[int] = frozenset()

    def ids(self) -> frozenset[int]:
        """The ids of every track held: seen on the last observation or waiting through
        its misses."""
        return frozenset(track.track_id for track in self._tracks)

    def update(
        self,
        faces: Sequence[PixelFace],
        size: tuple[int, int],
        *,
        ts: float = 0.0,
        head_pose: npt.NDArray[np.float64] | None = None,
        opens: Sequence[bool] | None = None,
    ) -> list[int]:
        """The ``track_id`` of each of ``faces``, in their order, on a frame of ``size``
        (width, height) taken at ``ts`` — stamped ``head_pose`` when the feed knows it.
        A face whose ``opens`` is false may continue a track and never opens one: left
        without a track, it is skipped in the result and its index is in ``unplaced``."""
        from .head_tracking import in_frame

        max_jump = TRACK_MAX_JUMP_FACES if self._max_jump is None else self._max_jump
        min_misses = TRACK_MIN_MISSES if self._min_misses is None else self._min_misses
        lost_s = TRACK_LOST_S if self._lost_s is None else self._lost_s
        geometry = self._geometry
        centres = [_pixel_centre(face) for face in faces]
        sizes = [_pixel_size(face) for face in faces]
        # Where each track's face is expected now, and whether the camera frames it.
        expected: list[tuple[float, float] | None] = []
        in_view: list[bool] = []
        for track in self._tracks:
            if geometry is None or track.direction is None:
                expected.append(track.centre)
                in_view.append(True)
            else:
                pixel = geometry.pixel(track.direction, size, ts, head_pose)
                expected.append(pixel)
                in_view.append(pixel is not None and in_frame(pixel, size))
        # Fresh tracks first: a track missed on the last observation (a face that left)
        # never takes a face its own fresh track could continue — the image centre, where
        # the head brings every followed face, is where a departed face's track waits.
        # Recognised faces: two different keys never match (the veto), and a face
        # carrying its track's key is taken before any other pair.
        keys = [face.identity for face in faces]
        pairs: list[tuple[bool, bool, float, int, int]] = []
        for t, track in enumerate(self._tracks):
            at = expected[t]
            if at is None:
                continue
            for f, centre in enumerate(centres):
                if track.identity is not None and keys[f] not in (None, track.identity):
                    continue  # the veto: someone else
                d2 = _dist2(at, centre)
                if d2 > (max_jump * min(track.size, sizes[f])) ** 2:
                    continue
                recognised = track.identity is not None and keys[f] == track.identity
                pairs.append((not recognised, track.misses > 0, d2, t, f))
        pairs.sort()
        ids: list[int | None] = [None] * len(faces)
        matched: set[int] = set()

        def take(t: int, f: int) -> None:
            track = self._tracks[t]
            track.centre, track.size, track.misses = centres[f], sizes[f], 0
            track.missing_s = 0.0
            track.seen_at = track.updated_at = ts
            if keys[f] is not None:
                track.identity = keys[f]
            if geometry is not None:
                u, v = centres[f]
                track.direction = geometry.direction(u, v, size, ts, head_pose)
            ids[f] = track.track_id
            matched.add(t)

        for _recognised, _stale, _d2, t, f in pairs:
            if t in matched or ids[f] is not None:
                continue
            take(t, f)
        # The rescue: a recognised face no track took by distance continues the held
        # track carrying its key — the person moved farther than the gate while unseen.
        for f, key in enumerate(keys):
            if key is None or ids[f] is not None:
                continue
            same = [
                t
                for t, track in enumerate(self._tracks)
                if t not in matched and track.identity == key
            ]
            if same:
                take(max(same, key=lambda t: self._tracks[t].seen_at), f)
        survivors: list[_Track] = []
        verdicts: dict[int, bool] = {}
        missing: dict[int, float] = {}
        identity: dict[int, str | None] = {}
        dropped: list[tuple[int, Literal["left", "unseen"]]] = []
        for t, track in enumerate(self._tracks):
            if t not in matched:
                if in_view[t]:
                    track.misses += 1
                    track.missing_s += max(0.0, ts - track.updated_at)
                track.updated_at = ts
                if track.misses >= min_misses and track.missing_s >= lost_s:
                    dropped.append((track.track_id, "left"))
                    continue
                if ts > 0.0 and ts - track.seen_at > UNOBSERVABLE_MAX_S:
                    dropped.append((track.track_id, "unseen"))
                    continue  # the net: unseen this long, in view or not
            verdicts[track.track_id] = t in matched or in_view[t]
            missing[track.track_id] = track.missing_s
            identity[track.track_id] = track.identity
            survivors.append(track)
        unplaced: set[int] = set()
        for f, track_id in enumerate(ids):
            if track_id is None:
                if opens is not None and not opens[f]:
                    unplaced.add(f)  # beyond the range, continuing nobody
                    continue
                u, v = centres[f]
                track = _Track(
                    self._new_id(),
                    centres[f],
                    sizes[f],
                    seen_at=ts,
                    updated_at=ts,
                    identity=keys[f],
                )
                if geometry is not None:
                    track.direction = geometry.direction(u, v, size, ts, head_pose)
                survivors.append(track)
                ids[f] = track.track_id
                verdicts[track.track_id] = True
                missing[track.track_id] = 0.0
                identity[track.track_id] = track.identity
        self._tracks = survivors
        self.in_view, self.missing_s, self.dropped = verdicts, missing, dropped
        self.identity = identity
        self.unplaced = frozenset(unplaced)
        return [track_id for track_id in ids if track_id is not None]


def _reported(
    face: PixelFace,
    size: tuple[int, int],
    track_id: int,
    camera: CameraModel | None,
    box_height_m: float,
) -> Face:
    """One detector's face on a frame of ``size`` as the report carries it, under
    ``track_id``; its ``distance_m`` with a ``camera`` model."""
    _width, height = size
    x, y = _normalised(*_pixel_centre(face), size)
    roll = pitch = yaw = None
    if face.orientation is not None:
        roll, pitch, yaw = (float(a) for a in face.orientation)
    elif face.eyes is not None:
        (right_x, right_y), (left_x, left_y) = face.eyes
        roll = math.atan2(left_y - right_y, left_x - right_x)
    reported = Face(
        x=x,
        y=y,
        roll=roll,
        size=face.bbox[3] / max(height, 1),
        track_id=track_id,
        bbox=(
            float(face.bbox[0]),
            float(face.bbox[1]),
            float(face.bbox[2]),
            float(face.bbox[3]),
        ),
        pitch=pitch,
        yaw=yaw,
        identity=face.identity,
    )
    if camera is None:
        return reported
    from .head_tracking import face_camera_point

    point = face_camera_point(reported, camera, box_height_m)
    distance = None if point is None else math.sqrt(float(point @ point))
    return replace(reported, distance_m=distance)


def _in_range(
    faces: Sequence[PixelFace],
    size: tuple[int, int],
    camera: CameraModel,
    box_height_m: float,
    max_distance_m: float,
) -> tuple[list[PixelFace], list[bool]]:
    """The range (specs/vision/perception.md "The range"): the faces of ``faces``
    kept — within ``max_distance_m`` plus its exit margin, or without a distance — and,
    for each, whether it may open a track (within ``max_distance_m``) or only continue
    one (in the margin)."""
    kept: list[PixelFace] = []
    opens: list[bool] = []
    for face in faces:
        distance = _reported(face, size, 0, camera, box_height_m).distance_m
        if distance is not None and distance > max_distance_m * (
            1.0 + MAX_DISTANCE_EXIT_SHARE
        ):
            continue
        kept.append(face)
        opens.append(distance is None or distance <= max_distance_m)
    return kept, opens


def report_from_pixels(
    faces: Sequence[PixelFace],
    size: tuple[int, int],
    frame: CameraFrame,
    track_ids: Sequence[int],
    *,
    source: str = "custom",
    camera: CameraModel | None = None,
    box_height_m: float = FACE_BOX_HEIGHT_M,
) -> FaceReport:
    """A detector's faces on ``frame`` (``size`` = its width, height) as a report:
    every face normalised into the tracker's coordinates under its ``track_id``, its
    pixel box kept, its roll / pitch / yaw from the detector's ``orientation`` when given
    (else its roll from the eyes), its size as the bbox height over the frame's; the
    faces in ``track_id`` order; the frame, its ``ts`` and ``head_pose`` carried over.
    With a ``camera`` model, each face's ``distance_m`` from its size against
    ``box_height_m``."""
    reported = [
        _reported(face, size, track_id, camera, box_height_m)
        for face, track_id in sorted(
            zip(faces, track_ids, strict=True), key=lambda p: p[1]
        )
    ]
    return FaceReport(
        faces=tuple(reported),
        ts=frame.ts,
        source=source,
        active=True,
        head_pose=frame.head_pose,
        frame=frame,
    )


def _yunet_factory(
    width: int | None = DETECT_WIDTH, score_threshold: float | None = None
) -> FaceDetector:
    """The shipped detector's factory (specs/vision/perception.md "The shipped detector"),
    at the config's ``width`` (``None``: the full frame) and ``score_threshold`` (``None``:
    upstream's own); imported here, not at module load, since `yunet.py` imports this
    module."""
    from .yunet import YuNetDetector

    return YuNetDetector(width=width, score_threshold=score_threshold)


def detector_factory(
    name: str | None,
    custom: FaceDetectorFactory | None,
    *,
    width: int | None = DETECT_WIDTH,
    score_threshold: float | None = None,
) -> FaceDetectorFactory:
    """The factory of the detector ``name`` names: the shipped ``yunet``'s at ``width``
    and ``score_threshold``, or ``custom`` for ``"custom"``. ``ValueError`` when there is
    nothing to build: no detector named, ``custom`` with none registered, a name the
    bridge does not know."""
    if name is None:
        raise ValueError(
            "no face detector is configured (face_detection.detector is null): name one — "
            '"yunet", the shipped detector, or "custom" with a registered factory'
        )
    if name == "yunet":

        def factory() -> FaceDetector:
            return _yunet_factory(width, score_threshold)

        return factory
    if name == "custom":
        if custom is None:
            raise ValueError(
                "face_detection.detector is 'custom' but no face detector is registered: "
                "set FaceDetectionSettings.face_detector or call set_face_detector(...)"
            )
        return custom
    raise ValueError(f"unknown face detector {name!r}")


def build_detector(name: str | None, factory: FaceDetectorFactory) -> FaceDetector:
    """Build a detector from ``factory`` (specs/vision/perception.md "Building the
    detector") — blocking: a build may load a model, so callers run it on a worker
    thread. ``BridgeError`` chaining whatever the factory raised, a ``ValueError`` of its
    own included; ``ValueError`` when the result has no callable ``detect`` (released
    through its ``close()`` first, if it has one)."""
    try:
        built = factory()
    except Exception as e:
        # Told apart from the result's validation here, where the factory runs: what it
        # raises is a build failure, whatever its type.
        raise BridgeError(
            f"the face detector {name!r} could not be built: {type(e).__name__}: {e}"
        ) from e
    try:
        return _check_face_detector(built)
    except ValueError:
        close_detector(built)
        raise


def close_detector(detector: object) -> None:
    """Call the detector's ``close()``, when it has one (blocking: run it on a worker
    thread). A raise is logged at ``DEBUG`` and ignored (specs/vision/perception.md
    "Releasing the detector")."""
    close = getattr(detector, "close", None)
    if not callable(close):
        return
    try:
        close()
    except Exception as e:  # noqa: BLE001 - releasing is best effort
        _logger.debug("face detection: the detector's close() failed: %s", e)


# --- the loop -------------------------------------------------------------------------------


class FaceDetection:
    """The detection loop (specs/vision/perception.md "The detection loop"): one asyncio
    task sampling the camera feed, running one detector once per new frame and
    publishing on ``faces``, restartable.

    ``detector`` names what runs — ``"yunet"`` (the shipped detector), ``"custom"`` (the
    factory registered through ``detector_factory``) or ``None`` (nothing: ``start``
    refuses). ``on_observation(faces, people)`` hears every observation, undebounced —
    its face report and the people report built from it — and every clearing of the
    tracks, with ``None`` for the faces and the people leaving as ``"stopped"``: the
    head tracker's feed. The detector is the one ``start()`` is handed — the bridge's,
    built at connect — else built from its factory when the loop starts, on a worker
    thread (a build may load a model), and validated then; the daemon's own tracking is
    never touched.
    """

    def __init__(
        self,
        *,
        detector: str | None,
        faces: Observable[FaceReport],
        people: Observable[PeopleReport] | None = None,
        on_observation: Callable[[FaceReport | None, PeopleReport], None] | None = None,
        feed: CameraFeed | None = None,
        detector_factory: FaceDetectorFactory | None = None,
        width: int | None = DETECT_WIDTH,
        score_threshold: float | None = None,
        target_fps: float | None = None,
        max_distance_m: float | None = None,
        new_track_id: Callable[[], int] | None = None,
        camera: CameraModel | None = None,
        geometry: TrackGeometry | None = None,
    ) -> None:
        self._name = detector
        # The session's camera model, shared with the head tracker: what turns a face's
        # size into its distance (specs/vision/perception.md "The face report");
        # and the tracker's geometry anchoring the tracks in the world ("Tracks").
        self._camera = camera
        self._geometry = geometry
        self._width = width
        self._score_threshold = score_threshold
        self._target_fps = target_fps
        self._max_distance_m = max_distance_m
        self._faces = faces
        self._people = people
        self._present = _People()
        self._on_observation = on_observation
        self._feed = feed
        self._detector_factory = detector_factory
        self._task: asyncio.Task[None] | None = None
        # start() and stop() run one at a time (specs/vision/perception.md
        # "Lifecycle"): a second start during one in flight waits and finds the loop
        # running; a stop during a start waits for the build and stops what it built.
        self._transition = asyncio.Lock()
        # A cancelled caller cannot cancel a factory's worker. Retain its disposal
        # task until it finishes, and drain those tasks when the loop closes.
        self._acquisition_cleanups: set[asyncio.Task[None]] = set()
        self._factory_generation = 0
        # The runner state: the detector in use (built from the factory at start and
        # rebuilt after `restart`), the tracks, the last frame handed over. Track ids
        # come from a counter that outlives runs, so an id is never reused.
        self._detector: FaceDetector | None = None
        # A detector replaced by `restart`, released before its successor is built.
        self._retired: FaceDetector | None = None
        # detect and close never overlap: a stop that cancels the loop mid-detect releases
        # the detector only once that call has returned (the call runs on in its thread).
        self._detector_lock = threading.Lock()
        self._next_track_id = 1
        self._allocate_track_id = new_track_id or self._new_track_id
        self._tracks = _FaceTracks(self._allocate_track_id, geometry=self._geometry)
        self._last_frame_id = 0
        # When the current run's tracks began: a frame older than this shows the scene
        # from before the run, and never seeds a track (specs/vision/perception.md
        # "Tracks").
        self._tracks_since = 0.0
        # target_fps: when the detector last started; the cost log's window.
        self._last_detect_at: float | None = None
        self._cost_since: float | None = None
        self._cost_calls = 0
        self._cost_total_s = 0.0
        self._cost_logged = False

    def _new_track_id(self) -> int:
        track_id = self._next_track_id
        self._next_track_id += 1
        return track_id

    @property
    def running(self) -> bool:
        """Whether the loop's task is running."""
        return self._task is not None and not self._task.done()

    def _people_active(self) -> bool:
        return self._people is not None and self._people.value.active

    def _new_tracks(self, *, active: bool) -> None:
        """Start the tracks afresh — a run's start or stop, the detector swapped or down
        — and publish every person present leaving as ``"stopped"``, with ``active`` as
        given; nothing is published when nobody was present and ``active`` is unchanged
        (specs/vision/perception.md "The people present")."""
        self._tracks = _FaceTracks(self._allocate_track_id, geometry=self._geometry)
        self._tracks_since = time.perf_counter()
        present = self._present.present
        report = self._present.clear(time.perf_counter(), active=active)
        people = self._people
        if people is not None and (present or people.value.active != active):
            people.set(report)
        if present and self._on_observation is not None:
            self._on_observation(None, report)  # the tracker's followed person left

    def _observe_people(self, report: FaceReport) -> PeopleReport:
        """The people present after an observation: ``set`` on an arrival, a departure
        or detection becoming active; ``update`` otherwise. Returns the report."""
        people_report, changed = self._present.observe(report, self._tracks)
        people = self._people
        if people is not None:
            if changed or not people.value.active:
                people.set(people_report)
            else:
                people.update(people_report)
        return people_report

    def _factory(self) -> FaceDetectorFactory:
        """The factory of the configured detector, or ``ValueError`` when the loop
        cannot run: no detector named, ``custom`` with none registered, no feed."""
        factory = detector_factory(
            self._name,
            self._detector_factory,
            width=self._width,
            score_threshold=self._score_threshold,
        )
        if self._feed is None:
            raise ValueError("the detection loop needs the camera feed")
        return factory

    async def start(self, detector: FaceDetector | None = None) -> None:
        """Start sampling the feed with ``detector``, else with one built from the
        factory (on a worker thread).

        A ``detector`` handed in is the loop's from the call on: it runs it, releases it
        when it stops (unless ``stop(keep_detector=True)`` hands it back), and releases
        it at once when the loop is already running or cannot start. Raises ``ValueError`` for a detector this loop cannot run (no detector named,
        ``custom`` with none registered, no camera feed, a factory's result without a
        callable ``detect`` — released through its ``close()`` if it has one) and
        ``BridgeError`` chaining whatever the detector's factory raised — a model that
        cannot load, a ``ValueError`` of the factory's own included — with the loop
        left not running (specs/vision/perception.md "Building the detector").
        """
        async with self._transition:
            if self.running:
                if detector is not None:
                    await self._release(detector)
                return
            try:
                factory = self._factory()
            except ValueError:
                if detector is not None:
                    await self._release(detector)
                raise
            self._detector = (
                detector if detector is not None else await self._acquire(factory)
            )
            self._new_tracks(active=False)
            self._last_detect_at = None
            self._cost_since, self._cost_calls, self._cost_total_s = None, 0, 0.0
            self._cost_logged = False
            self._task = asyncio.create_task(self._run(), name="face-detection")

    def restart(self, detector_factory: FaceDetectorFactory | None) -> None:
        """Register another detector factory (already checked). While the loop runs in
        ``custom`` mode the next poll builds the new detector (on a worker thread) and
        starts its tracks afresh — the swap happens between two polls, the replaced
        detector released (``close()``) before its successor is built."""
        self._detector_factory = detector_factory
        self._factory_generation += 1
        if self._detector is not None:
            self._retired = self._detector
        self._detector = None

    async def stop(self, *, keep_detector: bool = False) -> FaceDetector | None:
        """Stop sampling and publish the inactive report. A no-op on a loop that never
        started; a stop during a ``start()`` waits for it and stops the loop it built.
        The detector in use is released — or, with ``keep_detector``, returned instead,
        for a later ``start(detector)``; ``None`` when there is none. Owned once called
        (specs/vision/perception.md "Lifecycle"): a cancel of the caller is absorbed
        until the loop has stopped and its detector is released, and propagates then —
        the switch that asked for the stop stands (a kept detector is then released, as
        nobody receives it)."""
        kept: list[FaceDetector] = []
        if await owned(self._stop(kept if keep_detector else None)):
            for detector in kept:
                await owned(self._release(detector))
            raise asyncio.CancelledError()
        return kept[0] if kept else None

    async def _stop(self, kept: list[FaceDetector] | None = None) -> None:
        async with self._transition:
            task = self._task
            self._task = None
            if task is not None and not task.done():
                task.cancel()
                await asyncio.wait({task})  # its own cancel is its outcome, not ours
            if self._acquisition_cleanups:
                await asyncio.shield(asyncio.gather(*self._acquisition_cleanups))
            detector, retired = self._detector, self._retired
            self._detector = self._retired = None
            if kept is not None and detector is not None:
                kept.append(detector)
                detector = None
            for released in (retired, detector):
                if released is not None:
                    await self._release(released)
            if task is not None or self._faces.value.active:
                self._faces.set(FaceReport.inactive(self._name))
            self._new_tracks(active=False)

    async def _acquire(self, factory: FaceDetectorFactory) -> FaceDetector:
        build = asyncio.create_task(
            asyncio.to_thread(build_detector, self._name, factory)
        )
        try:
            return await asyncio.shield(build)
        except asyncio.CancelledError:
            cleanup = asyncio.create_task(self._discard_acquisition(build))
            self._acquisition_cleanups.add(cleanup)
            cleanup.add_done_callback(self._acquisition_cleanups.discard)
            raise

    async def _discard_acquisition(self, build: asyncio.Task[FaceDetector]) -> None:
        try:
            built = await build
        except Exception as e:  # noqa: BLE001 - an abandoned factory has no caller
            _logger.debug("face detection: abandoned factory failed: %s", e)
        else:
            await self._release(built)

    async def _release(self, detector: object) -> None:
        """Call the detector's ``close()``, when it has one, on a worker thread — once
        any ``detect`` in flight has returned. A raise is logged and ignored."""
        await asyncio.to_thread(self._close_detector, detector)

    def _close_detector(self, detector: object) -> None:
        with self._detector_lock:
            close_detector(detector)

    def _locked_detect(
        self, detector: FaceDetector, image: npt.NDArray[np.uint8], ts: float
    ) -> tuple[Sequence[PixelFace], float]:
        """``detect`` under the lock ``close`` takes, timed."""
        with self._detector_lock:
            started = time.perf_counter()
            faces = detector.detect(image, ts)
            return faces, time.perf_counter() - started

    def _account(self, call_s: float) -> None:
        """The cost log (specs/vision/perception.md "The detection loop"): one ``INFO``
        line, ``FACE_COST_LOG_S`` after the run's first observation."""
        if self._cost_logged:
            return
        now = time.perf_counter()
        if self._cost_since is None:
            self._cost_since = now
        self._cost_calls += 1
        self._cost_total_s += call_s
        elapsed = now - self._cost_since
        if elapsed >= FACE_COST_LOG_S:
            self._cost_logged = True
            _logger.info(
                "face detection: the %s detector (width %s, target_fps %s) takes %.1f ms "
                "a frame on average, %.1f observations/s over %.0f s",
                self._name,
                "full frame" if self._width is None else self._width,
                "none" if self._target_fps is None else f"{self._target_fps:g}",
                1000.0 * self._cost_total_s / self._cost_calls,
                (self._cost_calls - 1) / elapsed,
                elapsed,
            )

    async def _poll(self) -> FaceReport | None:
        """One observation, or ``None`` when the feed has nothing new (no frame yet, a
        frame already processed). Raises when the detector fails."""
        feed = self._feed
        if feed is None or self._name is None:
            return None
        detector = self._detector
        if detector is None:
            generation = self._factory_generation
            factory = self._detector_factory if self._name == "custom" else None
            if factory is None:
                return (
                    None  # cleared while running: the bridge stops the loop right after
                )
            retired, self._retired = self._retired, None
            if retired is not None:
                await self._release(retired)
            detector = await self._acquire(factory)
            if generation != self._factory_generation:
                await self._release(detector)
                return None
            self._detector = detector
            self._new_tracks(active=self._people_active())
        frame = feed.latest()
        if frame is None or frame.frame_id == self._last_frame_id:
            return None  # nothing new: the detector runs once per frame
        if frame.ts < self._tracks_since:
            return None  # from before the run: the scene it shows may be gone
        # Marked before the detector runs: a frame it raises on — or one skipped under
        # the rate ceiling — is not retried.
        self._last_frame_id = frame.frame_id
        now = time.perf_counter()
        target_fps = self._target_fps
        if (
            target_fps is not None
            and self._last_detect_at is not None
            and now - self._last_detect_at < 1.0 / target_fps
        ):
            return None  # under the ceiling: the next frame after the period runs
        self._last_detect_at = now
        faces, call_s = await asyncio.to_thread(
            self._locked_detect, detector, frame.image, frame.ts
        )
        self._account(call_s)
        height, width = frame.image.shape[:2]
        size = (int(width), int(height))
        box_height_m = _box_height_m(detector)
        # The range: a face beyond it is not a face of the report, and a face in its
        # exit margin only continues the track of someone already there.
        opens: list[bool] | None = None
        if self._max_distance_m is not None and self._camera is not None:
            faces, opens = _in_range(
                faces, size, self._camera, box_height_m, self._max_distance_m
            )
        track_ids = self._tracks.update(
            faces, size, ts=frame.ts, head_pose=frame.head_pose, opens=opens
        )
        unplaced = self._tracks.unplaced
        if unplaced:
            faces = [face for f, face in enumerate(faces) if f not in unplaced]
        return report_from_pixels(
            faces,
            size,
            frame,
            track_ids,
            source=self._name,
            camera=self._camera,
            box_height_m=box_height_m,
        )

    async def _run(self) -> None:
        published: FaceReport | None = None  # the last value `set`
        lower_since: float | None = None  # when the count first read below `published`
        failing_since: float | None = None
        down = False
        while True:
            try:
                report = await self._poll()
            except Exception as e:  # noqa: BLE001 - a failed poll is skipped, never fatal
                _logger.debug("face detection: poll failed: %s", e)
                report = None
            if report is None:
                now = time.perf_counter()
                if failing_since is None:
                    failing_since = now
                down_after = FACE_SOURCE_DOWN_S
                if self._target_fps is not None:  # a slow ceiling is not a failure
                    down_after = max(down_after, 2.0 / self._target_fps)
                if not down and now - failing_since >= down_after:
                    down = True
                    _logger.warning(
                        "face detection: the %s detector has produced no observation "
                        "for %.0f s (no camera frame, or it keeps failing); reporting "
                        "detection inactive until it does",
                        self._name,
                        down_after,
                    )
                    published = FaceReport.inactive(self._name)
                    self._faces.set(published)
                    lower_since = None
                    # Nobody is watching: the people present leave, and whoever is
                    # there when frames return is confirmed afresh, under new ids.
                    self._new_tracks(active=False)
                await asyncio.sleep(1.0 / FACE_POLL_HZ)
                continue
            failing_since = None
            down = False
            people_report = self._observe_people(report)
            if self._on_observation is not None:
                self._on_observation(report, people_report)
            published, lower_since = self._publish(report, published, lower_since)
            await asyncio.sleep(1.0 / FACE_POLL_HZ)

    def _publish(
        self,
        report: FaceReport,
        published: FaceReport | None,
        lower_since: float | None,
    ) -> tuple[FaceReport | None, float | None]:
        """The debounce, on the set of faces in view (their ``track_id``s): ``set`` on an
        ``active`` flip or a face new to the set, at once; on a face gone from it once
        its absence has held ``FACE_ABSENT_S``; ``update`` otherwise. Returns the new
        ``(published, lower_since)`` — ``lower_since`` when a face of the published set
        first went missing."""
        if published is None or published.active != report.active:
            self._faces.set(report)
            return report, None
        now_ids = {face.track_id for face in report.faces}
        published_ids = {face.track_id for face in published.faces}
        if now_ids - published_ids:
            self._faces.set(report)
            return report, None
        if published_ids - now_ids:
            now = time.perf_counter()
            if lower_since is None:
                lower_since = now
            if now - lower_since >= FACE_ABSENT_S:
                self._faces.set(report)
                return report, None
            self._faces.update(report)
            return published, lower_since
        self._faces.update(report)
        return published, None
