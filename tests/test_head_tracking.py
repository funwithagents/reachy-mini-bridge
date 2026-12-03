"""Functional tests for the bridge's head tracker (specs/motion/head_tracking.md).

Offline and daemon-free: the geometry is upstream's pure helpers, and the closed loop is
the real ``MotionSession`` on a ``FakeReachyMini`` at real time, fed by a "detector" that
projects the test scene's portrait through the sim camera's pinhole from the head pose
the loop commanded — the head-mounted camera — so the head's own motion feeds back
into what the tracker sees, as on the viewer sim.
"""

from __future__ import annotations

import asyncio
import itertools
import math
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from reachy_mini.vision.look_at import default_head_to_camera_transform
from scipy.spatial.transform import Rotation

from reachy_mini_bridge import face_detection as fd
from reachy_mini_bridge import head_tracking
from reachy_mini_bridge.config import (
    ApproachSettings,
    MirroringSettings,
    PersonalSpaceSettings,
    SimCameraSettings,
    TrackingSettings,
)
from reachy_mini_bridge.face_detection import Face, FaceReport, PeopleReport, Person
from reachy_mini_bridge.fake_reachy_mini import FakeReachyMini
from reachy_mini_bridge.head_tracking import (
    SIM_EYE_CAMERA_FOVY_DEG,
    CameraModel,
    HeadTracker,
    HeadTrackingReport,
    expected_pixel,
    frame_head_pose,
    in_frame,
    pinhole_intrinsics,
    sim_hfov_deg,
    world_direction,
)
from reachy_mini_bridge.motion import GazeAim, MotionSession
from reachy_mini_bridge.testing.gaze import OVERSHOOT_MAX_DEG, YAW_TOLERANCE_DEG
from reachy_mini_bridge.testing.sim_scene import DEFAULT_FACE_POS

if TYPE_CHECKING:
    import numpy.typing as npt

DETECT_HZ = 10.0  # upstream's detector sees the camera feed at 10 fps


def _present(report: FaceReport) -> PeopleReport:
    """Every face of ``report`` a person present and seen: the people the detection loop
    reports beside a frame whose faces have all been confirmed."""
    return PeopleReport(
        people=tuple(
            Person(
                track_id=f.track_id,
                seen=True,
                in_view=True,
                last_seen_ts=report.ts,
                first_seen_ts=report.ts,
                missing_s=0.0,
                face=f,
            )
            for f in report.faces
        ),
        arrived=(),
        left=(),
        ts=report.ts,
        active=True,
    )


def _observe(tracker: HeadTracker, report: FaceReport) -> None:
    """An observation whose faces are all people present (the geometry tests' feed)."""
    tracker.observe(report, _present(report))


class _Tracks:
    """A stand-in for the detection loop's tracks and people (specs/vision/perception.md
    "Tracks", "The people present") over faces scripted with their track ids: a face is a
    person from its first sighting — the confirmation is test_face_detection's to pin —
    missing while the camera frames where it was seen, gone once missing
    ``TRACK_LOST_S`` over ``TRACK_MIN_MISSES`` observations, or unseen
    ``UNOBSERVABLE_MAX_S`` whatever the view. A fixed camera frames every direction."""

    def __init__(self, camera: CameraModel) -> None:
        self.camera = camera
        self.people: dict[int, dict[str, Any]] = {}

    def _direction(
        self, face: Face, pose: npt.NDArray[np.float64] | None
    ) -> npt.NDArray[np.float64] | None:
        if self.camera.fixed or pose is None:
            return None
        width, height = self.camera.size
        u = (face.x + 1.0) / 2.0 * (width - 1)
        v = (face.y + 1.0) / 2.0 * (height - 1)
        return world_direction(u, v, pose, self.camera)

    def _in_view(self, direction: npt.NDArray[np.float64] | None, pose: Any) -> bool:
        if direction is None or pose is None:
            return True
        pixel = expected_pixel(direction, pose, self.camera)
        return pixel is not None and in_frame(pixel, self.camera.size)

    def observe(
        self, faces: tuple[Face, ...], ts: float, pose: Any = None
    ) -> PeopleReport:
        seen = {f.track_id: f for f in faces}
        for track_id, person in list(self.people.items()):
            if track_id in seen:
                continue
            if self._in_view(person["direction"], pose):
                person["misses"] += 1
                person["missing"] += ts - person["updated"]
            person["updated"] = ts
            if (
                person["misses"] >= fd.TRACK_MIN_MISSES
                and person["missing"] >= fd.TRACK_LOST_S
            ) or ts - person["seen"] > fd.UNOBSERVABLE_MAX_S:
                del self.people[track_id]
        for track_id, face in seen.items():
            self.people[track_id] = {
                "face": face,
                "seen": ts,
                "updated": ts,
                "misses": 0,
                "missing": 0.0,
                "direction": self._direction(face, pose),
            }
        return PeopleReport(
            people=tuple(
                Person(
                    track_id=track_id,
                    seen=track_id in seen,
                    in_view=True,
                    last_seen_ts=person["seen"],
                    first_seen_ts=person["seen"],
                    missing_s=person["missing"],
                    face=person["face"],
                )
                for track_id, person in sorted(self.people.items())
            ),
            arrived=(),
            left=(),
            ts=ts,
            active=True,
        )

    def clear(self, ts: float) -> PeopleReport:
        self.people.clear()
        return PeopleReport(people=(), arrived=(), left=(), ts=ts, active=False)


# The posture's defaults, which the posture tests expect (specs/core/config.md "`motion.tracking`").
DEFAULTS = TrackingSettings()
# The online delay estimate, which the estimate's own tests opt into.
ESTIMATE = TrackingSettings(frame_delay_s="estimate")
LEAN_MM = DEFAULTS.approach.lean_mm
BACK_MM = DEFAULTS.personal_space.max_back_mm
SPACE = DEFAULTS.personal_space
ROLL_CAP_DEG = DEFAULTS.mirroring.max_deg
# The look-at alone: what the tests of whom the head follows compare aims against.
NO_POSTURE = TrackingSettings(
    mirroring=MirroringSettings(enabled=False),
    approach=ApproachSettings(enabled=False),
    personal_space=PersonalSpaceSettings(enabled=False),
)
POLL_HZ = 30.0  # the detection loop's poll rate


@asynccontextmanager
async def _running(session: MotionSession) -> AsyncIterator[MotionSession]:
    """``start()`` / ``stop()`` around a block — what the bridge does with the session."""
    await session.start()
    try:
        yield session
    finally:
        await session.stop()


def _pose(aim: GazeAim | None) -> npt.NDArray[np.float64] | None:
    """The pose an aim's parts compose to (``None`` for a withdrawn aim)."""
    return None if aim is None else aim.pose()


def _yaw_deg(head: npt.NDArray[np.float64]) -> float:
    return float(Rotation.from_matrix(head[:3, :3]).as_euler("ZYX", degrees=True)[0])


def _report(x: float, y: float, ts: float) -> FaceReport:
    return FaceReport(
        faces=(Face(x=x, y=y, roll=None, size=0.2),),
        ts=ts,
        source="yunet",
        active=True,
    )


def _nobody() -> FaceReport:
    return FaceReport(faces=(), ts=time.perf_counter(), source="yunet", active=True)


def _project(
    face: tuple[float, float, float], head: npt.NDArray[np.float64], camera: CameraModel
) -> tuple[float, float]:
    """The face's normalised image position seen by a camera mounted on ``head`` — the
    inverse of the tracker's geometry, with an ideal pinhole."""
    cam = head @ default_head_to_camera_transform()
    p = np.linalg.inv(cam) @ np.array([*face, 1.0])
    width, height = camera.size
    u = camera.K[0, 0] * p[0] / p[2] + camera.K[0, 2]
    v = camera.K[1, 1] * p[1] / p[2] + camera.K[1, 2]
    return u / (width - 1) * 2 - 1, v / (height - 1) * 2 - 1


async def _closed_loop(
    face: tuple[float, float, float],
    seconds: float,
    *,
    frame_delay_s: float = 0.0,
    settings: TrackingSettings | None = None,
) -> tuple[list[float], tuple[float, float], float]:
    """Track ``face`` for ``seconds``: every detection projects it from the head pose
    of ``frame_delay_s`` ago — when its frame was taken — and is stamped *now*, as the
    camera feed stamps a frame with its arrival time, so the tracker is never told the
    delay.
    The commanded yaw at every poll, where the face projects at the end, and the
    tracker's delay estimate."""
    robot = FakeReachyMini()
    camera = CameraModel.for_sim(SimCameraSettings(source="sim"))
    async with _running(MotionSession(robot, presence=True, idle="hold")) as session:
        tracker = HeadTracker(
            camera,
            history=session.head_pose_history,
            set_gaze=session.set_gaze,
            settings=settings or TrackingSettings(),
        )
        session.resume()
        yaws: list[float] = []
        report = _nobody()
        detected_at = -math.inf
        deadline = time.perf_counter() + seconds
        while time.perf_counter() < deadline:
            now = time.perf_counter()
            if now - detected_at >= 1.0 / DETECT_HZ:
                detected_at = now
                frame_pose = session.head_pose_at(now - frame_delay_s)
                x, y = _project(face, frame_pose, camera)
                report = _report(x, y, ts=now)
            _observe(tracker, report)
            yaws.append(_yaw_deg(robot.last_target[0]))
            await asyncio.sleep(1.0 / POLL_HZ)
        return yaws, _project(face, robot.last_target[0], camera), tracker.delay_s


def _face_at(lateral: float) -> tuple[float, float, float]:
    x, _y, z = DEFAULT_FACE_POS
    return (x, lateral, z)


def _expected_yaw(lateral: float) -> float:
    return math.degrees(math.atan2(lateral, DEFAULT_FACE_POS[0]))


def _assert_converged(
    yaws: list[float], centre: tuple[float, float], lateral: float
) -> None:
    expected = _expected_yaw(lateral)
    assert yaws[-1] == pytest.approx(expected, abs=3.0)
    assert abs(centre[0]) < 0.1 and abs(centre[1]) < 0.1
    if lateral:
        direction = math.copysign(1.0, expected)
        past = [(y - expected) * direction for y in yaws]
        peak = past.index(max(past))
        # past the face once, by a bounded amount, and never swinging back far short of
        # it: the live convergence kit's thresholds, one acceptance for both tiers
        assert past[peak] <= OVERSHOOT_MAX_DEG
        assert min(past[peak:]) >= -YAW_TOLERANCE_DEG


def test_the_head_converges_on_the_face_ahead_and_to_either_side() -> None:
    laterals = (0.0, 0.15, -0.15)

    async def run() -> list[tuple[list[float], tuple[float, float], float]]:
        return list(
            await asyncio.gather(*(_closed_loop(_face_at(la), 4.0) for la in laterals))
        )

    for lateral, (yaws, centre, _delay) in zip(
        laterals, asyncio.run(run()), strict=True
    ):
        _assert_converged(yaws, centre, lateral)


def test_an_unreported_frame_delay_is_learned_and_the_head_still_settles() -> None:
    """The frame is 0.3 s older than its timestamp says — a frame stamped with its
    arrival time, as the live backends' are: the tracker learns the delay from its first
    turn and the head settles on the face."""
    face = _face_at(0.15)
    yaws, centre, delay = asyncio.run(
        _closed_loop(face, 5.0, frame_delay_s=0.3, settings=ESTIMATE)
    )
    assert delay == pytest.approx(0.3, abs=0.1)
    _assert_converged(yaws, centre, 0.15)


def test_a_fixed_frame_delay_is_used_as_given_and_never_estimated() -> None:
    """`frame_delay_s` fixes the delay (specs/motion/head_tracking.md "The head pose the
    frame was taken from"): frames 0.3 s older than their stamp, the delay fixed at the
    truth — the head settles on the face and `delay_s` reads the fixed value."""
    face = _face_at(0.15)
    fixed = TrackingSettings(frame_delay_s=0.3)
    yaws, centre, delay = asyncio.run(
        _closed_loop(face, 5.0, frame_delay_s=0.3, settings=fixed)
    )
    assert delay == 0.3
    _assert_converged(yaws, centre, 0.15)


def test_the_delay_is_zero_by_default_a_number_fixes_it_and_estimate_fits_it() -> None:
    """`frame_delay_s` (specs/motion/head_tracking.md "The frame delay"): 0 by default, a
    frame aimed against the pose at its arrival; a number fixes another; "estimate" runs
    the online fit from its prior. While the delay is fixed no detection joins the fit,
    and the estimate resumes from where it stood."""
    tracker = HeadTracker(
        CameraModel.for_sim(SimCameraSettings()),
        history=lambda: (np.array([time.perf_counter()]), np.eye(4)[np.newaxis]),
        set_gaze=lambda aim, *, focus=False: None,
    )
    assert tracker.delay_s == 0.0
    tracker.configure(TrackingSettings(frame_delay_s=0.12))
    tracker.start()
    for k in range(20):
        _observe(tracker, _report(0.1 * math.sin(k), 0.0, ts=time.perf_counter()))
    assert tracker.delay_s == 0.12
    assert not tracker._detections  # the fit is not fed while the delay is fixed
    tracker.configure(ESTIMATE)
    assert tracker.fixed_delay_s is None
    assert tracker.delay_s == head_tracking.DELAY_PRIOR_S


def _jumping_face_while_turning() -> float:
    """The delay estimate after 2 s of a face jumping from side to side while the head
    turns 30 deg over the window — a scene no delay explains."""
    now = time.perf_counter()
    times = now - 3.0 + np.arange(0.0, 3.001, 0.02, dtype=np.float64)
    poses = np.stack([_turned(yaw) for yaw in np.linspace(0.0, 30.0, len(times))])
    tracker = HeadTracker(
        CameraModel.for_sim(SimCameraSettings()),
        history=lambda: (times, poses),
        set_gaze=lambda aim, *, focus=False: None,
        settings=ESTIMATE,
    )
    for k in range(20):
        _observe(tracker, _report(0.5 if k % 2 else -0.5, 0.0, ts=now - 2.0 + 0.1 * k))
    return tracker.delay_s


def test_a_face_moving_while_the_head_turns_leaves_the_estimate_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The fit is taken only when distinct (specs/motion/head_tracking.md "The delay estimate"):
    a face that jumps about while the head turns fits no delay — every delay spreads the
    directions alike — so the estimate holds. Without the contrast rule (every fit taken)
    the same scene moves it: a flat score's minimum is noise."""
    assert _jumping_face_while_turning() == head_tracking.DELAY_PRIOR_S
    monkeypatch.setattr(head_tracking, "DELAY_MAX_CONTRAST", 1.0)
    assert _jumping_face_while_turning() != head_tracking.DELAY_PRIOR_S


def _turned(yaw_deg: float) -> npt.NDArray[np.float64]:
    pose = np.eye(4)
    pose[:3, :3] = Rotation.from_euler("z", yaw_deg, degrees=True).as_matrix()
    return pose


def test_the_estimate_holds_while_the_head_is_still() -> None:
    """A still head says nothing about the delay: every delay fits alike."""
    tracker = HeadTracker(
        CameraModel.for_sim(SimCameraSettings()),
        history=lambda: (np.array([time.perf_counter()]), np.eye(4)[np.newaxis]),
        set_gaze=lambda aim, *, focus=False: None,
        settings=ESTIMATE,
    )
    for k in range(20):
        _observe(tracker, _report(0.1 * math.sin(k), 0.0, ts=time.perf_counter()))
        time.sleep(0.01)
    assert tracker.delay_s == head_tracking.DELAY_PRIOR_S


def test_a_report_carrying_its_frame_pose_is_aimed_against_it() -> None:
    """A source that knows the pose its frame was captured from (a custom detector)
    needs no estimate: the face straight ahead of a head turned 20 deg is at 20 deg."""
    sent: list[Any] = []
    tracker = HeadTracker(
        CameraModel.for_sim(SimCameraSettings()),
        history=lambda: (np.array([time.perf_counter()]), np.eye(4)[np.newaxis]),
        set_gaze=lambda aim, *, focus=False: sent.append(_pose(aim)),
    )
    turned = Rotation.from_euler("z", 20.0, degrees=True).as_matrix()
    pose = np.eye(4)
    pose[:3, :3] = turned
    report = replace(_report(0.0, 0.0, ts=time.perf_counter()), head_pose=pose)
    _observe(tracker, report)
    assert _yaw_deg(sent[-1]) == pytest.approx(20.0, abs=0.5)


def test_frame_head_pose_is_the_pose_the_frame_was_taken_from() -> None:
    """The one rule the aim and the sim's face markers share: the neutral pose for a
    fixed camera, a stamped report's own pose, else the reported pose at the report's
    time minus the delay — a read that leaves the delay estimate alone."""
    times = np.array([10.0, 10.1, 10.2, 10.3])
    poses = np.stack([_turned(yaw) for yaw in (0.0, 10.0, 20.0, 30.0)])
    history = lambda: (times, poses)
    head_mounted = CameraModel.for_sim(SimCameraSettings())
    unstamped = _report(0.0, 0.0, ts=10.3)

    def yaw(report: FaceReport, camera: CameraModel, delay: float, now: float) -> float:
        return _yaw_deg(
            frame_head_pose(report.ts, report.head_pose, camera, history, delay, now)
        )

    # Unstamped: the history at the report's time minus the delay.
    assert yaw(unstamped, head_mounted, 0.0, 99.0) == pytest.approx(30.0)
    assert yaw(unstamped, head_mounted, 0.2, 99.0) == pytest.approx(10.0)
    # A report without a time is placed at `now`.
    timeless = _report(0.0, 0.0, ts=0.0)
    assert yaw(timeless, head_mounted, 0.1, 10.2) == pytest.approx(10.0)
    # Stamped: its own pose, whatever the history and the delay say.
    stamped = replace(unstamped, head_pose=_turned(-15.0))
    assert yaw(stamped, head_mounted, 0.2, 99.0) == pytest.approx(-15.0)
    # A fixed camera: the neutral pose, even for a stamped report.
    fixed = CameraModel.for_sim(SimCameraSettings(source="webcam"))
    assert yaw(stamped, fixed, 0.2, 99.0) == pytest.approx(0.0)
    assert yaw(unstamped, fixed, 0.0, 99.0) == pytest.approx(0.0)

    # Reading it for a marker never feeds the tracker's estimate.
    tracker = HeadTracker(
        head_mounted,
        history=history,
        set_gaze=lambda aim, *, focus=False: None,
        settings=ESTIMATE,
    )
    for _ in range(20):
        frame_head_pose(
            unstamped.ts, None, head_mounted, history, tracker.delay_s, 99.0
        )
    assert tracker.delay_s == head_tracking.DELAY_PRIOR_S
    assert not tracker._detections


async def _constant_observation(camera: CameraModel, seconds: float) -> list[float]:
    """A person standing still in front of a camera: the same pixel every poll."""
    robot = FakeReachyMini()
    async with _running(MotionSession(robot, presence=True, idle="hold")) as session:
        tracker = HeadTracker(
            camera,
            history=session.head_pose_history,
            set_gaze=session.set_gaze,
        )
        session.resume()
        yaws: list[float] = []
        deadline = time.perf_counter() + seconds
        while time.perf_counter() < deadline:
            _observe(tracker, _report(0.3, 0.0, ts=time.perf_counter()))
            yaws.append(_yaw_deg(robot.last_target[0]))
            await asyncio.sleep(1.0 / POLL_HZ)
        return yaws


def test_a_fixed_camera_settles_where_the_pixel_points_from_rest() -> None:
    webcam = CameraModel.for_sim(SimCameraSettings(source="webcam", hfov_deg=70.0))
    assert webcam.fixed
    # x = 0.3 of a 70 deg pinhole is atan(0.3 tan 35 deg) to the right — negative yaw
    expected = -math.degrees(math.atan(0.3 * math.tan(math.radians(35.0))))

    async def run() -> tuple[list[float], list[float]]:
        return await asyncio.gather(
            _constant_observation(webcam, 3.0),
            _constant_observation(replace(webcam, fixed=False), 3.0),
        )

    fixed, mounted = asyncio.run(run())
    held = fixed[-int(1.5 * POLL_HZ) :]  # the last 1.5 s
    assert all(y == pytest.approx(expected, abs=1.0) for y in held)
    assert max(held) - min(held) < 0.5  # no drift
    # head-mounted geometry adds the same offset again at every observation: the bug a
    # fixed camera guards against
    assert max(abs(y) for y in mounted) > 30.0


def test_focus_goes_with_every_aim_and_stop_withdraws_it() -> None:
    sent: list[tuple[Any, bool]] = []
    tracker = HeadTracker(
        CameraModel.for_sim(SimCameraSettings()),
        history=lambda: (np.array([time.perf_counter()]), np.eye(4)[np.newaxis]),
        set_gaze=lambda aim, *, focus=False: sent.append((_pose(aim), focus)),
    )
    _observe(tracker, _report(0.0, 0.0, ts=time.perf_counter()))
    tracker.focus = True
    _observe(tracker, _report(0.0, 0.0, ts=time.perf_counter()))
    tracker.stop()
    assert [f for _, f in sent] == [False, True, True]
    assert sent[-1][0] is None and not tracker.engaged


# --- whom the head follows (specs/motion/head_tracking.md "Whom the head follows") -------
#
# Driven directly with scripted reports on a clock the test moves: a fixed (webcam)
# camera, so an aim needs no pose history and one face always gives the same aim.


class _Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def perf_counter(self) -> float:
        return self.now


class _Published:
    """What the tracker publishes on (``value`` / ``set`` / ``update``), recorded; the
    bridge's ``Observable`` must be driven from the event loop, these tests are not."""

    def __init__(self) -> None:
        self.value = HeadTrackingReport.inactive()
        self.sets: list[HeadTrackingReport] = []

    def set(self, value: HeadTrackingReport) -> None:
        self.value = value
        self.sets.append(value)

    def update(self, value: HeadTrackingReport) -> None:
        self.value = value


class _Chooser:
    """A running tracker on a test clock, recording its aims and published reports. A
    fixed (webcam) camera unless ``camera`` says otherwise; a head-mounted one sees from
    ``pose`` — the head's reported pose, its reports stamped with it."""

    def __init__(
        self, monkeypatch: pytest.MonkeyPatch, camera: CameraModel | None = None
    ) -> None:
        self.clock = _Clock()
        monkeypatch.setattr(
            head_tracking, "time", SimpleNamespace(perf_counter=self.clock.perf_counter)
        )
        self.aims: list[Any] = []
        self.report = _Published()
        self.published = self.report.sets
        self.pose: npt.NDArray[np.float64] = np.eye(4)
        camera = camera or CameraModel.for_sim(SimCameraSettings(source="webcam"))
        self.mounted = not camera.fixed
        self.tracks = _Tracks(camera)
        self.tracker = HeadTracker(
            camera,
            history=lambda: (np.array([self.clock.now]), self.pose[np.newaxis]),
            set_gaze=lambda aim, *, focus=False: self.aims.append(_pose(aim)),
            settings=NO_POSTURE,
            report=self.report,  # type: ignore[arg-type]
        )
        self.tracker.start()

    def see(self, *faces: Face, after: float = 0.1) -> None:
        self.clock.now += after
        pose = self.pose if self.mounted else None
        self.tracker.observe(
            FaceReport(
                faces=tuple(faces),
                ts=self.clock.now,
                source="custom",
                active=True,
                head_pose=pose,
            ),
            self.tracks.observe(tuple(faces), self.clock.now, pose),
        )

    def tick(self, after: float = 0.1) -> None:
        """Time passing without an observation: the camera silent."""
        self.clock.now += after

    def clear(self) -> None:
        """The detection loop clearing its tracks (stopped, its detector down or
        swapped): every person leaves."""
        self.tracker.observe(None, self.tracks.clear(self.clock.now))

    def aim_at(self, face: Face) -> Any:
        """The aim a tracker gives this face alone."""
        aims: list[Any] = []
        fresh = HeadTracker(
            self.tracker.camera,
            history=lambda: (np.zeros(0), np.zeros((0, 4, 4))),
            set_gaze=lambda aim, *, focus=False: aims.append(_pose(aim)),
            settings=NO_POSTURE,
        )
        # the aim depends on the position alone; sized so a fresh tracker acquires it
        _observe(
            fresh,
            FaceReport(
                faces=(replace(face, size=1.0),), ts=0.0, source="custom", active=True
            ),
        )
        return aims[0]

    def aiming_at(self, face: Face) -> bool:
        return self.aims[-1] is not None and np.allclose(
            self.aims[-1], self.aim_at(face)
        )


def _person(track_id: int, x: float, size: float) -> Face:
    return Face(x=x, y=0.0, roll=None, size=size, track_id=track_id)


NEAR = 0.30  # sizes: a face at desk range...
FAR = 0.12  # ...one further back, still above TRACKING_MIN_SIZE (0.07)
SPECK = 0.05  # below it


def test_a_face_not_yet_a_person_is_not_acquired(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The tracker chooses among the people present: a face the detection loop has not
    confirmed — a one-frame false detection, a newcomer's first sightings — never turns
    the head, however big; once it is a person, it is acquired at once."""
    chooser = _Chooser(monkeypatch)
    ghost = _person(1, 0.4, NEAR)
    report = FaceReport(faces=(ghost,), ts=0.1, source="custom", active=True)
    empty = PeopleReport(people=(), arrived=(), left=(), ts=0.1, active=True)
    chooser.tracker.observe(report, empty)  # seen, not a person
    assert chooser.tracker.following is None and chooser.aims == []
    chooser.see(ghost)  # confirmed: a person now
    assert chooser.tracker.following == 1 and chooser.aiming_at(ghost)


def test_the_biggest_eligible_face_is_followed_first(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    chooser = _Chooser(monkeypatch)
    far, near = _person(1, -0.4, FAR), _person(2, 0.4, NEAR)
    chooser.see(far, near)
    assert chooser.tracker.following == 2 and chooser.aiming_at(near)
    assert chooser.report.value.track_id == 2
    assert chooser.report.value.attention == "engaged"


def test_a_bigger_face_appearing_does_not_take_the_head(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    chooser = _Chooser(monkeypatch)
    far = _person(1, -0.4, FAR)
    chooser.see(far)
    for _ in range(30):  # three seconds with a nearer face beside the followed one
        chooser.see(far, _person(2, 0.4, NEAR))
    assert chooser.tracker.following == 1 and chooser.aiming_at(far)
    assert [r.track_id for r in chooser.published] == [None, 1]  # started, engaged


def test_a_short_absence_holds_the_aim_and_the_face_is_followed_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(head_tracking, "TRACKING_SWITCH_S", 1.0)
    chooser = _Chooser(monkeypatch)
    followed, other = _person(1, -0.4, NEAR), _person(2, 0.4, NEAR)
    chooser.see(followed, other)
    aims_before, published_before = len(chooser.aims), len(chooser.published)
    for _ in range(5):  # half a second without the followed face
        chooser.see(other)
    assert len(chooser.aims) == aims_before  # no new aim: the last one stands
    chooser.see(followed, other)
    assert chooser.tracker.following == 1 and chooser.aiming_at(followed)
    assert len(chooser.published) == published_before  # nothing to wake anyone for


def test_after_the_switch_time_the_biggest_other_face_is_followed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(head_tracking, "TRACKING_SWITCH_S", 1.0)
    chooser = _Chooser(monkeypatch)
    followed = _person(1, 0.0, NEAR)
    small, big = _person(2, -0.5, FAR), _person(3, 0.5, 0.2)
    chooser.see(followed, small, big)
    chooser.see(small, big)  # the followed face goes missing
    chooser.see(small, big, after=0.5)
    assert chooser.tracker.following == 1  # still holding at 0.5 s
    chooser.see(small, big, after=0.5)  # 1.0 s missing: switch
    assert chooser.tracker.following == 3 and chooser.aiming_at(big)
    assert [r.track_id for r in chooser.published][-1] == 3
    assert chooser.published[-1].attention == "engaged"


def test_only_specks_in_view_hold_until_the_loss(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(head_tracking, "TRACKING_SWITCH_S", 1.0)
    monkeypatch.setattr(fd, "TRACK_LOST_S", 2.0)
    chooser = _Chooser(monkeypatch)
    followed, speck = _person(1, 0.0, NEAR), _person(2, 0.5, SPECK)
    chooser.see(followed)
    chooser.see(speck)
    chooser.see(speck, after=1.5)  # past the switch time, nobody large enough
    assert chooser.tracker.following == 1 and chooser.aims[-1] is not None
    chooser.see(speck, after=0.5)  # 2.0 s: the loss
    assert chooser.tracker.following is None and chooser.aims[-1] is None
    assert chooser.report.value == HeadTrackingReport(
        active=True,
        focus=False,
        attention="watching",
        track_id=None,
        ts=chooser.report.value.ts,
    )


def test_silence_holds_the_aim_until_the_tracks_are_cleared(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No observation at all after a sighting — a dead camera, a detector that keeps
    raising — leaves the people as they stood, and the aim with them, until the
    detection loop reads its detector down and clears its tracks: the followed person
    leaves, and the loss is published once (specs/motion/head_tracking.md "Easing, loss,
    focus")."""
    chooser = _Chooser(monkeypatch)
    chooser.see(_person(1, 0.0, NEAR))
    sets = len(chooser.published)
    chooser.tick(after=4.0)  # silence
    assert chooser.tracker.following == 1 and chooser.aims[-1] is not None
    chooser.clear()  # the detector down: every person leaves
    assert chooser.tracker.following is None and chooser.aims[-1] is None
    assert len(chooser.published) == sets + 1
    assert chooser.published[-1].attention == "watching"


def test_the_loss_counts_from_the_last_sighting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The followed person leaves once the tracks have missed them ``TRACK_LOST_S`` in
    view over ``TRACK_MIN_MISSES`` observations — counted from their last sighting,
    however few observations came in between."""
    monkeypatch.setattr(fd, "TRACK_LOST_S", 2.0)
    chooser = _Chooser(monkeypatch)
    chooser.see(_person(1, 0.0, NEAR))
    chooser.see(
        after=1.5
    )  # the first report without the face, 1.5 s after the sighting
    chooser.see(after=0.4)  # 1.9 s: held
    assert chooser.tracker.following == 1
    chooser.see(after=0.2)  # 2.1 s since the sighting, the third miss
    assert chooser.tracker.following is None and chooser.aims[-1] is None


def test_the_aim_is_withdrawn_once_nobody_is_seen_and_returns_with_a_face(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(fd, "TRACK_LOST_S", 0.2)
    chooser = _Chooser(monkeypatch)
    chooser.see(_person(1, 0.0, NEAR))
    assert chooser.tracker.engaged
    assert len(chooser.aims) == 1 and chooser.aims[0] is not None
    chooser.see(after=0.05)  # a missed frame is not a loss
    assert chooser.tracker.engaged and len(chooser.aims) == 1
    for _ in range(3):  # 0.35 s without a face
        chooser.see()
    assert not chooser.tracker.engaged
    assert len(chooser.aims) == 2 and chooser.aims[1] is None  # withdrawn once
    face = _person(2, 0.2, NEAR)
    chooser.see(face)
    assert chooser.tracker.engaged and chooser.aiming_at(face)


def test_an_eligible_face_between_the_switch_and_the_loss_is_followed_at_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(head_tracking, "TRACKING_SWITCH_S", 1.0)
    chooser = _Chooser(monkeypatch)
    chooser.see(_person(1, 0.0, NEAR))
    chooser.see()
    chooser.see(after=1.2)  # nobody at all, past the switch time
    newcomer = _person(4, 0.3, FAR)
    chooser.see(newcomer, after=0.3)
    assert chooser.tracker.following == 4 and chooser.aiming_at(newcomer)


def test_a_followed_face_moving_away_stays_followed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    chooser = _Chooser(monkeypatch)
    chooser.see(_person(1, 0.0, NEAR))
    receding = _person(1, 0.1, SPECK)  # now smaller than the acquisition gate
    for _ in range(20):
        chooser.see(receding, _person(2, 0.5, NEAR))
    assert chooser.tracker.following == 1 and chooser.aiming_at(receding)


def test_the_report_wakes_on_state_changes_and_updates_on_aims(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    chooser = _Chooser(monkeypatch)
    face = _person(1, 0.0, NEAR)
    chooser.see(face)
    ts_first = chooser.report.value.ts
    for i in range(5):  # the face moves: fresh ts, nothing published
        chooser.see(_person(1, 0.05 * i, NEAR))
    assert chooser.report.value.ts > ts_first
    chooser.tracker.start(focus=True)
    chooser.tracker.stop()
    assert [
        (r.active, r.focus, r.attention, r.track_id) for r in chooser.published
    ] == [
        (True, False, "watching", None),  # started
        (True, False, "engaged", 1),  # engaged on the face
        (True, True, "engaged", 1),  # focus switched
        (False, False, None, None),  # stopped
    ]
    assert chooser.report.value == HeadTrackingReport.inactive()


# --- a pinned face (specs/motion/head_tracking.md "A pinned face") ------------------------


def test_a_pinned_face_is_followed_over_a_bigger_one_at_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    chooser = _Chooser(monkeypatch)
    far, near = _person(1, -0.4, FAR), _person(2, 0.4, NEAR)
    chooser.see(far, near)
    assert chooser.tracker.following == 2  # automatic: the biggest
    chooser.tracker.pin(1)
    assert chooser.tracker.following == 1  # the pin takes the follow at once
    chooser.see(far, near)
    assert chooser.aiming_at(far)
    for _ in range(30):  # three seconds beside the bigger face
        chooser.see(far, near)
    assert chooser.tracker.following == 1 and chooser.aiming_at(far)
    assert (chooser.report.value.track_id, chooser.report.value.pinned_track_id) == (
        1,
        1,
    )


def test_a_pinned_face_below_the_acquisition_gate_is_followed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    chooser = _Chooser(monkeypatch)
    chooser.tracker.pin(3)
    speck = _person(3, 0.3, SPECK)
    chooser.see(_person(1, -0.4, NEAR))  # someone else, bigger: not acquired
    assert chooser.tracker.following is None and chooser.aims == []
    chooser.see(speck, _person(1, -0.4, NEAR))
    assert chooser.tracker.following == 3 and chooser.aiming_at(speck)


def test_a_pinned_face_never_switches_and_its_loss_keeps_the_pin(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(head_tracking, "TRACKING_SWITCH_S", 1.0)
    monkeypatch.setattr(fd, "TRACK_LOST_S", 2.0)
    chooser = _Chooser(monkeypatch)
    pinned, other = _person(1, 0.0, NEAR), _person(2, 0.5, NEAR)
    chooser.tracker.pin(1)
    chooser.see(pinned, other)
    chooser.see(other)  # the pinned face goes missing
    chooser.see(other, after=1.2)  # past the switch time: held, no switch
    assert chooser.tracker.following == 1 and chooser.aims[-1] is not None
    chooser.see(other, after=0.8)  # 2.0 s: the loss
    assert chooser.tracker.following is None and chooser.aims[-1] is None
    assert chooser.report.value == HeadTrackingReport(
        active=True,
        focus=False,
        attention="watching",
        track_id=None,
        ts=chooser.report.value.ts,
        pinned_track_id=1,
    )
    for _ in range(10):  # nobody else is acquired
        chooser.see(other)
    assert chooser.tracker.following is None and chooser.aims[-1] is None
    chooser.see(pinned, other)  # the pinned face back under its id
    assert chooser.tracker.following == 1 and chooser.aiming_at(pinned)


def test_a_pin_on_a_person_missing_holds_the_aim_until_they_leave(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pinning a person present but not seen: the head holds where it looked — no step,
    no fade — and lets go when the tracks drop them, the pin kept."""
    monkeypatch.setattr(fd, "TRACK_LOST_S", 2.0)
    chooser = _Chooser(monkeypatch)
    seen, missing = _person(1, 0.3, NEAR), _person(2, -0.3, FAR)
    chooser.see(seen, missing)
    chooser.see(seen, after=0.5)  # person 2 missing since their sighting
    aims = len(chooser.aims)
    chooser.tracker.pin(2)
    assert chooser.report.value.track_id == 2
    chooser.see(seen, after=1.3)  # 1.8 s missing: held
    assert len(chooser.aims) == aims  # the previous aim stands
    chooser.see(seen, after=0.3)  # 2.1 s missing, the third miss: they left
    assert chooser.tracker.following is None and chooser.aims[-1] is None
    assert chooser.report.value.pinned_track_id == 2


def test_returning_to_automatic_keeps_the_face_and_switches_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(head_tracking, "TRACKING_SWITCH_S", 1.0)
    chooser = _Chooser(monkeypatch)
    pinned, other = _person(1, 0.0, FAR), _person(2, 0.5, NEAR)
    chooser.tracker.pin(1)
    chooser.see(pinned, other)
    chooser.tracker.pin(None)
    chooser.see(pinned, other)
    assert chooser.tracker.following == 1  # kept: a bigger face does not take the head
    assert chooser.report.value.pinned_track_id is None
    chooser.see(other)
    chooser.see(other, after=1.0)
    assert chooser.tracker.following == 2  # the automatic rules again


def test_the_pin_is_published_and_cleared_by_stop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    chooser = _Chooser(monkeypatch)
    chooser.see(_person(1, 0.0, NEAR))
    chooser.tracker.pin(1)  # the face followed already: only the pin changes
    chooser.tracker.pin(1)  # again: nothing new
    chooser.tracker.stop()
    assert [
        (r.attention, r.track_id, r.pinned_track_id) for r in chooser.published
    ] == [
        ("watching", None, None),  # started
        ("engaged", 1, None),  # automatic, on the face
        ("engaged", 1, 1),  # pinned
        (None, None, None),  # stopped: the pin cleared
    ]
    chooser.tracker.start()
    assert chooser.report.value.pinned_track_id is None


def test_the_sim_eye_camera_pinhole() -> None:
    # MuJoCo's fovy is vertical: 80 deg at 16:9 is ~112 deg horizontally, and both give
    # the same focal length in pixels (square pixels).
    hfov = sim_hfov_deg(80.0, 1280, 720)
    assert hfov == pytest.approx(112.3, abs=0.1)
    K = pinhole_intrinsics(hfov, (320, 180))
    f_vertical = 90 / math.tan(math.radians(40.0))
    np.testing.assert_allclose(
        K, [[f_vertical, 0, 160], [0, f_vertical, 90], [0, 0, 1]], rtol=1e-9
    )
    model = CameraModel.for_sim(SimCameraSettings(source="sim"))
    assert model.K[0, 0] == pytest.approx(429.0, abs=0.1) and not model.fixed


def test_the_sim_eye_camera_fovy_matches_the_scene() -> None:
    mujoco = pytest.importorskip("mujoco", reason="sim extra (mujoco) not installed")
    from reachy_mini.daemon.backend.mujoco.backend import MujocoBackend

    backend = MujocoBackend(scene="empty", headless=True, use_audio=False)
    cam = mujoco.mj_name2id(backend.model, mujoco.mjtObj.mjOBJ_CAMERA, "eye_camera")
    assert float(backend.model.cam_fovy[cam]) == pytest.approx(SIM_EYE_CAMERA_FOVY_DEG)


# --- the posture (specs/motion/head_tracking.md "The posture") ---------------------------
#
# Driven on the test clock like the choice: observations at 10 Hz of one face, the aims and
# the published report recorded. With the fixed (webcam) camera the frame's head pose is
# the rest pose, so a face's image roll is the person's roll as the robot sees it.


class _Posture:
    """A running tracker with the posture on, observing one face on the test clock."""

    def __init__(
        self,
        monkeypatch: pytest.MonkeyPatch,
        settings: TrackingSettings | None = None,
        camera: CameraModel | None = None,
    ) -> None:
        self.clock = _Clock()
        monkeypatch.setattr(
            head_tracking, "time", SimpleNamespace(perf_counter=self.clock.perf_counter)
        )
        self.aims: list[Any] = []
        self.focus: list[bool] = []
        self.report = _Published()

        def set_gaze(aim: Any, *, focus: bool = False) -> None:
            self.aims.append(_pose(aim))
            self.focus.append(focus)

        self.tracker = HeadTracker(
            camera or CameraModel.for_sim(SimCameraSettings(source="webcam")),
            history=lambda: (np.zeros(0), np.zeros((0, 4, 4))),
            set_gaze=set_gaze,
            settings=settings or TrackingSettings(enabled=True),
            report=self.report,  # type: ignore[arg-type]
        )
        self.tracks = _Tracks(self.tracker.camera)
        self.tracker.start()

    def see(
        self,
        seconds: float,
        *,
        roll_deg: float | None = 0.0,
        x: float = 0.0,
        distance_m: float | None = 1.0,
        head_pose: Any = None,
    ) -> None:
        face = Face(
            x=x,
            y=0.0,
            roll=None if roll_deg is None else math.radians(roll_deg),
            size=0.3,
            track_id=1,
            distance_m=distance_m,
        )
        for _ in range(round(seconds * 10)):
            self.clock.now += 0.1
            self.tracker.observe(
                FaceReport(
                    faces=(face,),
                    ts=self.clock.now,
                    source="custom",
                    active=True,
                    head_pose=head_pose,
                ),
                self.tracks.observe((face,), self.clock.now),
            )

    def nobody(self, seconds: float) -> None:
        for _ in range(round(seconds * 10)):
            self.clock.now += 0.1
            self.tracker.observe(
                FaceReport(faces=(), ts=self.clock.now, source="custom", active=True),
                self.tracks.observe((), self.clock.now),
            )

    @property
    def state(self) -> HeadTrackingReport:
        return self.report.value


def _roll_deg(aim: Any) -> float:
    """The aim's roll about its own forward axis, positive leaning toward the robot's
    right (its top toward world -y)."""
    return float(Rotation.from_matrix(aim[:3, :3]).as_euler("ZYX", degrees=True)[2])


def _rolled(roll_deg: float) -> npt.NDArray[np.float64]:
    pose = np.eye(4)
    pose[:3, :3] = Rotation.from_euler("x", roll_deg, degrees=True).as_matrix()
    return pose


def test_the_head_mirrors_a_tilt_past_the_deadband_and_never_steps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    posture = _Posture(monkeypatch)
    # the face's top tilted toward the image's right: toward the robot's right
    posture.see(6.0, roll_deg=8.0)
    rolls = [_roll_deg(aim) for aim in posture.aims]
    # the person's 8° less the 3° deadband, at gain 1, toward the same side of the room
    assert rolls[-1] == pytest.approx(8.0 - head_tracking.ROLL_DEADBAND_DEG, abs=0.1)
    assert posture.aims[-1][1, 2] < 0.0  # the head's top toward world -y: its right
    assert posture.state.roll_deg == pytest.approx(rolls[-1], abs=1e-3)
    assert rolls[0] == pytest.approx(0.0, abs=1e-3)  # grown in from the look-at alone
    # each 0.1 s observation moves the filter at most its first step toward the target:
    # an aim at 10 Hz that the loop's easing then spreads over its ticks
    first_step = 5.0 * (1 - math.exp(-0.1 / head_tracking.ROLL_SMOOTHING_S))
    assert max(abs(b - a) for a, b in itertools.pairwise(rolls)) < first_step + 0.05


def test_the_mirrored_roll_is_clamped_and_scaled_by_the_gain(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clamped = _Posture(monkeypatch)
    clamped.see(8.0, roll_deg=-30.0)
    assert _roll_deg(clamped.aims[-1]) == pytest.approx(-ROLL_CAP_DEG, abs=0.1)
    settings = TrackingSettings(enabled=True, mirroring=MirroringSettings(gain=2.0))
    doubled = _Posture(monkeypatch, settings)
    doubled.see(8.0, roll_deg=6.0)
    assert _roll_deg(doubled.aims[-1]) == pytest.approx(2 * (6.0 - 3.0), abs=0.1)


def test_an_upright_person_s_jitter_reads_exactly_level(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    posture = _Posture(monkeypatch)
    for roll in (2.5, -2.0, 1.0, -2.8, 2.9, 0.0) * 5:
        posture.see(0.1, roll_deg=roll)
    # (the look-at itself carries a roll of ~1e-5° from upstream's minimal rotation)
    assert all(_roll_deg(aim) == pytest.approx(0.0, abs=1e-3) for aim in posture.aims)
    assert posture.state.roll_deg == 0.0
    # a face without a roll is not mirrored either
    blank = _Posture(monkeypatch)
    blank.see(3.0, roll_deg=None)
    assert _roll_deg(blank.aims[-1]) == pytest.approx(0.0, abs=1e-3)


def test_the_robot_s_own_roll_is_not_read_as_the_person_s(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The head-mounted camera: a frame taken with the head rolled 6° shows an upright
    person rolled -6°; the tracker carries the eye line into the world with that frame's
    pose, so the person reads upright and the mirror never feeds back on itself."""
    camera = CameraModel.for_sim(SimCameraSettings(source="sim"))
    upright = _Posture(monkeypatch, camera=camera)
    upright.see(6.0, roll_deg=-6.0, head_pose=_rolled(6.0))
    assert _roll_deg(upright.aims[-1]) == pytest.approx(0.0, abs=0.1)
    # the same image from a level head is a person rolled -6°: mirrored past the deadband
    level = _Posture(monkeypatch, camera=camera)
    level.see(6.0, roll_deg=-6.0, head_pose=np.eye(4))
    assert _roll_deg(level.aims[-1]) == pytest.approx(-3.0, abs=0.1)


def _forward_mm(aim: Any) -> float:
    """The aim's translation along its own horizontal look direction, in millimetres."""
    forward = np.array([aim[0, 0], aim[1, 0], 0.0])
    return float(aim[:3, 3] @ forward / np.linalg.norm(forward)) * 1000.0


def test_the_head_leans_toward_a_person_along_the_look_direction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    posture = _Posture(monkeypatch)
    posture.see(10.0, x=0.6, distance_m=1.0)
    aim = posture.aims[-1]
    assert _forward_mm(aim) == pytest.approx(LEAN_MM, abs=0.1)
    assert posture.state.offset_mm == pytest.approx(LEAN_MM, abs=0.1)
    # toward the person at the image's right (world -y), not the front of the robot
    assert aim[1, 3] < -0.003
    assert aim[2, 3] == pytest.approx(0.0)  # horizontal
    # and at the filter's pace: about 1 - 1/e of the way after its time constant
    tau = head_tracking.OFFSET_SMOOTHING_S
    first = [_forward_mm(a) for a in posture.aims[: 1 + round(10 * tau)]]
    assert first[0] == 0.0
    assert first[-1] == pytest.approx(LEAN_MM * (1 - math.exp(-1)), abs=0.5)


@pytest.mark.parametrize(
    ("distance_m", "retreat_share"),
    [
        (SPACE.distance_m + 0.1, 0.0),  # outside the personal space: the lean alone
        (SPACE.distance_m, 0.0),  # at it: no retreat, no threshold to pump across
        (
            SPACE.distance_m - SPACE.span_m / 2,
            0.5,
        ),  # half the span in: half the retreat
        (SPACE.distance_m - SPACE.span_m - 0.05, 1.0),  # past the span: capped
        (None, 0.0),  # no distance: the lean alone
    ],
)
def test_a_person_too_close_pushes_the_head_back(
    monkeypatch: pytest.MonkeyPatch, distance_m: float | None, retreat_share: float
) -> None:
    expected_mm = LEAN_MM - BACK_MM * retreat_share
    posture = _Posture(monkeypatch)
    posture.see(14.0, distance_m=distance_m)
    assert _forward_mm(posture.aims[-1]) == pytest.approx(expected_mm, abs=0.1)


def test_the_posture_holds_while_the_face_is_missing_and_resets_after_the_loss(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    posture = _Posture(monkeypatch)
    posture.see(8.0, roll_deg=10.0, distance_m=1.0)
    held = posture.aims[-1]
    posture.nobody(0.5)  # within the switch time: the aim stands, nothing re-sent
    assert posture.aims[-1] is held
    posture.see(0.1, roll_deg=10.0, distance_m=1.0)  # back: continues, no step
    assert _forward_mm(posture.aims[-1]) == pytest.approx(_forward_mm(held), abs=0.5)
    posture.nobody(fd.TRACK_LOST_S + 0.2)
    assert posture.aims[-1] is None
    assert (posture.state.roll_deg, posture.state.offset_mm) == (0.0, 0.0)
    posture.see(0.1, roll_deg=10.0, distance_m=1.0)  # acquired afresh: look-at alone
    assert _roll_deg(posture.aims[-1]) == pytest.approx(0.0, abs=1e-3)
    assert posture.state.roll_deg == 0.0
    assert _forward_mm(posture.aims[-1]) == 0.0


def test_a_behaviour_switched_off_eases_out_without_a_step(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    posture = _Posture(monkeypatch)
    posture.see(10.0, roll_deg=10.0, distance_m=1.0)
    before = posture.aims[-1]
    settings = posture.tracker.settings
    posture.tracker.configure(
        replace(
            settings,
            mirroring=replace(settings.mirroring, enabled=False),
            approach=replace(settings.approach, enabled=False),
        )
    )
    posture.see(0.1, roll_deg=10.0, distance_m=1.0)
    after = posture.aims[-1]
    # one observation's step of each filter toward zero, never a jump to it
    roll_step = 1 - math.exp(-0.1 / head_tracking.ROLL_SMOOTHING_S)
    offset_step = 1 - math.exp(-0.1 / head_tracking.OFFSET_SMOOTHING_S)
    assert _roll_deg(after) == pytest.approx(
        _roll_deg(before) * (1 - roll_step), abs=0.05
    )
    assert _forward_mm(after) == pytest.approx(
        _forward_mm(before) * (1 - offset_step), abs=0.05
    )
    posture.see(10.0, roll_deg=10.0, distance_m=1.0)
    assert _roll_deg(posture.aims[-1]) == pytest.approx(0.0, abs=0.01)
    assert _forward_mm(posture.aims[-1]) == pytest.approx(0.0, abs=0.05)


def test_focus_goes_with_an_aim_that_keeps_its_posture(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    posture = _Posture(monkeypatch, TrackingSettings(enabled=True, focus=True))
    posture.see(8.0, roll_deg=10.0, distance_m=1.0)
    assert all(posture.focus)
    assert _roll_deg(posture.aims[-1]) == pytest.approx(7.0, abs=0.1)
    assert _forward_mm(posture.aims[-1]) == pytest.approx(LEAN_MM, abs=0.1)
    # the posture's easing is published silently: only the engagement woke a subscriber
    assert [r.attention for r in posture.report.sets] == ["watching", "engaged"]


def test_face_camera_point_is_the_pinhole_depth_of_the_box() -> None:
    """A face whose box is `box_height_m` tall at depth z spans f·h/z of the model's
    frame: the point comes back at that depth, on the face's ray."""
    camera = CameraModel.for_sim(SimCameraSettings(source="sim"))
    width, height = camera.size
    f = camera.K[1, 1]
    point = np.array([0.1, -0.05, 0.6])
    u = f * point[0] / point[2] + camera.K[0, 2]
    v = f * point[1] / point[2] + camera.K[1, 2]
    face = Face(
        x=u / (width - 1) * 2 - 1,
        y=v / (height - 1) * 2 - 1,
        roll=None,
        size=f * 0.18 / point[2] / height,
    )
    found = head_tracking.face_camera_point(face, camera, 0.18)
    assert found is not None
    np.testing.assert_allclose(found, point, atol=2e-3)
    # half the box height: the same ray at half the depth
    half = head_tracking.face_camera_point(face, camera, 0.09)
    assert half is not None
    np.testing.assert_allclose(half, found / 2, atol=1e-9)
    assert (
        head_tracking.face_camera_point(replace(face, size=0.0), camera, 0.18) is None
    )


# --- the personal space event (specs/motion/head_tracking.md "The personal space event") --


def test_entering_and_leaving_the_personal_space_are_published_once_each(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Entered nearer than `distance_m` (0.40), left only beyond it by the margin: a person
    hovering at the boundary changes nothing, and each crossing wakes a subscriber once."""
    posture = _Posture(monkeypatch)
    posture.see(1.0, distance_m=0.45)
    assert not posture.state.in_personal_space
    sets_before = len(posture.report.sets)
    posture.see(1.0, distance_m=0.38)  # in
    assert posture.state.in_personal_space
    posture.see(1.0, distance_m=0.42)  # past the boundary, within the margin: still in
    posture.see(0.5, distance_m=0.39)
    posture.see(1.0, distance_m=0.44)
    assert posture.state.in_personal_space
    posture.see(1.0, distance_m=0.46)  # beyond the margin: out
    assert not posture.state.in_personal_space
    flips = [r.in_personal_space for r in posture.report.sets[sets_before:]]
    assert flips == [True, False]


def test_the_personal_space_is_reported_with_the_retreat_switched_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = TrackingSettings(
        enabled=True,
        personal_space=PersonalSpaceSettings(enabled=False, distance_m=0.6),
    )
    posture = _Posture(monkeypatch, settings)
    posture.see(5.0, distance_m=0.5)
    assert posture.state.in_personal_space  # the zone is the settings' distance_m
    assert posture.state.offset_mm == pytest.approx(LEAN_MM, abs=0.5)  # no retreat


def test_the_personal_space_resets_with_the_person(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Out once the head hands back after the loss; and a new person is judged on their
    own distance, not the margin earned by the one before."""
    posture = _Posture(monkeypatch)
    posture.see(1.0, distance_m=0.3)
    assert posture.state.in_personal_space
    posture.nobody(fd.TRACK_LOST_S + 0.2)
    assert not posture.state.in_personal_space
    assert posture.report.sets[-1].attention == "watching"
    posture.see(1.0, distance_m=0.42)  # someone new, inside the old margin
    assert not posture.state.in_personal_space
    # a face without a distance is not reported inside
    posture.see(1.0, distance_m=None)
    assert not posture.state.in_personal_space


@pytest.mark.parametrize(
    ("space", "inside", "still_in", "out"),
    [
        # the default: an eighth of the distance, so 10 cm at 0.80 m
        (PersonalSpaceSettings(distance_m=0.8), 0.79, 0.89, 0.91),
        # a configured margin, in metres
        (PersonalSpaceSettings(distance_m=0.4, exit_margin_m=0.02), 0.39, 0.415, 0.425),
    ],
)
def test_the_exit_margin_is_a_share_of_the_distance_unless_configured(
    monkeypatch: pytest.MonkeyPatch,
    space: PersonalSpaceSettings,
    inside: float,
    still_in: float,
    out: float,
) -> None:
    posture = _Posture(
        monkeypatch, TrackingSettings(enabled=True, personal_space=space)
    )
    posture.see(0.5, distance_m=space.distance_m + 0.05)
    assert not posture.state.in_personal_space
    posture.see(0.5, distance_m=inside)
    assert posture.state.in_personal_space
    posture.see(0.5, distance_m=still_in)
    assert posture.state.in_personal_space
    posture.see(0.5, distance_m=out)
    assert not posture.state.in_personal_space


# --- the robot's own moves: out of view, not missing --------------------------------------
# (specs/motion/head_tracking.md "Whom the head follows"; the detection loop's rule,
# specs/vision/perception.md "Tracks", is test_face_detection's to pin)


def _mounted(monkeypatch: pytest.MonkeyPatch) -> _Chooser:
    """A chooser whose camera turns with the head: the sim's eye camera, seeing from
    the chooser's ``pose``."""
    return _Chooser(monkeypatch, camera=CameraModel.for_sim(SimCameraSettings()))


AWAY = 80.0  # a turn past the sim camera's 56 deg half field of view


def test_a_face_the_camera_does_not_frame_is_not_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An emotion turns the head off the person for longer than the loss time: the
    observations and ticks meanwhile count for nothing — the head stays engaged on the
    same face, no change published, the aim held — and once the camera frames their
    direction again, a real absence is counted as ever."""
    monkeypatch.setattr(fd, "TRACK_LOST_S", 2.0)
    chooser = _mounted(monkeypatch)
    chooser.see(_person(1, 0.0, NEAR))
    sets, aims = len(chooser.published), len(chooser.aims)
    chooser.pose = _turned(AWAY)  # the move turned the head away from the face
    for _ in range(30):
        chooser.see()  # 3 s of observations without it...
    for _ in range(10):
        chooser.tick()  # ...and a second of silence
    assert chooser.tracker.following == 1
    assert len(chooser.aims) == aims and len(chooser.published) == sets
    assert chooser.published[-1].attention == "engaged"
    chooser.pose = np.eye(4)  # the head back on the face
    chooser.see(_person(1, 0.0, NEAR))
    assert chooser.tracker.following == 1 and len(chooser.published) == sets
    for _ in range(19):
        chooser.see()  # 1.9 s in view without the face: a real absence
    assert chooser.tracker.following == 1
    chooser.see(after=0.2)  # 2.1 s
    assert chooser.tracker.following is None and chooser.aims[-1] is None


def test_the_camera_sweeping_over_someone_else_does_not_switch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A bigger face the turned camera sees for longer than the switch time is not
    switched to: the followed face was out of view, not missing. Back on the face's
    direction, the switch wait counts from there."""
    chooser = _mounted(monkeypatch)
    chooser.see(_person(1, 0.0, FAR))
    chooser.pose = _turned(AWAY)
    for _ in range(15):
        chooser.see(_person(2, 0.0, NEAR))  # 1.5 s of someone else, seen by the sweep
    assert chooser.tracker.following == 1
    chooser.pose = np.eye(4)
    for _ in range(9):
        chooser.see(_person(2, 0.0, NEAR))  # 0.9 s in view without face 1: held
    assert chooser.tracker.following == 1
    chooser.see(_person(2, 0.0, NEAR), after=0.2)  # 1.1 s: switched
    assert chooser.tracker.following == 2


def test_the_out_of_view_hold_is_capped(monkeypatch: pytest.MonkeyPatch) -> None:
    """``UNOBSERVABLE_MAX_S`` without a sighting, the tracks drop the person whatever the
    view, and the head lets them go."""
    monkeypatch.setattr(fd, "UNOBSERVABLE_MAX_S", 3.0)
    chooser = _mounted(monkeypatch)
    chooser.see(_person(1, 0.0, NEAR))
    chooser.pose = _turned(AWAY)
    for _ in range(29):
        chooser.see()  # 2.9 s away, out of view: no miss counted
    assert chooser.tracker.following == 1
    chooser.see(after=0.2)  # 3.1 s unseen: the net
    assert chooser.tracker.following is None and chooser.aims[-1] is None


def test_a_face_last_seen_at_the_frame_s_edge_is_lost_as_any_other(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A departing person's last sighting is near the edge, inside the frame: with the
    head still, their direction stays in view and the loss counts as ever."""
    monkeypatch.setattr(fd, "TRACK_LOST_S", 2.0)
    chooser = _mounted(monkeypatch)
    chooser.see(_person(1, 0.95, NEAR))
    for _ in range(19):
        chooser.see()  # 1.9 s
    assert chooser.tracker.following == 1
    chooser.see(after=0.2)  # 2.1 s
    assert chooser.tracker.following is None


def test_expected_pixel_is_the_inverse_of_the_world_direction() -> None:
    """A pixel's world direction, seen again from the same head, projects back onto the
    pixel — on the Lite's calibration with its distortion and on the sim's pinhole, from
    turned heads too; the direction is the ray the aim looks along; a direction behind
    the camera has no pixel; a pixel is in frame when it lies on the image."""
    from reachy_mini.media.camera_constants import ReachyMiniLiteCamSpecs
    from reachy_mini.vision.look_at import look_at_image_pose

    lite = CameraModel.for_robot(
        SimpleNamespace(
            media=SimpleNamespace(
                camera=SimpleNamespace(camera_specs=ReachyMiniLiteCamSpecs())
            )
        )  # type: ignore[arg-type]
    )
    sim = CameraModel.for_sim(SimCameraSettings())
    for camera in (lite, sim):
        width, height = camera.size
        for u, v in (
            (width / 2, height / 2),
            (width * 0.2, height * 0.3),
            (width * 0.85, height * 0.8),
        ):
            for pose in (np.eye(4), _turned(30.0), _turned(-70.0)):
                direction = world_direction(u, v, pose, camera)
                assert np.linalg.norm(direction) == pytest.approx(1.0)
                back = expected_pixel(direction, pose, camera)
                assert back == pytest.approx((u, v), abs=0.05)
    pose = _turned(20.0)
    look = look_at_image_pose(
        300.0, 200.0, sim.K, sim.D, pose, default_head_to_camera_transform()
    )
    assert world_direction(300.0, 200.0, pose, sim) == pytest.approx(
        look[:3, 0], abs=1e-9
    )
    ahead = world_direction(sim.K[0, 2], sim.K[1, 2], np.eye(4), sim)
    assert expected_pixel(ahead, _turned(90.0), sim) is None  # at the camera's side
    assert expected_pixel(-ahead, np.eye(4), sim) is None  # behind it
    assert in_frame((0.0, 0.0), sim.size) and in_frame((1279.0, 719.0), sim.size)
    assert not in_frame((-0.5, 10.0), sim.size) and not in_frame(
        (10.0, 719.5), sim.size
    )
