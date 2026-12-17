"""Functional tests for the detection loop (specs/vision/perception.md) on the fake.

The loop runs unchanged at real time, with its timing shortened: polls at 20 Hz, a
drop published after 0.15 s. A test drives a stub detector's scene over the fake's camera
feed — showing, moving and hiding faces — and observes the report (`value`) and what a
`changes()` subscriber wakes on. The fake has no detector of its own; the shipped one is
resolved by name and exercised on the stub.
"""

from __future__ import annotations

import asyncio
import itertools
import math
import threading
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from contextlib import asynccontextmanager
from dataclasses import replace
from typing import Any, cast

import numpy as np
import numpy.typing as npt
import pytest

from reachy_mini_bridge import face_detection as fd
from reachy_mini_bridge import fake_reachy_mini as fake_module
from reachy_mini_bridge.camera import CameraFeed, CameraFrame, frame_reader
from reachy_mini_bridge.errors import BridgeError
from reachy_mini_bridge.face_detection import (
    FaceDetection,
    FaceReport,
    PeopleReport,
    PersonDeparture,
    PixelFace,
    check_face_detector_factory,
    report_from_pixels,
)
from reachy_mini_bridge.fake_reachy_mini import FAKE_FRAME_HZ, FakeReachyMini
from reachy_mini_bridge.observable import Observable

POLL_S = 0.05
FRAME_S = 1.0 / FAKE_FRAME_HZ
# The fake's frame: 64 x 48.
WIDTH, HEIGHT = 64, 48


@pytest.fixture(autouse=True)
def fast_detection(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(fd, "FACE_POLL_HZ", 1.0 / POLL_S)
    monkeypatch.setattr(fd, "FACE_ABSENT_S", 0.15)


class _Loop:
    """A running detection loop on a fake, with a subscriber recording what it wakes on."""

    def __init__(self, robot: FakeReachyMini, faces: Observable[FaceReport]) -> None:
        self.robot = robot
        self.faces = faces
        self.woken: list[FaceReport] = []
        self.observed: list[FaceReport] = []
        self.cleared = 0  # clearings of the tracks the observer heard

    def hear(self, report: FaceReport | None, people: PeopleReport) -> None:
        if report is None:
            self.cleared += 1
        else:
            self.observed.append(report)


def _counts(reports: list[FaceReport]) -> list[int]:
    return [len(r.faces) for r in reports]


def _run[T](coro: Callable[[], Awaitable[T]]) -> T:
    async def main() -> T:
        return await coro()

    return asyncio.run(main())


# --- the report and the debounce, driven through a stub detector's scene -----------------
#
# The detector runs once per frame, so the scene's changes reach the loop at the fake's
# frame rate. These tests raise it to 40 fps (a frame every 25 ms) so the 0.15 s absence
# window spans several frames and a shorter gap still shows in `value`.

FAST_FRAME_HZ = 40.0


@pytest.fixture
def fast_frames(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(fake_module, "FAKE_FRAME_HZ", FAST_FRAME_HZ)


def test_the_loop_publishes_active_then_a_face_appearing_once(
    fast_frames: None,
) -> None:
    scene = _Scene()

    async def run() -> tuple[list[FaceReport], FaceReport]:
        async with _running_custom(scene) as loop:
            await _wait_for(lambda: loop.faces.value.active)
            await _heard(loop)
            scene.show(0.2, 0.1)
            # The face reaches the value first, then the subscriber: `_heard` alone
            # would return at once on the wake it already had for the empty report.
            await _wait_for(lambda: bool(loop.faces.value.faces))
            await _heard(loop)  # woken on the face's appearance
            await asyncio.sleep(0.1)  # and on nothing else after it
            return list(loop.woken), loop.faces.value

    woken, value = _run(run)
    assert [(r.active, len(r.faces)) for r in woken] == [(True, 0), (True, 1)]
    assert value.faces[0].x == pytest.approx(0.2, abs=0.02)
    assert value.faces[0].y == pytest.approx(0.1, abs=0.03)
    assert value.source == "custom"


def test_a_run_never_detects_on_a_frame_from_before_it_started() -> None:
    """specs/vision/perception.md "Tracks": the feed's newest frame when detection
    switches on may show a scene that is gone (a person who just left), and a track
    seeded on it would draw the head there. The run's first observation is a frame that
    arrived after it started."""
    scene = _Scene()
    scene.show(0.0, 0.0)

    async def run() -> tuple[int, int]:
        async with _running_custom(scene, start=False) as loop:
            await _wait_for(lambda: loop.feed.latest() is not None)
            cached = loop.feed.latest()
            assert cached is not None
            await loop.detection.start()
            await _wait_for(lambda: bool(loop.observed))
            first = loop.observed[0].frame
            assert first is not None
            return cached.frame_id, first.frame_id

    cached_id, first_id = _run(run)
    assert first_id > cached_id


@pytest.mark.realtime
def test_a_gap_shorter_than_the_absence_window_wakes_nobody(fast_frames: None) -> None:
    scene = _Scene()

    async def run() -> tuple[list[int], list[int]]:
        async with _running_custom(scene) as loop:
            scene.show()
            await _wait_for(lambda: bool(loop.faces.value.faces))
            await _heard(loop)
            loop.woken.clear()
            scene.hide()
            await asyncio.sleep(0.08)  # < 0.15 s, > two frames at 40 fps
            read_meanwhile = len(loop.faces.value.faces)
            scene.show()
            await asyncio.sleep(0.3)
            return [read_meanwhile], _counts(loop.woken)

    read_meanwhile, woken = _run(run)
    assert read_meanwhile == [0]  # `value` did read empty during the gap
    assert woken == []


def test_a_face_gone_past_the_window_wakes_once_with_an_empty_report(
    fast_frames: None,
) -> None:
    scene = _Scene()

    async def run() -> list[FaceReport]:
        async with _running_custom(scene) as loop:
            scene.show()
            await _wait_for(lambda: bool(loop.faces.value.faces))
            await _heard(loop)
            loop.woken.clear()
            scene.hide()
            await asyncio.sleep(0.5)
            return list(loop.woken)

    woken = _run(run)
    assert [(r.active, r.faces) for r in woken] == [(True, ())]


def test_a_moving_face_updates_the_value_without_waking(fast_frames: None) -> None:
    scene = _Scene()

    async def run() -> tuple[float, list[int]]:
        async with _running_custom(scene) as loop:
            scene.show(0.0, 0.0)
            await _wait_for(lambda: bool(loop.faces.value.faces))
            await _heard(loop)
            loop.woken.clear()
            scene.show(0.5, 0.0)
            await _wait_for(lambda: loop.faces.value.faces[0].x > 0.4)
            return loop.faces.value.faces[0].x, _counts(loop.woken)

    x, woken = _run(run)
    assert x == pytest.approx(0.5, abs=0.02)
    assert woken == []


def test_stop_publishes_the_inactive_report(fast_frames: None) -> None:
    scene = _Scene()

    async def run() -> tuple[FaceReport, list[FaceReport]]:
        async with _running_custom(scene) as loop:
            scene.show()
            await _wait_for(lambda: bool(loop.faces.value.faces))
        await asyncio.sleep(0)
        return loop.faces.value, loop.woken

    value, woken = _run(run)
    assert value == FaceReport.inactive("custom")
    assert woken[-1] == FaceReport.inactive("custom")


@pytest.mark.realtime
def test_on_observation_sees_every_observation(fast_frames: None) -> None:
    scene = _Scene()

    async def run() -> tuple[int, int]:
        async with _running_custom(scene) as loop:
            await _wait_for(lambda: loop.faces.value.active)
            scene.show()
            await asyncio.sleep(0.05)
            loop.observed.clear()
            await asyncio.sleep(0.5)
            return len(loop.observed), sum(1 for r in loop.observed if r.faces)

    observations, with_face = _run(run)
    assert observations >= 6  # ~10 a second: one per poll at 20 Hz, once per new frame
    assert with_face == observations


# --- custom detectors: the contract and its check ----------------------------------------


class _StubDetector:
    """A detector returning whatever its scene holds; counts and times its calls."""

    def __init__(self, scene: _Scene) -> None:
        self._scene = scene

    def detect(
        self, frame_bgr: npt.NDArray[np.uint8], ts: float
    ) -> Sequence[PixelFace]:
        scene = self._scene
        scene.calls.append((ts, frame_bgr.shape))
        if scene.raises:
            raise RuntimeError("model crashed")
        if scene.delay_s:
            time.sleep(scene.delay_s)
        return list(scene.faces)


class _Scene:
    def __init__(self, faces: Sequence[PixelFace] = ()) -> None:
        self.faces = list(faces)
        self.calls: list[tuple[float, tuple[int, ...]]] = []
        self.raises = False
        self.delay_s = 0.0
        self.built_on: list[int] = []  # the thread each detector was built on

    def factory(self) -> _StubDetector:
        self.built_on.append(threading.get_ident())
        return _StubDetector(self)

    def show(self, x: float = 0.0, y: float = 0.0) -> None:
        """One face whose nose sits at the normalised (x, y) of the fake's frame."""
        u = (x + 1.0) / 2.0 * (WIDTH - 1)
        v = (y + 1.0) / 2.0 * (HEIGHT - 1)
        self.faces[:] = [_face(u, v, 10.0, 16.0)]

    def hide(self) -> None:
        self.faces.clear()


def _face(
    cx: float, cy: float, w: float = 8.0, h: float = 12.0, *, nose: bool = True
) -> PixelFace:
    """A pixel face centred at (cx, cy), its nose there too unless ``nose`` is False."""
    return PixelFace(
        bbox=(cx - w / 2, cy - h / 2, w, h), nose=(cx, cy) if nose else None
    )


def test_the_factory_check_refuses_only_what_is_not_callable() -> None:
    """Registration checks the callable alone and builds nothing; a factory that raises,
    or returns something without `detect`, fails the loop's start instead
    (specs/vision/perception.md "Building the detector")."""
    with pytest.raises(ValueError, match="zero-argument callable.*got int"):
        check_face_detector_factory(42)

    def boom() -> _StubDetector:
        raise RuntimeError("no model file")

    check_face_detector_factory(boom)
    check_face_detector_factory(object)
    # A class and a lambda are both zero-argument factories.
    scene = _Scene()
    check_face_detector_factory(scene.factory)
    check_face_detector_factory(lambda: _StubDetector(scene))

    class Bare:
        def detect(self, frame_bgr: object, ts: float) -> list[PixelFace]:
            return []

    check_face_detector_factory(Bare)


def test_a_factory_result_without_detect_fails_the_start_and_is_released() -> None:
    closed: list[object] = []

    class NoDetect:
        def close(self) -> None:
            closed.append(self)

    async def run() -> tuple[bool, FaceReport, int]:
        robot = FakeReachyMini()
        faces: Observable[FaceReport] = Observable(FaceReport.inactive("custom"))
        feed = CameraFeed(frame_reader(robot), None)
        no_detect: Any = NoDetect
        detection = FaceDetection(
            detector="custom", faces=faces, feed=feed, detector_factory=no_detect
        )
        with pytest.raises(ValueError, match="NoDetect has no callable `detect"):
            await detection.start()
        return detection.running, faces.value, len(closed)

    running, value, released = _run(run)
    assert running is False
    assert value == FaceReport.inactive("custom")
    assert released == 1  # what the factory built was let go through its close()


def _frame(ts: float = 4.5, pose: npt.NDArray[np.float64] | None = None) -> CameraFrame:
    return CameraFrame(
        7, ts, np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8), head_pose=pose
    )


def test_report_from_pixels_normalises_into_the_trackers_coordinates() -> None:
    size = (WIDTH, HEIGHT)
    centre = report_from_pixels(
        [_face((WIDTH - 1) / 2, (HEIGHT - 1) / 2, h=24.0)], size, _frame(), [1]
    )
    assert centre.faces[0].x == pytest.approx(0.0)
    assert centre.faces[0].y == pytest.approx(0.0)
    assert centre.faces[0].size == pytest.approx(0.5)  # 24 of 48 rows
    assert centre.faces[0].roll is None
    corner = report_from_pixels([_face(WIDTH - 1, HEIGHT - 1)], size, _frame(), [1])
    assert (corner.faces[0].x, corner.faces[0].y) == (1.0, 1.0)
    # Without a nose the bbox centre is the point; the eyes give the roll.
    eyed = PixelFace(bbox=(0.0, 0.0, WIDTH - 1, HEIGHT - 1), eyes=((10, 10), (20, 20)))
    report = report_from_pixels([eyed], size, _frame(), [1])
    assert (report.faces[0].x, report.faces[0].y) == (0.0, 0.0)
    assert report.faces[0].roll == pytest.approx(math.pi / 4)
    assert (report.faces[0].pitch, report.faces[0].yaw) == (None, None)


def test_report_from_pixels_orders_by_track_id_and_carries_the_frame() -> None:
    """specs/vision/perception.md "The face report": the faces in track_id order,
    whatever order the detector returned them in, each with its id and pixel box; the
    report holds the frame itself (its id delegating to it), its time and pose."""
    pose = np.eye(4)
    pose[0, 3] = 0.42
    frame = _frame(ts=4.5, pose=pose)
    faces = [_face(10, 10), _face(50, 40), _face(30, 20)]
    report = report_from_pixels(faces, (WIDTH, HEIGHT), frame, [7, 3, 5])
    assert [f.track_id for f in report.faces] == [3, 5, 7]
    assert [f.bbox for f in report.faces] == [
        faces[1].bbox,
        faces[2].bbox,
        faces[0].bbox,
    ]
    assert report.faces[0].x == pytest.approx(50 / 63 * 2 - 1)
    assert (report.ts, report.source, report.active) == (4.5, "custom", True)
    assert report.head_pose is not None and report.head_pose[0, 3] == 0.42
    assert report.frame is frame and report.frame_id == frame.frame_id == 7
    nobody = report_from_pixels([], (WIDTH, HEIGHT), _frame(), [])
    assert nobody.faces == () and nobody.active is True
    # equality is on what was seen, not on the frame the report references
    again = report_from_pixels(faces, (WIDTH, HEIGHT), _frame(ts=4.5), [7, 3, 5])
    assert again == report
    assert FaceReport.inactive("custom").frame_id == 0


def test_a_fitted_orientation_is_preferred_over_the_eye_line() -> None:
    fitted = PixelFace(
        bbox=(0.0, 0.0, 20.0, 20.0),
        eyes=((5, 5), (15, 15)),  # an eye line of 45 degrees...
        orientation=(0.1, -0.2, 0.3),  # ...but the detector fitted the head
    )
    face = report_from_pixels([fitted], (WIDTH, HEIGHT), _frame(), [1]).faces[0]
    assert (face.roll, face.pitch, face.yaw) == (0.1, -0.2, 0.3)


# --- tracks (specs/vision/perception.md "Tracks": no smoothing, no face singled out) ------


def _counter() -> Callable[[], int]:
    return itertools.count(1).__next__


def test_a_moving_face_keeps_its_track_id() -> None:
    tracks = fd._FaceTracks(_counter())
    size = (WIDTH, HEIGHT)
    ids = [tracks.update([_face(10 + 3 * i, 24)], size) for i in range(10)]
    assert ids == [[1]] * 10


def test_two_faces_crossing_in_small_steps_keep_their_ids() -> None:
    """Two faces swapping sides a few pixels a frame never trade ids: each continues the
    track nearest to it, pairs taken nearest first."""
    tracks = fd._FaceTracks(_counter())
    size = (WIDTH, HEIGHT)
    left, right = 16.0, 48.0
    first = tracks.update([_face(left, 20), _face(right, 28)], size)
    assert first == [1, 2]
    for step in range(1, 9):
        a = left + 4 * step  # the first face walks right...
        b = right - 4 * step  # ...the second left, a little lower
        # the detector returns them in an arbitrary order
        ids = tracks.update([_face(b, 28), _face(a, 20)], size)
        assert ids == [2, 1], (step, ids)


def test_a_gap_within_the_miss_window_keeps_the_id_and_a_longer_one_does_not() -> None:
    size = (WIDTH, HEIGHT)
    tracks = fd._FaceTracks(_counter(), min_misses=3, lost_s=0.35)
    assert tracks.update([_face(30, 24)], size, ts=0.1) == [1]
    for i in range(3):  # missing 0.3 s in view: within the window
        assert tracks.update([], size, ts=0.2 + 0.1 * i) == []
    assert tracks.update([_face(32, 22)], size, ts=0.5) == [1]  # back within it
    for i in range(4):  # missing 0.4 s: past it
        tracks.update([], size, ts=0.6 + 0.1 * i)
    assert tracks.update([_face(32, 22)], size, ts=1.0) == [
        2
    ]  # a new id, 1 never reused


def test_the_miss_window_is_a_time_with_a_floor_of_misses() -> None:
    """The window lasts its time whatever the frame rate — at 30 observations a second
    as at 10 — and at a slow rate the floor of misses holds it past its time: one late
    look is not evidence enough."""
    size = (WIDTH, HEIGHT)
    for rate in (10.0, 30.0):
        tracks = fd._FaceTracks(_counter(), min_misses=3, lost_s=1.0)
        tracks.update([_face(30, 24)], size, ts=1.0)
        n = round(rate * 0.9)  # 0.9 s of misses
        for i in range(1, n + 1):
            tracks.update([], size, ts=1.0 + i / rate)
        assert tracks.ids() == frozenset({1}), rate
        for i in range(n + 1, round(rate * 1.1) + 1):  # past 1.0 s
            tracks.update([], size, ts=1.0 + i / rate)
        assert tracks.ids() == frozenset(), rate
    slow = fd._FaceTracks(_counter(), min_misses=3, lost_s=1.0)
    slow.update([_face(30, 24)], size, ts=1.0)
    slow.update([], size, ts=2.5)  # one miss, 1.5 s missing
    slow.update([], size, ts=4.0)  # two
    assert slow.ids() == frozenset({1})
    slow.update([], size, ts=5.5)  # the third: dropped
    assert slow.ids() == frozenset()


def test_a_jump_beyond_the_gate_opens_a_new_track() -> None:
    tracks = fd._FaceTracks(_counter())
    size = (WIDTH, HEIGHT)
    assert tracks.update([_face(8, 24)], size) == [1]
    # a 52 px jump of a 12 px face: more than TRACK_MAX_JUMP_FACES of it — someone else
    assert tracks.update([_face(60, 24)], size) == [2]
    # the first track is still alive within its miss window
    assert tracks.update([_face(8, 24), _face(60, 24)], size) == [1, 2]


def test_a_lone_face_a_few_sizes_away_does_not_continue_a_vanished_track() -> None:
    """The two-portrait scene on a runner: the followed face gone, the other alone in
    view 2.5 face sizes away must not inherit its id — the head would swing onto it."""
    tracks = fd._FaceTracks(_counter())
    size = (WIDTH, HEIGHT)
    clock = itertools.count(1)

    def at() -> float:
        return next(clock) * 0.1

    assert tracks.update([_face(20, 24), _face(50, 24)], size, ts=at()) == [1, 2]
    for _ in range(3):  # the other flickers out
        assert tracks.update([_face(20, 24)], size, ts=at()) == [1]
    assert tracks.update([_face(50, 24)], size, ts=at()) == [2]  # its own track, not 1
    for _ in range(round(fd.TRACK_LOST_S / 0.1) + 1):
        tracks.update([_face(20, 24)], size, ts=at())  # long enough to drop track 2
    # 30 px = 2.5 sizes: a new id
    assert tracks.update([_face(50, 24)], size, ts=at()) == [3]


def test_the_jump_gate_scales_with_the_face() -> None:
    """The gate is in the face's own size: a near, large face may move farther between
    two observations than a far, small one, and the smaller of the two sizes counts."""
    tracks = fd._FaceTracks(_counter())
    size = (WIDTH, HEIGHT)
    big, small = _face(20, 24, w=32, h=48), _face(56, 4, w=8, h=12)
    assert tracks.update([big, small], size) == [1, 2]
    moved = tracks.update([_face(60, 24, w=32, h=48), _face(16, 4, w=8, h=12)], size)
    assert moved == [1, 3]  # 40 px: within 1.5 × 48 for the big face, not 1.5 × 12
    # a small face 30 px from the big track's last place: within 1.5 × 48 but not
    # 1.5 × 12 — held to its own size, it opens a track rather than taking the big one
    assert tracks.update([_face(30, 24, w=8, h=12)], size) == [4]


def test_a_departed_faces_track_never_takes_a_face_its_own_track_continues() -> None:
    """The ghost at the image centre (measured on the viewer sim, 2026-10-16): the
    followed face leaves the centre, another appears to the side, and the head turning
    onto it slides it toward the centre — nearer the departed face's track than its own,
    and within the gate of both. Fresh tracks pair first: it keeps its id."""
    tracks = fd._FaceTracks(_counter())
    size = (WIDTH, HEIGHT)
    assert tracks.update([_face(32, 24)], size) == [1]  # followed, centred
    assert tracks.update([_face(6, 24)], size) == [2]  # gone; another to the side
    # 15 px from its own track (1.25 sizes), 11 px from the departed one's
    assert tracks.update([_face(21, 24)], size) == [2]
    assert tracks.update([_face(30, 24)], size) == [2]  # centred now, still itself


def test_a_face_back_from_a_miss_takes_its_own_track_beside_a_fresh_one() -> None:
    """Fresh first never steals a returning face: a fresh track is taken by its own,
    nearer face, and the returning face finds its own track, stale but within reach."""
    tracks = fd._FaceTracks(_counter())
    size = (WIDTH, HEIGHT)
    assert tracks.update([_face(12, 24), _face(40, 24)], size) == [1, 2]
    assert tracks.update([_face(40, 24)], size) == [2]  # the first one missed once
    assert tracks.update([_face(14, 24), _face(40, 24)], size) == [1, 2]


# --- tracks anchored in the world (specs/vision/perception.md "Tracks") ---------------


class _Shift:
    """A scripted geometry: the world is the image at shift 0, and the head's turn
    shows every direction ``shift`` pixels further right."""

    def __init__(self) -> None:
        self.shift = 0.0

    def direction(
        self, u: float, v: float, size: tuple[int, int], ts: float, head_pose: Any
    ) -> npt.NDArray[np.float64]:
        return np.array([u - self.shift, v])

    def pixel(
        self, direction: Any, size: tuple[int, int], ts: float, head_pose: Any
    ) -> tuple[float, float]:
        return (float(direction[0] + self.shift), float(direction[1]))


def test_a_face_continues_its_track_where_the_head_moved_it() -> None:
    """The head turned between two observations: the face is matched where the turn
    put it — 2.5 of its sizes from its last centre, beyond the gate measured there."""
    geometry = _Shift()
    tracks = fd._FaceTracks(_counter(), geometry=geometry)  # type: ignore[arg-type]
    size = (WIDTH, HEIGHT)
    assert tracks.update([_face(20, 24)], size, ts=1.0) == [1]
    geometry.shift = 30.0
    assert tracks.update([_face(50, 24)], size, ts=1.1) == [1]
    geometry.shift = 0.0
    assert tracks.update([_face(20, 24)], size, ts=1.2) == [1]
    # without a geometry the same jump is someone else
    plain = fd._FaceTracks(_counter())
    assert plain.update([_face(20, 24)], size) == [1]
    assert plain.update([_face(50, 24)], size) == [2]


def test_a_track_the_camera_does_not_frame_keeps_its_misses() -> None:
    """Expected off the frame, a track is out of view: the observations without it are
    no misses, however many; back in view, the miss window runs as ever."""
    geometry = _Shift()
    tracks = fd._FaceTracks(_counter(), min_misses=3, lost_s=0.35, geometry=geometry)  # type: ignore[arg-type]
    size = (WIDTH, HEIGHT)
    assert tracks.update([_face(20, 24)], size, ts=1.0) == [1]
    geometry.shift = 100.0  # expected at 120 px: off the 64 px frame
    for i in range(10):
        assert tracks.update([], size, ts=1.1 + 0.1 * i) == []
    geometry.shift = 0.0
    assert tracks.update([_face(20, 24)], size, ts=2.2) == [1]
    for i in range(4):  # missing 0.4 s in view: past the window
        tracks.update([], size, ts=2.3 + 0.1 * i)
    assert tracks.update([_face(20, 24)], size, ts=2.8) == [2]


def test_a_track_unseen_past_the_net_is_dropped_whatever_the_view(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(fd, "UNOBSERVABLE_MAX_S", 2.0)
    geometry = _Shift()
    tracks = fd._FaceTracks(_counter(), geometry=geometry)  # type: ignore[arg-type]
    size = (WIDTH, HEIGHT)
    assert tracks.update([_face(20, 24)], size, ts=1.0) == [1]
    geometry.shift = 100.0
    tracks.update([], size, ts=2.9)  # 1.9 s unseen, out of view: kept
    geometry.shift = 0.0
    assert tracks.update([_face(20, 24)], size, ts=2.95) == [1]
    geometry.shift = 100.0
    tracks.update([], size, ts=5.0)  # 2.05 s unseen: the net
    geometry.shift = 0.0
    assert tracks.update([_face(20, 24)], size, ts=5.1) == [2]


def test_a_face_that_may_not_open_a_track_only_continues_one() -> None:
    """The range's exit margin (specs/vision/perception.md "The range"): a face told
    not to open a track gets none on its own, and continues the track of someone
    already there."""
    tracks = fd._FaceTracks(_counter())
    size = (WIDTH, HEIGHT)
    assert tracks.update([_face(20, 24)], size, opens=[False]) == []
    assert tracks.unplaced == {0}
    assert tracks.ids() == frozenset()
    assert tracks.update([_face(20, 24)], size, opens=[True]) == [1]
    # in the margin now: still track 1; a stranger there beside them gets nothing
    ids = tracks.update([_face(50, 24), _face(21, 24)], size, opens=[False, False])
    assert ids == [1]
    assert tracks.unplaced == {0}
    assert tracks.update([_face(21, 24)], size) == [1]
    assert tracks.unplaced == frozenset()


# --- the runner over the camera feed ------------------------------------------------------


class _CustomLoop(_Loop):
    def __init__(
        self,
        robot: FakeReachyMini,
        faces: Observable[FaceReport],
        feed: CameraFeed,
        scene: _Scene,
        detection: FaceDetection,
    ) -> None:
        super().__init__(robot, faces)
        self.feed = feed
        self.scene = scene
        self.detection = detection
        self.people: Observable[PeopleReport] = Observable(PeopleReport.inactive())
        self.people_woken: list[PeopleReport] = []


POSE = np.eye(4)
POSE[1, 3] = 0.25


@asynccontextmanager
async def _running_custom(
    scene: _Scene,
    *,
    start: bool = True,
    target_fps: float | None = None,
    factory: Callable[[], fd.FaceDetector] | None = None,
) -> AsyncIterator[_CustomLoop]:
    robot = FakeReachyMini()
    feed = CameraFeed(frame_reader(robot), lambda _t: POSE.copy())
    faces: Observable[FaceReport] = Observable(FaceReport.inactive("custom"))
    people: Observable[PeopleReport] = Observable(PeopleReport.inactive(), history=64)
    detection = FaceDetection(
        detector="custom",
        faces=faces,
        people=people,
        on_observation=None,
        feed=feed,
        detector_factory=scene.factory if factory is None else factory,
        target_fps=target_fps,
    )
    loop = _CustomLoop(robot, faces, feed, scene, detection)
    loop.people = people
    detection._on_observation = loop.hear

    async def subscribe() -> None:
        async for report in faces.changes():
            loop.woken.append(report)

    async def subscribe_people() -> None:
        async for report in people.changes(every=True):
            loop.people_woken.append(report)

    subscriber = asyncio.create_task(subscribe())
    people_subscriber = asyncio.create_task(subscribe_people())
    await asyncio.sleep(0)
    await feed.start()
    if start:
        await detection.start()
    try:
        yield loop
    finally:
        await detection.stop()
        await feed.stop()
        await asyncio.sleep(0)
        subscriber.cancel()
        people_subscriber.cancel()


async def _heard(loop: _Loop) -> None:
    """Until the subscriber has been woken on the value now published: a `set` reaches
    the value at once and the subscriber a loop step later, so a test that clears the
    wakes as soon as the value reads right would clear before the wake it means to drop."""

    def heard() -> bool:
        now = loop.faces.value
        return bool(loop.woken) and (loop.woken[-1].active, loop.woken[-1].faces) == (
            now.active,
            now.faces,
        )

    await _wait_for(heard)


async def _wait_for(predicate: Callable[[], bool], timeout: float = 2.0) -> None:
    deadline = time.perf_counter() + timeout
    while not predicate():
        if time.perf_counter() > deadline:
            raise AssertionError("condition not met in time")
        await asyncio.sleep(0.01)


def test_the_custom_source_reports_the_detectors_faces_on_the_frame() -> None:
    scene = _Scene([_face(10, 10, 6, 6), _face(47.25, 23.5, 10, 24)])

    async def run() -> tuple[FaceReport, CameraFrame | None, list[str]]:
        async with _running_custom(scene) as loop:
            await _wait_for(lambda: bool(loop.faces.value.faces))
            report = loop.faces.value
            frame = loop.feed.latest()
            return report, frame, [c[0] for c in loop.robot.commands]

    report, frame, commands = _run(run)
    assert report.source == "custom" and report.active is True
    assert len(report.faces) == 2
    assert [f.track_id for f in report.faces] == [1, 2]  # new tracks, in detector order
    big = report.faces[1]
    assert big.x == pytest.approx(0.5) and big.y == pytest.approx(0.0)
    assert big.size == pytest.approx(0.5)
    assert big.bbox == scene.faces[1].bbox
    # the report carries the frame its faces were found in
    assert report.frame is not None and report.frame_id == report.frame.frame_id
    # The report's time and pose are its frame's — the pose the frame was taken from.
    assert frame is not None and report.ts <= frame.ts
    assert report.head_pose is not None
    assert report.head_pose[1, 3] == 0.25
    assert scene.calls[0][1] == (HEIGHT, WIDTH, 3)
    assert (
        commands == []
    )  # nothing is sent to the robot: the daemon's tracking is untouched


def test_a_slow_detector_skips_frames_and_never_queues_them() -> None:
    scene = _Scene([_face(30, 24)])
    scene.delay_s = 0.25  # past two frame periods

    async def run() -> tuple[int, int, float]:
        async with _running_custom(scene) as loop:
            await _wait_for(lambda: len(scene.calls) >= 4, timeout=5.0)
            calls = len(scene.calls)
            frames = loop.feed.published_count
            frame_ts = [ts for ts, _ in scene.calls]
            gaps = [b - a for a, b in itertools.pairwise(frame_ts)]
            return calls, frames, min(gaps)

    calls, frames, min_gap = _run(run)
    # at least two frames published per call after the first: the ones in between dropped
    assert frames >= 2 * (calls - 1) + 1
    # Each call saw a frame at least two periods newer. A frame's time is stamped when
    # its read returns, a few ms past the fake's exact period, so two frames two periods
    # apart read within half a period of it; a queued frame would be one period on.
    assert min_gap >= 1.5 * FRAME_S


def test_a_detector_raising_on_every_frame_reads_inactive_then_recovers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(fd, "FACE_SOURCE_DOWN_S", 0.3)
    scene = _Scene([_face(30, 24)])

    async def run() -> tuple[FaceReport, int, bool, list[bool]]:
        async with _running_custom(scene) as loop:
            await _wait_for(
                lambda: bool(loop.people.value.people)
            )  # a person, confirmed
            await _heard(loop)
            loop.woken.clear()
            scene.raises = True
            await asyncio.sleep(0.6)
            down = loop.faces.value
            cleared = loop.cleared
            scene.raises = False
            await _wait_for(lambda: loop.faces.value.active)
            await _heard(loop)
            return (
                down,
                cleared,
                loop.faces.value.active,
                [r.active for r in loop.woken],
            )

    down, cleared, up, woken = _run(run)
    assert down == FaceReport.inactive("custom")  # no stale face survives the outage
    assert cleared == 1  # the observer heard its person leave (the tracker's loss)
    assert up is True
    assert woken == [False, True]


def test_restart_swaps_the_detector_between_polls() -> None:
    first = _Scene([_face(8, 24)])
    second = _Scene([_face(56, 24)])

    async def run() -> tuple[float, float, int]:
        async with _running_custom(first) as loop:
            await _wait_for(lambda: bool(loop.faces.value.faces))
            before = loop.faces.value.faces[0].x
            loop.detection.restart(second.factory)
            await _wait_for(lambda: loop.faces.value.faces[0].x > 0)
            calls_after = len(first.calls)
            await asyncio.sleep(3 * FRAME_S)
            return before, loop.faces.value.faces[0].x, len(first.calls) - calls_after

    before, after, stale_calls = _run(run)
    assert before < -0.7 and after > 0.7
    assert stale_calls == 0  # the old detector is never called again


def test_start_refuses_what_it_cannot_run() -> None:
    """No detector named, `custom` with none registered, no feed, an unknown name: each
    a ValueError, and nothing started."""
    scene = _Scene()

    async def run() -> None:
        robot = FakeReachyMini()
        faces: Observable[FaceReport] = Observable(FaceReport.inactive(None))
        feed = CameraFeed(frame_reader(robot), None)
        with pytest.raises(ValueError, match="no face detector is configured"):
            await FaceDetection(detector=None, faces=faces, feed=feed).start()
        with pytest.raises(ValueError, match="no face detector is registered"):
            await FaceDetection(detector="custom", faces=faces, feed=feed).start()
        with pytest.raises(ValueError, match="needs the camera feed"):
            await FaceDetection(
                detector="custom", faces=faces, detector_factory=scene.factory
            ).start()
        with pytest.raises(ValueError, match="unknown face detector 'daemon'"):
            await FaceDetection(detector="daemon", faces=faces, feed=feed).start()
        assert robot.commands == [] and scene.built_on == []
        assert faces.value == FaceReport.inactive(None)

    _run(run)


def test_the_detector_is_built_on_a_worker_thread_before_the_loop_runs() -> None:
    scene = _Scene([_face(30, 24)])
    running_when_built: list[bool] = []

    async def run() -> tuple[list[int], int]:
        async with _running_custom(scene, start=False) as loop:
            detection = loop.detection
            factory = scene.factory

            def watching_factory() -> _StubDetector:
                running_when_built.append(detection.running)
                return factory()

            detection.restart(watching_factory)
            await detection.start()
            assert detection.running
            await _wait_for(lambda: bool(loop.faces.value.faces))
            return list(scene.built_on), threading.get_ident()

    built_on, main_thread = _run(run)
    assert len(built_on) == 1 and built_on[0] != main_thread
    assert running_when_built == [False]


def test_a_factory_that_raises_fails_the_start_and_starts_nothing() -> None:
    def broken() -> _StubDetector:
        raise OSError("no network: the model could not be downloaded")

    async def run() -> tuple[bool, FaceReport, int]:
        robot = FakeReachyMini()
        faces: Observable[FaceReport] = Observable(FaceReport.inactive("custom"))
        feed = CameraFeed(frame_reader(robot), None)
        detection = FaceDetection(
            detector="custom", faces=faces, feed=feed, detector_factory=broken
        )
        with pytest.raises(BridgeError, match="could not be built.*no network") as info:
            await detection.start()
        assert isinstance(info.value.__cause__, OSError)
        await asyncio.sleep(0.05)
        running = detection.running
        await detection.stop()  # a no-op on a loop that never started
        return running, faces.value, len(robot.commands)

    running, value, commands = _run(run)
    assert running is False
    assert value == FaceReport.inactive("custom")
    assert commands == 0


def test_the_shipped_detector_is_resolved_by_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`yunet` builds the shipped detector through its factory (substituted here: the
    real one loads upstream's model) and labels its reports."""
    scene = _Scene([_face(30, 24)])

    def shipped(
        width: int | None = None, score_threshold: float | None = None
    ) -> _StubDetector:
        return scene.factory()

    monkeypatch.setattr(fd, "_yunet_factory", shipped)

    async def run() -> FaceReport:
        robot = FakeReachyMini()
        feed = CameraFeed(frame_reader(robot), None)
        faces: Observable[FaceReport] = Observable(FaceReport.inactive("yunet"))
        detection = FaceDetection(detector="yunet", faces=faces, feed=feed)
        await feed.start()
        await detection.start()
        try:
            await _wait_for(lambda: bool(faces.value.faces))
            return faces.value
        finally:
            await detection.stop()
            await feed.stop()

    report = _run(run)
    assert report.source == "yunet" and report.active
    assert len(report.faces) == 1 and scene.built_on
    assert report.faces[0].size == pytest.approx(12 / 48)


# --- the cost knobs and the detector's release (specs/vision/perception.md "The detection
# loop") -------------------------------------------------------------------------------------


@pytest.mark.realtime  # counts detections a second at the fake's 40 fps
def test_target_fps_caps_the_detector_below_the_frame_rate(fast_frames: None) -> None:
    """At 40 fps from the fake, a 2.0 ceiling runs the detector about twice a second —
    the loop skips the frames, so it holds for any detector."""
    scene = _Scene([_face(30, 24)])

    async def run(target_fps: float | None) -> int:
        async with _running_custom(scene, target_fps=target_fps) as loop:
            await _wait_for(lambda: bool(loop.faces.value.faces))
            scene.calls.clear()
            await asyncio.sleep(2.0)
            return len(scene.calls)

    capped = _run(lambda: run(2.0))
    uncapped = _run(lambda: run(None))
    assert 3 <= capped <= 5, capped
    assert uncapped >= 20, uncapped  # once per new frame without a ceiling


def test_a_slow_ceiling_is_not_read_as_a_detector_down(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(fd, "FACE_SOURCE_DOWN_S", 0.3)
    scene = _Scene([_face(30, 24)])

    async def run() -> list[bool]:
        async with _running_custom(scene, target_fps=0.5) as loop:
            await _wait_for(lambda: bool(loop.faces.value.faces))
            await asyncio.sleep(1.0)  # past FACE_SOURCE_DOWN_S, frames arriving
            return [r.active for r in loop.woken]

    assert False not in _run(run)


class _ClosingDetector(_StubDetector):
    """A stub with a ``close()``; ``hold`` blocks ``detect`` until set."""

    def __init__(self, scene: _Scene, closed: list[str], name: str) -> None:
        super().__init__(scene)
        self._closed = closed
        self._name = name
        self.hold: threading.Event | None = None
        self.raises_on_close = False
        self.in_detect = threading.Event()

    def detect(
        self, frame_bgr: npt.NDArray[np.uint8], ts: float
    ) -> Sequence[PixelFace]:
        self.in_detect.set()
        if self.hold is not None:
            self.hold.wait(5.0)
        return super().detect(frame_bgr, ts)

    def close(self) -> None:
        self._closed.append(self._name)
        if self.raises_on_close:
            raise RuntimeError("the session was already gone")


def test_close_is_called_at_stop_and_when_a_factory_swap_replaces_the_detector() -> (
    None
):
    scene = _Scene([_face(30, 24)])
    closed: list[str] = []
    names = itertools.count(1)

    def factory() -> _ClosingDetector:
        return _ClosingDetector(scene, closed, f"detector {next(names)}")

    async def run() -> list[str]:
        async with _running_custom(scene, factory=factory) as loop:
            await _wait_for(lambda: bool(loop.faces.value.faces))
            loop.detection.restart(factory)
            await _wait_for(lambda: closed == ["detector 1"])
            scene.calls.clear()
            await _wait_for(lambda: bool(scene.calls))  # the new one runs
        return closed

    assert _run(run) == ["detector 1", "detector 2"]


def test_a_stop_during_detect_closes_once_the_call_has_returned() -> None:
    """detect runs on in its thread when the loop is cancelled; close waits for it, so a
    stateful detector is never closed under a running call — and the loop restarts."""
    scene = _Scene([_face(30, 24)])
    closed: list[str] = []
    detectors: list[_ClosingDetector] = []

    def factory() -> _ClosingDetector:
        detector = _ClosingDetector(scene, closed, "held")
        detectors.append(detector)
        return detector

    async def run() -> tuple[list[str], list[str], bool]:
        async with _running_custom(scene, factory=factory) as loop:
            await _wait_for(lambda: bool(loop.faces.value.faces))
            held = threading.Event()
            detectors[0].hold = held
            detectors[0].in_detect.clear()
            await asyncio.to_thread(detectors[0].in_detect.wait, 2.0)
            stopping = asyncio.create_task(loop.detection.stop())
            await asyncio.sleep(0.2)
            while_running = list(closed)
            held.set()
            await stopping
            after = list(closed)
            await loop.detection.start()  # restartable
            await _wait_for(lambda: loop.faces.value.active)
            return while_running, after, loop.detection.running

    while_running, after, running = _run(run)
    assert while_running == []
    assert after == ["held"]
    assert running


def test_a_close_that_raises_does_not_break_stop() -> None:
    scene = _Scene([_face(30, 24)])
    closed: list[str] = []

    def factory() -> _ClosingDetector:
        detector = _ClosingDetector(scene, closed, "broken")
        detector.raises_on_close = True
        return detector

    async def run() -> FaceReport:
        async with _running_custom(scene, factory=factory) as loop:
            await _wait_for(lambda: bool(loop.faces.value.faces))
            await loop.detection.stop()
            return loop.faces.value

    assert _run(run) == FaceReport.inactive("custom")
    assert closed == ["broken"]


def test_the_detectors_cost_is_logged_once_per_run(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(fd, "FACE_COST_LOG_S", 0.3)
    scene = _Scene([_face(30, 24)])

    async def run() -> None:
        async with _running_custom(scene) as loop:
            await _wait_for(lambda: bool(loop.faces.value.faces))
            await asyncio.sleep(0.8)

    with caplog.at_level("INFO", logger=fd.__name__):
        _run(run)
    lines = [r.getMessage() for r in caplog.records if "ms a frame" in r.getMessage()]
    assert len(lines) == 1, lines
    assert "custom detector" in lines[0] and "width 640" in lines[0]
    rate = float(lines[0].split("average, ")[1].split(" observations")[0])
    assert rate > 0


@pytest.mark.realtime
def test_a_display_sampling_the_feed_costs_the_detector_no_frames() -> None:
    """The single-reader property end to end: a second consumer polling the feed at
    50 Hz (the control panel's display) while the detector runs; the detector still
    sees every frame."""
    scene = _Scene([_face(30, 24)])
    stop = threading.Event()
    seen: set[int] = set()

    def display(feed: CameraFeed) -> None:
        while not stop.is_set():
            frame = feed.latest()
            if frame is not None:
                seen.add(frame.frame_id)
            time.sleep(0.02)

    async def run() -> tuple[int, int, int]:
        async with _running_custom(scene) as loop:
            thread = threading.Thread(target=display, args=(loop.feed,))
            thread.start()
            try:
                await asyncio.sleep(0.3)
                scene.calls.clear()
                polls_before = len(loop.observed)
                frames_before = loop.feed.published_count
                await asyncio.sleep(1.0)
                return (
                    len(scene.calls),
                    loop.feed.published_count - frames_before,
                    len(loop.observed) - polls_before,
                )
            finally:
                stop.set()
                thread.join()

    calls, frames, observations = _run(run)
    assert abs(calls - frames) <= 1  # once per frame, not once per poll
    assert calls == observations  # one report per detector call
    assert len(seen) >= 10


@pytest.mark.parametrize("raises_on_close", [False, True])
def test_invalid_replacement_is_released_before_a_valid_detector_runs(
    raises_on_close: bool,
) -> None:
    scene = _Scene([_face(30, 24)])
    released: list[str] = []

    class Invalid:
        def close(self) -> None:
            released.append("invalid")
            if raises_on_close:
                raise RuntimeError("close failed")

    replacements = iter([Invalid(), _StubDetector(scene)])

    async def run() -> None:
        async with _running_custom(scene) as loop:
            await _wait_for(lambda: bool(loop.faces.value.faces))
            loop.detection.restart(lambda: cast(Any, next(replacements)))
            await _wait_for(lambda: bool(released))
            scene.calls.clear()
            await _wait_for(lambda: bool(scene.calls))
            assert loop.faces.value.active
        assert released == ["invalid"]

    _run(run)


def test_overlapping_starts_build_one_detector_and_run_one_loop() -> None:
    """Two starts released together: one factory call, one loop, the one detector
    closed at stop (specs/vision/perception.md "Lifecycle")."""
    scene = _Scene([_face(30, 24)])
    entered, release = threading.Event(), threading.Event()
    built: list[_ClosingDetector] = []
    closed: list[str] = []

    def factory() -> _ClosingDetector:
        entered.set()
        assert release.wait(5)
        detector = _ClosingDetector(scene, closed, f"detector {len(built) + 1}")
        built.append(detector)
        return detector

    async def run() -> tuple[int, int]:
        async with _running_custom(scene, start=False, factory=factory) as loop:
            first = asyncio.create_task(loop.detection.start())
            second = asyncio.create_task(loop.detection.start())
            await asyncio.to_thread(entered.wait, 2.0)
            await asyncio.sleep(0.1)  # the second start has reached the lock
            release.set()
            await asyncio.gather(first, second)
            loops = [t for t in asyncio.all_tasks() if t.get_name() == "face-detection"]
            await _wait_for(lambda: bool(loop.faces.value.faces))
            return len(built), len(loops)

    built_count, loops = _run(run)
    assert (built_count, loops) == (1, 1)
    assert closed == ["detector 1"]


def test_a_stop_during_a_start_stops_the_loop_it_built() -> None:
    """A stop that arrives while the factory builds waits for it and then stops the loop
    the start made — nothing runs on, the detector is closed."""
    scene = _Scene([_face(30, 24)])
    entered, release = threading.Event(), threading.Event()
    closed: list[str] = []

    def factory() -> _ClosingDetector:
        entered.set()
        assert release.wait(5)
        return _ClosingDetector(scene, closed, "built")

    async def run() -> tuple[bool, bool, list[str]]:
        async with _running_custom(scene, start=False, factory=factory) as loop:
            starting = asyncio.create_task(loop.detection.start())
            await asyncio.to_thread(entered.wait, 2.0)
            stopping = asyncio.create_task(loop.detection.stop())
            await asyncio.sleep(0.1)
            waited = not stopping.done()
            release.set()
            await asyncio.gather(starting, stopping)
            await asyncio.sleep(0.1)
            return waited, loop.detection.running, list(closed)

    waited, running, closed_after = _run(run)
    assert waited
    assert not running
    assert closed_after == ["built"]


# --- the faces in view: published on the set of track ids ---------------------------------
# (specs/vision/perception.md "The report is an observable")


def test_someone_replacing_someone_at_the_same_count_wakes_the_faces(
    fast_frames: None,
) -> None:
    """One face leaves as another, far from it, arrives: the count stays at one, and
    the new track id is published at once."""
    scene = _Scene()

    async def run() -> list[tuple[int, ...]]:
        async with _running_custom(scene) as loop:
            scene.faces[:] = [_face(10, 24)]
            await _wait_for(lambda: bool(loop.faces.value.faces))
            await _heard(loop)
            loop.woken.clear()
            scene.faces[:] = [_face(54, 24)]  # beyond the gate: someone else
            await _wait_for(lambda: bool(loop.woken))
            await asyncio.sleep(0.1)
            return [tuple(f.track_id for f in r.faces) for r in loop.woken]

    woken = _run(run)
    assert woken[0] == (2,)  # the newcomer, at once, though the count did not change
    assert all(ids == (2,) for ids in woken)


# --- the people present (specs/vision/perception.md "The people present") -----------


class _Presence:
    """The tracks and the people present, driven observation by observation — every
    ``dt`` seconds of frame time, an eighth by default (exact in binary, so the
    confirmation time is crossed on a known sighting) — with the reports that are
    changes collected."""

    def __init__(self, *, geometry: Any = None) -> None:
        # three misses at the eighth of a second are within the window, the fourth
        # past it
        self.tracks = fd._FaceTracks(
            _counter(), min_misses=3, lost_s=0.5, geometry=geometry
        )
        self.people = fd._People()
        self.ts = 0.0
        self.changes: list[PeopleReport] = []

    def see(self, *faces: PixelFace, dt: float = 0.125) -> PeopleReport:
        self.ts += dt
        size = (WIDTH, HEIGHT)
        ids = self.tracks.update(list(faces), size, ts=self.ts)
        report = report_from_pixels(faces, size, _frame(self.ts), ids)
        people, changed = self.people.observe(report, self.tracks)
        if changed:
            self.changes.append(people)
        return people


def test_a_person_arrives_once_seen_three_times_over_the_confirmation_time() -> None:
    presence = _Presence()
    face = _face(30, 24)
    for _ in range(3):
        assert presence.see(face).people == ()  # 3 sightings over 0.25 s: not yet
    report = presence.see(face)  # 0.375 s after the first
    assert report.arrived == (1,)
    assert [p.track_id for p in report.people] == [1]
    assert report.people[0].seen and report.people[0].in_view
    for _ in range(5):
        assert presence.see(face).arrived == ()  # an arrival is published once
    assert [r.arrived for r in presence.changes] == [(1,)]


def test_a_blink_of_the_detector_does_not_restart_the_confirmation() -> None:
    presence = _Presence()
    face = _face(30, 24)
    presence.see(face)
    presence.see()  # missed on one frame
    presence.see(face)
    report = presence.see(face)  # third sighting, 0.375 s after the first
    assert report.arrived == (1,)


def test_a_one_frame_ghost_publishes_nothing() -> None:
    presence = _Presence()
    presence.see(_face(30, 24))
    for _ in range(10):  # its track is dropped meanwhile
        presence.see()
    assert presence.changes == []
    assert presence.tracks.ids() == frozenset()


def test_a_person_hidden_in_view_leaves_after_the_miss_window() -> None:
    presence = _Presence()
    face = _face(30, 24)
    for _ in range(4):
        presence.see(face)
    for k in range(1, 4):
        report = presence.see()
        assert [p.track_id for p in report.people] == [1]  # held through its misses
        person = report.people[0]
        assert not person.seen and person.in_view
        assert person.missing_s == pytest.approx(0.125 * k)  # missing in view, timed
    report = presence.see()  # one miss past the window
    assert report.left == (PersonDeparture(1, "left"),)
    assert report.people == ()


def test_someone_replacing_someone_is_one_departure_and_one_arrival() -> None:
    presence = _Presence()
    for _ in range(4):
        presence.see(_face(10, 24))
    for _ in range(6):
        presence.see(_face(54, 24))  # someone else, beyond the gate
    # The newcomer confirmed on their fourth sighting, the one who left dropped on
    # their fourth miss: the same observation, one report.
    assert [(r.arrived, r.left) for r in presence.changes] == [
        ((1,), ()),
        ((2,), (PersonDeparture(1, "left"),)),
    ]


def test_a_person_out_of_view_stays_present_and_keeps_their_id() -> None:
    """The robot's own move takes the camera off the person for longer than the miss
    window: they stay present, out of view, and nothing is published."""
    geometry = _Shift()
    presence = _Presence(geometry=geometry)
    face = _face(20, 24)
    for _ in range(4):
        presence.see(face)
    changes = len(presence.changes)
    geometry.shift = 100.0  # the head turned away
    for _ in range(19):
        presence.see()
    report = presence.see()
    person = report.people[0]
    assert (person.track_id, person.seen, person.in_view) == (1, False, False)
    assert person.last_seen_ts == pytest.approx(0.5)
    # their track's first sighting, three observations before they were confirmed
    assert person.first_seen_ts == pytest.approx(0.125)
    geometry.shift = 0.0
    report = presence.see(face)  # the head back on them
    assert [p.track_id for p in report.people] == [1] and report.people[0].in_view
    assert len(presence.changes) == changes


def test_a_person_unseen_past_the_net_leaves_as_unseen(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(fd, "UNOBSERVABLE_MAX_S", 2.0)
    geometry = _Shift()
    presence = _Presence(geometry=geometry)
    for _ in range(4):
        presence.see(_face(20, 24))
    geometry.shift = 100.0
    presence.see(dt=1.9)
    assert presence.changes[-1].arrived == (1,)  # still present at 1.9 s
    report = presence.see(dt=0.2)
    assert report.left == (PersonDeparture(1, "unseen"),)


def test_clearing_the_tracks_lets_every_person_leave_as_stopped() -> None:
    presence = _Presence()
    for _ in range(4):
        presence.see(_face(10, 24), _face(54, 24))
    report = presence.people.clear(9.0, active=False)
    assert report.left == (
        PersonDeparture(1, "stopped"),
        PersonDeparture(2, "stopped"),
    )
    assert (report.people, report.active) == ((), False)


def test_the_loop_publishes_arrivals_and_departures_on_people(
    fast_frames: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Over the camera feed: active at the first observation, an arrival once confirmed,
    a departure after the miss window, every person leaving as stopped at the stop — and
    a face moving publishes nothing."""
    monkeypatch.setattr(fd, "TRACK_LOST_S", 0.3)
    scene = _Scene()

    async def run() -> tuple[list[PeopleReport], PeopleReport, PeopleReport]:
        async with _running_custom(scene) as loop:
            await _wait_for(lambda: loop.people.value.active)
            scene.show(-0.2)
            await _wait_for(lambda: bool(loop.people.value.people))
            for x in (-0.15, -0.1, -0.05):
                scene.show(x)  # moving: an update, no change
                await asyncio.sleep(2 * FRAME_S)
            scene.hide()
            await _wait_for(lambda: not loop.people.value.people)
            scene.show(0.5)
            await _wait_for(lambda: bool(loop.people.value.people))
            await asyncio.sleep(0.05)
            present = loop.people.value
        await asyncio.sleep(0.05)
        return loop.people_woken, present, loop.people.value

    woken, present, after = _run(run)
    assert [(r.active, r.arrived, r.left) for r in woken] == [
        (True, (), ()),
        (True, (1,), ()),
        (True, (), (PersonDeparture(1, "left"),)),
        (True, (2,), ()),
        (False, (), (PersonDeparture(2, "stopped"),)),
    ]
    assert [p.track_id for p in present.people] == [2]
    assert after == PeopleReport(
        people=(),
        arrived=(),
        left=(PersonDeparture(2, "stopped"),),
        ts=after.ts,
        active=False,
    )


def test_a_detector_down_lets_the_people_leave_and_confirms_them_afresh(
    fast_frames: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(fd, "FACE_SOURCE_DOWN_S", 0.3)
    scene = _Scene([_face(30, 24)])

    async def run() -> list[tuple[bool, tuple[int, ...], tuple[PersonDeparture, ...]]]:
        async with _running_custom(scene) as loop:
            await _wait_for(lambda: bool(loop.people.value.people))
            scene.raises = True
            await _wait_for(lambda: not loop.people.value.active)
            scene.raises = False
            await _wait_for(lambda: bool(loop.people.value.people))
            await asyncio.sleep(0.05)
            return [(r.active, r.arrived, r.left) for r in loop.people_woken]

    assert _run(run) == [
        (True, (), ()),
        (True, (1,), ()),
        (False, (), (PersonDeparture(1, "stopped"),)),
        (True, (), ()),
        (True, (2,), ()),  # the same face, a new track: nobody was watching
    ]


def test_a_detector_swap_lets_the_people_leave_as_stopped(fast_frames: None) -> None:
    first = _Scene([_face(8, 24)])
    second = _Scene([_face(56, 24)])

    async def run() -> list[tuple[bool, tuple[int, ...], tuple[PersonDeparture, ...]]]:
        async with _running_custom(first) as loop:
            await _wait_for(lambda: bool(loop.people.value.people))
            loop.detection.restart(second.factory)
            await _wait_for(
                lambda: [p.track_id for p in loop.people.value.people] == [2]
            )
            await asyncio.sleep(0.05)
            return [(r.active, r.arrived, r.left) for r in loop.people_woken]

    assert _run(run) == [
        (True, (), ()),
        (True, (1,), ()),
        (True, (), (PersonDeparture(1, "stopped"),)),
        (True, (2,), ()),
    ]


# --- recognised faces (specs/vision/perception.md "Tracks": "Recognised faces") -----


def _known(cx: float, cy: float, key: str | None) -> PixelFace:
    """A face at (cx, cy) carrying the recognition key ``key``."""
    return replace(_face(cx, cy), identity=key)


def test_a_different_key_at_a_held_tracks_spot_opens_its_own_track() -> None:
    """The veto: Bob stepping into the spot Alice's held track waits at is someone
    else; Alice back beside him continues her own track."""
    tracks = fd._FaceTracks(_counter())
    size = (WIDTH, HEIGHT)
    assert tracks.update([_known(20, 24, "alice")], size, ts=0.1) == [1]
    assert tracks.update([_known(20, 24, "bob")], size, ts=0.2) == [2]
    both = [_known(22, 24, "alice"), _known(20, 24, "bob")]
    assert tracks.update(both, size, ts=0.3) == [1, 2]


def test_a_face_without_a_key_continues_a_recognised_track_by_distance() -> None:
    tracks = fd._FaceTracks(_counter())
    size = (WIDTH, HEIGHT)
    assert tracks.update([_known(20, 24, "alice")], size, ts=0.1) == [1]
    assert tracks.update([_known(21, 24, None)], size, ts=0.2) == [1]


def test_a_recognised_face_beyond_the_gate_continues_its_track() -> None:
    """The rescue: Alice moved farther than the jump gate between two looks (44 px of a
    12 px face) and is still Alice; without a key the same jump is someone new."""
    tracks = fd._FaceTracks(_counter())
    size = (WIDTH, HEIGHT)
    assert tracks.update([_known(10, 24, "alice")], size, ts=0.1) == [1]
    assert tracks.update([_known(54, 24, "alice")], size, ts=0.2) == [1]
    plain = fd._FaceTracks(_counter())
    assert plain.update([_known(10, 24, None)], size, ts=0.1) == [1]
    assert plain.update([_known(54, 24, None)], size, ts=0.2) == [2]


def test_a_dropped_track_is_never_rescued() -> None:
    """Ids are never reused: Alice back after her track was dropped gets a new one."""
    tracks = fd._FaceTracks(_counter(), min_misses=3, lost_s=0.35)
    size = (WIDTH, HEIGHT)
    assert tracks.update([_known(20, 24, "alice")], size, ts=0.1) == [1]
    for i in range(4):  # missing 0.4 s in view: dropped
        tracks.update([], size, ts=0.2 + 0.1 * i)
    assert tracks.update([_known(20, 24, "alice")], size, ts=0.6) == [2]


def test_recognised_faces_crossing_close_keep_their_ids() -> None:
    """Alice and Bob swap places within the gate: nearest first would trade their
    ids; their keys keep them."""
    size = (WIDTH, HEIGHT)
    for keyed, expected in ((True, [1, 2]), (False, [2, 1])):
        tracks = fd._FaceTracks(_counter())
        alice, bob = ("alice", "bob") if keyed else (None, None)
        tracks.update([_known(20, 24, alice), _known(30, 24, bob)], size, ts=0.1)
        ids = tracks.update([_known(29, 24, alice), _known(21, 24, bob)], size, ts=0.2)
        assert ids == expected, keyed


def test_a_frame_without_recognition_keeps_the_tracks_key() -> None:
    """A frame where the recogniser was not confident (no key) continues Alice's track
    without erasing her key: Bob in her spot later is still vetoed."""
    tracks = fd._FaceTracks(_counter())
    size = (WIDTH, HEIGHT)
    assert tracks.update([_known(20, 24, "alice")], size, ts=0.1) == [1]
    assert tracks.update([_known(20, 24, None)], size, ts=0.2) == [1]
    assert tracks.update([_known(20, 24, "bob")], size, ts=0.3) == [2]


def test_the_key_reaches_the_faces_and_the_people() -> None:
    size = (WIDTH, HEIGHT)
    report = report_from_pixels([_known(20, 24, "alice")], size, _frame(), [1])
    assert report.faces[0].identity == "alice"
    presence = _Presence()
    for _ in range(3):
        presence.see(_known(20, 24, "alice"))
    people = presence.see(_known(20, 24, "alice"))  # confirmed
    assert people.people[0].face.identity == "alice"
    assert people.people[0].identity == "alice"
    assert [(r.arrived, r.identified) for r in presence.changes] == [((1,), ())]


def test_a_person_identified_after_arriving_is_published_once() -> None:
    """The recogniser is confident only once Alice is already present: the report it
    happens on is published, naming her in `identified`; a later sighting without a key
    keeps her identity and publishes nothing."""
    presence = _Presence()
    for _ in range(4):
        presence.see(_known(20, 24, None))
    assert [r.arrived for r in presence.changes] == [(1,)]
    assert presence.see(_known(20, 24, None)).people[0].identity is None
    people = presence.see(_known(20, 24, "alice"))
    assert people.identified == (1,)
    assert people.people[0].identity == "alice"
    unsure = presence.see(_known(20, 24, None))
    assert unsure.identified == ()
    assert unsure.people[0].identity == "alice"
    assert unsure.people[0].face.identity is None
    assert len(presence.changes) == 2


def test_a_recognised_person_jumping_across_the_frame_stays_one_person(
    fast_frames: None,
) -> None:
    """Over the fake's feed: Alice, recognised, jumps from one side of the frame to the
    other between two frames — the same track id in `faces`, and `people` publishes no
    departure and no new arrival."""
    scene = _Scene([_known(8, 24, "alice")])

    async def run() -> tuple[int, int, list[PeopleReport]]:
        async with _running_custom(scene) as loop:
            await _wait_for(lambda: bool(loop.people.value.people))
            before = loop.faces.value.faces[0].track_id
            scene.faces[:] = [_known(56, 24, "alice")]
            await _wait_for(lambda: loop.faces.value.faces[0].x > 0.5)
            await asyncio.sleep(0.3)
            return before, loop.faces.value.faces[0].track_id, list(loop.people_woken)

    before, after, woken = _run(run)
    assert after == before
    assert [(r.arrived, r.left) for r in woken] == [((), ()), ((before,), ())]


# --- a detector handed in, and kept at stop (specs/vision/perception.md "Building the
# detector", "Releasing the detector") ---


def test_a_handed_detector_runs_without_a_build_and_stop_can_keep_it() -> None:
    """The bridge builds the detector at connect and hands it to each session's loop:
    the loop runs it without calling the factory, and ``stop(keep_detector=True)`` gives
    the same object back, unreleased, for the next ``start``."""
    scene = _Scene([_face(30, 24)])
    closed: list[str] = []
    built: list[_ClosingDetector] = []

    def factory() -> _ClosingDetector:
        detector = _ClosingDetector(scene, closed, f"built {len(built) + 1}")
        built.append(detector)
        return detector

    async def run() -> tuple[object, object, list[str]]:
        handed = fd.build_detector("custom", factory)
        async with _running_custom(scene, factory=factory, start=False) as loop:
            await loop.detection.start(handed)
            await _wait_for(lambda: bool(loop.faces.value.faces))
            kept = await loop.detection.stop(keep_detector=True)
            assert closed == []  # kept, not released
            assert not loop.faces.value.active
            await loop.detection.start(kept)  # the next session's
            await _wait_for(lambda: loop.faces.value.active)
            second = await loop.detection.stop(keep_detector=True)
            fd.close_detector(second)
        return handed, kept, closed

    handed, kept, closed_after = _run(run)
    assert kept is handed
    assert len(built) == 1  # the one build_detector made; the loop built none
    assert closed_after == ["built 1"]


def test_a_detector_handed_to_a_running_loop_is_released() -> None:
    """Handing over transfers ownership: a loop already running keeps its own detector
    and releases the one handed in, so nothing is leaked."""
    scene = _Scene([_face(30, 24)])
    closed: list[str] = []

    async def run() -> list[str]:
        async with _running_custom(scene) as loop:
            extra = _ClosingDetector(scene, closed, "extra")
            await loop.detection.start(extra)
            return list(closed)

    assert _run(run) == ["extra"]


def test_build_detector_wraps_a_failing_factory_and_releases_a_bad_result() -> None:
    def failing() -> fd.FaceDetector:
        raise OSError("no model")

    with pytest.raises(BridgeError, match="could not be built") as raised:
        fd.build_detector("custom", failing)
    assert isinstance(raised.value.__cause__, OSError)

    released: list[str] = []

    class _NoDetect:
        def close(self) -> None:
            released.append("closed")

    with pytest.raises(ValueError, match="no callable"):
        fd.build_detector("custom", _NoDetect)  # pyright: ignore[reportArgumentType]
    assert released == ["closed"]
