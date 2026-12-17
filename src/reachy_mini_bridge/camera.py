"""Camera feed: ``CameraFeed`` / ``CameraFrame``, the one reader of the robot's camera
(specs/vision/camera.md).

Upstream hands frames out one at a time — ``media.get_frame()`` returns each frame once,
then ``None`` until the next arrives — so two readers in one process steal frames from
each other, silently. The feed owns the read: one thread loops the robot's ``get_frame``
(the only call site of it in the bridge, through :func:`frame_reader`), stamps every
frame with its time and, when it can stand behind it, the head pose at that time, and
publishes the newest frame for any number of consumers to sample at their own rate —
the ``custom`` detection source, a display, a vision graph plugged on by shape — or to
follow, frame by frame, through ``frames()`` and ``wait_for()``: an ``Observable`` the
thread publishes into through the session's event loop.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from .errors import BridgeError
from .fake_reachy_mini import FakeReachyMini
from .observable import Observable

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, AsyncIterator, Callable

    import numpy as np
    import numpy.typing as npt

    from .robot import AnyReachyMini

__all__ = [
    "CAMERA_CHECK_S",
    "CAMERA_DOWN_S",
    "CAMERA_RETRY_S",
    "CameraFeed",
    "CameraFrame",
    "FrameReader",
    "PoseAt",
    "first_frame",
    "frame_reader",
]

_logger = logging.getLogger(__name__)

# The reader's failure rules (specs/vision/camera.md "The feed"): a read that raises is retried
# after CAMERA_RETRY_S; one that keeps raising for CAMERA_DOWN_S logs one WARNING (and
# one INFO when frames return). Module constants, read at run time so tests can shorten.
CAMERA_RETRY_S = 0.1
CAMERA_DOWN_S = 5.0
# The floor an empty pass costs (specs/vision/camera.md "The feed"): a read that returned
# None sooner than this waits out the difference on the stop event — a reader answering
# at once (upstream's get_frame() on a client built without a camera) no longer spins the
# thread; one that waited inside the call (the GStreamer reader's 20 ms) pays nothing.
CAMERA_EMPTY_S = 0.02
# How long the camera's check at connect waits for a first frame (specs/vision/camera.md
# "The first frame, checked at connect"): a fresh connection's first frame can take more
# than 2 s on a daemon that has served sessions before.
CAMERA_CHECK_S = 5.0

# What the feed reads: the next frame as ``(image, capture_time)`` — ``capture_time`` the
# frame's time on ``time.perf_counter()``'s clock when the backend knows it, ``None`` when
# only the arrival is known — or ``None`` for no frame yet (specs/vision/camera.md "The frame's
# time and the head pose": a head pose is attached only to a capture time).
type FrameReader = Callable[[], tuple[npt.NDArray[np.uint8], float | None] | None]
# The head pose the robot reported at a monotonic time (the motion loop's head_pose_at).
type PoseAt = Callable[[float], npt.NDArray[np.float64]]


@dataclass(frozen=True)
class CameraFrame:
    """One published frame (specs/vision/camera.md "The frame")."""

    frame_id: int  # 1, 2, 3, … per feed — the key a result is matched on
    ts: float  # the frame's time on the monotonic clock: capture when known, else arrival
    # (H, W, 3) BGR, the array upstream returned — shared by reference with every
    # consumer, so read-only by convention: whoever draws on it copies first.
    image: npt.NDArray[np.uint8] = field(compare=False)
    # The head's 4x4 pose at ``ts``, when the feed knows it (a capture time and a motion
    # session); None otherwise — never a pose looked up at an arrival time.
    head_pose: npt.NDArray[np.float64] | None = field(default=None, compare=False)


def frame_reader(robot: AnyReachyMini) -> FrameReader:
    """The feed's reader for ``robot`` — the bridge's one call site of ``media.get_frame``.

    The fake synthesises its frame inside the call, so the instant it returns is the
    frame's capture time and a pose can be attached. Upstream's client pipeline knows no
    capture time (specs/vision/camera.md "The frame's time and the head pose": the appsink's
    buffers reach the client with their ``pts`` zeroed), so a robot's or the sim's frames
    carry their arrival time only, and the head tracker estimates the delay.
    """
    get_frame = robot.media.get_frame
    if isinstance(robot, FakeReachyMini):

        def read_fake() -> tuple[npt.NDArray[np.uint8], float | None] | None:
            image = get_frame()
            return None if image is None else (image, time.perf_counter())

        return read_fake

    def read() -> tuple[npt.NDArray[np.uint8], float | None] | None:
        image = get_frame()
        return None if image is None else (image, None)

    return read


def first_frame(
    read_frame: FrameReader, timeout: float
) -> npt.NDArray[np.uint8] | None:
    """The camera's check at connect (specs/vision/camera.md "The first frame, checked at
    connect"): loop ``read_frame`` — the feed's reader, before the feed runs, so the read
    still has one reader — paced like the feed's empty passes, until a frame comes back
    or ``timeout`` runs out. Returns the frame's image, or ``None``. Blocking: run it on a
    worker thread. A read that raises counts as no frame and is tried again."""
    deadline = time.perf_counter() + timeout
    while True:
        read_at = time.perf_counter()
        try:
            got = read_frame()
        except Exception as e:  # noqa: BLE001 - a failed read is one more empty pass
            _logger.debug("camera check: read failed: %s", e)
            got = None
        if got is not None:
            return got[0]
        now = time.perf_counter()
        if now >= deadline:
            return None
        waited = now - read_at
        if waited < CAMERA_EMPTY_S:
            time.sleep(min(CAMERA_EMPTY_S - waited, deadline - now))


class CameraFeed:
    """The one reader of the robot's camera (specs/vision/camera.md "The feed"): ``start()``
    spawns the reader thread, ``latest()`` is the newest frame from any thread,
    ``frames()`` follows them from the event loop (latest-wins, ending with the
    session), ``wait_for()`` waits for one, ``stop()`` joins the thread, resets
    ``latest()`` to ``None`` and ends every follower — the async ``start()`` / ``stop()``
    pair every session of the bridge has, the bridge's to call.

    Built unbound by the bridge (``bridge.camera`` exists from construction) and bound to the
    session's robot and motion session at entry through :meth:`bind`; a test binds at
    construction. ``frame_id`` counts on across ``start()`` / ``stop()``.
    """

    def __init__(
        self, read_frame: FrameReader | None = None, pose_at: PoseAt | None = None
    ) -> None:
        self._read_frame = read_frame
        self._pose_at = pose_at
        self._lock = threading.Lock()
        self._latest: CameraFrame | None = None
        self._count = 0
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        # The followers' channel (specs/vision/camera.md "Followers"): the thread publishes
        # every frame into it through the session's loop, a hop behind ``latest()``; the
        # ``None`` published at ``stop()`` ends every ``frames()`` of the session.
        self._frames: Observable[CameraFrame | None] = Observable(None, history=1)
        self._loop: asyncio.AbstractEventLoop | None = None
        self._session = 0  # bumped at each start(): a follower ends with its session

    def bind(self, read_frame: FrameReader, pose_at: PoseAt | None) -> None:
        """Give the feed its reader and pose source (before ``start()``)."""
        if self._thread is not None:
            raise BridgeError("the camera feed cannot be rebound while it runs")
        self._read_frame = read_frame
        self._pose_at = pose_at

    @property
    def running(self) -> bool:
        """Whether the reader thread runs."""
        return self._thread is not None

    @property
    def published_count(self) -> int:
        """Frames published, ever, on this feed — the last frame's ``frame_id``."""
        with self._lock:
            return self._count

    def latest(self) -> CameraFrame | None:
        """The newest frame, or ``None`` before the first and after ``stop()``."""
        with self._lock:
            return self._latest

    async def start(self) -> None:
        """Start the reader thread. A no-op while it runs; ``BridgeError`` unbound."""
        if self._thread is not None:
            return
        if self._read_frame is None:
            raise BridgeError("the camera feed has no reader: bind it to a robot first")
        self._loop = asyncio.get_running_loop()  # the followers' loop
        self._session += 1
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._run, name="reachy-mini-camera", daemon=True
        )
        self._thread.start()

    async def stop(self) -> None:
        """Stop the reader thread (joined off the event loop) and reset ``latest()`` to
        ``None``, so nobody keeps reading a frame from a camera that is gone. A no-op
        on a feed that is not running."""
        thread = self._thread
        if thread is not None:
            self._stop.set()
            await asyncio.to_thread(thread.join)
            self._thread = None
        with self._lock:
            self._latest = None
        if thread is not None:
            # After the join: every frame the thread queued on the loop ran before the
            # join's completion did, so this None is the last value the followers see.
            self._frames.set(None)

    # --- followers ---

    def frames(self) -> AsyncIterator[CameraFrame]:
        """Follow the feed from the event loop: each frame published from the first
        ``async for`` on, the newest when the follower falls behind (never a backlog),
        ending on its own when the feed stops — a follower never carries over into a
        later session. ``BridgeError`` at the call when the feed is not running.
        Cancelling the task blocked in ``async for`` ends the follower and leaves the
        reader and the other followers untouched (specs/core/bridge.md "Cancellation").
        """
        self._check_running("frames()")
        return self._follow(self._session)

    async def wait_for(self, predicate: Callable[[CameraFrame], bool]) -> CameraFrame:
        """The newest frame when ``predicate`` holds for it, else the first published
        frame that matches. ``BridgeError`` at the call when the feed is not running,
        and when it stops before a frame matched."""
        self._check_running("wait_for()")
        latest = self.latest()
        if latest is not None and predicate(latest):
            return latest
        async for frame in self._follow(self._session):
            if predicate(frame):
                return frame
        raise BridgeError("the camera feed stopped before a frame matched")

    def _check_running(self, what: str) -> None:
        if self._thread is None:
            raise BridgeError(f"the camera feed is not running: {what} needs a session")

    async def _follow(self, session: int) -> AsyncGenerator[CameraFrame]:
        async for frame in self._frames.changes():
            if frame is None or self._session != session:
                return  # the session stopped (or a later one started meanwhile)
            yield frame

    # --- the thread ---

    def _run(self) -> None:
        read_frame = self._read_frame
        assert read_frame is not None  # start() checked
        failing_since: float | None = None
        down = False
        while not self._stop.is_set():
            read_at = time.perf_counter()
            try:
                got = read_frame()
            except Exception as e:  # noqa: BLE001 - a failed read is retried, never fatal
                now = time.perf_counter()
                if failing_since is None:
                    failing_since = now
                    _logger.debug("camera feed: read failed: %s", e)
                if not down and now - failing_since >= CAMERA_DOWN_S:
                    down = True
                    _logger.warning(
                        "camera feed: reading the camera has failed for %.0f s (%s); "
                        "the last frame stays published until frames return",
                        CAMERA_DOWN_S,
                        e,
                    )
                self._stop.wait(CAMERA_RETRY_S)
                continue
            failing_since = None
            if down:
                down = False
                _logger.info("camera feed: frames are back")
            if got is None:
                # No frame yet: one more pass, paced unless the read itself waited.
                waited = time.perf_counter() - read_at
                if waited < CAMERA_EMPTY_S:
                    self._stop.wait(CAMERA_EMPTY_S - waited)
                continue
            image, capture_ts = got
            ts = time.perf_counter() if capture_ts is None else capture_ts
            head_pose: npt.NDArray[np.float64] | None = None
            if capture_ts is not None and self._pose_at is not None:
                try:
                    head_pose = self._pose_at(ts)
                except Exception as e:  # noqa: BLE001 - a frame without a pose beats no frame
                    _logger.debug("camera feed: no head pose for the frame: %s", e)
            with self._lock:
                self._count += 1
                frame = self._latest = CameraFrame(self._count, ts, image, head_pose)
            self._wake(frame)

    def _wake(self, frame: CameraFrame) -> None:
        """Publish ``frame`` to the followers, through the session's loop."""
        loop = self._loop
        if loop is None:
            return
        try:
            self._frames.set_threadsafe(loop, frame)
        except RuntimeError:  # the loop is closed: nobody is left to follow
            pass
