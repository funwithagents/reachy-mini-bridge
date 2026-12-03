"""E2E tier: the range of face detection on a live daemon (specs/vision/perception.md
"The range").

With `face_detection.max_distance_m` set, a portrait of the test scene standing beyond it
is found by the detector and reported nowhere; brought within it, it arrives; taken back
beyond it, it leaves. The detector's own view is the control: the shipped detector, run
by the test on the camera feed's frame, finds the far portrait the bridge does not report.

Run it with

    REACHY_MINI_E2E_SIM_VIEWER=1 uv run pytest tests-e2e/test_face_range.py -rs

(on Linux the headless sim renders its camera, so the plain command runs it too).

It has its own bridge session (`live_bridge_face_range`, below), as
tests-e2e/test_custom_faces.py has: the range is config-only, read when the detection
loop starts, and pytest opens this session on the run's daemon once the previous module
has released its own, so exactly one bridge drives the head.
"""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from contextlib import suppress

import pytest

from reachy_mini_bridge import ReachyMiniConfig
from reachy_mini_bridge.bridge import ReachyMiniBridge
from reachy_mini_bridge.config import FaceDetectionSettings
from reachy_mini_bridge.face_detection import (
    MAX_DISTANCE_EXIT_SHARE,
    PeopleReport,
    PersonDeparture,
)
from reachy_mini_bridge.testing import BridgeLoop, LiveBridge, _daemon, requires_caps
from reachy_mini_bridge.testing.fixtures import (
    check_required_capabilities,
    probed_capabilities,
)
from reachy_mini_bridge.testing.gaze import wait_for
from reachy_mini_bridge.testing.sim_scene import DEFAULT_FACE_POS, SimSceneClient
from reachy_mini_bridge.yunet import YuNetDetector

pytestmark = pytest.mark.requires("camera", "props:face")

# The limit sits between the scene's default place for a portrait (0.45 m in front of the
# robot) and a place the detector still finds a life-size portrait at, well past the
# limit's exit margin.
MAX_DISTANCE_M = 0.6
NEAR_POS = DEFAULT_FACE_POS
FAR_POS = (0.85, DEFAULT_FACE_POS[1], DEFAULT_FACE_POS[2])


@pytest.fixture(scope="module")
def live_bridge_face_range(live_daemon: tuple[str, int]) -> Iterator[LiveBridge]:
    """`live_bridge`'s twin with a range: the shipped detector, detection on, tracking
    off (the head stays out of it), `face_detection.max_distance_m` set."""
    host, port = live_daemon
    bridge = ReachyMiniBridge(
        ReachyMiniConfig(
            backend=_daemon.backend(),
            robot=_daemon.robot_options(host, port),
            face_detection=FaceDetectionSettings(
                detector="yunet", enabled=True, max_distance_m=MAX_DISTANCE_M
            ),
        )
    )
    with BridgeLoop() as loop:
        loop.run(bridge.start())
        try:
            caps = probed_capabilities(bridge, (host, port))
            check_required_capabilities(caps)
            yield LiveBridge(bridge, caps, loop)
        finally:
            loop.run(bridge.stop())


@pytest.fixture
def range_face_scene(
    live_bridge_face_range: LiveBridge, sim_scene: SimSceneClient
) -> Iterator[SimSceneClient]:
    """conftest's `face_scene`, gated on this module's own session."""
    requires_caps(live_bridge_face_range, "camera", "props:face")
    sim_scene.clear()
    yield sim_scene
    sim_scene.clear()


def test_a_portrait_beyond_the_range_is_nobody_until_it_comes_within_it(
    live_bridge_face_range: LiveBridge, range_face_scene: SimSceneClient
) -> None:
    """A portrait beyond `max_distance_m` is in neither `bridge.faces` nor
    `bridge.people`, though the detector finds it; moved within the range it arrives, at
    a distance under the limit; moved back beyond it, it leaves as `"left"` and the
    faces are empty again."""
    bridge, _caps = live_bridge_face_range
    control = YuNetDetector()

    async def detector_sees_a_face() -> bool:
        frame = bridge.camera.latest()
        if frame is None:
            return False
        return bool(await asyncio.to_thread(control.detect, frame.image, frame.ts))

    async def seen_by_the_detector(timeout: float) -> bool:
        deadline = asyncio.get_running_loop().time() + timeout
        while asyncio.get_running_loop().time() < deadline:
            if await detector_sees_a_face():
                return True
            await asyncio.sleep(0.1)
        return False

    async def scenario() -> tuple[list[PeopleReport], float | None]:
        assert await wait_for(lambda: bridge.faces.value.active, 5.0), (
            "the detection loop did not report active"
        )
        woken: list[PeopleReport] = []

        async def subscribe() -> None:
            async for report in bridge.people.changes(every=True):
                woken.append(report)

        subscriber = asyncio.create_task(subscribe())
        try:
            await asyncio.sleep(0)
            # Beyond the range: found by the detector, reported nowhere.
            face = range_face_scene.spawn(FAR_POS)
            assert await seen_by_the_detector(5.0), (
                "the control: the detector does not find the far portrait, so its "
                "absence from the reports proves nothing"
            )
            await asyncio.sleep(2.0)  # several times the confirmation of an arrival
            assert await detector_sees_a_face(), "the far portrait went out of sight"
            assert bridge.faces.value.active
            assert bridge.faces.value.faces == (), "a face beyond the range is reported"
            assert bridge.people.value.people == ()
            assert not any(r.arrived for r in woken), (
                "a person beyond the range arrived"
            )
            # Within it: an arrival.
            range_face_scene.place(face, NEAR_POS, duration=1.0)
            assert await wait_for(lambda: any(r.arrived for r in woken), 8.0), (
                "no arrival once the portrait came within the range"
            )
            await asyncio.sleep(0.5)
            near = bridge.people.value.people[0].face.distance_m
            # Back beyond it: a departure, and nobody in the frame's faces.
            range_face_scene.place(face, FAR_POS, duration=1.0)
            assert await wait_for(lambda: any(r.left for r in woken), 10.0), (
                "no departure once the portrait went back beyond the range"
            )
            assert await wait_for(lambda: bridge.faces.value.faces == (), 3.0)
            assert await detector_sees_a_face(), "the far portrait went out of sight"
        finally:
            subscriber.cancel()
            with suppress(asyncio.CancelledError):
                await subscriber
        return [r for r in woken if r.arrived or r.left], near

    changes, near = live_bridge_face_range.run(scenario())
    print(
        f"\n[e2e] range {MAX_DISTANCE_M} m: people changes "
        f"{[(r.arrived, r.left) for r in changes]}, arrived at {near} m"
    )
    assert len(changes) == 2, "one arrival and one departure, nothing else"
    (arrived,), departure = changes[0].arrived, changes[1].left
    assert departure == (PersonDeparture(arrived, "left"),)
    assert near is not None
    assert near < MAX_DISTANCE_M * (1.0 + MAX_DISTANCE_EXIT_SHARE)
