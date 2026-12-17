"""E2E tier — the bridge's head tracking over a live daemon (specs/motion/head_tracking.md,
specs/core/bridge.md "Attention / gaze", specs/motion/motion.md "Emotions through the
loop"): the head converges on the test scene's portrait and follows it, hands itself back
to the idle move when alone and re-engages, plays an emotion over tracking, and chooses
whom to follow among several portraits.

Gated on `camera` + `faces`: the viewer sim. The convergence kit — thresholds, the
sampler, the assertions — is `reachy_mini_bridge.testing.gaze`
(specs/testing/testing_support.md "Public surface").

Run explicitly (the viewer sim: the camera needs its GL context; headless the whole
module skips on `camera`):
    REACHY_MINI_E2E_SIM_VIEWER=1 uv run pytest tests-e2e/test_head_tracking.py -rs

Every test awaits the bridge through `live_bridge.run(...)`, the harness's one event
loop (specs/testing/testing_support.md "Public surface"); the daemon is the run's, the
bridge session this module's (specs/testing/testing.md "Daemon lifecycle")."""

from __future__ import annotations

import asyncio
import itertools
import math
import time
from collections.abc import Callable
from contextlib import suppress
from dataclasses import replace
from typing import Any

import pytest

from reachy_mini_bridge.bridge import ReachyMiniBridge
from reachy_mini_bridge.face_detection import TRACK_LOST_S, PeopleReport
from reachy_mini_bridge.head_tracking import (
    TRACKING_SWITCH_S,
    HeadTrackingReport,
)
from reachy_mini_bridge.motion import (
    BLEND_S,
    BREATH_REST_S,
    BREATH_S,
)
from reachy_mini_bridge.testing import LiveBridge
from reachy_mini_bridge.testing.gaze import (
    LATERAL_M,
    MOVE_THRESHOLD_DEG,
    NEUTRAL_THRESHOLD_DEG,
    Track,
    angle_from_neutral_deg,
    arm_tracking,
    assert_tracked,
    expected_yaw_deg,
    face_at,
    followed_face,
    head_on_base,
    sample_idle,
    track_onto,
    wait_for,
    yaw_pitch_deg,
)
from reachy_mini_bridge.testing.sim_scene import (
    DEFAULT_FACE_POS,
    DEFAULT_FACE_SIZE,
    FACE_QUAT,
    LOOKING_DOWN_FACE,
    TURNED_FACE,
    SimSceneClient,
)

# --- attention / gaze: tracking a face in the sim ---------------------------------------
#
# Runs where the harness probed `camera` (the viewer sim) and `faces` (the bridge's test
# scene, which every harness-spawned sim runs: specs/testing/sim_scene.md); skips elsewhere — the
# headless sim renders no camera, a robot has no scriptable face. The portrait plane goes
# through the real pipeline: rendered by the daemon, streamed to the client, found by the
# bridge's shipped detector on the camera feed (the `yunet` detector `live_bridge` configures,
# specs/vision/perception.md), and the bridge's own tracker aims the head
# (specs/motion/head_tracking.md). So these tests check how the head moves and where it settles:
# toward the face, past it once by a bounded amount and never oscillating, onto the yaw
# the face's position implies, with the tracked face at the image centre. Watch the
# viewer: the head turns onto the portrait, keeps breathing while it looks, follows it,
# and idles in full again once it is gone.
#
# `live_bridge` starts with detection and tracking off and `face_scene` turns both off
# after every test, so a tracking test starts by `arm_tracking`
# (reachy_mini_bridge.testing.gaze — the convergence kit every assertion here comes from):
# tracking on, with no aim held — which the tracker only reaches if the loop ticks it.


pytestmark = pytest.mark.requires("camera", "props:face")


def test_head_tracking_turns_onto_a_face_and_follows_it(
    live_bridge: LiveBridge, face_scene: SimSceneClient
) -> None:
    """specs/core/bridge.md "Attention / gaze": with tracking on, the head
    turns onto a face that appears ahead, then follows it 0.15 m to either side and back:
    each time toward the face, past it at most once by a bounded amount, settling at the
    yaw its position implies with the face at the image centre and the pitch unchanged.

    Tracks with **focus**: the head holds exactly on the aim, the idle move's head motion
    left out (its antennas kept), so the settled yaw and pitch read the tracker alone.
    Under the default composition breathing roams the head +-2 deg of yaw around the aim
    and a gliding face settled 3-4.5 deg short of its 5 deg tolerance; the other gaze
    tests keep the default and cover that path."""
    bridge, _caps = live_bridge

    async def scenario() -> list[Track]:
        await bridge.set_motors_state("enabled")
        await arm_tracking(bridge, focus=True)
        assert bridge.tracking.enabled, "arm_tracking turned tracking on"
        assert bridge.tracking_focus
        face = face_scene.spawn(DEFAULT_FACE_POS)
        tracks = [await track_onto(bridge, "face ahead", 0.0)]
        followed = bridge.head_tracking.value.track_id
        assert followed is not None and followed == tracks[0].face.track_id  # type: ignore[union-attr]
        # the report's frame is the one its faces were found in: the box crops the face
        report = bridge.faces.value
        assert report.frame is not None and report.frame_id == report.frame.frame_id
        x, y, w, h = (round(v) for v in report.faces[0].bbox)
        crop = report.frame.image[max(y, 0) : y + h, max(x, 0) : x + w]
        assert crop.size > 0 and crop.std() > 5.0  # a face, not a flat patch
        for lateral in (LATERAL_M, -LATERAL_M, 0.0):
            face_scene.place(face, face_at(lateral), duration=1.0)
            # A face that glides over 1 s is followed with a lag the head creeps out of
            # slowly; give the tail time before calling the head settled.
            tracks.append(
                await track_onto(
                    bridge,
                    f"face moved to y={lateral:+.2f} m",
                    lateral,
                    min_seconds=5.0,
                )
            )
        assert bridge.attention == "engaged"
        # one person throughout: the portrait kept its track_id while it moved
        assert bridge.head_tracking.value.track_id == followed
        return tracks

    first, *moves = live_bridge.run(scenario())
    assert_tracked(first)
    for track in moves:
        assert_tracked(track, pitch_ahead=first.pitch)


# Where the nose sits across each portrait not looking at the robot, as a fraction of the
# image's width from its left edge (YuNet on the bundled PNG): the tracker centres the
# nose, so the head settles on the nose's bearing, not the plane's centre.
_NOSE_ACROSS = {TURNED_FACE: 0.647, LOOKING_DOWN_FACE: 0.660}


def _nose_yaw_deg(person: str, lateral: float) -> float:
    """The yaw that looks at ``person``'s nose on a plane ``lateral`` metres to the side:
    the plane's width runs right-to-left as the camera sees it, so a nose right of the
    image's middle sits toward the robot's right (negative lateral)."""
    width = DEFAULT_FACE_SIZE[0]
    return expected_yaw_deg(lateral - (_NOSE_ACROSS[person] - 0.5) * width)


@pytest.mark.parametrize("person", [TURNED_FACE, LOOKING_DOWN_FACE])
def test_head_tracking_follows_someone_not_looking_at_the_robot(
    live_bridge: LiveBridge, face_scene: SimSceneClient, person: str
) -> None:
    """specs/testing/sim_scene.md "A pool of portraits": a person whose head is turned
    ~30° or tilted down is detected and followed like a frontal face — the head turns onto
    them to one side, then follows them to the other, the face centred each time. The
    tracker aims at the nose, which sits off the plane's centre on these photos (3 cm,
    about 4° at 0.45 m), so the expected yaw is the nose's. Tracks with focus, as the
    first test does."""
    bridge, _caps = live_bridge

    async def scenario() -> list[Track]:
        await bridge.set_motors_state("enabled")
        await arm_tracking(bridge, focus=True)
        face_scene.spawn(face_at(LATERAL_M), name=person)
        tracks = [
            await track_onto(
                bridge,
                f"{person} to one side",
                LATERAL_M,
                expected_yaw_deg=_nose_yaw_deg(person, LATERAL_M),
            )
        ]
        face_scene.place(person, face_at(-LATERAL_M), duration=1.0)
        tracks.append(
            await track_onto(
                bridge,
                f"{person} to the other side",
                -LATERAL_M,
                min_seconds=5.0,
                expected_yaw_deg=_nose_yaw_deg(person, -LATERAL_M),
            )
        )
        return tracks

    for track in live_bridge.run(scenario()):
        assert_tracked(track)


def test_attention_hands_the_head_back_and_reengages_on_the_face(
    live_bridge: LiveBridge, face_scene: SimSceneClient
) -> None:
    """specs/core/bridge.md "Attention": alone, the robot idles in full. Once the face has been
    gone for the tracker's loss timeout `attention` reads `watching`, the gaze layer
    fades out, and the head settles back near neutral, breathing. When a face comes back
    on the other side, attention re-engages and the head turns onto its new position."""
    bridge, _caps = live_bridge
    robot: Any = bridge.robot

    async def scenario() -> tuple[Track, float, float, str | None, Track]:
        await bridge.set_motors_state("enabled")
        await arm_tracking(bridge)
        face = face_scene.spawn(face_at(LATERAL_M))
        assert await wait_for(lambda: bridge.attention == "engaged", 6.0)
        first = await track_onto(bridge, "engaged on the face", LATERAL_M)
        face_scene.despawn(face)
        hand_back = TRACK_LOST_S + BLEND_S + 4.0
        assert await wait_for(lambda: bridge.attention == "watching", hand_back), (
            f"attention still {bridge.attention!r} {hand_back:.0f}s after the face left"
        )
        # long enough to always contain a whole breath, wherever the sample starts;
        # `settled` is the mean over that window, since the idle move roams
        z_range, settled = await sample_idle(robot, BREATH_S + BREATH_REST_S[1] + 1.0)
        face_scene.spawn(face_at(-LATERAL_M))
        reengaged = await wait_for(lambda: bridge.attention == "engaged", 8.0)
        again = await track_onto(
            bridge, "re-engaged on the face's new position", -LATERAL_M
        )
        return first, settled, z_range, bridge.attention if reengaged else None, again

    first, settled, z_range, attention, again = live_bridge.run(scenario())
    assert_tracked(first)
    print(
        f"\n[e2e] settled {settled:.1f} deg from neutral on average while alone, "
        f"breathing z "
        f"range {z_range:.4f} m, attention after the face returned: {attention!r}"
    )
    assert settled <= NEUTRAL_THRESHOLD_DEG, (
        f"head did not settle back into the idle move once alone ({settled:.1f} deg "
        "from neutral on average, the face was at "
        f"{abs(expected_yaw_deg(LATERAL_M)):.1f})"
    )
    assert z_range >= 0.002, "the head is not breathing after the hand-back"
    assert attention == "engaged", "attention did not re-engage once the face came back"
    assert_tracked(again)


@pytest.mark.requires("motion")
def test_emotion_plays_over_tracking_and_the_head_returns_to_the_face(
    live_bridge: LiveBridge,
    face_scene: SimSceneClient,
    emotions_library: None,
) -> None:
    """specs/motion/motion.md "Emotions through the loop": an emotion under full-weight tracking
    plays as recorded (the motion loop leaves the gaze layer out of a primary) — the head
    moves through the choreography rather than staying pinned toward the face — and once
    the move ends the layer fades back in and the head turns back onto the still-visible
    face, attention engaged."""
    bridge, _caps = live_bridge
    robot: Any = bridge.robot

    async def scenario() -> tuple[str, float, Track]:
        await bridge.set_motors_state("enabled")
        await arm_tracking(bridge)
        face_scene.spawn(face_at(LATERAL_M))
        assert await wait_for(lambda: bridge.attention == "engaged", 6.0)
        await track_onto(bridge, "before the emotion", LATERAL_M)
        names = await bridge.list_emotions()
        assert names, "emotions library loaded but empty"
        emotion = names[0]  # the short move test_play_emotion_plays_a_real_move plays
        angles: list[float] = []

        async def sample_during_move() -> None:
            while True:
                pose = await asyncio.to_thread(robot.get_current_head_pose)
                angles.append(angle_from_neutral_deg(pose))
                await asyncio.sleep(0.05)

        sampler = asyncio.create_task(sample_during_move())
        try:
            await bridge.play_emotion(emotion)
        finally:
            sampler.cancel()
        move_excursion = (max(angles) - min(angles)) if len(angles) > 1 else 0.0
        after = await track_onto(bridge, "after the emotion", LATERAL_M)
        return emotion, move_excursion, after

    emotion, move_excursion, after = live_bridge.run(scenario())
    print(
        f"\n[e2e] {emotion!r} under tracking: head moved {move_excursion:.1f} deg through "
        "the choreography"
    )
    assert move_excursion >= MOVE_THRESHOLD_DEG, (
        f"the emotion barely moved the head ({move_excursion:.1f} deg) — it may not have played"
    )
    assert_tracked(after)
    assert bridge.attention == "engaged"


# A portrait high enough that `downcast1` — the head down 22.5 deg for most of its 5.9 s —
# takes it out of the eye camera's view: the camera sits about 0.27 m up in the scene
# (a portrait at 0.32 m reads 7 deg above its axis, measured 2026-11-04), its vertical
# half field of view about 34 deg as streamed, so a face 0.19 m above the camera at
# 0.45 m — 23 deg up, within the tilt limit's 25 deg — is 46 deg off the axis once the
# head is down. The sim's field of view is wider than the Lite's, where 24 of the
# library's 85 recordings take a standing person out of view for the loss time.
HIGH_FACE_POS = (DEFAULT_FACE_POS[0], 0.0, 0.46)
AWAY_EMOTION = "downcast1"


def test_an_emotion_that_turns_the_head_away_keeps_the_person(
    live_bridge: LiveBridge,
    face_scene: SimSceneClient,
    emotions_library: None,
) -> None:
    """specs/motion/head_tracking.md "Whom the head follows", specs/vision/perception.md
    "Tracks": the move takes the portrait out of the camera's view for longer than
    the miss window (`TRACK_LOST_S`), with detection running on — the faces report
    empties — yet the tracker neither hands the head back nor loses the person's track:
    engaged throughout with nothing published, the same `track_id` after the move, and
    the head back up on the portrait. The person stays present on `bridge.people`:
    no departure and no arrival published through the move (specs/vision/perception.md
    "The people present")."""
    bridge, _caps = live_bridge

    async def scenario() -> tuple[
        int | None, int | None, list[HeadTrackingReport], int, float
    ]:
        await bridge.set_motors_state("enabled")
        await arm_tracking(bridge)
        face_scene.spawn(HIGH_FACE_POS)
        assert await wait_for(lambda: bridge.attention == "engaged", 6.0)
        await asyncio.sleep(3.0)  # the head settles, looking up at it
        before = bridge.head_tracking.value.track_id
        names = await bridge.list_emotions()
        assert AWAY_EMOTION in names, f"{AWAY_EMOTION!r} not in the emotions library"
        empties = 0
        samples: list[tuple[float, float | None]] = []  # (head pitch, the face's y)
        rest = await asyncio.to_thread(bridge.robot.get_current_head_pose)
        print(
            f"\n[e2e] head at rest on the portrait: z {rest[2, 3]:.3f} m, "
            f"pitch {yaw_pitch_deg(rest)[1]:.1f} deg"
        )

        async def watch_faces() -> None:
            nonlocal empties
            while True:
                faces = bridge.faces.value.faces
                pose = await asyncio.to_thread(bridge.robot.get_current_head_pose)
                samples.append((yaw_pitch_deg(pose)[1], faces[0].y if faces else None))
                if not faces:
                    empties += 1
                await asyncio.sleep(0.1)

        assert await wait_for(lambda: bool(bridge.people.value.people), 3.0)

        async def watch_people() -> None:
            async for report in bridge.people.changes(every=True):
                people_woken.append(report)

        watcher = asyncio.create_task(watch_faces())
        people_watcher = asyncio.create_task(watch_people())
        changes = _Changes(bridge)
        try:
            await bridge.play_emotion(AWAY_EMOTION)
        finally:
            watcher.cancel()
            with suppress(asyncio.CancelledError):
                await watcher
        pitches = [p for p, _ in samples]
        print(
            f"[e2e] during the move: head pitch {min(pitches):.1f}..{max(pitches):.1f} "
            f"deg, the faces report empty on {empties} of {len(samples)} samples"
        )
        await asyncio.sleep(2.0)  # the gaze fades back in, the head returns
        await changes.stop()
        people_watcher.cancel()
        with suppress(asyncio.CancelledError):
            await people_watcher
        present.extend(p.track_id for p in bridge.people.value.people)
        pitch_after = yaw_pitch_deg(
            await asyncio.to_thread(bridge.robot.get_current_head_pose)
        )[1]
        return (
            before,
            bridge.head_tracking.value.track_id,
            changes.woken,
            empties,
            pitch_after,
        )

    people_woken: list[PeopleReport] = []
    present: list[int] = []
    before, after, woken, empties, pitch_after = live_bridge.run(scenario())
    print(
        f"[e2e] {AWAY_EMOTION!r} over a high portrait: track {before} -> {after}; "
        f"head pitch after {pitch_after:.1f} deg"
    )
    assert empties >= int(TRACK_LOST_S / 0.1)  # out of view longer than the loss time
    assert woken == []  # engaged on the same person throughout
    assert before is not None and after == before
    assert people_woken == []  # present throughout: no departure, no re-arrival
    assert present == [before]
    assert bridge.attention == "engaged"
    assert pitch_after < -10.0  # looking up at it again (pitch negative is up)


# --- the base toward the person (specs/motion/motion.md "The body yaw") ------------------

# A face this far to the side at the default distance implies 33.7° of yaw: past the
# default deadband (20°), so the base turns onto it; the ±0.15 m of the other tests
# (18.4°) stays inside it, and their base stays on the front.
FAR_LATERAL_M = 0.30
# The sim's base servo follows a step in under a second; the ease takes about 2.5 s to
# settle within a degree, and the body yaw is read from the physics.
BASE_SETTLE_S = 12.0
BASE_TOLERANCE_DEG = 5.0


async def _base_near(robot: Any, yaw_deg: float, timeout: float) -> float:
    """Wait until the base the robot reports is within ``BASE_TOLERANCE_DEG`` of
    ``yaw_deg``; returns where it is."""
    base = math.nan

    def near() -> bool:
        nonlocal base
        _pose, base = head_on_base(robot)
        return abs(base - yaw_deg) < BASE_TOLERANCE_DEG

    await wait_for(near, timeout)
    return base


def test_the_base_turns_onto_a_face_far_to_one_side_and_stays_after_it_leaves(
    live_bridge: LiveBridge, face_scene: SimSceneClient
) -> None:
    """specs/motion/motion.md "The body yaw": a portrait past the deadband turns the base
    onto it — the head on the face in the world, square on the base — the base stays
    where the person was once they have left, the head at rest on it, and eases back
    to the front once the hold is over (shortened here to nothing)."""
    bridge, _caps = live_bridge
    robot: Any = bridge.robot
    expected = expected_yaw_deg(FAR_LATERAL_M)

    async def scenario() -> tuple[Track, float, float, float, float, float, float]:
        await bridge.set_motors_state("enabled")
        await arm_tracking(bridge)
        face = face_scene.spawn(face_at(FAR_LATERAL_M))
        assert await wait_for(lambda: bridge.attention == "engaged", 6.0)
        track = await track_onto(bridge, "far to the left", FAR_LATERAL_M)
        base = await _base_near(robot, expected, BASE_SETTLE_S)
        sent = bridge.body_yaw_deg
        relative, _ = await asyncio.to_thread(head_on_base, robot)
        square = yaw_pitch_deg(relative)[0]
        face_scene.despawn(face)
        hand_back = TRACK_LOST_S + BLEND_S + 4.0
        assert await wait_for(lambda: bridge.attention == "watching", hand_back)
        await asyncio.sleep(2.0)  # the gaze layer faded out onto the idle move
        _z_range, at_rest = await sample_idle(robot, 3.0)
        held = bridge.body_yaw_deg
        await bridge.set_base_following(replace(bridge.base_following, hold_s=0.0))
        front = await _base_near(robot, 0.0, BASE_SETTLE_S)
        return track, base, sent, square, at_rest, held, front

    track, base, sent, square, at_rest, held, front = live_bridge.run(scenario())
    print(
        f"\n[e2e] base: turned to {base:+.1f} deg (sent {sent:+.1f}, expected "
        f"{expected:+.1f}), head {square:+.1f} deg off the base once there; after the "
        f"face left: {at_rest:.1f} deg from rest on the base on average, base held at "
        f"{held:+.1f}; back to {front:+.1f} once the hold was over"
    )
    assert_tracked(track)
    assert base == pytest.approx(expected, abs=BASE_TOLERANCE_DEG)
    assert sent == pytest.approx(expected, abs=BASE_TOLERANCE_DEG)
    assert abs(square) < BASE_TOLERANCE_DEG  # the head square on the base once there
    assert held == pytest.approx(sent, abs=1.0)  # the base stays where the person was
    assert (
        at_rest <= NEUTRAL_THRESHOLD_DEG
    )  # the head at rest on the base, not on the front
    assert abs(front) < BASE_TOLERANCE_DEG


# --- whom the head follows, with several portraits (specs/motion/head_tracking.md "Whom the
# head follows", specs/testing/sim_scene.md "The testing harness") ---------------------------
#
# Portraits from the test scene's pool: near at 0.35 m and far at 0.60 m give the size
# difference, ±0.15 m to either side. Portraits that must be in view together are spawned
# with tracking off and tracking started once both are reported, so the choice is made
# with both there. Each asserts through `bridge.head_tracking` and the head's yaw.

NEAR_X, FAR_X = 0.35, 0.60
FACE_Z = DEFAULT_FACE_POS[2]


def _yaw_to(x: float, y: float) -> float:
    return math.degrees(math.atan2(y, x))


class _Changes:
    """Records what `bridge.head_tracking.changes()` wakes on while it runs."""

    def __init__(self, bridge: ReachyMiniBridge) -> None:
        self.woken: list[HeadTrackingReport] = []
        self._task = asyncio.create_task(self._run(bridge))

    async def _run(self, bridge: ReachyMiniBridge) -> None:
        async for report in bridge.head_tracking.changes():
            self.woken.append(report)

    async def stop(self, settle: float = 0.2) -> None:
        """Let a report published just before this call reach the subscriber (a poll of
        `.value` can see it a loop turn earlier), then end the recording."""
        await asyncio.sleep(settle)
        self._task.cancel()
        with suppress(asyncio.CancelledError):
            await self._task


# How much of the tracker's switch time the hold test hides the face for; the rest is
# for the sim to show it again and the detector to see it before the switch would come.
HIDDEN_FRACTION = 0.3


def _followed_centred(bridge: ReachyMiniBridge) -> bool:
    """The tracker follows a face that is in view, and the head is on it."""
    face = followed_face(bridge)
    return face is not None and abs(face.x) < 0.2


async def _both_in_view(bridge: ReachyMiniBridge, count: int = 2) -> None:
    """Until ``count`` faces are in view and each is a person — confirmed, so the tracker
    may follow it and a caller pin it. Polls the values: a face returning within the
    absence window is a silent `update`, which `wait_for` would not see."""
    deadline = time.perf_counter() + 5.0

    def ready() -> bool:
        faces = bridge.faces.value
        people = {u.track_id for u in bridge.people.value.people if u.seen}
        return (
            faces.active
            and len(faces.faces) == count
            and all(f.track_id in people for f in faces.faces)
        )

    while not ready():
        assert time.perf_counter() < deadline, (
            f"not {count} people in view after 5 s: {bridge.faces.value.faces}"
        )
        await asyncio.sleep(0.05)


async def _until(predicate: Callable[[], bool], timeout: float) -> float:
    """Seconds until `predicate` held (an AssertionError past `timeout`)."""
    started = time.perf_counter()
    while not predicate():
        assert time.perf_counter() - started < timeout, "condition not met in time"
        await asyncio.sleep(0.05)
    return time.perf_counter() - started


async def _prepare(bridge: ReachyMiniBridge) -> None:
    await bridge.set_motors_state("enabled")
    await bridge.set_face_detection(True)


def test_the_head_follows_the_biggest_of_two_faces(
    live_bridge: LiveBridge, face_scene: SimSceneClient
) -> None:
    bridge, _caps = live_bridge

    async def scenario() -> tuple[Track, list[tuple[int | None, float]], int | None]:
        await _prepare(bridge)
        face_scene.spawn((FAR_X, -LATERAL_M, FACE_Z))
        face_scene.spawn((NEAR_X, LATERAL_M, FACE_Z))
        await _both_in_view(bridge)
        await bridge.start_head_tracking()
        track = await track_onto(
            bridge,
            "the nearer of two faces",
            LATERAL_M,
            expected_yaw_deg=_yaw_to(NEAR_X, LATERAL_M),
        )
        # The followed face as the detector reports it now: on the runner the detector
        # flickers on the oblique portraits, and a dropped track comes back under a new
        # id, so the face is identified by its size here, never by an id read earlier.
        followed = bridge.head_tracking.value.track_id
        deadline = time.perf_counter() + 2.0
        while time.perf_counter() < deadline and followed not in {
            f.track_id for f in bridge.faces.value.faces
        }:
            await asyncio.sleep(0.05)
            followed = bridge.head_tracking.value.track_id
        faces = [(f.track_id, f.size) for f in bridge.faces.value.faces]
        return track, faces, followed

    track, faces, followed = live_bridge.run(scenario())
    assert_tracked(track)  # the head settled on the nearer face's bearing
    print(f"\n[e2e] followed {followed}, faces (id, size) {faces}")
    assert followed is not None
    sizes = dict(faces)
    assert followed in sizes, f"the followed face {followed} is not in {faces}"
    assert sizes[followed] == max(sizes.values()), (
        f"followed {followed}, not the biggest of {faces}"
    )


def test_a_nearer_face_arriving_does_not_take_the_head(
    live_bridge: LiveBridge, face_scene: SimSceneClient
) -> None:
    bridge, _caps = live_bridge
    far_yaw = _yaw_to(FAR_X, -LATERAL_M)

    async def scenario() -> tuple[Track, Track, int | None, int | None, list[Any]]:
        await _prepare(bridge)
        face_scene.spawn((FAR_X, -LATERAL_M, FACE_Z))
        await bridge.start_head_tracking()
        # The head starts where the previous test left it, up to 40 deg from this face:
        # about 2.5 s of turn, then the 2 s the settled yaw is averaged over.
        first = await track_onto(
            bridge,
            "the far face, alone",
            -LATERAL_M,
            expected_yaw_deg=far_yaw,
            min_seconds=4.5,
        )
        followed = bridge.head_tracking.value.track_id
        changes = _Changes(bridge)
        face_scene.spawn((NEAR_X, LATERAL_M, FACE_Z))
        await _both_in_view(bridge)
        await asyncio.sleep(TRACKING_SWITCH_S + 2.0)
        after = await track_onto(
            bridge,
            "still the far face, a nearer one beside it",
            -LATERAL_M,
            expected_yaw_deg=far_yaw,
            min_seconds=1.0,
        )
        await changes.stop()
        return (
            first,
            after,
            followed,
            bridge.head_tracking.value.track_id,
            changes.woken,
        )

    first, after, followed, still, woken = live_bridge.run(scenario())
    assert_tracked(first)
    assert_tracked(after)
    assert still == followed and woken == []


def test_a_face_hidden_briefly_is_waited_for_and_followed_again(
    live_bridge: LiveBridge, face_scene: SimSceneClient
) -> None:
    """The hold: the followed face gone for a third of the switch time, the head holds
    toward where it was — not turning to the other face — and follows it again, same
    track_id, with nothing published on `bridge.head_tracking` meanwhile. The rest of
    the switch time is the sim's to show the face again and the detector's to see it
    (0.2 s on a Mac's viewer sim, longer on a CI runner); the gap the bridge saw is
    printed beside the switch time."""
    bridge, _caps = live_bridge
    robot: Any = bridge.robot

    async def scenario() -> tuple[
        float, list[float], int | None, int | None, list[Any], float
    ]:
        await _prepare(bridge)
        # The scene's faces stand about 0.4 m from the camera, on the personal space's
        # default boundary, where the distance's frame-to-frame noise can carry the
        # followed person in at any moment and publish it; the boundary is moved well
        # inside for this test, whose claim is that nothing changes while the face hides.
        space = bridge.tracking.personal_space
        await bridge.set_tracking(
            replace(bridge.tracking, personal_space=replace(space, distance_m=0.2))
        )
        try:
            return await _hold_scenario(bridge, robot, face_scene)
        finally:
            await bridge.set_tracking(replace(bridge.tracking, personal_space=space))

    async def _hold_scenario(
        bridge: ReachyMiniBridge, robot: Any, face_scene: SimSceneClient
    ) -> tuple[float, list[float], int | None, int | None, list[Any], float]:
        await bridge.start_head_tracking()
        followed_name = face_scene.spawn(face_at(LATERAL_M))
        await track_onto(bridge, "the first face", LATERAL_M)
        face_scene.spawn(face_at(-LATERAL_M))
        await _both_in_view(bridge)
        # The followed id is read once the tracker follows a face in view, centred on
        # it. A track re-created under a new id (a detector flicker) leaves the tracker
        # holding toward the stale id with its switch clock already running, and the
        # hold this test measures would be half consumed before the face is hidden.
        await _until(lambda: _followed_centred(bridge), 3.0)
        followed = bridge.head_tracking.value.track_id
        before, _ = yaw_pitch_deg(await asyncio.to_thread(robot.get_current_head_pose))
        changes = _Changes(bridge)
        gone_at = time.perf_counter()
        face_scene.despawn(followed_name)
        yaws: list[float] = []
        deadline = time.perf_counter() + TRACKING_SWITCH_S * HIDDEN_FRACTION
        while time.perf_counter() < deadline:
            pose = await asyncio.to_thread(robot.get_current_head_pose)
            yaws.append(yaw_pitch_deg(pose)[0])
            await asyncio.sleep(0.05)
        again = face_scene.spawn(face_at(LATERAL_M))
        assert again == followed_name  # the pool hands the same portrait back
        await _both_in_view(bridge)
        gap = time.perf_counter() - gone_at  # how long the bridge saw one face
        await asyncio.sleep(1.0)
        await changes.stop()
        return (
            before,
            yaws,
            followed,
            bridge.head_tracking.value.track_id,
            changes.woken,
            gap,
        )

    before, yaws, followed, after, woken, gap = live_bridge.run(scenario())
    print(
        f"\n[e2e] hold: yaw {before:+.1f} deg before, "
        f"{min(yaws):+.1f}..{max(yaws):+.1f} while the face was gone; the bridge saw "
        f"one face for {gap:.2f} s (the switch comes at {TRACKING_SWITCH_S:.1f} s)"
    )
    # The evidence a failure needs: a head that left the face either switched (a change
    # naming another id — the hold already consumed by detection flicker) or followed
    # its id onto another face (no change, the same id).
    print(
        f"[e2e] followed {followed}, at the end {after}, changes "
        f"{[(r.attention, r.track_id) for r in woken]}"
    )
    assert all(abs(y - before) < 3.0 for y in yaws), "the head left the vanished face"
    assert after == followed and woken == []


def test_a_face_gone_for_good_hands_over_to_the_other_then_the_head_is_released(
    live_bridge: LiveBridge, face_scene: SimSceneClient
) -> None:
    """The switch, then the loss: the followed face despawned, the head holds for about
    `TRACKING_SWITCH_S`, then follows the other face (one change naming it) and turns
    onto it; that one despawned too, attention reads `watching` once its person has left (`TRACK_LOST_S`)."""
    bridge, _caps = live_bridge

    async def scenario() -> tuple[
        float, Track, int, int, list[Any], float, tuple[Any, Any]
    ]:
        await _prepare(bridge)
        await bridge.start_head_tracking()
        first = face_scene.spawn(face_at(LATERAL_M))
        await track_onto(bridge, "the first face", LATERAL_M)
        followed = bridge.head_tracking.value.track_id
        second = face_scene.spawn(face_at(-LATERAL_M))
        await _both_in_view(bridge)
        other = next(f for f in bridge.faces.value.faces if f.track_id != followed)
        changes = _Changes(bridge)
        face_scene.despawn(first)
        switched_after = await _until(
            lambda: bridge.head_tracking.value.track_id == other.track_id,
            TRACKING_SWITCH_S + 3.0,
        )
        track = await track_onto(bridge, "switched to the other face", -LATERAL_M)
        face_scene.despawn(second)
        lost_after = await _until(
            lambda: bridge.head_tracking.value.attention == "watching",
            TRACK_LOST_S + 3.0,
        )
        await changes.stop()
        # What the detector and the tracker hold at the end — the evidence when a face
        # shows up after both portraits are gone (a phantom seen once on a CI runner).
        final = (bridge.head_tracking.value, bridge.faces.value)
        return (
            switched_after,
            track,
            followed,
            other.track_id,
            changes.woken,
            lost_after,
            final,
        )

    switched_after, track, followed_id, other_id, woken, lost_after, final = (
        live_bridge.run(scenario())
    )
    print(
        f"\n[e2e] switched after {switched_after:.2f} s, released after {lost_after:.2f} s"
    )
    print(f"[e2e] at the end: tracking {final[0]}, faces {final[1]}")
    assert_tracked(track)
    assert switched_after >= TRACKING_SWITCH_S - 0.2  # the head waited first
    states = [(r.attention, r.track_id) for r in woken]
    print(f"[e2e] head tracking changes: {states}")
    # changes on the first face before its despawn reached the tracker (its personal
    # space, entered or left at the boundary) come first; then the other face, the
    # release last; between them only re-engagements — the detector may re-identify the
    # portrait under a new track_id while the head sweeps across it, and the tracker
    # then waits and switches to it, as it should
    states = list(itertools.dropwhile(lambda s: s == ("engaged", followed_id), states))
    assert states[0] == ("engaged", other_id)
    assert states[-1] == ("watching", None)
    assert all(attention == "engaged" for attention, _ in states[:-1])
    assert lost_after >= TRACK_LOST_S - 0.2


def test_a_pinned_face_is_followed_and_its_loss_leaves_the_other_face_alone(
    live_bridge: LiveBridge, face_scene: SimSceneClient
) -> None:
    """A pinned face (specs/motion/head_tracking.md "A pinned face"): the caller pins the
    farther, smaller of two portraits, and the head converges on it — not on the nearer
    one the automatic target would take; despawned, the pin ends in the loss, the head
    is released, and the nearer face, still in view, is not acquired."""
    bridge, _caps = live_bridge

    async def scenario() -> tuple[
        Track, int, HeadTrackingReport, HeadTrackingReport, float, list[Any]
    ]:
        await _prepare(bridge)
        far = face_scene.spawn((FAR_X, -LATERAL_M, FACE_Z))
        face_scene.spawn((NEAR_X, LATERAL_M, FACE_Z))
        await _both_in_view(bridge)
        pinned = min(bridge.faces.value.faces, key=lambda f: f.size).track_id
        await bridge.start_head_tracking(track_id=pinned)
        track = await track_onto(
            bridge,
            "the far face, pinned",
            -LATERAL_M,
            expected_yaw_deg=_yaw_to(FAR_X, -LATERAL_M),
            min_seconds=4.5,
        )
        engaged = bridge.head_tracking.value
        changes = _Changes(bridge)
        face_scene.despawn(far)
        lost_after = await _until(
            lambda: bridge.head_tracking.value.attention == "watching",
            TRACK_LOST_S + 3.0,
        )
        await asyncio.sleep(TRACKING_SWITCH_S + 1.0)  # the nearer face stays in view
        await changes.stop()
        return (
            track,
            pinned,
            engaged,
            bridge.head_tracking.value,
            lost_after,
            changes.woken,
        )

    track, pinned, engaged, end, lost_after, woken = live_bridge.run(scenario())
    print(
        f"\n[e2e] pinned {pinned}; released after {lost_after:.2f} s; changes "
        f"{[(r.attention, r.track_id, r.pinned_track_id) for r in woken]}"
    )
    assert_tracked(track)
    assert (engaged.track_id, engaged.pinned_track_id) == (pinned, pinned)
    assert (end.attention, end.track_id, end.pinned_track_id) == (
        "watching",
        None,
        pinned,
    )
    assert [(r.attention, r.track_id) for r in woken] == [("watching", None)]


# --- the posture (specs/motion/head_tracking.md "The posture") ---------------------------
#
# The life-size portraits (specs/testing/sim_scene.md "Geometry") read their true distance,
# so the personal space and the lean are measured in the sim as they would be in front
# of a person. The eye camera sits ~0.044 m forward of the head's centre at neutral, at
# the portraits' height: a portrait at x metres is ~x - 0.044 m from it.

_EYE_FORWARD_M = 0.044


def _head_x_mm(robot: Any) -> float:
    return float(robot.get_current_head_pose()[0, 3]) * 1000.0


def _head_roll_deg(robot: Any) -> float:
    from scipy.spatial.transform import Rotation

    pose = robot.get_current_head_pose()
    return float(Rotation.from_matrix(pose[:3, :3]).as_euler("ZYX", degrees=True)[2])


def _rolled_face_quat(roll_deg: float) -> tuple[float, float, float, float]:
    """The portrait's orientation turned ``roll_deg`` about world x, (w, x, y, z): a
    positive roll leans its top toward world -y, the robot's right."""
    from scipy.spatial.transform import Rotation

    w, x, y, z = FACE_QUAT
    turned = Rotation.from_euler("x", roll_deg, degrees=True) * Rotation.from_quat(
        [x, y, z, w]
    )
    qx, qy, qz, qw = turned.as_quat()
    return (float(qw), float(qx), float(qy), float(qz))


def test_the_face_report_reads_a_portrait_s_distance(
    live_bridge: LiveBridge, face_scene: SimSceneClient
) -> None:
    """specs/vision/perception.md "The face report": `distance_m`, from the face's
    size through the sim camera's pinhole against the detector's box height, reads the
    life-size portrait's distance from the eye camera within a tenth."""
    bridge, _caps = live_bridge

    async def scenario() -> list[tuple[float, float]]:
        await bridge.set_idle(
            "hold"
        )  # the camera still: the distance is the geometry's
        await bridge.set_face_detection(True)
        readings: list[tuple[float, float]] = []
        face = face_scene.spawn((0.35, 0.0, DEFAULT_FACE_POS[2]))
        for distance in (0.35, 0.45, 0.60):
            face_scene.place(face, (distance, 0.0, DEFAULT_FACE_POS[2]))
            await asyncio.sleep(1.0)
            seen: list[float] = []
            deadline = time.perf_counter() + 2.0
            while time.perf_counter() < deadline:
                faces = bridge.faces.value.faces
                if len(faces) == 1 and faces[0].distance_m is not None:
                    seen.append(faces[0].distance_m)
                await asyncio.sleep(0.1)
            assert seen, f"no face reported at {distance} m"
            readings.append((distance - _EYE_FORWARD_M, sorted(seen)[len(seen) // 2]))
        await bridge.set_idle("breathing")
        return readings

    readings = live_bridge.run(scenario())
    print(f"distance (true, read): {readings}")
    for true, read in readings:
        assert read == pytest.approx(true, rel=0.10)


def test_the_head_leans_toward_a_face_and_steps_back_from_one_too_close(
    live_bridge: LiveBridge, face_scene: SimSceneClient
) -> None:
    """specs/motion/head_tracking.md "The offset": a face beyond the personal space
    draws the head `lean_mm` forward; brought inside it, it pushes the head back by the
    share of `max_back_mm` its intrusion into the span gives, read from the distance the
    bridge reports. Tracks with focus, so the head's x reads the posture alone."""
    bridge, _caps = live_bridge
    robot = bridge.robot
    tracking = bridge.tracking
    lean = tracking.approach.lean_mm
    space = tracking.personal_space

    async def scenario() -> tuple[float, float, float, float, float, bool, bool, float]:
        await bridge.set_motors_state("enabled")
        await bridge.set_idle("hold")
        neutral = await asyncio.to_thread(_head_x_mm, robot)
        await arm_tracking(bridge, focus=True)
        face = face_scene.spawn((0.65, 0.0, DEFAULT_FACE_POS[2]))
        assert await wait_for(lambda: bridge.attention == "engaged", 5.0)
        await asyncio.sleep(6.0)  # the lean eases in over its time constant
        far = await asyncio.to_thread(_head_x_mm, robot)
        far_offset = bridge.head_tracking.value.offset_mm
        far_inside = bridge.head_tracking.value.in_personal_space
        face_scene.place(face, (0.28, 0.0, DEFAULT_FACE_POS[2]), duration=1.0)
        await asyncio.sleep(8.0)
        near = await asyncio.to_thread(_head_x_mm, robot)
        near_offset = bridge.head_tracking.value.offset_mm
        near_inside = bridge.head_tracking.value.in_personal_space
        followed = bridge.head_tracking.value.track_id
        seen = [f for f in bridge.faces.value.faces if f.track_id == followed]
        assert seen and seen[0].distance_m is not None
        await bridge.set_idle("breathing")
        return (
            neutral,
            far,
            far_offset,
            near,
            near_offset,
            far_inside,
            near_inside,
            seen[0].distance_m,
        )

    neutral, far, far_offset, near, near_offset, far_inside, near_inside, distance = (
        live_bridge.run(scenario())
    )
    intrusion = min(1.0, max(0.0, space.distance_m - distance) / space.span_m)
    expected_near = lean - space.max_back_mm * intrusion
    # the personal space event (specs/motion/head_tracking.md): out far, in near
    assert (far_inside, near_inside) == (False, True)
    print(
        f"head x: neutral {neutral:+.1f} mm, far {far:+.1f} mm (offset "
        f"{far_offset:+.1f}), near {near:+.1f} mm (offset {near_offset:+.1f}, "
        f"{distance:.3f} m away, expected {expected_near:+.1f})"
    )
    assert far_offset == pytest.approx(lean, abs=1.0)
    assert intrusion > 0.5  # well inside: the retreat outweighs the lean
    assert near_offset == pytest.approx(expected_near, abs=2.0)
    assert far - neutral == pytest.approx(lean, abs=4.0)
    assert near - neutral == pytest.approx(expected_near, abs=4.0)


def test_the_head_mirrors_a_tilted_portrait(
    live_bridge: LiveBridge, face_scene: SimSceneClient
) -> None:
    """specs/motion/head_tracking.md "The mirrored roll": a portrait leaning its top
    toward the robot's right makes the head lean toward its own right too — the eye lines
    parallel — read in the world against the frame's head pose, so the head's own roll
    does not cancel the reading. Near the robot, where YuNet reads a third to a half of a
    rendered portrait's roll at the default width (specs/testing/sim_scene.md "Geometry"),
    on the near-upright `face_2` (the bundled Armstrong photo carries a tilt of its own,
    about -4°, which would cancel part of this one)."""
    bridge, _caps = live_bridge
    robot = bridge.robot

    async def scenario() -> tuple[float, float, float]:
        await bridge.set_motors_state("enabled")
        await bridge.set_idle("hold")
        await arm_tracking(bridge, focus=True)
        face_scene.spawn(
            (0.28, 0.0, DEFAULT_FACE_POS[2]), _rolled_face_quat(25.0), name="face_2"
        )
        assert await wait_for(lambda: bridge.attention == "engaged", 5.0)
        await asyncio.sleep(6.0)
        read = bridge.faces.value.faces[0].roll if bridge.faces.value.faces else None
        mirrored = bridge.head_tracking.value.roll_deg
        actual = await asyncio.to_thread(_head_roll_deg, robot)
        await bridge.set_idle("breathing")
        return math.degrees(read or 0.0), mirrored, actual

    read, mirrored, actual = live_bridge.run(scenario())
    print(f"image roll {read:+.1f}°, mirrored {mirrored:+.1f}°, head {actual:+.1f}°")
    assert mirrored > 4.0  # toward the robot's right, past the deadband
    assert actual == pytest.approx(mirrored, abs=3.0)
