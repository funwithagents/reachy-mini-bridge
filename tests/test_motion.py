"""Functional tests for the motion loop (specs/motion/motion.md).

Plain-function tests for the moves and the blend helper; ``MotionSession`` tests drive
it on a bare ``FakeReachyMini`` at real time (the loop runs the same way on both
backends), so timings stay tight but real.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import functools
import itertools
import logging
import math
import random
import threading
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
import websockets.exceptions
from reachy_mini.motion.move import Move
from scipy.spatial.transform import Rotation

from reachy_mini_bridge.config import BaseFollowingSettings
from reachy_mini_bridge.errors import BridgeError
from reachy_mini_bridge.fake_reachy_mini import FakeReachyMini
from reachy_mini_bridge.motion import (
    ANTENNA_FLICK_MAX_RAD,
    ANTENNA_MAX_RAD,
    ANTENNA_MIN_RAD,
    ANTENNA_OUTWARD,
    BLEND_S,
    BODY_YAW_EASE_TAU_S,
    BODY_YAW_EXIT_S,
    BREATH_REST_S,
    BREATH_S,
    BREATH_Z_M,
    BREATHING_GAZE_ROTATION_SCALE,
    CONTROL_HZ,
    FULL_SHARES,
    GAZE_HISTORY_S,
    HEAD_PITCH_RAD,
    HEAD_ROLL_RAD,
    HEAD_YAW_RAD,
    NEUTRAL,
    NEUTRAL_ANTENNAS,
    NEUTRAL_BODY_YAW,
    NEUTRAL_HEAD,
    REACH_RECOVER_PER_S,
    ROAM_MIN_TRAVEL_FRACTION,
    BreathingMove,
    GazeAim,
    HoldMove,
    IdleMove,
    IdleOffsets,
    MotionSession,
    _IdleFadeOut,
    _roam_target,
    analytical_reach,
    blend_into,
    body_yaw_ease,
    rz,
    tilt_of,
    unframed,
    within_reach,
    within_tilt,
    yaw_of,
)

if TYPE_CHECKING:
    import numpy.typing as npt

    from reachy_mini_bridge.motion import IdleMode, IdleMoveFactory


@asynccontextmanager
async def _running(session: MotionSession) -> AsyncIterator[MotionSession]:
    """``start()`` / ``stop()`` around a block — what the bridge does with the session."""
    await session.start()
    try:
        yield session
    finally:
        await session.stop()


def test_hold_is_neutral_at_any_time() -> None:
    move = HoldMove()
    assert move.duration == float("inf")
    for t in (0.0, 1.5, 100.0):
        head, antennas, body_yaw = move.evaluate(t)
        assert head is not None and antennas is not None
        assert np.array_equal(head, NEUTRAL[0])
        assert np.array_equal(antennas, NEUTRAL[1])
        assert body_yaw == NEUTRAL[2]


def _z(move: BreathingMove, t: float) -> float:
    head, _antennas, _yaw = move.evaluate(t)
    assert head is not None
    return float(head[2, 3])


def _outward(move: BreathingMove, t: float) -> npt.NDArray[np.float64]:
    """Each antenna's lean outward from vertical, in rad (sign folded away)."""
    _head, antennas, _yaw = move.evaluate(t)
    assert antennas is not None
    return ANTENNA_OUTWARD * antennas


# The rotation tracks' limits, in the order `_rpy_rad` returns them.
ROTATION_LIMITS = np.array([HEAD_ROLL_RAD, HEAD_PITCH_RAD, HEAD_YAW_RAD])
# The furthest the composed rotation can sit from neutral: the envelope's corner.
ROTATION_CORNER_DEG = float(np.degrees(np.linalg.norm(ROTATION_LIMITS)))


def _rpy_rad(move: BreathingMove, t: float) -> npt.NDArray[np.float64]:
    """The head's roll, pitch and yaw offsets from neutral, in rad."""
    o = move.offsets(t)
    return np.radians([o.roll_deg, o.pitch_deg, o.yaw_deg])


def _angle_from_neutral_deg(move: BreathingMove, t: float) -> float:
    """The head's rotation angle from the identity pose, in degrees."""
    head, _antennas, _yaw = move.evaluate(t)
    assert head is not None
    rot = np.asarray(head)[:3, :3]
    return float(np.degrees(np.arccos(np.clip((np.trace(rot) - 1) / 2, -1.0, 1.0))))


@pytest.mark.parametrize("seed", range(5))
def test_breathing_starts_at_neutral_at_rest(seed: int) -> None:
    move = BreathingMove(random.Random(seed))
    assert move.duration == float("inf")
    head0, antennas0, yaw0 = move.evaluate(0.0)
    assert head0 is not None and antennas0 is not None
    assert np.allclose(head0, NEUTRAL[0])
    assert np.allclose(antennas0, NEUTRAL[1])
    assert yaw0 == NEUTRAL[2]
    head1, antennas1, _yaw1 = move.evaluate(1e-3)  # zero initial velocity
    assert head1 is not None and antennas1 is not None
    assert np.allclose(head1, NEUTRAL[0], atol=1e-6)
    assert np.allclose(antennas1, NEUTRAL[1], atol=1e-6)


def test_breath_is_a_raised_cosine_then_a_rest() -> None:
    move = BreathingMove(random.Random(0))
    assert _z(move, BREATH_S / 2) == pytest.approx(BREATH_Z_M, abs=1e-9)
    assert _z(move, BREATH_S) == pytest.approx(0.0, abs=1e-9)
    # the shortest rest is 1 s: right after the first breath z reads exactly neutral
    assert all(_z(move, BREATH_S + k * 0.01) == 0.0 for k in range(100))
    zs = [_z(move, k * 0.01) for k in range(6000)]
    assert min(zs) >= 0.0
    assert max(zs) <= BREATH_Z_M + 1e-12
    # the head translates on z alone — x, y and body yaw stay neutral — whatever the
    # rotation tracks are doing meanwhile
    for k in range(0, 6000, 7):
        head, _antennas, yaw = move.evaluate(k * 0.01)
        assert head is not None
        assert head[0, 3] == 0.0 and head[1, 3] == 0.0
        assert yaw == NEUTRAL[2]


def test_breathing_rests_vary_in_length() -> None:
    move = BreathingMove(random.Random(0))
    step = 0.01
    zs = [_z(move, k * step) for k in range(30000)]  # 300 s
    rests: list[float] = []
    for at_rest, run in itertools.groupby(zs, key=lambda z: z == 0.0):
        if at_rest:
            rests.append(len(list(run)) * step)
    # t = 0 is a breath's first sample (z == 0 for one sample, not a rest) and the last
    # run may be cut by the scan window: keep only whole runs at least half the shortest
    # rest
    rests = [r for r in rests[:-1] if r >= BREATH_REST_S[0] / 2]
    assert len(rests) >= 20
    for rest in rests:
        assert BREATH_REST_S[0] - 2 * step <= rest <= BREATH_REST_S[1] + 2 * step
    assert max(rests) - min(rests) > 0.5


@pytest.mark.parametrize("seed", range(5))
def test_antennas_stay_outward_within_range(seed: int) -> None:
    assert np.array_equal(ANTENNA_OUTWARD * ANTENNA_MIN_RAD, NEUTRAL_ANTENNAS)
    move = BreathingMove(random.Random(seed))
    leans = np.array([_outward(move, k * 0.02) for k in range(6000)])  # 120 s at 20 ms
    assert np.all(leans >= ANTENNA_MIN_RAD - 1e-9), "an antenna leaned inside neutral"
    assert np.all(leans <= ANTENNA_FLICK_MAX_RAD + 1e-9)
    # only a flick passes the roaming ceiling, and a flick is punctuation: the antennas
    # spend the great majority of their time inside the roaming window (measured ~4%)
    above = float(np.mean(leans > ANTENNA_MAX_RAD))
    assert 0.0 < above < 0.15, f"{above:.3f} of samples above the roaming ceiling"


def test_antennas_move_independently() -> None:
    move = BreathingMove(random.Random(0))
    samples = np.array([_outward(move, k * 0.02) for k in range(6000)])
    right, left = samples[:, 0], samples[:, 1]
    assert not np.allclose(right, left)
    for series in (right, left):
        holds = {
            round(v, 3) for v, run in itertools.groupby(series) if len(list(run)) >= 25
        }
        assert len(holds) >= 3, (
            "each antenna should have reached several distinct holds"
        )


def test_breathing_is_continuous_and_pure() -> None:
    move = BreathingMove(random.Random(0))
    period = 1.0 / CONTROL_HZ
    ts = [k * period for k in range(int(120 * CONTROL_HZ))]
    poses = [move.evaluate(t) for t in ts]
    zs = [float(h[2, 3]) for h, _, _ in poses if h is not None]
    ants = [a for _, a, _ in poses if a is not None]
    rpys = [_rpy_rad(move, t) for t in ts]
    assert max(abs(b - a) for a, b in itertools.pairwise(zs)) < 0.0003
    # a flick is the fastest thing the plan does: ~5 deg (0.088 rad) per tick at its peak
    assert max(float(np.max(np.abs(b - a))) for a, b in itertools.pairwise(ants)) < 0.11
    # the rotations are slow by comparison: ~0.35 deg (0.006 rad) per tick at their peak
    assert max(float(np.max(np.abs(b - a))) for a, b in itertools.pairwise(rpys)) < 0.02
    twin = BreathingMove(random.Random(0))
    for t, (head, antennas, _yaw) in zip(ts[::7], poses[::7], strict=True):
        twin_head, twin_antennas, _ = twin.evaluate(t)
        assert head is not None and twin_head is not None
        assert antennas is not None and twin_antennas is not None
        assert np.array_equal(head, twin_head) and np.array_equal(
            antennas, twin_antennas
        )
    # out-of-order re-evaluation on the same move reads the same plan
    head_10, ant_10, _ = move.evaluate(10.0)
    head_10_ref, ant_10_ref, _ = poses[int(10.0 * CONTROL_HZ)]
    assert head_10 is not None and head_10_ref is not None
    assert ant_10 is not None and ant_10_ref is not None
    assert np.array_equal(head_10, head_10_ref) and np.array_equal(ant_10, ant_10_ref)


@functools.cache
def _roaming_300s(
    seed: int,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], list[float]]:
    """One seed's plan sampled at the control rate over 300 s, shared by the roaming
    tests below: the head's roll, pitch and yaw offsets in rad, each antenna's outward
    lean in degrees, and the head's angle from neutral every 7th tick."""
    move = BreathingMove(random.Random(seed))
    ts = [k / CONTROL_HZ for k in range(int(300 * CONTROL_HZ))]
    rpy = np.array([_rpy_rad(move, t) for t in ts])
    leans = np.degrees(np.array([_outward(move, t) for t in ts]))
    angles = [_angle_from_neutral_deg(move, t) for t in ts[::7]]
    rpy.flags.writeable = False
    leans.flags.writeable = False
    return rpy, leans, angles


@pytest.mark.parametrize("seed", range(5))
def test_head_rotation_roams_within_its_envelope(seed: int) -> None:
    """specs/motion/motion.md "The moves": the idle head looks about on three independent
    rotation tracks, reaching each axis' limit without ever passing it."""
    rpy, _leans, angles = _roaming_300s(seed)
    assert np.all(np.abs(rpy) <= ROTATION_LIMITS + 1e-9)
    # each axis uses its range in both directions (measured >= 0.95 of the limit)
    assert np.all(rpy.max(axis=0) >= 0.7 * ROTATION_LIMITS), "an axis never roamed +"
    assert np.all((-rpy).max(axis=0) >= 0.7 * ROTATION_LIMITS), "an axis never roamed -"
    assert max(angles) <= ROTATION_CORNER_DEG + 1.0
    # the head lives a few degrees off neutral rather than hugging it or the corner
    assert 4.0 < float(np.median(angles)) < 8.0


@pytest.mark.parametrize("seed", range(5))
def test_head_rotation_keeps_at_least_one_axis_moving(seed: int) -> None:
    """specs/motion/motion.md "The moves": three independent tracks mean the head is almost
    always doing something — the idle head before them held one fixed heading."""
    rpy, _leans, _angles = _roaming_300s(seed)
    speeds = np.abs(np.diff(rpy, axis=0)) * CONTROL_HZ
    moving = float((speeds > math.radians(0.5)).any(axis=1).mean())
    assert moving > 0.5, f"the head rotated only {moving:.0%} of the time"


@pytest.mark.parametrize("seed", range(5))
def test_antennas_move_fast_enough_to_read_and_flick(seed: int) -> None:
    """specs/motion/motion.md "The moves": drawing a speed (not a duration) and punctuating the
    roaming with flicks puts the antennas in the band the emotions library commands.
    A fixed-duration plan over the same window reads 4 deg/s at p90 and 13 at p99."""
    _rpy, leans, _angles = _roaming_300s(seed)
    speeds = np.abs(np.diff(leans, axis=0)) * CONTROL_HZ
    p90, p99 = np.percentile(speeds, [90, 99])
    assert p90 > 20.0, f"antenna speed p90 only {p90:.1f} deg/s"
    assert p99 > 80.0, f"antenna speed p99 only {p99:.1f} deg/s"
    # each excursion past the roaming ceiling is one flick (measured ~110 over 300 s)
    flicks = sum(
        1
        for column in leans.T
        for above, _run in itertools.groupby(column > np.degrees(ANTENNA_MAX_RAD))
        if above
    )
    assert flicks >= 20, f"only {flicks} flicks in 300 s"


@pytest.mark.parametrize(
    ("lo", "hi"), [(-HEAD_YAW_RAD, HEAD_YAW_RAD), (ANTENNA_MIN_RAD, ANTENNA_MAX_RAD)]
)
def test_roam_target_always_travels(lo: float, hi: float) -> None:
    """specs/motion/motion.md "The moves": a roam target lands inside the range and far enough
    from where the track sits that the move is worth making."""
    rng = random.Random(0)
    span = hi - lo
    for k in range(41):
        prev = lo + span * k / 40
        for _ in range(50):
            target = _roam_target(rng, prev, lo, hi)
            assert lo - 1e-12 <= target <= hi + 1e-12
            assert abs(target - prev) >= ROAM_MIN_TRAVEL_FRACTION * span - 1e-12


def test_fade_out_lands_at_neutral_at_rest() -> None:
    move = BreathingMove(random.Random(0))
    offset = next(
        k * 0.01
        for k in range(6000)
        if _z(move, k * 0.01) > 0.0
        and np.any(_outward(move, k * 0.01) > ANTENNA_MIN_RAD + 1e-6)
        and np.any(np.abs(_rpy_rad(move, k * 0.01)) > math.radians(1.0))
    )
    fade = _IdleFadeOut(move, t_offset=offset)
    assert fade.duration == BLEND_S
    head_end, antennas_end, _ = fade.evaluate(BLEND_S)
    assert head_end is not None and antennas_end is not None
    assert np.allclose(head_end, NEUTRAL[0], atol=1e-6)
    assert np.allclose(antennas_end, NEUTRAL[1], atol=1e-6)
    head_near, antennas_near, _ = fade.evaluate(BLEND_S - 1e-3)
    assert head_near is not None and antennas_near is not None
    assert np.allclose(head_near, NEUTRAL[0], atol=1e-5)
    assert np.allclose(antennas_near, NEUTRAL[1], atol=1e-5)
    period = 1.0 / CONTROL_HZ
    poses = [fade.evaluate(k * period) for k in range(int(BLEND_S * CONTROL_HZ) + 1)]
    zs = [float(h[2, 3]) for h, _, _ in poses if h is not None]
    ants = [a for _, a, _ in poses if a is not None]
    # the envelope adds its own slope on top of the plan's, which keeps playing under it
    assert max(abs(b - a) for a, b in itertools.pairwise(zs)) < 0.0005
    assert max(float(np.max(np.abs(b - a))) for a, b in itertools.pairwise(ants)) < 0.12

    # The rotation fades out with everything else: the plan keeps playing underneath, so
    # a track caught mid-move can still be growing — but the envelope only ever scales it
    # down, and it lands at zero.
    def angle_deg(pose: npt.NDArray[np.float64]) -> float:
        rot = np.asarray(pose)[:3, :3]
        return float(np.degrees(np.arccos(np.clip((np.trace(rot) - 1) / 2, -1.0, 1.0))))

    angles = [angle_deg(h) for h, _, _ in poses if h is not None]
    assert angles[0] > 0.5, "the fade-out did not start from a rotated head"
    assert angles[-1] == pytest.approx(0.0, abs=1e-4)
    for k, angle in enumerate(angles):
        played = move.offsets(offset + k * period).pose()[0]
        assert angle <= angle_deg(played) + 1e-9, (
            "the fade-out rotated the head further than the plan itself did"
        )


def test_blend_into_goes_from_source_to_the_moves_start() -> None:
    head = np.eye(4)
    head[2, 3] = 0.02
    antennas = np.array([0.5, -0.5])
    source = (head, antennas, 0.3)

    b = blend_into(source, HoldMove())
    assert b.duration == BLEND_S

    start_head, start_antennas, start_yaw = b.evaluate(0.0)
    assert start_head is not None and start_antennas is not None
    assert np.allclose(start_head, head)
    assert np.allclose(start_antennas, antennas)
    assert start_yaw == pytest.approx(0.3)

    end_head, end_antennas, end_yaw = b.evaluate(BLEND_S)
    assert end_head is not None and end_antennas is not None
    assert np.allclose(end_head, NEUTRAL[0])
    assert np.allclose(end_antennas, NEUTRAL[1])
    assert end_yaw == pytest.approx(0.0)

    mid_head, _mid_antennas, _mid_yaw = b.evaluate(BLEND_S / 2)
    assert mid_head is not None
    assert NEUTRAL[0][2, 3] < mid_head[2, 3] < head[2, 3]


# --- MotionSession -------------------------------------------------------------------


class _TestPrimary(Move):
    """A finite move with a distinctive z displacement, for driving the loop directly."""

    def __init__(
        self,
        duration: float,
        z: float,
        *,
        sound_path: Path | None = None,
        fail_after: float | None = None,
    ) -> None:
        self._duration = duration
        self._z = z
        self._sound_path = sound_path
        self._fail_after = fail_after

    @property
    def duration(self) -> float:
        return self._duration

    @property
    def sound_path(self) -> Path | None:
        return self._sound_path

    def evaluate(
        self, t: float
    ) -> tuple[
        npt.NDArray[np.float64] | None, npt.NDArray[np.float64] | None, float | None
    ]:
        if self._fail_after is not None and t > self._fail_after:
            raise RuntimeError("boom")
        head = NEUTRAL_HEAD.copy()
        head[2, 3] = self._z
        return head, NEUTRAL_ANTENNAS.copy(), NEUTRAL_BODY_YAW


def _head_zs(robot: FakeReachyMini) -> list[float]:
    return [float(h[2, 3]) for h, _, _ in robot.targets if h is not None]


def test_paused_session_sends_nothing() -> None:
    async def run() -> FakeReachyMini:
        robot = FakeReachyMini()
        async with _running(MotionSession(robot, presence=True, idle="breathing")):
            await asyncio.sleep(0.2)
        return robot

    robot = asyncio.run(run())
    assert robot.targets == []


@pytest.mark.realtime
def test_resume_blends_from_the_present_pose_into_breathing() -> None:
    async def run() -> list[float]:
        robot = FakeReachyMini()
        head = np.eye(4)
        head[2, 3] = 0.02
        robot.set_target(head=head)  # simulate another writer, before the loop starts
        robot.targets.clear()  # isolate the loop's own stream
        async with _running(
            MotionSession(robot, presence=True, idle="breathing")
        ) as session:
            session.resume()
            await asyncio.sleep(BLEND_S + 0.2)
            # captured before exit, whose own easing blend would otherwise be counted
            return _head_zs(robot)

    zs = asyncio.run(run())
    assert zs, "expected the loop to have sent targets"
    assert zs[0] == pytest.approx(0.02, abs=0.003)
    assert abs(zs[-1]) < BREATH_Z_M + 0.002
    assert max(abs(b - a) for a, b in itertools.pairwise(zs)) < 0.002
    rate = len(zs) / (BLEND_S + 0.2)
    assert 40 <= rate <= 75


@pytest.mark.parametrize(
    "idle", ["hold", "custom"], ids=["hold", "custom-without-a-move"]
)
def test_the_idle_holds_neutral(idle: IdleMode) -> None:
    async def run() -> list[float]:
        robot = FakeReachyMini()
        async with _running(MotionSession(robot, presence=True, idle=idle)) as session:
            session.resume()
            await asyncio.sleep(BLEND_S + 0.2)
            return _head_zs(robot)

    zs = asyncio.run(run())
    assert zs
    assert all(z == pytest.approx(0.0, abs=1e-6) for z in zs)


def test_presence_off_goes_quiet_when_idle() -> None:
    """Quiet whatever the gaze layer holds: an aim moves nothing either."""

    async def run() -> tuple[int, int, int]:
        robot = FakeReachyMini()
        async with _running(
            MotionSession(robot, presence=False, idle="breathing")
        ) as session:
            session.resume()
            session.set_gaze(GazeAim(_yaw_pose(AIM_YAW_DEG)))
            await asyncio.sleep(0.3)
            idle_count = len(robot.targets)
            future = session.submit(_TestPrimary(0.15, 0.01), None).done
            await asyncio.wrap_future(future)
            after_count = len(robot.targets)
            await asyncio.sleep(0.2)
            final_count = len(robot.targets)
        return idle_count, after_count, final_count

    idle_count, after_count, final_count = asyncio.run(run())
    assert idle_count == 0
    assert after_count > 0
    assert final_count == after_count


@pytest.mark.realtime  # bounds the primary's duration and the blend back after it
def test_primary_plays_after_a_blend_then_idle_resumes() -> None:
    async def run() -> tuple[float, list[float], list[float]]:
        robot = FakeReachyMini()
        async with _running(
            MotionSession(robot, presence=True, idle="breathing")
        ) as session:
            session.resume()
            t0 = time.perf_counter()
            future = session.submit(_TestPrimary(0.3, 0.03), None).done
            await asyncio.wrap_future(future)
            elapsed = time.perf_counter() - t0
            mid_zs = _head_zs(robot)
            await asyncio.sleep(BLEND_S + 0.15)
            final_zs = _head_zs(robot)
        return elapsed, mid_zs, final_zs

    elapsed, mid_zs, final_zs = asyncio.run(run())
    assert 0.7 <= elapsed < 1.2
    assert max(mid_zs) >= 0.025
    assert all(abs(z) < 0.001 for z in final_zs[-5:])


def test_sound_starts_with_the_trajectory_not_the_blend() -> None:
    async def run() -> float:
        robot = FakeReachyMini()
        async with _running(
            MotionSession(robot, presence=True, idle="breathing")
        ) as session:
            session.resume()
            t0 = time.perf_counter()
            future = session.submit(_TestPrimary(0.2, 0.02), Path("x.ogg")).done
            while not any(name == "media.play_sound" for name, _ in robot.commands):
                await asyncio.sleep(0.01)
            sound_elapsed = time.perf_counter() - t0
            await asyncio.wrap_future(future)
        return sound_elapsed

    sound_elapsed = asyncio.run(run())
    assert sound_elapsed >= BLEND_S * 0.8


def test_primaries_are_fifo_and_exclusive() -> None:
    async def run() -> tuple[int, int]:
        robot = FakeReachyMini()
        async with _running(
            MotionSession(robot, presence=True, idle="breathing")
        ) as session:
            session.resume()
            f1 = session.submit(_TestPrimary(0.15, 0.02), Path("one.ogg")).done
            f2 = session.submit(_TestPrimary(0.15, 0.03), Path("two.ogg")).done
            await asyncio.wrap_future(f1)
            commands_at_f1_done = len(robot.commands)
            await asyncio.wrap_future(f2)
            two_index = next(
                i
                for i, (name, args) in enumerate(robot.commands)
                if name == "media.play_sound" and args["sound_file"] == "two.ogg"
            )
        return commands_at_f1_done, two_index

    commands_at_f1_done, two_index = asyncio.run(run())
    assert two_index >= commands_at_f1_done


@pytest.mark.realtime
def test_cancelled_future_drops_the_primary_within_a_tick() -> None:
    async def run() -> tuple[list[float], int, int]:
        robot = FakeReachyMini()
        async with _running(
            MotionSession(robot, presence=True, idle="breathing")
        ) as session:
            session.resume()
            future = session.submit(_TestPrimary(2.0, 0.05), None).done
            await asyncio.sleep(BLEND_S + 0.15)
            future.cancel()
            await asyncio.sleep(0.08)
            before = len(robot.targets)
            await asyncio.sleep(0.08)
            after = len(robot.targets)
            last_zs = _head_zs(robot)[-3:]
        return last_zs, before, after

    last_zs, before, after = asyncio.run(run())
    assert all(abs(z - 0.05) > 0.001 for z in last_zs)
    assert after > before


@pytest.mark.realtime
def test_toggle_during_a_primary_is_deferred() -> None:
    """specs/motion/motion.md "Presence and the idle mode": a mode changed while a primary plays is
    recorded at once and takes effect when the queue drains — the primary plays its
    whole trajectory to its own end, then the idle re-entry blends from its end pose
    into the new mode."""

    async def run() -> tuple[str, float, list[float]]:
        robot = FakeReachyMini()
        async with _running(
            MotionSession(robot, presence=True, idle="breathing")
        ) as session:
            session.resume()
            t0 = time.perf_counter()
            future = session.submit(_TestPrimary(0.35, 0.02), None).done
            await asyncio.sleep(0.15)  # inside the primary's entry blend
            session.set_idle("hold")
            await asyncio.sleep(0.05)
            recorded = session.idle
            await asyncio.wrap_future(future)
            elapsed = time.perf_counter() - t0
            await asyncio.sleep(BLEND_S + 0.15)
        return recorded, elapsed, _head_zs(robot)

    recorded, elapsed, zs = asyncio.run(run())
    assert recorded == "hold"
    assert elapsed >= BLEND_S + 0.35 - 0.02  # the entry blend, then the trajectory
    # the trajectory played whole: held at its z for (nearly) every tick of it
    plateau = sum(1 for z in zs if z == pytest.approx(0.02, abs=1e-9))
    assert plateau >= 0.7 * 0.35 * CONTROL_HZ
    # then the hand-back from the end pose: no jump, down to the hold, not breathing
    last_plateau = max(
        i for i, z in enumerate(zs) if z == pytest.approx(0.02, abs=1e-9)
    )
    after = zs[last_plateau:]
    assert max(abs(b - a) for a, b in itertools.pairwise(after)) < 0.002
    assert all(abs(z) < 1e-4 for z in after[-10:])


def test_close_eases_to_neutral_when_commanding() -> None:
    async def run() -> FakeReachyMini:
        robot = FakeReachyMini()
        async with _running(
            MotionSession(robot, presence=True, idle="breathing")
        ) as session:
            session.resume()
            await asyncio.sleep(0.6)
        return robot

    robot = asyncio.run(run())
    head, antennas, _yaw = robot.last_target
    assert abs(head[2, 3]) < 0.001
    assert antennas == pytest.approx(NEUTRAL_ANTENNAS, abs=1e-3)
    zs = _head_zs(robot)
    assert max(abs(b - a) for a, b in itertools.pairwise(zs)) < 0.003


def test_close_is_immediate_when_quiet() -> None:
    async def run() -> tuple[float, int]:
        robot = FakeReachyMini()
        t0 = time.perf_counter()
        async with _running(MotionSession(robot, presence=False, idle="breathing")):
            pass
        return time.perf_counter() - t0, len(robot.targets)

    elapsed, count = asyncio.run(run())
    assert elapsed < 0.2
    assert count == 0


@pytest.mark.parametrize(
    "fail_after", [-1.0, 0.1], ids=["at-its-entry-blend", "mid-trajectory"]
)
def test_a_failing_primary_fails_its_future_and_keeps_the_loop_alive(
    fail_after: float,
) -> None:
    """A primary failing — at its entry blend, which evaluates the move's start pose
    before it plays (specs/motion/motion.md "Lifecycle"), or on a tick of its trajectory —
    fails its future at once and the loop re-selects on its next tick: the idle move
    goes on and the next primary plays."""

    async def run() -> tuple[BaseException | None, int, int]:
        robot = FakeReachyMini()
        async with _running(
            MotionSession(robot, presence=True, idle="breathing")
        ) as session:
            session.resume()
            future = session.submit(
                _TestPrimary(1.0, 0.02, fail_after=fail_after), None
            ).done
            exc: BaseException | None = None
            try:
                await asyncio.wait_for(asyncio.wrap_future(future), timeout=2)
            except Exception as e:  # noqa: BLE001 - captured for the assertion below
                exc = e
            before = len(robot.targets)
            await asyncio.sleep(0.2)
            after = len(robot.targets)
            played = session.submit(_TestPrimary(0.15, 0.01), None).done
            await asyncio.wait_for(asyncio.wrap_future(played), timeout=2)
        return exc, before, after

    exc, before, after = asyncio.run(run())
    assert isinstance(exc, RuntimeError)
    assert after > before


# --- a lost connection (specs/motion/motion.md "Lifecycle") ---------------------------------


@pytest.mark.parametrize(
    "error",
    [
        ConnectionError("Lost connection with the server."),
        websockets.exceptions.ConnectionClosedError(None, None),
    ],
    ids=["ConnectionError", "ConnectionClosedError"],
)
def test_lost_connection_logs_once_and_pauses_for_good(
    error: Exception, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.WARNING, logger="reachy_mini_bridge.motion")

    async def run() -> tuple[
        concurrent.futures.Future[None],
        concurrent.futures.Future[None],
        int,
        int,
        float,
    ]:
        robot = FakeReachyMini()
        real_set_target = robot.set_target

        def set_target(*args: object, **kwargs: object) -> None:
            if daemon_gone:
                raise error
            real_set_target(*args, **kwargs)  # type: ignore[arg-type]

        daemon_gone = False
        monkeypatch.setattr(robot, "set_target", set_target)
        session = MotionSession(robot, presence=True, idle="breathing")
        async with _running(session):
            session.resume()
            in_flight = session.submit(_TestPrimary(2.0, 0.02), None).done
            await asyncio.sleep(BLEND_S + 0.15)  # the trajectory is playing
            daemon_gone = True
            await asyncio.sleep(0.1)
            count_after_loss = len(robot.targets)
            session.resume()  # a motors resume cannot restart a dead stream
            later = session.submit(_TestPrimary(0.2, 0.01), None).done
            await asyncio.sleep(0.2)
            count_later = len(robot.targets)
            t0 = time.perf_counter()
        return in_flight, later, count_after_loss, count_later, time.perf_counter() - t0

    in_flight, later, count_after_loss, count_later, exit_s = asyncio.run(run())
    exc = in_flight.exception(timeout=1)
    assert isinstance(exc, BridgeError) and exc.__cause__ is error
    later_exc = later.exception(timeout=1)
    assert isinstance(later_exc, BridgeError)
    assert count_later == count_after_loss  # nothing sent after the loss
    assert exit_s < 0.2  # no exit blend into a dead socket
    warnings = [
        r
        for r in caplog.records
        if r.name == "reachy_mini_bridge.motion" and r.levelno >= logging.WARNING
    ]
    assert len(warnings) == 1
    assert "lost connection" in warnings[0].getMessage()


# --- idle offsets, custom idle moves (specs/motion/motion.md "Custom idle moves") -----------


def test_idle_offsets_pose_is_in_human_units_and_scales_to_neutral() -> None:
    offsets = IdleOffsets(
        z_mm=5.0, yaw_deg=10.0, antenna_right_deg=15.0, antenna_left_deg=5.0
    )
    head, antennas, body_yaw = offsets.pose()
    assert head[2, 3] == pytest.approx(0.005)
    assert math.degrees(math.atan2(head[1, 0], head[0, 0])) == pytest.approx(10.0)
    # outward is negative for the right antenna, positive for the left
    assert antennas[0] == pytest.approx(NEUTRAL_ANTENNAS[0] - math.radians(15.0))
    assert antennas[1] == pytest.approx(NEUTRAL_ANTENNAS[1] + math.radians(5.0))
    assert body_yaw == NEUTRAL_BODY_YAW

    half_head, half_antennas, _ = offsets.pose(0.5)
    assert half_head[2, 3] == pytest.approx(0.0025)
    assert half_antennas[1] == pytest.approx(NEUTRAL_ANTENNAS[1] + math.radians(2.5))

    for neutral in (offsets.pose(0.0), IdleOffsets().pose()):
        assert np.array_equal(neutral[0], NEUTRAL_HEAD)
        assert np.array_equal(neutral[1], NEUTRAL_ANTENNAS)


LIFT_MM = 8.0


class _Lift(IdleMove):
    """A custom idle move: the head held ``LIFT_MM`` above neutral. Constant, so it is
    at rest everywhere; records every ``t`` it is asked for."""

    def __init__(self) -> None:
        self.ts: list[float] = []

    def offsets(self, t: float) -> IdleOffsets:
        self.ts.append(t)
        return IdleOffsets(z_mm=LIFT_MM)


class _BreaksAfter(IdleMove):
    """A custom idle move whose ``offsets`` raises once ``t`` passes 0.1 s."""

    def offsets(self, t: float) -> IdleOffsets:
        if t > 0.1:
            raise RuntimeError("boom")
        return IdleOffsets()


@pytest.mark.realtime
def test_custom_idle_move_plays_in_custom_mode() -> None:
    async def run() -> tuple[list[float], FakeReachyMini]:
        robot = FakeReachyMini()
        async with _running(
            MotionSession(robot, presence=True, idle="custom", idle_move=_Lift)
        ) as session:
            session.resume()
            await asyncio.sleep(BLEND_S + 0.3)
            zs = _head_zs(robot)
        return zs, robot

    zs, robot = asyncio.run(run())
    assert zs[0] == pytest.approx(0.0, abs=0.001)  # blended in from neutral
    assert zs[-1] == pytest.approx(LIFT_MM / 1000.0, abs=1e-6)
    assert max(abs(b - a) for a, b in itertools.pairwise(zs)) < 0.001
    # exit faded the custom move out: the robot is left at neutral (the loop evaluates
    # a finite stage up to 1 ms short of its end, hence the tolerance)
    assert robot.last_target is not None
    assert np.allclose(robot.last_target[0], NEUTRAL_HEAD, atol=1e-4)


def test_idle_move_is_stored_in_another_mode_and_plays_once_custom() -> None:
    async def run() -> tuple[list[float], list[float]]:
        robot = FakeReachyMini()
        async with _running(
            MotionSession(robot, presence=True, idle="hold")
        ) as session:
            session.resume()
            session.set_idle_move(_Lift)
            await asyncio.sleep(BLEND_S + 0.2)
            held = _head_zs(robot)
            session.set_idle("custom")
            await asyncio.sleep(BLEND_S + 0.3)
            return held, _head_zs(robot)

    held, zs = asyncio.run(run())
    assert all(z == pytest.approx(0.0, abs=1e-6) for z in held)  # stored, not played
    assert zs[-1] == pytest.approx(LIFT_MM / 1000.0, abs=1e-6)


@pytest.mark.realtime
def test_leaving_a_custom_idle_move_fades_it_out_to_neutral() -> None:
    async def run() -> list[float]:
        robot = FakeReachyMini()
        async with _running(
            MotionSession(robot, presence=True, idle="custom", idle_move=_Lift)
        ) as session:
            session.resume()
            await asyncio.sleep(BLEND_S + 0.2)
            before = len(robot.targets)
            session.set_idle("hold")
            await asyncio.sleep(
                2 * BLEND_S + 0.2
            )  # the fade-out, then the hold's blend
            return _head_zs(robot)[before:]

    zs = asyncio.run(run())
    assert zs[0] == pytest.approx(LIFT_MM / 1000.0, abs=0.001)
    assert all(z == pytest.approx(0.0, abs=1e-6) for z in zs[-5:])
    assert all(b <= a + 1e-9 for a, b in itertools.pairwise(zs))  # only ever down
    assert max(abs(b - a) for a, b in itertools.pairwise(zs)) < 0.001


def test_each_idle_entry_builds_a_fresh_custom_move() -> None:
    built: list[_Lift] = []

    def factory() -> _Lift:
        built.append(_Lift())
        return built[-1]

    async def run() -> int:
        robot = FakeReachyMini()
        async with _running(
            MotionSession(robot, presence=True, idle="custom", idle_move=factory)
        ) as session:
            session.resume()
            await asyncio.sleep(BLEND_S + 0.2)
            before = len(built)
            await asyncio.wrap_future(
                session.submit(_TestPrimary(0.15, 0.01), None).done
            )
            # Waited for, not timed: the idle move after the primary is built and plays.
            deadline = time.perf_counter() + BLEND_S + 5.0
            while not (len(built) > before and len(built[-1].ts) > 2):
                assert time.perf_counter() < deadline, "no fresh idle move played"
                await asyncio.sleep(0.02)
            return before

    before = asyncio.run(run())
    assert len(built) > before  # the idle entry after the primary built a new move
    played = [move for move in built if len(move.ts) > 2]
    assert len(played) >= 2
    # each entry plays its own move from t = 0 (the first call is the blend's evaluate(0))
    assert all(move.ts[0] == 0.0 and move.ts[1] < 0.1 for move in played)


def test_failing_custom_idle_move_falls_back_to_the_hold_with_one_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    async def run() -> tuple[list[float], int, int, list[float]]:
        robot = FakeReachyMini()
        async with _running(
            MotionSession(robot, presence=True, idle="custom", idle_move=_BreaksAfter)
        ) as session:
            session.resume()
            await asyncio.sleep(BLEND_S + 0.1 + BLEND_S + 0.3)  # breaks, then holds
            held = _head_zs(robot)[-5:]
            before = len(robot.targets)
            await asyncio.sleep(0.2)
            after = len(robot.targets)
            session.set_idle_move(_Lift)  # registering another move recovers
            await asyncio.sleep(BLEND_S + 0.3)
            return held, before, after, _head_zs(robot)

    with caplog.at_level(logging.WARNING, logger="reachy_mini_bridge.motion"):
        held, before, after, zs = asyncio.run(run())
    warnings = [r for r in caplog.records if "custom idle move failed" in r.message]
    assert len(warnings) == 1
    assert all(z == pytest.approx(0.0, abs=1e-6) for z in held)
    assert after > before  # the loop is still commanding (the hold), not dead
    assert zs[-1] == pytest.approx(LIFT_MM / 1000.0, abs=1e-6)


class _NanOffsets(IdleMove):
    def offsets(self, t: float) -> IdleOffsets:
        return IdleOffsets(z_mm=math.nan)


class _WrongReturn(IdleMove):
    def offsets(self, t: float) -> IdleOffsets:
        return (0.0, 0.0)  # type: ignore[return-value]


def _raising_factory() -> IdleMove:
    raise RuntimeError("no move today")


BAD_IDLE_MOVE_FACTORIES: list[object] = [
    "breathing",  # not callable
    HoldMove,  # builds a Move that is not an IdleMove
    _raising_factory,
    _NanOffsets,
    _WrongReturn,
]


@pytest.mark.parametrize("bad", BAD_IDLE_MOVE_FACTORIES)
def test_a_bad_idle_move_factory_is_rejected(bad: object) -> None:
    with pytest.raises(ValueError, match="idle move"):
        MotionSession(
            FakeReachyMini(),
            presence=True,
            idle="custom",
            idle_move=bad,  # type: ignore[arg-type]
        )
    session = MotionSession(
        FakeReachyMini(), presence=True, idle="custom", idle_move=_Lift
    )
    with pytest.raises(ValueError, match="idle move"):
        session.set_idle_move(bad)  # type: ignore[arg-type]
    assert session.idle_move is _Lift


def test_a_rejected_idle_move_factory_changes_nothing() -> None:
    async def run() -> tuple[object, list[float]]:
        robot = FakeReachyMini()
        async with _running(
            MotionSession(robot, presence=True, idle="custom", idle_move=_Lift)
        ) as session:
            session.resume()
            for bad in BAD_IDLE_MOVE_FACTORIES:
                with pytest.raises(ValueError, match="idle move"):
                    session.set_idle_move(bad)  # type: ignore[arg-type]
            await asyncio.sleep(BLEND_S + 0.3)
            return session.idle_move, _head_zs(robot)

    registered, zs = asyncio.run(run())
    assert registered is _Lift
    assert zs[-1] == pytest.approx(LIFT_MM / 1000.0, abs=1e-6)


def test_clearing_the_idle_move_returns_custom_mode_to_the_hold() -> None:
    async def run() -> list[float]:
        robot = FakeReachyMini()
        async with _running(
            MotionSession(robot, presence=True, idle="custom", idle_move=_Lift)
        ) as session:
            session.resume()
            await asyncio.sleep(BLEND_S + 0.2)
            session.set_idle_move(None)
            # Waited for, not timed: the fade-out's length is the realtime tests' to
            # bound; this one checks where it ends (a slow host's ticks run late).
            deadline = time.perf_counter() + 2 * BLEND_S + 5.0
            while not _at_hold(_head_zs(robot)[-5:]):
                assert time.perf_counter() < deadline, "never back at the hold"
                await asyncio.sleep(0.05)
            await asyncio.sleep(0.2)  # and it stays there
            return _head_zs(robot)

    zs = asyncio.run(run())
    assert _at_hold(zs[-5:])


def _at_hold(zs: list[float]) -> bool:
    return len(zs) == 5 and all(z == pytest.approx(0.0, abs=1e-6) for z in zs)


# --- the gaze layer (specs/motion/motion.md "The gaze layer") ----------------------------------


AIM_YAW_DEG = 30.0
# The largest per-tick yaw step a gaze fade may take: the minjerk's peak is ~1.9 deg a
# tick onto a 30 deg aim, with room for a tick that runs late under load.
MAX_GAZE_STEP_DEG = 5.0


def _yaw_pose(yaw_deg: float) -> npt.NDArray[np.float64]:
    """A head pose turned ``yaw_deg`` about the vertical — an aim, as the tracker would
    hand it over."""
    return IdleOffsets(yaw_deg=yaw_deg).pose()[0]


def _yaw_pitch_deg(head: npt.NDArray[np.float64]) -> tuple[float, float]:
    yaw, pitch, _roll = Rotation.from_matrix(head[:3, :3]).as_euler("ZYX", degrees=True)
    return float(yaw), float(pitch)


def _yaws(robot: FakeReachyMini, since: int = 0) -> list[float]:
    return [_yaw_pitch_deg(h)[0] for h, _, _ in robot.targets[since:] if h is not None]


@pytest.mark.realtime
def test_an_aim_eases_the_head_onto_it_and_withdrawing_it_eases_it_back() -> None:
    async def run() -> tuple[list[float], list[float], list[float]]:
        robot = FakeReachyMini()
        async with _running(
            MotionSession(robot, presence=True, idle="hold")
        ) as session:
            session.resume()
            await asyncio.sleep(BLEND_S + 0.1)  # holding neutral
            before = len(robot.targets)
            session.set_gaze(GazeAim(_yaw_pose(AIM_YAW_DEG)))
            await asyncio.sleep(1.5)
            onto = _yaws(robot, before)
            pitches = [
                _yaw_pitch_deg(h)[1]
                for h, _, _ in robot.targets[before:]
                if h is not None
            ]
            before = len(robot.targets)
            session.set_gaze(None)
            await asyncio.sleep(BLEND_S + 0.2)
            return onto, pitches, _yaws(robot, before)

    onto, pitches, back = asyncio.run(run())
    assert onto[0] == pytest.approx(0.0, abs=0.5)
    assert all(b >= a - 1e-6 for a, b in itertools.pairwise(onto))  # only ever toward
    assert onto[-1] == pytest.approx(AIM_YAW_DEG, abs=2.0)
    assert all(abs(p) < 0.5 for p in pitches)
    assert back[-1] == pytest.approx(0.0, abs=0.5)
    # a fade, not a step: the minjerk's peak speed over BLEND_S is ~1.9 deg a tick (more
    # on a tick that runs late under load), where a snap would be the whole 30
    assert max(abs(b - a) for a, b in itertools.pairwise(back)) < MAX_GAZE_STEP_DEG


def test_breathing_keeps_breathing_on_the_aim_with_its_roaming_toned_down() -> None:
    roam = math.degrees(HEAD_YAW_RAD) * BREATHING_GAZE_ROTATION_SCALE

    async def run() -> list[npt.NDArray[np.float64]]:
        robot = FakeReachyMini()
        seeded = lambda: BreathingMove(random.Random(3))
        async with _running(
            MotionSession(robot, presence=True, idle="custom", idle_move=seeded)
        ) as session:
            session.set_gaze(GazeAim(_yaw_pose(AIM_YAW_DEG)))  # before the loop runs
            session.resume()
            await asyncio.sleep(BLEND_S + 0.5)  # entered, faded in, eased on
            # The aim eases on a fraction a tick: on a host whose ticks run late (CI's
            # macOS runner) it can still be on its way after that, so the window opens
            # once the head is within the roam of the aim.
            deadline = time.perf_counter() + 5.0
            while time.perf_counter() < deadline:
                yaws = _yaws(robot)
                if yaws and abs(yaws[-1] - AIM_YAW_DEG) <= roam + 1.0:
                    break
                await asyncio.sleep(0.02)
            before = len(robot.targets)
            await asyncio.sleep(2.5)  # the first breath peaks 2.5 s in
            return [h for h, _, _ in robot.targets[before:] if h is not None]

    heads = asyncio.run(run())
    zs = [float(h[2, 3]) for h in heads]
    yaws = [_yaw_pitch_deg(h)[0] for h in heads]
    assert max(zs) - min(zs) >= 0.004  # still breathing
    assert sum(yaws) / len(yaws) == pytest.approx(AIM_YAW_DEG, abs=3.0)
    assert max(abs(y - AIM_YAW_DEG) for y in yaws) <= roam + 1.0


def test_focus_holds_the_head_on_the_aim_and_keeps_the_antennas_alive() -> None:
    async def run() -> tuple[
        list[npt.NDArray[np.float64]], list[npt.NDArray[np.float64]]
    ]:
        robot = FakeReachyMini()
        seeded = lambda: BreathingMove(random.Random(3))
        async with _running(
            MotionSession(robot, presence=True, idle="custom", idle_move=seeded)
        ) as session:
            session.set_gaze(GazeAim(_yaw_pose(AIM_YAW_DEG)), focus=True)
            session.resume()
            await asyncio.sleep(BLEND_S + 0.5)
            before = len(robot.targets)
            await asyncio.sleep(2.5)  # the breath would peak here
            heads = [h for h, _, _ in robot.targets[before:] if h is not None]
            antennas = [a for _, a, _ in robot.targets[before:] if a is not None]
            return heads, antennas

    heads, antennas = asyncio.run(run())
    assert all(
        _yaw_pitch_deg(h)[0] == pytest.approx(AIM_YAW_DEG, abs=0.3) for h in heads
    )
    assert max(float(h[2, 3]) for h in heads) < 1e-4  # no breath, no roaming
    spread = np.ptp(np.degrees(np.array(antennas)), axis=0)
    assert spread.max() > 2.0  # the antennas still roam


class _Nod(IdleMove):
    """A custom idle move lifting the head ``LIFT_MM`` while nobody is tracked, and
    nodding in pitch around the aim while someone is."""

    def offsets(self, t: float) -> IdleOffsets:
        return IdleOffsets(z_mm=LIFT_MM)

    def gaze_offsets(self, t: float) -> IdleOffsets:
        return IdleOffsets(pitch_deg=4.0 * (1.0 - math.cos(2.0 * math.pi * t)) / 2.0)


def test_a_custom_idle_move_sits_still_on_the_aim_unless_it_says_otherwise() -> None:
    async def run(
        factory: IdleMoveFactory,
    ) -> tuple[list[tuple[float, float, float]], list[npt.NDArray[np.float64]], float]:
        robot = FakeReachyMini()
        async with _running(
            MotionSession(robot, presence=True, idle="custom", idle_move=factory)
        ) as session:
            session.set_gaze(GazeAim(_yaw_pose(AIM_YAW_DEG)))
            session.resume()
            await asyncio.sleep(BLEND_S + 0.8)
            before = len(robot.targets)
            await asyncio.sleep(1.0)
            held = [
                (*_yaw_pitch_deg(h), float(h[2, 3]))
                for h, _, _ in robot.targets[before:]
                if h is not None
            ]
            antennas = [a for _, a, _ in robot.targets[before:] if a is not None]
            session.set_gaze(None)
            await asyncio.sleep(BLEND_S + 0.3)
            return held, antennas, float(robot.last_target[0][2, 3])

    held, antennas, released_z = asyncio.run(run(_Lift))
    # no gaze_offsets: the head is the aim, the antennas rest, the lift is gone…
    assert all(y == pytest.approx(AIM_YAW_DEG, abs=0.5) for y, _, _ in held)
    assert all(abs(p) < 0.5 and abs(z) < 1e-4 for _, p, z in held)
    assert all(np.allclose(a, NEUTRAL_ANTENNAS) for a in antennas)
    # …and shows in full once nobody is tracked
    assert released_z == pytest.approx(LIFT_MM / 1000.0, abs=1e-5)

    held, _antennas, _z = asyncio.run(run(_Nod))
    pitches = [p for _, p, _ in held]
    assert all(y == pytest.approx(AIM_YAW_DEG, abs=0.5) for y, _, _ in held)
    assert max(pitches) - min(pitches) > 3.0  # the nod, around the aim


def test_idle_offsets_scaled_multiplies_each_group_by_its_factor() -> None:
    offsets = IdleOffsets(
        z_mm=4.0,
        roll_deg=1.0,
        pitch_deg=-2.0,
        yaw_deg=8.0,
        antenna_right_deg=10.0,
        antenna_left_deg=-6.0,
    )
    assert offsets.scaled(translation=0.5, rotation=0.25, antennas=2.0) == IdleOffsets(
        z_mm=2.0,
        roll_deg=0.25,
        pitch_deg=-0.5,
        yaw_deg=2.0,
        antenna_right_deg=20.0,
        antenna_left_deg=-12.0,
    )
    assert offsets.scaled() == offsets
    assert BreathingMove(random.Random(1)).gaze_offsets(7.0) == BreathingMove(
        random.Random(1)
    ).offsets(7.0).scaled(rotation=BREATHING_GAZE_ROTATION_SCALE)


class _NanGaze(IdleMove):
    def offsets(self, t: float) -> IdleOffsets:
        return IdleOffsets()

    def gaze_offsets(self, t: float) -> IdleOffsets:
        return IdleOffsets(yaw_deg=math.inf)


class _GazeBreaksAfter(IdleMove):
    def offsets(self, t: float) -> IdleOffsets:
        return IdleOffsets()

    def gaze_offsets(self, t: float) -> IdleOffsets:
        if t > 0.1:
            raise RuntimeError("boom")
        return IdleOffsets()


def test_a_bad_gaze_offsets_is_rejected_at_registration() -> None:
    with pytest.raises(ValueError, match="gaze_offsets"):
        MotionSession(
            FakeReachyMini(), presence=True, idle="custom", idle_move=_NanGaze
        )


def test_a_gaze_offsets_raising_while_playing_falls_back_to_the_hold(
    caplog: pytest.LogCaptureFixture,
) -> None:
    async def run() -> list[float]:
        robot = FakeReachyMini()
        async with _running(
            MotionSession(
                robot, presence=True, idle="custom", idle_move=_GazeBreaksAfter
            )
        ) as session:
            session.set_gaze(GazeAim(_yaw_pose(AIM_YAW_DEG)))
            session.resume()
            await asyncio.sleep(2 * BLEND_S + 1.0)  # breaks, then holds on the aim
            return _yaws(robot)

    with caplog.at_level(logging.WARNING, logger="reachy_mini_bridge.motion"):
        yaws = asyncio.run(run())
    warnings = [r for r in caplog.records if "custom idle move failed" in r.message]
    assert len(warnings) == 1
    assert yaws[-1] == pytest.approx(AIM_YAW_DEG, abs=1.0)  # the hold, aimed


@pytest.mark.realtime
def test_a_primary_plays_as_recorded_under_an_aim_then_the_head_returns_to_it() -> None:
    async def run() -> tuple[list[tuple[float, float]], list[float]]:
        robot = FakeReachyMini()
        async with _running(
            MotionSession(robot, presence=True, idle="hold")
        ) as session:
            session.set_gaze(GazeAim(_yaw_pose(AIM_YAW_DEG)))
            session.resume()
            await asyncio.sleep(BLEND_S + 0.8)
            future = session.submit(_TestPrimary(duration=0.6, z=0.01), None).done
            await asyncio.sleep(BLEND_S + 0.1)  # the trajectory is playing
            before = len(robot.targets)
            await asyncio.sleep(0.3)
            during = [
                (_yaw_pitch_deg(h)[0], float(h[2, 3]))
                for h, _, _ in robot.targets[before:]
                if h is not None
            ]
            await asyncio.wrap_future(future)
            before = len(robot.targets)
            await asyncio.sleep(2 * BLEND_S + 0.5)
            return during, _yaws(robot, before)

    during, after = asyncio.run(run())
    assert during
    assert all(abs(y) < 1e-6 and z == pytest.approx(0.01) for y, z in during)
    assert after[-1] == pytest.approx(AIM_YAW_DEG, abs=1.0)
    assert max(abs(b - a) for a, b in itertools.pairwise(after)) < MAX_GAZE_STEP_DEG


@pytest.mark.realtime
def test_the_history_records_the_head_pose_the_robot_reports(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The actual head, not the commanded one — recorded whether or not the loop
    commands: here a paused loop, while another writer turns the head at 20 deg/s."""
    robot = FakeReachyMini()
    t0 = time.perf_counter()
    monkeypatch.setattr(
        robot,
        "get_current_head_pose",
        lambda: _yaw_pose(20.0 * (time.perf_counter() - t0)),
    )

    async def run() -> tuple[float, float, float, float]:
        async with _running(
            MotionSession(robot, presence=True, idle="hold")
        ) as session:
            await asyncio.sleep(1.5)
            now = time.perf_counter()
            return (
                now - t0,
                _yaw_pitch_deg(session.head_pose_at(now - 0.5))[0],
                _yaw_pitch_deg(session.head_pose_at(now - 10.0))[0],
                _yaw_pitch_deg(session.head_pose_at(now + 1.0))[0],
            )

    elapsed, half_ago, oldest, latest = asyncio.run(run())
    assert robot.targets == []  # paused: nothing commanded
    assert half_ago == pytest.approx(20.0 * (elapsed - 0.5), abs=1.0)
    assert oldest == pytest.approx(0.0, abs=1.0)  # the first recorded
    assert latest == pytest.approx(20.0 * elapsed, abs=1.0)
    assert GAZE_HISTORY_S > 1.5  # all of it kept


def test_head_pose_at_reads_the_robot_before_anything_is_recorded() -> None:
    robot = FakeReachyMini()
    elsewhere = _yaw_pose(12.0)
    robot.set_target(head=elsewhere)
    session = MotionSession(robot, presence=True, idle="hold")  # not started
    np.testing.assert_allclose(
        session.head_pose_at(time.perf_counter() - 0.3), elsewhere
    )


def test_start_twice_raises_and_stop_is_idempotent() -> None:
    async def run() -> FakeReachyMini:
        robot = FakeReachyMini()
        session = MotionSession(robot, presence=False, idle="hold")
        await session.stop()  # never started: a no-op
        await session.start()
        with pytest.raises(BridgeError):
            await session.start()
        await session.stop()
        await session.stop()  # already stopped: a no-op
        return robot

    robot = asyncio.run(run())
    assert robot.targets == []


# --- the loop stops the sound it started (specs/motion/motion.md "Emotions through the loop")


def test_the_loop_stops_only_the_sound_it_started_with_its_token() -> None:
    """A queued primary dropped never started its sound and has nothing stopped; the
    playing one's sound is stopped with the very token its start returned, so the
    player can tell it was replaced. Both drops are acknowledged."""

    async def run() -> tuple[list[Path], list[object], list[object], bool, bool]:
        robot = FakeReachyMini()
        started: list[Path] = []
        tokens: list[object] = []
        stopped: list[object] = []

        def start(path: Path) -> object:
            started.append(path)
            tokens.append(object())
            return tokens[-1]

        session = MotionSession(
            robot,
            presence=True,
            idle="breathing",
            start_sound=start,
            stop_sound=stopped.append,
        )
        async with _running(session):
            session.resume()
            first = session.submit(_TestPrimary(0.6, 0.02), Path("one.ogg"))
            second = session.submit(_TestPrimary(0.6, 0.02), Path("two.ogg"))
            while not started:
                await asyncio.sleep(0.01)
            second.done.cancel()  # queued: its sound never started
            queued_acked = await asyncio.to_thread(second.dropped.wait, 0.5)
            assert stopped == []
            first.done.cancel()  # playing, its sound started: stopped by the loop
            playing_acked = await asyncio.to_thread(first.dropped.wait, 0.5)
        return started, tokens, stopped, queued_acked, playing_acked

    started, tokens, stopped, queued_acked, playing_acked = asyncio.run(run())
    assert started == [Path("one.ogg")]
    assert stopped == tokens
    assert queued_acked and playing_acked


def test_a_failing_primary_has_its_sound_stopped_before_the_failure_is_raised() -> None:
    class _Boom(_TestPrimary):
        def evaluate(self, t: float) -> Any:
            if t > 0.05:
                raise RuntimeError("boom")
            return super().evaluate(t)

    async def run() -> tuple[int, bool]:
        robot = FakeReachyMini()
        stops: list[float] = []
        session = MotionSession(
            robot,
            presence=True,
            idle="hold",
            stop_sound=lambda token: stops.append(1.0),
        )
        async with _running(session):
            session.resume()
            primary = session.submit(_Boom(0.5, 0.02), Path("one.ogg"))
            with pytest.raises(RuntimeError, match="boom"):
                await asyncio.wrap_future(primary.done)
            return len(stops), primary.dropped.is_set()

    assert asyncio.run(run()) == (1, True)


def test_motor_pause_stops_owned_sound_and_acknowledges_all_primaries() -> None:
    async def run() -> None:
        robot = FakeReachyMini()
        stopped: list[object] = []
        token = object()
        started = threading.Event()

        def start_sound(path: Path) -> object:
            started.set()
            return token

        session = MotionSession(
            robot,
            presence=True,
            idle="hold",
            start_sound=start_sound,
            stop_sound=stopped.append,
        )
        async with _running(session):
            session.resume()
            first = session.submit(_TestPrimary(2, 0.02), Path("one.ogg"))
            second = session.submit(_TestPrimary(2, 0.02), Path("two.ogg"))
            assert await asyncio.to_thread(started.wait, 2)
            session.pause()
            for primary in (first, second):
                with pytest.raises(BridgeError, match="motors left"):
                    await asyncio.wrap_future(primary.done)
                assert primary.dropped.is_set()
                assert stopped == [token]
            sent = len(robot.targets)
            await asyncio.sleep(0.15)
            assert len(robot.targets) == sent  # paused: nothing commanded
            session.resume()
            await asyncio.wrap_future(
                session.submit(_TestPrimary(0.05, 0.02), None).done
            )

    asyncio.run(run())


# --- a lost connection at a primary's entry (specs/motion/motion.md "Lifecycle") ----------


def test_a_lost_connection_at_a_primary_entry_fails_it_with_the_queue(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A present-pose read failing with a lost connection as a primary enters hands it
    back to the queue: every queued primary fails with the lost-connection `BridgeError`
    and the loop pauses for good."""
    error = ConnectionError("Lost connection with the server.")

    async def run() -> tuple[
        concurrent.futures.Future[None], concurrent.futures.Future[None], int
    ]:
        robot = FakeReachyMini()

        def head_pose() -> npt.NDArray[np.float64]:
            raise error

        session = MotionSession(robot, presence=False, idle="breathing")
        async with _running(session):
            session.resume()
            await asyncio.sleep(0.1)  # presence off: idle, nothing commanded
            monkeypatch.setattr(robot, "get_current_head_pose", head_pose)
            first = session.submit(_TestPrimary(0.5, 0.02), None).done
            second = session.submit(_TestPrimary(0.5, 0.02), None).done
            await asyncio.sleep(0.2)
            sent = len(robot.targets)
        return first, second, sent

    first, second, sent = asyncio.run(run())
    for future in (first, second):
        exc = future.exception(timeout=1)
        assert isinstance(exc, BridgeError) and exc.__cause__ is error
    assert sent == 0


# --- within reach (specs/motion/motion.md "Within reach") --------------------------------


def _shares_pose(shares: tuple[float, float, float, float]) -> npt.NDArray[np.float64]:
    """A stand-in pose that carries the shares it was composed with."""
    pose = np.eye(4)
    pose[0, :4] = shares
    return pose


def _shares_of(pose: npt.NDArray[np.float64]) -> tuple[float, ...]:
    return tuple(float(v) for v in pose[0, :4])


@pytest.mark.parametrize(
    ("fits", "expected"),
    [
        (lambda s: True, (1.0, 1.0, 1.0, 1.0)),
        (
            lambda s: s[0] <= 0.5 + 1e-9,
            (0.5, 1.0, 1.0, 1.0),
        ),  # the idle motion goes first
        (
            lambda s: s[0] == 0.0 and s[1] <= 0.3 + 1e-9,
            (0.0, 0.3, 1.0, 1.0),
        ),  # then the offset
        (
            lambda s: s[:2] == (0.0, 0.0) and s[2] <= 0.5 + 1e-9,
            (0.0, 0.0, 0.5, 1.0),
        ),  # the roll
        (
            lambda s: s[:3] == (0.0, 0.0, 0.0) and s[3] <= 0.2 + 1e-9,
            (0.0, 0.0, 0.0, 0.2),
        ),
        (lambda s: False, (0.0, 0.0, 0.0, 0.0)),  # nothing fits: the rest pose
    ],
)
def test_the_reach_search_gives_up_the_idle_motion_then_the_offset_then_the_roll(
    fits: Any, expected: tuple[float, ...]
) -> None:
    shares, pose = within_reach(
        _shares_pose, FULL_SHARES, lambda p: fits(_shares_of(p))
    )
    assert shares == pytest.approx(expected)
    assert _shares_of(pose) == pytest.approx(expected)


def _turned_aim(yaw_deg: float, roll_deg: float, offset_m: float) -> GazeAim:
    return GazeAim(_yaw_pose(yaw_deg), math.radians(roll_deg), offset_m)


def _along_look_mm(head: npt.NDArray[np.float64], yaw_deg: float) -> float:
    forward = np.array(
        [math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))]
    )
    return float(head[:2, 3] @ forward) * 1000.0


def _roll_of(head: npt.NDArray[np.float64]) -> float:
    return float(Rotation.from_matrix(head[:3, :3]).as_euler("ZYX", degrees=True)[2])


def test_upstream_kinematics_solve_every_pose_the_gaze_layer_sends() -> None:
    """A full retreat with a 25° roll at 45° of yaw has no solution (measured 2026-11-03:
    upstream's analytical IK refuses that pair from 38° of yaw), breathing on top: the
    loop sends what does, the roll kept and the retreat cut, every tick."""
    reachable = analytical_reach()
    assert not reachable(_turned_aim(45.0, 25.0, -0.025).pose(), 0.0)

    async def run() -> list[npt.NDArray[np.float64]]:
        robot = FakeReachyMini()
        async with _running(
            MotionSession(robot, presence=True, idle="breathing")
        ) as session:
            session.resume()
            await asyncio.sleep(BLEND_S + 0.1)
            before = len(robot.targets)
            session.set_gaze(_turned_aim(45.0, 25.0, -0.025), focus=True)
            await asyncio.sleep(1.5)
            return [h for h, _, _ in robot.targets[before:] if h is not None]

    heads = asyncio.run(run())
    assert all(reachable(h, 0.0) for h in heads)
    settled = heads[-1]
    assert _roll_of(settled) == pytest.approx(25.0, abs=1.0)  # the mirror kept
    assert -25.0 < _along_look_mm(settled, 45.0) < 0.0  # the retreat cut, not dropped


def test_a_share_given_up_returns_gradually_once_it_fits() -> None:
    """The offset out of reach for the first second, then within it: the lean comes
    back at REACH_RECOVER_PER_S of its share a second — bounded by the time since the
    loop last found it out of reach, whatever the tick rate — never in a step.

    The loop only learns that the offset fits on a tick, so it counts the recovery from
    its last check, the last moment it knew the offset did not fit. On a slow machine
    that check can be well before the opening; the bound is measured from it."""
    opened_at: list[float] = []
    checked_at: list[float] = []  # every reach check the loop made, in order

    def reachable(pose: npt.NDArray[np.float64], _body_yaw: float) -> bool:
        now = time.perf_counter()
        checked_at.append(now)
        if opened_at and now >= opened_at[0]:
            return True
        return float(np.linalg.norm(pose[:2, 3])) < 1e-6

    async def run() -> tuple[float, float, list[tuple[float, float]]]:
        robot = FakeReachyMini()
        async with _running(
            MotionSession(robot, presence=True, idle="hold", reachable=reachable)
        ) as session:
            session.resume()
            await asyncio.sleep(BLEND_S + 0.1)
            session.set_gaze(_turned_aim(0.0, 0.0, 0.012), focus=True)
            await asyncio.sleep(1.0)  # eased onto the aim, the lean held back
            held = _along_look_mm(robot.targets[-1][0], 0.0)  # type: ignore[arg-type]
            opened_at.append(time.perf_counter())
            samples: list[tuple[float, float]] = []
            while (t := time.perf_counter() - opened_at[0]) < 1.6:
                head = robot.targets[-1][0]
                if head is not None:
                    samples.append((t, _along_look_mm(head, 0.0)))
                await asyncio.sleep(0.01)
            # How long before the opening the loop last found the offset out of reach.
            last_refused = max(c for c in checked_at if c < opened_at[0])
            return held, opened_at[0] - last_refused, samples

    held, since_check, samples = asyncio.run(run())
    assert held == pytest.approx(0.0, abs=0.05)
    assert samples[-1][1] == pytest.approx(12.0, abs=0.3)
    # Never ahead of the recovery rate, counted from the loop's last refusal (0.05 mm of
    # rounding slack). A recovery that jumped or ignored the rate would break it.
    rate_mm_s = 12.0 * REACH_RECOVER_PER_S
    assert all(lean <= rate_mm_s * (t + since_check) + 0.05 for t, lean in samples)


def test_at_the_edge_of_reach_the_head_holds_still() -> None:
    """An offset reachable to 10 mm of the 25 asked: the loop settles at the edge and
    stays there — it never recovers, fails and cuts again tick after tick."""

    def reachable(pose: npt.NDArray[np.float64], _body_yaw: float) -> bool:
        return float(np.linalg.norm(pose[:2, 3])) <= 0.010

    async def run() -> list[float]:
        robot = FakeReachyMini()
        async with _running(
            MotionSession(robot, presence=True, idle="hold", reachable=reachable)
        ) as session:
            session.resume()
            await asyncio.sleep(BLEND_S + 0.1)
            session.set_gaze(_turned_aim(0.0, 0.0, 0.025), focus=True)
            await asyncio.sleep(2.0)
            before = len(robot.targets)
            await asyncio.sleep(1.0)
            return [
                _along_look_mm(h, 0.0)
                for h, _, _ in robot.targets[before:]
                if h is not None
            ]

    leans = asyncio.run(run())
    assert all(lean <= 10.0 + 1e-6 for lean in leans)
    # still: never cut again — a cut drops the offset by a tenth of its share, 2.5 mm.
    # A late tick's recovery step can overshoot the edge and hold short of it; a later,
    # shorter one then fits and creeps closer, so the lean may still rise by under a
    # tick's recovery (REACH_RECOVER_PER_S, 0.4 mm at 60 Hz) but never falls
    assert all(b >= a - 1e-6 for a, b in itertools.pairwise(leans))
    assert max(leans) - min(leans) < 0.5
    assert min(leans) > 7.0  # near the edge, not far inside it


# --- the body yaw: the base toward the person (specs/motion/motion.md "The body yaw") ---

FOLLOWING = BaseFollowingSettings(
    enabled=True, deadband_deg=20.0, hold_s=1.0, lag_s=0.8
)
# A turn of 40° begins after the lag and settles within a degree about 3.5 s later
# (two stages of 0.6 s).
TURN_S = 5.5
# The ease peaks near 37°/s on a 60° turn: under a degree a tick at 60 Hz, and a tick
# that ran late (a loaded CI runner) steps by at most 0.2 s of it, 8°; a snap would be
# the whole turn.
MAX_BODY_YAW_STEP_DEG = 12.0


def _body_yaws(robot: FakeReachyMini, since: int = 0) -> list[float]:
    return [math.degrees(y) for _, _, y in robot.targets[since:] if y is not None]


def _relative_yaws(robot: FakeReachyMini, since: int = 0) -> list[float]:
    """The head's yaw relative to the base, per target: the move-frame yaw."""
    return [
        math.degrees(yaw_of(unframed(h, y)))
        for h, _, y in robot.targets[since:]
        if h is not None and y is not None
    ]


def _no_step(values: list[float], bound: float = MAX_BODY_YAW_STEP_DEG) -> None:
    assert values, "nothing recorded"
    assert max(abs(b - a) for a, b in itertools.pairwise(values)) < bound


async def _turned(session: MotionSession, robot: FakeReachyMini, yaw_deg: float) -> int:
    """Resume the session, aim it at ``yaw_deg`` and wait for the base to settle
    there; returns the target index the settled stream starts at."""
    session.resume()
    await asyncio.sleep(BLEND_S + 0.1)
    session.set_gaze(GazeAim(_yaw_pose(yaw_deg)))
    await asyncio.sleep(TURN_S)
    assert _body_yaws(robot)[-1] == pytest.approx(yaw_deg, abs=1.0)
    return len(robot.targets)


def test_an_aim_past_the_deadband_turns_the_base_onto_it_and_one_inside_does_not() -> (
    None
):
    """A turn: the head leads — the base has not moved while the lag runs — then the
    recorded body yaw eases from 0 onto the aim's yaw with no step, the head's world
    yaw on the aim throughout and the head square on the base once settled; an aim
    moved 10° — inside the deadband — leaves the base where it is."""

    async def run() -> tuple[float, list[float], list[float], list[float], list[float]]:
        robot = FakeReachyMini()
        async with _running(
            MotionSession(robot, presence=True, idle="hold", base_following=FOLLOWING)
        ) as session:
            session.resume()
            await asyncio.sleep(BLEND_S + 0.1)
            before = len(robot.targets)
            session.set_gaze(GazeAim(_yaw_pose(40.0)))
            await asyncio.sleep(FOLLOWING.lag_s - 0.2)
            during_lag = session.body_yaw
            await asyncio.sleep(TURN_S)
            turn, heads = _body_yaws(robot, before), _yaws(robot, before)
            relative = _relative_yaws(robot, before)
            before = len(robot.targets)
            session.set_gaze(GazeAim(_yaw_pose(50.0)))
            await asyncio.sleep(1.5)
            return during_lag, turn, heads, relative, _body_yaws(robot, before)

    during_lag, turn, heads, relative, inside = asyncio.run(run())
    assert during_lag == 0.0  # the head leads: the base waits out the lag
    assert turn[0] == pytest.approx(0.0, abs=0.5)
    assert all(b >= a - 1e-6 for a, b in itertools.pairwise(turn))  # only ever toward
    assert turn[-1] == pytest.approx(40.0, abs=1.0)
    _no_step(turn)
    assert heads[-1] == pytest.approx(40.0, abs=1.0)  # the head on the aim
    assert relative[-1] == pytest.approx(0.0, abs=1.5)  # and square on the base
    assert all(y == pytest.approx(turn[-1], abs=0.5) for y in inside)


def test_the_goal_follows_a_person_moving_during_the_turn() -> None:
    """The goal is the aim's yaw itself while the turn lasts: an aim moved from 40° to
    60° a third of the way in is followed through, with no pause and no step."""

    async def run() -> list[float]:
        robot = FakeReachyMini()
        async with _running(
            MotionSession(robot, presence=True, idle="hold", base_following=FOLLOWING)
        ) as session:
            session.resume()
            await asyncio.sleep(BLEND_S + 0.1)
            before = len(robot.targets)
            session.set_gaze(GazeAim(_yaw_pose(40.0)))
            await asyncio.sleep(0.5)
            session.set_gaze(GazeAim(_yaw_pose(60.0)))
            await asyncio.sleep(TURN_S)
            return _body_yaws(robot, before)

    turn = asyncio.run(run())
    assert turn[-1] == pytest.approx(60.0, abs=1.0)
    assert all(b >= a - 1e-6 for a, b in itertools.pairwise(turn))
    _no_step(turn)


@pytest.mark.realtime
def test_an_emotion_plays_in_the_body_yaw_frame_with_no_swing_to_the_front() -> None:
    """The base turned onto a person, an emotion plays toward them: body yaw stays at
    the turn's value throughout — entry blend, trajectory, exit blend — and every head
    pose is the recording's rotated by it (the primary faces the front in its own
    frame, so its world yaw is the body yaw)."""

    async def run() -> tuple[list[float], list[float], list[float]]:
        robot = FakeReachyMini()
        async with _running(
            MotionSession(robot, presence=True, idle="hold", base_following=FOLLOWING)
        ) as session:
            since = await _turned(session, robot, 40.0)
            primary = session.submit(_TestPrimary(0.6, z=0.02), sound_path=None)
            await asyncio.wait_for(asyncio.wrap_future(primary.done), timeout=3.0)
            await asyncio.sleep(BLEND_S + 0.2)  # the idle re-entry after it
            heads = [h for h, _, _ in robot.targets[since:] if h is not None]
            return (
                _body_yaws(robot, since),
                [_yaw_pitch_deg(h)[0] for h in heads],
                [float(h[2, 3]) for h in heads],
            )

    body_yaws, head_yaws, zs = asyncio.run(run())
    assert min(body_yaws) > 39.0 and max(body_yaws) < 41.0
    assert all(y == pytest.approx(40.0, abs=1.0) for y in head_yaws)
    assert max(zs) == pytest.approx(0.02, abs=0.002)  # the emotion did play


@pytest.mark.realtime
def test_a_cancelled_emotion_leaves_the_session_on_the_body_yaw() -> None:
    async def run() -> list[float]:
        robot = FakeReachyMini()
        async with _running(
            MotionSession(robot, presence=True, idle="hold", base_following=FOLLOWING)
        ) as session:
            since = await _turned(session, robot, 40.0)
            primary = session.submit(_TestPrimary(5.0, z=0.02), sound_path=None)
            await asyncio.sleep(BLEND_S + 0.3)
            primary.done.cancel()
            await asyncio.to_thread(primary.dropped.wait, 1.0)
            await asyncio.sleep(1.0)
            return _body_yaws(robot, since)

    body_yaws = asyncio.run(run())
    assert min(body_yaws) > 39.0 and max(body_yaws) < 41.0


def test_the_body_yaw_holds_past_the_loss_and_returns_after_the_hold() -> None:
    """The aim withdrawn, the base stays where the person was for ``hold_s``, then
    eases back to the front with no step."""

    async def run() -> tuple[list[float], list[float]]:
        robot = FakeReachyMini()
        async with _running(
            MotionSession(robot, presence=True, idle="hold", base_following=FOLLOWING)
        ) as session:
            since = await _turned(session, robot, 40.0)
            session.set_gaze(None)
            await asyncio.sleep(FOLLOWING.hold_s - 0.3)
            held = _body_yaws(robot, since)
            since = len(robot.targets)
            await asyncio.sleep(0.3 + TURN_S)
            return held, _body_yaws(robot, since)

    held, back = asyncio.run(run())
    assert all(y == pytest.approx(40.0, abs=0.5) for y in held)
    assert back[-1] == pytest.approx(0.0, abs=1.0)
    # only ever toward the front (the turn's last tenth of a degree may still creep
    # the other way while the hold lasts)
    assert all(b <= a + 0.05 for a, b in itertools.pairwise(back))
    _no_step(back)


def test_base_following_off_keeps_the_base_on_the_front_and_switching_it_off_eases_back() -> (
    None
):
    async def run() -> tuple[list[float], list[float], list[float]]:
        robot = FakeReachyMini()
        async with _running(
            MotionSession(
                robot,
                presence=True,
                idle="hold",
                base_following=BaseFollowingSettings(enabled=False),
            )
        ) as session:
            session.resume()
            await asyncio.sleep(BLEND_S + 0.1)
            session.set_gaze(GazeAim(_yaw_pose(40.0)))
            await asyncio.sleep(1.5)
            off = _body_yaws(robot)
            heads_off = _yaws(robot)
            session.set_base_following(FOLLOWING)
            await asyncio.sleep(TURN_S)
            assert _body_yaws(robot)[-1] == pytest.approx(40.0, abs=1.0)
            since = len(robot.targets)
            session.set_base_following(BaseFollowingSettings(enabled=False))
            await asyncio.sleep(TURN_S + 1.0)  # the ease's tail, to the pin
            return off, heads_off, _body_yaws(robot, since)

    off, heads_off, back = asyncio.run(run())
    assert all(y == 0.0 for y in off)
    assert heads_off[-1] == pytest.approx(40.0, abs=1.0)  # the head alone turned
    assert back[-1] == 0.0  # pinned on the front once there
    _no_step(back)


def test_a_change_during_an_emotion_waits_for_the_idle_entry() -> None:
    async def run() -> tuple[list[float], list[float]]:
        robot = FakeReachyMini()
        async with _running(
            MotionSession(robot, presence=True, idle="hold", base_following=FOLLOWING)
        ) as session:
            since = await _turned(session, robot, 40.0)
            primary = session.submit(_TestPrimary(1.0, z=0.02), sound_path=None)
            await asyncio.sleep(0.2)
            session.set_gaze(GazeAim(_yaw_pose(-40.0)))
            await asyncio.wait_for(asyncio.wrap_future(primary.done), timeout=3.0)
            during = _body_yaws(robot, since)
            since = len(robot.targets)
            await asyncio.sleep(BLEND_S + TURN_S)
            return during, _body_yaws(robot, since)

    during, after = asyncio.run(run())
    assert during[0] == pytest.approx(40.0, abs=1.0)
    assert max(during) - min(during) < 0.05  # frozen for the emotion's length
    assert after[-1] == pytest.approx(-40.0, abs=1.0)


def test_a_resume_adopts_the_robot_s_base_and_blends_from_there() -> None:
    """A robot whose base is turned (an earlier app, upstream's own override): the
    body yaw starts there, the first blend from the present pose, and with nobody
    followed the base eases to the front."""

    async def run() -> tuple[list[float], list[float]]:
        robot = FakeReachyMini()
        robot.set_target(
            head=rz(math.radians(30.0)),
            antennas=NEUTRAL_ANTENNAS.copy(),
            body_yaw=math.radians(30.0),
        )
        since = len(robot.targets)
        async with _running(
            MotionSession(robot, presence=True, idle="hold", base_following=FOLLOWING)
        ) as session:
            session.resume()
            await asyncio.sleep(TURN_S)
            return _body_yaws(robot, since), _yaws(robot, since)

    body_yaws, head_yaws = asyncio.run(run())
    assert body_yaws[0] == pytest.approx(30.0, abs=0.5)
    assert head_yaws[0] == pytest.approx(30.0, abs=0.5)
    assert body_yaws[-1] == pytest.approx(0.0, abs=1.0)
    _no_step(body_yaws)
    _no_step(head_yaws)


def test_the_exit_ends_facing_the_front() -> None:
    async def run() -> tuple[float, float, float]:
        robot = FakeReachyMini()
        session = MotionSession(
            robot, presence=True, idle="breathing", base_following=FOLLOWING
        )
        await session.start()
        await _turned(session, robot, 40.0)
        started = time.perf_counter()
        await session.stop()
        head, _, body_yaw = robot.targets[-1]
        assert head is not None and body_yaw is not None
        return (
            time.perf_counter() - started,
            math.degrees(body_yaw),
            _yaw_pitch_deg(head)[0],
        )

    took, body_yaw, head_yaw = asyncio.run(run())
    assert abs(body_yaw) < 0.5
    assert abs(head_yaw) < 0.5
    assert BODY_YAW_EXIT_S - 0.2 < took < BODY_YAW_EXIT_S + 1.0


def test_the_ease_starts_at_rest_follows_a_moving_goal_and_settles_in_time() -> None:
    """The two-stage ease on its own: zero velocity at the start of a turn, about 90 %
    of a step in 2.3 s, and a goal moved later changes the velocity by a little, not
    the position by a step."""
    dt = 1.0 / CONTROL_HZ
    value = mid = 0.0
    steps: list[float] = []
    for i in range(int(5.5 * CONTROL_HZ)):
        goal = 1.0 if i < 2.5 * CONTROL_HZ else 1.5  # the goal moves at 2.5 s
        new, mid = body_yaw_ease(value, mid, goal, dt)
        steps.append(new - value)
        value = new
    assert steps[0] < 0.1 * dt / BODY_YAW_EASE_TAU_S  # at rest: a second-order start
    at_2_3_s = sum(steps[: int(2.3 * CONTROL_HZ)])
    assert 0.85 < at_2_3_s < 0.95  # 0.89 of the step
    assert max(abs(b - a) for a, b in itertools.pairwise(steps)) < 0.1 * max(steps)
    assert value == pytest.approx(1.5, abs=0.06)  # three seconds after the goal moved


def test_the_base_turned_keeps_the_posture_whole_at_the_far_side() -> None:
    """A full retreat with a 25° roll at 60° of yaw, refused on a front-facing base,
    is reachable once the base has turned: through the loop, the base turns onto the
    person and the posture comes back whole, every target solvable at its body yaw."""
    reachable = analytical_reach()
    aim = _turned_aim(60.0, 25.0, -0.025)
    assert not reachable(aim.pose(), 0.0)
    assert reachable(aim.pose(), math.radians(60.0))

    async def run() -> tuple[list[tuple[npt.NDArray[np.float64], float]], float]:
        robot = FakeReachyMini()
        async with _running(
            MotionSession(robot, presence=True, idle="hold", base_following=FOLLOWING)
        ) as session:
            session.resume()
            await asyncio.sleep(BLEND_S + 0.1)
            before = len(robot.targets)
            session.set_gaze(aim, focus=True)
            await asyncio.sleep(TURN_S + 1.5)  # the turn, then the shares' recovery
            return [
                (h, y)
                for h, _, y in robot.targets[before:]
                if h is not None and y is not None
            ], session.body_yaw

    targets, body_yaw = asyncio.run(run())
    assert all(reachable(h, y) for h, y in targets)
    settled_head, settled_yaw = targets[-1]
    assert math.degrees(settled_yaw) == pytest.approx(60.0, abs=1.0)
    assert math.degrees(body_yaw) == pytest.approx(60.0, abs=1.0)
    assert _roll_of(settled_head) == pytest.approx(25.0, abs=1.0)
    assert _along_look_mm(settled_head, 60.0) == pytest.approx(-25.0, abs=0.5)


# --- the tilt limit (specs/motion/motion.md "The tilt limit") ---------------------------


def _raised(
    yaw_deg: float, pitch_up_deg: float, roll_deg: float = 0.0
) -> npt.NDArray[np.float64]:
    """A head pose turned ``yaw_deg``, looking ``pitch_up_deg`` up, rolled ``roll_deg``,
    with a translation to see it kept."""
    pose = IdleOffsets(
        yaw_deg=yaw_deg, pitch_deg=-pitch_up_deg, roll_deg=roll_deg, z_mm=4.0
    ).pose()[0]
    pose[:2, 3] = (0.01, -0.005)
    return pose


@pytest.mark.parametrize(
    ("yaw", "up", "roll"),
    [(0.0, 40.0, 0.0), (30.0, 40.0, 0.0), (-45.0, 32.0, 10.0), (20.0, 0.0, 30.0)],
)
def test_the_tilt_limit_brings_the_head_to_it_and_keeps_where_it_faces(
    yaw: float, up: float, roll: float
) -> None:
    """Past the limit the head comes back to it exactly, facing the same way about the
    vertical, its translation untouched, and turned by little more than the excess."""
    pose = _raised(yaw, up, roll)
    held = within_tilt(pose, math.radians(25.0))
    assert math.degrees(tilt_of(held)) == pytest.approx(25.0, abs=1e-6)
    assert math.degrees(yaw_of(held)) == pytest.approx(
        math.degrees(yaw_of(pose)), abs=1e-6
    )
    assert np.allclose(held[:3, 3], pose[:3, 3])
    turned = math.degrees(
        math.acos(np.clip((np.trace(held[:3, :3].T @ pose[:3, :3]) - 1) / 2, -1, 1))
    )
    excess = math.degrees(tilt_of(pose)) - 25.0
    assert excess - 1e-6 <= turned <= excess + 2.0


def test_a_pose_within_the_tilt_limit_is_left_alone() -> None:
    pose = _raised(30.0, 20.0, 3.0)
    assert np.array_equal(within_tilt(pose, math.radians(25.0)), pose)


def test_the_gaze_layer_holds_a_raised_aim_at_the_tilt_limit_and_follows_its_yaw() -> (
    None
):
    """A person well above the head: every target the loop sends tilts no more than the
    limit, the head settles on the person's yaw at the limit, and a smaller limit holds
    the head lower."""

    async def run(limit: float) -> list[npt.NDArray[np.float64]]:
        robot = FakeReachyMini()
        async with _running(
            MotionSession(
                robot,
                presence=True,
                idle="breathing",
                base_following=BaseFollowingSettings(enabled=False),
                max_tilt_deg=limit,
            )
        ) as session:
            session.resume()
            await asyncio.sleep(BLEND_S + 0.1)
            before = len(robot.targets)
            session.set_gaze(GazeAim(_look(20.0, 42.0)))
            await asyncio.sleep(1.5)
            return [h for h, _, _ in robot.targets[before:] if h is not None]

    for limit in (25.0, 18.0):
        heads = asyncio.run(run(limit))
        assert max(math.degrees(tilt_of(h)) for h in heads) <= limit + 1e-6
        settled = heads[-1]
        assert math.degrees(tilt_of(settled)) == pytest.approx(limit, abs=1.5)
        assert math.degrees(yaw_of(settled)) == pytest.approx(20.0, abs=1.5)


def _look(yaw_deg: float, up_deg: float) -> npt.NDArray[np.float64]:
    """The look-at pose toward a direction ``up_deg`` above the horizon at ``yaw_deg``,
    upstream's shortest rotation, as the tracker builds it."""
    from reachy_mini.vision.look_at import look_at_world_pose

    a, e = math.radians(yaw_deg), math.radians(up_deg)
    return look_at_world_pose(
        math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)
    )
