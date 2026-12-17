"""E2E tier: the bridge's lifecycle on a live daemon (specs/core/bridge.md "Lifecycle").

`connect()` gets everything ready — the connection, the media pipelines, the checks — and
runs nothing: the head stays where it is until `start()`, and the microphone's capture,
running from `connect()` on, reaches no subscriber until the session starts, its backlog
discarded (specs/audio/microphone.md "The backlog, discarded at start").

Each test opens a bridge of its own on the run's daemon, outside `live_bridge`: pytest
finalises a module's fixtures when it leaves the module, so no other module's bridge
drives the head meanwhile, and these tests run one bridge at a time.
"""

from __future__ import annotations

import asyncio
import time
from typing import Any

import pytest

from reachy_mini_bridge import ReachyMiniConfig
from reachy_mini_bridge.bridge import ReachyMiniBridge
from reachy_mini_bridge.motion import BREATH_REST_S, BREATH_S
from reachy_mini_bridge.testing import BridgeLoop, _daemon


def _bridge(live_daemon: tuple[str, int]) -> ReachyMiniBridge:
    host, port = live_daemon
    return ReachyMiniBridge(
        ReachyMiniConfig(
            backend=_daemon.backend(), robot=_daemon.robot_options(host, port)
        )
    )


async def _z_range(robot: Any, seconds: float) -> float:
    """The head's travel on the z axis over ``seconds``, as the daemon reports it."""
    zs: list[float] = []
    deadline = time.perf_counter() + seconds
    while time.perf_counter() < deadline:
        pose = await asyncio.to_thread(robot.get_current_head_pose)
        zs.append(float(pose[2, 3]))
        await asyncio.sleep(0.1)
    return max(zs) - min(zs)


@pytest.mark.requires("motion")
def test_connect_moves_nothing_and_start_brings_the_idle_move(
    live_daemon: tuple[str, int],
) -> None:
    bridge = _bridge(live_daemon)

    async def scenario() -> tuple[frozenset[str], float, float]:
        await bridge.connect()
        try:
            capabilities = bridge.capabilities
            still = await _z_range(bridge.robot, 2.0)
            await bridge.start()
            await bridge.set_motors_state("enabled")
            await asyncio.sleep(1.0)
            # long enough to always contain a whole breath, wherever the sample starts
            breathing = await _z_range(bridge.robot, BREATH_S + BREATH_REST_S[1] + 1.0)
            await bridge.stop()
            assert bridge.connected and not bridge.running
        finally:
            await bridge.disconnect()
        return capabilities, still, breathing

    with BridgeLoop() as loop:
        capabilities, still, breathing = loop.run(scenario())
    print(f"\n[e2e] z range connected {still:.4f} m, running {breathing:.4f} m")
    assert "motion" in capabilities
    assert still < 0.001  # nothing commands the head while connected
    assert breathing >= 0.002  # the idle move, once the session runs


@pytest.mark.requires("audio")
def test_the_capture_queued_while_connected_never_reaches_the_session(
    live_daemon: tuple[str, int],
) -> None:
    """A second of capture queues upstream while the bridge is connected and nobody
    reads; the session's feed starts from live chunks, so what it has published soon
    after ``start()`` is what that time holds, not a second's backlog on top."""
    bridge = _bridge(live_daemon)

    async def scenario() -> tuple[frozenset[str], int, float]:
        await bridge.connect()
        try:
            capabilities = bridge.capabilities
            await asyncio.sleep(1.0)  # the capture queues meanwhile
            before = bridge.mic.published_count
            started = time.perf_counter()
            await bridge.start()
            await asyncio.sleep(0.3)
            published = bridge.mic.published_count - before
            elapsed = time.perf_counter() - started
        finally:
            await bridge.disconnect()
        return capabilities, published, elapsed

    with BridgeLoop() as loop:
        capabilities, published, elapsed = loop.run(scenario())
    print(f"\n[e2e] {published} chunks published {elapsed:.2f} s after start")
    assert "audio" in capabilities
    assert published > 0
    # 10 ms chunks: at most what the time since start holds, with slack for a chunk
    # in flight — far below the hundred a second's backlog would add.
    assert published <= elapsed / 0.01 * 1.5 + 5
