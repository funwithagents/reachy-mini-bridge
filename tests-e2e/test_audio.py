"""E2E tier — audio over a live daemon (specs/audio/audio.md, specs/core/bridge.md
"Cancellation"): the daemon's format against the fake's assumptions, the mic tap, `say`
spanning its playback — interrupted by a newer `say`, cancelled —, `play_sound` spanning
its file, a real TTS provider end to end (the local phonon model, no key), and upstream's
head wobbling on the speaker path.

Gated on `audio` (every target; the wobbling tests on `motion` too).

Run explicitly:
    uv run pytest tests-e2e/test_audio.py -rs
    REACHY_MINI_E2E_SIM_VIEWER=1 uv run pytest tests-e2e/test_audio.py -rs
    REACHY_MINI_E2E_TARGET=real uv run pytest tests-e2e/test_audio.py -rs

Every test awaits the bridge through `live_bridge.run(...)`, the harness's one event
loop (specs/testing/testing_support.md "Public surface"); the daemon is the run's, the
bridge session this module's (specs/testing/testing.md "Daemon lifecycle")."""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

from reachy_mini_bridge.audio import TTSEngineSynthesizer
from reachy_mini_bridge.bridge import ReachyMiniBridge
from reachy_mini_bridge.errors import (
    AudioInterruptedError,
    SpeechInterruptedError,
)
from reachy_mini_bridge.motion import (
    BLEND_S,
)
from reachy_mini_bridge.testing import LiveBridge, require_env
from reachy_mini_bridge.testing.gaze import angle_from_neutral_deg

pytestmark = pytest.mark.requires("audio")


class _ToneSynth:
    """Credential-free SpeechSynthesizer: a 16 kHz mono tone (no TTS backend).

    `seconds` of audio at `amplitude`, in 100 ms blocks.
    """

    sample_rate = 16000

    def __init__(self, seconds: float = 1.0, amplitude: float = 0.1) -> None:
        self._blocks = round(seconds * 10)
        self._amplitude = amplitude

    async def synthesize(self, text: str) -> AsyncIterator[npt.NDArray[np.float32]]:
        for _ in range(self._blocks):
            yield np.full(1600, self._amplitude, dtype=np.float32)


def test_real_audio_format_matches_the_fake_assumptions(
    live_bridge: LiveBridge,
) -> None:
    """The live daemon reports the float32 / channel / 16 kHz facts the fake hardcodes.

    This is the check the fast tier structurally cannot make: it confirms the numbers
    the `fake` backend bakes in are what a real daemon actually reports (specs/audio/audio.md
    "Background": 2 channels, float32, 16 kHz on sim and hardware).
    """
    bridge, _caps = live_bridge
    media: Any = bridge.robot.media

    assert bridge.mic_sample_rate == 16000
    assert bridge.mic_channels == media.get_input_channels()
    assert media.get_output_audio_samplerate() == 16000

    # The raw capture, read on the bridge's mic feed — the one reader of upstream's
    # one-shot get_audio_sample(), which a second reader here would split
    # (specs/audio/microphone.md). Poll briefly for the session's first chunk.
    chunk = None
    deadline = time.perf_counter() + 5.0
    while time.perf_counter() < deadline:
        chunk = bridge.mic.latest()
        if chunk is not None and chunk.samples.size > 0:
            break
        time.sleep(0.05)
    assert chunk is not None, "no mic chunk within timeout"

    arr = np.asarray(chunk.samples)
    assert arr.dtype == np.float32  # the fake's assumed capture dtype, confirmed live
    # The capture's channel layout is self-consistent with the getter (interleaved).
    if arr.ndim == 1:
        assert arr.size % bridge.mic_channels == 0
    else:
        assert arr.shape[1] == bridge.mic_channels


def test_mic_tap_yields_int16_mono_frames(
    live_bridge: LiveBridge,
) -> None:
    """Draining the mic tap gives non-empty int16 mono PCM; `break` stops it."""
    bridge, _caps = live_bridge

    async def take(n: int) -> list[bytes]:
        out: list[bytes] = []
        async for chunk in bridge.audio_input():
            out.append(chunk)
            if len(out) == n:
                break
        return out

    chunks = live_bridge.run(take(3))
    assert len(chunks) == 3
    for chunk in chunks:
        assert len(chunk) > 0
        assert len(chunk) % 2 == 0  # whole int16 samples (mono)


def test_the_sim_s_named_input_device_feeds_the_bridge_s_mic(
    live_bridge: LiveBridge,
) -> None:
    """specs/audio/audio.md "The robot's audio devices": with
    `REACHY_MINI_E2E_AUDIO_INPUT` naming a device of this host, the sim the harness spawns
    opens it and reports it, and the bridge — whose config names no device — follows the
    report: `bridge.daemon.audio` names it and the mic feed publishes from it. Skips
    without the variable."""
    name = require_env("REACHY_MINI_E2E_AUDIO_INPUT")
    bridge, _caps = live_bridge
    info = bridge.daemon
    assert info is not None and info.audio is not None, "the daemon reported no audio"
    assert info.audio.input_device == name
    assert (
        bridge.config.daemon.audio.input_device is None
    )  # the daemon's, not the config's

    async def take(n: int) -> list[bytes]:
        out: list[bytes] = []
        async for chunk in bridge.audio_input():
            out.append(chunk)
            if len(out) == n:
                break
        return out

    chunks = live_bridge.run(take(10), timeout=5.0)
    assert len(chunks) == 10 and all(len(chunk) > 0 for chunk in chunks)


def test_the_sim_s_discarded_output_is_discarded_by_the_bridge_too(
    live_bridge: LiveBridge,
) -> None:
    """specs/audio/audio.md "The robot's audio devices": with
    `REACHY_MINI_E2E_DISCARD_AUDIO_OUTPUT` set, the sim reports a discarded output, the
    bridge's own client builds its speaker sink as the discarding one, and `say` still
    lasts as long as the speech — the sink paces the audio in real time. Skips without the
    variable."""
    require_env("REACHY_MINI_E2E_DISCARD_AUDIO_OUTPUT")
    from reachy_mini.media.audio_gstreamer import GStreamerAudio

    from reachy_mini_bridge import audio_devices

    bridge, _caps = live_bridge
    info = bridge.daemon
    assert info is not None and info.audio is not None, "the daemon reported no audio"
    assert info.audio.discard_output
    assert GStreamerAudio._build_audiosink_element is audio_devices.discarding_sink

    start = time.perf_counter()
    live_bridge.run(bridge.say("ignored", _ToneSynth(seconds=1.0)))
    assert 1.0 <= time.perf_counter() - start < 3.0


def test_two_mic_subscribers_each_receive_the_whole_capture(
    live_bridge: LiveBridge,
) -> None:
    """Two concurrent `audio_input()` streams each get every chunk the feed publishes —
    neither takes chunks from the other (specs/audio/microphone.md "Subscribers")."""
    bridge, _caps = live_bridge

    async def both(window_s: float) -> tuple[int, int, int]:
        counts = [0, 0]

        async def drain(i: int, stream: AsyncIterator[bytes]) -> None:
            async for _ in stream:
                counts[i] += 1

        start = bridge.mic.published_count
        tasks = [
            asyncio.create_task(drain(0, bridge.audio_input())),
            asyncio.create_task(drain(1, bridge.audio_input(mono=False))),
        ]
        await asyncio.sleep(window_s)
        published = bridge.mic.published_count - start
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        return published, counts[0], counts[1]

    published, a, b = live_bridge.run(both(1.0))
    assert published > 0, "the mic feed published nothing in 1 s"
    # Each subscriber saw (nearly) all of it; two readers of get_audio_sample() would
    # get about half each. A chunk or two in flight at the window's edges is slack.
    assert a >= 0.9 * published - 2
    assert b >= 0.9 * published - 2


def test_say_completes_after_the_utterance_has_played(
    live_bridge: LiveBridge,
) -> None:
    """`say` spans the playback, not the (near-instant) queueing of the audio.

    The tone synthesizes in microseconds and the daemon's `appsrc` queues it without
    pacing, so only the bridge's completion wait can make a 1 s utterance take 1 s.
    """
    bridge, _caps = live_bridge

    start = time.perf_counter()
    live_bridge.run(bridge.say("ignored", _ToneSynth(seconds=1.0)))
    assert time.perf_counter() - start >= 1.0


def test_a_new_say_interrupts_the_one_playing(live_bridge: LiveBridge) -> None:
    """The newest `say` wins (specs/audio/audio.md "TTS out"): the one in flight ends
    at once with SpeechInterruptedError, and the new one plays in full."""
    bridge, _caps = live_bridge

    async def scenario() -> tuple[float, float]:
        first = asyncio.create_task(bridge.say("ignored", _ToneSynth(seconds=2.0)))
        await asyncio.sleep(0.3)
        t0 = time.perf_counter()
        second = asyncio.create_task(bridge.say("ignored", _ToneSynth(seconds=0.5)))
        with pytest.raises(SpeechInterruptedError):
            await first
        interrupted_after = time.perf_counter() - t0
        await second
        return interrupted_after, time.perf_counter() - t0

    interrupted_after, total = live_bridge.run(scenario())
    assert interrupted_after < 0.3
    assert 0.5 <= total < 1.5


def _tone(seconds: float, rate: int, amplitude: float = 0.1) -> npt.NDArray[np.float32]:
    return np.full(round(seconds * rate), amplitude, dtype=np.float32)


async def _tone_chunks(
    seconds: float, rate: int, *, then_stall: bool = False
) -> AsyncIterator[npt.NDArray[np.float32]]:
    """`seconds` of tone in 100 ms chunks, handed over as fast as they are taken."""
    for _ in range(round(seconds * 10)):
        yield _tone(0.1, rate)
    if then_stall:
        await asyncio.Event().wait()


def test_play_audio_and_its_stream_complete_after_the_audio_has_played(
    live_bridge: LiveBridge,
) -> None:
    """`play_audio` and `play_audio_stream` span the playback (specs/audio/audio.md
    "Audio out"): one second of audio, handed over at once and at 24 kHz — a rate the
    speaker does not have, so the sink resamples it — takes one second."""
    bridge, _caps = live_bridge

    start = time.perf_counter()
    live_bridge.run(bridge.play_audio(_tone(1.0, 24000), 24000))
    whole = time.perf_counter() - start
    start = time.perf_counter()
    live_bridge.run(bridge.play_audio_stream(_tone_chunks(1.0, 24000), 24000))
    streamed = time.perf_counter() - start

    assert 1.0 <= whole < 2.0
    assert 1.0 <= streamed < 2.0


def test_a_say_takes_the_slot_from_a_play_audio_stream(live_bridge: LiveBridge) -> None:
    """The four verbs share one slot and the newest wins (specs/audio/audio.md "One
    utterance at a time"): the stream in flight ends at once with
    AudioInterruptedError, closed, and the `say` plays in full."""
    bridge, _caps = live_bridge
    closed = False

    async def stream() -> AsyncIterator[npt.NDArray[np.float32]]:
        nonlocal closed
        try:
            async for chunk in _tone_chunks(2.0, 16000, then_stall=True):
                yield chunk
        finally:
            closed = True

    async def scenario() -> tuple[float, float]:
        audio = asyncio.create_task(bridge.play_audio_stream(stream(), 16000))
        await asyncio.sleep(0.3)
        t0 = time.perf_counter()
        say = asyncio.create_task(bridge.say("ignored", _ToneSynth(seconds=0.5)))
        with pytest.raises(AudioInterruptedError):
            await audio
        interrupted_after = time.perf_counter() - t0
        await say
        return interrupted_after, time.perf_counter() - t0

    interrupted_after, total = live_bridge.run(scenario())
    assert interrupted_after < 0.3
    assert closed
    assert 0.5 <= total < 1.5


def test_play_sound_spans_the_file_and_a_cancel_stops_it(
    live_bridge: LiveBridge,
) -> None:
    """`play_sound` is a spanning verb (specs/audio/audio.md "Sound files"): it
    completes when the file has been heard — `go_sleep.wav`, an SDK asset, lasts
    3.6 s — and a cancel returns at once, the file stopped, the session usable."""
    bridge, _caps = live_bridge

    async def scenario() -> tuple[float, float]:
        t0 = time.perf_counter()
        await bridge.play_sound("go_sleep.wav")
        heard_after = time.perf_counter() - t0
        task = asyncio.create_task(bridge.play_sound("confused1.wav"))  # 5.7 s
        await asyncio.sleep(1.0)
        t0 = time.perf_counter()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        cancelled_after = time.perf_counter() - t0
        await bridge.say("ignored", _ToneSynth(seconds=0.3))  # the session plays on
        return heard_after, cancelled_after

    heard_after, cancelled_after = live_bridge.run(scenario())
    assert 3.6 <= heard_after < 4.2
    assert cancelled_after < 0.1


def _head_deviation_deg(
    start: npt.NDArray[np.float64], pose: npt.NDArray[np.float64]
) -> float:
    """Rotation angle (degrees) between two 4x4 head poses."""
    from reachy_mini.utils.interpolation import delta_angle_between_mat_rot

    return float(np.degrees(delta_angle_between_mat_rot(start[:3, :3], pose[:3, :3])))


# The head at rest after a sway, on a Lite over USB: it holds still to the encoder's
# resolution (0.00 deg over a second) but anywhere within 4.3 deg of neutral, the motors
# stopping short of the commanded pose by a different amount each time — so a rest is
# checked as stillness near neutral, never against an earlier rest (two such errors add
# up to 5.2 deg). The sway itself peaks at 11 deg on the sim, 15 deg on the robot.
REST_FROM_NEUTRAL_DEG = 6.0
STILL_DEG = 0.3


async def _still_head_pose(bridge: ReachyMiniBridge) -> npt.NDArray[np.float64]:
    """The head pose once the head has stopped moving (a previous sway may be decaying)."""
    robot: Any = bridge.robot
    pose = await asyncio.to_thread(robot.get_current_head_pose)
    deadline = time.perf_counter() + 5.0
    while time.perf_counter() < deadline:
        await asyncio.sleep(0.2)
        previous, pose = pose, await asyncio.to_thread(robot.get_current_head_pose)
        if _head_deviation_deg(previous, pose) < 0.05:
            break
    return pose


async def _peak_deviation_during_loud_say(
    bridge: ReachyMiniBridge, start: npt.NDArray[np.float64]
) -> float:
    """Play a loud 1.5 s tone through `say`, sampling the head; return the peak deviation.

    The tone (amplitude 0.25, about -12 dBFS) is well above the wobbler's -35 dBFS
    voice-on threshold. On the sim the motors are always enabled, so any composed sway
    shows in the reported head pose.
    """
    robot: Any = bridge.robot
    say = asyncio.create_task(
        bridge.say("ignored", _ToneSynth(seconds=1.5, amplitude=0.25))
    )
    peak = 0.0
    while not say.done():
        pose = await asyncio.to_thread(robot.get_current_head_pose)
        peak = max(peak, _head_deviation_deg(start, pose))
        await asyncio.sleep(0.05)
    await say
    return peak


@pytest.mark.requires("motion")
def test_wobbling_is_on_by_default_and_sways_the_head(
    live_bridge: LiveBridge,
) -> None:
    """Out of the box, speech sways the head, which then returns to rest on its own.

    The fixture's bridge uses the default config, so wobbling is on without any toggle —
    the same for this tone as for real TTS. With wobbling still on, the head comes to
    rest once the audio ends (the motors' own dynamics: about a second on the sim, hence
    the polled deadline): still, within `REST_FROM_NEUTRAL_DEG` of the neutral the hold
    commands — the check that the sway ends rather than freezing mid-swing.
    """
    bridge, _caps = live_bridge
    assert bridge.wobbling is True
    robot: Any = bridge.robot

    async def scenario() -> tuple[float, float, float]:
        await bridge.set_idle("hold")  # isolate the wobble from breathing's own sway
        await asyncio.sleep(BLEND_S + 0.5)
        try:
            start = await _still_head_pose(bridge)
            peak = await _peak_deviation_during_loud_say(bridge, start)
            # The rest: half a second of samples within `STILL_DEG` of the window's
            # first, reached within 3 s of the audio's end.
            t0 = time.perf_counter()
            window = [await asyncio.to_thread(robot.get_current_head_pose)]
            while len(window) < 10 and time.perf_counter() - t0 < 3.0:
                await asyncio.sleep(0.05)
                pose = await asyncio.to_thread(robot.get_current_head_pose)
                if _head_deviation_deg(window[0], pose) >= STILL_DEG:
                    window = []
                window.append(pose)
            rest_s = time.perf_counter() - t0 if len(window) >= 10 else float("inf")
            return peak, rest_s, angle_from_neutral_deg(window[-1])
        finally:
            await bridge.set_idle("breathing")

    peak, rest_s, from_neutral = live_bridge.run(scenario())
    print(
        f"\n[e2e] wobble on: peak {peak:.2f} deg, still {rest_s:.1f} s after the audio, "
        f"{from_neutral:.2f} deg from neutral"
    )
    assert peak > 1.0, f"head did not sway (peak deviation {peak:.2f} deg)"
    assert rest_s < 3.0, "the head was still moving 3 s after the audio ended"
    assert from_neutral < REST_FROM_NEUTRAL_DEG, (
        f"head came to rest {from_neutral:.2f} deg from neutral: a sway frozen mid-swing?"
    )


@pytest.mark.requires("motion")
def test_play_audio_sways_the_head_as_a_say_does(live_bridge: LiveBridge) -> None:
    """The wobbler follows what is heard, not what kind of audio it is
    (specs/audio/audio.md "Audio out", "Named for audio, not speech"): the loud tone
    that sways the head through `say` sways it through `play_audio` too."""
    bridge, _caps = live_bridge
    robot: Any = bridge.robot

    async def scenario() -> float:
        await bridge.set_wobbling(True)
        await bridge.set_idle("hold")  # isolate the wobble from breathing's own sway
        await asyncio.sleep(BLEND_S + 0.5)
        try:
            start = await _still_head_pose(bridge)
            audio = asyncio.create_task(
                bridge.play_audio(_tone(1.5, 16000, amplitude=0.25), 16000)
            )
            peak = 0.0
            while not audio.done():
                pose = await asyncio.to_thread(robot.get_current_head_pose)
                peak = max(peak, _head_deviation_deg(start, pose))
                await asyncio.sleep(0.05)
            await audio
            return peak
        finally:
            await bridge.set_idle("breathing")

    peak = live_bridge.run(scenario())
    print(f"\n[e2e] play_audio, wobble on: peak {peak:.2f} deg")
    assert peak > 1.0, f"head did not sway (peak deviation {peak:.2f} deg)"


@pytest.mark.requires("motion")
def test_wobbling_off_keeps_the_head_still_while_audio_plays(
    live_bridge: LiveBridge,
) -> None:
    """With wobbling off, the same loud tone leaves the head where it was.

    The sway this tone drives peaks around 11 deg on the sim; with the mode off the head
    must stay within 0.5 deg. Wobbling is restored afterwards, since the module-scoped
    fixture is shared and on by default.
    """
    bridge, _caps = live_bridge

    async def scenario() -> float:
        await bridge.set_idle("hold")  # isolate stillness from breathing's own sway
        await asyncio.sleep(BLEND_S + 0.5)
        try:
            start = await _still_head_pose(bridge)
            await bridge.set_wobbling(False)
            try:
                return await _peak_deviation_during_loud_say(bridge, start)
            finally:
                await bridge.set_wobbling(True)
        finally:
            await bridge.set_idle("breathing")

    peak = live_bridge.run(scenario())
    print(f"\n[e2e] wobble off: peak {peak:.2f} deg")
    assert peak < 0.5, f"head moved with wobbling off (peak deviation {peak:.2f} deg)"


@pytest.mark.requires("motion")
def test_cancelled_say_stops_the_sound_and_the_next_say_works(
    live_bridge: LiveBridge,
) -> None:
    """specs/core/bridge.md "Cancellation", the spanning verb `say`: cancelling it returns
    at once and the speaker goes quiet — the queued audio flushed from the daemon, not
    only `clear_player` called (the fast tier's view) — and the next `say` plays.

    The proof that the speaker went quiet is the head: with wobbling on and the idle
    held, a loud 3 s tone sways it about 11 deg on the sim; cancelled at 1 s, the head
    must hold still from a second later, where the uncancelled tone would still be
    swinging it — still, not back on its starting pose, which hardware misses by a few
    degrees (`REST_FROM_NEUTRAL_DEG`).
    """
    bridge, _caps = live_bridge
    robot: Any = bridge.robot

    async def scenario() -> tuple[float, float, float]:
        await bridge.set_wobbling(True)
        await bridge.set_idle("hold")  # isolate the sway from breathing
        await asyncio.sleep(BLEND_S + 0.5)
        try:
            start = await _still_head_pose(bridge)
            say = asyncio.create_task(
                bridge.say("ignored", _ToneSynth(seconds=3.0, amplitude=0.25))
            )
            await asyncio.sleep(1.0)
            t0 = time.perf_counter()
            say.cancel()
            with pytest.raises(asyncio.CancelledError):
                await say
            latency = time.perf_counter() - t0
            # Sample the head after the cancel: the first second is the motors' own
            # settling, the window after it must be still.
            settling: list[float] = []
            quiet: list[npt.NDArray[np.float64]] = []
            while time.perf_counter() - t0 < 2.5:
                pose = await asyncio.to_thread(robot.get_current_head_pose)
                if time.perf_counter() - t0 < 1.0:
                    settling.append(_head_deviation_deg(start, pose))
                else:
                    quiet.append(pose)
                await asyncio.sleep(0.05)
            await bridge.say("ignored", _ToneSynth(seconds=0.3))  # the session plays on
            motion = max(_head_deviation_deg(quiet[0], p) for p in quiet)
            return latency, max(settling), motion
        finally:
            await bridge.set_idle("breathing")

    latency, settling_peak, quiet_motion = live_bridge.run(scenario())
    print(
        f"\n[e2e] cancelled say: latency {latency * 1000:.0f} ms, head within "
        f"{settling_peak:.2f} deg while settling, moving {quiet_motion:.2f} deg after"
    )
    assert latency < 0.1
    assert quiet_motion < 1.0, (
        f"the head still swayed {quiet_motion:.2f} deg a second after the cancel: "
        "is the speaker still playing the cancelled utterance?"
    )


def test_say_with_real_tts_speaks_through_the_robot(
    live_bridge: LiveBridge,
) -> None:
    """Real TTS end-to-end: `TTSEngineSynthesizer` on the local phonon model → speaker.

    Exercises the full real path the tone test can't: tts-engine synthesis (in-process,
    the model loaded from the Hugging Face cache — no key, no network once cached), the
    push→pull queue-bridge sink, int16→float32, and the 24 kHz→16 kHz resample. Each
    provider's own synthesis is tts-engine's live tier; this one proves the adapter and
    the speaker path. Gated on `audio` and on the provider being installed: the `tts`
    dependency group carries it, default in a local sync and installed in CI
    (specs/testing/ci.md); a sync without it skips this test on the missing module
    rather than fail on the adapter's missing-provider error.
    On the headfull-viewer sim you should hear the phrase; assert it completes.
    """
    pytest.importorskip("ptts", reason="the tts dependency group is not installed")
    bridge, _caps = live_bridge

    synth = TTSEngineSynthesizer({"module": {"type": "phonon", "voice": "Micah"}})
    # Phonon emits 24 kHz, so the say sink resamples to the speaker's 16 kHz.
    assert synth.sample_rate == 24000
    live_bridge.run(bridge.say("Hello, I am Reachy Mini.", synth))


def test_say_stream_with_real_tts_speaks_before_the_text_ends(
    live_bridge: LiveBridge,
) -> None:
    """Streamed text end-to-end: `say_stream` over `TTSEngineSynthesizer` on the local
    phonon model, which groups the pieces into sentences as they arrive — the first
    sentence reaches the speaker while the text stream is still open, and the stream
    is closed once the utterance has been heard (specs/audio/audio.md "`say_stream`").
    Gated like the whole-text test above.
    """
    pytest.importorskip("ptts", reason="the tts dependency group is not installed")
    bridge, _caps = live_bridge
    synth = TTSEngineSynthesizer({"module": {"type": "phonon", "voice": "Micah"}})
    media = bridge.robot.media
    push = media.push_audio_sample
    first_push: list[float] = []
    stream_end: list[float] = []
    closed: list[bool] = []

    def timed_push(data: Any) -> None:
        if not first_push:
            first_push.append(time.perf_counter())
        push(data)

    async def reply() -> AsyncIterator[str]:
        try:
            yield "Hello, I am Reachy Mini."
            yield " I speak"
            await asyncio.sleep(2.0)  # the rest of the reply is still being generated
            stream_end.append(time.perf_counter())
            yield " while the text arrives."
        finally:
            closed.append(True)

    media.push_audio_sample = timed_push  # type: ignore[method-assign]
    try:
        live_bridge.run(bridge.say_stream(reply(), synth))
    finally:
        del media.push_audio_sample
    assert closed == [True]
    assert first_push and stream_end
    assert first_push[0] < stream_end[0], (
        "no audio reached the speaker before the text stream ended"
    )
