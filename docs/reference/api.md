# API reference — `ReachyMiniBridge`

The public surface of the bridge: what you import, the verbs and the values, the errors, and the contracts that hold across them — lifecycle, cancellation, concurrency, units, and the three extension points. This page is the consumer's home for those contracts; the normative design, with its rationale, is in the specs it links.

On this page: [Imports](#imports) · [Construction](#construction) · [Lifecycle](#lifecycle) · [Verbs](#verbs) · [Properties and reports](#properties-and-reports) · [Errors](#errors) · [Cancellation and concurrency](#cancellation-and-concurrency) · [Tracing](#tracing) · [Units](#units) · [Extension contracts](#extension-contracts) · [The escape hatch](#the-escape-hatch).

All verbs are `async`. What they take is human — named emotions, `"enabled"` motors, seconds, degrees and millimetres for a motion offset; what the reports carry states its own unit on each field ("Units" below). The underlying `reachy_mini.ReachyMini` stays reachable as `bridge.robot` for anything the bridge does not cover ("The escape hatch" below).

## Imports

From `reachy_mini_bridge`:

| Name | What it is |
|---|---|
| `ReachyMiniBridge` | The bridge — a session with verbs |
| `ReachyMiniConfig` | The declarative config ([configuration.md](configuration.md)) |
| `SpeechSynthesizer`, `StreamingSpeechSynthesizer`, `TTSEngineSynthesizer` | The voice protocols (whole text; text as a stream), and the shipped tts-engine adapter, which is both |
| `CameraFrame` | A camera frame: `frame_id`, `ts`, `image`, `head_pose` |
| `MicChunk` | A mic capture chunk: `seq`, `ts`, `samples` |
| `Face`, `FaceReport`, `PixelFace`, `FaceDetector` | The perception values, and the two types a custom detector works with |
| `Person`, `PersonDeparture`, `PeopleReport` | The people present: `bridge.people` |
| `HeadTrackingReport` | The head tracker's state |
| `TrackingSettings`, `MirroringSettings`, `ApproachSettings`, `PersonalSpaceSettings` | The tracking behaviour: `bridge.tracking`, `set_tracking`, the config's `motion.tracking` |
| `BaseFollowingSettings` | The base toward the person: `bridge.base_following`, `set_base_following`, the config's `motion.base_following` |
| `Observable` | The type of `bridge.faces`, `bridge.people` and `bridge.head_tracking` |
| `IdleMove`, `IdleOffsets` | The base class and the value type of a custom idle move |
| `BridgeError`, `MotorsNotEnabledError`, `GravityCompensationUnsupportedError`, `SpeechInterruptedError`, `SoundInterruptedError`, `ConfigError` | The errors a caller catches |

From `reachy_mini_bridge.errors`: `DaemonError` (a managed daemon that could not be started or found). From `reachy_mini_bridge.config`: `FaceDetectionSettings`, `MotionSettings`, `DaemonConfig`, `AudioSettings` — the blocks, for a config assembled in code. From `reachy_mini_bridge.audio`: `int16_to_float32`, `float32_to_int16`, `downmix_to_mono` — the conversion helpers for a synthesizer or an ASR path. From `reachy_mini_bridge.tracing`: the span, event and attribute names of the verbs' traces and `wall_clock` ("Tracing" below). From `reachy_mini_bridge.fake_reachy_mini`: `FakeReachyMini`, to narrow `bridge.robot` in a test. From `reachy_mini_bridge.testing`: the live-test harness ([../guides/testing.md](../guides/testing.md)).

## Construction

```python
ReachyMiniBridge(config: ReachyMiniConfig | str = "real", *, synthesizer: SpeechSynthesizer | None = None, secrets: Mapping[str, str] | None = None)
ReachyMiniBridge.from_dict(data, *, synthesizer=None, secrets=None)
ReachyMiniBridge.from_json(text, *, synthesizer=None, secrets=None)
ReachyMiniBridge.from_json_file(path, *, synthesizer=None, secrets=None, base_dir=None)
```

A string is the backend-name shorthand for a config with everything else at its default. An explicit `synthesizer` wins over the config's `tts` block, which is then not consumed. `secrets` are API keys your application holds in code, by variable name (`{"GRADIUM_API_KEY": key}`): the `tts` block's provider looks the variable its `api_key_env` names up there first, then in the environment. A config never holds a key. A config file's relative paths (a `daemon.scene` file, the voice's files) are relative to the file's own folder, whatever the working directory; `base_dir=` names another folder. From a dict or a JSON string they are relative to the working directory unless `base_dir=` is given. Construction opens no connection to the robot and starts no thread. The config is validated as the `from_*` constructors build it — a `ConfigError` is raised there, before the bridge exists; a `ReachyMiniConfig` assembled in code is not validated ([configuration.md](configuration.md#validation)). Construction then builds the observables (`faces`, `head_tracking`) and the camera feed object, so a consumer can subscribe before the session starts, and the voice: a `tts` block has its tts-engine provider built here — a local model such as `pocket` loads its weights at this point, before any session — and a provider that fails to build leaves the bridge without a voice rather than failing construction. `bridge.config` is the config it was built from; `bridge.synthesizer_error` the cause when the `tts` block failed to build a voice (`None` otherwise) — `say` then raises `BridgeError` chained to that cause; a host that wants hard failure checks it after construction. Everything else — the daemon, the connection, the media session, the detector's model — comes up in `start()`, below.

## Setting up from an application

`reachy_mini_bridge.setup` describes the config to an application that sets the bridge up for a user, without knowing it ([specs/core/setup.md](../../specs/core/setup.md)): seven functions over the config document, all plain data.

| Function | Returns |
|---|---|
| `config_schema()` | the config as a JSON Schema: `backend` a choice, the `tts` block tts-engine's own schema (a module choice and its fields), every other block raw JSON |
| `required_extras(config)` | the extras the config needs: `reachy-mini-bridge[sim]` for a sim the bridge spawns, `reachy-mini-bridge[placo]` for the Placo engine on a spawned daemon, the voice's (`tts-engine[gradium]`, installed as `reachy-mini-bridge[tts-gradium]`) |
| `check_config(config)` | what is wrong in it, each `{"path", "message"}`, the path a JSON Pointer (`/daemon/camera/source`, `/tts/module/voice_id`) |
| `check_setup(config)` | what this machine is missing, each item `required` or not: the extras and the scene file (required), the face detector's weights, the emotions library and GStreamer's plugin registry (not required: a session gets them itself, slower), the voice's extra, key and model |
| `prepare(config, item, *, on_progress=None)` | prepares one item `check_setup` reported: downloads the face detector's weights or the emotions library, builds GStreamer's plugin registry ahead of a daemon's first start, or hands a voice item to its provider; reports `{"fraction", "message"}` as it goes |
| `options("voices", config)` | the voices of the `tts` block's provider |
| `probe(config)` | connects with the configured backend, reads the motor state and disconnects — nothing moves, nothing is said — and runs the voice's own check with nothing played; `{"ok", "message", "duration_s"}`, never raises |

`check_setup`, `prepare`, `options` and `probe` take `base_dir=`, the folder the config's relative paths are relative to (a `daemon.scene` file, the voice's files); build the bridge from the same folder, `ReachyMiniConfig.from_dict(data, base_dir=folder)`, so the checks and the session look at the same files.

The [control panel](../../examples/control_panel/) is built on it, through app-setup's Setup and Secrets panels.

## Lifecycle

The bridge is a connection and, over it, a session. It is in one of three states: **constructed** (the config stored, nothing running), **connected** (everything ready, nothing running) and **running** (every verb available).

- **`await bridge.connect()`** gets everything ready: the managed daemon when configured, the robot connection, the media session, how the daemon runs (`bridge.daemon`), one passive check of each part (`bridge.capabilities`, below), the emotions library and, when the config asks for detection, the detector's model. It sends the robot no command and starts no thread of the bridge's.
- **`await bridge.start()`** starts the session: the mic feed, the camera feed, wobbling, the detection loop with the head tracker, the motion loop. On a bridge that is not connected it connects first.
- **`await bridge.stop()`** tears the session down in reverse: the motion loop eases the head to neutral, detection stops, wobbling is turned back off (the setting is shared by every app on the daemon), the feeds stop, each even when another fails; the modes reset to the config's values so `start()` may follow. It returns the bridge to where its `start()` found it: still connected after a `connect()` of yours, fully down when `start()` did the connecting.
- **`await bridge.disconnect()`** lets go of the connection: a running session stopped first, then the detector released, the media session, the connection and an owned daemon closed.

```python
async with ReachyMiniBridge.from_json_file("robot.json") as bridge:   # start() … stop()
    ...

bridge = ReachyMiniBridge.from_json_file("robot.json")                 # a host with lifecycle hooks
await bridge.connect()       # at boot, behind a loading screen: the slow, fallible part
...
await bridge.start()         # when the interaction begins: quick, nothing left to discover
...
await bridge.stop()          # still connected: start() may follow
await bridge.disconnect()    # at shutdown
```

**What the connection checks.** `connect()` reads each part once without acting on it — no target sent, no torque switched, no sound played — and publishes what answered as `bridge.capabilities`, a `frozenset[str]`:

| Name | Present when |
|---|---|
| `"motion"` | the daemon reports a backend status (its motor control mode is read with it) |
| `"camera"` | a frame arrived within 5 s |
| `"audio"` | the microphone delivered a chunk within 2 s (silence counts) |
| `"emotions"` | the emotions library loaded |

A part that does not answer is a fact about the setup, not a failure — a headless sim on macOS has no camera — so `connect()` returns without it and logs one warning naming the part. A host that needs a part reads the set after `connect()` and decides. What `connect()` raises for is what cannot be held at all: a daemon that cannot start, a connection refused, an audio device that cannot open, a detector that cannot be built.

- **`async with` is the recommended form**: the block stops the session on every way out, a cancel included, and disconnects. The `start()` / `stop()` pair is for hosts with lifecycle hooks of their own — a web framework's lifespan, a GUI, a pytest fixture, an agent runtime; `connect()` / `disconnect()` around it for a host that gets ready ahead of the interaction, or runs several sessions over one connection.
- **One event loop owns a session.** The bridge is loop-bound: its detection loop is an asyncio task on the loop that started it, its observables publish there. Start and stop it on the same loop, and await its verbs there. A synchronous host runs the bridge on a background loop and submits calls to it, as the [control panel](../../examples/control_panel/) does.
- **Overlapping lifecycle calls are not supported.** `connect()` on a connected bridge and `start()` on a running one raise `BridgeError`; `stop()` on a bridge that is not running and `disconnect()` on one that is not connected are no-ops. Calling `stop()` while `start()` is still running, or two `start()`s at once, is outside the contract — cancel the `start()` task instead, which unwinds what it started.
- **A failed or cancelled `connect()` or `start()` leaks nothing**: the steps already up are undone in reverse and the error (or the cancel) propagates — a `start()` on a connected bridge leaves it connected. A repeated cancel during that cleanup is absorbed; the cleanup completes.
- **A cancelled `stop()` or `disconnect()` completes too**: the teardown is owned once begun — the head eased to neutral and the motion thread joined before the connection closes — and the cancel propagates after it.
- **`bridge.connected`** and **`bridge.running`** say where the bridge is; a running bridge is connected. `bridge.robot`, `bridge.daemon` and `bridge.capabilities` are the connection's and read while connected, and so do `list_emotions()`, `mic_sample_rate` and `mic_channels` — the emotions library and the microphone's format are read at connect, so a host builds its tool schema and configures its recognizer before `start()`. Every other verb — `say`, `say_stream`, `play_audio`, `play_audio_stream`, `play_sound`, `play_emotion`, `get_motors_state`, `set_motors_state`, `audio_input`, `camera.frames()` / `camera.wait_for()` and the mode verbs — needs a running session and raises `BridgeError` otherwise, on a connected bridge too; `faces`, `head_tracking`, `camera`, `mic` and the mode properties read at any time (their inactive values outside a session).
- **A daemon the bridge started is stopped on exit** — a robot's goes to sleep; a borrowed daemon (`daemon.spawn: "auto"` finding one, or `"never"`) is left running.
- **Applications own their tasks.** A task you start around the bridge — an ASR consumer over `audio_input()`, a subscriber on `faces.changes()` — is yours to cancel and await; leaving the `async with` block does not cancel it. Every `audio_input()` stream and every `camera.frames()` follower ends on its own when the session closes, so a task draining one finishes cleanly when awaited. A `changes()` iterator does not: the observables belong to the bridge object and outlive its sessions ([specs/core/observable.md](../../specs/core/observable.md) "Semantics") — a subscriber is told of the close through a published value (`faces` and `head_tracking` turn inactive) and then waits for the next session's first publication. Cancel and await such a task yourself, or `break` on the inactive report, before awaiting it at shutdown:

```python
async def watch_faces(bridge: ReachyMiniBridge) -> None:
    async for report in bridge.faces.changes():
        print("present" if report.faces else "nobody")


async with ReachyMiniBridge.from_json_file("robot.json") as bridge:
    watcher = asyncio.create_task(watch_faces(bridge))
    try:
        await run_the_application(bridge)
    finally:
        watcher.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await watcher
```

## Verbs

| Area | Verbs | Needs motors |
|---|---|---|
| Motors | `get_motors_state()` → `"enabled"` \| `"disabled"` \| `"gravity_compensation"`; `set_motors_state(state)` | — |
| Expression | `list_emotions()` → the names of the upstream recorded-moves library; `play_emotion(name)` — plays the move with its sound, returns when the trajectory ends | yes |
| Speech out | `say(text, synth=None)` — returns when the robot has finished speaking; `say_stream(text_stream, synth=None)` — the same for text that arrives piece by piece, spoken as it comes; `play_audio(samples, rate)` — audio you already have (float32 mono), played in `say`'s place and returning when it has been heard; `play_audio_stream(chunks, rate)` — the same for audio that arrives chunk by chunk; `play_sound(file)` — a sound file, returns when it has been heard | no |
| Mic in | `audio_input(mono=True, preroll_s=0.0)` — an async iterator of int16 LE PCM `bytes`, one per subscriber; `mic_sample_rate`, `mic_channels` | no |
| Camera | `camera.frames()` — an async iterator of `CameraFrame`s, one per follower, latest-wins; `camera.wait_for(predicate)` — the first frame that matches | no |
| Gaze | `start_head_tracking(focus=None, track_id=None)`, `stop_head_tracking()`, `set_tracking(settings)` — the head follows the face the tracker chooses, or the one `track_id` pins, with the posture its settings give; `set_base_following(settings)` — the base turns toward that person too, every move played around it | no (a mode: the head moves once motors are `enabled` and `presence` is on) |
| Perception | `set_face_detection(enabled)` — run the detector so `faces` reports; `set_face_detector(factory)` — register the factory the `"custom"` detector is built from (the detector *name* is config-only) | no |
| Staying alive | `set_presence(enabled)`, `set_idle("breathing" \| "hold" \| "custom")`, `set_idle_move(factory)`, `set_wobbling(enabled)` | no (modes) |

**Motors.** Verbs that move the robot — `play_emotion` — require motors `"enabled"` and raise `MotorsNotEnabledError` otherwise, before sending anything. `"gravity_compensation"` needs the daemon's Placo kinematics engine (`daemon.kinematics_engine: "placo"` for a daemon the bridge starts, [configuration.md](configuration.md#kinematics-engines)); on any other engine `set_motors_state("gravity_compensation")` raises `GravityCompensationUnsupportedError` without sending the mode (sending it would make the daemon drop the connection). The modes — tracking, base following, presence, idle, wobbling, detection — need no motors: they hold, and take effect on the head once torque is on. The motion loop pauses while motors are not enabled, so nothing is commanded into limp motors; a `play_emotion` in flight when the motors are disabled fails with `BridgeError`.

**Expression.** `play_emotion` resolves the named move (the library downloads into the Hugging Face cache on first use), then plays it through the bridge's motion loop as the one primary move: a blend in, the trajectory with its sidecar sound, and the idle move blending back in afterwards. Emotions **queue in order** — a second `play_emotion` waits for the first to end — and never overlap. Head wobbling is paused for the move's duration.

**Speech out.** `say` streams the synthesizer's audio to the robot speaker, resampled to the speaker's rate and fanned out to its channels. It returns when the utterance has been heard; completion is the sink's wall-clock estimate of the queued audio's end plus a 100 ms margin, not a measurement at the speaker. **The newest `say` wins**: one called while another is in flight interrupts it — the speaker is flushed, the interrupted call raises `SpeechInterruptedError` in its own task, the new utterance plays from silence. `say_stream(text_stream)` takes an async iterable of text pieces, concatenated verbatim, and starts speaking on the first words with a `StreamingSpeechSynthesizer` (the `tts` block's voice is one) — with any other synthesizer, once the stream ends. It shares `say`'s guarantees and its one-utterance rule (a `say` and a `say_stream` interrupt each other), closes the text stream when it returns or raises, lets the stream's own exception through unchanged, and raises `TypeError` for a `str`.

**Audio you already have.** `play_audio(samples, rate)` plays a numpy array of float32 mono samples in [-1, 1], shape `(n,)`, at `rate` Hz — the format a `SpeechSynthesizer` yields; convert int16 PCM with `int16_to_float32`. It is `say` without the synthesizer, so it needs none configured, and it has `say`'s guarantees: it returns when the audio has been heard, and cancelling it silences the speaker. `play_audio_stream(chunks, rate)` takes an async iterable of such arrays and plays each as it arrives — the voice of a speech-to-speech server, played as it is received; it closes the stream when it returns or raises and lets the stream's own exception through unchanged. Both check what they are given: samples that are not float32 raise `TypeError`, another shape or a `rate` that is not a positive int `ValueError` — before anything plays for `play_audio`, at the chunk for `play_audio_stream`, the speaker flushed; `play_audio_stream` raises `TypeError` for an array (use `play_audio`). **They take `say`'s slot**: one utterance at a time across `say`, `say_stream`, `play_audio` and `play_audio_stream`, the newest wins, and an interrupted `play_audio` or `play_audio_stream` raises `AudioInterruptedError` — the base of `SpeechInterruptedError`, so `except AudioInterruptedError` catches the interruption of any of the four. The bridge reports nothing about how much of a cut call was heard: keep your own clock if you need that position.

**Sound files.** `play_sound(file)` plays a file on the robot's own file player, which holds one file at a time: **the newest sound file wins**, an emotion's sidecar sound included — a `play_sound` during an emotion silences the emotion (which plays on), an emotion's sound starting during a `play_sound` makes that call raise `SoundInterruptedError`. Speech, or audio played with `play_audio`, and a sound file coexist: they are mixed at the speaker.

**Mic in.** Every `audio_input()` call is a subscriber of its own over the session's mic feed, the one reader of the capture: any number run at once — a recognizer, a wake-word detector, a level meter — each receiving every chunk in order at its own pace. Iterate to consume, `break` to stop; it ends on its own when the session closes. The feed keeps the last 2 s: `preroll_s` starts a subscriber up to that far in the past (a recognizer started by a wake word hears the sentence that woke it), and a subscriber that falls further behind loses the chunks it missed, logged as a warning, without slowing anyone else. Routing both directions through the bridge is what keeps the robot's echo cancellation working while it speaks and listens at once. The bridge does no speech recognition.

**The base toward the person.** While the head follows someone well to one side, the base turns onto them, and every move the loop plays — the idle move, an emotion — plays around that body yaw: the robot faces the person with its body, an emotion is performed toward them rather than toward the front, and the head no longer works at the edge of its range, so the posture stays whole at the far sides. The base turns only for a turn worth making — once the person's direction is more than `deadband_deg` (20°) from where it points — and then catches up fully; it keeps facing where the person was for `hold_s` (20 s) after they leave, then eases back to the front. Nothing steps the base: every turn is eased, and an emotion never swings it back to the front. `set_base_following(settings)` applies a `BaseFollowingSettings` (`enabled`, `deadband_deg`, `hold_s`, `lag_s` — [configuration.md](configuration.md#motion--what-the-robot-does-at-rest) "`motion.base_following`"), on by default; `bridge.body_yaw_deg` reads where the base points. The daemon's own body-yaw guard stays on underneath, so a head swung faster than the base follows is still caught by the kinematics.

**Gaze.** The tracker chooses whom to follow among the people present (`people`) — the biggest one seen of a minimum size, kept while they are present; one the camera looks for and does not see is waited for a second, the head holding toward where they were, before the head turns to the biggest other person; once they have left (two seconds missing in view) with nobody else there, the head eases back into the idle move. An emotion that turns the head away counts for nothing: they are still there. `focus=False` composes the aim into the idle move (the head looks at the person and breathes); `focus=True` holds the head exactly on the face, the antennas keeping their motion. While it follows a face the head also takes a **posture** toward the person: it mirrors their head roll, leans toward them, and pulls back from someone nearer than the personal space — each switched in `TrackingSettings` ([configuration.md](configuration.md#motion--what-the-robot-does-at-rest) "`motion.tracking`"), each eased in and out so it reads as a stance, never a jerk. `set_tracking(settings)` applies a whole settings object while the session runs (`enabled` starts or stops the tracker); `start_head_tracking()` and `stop_head_tracking()` are its two common cases and keep the rest of the settings, `focus` included unless given. `start_head_tracking(track_id=7)` **pins** a person from `people` instead: the head follows it alone, never switching; on its loss tracking stays on and `"watching"`, the pin kept (`head_tracking.value.pinned_track_id`), nobody else taken. Called while tracking runs, the verb switches the target in place; `track_id` left out means the automatic choice, so a focus change while pinned names the id again. `stop_head_tracking()` clears the pin; an id that is not a person present raises `ValueError` ([../guides/perception-and-tracking.md](../guides/perception-and-tracking.md) "Choosing whom to follow"). Change one behaviour with `dataclasses.replace`:

```python
from dataclasses import replace

settings = bridge.tracking
await bridge.set_tracking(
    replace(settings, mirroring=replace(settings.mirroring, enabled=False))
)
```

Tracking implies detection, and needs a `face_detection.detector` in the config: `start_head_tracking()` (or `set_tracking` with `enabled`) with none raises `ValueError`. The head moves on the aim only with motors `"enabled"` **and** `presence` on — `set_presence(False)` has the loop command nothing, the gaze included, while the tracking mode holds.

## Properties and reports

| Property | Type | What it reads |
|---|---|---|
| `camera` | `CameraFeed` | The one reader of the robot's camera. `camera.latest()` is the newest `CameraFrame`, or `None` before the first frame — sample it at your own rate; `camera.frames()` follows it instead, each frame from the event loop, the newest when you fall behind, ending with the session; `camera.wait_for(predicate)` waits for one frame; `camera.running`, `camera.published_count` |
| `mic` | `MicFeed` | The one reader of the robot's microphone. `mic.latest()` is the newest `MicChunk`, or `None` outside a session; `mic.running`, `mic.published_count` |
| `faces` | `Observable[FaceReport]` | The faces in the frame as the detection loop last saw them |
| `people` | `Observable[PeopleReport]` | The people in front of the robot: confirmed tracks, kept through the robot's own moves |
| `head_tracking` | `Observable[HeadTrackingReport]` | Whom the head follows, and whether it does |
| `tracking`, `tracking_focus`, `attention` | `TrackingSettings`, `bool`, `str \| None` | The tracking settings in force (`tracking.enabled`: whether it runs); its focus flag; `"engaged"` while a face is followed, `"watching"` while tracking is on and nobody is, `None` when tracking is off |
| `base_following`, `body_yaw_deg` | `BaseFollowingSettings`, `float` | The base-following settings in force; where the base points, in degrees (positive left), eased — the body yaw the loop sends, `0.0` outside a session |
| `face_detection`, `face_detector` | `bool`, factory \| `None` | The caller's detection switch; the registered custom detector's factory |
| `presence`, `idle`, `idle_move`, `wobbling` | `bool`, `str`, factory \| `None`, `bool` | The idle behaviour's switches |
| `mic_sample_rate`, `mic_channels` | `int`, `int` | The capture format behind `audio_input` (16 kHz; stereo on the robot and the sim), while connected; `BridgeError` when the robot client holds no audio |
| `robot`, `raw` | `ReachyMini \| FakeReachyMini` | The upstream object, while connected ("The escape hatch") |
| `daemon` | `DaemonInfo \| None` | How the connection's daemon runs, as it reports it: `kinematics_engine` for any daemon; `launcher`, `camera`, `audio` (the devices the bridge then opens too), `scene`, `headless`, `preload_datasets`, `sim_displays` from the bridge's launchers, `None` where a daemon does not say; `None` while not connected |
| `capabilities` | `frozenset[str]` | What the connection's checks found: `"motion"`, `"camera"`, `"audio"`, `"emotions"` ("Lifecycle"); empty while not connected |
| `connected`, `running`, `config`, `synthesizer_error` | `bool`, `bool`, `ReachyMiniConfig`, `Exception \| None` | Connection state; session state; the config; a voice that failed to build |

### The values

```python
@dataclass(frozen=True)
class CameraFrame:
    frame_id: int                  # 1, 2, 3, … per feed: the key a result is matched on
    ts: float                      # the frame's time on the monotonic clock (capture when known, else arrival)
    image: NDArray[np.uint8]       # H×W×3 BGR, shared and read-only: copy before drawing on it
    head_pose: NDArray | None      # the 4×4 head pose at capture, when the backend stamps its frames

@dataclass(frozen=True)
class MicChunk:
    seq: int                       # 0, 1, 2, … per feed
    ts: float                      # the chunk's arrival on the monotonic clock
    samples: NDArray[np.float32]   # (frames, mic_channels) float32 capture, shared and read-only

@dataclass(frozen=True)
class Face:
    x: float                       # normalised image position in [-1, 1]: x right, y down, (0, 0) the centre
    y: float                       #   (the nose when the detector gives one, else the box's centre)
    roll: float | None             # head roll in radians; None when the detector gives neither eyes nor orientation
    size: float                    # the box's height as a fraction of the frame height
    track_id: int                  # the same positive integer for the same person from frame to frame; never reused
    bbox: tuple[float, float, float, float]   # x, y, width, height in pixels of the report's frame
    pitch: float | None            # head pitch / yaw in radians, from a detector that fits a head; None otherwise
    yaw: float | None
    distance_m: float | None       # metres from the robot's camera, from the face's size; None without a camera model

@dataclass(frozen=True)
class FaceReport:
    faces: tuple[Face, ...]        # everyone the detector reports, by track_id (oldest track first)
    ts: float                      # the frame's time
    source: str | None             # "yunet" | "custom"; None when the config names no detector
    active: bool                   # a detector is looking. False means UNKNOWN, not nobody
    head_pose: NDArray | None      # the pose the frame was captured from, when known
    frame: CameraFrame | None      # the frame the faces were found in; None while inactive
    frame_id: int                  # property: frame.frame_id, 0 without a frame

@dataclass(frozen=True)
class HeadTrackingReport:
    active: bool                   # the tracker runs (tracking on, inside a session)
    focus: bool                    # it holds the head exactly on the face
    attention: str | None          # "engaged" | "watching" | None
    track_id: int | None           # the face the head follows; None unless engaged
    ts: float                      # the time of the face report behind the last aim; 0.0 before any
    roll_deg: float                # the posture in the last aim: the mirrored roll
    offset_mm: float               #   and the lean along the look direction (+ toward the person, - back)
    in_personal_space: bool        # the followed person is inside the personal space (a published change)
    pinned_track_id: int | None    # the face the caller pinned; None: the tracker chooses
```

### Reading and subscribing

An `Observable[T]` is a value you read and subscribe to ([specs/core/observable.md](../../specs/core/observable.md)):

- **`.value`** is the current state, read from any thread with no await. The face report is refreshed on every detection (fresh coordinates), so `faces.value` is always the newest.
- **`.changes()`** is an async iterator of *published* values from the moment it is driven. The producer decides what counts as a change: `faces.changes()` wakes when the **set of faces in the frame changes** (a new `track_id` at once; one gone once its absence has held for 0.3 s), and when detection starts or stops — **never when a face moves**. `people.changes()` wakes when someone **arrives** (`arrived`) or **leaves** (`left`, with the reason), when a present person is **identified** (`identified`: their track gained a key from a recognising detector, `Person.identity`), and when detection starts or stops — not when the robot's own move takes someone out of the frame. `head_tracking.changes()` wakes when the head engages someone, hands the head back, switches to someone else, or when tracking, focus or the pin is switched. A subscriber that falls behind gets the latest value, not every intermediate one — what a client reacting to the present state wants after a slow step. Cancelling the task blocked in `async for` detaches it.
- **`.changes(every=True)`** yields every published value in order instead, one per pass of `async for`, so a client that records or counts changes misses none while it is busy. `faces`, `people` and `head_tracking` keep the last 64 values for it; a subscriber further behind loses the oldest, with a `WARNING` naming how many. The camera's `frames()` always gives the newest: a frame superseded is one to skip.
- **`.wait_for(predicate)`** returns the current value if it already matches, else the first *published* value that does — so it reacts to publications, like `changes()`, not to every silent refresh of `.value`. It checks every published value, so a match is found even when a later publication replaced it at once.

```python
report = bridge.faces.value                                   # the newest state, any time
if report.active and report.faces:
    person = report.faces[0]                                  # by track_id, not by importance

async for report in bridge.people.changes(every=True):       # someone arrived / left; detection on / off
    print(report.arrived, report.left)

followed = bridge.head_tracking.value.track_id                # whom the head follows (None: nobody)
```

**What the reports mean.** `active=False` means *no detector is looking* — detection off, or no camera frame reaching it for five seconds — and such a report always carries no faces; never read it as an empty room. The face list is ordered by `track_id`, oldest track first: index zero is the longest-seen face, **not** the one the head follows — that is `head_tracking.value.track_id`. A `track_id` is **geometric continuity**, not a recognised identity: the same id follows a person through a short run of missed detections; two people crossing, or someone leaving and coming back, can change ids. Keep your own map from `track_id` to who it is if you recognise people — or, if your detector recognises as it detects, give each face a key (`PixelFace.identity`): the tracks then keep recognised people apart, and the key comes back as `Face.identity` and, on the people present, `Person.identity` ([../guides/custom-face-detector.md](../guides/custom-face-detector.md)). `frame` is a reference to the shared camera frame the faces were found in: crop with `bbox` (clamped to the image) and **copy before drawing**.

## Errors

| Error | Raised by | Meaning |
|---|---|---|
| `BridgeError` | any verb | The base: a refused call (no voice configured, a verb outside a session, `connect()` on a connected bridge, `start()` on a running one, a bring-up step that failed — a detector that cannot be built among them —, an emotion cut short by a motor rest) |
| `MotorsNotEnabledError` | `play_emotion` | Motors are not `"enabled"`; nothing was sent |
| `GravityCompensationUnsupportedError` | `set_motors_state("gravity_compensation")` | The daemon's kinematics engine does not support it; nothing was sent |
| `AudioInterruptedError` | `play_audio`, `play_audio_stream` | A newer utterance — a `say`, `say_stream`, `play_audio` or `play_audio_stream` — replaced this one |
| `SpeechInterruptedError` | `say`, `say_stream` | The same, for the two verbs that speak text; a subclass of `AudioInterruptedError` |
| `TypeError` | `play_audio`, `play_audio_stream`, `say_stream` | Samples that are not float32 numpy arrays; an array given to `play_audio_stream` or a `str` to `say_stream`; a stream that is not async |
| `SoundInterruptedError` | `play_sound` | A newer sound file (an emotion's included) replaced this one |
| `DaemonError` | `connect()`, `start()` | The managed daemon could not be started, found or reached in time (`reachy_mini_bridge.errors`) |
| `ConfigError` | the `from_*` constructors | An invalid config; a `ValueError`, not a `BridgeError` |
| `ValueError` | `start_head_tracking`, `set_tracking`, `set_face_detection(True)`, `set_face_detector`, `set_idle_move`, `set_idle`, `set_motors_state`, `play_emotion`, `play_sound` | A mode that needs a detector with none configured; a pinned `track_id` that is not a person present; a factory that is not callable or builds the wrong thing; an unknown idle mode; an unknown motor state; an emotion name the library does not have; a sound file whose duration cannot be read |
| `FileNotFoundError` | `play_sound` | The name is neither a file on this machine nor one of the SDK's built-in sounds; nothing played |
| upstream's own exceptions | `connect()`, `start()`, `bridge.robot` | A connection the SDK could not make — no daemon at `robot.host:port` with nothing to spawn — propagates from `connect()` (or the `start()` that connects) as `reachy_mini` raises it, unwrapped (a managed daemon's failures are the bridge's `DaemonError`); what you call on `bridge.robot` raises what the SDK raises |

Every `BridgeError` subclass carries a message a tool can return to an agent as the reason.

## Cancellation and concurrency

**Cancelling the awaiting task is how you interrupt a verb** ([specs/core/bridge.md](../../specs/core/bridge.md) "Cancellation"), with three guarantees: the cancel returns promptly; the verb's effect stops with it; and the robot and the session stay usable for the next verb. What "the effect stops" means depends on the verb's class:

- **Spanning verbs** — `say`, `say_stream`, `play_audio`, `play_audio_stream`, `play_sound`, `play_emotion`, the `audio_input` stream, a `camera.frames()` follower — run for as long as their effect, and the cancel ends it: queued speech flushed, a sound file stopped, a trajectory no longer commanded, the wobbler reset. There is no rewind: the head stays where the cancel caught it, and the idle move blends in from there. A cancel owns only its own effect — cancelling a `say` does not stop a `play_sound`, cancelling an emotion waiting in the queue stops nothing that plays.
- **Instant verbs** — `set_motors_state`, `get_motors_state`, `start_head_tracking` / `stop_head_tracking` / `set_tracking`, `set_wobbling`, `set_presence` / `set_idle` / `set_idle_move` / `set_base_following`, `set_face_detection`, `list_emotions` — hand one short command to the SDK or the motion loop. The cancel returns promptly, but **an accepted command completes**: cancelling `set_motors_state("enabled")` once the command is accepted does not keep the motors from enabling, nor the motion loop from resuming with them. Likewise a `set_face_detection(False)` or `stop_head_tracking` that has begun stopping the detector finishes releasing it before the cancel propagates, while a `set_face_detection(True)` cancelled during its detector's build leaves the switch off and discards the build. What outlives the call is a mode, undone by its counterpart verb (`set_motors_state("disabled")`, `stop_head_tracking`, …), not by the cancel.
- **Bring-up, `connect()` and `start()`**, is the one spanning verb whose cancel waits: the step in flight (a daemon spawn, the robot connect, a media start, a check's wait, a detector's build) cannot be interrupted in its thread, so it finishes and is undone before the `CancelledError` propagates. A daemon spawn is the exception: it is told to stop, and ends within about a second, plus the daemon's own shutdown. An `asyncio.timeout` around the `async with` therefore bounds the *start* of the cleanup, not its end: budget for the step when you set one.

What runs together, and who wins:

| | Behaviour |
|---|---|
| `play_emotion` + `play_emotion` | queued in order, never overlapped |
| `say`, `say_stream`, `play_audio`, `play_audio_stream`: any two | the newest wins; the older raises `SpeechInterruptedError` (a `say` or `say_stream`) or `AudioInterruptedError` (a `play_audio` or `play_audio_stream`) |
| `play_sound` + `play_sound`, or an emotion's sound | the newest file wins; the replaced call raises `SoundInterruptedError`; a replaced emotion plays on silent |
| `say` or `play_audio` + `play_sound` | both play, mixed at the speaker |
| `say` + `play_emotion` | both run; wobbling is paused for the emotion, so speech does not sway the head while it plays |
| tracking + idle move | composed: the head looks at the face and breathes (`focus` holds it still on the face) |
| tracking + emotion | the emotion plays as recorded; the gaze fades back in after it, onto the same person — a face the move turned the camera away from is not counted as gone, and keeps its `track_id` |
| base following + anything | every move plays around the body yaw: the idle move and an emotion face the person; the base holds for an emotion's length, and after the person leaves until `hold_s` has passed |
| a mode verb + the same mode verb | one at a time per mode; the last call's value stands |

**Blocking SDK calls run off the event loop** (`asyncio.to_thread`), and the motion loop's 60 Hz target stream runs on its own thread, so moving never stalls audio. A detector's `detect` runs on a worker thread, one call at a time.

## Tracing

A verb returns when its effect is over; when the effect *started* is inside the call. The bridge reports it as **OpenTelemetry spans** ([specs/core/tracing.md](../../specs/core/tracing.md)): one span per call of a verb that makes the robot sound or move, with an event at each moment you cannot see from outside. Measuring how long someone waited for the robot's reaction is reading those events; [../guides/tracing.md](../guides/tracing.md) walks through a program that prints them.

The package depends on `opentelemetry-api` alone, so the spans cost nothing and go nowhere until your application installs an OpenTelemetry SDK and an exporter; there is nothing to configure on the bridge. The tracer is named `reachy_mini_bridge`.

| Span | Verb | Events, in order | Attributes (each prefixed `reachy_mini_bridge.`) |
|---|---|---|---|
| `reachy_mini_bridge.say` | `say`, `say_stream` | `first_text` (`say_stream`: the first non-empty piece of text arrived) · **`first_push`** (the first audio handed to the speaker) · `playback_ended` (the estimated end of what was heard) | `input` (`"text"` \| `"text_stream"`), `synthesizer` (its class name), `streamed` (the text synthesized as it arrived), `audio_seconds` (the audio handed to the speaker) |
| `reachy_mini_bridge.play_emotion` | `play_emotion` | `queued` (handed to the motion loop, after the motors check and the library load) · **`motion_started`** (out of the queue, the blend into the move begins) · `trajectory_started` (the recorded move begins, with its sound) · `trajectory_ended` | `emotion` |
| `reachy_mini_bridge.play_audio` | `play_audio`, `play_audio_stream` | **`first_push`** (the first audio handed to the speaker) · `playback_ended` (the estimated end of what was heard) | `input` (`"audio"` \| `"audio_stream"`), `audio_seconds` (the audio handed to the speaker) |
| `reachy_mini_bridge.play_sound` | `play_sound` | **`sound_started`** (the player started the file) · `playback_ended` (the file's estimated end) | `sound_file`, `audio_seconds` (the file's duration) |
| `reachy_mini_bridge.set_motors_state` | `set_motors_state` | — | `motors_state` |
| `reachy_mini_bridge.start_head_tracking` | `start_head_tracking` | — | `focus`, `track_id` (each when given) |
| `reachy_mini_bridge.stop_head_tracking` | `stop_head_tracking` | — | — |

The event in bold is the verb's **effect start**: the moment the robot first sounds or first moves. An event the call did not reach is absent — an emotion cancelled while it waited has `queued` alone.

Every span also carries `reachy_mini_bridge.outcome`, on every way out of the call:

| Outcome | The call |
|---|---|
| `completed` | returned |
| `interrupted` | was replaced by a newer one (`SpeechInterruptedError`, `SoundInterruptedError`) |
| `cancelled` | had its task cancelled — the *call's* outcome: an instant verb's accepted command still completes ("Cancellation and concurrency") |
| `failed` | raised anything else; the exception is recorded on the span, its status `ERROR` |

**How the spans join yours.** A verb's span is a child of the span current when you await the verb, and a span opened by what the verb runs — a synthesizer tracing its own utterance, as tts-engine does — is a child of the verb's. Wrap a reaction in a span of your own and the trace holds every step under it:

```python
from opentelemetry import trace

tracer = trace.get_tracer("my_app")

with tracer.start_as_current_span("reaction"):
    await bridge.play_emotion("happy")  # reachy_mini_bridge.play_emotion, under "reaction"
    await bridge.say("hello")  # reachy_mini_bridge.say, the synthesizer's span under it
```

**The names are stable.** Read them from `reachy_mini_bridge.tracing` (`TRACER_NAME`, `SPAN_SAY`, `EVENT_FIRST_PUSH`, `ATTR_OUTCOME`, …) instead of typing the strings; a name changes only as a breaking change.

**Times.** Span and event times are UTC wall clock, comparable with any other package's spans. The reports of continuous work — frames, mic chunks, faces, people — are no spans: they carry a `ts` on the bridge's clock ("Units"), and `reachy_mini_bridge.tracing.wall_clock(ts)` converts one to a UTC `datetime` to place it on a trace. For an arrival, `Person.first_seen_ts` is when the detector first saw the person and the arrival's report is when they were confirmed, 0.3 s or more later.

`first_push` is the moment the audio enters the speaker's queue; the delay from there to the sound in the room (a few tens of milliseconds on a robot connected to this machine, more over WebRTC) is outside what the bridge measures.

## Units

| Value | Unit |
|---|---|
| Motion offsets (`IdleOffsets`) | millimetres (`z_mm`) and degrees (`roll_deg`, `pitch_deg`, `yaw_deg`, `antenna_*_deg`) |
| A face's position (`Face.x`, `Face.y`) | normalised image coordinates in [-1, 1]; `size` a fraction of the frame height |
| A face's box (`Face.bbox`, `PixelFace.bbox`) | pixels of the full camera frame |
| A face's head angles (`roll`, `pitch`, `yaw`; `PixelFace.orientation`) | **radians**, as seen from the camera |
| A head pose (`CameraFrame.head_pose`, `FaceReport.head_pose`) | a 4×4 matrix in metres, world frame (x forward, y left, z up) |
| Times (`ts`) | seconds on the bridge's monotonic clock, `time.perf_counter()` — the same clock as `time.monotonic()` on macOS and Linux, and finer than it on Windows before Python 3.13; `reachy_mini_bridge.tracing.wall_clock(ts)` gives the UTC wall-clock time ("Tracing") |
| Camera image | `uint8` BGR, H×W×3 |
| Mic chunks (`audio_input`) | `bytes` of int16 little-endian PCM, mono by default, at `mic_sample_rate` (16 kHz) |
| Synthesizer output (`SpeechSynthesizer.synthesize`, `synthesize_stream`) | `float32` mono numpy in [-1, 1], shape `(n,)`, at `synth.sample_rate` |

## Extension contracts

Three seams take your code, each with a complete program that runs on the fake: a synthesizer in [../getting-started.md](../getting-started.md), a detector in [../guides/custom-face-detector.md](../guides/custom-face-detector.md#a-complete-program), an idle move in [../guides/custom-idle-move.md](../guides/custom-idle-move.md).

**A voice — `SpeechSynthesizer`** ([specs/audio/audio.md](../../specs/audio/audio.md)). Any object with a `sample_rate` (int, Hz, fixed) and a `synthesize(text)` returning an async iterator of float32 mono chunks in [-1, 1], shape `(n,)`. Pass it to `ReachyMiniBridge(config, synthesizer=...)` as the default voice, or per call to `say(text, synth)` / `say_stream(text_stream, synth)`. **`StreamingSpeechSynthesizer`** extends it with `synthesize_stream(text_stream)`: the same chunks from an async iterator of text pieces, concatenated verbatim, empty pieces skipped, no audio for a stream without text, the stream's own exception propagated; `say_stream` uses it to speak as the text arrives. Declare your class with that type so the type checker checks the method; without it, `say_stream` speaks the whole text once the stream ends. An engine that emits int16 converts with `int16_to_float32`. The bridge resamples to the speaker's rate; your rate is yours.

**A detector — `FaceDetector`** ([specs/vision/perception.md](../../specs/vision/perception.md) "Custom detectors"). Any object with `detect(frame_bgr, ts) -> Sequence[PixelFace]`, called once per new frame on a worker thread, never concurrently; an optional `close()`. Registered as a zero-argument **factory** (a class is one) through `FaceDetectionSettings(face_detector=...)` or `set_face_detector(...)`, with `face_detection.detector: "custom"`; the loop builds a fresh detector from it at every detection start. Faces come back in pixels of the frame given, unsmoothed; the frame is shared and read-only.

**An idle move — `IdleMove`** ([specs/motion/motion.md](../../specs/motion/motion.md) "Custom idle moves"). Subclass it and implement `offsets(t) -> IdleOffsets`, the pose as offsets from neutral `t` seconds into the idle entry; optionally `gaze_offsets(t)`, the motion around the tracked face (neutral by default: the head sits on the aim). Registered as a factory through `MotionSettings(idle="custom", idle_move=...)` or `set_idle_move(...)`, built fresh at every idle entry so `t` starts at 0. `offsets` runs at 60 Hz on the motion thread: fast, pure, continuous, starting at rest (zero velocity at `t = 0`); every value finite. A move that raises or returns a bad value costs one warning and the hold until another is registered.

## The escape hatch

`bridge.robot` is the upstream `reachy_mini.ReachyMini` on `real` and `sim` (the `FakeReachyMini` on `fake`), while the session runs. Everything upstream offers is there, with two things to know:

- **Two writers of the head fight.** The motion loop is the one writer of the robot's target pose at 60 Hz. Upstream's `set_target`, `goto_target`, `look_at_*`, `play_move`, `wake_up` and `goto_sleep` write it too, and a daemon-side move blocks every target for its duration. To drive the head yourself, turn presence off (`set_presence(False)`): the loop then commands nothing between verbs, and the head is yours until the next `play_emotion`.
- **The camera has one reader.** Upstream hands each frame out once: `robot.media.get_frame()` beside `bridge.camera` steals frames from the detector and every other consumer, silently. Sample frames from `bridge.camera.latest()`, follow them with `bridge.camera.frames()`.
- **The microphone has one reader** too. `robot.media.get_audio_sample()` hands each 10 ms chunk out once: calling it beside `bridge.mic` splits the capture, and every `audio_input()` stream loses the chunks you took. Stream with `audio_input()`, sample with `bridge.mic.latest()`.
- **Do not restart the media pipeline.** `robot.media.stop_recording()` / `start_recording()` mid-session reopens the audio on the system's default devices on macOS, so speech and the mic silently leave the robot ([../internals/upstream-sdk-notes.md](../internals/upstream-sdk-notes.md)). The bridge opens the pipeline once per session.
- **Upstream's own face tracking** (`robot.start_head_tracking`) is never armed by the bridge; arming it yourself makes the daemon discard the client's head target.
