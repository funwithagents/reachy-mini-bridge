# Configuration reference — `ReachyMiniConfig`

Every field of the bridge's declarative config: its default, what it does, and the verb that changes it at run time. This is the consumer's home for the config; the design and the validation rules behind each block are in [specs/core/config.md](../../specs/core/config.md). [examples/configs/full.json](../../examples/configs/full.json) is the inventory with placeholder values, and [examples/configs/](../../examples/configs/) holds a short profile per setup.

`ReachyMiniConfig` is one declarative object, buildable from a dict, a JSON string or a JSON file — `ReachyMiniBridge.from_dict(...)`, `.from_json(...)`, `.from_json_file(...)` take the same input; `ReachyMiniBridge("fake")` is the backend-string shorthand for a config with everything else at its default. **Every block is optional** — `ReachyMiniConfig()` is a valid config: the real robot, upstream's connection defaults, no daemon management, no voice, everything at rest switched on, no detector. Unknown keys in a bridge-owned block are a `ConfigError`, so a typo is caught at load time.

**Relative paths** — a `daemon.scene` file, the `tts` block's files — are relative to the config file's own folder when it is loaded with `from_json_file`, whatever the working directory; from a dict or a JSON string, to the working directory. `base_dir=` on any of the three names another folder.

```json
{
  "backend": "sim",

  "robot": {
    "host": "127.0.0.1",
    "port": 8000
  },

  "daemon": {
    "spawn": "auto",
    "headless": false,
    "camera": {
      "source": "webcam"
    }
  },

  "tts": {
    "module": {
      "type": "phonon",
      "voice": "Micah"
    }
  },

  "face_detection": {
    "detector": "yunet",
    "enabled": true,
    "width": 1280,
    "score_threshold": null,
    "target_fps": null,
    "max_distance_m": null
  },

  "motion": {
    "presence": true,
    "idle": "breathing",
    "wobbling": true,
    "tracking": {
      "enabled": true,
      "focus": false,
      "mirroring": { "enabled": true, "gain": 1.0, "max_deg": 20.0 },
      "approach": { "enabled": true, "lean_mm": 15.0 },
      "personal_space": { "enabled": true, "distance_m": 0.4, "max_back_mm": 20.0, "span_m": 0.2, "exit_margin_m": 0.2 }
    }
  }
}
```

That is the example config in brief — the MuJoCo viewer, started for you, seeing through your webcam, with a local voice. It is the maximal setup, a demo and the inventory; a minimal one is a profile in [examples/configs/](../../examples/configs/).

## `backend`

`"real"` (default), `"sim"` or `"fake"` — see [backends-and-capabilities.md](backends-and-capabilities.md). Changing this one string moves a config between the robot and the simulator; every other block is accepted on both, even where it does nothing (the MuJoCo knobs on `real`). The offline `fake` has no daemon, so a `daemon.spawn` other than `"never"` is a `ConfigError` there — set it to `"never"` (or drop the `daemon` block) and the same file runs on the fake.

## `robot` — how to reach the robot

Keyword arguments forwarded verbatim to upstream's `ReachyMini(...)`, so their names and defaults are upstream's, not the bridge's. Unknown keys are rejected at config time (checked against the upstream signature) rather than failing at connect time. The ones you are likely to set:

| Field | Default | What it does |
|---|---|---|
| `host` | `"reachy-mini.local"` | Where the daemon listens. A wireless robot's IP or hostname; `"127.0.0.1"` for a local daemon |
| `port` | `8000` | The daemon's port |
| `connection_mode` | `"auto"` | Transport to the daemon: `"auto"`, `"localhost_only"` or `"network"` (upstream 1.11's values; the bridge checks the key, upstream the value) |
| `media_backend` | `"default"` | How audio/video are carried; `"local"` is what a local daemon serves, the default is the WebRTC stream a wireless robot serves |
| `timeout` | `5.0` | Seconds to wait on the connection |
| `robot_name` | `"reachy_mini"` | The robot's name on the daemon |
| `automatic_body_yaw` | `true` | Upstream's automatic body-yaw following |
| `log_level` | `"INFO"` | Upstream client log level |

Two keys are **reserved**: `use_sim` (derived from `backend`) and `spawn_daemon` (use `daemon.spawn`) — either one is a config error pointing you at the right field. On `fake` the block is validated but unused. When the bridge manages the daemon (`daemon.spawn` other than `"never"`), it fills in what a local daemon needs for anything you left unset — `host` `127.0.0.1`, `port` `8000`, `connection_mode` `"network"`, `media_backend` `"local"` — and `host`, if you do set it, must be `127.0.0.1` or `localhost` (IPv4 loopback: upstream's client forms its URL from the raw host and cannot reach `::1`).

## `daemon` — whether the bridge starts one

| Field | Default | What it does |
|---|---|---|
| `spawn` | `"never"` | `"never"`: only connect, to a daemon you run (what a wireless robot needs). `"auto"`: reuse one already listening at `host:port`, else start one and stop it on exit. `"always"`: insist on starting one — a port already in use is an error |
| `headless` | `true` | *sim only.* `true` runs MuJoCo with no window: motion and audio, and on Linux the rendered camera too (offscreen through EGL); on macOS no camera. `false` opens the **viewer** (under `mjpython` on macOS), so you watch the robot and the `sim` camera works everywhere; needs an unlocked GUI session |
| `scene` | `null` | *sim only.* An upstream scene name (`"empty"`, `"minimal"`), or the path of a scene `.xml` for the bridge's launcher — how the test scene and its props get loaded ([specs/testing/sim_scene.md](../../specs/testing/sim_scene.md)) |
| `kinematics_engine` | `"analytical"` | The kinematics engine the daemon solves every head target through — `"analytical"` or `"placo"`, sim and robot alike; see [Kinematics engines](#kinematics-engines) below. `"placo"` needs the `placo` extra, checked when the daemon starts |
| `camera` | `{"source": "sim"}` | *sim only.* What the sim's camera shows — see the table below |
| `audio` | both `null` | *sim only.* The simulated robot's microphone and speaker, by name — see the table below |
| `sim_displays` | all `false` | *sim viewer only.* What the viewer window draws besides the scene — see the table below |
| `preload_datasets` | `true` | Downloads the recorded-move datasets in the background at startup, so the first `play_emotion` doesn't wait on a download. Readiness isn't delayed either way |
| `startup_timeout` | `120.0` | Seconds to wait for a spawned daemon to become ready (a positive, finite number). Generous for a daemon's first start after an install, when GStreamer builds its plugin registry (prepared ahead by the setup's media item, `media:gstreamer-registry`) |

`spawn` other than `"never"` needs `backend` `"sim"` or `"real"` (`fake` has no daemon). On `real` it starts the hardware daemon of a robot plugged into **this machine** over USB — it wakes the robot, and puts it to sleep on exit. `headless`, `scene`, `camera`, `audio` and `sim_displays` are MuJoCo knobs and play no part on `real`; `kinematics_engine` applies to both. Every field here describes a daemon the bridge starts: a daemon you run yourself, a wireless robot's included, keeps whatever it was started with. The commands the bridge runs, for starting a daemon by hand: [../guides/running-daemons.md](../guides/running-daemons.md).

### Kinematics engines

The daemon turns every head pose into motor angles through one kinematics engine, chosen when it starts. The bridge passes the one the config names to every daemon it spawns, the simulator's included, so the sim rejects and accepts the same poses as a robot on that engine would.

| `kinematics_engine` | What it is | Needs | Head limits | Gravity compensation |
|---|---|---|---|---|
| `"analytical"` (default) | upstream's default: a closed-form solver, never fails to solve | nothing beyond the base package | relative head/body yaw 65°, body yaw 160° | no — `set_motors_state("gravity_compensation")` raises |
| `"placo"` | a whole-body solver over the robot's URDF; a pose it cannot reach is rejected by the daemon | the `placo` extra (`reachy-mini-bridge[placo]`); a spawn without it fails naming the extra | tilt cone 35°, relative yaw 55° | yes, on a robot (the only engine that computes the compensating currents); the sim accepts the mode and does nothing |

Installing the `placo` extra changes nothing by itself: the engine is this field's choice. A stock wireless robot's own daemon runs the analytical engine ([backends-and-capabilities.md](backends-and-capabilities.md)); to run on another, start that daemon yourself with upstream's `--kinematics-engine` flag. What the bridge learned about the engines is in [../internals/upstream-sdk-notes.md](../internals/upstream-sdk-notes.md).

**`daemon.camera`** — the sim's eyes ([specs/daemon/sim_daemon.md](../../specs/daemon/sim_daemon.md)). The block launches a daemon the bridge spawns. A daemon that reports its camera, as every run of the bridge's sim launcher does, wins over the block, with a warning when the two differ; the block is what the tracker uses on a daemon that reports none, such as upstream's `reachy-mini-daemon --sim`. The daemon's values are in `bridge.daemon` ([api.md](api.md) "Properties and reports"):

| Field | Default | What it does |
|---|---|---|
| `source` | `"sim"` | `"sim"` renders the scene from the robot's eye camera (the viewer, or headless on Linux). `"webcam"` relays your computer's camera instead, so the person in front of the screen is who the simulated robot sees and follows — headless or viewer |
| `device` | `null` | *webcam only.* `null` is the default camera; an integer is a macOS device index, a string a Linux device path (`/dev/video0`) |
| `hfov_deg` | `70.0` | *webcam only.* The camera's horizontal field of view in degrees, which the tracker's intrinsics derive from — match it to your camera for an accurate aim |

**`daemon.audio`** — the sim robot's microphone and speaker ([specs/daemon/sim_daemon.md](../../specs/daemon/sim_daemon.md) "Audio devices"). Without it the sim uses the robot's sound card when one is plugged in, else your computer's default microphone and speakers. Name a device instead — a virtual cable a test speaks into, a sink nobody hears — and the daemon opens it, says so in its report, and every bridge on this machine opens the same one, whatever its own config ([specs/audio/audio.md](../../specs/audio/audio.md) "The robot's audio devices"). A name matches the one device whose name contains it, as the robot's card is matched; none or several fail the daemon's start, naming the devices. A named device runs without echo cancellation:

| Field | Default | What it does |
|---|---|---|
| `input_device` | `null` | The microphone: a device name as your system shows it — `"BlackHole 2ch"` in the macOS Sound settings, a PulseAudio / PipeWire source's description on Linux (a real source: a null sink's monitor is not one) |
| `output_device` | `null` | The speaker, the same way |
| `discard_output` | `false` | No speaker at all: the robot's sound plays in real time into nothing (a GStreamer `fakesink` paced on the clock), so `say` still lasts as long as the speech, and every bridge on this machine discards too. For a machine whose only audio device is a cable feeding the robot's microphone — a CI runner — where any speaker, the default included, would let the robot hear itself. `true` together with an `output_device` is a `ConfigError` |

**`daemon.sim_displays`** — what the viewer shows ([specs/daemon/sim_displays.md](../../specs/daemon/sim_displays.md)); every one is viewer only, so any of them `true` with `headless: true` is a `ConfigError`:

| Field | Default | What it does |
|---|---|---|
| `camera_overlay` | `false` | The camera stream as a picture in the top-right corner of the viewer window — the rendered eye camera, or the webcam mirrored |
| `robot_gaze` | `false` | A blue line along the eye camera's optical axis in the 3D scene: where the robot looks |
| `face_markers` | `false` | An ellipsoid per face the bridge detects, where the bridge places it (green for the face the head follows, labelled with its `track_id`); the bridge sends them to the daemon while the session runs |

## `tts` — the default voice for `say`

A [tts-engine](https://github.com/funwithagents/tts-engine) `engine` block, carried through verbatim: `module.type` picks the provider, and its extra, `reachy-mini-bridge[tts-<module.type>]`, must be installed. The remaining keys are the provider's own, documented on [tts-engine's module pages](https://github.com/funwithagents/tts-engine/blob/main/docs/modules/index.md). Three examples follow; every other provider has the same shape.

A local model (`tts-phonon`), no key, no torch, and no network once its model is cached:

```json
"tts": {
  "module": {
    "type": "phonon",
    "voice": "Micah"
  }
}
```

A hosted provider (`tts-elevenlabs`), whose key is read from the environment variable `api_key_env` names — the provider's usual one when the field is absent — or from the `secrets` your code passes to the bridge ([api.md](api.md#construction)). A key is never written in the config: an `api_key` field is refused.

```json
"tts": {
  "module": {
    "type": "elevenlabs",
    "api_key_env": "ELEVENLABS_API_KEY",
    "voice_id": "..."
  }
}
```

Or Gradium (`tts-gradium`), keyed the same way:

```json
"tts": {
  "module": {
    "type": "gradium",
    "api_key_env": "GRADIUM_API_KEY",
    "voice_id": "..."
  }
}
```

Whatever the provider, `say` plays audio that arrives at the speaker's 16 kHz as is and resamples any other rate to it.

Omit the block and `say` raises unless you pass your own `SpeechSynthesizer`. A block that fails to build — extra not installed (the error names the extra), API key unset — leaves the robot fully usable without a voice and puts the cause on `bridge.synthesizer_error`. Setting up a voice, task by task: [../guides/audio.md](../guides/audio.md).

## `audio` — the microphone array

| Field | Default | What it does |
|---|---|---|
| `xvf3800` | `null` | The XVF3800 audio-processor profile applied when the media session starts, as a list of `[name, [values…]]` pairs. `null` keeps the firmware defaults. Written from the client on a USB robot, posted to the robot's daemon on a wireless one. A profile that does not apply — always so on a sim, which has no XVF3800 — logs one warning naming the cause and the session opens; the daemon failing the write, or being unreachable, fails the start with `BridgeError` |

## `face_detection` — who is in front of the robot

| Field | Default | What it does | Runtime verb |
|---|---|---|---|
| `detector` | `null` | Which detector the bridge runs on the camera feed's frames: `null` none (no detection, no tracking — `enabled` or `tracking.enabled` on is then a config error); `yunet` the shipped detector, upstream's model run by the bridge (nothing to install; the weights download into the Hugging Face cache on first use); `custom` your own, registered from code with `FaceDetectionSettings(face_detector=...)` or `set_face_detector(...)` (see [../guides/custom-face-detector.md](../guides/custom-face-detector.md)); session entry refuses `custom` with none registered | — the name is config-only; `set_face_detector` registers the `custom` factory |
| `enabled` | `false` | Runs the detection loop from session entry, so `bridge.faces` reports who is there. Needs no motors, needs a `detector`. The loop also runs whenever `motion.tracking.enabled` is on, whatever this says | `set_face_detection` |
| `width` | `640` | The width the shipped detector works at — its cost per frame against its precision. 640 px costs about four times upstream's own 320 and is where YuNet's eye-line roll becomes usable within about half a metre of the Lite, which the tracker's mirroring reads; `320` is the floor for small onboard compute, at the price of the mirror; `null` detects on the full frame. A custom detector's width is its author's | — |
| `score_threshold` | `null` | The confidence the shipped detector keeps a face from, strictly between 0 and 1 — who counts as a face at all. `null` uses upstream's own (0.6 today). Raise it (say `0.75`) when posters, reflections or profiles are taken for people; lower it (say `0.45`) to catch faces farther away or in dim light, at the price of more false detections. A custom detector's threshold is its author's | — |
| `target_fps` | `null` | A ceiling on detections per second, for any detector: the loop skips frames. `null` detects once per new camera frame. The lever for the wireless robot, whose camera streams at 30 fps. The loop logs the detector's mean time and rate once, 10 s in | — |
| `max_distance_m` | `null` | How far from the robot's camera a face may be to count, in metres, for any detector. `null` sets no limit. A face beyond it is not reported and is never one of the people present, so the head never follows it — what keeps people passing at the back of a room out of `bridge.people`. Someone already present is kept until an eighth of the limit beyond it (2.25 m for `2.0`), so a person standing at the limit does not come and go. The distance is estimated from the face's size: the limit cuts at about this value | — |

`face_detector` is a Python-only field (`FaceDetectionSettings(face_detector=MyDetector)`): a JSON file names the mode, code supplies the detector; the key in a file is a `ConfigError`.

## `motion` — what the robot does at rest

`presence`, `wobbling` and `base_following.enabled` default to `true`, `tracking.enabled` to `false` (it needs a `face_detection.detector`) and `idle` to `"breathing"`; each has a runtime verb that changes it while the session is entered.

| Field | Default | What it does | Runtime verb |
|---|---|---|---|
| `presence` | `true` | Fills every idle moment with the idle move, so the robot never looks dead between verbs. `false` commands the head only while a verb runs — for a caller driving the head itself. Emotions play either way | `set_presence` |
| `idle` | `"breathing"` | Which idle move presence plays: `breathing` (slow breaths with rests, the head roaming, the antennas flicking), `hold` (a still neutral) or `custom` (your own `IdleMove`, registered from code with `MotionSettings(idle_move=...)` or `set_idle_move`; the hold until one is registered). Ignored while `presence` is off | `set_idle` / `set_idle_move` |
| `wobbling` | `true` | Sways the head with every sound the robot plays. `false` keeps it still while audio plays | `set_wobbling` |
| `tracking` | off | The bridge's head tracker and the posture it gives the head: an object, below (a `true` / `false` there is a config error pointing at `{"enabled": …}`) | `set_tracking` / `start_head_tracking` / `stop_head_tracking` |
| `base_following` | on | The base turns toward the person the head follows, and every move — the idle move, an emotion — plays around that body yaw: an object, below | `set_base_following` |
| `max_tilt_deg` | `25.0` | The most the head tilts from upright — pitch and roll together — while it looks at someone, its yaw kept. A Lite's head stops tilting near 27°–33° and, asked for more, stalls in yaw as well, so a person standing above the robot would see it freeze; at most 35. Read at session start | — |

`idle_move` is a Python-only field (`MotionSettings(idle="custom", idle_move=SlowNod)`), as `face_detector` is; the key in a file is a `ConfigError`. Writing one: [../guides/custom-idle-move.md](../guides/custom-idle-move.md).

**`motion.tracking`** — the head tracker: whether it runs, whether it holds the head exactly on the face, and the posture it takes toward the person it follows. The posture yields to the robot's reach: a pose the kinematics cannot solve — a retreat and a roll far to one side add up fast — loses the idle motion first, then the offset, then the roll, so the head always looks at the person. The same object, `TrackingSettings`, is the runtime API: `bridge.tracking` reads it, `set_tracking(settings)` applies one ([api.md](api.md)). Every key is optional; a part given in part keeps the defaults of the rest. Guide: [../guides/perception-and-tracking.md](../guides/perception-and-tracking.md).

| Field | Default | What it does |
|---|---|---|
| `enabled` | `false` | The tracker keeps the reported face in view from session entry, the head breathing while it looks. Needs no motors (the head moves once they are `enabled`) but a `face_detection.detector` (`true` with none is a config error) |
| `focus` | `false` | Holds the head exactly on the face, the idle move's own head motion left out (its antennas kept). The posture stays |
| `mirroring` | on | The head rolls with the person's head roll, as a mirror does; below |
| `approach` | on | The head leans toward the person it follows; below |
| `personal_space` | on | The head pulls back from someone too close; below |
| `frame_delay_s` | `0.0` | The delay between a camera frame's arrival and the head pose it was taken from, in seconds, at most 0.5. `0` aims each face against the head's pose when its frame arrived, which is right within a few hundredths of a second on a Lite over USB and on the sim. Set a longer one for a slower camera path, tuned as the perception guide explains ([../guides/perception-and-tracking.md](../guides/perception-and-tracking.md#tuning-the-frame-delay)); `"estimate"` has the tracker estimate it from the head's own turns, which drifts long on a robot while the person moves and makes the head follow in steps |

**`motion.tracking.mirroring`** — the person's head roll, mirrored: both heads lean toward the same side of the room. A tilt under 3° reads as upright (the landmarks' jitter), and the roll eases in within about a second. It is as good as the detector's roll: YuNet at the default width reads about two thirds of the roll of a face 0.45 m from the Lite, more nearer, little beyond 0.6 m.

| Field | Default | What it does |
|---|---|---|
| `enabled` | `true` | Mirror the person's roll |
| `gain` | `1.0` | Degrees of mirrored roll per degree of the person's, past the deadband. Above `1` corrects a detector that under-reads |
| `max_deg` | `20.0` | The largest mirrored roll either way, at most 30 |

**`motion.tracking.approach`** — the head sits a little forward while it follows someone, along the direction it looks, easing in over about half a second.

| Field | Default | What it does |
|---|---|---|
| `enabled` | `true` | Lean toward the person |
| `lean_mm` | `15.0` | How far forward, at most 30 mm |

**`motion.tracking.personal_space`** — a person nearer than `distance_m` pushes the head back, the retreat growing over `span_m` up to `max_back_mm`: a recoil that reads as "you are close" (the head's travel is a few centimetres, it cannot keep a distance). The distance is the face's `distance_m`, from its size in the image.

| Field | Default | What it does |
|---|---|---|
| `enabled` | `true` | Pull back from someone too close |
| `distance_m` | `0.40` | The distance from the robot's camera inside which the head retreats |
| `max_back_mm` | `20.0` | The largest retreat, at most 30 mm |
| `span_m` | `0.20` | The intrusion over which the retreat grows from nothing to `max_back_mm` |
| `exit_margin_m` | `null` | How far beyond `distance_m` a person who entered must go before they count as having left — the personal space event's hysteresis, so someone standing at the boundary never flickers it. `null`: 12.5 % of `distance_m` (5 cm at 0.40 m), since the distance estimate's noise grows with the distance; set it wider for a detector with a jumpier box |

**`motion.base_following`** — the base toward the person: while the head follows someone well to one side, the base turns onto them, so the head no longer works at the edge of its range and the whole posture stays within reach; an emotion played meanwhile is performed toward the person; once they leave, the base keeps facing where they were for `hold_s`, then eases back to the front. The base turns only for a turn worth making — once the person's direction is more than `deadband_deg` from where the base points — and then catches up fully, so the deadband is also how far they move before the next turn. The same object, `BaseFollowingSettings`, is the runtime API: `bridge.base_following` reads it, `set_base_following(settings)` applies one, and `bridge.body_yaw_deg` reads where the base points ([api.md](api.md)). Every key is optional.

| Field | Default | What it does |
|---|---|---|
| `enabled` | `true` | Turn the base toward the person. Off, the body yaw is 0 as it always was and only the robot's own kinematics ever turn the base |
| `deadband_deg` | `20.0` | How far, in yaw, the person's direction must be from where the base points before the base turns onto them, at most 60. Smaller moves the base more often and keeps more of the posture at the far sides: with breathing on top, the default posture is out of reach from about 32° of head-body delta level, 14° looking up |
| `hold_s` | `20.0` | How long the base keeps facing where the person was once nobody is followed, before easing back to the front; `0` returns as soon as the tracker lets go |
| `lag_s` | `0.8` | How long the person's direction must have been past the deadband before the base turns: the head is on them by then and the body follows, as a person turns to someone. `0` starts the base with the head, which reads as the body doing the turning |

## Validation

Every `from_*` constructor path validates identically, as it parses — before the bridge is constructed; a failure is a `ConfigError` (a `ValueError`) naming the field. The rules in full are in [specs/core/config.md](../../specs/core/config.md) "Validation rules"; the ones a consumer meets:

- `backend` is `real`, `sim` or `fake`; `daemon.spawn` is `never`, `auto` or `always`, and anything but `never` needs `sim` or `real`; `daemon.kinematics_engine` is `analytical` or `placo`.
- `face_detection.enabled: true` or `motion.tracking.enabled: true` with no `face_detection.detector` is an error naming both fields.
- `motion.tracking` is an object; its numbers are finite and within the bounds the tables give.
- `motion.base_following` is an object; its numbers are finite and within the bounds the table gives.
- `daemon.sim_displays` entries `true` with `daemon.headless: true` is an error naming both.
- `robot.host`, when the bridge manages the daemon, must be `127.0.0.1` or `localhost`; `robot.use_sim` and `robot.spawn_daemon` are refused.
- Numbers are finite: `daemon.startup_timeout` positive, `face_detection.width` a positive integer, `face_detection.score_threshold` strictly between 0 and 1, `face_detection.target_fps` positive, `face_detection.max_distance_m` positive, `daemon.camera.hfov_deg` strictly between 1 and 179.
- A `ReachyMiniConfig` assembled in code is not validated by the config layer; the bridge raises `ValueError` for the detector contradiction at session entry.
- The `tts` block is tts-engine's to validate, and it does so when the bridge is **constructed** — the provider is built then, a local model's weights loaded with it — reporting a failure through `bridge.synthesizer_error` rather than raising ([api.md](api.md#construction)). Everything else that can fail at run time — the daemon, the connection, the detector's build — fails in `start()`.
