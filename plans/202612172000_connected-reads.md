# Connected reads: the emotion names and the mic format

**Status:** Done

Implements `specs/core/bridge.md` ("Lifecycle": what a connected bridge exposes; the mic verbs; the emotions library) and `specs/audio/audio.md` ("Mic in"): `list_emotions()`, `mic_sample_rate` and `mic_channels` read from `connect()` on, not only while running, and the format getters raising `BridgeError` where upstream answers `-1` (a robot client that holds no audio). Every other verb stays gated on a running session. The control panel is unchanged: it starts without connecting first, and its status already reads the mic rate as absent on a `BridgeError`.

## Scope

- `src/reachy_mini_bridge/bridge.py` — `list_emotions`, `mic_sample_rate`, `mic_channels` gated on the connection; a `_require_connection_media()` beside `_require_media()`
- `src/reachy_mini_bridge/audio.py` — `MediaSession.mic_sample_rate` / `mic_channels` raise `BridgeError` on a value below 1
- `tests/test_bridge.py` — the connected reads, the refusals before connect and after disconnect, the no-audio client
- `tests/test_audio.py` — the getters' refusal on a client with no audio
- `docs/reference/api.md`, `docs/guides/audio.md` — what a connected bridge reads; the format's error

## Steps

1. **The media session's format** (`audio.py`). `mic_sample_rate` and `mic_channels` read upstream's value and raise `BridgeError` ("the robot client holds no audio …") when it is below 1. Test on a bare `MediaSession` over a fake whose getters answer `-1`.
2. **The bridge's gates** (`bridge.py`). `_require_connection_media()` returns `self._media` or raises `BridgeError` with the "while the bridge is connected" wording `robot` uses; `mic_sample_rate` / `mic_channels` go through it. `list_emotions` checks `self._connection` instead of `_require_running`. `play_emotion` and `audio_input` keep their running gate.
3. **Tests on the fake** (`tests/test_bridge.py`):
   - after `connect()` and before `start()`: `list_emotions()` returns the fake's names, `mic_sample_rate` / `mic_channels` the fake's format, and the robot received no command; `play_emotion` and `audio_input` still raise.
   - between `stop()` and `disconnect()` on a connected bridge: the three still read.
   - constructed, and after `disconnect()`: the three raise `BridgeError` (`mic_sample_rate` moves from the session-API parametrization to a connection one, with `mic_channels` and `list_emotions`).
   - an emotions load that fails at connect: `"emotions"` absent, then a `list_emotions()` while connected loads it.
   - a client whose media holds no audio (upstream's `-1`): `connect()` returns, `mic_sample_rate` and `mic_channels` raise `BridgeError`.
4. **Docs.** `docs/reference/api.md` "Lifecycle": the three connection reads beside `robot` / `daemon` / `capabilities`, `list_emotions` out of the running-only list; the properties table's mic row: while connected, `BridgeError` without audio. `docs/guides/audio.md`: the format readable from `connect()`, for configuring a recognizer ahead.
5. **Statuses.** This plan `Done`. `specs/core/bridge.md` and `specs/audio/audio.md` stay `Updated` while `202612171040_bridge-connect-lifecycle.md` is in progress; that plan's completion returns them to `Implemented`.

## Verification

- `uv run ruff check .`, `uv run ruff format src tests tests-e2e examples`, `uv run pyright`, `uv run pytest` — all green, the tests of steps 1 and 3 included.
- CI green on the pull request (the live tier exercises the getters through the audio tests).

Mark this plan `Done` (here and in [_index.md](_index.md)) only once all pass.
