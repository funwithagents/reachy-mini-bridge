# Face detection: a maximal distance

**Status:** Done

Implements `specs/vision/user_perception.md` ("The range") and the `face_detection.max_distance_m` field of `specs/core/config.md`: a face farther than the limit from the robot's camera is dropped before the tracks, so it is in no report and is nobody's user. It leaves the limit config-only (no verb) and the margin a module constant.

## Scope

- `src/reachy_mini_bridge/config.py` — `FaceDetectionSettings.max_distance_m`, parsed and validated (null or a positive finite number)
- `src/reachy_mini_bridge/face_detection.py` — `MAX_DISTANCE_EXIT_SHARE`; one face's report value built by `_reported` (shared by `report_from_pixels` and the range); `_in_range` sorting a frame's faces into kept / may open a track; `_FaceTracks.update(opens=...)` leaving a face that may not open a track without one (`unplaced`); `FaceDetection(max_distance_m=...)` applying both in `_poll`
- `src/reachy_mini_bridge/bridge.py` — the config's value handed to the loop
- `src/reachy_mini_bridge/setup.py` — the block's description names the range
- `tests/test_config.py`, `tests/test_face_detection.py`, `tests/test_bridge.py` — the tests below
- `tests-e2e/test_face_range.py` — the live test, in a bridge session of its own (the range is config-only); listed in `AGENTS.md` and `tests-e2e/conftest.py`
- `specs/vision/user_perception.md`, `specs/core/config.md`, `specs/_index.md` — the design
- `docs/reference/configuration.md`, `docs/guides/perception-and-tracking.md`, `examples/configs/full.json` — the field documented and listed

## Steps

1. Config: the field, its key accepted, its validation, its value in the built settings.
2. Tracks: `update` takes `opens`; an unmatched face whose `opens` is false gets no track and its index goes to `unplaced`; the returned ids skip it.
3. Loop: with a limit and a camera model, compute each pixel face's distance (`_reported`), drop those beyond the limit plus the margin, mark those within the limit as opening; after the tracks' update drop the unplaced faces; build the report from what is left.
4. Bridge: pass `cfg.face_detection.max_distance_m`.
5. Specs, docs, the full example config.

## Verification

- `tests/test_config.py`: the field parsed (a number, null), each bad value refused with the field named.
- `tests/test_face_detection.py`: on the tracks, a face that may not open a track opens none, continues one, and a stranger beside it gets nothing.
- `tests/test_bridge.py`: on the fake with a stub detector, a face beyond the limit is in neither report; a face in the margin that was never within the range neither; a face within it arrives; the user stays, seen, through a step back into the margin; beyond it they leave as `"left"`.
- `tests-e2e/test_face_range.py`, on a sim with a camera: a portrait beyond the limit is found by the shipped detector run on the feed's frame and is in neither report; moved within the limit it arrives; moved back it leaves as `"left"`.
- `uv run ruff check`, `uv run ruff format`, `uv run pyright`, `uv run pytest`.
