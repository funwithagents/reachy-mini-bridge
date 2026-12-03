# People and identified

**Status:** In progress

Implements the vocabulary settled in `specs/vision/perception.md` ("The people present", "Tracks"), `specs/motion/head_tracking.md`, `specs/core/bridge.md`, `specs/core/observable.md`, `specs/core/tracing.md` and `specs/examples/control_panel.md`: the confirmed tracks in front of the robot are **people** — someone present, with a track id that lasts while they are perceived, not someone known — and the report field naming the people whose track gained a key is **`identified`**. The word **user** stays free for a later concept, an identity that persists across visits; nothing models it yet. A breaking rename with no compatibility aliases. Leaves `track_id`, `identity` and the prose about the recogniser itself as they are, and every "user" that means someone using the software (MuJoCo's user scene, a bridge user, a first-time user) untouched.

| Before | After |
|---|---|
| `bridge.users` | `bridge.people` |
| `UsersReport` (`users`, …, `recognised`) | `PeopleReport` (`people`, …, `identified`) |
| `User` | `Person` |
| `UserDeparture` | `PersonDeparture` |
| `USER_CONFIRM_OBSERVATIONS`, `USER_CONFIRM_S` | `PERSON_CONFIRM_OBSERVATIONS`, `PERSON_CONFIRM_S` |
| `specs/vision/user_perception.md` ("User perception") | `specs/vision/perception.md` ("Perception") |

## Scope

- `src/reachy_mini_bridge/face_detection.py` — the classes, constants, field names, internals (`_users`, `_observe_users`, `_users_active`, `users_report`) and docstrings
- `src/reachy_mini_bridge/bridge.py` — `bridge.people`, the observable it holds, the pin check and its error message (`no person 7 is present: pin a track_id from bridge.people`)
- `src/reachy_mini_bridge/head_tracking.py` — the tracker's `observe(report, people)` and its choice among `Person`s
- `src/reachy_mini_bridge/__init__.py` — the exports
- `src/reachy_mini_bridge/config.py`, `tracing.py`, `testing/gaze.py`, `testing/sim_scene.py`, `sim_displays.py` — comments and docstrings naming a person present
- `examples/control_panel/app.py`, `controller.py` — the panel's people view and its `identified` readout
- `tests/` (`test_bridge.py`, `test_face_detection.py`, `test_head_tracking.py`, `test_control_panel.py`, `test_daemon.py`, `test_tracing.py`) and `tests-e2e/` (`test_perception.py`, `test_head_tracking.py`, `test_custom_faces.py`, `test_face_range.py`) — the new names
- `specs/` — the perception spec renamed, the specs above in the new words, `_index.md`, `_overview.md`, every link to the renamed spec
- `docs/`, `README.md`, `AGENTS.md` — the new names and the project map's perception row

## Steps

1. Rename `specs/vision/user_perception.md` to `specs/vision/perception.md` and update every link to it; specs naming the API go `Updated`.
2. Rename the public names and the internals in `src/`, then the tests and the examples.
3. Reword the prose: "the users present" → "the people present", "a user" → "a person", `recognised` → `identified` where it names the field.
4. Sweep the remaining `user` matches by hand, keeping those that mean someone using the software.

## Verification

`uv run ruff check .`, `uv run ruff format src tests tests-e2e examples`, `uv run pyright`, `uv run pytest`; the live tier on the viewer sim (`REACHY_MINI_E2E_SIM_VIEWER=1 uv run pytest tests-e2e -rs`), where the perception and tracking tests run. `git grep -w -i -E 'users?|recognised'` outside `plans/` returns only the meanings kept on purpose.
