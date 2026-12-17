# Control panel: sections in the order of use

**Status:** Done

Implements `specs/examples/control_panel.md` ("The UI", "The controller"): the Robot tab as framed sections in the order of use, a narrow state table beside the camera, and mode switches that go back to what the bridge holds when their verb fails. The controller's verbs, the session and the Setup and Secrets tabs are left as they are.

## Scope

- `examples/control_panel/controller.py` — `Modes`, `modes_of(config)`, `ControlPanelController.modes()`
- `examples/control_panel/app.py` — `_robot_tab` laid out in sections, `PAGE_CSS`, `state_table` in two columns, `shown_modes` and the switches' `failure` step
- `tests/test_control_panel.py` — the state table's fields, `modes()` and `shown_modes`
- `specs/examples/control_panel.md`, `specs/_index.md` — the UI as built

## Steps

1. **The modes as a value.** `Modes` (frozen: `face_detection`, `tracking`, `focus`, `base_following`, `mirroring`, `approach`, `personal_space`, `presence`, `idle`, `wobbling`), `modes_of(config)` off a `ReachyMiniConfig`, `ControlPanelController.modes()` off the bridge's properties.
2. **The sections.** `_robot_tab` builds, under Start / Stop and the config accordion: "What the robot sees and hears" (camera and mic, faces / people / head tracking, state: columns of scale 3, 5, 3), "Motors", "Detection and tracking" (Detection, Tracking, Focus, Base following; then the three posture switches), "Idle motion" (Presence, Idle, Wobbling), "Speak and play" (the speech line; emotion and sound side by side), and a folded "Logs" accordion. Each section is a `gr.Column(variant="panel", elem_classes="section")`; `PAGE_CSS` goes to `launch(css=...)`. Each switch carries its help as `info`.
3. **The state table.** `state_table` gives one field a row: backend, motors, attention, posture, body yaw, voice, busy, mic.
4. **The switches' way back.** `_mode_values(modes)` orders a `Modes` as the `mode_controls` list; `shown_modes(model, session)` reads the running session's modes, else the shown config's; `bind(..., mode=True)` chains it on the event's `failure`, private to the API. `_control_values` takes its mode values from `modes_of(config)`.
5. **Tests.** The state table carries the motors and no mode row; `modes()` equals `modes_of` of the session's config at start and follows each switch's verb; `shown_modes` gives the saved config's modes with no session and the held idle mode after a refused `set_idle`.

## Verification

`uv run ruff check .`, `uv run ruff format src tests tests-e2e examples`, `uv run pyright`, `uv run pytest`. By hand: `uv run python -m examples.control_panel --config examples/configs/fake.json`, tick Tracking — the error toast shows and the switch goes back to off.
