"""The Gradio layer of the control panel (specs/examples/control_panel.md "The UI").

`build_page(model, session)` is the page: the Robot tab, wiring components to
`ControlPanelController` calls and adding nothing the controller cannot do, then
app-setup's Setup and Secrets panels over the bridge's setup contract. `main(argv)` is
the `python -m examples.control_panel` entry: the app's folder (or a config file run as it
is) in, a web server out, the session started at launch unless the launch choice says
otherwise.

    uv run python -m examples.control_panel [--folder DIR | --config FILE] [--env PATH]
        [--host ADDRESS] [--port N] [--start | --no-start]
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import math
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import gradio as gr
import numpy as np
import numpy.typing as npt
from app_setup.app import App, AppModel, Section
from app_setup.autostart import add_start_arguments, starts_at_launch
from app_setup.config_file import ConfigFileError
from app_setup.launch import add_config_arguments, open_source
from app_setup.ui import secrets_panel, setup_panel, unsaved_notice

import reachy_mini_bridge.setup
from examples.control_panel.controller import (
    ControlPanelController,
    FaceView,
    Modes,
    PanelState,
    PeopleView,
    draw_faces,
    modes_of,
)
from examples.control_panel.session import SECTION, RobotSession
from reachy_mini_bridge import BridgeError, ReachyMiniConfig
from reachy_mini_bridge.config import IDLE_MODES

log = logging.getLogger(__name__)

# The app's default config, which app-setup writes into an empty folder: the repo's
# full example config (every field, the sim viewer with the webcam, a Phonon voice), as
# the panel used before. The app is bare: its folder's config.json, a --config file and
# this default are the bridge's config document itself, with no section around it. On a
# fresh install the Setup tab shows what it needs (the sim extra, the voice's extra and
# model, the datasets).
DEFAULT_CONFIG_FILE = Path(__file__).parents[1] / "configs" / "full.json"
DEFAULT_CONFIG = json.loads(DEFAULT_CONFIG_FILE.read_text(encoding="utf-8"))

APP = App(
    name="reachy-mini-bridge-control-panel",
    title="Reachy Mini control panel",
    host="reachy-mini-bridge",
    sections=(Section(SECTION, reachy_mini_bridge.setup, title="Reachy Mini"),),
    default_config=DEFAULT_CONFIG,
    autostart=True,
    bare=True,
)

# Each section in a frame of its own, so the page reads as a few blocks, not a list.
PAGE_CSS = """
.section {
    border: 1px solid var(--border-color-primary);
    border-radius: var(--radius-lg);
    padding: var(--spacing-xl);
}
"""

REFRESH_S = 0.5
# The camera has its own, faster timer so the face markers follow a moving face.
CAMERA_REFRESH_S = 0.2
# Show the camera as a mirror (like a selfie view): someone stepping to their right moves
# right on screen. Display only — the faces line keeps the bridge's image coordinates.
MIRROR_CAMERA = True
LOG_LINES = 50
MOTOR_STATES = ("enabled", "disabled", "gravity_compensation")

# The log is a plain list of lines, newest first, trimmed to LOG_LINES.
Log = list[str]


def log_line(log: Log, message: str) -> None:
    log.insert(0, f"{time.strftime('%H:%M:%S')}  {message}")
    del log[LOG_LINES:]


def state_table(state: PanelState) -> str:
    """The snapshot as a two-column Markdown table, one field a row. Narrow, so it fits
    beside the camera; the modes are the switches themselves."""
    rows = [
        ("backend", state.backend),
        ("motors", state.motors),
        ("attention", state.attention or "—"),
        ("posture", _posture(state.posture)),
        ("body yaw", f"{state.body_yaw_deg:+.0f}°"),
        ("voice", state.voice),
        ("busy", ", ".join(state.busy) or "—"),
        ("mic", f"{state.mic_sample_rate} Hz" if state.mic_sample_rate else "—"),
    ]
    lines = ["| | |", "|---|---|"]
    lines += [f"| **{name}** | {value} |" for name, value in rows]
    return "\n".join(lines)


def _posture(posture: tuple[float, float, bool] | None) -> str:
    """The head's posture toward the followed face: its mirrored roll, its lean
    (+ toward the person, - back), and whether that person is in the personal space."""
    if posture is None:
        return "—"
    roll_deg, offset_mm, inside = posture
    text = f"roll {roll_deg:+.0f}°, lean {offset_mm:+.0f} mm"
    return f"{text}, in personal space" if inside else text


def faces_markdown(view: FaceView, rate: float | None) -> str:
    """The Faces heading, with their update rate in it, over the faces in view as a
    table, one row per face: its track id (``●`` on the one the head follows), position,
    size and, when known, roll in degrees and distance."""
    heading = "### Faces" if rate is None else f"### Faces ({rate:.1f} updates/s)"
    if not view.active:
        return f"{heading}\n\n— (no detector is looking)"
    if not view.positions:
        return f"{heading}\n\nnobody in view"
    lines = [
        heading,
        "",
        "| face | position | size | roll | distance |",
        "|---|---|---|---|---|",
    ]
    for i, (x, y) in enumerate(view.positions):
        track = f"**#{view.track_ids[i]}**" if i < len(view.track_ids) else "—"
        mark = " ●" if i == view.target else ""
        size = f"{view.sizes[i]:.2f}" if i < len(view.sizes) else "—"
        roll = view.rolls[i] if i < len(view.rolls) else None
        tilt = "—" if roll is None else f"{math.degrees(roll):+.0f}°"
        distance = view.distances[i] if i < len(view.distances) else None
        away = "—" if distance is None else f"{distance:.2f} m"
        lines.append(
            f"| {track}{mark} | ({x:+.2f}, {y:+.2f}) | {size} | {tilt} | {away} |"
        )
    return "\n".join(lines)


def _yes(flag: bool) -> str:
    return "yes" if flag else "**no**"


def people_markdown(view: PeopleView) -> str:
    """The people present as a table: one row per person, ``●`` on the one the head
    follows, ``📌`` on the pinned one."""
    if not view.active:
        return "— (no detector is looking)"
    if not view.people:
        return "nobody present"
    lines = [
        "| person | seen | in view | missing | position | size | distance | identity |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for person in view.people:
        face = person.face
        mark = " ●" if person.track_id == view.track_id else ""
        pin = " 📌" if person.track_id == view.pinned_track_id else ""
        distance = "—" if face.distance_m is None else f"{face.distance_m:.2f} m"
        missing = f"{person.missing_s:.1f} s" if person.missing_s else "—"
        lines.append(
            f"| **#{person.track_id}**{mark}{pin} | {_yes(person.seen)}"
            f" | {_yes(person.in_view)} | {missing} | ({face.x:+.2f}, {face.y:+.2f})"
            f" | {face.size:.2f} | {distance} | {person.identity or '—'} |"
        )
    return "\n".join(lines)


def head_tracking_markdown(view: PeopleView) -> str:
    """The Head tracking heading, with whom the head follows in it: ``#4`` (pinned or not), nobody while
    watching (with the pin a lost pinned person leaves), or tracking off; focus when on.
    The followed person's state is their row in the people table."""
    if not view.tracking:
        return "### Head tracking: off"
    focus = " · focus" if view.focus else ""
    if view.track_id is None:
        lost = (
            ""
            if view.pinned_track_id is None
            else f", pinned #{view.pinned_track_id} lost"
        )
        return f"### Head tracking: following nobody (watching{lost}){focus}"
    pinned = " · pinned" if view.pinned_track_id == view.track_id else ""
    return f"### Head tracking: following #{view.track_id}{pinned}{focus}"


def refresh_people(controller: ControlPanelController) -> tuple[str, str, str]:
    """One tick of the people view: the people table, the head tracking, the tracking events."""
    view = controller.people_view()
    return (
        people_markdown(view),
        head_tracking_markdown(view),
        "\n".join(controller.tracking_events()),
    )


def refresh(controller: ControlPanelController, log: Log) -> tuple[str, float, str]:
    """One state tick: the state table, the mic level, the log."""
    state = controller.snapshot()
    return state_table(state), round(state.mic_level, 3), "\n".join(log)


def refresh_camera(
    controller: ControlPanelController, log: Log
) -> tuple[npt.NDArray[np.uint8] | None, str]:
    """One camera tick: the frame with a marker on each reported face (mirrored when
    ``MIRROR_CAMERA``), and the faces table."""
    view = controller.face_view()  # one report: markers, tilts and the target agree
    text = faces_markdown(view, controller.face_rate)
    try:
        frame = controller.camera_frame_rgb()
    except BridgeError as exc:
        log_line(log, f"camera: error: {exc}")
        return None, text
    if frame is None:
        return None, text
    labels = [f"#{track_id}" for track_id in view.track_ids]
    marked = draw_faces(
        frame,
        view.positions,
        view.rolls,
        view.target,
        labels=labels,
        mirror=MIRROR_CAMERA,
    )
    return marked, text


def session_buttons(session: RobotSession) -> tuple[dict[str, Any], dict[str, Any]]:
    """Start and Stop, greyed by the session's status: Start only while it is stopped,
    Stop only while it runs."""
    status = session.status
    return (
        gr.update(interactive=status == "stopped"),
        gr.update(interactive=status == "running"),
    )


def session_markdown(session: RobotSession) -> str:
    """The session line: starting or stopping, the backend running, or why the last
    Start started nothing."""
    if session.status == "starting":
        return "**Session:** starting…"
    if session.status == "stopping":
        return "**Session:** stopping…"
    controller = session.controller
    if controller is not None and controller.running:
        return (
            f"**Session:** running on the `{controller.bridge.config.backend}` backend"
        )
    if session.reasons:
        return "**Session:** not started:\n\n" + "\n".join(
            f"- {reason}" for reason in session.reasons
        )
    return "**Session:** none — press Start"


def _shown_config(model: AppModel, session: RobotSession) -> ReachyMiniConfig:
    """The config the controls start from: the session's, else the saved one, else the
    defaults (a saved config the bridge refuses)."""
    controller = session.controller
    if controller is not None:
        return controller.bridge.config
    try:
        section = model.used_config(model.saved_config()).get(SECTION, {})
        return ReachyMiniConfig.from_dict(section, base_dir=model.path)
    except (ValueError, KeyError):
        return ReachyMiniConfig()


def _mode_values(modes: Modes) -> list[Any]:
    """The mode switches' values (the order of `_robot_tab`'s `mode_controls`)."""
    return [
        modes.face_detection,
        modes.tracking,
        modes.focus,
        modes.base_following,
        modes.mirroring,
        modes.approach,
        modes.personal_space,
        modes.presence,
        modes.idle,
        modes.wobbling,
    ]


def shown_modes(model: AppModel, session: RobotSession) -> list[Any]:
    """What the mode switches go back to when a verb fails: the modes the running
    session holds, else the ones of the config the controls start from."""
    controller = session.controller
    if controller is not None and controller.running:
        return _mode_values(controller.modes())
    return _mode_values(modes_of(_shown_config(model, session)))


def _control_values(
    config: ReachyMiniConfig, controller: ControlPanelController | None
) -> list[Any]:
    """The controls' values for a config (the order of `_robot_tab`'s `controls`): the
    config as JSON, the emotions, the modes, the motor state read."""
    emotions = controller.emotions if controller is not None else []
    motors: str | None = None
    if controller is not None:
        try:
            motors = controller.get_motors_state()
        except BridgeError:
            motors = None
    return [
        dataclasses.asdict(config),
        gr.update(choices=emotions, value=emotions[0] if emotions else None),
        *_mode_values(modes_of(config)),
        motors,
    ]


def _section() -> gr.Column:
    """One framed section of the Robot tab (`PAGE_CSS` draws the frame)."""
    return gr.Column(variant="panel", elem_classes="section")


def _robot_tab(model: AppModel, session: RobotSession) -> gr.Markdown:
    """Start / Stop and the session line, then the panel over the running session."""
    log_lines: Log = []
    config = _shown_config(model, session)
    (
        detection_on,
        tracking_on,
        focus_on,
        following_on,
        mirroring_on,
        approach_on,
        personal_on,
        presence_on,
        idle_mode,
        wobbling_on,
    ) = _mode_values(modes_of(config))
    motors_now = _control_values(config, session.controller)[-1]
    emotions = session.controller.emotions if session.controller is not None else []

    def guarded(verb: str, name: str) -> Callable[..., None]:
        """A controller call from a handler, on the running session: outcomes to the
        log, errors (no session included) to a toast."""

        def run(*args: Any) -> None:
            try:
                result = getattr(session.require(), name)(*args)
            except (BridgeError, ValueError, FileNotFoundError) as exc:
                log_line(log_lines, f"{verb}: error: {exc}")
                raise gr.Error(str(exc), title=verb, print_exception=False) from exc
            if result is True:
                log_line(log_lines, f"{verb}: done")
            elif result is False:
                log_line(log_lines, f"{verb}: stopped")
            elif isinstance(result, int):
                log_line(log_lines, f"{verb}: stopped {result}")
            else:
                log_line(log_lines, f"{verb}: ok")

        return run

    with gr.Row(equal_height=True):
        start = gr.Button(
            "Start",
            variant="primary",
            scale=0,
            interactive=session.status == "stopped",
        )
        stop = gr.Button(
            "Stop", variant="stop", scale=0, interactive=session.status == "running"
        )
        session_md = gr.Markdown(session_markdown(session))
    # Start runs the saved config: say so while the Setup tab holds unsaved edits.
    notice = gr.Markdown()
    with gr.Accordion("Config (read-only)", open=False):
        config_json = gr.JSON(value=dataclasses.asdict(config))

    # The sections in the order of use, each in a frame of its own: first what the robot
    # sees and hears and its state, to watch; then the motors, which nothing moves
    # without; then the modes, tracking apart from the idle motion; then what to make
    # it do; the logs last, folded.
    with _section():
        gr.Markdown("## What the robot sees and hears")
        with gr.Row():
            with gr.Column(scale=3):
                camera = gr.Image(show_label=False, interactive=False, height=240)
                mic_level = gr.Slider(
                    0, 1, value=0, step=0.001, label="Mic level", interactive=False
                )
            with gr.Column(scale=5):
                faces_md = gr.Markdown("### Faces")
                gr.Markdown("### People")
                people_md = gr.Markdown()
                head_md = gr.Markdown("### Head tracking")
            with gr.Column(scale=3):
                gr.Markdown("### State")
                state_md = gr.Markdown()

    with _section():
        gr.Markdown("## Motors")
        with gr.Row(equal_height=True):
            motors_radio = gr.Radio(
                list(MOTOR_STATES), value=motors_now, label="Torque", scale=4
            )
            apply_motors = gr.Button("Apply", scale=1)

    with _section():
        gr.Markdown("## Detection and tracking")
        with gr.Row(equal_height=True):
            detection = gr.Checkbox(
                detection_on, label="Detection", info="The detector looks for faces."
            )
            tracking = gr.Checkbox(
                tracking_on, label="Tracking", info="The head follows a person."
            )
            focus = gr.Checkbox(
                focus_on,
                label="Focus",
                info="While tracking, the head is held on the face, no idle motion.",
            )
            following = gr.Checkbox(
                following_on,
                label="Base following",
                info="The base turns toward the person, and stays after they leave.",
            )
        gr.Markdown("### Posture toward the person the head follows")
        with gr.Row(equal_height=True):
            mirroring = gr.Checkbox(
                mirroring_on, label="Mirroring", info="Their head roll, mirrored."
            )
            approach = gr.Checkbox(
                approach_on, label="Approach", info="A lean toward them."
            )
            personal = gr.Checkbox(
                personal_on,
                label="Personal space",
                info="A step back from someone too close.",
            )

    with _section():
        gr.Markdown("## Idle motion")
        with gr.Row(equal_height=True):
            presence = gr.Checkbox(
                presence_on,
                label="Presence",
                info="The idle move fills every moment between two verbs.",
            )
            idle = gr.Dropdown(
                list(IDLE_MODES),
                value=idle_mode,
                label="Idle",
                info="The idle move presence plays.",
            )
            wobbling = gr.Checkbox(
                wobbling_on,
                label="Wobbling",
                info="The head sways with every sound the robot plays.",
            )

    with _section():
        gr.Markdown("## Speak and play")
        with gr.Row(equal_height=True):
            text = gr.Textbox(label="Text", value="Hello, I am Reachy Mini.", scale=4)
            say = gr.Button("Say", scale=1)
            stop_say = gr.Button("Stop", variant="stop", scale=1)
        with gr.Row():
            with gr.Column():
                emotion = gr.Dropdown(
                    emotions, value=emotions[0] if emotions else None, label="Emotion"
                )
                with gr.Row():
                    play_emotion = gr.Button("Play")
                    stop_emotion = gr.Button("Stop", variant="stop")
            with gr.Column():
                sound_file = gr.Textbox(label="Sound file (path)")
                with gr.Row():
                    play_sound = gr.Button("Play sound")
                    stop_sound = gr.Button("Stop sound", variant="stop")

    # The verbs' outcomes in one tab, how the ids went in the other.
    with gr.Accordion("Logs", open=False), gr.Tabs():
        with gr.Tab("Log"):
            log_box = gr.Textbox(show_label=False, lines=12, interactive=False)
        with gr.Tab("Tracking events"):
            events_box = gr.Textbox(show_label=False, lines=12, interactive=False)

    # The mode switches, in `_mode_values`' order.
    mode_controls = [
        detection,
        tracking,
        focus,
        following,
        mirroring,
        approach,
        personal,
        presence,
        idle,
        wobbling,
    ]
    controls = [config_json, emotion, *mode_controls, motors_radio]

    def on_start() -> list[Any]:
        reasons = session.start(model)
        controller = session.controller
        line = [session_markdown(session), *session_buttons(session)]
        if reasons or controller is None:
            log_line(log_lines, "start: not started")
            return [*line, *[gr.update() for _ in controls]]
        log_line(log_lines, "start: running")
        return [*line, *_control_values(controller.bridge.config, controller)]

    def on_stop() -> list[Any]:
        if session.stop():
            log_line(log_lines, "stop: done")
        return [session_markdown(session), *session_buttons(session)]

    def pressed(starting: bool) -> list[Any]:
        """Both buttons greyed at once, before the Start or Stop runs."""
        verb = "starting" if starting else "stopping"
        return [
            f"**Session:** {verb}…",
            gr.update(interactive=False),
            gr.update(interactive=False),
        ]

    line = [session_md, start, stop]
    start.click(lambda: pressed(True), outputs=line, queue=False).then(
        on_start, outputs=[*line, *controls], api_name="start"
    )
    stop.click(lambda: pressed(False), outputs=line, queue=False).then(
        on_stop, outputs=line, api_name="stop"
    )

    timer = gr.Timer(REFRESH_S)
    timer.tick(
        lambda: (
            session_markdown(session),
            *session_buttons(session),
            *refresh_session(session, log_lines),
        ),
        outputs=[*line, state_md, mic_level, log_box],
        show_progress="hidden",
        api_name="refresh",
    )
    camera_timer = gr.Timer(CAMERA_REFRESH_S)
    camera_timer.tick(
        lambda: refresh_session_camera(session, log_lines),
        outputs=[camera, faces_md],
        show_progress="hidden",
        api_name="refresh_camera",
    )
    camera_timer.tick(
        lambda: refresh_session_people(session),
        outputs=[people_md, head_md, events_box],
        show_progress="hidden",
        api_name="refresh_people",
    )

    def bind(
        event: Callable[..., Any],
        verb: str,
        name: str,
        inputs: Any = None,
        *,
        mode: bool = False,
    ) -> None:
        """A component's event on a controller call. A mode switch whose verb fails
        goes back to what the bridge holds, so the switches never show a mode the
        robot is not in."""
        done = event(guarded(verb, name), inputs=inputs, api_name=verb)
        if mode:
            done.failure(
                lambda: shown_modes(model, session),
                outputs=mode_controls,
                show_progress="hidden",
                api_visibility="private",
            )

    bind(apply_motors.click, "set_motors_state", "set_motors_state", motors_radio)
    bind(play_emotion.click, "play_emotion", "play_emotion", emotion)
    bind(stop_emotion.click, "stop_emotion", "stop_emotion")
    bind(say.click, "say", "say", text)
    bind(stop_say.click, "stop_saying", "stop_saying")
    bind(play_sound.click, "play_sound", "play_sound", sound_file)
    bind(stop_sound.click, "stop_sound", "stop_sound")
    for box in (tracking, focus):
        bind(
            box.input,
            "set_head_tracking",
            "set_head_tracking",
            [tracking, focus],
            mode=True,
        )
    for box in (mirroring, approach, personal):
        bind(
            box.input,
            "set_posture",
            "set_posture",
            [mirroring, approach, personal],
            mode=True,
        )
    bind(
        following.input,
        "set_base_following",
        "set_base_following",
        following,
        mode=True,
    )
    bind(wobbling.input, "set_wobbling", "set_wobbling", wobbling, mode=True)
    bind(presence.input, "set_presence", "set_presence", presence, mode=True)
    bind(idle.input, "set_idle", "set_idle", idle, mode=True)
    bind(
        detection.input,
        "set_face_detection",
        "set_face_detection",
        detection,
        mode=True,
    )
    return notice


NO_SESSION = "— (no session)"


def refresh_session(session: RobotSession, log: Log) -> tuple[str, float, str]:
    """One state tick over the session: `refresh`, or the empty state with none."""
    controller = session.controller
    if controller is None or not controller.running:
        return NO_SESSION, 0.0, "\n".join(log)
    return refresh(controller, log)


def refresh_session_camera(
    session: RobotSession, log: Log
) -> tuple[npt.NDArray[np.uint8] | None, str]:
    """One camera tick over the session: `refresh_camera`, or nothing with none."""
    controller = session.controller
    if controller is None or not controller.running:
        return None, f"### Faces\n\n{NO_SESSION}"
    return refresh_camera(controller, log)


def refresh_session_people(session: RobotSession) -> tuple[str, str, str]:
    """One tick of the people view over the session: `refresh_people`, or nothing with none."""
    controller = session.controller
    if controller is None or not controller.running:
        return NO_SESSION, "### Head tracking", ""
    return refresh_people(controller)


def build_page(
    model: AppModel, session: RobotSession, *, started_at_launch: bool = False
) -> gr.Blocks:
    """The panel's page: its Robot tab, then app-setup's Setup and Secrets panels. It
    opens on Robot when the session started at launch, else on Setup."""
    with gr.Blocks(title=model.title) as page:
        gr.Markdown(f"# {model.title}")
        with gr.Tabs(selected="robot" if started_at_launch else "setup"):
            with gr.Tab("Robot", id="robot"):
                notice = _robot_tab(model, session)
            with gr.Tab("Setup", id="setup"):
                setup = setup_panel(model)
            with gr.Tab("Secrets", id="secrets"):
                secrets_panel(model, setup.draft)
        for changed in (setup.draft.change, setup.saved.change):
            changed(
                lambda draft: unsaved_notice(model, draft),
                inputs=[setup.draft],
                outputs=[notice],
                show_progress="hidden",
            )
    return page


@dataclasses.dataclass
class Launch:
    """What one launch opened: the options, the model over the folder or the file, the
    session (running when it started at launch) and whether it was asked to start."""

    options: argparse.Namespace
    model: AppModel
    session: RobotSession
    started_at_launch: bool


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m examples.control_panel",
        description="A Gradio control panel over ReachyMiniBridge: the robot set up in "
        "the page, every verb a button, the robot's state on screen.",
    )
    add_config_arguments(parser, APP)
    parser.add_argument("--host", default="127.0.0.1", help="web server address")
    parser.add_argument("--port", type=int, default=7860, help="web server port")
    add_start_arguments(parser)
    return parser


def open_panel(argv: Sequence[str] | None = None) -> Launch:
    """The launch the command line asks for, short of the web server: the folder or the
    file opened (its .env loaded), the session started when it starts at launch. A
    missing or unreadable --config file stops here, with the reason (`SystemExit`)."""
    parser = _parser()
    options = parser.parse_args(argv)
    try:
        source = open_source(options, APP)
    except ConfigFileError as exc:
        parser.error(str(exc))
    session = RobotSession()
    # Building the model makes the source ready and loads its .env; the session locks
    # the config while it runs.
    model = AppModel(APP, source, locked=session.locked)
    log.info("config: %s", model.source.config_path)
    at_launch = starts_at_launch(model, options.start)
    if at_launch:
        for reason in session.start(model):
            log.warning("the session did not start at launch: %s", reason)
    return Launch(options, model, session, at_launch)


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    launch = open_panel(argv)
    try:
        build_page(
            launch.model, launch.session, started_at_launch=launch.started_at_launch
        ).launch(
            server_name=launch.options.host,
            server_port=launch.options.port,
            css=PAGE_CSS,
        )
    finally:
        launch.session.stop()
