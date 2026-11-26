"""Every number the pet's behaviour depends on, in one place.

Speeds and posture limits stay inside the command ranges the official locomotion
policy was trained on (`locomotion.json -> command_ranges`):

    lin_vel_x / lin_vel_y   +/-0.8 m/s     ang_vel_z  +/-4.0 rad/s
    twist +/-0.52 rad   pitch +/-0.35 rad (+ is nose down)   roll +/-0.26 rad
    height 0.07 .. 0.15 m, standing 0.10647 m
"""

from __future__ import annotations

from dataclasses import dataclass, field

STAND_HEIGHT = 0.10647

#: Modes the bundle carries that the pet may enter. Claws are left out: their
#: grip is driven by the operator's trigger, which a pet has no use for.
GESTURES = ("gesture_hello", "gesture_bow", "gesture_paw", "gesture_salute")
DANCES = ("dance_crab", "dance_brazilian", "dance_maze", "dance_dream_wings")
TRICKS = GESTURES + DANCES + ("jump",)


@dataclass
class Limits:
    """Hard clamps applied to every Intent, whatever a behaviour asked for."""

    vx: float = 0.45
    vy: float = 0.35
    wz: float = 1.8
    twist: float = 0.45
    pitch: float = 0.30
    roll: float = 0.22
    height: tuple[float, float] = (0.075, 0.145)


@dataclass
class Needs:
    """How fast the inner state moves, per second."""

    energy_drain_walk: float = 0.0045
    energy_drain_idle: float = 0.0012
    energy_drain_trick: float = 0.012
    energy_recover_sleep: float = 0.025
    sleep_below: float = 0.22
    wake_above: float = 0.92
    boredom_rise: float = 0.012
    #: Above this the pet does a trick on its own.
    bored_above: float = 0.85


@dataclass
class Dock:
    """The charging dock. Simulation-only navigation: the brain is handed the
    robot's true pose (the real robot has no localisation, see README)."""

    #: Where the robot's centre should end up, in the room's frame.
    x: float = -2.45
    y: float = -2.00
    #: A point in open floor in front of the dock, reached first so the last
    #: stretch is a straight walk in.
    approach: tuple[float, float] = (-1.55, -2.00)
    #: Close enough to count as docked.
    radius: float = 0.25
    #: Within this of the dock the dToF guard stops steering away from it.
    final_s: float = 1.10
    #: Energy per second while docked (0.22 -> 0.92 in about 18 s).
    charge_rate: float = 0.04
    #: Blocked while heading for the dock: walk the open way for this long.
    detour_s: float = 1.8


@dataclass
class Llm:
    """DeepSeek as the decision-maker (`pet/llm.py`). Times are sim seconds."""

    model: str = "deepseek-flash"
    base_url: str = "https://api.deepseek.com"
    #: Never more than one request per this long...
    period_s: float = 1.0
    #: ...and with nothing new in view and no command running, one per this long.
    idle_period_s: float = 4.0
    #: Even mid-command, ask again after this long, so a long wander can be cut.
    max_quiet_s: float = 15.0
    #: Only objects covering at least this much of the frame are sent.
    min_area: float = 0.03
    #: Wall-clock seconds to wait for a reply.
    timeout_s: float = 6.0
    #: A reply to a state older than this is dropped as stale.
    stale_s: float = 4.0
    #: After a failed request, wait this long before the next.
    retry_s: float = 3.0
    #: No good reply for this long: the rule-based brain takes over until one comes.
    fallback_after_s: float = 12.0
    max_tokens: int = 200
    temperature: float = 1.0


@dataclass
class Avoidance:
    """The dToF reflex. Distances in metres from the robot's centre."""

    #: Half the width of the corridor checked ahead. The body is 0.43 m across.
    corridor_half_width: float = 0.27
    #: Free space ahead of the nose (m) below which walking forward slows...
    slow_below: float = 0.25
    #: ...and below which it stops. The robot brakes within 1-2 cm (measured in
    #: the sim at 0.2-0.35 m/s) and the brain runs at 10 Hz, so 5 cm is a gap,
    #: not a collision.
    stop_below: float = 0.05
    #: The slowest it creeps in on something, so it does get that close.
    creep: float = 0.06
    #: With a target engaged the robot may close further than `stop_below`.
    approach_stop: float = 0.04
    #: Body surface this close to something in any direction is contact: step
    #: straight away from it.
    touch_below: float = 0.025
    #: A turn faster than this near something sweeps a corner into it (the
    #: corners are 0.32 m from the centre): step clear first.
    sweep_wz: float = 0.5
    #: Free space beside / behind the body below which sideways / backward
    #: walking stops.
    side_stop: float = 0.04
    back_stop: float = 0.05
    #: Points this high above the floor count as an obstacle, no higher: the
    #: body is 0.18 m tall, so a table top at 0.45 m is something to walk under.
    min_height: float = 0.025
    max_height: float = 0.30
    #: Seconds a seen point is remembered. The dToF sees only +/-27 degrees,
    #: so without memory a table leg disappears the moment the robot turns.
    #: Measured at 4 s: a leg beside the robot was forgotten and rubbed for 40 s.
    memory_s: float = 12.0
    #: ...except that nothing within this of the robot is forgotten.
    keep_near: float = 0.6
    #: Commanded speed with no progress for this long -> stuck.
    stuck_after_s: float = 2.5
    turn_rate: float = 1.3


@dataclass
class Perception:
    """Detector post-processing."""

    min_conf: float = 0.45
    #: Frames a class must be seen in, of the last `confirm_window`, before the
    #: brain hears about it. One-frame flickers are not stimuli.
    #: With YOLO26 at ~12 fps, 4 of 6 is about half a second of stable detection.
    confirm_hits: int = 4
    confirm_window: int = 6
    lost_after_s: float = 1.2
    smoothing: float = 0.5
    #: A box this much covered by the robot's own pixels is the robot.
    self_overlap_reject: float = 0.30
    #: Classes the claws are known to be mistaken for. Rejected at a lower
    #: overlap, and only near the bottom of the frame where the claws are.
    self_lookalikes: tuple[str, ...] = ("umbrella", "kite", "scissors", "hair drier", "bird")
    self_lookalike_overlap: float = 0.08
    #: Box growth (area ratio per second) that reads as something rushing in.
    looming_rate: float = 3.0
    #: Only these can rush at the pet; a table "looming" is the pet moving.
    animate: tuple[str, ...] = ("person", "cat", "dog", "bird", "horse", "sports ball")
    #: Camera, for turning a box into a bearing. The onboard camera's fovy.
    fovy_deg: float = 95.7


@dataclass
class Reaction:
    """One way of reacting to a class, chosen at random by `weight`."""

    behaviour: str
    weight: float = 1.0
    #: Mode to perform at the end, where the behaviour has one.
    trick: str | None = None


def _default_reactions() -> dict[str, list[Reaction]]:
    r = Reaction
    return {
        "person": [
            r("greet", 3.0, "gesture_hello"),
            r("greet", 1.5, "gesture_salute"),
            r("greet", 1.0, "gesture_bow"),
            r("happy_wiggle", 1.5),
            r("shy", 0.7),
        ],
        "cat": [
            r("stalk", 2.0, "jump"),
            r("greet", 1.5, "gesture_paw"),
            r("inspect", 1.0),
            r("shy", 0.8),
        ],
        "dog": [
            r("shy", 2.0),
            r("greet", 1.0, "gesture_paw"),
            r("happy_wiggle", 1.0),
        ],
        "teddy bear": [r("greet", 2.0, "gesture_paw"), r("inspect", 1.0)],
        "sports ball": [r("stalk", 2.0, "jump"), r("inspect", 1.0)],
        "cup": [r("inspect", 2.0), r("ignore", 1.0)],
        "bottle": [r("inspect", 2.0), r("ignore", 1.0)],
        "potted plant": [r("inspect", 1.5), r("ignore", 1.0)],
        "chair": [r("ignore", 3.0), r("inspect", 0.5)],
        "couch": [r("ignore", 3.0)],
        "dining table": [r("ignore", 3.0)],
        "tv": [r("ignore", 3.0), r("notice", 0.5)],
        "book": [r("ignore", 3.0), r("inspect", 0.5)],
        "vase": [r("inspect", 1.0), r("ignore", 2.0)],
        # The table, seen from below, is also an "umbrella" more often than not.
        "umbrella": [r("ignore", 4.0), r("notice", 0.5)],
        # Anything else the detector finds: a little curiosity.
        "*": [r("inspect", 1.0), r("notice", 1.5), r("ignore", 2.0)],
    }


@dataclass
class PetConfig:
    limits: Limits = field(default_factory=Limits)
    needs: Needs = field(default_factory=Needs)
    avoid: Avoidance = field(default_factory=Avoidance)
    dock: Dock = field(default_factory=Dock)
    llm: Llm = field(default_factory=Llm)
    perception: Perception = field(default_factory=Perception)
    reactions: dict[str, list[Reaction]] = field(default_factory=_default_reactions)
    #: Seconds before the same class can set off a reaction again.
    class_cooldown_s: float = 25.0
    #: Seconds after any reaction before the next one.
    global_cooldown_s: float = 6.0
    #: A pet that jumps at everything is a nervous pet.
    startle_cooldown_s: float = 30.0
    #: Each reaction to a class this session makes the next one less likely
    #: by this factor, so a cat poster is exciting once and furniture later.
    habituation: float = 0.7
    #: A dance is cut short after this long (dance_crab alone is 235 s).
    dance_max_s: tuple[float, float] = (8.0, 16.0)
    #: Random seed; None for a different pet every run.
    seed: int | None = None
