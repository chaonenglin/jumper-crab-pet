"""The pet's mind: needs, a mood, and one behaviour at a time.

Called a few times a second with an `Observation`; returns an `Intent` -- a
velocity, a body posture and optionally a trick (one of the bundle's gestures,
dances or the jump). Nothing here knows about MuJoCo, YOLO or the FSM.

## How a behaviour is chosen

    1. safety        fallen / tilted -> wait it out; stuck -> back off and turn
    2. startle       something looming fast in the frame
    3. performing    a trick is running -> wait (and cut long dances short)
    4. engaged       a reaction already in progress keeps going
    5. stimulus      a newly confirmed class -> pick a reaction, weighted,
                     habituated, with cooldowns
    6. needs         tired -> sleep; bored -> a trick of its own
    7. wander        random walk: strolls, crab-steps, pauses to look around

and the dToF guard bends whatever came out of that so it does not walk into
things.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

from . import zh
from .avoid import Clearance, guard
from .config import DANCES, GESTURES, STAND_HEIGHT, PetConfig, Reaction
from .perception import Track


@dataclass
class Intent:
    vx: float = 0.0
    vy: float = 0.0
    wz: float = 0.0
    twist: float = 0.0
    pitch: float = 0.0  # + nose down
    roll: float = 0.0   # + left side up
    height: float = STAND_HEIGHT
    #: Ask the controller for this mode. Sent once; the host presses its key.
    trick: str | None = None
    #: Ask the controller to leave the current dance early.
    stop_trick: bool = False


@dataclass
class Observation:
    t: float
    tracks: list[Track] = field(default_factory=list)
    clearance: Clearance = field(default_factory=Clearance)
    #: The controller's current mode ('locomotion', 'gesture_hello', 'safe', ...).
    mode: str = "locomotion"
    #: Measured forward speed and yaw rate, body frame.
    speed: float = 0.0
    yaw_rate: float = 0.0
    tilt: float = 0.0  # radians from upright
    #: True pose in the room, for walking to the dock. Simulation only: the
    #: real robot has no localisation.
    robot_xy: tuple[float, float] = (0.0, 0.0)
    yaw: float = 0.0


def _wave(t: float, period: float, phase: float = 0.0) -> float:
    return math.sin(2 * math.pi * t / period + phase)


class Behaviour:
    """One thing the pet is doing. `step` returns None when it is finished."""

    name = "behaviour"
    #: Shown in the status line.
    mood = ""

    def __init__(self, brain: "Brain", t: float, **kw) -> None:
        self.brain, self.t0 = brain, t
        self.rng = brain.rng
        self.kw = kw

    def age(self, t: float) -> float:
        return t - self.t0

    def step(self, obs: Observation) -> Intent | None:
        raise NotImplementedError

    def target(self, obs: Observation) -> Track | None:
        cls = self.kw.get("cls")
        return next((tr for tr in obs.tracks if tr.cls == cls), None)


# ── Background behaviours ────────────────────────────────────────────────────


class Wander(Behaviour):
    """Random walk in segments: stroll, crab-step, turn, stop and look about."""

    name, mood = "wander", "curious"

    def __init__(self, brain, t, **kw):
        super().__init__(brain, t, **kw)
        self._seg_end = t
        self._seg = None

    def _new_segment(self, t: float) -> None:
        r = self.rng
        kind = r.choices(
            ["stroll", "crab", "turn", "look", "pause"], weights=[5, 2, 2, 2, 1]
        )[0]
        if kind == "stroll":
            self._seg = (kind, dict(vx=r.uniform(0.18, 0.35), wz=r.uniform(-0.35, 0.35)))
            dur = r.uniform(3, 7)
        elif kind == "crab":  # it is a crab
            self._seg = (kind, dict(vy=r.choice([-1, 1]) * r.uniform(0.15, 0.28),
                                    vx=r.uniform(-0.05, 0.08)))
            dur = r.uniform(2, 4)
        elif kind == "turn":
            self._seg = (kind, dict(wz=r.choice([-1, 1]) * r.uniform(0.6, 1.4)))
            dur = r.uniform(1, 2.5)
        elif kind == "look":
            self._seg = (kind, dict(period=r.uniform(2.5, 4.0), side=r.choice([-1, 1])))
            dur = r.uniform(3, 5)
        else:
            self._seg = (kind, {})
            dur = r.uniform(1.5, 3)
        self._seg_t0, self._seg_end = t, t + dur

    def step(self, obs):
        t = obs.t
        # Asked for by DeepSeek for a set time: done when it is up.
        if getattr(self, "_llm_until", None) is not None and t >= self._llm_until:
            return None
        if t >= self._seg_end:
            self._new_segment(t)
        kind, p = self._seg
        i = Intent()
        if kind in ("stroll", "crab", "turn"):
            i.vx, i.vy, i.wz = p.get("vx", 0.0), p.get("vy", 0.0), p.get("wz", 0.0)
            # A gentle bob while walking reads as alive rather than as a cart.
            i.pitch = 0.04 * _wave(t, 1.6)
        elif kind == "look":
            # Look around: twist the body side to side, nose up a little.
            i.twist = p["side"] * 0.35 * _wave(t - self._seg_t0, p["period"])
            i.pitch = -0.10 + 0.06 * _wave(t, p["period"] * 0.7)
        else:
            i.height = STAND_HEIGHT + 0.004 * _wave(t, 3.0)
        # Walls: wander turns away on its own before the guard has to step in.
        cl = obs.clearance
        if kind == "stroll" and cl.front < 0.15:
            i.wz = 0.9 * cl.open_side()
        return i


def _wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


#: Lying down: the lowest the policy was trained to hold, nose a little down.
REST_HEIGHT, REST_PITCH = 0.078, 0.10


class Charging(Behaviour):
    """Tired: walk to the dock, lie down on it and stay still until charged.

    Navigation is the simplest that works in this room, and needs the true pose
    (`Observation.robot_xy` / `yaw`) -- simulation only. Head for a point in open
    floor in front of the dock, then walk straight in; turn on the spot when the
    heading is off; when the guard blocks the way, walk the open way for a moment
    and head for the dock again. Once docked the intent is a constant pose, so
    nothing moves while energy comes back.
    """

    name, mood = "charging", "tired"

    def __init__(self, brain, t, **kw):
        super().__init__(brain, t, **kw)
        dock = brain.cfg.dock
        # Skip the approach point when already on the dock's side of it.
        self.leg = 1 if self._dist(kw.get("robot_xy", (0, 0)), (dock.x, dock.y)) < 1.0 else 0
        self.docked_at: float | None = None
        self._detour_until = -1.0
        self._detour_side = 1

    @staticmethod
    def _dist(a, b) -> float:
        return math.hypot(a[0] - b[0], a[1] - b[1])

    @property
    def docked(self) -> bool:
        return self.docked_at is not None

    def near_dock(self, obs: Observation) -> bool:
        d = self.brain.cfg.dock
        return self._dist(obs.robot_xy, (d.x, d.y)) < d.final_s

    def blocked(self, side: int, t: float) -> None:
        """The guard stopped the walk: detour the open way for a moment."""
        if t >= self._detour_until:
            self._detour_until = t + self.brain.cfg.dock.detour_s
            self._detour_side = side

    def step(self, obs):
        cfg = self.brain.cfg
        if self.brain.energy >= cfg.needs.wake_above:
            return None
        if self.docked:
            return Intent(height=REST_HEIGHT, pitch=REST_PITCH)

        dock = cfg.dock
        goal = dock.approach if self.leg == 0 else (dock.x, dock.y)
        dist = self._dist(obs.robot_xy, goal)
        if self.leg == 0 and dist < 0.25:
            self.leg, goal = 1, (dock.x, dock.y)
            dist = self._dist(obs.robot_xy, goal)
        if self.leg == 1 and dist < dock.radius:
            self.docked_at = obs.t
            self.brain.log.append((obs.t, "到充电桩了，趴下充电"))
            return Intent(height=REST_HEIGHT, pitch=REST_PITCH)

        i = Intent()
        if obs.t < self._detour_until:
            # Walk the open way, curving back toward the goal.
            i.vx, i.wz = 0.18, 0.9 * self._detour_side
            return i
        err = _wrap(math.atan2(goal[1] - obs.robot_xy[1], goal[0] - obs.robot_xy[0]) - obs.yaw)
        i.wz = max(-1.4, min(1.4, 2.0 * err))
        if abs(err) < 0.45:
            # Slow down for the last half metre so it stops on the pad.
            i.vx = 0.30 if dist > 0.6 else max(0.10, 0.30 * dist / 0.6)
        return i


class Sleep(Behaviour):
    """Tired: settle low, breathe slowly, recover energy."""

    name, mood = "sleep", "sleepy"

    def step(self, obs):
        a = self.age(obs.t)
        settle = min(1.0, a / 3.0)
        i = Intent()
        i.height = STAND_HEIGHT - settle * (STAND_HEIGHT - 0.078) + 0.003 * _wave(obs.t, 4.5)
        i.pitch = 0.10 * settle
        if self.brain.energy >= self.brain.cfg.needs.wake_above:
            return None
        return i


class WakeUp(Behaviour):
    """A stretch on the way up: nose up, tall, a shake of the body."""

    name, mood = "wake", "waking"

    def step(self, obs):
        a = self.age(obs.t)
        if a > 3.0:
            return None
        i = Intent()
        i.height = 0.078 + min(1.0, a / 1.2) * (0.135 - 0.078)
        i.pitch = -0.22 * min(1.0, a / 1.0)
        if a > 1.8:
            i.roll = 0.18 * _wave(a, 0.45)
            i.height = STAND_HEIGHT
        return i


class Trick(Behaviour):
    """Ask for a mode, wait while it plays, cut a dance short."""

    name, mood = "trick", "showing off"

    def __init__(self, brain, t, mode: str, **kw):
        super().__init__(brain, t, **kw)
        self.mode = mode
        self.sent = False
        self.started = None
        lo, hi = brain.cfg.dance_max_s
        self.limit = self.rng.uniform(lo, hi) if mode in DANCES else None

    def step(self, obs):
        i = Intent()
        if not self.sent:
            self.sent = True
            i.trick = self.mode
            return i
        if obs.mode == self.mode and self.started is None:
            self.started = obs.t
        if self.started is not None:
            if obs.mode != self.mode:
                return None  # it played out and the controller went back
            if self.limit and obs.t - self.started > self.limit:
                i.stop_trick = True
            return i
        # Asked but never entered (refused mid-transition): give up after a bit.
        return i if self.age(obs.t) < 2.0 else None


# ── Reactions to what the camera sees ────────────────────────────────────────


class Approach(Behaviour):
    """Turn to the target and walk up to it. Base for the reactions that go close."""

    name, mood = "approach", "interested"
    stop_area = 0.10
    speed = 0.28
    timeout = 14.0

    #: Seconds to keep going for a target that has dropped out of view. It
    #: flickers out of the frame while the body turns and the detector misses
    #: frames; without this every reaction gave up after about 3 s.
    lost_grace = 4.0

    def seek(self, obs: Observation) -> Track | None:
        """The target if visible, else the last sighting while it is recent."""
        tr = self.target(obs)
        if tr is not None:
            self._last_seen, self._last_track = obs.t, tr
            return tr
        last = getattr(self, "_last_track", None)
        if last is not None and obs.t - self._last_seen < self.lost_grace:
            return last
        return None

    def approach(self, obs: Observation, tr: Track) -> tuple[Intent, bool]:
        i = Intent()
        i.wz = max(-1.5, min(1.5, 2.2 * tr.bearing))
        facing = abs(tr.bearing) < 0.35
        close = tr.area >= self.stop_area or obs.clearance.front < self.brain.cfg.avoid.approach_stop
        if facing and not close:
            i.vx = self.speed * (1 - min(1.0, tr.area / self.stop_area)) + 0.06
        return i, (facing and close)


class Greet(Approach):
    """Go up to it and do a gesture (hello, salute, bow, paw)."""

    name, mood = "greet", "friendly"

    def __init__(self, brain, t, **kw):
        super().__init__(brain, t, **kw)
        self.arrived = None

    def step(self, obs):
        if self.arrived is not None:
            # A beat of eye contact before the trick.
            if obs.t - self.arrived > 0.8:
                self.brain.queue(Trick(self.brain, obs.t, self.kw.get("trick") or "gesture_hello"))
                return None
            return Intent(pitch=-0.15)
        tr = self.seek(obs)
        if tr is None:
            return None if self.age(obs.t) > 3.0 else Intent(wz=0.8 * self.kw.get("side", 1))
        i, done = self.approach(obs, tr)
        if done or self.age(obs.t) > self.timeout:
            self.arrived = obs.t
        return i


class Inspect(Approach):
    """Walk up, sniff (nose down, twist side to side), lose interest."""

    name, mood = "inspect", "curious"
    stop_area = 0.07
    speed = 0.22

    def __init__(self, brain, t, **kw):
        super().__init__(brain, t, **kw)
        self.sniff = None

    def step(self, obs):
        if self.sniff is not None:
            a = obs.t - self.sniff
            if a > 3.5:
                return None
            return Intent(pitch=0.25, height=0.092, twist=0.30 * _wave(a, 1.2))
        tr = self.seek(obs)
        if tr is None:
            return None if self.age(obs.t) > 2.5 else Intent()
        i, done = self.approach(obs, tr)
        if done or self.age(obs.t) > self.timeout:
            self.sniff = obs.t
        return i


class Notice(Behaviour):
    """Stop, face it, cock the head, move on."""

    name, mood = "notice", "puzzled"

    def step(self, obs):
        a = self.age(obs.t)
        if a > 3.0:
            return None
        tr = self.target(obs)
        i = Intent()
        if tr is not None:
            i.wz = max(-1.2, min(1.2, 2.0 * tr.bearing))
        if a > 1.0:
            i.roll = 0.18 * self.kw.get("side", 1)
            i.pitch = -0.08
        return i


class HappyWiggle(Behaviour):
    """Bounce and wiggle on the spot, a couple of crab steps each way."""

    name, mood = "happy_wiggle", "happy"

    def step(self, obs):
        a = self.age(obs.t)
        if a > 4.0:
            return None
        i = Intent()
        i.roll = 0.18 * _wave(a, 0.5)
        i.twist = 0.25 * _wave(a, 0.8, 1.0)
        i.height = STAND_HEIGHT + 0.018 * abs(_wave(a, 0.6))
        i.vy = 0.18 * _wave(a, 2.0)
        tr = self.target(obs)
        if tr is not None:
            i.wz = 1.2 * tr.bearing
        return i


class Shy(Behaviour):
    """Back off and crouch, look away, then peek back."""

    name, mood = "shy", "shy"

    def step(self, obs):
        a = self.age(obs.t)
        i = Intent()
        if a < 1.6:
            i.vx = -0.18
            i.height = 0.082
            i.pitch = 0.15
        elif a < 3.2:
            i.wz = 1.1 * self.kw.get("side", 1)
            i.height = 0.082
        elif a < 5.0:
            # Peek: twist back toward it without turning the feet.
            i.height = 0.090
            i.twist = -0.4 * self.kw.get("side", 1)
            i.pitch = -0.05
        else:
            return None
        return i


class Stalk(Approach):
    """Crouch low, creep in with pauses, wiggle, pounce (the jump)."""

    name, mood = "stalk", "playful"
    stop_area = 0.06
    speed = 0.14

    def __init__(self, brain, t, **kw):
        super().__init__(brain, t, **kw)
        self.wiggle = None

    def step(self, obs):
        if self.wiggle is not None:
            a = obs.t - self.wiggle
            if a > 1.4:
                self.brain.queue(Trick(self.brain, obs.t, self.kw.get("trick") or "jump"))
                return None
            return Intent(height=0.080, pitch=0.12, roll=0.15 * _wave(a, 0.3))
        tr = self.seek(obs)
        if tr is None:
            return None if self.age(obs.t) > 3.0 else Intent(height=0.082)
        i, done = self.approach(obs, tr)
        # Creep: stop-and-go.
        if _wave(obs.t, 2.4) < -0.3:
            i.vx = 0.0
        i.height, i.pitch = 0.080, 0.10
        if done or self.age(obs.t) > self.timeout:
            self.wiggle = obs.t
        return i


# ── What DeepSeek can ask for that the reactions do not already cover ─────────


class Move(Behaviour):
    """Walk one way for a few seconds: forward, back, crab left/right, or turn.

    The guard still bends it, so a "forward" into a wall stops at the wall."""

    name, mood = "move", "curious"
    VELOCITY = {"forward": (0.28, 0, 0), "back": (-0.18, 0, 0), "left": (0, 0.22, 0),
                "right": (0, -0.22, 0), "turn_left": (0, 0, 1.1), "turn_right": (0, 0, -1.1)}

    def step(self, obs):
        if self.age(obs.t) > self.kw["seconds"]:
            return None
        vx, vy, wz = self.VELOCITY[self.kw["direction"]]
        return Intent(vx=vx, vy=vy, wz=wz, pitch=0.04 * _wave(obs.t, 1.6))


class Stay(Behaviour):
    """Stand and look about, twisting the body side to side."""

    name, mood = "stay", "calm"

    def step(self, obs):
        a = self.age(obs.t)
        if a > self.kw["seconds"]:
            return None
        return Intent(twist=0.30 * _wave(a, 3.2), pitch=-0.08 + 0.05 * _wave(a, 2.3))


class Follow(Approach):
    """Keep a target in view: walk up to it, follow it, or turn to watch it.

    `then`: approach (stop in front of it, then the trick if any), follow (keep
    walking after it until it is lost or `seconds` run out), watch (turn on the
    spot to face it). Lost for longer than `lost_grace`: give up.
    """

    name, mood = "follow", "interested"
    stop_area = 0.10
    speed = 0.26
    follow_s = 20.0

    def __init__(self, brain, t, **kw):
        super().__init__(brain, t, **kw)
        self.arrived = None

    def step(self, obs):
        then, trick = self.kw["then"], self.kw.get("trick")
        if self.arrived is not None:
            if obs.t - self.arrived > 0.6:
                if trick:
                    self.brain.queue(Trick(self.brain, obs.t, trick))
                return None
            return Intent(pitch=-0.12)
        tr = self.seek(obs)
        if tr is None:
            return None
        limit = self.follow_s if then != "approach" else self.timeout
        if self.age(obs.t) > limit:
            return None
        if then == "watch":
            i = Intent(wz=max(-1.4, min(1.4, 2.2 * tr.bearing)), pitch=-0.10)
            if abs(tr.bearing) < 0.12 and self.age(obs.t) > 3.0 and trick:
                self.arrived = obs.t
            return i
        i, done = self.approach(obs, tr)
        if done and then == "approach":
            self.arrived = obs.t
        return i


class Startle(Behaviour):
    """Something rushed in: hop back, stand tall, freeze."""

    name, mood = "startle", "startled"

    def step(self, obs):
        a = self.age(obs.t)
        if a > 2.5:
            return None
        i = Intent(height=0.140, pitch=-0.18)
        if a < 0.8:
            i.vx = -0.35
        return i


class Escape(Behaviour):
    """Stuck: back up, then turn to the most open side."""

    name, mood = "escape", "stuck"

    def step(self, obs):
        a = self.age(obs.t)
        if a < 1.2:
            return Intent(vx=-0.2)
        if a < 2.6:
            return Intent(wz=1.4 * self.kw.get("side", obs.clearance.open_side()))
        return None


class Recover(Behaviour):
    """The controller dropped to safe (tilted / fallen): hold still until it is back."""

    name, mood = "recover", "dazed"

    def step(self, obs):
        if obs.mode == "locomotion" and obs.tilt < 0.3 and self.age(obs.t) > 1.0:
            return None
        return Intent()


BEHAVIOURS = {
    "greet": Greet,
    "inspect": Inspect,
    "notice": Notice,
    "happy_wiggle": HappyWiggle,
    "shy": Shy,
    "stalk": Stalk,
}

#: DeepSeek's `emote` -> a reaction behaviour that needs no target.
EMOTE = {"happy": "happy_wiggle", "shy": "shy", "notice": "notice",
         "curious": "inspect", "sniff": "inspect"}
#: Behaviours a DeepSeek command can start; the director owns them while they run.
COMMANDED = (Move, Stay, Follow)


class Brain:
    """The rule-based brain, and the body for DeepSeek's.

    With a `director` (pet/llm.py), DeepSeek decides what to do next; this class
    carries the command out with the behaviours above. Code keeps everything
    that has to be right every time, in this order, ahead of DeepSeek:
    safety (tilt, the controller's safe mode, getting stuck), a trick already
    playing, charging, startle, and the dToF guard on every intent. When
    DeepSeek has not answered for a while the rule-based reactions take over,
    so a dropped network leaves a pet, not a statue.
    """

    def __init__(self, cfg: PetConfig | None = None, director=None) -> None:
        self.cfg = cfg or PetConfig()
        self.director = director
        #: True while the last decision came from DeepSeek (for the display).
        self.llm_driving = False
        self._cmd_from_llm = False
        self.rng = random.Random(self.cfg.seed)
        self.energy = self.rng.uniform(0.6, 1.0)
        self.boredom = self.rng.uniform(0.0, 0.3)
        self.current: Behaviour | None = None
        self._queued: Behaviour | None = None
        self._last_t: float | None = None
        self._class_last: dict[str, float] = {}
        self._class_count: dict[str, int] = {}
        self._last_reaction = -1e9
        self._last_startle = -1e9
        self._stuck_since: float | None = None
        #: Human-readable account of the last decision, for the status line.
        self.reason = ""
        self.guard_note = ""
        self.log: list[tuple[float, str]] = []

    # ── public ──

    def queue(self, b: Behaviour) -> None:
        self._queued = b

    @property
    def mood(self) -> str:
        return self.current.mood if self.current else "calm"

    @property
    def behaviour(self) -> str:
        return self.current.name if self.current else "idle"

    def step(self, obs: Observation) -> Intent:
        dt = 0.0 if self._last_t is None else max(0.0, obs.t - self._last_t)
        self._last_t = obs.t
        self._update_needs(dt, obs)
        self._choose(obs)
        intent = self.current.step(obs) if self.current else None
        if intent is None and self.director is not None and self._queued is None \
                and self.director.healthy(obs.t) and self._cmd_from_llm:
            # A DeepSeek command played out: ask for the next one right away.
            # `_llm_choose` starts it if one is ready, or strolls meanwhile.
            self.current = None
            self._llm_choose(obs)
            intent = self.current.step(obs) if self.current else None
        if intent is None:
            done = self.behaviour
            nxt = self._queued or Wander(self, obs.t)
            why = (f"{zh.behaviour(done)}完了，来个{zh.mode(nxt.mode)}"
                   if isinstance(nxt, Trick) else f"{zh.behaviour(done)}结束")
            self._switch(nxt, obs.t, why)
            self._queued = None
            intent = self.current.step(obs) or Intent()
        intent = self._clamp(intent)
        cur = self.current
        if isinstance(cur, Charging) and cur.docked:
            # Lying on the dock: nothing to avoid, and the dock's own back wall
            # would otherwise push it off.
            self.guard_note = "charging"
            self._stuck_since = None
        elif obs.mode == "locomotion" and intent.trick is None:
            # Walking onto the dock means walking up to its back wall.
            engaged = isinstance(cur, Approach) or (  # Follow is an Approach too
                isinstance(cur, Charging) and cur.near_dock(obs))
            asked = (intent.vx, intent.vy)
            vx, vy, wz, why = guard(intent.vx, intent.vy, intent.wz, obs.clearance,
                                    self.cfg.avoid, engaged=engaged)
            intent.vx, intent.vy, intent.wz, self.guard_note = vx, vy, wz, why
            if isinstance(cur, Charging) and why and asked[0] > 0 and vx <= 0:
                cur.blocked(obs.clearance.open_side(), obs.t)
            self._watch_stuck(obs, intent)
        return intent

    # ── internals ──

    def _switch(self, b: Behaviour, t: float, why: str) -> None:
        self.current = b
        self.reason = why
        self.log.append((t, f"{zh.behaviour(b.name)}：{why}"))
        del self.log[:-50]

    def _update_needs(self, dt: float, obs: Observation) -> None:
        n = self.cfg.needs
        name = self.behaviour
        if isinstance(self.current, Charging) and self.current.docked:
            self.energy += self.cfg.dock.charge_rate * dt
        elif isinstance(self.current, Charging):
            # Walking to the dock on the last of the battery: drain, but slowly,
            # so it does not run flat on the way.
            self.energy -= n.energy_drain_idle * dt
        elif name == "sleep":
            self.energy += n.energy_recover_sleep * dt
        elif obs.mode != "locomotion":
            self.energy -= n.energy_drain_trick * dt
        elif abs(obs.speed) > 0.05 or abs(obs.yaw_rate) > 0.3:
            self.energy -= n.energy_drain_walk * dt
        else:
            self.energy -= n.energy_drain_idle * dt
        self.energy = min(1.0, max(0.0, self.energy))
        if name in ("wander", "sleep", "idle"):
            self.boredom += n.boredom_rise * dt
        self.boredom = min(1.0, max(0.0, self.boredom))

    def _choose(self, obs: Observation) -> None:
        t, cur = obs.t, self.current

        # 1. safety
        if obs.mode == "safe" or obs.tilt > 0.6:
            if not isinstance(cur, Recover):
                self._switch(Recover(self, t), t, f"控制器进入{zh.mode(obs.mode)}，倾斜 {math.degrees(obs.tilt):.0f}°")
            return
        if isinstance(cur, (Recover, Escape)):
            return
        if self._stuck_since is not None and t - self._stuck_since > self.cfg.avoid.stuck_after_s:
            self._stuck_since = None
            self._switch(Escape(self, t, side=obs.clearance.open_side()), t, "走不动了")
            return

        # 3. a trick in progress is never interrupted (the controller owns the body)
        if isinstance(cur, Trick):
            return

        # 3b. on the way to the dock, or on it: nothing but safety interrupts
        if isinstance(cur, Charging):
            return

        # 2. startle
        sleeping = isinstance(cur, Sleep)
        # A box also grows when the pet walks up to it, so looming only counts
        # while the pet itself is (nearly) still.
        still = abs(obs.speed) < 0.08
        calm = t - self._last_startle > self.cfg.startle_cooldown_s
        for tr in obs.tracks if still and calm else ():
            if (tr.cls in self.cfg.perception.animate and tr.area > 0.08
                    and tr.growth > self.cfg.perception.looming_rate):
                if not isinstance(cur, Startle):
                    self._last_startle = t
                    self._switch(Startle(self, t), t, f"{zh.cls(tr.cls)}冲过来了")
                    self.boredom = 0.0
                return

        # A flat battery comes before anything the camera sees, and before
        # DeepSeek: whatever it has asked for, a pet at 22% goes to the dock.
        n = self.cfg.needs
        if self.energy < n.sleep_below and not sleeping:
            self._switch(Charging(self, t, robot_xy=obs.robot_xy), t,
                         f"电量 {self.energy:.0%}，回去充电")
            self._cmd_from_llm = False
            return

        # 5. an engaged reaction keeps going -- unless DeepSeek, answering
        # again, has a new command for it (it may cut its own command short).
        llm = self.director is not None and self.director.healthy(t)
        if llm and self._cmd_from_llm and isinstance(cur, (*COMMANDED, Wander, *BEHAVIOURS.values())):
            self._llm_choose(obs)
            return
        if cur is not None and cur.name in BEHAVIOURS or isinstance(cur, (Startle, WakeUp)):
            return

        # DeepSeek decides from here on, while it is answering. Everything above
        # -- safety, a trick playing, charging, startle, a flat battery -- stays
        # with code.
        if self.director is not None and self.director.healthy(t) and not sleeping:
            self._llm_choose(obs)
            return
        self.llm_driving = False
        if self.director is not None and not sleeping:
            # The rules drive, but keep asking (backed off) so DeepSeek can
            # take over again the moment it answers well.
            self._llm_probe(obs)
            if self.director.healthy(t):
                return

        # 5. something new to react to
        stim = self._pick_stimulus(obs, asleep=sleeping)
        if stim is not None:
            tr, reaction = stim
            if sleeping:
                # Woken up by it: stretch first, react afterwards.
                self._switch(WakeUp(self, t), t, f"被{zh.cls(tr.cls)}吵醒")
                self.energy = max(self.energy, 0.5)
                return
            self._react(tr, reaction, t)
            return

        # 6. needs (a low battery was handled above)
        if sleeping:
            return
        if self.boredom > n.bored_above and obs.mode == "locomotion":
            self.boredom = 0.0
            pool = list(GESTURES) * 2 + list(DANCES) + ["jump"]
            self._switch(Trick(self, t, self.rng.choice(pool)), t, "无聊了")
            return

        # 7. wander
        if cur is None:
            self._switch(Wander(self, t), t, "开始")

    # ── DeepSeek ──

    def _llm_choose(self, obs: Observation) -> None:
        """Ask when due, and start the next command when one arrives."""
        from .llm import build_snapshot

        d, t, cur = self.director, obs.t, self.current
        running = self._cmd_from_llm and cur is not None and not isinstance(cur, Wander)
        snap = build_snapshot(
            t, self.energy, self.boredom, zh.behaviour(self.behaviour), zh.mode(obs.mode),
            obs.clearance.front, obs.tracks, self.cfg.llm.min_area, d.history)
        d.tick(snap, running=running, urgent=cur is None)
        cmd = d.take(t)
        if cmd is not None:
            self._run_command(cmd, obs)
        elif cur is None:
            # Waiting for the first answer: stroll meanwhile.
            self._switch(Wander(self, t), t, "等 DeepSeek 想一想")
            self._cmd_from_llm = False

    def _llm_probe(self, obs: Observation) -> None:
        """While the rules drive: one request per `retry_s`, and if a good
        answer comes, DeepSeek is healthy again and its command starts."""
        from .llm import build_snapshot

        d, t = self.director, obs.t
        if d.dead:
            return
        snap = build_snapshot(
            t, self.energy, self.boredom, zh.behaviour(self.behaviour), zh.mode(obs.mode),
            obs.clearance.front, obs.tracks, self.cfg.llm.min_area, d.history)
        if t - d._last_ask >= self.cfg.llm.retry_s:
            d.tick(snap, running=False, urgent=True)
        cmd = d.take(t)
        if cmd is not None:
            self.log.append((t, "DeepSeek 恢复了"))
            self._run_command(cmd, obs)

    def _run_command(self, cmd, obs: Observation) -> None:
        t = obs.t
        why = f"DeepSeek：{cmd.describe()}" + (f"（{cmd.thought}）" if cmd.thought else "")
        a = cmd.action
        if a == "move":
            b = Move(self, t, direction=cmd.direction, seconds=cmd.seconds)
        elif a == "stay":
            b = Stay(self, t, seconds=cmd.seconds)
        elif a == "wander":
            b = Wander(self, t)
            b._llm_until = t + cmd.seconds
        elif a == "perform":
            if obs.mode != "locomotion":
                return  # the controller is busy; the next decision will come
            b = Trick(self, t, cmd.trick)
        elif a == "track":
            tr = next((x for x in obs.tracks if x.cls == cmd.target), None)
            side = 1 if (tr is None or tr.bearing >= 0) else -1
            b = Follow(self, t, cls=cmd.target, then=cmd.then, trick=cmd.trick or None,
                      side=side)
        else:  # emote
            tr = max(obs.tracks, key=lambda x: x.area, default=None)
            kind = EMOTE[cmd.emotion]
            if kind == "inspect" and tr is None:
                kind = "notice"
            b = BEHAVIOURS[kind](self, t, cls=tr.cls if tr else "", side=1)
        self._cmd_from_llm = True
        self.llm_driving = True
        self.boredom = max(0.0, self.boredom - 0.3)
        self._switch(b, t, why)

    def _pick_stimulus(self, obs: Observation, asleep: bool) -> tuple[Track, Reaction] | None:
        t = obs.t
        if t - self._last_reaction < self.cfg.global_cooldown_s:
            return None
        # Nearest (largest) first.
        for tr in sorted(obs.tracks, key=lambda x: -x.area):
            if t - self._class_last.get(tr.cls, -1e9) < self.cfg.class_cooldown_s:
                continue
            if asleep and tr.cls != "person" and tr.area < 0.08:
                continue  # only a person, or something big and close, wakes it
            options = self.cfg.reactions.get(tr.cls) or self.cfg.reactions["*"]
            seen = self._class_count.get(tr.cls, 0)
            # Habituation: everything but "ignore" fades with repetition.
            weights = [
                o.weight * (1.0 if o.behaviour == "ignore" else self.cfg.habituation ** seen)
                for o in options
            ]
            # Tired pets are less adventurous.
            if self.energy < 0.4:
                weights = [w * (0.4 if o.behaviour in ("stalk", "happy_wiggle") else 1.0)
                           for w, o in zip(weights, options)]
            reaction = self.rng.choices(options, weights=weights)[0]
            self._class_last[tr.cls] = t
            self._class_count[tr.cls] = seen + 1
            if reaction.behaviour == "ignore":
                self.log.append((t, f"没理{zh.cls(tr.cls)}"))
                continue
            return tr, reaction
        return None

    def _react(self, tr: Track, reaction: Reaction, t: float) -> None:
        cls = BEHAVIOURS[reaction.behaviour]
        side = 1 if tr.bearing >= 0 else -1
        self._last_reaction = t
        self.boredom = max(0.0, self.boredom - 0.5)
        self._switch(cls(self, t, cls=tr.cls, trick=reaction.trick, side=side), t,
                     f"看到{zh.cls(tr.cls)}（{tr.conf:.2f}）")

    def _watch_stuck(self, obs: Observation, i: Intent) -> None:
        trying = abs(i.vx) > 0.12 or abs(i.vy) > 0.12
        if trying and abs(obs.speed) < 0.03:
            if self._stuck_since is None:
                self._stuck_since = obs.t
        else:
            self._stuck_since = None

    def _clamp(self, i: Intent) -> Intent:
        L = self.cfg.limits

        def c(v, m):
            return max(-m, min(m, v))

        i.vx, i.vy, i.wz = c(i.vx, L.vx), c(i.vy, L.vy), c(i.wz, L.wz)
        i.twist, i.pitch, i.roll = c(i.twist, L.twist), c(i.pitch, L.pitch), c(i.roll, L.roll)
        i.height = max(L.height[0], min(L.height[1], i.height))
        return i
