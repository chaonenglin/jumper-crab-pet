"""Staged scenes for the video, rendered straight to mp4.

    cd <工作区>\\jumper
    .\\.venv\\Scripts\\python.exe ..\\jumper-crab-pet\\video\\record_scenes.py            # every scene
    .\\.venv\\Scripts\\python.exe ..\\jumper-crab-pet\\video\\record_scenes.py cat dock   # some of them
    .\\.venv\\Scripts\\python.exe ..\\jumper-crab-pet\\video\\record_scenes.py --list

Each scene fixes where the robot, the cat and the visitor start, the battery,
what the robot does, and how the camera moves -- so a take comes out the same
every time. Two files per scene, in video/clips/:

    <scene>_world.mp4   third person, 1280x720 (the viewer's look, offscreen)
    <scene>_cam.mp4     the robot's camera with the Chinese OSD, 640x480

Both are paced by **sim time** at 30 fps, so they play at real speed however
slow the machine was.

## What is staged, and what is real

Staged: the start, the actors' walks, and *which* command the brain runs when --
the scene's script, standing in for the moment DeepSeek happened to pick it.
Real: the body. The official bundle's controller and policies walk, turn, jump
and dance; the dToF guard, the charging and the tilt fallback are the pet's own
code. And the lines in the speech bubble are DeepSeek's: each scene asks it
once, with that scene's state, and keeps the answer in video/thoughts.json, so
a re-render does not call it again (--refresh-thoughts asks anew). With no key
the scene's fallback line is used and the run says so.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import math
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
PET = HERE.parent
sys.path.insert(0, str(PET))

import numpy as np  # noqa: E402

CLIPS = HERE / "clips"
THOUGHTS = HERE / "thoughts.json"
FPS = 30


# ── how a scene is written down ───────────────────────────────────────────────


@dataclass
class Cue:
    """At `t`, start this DeepSeek-style command (pet/llm.py's vocabulary)."""

    t: float
    command: dict
    #: Show this many seconds of "DeepSeek 思考中…" before the command lands.
    think_s: float = 0.7


@dataclass
class Shot:
    """A camera keyframe for the third-person view; positions between keyframes
    are eased. `look` is a fixed point, or "robot" to follow the robot."""

    t: float
    look: tuple | str = "robot"
    distance: float = 2.0
    azimuth: float = 135.0
    elevation: float = -25.0


@dataclass
class Path_:
    """An actor's walk: waypoints at times; stands at the last one."""

    points: list  # [(t, x, y)]


@dataclass
class Scene:
    name: str
    about: str
    seconds: float
    robot: tuple  # x, y, yaw (degrees)
    energy: float = 0.8
    cues: list = field(default_factory=list)
    shots: list = field(default_factory=list)
    cat: Path_ | None = None
    visitor: Path_ | None = None
    #: Let the pet's own brain run (charging, guard) instead of only the cues.
    free_brain: bool = False
    #: Speed up energy drain so charging happens on screen.
    drain_x: float = 1.0
    #: Start the take already lying on the dock, charging.
    docked: bool = False
    #: Let a dance run this long before the brain cuts it short (default: the
    #: pet's own 8-16 s).
    dance_s: float | None = None


def deg(a: float) -> float:
    return math.radians(a)


# ── the scenes, in the script's order ────────────────────────────────────────
#
# Room landmarks (pet/sim/room.py): sofa on the west wall around (-2.45, 0.75),
# coffee table (-1.2, 0.75), TV on the north wall (-0.75, 2.75), dining table
# (1.55, -1.25), bookshelf on the east wall, door (2.55, -1.9), dock (-2.45, -2.0).

SCENES = [
    Scene(
        "s1_hook", "开场：猫从旁边走进画面，跳跳转过去盯着它，冒出一句心里话（主要用 _cam）",
        seconds=8.0, robot=(0.2, 0.3, 0), energy=0.86,
        # The cat walks in from the robot's left, into view, and stops ahead-left.
        # Close enough (~0.9 m) that YOLO confirms it as a cat, not a grey "dog?".
        cat=Path_([(0, 0.7, 1.5), (3, 1.0, 0.7), (8, 1.05, 0.65)]),
        cues=[Cue(1.6, {"action": "track", "target": "cat", "then": "watch",
                        "thought": "那只猫在看我"})],
        # From the south, side-on: robot on the left, the cat walking in on the
        # right. (A camera behind the cat would film through its photo.)
        # From the south-west, clear of the dining chairs (a south camera had a
        # chair leg across the right of the frame).
        shots=[Shot(0, (0.6, 0.6, 0.1), 1.8, 45, -14), Shot(8, (0.6, 0.55, 0.1), 1.6, 50, -12)],
    ),
    Scene(
        "s2_room", "它是谁：全屋俯视，慢慢推近到跳跳，然后跟拍它在空地上走",
        # Walks east across the open floor between the rug and the dining table,
        # so the close-up has nothing between the camera and the robot.
        # Along the open strip y ~ 0 (rug to the north-west, dining chairs end at
        # y -0.36), then a left turn into the open floor in front of the shelf.
        seconds=12.0, robot=(-0.4, 0.05, 0), energy=0.9,
        cues=[Cue(0.5, {"action": "move", "direction": "forward", "seconds": 6.5,
                        "thought": "今天也去巡逻一圈"}, think_s=0.0),
              Cue(7.3, {"action": "move", "direction": "turn_left", "seconds": 1.5}, think_s=0.0),
              Cue(9.0, {"action": "move", "direction": "forward", "seconds": 3}, think_s=0.0)],
        # Azimuth is the direction the camera looks: 180 looks west, at the
        # robot's face while it walks east, with the sofa wall behind it.
        shots=[Shot(0, (0.0, 0.0, 0.0), 9.0, 135, -55), Shot(4.0, (0.3, 0.0, 0.0), 7.0, 160, -45),
               Shot(7.5, "robot", 1.6, 195, -20), Shot(12, "robot", 1.3, 235, -17)],
    ),
    Scene(
        "s3_brain", "大脑：右上角“思考中…”→ 新的心里话 → 照做（_cam 和 _world 分屏）",
        seconds=14.0, robot=(-0.3, 0.2, 90), energy=0.74,
        cues=[Cue(1.0, {"action": "stay", "seconds": 3, "thought": "嗯…先想想去哪"}, think_s=1.0),
              Cue(5.0, {"action": "move", "direction": "turn_right", "seconds": 1.6,
                        "thought": "那边有光，过去看看"}, think_s=1.0),
              Cue(7.0, {"action": "move", "direction": "forward", "seconds": 4}, think_s=0.0),
              Cue(11.2, {"action": "emote", "emotion": "happy", "thought": "被我找到啦"},
                  think_s=0.8)],
        shots=[Shot(0, "robot", 1.5, 230, -20), Shot(14, "robot", 1.7, 260, -24)],
    ),
    Scene(
        "s4_see", "看见：YOLO 框出家具，跳跳从餐椅之间穿过、碰到就退开",
        seconds=14.0, robot=(0.5, -0.1, -60), energy=0.7, free_brain=False,
        cues=[Cue(0.3, {"action": "move", "direction": "forward", "seconds": 7,
                        "thought": "桌子底下好像能钻过去"}, think_s=0.0),
              Cue(7.6, {"action": "move", "direction": "turn_left", "seconds": 2.2}, think_s=0.0),
              Cue(10.0, {"action": "move", "direction": "forward", "seconds": 4}, think_s=0.0)],
        shots=[Shot(0, "robot", 1.4, 80, -20), Shot(7, "robot", 1.2, 40, -16),
               Shot(14, "robot", 1.4, 10, -22)],
    ),
    Scene(
        "s5a_cat", "互动·猫：看见猫 → 跟上去 → 扑一下",
        seconds=15.0, robot=(-0.2, 0.3, 0), energy=0.8,
        cat=Path_([(0, 1.7, 0.9), (4, 1.3, 1.25), (9, 0.9, 1.5), (15, 0.85, 1.55)]),
        cues=[Cue(0.8, {"action": "track", "target": "cat", "then": "approach", "trick": "jump",
                        "thought": "猫猫别跑，我来啦"})],
        # From the north-west, side-on to the robot's walk: robot nearer the
        # camera, the cat beyond it (a camera on the cat's side films its photo).
        shots=[Shot(0, (0.5, 0.8, 0.15), 2.4, -35, -20), Shot(8, (0.6, 1.1, 0.15), 2.0, -30, -16),
               Shot(15, (0.7, 1.3, 0.15), 1.9, -25, -16)],
    ),
    Scene(
        "s5b_visitor", "互动·人：有人进门 → 跳跳走过去 → 挥手",
        # Open floor north of the dining set; the visitor walks in from the door
        # along the east wall and stops 1.6 m in front of the robot.
        seconds=15.0, robot=(0.3, 0.45, 0), energy=0.78,
        visitor=Path_([(0, 2.55, -1.5), (4, 2.1, 0.45), (15, 2.1, 0.45)]),
        cues=[Cue(2.5, {"action": "track", "target": "person", "then": "approach",
                        "trick": "gesture_hello", "thought": "有人回来啦！"})],
        # From the north-west behind the robot's shoulder: robot and visitor both in frame.
        shots=[Shot(0, (1.1, 0.45, 0.2), 2.6, -40, -16), Shot(15, (1.4, 0.45, 0.2), 2.0, -30, -14)],
    ),
    Scene(
        "s5c_dance", "互动·兴致来了跳一段螃蟹舞，镜头慢慢绕着它转",
        # Open floor east of the rug: nothing within 1.4 m on the orbit's side.
        seconds=20.0, robot=(0.5, 0.9, 200), energy=0.8, dance_s=19.0,
        cues=[Cue(0.5, {"action": "perform", "trick": "dance_crab",
                        "thought": "这首歌我会跳！"}, think_s=0.4)],
        # Azimuth 120 -> 280: the camera swings from the south-east round to
        # the north, a half orbit; every camera position is clear floor.
        shots=[Shot(0, "robot", 1.4, 120, -14), Shot(10, "robot", 1.3, 200, -17),
               Shot(20, "robot", 1.2, 280, -20)],
    ),
    Scene(
        "s6_dock", "照顾自己：电量变红 → 自己走回充电桩 → 趴下变绿",
        seconds=34.0, robot=(-0.2, -1.2, 30), energy=0.235, free_brain=True, drain_x=3.0,
        cues=[Cue(0.4, {"action": "stay", "seconds": 1.5, "thought": "有点累了…"},
                  think_s=0.6)],
        # Always from inside the room (the dock is against the west wall):
        # azimuth 180-230 looks west / south-west, camera east of the robot.
        # Camera south-east of the robot looking west-north-west: clear of the
        # armchair, which stands north-east of the dock.
        shots=[Shot(0, "robot", 1.6, 140, -24), Shot(12, "robot", 1.9, 160, -30),
               Shot(26, "robot", 1.4, 158, -22), Shot(34, "robot", 1.2, 162, -18)],
    ),
    Scene(
        "s7_outro", "结尾：趴在充电桩上，镜头慢慢拉远到全屋",
        seconds=10.0, robot=(-2.45, -2.0, 0), energy=0.5, free_brain=True, docked=True,
        cues=[],
        shots=[Shot(0, "robot", 0.9, 220, -18), Shot(10, (-0.8, -0.6, 0.0), 8.5, 225, -48)],
    ),
]


# ── the brain's director, from a script ──────────────────────────────────────


class ScriptDirector:
    """Stands where `pet.llm.Director` stands, handing the brain the scene's
    cues at their times. Between cues, a still `stay` keeps the brain from
    wandering off on its own."""

    SHOW_S = 4.5  # how long a thought stays on screen

    def __init__(self, scene: Scene, thoughts: dict[str, str]) -> None:
        from pet.llm import Command

        self.Command = Command
        self.scene = scene
        self.thoughts = thoughts
        self.t0: float | None = None   # sim time the take starts at
        self.brain = None
        self._next = 0
        self._thought = ""
        self._thought_until = -1.0
        self.history: list[str] = []
        self.log: list = []
        self.dead = ""
        self._last_ask = -1e9

    def healthy(self, t: float) -> bool:
        return True

    @property
    def busy(self) -> bool:
        st = self.scene_t
        if st is None or self._next >= len(self.scene.cues):
            return False
        c = self.scene.cues[self._next]
        return c.t - c.think_s <= st < c.t

    @property
    def scene_t(self) -> float | None:
        if self.t0 is None or self.brain is None or self.brain._last_t is None:
            return None
        return self.brain._last_t - self.t0

    @property
    def thought(self) -> str:
        """The line on screen; gone `SHOW_S` after it was said, by sim time --
        not when the brain next asks, which it does not do mid-dance."""
        now = self.brain._last_t if self.brain is not None else None
        if now is None or now >= self._thought_until:
            return ""
        return self._thought

    def say(self, line: str, now: float) -> None:
        self._thought, self._thought_until = line, now + self.SHOW_S

    def tick(self, snap, *, running: bool, urgent: bool = False) -> None:
        pass

    def take(self, now: float):
        cues = self.scene.cues
        if self.t0 is not None and self._next < len(cues) \
                and now - self.t0 >= cues[self._next].t:
            i, cue = self._next, cues[self._next]
            self._next += 1
            c = dict(cue.command)
            key = f"{self.scene.name}#{i}"
            line = self.thoughts.get(key, c.pop("thought", ""))
            c.pop("thought", None)
            cmd = self.Command(action=c.pop("action"), thought=line, **c)
            if line:
                self.say(line, now)
            return cmd
        if self.brain is not None and self.brain.current is None:
            return self.Command(action="stay", seconds=0.5)
        return None


# ── what the robot sees, without YOLO's moods ────────────────────────────────


#: The onboard camera rendered at 320 x 240 with fovy 95.7 degrees.
VFOV = math.radians(95.7)
HFOV = 2 * math.atan(math.tan(VFOV / 2) * 320 / 240)


def true_tracks(world, actors, now):
    """The actors in view, as `Track`s, from the true geometry. The staged
    scenes steer by these so a take does not hinge on a detector frame; the
    boxes in the camera video are still YOLO's own."""
    from pet.perception import Track

    from pet.sim import room

    x, y, yaw = world.pose()
    out = []
    for name, hw, hh, cls in (("actor_cat", 0.30, 0.20, "cat"),
                              ("actor_person", 0.36, 0.36, "person")):
        a = actors.get(name)
        if a is None or not a.present:
            continue
        dx, dy = a.x - x, a.y - y
        fx = dx * math.cos(yaw) + dy * math.sin(yaw)
        fy = -dx * math.sin(yaw) + dy * math.cos(yaw)
        dist = math.hypot(fx, fy)
        bearing = math.atan2(fy, fx)
        if fx <= 0.1 or abs(bearing) > HFOV / 2 * 0.95 or dist > 4.5:
            continue
        wf = 2 * hw / (2 * dist * math.tan(HFOV / 2))
        hf = 2 * hh / (2 * dist * math.tan(VFOV / 2))
        tr = Track(cls, 0.9, bearing, min(1.0, wf) * min(1.0, hf), 0.8, now, now)
        tr._confirmed = True
        out.append(tr)
    del room
    return out


class ScriptedActors:
    """The cat and the visitor walking the scene's paths (world.actors)."""

    def __init__(self, scene: Scene) -> None:
        from pet.sim.actors import Actor

        self.t0 = None
        self.items: dict[str, Actor] = {}
        for name, path in (("actor_cat", scene.cat), ("actor_person", scene.visitor)):
            a = Actor(name, None, 0.0)
            a.path = path
            a.present = path is not None
            if path is not None:
                _, a.x, a.y = path.points[0]
            self.items[name] = a

    def get(self, name):
        return self.items.get(name)

    def update(self, t, dt, robot_xy):
        st = 0.0 if self.t0 is None else max(0.0, t - self.t0)
        out = {}
        for name, a in self.items.items():
            if a.path is not None:
                pts = a.path.points
                if st <= pts[0][0]:
                    a.x, a.y = pts[0][1], pts[0][2]
                elif st >= pts[-1][0]:
                    a.x, a.y = pts[-1][1], pts[-1][2]
                else:
                    for (ta, xa, ya), (tb, xb, yb) in zip(pts, pts[1:]):
                        if ta <= st <= tb:
                            u = _ease((st - ta) / (tb - ta))
                            a.x, a.y = xa + (xb - xa) * u, ya + (yb - ya) * u
                            break
            out[name] = a.pose(robot_xy)
        return out


def _ease(u: float) -> float:
    u = max(0.0, min(1.0, u))
    return u * u * (3 - 2 * u)


# ── the third-person camera ──────────────────────────────────────────────────


def camera_at(shots: list[Shot], st: float, robot_xyz) -> tuple:
    """Eased keyframes -> (lookat, distance, azimuth, elevation)."""
    def resolve(s: Shot):
        if s.look == "robot":
            return np.array([robot_xyz[0], robot_xyz[1], 0.10])
        return np.array(s.look, dtype=float)

    if st <= shots[0].t:
        a = b = shots[0]
        u = 0.0
    elif st >= shots[-1].t:
        a = b = shots[-1]
        u = 0.0
    else:
        a, b = next((p, q) for p, q in zip(shots, shots[1:]) if p.t <= st <= q.t)
        u = _ease((st - a.t) / (b.t - a.t))
    look = resolve(a) * (1 - u) + resolve(b) * u
    lerp = lambda p, q: p + (q - p) * u  # noqa: E731
    return look, lerp(a.distance, b.distance), lerp(a.azimuth, b.azimuth), \
        lerp(a.elevation, b.elevation)


class WorldCam:
    """Offscreen third-person render: what the viewer draws (groups 0-2: the
    cut-away walls, no ceiling), shadows on, at 1280 x 720."""

    def __init__(self, world, w: int = 1280, h: int = 720, shadows: bool = True) -> None:
        import mujoco

        m = world.m
        m.vis.global_.offwidth = max(m.vis.global_.offwidth, w)
        m.vis.global_.offheight = max(m.vis.global_.offheight, h)
        m.vis.quality.shadowsize = 4096
        self.mj = mujoco
        self.r = mujoco.Renderer(m, h, w)
        self.opt = mujoco.MjvOption()
        for g in range(6):
            self.opt.geomgroup[g] = 1 if g in (0, 2) else 0
        self.cam = mujoco.MjvCamera()
        self.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.shadows = shadows
        # The actors are photos on planes that turn to face the robot, which is
        # right for its camera and wrong for this one: seen from behind, a plane
        # is a mirrored, see-through ghost. Turned to face this camera instead.
        self.billboards = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"{n}_pic")
                           for n in ("actor_cat", "actor_person")]
        self.billboards = [g for g in self.billboards if g >= 0]

    def render(self, world, look, dist, az, el) -> np.ndarray:
        self.cam.lookat[:] = look
        self.cam.distance, self.cam.azimuth, self.cam.elevation = dist, az, el
        self.r.update_scene(world.d, camera=self.cam, scene_option=self.opt)
        a, e = math.radians(az), math.radians(el)
        eye = np.asarray(look) - dist * np.array([math.cos(e) * math.cos(a),
                                                  math.cos(e) * math.sin(a), math.sin(e)])
        scn = self.r.scene
        for i in range(scn.ngeom):
            g = scn.geoms[i]
            if g.objtype == self.mj.mjtObj.mjOBJ_GEOM and g.objid in self.billboards:
                n = np.array([eye[0] - g.pos[0], eye[1] - g.pos[1], 0.0])
                n /= max(np.linalg.norm(n), 1e-9)
                up = np.array([0.0, 0.0, 1.0])
                x = np.cross(up, n)
                g.mat[:] = np.stack([x, up, n], axis=1).astype(np.float32)
        if not self.shadows:
            self.r.scene.flags[self.mj.mjtRndFlag.mjRND_SHADOW] = 0
            self.r.scene.flags[self.mj.mjtRndFlag.mjRND_REFLECTION] = 0
        return self.r.render()  # RGB

    def close(self):
        self.r.close()


# ── DeepSeek's lines ─────────────────────────────────────────────────────────


def ask_thoughts(scenes, refresh: bool) -> dict[str, str]:
    """One DeepSeek call per cue that has a line, with that moment's state; the
    command is the scene's, the line is DeepSeek's. Cached in thoughts.json."""
    cache = json.loads(THOUGHTS.read_text("utf-8")) if THOUGHTS.exists() else {}
    want = [(s, i, c) for s in scenes for i, c in enumerate(s.cues) if c.command.get("thought")]
    missing = [(s, i, c) for s, i, c in want if refresh or f"{s.name}#{i}" not in cache]
    if not missing:
        return cache
    try:
        from pet.config import Llm
        from pet.llm import DeepSeekClient, LlmError, Command, SYSTEM_PROMPT

        client = DeepSeekClient(Llm())
    except Exception as e:  # noqa: BLE001
        print(f"[scenes] 不调 DeepSeek（{e}），用脚本里写好的台词")
        return cache
    for s, i, c in missing:
        cmd = Command(action=c.command["action"], **{k: v for k, v in c.command.items()
                                                    if k not in ("action", "thought")})
        state = {
            "场景": s.about.split("：")[-1], "电量": f"{s.energy:.0%}",
            "你决定要做的事": cmd.describe(),
            "画面里有": [x for x, p in (("猫", s.cat), ("人", s.visitor)) if p] or "没什么特别的",
        }
        prompt = ("这一刻你已经决定了要做什么（见“你决定要做的事”）。只为这一刻写 thought：中文，"
                  "15 个字以内，可爱，有个性，像你心里冒出来的话。回复 JSON："
                  '{"thought":"..."}\n' + json.dumps(state, ensure_ascii=False))
        try:
            text = client(SYSTEM_PROMPT, prompt)
            line = str(json.loads(text).get("thought", "")).strip()[:20]
        except (LlmError, ValueError) as e:
            print(f"[scenes] {s.name}#{i}：DeepSeek 没给台词（{e}），用脚本里的")
            continue
        if line:
            cache[f"{s.name}#{i}"] = line
            print(f"[scenes] {s.name}#{i}：DeepSeek 说“{line}”（脚本原稿：{c.command['thought']}）")
    THOUGHTS.write_text(json.dumps(cache, ensure_ascii=False, indent=1), "utf-8")
    return cache


# ── one take ─────────────────────────────────────────────────────────────────


SETTLE_S = 2.5  # the controller's warm start: stand up before the take begins


def record(scene: Scene, thoughts: dict, *, yolo, osd_font=None, world_size=(1280, 720),
           physics_hz=400.0, progress=True, seconds=None, fps=FPS, shadows=True,
           suffix="", span=(0.0, 1e9)) -> dict:
    """`span`: render only scene seconds [a, b). The simulation always runs
    from the start (it is deterministic), so spans rendered in separate runs
    line up frame for frame; `--join` puts them back together."""
    from pet import zh
    from pet.avoid import ObstacleMap
    from pet.brain import Brain, Observation
    from pet.config import PetConfig
    from pet.perception import Detection, Perceiver, is_self
    from pet.sim.osd import Osd, Status
    from pet.sim.recorder import Recorder
    from pet.sim.world import World

    x0, y0, yaw0 = scene.robot
    with contextlib.redirect_stdout(io.StringIO()):
        world = World(physics_hz=physics_hz, actors=False, seed=1, viewer=False,
                      start=(x0, y0, deg(yaw0)))
    actors = ScriptedActors(scene)
    world.actors = actors
    world._mocap = {}
    import mujoco
    for name in ("actor_cat", "actor_person"):
        bid = mujoco.mj_name2id(world.m, mujoco.mjtObj.mjOBJ_BODY, name)
        if bid >= 0 and world.m.body_mocapid[bid] >= 0:
            world._mocap[name] = int(world.m.body_mocapid[bid])

    cfg = PetConfig(seed=1)
    if scene.dance_s:
        cfg.dance_max_s = (scene.dance_s, scene.dance_s)
    cfg.needs.energy_drain_walk *= scene.drain_x
    cfg.needs.energy_drain_idle *= scene.drain_x
    cfg.needs.energy_drain_trick *= scene.drain_x
    director = ScriptDirector(scene, thoughts)
    brain = Brain(cfg, director=director)
    director.brain = brain
    brain.energy = scene.energy
    perceiver = Perceiver(cfg.perception)
    obstacles = ObstacleMap(cfg.avoid)
    osd = Osd(osd_font, width=640)
    wcam = WorldCam(world, *world_size, shadows=shadows)

    CLIPS.mkdir(parents=True, exist_ok=True)
    if span != (0.0, 1e9):
        suffix += f".from{span[0]:05.1f}"
    rec_w = Recorder(CLIPS / f"{scene.name}_world{suffix}.mp4", fps=fps)
    rec_c = Recorder(CLIPS / f"{scene.name}_cam{suffix}.mp4", fps=fps)

    # Stand up where the scene starts, actors at their marks, before rolling.
    while world.t < SETTLE_S:
        world.command()
        world.step()
    t0 = world.t
    actors.t0 = director.t0 = t0
    if scene.docked:
        from pet.brain import Charging

        x, y, _ = world.pose()
        brain.current = Charging(brain, t0, robot_xy=(x, y))
        brain.current.docked_at = t0

    next_brain = next_frame = t0
    boxes, tracks_cam = [], []
    events = []
    wall0 = time.perf_counter()
    last_beat = wall0
    end = min(seconds or scene.seconds, span[1])
    while world.t - t0 < end:
        st = world.t - t0
        if progress and time.perf_counter() - last_beat > 10:
            last_beat = time.perf_counter()
            print(f"[scenes]   … {st:4.1f}/{scene.seconds:.0f} 秒", flush=True)
        frame_due = world.t >= next_frame
        if frame_due:
            next_frame += 1.0 / fps
        if frame_due and span[0] <= st < span[1]:
            # Third person.
            x, y, _ = world.pose()
            look, dist, az, el = camera_at(scene.shots, st, (x, y))
            rec_w.add(wcam.render(world, look, dist, az, el)[..., ::-1], st - span[0])
            # The robot's camera, YOLO's boxes, the OSD. 15 fps is plenty for it.
            if int(round(st * fps)) % 2 == 0:
                rgb, mask = world.camera()
                if yolo is not None:
                    dets = [Detection(c, p, b) for c, p, b in yolo(rgb)]
                    seen = perceiver.update(dets, world.t, 320, 240, mask)
                    names = {t.cls for t in seen}
                    boxes = [(zh.cls(d.cls), d.conf, d.box, d.cls in names) for d in dets
                             if d.conf >= cfg.perception.min_conf
                             and not is_self(d, mask, 240, cfg.perception)]
                    tracks_cam = seen
                show = np.ascontiguousarray(rgb[..., ::-1])
                show[mask] = (show[mask] * 0.5).astype(show.dtype)
                status = Status(
                    zh.mode(world.mode), zh.behaviour(brain.behaviour), zh.mood(brain.mood),
                    brain.energy, getattr(brain.current, "docked", False), None,
                    [zh.cls(t.cls) for t in tracks_cam], "",
                    brain_label="DeepSeek" + (" 思考中…" if director.busy else ""),
                    thought=director.thought)
                rec_c.add(osd.draw(show, status, boxes), st - span[0])
        if world.t >= next_brain:
            next_brain += 0.1
            x, y, yaw = world.pose()
            obstacles.add(world.tof(), world.t, robot_xy=(x, y))
            b = world.body_state()
            seen = true_tracks(world, actors, world.t)
            obs = Observation(t=world.t, tracks=seen, clearance=obstacles.clearance(x, y, yaw),
                              mode=world.mode, speed=math.hypot(b["vx"], b["vy"]),
                              yaw_rate=b["wz"], tilt=b["tilt"], robot_xy=(x, y), yaw=yaw)
            if not scene.free_brain:
                # Only the script decides: the battery cannot run low mid-take.
                brain.energy = max(brain.energy, cfg.needs.sleep_below + 0.05)
            intent = brain.step(obs)
            if intent.trick and world.trick(intent.trick):
                events.append((round(st, 1), f"trick {intent.trick}"))
            if intent.stop_trick:
                world.leave_trick()
            world.command(intent.vx, intent.vy, intent.wz, intent.twist, intent.pitch,
                          intent.roll, intent.height)
            if brain.log and (not events or events[-1][1] != brain.log[-1][1]):
                events.append((round(st, 1), brain.log[-1][1]))
        world.step()
    rec_w.close()
    rec_c.close()
    wcam.close()
    x, y, yaw = world.pose()
    out = dict(scene=scene.name, seconds=round(rec_w.seconds, 1),
               wall_s=round(time.perf_counter() - wall0, 1), end=(round(x, 2), round(y, 2),
                                                                 round(math.degrees(yaw))),
               energy=round(brain.energy, 2), mode=world.mode,
               docked=bool(getattr(brain.current, "docked", False)), events=events)
    world.close()
    return out


def join_spans() -> int:
    """clips/<scene>_<view>.fromNNN.N.mp4 pieces -> clips/<scene>_<view>.mp4."""
    import subprocess

    groups: dict[str, list[Path]] = {}
    for f in sorted(CLIPS.glob("*.from*.mp4")):
        groups.setdefault(f.name.split(".from")[0], []).append(f)
    for base, files in groups.items():
        lst = CLIPS / f"{base}.concat.txt"
        lst.write_text("".join(f"file '{f.name}'\n" for f in files), "utf-8")
        out = CLIPS / f"{base}.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i",
                        str(lst), "-c", "copy", str(out)], check=True)
        lst.unlink()
        for f in files:
            f.unlink()
        print(f"[scenes] 拼好 {out.name}（{len(files)} 段）")
    return 0


def make_yolo(weights: Path, imgsz: int = 480):
    """Synchronous YOLO for offline rendering (no thread: frames wait for it)."""
    try:
        from ultralytics import YOLO
    except ImportError:
        print("[scenes] 没装 ultralytics：跳跳视角里不画识别框")
        return None
    import torch

    model = YOLO(str(weights))
    kw = {"imgsz": imgsz, "verbose": False, "conf": 0.40,
          "device": 0 if torch.cuda.is_available() else "cpu"}

    def run(rgb):
        r = model(rgb[..., ::-1], **kw)[0]
        return [(r.names[int(c)], float(p), tuple(float(v) for v in b))
                for c, p, b in zip(r.boxes.cls.tolist(), r.boxes.conf.tolist(),
                                   r.boxes.xyxy.tolist())]
    return run


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scenes", nargs="*", help="scene names or prefixes (default: all)")
    ap.add_argument("--list", action="store_true", help="list the scenes and exit")
    ap.add_argument("--no-yolo", action="store_true", help="no detector boxes in _cam")
    ap.add_argument("--no-deepseek", action="store_true",
                    help="use the script's own lines instead of asking DeepSeek")
    ap.add_argument("--refresh-thoughts", action="store_true",
                    help="ask DeepSeek for every line again (default: reuse thoughts.json)")
    ap.add_argument("--weights", type=Path, default=PET.parent / "yolo-assets" / "yolo26n.pt")
    ap.add_argument("--size", default="1280x720", help="third-person video size")
    ap.add_argument("--seconds", type=float, default=None, help="cut every take short (testing)")
    ap.add_argument("--span", default=None,
                    help="render only seconds A-B of each take, e.g. 0-8; the simulation still "
                         "runs from the start, so spans join seamlessly (--join)")
    ap.add_argument("--join", action="store_true", help="join the --span pieces and exit")
    ap.add_argument("--fps", type=int, default=FPS, help="frame rate of both videos")
    ap.add_argument("--no-shadows", action="store_true",
                    help="flat lighting: renders much faster on a machine without a GPU")
    ap.add_argument("--preview", action="store_true",
                    help="fast check of a take: 480x270, 10 fps, no shadows; writes *_preview.mp4")
    args = ap.parse_args()

    if args.join:
        return join_spans()
    if args.list:
        for s in SCENES:
            print(f"{s.name:12} {s.seconds:4.0f} s  {s.about}")
        return 0
    chosen = [s for s in SCENES if not args.scenes
              or any(s.name == a or s.name.startswith(a) or a in s.name for a in args.scenes)]
    if not chosen:
        print("没有这个场景；--list 看全部")
        return 2
    thoughts = {} if args.no_deepseek else ask_thoughts(chosen, args.refresh_thoughts)
    yolo = None
    if not args.no_yolo:
        w = args.weights if args.weights.exists() else Path("yolo26n.pt")  # Ultralytics downloads it
        yolo = make_yolo(w)
    size = tuple(int(v) for v in args.size.lower().split("x"))
    report = []
    for s in chosen:
        print(f"[scenes] 录 {s.name}（{s.seconds:.0f} 秒）：{s.about}")
        span = tuple(float(v) for v in args.span.split("-")) if args.span else (0.0, 1e9)
        if args.preview:
            r = record(s, thoughts, yolo=yolo, world_size=(480, 270), seconds=args.seconds,
                       fps=10, shadows=False, suffix="_preview", span=span)
        else:
            r = record(s, thoughts, yolo=yolo, world_size=size, seconds=args.seconds, span=span,
                       fps=args.fps, shadows=not args.no_shadows)
        report.append(r)
        print(f"[scenes]   -> {r['seconds']} 秒视频，用时 {r['wall_s']} 秒；结束在 {r['end']}，"
              f"电量 {r['energy']:.0%}，{'已到桩' if r['docked'] else r['mode']}")
        for t, e in r["events"]:
            print(f"[scenes]      {t:5.1f}s  {e}")
    (CLIPS / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), "utf-8")
    print(f"[scenes] 完成，视频在 {CLIPS}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
