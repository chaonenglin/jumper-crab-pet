"""The simulated robot: the official bundle's controller in the room.

What runs is what `play --app` runs -- the bundle's own controller extension and
its ONNX policies, the same contracts and the same FSM -- with two differences:

* **The person is the brain.** The controller is built with `operators=False`, so
  it does not read keys and sticks through each mode's `controls.yaml`; the brain
  hands it a finished command, channel by channel in physical units
  (`set_command_axes`), and presses mode keys (`set_key`) for tricks.
* **The world steps lean.** Under an app the controller builds every observation
  itself, so mjlab's observation, command, reward and termination managers are
  work nobody reads. Skipping them took a tick from 4.8 to 1.5 ms here.

Physics runs at `physics_hz` (400 by default, against the task's 1000): the
locomotion policy tracks the same at 400 (measured: 0.40 m/s commanded -> 0.39,
2.0 rad/s -> 1.85), and at 200 it starts drifting in yaw.
"""

from __future__ import annotations

import contextlib
import io
import json
import math
import os
import sys
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve()
PROJECT = HERE.parents[3]
#: The official KingKongRobotics/jumper checkout. By default it sits next to
#: this repository (<workspace>/jumper and <workspace>/jumper-crab-pet);
#: JUMPER_REPO points somewhere else.
REPO = Path(os.environ.get("JUMPER_REPO") or PROJECT / "jumper").resolve()
BUNDLE = REPO / "out" / "bundle_example" / "jumper"

for p in (REPO, REPO / "rl", REPO / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from .. import zh  # noqa: E402
from ..config import DANCES, GESTURES, STAND_HEIGHT  # noqa: E402
from . import room  # noqa: E402
from .actors import Actors  # noqa: E402

TASK = "jumper.posture"
CAMERA = "robot/onboard"
TOF_CAMERA = "robot/tof"

#: The key that asks the controller for each mode (`controller.toml`). Gestures
#: and the jump are single keys; dances are the same digits with Ctrl held, and
#: a lone Ctrl tap leaves a dance early. Claws are not used.
TRICK_KEYS = {
    "gesture_hello": ("key_1",), "gesture_bow": ("key_2",),
    "gesture_paw": ("key_3",), "gesture_salute": ("key_4",),
    "dance_crab": ("key_left_ctrl", "key_1"), "dance_brazilian": ("key_left_ctrl", "key_2"),
    "dance_maze": ("key_left_ctrl", "key_3"), "dance_dream_wings": ("key_left_ctrl", "key_4"),
    "jump": ("key_space",),
}
LEAVE_KEYS = ("key_left_ctrl",)


def decode_segmentation(ids: np.ndarray, segid_to_geom: np.ndarray,
                        segid_to_type: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """An ID-colour image [h, w, 3] -> (geom id, object type) per pixel.

    Same mapping as `mujoco.Renderer`'s segmentation, except that an ID beyond
    the table -- a colour blended at an anti-aliased edge -- reads as background
    (-1) instead of raising.
    """
    seg = (ids[..., 0].astype(np.int64) + ids[..., 1].astype(np.int64) * 256
           + ids[..., 2].astype(np.int64) * 65536)
    seg[(seg < 0) | (seg >= len(segid_to_geom))] = 0  # 0 is background
    return segid_to_geom[seg], segid_to_type[seg]


def _patched_extension(load):
    """`_load_extension`, with `Fsm` built without its own operators."""

    def wrapper(bundle, manifest):
        mod, origin = load(bundle, manifest)

        class Ext:
            def __getattr__(self, name):
                return getattr(mod, name)

            def Fsm(self, *args, **kwargs):  # noqa: N802 - the extension's name
                kwargs["operators"] = False
                return mod.Fsm(*args, **kwargs)

        return Ext(), origin

    return wrapper


class World:
    def __init__(self, *, physics_hz: float = 400.0, cam_w: int = 320, cam_h: int = 240,
                 actors: bool = True, seed: int | None = None, viewer: bool = False,
                 bundle: Path = BUNDLE, start: tuple[float, float, float] | None = None) -> None:
        import torch

        import mjrl.app_play as ap
        import tasks
        from mjlab.envs import ManagerBasedRlEnv
        from mjlab.rl import RslRlVecEnvWrapper
        from mjrl.backend import resolve
        from mjrl.backend.select import use_backend

        self.torch = torch
        self.app = ap.open_app(bundle)
        cfg = tasks.load_env_cfg(TASK, play=True)
        # The task's dToF is a 2268-ray sensor through mjlab's pipeline; this world
        # casts its own from the same camera (`tof()`), only when the brain asks.
        cfg.scene.sensors = tuple(s for s in (cfg.scene.sensors or ()) if s.name != "tof")
        cfg.sim.mujoco.timestep = 1.0 / physics_hz
        ap.step_the_world_at(cfg, self.app.control_hz)
        ap.leave_falls_to_the_app(cfg, self.app)
        previous = cfg.scene.spec_fn

        def with_room(spec):
            if previous is not None:
                previous(spec)
            room.add_room(spec)

        cfg.scene.spec_fn = with_room
        cfg.scene.num_envs = 1
        # Start in the open middle of the room, or where `start` (x, y, yaw in
        # radians) says -- the staged video scenes place the robot this way, so
        # it stands up where the shot needs it instead of being moved mid-stride.
        sx, sy, syaw = start if start is not None else (0.0, 0.0, 0.0)
        robot_cfg = cfg.scene.entities["robot"]
        robot_cfg.init_state.pos = (sx, sy, 0.13)
        robot_cfg.init_state.rot = (math.cos(syaw / 2), 0.0, 0.0, math.sin(syaw / 2))
        # No random pushes or resets: a pet in a room is left alone.
        for name in ("push_robot", "reset_base"):
            cfg.events.pop(name, None)
        cfg.episode_length_s = 1e9

        res = resolve(backend="native", device="cpu", num_envs=1, cpu_threads=1,
                      strip_visual=False, training=False)
        use_backend(res)
        self.env = ManagerBasedRlEnv(cfg=cfg, device=res.device)
        self.wrapped = RslRlVecEnvWrapper(self.env)

        ap._load_extension = _patched_extension(ap._load_extension)
        with contextlib.redirect_stdout(io.StringIO()):
            self.player = ap.AppPlayer(self.app, self.wrapped, pad=None)
        self.player._person = lambda now: None  # the brain is the person
        self.fsm = self.player.fsm
        self.transitions: list[str] = []

        # `AppPlayer._report` drains the controller's log and prints it; keep the
        # lines for the status display instead.
        def report() -> None:
            for at, src, dst, _rule, why in self.fsm.take_log():
                self.transitions.append(
                    f"{at / 1e6:7.2f}s  {zh.mode(src)} -> {zh.mode(dst)}  ({why})")
            del self.transitions[:-20]

        self.player._report = report

        self.sim = self.env.sim
        self.m: mujoco.MjModel = self.sim.mj_model
        self.d: mujoco.MjData = self.sim._datas[0]
        self.robot = self.env.scene["robot"]
        self.dt = float(self.env.step_dt)
        self.t = 0.0
        self._tick = 0
        self._step_us = round(self.dt * 1e6)
        self._keys_down: set[str] = set()
        self._key_release: list[tuple[float, str]] = []

        self.actors = Actors(seed, cat=actors, visitor=actors)
        self._mocap = {}
        for name in ("actor_cat", "actor_person"):
            bid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, name)
            if bid >= 0 and self.m.body_mocapid[bid] >= 0:
                self._mocap[name] = int(self.m.body_mocapid[bid])
        self._mocap_buf = self.sim.data.numpy("mocap_pos"), self.sim.data.numpy("mocap_quat")

        root = self.m.body_rootid
        self._robot_root = int(root[self.m.body("robot/base_link").id])
        self._geom_is_robot = root[self.m.geom_bodyid] == self._robot_root

        self.cam_w, self.cam_h = cam_w, cam_h
        self._renderer = None
        self._tof_rays = None
        self.viewer = None
        if viewer:
            self._open_viewer()
        self.env.reset()
        if start is not None:
            # The native backend's reset is `mj_resetData`, which puts the free
            # joint back at the model's qpos0 -- the origin -- and with
            # `reset_base` gone nothing applies `init_state`. Write it here.
            st = self.robot.data.default_root_state.clone()
            st[:, 7:] = 0.0
            self.robot.write_root_state_to_sim(st)
        self._apply_actors()
        self.sim.forward()

    # ── the controller ────────────────────────────────────────────────────

    def command(self, vx=0.0, vy=0.0, wz=0.0, twist=0.0, pitch=0.0, roll=0.0,
                height=STAND_HEIGHT) -> None:
        names = ["lin_vel_x", "lin_vel_y", "ang_vel_z", "twist", "pitch", "roll", "height"]
        vals = [vx, vy, wz, twist, pitch, roll, height]
        self.fsm.set_command_axes(names, [float(v) for v in vals], self._now())

    def press(self, keys: tuple[str, ...], hold_s: float = 0.06) -> None:
        """Press keys together and let go after `hold_s` (a toggle reads the press)."""
        for k in keys:
            self.fsm.set_key(k, True, self._now())
            self._key_release.append((self.t + hold_s, k))

    def trick(self, mode: str) -> bool:
        if mode not in TRICK_KEYS:
            return False
        if self.mode != "locomotion":
            return False
        self.press(TRICK_KEYS[mode])
        return True

    def leave_trick(self) -> None:
        if self.mode in DANCES:
            self.press(LEAVE_KEYS, hold_s=0.08)

    @property
    def mode(self) -> str:
        return self.fsm.mode

    def _now(self) -> int:
        return self._tick * self._step_us

    # ── stepping ──────────────────────────────────────────────────────────

    def step(self) -> None:
        """One control tick: the controller, then the physics."""
        for at, k in list(self._key_release):
            if self.t >= at:
                self.fsm.set_key(k, False, self._now())
                self._key_release.remove((at, k))
        a = self.player(None)
        env, am = self.env, self.env.action_manager
        am.process_action(a)
        for _ in range(env.cfg.decimation):
            am.apply_action()
            env.scene.write_data_to_sim()
            self.sim.step()
            env.scene.update(dt=env.physics_dt)
        self._tick += 1
        self.t = self._tick * self.dt
        self._apply_actors()
        self.sim.forward()

    def _apply_actors(self) -> None:
        if not self._mocap:
            return
        x, y = self.pose()[:2]
        poses = self.actors.update(self.t, self.dt, (x, y))
        pos, quat = self._mocap_buf
        for name, mid in self._mocap.items():
            p = poses.get(name)
            if p is None:
                continue
            pos[0, mid] = p[:3]
            quat[0, mid] = p[3:]

    # ── state ─────────────────────────────────────────────────────────────

    def pose(self) -> tuple[float, float, float]:
        """x, y, yaw of the base."""
        d = self.robot.data
        x, y = (float(v) for v in d.root_link_pos_w[0, :2])
        w, qx, qy, qz = (float(v) for v in d.root_link_quat_w[0])
        yaw = math.atan2(2 * (w * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
        return x, y, yaw

    def body_state(self) -> dict:
        d = self.robot.data
        g = d.projected_gravity_b[0]
        return dict(
            z=float(d.root_link_pos_w[0, 2]),
            vx=float(d.root_link_lin_vel_b[0, 0]),
            vy=float(d.root_link_lin_vel_b[0, 1]),
            wz=float(d.root_link_ang_vel_b[0, 2]),
            tilt=float(math.acos(max(-1.0, min(1.0, -float(g[2]))))),
        )

    # ── sensors ───────────────────────────────────────────────────────────

    def _cam_option(self) -> mujoco.MjvOption:
        opt = mujoco.MjvOption()
        opt.geomgroup[:] = 0
        for g in (0, 2, 3):
            opt.geomgroup[g] = 1
        return opt

    def camera(self) -> tuple[np.ndarray, np.ndarray]:
        """The onboard camera: RGB [h, w, 3] uint8 and a mask of the robot's own pixels.

        The mask comes from a segmentation pass and is what the perception layer
        uses to throw away the claws.
        """
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.m, self.cam_h, self.cam_w)
            self._opt = self._cam_option()
            self._cam_id = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_CAMERA, CAMERA)
        r = self._renderer
        r.update_scene(self.d, camera=self._cam_id, scene_option=self._opt)
        # The scene asks for an 8192 x 8192 shadow map and floor reflections, which
        # is what made one 320 x 240 frame cost 234 ms (78 without shadows, 35 without
        # reflections too). A detector needs neither.
        r.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
        r.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
        rgb = r.render().copy()
        # The segmentation pass, decoded here rather than by `Renderer.render()`:
        # on a GPU with anti-aliasing the edges of geoms blend their ID colours,
        # and a blended colour decodes to an ID no geom has. MuJoCo's own decoder
        # indexes a table with it and raises IndexError (seen: id 391 against a
        # table of 384) -- which a room with more geoms hits within seconds.
        scn = r.scene
        scn.flags[mujoco.mjtRndFlag.mjRND_SEGMENT] = True
        scn.flags[mujoco.mjtRndFlag.mjRND_IDCOLOR] = True
        if r._gl_context:
            r._gl_context.make_current()
        mujoco.mjr_render(r._rect, scn, r._mjr_context)
        ids = np.empty((self.cam_h, self.cam_w, 3), dtype=np.uint8)
        mujoco.mjr_readPixels(ids, None, r._rect, r._mjr_context)
        scn.flags[mujoco.mjtRndFlag.mjRND_SEGMENT] = False
        scn.flags[mujoco.mjtRndFlag.mjRND_IDCOLOR] = False
        n = scn.ngeom
        geom = np.full(n + 1, -1, dtype=np.int32)
        kind = np.full(n + 1, -1, dtype=np.int32)
        for g in scn.geoms[:n]:
            if g.segid >= 0:
                geom[g.segid + 1], kind[g.segid + 1] = g.objid, g.objtype
        gid, typ = decode_segmentation(ids[::-1], geom, kind)
        mask = np.zeros(gid.shape, dtype=bool)
        hit = (typ == int(mujoco.mjtObj.mjOBJ_GEOM)) & (gid >= 0)
        mask[hit] = self._geom_is_robot[gid[hit]]
        return rgb, mask

    def tof(self, max_range: float = 3.0) -> np.ndarray:
        """The dToF: world-frame hit points [N, 3] from its 54 x 42 zones.

        One ray per zone through the zone centre, from the model's `tof` camera, as
        `tasks/jumper/common/tof.py` builds them. Cast against groups 0 (room) and
        4 (actors), so the robot never sees itself.
        """
        m, d = self.m, self.d
        cam = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, TOF_CAMERA)
        if self._tof_rays is None:
            w, h = (int(v) for v in m.cam_resolution[cam])
            ss, f = m.cam_sensorsize[cam], m.cam_intrinsic[cam][:2]
            hx, hy = ss[0] / (2 * f[0]), ss[1] / (2 * f[1])
            u = ((np.arange(w) + 0.5) / w * 2 - 1) * hx
            v = (1 - (np.arange(h) + 0.5) / h * 2) * hy
            uu, vv = np.meshgrid(u, v)
            dirs = np.stack([uu, vv, -np.ones_like(uu)], -1).reshape(-1, 3)
            self._tof_rays = dirs / np.linalg.norm(dirs, axis=1, keepdims=True)
            self._tof_groups = np.array([1, 0, 0, 0, 1, 0], dtype=np.uint8)
            n = len(self._tof_rays)
            self._tof_dist = np.zeros(n)
            self._tof_gid = np.zeros(n, dtype=np.int32)
        R = d.cam_xmat[cam].reshape(3, 3)
        vec = (self._tof_rays @ R.T).astype(np.float64)
        pnt = d.cam_xpos[cam].astype(np.float64).copy()
        mujoco.mj_multiRay(m, d, pnt, vec.reshape(-1), self._tof_groups, 1, -1,
                           self._tof_gid, self._tof_dist, None, len(vec), max_range)
        ok = (self._tof_dist > 0) & (self._tof_dist < max_range)
        #: The last frame as the sensor reports it, for the dToF view: range per
        #: zone (m, inf where nothing within range), rows top to bottom.
        w, h = (int(v) for v in m.cam_resolution[cam])
        rng_ = np.where(ok, self._tof_dist, np.inf)
        self.tof_image = rng_.reshape(h, w)
        return pnt + vec[ok] * self._tof_dist[ok, None]

    # ── the window ────────────────────────────────────────────────────────

    def _open_viewer(self) -> None:
        try:
            from mjrl.viewer.live import LiveViewer, no_display_reason

            why = no_display_reason()
            if why:
                print(f"[pet] 没有显示器（{why}），不开窗口运行")
                return
            self.viewer = LiveViewer(self.sim, fps=30.0).start()
        except Exception as error:  # noqa: BLE001 - the window is not the pet
            print(f"[pet] 窗口打不开（{type(error).__name__}: {error}），不开窗口运行")
            self.viewer = None

    def close(self) -> None:
        if self.viewer is not None:
            self.viewer.stop()
        if self._renderer is not None:
            self._renderer.close()
        self.env.close()
        self.app.close()


__all__ = ["World", "TRICK_KEYS", "GESTURES", "DANCES", "BUNDLE", "json"]
