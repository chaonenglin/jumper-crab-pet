"""Obstacle clearance from the dToF, with a short memory.

The dToF is 54 x 42 zones over about 55 x 42 degrees, mounted 0.12 m up and looking
level. Two things make the raw image a poor obstacle map on this robot:

* **Most of the picture is floor.** Each hit is turned into a point in the robot's
  own frame and kept only between `min_height` and `max_height` above the floor,
  so the floor and a table top at 0.45 m both drop out and a chair leg stays.
* **It sees only +/-27 degrees.** Points are kept in a small world-frame memory
  for `memory_s`, so an obstacle the robot has just turned away from is still
  there when it is beside it.

Clearance is then measured in a corridor as wide as the body, ahead, to the
left and to the right. Pure numpy: the host hands in world-frame hit points
and the robot's pose.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .config import Avoidance

#: The body's half length ahead of its centre, to its front-most point.
FRONT_REACH = 0.23
SIDE_REACH = 0.22
BACK_REACH = 0.18


@dataclass
class Clearance:
    front: float = math.inf  # free distance ahead of the nose
    left: float = math.inf   # free distance beside the left side
    right: float = math.inf
    back: float = math.inf
    #: Free distance along headings -90..+90 deg in 15 deg steps, for picking
    #: the most open direction. + is left.
    fan: tuple = ()
    #: The nearest remembered point: distance from the body's centre, and its
    #: direction in the body frame (radians, + left).
    nearest: float = math.inf
    nearest_dir: float = 0.0
    #: Distance from the body's outline (not its centre) to the closest point.
    gap: float = math.inf

    def open_side(self) -> int:
        """+1 if more room to the left, -1 to the right."""
        if self.fan:
            n = len(self.fan) // 2
            left = sum(self.fan[n + 1:])
            right = sum(self.fan[:n])
            return 1 if left >= right else -1
        return 1 if self.left >= self.right else -1


class ObstacleMap:
    def __init__(self, cfg: Avoidance) -> None:
        self.cfg = cfg
        self._pts = np.zeros((0, 2))
        self._stamp = np.zeros(0)

    def add(self, points_w: np.ndarray, now: float, floor_z: float = 0.0,
            robot_xy: tuple[float, float] | None = None) -> None:
        """World-frame hit points [N, 3]; anything outside the height band is dropped.

        With `robot_xy`, points within `keep_near` of the robot never expire: a
        table leg beside the body is out of the dToF's view for as long as it is
        beside it, which is exactly when forgetting it is worst (measured: forgotten
        after 4 s, then rubbed against for 40).
        """
        cfg = self.cfg
        if points_w.size:
            z = points_w[:, 2] - floor_z
            keep = (z > cfg.min_height) & (z < cfg.max_height)
            pts = points_w[keep, :2]
            if len(pts):
                # Thin to one point per 3 cm cell, so memory stays small.
                cells = np.unique(np.round(pts / 0.03).astype(np.int64), axis=0)
                pts = cells * 0.03
                self._pts = np.vstack([self._pts, pts])
                self._stamp = np.concatenate([self._stamp, np.full(len(pts), now)])
        keep = self._stamp > now - cfg.memory_s
        if robot_xy is not None and len(self._pts):
            near = np.hypot(self._pts[:, 0] - robot_xy[0], self._pts[:, 1] - robot_xy[1])
            keep |= near < cfg.keep_near
        self._pts, self._stamp = self._pts[keep], self._stamp[keep]

    def clear(self) -> None:
        self._pts = np.zeros((0, 2))
        self._stamp = np.zeros(0)

    def clearance(self, x: float, y: float, yaw: float, horizon: float = 3.0) -> Clearance:
        """Free distance around a robot at (x, y) facing `yaw`."""
        if not len(self._pts):
            return Clearance(fan=tuple([horizon] * 13))
        c, s = math.cos(yaw), math.sin(yaw)
        d = self._pts - (x, y)
        fx = d[:, 0] * c + d[:, 1] * s     # forward
        fy = -d[:, 0] * s + d[:, 1] * c    # left
        hw = self.cfg.corridor_half_width

        def first(along, across, reach):
            m = (along > 0) & (np.abs(across) < hw)
            return float(along[m].min() - reach) if m.any() else horizon

        fan = []
        for deg in range(-90, 91, 15):
            a = math.radians(deg)
            ca, sa = math.cos(a), math.sin(a)
            along = fx * ca + fy * sa
            across = -fx * sa + fy * ca
            reach = FRONT_REACH * abs(ca) + SIDE_REACH * abs(sa)
            fan.append(max(0.0, first(along, across, reach)))
        r = np.hypot(fx, fy)
        # Gap to the body's outline: the body is a box FRONT_REACH ahead,
        # BACK_REACH behind and SIDE_REACH to each side of its centre.
        ox = np.maximum(0.0, np.maximum(fx - FRONT_REACH, -fx - BACK_REACH))
        oy = np.maximum(0.0, np.abs(fy) - SIDE_REACH)
        gaps = np.hypot(ox, oy)
        g = int(np.argmin(gaps))
        return Clearance(
            gap=float(gaps[g]),
            nearest=float(r[g]),
            nearest_dir=float(math.atan2(fy[g], fx[g])),
            front=max(0.0, first(fx, fy, FRONT_REACH)),
            left=max(0.0, first(fy, fx, SIDE_REACH)),
            right=max(0.0, first(-fy, fx, SIDE_REACH)),
            back=max(0.0, first(-fx, fy, BACK_REACH)),
            fan=tuple(fan),
        )


def guard(vx: float, vy: float, wz: float, cl: Clearance, cfg: Avoidance,
          engaged: bool = False) -> tuple[float, float, float, str]:
    """Bend a command so it does not walk into what `cl` reports.

    Returns the new (vx, vy, wz) and a short reason ('' when untouched). With a
    target `engaged` the robot may close further before stopping, because what
    is straight ahead is often the very thing it is walking up to.
    """
    why = ""
    stop = cfg.approach_stop if engaged else cfg.stop_below
    # Contact: something within `touch_below` of the body's outline, in any
    # direction. Step straight away, without turning (a turn swings a corner).
    if cl.gap < cfg.touch_below and not (engaged and abs(cl.nearest_dir) < 0.5):
        return (-0.10 * math.cos(cl.nearest_dir), -0.10 * math.sin(cl.nearest_dir), 0.0,
                "touching, stepping away")
    # A fast turn with something right beside the body sweeps a corner into it.
    if abs(wz) > cfg.sweep_wz and cl.gap < 2 * cfg.touch_below:
        wz = math.copysign(cfg.sweep_wz, wz)
    if vx > 0:
        if cl.front < stop:
            # Right up against it: stop, and turn away unless walking up to it.
            vx, why = 0.0, "blocked ahead"
            if not engaged:
                wz = cfg.turn_rate * cl.open_side()
        elif cl.front < cfg.slow_below:
            # Close in, slowing to a creep -- but keep coming.
            scale = (cl.front - stop) / (cfg.slow_below - stop)
            vx = min(vx, max(cfg.creep, vx * scale))
            why = "slowing"
    if vx < 0 and cl.back < cfg.back_stop:
        vx, why = 0.0, "blocked behind"
    if vy > 0 and cl.left < cfg.side_stop:
        vy, why = 0.0, "blocked left"
    if vy < 0 and cl.right < cfg.side_stop:
        vy, why = 0.0, "blocked right"
    return vx, vy, wz, why
