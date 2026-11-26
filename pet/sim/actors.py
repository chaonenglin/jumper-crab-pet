"""A cat that wanders the room and a person who walks in now and then.

Both are photographs on billboards (mocap bodies) that turn to face the robot,
the way a person or a cat mostly would -- a photo seen edge-on is nothing to a
detector. Their movement is deliberately simple; what matters is that the pet
meets things that come and go, not that they walk convincingly.
"""

from __future__ import annotations

import math
import random

import numpy as np

from . import room


class Actor:
    def __init__(self, name: str, rng: random.Random, speed: float) -> None:
        self.name = name
        self.rng = rng
        self.speed = speed
        self.x, self.y = 0.0, 0.0
        self.present = False
        self.goal = None
        self.wait_until = 0.0

    def _pick_goal(self) -> tuple[float, float]:
        for _ in range(50):
            gx = self.rng.uniform(-room.ROOM_HALF + 0.4, room.ROOM_HALF - 0.4)
            gy = self.rng.uniform(-room.ROOM_HALF + 0.4, room.ROOM_HALF - 0.4)
            if room.free(gx, gy, 0.35):
                return gx, gy
        return 0.0, 0.0

    def _walk(self, t: float, dt: float, robot_xy) -> None:
        if t < self.wait_until:
            return
        if self.goal is None:
            self.goal = self._pick_goal()
        dx, dy = self.goal[0] - self.x, self.goal[1] - self.y
        d = math.hypot(dx, dy)
        if d < 0.05:
            self.goal = None
            self.wait_until = t + self.rng.uniform(3, 9)
            return
        step = min(d, self.speed * dt)
        nx, ny = self.x + dx / d * step, self.y + dy / d * step
        # Keep a little distance from the robot rather than walking through it.
        if math.hypot(nx - robot_xy[0], ny - robot_xy[1]) < 0.42:
            self.goal = None
            self.wait_until = t + self.rng.uniform(1, 3)
            return
        if room.free(nx, ny, 0.2):
            self.x, self.y = nx, ny
        else:
            self.goal = None

    def pose(self, robot_xy) -> np.ndarray:
        """[x, y, z, qw, qx, qy, qz]; off under the floor when not present."""
        if not self.present:
            return np.array([0, 0, -5, 1, 0, 0, 0], dtype=float)
        face = math.atan2(robot_xy[1] - self.y, robot_xy[0] - self.x)
        # The billboard is built facing +x; turning the body turns it.
        half = face / 2
        return np.array([self.x, self.y, 0.0, math.cos(half), 0, 0, math.sin(half)])

    def update(self, t: float, dt: float, robot_xy) -> None:
        raise NotImplementedError


class Cat(Actor):
    """Always in the room; strolls, sits, strolls."""

    def __init__(self, rng):
        super().__init__("actor_cat", rng, speed=0.22)
        self.present = True
        self.x, self.y = 1.2, 0.9

    def update(self, t, dt, robot_xy):
        self._walk(t, dt, robot_xy)


class Visitor(Actor):
    """Comes in through the door (east wall), looks around, leaves."""

    DOOR = room.DOOR

    def __init__(self, rng):
        super().__init__("actor_person", rng, speed=0.35)
        self.next_visit = rng.uniform(25, 45)
        self.leave_at = 0.0

    def update(self, t, dt, robot_xy):
        if not self.present:
            if t >= self.next_visit:
                self.present = True
                self.x, self.y = self.DOOR
                self.goal = None
                self.leave_at = t + self.rng.uniform(25, 40)
            return
        if t >= self.leave_at and self.goal != self.DOOR:
            self.goal = self.DOOR
            self.wait_until = 0.0
        self._walk(t, dt, robot_xy)
        if self.goal is None and t >= self.leave_at:
            # Reached the door.
            self.present = False
            self.next_visit = t + self.rng.uniform(40, 80)


class Actors:
    def __init__(self, seed: int | None, cat: bool = True, visitor: bool = True) -> None:
        rng = random.Random(None if seed is None else seed + 1)
        self.items: list[Actor] = []
        if cat:
            self.items.append(Cat(rng))
        if visitor:
            self.items.append(Visitor(rng))

    def update(self, t: float, dt: float, robot_xy) -> dict[str, np.ndarray]:
        out = {}
        for a in self.items:
            a.update(t, dt, robot_xy)
            out[a.name] = a.pose(robot_xy)
        return out
