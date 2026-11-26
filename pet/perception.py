"""Detector boxes -> stable tracks the brain can react to.

## The claws are not an umbrella

The onboard camera sits between the two front claws, 17 mm above the floor, and
both claws fill the bottom corners of every frame (about 10% of the pixels at the
standing pose, more when a gesture lifts an arm). YOLO reads the red-and-white
shells as `umbrella`, sometimes `kite`. Three filters, cheapest first:

1. **Self mask.** Where the host can say which pixels are the robot -- MuJoCo's
   segmentation in simulation; on the robot, a mask from forward kinematics or a
   fixed image of the claws at the home pose -- a box mostly covering those pixels
   is dropped, whatever its class.
2. **Look-alike rule.** A class on `self_lookalikes` touching the bottom of the
   frame with even a little overlap is dropped. Catches the frames where the mask
   lags an arm in motion.
3. **Persistence.** Nothing reaches the brain until it has been seen in
   `confirm_hits` of the last `confirm_window` detector frames.

Pure numpy; the host hands in plain tuples.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .config import Perception


@dataclass(frozen=True)
class Detection:
    """One detector box, in pixels."""

    cls: str
    conf: float
    box: tuple[float, float, float, float]  # x1, y1, x2, y2


@dataclass
class Track:
    """A class the pet has been seeing, smoothed."""

    cls: str
    conf: float
    #: Bearing in radians, + to the robot's left (counter-clockwise).
    bearing: float
    #: Fraction of the frame the box covers; a proxy for closeness.
    area: float
    #: Box bottom, 0 at the top of the frame and 1 at the bottom.
    bottom: float
    first_seen: float
    last_seen: float
    #: Smoothed growth of `area`, per second. Large and positive: coming at us.
    growth: float = 0.0
    hits: deque = field(default_factory=lambda: deque(maxlen=8))

    @property
    def confirmed(self) -> bool:
        return self._confirmed

    _confirmed: bool = False


def self_overlap(box, self_mask: np.ndarray | None) -> float:
    """Fraction of `box` covered by robot pixels. 0 without a mask."""
    if self_mask is None:
        return 0.0
    h, w = self_mask.shape[:2]
    x1, y1, x2, y2 = box
    x1, x2 = max(0, int(x1)), min(w, int(math.ceil(x2)))
    y1, y2 = max(0, int(y1)), min(h, int(math.ceil(y2)))
    if x2 <= x1 or y2 <= y1:
        return 0.0
    return float(self_mask[y1:y2, x1:x2].mean())


def is_self(det: Detection, self_mask: np.ndarray | None, frame_h: int, cfg: Perception) -> bool:
    """Is this box the robot looking at its own claws?"""
    overlap = self_overlap(det.box, self_mask)
    if overlap >= cfg.self_overlap_reject:
        return True
    if det.cls in cfg.self_lookalikes:
        touches_bottom = det.box[3] >= 0.80 * frame_h
        if touches_bottom and (self_mask is None or overlap >= cfg.self_lookalike_overlap):
            return True
    return False


class Perceiver:
    """Keeps one track per class (the brain cares about "a cat", not which cat)."""

    def __init__(self, cfg: Perception) -> None:
        self.cfg = cfg
        self.tracks: dict[str, Track] = {}
        self._frames = 0
        #: Counts of what the self filter dropped, for the status line.
        self.rejected: dict[str, int] = {}

    def update(self, detections: list[Detection], now: float, frame_w: int, frame_h: int,
               self_mask: np.ndarray | None = None) -> list[Track]:
        """Feed one detector frame; returns the confirmed, currently visible tracks."""
        cfg = self.cfg
        self._frames += 1
        half_w = math.tan(math.radians(cfg.fovy_deg) / 2) * frame_w / frame_h
        best: dict[str, Detection] = {}
        for det in detections:
            if det.conf < cfg.min_conf:
                continue
            if is_self(det, self_mask, frame_h, cfg):
                self.rejected[det.cls] = self.rejected.get(det.cls, 0) + 1
                continue
            if det.cls not in best or det.conf > best[det.cls].conf:
                best[det.cls] = det

        seen_now = set()
        for cls, det in best.items():
            x1, y1, x2, y2 = det.box
            # Pinhole: the column's angle off the optical axis. Image right is the
            # robot's right, which is clockwise, so the sign flips.
            u = ((x1 + x2) / 2 / frame_w) * 2 - 1
            bearing = -math.atan(u * half_w)
            area = max(0.0, (x2 - x1) * (y2 - y1)) / (frame_w * frame_h)
            bottom = y2 / frame_h
            t = self.tracks.get(cls)
            if t is None or now - t.last_seen > cfg.lost_after_s:
                t = Track(cls, det.conf, bearing, area, bottom, now, now)
                self.tracks[cls] = t
            else:
                a = cfg.smoothing
                dt = max(now - t.last_seen, 1e-3)
                rate = (area - t.area) / max(t.area, 1e-3) / dt
                t.growth = a * t.growth + (1 - a) * rate
                t.bearing = a * t.bearing + (1 - a) * bearing
                t.area = a * t.area + (1 - a) * area
                t.bottom = bottom
                t.conf = max(det.conf, a * t.conf)
                t.last_seen = now
            t.hits.append(self._frames)
            seen_now.add(cls)

        visible = []
        for cls, t in list(self.tracks.items()):
            if now - t.last_seen > cfg.lost_after_s:
                del self.tracks[cls]
                continue
            recent = sum(1 for f in t.hits if f > self._frames - cfg.confirm_window)
            if recent >= cfg.confirm_hits:
                t._confirmed = True
            if t._confirmed and cls in seen_now or (t._confirmed and now - t.last_seen < 0.5):
                visible.append(t)
        return visible
