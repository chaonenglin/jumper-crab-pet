"""What the dToF sees, drawn: the 54x42 range image, and a map of the
obstacle memory around the body with the avoidance zones.

    left   the sensor's frame, near = warm, far = cool, black = nothing in range;
           the band of zones the guard counts as obstacles (2.5-30 cm above the
           floor) is not marked here -- the floor fills the lower rows.
    right  top-down, robot-centred, nose up: remembered obstacle points (fresh
           ones bright, old ones dim), the body outline, the field of view, the
           slow zone and the stop zone ahead, and the nearest point.

Pure numpy + Pillow; the host hands in the range image, the ObstacleMap and
the pose. Returns a BGR image for OpenCV.
"""

from __future__ import annotations

import math

import numpy as np
from PIL import Image, ImageDraw

from ..avoid import BACK_REACH, FRONT_REACH, SIDE_REACH, Clearance, ObstacleMap
from ..config import Avoidance

HFOV = math.radians(55.0)


def _turbo(u: np.ndarray) -> np.ndarray:
    """0..1 -> RGB, a turbo-like ramp (near red, far blue), no matplotlib."""
    u = np.clip(u, 0, 1)[..., None]
    stops = np.array([[0.19, 0.07, 0.23], [0.16, 0.47, 0.96], [0.12, 0.85, 0.75],
                      [0.65, 0.98, 0.24], [0.98, 0.73, 0.21], [0.89, 0.24, 0.08],
                      [0.48, 0.02, 0.01]])
    x = u * (len(stops) - 1)
    i = np.clip(np.floor(x).astype(int), 0, len(stops) - 2)
    f = x - i
    return stops[i[..., 0]] * (1 - f) + stops[i[..., 0] + 1] * f


class TofView:
    def __init__(self, cfg: Avoidance, font=None, scale: float = 1.0) -> None:
        self.cfg = cfg
        self.font = font
        self.k = scale

    def range_image(self, rng: np.ndarray, w: int, h: int, max_m: float = 1.5) -> Image.Image:
        """Linear 0 (red) to `max_m` (blue): the range where avoidance happens."""
        u = 1 - np.clip(rng, 0, max_m) / max_m  # near -> 1
        rgb = (_turbo(u) * 255).astype(np.uint8)
        rgb[~np.isfinite(rng)] = (12, 12, 16)
        return Image.fromarray(rgb).resize((w, h), Image.NEAREST)

    def map_image(self, om: ObstacleMap, pose, now: float, cl: Clearance, size: int,
                  radius_m: float = 1.2) -> Image.Image:
        cfg = self.cfg
        x, y, yaw = pose
        img = Image.new("RGB", (size, size), (14, 15, 20))
        d = ImageDraw.Draw(img)
        px_m = size / (2 * radius_m)
        cx, cy = size / 2, size * 0.62  # the robot a little below centre, nose up

        def to_px(fx, fy):  # body frame (forward, left) -> image
            return cx - fy * px_m, cy - fx * px_m

        # Grid rings every 0.5 m.
        for r in (0.5, 1.0):
            d.ellipse((cx - r * px_m, cy - r * px_m, cx + r * px_m, cy + r * px_m),
                      outline=(40, 42, 52))
        # Field of view.
        nose = to_px(FRONT_REACH, 0)
        for sgn in (-1, 1):
            a = sgn * HFOV / 2
            d.line((*nose, *to_px(FRONT_REACH + 3 * math.cos(a), 3 * math.sin(a))),
                   fill=(55, 60, 80))
        # Zones ahead of the nose, across the corridor: slow (amber outline) and
        # stop (red, filled) -- outlined so the points inside stay visible.
        hw = cfg.corridor_half_width
        x0, y0 = to_px(FRONT_REACH + cfg.slow_below, hw)
        x1, y1 = to_px(FRONT_REACH, -hw)
        d.rectangle((x0, y0, x1, y1), outline=(150, 115, 30), width=1)
        x0, y0 = to_px(FRONT_REACH + cfg.stop_below, hw)
        d.rectangle((x0, y0, x1, y1), fill=(110, 28, 28))
        # Remembered points, in the body frame, brighter when fresh.
        pts, stamps = om._pts, om._stamp
        if len(pts):
            c, s = math.cos(yaw), math.sin(yaw)
            dd = pts - (x, y)
            fx = dd[:, 0] * c + dd[:, 1] * s
            fy = -dd[:, 0] * s + dd[:, 1] * c
            age = np.clip((now - stamps) / max(cfg.memory_s, 1e-6), 0, 1)
            keep = (np.abs(fx) < radius_m * 1.4) & (np.abs(fy) < radius_m)
            for a, b, g in zip(fx[keep], fy[keep], age[keep]):
                u, v = to_px(a, b)
                lum = int(255 - 170 * g)
                d.rectangle((u - 1.5, v - 1.5, u + 1.5, v + 1.5), fill=(lum, lum, lum))
        # The body outline.
        d.rectangle((*to_px(FRONT_REACH, SIDE_REACH), *to_px(-BACK_REACH, -SIDE_REACH)),
                    outline=(255, 112, 67), width=max(1, round(2 * self.k)))
        d.polygon([to_px(FRONT_REACH - 0.02, 0.05), to_px(FRONT_REACH - 0.02, -0.05),
                   to_px(FRONT_REACH + 0.03, 0)], fill=(255, 112, 67))
        # The nearest point and the gap to it.
        if math.isfinite(cl.nearest):
            a = cl.nearest_dir
            u, v = to_px(cl.nearest * math.cos(a), cl.nearest * math.sin(a))
            d.ellipse((u - 5, v - 5, u + 5, v + 5), outline=(255, 230, 80), width=2)
        return img

    def draw(self, rng: np.ndarray, om: ObstacleMap, pose, now: float, cl: Clearance,
             height: int = 480) -> np.ndarray:
        """Range image on top, map below, labels; BGR, `height` tall."""
        k = height / 480
        w = round(260 * k)
        ri_h = round(w * 42 / 54)
        panel = Image.new("RGB", (w, height), (8, 8, 12))
        if rng is not None:
            panel.paste(self.range_image(rng, w, ri_h), (0, 0))
        map_h = height - ri_h - round(28 * k)
        panel.paste(self.map_image(om, pose, now, cl, min(w, map_h)).resize((w, map_h)),
                    (0, ri_h + round(28 * k)))
        d = ImageDraw.Draw(panel)
        f = self.font
        front = cl.front if math.isfinite(cl.front) else float("inf")
        gap = cl.gap if math.isfinite(cl.gap) else float("inf")
        txt = (f"dToF 54×42   前方 {front * 100:.0f} cm   最近 {gap * 100:.0f} cm"
               if math.isfinite(front) and math.isfinite(gap) else "dToF 54×42   前方空旷")
        d.text((round(8 * k), ri_h + round(5 * k)), txt, font=f, fill=(230, 230, 235))
        return np.ascontiguousarray(np.asarray(panel)[..., ::-1])
