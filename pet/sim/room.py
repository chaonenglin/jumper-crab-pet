"""A living room for the pet: 6 x 6 m, a sofa corner facing a TV, a dining table,
a bookshelf, plants, the charging dock, and two actors.

Added to the task's scene through `SceneCfg.spec_fn`, so the robot, the ground and
the physics are exactly the task's.

## Geom groups, and why each thing is in the one it is in

    0  furniture                    collides, drawn by both, seen by the dToF
    1  the robot's hulls            collides, not drawn, not seen by the dToF
    2  floor, rug, decoration,      drawn by both; no collision, not seen by the dToF
       actors' photos, robot mesh
    3  full-height walls, ceiling,  drawn by the onboard camera only
       window, door, wall pictures
    4  walls' collision, actors'    seen by the dToF only, never drawn
       bodies

The onboard camera draws 0, 2, 3 and the dToF casts against 0 and 4. The live
viewer draws 0-2 (it turns 1 off itself, as collision only), so it shows a doll's
house -- walls cut down to `CUTAWAY_H`, no ceiling -- while the robot's camera
sees a closed room. Each cut-down wall sits inside its full-height twin, so the
camera never sees it.

## Textures

`MjSpec.add_material(textures=[...])` puts a texture in the role slot that is
never sampled (see yolo-camera-demo/README.md); naming the RGB role explicitly,
`material.textures[mjTEXROLE_RGB] = name`, is the fix. The floor, the rug, the
dock's pad, the TV picture and the window view are painted here with numpy from
a fixed seed, so every run has the same room.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from ..config import Dock

ASSETS = Path(__file__).resolve().parents[2] / "assets"

ROOM_HALF = 3.0   # a 6 x 6 m room
WALL_H = 2.4      # floor to ceiling
WALL_T = 0.06     # half the wall thickness
CUTAWAY_H = 0.32  # how much of the walls the viewer draws
#: Furniture footprints (x, y, half_x, half_y) -- the actors use these to keep out.
FOOTPRINTS: list[tuple[float, float, float, float]] = []

#: The dock's place comes from `config.Dock`, which the brain walks to.
DOCK = Dock()
#: Just inside the door on the east wall, where a visitor appears.
DOOR = (2.55, -1.90)

#: Keyword sets for `_Room.geom`: decoration drawn everywhere and touched by
#: nothing, and things only the onboard camera draws.
DECOR = dict(group=2, collide=False)
CAM = dict(group=3, collide=False)


@dataclass(frozen=True)
class Picture:
    """A photograph or a print: a textured plane, with a frame behind it."""

    name: str
    #: a file in `assets/`, or "art:<seed>" for a print painted here
    image: str
    pos: tuple[float, float, float]  # centre of the picture
    facing: float  # direction its face looks, radians about +z
    half: tuple[float, float]  # half width, half height, metres
    frame: float = 0.03  # frame border, metres
    #: Leaning on the floor (drawn everywhere, its frame an obstacle), or hung
    #: on a wall above the cut-away (drawn by the onboard camera only).
    on_floor: bool = True


#: Hung pictures sit 2 cm off the wall: at 5 cm the earlier demo saw depth
#: fighting with the wall behind.
PICTURES = (
    # A framed print of a man with a camera, leaning against the TV wall: a
    # "person" that never moves, so the pet habituates to it.
    Picture("photo_person", "camera.png", (0.30, ROOM_HALF - 0.045, 0.31), -math.pi / 2,
            (0.28, 0.28)),
    # A photo of a coffee cup propped against a plant pot, at the robot's eye level.
    Picture("photo_cup", "coffee.png", (0.55, -2.535, 0.16), math.pi / 2, (0.21, 0.14),
            frame=0.02),
    Picture("art_west", "art:3", (-ROOM_HALF + 0.02, 1.78, 1.45), 0.0, (0.42, 0.32),
            on_floor=False),
    Picture("art_south", "art:8", (-1.0, -ROOM_HALF + 0.02, 1.40), math.pi / 2,
            (0.36, 0.27), on_floor=False),
)

#: Actors: (body name, image, half width, half height). Their pose is a mocap pose
#: written every step; `actors.py` decides where they go.
ACTORS = (
    ("actor_cat", "chelsea.png", 0.30, 0.20),
    ("actor_person", "astronaut.png", 0.36, 0.36),
)

#: name -> (rgb, specular, shininess, emission). Fabric and paint stay matte;
#: lacquer, glass and metal shine.
PALETTE: dict[str, tuple[tuple[float, float, float], float, float, float]] = {
    "wall": ((0.93, 0.90, 0.85), 0.03, 0.05, 0.0),
    "wall_accent": ((0.62, 0.70, 0.62), 0.03, 0.05, 0.0),
    "ceiling": ((0.97, 0.97, 0.96), 0.0, 0.0, 0.0),
    "trim": ((0.97, 0.96, 0.94), 0.25, 0.4, 0.0),
    "outside": ((0.82, 0.81, 0.78), 0.02, 0.05, 0.0),
    "oak": ((0.76, 0.57, 0.38), 0.20, 0.30, 0.0),
    "walnut": ((0.40, 0.26, 0.17), 0.20, 0.30, 0.0),
    "lacquer": ((0.95, 0.94, 0.92), 0.35, 0.60, 0.0),
    "black": ((0.07, 0.07, 0.08), 0.45, 0.70, 0.0),
    "metal": ((0.13, 0.13, 0.14), 0.55, 0.70, 0.0),
    "brass": ((0.80, 0.64, 0.35), 0.70, 0.80, 0.0),
    "sofa": ((0.20, 0.36, 0.43), 0.03, 0.05, 0.0),
    "sofa_light": ((0.26, 0.43, 0.50), 0.03, 0.05, 0.0),
    "ochre": ((0.78, 0.56, 0.24), 0.03, 0.05, 0.0),
    "ochre_light": ((0.84, 0.63, 0.30), 0.03, 0.05, 0.0),
    "cream": ((0.91, 0.87, 0.79), 0.03, 0.05, 0.0),
    "mustard": ((0.88, 0.68, 0.27), 0.03, 0.05, 0.0),
    "rust": ((0.72, 0.36, 0.24), 0.03, 0.05, 0.0),
    "jute": ((0.79, 0.69, 0.51), 0.02, 0.05, 0.0),
    "coir": ((0.60, 0.46, 0.30), 0.02, 0.05, 0.0),
    "curtain": ((0.86, 0.81, 0.71), 0.02, 0.05, 0.0),
    "door": ((0.89, 0.86, 0.80), 0.20, 0.30, 0.0),
    "door_inset": ((0.84, 0.81, 0.75), 0.20, 0.30, 0.0),
    "terracotta": ((0.74, 0.42, 0.29), 0.10, 0.20, 0.0),
    "pot_white": ((0.92, 0.91, 0.88), 0.30, 0.50, 0.0),
    "pot_grey": ((0.46, 0.47, 0.48), 0.20, 0.30, 0.0),
    "soil": ((0.24, 0.18, 0.13), 0.0, 0.0, 0.0),
    "leaf1": ((0.20, 0.45, 0.22), 0.25, 0.40, 0.0),
    "leaf2": ((0.30, 0.56, 0.27), 0.25, 0.40, 0.0),
    "leaf3": ((0.14, 0.34, 0.19), 0.25, 0.40, 0.0),
    "trunk": ((0.36, 0.27, 0.18), 0.05, 0.10, 0.0),
    "toy_red": ((0.82, 0.24, 0.19), 0.30, 0.50, 0.0),
    "toy_yellow": ((0.95, 0.78, 0.26), 0.30, 0.50, 0.0),
    "ball": ((0.88, 0.20, 0.17), 0.50, 0.70, 0.0),
    "orange": ((0.95, 0.55, 0.12), 0.40, 0.50, 0.0),
    "lamp_glow": ((1.00, 0.90, 0.72), 0.0, 0.0, 0.85),
    "dock_white": ((0.96, 0.96, 0.97), 0.55, 0.80, 0.0),
    "dock_glass": ((0.10, 0.11, 0.13), 0.80, 0.90, 0.0),
    "led_green": ((0.30, 1.00, 0.50), 0.0, 0.0, 1.0),
}
#: Book spines, picked at random.
BOOKS = ((0.55, 0.20, 0.18), (0.20, 0.33, 0.45), (0.86, 0.76, 0.56), (0.30, 0.45, 0.35),
         (0.75, 0.55, 0.25), (0.93, 0.91, 0.86), (0.25, 0.25, 0.28), (0.62, 0.42, 0.50))
for _i, _rgb in enumerate(BOOKS):
    PALETTE[f"book{_i}"] = (_rgb, 0.10, 0.20, 0.0)


# ── procedural textures (numpy, fixed seeds) ──────────────────────────────────


def _blur(a: np.ndarray, k: int) -> np.ndarray:
    """Box blur along both image axes, wrapping (textures tile)."""
    out = a.astype(np.float32)
    for axis in (0, 1):
        acc = np.zeros_like(out)
        for s in range(-k, k + 1):
            acc += np.roll(out, s, axis=axis)
        out = acc / (2 * k + 1)
    return out


def _u8(img: np.ndarray) -> np.ndarray:
    return (np.clip(img, 0.0, 1.0) * 255).astype(np.uint8)


def floor_planks(size: int = 512, seed: int = 0) -> np.ndarray:
    """Light oak boards: five planks across, staggered butt joints, grain, seams."""
    rng = np.random.default_rng(seed)
    n, plank_len = 5, 2.0  # plank length in units of the texture's height
    y = np.linspace(0, 1, size, endpoint=False)[:, None]
    x = np.linspace(0, 1, size, endpoint=False)[None, :]
    row = np.minimum((x * n).astype(int), n - 1)
    offs = rng.uniform(0, plank_len, n)
    pos = (y * 1 + offs[row]) / (plank_len / 2)
    piece = np.floor(pos).astype(int)
    tint = rng.normal(0, 0.035, (n, 8))[row, piece % 8]
    base = np.array([0.74, 0.56, 0.37])
    grain = _blur(rng.normal(0, 1, (size, size)), 1)
    grain = np.roll(grain, 0, 0)
    streak = _blur(rng.normal(0, 1, (size, size // 8)).repeat(8, 1), 0)
    streak = np.sin(y * 90 + streak * 1.4 + row * 1.7) * 0.025
    img = base * (1 + tint[..., None] + 0.035 * grain[..., None] + streak[..., None])
    seam_x = (np.abs((x * n) - np.round(x * n)) < 0.012)
    seam_y = (np.abs(pos - np.round(pos)) < 0.004)
    img[np.broadcast_to(seam_x | seam_y, (size, size))] *= 0.72
    return _u8(img)


def rug_pattern(w: int = 512, h: int = 384) -> np.ndarray:
    """A wool rug: cream field, rust and mustard border bands, a soft diamond."""
    v = np.linspace(-1, 1, h)[:, None]
    u = np.linspace(-1, 1, w)[None, :]
    edge = np.minimum(1 - np.abs(u), (1 - np.abs(v)) * h / w)
    img = np.ones((h, w, 3)) * np.array([0.90, 0.85, 0.76])
    for lo, hi, rgb in ((0.0, 0.035, (0.32, 0.30, 0.34)), (0.055, 0.075, (0.72, 0.38, 0.25)),
                        (0.095, 0.105, (0.86, 0.66, 0.30)), (0.125, 0.14, (0.72, 0.38, 0.25))):
        m = (edge >= lo) & (edge < hi)
        img[m] = rgb
    d = np.abs(u) * 0.75 + np.abs(v)
    for lo, hi, rgb in ((0.30, 0.34, (0.72, 0.38, 0.25)), (0.42, 0.44, (0.86, 0.66, 0.30))):
        img[(d >= lo) & (d < hi) & (edge > 0.16)] = rgb
    img[(d < 0.12) & (edge > 0.16)] = (0.32, 0.30, 0.34)
    noise = _blur(np.random.default_rng(4).normal(0, 1, (h, w)), 1)
    return _u8(img * (1 + 0.04 * noise[..., None]))


def dock_pad(size: int = 256) -> np.ndarray:
    """The dock's floor plate: matte white, a glowing green ring and a bolt."""
    r = np.linspace(-1, 1, size)
    xx, yy = np.meshgrid(r, -r)
    rad = np.hypot(xx, yy)
    img = np.ones((size, size, 3)) * np.array([0.88, 0.89, 0.90])
    img[(rad > 0.70) & (rad < 0.80)] = (0.30, 0.95, 0.50)
    img[(rad > 0.80) & (rad < 0.84)] = (0.65, 0.95, 0.75)
    # A lightning bolt: two triangles.
    def tri(p, a, b, c):
        def s(p1, p2, p3):
            return (p1[0] - p3[0]) * (p2[1] - p3[1]) - (p2[0] - p3[0]) * (p1[1] - p3[1])
        d1, d2, d3 = s(p, a, b), s(p, b, c), s(p, c, a)
        neg = (d1 < 0) | (d2 < 0) | (d3 < 0)
        pos = (d1 > 0) | (d2 > 0) | (d3 > 0)
        return ~(neg & pos)
    p = (xx, yy)
    bolt = tri(p, (0.12, 0.52), (-0.28, -0.06), (0.04, -0.02)) | \
        tri(p, (-0.12, -0.52), (0.28, 0.06), (-0.04, 0.02))
    img[bolt] = (0.30, 0.95, 0.50)
    return _u8(img)


def window_view(w: int = 384, h: int = 512) -> np.ndarray:
    """What is outside: sky, a soft tree line and a lawn, slightly hazy."""
    rng = np.random.default_rng(7)
    v = np.linspace(0, 1, h)[:, None, None]
    sky = np.array([0.55, 0.73, 0.92]) * (1 - v) + np.array([0.86, 0.92, 0.97]) * v
    img = np.broadcast_to(sky, (h, w, 3)).copy()
    x = np.arange(w)
    line = 0.62 + 0.06 * np.sin(x / 37.0) + 0.03 * np.sin(x / 11.0 + 1) \
        + 0.04 * _blur(rng.normal(0, 1, (1, w)), 6)[0]
    yy = np.arange(h)[:, None] / h
    trees = yy > line[None, :]
    img[trees] = (0.33, 0.48, 0.30)
    img[yy[:, 0] > 0.80] = (0.50, 0.66, 0.36)
    noise = _blur(rng.normal(0, 1, (h, w)), 2)
    img[trees] *= (1 + 0.15 * noise[trees])[:, None]
    # Clouds.
    c = _blur(rng.normal(0, 1, (h, w)), 18)
    cloud = np.clip((c - 0.08) * 6, 0, 1) * (yy < 0.5)
    img = img * (1 - cloud[..., None]) + cloud[..., None]
    return _u8(img * 0.9 + 0.1)


def tv_screen(w: int = 512, h: int = 288) -> np.ndarray:
    """A nature documentary paused on a sunset over hills."""
    v = np.linspace(0, 1, h)[:, None]
    u = np.linspace(0, 1, w)[None, :]
    top, bottom = np.array([0.30, 0.25, 0.55]), np.array([0.98, 0.60, 0.35])
    img = np.broadcast_to(top * (1 - v[..., None]) + bottom * v[..., None], (h, w, 3)).copy()
    sun = np.hypot(u - 0.62, (v - 0.55) * h / w) < 0.07
    img[sun] = (1.0, 0.88, 0.60)
    for k, (level, amp, rgb) in enumerate(((0.62, 0.05, (0.36, 0.22, 0.32)),
                                           (0.72, 0.06, (0.22, 0.14, 0.22)))):
        hill = level + amp * np.sin(u * (7 + 4 * k) + k)
        img[np.broadcast_to(v > hill, (h, w))] = rgb
    return _u8(img)


def art_print(seed: int, w: int = 256, h: int = 192) -> np.ndarray:
    """An abstract print: overlapping soft shapes in the room's palette."""
    rng = np.random.default_rng(seed)
    cols = [(0.86, 0.66, 0.30), (0.72, 0.38, 0.25), (0.26, 0.43, 0.50), (0.62, 0.70, 0.62),
            (0.32, 0.30, 0.34)]
    img = np.ones((h, w, 3)) * np.array([0.95, 0.93, 0.89])
    yy, xx = np.mgrid[0:h, 0:w]
    for _ in range(5):
        cx, cy, r = rng.uniform(0.15, 0.85) * w, rng.uniform(0.15, 0.85) * h, \
            rng.uniform(0.15, 0.32) * h
        if rng.random() < 0.5:
            m = np.hypot(xx - cx, yy - cy) < r
        else:
            m = (np.abs(xx - cx) < r * 1.2) & (np.abs(yy - cy) < r * 0.5)
        img[m] = cols[rng.integers(len(cols))]
    return _u8(img)


# ── building blocks ───────────────────────────────────────────────────────────


def billboard_quat(facing: float) -> np.ndarray:
    """A plane whose normal points along `facing`, with its texture upright."""
    n = np.array([math.cos(facing), math.sin(facing), 0.0])
    up = np.array([0.0, 0.0, 1.0])
    x = np.cross(up, n)
    mat = np.stack([x, up, n], axis=1)  # columns: local x, y, z
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, mat.reshape(-1))
    return q


def yaw_quat(yaw: float) -> list[float]:
    return [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]


class _Room:
    """Adds geoms and materials to a spec, with the room's conventions."""

    def __init__(self, spec: mujoco.MjSpec) -> None:
        self.spec = spec
        self.wb = spec.worldbody
        self._mats: set[str] = set()
        self._n = 0
        for name, (rgb, spec_, shine, emit) in PALETTE.items():
            self.material(name, rgb, specular=spec_, shininess=shine, emission=emit)

    def material(self, name, rgb=(1, 1, 1), *, texture=None, repeat=(1, 1),
                 uniform=False, specular=0.05, shininess=0.1, emission=0.0,
                 reflectance=0.0) -> str:
        mname = f"room_{name}"
        if mname in self._mats:
            return mname
        mat = self.spec.add_material(name=mname)
        mat.rgba = [*rgb, 1.0]
        mat.specular, mat.shininess = specular, shininess
        mat.emission, mat.reflectance = emission, reflectance
        if texture is not None:
            mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = texture
            mat.texrepeat = list(repeat)
            mat.texuniform = uniform
        self._mats.add(mname)
        return mname

    def texture(self, name: str, *, image: np.ndarray | None = None, file: str | None = None):
        tex = self.spec.add_texture(name=f"tex_{name}", type=mujoco.mjtTexture.mjTEXTURE_2D)
        if file is not None:
            tex.file = str(ASSETS / file)
        else:
            h, w = image.shape[:2]
            tex.width, tex.height, tex.nchannel = w, h, 3
            # MuJoCo's texture rows run bottom-up.
            tex.data = np.ascontiguousarray(image[::-1]).tobytes()
        return f"tex_{name}"

    def textured(self, name, image=None, file=None, **kw) -> str:
        return self.material(name, texture=self.texture(name, image=image, file=file), **kw)

    def geom(self, kind, pos, size, mat, *, quat=None, group=0, collide=True,
             name=None, body=None) -> None:
        self._n += 1
        g = (body or self.wb).add_geom(
            name=name or f"room_g{self._n}", type=kind, pos=list(pos), size=list(size),
            material=f"room_{mat}" if not mat.startswith("room_") else mat, group=group,
        )
        if quat is not None:
            g.quat = list(quat)
        if not collide:
            g.contype = g.conaffinity = 0

    def box(self, pos, size, mat, **kw):
        self.geom(mujoco.mjtGeom.mjGEOM_BOX, pos, size, mat, **kw)

    def cyl(self, pos, r, half_h, mat, **kw):
        self.geom(mujoco.mjtGeom.mjGEOM_CYLINDER, pos, (r, half_h, 0), mat, **kw)

    def capsule(self, pos, r, half_h, mat, **kw):
        self.geom(mujoco.mjtGeom.mjGEOM_CAPSULE, pos, (r, half_h, 0), mat, **kw)

    def sphere(self, pos, r, mat, **kw):
        self.geom(mujoco.mjtGeom.mjGEOM_SPHERE, pos, (r, 0, 0), mat, **kw)

    def ellipsoid(self, pos, size, mat, **kw):
        self.geom(mujoco.mjtGeom.mjGEOM_ELLIPSOID, pos, size, mat, **kw)

    def plane(self, pos, half, facing, mat, **kw):
        """A textured picture: a plane facing `facing`, drawn only."""
        kw.setdefault("group", 2)
        self.geom(mujoco.mjtGeom.mjGEOM_PLANE, pos, (half[0], half[1], 0.01), mat,
                  quat=billboard_quat(facing), collide=False, **kw)

    def footprint(self, x, y, hx, hy):
        FOOTPRINTS.append((x, y, hx, hy))


# ── the room ──────────────────────────────────────────────────────────────────


def _floor(r: _Room) -> None:
    """Oak boards over mjlab's ground plane (which keeps the contact), and a rug."""
    planks = r.textured("planks", floor_planks(), repeat=(1.2, 1.2), uniform=True,
                        specular=0.25, shininess=0.35, reflectance=0.04)
    h = ROOM_HALF
    r.box((0, 0, 0.0005), (h, h, 0.0005), planks, **DECOR)
    rug = r.textured("rug", rug_pattern(), specular=0.0, shininess=0.0)
    # 3 mm thick: thinner and it depth-fights the floor into speckles.
    r.box((-0.85, 0.75, 0.0025), (1.15, 0.85, 0.0015), rug, **DECOR)


def _walls(r: _Room) -> None:
    """Four walls: full height for the robot's camera, cut away for the viewer.

    The south wall has a window, the east wall the door the visitor comes in by,
    and the west wall is painted sage behind the sofa.
    """
    h, t = ROOM_HALF, WALL_T
    walls = {  # name: (centre, half size, facing into the room, paint)
        "n": ((0, h + t, 0), (h + 2 * t, t), -math.pi / 2, "wall"),
        "s": ((0, -h - t, 0), (h + 2 * t, t), math.pi / 2, "wall"),
        "e": ((h + t, 0, 0), (t, h + 2 * t), math.pi, "wall"),
        "w": ((-h - t, 0, 0), (t, h + 2 * t), 0.0, "wall_accent"),
    }
    for name, ((x, y, _), (hx, hy), facing, paint) in walls.items():
        # What the dToF sees, and what stops the robot.
        r.box((x, y, WALL_H / 2), (hx, hy, WALL_H / 2), "wall", group=4,
              name=f"wall_{name}")
        # The doll's-house cut, for the viewer, with its top edge in trim.
        r.box((x, y, CUTAWAY_H / 2), (hx * 0.999, hy * 0.98, CUTAWAY_H / 2), paint,
              **DECOR)
        r.box((x, y, CUTAWAY_H + 0.008), (hx + 0.004, hy + 0.004, 0.008), "trim", **DECOR)
        # Skirting board.
        nx, ny = math.cos(facing), math.sin(facing)
        sx = hx if abs(nx) < 0.5 else 0.008
        sy = hy if abs(ny) < 0.5 else 0.008
        r.box((x + nx * (t + 0.008), y + ny * (t + 0.008), 0.045), (sx, sy, 0.045),
              "trim", **DECOR)
    _window(r)
    _door(r)
    # The full-height walls and the ceiling, for the onboard camera. The south
    # one is built around the window opening.
    for name, ((x, y, _), (hx, hy), _f, paint) in walls.items():
        if name == "s":
            continue
        r.box((x, y, WALL_H / 2), (hx * 0.998, hy * 0.97, WALL_H / 2), paint, **CAM)
    wx0, wx1, wz0, wz1 = WINDOW
    y = -h - t
    for x0, x1, z0, z1 in ((-h - 2 * t, wx0, 0, WALL_H), (wx1, h + 2 * t, 0, WALL_H),
                           (wx0, wx1, 0, wz0), (wx0, wx1, wz1, WALL_H)):
        r.box(((x0 + x1) / 2, y, (z0 + z1) / 2), ((x1 - x0) / 2, t * 0.97, (z1 - z0) / 2),
              "wall", **CAM)
    r.box((0, 0, WALL_H + 0.02), (h + 2 * t, h + 2 * t, 0.02), "ceiling", **CAM)
    # A plain ceiling lamp, for the camera.
    r.cyl((0.0, 0.3, WALL_H - 0.04), 0.22, 0.03, "lamp_glow", **CAM)


#: The window in the south wall: x from, x to, sill height, head height.
WINDOW = (0.6, 2.2, 0.85, 2.05)


def _window(r: _Room) -> None:
    wx0, wx1, wz0, wz1 = WINDOW
    y = -ROOM_HALF - WALL_T
    view = r.textured("window_view", window_view(), emission=0.35, specular=0.0)
    r.plane(((wx0 + wx1) / 2, y - 0.30, (wz0 + wz1) / 2), ((wx1 - wx0) / 2 + 0.3,
            (wz1 - wz0) / 2 + 0.3), math.pi / 2, view, group=3)
    for x0, x1, z0, z1 in ((wx0 - 0.05, wx0, wz0, wz1), (wx1, wx1 + 0.05, wz0, wz1),
                           (wx0 - 0.05, wx1 + 0.05, wz1, wz1 + 0.05),
                           ((wx0 + wx1) / 2 - 0.02, (wx0 + wx1) / 2 + 0.02, wz0, wz1)):
        r.box(((x0 + x1) / 2, y + WALL_T * 0.6, (z0 + z1) / 2),
              ((x1 - x0) / 2, 0.03, (z1 - z0) / 2), "trim", **CAM)
    r.box(((wx0 + wx1) / 2, y + WALL_T + 0.05, wz0 - 0.015), ((wx1 - wx0) / 2 + 0.10, 0.07,
          0.015), "trim", **CAM)
    # Curtains either side, and the rail.
    for x in (wx0 - 0.20, wx1 + 0.20):
        for k in range(4):
            r.capsule((x - 0.09 + 0.06 * k, -ROOM_HALF + 0.07, 1.22), 0.035, 1.12,
                      "curtain", **CAM)
    r.cyl(((wx0 + wx1) / 2, -ROOM_HALF + 0.07, 2.30), 0.012, (wx1 - wx0) / 2 + 0.45,
          "brass", quat=billboard_quat(0.0), **CAM)


def _door(r: _Room) -> None:
    """A panelled door on the east wall, frame and handle."""
    x = ROOM_HALF - 0.012
    y0, z1 = DOOR[1], 2.05
    r.box((x, y0, z1 / 2), (0.012, 0.45, z1 / 2), "door", **CAM)
    for dz in (0.55, 1.45):
        r.box((x - 0.01, y0, dz), (0.004, 0.33, 0.36), "door_inset", **CAM)
    for dy in (-0.48, 0.48):
        r.box((x - 0.01, y0 + dy, z1 / 2), (0.016, 0.035, z1 / 2), "trim", **CAM)
    r.box((x - 0.01, y0, z1 + 0.035), (0.016, 0.515, 0.035), "trim", **CAM)
    r.sphere((x - 0.06, y0 + 0.36, 1.0), 0.03, "brass", **CAM)


def _sofa(r: _Room) -> None:
    """A three-seater against the west wall, facing the TV across the rug, with
    an armchair. Plinth and seat cushions are low enough to be seen."""
    x, y0, hy = -2.45, 0.75, 1.05  # centre of the sofa, its half length
    d = 0.44  # half depth
    r.box((x, y0, 0.06), (d - 0.04, hy - 0.04, 0.05), "walnut")  # plinth
    r.box((x - d + 0.10, y0, 0.48), (0.10, hy, 0.30), "sofa")  # back
    for sy in (-1, 1):  # arms
        r.box((x, y0 + sy * (hy - 0.09), 0.33), (d, 0.09, 0.22), "sofa")
    for k in range(3):  # seat cushions
        cy = y0 - hy + 0.18 + (2 * hy - 0.36) * (k + 0.5) / 3
        r.box((x + 0.06, cy, 0.25), (d - 0.12, (2 * hy - 0.36) / 6 - 0.008, 0.09),
              "sofa_light")
        r.box((x - d + 0.25, cy, 0.52), (0.07, (2 * hy - 0.36) / 6 - 0.012, 0.17),
              "sofa_light", **DECOR)
    # Throw cushions.
    for cy, rot, mat in ((y0 - 0.55, 0.3, "mustard"), (y0 + 0.62, -0.25, "cream")):
        r.box((x - d + 0.34, cy, 0.48), (0.05, 0.18, 0.17), mat, quat=yaw_quat(rot),
              **DECOR)
    r.footprint(x, y0, d + 0.02, hy + 0.02)

    # An armchair at the south end, angled to the TV.
    ax, ay, yaw = -2.15, -1.05, math.radians(35)
    c, s = math.cos(yaw), math.sin(yaw)

    def at(fx, fy, z):
        return (ax + fx * c - fy * s, ay + fx * s + fy * c, z)

    q = yaw_quat(yaw)
    r.box(at(0, 0, 0.06), (0.34, 0.34, 0.05), "walnut", quat=q)
    r.box(at(0.04, 0, 0.24), (0.30, 0.30, 0.10), "ochre", quat=q)
    r.box(at(-0.32, 0, 0.48), (0.08, 0.38, 0.30), "ochre", quat=q)
    for sy in (-1, 1):
        r.box(at(0, sy * 0.34, 0.34), (0.38, 0.06, 0.20), "ochre", quat=q)
    r.box(at(-0.18, 0.0, 0.50), (0.05, 0.16, 0.15), "ochre_light", quat=q, **DECOR)
    r.footprint(ax, ay, 0.45, 0.45)


def _coffee_table(r: _Room) -> None:
    """A round oak table on four slim legs, a bowl of oranges and two books."""
    cx, cy = -1.20, 0.75
    r.cyl((cx, cy, 0.40), 0.48, 0.02, "oak")
    # Lower shelf, above the robot's back (0.20 m) so it can walk under the table.
    r.cyl((cx, cy, 0.25), 0.40, 0.006, "oak", **DECOR)
    for k in range(4):
        a = math.pi / 4 + k * math.pi / 2
        lx, ly = cx + 0.33 * math.cos(a), cy + 0.33 * math.sin(a)
        r.cyl((lx, ly, 0.19), 0.02, 0.19, "walnut")
        r.footprint(lx, ly, 0.05, 0.05)
    r.ellipsoid((cx + 0.12, cy - 0.08, 0.445), (0.13, 0.13, 0.035), "pot_white", **DECOR)
    for k in range(3):
        a = k * 2.1
        r.sphere((cx + 0.12 + 0.05 * math.cos(a), cy - 0.08 + 0.05 * math.sin(a), 0.48),
                 0.04, "orange", **DECOR)
    r.box((cx - 0.18, cy + 0.12, 0.43), (0.13, 0.09, 0.012), "book1",
          quat=yaw_quat(0.4), **DECOR)
    r.box((cx - 0.18, cy + 0.12, 0.452), (0.11, 0.08, 0.010), "book2",
          quat=yaw_quat(0.2), **DECOR)


def _tv_wall(r: _Room) -> None:
    """A low white media unit on the north wall, a TV on it, a speaker each side."""
    ux, uy = -0.75, 2.75
    r.box((ux, uy, 0.10), (0.85, 0.20, 0.10), "lacquer")
    r.box((ux, uy, 0.26), (0.90, 0.22, 0.06), "lacquer")
    for k in range(3):  # drawer seams
        r.box((ux - 0.60 + 0.60 * k, uy - 0.222, 0.26), (0.28, 0.002, 0.045), "trim",
              **DECOR)
    r.footprint(ux, uy, 0.92, 0.24)
    # The TV: a black slab with a picture on it, on a small stand.
    r.box((ux, uy + 0.02, 0.335), (0.12, 0.08, 0.015), "metal", **DECOR)
    r.box((ux, uy + 0.04, 0.36), (0.03, 0.02, 0.05), "metal", **DECOR)
    r.box((ux, uy + 0.06, 0.70), (0.62, 0.025, 0.36), "black", **DECOR)
    screen = r.textured("tv_screen", tv_screen(), emission=0.55, specular=0.3)
    r.plane((ux, uy + 0.0335, 0.70), (0.59, 0.33), -math.pi / 2, screen)
    for sx in (-1, 1):
        r.cyl((ux + sx * 0.78, uy, 0.42), 0.06, 0.10, "metal", **DECOR)
    # A floor lamp in the corner by the window wall... and one by the sofa.
    for lx, ly in ((-2.55, 2.55), (1.15, 2.65)):
        r.cyl((lx, ly, 0.015), 0.16, 0.015, "metal")
        r.cyl((lx, ly, 0.75), 0.012, 0.75, "brass", **DECOR)
        r.cyl((lx, ly, 1.50), 0.20, 0.13, "lamp_glow", **DECOR)
        r.footprint(lx, ly, 0.18, 0.18)


def _dining(r: _Room) -> None:
    """A walnut table for four by the window, with oak chairs."""
    tx, ty = 1.55, -1.25
    hx, hy = 0.75, 0.45
    r.box((tx, ty, 0.735), (hx, hy, 0.025), "walnut")
    for sx in (-1, 1):
        for sy in (-1, 1):
            lx, ly = tx + sx * (hx - 0.07), ty + sy * (hy - 0.07)
            r.box((lx, ly, 0.355), (0.025, 0.025, 0.355), "walnut")
            r.footprint(lx, ly, 0.06, 0.06)
    r.cyl((tx, ty, 0.84), 0.07, 0.08, "pot_white", **DECOR)  # a vase
    for k in range(5):
        a = k * 1.25
        r.sphere((tx + 0.06 * math.cos(a), ty + 0.06 * math.sin(a), 0.98), 0.05,
                 "toy_yellow" if k % 2 else "cream", **DECOR)
    # Chairs: two each long side, pulled in. `face` points from chair to table.
    for cx, cy, face in ((tx - 0.36, ty + 0.66, -math.pi / 2), (tx + 0.36, ty + 0.66, -math.pi / 2),
                         (tx - 0.36, ty - 0.66, math.pi / 2), (tx + 0.36, ty - 0.66, math.pi / 2)):
        c, s = math.cos(face), math.sin(face)
        q = yaw_quat(face)
        r.box((cx, cy, 0.45), (0.20, 0.20, 0.02), "oak", quat=q)
        bx, by = cx - 0.18 * c, cy - 0.18 * s
        r.box((bx, by, 0.78), (0.018, 0.19, 0.12), "oak", quat=q)
        for fx in (-1, 1):
            for fy in (-1, 1):
                px = cx + fx * 0.17 * c - fy * 0.17 * s
                py = cy + fx * 0.17 * s + fy * 0.17 * c
                r.cyl((px, py, 0.215), 0.015, 0.215, "oak")
        for fy in (-1, 1):  # back uprights
            px, py = bx - fy * 0.17 * s, by + fy * 0.17 * c
            r.cyl((px, py, 0.62), 0.014, 0.17, "oak", **DECOR)
        r.footprint(cx, cy, 0.23, 0.23)


def _bookshelf(r: _Room) -> None:
    """A tall oak shelf on the east wall, filled with books and a few objects."""
    bx, by, hy = 2.80, 1.25, 0.70
    d, top = 0.17, 1.80
    rng = np.random.default_rng(11)
    r.box((bx + d - 0.01, by, top / 2), (0.01, hy, top / 2), "oak")  # back
    for sy in (-1, 1):
        r.box((bx, by + sy * (hy - 0.015), top / 2), (d, 0.015, top / 2), "oak")
    levels = (0.04, 0.42, 0.80, 1.18, 1.56, top - 0.015)
    for z in levels:
        r.box((bx, by, z), (d, hy - 0.03, 0.015), "oak")
    for z0, z1 in zip(levels[:-1], levels[1:]):
        y = by - hy + 0.05
        while y < by + hy - 0.10:
            if rng.random() < 0.12:  # a gap, or a small object
                if rng.random() < 0.5:
                    r.cyl((bx, y + 0.06, z0 + 0.10), 0.05, 0.085, "pot_grey", **DECOR)
                y += 0.15
                continue
            w = rng.uniform(0.018, 0.035)
            hgt = rng.uniform(0.6, 0.9) * (z1 - z0 - 0.03) / 2
            lean = rng.uniform(-0.08, 0.08) if rng.random() < 0.15 else 0.0
            q = [math.cos(lean / 2), math.sin(lean / 2), 0, 0]
            r.box((bx + 0.01, y + w, z0 + 0.015 + hgt), (rng.uniform(0.11, 0.14), w, hgt),
                  f"book{rng.integers(len(BOOKS))}", quat=q, **DECOR)
            y += 2 * w + 0.004
    r.footprint(bx, by, d + 0.02, hy + 0.02)


def _plant(r: _Room, x, y, *, scale=1.0, pot="terracotta", seed=0) -> None:
    """A potted plant: a tapered pot (the obstacle) and a clump of leaves."""
    rng = np.random.default_rng(seed)
    pr, ph = 0.15 * scale, 0.17 * scale
    r.cyl((x, y, ph), pr, ph, pot)
    r.cyl((x, y, 2 * ph + 0.01), pr * 1.06, 0.012, pot, **DECOR)  # rim
    r.cyl((x, y, 2 * ph + 0.005), pr * 0.95, 0.008, "soil", **DECOR)
    r.footprint(x, y, pr + 0.02, pr + 0.02)
    # Stems, then leaves fanning out of them.
    for k in range(int(9 * scale)):
        a = rng.uniform(0, 2 * math.pi)
        tilt = rng.uniform(0.15, 0.55)
        ln = rng.uniform(0.30, 0.55) * scale
        tip = np.array([x + math.sin(tilt) * math.cos(a) * ln,
                        y + math.sin(tilt) * math.sin(a) * ln,
                        2 * ph + math.cos(tilt) * ln])
        base = np.array([x, y, 2 * ph])
        mid = (tip + base) / 2
        r.capsule(tuple(mid), 0.008, ln / 2, "trunk", quat=_dir_quat(tip - base), **DECOR)
        r.ellipsoid(tuple(tip), (0.11 * scale, 0.05 * scale, 0.012),
                    f"leaf{1 + k % 3}", quat=_dir_quat(np.array([math.cos(a), math.sin(a),
                                                                0.6]), roll=a), **DECOR)


def _dir_quat(v: np.ndarray, roll: float = 0.0) -> list[float]:
    """A quaternion turning +z onto `v` (for capsules), +x onto it for leaves."""
    v = v / np.linalg.norm(v)
    z = np.array([0.0, 0.0, 1.0])
    axis = np.cross(z, v)
    s = np.linalg.norm(axis)
    if s < 1e-9:
        return [1.0, 0.0, 0.0, 0.0]
    ang = math.atan2(s, float(z @ v))
    axis = axis / s
    q = [math.cos(ang / 2), *(axis * math.sin(ang / 2))]
    if roll:
        qr = np.zeros(4)
        mujoco.mju_mulQuat(qr, np.array(q), np.array(yaw_quat(roll)))
        return list(qr)
    return q


def _toys(r: _Room) -> None:
    """A toy box and a ball, the pet's corner of the room."""
    tx, ty = 2.45, 2.55
    r.box((tx, ty, 0.14), (0.28, 0.20, 0.14), "toy_red")
    r.box((tx, ty, 0.285), (0.29, 0.21, 0.01), "toy_yellow", **DECOR)
    r.footprint(tx, ty, 0.31, 0.23)
    # The ball is decoration: something the camera may call a sports ball.
    r.sphere((1.85, 2.45, 0.11), 0.11, "ball", **DECOR)


def _dock(r: _Room) -> None:
    """The charging dock: a glowing pad on the floor and a backstop at the wall.

    The pad is floor decoration -- the robot lies on it -- and only the backstop
    is something the dToF sees.
    """
    x, y = DOCK.x, DOCK.y
    pad = r.textured("dock_pad", dock_pad(), emission=0.25, specular=0.4, shininess=0.6)
    r.cyl((x, y, 0.006), 0.32, 0.005, pad, **DECOR)
    # The backstop between the robot and the west wall, with a status light.
    bx = -ROOM_HALF + 0.09
    r.box((bx, y, 0.12), (0.07, 0.20, 0.12), "dock_white")
    r.box((bx + 0.071, y, 0.15), (0.001, 0.15, 0.06), "dock_glass", **DECOR)
    r.box((bx + 0.073, y, 0.17), (0.001, 0.06, 0.012), "led_green", **DECOR)
    r.footprint(bx, y, 0.09, 0.22)
    r.wb.add_light(name="dock_glow", pos=[x, y, 0.35], dir=[0, 0, -1],
                   diffuse=[0.05, 0.25, 0.10], specular=[0, 0, 0], castshadow=False,
                   attenuation=[0.2, 0.0, 4.0], cutoff=70)


def _pictures(r: _Room) -> None:
    for p in PICTURES:
        if p.image.startswith("art:"):
            mat = r.textured(p.name, art_print(int(p.image[4:])), specular=0.1)
        else:
            mat = r.textured(p.name, file=p.image, specular=0.05)
        n = np.array([math.cos(p.facing), math.sin(p.facing), 0.0])
        group = 2 if p.on_floor else 3
        r.plane(p.pos, p.half, p.facing, mat, group=group)
        # The frame: a thin box behind the picture, a border wider than it. A
        # floor-standing one is also what the dToF sees there.
        back = np.array(p.pos) - 0.012 * n
        fw, fh = p.half[0] + p.frame, p.half[1] + p.frame
        frame_kw = {} if p.on_floor else CAM
        r.box(tuple(back), (fw, fh, 0.008), "walnut" if p.on_floor else "black",
              quat=billboard_quat(p.facing), **frame_kw)


def _actors(r: _Room) -> None:
    for name, image, hw, hh in ACTORS:
        mat = r.textured(name, file=image, specular=0.0)
        body = r.wb.add_body(name=name, mocap=True, pos=[0, 0, -5])
        body.add_geom(name=f"{name}_pic", type=mujoco.mjtGeom.mjGEOM_PLANE, pos=[0, 0, hh],
                      quat=list(billboard_quat(0.0)), size=[hw, hh, 0.01], material=mat,
                      group=2, contype=0, conaffinity=0)
        # What the dToF sees of it: a slab as wide as the picture, low down.
        body.add_geom(name=f"{name}_body", type=mujoco.mjtGeom.mjGEOM_BOX,
                      pos=[-0.06, 0, min(hh, 0.15)], size=[0.06, hw * 0.8, min(hh, 0.15)],
                      rgba=[0, 0, 0, 0], group=4, contype=0, conaffinity=0)


def _surroundings(r: _Room) -> None:
    """What the viewer sees past the cut-away walls: a soft studio backdrop
    (skybox) and a plain floor out to the horizon, instead of mjlab's blue
    checkerboard and a black void. The robot's camera sees neither -- the room
    is closed for it."""
    spec = r.spec
    spec.add_texture(name="room_sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
                     builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                     rgb1=[0.96, 0.95, 0.93], rgb2=[0.80, 0.83, 0.88], width=256, height=1536)
    # mjlab's ground plane is the floor outside the room: repaint it plain
    # instead of its blue checkerboard. Its contact parameters are untouched.
    for g in spec.geoms:
        if g.name == "terrain":
            g.material = "room_outside"
            g.rgba = [1, 1, 1, 1]


def _lights(spec: mujoco.MjSpec) -> None:
    """Warm room light: a soft headlight, the ceiling, the window, a lamp.

    Shadows only from the ceiling light. The onboard camera turns shadows and
    reflections off anyway (they cost it 200 ms a frame); the viewer keeps them.
    """
    spec.visual.headlight.ambient = [0.30, 0.29, 0.27]
    spec.visual.headlight.diffuse = [0.30, 0.29, 0.27]
    spec.visual.headlight.specular = [0.05, 0.05, 0.05]
    wb = spec.worldbody
    # mjlab's scene adds a directional "sun"; dim it so the room's lights lead.
    for light in spec.lights:
        if light.name == "sun":
            light.diffuse = [0.25, 0.25, 0.24]
            light.specular = [0.05, 0.05, 0.05]
            light.castshadow = False
    wb.add_light(name="ceiling", pos=[0.0, 0.3, 2.3], dir=[0, 0, -1],
                 diffuse=[0.55, 0.50, 0.42], specular=[0.15, 0.15, 0.12], castshadow=True,
                 cutoff=80, exponent=2)
    wx0, wx1, wz0, wz1 = WINDOW
    wb.add_light(name="window", pos=[(wx0 + wx1) / 2, -ROOM_HALF + 0.2, (wz0 + wz1) / 2],
                 dir=[0, 1, -0.45], diffuse=[0.35, 0.37, 0.40], specular=[0, 0, 0],
                 castshadow=False, cutoff=75, exponent=1)
    wb.add_light(name="lamp", pos=[-2.55, 2.55, 1.35], dir=[0.4, -0.5, -1],
                 diffuse=[0.30, 0.24, 0.15], specular=[0, 0, 0], castshadow=False,
                 attenuation=[0.6, 0.2, 0.15], cutoff=85)


def add_room(spec: mujoco.MjSpec) -> None:
    """`SceneCfg.spec_fn`: everything above, into the scene's spec."""
    FOOTPRINTS.clear()
    _lights(spec)
    r = _Room(spec)
    _surroundings(r)
    _floor(r)
    _walls(r)
    _sofa(r)
    _coffee_table(r)
    _tv_wall(r)
    _dining(r)
    _bookshelf(r)
    _plant(r, -2.60, 2.05, scale=1.25, pot="terracotta", seed=1)    # by the sofa
    _plant(r, 0.30, -2.62, scale=0.9, pot="pot_white", seed=2)       # under the window
    _plant(r, 2.65, 0.15, scale=1.1, pot="pot_grey", seed=3)         # by the shelf
    _plant(r, 2.62, -2.62, scale=1.0, pot="terracotta", seed=4)      # by the door
    _toys(r)
    _dock(r)
    _pictures(r)
    _actors(r)


def free(x: float, y: float, margin: float = 0.3) -> bool:
    """Is (x, y) inside the room and clear of furniture by `margin`?"""
    if abs(x) > ROOM_HALF - margin or abs(y) > ROOM_HALF - margin:
        return False
    return all(abs(x - fx) > hx + margin or abs(y - fy) > hy + margin
               for fx, fy, hx, hy in FOOTPRINTS)
