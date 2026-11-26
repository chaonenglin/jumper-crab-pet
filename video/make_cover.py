"""The video cover: 跳跳 mid-dance, rendered large with shadows, and the title.

    python make_cover.py --pick        # render candidate frames to cover/pick_*.png
    python make_cover.py --at 6.2      # the cover from the dance at 6.2 s

Writes cover/封面_16x9.png (1920x1080, the B站 / 视频号 landscape cover) and
cover/封面_4x3.png (1440x1080, the crop B站 shows in feeds), both from one render.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import numpy as np  # noqa: E402

OUT = HERE / "cover"
#: The camera for the cover: low and close, the robot a little left of centre,
#: the room behind it. Azimuth looks west across the rug toward the sofa.
#: `face`: degrees off the robot's nose the camera stands at (0 = head on);
#: the azimuth follows the robot's own heading, so the face is always in view.
CAM = dict(dist=0.95, face=28.0, el=-8.0, look_z=0.11, aside=0.28)


def render_frames(times: list[float], size=(1920, 1080), cam=CAM) -> list[np.ndarray]:
    """Run the dance scene and grab the hero camera at the given seconds."""
    import mujoco
    import record_scenes as R
    from pet.brain import Brain, Observation
    from pet.config import PetConfig
    from pet.sim.world import World

    scene = next(s for s in R.SCENES if s.name == "s5c_dance")
    x0, y0, yaw0 = scene.robot
    with contextlib.redirect_stdout(io.StringIO()):
        world = World(physics_hz=400, actors=False, seed=1, viewer=False,
                      start=(x0, y0, math.radians(yaw0)))
    world.actors = R.ScriptedActors(scene)
    world._mocap = {}
    cfg = PetConfig(seed=1)
    cfg.dance_max_s = (scene.dance_s, scene.dance_s)
    director = R.ScriptDirector(scene, {})
    brain = Brain(cfg, director=director)
    director.brain = brain
    brain.energy = scene.energy
    wc = R.WorldCam(world, *size, shadows=True)
    world.m.vis.quality.shadowsize = 8192
    wc.r.close()
    wc.r = mujoco.Renderer(world.m, size[1], size[0])
    while world.t < R.SETTLE_S:
        world.command()
        world.step()
    t0 = world.t
    director.t0 = t0
    want = sorted(times)
    frames, next_brain = [], t0
    while want:
        st = world.t - t0
        if st >= want[0]:
            x, y, yaw = world.pose()
            # Camera in front of the robot, `face` degrees round: it looks back
            # along the robot's heading, i.e. azimuth = heading + 180 - face.
            az = math.degrees(yaw) + 180.0 - cam["face"]
            # Aim to the robot's screen-left so it sits right of centre and the
            # title has the left. Screen-left of a camera looking along az is az+90.
            a = math.radians(az + 90)
            look = (x + cam["aside"] * math.cos(a), y + cam["aside"] * math.sin(a), cam["look_z"])
            frames.append(wc.render(world, look, cam["dist"], az, cam["el"]).copy())
            want.pop(0)
            continue
        if world.t >= next_brain:
            next_brain += 0.1
            x, y, yaw = world.pose()
            b = world.body_state()
            obs = Observation(t=world.t, mode=world.mode, speed=math.hypot(b["vx"], b["vy"]),
                              yaw_rate=b["wz"], tilt=b["tilt"], robot_xy=(x, y), yaw=yaw)
            i = brain.step(obs)
            if i.trick:
                world.trick(i.trick)
            world.command(i.vx, i.vy, i.wz, i.twist, i.pitch, i.roll, i.height)
        world.step()
    world.close()
    return frames


def _font(px: int, bold: bool = True):
    import make_cut as C

    return C._font(px, bold)


def compose(rgb: np.ndarray, out: Path) -> None:
    """Title on the left over a dark gradient, 跳跳 on the right with its line
    in a speech bubble, feature chips under the title. Laid out relative to
    the canvas, so the same code makes the 16:9 and the 4:3."""
    from PIL import Image, ImageDraw

    import make_cut as C

    h, w = rgb.shape[:2]
    k = h / 1080
    # Darken the left half (and a little of the bottom) smoothly, in numpy.
    xs = np.linspace(0, 1, w)[None, :, None]
    ys = np.linspace(0, 1, h)[:, None, None]
    left = np.clip(1 - xs / 0.62, 0, 1) ** 1.3 * 0.86
    bottom = np.clip((ys - 0.72) / 0.28, 0, 1) ** 2 * 0.45
    a = np.clip(left + bottom, 0, 0.9)
    img = (rgb.astype(np.float32) * (1 - a) + np.array([10, 10, 16]) * a).astype(np.uint8)
    img = Image.fromarray(img).convert("RGBA")
    d = ImageDraw.Draw(img)
    x = round(w * 0.06)
    d.text((x, round(270 * k)), "DeepSeek 驱动的机器人宠物", font=_font(round(46 * k)),
           fill=C.ACCENT)
    d.text((x - round(8 * k), round(320 * k)), "跳跳", font=_font(round(250 * k)),
           fill=(250, 250, 250))
    d.rectangle((x, round(612 * k), x + round(110 * k), round(620 * k)), fill=C.ACCENT)
    d.text((x, round(640 * k)), "它自己决定下一步做什么", font=_font(round(56 * k)),
           fill=(238, 238, 240))
    cx = x
    for chip in ("DeepSeek 大脑", "YOLO26 视觉", "自己回去充电"):
        f = _font(round(30 * k), False)
        tw = d.textlength(chip, font=f)
        d.rounded_rectangle((cx, round(750 * k), cx + tw + round(36 * k), round(802 * k)),
                            radius=round(26 * k), outline=(255, 255, 255, 210),
                            width=max(1, round(2 * k)))
        d.text((cx + round(18 * k), round(757 * k)), chip, font=f, fill=(245, 245, 245))
        cx += tw + round(52 * k)
    # The speech bubble, top right, its tail pointing down at the robot.
    line = "腿多就是任性，跳一段！"
    f = _font(round(44 * k))
    tw = d.textlength(line, font=f)
    pad = round(30 * k)
    bw, bh = tw + 2 * pad, round(92 * k)
    bx, by = w - bw - round(w * 0.05), round(110 * k)
    d.rounded_rectangle((bx, by, bx + bw, by + bh), radius=round(46 * k), fill=(255, 255, 255, 242))
    tx = bx + bw * 0.42
    d.polygon([(tx, by + bh - 2), (tx + round(46 * k), by + bh - 2),
               (tx + round(6 * k), by + bh + round(52 * k))], fill=(255, 255, 255, 242))
    d.text((bx + pad, by + round(17 * k)), line, font=f, fill=(25, 25, 35))
    d.text((bx + pad, by - round(44 * k)), "DeepSeek 想：", font=_font(round(30 * k)),
           fill=C.ACCENT, stroke_width=round(3 * k), stroke_fill=(255, 255, 255))
    img.convert("RGB").save(out, quality=95)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pick", action="store_true", help="render candidate frames")
    ap.add_argument("--at", type=float, default=10.5, help="dance second for the cover")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    from PIL import Image

    if args.pick:
        times = [9.5, 10.0, 10.5, 11.0, 11.5, 12.0, 13.0, 14.0]
        for t, f in zip(times, render_frames(times, size=(960, 540))):
            Image.fromarray(f).save(OUT / f"pick_{t:04.1f}.png")
            print(f"[cover] pick_{t:04.1f}.png")
        return 0
    wide, square = render_frames([args.at], size=(1920, 1080))[0], None
    Image.fromarray(wide).save(OUT / "封面_原图.png")
    compose(wide, OUT / "封面_16x9.png")
    # 4:3: the same moment rendered at 1440x1080, so nothing is cropped away.
    square = render_frames([args.at], size=(1440, 1080))[0]
    compose(square, OUT / "封面_4x3.png")
    print("[cover] 封面_16x9.png, 封面_4x3.png, 封面_原图.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
