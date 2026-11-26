"""Cut the 90-second film from clips/, in a product-launch rhythm.

    python make_cut.py            # -> video/成片_无旁白.mp4, 1920x1080, 30 fps
    python make_cut.py --draft    # 960x540, fast, to check the timing

Short shots on a 120 bpm grid (0.5 s a beat, cuts on 1-2-4 beats), big title
cards on black between the acts, a few feature callouts over the picture, the
robot's camera as a picture-in-picture, and DeepSeek's lines from
thoughts.json as subtitles. No narration and no music: the edit leaves room
for both, and 旁白_剪映朗读.txt is written out as an .srt on the same timeline.

Each shot is (clip, in-point, length, speed, layout). The frames are cut,
retimed, resized and composited by ffmpeg; text is drawn with Pillow into
transparent PNG overlays (ffmpeg's drawtext needs a font file path with CJK,
Pillow finds the same fonts osd.py does).
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
CLIPS = HERE / "clips"
sys.path.insert(0, str(HERE.parent))

FPS = 30
BEAT = 0.5  # 120 bpm


@dataclass
class Shot:
    clip: str            # scene name, e.g. "s5a_cat"
    t_in: float          # seconds into the clip
    beats: float         # length on the timeline, in beats
    speed: float = 1.0   # >1 is faster
    layout: str = "world"   # world | cam | split | pip
    title: str = ""      # a callout, top-left
    sub: str = ""        # its second line
    thought: str = ""    # DeepSeek line as a subtitle (key in thoughts.json or text)
    zoom: float = 1.0    # slow push-in to this scale over the shot

    @property
    def seconds(self) -> float:
        return self.beats * BEAT


@dataclass
class Card:
    """A title card on black."""

    big: str
    small: str = ""
    beats: float = 4
    accent: str = ""     # a tag line above, in the accent colour


@dataclass
class Act:
    name: str
    items: list = field(default_factory=list)


# ── the edit ─────────────────────────────────────────────────────────────────
# Act lengths follow 脚本.md; every in-point was picked from the rendered clips
# (clips/report.json has the event times).

EDIT = [
    Act("1 开场", [                                                  # 0:00  8 s
        Shot("s1_hook", 1.2, 6, layout="cam", thought="s1_hook#0"),
        Shot("s1_hook", 3.6, 4, layout="world", zoom=1.08),
        Card("它在想什么？", beats=6),
    ]),
    Act("2 它是谁", [                                                # 0:08  12 s
        Shot("s2_room", 0.0, 8, speed=1.2, zoom=1.06),
        Shot("s2_room", 7.6, 4, layout="world"),
        Shot("s5c_dance", 2.0, 4, speed=1.2),
        Card("跳跳", "一只住在客厅里的螃蟹机器人宠物", beats=8, accent="JUMPER · CRAB PET"),
    ]),
    Act("3 大脑", [                                                  # 0:20  16 s
        Card("DeepSeek 驱动", "它自己决定下一步做什么", beats=6, accent="BRAIN"),
        Shot("s3_brain", 0.4, 8, layout="split", title="DeepSeek 实时决策", sub="约 0.6 秒一次",
             thought="s3_brain#0"),
        Shot("s3_brain", 4.4, 8, layout="split", thought="s3_brain#1"),
        Shot("s3_brain", 8.9, 10, layout="split", thought="s3_brain#3"),
    ]),
    Act("4 看见", [                                                  # 0:36  14 s
        Card("看得见 · 躲得开", beats=4, accent="PERCEPTION"),
        Shot("s4_see", 0.2, 8, layout="cam", title="YOLO26 实时识别"),
        Shot("s4_see", 4.0, 8, speed=1.3, layout="world", title="dToF 深度避障",
             sub="54×42 测距点", zoom=1.05),
        Shot("s4_see", 9.5, 8, layout="pip"),
    ]),
    Act("5 互动", [                                                  # 0:50  18 s
        Card("每次反应，都是它自己挑的", beats=4, accent="PERSONALITY"),
        Shot("s5a_cat", 0.6, 6, layout="pip", thought="s5a_cat#0"),
        Shot("s5a_cat", 4.0, 4, speed=1.5, layout="world"),
        Shot("s5a_cat", 9.0, 4, layout="world", zoom=1.12),       # the pounce
        Shot("s5b_visitor", 2.3, 6, layout="pip", thought="s5b_visitor#0"),
        Shot("s5b_visitor", 10.0, 8, layout="world", zoom=1.08),  # the wave
        Shot("s5b_visitor", 2.3, 4, layout="cam"),
    ]),
    Act("5b 跳舞", [                                                 # 1:08  20 s
        Card("兴致来了", "跳一段", beats=4, accent="DANCE"),
        Shot("s5c_dance", 0.4, 6, layout="cam", thought="s5c_dance#0"),
        Shot("s5c_dance", 1.5, 8, layout="world"),                 # the orbit begins
        Shot("s5c_dance", 5.5, 4, layout="world", zoom=1.15),
        Shot("s5c_dance", 7.5, 2, layout="cam"),
        Shot("s5c_dance", 9.0, 6, layout="world"),
        Shot("s5c_dance", 12.0, 2, layout="world", zoom=1.12),
        Shot("s5c_dance", 13.5, 2, layout="cam"),
        Shot("s5c_dance", 15.0, 6, layout="world", zoom=1.06),     # the orbit ends
    ]),
    Act("6 照顾自己", [                                              # 1:28  12 s
        Card("电量低了？", "它自己回去充电", beats=4, accent="AUTONOMY"),
        Shot("s6_dock", 0.2, 4, layout="cam", thought="s6_dock#0"),
        Shot("s6_dock", 2.4, 6, speed=3.0, layout="world"),
        Shot("s6_dock", 14.0, 6, layout="pip", title="安全的事，交给代码", sub="充电 · 避障 · 防摔"),
        Shot("s6_dock", 18.0, 4, speed=4.0, layout="cam"),
    ]),
    Act("7 结尾", [                                                  # 1:40  10 s
        Shot("s7_outro", 4.0, 10, speed=1.0, layout="world"),
        Card("跳跳", "下一站：你家客厅", beats=10, accent="DeepSeek × YOLO26 × Jumper"),
    ]),
]


# ── drawing the text ──────────────────────────────────────────────────────────

ACCENT = (255, 112, 67)   # the crab's orange-red
INK = (245, 245, 245)


def _font(px: int, bold: bool = False):
    from PIL import ImageFont

    from pet.sim.osd import FONTS

    bold_first = ["C:/Windows/Fonts/msyhbd.ttc",
                  "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"]
    for f in (bold_first if bold else []) + list(FONTS):
        if Path(f).exists():
            return ImageFont.truetype(f, px)
    return ImageFont.load_default()


def card_png(c: Card, w: int, h: int, path: Path) -> None:
    """Black, a thin accent rule, the tag line, the big title, the small line."""
    from PIL import Image, ImageDraw

    k = w / 1920
    img = Image.new("RGB", (w, h), (8, 8, 10))
    d = ImageDraw.Draw(img)
    big, small, tag = _font(round(118 * k), True), _font(round(44 * k)), _font(round(30 * k), True)
    cy = h // 2
    bw = d.textlength(c.big, font=big)
    d.text(((w - bw) / 2, cy - round(95 * k)), c.big, font=big, fill=INK)
    if c.accent:
        tw = d.textlength(c.accent, font=tag)
        d.text(((w - tw) / 2, cy - round(150 * k)), c.accent, font=tag, fill=ACCENT)
    if c.small:
        sw = d.textlength(c.small, font=small)
        d.text(((w - sw) / 2, cy + round(55 * k)), c.small, font=small, fill=(190, 190, 195))
    rw = round(80 * k)
    d.rectangle(((w - rw) / 2, cy + round(38 * k), (w + rw) / 2, cy + round(42 * k)), fill=ACCENT)
    img.save(path)


def overlay_png(s: Shot, thoughts: dict, w: int, h: int, path: Path) -> bool:  # noqa: C901
    """The shot's callout (top-left) and DeepSeek's line (bottom centre) on a
    transparent canvas. False when there is nothing to draw."""
    from PIL import Image, ImageDraw

    line = thoughts.get(s.thought, s.thought) if s.thought else ""
    if not (s.title or line):
        return False
    k = w / 1920
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    if s.title:
        # In the robot's view its own OSD has the corners; go top-centre there.
        if s.layout == "cam":
            tw_ = d.textlength(s.title, font=_font(round(58 * k), True))
            x, y = round((w - tw_) / 2 - 28 * k), round(70 * k)
        else:
            x, y = round(90 * k), round(80 * k)
        d.rectangle((x, y, x + round(8 * k), y + round(110 * k if s.sub else 66 * k)), fill=ACCENT)
        d.text((x + round(28 * k), y - round(6 * k)), s.title, font=_font(round(58 * k), True),
               fill=INK, stroke_width=round(3 * k), stroke_fill=(0, 0, 0))
        if s.sub:
            d.text((x + round(30 * k), y + round(66 * k)), s.sub, font=_font(round(34 * k)),
                   fill=(225, 225, 228), stroke_width=round(2 * k), stroke_fill=(0, 0, 0))
    if line:
        f = _font(round(50 * k), True)
        label = "DeepSeek 想："
        lf = _font(round(30 * k), True)
        tw = d.textlength(line, font=f)
        lw = d.textlength(label, font=lf)
        pad = round(26 * k)
        bw, bh = tw + lw + 3 * pad, round(92 * k)
        # In the robot's view, sit exactly over its own speech bubble.
        if s.layout == "cam":
            bh = round(112 * k)
            x0, y0 = (w - bw) / 2, h - round(195 * k)
        else:
            x0, y0 = (w - bw) / 2, h - round(150 * k)
        d.rounded_rectangle((x0, y0, x0 + bw, y0 + bh), radius=round(18 * k), fill=(10, 10, 14, 200))
        d.text((x0 + pad, y0 + (bh - lf.size) / 2 - round(2 * k)), label, font=lf, fill=ACCENT)
        d.text((x0 + 2 * pad + lw, y0 + (bh - f.size) / 2 - round(6 * k)), line, font=f, fill=INK)
    img.save(path)
    return True


# ── one shot -> one segment ──────────────────────────────────────────────────


def _ff(*args) -> None:
    subprocess.run(["ffmpeg", "-v", "error", "-y", *args], check=True)


def _enc(w: int) -> list[str]:
    # Same codec, size, rate and pixel format for every segment, so the concat
    # demuxer can join them without re-encoding.
    return ["-c:v", "libx264", "-preset", "veryfast" if w < 1500 else "medium",
            "-crf", "18", "-pix_fmt", "yuv420p", "-r", str(FPS), "-an"]


def render_shot(s: Shot, thoughts: dict, w: int, h: int, out: Path, tmp: Path) -> None:
    world, cam = CLIPS / f"{s.clip}_world.mp4", CLIPS / f"{s.clip}_cam.mp4"
    dur = s.seconds
    src = dur * s.speed  # seconds of source used
    n = round(dur * FPS)
    # Retime, then a slow push-in: scale up over the shot and crop back to size.
    z = s.zoom
    push = (f"scale=w='{w}*(1+({z}-1)*t/{dur})':h=-2:eval=frame,crop={w}:{h},"
            if z != 1.0 else f"scale={w}:{h},")
    retime = f"trim=start={s.t_in}:duration={src},setpts=(PTS-STARTPTS)/{s.speed},"
    inputs = ["-i", str(world), "-i", str(cam)]
    if s.layout == "world":
        graph = f"[0:v]{retime}fps={FPS},{push}setsar=1[v]"
    elif s.layout == "cam":
        # The robot's view, full frame: 4:3 centred on a blurred copy of itself.
        graph = (f"[1:v]{retime}fps={FPS},split[a][b];"
                 f"[a]scale={w}:{h},boxblur=40:2,eq=brightness=-0.15[bg];"
                 f"[b]scale=-2:{h}[fg];[bg][fg]overlay=(W-w)/2:0,setsar=1[v]")
    elif s.layout == "pip":
        pw = round(w * 0.30)
        m = round(w * 0.025)
        graph = (f"[0:v]{retime}fps={FPS},{push}setsar=1[bg];"
                 f"[1:v]{retime}fps={FPS},scale={pw}:-2,pad=iw+6:ih+6:3:3:color=0xFF7043[pp];"
                 f"[bg][pp]overlay=W-w-{m}:{m},setsar=1[v]")
    elif s.layout == "split":
        # Third person on the left 60 %, the robot's view on the right.
        lw = round(w * 0.6) // 2 * 2
        rw = w - lw
        graph = (f"[0:v]{retime}fps={FPS},scale=-2:{h},crop={lw}:{h}[l];"
                 f"[1:v]{retime}fps={FPS},split[ca][cb];"
                 f"[ca]scale=-2:{h},crop={rw}:{h},boxblur=30:2,eq=brightness=-0.2[rb];"
                 f"[cb]scale={rw}:-2[rf];[rb][rf]overlay=0:(H-h)/2[r];"
                 f"[l][r]hstack=inputs=2,setsar=1[v]")
    else:
        raise ValueError(s.layout)
    ov = tmp / f"{out.stem}_ov.png"
    if overlay_png(s, thoughts, w, h, ov):
        inputs += ["-loop", "1", "-i", str(ov)]
        # Text pops in after 4 frames and out 4 frames before the cut.
        graph = graph.replace("[v]", "[pic]") + \
            f";[pic][2:v]overlay=0:0:enable='between(t,0.13,{dur - 0.13:.2f})'[v]"
    # A short fade from black at the head of each act is done by the cards;
    # shots cut hard, as a launch film does.
    _ff(*inputs, "-filter_complex", graph, "-map", "[v]", "-frames:v", str(n), *_enc(w),
        str(out))


def render_card(c: Card, w: int, h: int, out: Path, tmp: Path) -> None:
    png = tmp / f"{out.stem}.png"
    card_png(c, w, h, png)
    dur = c.beats * BEAT
    n = round(dur * FPS)
    fade = min(0.25, dur / 4)
    _ff("-loop", "1", "-i", str(png), "-vf",
        f"fps={FPS},fade=t=in:st=0:d={fade},fade=t=out:st={dur - fade:.2f}:d={fade},"
        f"scale={w}:{h},setsar=1", "-frames:v", str(n), *_enc(w), str(out))


# ── the whole film ───────────────────────────────────────────────────────────


def srt_time(t: float) -> str:
    ms = round(t * 1000)
    return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"


def write_guides(out_dir: Path) -> None:
    """剪辑表.txt (what is where), and the narration as an .srt placed act by
    act: each act's lines start just after its title card."""
    lines = [ln.strip() for ln in (HERE / "旁白_剪映朗读.txt").read_text("utf-8").splitlines()
             if ln.strip()]
    #: Which narration lines belong to which act (旁白_剪映朗读.txt, 1-based).
    per_act = [(1, 2), (3, 4), (5, 7), (8, 9), (10, 12), None, (13, 14), (15, 16)]
    table, srt, t, k = [], [], 0.0, 1
    for act, per_act_lines in zip(EDIT, per_act):
        start = t
        table.append(f"\n{act.name}  {srt_time(t)[3:8]}")
        for it in act.items:
            d = it.beats * BEAT
            if isinstance(it, Card):
                table.append(f"  {t:5.1f}s  +{d:4.1f}s  字卡：{it.big}  {it.small}")
            else:
                table.append(f"  {t:5.1f}s  +{d:4.1f}s  {it.clip} {it.layout:5} 从 {it.t_in:.1f}s"
                             f"{f' ×{it.speed:g}' if it.speed != 1 else ''}"
                             f"{f'  [{it.title}]' if it.title else ''}")
            t += d
        if per_act_lines is None:
            continue
        a, b = per_act_lines
        # Spread the act's lines over the act, leaving its first card clear.
        first_card = act.items[0].beats * BEAT if isinstance(act.items[0], Card) else 0.0
        span = (t - start - first_card) / (b - a + 1)
        for i, n in enumerate(range(a, b + 1)):
            s0 = start + first_card + i * span
            srt.append(f"{k}\n{srt_time(s0 + 0.1)} --> {srt_time(s0 + span - 0.1)}\n{lines[n - 1]}\n")
            k += 1
    (out_dir / "剪辑表.txt").write_text("\n".join(table).strip() + "\n", "utf-8")
    (out_dir / "旁白字幕.srt").write_text("\n".join(srt), "utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--draft", action="store_true", help="960x540, fast")
    ap.add_argument("--only", default=None, help="render only acts whose name contains this")
    ap.add_argument("--force", action="store_true", help="re-render every segment")
    args = ap.parse_args()
    w, h = (960, 540) if args.draft else (1920, 1080)
    thoughts = json.loads((HERE / "thoughts.json").read_text("utf-8"))
    out = HERE / ("成片_草稿.mp4" if args.draft else "成片_无旁白.mp4")
    seg_dir = HERE / "segments" / f"{w}x{h}"
    seg_dir.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp())
    segs, k = [], 0
    for act in EDIT:
        for it in act.items:
            k += 1
            seg = seg_dir / f"{k:02d}.mp4"
            segs.append(seg)
            if args.only and args.only not in act.name:
                continue
            # Skip a segment whose shot, clip and text have not changed.
            src = CLIPS / f"{it.clip}_world.mp4" if isinstance(it, Shot) else None
            sig = repr(it) + (f"|{src.stat().st_mtime_ns}" if src else "") + \
                (f"|{thoughts.get(it.thought, '')}" if isinstance(it, Shot) else "")
            stamp = seg.with_suffix(".sig")
            if seg.exists() and stamp.exists() and stamp.read_text("utf-8") == sig \
                    and not args.force:
                continue
            if isinstance(it, Card):
                render_card(it, w, h, seg, tmp)
                what = f"字卡 {it.big}"
            else:
                render_shot(it, thoughts, w, h, seg, tmp)
                what = f"{it.clip} {it.layout}"
            stamp.write_text(sig, "utf-8")
            print(f"[cut] {k:02d} {act.name}  {what}", flush=True)
    for old in seg_dir.glob("*.mp4"):
        if old not in segs:
            old.unlink()
            old.with_suffix(".sig").unlink(missing_ok=True)
    missing = [s for s in segs if not s.exists()]
    if missing:
        print(f"[cut] 还差 {len(missing)} 段没渲染（{', '.join(s.stem for s in missing)}），先不拼")
        return 0
    lst = tmp / "list.txt"
    lst.write_text("".join(f"file '{s.as_posix()}'\n" for s in segs), "utf-8")
    _ff("-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", "-movflags", "+faststart",
        str(out))
    write_guides(HERE)
    shutil.rmtree(tmp, ignore_errors=True)
    dur = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of",
                          "csv=p=0", str(out)], capture_output=True, text=True).stdout.strip()
    print(f"[cut] 完成：{out.name}，{float(dur):.1f} 秒；剪辑表.txt、旁白字幕.srt 也写好了")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
