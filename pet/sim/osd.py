"""The camera window's on-screen display, in Chinese.

OpenCV's `putText` has Hershey fonts only, which have no CJK glyphs -- Chinese
comes out as "???". The text is drawn with Pillow instead, from a system CJK
font, onto a translucent panel. Microsoft YaHei on Windows; the Noto / PingFang
/ WenQuanYi fallbacks are for macOS and Linux.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONTS = (
    "C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/msyhbd.ttc", "C:/Windows/Fonts/simhei.ttf",
    "C:/Windows/Fonts/simsun.ttc",
    "/System/Library/Fonts/PingFang.ttc", "/System/Library/Fonts/STHeiti Medium.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
)


def find_font() -> str | None:
    return next((f for f in FONTS if Path(f).exists()), None)


@dataclass
class Status:
    mode: str        # controller mode, already in Chinese
    behaviour: str
    mood: str
    battery: float   # 0..1
    charging: bool
    fps: float | None  # None hides it (--clean-osd)
    sees: list[str]  # confirmed classes, in Chinese
    note: str = ""   # what the guard is doing, in Chinese
    #: Who is deciding ("DeepSeek", "规则…"); empty when there is no DeepSeek.
    brain_label: str = ""
    #: DeepSeek's line for the audience, shown as a speech bubble.
    thought: str = ""


class Osd:
    """Draws a `Status` onto a BGR frame. Scales with the frame's width."""

    def __init__(self, font: str | None = None, width: int = 640) -> None:
        self.width = width
        self.font_path = font or find_font()
        self._fonts: dict[int, ImageFont.ImageFont] = {}
        if self.font_path is None:
            print("[pet] no CJK font found; the camera window's text may show as boxes")

    def _font(self, px: int):
        if px not in self._fonts:
            self._fonts[px] = (ImageFont.truetype(self.font_path, px) if self.font_path
                               else ImageFont.load_default())
        return self._fonts[px]

    def draw(self, bgr: np.ndarray, st: Status, boxes=()) -> np.ndarray:
        """`boxes`: [(label, conf, (x1, y1, x2, y2), confirmed)], label in Chinese.

        A confirmed box (one the brain hears about) is drawn solid; a candidate
        still waiting on `confirm_hits` is drawn thin and grey.
        """
        # The camera renders 320 x 240; text drawn at that size and then blown up
        # by the window is a blur. Draw at the window's size instead.
        h0, w0 = bgr.shape[:2]
        up = max(1.0, self.width / w0)
        img = Image.fromarray(bgr[..., ::-1])
        if up > 1.0:
            img = img.resize((round(w0 * up), round(h0 * up)), Image.BILINEAR)
            boxes = [(lb, c, tuple(v * up for v in b), ok) for lb, c, b, ok in boxes]
        img = img.convert("RGBA")
        w, h = img.size
        k = w / 640
        layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
        dr = ImageDraw.Draw(layer)
        big, small = self._font(round(18 * k)), self._font(round(13 * k))
        pad = round(8 * k)

        for label, conf, (x1, y1, x2, y2), confirmed in boxes:
            col = (255, 170, 40, 255) if confirmed else (190, 190, 190, 200)
            dr.rectangle((x1, y1, x2, y2), outline=col, width=max(1, round((3 if confirmed
                                                                           else 1) * k)))
            text = f"{label} {conf:.2f}"
            tw = dr.textlength(text, font=small)
            ty = max(0, y1 - small.size - round(6 * k))
            dr.rectangle((x1, ty, x1 + tw + round(8 * k), ty + small.size + round(6 * k)),
                         fill=col)
            dr.text((x1 + round(4 * k), ty + round(2 * k)), text, font=small,
                    fill=(20, 20, 20, 255))

        # Top-left panel: what it is doing and how it feels.
        line1 = f"{st.behaviour} · {st.mood}"
        line2 = st.mode + (f"  {st.fps:.1f} 帧/秒" if st.fps is not None else "")
        if st.note:
            line2 += f"  {st.note}"
        tw = max(dr.textlength(line1, font=big), dr.textlength(line2, font=small))
        box_h = round(48 * k)
        dr.rounded_rectangle((pad, pad, pad + tw + 2 * pad, pad + box_h), radius=round(6 * k),
                             fill=(0, 0, 0, 140))
        dr.text((2 * pad, pad + round(4 * k)), line1, font=big, fill=(255, 255, 255, 255))
        dr.text((2 * pad, pad + round(28 * k)), line2, font=small, fill=(200, 200, 200, 255))

        # Top-right: the battery, drawn as a battery.
        pct = max(0, min(100, round(st.battery * 100)))
        if st.charging:
            col, label = (80, 220, 120), f"{pct}% 充电中"
        elif pct > 60:
            col, label = (235, 235, 235), f"{pct}%"
        elif pct > 30:
            col, label = (250, 200, 60), f"{pct}%"
        else:
            col, label = (240, 80, 70), f"{pct}% 电量低"
        bw, bh = round(46 * k), round(20 * k)
        lw = dr.textlength(label, font=small)
        x1 = w - pad
        x0 = x1 - bw - round(6 * k) - lw - 3 * pad
        dr.rounded_rectangle((x0, pad, x1, pad + round(32 * k)), radius=round(6 * k),
                             fill=(0, 0, 0, 140))
        bx, by = x0 + pad, pad + round(6 * k)
        dr.rounded_rectangle((bx, by, bx + bw, by + bh), radius=round(3 * k),
                             outline=(*col, 255), width=max(1, round(2 * k)))
        dr.rectangle((bx + bw + 1, by + bh * 0.3, bx + bw + round(4 * k), by + bh * 0.7),
                     fill=(*col, 255))
        inner = round(3 * k)
        fill_w = (bw - 2 * inner) * pct / 100
        if fill_w > 0:
            dr.rectangle((bx + inner, by + inner, bx + inner + fill_w, by + bh - inner),
                         fill=(*col, 255))
        if st.charging:  # a bolt over the battery
            cx, cy = bx + bw / 2, by + bh / 2
            s = bh * 0.42
            dr.polygon([(cx + s * 0.25, cy - s), (cx - s * 0.45, cy + s * 0.12),
                        (cx - s * 0.02, cy + s * 0.12), (cx - s * 0.25, cy + s),
                        (cx + s * 0.45, cy - s * 0.12), (cx + s * 0.02, cy - s * 0.12)],
                       fill=(20, 20, 20, 255))
        dr.text((bx + bw + round(10 * k), by + (bh - small.size) / 2 - round(1 * k)), label,
                font=small, fill=(*col, 255))

        # Under the battery: who is deciding.
        if st.brain_label:
            col = (120, 200, 255) if st.brain_label.startswith("DeepSeek") else (200, 200, 200)
            lw = dr.textlength(st.brain_label, font=small)
            y0 = pad + round(38 * k)
            dr.rounded_rectangle((w - pad - lw - 2 * pad, y0, w - pad, y0 + round(24 * k)),
                                 radius=round(6 * k), fill=(0, 0, 0, 140))
            dr.text((w - pad - lw - pad, y0 + round(4 * k)), st.brain_label, font=small,
                    fill=(*col, 255))

        # DeepSeek's thought: a speech bubble, centred above the bottom bar.
        if st.thought:
            text = f"“{st.thought}”"
            tw = dr.textlength(text, font=big)
            bh = round(34 * k)
            x0 = (w - tw) / 2 - 2 * pad
            y1 = h - pad - round(34 * k)
            y0 = y1 - bh
            dr.rounded_rectangle((x0, y0, x0 + tw + 4 * pad, y1), radius=round(12 * k),
                                 fill=(255, 255, 255, 225))
            cx = w / 2
            dr.polygon([(cx - 8 * k, y1), (cx + 8 * k, y1), (cx, y1 + 9 * k)],
                       fill=(255, 255, 255, 225))
            dr.text((x0 + 2 * pad, y0 + (bh - big.size) / 2 - round(2 * k)), text, font=big,
                    fill=(30, 30, 40, 255))

        # Bottom: what it is looking at.
        if st.sees:
            text = "看到：" + "、".join(st.sees)
            tw = dr.textlength(text, font=small)
            y0 = h - pad - round(26 * k)
            dr.rounded_rectangle((pad, y0, pad + tw + 2 * pad, h - pad), radius=round(6 * k),
                                 fill=(0, 0, 0, 140))
            dr.text((2 * pad, y0 + round(5 * k)), text, font=small, fill=(255, 255, 255, 255))

        out = Image.alpha_composite(img, layer).convert("RGB")
        return np.ascontiguousarray(np.asarray(out)[..., ::-1])
