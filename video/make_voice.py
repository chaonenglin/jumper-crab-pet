"""The narration, from 旁白_剪映朗读.txt, with Xiaomi MiMo-V2.5-TTS.

    python make_voice.py                  # every voice in VOICES
    python make_voice.py 苏打             # one voice
    python make_voice.py 苏打 --redo 5    # regenerate line 5 only

Writes video/voice/<voice>/NN.wav (one per line, numbered as in the text file)
and video/voice/<voice>_旁白全文.wav (all of them with a short pause between),
plus <voice>_时间轴.txt with each line's start and length.

The key comes from MIMO_API_KEY or jumper-crab-pet/mimo.key (git-ignored). Standard
library only; ffmpeg is used to join and measure.
"""

from __future__ import annotations

import base64
import io
import json
import os
import sys
import time
import urllib.error
import urllib.request
import wave
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "voice"
TEXT = HERE / "旁白_剪映朗读.txt"
URL = "https://api.xiaomimimo.com/v1/chat/completions"
VOICES = ("冰糖", "茉莉", "苏打", "白桦")
GAP_S = 0.10  # silence between lines in the joined file

#: The director's note for every line: the same note keeps the read consistent.
STYLE = ("理工男科技 UP 主测评解说，语速非常快，像连珠炮一样一口气往下讲，充满激情和兴奋，"
         "讲到技术点时眼睛发光的那种热情。几乎没有停顿，句尾不拖，干脆有力，重点词加重。"
         "年轻男生，口语化，不要播音腔。英文 DeepSeek、YOLO26 按原样读。")
#: An inline style tag at the start of every line (MiMo audio-tag control):
#: with it the read is ~7 characters a second, without ~5.
TAG = "(兴奋 干练 语速很快)"


def key() -> str:
    k = os.environ.get("MIMO_API_KEY", "").strip()
    if not k:
        f = HERE.parent / "mimo.key"
        k = f.read_text("utf-8-sig").strip() if f.exists() else ""
    if not k:
        sys.exit("没有 MiMo key：设置 MIMO_API_KEY，或放在 jumper-crab-pet/mimo.key")
    return k


def say(text: str, voice: str, api_key: str, tries: int = 3) -> bytes:
    body = {"model": "mimo-v2.5-tts",
            "messages": [{"role": "user", "content": STYLE},
                         {"role": "assistant", "content": TAG + text}],
            "audio": {"format": "wav", "voice": voice}}
    for attempt in range(tries):
        req = urllib.request.Request(URL, data=json.dumps(body).encode("utf-8"), method="POST",
                                     headers={"Content-Type": "application/json",
                                              "Authorization": f"Bearer {api_key}"})
        try:
            with urllib.request.urlopen(req, timeout=90) as r:
                d = json.loads(r.read())
            return base64.b64decode(d["choices"][0]["message"]["audio"]["data"])
        except (urllib.error.URLError, TimeoutError, KeyError) as e:
            if isinstance(e, urllib.error.HTTPError) and e.code in (401, 402, 403):
                sys.exit(f"MiMo 拒绝了请求（HTTP {e.code}）：key 不对或没有额度")
            if attempt == tries - 1:
                raise
            time.sleep(2 + 3 * attempt)
    raise RuntimeError("unreachable")


def wav_info(data: bytes) -> tuple[int, int, int, bytes]:
    with wave.open(io.BytesIO(data)) as w:
        return w.getframerate(), w.getnchannels(), w.getsampwidth(), w.readframes(w.getnframes())


def main() -> int:
    args = [a for a in sys.argv[1:]]
    redo = None
    if "--redo" in args:
        i = args.index("--redo")
        redo = int(args[i + 1])
        del args[i:i + 2]
    voices = args or list(VOICES)
    lines = [ln.strip() for ln in TEXT.read_text("utf-8").splitlines() if ln.strip()]
    api_key = key()
    for voice in voices:
        d = OUT / voice
        d.mkdir(parents=True, exist_ok=True)
        for n, text in enumerate(lines, 1):
            f = d / f"{n:02d}.wav"
            if f.exists() and redo != n:
                continue
            if redo is not None and redo != n:
                continue
            f.write_bytes(say(text, voice, api_key))
            print(f"[voice] {voice} {n:02d} {text}")
        # Join, with a pause between lines, and write the timeline.
        rate = ch = sw = None
        pcm, timeline, t = [], [], 0.0
        for n, text in enumerate(lines, 1):
            r, c, s, frames = wav_info((d / f"{n:02d}.wav").read_bytes())
            rate, ch, sw = rate or r, ch or c, sw or s
            dur = len(frames) / (r * c * s)
            timeline.append(f"{n:02d}  {t:6.2f}s  长 {dur:4.1f}s  {text}")
            pcm.append(frames)
            pcm.append(b"\0" * int(GAP_S * r) * c * s)
            t += dur + GAP_S
        full = OUT / f"{voice}_旁白全文.wav"
        with wave.open(str(full), "wb") as w:
            w.setnchannels(ch)
            w.setsampwidth(sw)
            w.setframerate(rate)
            w.writeframes(b"".join(pcm))
        (OUT / f"{voice}_时间轴.txt").write_text("\n".join(timeline) + "\n", "utf-8")
        print(f"[voice] {voice}：{len(lines)} 句，共 {t:.1f} 秒 -> {full.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
