"""Hear back every narration line with MiMo-V2.5-ASR and regenerate the ones
that do not match the script (up to --tries times each).

    python check_voice.py 苏打
"""
from __future__ import annotations

import base64, difflib, json, re, sys, urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_voice as M  # noqa: E402

#: Homophones the recogniser cannot tell apart; "DeepSeek"/"YOLO" in any case.
SAME = str.maketrans({"他": "它", "她": "它", "儿": ""})


def norm(s: str) -> str:
    return re.sub(r"[\s，。、：！？,.:!?…~～\-]", "", s).lower().translate(SAME)


def hear(wav: bytes, api_key: str) -> str:
    body = {"model": "mimo-v2.5-asr", "messages": [{"role": "user", "content": [
        {"type": "input_audio", "input_audio": {"data": base64.b64encode(wav).decode(),
                                                "format": "wav"}}]}]}
    req = urllib.request.Request(M.URL, data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json",
                                          "Authorization": f"Bearer {api_key}"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read())["choices"][0]["message"]["content"] or ""


def score(text: str, heard: str) -> float:
    return difflib.SequenceMatcher(None, norm(text), norm(heard)).ratio()


def main() -> int:
    voice = sys.argv[1] if len(sys.argv) > 1 else "苏打"
    tries = 4
    only = [int(a) for a in sys.argv[2:]] or None
    k = M.key()
    lines = [ln.strip() for ln in M.TEXT.read_text("utf-8").splitlines() if ln.strip()]
    d = M.OUT / voice
    for n, text in enumerate(lines, 1):
        if only and n not in only:
            continue
        f = d / f"{n:02d}.wav"
        best = (score(text, h := hear(f.read_bytes(), k)), f.read_bytes(), h)
        t = 0
        while best[0] < 0.95 and t < tries:
            t += 1
            wav = M.say(text, voice, k)
            s = score(text, h := hear(wav, k))
            if s > best[0]:
                best = (s, wav, h)
        f.write_bytes(best[1])
        mark = "OK " if best[0] >= 0.95 else "!! "
        print(f"{mark}{n:02d} {best[0]:.2f} (重试 {t})  听到：{best[2]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
