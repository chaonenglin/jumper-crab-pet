"""An original soundtrack for the cut, synthesised here -- no samples, no
licences to worry about -- and scored to make_cut.py's own timeline.

    python make_bgm.py            # -> video/bgm.wav, and 成片_配乐.mp4 if the cut exists
    python make_bgm.py --no-mux   # the music only

120 bpm in C major, the same beat grid the edit is cut on, so every cut lands
on a beat. What plays where follows the acts:

    title cards     the band stops on the beat before, a hit and a riser on the card
    开场             a lone arpeggio, curious
    它是谁 / 大脑    the beat comes in; bass, then chords
    看见 / 互动      full band, a lead melody
    跳舞             the drop: four-on-the-floor, offbeat stabs, the lead an octave up
    照顾自己         half-time, filtered, quiet: a pet going to lie down
    结尾             the arpeggio again, the chords ring out

Mixed for narration on top: the melody stays out of the voice's band while an
act has narration (旁白字幕.srt), and the master sits around -18 LUFS.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

SR = 44100
BPM = 120
BEAT = 60 / BPM          # 0.5 s, make_cut.BEAT
BAR = 4 * BEAT
RNG = np.random.default_rng(7)

# C major, I-V-vi-IV (C G Am F); the dance flips to vi-IV-I-V for lift.
PROG = [(60, 64, 67), (55, 59, 62), (57, 60, 64), (53, 57, 60)]
PROG_DANCE = [(57, 60, 64), (53, 57, 60), (60, 64, 67), (55, 59, 62)]


def hz(m: float) -> float:
    return 440.0 * 2 ** ((m - 69) / 12)


# ── instruments ──────────────────────────────────────────────────────────────


def env(n: int, a: float, d: float, s: float, r: float) -> np.ndarray:
    """ADSR over n samples; a, d, r in seconds, s a level."""
    a_n, d_n, r_n = int(a * SR), int(d * SR), int(r * SR)
    sus = max(0, n - a_n - d_n - r_n)
    e = np.concatenate([np.linspace(0, 1, a_n, endpoint=False),
                        np.linspace(1, s, d_n, endpoint=False), np.full(sus, s),
                        np.linspace(s, 0, r_n)])
    return np.pad(e, (0, max(0, n - len(e))))[:n]


def osc(f: float, n: int, kind: str = "saw", detune: float = 0.0) -> np.ndarray:
    t = np.arange(n) / SR
    if kind == "sine":
        return np.sin(2 * np.pi * f * t)
    if kind == "tri":
        return 2 * np.abs(2 * ((f * t) % 1) - 1) - 1
    # A band-limited-ish saw: a few harmonics, plus a detuned twin for width.
    out = np.zeros(n)
    for k in range(1, 12):
        if f * k > SR / 2.2:
            break
        out += np.sin(2 * np.pi * f * k * t) / k
        if detune:
            out += np.sin(2 * np.pi * f * (1 + detune) * k * t) / k
    return out / (2 if detune else 1)


def lowpass(x: np.ndarray, cutoff: float) -> np.ndarray:
    """2nd-order Butterworth lowpass (scipy is in the jumper venv already)."""
    from scipy.signal import butter, sosfilt

    return sosfilt(butter(2, min(cutoff, SR * 0.45), "low", fs=SR, output="sos"), x)


def highpass(x: np.ndarray, cutoff: float) -> np.ndarray:
    from scipy.signal import butter, sosfilt

    return sosfilt(butter(2, cutoff, "high", fs=SR, output="sos"), x)


def kick(n=int(0.35 * SR)) -> np.ndarray:
    t = np.arange(n) / SR
    f = 50 + 110 * np.exp(-t * 28)
    ph = 2 * np.pi * np.cumsum(f) / SR
    return np.sin(ph) * np.exp(-t * 9) + 0.15 * np.sin(ph * 2) * np.exp(-t * 30)


def snare(n=int(0.25 * SR)) -> np.ndarray:
    t = np.arange(n) / SR
    noise = RNG.normal(0, 1, n)
    noise = noise - np.concatenate([[0], noise[:-1]]) * 0.6  # brighter
    return 0.55 * noise * np.exp(-t * 18) + 0.5 * np.sin(2 * np.pi * 190 * t) * np.exp(-t * 25)


def hat(open_: bool = False) -> np.ndarray:
    n = int((0.18 if open_ else 0.05) * SR)
    t = np.arange(n) / SR
    noise = RNG.normal(0, 1, n)
    noise = noise - np.concatenate([[0], noise[:-1]])  # high-pass
    return noise * np.exp(-t * (14 if open_ else 70)) * 0.35


def clap() -> np.ndarray:
    n = int(0.2 * SR)
    t = np.arange(n) / SR
    noise = RNG.normal(0, 1, n)
    burst = sum(np.exp(-np.clip(t - d, 0, None) * 80) * (t >= d) for d in (0, 0.01, 0.02))
    return noise * (burst * 0.4 + np.exp(-t * 12) * 0.5) * 0.5


def impact() -> np.ndarray:
    """The hit on a title card: a deep boom and a noise splash."""
    n = int(1.6 * SR)
    t = np.arange(n) / SR
    f = 38 + 60 * np.exp(-t * 6)
    boom = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 2.2)
    splash = RNG.normal(0, 1, n) * np.exp(-t * 3.5) * 0.25
    return boom + lowpass(splash, 3000)


def riser(seconds: float) -> np.ndarray:
    """Filtered noise and a rising tone, swelling into a card."""
    n = int(seconds * SR)
    t = np.arange(n) / SR
    u = t / seconds
    tone = np.sin(2 * np.pi * np.cumsum(300 + 1500 * u ** 2) / SR) * 0.15
    noise = RNG.normal(0, 1, n)
    noise = noise - np.concatenate([[0], noise[:-1]])
    return (noise * 0.18 + tone) * u ** 2.5


# ── the score, from the edit ─────────────────────────────────────────────────

#: Per act: which parts play. Keyed by the start of make_cut's act name.
ARRANGE = {
    "1":  dict(arp=1, kick=0, hats=0, bass=0, chords=0, lead=0, energy=0.55, cut=1800),
    "2":  dict(arp=1, kick=1, hats=1, bass=1, chords=0, lead=0, energy=0.75, cut=4000),
    "3":  dict(arp=1, kick=1, hats=2, bass=1, chords=1, lead=0, energy=0.85, cut=6000),
    "4":  dict(arp=0, kick=1, hats=2, bass=1, chords=1, lead=1, energy=0.9, cut=8000),
    "5":  dict(arp=1, kick=1, hats=2, bass=1, chords=1, lead=1, energy=0.95, cut=9000),
    "5b": dict(arp=1, kick=2, hats=3, bass=2, chords=2, lead=2, energy=1.0, cut=12000),
    "6":  dict(arp=0, kick=3, hats=0, bass=1, chords=1, lead=0, energy=0.6, cut=1500),
    "7":  dict(arp=1, kick=0, hats=0, bass=0, chords=3, lead=0, energy=0.6, cut=3000),
}

#: The lead: a 2-bar motif per chord, in scale steps above the chord root.
#: (beat, semitones above the bar's root, length in beats)
MOTIF = [(0, 12, 1), (1, 16, 0.5), (1.5, 19, 0.5), (2, 16, 1), (3, 14, 0.5), (3.5, 12, 0.5),
         (4, 12, 1.5), (5.5, 7, 0.5), (6, 9, 1), (7, 12, 1)]


def timeline():
    """[(act name, start, end, [(card start, card end), ...])] from make_cut."""
    import make_cut as C

    out, t = [], 0.0
    for act in C.EDIT:
        start, cards = t, []
        for it in act.items:
            d = it.beats * C.BEAT
            if isinstance(it, C.Card):
                cards.append((t, t + d))
            t += d
        out.append((act.name, start, t, cards))
    return out, t


def place(buf: np.ndarray, sound: np.ndarray, t: float, gain: float = 1.0) -> None:
    i = int(round(t * SR))
    if i >= len(buf) or i < 0:
        return
    j = min(len(buf), i + len(sound))
    buf[i:j] += sound[:j - i] * gain


def note(m: float, seconds: float, kind="saw", a=0.005, d=0.08, s=0.6, r=0.08,
         detune=0.0) -> np.ndarray:
    n = int(seconds * SR)
    return osc(hz(m), n, kind, detune) * env(n, a, d, s, min(r, seconds / 2))


def score(total: float) -> np.ndarray:
    acts, _ = timeline()
    n = int((total + 2.0) * SR)
    drums, bass, chords, lead, arp, fx = (np.zeros(n) for _ in range(6))
    K, S, H, HO, CL = kick(), snare(), hat(), hat(True), clap()

    for name, a0, a1, cards in acts:
        key = name.split()[0]
        A = ARRANGE.get(key, ARRANGE["5"])
        prog = PROG_DANCE if key == "5b" else PROG
        in_card = lambda t: any(c0 - BEAT <= t < c1 for c0, c1 in cards)  # noqa: E731
        bar = 0
        t = a0
        while t < a1 - 1e-6:
            root = prog[bar % 4]
            for b in range(4):  # beats in the bar
                tb = t + b * BEAT
                if tb >= a1 - 1e-6:
                    break
                e = A["energy"]
                if in_card(tb):
                    # The beat drops out for the card and the beat before it; a
                    # soft pad and the arpeggio carry on underneath.
                    if b == 0:
                        for m in root:
                            place(chords, note(m, BAR * 0.98, "saw", a=0.2, d=0.4, s=0.5,
                                               r=0.6, detune=0.004), tb, 0.08)
                    seq = [root[0], root[1], root[2], root[1] + 12]
                    for k2 in range(2):
                        place(arp, note(seq[(b * 2 + k2) % 4] + 12, BEAT * 0.45, "tri", d=0.15,
                                        s=0.3, r=0.1), tb + k2 * BEAT / 2, 0.12)
                    continue
                # Drums.
                if A["kick"] == 1:
                    if b in (0, 2):
                        place(drums, K, tb, 0.9 * e)
                    if b in (1, 3):
                        place(drums, S, tb, 0.45 * e)
                elif A["kick"] == 2:  # four on the floor, claps on 2 and 4
                    place(drums, K, tb, 1.0)
                    if b in (1, 3):
                        place(drums, CL, tb, 0.5)
                        place(drums, S, tb, 0.25)
                elif A["kick"] == 3 and b == 0:  # half time
                    place(drums, K, tb, 0.6)
                if A["hats"]:
                    steps = {1: (0.5,), 2: (0, 0.5), 3: (0, 0.25, 0.5, 0.75)}[A["hats"]]
                    for st in steps:
                        open_ = A["hats"] >= 2 and st == 0.5
                        place(drums, HO if open_ else H, tb + st * BEAT, 0.5 * e)
                # Bass: root on the beat, octave on the off-beat when driving.
                if A["bass"]:
                    r0 = root[0] - 24
                    place(bass, note(r0, BEAT * 0.45, "saw", s=0.7), tb, 0.55 * e)
                    if A["bass"] == 2:
                        place(bass, note(r0 + 12, BEAT * 0.3, "saw", s=0.6), tb + BEAT / 2,
                              0.45)
                # Chords: a sustained pad, or off-beat stabs in the drop.
                if A["chords"] in (1, 3) and b == 0:
                    ln = BAR * (1.6 if A["chords"] == 3 else 0.98)
                    for m in root:
                        place(chords, note(m, ln, "saw", a=0.12, d=0.4, s=0.55, r=0.6,
                                           detune=0.004), tb, 0.13 * e)
                if A["chords"] == 2:
                    for m in root:
                        place(chords, note(m + 12, BEAT * 0.22, "saw", a=0.003, d=0.1, s=0.3,
                                           detune=0.006), tb + BEAT / 2, 0.16)
                # Arpeggio: chord tones in 8ths, triangle wave, gentle.
                if A["arp"]:
                    seq = [root[0], root[1], root[2], root[1] + 12]
                    for k in range(2):
                        m = seq[(b * 2 + k) % 4] + 12
                        place(arp, note(m, BEAT * 0.45, "tri", d=0.15, s=0.3, r=0.1),
                              tb + k * BEAT / 2, 0.22 * e)
            # Lead: the motif over two bars, an octave up in the drop.
            if A["lead"] and bar % 2 == 0:
                up = 12 if A["lead"] == 2 else 0
                for bt, semi, ln in MOTIF:
                    tn = t + bt * BEAT
                    if tn < a1 - 1e-6 and not in_card(tn):
                        place(lead, note(prog[bar % 4][0] + semi + up - 12, ln * BEAT * 0.9,
                                         "saw", a=0.01, d=0.1, s=0.5, r=0.12, detune=0.003),
                              tn, 0.12)
            bar += 1
            t += BAR
        # Cards: a riser into it, an impact on it.
        for c0, _c1 in cards:
            if c0 > 0.5:
                place(fx, riser(min(1.5, c0 - a0 + 1.0) if c0 - a0 > 0.2 else 1.0),
                      c0 - min(1.5, max(1.0, c0 - a0)), 0.5)
            place(fx, impact(), c0, 0.8)

    # Per-act filter sweep on the band (not the drums): the "cut" frequency
    # sets how open each act sounds.
    def swept(x):
        out = np.zeros(n)
        for name, a0, a1, _ in acts:
            A = ARRANGE.get(name.split()[0], ARRANGE["5"])
            i0, i1 = int(a0 * SR), min(n, int(a1 * SR))
            out[i0:i1] += lowpass(x[i0:i1 + 2048], A["cut"])[:i1 - i0]
        return out

    centre = swept(bass) + drums + fx
    wide = swept(chords + lead + arp)
    d = int(0.011 * SR)
    wide_r = np.concatenate([np.zeros(d), wide[:-d]])
    left = centre + wide
    right = centre + 0.6 * wide + 0.4 * wide_r
    # Glue: gentle saturation.
    st = np.tanh(np.stack([left, right], axis=1) * 1.4) / 1.4
    # Fade out over the last card.
    end = int(total * SR)
    fade = int(2.5 * SR)
    st[end - fade:end] *= np.linspace(1, 0, fade)[:, None]
    st = st[:end]
    return highpass(st.T, 30).T


# ── out ──────────────────────────────────────────────────────────────────────


def write_wav(path: Path, st: np.ndarray) -> None:
    pk = np.abs(st).max()
    st = st / pk * 0.89 if pk > 0 else st
    pcm = (st * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())


def loudnorm(src: Path, dst: Path, target: float = -18.0) -> None:
    """Two-pass loudnorm to `target` LUFS, true peak -1.5 dB."""
    import json

    r = subprocess.run(["ffmpeg", "-hide_banner", "-i", str(src), "-af",
                        f"loudnorm=I={target}:TP=-1.5:LRA=11:print_format=json", "-f", "null",
                        "-"], capture_output=True, text=True).stderr
    j = json.loads(r[r.rindex("{"):r.rindex("}") + 1])
    f = (f"loudnorm=I={target}:TP=-1.5:LRA=11:measured_I={j['input_i']}:"
         f"measured_TP={j['input_tp']}:measured_LRA={j['input_lra']}:"
         f"measured_thresh={j['input_thresh']}:offset={j['target_offset']}:linear=true")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(src), "-af", f, "-ar", str(SR),
                    str(dst)], check=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-mux", action="store_true", help="do not put it on the cut")
    args = ap.parse_args()
    acts, total = timeline()
    print(f"[bgm] {len(acts)} 段，{total:.1f} 秒，{BPM} bpm")
    raw = HERE / "bgm_raw.wav"
    write_wav(raw, score(total))
    out = HERE / "bgm.wav"
    loudnorm(raw, out)
    raw.unlink()
    print(f"[bgm] -> {out.name}")
    cut = HERE / "成片_无旁白.mp4"
    if cut.exists() and not args.no_mux:
        mixed = HERE / "成片_配乐.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(cut), "-i", str(out),
                        "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac",
                        "-b:a", "192k", "-shortest", str(mixed)], check=True)
        print(f"[bgm] -> {mixed.name}（画面 + 配乐，旁白待加）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
