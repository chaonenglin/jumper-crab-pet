"""DeepSeek as the pet's decision-maker.

DeepSeek only decides *what to do next*; the existing code still does all of the
doing. Each request carries a short summary of the pet's state and the large
objects in view; the reply is one command from a fixed vocabulary:

    move     {direction: forward|back|left|right|turn_left|turn_right, seconds}
    track    {target: <a class in view>, then: approach|follow|watch, trick?}
    perform  {trick: <one of the bundle's gestures, dances, the jump>}
    emote    {emotion: happy|curious|shy|sniff|notice}
    stay     {seconds}       stand and look about
    wander   {seconds}       the built-in random stroll

plus a `thought`, a short line shown on screen. The brain executes the command
with its own behaviours, so avoidance, the speed limits, the tilt fallback,
charging and startle all still apply -- DeepSeek cannot drive the robot into a
wall, run its battery flat or interrupt a dance. See `Brain._choose`.

Pure python: the transport is a callable, so the tests run without a network.
`DeepSeekClient` is the real one, on the standard library (no new package).

Requests are rate-limited (`Llm.period_s`, one a second by default), run one at
a time on a background thread, and a reply to a state more than `stale_s` old
is dropped. When DeepSeek has not answered well for `fallback_after_s`, the
rule-based brain takes over until it does.
"""

from __future__ import annotations

import json
import math
import os
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

from . import zh
from .config import TRICKS, Llm

#: Where the API key is read from when the environment does not have one.
KEY_FILE = Path(__file__).resolve().parents[1] / "deepseek.key"

DIRECTIONS = ("forward", "back", "left", "right", "turn_left", "turn_right")
EMOTIONS = ("happy", "curious", "shy", "sniff", "notice")
THEN = ("approach", "follow", "watch")
ACTIONS = ("move", "track", "perform", "emote", "stay", "wander")


@dataclass
class Command:
    """One validated decision. Everything in it has been checked."""

    action: str
    direction: str = ""
    seconds: float = 0.0
    target: str = ""      # a COCO class, as YOLO names it
    then: str = ""
    trick: str = ""
    emotion: str = ""
    thought: str = ""

    def describe(self) -> str:
        """One line in Chinese, for the log and the screen."""
        a = self.action
        if a == "move":
            return f"{MOVE_ZH[self.direction]} {self.seconds:.0f} 秒"
        if a == "track":
            s = f"{THEN_ZH[self.then]}{zh.cls(self.target)}"
            return s + (f"，然后{zh.mode(self.trick)}" if self.trick else "")
        if a == "perform":
            return zh.mode(self.trick)
        if a == "emote":
            return EMOTE_ZH[self.emotion]
        if a == "stay":
            return f"原地看看 {self.seconds:.0f} 秒"
        return f"随便逛逛 {self.seconds:.0f} 秒"


MOVE_ZH = {"forward": "往前走", "back": "后退", "left": "往左横走", "right": "往右横走",
           "turn_left": "左转", "turn_right": "右转"}
THEN_ZH = {"approach": "走向", "follow": "跟着", "watch": "盯着"}
EMOTE_ZH = {"happy": "开心扭扭", "curious": "凑近闻闻", "shy": "害羞躲开", "sniff": "嗅一嗅",
            "notice": "歪头看"}


class BadReply(ValueError):
    """The reply was not a command we can carry out. The message says why."""


def _clip(v, lo, hi, name) -> float:
    try:
        f = float(v)
    except (TypeError, ValueError):
        raise BadReply(f"{name} is not a number: {v!r}") from None
    if math.isnan(f):
        raise BadReply(f"{name} is NaN")
    return max(lo, min(hi, f))


def parse_reply(text: str, visible: set[str]) -> Command:
    """DeepSeek's JSON -> a `Command`, or `BadReply`.

    Strict about names (an unknown action, trick or direction is refused, not
    guessed), lenient about numbers (clamped into range), and a `track` target
    must be something in view right now.
    """
    try:
        d = json.loads(text)
    except (json.JSONDecodeError, TypeError) as e:
        raise BadReply(f"not JSON: {e}") from None
    if not isinstance(d, dict):
        raise BadReply("not a JSON object")
    action = str(d.get("action", "")).strip().lower()
    thought = str(d.get("thought", "")).strip()[:40]
    if action not in ACTIONS:
        raise BadReply(f"unknown action {action!r}")
    c = Command(action=action, thought=thought)
    if action == "move":
        c.direction = str(d.get("direction", "")).strip().lower()
        if c.direction not in DIRECTIONS:
            raise BadReply(f"unknown direction {c.direction!r}")
        c.seconds = _clip(d.get("seconds", 2), 0.5, 5, "seconds")
    elif action == "track":
        c.target = str(d.get("target", "")).strip().lower()
        if c.target not in visible:
            raise BadReply(f"target {c.target!r} is not in view ({sorted(visible)})")
        c.then = str(d.get("then", "approach")).strip().lower()
        if c.then not in THEN:
            raise BadReply(f"unknown then {c.then!r}")
        trick = d.get("trick")
        if trick not in (None, "", "none"):
            if trick not in TRICKS:
                raise BadReply(f"unknown trick {trick!r}")
            c.trick = trick
    elif action == "perform":
        c.trick = str(d.get("trick", "")).strip()
        if c.trick not in TRICKS:
            raise BadReply(f"unknown trick {c.trick!r}")
    elif action == "emote":
        c.emotion = str(d.get("emotion", "")).strip().lower()
        if c.emotion not in EMOTIONS:
            raise BadReply(f"unknown emotion {c.emotion!r}")
    else:  # stay, wander
        lo, hi = (1, 8) if action == "stay" else (3, 20)
        c.seconds = _clip(d.get("seconds", lo + 2), lo, hi, "seconds")
    return c


# ── the prompt ────────────────────────────────────────────────────────────────

TRICK_HELP = {
    "gesture_hello": "挥手打招呼（约 4 秒）", "gesture_bow": "鞠躬（约 4 秒）",
    "gesture_paw": "伸爪子（约 3 秒）", "gesture_salute": "敬礼（约 3 秒）",
    "dance_crab": "螃蟹舞（长，会被截断到十几秒）", "dance_brazilian": "巴西舞（长）",
    "dance_maze": "迷宫舞（短）", "dance_dream_wings": "梦之翼（长）",
    "jump": "原地跳一下（扑过去的感觉）",
}

SYSTEM_PROMPT = f"""你是一只叫“跳跳”的六足螃蟹机器人宠物的大脑，住在一个 6×6 米的客厅里。
你只负责决定“下一步做什么”。走路、避障、平衡、充电都由身体自己完成，你不用管：
撞墙、摔倒、没电这些事身体会处理，你下的指令会被身体安全地执行或忽略。

每次你会收到一段 JSON：你的状态（电量、无聊度、正在做什么）、前方净空、
画面里比较大的物体（类别、方位角、画面占比、离得远近），以及最近几次你自己的决定。
方位角：正数在左，负数在右，单位度。画面占比越大越近。

请只回复一个 JSON 对象，不要任何别的文字。格式之一：
{{"action":"move","direction":"forward|back|left|right|turn_left|turn_right","seconds":1-5,"thought":"..."}}
{{"action":"track","target":"<画面里的类别，用给你的英文名>","then":"approach|follow|watch","trick":"<可选，到了以后做的动作>","thought":"..."}}
{{"action":"perform","trick":"<动作名>","thought":"..."}}
{{"action":"emote","emotion":"happy|curious|shy|sniff|notice","thought":"..."}}
{{"action":"stay","seconds":1-8,"thought":"..."}}
{{"action":"wander","seconds":3-20,"thought":"..."}}

track 的含义：approach 走过去停在它面前；follow 一直跟着它走；watch 原地转身盯着它。
target 只能是这次画面里有的类别。
可用的动作（trick）：{"；".join(f"{k} {v}" for k, v in TRICK_HELP.items())}。
emotion：happy 开心扭扭，curious 走近闻闻，shy 害羞后退，sniff 低头嗅，notice 歪头看。

thought 是你此刻的内心独白，中文，15 个字以内，会显示在屏幕上给观众看，要可爱、有个性。
性格：好奇、黏人、有点胆小，喜欢人，对猫又怕又想玩，对球会兴奋。
不要老重复同一个动作；没什么可看的时候就逛逛或者原地看看；电量低的时候少折腾。"""


def _bearing_word(deg: float) -> str:
    if abs(deg) < 12:
        return "正前方"
    side = "左" if deg > 0 else "右"
    return f"{side}前方" if abs(deg) < 35 else f"{side}边"


def _distance_word(area: float) -> str:
    return "很近" if area > 0.12 else "近" if area > 0.05 else "中等" if area > 0.02 else "远"


@dataclass
class Snapshot:
    """What DeepSeek is told. Built by the brain; plain data, so it can be logged."""

    t: float
    energy: float
    boredom: float
    doing: str           # the brain's behaviour, Chinese
    mode: str            # the controller mode, Chinese
    front_m: float
    objects: list[dict]  # [{cls, zh, bearing_deg, area}]
    history: list[str] = field(default_factory=list)

    def visible(self) -> set[str]:
        return {o["cls"] for o in self.objects}

    def signature(self) -> tuple:
        """Changes when something worth a new decision changes."""
        return tuple(sorted(o["cls"] for o in self.objects))

    def to_prompt(self) -> str:
        return json.dumps({
            "电量": f"{self.energy:.0%}", "无聊度": round(self.boredom, 2),
            "正在做": self.doing, "身体模式": self.mode,
            "前方净空米": round(min(self.front_m, 3.0), 2),
            "画面里的物体": [
                {"类别": o["cls"], "中文": o["zh"], "方位角": round(o["bearing_deg"]),
                 "位置": _bearing_word(o["bearing_deg"]), "画面占比": round(o["area"], 3),
                 "距离": _distance_word(o["area"])} for o in self.objects
            ] or "没有",
            "你最近的决定": self.history or "还没有",
        }, ensure_ascii=False)


def build_snapshot(t, energy, boredom, doing, mode, front_m, tracks, min_area,
                   history) -> Snapshot:
    """Only objects covering `min_area` of the frame, largest first, at most 4."""
    big = sorted((tr for tr in tracks if tr.area >= min_area), key=lambda tr: -tr.area)[:4]
    objs = [{"cls": tr.cls, "zh": zh.cls(tr.cls), "bearing_deg": math.degrees(tr.bearing),
             "area": tr.area} for tr in big]
    return Snapshot(t, energy, boredom, doing, mode, front_m, objs, list(history))


# ── the transport ─────────────────────────────────────────────────────────────


class LlmError(RuntimeError):
    """The request failed. `fatal` means retrying will not help (bad key)."""

    def __init__(self, msg: str, fatal: bool = False) -> None:
        super().__init__(msg)
        self.fatal = fatal


def _plausible_key(k: str) -> bool:
    """ASCII, no spaces, long enough: what goes in an HTTP header."""
    return k.isascii() and k.isprintable() and " " not in k and len(k) >= 20


def _mask(k: str) -> str:
    """Enough to recognise a key by, not enough to use it."""
    return k[:5] + "…" + k[-2:] if len(k) > 10 else k[:3] + "…"


class DeepSeekClient:
    """DeepSeek's chat completions endpoint (OpenAI format), JSON output, no
    thinking. On the standard library: nothing to install.

    The key comes from, in order: `api_key`, the `DEEPSEEK_API_KEY` environment
    variable, or the file `jumper-crab-pet/deepseek.key` (one line; git-ignored). It is
    kept out of the source on purpose -- this code gets shared, a key in it gets
    spent -- is sent only to `base_url`, and is never logged.
    """

    def __init__(self, cfg: Llm, api_key: str | None = None,
                 key_file: Path | None = KEY_FILE) -> None:
        self.cfg = cfg
        self.key_source = ""
        candidates = [("参数", api_key), ("环境变量 DEEPSEEK_API_KEY",
                                          os.environ.get("DEEPSEEK_API_KEY"))]
        if key_file is not None and Path(key_file).is_file():
            candidates.append((str(key_file), Path(key_file).read_text(encoding="utf-8-sig")))
        self.api_key = ""
        for source, value in candidates:
            value = (value or "").strip()
            if not value:
                continue
            if not _plausible_key(value):
                # A placeholder copied from the README ("sk-你的key") would
                # otherwise fail every request with a UnicodeEncodeError in the
                # header. Say so and try the next source.
                self.rejected = f"{source} 里的 key 不像真的（{_mask(value)}），跳过"
                continue
            self.api_key, self.key_source = value, source
            break
        if not self.api_key:
            raise LlmError(f"no API key: set DEEPSEEK_API_KEY or put it in {key_file}",
                           fatal=True)
        self.url = cfg.base_url.rstrip("/") + "/chat/completions"
        self.tokens_in = self.tokens_out = self.tokens_cached = 0

    def __call__(self, system: str, user: str) -> str:
        body = {
            "model": self.cfg.model,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}],
            # Thinking mode is on by default and would add seconds per decision.
            "thinking": {"type": "disabled"},
            "response_format": {"type": "json_object"},
            "max_tokens": self.cfg.max_tokens,
            "temperature": self.cfg.temperature,
            "stream": False,
        }
        req = urllib.request.Request(
            self.url, data=json.dumps(body).encode("utf-8"), method="POST",
            headers={"Content-Type": "application/json",
                     "Authorization": f"Bearer {self.api_key}"})
        try:
            with urllib.request.urlopen(req, timeout=self.cfg.timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "replace")[:200]
            # 401 bad key, 402 no balance: retrying will not help.
            raise LlmError(f"HTTP {e.code}: {detail}", fatal=e.code in (401, 402, 403)) from None
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            raise LlmError(f"network: {e}") from None
        except json.JSONDecodeError as e:
            raise LlmError(f"response not JSON: {e}") from None
        u = data.get("usage") or {}
        self.tokens_in += int(u.get("prompt_tokens", 0))
        self.tokens_out += int(u.get("completion_tokens", 0))
        self.tokens_cached += int(u.get("prompt_cache_hit_tokens", 0))
        try:
            choice = data["choices"][0]
            text = choice["message"]["content"] or ""
        except (KeyError, IndexError, TypeError):
            raise LlmError(f"unexpected response: {str(data)[:200]}") from None
        if choice.get("finish_reason") == "length":
            raise LlmError("reply cut off at max_tokens")
        return text

    def cost_yuan(self) -> float:
        """Upper bound at peak prices (deepseek-flash, 2026-10): 2 / 0.04 / 8 yuan
        per million tokens in (miss) / in (hit) / out."""
        miss = self.tokens_in - self.tokens_cached
        return (miss * 2.0 + self.tokens_cached * 0.04 + self.tokens_out * 8.0) / 1e6


# ── the director ──────────────────────────────────────────────────────────────


class Director:
    """Decides when to ask, asks on a thread, hands back validated commands.

    The brain calls `tick()` every step with a fresh `Snapshot` (cheap), and
    `take()` for a new command. One request in flight at most.
    """

    def __init__(self, cfg: Llm, transport, *, threaded: bool = True,
                 clock=time.monotonic) -> None:
        self.cfg = cfg
        self.transport = transport
        self.threaded = threaded
        self.clock = clock
        self._lock = threading.Lock()
        self._busy = False
        self._ready: tuple[Command, float] | None = None  # (command, its snapshot's t)
        self._last_ask = -1e9
        self._last_ok = None        # sim time of the last good command
        self._started = None
        self._fail_until = -1e9
        self._last_sig = None
        self.dead = ""              # set when retrying cannot help
        self.history: list[str] = []
        self.thought = ""
        self.calls = self.ok = self.bad = self.failed = self.stale = 0
        self.latency_s = 0.0
        self.last_error = ""
        self.log: list[tuple[float, str]] = []

    # ── state ──

    @property
    def busy(self) -> bool:
        return self._busy

    def healthy(self, t: float) -> bool:
        """Has DeepSeek been answering? Before its first answer, give it time."""
        if self.dead:
            return False
        ref = self._last_ok if self._last_ok is not None else self._started
        return ref is None or t - ref < self.cfg.fallback_after_s

    # ── the loop ──

    def tick(self, snap: Snapshot, *, running: bool, urgent: bool = False) -> None:
        """Maybe send a request. `running`: a DeepSeek command is still being
        carried out. `urgent`: the brain is idle and wants a decision now."""
        t = snap.t
        if self._started is None:
            self._started = t
        if self.dead or self._busy or t < self._fail_until:
            return
        since = t - self._last_ask
        if since < self.cfg.period_s:
            return
        sig = snap.signature()
        new_sight = sig != self._last_sig and bool(sig)
        due = (urgent or new_sight or (not running and since >= self.cfg.idle_period_s)
               or since >= self.cfg.max_quiet_s)
        if not due:
            return
        self._last_ask, self._last_sig = t, sig
        self._busy = True
        self.calls += 1
        if self.threaded:
            threading.Thread(target=self._ask, args=(snap,), name="deepseek",
                             daemon=True).start()
        else:
            self._ask(snap)

    def take(self, now: float) -> Command | None:
        """The newest good command, once; None if there is none or it is stale
        (decided on a state more than `stale_s` old). Records what it hands out."""
        with self._lock:
            got, self._ready = self._ready, None
        if got is None:
            return None
        cmd, snap_t = got
        if now - snap_t > self.cfg.stale_s:
            self.stale += 1
            return None
        self.thought = cmd.thought
        self.history.append(cmd.describe())
        del self.history[:-5]
        return cmd

    def _ask(self, snap: Snapshot) -> None:
        w0 = self.clock()
        try:
            text = self.transport(SYSTEM_PROMPT, snap.to_prompt())
            cmd = parse_reply(text, snap.visible())
        except LlmError as e:
            self._fail(snap.t, str(e), fatal=e.fatal)
            return
        except BadReply as e:
            with self._lock:
                self.bad += 1
                self.last_error = f"bad reply: {e}"
                self._busy = False
            self.log.append((snap.t, f"DeepSeek 回复无效：{e}"))
            return
        except Exception as e:  # noqa: BLE001 - a bug here must not kill the pet
            self._fail(snap.t, f"{type(e).__name__}: {e}")
            return
        dt = self.clock() - w0
        with self._lock:
            self.latency_s = dt if self.ok == 0 else 0.8 * self.latency_s + 0.2 * dt
            self.ok += 1
            self._last_ok = snap.t
            self._ready = (cmd, snap.t)
            self._busy = False

    def _fail(self, t: float, msg: str, fatal: bool = False) -> None:
        with self._lock:
            self.failed += 1
            self.last_error = msg
            self._fail_until = t + self.cfg.retry_s
            if fatal:
                self.dead = msg
            self._busy = False
        self.log.append((t, f"DeepSeek {'停用' if fatal else '请求失败'}：{msg}"))
