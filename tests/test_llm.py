"""DeepSeek as the decision-maker: reply parsing, the director's pacing and
fallbacks, the brain carrying commands out, and the HTTP request itself
(against a local fake server -- no network, no key).

    python -m pytest jumper-crab-pet/tests -q
"""

from __future__ import annotations

import json
import math
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pet.avoid import Clearance  # noqa: E402
from pet.brain import Brain, Charging, Follow, Move, Observation, Recover, Trick  # noqa: E402
from pet.config import Llm, PetConfig  # noqa: E402
from pet.llm import (  # noqa: E402
    SYSTEM_PROMPT, BadReply, DeepSeekClient, Director, LlmError, build_snapshot, parse_reply,
)
from pet.perception import Track as Seen  # noqa: E402

OPEN = Clearance(front=3, fan=tuple([3] * 13))


def seen(cls="person", bearing=0.0, area=0.06) -> Seen:
    s = Seen(cls, 0.9, bearing, area, 0.8, 0.0, 0.0)
    s._confirmed = True
    return s


# ── parsing ──────────────────────────────────────────────────────────────────


def test_every_action_parses():
    vis = {"cat"}
    assert parse_reply('{"action":"move","direction":"turn_left","seconds":2}', vis).seconds == 2
    c = parse_reply('{"action":"track","target":"cat","then":"follow","trick":"jump",'
                    '"thought":"抓到你啦"}', vis)
    assert (c.target, c.then, c.trick, c.thought) == ("cat", "follow", "jump", "抓到你啦")
    assert parse_reply('{"action":"perform","trick":"dance_crab"}', vis).trick == "dance_crab"
    assert parse_reply('{"action":"emote","emotion":"shy"}', vis).emotion == "shy"
    assert parse_reply('{"action":"stay","seconds":3}', vis).seconds == 3
    assert parse_reply('{"action":"wander","seconds":10}', vis).seconds == 10


@pytest.mark.parametrize("text, why", [
    ("not json", "not JSON"),
    ('["move"]', "not a JSON object"),
    ('{"action":"fly"}', "unknown action"),
    ('{"action":"move","direction":"up"}', "unknown direction"),
    ('{"action":"perform","trick":"backflip"}', "unknown trick"),
    ('{"action":"track","target":"dog"}', "not in view"),
    ('{"action":"track","target":"cat","then":"eat"}', "unknown then"),
    ('{"action":"emote","emotion":"angry"}', "unknown emotion"),
    ('{"action":"move","direction":"forward","seconds":"lots"}', "not a number"),
])
def test_bad_replies_are_refused_not_guessed(text, why):
    with pytest.raises(BadReply, match=why):
        parse_reply(text, {"cat"})


def test_numbers_are_clamped_and_thought_is_short():
    c = parse_reply('{"action":"move","direction":"forward","seconds":99,"thought":"' + "啊" * 80
                    + '"}', set())
    assert c.seconds == 5 and len(c.thought) == 40
    assert parse_reply('{"action":"stay","seconds":-3}', set()).seconds == 1


def test_snapshot_sends_only_big_objects_largest_first():
    trs = [seen("cup", 0.1, 0.01), seen("cat", -0.8, 0.09), seen("person", 0.3, 0.2)]
    s = build_snapshot(1.0, 0.7, 0.2, "溜达", "行走", 1.5, trs, 0.03, [])
    assert [o["cls"] for o in s.objects] == ["person", "cat"]
    msg = json.loads(s.to_prompt())
    assert msg["画面里的物体"][1]["位置"] == "右边" and msg["电量"] == "70%"


def test_prompt_names_every_trick_and_asks_for_json():
    from pet.config import TRICKS
    assert all(t in SYSTEM_PROMPT for t in TRICKS)
    assert "JSON" in SYSTEM_PROMPT  # DeepSeek's JSON output needs the word in the prompt


# ── the director ─────────────────────────────────────────────────────────────


class FakeTransport:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls: list[str] = []

    def __call__(self, system, user):
        self.calls.append(user)
        r = self.replies.pop(0) if self.replies else '{"action":"stay","seconds":2}'
        if isinstance(r, Exception):
            raise r
        return r


def snap(t, tracks=()):
    return build_snapshot(t, 0.8, 0.1, "溜达", "行走", 2.0, list(tracks), 0.03, [])


def test_at_most_one_request_per_period():
    tr = FakeTransport([])
    d = Director(Llm(period_s=1.0), tr, threaded=False)
    for k in range(50):  # 5 s at 10 Hz, urgent every tick
        d.tick(snap(0.1 * k), running=False, urgent=True)
    assert len(tr.calls) == 5


def test_nothing_new_and_busy_means_rarely_asking():
    tr = FakeTransport([])
    d = Director(Llm(period_s=1.0, idle_period_s=4.0, max_quiet_s=15.0), tr, threaded=False)
    for k in range(100):  # 10 s, a command running, nothing in view
        d.tick(snap(0.1 * k), running=True)
    assert len(tr.calls) == 1  # the first; the next would be at 15 s


def test_something_new_in_view_triggers_a_request():
    tr = FakeTransport([])
    d = Director(Llm(), tr, threaded=False)
    d.tick(snap(0.0), running=True)
    d.tick(snap(2.0), running=True)
    d.tick(snap(3.0, [seen("cat", 0, 0.06)]), running=True)
    assert len(tr.calls) == 2


def test_stale_reply_is_dropped():
    d = Director(Llm(stale_s=4.0), FakeTransport([]), threaded=False)
    d.tick(snap(0.0), running=False, urgent=True)
    assert d.take(10.0) is None and d.stale == 1


def test_failures_back_off_and_a_bad_key_stops_asking():
    tr = FakeTransport([LlmError("timeout"), LlmError("HTTP 401", fatal=True)])
    d = Director(Llm(retry_s=3.0), tr, threaded=False)
    d.tick(snap(0.0), running=False, urgent=True)
    d.tick(snap(1.5), running=False, urgent=True)  # inside retry_s: no request
    assert len(tr.calls) == 1
    d.tick(snap(3.5), running=False, urgent=True)
    assert len(tr.calls) == 2 and d.dead and not d.healthy(3.5)
    d.tick(snap(10.0), running=False, urgent=True)
    assert len(tr.calls) == 2


def test_unhealthy_after_no_good_answer_for_a_while():
    tr = FakeTransport(['{"action":"stay"}'] + ["garbage"] * 30)
    d = Director(Llm(fallback_after_s=12.0), tr, threaded=False)
    d.tick(snap(0.0), running=False, urgent=True)
    assert d.healthy(0.0) and d.take(0.0) is not None
    for k in range(1, 20):
        d.tick(snap(float(k)), running=False, urgent=True)
    assert d.bad > 0 and not d.healthy(13.0)


def test_threaded_request_does_not_block():
    gate = threading.Event()

    def slow(system, user):
        gate.wait(2.0)
        return '{"action":"stay","seconds":2}'

    d = Director(Llm(), slow, threaded=True)
    d.tick(snap(0.0), running=False, urgent=True)
    assert d.busy and d.take(0.0) is None
    gate.set()
    for _ in range(100):
        if not d.busy:
            break
        threading.Event().wait(0.01)
    assert d.take(0.5).action == "stay"


# ── the brain carrying commands out ──────────────────────────────────────────


def llm_brain(replies, **cfg):
    c = PetConfig(seed=3)
    for k, v in cfg.items():
        setattr(c.llm, k, v)
    tr = FakeTransport(replies)
    b = Brain(c, director=Director(c.llm, tr, threaded=False))
    b.energy = 0.9
    return b, tr


def test_move_command_moves_and_hands_back():
    b, tr = llm_brain(['{"action":"move","direction":"left","seconds":2,"thought":"去左边看看"}'])
    i = b.step(Observation(t=0.0, clearance=OPEN))
    assert isinstance(b.current, Move) and i.vy > 0 and b.llm_driving
    assert b.director.thought == "去左边看看"
    for k in range(1, 30):
        b.step(Observation(t=0.1 * k, clearance=OPEN))
    assert len(tr.calls) >= 2  # asked again when the move ran out


def test_track_follows_the_target_and_ends_in_its_trick():
    b, _ = llm_brain(['{"action":"track","target":"person","then":"approach",'
                      '"trick":"gesture_hello"}'])
    tricks = []
    for k in range(150):
        area = min(0.15, 0.04 + 0.003 * k)
        i = b.step(Observation(t=0.1 * k, tracks=[seen("person", 0.05, area)], clearance=OPEN))
        if k == 0:
            assert isinstance(b.current, Follow) and i.vx > 0
        if i.trick:
            tricks.append(i.trick)
            break
    assert tricks == ["gesture_hello"]


def test_watch_turns_toward_the_target():
    b, _ = llm_brain(['{"action":"track","target":"cat","then":"watch"}'])
    i = b.step(Observation(t=0.0, tracks=[seen("cat", -0.5, 0.06)], clearance=OPEN))
    assert i.wz < 0 and i.vx == 0


def test_the_guard_still_applies_to_commands():
    b, _ = llm_brain(['{"action":"move","direction":"forward","seconds":5}'])
    wall = Clearance(front=0.02, fan=tuple([0.02] * 13))
    i = b.step(Observation(t=0.0, clearance=wall))
    assert isinstance(b.current, Move) and i.vx <= 0


def test_deepseek_cannot_override_safety_charging_or_a_trick():
    b, tr = llm_brain([])
    b.step(Observation(t=0.0, mode="safe", tilt=1.0))
    assert isinstance(b.current, Recover) and not tr.calls
    b2, tr2 = llm_brain([])
    b2.energy = 0.1
    b2.step(Observation(t=0.0, clearance=OPEN))
    assert isinstance(b2.current, Charging) and not tr2.calls
    b3, tr3 = llm_brain(['{"action":"perform","trick":"dance_crab"}'] +
                        ['{"action":"move","direction":"back","seconds":3}'] * 5)
    b3.step(Observation(t=0.0, clearance=OPEN))
    assert isinstance(b3.current, Trick)
    for k in range(1, 40):
        b3.step(Observation(t=0.1 * k, mode="dance_crab", clearance=OPEN))
    assert isinstance(b3.current, Trick) and len(tr3.calls) == 1


def test_low_battery_cuts_a_running_command():
    b, _ = llm_brain(['{"action":"wander","seconds":20}'] * 10)
    b.step(Observation(t=0.0, clearance=OPEN, speed=0.2))
    assert b.behaviour == "wander" and b.llm_driving
    b.energy = b.cfg.needs.sleep_below - 0.01
    b.step(Observation(t=0.5, clearance=OPEN, speed=0.2))
    assert isinstance(b.current, Charging)


def test_deepseek_takes_over_again_when_it_comes_back():
    replies = [LlmError("down")] * 6 + ['{"action":"stay","seconds":2,"thought":"我回来啦"}']
    b, _ = llm_brain(replies, fallback_after_s=4.0, retry_s=2.0)
    for k in range(200):
        b.step(Observation(t=0.1 * k, clearance=OPEN, speed=0.2))
        if b.llm_driving and k > 50:
            break
    assert b.llm_driving and b.director.thought == "我回来啦"


def test_falls_back_to_rules_when_deepseek_is_down():
    b, tr = llm_brain([LlmError("network")] * 50, fallback_after_s=5.0)
    for k in range(100):  # moving, so the stuck watcher stays quiet
        b.step(Observation(t=0.1 * k, clearance=OPEN, speed=0.2))
    assert not b.llm_driving and not b.director.healthy(10.0)
    # The rule-based brain is driving: a person gets a rule-based reaction.
    b.step(Observation(t=10.0, tracks=[seen("person", 0.0, 0.06)], clearance=OPEN, speed=0.2))
    assert b.behaviour in ("greet", "happy_wiggle", "shy") and not b.llm_driving


def test_perform_is_skipped_while_the_controller_is_busy():
    b, _ = llm_brain(['{"action":"perform","trick":"jump"}'])
    b.step(Observation(t=0.0, mode="gesture_bow", clearance=OPEN))
    assert not isinstance(b.current, Trick)


def test_every_command_stays_inside_the_trained_ranges():
    replies = [json.dumps(r) for r in (
        {"action": "move", "direction": d, "seconds": 1} for d in
        ("forward", "back", "left", "right", "turn_left", "turn_right"))]
    replies += ['{"action":"emote","emotion":"%s"}' % e for e in
                ("happy", "curious", "shy", "sniff", "notice")]
    replies += ['{"action":"track","target":"cat","then":"follow"}', '{"action":"stay"}']
    b, _ = llm_brain(replies * 3, period_s=0.5)
    for k in range(600):
        i = b.step(Observation(t=0.1 * k, tracks=[seen("cat", 0.2, 0.05)], clearance=OPEN))
        assert abs(i.vx) <= 0.8 and abs(i.vy) <= 0.8 and abs(i.wz) <= 4.0
        assert abs(i.twist) <= 0.524 and abs(i.pitch) <= 0.349 and abs(i.roll) <= 0.262
        assert 0.07 <= i.height <= 0.15


# ── the real client, against a fake DeepSeek ─────────────────────────────────


class FakeDeepSeek(BaseHTTPRequestHandler):
    seen: list = []
    status = 200
    reply = {"action": "move", "direction": "forward", "seconds": 2, "thought": "冲呀"}

    def do_POST(self):  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        FakeDeepSeek.seen.append((self.path, dict(self.headers), body))
        if FakeDeepSeek.status != 200:
            self.send_response(FakeDeepSeek.status)
            self.end_headers()
            self.wfile.write(b'{"error":{"message":"Authentication Fails"}}')
            return
        out = {"choices": [{"message": {"role": "assistant",
                                        "content": json.dumps(FakeDeepSeek.reply,
                                                              ensure_ascii=False)},
                            "finish_reason": "stop"}],
               "usage": {"prompt_tokens": 600, "completion_tokens": 30,
                         "prompt_cache_hit_tokens": 512}}
        data = json.dumps(out).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


@pytest.fixture
def server():
    FakeDeepSeek.seen, FakeDeepSeek.status = [], 200
    srv = HTTPServer(("127.0.0.1", 0), FakeDeepSeek)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    yield f"http://127.0.0.1:{srv.server_port}"
    srv.shutdown()


def test_client_sends_what_deepseek_documents(server):
    cfg = Llm(base_url=server)
    c = DeepSeekClient(cfg, api_key="sk-test-0123456789abcdef")
    text = c("system", "user")
    path, headers, body = FakeDeepSeek.seen[0]
    assert path == "/chat/completions"
    assert headers["Authorization"] == "Bearer sk-test-0123456789abcdef"
    assert body["model"] == "deepseek-flash"
    assert body["thinking"] == {"type": "disabled"}
    assert body["response_format"] == {"type": "json_object"}
    assert [m["role"] for m in body["messages"]] == ["system", "user"]
    assert json.loads(text)["thought"] == "冲呀"
    assert c.tokens_in == 600 and c.tokens_cached == 512 and c.cost_yuan() > 0


def test_client_bad_key_is_fatal(server):
    FakeDeepSeek.status = 401
    c = DeepSeekClient(Llm(base_url=server), api_key="sk-wrong-0123456789abcdef")
    with pytest.raises(LlmError) as e:
        c("s", "u")
    assert e.value.fatal and "401" in str(e.value)


def test_client_needs_a_key(monkeypatch):
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    with pytest.raises(LlmError) as e:
        DeepSeekClient(Llm(), key_file=Path("/nonexistent/deepseek.key"))
    assert e.value.fatal


def test_client_reads_the_key_file(monkeypatch, tmp_path):
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    f = tmp_path / "deepseek.key"
    f.write_text("sk-from-file-0123456789\n", encoding="utf-8")
    assert DeepSeekClient(Llm(), key_file=f).api_key == "sk-from-file-0123456789"
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-from-env-0123456789")
    assert DeepSeekClient(Llm(), key_file=f).api_key == "sk-from-env-0123456789"


def test_a_placeholder_key_is_skipped_for_the_file(monkeypatch, tmp_path):
    # The README's example left in the environment: Chinese in an HTTP header
    # failed every request with UnicodeEncodeError.
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-你的key")
    f = tmp_path / "deepseek.key"
    f.write_text("﻿sk-from-file-0123456789\n", encoding="utf-8")  # with a BOM, as Notepad writes
    c = DeepSeekClient(Llm(), key_file=f)
    assert c.api_key == "sk-from-file-0123456789" and c.key_source == str(f)
    assert "跳过" in c.rejected and "你的" not in c.rejected[-12:]


def test_end_to_end_brain_through_http(server):
    cfg = PetConfig(seed=1)
    cfg.llm.base_url = server
    d = Director(cfg.llm, DeepSeekClient(cfg.llm, api_key="sk-test-0123456789abcdef"), threaded=False)
    b = Brain(cfg, director=d)
    b.energy = 0.9
    i = b.step(Observation(t=0.0, clearance=OPEN))
    assert isinstance(b.current, Move) and i.vx > 0 and d.thought == "冲呀"
    sent = json.loads(FakeDeepSeek.seen[0][2]["messages"][1]["content"])
    assert sent["电量"] == "90%" and sent["画面里的物体"] == "没有"
    assert math.isfinite(d.latency_s)
