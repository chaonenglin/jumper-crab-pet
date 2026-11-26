"""The pure layers: perception's self filter, the dToF guard, and the brain.

    python -m pytest jumper-crab-pet/tests -q

Needs numpy and pytest only -- no MuJoCo, no YOLO.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pet.avoid import Clearance, ObstacleMap, guard  # noqa: E402
from pet.brain import (  # noqa: E402
    REST_HEIGHT, Brain, Charging, Greet, Observation, Sleep, Trick, Wander,
)
from pet.config import Avoidance, Perception, PetConfig, Reaction  # noqa: E402
from pet.perception import Detection, Perceiver, Track, is_self  # noqa: E402

W, H = 320, 240


def claw_mask() -> np.ndarray:
    """The two claws in the bottom corners, roughly as the onboard camera sees them."""
    m = np.zeros((H, W), dtype=bool)
    m[200:, :130] = True
    m[205:, 215:] = True
    return m


# ── perception ──────────────────────────────────────────────────────────────


def test_claw_umbrella_is_dropped_by_the_mask():
    det = Detection("umbrella", 0.8, (5, 195, 135, 240))
    assert is_self(det, claw_mask(), H, Perception())


def test_lookalike_at_the_bottom_is_dropped_even_without_a_mask():
    det = Detection("umbrella", 0.8, (5, 200, 135, 240))
    assert is_self(det, None, H, Perception())


def test_a_real_umbrella_up_in_the_frame_is_kept():
    det = Detection("umbrella", 0.8, (120, 30, 200, 120))
    assert not is_self(det, claw_mask(), H, Perception())


def test_a_cat_beside_the_claw_is_kept():
    # Its box touches the claw a little: mostly floor and cat.
    det = Detection("cat", 0.8, (100, 120, 220, 230))
    assert not is_self(det, claw_mask(), H, Perception())


def test_one_frame_flicker_is_not_confirmed():
    p = Perceiver(Perception())
    seen = p.update([Detection("cat", 0.9, (100, 80, 180, 160))], 0.0, W, H)
    assert seen == []
    seen = p.update([], 0.25, W, H)
    assert seen == []


def test_confirm_hits_frames_confirm_and_bearing_has_the_right_sign():
    cfg = Perception()
    p = Perceiver(cfg)
    box_left = (10, 80, 70, 160)
    for k in range(cfg.confirm_hits - 1):
        assert p.update([Detection("cat", 0.9, box_left)], 0.1 * k, W, H) == []
    seen = p.update([Detection("cat", 0.9, box_left)], 0.1 * cfg.confirm_hits, W, H)
    assert [t.cls for t in seen] == ["cat"]
    assert seen[0].bearing > 0  # left of centre is counter-clockwise


def test_lost_track_disappears():
    p = Perceiver(Perception())
    d = [Detection("person", 0.9, (100, 20, 200, 200))]
    for k in range(3):
        p.update(d, 0.1 * k, W, H)
    assert p.update([], 3.0, W, H) == []
    assert "person" not in p.tracks


def test_self_rejections_are_counted():
    p = Perceiver(Perception())
    p.update([Detection("umbrella", 0.8, (5, 195, 135, 240))], 0.0, W, H, claw_mask())
    assert p.rejected == {"umbrella": 1}


# ── avoidance ────────────────────────────────────────────────────────────────


def wall_ahead(dist: float) -> ObstacleMap:
    """A wall `dist` metres in front of a robot at the origin facing +x."""
    om = ObstacleMap(Avoidance())
    ys = np.linspace(-1, 1, 60)
    pts = np.stack([np.full_like(ys, dist), ys, np.full_like(ys, 0.1)], 1)
    om.add(pts, 0.0)
    return om


def test_floor_and_table_top_are_not_obstacles():
    om = ObstacleMap(Avoidance())
    floor = np.array([[0.5, 0.0, 0.002], [0.8, 0.1, 0.01]])
    table = np.array([[0.6, 0.0, 0.45]])
    om.add(np.vstack([floor, table]), 0.0)
    assert om.clearance(0, 0, 0).front > 2.5


def test_wall_clearance_is_measured_from_the_nose():
    cl = wall_ahead(1.0).clearance(0, 0, 0)
    assert cl.front == pytest.approx(1.0 - 0.23, abs=0.04)


def test_clearance_follows_heading():
    om = wall_ahead(1.0)
    assert om.clearance(0, 0, math.pi).front > 2.5
    assert om.clearance(0, 0, math.pi / 2).right == pytest.approx(1.0 - 0.22, abs=0.04)


def test_memory_expires():
    om = wall_ahead(1.0)
    om.add(np.zeros((0, 3)), 30.0)
    assert om.clearance(0, 0, 0).front > 2.5


def test_guard_creeps_in_close_then_stops():
    cfg = Avoidance()
    far = guard(0.3, 0, 0, Clearance(front=2.0), cfg)
    near = guard(0.3, 0, 0, Clearance(front=(cfg.slow_below + cfg.stop_below) / 2), cfg)
    edge = guard(0.3, 0, 0, Clearance(front=cfg.stop_below + 0.005), cfg)
    stop = guard(0.3, 0, 0, Clearance(front=cfg.stop_below / 2), cfg)
    assert far[0] == 0.3 and far[3] == ""
    assert 0 < near[0] < 0.3
    assert edge[0] >= cfg.creep  # still coming, slowly, a few cm out
    assert stop[0] == 0.0 and stop[2] != 0.0


def test_close_means_a_few_centimetres_not_a_body_length():
    cfg = Avoidance()
    assert cfg.stop_below <= 0.06 and cfg.slow_below <= 0.3


def test_guard_lets_an_engaged_approach_close_in():
    cfg = Avoidance()
    between = (cfg.approach_stop + cfg.stop_below) / 2
    vx, _, wz, _ = guard(0.2, 0, 0.1, Clearance(front=between), cfg, engaged=True)
    assert vx > 0 and wz == 0.1


def test_contact_beside_the_body_pushes_it_away_without_turning():
    cfg = Avoidance()
    om = ObstacleMap(cfg)
    om.add(np.array([[0.0, -0.235, 0.1]]), 0.0)  # 1.5 cm off the right side
    cl = om.clearance(0, 0, 0)
    assert cl.gap == pytest.approx(0.015, abs=0.01) and cl.gap < cfg.touch_below
    vx, vy, wz, why = guard(0.3, 0, -0.9, cl, cfg)
    assert vy > 0 and wz == 0.0 and why


def test_something_near_but_not_touching_does_not_push():
    cfg = Avoidance()
    om = ObstacleMap(cfg)
    om.add(np.array([[0.0, -0.30, 0.1]]), 0.0)  # 8 cm off the right side
    vx, vy, wz, why = guard(0.3, 0, 0, om.clearance(0, 0, 0), cfg)
    assert (vx, vy, wz) == (0.3, 0, 0) and why == ""


def test_a_point_seen_ten_seconds_ago_is_still_there():
    om = ObstacleMap(Avoidance())
    om.add(np.array([[0.0, -0.30, 0.1]]), 0.0)
    om.add(np.zeros((0, 3)), 10.0)
    assert om.clearance(0, 0, 0).nearest < 0.35


def test_guard_turns_to_the_open_side():
    cfg = Avoidance()
    fan = tuple([0.02] * 6 + [0.02] + [2.0] * 6)  # open on the left
    _, _, wz, _ = guard(0.3, 0, 0, Clearance(front=0.02, fan=fan), cfg)
    assert wz > 0


# ── the brain ────────────────────────────────────────────────────────────────


def track(cls="person", bearing=0.0, area=0.04, growth=0.0, t=0.0) -> Track:
    tr = Track(cls, 0.9, bearing, area, 0.8, t, t, growth=growth)
    tr._confirmed = True
    return tr


def run(brain: Brain, seconds: float, t0: float = 0.0, **obs):
    out = []
    for k in range(int(seconds * 10)):
        out.append(brain.step(Observation(t=t0 + k * 0.1, **obs)))
    return out


def test_wanders_and_moves_without_stimuli():
    b = Brain(PetConfig(seed=1))
    intents = run(b, 60, clearance=Clearance(front=3, fan=tuple([3] * 13)))
    assert b.behaviour == "wander"
    assert any(abs(i.vx) > 0.1 or abs(i.vy) > 0.1 for i in intents)
    assert any(abs(i.wz) > 0.3 for i in intents)


def test_every_intent_is_inside_the_trained_ranges():
    b = Brain(PetConfig(seed=2))
    trs = [track("cat", 0.3, 0.05)]
    for i in run(b, 120, tracks=trs, clearance=Clearance(front=0.5, fan=tuple([0.5] * 13))):
        assert abs(i.vx) <= 0.8 and abs(i.vy) <= 0.8 and abs(i.wz) <= 4.0
        assert abs(i.twist) <= 0.524 and abs(i.pitch) <= 0.349 and abs(i.roll) <= 0.262
        assert 0.07 <= i.height <= 0.15


def test_greeting_a_person_ends_in_a_gesture():
    cfg = PetConfig(seed=0)
    cfg.reactions["person"] = [Reaction("greet", 1.0, "gesture_salute")]
    b = Brain(cfg)
    tricks = []
    for k in range(200):
        t = k * 0.1
        # The person gets bigger as the robot walks up to them.
        area = min(0.15, 0.03 + 0.004 * k)
        i = b.step(Observation(t=t, tracks=[track("person", 0.0, area, t=t)],
                               clearance=Clearance(front=2.0)))
        if i.trick:
            tricks.append(i.trick)
            break
    assert tricks == ["gesture_salute"]


def test_trick_waits_for_the_controller_and_hands_back():
    b = Brain(PetConfig(seed=0))
    b.current = Trick(b, 0.0, "gesture_hello")
    first = b.step(Observation(t=0.0))
    assert first.trick == "gesture_hello"
    b.step(Observation(t=0.1, mode="gesture_hello"))
    assert isinstance(b.current, Trick)
    b.step(Observation(t=5.0, mode="gesture_hello"))
    assert isinstance(b.current, Trick)
    b.step(Observation(t=7.5, mode="locomotion"))
    assert not isinstance(b.current, Trick)


def test_long_dance_is_cut_short():
    b = Brain(PetConfig(seed=0))
    b.current = Trick(b, 0.0, "dance_crab")
    b.step(Observation(t=0.0))
    stops = [b.step(Observation(t=0.1 * k, mode="dance_crab")).stop_trick for k in range(1, 300)]
    assert any(stops)


def test_cooldown_and_habituation():
    cfg = PetConfig(seed=4)
    cfg.reactions["cup"] = [Reaction("notice", 1.0)]
    b = Brain(cfg)
    trs = [track("cup", 0.1, 0.03)]
    run(b, 1.0, tracks=trs)
    assert b.behaviour == "notice"
    run(b, 10.0, t0=1.0, tracks=trs)
    # Same class inside the cooldown: no second reaction.
    assert b.behaviour != "notice"
    assert b._class_count["cup"] == 1


def test_sleeping_pet_is_woken_by_a_person():
    b = Brain(PetConfig(seed=5))
    b.current = Sleep(b, 0.0)
    b.energy = 0.5
    sleep_int = b.step(Observation(t=5.0))
    assert sleep_int.height < 0.1
    b.step(Observation(t=6.0, tracks=[track("person", 0.0, 0.05, t=6.0)]))
    assert b.behaviour == "wake"


def walk(b: Brain, xy, yaw, seconds, t0=0.0, **obs):
    """Integrate the brain's own velocity commands, a perfect robot, at 10 Hz."""
    x, y = xy
    out = []
    for k in range(int(seconds * 10)):
        t = t0 + k * 0.1
        i = b.step(Observation(t=t, robot_xy=(x, y), yaw=yaw,
                               clearance=Clearance(front=3, fan=tuple([3] * 13)), **obs))
        x += 0.1 * (i.vx * math.cos(yaw) - i.vy * math.sin(yaw))
        y += 0.1 * (i.vx * math.sin(yaw) + i.vy * math.cos(yaw))
        yaw += 0.1 * i.wz
        out.append(((x, y), i))
    return out


def test_tired_pet_walks_to_the_dock_and_lies_still_until_charged():
    cfg = PetConfig(seed=5)
    b = Brain(cfg)
    b.energy = cfg.needs.sleep_below - 0.02
    # From the middle of the room, facing away from the dock.
    trace = walk(b, (0.5, 0.5), 0.8, 60)
    assert isinstance(b.current, Charging) and b.current.docked
    (x, y), _ = trace[-1]
    assert math.hypot(x - cfg.dock.x, y - cfg.dock.y) < cfg.dock.radius
    # Docked: every intent is the same still, lying pose.
    t_dock = b.current.docked_at
    still = [i for (_, i) in trace if i is not None] [int(t_dock * 10) + 1:]
    assert still and all(i.vx == i.vy == i.wz == i.twist == i.roll == 0 for i in still)
    assert all(i.height == REST_HEIGHT for i in still)


def test_charging_ends_when_full_and_a_person_does_not_interrupt():
    cfg = PetConfig(seed=5)
    b = Brain(cfg)
    b.energy = cfg.needs.sleep_below - 0.02
    start = (cfg.dock.x + 0.05, cfg.dock.y)
    walk(b, start, 0.0, 2, tracks=[track("person", 0.0, 0.2)])
    assert isinstance(b.current, Charging) and b.current.docked
    assert b.energy > cfg.needs.sleep_below - 0.02  # charging, not draining
    t = 2.0
    while isinstance(b.current, Charging) and t < 60:
        walk(b, start, 0.0, 0.1, t0=t)
        t += 0.1
    assert not isinstance(b.current, Charging)
    assert b.energy >= cfg.needs.wake_above - 0.01
    # 0.20 -> 0.92 at charge_rate, give or take a tick.
    assert t - 2.0 < (cfg.needs.wake_above - 0.2) / cfg.dock.charge_rate + 2.0


def test_a_blocked_way_to_the_dock_detours_instead_of_stopping():
    cfg = PetConfig(seed=5)
    b = Brain(cfg)
    b.energy = cfg.needs.sleep_below - 0.02
    blocked = Clearance(front=0.02, fan=tuple([0.02] * 6 + [0.02] + [3.0] * 6))
    at = (1.0, 0.0)
    # Facing the approach point, so it walks rather than turns on the spot.
    yaw = math.atan2(cfg.dock.approach[1] - at[1], cfg.dock.approach[0] - at[0])
    for k in range(6):
        b.step(Observation(t=0.1 * k, robot_xy=at, yaw=yaw, clearance=blocked))
    i = b.step(Observation(t=0.7, robot_xy=at, yaw=yaw,
                           clearance=Clearance(front=3, fan=tuple([3] * 13))))
    assert i.vx > 0 and i.wz > 0  # walking off the open (left) way


def test_looming_startles():
    b = Brain(PetConfig(seed=6))
    run(b, 0.5)
    b.step(Observation(t=1.0, tracks=[track("dog", 0.0, 0.2, growth=4.0)]))
    assert b.behaviour == "startle"
    run(b, 5.0, t0=1.1)
    b.step(Observation(t=7.0, tracks=[track("dog", 0.0, 0.2, growth=4.0)]))
    assert b.behaviour != "startle"  # cooldown


def test_walking_up_to_something_is_not_looming():
    b = Brain(PetConfig(seed=6))
    run(b, 0.5)
    b.step(Observation(t=1.0, speed=0.25, tracks=[track("dog", 0.0, 0.2, growth=4.0)]))
    assert b.behaviour != "startle"


def test_stuck_triggers_escape():
    b = Brain(PetConfig(seed=7))
    b.current = Wander(b, 0.0)
    # Commanding forward but not moving: speed stays 0.
    b.current._seg = ("stroll", dict(vx=0.3, wz=0.0))
    b.current._seg_end = 1e9
    run(b, 4.0, clearance=Clearance(front=3), speed=0.0)
    assert b.behaviour == "escape"


def test_safe_mode_holds_still():
    b = Brain(PetConfig(seed=8))
    i = b.step(Observation(t=0.0, mode="safe", tilt=1.0))
    assert b.behaviour == "recover" and i.vx == 0 and i.trick is None


def test_greet_gives_up_when_the_target_leaves():
    b = Brain(PetConfig(seed=9))
    b.current = Greet(b, 0.0, cls="person", trick="gesture_hello", side=1)
    run(b, 5.0)
    assert b.behaviour != "greet"


def test_a_point_beside_the_robot_is_never_forgotten():
    om = ObstacleMap(Avoidance())
    om.add(np.array([[0.0, -0.30, 0.1], [2.0, 0.0, 0.1]]), 0.0, robot_xy=(0, 0))
    om.add(np.zeros((0, 3)), 100.0, robot_xy=(0, 0))
    assert len(om._pts) == 1 and om.clearance(0, 0, 0).nearest < 0.35


def test_greet_keeps_going_through_a_short_dropout():
    b = Brain(PetConfig(seed=9))
    b.current = Greet(b, 0.0, cls="person", trick="gesture_hello", side=1)
    b.step(Observation(t=0.0, tracks=[track("person", 0.3, 0.03)]))
    run(b, 2.0, t0=0.1)  # out of view for 2 s
    assert b.behaviour == "greet"


def test_tof_view_draws_beside_the_camera():
    from pet.sim.tof_view import TofView

    cfg = Avoidance()
    om = ObstacleMap(cfg)
    om.add(np.array([[0.4, y, 0.1] for y in np.linspace(-0.4, 0.4, 20)]), 0.0)
    rng = np.full((42, 54), np.inf)
    rng[:20] = 0.4
    img = TofView(cfg).draw(rng, om, (0.0, 0.0, 0.0), 0.0, om.clearance(0, 0, 0), height=480)
    assert img.shape == (480, 260, 3) and img.dtype == np.uint8
    assert img[:100].std() > 5  # the range image is not blank
