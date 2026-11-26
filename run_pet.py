"""Jumper the pet, in a simulated living room.

    cd <工作区>\\jumper
    .\\.venv\\Scripts\\python.exe ..\\jumper-crab-pet\\run_pet.py

It wanders, avoids furniture with its dToF, reacts to what YOLO sees through its
onboard camera with the bundle's own gestures, dances and jump, gets tired and
sleeps, gets bored and shows off. A cat strolls about; now and then a person comes
in. See README.md for the switches.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

PROJECT = HERE.parent
#: A local copy next to the repository if there is one; otherwise the bare name,
#: which Ultralytics downloads on first use.
_LOCAL_WEIGHTS = PROJECT / "yolo-assets" / "yolo26n.pt"
WEIGHTS = _LOCAL_WEIGHTS if _LOCAL_WEIGHTS.exists() else Path("yolo26n.pt")


def parse() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--seconds", type=float, default=0.0, help="stop after this much sim time (0: forever)")
    ap.add_argument("--seed", type=int, default=None, help="same seed, same pet")
    ap.add_argument("--viewer", action=argparse.BooleanOptionalAction, default=True,
                    help="the MuJoCo window")
    ap.add_argument("--camera-window", action=argparse.BooleanOptionalAction, default=True,
                    help="an OpenCV window with the onboard camera and its detections")
    ap.add_argument("--speed", type=float, default=1.0,
                    help="multiple of real time to pace at; 0 is as fast as it goes. A machine "
                         "that cannot keep up just runs slower -- the physics stays correct")
    ap.add_argument("--physics-hz", type=float, default=400.0,
                    help="physics rate; a multiple of 200. 400 is what the policy needs to track "
                         "well; 1000 is the task's own")
    ap.add_argument("--yolo-every", type=float, default=0.0,
                    help="minimum sim seconds between detector frames; 0 runs it as fast as it "
                         "can, on its own thread")
    ap.add_argument("--imgsz", type=int, default=480,
                    help="YOLO input size. 320 is twice as fast and loses a cat past ~1 m; "
                         "480 sees it to ~1.5 m")
    ap.add_argument("--weights", type=Path, default=WEIGHTS)
    ap.add_argument("--device", default=None, help="YOLO device: 0 for the GPU, cpu")
    ap.add_argument("--no-actors", action="store_true", help="no cat, no visitor")
    ap.add_argument("--no-yolo", action="store_true", help="no detector: wander and avoid only")
    ap.add_argument("--log", type=Path, default=None, help="write the pet's decisions here")
    ap.add_argument("--brain", choices=("auto", "deepseek", "rules"), default="auto",
                    help="who decides: deepseek (needs a DeepSeek key), rules (the built-in "
                         "reactions), auto = deepseek when the key is set, else rules")
    ap.add_argument("--llm-model", default=None, help="DeepSeek model (default deepseek-flash)")
    # For recording the video.
    ap.add_argument("--clean-osd", action="store_true",
                    help="camera window without the frame rate and the avoidance notes")
    ap.add_argument("--energy", type=float, default=None,
                    help="battery at the start, 0..1 (0.25 shows a trip to the dock within a minute)")
    ap.add_argument("--save-camera", type=Path, default=None,
                    help="also write the camera window, OSD included, to this .mp4 (sim-time "
                         "paced: plays back at real speed whatever the machine managed)")
    ap.add_argument("--tof-view", action=argparse.BooleanOptionalAction, default=True,
                    help="show the dToF (range image + obstacle map) beside the camera")
    ap.add_argument("--window-scale", type=int, default=2,
                    help="camera window size, times 320x240 (2 = 640x480)")
    return ap.parse_args()


def main() -> int:
    args = parse()

    from pet.avoid import ObstacleMap
    from pet.brain import Brain, Observation
    from pet.config import PetConfig
    from pet import zh
    from pet.perception import Detection, Perceiver, is_self
    from pet.sim.world import World

    cfg = PetConfig(seed=args.seed)
    world = World(physics_hz=args.physics_hz, actors=not args.no_actors, seed=args.seed,
                  viewer=args.viewer)
    director = client = None
    if args.brain != "rules":
        from pet.llm import DeepSeekClient, Director, LlmError

        if args.llm_model:
            cfg.llm.model = args.llm_model
        try:
            client = DeepSeekClient(cfg.llm)
            director = Director(cfg.llm, client)
            if getattr(client, "rejected", ""):
                print(f"[pet] {client.rejected}")
            print(f"[pet] 大脑：DeepSeek（{cfg.llm.model}），key 来自{client.key_source}，"
                  f"最多 {1 / cfg.llm.period_s:.0f} 次/秒；连不上时自动换回规则大脑")
        except LlmError as e:
            if args.brain == "deepseek":
                print(f"[pet] 用不了 DeepSeek：{e}。key 放在 jumper-crab-pet\\deepseek.key，或设置环境变量 DEEPSEEK_API_KEY")
                return 2
            print("[pet] 大脑：规则（没找到 DeepSeek key）")
    else:
        print("[pet] 大脑：规则")
    brain = Brain(cfg, director=director)
    if args.energy is not None:
        brain.energy = max(0.0, min(1.0, args.energy))
    perceiver = Perceiver(cfg.perception)
    obstacles = ObstacleMap(cfg.avoid)

    yolo = None
    if not args.no_yolo:
        from pet.sim.detector import Detector

        yolo = Detector(args.weights, device=args.device, imgsz=args.imgsz,
                        conf=cfg.perception.min_conf, plot=args.camera_window)
        print(f"[pet] YOLO {args.weights.name}，设备 {yolo.device}"
              f"{'（fp16）' if yolo.half else ''}，输入 {args.imgsz}，独立线程")

    # The window title stays ASCII: OpenCV's highgui takes it as a narrow string
    # on Windows, and Chinese there comes out garbled.
    WINDOW = "jumper sees"
    cv2 = None
    osd = None
    tof_view = None
    if args.camera_window and yolo is not None:
        try:
            import cv2 as _cv2

            from pet.sim.osd import Osd, Status

            _cv2.namedWindow(WINDOW, _cv2.WINDOW_NORMAL)
            win_w, win_h = 320 * args.window_scale, 240 * args.window_scale
            panel_w = round(260 * win_h / 480) if args.tof_view else 0
            _cv2.resizeWindow(WINDOW, win_w + panel_w, win_h)
            cv2 = _cv2
            osd = Osd(width=win_w)
            if args.tof_view:
                from pet.sim.tof_view import TofView

                tof_view = TofView(cfg.avoid, font=osd._font(round(14 * win_h / 480)))
            print(f"[pet] 相机窗口字体：{osd.font_path}")
        except Exception as error:  # noqa: BLE001
            print(f"[pet] 没有相机窗口（{error}）")

    def osd_status():
        note = zh.guard(brain.guard_note) if brain.guard_note != "charging" else ""
        return Status(
            mode=zh.mode(world.mode), behaviour=zh.behaviour(brain.behaviour),
            mood=zh.mood(brain.mood), battery=brain.energy,
            charging=getattr(brain.current, "docked", False),
            fps=None if args.clean_osd else yolo_fps,
            sees=[zh.cls(t.cls) for t in tracks],
            note="" if args.clean_osd else note,
            **llm_status(),
        )

    recorder = None
    if args.save_camera is not None:
        if cv2 is None:
            print("[pet] --save-camera 需要相机窗口（不要加 --no-camera-window / --no-yolo）")
        else:
            from pet.sim.recorder import Recorder

            recorder = Recorder(args.save_camera, fps=30)
            print(f"[pet] 相机画面同时录到 {args.save_camera}")

    def llm_status() -> dict:
        if director is None:
            return {}
        if director.dead:
            return dict(brain_label="规则（DeepSeek 已停用）", thought="")
        if not brain.llm_driving:
            return dict(brain_label="规则（DeepSeek 没响应）", thought="")
        return dict(brain_label="DeepSeek" + (" 思考中…" if director.busy else ""),
                    thought=director.thought)

    log = open(args.log, "w", encoding="utf-8") if args.log else None
    print("[pet] 开始了，关掉窗口或按 Ctrl+C 结束")

    brain_every = 0.1
    next_brain = next_yolo = 0.0
    next_status = 0.0
    tracks = []
    intent = None
    printed: set[int] = set()
    wall0 = time.perf_counter()
    rejected_seen = 0
    frames, yolo_fps, fps_t, fps_n = 0, 0.0, time.perf_counter(), 0
    try:
        while True:
            if args.seconds and world.t >= args.seconds:
                break
            if world.viewer is not None and not world.viewer.is_running:
                break

            # ── perception ──
            # The frame is rendered here and detected on the detector's thread, so
            # the robot keeps walking while YOLO thinks. One frame in flight.
            if yolo is not None:
                res = yolo.take()
                if res is not None:
                    dets = [Detection(c, p, b) for c, p, b in res.boxes]
                    h, w_ = res.rgb.shape[:2]
                    tracks = perceiver.update(dets, res.t, w_, h, res.self_mask)
                    frames += 1
                    if cv2 is not None and res.plot is not None:
                        show = res.plot  # BGR, unannotated
                        show[res.self_mask] = (show[res.self_mask] * 0.5).astype(show.dtype)
                        confirmed = {t.cls for t in tracks}
                        boxes = [(zh.cls(d.cls), d.conf, d.box, d.cls in confirmed)
                                 for d in dets if d.conf >= cfg.perception.min_conf
                                 and not is_self(d, res.self_mask, h, cfg.perception)]
                        show = osd.draw(show, osd_status(), boxes)
                        if tof_view is not None:
                            # The dToF beside the camera: its range image and the
                            # obstacle memory, at the camera window's height.
                            x_, y_, yaw_ = world.pose()
                            panel = tof_view.draw(getattr(world, "tof_image", None),
                                                  obstacles, (x_, y_, yaw_), world.t,
                                                  obstacles.clearance(x_, y_, yaw_),
                                                  height=show.shape[0])
                            show = np.hstack([show, panel])
                        cv2.imshow(WINDOW, show)
                        if recorder is not None:
                            recorder.add(show, res.t)
                        if cv2.waitKey(1) & 0xFF == ord("q"):
                            break
                if yolo.idle and world.t >= next_yolo:
                    next_yolo = world.t + args.yolo_every
                    rgb, self_mask = world.camera()
                    yolo.submit(rgb, self_mask, world.t)

            # ── the brain ──
            if world.t >= next_brain:
                next_brain = world.t + brain_every
                x, y, yaw = world.pose()
                obstacles.add(world.tof(), world.t, robot_xy=(x, y))
                st = world.body_state()
                obs = Observation(
                    t=world.t, tracks=tracks, clearance=obstacles.clearance(x, y, yaw),
                    mode=world.mode, speed=math.hypot(st["vx"], st["vy"]), yaw_rate=st["wz"],
                    tilt=st["tilt"], robot_xy=(x, y), yaw=yaw,
                )
                intent = brain.step(obs)
                if intent.trick:
                    if world.trick(intent.trick):
                        print(f"\n[pet] {world.t:7.1f}s  表演：{zh.mode(intent.trick)}")
                if intent.stop_trick:
                    world.leave_trick()
                world.command(intent.vx, intent.vy, intent.wz, intent.twist, intent.pitch,
                              intent.roll, intent.height)

                # DeepSeek's own notes (a failed request, an invalid reply) join
                # the brain's log, from the director's thread.
                while director is not None and director.log:
                    brain.log.append(director.log.pop(0))
                # DeepSeek's own notes (a failed request, an invalid reply) join
                # the brain's log; they come from the director's thread.
                while director is not None and director.log:
                    brain.log.append(director.log.pop(0))
                # Print every new line, not only the last: one tick can add two
                # (a command finishing and the next one starting).
                new = [e for e in brain.log if id(e) not in printed]
                for e in new:
                    printed.add(id(e))
                    t_, line = e
                    print(f"\n[pet] {t_:7.1f}s  {line}")
                    if log:
                        log.write(f"{t_:.2f}\t{line}\n")
                if len(printed) > 500:
                    printed.intersection_update(id(e) for e in brain.log)
                total_rej = sum(perceiver.rejected.values())
                if total_rej != rejected_seen and log:
                    log.write(f"{world.t:.2f}\tself-filter dropped {dict(perceiver.rejected)}\n")
                rejected_seen = total_rej

            world.step()

            # ── status line, and pacing ──
            if world.t >= next_status:
                next_status = world.t + 0.5
                now = time.perf_counter()
                if now - fps_t > 1.0:
                    yolo_fps = (frames - fps_n) / (now - fps_t)
                    fps_t, fps_n = now, frames
                cl = obs.clearance
                seen = "、".join(zh.cls(t.cls) for t in tracks) or "-"
                pct = round(brain.energy * 100)
                charging = getattr(brain.current, "docked", False)
                battery = f"{pct:3d}%" + ("充电中" if charging else "")
                # Padded by display width: CJK takes two terminal columns.
                print(f"\r[pet] {world.t:6.1f}s {zh.pad(zh.mode(world.mode), 8)} "
                      f"{zh.pad(zh.behaviour(brain.behaviour), 8)} "
                      f"心情 {zh.pad(zh.mood(brain.mood), 6)} 电量 {zh.pad(battery, 10)} "
                      f"无聊 {brain.boredom:.2f} 前方 {min(cl.front, 9):.2f}m "
                      f"YOLO {yolo_fps:4.1f}帧/秒 看到 {zh.pad(seen, 16)} "
                      f"{zh.pad(zh.guard(brain.guard_note), 14)}", end="", flush=True)
            if args.speed > 0:
                ahead = world.t / args.speed - (time.perf_counter() - wall0)
                if ahead > 0:
                    time.sleep(ahead)
    except KeyboardInterrupt:
        pass
    except Exception as e:
        print(f"\n[pet] 出错：{type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
    finally:
        wall = time.perf_counter() - wall0
        print(f"\n[pet] 仿真 {world.t:.1f} 秒，用时 {wall:.1f} 秒"
              f"（{world.t / max(wall, 1e-6):.2f} 倍实时）")
        if yolo is not None:
            print(f"[pet] YOLO：{frames} 帧，{frames / max(wall, 1e-6):.1f} 帧/秒，"
                  f"单帧推理 {yolo.infer_ms:.0f} ms")
            yolo.close()
        if perceiver.rejected:
            dropped = {zh.cls(k): v for k, v in perceiver.rejected.items()}
            print(f"[pet] 自身过滤丢掉：{dropped}")
        if director is not None:
            print(f"[pet] DeepSeek：请求 {director.calls} 次，成功 {director.ok}，"
                  f"回复无效 {director.bad}，失败 {director.failed}，过期丢弃 {director.stale}，"
                  f"平均延迟 {director.latency_s:.1f} 秒")
            if client is not None and client.tokens_in:
                print(f"[pet] DeepSeek：输入 {client.tokens_in} tokens（缓存命中 "
                      f"{client.tokens_cached}），输出 {client.tokens_out}，"
                      f"约 {client.cost_yuan():.3f} 元（按高峰价估）")
            if director.last_error:
                print(f"[pet] DeepSeek 最后一次出错：{director.last_error}")
        for line in world.transitions[-8:]:
            print(f"[pet]   {line}")
        if log:
            log.close()
        if recorder is not None:
            recorder.close()
            print(f"[pet] 相机录像：{args.save_camera}（{recorder.seconds:.0f} 秒）")
        if cv2 is not None:
            cv2.destroyAllWindows()
        world.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
