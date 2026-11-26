"""YOLO on its own thread, so the robot does not stand still while it thinks.

Rendering stays on the main thread (the GL context lives there); only inference
moves. torch releases the GIL inside its kernels, so physics keeps stepping while
a frame is being detected. One frame in flight at a time: a new frame is only
rendered once the previous result is back, so the detector never falls behind
and never works on a stale picture.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass

import numpy as np


@dataclass
class Result:
    t: float            # sim time the frame was taken at
    rgb: np.ndarray
    self_mask: np.ndarray
    boxes: list         # [(cls, conf, (x1, y1, x2, y2)), ...]
    plot: np.ndarray | None
    infer_ms: float


class Detector:
    def __init__(self, weights, device=None, imgsz: int = 480, conf: float = 0.25,
                 plot: bool = False) -> None:
        import torch
        from ultralytics import YOLO

        self.device = device if device is not None else (0 if torch.cuda.is_available() else "cpu")
        self.half = self.device != "cpu"
        self.imgsz, self.conf, self.want_plot = imgsz, conf, plot
        self.model = YOLO(str(weights))
        # fp16 only on a GPU. Ultralytics renamed `half` to `quantize=16` and
        # warns about the old name on every single call; an older Ultralytics
        # has no `quantize`, so pick by what default.yaml knows.
        self._kw = {"device": self.device, "imgsz": imgsz, "verbose": False}
        if self.half:
            from ultralytics.cfg import DEFAULT_CFG_DICT

            if "quantize" in DEFAULT_CFG_DICT:
                self._kw["quantize"] = 16
            else:
                self._kw["half"] = True
        # The first call builds kernels and takes far longer than the rest; pay it here.
        dummy = np.zeros((imgsz * 3 // 4, imgsz, 3), dtype=np.uint8)
        self.model(dummy, **self._kw)

        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._job = None
        self._result: Result | None = None
        self._busy = False
        self._stop = False
        self.done = 0
        self.infer_ms = 0.0
        self._thread = threading.Thread(target=self._run, name="yolo", daemon=True)
        self._thread.start()

    @property
    def idle(self) -> bool:
        return not self._busy

    def submit(self, rgb: np.ndarray, self_mask: np.ndarray, t: float) -> None:
        with self._lock:
            self._job = (rgb, self_mask, t)
            self._busy = True
        self._wake.set()

    def take(self) -> Result | None:
        with self._lock:
            r, self._result = self._result, None
        return r

    def _run(self) -> None:
        while not self._stop:
            self._wake.wait()
            self._wake.clear()
            with self._lock:
                job, self._job = self._job, None
            if job is None:
                continue
            rgb, mask, t = job
            t0 = time.perf_counter()
            # Ultralytics takes a numpy image as BGR (OpenCV's order). Handed RGB,
            # it sees a blue cat -- and stops finding cats.
            res = self.model(rgb[..., ::-1], conf=self.conf, **self._kw)[0]
            ms = (time.perf_counter() - t0) * 1e3
            boxes = [
                (res.names[int(c)], float(p), tuple(float(v) for v in b))
                for c, p, b in zip(res.boxes.cls.tolist(), res.boxes.conf.tolist(),
                                   res.boxes.xyxy.tolist(), strict=True)
            ]
            # The window draws its own boxes (with Chinese labels, see osd.py), so
            # the frame is passed through as BGR, unannotated.
            plot = np.ascontiguousarray(rgb[..., ::-1]) if self.want_plot else None
            with self._lock:
                self._result = Result(t, rgb, mask, boxes, plot, ms)
                self._busy = False
                self.done += 1
                self.infer_ms = ms if self.done == 1 else 0.8 * self.infer_ms + 0.2 * ms

    def close(self) -> None:
        self._stop = True
        self._wake.set()
        self._thread.join(timeout=2.0)
