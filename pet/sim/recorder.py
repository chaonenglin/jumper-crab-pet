"""Write the camera window to an .mp4 at sim-time pace, for the video.

The simulation runs slower than real time (0.5-0.6x on the dev PC), so frames
arrive late. Each frame is written as many times as it covers at `fps` of sim
time: 3 s of simulation become 3 s of video, whatever wall time it took.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


class Recorder:
    def __init__(self, path: Path, fps: int = 30) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fps = fps
        self._writer = None
        self._t0 = None
        self._frames = 0
        self._last = None

    def add(self, bgr: np.ndarray, t: float) -> None:
        import cv2

        if self._writer is None:
            h, w = bgr.shape[:2]
            self._writer = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*"mp4v"),
                                           self.fps, (w, h))
            if not self._writer.isOpened():
                raise RuntimeError(f"cannot write {self.path}")
            self._t0 = t
        # Hold the previous frame until sim time catches up to this one.
        due = int((t - self._t0) * self.fps)
        while self._frames < due and self._last is not None:
            self._writer.write(self._last)
            self._frames += 1
        self._last = np.ascontiguousarray(bgr)
        if self._frames == 0:
            self._writer.write(self._last)
            self._frames = 1

    @property
    def seconds(self) -> float:
        return self._frames / self.fps

    def close(self) -> None:
        if self._writer is not None:
            if self._last is not None:
                self._writer.write(self._last)
            self._writer.release()
            self._writer = None
