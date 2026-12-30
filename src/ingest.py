"""Unified CCTV RTSP stream & offline video file reader."""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Iterator, Optional

import cv2
import numpy as np


@dataclass
class FramePacket:
    frame_idx: int
    timestamp_sec: float
    frame: np.ndarray


class VideoStreamReader:
    """Reads either an offline video file or a live RTSP stream.

    For RTSP streams, a background thread continuously grabs the latest frame
    so inference never builds up latency behind the live feed.
    """

    def __init__(
        self,
        source: str | int,
        target_fps: float = 10.0,
        reconnect_delay: float = 2.0,
        max_reconnects: int = 5,
    ):
        raw_src = str(source).strip()
        self.is_webcam = isinstance(source, int) or raw_src.lower() == "webcam" or raw_src.isdigit()
        self.cam_index = 0 if raw_src.lower() == "webcam" else (int(raw_src) if self.is_webcam else -1)
        self.source = raw_src
        self.is_rtsp = self.source.lower().startswith(("rtsp://", "rtmp://", "http://", "https://"))
        self.is_live = self.is_rtsp or self.is_webcam
        self.target_fps = target_fps
        self.reconnect_delay = reconnect_delay
        self.max_reconnects = max_reconnects

        self._cap: Optional[cv2.VideoCapture] = None
        self._latest_frame: Optional[np.ndarray] = None
        self._latest_ts: float = 0.0
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def _open(self) -> bool:
        if self._cap is not None:
            self._cap.release()
        if self.is_webcam:
            self._cap = cv2.VideoCapture(self.cam_index, cv2.CAP_DSHOW)
            if not self._cap.isOpened():
                self._cap = cv2.VideoCapture(self.cam_index)
        elif self.is_rtsp:
            self._cap = cv2.VideoCapture(self.source, cv2.CAP_FFMPEG)
            self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        else:
            self._cap = cv2.VideoCapture(self.source)
        return self._cap.isOpened()

    def _rtsp_loop(self) -> None:
        reconnects = 0
        while not self._stop_event.is_set():
            if self._cap is None or not self._cap.isOpened():
                if not self._open():
                    reconnects += 1
                    if reconnects > self.max_reconnects:
                        break
                    time.sleep(self.reconnect_delay)
                    continue
                reconnects = 0

            ok, frame = self._cap.read()
            if not ok or frame is None:
                self._cap.release()
                self._cap = None
                time.sleep(self.reconnect_delay)
                continue

            with self._lock:
                self._latest_frame = frame
                self._latest_ts = time.time()

    def frames(self, max_frames: Optional[int] = None) -> Iterator[FramePacket]:
        if self.is_live:
            self._stop_event.clear()
            self._thread = threading.Thread(target=self._rtsp_loop, daemon=True)
            self._thread.start()
            interval = 1.0 / max(self.target_fps, 1.0)
            start_t = time.time()
            idx = 0
            try:
                while not self._stop_event.is_set():
                    if max_frames is not None and idx >= max_frames:
                        break
                    t0 = time.time()
                    with self._lock:
                        frame = None if self._latest_frame is None else self._latest_frame.copy()
                        ts = self._latest_ts - start_t
                    if frame is not None:
                        yield FramePacket(frame_idx=idx, timestamp_sec=max(0.0, ts), frame=frame)
                        idx += 1
                    elapsed = time.time() - t0
                    if elapsed < interval:
                        time.sleep(interval - elapsed)
            finally:
                self.close()
        else:
            if not self._open():
                raise RuntimeError(f"Failed to open video source: {self.source}")
            src_fps = self._cap.get(cv2.CAP_PROP_FPS) or 25.0
            if src_fps <= 0 or src_fps > 120:
                src_fps = 25.0
            step = max(1, int(round(src_fps / max(self.target_fps, 1.0))))
            raw_idx = 0
            out_idx = 0
            try:
                while True:
                    if max_frames is not None and out_idx >= max_frames:
                        break
                    ok, frame = self._cap.read()
                    if not ok or frame is None:
                        break
                    if raw_idx % step == 0:
                        yield FramePacket(
                            frame_idx=out_idx,
                            timestamp_sec=raw_idx / src_fps,
                            frame=frame,
                        )
                        out_idx += 1
                    raw_idx += 1
            finally:
                self.close()

    def close(self) -> None:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        if self._cap is not None:
            self._cap.release()
            self._cap = None
