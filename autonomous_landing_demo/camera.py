"""USB camera capture for laptop webcams and Arducam monochrome cameras."""

from __future__ import annotations

import sys
import threading
import time
from typing import List, Optional, Tuple

import cv2
import numpy as np


def list_camera_indexes(max_index: int = 6) -> List[dict]:
    """Probe camera indexes (Windows MSMF/DSHOW, Linux V4L2). For setup only."""
    found = []
    backends = _backends_for_name("auto")
    for idx in range(max_index):
        for name, backend in backends:
            cap = cv2.VideoCapture(idx, backend)
            if not cap.isOpened():
                cap.release()
                continue
            ok, frame = cap.read()
            info = {
                "index": idx,
                "backend": name,
                "opened": True,
                "shape": None if frame is None else list(frame.shape),
                "monochrome": False if frame is None else Camera._looks_monochrome(frame),
            }
            found.append(info)
            cap.release()
            break
    return found


def _backends_for_name(backend: str) -> List[Tuple[str, int]]:
    backend = (backend or "auto").lower()
    mapping = []
    if sys.platform.startswith("win"):
        if hasattr(cv2, "CAP_MSMF"):
            mapping.append(("MSMF", cv2.CAP_MSMF))
        if hasattr(cv2, "CAP_DSHOW"):
            mapping.append(("DSHOW", cv2.CAP_DSHOW))
    elif hasattr(cv2, "CAP_V4L2"):
        mapping.append(("V4L2", cv2.CAP_V4L2))
    mapping.append(("ANY", cv2.CAP_ANY))

    if backend == "auto":
        return mapping
    for name, code in mapping:
        if name.lower() == backend:
            return [(name, code)]
    return mapping


class Camera:
    """OpenCV VideoCapture wrapper with monochrome → BGR conversion for YOLO.

    Uses a background grabber thread so USB cameras (e.g. Arducam OV9281) keep
    draining frames while vision/Flask work, which avoids the common "one frame
    then freeze" stall on Windows.
    """

    def __init__(
        self,
        device_index: int = 0,
        width: int = 640,
        height: int = 480,
        backend: str = "auto",
    ) -> None:
        self.device_index = device_index
        self.width = width
        self.height = height
        self.backend_preference = backend
        self._cap: Optional[cv2.VideoCapture] = None
        self._cap_lock = threading.Lock()
        self._frame_lock = threading.Lock()
        self._latest: Optional[np.ndarray] = None
        self._frame_id = 0
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self.connected = False
        self.is_monochrome = False
        self.backend_name = "none"
        self.actual_width = width
        self.actual_height = height

    def _configure(self, cap: cv2.VideoCapture, fourcc: Optional[str] = None) -> None:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if fourcc:
            try:
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
            except Exception:
                pass
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_FPS, 30)

    def _warmup(self, cap: cv2.VideoCapture, attempts: int = 10) -> Tuple[bool, Optional[np.ndarray]]:
        last = None
        for _ in range(attempts):
            ok, frame = cap.read()
            if ok and frame is not None:
                last = frame
            time.sleep(0.02)
        if last is None:
            return False, None
        return True, last

    def open(self) -> bool:
        """Open the camera. Returns True on success."""
        self.release()

        # Prefer no forced FOURCC first (better for many UVC mono cams), then MJPG/YUY2.
        fourcc_attempts: List[Optional[str]] = [None, "MJPG", "YUY2"]

        for name, backend in _backends_for_name(self.backend_preference):
            for fourcc in fourcc_attempts:
                cap = cv2.VideoCapture(self.device_index, backend)
                if not cap.isOpened():
                    cap.release()
                    continue

                self._configure(cap, fourcc)
                ok, frame = self._warmup(cap)
                if not ok or frame is None:
                    cap.release()
                    continue

                # Reject obviously black first frames after warmup (bad format).
                if float(np.mean(frame)) < 1.0:
                    cap.release()
                    continue

                self._cap = cap
                self.backend_name = name if fourcc is None else f"{name}/{fourcc}"
                self.is_monochrome = self._looks_monochrome(frame)
                prepared = self.to_bgr(frame) if self.is_monochrome else frame
                self.actual_height, self.actual_width = prepared.shape[:2]
                with self._frame_lock:
                    self._latest = prepared
                    self._frame_id = 1
                self.connected = True
                self._running = True
                self._thread = threading.Thread(target=self._grab_loop, name="camera-grab", daemon=True)
                self._thread.start()
                print(
                    f"Camera backend={self.backend_name}, index={self.device_index}, "
                    f"shape={prepared.shape}, monochrome={self.is_monochrome}"
                )
                return True

        self.connected = False
        return False

    def _grab_loop(self) -> None:
        failures = 0
        while self._running:
            with self._cap_lock:
                cap = self._cap
                if cap is None:
                    break
                ok, frame = cap.read()

            if not ok or frame is None:
                failures += 1
                self.connected = False
                time.sleep(0.02)
                if failures > 40:
                    failures = 0
                    self._try_reopen()
                continue

            failures = 0
            if self.is_monochrome or self._looks_monochrome(frame):
                self.is_monochrome = True
                frame = self.to_bgr(frame)

            with self._frame_lock:
                self._latest = frame
                self._frame_id += 1
            self.actual_height, self.actual_width = frame.shape[:2]
            self.connected = True

    def _try_reopen(self) -> None:
        with self._cap_lock:
            if self._cap is not None:
                self._cap.release()
                self._cap = None
        # Reuse open() logic without killing the grab thread flag.
        for name, backend in _backends_for_name(self.backend_preference):
            for fourcc in (None, "MJPG", "YUY2"):
                cap = cv2.VideoCapture(self.device_index, backend)
                if not cap.isOpened():
                    cap.release()
                    continue
                self._configure(cap, fourcc)
                ok, frame = self._warmup(cap, attempts=5)
                if not ok or frame is None:
                    cap.release()
                    continue
                with self._cap_lock:
                    self._cap = cap
                self.backend_name = name if fourcc is None else f"{name}/{fourcc}"
                if self._looks_monochrome(frame):
                    self.is_monochrome = True
                    frame = self.to_bgr(frame)
                with self._frame_lock:
                    self._latest = frame
                    self._frame_id += 1
                self.connected = True
                return

    @staticmethod
    def _looks_monochrome(frame: np.ndarray) -> bool:
        if frame.ndim == 2:
            return True
        if frame.ndim == 3 and frame.shape[2] == 1:
            return True
        if frame.ndim == 3 and frame.shape[2] == 3:
            sample = frame[::16, ::16]
            return bool(
                np.allclose(sample[:, :, 0], sample[:, :, 1])
                and np.allclose(sample[:, :, 1], sample[:, :, 2])
            )
        return False

    @staticmethod
    def to_bgr(frame: np.ndarray) -> np.ndarray:
        if frame is None:
            return frame
        if frame.ndim == 2:
            return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        if frame.ndim == 3 and frame.shape[2] == 1:
            return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        return frame

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        with self._frame_lock:
            if self._latest is None:
                return False, None
            return True, self._latest.copy()

    def release(self) -> None:
        self._running = False
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.0)
        self._thread = None
        with self._cap_lock:
            if self._cap is not None:
                self._cap.release()
                self._cap = None
        with self._frame_lock:
            self._latest = None
        self.connected = False
