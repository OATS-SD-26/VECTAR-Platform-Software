"""Lightweight YOLOv8 nano object detection (CPU only)."""

from __future__ import annotations

import threading
import time
from typing import Any, Dict, List, Optional

import numpy as np

# yolov8n.pt is pretrained on COCO. There is NO "tractor" class.
# Closest vehicle-like classes: car, bus, truck, train, motorcycle.
COCO_NOTE = (
    "YOLOv8n uses COCO-80 classes — no 'tractor' class. "
    "YOLO is contextual only; landing guidance uses AprilTag 36h11."
)


class Detector:
    """Wraps Ultralytics YOLOv8n for optional CPU inference."""

    def __init__(self, model_name: str = "yolov8n.pt", conf: float = 0.35) -> None:
        self.model_name = model_name
        self.conf = conf
        self.enabled = True
        self.ready = False
        self.last_error: Optional[str] = None
        self.last_latency_ms = 0.0
        self.class_names: Dict[int, str] = {}
        self._model = None
        self._lock = threading.Lock()

    def load(self) -> bool:
        """Load the pretrained model. Downloads weights on first use."""
        try:
            from ultralytics import YOLO

            self._model = YOLO(self.model_name)
            self._model.to("cpu")
            self.class_names = dict(self._model.names or {})
            self.ready = True
            self.last_error = None
            return True
        except Exception as exc:  # noqa: BLE001
            self.ready = False
            self.last_error = str(exc)
            self._model = None
            return False

    def set_enabled(self, enabled: bool) -> None:
        self.enabled = bool(enabled)

    def detect(self, frame_bgr: np.ndarray) -> List[Dict[str, Any]]:
        if not self.enabled or not self.ready or self._model is None:
            self.last_latency_ms = 0.0
            return []

        with self._lock:
            t0 = time.perf_counter()
            results = self._model.predict(
                source=frame_bgr,
                conf=self.conf,
                device="cpu",
                imgsz=320,
                verbose=False,
            )
            self.last_latency_ms = (time.perf_counter() - t0) * 1000.0

        detections: List[Dict[str, Any]] = []
        if not results:
            return detections

        result = results[0]
        names = result.names or self.class_names or {}
        if result.boxes is None:
            return detections

        for box in result.boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
            detections.append(
                {
                    "label": names.get(cls_id, str(cls_id)),
                    "confidence": conf,
                    "box": [x1, y1, x2, y2],
                }
            )
        return detections

    def info_dict(self) -> Dict[str, Any]:
        return {
            "enabled": self.enabled,
            "ready": self.ready,
            "error": self.last_error,
            "latency_ms": round(self.last_latency_ms, 1),
            "model": self.model_name,
            "dataset_note": COCO_NOTE,
            "has_tractor_class": any(v.lower() == "tractor" for v in self.class_names.values()),
            "example_classes": [self.class_names[i] for i in sorted(self.class_names)[:12]],
        }

    @staticmethod
    def draw(frame_bgr: np.ndarray, detections: List[Dict[str, Any]]) -> np.ndarray:
        import cv2

        annotated = frame_bgr
        for det in detections:
            x1, y1, x2, y2 = [int(v) for v in det["box"]]
            label = det["label"]
            conf = det["confidence"]
            text = f"{label} {conf:.2f}"
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 180, 0), 2)
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(annotated, (x1, y1 - th - 6), (x1 + tw + 4, y1), (0, 180, 0), -1)
            cv2.putText(
                annotated,
                text,
                (x1 + 2, y1 - 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
        return annotated
