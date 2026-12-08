"""AprilTag 36h11 detection using OpenCV ArUco."""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np


class AprilTagDetector:
    """Detect AprilTag 36h11 markers. Returns IDs, corners, centers, boxes."""

    FAMILY = "36h11"

    def __init__(self) -> None:
        self.ready = False
        self.last_error: Optional[str] = None
        self.last_latency_ms = 0.0
        self._detector = None

        try:
            dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
            parameters = cv2.aruco.DetectorParameters()
            # Slightly more tolerant for demo lighting / motion.
            parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
            self._detector = cv2.aruco.ArucoDetector(dictionary, parameters)
            self.ready = True
        except Exception as exc:  # noqa: BLE001
            self.last_error = str(exc)
            self.ready = False

    def detect(self, frame_bgr: np.ndarray) -> List[Dict[str, Any]]:
        """
        Detect markers in a BGR frame.

        Each detection: id, corners (4x2), center (x,y), box (x1,y1,x2,y2).
        """
        if not self.ready or self._detector is None or frame_bgr is None:
            return []

        if frame_bgr.ndim == 3:
            gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        else:
            gray = frame_bgr

        t0 = time.perf_counter()
        corners_list, ids, _rejected = self._detector.detectMarkers(gray)
        self.last_latency_ms = (time.perf_counter() - t0) * 1000.0

        detections: List[Dict[str, Any]] = []
        if ids is None:
            return detections

        for i, marker_id in enumerate(ids.flatten()):
            corners = corners_list[i].reshape(4, 2).astype(float)
            center = corners.mean(axis=0)
            x1, y1 = corners.min(axis=0)
            x2, y2 = corners.max(axis=0)
            detections.append(
                {
                    "id": int(marker_id),
                    "corners": corners.tolist(),
                    "center": (float(center[0]), float(center[1])),
                    "box": (float(x1), float(y1), float(x2), float(y2)),
                    "family": self.FAMILY,
                }
            )
        return detections

    @staticmethod
    def draw(
        frame_bgr: np.ndarray,
        detections: List[Dict[str, Any]],
        landing_id: int,
    ) -> np.ndarray:
        """Draw marker outlines; highlight the designated landing ID."""
        annotated = frame_bgr
        for det in detections:
            corners = np.array(det["corners"], dtype=np.int32)
            is_landing = int(det["id"]) == int(landing_id)
            color = (0, 220, 255) if is_landing else (160, 160, 160)
            thickness = 2 if is_landing else 1
            cv2.polylines(annotated, [corners], True, color, thickness, cv2.LINE_AA)

            cx, cy = int(det["center"][0]), int(det["center"][1])
            cv2.circle(annotated, (cx, cy), 4, color, -1, cv2.LINE_AA)

            label = f"ID {det['id']}" + (" LANDING" if is_landing else " (ignored)")
            cv2.putText(
                annotated,
                label,
                (cx + 6, cy - 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                1,
                cv2.LINE_AA,
            )
        return annotated

    @staticmethod
    def select_landing_marker(
        detections: List[Dict[str, Any]], landing_id: int
    ) -> Tuple[Optional[Dict[str, Any]], List[int]]:
        """Return the designated landing marker (if present) and all seen IDs."""
        ids = [int(d["id"]) for d in detections]
        for det in detections:
            if int(det["id"]) == int(landing_id):
                return det, ids
        return None, ids
