"""Optional AprilTag pose / distance estimation (calibration-aware)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

import cv2
import numpy as np


class PoseEstimator:
    """
    Estimate marker pose when camera intrinsics are provided.

    Without calibration, returns None and must not be shown as accurate range.
    """

    def __init__(self, calibration_path: Optional[str] = None, marker_size_m: float = 0.162) -> None:
        self.marker_size_m = float(marker_size_m)
        self.calibrated = False
        self.camera_matrix: Optional[np.ndarray] = None
        self.dist_coeffs: Optional[np.ndarray] = None
        self.label = "UNCALIBRATED — pose/distance not available"
        self.source_path = calibration_path

        if calibration_path:
            self._load(calibration_path)

    def _load(self, path: str) -> None:
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            fx = float(data["fx"])
            fy = float(data["fy"])
            cx = float(data["cx"])
            cy = float(data["cy"])
            dist = data.get("dist", [0, 0, 0, 0, 0])
            self.camera_matrix = np.array(
                [[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64
            )
            self.dist_coeffs = np.array(dist, dtype=np.float64).reshape(-1, 1)
            self.calibrated = True
            self.label = f"CALIBRATED estimate from {path}"
        except Exception as exc:  # noqa: BLE001
            self.calibrated = False
            self.label = f"UNCALIBRATED — failed to load calibration ({exc})"

    def estimate(self, landing_det: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        if not self.calibrated or landing_det is None:
            return None
        if self.camera_matrix is None or self.dist_coeffs is None:
            return None

        corners = np.array(landing_det["corners"], dtype=np.float64).reshape(1, 4, 2)
        # object points for a square marker centered at origin
        s = self.marker_size_m / 2.0
        obj = np.array(
            [[-s, s, 0], [s, s, 0], [s, -s, 0], [-s, -s, 0]], dtype=np.float64
        )

        image_pts = corners.reshape(4, 2)
        flags = getattr(cv2, "SOLVEPNP_IPPE_SQUARE", cv2.SOLVEPNP_ITERATIVE)
        ok, rvec, tvec = cv2.solvePnP(
            obj,
            image_pts,
            self.camera_matrix,
            self.dist_coeffs,
            flags=flags,
        )
        if not ok:
            return None

        t = tvec.reshape(3)
        distance_m = float(np.linalg.norm(t))
        return {
            "distance_m": round(distance_m, 3),
            "tvec_m": [round(float(v), 3) for v in t.tolist()],
            "rvec": [round(float(v), 4) for v in rvec.reshape(3).tolist()],
            "calibrated": True,
            "label": self.label,
            "warning": None,
        }

    def status_dict(self) -> Dict[str, Any]:
        return {
            "calibrated": self.calibrated,
            "label": self.label,
            "marker_size_m": self.marker_size_m,
            "calibration_path": self.source_path,
        }
