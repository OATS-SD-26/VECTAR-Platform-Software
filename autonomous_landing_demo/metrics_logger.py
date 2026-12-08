"""CSV logging for CDR engineering tests."""

from __future__ import annotations

import csv
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional


_FIELDS = [
    "timestamp_iso",
    "unix_time",
    "guidance_state",
    "marker_ids",
    "landing_id_seen",
    "offset_x_px",
    "offset_y_px",
    "abs_offset_px",
    "direction",
    "in_tolerance",
    "fps",
    "yolo_latency_ms",
    "apriltag_latency_ms",
    "reacquisition_time_s",
    "pose_distance_m",
    "pose_calibrated",
    "camera_connected",
    "note",
]


class MetricsLogger:
    def __init__(self, enabled: bool = True, log_dir: str = "logs") -> None:
        self.enabled = enabled
        self._lock = threading.Lock()
        self.path: Optional[Path] = None
        self._fh = None
        self._writer = None

        if not enabled:
            return

        directory = Path(log_dir)
        directory.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.path = directory / f"landing_demo_{stamp}.csv"
        self._fh = self.path.open("w", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._fh, fieldnames=_FIELDS)
        self._writer.writeheader()
        self._fh.flush()

    def log(self, row: Dict[str, Any]) -> None:
        if not self.enabled or self._writer is None:
            return
        payload = {k: row.get(k, "") for k in _FIELDS}
        with self._lock:
            self._writer.writerow(payload)
            if self._fh is not None:
                self._fh.flush()

    def close(self) -> None:
        with self._lock:
            if self._fh is not None:
                self._fh.close()
                self._fh = None
                self._writer = None

    @staticmethod
    def now_iso() -> str:
        return datetime.now(timezone.utc).isoformat()
