"""Demo configuration defaults (overridable via CLI)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional


@dataclass
class DemoConfig:
    # Camera
    camera_index: int = 0
    width: int = 640
    height: int = 480
    backend: str = "auto"  # auto | msmf | dshow | v4l2 | any

    # Landing marker (AprilTag 36h11)
    landing_marker_id: int = 0
    marker_size_m: float = 0.162  # physical black-square side length (meters)

    # Alignment (pixels from frame center)
    align_tolerance_px: float = 40.0
    stable_frames_required: int = 5
    aligned_frames_required: int = 8
    loss_grace_frames: int = 10
    stale_timeout_s: float = 0.75

    # Optional camera calibration JSON path (fx, fy, cx, cy, dist)
    calibration_path: Optional[str] = None

    # Logging
    log_csv: bool = True
    log_dir: str = "logs"

    # Host
    host: str = "127.0.0.1"
    port: int = 5000
    no_yolo: bool = False

    def to_public_dict(self) -> Dict[str, Any]:
        return asdict(self)
