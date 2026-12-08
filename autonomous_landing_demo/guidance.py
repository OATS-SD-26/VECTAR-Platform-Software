"""Landing guidance state machine (vision-only — no flight commands)."""

from __future__ import annotations

import time
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, Optional, Tuple


class GuidanceState(str, Enum):
    SEARCH = "SEARCH"
    TRACK = "TRACK"
    ALIGN = "ALIGN"
    ALIGNED = "ALIGNED"
    HOLD = "HOLD"


@dataclass
class GuidanceResult:
    state: GuidanceState
    offset_x_px: Optional[float]
    offset_y_px: Optional[float]
    abs_offset_px: Optional[float]
    direction: str
    in_tolerance: bool
    target_seen: bool
    stable_count: int
    aligned_count: int
    loss_count: int
    reacquisition_time_s: Optional[float]
    note: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "state": self.state.value,
            "offset_x_px": self.offset_x_px,
            "offset_y_px": self.offset_y_px,
            "abs_offset_px": self.abs_offset_px,
            "direction": self.direction,
            "in_tolerance": self.in_tolerance,
            "target_seen": self.target_seen,
            "stable_count": self.stable_count,
            "aligned_count": self.aligned_count,
            "loss_count": self.loss_count,
            "reacquisition_time_s": self.reacquisition_time_s,
            "note": self.note,
        }


def frame_center(width: int, height: int) -> Tuple[float, float]:
    return width / 2.0, height / 2.0


def compute_offsets(
    target_center: Tuple[float, float], frame_w: int, frame_h: int
) -> Tuple[float, float, float]:
    """
    Pixel offsets from frame center to marker center.

    +x = target is right of center; +y = target is below center.
    """
    cx, cy = frame_center(frame_w, frame_h)
    ox = float(target_center[0] - cx)
    oy = float(target_center[1] - cy)
    return ox, oy, (ox * ox + oy * oy) ** 0.5


def direction_from_offsets(ox: float, oy: float, tolerance: float) -> str:
    if abs(ox) <= tolerance and abs(oy) <= tolerance:
        return "CENTER"
    parts = []
    if abs(oy) > tolerance:
        parts.append("MOVE UP" if oy > 0 else "MOVE DOWN")
        # Image y grows downward: target below center => camera/drone should move down
        # For operator-facing guidance with a downward-looking camera during landing:
        # "target below center" means translate vehicle in +forward or visually "down" on HUD.
        # We use screen-relative cues for the CDR demo.
        parts[-1] = "TARGET BELOW" if oy > 0 else "TARGET ABOVE"
    if abs(ox) > tolerance:
        parts.append("TARGET RIGHT" if ox > 0 else "TARGET LEFT")
    return " / ".join(parts)


class GuidanceController:
    """
    SEARCH → TRACK → ALIGN → ALIGNED → HOLD

    Vision guidance only. Never issues flight commands.
    Does NOT claim a successful autonomous landing.
    """

    def __init__(
        self,
        landing_marker_id: int,
        align_tolerance_px: float = 40.0,
        stable_frames_required: int = 5,
        aligned_frames_required: int = 8,
        loss_grace_frames: int = 10,
        stale_timeout_s: float = 0.75,
    ) -> None:
        self.landing_marker_id = landing_marker_id
        self.align_tolerance_px = align_tolerance_px
        self.stable_frames_required = stable_frames_required
        self.aligned_frames_required = aligned_frames_required
        self.loss_grace_frames = loss_grace_frames
        self.stale_timeout_s = stale_timeout_s

        self.state = GuidanceState.SEARCH
        self.stable_count = 0
        self.aligned_count = 0
        self.loss_count = 0
        self._lost_at: Optional[float] = None
        self._last_seen_at: Optional[float] = None
        self.last_reacquisition_time_s: Optional[float] = None
        self._pending_reacq_start: Optional[float] = None

    def reset(self) -> None:
        self.state = GuidanceState.SEARCH
        self.stable_count = 0
        self.aligned_count = 0
        self.loss_count = 0
        self._lost_at = None
        self._last_seen_at = None
        self.last_reacquisition_time_s = None
        self._pending_reacq_start = None

    def update(
        self,
        landing_det: Optional[Dict[str, Any]],
        frame_w: int,
        frame_h: int,
        now: Optional[float] = None,
    ) -> GuidanceResult:
        now = time.time() if now is None else now
        note = "Vision guidance only — not an autonomous landing confirmation."

        if landing_det is None:
            return self._handle_loss(now, note)

        # Fresh observation of designated marker.
        ox, oy, abs_off = compute_offsets(landing_det["center"], frame_w, frame_h)
        in_tol = abs(ox) <= self.align_tolerance_px and abs(oy) <= self.align_tolerance_px
        direction = direction_from_offsets(ox, oy, self.align_tolerance_px)

        if self._pending_reacq_start is not None:
            self.last_reacquisition_time_s = now - self._pending_reacq_start
            self._pending_reacq_start = None

        self._last_seen_at = now
        self._lost_at = None
        self.loss_count = 0
        self.stable_count += 1

        if self.stable_count < self.stable_frames_required:
            self.state = GuidanceState.TRACK
            self.aligned_count = 0
        elif not in_tol:
            self.state = GuidanceState.ALIGN
            self.aligned_count = 0
        else:
            self.aligned_count += 1
            if self.aligned_count >= self.aligned_frames_required or self.state == GuidanceState.HOLD:
                self.state = GuidanceState.HOLD
            else:
                self.state = GuidanceState.ALIGNED

        return GuidanceResult(
            state=self.state,
            offset_x_px=round(ox, 1),
            offset_y_px=round(oy, 1),
            abs_offset_px=round(abs_off, 1),
            direction=direction,
            in_tolerance=in_tol,
            target_seen=True,
            stable_count=self.stable_count,
            aligned_count=self.aligned_count,
            loss_count=self.loss_count,
            reacquisition_time_s=self.last_reacquisition_time_s,
            note=note,
        )

    def _handle_loss(self, now: float, note: str) -> GuidanceResult:
        self.loss_count += 1
        if self._lost_at is None:
            self._lost_at = now
            if self.state != GuidanceState.SEARCH:
                self._pending_reacq_start = now

        # Stale / brief dropout: hold last state briefly while in HOLD/ALIGNED.
        within_grace = self.loss_count <= self.loss_grace_frames
        timed_out = (
            self._last_seen_at is not None
            and (now - self._last_seen_at) > self.stale_timeout_s
        )

        if within_grace and not timed_out and self.state in (
            GuidanceState.HOLD,
            GuidanceState.ALIGNED,
            GuidanceState.ALIGN,
            GuidanceState.TRACK,
        ):
            return GuidanceResult(
                state=self.state,
                offset_x_px=None,
                offset_y_px=None,
                abs_offset_px=None,
                direction="TARGET LOST (grace)",
                in_tolerance=False,
                target_seen=False,
                stable_count=self.stable_count,
                aligned_count=self.aligned_count,
                loss_count=self.loss_count,
                reacquisition_time_s=self.last_reacquisition_time_s,
                note=note + " Temporary target loss — grace period active.",
            )

        # Declared lost → back to SEARCH.
        self.state = GuidanceState.SEARCH
        self.stable_count = 0
        self.aligned_count = 0
        return GuidanceResult(
            state=self.state,
            offset_x_px=None,
            offset_y_px=None,
            abs_offset_px=None,
            direction="SEARCHING",
            in_tolerance=False,
            target_seen=False,
            stable_count=self.stable_count,
            aligned_count=self.aligned_count,
            loss_count=self.loss_count,
            reacquisition_time_s=self.last_reacquisition_time_s,
            note=note + " Designated landing marker not visible.",
        )


def draw_guidance_overlay(
    frame,
    guidance: GuidanceResult,
    tolerance_px: float,
) -> None:
    """Draw center crosshair, tolerance box, and directional cues."""
    import cv2

    h, w = frame.shape[:2]
    cx, cy = int(w / 2), int(h / 2)

    # Crosshair
    cv2.drawMarker(frame, (cx, cy), (255, 255, 255), cv2.MARKER_CROSS, 24, 1, cv2.LINE_AA)

    # Tolerance box
    t = int(tolerance_px)
    cv2.rectangle(frame, (cx - t, cy - t), (cx + t, cy + t), (80, 80, 80), 1, cv2.LINE_AA)

    if guidance.offset_x_px is not None and guidance.offset_y_px is not None:
        tx = int(cx + guidance.offset_x_px)
        ty = int(cy + guidance.offset_y_px)
        cv2.arrowedLine(frame, (cx, cy), (tx, ty), (0, 200, 255), 2, cv2.LINE_AA, tipLength=0.2)

    color = {
        GuidanceState.SEARCH: (0, 0, 220),
        GuidanceState.TRACK: (0, 165, 255),
        GuidanceState.ALIGN: (0, 220, 255),
        GuidanceState.ALIGNED: (0, 220, 0),
        GuidanceState.HOLD: (0, 255, 0),
    }.get(guidance.state, (200, 200, 200))

    cv2.putText(
        frame,
        f"STATE: {guidance.state.value}",
        (10, 48),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        color,
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"{guidance.direction}",
        (10, 74),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (230, 230, 230),
        1,
        cv2.LINE_AA,
    )
    if guidance.offset_x_px is not None:
        cv2.putText(
            frame,
            f"err: dx={guidance.offset_x_px:.0f}px dy={guidance.offset_y_px:.0f}px",
            (10, 98),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (200, 200, 200),
            1,
            cv2.LINE_AA,
        )

    # Safety banner
    cv2.putText(
        frame,
        "NO FLIGHT CMDS — visual alignment != landing success",
        (10, h - 34),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (0, 180, 255),
        1,
        cv2.LINE_AA,
    )
