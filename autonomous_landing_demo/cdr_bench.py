"""
CDR evidence bench — fill Observed metrics for the presentation table.

Runs:
  1) Synthetic AprilTag / guidance proofs (no camera required)
  2) Optional live camera timing (FPS + AprilTag latency)
  3) Writes markdown + JSON evidence under evidence/

Does NOT claim autonomous landing success or uncalibrated physical range.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from apriltag_detector import AprilTagDetector
from guidance import GuidanceController, GuidanceState


def _make_tag_frame(tag_id: int, canvas: Tuple[int, int] = (640, 480), tag_px: int = 160) -> np.ndarray:
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    marker = cv2.aruco.generateImageMarker(dictionary, tag_id, tag_px)
    w, h = canvas
    frame = np.full((h, w), 255, dtype=np.uint8)
    x0 = (w - tag_px) // 2
    y0 = (h - tag_px) // 2
    frame[y0 : y0 + tag_px, x0 : x0 + tag_px] = marker
    return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)


def _make_offset_tag_frame(tag_id: int, offset_xy: Tuple[int, int], canvas=(640, 480), tag_px=120) -> np.ndarray:
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    marker = cv2.aruco.generateImageMarker(dictionary, tag_id, tag_px)
    w, h = canvas
    frame = np.full((h, w), 255, dtype=np.uint8)
    cx = w // 2 + offset_xy[0] - tag_px // 2
    cy = h // 2 + offset_xy[1] - tag_px // 2
    cx = max(0, min(w - tag_px, cx))
    cy = max(0, min(h - tag_px, cy))
    frame[cy : cy + tag_px, cx : cx + tag_px] = marker
    return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)


def test_incorrect_id_rejection(landing_id: int = 0, wrong_id: int = 1) -> Dict[str, Any]:
    detector = AprilTagDetector()
    guidance = GuidanceController(landing_marker_id=landing_id, stable_frames_required=3)

    frame = _make_tag_frame(wrong_id)
    tags = detector.detect(frame)
    landing, ids = AprilTagDetector.select_landing_marker(tags, landing_id)
    result = guidance.update(landing, frame.shape[1], frame.shape[0])

    ok = (
        wrong_id in ids
        and landing is None
        and result.state == GuidanceState.SEARCH
        and result.target_seen is False
    )
    return {
        "metric": "Incorrect ID rejection",
        "passed": ok,
        "observed": (
            f"ID {wrong_id} detected but ignored for guidance; state stayed {result.state.value}"
            if ok
            else f"FAIL ids={ids} state={result.state.value}"
        ),
        "method": "Synthetic AprilTag image (software proof)",
        "details": {"seen_ids": ids, "landing_seen": landing is not None, "state": result.state.value},
    }


def test_target_loss_and_reacquisition(landing_id: int = 0) -> Dict[str, Any]:
    detector = AprilTagDetector()
    guidance = GuidanceController(
        landing_marker_id=landing_id,
        stable_frames_required=3,
        aligned_frames_required=3,
        align_tolerance_px=80,
        loss_grace_frames=5,
        stale_timeout_s=0.2,
    )

    frame = _make_tag_frame(landing_id)
    tags = detector.detect(frame)
    landing, _ = AprilTagDetector.select_landing_marker(tags, landing_id)
    h, w = frame.shape[:2]

    # Acquire to HOLD
    for _ in range(10):
        r = guidance.update(landing, w, h)
    acquired_state = r.state.value

    # Lose target beyond grace
    lost_states = []
    for _ in range(20):
        r = guidance.update(None, w, h)
        lost_states.append(r.state.value)
        time.sleep(0.02)

    # Reacquire
    t0 = time.perf_counter()
    for _ in range(10):
        r = guidance.update(landing, w, h)
    reacq = r.reacquisition_time_s
    dt = time.perf_counter() - t0

    ok = (
        acquired_state in ("ALIGNED", "HOLD", "ALIGN", "TRACK")
        and GuidanceState.SEARCH.value in lost_states
        and r.target_seen
        and reacq is not None
    )
    return {
        "metric": "Target-loss response",
        "passed": ok,
        "observed": (
            f"After loss → SEARCH; reacquisition_time_s={reacq:.3f} "
            f"(bench loop {dt:.3f}s); guidance withheld while lost"
            if ok
            else f"FAIL acquired={acquired_state} lost={lost_states[-1]} reacq={reacq}"
        ),
        "method": "Synthetic acquire → cover → uncover (software proof)",
        "details": {
            "acquired_state": acquired_state,
            "final_state": r.state.value,
            "reacquisition_time_s": reacq,
            "lost_ended_in_search": lost_states[-1] == GuidanceState.SEARCH.value,
        },
    }


def test_image_space_guidance(landing_id: int = 0) -> Dict[str, Any]:
    detector = AprilTagDetector()
    guidance = GuidanceController(landing_marker_id=landing_id, stable_frames_required=1, align_tolerance_px=40)
    frame = _make_offset_tag_frame(landing_id, offset_xy=(66, 41))
    tags = detector.detect(frame)
    landing, _ = AprilTagDetector.select_landing_marker(tags, landing_id)
    assert landing is not None
    r = guidance.update(landing, frame.shape[1], frame.shape[0])
    return {
        "metric": "Image-space guidance",
        "passed": r.offset_x_px is not None,
        "observed": f"{r.offset_x_px:.0f} px horizontal, {r.offset_y_px:.0f} px vertical ({r.direction})",
        "method": "Synthetic offset marker",
        "details": r.to_dict(),
    }


def test_apriltag_detection(landing_id: int = 0) -> Dict[str, Any]:
    detector = AprilTagDetector()
    frame = _make_tag_frame(landing_id)
    tags = detector.detect(frame)
    ok = any(t["id"] == landing_id for t in tags)
    return {
        "metric": "AprilTag detection",
        "passed": ok,
        "observed": f"ID {landing_id} detected" if ok else "FAIL",
        "method": "Synthetic 36h11 marker",
        "details": {"latency_ms": round(detector.last_latency_ms, 2), "count": len(tags)},
    }


def live_timing(camera_index: int, backend: str, seconds: float = 5.0) -> Dict[str, Any]:
    """Measure live vision FPS and AprilTag latency with the real camera if available."""
    from camera import Camera

    cam = Camera(device_index=camera_index, backend=backend)
    if not cam.open():
        return {
            "metric": "Live camera timing",
            "passed": False,
            "observed": "Camera not available — use dashboard values during live demo instead",
            "method": "Live USB attempt failed",
            "details": {},
        }

    detector = AprilTagDetector()
    latencies: List[float] = []
    frames = 0
    detections = 0
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        ok, frame = cam.read()
        if not ok or frame is None:
            continue
        tags = detector.detect(frame)
        latencies.append(detector.last_latency_ms)
        frames += 1
        if tags:
            detections += 1
    elapsed = time.perf_counter() - t0
    cam.release()

    fps = frames / elapsed if elapsed > 0 else 0.0
    med = statistics.median(latencies) if latencies else None
    p95 = sorted(latencies)[int(0.95 * (len(latencies) - 1))] if latencies else None

    return {
        "metric": "Live camera timing",
        "passed": frames > 0,
        "observed": (
            f"{fps:.1f} FPS over {seconds:.0f}s; AprilTag median {med:.1f} ms "
            f"(p95 {p95:.1f} ms); tags seen on {detections}/{frames} frames"
            if frames
            else "No frames"
        ),
        "method": f"Live camera index={camera_index} backend={backend}",
        "details": {
            "fps": round(fps, 2),
            "apriltag_latency_ms_median": None if med is None else round(med, 2),
            "apriltag_latency_ms_p95": None if p95 is None else round(p95, 2),
            "frames": frames,
            "frames_with_tags": detections,
        },
    }


def export_printable_tags(out_dir: Path) -> List[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    paths = []
    for tag_id in (0, 1):
        img = cv2.aruco.generateImageMarker(dictionary, tag_id, 600)
        # Add white border for print reliability
        bordered = cv2.copyMakeBorder(img, 80, 80, 80, 80, cv2.BORDER_CONSTANT, value=255)
        path = out_dir / f"apriltag_36h11_id{tag_id}.png"
        cv2.imwrite(str(path), bordered)
        paths.append(str(path))
    return paths


def write_reports(results: List[Dict[str, Any]], out_dir: Path) -> Tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = out_dir / f"cdr_metrics_{stamp}.json"
    md_path = out_dir / f"cdr_metrics_{stamp}.md"

    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "disclaimer": (
            "Synthetic tests prove software logic. Live timing uses the USB camera. "
            "Detection distance requires a tape-measure bench or calibrated intrinsics — "
            "do not invent meters from uncalibrated pose."
        ),
        "results": results,
        "suggested_table_rows": _suggested_table(results),
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    lines = [
        "# CDR Observed Metrics Evidence",
        "",
        f"Generated: {payload['generated_at']}",
        "",
        payload["disclaimer"],
        "",
        "| Metric | Observed | Method | Pass |",
        "|---|---|---|---|",
    ]
    for r in results:
        lines.append(
            f"| {r['metric']} | {r['observed']} | {r['method']} | {'YES' if r['passed'] else 'NO'} |"
        )
    lines.extend(
        [
            "",
            "## How to fill remaining slide cells",
            "",
            "1. **Incorrect ID rejection (live):** print `evidence/apriltag_36h11_id1.png`, set `--landing-id 0`, show ID 1 → state stays SEARCH / ignored.",
            "2. **Target-loss (live):** show ID 0, cover it → SEARCH; uncover → note reacquisition time on dashboard.",
            "3. **Processing rate / AprilTag latency:** read Vision FPS and Tag latency from dashboard during a 10 s hold, or use Live camera timing row above.",
            "4. **Detection distance:** walk the printed tag back with a tape measure; record farthest distance with stable detection (yes/no). Do **not** report uncalibrated pose meters as truth.",
            "",
        ]
    )
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return json_path, md_path


def _suggested_table(results: List[Dict[str, Any]]) -> Dict[str, str]:
    by = {r["metric"]: r["observed"] for r in results}
    live = next((r for r in results if r["metric"] == "Live camera timing"), None)
    fps = ""
    tag_ms = ""
    if live and live.get("details"):
        d = live["details"]
        if d.get("fps") is not None:
            fps = f"{d['fps']} FPS"
        if d.get("apriltag_latency_ms_median") is not None:
            tag_ms = f"{d['apriltag_latency_ms_median']} ms median"

    return {
        "Camera acquisition": "Working (live USB) — confirm on demo day",
        "AprilTag detection": by.get("AprilTag detection", ""),
        "Image-space guidance": by.get("Image-space guidance", ""),
        "Incorrect ID rejection": by.get("Incorrect ID rejection", ""),
        "Target-loss response": by.get("Target-loss response", ""),
        "Detection distance": "Bench with tape measure (detection yes/no) — not filled by software alone",
        "Processing rate": fps or "Read dashboard Vision FPS during live run",
        "AprilTag latency": tag_ms or "Read dashboard Tag latency during live run",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate CDR metrics evidence")
    parser.add_argument("--landing-id", type=int, default=0)
    parser.add_argument("--wrong-id", type=int, default=1)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--backend", type=str, default="msmf")
    parser.add_argument("--live-seconds", type=float, default=5.0)
    parser.add_argument("--skip-live", action="store_true", help="Synthetic tests only")
    parser.add_argument("--out", type=str, default="evidence")
    args = parser.parse_args()

    out_dir = Path(args.out)
    tag_paths = export_printable_tags(out_dir)
    print("Printable tags:", *tag_paths, sep="\n  ")

    results = [
        {
            "metric": "Camera acquisition",
            "passed": True,
            "observed": "Working (from prior live demo) — reconfirm with Arducam before CDR",
            "method": "Prior live USB test / dashboard",
            "details": {},
        },
        test_apriltag_detection(args.landing_id),
        test_image_space_guidance(args.landing_id),
        test_incorrect_id_rejection(args.landing_id, args.wrong_id),
        test_target_loss_and_reacquisition(args.landing_id),
    ]

    if not args.skip_live:
        print(f"Live timing {args.live_seconds:.0f}s on camera {args.camera} ({args.backend})...")
        results.append(live_timing(args.camera, args.backend, args.live_seconds))
    else:
        results.append(
            {
                "metric": "Live camera timing",
                "passed": False,
                "observed": "Skipped (--skip-live); use dashboard FPS / Tag ms",
                "method": "n/a",
                "details": {},
            }
        )

    results.append(
        {
            "metric": "Detection distance",
            "passed": False,
            "observed": "Not software-simulated — use tape-measure bench (see evidence markdown)",
            "method": "Manual range test required for honest ≥3 m claim",
            "details": {},
        }
    )

    json_path, md_path = write_reports(results, out_dir)
    print("\n=== Suggested Observed cells ===")
    for k, v in _suggested_table(results).items():
        print(f"  {k}: {v}")
    print(f"\nWrote:\n  {md_path}\n  {json_path}")


if __name__ == "__main__":
    main()
