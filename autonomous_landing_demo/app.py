"""
OATS VECTAR — Autonomous Landing Demo (CDR proof of concept)

Laptop-ready vision demo: USB camera, YOLO (context), AprilTag 36h11 guidance.
Does NOT connect to MAVLink/NATS or send flight commands.
Visual ALIGNED/HOLD is NOT a successful autonomous landing.
"""

from __future__ import annotations

import argparse
import json
import threading
import time
from typing import Any, Dict, Generator, List, Optional

import cv2
from flask import Flask, Response, jsonify, render_template, request

from apriltag_detector import AprilTagDetector
from camera import Camera, list_camera_indexes
from config import DemoConfig
from detector import COCO_NOTE, Detector
from gps_sim import SimulatedGPS
from guidance import GuidanceController, draw_guidance_overlay
from metrics_logger import MetricsLogger
from pose_est import PoseEstimator

app = Flask(__name__)

cfg = DemoConfig()
camera: Optional[Camera] = None
detector: Optional[Detector] = None
apriltag: Optional[AprilTagDetector] = None
guidance: Optional[GuidanceController] = None
pose_estimator: Optional[PoseEstimator] = None
gps = SimulatedGPS()
logger: Optional[MetricsLogger] = None

_state_lock = threading.Lock()
_shared: Dict[str, Any] = {
    "yolo_detections": [],
    "tag_detections": [],
    "guidance": None,
    "pose": None,
    "fps": 0.0,
    "yolo_latency_ms": 0.0,
    "apriltag_latency_ms": 0.0,
    "marker_ids": [],
    "landing_seen": False,
}

_vision_thread: Optional[threading.Thread] = None
_vision_running = False
_yolo_thread: Optional[threading.Thread] = None
_yolo_running = False
_log_thread: Optional[threading.Thread] = None
_log_running = False


def _vision_loop() -> None:
    """AprilTag + guidance on every fresh frame (primary landing path)."""
    global _shared
    frame_count = 0
    t_window = time.time()

    while _vision_running:
        if camera is None or apriltag is None or guidance is None:
            time.sleep(0.05)
            continue

        ok, frame = camera.read()
        if not ok or frame is None:
            time.sleep(0.02)
            continue

        h, w = frame.shape[:2]
        tags = apriltag.detect(frame)
        landing, ids = AprilTagDetector.select_landing_marker(tags, cfg.landing_marker_id)
        result = guidance.update(landing, w, h)
        pose = pose_estimator.estimate(landing) if pose_estimator else None

        frame_count += 1
        now = time.time()
        if now - t_window >= 1.0:
            fps = frame_count / (now - t_window)
            frame_count = 0
            t_window = now
        else:
            fps = _shared.get("fps", 0.0)

        with _state_lock:
            _shared["tag_detections"] = tags
            _shared["guidance"] = result.to_dict()
            _shared["pose"] = pose
            _shared["fps"] = round(fps, 1)
            _shared["apriltag_latency_ms"] = round(apriltag.last_latency_ms, 2)
            _shared["marker_ids"] = ids
            _shared["landing_seen"] = landing is not None
            if detector is not None:
                _shared["yolo_latency_ms"] = round(detector.last_latency_ms, 1)

        time.sleep(0.001)


def _yolo_loop() -> None:
    while _yolo_running:
        if camera is None or detector is None or not detector.enabled or not detector.ready:
            with _state_lock:
                _shared["yolo_detections"] = []
            time.sleep(0.05)
            continue
        ok, frame = camera.read()
        if not ok or frame is None:
            time.sleep(0.05)
            continue
        dets = detector.detect(frame)
        with _state_lock:
            _shared["yolo_detections"] = dets
            _shared["yolo_latency_ms"] = round(detector.last_latency_ms, 1)


def _log_loop() -> None:
    while _log_running:
        if logger is None:
            time.sleep(0.2)
            continue
        with _state_lock:
            snap = dict(_shared)
        g = snap.get("guidance") or {}
        pose = snap.get("pose") or {}
        logger.log(
            {
                "timestamp_iso": MetricsLogger.now_iso(),
                "unix_time": f"{time.time():.3f}",
                "guidance_state": g.get("state", ""),
                "marker_ids": json.dumps(snap.get("marker_ids", [])),
                "landing_id_seen": snap.get("landing_seen", False),
                "offset_x_px": g.get("offset_x_px", ""),
                "offset_y_px": g.get("offset_y_px", ""),
                "abs_offset_px": g.get("abs_offset_px", ""),
                "direction": g.get("direction", ""),
                "in_tolerance": g.get("in_tolerance", ""),
                "fps": snap.get("fps", ""),
                "yolo_latency_ms": snap.get("yolo_latency_ms", ""),
                "apriltag_latency_ms": snap.get("apriltag_latency_ms", ""),
                "reacquisition_time_s": g.get("reacquisition_time_s", ""),
                "pose_distance_m": pose.get("distance_m", "") if pose else "",
                "pose_calibrated": bool(pose.get("calibrated")) if pose else False,
                "camera_connected": bool(camera.connected) if camera else False,
                "note": g.get("note", ""),
            }
        )
        time.sleep(0.2)


def start_workers() -> None:
    global _vision_thread, _vision_running, _yolo_thread, _yolo_running, _log_thread, _log_running
    _vision_running = True
    _vision_thread = threading.Thread(target=_vision_loop, name="vision", daemon=True)
    _vision_thread.start()

    _yolo_running = True
    _yolo_thread = threading.Thread(target=_yolo_loop, name="yolo", daemon=True)
    _yolo_thread.start()

    _log_running = True
    _log_thread = threading.Thread(target=_log_loop, name="csv-log", daemon=True)
    _log_thread.start()


def stop_workers() -> None:
    global _vision_running, _yolo_running, _log_running
    _vision_running = False
    _yolo_running = False
    _log_running = False
    for th in (_vision_thread, _yolo_thread, _log_thread):
        if th is not None:
            th.join(timeout=1.0)
    if logger is not None:
        logger.close()


def _snapshot_guidance_obj():
    from guidance import GuidanceResult, GuidanceState

    with _state_lock:
        g = _shared.get("guidance")
    if not g:
        return GuidanceResult(
            state=GuidanceState.SEARCH,
            offset_x_px=None,
            offset_y_px=None,
            abs_offset_px=None,
            direction="SEARCHING",
            in_tolerance=False,
            target_seen=False,
            stable_count=0,
            aligned_count=0,
            loss_count=0,
            reacquisition_time_s=None,
            note="",
        )
    return GuidanceResult(
        state=GuidanceState(g["state"]),
        offset_x_px=g.get("offset_x_px"),
        offset_y_px=g.get("offset_y_px"),
        abs_offset_px=g.get("abs_offset_px"),
        direction=g.get("direction", ""),
        in_tolerance=bool(g.get("in_tolerance")),
        target_seen=bool(g.get("target_seen")),
        stable_count=int(g.get("stable_count", 0)),
        aligned_count=int(g.get("aligned_count", 0)),
        loss_count=int(g.get("loss_count", 0)),
        reacquisition_time_s=g.get("reacquisition_time_s"),
        note=g.get("note", ""),
    )


def generate_frames() -> Generator[bytes, None, None]:
    placeholder = None
    while True:
        if camera is None:
            time.sleep(0.05)
            continue

        ok, frame = camera.read()
        if not ok or frame is None:
            if placeholder is None:
                placeholder = _make_placeholder()
            frame = placeholder.copy()
            tags: List[Dict[str, Any]] = []
            yolo: List[Dict[str, Any]] = []
            g = _snapshot_guidance_obj()
        else:
            with _state_lock:
                tags = list(_shared.get("tag_detections") or [])
                yolo = list(_shared.get("yolo_detections") or [])
            g = _snapshot_guidance_obj()
            if detector and yolo:
                Detector.draw(frame, yolo)
            if apriltag:
                AprilTagDetector.draw(frame, tags, cfg.landing_marker_id)
            draw_guidance_overlay(frame, g, cfg.align_tolerance_px)

        # Metrics strip
        with _state_lock:
            fps = _shared.get("fps", 0.0)
            yolo_ms = _shared.get("yolo_latency_ms", 0.0)
            tag_ms = _shared.get("apriltag_latency_ms", 0.0)
        cv2.putText(
            frame,
            f"FPS:{fps:.1f}  YOLO:{yolo_ms:.0f}ms  Tag:{tag_ms:.1f}ms  landID:{cfg.landing_marker_id}",
            (10, frame.shape[0] - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (180, 255, 180),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            "SIMULATED GPS — not live hardware",
            (10, 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 200, 255),
            1,
            cv2.LINE_AA,
        )

        ok_enc, jpeg = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
        if not ok_enc:
            time.sleep(0.01)
            continue
        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n" + jpeg.tobytes() + b"\r\n"
        )
        time.sleep(0.03)


def _make_placeholder():
    import numpy as np

    img = np.zeros((480, 640, 3), dtype=np.uint8)
    cv2.putText(
        img,
        "Camera not connected",
        (140, 240),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (200, 200, 200),
        2,
        cv2.LINE_AA,
    )
    return img


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/video_feed")
def video_feed():
    return Response(
        generate_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
        headers={
            "Cache-Control": "no-cache, no-store, must-revalidate",
            "Pragma": "no-cache",
        },
    )


@app.route("/api/status")
def api_status():
    with _state_lock:
        snap = {
            "fps": _shared.get("fps", 0.0),
            "yolo_detections": _shared.get("yolo_detections", []),
            "tag_detections": [
                {"id": d.get("id"), "center": d.get("center")}
                for d in (_shared.get("tag_detections") or [])
            ],
            "guidance": _shared.get("guidance"),
            "pose": _shared.get("pose"),
            "yolo_latency_ms": _shared.get("yolo_latency_ms", 0.0),
            "apriltag_latency_ms": _shared.get("apriltag_latency_ms", 0.0),
            "marker_ids": _shared.get("marker_ids", []),
            "landing_seen": _shared.get("landing_seen", False),
        }

    return jsonify(
        {
            "fps": snap["fps"],
            "detection_count": len(snap["yolo_detections"]),
            "yolo": detector.info_dict() if detector else {"ready": False},
            "apriltag": {
                "ready": bool(apriltag.ready) if apriltag else False,
                "error": apriltag.last_error if apriltag else "not initialized",
                "family": "36h11",
                "latency_ms": snap["apriltag_latency_ms"],
                "markers": snap["tag_detections"],
                "marker_ids": snap["marker_ids"],
                "landing_marker_id": cfg.landing_marker_id,
                "landing_seen": snap["landing_seen"],
            },
            "guidance": snap["guidance"],
            "pose": snap["pose"],
            "pose_status": pose_estimator.status_dict() if pose_estimator else {},
            "camera": {
                "connected": bool(camera.connected) if camera else False,
                "device_index": camera.device_index if camera else None,
                "monochrome": bool(camera.is_monochrome) if camera else False,
                "backend": camera.backend_name if camera else None,
                "width": camera.actual_width if camera else cfg.width,
                "height": camera.actual_height if camera else cfg.height,
            },
            "performance": {
                "fps": snap["fps"],
                "yolo_latency_ms": snap["yolo_latency_ms"],
                "apriltag_latency_ms": snap["apriltag_latency_ms"],
                "reacquisition_time_s": (snap["guidance"] or {}).get("reacquisition_time_s"),
            },
            "gps": gps.read(),
            "safety": {
                "flight_commands": False,
                "mavlink_connection": False,
                "autonomous_landing_claimed": False,
                "message": (
                    "Visual ALIGNED/HOLD is alignment readiness only — "
                    "not a successful autonomous landing."
                ),
            },
            "config": {
                "landing_marker_id": cfg.landing_marker_id,
                "align_tolerance_px": cfg.align_tolerance_px,
                "stable_frames_required": cfg.stable_frames_required,
                "aligned_frames_required": cfg.aligned_frames_required,
            },
            "yolo_note": COCO_NOTE,
            "log_path": str(logger.path) if logger and logger.path else None,
        }
    )


@app.route("/api/yolo", methods=["POST"])
def api_yolo():
    if detector is None:
        return jsonify({"ok": False, "error": "Detector not initialized"}), 500
    data = request.get_json(silent=True) or {}
    if "enabled" not in data:
        return jsonify({"ok": False, "error": "Missing 'enabled' boolean"}), 400
    detector.set_enabled(bool(data["enabled"]))
    if not detector.enabled:
        with _state_lock:
            _shared["yolo_detections"] = []
    return jsonify({"ok": True, "enabled": detector.enabled})


def parse_args() -> DemoConfig:
    p = argparse.ArgumentParser(description="OATS CDR autonomous landing vision demo")
    p.add_argument("--camera", type=int, default=0, help="Camera index")
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--height", type=int, default=480)
    p.add_argument(
        "--backend",
        type=str,
        default="auto",
        choices=["auto", "msmf", "dshow", "v4l2", "any"],
        help="OpenCV capture backend (Windows: try msmf or dshow for Arducam)",
    )
    p.add_argument("--list-cameras", action="store_true", help="Probe indexes and exit")
    p.add_argument("--host", type=str, default="127.0.0.1")
    p.add_argument("--port", type=int, default=5000)
    p.add_argument("--no-yolo", action="store_true")
    p.add_argument("--landing-id", type=int, default=0, help="Designated AprilTag 36h11 ID")
    p.add_argument("--tolerance", type=float, default=40.0, help="Alignment tolerance (px)")
    p.add_argument("--marker-size", type=float, default=0.162, help="Marker side length (m)")
    p.add_argument("--calibration", type=str, default=None, help="Optional calibration JSON")
    p.add_argument("--no-log", action="store_true", help="Disable CSV logging")
    p.add_argument("--log-dir", type=str, default="logs")
    args = p.parse_args()

    if args.list_cameras:
        print("Probing cameras...")
        for item in list_camera_indexes():
            print(item)
        raise SystemExit(0)

    return DemoConfig(
        camera_index=args.camera,
        width=args.width,
        height=args.height,
        backend=args.backend,
        host=args.host,
        port=args.port,
        no_yolo=args.no_yolo,
        landing_marker_id=args.landing_id,
        align_tolerance_px=args.tolerance,
        marker_size_m=args.marker_size,
        calibration_path=args.calibration,
        log_csv=not args.no_log,
        log_dir=args.log_dir,
    )


def main() -> None:
    global cfg, camera, detector, apriltag, guidance, pose_estimator, logger

    cfg = parse_args()

    camera = Camera(
        device_index=cfg.camera_index,
        width=cfg.width,
        height=cfg.height,
        backend=cfg.backend,
    )
    if not camera.open():
        print(f"WARNING: Could not open camera index {cfg.camera_index}.")
        print("Tip: python app.py --list-cameras")
        print("Tip: disable laptop FHD/IR cams, then --camera 0 --backend msmf|dshow")

    apriltag = AprilTagDetector()
    if apriltag.ready:
        print("AprilTag 36h11 detector ready")
    else:
        print(f"WARNING: AprilTag init failed: {apriltag.last_error}")

    guidance = GuidanceController(
        landing_marker_id=cfg.landing_marker_id,
        align_tolerance_px=cfg.align_tolerance_px,
        stable_frames_required=cfg.stable_frames_required,
        aligned_frames_required=cfg.aligned_frames_required,
        loss_grace_frames=cfg.loss_grace_frames,
        stale_timeout_s=cfg.stale_timeout_s,
    )
    print(f"Landing marker ID: {cfg.landing_marker_id} | tolerance: {cfg.align_tolerance_px} px")

    pose_estimator = PoseEstimator(cfg.calibration_path, cfg.marker_size_m)
    print(f"Pose: {pose_estimator.label}")

    detector = Detector()
    if detector.load():
        print("YOLO yolov8n loaded (CPU)")
        print(COCO_NOTE)
    else:
        print(f"WARNING: YOLO failed: {detector.last_error}")
    if cfg.no_yolo:
        detector.set_enabled(False)
        print("YOLO disabled (--no-yolo)")

    logger = MetricsLogger(enabled=cfg.log_csv, log_dir=cfg.log_dir)
    if logger.path:
        print(f"CSV log: {logger.path}")

    start_workers()

    print(f"GPS source: {SimulatedGPS.SOURCE_LABEL}")
    print("Safety: no MAVLink, no flight commands, ALIGNED != landing success")
    print(f"Dashboard: http://{cfg.host}:{cfg.port}/")
    if cfg.host == "127.0.0.1":
        print("LAN tip: --host 0.0.0.0")

    try:
        app.run(host=cfg.host, port=cfg.port, threaded=True, use_reloader=False)
    finally:
        stop_workers()
        if camera is not None:
            camera.release()


if __name__ == "__main__":
    main()
