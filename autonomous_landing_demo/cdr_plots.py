"""
CDR performance simulation + presentation graphs.

Generates engineering-proof figures under evidence/plots/:
  1) Guidance state timeline (approach → align → loss → reacquire)
  2) Alignment error convergence (px)
  3) AprilTag latency distribution
  4) Processing rate (FPS) over a simulated run
  5) Reacquisition time across repeated loss trials
  6) Detection success vs synthetic range proxy (marker scale ≠ calibrated meters)

All synthetic plots are clearly labeled as simulation / software verification.
Optional --live adds a measured latency/FPS panel from the USB camera.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from apriltag_detector import AprilTagDetector
from guidance import GuidanceController, GuidanceState


def _tag_on_canvas(
    tag_id: int,
    canvas: Tuple[int, int] = (640, 480),
    tag_px: int = 160,
    center_offset: Tuple[int, int] = (0, 0),
) -> np.ndarray:
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    marker = cv2.aruco.generateImageMarker(dictionary, int(tag_id), int(tag_px))
    w, h = canvas
    frame = np.full((h, w), 255, dtype=np.uint8)
    cx = w // 2 + center_offset[0] - tag_px // 2
    cy = h // 2 + center_offset[1] - tag_px // 2
    cx = int(max(0, min(w - tag_px, cx)))
    cy = int(max(0, min(h - tag_px, cy)))
    frame[cy : cy + tag_px, cx : cx + tag_px] = marker
    return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)


def simulate_approach_mission(landing_id: int = 0) -> Dict[str, Any]:
    """Simulate moving from offset → center, brief loss, then reacquire."""
    detector = AprilTagDetector()
    guidance = GuidanceController(
        landing_marker_id=landing_id,
        align_tolerance_px=40,
        stable_frames_required=4,
        aligned_frames_required=6,
        loss_grace_frames=4,
        stale_timeout_s=0.15,
    )

    # Pixel offsets shrink toward center (like closing alignment error)
    offsets = [(int(180 - i * 12), int(120 - i * 8)) for i in range(16)]
    offsets += [(0, 0)] * 12  # hold centered
    # loss window
    loss_frames = 14
    # reacquire centered
    reacq_frames = 16

    records = []
    t = 0.0
    dt = 1.0 / 20.0  # assume 20 Hz vision loop for the sim clock

    for ox, oy in offsets:
        frame = _tag_on_canvas(landing_id, tag_px=140, center_offset=(ox, oy))
        t0 = time.perf_counter()
        tags = detector.detect(frame)
        tag_ms = (time.perf_counter() - t0) * 1000.0
        landing, ids = AprilTagDetector.select_landing_marker(tags, landing_id)
        g = guidance.update(landing, 640, 480, now=t)
        records.append(
            {
                "t": round(t, 3),
                "phase": "approach",
                "state": g.state.value,
                "dx": g.offset_x_px,
                "dy": g.offset_y_px,
                "tag_ms": round(tag_ms, 3),
                "seen": g.target_seen,
                "ids": ids,
            }
        )
        t += dt

    for _ in range(loss_frames):
        g = guidance.update(None, 640, 480, now=t)
        records.append(
            {
                "t": round(t, 3),
                "phase": "loss",
                "state": g.state.value,
                "dx": None,
                "dy": None,
                "tag_ms": None,
                "seen": False,
                "ids": [],
            }
        )
        t += dt

    for _ in range(reacq_frames):
        frame = _tag_on_canvas(landing_id, tag_px=140, center_offset=(0, 0))
        t0 = time.perf_counter()
        tags = detector.detect(frame)
        tag_ms = (time.perf_counter() - t0) * 1000.0
        landing, ids = AprilTagDetector.select_landing_marker(tags, landing_id)
        g = guidance.update(landing, 640, 480, now=t)
        records.append(
            {
                "t": round(t, 3),
                "phase": "reacquire",
                "state": g.state.value,
                "dx": g.offset_x_px,
                "dy": g.offset_y_px,
                "tag_ms": round(tag_ms, 3),
                "seen": g.target_seen,
                "ids": ids,
                "reacq_s": g.reacquisition_time_s,
            }
        )
        t += dt

    return {"records": records, "dt": dt}


def simulate_reacquisition_trials(landing_id: int = 0, trials: int = 25) -> List[float]:
    times: List[float] = []
    for _ in range(trials):
        guidance = GuidanceController(
            landing_marker_id=landing_id,
            stable_frames_required=3,
            aligned_frames_required=3,
            align_tolerance_px=50,
            loss_grace_frames=3,
            stale_timeout_s=0.1,
        )
        detector = AprilTagDetector()
        frame = _tag_on_canvas(landing_id, tag_px=150)
        tags = detector.detect(frame)
        landing, _ = AprilTagDetector.select_landing_marker(tags, landing_id)
        now = 0.0
        for _ in range(10):
            guidance.update(landing, 640, 480, now=now)
            now += 0.05
        for _ in range(12):
            guidance.update(None, 640, 480, now=now)
            now += 0.05
        for _ in range(10):
            r = guidance.update(landing, 640, 480, now=now)
            now += 0.05
        if r.reacquisition_time_s is not None:
            times.append(float(r.reacquisition_time_s))
    return times


def simulate_range_proxy(landing_id: int = 0) -> Dict[str, Any]:
    """
    Detection success vs marker size as a *range proxy*.

    Smaller tag ≈ farther away. This is NOT calibrated meters.
    """
    detector = AprilTagDetector()
    # Approximate: tag_px ~ k / distance_proxy. Map sizes to nominal meters for axis labeling only.
    # Using a simple proportional model for slide communication, clearly marked SIMULATED PROXY.
    sizes = [200, 160, 120, 90, 70, 55, 45, 35, 28, 22, 18, 14]
    rows = []
    for tag_px in sizes:
        successes = 0
        latencies = []
        for trial in range(8):
            # slight jitter so it's not a single perfect crop
            jitter = (int(np.random.randint(-8, 9)), int(np.random.randint(-8, 9)))
            frame = _tag_on_canvas(landing_id, tag_px=tag_px, center_offset=jitter)
            t0 = time.perf_counter()
            tags = detector.detect(frame)
            latencies.append((time.perf_counter() - t0) * 1000.0)
            landing, _ = AprilTagDetector.select_landing_marker(tags, landing_id)
            if landing is not None:
                successes += 1
        # Proxy distance: 3m design reference ~ tag_px 40 (tunable for demo narrative)
        distance_proxy_m = round(3.0 * (40.0 / tag_px), 2)
        rows.append(
            {
                "tag_px": tag_px,
                "distance_proxy_m": distance_proxy_m,
                "success_rate": successes / 8.0,
                "latency_ms_mean": statistics.mean(latencies),
            }
        )
    return {
        "rows": rows,
        "note": (
            "SIMULATED RANGE PROXY — marker pixel size scaled as stand-in for distance. "
            "Not a calibrated physical measurement. Use tape-measure bench for real ≥3 m claims."
        ),
    }


def wrong_id_sweep(landing_id: int = 0, wrong_id: int = 1) -> Dict[str, Any]:
    detector = AprilTagDetector()
    guidance = GuidanceController(landing_marker_id=landing_id, stable_frames_required=2)
    outcomes = {"correct_guided": 0, "wrong_ignored": 0, "trials": 20}
    for i in range(10):
        frame = _tag_on_canvas(landing_id, center_offset=(i * 3, -i * 2))
        tags = detector.detect(frame)
        landing, _ = AprilTagDetector.select_landing_marker(tags, landing_id)
        r = guidance.update(landing, 640, 480)
        if r.target_seen:
            outcomes["correct_guided"] += 1
    guidance.reset()
    for i in range(10):
        frame = _tag_on_canvas(wrong_id, center_offset=(i * 3, -i * 2))
        tags = detector.detect(frame)
        landing, ids = AprilTagDetector.select_landing_marker(tags, landing_id)
        r = guidance.update(landing, 640, 480)
        if wrong_id in ids and not r.target_seen and r.state == GuidanceState.SEARCH:
            outcomes["wrong_ignored"] += 1
    return outcomes


def optional_live_sample(camera: int, backend: str, seconds: float) -> Optional[Dict[str, Any]]:
    try:
        from camera import Camera
    except Exception:
        return None

    cam = Camera(device_index=camera, backend=backend)
    if not cam.open():
        return None

    detector = AprilTagDetector()
    latencies: List[float] = []
    stamps: List[float] = []
    t0 = time.perf_counter()
    frames = 0
    while time.perf_counter() - t0 < seconds:
        ok, frame = cam.read()
        if not ok or frame is None:
            continue
        ts = time.perf_counter()
        detector.detect(frame)
        latencies.append(detector.last_latency_ms)
        stamps.append(ts - t0)
        frames += 1
    elapsed = time.perf_counter() - t0
    cam.release()
    if frames == 0:
        return None
    return {
        "fps": frames / elapsed,
        "latencies_ms": latencies,
        "stamps_s": stamps,
        "frames": frames,
    }


def _style():
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.grid": True,
            "grid.alpha": 0.25,
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.labelsize": 10,
        }
    )


def make_plots(
    mission: Dict[str, Any],
    reacq_times: List[float],
    range_proxy: Dict[str, Any],
    id_outcomes: Dict[str, Any],
    live: Optional[Dict[str, Any]],
    out_dir: Path,
) -> List[Path]:
    _style()
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: List[Path] = []
    records = mission["records"]
    t = [r["t"] for r in records]
    state_order = ["SEARCH", "TRACK", "ALIGN", "ALIGNED", "HOLD"]
    state_y = [state_order.index(r["state"]) if r["state"] in state_order else -1 for r in records]
    dx = [r["dx"] if r["dx"] is not None else np.nan for r in records]
    dy = [r["dy"] if r["dy"] is not None else np.nan for r in records]
    tag_ms = [r["tag_ms"] for r in records if r["tag_ms"] is not None]

    # 1) State timeline
    fig, ax = plt.subplots(figsize=(9, 3.8))
    ax.step(t, state_y, where="post", color="#1f6f5b", linewidth=2)
    ax.set_yticks(range(len(state_order)))
    ax.set_yticklabels(state_order)
    ax.set_xlabel("Simulated time (s)")
    ax.set_title("Guidance State Timeline (SIMULATED approach → loss → reacquire)")
    for phase, color in (("approach", "#d9f2e8"), ("loss", "#f8d7da"), ("reacquire", "#d6eaf8")):
        times = [r["t"] for r in records if r["phase"] == phase]
        if times:
            ax.axvspan(min(times), max(times), color=color, alpha=0.45, label=phase)
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    p = out_dir / "01_guidance_state_timeline.png"
    fig.savefig(p, dpi=160)
    plt.close(fig)
    paths.append(p)

    # 2) Alignment error
    fig, ax = plt.subplots(figsize=(9, 3.8))
    ax.plot(t, dx, label="offset X (px)", color="#c0392b", linewidth=2)
    ax.plot(t, dy, label="offset Y (px)", color="#2980b9", linewidth=2)
    ax.axhline(40, color="gray", linestyle="--", linewidth=1, label="±tolerance (40 px)")
    ax.axhline(-40, color="gray", linestyle="--", linewidth=1)
    ax.set_xlabel("Simulated time (s)")
    ax.set_ylabel("Alignment error (pixels)")
    ax.set_title("Image-Space Alignment Error Convergence (SIMULATED)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    p = out_dir / "02_alignment_error.png"
    fig.savefig(p, dpi=160)
    plt.close(fig)
    paths.append(p)

    # 3) Latency histogram
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    if tag_ms:
        ax.hist(tag_ms, bins=12, color="#5d6d7e", edgecolor="white")
        ax.axvline(statistics.median(tag_ms), color="#e67e22", linewidth=2, label=f"median {statistics.median(tag_ms):.1f} ms")
        ax.legend(fontsize=8)
    ax.set_xlabel("AprilTag processing latency (ms)")
    ax.set_ylabel("Count")
    ax.set_title("AprilTag Latency Distribution (SIMULATED frames)")
    fig.tight_layout()
    p = out_dir / "03_apriltag_latency_hist.png"
    fig.savefig(p, dpi=160)
    plt.close(fig)
    paths.append(p)

    # 4) FPS proxy from fixed sim dt + measured detect cost
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    if tag_ms:
        inst_fps = [1000.0 / max(ms, 0.1) for ms in tag_ms]
        ax.plot(inst_fps, color="#1f6f5b", linewidth=1.5)
        ax.axhline(10, color="#c0392b", linestyle="--", label="10 Hz design target")
        ax.axhline(statistics.mean(inst_fps), color="#e67e22", linestyle=":", label=f"mean {statistics.mean(inst_fps):.1f} Hz")
        ax.legend(fontsize=8)
    ax.set_xlabel("Detection sample index")
    ax.set_ylabel("Instantaneous rate from tag latency (Hz)")
    ax.set_title("Processing Rate Proxy from AprilTag Latency (SIMULATED)")
    fig.tight_layout()
    p = out_dir / "04_processing_rate_proxy.png"
    fig.savefig(p, dpi=160)
    plt.close(fig)
    paths.append(p)

    # 5) Reacquisition trials
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    if reacq_times:
        ax.hist(reacq_times, bins=10, color="#5dade2", edgecolor="white")
        ax.axvline(statistics.mean(reacq_times), color="#c0392b", linewidth=2, label=f"mean {statistics.mean(reacq_times):.3f} s")
        ax.legend(fontsize=8)
    ax.set_xlabel("Reacquisition time (s)")
    ax.set_ylabel("Trials")
    ax.set_title(f"Target Reacquisition Time ({len(reacq_times)} SIMULATED loss trials)")
    fig.tight_layout()
    p = out_dir / "05_reacquisition_times.png"
    fig.savefig(p, dpi=160)
    plt.close(fig)
    paths.append(p)

    # 6) Range proxy
    fig, ax = plt.subplots(figsize=(8, 4))
    xs = [r["distance_proxy_m"] for r in range_proxy["rows"]]
    ys = [r["success_rate"] * 100 for r in range_proxy["rows"]]
    ax.plot(xs, ys, marker="o", color="#1f6f5b", linewidth=2)
    ax.axvline(3.0, color="#c0392b", linestyle="--", label="3 m design target (proxy axis)")
    ax.set_xlabel("Simulated range proxy (m) — NOT calibrated")
    ax.set_ylabel("Detection success (%)")
    ax.set_ylim(-5, 105)
    ax.set_title("Detection Success vs Range Proxy (SIMULATED — scale≠real meters)")
    ax.legend(fontsize=8)
    fig.text(0.01, 0.01, range_proxy["note"], fontsize=7, color="#666666", wrap=True)
    fig.tight_layout()
    p = out_dir / "06_detection_vs_range_proxy.png"
    fig.savefig(p, dpi=160)
    plt.close(fig)
    paths.append(p)

    # 7) Wrong-ID bar chart
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    labels = ["Correct ID\nguided", "Wrong ID\nignored"]
    vals = [id_outcomes["correct_guided"], id_outcomes["wrong_ignored"]]
    ax.bar(labels, vals, color=["#1f6f5b", "#5d6d7e"])
    ax.set_ylabel("Trials (max 10 each)")
    ax.set_title("Incorrect ID Rejection (SIMULATED)")
    ax.set_ylim(0, 11)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.2, str(v), ha="center")
    fig.tight_layout()
    p = out_dir / "07_incorrect_id_rejection.png"
    fig.savefig(p, dpi=160)
    plt.close(fig)
    paths.append(p)

    # 8) Combined slide figure
    fig = plt.figure(figsize=(11, 8.5))
    fig.suptitle("OATS Landing Vision — Simulated Engineering Performance (CDR)", fontsize=14, fontweight="bold")
    gs = fig.add_gridspec(2, 2, hspace=0.35, wspace=0.28)

    ax1 = fig.add_subplot(gs[0, 0])
    ax1.step(t, state_y, where="post", color="#1f6f5b")
    ax1.set_yticks(range(len(state_order)))
    ax1.set_yticklabels(state_order, fontsize=8)
    ax1.set_title("State timeline")
    ax1.set_xlabel("Time (s)")

    ax2 = fig.add_subplot(gs[0, 1])
    ax2.plot(t, dx, label="dx", color="#c0392b")
    ax2.plot(t, dy, label="dy", color="#2980b9")
    ax2.axhline(40, color="gray", linestyle="--", linewidth=0.8)
    ax2.axhline(-40, color="gray", linestyle="--", linewidth=0.8)
    ax2.set_title("Alignment error (px)")
    ax2.legend(fontsize=7)

    ax3 = fig.add_subplot(gs[1, 0])
    if reacq_times:
        ax3.hist(reacq_times, bins=8, color="#5dade2", edgecolor="white")
        ax3.axvline(statistics.mean(reacq_times), color="#c0392b", linewidth=1.5)
    ax3.set_title("Reacquisition time (s)")

    ax4 = fig.add_subplot(gs[1, 1])
    ax4.plot(xs, ys, marker="o", color="#1f6f5b")
    ax4.axvline(3.0, color="#c0392b", linestyle="--")
    ax4.set_title("Detect % vs range proxy (sim)")
    ax4.set_xlabel("Proxy meters (not calibrated)")
    ax4.set_ylabel("Success %")

    fig.text(
        0.5,
        0.01,
        "SIMULATION / SOFTWARE VERIFICATION — not flight-test data. Distance axis is a marker-scale proxy.",
        ha="center",
        fontsize=8,
        color="#666666",
    )
    p = out_dir / "00_cdr_summary_slide.png"
    fig.savefig(p, dpi=170)
    plt.close(fig)
    paths.append(p)

    # Optional live overlay plot
    if live:
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
        axes[0].plot(live["stamps_s"], live["latencies_ms"], color="#5d6d7e", linewidth=1)
        axes[0].axhline(statistics.median(live["latencies_ms"]), color="#e67e22", label="median")
        axes[0].set_title(f"LIVE AprilTag latency (USB) — {live['fps']:.1f} FPS")
        axes[0].set_xlabel("Time (s)")
        axes[0].set_ylabel("ms")
        axes[0].legend(fontsize=8)
        axes[1].hist(live["latencies_ms"], bins=12, color="#1f6f5b", edgecolor="white")
        axes[1].set_title("LIVE latency histogram")
        axes[1].set_xlabel("ms")
        fig.suptitle("Measured on local USB camera (not LattePanda)", fontsize=11)
        fig.tight_layout()
        p = out_dir / "08_live_camera_timing.png"
        fig.savefig(p, dpi=160)
        plt.close(fig)
        paths.append(p)

    return paths


def export_csv(mission: Dict[str, Any], out_dir: Path) -> Path:
    path = out_dir / "simulated_mission_timeseries.csv"
    fields = ["t", "phase", "state", "dx", "dy", "tag_ms", "seen"]
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in mission["records"]:
            writer.writerow(row)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate CDR performance simulation graphs")
    parser.add_argument("--landing-id", type=int, default=0)
    parser.add_argument("--out", type=str, default="evidence/plots")
    parser.add_argument("--live", action="store_true", help="Also sample USB camera timing")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--backend", type=str, default="msmf")
    parser.add_argument("--live-seconds", type=float, default=5.0)
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Running approach/loss/reacquire simulation...")
    mission = simulate_approach_mission(args.landing_id)
    print("Running reacquisition trials...")
    reacq = simulate_reacquisition_trials(args.landing_id, trials=25)
    print("Running range-proxy sweep...")
    range_proxy = simulate_range_proxy(args.landing_id)
    print("Running incorrect-ID sweep...")
    id_outcomes = wrong_id_sweep(args.landing_id)

    live = None
    if args.live:
        print("Sampling live camera...")
        live = optional_live_sample(args.camera, args.backend, args.live_seconds)
        if live is None:
            print("Live sample unavailable (camera not open). Continuing with simulation plots only.")

    paths = make_plots(mission, reacq, range_proxy, id_outcomes, live, out_dir)
    csv_path = export_csv(mission, out_dir)

    summary = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "disclaimer": "Plots are simulation/software verification unless marked LIVE.",
        "reacquisition_mean_s": round(statistics.mean(reacq), 3) if reacq else None,
        "reacquisition_std_s": round(statistics.pstdev(reacq), 3) if reacq else None,
        "tag_latency_median_ms": round(
            statistics.median([r["tag_ms"] for r in mission["records"] if r["tag_ms"] is not None]), 2
        ),
        "incorrect_id_ignored_trials": id_outcomes["wrong_ignored"],
        "correct_id_guided_trials": id_outcomes["correct_guided"],
        "live_fps": None if live is None else round(live["fps"], 2),
        "plots": [str(p) for p in paths],
        "timeseries_csv": str(csv_path),
    }
    summary_path = out_dir / "plot_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\nWrote plots:")
    for p in paths:
        print(f"  {p}")
    print(f"  {csv_path}")
    print(f"  {summary_path}")
    print("\nBest slide image: evidence/plots/00_cdr_summary_slide.png")


if __name__ == "__main__":
    main()
