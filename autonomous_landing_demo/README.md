# OATS Autonomous Landing Vision Demo (CDR)

Laptop demonstration of vision building blocks for precision landing onto a tractor-mounted charging station.

**Includes:** USB camera (Arducam OV9281 / webcam) · AprilTag 36h11 guidance · YOLO context · simulated GPS · CSV metrics  

**Does not:** open MAVLink/NATS, send flight commands, or claim successful autonomous landing from visual alignment alone.

> YOLOv8n is COCO-pretrained (**no `tractor` class**). Landing lock uses **AprilTag 36h11**, not YOLO.

---

## Windows setup (laptop + Arducam)

```powershell
cd autonomous_landing_demo
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Find the Arducam index

1. In Device Manager, temporarily **disable** laptop `FHD` and `IR` webcams.
2. Close the Windows Camera app.
3. Probe indexes:

```powershell
python app.py --list-cameras
```

### Run (Arducam)

```powershell
python app.py --camera 0 --backend msmf --landing-id 0 --tolerance 40
```

If the feed is blank/frozen, try:

```powershell
python app.py --camera 0 --backend dshow --landing-id 0
python app.py --camera 0 --backend msmf --no-yolo --landing-id 0
```

Open: http://127.0.0.1:5000/

### Useful flags

| Flag | Meaning |
|------|---------|
| `--camera N` | OpenCV camera index |
| `--backend auto\|msmf\|dshow\|v4l2\|any` | Capture backend |
| `--width` `--height` | Requested resolution (default 640×480) |
| `--landing-id N` | Designated AprilTag 36h11 ID |
| `--tolerance PX` | Alignment box half-size in pixels |
| `--marker-size M` | Physical marker side length (meters) for optional pose |
| `--calibration path.json` | Enable calibrated distance estimate |
| `--no-yolo` | Disable YOLO |
| `--host 0.0.0.0` | LAN access |
| `--no-log` | Disable CSV logging |

---

## Linux / LattePanda (future)

```bash
cd autonomous_landing_demo
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python app.py --camera 0 --backend v4l2 --landing-id 0
# LAN:
python app.py --host 0.0.0.0 --port 5000 --camera 0 --landing-id 0
```

---

## Guidance states

`SEARCH` → `TRACK` → `ALIGN` → `ALIGNED` → `HOLD`

- Wrong marker IDs are drawn gray and **ignored** for guidance.
- Target loss uses a grace window, then returns to `SEARCH`.
- Reacquisition time is measured and logged.
- **ALIGNED/HOLD is visual readiness only — not landing success.**

---

## Optional pose / distance

Copy `calibration.example.json` → `calibration.json`, fill real OV9281 intrinsics, then:

```powershell
python app.py --calibration calibration.json --marker-size 0.162
```

Without calibration, distance is shown as **uncalibrated / n/a**.

---

## CSV logs

Written under `logs/landing_demo_YYYYMMDD_HHMMSS.csv` (timestamps, IDs, offsets, state, latencies, reacquisition).

---

## Fill the CDR “Observed” metrics table

```powershell
python cdr_bench.py --backend msmf --live-seconds 5
```

Writes `evidence/cdr_metrics_*.md` + `.json`, plus printable tags:
- `evidence/apriltag_36h11_id0.png` (landing)
- `evidence/apriltag_36h11_id1.png` (wrong ID)

### Performance graphs for the slide deck

```powershell
python cdr_plots.py
# optional live USB timing panel:
python cdr_plots.py --live --backend msmf --live-seconds 5
```

Output folder: `evidence/plots/`
- `00_cdr_summary_slide.png` — best single slide figure
- state timeline, alignment error, latency hist, reacquisition, range proxy, ID rejection

Graphs are labeled **SIMULATED** (software verification). The range plot is a marker-size proxy, **not** calibrated meters.

| Slide metric | How to get Observed |
|---|---|
| Incorrect ID rejection | Bench script **or** show ID1 with `--landing-id 0` |
| Target-loss response | Bench script **or** cover ID0 → SEARCH; uncover → reacq time |
| Processing rate | Dashboard Vision FPS **or** live/`cdr_plots.py` |
| AprilTag latency | Dashboard Tag latency **or** plot histogram |
| Detection distance | Tape measure + printed tag (farthest stable detect). Do **not** invent meters from uncalibrated pose |

Software can prove ID rejection / loss / offsets. A honest ≥3 m claim needs a physical range bench (or calibrated camera).

## CDR testing checklist

- [ ] Arducam opens (`--list-cameras`, correct index/backend)
- [ ] Live feed does not freeze with `--no-yolo`, then with YOLO on
- [ ] Print/display an AprilTag **36h11**; correct `--landing-id` enters TRACK/ALIGN
- [ ] Wrong ID is ignored for guidance
- [ ] Crosshair + tolerance box + direction cues visible
- [ ] Cover marker → grace → SEARCH; uncover → reacquisition time updates
- [ ] Hold marker near center → ALIGNED/HOLD after stable frames
- [ ] Dashboard shows FPS, YOLO ms, AprilTag ms, simulated GPS labeled
- [ ] CSV row appears in `logs/`
- [ ] Run `python cdr_bench.py` and keep `evidence/cdr_metrics_*.md` for the slide
- [ ] Confirm UI safety text: no flight commands / not landing success
