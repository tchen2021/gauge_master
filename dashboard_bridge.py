#!/usr/bin/env python3
"""
dashboard_bridge.py - connects the gauge_master computer vision to the
dashboard / Jira pipeline.

It runs the team's vision code unchanged:
  panel_ID_perspective_transformation.get_panel_aoi  (ArUco markers 0-3 -> straightened panel)
  gauge_reader.read_all_gauges                       (Gauge_1, Gauge_2 -> PSI)
  Indicator.find_indicator_rois / detect_all_indicators (four lights -> ON/OFF)

and prints one JSON line per gauge and per light (the format influx_writer.py and
alert_monitor.py read):
  {"gauge_id": "gauge-1", "value": 31.2, "status": "ok", ...}
  {"type": "light", "light_id": "light-1", "on": false, "status": "ok", ...}

Additions for unattended monitoring:
  * "unavailable" readings (with a reason) when the markers, a gauge face or a
    needle can't be seen - never a guessed number
  * automatic camera reconnection (a camera-fault Jira ticket follows after 30 s)
  * median smoothing of the last 5 readings per gauge
  * video files play in real time and loop (for testing without the camera)

Usage:
  python dashboard_bridge.py                               # camera CAMERA_INDEX
  python dashboard_bridge.py --source 0 --width 1280 --height 720
  python dashboard_bridge.py --source panel_test.mp4       # simulated panel
  python dashboard_bridge.py --log readings.jsonl | python alert_monitor.py --high 45 --hold 1

Indicator lights are located once on the straightened panel (do this with the
lights OFF: lit lenses glow and can confuse the search), checked to form one
horizontal row in the lower part of the panel, and saved to indicator_rois.json
so every restart reuses them.

Keys in the window: q / Esc = quit, r = locate the indicator lights again
(forgets indicator_rois.json; do it with all lights OFF).
"""
from __future__ import annotations

import argparse
import contextlib
import json
import statistics
import sys
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

# The team's vision modules (imported from this folder).
sys.path.insert(0, str(Path(__file__).resolve().parent))
import gauge_reader as gm_gauges                                   # noqa: E402
from Indicator import detect_all_indicators, find_indicator_rois   # noqa: E402
from panel_ID_perspective_transformation import CAMERA_INDEX, get_panel_aoi  # noqa: E402

WINDOW = "Gauge Master -> Dashboard"
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


# --------------------------------------------------------------------------- #
# Input: camera (with reconnect), video file (real time, looped) or still image
# --------------------------------------------------------------------------- #
class Source:
    def __init__(self, source: str, width: int, height: int):
        self.width, self.height = width, height
        self.cap: Optional[cv2.VideoCapture] = None
        self.still: Optional[np.ndarray] = None
        self.camera_index: Optional[int] = None
        self.period, self.next_t, self.next_retry = 0.0, 0.0, 0.0
        if Path(source).suffix.lower() in IMAGE_EXTENSIONS:
            self.still = cv2.imread(source)
            if self.still is None:
                sys.exit(f"Could not read image: {source}")
        elif source.isdigit():
            self.camera_index = int(source)
            if not self._open_camera():
                print(f"Camera {source} not available yet - retrying every 2 s.", file=sys.stderr)
        else:
            self.cap = cv2.VideoCapture(source)
            if not self.cap.isOpened():
                sys.exit(f"Could not open video: {source}")
            fps = self.cap.get(cv2.CAP_PROP_FPS)
            self.period = 1.0 / fps if fps and fps > 0 else 0.1

    @property
    def is_camera(self) -> bool:
        return self.camera_index is not None

    def _open_camera(self) -> bool:
        backend = cv2.CAP_AVFOUNDATION if sys.platform == "darwin" else cv2.CAP_ANY
        cap = cv2.VideoCapture(self.camera_index, backend)
        if not cap.isOpened():
            cap.release()
            self.cap = None
            return False
        # MJPG lets USB 2.0 cameras such as the ELP deliver 720p/1080p at full frame rate.
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        if self.width and self.height:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self.cap = cap
        return True

    def read(self) -> Optional[np.ndarray]:
        if self.still is not None:
            time.sleep(0.03)
            return self.still.copy()
        if self.is_camera:
            if self.cap is None:
                if time.monotonic() < self.next_retry:
                    time.sleep(0.1)
                    return None
                self.next_retry = time.monotonic() + 2.0
                if not self._open_camera():
                    return None
                print("Camera reconnected.", file=sys.stderr)
            ok, frame = self.cap.read()
            if not ok:
                print("Camera stopped sending frames - reconnecting...", file=sys.stderr)
                self.cap.release()
                self.cap = None
                self.next_retry = time.monotonic() + 2.0
                return None
            return frame
        # video file: real-time pacing + loop
        wait = self.next_t - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        self.next_t = max(self.next_t, time.monotonic()) + self.period
        ok, frame = self.cap.read()
        if not ok:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = self.cap.read()
        return frame if ok else None

    def release(self) -> None:
        if self.cap is not None:
            self.cap.release()


# --------------------------------------------------------------------------- #
# Turning the team's results into pipeline readings
# --------------------------------------------------------------------------- #
def lights_look_right(boxes, panel_shape) -> bool:
    """The panel's lights sit in ONE horizontal row in its lower part, spaced apart.
    Glow from lit lenses or other red spots fails this check."""
    h, w = panel_shape[:2]
    centers = [(x + bw / 2, y + bh / 2) for (_, (x, y, bw, bh)) in boxes]
    ys = [c[1] for c in centers]
    xs = sorted(c[0] for c in centers)
    return (min(ys) > 0.55 * h and max(ys) - min(ys) < 0.08 * h
            and all(b - a > 0.08 * w for a, b in zip(xs, xs[1:])))


class Bridge:
    def __init__(self, gauge_ids: list[str], light_ids: list[str], smooth: int,
                 rois_file: Optional[Path] = None):
        self.gauge_ids, self.light_ids = gauge_ids, light_ids
        self.history = {g: deque(maxlen=smooth) for g in gauge_ids}
        self.rois_file = rois_file
        self.rois = None
        self.rejected = 0
        if rois_file and rois_file.exists():
            try:
                data = json.loads(rois_file.read_text())
                self.rois = [(tuple(r["roi"]), tuple(r["box"])) for r in data]
                if len(self.rois) != len(light_ids):
                    self.rois = None
                else:
                    print(f"Using saved light positions from {rois_file}.", file=sys.stderr)
            except (ValueError, KeyError, TypeError):
                self.rois = None

    def forget_lights(self) -> None:
        self.rois = None
        if self.rois_file and self.rois_file.exists():
            self.rois_file.unlink()

    def _accept_lights(self, boxes, panel_shape) -> None:
        if len(boxes) != len(self.light_ids) or not lights_look_right(boxes, panel_shape):
            self.rejected += 1
            if self.rejected % 50 == 1:
                print("Indicator search found spots that are not one row of lights - "
                      "still looking (turn all lights OFF to help).", file=sys.stderr)
            return
        self.rois = [(tuple(int(v) for v in roi), tuple(int(v) for v in box)) for roi, box in boxes]
        print(f"Found {len(boxes)} indicator lights.", file=sys.stderr)
        if self.rois_file:
            self.rois_file.write_text(json.dumps(
                [{"roi": list(r), "box": list(b)} for r, b in self.rois], indent=2))
            print(f"Saved light positions to {self.rois_file}.", file=sys.stderr)

    def gauge_reading(self, gid: str, raw: Optional[float], reason: str = "") -> dict:
        if raw is None:
            return {"timestamp": now_iso(), "gauge_id": gid, "value": None, "raw_value": None,
                    "unit": "PSI", "status": "unavailable", "confidence": 0.0, "reason": reason}
        self.history[gid].append(raw)
        status = "above_scale" if raw >= gm_gauges.MAX_PRESSURE - 0.05 else "ok"
        return {"timestamp": now_iso(), "gauge_id": gid,
                "value": round(statistics.median(self.history[gid]), 2), "raw_value": round(raw, 2),
                "unit": "PSI", "status": status, "confidence": 1.0, "reason": ""}

    def light_reading(self, lid: str, on: Optional[bool], score: float = 0.0,
                      reason: str = "") -> dict:
        return {"timestamp": now_iso(), "type": "light", "light_id": lid, "on": on,
                "score": round(score, 1), "status": "ok" if on is not None else "unavailable",
                "reason": reason}

    def all_unavailable(self, reason: str) -> list[dict]:
        return ([self.gauge_reading(g, None, reason) for g in self.gauge_ids] +
                [self.light_reading(l, None, reason=reason) for l in self.light_ids])

    def process(self, panel: np.ndarray) -> tuple[list[dict], dict, dict]:
        """Run the team's gauge + indicator code on a straightened panel."""
        with contextlib.redirect_stdout(sys.stderr):          # keep their prints off the JSON stream
            gauges = gm_gauges.read_all_gauges(panel)
            if self.rois is None:
                self._accept_lights(find_indicator_rois(panel), panel.shape)
            lights = detect_all_indicators(panel, self.rois) if self.rois else {}

        out = []
        for i, gid in enumerate(self.gauge_ids):
            g = gauges.get(f"Gauge_{i + 1}")
            if g is None:
                out.append(self.gauge_reading(gid, None, "gauge face not found"))
            elif g["pressure"] is None:
                out.append(self.gauge_reading(gid, None, "needle not found"))
            else:
                out.append(self.gauge_reading(gid, g["pressure"]))
        for i, lid in enumerate(self.light_ids):
            r = lights.get(f"Indicator_{i + 1}")
            if r is None:
                out.append(self.light_reading(lid, None, reason="indicator lights not located"))
            else:
                out.append(self.light_reading(lid, r["status"] == "ON", r["difference_v"]))
        return out, gauges, lights


def draw(panel: np.ndarray, gauges: dict, lights: dict, rois, labels: bool = True) -> np.ndarray:
    view = gm_gauges.draw_gauges(panel, gauges)
    for i, roi in enumerate(rois or []):
        x, y, w, h = map(int, roi[1])
        on = lights.get(f"Indicator_{i + 1}", {}).get("status") == "ON"
        col = (0, 255, 255) if on else (160, 160, 160)
        cv2.rectangle(view, (x - 4, y - 4), (x + w + 4, y + h + 4), col, 2)
        if labels:
            cv2.putText(view, f"light-{i + 1}: {'ON' if on else 'OFF'}", (x - 20, y + h + 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2)
    return view


def main() -> None:
    ap = argparse.ArgumentParser(description="Stream gauge_master readings to the dashboard pipeline.")
    ap.add_argument("--source", default=str(CAMERA_INDEX), help="camera index, video file or image")
    ap.add_argument("--width", type=int, default=1280, help="camera width (0 = camera default)")
    ap.add_argument("--height", type=int, default=720, help="camera height (0 = camera default)")
    ap.add_argument("--gauges", default="gauge-1,gauge-2", help="ids for Gauge_1, Gauge_2 (left to right)")
    ap.add_argument("--lights", default="light-1,light-2,light-3,light-4",
                    help="ids for Indicator_1..4 (left to right)")
    ap.add_argument("--smooth", type=int, default=5, help="median over the last N readings")
    ap.add_argument("--interval", type=float, default=0.2, help="seconds between outputs")
    ap.add_argument("--log", type=Path, help="append readings to this .jsonl file")
    ap.add_argument("--headless", action="store_true", help="no window")
    ap.add_argument("--no-light-labels", action="store_true",
                    help="draw only the boxes around the lights, no ON/OFF text")
    ap.add_argument("--lights-file", type=Path, default=Path("indicator_rois.json"),
                    help="where the located light positions are saved and reused")
    args = ap.parse_args()

    bridge = Bridge([g.strip() for g in args.gauges.split(",") if g.strip()],
                    [l.strip() for l in args.lights.split(",") if l.strip()], args.smooth,
                    args.lights_file)
    source = Source(args.source, args.width, args.height)
    last_out = 0.0

    def emit(lines: list[dict]) -> None:
        nonlocal last_out
        if time.monotonic() - last_out < args.interval:
            return
        last_out = time.monotonic()
        text = "\n".join(json.dumps(d) for d in lines)
        print(text, flush=True)
        if args.log:
            with args.log.open("a") as f:
                f.write(text + "\n")

    def show(img: np.ndarray, msg: str = "") -> bool:
        if args.headless:
            return True
        if msg:
            img = img.copy()
            cv2.putText(img, msg, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        cv2.imshow(WINDOW, img)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("r"):
            bridge.forget_lights()
            print("Locating the indicator lights again (keep them OFF)...", file=sys.stderr)
        return key not in (ord("q"), 27)

    try:
        while True:
            frame = source.read()
            if frame is None:
                if not source.is_camera:
                    break
                emit(bridge.all_unavailable("camera disconnected"))
                if not show(np.zeros((360, 640, 3), np.uint8), "CAMERA DISCONNECTED - reconnecting..."):
                    break
                continue
            panel = get_panel_aoi(frame)
            if panel is None:
                emit(bridge.all_unavailable("panel markers not visible"))
                if not show(frame, "Waiting for ArUco markers 0, 1, 2, 3"):
                    break
                continue
            lines, gauges, lights = bridge.process(panel)
            emit(lines)
            if not show(draw(panel, gauges, lights, bridge.rois, not args.no_light_labels)):
                break
    except KeyboardInterrupt:
        pass
    finally:
        source.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
