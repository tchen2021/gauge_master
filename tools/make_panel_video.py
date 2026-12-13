#!/usr/bin/env python3
"""
make_panel_video.py - simulated gauge panel for testing without the real camera.

Draws what the real camera should see: ArUco markers 0-3 at the corners of the
15 in x 11 in rectangle, two white 0-60 PSI gauges in the top half and four red
indicator lights, filmed at a slight angle (so the perspective correction is
exercised too).

  python tools/make_panel_video.py                 # -> panel_test.mp4 (46 s loop)
  python dashboard_bridge.py --source panel_test.mp4

Timeline (limit = 45 PSI):
  Gauge_1: 30 PSI, rises to 50 at 20-23 s, falls back at 43-46 s
  Gauge_2: 25 PSI, rises to 52 at 10-13 s, falls back at 33-36 s
  light-1: ON while Gauge_1 > limit      light-2: ON after Gauge_1 > limit for 10 s
  light-3: ON while Gauge_2 > limit      light-4: ON after Gauge_2 > limit for 10 s
"""
from __future__ import annotations

import argparse
import math
import random

import cv2
import numpy as np

RW, RH = 1000, 733            # rectified size used by panel_ID_perspective_transformation
M = 90                        # margin around the marker-centre rectangle
BW, BH = RW + 2 * M, RH + 2 * M
FACES = [(250, 210), (750, 210)]
R = 160
LIGHTS = [(200, 600), (400, 600), (600, 600), (800, 600)]
LIGHT_R = 28
MAX_PSI, ZERO_DEG, SWEEP = 60.0, 225.0, 270.0
LIMIT, LATCH = 45.0, 10.0
FPS, LOOP = 10, 46
CAM_W, CAM_H = 1280, 720
QUAD = np.float32([[230, 40], [1080, 70], [1050, 690], [250, 660]])   # where the board lands


def P(x, y):                  # rectified -> board coordinates
    return int(x + M), int(y + M)


def ramp(t, t0, t1, a, b):
    if t <= t0:
        return a
    if t >= t1:
        return b
    return a + (b - a) * (1 - math.cos(math.pi * (t - t0) / (t1 - t0))) / 2


def g1(t):
    return ramp(t, 20, 23, 30, 50) if t < 43 else ramp(t, 43, 46, 50, 30)


def g2(t):
    return ramp(t, 10, 13, 25, 52) if t < 33 else ramp(t, 33, 36, 52, 25)


def above_for(f, t):
    if f(t) <= LIMIT:
        return 0.0
    s = t
    while s > 0 and f(s - 0.1) > LIMIT:
        s -= 0.1
    return t - s


def dial_dir(v):
    a = math.radians(ZERO_DEG - v / MAX_PSI * SWEEP)
    return math.cos(a), -math.sin(a)          # image y points down


def board_base() -> np.ndarray:
    img = np.full((BH, BW, 3), 55, np.uint8)
    aruco = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    corners = {0: (0, 0), 1: (RW - 1, 0), 3: (RW - 1, RH - 1), 2: (0, RH - 1)}
    for mid, (x, y) in corners.items():
        cx, cy = P(x, y)
        cv2.rectangle(img, (cx - 68, cy - 68), (cx + 68, cy + 68), (255, 255, 255), -1)
        m = cv2.aruco.generateImageMarker(aruco, mid, 100)
        img[cy - 50:cy + 50, cx - 50:cx + 50] = cv2.cvtColor(m, cv2.COLOR_GRAY2BGR)
    for fx, fy in FACES:
        c = P(fx, fy)
        cv2.circle(img, c, R + 10, (35, 35, 35), -1)          # bezel
        cv2.circle(img, c, R, (238, 238, 238), -1)            # white face
        for i in range(31):                                   # ticks every 2 PSI
            dx, dy = dial_dir(i * 2)
            r0 = 0.82 if i % 5 == 0 else 0.88
            cv2.line(img, (int(c[0] + dx * R * r0), int(c[1] + dy * R * r0)),
                     (int(c[0] + dx * R * 0.96), int(c[1] + dy * R * 0.96)), (25, 25, 25),
                     3 if i % 5 == 0 else 1)
        for v in range(0, 61, 10):
            dx, dy = dial_dir(v)
            cv2.putText(img, str(v), (int(c[0] + dx * R * 0.72) - 12, int(c[1] + dy * R * 0.72) + 7),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (25, 25, 25), 2)
        cv2.putText(img, "PSI", (c[0] - 20, c[1] + int(R * 0.5)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (25, 25, 25), 2)
    for lx, ly in LIGHTS:
        cv2.circle(img, P(lx, ly), LIGHT_R + 9, (170, 170, 175), -1)   # chrome bezel
    return img


def draw_frame(base, v1, v2, lights) -> np.ndarray:
    img = base.copy()
    for (fx, fy), v in zip(FACES, (v1, v2)):
        c = P(fx, fy)
        dx, dy = dial_dir(v)
        cv2.line(img, (int(c[0] - dx * R * 0.15), int(c[1] - dy * R * 0.15)),
                 (int(c[0] + dx * R * 0.82), int(c[1] + dy * R * 0.82)), (20, 20, 20), 6)
        cv2.circle(img, c, int(R * 0.07), (20, 20, 20), -1)
    for (lx, ly), on in zip(LIGHTS, lights):
        c = P(lx, ly)
        if on:
            cv2.circle(img, c, LIGHT_R, (70, 70, 255), -1)
            cv2.circle(img, c, int(LIGHT_R * 0.55), (190, 190, 255), -1)
        else:
            cv2.circle(img, c, LIGHT_R, (20, 20, 85), -1)
    H = cv2.getPerspectiveTransform(np.float32([[0, 0], [BW, 0], [BW, BH], [0, BH]]), QUAD)
    bg = np.tile(np.linspace(110, 150, CAM_W, dtype=np.uint8), (CAM_H, 1))
    frame = cv2.cvtColor(bg, cv2.COLOR_GRAY2BGR)
    warped = cv2.warpPerspective(img, H, (CAM_W, CAM_H))
    mask = cv2.warpPerspective(np.full((BH, BW), 255, np.uint8), H, (CAM_W, CAM_H))
    frame[mask > 0] = warped[mask > 0]
    noise = np.random.normal(0, 3, frame.shape)
    return cv2.GaussianBlur(np.clip(frame + noise, 0, 255).astype(np.uint8), (3, 3), 0)


def main() -> None:
    ap = argparse.ArgumentParser(description="Create a simulated ArUco gauge-panel video.")
    ap.add_argument("--out", default="panel_test.mp4")
    a = ap.parse_args()
    random.seed(3)
    np.random.seed(3)
    base = board_base()
    w = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (CAM_W, CAM_H))
    if not w.isOpened():
        raise SystemExit("Could not create the video file.")
    for i in range(LOOP * FPS):
        t = i / FPS
        lights = (g1(t) > LIMIT, above_for(g1, t) > LATCH, g2(t) > LIMIT, above_for(g2, t) > LATCH)
        w.write(draw_frame(base, g1(t) + random.uniform(-0.2, 0.2),
                           g2(t) + random.uniform(-0.2, 0.2), lights))
    w.release()
    print(f"Wrote {a.out} ({LOOP} s loop, limit {LIMIT:g} PSI)")


if __name__ == "__main__":
    main()
