"""
Team Drona -- Combined server (Optimized). Telemetry (port 5000) + Video/QR (port 5001)
in ONE process, ONE script, ONE SSH session, ONE command to run.
"""

import threading
import random
import time
from flask import Flask, jsonify, Response
import cv2
import zxingcpp
import numpy as np
import math
from typing import Dict, Optional, Tuple, List
from picamera2 import Picamera2

# ============================================================================
# TELEMETRY APP (port 5000)
# ============================================================================
telemetry_app = Flask(__name__)

latest_telemetry = {
    "ekf_ok": True,
    "gps_lock": True,
    "satellites": 10,
    "vibe_x": 8.0,
    "vibe_y": 8.0,
    "vibe_z": 8.0,
    "clip_count": 0,
    "battery_voltage": 15.5,
    "battery_failsafe_threshold": 10.5,
    "geofence_armed": True,
    "geofence_radius_m": 500,
    "flight_mode": "GUIDED",
    "armed": True,
    "heading_deg": 0.0,
}
_lock = threading.Lock()
_heading_tick = 0


def update_fake_telemetry():
    global latest_telemetry, _heading_tick
    while True:
        with _lock:
            _heading_tick += 1
            fake_heading = (_heading_tick * 3) % 360
            latest_telemetry = {
                "ekf_ok": True,
                "gps_lock": True,
                "satellites": random.randint(8, 14),
                "vibe_x": round(random.uniform(5, 12), 1),
                "vibe_y": round(random.uniform(5, 12), 1),
                "vibe_z": round(random.uniform(5, 12), 1),
                "clip_count": 0,
                "battery_voltage": round(random.uniform(14.5, 16.5), 2),
                "battery_failsafe_threshold": 10.5,
                "geofence_armed": True,
                "geofence_radius_m": 500,
                "flight_mode": "GUIDED",
                "armed": True,
                "heading_deg": fake_heading,
            }
        time.sleep(1)


@telemetry_app.route("/telemetry")
def get_telemetry():
    with _lock:
        return jsonify(latest_telemetry)


@telemetry_app.route("/")
def telemetry_index():
    return "Telemetry server running. Poll /telemetry for the latest data."


# ============================================================================
# VIDEO / QR APP (port 5001)
# ============================================================================
video_app = Flask(__name__)

BYPASS_ALL_DETECTION = False
ENABLE_SCORING = False

# Adjusted for reduced latency and better frame rate (720p, 30fps)
RESOLUTION = (1280, 720)
JPEG_QUALITY = 40
TARGET_FPS = 30

CONFIG = {
    "weight_size": 0.20,
    "weight_aspect": 0.25,
    "weight_geom": 0.20,
    "weight_contrast": 0.15,
    "weight_pattern": 0.10,

    "min_area_ratio": 0.001,
    "max_area_ratio": 0.50,
    "min_angle_deg": 10.0,
}

# ============================================================================
# SCORING FUNCTIONS
# ============================================================================
def compute_size_score(area: float, img_area: float, config: Dict) -> float:
    min_area = config["min_area_ratio"] * img_area
    max_area = config["max_area_ratio"] * img_area
    if area < min_area:
        return 0.0
    if area > max_area:
        return 1.0
    return (area - min_area) / (max_area - min_area)

def compute_aspect_score(w: float, h: float) -> float:
    if w == 0 or h == 0:
        return 0.0
    return min(w, h) / max(w, h)

def compute_geometry_score(points: np.ndarray, config: Dict) -> float:
    if points.ndim != 2 or points.shape[0] < 4 or points.shape[1] != 2:
        return 0.0
    if points.shape[0] > 4:
        points = points[:4]

    def cross(o, a, b):
        return (a[0]-o[0])*(b[1]-o[1]) - (a[1]-o[1])*(b[0]-o[0])

    signs = []
    n = len(points)
    for i in range(n):
        o = points[i]
        a = points[(i+1) % n]
        b = points[(i+2) % n]
        cp = cross(o, a, b)
        if abs(cp) < 1e-6:
            return 0.0
        signs.append(np.sign(cp))
    if not all(s == signs[0] for s in signs):
        return 0.0

    min_angle = np.radians(config["min_angle_deg"])
    for i in range(n):
        p0 = points[i]
        p1 = points[(i+1) % n]
        p2 = points[(i+2) % n]
        v1 = p0 - p1
        v2 = p2 - p1
        denom = np.linalg.norm(v1) * np.linalg.norm(v2)
        if denom < 1e-6:
            return 0.0
        cos_angle = np.dot(v1, v2) / denom
        angle = np.arccos(np.clip(cos_angle, -1.0, 1.0))
        if angle < min_angle or angle > np.pi - min_angle:
            return 0.0
    return 1.0

def compute_contrast_score(frame: np.ndarray, bbox: Tuple[int, int, int, int]) -> float:
    x, y, w, h = bbox
    if w < 3 or h < 3:
        return 0.0
    roi = frame[y:y+h, x:x+w]
    if roi.size == 0:
        return 0.0
    if len(frame.shape) == 3:
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    else:
        gray = roi
    std = np.std(gray)
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    mag = np.sqrt(gx**2 + gy**2)
    mean_mag = np.mean(mag)
    std_norm = min(std / 50.0, 1.0)
    mag_norm = min(mean_mag / 100.0, 1.0)
    return float(np.clip(0.5 * std_norm + 0.5 * mag_norm, 0.0, 1.0))

def compute_pattern_score(frame: np.ndarray, corners: np.ndarray) -> float:
    x_min = int(np.min(corners[:, 0]))
    x_max = int(np.max(corners[:, 0]))
    y_min = int(np.min(corners[:, 1]))
    y_max = int(np.max(corners[:, 1]))
    w = x_max - x_min
    h = y_max - y_min
    if w < 10 or h < 10:
        return 0.0
    y_min = max(0, y_min)
    y_max = min(frame.shape[0], y_max)
    x_min = max(0, x_min)
    x_max = min(frame.shape[1], x_max)
    roi = frame[y_min:y_max, x_min:x_max]
    if roi.size == 0:
        return 0.0
    if len(frame.shape) == 3:
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    else:
        gray = roi
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    lines = []
    hh, ww = binary.shape
    for frac in [0.25, 0.5, 0.75]:
        y = int(frac * hh)
        if 0 < y < hh:
            lines.append(binary[y, :])
        x = int(frac * ww)
        if 0 < x < ww:
            lines.append(binary[:, x])
    if not lines:
        return 0.0

    def check_pattern(line):
        line = (line > 128).astype(np.uint8)
        runs = []
        current = line[0]
        count = 0
        for v in line:
            if v == current:
                count += 1
            else:
                runs.append((current, count))
                current = v
                count = 1
        runs.append((current, count))
        if len(runs) < 5:
            return False
        for i in range(len(runs)-4):
            r0, r1, r2, r3, r4 = runs[i:i+5]
            if r0[0] != 1 or r1[0] != 0 or r2[0] != 1 or r3[0] != 0 or r4[0] != 1:
                continue
            lengths = [r0[1], r1[1], r2[1], r3[1], r4[1]]
            ref = lengths[2]
            if ref == 0:
                continue
            ratios = [l / ref for l in lengths]
            expected = [1/3, 1/3, 1.0, 1/3, 1/3]
            if all(abs(ratios[i] - expected[i]) < 0.3 for i in range(5)):
                return True
        return False

    matches = 0
    for line in lines:
        if len(line) < 5:
            continue
        if check_pattern(line):
            matches += 1
    return matches / len(lines) if lines else 0.0


def evaluate_candidate(frame: np.ndarray, corners: np.ndarray, config: Dict) -> Optional[Dict]:
    if corners is None or corners.shape[0] < 4:
        return None
    corners = corners.astype(np.float32)
    if corners.shape[0] > 4:
        corners = corners[:4]

    x_min = int(np.min(corners[:, 0]))
    x_max = int(np.max(corners[:, 0]))
    y_min = int(np.min(corners[:, 1]))
    y_max = int(np.max(corners[:, 1]))
    w = x_max - x_min
    h = y_max - y_min
    if w <= 0 or h <= 0:
        return None
    center_x = int(np.mean(corners[:, 0]))
    center_y = int(np.mean(corners[:, 1]))
    area = w * h
    aspect = min(w, h) / max(w, h) if max(w, h) > 0 else 0.0
    img_area = frame.shape[0] * frame.shape[1]

    size_score = compute_size_score(area, img_area, config)
    aspect_score = compute_aspect_score(w, h)
    geom_score = compute_geometry_score(corners, config)
    contrast_score = compute_contrast_score(frame, (x_min, y_min, w, h))
    pattern_score = compute_pattern_score(frame, corners)

    total_score = (config["weight_size"] * size_score +
                   config["weight_aspect"] * aspect_score +
                   config["weight_geom"] * geom_score +
                   config["weight_contrast"] * contrast_score +
                   config["weight_pattern"] * pattern_score)

    return {
        "corners": corners,
        "bbox": (x_min, y_min, w, h),
        "center": (center_x, center_y),
        "width": w,
        "height": h,
        "area": area,
        "aspect_ratio": aspect,
        "size_score": size_score,
        "aspect_score": aspect_score,
        "geom_score": geom_score,
        "contrast_score": contrast_score,
        "pattern_score": pattern_score,
        "base_score": float(total_score),
    }

latest_decode = {"text": None, "timestamp": None}

# ============================================================================
# PICAMERA SETUP (Optimized)
# ============================================================================
picam2 = Picamera2()
config = picam2.create_video_configuration(
    main={"size": RESOLUTION, "format": "YUV420"},
    controls={"FrameRate": TARGET_FPS},
    buffer_count=2,
)
picam2.configure(config)
picam2.start()

try:
    picam2.set_controls({
        "LensPosition": 0.0,
        # "ExposureTime": 2000, # Commented out: 2ms may be too dark indoors
        # "AnalogueGain": 4.0,  
        "FrameRate": TARGET_FPS
    })
    print("[camera] Exposure lock disabled (auto-exposure ON). Framerate locked.")
except Exception as e:
    print(f"[warning] Could not set initial focus or manual exposure: {e}")

time.sleep(1)

# ============================================================================
# DEDICATED CAPTURE THREAD
# ============================================================================
class CameraThread:
    def __init__(self, picam2):
        self.picam2 = picam2
        self.frame = None
        self.running = True
        self.thread = threading.Thread(target=self._update, daemon=True)
        self.thread.start()

    def _update(self):
        w, h = RESOLUTION
        while self.running:
            try:
                # Capture YUV420 and slice the Y (luminance) plane
                full_frame = self.picam2.capture_array()
                y_plane = full_frame[:h, :w]
                # IMPORTANT: The slice may not be C-contiguous in memory.
                # zxingcpp requires a contiguous buffer — make a copy if needed.
                self.frame = np.ascontiguousarray(y_plane)
            except Exception:
                pass

    def get_latest_frame(self):
        return self.frame

camera_thread = CameraThread(picam2)

# ============================================================================
# QR DECODER  (zxingcpp -- lightweight C++ finder-pattern scanner)
# ============================================================================
# zxingcpp works directly on a grayscale numpy array, no init needed.
print("[qr] Using zxingcpp for QR detection and decoding.")


video_stats = {"fps": 0.0, "frame_count": 0}
_fps_window = [] 

def generate_frames():
    print("[video] /video endpoint hit -- starting frame loop")
    frame_interval = 1.0 / TARGET_FPS
    encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY]
    frame_count = 0
    last_decoded_value = None

    while True:
        start = time.time()
        
        gray = camera_thread.get_latest_frame()
        if gray is None:
            time.sleep(0.01)
            continue

        # Convert to BGR for drawing boxes and outputting a colored stream
        frame_bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

        if BYPASS_ALL_DETECTION:
            ok, buffer = cv2.imencode(".jpg", frame_bgr, encode_params)
            if ok:
                yield (b"--frame\r\n"
                       b"Content-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n")
            elapsed = time.time() - start
            if elapsed < frame_interval:
                time.sleep(frame_interval - elapsed)
            continue

        candidates: List[Dict] = []
        any_decoded = False
        best_decoded_text = None

        try:
            # zxingcpp reads the grayscale Y-plane directly.
            # Correct API: no try_harder param. try_downscale=True helps
            # detect small QRs when the drone is at altitude.
            zx_results = zxingcpp.read_barcodes(
                gray,
                formats=zxingcpp.BarcodeFormat.QRCode,
                try_rotate=True,
                try_downscale=True,
                try_invert=True,
            )
        except Exception as e:
            print(f"[zxing error] {e}")
            zx_results = []

        for result in zx_results:
            text = result.text if result.valid else ""
            # zxingcpp returns a Position object with four corner points
            pos = result.position
            corners = np.array([
                [pos.top_left.x,     pos.top_left.y],
                [pos.top_right.x,    pos.top_right.y],
                [pos.bottom_right.x, pos.bottom_right.y],
                [pos.bottom_left.x,  pos.bottom_left.y],
            ], dtype=np.float32)

            if ENABLE_SCORING:
                metrics = evaluate_candidate(frame_bgr, corners, CONFIG)
                if metrics is None:
                    continue
                if text:
                    metrics["decoded_text"] = text
                    any_decoded = True
                    best_decoded_text = text
                candidates.append(metrics)
            else:
                metrics = {
                    "corners": corners,
                    "center": (int(np.mean(corners[:, 0])), int(np.mean(corners[:, 1]))),
                    "base_score": 1.0 if text else 0.5,
                }
                if text:
                    metrics["decoded_text"] = text
                    any_decoded = True
                    best_decoded_text = text
                candidates.append(metrics)

        if best_decoded_text and best_decoded_text != last_decoded_value:
            print(f"\n======================================")
            print(f"[QR DECODED] Message: '{best_decoded_text}'")
            print(f"======================================\n")
            last_decoded_value = best_decoded_text
            latest_decode["text"] = best_decoded_text
            latest_decode["timestamp"] = time.time()

        for cand in candidates:
            corners = cand["corners"].astype(int)
            center = cand["center"]
            score = cand["base_score"]
            decoded = "decoded_text" in cand

            color = (0, 255, 0) if decoded else (0, 255, 255)

            cv2.polylines(frame_bgr, [corners], True, color, 2)
            cv2.circle(frame_bgr, center, 4, color, -1)

            label = f"score={score:.2f}"
            if decoded:
                label = f"DECODED score={score:.2f}"
            cv2.putText(frame_bgr, label, (center[0] - 60, center[1] - 32),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

            if ENABLE_SCORING and "size_score" in cand:
                breakdown = (f"sz:{cand['size_score']:.2f} "
                             f"ar:{cand['aspect_score']:.2f} "
                             f"gm:{cand['geom_score']:.2f} "
                             f"ct:{cand['contrast_score']:.2f} "
                             f"pt:{cand['pattern_score']:.2f}")
                cv2.putText(frame_bgr, breakdown, (center[0] - 100, center[1] + 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)

            if decoded:
                cv2.putText(frame_bgr, f"{cand['decoded_text'][:24]}",
                            (center[0] - 60, center[1] - 52),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 2)

        if any_decoded:
            cv2.putText(frame_bgr, f"DECODED: {best_decoded_text[:30]}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        elif candidates:
            best = max(candidates, key=lambda c: c["base_score"])
            cv2.putText(frame_bgr,
                        f"DETECTED (not decoded) score={best['base_score']:.2f}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)
        else:
            cv2.putText(frame_bgr, "Scanning for QR...",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)

        ok, buffer = cv2.imencode(".jpg", frame_bgr, encode_params)
        if not ok:
            continue

        frame_count += 1
        now = time.time()
        _fps_window.append(now)
        while _fps_window and now - _fps_window[0] > 3.0:
            _fps_window.pop(0)
        if len(_fps_window) >= 2:
            video_stats["fps"] = round((len(_fps_window) - 1) / (_fps_window[-1] - _fps_window[0]), 1)
        video_stats["frame_count"] = frame_count
        
        yield (b"--frame\r\n"
               b"Content-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n")

        elapsed = time.time() - start
        if elapsed < frame_interval:
            time.sleep(frame_interval - elapsed)

# ============================================================================
# FLASK ROUTES
# ============================================================================
@video_app.route("/focus/<float:value>")
def set_focus(value):
    try:
        picam2.set_controls({"LensPosition": value})
        print(f"[camera] Focus set to {value} diopters")
        return f"Success: Focus set to {value}"
    except Exception as e:
        print(f"[camera] Failed to set focus: {e}")
        return f"Error setting focus: {e}", 500

@video_app.route("/")
def video_index():
    return """
    <html>
      <head>
        <title>Drona Video Feed</title>
        <style>
            button { padding: 10px 15px; margin: 5px; font-size: 16px; background: #333; color: white; border: 1px solid #F0A83C; border-radius: 5px; cursor: pointer; }
            button:hover { background: #F0A83C; color: black; }
        </style>
        <script>
            function setFocus(val) {
                fetch('/focus/' + val)
                    .then(response => response.text())
                    .then(data => console.log(data));
            }
        </script>
      </head>
      <body style="margin:0;background:#12181F;text-align:center;">
        <h3 style="color:#F0A83C;font-family:sans-serif;">Drona live feed</h3>
       
        <div style="margin-bottom: 15px;">
            <button onclick="setFocus(0.0)">Focus: Infinity (Drone)</button>
            <button onclick="setFocus(3.0)">Focus: Mid (3.0)</button>
            <button onclick="setFocus(7.0)">Focus: Near (7.0)</button>
            <button onclick="setFocus(12.0)">Focus: Macro (12.0)</button>
        </div>

        <img src="/video" style="max-width:100%;height:auto;">
      </body>
    </html>
    """

@video_app.route("/stats")
def get_stats():
    return jsonify(video_stats)


@video_app.route("/latest_decode")
def get_latest_decode():
    return jsonify(latest_decode)

@video_app.route("/video")
def video():
    return Response(generate_frames(), mimetype="multipart/x-mixed-replace; boundary=frame")


# ============================================================================
# RUN BOTH -- each Flask app in its own thread, one process overall
# ============================================================================
def run_telemetry():
    telemetry_app.run(host="0.0.0.0", port=5000, threaded=True, use_reloader=False)


def run_video():
    video_app.run(host="0.0.0.0", port=5001, threaded=True, use_reloader=False)


if __name__ == "__main__":
    threading.Thread(target=update_fake_telemetry, daemon=True).start()
    threading.Thread(target=run_video, daemon=True).start()

    print("=" * 60)
    print("Combined server running:")
    print("  Telemetry:  http://0.0.0.0:5000/telemetry")
    print("  Video/QR:   http://0.0.0.0:5001/video")
    print("=" * 60)
    run_telemetry()
