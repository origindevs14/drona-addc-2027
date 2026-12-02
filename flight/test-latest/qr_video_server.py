#!/usr/bin/env python3
"""
qr_video_server.py          (was custom_test14_server.py; replaces custom_test12.py)
==================
Team Drona -- camera + QR detection/decoding server for forward_flight_qr_brake_land.py.
Video/QR on port 5001 (live MJPEG feed + /latest_decode JSON) and a SIMULATED telemetry app on port 5000
(random numbers, kept only so old GCS pages that poll it still load).

Run on the Pi:      python3 qr_video_server.py
Off-Pi self test:   DRONA_FAKE_CAMERA=1 python3 qr_video_server.py     (synthetic QR sweeps across the frame)

FIXED in this version (test-latest)
  * The browser focus buttons never worked: JavaScript turns 0.0 into "0", and Flask's <float:> route
    rejects "0" -> 404.  The route now accepts any number.
  * The fake camera could not draw a QR on zxing-cpp 3.x (write_barcode() changed); QR generation now works
    on zxing-cpp 1.x, 2.x and 3.x.
  * QR_MODULES set to 29 (your printed v3 code, same as the mission script) so the px/module readout is right.
  * Clear error message if picamera2 is missing instead of a bare ImportError.

WHAT CHANGED vs custom_test12.py (and why -- details in the report)
-------------------------------------------------------------------
1. REAL "detected" state.  zxing-cpp only returns *successfully decoded* codes
   unless return_errors=True.  In test12 `detected` therefore never fired
   before a full decode.  Now located-but-undecodable codes are reported too
   (this is the early-brake trigger), filtered by geometry so junk is rejected.
2. Full-resolution decode.  The sensor's 1456x1088 frame is decoded as-is
   (test12 resampled it to 1280x720 = -12 % linear resolution and a cropped
   vertical FOV).  The GCS video comes from a separate ISP-downscaled "lores"
   stream so streaming costs the decoder nothing.
3. Decode and stream are decoupled.  A slow decode no longer freezes the video
   and heavy JPEG encoding no longer slows decoding.
4. One decode per *unique* camera frame (test12 could count the same frame two
   or three times, defeating its own 2/3-frame verification).
5. Sliding-window verification (k hits in the last n frames) instead of
   "N consecutive frames" -- a single missed frame no longer resets progress.
6. Detection state is time-stamped and exposes age_s, seq, geometry
   (center offset, size in px, estimated px/module) and /reset.  A stale hit
   can no longer be mistaken for a fresh one.
7. Optional exposure control (short, fixed exposure kills motion/vibration blur).
8. /config endpoint shows the sensor mode the camera is *really* running.

The simulated telemetry app on port 5000 is unchanged (still fake data).
"""

import os
import time
import math
import random
import threading
from collections import deque, Counter

import numpy as np
import cv2
import zxingcpp
from flask import Flask, jsonify, Response

# =============================================================================
# CONFIGURATION
# =============================================================================
FAKE_CAMERA        = os.environ.get("DRONA_FAKE_CAMERA", "0") == "1"

# --- camera -----------------------------------------------------------------
DECODE_SIZE        = (1456, 1088)   # IMX296 native mode. Decoder sees THIS, un-resampled.
STREAM_SIZE        = (728, 544)     # ISP-downscaled copy for the GCS video (4:3, 2x down)
CAMERA_FPS         = 30
CAMERA_BUFFERS     = 2              # low latency (same value that fixed lag in test12)
AE_SHORT           = True           # ask auto-exposure for SHORT exposures (less blur)
EXPOSURE_US        = None           # e.g. 2000 -> fixed 1/500 s. None = auto. See report 6.2
ANALOGUE_GAIN      = None           # only used together with EXPOSURE_US (e.g. 4.0)

# --- streaming --------------------------------------------------------------
STREAM_FPS         = 20
JPEG_QUALITY       = 50

# --- QR detection / verification -------------------------------------------
QR_MODULES         = 29             # modules across your printed code (v3 = 29, v1 = 21); only for the px/module readout
DETECT_WINDOW      = 5              # look at the last N processed frames ...
DETECT_MIN_HITS    = 2              # ... need this many frames with a plausible QR
DECODE_WINDOW      = 6
DECODE_MIN_HITS    = 3              # same text this many times in the window = verified
CLEAR_AFTER_S      = 0.6            # no hit this long -> drop geometry / detected
MIN_SIDE_PX_UNDECODED = 24          # an UNDECODED quad smaller than this is ignored
MIN_SIDE_PX_DECODED   = 8
MAX_SIDE_RATIO     = 1.8            # undecoded quad must be roughly square
MAX_AREA_FRACTION  = 0.60           # ... and not be most of the frame

# --- telemetry app (SIMULATED, unchanged) -----------------------------------
TELEMETRY_PORT     = 5000
VIDEO_PORT         = 5001

# --- fake camera scenario (DRONA_FAKE_CAMERA=1 only) ------------------------
FAKE_FPS           = float(os.environ.get("DRONA_FAKE_FPS", "15"))
FAKE_QR_PPM        = float(os.environ.get("DRONA_FAKE_PPM", "4.0"))
FAKE_BLUR          = float(os.environ.get("DRONA_FAKE_BLUR", "0.8"))
FAKE_START_S       = float(os.environ.get("DRONA_FAKE_START", "3.0"))
FAKE_DURATION_S    = float(os.environ.get("DRONA_FAKE_DURATION", "2.5"))
FAKE_TEXT          = os.environ.get("DRONA_FAKE_TEXT", "42")


def _log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# =============================================================================
# TELEMETRY APP (port 5000)  -- SIMULATED DATA, identical to test12
# =============================================================================
telemetry_app = Flask("telemetry")
latest_telemetry = {
    "ekf_ok": True, "gps_lock": True, "satellites": 10,
    "vibe_x": 8.0, "vibe_y": 8.0, "vibe_z": 8.0, "clip_count": 0,
    "battery_voltage": 15.5, "battery_failsafe_threshold": 10.5,
    "geofence_armed": True, "geofence_radius_m": 500,
    "flight_mode": "GUIDED", "armed": True, "heading_deg": 0.0,
}
_tel_lock = threading.Lock()
_heading_tick = 0


def update_fake_telemetry():
    global latest_telemetry, _heading_tick
    while True:
        with _tel_lock:
            _heading_tick += 1
            latest_telemetry = {
                "ekf_ok": True, "gps_lock": True,
                "satellites": random.randint(8, 14),
                "vibe_x": round(random.uniform(5, 12), 1),
                "vibe_y": round(random.uniform(5, 12), 1),
                "vibe_z": round(random.uniform(5, 12), 1),
                "clip_count": 0,
                "battery_voltage": round(random.uniform(14.5, 16.5), 2),
                "battery_failsafe_threshold": 10.5,
                "geofence_armed": True, "geofence_radius_m": 500,
                "flight_mode": "GUIDED", "armed": True,
                "heading_deg": (_heading_tick * 3) % 360,
            }
        time.sleep(1)


@telemetry_app.route("/telemetry")
def get_telemetry():
    with _tel_lock:
        return jsonify(latest_telemetry)


@telemetry_app.route("/")
def telemetry_index():
    return "Telemetry server running (SIMULATED data). Poll /telemetry."


@telemetry_app.after_request
def _tel_cors(resp):
    resp.headers["Access-Control-Allow-Origin"] = "*"
    return resp


# =============================================================================
# FRAME SOURCES
# =============================================================================
class FrameSlot:
    """Newest-frame-only mailbox. Writers overwrite; readers wait for a NEW id."""

    def __init__(self):
        self._cv = threading.Condition()
        self.frame_id = -1
        self.t = 0.0
        self.y_full = None
        self.y_lores = None

    def put(self, y_full, y_lores):
        with self._cv:
            self.frame_id += 1
            self.t = time.time()
            self.y_full = y_full
            self.y_lores = y_lores
            self._cv.notify_all()

    def wait_new(self, last_id, timeout=0.5):
        with self._cv:
            if self.frame_id == last_id:
                self._cv.wait(timeout)
            if self.frame_id == last_id:
                return None
            return self.frame_id, self.t, self.y_full, self.y_lores

    def peek(self):
        with self._cv:
            return self.frame_id, self.t, self.y_full, self.y_lores


class PiCameraSource:
    """Picamera2: main = full-res YUV420 (decoder), lores = small YUV420 (stream)."""

    def __init__(self, slot):
        try:
            from picamera2 import Picamera2
        except ImportError:
            raise SystemExit("picamera2 is not installed (this is not a Pi?).  For an off-Pi test run:\n"
                             "    DRONA_FAKE_CAMERA=1 python3 qr_video_server.py")
        self.slot = slot
        self.picam2 = Picamera2()
        self.have_lores = True
        try:
            cfg = self.picam2.create_video_configuration(
                main={"size": DECODE_SIZE, "format": "YUV420"},
                lores={"size": STREAM_SIZE, "format": "YUV420"},
                controls={"FrameRate": CAMERA_FPS},
                buffer_count=CAMERA_BUFFERS,
            )
            self.picam2.configure(cfg)
        except Exception as e:                       # lores not possible -> single stream
            _log(f"[camera] lores stream unavailable ({e}); using single main stream")
            self.have_lores = False
            cfg = self.picam2.create_video_configuration(
                main={"size": DECODE_SIZE, "format": "YUV420"},
                controls={"FrameRate": CAMERA_FPS},
                buffer_count=CAMERA_BUFFERS,
            )
            self.picam2.configure(cfg)
        self.picam2.start()
        self._apply_controls()
        time.sleep(1.0)
        self.running = True
        threading.Thread(target=self._loop, daemon=True).start()

    def _apply_controls(self):
        applied = {}
        try:
            from libcamera import controls
            if AE_SHORT and EXPOSURE_US is None:
                try:
                    self.picam2.set_controls({"AeExposureMode": controls.AeExposureModeEnum.Short})
                    applied["AeExposureMode"] = "Short"
                except Exception as e:
                    _log(f"[camera] AeExposureMode not applied: {e}")
        except Exception:
            pass
        if EXPOSURE_US is not None:
            try:
                c = {"AeEnable": False, "ExposureTime": int(EXPOSURE_US)}
                if ANALOGUE_GAIN is not None:
                    c["AnalogueGain"] = float(ANALOGUE_GAIN)
                self.picam2.set_controls(c)
                applied.update(c)
            except Exception as e:
                _log(f"[camera] manual exposure not applied: {e}")
        _log(f"[camera] controls applied: {applied or 'defaults (auto exposure)'}")

    @staticmethod
    def _y(arr, size):
        w, h = size
        return np.ascontiguousarray(arr[:h, :w])      # Y plane only, stride padding cropped

    def _loop(self):
        use_req = hasattr(self.picam2, "captured_request")
        while self.running:
            try:
                if use_req:
                    with self.picam2.captured_request() as req:
                        yf = self._y(req.make_array("main"), DECODE_SIZE)
                        yl = self._y(req.make_array("lores"), STREAM_SIZE) if self.have_lores else None
                else:
                    yf = self._y(self.picam2.capture_array("main"), DECODE_SIZE)
                    yl = self._y(self.picam2.capture_array("lores"), STREAM_SIZE) if self.have_lores else None
                if yl is None:
                    yl = cv2.resize(yf, STREAM_SIZE, interpolation=cv2.INTER_AREA)
                self.slot.put(yf, yl)
            except Exception as e:
                _log(f"[camera] capture error: {e}")
                time.sleep(0.05)

    def describe(self):
        try:
            return {"configuration": str(self.picam2.camera_configuration()),
                    "have_lores": self.have_lores}
        except Exception as e:
            return {"error": str(e)}

    def set_focus(self, value):
        self.picam2.set_controls({"LensPosition": value})


class FakeCameraSource:
    """Synthetic frames so the whole pipeline can be tested without hardware."""

    def __init__(self, slot):
        self.slot = slot
        self.t0 = time.time()
        rng = np.random.default_rng(7)
        bg = rng.normal(140, 18, (DECODE_SIZE[1] // 8, DECODE_SIZE[0] // 8)).astype(np.float32)
        self.bg = cv2.resize(bg, DECODE_SIZE, interpolation=cv2.INTER_CUBIC)
        self.qr = self._make_qr(FAKE_TEXT)
        self.running = True
        threading.Thread(target=self._loop, daemon=True).start()

    @staticmethod
    def _make_qr(text):
        return qr_module_matrix(text)

    def _loop(self):
        interval = 1.0 / FAKE_FPS
        N = self.qr.shape[0]
        quiet = 5
        while self.running:
            t = time.time() - self.t0
            frame = self.bg.copy()
            u = (t - FAKE_START_S) / FAKE_DURATION_S
            if 0.0 <= u <= 1.0:
                side = (N + 2 * quiet) * FAKE_QR_PPM
                code = np.pad((1 - self.qr) * 255, quiet, constant_values=255).astype(np.uint8)
                code = cv2.resize(code, (int(round(side)), int(round(side))), interpolation=cv2.INTER_AREA)
                if FAKE_BLUR > 0:
                    code = cv2.GaussianBlur(code, (0, 0), FAKE_BLUR)
                h, w = code.shape
                x = int(-w + u * (DECODE_SIZE[0] + w))          # sweeps left -> right
                y = (DECODE_SIZE[1] - h) // 2
                x0, x1 = max(0, x), min(DECODE_SIZE[0], x + w)
                if x1 > x0:
                    frame[y:y + h, x0:x1] = code[:, x0 - x:x1 - x]
            frame = np.clip(frame + np.random.normal(0, 2.0, frame.shape), 0, 255).astype(np.uint8)
            lores = cv2.resize(frame, STREAM_SIZE, interpolation=cv2.INTER_AREA)
            self.slot.put(frame, lores)
            time.sleep(interval)

    def describe(self):
        return {"fake": True, "ppm": FAKE_QR_PPM, "blur": FAKE_BLUR,
                "start_s": FAKE_START_S, "duration_s": FAKE_DURATION_S}

    def set_focus(self, value):
        raise RuntimeError("fake camera has no focus")


def qr_module_matrix(text):
    """Bare QR module matrix (1 = black, no quiet zone) for `text`.  Works on zxing-cpp 1.x, 2.x and 3.x."""
    QR = zxingcpp.BarcodeFormat.QRCode
    makers = [
        lambda: zxingcpp.write_barcode_to_image(zxingcpp.create_barcode(text, QR), scale=1, add_quiet_zones=False),
        lambda: zxingcpp.write_barcode(QR, text, width=0, height=0, quiet_zone=0),
        lambda: zxingcpp.write_barcode(QR, text, width=0, height=0, margin=0),
    ]
    img = None
    for make in makers:
        try:
            img = np.array(make())
            break
        except Exception:
            continue
    if img is None:
        raise RuntimeError("this zxing-cpp build cannot write QR codes")
    g = img if img.ndim == 2 else img[..., 0]
    b = (g < 128).astype(np.uint8)
    ys, xs = np.where(b)
    b = b[ys.min():ys.max() + 1, xs.min():xs.max() + 1]          # trim any quiet zone
    run = int(np.argmax(b[0] == 0)) or b.shape[1]                 # top-left finder = 7 modules wide
    n = int(round(b.shape[1] / (run / 7.0)))
    idx = ((np.arange(n) + 0.5) * b.shape[1] / n).astype(int)    # sample the centre of every module
    return b[np.ix_(idx, idx)]


# =============================================================================
# QR DECODING + DETECTION STATE
# =============================================================================
_RETURN_ERRORS_OK = True
try:
    zxingcpp.read_barcodes(np.zeros((64, 64), np.uint8), formats=zxingcpp.BarcodeFormat.QRCode,
                           return_errors=True)
except TypeError:
    _RETURN_ERRORS_OK = False
    _log("[qr] WARNING: this zxing-cpp has no return_errors -> 'detected' will equal 'decoded'. "
         "pip install -U zxing-cpp")


def _quad(result):
    p = result.position
    return np.array([[p.top_left.x, p.top_left.y], [p.top_right.x, p.top_right.y],
                     [p.bottom_right.x, p.bottom_right.y], [p.bottom_left.x, p.bottom_left.y]],
                    dtype=np.float32)


def _geometry(q):
    e = [float(np.linalg.norm(q[(i + 1) % 4] - q[i])) for i in range(4)]
    s1, s2 = (e[0] + e[2]) / 2.0, (e[1] + e[3]) / 2.0
    side = (s1 + s2) / 2.0
    ratio = max(s1, s2) / max(min(s1, s2), 1e-6)
    x, y = q[:, 0], q[:, 1]
    area = 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))
    c = q.mean(axis=0)
    return side, ratio, area, (float(c[0]), float(c[1]))


def find_best_candidate(y, frame_area):
    """Return the best QR candidate in a gray frame, or None."""
    kw = dict(formats=zxingcpp.BarcodeFormat.QRCode, try_rotate=False,
              try_downscale=True, try_invert=True)
    if _RETURN_ERRORS_OK:
        kw["return_errors"] = True
    try:
        results = zxingcpp.read_barcodes(y, **kw)
    except Exception:
        return None
    best = None
    for r in results:
        try:
            q = _quad(r)
        except Exception:
            continue
        side, ratio, area, center = _geometry(q)
        decoded = bool(r.valid and r.text)
        if decoded:
            if side < MIN_SIDE_PX_DECODED:
                continue
        else:
            if side < MIN_SIDE_PX_UNDECODED or ratio > MAX_SIDE_RATIO:
                continue
            if area < 0.5 * side * side or area > MAX_AREA_FRACTION * frame_area:
                continue
        cand = {"decoded": decoded, "text": r.text if decoded else None, "corners": q,
                "side_px": side, "ppm": side / QR_MODULES, "center": center}
        if best is None or (cand["decoded"], cand["side_px"]) > (best["decoded"], best["side_px"]):
            best = cand
    return best


class DetectionState:
    def __init__(self):
        self.lock = threading.Lock()
        self.img_w, self.img_h = DECODE_SIZE
        self.decode_fps = 0.0
        self.reset()

    def reset(self):
        with self.lock:
            self.seq = getattr(self, "seq", 0)
            self.det_hist = deque(maxlen=DETECT_WINDOW)
            self.dec_hist = deque(maxlen=DECODE_WINDOW)
            self.detected = False
            self.last_hit_t = None
            self.geom = None
            self.text = None
            self.text_t = None
            self.frame_id = -1
            self.last_cand = None

    def update(self, t, frame_id, cand):
        with self.lock:
            self.frame_id = frame_id
            hit = cand is not None
            self.det_hist.append(hit)
            self.dec_hist.append(cand["text"] if (hit and cand["decoded"]) else None)
            if hit:
                self.last_hit_t = t
                self.geom = cand
                self.last_cand = cand
            now_detected = sum(self.det_hist) >= DETECT_MIN_HITS
            if now_detected and not self.detected:
                self.seq += 1
                _log(f"[qr] DETECTED (seq {self.seq})  side={cand['side_px']:.0f}px  "
                     f"~{cand['ppm']:.1f} px/module  decoded_this_frame={cand['decoded']}")
            self.detected = now_detected
            texts = [x for x in self.dec_hist if x]
            if texts:
                top, n = Counter(texts).most_common(1)[0]
                if n >= DECODE_MIN_HITS and top != self.text:
                    _log(f"[qr] VERIFIED ({n}/{len(self.dec_hist)} frames): '{top}'")
                if n >= DECODE_MIN_HITS:
                    self.text, self.text_t = top, t
            if self.last_hit_t is not None and (t - self.last_hit_t) > CLEAR_AFTER_S:
                self.geom = None
                self.detected = False

    def snapshot(self):
        with self.lock:
            now = time.time()
            g = self.geom
            out = {
                "detected": bool(self.detected),
                "decoded": self.text is not None,
                "text": self.text,
                "timestamp": self.last_hit_t,
                "age_s": (now - self.last_hit_t) if self.last_hit_t else None,
                "text_age_s": (now - self.text_t) if self.text_t else None,
                "seq": self.seq,
                "frame_id": self.frame_id,
                "decode_fps": round(self.decode_fps, 1),
                "server_time": now,
                "img": [self.img_w, self.img_h],
                "center_px": None, "offset": None, "side_px": None, "ppm": None,
                "frame_decoded": None,
            }
            if g is not None:
                cx, cy = g["center"]
                out["center_px"] = [round(cx, 1), round(cy, 1)]
                # normalised offset from image centre: x right +, y DOWN +, range about -1..+1
                out["offset"] = [round((cx - self.img_w / 2) / (self.img_w / 2), 4),
                                 round((cy - self.img_h / 2) / (self.img_h / 2), 4)]
                out["side_px"] = round(g["side_px"], 1)
                out["ppm"] = round(g["ppm"], 2)
                out["frame_decoded"] = g["decoded"]
            return out


# =============================================================================
# WORKERS
# =============================================================================
slot = FrameSlot()
state = DetectionState()
camera = None                       # set in start_pipeline()
overlay = {"cand": None, "t": 0.0}  # latest candidate for drawing (decoder -> streamer)
video_stats = {"stream_fps": 0.0, "decode_fps": 0.0, "frames_decoded": 0}


def decoder_loop():
    last_id = -1
    stamps = deque(maxlen=30)
    frame_area = DECODE_SIZE[0] * DECODE_SIZE[1]
    while True:
        got = slot.wait_new(last_id, timeout=0.5)
        if got is None:
            continue
        fid, t, y_full, _ = got
        last_id = fid
        cand = find_best_candidate(y_full, frame_area)
        overlay["cand"], overlay["t"] = cand, t
        state.update(t, fid, cand)
        stamps.append(time.time())
        if len(stamps) >= 2:
            state.decode_fps = (len(stamps) - 1) / (stamps[-1] - stamps[0])
        video_stats["decode_fps"] = round(state.decode_fps, 1)
        video_stats["frames_decoded"] += 1


class JpegBroadcaster:
    def __init__(self):
        self._cv = threading.Condition()
        self.jpeg = None
        self.jid = 0

    def put(self, data):
        with self._cv:
            self.jpeg = data
            self.jid += 1
            self._cv.notify_all()

    def wait_new(self, last, timeout=1.0):
        with self._cv:
            if self.jid == last:
                self._cv.wait(timeout)
            return (self.jid, self.jpeg) if self.jid != last else (last, None)


broadcaster = JpegBroadcaster()


def stream_loop():
    interval = 1.0 / STREAM_FPS
    params = [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY]
    last_id = -1
    stamps = deque(maxlen=30)
    sx = STREAM_SIZE[0] / DECODE_SIZE[0]
    sy = STREAM_SIZE[1] / DECODE_SIZE[1]
    while True:
        t0 = time.time()
        fid, _, _, y_lo = slot.peek()
        if y_lo is None or fid == last_id:
            time.sleep(0.004)
            continue
        last_id = fid
        bgr = cv2.cvtColor(y_lo, cv2.COLOR_GRAY2BGR)
        cand = overlay["cand"] if (time.time() - overlay["t"]) < 0.5 else None
        if cand is not None:
            pts = (cand["corners"] * np.array([sx, sy], np.float32)).astype(np.int32)
            col = (0, 255, 0) if cand["decoded"] else (0, 255, 255)
            cv2.polylines(bgr, [pts], True, col, 2)
            label = (f"DECODED {cand['text'][:20]}" if cand["decoded"]
                     else f"DETECTED (no decode) ~{cand['ppm']:.1f}px/mod")
            cv2.putText(bgr, label, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
        else:
            cv2.putText(bgr, "Scanning for QR...", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 2)
        cv2.putText(bgr, f"dec {state.decode_fps:.0f}fps  str {video_stats['stream_fps']:.0f}fps",
                    (10, STREAM_SIZE[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        ok, buf = cv2.imencode(".jpg", bgr, params)
        if ok:
            broadcaster.put(buf.tobytes())
            stamps.append(time.time())
            if len(stamps) >= 2:
                video_stats["stream_fps"] = round((len(stamps) - 1) / (stamps[-1] - stamps[0]), 1)
        el = time.time() - t0
        if el < interval:
            time.sleep(interval - el)


def generate_frames():
    last = -1
    while True:
        last, data = broadcaster.wait_new(last, timeout=1.0)
        if data is None:
            continue
        try:
            yield (b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                   + str(len(data)).encode() + b"\r\n\r\n" + data + b"\r\n")
        except (GeneratorExit, BrokenPipeError, ConnectionResetError):
            break


# =============================================================================
# VIDEO / QR APP (port 5001)
# =============================================================================
video_app = Flask("video")


@video_app.after_request
def _cors(resp):
    resp.headers["Access-Control-Allow-Origin"] = "*"
    resp.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    resp.headers["Access-Control-Allow-Headers"] = "*"
    return resp


@video_app.route("/")
def video_index():
    return """
    <html><head><title>Drona Video Feed</title>
    <style>button{padding:10px 15px;margin:5px;font-size:16px;background:#333;color:white;
    border:1px solid #F0A83C;border-radius:5px;cursor:pointer}button:hover{background:#F0A83C;color:black}</style>
    <script>function setFocus(v){fetch('/focus/'+v.toFixed(1)).then(r=>r.text()).then(console.log)}</script></head>
    <body style="margin:0;background:#12181F;text-align:center;">
    <h3 style="color:#F0A83C;font-family:sans-serif;">Drona live feed (QR server)</h3>
    <div style="margin-bottom:15px;">
      <button onclick="setFocus(0.0)">Focus: Infinity</button>
      <button onclick="setFocus(3.0)">Focus: 3.0</button>
      <button onclick="setFocus(7.0)">Focus: 7.0</button>
      <button onclick="setFocus(12.0)">Focus: 12.0</button>
    </div>
    <img id="stream" src="/video" style="max-width:100%;height:auto;border-radius:4px;border:1px solid #333;"
      onerror="setTimeout(function(){document.getElementById('stream').src='/video?t='+Date.now();},800);">
    <p style="color:#aaa;font-family:sans-serif;font-size:13px">
      <a style="color:#F0A83C" href="/latest_decode">/latest_decode</a> &middot;
      <a style="color:#F0A83C" href="/stats">/stats</a> &middot;
      <a style="color:#F0A83C" href="/config">/config</a> &middot;
      <a style="color:#F0A83C" href="/reset">/reset</a></p>
    </body></html>
    """


@video_app.route("/video")
def video():
    r = Response(generate_frames(), mimetype="multipart/x-mixed-replace; boundary=frame")
    r.headers["Cache-Control"] = "no-cache, private, no-store, must-revalidate, max-age=0"
    r.headers["Pragma"] = "no-cache"
    r.headers["Expires"] = "0"
    return r


@video_app.route("/latest_decode")
def latest_decode_route():
    return jsonify(state.snapshot())


@video_app.route("/latest_detection")
def latest_detection_route():
    return jsonify(state.snapshot())


@video_app.route("/reset")
def reset_route():
    state.reset()
    _log("[qr] state reset by client")
    return jsonify({"ok": True})


@video_app.route("/stats")
def stats_route():
    return jsonify(video_stats)


@video_app.route("/config")
def config_route():
    return jsonify({
        "fake_camera": FAKE_CAMERA, "decode_size": DECODE_SIZE, "stream_size": STREAM_SIZE,
        "camera_fps": CAMERA_FPS, "ae_short": AE_SHORT, "exposure_us": EXPOSURE_US,
        "analogue_gain": ANALOGUE_GAIN, "return_errors_supported": _RETURN_ERRORS_OK,
        "qr_modules": QR_MODULES, "detect": f"{DETECT_MIN_HITS}/{DETECT_WINDOW}",
        "verify": f"{DECODE_MIN_HITS}/{DECODE_WINDOW}", "camera": camera.describe() if camera else None,
    })


@video_app.route("/focus/<value>")
def focus_route(value):
    try:
        value = float(value)                    # accepts "0", "3", "7.5" (Flask's <float:> rejected "0")
    except ValueError:
        return f"Bad focus value '{value}'", 400
    try:
        camera.set_focus(value)
        return f"Success: LensPosition set to {value}"
    except Exception as e:
        return (f"Focus not supported on this camera/lens ({e}). "
                "The IMX296 M12 lens is focused by hand on its barrel."), 500


# =============================================================================
# START
# =============================================================================
def start_pipeline():
    global camera
    camera = FakeCameraSource(slot) if FAKE_CAMERA else PiCameraSource(slot)
    threading.Thread(target=decoder_loop, daemon=True).start()
    threading.Thread(target=stream_loop, daemon=True).start()
    _log(f"[camera] {'FAKE' if FAKE_CAMERA else 'Picamera2'} pipeline started: "
         f"decode {DECODE_SIZE}, stream {STREAM_SIZE}")


def run_telemetry():
    telemetry_app.run(host="0.0.0.0", port=TELEMETRY_PORT, threaded=True, use_reloader=False)


def run_video():
    video_app.run(host="0.0.0.0", port=VIDEO_PORT, threaded=True, use_reloader=False)


if __name__ == "__main__":
    start_pipeline()
    threading.Thread(target=update_fake_telemetry, daemon=True).start()
    threading.Thread(target=run_video, daemon=True).start()
    print("=" * 62)
    print("QR video server running:")
    print(f"  Telemetry (SIMULATED): http://0.0.0.0:{TELEMETRY_PORT}/telemetry")
    print(f"  Video:                 http://0.0.0.0:{VIDEO_PORT}/video")
    print(f"  QR state:              http://0.0.0.0:{VIDEO_PORT}/latest_decode")
    print(f"  Camera/config:         http://0.0.0.0:{VIDEO_PORT}/config")
    print("=" * 62)
    run_telemetry()
