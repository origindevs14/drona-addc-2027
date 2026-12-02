#!/usr/bin/env python3
"""
addc_mission_qr_search_decode_rtl.py  (was custom_test15_mission.py)
Team Drona (TKMCE) ADDC mission, ONE process, no separate server.

  arm -> wait 5 s -> takeoff to 5 m -> settle -> fly 10 m forward scanning for the QR
    QR READ on the way        -> RTL
    QR DETECTED (located)     -> BRAKE -> centre over the QR -> hold, pivot (small yaw sweep) and try to decode for CHECK_S
         decoded              -> RTL
         not decoded          -> descend 1 m (4, 3, 2, 1 m), re-centre + same check at each level
         never decoded        -> LAND where it is (ACTION_IF_NOT_DECODED)
    nothing detected at 10 m  -> LAND
  RTL climbs to the autopilot's RTL altitude first (default 15 m!): the script refuses to fly if it is above
  RTL_ALT_MAX_OK_M (set RTL_ALT_M, in metres, on 4.7; RTL_ALT in cm on older firmware).

Replaces custom_test12/13/14.  Camera + QR decoder + MAVLink + (optional) video preview all live in this file,
so there is no HTTP hop and no second program that can be forgotten or crash separately.

Why it is built this way (from the Pixhawk log of the 13 Oct flights):
  * The yaw twist at liftoff (-28..-37 deg) was PHYSICAL (gyro integral == attitude), not an EKF/compass jump,
    and it repeated every flight.  So: heading is captured on the ground and sent as the yaw target in EVERY
    setpoint (the autopilot itself turns the drone back), and the hover timer only counts while the heading is
    within YAW_TOL_DEG.  There is no separate "undo the spin" step (that step added +8..11 deg of its own).
  * Motors 2 and 3 ran ~370 us above motors 1 and 4 and motor 3 sat pinned at max.  The script watches
    SERVO_OUTPUT_RAW, aborts and lands if a motor is pinned, and prints the per-motor averages after each flight.
  * After touchdown the Pixhawk's land detector never fired and the drone stayed armed.  land() now waits for
    the disarm and force-disarms after a confirmed touchdown; if it still cannot, it says so loudly.
  * Pre-flight refuses to start if there is no RC input at all.  The throttle stick position is NOT checked.

QR:
  * Decodes the camera's native 1456x1088 grayscale (no resampling), only while searching (saves the Pi).
  * A QR counts as READ when the same text was decoded in NO_FRAMES frames within QR_WINDOW_S.
  * A located-but-undecoded code gets a second chance (crop, upscale, sharpen).  Locating it twice (DETECT_FRAMES) = DETECTED.
  * Frames around every candidate are saved under flightlogs/<run>/frames/ so you can SEE what the camera saw.

Start order: camera + live feed first; the script then WAITS for you to type FLY. Only after FLY does it connect to
       the flight controller, run the pre-flight checks, arm and fly.

Run:   python3 addc_mission_qr_search_decode_rtl.py --dry-run      (connect + all checks, no arming, no FLY prompt)
       python3 addc_mission_qr_search_decode_rtl.py --camera-test  (camera + decoder + preview only: walk a QR past it)
       python3 addc_mission_qr_search_decode_rtl.py                (the mission; type FLY to arm)
       --allow-high-rtl                                            (fly even if RTL altitude > RTL_ALT_MAX_OK_M)
Video: http://<pi-ip>:5001/   (only encodes JPEGs while a browser is connected)
Offline logic test (no hardware):  python3 sim_addc_mission.py all

FIXED in this version (test-latest)
  * Camera lores fallback opened a SECOND Picamera2 while the first still held the sensor -> "camera busy" crash.
  * A 'Bad AHRS' / 'EKF variance' text sent while still on the ground latched as an alarm and aborted the
    flight seconds after takeoff.  FC alarms now only count while armed (PreArm texts never do).
  * The verify ladder and centring loops could spin forever if position telemetry stopped (no timeout).
    They now abort and land after POSITION_STALE_ABORT_S.
  * Brake trigger: DETECT_FRAMES located frames must now fall within DETECT_WINDOW_S (was: anywhere in
    the whole leg, so two stray false candidates 8 m apart could brake the drone).
  * Centring waited for a QR sighting while the drone was still yawing back from the pivot sweep, so the
    measured offset was rotated by up to PIVOT_DEG.  It now waits until the heading is back on target.
  * LAND that cannot be confirmed is retried; no position after takeoff aborts cleanly; HEARTBEATs from
    other MAVLink systems are ignored; the CSV logger reports its first error instead of failing silently.
"""

import argparse
import csv
import json
import math
import os
import re
import sys
import threading
import time
import traceback
from collections import Counter, deque

import cv2
import numpy as np
import zxingcpp

try:
    from pymavlink import mavutil
except ImportError:
    mavutil = None

# =============================================================================
# CONFIGURATION  -  everything you may want to change is here
# =============================================================================
CONNECTION             = '/dev/ttyAMA0'
BAUD                   = 921600

# --- mission ------------------------------------------------------------------
TAKEOFF_ALT_M          = 5.0
HOVER_S                = 5.0        # time at altitude with heading + position settled, before the leg
FORWARD_DISTANCE_M     = 10.0
FORWARD_SPEED_MPS      = 1.0
END_SEARCH_S           = 6.0        # keep scanning this long at the end point if nothing was detected
WAYPOINT_ACCEPTANCE_M  = 1.0

# --- detect -> brake -> check ladder -> RTL ----------------------------------------
DETECT_FRAMES          = 2          # frames with a located QR (decoded or not) before the drone brakes ...
DETECT_WINDOW_S        = 1.0        # ... all inside this many seconds (stray single false hits don't add up)
BRAKE_SETTLE_MAX_S     = 5.0        # wait at most this long for the speed to fall below BRAKE_SPEED_OK
BRAKE_SPEED_OK         = 0.3        # m/s: "stopped"
VERIFY_ALTS_M          = [5, 4, 3, 2, 1]   # altitudes to try decoding at, in order (first = where it was detected)
CHECK_S                = 6.0        # decode attempt time at each altitude (ends early the moment it is read)
PIVOT_DEG              = 20.0       # yaw sweep during each check: 0 -> +PIVOT -> -PIVOT, then back. 0 = no pivot
LEVEL_ARRIVE_TOL_M     = 0.35       # "arrived at the level" = within this of it ...
LEVEL_ARRIVE_TIMEOUT_S = 25.0       # ... else start the check anyway after this long (logged)
RTL_AFTER_READ         = True       # decoded -> RTL (False = land where it is)
ACTION_IF_NOT_DECODED  = "LAND"     # detected but never decoded down to the lowest level: "LAND" here or "RTL"
CENTER_ENABLE          = True       # after braking and at every level: move so the QR is in the middle of the frame
CAMERA_HFOV_DEG        = 45.6       # horizontal field of view (IMX296 + 6 mm lens = 45.6).  CHECK against your real lens
CAMERA_FORWARD_IMG     = None       # None = measure which image direction is "forward" from the QR's motion during the leg.
                                    # Or force it once you know it: "up" | "down" | "left" | "right" (down-looking camera)
CENTER_MIN_BASELINE_PX = 60         # the QR must move at least this far in the image for the direction measurement
CENTER_TOL_M           = 0.10       # centred = within max(this, 5% of the altitude)
CENTER_MAX_ITERS       = 3
CENTER_MAX_STEP_M      = 2.0        # never move more than this in one correction
CENTER_DAMP            = 0.8        # apply this fraction of the measured offset (scale/axis errors then converge, not overshoot)
CENTER_SETTLE_MAX_S    = 4.0
RTL_ALT_MAX_OK_M       = 8.0        # pre-flight BLOCKS if the autopilot's RTL altitude is above this (default is 15 m!)
RTL_TIMEOUT_S          = 180.0
ALLOW_HIGH_RTL         = False      # set by --allow-high-rtl

# --- QR -------------------------------------------------------------------------
NO_FRAMES              = 2          # <<< frames that must decode the SAME text (within QR_WINDOW_S) to accept it
QR_WINDOW_S            = 1.0
QR_REGEX               = None       # e.g. r"\d{2}" to accept only 2-digit payloads; None = accept anything
QR_MODULES             = 29         # your printed code is ~29 modules (v3); only used for the px/module readout
MIN_SIDE_UNDECODED     = 24         # px; smaller undecoded squares are ignored as noise
MIN_SIDE_DECODED       = 8
MAX_SIDE_RATIO         = 1.8
SAVE_DEBUG_FRAMES      = True
MAX_DEBUG_FRAMES       = 60

# --- camera ---------------------------------------------------------------------
DECODE_SIZE            = (1456, 1088)   # IMX296 native.  (1280, 720) is possible but loses pixels per module.
PREVIEW_SIZE           = (728, 544)
CAMERA_FPS             = 30
CAMERA_BUFFERS         = 2
# Exposure.  EXPOSURE_US = None -> AUTO exposure (adapts to the light; needed at night).  A number -> fixed exposure.
# In flight the drone moves ~1 m/s: long exposures smear the code, so auto mode here PREFERS SHORT exposures + more gain.
EXPOSURE_US            = None           # None = auto.  Fixed example: 5000 (5 ms) together with ANALOGUE_GAIN = 10.0
ANALOGUE_GAIN          = None           # only used with a fixed EXPOSURE_US
AE_SHORT               = True           # auto mode only: prefer short exposures + more gain (less blur, more noise)
EXPOSURE_VALUE         = 1.0            # auto mode only: brightness bias in EV stops (+1 = twice as bright)
PREVIEW                = True
PREVIEW_PORT           = 5001
PREVIEW_FPS            = 12

# --- yaw / hover gate -------------------------------------------------------------
YAW_TOL_DEG            = 3.0        # hover timer only runs while |heading - target| <= this ...
HOVER_MAX_GS           = 0.35       # ... and ground speed <= this (m/s)
HOVER_MAX_S            = 40.0       # give up waiting for the gate after this long
ON_GATE_TIMEOUT        = "continue" # "continue" (log it, fly anyway: path is set by the captured heading) or "land"

# --- safety -----------------------------------------------------------------------
MOTOR_PIN_PWM          = 1945       # SERVO_OUTPUT_RAW at/above this = motor at max (SERVO_MAX 1900..1950 here)
MOTOR_PIN_ABORT_S      = 2.0        # cumulative seconds pinned while hovering -> land
MOTOR_PIN_LEG_S        = 3.0        # continuous seconds pinned during the leg -> land
ALT_ABORT_M            = 2.0        # |altitude - TAKEOFF_ALT_M| beyond this -> land
LEAN_ABORT_DEG         = 30.0
REQUIRE_RC             = True
MIN_SATS               = 10
MAX_HDOP               = 2.0
GPS_WAIT_S             = 90
EKF_REQUIRED_FLAGS     = 1 | 2 | 4 | 8 | 16     # attitude, vel H, vel V, pos H rel, pos H abs
CONFIRM_BEFORE_ARMING  = True
TAKEOFF_TIMEOUT_S      = 35.0
TAKEOFF_REACHED_FRAC   = 0.92
ARM_TO_TAKEOFF_S       = 5.0        # armed -> wait this long (motors idling, countdown printed) -> take off. Pixhawk DISARM_DELAY must be > this (default 10 s)
FORCE_DISARM_AFTER_LAND = True
LAND_LOW_ALT_M         = 0.5        # touchdown = below this, not descending, after the minimum descent time
LAND_DISARM_WAIT_S     = 5.0        # normal auto-disarm gets this long before we force it
LAND_TIMEOUT_S         = 90.0
ALARM_KEYS             = ("Potential Thrust Loss", "Crash", "EKF variance", "Bad AHRS")  # FC STATUSTEXT -> land

POSITION_STALE_ABORT_S = 3.0        # no GLOBAL_POSITION_INT for this long inside any control loop -> land
LOG_DIR                = "flightlogs"
LOG_HZ                 = 10.0

# =============================================================================
# HELPERS
# =============================================================================
_T0 = time.time()
_EV = None


def _log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)
    if _EV:
        try:
            _EV.write(f"{time.time() - _T0:8.2f}  {msg}\n")
            _EV.flush()
        except Exception:
            pass


class MissionAbort(Exception):
    pass


class PilotOverride(Exception):
    pass


def wrap360(a):
    return a % 360.0


def wrap180(a):
    return (a + 180.0) % 360.0 - 180.0


def calculate_destination(lat, lon, heading_deg, dist_m):
    R = 6371000.0
    la, lo, hd, d = math.radians(lat), math.radians(lon), math.radians(heading_deg), dist_m / R
    la2 = math.asin(math.sin(la) * math.cos(d) + math.cos(la) * math.sin(d) * math.cos(hd))
    lo2 = lo + math.atan2(math.sin(hd) * math.sin(d) * math.cos(la), math.cos(d) - math.sin(la) * math.sin(la2))
    return math.degrees(la2), math.degrees(lo2)


def distance_between(lat1, lon1, lat2, lon2):
    R = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = math.radians(lat2 - lat1), math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


# =============================================================================
# CAMERA
# =============================================================================
class FrameSlot:
    """Newest-frame-only mailbox: the camera overwrites, each reader waits for a NEW frame id."""

    def __init__(self):
        self._cv = threading.Condition()
        self.frame_id, self.t, self.y_full, self.y_small, self.meta = -1, 0.0, None, None, {}
        self.fps = 0.0
        self._stamps = deque(maxlen=30)

    def put(self, y_full, y_small, meta=None):
        with self._cv:
            self.frame_id += 1
            self.t = time.time()
            self.y_full, self.y_small = y_full, y_small
            if meta:
                self.meta = meta
            self._stamps.append(self.t)
            if len(self._stamps) > 3:
                self.fps = (len(self._stamps) - 1) / max(self._stamps[-1] - self._stamps[0], 1e-3)
            self._cv.notify_all()

    def wait_new(self, last_id, timeout=0.5):
        with self._cv:
            if self.frame_id == last_id:
                self._cv.wait(timeout)
            if self.frame_id == last_id:
                return None
            return self.frame_id, self.t, self.y_full, self.y_small

    def age(self):
        return (time.time() - self.t) if self.frame_id >= 0 else 1e9


class PiCamera:
    """Picamera2: main = full-res YUV420 (decoder), lores = small (preview).  Only the Y (gray) plane is used."""

    def __init__(self):
        try:
            from picamera2 import Picamera2
        except ImportError:
            raise SystemExit("picamera2 is not installed - this must run on the Pi (the simulator runs anywhere).")
        self.p = Picamera2()
        self.running = False
        self.mode = "?"
        self.limits = {}

    def _read_limits(self):
        try:
            c = self.p.camera_controls
            self.limits = {"exp": (int(c["ExposureTime"][0]), int(c["ExposureTime"][1])),
                           "gain": (float(c["AnalogueGain"][0]), float(c["AnalogueGain"][1])),
                           "ev": (float(c["ExposureValue"][0]), float(c["ExposureValue"][1])) if "ExposureValue" in c else (-8.0, 8.0)}
        except Exception:
            self.limits = {}

    def apply(self, exp_us=None, gain=None, ev=None, short=False):
        """exp_us given -> FIXED exposure (auto off).  exp_us None -> AUTO exposure (optionally Short mode, EV bias).
        Values are clamped to what the sensor supports.  Returns (ok, description)."""
        try:
            if exp_us is not None:
                lo, hi = self.limits.get("exp", (20, 33000))
                hi = min(hi, int(0.97e6 / CAMERA_FPS))             # cannot expose longer than one frame
                ctl = {"AeEnable": False, "ExposureTime": int(min(max(exp_us, lo), hi))}
                if gain is not None:
                    glo, ghi = self.limits.get("gain", (1.0, 16.0))
                    ctl["AnalogueGain"] = float(min(max(gain, glo), ghi))
                desc = f"FIXED {ctl['ExposureTime'] / 1000:.1f} ms" + (f", gain {ctl['AnalogueGain']:.1f}" if "AnalogueGain" in ctl else "")
            else:
                from libcamera import controls
                ctl = {"AeEnable": True, "AeExposureMode": (controls.AeExposureModeEnum.Short if short
                                                            else controls.AeExposureModeEnum.Normal)}
                desc = "AUTO" + (" (short)" if short else "")
                if ev is not None:
                    elo, ehi = self.limits.get("ev", (-8.0, 8.0))
                    ctl["ExposureValue"] = float(min(max(ev, elo), ehi))
                    desc += f" EV{ctl['ExposureValue']:+.1f}"
            self.p.set_controls(ctl)
            self.mode = desc
            return True, desc
        except Exception as e:
            return False, f"not applied: {e}"

    @staticmethod
    def _y(arr, size):
        return np.ascontiguousarray(arr[:size[1], :size[0]])

    def start(self, slot):
        self.slot = slot
        kw = dict(controls={"FrameRate": CAMERA_FPS}, buffer_count=CAMERA_BUFFERS)
        self.have_small = True
        try:
            self.p.configure(self.p.create_video_configuration(
                main={"size": DECODE_SIZE, "format": "YUV420"}, lores={"size": PREVIEW_SIZE, "format": "YUV420"}, **kw))
        except Exception as e:
            _log(f"[camera] no lores stream ({e}); preview will be resized from the main stream")
            self.have_small = False
            # reconfigure the SAME camera object: opening a second Picamera2 fails while this one holds the sensor
            self.p.configure(self.p.create_video_configuration(main={"size": DECODE_SIZE, "format": "YUV420"}, **kw))
        self.p.start()
        self._read_limits()
        ok, desc = self.apply(EXPOSURE_US, ANALOGUE_GAIN, EXPOSURE_VALUE, AE_SHORT)
        _log(f"[camera] started {DECODE_SIZE[0]}x{DECODE_SIZE[1]} @ {CAMERA_FPS} fps, exposure: {desc}  limits: {self.limits or 'unknown'}")
        self.running = True
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        use_req = hasattr(self.p, "captured_request")
        while self.running:
            try:
                meta = {}
                if use_req:
                    with self.p.captured_request() as req:
                        yf = self._y(req.make_array("main"), DECODE_SIZE)
                        ys = self._y(req.make_array("lores"), PREVIEW_SIZE) if self.have_small else None
                        md = req.get_metadata()
                        meta = {"exposure_us": md.get("ExposureTime"), "gain": md.get("AnalogueGain")}
                else:
                    yf = self._y(self.p.capture_array("main"), DECODE_SIZE)
                    ys = self._y(self.p.capture_array("lores"), PREVIEW_SIZE) if self.have_small else None
                if ys is None:
                    ys = cv2.resize(yf, PREVIEW_SIZE, interpolation=cv2.INTER_AREA)
                self.slot.put(yf, ys, meta)
            except Exception as e:
                _log(f"[camera] capture error: {e}")
                time.sleep(0.05)

    def stop(self):
        self.running = False
        try:
            self.p.stop()
            self.p.close()
        except Exception:
            pass


# =============================================================================
# QR DETECTION / DECODING
# =============================================================================
_RET_ERR = True
try:
    zxingcpp.read_barcodes(np.zeros((64, 64), np.uint8), formats=zxingcpp.BarcodeFormat.QRCode, return_errors=True)
except TypeError:
    _RET_ERR = False
    print("WARNING: this zxing-cpp has no return_errors -> cannot see 'located but not decoded' codes. "
          "pip install -U zxing-cpp")


def _zx(img, errors):
    kw = dict(formats=zxingcpp.BarcodeFormat.QRCode, try_rotate=False, try_downscale=True, try_invert=True)
    if errors and _RET_ERR:
        kw["return_errors"] = True
    return zxingcpp.read_barcodes(img, **kw)


def best_candidate(y):
    """Best QR in a gray frame: dict(decoded,text,quad,side,ppm,center) or None."""
    try:
        results = _zx(y, True)
    except Exception:
        return None
    best = None
    for r in results:
        try:
            p = r.position
            q = np.array([[p.top_left.x, p.top_left.y], [p.top_right.x, p.top_right.y],
                          [p.bottom_right.x, p.bottom_right.y], [p.bottom_left.x, p.bottom_left.y]], np.float32)
        except Exception:
            continue
        e = [float(np.linalg.norm(q[(i + 1) % 4] - q[i])) for i in range(4)]
        s1, s2 = (e[0] + e[2]) / 2, (e[1] + e[3]) / 2
        side, ratio = (s1 + s2) / 2, max(s1, s2) / max(min(s1, s2), 1e-6)
        ok = bool(r.valid and r.text)
        if (ok and side < MIN_SIDE_DECODED) or (not ok and (side < MIN_SIDE_UNDECODED or ratio > MAX_SIDE_RATIO)):
            continue
        c = q.mean(axis=0)
        cand = {"decoded": ok, "text": r.text if ok else None, "quad": q, "side": side,
                "ppm": side / QR_MODULES, "center": (float(c[0]), float(c[1]))}
        if best is None or (cand["decoded"], cand["side"]) > (best["decoded"], best["side"]):
            best = cand
    return best


def retry_decode(y, cand):
    """Second chance for a located-but-unreadable code: crop, upscale, (sharpen), decode again."""
    q = cand["quad"]
    (x0, y0), (x1, y1) = q.min(axis=0), q.max(axis=0)
    m = 0.35 * max(x1 - x0, y1 - y0) + 8
    roi = y[int(max(0, y0 - m)):int(min(y.shape[0], y1 + m)), int(max(0, x0 - m)):int(min(y.shape[1], x1 + m))]
    if roi.size == 0:
        return None
    for scale, sharpen in ((2.0, False), (3.0, True)):
        big = cv2.resize(roi, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        if sharpen:
            big = cv2.addWeighted(big, 1.8, cv2.GaussianBlur(big, (0, 0), 2.0), -0.8, 0)
        try:
            for r in _zx(big, False):
                if r.valid and r.text:
                    return r.text
        except Exception:
            pass
    return None


class QRState:
    """Voting: READ = same text decoded in >= NO_FRAMES frames within QR_WINDOW_S."""

    def __init__(self):
        self.lock = threading.Lock()
        self.reset()

    def reset(self):
        with self.lock:
            self.hits = deque()
            self.confirmed = self.confirmed_t = self.cand = self.cand_t = None
            self.n_cand = self.n_dec = self.n_frames = 0
            self.texts = Counter()
            self.track = deque(maxlen=150)      # (frame time, centre x, centre y) of every located code
            self.lvl_ppm = 0.0

    def update(self, t, cand):
        with self.lock:
            self.n_frames += 1
            if cand:
                self.lvl_ppm = max(self.lvl_ppm, cand["ppm"])
                if self.cand_t is None or t - self.cand_t > 1.0:
                    _log(f"[qr] candidate located: ~{cand['ppm']:.1f} px/module, decoded this frame: {cand['decoded']}")
                self.cand, self.cand_t = cand, t
                self.track.append((t, cand["center"][0], cand["center"][1]))
                self.n_cand += 1
                if cand["decoded"] and (QR_REGEX is None or re.fullmatch(QR_REGEX, cand["text"] or "")):
                    self.hits.append((t, cand["text"]))
                    self.n_dec += 1
                    self.texts[cand["text"]] += 1
            while self.hits and t - self.hits[0][0] > QR_WINDOW_S:
                self.hits.popleft()
            if self.confirmed is None and self.hits:
                txt, n = Counter(x for _, x in self.hits).most_common(1)[0]
                if n >= NO_FRAMES:
                    self.confirmed, self.confirmed_t = txt, time.time()
                    _log(f"[qr] *** READ '{txt}' ({n} frames within {QR_WINDOW_S:.1f}s, needed {NO_FRAMES}) ***")

    def snap(self):
        with self.lock:
            return {"frames": self.n_frames, "det": self.n_cand, "dec": self.n_dec, "texts": Counter(self.texts), "ppm": self.lvl_ppm}

    def track_copy(self):
        with self.lock:
            return list(self.track)

    def latest(self):
        with self.lock:
            return self.track[-1] if self.track else None

    def recent_located(self, window_s):
        """How many frames located a QR in the last window_s seconds."""
        now = time.time()
        with self.lock:
            return sum(1 for t, _, _ in self.track if now - t <= window_s)

    def reset_ppm(self):
        with self.lock:
            self.lvl_ppm = 0.0

    def cand_age(self):
        with self.lock:
            return (time.time() - self.cand_t) if self.cand_t else 1e9

    def summary(self):
        with self.lock:
            return {"confirmed": self.confirmed, "cand_frames": self.n_cand, "decoded_frames": self.n_dec,
                    "window_hits": len(self.hits), "ppm": round(self.cand["ppm"], 2) if self.cand else None}


class Decoder(threading.Thread):
    """Decodes the newest full-res frame, but only while .enabled is set."""

    def __init__(self, slot, state, frames_dir=None):
        super().__init__(daemon=True)
        self.slot, self.state, self.frames_dir = slot, state, frames_dir
        self.enabled = threading.Event()
        self.running = True
        self.fps, self._stamps = 0.0, deque(maxlen=30)
        self.last = (0.0, None)           # (frame time, candidate) for the preview overlay
        self.saved, self.last_save = 0, 0.0

    def run(self):
        last = -1
        while self.running:
            item = self.slot.wait_new(last, 0.5)
            if item is None:
                continue
            last, t, yf, _ = item
            if not self.enabled.is_set():
                continue
            cand = best_candidate(yf)
            if cand and not cand["decoded"]:
                txt = retry_decode(yf, cand)
                if txt:
                    cand["decoded"], cand["text"] = True, txt
            self.state.update(t, cand)
            self.last = (t, cand)
            self._stamps.append(time.time())
            if len(self._stamps) > 3:
                self.fps = (len(self._stamps) - 1) / max(self._stamps[-1] - self._stamps[0], 1e-3)
            if cand:
                self._save(yf, t, cand)

    def _save(self, y, t, cand):
        if not (SAVE_DEBUG_FRAMES and self.frames_dir) or self.saved >= MAX_DEBUG_FRAMES:
            return
        if t - self.last_save < 0.3 and not (cand["decoded"] and self.state.confirmed):
            return
        self.last_save = t
        self.saved += 1
        name = f"{time.time() - _T0:07.1f}_{'READ' if cand['decoded'] else 'cand'}_ppm{cand['ppm']:.1f}.jpg"
        try:
            cv2.imwrite(os.path.join(self.frames_dir, name), y, [cv2.IMWRITE_JPEG_QUALITY, 85])
        except Exception:
            pass


# =============================================================================
# VIDEO PREVIEW (optional; encodes only while a browser is connected)
# =============================================================================
def start_preview(slot, decoder, status_fn, cam=None):
    try:
        import logging
        from flask import Flask, Response, jsonify
        logging.getLogger("werkzeug").setLevel(logging.ERROR)
    except ImportError:
        _log("[preview] Flask not installed (pip install flask) -> preview disabled")
        return
    app = Flask(__name__)
    sx = PREVIEW_SIZE[0] / DECODE_SIZE[0]

    def gen():
        last, last_out = -1, 0.0
        while True:
            item = slot.wait_new(last, 1.0)
            if item is None:
                continue
            last, t, _, ys = item
            if time.time() - last_out < 1.0 / PREVIEW_FPS:
                continue
            last_out = time.time()
            img = cv2.cvtColor(ys, cv2.COLOR_GRAY2BGR)
            ct, cand = decoder.last
            if cand is not None and time.time() - ct < 0.5:
                col = (0, 255, 0) if cand["decoded"] else (0, 255, 255)
                cv2.polylines(img, [(cand["quad"] * sx).astype(np.int32)], True, col, 2)
                cv2.putText(img, f"{cand['ppm']:.1f} px/mod", (8, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
            st = status_fn()
            cv2.putText(img, f"{st.get('phase')}  cam {slot.fps:.0f} fps  dec {decoder.fps:.0f} fps", (8, 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            if st.get("qr", {}).get("confirmed"):
                cv2.putText(img, f"READ: {st['qr']['confirmed']}", (8, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
            mean = float(ys.mean())
            tag = (getattr(cam, "mode", "") or "").strip()
            em = slot.meta.get("exposure_us")
            line = f"{tag}  | now {((em or 0) / 1000.0):.1f} ms gain {slot.meta.get('gain') or 0:.1f} | brightness {mean:.0f}/255"
            cv2.putText(img, line, (8, img.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            if mean < 40:
                cv2.putText(img, "TOO DARK - raise exposure/gain or light the QR", (8, img.shape[0] - 34),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            elif mean > 215:
                cv2.putText(img, "TOO BRIGHT - lower exposure/gain", (8, img.shape[0] - 34),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 50])
            if ok:
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n"

    @app.route("/video")
    def video():
        return Response(gen(), mimetype="multipart/x-mixed-replace; boundary=frame")

    @app.route("/status")
    def status():
        return jsonify(status_fn())

    @app.route("/cam")
    def cam_control():
        """/cam?exp=8&gain=10  fixed 8 ms, gain 10     /cam?auto=1&ev=1.5&short=0   auto exposure, +1.5 EV"""
        from flask import request
        if cam is None or not hasattr(cam, "apply"):
            return jsonify({"ok": False, "msg": "no controllable camera"})
        q = request.args
        try:
            if q.get("auto"):
                ok, msg = cam.apply(None, None, float(q.get("ev", EXPOSURE_VALUE)), q.get("short", "0") == "1")
            else:
                ok, msg = cam.apply(float(q["exp"]) * 1000.0, float(q["gain"]) if q.get("gain") else None)
        except Exception as e:
            ok, msg = False, f"bad request: {e}"
        _log(f"[camera] live change from browser: {msg}")
        return jsonify({"ok": ok, "msg": msg})

    @app.route("/")
    def index():
        btn = ("style='padding:10px 14px;margin:4px;font-size:15px;border-radius:8px;border:1px solid #666;"
               "background:#222;color:#fff'")
        return ("<html><body style='margin:0;background:#000;color:#ddd;font-family:sans-serif'>"
                "<img src='/video' style='width:100%;max-width:960px'>"
                "<div style='padding:8px'>Exposure (live, takes effect in about a second):<br>"
                f"<button {btn} onclick=\"c('auto=1&ev=1&short=0')\">Auto +1</button>"
                f"<button {btn} onclick=\"c('auto=1&ev=2&short=0')\">Auto +2 (night)</button>"
                f"<button {btn} onclick=\"c('auto=1&ev=1&short=1')\">Auto short</button>"
                f"<button {btn} onclick=\"c('exp=4&gain=10')\">4 ms g10</button>"
                f"<button {btn} onclick=\"c('exp=8&gain=8')\">8 ms g8</button>"
                f"<button {btn} onclick=\"c('exp=15&gain=8')\">15 ms g8</button>"
                f"<button {btn} onclick=\"c('exp=2&gain=4')\">2 ms g4 (day)</button><br>"
                "<span id=m></span></div>"
                "<script>function c(q){fetch('/cam?'+q).then(r=>r.json()).then(j=>{document.getElementById('m').textContent=j.msg})}"
                "</script></body></html>")

    threading.Thread(target=lambda: app.run(host="0.0.0.0", port=PREVIEW_PORT, threaded=True, use_reloader=False),
                     daemon=True).start()
    _log(f"[preview] http://<pi-ip>:{PREVIEW_PORT}/")


# =============================================================================
# VEHICLE (MAVLink)
# =============================================================================
class Vehicle:
    # (message id, Hz): ATTITUDE, GLOBAL_POSITION_INT, GPS_RAW_INT, SYS_STATUS, VFR_HUD, EKF_STATUS, VIBRATION,
    #                   SERVO_OUTPUT_RAW, RC_CHANNELS
    MSG_HZ = [(30, 20), (33, 10), (24, 2), (1, 1), (74, 5), (193, 2), (241, 2), (36, 10), (65, 5)]

    def __init__(self, conn=None, connection=CONNECTION, baud=BAUD):
        if conn is None:
            if mavutil is None:
                raise RuntimeError("pymavlink not installed")
            _log(f"Connecting to {connection} at {baud} baud...")
            conn = mavutil.mavlink_connection(connection, baud=baud)
        self.conn = conn
        self.cache, self.acks = {}, {}
        self.send_lock = threading.Lock()
        self.running = False
        self.last_hb_t = 0.0
        self.sysid = self.compid = None
        self.phase = "INIT"
        self.yaw_target = None
        self.pilot_override = False
        self.alarm, self.alarm_seen = None, False
        self.statustexts = deque(maxlen=100)
        self.max_lean = 0.0
        self.params = {}
        self.rtl_active = False
        self._mode_names = {}
        self.motor_sum, self.motor_n, self.motor_pinned = [0.0] * 4, 0, [0] * 4   # while hovering / in transit

    def start(self):
        self.conn.wait_heartbeat()
        self.sysid, self.compid = self.conn.target_system, self.conn.target_component
        self._mode_names = {v: k for k, v in self.conn.mode_mapping().items()}
        _log(f"Heartbeat OK (system {self.sysid}, component {self.compid}).")
        self.running, self.last_hb_t = True, time.time()
        threading.Thread(target=self._reader, daemon=True).start()
        M = mavutil.mavlink
        try:
            with self.send_lock:
                self.conn.mav.request_data_stream_send(self.sysid, self.compid, M.MAV_DATA_STREAM_ALL, 4, 1)
        except Exception:
            pass
        for msgid, hz in self.MSG_HZ:
            self.command_long(M.MAV_CMD_SET_MESSAGE_INTERVAL, msgid, int(1e6 / hz))
            time.sleep(0.02)
        t0 = time.time()
        while time.time() - t0 < 6.0:
            if self.get('ATTITUDE') and self.get('GLOBAL_POSITION_INT'):
                return
            time.sleep(0.05)
        raise MissionAbort("No ATTITUDE / GLOBAL_POSITION_INT telemetry after 6 s")

    def stop(self):
        self.running = False

    def _reader(self):
        while self.running:
            try:
                msg = self.conn.recv_match(blocking=True, timeout=0.5)
            except Exception as e:
                if self.running:
                    _log(f"[mav] read error: {e}")
                    time.sleep(0.1)
                continue
            if msg is None or msg.get_type() == 'BAD_DATA':
                continue
            mt, now = msg.get_type(), time.time()
            if mt == 'HEARTBEAT':
                if msg.type == 6 or msg.autopilot == 8:
                    continue
                src = msg.get_srcSystem()
                if src and self.sysid and src != self.sysid:      # another vehicle / system on the same link
                    continue
                self.last_hb_t = now
            elif mt == 'ATTITUDE':
                if self.phase in ("TAKEOFF", "HOVER", "TRANSIT", "SEARCH", "BRAKE", "VERIFY", "HOLD"):
                    self.max_lean = max(self.max_lean, abs(math.degrees(msg.roll)), abs(math.degrees(msg.pitch)))
            elif mt == 'SERVO_OUTPUT_RAW':
                if self.phase in ("HOVER", "TRANSIT", "SEARCH", "BRAKE", "VERIFY", "HOLD"):
                    v = [msg.servo1_raw, msg.servo2_raw, msg.servo3_raw, msg.servo4_raw]
                    self.motor_n += 1
                    for i in range(4):
                        self.motor_sum[i] += v[i]
                        self.motor_pinned[i] += int(v[i] >= MOTOR_PIN_PWM)
            elif mt == 'STATUSTEXT':
                text = (msg.text if isinstance(msg.text, str) else msg.text.decode(errors='ignore')).rstrip('\x00')
                self.statustexts.append((now, text))
                _log(f"[FC] {text}")
                if any(k in text for k in ALARM_KEYS) and self.alarm is None and self.armed() \
                        and not text.startswith("PreArm"):
                    self.alarm = text
            elif mt == 'PARAM_VALUE':
                pid = msg.param_id if isinstance(msg.param_id, str) else bytes(msg.param_id).decode(errors='ignore')
                self.params[pid.rstrip('\x00')] = float(msg.param_value)
            elif mt == 'COMMAND_ACK':
                self.acks[msg.command] = (msg.result, now)
            self.cache[mt] = (msg, now)

    # --- telemetry ------------------------------------------------------------
    def get(self, mtype, max_age=None):
        item = self.cache.get(mtype)
        if not item or (max_age is not None and time.time() - item[1] > max_age):
            return None
        return item[0]

    def wait_msg(self, mtype, timeout):
        t0 = time.time()
        while time.time() - t0 < timeout:
            m = self.get(mtype, 2.0)
            if m:
                return m
            time.sleep(0.05)
        return None

    def link_ok(self):
        return (time.time() - self.last_hb_t) < 3.0

    def mode(self):
        hb = self.get('HEARTBEAT')
        return None if not hb else self._mode_names.get(hb.custom_mode, f"MODE{hb.custom_mode}")

    def armed(self):
        hb = self.get('HEARTBEAT')
        return bool(hb and (hb.base_mode & 128))

    def position(self, max_age=1.0):
        m = self.get('GLOBAL_POSITION_INT', max_age)
        if not m:
            return None
        return {"lat": m.lat / 1e7, "lon": m.lon / 1e7, "alt": m.relative_alt / 1000.0,
                "vd": m.vz / 100.0, "gs": math.hypot(m.vx, m.vy) / 100.0}

    def attitude(self, max_age=1.0):
        m = self.get('ATTITUDE', max_age)
        if not m:
            return None
        return {"roll": math.degrees(m.roll), "pitch": math.degrees(m.pitch), "yaw": wrap360(math.degrees(m.yaw))}

    def motors(self):
        m = self.get('SERVO_OUTPUT_RAW', 1.0)
        return None if not m else [m.servo1_raw, m.servo2_raw, m.servo3_raw, m.servo4_raw]

    def throttle_stick(self):
        m = self.get('RC_CHANNELS', 3.0)
        return None if not m else m.chan3_raw

    # --- commands ---------------------------------------------------------------
    def command_long(self, cmd, *params):
        p = list(params) + [0] * (7 - len(params))
        with self.send_lock:
            self.conn.mav.command_long_send(self.sysid, self.compid, cmd, 0, *p)

    def command_with_ack(self, cmd, *params, timeout=3.0, retries=2):
        for _ in range(retries + 1):
            self.acks.pop(cmd, None)
            self.command_long(cmd, *params)
            t0 = time.time()
            while time.time() - t0 < timeout:
                a = self.acks.get(cmd)
                if a:
                    return a[0]
                time.sleep(0.02)
        return None

    def set_mode(self, name, timeout=6.0):
        mapping = self.conn.mode_mapping()
        if name not in mapping:
            raise MissionAbort(f"Unknown mode {name}")
        t0, last = time.time(), 0.0
        while time.time() - t0 < timeout:
            if time.time() - last > 1.0:
                with self.send_lock:
                    self.conn.mav.set_mode_send(self.sysid, mavutil.mavlink.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED,
                                                mapping[name])
                last = time.time()
            if self.mode() == name:
                _log(f"Mode confirmed: {name}")
                return True
            time.sleep(0.05)
        return False

    def get_param(self, name, timeout=2.0):
        """Read one autopilot parameter (None if it does not exist / no answer)."""
        self.params.pop(name, None)
        for _ in range(2):
            try:
                with self.send_lock:
                    self.conn.mav.param_request_read_send(self.sysid, self.compid, name.encode(), -1)
            except Exception:
                return None
            t0 = time.time()
            while time.time() - t0 < timeout / 2:
                if name in self.params:
                    return self.params[name]
                time.sleep(0.02)
        return None

    def set_speed(self, mps):
        self.command_long(mavutil.mavlink.MAV_CMD_DO_CHANGE_SPEED, 1, mps, -1, 0)

    def goto(self, lat, lon, alt_m, yaw_deg):
        """ONE position setpoint; the yaw target is ALWAYS explicit (never leave heading to the autopilot)."""
        M = mavutil.mavlink
        mask = (M.POSITION_TARGET_TYPEMASK_VX_IGNORE | M.POSITION_TARGET_TYPEMASK_VY_IGNORE |
                M.POSITION_TARGET_TYPEMASK_VZ_IGNORE | M.POSITION_TARGET_TYPEMASK_AX_IGNORE |
                M.POSITION_TARGET_TYPEMASK_AY_IGNORE | M.POSITION_TARGET_TYPEMASK_AZ_IGNORE |
                M.POSITION_TARGET_TYPEMASK_YAW_RATE_IGNORE)
        with self.send_lock:
            self.conn.mav.set_position_target_global_int_send(
                0, self.sysid, self.compid, M.MAV_FRAME_GLOBAL_RELATIVE_ALT_INT, mask,
                int(lat * 1e7), int(lon * 1e7), alt_m, 0, 0, 0, 0, 0, 0, math.radians(wrap360(yaw_deg)), 0)

    def disarm(self, force=False):
        self.command_long(mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM, 0, 21196 if force else 0)

    def check_control(self):
        """Call in every control loop: raises if the pilot/failsafe took over, the link died, or the FC raised an alarm."""
        if not self.link_ok():
            self.pilot_override = True
            raise PilotOverride("MAVLink heartbeat lost")
        m = self.mode()
        if m != 'GUIDED':
            self.pilot_override = True
            raise PilotOverride(f"mode changed to {m} (pilot/failsafe took control)")
        if self.alarm and not self.alarm_seen:
            self.alarm_seen = True
            raise MissionAbort(f"FC alarm: {self.alarm}")


# =============================================================================
# LOGGER
# =============================================================================
class FlightLogger:
    COLS = ["t", "phase", "mode", "armed", "lat", "lon", "alt", "gs", "yaw", "yaw_target", "yaw_err", "roll",
            "pitch", "m1", "m2", "m3", "m4", "rc_thr", "qr_cand_frames", "qr_dec_frames", "qr_window", "qr_read",
            "qr_ppm", "qr_age", "exp_ms", "cam_fps", "dec_fps"]

    def __init__(self, path, veh, slot, decoder, state):
        self.veh, self.slot, self.decoder, self.state = veh, slot, decoder, state
        self.t0, self.running = time.time(), False
        self._f = open(path, "w", newline="")
        self._w = csv.writer(self._f)
        self._w.writerow(self.COLS)

    def start(self):
        self.running = True
        threading.Thread(target=self._loop, daemon=True).start()

    def stop(self):
        self.running = False
        time.sleep(0.25)
        try:
            self._f.close()
        except Exception:
            pass

    def _row(self):
        v, r = self.veh, (lambda x, n=2: "" if x is None else round(x, n))
        p, a, mo = v.position(2.0), v.attitude(2.0), v.motors() or [None] * 4
        s = self.state.summary()
        ya = None if not (a and v.yaw_target is not None) else wrap180(a["yaw"] - v.yaw_target)
        age = self.state.cand_age()
        return [r(time.time() - self.t0), v.phase, v.mode(), int(v.armed()), r(p and p["lat"], 7), r(p and p["lon"], 7),
                r(p and p["alt"]), r(p and p["gs"]), r(a and a["yaw"], 1), r(v.yaw_target, 1), r(ya, 1),
                r(a and a["roll"], 1), r(a and a["pitch"], 1), *mo, v.throttle_stick() or "", s["cand_frames"],
                s["decoded_frames"], s["window_hits"], s["confirmed"] or "", s["ppm"] if s["ppm"] is not None else "",
                r(age) if age < 1e8 else "", r((self.slot.meta.get("exposure_us") or 0) / 1000.0 or None),
                r(self.slot.fps, 1), r(self.decoder.fps, 1)]

    def _loop(self):
        reported = False
        while self.running:
            try:
                self._w.writerow(self._row())
                self._f.flush()
            except Exception as e:
                if not reported:
                    reported = True
                    _log(f"[log] WARNING: flight-log row failed: {type(e).__name__}: {e}")
            time.sleep(1.0 / LOG_HZ)


# =============================================================================
# MISSION STEPS
# =============================================================================
def preflight(veh, slot, decoder, state):
    problems, warns = [], []
    veh.phase = "PREFLIGHT"
    if veh.armed():
        problems.append("Vehicle is ALREADY ARMED")
    # GPS
    t0, ok, gps = time.time(), False, None
    while time.time() - t0 < GPS_WAIT_S:
        gps = veh.get('GPS_RAW_INT', 2.0)
        if gps:
            hdop = None if gps.eph in (0, 65535) else gps.eph / 100.0
            if gps.fix_type >= 3 and gps.satellites_visible >= MIN_SATS and (hdop is None or hdop <= MAX_HDOP):
                ok = True
                break
        time.sleep(0.5)
    if gps:
        _log(f"  GPS: fix {gps.fix_type}, {gps.satellites_visible} sats, HDOP {('%.2f' % (gps.eph / 100.0)) if gps.eph not in (0, 65535) else '?'}")
    if not ok:
        problems.append("GPS not good enough (need 3D fix, enough satellites, low HDOP)")
    # EKF
    ekf = veh.wait_msg('EKF_STATUS_REPORT', 3.0)
    if not ekf:
        problems.append("No EKF_STATUS_REPORT")
    else:
        _log(f"  EKF: flags 0x{ekf.flags:03x}  compass_var {ekf.compass_variance:.2f}")
        if (ekf.flags & EKF_REQUIRED_FLAGS) != EKF_REQUIRED_FLAGS:
            problems.append(f"EKF not ready (flags 0x{ekf.flags:03x})")
        if ekf.compass_variance > 0.5:
            warns.append(f"compass variance {ekf.compass_variance:.2f}")
    # RC + throttle stick
    veh.wait_msg('RC_CHANNELS', 3.0)
    thr = veh.throttle_stick()
    if thr is None or thr in (0, 65535):
        (problems if REQUIRE_RC else warns).append("No RC input seen - a safety pilot could not take over")
    else:
        _log(f"  RC: throttle stick {thr} us (position is NOT checked)")
    # level / battery
    a = veh.attitude()
    if a:
        _log(f"  At rest: roll {a['roll']:+.1f}, pitch {a['pitch']:+.1f} deg")
        if abs(a["roll"]) > 2.0 or abs(a["pitch"]) > 2.0:
            warns.append("airframe reads >2 deg off level at rest: redo accel LEVEL calibration on a level surface")
    ss = veh.wait_msg('SYS_STATUS', 3.0)
    if ss and ss.voltage_battery in (0, 65535):
        warns.append("no battery voltage telemetry (no power module): check the pack with a meter, fly <= 3 min")
    # RTL return altitude: RTL first CLIMBS to this (default 15 m).  The mission ends with an RTL, so it matters.
    rtl_m = veh.get_param("RTL_ALT_M")                       # ArduCopter 4.7+: metres
    if rtl_m is None:
        cm = veh.get_param("RTL_ALT")                        # older firmware: centimetres
        rtl_m = None if cm is None else cm / 100.0
    if rtl_m is None:
        warns.append("could not read RTL_ALT_M / RTL_ALT from the autopilot: check it by hand (default 15 m = RTL climbs to 15 m!)")
    else:
        _log(f"  RTL return altitude: {rtl_m:.1f} m" + ("  (0 = return at the current altitude)" if rtl_m == 0 else ""))
        if rtl_m > RTL_ALT_MAX_OK_M:
            msg = (f"RTL altitude is {rtl_m:.0f} m: after the QR is read the drone would CLIMB to {rtl_m:.0f} m before going home. "
                   f"Set RTL_ALT_M to about 6 (metres; RTL_ALT=600 cm on older firmware), or run with --allow-high-rtl")
            (warns if ALLOW_HIGH_RTL else problems).append(msg)
    # camera + decoder
    t0 = time.time()
    while slot.frame_id < 10 and time.time() - t0 < 8.0:
        time.sleep(0.1)
    if slot.age() > 1.0:
        problems.append("Camera is not delivering frames")
    else:
        state.reset()
        decoder.enabled.set()
        time.sleep(2.0)
        decoder.enabled.clear()
        _log(f"  Camera: {slot.fps:.0f} fps, decoder: {decoder.fps:.0f} fps, exposure "
             f"{(slot.meta.get('exposure_us') or 0) / 1000.0:.1f} ms")
        if decoder.fps < 8:
            warns.append(f"decoder only {decoder.fps:.0f} fps - QR may be missed at speed")
        state.reset()
    for w in warns:
        _log(f"  WARNING: {w}")
    for p in problems:
        _log(f"  BLOCKING: {p}")
    return problems


def ground_heading(veh, seconds=1.0):
    xs, ys = [], []
    t0 = time.time()
    while time.time() - t0 < seconds:
        a = veh.attitude()
        if a:
            xs.append(math.cos(math.radians(a["yaw"])))
            ys.append(math.sin(math.radians(a["yaw"])))
        time.sleep(0.05)
    if not xs:
        raise MissionAbort("No heading available")
    return wrap360(math.degrees(math.atan2(sum(ys), sum(xs))))


def arm(veh):
    _log("Arming...")
    res = veh.command_with_ack(mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM, 1, 0)
    t0 = time.time()
    while time.time() - t0 < 4.0:
        if veh.armed():
            _log("Armed.")
            return
        time.sleep(0.05)
    pre = [t for (tm, t) in veh.statustexts if time.time() - tm < 8]
    raise MissionAbort(f"Arming failed (ACK {res}). FC said: {pre[-3:] if pre else 'nothing'}")


def wait_after_arm(veh):
    """Armed, motors idling: hold ARM_TO_TAKEOFF_S seconds before the takeoff command (countdown in the terminal).
    Aborts if the pilot/failsafe takes over, the link dies, or the FC disarms itself during the wait."""
    veh.phase = "ARMED_WAIT"
    _log(f"Armed. Taking off in {ARM_TO_TAKEOFF_S:.0f} s - motors are spinning, keep clear.")
    t0, last_n = time.time(), None
    while True:
        left = ARM_TO_TAKEOFF_S - (time.time() - t0)
        if left <= 0:
            break
        veh.check_control()
        if not veh.armed():
            raise MissionAbort("Vehicle disarmed itself during the pre-takeoff wait")
        n = int(math.ceil(left))
        if n != last_n:
            _log(f"  takeoff in {n} ...")
            last_n = n
        time.sleep(0.05)
    _log("Takeoff now.")


def takeoff(veh, alt_m):
    veh.phase = "TAKEOFF"
    _log(f"Takeoff to {alt_m:.1f} m (heading target {veh.yaw_target:.1f} deg)...")
    res = veh.command_with_ack(mavutil.mavlink.MAV_CMD_NAV_TAKEOFF, 0, 0, 0, 0, 0, 0, alt_m)
    if res not in (0, 5):
        raise MissionAbort(f"Takeoff rejected (ACK {res})")
    t0, best, best_t, last_print = time.time(), 0.0, time.time(), 0.0
    while time.time() - t0 < TAKEOFF_TIMEOUT_S:
        veh.check_control()
        p = veh.position()
        if p:
            if p["alt"] > best + 0.1:
                best, best_t = p["alt"], time.time()
            if time.time() - last_print > 0.5:
                _log(f"  climbing {p['alt']:.2f} / {alt_m:.1f} m")
                last_print = time.time()
            if p["alt"] >= alt_m * TAKEOFF_REACHED_FRAC:
                return
            if time.time() - best_t > 6.0:
                raise MissionAbort("Not climbing for 6 s (thrust problem?)")
        time.sleep(0.05)
    raise MissionAbort("Takeoff timeout")


def safety_checks(veh, pinned_state, dt, limit_s, continuous, alt_target=None):
    """Altitude / lean / camera / motor-pinned checks shared by hover and leg.  Returns updated pinned_state."""
    p, a, mo = veh.position(), veh.attitude(), veh.motors()
    tgt = TAKEOFF_ALT_M if alt_target is None else alt_target
    if p and abs(p["alt"] - tgt) > ALT_ABORT_M:
        raise MissionAbort(f"Altitude {p['alt']:.1f} m is {abs(p['alt'] - tgt):.1f} m from target {tgt:.1f}")
    if a and max(abs(a["roll"]), abs(a["pitch"])) > LEAN_ABORT_DEG:
        raise MissionAbort(f"Lean {max(abs(a['roll']), abs(a['pitch'])):.0f} deg")
    if mo:
        pinned = max(mo) >= MOTOR_PIN_PWM
        if continuous:
            pinned_state = pinned_state + dt if pinned else 0.0
        elif pinned:
            pinned_state += dt
        if pinned_state > limit_s:
            raise MissionAbort(f"Motor pinned at max ({mo}) - no control authority left")
    return pinned_state


def hover(veh, hold, H):
    """Hold position + heading; HOVER_S only counts while heading AND speed are settled."""
    veh.phase = "HOVER"
    _log(f"Hover: waiting for heading within {YAW_TOL_DEG:.0f} deg of {H:.0f} and speed <= {HOVER_MAX_GS} m/s, "
         f"then {HOVER_S:.0f} s")
    t0, t_ok, last_send, last_print, pinned, last = time.time(), None, 0.0, 0.0, 0.0, time.time()
    while True:
        veh.check_control()
        now = time.time()
        dt, last = now - last, now
        if now - last_send > 1.0:
            veh.goto(hold[0], hold[1], TAKEOFF_ALT_M, H)
            last_send = now
        pinned = safety_checks(veh, pinned, dt, MOTOR_PIN_ABORT_S, continuous=False)
        a, p = veh.attitude(), veh.position()
        if a and p:
            err = wrap180(a["yaw"] - H)
            if abs(err) <= YAW_TOL_DEG and p["gs"] <= HOVER_MAX_GS:
                t_ok = t_ok or now
                if now - t_ok >= HOVER_S:
                    _log(f"Hover complete (heading error {err:+.1f} deg, settled after {now - t0:.1f} s total).")
                    return
            else:
                t_ok = None
            if now - last_print > 1.0:
                _log(f"  hover: yaw err {err:+5.1f} deg, speed {p['gs']:.2f} m/s, timer "
                     f"{(now - t_ok) if t_ok else 0:.1f}/{HOVER_S:.0f} s")
                last_print = now
        if now - t0 > HOVER_MAX_S:
            msg = f"Heading/speed gate not met after {HOVER_MAX_S:.0f} s"
            if ON_GATE_TIMEOUT == "land":
                raise MissionAbort(msg)
            _log(f"WARNING: {msg} - continuing (leg direction comes from the captured heading).")
            return
        time.sleep(0.05)


def fly_leg(veh, state, decoder, hold, H):
    """Fly FORWARD_DISTANCE_M along H scanning.  Returns 'READ' (decoded on the way), 'DETECTED' (a code was located
    DETECT_FRAMES times: brake and verify) or 'ARRIVED' (end point reached and the end search found nothing)."""
    dest = calculate_destination(hold[0], hold[1], H, FORWARD_DISTANCE_M)
    state.reset()
    decoder.enabled.set()
    veh.set_speed(FORWARD_SPEED_MPS)
    veh.phase = "TRANSIT"
    veh.goto(dest[0], dest[1], TAKEOFF_ALT_M, H)
    p = veh.position()
    init = distance_between(p["lat"], p["lon"], dest[0], dest[1]) if p else FORWARD_DISTANCE_M
    timeout = max(30.0, init / FORWARD_SPEED_MPS * 1.8)
    _log(f"Leg: {init:.1f} m at {FORWARD_SPEED_MPS} m/s, scanning.  Detected x{DETECT_FRAMES} -> brake.  Timeout {timeout:.0f} s")
    t0 = last = time.time()
    best, best_t, pinned, last_print = init, time.time(), 0.0, 0.0
    arrived_t = None
    while time.time() - t0 < timeout:
        veh.check_control()
        now = time.time()
        dt, last = now - last, now
        if state.confirmed:
            return "READ"
        if state.recent_located(DETECT_WINDOW_S) >= DETECT_FRAMES:
            return "DETECTED"
        pinned = safety_checks(veh, pinned, dt, MOTOR_PIN_LEG_S, continuous=True)
        if decoder.slot.age() > 2.0:
            raise MissionAbort("Camera stopped delivering frames")
        p = veh.position()
        if p is None:
            raise MissionAbort("Position telemetry stale")
        d = distance_between(p["lat"], p["lon"], dest[0], dest[1])
        if now - last_print > 0.5:
            _log(f"  leg: {d:5.1f} m left | alt {p['alt']:.2f} | gs {p['gs']:.2f} | cam {decoder.slot.fps:.0f}/dec "
                 f"{decoder.fps:.0f} fps | {state.summary()}")
            last_print = now
        if d < WAYPOINT_ACCEPTANCE_M and arrived_t is None:
            arrived_t = now
            veh.phase = "SEARCH"
            _log(f"End point reached; scanning on the spot for up to {END_SEARCH_S:.0f} s.")
            veh.goto(dest[0], dest[1], TAKEOFF_ALT_M, H)
        if arrived_t is not None and now - arrived_t > END_SEARCH_S:
            return "ARRIVED"
        if arrived_t is None:
            if d < best - 0.3:
                best, best_t = d, now
            elif now - best_t > 5.0:
                _log("  no progress for 5 s -> re-sending target")
                veh.goto(dest[0], dest[1], TAKEOFF_ALT_M, H)
                best_t = now
        time.sleep(0.05)
    raise MissionAbort("Leg timeout")


_FWD_IMG = {"up": (0.0, -1.0), "down": (0.0, 1.0), "left": (-1.0, 0.0), "right": (1.0, 0.0)}


def estimate_forward_img(track):
    """Which way is the drone's FORWARD in the image?  The ground (and the QR) moves the OPPOSITE way in the image while the
    drone moves forward, so forward = (first position - last position) of the QR centre.  Returns a unit (x, y) or None."""
    if CAMERA_FORWARD_IMG:
        return _FWD_IMG[CAMERA_FORWARD_IMG], f"forced to '{CAMERA_FORWARD_IMG}' by CAMERA_FORWARD_IMG"
    if len(track) < 4:
        return None, f"only {len(track)} sightings"
    a = np.mean([(x, y) for _, x, y in track[:2]], axis=0)
    b = np.mean([(x, y) for _, x, y in track[-2:]], axis=0)
    d = a - b
    n = float(np.linalg.norm(d))
    if n < CENTER_MIN_BASELINE_PX:
        return None, f"QR moved only {n:.0f} px in the image (need {CENTER_MIN_BASELINE_PX})"
    return (float(d[0] / n), float(d[1] / n)), f"measured from {len(track)} sightings, QR moved {n:.0f} px"


def offset_position(lat, lon, H, fwd_m, right_m):
    la, lo = calculate_destination(lat, lon, H, fwd_m)                 # negative distance = backwards
    return calculate_destination(la, lo, wrap360(H + 90.0), right_m)    # negative = left


def center_on_qr(veh, state, hold, H, alt, fwd_img):
    """Move the hold point over the QR using where the located code sits in the frame; repeat until centred.
    Returns the new hold point (unchanged if the code is not visible or centring is off)."""
    if not CENTER_ENABLE or fwd_img is None:
        return hold
    W, Hh = DECODE_SIZE
    rgt = (-fwd_img[1], fwd_img[0])                    # image direction of the drone's right (unmirrored, down-looking camera)
    pinned, last = 0.0, time.time()
    veh.yaw_target = H
    for it in range(CENTER_MAX_ITERS):
        t0, seen, last_send, aligned_t = time.time(), None, 0.0, None
        while time.time() - t0 < 1.5 + (0.0 if aligned_t else 4.0):   # extra time to finish yawing back first
            veh.check_control()
            now = time.time()
            dt, last = now - last, now
            pinned = safety_checks(veh, pinned, dt, MOTOR_PIN_ABORT_S, continuous=False, alt_target=alt)
            if now - last_send > 0.5:
                veh.goto(hold[0], hold[1], alt, H)
                last_send = now
            a = veh.attitude()
            if aligned_t is None:                      # the image axes only match fwd_img when the nose points at H
                if a and abs(wrap180(a["yaw"] - H)) <= YAW_TOL_DEG + 2.0:
                    aligned_t, t0 = now, now
                time.sleep(0.03)
                continue
            c = state.latest()
            if c and now - c[0] < 0.3 and c[0] > aligned_t:
                seen = c
                break
            time.sleep(0.03)
        if seen is None:
            why = "heading never came back to the target" if aligned_t is None else "QR not visible"
            _log(f"  centring at {alt:g} m: {why} -> leaving the position as it is")
            return hold
        p = veh.position()
        a_now = p["alt"] if p else alt
        ppm_ground = W / (2.0 * max(a_now, 0.3) * math.tan(math.radians(CAMERA_HFOV_DEG / 2.0)))      # image px per metre
        dx, dy = seen[1] - W / 2.0, seen[2] - Hh / 2.0
        f_m = (dx * fwd_img[0] + dy * fwd_img[1]) / ppm_ground
        r_m = (dx * rgt[0] + dy * rgt[1]) / ppm_ground
        dist = math.hypot(f_m, r_m)
        tol = max(CENTER_TOL_M, 0.05 * alt)
        _log(f"  centring {it + 1}/{CENTER_MAX_ITERS} at {a_now:.2f} m: QR is {f_m:+.2f} m forward, {r_m:+.2f} m right of the drone "
             f"({dist:.2f} m off, tolerance {tol:.2f})")
        if dist <= tol:
            return hold
        k = CENTER_DAMP * min(1.0, CENTER_MAX_STEP_M / dist)
        base = (p["lat"], p["lon"]) if p else hold
        hold = offset_position(base[0], base[1], H, f_m * k, r_m * k)
        veh.goto(hold[0], hold[1], alt, H)
        t1, ok_t = time.time(), None
        while time.time() - t1 < CENTER_SETTLE_MAX_S:  # wait until we got there and stopped
            veh.check_control()
            now = time.time()
            dt, last = now - last, now
            pinned = safety_checks(veh, pinned, dt, MOTOR_PIN_ABORT_S, continuous=False, alt_target=alt)
            q = veh.position()
            if q and distance_between(q["lat"], q["lon"], hold[0], hold[1]) < 0.25 and q["gs"] <= BRAKE_SPEED_OK:
                ok_t = ok_t or now
                if now - ok_t >= 0.6:
                    break
            else:
                ok_t = None
            time.sleep(0.05)
    return hold


def brake(veh, H, alt):
    """Stop where we are: command the current position, wait for the speed to drop, return the stopping point."""
    veh.phase = "BRAKE"
    p = veh.position()
    if p is None:
        raise MissionAbort("Position telemetry stale while braking")
    _log(f"QR DETECTED -> BRAKE (speed {p['gs']:.2f} m/s)")
    veh.goto(p["lat"], p["lon"], alt, H)
    t0, last_send, pinned, last = time.time(), time.time(), 0.0, time.time()
    while time.time() - t0 < BRAKE_SETTLE_MAX_S:
        veh.check_control()
        now = time.time()
        dt, last = now - last, now
        pinned = safety_checks(veh, pinned, dt, MOTOR_PIN_LEG_S, continuous=True, alt_target=alt)
        if now - last_send > 0.5:
            veh.goto(p["lat"], p["lon"], alt, H)
            last_send = now
        q = veh.position()
        if q and q["gs"] <= BRAKE_SPEED_OK:
            break
        time.sleep(0.05)
    q = veh.position() or p
    _log(f"  stopped: speed {q['gs']:.2f} m/s after {time.time() - t0:.1f} s")
    veh.goto(q["lat"], q["lon"], alt, H)
    return (q["lat"], q["lon"])


LEVEL_RESULTS = []          # one dict per altitude checked (printed after the flight, also after an abort)


def _verdict(det, dec):
    if dec > 0:
        return "DECODED"
    return "DETECTED only" if det > 0 else "nothing seen"


def check_level(veh, state, decoder, hold, H, alt, fwd_img=None):
    """Go to `alt` over the braking point, settle, then try to decode for CHECK_S seconds (yaw 'pivot' sweep).
    Returns (read, hold): read=True the moment the code is READ; hold = the (possibly re-centred) point over the QR."""
    veh.phase = "VERIFY"
    _log(f"===== CHECK at {alt:g} m =====")
    t0, t_ok, last_send, last_print, pinned, last = time.time(), None, 0.0, 0.0, 0.0, time.time()
    start = snap0 = None
    entry = state.snap()                                  # fallback baseline if the code is read before the counted check starts
    sweep = [0.0, PIVOT_DEG, -PIVOT_DEG] if PIVOT_DEG else [0.0]
    pos_ok_t = time.time()
    while True:
        veh.check_control()
        now = time.time()
        dt, last = now - last, now
        if state.confirmed:
            break
        yaw_cmd = H
        if start is not None:
            seg = min(int((now - start) / (CHECK_S / len(sweep))), len(sweep) - 1)
            yaw_cmd = wrap360(H + sweep[seg])
        veh.yaw_target = yaw_cmd
        if now - last_send > 0.5:
            veh.goto(hold[0], hold[1], alt, yaw_cmd)
            last_send = now
        pinned = safety_checks(veh, pinned, dt, MOTOR_PIN_ABORT_S, continuous=False, alt_target=alt)
        if decoder.slot.age() > 2.0:
            raise MissionAbort("Camera stopped delivering frames")
        p = veh.position()
        if p is None and now - pos_ok_t > POSITION_STALE_ABORT_S:
            raise MissionAbort(f"No position telemetry for {POSITION_STALE_ABORT_S:.0f} s during the check")
        if p:
            pos_ok_t = now
            if start is None:
                if abs(p["alt"] - alt) <= LEVEL_ARRIVE_TOL_M and p["gs"] <= HOVER_MAX_GS:
                    t_ok = t_ok or now
                    if now - t_ok >= 1.0:
                        start = now
                else:
                    t_ok = None
                if start is None and now - t0 > LEVEL_ARRIVE_TIMEOUT_S:
                    _log(f"  WARNING: not settled after {LEVEL_ARRIVE_TIMEOUT_S:.0f} s (alt {p['alt']:.2f}, speed {p['gs']:.2f}) - checking anyway")
                    start = now
                if start is not None:
                    hold = center_on_qr(veh, state, hold, H, alt, fwd_img)     # blocking: ends with the QR centred (or not visible)
                    start = time.time()
                    snap0 = state.snap()
                    state.reset_ppm()
                    _log(f"  at {p['alt']:.2f} m: trying to decode for {CHECK_S:.0f} s" + (f", pivot +-{PIVOT_DEG:g} deg" if PIVOT_DEG else ""))
            else:
                s = state.snap()
                if now - last_print > 1.0:
                    _log(f"  [{alt:g} m] t {now - start:4.1f}/{CHECK_S:.0f}s | alt {p['alt']:.2f} | yaw cmd {yaw_cmd:5.1f} | frames "
                         f"{s['frames'] - snap0['frames']:3d} | DETECTED {s['det'] - snap0['det']:3d} | DECODED {s['dec'] - snap0['dec']:3d}"
                         f" | best {s['ppm']:.1f} px/mod")
                    last_print = now
                if now - start >= CHECK_S:
                    break
        time.sleep(0.05)
    veh.yaw_target = H
    if snap0 is None:                       # read before the counted check started (e.g. while descending / centring)
        snap0 = entry
    s = state.snap()
    texts = s["texts"] - snap0["texts"]
    r = {"alt_m": alt, "frames": s["frames"] - snap0["frames"], "detected": s["det"] - snap0["det"],
         "decoded": s["dec"] - snap0["dec"], "best_ppm": round(s["ppm"], 2),
         "text": (texts.most_common(1)[0][0] if texts else None) or state.confirmed}
    LEVEL_RESULTS.append(r)
    ok = bool(state.confirmed)
    _log(f"  >>> {alt:g} m: {'READ' if ok else _verdict(r['detected'], r['decoded'])} | detected {r['detected']}/{r['frames']} frames"
         f" | decoded {r['decoded']}/{r['frames']} | best {r['best_ppm']} px/mod | text: {r['text']}")
    return ok, hold


def verify_ladder(veh, state, decoder, hold, H, fwd_img=None):
    for alt in VERIFY_ALTS_M:
        ok, hold = check_level(veh, state, decoder, hold, H, alt, fwd_img)
        if ok:
            return True
    _log(f"Not decoded at any of {VERIFY_ALTS_M} m.")
    return False


def print_level_table():
    if not LEVEL_RESULTS:
        return
    _log("================= CHECK RESULTS PER ALTITUDE =================")
    _log(f"{'alt':>5} | {'frames':>6} | {'DETECTED':>14} | {'DECODED':>14} | {'px/mod':>6} | result / text")
    for r in LEVEL_RESULTS:
        f = max(r["frames"], 1)
        _log(f"{r['alt_m']:>4g}m | {r['frames']:>6} | {r['detected']:>5} ({100 * r['detected'] / f:3.0f}%) | "
             f"{r['decoded']:>5} ({100 * r['decoded'] / f:3.0f}%) | {r['best_ppm']:>6} | {_verdict(r['detected'], r['decoded'])}  {r['text'] or ''}")
    _log("==============================================================")


def _wait_down(veh, mode, min_t, timeout):
    """After LAND/RTL was commanded: wait for the disarm, force it after a confirmed touchdown.  True if disarmed."""
    t0, low_since, forced = time.time(), None, False
    while time.time() - t0 < timeout:
        if not veh.link_ok():
            _log(f"!!! Heartbeat lost during {mode}")
            return False
        if veh.mode() != mode:
            _log(f"Mode changed during {mode} (pilot took over) -> stopping.")
            veh.pilot_override = True
            return False
        if not veh.armed():
            _log("Touchdown: disarmed.")
            return True
        p, now = veh.position(2.0), time.time()
        if p and now - t0 >= min_t and p["alt"] < LAND_LOW_ALT_M and abs(p["vd"]) < 0.25:
            low_since = low_since or now
            if now - low_since > LAND_DISARM_WAIT_S and not forced and FORCE_DISARM_AFTER_LAND:
                _log("Touchdown confirmed but the FC did not disarm -> FORCE DISARM.")
                veh.disarm(force=True)
                forced = True
            if forced and now - low_since > LAND_DISARM_WAIT_S + 4.0:
                _log("!!! STILL ARMED after force-disarm.")
                return False
        else:
            low_since = None
        time.sleep(0.2)
    _log(f"!!! {mode} timeout")
    return False


def land(veh, alt_start):
    """LAND, wait for the disarm, force it after a confirmed touchdown.  Returns True if disarmed."""
    veh.phase = "LAND"
    _log("Commanding LAND...")
    if not veh.set_mode('LAND') and not veh.set_mode('LAND'):
        _log("!!! Could not confirm LAND mode after two tries - PILOT: take over and land manually.")
        return False
    return _wait_down(veh, 'LAND', max(3.0, (alt_start or TAKEOFF_ALT_M) / 0.7), LAND_TIMEOUT_S)


def rtl(veh, alt_start):
    """Hand over to the autopilot's RTL (climb to the RTL altitude, fly home, land).  Falls back to LAND if RTL is refused."""
    veh.phase = "RTL"
    _log("Commanding RTL (the autopilot flies home and lands)...")
    veh.rtl_active = True
    if not veh.set_mode('RTL'):
        _log("!!! Could not confirm RTL mode -> LAND here instead")
        veh.rtl_active = False
        return land(veh, alt_start)
    return _wait_down(veh, 'RTL', 3.0, RTL_TIMEOUT_S)


# =============================================================================
# RUN
# =============================================================================
def run(args, veh=None, camera=None):
    global _EV
    stamp = time.strftime('%Y%m%d_%H%M%S')
    run_dir = os.path.join(LOG_DIR, f"addc_mission_{stamp}")
    frames_dir = os.path.join(run_dir, "frames")
    os.makedirs(frames_dir, exist_ok=True)
    _EV = open(os.path.join(run_dir, "events.txt"), "a")
    _log(f"Run folder: {run_dir}")

    slot, state = FrameSlot(), QRState()
    decoder = Decoder(slot, state, frames_dir)
    decoder.start()
    cam = camera or PiCamera()
    summary = {"result": "-", "qr_text": None}
    logger = None
    we_armed = False
    alt_start = TAKEOFF_ALT_M
    status_box = {"veh": None}

    def status():
        v = status_box["veh"]
        return {"phase": v.phase if v else status_box.get("phase", "BOOT"), "qr": state.summary(), "cam_fps": round(slot.fps, 1),
                "dec_fps": round(decoder.fps, 1)}

    try:
        cam.start(slot)
        if PREVIEW and not getattr(args, "no_preview", False):
            start_preview(slot, decoder, status, cam)
        # ---- the feed is live from here; NOTHING flight-related has started yet (no MAVLink link, no pre-flight, no arming) ----
        if CONFIRM_BEFORE_ARMING and not args.yes and not args.dry_run:
            status_box["phase"] = "FEED LIVE - WAITING FOR FLY"
            decoder.enabled.set()                       # decoder runs so the feed shows detections while you aim / light the QR
            print("\n" + "=" * 64)
            print(f" CAMERA FEED IS LIVE:  http://<pi-ip>:{PREVIEW_PORT}/   (check framing, exposure, QR detection)")
            print(" Nothing else has started: no flight-controller link, no pre-flight, no arming.")
            print(" Typing FLY starts: connect -> pre-flight checks -> arm -> takeoff -> mission.")
            print(" Area clear?  Props correct?  Pilot ready?")
            print(" TAKEOVER: raise the throttle to MID first, THEN switch to LOITER (not Stabilize).")
            print("=" * 64)
            answer = input(" Type FLY to start the flight sequence (anything else cancels): ").strip()
            decoder.enabled.clear()
            if answer != "FLY":
                _log("Cancelled before any flight sequence started.")
                summary["result"] = "CANCELLED"
                return 1
            _log("FLY received -> starting flight sequence.")
            status_box["phase"] = "STARTING"
        veh = veh or Vehicle(connection=args.connection, baud=args.baud)
        status_box["veh"] = veh
        veh.start()
        _log("Pre-flight checks...")
        if preflight(veh, slot, decoder, state):
            _log("Pre-flight FAILED -> not arming.")
            summary["result"] = "PREFLIGHT_FAILED"
            return 2
        if args.dry_run:
            _log("DRY RUN: every check passed.  Not arming.")
            summary["result"] = "DRY_RUN_OK"
            return 0

        logger = FlightLogger(os.path.join(run_dir, "flight.csv"), veh, slot, decoder, state)
        logger.start()
        H = ground_heading(veh)
        veh.yaw_target = H
        _log(f"Heading captured on the ground: {H:.1f} deg  (every setpoint will carry this yaw)")
        veh.phase = "ARM"
        if not veh.set_mode('GUIDED'):
            raise MissionAbort("Could not set GUIDED")
        arm(veh)
        we_armed = True
        wait_after_arm(veh)
        takeoff(veh, TAKEOFF_ALT_M)
        p = veh.position()
        if p is None:
            raise MissionAbort("No position telemetry after takeoff")
        hold = (p["lat"], p["lon"])
        alt_start = p["alt"]
        veh.goto(hold[0], hold[1], TAKEOFF_ALT_M, H)
        hover(veh, hold, H)
        res = fly_leg(veh, state, decoder, hold, H)
        if res == "DETECTED":
            stop = brake(veh, H, TAKEOFF_ALT_M)
            fwd_img, why = estimate_forward_img(state.track_copy())
            if fwd_img is None:
                _log(f"  camera forward direction unknown ({why}) -> NOT centring; descending straight down")
            else:
                _log(f"  camera forward direction in the image: ({fwd_img[0]:+.2f}, {fwd_img[1]:+.2f})  [x right, y down; "
                     f"(0,-1) = image UP]  {why}")
                summary["camera_forward_img"] = [round(fwd_img[0], 3), round(fwd_img[1], 3)]
            ok = verify_ladder(veh, state, decoder, stop, H, fwd_img)
            summary["result"] = "QR_READ" if ok else "DETECTED_NOT_DECODED"
        elif res == "READ":
            summary["result"] = "QR_READ"
        else:
            summary["result"] = "ARRIVED_NO_QR"
        decoder.enabled.clear()
        p = veh.position()
        alt_start = p["alt"] if p else alt_start
        if state.confirmed:
            summary["qr_text"], summary["result"] = state.confirmed, "QR_READ"
            _log(f"QR RESULT: '{state.confirmed}'")
            (rtl if RTL_AFTER_READ else land)(veh, alt_start)
        elif summary["result"] == "DETECTED_NOT_DECODED" and ACTION_IF_NOT_DECODED == "RTL":
            rtl(veh, alt_start)
        else:
            _log("No QR decoded on this run." if res != "ARRIVED" else "Nothing detected on this run.")
            land(veh, alt_start)
        return 0

    except PilotOverride as e:
        summary["result"] = "PILOT_OVERRIDE"
        _log(f"[PILOT OVERRIDE] {e}. Script stops commanding; the vehicle is yours.")
        return 3
    except MissionAbort as e:
        summary["result"] = "ABORT"
        _log(f"[ABORT] {e}")
        return 4
    except KeyboardInterrupt:
        summary["result"] = "CTRL_C"
        _log("[Ctrl-C] landing.")
        return 5
    except Exception as e:
        summary["result"] = "ERROR"
        _log(f"[ERROR] {type(e).__name__}: {e}")
        traceback.print_exc()
        return 6
    finally:
        decoder.enabled.clear()
        still_armed = False
        try:
            if veh is not None and we_armed and not veh.pilot_override and veh.armed():
                if veh.rtl_active and veh.mode() == 'RTL':
                    _log("Finalising: RTL still in progress - leaving it running.")
                elif veh.mode() != 'LAND':
                    _log("Finalising: landing.")
                    p = veh.position()
                    land(veh, p["alt"] if p else alt_start)
                else:
                    land(veh, alt_start)
            still_armed = bool(veh is not None and we_armed and veh.armed())
        except Exception as e:
            _log(f"[finally] landing failed: {e}")
        if veh is not None and veh.motor_n:
            avg = [round(s / veh.motor_n) for s in veh.motor_sum]
            pin = [round(100.0 * c / veh.motor_n) for c in veh.motor_pinned]
            _log(f"MOTORS while airborne (avg us M1..M4): {avg}   % of time at max: {pin}")
            summary["motor_avg_us"], summary["motor_pinned_pct"] = avg, pin
            if max(avg) - min(avg) > 250:
                _log("  -> motors are LOPSIDED (>250 us apart): fix balance/props/ESCs before flying again.")
        summary["levels"] = LEVEL_RESULTS
        summary["max_lean_deg"] = round(veh.max_lean, 1) if veh else None
        summary["qr"] = state.summary()
        print_level_table()
        _log("---------------- SUMMARY ----------------")
        for k, v in summary.items():
            _log(f" {k:18s}: {v}")
        _log(f" run folder        : {run_dir}")
        _log("-----------------------------------------")
        if veh is not None and veh.pilot_override:
            _log("Pilot has control - the script has stopped sending commands.")
        elif still_armed:
            _log("!!! THE DRONE IS STILL ARMED. Put the THROTTLE STICK AT MINIMUM before touching any mode switch, "
                 "then disarm (rudder/arm switch) or use the motor-stop switch.")
        try:
            with open(os.path.join(run_dir, "result.json"), "w") as f:
                json.dump(summary, f, indent=2, default=str)
        except Exception:
            pass
        if logger:
            logger.stop()
        if veh is not None:
            veh.stop()
        decoder.running = False
        cam.stop()
        if _EV:
            _EV.close()
            _EV = None


def camera_test(args):
    """Camera + decoder + preview only, no MAVLink: walk a printed QR past the lens and watch the numbers."""
    slot, state = FrameSlot(), QRState()
    decoder = Decoder(slot, state, None)
    decoder.start()
    cam = PiCamera()
    cam.start(slot)
    decoder.enabled.set()
    if PREVIEW and not args.no_preview:
        start_preview(slot, decoder, lambda: {"phase": "CAMERA TEST", "qr": state.summary()}, cam)
    _log(f"Camera test: NO_FRAMES={NO_FRAMES}.  Hold the QR at the flying distance, then move it ~1 m/s. Ctrl-C to stop.")
    try:
        while True:
            time.sleep(1.0)
            s = state.summary()
            _log(f"cam {slot.fps:4.1f} fps | dec {decoder.fps:4.1f} fps | exposure "
                 f"{(slot.meta.get('exposure_us') or 0) / 1000.0:5.1f} ms gain {slot.meta.get('gain')} | "
                 f"candidates {s['cand_frames']} decoded {s['decoded_frames']} | ppm {s['ppm']} | READ: {s['confirmed']}")
            if s["confirmed"]:
                state.reset()
    except KeyboardInterrupt:
        pass
    decoder.running = False
    cam.stop()
    return 0


def main():
    ap = argparse.ArgumentParser(description="Team Drona ADDC mission: takeoff 5 m, forward leg, detect -> brake -> decode ladder -> RTL")
    ap.add_argument("--dry-run", action="store_true", help="all checks incl. camera+decoder, do not arm")
    ap.add_argument("--camera-test", action="store_true", help="camera + decoder + preview only (no flight controller)")
    ap.add_argument("--yes", action="store_true", help="skip the typed FLY confirmation")
    ap.add_argument("--no-preview", action="store_true")
    ap.add_argument("--allow-high-rtl", action="store_true", help="fly even if the autopilot RTL altitude is above RTL_ALT_MAX_OK_M")
    ap.add_argument("--connection", default=CONNECTION)
    ap.add_argument("--baud", type=int, default=BAUD)
    args = ap.parse_args()
    global ALLOW_HIGH_RTL
    ALLOW_HIGH_RTL = args.allow_high_rtl
    print("=" * 64)
    print(" ADDC MISSION -- 5 m, 10 m leg, QR detect -> brake -> check ladder -> RTL")
    print("=" * 64)
    sys.exit(camera_test(args) if args.camera_test else run(args))


if __name__ == "__main__":
    main()
