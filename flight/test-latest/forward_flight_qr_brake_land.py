#!/usr/bin/env python3
"""
forward_flight_qr_brake_land.py          (was custom_test14_flight.py; replaces custom_test13.py)
===============================
3 m takeoff -> yaw check -> 10 m forward GOTO with live QR detection ->
brake -> (optional) centre -> land.

Needs qr_video_server.py running (camera + QR decoder over HTTP).  For the all-in-one version with no
separate server, use addc_mission_qr_search_decode_rtl.py instead.

Run order (two SSH sessions on the Pi):
    1)  python3 qr_video_server.py                                   # camera + QR server
    2a) python3 forward_flight_qr_brake_land.py --dry-run            # bench: telemetry, EKF, battery, QR server
    2b) python3 forward_flight_qr_brake_land.py --qr-axis-test       # bench: check camera->body axis signs
    2c) python3 forward_flight_qr_brake_land.py                      # real flight (asks you to type FLY)
    Offline logic test (no hardware):  python3 sim_forward_flight_qr_brake_land.py baseline

FIXED in this version (test-latest)
  * YawMonitor.recent_rate_dps() read a tuple index that does not exist -> IndexError at the yaw check on
    EVERY flight, so the script always aborted and landed after takeoff, and the CSV logger (which calls the
    same function) silently wrote no rows at all.  Fixed; the logger now reports its first error instead of
    hiding it.
  * HEARTBEATs from another MAVLink system (second GCS/vehicle on the link) could overwrite mode/armed state.
  * LAND that cannot be confirmed is retried instead of leaving the drone hovering in GUIDED.
  * --centre flag to turn on QR centring without editing the file.

WHAT CHANGED vs custom_test13.py  (full explanation in the report)
------------------------------------------------------------------
Yaw
  * Every position/velocity setpoint now carries an EXPLICIT yaw.  In ArduCopter
    Guided mode a setpoint with yaw *ignored* resets the yaw mode to the default
    (WP_YAW_BEHAVIOR) -- so test13's constant send_velocity(0,0,0) spam and its
    yaw-ignored GOTOs were silently cancelling its own CONDITION_YAW and handing
    heading to the autopilot's default behaviour.
  * Physical spin is integrated continuously from takeoff (not in one 5 s window
    that may start after the spin already happened), using ATTITUDE timestamps,
    the true Euler yaw rate, and a ground-learned gyro bias.
  * EKF yaw *jumps* (steps not explained by the gyro) are detected separately,
    so the log tells you whether this is an EKF yaw reset.
  * 5 deg dead-band, 60 deg sanity limit, wait for the vehicle to stop rotating,
    lean monitoring, and the result is VERIFIED instead of sleeping 5 s blindly.
Flight control
  * One background MAVLink reader thread; control loops never block on serial.
  * No setpoint spam: position target sent once (re-sent only if no progress);
    braking uses ONE command type (velocity 0) then ONE position hold -- test13
    alternated velocity and position setpoints at 10 Hz, restarting the
    Guided sub-controller on every message.
  * Pilot-override guard: if the mode leaves GUIDED the script stops commanding
    (test13 would fight the pilot with LAND in its `finally`).
  * `finally` can no longer raise NameError when connect fails.
QR
  * Polls the server from a background thread; flight loop reads a cache.
  * Stale detections can't trigger (test13 used `or` where `and` was needed).
  * After braking it waits for a verified decode, and can optionally centre.
Safety / diagnosis
  * Typed FLY confirmation, GPS/EKF/battery pre-flight gate, --dry-run.
  * CSV flight log (heading, spin, roll/pitch, speed, throttle, vibration,
    battery, QR state) + every autopilot STATUSTEXT, so the next flight explains itself.
"""

import argparse
import csv
import json
import math
import os
import sys
import threading
import time
import urllib.request
from collections import deque

try:
    from pymavlink import mavutil
except ImportError:
    mavutil = None

# =============================================================================
# CONFIGURATION
# =============================================================================
CONNECTION             = '/dev/ttyAMA0'
BAUD                   = 921600

TAKEOFF_ALT_M          = 3.0
FORWARD_DISTANCE_M     = 10.0
FORWARD_SPEED_MPS      = 1.0
WAYPOINT_ACCEPTANCE_M  = 1.0

# --- pre-flight gate ---------------------------------------------------------
CONFIRM_BEFORE_ARMING  = True       # must type FLY (or pass --yes)
MIN_SATS               = 8
MAX_HDOP               = 2.0
MIN_BATT_V             = 10.8       # set to ~3.6 V x cells for your pack
REQUIRE_BATTERY_TELEMETRY = True    # refuse to fly if the FC reads no battery voltage
EKF_REQUIRED_FLAGS     = 1 | 2 | 16 # ATTITUDE | VELOCITY_HORIZ | POS_HORIZ_ABS
COMPASS_VARIANCE_WARN  = 0.5
GPS_WAIT_S             = 90

# --- takeoff / settle --------------------------------------------------------
ARM_TO_TAKEOFF_DELAY_S = 3.0        # test13 used 6 s (DISARM_DELAY is 10 s by default)
TAKEOFF_TIMEOUT_S      = 35.0
TAKEOFF_REACHED_FRAC   = 0.92
POST_TAKEOFF_SETTLE_S  = 4.0

# --- yaw handling ------------------------------------------------------------
HOLD_HEADING           = True       # explicit yaw in EVERY setpoint (strongly recommended)
YAW_CORRECTION_MODE    = "auto"     # "auto" | "log_only" | "off"
YAW_DEADBAND_DEG       = 5.0        # below this: do nothing
YAW_MAX_FIX_DEG        = 60.0       # above this: something is badly wrong -> land
YAW_SETTLED_RATE_DPS   = 2.0
YAW_FIX_TOL_DEG        = 3.0
YAW_FIX_TIMEOUT_S      = 10.0
YAW_JUMP_EVENT_DEG     = 4.0        # one-sample step not explained by gyro = EKF yaw jump
LEAN_ABORT_DEG         = 20.0       # abort the yaw fix if roll/pitch exceeds this
GYRO_BIAS_CAL_S        = 3.0

# --- QR ----------------------------------------------------------------------
QR_BASE_URL            = "http://127.0.0.1:5001"
QR_REQUIRED            = True       # refuse to start if the QR server isn't answering
QR_POLL_HZ             = 15
QR_TRIGGER             = "detect"   # "detect" = brake on located QR, "decode" = only on verified text
QR_MAX_AGE_S           = 0.6        # a hit older than this is stale
QR_LINK_STALE_S        = 0.8        # no server reply for this long = no QR information

# --- brake / acquire / centre -----------------------------------------------
BRAKE_SPEED_MPS        = 0.2
BRAKE_MAX_S            = 3.0
ACQUIRE_TIMEOUT_S      = 8.0
FINAL_HOLD_S           = 1.0
CENTRE_ON_QR           = False      # OFF until you have bench-checked the axis signs (--qr-axis-test)
CAM_HFOV_DEG           = 45.6       # <-- SET FOR YOUR LENS (IMX296: 4mm=64.2, 6mm=45.6, 8mm=34.9)
CAM_IMG_RIGHT_TO_BODY_RIGHT  = +1   # image x increases to the drone's right?  (+1 yes / -1 no)
CAM_IMG_DOWN_TO_BODY_FORWARD = -1   # image y increases (down) toward the drone's tail? (-1 yes / +1 no)
CENTRE_KP              = 0.5        # 1/s
CENTRE_V_MAX           = 0.25       # m/s
CENTRE_TOL_M           = 0.15
CENTRE_STABLE_S        = 1.0
CENTRE_MAX_TRAVEL_M    = 1.5        # give up centring after moving this far in total

LOG_DIR                = "flightlogs"
LOG_HZ                 = 10.0


# =============================================================================
# SMALL HELPERS
# =============================================================================
def _log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def wrap360(a):
    return a % 360.0


def wrap180(a):
    return (a + 180.0) % 360.0 - 180.0


def wrap_pi(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def clamp(x, lo, hi):
    return max(lo, min(hi, x))


def calculate_destination(lat, lon, heading_deg, distance_m):
    R = 6371000.0
    la, lo, hd = math.radians(lat), math.radians(lon), math.radians(heading_deg)
    d = distance_m / R
    la2 = math.asin(math.sin(la) * math.cos(d) + math.cos(la) * math.sin(d) * math.cos(hd))
    lo2 = lo + math.atan2(math.sin(hd) * math.sin(d) * math.cos(la),
                          math.cos(d) - math.sin(la) * math.sin(la2))
    return math.degrees(la2), math.degrees(lo2)


def distance_between(lat1, lon1, lat2, lon2):
    R = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = math.radians(lat2 - lat1), math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


class MissionAbort(Exception):
    """Something is wrong; land (we are still in control)."""


class PilotOverride(Exception):
    """Mode left GUIDED or link lost: stop commanding, do NOT fight the pilot."""


# =============================================================================
# YAW MONITOR  (runs inside the MAVLink reader thread)
# =============================================================================
class YawMonitor:
    """
    Tracks, from ATTITUDE messages only:
      integral  - physical rotation about the vertical axis, integral of the true
                  Euler yaw rate (bias-corrected).  This is what a gyro "sees".
      jump_sum  - sum of EKF yaw STEPS that the gyro does not explain
                  (an EKF yaw reset / compass re-alignment looks exactly like this).
    """

    def __init__(self):
        self.lock = threading.Lock()
        self.bias = 0.0
        self.integral = 0.0
        self.jump_sum = 0.0
        self.events = []                       # (boot_time_s, jump_deg)
        self._prev = None                      # (t_boot, yaw, raw_rate)
        self._rates = deque(maxlen=60)         # (wall_time, rate_rad_s, bias-corrected)
        self.calibrating = False
        self._calib = []

    def on_attitude(self, m):
        t = m.time_boot_ms / 1000.0
        cp = max(math.cos(m.pitch), 0.2)
        rate = (m.pitchspeed * math.sin(m.roll) + m.yawspeed * math.cos(m.roll)) / cp   # Euler yaw rate
        with self.lock:
            if self.calibrating:
                self._calib.append(rate)
            if self._prev is not None:
                pt, py, pr = self._prev
                dt = t - pt
                if 0.0 < dt < 0.5:
                    raw_step = 0.5 * (rate + pr) * dt
                    self.integral += raw_step - self.bias * dt
                    unexplained = wrap_pi(wrap_pi(m.yaw - py) - raw_step)
                    if abs(math.degrees(unexplained)) >= YAW_JUMP_EVENT_DEG:
                        self.jump_sum += unexplained
                        self.events.append((t, math.degrees(unexplained)))
            self._prev = (t, m.yaw, rate)
            self._rates.append((time.time(), rate - self.bias))     # (wall_time, bias-corrected rate)

    def calibrate_bias(self, seconds):
        with self.lock:
            self._calib = []
            self.calibrating = True
        time.sleep(seconds)
        with self.lock:
            self.calibrating = False
            c = self._calib[:]
        if len(c) < 10:
            return None, None
        mean = sum(c) / len(c)
        sd = math.sqrt(sum((x - mean) ** 2 for x in c) / len(c))
        mean_dps, sd_dps = math.degrees(mean), math.degrees(sd)
        if abs(mean_dps) < 0.8 and sd_dps < 1.5:
            with self.lock:
                self.bias = mean
        return mean_dps, sd_dps

    def mark(self):
        with self.lock:
            return (self.integral, self.jump_sum)

    def spin_deg_since(self, mark):
        with self.lock:
            return math.degrees(self.integral - mark[0])

    def jump_deg_since(self, mark):
        with self.lock:
            return math.degrees(self.jump_sum - mark[1])

    def recent_rate_dps(self, window=1.0):
        now = time.time()
        with self.lock:
            r = [x[1] for x in self._rates if now - x[0] <= window]
        return abs(math.degrees(sum(r) / len(r))) if r else float("inf")


# =============================================================================
# VEHICLE  (single reader thread, cached messages, locked sends)
# =============================================================================
class Vehicle:
    MSG_INTERVALS_HZ = [(30, 20), (33, 10), (24, 2), (1, 1), (74, 5), (193, 2), (241, 2), (147, 1)]

    def __init__(self, conn=None, connection=CONNECTION, baud=BAUD):
        if conn is None:
            if mavutil is None:
                raise RuntimeError("pymavlink not installed")
            _log(f"Connecting to {connection} at {baud} baud...")
            conn = mavutil.mavlink_connection(connection, baud=baud)
        self.conn = conn
        self.cache = {}
        self.acks = {}
        self.send_lock = threading.Lock()
        self.yaw = YawMonitor()
        self.running = False
        self.last_hb_t = 0.0
        self.sysid = self.compid = None
        self.phase = "INIT"
        self._mode_names = {}
        self.statustexts = deque(maxlen=200)
        self.max_lean_deg = 0.0
        self.max_vibe = 0.0

    # --- lifecycle ----------------------------------------------------------
    def start(self):
        self.conn.wait_heartbeat()
        self.sysid, self.compid = self.conn.target_system, self.conn.target_component
        self._mode_names = {v: k for k, v in self.conn.mode_mapping().items()}
        _log(f"Heartbeat OK (system {self.sysid}, component {self.compid}).")
        self.running = True
        self.last_hb_t = time.time()
        self.thread = threading.Thread(target=self._reader, daemon=True)
        self.thread.start()
        self._request_streams()
        t0 = time.time()
        while time.time() - t0 < 6.0:
            if self.get('ATTITUDE') and self.get('GLOBAL_POSITION_INT'):
                return
            time.sleep(0.05)
        raise MissionAbort("No ATTITUDE / GLOBAL_POSITION_INT telemetry after 6 s")

    def stop(self):
        self.running = False

    def _request_streams(self):
        M = mavutil.mavlink if mavutil else None
        # legacy stream groups first, then explicit per-message rates (those win)
        try:
            with self.send_lock:
                self.conn.mav.request_data_stream_send(self.sysid, self.compid, M.MAV_DATA_STREAM_ALL, 4, 1)
                self.conn.mav.request_data_stream_send(self.sysid, self.compid, M.MAV_DATA_STREAM_EXTRA1, 20, 1)
                self.conn.mav.request_data_stream_send(self.sysid, self.compid, M.MAV_DATA_STREAM_POSITION, 10, 1)
        except Exception as e:
            _log(f"[mav] legacy stream request failed: {e}")
        for msgid, hz in self.MSG_INTERVALS_HZ:
            self.command_long(M.MAV_CMD_SET_MESSAGE_INTERVAL, msgid, int(1e6 / hz))
            time.sleep(0.02)

    # --- reader thread --------------------------------------------------------
    def _reader(self):
        while self.running:
            try:
                msg = self.conn.recv_match(blocking=True, timeout=0.5)
            except Exception as e:
                if self.running:
                    _log(f"[mav] read error: {e}")
                    time.sleep(0.1)
                continue
            if msg is None:
                continue
            mt = msg.get_type()
            if mt == 'BAD_DATA':
                continue
            now = time.time()
            if mt == 'HEARTBEAT':
                if msg.type == 6 or msg.autopilot == 8:     # GCS / non-autopilot component
                    continue
                src = msg.get_srcSystem()
                if src and self.sysid and src != self.sysid:  # another vehicle / system on the same link
                    continue
                self.last_hb_t = now
            elif mt == 'ATTITUDE':
                self.yaw.on_attitude(msg)
                lean = max(abs(math.degrees(msg.roll)), abs(math.degrees(msg.pitch)))
                if self.phase not in ("INIT", "PREFLIGHT"):
                    self.max_lean_deg = max(self.max_lean_deg, lean)
            elif mt == 'VIBRATION':
                self.max_vibe = max(self.max_vibe, msg.vibration_x, msg.vibration_y, msg.vibration_z)
            elif mt == 'STATUSTEXT':
                text = msg.text if isinstance(msg.text, str) else msg.text.decode(errors='ignore')
                text = text.rstrip('\x00')
                self.statustexts.append((now, text))
                _log(f"[FC] {text}")
            elif mt == 'COMMAND_ACK':
                self.acks[msg.command] = (msg.result, now)
            self.cache[mt] = (msg, now)

    # --- cached telemetry -----------------------------------------------------
    def get(self, mtype, max_age=None):
        item = self.cache.get(mtype)
        if not item:
            return None
        msg, t = item
        if max_age is not None and time.time() - t > max_age:
            return None
        return msg

    def wait_msg(self, mtype, timeout):
        t0 = time.time()
        while time.time() - t0 < timeout:
            m = self.get(mtype, max_age=2.0)
            if m:
                return m
            time.sleep(0.05)
        return None

    def link_ok(self):
        return (time.time() - self.last_hb_t) < 3.0

    def mode(self):
        hb = self.get('HEARTBEAT')
        if not hb:
            return None
        return self._mode_names.get(hb.custom_mode, f"MODE{hb.custom_mode}")

    def armed(self):
        hb = self.get('HEARTBEAT')
        return bool(hb and (hb.base_mode & 128))

    def position(self, max_age=1.0):
        m = self.get('GLOBAL_POSITION_INT', max_age)
        if not m:
            return None
        return {"lat": m.lat / 1e7, "lon": m.lon / 1e7, "alt": m.relative_alt / 1000.0,
                "vn": m.vx / 100.0, "ve": m.vy / 100.0, "vd": m.vz / 100.0,
                "gs": math.hypot(m.vx, m.vy) / 100.0}

    def attitude(self, max_age=1.0):
        m = self.get('ATTITUDE', max_age)
        if not m:
            return None
        return {"roll": math.degrees(m.roll), "pitch": math.degrees(m.pitch),
                "yaw": wrap360(math.degrees(m.yaw))}

    def heading_deg(self):
        a = self.attitude()
        return a["yaw"] if a else None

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

    def set_speed(self, mps):
        self.command_long(mavutil.mavlink.MAV_CMD_DO_CHANGE_SPEED, 1, mps, -1, 0)

    def goto(self, lat, lon, alt_m, yaw_deg=None):
        """Position target (global, relative alt). ONE message; yaw explicit unless None."""
        M = mavutil.mavlink
        mask = (M.POSITION_TARGET_TYPEMASK_VX_IGNORE | M.POSITION_TARGET_TYPEMASK_VY_IGNORE |
                M.POSITION_TARGET_TYPEMASK_VZ_IGNORE | M.POSITION_TARGET_TYPEMASK_AX_IGNORE |
                M.POSITION_TARGET_TYPEMASK_AY_IGNORE | M.POSITION_TARGET_TYPEMASK_AZ_IGNORE |
                M.POSITION_TARGET_TYPEMASK_YAW_RATE_IGNORE)
        yaw = 0.0
        if yaw_deg is None or not HOLD_HEADING:
            mask |= M.POSITION_TARGET_TYPEMASK_YAW_IGNORE
        else:
            yaw = math.radians(wrap360(yaw_deg))
        with self.send_lock:
            self.conn.mav.set_position_target_global_int_send(
                0, self.sysid, self.compid, M.MAV_FRAME_GLOBAL_RELATIVE_ALT_INT, mask,
                int(lat * 1e7), int(lon * 1e7), alt_m, 0, 0, 0, 0, 0, 0, yaw, 0)

    def velocity_ned(self, vn, ve, vd, yaw_deg=None):
        """Velocity target in LOCAL_NED. Needs re-sending (>= 2 Hz) -- Guided times out after GUID_TIMEOUT."""
        M = mavutil.mavlink
        mask = (M.POSITION_TARGET_TYPEMASK_X_IGNORE | M.POSITION_TARGET_TYPEMASK_Y_IGNORE |
                M.POSITION_TARGET_TYPEMASK_Z_IGNORE | M.POSITION_TARGET_TYPEMASK_AX_IGNORE |
                M.POSITION_TARGET_TYPEMASK_AY_IGNORE | M.POSITION_TARGET_TYPEMASK_AZ_IGNORE |
                M.POSITION_TARGET_TYPEMASK_YAW_RATE_IGNORE)
        yaw = 0.0
        if yaw_deg is None or not HOLD_HEADING:
            mask |= M.POSITION_TARGET_TYPEMASK_YAW_IGNORE
        else:
            yaw = math.radians(wrap360(yaw_deg))
        with self.send_lock:
            self.conn.mav.set_position_target_local_ned_send(
                0, self.sysid, self.compid, M.MAV_FRAME_LOCAL_NED, mask,
                0, 0, 0, vn, ve, vd, 0, 0, 0, yaw, 0)

    def check_control(self):
        """Raise if the pilot took over or the link died. Call inside every control loop."""
        if not self.link_ok():
            raise PilotOverride("MAVLink heartbeat lost")
        m = self.mode()
        if m != 'GUIDED':
            raise PilotOverride(f"mode changed to {m} (pilot/failsafe took control)")


# =============================================================================
# QR CLIENT  (background polling; flight loop only reads the cache)
# =============================================================================
class QRClient:
    def __init__(self, base=QR_BASE_URL):
        self.base = base.rstrip('/')
        self.lock = threading.Lock()
        self.state = None
        self.recv_t = 0.0
        self.running = False

    def start(self):
        self.running = True
        threading.Thread(target=self._poll, daemon=True).start()

    def stop(self):
        self.running = False

    def _poll(self):
        interval = 1.0 / QR_POLL_HZ
        while self.running:
            t0 = time.time()
            try:
                with urllib.request.urlopen(self.base + "/latest_decode", timeout=0.4) as r:
                    data = json.loads(r.read().decode("utf-8"))
                with self.lock:
                    self.state, self.recv_t = data, time.time()
            except Exception:
                pass
            dt = time.time() - t0
            if dt < interval:
                time.sleep(interval - dt)

    def wait_first(self, timeout):
        t0 = time.time()
        while time.time() - t0 < timeout:
            if self.latest() is not None:
                return True
            time.sleep(0.05)
        return False

    def latest(self):
        """(state, age_of_hit_now) or None if the server is silent."""
        with self.lock:
            st, rt = self.state, self.recv_t
        if st is None or (time.time() - rt) > QR_LINK_STALE_S:
            return None
        return st

    def hit_age(self):
        st = self.latest()
        if st is None or st.get("age_s") is None:
            return None
        return st["age_s"] + (time.time() - self.recv_t)

    def reset(self):
        try:
            urllib.request.urlopen(self.base + "/reset", timeout=1.0).read()
            return True
        except Exception:
            return False


def qr_hit(qr, since_t, mode=None):
    """True only for a FRESH hit that happened after `since_t`."""
    mode = mode or QR_TRIGGER
    st = qr.latest()
    if st is None:
        return None
    age = qr.hit_age()
    if age is None or age > QR_MAX_AGE_S:
        return None
    if st.get("timestamp") is not None and st["timestamp"] < since_t:
        return None
    if mode == "decode":
        return st if (st.get("decoded") and st.get("text")) else None
    return st if (st.get("detected") or st.get("decoded")) else None


def offset_to_body_m(offset, img, alt_m):
    """Normalised image offset of the QR (x right+, y down+) -> metres in the body frame (forward, right)."""
    dx, dy = offset
    w, h = img
    t = math.tan(math.radians(CAM_HFOV_DEG / 2.0))
    right_img = alt_m * dx * t
    down_img = alt_m * dy * t * (h / w)
    return CAM_IMG_DOWN_TO_BODY_FORWARD * down_img, CAM_IMG_RIGHT_TO_BODY_RIGHT * right_img


# =============================================================================
# FLIGHT LOG
# =============================================================================
class FlightLogger:
    COLS = ["t", "phase", "mode", "armed", "lat", "lon", "rel_alt", "gs", "hdg_ekf", "roll", "pitch",
            "yawrate_dps", "spin_deg", "jump_deg", "throttle", "batt_v", "vibe_x", "vibe_y", "vibe_z",
            "clip", "qr_detected", "qr_decoded", "qr_age", "qr_ppm", "qr_dx", "qr_dy"]

    def __init__(self, veh, qr, mark_getter):
        os.makedirs(LOG_DIR, exist_ok=True)
        stamp = time.strftime('%Y%m%d_%H%M%S')
        self.path = os.path.join(LOG_DIR, f"forward_flight_{stamp}.csv")
        self.evpath = os.path.join(LOG_DIR, f"forward_flight_{stamp}.events.txt")
        self._err_reported = False
        self.veh, self.qr, self.mark_getter = veh, qr, mark_getter
        self.t0 = time.time()
        self.running = False
        self._f = open(self.path, "w", newline="")
        self._w = csv.writer(self._f)
        self._w.writerow(self.COLS)

    def event(self, text):
        with open(self.evpath, "a") as f:
            f.write(f"{time.time() - self.t0:8.2f}  {text}\n")

    def start(self):
        self.running = True
        threading.Thread(target=self._loop, daemon=True).start()

    def stop(self):
        self.running = False
        time.sleep(0.2)
        try:
            self._f.close()
        except Exception:
            pass

    def _loop(self):
        v = self.veh
        while self.running:
            try:
                p, a = v.position(2.0), v.attitude(2.0)
                vh = v.get('VFR_HUD', 3.0)
                ss = v.get('SYS_STATUS', 3.0)
                vb = v.get('VIBRATION', 5.0)
                st = self.qr.latest() if self.qr else None
                mk = self.mark_getter()
                row = [
                    round(time.time() - self.t0, 2), v.phase, v.mode(), int(v.armed()),
                    p and round(p["lat"], 7), p and round(p["lon"], 7), p and round(p["alt"], 2),
                    p and round(p["gs"], 2), a and round(a["yaw"], 1), a and round(a["roll"], 1),
                    a and round(a["pitch"], 1), _finite_or_blank(v.yaw.recent_rate_dps(0.3)),
                    round(v.yaw.spin_deg_since(mk), 2) if mk else "", round(v.yaw.jump_deg_since(mk), 2) if mk else "",
                    vh and vh.throttle, ss and round(ss.voltage_battery / 1000.0, 2),
                    vb and round(vb.vibration_x, 1), vb and round(vb.vibration_y, 1), vb and round(vb.vibration_z, 1),
                    vb and (vb.clipping_0 + vb.clipping_1 + vb.clipping_2),
                    st and int(bool(st.get("detected"))), st and int(bool(st.get("decoded"))),
                    st and st.get("age_s") is not None and round(self.qr.hit_age() or -1, 2) or "",
                    st and st.get("ppm") or "",
                    st and st.get("offset") and st["offset"][0] or "", st and st.get("offset") and st["offset"][1] or "",
                ]
                self._w.writerow(row)
                self._f.flush()
            except Exception as e:
                if not self._err_reported:              # never fail silently again (that hid the IndexError)
                    self._err_reported = True
                    _log(f"[log] WARNING: flight-log row failed: {type(e).__name__}: {e}")
            time.sleep(1.0 / LOG_HZ)


def _finite_or_blank(x, n=2):
    return "" if x is None or x == float("inf") else round(x, n)


# =============================================================================
# MISSION STEPS
# =============================================================================
def preflight(veh, qr):
    """Returns list of blocking problems. Prints a readable status table."""
    problems, warns = [], []
    _log("Pre-flight checks...")

    # GPS
    t0, gps = time.time(), None
    while time.time() - t0 < GPS_WAIT_S:
        gps = veh.get('GPS_RAW_INT', 2.0)
        if gps and gps.fix_type >= 3 and gps.satellites_visible >= MIN_SATS and (gps.eph / 100.0) <= MAX_HDOP:
            break
        time.sleep(0.5)
    if not gps:
        problems.append("No GPS_RAW_INT telemetry")
    else:
        hdop = gps.eph / 100.0 if gps.eph != 65535 else float("nan")
        _log(f"  GPS: fix {gps.fix_type}, {gps.satellites_visible} sats, HDOP {hdop:.2f}")
        if gps.fix_type < 3:
            problems.append("No 3D GPS fix")
        if gps.satellites_visible < MIN_SATS:
            problems.append(f"Only {gps.satellites_visible} satellites (< {MIN_SATS})")
        if hdop == hdop and hdop > MAX_HDOP:
            problems.append(f"HDOP {hdop:.2f} > {MAX_HDOP}")

    # EKF / compass
    ekf = veh.wait_msg('EKF_STATUS_REPORT', 4.0)
    if not ekf:
        warns.append("No EKF_STATUS_REPORT received")
    else:
        _log(f"  EKF: flags 0x{ekf.flags:04x}  vel_var {ekf.velocity_variance:.2f}  "
             f"pos_var {ekf.pos_horiz_variance:.2f}  compass_var {ekf.compass_variance:.2f}")
        if (ekf.flags & EKF_REQUIRED_FLAGS) != EKF_REQUIRED_FLAGS:
            problems.append(f"EKF not healthy (flags 0x{ekf.flags:04x}, need 0x{EKF_REQUIRED_FLAGS:04x})")
        if ekf.compass_variance > COMPASS_VARIANCE_WARN:
            warns.append(f"Compass variance {ekf.compass_variance:.2f} is high -> expect EKF yaw resets / heading drift")

    # Battery
    ss = veh.wait_msg('SYS_STATUS', 3.0)
    if not ss:
        problems.append("No SYS_STATUS (battery) telemetry")
    else:
        v = ss.voltage_battery / 1000.0 if ss.voltage_battery not in (0, 65535) else None
        if v is None:
            msg = "Flight controller reads NO battery voltage (power module missing/broken or BATT_MONITOR=0)"
            (problems if REQUIRE_BATTERY_TELEMETRY else warns).append(msg)
        else:
            _log(f"  Battery: {v:.2f} V, remaining {ss.battery_remaining}%")
            if v < MIN_BATT_V:
                problems.append(f"Battery {v:.2f} V < {MIN_BATT_V} V")

    # QR server
    if qr is not None:
        if qr.wait_first(5.0):
            st = qr.latest()
            _log(f"  QR server: OK  (decode {st.get('decode_fps')} fps)")
        else:
            (problems if QR_REQUIRED else warns).append(f"QR server not answering at {QR_BASE_URL}")

    # recent PreArm complaints
    pre = [t for (tm, t) in veh.statustexts if 'PreArm' in t and time.time() - tm < 30]
    for t in sorted(set(pre)):
        warns.append(t)

    for w in warns:
        _log(f"  WARNING: {w}")
    for p in problems:
        _log(f"  BLOCKING: {p}")
    return problems


def arm(veh):
    _log("Arming motors...")
    res = veh.command_with_ack(mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM, 1, 0)
    t0 = time.time()
    while time.time() - t0 < 4.0:
        if veh.armed():
            _log("Armed.")
            return True
        time.sleep(0.05)
    pre = [t for (tm, t) in veh.statustexts if time.time() - tm < 8]
    _log(f"Arming failed (ACK result {res}). Recent FC messages: {pre[-3:] if pre else 'none'}")
    return False


def takeoff(veh, alt_m):
    _log(f"Commanding takeoff to {alt_m:.1f} m...")
    res = veh.command_with_ack(mavutil.mavlink.MAV_CMD_NAV_TAKEOFF, 0, 0, 0, 0, 0, 0, alt_m)
    if res not in (0, 5):
        raise MissionAbort(f"Takeoff command rejected (ACK result {res})")
    t0, best, best_t = time.time(), 0.0, time.time()
    last_print = 0.0
    while time.time() - t0 < TAKEOFF_TIMEOUT_S:
        veh.check_control()
        p = veh.position()
        if p:
            if p["alt"] > best + 0.1:
                best, best_t = p["alt"], time.time()
            if time.time() - last_print > 0.5:
                _log(f"  Climbing: {p['alt']:.2f} m / {alt_m:.1f} m")
                last_print = time.time()
            if p["alt"] >= alt_m * TAKEOFF_REACHED_FRAC:
                _log(f"Target altitude reached: {p['alt']:.2f} m.")
                return True
            if time.time() - best_t > 6.0:
                raise MissionAbort("Not climbing for 6 s (motors/thrust problem?)")
        time.sleep(0.05)
    raise MissionAbort("Takeoff climb timeout")


def hold_here(veh, H, alt_m=None):
    p = veh.position()
    if p is None:
        raise MissionAbort("No position to hold")
    veh.goto(p["lat"], p["lon"], alt_m if alt_m is not None else TAKEOFF_ALT_M, yaw_deg=H)
    return p


def yaw_check_and_fix(veh, mark, H, logger):
    """Decide whether the airframe really rotated since takeoff, and undo it if so. Returns new target heading."""
    spin = veh.yaw.spin_deg_since(mark)
    jumps = veh.yaw.jump_deg_since(mark)
    rate = veh.yaw.recent_rate_dps(1.0)
    hdg = veh.heading_deg()
    _log("[YAW] ------------------------------------------------------------")
    _log(f"[YAW] physical spin since takeoff (gyro integral): {spin:+.1f} deg")
    _log(f"[YAW] unexplained EKF yaw steps since takeoff   : {jumps:+.1f} deg  "
         f"({len([e for e in veh.yaw.events])} event(s))")
    _log(f"[YAW] EKF heading now {hdg:.1f} deg, target {H:.1f} deg, current yaw rate {rate:.2f} deg/s")
    if abs(spin) >= YAW_DEADBAND_DEG:
        if abs(spin + jumps) <= 6.0 and abs(jumps) >= YAW_DEADBAND_DEG:
            _log("[YAW] signature: EKF YAW RESET (steps cancel the spin). Check compass / mag interference.")
        else:
            _log("[YAW] signature: physical yaw drift without a matching EKF step.")
    logger.event(f"yaw check: spin {spin:+.1f}, jumps {jumps:+.1f}, rate {rate:.2f} dps, "
                 f"ekf_hdg {hdg:.1f}, target {H:.1f}")

    if YAW_CORRECTION_MODE == "off":
        _log("[YAW] correction mode OFF -> not touching heading.")
        return H
    if YAW_CORRECTION_MODE == "log_only":
        _log("[YAW] correction mode LOG_ONLY -> not touching heading.")
        return H
    if abs(spin) <= YAW_DEADBAND_DEG:
        _log(f"[YAW] |spin| <= {YAW_DEADBAND_DEG:.0f} deg dead-band -> NO rotation commanded.")
        return H
    if abs(spin) > YAW_MAX_FIX_DEG:
        raise MissionAbort(f"Airframe spun {spin:+.1f} deg (> {YAW_MAX_FIX_DEG:.0f}); heading not trustworthy -> landing")

    t0 = time.time()
    while veh.yaw.recent_rate_dps(1.0) > YAW_SETTLED_RATE_DPS:
        veh.check_control()
        if time.time() - t0 > 5.0:
            raise MissionAbort("Still rotating after 5 s; refusing to stack another yaw command")
        time.sleep(0.1)

    newH = wrap360(H - spin)
    _log(f"[YAW] undoing {spin:+.1f} deg: target heading {H:.1f} -> {newH:.1f}")
    hold_here(veh, newH)
    t0, stable = time.time(), None
    while time.time() - t0 < YAW_FIX_TIMEOUT_S:
        veh.check_control()
        a = veh.attitude()
        if a:
            if max(abs(a["roll"]), abs(a["pitch"])) > LEAN_ABORT_DEG:
                raise MissionAbort(f"Lean {max(abs(a['roll']), abs(a['pitch'])):.1f} deg during yaw fix")
            err = wrap180(a["yaw"] - newH)
            if abs(err) <= YAW_FIX_TOL_DEG and veh.yaw.recent_rate_dps(0.5) <= YAW_SETTLED_RATE_DPS:
                stable = stable or time.time()
                if time.time() - stable >= 1.0:
                    break
            else:
                stable = None
        time.sleep(0.05)
    else:
        _log("[YAW] WARNING: yaw fix did not settle within timeout.")
    after = veh.yaw.spin_deg_since(mark)
    _log(f"[YAW] after correction: net physical rotation since takeoff = {after:+.1f} deg "
         f"({'OK' if abs(after) <= 2 * YAW_FIX_TOL_DEG else 'NOT restored -- investigate compass'})")
    logger.event(f"yaw fix: new target {newH:.1f}, net rotation after {after:+.1f}")
    return newH


def fly_leg(veh, qr, dest, H, leg_start):
    veh.phase = "TRANSIT"
    veh.set_speed(FORWARD_SPEED_MPS)
    veh.goto(dest[0], dest[1], TAKEOFF_ALT_M, yaw_deg=H)
    p = veh.position()
    init = distance_between(p["lat"], p["lon"], dest[0], dest[1]) if p else FORWARD_DISTANCE_M
    timeout = max(25.0, init / FORWARD_SPEED_MPS * 2.5)
    _log(f"[NAV] Flying {init:.1f} m at {FORWARD_SPEED_MPS:.1f} m/s (timeout {timeout:.0f} s); QR trigger = '{QR_TRIGGER}'")
    t0 = time.time()
    best, best_t, stale_since = init, time.time(), None
    last_print = 0.0
    while time.time() - t0 < timeout:
        veh.check_control()
        hit = qr_hit(qr, leg_start) if qr else None
        if hit:
            p = veh.position() or p
            _log(f"[TRIGGER] QR {'DECODED' if hit.get('decoded') else 'DETECTED'} in transit "
                 f"(~{hit.get('ppm')} px/module, text={hit.get('text')})")
            return "DETECTED", hit
        p = veh.position(max_age=1.0)
        if p is None:
            stale_since = stale_since or time.time()
            if time.time() - stale_since > 2.0:
                raise MissionAbort("Position telemetry stale for 2 s")
        else:
            stale_since = None
            d = distance_between(p["lat"], p["lon"], dest[0], dest[1])
            if time.time() - last_print > 0.5:
                _log(f"  Transit: {d:5.1f} m left | alt {p['alt']:.2f} | gs {p['gs']:.2f} m/s | "
                     f"QR age {qr.hit_age() if qr and qr.hit_age() is not None else '-'}")
                last_print = time.time()
            if d < WAYPOINT_ACCEPTANCE_M:
                _log(f"[NAV] Waypoint reached ({d:.2f} m).")
                return "ARRIVED", None
            if d < best - 0.3:
                best, best_t = d, time.time()
            elif time.time() - best_t > 4.0:
                _log("[NAV] No progress for 4 s -> re-sending target once.")
                veh.goto(dest[0], dest[1], TAKEOFF_ALT_M, yaw_deg=H)
                best_t = time.time()
        time.sleep(0.05)
    _log("[NAV] Transit timeout.")
    return "TIMEOUT", None


def brake(veh, H):
    veh.phase = "BRAKE"
    _log("[BRAKE] zero-velocity command until ground speed drops...")
    t0 = time.time()
    while time.time() - t0 < BRAKE_MAX_S:
        veh.check_control()
        veh.velocity_ned(0.0, 0.0, 0.0, yaw_deg=H)
        p = veh.position()
        if p and p["gs"] < BRAKE_SPEED_MPS and time.time() - t0 > 0.3:
            break
        time.sleep(0.1)
    p = hold_here(veh, H)
    _log(f"[BRAKE] stopped in {time.time() - t0:.1f} s (gs {p['gs']:.2f} m/s). Position hold engaged.")
    return p


def acquire_and_centre(veh, qr, H):
    veh.phase = "ACQUIRE"
    _log(f"[ACQUIRE] waiting up to {ACQUIRE_TIMEOUT_S:.0f} s for a verified decode"
         f"{' while centring' if CENTRE_ON_QR else ''}...")
    t0, text, centred_since, travelled = time.time(), None, None, 0.0
    moving, last_t = False, time.time()
    while time.time() - t0 < ACQUIRE_TIMEOUT_S:
        veh.check_control()
        now = time.time()
        dt, last_t = now - last_t, now
        st = qr.latest() if qr else None
        if st and st.get("decoded") and st.get("text") and (st.get("text_age_s") or 0) < 3.0:
            text = st["text"]
        hit = qr_hit(qr, 0.0, "detect") if qr else None
        if CENTRE_ON_QR and hit and hit.get("offset") and travelled < CENTRE_MAX_TRAVEL_M:
            p = veh.position()
            fwd, right = offset_to_body_m(hit["offset"], hit["img"], p["alt"] if p else TAKEOFF_ALT_M)
            err = math.hypot(fwd, right)
            psi = math.radians(veh.heading_deg() or H)
            if err <= CENTRE_TOL_M:
                centred_since = centred_since or now
                if moving:
                    hold_here(veh, H)
                    moving = False
                if now - centred_since >= CENTRE_STABLE_S and text:
                    _log(f"[CENTRE] centred (err {err:.2f} m) and decoded -> done.")
                    break
            else:
                centred_since = None
                vf = clamp(CENTRE_KP * fwd, -CENTRE_V_MAX, CENTRE_V_MAX)
                vr = clamp(CENTRE_KP * right, -CENTRE_V_MAX, CENTRE_V_MAX)
                vn = vf * math.cos(psi) - vr * math.sin(psi)
                ve = vf * math.sin(psi) + vr * math.cos(psi)
                veh.velocity_ned(vn, ve, 0.0, yaw_deg=H)
                moving = True
                travelled += math.hypot(vf, vr) * dt
        else:
            if moving:
                hold_here(veh, H)
                moving = False
            if text and not CENTRE_ON_QR:
                _log(f"[ACQUIRE] verified decode: '{text}'")
                break
            if CENTRE_ON_QR and travelled >= CENTRE_MAX_TRAVEL_M and text:
                break
        time.sleep(0.1)
    if moving:
        hold_here(veh, H)
    _log(f"[ACQUIRE] result: {text if text else 'NO VERIFIED DECODE'}")
    return text


def land(veh):
    veh.phase = "LAND"
    _log("Commanding LAND mode...")
    if not veh.set_mode('LAND') and not veh.set_mode('LAND', timeout=6.0):
        _log("!!! Could not confirm LAND mode after two tries - PILOT: take over and land manually.")
        return False
    t0, low_since = time.time(), None
    while time.time() - t0 < 90:
        if veh.mode() != 'LAND':
            _log("Mode changed during landing (pilot took over) -> stopping.")
            return False
        p = veh.position(2.0)
        if not veh.armed():
            _log("Touchdown: disarmed.")
            return True
        if p:
            if p["alt"] < 0.20:
                low_since = low_since or time.time()
                if time.time() - low_since > 1.5:
                    _log("Touchdown confirmed.")
                    return True
            else:
                low_since = None
        time.sleep(0.2)
    return False


# =============================================================================
# MAIN
# =============================================================================
def qr_axis_test(qr):
    _log("QR AXIS TEST (no flight). Hold a QR under the camera and move it TOWARD THE DRONE'S NOSE, then to the RIGHT.")
    _log(f"Assuming HFOV {CAM_HFOV_DEG} deg, altitude {TAKEOFF_ALT_M} m.  'fwd' and 'right' must go POSITIVE for those moves.")
    t0 = time.time()
    while time.time() - t0 < 90:
        st = qr.latest()
        if st and st.get("offset") and st.get("age_s") is not None and st["age_s"] < 0.5:
            fwd, right = offset_to_body_m(st["offset"], st["img"], TAKEOFF_ALT_M)
            print(f"\r  QR offset img(x={st['offset'][0]:+.2f}, y={st['offset'][1]:+.2f})  ->  "
                  f"fwd {fwd:+.2f} m   right {right:+.2f} m   ppm {st.get('ppm')}        ", end="", flush=True)
        else:
            print("\r  (no QR in view)                                                      ", end="", flush=True)
        time.sleep(0.1)
    print()


def run(args, veh=None):
    qr = QRClient(args.qr_url)
    qr.start()
    if args.qr_axis_test:
        if not qr.wait_first(5.0):
            _log("QR server not answering.")
        else:
            qr_axis_test(qr)
        qr.stop()
        return 0

    logger = None
    we_armed = False
    pilot_override = False
    mark_box = {"m": None}
    summary = {}
    try:
        veh = veh or Vehicle(connection=args.connection, baud=args.baud)
        veh.start()
        problems = preflight(veh, qr)
        if problems:
            _log("Pre-flight FAILED -> not arming.")
            return 2
        if args.dry_run:
            _log("DRY RUN complete: all pre-flight checks passed. Not arming.")
            return 0

        logger = FlightLogger(veh, qr, lambda: mark_box["m"])
        logger.start()
        _log(f"Flight log: {logger.path}")

        if CONFIRM_BEFORE_ARMING and not args.yes:
            print("\n" + "=" * 62)
            print(f" About to ARM and fly: takeoff {TAKEOFF_ALT_M} m, forward {FORWARD_DISTANCE_M} m.")
            print(" Area clear? Props on correctly? Safety pilot ready with mode switch?")
            print("=" * 62)
            if input(" Type FLY to continue: ").strip() != "FLY":
                _log("Cancelled.")
                return 1

        mean, sd = veh.yaw.calibrate_bias(GYRO_BIAS_CAL_S)
        if mean is None:
            _log("[YAW] bias calibration: no data (continuing with 0).")
        else:
            _log(f"[YAW] ground gyro check: mean {mean:+.2f} deg/s, sd {sd:.2f} deg/s "
                 f"({'bias applied' if abs(mean) < 0.8 and sd < 1.5 else 'ignored - vehicle not still?'})")

        veh.phase = "ARM"
        if not veh.set_mode('GUIDED'):
            raise MissionAbort("Could not set GUIDED mode")
        qr.reset()
        H = veh.heading_deg()
        if H is None:
            raise MissionAbort("No heading telemetry")
        _log(f"Reference heading at arming: {H:.1f} deg")
        if not arm(veh):
            raise MissionAbort("Arming failed")
        we_armed = True
        t0 = time.time()
        while time.time() - t0 < ARM_TO_TAKEOFF_DELAY_S:
            veh.check_control()
            time.sleep(0.1)

        veh.phase = "TAKEOFF"
        mark_box["m"] = veh.yaw.mark()
        takeoff(veh, TAKEOFF_ALT_M)

        veh.phase = "SETTLE"
        hold_here(veh, H)
        t0 = time.time()
        while time.time() - t0 < POST_TAKEOFF_SETTLE_S:
            veh.check_control()
            time.sleep(0.1)

        veh.phase = "YAW_CHECK"
        H = yaw_check_and_fix(veh, mark_box["m"], H, logger)

        p = veh.position()
        if p is None:
            raise MissionAbort("No GPS position after takeoff")
        dest = calculate_destination(p["lat"], p["lon"], H, FORWARD_DISTANCE_M)
        _log(f"[MISSION] start lat {p['lat']:.7f} lon {p['lon']:.7f} alt {p['alt']:.2f}  heading {H:.1f}")
        _log(f"[MISSION] target lat {dest[0]:.7f} lon {dest[1]:.7f}  ({FORWARD_DISTANCE_M:.1f} m ahead)")

        qr.reset()
        leg_start = time.time()
        status, hit = fly_leg(veh, qr, dest, H, leg_start)
        summary["leg"] = status
        if status == "DETECTED":
            brake(veh, H)
            summary["qr_text"] = acquire_and_centre(veh, qr, H)
        else:
            _log(f"Transit finished with '{status}' (no QR). Holding {FINAL_HOLD_S:.0f}s then landing.")
        t0 = time.time()
        while time.time() - t0 < FINAL_HOLD_S:
            veh.check_control()
            time.sleep(0.1)
        land(veh)
        return 0

    except PilotOverride as e:
        pilot_override = True
        _log(f"[PILOT OVERRIDE] {e}. Script stops commanding; vehicle is yours.")
        return 3
    except MissionAbort as e:
        _log(f"[ABORT] {e}")
        return 4
    except KeyboardInterrupt:
        _log("[WARNING] Ctrl-C -> landing.")
        return 5
    except Exception as e:
        _log(f"[ERROR] {type(e).__name__}: {e}")
        return 6
    finally:
        try:
            if veh is not None and we_armed and not pilot_override and veh.armed() and veh.mode() != 'LAND':
                _log("Finalising: commanding LAND.")
                land(veh)
        except Exception as e:
            _log(f"[finally] landing attempt failed: {e}")
        if veh is not None:
            try:
                n_ev = len(veh.yaw.events)
                _log("---------------- SUMMARY ----------------")
                _log(f" leg result       : {summary.get('leg', '-')}")
                _log(f" QR text          : {summary.get('qr_text', '-')}")
                _log(f" max lean         : {veh.max_lean_deg:.1f} deg")
                _log(f" max vibration    : {veh.max_vibe:.1f} m/s^2")
                _log(f" EKF yaw steps    : {n_ev}")
                _log("-----------------------------------------")
            except Exception:
                pass
            veh.stop()
        qr.stop()
        if logger:
            logger.stop()
            _log(f"Log saved: {logger.path}")


def main():
    ap = argparse.ArgumentParser(description="Team Drona: takeoff, forward GOTO with QR detect, brake, land "
                                             "(needs qr_video_server.py running)")
    ap.add_argument("--dry-run", action="store_true", help="run all pre-flight checks, do not arm")
    ap.add_argument("--yes", action="store_true", help="skip the typed FLY confirmation")
    ap.add_argument("--qr-axis-test", action="store_true", help="bench test of camera->body axis signs (no MAVLink)")
    ap.add_argument("--connection", default=CONNECTION)
    ap.add_argument("--baud", type=int, default=BAUD)
    ap.add_argument("--qr-url", default=QR_BASE_URL)
    ap.add_argument("--centre", action="store_true", help="centre over the QR after braking (bench-check --qr-axis-test first)")
    args = ap.parse_args()
    global CENTRE_ON_QR
    CENTRE_ON_QR = CENTRE_ON_QR or args.centre
    print("=" * 62)
    print(" FORWARD FLIGHT -- takeoff / yaw check / forward GOTO / QR brake / land")
    print("=" * 62)
    sys.exit(run(args))


if __name__ == "__main__":
    main()
