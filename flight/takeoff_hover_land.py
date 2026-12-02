"""
takeoff_hover_land.py
=====================
STANDALONE SCRIPT.  Copy this one file to the Pi and run it:

    python3 takeoff_hover_land.py --dry-run          # every check, nothing arms
    python3 takeoff_hover_land.py                    # asks you to type FLY, then flies
    python3 takeoff_hover_land.py --alt 1.5 --hover 8

What it does:  checks the drone -> GUIDED -> arm -> 5 s countdown -> takeoff -> hover -> LAND -> disarm.
Then it prints how well the drone held still (height, drift, heading, motors), so a first hover test
gives you numbers and not just "it looked fine".  Needs only:  pip install --break-system-packages pymavlink

Safety rules it follows (same as the mission scripts):
  * You must type FLY before anything arms.
  * Pilot always wins: if the flight mode is ever not GUIDED, the script stops commanding and does NOT fight you.
    Take over with LOITER or ALT_HOLD (throttle stick at MID first), never Stabilize.
  * Every wait has a timeout; stale telemetry aborts; heartbeat lost = stop commanding.
  * Aborts and lands if: altitude is more than ALT_ABORT_M from target, lean > LEAN_ABORT_DEG, a motor sits at
    max for too long, the autopilot reports a thrust loss / crash alarm, or the climb stalls.
  * Ctrl+C = LAND (only if this script armed the drone).
  * After touchdown, if the autopilot has not disarmed itself, the script force-disarms.
  * Keep the RC transmitter in your hand with a motor emergency-stop switch (RC6_OPTION = 31) set up.
  * First time: no props.  Then tethered.  Then free, at --alt 1.5.

Logs go to flightlogs/<time>/ : flight.csv (10 Hz) and flight.log (everything printed).
"""
import argparse
import csv
import math
import os
import sys
import threading
import time
from collections import deque

try:
    from pymavlink import mavutil
except ImportError:                                  # lets the file import on a laptop without pymavlink
    mavutil = None

# =============================================================================
# SETTINGS  (the things you will actually change)
# =============================================================================
CONNECTION = '/dev/ttyAMA0'
BAUD = 921600
TAKEOFF_ALT_M = 2.0            # metres above the takeoff point
HOVER_S = 10.0                 # seconds to hold at altitude
ARM_TO_TAKEOFF_S = 5.0         # armed -> wait this long -> takeoff (must be shorter than the Pixhawk DISARM_DELAY, default 10 s)

# --- abort limits ---
ALT_ABORT_M = 1.0              # |altitude - target| beyond this during hover -> land
LEAN_ABORT_DEG = 30.0
MOTOR_PIN_PWM = 1945           # SERVO_OUTPUT_RAW at/above this = motor at max (your SERVO_MAX is 1900..1950)
MOTOR_PIN_ABORT_S = 2.0        # cumulative seconds with a motor pinned -> land
STALE_ABORT_S = 2.0            # no position/attitude telemetry for this long -> land

# --- pre-flight ---
MIN_SATS = 10
MAX_HDOP = 2.0
GPS_WAIT_S = 90
EKF_REQUIRED_FLAGS = 1 | 2 | 4 | 8 | 16      # attitude, vel H, vel V, pos H rel, pos H abs
REQUIRE_RC = True              # refuse to fly if no RC input is seen (a safety pilot could not take over)

# --- takeoff / landing ---
TAKEOFF_TIMEOUT_S = 30.0
TAKEOFF_REACHED_FRAC = 0.92    # "at altitude" = this fraction of the target
FORCE_DISARM_AFTER_LAND = True
LAND_LOW_ALT_M = 0.5           # touchdown = below this and not descending
LAND_DISARM_WAIT_S = 5.0       # let the autopilot disarm itself this long before forcing it
LAND_TIMEOUT_S = 60.0
ALARM_KEYS = ("Potential Thrust Loss", "Crash", "EKF variance", "Bad AHRS")   # FC STATUSTEXT containing these -> land

LOG_DIR = "flightlogs"
LOG_HZ = 10.0
MSG_HZ = [(30, 20), (33, 10), (24, 2), (1, 1), (193, 2), (36, 10), (65, 5)]
# ATTITUDE, GLOBAL_POSITION_INT, GPS_RAW_INT, SYS_STATUS, EKF_STATUS_REPORT, SERVO_OUTPUT_RAW, RC_CHANNELS

_T0 = time.time()
_LOGF = None


def _log(msg):
    line = f"[{time.time() - _T0:7.2f}] {msg}"
    print(line, flush=True)
    if _LOGF:
        try:
            _LOGF.write(line + "\n")
            _LOGF.flush()
        except OSError:
            pass


class MissionAbort(Exception):
    pass


class PilotOverride(Exception):
    pass


def wrap360(a):
    return a % 360.0


def wrap180(a):
    return (a + 180.0) % 360.0 - 180.0


# =============================================================================
# VEHICLE: a background thread keeps the newest copy of every MAVLink message
# =============================================================================
class Vehicle:
    def __init__(self, conn=None, connection=CONNECTION, baud=BAUD):
        if conn is None:
            if mavutil is None:
                raise RuntimeError("pymavlink is not installed: pip install --break-system-packages pymavlink")
            _log(f"Connecting to {connection} at {baud} baud...")
            conn = mavutil.mavlink_connection(connection, baud=baud)
        self.conn = conn
        self.cache, self.acks, self.params = {}, {}, {}
        self.send_lock = threading.Lock()
        self.running = False
        self.last_hb_t = 0.0
        self.sysid = self.compid = None
        self.phase = "INIT"
        self.pilot_override = False
        self.alarm, self.alarm_seen = None, False
        self.statustexts = deque(maxlen=100)
        self._mode_names = {}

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
        for msgid, hz in MSG_HZ:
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
                if msg.type == 6 or msg.autopilot == 8:      # ignore ground-station / companion heartbeats
                    continue
                self.last_hb_t = now
            elif mt == 'STATUSTEXT':
                text = (msg.text if isinstance(msg.text, str) else msg.text.decode(errors='ignore')).rstrip('\x00')
                self.statustexts.append((now, text))
                _log(f"[FC] {text}")
                if any(k in text for k in ALARM_KEYS) and self.alarm is None:
                    self.alarm = text
            elif mt == 'PARAM_VALUE':
                pid = msg.param_id if isinstance(msg.param_id, str) else bytes(msg.param_id).decode(errors='ignore')
                self.params[pid.rstrip('\x00')] = float(msg.param_value)
            elif mt == 'COMMAND_ACK':
                self.acks[msg.command] = (msg.result, now)
            self.cache[mt] = (msg, now)

    # --- telemetry --------------------------------------------------------------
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

    def battery_v(self):
        m = self.get('SYS_STATUS', 3.0)
        return None if (not m or m.voltage_battery in (0, 65535)) else m.voltage_battery / 1000.0

    # --- commands ----------------------------------------------------------------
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
# LOGGER  (CSV, ~10 Hz, runs in its own thread)
# =============================================================================
class FlightLogger:
    COLS = ["t", "phase", "mode", "armed", "lat", "lon", "alt", "gs", "vd", "roll", "pitch", "yaw",
            "m1", "m2", "m3", "m4", "batt_v"]

    def __init__(self, veh, path):
        self.veh, self.running = veh, False
        self.f = open(path, "w", newline="")
        self.w = csv.writer(self.f)
        self.w.writerow(self.COLS)
        self.t0 = time.time()

    def start(self):
        self.running = True
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        v = self.veh
        while self.running:
            p, a, mo = v.position(2.0), v.attitude(2.0), v.motors()
            bv = v.battery_v()
            self.w.writerow([f"{time.time() - self.t0:.2f}", v.phase, v.mode(), int(v.armed()),
                             f"{p['lat']:.7f}" if p else "", f"{p['lon']:.7f}" if p else "",
                             f"{p['alt']:.2f}" if p else "", f"{p['gs']:.2f}" if p else "", f"{p['vd']:.2f}" if p else "",
                             f"{a['roll']:.1f}" if a else "", f"{a['pitch']:.1f}" if a else "", f"{a['yaw']:.1f}" if a else "",
                             *(mo if mo else ["", "", "", ""]), f"{bv:.2f}" if bv else ""])
            time.sleep(1.0 / LOG_HZ)

    def stop(self):
        self.running = False
        time.sleep(0.2)
        try:
            self.f.close()
        except OSError:
            pass


# =============================================================================
# STEPS
# =============================================================================
def preflight(veh):
    """Returns a list of BLOCKING problems (empty = fine to fly).  Warnings are printed but do not block."""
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
        _log(f"  GPS: fix {gps.fix_type}, {gps.satellites_visible} sats, "
             f"HDOP {('%.2f' % (gps.eph / 100.0)) if gps.eph not in (0, 65535) else '?'}")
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
            warns.append(f"compass variance {ekf.compass_variance:.2f} (heading may be unreliable)")
    # RC present = a safety pilot can take over
    veh.wait_msg('RC_CHANNELS', 3.0)
    rc = veh.get('RC_CHANNELS', 3.0)
    thr = None if not rc else rc.chan3_raw
    if thr is None or thr in (0, 65535):
        (problems if REQUIRE_RC else warns).append("No RC input seen - a safety pilot could not take over")
    else:
        _log(f"  RC: throttle stick {thr} us (position is NOT checked; to take over, put the stick at MID, THEN switch to LOITER)")
    # level at rest
    a = veh.attitude()
    if a:
        _log(f"  At rest: roll {a['roll']:+.1f}, pitch {a['pitch']:+.1f} deg")
        if abs(a["roll"]) > 2.0 or abs(a["pitch"]) > 2.0:
            warns.append("airframe reads >2 deg off level at rest: redo accel LEVEL calibration on a level surface")
    # battery
    bv = veh.battery_v()
    if bv is None:
        warns.append("no battery voltage telemetry (no power module): check the pack with a meter, keep the flight short")
    else:
        _log(f"  Battery: {bv:.2f} V")
    # auto-disarm timer: must be longer than the pre-takeoff wait
    dd = veh.get_param("DISARM_DELAY")
    if dd is None:
        warns.append("could not read DISARM_DELAY from the autopilot")
    else:
        _log(f"  DISARM_DELAY: {dd:.0f} s")
    for w in warns:
        _log(f"  WARNING: {w}")
    for p in problems:
        _log(f"  BLOCKING: {p}")
    return problems, dd


def arm(veh):
    _log("Arming...")
    res = veh.command_with_ack(mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM, 1, 0)
    t0 = time.time()
    while time.time() - t0 < 4.0:
        if veh.armed():
            return
        time.sleep(0.05)
    pre = [t for (tm, t) in veh.statustexts if time.time() - tm < 8]
    raise MissionAbort(f"Arming failed (ACK {res}). FC said: {pre[-3:] if pre else 'nothing'}")


def wait_after_arm(veh, wait_s):
    """Armed, motors idling: countdown before takeoff. Aborts if the pilot takes over or the FC disarms itself."""
    veh.phase = "ARMED_WAIT"
    _log(f"Armed. Taking off in {wait_s:.0f} s - motors are spinning, keep clear.")
    t0, last_n = time.time(), None
    while True:
        left = wait_s - (time.time() - t0)
        if left <= 0:
            break
        veh.check_control()
        if not veh.armed():
            raise MissionAbort("Vehicle disarmed itself during the pre-takeoff wait (check DISARM_DELAY)")
        n = int(math.ceil(left))
        if n != last_n:
            _log(f"  takeoff in {n} ...")
            last_n = n
        time.sleep(0.05)
    _log("Takeoff now.")


def takeoff(veh, alt_m):
    veh.phase = "TAKEOFF"
    _log(f"Takeoff to {alt_m:.1f} m...")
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
                _log(f"Reached {p['alt']:.2f} m.")
                return
            if time.time() - best_t > 6.0:
                raise MissionAbort("Not climbing for 6 s (thrust problem?)")
        time.sleep(0.05)
    raise MissionAbort("Takeoff timeout")


def hover(veh, seconds, alt_target):
    """Hold for `seconds` (the autopilot holds position by itself in GUIDED after takeoff; this only watches).
    Returns a dict of how still it stayed."""
    veh.phase = "HOVER"
    _log(f"Hovering {seconds:.0f} s...")
    p0, a0 = veh.position(), veh.attitude()
    if not p0 or not a0:
        raise MissionAbort("No telemetry at the start of the hover")
    st = dict(alt_min=p0["alt"], alt_max=p0["alt"], drift_max=0.0, gs_max=0.0, lean_max=0.0, yaw0=a0["yaw"],
              yaw_dev_max=0.0, yaw_end=a0["yaw"], motor_sum=[0.0] * 4, motor_n=0, motor_max=[0] * 4, pinned_s=0.0)
    t0 = last = last_print = time.time()
    stale = 0.0
    while time.time() - t0 < seconds:
        veh.check_control()
        now = time.time()
        dt, last = now - last, now
        p, a, mo = veh.position(), veh.attitude(), veh.motors()
        if p is None or a is None:
            stale += dt
            if stale > STALE_ABORT_S:
                raise MissionAbort(f"No position/attitude telemetry for {STALE_ABORT_S:.0f} s")
            time.sleep(0.05)
            continue
        stale = 0.0
        if abs(p["alt"] - alt_target) > ALT_ABORT_M:
            raise MissionAbort(f"Altitude {p['alt']:.2f} m is {abs(p['alt'] - alt_target):.2f} m from target {alt_target:.1f}")
        lean = max(abs(a["roll"]), abs(a["pitch"]))
        if lean > LEAN_ABORT_DEG:
            raise MissionAbort(f"Lean {lean:.0f} deg")
        if mo:
            if max(mo) >= MOTOR_PIN_PWM:
                st["pinned_s"] += dt
                if st["pinned_s"] > MOTOR_PIN_ABORT_S:
                    raise MissionAbort(f"Motor pinned at max {mo} - no control authority left")
            st["motor_n"] += 1
            for i in range(4):
                st["motor_sum"][i] += mo[i]
                st["motor_max"][i] = max(st["motor_max"][i], mo[i])
        dn = (p["lat"] - p0["lat"]) * 111320.0
        de = (p["lon"] - p0["lon"]) * 111320.0 * math.cos(math.radians(p0["lat"]))
        st["drift_max"] = max(st["drift_max"], math.hypot(dn, de))
        st["alt_min"], st["alt_max"] = min(st["alt_min"], p["alt"]), max(st["alt_max"], p["alt"])
        st["gs_max"], st["lean_max"] = max(st["gs_max"], p["gs"]), max(st["lean_max"], lean)
        st["yaw_end"] = a["yaw"]
        st["yaw_dev_max"] = max(st["yaw_dev_max"], abs(wrap180(a["yaw"] - st["yaw0"])))
        if now - last_print >= 1.0:
            _log(f"  hover {now - t0:4.1f}/{seconds:.0f}s  alt {p['alt']:.2f}  drift {math.hypot(dn, de):.2f} m  "
                 f"gs {p['gs']:.2f}  yaw {a['yaw']:.0f}  lean {lean:.1f}")
            last_print = now
        time.sleep(0.05)
    return st


def _wait_down(veh, mode, min_t, timeout):
    """After LAND was commanded: wait for the disarm, force it after a confirmed touchdown.  True if disarmed."""
    t0, low_since, forced = time.time(), None, False
    last_print = 0.0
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
        if p and now - last_print > 1.0:
            _log(f"  descending {p['alt']:.2f} m")
            last_print = now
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
    veh.phase = "LAND"
    _log("Commanding LAND...")
    if not veh.set_mode('LAND'):
        _log("!!! Could not confirm LAND mode")
        return False
    return _wait_down(veh, 'LAND', max(3.0, (alt_start or TAKEOFF_ALT_M) / 0.7), LAND_TIMEOUT_S)


def print_hover_report(st, alt_target):
    if not st:
        return
    n = max(1, st["motor_n"])
    avg = [s / n for s in st["motor_sum"]]
    _log("=" * 60)
    _log("HOVER REPORT")
    _log(f"  altitude     : {st['alt_min']:.2f} .. {st['alt_max']:.2f} m   (target {alt_target:.1f})")
    _log(f"  position drift (max from where the hover started): {st['drift_max']:.2f} m,  max ground speed {st['gs_max']:.2f} m/s")
    _log(f"  heading      : started {st['yaw0']:.0f}, ended {st['yaw_end']:.0f} "
         f"(change {wrap180(st['yaw_end'] - st['yaw0']):+.1f} deg, worst {st['yaw_dev_max']:.1f} deg)")
    _log(f"  max lean     : {st['lean_max']:.1f} deg")
    if st["motor_n"]:
        _log("  motors avg   : " + "  ".join(f"m{i + 1}={avg[i]:.0f}" for i in range(4)) + "  (PWM us)")
        _log("  motors max   : " + "  ".join(f"m{i + 1}={st['motor_max'][i]}" for i in range(4)))
        spread = max(avg) - min(avg)
        if spread > 150:
            _log(f"  !! motor averages differ by {spread:.0f} us: balance / prop / ESC / CG problem. Check before the next flight.")
        if st["pinned_s"] > 0.2:
            _log(f"  !! a motor touched max for {st['pinned_s']:.1f} s")
    _log("=" * 60)


# =============================================================================
# RUN
# =============================================================================
def run(args, veh=None):
    global _LOGF
    run_dir = os.path.join(LOG_DIR, time.strftime("%Y%m%d_%H%M%S"))
    os.makedirs(run_dir, exist_ok=True)
    _LOGF = open(os.path.join(run_dir, "flight.log"), "w")
    _log(f"Takeoff {args.alt:.1f} m, hover {args.hover:.0f} s.  Logs: {run_dir}")

    own_vehicle = veh is None
    logger = None
    armed_by_us = False
    stats, result = None, "UNKNOWN"
    try:
        if own_vehicle:
            veh = Vehicle(connection=args.connect, baud=args.baud)
        veh.start()
        logger = FlightLogger(veh, os.path.join(run_dir, "flight.csv"))
        logger.start()

        problems, disarm_delay = preflight(veh)
        if problems:
            result = "PREFLIGHT_BLOCKED"
            _log("Pre-flight FAILED. Fix the BLOCKING items above and try again. Nothing was armed.")
            return result
        wait_s = ARM_TO_TAKEOFF_S
        if disarm_delay and disarm_delay > 0 and wait_s > disarm_delay - 2:
            wait_s = max(1.0, disarm_delay - 2)
            _log(f"DISARM_DELAY is {disarm_delay:.0f} s, so the pre-takeoff wait is shortened to {wait_s:.0f} s.")
        if args.dry_run:
            result = "DRY_RUN_OK"
            _log("Dry run complete: everything the real flight checks looks fine. Nothing was armed.")
            return result

        if not args.yes:
            _log("About to ARM and FLY. Props on? Area clear? RC transmitter in hand, emergency-stop switch ready?")
            if input("Type FLY and press Enter to go (anything else cancels): ").strip() != "FLY":
                result = "CANCELLED"
                _log("Cancelled. Nothing was armed.")
                return result

        veh.phase = "ARM"
        if not veh.set_mode('GUIDED'):
            raise MissionAbort("Could not switch to GUIDED")
        arm(veh)
        armed_by_us = True
        wait_after_arm(veh, wait_s)
        takeoff(veh, args.alt)
        stats = hover(veh, args.hover, args.alt)
        result = "OK"
    except PilotOverride as e:
        result = "PILOT_OVERRIDE"
        _log(f"!!! PILOT OVERRIDE: {e}. The script has stopped commanding - the pilot has control.")
        armed_by_us = False                                  # never fight the pilot
    except MissionAbort as e:
        result = "ABORT"
        _log(f"!!! ABORT: {e}")
    except KeyboardInterrupt:
        result = "INTERRUPTED"
        _log("!!! Ctrl+C")
    except Exception as e:                                   # bad port, unplugged cable, unexpected bug
        result = "ERROR"
        _log(f"!!! ERROR: {type(e).__name__}: {e}")
    finally:
        try:
            if veh is not None and armed_by_us and veh.running and veh.link_ok() and not veh.pilot_override \
                    and (veh.armed() or veh.get('HEARTBEAT') is None):
                alt = (veh.position(3.0) or {}).get("alt")
                if not land(veh, alt) and not veh.pilot_override and veh.armed():
                    result += "+STILL_ARMED"
                    _log("!!! STILL ARMED: throttle to minimum, then disarm by hand / use the emergency-stop switch.")
        except Exception as e:                               # never let a clean-up error hide the result
            _log(f"!!! Landing step failed: {type(e).__name__}: {e}")
        print_hover_report(stats, args.alt)
        if logger:
            logger.stop()
        if veh is not None and own_vehicle:
            veh.stop()
        _log(f"RESULT: {result}")
        if _LOGF:
            _LOGF.close()
            _LOGF = None
    return result


def main():
    ap = argparse.ArgumentParser(description="Basic takeoff, hover, land test.")
    ap.add_argument("--alt", type=float, default=TAKEOFF_ALT_M, help="takeoff height in metres (default %(default)s)")
    ap.add_argument("--hover", type=float, default=HOVER_S, help="seconds to hover (default %(default)s)")
    ap.add_argument("--dry-run", action="store_true", help="run every check but do not arm")
    ap.add_argument("--connect", default=CONNECTION, help="serial port or MAVLink URL (default %(default)s; SITL: udp:127.0.0.1:14550)")
    ap.add_argument("--baud", type=int, default=BAUD)
    ap.add_argument("--yes", action="store_true", help=argparse.SUPPRESS)       # skips the FLY prompt: simulator only
    args = ap.parse_args()
    if not 0.5 <= args.alt <= 10.0:
        sys.exit("--alt must be between 0.5 and 10 m for this test script")
    if not 1.0 <= args.hover <= 120.0:
        sys.exit("--hover must be between 1 and 120 s")
    result = run(args)
    sys.exit(0 if result in ("OK", "DRY_RUN_OK") else 1)


if __name__ == "__main__":
    main()
