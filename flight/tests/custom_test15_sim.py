"""custom_test15_sim.py - offline simulator for custom_test15_mission.py (no hardware).

A fake ArduCopter (arm / GUIDED takeoff / position goto / LAND / modes / forced disarm, liftoff yaw twist, motor
outputs, RC throttle stick) plus a fake camera that RENDERS the QR from the drone's simulated position and
speed (perspective footprint, motion blur), so the real decoder, voting, slow-down and hold logic all run.

Put it next to custom_test15_mission.py.        python3 custom_test15_sim.py <scenario> [--fast]
Scenarios: see SCENARIOS at the bottom.  Needs: pymavlink numpy opencv-python-headless zxing-cpp.
Everything it writes (flight logs, frames) goes to a temp folder.   NOT a flight-dynamics model: it checks the
script's LOGIC, it does not prove the real drone behaves.
"""
import os
os.environ["MAVLINK20"] = "1"
import sys, math, time, queue, threading, argparse, importlib.util, tempfile
import numpy as np
import cv2
import zxingcpp
from pymavlink import mavutil

M = mavutil.mavlink
spec = importlib.util.spec_from_file_location(
    "mission", os.path.join(os.path.dirname(os.path.abspath(__file__)), "custom_test15_mission.py"))
mission = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mission)

MODES = {'STABILIZE': 0, 'GUIDED': 4, 'LOITER': 5, 'RTL': 6, 'LAND': 9}
INV = {v: k for k, v in MODES.items()}
wrap_pi = lambda a: (a + math.pi) % (2 * math.pi) - math.pi
clamp_ = lambda x, lo, hi: max(lo, min(hi, x))


class FakeMav:
    def __init__(self, sim):
        self.sim = sim

    def command_long_send(self, ts, tc, cmd, conf, *p):
        self.sim.on_command(cmd, p)

    def set_mode_send(self, ts, base_mode, custom_mode):
        self.sim.on_set_mode(custom_mode)

    def set_position_target_global_int_send(self, tb, ts, tc, frame, mask, lat, lon, alt, vx, vy, vz, ax, ay, az, yaw, yr):
        self.sim.on_goto(lat / 1e7, lon / 1e7, alt, mask, yaw)

    def request_data_stream_send(self, *a):
        pass


class FakeConn:
    target_system = 1
    target_component = 1

    def __init__(self, sim):
        self.sim, self.q, self.mav = sim, sim.q, FakeMav(sim)

    def wait_heartbeat(self):
        if self.sim.sc.get("no_heartbeat"):
            raise RuntimeError("serial port not found")

    def mode_mapping(self):
        return dict(MODES)

    def recv_match(self, blocking=False, timeout=None, type=None):
        try:
            return self.q.get(timeout=timeout if blocking else 0)
        except queue.Empty:
            return None


class Sim:
    LAT0, LON0 = 8.8932, 76.6141
    HFOV = 45.6

    def __init__(self, sc, speedup=1.0):
        self.sc = sc
        self.q = queue.Queue()
        self.log = []
        self.t = 0.0
        self.x = self.y = self.z = 0.0
        self.vx = self.vy = self.vz = 0.0
        self.yaw = math.radians(sc.get("yaw0", 0.0))
        self.armed, self.mode = False, 0
        self.takeoff_alt = None
        self.pos_t = None
        self.yaw_t = None
        self.speed = 1.0
        self.t_takeoff = None
        self.twist_done = False
        self.max_lean = 0.0
        self.qr_x, self.qr_y = sc.get("qr", (10.0, 0.0))
        self.running = True
        self.override_done = False
        self.alarm_done = False
        self.touch_t = None
        self.land_t = None
        self.speedup = speedup
        self.yaw_rate_limit = math.radians(sc.get("yaw_rate_limit_dps", 60.0))
        self.th = threading.Thread(target=self.loop, daemon=True)
        self.th.start()

    # --- commands ------------------------------------------------------------
    def ack(self, cmd, res=0):
        self.q.put(M.MAVLink_command_ack_message(cmd, res, 0, 0, 0, 0))

    def on_command(self, cmd, p):
        self.log.append((round(self.t, 2), "cmd", cmd, p))
        if cmd == M.MAV_CMD_COMPONENT_ARM_DISARM:
            if p[0] == 1:
                if INV.get(self.mode) == 'GUIDED' and not self.sc.get("arm_fail"):
                    self.armed = True
                    self.ack(cmd, 0)
                else:
                    self.q.put(M.MAVLink_statustext_message(4, b"PreArm: Compass not calibrated"))
                    self.ack(cmd, 4)
            else:
                if p[1] == 21196:
                    self.armed = False
                    self.log.append((round(self.t, 2), "FORCE_DISARM", round(self.z, 2)))
                elif self.z < 0.1:
                    self.armed = False
                    self.log.append((round(self.t, 2), "DISARM", round(self.z, 2)))
                self.ack(cmd, 0)
        elif cmd == M.MAV_CMD_NAV_TAKEOFF:
            if self.armed and INV.get(self.mode) == 'GUIDED':
                self.takeoff_alt = p[6]
                self.t_takeoff = self.t
                self.yaw_t = self.yaw                      # real autopilot holds its heading during takeoff
                self.ack(cmd, 0)
            else:
                self.ack(cmd, 4)
        elif cmd == M.MAV_CMD_DO_CHANGE_SPEED:
            self.speed = p[1]
            self.log.append((round(self.t, 2), "speed", p[1]))
            self.ack(cmd, 0)
        else:
            self.ack(cmd, 0)

    def on_set_mode(self, mid):
        if self.mode != mid:
            self.log.append((round(self.t, 2), "set_mode", INV.get(mid)))
        self.mode = mid
        if INV.get(mid) == 'LAND':
            self.land_t = self.t

    def on_goto(self, lat, lon, alt, mask, yaw):
        n = (lat - self.LAT0) * 111320.0
        e = (lon - self.LON0) * 111320.0 * math.cos(math.radians(self.LAT0))
        self.takeoff_alt = None
        self.pos_t = (n, e, alt)
        ign = bool(mask & M.POSITION_TARGET_TYPEMASK_YAW_IGNORE)
        self.yaw_t = None if ign else yaw
        self.log.append((round(self.t, 2), "goto", round(n, 2), round(e, 2), alt, "YAW_IGNORED" if ign else round(math.degrees(yaw), 1)))

    # --- physics ---------------------------------------------------------------
    def loop(self):
        dt, n = 0.02, 0
        while self.running:
            self.step(dt)
            n += 1
            if n % 50 == 0:
                self.send_slow()
            if n % 10 == 0:
                self.send_gp()
            if n % 3 == 0:
                self.send_att()
            if n % 10 == 0:
                self.send_servo_rc()
            time.sleep(dt / self.speedup)
            self.t += dt

    def step(self, dt):
        sc, mode = self.sc, INV.get(self.mode)
        if self.t_takeoff is not None and "twist_deg" in sc and not self.twist_done and self.t - self.t_takeoff > 0.8:
            self.yaw += math.radians(sc["twist_deg"])
            self.twist_done = True
            self.log.append((round(self.t, 2), "YAW_TWIST", sc["twist_deg"]))
        if "override_at" in sc and not self.override_done and self.t_takeoff is not None and self.t - self.t_takeoff > sc["override_at"]:
            self.mode, self.override_done = MODES['LOITER'], True
            self.log.append((round(self.t, 2), "PILOT_OVERRIDE_TO_LOITER"))
            mode = 'LOITER'
        if "alarm_at" in sc and not self.alarm_done and self.t_takeoff is not None and self.t - self.t_takeoff > sc["alarm_at"]:
            self.q.put(M.MAVLink_statustext_message(4, b"Potential Thrust Loss (1)"))
            self.alarm_done = True
        ax = ay = 0.0
        if self.armed and mode == 'GUIDED':
            if self.takeoff_alt is not None:
                err = self.takeoff_alt - self.z
                self.vz = clamp_(err, -1.5, 1.5) if abs(err) > 0.05 else 0.0
                self.vx *= 0.9; self.vy *= 0.9
            elif self.pos_t is not None:
                ex, ey, ez = self.pos_t[0] - self.x, self.pos_t[1] - self.y, self.pos_t[2] - self.z
                d = math.hypot(ex, ey)
                want = min(self.speed, 0.8 * d)
                dvx, dvy = (ex / d * want, ey / d * want) if d > 1e-3 else (0, 0)
                ax = clamp_((dvx - self.vx) / dt, -2.5, 2.5); ay = clamp_((dvy - self.vy) / dt, -2.5, 2.5)
                self.vx += ax * dt; self.vy += ay * dt
                self.vz = clamp_(ez, -1.0, 1.0)
            if self.yaw_t is not None:
                err = wrap_pi(self.yaw_t - self.yaw)
                self.yaw += clamp_(err * 2.0, -self.yaw_rate_limit, self.yaw_rate_limit) * dt
        elif mode == 'LAND' and self.armed:
            self.vx *= 0.9; self.vy *= 0.9
            self.vz = -0.5 if self.z > 0.05 else 0
            if self.z <= 0.06 and not sc.get("no_autodisarm"):
                self.armed = False
                self.log.append((round(self.t, 2), "AUTO_DISARM", round(self.x, 2), round(self.y, 2)))
        else:
            self.vx = self.vy = self.vz = 0.0
        self.x += self.vx * dt; self.y += self.vy * dt
        self.z = max(0.0, self.z + self.vz * dt)
        self.pitch = math.radians(clamp_(-ax / 9.8 * 57.3, -12, 12))
        self.roll = math.radians(clamp_(ay / 9.8 * 57.3, -12, 12))
        self.max_lean = max(self.max_lean, abs(math.degrees(self.pitch)), abs(math.degrees(self.roll)))

    # --- telemetry ----------------------------------------------------------------
    def tb(self):
        return int(self.t * 1000) + 1000

    def send_att(self):
        self.q.put(M.MAVLink_attitude_message(self.tb(), self.roll, self.pitch, wrap_pi(self.yaw), 0.0, 0.0, 0.0))

    def send_gp(self):
        lat = self.LAT0 + self.x / 111320.0
        lon = self.LON0 + self.y / (111320.0 * math.cos(math.radians(self.LAT0)))
        self.q.put(M.MAVLink_global_position_int_message(
            self.tb(), int(lat * 1e7), int(lon * 1e7), int(self.z * 1000), int(self.z * 1000),
            int(self.vx * 100), int(self.vy * 100), int(-self.vz * 100), int((math.degrees(self.yaw) % 360) * 100)))

    def send_slow(self):
        base = 1 | (128 if self.armed else 0)
        self.q.put(M.MAVLink_heartbeat_message(2, 3, base, self.mode, 4, 3))
        self.q.put(M.MAVLink_gps_raw_int_message(int(self.t * 1e6), 3, 0, 0, 0, 80, 100, 0, 0, 14))
        volt = 0 if self.sc.get("no_battery", True) else 15800
        self.q.put(M.MAVLink_sys_status_message(0, 0, 0, 0, volt, 0, 80, 0, 0, 0, 0, 0, 0))
        self.q.put(M.MAVLink_ekf_status_report_message(self.sc.get("ekf_flags", 0x3FF), 0.1, 0.1, 0.1, 0.05, 0.0))
        self.q.put(M.MAVLink_vibration_message(int(self.t * 1e6), 3.0, 3.0, 4.0, 0, 0, 0))

    def send_servo_rc(self):
        m = self.sc.get("motors", (1510, 1880, 1880, 1510)) if self.z > 0.5 else (1000, 1000, 1000, 1000)
        if not self.armed:
            m = (1000, 1000, 1000, 1000)
        self.q.put(M.MAVLink_servo_output_raw_message(int(self.t * 1e6), 0, *m, 0, 0, 0, 0))
        thr = self.sc.get("rc_thr", 1005)
        chans = [1500, 1500, thr, 1500, 1000, 1000, 2000, 2000] + [0] * 10
        if self.sc.get("no_rc"):
            chans = [0] * 18
        self.q.put(M.MAVLink_rc_channels_message(self.tb(), 8, *chans, 255))


class SimCamera:
    """Renders what the downward camera would see: the QR on the ground, perspective footprint, motion blur."""
    QR_SIZE_M = 0.27

    def __init__(self, sim):
        self.sim = sim
        self.running = False
        sc = sim.sc
        self.exp_s = sc.get("exposure_ms", 6.0) / 1000.0
        self.text = sc.get("qr_text", "42")
        bm = zxingcpp.write_barcode(zxingcpp.BarcodeFormat.QRCode, self.text, width=21, height=21, margin=0)
        self.mat = (np.array(bm) < 128).astype(np.uint8)
        rng = np.random.default_rng(3)
        bg = rng.normal(140, 18, (136, 182)).astype(np.float32)
        self.bg = cv2.resize(bg, mission.DECODE_SIZE, interpolation=cv2.INTER_CUBIC)
        self.noise = [rng.normal(0, 2.0, (mission.DECODE_SIZE[1], mission.DECODE_SIZE[0])).astype(np.float32) for _ in range(4)]

    def start(self, slot):
        self.slot, self.running = slot, True
        threading.Thread(target=self._loop, daemon=True).start()

    def stop(self):
        self.running = False

    def render(self, k):
        s = self.sim
        W, H = mission.DECODE_SIZE
        frame = self.bg + self.noise[k % 4]
        z = s.z
        if z > 0.8 and not s.sc.get("no_qr"):
            foot_w = 2 * z * math.tan(math.radians(s.HFOV / 2))
            pxm = W / foot_w
            psi = s.yaw
            dn, de = s.qr_x - s.x, s.qr_y - s.y
            fwd = dn * math.cos(psi) + de * math.sin(psi)
            right = -dn * math.sin(psi) + de * math.cos(psi)
            cx, cy = W / 2 + right * pxm, H / 2 - fwd * pxm
            mod_px = self.QR_SIZE_M / 21 * pxm
            quiet = 4
            side = int(round((21 + 2 * quiet) * mod_px))
            if 40 < side < 900 and -side < cx < W + side and -side < cy < H + side:
                code = np.pad((1 - self.mat) * 255, quiet, constant_values=255).astype(np.uint8)
                code = cv2.resize(code, (side, side), interpolation=cv2.INTER_AREA).astype(np.float32)
                speed = math.hypot(s.vx, s.vy)
                gsd = foot_w / W
                blur_px = speed * self.exp_s / gsd                    # smear length in pixels
                sigma = max(0.5, blur_px / 3.5)
                code = cv2.GaussianBlur(code, (0, 0), sigma)
                diag = int(side * 1.5)
                canvas = np.full((diag, diag), 255, np.float32)
                o = (diag - side) // 2
                canvas[o:o + side, o:o + side] = code
                rot = cv2.getRotationMatrix2D((diag / 2, diag / 2), -math.degrees(psi) % 360, 1.0)
                canvas = cv2.warpAffine(canvas, rot, (diag, diag), borderValue=255)
                x0, y0 = int(cx - diag / 2), int(cy - diag / 2)
                xa, ya, xb, yb = max(0, x0), max(0, y0), min(W, x0 + diag), min(H, y0 + diag)
                if xb > xa and yb > ya:
                    frame[ya:yb, xa:xb] = canvas[ya - y0:yb - y0, xa - x0:xb - x0]
        return np.clip(frame, 0, 255).astype(np.uint8)

    def _loop(self):
        k = 0
        while self.running:
            t0 = time.time()
            y = self.render(k)
            ys = cv2.resize(y, mission.PREVIEW_SIZE, interpolation=cv2.INTER_AREA)
            self.slot.put(y, ys, {"exposure_us": int(self.exp_s * 1e6), "gain": 1.5})
            k += 1
            time.sleep(max(0.0, 1 / 30.0 - (time.time() - t0)))


SCENARIOS = {
    "baseline":      dict(),                                                      # QR 10 m ahead
    "twist":         dict(twist_deg=-30.0, yaw_rate_limit_dps=3.0),               # liftoff twist, slow yaw recovery (hover gate)
    "no_qr":         dict(no_qr=True),
    "qr_side":       dict(qr=(10.0, 0.9)),
    "qr_early":      dict(qr=(6.0, 0.0)),
    "qr_blurry":     dict(exposure_ms=20.0),                                      # smear at 1 m/s, readable when slowed
    "qr_hopeless":   dict(exposure_ms=60.0),
    "pinned":        dict(motors=(1510, 1880, 1950, 1510)),                       # motor 3 at max -> abort + land
    "lopsided":      dict(motors=(1480, 1900, 1900, 1500)),                       # lopsided but not pinned: flies, warns
    "alarm":         dict(alarm_at=12.0),                                         # 'Potential Thrust Loss' in flight
    "no_autodisarm": dict(no_autodisarm=True),                                    # land detector never fires -> force disarm
    "pilot":         dict(override_at=9.0),
    "thr_high":      dict(rc_thr=1632),                                           # pre-flight must refuse
    "no_rc":         dict(no_rc=True),
    "arm_fail":      dict(arm_fail=True),
    "no_heartbeat":  dict(no_heartbeat=True),
}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("scenario", choices=sorted(SCENARIOS))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--fast", action="store_true", help="shorter hover/search timers (quicker run)")
    a = ap.parse_args()
    sc = SCENARIOS[a.scenario]
    os.chdir(tempfile.mkdtemp(prefix=f"drona15_{a.scenario}_"))
    if a.fast:
        mission.HOVER_S, mission.END_SEARCH_S, mission.HOLD_AFTER_QR_S = 2.0, 3.0, 1.0
    mission.PREVIEW = False
    sim = Sim(sc)
    cam = SimCamera(sim)
    ns = argparse.Namespace(dry_run=a.dry_run, yes=True, camera_test=False, no_preview=True, connection="fake", baud=0)
    try:
        veh = mission.Vehicle(conn=FakeConn(sim))
        t0 = time.time()
        rc = mission.run(ns, veh, cam)
    except Exception as e:                      # e.g. no_heartbeat: Vehicle.start raises inside run()
        rc = f"EXC {type(e).__name__}: {e}"
    time.sleep(0.4)
    sim.running = False
    print("\n##### SIM RESULT", a.scenario, "rc=", rc)
    print("##### final pos N=%.2f E=%.2f z=%.2f yaw=%.1f armed=%s mode=%s max_lean=%.1f" % (
        sim.x, sim.y, sim.z, math.degrees(sim.yaw) % 360, sim.armed, INV.get(sim.mode), sim.max_lean))
    kinds = {}
    for e in sim.log:
        kinds[e[1]] = kinds.get(e[1], 0) + 1
    print("##### counts:", kinds)
    print("##### set_mode:", [e for e in sim.log if e[1] == "set_mode"])
    g = [e for e in sim.log if e[1] == "goto"]
    print("##### goto: %d total, %d with yaw ignored; first %s ; last %s" % (len(g), sum(1 for e in g if e[-1] == 'YAW_IGNORED'), g[:1], g[-1:]))
    print("##### speed cmds:", [e for e in sim.log if e[1] == "speed"])
    print("##### events:", [e for e in sim.log if e[1] in ("YAW_TWIST", "PILOT_OVERRIDE_TO_LOITER", "AUTO_DISARM", "FORCE_DISARM", "DISARM")])
    os._exit(0)
