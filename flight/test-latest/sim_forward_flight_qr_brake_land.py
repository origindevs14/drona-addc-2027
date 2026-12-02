"""sim_forward_flight_qr_brake_land.py  (was custom_test14_sim.py)

Offline simulator for forward_flight_qr_brake_land.py: a fake ArduCopter + a stub QR server, no hardware.
It checks the script's LOGIC (modes, setpoints, yaw handling, aborts), not real flight dynamics.

    python3 sim_forward_flight_qr_brake_land.py <scenario> [--centre] [--trigger decode]
    python3 sim_forward_flight_qr_brake_land.py all            # every scenario, one PASS/FAIL line each

Scenarios: see SCENARIOS at the bottom.  Logs go to a temp dir.  Needs: pymavlink.
"""
import os; os.environ["MAVLINK20"]="1"
import sys, os, math, time, json, queue, threading, argparse, importlib.util
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from pymavlink import mavutil

M = mavutil.mavlink
spec = importlib.util.spec_from_file_location(
    "flight", os.path.join(os.path.dirname(os.path.abspath(__file__)), "forward_flight_qr_brake_land.py"))
flight = importlib.util.module_from_spec(spec)
spec.loader.exec_module(flight)

MODES = {'STABILIZE': 0, 'GUIDED': 4, 'LOITER': 5, 'RTL': 6, 'LAND': 9}
INV = {v: k for k, v in MODES.items()}
wrap_pi = lambda a: (a + math.pi) % (2 * math.pi) - math.pi


class FakeMav:
    def __init__(self, sim):
        self.sim = sim

    def command_long_send(self, ts, tc, cmd, conf, *p):
        self.sim.on_command(cmd, p)

    def set_mode_send(self, ts, base_mode, custom_mode):
        self.sim.on_set_mode(custom_mode)

    def set_position_target_global_int_send(self, tb, ts, tc, frame, mask, lat, lon, alt, vx, vy, vz, ax, ay, az, yaw, yr):
        self.sim.on_goto(lat / 1e7, lon / 1e7, alt, mask, yaw)

    def set_position_target_local_ned_send(self, tb, ts, tc, frame, mask, x, y, z, vx, vy, vz, ax, ay, az, yaw, yr):
        self.sim.on_vel(vx, vy, vz, mask, yaw, frame)

    def request_data_stream_send(self, *a):
        self.sim.log.append((self.sim.t, "legacy_stream", a))


class FakeConn:
    target_system = 1
    target_component = 1

    def __init__(self, sim):
        self.sim = sim
        self.q = sim.q
        self.mav = FakeMav(sim)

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

    def __init__(self, sc):
        self.sc = sc
        self.q = queue.Queue()
        self.log = []
        self.t = 0.0
        self.x = self.y = self.z = 0.0           # north, east, up
        self.vx = self.vy = self.vz = 0.0
        self.yaw_phys = math.radians(sc.get("yaw0", 0.0))
        self.ekf_off = math.radians(sc.get("ekf_off0", 0.0))
        self.armed = False
        self.mode = 0
        self.takeoff_alt = None
        self.pos_t = None            # (x, y, z)
        self.vel_t = None
        self.vel_t_time = -99
        self.yaw_t = None            # EKF-frame yaw target (rad)
        self.speed = 1.0
        self.t_takeoff = None
        self.jump_done = False
        self.max_lean = 0.0
        self.qr_x, self.qr_y = sc.get("qr", (6.5, 0.0))
        self.qr_hover_t = 0.0
        self.running = True
        self.bias = math.radians(sc.get("gyro_bias_dps", 0.0))
        self.prev_yaw_phys = self.yaw_phys
        self.override_done = False
        self.th = threading.Thread(target=self.loop, daemon=True)
        self.th.start()

    # --- commands --------------------------------------------------------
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
        elif cmd == M.MAV_CMD_NAV_TAKEOFF:
            if self.armed and INV.get(self.mode) == 'GUIDED':
                self.takeoff_alt = p[6]
                self.t_takeoff = self.t
                self.ack(cmd, 0)
            else:
                self.ack(cmd, 4)
        elif cmd == M.MAV_CMD_DO_CHANGE_SPEED:
            self.speed = p[1]
            self.ack(cmd, 0)
        else:
            self.ack(cmd, 0)

    def on_set_mode(self, mid):
        self.log.append((round(self.t, 2), "set_mode", INV.get(mid)))
        self.mode = mid

    def on_goto(self, lat, lon, alt, mask, yaw):
        n = (lat - self.LAT0) * 111320.0
        e = (lon - self.LON0) * 111320.0 * math.cos(math.radians(self.LAT0))
        self.takeoff_alt = None
        self.pos_t = (n, e, alt)
        self.vel_t = None
        yaw_ignored = bool(mask & M.POSITION_TARGET_TYPEMASK_YAW_IGNORE)
        self.yaw_t = None if yaw_ignored else yaw
        self.log.append((round(self.t, 2), "goto", round(n, 2), round(e, 2), alt, "yaw_ignored" if yaw_ignored else round(math.degrees(yaw), 1)))

    def on_vel(self, vx, vy, vz, mask, yaw, frame):
        self.takeoff_alt = None
        self.pos_t = None
        self.vel_t = (vx, vy, vz)
        self.vel_t_time = self.t
        yaw_ignored = bool(mask & M.POSITION_TARGET_TYPEMASK_YAW_IGNORE)
        self.yaw_t = None if yaw_ignored else yaw
        self.log.append((round(self.t, 2), "vel", round(vx, 2), round(vy, 2), "yaw_ignored" if yaw_ignored else round(math.degrees(yaw), 1)))

    # --- physics -----------------------------------------------------------
    def loop(self):
        dt = 0.02
        n = 0
        while self.running:
            self.step(dt)
            n += 1
            if n % 50 == 0:
                self.send_slow()
            if n % 10 == 0:
                self.send_gp()
            if n % 2 == 0 or True:
                if n % 3 == 0:
                    self.send_att(dt * 3)
            time.sleep(dt)
            self.t += dt

    def ekf_yaw(self):
        return self.yaw_phys + self.ekf_off

    def step(self, dt):
        sc = self.sc
        mode = INV.get(self.mode)
        # scenario events
        if self.t_takeoff is not None and "ekf_jump_dps" in sc and not self.jump_done and self.t - self.t_takeoff > sc.get("jump_at", 2.0):
            self.ekf_off += math.radians(sc["ekf_jump_dps"])
            self.jump_done = True
            self.log.append((round(self.t, 2), "EKF_JUMP", sc["ekf_jump_dps"]))
        if "override_at" in sc and not self.override_done and self.t_takeoff is not None and self.t - self.t_takeoff > sc["override_at"]:
            self.mode = MODES['LOITER']
            self.override_done = True
            self.log.append((round(self.t, 2), "PILOT_OVERRIDE_TO_LOITER"))
            mode = 'LOITER'
        ax = ay = 0.0
        if self.armed and mode == 'GUIDED':
            if self.takeoff_alt is not None:
                vz = clamp_(self.takeoff_alt - self.z, -1.5, 1.5) if abs(self.takeoff_alt - self.z) > 0.05 else 0.0
                self.vz = vz
                self.vx *= 0.9; self.vy *= 0.9
            elif self.pos_t is not None:
                ex, ey, ez = self.pos_t[0] - self.x, self.pos_t[1] - self.y, self.pos_t[2] - self.z
                d = math.hypot(ex, ey)
                want = min(self.speed, 0.8 * d)
                dvx, dvy = (ex / d * want, ey / d * want) if d > 1e-3 else (0, 0)
                ax = clamp_((dvx - self.vx) / dt, -2.5, 2.5); ay = clamp_((dvy - self.vy) / dt, -2.5, 2.5)
                self.vx += ax * dt; self.vy += ay * dt
                self.vz = clamp_(ez, -1.0, 1.0)
            elif self.vel_t is not None:
                tgt = self.vel_t if self.t - self.vel_t_time < 3.0 else (0, 0, 0)
                ax = clamp_((tgt[0] - self.vx) / dt, -2.5, 2.5); ay = clamp_((tgt[1] - self.vy) / dt, -2.5, 2.5)
                self.vx += ax * dt; self.vy += ay * dt
                self.vz = -tgt[2]
            # yaw controller: drive EKF yaw to target
            if self.yaw_t is not None:
                err = wrap_pi(self.yaw_t - self.ekf_yaw())
                rate = clamp_(err * 2.0, -math.radians(60), math.radians(60))
                self.yaw_phys += rate * dt
        elif mode == 'LAND' and self.armed:
            self.vx *= 0.9; self.vy *= 0.9
            self.vz = -0.5 if self.z > 0.05 else 0
            if self.z <= 0.06:
                self.armed = False
                self.log.append((round(self.t, 2), "DISARMED_ON_LAND", round(self.x, 2), round(self.y, 2)))
        else:
            self.vx = self.vy = self.vz = 0.0
        self.x += self.vx * dt; self.y += self.vy * dt
        self.z = max(0.0, self.z + self.vz * dt)
        # lean
        self.pitch = math.radians(clamp_(-ax / 9.8 * 57.3, -12, 12))
        self.roll = math.radians(clamp_(ay / 9.8 * 57.3, -12, 12))
        self.max_lean = max(self.max_lean, abs(math.degrees(self.pitch)), abs(math.degrees(self.roll)))
        # qr hover timer (sharp enough to decode when slow)
        if math.hypot(self.vx, self.vy) < 0.3 and self.qr_visible():
            self.qr_hover_t += dt
        elif not self.qr_visible():
            self.qr_hover_t = 0.0

    # --- telemetry out ------------------------------------------------------
    def tb(self):
        return int(self.t * 1000) + 1000

    def send_att(self, dt):
        rate = wrap_pi(self.yaw_phys - self.prev_yaw_phys) / dt
        self.prev_yaw_phys = self.yaw_phys
        self.q.put(M.MAVLink_attitude_message(self.tb(), self.roll, self.pitch, wrap_pi(self.ekf_yaw()),
                                              0.0, 0.0, rate + self.bias))

    def send_gp(self):
        lat = self.LAT0 + self.x / 111320.0
        lon = self.LON0 + self.y / (111320.0 * math.cos(math.radians(self.LAT0)))
        self.q.put(M.MAVLink_global_position_int_message(
            self.tb(), int(lat * 1e7), int(lon * 1e7), int(self.z * 1000), int(self.z * 1000),
            int(self.vx * 100), int(self.vy * 100), int(-self.vz * 100), int((math.degrees(self.ekf_yaw()) % 360) * 100)))

    def send_slow(self):
        base = 1 | (128 if self.armed else 0)
        self.q.put(M.MAVLink_heartbeat_message(2, 3, base, self.mode, 4, 3))
        self.q.put(M.MAVLink_gps_raw_int_message(int(self.t * 1e6), 3, 0, 0, 0, 80, 100, 0, 0, 12))
        volt = 0 if self.sc.get("no_battery") else 15800
        self.q.put(M.MAVLink_sys_status_message(0, 0, 0, 0, volt, 0, 80, 0, 0, 0, 0, 0, 0))
        self.q.put(M.MAVLink_ekf_status_report_message(self.sc.get("ekf_flags", 0x3FF), 0.1, 0.1, 0.1,
                                                       self.sc.get("compass_var", 0.15), 0.0))
        self.q.put(M.MAVLink_vfr_hud_message(0, 0, 0, 40, self.z, 0))
        self.q.put(M.MAVLink_vibration_message(int(self.t * 1e6), 8.0, 9.0, 10.0, 0, 0, 0))

    # --- QR geometry -----------------------------------------------------------
    HALF_W = 3.0 * math.tan(math.radians(45.6 / 2))
    HALF_H = HALF_W * (1088 / 1456)

    def qr_visible(self):
        if self.sc.get("no_qr"):
            return False
        return abs(self.qr_x - self.x) < self.HALF_H * 0.95 and abs(self.qr_y - self.y) < self.HALF_W * 0.95 and self.z > 1.5

    def qr_json(self):
        vis = self.qr_visible()
        if self.sc.get("stale_qr"):
            return {"detected": True, "decoded": False, "text": None, "timestamp": time.time() - 2.0, "age_s": 2.0,
                    "text_age_s": None, "seq": 1, "frame_id": 1, "decode_fps": 15.0, "server_time": time.time(),
                    "img": [1456, 1088], "center_px": None, "offset": [0.0, 0.0], "side_px": 70.0, "ppm": 3.3,
                    "frame_decoded": False}
        # camera: image top = drone nose, image right = drone right  (body frame)
        psi = self.yaw_phys
        dn, de = self.qr_x - self.x, self.qr_y - self.y
        fwd = dn * math.cos(psi) + de * math.sin(psi)
        right = -dn * math.sin(psi) + de * math.cos(psi)
        decoded = vis and self.qr_hover_t > 0.6
        return {
            "detected": bool(vis), "decoded": bool(decoded), "text": "42" if decoded else None,
            "timestamp": time.time() if vis else None, "age_s": 0.03 if vis else None,
            "text_age_s": 0.05 if decoded else None, "seq": 1, "frame_id": 1, "decode_fps": 15.0,
            "server_time": time.time(), "img": [1456, 1088],
            "center_px": None, "offset": [right / self.HALF_W, -fwd / self.HALF_H] if vis else None,
            "side_px": 70.0 if vis else None, "ppm": 3.3 if vis else None, "frame_decoded": bool(decoded),
        }


def clamp_(x, lo, hi):
    return max(lo, min(hi, x))


def make_handler(sim):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            if self.path.startswith("/latest_decode"):
                body = json.dumps(sim.qr_json()).encode()
            elif self.path.startswith("/reset"):
                body = b'{"ok": true}'
            else:
                self.send_response(404); self.end_headers(); return
            self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers()
            self.wfile.write(body)
    return H


SCENARIOS = {
    "baseline":      dict(),
    "ekf_fixes":     dict(ekf_off0=15.0, ekf_jump_dps=-15.0, jump_at=2.0),   # EKF was 15 deg wrong, corrects itself in flight
    "ekf_goes_bad":  dict(ekf_jump_dps=+15.0, jump_at=2.0),                  # EKF becomes 15 deg wrong in flight
    "small_jump":    dict(ekf_jump_dps=3.0, jump_at=2.0),                    # below dead-band
    "gyro_bias":     dict(gyro_bias_dps=0.4),                                # biased gyro, no real motion
    "pilot":         dict(override_at=9.0),
    "no_qr":         dict(no_qr=True),
    "no_heartbeat":  dict(no_heartbeat=True),
    "no_battery":    dict(no_battery=True),
    "arm_fail":      dict(arm_fail=True),
    "huge_jump":     dict(ekf_jump_dps=+80.0, jump_at=2.0),
    "stale_qr":      dict(stale_qr=True),
    "qr_side":       dict(qr=(6.5, 0.6)),
    "qr_side_east":  dict(qr=(0.6, 6.5), yaw0=90.0),
}

# what each scenario must end with: (expected return code, must the drone end disarmed on the ground?)
EXPECT = {
    "baseline": (0, True), "ekf_fixes": (0, True), "ekf_goes_bad": (0, True), "small_jump": (0, True),
    "gyro_bias": (0, True), "pilot": (3, False), "no_qr": (0, True), "no_heartbeat": (6, None),
    "no_battery": (2, None), "arm_fail": (4, None), "huge_jump": (4, True), "stale_qr": (0, True),
    "qr_side": (0, True), "qr_side_east": (0, True),
}


def run_all(extra):
    """Run every scenario in its own process and print one verdict line each."""
    import subprocess
    bad = 0
    for name in SCENARIOS:
        out = subprocess.run([sys.executable, os.path.abspath(__file__), name] + extra,
                             capture_output=True, text=True, timeout=300).stdout
        line = next((l for l in out.splitlines() if l.startswith("##### SIM RESULT")), "")
        rc = line.split("rc=")[1].split()[0] if "rc=" in line else "?"
        fin = next((l for l in out.splitlines() if l.startswith("##### final")), "")
        exp_rc, exp_down = EXPECT.get(name, (None, None))
        ok = str(exp_rc) == rc and (exp_down is None or (("armed=False" in fin) == exp_down))
        err = "Traceback" in out or "[ERROR]" in out
        ok = ok and not (err and exp_rc != 6)
        bad += not ok
        print(f"{'PASS' if ok else 'FAIL'}  {name:14s} rc={rc:3s} (want {exp_rc})  {fin[15:95]}")
    print(f"\n{len(SCENARIOS) - bad}/{len(SCENARIOS)} scenarios as expected")
    return bad


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("scenario", help="a scenario name, or 'all'")
    ap.add_argument("--port", type=int, default=5100)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--centre", action="store_true")
    ap.add_argument("--no-server", action="store_true")
    ap.add_argument("--trigger", default="detect")
    ap.add_argument("--qr-url", default=None)
    a = ap.parse_args()
    if a.scenario == "all":
        sys.exit(1 if run_all((["--centre"] if a.centre else []) + ["--trigger", a.trigger]) else 0)
    if a.scenario not in SCENARIOS:
        ap.error(f"unknown scenario; choose from: all, {', '.join(SCENARIOS)}")
    sc = SCENARIOS[a.scenario]
    import tempfile
    _d = tempfile.mkdtemp(prefix=f"drona_sim_{a.scenario}_")
    os.chdir(_d)
    sim = Sim(sc)
    srv = None
    if not a.no_server:
        srv = ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(sim))
        threading.Thread(target=srv.serve_forever, daemon=True).start()
    flight.CENTRE_ON_QR = a.centre
    flight.QR_TRIGGER = a.trigger
    ns = argparse.Namespace(dry_run=a.dry_run, yes=True, qr_axis_test=False, connection="fake", baud=0,
                            qr_url=a.qr_url or f"http://127.0.0.1:{a.port}")
    t0 = time.time()
    try:
        veh = flight.Vehicle(conn=FakeConn(sim))
        rc = flight.run(ns, veh)
    except Exception as e:
        rc = f"EXC {type(e).__name__}: {e}"
    time.sleep(0.5)
    sim.running = False
    # ---- verdict lines for the test runner
    print("\n##### SIM RESULT", a.scenario, "rc=", rc, "duration=%.1fs" % (time.time() - t0))
    print("##### final pos N=%.2f E=%.2f z=%.2f  yaw_phys=%.1f  ekf_yaw=%.1f  armed=%s mode=%s max_lean=%.1f" % (
        sim.x, sim.y, sim.z, math.degrees(sim.yaw_phys) % 360, math.degrees(sim.ekf_yaw()) % 360, sim.armed, INV.get(sim.mode), sim.max_lean))
    kinds = {}
    for e in sim.log:
        kinds[e[1]] = kinds.get(e[1], 0) + 1
    print("##### command counts:", kinds)
    print("##### set_mode calls:", [e for e in sim.log if e[1] == "set_mode"])
    print("##### goto log:", [e for e in sim.log if e[1] == "goto"][:12])
    print("##### events:", [e for e in sim.log if e[1] in ("EKF_JUMP", "PILOT_OVERRIDE_TO_LOITER", "DISARMED_ON_LAND")])
    vel = [e for e in sim.log if e[1] == "vel"]
    print("##### vel setpoints:", len(vel), "yaw_ignored among them:", sum(1 for e in vel if e[-1] == "yaw_ignored"))
    gt = [e for e in sim.log if e[1] == "goto"]
    print("##### goto yaw_ignored count:", sum(1 for e in gt if e[-1] == "yaw_ignored"), "of", len(gt))
    arms = [e for e in sim.log if e[1] == "cmd" and e[2] == M.MAV_CMD_COMPONENT_ARM_DISARM]
    print("##### arm commands:", len(arms))
    os._exit(0)
