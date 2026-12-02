"""
custom_test13.py
================
STANDALONE FLIGHT SCRIPT — 3m TAKEOFF, 10m FORWARD GOTO, IN-FLIGHT QR DETECTION, BRAKE, CENTRALISE & LAND
Run with: python3 custom_test13.py

Modified from custom_test11.py:
1. Applies yaw glitch correction right after takeoff (from custom_test7):
   - Measures raw gyro rotation for 5s.
   - If physical spin > 3.0°, executes counter-yaw and settles for 5s.
2. Triggers on QR DETECTION (understands a QR is in the frame, does NOT require full text decode in transit).
3. Upon detection: executes active brake (pitches nose up to zero velocity), centralises over the QR coordinate, and lands.
   - No yaw rotation upon detection (maintains vehicle heading).
4. Configured for 3.0m altitude at 90° nadir camera view.
"""

from pymavlink import mavutil
import time
import sys
import math
import json
import urllib.request
import urllib.error
import threading
import numpy as np
import cv2

# =============================================================================
# --- CONFIGURATION (TUNABLE PARAMETERS) ---
# =============================================================================
CONNECTION                  = '/dev/ttyAMA0'
BAUD                        = 921600

TAKEOFF_ALT_M               = 3.0       # Target takeoff altitude (meters)
FORWARD_DISTANCE_M          = 10.0      # Forward flight distance (meters)
FORWARD_SPEED_MPS           = 1.0       # Ground speed for GOTO waypoint navigation (m/s)

POST_TAKEOFF_SETTLE_S       = 4.0       # Hover duration post-takeoff for EKF stabilization (seconds)
BRAKE_HOLD_S                = 3.0       # Active zero-velocity hold duration during brake (seconds)
CENTRALISE_HOLD_S           = 3.0       # Hover duration to centralise/settle over QR before landing (seconds)
WAYPOINT_ACCEPTANCE_M       = 1.0       # Arrival radius threshold to declare waypoint reached (meters)

QR_SERVER_URL               = "http://127.0.0.1:5001/latest_decode"
REQUIRED_CONSECUTIVE_FRAMES = 2         # Multi-frame verification for detection
# =============================================================================


# =============================================================================
# QR SCANNER (DUAL-MODE: HTTP SERVER OR LOCAL CAMERA FALLBACK)
# =============================================================================
class QRScanner:
    """
    Checks for QR detection:
    1. First polls custom_test12 telemetry server on port 5001 (/latest_decode).
       Detects presence of QR pattern or decoded text.
    2. If server is unreachable, falls back to direct local Picamera2/OpenCV + zxingcpp.
    """
    def __init__(self, server_url=QR_SERVER_URL):
        self.server_url = server_url
        self.server_available = False
        self.picam2 = None
        self.cap = None
        self.latest_payload = None
        self.last_seen_time = 0.0
        self.candidate_text = None
        self.consecutive_hits = 0
        self.running = True
        self.thread = None

        # Check if HTTP server is active
        try:
            req = urllib.request.Request(self.server_url, headers={'User-Agent': 'DroneClient13'})
            with urllib.request.urlopen(req, timeout=0.8) as resp:
                if resp.status == 200:
                    self.server_available = True
                    print(f"[QRScanner] Connected to live QR server at {self.server_url}")
        except Exception:
            self.server_available = False

        if not self.server_available:
            print("[QRScanner] No server on port 5001. Initializing local camera fallback...")
            self._init_local_camera()
            self.thread = threading.Thread(target=self._camera_worker, daemon=True)
            self.thread.start()

    def _init_local_camera(self):
        try:
            from picamera2 import Picamera2
            self.picam2 = Picamera2()
            cfg = self.picam2.create_video_configuration(
                main={"size": (1280, 720), "format": "YUV420"},
                controls={"FrameRate": 30},
                buffer_count=2,
            )
            self.picam2.configure(cfg)
            self.picam2.start()
            print("[QRScanner] Local Picamera2 initialized successfully.")
        except Exception as e:
            print(f"[QRScanner] Picamera2 not available ({e}). Trying OpenCV cv2.VideoCapture(0)...")
            self.cap = cv2.VideoCapture(0)
            if not self.cap.isOpened():
                print("[QRScanner] Warning: Could not open local camera via OpenCV.")
                self.cap = None
            else:
                self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
                self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
                print("[QRScanner] OpenCV VideoCapture(0) opened.")

    def _camera_worker(self):
        import zxingcpp
        while self.running:
            gray = None
            if self.picam2 is not None:
                try:
                    full = self.picam2.capture_array()
                    gray = np.ascontiguousarray(full[:720, :1280])
                except Exception:
                    pass
            elif self.cap is not None:
                ret, bgr = self.cap.read()
                if ret and bgr is not None:
                    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

            if gray is not None:
                try:
                    results = zxingcpp.read_barcodes(
                        gray,
                        formats=zxingcpp.BarcodeFormat.QRCode,
                        try_rotate=False,
                        try_downscale=True,
                        try_invert=True,
                    )
                    # Trigger on detection of QR pattern (does not require full text decode)
                    if len(results) > 0:
                        text = results[0].text if (results[0].valid and results[0].text) else "QR_DETECTED"
                        if text == self.candidate_text or self.candidate_text == "QR_DETECTED":
                            self.consecutive_hits += 1
                        else:
                            self.candidate_text = text
                            self.consecutive_hits = 1

                        if self.consecutive_hits >= REQUIRED_CONSECUTIVE_FRAMES:
                            self.latest_payload = text
                            self.last_seen_time = time.time()
                    else:
                        self.consecutive_hits = 0
                        self.candidate_text = None
                except Exception:
                    pass

            time.sleep(0.03)

    def check_qr(self, min_timestamp=0.0):
        # 1. Query server endpoint
        try:
            req = urllib.request.Request(self.server_url, headers={'User-Agent': 'DroneClient13'})
            with urllib.request.urlopen(req, timeout=0.25) as resp:
                if resp.status == 200:
                    data = json.loads(resp.read().decode('utf-8'))
                    detected = data.get("detected", False)
                    text = data.get("text")
                    ts = data.get("timestamp")
                    if (detected or text) and ts is not None:
                        now = time.time()
                        # Live detection within last 3s OR after flight start
                        if (now - ts < 5.0) or (ts >= min_timestamp):
                            return text if text else "QR_DETECTED"
        except Exception:
            pass

        # 2. Local camera fallback
        if self.latest_payload and self.last_seen_time:
            now = time.time()
            if (now - self.last_seen_time < 3.0) or (self.last_seen_time >= min_timestamp):
                return self.latest_payload

        return None

    def close(self):
        self.running = False
        if self.picam2 is not None:
            try:
                self.picam2.stop()
            except Exception:
                pass
        if self.cap is not None:
            try:
                self.cap.release()
            except Exception:
                pass


# =============================================================================
# MAVLINK VEHICLE FUNCTIONS
# =============================================================================
def connect():
    print(f"Connecting to {CONNECTION} at {BAUD} baud...")
    conn = mavutil.mavlink_connection(CONNECTION, baud=BAUD)
    conn.wait_heartbeat()
    print("Heartbeat OK.")
    conn.mav.request_data_stream_send(
        conn.target_system, conn.target_component,
        mavutil.mavlink.MAV_DATA_STREAM_ALL, 4, 1
    )
    return conn

def wait_ready(conn):
    print("Waiting for GPS 3D fix...")
    start = time.time()
    while time.time() - start < 60:
        msg = conn.recv_match(type='GPS_RAW_INT', blocking=True, timeout=2)
        if msg and msg.fix_type >= 3:
            print(f"GPS 3D Fix acquired (Fix type: {msg.fix_type}, Satellites: {msg.satellites_visible}).")
            return True
    print("Timeout waiting for GPS fix.")
    return False

def set_mode(conn, mode_name):
    mode_id = conn.mode_mapping()[mode_name]
    conn.mav.set_mode_send(
        conn.target_system,
        mavutil.mavlink.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED,
        mode_id
    )
    for _ in range(10):
        hb = conn.recv_match(type='HEARTBEAT', blocking=True, timeout=2)
        if hb and hb.custom_mode == mode_id:
            print(f"Mode confirmed: {mode_name}")
            return True
    return False

def arm(conn):
    print("Arming motors...")
    conn.mav.command_long_send(
        conn.target_system, conn.target_component,
        mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM,
        0, 1, 0, 0, 0, 0, 0, 0
    )
    ack = conn.recv_match(type='COMMAND_ACK', blocking=True, timeout=5)
    if ack and ack.command == mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM and ack.result == 0:
        print("Armed! Waiting 6s for full motor spin-up...")
        time.sleep(6.0)
        return True
    print("Arming failed or rejected.")
    return False

def takeoff(conn, altitude_m):
    print(f"Commanding takeoff to {altitude_m:.1f}m...")
    conn.mav.command_long_send(
        conn.target_system, conn.target_component,
        mavutil.mavlink.MAV_CMD_NAV_TAKEOFF,
        0, 0, 0, 0, 0, 0, 0, altitude_m
    )
    start = time.time()
    while time.time() - start < 35:
        msg = conn.recv_match(type='GLOBAL_POSITION_INT', blocking=True, timeout=2)
        if msg:
            alt = msg.relative_alt / 1000.0
            print(f"  Climbing: {alt:.2f}m / {altitude_m:.1f}m")
            if alt >= altitude_m * 0.92:
                print(f"Target altitude reached: {alt:.2f}m.")
                return True
        time.sleep(0.2)
    print("Takeoff climb timeout.")
    return False

def land(conn):
    print("\nCommanding LAND mode...")
    set_mode(conn, 'LAND')
    start = time.time()
    while time.time() - start < 60:
        msg = conn.recv_match(type='GLOBAL_POSITION_INT', blocking=True, timeout=2)
        if msg:
            alt = msg.relative_alt / 1000.0
            print(f"  Landing: altitude {alt:.2f}m")
            if alt < 0.20:
                print("Touchdown confirmed. Drone safely on ground.")
                return True
        time.sleep(0.5)
    return False

def get_position(conn):
    """Flushes buffer and reads fresh GLOBAL_POSITION_INT."""
    while conn.recv_match(type='GLOBAL_POSITION_INT', blocking=False):
        pass
    msg = conn.recv_match(type='GLOBAL_POSITION_INT', blocking=True, timeout=2.0)
    if msg:
        return msg.lat / 1e7, msg.lon / 1e7, msg.relative_alt / 1000.0
    return None, None, None

def get_heading(conn):
    """Flushes buffer and reads fresh yaw heading in degrees [0, 360)."""
    while conn.recv_match(type='ATTITUDE', blocking=False):
        pass
    msg = conn.recv_match(type='ATTITUDE', blocking=True, timeout=2.0)
    if msg:
        heading = math.degrees(msg.yaw)
        if heading < 0:
            heading += 360.0
        return heading
    return 0.0

def set_goto_speed(conn, speed_mps):
    """Sets navigation ground speed via MAV_CMD_DO_CHANGE_SPEED."""
    conn.mav.command_long_send(
        conn.target_system, conn.target_component,
        mavutil.mavlink.MAV_CMD_DO_CHANGE_SPEED,
        0,
        1,          # Ground Speed
        speed_mps,  # Speed in m/s
        -1, 0, 0, 0, 0
    )

def goto_position(conn, lat, lon, alt_m):
    """Commands GPS waypoint position hold with altitude locked."""
    type_mask = (
        mavutil.mavlink.POSITION_TARGET_TYPEMASK_VX_IGNORE
        | mavutil.mavlink.POSITION_TARGET_TYPEMASK_VY_IGNORE
        | mavutil.mavlink.POSITION_TARGET_TYPEMASK_VZ_IGNORE
        | mavutil.mavlink.POSITION_TARGET_TYPEMASK_AX_IGNORE
        | mavutil.mavlink.POSITION_TARGET_TYPEMASK_AY_IGNORE
        | mavutil.mavlink.POSITION_TARGET_TYPEMASK_AZ_IGNORE
        | mavutil.mavlink.POSITION_TARGET_TYPEMASK_YAW_IGNORE
        | mavutil.mavlink.POSITION_TARGET_TYPEMASK_YAW_RATE_IGNORE
    )
    conn.mav.set_position_target_global_int_send(
        0, conn.target_system, conn.target_component,
        mavutil.mavlink.MAV_FRAME_GLOBAL_RELATIVE_ALT_INT,
        type_mask,
        int(lat * 1e7), int(lon * 1e7), alt_m,
        0, 0, 0, 0, 0, 0, 0, 0
    )

def send_velocity(conn, vx, vy, vz):
    """Sends body-frame velocity (used for active braking)."""
    conn.mav.set_position_target_local_ned_send(
        0, conn.target_system, conn.target_component,
        mavutil.mavlink.MAV_FRAME_BODY_NED,
        0b0000111111000111,
        0, 0, 0,
        vx, vy, vz,
        0, 0, 0,
        0, 0
    )

def set_yaw(conn, heading_deg=None, speed=0, dir_ccw=0, is_relative=0, heading=None):
    """Commands yaw angle using MAV_CMD_CONDITION_YAW."""
    target_heading = heading_deg if heading_deg is not None else heading
    conn.mav.command_long_send(
        conn.target_system, conn.target_component,
        mavutil.mavlink.MAV_CMD_CONDITION_YAW,
        0,
        target_heading, speed, dir_ccw, is_relative,
        0, 0, 0
    )

def calculate_destination(lat, lon, heading_deg, distance_m):
    """Calculates destination GPS coordinate from origin, heading, and distance."""
    R = 6371000.0  # Earth radius in meters
    lat_rad = math.radians(lat)
    lon_rad = math.radians(lon)
    heading_rad = math.radians(heading_deg)
    new_lat_rad = math.asin(
        math.sin(lat_rad) * math.cos(distance_m / R)
        + math.cos(lat_rad) * math.sin(distance_m / R) * math.cos(heading_rad)
    )
    new_lon_rad = lon_rad + math.atan2(
        math.sin(heading_rad) * math.sin(distance_m / R) * math.cos(lat_rad),
        math.cos(distance_m / R) - math.sin(lat_rad) * math.sin(new_lat_rad)
    )
    return math.degrees(new_lat_rad), math.degrees(new_lon_rad)

def distance_between(lat1, lon1, lat2, lon2):
    """Calculates Haversine distance in meters between two GPS coordinates."""
    R = 6371000.0
    lat1_rad = math.radians(lat1)
    lat2_rad = math.radians(lat2)
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = (math.sin(dlat / 2) ** 2
         + math.cos(lat1_rad) * math.cos(lat2_rad) * math.sin(dlon / 2) ** 2)
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


# =============================================================================
# BRAKE AND CENTRALISE (PITCH NOSE UP TO HALT & SETTLE OVER QR)
# =============================================================================
def brake_and_centralise(conn, current_lat, current_lon, current_alt):
    """
    Halts drone immediately upon QR detection:
    - Actively brakes (pitches nose up to zero velocity) and locks position.
    - Centralises and settles over the detected QR code coordinates.
    - Does NOT apply any yaw rotation.
    """
    print("\n" + "!" * 60)
    print(" >>> EXECUTING BRAKE & CENTRALISE MANEUVER <<<")
    print("!" * 60)

    # 1. Active brake: zero velocity & lock current GPS coordinate
    print(f"[BRAKE] Halting forward momentum for {BRAKE_HOLD_S:.1f}s (nose pitches up to stop)...")
    t_brake = time.time()
    while time.time() - t_brake < BRAKE_HOLD_S:
        send_velocity(conn, 0.0, 0.0, 0.0)
        goto_position(conn, current_lat, current_lon, current_alt)
        time.sleep(0.1)

    # 2. Centralise: hold position directly over QR coordinate
    print(f"[CENTRALISE] Holding position directly over QR for {CENTRALISE_HOLD_S:.1f}s...")
    t_centralise = time.time()
    while time.time() - t_centralise < CENTRALISE_HOLD_S:
        send_velocity(conn, 0.0, 0.0, 0.0)
        goto_position(conn, current_lat, current_lon, current_alt)
        time.sleep(0.1)

    print("[CENTRALISE] Drone successfully centralised over QR code.")


# =============================================================================
# IN-FLIGHT FORWARD NAVIGATION & ACTIVE QR DETECTION
# =============================================================================
def fly_forward_and_scan(conn, qr_scanner, dest_lat, dest_lon, alt_m, speed_mps, mission_start_time):
    """
    Flies forward toward (dest_lat, dest_lon) at speed_mps while scanning for QR detection at ~10Hz.
    Returns:
        ('DETECTED', qr_info, current_lat, current_lon, current_alt) if QR is seen
        ('ARRIVED', None, current_lat, current_lon, current_alt) if waypoint reached without QR
        ('TIMEOUT', None, current_lat, current_lon, current_alt) if max transit time exceeded
    """
    set_goto_speed(conn, speed_mps)
    goto_position(conn, dest_lat, dest_lon, alt_m)

    lat, lon, _ = get_position(conn)
    initial_dist = distance_between(lat, lon, dest_lat, dest_lon) if lat else FORWARD_DISTANCE_M
    timeout_s = max(25.0, (initial_dist / speed_mps) * 2.5)

    print(f"\n[NAVIGATION] Flying forward {initial_dist:.1f}m at {speed_mps:.1f}m/s (Max timeout: {timeout_s:.1f}s)...")
    print("[SCANNER] Active QR detection running in transit (~10Hz)...\n")

    start_time = time.time()
    last_goto_spam = 0.0

    while time.time() - start_time < timeout_s:
        loop_now = time.time()

        # 1. Check for QR detection (triggers as soon as QR pattern is seen)
        detected_info = qr_scanner.check_qr(min_timestamp=mission_start_time)
        if detected_info:
            curr_lat, curr_lon, curr_alt = get_position(conn)
            if curr_lat is None:
                curr_lat, curr_lon, curr_alt = dest_lat, dest_lon, alt_m
            print(f"\n[TRIGGER] *** QR CODE DETECTED IN TRANSIT! ***")
            print(f"          Detection Status: {detected_info}")
            return 'DETECTED', detected_info, curr_lat, curr_lon, curr_alt

        # 2. Check distance to target waypoint
        curr_lat, curr_lon, curr_alt = get_position(conn)
        if curr_lat is not None:
            dist_remaining = distance_between(curr_lat, curr_lon, dest_lat, dest_lon)
            print(f"  Transit: {dist_remaining:.1f}m remaining | Alt: {curr_alt:.2f}m | Scanning...", end='\r')

            if dist_remaining < WAYPOINT_ACCEPTANCE_M:
                print(f"\n[NAVIGATION] Waypoint reached ({dist_remaining:.2f}m < {WAYPOINT_ACCEPTANCE_M}m threshold).")
                return 'ARRIVED', None, curr_lat, curr_lon, curr_alt

        # 3. Periodically re-command GOTO position (every 0.5s) to ensure ArduPilot tracks continuously
        if loop_now - last_goto_spam >= 0.5:
            goto_position(conn, dest_lat, dest_lon, alt_m)
            last_goto_spam = loop_now

        time.sleep(0.1)

    curr_lat, curr_lon, curr_alt = get_position(conn)
    print("\n[NAVIGATION] Forward transit timeout reached.")
    return 'TIMEOUT', None, curr_lat, curr_lon, curr_alt


# =============================================================================
# MAIN MISSION WORKFLOW
# =============================================================================
def main():
    print("=" * 65)
    print(" CUSTOM TEST 13 — 3m TAKEOFF, YAW CORRECTION, 10m GOTO, QR DETECT & LAND")
    print("=" * 65)
    print(f" Parameters:")
    print(f"   Takeoff Altitude   : {TAKEOFF_ALT_M:.1f} m")
    print(f"   Forward Distance   : {FORWARD_DISTANCE_M:.1f} m")
    print(f"   Forward Speed      : {FORWARD_SPEED_MPS:.1f} m/s")
    print(f"   QR Source          : {QR_SERVER_URL}")
    print("=" * 65)

    conn = None
    qr_scanner = None
    mission_start_time = time.time()

    try:
        # Step 1: Initialize QR Scanner
        qr_scanner = QRScanner()

        # Step 2: Connect MAVLink
        conn = connect()

        # Step 3: Wait for GPS Fix
        if not wait_ready(conn):
            print("[ERROR] GPS fix not acquired. Aborting.")
            return

        # Step 4: GUIDED Mode
        if not set_mode(conn, 'GUIDED'):
            print("[ERROR] Could not set GUIDED mode. Aborting.")
            return

        # Step 5: Arm Motors
        if not arm(conn):
            print("[ERROR] Arming failed. Aborting.")
            return

        # Step 6: Takeoff to 3m
        if not takeoff(conn, TAKEOFF_ALT_M):
            print("[ERROR] Takeoff climb failed. Commanding LAND.")
            land(conn)
            return

        # Step 7: Post-takeoff hover to stabilize EKF
        print(f"\nHovering {POST_TAKEOFF_SETTLE_S:.1f}s for EKF heading stabilization...")
        t_settle = time.time()
        while time.time() - t_settle < POST_TAKEOFF_SETTLE_S:
            send_velocity(conn, 0, 0, 0)
            time.sleep(0.2)

        # Step 8: EKF GLITCH YAW CORRECTION (from custom_test7)
        print("\n[YAW CORRECTION] Hovering 5s and measuring physical gyro rotation...")
        conn.mav.request_data_stream_send(
            conn.target_system, conn.target_component,
            mavutil.mavlink.MAV_DATA_STREAM_EXTRA1, 20, 1
        )
        t_start = time.time()
        last_time = t_start
        total_yaw_spin_rad = 0.0

        while time.time() - t_start < 5.0:
            send_velocity(conn, 0, 0, 0)
            msg = conn.recv_match(type='ATTITUDE', blocking=True, timeout=0.1)
            if msg:
                now = time.time()
                dt = now - last_time
                last_time = now
                total_yaw_spin_rad += msg.yawspeed * dt

        spin_deg = math.degrees(total_yaw_spin_rad)
        print(f"  -> Drone physically spun {spin_deg:.1f} degrees.")

        undo_yaw = -spin_deg
        if abs(undo_yaw) > 3.0:
            print(f"  -> Executing absolute counter-yaw of {undo_yaw:.1f} deg...")
            current_heading = get_heading(conn)
            target_heading = (current_heading + undo_yaw) % 360
            set_yaw(conn, heading_deg=target_heading, speed=0, dir_ccw=0, is_relative=0)
            time.sleep(5.0)
        else:
            print("  -> No significant spin. Skipping counter-yaw.")

        # Step 9: Capture origin GPS and heading
        start_lat, start_lon, start_alt = get_position(conn)
        if start_lat is None:
            print("[ERROR] Could not read GPS position after takeoff. Aborting.")
            land(conn)
            return

        flight_heading = get_heading(conn)
        print(f"\n[MISSION START]")
        print(f"  Takeoff Position: Lat={start_lat:.7f}, Lon={start_lon:.7f}, Alt={start_alt:.2f}m")
        print(f"  Vehicle Heading : {flight_heading:.1f}°")

        # Step 10: Pre-calculate forward waypoint
        dest_lat, dest_lon = calculate_destination(start_lat, start_lon, flight_heading, FORWARD_DISTANCE_M)
        print(f"  Target Waypoint : Lat={dest_lat:.7f}, Lon={dest_lon:.7f} ({FORWARD_DISTANCE_M:.1f}m ahead)")

        # Step 11: Fly forward and actively scan for QR code
        mission_start_time = time.time()
        status, qr_info, curr_lat, curr_lon, curr_alt = fly_forward_and_scan(
            conn, qr_scanner, dest_lat, dest_lon, TAKEOFF_ALT_M, FORWARD_SPEED_MPS, mission_start_time
        )

        # Step 12: Execute Trigger Response
        if status == 'DETECTED':
            print("\n" + "=" * 65)
            print(f" SUCCESS: QR Code Detected: \"{qr_info}\"")
            print("=" * 65)
            brake_and_centralise(conn, curr_lat, curr_lon, curr_alt)
        else:
            print("\n" + "=" * 65)
            print(f" INFO: Transit completed with status '{status}' (No QR detected).")
            print(" Holding position for 3s before landing...")
            print("=" * 65)
            t_hold = time.time()
            while time.time() - t_hold < 3.0:
                send_velocity(conn, 0, 0, 0)
                time.sleep(0.2)

    except KeyboardInterrupt:
        print("\n[WARNING] KeyboardInterrupt received! Initiating emergency landing...")
    except Exception as e:
        print(f"\n[ERROR] Unexpected exception occurred: {e}")
    finally:
        if conn is not None:
            land(conn)
        if qr_scanner is not None:
            qr_scanner.close()
        print("\n[MISSION COMPLETE] Test 13 finished.")


if __name__ == "__main__":
    main()
