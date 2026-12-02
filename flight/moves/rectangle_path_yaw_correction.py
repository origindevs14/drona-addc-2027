"""
custom_test5.py
================
STANDALONE SCRIPT — NO DEPENDENCIES
Copy this single file to the Pi and run with: python3 custom_test5.py

Features:
- Gyro-Integration Spin Detection (EKF Glitch Counter)
- GOTO Waypoints (Altitude Locked)
- Perfect Rectangle Flight Path
"""

from pymavlink import mavutil
import time
import sys
import math

# =============================================================================
# --- CONFIGURATION (PLACEHOLDERS) ---
# =============================================================================
CONNECTION = '/dev/ttyAMA0'
BAUD = 921600

TAKEOFF_ALT_M       = 3.0   # Altitude to hold throughout the flight
FORWARD_SPEED_MPS   = 2.5   # Speed for all forward legs
HOVER_TIME_S        = 5.0   # Time to hover after every leg and every turn

RECTANGLE_LENGTH_M  = 5.0  # Distance for Leg 1 and Leg 3
RECTANGLE_BREADTH_M = 5.0  # Distance for Leg 2 and Leg 4
TURN_ANGLE_DEG      = 90.0  # +90 = Right turn, -90 = Left turn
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
            print("GPS 3D Fix acquired.")
            return True
    print("Timeout waiting for GPS.")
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
    print("Arming...")
    conn.mav.command_long_send(
        conn.target_system, conn.target_component,
        mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM,
        0, 1, 0, 0, 0, 0, 0, 0
    )
    ack = conn.recv_match(type='COMMAND_ACK', blocking=True, timeout=5)
    if ack and ack.command == mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM and ack.result == 0:
        print("Armed. Waiting 6s for motor spin-up...")
        time.sleep(6.0)
        return True
    return False

def takeoff(conn, altitude_m):
    print(f"Commanding takeoff to {altitude_m}m...")
    conn.mav.command_long_send(
        conn.target_system, conn.target_component,
        mavutil.mavlink.MAV_CMD_NAV_TAKEOFF,
        0, 0, 0, 0, 0, 0, 0, altitude_m
    )
    start = time.time()
    while time.time() - start < 30:
        msg = conn.recv_match(type='GLOBAL_POSITION_INT', blocking=True, timeout=2)
        if msg:
            alt = msg.relative_alt / 1000.0
            print(f"  Climbing: {alt:.2f}m")
            if alt >= altitude_m * 0.9:
                print("Target altitude reached.")
                return True
        time.sleep(0.1)
    return False

def land(conn):
    print("Commanding land...")
    set_mode(conn, 'LAND')
    start = time.time()
    while time.time() - start < 60:
        msg = conn.recv_match(type='GLOBAL_POSITION_INT', blocking=True, timeout=2)
        if msg:
            alt = msg.relative_alt / 1000.0
            print(f"  Descending: {alt:.2f}m")
            if alt < 0.2:
                print("Touchdown.")
                return True
        time.sleep(0.5)
    return False

def get_position(conn):
    # Flush buffer to get the latest message
    while conn.recv_match(type='GLOBAL_POSITION_INT', blocking=False): pass
    msg = conn.recv_match(type='GLOBAL_POSITION_INT', blocking=True, timeout=2)
    if msg:
        return msg.lat / 1e7, msg.lon / 1e7, msg.relative_alt / 1000.0
    return None, None, None

def get_heading(conn):
    # Flush buffer to get the latest message
    while conn.recv_match(type='ATTITUDE', blocking=False): pass
    msg = conn.recv_match(type='ATTITUDE', blocking=True, timeout=2)
    if msg:
        heading = math.degrees(msg.yaw)
        if heading < 0: heading += 360.0
        return heading
    return 0.0

def set_yaw(conn, heading, speed=0, dir_ccw=1, is_relative=0):
    conn.mav.command_long_send(
        conn.target_system, conn.target_component,
        mavutil.mavlink.MAV_CMD_CONDITION_YAW,
        0,
        heading, speed, dir_ccw, is_relative,
        0, 0, 0
    )

def goto_position(conn, lat, lon, alt_m):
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

def set_goto_speed(conn, speed_mps):
    conn.mav.command_long_send(
        conn.target_system, conn.target_component,
        mavutil.mavlink.MAV_CMD_DO_CHANGE_SPEED,
        0,
        1,  # Ground Speed
        speed_mps,
        -1, 0, 0, 0, 0
    )

def calculate_destination(lat, lon, heading_deg, distance_m):
    R = 6371000.0  
    lat_rad = math.radians(lat)
    lon_rad = math.radians(lon)
    heading_rad = math.radians(heading_deg)
    new_lat_rad = math.asin(math.sin(lat_rad)*math.cos(distance_m/R) + 
                            math.cos(lat_rad)*math.sin(distance_m/R)*math.cos(heading_rad))
    new_lon_rad = lon_rad + math.atan2(math.sin(heading_rad)*math.sin(distance_m/R)*math.cos(lat_rad),
                                       math.cos(distance_m/R)-math.sin(lat_rad)*math.sin(new_lat_rad))
    return math.degrees(new_lat_rad), math.degrees(new_lon_rad)

def distance_between(lat1, lon1, lat2, lon2):
    R = 6371000.0
    lat1_rad = math.radians(lat1)
    lat2_rad = math.radians(lat2)
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = (math.sin(dlat / 2) ** 2
         + math.cos(lat1_rad) * math.cos(lat2_rad) * math.sin(dlon / 2) ** 2)
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def fly_to_target(conn, dest_lat, dest_lon, distance_m):
    """Helper to monitor flight to waypoint."""
    set_goto_speed(conn, FORWARD_SPEED_MPS)
    goto_position(conn, dest_lat, dest_lon, TAKEOFF_ALT_M)

    start_time = time.time()
    timeout = distance_m * 2.0  
    if timeout < 15.0: timeout = 15.0

    while time.time() - start_time < timeout:
        lat, lon, alt = get_position(conn)
        if lat is not None:
            dist = distance_between(lat, lon, dest_lat, dest_lon)
            print(f"  Flying... {dist:.1f}m remaining (Alt: {alt:.2f}m)")
            if dist < 0.8:
                print("  Destination reached!")
                return True
        goto_position(conn, dest_lat, dest_lon, TAKEOFF_ALT_M)
        time.sleep(0.5)
    print("  Timeout reached.")
    return False

def execute_leg(conn, leg_name, distance_m):
    """Calculates waypoint and flies a straight leg."""
    print(f"\n[{leg_name}] Calculating {distance_m}m forward waypoint...")
    current_lat, current_lon, _ = get_position(conn)
    actual_heading = get_heading(conn) 

    if current_lat is None:
        print("  Failed to get GPS. Aborting.")
        return False
        
    dest_lat, dest_lon = calculate_destination(current_lat, current_lon, actual_heading, distance_m)
    print(f"  Executing {leg_name} (Heading {actual_heading:.1f}° at {FORWARD_SPEED_MPS} m/s)")
    
    fly_to_target(conn, dest_lat, dest_lon, distance_m)
    
    print(f"  Hovering {HOVER_TIME_S}s...")
    time.sleep(HOVER_TIME_S)
    return True

def execute_turn(conn, angle_deg):
    """Commands an absolute yaw and uses Gyro Integration to perfectly correct overshoots."""
    print(f"\n[TURN] Yawning {angle_deg} degrees...")
    current_heading = get_heading(conn)
    new_heading = (current_heading + angle_deg) % 360
    
    set_yaw(conn, heading=new_heading, speed=0, dir_ccw=0, is_relative=0)
    
    print(f"  Measuring physical turn via Gyro for {HOVER_TIME_S}s...")
    conn.mav.request_data_stream_send(
        conn.target_system, conn.target_component,
        mavutil.mavlink.MAV_DATA_STREAM_EXTRA1, 20, 1
    )
    t_start = time.time()
    last_time = t_start
    total_yaw_spin_rad = 0.0

    while time.time() - t_start < HOVER_TIME_S:
        msg = conn.recv_match(type='ATTITUDE', blocking=True, timeout=0.1)
        if msg:
            now = time.time()
            dt = now - last_time
            last_time = now
            total_yaw_spin_rad += msg.yawspeed * dt
            
    actual_spin_deg = math.degrees(total_yaw_spin_rad)
    print(f"  -> Drone physically spun {actual_spin_deg:.1f} degrees.")
    
    # Calculate how much it missed the target angle by
    error_deg = angle_deg - actual_spin_deg
    
    if abs(error_deg) > 3.0:
        print(f"  -> Turn overshoot/undershoot detected! Correcting by {error_deg:.1f} deg...")
        corr_heading = (get_heading(conn) + error_deg) % 360
        set_yaw(conn, heading=corr_heading, speed=0, dir_ccw=0, is_relative=0)
        print("  Hovering 3s to settle correction...")
        time.sleep(3.0)
    else:
        print("  -> Turn was perfect.")


def main():
    print("="*60)
    print(" CUSTOM TEST 5 - PERFECT RECTANGLE")
    print("="*60)
    
    try:
        conn = connect()
        if not wait_ready(conn): return
        if not set_mode(conn, 'GUIDED'): return
        if not arm(conn): return

        if not takeoff(conn, TAKEOFF_ALT_M):
            land(conn)
            return

        # --- EKF GLITCH COUNTER ---
        print("\n[PHASE 1] Hovering 5s and measuring physical gyro rotation...")
        conn.mav.request_data_stream_send(
            conn.target_system, conn.target_component,
            mavutil.mavlink.MAV_DATA_STREAM_EXTRA1, 20, 1
        )
        t_start = time.time()
        last_time = t_start
        total_yaw_spin_rad = 0.0

        while time.time() - t_start < 5.0:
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
            print(f"\n[PHASE 2] Executing absolute counter-yaw of {undo_yaw:.1f} deg...")
            current_heading = get_heading(conn)
            target_heading = (current_heading + undo_yaw) % 360
            set_yaw(conn, heading=target_heading, speed=0, dir_ccw=0, is_relative=0)
            time.sleep(5.0)
        else:
            print("\n[PHASE 2] No significant spin. Skipping counter-yaw.")

        # =====================================================================
        # RECTANGLE FLIGHT PATH
        # =====================================================================
        
        # SIDE 1 (Length)
        if not execute_leg(conn, "SIDE 1", RECTANGLE_LENGTH_M): return
        execute_turn(conn, TURN_ANGLE_DEG)
        
        # SIDE 2 (Breadth)
        if not execute_leg(conn, "SIDE 2", RECTANGLE_BREADTH_M): return
        execute_turn(conn, TURN_ANGLE_DEG)
        
        # SIDE 3 (Length)
        if not execute_leg(conn, "SIDE 3", RECTANGLE_LENGTH_M): return
        execute_turn(conn, TURN_ANGLE_DEG)
        
        # SIDE 4 (Breadth)
        if not execute_leg(conn, "SIDE 4", RECTANGLE_BREADTH_M): return
        # Optionally turn one last time to face the original direction
        # execute_turn(conn, TURN_ANGLE_DEG)

    except KeyboardInterrupt:
        print("\nInterrupted! Commanding LAND...")
    finally:
        print("\n[LANDING] Test Complete.")
        land(conn)

if __name__ == "__main__":
    main()
