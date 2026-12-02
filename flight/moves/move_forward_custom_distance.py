"""
custom_test3.py
================
STANDALONE SCRIPT — NO DEPENDENCIES
Copy this single file to the Pi and run with: python3 custom_test3.py

Features:
- Gyro-Integration Spin Detection: Measures physical rotation during takeoff glitch and perfectly counters it.
- Dynamic Nose Waypoint: Calculates a GPS destination exactly in front of the drone's restored nose direction.
- Altitude Lock: Uses GOTO commands instead of velocity to completely eliminate altitude drop (sag) during flight.
"""

from pymavlink import mavutil
import time
import sys
import math

# --- CONFIG ---
CONNECTION = '/dev/ttyAMA0'
BAUD = 921600
TAKEOFF_ALT_M = 3.0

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
    """Wait for the next GLOBAL_POSITION_INT and return lat, lon, alt_rel."""
    msg = conn.recv_match(type='GLOBAL_POSITION_INT', blocking=True, timeout=2)
    if msg:
        return msg.lat / 1e7, msg.lon / 1e7, msg.relative_alt / 1000.0
    return None, None, None

def get_heading(conn):
    """Get current compass heading (0-360) from EKF."""
    msg = conn.recv_match(type='ATTITUDE', blocking=True, timeout=2)
    if msg:
        heading = math.degrees(msg.yaw)
        if heading < 0: heading += 360.0
        return heading
    return 0.0

def set_yaw(conn, heading, speed=0, dir_ccw=1, is_relative=0):
    """Command drone to yaw."""
    conn.mav.command_long_send(
        conn.target_system, conn.target_component,
        mavutil.mavlink.MAV_CMD_CONDITION_YAW,
        0,
        heading, speed, dir_ccw, is_relative,
        0, 0, 0
    )

def goto_position(conn, lat, lon, alt_m):
    """Command the drone to fly to a specific GPS coordinate at a fixed altitude."""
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
        0,                  
        conn.target_system,
        conn.target_component,
        mavutil.mavlink.MAV_FRAME_GLOBAL_RELATIVE_ALT_INT,
        type_mask,
        int(lat * 1e7),
        int(lon * 1e7),
        alt_m,
        0, 0, 0,
        0, 0, 0,
        0, 0
    )

def send_velocity(conn, vx, vy, vz):
    """Used strictly for braking/hovering in this script."""
    conn.mav.set_position_target_local_ned_send(
        0, conn.target_system, conn.target_component,
        mavutil.mavlink.MAV_FRAME_BODY_NED,
        0b0000111111000111,
        0, 0, 0,
        vx, vy, vz,
        0, 0, 0,
        0, 0
    )

def calculate_destination(lat, lon, heading_deg, distance_m):
    """Calculate the target GPS coordinate given a distance and heading."""
    R = 6371000.0  # Earth radius in meters
    lat_rad = math.radians(lat)
    lon_rad = math.radians(lon)
    heading_rad = math.radians(heading_deg)

    new_lat_rad = math.asin(math.sin(lat_rad)*math.cos(distance_m/R) + 
                            math.cos(lat_rad)*math.sin(distance_m/R)*math.cos(heading_rad))
    new_lon_rad = lon_rad + math.atan2(math.sin(heading_rad)*math.sin(distance_m/R)*math.cos(lat_rad),
                                       math.cos(distance_m/R)-math.sin(lat_rad)*math.sin(new_lat_rad))
    return math.degrees(new_lat_rad), math.degrees(new_lon_rad)

def distance_between(lat1, lon1, lat2, lon2):
    """Haversine distance between two coordinates in meters."""
    R = 6371000.0
    lat1_rad = math.radians(lat1)
    lat2_rad = math.radians(lat2)
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = (math.sin(dlat / 2) ** 2
         + math.cos(lat1_rad) * math.cos(lat2_rad) * math.sin(dlon / 2) ** 2)
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def main():
    print("="*60)
    print(" CUSTOM TEST 3 - GYRO SPIN DETECTION + NOSE WAYPOINT")
    print("="*60)
    
    try:
        distance_str = input("Enter exact distance to fly forward (in meters) [default: 10.0]: ")
        target_distance = float(distance_str) if distance_str.strip() else 10.0
    except ValueError:
        print("Invalid. Defaulting to 10.0 meters.")
        target_distance = 10.0

    try:
        conn = connect()
        if not wait_ready(conn): return
        if not set_mode(conn, 'GUIDED'): return
        if not arm(conn): return

        if not takeoff(conn, TAKEOFF_ALT_M):
            land(conn)
            return

        # ---------------------------------------------------------------------
        # PHASE 1: GYRO INTEGRATION (Detect Physical Spin)
        # ---------------------------------------------------------------------
        print("\n[PHASE 1] Hovering 5s and measuring physical gyro rotation...")
        
        # Request high-rate ATTITUDE for accurate gyro integration (10Hz+)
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
        print(f"  -> Drone physically spun {spin_deg:.1f} degrees during hover.")

        # ---------------------------------------------------------------------
        # PHASE 2: COUNTER-YAW
        # ---------------------------------------------------------------------
        undo_yaw = -spin_deg
        if abs(undo_yaw) > 3.0:
            print(f"\n[PHASE 2] Executing counter-yaw of {undo_yaw:.1f} degrees to restore original heading...")
            
            # Read current heading and calculate absolute target to ensure reliability
            current_heading = get_heading(conn)
            target_heading = (current_heading + undo_yaw) % 360
            
            # Send ABSOLUTE yaw command (is_relative=0)
            set_yaw(conn, heading=target_heading, speed=0, dir_ccw=0, is_relative=0)
            
            print("  Hovering 5s to complete counter-yaw...")
            time.sleep(5.0)
        else:
            print("\n[PHASE 2] No significant spin detected. Skipping counter-yaw.")

        # ---------------------------------------------------------------------
        # PHASE 3: CALCULATE DYNAMIC NOSE WAYPOINT
        # ---------------------------------------------------------------------
        print("\n[PHASE 3] Calculating GPS waypoint exactly in front of current nose direction...")
        current_lat, current_lon, current_alt = get_position(conn)
        current_heading = get_heading(conn) 

        if current_lat is None:
            print("Failed to get current GPS position! Aborting.")
            land(conn)
            return

        dest_lat, dest_lon = calculate_destination(current_lat, current_lon, current_heading, target_distance)
        print(f"  Nose Heading : {current_heading:.1f} deg")
        print(f"  Current GPS  : {current_lat:.7f}, {current_lon:.7f}")
        print(f"  Target GPS   : {dest_lat:.7f}, {dest_lon:.7f}")
        
        # ---------------------------------------------------------------------
        # PHASE 4: FLY TO WAYPOINT (Altitude Locked)
        # ---------------------------------------------------------------------
        print(f"\n[PHASE 4] Executing GOTO waypoint command (Holding exactly {TAKEOFF_ALT_M}m altitude)...")
        goto_position(conn, dest_lat, dest_lon, TAKEOFF_ALT_M)

        start_time = time.time()
        timeout = target_distance * 2.0  
        if timeout < 15.0: timeout = 15.0

        while time.time() - start_time < timeout:
            lat, lon, alt = get_position(conn)
            if lat is not None:
                dist_remaining = distance_between(lat, lon, dest_lat, dest_lon)
                print(f"  Flying... {dist_remaining:.1f}m remaining (Alt: {alt:.2f}m)")
                
                # Arrived if within 0.8 meters
                if dist_remaining < 0.8:
                    print("  Destination reached!")
                    break
            
            # Re-send command periodically to ensure it doesn't time out
            goto_position(conn, dest_lat, dest_lon, TAKEOFF_ALT_M)
            time.sleep(0.5)
        else:
            print("  Timeout reached before arriving at exact waypoint.")

        # ---------------------------------------------------------------------
        # PHASE 5: BRAKE AND LAND
        # ---------------------------------------------------------------------
        print("\n[PHASE 5] Braking and holding position for 5 seconds...")
        t_brake = time.time()
        while time.time() - t_brake < 5.0:
            send_velocity(conn, 0, 0, 0)
            time.sleep(0.2)

    except KeyboardInterrupt:
        print("\nInterrupted! Commanding LAND...")
    finally:
        land(conn)
        print("Test Complete.")

if __name__ == "__main__":
    main()
