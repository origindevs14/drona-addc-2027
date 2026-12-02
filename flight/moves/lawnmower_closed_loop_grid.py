"""
custom_test7.py
================
STANDALONE SCRIPT — NO DEPENDENCIES
Copy this single file to the Pi and run with: python3 custom_test7.py

Features:
- "Closed-Loop" Rigid Grid Pre-Calculation (Eliminates accumulated GPS drift)
- Lawnmower Search Pattern (Zig-Zag)
- Gyro-Integrated Perfect Turns at Every Corner
- GOTO Waypoints (Altitude Locked)
- Buffer-Flushed Heading Reads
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
FORWARD_SPEED_MPS   = 1.0   # 1.0 m/s recommended for short legs to prevent overshoot!
HOVER_TIME_S        = 5.0   # Time to hover after every leg and turn

# --- LAWNMOWER PARAMETERS ---
NUM_PASSES          = 6         # Number of long parallel passes
SWATH_LENGTH_M      = 5.0       # Length of each long pass
SWATH_SPACING_M     = 2.5       # Distance between parallel passes (camera width)
START_TURN_DIR      = "RIGHT"   # "RIGHT" or "LEFT" for the very first turn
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

def set_yaw(conn, heading, speed=0, dir_ccw=0, is_relative=0):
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


def fly_to_target(conn, dest_lat, dest_lon):
    """Monitors flight to absolute waypoint."""
    set_goto_speed(conn, FORWARD_SPEED_MPS)
    goto_position(conn, dest_lat, dest_lon, TAKEOFF_ALT_M)

    start_time = time.time()
    
    # Calculate initial distance to generate a safe timeout
    lat, lon, _ = get_position(conn)
    initial_dist = distance_between(lat, lon, dest_lat, dest_lon) if lat else 10.0
    
    timeout = (initial_dist / FORWARD_SPEED_MPS) * 2.0  
    if timeout < 15.0: timeout = 15.0

    while time.time() - start_time < timeout:
        lat, lon, alt = get_position(conn)
        if lat is not None:
            dist = distance_between(lat, lon, dest_lat, dest_lon)
            print(f"  Flying... {dist:.1f}m remaining (Alt: {alt:.2f}m)")
            
            # Braking distance logic. If speed is very slow, we can trigger arrival earlier.
            arrival_radius = 0.5 if FORWARD_SPEED_MPS <= 1.0 else 0.8
            if dist < arrival_radius:
                print("  Destination reached!")
                return True
                
        goto_position(conn, dest_lat, dest_lon, TAKEOFF_ALT_M)
        time.sleep(0.5)
        
    print("  Timeout reached.")
    return False

def get_shortest_turn_angle(current, target):
    diff = (target - current) % 360
    if diff > 180: diff -= 360
    return diff

def execute_turn(conn, angle_deg):
    """Commands absolute yaw and corrects overshoots via Gyro."""
    if abs(angle_deg) < 1.0: 
        return # No turn needed
        
    print(f"\n[TURN] Yawning {angle_deg:.1f} degrees...")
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
    
    error_deg = angle_deg - actual_spin_deg
    
    if abs(error_deg) > 3.0:
        print(f"  -> Turn overshoot/undershoot detected! Correcting by {error_deg:.1f} deg...")
        corr_heading = (get_heading(conn) + error_deg) % 360
        set_yaw(conn, heading=corr_heading, speed=0, dir_ccw=0, is_relative=0)
        print("  Hovering 3s to settle correction...")
        time.sleep(3.0)
    else:
        print("  -> Turn was perfect.")

# =============================================================================
# RIGID GRID GENERATOR
# =============================================================================
def generate_lawnmower_grid(origin_lat, origin_lon, base_heading):
    """Pre-calculates all GPS waypoints to completely eliminate accumulated drift."""
    waypoints = []
    y_sign = 1 if START_TURN_DIR.upper() == "RIGHT" else -1

    for p in range(NUM_PASSES):
        y_offset_m = p * SWATH_SPACING_M * y_sign
        
        if p % 2 == 0:
            x_end_m = SWATH_LENGTH_M
            swath_heading = base_heading
        else:
            x_end_m = 0.0
            swath_heading = (base_heading + 180) % 360
            
        # 1. Swath Leg (Length)
        waypoints.append({
            'x': x_end_m, 
            'y': y_offset_m, 
            'heading': swath_heading, 
            'name': f"PASS {p+1} (Length)"
        })
        
        # 2. Spacing Leg (Width) - Skip on the very last pass
        if p < NUM_PASSES - 1:
            y_next_m = (p + 1) * SWATH_SPACING_M * y_sign
            spacing_heading = (base_heading + 90 * y_sign) % 360
            waypoints.append({
                'x': x_end_m, 
                'y': y_next_m, 
                'heading': spacing_heading, 
                'name': f"PASS {p+1} (Spacing)"
            })
            
    # Convert all X,Y offsets to absolute Lat/Lon coordinates
    for wp in waypoints:
        dist = math.sqrt(wp['x']**2 + wp['y']**2)
        angle_rad = math.atan2(wp['y'], wp['x'])
        bearing = (base_heading + math.degrees(angle_rad)) % 360
        wp['lat'], wp['lon'] = calculate_destination(origin_lat, origin_lon, bearing, dist)
        
    return waypoints


def main():
    print("="*60)
    print(" CUSTOM TEST 7 - CLOSED-LOOP RIGID GRID LAWNMOWER")
    print("="*60)
    
    try:
        conn = connect()
        if not wait_ready(conn): return
        if not set_mode(conn, 'GUIDED'): return
        if not arm(conn): return

        if not takeoff(conn, TAKEOFF_ALT_M):
            land(conn)
            return

        # =====================================================================
        # PHASE 1: EKF GLITCH COUNTER
        # =====================================================================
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
        # PHASE 3: GENERATE RIGID GRID
        # =====================================================================
        print("\n[PHASE 3] Generating GPS Rigid Grid...")
        origin_lat, origin_lon, _ = get_position(conn)
        base_heading = get_heading(conn)
        
        if origin_lat is None:
            print("Failed to acquire origin GPS. Landing.")
            land(conn)
            return
            
        print(f"  Origin: {origin_lat:.7f}, {origin_lon:.7f} | Base Heading: {base_heading:.1f}°")
        
        grid_waypoints = generate_lawnmower_grid(origin_lat, origin_lon, base_heading)
        print(f"  Generated {len(grid_waypoints)} perfect waypoints for the pattern.")


        # =====================================================================
        # PHASE 4: EXECUTE FLIGHT
        # =====================================================================
        for i, wp in enumerate(grid_waypoints):
            print(f"\n==================== {wp['name']} ====================")
            
            # 1. Turn to face the waypoint (calculate shortest turn angle)
            current_heading = get_heading(conn)
            turn_angle = get_shortest_turn_angle(current_heading, wp['heading'])
            
            if abs(turn_angle) > 3.0:
                execute_turn(conn, turn_angle)
            
            # 2. Fly to the Rigid GPS Coordinate
            print(f"\n  Executing {wp['name']} (Target Heading {wp['heading']:.1f}° at {FORWARD_SPEED_MPS} m/s)")
            fly_to_target(conn, wp['lat'], wp['lon'])
            
            # 3. Hover
            print(f"  Hovering {HOVER_TIME_S}s...")
            time.sleep(HOVER_TIME_S)

    except KeyboardInterrupt:
        print("\nInterrupted! Commanding LAND...")
    finally:
        print("\n[LANDING] Test Complete.")
        land(conn)

if __name__ == "__main__":
    main()
