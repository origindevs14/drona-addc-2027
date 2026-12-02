# How the Drone Script Works — a learning guide

Written for Origin / Team Drona. Everything here maps to real functions in `custom_test14_flight.py`
(names in `code font`). Read it top to bottom once, then keep it as a reference.

---

## 1. The big picture: who actually flies the drone?

**Not your Python script.** The Pixhawk running ArduCopter flies it. Your script is a *supervisor* that
sends high-level requests over a serial cable, about 2–20 times per second.

```
 Python script (Raspberry Pi)          Pixhawk (ArduCopter firmware)           Hardware
 ----------------------------          ------------------------------          --------
 "go to this lat/lon at 1 m/s"  --->   position controller   (≈ 50 Hz)
 "hold this heading"                       |  desired velocity
                                           v
                                       velocity controller
                                           |  desired lean angles
                                           v
                                       attitude controller   (≈ 400 Hz)
                                           |  desired rotation rates
                                           v
                                       rate controller  ---> motor mixing ---> ESCs ---> motors
        ^                                                       ^
        |  telemetry (position, attitude, mode, battery)        |  sensors: IMU, baro, GPS, compass
        +-------------------------------------------------------+
```

Why this matters:
- You never set motor speeds. You ask for a *position*, a *velocity*, a *mode*, or a *yaw*.
- If your script crashes or freezes, the Pixhawk keeps flying whatever it was last told (in GUIDED it
  holds position, or stops after a timeout). Your script is not the safety net; the RC transmitter and
  failsafe parameters are.
- Every "bug in the drone's behaviour" is one of three things: wrong request from the script, wrong
  autopilot parameter/setting, or bad sensor data (GPS, compass, vibration).

---

## 2. MAVLink: the language

The Pi and Pixhawk talk **MAVLink** over the UART (`/dev/ttyAMA0`, 921600 baud). It is a stream of small
binary messages. `pymavlink` packs and unpacks them for you.

| Concept | What it is | In the script |
|---|---|---|
| **Message** | A named packet with fields, e.g. `GLOBAL_POSITION_INT` (lat, lon, alt, velocity) | `veh.get('GLOBAL_POSITION_INT')` |
| **Heartbeat** | Sent about once a second by the Pixhawk; contains the flight *mode* and *armed* flag | `veh.mode()`, `veh.armed()`, `link_ok()` |
| **Stream request** | Telling the Pixhawk how often to send each message (`MAV_CMD_SET_MESSAGE_INTERVAL`) | `_request_streams()` |
| **Command** (`COMMAND_LONG`) | "Do this one thing" with up to 7 numbers; the Pixhawk replies with an **ACK** | `command_long()`, `command_with_ack()` |
| **Setpoint** (`SET_POSITION_TARGET_*`) | "Fly toward this target" — used in GUIDED mode | `goto()`, `velocity_ned()` |
| **System/component ID** | Address of the Pixhawk (usually system 1, component 1) | `self.sysid`, `self.compid` |

**The reader thread.** `_reader()` loops forever, reads every incoming message, and stores the newest of
each type with a timestamp. The rest of the script just asks "what's the latest `ATTITUDE`?" and gets an
instant answer. A **lock** (`send_lock`) makes sure two threads never write to the serial port at once.

**ACK results.** `0` = accepted, `4` = failed, `5` = in progress, `1` = temporarily rejected (retry),
`3` = unsupported. `command_with_ack()` sends, waits up to 3 s for the ACK, and retries.

**Always verify by reading back.** A command being accepted does not mean it happened. After
`set_mode`, the script waits until the heartbeat *says* the mode changed. After `arm`, it waits until
`armed()` is true. This "send → confirm from telemetry" pattern is used everywhere.

---

## 3. Units cheat sheet (the source of many bugs)

| Field | Raw unit | Convert to |
|---|---|---|
| `lat`, `lon` | degrees × 1e7 (integer) | `/ 1e7` → degrees |
| `relative_alt` | millimetres above home | `/ 1000` → m |
| `vx`, `vy`, `vz` | cm/s (north, east, **down**) | `/ 100` → m/s |
| `hdg` | centi-degrees (0–35999) | `/ 100` → degrees |
| `ATTITUDE.roll/pitch/yaw` | radians, yaw −π … +π | `math.degrees` |
| `SYS_STATUS.voltage_battery` | millivolts | `/ 1000` → V |

Frames use **NED**: North, East, **Down**. Up is *negative*. A climb of 3 m is `z = −3` in local NED,
and `vz = −1` means rising at 1 m/s. This trips everyone once.

---

## 4. Modes

ArduCopter behaves according to its **flight mode**. Relevant ones:

- **GUIDED** — the autopilot accepts commands from a computer (takeoff, go-to, velocity). *This is where
  the script lives.*
- **LAND** — descend straight down and disarm on touchdown.
- **STABILIZE / ALT_HOLD / LOITER** — pilot modes. Your pilot flips to one of these to take over.

`set_mode('GUIDED')` sends `SET_MODE` with a number from `conn.mode_mapping()` (e.g. GUIDED = 4,
LAND = 9 for Copter). It resends once per second until the heartbeat confirms.

**The pilot-override rule.** If the mode is ever *not* GUIDED while the script is flying, someone else
took control. `check_control()` raises `PilotOverride` and the script stops sending commands. The script
must never fight the pilot.

---

## 5. Arming and takeoff

### Arm
`MAV_CMD_COMPONENT_ARM_DISARM` with param1 = 1. The Pixhawk runs **pre-arm checks** (GPS lock, EKF
healthy, compass, accelerometer, battery, RC present…). If one fails, arming is refused and the reason
appears in `STATUSTEXT` messages — `arm()` prints the last few.

After arming in GUIDED, the motors idle. If no takeoff comes within the **auto-disarm delay**
(`DISARM_DELAY`, default ~10 s), the Pixhawk disarms itself. That is why `ARM_TO_TAKEOFF_DELAY_S` is
short.

### Takeoff
`MAV_CMD_NAV_TAKEOFF` with param7 = altitude (m above the *takeoff point*). Only works in GUIDED, armed.
The autopilot climbs vertically on its own. The script then **polls** `relative_alt` and declares
success when `alt ≥ 0.9 × target` (`TAKEOFF_REACHED_FRAC`). It aborts if altitude stops rising for 6 s.

Important: the takeoff command carries *no yaw*. Whatever the drone does with heading during climb is
decided by the autopilot's defaults (parameter `WP_YAW_BEHAVIOR`) unless you send yaw yourself.

---

## 6. Flying forward — the math

### 6.1 Choosing the target point
You know: current lat/lon, a **heading** `θ` (degrees clockwise from north), and a distance `d` (m).
You need the destination lat/lon. `calculate_destination()` uses the standard great-circle formula on a
sphere of radius `R = 6 371 000 m`:

```
δ  = d / R                      (angular distance, radians)
φ2 = asin( sin φ1 · cos δ  +  cos φ1 · sin δ · cos θ )
λ2 = λ1 + atan2( sin θ · sin δ · cos φ1 ,  cos δ − sin φ1 · sin φ2 )
```
(φ = latitude, λ = longitude, all radians.)

**Simple flat-ground version** (accurate enough for ≤ 100 m, and easier to remember):
```
north = d · cos θ        east = d · sin θ
Δlat  = north / 111 320                      (metres per degree of latitude)
Δlon  = east  / (111 320 · cos(lat))         (degrees shrink with latitude)
```
Example: θ = 90° (due east), d = 10 m → north = 0, east = 10 m → Δlon ≈ 10 / (111 320 · cos 8.5°) ≈ 0.0000908°.

### 6.2 Distance remaining
`distance_between()` is the **haversine** formula:
```
a = sin²(Δφ/2) + cos φ1 · cos φ2 · sin²(Δλ/2)
d = 2R · atan2( √a , √(1−a) )
```
The script recomputes this ~20× a second and declares "arrived" when `d < WAYPOINT_ACCEPTANCE_M`.

### 6.3 The setpoint message
`goto()` sends `SET_POSITION_TARGET_GLOBAL_INT`:
- lat/lon as integers (`× 1e7`), altitude in metres, in frame `GLOBAL_RELATIVE_ALT_INT`
  (altitude relative to home, not sea level).
- A **type mask**: a 12-bit number where each bit means "ignore this field". For a position goto we ignore
  velocity (bits 3–5), acceleration (bits 6–8), and yaw-rate (bit 11). Yaw (bit 10, value 1024) is ignored
  *unless* we supply a heading.

| Bit | Value | Ignore… |
|---|---|---|
| 0,1,2 | 1,2,4 | position x,y,z |
| 3,4,5 | 8,16,32 | velocity |
| 6,7,8 | 64,128,256 | acceleration |
| 10 | 1024 | **yaw** |
| 11 | 2048 | **yaw rate** |

You send it **once** and the autopilot flies there by itself — you do not need to keep resending (the
script resends only if progress stalls).

### 6.4 Speed
`MAV_CMD_DO_CHANGE_SPEED` (param1 = 1 ground speed, param2 = m/s) sets the cruise speed for the
position controller. Time to cover the leg ≈ `d / v` + a couple of seconds of acceleration.

### 6.5 Velocity setpoints (used for braking and centring)
`velocity_ned(vn, ve, vd)` sends `SET_POSITION_TARGET_LOCAL_NED` with only velocity fields used.
"Stop" is `(0,0,0)`. **Unlike a position goto, velocity setpoints expire**: if you stop sending them for
`GUID_TIMEOUT` (≈ 3 s) the autopilot drops to zero velocity. So you resend at ≥ 2 Hz.

Converting a *body-frame* velocity (forward `vf`, right `vr`) to *world* NED, with heading `ψ`:
```
vn = vf · cos ψ  −  vr · sin ψ
ve = vf · sin ψ  +  vr · cos ψ
```
This is just a 2-D rotation matrix. Check it: heading east (ψ = 90°), `vf = 1` → `vn = 0`, `ve = 1`. ✔

---

## 7. Yaw (rotation) — the part that caused trouble

### 7.1 Conventions
- Heading/yaw: degrees **clockwise from north**, 0° = north, 90° = east.
- MAVLink attitude yaw is radians, −π…+π; position setpoints take yaw in radians too.
- Wrap helpers: `wrap360(a) = a % 360` and `wrap180(a) = (a + 180) % 360 − 180`.

### 7.2 Shortest-turn error
Never subtract headings raw. `target = 350°`, `current = 10°` → raw difference `340°`, but the real error
is `−20°` (turn left 20°):
```
error = wrap180(target − current)
```
Use this wherever you compare headings.

### 7.3 How the drone actually turns
When a setpoint includes a yaw angle, the **attitude controller** rotates toward it at a limited rate
(`ATC_RATE_Y_MAX`, `ATC_ACCEL_Y_MAX`, and slew limits). A 15° correction normally takes about a second.

When a setpoint **ignores** yaw (mask bit 1024), the autopilot decides heading itself using
`WP_YAW_BEHAVIOR`:
- 0 = never change heading
- 1 = face the next waypoint
- 2 = face along the path of travel (default in many setups)
- 3 = face along the path, only when above a speed

And it also **cancels any earlier `CONDITION_YAW`** you sent. So a position command that ignores yaw
can silently undo a yaw command made a moment before. This is the likeliest mechanism for unexplained
rotation.

### 7.4 Two common ways to control yaw
1. **Yaw inside every setpoint** (what v14 does): set the yaw field and clear bit 1024. Simple and robust.
2. **`MAV_CMD_CONDITION_YAW`**: a separate "turn to X degrees at Y deg/s" command. It is erased by later
   yaw-ignoring setpoints, which is why it was unreliable.

### 7.5 Where yaw can still go wrong (not your code)
The autopilot's *own idea* of heading comes from the **EKF** (fusing gyro + compass + GPS). If the compass
is disturbed (motors, battery wires, the Pi, a magnetic mount), the EKF can **jump** its yaw, and the
drone turns to match the "new truth". Code cannot detect that from the heading alone — only compass
variance in the log and the flight path can. That is why the Pixhawk log matters.

---

## 8. Landing

1. `set_mode('LAND')` → the autopilot descends straight down at `LAND_SPEED`, slows near the ground
   (`LAND_SPEED_HIGH`/`LAND_ALT_LOW`), and runs a **land detector** (motors at minimum, no climb, low
   vibration for ~1 s).
2. On detection it **disarms** and the motors stop.
3. The script watches `armed()` and altitude. In v14 it declares "touchdown" after altitude < 0.2 m for
   1.5 s — and then exits **without disarming**. If the land detector never fires, the drone stays armed on
   the ground. That is a weakness; the rewrite will force-disarm after a confirmed landing.

---

## 9. Threads and timing

| Thread | Job |
|---|---|
| Reader | continuously read MAVLink, cache newest of each message |
| Main | run the mission state machine step by step |
| Logger | write a CSV row ~10 Hz |
| QR poller / camera / decoder | keep the newest QR result fresh |

Rules the script follows: never block forever (every wait has a timeout), never trust stale data
(`max_age` on every read, abort if telemetry is > 2 s old), and sleep 20–50 ms in loops so the CPU is
not pinned.

---

## 10. The mission as a state machine

```
 CONNECT → PREFLIGHT → (typed "FLY") → ARM → TAKEOFF → HOLD 5 s → LEG (search QR) → STOP on QR
                                                                      ↓ no QR / arrived
                                                                     LAND → (disarm)
 Any phase:  mode changed by pilot → stop commanding.   Link lost / error → LAND (if we armed it).
```
Each arrow is a function that **returns when its condition is met or raises on failure**. Reading
`run()` top to bottom shows the whole flight.

---

## 11. The QR side: camera geometry and the math

### 11.1 Ground footprint
Camera at height `h` looking straight down with horizontal field of view `HFOV`:
```
ground width  W = 2 · h · tan(HFOV / 2)
ground height H = W · (image_height / image_width)
```
At h = 3 m, HFOV = 45.6° → W ≈ 2.52 m, H ≈ 1.88 m (for a 4:3 sensor).
→ A QR more than ~1.1 m off your flight line is simply **never in the picture**.

### 11.2 Pixels per module (the number that decides decodability)
```
ground sample distance  GSD = W / image_width_px          (metres per pixel)
pixels per module       ppm = module_size_m / GSD
```
Example: 1456 px wide, W = 2.52 m → GSD = 1.73 mm/px. A 27 cm QR with 21 modules → 12.9 mm/module →
`ppm ≈ 7.4`. Decoding needs roughly **≥ 3–5 ppm sharp**. Downscale to 728 px wide and you halve it.

### 11.3 Motion blur
```
blur_px = speed · exposure / GSD
```
At 1 m/s, 10 ms exposure, GSD 1.73 mm → 5.8 px of smear — nearly a whole module. At 2 ms → 1.2 px.
This is why exposure time matters more than almost any other camera setting while flying.

### 11.4 Time in view
Along the flight direction the code is visible for about `(H − qr_size) / speed`. At 1 m/s ≈
`(1.88 − 0.27) / 1 ≈ 1.6 s`, i.e. ~48 frames at 30 fps, but only a handful are sharp enough.

### 11.5 Confirming a QR (`no_frames` idea)
A QR has built-in error detection, so a single decode is already trustworthy. A vote (N agreeing frames
in a short window) only protects against freak misreads. Larger N = fewer false positives but you need
more sharp frames while moving; smaller N = faster but slightly riskier. 2 is a sensible start.

### 11.6 Pixel offset → metres (only for centring)
```
right_m = h · dx · tan(HFOV/2)                  (dx = −1 … +1 across the image)
down_m  = h · dy · tan(HFOV/2) · (img_h/img_w)
```
Then rotate with the heading matrix from §6.5 to get north/east velocities.

---

## 12. Safety patterns worth stealing

- **Typed confirmation** before arming ("FLY").
- **Pre-flight gate**: GPS, EKF flags, compass variance, battery (warn only without a power module).
- **Timeouts everywhere**, abort on stale telemetry.
- **Pilot always wins**: mode change → stop commanding, never fight.
- **Log everything** to CSV so the next flight is debugged from data, not memory.
- **Test without props**, then tethered, then free — and have an RC emergency-stop switch.

---

## 13. How to learn this properly (not vibe-coding)

1. **Run ArduPilot SITL** (the simulator that ships with ArduPilot) on your laptop. It speaks real MAVLink,
   so these exact scripts run against it with zero risk. Change one thing at a time and watch what happens.
2. **Read the messages live** in Mission Planner → *Ctrl+F → MAVLink Inspector*, while your script runs.
3. **Write the tiny scripts yourself** in this order: connect + print heartbeat → read `ATTITUDE` →
   arm/disarm on the bench (no props) → `set_mode` → takeoff in SITL → `goto` in SITL → yaw in SITL →
   land.
4. **Read the docs**: ArduPilot "Copter Commands in Guided Mode" and the MAVLink message definitions for
   `SET_POSITION_TARGET_GLOBAL_INT`, `SET_POSITION_TARGET_LOCAL_NED`, `COMMAND_LONG`.
5. **Exercises**:
   - Compute the lat/lon 25 m north-east of a point by hand (both formulas) and compare.
   - Given a 6 mm module QR, 2 m/s flight and 1/500 s exposure, compute blur in pixels.
   - Turn 350° → 20°: which way and how far? Then 20° → 350°.
   - Explain why a velocity setpoint sent once stops working after a few seconds, but a position goto does not.

---

## 14. Glossary

**EKF** — filter that fuses sensors into position/velocity/attitude estimates. **GUIDED** — mode for
computer control. **NED** — North-East-Down coordinate frame. **Type mask** — bits telling the autopilot
which setpoint fields to ignore. **ACK** — the Pixhawk's reply to a command. **GSD** — metres per pixel on
the ground. **ppm** — pixels per QR module. **HDOP** — GPS horizontal accuracy indicator (lower is better).
**Failsafe** — an automatic reaction (land, return, hold) when the RC link, battery or GCS link is lost.
