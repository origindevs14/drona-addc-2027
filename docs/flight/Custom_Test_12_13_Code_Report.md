# Custom Test 12 & 13 — Code Workings, Failure Analysis and the v14 Rewrite

**Team Drona · 13 Oct 2026**
Original files: `custom_test12.py` (camera + QR server) and `custom_test13.py` (flight script)
New files: `custom_test14_server.py`, `custom_test14_flight.py`, `custom_test14_sim.py` (laptop simulator)

> **How to read this.** Every claim is tagged where it matters:
> **[code]** read directly from your scripts · **[measured]** I ran it in a sandbox · **[source]** checked against ArduPilot Copter‑4.5 source (`mode_guided.cpp`) · **[hypothesis]** plausible but not provable from code alone — the v14 log is built to settle it.
> Your firmware version is unknown to me; check yours in Mission Planner → Messages (`ArduCopter V4.x.x`).

---

## 0. Read this first

### What you reported
1. The yaw correction (about 15°) rotates/tilts the drone when it shouldn't.
2. The QR is not read at 3 m altitude.

### Short answers

**QR not read at 3 m.** Three independent weaknesses, plus a physics question I can't answer without your lens:

- **[measured]** `custom_test12` calls `zxingcpp.read_barcodes()` without `return_errors=True`. In that mode the library returns *only fully decoded* codes. So the "detected" flag you built for early braking **never fires before a decode** — in 120 undecodable test frames the default call returned nothing every time, while `return_errors=True` returned a located quad in 10 of them (the marginal band). Your "detect → brake → decode" idea was never actually running; it was "decode → brake".
- **[code]** The decoder sees a **1280×720 resample** of a 1456×1088 sensor (−12 % resolution, cropped vertical field), under **auto exposure** (long exposures = motion/vibration blur), and nothing sets focus: `LensPosition` is a no-op on a manual M12 lens.
- **[measured]** Whether 3 m is physically readable depends on the lens: for a 27 cm code and full resolution you get **3.5 px/module (2.8 mm), 5.0 (4 mm), 7.5 (6 mm), 9.9 (8 mm)**. ZXing needs ≳3 px/module sharp and ≳4–5 once blur is present (Section 5). I need your lens focal length to say which row you are in.

**Yaw "15° tilting".** `custom_test13`'s correction is structurally unable to see or fix the problem it targets:

- **[code]** Its 5 s gyro window starts *after* takeoff + 4 s settle, so a spin that happens during the climb is never measured.
- **[source]** In Guided mode every setpoint with yaw ignored calls `auto_yaw.set_mode_to_default(false)`. Your `send_velocity()` spam and your yaw-ignored `GOTO`s therefore **hand heading back to the autopilot's default yaw behaviour (`WP_YAW_BEHAVIOR`)** every time, silently cancelling the `CONDITION_YAW` you just sent.
- **[code]** Threshold is 3°, no verification, 5 s blind sleep, wall-clock integration.
- **[hypothesis]** The *physical* rotation itself is most likely a compass/EKF yaw event after takeoff (motor-current magnetic interference or a wrong initial yaw). A script cannot fix that; v14 measures it correctly, refuses to over-correct, and logs the evidence so one flight tells us which it is.

### What is in the box

| File | What it is |
|---|---|
| `custom_test14_server.py` | Replaces `custom_test12.py`. Same ports/endpoints plus `/reset`, `/config`; real "detected" state; full-res decode; exposure/ppm reporting |
| `custom_test14_flight.py` | Replaces `custom_test13.py`. Explicit yaw hold, continuous yaw monitor, pre-flight gate, brake → decode → optional centring → land, CSV flight log |
| `custom_test14_sim.py` | Laptop simulator (fake ArduCopter + fake QR) to dry-run the *whole* mission logic without a drone |
| this report | Workings, findings, procedure |

### First 30 minutes on the field (props OFF)
1. Start the server, open `http://<pi>:5001/config` — confirm `"return_errors_supported": true` (if false: `/usr/bin/python3 -m pip install -U --break-system-packages zxing-cpp`).
2. Put the QR on the floor, hold the camera **3 m above it, pointing straight down**. Read `http://<pi>:5001/latest_decode`: note `ppm`, `side_px`, `exposure_us`, `decoded`. Decision table in Section 8.2.
3. `python3 custom_test14_flight.py --dry-run` — checks GPS, EKF, compass variance, **battery voltage (it will block while the power module is dead)**, QR server.
4. Only then think about flying.

### A correction to my previous message
I reviewed your scripts from a summary, not the code, and two points were wrong for `custom_test13`: it **does** initialise `conn = None` (no `NameError`), and its `get_heading()` **does** flush the buffer. The real problems are the ones listed below. Sorry for the noise.

---

## 1. How the two scripts fit together

```
 IMX296 ──CSI──► Raspberry Pi 5 (picamera2, YUV420)
                      │  Y (luminance) plane
                      ▼
   ┌────────────────────────────────────────────────┐
   │ custom_test12 server  (ONE process)            │
   │  CameraThread ─► StreamBroadcaster loop        │
   │    zxing decode → state flags → overlay → JPEG │
   │  :5001  /video  /latest_decode  /stats  /focus │
   │  :5000  /telemetry   ◄── SIMULATED random data │
   └───────────────────────┬────────────────────────┘
                           │ HTTP JSON over 127.0.0.1
   ┌───────────────────────▼────────────────────────┐
   │ custom_test13 flight script (SEPARATE process) │
   │  QRScanner.check_qr() polls /latest_decode     │
   │  pymavlink ── UART /dev/ttyAMA0 @921600 ──►    │
   │                       Pixhawk TELEM2 (ArduCopter)
   └────────────────────────────────────────────────┘
```

The two processes only share the HTTP endpoint. The flight script never touches the camera unless the server is down (then it opens its own — see T13‑8).

---

## 2. `custom_test12.py` — how it works

### 2.1 Block map (your line numbers)

| Lines | Block | What it does | Status |
|---|---|---|---|
| 23–82 | Telemetry app (port 5000) | Flask app serving `/telemetry`. A thread rewrites a dict once a second with `random` satellites/vibration/battery and a fake heading that rotates 3°/s | **Simulated** — nothing here is real data |
| 84–107 | Video config | `RESOLUTION=(1280,720)`, `JPEG_QUALITY=40`, `TARGET_FPS=30`, `ENABLE_SCORING=False`, `BYPASS_ALL_DETECTION=False`, scoring weights | |
| 109–302 | Scoring functions | Five heuristic checks (size, aspect, geometry, contrast, 1:1:3:1:1 pattern) | **Dead code** while `ENABLE_SCORING=False` |
| 304–305 | `latest_decode` | Shared dict `{text, detected, timestamp}` | |
| 307–328 | Picamera2 setup | Video config 1280×720 **YUV420**, `FrameRate=30`, `buffer_count=2`; then `set_controls(LensPosition=0.0)` | Auto exposure ON (the print says so) |
| 330–355 | `CameraThread` | Loops `capture_array()`, slices the Y plane `[:h,:w]`, stores as `self.frame` | No frame counter |
| 368–566 | `StreamBroadcaster._process_loop` | The whole pipeline, one thread (below) | |
| 570–590 | `generate_frames` | MJPEG generator, copies the newest JPEG to each client | |
| 592–671 | Flask routes | CORS, `/focus/<v>`, `/`, `/stats`, `/latest_decode`, `/latest_detection`, `/video` | |
| 673–692 | Runner | Video app in a daemon thread, telemetry app in the main thread | |

### 2.2 Per‑frame algorithm (`_process_loop`)

1. Take `camera_thread.get_latest_frame()` (the Y plane). If none, sleep 3 ms and retry.
2. `cv2.cvtColor(gray → BGR)` — done for **every** frame, to draw coloured overlays.
3. `zxingcpp.read_barcodes(gray, QRCode, try_rotate=False, try_downscale=True, try_invert=True)`.
4. For each result build a `metrics` dict (corners, centre, `base_score` 1.0 if text else 0.7). With scoring off no geometry is checked.
5. **Detection flag:** if any result → `detection_hits += 1`; when `≥ DETECTION_FRAMES (2)` → `latest_decode["detected"]=True`, `timestamp=now`. No result → `detection_hits=0`.
6. **Decode verification:** if a result had text: same text as last → `consecutive_hits += 1`, else restart at 1; at `≥ 3` → set `text`, `detected`, `timestamp`, print "QR VERIFIED". No decoded text → `frames_without_qr += 1`.
7. **Clear:** when `frames_without_qr > 15` (≈0.5 s) everything resets, including `timestamp=None`.
8. Draw boxes/labels, `cv2.imencode(".jpg", q=40)`, publish under a lock.
9. Sleep to hold `TARGET_FPS`.

### 2.3 Quirks and consequences

| ID | Quirk | Evidence | Consequence |
|---|---|---|---|
| **T12‑1** | `return_errors` not set → results contain only successful decodes → `detected` ≡ `decoded` | **[measured]** 0/120 vs 10/120 located | Early‑brake trigger doesn't exist; the 2‑frame "detection" is just a faster decode |
| **T12‑2** | 1280×720 requested from a 1456×1088 sensor | **[code]** | ISP resamples: −12 % linear resolution and cropped vertical FOV. At 3 m that is ≈0.6–1 px/module lost |
| **T12‑3** | Decode, BGR conversion, drawing and JPEG all in one thread | **[code]** | A slow frame slows both video and decode; frame rate not guaranteed (the report's "60 fps" claim is not supported — 30 is requested, achieved fps unmeasured) |
| **T12‑4** | No frame IDs; loop paced by `sleep()` | **[code]** | The same frame can be processed twice → "2 consecutive frames" / "3 consecutive frames" may be one real frame |
| **T12‑5** | One missed frame zeroes `detection_hits` / restarts `consecutive_hits` | **[code]** | At marginal px/module (≈50 % per‑frame success) verification is much harder than it needs to be |
| **T12‑6** | `LensPosition` set on the camera | **[code]** | Ignored by a fixed/manual M12 lens. The web page "Focus" buttons do nothing. Focus must be set by hand on the lens barrel |
| **T12‑7** | Auto exposure | **[code]** (the print says "auto-exposure ON") | In shade/indoors AE picks long exposures: motion + vibration blur (Section 5.3) |
| **T12‑8** | `/latest_decode` has no age field and no reset | **[code]** | Clients must guess staleness (this is how T13‑7 happens) |
| **T12‑9** | Telemetry on :5000 is random | **[code]** | Anything the GCS shows from here (battery 14.5–16.5 V, 8–14 satellites) is fake. Real MAVLink telemetry is still not wired in |
| **T12‑10** | Scoring block is ~200 lines of dead code | **[code]** | Report text about "5‑check scoring" describes a disabled path |

---

## 3. `custom_test13.py` — how it works

### 3.1 Mission timeline (what actually happens, in order)

| # | Step | Code | Real duration / notes |
|---|---|---|---|
| 1 | Start QR source | `QRScanner()` probes `:5001` (0.8 s timeout); if absent starts **its own** camera thread | |
| 2 | Connect | `mavlink_connection`, `wait_heartbeat`, `request_data_stream_send(ALL, 4 Hz)` | All streams (incl. position) at 4 Hz |
| 3 | GPS | wait ≤60 s for `fix_type ≥ 3` | Only pre‑flight check. No EKF/compass/battery check |
| 4 | GUIDED, ARM | ack‑checked | `arm()` then **sleeps 6 s** with no setpoints |
| 5 | Takeoff | `MAV_CMD_NAV_TAKEOFF` 3 m; waits for ≥92 % altitude | Command ACK ignored |
| 6 | Settle | `send_velocity(0,0,0)` every 0.2 s for 4 s | Zero *velocity*, not position hold |
| 7 | Yaw measure | `EXTRA1 @20 Hz`; 5 s loop: `send_velocity(0,0,0)` + integrate `ATTITUDE.yawspeed × wall‑clock dt` | Window starts ≈ 13 s after arming |
| 8 | Counter‑yaw | if `|spin| > 3°`: `CONDITION_YAW` absolute = `heading − spin`, `sleep(5)` | No verification |
| 9 | Plan | read position + heading; `calculate_destination(heading, 10 m)` | |
| 10 | Transit | `DO_CHANGE_SPEED 1 m/s`; `GOTO` (yaw ignored); loop: HTTP poll → `get_position` → re‑`GOTO` every 0.5 s | See T13‑5/6 |
| 11a | Detected | `brake_and_centralise`: alternate `send_velocity(0)` and `GOTO(old position)` at 10 Hz for 3 s, then 3 s more | |
| 11b | Arrived | hold 3 s | |
| 12 | End | `finally: land(conn)` | Always |

### 3.2 Quirks and consequences

| ID | Quirk | Evidence | Consequence |
|---|---|---|---|
| **T13‑1** | Yaw window blind spot | **[code]** step 7 starts after 6 s + climb + 4 s | A spin during climb/settle is not seen. The correction may be 0, partial or wrong |
| **T13‑2** | `dt` is wall‑clock between reads, not message time | **[code]** | During the 4 s settle nothing reads the serial port; the backlog is read in a burst with `dt≈0` → under‑integration; jitter adds error |
| **T13‑3** | Every yaw‑ignored setpoint resets the yaw mode | **[source]** `set_velocity → set_velaccel → set_yaw_state → auto_yaw.set_mode_to_default(false)`; `set_destination` likewise | `CONDITION_YAW` is cancelled by the next setpoint; heading reverts to `WP_YAW_BEHAVIOR` logic |
| **T13‑4** | "Hover" is velocity‑zero spam; braking alternates velocity and position setpoints | **[code]** | Velocity mode has no position loop → drifts and leans against wind. Alternating sub‑modes at 10 Hz makes the controller restart on every message → jerky attitude |
| **T13‑5** | `get_position()` flushes the buffer then blocks for the *next* position message | **[code]** + 4 Hz stream | The "10 Hz" scan loop really runs ≈3–4 Hz (≈0.25 m of travel per iteration at 1 m/s) |
| **T13‑6** | `GOTO` re‑sent every 0.5 s | **[source]** a Pos‑mode `set_destination` overwrites the target and zeroes velocity/accel targets each time (WP‑nav path re‑plans) | Needless disturbance to a smooth trajectory |
| **T13‑7** | Freshness test uses `or`: `(now − ts < 5.0) or (ts ≥ min_timestamp)` | **[code]** | Wrong logic; a sighting seconds old counts. In the camera fallback path `latest_payload` is never cleared |
| **T13‑8** | Fallback opens a second `Picamera2` | **[code]** | Two programs can't both own the camera; only works if the server is *not* running |
| **T13‑9** | Detection only stops the drone; "centralise" just holds the old position; nothing decodes; ends in LAND | **[code]** | Report text about centring/descent/decode isn't implemented here |
| **T13‑10** | `finally: land(conn)` on every path | **[code]** | If the pilot switches mode (or a failsafe fires) the script sets LAND over their head |
| **T13‑11** | No pre‑flight beyond GPS fix, no typed confirmation | **[code]** | With the power module dead the FC reports no battery voltage — the script flies anyway |
| **T13‑12** | Brake target is the position captured at trigger time | **[code]** | The drone has moved on by then (latency × 1 m/s) → target is behind it → it backs up |

---

## 4. Findings

### 4.1 QR not read at 3 m — ranked

**C1 · Blur (most likely).** Three sources, all unmeasured so far: (a) exposure — auto exposure may pick 10 ms+; at 1 m/s that smears 4–8 px (table 5.3), more than a module; (b) vibration — 0.1° of jitter at 3 m shifts the image 3 px; (c) focus — a hand‑focused M12 lens set for far field is soft at 3 m (your own Camera & Lens reference warned about this for the 8 mm case). v14 now reports `exposure_us` and `gain`, and a hover‑still test separates (a) from the rest.

**C2 · Resolution.** Depends on lens; see 5.2. If your lens is 2.8 mm the answer is "physically marginal at 3 m even when sharp"; at ≥4 mm it should be fine at full resolution.

**C3 · Pipeline.** T12‑1 (no early detection), T12‑2 (downscale), T12‑4/5 (verification fragile). These make a marginal situation fail more often than the optics alone would.

**C4 · Geometry.** At 90° nadir the code is visible only when almost directly below. In‑view time at 1 m/s is 2.8 s (4 mm), 1.9 s (6 mm), 1.4 s (8 mm) of along‑track footprint. At ~9–15 decode fps that is 13–40 frames — enough if each frame has a fair chance, not if each has 20 %.

**C5 · Light/print.** Glare on laminate, shadows, low contrast — handled by the CPL/exposure advice in your lens reference; not a code issue.

### 4.2 Yaw — what really happens

**What test13 does**, annotated:

1. *Settle 4 s with velocity‑zero spam* — every message resets yaw mode to default **[source]**; not observed by the spin window.
2. *Measure 5 s* — integrates `yawspeed` with wall‑clock `dt`; still sending yaw‑ignored setpoints.
3. *Counter‑yaw* — one `CONDITION_YAW`, then 5 s of silence (so the fixed yaw survives those 5 s).
4. *Hand‑back* — the first `GOTO` (yaw ignored) resets yaw to default again.

**Why a correction can happen when none is needed.** Gyro integration drifts with any bias or vibration‑rectified offset: 0.4°/s over 12 s = 4.8°; 1°/s = 12° **[measured]**. With a 3° threshold, an unbiased‑looking hover can "need" a 15° fix that is just an artefact. v14: ground bias calibration, 5° dead‑band, and a cross‑check against EKF yaw steps.

**Why the vehicle really rotates (the cause behind your 45° compensation last year).** Candidates, with the discriminating signature the v14 log records:

| spin_deg | jump_deg | Other evidence | Reading |
|---|---|---|---|
| ≈ +X | ≈ −X | STATUSTEXT with `EKF` / `yaw` text | **EKF yaw reset** — the controller is chasing a new heading estimate. Compass/GPS‑yaw problem (H1) |
| ≈ X | ≈ 0 | no EKF text; rotation starts when setpoints start | **Default yaw mode** turning the nose (H2). v14 holds explicit yaw, so this should vanish |
| grows linearly in a flat hover, `hdg_ekf` flat, jump 0 | | high `vibe_*` / `clip` | **Gyro artefact** (H3) — vibration/bias, not a real rotation |
| any | any | `roll`/`pitch` > 10° during the fix | **Lean** — if "tilting" meant attitude, not heading: competing setpoints or wind (H4) |

**What a script cannot fix (H1).** If the compass is disturbed by motor current or mounted near power leads, the EKF realigns yaw in the air and the airframe turns with it. Check in Mission Planner: the Messages tab right after takeoff for EKF yaw alignment lines (wording varies by version), `COMPASS_*` calibration quality, mag field length vs throttle in the dataflash log, GPS/compass mast distance from the power leads. Note the dead power module also removes current‑based compass‑motor compensation. As a belt‑and‑braces test setting you can use `WP_YAW_BEHAVIOR = 0` (never change yaw automatically).

**One limitation no script can remove:** if the EKF yaw is the thing that goes wrong in the air (simulated as `ekf_goes_bad` below), v14 restores the *nose* correctly but the 10 m leg bearing is computed from the EKF heading, so the track follows the corrupted number (2.5 m sideways drift in the simulation). Only fixing the compass fixes that.

### 4.3 Where the report and the code disagree (judges can ask)

| Report text | Code reality |
|---|---|
| 60 fps | 30 fps requested; achieved fps depends on decode load (v14 reports `decode_fps`) |
| 5‑check scoring + temporal tracker | `ENABLE_SCORING=False` in test12; v14 **omits** the block (it was disabled). If the TDR keeps describing it, re‑add it (functions unchanged in `combined_server.py`) or change the text |
| MAVLink STATUSTEXT / real telemetry to GCS | `:5000` is simulated |
| Braking, centring, descent, decode | test13 only stops and lands; v14 adds decode wait and *optional* centring, still no descent‑to‑drop logic |

---

## 5. Measurements (sandbox, synthetic but controlled)

### 5.1 Decode limits — ZXing‑C++ on a version‑1 QR, random rotation/sub‑pixel offset, 40 trials each

| Blur (Gaussian σ) | 2 px/mod | 2.5 | 3 | 3.5 | 4 | 5 |
|---|---|---|---|---|---|---|
| none | 100 % | 100 | 100 | 100 | 100 | 100 |
| 0.7 px | 95 | 100 | 100 | 100 | 100 | 100 |
| 1.2 px | 0 | 28 | **100** | 100 | 100 | 100 |
| 1.8 px | 0 | 0 | 0 | 12 | **100** | 100 |
| 4 px linear motion | 0 | 50 | 100 | 97 | 100 | 100 |

`cv2.QRCodeDetector.detect()` (detect‑only) needs ≈4–5 px/module once blur is present — **worse than ZXing's decode**. I tested it as an "earlier trigger" and dropped the idea.

**Caveat:** ideal print, no glare, no perspective, no JPEG. Real life needs roughly **+1 px/module margin**.

### 5.2 Pixels per module at nadir, 27 cm code (21 modules, 1.29 cm/module) — assumes your A3 print is 27 cm active; please confirm

| Lens | HFOV | Alt | Footprint | ppm @1456 px (v14) | ppm @1280 px (test12) |
|---|---|---|---|---|---|
| 2.8 mm | 83.8° | 3 m | 5.38 m | 3.48 | 3.06 |
| 2.8 mm | 83.8° | 4 m | 7.18 m | 2.61 | 2.29 |
| 4 mm | 64.2° | 3 m | 3.77 m | 4.97 | 4.37 |
| 4 mm | 64.2° | 4 m | 5.02 m | 3.73 | 3.28 |
| 6 mm | 45.4° | 3 m | 2.51 m | 7.45 | 6.55 |
| 6 mm | 45.4° | 4 m | 3.35 m | 5.59 | 4.91 |
| 8 mm | 34.9° | 3 m | 1.88 m | 9.94 | 8.74 |
| 8 mm | 34.9° | 4 m | 2.51 m | 7.45 | 6.55 |

Formula: `ppm = (code_cm/21) / (2·alt·tan(HFOV/2)·100/px)`, sensor 1456 px × 3.45 µm = 5.02 mm.

### 5.3 Motion blur in pixels at 1 m/s (GSD at 3 m)

| Lens | 1/100 s | 1/250 | 1/500 | 1/1000 |
|---|---|---|---|---|
| 4 mm | 3.9 px | 1.5 | 0.8 | 0.4 |
| 6 mm | 5.8 | 2.3 | 1.2 | 0.6 |
| 8 mm | 7.7 | 3.1 | 1.5 | 0.8 |

Angular vibration at 3 m (6 mm lens): 0.05° → 1.5 px, 0.1° → 3 px, 0.25° → 7.6 px, 0.5° → 15 px.

### 5.4 Decoder speed
Clean synthetic frames decode in ≈2 ms at 1456×1088, so decode is not the bottleneck there; real textured ground costs more. **I did not measure on the Pi 5** — read `decode_fps` from `/stats` on the real hardware.

---

## 6. What v14 changes

### 6.1 Server (`custom_test14_server.py`)

| Area | test12 | v14 |
|---|---|---|
| Detection | decode only (T12‑1) | `return_errors=True`: located‑but‑undecoded codes count, filtered by geometry (≥24 px side, roughly square, not most of the frame) |
| Resolution | 1280×720 resample | decoder gets the **full 1456×1088** Y plane |
| Video | same thread as decode | separate ISP‑downscaled `lores` stream (728×544), own thread, JPEG q50 at 20 fps |
| Threads | camera → processing/stream (one) | camera thread → **decoder thread** (waits for a *new* frame id) + **stream thread** |
| Verification | N consecutive frames | sliding window: detect = 2 of last 5 frames, verify = same text 3 of last 6 |
| State | `text/detected/timestamp` | adds `age_s`, `text_age_s`, `seq`, `offset`, `side_px`, `ppm`, `exposure_us`, `gain`, `decode_fps`, `server_time`; `/reset` endpoint |
| Exposure | auto | `AeExposureMode=Short` by default; optional fixed `EXPOSURE_US` + `ANALOGUE_GAIN` |
| Diagnostics | none | `/config` (real sensor mode), `/stats` (+ exposure), HUD shows ppm, fps, exposure |
| Focus route | pretends to work | returns an honest error if the lens has no motor |
| Telemetry :5000 | simulated | **unchanged — still simulated** |
| Off‑Pi testing | impossible | `DRONA_FAKE_CAMERA=1` renders a synthetic moving QR |

`/latest_decode` schema (v14):

```json
{
  "detected": true,  "decoded": false, "text": null,
  "timestamp": 1760367282.51,  "age_s": 0.04,  "text_age_s": null,
  "seq": 3,  "frame_id": 812,  "decode_fps": 14.6,  "server_time": 1760367282.55,
  "img": [1456, 1088],  "center_px": [731.2, 540.8],
  "offset": [0.004, -0.006],     // QR centre vs image centre, x right+, y DOWN+, ~-1..+1
  "side_px": 88.4,  "ppm": 4.21, "frame_decoded": false,
  "exposure_us": 2000,  "gain": 2.1
}
```

### 6.2 Flight script (`custom_test14_flight.py`)

| Area | test13 | v14 |
|---|---|---|
| MAVLink I/O | blocking reads inside helpers | one reader thread, cached messages, locked sends; explicit rates (ATTITUDE 20 Hz, position 10 Hz) |
| Yaw in setpoints | ignored (T13‑3) | **explicit in every setpoint** (`HOLD_HEADING=True`) |
| Hover | velocity‑zero spam | one position hold |
| Yaw measurement | 5 s window, wall‑clock `dt` | continuous from takeoff, `ATTITUDE` time stamps, true Euler yaw rate, ground‑learned bias; separate **EKF‑step detector** |
| Yaw action | >3° → blind fix + sleep | >5° (dead‑band); abort at >60°; wait until rotation stopped; fix by position hold + new yaw; **verify** by gyro; abort fix if lean >20° |
| Transit | `GOTO` every 0.5 s | `GOTO` once; re‑sent only after 4 s without progress |
| QR polling | in the control loop | background thread; flight loop reads cache |
| Freshness | `or` logic (T13‑7) | hit age ≤0.6 s **and** after leg start |
| Brake | alternate velocity/position 10 Hz, fixed 6 s | velocity‑zero only until ground speed <0.2 m/s (max 3 s), then **one** position hold at the *current* position |
| After stop | hold, then land | wait ≤8 s for a verified decode; optional vision centring; then land |
| Pilot override | ignored | mode ≠ GUIDED or heartbeat lost → stops commanding, does **not** send LAND |
| Pre‑flight | GPS fix | GPS fix/sats/HDOP, EKF flags, compass variance, battery voltage, QR server, recent `PreArm` messages; `--dry-run` |
| Confirmation | none | type `FLY` (or `--yes`) |
| Logging | prints | CSV @10 Hz + events file + every FC `STATUSTEXT` |
| Landing | always | only if this script armed and the pilot hasn't taken over |
| Camera fallback | yes | removed — one camera owner (the server) |

### 6.3 State machine (v14 flight)

```
PREFLIGHT ─► ARM ─► TAKEOFF ─► SETTLE ─► YAW_CHECK ─► TRANSIT ──detected──► BRAKE ─► ACQUIRE ─► LAND
   │ fail      │ fail   │ stall         │ >60°            │ arrived/timeout ───────────────────────► LAND
   ▼           ▼        ▼               ▼                 ▼
  exit     abort→land  abort→land   abort→land      (any phase) mode≠GUIDED ► STOP COMMANDING (pilot has it)
```

---

## 7. Configuration reference

### Server constants (`custom_test14_server.py`)
| Constant | Default | Change when |
|---|---|---|
| `EXPOSURE_US` / `ANALOGUE_GAIN` | `None` / `None` | `/latest_decode` shows `exposure_us` > ~4000 in daylight → try `2000` and `4.0`; keep the image bright enough to decode |
| `AE_SHORT` | `True` | Image too dark with AE short → set `False` |
| `QR_MODULES` | `21` | Your code isn't version 1 (affects only the `ppm` estimate) |
| `DETECT_MIN_HITS/WINDOW` | `2 of 5` | Too many false brakes → `3 of 5`; too few triggers → `1 of 3` |
| `DECODE_MIN_HITS/WINDOW` | `3 of 6` | Wrong text risk → raise; slow verification → lower |
| `MIN_SIDE_PX_UNDECODED` | `24` | Raise to reject junk, lower for smaller codes |
| `STREAM_FPS`, `JPEG_QUALITY` | `20`, `50` | GCS link too slow → lower |

### Flight constants (`custom_test14_flight.py`)
| Constant | Default | Meaning |
|---|---|---|
| `TAKEOFF_ALT_M`, `FORWARD_DISTANCE_M`, `FORWARD_SPEED_MPS` | 3.0, 10.0, 1.0 | Mission geometry |
| `YAW_CORRECTION_MODE` | `"auto"` | `"log_only"` = measure and log, never rotate (use for the first diagnosis flight); `"off"` |
| `YAW_DEADBAND_DEG` / `YAW_MAX_FIX_DEG` | 5 / 60 | No action below / abort above |
| `HOLD_HEADING` | `True` | Explicit yaw in all setpoints — leave on |
| `QR_TRIGGER` | `"detect"` | `"decode"` = brake only on a verified decode (never triggers while moving fast) |
| `QR_MAX_AGE_S` | 0.6 | Reject hits older than this |
| `CENTRE_ON_QR` | `False` | Turn on **only** after `--qr-axis-test` and with `CAM_HFOV_DEG` set to your lens |
| `CAM_IMG_*` signs | +1 / −1 | Image‑right = body right; image‑down = toward the tail |
| `MIN_BATT_V`, `REQUIRE_BATTERY_TELEMETRY` | 10.8, `True` | Set `MIN_BATT_V ≈ 3.6 V × cells`. The dead power module will block flights until fixed |
| `ARM_TO_TAKEOFF_DELAY_S` | 3.0 | test13 used 6 s (default `DISARM_DELAY` is 10 s) |

---

## 8. Field procedure

### 8.1 Run order
```bash
# Pi, session 1
/usr/bin/python3 custom_test14_server.py          # keeps the camera + QR state
# browser:  http://<pi>:5001/    /config    /latest_decode    /stats
# Pi, session 2
/usr/bin/python3 custom_test14_flight.py --dry-run
/usr/bin/python3 custom_test14_flight.py --qr-axis-test
/usr/bin/python3 custom_test14_flight.py                # asks you to type FLY
```
(Use `/usr/bin/python3` — same pyenv shadowing trap as before. Needs `zxing-cpp`, `opencv-python-headless`, `flask`, `numpy`, `pymavlink`, `pyserial`.)

### 8.2 QR at 3 m — decision table (props off, camera held at 3 m nadir over the QR)

| You see in `/latest_decode` | Meaning | Action |
|---|---|---|
| `ppm` < 3.5 | Not enough pixels | Longer lens, or fly lower (3 m → 2.5 m gives +20 %) |
| `ppm` ≥ 4.5, `decoded=false`, `exposure_us` > 4000 | Exposure blur | Set `EXPOSURE_US=2000` (+gain) |
| `ppm` ≥ 4.5, short exposure, still no decode, video looks soft | Focus | Re‑focus the M12 barrel at ~3 m with the live video, lock the grub screw |
| decodes while still, fails when you walk the camera at 1 m/s | Motion blur | Shorter exposure; check vibration |
| decodes in both | Optics fine | Next step is the vibration test in flight |

### 8.3 Yaw — recommended order
1. **Diagnosis flight:** `YAW_CORRECTION_MODE="log_only"`, `FORWARD_DISTANCE_M=3`. Compare `spin_deg`, `jump_deg`, `hdg_ekf`, `roll`, `pitch`, `throttle`, vibration columns (table in 4.2). Also read the Mission Planner Messages tab for EKF/yaw text.
2. If `spin ≈ −jump` → treat it as a compass problem: fix at source; the script's undo is a workaround.
3. When it behaves, switch to `"auto"`.
4. First centring test only after `--qr-axis-test` shows `fwd` and `right` rise for the right motions.

### 8.4 Reading the log
`flightlogs/test14_<time>.csv` (10 Hz) and `.events.txt`:

```python
import pandas as pd, matplotlib.pyplot as plt
d = pd.read_csv("flightlogs/test14_XXXX.csv")
fig, ax = plt.subplots(4, 1, sharex=True, figsize=(10, 9))
d.plot(x="t", y="hdg_ekf", ax=ax[0]); d.plot(x="t", y=["spin_deg", "jump_deg"], ax=ax[1])
d.plot(x="t", y=["roll", "pitch"], ax=ax[2]); d.plot(x="t", y=["throttle", "gs"], ax=ax[3])
plt.show()
```
Columns: `phase mode armed lat lon rel_alt gs hdg_ekf roll pitch yawrate_dps spin_deg jump_deg throttle batt_v vibe_x/y/z clip qr_detected qr_decoded qr_age qr_ppm qr_dx qr_dy exp_ms`.

---

## 9. Verification status

### Tested (sandbox)
| Test | Result |
|---|---|
| Server, synthetic camera: detect → verify → clear, `/reset`, MJPEG, `/config`, exposure fields | pass |
| Server: 9 s with no QR on a noisy background | 0 false detections |
| Server: marginal blurred codes | "detected" fires 1–2 frames before "decoded" |
| Compile on Python 3.11 / 3.13 | pass |
| Simulator **baseline** (QR at 6.5 m) | detect at ≈5.2 m, stop in 0.5 s, verified decode, landed; 3 position + 6 velocity setpoints in the whole flight; **0 with yaw ignored** |
| **ekf_fixes** (EKF 15° off, corrects itself in flight) | spin +15 / jump −15 → "EKF YAW RESET" → undone, net +0.1°, flew true north |
| **ekf_goes_bad** | nose restored; leg followed the corrupted EKF number → **2.5 m sideways drift** (limitation, Section 4.2) |
| 3° jump, 0.4°/s gyro bias | no rotation commanded |
| 80° jump | abort and land |
| Pilot switches to LOITER mid‑leg | script stops, **sends no LAND**, vehicle left armed under the pilot |
| No QR / stale QR / decode‑only trigger | arrives and lands / ignored / no trigger while moving |
| Centring (north‑facing and east‑facing) | centred ≤0.15 m, decoded, landed |
| Arm refused (PreArm), no heartbeat, no battery voltage, QR server down | clean aborts, nothing armed |
| Real server (synthetic camera) + simulated autopilot | trigger → brake → decode → land |
| `YawMonitor` numerics | noise ≈0; 3°/s × 12 s → +35.7° (true 36); 15° step → jump +14.98, spin +0.3 |

### Not tested — needs the real aircraft
- Real `picamera2` path: `captured_request`, `lores` stream, `AeExposureMode`, metadata fields (all guarded by `try/except` with fallbacks, but unproven on your Pi).
- Real ArduCopter behaviour of my assumptions: `SET_MESSAGE_INTERVAL` support, absolute yaw inside `SET_POSITION_TARGET_GLOBAL_INT`, `DO_CHANGE_SPEED` in Guided. The simulator encodes my understanding, not the autopilot's.
- Serial concurrency (reader thread + locked sends) on the real UART.
- Decode fps on the Pi 5; actual lens, focus, glare.
- Centring axis signs (that's what `--qr-axis-test` is for).

Run the simulator yourself: `python3 custom_test14_sim.py baseline` (see the file's header for the scenario list).

---

## 10. Open items

1. **Lens focal length and printed QR size** — needed to close Section 5.2.
2. **Power module** — the pre‑flight gate refuses to fly without battery voltage; replace the module (or wire a divider and set `BATT_*`) before real flights.
3. **Compass/EKF** — if the log shows an EKF yaw reset, fix the compass; v14 only contains the symptom.
4. **Real telemetry** into the server (:5000) is still simulated.
5. **TDR wording** — Section 4.3 items.
6. **Descent / payload release** is out of scope of both scripts.
