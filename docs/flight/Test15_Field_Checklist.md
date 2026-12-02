# Test 15 — field checklist (custom_test15_mission.py)

## Install (once, on the Pi)
```
pip install --break-system-packages -U zxing-cpp flask pymavlink numpy opencv-python-headless
```
(`picamera2` is already there.)  Copy `custom_test15_mission.py` to `~/test/r/`.  No other file is needed to fly.
`custom_test15_sim.py` is only for trying the logic on a laptop (`python3 custom_test15_sim.py baseline --fast`).

## Before the airframe leaves the bench
1. Balance / props / ESCs: the last log had motors 2+3 about 370 µs above 1+4 and motor 3 pinned at max.
   The script will refuse to fly the leg if a motor pins, and prints per-motor averages after every flight.
2. Accelerometer LEVEL calibration on a verified level surface (the log showed roll −2.7° at rest).
3. `RC6_OPTION = 31` (motor emergency stop) — RTL is no use indoors, a kill switch is.
4. `ARMING_SKIPCHK = 0` (arming checks back on) and fix whatever they complain about.
5. Fresh, fully charged pack every flight, voltage alarm on it.  No power module → fly ≤ 3 min.
6. Pilot takeover: in GUIDED the throttle stick does nothing, so before switching modes put it at MID. Switch to LOITER
   (or ALT_HOLD), NOT Stabilize: in Stabilize a stick at minimum means zero thrust and the drone drops.  The script no
   longer checks the stick position at start-up.

## Mock QR check (no drone, no battery — do this first)
`custom_test15_videocheck.py` runs the real decoder from the mission file. Keep both in the same folder.
```
python3 custom_test15_videocheck.py --predict --qr-size <your print mm>     # laptop or Pi, no hardware
```
This renders what the camera will see at 3 m and reports the decode rate for each speed **and exposure**.
The finding that matters: at 7.4 px/module, decoding survives a motion smear of about 1.4 px per module,
so the speed ceiling is `1.4 × ppm × GSD / exposure_ms`:

| exposure | max speed that still decodes |
|---|---|
| 2 ms | 9.0 m/s |
| 8 ms | 2.25 m/s |
| 15 ms | 1.2 m/s |
| 30 ms | 0.6 m/s |

At 1 m/s, motion blur is **not** the limit unless the exposure goes past ~15 ms — which is exactly what
night auto-exposure picks. That is the most likely reason the code only read while hovering (blur is zero
when still). So for a night test, pin `EXPOSURE_US = 2000` and `ANALOGUE_GAIN = 4.0`.

Screen mock (QR on the laptop, scaled so the camera sees the same px/module and the same blur as in flight):
```
python3 custom_test15_videocheck.py --make-test mock.mp4 --screen-diag 15.6 --screen-res 1920x1080 --view-dist 0.5
```
Play `mock.mp4` fullscreen at 1:1, put the Pi camera that distance away and square to the screen, set
`EXPOSURE_US = 2000` (the flight blur is already baked into the video) and run `--camera-test`.
Aim for ≥ 60% screen coverage — the script tells you the coverage and suggests a distance.
A screen is a *harder* target than paper (moiré, glare, banding): passing means something, failing doesn't.

Got a recording of a previous feed? `python3 custom_test15_videocheck.py clip.mp4 --max-fps 15` replays it
through the decoder and shows when `NO_FRAMES` 1–4 would each have confirmed. Note that a 728×544 q50
stream recording understates the real 1456×1088 decoder.

## Camera first (no flying, 10 minutes)
```
python3 custom_test15_mission.py --camera-test        # open http://<pi-ip>:5001/ on a laptop
```
Put the printed QR at the flying distance (3 m) and read:  `ppm` (≥ 5 is comfortable, < 4 is trouble),
`exposure` (want ≤ 8 ms — see the table above), `dec` fps (want ≥ 15).  Then walk it past the lens at
~1 m/s: you should see `READ` appear.  If not: changing `NO_FRAMES` will not help. Check `exposure` first,
then print the QR bigger — set `EXPOSURE_US = 2000` and `ANALOGUE_GAIN = 4.0`.  Saved frames (with `--dry-run` / flights) are in `flightlogs/<run>/frames/`.

## Then
```
python3 custom_test15_mission.py --dry-run             # every check, no arming
python3 custom_test15_mission.py                       # type FLY
```
**Flight A (hover test):** set `TAKEOFF_ALT_M = 1.5`, `FORWARD_DISTANCE_M = 2.0`.  Pilot ready.
Send me `flightlogs/<run>/` **and** the Pixhawk `.bin` (say which battery and how many flights on it).
**Flight B (mission):** `TAKEOFF_ALT_M = 3.0`, `FORWARD_DISTANCE_M = 10.0`.

## Reading the result
| Summary says | Meaning |
|---|---|
| `QR_READ` | text in `qr_text` |
| `ARRIVED_NO_QR` | flew the leg, nothing read: check `frames/` (was the code in view? blurred?) and `qr` counters |
| `ABORT` + "Motor pinned" | no control authority — hardware/battery, do not retry |
| `ABORT` + "FC alarm" | autopilot reported thrust loss/crash — read the .bin |
| `PILOT_OVERRIDE` | someone switched mode; the script stopped commanding |
| "STILL ARMED" | land detector failed AND force-disarm failed: throttle to minimum, then disarm by hand |

`flight.csv` columns worth plotting: `yaw_err` (heading vs target), `m1..m4`, `qr_cand_frames`, `qr_dec_frames`,
`qr_ppm`, `exp_ms`, `dec_fps`.
