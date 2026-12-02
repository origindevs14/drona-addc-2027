# flight/test-latest

Fixed, renamed versions of every script in `flight/tests/` (plus the QR server from `flight/servers/` that the
forward-flight script needs). The originals in `tests/` and `servers/` are untouched. Each file's header lists exactly
what was fixed.

## Which script does what

| Script | What it does | Was |
|---|---|---|
| `addc_mission_qr_search_decode_rtl.py` | **The ADDC mission.** One process (camera + QR decoder + MAVLink): take off to 5 m, fly 10 m forward scanning, brake on a located QR, centre, decode ladder 5→1 m, then RTL (read) or LAND (not read). | `custom_test15_mission.py` |
| `altitude_staircase_qr_test.py` | Backup test with no forward flight: hover over a QR at 5, 4, 3, 2, 1 m and report detected/decoded per altitude. | `custom_test16_stairs.py` |
| `forward_flight_qr_brake_land.py` | Older two-process version: 3 m takeoff, yaw check, 10 m forward GOTO, brake on QR, land. Needs `qr_video_server.py` running. | `custom_test14_flight.py` (replaced `custom_test13.py`) |
| `qr_video_server.py` | Camera + QR detect/decode server (MJPEG feed + `/latest_decode` JSON) for the script above. | `servers/custom_test14_server.py` (replaced `custom_test12.py`) |
| `sim_addc_mission.py` | Offline simulator (fake ArduCopter + rendered camera) for the mission, and with `--stairs` for the staircase test. | `custom_test15_sim.py` |
| `sim_forward_flight_qr_brake_land.py` | Offline simulator for `forward_flight_qr_brake_land.py`. | `custom_test14_sim.py` |
| `qr_decode_video_check.py` | Predict QR decode rate from altitude/speed/exposure, build a screen-mock video, or analyse a recording, using the mission's real decoder. | `custom_test15_videocheck.py` |
| `lipo_battery_health_check.py` | LiPo pack health from multimeter readings: imbalance, internal resistance, sag, capacity, verdict. | `battery_check.py` |
| `esc_telemetry_reader.py` | Read BLHeli_32/KISS ESC telemetry (temp, V, A, mAh, RPM) with a USB-UART adapter. | `esc_telem_probe.py` |

`custom_test12.py` and `custom_test13.py` have no separate copies here: the v14 server and flight script were
written as their bug-fixed replacements, so `qr_video_server.py` and `forward_flight_qr_brake_land.py` are their best
versions.

## Before any field test

```
python3 sim_addc_mission.py all                    # mission logic, every scenario
python3 sim_addc_mission.py all --stairs           # staircase logic
python3 sim_forward_flight_qr_brake_land.py all    # older forward-flight script
```

`qr_ladder` and `qr_never` are the only scenarios that reach the brake, centre and descend ladder (a code that is
located but unreadable). Every other QR scenario reads the code in transit.

The sims check the scripts' logic, not flight dynamics. Needs: `pip install pymavlink numpy opencv-python-headless zxing-cpp flask pyserial`
(zxing-cpp 1.x to 3.x all work).
