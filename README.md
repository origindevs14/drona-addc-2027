# drona-addc-2027

Team DRONA (TKMCE) - code and docs for ADDC 2027.

## Layout

| Folder | What's in it |
|---|---|
| `flight/` | On-drone flight scripts (Pi + Pixhawk, pymavlink). `tests/` = custom_test12-16 + sim/probes, `moves/` = early move/path scripts, `servers/` = telemetry/video servers. |
| `vision/qr_bench/` | QR detection/decoding test bench, retraining pipeline and Pi benchmark. See its own README. |
| `docs/` | Team docs (recruitment tasks etc). `docs/flight/` = how the scripts work + field checklist. |

## flight/takeoff_hover_land.py

Basic takeoff -> hover -> land test for the real drone. Standalone (pymavlink only).

```
python3 takeoff_hover_land.py --dry-run          # all checks, nothing arms
python3 takeoff_hover_land.py --alt 1.5 --hover 8
```

Field rules: first run with no props, then tethered, then free at `--alt 1.5`. Keep the RC emergency-stop
switch (RC6_OPTION=31) in hand. Pilot takeover: throttle to MID, then LOITER or ALT_HOLD (not Stabilize).
`DISARM_DELAY` must be longer than the pre-takeoff wait (the script checks and warns).
Tested only against the fake-ArduCopter harness (checks script logic, not flight dynamics).
