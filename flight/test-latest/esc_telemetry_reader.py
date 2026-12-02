#!/usr/bin/env python3
"""
esc_telemetry_reader.py  (was esc_telem_probe.py)
Read BLHeli_32 / KISS ESC telemetry (temperature, voltage, current, mAh, RPM) with a USB-UART adapter.

Wiring (props OFF, ESC powered from the battery):
    ESC  TLM pad -> adapter RX      ESC GND -> adapter GND      (do NOT connect the adapter's 5 V)

IMPORTANT: an ESC only sends a telemetry frame when the flight controller ASKS for one (the telemetry bit in a
DShot frame).  So the Pixhawk must still drive the ESCs with DShot (MOT_PWM_TYPE = DShot) and request telemetry
(SERVO_BLH_TRATE > 0, default 10; SERVO_BLH_AUTO = 1).  With plain PWM output you will see NO frames at all,
whatever the wiring.  The adapter only listens on the TLM wire instead of the Pixhawk's serial port.

  1) Find the baud rate and check the frames decode (spin a motor slowly with Mission Planner's Motor Test,
     Mission Planner connected to the Pixhawk's own USB port, NOT to this adapter):
        python3 esc_telemetry_reader.py --probe
  2) Watch the frames live:
        python3 esc_telemetry_reader.py --live            (115200 baud = the KISS/BLHeli_32 standard)
     add  --csv esc.csv  to save every frame.

Frame (KISS ESC telemetry standard, 10 bytes @ 115200 8N1): temp C | volts*100 (u16) | amps*100 (u16) |
mAh (u16) | eRPM/100 (u16) | CRC8 (poly 0x07; 0xD5 is also tried for odd firmwares).
Needs pyserial:  pip install pyserial

FIXED in this version (test-latest)
  * Default baud is now 115200 (the KISS/BLHeli_32 standard; it was 57600, which never decodes standard ESCs).
  * If the hard-coded CP2102 port does not exist, the first USB serial adapter found is used (or list them).
  * Explains why no frames arrive (no DShot telemetry request) instead of only blaming the wiring.
"""
import argparse, glob, os, sys, time

try:
    import serial
except ImportError:
    sys.exit("pyserial missing: pip install pyserial")

DEFAULT_PORT = "/dev/serial/by-id/usb-Silicon_Labs_CP2102_USB_to_UART_Bridge_Controller_0002-if00-port0"
BAUDS = [115200, 57600, 38400, 19200, 9600, 230400, 250000, 460800]


def find_port(requested):
    """The requested port if it exists, else the first USB serial adapter on the machine."""
    if os.path.exists(requested) or not requested.startswith("/dev/"):
        return requested
    found = sorted(glob.glob("/dev/serial/by-id/*")) + sorted(glob.glob("/dev/ttyUSB*")) + sorted(glob.glob("/dev/ttyACM*"))
    if not found:
        sys.exit(f"{requested} not found and no USB serial adapter detected. Plug the adapter in, or pass --port.")
    print(f"{requested} not found -> using {found[0]}" + (f"   (others: {', '.join(found[1:])})" if found[1:] else ""))
    return found[0]
POLYS = (0x07, 0xD5)


def crc8(data, poly):
    crc = 0
    for b in data:
        crc ^= b
        for _ in range(8):
            crc = ((crc << 1) ^ poly) & 0xFF if crc & 0x80 else (crc << 1) & 0xFF
    return crc


def plausible(f):
    return (0 <= f["temp"] <= 150 and 300 <= f["volts_x100"] <= 3600 and f["amps_x100"] <= 20000
            and f["erpm_x100"] <= 6000)


def decode(b10, poles):
    f = {"temp": b10[0], "volts_x100": (b10[1] << 8) | b10[2], "amps_x100": (b10[3] << 8) | b10[4],
         "mah": (b10[5] << 8) | b10[6], "erpm_x100": (b10[7] << 8) | b10[8]}
    f["volts"], f["amps"] = f["volts_x100"] / 100.0, f["amps_x100"] / 100.0
    f["erpm"] = f["erpm_x100"] * 100
    f["rpm"] = f["erpm"] / max(poles / 2.0, 1.0)
    return f


def parse(buf, poles, poly=None):
    """Slide through buf; return (frames, poly_used, index_of_unconsumed_data).  Frames = valid CRC + plausible values."""
    frames, used, i = [], poly, 0
    polys = (poly,) if poly else POLYS
    while i + 10 <= len(buf):
        chunk = bytes(buf[i:i + 10])
        hit = None
        for p in polys:
            if crc8(chunk[:9], p) == chunk[9]:
                f = decode(chunk, poles)
                if plausible(f):
                    hit = (f, p)
                    break
        if hit:
            frames.append(hit[0])
            used = hit[1]
            polys = (hit[1],)
            i += 10
        else:
            i += 1
    return frames, used, i


def probe(ser, poles, secs):
    print(f"Probing {ser.port} (ESC powered, props off). {secs:.1f} s per baud rate...\n")
    best = None
    for baud in BAUDS:
        ser.baudrate = baud
        ser.reset_input_buffer()
        t0, buf = time.time(), bytearray()
        while time.time() - t0 < secs:
            buf += ser.read(512)
        frames, poly, _ = parse(buf, poles)
        print(f"  {baud:>6} baud: {len(buf):5d} bytes, {len(frames):4d} valid frames" +
              (f"  (CRC poly 0x{poly:02X})" if poly else ""))
        if frames and (best is None or len(frames) > best[1]):
            best = (baud, len(frames), poly, frames)
    print()
    if not best:
        print("No valid frames at any baud rate. Check, in this order:\n"
              "  1. The Pixhawk is driving the ESC with DShot and requesting telemetry (MOT_PWM_TYPE = DShot,\n"
              "     SERVO_BLH_TRATE > 0, SERVO_BLH_AUTO = 1) and a motor is spinning (Motor Test). No request = no frames.\n"
              "  2. TLM wire on the adapter RX, common ground, ESC powered.\n"
              "  3. The adapter is not open in another program.")
        return None
    baud, n, poly, frames = best
    print(f"BEST: {baud} baud, CRC poly 0x{poly:02X}, {n} frames. Last few:")
    for f in frames[-6:]:
        print(f"   temp {f['temp']:3d} C  {f['volts']:5.2f} V  {f['amps']:5.2f} A  {f['mah']:5d} mAh  {f['rpm']:7.0f} rpm")
    print(f"\nNow run:  python3 {sys.argv[0]} --live --baud {baud}")
    return baud


def live(ser, poles, csv_path):
    out = open(csv_path, "w") if csv_path else None
    if out:
        out.write("t,idx,temp_c,volts,amps,mah,erpm,rpm\n")
    print("Live frames (Ctrl-C to stop).  idx = frame number since start; the 4 ESCs usually interleave.\n")
    print(f"{'t':>6} {'idx':>5} {'temp':>5} {'V':>6} {'A':>6} {'mAh':>6} {'rpm':>8}")
    buf, idx, t0, poly = bytearray(), 0, time.time(), None
    try:
        while True:
            buf += ser.read(512)
            frames, used, consumed = parse(buf, poles, poly)
            poly = used or poly
            del buf[:consumed]
            for f in frames:
                t = time.time() - t0
                print(f"{t:6.2f} {idx:5d} {f['temp']:5d} {f['volts']:6.2f} {f['amps']:6.2f} {f['mah']:6d} {f['rpm']:8.0f}")
                if out:
                    out.write(f"{t:.3f},{idx},{f['temp']},{f['volts']:.2f},{f['amps']:.2f},{f['mah']},{f['erpm']},{f['rpm']:.0f}\n")
                    out.flush()
                idx += 1
            if len(buf) > 4096:
                del buf[:-64]
    except KeyboardInterrupt:
        print("\nstopped.")
    finally:
        if out:
            out.close()


def main():
    ap = argparse.ArgumentParser(description="Decode BLHeli_32/KISS ESC telemetry from a USB-UART adapter")
    ap.add_argument("--port", default=DEFAULT_PORT)
    ap.add_argument("--probe", action="store_true", help="try several baud rates and report which decodes")
    ap.add_argument("--live", action="store_true", help="print decoded frames continuously")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--poles", type=int, default=14, help="motor pole count (14 = 12N14P); only scales rpm")
    ap.add_argument("--secs", type=float, default=1.5, help="seconds per baud rate when probing")
    ap.add_argument("--csv", help="also save frames to this CSV file (live mode)")
    a = ap.parse_args()
    if not (a.probe or a.live):
        ap.error("choose --probe or --live")
    ser = serial.Serial(find_port(a.port), a.baud, timeout=0.1)
    try:
        if a.probe:
            probe(ser, a.poles, a.secs)
        else:
            live(ser, a.poles, a.csv)
    finally:
        ser.close()


if __name__ == "__main__":
    main()
