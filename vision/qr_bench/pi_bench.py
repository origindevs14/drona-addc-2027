"""
pi_bench.py - how fast is the detector, and does the Pi stay cool while running it?
Run this ON THE PI, in the bench folder, with your exported .onnx file(s).

    python pi_bench.py best.onnx                          # quick: 2 and 4 threads
    python pi_bench.py best640.onnx best480.onnx best320.onnx --threads 1,2,4 --video clip.mp4
    python pi_bench.py best480.onnx --threads 3 --seconds 600 --video clip.mp4     # 10 minute heat test

Things to know before you read the numbers
  * ms/frame is the WHOLE detector call: resize + network + box decoding, like in flight.
  * "budget" = can it do 5 frames per second (200 ms) at p95, i.e. 19 frames in 20 are fast enough.
  * Threads: the Pi 5 has 4 cores. Every thread you give the detector is a core your flight code
    can't use. Often 2 or 3 threads is the sweet spot.
  * Use --video of a real clip when you can. A blank test image has no candidate boxes, so the
    box-decoding step is cheaper than it will be in flight.
  * The heat test (--seconds) is the one that matters for flight: a Pi that is fast for 10 seconds
    and throttles after 3 minutes is slow. Watch for "THROTTLED" and "under-voltage".
  * Smaller models (320 / 480) come from re-exporting the SAME trained weights: no retraining.
    Check what they cost in accuracy with detector_eval.py before choosing one.
"""
import argparse
import os
import shutil
import subprocess
import time

import cv2
import numpy as np

from detector_eval import OnnxYoloDetector


# ------------------------------------------------------------------ Pi telemetry (all optional)
def _vc(*args):
    exe = shutil.which("vcgencmd")
    if not exe:
        return None
    try:
        return subprocess.run([exe, *args], capture_output=True, text=True, timeout=3).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def mem_mb():
    """(this process's RAM now, its peak) in MB, from /proc (Linux/Pi). (nan, nan) elsewhere."""
    try:
        t = open("/proc/self/status").read()
        g = lambda k: int(t.split(k + ":")[1].split()[0]) / 1024
        return g("VmRSS"), g("VmHWM")
    except (OSError, IndexError, ValueError):
        return float("nan"), float("nan")


def pi_status():
    """-> dict(temp_c, clock_mhz, throttled_now, throttled_since_boot, flags). Missing values are None."""
    st = dict(temp_c=None, clock_mhz=None, flags=[], raw=None)
    t = _vc("measure_temp")
    if t and "=" in t:
        try:
            st["temp_c"] = float(t.split("=")[1].replace("'C", ""))
        except ValueError:
            pass
    if st["temp_c"] is None:
        try:
            st["temp_c"] = int(open("/sys/class/thermal/thermal_zone0/temp").read()) / 1000.0
        except (OSError, ValueError):
            pass
    c = _vc("measure_clock", "arm")
    if c and "=" in c:
        try:
            st["clock_mhz"] = int(c.split("=")[1]) / 1e6
        except ValueError:
            pass
    th = _vc("get_throttled")
    if th and "=" in th:
        try:
            v = int(th.split("=")[1], 16)
            st["raw"] = v
            names = {0: "UNDER-VOLTAGE now", 1: "ARM clock capped now", 2: "THROTTLED now", 3: "soft temp limit now",
                     16: "under-voltage happened", 17: "clock cap happened", 18: "throttling happened",
                     19: "soft temp limit happened"}
            st["flags"] = [n for b, n in names.items() if v & (1 << b)]
        except ValueError:
            pass
    return st


def status_line(st):
    bits = []
    if st["temp_c"] is not None:
        bits.append(f"{st['temp_c']:.0f} C")
    if st["clock_mhz"]:
        bits.append(f"{st['clock_mhz']:.0f} MHz")
    if st["flags"]:
        bits.append("; ".join(st["flags"]))
    elif st["raw"] is not None:
        bits.append("no throttling flags")
    return ", ".join(bits) if bits else "(no Pi temperature available on this machine)"


# ------------------------------------------------------------------ frames
class Frames:
    def __init__(self, video):
        self.cap = cv2.VideoCapture(video) if video else None
        if self.cap is not None and not self.cap.isOpened():
            if not os.path.exists(video):
                raise SystemExit(f"File not found: {os.path.abspath(video)}\n"
                                 f"You are in {os.getcwd()}. Put the clip there, or give the full path in quotes.\n"
                                 f"Windows hides extensions: check the file isn't really called {os.path.basename(video)}.mp4")
            raise SystemExit(f"The file exists ({os.path.getsize(video) / 1e6:.1f} MB) but OpenCV can't decode it: "
                             f"probably a codec it doesn't read (HEVC/H.265 from a phone or screen recorder).\n"
                             f"Convert it:  ffmpeg -i \"{video}\" -c:v libx264 -pix_fmt yuv420p fixed.mp4")
        rng = np.random.default_rng(0)
        base = cv2.GaussianBlur(rng.integers(60, 160, (270, 360), dtype=np.uint8), (0, 0), 3)
        self.synth = cv2.cvtColor(cv2.resize(base, (1440, 1080)), cv2.COLOR_GRAY2BGR)

    def next(self):
        if self.cap is None:
            return self.synth
        ok, f = self.cap.read()
        if not ok:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, f = self.cap.read()
        return f if ok else self.synth


def run_once(det, frames, n, warmup):
    for _ in range(warmup):
        det.detect(frames.next())
    tot, net = [], []
    for _ in range(n):
        f = frames.next()
        t0 = time.perf_counter()
        det.detect(f)
        tot.append((time.perf_counter() - t0) * 1000)
        net.append(getattr(det, "t_infer_ms", float("nan")))
    return np.array(tot), np.array(net)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("models", nargs="+", help="one or more .onnx files")
    ap.add_argument("--threads", default="2,4", help="comma list of thread counts to try")
    ap.add_argument("--frames", type=int, default=60)
    ap.add_argument("--warmup", type=int, default=8)
    ap.add_argument("--video", help="real clip to feed it (recommended)")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--seconds", type=int, default=0,
                    help="heat test: run the FIRST model at the LAST thread count for this long")
    a = ap.parse_args()

    threads = [int(t) for t in a.threads.split(",")]
    frames = Frames(a.video)
    import shutil
    print(f"{os.cpu_count()} CPU cores.  Disk free here: {shutil.disk_usage('.').free / 1e9:.1f} GB.  Before: {status_line(pi_status())}")
    rows = []
    for mp in a.models:
        for th in threads:
            det = OnnxYoloDetector(mp, conf=a.conf, threads=th)
            tot, net = run_once(det, frames, a.frames, a.warmup)
            rows.append((os.path.basename(mp), det.S, th, tot.mean(), np.percentile(tot, 95), np.nanmean(net)))
            print(f"  {rows[-1][0]:>18s}  {det.S}px  {th} thread(s): {tot.mean():6.1f} ms mean, "
                  f"p95 {np.percentile(tot, 95):6.1f}  RAM {mem_mb()[0]:.0f} MB (peak {mem_mb()[1]:.0f})  [{status_line(pi_status())}]", flush=True)
    print(f"\n{'model':>18s} {'input':>6s} {'threads':>7s} {'ms/frame':>9s} {'p95':>7s} {'network':>8s} {'fps':>5s}  5 fps budget")
    for n, s, th, m, p95, nt in rows:
        print(f"{n:>18s} {s:>5d}p {th:>7d} {m:>9.1f} {p95:>7.1f} {nt:>8.1f} {1000 / m:>5.1f}  "
              f"{'ok' if p95 <= 200 else 'TOO SLOW' if m > 200 else 'borderline'}")

    if a.seconds:
        mp, th = a.models[0], threads[-1]
        det = OnnxYoloDetector(mp, conf=a.conf, threads=th)
        print(f"\nHeat test: {os.path.basename(mp)}, {th} thread(s), {a.seconds} s, flat out.   Start: {status_line(pi_status())}")
        t_end, win, win_t0, hist, worst = time.time() + a.seconds, [], time.time(), [], 0.0
        flags_seen = set()
        while time.time() < t_end:
            f = frames.next()
            t0 = time.perf_counter()
            det.detect(f)
            win.append((time.perf_counter() - t0) * 1000)
            if time.time() - win_t0 >= 30:
                st = pi_status()
                hist.append(float(np.mean(win)))
                worst = max(worst, st["temp_c"] or 0.0)
                flags_seen.update(st["flags"])
                print(f"  t={int(time.time() - (t_end - a.seconds)):4d}s  {np.mean(win):6.1f} ms/frame  [{status_line(st)}]", flush=True)
                win, win_t0 = [], time.time()
        print("\nHeat test result:")
        if hist:
            print(f"  speed drift: first window {hist[0]:.1f} ms -> last window {hist[-1]:.1f} ms "
                  f"({100 * (hist[-1] / hist[0] - 1):+.0f} %)")
        if worst:
            print(f"  hottest reading: {worst:.0f} C")
        if flags_seen:
            print("  PROBLEMS SEEN: " + "; ".join(sorted(flags_seen)))
            print("  -> under-voltage = fix the power supply/BEC; throttling = add a heatsink/fan or run less often.")
        elif worst:
            print("  no throttling or under-voltage flags during the test.")
        print("  (flags that say 'happened' stay set until reboot, so reboot before the test for a clean answer)")


if __name__ == "__main__":
    main()
