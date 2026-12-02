"""
benchmark.py - how often does each decoder setup read the QR, and how fast?

On frames generated on the fly (nothing written to disk):
    python benchmark.py --synth 300 --qr-size 1.0

On a saved dataset from generator.py:
    python benchmark.py --dataset data/stills

Compare decoder setups on the same frames (each --config is a comma list of methods):
    python benchmark.py --synth 300 --config opencv --config zxing --config zxing,clahe,sharpen,upscale --config zxing,clahe,sharpen,upscale,wechat

Test a specific condition, e.g. what does a 2 ms locked shutter buy you vs auto-exposure:
    python benchmark.py --synth 200 --exposure 1,2
    python benchmark.py --synth 200 --exposure 8,15

Run it ON THE PI too: the success rate is the same, but the timing column is the one that matters.
"""
import argparse
import csv
import os
import time
import cv2
import numpy as np

from camera_model import CameraModel
from decoder import QRDecoder
from generator import DEFAULTS, SceneFactory, sample_frame

ALL_DEFAULT = "zxing,ink,clahe,sharpen,upscale"


def bins(rows, key, edges, fmt):
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = [r for r in rows if lo <= r[key] < hi and r["inside"]]
        if sel:
            ok = sum(r["correct"] for r in sel)
            out.append((fmt.format(lo, hi), len(sel), 100.0 * ok / len(sel)))
    return out


def report(name, rows):
    inside = [r for r in rows if r["inside"]]
    outside = [r for r in rows if not r["inside"]]
    ok = sum(r["correct"] for r in inside)
    wrong = sum(1 for r in rows if r["text"] and not r["correct"])
    ms = np.array([r["ms"] for r in rows])
    print(f"\n=== {name} ===")
    print(f"  Decoded correctly : {ok}/{len(inside)} frames with the QR fully in view "
          f"({100.0 * ok / max(1, len(inside)):.1f}%)")
    print(f"  Wrong text read   : {wrong}   (must be 0)")
    if outside:
        print(f"  Partly-visible QR read anyway: {sum(r['correct'] for r in outside)}/{len(outside)}")
    print(f"  Time per frame    : mean {ms.mean():.1f} ms, p95 {np.percentile(ms, 95):.1f} ms, "
          f"max {ms.max():.1f} ms  (=> ~{1000.0 / max(ms.mean(), 1e-3):.0f} fps on this machine)")
    methods = {}
    for r in inside:
        if r["correct"]:
            methods[r["method"]] = methods.get(r["method"], 0) + 1
    if methods:
        print("  Which step got it : " + ", ".join(f"{k} {v}" for k, v in sorted(methods.items(), key=lambda x: -x[1])))
    for title, key, edges, fmt in (
            ("QR pattern size in image", "qr_px", [0, 40, 60, 80, 100, 150, 250, 10000], "{:>4.0f}-{:<5.0f} px"),
            ("Altitude", "alt", [0, 3.5, 4.5, 5.5, 6.5, 7.5, 8.5, 10, 100], "{:>4.1f}-{:<5.1f} m "),
            ("Motion blur", "blur_px", [0, 2, 4, 8, 15, 1000], "{:>4.0f}-{:<5.0f} px"),
            ("Vibration blur", "vib_px", [0, 1, 2, 4, 8, 1000], "{:>4.0f}-{:<5.0f} px"),
            ("Gain used (light model)", "gain_used", [1.01, 2, 4, 8, 16.01, 1000], "{:>4.0f}-{:<5.0f} x "),
            ("Brightness (1 = correct)", "expo_frac", [0, 0.1, 0.25, 0.5, 0.9, 100], "{:>4.2f}-{:<5.2f}   ")):
        b = bins(rows, key, edges, fmt)
        if b:
            print(f"  {title}:")
            for lab, n, pct in b:
                bar = "#" * int(pct / 5)
                print(f"     {lab}  n={n:<4} {pct:5.1f}%  {bar}")


def frames_from_dataset(folder):
    with open(os.path.join(folder, "labels.csv")) as f:
        for lab in csv.DictReader(f):
            img = cv2.imread(os.path.join(folder, lab["file"]))
            for k in ("alt", "qr_px", "blur_px", "vib_px", "gain_used", "expo_frac"):
                lab[k] = float(lab.get(k, 1.0))
            lab["inside"] = int(lab["inside"])
            yield img, lab


def frames_synth(n, a, cfg):
    cam = CameraModel(a.width, a.height, a.hfov)
    rng = np.random.default_rng(a.seed)
    factory = SceneFactory(a.ground_dir)
    for _ in range(n):
        yield sample_frame(rng, cam, factory, cfg, a.qr_size, a.payload, sheet=a.sheet)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--dataset", help="folder written by generator.py stills")
    src.add_argument("--synth", type=int, help="generate this many frames on the fly")
    ap.add_argument("--config", action="append", help=f"decoder methods, comma list (default {ALL_DEFAULT})")
    ap.add_argument("--wechat-models", help="folder with WeChat CNN model files (optional)")
    ap.add_argument("--out", default="results.csv", help="per-frame results")
    ap.add_argument("--qr-size", type=float, default=1.0)
    ap.add_argument("--payload")
    ap.add_argument("--sheet", default="square", choices=["square", "a3_full", "a3_quiet"],
                    help="a3_full = QR edge to edge across A3 width, a3_quiet = QR+margin fits A3 width")
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--hfov", type=float, default=66.0)
    ap.add_argument("--ground-dir")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--colour", "--color", dest="colour", default="luma",
                    help="channel the decoder works on: luma, luma_rgb, green, red, blue, mean")
    for k, v in DEFAULTS.items():
        ap.add_argument("--" + k.replace("_", "-"), default=v)
    a = ap.parse_args()
    cfg = {k: getattr(a, k) for k in DEFAULTS}
    configs = a.config or [ALL_DEFAULT]
    decoders = {c: QRDecoder(methods=c.split(","), wechat_model_dir=a.wechat_models,
                             color_mode=a.colour) for c in configs}
    results = {c: [] for c in configs}

    frames = frames_from_dataset(a.dataset) if a.dataset else frames_synth(a.synth, a, cfg)
    t_start = time.time()
    for i, (img, lab) in enumerate(frames):
        for c, dec in decoders.items():
            t0 = time.perf_counter()
            hits = dec.decode(img)
            ms = (time.perf_counter() - t0) * 1000
            text = hits[0].text if hits else ""
            results[c].append({**lab, "config": c, "text": text, "method": hits[0].method if hits else "",
                               "correct": int(text == lab["payload"]), "ms": round(ms, 2)})
        if (i + 1) % 25 == 0:
            print(f"  {i + 1} frames  ({time.time() - t_start:.0f} s)")

    for c in configs:
        report(c, results[c])
    all_rows = [r for c in configs for r in results[c]]
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader(); w.writerows(all_rows)
    print(f"\nPer-frame results written to {a.out}")


if __name__ == "__main__":
    main()
