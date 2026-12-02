"""
Export simulated flights as a YOLO detection dataset (one class: qr), plus held-out videos for
scoring a detector against the current pipeline.

    python export_dataset.py --out data/yolo --videos 60 --seed 1000

What you get in --out:
    images/train, images/val        JPEG frames (downscaled to --width)
    labels/train, labels/val        YOLO txt: "0 cx cy w h" normalised, one box per visible QR
    data.yaml                       point ultralytics at this
    manifest.csv                    one row per exported frame (video, ground, lux, qpx, qvis ...)
    eval_videos/*.mp4 + _labels.csv the validation videos, full length, for detector_eval.py

Rules that keep the numbers honest:
  * Train/val are split BY VIDEO, never by frame. Neighbouring frames are near-duplicates, so a
    frame split would let the model "see" the test set while training.
  * A frame gets a box when at least --min-vis (default 0.6) of the QR pattern is in view.
    Frames where the QR is only barely entering (0 < vis < min-vis) are skipped: labelling them
    either way would teach the detector noise. Frames with the QR fully out of view are
    negatives (empty label file), sampled less densely.
  * The box is the QR pattern (black-and-white modules), not the A3 sheet.
  * Everything is varied per video: altitude, speed, light, exposure, vibration, ground,
    sheet layout, QR position across the track, payload.

To train (no GPU needed on your PC): upload yolo_train_bundle.zip (written next to data.yaml) to
Google Drive, open train_detector.ipynb in Google Colab, pick a T4 GPU and run the cells top to
bottom. It hands back best.onnx. Then score it with detector_eval.py.
"""
import argparse
import csv
import math
import os
import random
import shutil
import time
import zipfile
from multiprocessing import Pool

import cv2
import numpy as np

from generator import make_flight_video

GROUNDS = ("grass", "grass", "dirt", "concrete", "patchy")
LUX = ("sun", "sun", "overcast", "overcast", "shade", "dusk")
SHEETS = ("a3_full", "a3_full", "a3_quiet")


def random_spec(rng, seed, tmp_dir, idx):
    """One random but plausible flight: the ranges are the mission's (3-6 m, 2-4 m/s) with a
    margin on each side so the model doesn't fall off a cliff at the edges."""
    speed = rng.uniform(1.5, 4.5)
    alt = rng.uniform(2.8, 6.5)
    # How far off the flight line the QR may sit and still be fully in view: half the image
    # height on the ground (4:3, 45 deg across) minus half the A3 sheet's long side.
    half_h = alt * math.tan(math.radians(22.5)) * 0.75
    max_off = max(0.0, half_h - 0.25)
    return dict(
        out=os.path.join(tmp_dir, f"v{idx:04d}.mp4"),
        alt=round(alt, 2), speed=round(speed, 2),
        duration=round(rng.uniform(3.0, 5.0), 2),          # longer than one pass: leaves negatives
        offset=round(rng.uniform(-max_off, max_off), 2),    # QR not always on the flight line
        wobble=round(rng.uniform(0.0, 4.0), 2),
        exposure=rng.choice([1.0, 2.0, 4.0, 8.0]), vib=round(rng.uniform(0.15, 1.0), 2),
        lux=rng.choice(LUX), ground=rng.choice(GROUNDS), sheet=rng.choice(SHEETS),
        payload=f"{rng.randrange(100):02d}", seed=seed, colour="bgr")


def _work(args):
    spec, = args
    try:
        r = make_flight_video(**spec)
        return spec, r, None
    except Exception as e:                                   # keep going; report at the end
        return spec, None, repr(e)


def yolo_line(row, w, h):
    x0, y0, x1, y1 = (float(row[k]) for k in ("qx0", "qy0", "qx1", "qy1"))
    bw, bh = x1 - x0, y1 - y0
    return f"0 {(x0 + bw / 2) / w:.6f} {(y0 + bh / 2) / h:.6f} {bw / w:.6f} {bh / h:.6f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/yolo")
    ap.add_argument("--videos", type=int, default=60)
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--width", type=int, default=960, help="exported image width (height keeps 4:3)")
    ap.add_argument("--pos-stride", type=int, default=2, help="keep every Nth frame with the QR in view")
    ap.add_argument("--neg-stride", type=int, default=6, help="keep every Nth frame with no QR in view")
    ap.add_argument("--min-vis", type=float, default=0.6)
    ap.add_argument("--jobs", type=int, default=max(1, min(4, os.cpu_count() or 2)),
                    help="parallel renders; each one holds a few GB of frames, so the default stops at 4")
    ap.add_argument("--no-eval-videos", action="store_true", help="don't keep the validation videos")
    ap.add_argument("--clean", action="store_true", help="delete --out first")
    a = ap.parse_args()

    if a.clean and os.path.isdir(a.out):
        shutil.rmtree(a.out)
    tmp = os.path.join(a.out, "_tmp")
    ev = os.path.join(a.out, "eval_videos")
    for d in (tmp, ev, *(os.path.join(a.out, k, s) for k in ("images", "labels") for s in ("train", "val"))):
        os.makedirs(d, exist_ok=True)

    rng = random.Random(a.seed)
    specs = [random_spec(rng, a.seed + i, tmp, i) for i in range(a.videos)]
    n_val = max(1, int(round(a.videos * a.val_frac)))
    split = ["val"] * n_val + ["train"] * (a.videos - n_val)
    rng.shuffle(split)

    t0 = time.time()
    print(f"Rendering {a.videos} videos on {a.jobs} process(es) ({n_val} held out for validation) ...", flush=True)
    done = []
    with Pool(a.jobs) as pool:
        for k, res in enumerate(pool.imap(_work, [(s,) for s in specs])):
            done.append(res)
            print(f"  {k + 1}/{a.videos}  ({time.time() - t0:.0f}s)", flush=True)

    manifest, errors = [], []
    counts = dict(train=[0, 0], val=[0, 0])                  # [positives, negatives]
    H = int(round(a.width * 3 / 4))
    for idx, (spec, r, err) in enumerate(done):
        if err:
            errors.append((idx, err)); continue
        sp = split[idx]
        lab = list(csv.DictReader(open(r["labels"])))
        cap = cv2.VideoCapture(spec["out"])
        W0 = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); H0 = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        pos_i = neg_i = 0
        for row in lab:
            ok, frame = cap.read()
            if not ok:
                break
            vis = float(row["qvis"])
            if vis >= a.min_vis:
                pos_i += 1
                if (pos_i - 1) % a.pos_stride:
                    continue
                kind = "pos"
            elif vis <= 0.0:
                neg_i += 1
                if (neg_i - 1) % a.neg_stride:
                    continue
                kind = "neg"
            else:
                continue
            name = f"v{idx:04d}_f{int(row['frame']):04d}"
            img = cv2.resize(frame, (a.width, H), interpolation=cv2.INTER_AREA)
            cv2.imwrite(os.path.join(a.out, "images", sp, name + ".jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
            with open(os.path.join(a.out, "labels", sp, name + ".txt"), "w") as f:
                if kind == "pos":
                    f.write(yolo_line(row, W0, H0) + "\n")
            counts[sp][0 if kind == "pos" else 1] += 1
            manifest.append(dict(split=sp, name=name, kind=kind, video=idx, payload=r["payload"],
                                 alt=spec["alt"], speed=spec["speed"], lux=spec["lux"], ground=spec["ground"],
                                 sheet=spec["sheet"], vib=spec["vib"], exposure=spec["exposure"],
                                 qpx=row["qpx"], qvis=row["qvis"]))
        cap.release()
        if sp == "val" and not a.no_eval_videos:
            shutil.copy(spec["out"], os.path.join(ev, f"eval_{idx:04d}.mp4"))
            shutil.copy(r["labels"], os.path.join(ev, f"eval_{idx:04d}_labels.csv"))

    shutil.rmtree(tmp, ignore_errors=True)
    if manifest:
        with open(os.path.join(a.out, "manifest.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(manifest[0].keys()))
            w.writeheader(); w.writerows(manifest)
    with open(os.path.join(a.out, "data.yaml"), "w") as f:
        f.write(f"path: {os.path.abspath(a.out)}\ntrain: images/train\nval: images/val\n"
                "names:\n  0: qr\n")
    # One small file to upload for training: just what the trainer needs (no videos, no manifest).
    bundle = os.path.join(a.out, "yolo_train_bundle.zip")
    with zipfile.ZipFile(bundle, "w", zipfile.ZIP_STORED) as z:       # JPEGs don't compress further
        for sub in ("images", "labels"):
            for root, _, files in os.walk(os.path.join(a.out, sub)):
                for fn in files:
                    full = os.path.join(root, fn)
                    z.write(full, os.path.relpath(full, a.out))
        z.write(os.path.join(a.out, "data.yaml"), "data.yaml")
    print(f"\nUpload this one file to Google Drive for training: {os.path.abspath(bundle)}"
          f"  ({os.path.getsize(bundle) / 1e6:.0f} MB)")
    print(f"Train: {counts['train'][0]} with a QR, {counts['train'][1]} empty."
          f"   Val: {counts['val'][0]} with a QR, {counts['val'][1]} empty.")
    if a.no_eval_videos is False:
        print(f"Held-out videos for detector_eval.py: {ev}")
    if errors:
        print(f"{len(errors)} video(s) failed: {errors[:3]}")
    print(f"Done in {time.time() - t0:.0f}s.  Next: see the training commands at the top of this file.")


if __name__ == "__main__":
    main()
