"""
export_real_frames.py - turn your REAL clips into training pictures, so the detector learns what
people, stairs, scooters and clutter are NOT (the simulator never showed it any).

    1. python export_real_frames.py scan --videos C:\\drona\\real_clips --model best_480.onnx --out C:\\drona\\real_ds
    2. Open C:\\drona\\real_ds\\review\\ and DELETE every picture whose red box is not on a QR code.
       (Thumbnails view in Explorer. This is the only manual step, and it matters: a wrong box left in
       teaches the model that a child or a compass is a QR.)
    3. python export_real_frames.py finalize --out C:\\drona\\real_ds
       -> real_ds\\real_bundle.zip : upload to Google Drive, then run finetune_real.ipynb in Colab.

How the labels are made (nothing is hand-drawn):
  * A clip WITH marks (<clip>_marks.json from the app): the marked QR box is the label, frames outside the
    marked stretch become empty "no QR" pictures. This is the best source: it is your truth.
  * A clip WITHOUT marks: the detector + verify.py (+ a zxing read, which counts as certain) propose the
    QR box. Only the single most convincing box is labelled, and EVERYTHING ELSE in the picture is left
    unlabelled, which for YOLO means "background": the people and stairs become hard negatives for free.
    Frames with two or more confident boxes and no decode are skipped as ambiguous, and frames where
    nothing was accepted are skipped (the QR may be there but unseen; labelling it "empty" would teach
    the opposite of what you want).

Limits worth knowing:
  * The clips need the QR on the ground and the drone's real camera view. A screen recording of the viewer
    app has HUD widgets (compass, FPS box) in it: use --crop NAME=x0,y0,x1,y1 (fractions of the frame) to
    cut them off, or just use the raw camera video.
  * The model can only label what it can already find. Boxes it never proposes get no label.
  * Hold out at least one clip (--holdout) and judge the retrained model on THAT clip with detector_eval.py.
    Frames from the same clip are near-copies, so a random split would flatter the result.
  * 4 clips from one yard teach that yard. More places and more light = better.
"""
import argparse
import csv
import glob
import os
import shutil
import sys
import zipfile

import cv2
import numpy as np

VIDEO_EXT = (".mp4", ".mov", ".avi", ".mkv", ".m4v", ".wmv")
MAX_SIDE = 960                      # pictures are saved at most this wide/tall (same as the simulated set)
REVIEW_SIDE = 640


def _safe(s):
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in s)


def find_videos(paths):
    out = []
    for p in paths:
        if os.path.isdir(p):
            out += sorted(f for f in glob.glob(os.path.join(p, "*")) if f.lower().endswith(VIDEO_EXT))
        elif os.path.exists(p):
            out.append(p)
        else:
            raise SystemExit(f"not found: {p}")
    if not out:
        raise SystemExit("no video files found (looked for " + ", ".join(VIDEO_EXT) + ")")
    return out


def parse_crops(items):
    """['x0,y0,x1,y1'] applies to every clip; ['name.mp4=x0,y0,x1,y1'] to one clip."""
    allv, per = None, {}
    for it in items or []:
        name, eq, vals = it.rpartition("=")
        box = tuple(float(v) for v in vals.split(","))
        if len(box) != 4:
            raise SystemExit(f"--crop needs 4 numbers (x0,y0,x1,y1), got '{it}'")
        if eq:
            per[os.path.basename(name).lower()] = box
        else:
            allv = box
    return allv, per


def yolo_line(box, w, h):
    x0, y0, x1, y1 = box
    x0, x1 = max(0.0, x0), min(float(w), x1)
    y0, y1 = max(0.0, y0), min(float(h), y1)
    return f"0 {(x0 + x1) / 2 / w:.6f} {(y0 + y1) / 2 / h:.6f} {(x1 - x0) / w:.6f} {(y1 - y0) / h:.6f}"


def make_detector(model, args):
    from detector_eval import GateDetector, OnnxYoloDetector
    if model == "gate":
        return GateDetector()
    return OnnxYoloDetector(model, conf=args.conf, iou=args.iou, imgsz=args.imgsz, threads=args.threads)


def candidates_from_marks(video, marks, crop_arg, n, args):
    """[(frame, kind, box_px_in_processed_frame or None, p, decoded)] from hand marks, plus the crop used."""
    import json
    from video_test import box_to_proc, marks_path, marks_to_inside
    crop = crop_arg
    if crop is None:
        try:
            c = json.load(open(marks_path(video))).get("crop")
            crop = tuple(c) if c else None
        except (OSError, ValueError):
            crop = None
    n = max(n, max(marks) + 1)
    inside, boxes = marks_to_inside(marks, n)
    return inside, boxes, crop, n


def scan(args):
    from video_test import box_to_proc, load_marks, prep_frame
    videos = find_videos(args.videos)
    if args.clean and os.path.isdir(args.out):
        shutil.rmtree(args.out)
    for d in ("stage/images", "stage/labels", "review"):
        os.makedirs(os.path.join(args.out, d), exist_ok=True)
    crop_all, crop_per = parse_crops(args.crop)
    det = make_detector(args.model, args)
    ver = None
    if not args.no_verify:
        from verify import QRVerifier
        ver = QRVerifier(decode=True)

    index, summary = [], []
    for v in videos:
        base = os.path.basename(v)
        stem = _safe(os.path.splitext(base)[0])
        cap = cv2.VideoCapture(v)
        if not cap.isOpened():
            print(f"  ! can't open {v} (wrong path, or HEVC/odd codec: ffmpeg -i x.mp4 -c:v libx264 -pix_fmt yuv420p y.mp4)")
            continue
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        crop = crop_per.get(base.lower(), crop_all)
        marks = load_marks(v)
        src = "marks" if marks else "auto"
        inside = boxes = None
        if marks:
            inside, boxes, mcrop, n = candidates_from_marks(v, marks, crop, n, args)
            crop = crop if crop is not None else mcrop
        print(f"{base}: {n} frames, source = {src}" + (f", crop {crop}" if crop else ""), flush=True)

        cands = []                                                     # (frame, kind, box, p, decoded, n_acc)
        skipped = dict(ambiguous=0, nothing=0, big=0, small=0)
        i = -1
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            i += 1
            neg_step = args.stride * 2
            if i % args.stride:
                continue
            fr = prep_frame(frame, crop)
            h, w = fr.shape[:2]
            if marks:
                if inside[i] and boxes[i] is not None:
                    x0, y0, x1, y1 = box_to_proc(boxes[i], fr.shape, crop)
                    area = max(1e-9, (x1 - x0) * (y1 - y0))
                    vis = max(0.0, min(w, x1) - max(0, x0)) * max(0.0, min(h, y1) - max(0, y0)) / area
                    if vis >= args.min_vis:
                        cands.append((i, "pos", (x0, y0, x1, y1), 1.0, "", 1))
                elif not inside[i] and i % neg_step == 0:
                    cands.append((i, "neg", None, 0.0, "", 0))
                continue
            good = []
            for d in det.detect(fr):
                bw, bh = d[2] - d[0], d[3] - d[1]
                if bw < args.min_box or bh < args.min_box:
                    skipped["small"] += 1; continue
                if bw > args.max_box_frac * w or bh > args.max_box_frac * h:
                    skipped["big"] += 1; continue
                if ver is not None:
                    ok2, p, info = ver.accept(fr, d[:4])
                    if not ok2:
                        continue
                    good.append((p, d[:4], info.get("decoded")))
                else:
                    good.append((d[4], d[:4], None))
            if not good:
                skipped["nothing"] += 1
                continue
            good.sort(key=lambda t: -t[0])
            decoded = [g for g in good if g[2]]
            if len(good) > 1 and not decoded and good[1][0] >= args.ambiguous_p:
                skipped["ambiguous"] += 1
                continue
            p, box, txt = (decoded or good)[0]
            cands.append((i, "pos", box, float(p), txt or "", len(good)))
        cap.release()

        pos = [c for c in cands if c[1] == "pos"]
        neg = [c for c in cands if c[1] == "neg"]
        if len(pos) > args.max_per_video:                               # evenly spaced, so a long clip can't drown the rest
            sel = np.linspace(0, len(pos) - 1, args.max_per_video).round().astype(int)
            pos = [pos[k] for k in sorted(set(sel))]
        neg = neg[:max(0, args.max_per_video // 4)] if len(neg) <= args.max_per_video // 4 else \
            [neg[k] for k in sorted(set(np.linspace(0, len(neg) - 1, args.max_per_video // 4).round().astype(int)))]
        chosen = {c[0]: c for c in pos + neg}
        print(f"   kept {len(pos)} with a QR, {len(neg)} empty"
              + ("" if marks else f"   (skipped: nothing accepted {skipped['nothing']}, "
                 f"ambiguous {skipped['ambiguous']}, too big {skipped['big']}, too small {skipped['small']})"), flush=True)

        cap = cv2.VideoCapture(v)
        i = -1
        while chosen:
            ok, frame = cap.read()
            if not ok:
                break
            i += 1
            if i not in chosen:
                continue
            _, kind, box, p, txt, n_acc = chosen.pop(i)
            fr = prep_frame(frame, crop)
            h, w = fr.shape[:2]
            s = min(1.0, MAX_SIDE / max(h, w))
            img = cv2.resize(fr, (int(round(w * s)), int(round(h * s))), interpolation=cv2.INTER_AREA) if s < 1 else fr
            name = f"{stem}__f{i:05d}"
            cv2.imwrite(os.path.join(args.out, "stage/images", name + ".jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
            with open(os.path.join(args.out, "stage/labels", name + ".txt"), "w") as f:
                if kind == "pos":
                    f.write(yolo_line(box, w, h) + "\n")
            rv = fr.copy()
            tag = "no QR in this picture" if kind == "neg" else (
                f"decoded '{txt}'" if txt else f"{src} p={p:.2f}")
            if kind == "pos":
                x0, y0, x1, y1 = [int(round(t)) for t in box]
                cv2.rectangle(rv, (x0, y0), (x1, y1), (0, 0, 255), max(2, w // 300))
            rs = min(1.0, REVIEW_SIDE / max(h, w))
            rv = cv2.resize(rv, (int(round(w * rs)), int(round(h * rs))), interpolation=cv2.INTER_AREA)
            cv2.putText(rv, f"{stem} f{i}: {tag}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            cv2.imwrite(os.path.join(args.out, "review", name + ".jpg"), rv, [cv2.IMWRITE_JPEG_QUALITY, 85])
            index.append(dict(name=name, video=base, frame=i, kind=kind, source=src, p=f"{p:.3f}",
                              decoded=txt, n_boxes=n_acc))
        cap.release()
        summary.append((base, len(pos), len(neg)))

    if not index:
        raise SystemExit("nothing was exported. Lower --conf, check the clips contain the QR, or add marks.")
    with open(os.path.join(args.out, "stage", "index.csv"), "w", newline="") as f:
        w_ = csv.DictWriter(f, fieldnames=list(index[0].keys()))
        w_.writeheader(); w_.writerows(index)
    holdout = [h.lower() for h in (args.holdout or [])]
    if not holdout:
        ranked = sorted(summary, key=lambda t: t[1] + t[2])
        pick = ranked[len(ranked) // 2][0] if len(ranked) >= 2 else None
        holdout = [pick.lower()] if pick else []
        if pick:
            print(f"\nNo --holdout given: holding out {pick} for validation (pass --holdout NAME to choose).")
    with open(os.path.join(args.out, "stage", "holdout.txt"), "w") as f:
        f.write("\n".join(holdout))
    print(f"\n{len(index)} pictures staged.  NEXT: open  {os.path.abspath(os.path.join(args.out, 'review'))}")
    print("  delete every picture whose red box is NOT on a QR code, and any 'no QR' picture that has one.")
    print(f"  then:  python export_real_frames.py finalize --out {args.out}")


def finalize(args):
    st = os.path.join(args.out, "stage")
    if not os.path.exists(os.path.join(st, "index.csv")):
        raise SystemExit("run 'scan' first (no stage/index.csv in " + args.out + ")")
    rows = list(csv.DictReader(open(os.path.join(st, "index.csv"))))
    holdout = [h.strip().lower() for h in open(os.path.join(st, "holdout.txt")).read().splitlines() if h.strip()]
    for h in args.holdout or []:
        holdout.append(h.lower())
    for sp in ("train", "val"):
        for k in ("images", "labels"):
            d = os.path.join(args.out, k, sp)
            shutil.rmtree(d, ignore_errors=True)
            os.makedirs(d)
    kept, dropped = {"train": [0, 0], "val": [0, 0]}, 0
    for r in rows:
        if not os.path.exists(os.path.join(args.out, "review", r["name"] + ".jpg")):
            dropped += 1
            continue
        sp = "val" if r["video"].lower() in holdout else "train"
        shutil.copy(os.path.join(st, "images", r["name"] + ".jpg"), os.path.join(args.out, "images", sp))
        shutil.copy(os.path.join(st, "labels", r["name"] + ".txt"), os.path.join(args.out, "labels", sp))
        kept[sp][0 if r["kind"] == "pos" else 1] += 1
    if kept["train"][0] == 0:
        raise SystemExit("no training pictures left after review (check --holdout, and that you didn't delete them all)")
    bundle = os.path.join(args.out, "real_bundle.zip")
    with zipfile.ZipFile(bundle, "w", zipfile.ZIP_STORED) as z:
        for sub in ("images", "labels"):
            for root, _, files in os.walk(os.path.join(args.out, sub)):
                for fn in files:
                    full = os.path.join(root, fn)
                    z.write(full, os.path.relpath(full, args.out))
    print(f"Removed in review: {dropped}")
    print(f"Train: {kept['train'][0]} with a QR, {kept['train'][1]} empty.   "
          f"Val (held-out clip {', '.join(holdout) or 'none'}): {kept['val'][0]} with a QR, {kept['val'][1]} empty.")
    if kept["val"][0] == 0:
        print("  ! no validation pictures with a QR: the notebook will still train, but you can't score it on real data.")
    if kept["train"][0] < 60:
        print(f"  ! only {kept['train'][0]} training pictures with a QR. It will work as a nudge, not a re-education: add footage if you can.")
    print(f"\nUpload to Google Drive: {os.path.abspath(bundle)}  ({os.path.getsize(bundle) / 1e6:.0f} MB)")
    print("Then run finetune_real.ipynb in Colab.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("scan", help="label frames from your clips and write the review folder")
    s.add_argument("--videos", nargs="+", required=True, help="a folder, or one or more video files")
    s.add_argument("--model", required=True, help="best_480.onnx (or 'gate' to test without a model)")
    s.add_argument("--out", required=True)
    s.add_argument("--conf", type=float, default=0.4, help="detector threshold; low on purpose, verify does the filtering")
    s.add_argument("--iou", type=float, default=0.45)
    s.add_argument("--imgsz", type=int)
    s.add_argument("--threads", type=int)
    s.add_argument("--stride", type=int, default=3, help="look at every Nth frame")
    s.add_argument("--max-per-video", type=int, default=150, help="cap per clip so a long clip can't dominate")
    s.add_argument("--min-vis", type=float, default=0.6, help="marks only: skip QRs less visible than this")
    s.add_argument("--min-box", type=float, default=12, help="ignore boxes smaller than this many px")
    s.add_argument("--max-box-frac", type=float, default=0.25, help="ignore boxes wider than this fraction of the frame")
    s.add_argument("--ambiguous-p", type=float, default=0.5, help="2nd box this convincing and no decode = skip the frame")
    s.add_argument("--no-verify", action="store_true", help="trust the detector alone (not recommended)")
    s.add_argument("--crop", action="append", help="x0,y0,x1,y1 as fractions, or NAME.mp4=x0,y0,x1,y1; cuts HUD/borders off")
    s.add_argument("--holdout", action="append", help="clip name(s) kept for validation only")
    s.add_argument("--clean", action="store_true", help="delete --out first")
    f = sub.add_parser("finalize", help="after review: build real_bundle.zip from what you kept")
    f.add_argument("--out", required=True)
    f.add_argument("--holdout", action="append", help="extra clip name(s) to move to validation")
    a = ap.parse_args()
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    (scan if a.cmd == "scan" else finalize)(a)


if __name__ == "__main__":
    main()
