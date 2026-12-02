"""
Score "is there a QR in view?" detectors against the same flights, side by side.

    python detector_eval.py --videos data/yolo/eval_videos --detector gate --detector onnx:best.onnx

Detectors:
    gate            the current sheet finder (decoder.QRDecoder.paper_rois): bright patch with dark ink
    onnx:<file>     a YOLO-style single-class detector exported to ONNX (ultralytics export works)
    <any>+verify    the same detector, but a box only counts if verify.py finds QR structure in it
                    (finder-pattern triplet, grid, ink/paper). +verify=0.1 sets the threshold yourself:
                    lower lets more blurry boxes through, higher is stricter.

Truth comes from, in this order: the generator's *_labels.csv (simulated clips), the *_marks.json you made
in the app (real clips; see README "Scoring on real footage"), or nothing (the clip is run and reported, not scored). A detection counts as ON the
QR when the QR's centre is inside the detected box and the box is no more than --max-area times the
QR's area. (The gate boxes a sheet with margin, so a strict IoU would punish it for something that
doesn't matter for deciding to stop; the area cap stops a whole-frame box from scoring.)

What the numbers mean for the drone:
  recall          of frames with the QR in view (>=60 % visible), how many had a detection on it,
                  split by how big the QR looks. Small = far away = the case a detector is for.
  false alarms    detections where there is no QR, or not on it. Per minute of flight, using the
                  stop rule below (a false STOP is what costs you mission time).
  stop rule       --k consecutive detecting frames before the drone would stop/descend. A run that
                  starts off-target counts as a false stop even if it later lands on the QR; the
                  lead is measured from the first stop that is on the QR.
  lead            frames between the detector's stop and the first frame the normal reader decodes
                  anything. Positive = the detector gets you there earlier.
  ms/frame        measured on THIS machine. Run it on the Pi before believing it.
"""
import argparse
import csv
import glob
import json
import os
import re
import sys
import time

import cv2
import numpy as np

SIZE_BINS = [(0, 40), (40, 60), (60, 80), (80, 110), (110, 1e9)]       # QR width in px at full res


# ------------------------------------------------------------------ detectors
class GateDetector:
    name = "gate"

    def __init__(self, **_):
        from decoder import QRDecoder, to_gray
        self._to_gray = to_gray
        self.dec = QRDecoder(methods=["zxing"])

    def detect(self, frame):
        out = []
        for x0, y0, crop in self.dec.paper_rois(self._to_gray(frame, "luma"), max_n=3):
            out.append((float(x0), float(y0), float(x0 + crop.shape[1]), float(y0 + crop.shape[0]), 1.0))
        return out


class OnnxYoloDetector:
    """Single-class YOLO (v5/v8/v11 style) exported to ONNX. Handles the usual output layouts:
    (1, 4+nc, N) channels-first, (1, N, 4+nc) channels-last, and end-to-end (1, N, 6) with
    x1,y1,x2,y2,score,class."""

    def __init__(self, path, conf=0.25, iou=0.45, imgsz=None, threads=None, **_):
        import onnxruntime as ort
        so = ort.SessionOptions()
        if threads:
            so.intra_op_num_threads = int(threads)
        self.sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
        inp = self.sess.get_inputs()[0]
        self.inp_name = inp.name
        shp = inp.shape
        self.S = int(imgsz or (shp[2] if isinstance(shp[2], int) else 640))
        self.conf, self.iou = conf, iou
        self.name = f"onnx:{os.path.basename(path)}"

    def detect(self, frame):
        h, w = frame.shape[:2]
        s = self.S / max(h, w)
        nw, nh = int(round(w * s)), int(round(h * s))
        img = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA)
        canvas = np.full((self.S, self.S, 3), 114, np.uint8)
        px, py = (self.S - nw) // 2, (self.S - nh) // 2
        canvas[py:py + nh, px:px + nw] = img
        x = canvas[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        t0 = time.perf_counter()
        out = self.sess.run(None, {self.inp_name: np.ascontiguousarray(x)})[0]
        self.t_infer_ms = (time.perf_counter() - t0) * 1000      # just the network, for pi_bench.py
        out = np.squeeze(out, 0)
        boxes, scores = [], []
        if out.ndim == 2 and out.shape[1] == 6 and out.shape[0] != 5:           # end-to-end
            for x1, y1, x2, y2, sc, _c in out:
                if sc >= self.conf:
                    boxes.append((x1, y1, x2, y2)); scores.append(float(sc))
            keep = list(range(len(boxes)))
        else:
            if out.shape[0] < out.shape[1]:                                      # channels first
                out = out.T
            sc = out[:, 4:].max(1) if out.shape[1] > 5 else out[:, 4]
            m = sc >= self.conf
            cxcywh, sc = out[m, :4], sc[m]
            xyxy = np.stack([cxcywh[:, 0] - cxcywh[:, 2] / 2, cxcywh[:, 1] - cxcywh[:, 3] / 2,
                             cxcywh[:, 0] + cxcywh[:, 2] / 2, cxcywh[:, 1] + cxcywh[:, 3] / 2], 1)
            boxes, scores = [tuple(b) for b in xyxy], [float(v) for v in sc]
            keep = []
            if boxes:
                tl = [[b[0], b[1], b[2] - b[0], b[3] - b[1]] for b in boxes]
                keep = [int(i) for i in np.array(cv2.dnn.NMSBoxes(tl, scores, self.conf, self.iou)).reshape(-1)]
        res = []
        for i in keep:
            x1, y1, x2, y2 = boxes[i]
            res.append((float(max(0.0, (x1 - px) / s)), float(max(0.0, (y1 - py) / s)),
                        float(min(w, (x2 - px) / s)), float(min(h, (y2 - py) / s)), float(scores[i])))
        return res


class VerifiedDetector:
    """Wraps a detector: a box survives only if verify.py finds QR structure inside it.
    The box's score becomes the verifier's probability, so overlays show how sure the check is."""

    def __init__(self, base, threshold=None, decode=True):
        from verify import QRVerifier
        self.base = base
        self.ver = QRVerifier(threshold=threshold, decode=decode)
        self.name = base.name + "+verify" + (f"={threshold}" if threshold is not None else "")

    def detect(self, frame):
        out = []
        for d in self.base.detect(frame):
            ok, p, _ = self.ver.accept(frame, d[:4])
            if ok:
                out.append((d[0], d[1], d[2], d[3], float(p)))
        return out


def make_detector(spec, args):
    """gate | onnx:<file>, optionally followed by +verify or +verify=<threshold>."""
    verify, thr = False, None
    if "+verify" in spec:
        spec, _, tail = spec.partition("+verify")
        verify = True
        if tail.startswith("="):
            thr = float(tail[1:])
    if spec == "gate":
        base = GateDetector()
    elif spec.startswith("onnx:"):
        base = OnnxYoloDetector(spec[5:], conf=args.conf, iou=args.iou, imgsz=args.imgsz, threads=args.threads)
    else:
        raise SystemExit(f"unknown detector '{spec}' (use gate or onnx:<file>, optionally + '+verify')")
    return VerifiedDetector(base, thr, decode=not getattr(args, "verify_no_decode", False)) if verify else base


# ------------------------------------------------------------------ scoring
def on_target(det, truth, max_area):
    x0, y0, x1, y1, _ = det
    tx0, ty0, tx1, ty1 = truth
    cx, cy = (tx0 + tx1) / 2, (ty0 + ty1) / 2
    if not (x0 <= cx <= x1 and y0 <= cy <= y1):
        return False
    return (x1 - x0) * (y1 - y0) <= max_area * max(1.0, (tx1 - tx0) * (ty1 - ty0))


VIDEO_EXT = (".mp4", ".mov", ".avi", ".mkv", ".m4v", ".wmv")
COLORS = [(0, 0, 255), (255, 140, 0), (0, 210, 255), (255, 0, 255)]            # BGR, one per detector


def load_truth(video, args):
    """-> (rows, crop, kind). One row per frame.
      kind 'labels'  simulated video: the generator's _labels.csv has the exact QR box
      kind 'marks'   real video: boxes you drew in the app (<video>_marks.json), interpolated
                     between marks; frames outside the marked stretch count as "no QR"
      kind 'none'    nothing known: the detectors are run and reported, but not scored"""
    from video_test import load_marks, marks_path, marks_to_inside
    base = os.path.splitext(video)[0]
    if os.path.exists(base + "_labels.csv"):
        return list(csv.DictReader(open(base + "_labels.csv"))), None, "labels"
    cap = cv2.VideoCapture(video)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()
    marks = load_marks(video)
    if marks:
        crop = None
        try:
            crop = json.load(open(marks_path(video))).get("crop")
        except (OSError, ValueError):
            pass
        if args.no_crop:
            crop = None
        n = max(n, max(marks) + 1)
        inside, boxes = marks_to_inside(marks, n)
        rows = [dict(qvis="1.0" if inside[i] else "0.0", frac=boxes[i], payload=args.payload or "")
                for i in range(n)]
        return rows, (tuple(crop) if crop else None), "marks"
    return [dict(qvis="-1", payload=args.payload or "") for _ in range(n)], None, "none"


def _is_read(hits, payload):
    return any((h.text == payload) if payload else re.fullmatch(r"\d{2}", h.text or "") for h in hits)


def _truth_for(r, kind, frame):
    """-> (visible fraction, QR width px, truth box or None) in the frame the detectors see."""
    if kind == "labels":
        vis = float(r["qvis"])
        return vis, float(r["qpx"]), ((float(r["qx0"]), float(r["qy0"]), float(r["qx1"]), float(r["qy1"])) if vis > 0 else None)
    if kind == "marks":
        if r["frac"] is None:
            return 0.0, 0.0, None
        from video_test import box_to_proc
        h, w = frame.shape[:2]
        x0, y0, x1, y1 = box_to_proc(r["frac"], frame.shape, r["crop"])
        area = max(1e-9, (x1 - x0) * (y1 - y0))
        cx0, cy0, cx1, cy1 = max(0.0, x0), max(0.0, y0), min(float(w), x1), min(float(h), y1)
        vis = max(0.0, cx1 - cx0) * max(0.0, cy1 - cy0) / area
        return vis, float((x1 - x0 + y1 - y0) / 2), ((cx0, cy0, cx1, cy1) if vis > 0 else None)
    return -1.0, 0.0, None


def annotate(frame, truth, dets, names, i, fps, kind):
    img = frame.copy()
    if truth:
        cv2.rectangle(img, (int(truth[0]), int(truth[1])), (int(truth[2]), int(truth[3])), (0, 200, 0), 3)
    for k, nm in enumerate(names):
        c = COLORS[k % len(COLORS)]
        for x0, y0, x1, y1, sc in dets.get(nm, []):
            cv2.rectangle(img, (int(x0), int(y0)), (int(x1), int(y1)), c, 2)
            cv2.putText(img, f"{nm[:14]} {sc:.2f}", (int(x0), max(14, int(y0) - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, c, 2)
    y = 26
    cv2.putText(img, f"frame {i}  t={i / fps:.2f}s", (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    if kind != "none":
        y += 26
        cv2.putText(img, "green = true QR position", (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 0), 2)
    for k, nm in enumerate(names):
        y += 24
        cv2.putText(img, f"{nm}: {len(dets.get(nm, []))} box(es)", (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    COLORS[k % len(COLORS)], 2)
    return img


def evaluate(videos, detectors, args):
    from video_test import prep_frame
    reader = None
    if args.reader:
        from decoder import QRDecoder
        reader = QRDecoder()
    names = [d.name for d in detectors]
    stats = {d.name: dict(pos=[0] * len(SIZE_BINS), hit=[0] * len(SIZE_BINS), neg=0, neg_alarm=0, mis=0,
                          ms=[], events=0, lead=[], missed_videos=0, vids=0, trig_only=0, reader_only=0)
             for d in detectors}
    per_video, scored_s = [], 0.0
    if args.save_video:
        os.makedirs(args.save_video, exist_ok=True)
    for v in videos:
        rows, crop, kind = load_truth(v, args)
        for r in rows:
            r["crop"] = crop
        cap = cv2.VideoCapture(v)
        if not cap.isOpened():
            why = ("not found" if not os.path.exists(v) else
                   "exists but OpenCV can't decode it (codec: convert with ffmpeg -i in.mp4 -c:v libx264 -pix_fmt yuv420p out.mp4)")
            print(f"  can't open {v}: {why}. Skipped.")
            continue
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        n = len(rows)
        first_view = None
        npos = 0
        read_at = []
        det_hits = {nm: [] for nm in names}
        pv = {nm: dict(pos=0, hit=0, neg=0, alarm=0, flag=0, frames=0) for nm in names}
        writer = None
        for i in range(n):
            ok, raw = cap.read()
            if not ok:
                det_hits = {k: x + [(False, False)] * (n - len(x)) for k, x in det_hits.items()}
                break
            frame = prep_frame(raw, crop)
            r = rows[i]
            vis, qpx, truth = _truth_for(r, kind, frame)
            if vis >= args.min_vis and first_view is None:
                first_view = i
            npos += int(vis >= args.min_vis)
            if i % args.stride:
                for nm in names:
                    det_hits[nm].append(None)
                continue
            if reader is not None and vis >= args.min_vis and _is_read(reader.decode(frame), r["payload"]):
                read_at.append(i)
            shown = {}
            for d in detectors:
                t0 = time.perf_counter()
                dets = d.detect(frame)
                shown[d.name] = dets
                stats[d.name]["ms"].append((time.perf_counter() - t0) * 1000)
                hit = truth is not None and any(on_target(x, truth, args.max_area) for x in dets)
                det_hits[d.name].append((bool(dets), hit))
                s, p = stats[d.name], pv[d.name]
                p["frames"] += 1
                p["flag"] += int(bool(dets))
                if kind == "none":
                    continue
                if vis >= args.min_vis:
                    bi = next(k for k, (lo, hi) in enumerate(SIZE_BINS) if lo <= qpx < hi)
                    s["pos"][bi] += 1
                    s["hit"][bi] += int(hit)
                    p["pos"] += 1
                    p["hit"] += int(hit)
                if vis <= 0.0:
                    s["neg"] += 1
                    s["neg_alarm"] += int(bool(dets))
                    p["neg"] += 1
                    p["alarm"] += int(bool(dets))
                elif dets and not hit and vis >= args.min_vis:
                    s["mis"] += 1
            if args.save_video:
                if writer is None:
                    h, w = frame.shape[:2]
                    out = os.path.join(args.save_video, os.path.splitext(os.path.basename(v))[0] + "_detections.mp4")
                    writer = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), fps / max(1, args.stride), (w, h))
                writer.write(annotate(frame, truth, shown, names, i, fps, kind))
        cap.release()
        if writer:
            writer.release()
        first_flag = {}
        for d in detectors:
            seq, s = det_hits[d.name], stats[d.name]
            run, trig_on, trig_false, in_ev, first = 0, None, 0, False, None
            for i, e in enumerate(seq):
                if e is None:
                    continue
                run = run + 1 if e[0] else 0
                if run >= args.k:
                    if first is None:
                        first = i
                    if e[1] and trig_on is None:
                        trig_on = i                      # first stop that is really on the QR
                    if not in_ev:
                        in_ev = True
                        if not e[1]:
                            trig_false += 1              # a run that started off-target is a false stop
                if run == 0:
                    in_ev = False
            first_flag[d.name] = first
            if kind == "none":
                continue
            s["events"] += trig_false
            s["vids"] += 1
            if first_view is not None:
                if trig_on is None:
                    s["missed_videos"] += 1
                elif read_at:
                    s["lead"].append(read_at[0] - trig_on)
                else:
                    s["trig_only"] += 1
                if trig_on is None and read_at:
                    s["reader_only"] += 1
        if kind != "none":
            scored_s += n / fps
        per_video.append(dict(name=os.path.basename(v), kind=kind, n=n, fps=fps, inview=npos, pv=pv,
                              first=first_flag, read=(read_at[0] if read_at else None)))
    return stats, per_video, scored_s


def report(stats, per_video, scored_s, args):
    L = []
    names = list(stats)
    w = 24
    kinds = {k: sum(1 for p in per_video if p["kind"] == k) for k in ("labels", "marks", "none")}
    L.append(f"{len(per_video)} videos ({kinds['labels']} simulated, {kinds['marks']} real with your marks, "
             f"{kinds['none']} real unmarked), stop rule = {args.k} consecutive detections, "
             f"QR counts as in view at >= {args.min_vis:.0%} visible")
    if kinds["marks"]:
        L.append("NOTE: in marked videos, frames outside your marked stretch count as 'no QR'. A box on a QR you "
                 "forgot to mark shows up as a false alarm.")
    if scored_s > 0:
        L.append("")
        L.append(f"{'':{w}s}" + "".join(f"{n:>22s}" for n in names))
        L.append("Recall by QR width in the full-res frame (frames with the QR in view):")
        for b, (lo, hi) in enumerate(SIZE_BINS):
            lab = f"  {int(lo)}-{int(hi)} px" if hi < 1e8 else f"  > {int(lo)} px"
            cells = []
            for n in names:
                p, h = stats[n]["pos"][b], stats[n]["hit"][b]
                cells.append(f"{h:4d}/{p:<4d} {100 * h / p:5.1f}%" if p else "          -")
            L.append(f"{lab:{w}s}" + "".join(f"{c:>22s}" for c in cells))
        tp = {n: sum(stats[n]["pos"]) for n in names}
        th = {n: sum(stats[n]["hit"]) for n in names}
        L.append(f"{'  all sizes':{w}s}" + "".join(
            f"{th[n]:4d}/{tp[n]:<4d} {100 * th[n] / max(1, tp[n]):5.1f}%".rjust(22) for n in names))
        L.append("")
        L.append("False alarms (no QR in view):")
        L.append(f"{'  frames with a box':{w}s}" + "".join(
            f"{stats[n]['neg_alarm']:4d}/{stats[n]['neg']:<4d} {100 * stats[n]['neg_alarm'] / max(1, stats[n]['neg']):5.1f}%".rjust(22) for n in names))
        L.append(f"{'  box in wrong place':{w}s}" + "".join(f"{stats[n]['mis']:>22d}" for n in names))
        L.append(f"{'  false STOPS / minute':{w}s}" + "".join(
            f"{stats[n]['events'] / max(scored_s / 60.0, 1e-9):>22.2f}" for n in names))
        L.append("")
        L.append("Stop timing (videos where the QR came into view):")
        L.append(f"{'  never stopped':{w}s}" + "".join(f"{stats[n]['missed_videos']:>22d}" for n in names))
        if args.reader:
            L.append(f"{'  stopped, reader never read':{w}s}" + "".join(f"{stats[n]['trig_only']:>22d}" for n in names))
            L.append(f"{'  reader read, no stop':{w}s}" + "".join(f"{stats[n]['reader_only']:>22d}" for n in names))
            L.append(f"{'  lead over 1st read (fr)':{w}s}" + "".join(
                (f"median {np.median(stats[n]['lead']):.0f}, min {min(stats[n]['lead'])}" if stats[n]["lead"] else "-").rjust(22) for n in names))
    L.append("")
    L.append("Per video:")
    for p in per_video:
        tag = {"labels": "sim", "marks": "marked", "none": "UNMARKED"}[p["kind"]]
        L.append(f"  {p['name']}  [{tag}]  {p['n']} frames, {p['inview']} with the QR in view")
        for nm in names:
            q = p["pv"][nm]
            if p["kind"] == "none":
                first = p["first"][nm]
                L.append(f"      {nm:>22s}: boxes on {q['flag']}/{q['frames']} frames"
                         + (f", first stop-worthy run at {first / p['fps']:.1f} s" if first is not None else ", never a stop-worthy run"))
            else:
                L.append(f"      {nm:>22s}: found the QR in {q['hit']}/{q['pos']} in-view frames, "
                         f"fired on {q['alarm']}/{q['neg']} empty frames")
        if p["kind"] != "none" and args.reader:
            L.append(f"      {'normal reader':>22s}: " + (f"first decode at frame {p['read']}" if p["read"] is not None else "never decoded"))
    L.append("")
    L.append(f"{'ms / frame (this machine)':{w}s}" + "".join(
        f"{np.mean(stats[n]['ms']):>9.1f} (p95 {np.percentile(stats[n]['ms'], 95):.0f})".rjust(22) if stats[n]["ms"] else "-".rjust(22) for n in names))
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--videos", nargs="+", required=True,
                    help="folder(s) or video files. Truth: *_labels.csv (simulated), *_marks.json (made in the app), or none")
    ap.add_argument("--detector", action="append", help="gate or onnx:<file>; repeat to compare (default: gate)")
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--min-vis", type=float, default=0.6)
    ap.add_argument("--max-area", type=float, default=8.0)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.45)
    ap.add_argument("--imgsz", type=int, default=None)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--no-reader", dest="reader", action="store_false", help="skip the normal reader (faster)")
    ap.add_argument("--payload", default="", help="the 2 digits on your real QR (for the reader column); default: any 2 digits")
    ap.add_argument("--no-crop", action="store_true", help="ignore the crop saved with your marks")
    ap.add_argument("--save-video", metavar="DIR", help="write annotated videos here (green = your mark, coloured = detectors)")
    ap.add_argument("--verify-no-decode", action="store_true", help="+verify: don't try decoding the box (faster)")
    ap.add_argument("--json", help="write the numbers here")
    a = ap.parse_args()

    vids = []
    for p in a.videos:
        vids += sorted(f for f in glob.glob(os.path.join(p, "*")) if f.lower().endswith(VIDEO_EXT)) if os.path.isdir(p) else [p]
    if not vids:
        sys.exit("no videos found")
    dets = [make_detector(s, a) for s in (a.detector or ["gate"])]
    stats, per_video, scored_s = evaluate(vids, dets, a)
    print(report(stats, per_video, scored_s, a))
    if a.json:
        out = {n: {k: (v if not isinstance(v, list) or k != "ms" else float(np.mean(v))) for k, v in s.items()}
               for n, s in stats.items()}
        json.dump(out, open(a.json, "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
