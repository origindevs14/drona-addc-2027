"""
video_test.py - can the flight decoder find and read the QR in this video? Frame by frame.

    python video_test.py my_footage.mp4
    python video_test.py data/flight.mp4 --expect 58 --save data/flight_checked.mp4
    python video_test.py screen_rec.mp4 --crop 0.12,0.08,0.88,0.92 --colour green

Times are VIDEO time (frame / fps), i.e. when in the flight the code would have been accepted.
If a <video>_labels.csv from the generator sits next to the video, it is used automatically
to tell apart "QR not in view" from "QR in view but not read". For real footage you supply
that ground truth yourself by marking the QR in the app; marks live in <video>_marks.json
and override the labels file.

CROP: a screen recording has the player window, desktop and UI around the real footage, and
all that bright junk competes with the paper for the decoder's attention. Cropping to the
footage area is not cosmetic - it genuinely raises the read rate. Crops are stored as
fractions of the frame, so they survive a change of resolution.
"""
import argparse
import csv
import json
import os
import time
import cv2
import numpy as np

from decoder import (QRDecoder, CodeConsensus, COLOR_MODES, to_gray, brute_force,
                     box_quality, calibrate_roi_params, save_roi_params, load_roi_params)

METHOD_SETS = {
    "Default (zxing + ink + fallbacks)": "zxing,ink,clahe,sharpen,upscale",
    "Fast (zxing only)": "zxing",
    "Thorough (+ WeChat)": "zxing,ink,clahe,sharpen,upscale,wechat",
    "Default + prior match (2-digit codes)": "zxing,ink,clahe,sharpen,upscale,match",
    "OpenCV baseline (weak)": "opencv",
}


# ------------------------------------------------------------------ crop / scale plumbing
def prep_frame(frame, crop=None, upscale=1.0):
    """Apply the crop (fractions of the full frame) and the upscale the decoder will see."""
    if frame is None:
        return None
    if crop:
        h, w = frame.shape[:2]
        x0, y0, x1, y1 = crop
        x0, x1 = int(round(max(0.0, min(x0, x1)) * w)), int(round(min(1.0, max(x0, x1)) * w))
        y0, y1 = int(round(max(0.0, min(y0, y1)) * h)), int(round(min(1.0, max(y0, y1)) * h))
        if x1 - x0 >= 8 and y1 - y0 >= 8:
            frame = frame[y0:y1, x0:x1]
    if upscale and abs(upscale - 1.0) > 1e-6:
        frame = cv2.resize(frame, None, fx=upscale, fy=upscale, interpolation=cv2.INTER_CUBIC)
    return frame


def box_to_proc(box_frac, proc_shape, crop=None):
    """A mark (fractions of the ORIGINAL frame) -> pixel box in the processed frame."""
    ph, pw = proc_shape[:2]
    fx0, fy0, fx1, fy1 = box_frac
    if crop:
        cx0, cy0, cx1, cy1 = crop
        cw, ch = max(1e-9, cx1 - cx0), max(1e-9, cy1 - cy0)
        fx0, fx1 = (fx0 - cx0) / cw, (fx1 - cx0) / cw
        fy0, fy1 = (fy0 - cy0) / ch, (fy1 - cy0) / ch
    return (fx0 * pw, fy0 * ph, fx1 * pw, fy1 * ph)


# ------------------------------------------------------------------ ground truth
def load_labels(video_path):
    p = os.path.splitext(video_path)[0] + "_labels.csv"
    if not os.path.exists(p):
        return None, None
    with open(p) as f:
        rows = list(csv.DictReader(f))
    inside = [int(r["inside"]) for r in rows]
    payload = rows[0].get("payload") if rows else None
    return inside, payload


def marks_path(video_path):
    return os.path.splitext(video_path)[0] + "_marks.json"


def load_marks(video_path):
    """{frame_index: (fx0, fy0, fx1, fy1)} in fractions of the original frame."""
    try:
        with open(marks_path(video_path)) as f:
            d = json.load(f)
        return {int(k): tuple(float(v) for v in box) for k, box in d.get("marks", {}).items()}
    except (OSError, ValueError, TypeError, KeyError):
        return {}


def save_marks(video_path, marks, crop=None, note=""):
    p = marks_path(video_path)
    # float() throughout: numpy scalars arrive here from the UI and json can't serialise them
    with open(p, "w") as f:
        json.dump({"video": os.path.basename(video_path), "note": note,
                   "crop": [float(v) for v in crop] if crop else None,
                   "marks": {str(int(k)): [float(v) for v in box]
                             for k, box in sorted(marks.items())}}, f, indent=1)
    return p


def marks_to_inside(marks, n, max_gap=90):
    """
    Marked frames are ground truth. Between two marks that are close together the QR was
    obviously still on the ground, so presence is filled in and the box interpolated: mark
    every 15-20 frames and you get labels for the whole crossing.
    Returns (inside[list of 0/1], boxes[list of frac box or None]).
    """
    inside, boxes = [0] * n, [None] * n
    ks = sorted(k for k in marks if 0 <= k < n)
    for k in ks:
        inside[k], boxes[k] = 1, tuple(marks[k])
    for a, b in zip(ks, ks[1:]):
        if 1 < b - a <= max_gap:
            for i in range(a + 1, b):
                t = (i - a) / (b - a)
                inside[i] = 1
                boxes[i] = tuple(marks[a][j] * (1 - t) + marks[b][j] * t for j in range(4))
    return inside, boxes


# ------------------------------------------------------------------ the test
def analyze_video(path, methods="zxing,ink,clahe,sharpen,upscale", pattern=r"^\d{2}$", needed=3,
                  expect=None, save=None, progress=None, stop=None, preview=None, wechat_models=None,
                  color_mode="luma", crop=None, upscale=1.0, use_marks=True):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise IOError(f"Can't open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    inside, label_payload = load_labels(path)
    marks = load_marks(path) if use_marks else {}
    mark_inside = None
    if marks:
        mark_inside, _ = marks_to_inside(marks, max(total, max(marks) + 1))
        inside = mark_inside                      # hand-marked truth wins over generator labels
    expect = (expect or "").strip() or label_payload
    dec = QRDecoder(methods=methods.split(","), wechat_model_dir=wechat_models, color_mode=color_mode)
    cons = CodeConsensus(pattern=pattern or None, needed=needed)
    writer = None
    frames, times = [], []
    accepted = accepted_frame = None
    accept_img = None
    i = 0
    while True:
        if stop and stop():
            break
        ok, raw = cap.read()
        if not ok:
            break
        frame = prep_frame(raw, crop, upscale)
        t0 = time.perf_counter()
        hits = dec.decode(frame)
        times.append((time.perf_counter() - t0) * 1000)
        code = cons.feed(hits)
        just_accepted = False
        if code and accepted is None:
            accepted, accepted_frame = code, i
            just_accepted = True
        text = hits[0].text if hits else None
        frames.append({"frame": i, "t": i / fps, "text": text,
                       "method": hits[0].method if hits else "",
                       "corners": hits[0].corners.tolist() if hits else None,
                       "inside": inside[i] if inside and i < len(inside) else None})
        if save or preview:
            vis = draw_overlay(frame, hits, i, fps, accepted)
            if save:
                if writer is None:
                    writer = cv2.VideoWriter(save, cv2.VideoWriter_fourcc(*"mp4v"), fps,
                                             (vis.shape[1], vis.shape[0]))
                writer.write(vis)
            if preview and (i % 5 == 0 or hits):
                preview(vis)
            if just_accepted:
                accept_img = vis
        i += 1
        if progress:
            progress(i, total)
    cap.release()
    if writer:
        writer.release()

    reads = [f for f in frames if f["text"]]
    wrong = [f for f in reads if expect and f["text"] != expect]
    t = np.array(times) if times else np.array([0.0])
    res = {
        "path": path, "fps": fps, "frames": len(frames), "seconds": len(frames) / max(fps, 1e-6),
        "reads": len(reads), "first_read_t": reads[0]["t"] if reads else None,
        "accepted": accepted, "accepted_t": accepted_frame / fps if accepted is not None else None,
        "accepted_frame": accepted_frame, "expect": expect, "wrong_reads": len(wrong),
        "correct": (accepted == expect) if (accepted and expect) else None,
        "ms_mean": float(t.mean()), "ms_p95": float(np.percentile(t, 95)), "frames_list": frames,
        "accept_img": accept_img, "color_mode": color_mode, "crop": crop, "upscale": upscale,
        "truth": "marks" if marks else ("labels" if inside else "none"),
        "n_marks": len(marks), "methods": methods,
        "methods_used": {m: sum(1 for f in reads if f["method"] == m) for m in {f["method"] for f in reads}},
    }
    if inside:
        iv = [f for f in frames if f["inside"]]
        res["in_view"] = len(iv)
        res["read_in_view"] = sum(1 for f in iv if f["text"])
        res["missed"] = [f["frame"] for f in iv if not f["text"]]
    return res


def draw_overlay(frame, hits, i, fps, accepted=None, ghost=None):
    vis = frame.copy()
    if ghost is not None:
        x0, y0, x1, y1 = [int(v) for v in ghost]
        cv2.rectangle(vis, (x0, y0), (x1, y1), (0, 200, 255), 2)
        cv2.putText(vis, "marked", (x0, max(18, y0 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (0, 200, 255), 2)
    for h in hits:
        c = h.corners if isinstance(h.corners, np.ndarray) else np.array(h.corners, np.float32)
        cv2.polylines(vis, [c.astype(np.int32)], True, (0, 255, 0), 4)
        cv2.putText(vis, h.text, tuple(c[0].astype(int)), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 255, 0), 4)
    msg = f"t={i / max(fps, 1e-6):5.2f}s  " + (f"ACCEPTED {accepted}" if accepted else "searching")
    cv2.putText(vis, msg, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 255), 4)
    return vis


def read_frame(path, index):
    """One raw frame, no processing."""
    cap = cv2.VideoCapture(path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, index))
    ok, frame = cap.read()
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    cap.release()
    return (frame if ok else None), fps, n


def frame_at(path, index, methods="zxing,ink,clahe,sharpen,upscale", color_mode="luma",
             crop=None, upscale=1.0, ghost=None):
    """One frame of the video, decoded and annotated (for clicking on the timeline)."""
    raw, fps, _ = read_frame(path, index)
    if raw is None:
        return None, None
    frame = prep_frame(raw, crop, upscale)
    hits = QRDecoder(methods=methods.split(","), color_mode=color_mode).decode(frame)
    vis = draw_overlay(frame, hits, index, fps, None, ghost)
    cv2.putText(vis, f"frame {index}" + (f"  read {hits[0].text}" if hits else "  not read"),
                (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
    return vis, hits


# ------------------------------------------------------------------ mark-driven analyses
def compare_colours(path, methods="zxing,ink,clahe,sharpen,upscale", pattern=r"^\d{2}$", needed=3,
                    expect=None, crop=None, upscale=1.0, modes=None, progress=None, stop=None):
    """
    Run the whole test once per colour mode and rank them. This replaces guessing which
    channel is best: on grass the blue channel loses the code completely, and which of
    luma/green/red wins depends on the ground and the light, so measure it on your footage.
    """
    modes = list(modes or COLOR_MODES)
    rows = []
    for n, m in enumerate(modes):
        if stop and stop():
            break
        if progress:
            progress(n, len(modes))
        r = analyze_video(path, methods=methods, pattern=pattern, needed=needed, expect=expect,
                          color_mode=m, crop=crop, upscale=upscale)
        rows.append(dict(mode=m, accepted=r["accepted"], accepted_t=r["accepted_t"],
                         reads=r["reads"], frames=r["frames"], in_view=r.get("in_view"),
                         read_in_view=r.get("read_in_view"), ms=r["ms_mean"],
                         wrong=r["wrong_reads"], expect=r["expect"], truth=r["truth"]))
    rows.sort(key=lambda d: (-(d["read_in_view"] if d["read_in_view"] is not None else d["reads"]), d["ms"]))
    return rows


def colour_text(rows):
    if not rows:
        return "No colour modes ran."
    has_truth = rows[0]["in_view"] is not None
    L = ["Colour mode comparison, best first",
         f"  {'mode':10s} {'code':>6s} {'read':>12s} {'ms/frame':>9s} {'wrong':>6s}"]
    for d in rows:
        read = (f"{d['read_in_view']}/{d['in_view']} in view" if has_truth
                else f"{d['reads']}/{d['frames']} frames")
        L.append(f"  {d['mode']:10s} {str(d['accepted'] or '-'):>6s} {read:>12s} "
                 f"{d['ms']:9.0f} {d['wrong']:6d}")
    best, worst = rows[0], rows[-1]
    L.append("")
    L.append(f"Best here: {best['mode']}. Worst: {worst['mode']}.")
    if not has_truth:
        L.append("No ground truth for this video, so 'read' counts all frames including the ones")
        L.append("with no QR in them. Mark a few frames to get a proper in-view rate.")
    L.append("Set the winner in the Colour box, and use the same channel on the Pi.")
    return "\n".join(L)


def brute_force_marks(path, marks, pattern=r"^\d{2}$", color_mode="luma", crop=None, upscale=1.0,
                      max_seconds=6.0, only=None, fast_read=None, progress=None, stop=None):
    """
    For every frame you marked: throw the full sweep at that crop. Answers the only question
    a hand-drawn box can answer - was the code physically readable in that frame?
    fast_read: frames the normal pipeline already read, so the report can tell apart
    "the fast path missed something that was there" from "both managed it".
    """
    keys = sorted(k for k in marks if (only is None or k in only))
    out = []
    for n, k in enumerate(keys):
        if stop and stop():
            break
        if progress:
            progress(n, len(keys))
        raw, fps, _ = read_frame(path, k)
        if raw is None:
            continue
        frame = prep_frame(raw, crop, upscale)
        box = box_to_proc(marks[k], frame.shape, crop)
        rep = brute_force(frame, box, pattern=pattern, max_seconds=max_seconds)
        rep["frame"] = k
        rep["t"] = k / max(fps, 1e-6)
        rep["fast_read"] = None if fast_read is None else (k in fast_read)
        out.append(rep)
    got = [r for r in out if r["text"]]
    rescued = [r for r in got if r["fast_read"] is False]
    return dict(reports=out, n=len(out), n_read=len(got), n_rescued=len(rescued),
                know_fast=fast_read is not None,
                codes=sorted({r["text"] for r in got}),
                rescue_recipes=sorted({r["recipe"] for r in rescued}),
                recipes=sorted({r["recipe"] for r in got}))


def calibrate_from_marks(path, marks, color_mode="luma", crop=None, upscale=1.0,
                         max_pos=24, max_neg=24, apply_to_file=True, progress=None, stop=None):
    """
    Fit the ROI gate's thresholds to the marked frames. This is the only part of the pipeline
    that can actually learn from the boxes: it changes WHERE the slow steps are allowed to
    look, not what zxing can decode.
    """
    inside, boxes = marks_to_inside(marks, 10 ** 7)
    marked = sorted(k for k in marks)
    if not marked:
        raise ValueError("No marks to learn from. Mark the QR on a few frames first.")
    step = max(1, len(marked) // max_pos)
    pos_idx = marked[::step][:max_pos]
    cap = cv2.VideoCapture(path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    cap.release()
    marked_set = set()
    for k in marked:
        marked_set.update(range(k - 3, k + 4))
    free = [i for i in range(total) if i not in marked_set and not (i < len(inside) and inside[i])]
    neg_idx = free[::max(1, len(free) // max_neg)][:max_neg] if free else []

    pos, neg = [], []
    allidx = pos_idx + neg_idx
    for n, i in enumerate(allidx):
        if stop and stop():
            break
        if progress:
            progress(n, len(allidx) + 40)
        raw, _, _ = read_frame(path, i)
        if raw is None:
            continue
        g = to_gray(prep_frame(raw, crop, upscale), color_mode)
        if i in marks:
            pos.append((g, box_to_proc(marks[i], g.shape, crop)))
        else:
            neg.append(g)
    if not pos:
        raise ValueError("Couldn't read the marked frames back from the video.")
    params, rep = calibrate_roi_params(
        pos, neg, start=load_roi_params(),
        progress=(lambda d, t: progress(len(allidx) + int(40 * d / max(t, 1)), len(allidx) + 40))
        if progress else None, stop=stop)
    rep["saved_to"] = save_roi_params(params) if apply_to_file else None
    rep["quality"] = [box_quality(g, b, color_mode) for g, b in pos[:8]]
    return params, rep


# ------------------------------------------------------------------ reporting
def summary_text(r):
    lines = []
    if r["accepted"]:
        ok = "" if r["correct"] is None else ("  (CORRECT)" if r["correct"] else f"  (WRONG, expected {r['expect']})")
        lines.append(f"CODE {r['accepted']} ACCEPTED at {r['accepted_t']:.2f} s into the video "
                     f"(frame {r['accepted_frame']}){ok}")
    else:
        lines.append("NO CODE ACCEPTED" + (" (the QR was read in some frames, but not 3 matching)" if r["reads"] else ""))
    lines.append(f"Video: {r['frames']} frames, {r['seconds']:.1f} s at {r['fps']:.0f} fps")
    extra = []
    if r.get("color_mode", "luma") != "luma":
        extra.append(f"colour {r['color_mode']}")
    if r.get("crop"):
        extra.append("cropped " + ",".join(f"{v:.2f}" for v in r["crop"]))
    if r.get("upscale", 1.0) != 1.0:
        extra.append(f"upscale {r['upscale']}x")
    if extra:
        lines.append("Settings: " + "; ".join(extra))
    lines.append(f"Frames where the QR was read: {r['reads']} ({100.0 * r['reads'] / max(1, r['frames']):.0f}% of all frames)")
    if "in_view" in r:
        src = {"marks": f"your {r['n_marks']} marks", "labels": "the generator labels"}.get(r.get("truth"), "ground truth")
        lines.append(f"QR present ({src}): {r['in_view']} frames; read in {r['read_in_view']} of them "
                     f"({100.0 * r['read_in_view'] / max(1, r['in_view']):.0f}%)")
    if r["first_read_t"] is not None:
        lines.append(f"First read at {r['first_read_t']:.2f} s")
    if r["expect"]:
        lines.append(f"Wrong reads: {r['wrong_reads']} (should be 0)")
    lines.append(f"Decode time on this computer: mean {r['ms_mean']:.0f} ms, p95 {r['ms_p95']:.0f} ms "
                 f"(~{1000.0 / max(r['ms_mean'], 1e-3):.0f} fps). The Pi will be slower.")
    if r["methods_used"]:
        lines.append("Read by: " + ", ".join(f"{k} {v}" for k, v in sorted(r["methods_used"].items(), key=lambda x: -x[1])))
    return "\n".join(lines)


def brute_text(res):
    L = [f"Brute force on {res['n']} marked frames: read {res['n_read']}, failed {res['n'] - res['n_read']}"]
    if res["codes"]:
        L.append("Codes found: " + ", ".join(res["codes"]))
    if res.get("know_fast"):
        L.append(f"Of those, {res['n_rescued']} were frames the normal pipeline had MISSED.")
        if res["n_rescued"]:
            L.append("What rescued them: " + "; ".join(res["rescue_recipes"][:6]))
            L.append("-> that step found real information the flight ladder is walking past.")
            L.append("   Worth adding if it is cheap; measure it before trusting it (the sweep")
            L.append("   wins on frames that were already fine too).")
        elif res["n_read"]:
            L.append("-> nothing rescued: the sweep only read frames the fast pipeline already had.")
            L.append("   No evidence of a gap in the ladder. The misses are pixels, not algorithm.")
    elif res["codes"]:
        L.append("What worked:  " + "; ".join(res["recipes"][:6]))
        L.append("(Run the test first and the report will say which of these the fast pipeline missed.)")
    L.append("")
    for r in res["reports"]:
        q = r["quality"]
        tag = "" if r["fast_read"] is None else ("  [fast: read]" if r["fast_read"] else "  [fast: MISSED]")
        L.append(f"  frame {r['frame']:5d} t={r['t']:5.2f}s  {q['side']:.0f} px box "
                 f"({q['px_per_module']:.1f} px/module), contrast {q['contrast']:.0f}, "
                 f"sharpness {q['sharpness']:.0f}{tag}  ->  " +
                 (f"READ '{r['text']}' via {r['recipe']}" if r["text"] else
                  f"nothing ({r['tried']} attempts" + (", timed out)" if r.get("timed_out") else ")")))
    if res["n"] and not res["n_read"]:
        L.append("")
        L.append("Nothing read anywhere, with everything thrown at it. The information is not in")
        L.append("these frames, so no decoder change will help. Check px/module above: under ~3")
        L.append("it is too small, so fly lower or print bigger. If px/module is 4+ but sharpness")
        L.append("is low, it is blur: shorten the shutter or damp the mount.")
    return "\n".join(L)


def calib_text(params, rep):
    L = ["ROI gate fitted to your marks",
         f"  positives {rep['n_pos']} marked frames, negatives {rep['n_neg']} empty frames",
         f"  found the QR: {100 * rep['before_hit']:.0f}% -> {100 * rep['after_hit']:.0f}%",
         f"  junk boxes per empty frame: {rep['before_junk']:.2f} -> {rep['after_junk']:.2f}",
         f"  score {rep['before_score']:.3f} -> {rep['after_score']:.3f}"]
    if rep["changed"]:
        L.append("  changed: " + ", ".join(f"{k} {a:g}->{b:g}" for k, (a, b) in rep["changed"].items()))
    else:
        L.append("  nothing changed: the defaults were already the best of the grid here.")
    if rep.get("saved_to"):
        L.append(f"  saved to {os.path.basename(rep['saved_to'])} - the decoder (and the Pi) now load it")
    L.append("")
    L.append("This moves the gate that decides WHERE to look. It cannot make an unreadable")
    L.append("frame readable - use Try hard on marks to find out if a frame was readable at all.")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--expect", help="the code that should be read (auto from _labels.csv if present)")
    ap.add_argument("--methods", default="zxing,ink,clahe,sharpen,upscale")
    ap.add_argument("--colour", "--color", dest="colour", default="luma", choices=list(COLOR_MODES))
    ap.add_argument("--crop", help="x0,y0,x1,y1 as fractions of the frame, e.g. 0.1,0.1,0.9,0.9")
    ap.add_argument("--upscale", type=float, default=1.0)
    ap.add_argument("--pattern", default=r"^\d{2}$")
    ap.add_argument("--needed", type=int, default=3)
    ap.add_argument("--save", help="write an annotated copy of the video here")
    ap.add_argument("--brute", action="store_true", help="brute force every marked frame instead")
    ap.add_argument("--calibrate", action="store_true", help="fit the ROI gate to the marks instead")
    ap.add_argument("--compare-colours", "--compare-colors", dest="compare", action="store_true",
                    help="run the test once per colour mode and rank them")
    a = ap.parse_args()
    crop = tuple(float(v) for v in a.crop.split(",")) if a.crop else None
    if a.compare:
        print(colour_text(compare_colours(a.video, a.methods, a.pattern, a.needed, a.expect,
                                          crop, a.upscale,
                                          progress=lambda i, n: print(f"  {i}/{n}", end="\r"))))
        return
    if a.brute or a.calibrate:
        marks = load_marks(a.video)
        if not marks:
            raise SystemExit(f"No marks in {marks_path(a.video)} - mark the QR in the app first.")
        if a.brute:
            print(brute_text(brute_force_marks(a.video, marks, a.pattern, a.colour, crop, a.upscale,
                                               progress=lambda i, n: print(f"  {i}/{n}", end="\r"))))
        else:
            p, rep = calibrate_from_marks(a.video, marks, a.colour, crop, a.upscale,
                                          progress=lambda i, n: print(f"  {i}/{n}", end="\r"))
            print(calib_text(p, rep))
        return
    r = analyze_video(a.video, a.methods, a.pattern, a.needed, a.expect, a.save,
                      progress=lambda i, n: print(f"  {i}/{n or '?'}", end="\r"),
                      color_mode=a.colour, crop=crop, upscale=a.upscale)
    print("\n" + summary_text(r))


if __name__ == "__main__":
    main()
