"""
verify.py - confirm that a box really contains a QR code, from its structure.

A detector (neural net) says "QR-ish thing here, 0.7". This second stage looks inside the box with
cheap, explainable checks and either confirms it or throws it out, so the drone doesn't stop for a
person, a window grille or a patch of bright dirt.

What it checks (all computed on the box, scaled to ~96 px so distance doesn't matter):
  decode      zxing can read it -> certain, score 1.0 (rarely possible at 6 m)
  ortho       edges run in TWO PERPENDICULAR directions with similar strength (a grid of modules).
              Window bars / stripes have one direction only; people and foliage have none.
  bimodal     pixels fall into two clean groups, ink and paper (Otsu separability)
  dark        about 45 % of the box is ink
  coverage    edge energy is spread over the whole box (QR is textured everywhere, a person isn't)
  contrast    ink and paper are clearly different
  (shape)     a box that is clearly elongated (not cut off by the frame edge) is rejected outright.
              This is a plain rule, not a learned weight: the simulator's boxes are unrealistically
              square, and a fitted "squareness" weight would reject real detector boxes.
  triplet     three finder-pattern-like blobs (dark core, light ring, dark ring) in a right-angled
              layout, matched at several sizes with blur allowed. The strongest single clue.
  finder      OpenCV's own finder-pattern detector agrees (rarely fires on blurry boxes)

The checks are combined with a small logistic model (verify_weights.json). The shipped weights are
fitted on SIMULATED QR crops plus real photographs of things that are not QR codes. Refit them on
your own footage (see "fit" below): that is what makes them yours.

Usage
    python verify.py crop.png                       # score a whole image as one box
    python verify.py frame.png 620 850 662 893      # score a box inside a frame
    python verify.py fit --videos clips\\  [--detector onnx:best.onnx] [--builtin-negs] [--out verify_weights.json]
        videos need truth: *_labels.csv (simulated) or *_marks.json (made in the app).
        --detector adds every box the detector draws where there is NO QR as a negative: the
        hard negatives (people, grilles) that the checks must learn to reject.
"""
import argparse
import json
import math
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
WEIGHTS_FILE = os.path.join(HERE, "verify_weights.json")
FEATURES = ["contrast", "bimodal", "dark", "ortho", "coverage", "finder", "triplet"]
SIDE = 96

DEFAULT_WEIGHTS = dict(features=FEATURES, bias=-6.0, w=[1.5, 3.0, 1.5, 3.0, 2.0, 1.5, 6.0],
                       threshold=0.5, note="hand-set defaults; run `python verify.py fit` to fit")


def load_weights(path=WEIGHTS_FILE):
    try:
        with open(path) as f:
            d = json.load(f)
        if d.get("features") == FEATURES:
            return d
    except (OSError, ValueError):
        pass
    return dict(DEFAULT_WEIGHTS)


def _gray(frame):
    if frame.ndim == 2:
        return frame
    if frame.shape[2] == 4:
        frame = frame[:, :, :3]
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


def _crop(gray, box, side=SIDE):
    h, w = gray.shape[:2]
    x0, y0, x1, y1 = box
    x0, y0 = int(max(0, math.floor(x0))), int(max(0, math.floor(y0)))
    x1, y1 = int(min(w, math.ceil(x1))), int(min(h, math.ceil(y1)))
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None, 1.0, False
    at_edge = x0 <= 1 or y0 <= 1 or x1 >= w - 1 or y1 >= h - 1    # cut off by the frame: not square, that's fine
    c = gray[y0:y1, x0:x1]
    s = side / max(c.shape[:2])
    c = cv2.resize(c, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    return c, (x1 - x0) / (y1 - y0), at_edge


# ---------------------------------------------------------------- finder-pattern triplet
_TEMPLATES = {}


def _finder_template(m, shape):
    """Dark 3x3 core, light ring, dark ring, light surround, in module units m (px)."""
    key = (round(m, 2), shape)
    if key in _TEMPLATES:
        return _TEMPLATES[key]
    T = int(round(8.6 * m)) | 1
    yy, xx = np.mgrid[:T, :T].astype(np.float32) - T // 2
    d = np.maximum(np.abs(xx), np.abs(yy)) if shape == "sq" else np.hypot(xx, yy) * 0.93
    t = np.ones((T, T), np.float32)
    t[d <= 3.5 * m] = 0.0
    t[d <= 2.5 * m] = 1.0
    t[d <= 1.5 * m] = 0.0
    t = cv2.GaussianBlur(t, (0, 0), max(0.5, 0.35 * m))
    _TEMPLATES[key] = t
    return t


def finder_triplet(c, scales=(2.4, 2.9, 3.5, 4.2, 5.0, 6.0)):
    """Look for three finder-pattern-like blobs in a right-angled layout. Rotation is handled only
    roughly (square and round templates), blur is handled by blurring the template.
    Returns (correlation 0..1, geometry 0..1)."""
    g = cv2.GaussianBlur(c.astype(np.float32), (0, 0), 0.7)
    best = (0.0, 0.0, 0.0)
    for m in scales:
        T = int(round(8.6 * m)) | 1
        pad = T // 2
        gp = cv2.copyMakeBorder(g, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
        if gp.shape[0] < T + 2 or gp.shape[1] < T + 2:
            continue
        R = None
        for shape in ("sq", "round"):
            r = cv2.matchTemplate(gp, _finder_template(m, shape), cv2.TM_CCOEFF_NORMED)
            R = r if R is None else np.maximum(R, r)
        R = R.copy()
        peaks = []
        for _ in range(3):
            _, mx, _, loc = cv2.minMaxLoc(R)
            if mx <= 0.05:
                break
            peaks.append((mx, loc[0], loc[1]))
            x, y = loc
            r0 = int(3.5 * m)
            R[max(0, y - r0):y + r0 + 1, max(0, x - r0):x + r0 + 1] = -1
        if len(peaks) < 3:
            continue
        pts = np.array([[p[1], p[2]] for p in peaks], np.float32)
        dd = sorted([float(np.linalg.norm(pts[i] - pts[j])) for i, j in ((0, 1), (0, 2), (1, 2))])
        a, b, h = dd
        leg = (a + b) / 2
        if leg < 12 * m:                              # real finders sit >= 14 modules apart
            geom = 0.0
        else:
            err = max(abs(a - b) / leg, abs(h / (1.4142 * leg) - 1))
            geom = float(np.clip(1 - err / 0.35, 0, 1))
        corr = float(np.mean([p[0] for p in peaks]))
        if corr * geom > best[0] * best[1]:
            best = (corr, geom, m)
    return float(np.clip(best[0], 0, 1)), best[1]


def structure_features(c, aspect, use_finder=True, at_edge=False):
    """c: uint8 gray crop with the longer side = SIDE. Returns {feature: value ~0..1}."""
    f = {}
    p5, p95 = np.percentile(c, [5, 95])
    f["contrast"] = float((p95 - p5) / (p95 + p5 + 1e-6))
    t, _ = cv2.threshold(c, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    lo, hi = c[c <= t].astype(np.float32), c[c > t].astype(np.float32)
    var = float(c.astype(np.float32).var()) + 1e-6
    if lo.size and hi.size:
        w0, w1 = lo.size / c.size, hi.size / c.size
        f["bimodal"] = float(w0 * w1 * (lo.mean() - hi.mean()) ** 2 / var)
        dark = w0
    else:
        f["bimodal"], dark = 0.0, 0.0
    f["dark"] = float(np.clip(1 - abs(dark - 0.45) / 0.45, 0, 1))
    g = cv2.GaussianBlur(c.astype(np.float32), (0, 0), 1.0)
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    th = np.arctan2(gy, gx)
    sel = mag > np.percentile(mag, 66)
    wgt = mag[sel]
    if wgt.size and wgt.sum() > 0:
        z = (wgt * np.exp(4j * th[sel])).sum() / wgt.sum()
        r4, phi = abs(z), np.angle(z) / 4.0
        e1 = float((wgt * np.cos(th[sel] - phi) ** 2).sum())
        e2 = float((wgt * np.sin(th[sel] - phi) ** 2).sum())
        balance = min(e1, e2) / (max(e1, e2) + 1e-9)
        f["ortho"] = float(r4 * balance)                      # grid: ~1; stripes: ~0; clutter: ~0
    else:
        f["ortho"] = 0.0
    h, w = mag.shape
    cells = [mag[i * h // 4:(i + 1) * h // 4, j * w // 4:(j + 1) * w // 4].mean() for i in range(4) for j in range(4)]
    f["coverage"] = float(np.mean(np.array(cells) > 0.5 * mag.mean())) if mag.mean() > 0 else 0.0
    corr, geom = finder_triplet(c)
    f["triplet"] = corr * geom
    f["finder"] = 0.0
    if use_finder:
        try:
            big = cv2.resize(c, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
            big = cv2.copyMakeBorder(big, 30, 30, 30, 30, cv2.BORDER_CONSTANT, value=int(np.percentile(c, 95)))
            ok, _ = cv2.QRCodeDetector().detect(big)
            f["finder"] = 1.0 if ok else 0.0
        except cv2.error:
            pass
    return f


def try_decode(gray, box):
    """Can zxing read it? Returns the text or None. Only worth trying on boxes big enough to read."""
    try:
        import zxingcpp
    except ImportError:
        return None
    h, w = gray.shape[:2]
    x0, y0, x1, y1 = box
    m = 0.15 * max(x1 - x0, y1 - y0)
    c = gray[int(max(0, y0 - m)):int(min(h, y1 + m)), int(max(0, x0 - m)):int(min(w, x1 + m))]
    if c.size == 0 or min(c.shape) < 20:
        return None
    if max(c.shape) < 200:
        s = 200 / max(c.shape)
        c = cv2.resize(c, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
    r = zxingcpp.read_barcodes(c)
    return r[0].text if r else None


class QRVerifier:
    def __init__(self, weights=None, decode=True, finder=True, threshold=None):
        self.w = weights or load_weights()
        self.decode, self.finder = decode, finder
        self.threshold = float(threshold if threshold is not None else self.w.get("threshold", 0.5))

    def features(self, frame, box):
        gray = _gray(frame)
        c, aspect, edge = _crop(gray, box)
        return None if c is None else structure_features(c, aspect, self.finder, edge)

    def score(self, frame, box):
        """-> (probability the box is a QR, info dict). Box = (x0, y0, x1, y1) in pixels."""
        gray = _gray(frame)
        if self.decode:
            txt = try_decode(gray, box)
            if txt:
                return 1.0, dict(decoded=txt)
        c, aspect, edge = _crop(gray, box)
        if c is None:
            return 0.0, dict(reason="box too small")
        if not edge and not (0.5 <= aspect <= 2.0):
            return 0.01, dict(reason=f"box is {aspect:.2f}:1, not square")
        f = structure_features(c, aspect, self.finder, edge)
        z = self.w["bias"] + sum(wi * f[k] for wi, k in zip(self.w["w"], FEATURES))
        return float(1 / (1 + math.exp(-max(-30, min(30, z))))), dict(features=f, logit=z)

    def accept(self, frame, box):
        p, info = self.score(frame, box)
        return p >= self.threshold, p, info


# ------------------------------------------------------------------ fitting
def fit_logistic(X, y, l2=1.0, iters=50):
    """Plain L2 logistic regression by Newton steps. No sklearn needed on your PC."""
    X1 = np.hstack([X, np.ones((len(X), 1))])
    beta = np.zeros(X1.shape[1])
    R = np.eye(X1.shape[1]) * l2
    R[-1, -1] = 0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(X1 @ beta, -30, 30)))
        grad = X1.T @ (p - y) + R @ beta
        H = (X1 * (p * (1 - p))[:, None]).T @ X1 + R + 1e-6 * np.eye(X1.shape[1])
        step = np.linalg.solve(H, grad)
        beta -= step
        if np.abs(step).max() < 1e-7:
            break
    return beta[:-1], float(beta[-1])


def auc(scores, labels):
    s, l = np.asarray(scores), np.asarray(labels)
    pos, neg = s[l == 1], s[l == 0]
    if not len(pos) or not len(neg):
        return float("nan")
    return float((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean())


def _box_jitter(rng, box, shape):
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    s = rng.uniform(1.0, 1.5)
    cx, cy = (x0 + x1) / 2 + rng.uniform(-0.12, 0.12) * w, (y0 + y1) / 2 + rng.uniform(-0.12, 0.12) * h
    return (max(0, cx - s * w / 2), max(0, cy - s * h / 2), min(shape[1], cx + s * w / 2), min(shape[0], cy + s * h / 2))


def _random_box(rng, shape, sides):
    h, w = shape[:2]
    side = float(rng.choice(sides)) * rng.uniform(0.85, 1.15)
    a = rng.uniform(0.8, 1.25)
    bw, bh = side * math.sqrt(a), side / math.sqrt(a)
    if bw >= w or bh >= h:
        return None
    x0, y0 = rng.uniform(0, w - bw), rng.uniform(0, h - bh)
    return (x0, y0, x0 + bw, y0 + bh)


def collect_from_videos(videos, rng, detector=None, stride=2, use_finder=True, log=print):
    """Rows (features, label, group) from videos that have truth. group = the video, for honest splits."""
    from detector_eval import load_truth, _truth_for, on_target
    from video_test import prep_frame
    ns = argparse.Namespace(payload="", no_crop=False)
    rows = []
    for gi, v in enumerate(videos):
        trows, crop, kind = load_truth(v, ns)
        if kind == "none":
            log(f"  {os.path.basename(v)}: no labels or marks, skipped")
            continue
        for r in trows:
            r["crop"] = crop
        cap = cv2.VideoCapture(v)
        sizes = []
        npos = nneg = nhard = 0
        for i in range(len(trows)):
            ok, raw = cap.read()
            if not ok:
                break
            if i % stride:
                continue
            frame = prep_frame(raw, crop)
            vis, qpx, truth = _truth_for(trows[i], kind, frame)
            gray = _gray(frame)
            if vis >= 0.6 and truth is not None:
                sizes.append(max(truth[2] - truth[0], truth[3] - truth[1]))
                for box in (truth, _box_jitter(rng, truth, frame.shape)):
                    c, asp, edge = _crop(gray, box)
                    if c is not None:
                        rows.append((structure_features(c, asp, use_finder, edge), 1, gi)); npos += 1
            elif vis <= 0.0:
                for _ in range(2):
                    box = _random_box(rng, frame.shape, sizes or [60, 90, 120, 170])
                    if box:
                        c, asp, edge = _crop(gray, box)
                        if c is not None:
                            rows.append((structure_features(c, asp, use_finder, edge), 0, gi)); nneg += 1
            if detector is not None and (vis <= 0.0 or vis >= 0.6):
                for d in detector.detect(frame):
                    if vis > 0 and truth is not None and on_target(d, truth, 8.0):
                        continue                                       # that one is the real QR
                    c, asp, edge = _crop(gray, d[:4])
                    if c is not None:
                        rows.append((structure_features(c, asp, use_finder, edge), 0, gi)); nhard += 1
        cap.release()
        log(f"  {os.path.basename(v)}: {npos} QR crops, {nneg} random empty crops, {nhard} detector false boxes")
    return rows


def collect_builtin_negatives(rng, n_per_image=40, use_finder=True):
    """Real photographs of things that are not QR codes (bundled with scikit-image), degraded like
    camera frames: shrunk, blurred, noisy. Group ids start at 1000 so they split by image."""
    try:
        import skimage.data as sd
    except ImportError:
        print("  scikit-image not installed: pip install scikit-image   (skipping built-in negatives)")
        return []
    names = ["astronaut", "brick", "camera", "cell", "chelsea", "clock", "coffee", "coins", "grass", "gravel",
             "horse", "moon", "page", "text", "rocket", "checkerboard", "retina", "immunohistochemistry"]
    rows = []
    for gi, n in enumerate(names):
        try:
            im = getattr(sd, n)()
        except Exception:
            continue
        g = _gray(im if im.ndim == 2 else cv2.cvtColor(im, cv2.COLOR_RGB2BGR)).astype(np.uint8)
        for _ in range(n_per_image):
            s = rng.uniform(0.2, 1.0)
            x = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            if rng.random() < 0.8:
                x = cv2.GaussianBlur(x, (0, 0), rng.uniform(0.3, 2.2))
            x = np.clip(x.astype(np.float32) * rng.uniform(0.6, 1.2) + rng.normal(0, rng.uniform(0, 6), x.shape), 0, 255).astype(np.uint8)
            box = _random_box(rng, x.shape, [30, 45, 60, 90, 120, 160])
            if box:
                c, asp, edge = _crop(x, box)
                if c is not None:
                    rows.append((structure_features(c, asp, use_finder, edge), 0, 1000 + gi))
    return rows


def fit_from_rows(rows, holdout_frac=0.25, seed=0, log=print):
    X = np.array([[r[0][k] for k in FEATURES] for r in rows])
    y = np.array([r[1] for r in rows], float)
    g = np.array([r[2] for r in rows])
    groups = np.unique(g)
    rng = np.random.default_rng(seed)
    hold = set(rng.choice(groups, max(1, int(len(groups) * holdout_frac)), replace=False).tolist())
    te = np.array([gi in hold for gi in g])
    log(f"{int(y.sum())} QR crops, {int((1 - y).sum())} non-QR crops from {len(groups)} sources; "
        f"{len(hold)} sources held out for the check below")
    if te.all() or (~te).all() or y[~te].sum() == 0 or y[te].sum() == 0 or (1 - y[~te]).sum() == 0 or (1 - y[te]).sum() == 0:
        log("held-out split would be empty: fitting and reporting on everything")
        te = np.zeros(len(y), bool)
    w, b = fit_logistic(X[~te], y[~te], l2=1.0)
    sc = 1 / (1 + np.exp(-np.clip(X @ w + b, -30, 30)))
    if te.any():
        log(f"HELD-OUT: AUC {auc(sc[te], y[te]):.3f}")
        for keep in (0.90, 0.95, 0.99):
            thr = float(np.quantile(sc[~te][y[~te] == 1], 1 - keep))
            neg_pass = float((sc[te][y[te] == 0] >= thr).mean())
            pos_keep = float((sc[te][y[te] == 1] >= thr).mean())
            log(f"  threshold {thr:.2f}: keeps {100 * pos_keep:.1f} % of real QRs, passes {100 * neg_pass:.1f} % of non-QR boxes")
    w, b = fit_logistic(X, y, l2=1.0)                         # final fit on everything
    sc = 1 / (1 + np.exp(-np.clip(X @ w + b, -30, 30)))
    # Threshold: where real QRs and non-QRs are best separated (TPR - FPR largest), not "keep 97 %
    # of QRs": the last few percent are blurred beyond recognition and would drag it to noise level.
    cand = np.unique(np.quantile(sc, np.linspace(0.01, 0.99, 197)))
    tpr = np.array([(sc[y == 1] >= t).mean() for t in cand])
    fpr = np.array([(sc[y == 0] >= t).mean() for t in cand])
    k = int(np.argmax(tpr - fpr))
    thr = float(cand[k])
    log("operating points (all data; optimistic):")
    for name, t in (("chosen (best separation)", thr),
                    ("stricter  (~5 % of non-QR pass)", float(cand[np.argmin(np.abs(fpr - 0.05))])),
                    ("looser    (~30 % of non-QR pass)", float(cand[np.argmin(np.abs(fpr - 0.30))]))):
        log(f"  {name:34s} thr {t:.3f}: keeps {100 * (sc[y == 1] >= t).mean():5.1f} % of QRs, "
            f"passes {100 * (sc[y == 0] >= t).mean():5.1f} % of non-QR crops")
    log("weights: " + ", ".join(f"{k_} {wi:+.2f}" for k_, wi in zip(FEATURES, w)) + f", bias {b:+.2f}")
    return dict(features=FEATURES, bias=b, w=[float(v) for v in w], threshold=round(thr, 4),
                note=f"fitted on {int(y.sum())} QR / {int((1 - y).sum())} non-QR crops")


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "fit":
        ap = argparse.ArgumentParser(prog="verify.py fit")
        ap.add_argument("fit")
        ap.add_argument("--videos", nargs="+", required=True)
        ap.add_argument("--detector", help="onnx:<file>: add its false boxes as hard negatives")
        ap.add_argument("--conf", type=float, default=0.15)
        ap.add_argument("--builtin-negs", action="store_true", help="add real photos of non-QR things (needs scikit-image)")
        ap.add_argument("--no-finder", action="store_true", help="skip the OpenCV finder check (faster)")
        ap.add_argument("--stride", type=int, default=2)
        ap.add_argument("--out", default=WEIGHTS_FILE)
        a = ap.parse_args()
        import glob
        from detector_eval import VIDEO_EXT, make_detector
        vids = []
        for p in a.videos:
            vids += sorted(f for f in glob.glob(os.path.join(p, "*")) if f.lower().endswith(VIDEO_EXT)) if os.path.isdir(p) else [p]
        det = make_detector(a.detector, argparse.Namespace(conf=a.conf, iou=0.45, imgsz=None, threads=None)) if a.detector else None
        rng = np.random.default_rng(0)
        rows = collect_from_videos(vids, rng, det, a.stride, not a.no_finder)
        if a.builtin_negs:
            rows += collect_builtin_negatives(rng, use_finder=not a.no_finder)
        if not any(r[1] for r in rows) or not any(not r[1] for r in rows):
            sys.exit("Need both QR crops (videos with marks/labels) and non-QR crops to fit.")
        wts = fit_from_rows(rows)
        json.dump(wts, open(a.out, "w"), indent=1)
        print(f"saved {a.out}")
        return
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image")
    ap.add_argument("box", nargs="*", type=float, help="x0 y0 x1 y1 (default: whole image)")
    a = ap.parse_args()
    img = cv2.imread(a.image)
    if img is None:
        sys.exit(f"can't read {a.image}")
    box = tuple(a.box) if len(a.box) == 4 else (0, 0, img.shape[1], img.shape[0])
    v = QRVerifier()
    p, info = v.score(img, box)
    print(f"score {p:.3f}  ->  {'QR' if p >= v.threshold else 'NOT a QR'} (threshold {v.threshold:.2f})")
    for k, val in info.get("features", {}).items():
        print(f"  {k:9s} {val:.2f}")
    if "decoded" in info:
        print(f"  decoded: {info['decoded']!r}")


if __name__ == "__main__":
    main()
