"""
decoder.py - the QR decode pipeline that will actually fly.

    from decoder import QRDecoder, CodeConsensus
    dec = QRDecoder()                     # zxing-cpp + preprocessing ladder + WeChat fallback
    hits = dec.decode(frame)              # list of Hit(text, corners, method)
    cons = CodeConsensus(pattern=r"^\\d{2}$", needed=3)
    code = cons.feed(hits)                # returns the code once 3 frames agree, else None

Methods (pass to QRDecoder(methods=...) to compare in the benchmark):
  "zxing"     zxing-cpp on the grey frame
  "ink"       zxing-cpp after an ink-level threshold: restores a missing white margin
              (QR printed edge to edge on A3, grass touching the code)
  "clahe"     zxing-cpp after local contrast boost (helps glare / shade)
  "sharpen"   zxing-cpp after unsharp mask (helps mild blur)
  "upscale"   zxing-cpp on a 2x upscaled crop around the brightest/most-QR-like region
  "wechat"    OpenCV WeChat QR on the candidate crop (CNN if model files given, else its classic
              detector). Slow on full frames, so it only ever sees a crop; opt-in, not default.
  "match"     prior match (reconstruct.py): compares the crop against all 100 possible 2-digit
              codes and keeps the best fit. Reads codes too blurred for any blind decoder, but
              can only ever answer one of the codes it was told about. Opt-in, last resort,
              needs a payload format that matches the real code (see README).
  "opencv"    plain cv2.QRCodeDetector (baseline only; weakest)
The ladder stops at the first method that returns something, so clean frames stay fast.
"""
from collections import Counter, deque
from dataclasses import dataclass
import json
import os
import re
import time
import cv2
import numpy as np
import zxingcpp

DEFAULT_METHODS = ("zxing", "ink", "clahe", "sharpen", "upscale")

# Binarizers the "ink" step hands to zxing. The brute-force sweep kept reporting that
# GlobalHistogram cracked marked frames, so it was added here and MEASURED on four videos
# (142 in-view frames): 40% read before, 40% after, and ~1.5 ms/frame slower. It was
# winning on frames the fast path already read, which is no evidence of a gap. Left as a
# one-line switch because it costs nothing to re-test on real footage.
INK_BINARIZERS = (None,)

# ---------------------------------------------------------------- colour handling
# A QR is black on white, so in principle any channel works. In practice the channel
# matters: on GRASS the green channel is bright (grass reflects green) while the ink
# stays dark, so paper/ink contrast is highest there; the red channel makes grass dark
# and the contrast against black ink collapses. "luma_rgb" is the same luma conversion
# with the channels the other way round: use it when the frames came from a source that
# hands over RGB where OpenCV expects BGR (picamera2 "RGB888", some screen recorders).
# Measured on generated grass footage: luma and green read 32 frames, red 25, blue 4.
# Blue is the trap - grass reflects almost no blue, so dark grass and dark ink end up the
# same shade and the code vanishes. There is no "auto" option on purpose: picking the
# highest-variance channel measures the grass texture, not the paper/ink contrast, and it
# scored 7 out of 32. Use "Compare colours" in the app to measure it on YOUR footage.
COLOR_MODES = {
    "luma": "Grey - luma, BGR source (default)",
    "luma_rgb": "Grey - luma, RGB source (swapped channels)",
    "green": "Green channel only",
    "red": "Red channel only",
    "blue": "Blue channel only (weak on grass)",
    "mean": "Average of the three channels",
}


def to_gray(frame, mode="luma"):
    """One channel for the decoder to work on. `frame` may already be single-channel."""
    if frame is None:
        return None
    if frame.ndim == 2:
        return frame
    if mode == "luma":
        return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if mode == "luma_rgb":
        return cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
    if mode in ("blue", "green", "red"):
        return frame[:, :, {"blue": 0, "green": 1, "red": 2}[mode]].copy()
    if mode == "mean":
        return frame.mean(axis=2).astype(np.uint8)
    raise ValueError(f"unknown colour mode {mode!r}")


# ---------------------------------------------------------------- ROI gate parameters
# paper_rois() is the cheap gate that decides where the slow decode steps are allowed to
# look. These are its thresholds; they can be fitted to marked footage (see
# calibrate_roi_params) and saved to roi_tuning.json, which is then loaded by default.
ROI_DEFAULTS = dict(bright_frac=0.6, contrast_abs=6.0, contrast_rel=0.15,
                    ink_contrast_abs=8.0, ink_contrast_rel=0.3,
                    dark_lo=0.10, dark_hi=0.80, aspect_max=4.0,
                    area_min=12.0, area_frac_max=0.25, margin_frac=0.35)
ROI_TUNING_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "roi_tuning.json")


def load_roi_params(path=ROI_TUNING_FILE):
    p = dict(ROI_DEFAULTS)
    try:
        with open(path) as f:
            saved = json.load(f)
        p.update({k: float(v) for k, v in saved.items() if k in ROI_DEFAULTS})
    except (OSError, ValueError, TypeError):
        pass
    return p


def save_roi_params(params, path=ROI_TUNING_FILE):
    with open(path, "w") as f:
        json.dump({k: float(params[k]) for k in ROI_DEFAULTS if k in params}, f, indent=2)
    return path


@dataclass
class Hit:
    text: str
    corners: np.ndarray   # 4x2 image points (in the frame you passed in)
    method: str


class QRDecoder:
    def __init__(self, methods=DEFAULT_METHODS, wechat_model_dir=None, max_ms=None, roi=True,
                 color_mode="luma", roi_params=None, match_cfg=None):
        self.methods = tuple(methods)
        # prior-match settings: {"template": "{:02d}", "count": 100, "versions": (1,), "eccs": "LMQH",
        #                        "min_score": 0.60, "min_margin": 0.10}. Thresholds come from the
        # benchmark: every wrong or impostor answer seen had margin <= 0.07, so 0.10 leaves a buffer.
        # match_every / match_rois bound the cost: it runs only on every Nth frame that nothing else
        # could read, and only on the largest bright patch. Frames that fail the whole ladder tend
        # to be followed by more of the same, so skipping some loses little and keeps the loop fast.
        self.match_cfg = dict(template="{:02d}", count=100, versions=(1,), eccs="LMQH",
                              min_score=0.60, min_margin=0.10, match_every=3, match_rois=1)
        self.match_cfg.update(match_cfg or {})
        self._matcher = None
        self._match_tick = 0
        self.color_mode = color_mode
        self.roi_params = dict(roi_params) if roi_params else load_roi_params()
        # roi=True: plain zxing on the full frame, then the slower fallbacks ONLY on crops around
        # bright paper-like patches. Much faster on the many frames that contain no QR.
        self.roi = roi
        self.max_ms = max_ms          # optional time budget per frame
        self._clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        self._fmt = zxingcpp.BarcodeFormat.QRCode
        self._wechat = None
        if "wechat" in self.methods and hasattr(cv2, "wechat_qrcode"):
            files = None
            if wechat_model_dir:
                files = [os.path.join(wechat_model_dir, f) for f in
                         ("detect.prototxt", "detect.caffemodel", "sr.prototxt", "sr.caffemodel")]
                if not all(os.path.exists(f) for f in files):
                    print(f"[decoder] WeChat model files not all found in {wechat_model_dir}; using classic mode")
                    files = None
            self._wechat = cv2.wechat_qrcode.WeChatQRCode(*files) if files else cv2.wechat_qrcode.WeChatQRCode()
        self._opencv = cv2.QRCodeDetector() if "opencv" in self.methods else None

    # ---------------------------------------------------------------- helpers
    def _match_hits(self, crop, x0, y0):
        """Prior match on one crop (colour or grey, original resolution). [] unless confident."""
        if self._matcher is None:
            from reconstruct import PriorMatcher          # imported late: builds/loads the bank once
            c = self.match_cfg
            self._matcher = PriorMatcher(c["template"], c["count"], tuple(c["versions"]), c["eccs"])
        r = self._matcher.match(crop)
        c = self.match_cfg
        if r and r["score"] >= c["min_score"] and r["margin"] >= c["min_margin"]:
            return [Hit(r["text"], np.asarray(r["quad"], np.float32) + np.array([x0, y0], np.float32),
                        "match")]
        return []

    def _zx(self, gray, method, scale=1.0, offset=(0, 0), binarizer=None):
        out = []
        kw = {} if binarizer is None else {"binarizer": binarizer}
        for r in zxingcpp.read_barcodes(gray, formats=self._fmt, **kw):
            if not r.text:
                continue
            p = r.position
            pts = np.array([[p.top_left.x, p.top_left.y], [p.top_right.x, p.top_right.y],
                            [p.bottom_right.x, p.bottom_right.y], [p.bottom_left.x, p.bottom_left.y]],
                           np.float32) / scale + np.array(offset, np.float32)
            out.append(Hit(r.text, pts, method))
        return out

    @staticmethod
    def _candidate_crop(gray):
        """Cheap guess at where a QR might be: the region with the most dense black/white edges."""
        small = cv2.resize(gray, (gray.shape[1] // 4, gray.shape[0] // 4), interpolation=cv2.INTER_AREA)
        edges = cv2.Canny(small, 60, 160)
        dens = cv2.blur(edges.astype(np.float32), (25, 25))
        _, _, _, (mx, my) = cv2.minMaxLoc(dens)
        cx, cy = mx * 4, my * 4
        half = max(gray.shape) // 6
        x0, y0 = max(0, cx - half), max(0, cy - half)
        x1, y1 = min(gray.shape[1], cx + half), min(gray.shape[0], cy + half)
        return x0, y0, gray[y0:y1, x0:x1]

    def paper_rois(self, gray, max_n=3, f=4, params=None):
        """Where could a printed sheet be? Bright compact patches on a quarter-size image (~1 ms).
        Returns [(x0, y0, crop), ...] in full-frame coordinates, biggest first.
        Thresholds come from self.roi_params (fittable: see calibrate_roi_params)."""
        p = params or self.roi_params
        h, w = gray.shape[:2]
        small = cv2.resize(gray, (w // f, h // f), interpolation=cv2.INTER_AREA)
        med, hi = float(np.median(small)), float(np.percentile(small, 99.7))
        # Relative thresholds: works the same on a bright noon frame and a dark dusk frame.
        if hi - med < max(p["contrast_abs"], p["contrast_rel"] * hi):
            return []
        bw = (small > med + p["bright_frac"] * (hi - med)).astype(np.uint8) * 255
        bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        contours, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cands = []
        for c in contours:
            a = cv2.contourArea(c)
            if a < p["area_min"] or a > p["area_frac_max"] * small.size:
                continue
            x, y, bw_, bh_ = cv2.boundingRect(c)
            if max(bw_, bh_) / max(1, min(bw_, bh_)) > p["aspect_max"]:
                continue
            # A QR sheet has dark ink inside its bright outline; a blank sheet or glare doesn't.
            # Check a fuller-resolution patch so tiny modules aren't averaged away.
            patch = gray[y * f:(y + bh_) * f, x * f:(x + bw_) * f]
            if patch.size == 0:
                continue
            patch = cv2.GaussianBlur(patch, (5, 5), 0)          # tame sensor noise in dim light
            p_hi, p_lo = float(np.percentile(patch, 95)), float(np.percentile(patch, 3))
            if p_hi - p_lo < max(p["ink_contrast_abs"], p["ink_contrast_rel"] * p_hi):
                continue
            dark = float((patch < (p_hi + p_lo) / 2).mean())
            if not (p["dark_lo"] < dark < p["dark_hi"]):
                continue
            cands.append((a, x, y, bw_, bh_))
        out = []
        for a, x, y, bw_, bh_ in sorted(cands, reverse=True)[:max_n]:
            m = int(p["margin_frac"] * max(bw_, bh_)) + 3
            x0, y0 = max(0, (x - m) * f), max(0, (y - m) * f)
            x1, y1 = min(w, (x + bw_ + m) * f), min(h, (y + bh_ + m) * f)
            out.append((x0, y0, gray[y0:y1, x0:x1]))
        return out

    def _ladder_on_crop(self, crop, x0, y0):
        """The fallback steps on one small crop (upscaled if the QR is small)."""
        scale = 2.0 if max(crop.shape[:2]) < 400 else 1.0
        g = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC) if scale != 1 else crop
        for m in self.methods:
            if m in ("zxing", "opencv"):
                continue
            hits = []
            if m == "upscale":
                hits = self._zx(g, m, scale, (x0, y0))
            elif m == "ink":
                gb = cv2.GaussianBlur(g, (3, 3), 0)
                ink, mid = np.percentile(gb, 0.5), np.median(gb)
                for k in (0.35, 0.55, 0.75):
                    binimg = np.where(gb > ink + k * (mid - ink), 255, 0).astype(np.uint8)
                    for bz in INK_BINARIZERS:
                        hits = self._zx(binimg, m, scale, (x0, y0), bz)
                        if hits:
                            break
                    if hits:
                        break
            elif m == "clahe":
                hits = self._zx(self._clahe.apply(g), m, scale, (x0, y0))
            elif m == "sharpen":
                b = cv2.GaussianBlur(g, (0, 0), 2.0)
                hits = self._zx(cv2.addWeighted(g, 1.8, b, -0.8, 0), m, scale, (x0, y0))
            elif m == "wechat" and self._wechat is not None:
                texts, pts = self._wechat.detectAndDecode(cv2.cvtColor(g, cv2.COLOR_GRAY2BGR))
                hits = [Hit(t, np.array(p, np.float32).reshape(4, 2) / scale + np.array([x0, y0], np.float32), m)
                        for t, p in zip(texts, pts) if t]
            if hits:
                return hits
        return []

    # ---------------------------------------------------------------- main
    def decode(self, frame):
        gray = to_gray(frame, self.color_mode)
        if self.roi and "opencv" not in self.methods:
            if "zxing" in self.methods:
                hits = self._zx(gray, "zxing")
                if hits:
                    return hits
            rois = self.paper_rois(gray)
            for x0, y0, crop in rois:
                if crop.size:
                    hits = self._ladder_on_crop(crop, x0, y0)
                    if hits:
                        return hits
            if "match" in self.methods and rois:           # last resort, only after everything else failed
                self._match_tick += 1
                if (self._match_tick - 1) % max(1, int(self.match_cfg["match_every"])) == 0:
                    for x0, y0, crop in rois[:int(self.match_cfg["match_rois"])]:
                        if crop.size:
                            hits = self._match_hits(crop, x0, y0)
                            if hits:
                                return hits
            return []
        t0 = time.perf_counter()
        for m in self.methods:
            if self.max_ms and (time.perf_counter() - t0) * 1000 > self.max_ms:
                break
            hits = []
            if m == "zxing":
                hits = self._zx(gray, m)
            elif m == "clahe":
                hits = self._zx(self._clahe.apply(gray), m)
            elif m == "sharpen":
                blur = cv2.GaussianBlur(gray, (0, 0), 2.0)
                hits = self._zx(cv2.addWeighted(gray, 1.8, blur, -0.8, 0), m)
            elif m == "upscale":
                x0, y0, crop = self._candidate_crop(gray)
                if crop.size:
                    up = cv2.resize(crop, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
                    hits = self._zx(up, m, scale=2.0, offset=(x0, y0))
            elif m == "ink":
                # QR printed edge to edge (no white margin): the ground touches the code and the
                # decoder can't find its edges. Ink is darker than grass/dirt, so threshold just
                # above the ink level: ground turns white and the missing margin comes back.
                g = cv2.GaussianBlur(gray, (3, 3), 0)
                ink, mid = np.percentile(g, 0.5), np.median(g)
                for k in (0.35, 0.55, 0.75):
                    T = ink + k * (mid - ink)
                    binimg = np.where(g > T, 255, 0).astype(np.uint8)
                    hits = self._zx(binimg, m)
                    if hits:
                        break
            elif m == "wechat" and self._wechat is not None:
                x0, y0, crop = self._candidate_crop(gray)
                if crop.size:
                    texts, pts = self._wechat.detectAndDecode(cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR))
                    hits = [Hit(t, np.array(p, np.float32).reshape(4, 2) + np.array([x0, y0], np.float32), m)
                            for t, p in zip(texts, pts) if t]
            elif m == "opencv" and self._opencv is not None:
                t, p, _ = self._opencv.detectAndDecode(gray)
                if t and p is not None:
                    hits = [Hit(t, p.reshape(4, 2).astype(np.float32), m)]
            if hits:
                return hits
        return []


# ====================================================================== brute force on a marked box
# The flight decoder has a few milliseconds per frame. When you mark a QR by hand and the
# pipeline missed it, the question worth answering is "was the code physically there?".
# brute_force() throws everything at that one crop with no time limit worth speaking of:
# every colour channel, several upscales, a dozen enhancements, and - the part the flight
# decoder never touches - zxing's other binarizers and its is_pure fast path.
#   reads   -> the frame WAS readable; the fast pipeline can be improved, and `recipe`
#              names exactly which step did it.
#   fails   -> too few pixels or too much blur. No algorithm recovers that; fly lower,
#              shorten the shutter, or print the code bigger.
_BINARIZERS = [("local", zxingcpp.Binarizer.LocalAverage),
               ("global", zxingcpp.Binarizer.GlobalHistogram),
               ("fixed", zxingcpp.Binarizer.FixedThreshold),
               ("boolcast", zxingcpp.Binarizer.BoolCast)]


def _try_read(img, binarizer, pure=False):
    try:
        res = zxingcpp.read_barcodes(img, formats=zxingcpp.BarcodeFormat.QRCode,
                                     binarizer=binarizer, is_pure=pure,
                                     try_rotate=True, try_invert=True, try_downscale=True)
    except Exception:
        return None, None
    for r in res:
        if r.text:
            p = r.position
            pts = np.array([[p.top_left.x, p.top_left.y], [p.top_right.x, p.top_right.y],
                            [p.bottom_right.x, p.bottom_right.y], [p.bottom_left.x, p.bottom_left.y]],
                           np.float32)
            return r.text, pts
    return None, None


def _upright(g):
    """If the sheet is tilted/rotated, warp the biggest dark blob's rectangle upright."""
    try:
        blur = cv2.GaussianBlur(g, (5, 5), 0)
        _, bw = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        cs, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cs:
            return None
        c = max(cs, key=cv2.contourArea)
        if cv2.contourArea(c) < 64:
            return None
        box = cv2.boxPoints(cv2.minAreaRect(c)).astype(np.float32)
        s = int(max(np.linalg.norm(box[0] - box[1]), np.linalg.norm(box[1] - box[2])))
        s = int(np.clip(s, 40, 1200))
        # order the quad: top-left, top-right, bottom-right, bottom-left
        c0 = box.sum(1).argmin()
        box = np.roll(box, -c0, axis=0)
        # 2-D cross product written out: np.cross on 2-vectors was deprecated in numpy 2.0
        # and REMOVED after it, so calling it raises on an up-to-date install.
        (ax, ay), (bx, by) = box[1] - box[0], box[3] - box[0]
        if ax * by - ay * bx < 0:
            box = box[[0, 3, 2, 1]]
        dst = np.array([[0, 0], [s, 0], [s, s], [0, s]], np.float32)
        return cv2.warpPerspective(g, cv2.getPerspectiveTransform(box, dst), (s, s))
    except Exception:
        # best-effort deskew: any failure just means "no upright variant for this crop"
        return None


def _enhancements(g):
    """(name, image, is_binary) candidates for one grey crop."""
    clahe3 = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    clahe6 = cv2.createCLAHE(clipLimit=6.0, tileGridSize=(4, 4))
    gb = cv2.GaussianBlur(g, (3, 3), 0)
    out = [("raw", g, False), ("blur3", gb, False), ("clahe3", clahe3.apply(g), False),
           ("clahe6", clahe6.apply(g), False)]
    for s, a in ((1.0, 1.6), (2.0, 1.8), (3.0, 2.2)):
        b = cv2.GaussianBlur(g, (0, 0), s)
        out.append((f"unsharp{s}", cv2.addWeighted(g, a, b, 1 - a, 0), False))
    _, otsu = cv2.threshold(gb, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    out.append(("otsu", otsu, True))
    for bs in (31, 61, 101):
        if min(g.shape[:2]) > bs:
            out.append((f"adaptive{bs}", cv2.adaptiveThreshold(gb, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                                               cv2.THRESH_BINARY, bs, 5), True))
    ink, mid = float(np.percentile(gb, 0.5)), float(np.median(gb))
    for k in (0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85):
        out.append((f"ink{k}", np.where(gb > ink + k * (mid - ink), 255, 0).astype(np.uint8), True))
    bil = cv2.bilateralFilter(g, 7, 60, 60)
    _, bo = cv2.threshold(bil, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    out.append(("bilateral+otsu", bo, True))
    k2 = np.ones((2, 2), np.uint8)
    out.append(("otsu+open", cv2.morphologyEx(otsu, cv2.MORPH_OPEN, k2), True))
    out.append(("otsu+close", cv2.morphologyEx(otsu, cv2.MORPH_CLOSE, k2), True))
    return out


def box_quality(frame, box, color_mode="luma"):
    """What the marked box actually contains: size, sharpness, contrast. Tells you WHY it failed."""
    g = to_gray(frame, color_mode)
    h, w = g.shape[:2]
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    x0, y0 = max(0, min(x0, w - 2)), max(0, min(y0, h - 2))
    x1, y1 = max(x0 + 2, min(x1, w)), max(y0 + 2, min(y1, h))
    patch = g[y0:y1, x0:x1]
    p_hi, p_lo = float(np.percentile(patch, 95)), float(np.percentile(patch, 3))
    side = min(x1 - x0, y1 - y0)
    return dict(w=x1 - x0, h=y1 - y0, side=side,
                px_per_module=side / 21.0,          # version-1 QR (a 2-digit code) is 21 modules
                contrast=p_hi - p_lo, mean=float(patch.mean()),
                sharpness=float(cv2.Laplacian(patch, cv2.CV_64F).var()),
                dark_fraction=float((patch < (p_hi + p_lo) / 2).mean()))


def brute_force(frame, box, color_modes=("luma", "green", "red", "blue", "luma_rgb"),
                pattern=None, max_seconds=6.0, margin=0.25, progress=None):
    """
    Everything we have, on one marked crop. Returns a report dict:
      text, recipe, tried, elapsed_ms, attempts (names tried), crop (image shown in the app),
      quality (box_quality), corners (in full-frame coords) when it read.
    """
    rx = re.compile(pattern) if pattern else None
    h, w = frame.shape[:2]
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    mx, my = int(margin * (x1 - x0)), int(margin * (y1 - y0))
    cx0, cy0 = max(0, x0 - mx), max(0, y0 - my)
    cx1, cy1 = min(w, x1 + mx), min(h, y1 + my)
    crop = frame[cy0:cy1, cx0:cx1]
    rep = dict(text=None, recipe=None, tried=0, attempts=[], crop=crop, corners=None,
               quality=box_quality(frame, box, "luma"), timed_out=False)
    if crop.size == 0:
        return rep
    t0 = time.perf_counter()
    side = max(1, min(crop.shape[0], crop.shape[1]))
    scales = sorted({round(max(1.0, min(6.0, t / side)), 2) for t in (240, 420, 760)} | {1.0})
    for cm in color_modes:
        g0 = to_gray(crop, cm)
        for sc in scales:
            g = g0 if sc == 1.0 else cv2.resize(g0, None, fx=sc, fy=sc, interpolation=cv2.INTER_CUBIC)
            bases = [("", g)]
            up = _upright(g)
            if up is not None:
                bases.append(("deskew+", up))
            for bname, bimg in bases:
                for ename, eimg, is_bin in _enhancements(bimg):
                    for binname, binz in _BINARIZERS:
                        if is_bin and binname == "local":
                            continue          # pointless on an already-binary image
                        for pure in ((False, True) if is_bin else (False,)):
                            if time.perf_counter() - t0 > max_seconds:
                                rep.update(timed_out=True,
                                           elapsed_ms=(time.perf_counter() - t0) * 1000)
                                return rep
                            recipe = f"{cm} x{sc} {bname}{ename} {binname}{'/pure' if pure else ''}"
                            rep["tried"] += 1
                            txt, pts = _try_read(eimg, binz, pure)
                            if txt and (not rx or rx.match(txt.strip())):
                                rep["text"] = txt.strip()
                                rep["recipe"] = recipe
                                rep["crop"] = eimg
                                if pts is not None and not bname:
                                    rep["corners"] = pts / sc + np.array([cx0, cy0], np.float32)
                                rep["elapsed_ms"] = (time.perf_counter() - t0) * 1000
                                return rep
                            if rep["tried"] % 40 == 0:
                                rep["attempts"].append(recipe)
                                if progress:
                                    progress(rep["tried"], 0)
    rep["elapsed_ms"] = (time.perf_counter() - t0) * 1000
    return rep


# ====================================================================== fitting the ROI gate
# The one thing in this pipeline that can genuinely be LEARNED from boxes you draw.
# paper_rois() decides where the slow steps may look; if it never proposes the real sheet,
# the fallbacks never get a chance. Marked boxes are positive examples, so its thresholds
# can be fitted: maximise "the gate proposed a box over the real QR" while keeping the
# number of junk proposals (which cost decode time) low.
_GRID = dict(
    bright_frac=[0.3, 0.4, 0.5, 0.6, 0.7, 0.8],
    contrast_abs=[2.0, 4.0, 6.0, 10.0],
    contrast_rel=[0.04, 0.08, 0.15, 0.22],
    ink_contrast_abs=[3.0, 5.0, 8.0, 12.0],
    ink_contrast_rel=[0.1, 0.18, 0.3, 0.42],
    dark_lo=[0.02, 0.05, 0.10, 0.15],
    dark_hi=[0.70, 0.80, 0.90, 0.97],
    aspect_max=[3.0, 4.0, 6.0, 9.0],
    area_min=[4.0, 8.0, 12.0, 25.0],
    area_frac_max=[0.15, 0.25, 0.40, 0.60],
    margin_frac=[0.2, 0.35, 0.5],
)


def _covers(rois, box, gray_shape):
    """Did any proposed ROI contain the centre of the marked box?"""
    cx, cy = (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0
    for x0, y0, crop in rois:
        if crop.size and x0 <= cx < x0 + crop.shape[1] and y0 <= cy < y0 + crop.shape[0]:
            return True
    return False


def _score(dec, params, pos, neg, junk_cost=0.04):
    hits = sum(1 for g, b in pos if _covers(dec.paper_rois(g, params=params), b, g.shape))
    junk = 0
    for g in neg:
        junk += len(dec.paper_rois(g, params=params))
    hit_rate = hits / max(1, len(pos))
    junk_rate = junk / max(1, len(neg))
    return hit_rate - junk_cost * junk_rate, hit_rate, junk_rate


def calibrate_roi_params(pos, neg, start=None, rounds=2, progress=None, stop=None):
    """
    pos: [(gray, (x0,y0,x1,y1)), ...] frames where you marked the QR
    neg: [gray, ...] frames with no QR (junk proposals there cost decode time)
    Coordinate descent over _GRID. Returns (best_params, report dict).
    """
    dec = QRDecoder(methods=("zxing",))
    params = dict(start or ROI_DEFAULTS)
    base, base_hit, base_junk = _score(dec, params, pos, neg)
    best, best_hit, best_junk = base, base_hit, base_junk
    total = rounds * sum(len(v) for v in _GRID.values())
    done = 0
    for _ in range(rounds):
        for key, values in _GRID.items():
            cur = params[key]
            for v in values:
                done += 1
                if progress:
                    progress(done, total)
                if stop and stop():
                    break
                if v == cur:
                    continue
                trial = dict(params, **{key: v})
                s, hr, jr = _score(dec, trial, pos, neg)
                if s > best + 1e-9:
                    best, best_hit, best_junk = s, hr, jr
                    params[key] = v
                    cur = v
    return params, dict(before_score=base, before_hit=base_hit, before_junk=base_junk,
                        after_score=best, after_hit=best_hit, after_junk=best_junk,
                        n_pos=len(pos), n_neg=len(neg),
                        changed={k: (ROI_DEFAULTS[k], params[k]) for k in ROI_DEFAULTS
                                 if abs(params[k] - (start or ROI_DEFAULTS)[k]) > 1e-9})


class CodeConsensus:
    """Only accept a code once it has been read in `needed` of the last `window` frames."""

    def __init__(self, pattern=r"^\d{2}$", needed=3, window=10):
        self.rx = re.compile(pattern) if pattern else None
        self.needed = needed
        self.recent = deque(maxlen=window)
        self.accepted = None

    def feed(self, hits):
        valid = [h.text.strip() for h in hits if not self.rx or self.rx.match(h.text.strip())]
        self.recent.append(valid[0] if valid else None)
        counts = Counter(c for c in self.recent if c)
        if counts:
            code, n = counts.most_common(1)[0]
            if n >= self.needed:
                self.accepted = code
                return code
        return None
