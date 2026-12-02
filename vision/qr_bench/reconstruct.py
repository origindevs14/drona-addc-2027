"""
reconstruct.py - read a blurred or foggy QR by matching it against every code it could be.

A normal decoder reads blind: it has to recover each module from the pixels alone, and once
blur smears neighbouring modules together it simply fails. But our code is a 2-digit number,
so there are only 100 possible QR codes. This script knows all 100. It

  1. finds the dark square in the picture and warps it upright,
  2. averages the pixels inside each module to get a soft 21x21 grid of grey values,
  3. compares that grid against every candidate code, each one blurred by several amounts so
     the comparison allows for the blur in the image (the "reconstruct up to the point where
     it can be decoded" idea: it keeps whichever candidate explains the blurry grid best),
  4. accepts the winner only if it beats the runner-up by a clear margin.

Because it uses prior knowledge, it can work on images too soft for any blind decoder. The
price is that it can only ever answer with one of the codes it was told about, so a wrong
answer is possible, which is why the margin test and the 3-frame consensus matter. Measure
the wrong-answer rate (benchmark below) before trusting it in flight.

    python reconstruct.py crop.png --out report.png
    python reconstruct.py footage.mp4 --frame 42 --box 0.40,0.35,0.60,0.62 --out report.png

--box is x0,y0,x1,y1 as fractions of the frame (what the app's Mark QR stores), or pixels if
any value is above 1. Leave it out if the image is already a crop around the code.

If the real code is not the format assumed here, the bank will not contain it and nothing
will match. Check with --template / --versions / --eccs, and see "What it assumes" in the
README.
"""
import argparse
import hashlib
import os
import sys
import time

import cv2
import numpy as np
import qrcode
from qrcode import constants, util

from decoder import to_gray, COLOR_MODES

_ECC = {"L": constants.ERROR_CORRECT_L, "M": constants.ERROR_CORRECT_M,
        "Q": constants.ERROR_CORRECT_Q, "H": constants.ERROR_CORRECT_H}
CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bank_cache")

DEFAULT_SIGMAS = (0.0, 0.3, 0.55, 0.8, 1.1)       # blur, in MODULES (1.0 = one module wide)
PX = 8                                            # canvas pixels per module while sampling


# ------------------------------------------------------------------ candidate codes
def _modules(text, version, ecc, mask, mode):
    q = qrcode.QRCode(version=version, error_correction=_ECC[ecc], box_size=1, border=0,
                      mask_pattern=mask)
    if mode == "byte":
        q.add_data(util.QRData(text, mode=util.MODE_8BIT_BYTE))
    else:
        q.add_data(text)
    q.make(fit=False)
    return np.array(q.get_matrix(), dtype=bool)


def _zrows(a):
    a = a - a.mean(1, keepdims=True)
    n = np.linalg.norm(a, axis=1, keepdims=True)
    return a / np.maximum(n, 1e-6)


class Bank:
    """Every candidate code for one QR version, pre-blurred and normalised for correlation."""

    def __init__(self, template, count, version, eccs, masks, modes, sigmas, progress=None):
        self.version, self.N = version, 17 + 4 * version
        self.sigmas = tuple(sigmas)
        key = f"{template}|{count}|{version}|{eccs}|{tuple(masks)}|{tuple(modes)}|{self.sigmas}"
        path = os.path.join(CACHE_DIR, "bank_" + hashlib.md5(key.encode()).hexdigest()[:12] + ".npz")
        if os.path.exists(path):
            try:
                d = np.load(path, allow_pickle=True)
                self.bits, self.meta = d["bits"], [tuple(m) for m in d["meta"].tolist()]
                self.mat, self.starts = d["mat"], d["starts"]
                self.texts = list(d["texts"])
                self._structure()
                return
            except Exception:
                pass                                  # corrupt cache: rebuild below
        bits, meta = [], []
        for p in range(count):
            text = template.format(p)
            seen = set()
            for ecc in eccs:
                for mask in masks:
                    for mode in modes:
                        try:
                            b = _modules(text, version, ecc, mask, mode)
                        except Exception:
                            continue
                        if b.shape != (self.N, self.N) or b.tobytes() in seen:
                            continue
                        seen.add(b.tobytes())
                        bits.append(b)
                        meta.append((p, text, ecc, mask, mode))
            if progress:
                progress(p + 1, count)
        self.bits = np.stack(bits)
        self.meta = meta
        bright = (~self.bits).astype(np.float32)
        S = len(self.sigmas)
        mat = np.empty((len(bits) * S, self.N * self.N), np.float32)
        for si, s in enumerate(self.sigmas):
            for i in range(len(bits)):
                g = bright[i]
                if s > 0:
                    g = cv2.GaussianBlur(g, (0, 0), s, borderType=cv2.BORDER_REPLICATE)
                mat[i * S + si] = g.ravel()
        self.mat = _zrows(mat)
        # first row of each payload's block, for the per-payload max
        first = {}
        for i, m in enumerate(meta):
            first.setdefault(m[0], i * S)
        self.starts = np.array([first[p] for p in sorted(first)], np.int64)
        self.texts = [template.format(p) for p in sorted(first)]
        try:
            os.makedirs(CACHE_DIR, exist_ok=True)
            np.savez(path, bits=self.bits, meta=np.array(meta, dtype=object), mat=self.mat,
                     starts=self.starts, texts=np.array(self.texts, dtype=object))
        except Exception:
            pass                                      # cache is only a speed-up
        self._structure()

    def _structure(self):
        """
        What every candidate has in common: the three corner squares, the timing lines and the
        dark module. Those say WHERE the code is and which way up it is, whatever the payload,
        so they pick the alignment cheaply before the payload comparison starts.
        """
        bright = (~self.bits).astype(np.float32)
        agree = (self.bits == self.bits[0]).all(0)
        mean = bright.mean(0)
        self.common = np.flatnonzero(agree.ravel())
        self.struct = []
        for s in self.sigmas:
            m = cv2.GaussianBlur(mean, (0, 0), s, borderType=cv2.BORDER_REPLICATE) if s > 0 else mean
            self.struct.append(m.ravel()[self.common])
        self.struct = _zrows(np.asarray(self.struct, np.float32))
        # coarse pass: one blur level for every candidate (a small, contiguous matrix)
        S = len(self.sigmas)
        V = len(self.bits)
        self.S = S
        self.mid_si = int(np.argmin([abs(x - 0.55) for x in self.sigmas]))
        self.mid = np.ascontiguousarray(self.mat.reshape(V, S, -1)[:, self.mid_si, :])
        self.vstarts = (self.starts // S).astype(np.int64)
        self.vends = np.append(self.vstarts[1:], V)


# ------------------------------------------------------------------ finding the code
def _order_quad(pts):
    """Clockwise on screen, so warping never mirrors the code (rotation is handled later)."""
    pts = np.asarray(pts, np.float32).reshape(4, 2)
    x, y = pts[:, 0], pts[:, 1]
    area = float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
    return pts if area > 0 else pts[::-1].copy()


def _blob_quad(gray, k):
    """Dark-ink blob -> its minimum-area rectangle. k sets how dark counts as ink."""
    g = cv2.GaussianBlur(gray, (5, 5), 0)
    ink, mid = float(np.percentile(g, 0.5)), float(np.median(g))
    if mid - ink < 6:
        return None
    bw = (g < ink + k * (mid - ink)).astype(np.uint8) * 255
    kk = max(3, int(0.05 * min(g.shape[:2]))) | 1
    bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, np.ones((kk, kk), np.uint8))
    cs, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cs:
        return None
    c = max(cs, key=cv2.contourArea)
    if cv2.contourArea(c) < 150:
        return None
    return _order_quad(cv2.boxPoints(cv2.minAreaRect(c)))


def _paper_quads(gray, layouts=("a3_full", "a3_quiet")):
    """
    Find the bright paper sheet and derive where the QR square sits on it. Paper is far easier
    to find than blurred ink on grass, and we know the sheet: A3, QR centred. The square is the
    sheet's short side wide for an edge-to-edge print, or 21/29 of that when the QR keeps its
    white margin. Returns a list of 4x2 quads (several threshold / layout guesses).
    """
    g = cv2.GaussianBlur(gray, (5, 5), 0)
    lo, hi = float(np.percentile(g, 1)), float(np.percentile(g, 99))
    if hi - lo < 20:
        return []
    kk = max(3, int(0.03 * min(g.shape[:2]))) | 1
    out = []
    for t in (0.6, 0.75):
        bw = (g > lo + t * (hi - lo)).astype(np.uint8) * 255
        bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, np.ones((kk, kk), np.uint8))
        cs, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cs:
            continue
        c = max(cs, key=cv2.contourArea)
        a = cv2.contourArea(c)
        if a < 300 or a > 0.92 * g.shape[0] * g.shape[1]:
            continue
        (cx, cy), (w, h), ang = cv2.minAreaRect(c)
        short = min(w, h)
        for lay in layouts:
            side = short * (1.0 if lay == "a3_full" else 21.0 / 29.0)
            out.append(_order_quad(cv2.boxPoints(((cx, cy), (side, side), ang))))
    return out


def _warp(g32, quad, N, scale):
    """Warp the quad to a square canvas with a one-module margin all round."""
    S = (N + 2) * PX
    c = quad.mean(0)
    q = (c + (quad - c) * (scale * (N + 2) / N)).astype(np.float32)
    side = float(np.mean([np.linalg.norm(q[i] - q[(i + 1) % 4]) for i in range(4)]))
    src = g32
    if side > 1.5 * S:                                # shrinking a lot: smooth first, avoid aliasing
        src = cv2.GaussianBlur(g32, (0, 0), 0.45 * side / S)
    dst = np.array([[0, 0], [S, 0], [S, S], [0, S]], np.float32)
    return cv2.warpPerspective(src, cv2.getPerspectiveTransform(q, dst), (S, S),
                               flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _module_means(canvas, N, dx, dy):
    r = canvas[PX + dy: PX + dy + N * PX, PX + dx: PX + dx + N * PX]
    lo, hi = PX // 4, PX - PX // 4                    # central half of each module: least bleed
    return r.reshape(N, PX, N, PX)[:, lo:hi, :, lo:hi].mean((1, 3))


# ------------------------------------------------------------------ the matcher
class PriorMatcher:
    def __init__(self, template="{:02d}", count=100, versions=(1,), eccs="LMQH", masks=range(8),
                 modes=("numeric", "byte"), sigmas=DEFAULT_SIGMAS, progress=None):
        self.template = template
        self.banks = [Bank(template, count, v, eccs, tuple(masks), tuple(modes), sigmas, progress)
                      for v in versions]

    def match(self, gray, layouts=("a3_full", "a3_quiet"), keep=6, shortlist=10):
        """
        Best candidate for a grey image that contains the code (a crop is fine).
        Stage 1 tries many alignments (position, scale, rotation) and ranks them by how well the
        shared structure fits. Stage 2 compares payloads on only the best `keep` alignments.
        """
        if gray.ndim == 3:
            gray = to_gray(gray)
        g32 = gray.astype(np.float32)
        tol = 0.03 * max(gray.shape[:2])
        quads = []
        for q in _paper_quads(gray, layouts) + [x for x in (_blob_quad(gray, k) for k in (0.3, 0.45, 0.6))
                                                if x is not None]:
            if all(np.abs(q - o).max() > tol for o in quads):
                quads.append(q)
        if not quads:
            return None
        best = None
        for bank in self.banks:
            N = bank.N
            grids, tags, canvases = [], [], []
            for qi, q in enumerate(quads):
                for s in (0.94, 1.0, 1.06):
                    cv = _warp(g32, q, N, s)
                    canvases.append((qi, s, cv))
                    ci = len(canvases) - 1
                    for dx, dy in ((0, 0), (-3, 0), (3, 0), (0, -3), (0, 3)):
                        m = _module_means(cv, N, dx, dy)
                        for rot in range(4):
                            grids.append(np.rot90(m, rot).ravel())
                            tags.append((ci, dx, dy, rot))
            G = np.asarray(grids, np.float32)
            # stage 1: which alignment? (structure only, same for every payload)
            st = _zrows(G[:, bank.common]) @ bank.struct.T          # hypotheses x sigmas
            top = np.argsort(-st.max(1))[:keep]
            # stage 2: which payload? Coarse pass over all payloads at one blur level (cheap:
            # a small matrix), then the full variants x blur levels for the leading few only.
            obs = _zrows(G[top])
            per1 = np.maximum.reduceat(obs @ bank.mid.T, bank.vstarts, axis=1).max(0)
            short = np.argsort(-per1)[:shortlist]
            gather = np.concatenate([np.arange(bank.vstarts[p] * bank.S, bank.vends[p] * bank.S)
                                     for p in short])
            sizes = np.array([(bank.vends[p] - bank.vstarts[p]) * bank.S for p in short])
            offs = np.concatenate([[0], np.cumsum(sizes)[:-1]])
            sc = obs @ bank.mat[gather].T
            per = np.maximum.reduceat(sc, offs, axis=1)              # hypotheses x shortlist
            hyp_best = per.max(0)
            order = np.argsort(-hyp_best)
            k1 = int(order[0])
            k2 = int(order[1]) if len(order) > 1 else k1
            p1, p2 = int(short[k1]), int(short[k2])
            h = int(per[:, k1].argmax())
            row = int(gather[offs[k1] + int(sc[h, offs[k1]: offs[k1] + sizes[k1]].argmax())])
            S = bank.S
            vi, si = row // S, row % S
            hyp_best = {p1: hyp_best[k1], p2: hyp_best[k2]}
            hh = int(top[h])
            res = dict(text=bank.texts[p1], score=float(hyp_best[p1]),
                       runner_up=bank.texts[p2], runner_score=float(hyp_best[p2]),
                       margin=float(hyp_best[p1] - hyp_best[p2]), version=bank.version,
                       ecc=bank.meta[vi][2], mask=bank.meta[vi][3], mode=bank.meta[vi][4],
                       sigma=bank.sigmas[si], bits=bank.bits[vi], tag=tags[hh],
                       structure=float(st[hh].max()),
                       grid=G[hh].reshape(N, N),
                       canvas=canvases[tags[hh][0]][2],
                       quad=quads[canvases[tags[hh][0]][0]], N=N)
            if best is None or res["score"] > best["score"]:
                best = res
        return best

    def read(self, gray, min_score=0.6, min_margin=0.1):
        """match() plus the acceptance test. Returns the result dict, or None if not confident."""
        r = self.match(gray)
        if r and r["score"] >= min_score and r["margin"] >= min_margin:
            return r
        return None


# ------------------------------------------------------------------ show your working
def _to_u8(a):
    a = np.asarray(a, np.float32)
    lo, hi = float(a.min()), float(a.max())
    return np.clip((a - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)


def render_report(res, size=252):
    """Four panels: what the camera saw, the blurred best candidate, the clean code, the residual."""
    N = res["N"]
    ci, dx, dy, rot = res["tag"]
    region = res["canvas"][PX + dy: PX + dy + N * PX, PX + dx: PX + dx + N * PX]
    seen = np.rot90(region, rot)
    bright = (~res["bits"]).astype(np.float32)
    blurred = cv2.GaussianBlur(bright, (0, 0), res["sigma"], borderType=cv2.BORDER_REPLICATE) \
        if res["sigma"] > 0 else bright
    obs_grid = res["grid"]
    z = lambda a: (a - a.mean()) / max(float(a.std()), 1e-6)
    resid = np.abs(z(obs_grid) - z(blurred))

    def panel(img, title, interp):
        im = cv2.resize(_to_u8(img), (size, size), interpolation=interp)
        im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
        cv2.rectangle(im, (0, 0), (size, 20), (30, 30, 30), -1)
        cv2.putText(im, title, (5, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        return im

    panels = [panel(seen, "what the camera saw", cv2.INTER_AREA),
              panel(blurred, f"best match, blur {res['sigma']:.2f} module", cv2.INTER_NEAREST),
              panel(bright, f"clean code '{res['text']}'", cv2.INTER_NEAREST),
              panel(resid, "disagreement (bright = bad)", cv2.INTER_NEAREST)]
    bar = np.full((34, size * 4, 3), 245, np.uint8)
    txt = (f"read '{res['text']}'  score {res['score']:.2f}  margin {res['margin']:.2f} "
           f"(runner-up '{res['runner_up']}' {res['runner_score']:.2f})  "
           f"v{res['version']} ecc {res['ecc']} mask {res['mask']} {res['mode']}")
    cv2.putText(bar, txt, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (20, 20, 20), 1)
    return np.vstack([bar, np.hstack(panels)])


# ------------------------------------------------------------------ command line
def _load(args):
    src = args.source
    if src.lower().endswith((".mp4", ".avi", ".mov", ".mkv")):
        cap = cv2.VideoCapture(src)
        cap.set(cv2.CAP_PROP_POS_FRAMES, args.frame)
        ok, img = cap.read()
        cap.release()
        if not ok:
            raise SystemExit(f"Can't read frame {args.frame} of {src}")
    else:
        img = cv2.imread(src)
        if img is None:
            raise SystemExit(f"Can't read image {src}")
    if args.box:
        v = [float(t) for t in args.box.split(",")]
        h, w = img.shape[:2]
        if max(v) <= 1.0:
            v = [v[0] * w, v[1] * h, v[2] * w, v[3] * h]
        mx, my = 0.25 * (v[2] - v[0]), 0.25 * (v[3] - v[1])
        x0, y0 = int(max(0, v[0] - mx)), int(max(0, v[1] - my))
        x1, y1 = int(min(w, v[2] + mx)), int(min(h, v[3] + my))
        img = img[y0:y1, x0:x1]
    return img


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", help="image, or video with --frame")
    ap.add_argument("--frame", type=int, default=0)
    ap.add_argument("--box", help="x0,y0,x1,y1 round the code (fractions or pixels)")
    ap.add_argument("--out", help="write the four-panel report image here")
    ap.add_argument("--colour", "--color", dest="colour", default="luma", choices=list(COLOR_MODES))
    ap.add_argument("--template", default="{:02d}", help="payload format, {} is the number")
    ap.add_argument("--count", type=int, default=100, help="how many payloads (100 = 00..99)")
    ap.add_argument("--versions", default="1", help="QR versions to try, e.g. 1 or 1,2,3")
    ap.add_argument("--eccs", default="LMQH")
    a = ap.parse_args()
    t0 = time.time()
    pm = PriorMatcher(a.template, a.count, tuple(int(v) for v in a.versions.split(",")), a.eccs,
                      progress=lambda i, n: print(f"  building candidates {i}/{n}", end="\r"))
    print(f"\ncandidate bank ready in {time.time() - t0:.1f} s")
    gray = to_gray(_load(a), a.colour)
    t1 = time.time()
    r = pm.match(gray)
    if r is None:
        raise SystemExit("No dark square found in the image: nothing to match.")
    print(f"matched in {(time.time() - t1) * 1000:.0f} ms")
    print(f"best    '{r['text']}'  score {r['score']:.3f}   (v{r['version']} ecc {r['ecc']} "
          f"mask {r['mask']} {r['mode']}, blur {r['sigma']:.2f} module)")
    print(f"second  '{r['runner_up']}'  score {r['runner_score']:.3f}   margin {r['margin']:.3f}")
    confident = r["score"] >= 0.6 and r["margin"] >= 0.1
    print("verdict:", "CONFIDENT" if confident else "NOT CONFIDENT: treat as a guess, don't trust it")
    if a.out:
        cv2.imwrite(a.out, render_report(r))
        print("report image:", a.out)


if __name__ == "__main__":
    main()
