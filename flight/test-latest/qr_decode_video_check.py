#!/usr/bin/env python3
"""
qr_decode_video_check.py  (was custom_test15_videocheck.py)
Mock QR checkup for addc_mission_qr_search_decode_rtl.py, three modes.
All of them use the REAL decoder code from the mission file (best_candidate, retry_decode, QRState voting),
so a pass/fail here is a pass/fail of the code that flies.

1) PREDICT - no video, no camera, no drone.  Renders what the camera WILL see at your flight geometry
   (px/module + motion blur from altitude, QR size, speed, exposure) and reports the decode rate per speed.
     python3 qr_decode_video_check.py --predict
     python3 qr_decode_video_check.py --predict --alt 3 --qr-size 270 --exposure-ms 5 --speeds 0.5,1,1.5

2) MAKE + PLAY - builds a screen-mock video scaled so that a QR on your laptop, seen from a set distance,
   has the SAME px/module and the SAME motion blur as the real flight, then plays it fullscreen for the Pi camera.
     python3 qr_decode_video_check.py --make-test mock.mp4 --screen-diag 15.6 --screen-res 1920x1080 --view-dist 1.0
     python3 qr_decode_video_check.py --play mock.mp4          # on the laptop; aim the Pi at it, Pi runs --camera-test

3) ANALYSE - feeds an existing recording (yesterday's feed, a screen capture, a phone video) to the decoder.
     python3 qr_decode_video_check.py clip.mp4                 # sweeps NO_FRAMES 1..4
     python3 qr_decode_video_check.py clip.mp4 --max-fps 15    # emulate the Pi's slower decode rate
     python3 qr_decode_video_check.py clip.mp4 --width 1456    # rescale to the flight decode width
     python3 qr_decode_video_check.py clip.mp4 --annotate      # writes clip_annotated.mp4 (green box = decoded)

FIXED in this version (test-latest)
  * The synthetic QR was DISTORTED: "42" is a 21-module code, but it was squashed onto the mission's 29-module
    grid with nearest-neighbour resizing, which duplicates rows/columns unevenly.  Near the decode limit that
    made --predict erratic (measured: 0 % at 3.5 px/module but 100 % at 3 and 4) and sometimes too optimistic
    (83 % vs a real code's 42 % at 3 px/module + 4 px blur).  The test code is now a real QR with exactly
    --modules modules (default = the mission's QR_MODULES = 29), drawn module by module.
  * QR rendering works on zxing-cpp 1.x, 2.x and 3.x.
  * Analysing a video in which no frame could be read no longer crashes the report.

Honest limits
  * ANALYSE on a low-res or re-encoded clip UNDERSTATES the real decoder (the v14 browser stream was a
    728x544 q50 JPEG; the flight decodes 1456x1088 raw).  It cannot tell you anything about real sensor blur.
  * A screen is a worse target than paper: moire, glare, refresh banding, lost contrast.  Pass = good sign,
    fail = inconclusive.  Use matte/max brightness, and keep the camera square to the screen.
  * A video on a 60 Hz screen shows DISCRETE frames, so the camera's own exposure sees a still image and
    adds no motion blur.  --make-test therefore BAKES the flight's motion blur into each frame; set the
    Pi's exposure short (EXPOSURE_US = 2000) for this test so it does not add a second helping.
  * None of this tests flight dynamics, vibration, props in frame, or the real lens.  The representative
    test is still a printed QR walked past the real camera (--camera-test on the Pi).
"""
import argparse
import csv
import math
import os
import sys
import time

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cv2
import numpy as np
import addc_mission_qr_search_decode_rtl as M


def to_gray(frame):
    return frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


def analyse(path, width, max_fps, annotate):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        sys.exit(f"cannot open {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    w0, h0 = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"video: {w0}x{h0}  {fps:.1f} fps  {total} frames  ({total / fps:.1f} s)")
    if width and width != w0:
        print(f"frames will be rescaled to width {width} (flight decodes {M.DECODE_SIZE[0]} wide)")
    if w0 < 1000 and not width:
        print("NOTE: video is narrower than the flight decode size, so px/module here is LOWER than in flight "
              "(use --width 1456 to upscale, but that cannot add detail that was never captured).")
    step = max(1, int(round(fps / max_fps))) if max_fps else 1
    out, rows, i = None, [], -1
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        i += 1
        if i % step:
            continue
        t = i / fps
        y = to_gray(fr)
        if width and y.shape[1] != width:
            y = cv2.resize(y, (width, int(y.shape[0] * width / y.shape[1])), interpolation=cv2.INTER_AREA
                           if width < y.shape[1] else cv2.INTER_CUBIC)
        t0 = time.time()
        cand = M.best_candidate(y)
        retried = False
        if cand and not cand["decoded"]:
            txt = M.retry_decode(y, cand)
            if txt:
                cand["decoded"], cand["text"], retried = True, txt, True
        ms = (time.time() - t0) * 1000
        rows.append({"frame": i, "t": round(t, 3), "located": int(bool(cand)),
                     "decoded": int(bool(cand and cand["decoded"])), "retry_saved": int(retried),
                     "text": cand["text"] if cand and cand["decoded"] else "",
                     "ppm": round(cand["ppm"], 2) if cand else "", "side_px": round(cand["side"], 1) if cand else "",
                     "decode_ms": round(ms, 1), "cand": cand})
        if annotate:
            vis = cv2.cvtColor(y, cv2.COLOR_GRAY2BGR)
            if cand:
                col = (0, 255, 0) if cand["decoded"] else (0, 165, 255)
                cv2.polylines(vis, [cand["quad"].astype(np.int32)], True, col, 3)
                cv2.putText(vis, f"{'DEC' if cand['decoded'] else 'cand'} {cand['ppm']:.1f}ppm", (10, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.1, col, 3)
            if out is None:
                base = os.path.splitext(path)[0] + "_annotated.mp4"
                out = cv2.VideoWriter(base, cv2.VideoWriter_fourcc(*"mp4v"), fps / step, (vis.shape[1], vis.shape[0]))
            out.write(vis)
        if len(rows) % 50 == 0:
            print(f"  ...{len(rows)} frames analysed", end="\r")
    if out:
        out.release()
    return rows, fps / step


def vote(rows, n):
    """Replay the real QRState voting with NO_FRAMES = n; return video time of first READ (or None)."""
    old_n, old_log = M.NO_FRAMES, M._log
    M.NO_FRAMES, M._log = n, (lambda *a, **k: None)
    try:
        st = M.QRState()
        for r in rows:
            st.update(r["t"], r["cand"])
            if st.confirmed:
                return r["t"], st.confirmed
    finally:
        M.NO_FRAMES, M._log = old_n, old_log
    return None, None


def report(rows, eff_fps, path):
    n = len(rows)
    if n == 0:
        print(f"\n=== {os.path.basename(path)}: no frames could be read from this video ===")
        return
    loc = [r for r in rows if r["located"]]
    dec = [r for r in rows if r["decoded"]]
    print(f"\n=== {os.path.basename(path)}: {n} frames analysed at ~{eff_fps:.1f} fps ===")
    print(f"QR located in   {len(loc):4d} frames ({100 * len(loc) / max(n, 1):.0f}%)")
    print(f"QR decoded in   {len(dec):4d} frames ({100 * len(dec) / max(n, 1):.0f}%)   "
          f"(retry/upscale rescued {sum(r['retry_saved'] for r in rows)})")
    if loc:
        print(f"located but NOT decoded: {len(loc) - len(dec)} frames  <- these are the 'camera sees it, decoder can't' cases")
        ppm = [r["ppm"] for r in dec]
        ppm_bad = [r["ppm"] for r in loc if not r["decoded"]]
        if ppm:
            print(f"px/module when decoded: min {min(ppm):.1f}  median {float(np.median(ppm)):.1f}  max {max(ppm):.1f}")
        if ppm_bad:
            print(f"px/module when FAILED : min {min(ppm_bad):.1f}  median {float(np.median(ppm_bad)):.1f}  max {max(ppm_bad):.1f}")
        texts = sorted({r["text"] for r in dec})
        print(f"distinct texts decoded: {texts}  (more than one = misread or several codes in view)")
    dms = [r["decode_ms"] for r in rows]
    print(f"decode time per frame on THIS machine: median {np.median(dms):.0f} ms, p95 {np.percentile(dms, 95):.0f} ms "
          f"(Pi 5 is typically 2-4x slower than a laptop)")
    if loc:
        span = loc[-1]["t"] - loc[0]["t"]
        print(f"QR visible (located) for {span:.2f} s in the video")
    print("\nVoting replay (what the flight script would have done):")
    for k in (1, 2, 3, 4):
        t, txt = vote(rows, k)
        print(f"  NO_FRAMES={k}: " + (f"READ '{txt}' at video t={t:.2f}s" if t is not None else "never confirmed"))
    csv_path = os.path.splitext(path)[0] + "_qrcheck.csv"
    with open(csv_path, "w", newline="") as f:
        cols = ["frame", "t", "located", "decoded", "retry_saved", "text", "ppm", "side_px", "decode_ms"]
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({c: r[c] for c in cols})
    print(f"\nper-frame table: {csv_path}")
    print("\nHow to read it:")
    print("  decoded >= ~30% of the frames the QR is on screen and NO_FRAMES=2 confirms -> decoder is fine on this footage")
    print("  located-but-failed with LOW px/module -> too few pixels: print bigger / fly lower, not a code problem")
    print("  located-but-failed with HIGH px/module -> blur or glare: shorter exposure / slower pass")
    print("  never located at all -> the QR was not in view, too small, or lost to the video compression")


# ----------------------------------------------------------------------------------------------------
# flight geometry  (everything below is driven by these five numbers)
# ----------------------------------------------------------------------------------------------------
# Decode survives a motion smear of roughly this many pixels PER MODULE.  Measured with this renderer by
# sweeping smear length at 5 / 7.4 / 10 px per module, with and without extra optical blur and sensor noise:
# the last decoding ratio was 1.4-1.7 every time, so 1.4 is the conservative line.  NOTE the units: this is
# smear LENGTH (what motion actually does), not a Gaussian sigma - a sigma limit would be about 3.5x smaller.
BLUR_LIMIT = 1.4


class Geom:
    def __init__(self, alt_m, qr_mm, hfov_deg, cam_w, cam_h, modules):
        self.alt, self.qr_mm, self.hfov, self.w, self.h, self.mod = alt_m, qr_mm, hfov_deg, cam_w, cam_h, modules
        self.footprint = 2 * alt_m * math.tan(math.radians(hfov_deg / 2))      # m across the ground
        self.gsd = self.footprint * 1000 / cam_w                               # mm per pixel
        self.side = qr_mm / self.gsd                                           # QR side in px
        self.ppm = self.side / modules                                         # px per module

    def blur_px(self, speed_mps, exposure_ms):
        return speed_mps * 1000.0 * (exposure_ms / 1000.0) / self.gsd

    def report(self):
        print(f"flight geometry: {self.alt:.1f} m altitude, {self.qr_mm:.0f} mm QR, {self.hfov:.1f} deg HFOV, "
              f"{self.w}x{self.h} decode")
        print(f"  ground footprint {self.footprint:.2f} m x {self.footprint * self.h / self.w:.2f} m   "
              f"GSD {self.gsd:.2f} mm/px   QR {self.side:.0f} px   {self.ppm:.2f} px/module")
        if self.ppm < 4:
            print("  !! under 4 px/module: too few pixels. Print the QR bigger or fly lower.")
        elif self.ppm < 5:
            print("  !  5 px/module is the comfortable floor; this is tight.")


def _module_matrix(text):
    """Bare module matrix of a real QR for `text`: 0/255 uint8, black = 0, one pixel per module, no quiet zone."""
    zx = M.zxingcpp
    QR = zx.BarcodeFormat.QRCode
    img = None
    for make in (lambda: zx.write_barcode_to_image(zx.create_barcode(text, QR), scale=1, add_quiet_zones=False),
                 lambda: zx.write_barcode(QR, text, width=0, height=0, quiet_zone=0),
                 lambda: zx.write_barcode(QR, text, width=0, height=0, margin=0)):
        try:
            img = np.array(make())
            break
        except Exception:
            continue
    if img is None:
        sys.exit("could not render a QR with this zxing-cpp build")
    g = img if img.ndim == 2 else img[..., 0]
    b = (g < 128).astype(np.uint8)
    ys, xs = np.where(b)
    b = b[ys.min():ys.max() + 1, xs.min():xs.max() + 1]          # trim any quiet zone
    run = int(np.argmax(b[0] == 0)) or b.shape[1]                 # top-left finder pattern = 7 modules wide
    n = int(round(b.shape[1] / (run / 7.0)))
    idx = ((np.arange(n) + 0.5) * b.shape[1] / n).astype(int)    # sample each module's centre (no resampling)
    return ((1 - b[np.ix_(idx, idx)]) * 255).astype(np.uint8)


QR_TEST_MODULES = None      # set from --modules in main()


def qr_matrix(text):
    """A real QR whose module count matches the printed code (QR_TEST_MODULES).  The payload is padded with digits
    until the encoder picks that version; size is what matters for blur/pixel tests, not the text.
    Returns (matrix, modules, payload)."""
    want = QR_TEST_MODULES or M.QR_MODULES
    best = None
    for extra in range(0, 300):
        payload = text + "0" * extra
        mat = _module_matrix(payload)
        if best is None:
            best = (mat, mat.shape[0], payload)
        if mat.shape[0] == want:
            return mat, want, payload
        if mat.shape[0] > want:
            break
    print(f"  NOTE: could not make a {want}-module QR; using {best[1]} modules ('{best[2]}')")
    return best


def draw_qr(mat, side_px, blur_px, bg=110, quiet=4):
    """QR at side_px across, white quiet zone, horizontal motion blur baked in. Returns a gray tile."""
    n = mat.shape[0]
    ppm = max(side_px / n, 1.0)
    code = cv2.resize(mat, (int(round(ppm * n)),) * 2, interpolation=cv2.INTER_NEAREST)
    q = int(round(quiet * ppm))
    tile = np.full((code.shape[0] + 2 * q, code.shape[1] + 2 * q), 255, np.uint8)
    tile[q:q + code.shape[0], q:q + code.shape[1]] = code
    pad = int(blur_px) + 8
    tile = cv2.copyMakeBorder(tile, 4, 4, pad, pad, cv2.BORDER_CONSTANT, value=bg)
    if blur_px >= 1.5:
        k = int(round(blur_px)) | 1
        tile = cv2.filter2D(tile, -1, np.ones((1, k), np.float32) / k)
    return tile


# ----------------------------------------------------------------------------------------------------
# mode 1: predict
# ----------------------------------------------------------------------------------------------------
def render(geom, mat, x, blur, noise):
    """One camera frame: the QR at horizontal position x, with the flight's motion smear baked in."""
    tile = draw_qr(mat, geom.side, blur)
    frame = np.full((geom.h, geom.w), 110, np.uint8)
    x0, y0 = int(x), (geom.h - tile.shape[0]) // 2
    xs0, xs1 = max(0, x0), min(geom.w, x0 + tile.shape[1])
    if xs1 > xs0 and y0 >= 0 and y0 + tile.shape[0] <= geom.h:
        frame[y0:y0 + tile.shape[0], xs0:xs1] = tile[:, xs0 - x0:xs1 - x0]
    if noise:
        frame = np.clip(frame.astype(np.float32) + np.random.normal(0, noise, frame.shape), 0, 255).astype(np.uint8)
    return frame


def decode_frame(frame):
    cand = M.best_candidate(frame)
    if cand and not cand["decoded"]:
        txt = M.retry_decode(frame, cand)
        if txt:
            cand["decoded"], cand["text"] = True, txt
    return cand


def grid(geom, speeds, exposures, noise, samples=6):
    """Speed x exposure: fraction of in-frame positions that decode."""
    mat, _, _ = qr_matrix("42")
    print(f"\ndecode rate by speed and exposure ({samples} positions sampled per cell, "
          f"'-' = nothing decoded):\n")
    print("  speed |" + "".join(f"{e:>8.0f} ms" for e in exposures))
    print("  " + "-" * (8 + 10 * len(exposures)))
    for sp in speeds:
        cells = []
        for ex in exposures:
            blur = geom.blur_px(sp, ex)
            wide = draw_qr(mat, geom.side, blur).shape[1]          # tile is wider than the code itself
            ok = sum(bool((c := decode_frame(render(geom, mat, x, blur, noise))) and c["decoded"])
                     for x in np.linspace(0, max(geom.w - wide, 1), samples))
            cells.append(f"{100 * ok / samples:6.0f} %" if ok else "     -  ")
        print(f"{sp:6.2f}  |" + "".join(f"{c:>10}" for c in cells))
    print("\n  exposure is the variable that decides this, not speed:")
    for ex in exposures:
        print(f"    {ex:5.1f} ms -> smear stays under {BLUR_LIMIT} px/module up to "
              f"{BLUR_LIMIT * geom.ppm * geom.gsd / ex:5.2f} m/s")
    print("  Night auto-exposure will happily pick 20-30 ms. That, not the speed, is what loses the code.")
    print("  Pin it: EXPOSURE_US = 2000 with ANALOGUE_GAIN = 4.0 (or AE_SHORT with enough light).")


def predict(geom, speeds, exposure_ms, dec_fps, noise):
    mat, n, payload = qr_matrix("42")
    print(f"test code: real {n}-module QR (payload '{payload[:12]}{'...' if len(payload) > 12 else ''}')")
    geom.report()
    print(f"\nexposure {exposure_ms:.1f} ms, decoder {dec_fps:.0f} fps, NO_FRAMES={M.NO_FRAMES}, "
          f"QR_WINDOW_S={M.QR_WINDOW_S}\n")
    print(f"{'speed':>6} {'blur':>6} {'blur/ppm':>9} {'in view':>8} {'frames':>7} {'located':>8} "
          f"{'decoded':>8}  {'verdict'}")
    out = []
    for sp in speeds:
        blur = geom.blur_px(sp, exposure_ms)
        t_view = geom.footprint / max(sp, 1e-6)                 # s the code is inside the frame
        step = sp * 1000 / geom.gsd / dec_fps                   # px the code moves between decoded frames
        x = -geom.side
        rows, t = [], 0.0
        while x < geom.w:
            cand = decode_frame(render(geom, mat, x, blur, noise))
            rows.append({"t": t, "cand": cand, "located": bool(cand), "decoded": bool(cand and cand["decoded"])})
            x += step
            t += 1.0 / dec_fps
        loc = sum(r["located"] for r in rows)
        dec = sum(r["decoded"] for r in rows)
        t_read, txt = vote(rows, M.NO_FRAMES)
        verdict = (f"READ after {t_read * sp:.2f} m of travel" if t_read is not None else
                   ("NO READ - blur" if blur / geom.ppm > BLUR_LIMIT else "NO READ"))
        print(f"{sp:6.2f} {blur:6.2f} {blur / geom.ppm:9.2f} {t_view:7.2f}s {len(rows):7d} {loc:8d} {dec:8d}  {verdict}")
        out.append((sp, blur / geom.ppm, t_read))
    worst = [s for s, _, t in out if t is None]
    best = [s for s, _, t in out if t is not None]
    print()
    if best:
        print(f"predicted to read at: {', '.join(f'{s:g}' for s in best)} m/s")
    if worst:
        print(f"predicted to FAIL at: {', '.join(f'{s:g}' for s in worst)} m/s")
    print(f"smear stays decodable up to about {BLUR_LIMIT} px per module; "
          f"at {geom.ppm:.1f} px/module that is {BLUR_LIMIT * geom.ppm:.1f} px of smear.")
    print(f"max usable speed at {exposure_ms:.0f} ms exposure: "
          f"{BLUR_LIMIT * geom.ppm * geom.gsd / exposure_ms:.2f} m/s   "
          f"(halve the exposure and it doubles)")
    print("This is the decoder against a clean synthetic target: treat it as the CEILING, not a promise.")
    return out


# ----------------------------------------------------------------------------------------------------
# mode 2: make the screen-mock video
# ----------------------------------------------------------------------------------------------------
def make_test(path, geom, speeds, exposure_ms, screen_diag, screen_res, view_dist, vid_fps, gap_s):
    sw, sh = screen_res
    px_mm = math.hypot(sw, sh) / screen_diag / 25.4                    # screen pixels per mm
    scale = view_dist / geom.alt                                       # angular-size scaling
    qr_screen_mm = geom.qr_mm * scale
    qr_screen_px = qr_screen_mm * px_mm
    cam_per_screen = geom.side / qr_screen_px                          # camera px per screen px
    mat, _, _ = qr_matrix("42")
    print(f"screen {screen_diag}\" {sw}x{sh} = {px_mm:.2f} px/mm, camera {view_dist:.2f} m away")
    print(f"  QR drawn {qr_screen_mm:.0f} mm ({qr_screen_px:.0f} screen px) -> the camera sees "
          f"{geom.side:.0f} px = {geom.ppm:.2f} px/module, same as {geom.alt:.1f} m over a {geom.qr_mm:.0f} mm print")
    if qr_screen_px > sh * 0.8:
        print("  !! the QR does not fit on the screen: move the camera closer (--view-dist)")
    cover = sw / (2 * view_dist * math.tan(math.radians(geom.hfov / 2)) * 1000 * px_mm)
    print(f"  the screen fills {100 * cover:.0f}% of the camera frame width")
    if cover < 0.6:
        print(f"  !  low coverage: the code crosses the frame faster than in flight, so the decoder gets "
              f"fewer chances than it really would. Try --view-dist {max(0.3, view_dist * cover / 0.8):.2f}")
    w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), vid_fps, (sw, sh))
    if not w.isOpened():
        sys.exit(f"cannot write {path}")
    notes, t = [], 0.0
    for sp in speeds:
        blur_cam = geom.blur_px(sp, exposure_ms)
        blur_screen = blur_cam / cam_per_screen
        v_screen = sp * scale * 1000 * px_mm                           # screen px per second
        tile = draw_qr(mat, qr_screen_px, blur_screen)
        span = sw + tile.shape[1]
        n = max(1, int(round(span / max(v_screen / vid_fps, 1e-6))))
        notes.append((t, t + n / vid_fps, sp, v_screen / px_mm / 10, blur_cam,
                      sw / max(v_screen, 1e-6), geom.footprint / max(sp, 1e-6)))
        for i in range(n):
            fr = np.full((sh, sw), 110, np.uint8)
            x0 = int(-tile.shape[1] + i * span / n)
            y0 = (sh - tile.shape[0]) // 2
            xs0, xs1 = max(0, x0), min(sw, x0 + tile.shape[1])
            if xs1 > xs0 and 0 <= y0 and y0 + tile.shape[0] <= sh:
                fr[y0:y0 + tile.shape[0], xs0:xs1] = tile[:, xs0 - x0:xs1 - x0]
            cv2.putText(fr, f"{sp:g} m/s equiv", (20, sh - 25), cv2.FONT_HERSHEY_SIMPLEX, 0.8, 180, 2)
            w.write(cv2.cvtColor(fr, cv2.COLOR_GRAY2BGR))
        t += n / vid_fps
        for _ in range(int(gap_s * vid_fps)):
            w.write(cv2.cvtColor(np.full((sh, sw), 110, np.uint8), cv2.COLOR_GRAY2BGR))
        t += gap_s
    w.release()
    lines = [f"{path}: {t:.1f} s, {vid_fps} fps, {sw}x{sh}",
             f"play FULLSCREEN at 1:1 on the {screen_diag}\" screen, Pi camera {view_dist:.2f} m away, square to it",
             f"Pi: set EXPOSURE_US = 2000 and run --camera-test (the flight blur is already baked in)",
             "", f"{'from':>7} {'to':>7} {'equiv speed':>12} {'on screen':>11} {'baked blur':>11} "
                 f"{'in view':>9} {'in flight':>10}"]
    for a, b, sp, cms, bl, tv, tf in notes:
        lines.append(f"{a:7.1f} {b:7.1f} {sp:11.2f} m/s {cms:8.1f} cm/s {bl:8.2f} px "
                     f"{tv:8.2f}s {tf:9.2f}s")
    txt = os.path.splitext(path)[0] + "_passes.txt"
    open(txt, "w").write("\n".join(lines) + "\n")
    print("\n".join(lines[3:]))
    print(f"\nwrote {path} and {txt}")


def play(path):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        sys.exit(f"cannot open {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    win = "qrcheck"
    try:
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    except cv2.error:
        sys.exit("this OpenCV build has no GUI (opencv-python-headless).\n"
                 f"No matter: open {path} in any player (VLC, or just double-click it) and press fullscreen.\n"
                 "It must play at 1:1 with no scaling, so use the native resolution you passed to --make-test.")
    print("Playing fullscreen on a black background, looping. Press q/Esc to quit.\n"
          "Set the laptop to max brightness, matte if possible, and point the Pi camera at it "
          "(run the Pi with --camera-test).")
    t0 = time.time()
    n = 0
    while True:
        ok, fr = cap.read()
        if not ok:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            t0, n = time.time(), 0
            continue
        cv2.imshow(win, fr)
        n += 1
        wait = max(1, int((t0 + n / fps - time.time()) * 1000))
        if cv2.waitKey(wait) & 0xFF in (27, ord("q")):
            break
    cv2.destroyAllWindows()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video", nargs="?", help="video to analyse or play")
    # modes
    ap.add_argument("--predict", action="store_true", help="no video: predict the decode rate at the flight geometry")
    ap.add_argument("--make-test", metavar="OUT.mp4", help="build the screen-mock video")
    ap.add_argument("--play", action="store_true", help="play a video fullscreen (to point the Pi camera at)")
    # analyse options
    ap.add_argument("--width", type=int, default=0, help="rescale frames to this width before decoding")
    ap.add_argument("--max-fps", type=float, default=0, help="skip frames to emulate a slower decoder")
    ap.add_argument("--annotate", action="store_true", help="write an annotated copy of the video")
    # flight geometry (predict / make-test)
    ap.add_argument("--alt", type=float, default=M.TAKEOFF_ALT_M, help="flight altitude, m")
    ap.add_argument("--qr-size", type=float, default=270.0, help="printed QR side, mm (the code only, no quiet zone)")
    ap.add_argument("--hfov", type=float, default=M.CAMERA_HFOV_DEG, help="camera horizontal field of view, deg")
    ap.add_argument("--modules", type=int, default=M.QR_MODULES, help="modules across the printed code (v1=21, v2=25, v3=29)")
    ap.add_argument("--speeds", default="0.5,1.0,1.5,2.0", help="speeds to test, m/s")
    ap.add_argument("--exposure-ms", type=float, default=5.0, help="camera exposure, ms (night AE picks 8-30)")
    ap.add_argument("--exposures", default="2,5,8,15,30", help="exposures for the --predict grid, ms")
    ap.add_argument("--dec-fps", type=float, default=15.0, help="decoder rate on the Pi")
    ap.add_argument("--noise", type=float, default=0.0, help="sensor noise sigma to add in --predict")
    # screen (make-test)
    ap.add_argument("--screen-diag", type=float, default=15.6, help="laptop screen diagonal, inches")
    ap.add_argument("--screen-res", default="1920x1080", help="laptop screen resolution")
    ap.add_argument("--view-dist", type=float, default=1.0, help="camera-to-screen distance, m")
    ap.add_argument("--vid-fps", type=float, default=60.0, help="output video frame rate")
    ap.add_argument("--gap", type=float, default=1.5, help="blank seconds between passes")
    a = ap.parse_args()

    speeds = [float(s) for s in a.speeds.replace(" ", "").split(",") if s]
    global QR_TEST_MODULES
    QR_TEST_MODULES = a.modules
    geom = Geom(a.alt, a.qr_size, a.hfov, M.DECODE_SIZE[0], M.DECODE_SIZE[1], a.modules)

    if a.predict:
        predict(geom, speeds, a.exposure_ms, a.dec_fps, a.noise)
        return grid(geom, speeds, [float(e) for e in a.exposures.replace(" ", "").split(",") if e], a.noise)
    if a.make_test:
        res = [int(v) for v in a.screen_res.lower().split("x")]
        geom.report()
        print()
        return make_test(a.make_test, geom, speeds, a.exposure_ms, a.screen_diag, res,
                         a.view_dist, a.vid_fps, a.gap)
    if not a.video:
        ap.error("give a video to analyse, or use --predict / --make-test")
    if a.play:
        return play(a.video)
    rows, eff = analyse(a.video, a.width, a.max_fps, a.annotate)
    report(rows, eff, a.video)


if __name__ == "__main__":
    main()
