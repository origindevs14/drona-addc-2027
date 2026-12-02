"""
generator.py - synthetic aerial QR footage with known ground truth.

Still frames (random altitude/blur/light per frame) for the benchmark:
    python generator.py stills --n 300 --qr-size 1.0 --out data/stills

A video of the drone flying a straight pass over the QR (for run_source.py):
    python generator.py pass --alt 10 --speed 2 --exposure 8 --vib 0.4 --out data/pass_10m.mp4

Use your own ground photos (shot looking down at grass/the field) instead of procedural ground:
    python generator.py stills --ground-dir photos/ground ...

Ranges are "lo,hi" (uniform random per frame) or a single number (fixed).
"""
import argparse
import csv
import math
import os
import cv2
import numpy as np

from camera_model import CameraModel
from degrade import Degradation, apply_all
from scene import Scene, make_sheet, procedural_texture, load_photo_textures

# Default ranges: what a real competition flight can throw at you.
DEFAULTS = {
    "alt": "4,15",          # m
    "speed": "0,3",         # m/s during the exposure
    "exposure": "1,12",     # ms  (auto-exposure in daylight is often 5-15 ms; locked-fast is 1-2 ms)
    "vib": "0,0.6",         # deg vibration amplitude
    "rs": "0,4",            # px rolling-shutter wobble
    "tilt": "8",            # +/- deg roll and pitch
    "bright": "0.5,1.6",
    "noise": "1,6",
    "jpeg": "60,95",
    "defocus": "0.3,1.2",
    "glare_p": "0.3",       # probability of a glare blob
    "outside_p": "0.15",    # probability the QR is NOT fully in frame (tests false positives)
    "lux": "0",             # light level; 0 = old simple brightness/noise model (see degrade.py)
    "gain": "0",            # 0 = auto gain
    "max_gain": "16",
}


LUX_PRESETS = {"sun": "50000,100000", "overcast": "5000,20000", "shade": "1000,3000",
               "sunset": "300,1000", "dusk": "30,300", "night": "10,50"}


def _lux(spec, rng):
    """Light level: a preset name, a number, or 'lo,hi'. Sampled log-uniformly (light spans decades)."""
    spec = LUX_PRESETS.get(str(spec), str(spec))
    parts = [float(p) for p in spec.split(",")]
    if len(parts) == 1:
        return parts[0]
    lo, hi = max(parts[0], 1e-3), max(parts[1], 1e-3)
    return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))


def rng_range(spec, rng):
    parts = [float(p) for p in str(spec).split(",")]
    return parts[0] if len(parts) == 1 else rng.uniform(parts[0], parts[1])


class SceneFactory:
    def __init__(self, ground_dir=None, pool=3, seed=123):
        self.photos = load_photo_textures(ground_dir) if ground_dir else []
        # Build a few textures of each kind once; regenerating every frame is slow.
        trng = np.random.default_rng(seed)
        self.pool = [(k, *procedural_texture(k, trng)) for k in ("grass", "dirt", "concrete", "patchy")
                     for _ in range(pool)]

    def texture(self, rng):
        if self.photos and rng.random() < 0.8:
            im, m = self.photos[rng.integers(len(self.photos))]
            return im, m, "photo"
        kind, tex, m = self.pool[rng.integers(len(self.pool))]
        return tex, m, kind

    def distractors(self, rng, around_x, around_y, spread):
        out = []
        for _ in range(rng.integers(0, 6)):
            col = [(235, 235, 235), (40, 40, 40), (30, 30, 200), (200, 120, 30), (0, 200, 255)][rng.integers(5)]
            out.append((around_x + rng.uniform(-spread, spread), around_y + rng.uniform(-spread, spread),
                        rng.uniform(0.2, 1.5), rng.uniform(0.2, 1.5), rng.uniform(0, 180), col))
        return out


def sample_frame(rng, cam, factory, cfg, qr_size, payload=None, ecc="M", sheet="square"):
    """One random degraded frame + its label dict. Shared with benchmark.py."""
    payload = payload or f"{rng.integers(0, 100):02d}"
    sheet_img, sw, sh, sym = make_sheet(payload, sheet, qr_size, ecc, rng)
    qr_size = max(sw, sh)            # used for placement margins below
    alt = rng_range(cfg["alt"], rng)
    tilt = float(cfg["tilt"])
    roll, pitch, yaw = rng.uniform(-tilt, tilt), rng.uniform(-tilt, tilt), rng.uniform(0, 360)
    fw, fh = cam.footprint(alt)
    # Where the tilted camera is actually looking (ground point under the image centre).
    Hinv = np.linalg.inv(cam.ground_to_image_h(0.0, 0.0, alt, roll, pitch, yaw))
    g = Hinv @ np.array([cam.w / 2, cam.h / 2, 1.0]); gx, gy = g[0] / g[2], g[1] / g[2]
    inside_wanted = rng.random() >= float(cfg["outside_p"])
    if inside_wanted:   # QR somewhere inside the central part of the view
        r = max(0.0, min(fw, fh) / 2 - 0.85 * qr_size)          # camera yaw is random, so use a disc
        ang, rad = rng.uniform(0, 2 * np.pi), r * np.sqrt(rng.random())
        ox, oy = gx + rad * np.cos(ang), gy + rad * np.sin(ang)
    else:               # QR just outside / cut off by the frame edge
        ox = gx + (fw / 2 + rng.uniform(-0.3, 1.0) * qr_size) * rng.choice([-1, 1])
        oy = gy + rng.uniform(-fh / 2, fh / 2)
    tex, tex_m, tex_kind = factory.texture(rng)
    scene = Scene(tex, tex_m, sheet_img, sw, qr_x=ox, qr_y=oy, qr_h_m=sh,
                  qr_yaw=rng.uniform(0, 360), distractors=factory.distractors(rng, ox, oy, fw / 2))
    clean = scene.render(cam, 0.0, 0.0, alt, roll, pitch, yaw)
    corners, inside = scene.qr_in_image(cam, 0.0, 0.0, alt, roll, pitch, yaw)
    d = Degradation(
        exposure_ms=rng_range(cfg["exposure"], rng), speed_ms=rng_range(cfg["speed"], rng),
        motion_dir_deg=rng.uniform(0, 180), vib_deg=rng_range(cfg["vib"], rng),
        rs_px=rng_range(cfg["rs"], rng), rs_cycles=rng.uniform(1, 4),
        defocus_px=rng_range(cfg["defocus"], rng), brightness=rng_range(cfg["bright"], rng),
        gamma=rng.uniform(0.8, 1.2), glare=rng.uniform(0.2, 0.7) if rng.random() < float(cfg["glare_p"]) else 0.0,
        noise=rng_range(cfg["noise"], rng), jpeg_q=int(rng_range(cfg["jpeg"], rng)),
        lux=_lux(cfg["lux"], rng), gain=rng_range(cfg["gain"], rng), max_gain=rng_range(cfg["max_gain"], rng))
    img, extra = apply_all(clean, d, cam.px_per_metre(alt), cam.f, rng)
    qr_px = float(np.linalg.norm(corners[0] - corners[1])) * sym / sw   # QR pattern width, no margin
    label = {"payload": payload, "inside": int(inside), "alt": round(alt, 2), "qr_px": round(qr_px, 1),
             "roll": round(roll, 1), "pitch": round(pitch, 1), "texture": tex_kind,
             "blur_px": round(extra["blur_px"], 2), "vib_px": round(extra["vib_px"], 2),
             "gain_used": extra["gain_used"], "expo_frac": extra["expo_frac"],
             "shutter_ms": extra["shutter_ms"]}
    label.update({k: (round(v, 3) if isinstance(v, float) else v) for k, v in d.as_dict().items()})
    return img, label


def cmd_stills(a, cfg):
    cam = CameraModel(a.width, a.height, a.hfov)
    rng = np.random.default_rng(a.seed)
    factory = SceneFactory(a.ground_dir)
    os.makedirs(a.out, exist_ok=True)
    rows = []
    for i in range(a.n):
        img, lab = sample_frame(rng, cam, factory, cfg, a.qr_size, a.payload, a.ecc, a.sheet)
        name = f"frame_{i:05d}.png"
        cv2.imwrite(os.path.join(a.out, name), img)
        lab = {"file": name, **lab}
        rows.append(lab)
        if (i + 1) % 25 == 0 or i + 1 == a.n:
            print(f"  {i + 1}/{a.n}")
    with open(os.path.join(a.out, "labels.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(f"Wrote {a.n} frames + labels.csv to {a.out}")


FLIGHT_DEFAULTS = dict(
    out="data/flight.mp4", width=1440, height=1080, hfov=45.0, fps=30,
    alt=5.0, speed=4.0, duration=0.0, offset=0.5, wobble=3.0,
    exposure=1.0, vib=0.3, rs=0.0, bright=1.0, lux="sun", gain=0.0, max_gain=16.0,
    sheet="a3_full", qr_size=0.297, payload="", ecc="M", seed=1, ground="random", ground_dir=None,
    colour="bgr",
)

# How the frames are written out. The ground textures are genuinely coloured (grass green,
# dirt brown), so the choice changes what a single-channel decoder sees.
#   bgr   normal colour, the way OpenCV and the Pi hand frames over
#   grey  monochrome camera, or a pipeline that greys frames before decoding
#   rgb   channels swapped: what you get when a source gives RGB where BGR is expected
#         (picamera2 "RGB888", some screen recorders). Grass and ink swap places in the
#         red/blue channels, which is exactly the mistake worth testing for.
COLOUR_OUT = ("bgr", "grey", "rgb")


def _colourise(img, mode):
    if mode == "grey":
        return cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    if mode == "rgb":
        return img[:, :, ::-1].copy()
    return img


def _clipped_box(pts, w, h):
    """Bounding box of the QR pattern's corners clipped to the frame, how much of it is visible,
    and its apparent width in pixels. These are what a detector is trained and scored on."""
    x0, y0 = pts.min(0); x1, y1 = pts.max(0)
    cx0, cy0, cx1, cy1 = max(0.0, x0), max(0.0, y0), min(float(w), x1), min(float(h), y1)
    area = max(1e-9, (x1 - x0) * (y1 - y0))
    vis = max(0.0, cx1 - cx0) * max(0.0, cy1 - cy0) / area
    edge = float(np.mean([np.linalg.norm(pts[k] - pts[(k + 1) % 4]) for k in range(4)]))
    return {"qx0": round(cx0, 1), "qy0": round(cy0, 1), "qx1": round(cx1, 1), "qy1": round(cy1, 1),
            "qvis": round(vis, 3), "qpx": round(edge, 1)}


def make_flight_video(spec=None, progress=None, stop=None, preview=None, **kw):
    """
    Fly-over video of the drone passing the QR. Used by the CLI ('pass') and by app.py.

    spec / kw keys: see FLIGHT_DEFAULTS.
      duration  seconds of video. 0 = exactly one pass, from QR entering to QR leaving the view.
                With speed > 0 the track is centred on the QR, so it crosses mid-video.
                With speed 0 the drone hovers over the QR.
      lux       light preset (sun/overcast/shade/sunset/dusk/night), a number, or 0 for the
                simple model. Picked once per video (light doesn't flicker frame to frame).
      ground    random / grass / dirt / concrete / patchy / photo (photo needs ground_dir)
    progress(i, n) is called per frame; stop() returning True aborts; preview(frame) gets
    every 10th frame. Returns a summary dict.
    """
    p = dict(FLIGHT_DEFAULTS); p.update(spec or {}); p.update(kw)
    cam = CameraModel(int(p["width"]), int(p["height"]), float(p["hfov"]))
    rng = np.random.default_rng(int(p["seed"]))
    factory = SceneFactory(p["ground_dir"])
    if p["ground"] in ("grass", "dirt", "concrete", "patchy"):
        opts = [t for t in factory.pool if t[0] == p["ground"]]
        kind, tex, tex_m = opts[rng.integers(len(opts))]
    elif p["ground"] == "photo" and factory.photos:
        tex, tex_m = factory.photos[rng.integers(len(factory.photos))]
    else:
        tex, tex_m, _ = factory.texture(rng)
    payload = str(p["payload"]).strip() or f"{rng.integers(0, 100):02d}"
    sheet_img, sw, sh, sym_m = make_sheet(payload, p["sheet"], float(p["qr_size"]), p["ecc"], rng)
    qr_span = max(sw, sh)
    scene = Scene(tex, tex_m, sheet_img, sw, qr_x=0.0, qr_h_m=sh, qr_y=float(p["offset"]),
                  qr_yaw=rng.uniform(0, 360), distractors=factory.distractors(rng, 0, 0, 6))
    alt, speed, fps = float(p["alt"]), float(p["speed"]), int(p["fps"])
    fw, _ = cam.footprint(alt)
    dur = float(p["duration"])
    if speed <= 0:
        dur = dur or 5.0
        x_start = 0.0
    elif dur <= 0:                       # one pass: QR enters, crosses, leaves
        x_start = -(fw / 2 + qr_span)
        dur = 2 * (fw / 2 + qr_span) / speed
    else:                                # fixed length, QR crossing in the middle
        x_start = -speed * dur / 2
    n = max(2, int(round(dur * fps)))
    lux = _lux(p["lux"], rng) if str(p["lux"]) not in ("0", "", "simple") else 0.0
    out = p["out"]
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    vw = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (cam.w, cam.h))
    rows, wob = [], float(p["wobble"])
    ph1, ph2 = rng.uniform(0, 2 * math.pi, 2)
    for i in range(n):
        if stop and stop():
            break
        t = i / fps
        x = x_start + speed * t
        roll = wob * math.sin(2 * math.pi * 0.7 * t + ph1)
        pitch = wob * math.sin(2 * math.pi * 0.45 * t + ph2)
        clean = scene.render(cam, x, 0.0, alt, roll, pitch, 0.0)
        _, inside = scene.qr_in_image(cam, x, 0.0, alt, roll, pitch, 0.0)
        qpts, _ = scene.qr_in_image(cam, x, 0.0, alt, roll, pitch, 0.0, symbol_m=sym_m)
        qbox = _clipped_box(qpts, cam.w, cam.h)
        d = Degradation(exposure_ms=float(p["exposure"]), speed_ms=speed, motion_dir_deg=0.0,
                        vib_deg=float(p["vib"]), rs_px=float(p["rs"]), rs_cycles=2.5, defocus_px=0.6,
                        brightness=float(p["bright"]), noise=3.0, jpeg_q=0, lux=lux,
                        gain=float(p["gain"]), max_gain=float(p["max_gain"]))
        img, extra = apply_all(clean, d, cam.px_per_metre(alt), cam.f, rng)
        img = _colourise(img, str(p["colour"]))
        vw.write(img)
        rows.append({"frame": i, "t": round(t, 3), "x": round(x, 2), "inside": int(inside), "payload": payload,
                     **qbox})
        if progress:
            progress(i + 1, n)
        if preview and i % 10 == 0:
            preview(img)
    vw.release()
    labels = os.path.splitext(out)[0] + "_labels.csv"
    if rows:
        with open(labels, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)
    return {"out": out, "labels": labels, "colour": str(p["colour"]),
            "frames": len(rows), "seconds": len(rows) / fps, "payload": payload,
            "in_view": sum(r["inside"] for r in rows), "lux": round(lux), "shutter_ms": extra.get("shutter_ms") if rows else None,
            "gain": extra.get("gain_used") if rows else None, "stopped": len(rows) < n}


def cmd_pass(a, cfg):
    spec = {k: getattr(a, k) for k in FLIGHT_DEFAULTS if hasattr(a, k)}
    spec["duration"] = a.seconds
    r = make_flight_video(spec, progress=lambda i, n: print(f"  {i}/{n}", end="\r"))
    print(f"\nWrote {r['frames']} frames ({r['seconds']:.1f} s) to {r['out']}; QR payload '{r['payload']}', "
          f"in frame for {r['in_view']} frames")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("stills", "pass"):
        p = sub.add_parser(name)
        p.add_argument("--qr-size", type=float, default=1.0, help="printed QR side incl. white border, m")
        p.add_argument("--payload", help="QR text (default: random 2 digits)")
        p.add_argument("--ecc", default="M", choices=list("LMQH"))
        p.add_argument("--sheet", default="square", choices=["square", "a3_full", "a3_quiet"],
                       help="a3_full = QR printed edge to edge across A3 width (no white margin left/right); "
                            "a3_quiet = QR incl. white margin fits A3 width. A3 sheets ignore --qr-size")
        p.add_argument("--width", type=int, default=1920)
        p.add_argument("--height", type=int, default=1080)
        p.add_argument("--hfov", type=float, default=66.0, help="66 = Pi Camera Module 3 standard, 102 = wide")
        p.add_argument("--ground-dir", help="folder of your own top-down ground photos")
        p.add_argument("--seed", type=int, default=1)
    s = sub.choices["stills"]
    s.add_argument("--n", type=int, default=300)
    s.add_argument("--out", default="data/stills")
    for k, v in DEFAULTS.items():
        s.add_argument("--" + k.replace("_", "-"), default=v)
    p = sub.choices["pass"]
    p.add_argument("--out", default="data/pass.mp4")
    p.add_argument("--alt", type=float, default=10.0)
    p.add_argument("--speed", type=float, default=2.0, help="m/s; 0 = hover over the QR")
    p.add_argument("--seconds", type=float, default=0.0, help="video length; 0 = one pass (5 s when hovering)")
    p.add_argument("--ground", default="random", choices=["random", "grass", "dirt", "concrete", "patchy", "photo"])
    p.add_argument("--offset", type=float, default=1.0, help="QR offset sideways from the track, m")
    p.add_argument("--exposure", type=float, default=8.0, help="shutter ms")
    p.add_argument("--vib", type=float, default=0.3, help="vibration amplitude, deg")
    p.add_argument("--rs", type=float, default=2.0, help="rolling-shutter wobble, px")
    p.add_argument("--wobble", type=float, default=2.0, help="slow attitude wobble from wind, deg")
    p.add_argument("--bright", type=float, default=1.0)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--lux", default="0", help="light level or preset: sun, overcast, shade, sunset, dusk, night")
    p.add_argument("--gain", type=float, default=0.0, help="0 = auto")
    p.add_argument("--max-gain", type=float, default=16.0)
    p.add_argument("--colour", "--color", dest="colour", default="bgr", choices=list(COLOUR_OUT),
                   help="bgr = normal colour, grey = monochrome, rgb = channels swapped "
                        "(simulates an RGB source fed to BGR code)")
    a = ap.parse_args()
    if a.cmd == "stills":
        cfg = {k: getattr(a, k) for k in DEFAULTS}
        cmd_stills(a, cfg)
    else:
        cmd_pass(a, DEFAULTS)


if __name__ == "__main__":
    main()
