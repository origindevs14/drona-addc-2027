"""
degrade.py - the things that make real drone frames hard to decode.

Every function takes and returns a uint8 BGR image. `apply_all` runs them in a
physically sensible order from a Degradation settings object. The generator and
the SITL virtual camera both use this, so a setting means the same thing in both.

Physical knobs (so the numbers map to real choices you can make on the drone):
  speed_ms + exposure_ms  -> motion blur length:  speed * exposure * px_per_metre
  vib_deg  + exposure_ms  -> vibration blur:      camera shakes this many degrees during the exposure
  rs_px                   -> rolling-shutter 'jello' wobble amplitude, px
"""
from dataclasses import dataclass, asdict
import math
import cv2
import numpy as np


@dataclass
class Degradation:
    exposure_ms: float = 2.0     # shutter time
    speed_ms: float = 0.0        # drone ground speed during the exposure
    motion_dir_deg: float = 0.0  # direction of travel in the image
    vib_deg: float = 0.0         # vibration amplitude during the exposure (angle)
    rs_px: float = 0.0           # rolling-shutter wobble amplitude, px
    rs_cycles: float = 2.0       # wobbles per frame height
    defocus_px: float = 0.0      # gaussian blur sigma
    brightness: float = 1.0      # gain: >1 overexposed, <1 dark
    gamma: float = 1.0
    glare: float = 0.0           # 0..1 strength of a sun-glare blob
    noise: float = 2.0           # gaussian sensor noise sigma (0-255 scale)
    jpeg_q: int = 85             # compression quality, 0 = none
    scale: float = 1.0           # resolution the decoder gets (0.5 = half-res stream)
    # Light model. lux = 0 keeps the simple brightness/noise knobs above. lux > 0 simulates a
    # real sensor: light x shutter time gives photons; gain (auto, capped at max_gain) brightens
    # the picture AND its noise. Rough guide: full sun 50000-100000, overcast 5000-20000,
    # heavy overcast/shade 1000-3000, sunset 300-1000, dusk 30-300, floodlit night 10-50.
    lux: float = 0.0
    gain: float = 0.0            # 0 = auto (what the camera's auto-gain would pick)
    max_gain: float = 16.0       # IMX296 / Pi GS camera analogue gain limit

    def as_dict(self):
        return asdict(self)


def motion_blur(img, length_px, angle_deg):
    L = int(round(length_px))
    if L < 2:
        return img
    k = np.zeros((L, L), np.float32)
    k[L // 2, :] = 1.0
    M = cv2.getRotationMatrix2D((L / 2 - 0.5, L / 2 - 0.5), angle_deg, 1.0)
    k = cv2.warpAffine(k, M, (L, L))
    s = k.sum()
    if s <= 0:
        return img
    return cv2.filter2D(img, -1, k / s)


def vibration_blur(img, amp_px, rng):
    """Shake = the image smeared along a short random wiggly path, not a straight line."""
    if amp_px < 0.7:
        return img
    n = 24
    t = np.linspace(0, 1, n)
    f1, f2 = rng.uniform(1, 3, 2)
    p1, p2 = rng.uniform(0, 2 * math.pi, 2)
    xs = amp_px * np.sin(2 * math.pi * f1 * t + p1)
    ys = amp_px * np.sin(2 * math.pi * f2 * t + p2)
    size = int(2 * math.ceil(amp_px) + 3)
    k = np.zeros((size, size), np.float32)
    c = size // 2
    for x, y in zip(xs, ys):
        # bilinear splat
        x0, y0 = int(math.floor(c + x)), int(math.floor(c + y))
        fx, fy = c + x - x0, c + y - y0
        for dx, dy, w in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)),
                          (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
            xi, yi = x0 + dx, y0 + dy
            if 0 <= xi < size and 0 <= yi < size:
                k[yi, xi] += w
    return cv2.filter2D(img, -1, k / k.sum())


def rolling_shutter(img, amp_px, cycles, rng):
    """Each sensor row is read at a slightly different time while the camera vibrates."""
    if amp_px < 0.3:
        return img
    h, w = img.shape[:2]
    phase = rng.uniform(0, 2 * math.pi)
    rows = np.arange(h, dtype=np.float32)
    shift = amp_px * np.sin(2 * math.pi * cycles * rows / h + phase)
    map_x = np.tile(np.arange(w, dtype=np.float32), (h, 1)) + shift[:, None]
    map_y = np.tile(rows[:, None], (1, w))
    return cv2.remap(img, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def exposure(img, brightness, gamma):
    if brightness == 1.0 and gamma == 1.0:
        return img
    x = img.astype(np.float32) / 255.0
    x = np.clip(x * brightness, 0, 1) ** gamma
    return (x * 255).astype(np.uint8)


def glare(img, strength, rng):
    if strength <= 0:
        return img
    h, w = img.shape[:2]
    cx, cy = rng.uniform(0, w), rng.uniform(0, h)
    r = rng.uniform(0.1, 0.35) * max(w, h)
    yy, xx = np.ogrid[:h, :w]
    blob = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * r * r)).astype(np.float32)
    out = img.astype(np.float32) + 255.0 * strength * blob[..., None]
    return np.clip(out, 0, 255).astype(np.uint8)


def sensor_noise(img, sigma, rng):
    if sigma <= 0:
        return img
    n = rng.standard_normal(img.shape, dtype=np.float32) * sigma
    return np.clip(img.astype(np.float32) + n, 0, 255).astype(np.uint8)


# Sensor constants (IMX296-ish, 3.45 um pixels, ~f/2 lens). Tuned so that at 50 000 lux a
# 0.16 ms exposure at gain 1 gives a correctly exposed picture (the "sunny 16" rule at f/2).
_EXPOSURE_CONST = 8000.0   # lux * ms needed for correct exposure at gain 1
_E_MIDGREY = 2000.0        # electrons collected by a mid-grey pixel at correct exposure
_READ_NOISE_E = 3.0        # electrons
_MIDGREY_DN = 118.0


def light_model(img, d, rng):
    """Turn a correctly exposed clean frame into what the sensor records at this light level.
    Returns (image, gain_used, exposure_fraction) where exposure_fraction 1.0 = correct."""
    light = d.lux * d.exposure_ms / _EXPOSURE_CONST          # 1.0 = enough light at gain 1
    gain = d.gain if d.gain > 0 else float(np.clip(1.0 / max(light, 1e-6), 1.0, d.max_gain))
    electrons = img.astype(np.float32) / _MIDGREY_DN * _E_MIDGREY * light
    shot = rng.standard_normal(img.shape, dtype=np.float32)
    electrons = electrons + shot * np.sqrt(electrons + _READ_NOISE_E ** 2)
    dn = electrons * gain * _MIDGREY_DN / _E_MIDGREY
    return np.clip(dn, 0, 255).astype(np.uint8), gain, light * gain


def jpeg(img, q):
    if not q or q >= 100:
        return img
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(q)])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR) if ok else img


def apply_all(img, d: Degradation, px_per_m, focal_px, rng):
    """Order: optics/motion during exposure -> sensor readout -> electronics -> compression."""
    out = exposure(img, d.brightness, d.gamma)
    out = glare(out, d.glare, rng)
    if d.lux > 0 and d.gain <= 0:
        # Capped auto-exposure (what PiCameraSource does): in bright light the shutter gets
        # SHORTER than the cap instead of over-exposing; gain only rises once it is at the cap.
        from dataclasses import replace
        d = replace(d, exposure_ms=min(d.exposure_ms, max(0.02, _EXPOSURE_CONST / d.lux)))
    blur_px = d.speed_ms * (d.exposure_ms / 1000.0) * px_per_m
    out = motion_blur(out, blur_px, d.motion_dir_deg)
    # Vibration: angle swept during exposure. Assume ~100 Hz frame vibration, so a
    # 2 ms exposure sees ~20% of a cycle; long exposures see the full amplitude.
    vib_frac = min(1.0, d.exposure_ms / 10.0)
    vib_px = focal_px * math.radians(d.vib_deg) * vib_frac
    out = vibration_blur(out, vib_px, rng)
    out = rolling_shutter(out, d.rs_px, d.rs_cycles, rng)
    if d.defocus_px > 0.3:
        out = cv2.GaussianBlur(out, (0, 0), d.defocus_px)
    gain_used, expo = 1.0, 1.0
    if d.lux > 0:
        out, gain_used, expo = light_model(out, d, rng)
    else:
        out = sensor_noise(out, d.noise, rng)
    if d.scale != 1.0:
        h, w = out.shape[:2]
        out = cv2.resize(out, (max(1, int(w * d.scale)), max(1, int(h * d.scale))), interpolation=cv2.INTER_AREA)
    out = jpeg(out, d.jpeg_q)
    return out, {"blur_px": blur_px * d.scale, "vib_px": vib_px * d.scale,
                 "gain_used": round(gain_used, 2), "expo_frac": round(min(expo, 9.99), 3),
                 "shutter_ms": round(d.exposure_ms, 3)}
