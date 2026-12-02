"""
scene.py - a flat ground with a printed QR on it, rendered through CameraModel.

Shared by generator.py (random still frames / passes) and, later, the SITL virtual
camera (render from the drone's live MAVLink pose).
"""
import glob
import math
import os
import cv2
import numpy as np
import qrcode

from camera_model import CameraModel


# ---------------------------------------------------------------- ground textures
def _noise(size, beta, rng):
    """Seamlessly tileable 1/f^beta noise (made in the frequency domain, so it wraps).
    Small beta = fine grainy detail, large beta = big soft blotches. Unit std."""
    white = rng.normal(0, 1, (size, size))
    f = np.fft.fftfreq(size)
    r = np.sqrt(f[None, :] ** 2 + f[:, None] ** 2)
    r[0, 0] = 1.0
    out = np.real(np.fft.ifft2(np.fft.fft2(white) / r ** beta))
    out -= out.mean()
    return (out / (out.std() + 1e-9)).astype(np.float32)


def procedural_texture(kind, rng, size=1024):
    """Returns (BGR texture, metres covered by the texture tile). Tiles without seams."""
    if kind == "grass":
        n = 0.6 * _noise(size, 1.6, rng) + 0.8 * _noise(size, 0.3, rng)
        base, var = np.array([45, 110, 60], np.float32), np.array([10, 28, 14], np.float32)
    elif kind == "dirt":
        n = 1.0 * _noise(size, 1.8, rng) + 0.5 * _noise(size, 0.5, rng)
        base, var = np.array([70, 105, 140], np.float32), np.array([14, 18, 22], np.float32)
    elif kind == "concrete":
        n = 0.4 * _noise(size, 2.0, rng) + 0.6 * _noise(size, 0.1, rng)
        base, var = np.array([150, 150, 145], np.float32), np.array([14, 14, 14], np.float32)
    else:  # patchy: grass with dry brown patches
        g, _ = procedural_texture("grass", rng, size)
        d, _ = procedural_texture("dirt", rng, size)
        m = 1.0 / (1.0 + np.exp(-6.0 * (_noise(size, 2.2, rng) - 0.6)))
        m = m[..., None]
        return (g * (1 - m) + d * m).astype(np.uint8), 4.0
    img = base + n[..., None] * var
    return np.clip(img, 0, 255).astype(np.uint8), 4.0


def load_photo_textures(folder):
    """Your own ground photos (grass/field shots taken looking down). Assumed to cover ~3 m."""
    files = []
    for ext in ("*.jpg", "*.jpeg", "*.png"):
        files += glob.glob(os.path.join(folder, ext))
    out = []
    for f in sorted(files):
        im = cv2.imread(f)
        if im is not None:
            out.append((im, 3.0))
    return out


# ---------------------------------------------------------------- the printed QR
def make_qr_sheet(payload, ecc="M", rng=None, border=4):
    """A QR as printed on a sheet: off-white paper, not-quite-black ink."""
    lvl = {"L": qrcode.constants.ERROR_CORRECT_L, "M": qrcode.constants.ERROR_CORRECT_M,
           "Q": qrcode.constants.ERROR_CORRECT_Q, "H": qrcode.constants.ERROR_CORRECT_H}[ecc]
    q = qrcode.QRCode(error_correction=lvl, box_size=12, border=border)
    q.add_data(payload)
    q.make(fit=True)
    # Build the image from the module matrix directly (no Pillow needed).
    mat = np.array(q.get_matrix(), dtype=bool)          # True = black, includes the border
    img = np.where(np.kron(mat, np.ones((12, 12), bool)), 0, 255).astype(np.uint8)
    rng = rng or np.random.default_rng()
    paper, ink = rng.uniform(215, 245), rng.uniform(15, 45)
    sheet = np.where(img > 127, paper, ink).astype(np.float32)
    sheet += rng.normal(0, 3, sheet.shape)
    return cv2.cvtColor(np.clip(sheet, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)


A3_W, A3_H = 0.297, 0.420   # metres


def make_sheet(payload, layout="square", qr_size=1.0, ecc="M", rng=None):
    """
    The printed sheet as it lies on the ground. Returns (image, width_m, height_m, symbol_m),
    where symbol_m is the width of the black-and-white QR pattern itself (no white margin).

    layout:
      "square"    QR with its 4-module white margin, qr_size metres square (old default)
      "a3_full"   QR pattern printed edge to edge across an A3 sheet's 297 mm width:
                  NO white margin left/right (the ground is right there), paper above/below
      "a3_quiet"  QR with its white margin fitted into the 297 mm width, on an A3 sheet
    """
    rng = rng or np.random.default_rng()
    if layout == "square":
        img = make_qr_sheet(payload, ecc, rng, border=4)
        n = img.shape[1] // 12            # modules incl. 8 border modules
        return img, qr_size, qr_size, qr_size * (n - 8) / n
    if layout not in ("a3_full", "a3_quiet"):
        raise ValueError(layout)
    border = 0 if layout == "a3_full" else 4
    img = make_qr_sheet(payload, ecc, rng, border=border)
    w = img.shape[1]
    h = int(round(w * A3_H / A3_W))
    paper = float(np.median(img[img > 127])) if border else float(rng.uniform(215, 245))
    sheet = np.full((h, w, 3), paper, np.float32) + rng.normal(0, 3, (h, w, 3))
    top = (h - img.shape[0]) // 2
    sheet[top:top + img.shape[0]] = img
    n = w // 12
    sym = A3_W if border == 0 else A3_W * (n - 8) / n
    return np.clip(sheet, 0, 255).astype(np.uint8), A3_W, A3_H, sym


# ---------------------------------------------------------------- the scene
class Scene:
    def __init__(self, texture, tex_metres, qr_img, qr_size_m, qr_x=0.0, qr_y=0.0, qr_yaw=0.0,
                 distractors=None, qr_h_m=None):
        self.tex, self.tex_m = texture, tex_metres
        self.qr, self.qr_m = qr_img, qr_size_m
        self.qr_h_m = qr_h_m or qr_size_m     # sheet height if not square (A3)
        self.qr_x, self.qr_y, self.qr_yaw = qr_x, qr_y, qr_yaw
        self.distractors = distractors or []   # list of (x, y, w_m, h_m, yaw, bgr)

    def _canvas(self, x0, y1, s, cw, ch):
        """Ground region with top-left world corner (x0, y1) at s px/m."""
        tex_ppm = self.tex.shape[1] / self.tex_m
        k = tex_ppm / s
        M = np.array([[k, 0, tex_ppm * x0], [0, k, -tex_ppm * y1]], np.float32)
        canvas = cv2.warpAffine(self.tex, M, (cw, ch), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                borderMode=cv2.BORDER_WRAP)

        def paste(img, cx, cy, w_m, h_m, yaw):
            ih, iw = img.shape[:2]
            c, sn = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
            # img px -> world -> canvas px
            ax, ay = w_m / iw, h_m / ih
            A = np.array([[c * ax, sn * ay, cx - c * w_m / 2 - sn * h_m / 2],
                          [sn * ax, -c * ay, cy - sn * w_m / 2 + c * h_m / 2],
                          [0, 0, 1]])
            W2C = np.array([[s, 0, -s * x0], [0, -s, s * y1], [0, 0, 1]])
            T = (W2C @ A)[:2]
            # Only touch the object's bounding box on the canvas (full-canvas blends are slow).
            corners = T @ np.array([[0, iw, iw, 0], [0, 0, ih, ih], [1, 1, 1, 1]], float)
            bx0, by0 = max(0, int(corners[0].min()) - 2), max(0, int(corners[1].min()) - 2)
            bx1, by1 = min(cw, int(corners[0].max()) + 3), min(ch, int(corners[1].max()) + 3)
            if bx1 <= bx0 or by1 <= by0:
                return canvas
            T = T.copy(); T[0, 2] -= bx0; T[1, 2] -= by0
            T = T.astype(np.float32)
            size = (bx1 - bx0, by1 - by0)
            flags = cv2.INTER_AREA if s * w_m < iw else cv2.INTER_LINEAR
            warped = cv2.warpAffine(img, T, size, flags=flags)
            mask = cv2.warpAffine(np.full((ih, iw), 255, np.uint8), T, size, flags=cv2.INTER_LINEAR)
            m = (mask.astype(np.float32) / 255.0)[..., None]
            roi = canvas[by0:by1, bx0:bx1]
            canvas[by0:by1, bx0:bx1] = (roi * (1 - m) + warped * m).astype(np.uint8)
            return canvas

        for (dx, dy, dw, dh, dyaw, col) in self.distractors:
            patch = np.zeros((32, 32, 3), np.uint8); patch[:] = col
            canvas = paste(patch, dx, dy, dw, dh, dyaw)
        canvas = paste(self.qr, self.qr_x, self.qr_y, self.qr_m, self.qr_h_m, self.qr_yaw)
        return canvas

    def render(self, cam: CameraModel, x, y, alt, roll=0.0, pitch=0.0, yaw=0.0, max_canvas=5000):
        """Clean frame the camera would see from (x, y, alt). Degrade it afterwards."""
        Hg = cam.ground_to_image_h(x, y, alt, roll, pitch, yaw)
        Hinv = np.linalg.inv(Hg)
        corners = np.array([[0, 0, 1], [cam.w, 0, 1], [cam.w, cam.h, 1], [0, cam.h, 1]], float).T
        g = Hinv @ corners
        g = g[:2] / g[2]
        pad = 0.1 * alt
        x0, x1 = g[0].min() - pad, g[0].max() + pad
        y0, y1 = g[1].min() - pad, g[1].max() + pad
        s = 1.5 * cam.px_per_metre(alt)
        s = min(s, max_canvas / max(x1 - x0, y1 - y0))
        cw, ch = int(math.ceil((x1 - x0) * s)), int(math.ceil((y1 - y0) * s))
        canvas = self._canvas(x0, y1, s, cw, ch)
        C2W = np.array([[1 / s, 0, x0], [0, -1 / s, y1], [0, 0, 1]])
        H = Hg @ C2W
        frame = cv2.warpPerspective(canvas, H, (cam.w, cam.h), flags=cv2.INTER_LINEAR,
                                    borderMode=cv2.BORDER_REPLICATE)
        return frame

    def qr_in_image(self, cam: CameraModel, x, y, alt, roll=0.0, pitch=0.0, yaw=0.0, symbol_m=None):
        """Image-space corners and whether they are all inside the frame.

        Default: the whole printed sheet. With symbol_m (the black-and-white QR pattern's
        width in metres, no margin) it returns the corners of the QR pattern itself, which is
        square and sits in the middle of the sheet."""
        Hg = cam.ground_to_image_h(x, y, alt, roll, pitch, yaw)
        hw, hh = (symbol_m / 2, symbol_m / 2) if symbol_m else (self.qr_m / 2, self.qr_h_m / 2)
        c, sn = math.cos(math.radians(self.qr_yaw)), math.sin(math.radians(self.qr_yaw))
        pts = []
        for px, py in ((-hw, hh), (hw, hh), (hw, -hh), (-hw, -hh)):
            wx = self.qr_x + c * px - sn * py
            wy = self.qr_y + sn * px + c * py
            p = Hg @ np.array([wx, wy, 1.0])
            pts.append(p[:2] / p[2])
        pts = np.array(pts)
        inside = bool((pts[:, 0] >= 0).all() and (pts[:, 0] < cam.w).all()
                      and (pts[:, 1] >= 0).all() and (pts[:, 1] < cam.h).all())
        return pts, inside
