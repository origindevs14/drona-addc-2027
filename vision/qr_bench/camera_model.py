"""
camera_model.py - pinhole camera looking (roughly) straight down at flat ground.

Used by the generator now and by the SITL virtual camera later, so both render
the ground the same way. All distances in metres, angles in degrees.

World frame: X east, Y north, Z up, ground is the plane Z = 0.
"""
import math
import numpy as np


class CameraModel:
    def __init__(self, width=1920, height=1080, hfov_deg=66.0):
        # Defaults = Raspberry Pi Camera Module 3 (standard lens) at 1080p.
        self.w, self.h = int(width), int(height)
        self.hfov = float(hfov_deg)
        self.f = (self.w / 2.0) / math.tan(math.radians(self.hfov) / 2.0)  # focal length, px
        self.K = np.array([[self.f, 0, self.w / 2.0],
                           [0, self.f, self.h / 2.0],
                           [0, 0, 1.0]])

    def px_per_metre(self, altitude):
        """Ground resolution straight below the camera."""
        return self.f / altitude

    def footprint(self, altitude):
        """Ground area seen (width_m, height_m) when pointing straight down."""
        return self.w * altitude / self.f, self.h * altitude / self.f

    def qr_pixels(self, qr_size_m, altitude):
        """How many pixels across a QR of this size appears at this altitude."""
        return qr_size_m * self.px_per_metre(altitude)

    def max_altitude_for(self, qr_size_m, min_px=100):
        """Highest altitude at which the QR still spans min_px pixels."""
        return qr_size_m * self.f / min_px

    def ground_to_image_h(self, cam_x, cam_y, altitude, roll=0.0, pitch=0.0, yaw=0.0):
        """
        3x3 homography mapping ground points (X, Y, 1) in metres to image pixels.
        roll/pitch/yaw are the camera's tilt from pointing straight down (deg);
        yaw 0 = image top faces north.
        """
        # Base nadir rotation: camera x = world X, camera y = world -Y, camera z = world -Z.
        R0 = np.diag([1.0, -1.0, -1.0])
        R = _rot_z(-yaw) @ R0
        R = _rot_y(pitch) @ _rot_x(roll) @ R
        C = np.array([cam_x, cam_y, altitude])
        t = -R @ C
        H = self.K @ np.column_stack([R[:, 0], R[:, 1], t])
        return H / H[2, 2]


def _rot_x(deg):
    a = math.radians(deg); c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def _rot_y(deg):
    a = math.radians(deg); c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def _rot_z(deg):
    a = math.radians(deg); c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


if __name__ == "__main__":
    # Quick planning table: python camera_model.py
    import argparse
    ap = argparse.ArgumentParser(description="QR size vs altitude planner")
    ap.add_argument("--qr", type=float, default=1.0, help="QR side length incl. white border, metres")
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--hfov", type=float, default=66.0)
    a = ap.parse_args()
    cam = CameraModel(a.width, a.height, a.hfov)
    print(f"Camera {a.width}x{a.height}, HFOV {a.hfov} deg, focal {cam.f:.0f} px, QR {a.qr} m")
    print(f"{'alt m':>6} {'QR px':>7} {'footprint m':>14}")
    for alt in (3, 5, 8, 10, 12, 15, 20):
        fw, fh = cam.footprint(alt)
        print(f"{alt:>6} {cam.qr_pixels(a.qr, alt):>7.0f} {fw:>7.1f} x {fh:<5.1f}")
    print(f"Max altitude for >=100 px across: {cam.max_altitude_for(a.qr):.1f} m")
