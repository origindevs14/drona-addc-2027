"""
frame_source.py - where frames come from. The decode pipeline never needs to know.

    src = open_source("data/pass.mp4", realtime=True)   # video file
    src = open_source("data/stills")                    # folder of images
    src = open_source("webcam:0")                       # USB webcam / phone-as-webcam on Windows
    src = open_source("picam", exposure_us=1000)        # Raspberry Pi camera, shutter cap 1 ms (on the Pi)
    # later: SimCameraSource rendering from SITL's MAVLink pose

    frame = src.latest()     # newest frame, or None when the source has ended

`latest()` always returns the NEWEST frame and silently drops older ones. That is
deliberate: a decoder that falls behind must skip frames, never queue them, or the
drone ends up acting on what the camera saw seconds ago (the lag you had before).
"""
import glob
import os
import threading
import time
import cv2


class FrameSource:
    def latest(self):
        raise NotImplementedError

    def close(self):
        pass


class _Grabber(FrameSource):
    """Background thread keeps only the newest frame from a read() function."""

    def __init__(self, read_fn, fps=None):
        self._read, self._fps = read_fn, fps
        self._frame, self._seq, self._last_seq = None, 0, 0
        self._done = False
        self._lock = threading.Lock()
        self.dropped = 0
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        period = 1.0 / self._fps if self._fps else 0.0
        nxt = time.perf_counter()
        while not self._done:
            f = self._read()
            if f is None:
                self._done = True
                break
            with self._lock:
                if self._seq != self._last_seq:
                    self.dropped += 1          # previous frame never consumed
                self._frame, self._seq = f, self._seq + 1
            if period:                         # play a video file at camera speed
                nxt += period
                time.sleep(max(0.0, nxt - time.perf_counter()))

    def latest(self, timeout=2.0):
        t0 = time.perf_counter()
        while True:
            with self._lock:
                if self._seq != self._last_seq:
                    self._last_seq = self._seq
                    return self._frame
                if self._done:
                    return None
            if time.perf_counter() - t0 > timeout:
                return None
            time.sleep(0.001)

    def close(self):
        self._done = True


class VideoFileSource(_Grabber):
    def __init__(self, path, realtime=True):
        self.cap = cv2.VideoCapture(path)
        if not self.cap.isOpened():
            raise IOError(f"cannot open {path}")
        fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.fps = fps

        def read():
            ok, f = self.cap.read()
            return f if ok else None

        # realtime=True: frames arrive at camera rate and get dropped if you're slow (like flight).
        # realtime=False: every frame is delivered in order (for offline accuracy tests).
        if realtime:
            super().__init__(read, fps)
        else:
            self._read_direct = read
            self.dropped = 0

    def latest(self, timeout=2.0):
        if hasattr(self, "_read_direct"):
            return self._read_direct()
        return super().latest(timeout)


class ImageFolderSource(FrameSource):
    def __init__(self, folder):
        self.files = sorted(sum((glob.glob(os.path.join(folder, e)) for e in ("*.png", "*.jpg", "*.jpeg")), []))
        self.i = 0
        self.dropped = 0

    def latest(self, timeout=None):
        if self.i >= len(self.files):
            return None
        f = cv2.imread(self.files[self.i]); self.i += 1
        return f


class WebcamSource(_Grabber):
    def __init__(self, index=0, width=1920, height=1080):
        self.cap = cv2.VideoCapture(index)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

        def read():
            ok, f = self.cap.read()
            return f if ok else None
        super().__init__(read)


class PiCameraSource(_Grabber):
    """
    Pi camera with a CAPPED shutter - the single biggest fix for vibration and motion blur.

    Our own small auto-exposure: the shutter is never longer than exposure_us (1000 us = 1 ms
    for 4 m/s). In bright sun the shutter gets shorter (a fixed 1 ms would blow the picture out
    to white); in dim light it stays at the cap and gain rises, up to max_gain.
    Defaults: Arducam IMX296 global shutter, 1440x1080.
    """

    def __init__(self, width=1440, height=1080, exposure_us=1000, max_gain=16.0, target=110,
                 min_exposure_us=20, fps=60):
        from picamera2 import Picamera2   # only exists on the Pi
        self.cam = Picamera2()
        frame_us = int(1e6 / fps)
        cfg = self.cam.create_video_configuration(main={"size": (width, height), "format": "RGB888"},
                                                  controls={"FrameDurationLimits": (frame_us, frame_us)})
        self.cam.configure(cfg)
        self.cap_us, self.min_us, self.max_gain, self.target = exposure_us, min_exposure_us, max_gain, target
        self.exp_us, self.gain = exposure_us, 1.0
        self._n = 0
        self.cam.set_controls({"AeEnable": False, "ExposureTime": int(self.exp_us), "AnalogueGain": self.gain})
        self.cam.start()

        def read():
            f = self.cam.capture_array()
            self._n += 1
            if self._n % 3 == 0:
                self._auto_expose(f)
            return f
        super().__init__(read)

    def _auto_expose(self, frame):
        import numpy as np
        h, w = frame.shape[:2]
        centre = frame[h // 4: 3 * h // 4: 4, w // 4: 3 * w // 4: 4]   # centre-weighted, subsampled
        mean = float(centre.mean()) + 1.0
        ratio = (self.target / mean) ** 0.5          # damped so it doesn't oscillate
        total = self.exp_us * self.gain * ratio       # "exposure x gain" we want
        exp = min(self.cap_us, max(self.min_us, total))
        gain = min(self.max_gain, max(1.0, total / exp))
        if abs(exp - self.exp_us) / self.exp_us > 0.05 or abs(gain - self.gain) / self.gain > 0.05:
            self.exp_us, self.gain = exp, gain
            self.cam.set_controls({"ExposureTime": int(exp), "AnalogueGain": float(gain)})

    def close(self):
        super().close()
        self.cam.stop()


def open_source(spec, realtime=True, **kw):
    if spec == "picam":
        return PiCameraSource(**kw)
    if spec.startswith("webcam"):
        return WebcamSource(int(spec.split(":")[1]) if ":" in spec else 0)
    if os.path.isdir(spec):
        return ImageFolderSource(spec)
    return VideoFileSource(spec, realtime=realtime)
