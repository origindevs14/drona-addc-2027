"""
app.py - Drona QR Bench: a window for the test bench, no command line needed.

    python app.py

Tab 1 "Generate flight video": camera, altitude, speed, video length, light, vibration...
       -> a fake drone video of the QR, plus a live "what to expect" panel.
Tab 2 "Test a video": pick any video (generated or real footage) -> can the flight decoder
       find and read the QR, when, and how reliably. Play it back at any speed, crop it,
       and mark the QR by hand on frames the decoder missed.

What marking a QR does and does not do
--------------------------------------
Drawing a box cannot teach the decoder to read a code it can't resolve: zxing either
recovers the modules or it doesn't, and a box adds no pixels. What the marks DO buy:
  1. Real ground truth, so the read rate on real footage means something ("read in 12 of
     the 40 frames where the QR was actually there").
  2. "Try hard on marks": the full brute-force sweep on that one crop, with no time limit.
     If it reads, the frame WAS readable and the recipe names the step that cracked it. If
     it doesn't, the pixels aren't there and no algorithm will fix it.
  3. "Fit ROI gate": the gate that decides where the slow steps may look has thresholds,
     and your marks are positive examples to fit them to. That part really is learned, and
     it is saved to roi_tuning.json which the flight decoder loads on the Pi too.
"""
import base64
import os
import queue
import random
import subprocess
import sys
import threading
import time
import traceback
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import cv2
import numpy as np

from camera_model import CameraModel
from decoder import COLOR_MODES, to_gray
from generator import make_flight_video, FLIGHT_DEFAULTS, COLOUR_OUT
from video_test import (analyze_video, summary_text, load_labels, METHOD_SETS, frame_at,
                        prep_frame, read_frame, load_marks, save_marks, marks_to_inside,
                        box_to_proc, draw_overlay, brute_force_marks, brute_text,
                        calibrate_from_marks, calib_text, compare_colours, colour_text)

CAMERAS = {
    "Arducam IMX296 global shutter, 6 mm lens": dict(width=1440, height=1080, hfov=45, rs=0, fps=60),
    "Pi Camera Module 3 (1536x864 fast mode)": dict(width=1536, height=864, hfov=66, rs=2, fps=60),
    "Pi Camera Module 3 Wide (1536x864)": dict(width=1536, height=864, hfov=102, rs=2, fps=60),
    "Pi Camera v2 (1640x1232 binned)": dict(width=1640, height=1232, hfov=62.2, rs=3, fps=30),
    "Custom": None,
}
LIGHTS = {"Full sun": "sun", "Overcast": "overcast", "Shade / heavy cloud": "shade",
          "Sunset": "sunset", "Dusk": "dusk", "Night (no lights)": "night"}
VIBS = {"Well damped (0.1 deg)": 0.1, "OK mount (0.3 deg)": 0.3, "Bad mount (0.6 deg)": 0.6,
        "Very bad (1.0 deg)": 1.0, "Custom": None}
SHEETS = {"A3, QR edge to edge (no white margin)": "a3_full",
          "A3, QR with white margin": "a3_quiet",
          "Custom square size": "square"}
COLOUR_OUT_LABELS = {"Colour (BGR, normal)": "bgr", "Greyscale (mono camera)": "grey",
                     "Colour, channels swapped (RGB source)": "rgb"}
GROUNDS = ["random", "grass", "dirt", "concrete", "patchy", "photo"]
SPEEDS = ("0.25x", "0.5x", "1x", "2x", "3x", "4x")
APP_DIR = os.path.dirname(os.path.abspath(__file__))


def to_photo(frame, max_w=560, max_h=420):
    """OpenCV frame -> Tk image (no Pillow needed)."""
    h, w = frame.shape[:2]
    s = min(max_w / w, max_h / h)
    small = cv2.resize(frame, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
    if small.ndim == 2:
        small = cv2.cvtColor(small, cv2.COLOR_GRAY2BGR)
    ok, buf = cv2.imencode(".png", small, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    return tk.PhotoImage(data=base64.b64encode(buf.tobytes()).decode("ascii"))


def open_path(p):
    try:
        if sys.platform.startswith("win"):
            os.startfile(p)  # noqa
        elif sys.platform == "darwin":
            subprocess.Popen(["open", p])
        else:
            subprocess.Popen(["xdg-open", p])
    except Exception as e:
        messagebox.showerror("Open", f"Couldn't open {p}:\n{e}")


def auto_trim_box(frame):
    """Guess where the real footage sits inside a screen recording (uniform borders trimmed)."""
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    h, w = g.shape[:2]
    thr = max(3.0, 0.12 * float(g.std()))
    rows = np.where(g.std(axis=1) > thr)[0]
    cols = np.where(g.std(axis=0) > thr)[0]
    if rows.size < 8 or cols.size < 8:
        return None
    return (cols[0] / w, rows[0] / h, (cols[-1] + 1) / w, (rows[-1] + 1) / h)


class Worker:
    """Runs a job in a thread; the UI polls messages so Tk is only touched from the main thread."""

    def __init__(self, root, on_msg):
        self.root, self.on_msg = root, on_msg
        self.q = queue.Queue()
        self.stop_ev = threading.Event()
        self.thread = None
        self.latest_preview = None

    def busy(self):
        return self.thread is not None and self.thread.is_alive()

    def start(self, fn):
        self.stop_ev.clear()

        def run():
            try:
                self.q.put(("done", fn(self)))
            except Exception as e:
                # full traceback to the console (where you can copy it), short line in the dialog
                traceback.print_exc()
                self.q.put(("error", f"{type(e).__name__}: {e}"))
        self.thread = threading.Thread(target=run, daemon=True)
        self.thread.start()
        self._poll()

    def progress(self, i, n):
        self.q.put(("progress", (i, n)))

    def preview(self, frame):
        self.latest_preview = frame      # only the newest preview matters

    def stopped(self):
        return self.stop_ev.is_set()

    def _poll(self):
        if self.latest_preview is not None:
            f, self.latest_preview = self.latest_preview, None
            self.on_msg("preview", f)
        finished = False
        while True:
            try:
                kind, data = self.q.get_nowait()
            except queue.Empty:
                break
            if kind == "progress":
                # collapse a burst of progress messages into the last one
                last = data
                while True:
                    try:
                        k2, d2 = self.q.get_nowait()
                    except queue.Empty:
                        break
                    if k2 == "progress":
                        last = d2
                    else:
                        self.on_msg("progress", last)
                        self.on_msg(k2, d2)
                        finished = finished or k2 in ("done", "error")
                        last = None
                        break
                if last is not None:
                    self.on_msg("progress", last)
            else:
                self.on_msg(kind, data)
                finished = finished or kind in ("done", "error")
        if not finished or self.busy():
            self.root.after(60, self._poll)


# ====================================================================================== UI helpers
def labeled(parent, text, var, row, width=10, hint=None, widget=None, values=None):
    ttk.Label(parent, text=text).grid(row=row, column=0, sticky="w", padx=(8, 6), pady=3)
    if widget == "combo":
        w = ttk.Combobox(parent, textvariable=var, values=values, state="readonly", width=width)
    else:
        w = ttk.Entry(parent, textvariable=var, width=width)
    w.grid(row=row, column=1, sticky="we", padx=(0, 6), pady=3)
    if hint:
        ttk.Label(parent, text=hint, foreground="#777").grid(row=row, column=2, sticky="w", padx=(0, 8))
    return w


class PreviewCanvas:
    """The video pane: shows a frame, and lets you drag a rectangle on it (crop or QR mark)."""

    def __init__(self, parent, w=540, h=360, on_box=None):
        self.w, self.h = w, h
        self.on_box = on_box
        self.mode = "view"               # view | crop | mark
        self.frame = None
        self.box = None                  # fractional box of the shown image, outlined
        self._photo = None
        self._geo = None                 # (ox, oy, iw, ih)
        self._start = None
        self.c = tk.Canvas(parent, width=w, height=h, bg="#1e1e1e", highlightthickness=1,
                           highlightbackground="#bbb", cursor="arrow")
        self.c.bind("<ButtonPress-1>", self._press)
        self.c.bind("<B1-Motion>", self._move)
        self.c.bind("<ButtonRelease-1>", self._release)

    def set_mode(self, mode):
        self.mode = mode
        self.c.configure(cursor="crosshair" if mode != "view" else "arrow")
        self._redraw()

    def set_frame(self, frame, box=None):
        self.frame, self.box = frame, box
        self._redraw()

    def _redraw(self):
        c = self.c
        c.delete("all")
        if self.frame is None:
            c.create_text(self.w / 2, self.h / 2, text="(pick a video, then press Play)", fill="#888")
            return
        fh, fw = self.frame.shape[:2]
        s = min(self.w / fw, self.h / fh)
        iw, ih = max(1, int(fw * s)), max(1, int(fh * s))
        ox, oy = (self.w - iw) // 2, (self.h - ih) // 2
        self._geo = (ox, oy, iw, ih)
        self._photo = to_photo(self.frame, iw, ih)
        c.create_image(ox, oy, anchor="nw", image=self._photo)
        if self.box:
            x0, y0, x1, y1 = self.box
            c.create_rectangle(ox + x0 * iw, oy + y0 * ih, ox + x1 * iw, oy + y1 * ih,
                               outline="#00d0ff", width=2, dash=(5, 3))
        if self.mode != "view":
            txt = "drag to set the crop" if self.mode == "crop" else "drag a box round the QR"
            c.create_rectangle(4, 4, 4 + 9 * len(txt), 22, fill="#000", outline="")
            c.create_text(8, 7, anchor="nw", text=txt, fill="#ffd24a", font=("Segoe UI", 9, "bold"))

    def _frac(self, x, y):
        ox, oy, iw, ih = self._geo
        return min(1.0, max(0.0, (x - ox) / iw)), min(1.0, max(0.0, (y - oy) / ih))

    def _press(self, ev):
        if self.mode == "view" or self.frame is None or not self._geo:
            return
        self._start = (ev.x, ev.y)

    def _move(self, ev):
        if not self._start:
            return
        self.c.delete("rubber")
        self.c.create_rectangle(self._start[0], self._start[1], ev.x, ev.y, tags="rubber",
                                outline="#ffd24a", width=2)

    def _release(self, ev):
        if not self._start:
            return
        (x0, y0), (x1, y1) = self._start, (ev.x, ev.y)
        self._start = None
        self.c.delete("rubber")
        if abs(x1 - x0) < 6 or abs(y1 - y0) < 6:
            return
        a, b = self._frac(min(x0, x1), min(y0, y1)), self._frac(max(x0, x1), max(y0, y1))
        if self.on_box:
            self.on_box((a[0], a[1], b[0], b[1]), self.mode)


class App:
    def __init__(self, root):
        self.root = root
        root.title("Drona QR Bench")
        root.geometry("1340x800")
        root.minsize(1150, 670)
        style = ttk.Style()
        if "clam" in style.theme_names() and not sys.platform.startswith("win"):
            style.theme_use("clam")
        style.configure("Verdict.TLabel", font=("Segoe UI", 15, "bold"))
        style.configure("Head.TLabel", font=("Segoe UI", 10, "bold"))
        style.configure("Toggle.TRadiobutton", padding=(6, 1))
        nb = ttk.Notebook(root)
        nb.pack(fill="both", expand=True, padx=8, pady=8)
        self.nb = nb
        self.gen_tab = ttk.Frame(nb)
        self.test_tab = ttk.Frame(nb)
        nb.add(self.gen_tab, text="  1. Generate flight video  ")
        nb.add(self.test_tab, text="  2. Test a video  ")
        self._build_generate()
        self._build_test()

    # ================================================================================= GENERATE
    def _build_generate(self):
        t = self.gen_tab
        V = self.gv = {}
        for k, v in dict(camera=list(CAMERAS)[0], width=1440, height=1080, hfov=45, rs=0, fps=30,
                         alt=5, speed=4, duration=0, offset=0.5, wobble=3,
                         light="Full sun", vib_preset="OK mount (0.3 deg)", vib=0.3, exposure=1.0, max_gain=16,
                         ground="random", ground_dir="", sheet=list(SHEETS)[0], qr_size=0.297, payload="",
                         colour=list(COLOUR_OUT_LABELS)[0],
                         seed=1, new_seed="1", out=os.path.join(APP_DIR, "data", "flight.mp4")).items():
            V[k] = tk.StringVar(value=str(v))

        # ---------------- top: three columns of settings
        top = ttk.Frame(t)
        top.pack(fill="x", padx=2, pady=(2, 4))
        for c in range(3):
            top.columnconfigure(c, weight=1, uniform="col")
        col1, col2, col3 = (ttk.Frame(top) for _ in range(3))
        for c, f in enumerate((col1, col2, col3)):
            f.grid(row=0, column=c, sticky="nsew", padx=3)

        cf = ttk.LabelFrame(col1, text="Camera")
        cf.pack(fill="x")
        cf.columnconfigure(1, weight=1)
        ttk.Combobox(cf, textvariable=V["camera"], values=list(CAMERAS), state="readonly").grid(
            row=0, column=0, columnspan=4, sticky="we", padx=8, pady=(4, 2))
        self.cam_entries = []
        for i, (k, lab) in enumerate((("width", "Width px"), ("height", "Height px"), ("hfov", "Lens FOV deg"),
                                      ("rs", "Jello px"), ("fps", "FPS"))):
            r, c = 1 + i // 2, (i % 2) * 2  # two per row
            ttk.Label(cf, text=lab).grid(row=r, column=c, sticky="w", padx=(8, 4), pady=2)
            e = ttk.Entry(cf, textvariable=V[k], width=7)
            e.grid(row=r, column=c + 1, sticky="w", pady=2)
            self.cam_entries.append(e)
        ttk.Label(cf, text="Video colour").grid(row=4, column=0, sticky="w", padx=(8, 4), pady=(2, 5))
        ttk.Combobox(cf, textvariable=V["colour"], values=list(COLOUR_OUT_LABELS), state="readonly",
                     width=26).grid(row=4, column=1, columnspan=3, sticky="we", padx=(0, 8), pady=(2, 5))
        V["camera"].trace_add("write", lambda *a: self._apply_camera())
        self._apply_camera()

        qf = ttk.LabelFrame(col1, text="QR code")
        qf.pack(fill="x", pady=(6, 0))
        qf.columnconfigure(1, weight=1)
        ttk.Combobox(qf, textvariable=V["sheet"], values=list(SHEETS), state="readonly").grid(
            row=0, column=0, columnspan=2, sticky="we", padx=8, pady=(4, 2))
        self.qr_size_entry = labeled(qf, "Square size (m)", V["qr_size"], 1, 8)
        V["sheet"].trace_add("write", lambda *a: self.qr_size_entry.configure(
            state="normal" if SHEETS.get(V["sheet"].get()) == "square" else "disabled"))
        self.qr_size_entry.configure(state="disabled")
        labeled(qf, "Code (blank = random)", V["payload"], 2, 8)

        ff = ttk.LabelFrame(col2, text="Flight")
        ff.pack(fill="both", expand=True)
        labeled(ff, "Altitude (m)", V["alt"], 0, 8)
        labeled(ff, "Speed (m/s, 0 = hover)", V["speed"], 1, 8)
        labeled(ff, "Video length (s, 0 = one pass)", V["duration"], 2, 8)
        labeled(ff, "QR offset from track (m)", V["offset"], 3, 8)
        labeled(ff, "Wind wobble (deg)", V["wobble"], 4, 8)
        sf = ttk.Frame(ff)
        sf.grid(row=5, column=0, columnspan=2, sticky="w", padx=8, pady=(6, 2))
        ttk.Label(sf, text="Scene seed").pack(side="left")
        ttk.Entry(sf, textvariable=V["seed"], width=7).pack(side="left", padx=4)
        ttk.Checkbutton(sf, text="new scene each time", variable=V["new_seed"],
                        onvalue="1", offvalue="0").pack(side="left", padx=4)

        ef = ttk.LabelFrame(col3, text="Environment & camera settings")
        ef.pack(fill="both", expand=True)
        ef.columnconfigure(1, weight=1)
        labeled(ef, "Light", V["light"], 0, 16, widget="combo", values=list(LIGHTS))
        labeled(ef, "Vibration", V["vib_preset"], 1, 16, widget="combo", values=list(VIBS))
        self.vib_entry = labeled(ef, "  shake (deg)", V["vib"], 2, 8)
        V["vib_preset"].trace_add("write", lambda *a: self._apply_vib())
        self._apply_vib()
        labeled(ef, "Shutter cap (ms)", V["exposure"], 3, 8)
        labeled(ef, "Max gain", V["max_gain"], 4, 8)
        labeled(ef, "Ground", V["ground"], 5, 10, widget="combo", values=GROUNDS)
        gd = ttk.Frame(ef)
        gd.grid(row=6, column=0, columnspan=2, sticky="we", padx=8, pady=(0, 4))
        ttk.Label(gd, text="Photo folder").pack(side="left")
        ttk.Entry(gd, textvariable=V["ground_dir"], width=14).pack(side="left", fill="x", expand=True, padx=4)
        ttk.Button(gd, text="...", width=3, command=self._pick_ground_dir).pack(side="left")

        # ---------------- bottom: preview | expectations + actions
        bottom = ttk.Frame(t)
        bottom.pack(fill="both", expand=True, padx=4)
        bottom.columnconfigure(1, weight=1)
        bottom.rowconfigure(0, weight=1)
        self.gen_preview = ttk.Label(bottom, text="(frames appear here while generating)", anchor="center",
                                     relief="groove", width=62)
        self.gen_preview.grid(row=0, column=0, sticky="nsw")
        rt = ttk.Frame(bottom)
        rt.grid(row=0, column=1, sticky="nsew", padx=(10, 0))
        ttk.Label(rt, text="What to expect with these settings", style="Head.TLabel").pack(anchor="w")
        self.expect_txt = tk.Text(rt, height=9, wrap="word", relief="groove", font=("Consolas", 10))
        self.expect_txt.pack(fill="both", expand=True)
        of = ttk.Frame(rt)
        of.pack(fill="x", pady=(6, 2))
        ttk.Label(of, text="Save as").pack(side="left")
        ttk.Entry(of, textvariable=V["out"]).pack(side="left", fill="x", expand=True, padx=4)
        ttk.Button(of, text="...", width=3, command=self._pick_out).pack(side="left")
        bf = ttk.Frame(rt)
        bf.pack(fill="x", pady=(4, 2))
        self.gen_btn = ttk.Button(bf, text="Generate video", command=self._generate)
        self.gen_btn.pack(side="left")
        self.gen_stop = ttk.Button(bf, text="Stop", command=lambda: self.gen_worker.stop_ev.set(), state="disabled")
        self.gen_stop.pack(side="left", padx=4)
        self.gen_open = ttk.Button(bf, text="Open video", command=lambda: open_path(self.last_video), state="disabled")
        self.gen_open.pack(side="left", padx=4)
        self.gen_totest = ttk.Button(bf, text="Test this video ->", command=self._send_to_test, state="disabled")
        self.gen_totest.pack(side="left", padx=4)
        self.gen_prog = ttk.Progressbar(rt, mode="determinate")
        self.gen_prog.pack(fill="x", pady=(4, 2))
        self.gen_status = ttk.Label(rt, text="Ready.", wraplength=560)
        self.gen_status.pack(anchor="w")

        for k in ("width", "height", "hfov", "alt", "speed", "exposure", "sheet", "qr_size", "vib", "fps", "light",
                  "duration", "rs"):
            V[k].trace_add("write", lambda *a: self._update_expect())
        self._update_expect()
        self.gen_worker = Worker(self.root, self._gen_msg)
        self.last_video = None

    def _apply_camera(self):
        p = CAMERAS.get(self.gv["camera"].get())
        for e in self.cam_entries:
            e.configure(state="normal")
        if p:
            for k, v in p.items():
                self.gv[k].set(str(v))
            for e in self.cam_entries[:4]:
                e.configure(state="disabled")

    def _apply_vib(self):
        v = VIBS.get(self.gv["vib_preset"].get())
        if v is None:
            self.vib_entry.configure(state="normal")
        else:
            self.gv["vib"].set(str(v))
            self.vib_entry.configure(state="disabled")

    def _pick_out(self):
        p = filedialog.asksaveasfilename(defaultextension=".mp4", filetypes=[("MP4 video", "*.mp4")],
                                         initialfile=os.path.basename(self.gv["out"].get()))
        if p:
            self.gv["out"].set(p)

    def _pick_ground_dir(self):
        p = filedialog.askdirectory()
        if p:
            self.gv["ground_dir"].set(p)
            self.gv["ground"].set("photo")

    def _f(self, key):
        return float(self.gv[key].get())

    def _update_expect(self):
        try:
            cam = CameraModel(int(self._f("width")), int(self._f("height")), self._f("hfov"))
            alt, speed, exp = self._f("alt"), self._f("speed"), self._f("exposure")
            sheet = SHEETS.get(self.gv["sheet"].get(), "a3_full")
            if sheet == "square":
                qr_sym = self._f("qr_size") * 21 / 29
            elif sheet == "a3_full":
                qr_sym = 0.297
            else:
                qr_sym = 0.297 * 21 / 29
            ppm = cam.px_per_metre(alt)
            qr_px = qr_sym * ppm
            module_px = qr_px / 21
            fw, fh = cam.footprint(alt)
            # in bright light the shutter shortens; at the cap otherwise
            lux = {"sun": 75000, "overcast": 10000, "shade": 2000, "sunset": 600, "dusk": 100, "night": 25}[
                LIGHTS.get(self.gv["light"].get(), "sun")]
            shutter = min(exp, max(0.02, 8000.0 / lux))
            gain = min(16.0, max(1.0, 8000.0 / lux / exp))
            bright = min(1.0, lux * exp * 16 / 8000.0) if gain >= 16 else 1.0
            blur = speed * shutter / 1000 * ppm
            vib_px = cam.f * self._f("vib") * 3.14159 / 180 * min(1.0, shutter / 10.0)
            view_s = (fw - 0.42) / speed if speed > 0 else float("inf")
            fps = self._f("fps")
            lines = [
                f"Ground covered:        {fw:.1f} x {fh:.1f} m",
                f"QR pattern in image:   {qr_px:.0f} px  ({module_px:.1f} px per module)",
                f"Shutter actually used: {shutter:.2f} ms   gain {gain:.0f}x" + ("" if bright >= 1 else
                                         f"   (picture at {bright * 100:.0f}% brightness: too dark)"),
                f"Motion blur:           {blur:.1f} px  ({blur / max(module_px, 1e-6):.2f} of a module)",
                f"Vibration blur:        {vib_px:.1f} px",
                f"QR in view per pass:   " + ("always (hover)" if speed <= 0 else
                                              f"{view_s:.2f} s = about {max(0, view_s * fps):.0f} frames at {fps:.0f} fps"),
                "",
            ]
            warn = []
            if module_px < 3:
                warn.append("! Modules under 3 px: too high for this QR. Fly lower.")
            elif module_px < 4:
                warn.append("~ Modules 3-4 px: readable but marginal. Lower is safer.")
            if blur / max(module_px, 1e-6) > 0.6:
                warn.append("! Motion blur over 0.6 module: shorten the shutter cap or fly slower.")
            if vib_px > 2:
                warn.append("! Vibration blur over 2 px: damp the camera mount.")
            if bright < 0.5:
                warn.append("! Too dark at this shutter cap: expect poor reads (needs light on the target).")
            if speed > 0 and view_s * fps < 8:
                warn.append("! Fewer than 8 frames with the QR in view: higher fps or slower pass.")
            if sheet == "a3_full":
                warn.append("~ Edge-to-edge print: reads rely on the 'ink' step; a white margin is easier.")
            lines += warn or ["Looks fine on paper. Generate and test to confirm."]
            txt = "\n".join(lines)
        except (ValueError, ZeroDivisionError):
            txt = "(fill in valid numbers)"
        self.expect_txt.configure(state="normal")
        self.expect_txt.delete("1.0", "end")
        self.expect_txt.insert("1.0", txt)
        self.expect_txt.configure(state="disabled")

    def _generate(self):
        if self.gen_worker.busy():
            return
        try:
            V = self.gv
            if V["new_seed"].get() == "1":
                V["seed"].set(str(random.randint(1, 99999)))
            spec = dict(out=V["out"].get(), width=int(self._f("width")), height=int(self._f("height")),
                        hfov=self._f("hfov"), fps=int(self._f("fps")), alt=self._f("alt"), speed=self._f("speed"),
                        duration=self._f("duration"), offset=self._f("offset"), wobble=self._f("wobble"),
                        exposure=self._f("exposure"), vib=self._f("vib"), rs=self._f("rs"),
                        lux=LIGHTS[V["light"].get()], max_gain=self._f("max_gain"),
                        colour=COLOUR_OUT_LABELS.get(V["colour"].get(), "bgr"),
                        sheet=SHEETS[V["sheet"].get()], qr_size=self._f("qr_size"), payload=V["payload"].get(),
                        seed=int(self._f("seed")), ground=V["ground"].get(), ground_dir=V["ground_dir"].get() or None)
            if spec["alt"] <= 0 or spec["fps"] <= 0:
                raise ValueError("altitude and fps must be positive")
        except (ValueError, KeyError) as e:
            messagebox.showerror("Settings", f"Check the numbers: {e}")
            return
        self.gen_btn.configure(state="disabled")
        self.gen_stop.configure(state="normal")
        self.gen_status.configure(text="Generating...")
        self.gen_prog.configure(value=0)
        self.gen_worker.start(lambda w: make_flight_video(spec, progress=w.progress, stop=w.stopped,
                                                          preview=w.preview))

    def _gen_msg(self, kind, data):
        if kind == "progress":
            i, n = data
            self.gen_prog.configure(maximum=n, value=i)
            self.gen_status.configure(text=f"Rendering frame {i}/{n}")
        elif kind == "preview":
            self._gen_img = to_photo(data, 500, 330)
            self.gen_preview.configure(image=self._gen_img, text="")
        elif kind == "done":
            r = data
            self.last_video = r["out"]
            self.gen_btn.configure(state="normal")
            self.gen_stop.configure(state="disabled")
            self.gen_open.configure(state="normal")
            self.gen_totest.configure(state="normal")
            self._show_best_generated(r)
            self.gen_status.configure(text=("Stopped early. " if r["stopped"] else "Done. ") +
                                      f"{r['frames']} frames ({r['seconds']:.1f} s), QR code '{r['payload']}', "
                                      f"QR fully in view for {r['in_view']} frames. Saved {os.path.basename(r['out'])}")
        elif kind == "error":
            self.gen_btn.configure(state="normal")
            self.gen_stop.configure(state="disabled")
            self.gen_status.configure(text="Error.")
            messagebox.showerror("Generate", data)

    def _show_best_generated(self, r):
        """After generating, show the frame where the QR is most centred in view."""
        try:
            import csv as _csv
            with open(r["labels"]) as f:
                rows = [int(x["inside"]) for x in _csv.DictReader(f)]
            idx = [i for i, v in enumerate(rows) if v]
            if not idx:
                return
            cap = cv2.VideoCapture(r["out"])
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx[len(idx) // 2])
            ok, frame = cap.read()
            cap.release()
            if ok:
                self._gen_img = to_photo(frame, 500, 330)
                self.gen_preview.configure(image=self._gen_img, text="")
        except Exception:
            pass

    def _send_to_test(self):
        if self.last_video:
            self.tv["video"].set(self.last_video)
            self.nb.select(self.test_tab)

    # ===================================================================================== TEST
    def _build_test(self):
        t = self.test_tab
        V = self.tv = {k: tk.StringVar(value=v) for k, v in dict(
            video="", expect="", methods=list(METHOD_SETS)[0], colour=list(COLOR_MODES)[0],
            two_digits="1", needed="3", save="0", live="1", mode="view", speed="1x",
            upscale="1.0", crop_txt="none", marks_txt="0 marks").items()}
        self.colour_labels = {v: k for k, v in COLOR_MODES.items()}   # description -> key
        V["colour"].set(COLOR_MODES["luma"])

        # ---------------- row 1: the file
        top = ttk.LabelFrame(t, text="Video to test (generated, or your own real footage)")
        top.pack(fill="x", padx=4, pady=(4, 2))
        row = ttk.Frame(top)
        row.pack(fill="x", padx=6, pady=4)
        ttk.Entry(row, textvariable=V["video"]).pack(side="left", fill="x", expand=True)
        ttk.Button(row, text="Browse...", command=self._pick_video).pack(side="left", padx=4)
        opts = ttk.Frame(top)
        opts.pack(fill="x", padx=6, pady=(0, 6))
        ttk.Label(opts, text="Expected code").pack(side="left")
        ttk.Entry(opts, textvariable=V["expect"], width=6).pack(side="left", padx=(4, 12))
        ttk.Label(opts, text="Reader").pack(side="left")
        ttk.Combobox(opts, textvariable=V["methods"], values=list(METHOD_SETS), state="readonly",
                     width=28).pack(side="left", padx=(4, 12))
        ttk.Label(opts, text="Colour").pack(side="left")
        ttk.Combobox(opts, textvariable=V["colour"], values=list(COLOR_MODES.values()), state="readonly",
                     width=34).pack(side="left", padx=(4, 12))
        ttk.Checkbutton(opts, text="2-digit only", variable=V["two_digits"],
                        onvalue="1", offvalue="0").pack(side="left", padx=(0, 10))
        ttk.Label(opts, text="Reads needed").pack(side="left")
        ttk.Spinbox(opts, from_=1, to=10, textvariable=V["needed"], width=4).pack(side="left", padx=(4, 12))
        ttk.Checkbutton(opts, text="Save annotated copy", variable=V["save"],
                        onvalue="1", offvalue="0").pack(side="left", padx=(0, 10))
        ttk.Checkbutton(opts, text="Live preview", variable=V["live"],
                        onvalue="1", offvalue="0").pack(side="left")

        btns = ttk.Frame(t)
        btns.pack(fill="x", padx=4)
        self.test_btn = ttk.Button(btns, text="Run test", command=self._run_test)
        self.test_btn.pack(side="left", padx=(6, 4))
        self.cmp_btn = ttk.Button(btns, text="Compare colours", command=self._compare_colours)
        self.cmp_btn.pack(side="left", padx=4)
        self.test_stop = ttk.Button(btns, text="Stop", state="disabled",
                                    command=lambda: self.test_worker.stop_ev.set())
        self.test_stop.pack(side="left", padx=4)
        self.test_open = ttk.Button(btns, text="Open annotated video", state="disabled",
                                    command=lambda: open_path(self.annotated))
        self.test_open.pack(side="left", padx=4)
        self.test_prog = ttk.Progressbar(btns, mode="determinate")
        self.test_prog.pack(side="left", fill="x", expand=True, padx=8)

        # ---------------- row 2: preview + player on the left, results on the right
        body = ttk.Frame(t)
        body.pack(fill="both", expand=True, padx=4, pady=4)
        body.columnconfigure(1, weight=1)
        body.rowconfigure(0, weight=1)
        left = ttk.Frame(body)
        left.grid(row=0, column=0, sticky="nw")
        self.pv = PreviewCanvas(left, 548, 366, on_box=self._on_box)
        self.pv.c.pack()

        play = ttk.Frame(left)
        play.pack(fill="x", pady=(4, 0))
        for txt, cmd, wd in (("|<", lambda: self._seek(0), 3), ("<<", lambda: self._step(-10), 3),
                             ("<", lambda: self._step(-1), 3)):
            ttk.Button(play, text=txt, width=wd, command=cmd).pack(side="left", padx=1)
        self.play_btn = ttk.Button(play, text="Play", width=7, command=self._play_toggle)
        self.play_btn.pack(side="left", padx=3)
        for txt, cmd, wd in ((">", lambda: self._step(1), 3), (">>", lambda: self._step(10), 3),
                             (">|", lambda: self._seek(10 ** 9), 3)):
            ttk.Button(play, text=txt, width=wd, command=cmd).pack(side="left", padx=1)
        ttk.Label(play, text="  speed").pack(side="left")
        for s in SPEEDS:
            ttk.Radiobutton(play, text=s, value=s, variable=V["speed"],
                            style="Toggle.TRadiobutton").pack(side="left")
        self.pos_lbl = ttk.Label(play, text="  frame -/-")
        self.pos_lbl.pack(side="left", padx=(8, 0))

        modes = ttk.Frame(left)
        modes.pack(fill="x", pady=(4, 0))
        for txt, val in (("View", "view"), ("Set crop", "crop"), ("Mark QR", "mark")):
            ttk.Radiobutton(modes, text=txt, value=val, variable=V["mode"],
                            style="Toggle.TRadiobutton", command=self._mode_changed).pack(side="left")
        ttk.Button(modes, text="Auto-trim", width=9, command=self._auto_trim).pack(side="left", padx=(8, 2))
        ttk.Button(modes, text="Clear crop", width=10, command=self._clear_crop).pack(side="left", padx=2)
        ttk.Label(modes, text="  upscale").pack(side="left")
        ttk.Combobox(modes, textvariable=V["upscale"], values=["1.0", "1.5", "2.0", "3.0"],
                     state="readonly", width=4).pack(side="left", padx=2)
        self.crop_lbl = ttk.Label(modes, textvariable=V["crop_txt"], foreground="#666")
        self.crop_lbl.pack(side="left", padx=(8, 0))

        res = ttk.Frame(body)
        res.grid(row=0, column=1, sticky="nsew", padx=(10, 0))
        self.verdict = ttk.Label(res, text="", style="Verdict.TLabel", wraplength=600)
        self.verdict.pack(anchor="w")
        self.res_txt = tk.Text(res, height=10, wrap="word", relief="groove", font=("Consolas", 9))
        self.res_txt.pack(fill="both", expand=True, pady=(4, 4))
        mk = ttk.LabelFrame(res, text="Marks: your own ground truth (drag a box in 'Mark QR' mode)")
        mk.pack(fill="x")
        mrow = ttk.Frame(mk)
        mrow.pack(fill="x", padx=6, pady=5)
        ttk.Label(mrow, textvariable=V["marks_txt"], width=10).pack(side="left")
        ttk.Button(mrow, text="Delete this one", command=self._del_mark).pack(side="left", padx=2)
        ttk.Button(mrow, text="Clear all", command=self._clear_marks).pack(side="left", padx=2)
        self.brute_btn = ttk.Button(mrow, text="Try hard on marks", command=self._try_hard)
        self.brute_btn.pack(side="left", padx=(10, 2))
        self.calib_btn = ttk.Button(mrow, text="Fit ROI gate", command=self._calibrate)
        self.calib_btn.pack(side="left", padx=2)
        self.recon_btn = ttk.Button(mrow, text="Reconstruct this frame", command=self._reconstruct)
        self.recon_btn.pack(side="left", padx=(10, 2))
        ttk.Label(mk, text="Try hard = full brute-force sweep on the marked crop: did the frame hold a "
                           "readable code at all?\nFit ROI gate = fit the 'where to look' thresholds to your "
                           "marks and save them for the Pi.\nReconstruct = match this frame's box against all "
                           "100 possible codes (works on blur no normal decoder can read).",
                  foreground="#666", justify="left").pack(anchor="w", padx=6, pady=(0, 4))

        # ---------------- row 3: timeline
        ttk.Label(t, text="Timeline:  green = QR read   red = QR present but not read   grey = QR absent   "
                          "orange ticks = your marks   blue = code accepted   black = where you are",
                  foreground="#555").pack(anchor="w", padx=8)
        self.timeline = tk.Canvas(t, height=52, background="#f4f4f4", highlightthickness=1,
                                  highlightbackground="#bbb")
        self.timeline.pack(fill="x", padx=8, pady=(2, 8))
        self.timeline.bind("<Configure>", lambda e: self._draw_timeline())
        # a click jumps there AND decodes that frame; dragging just scrubs (decoding every
        # frame of a drag would stall the window)
        self.timeline.bind("<Button-1>", lambda e: self._timeline_click(e, decode=True))
        self.timeline.bind("<B1-Motion>", lambda e: self._timeline_click(e, decode=False))

        self.test_worker = Worker(self.root, self._test_msg)
        self.last_result = None
        self.annotated = None
        self.job = None
        self.marks = {}
        self._pm = None                  # prior matcher, built once on first use
        self._boxes = None               # cached interpolation of the marks
        self.crop = None
        self.play_cap = None
        self.play_path = None
        self.playing = False
        self.cur_idx = 0
        self.nframes = 0
        self.fps = 30.0
        self.raw_frame = None
        self._tick_id = None
        V["video"].trace_add("write", lambda *a: self._video_changed())
        V["upscale"].trace_add("write", lambda *a: self._show_current())
        V["colour"].trace_add("write", lambda *a: self._show_current())

    # ------------------------------------------------------------------ video / frames
    def _pick_video(self):
        p = filedialog.askopenfilename(filetypes=[("Videos", "*.mp4 *.avi *.mov *.mkv *.h264"), ("All files", "*.*")])
        if p:
            self.tv["video"].set(p)

    def _video_changed(self):
        path = self.tv["video"].get()
        self._pause()
        if self.play_cap:
            self.play_cap.release()
            self.play_cap = None
        self.play_path = None
        self.last_result = None
        self.cur_idx = 0
        _, payload = load_labels(path)
        if payload:
            self.tv["expect"].set(payload)
        self.marks = load_marks(path) if os.path.exists(path) else {}
        self._marks_changed(save=False)
        if os.path.exists(path):
            frame, fps, n = read_frame(path, 0)
            self.fps, self.nframes, self.raw_frame = fps, n, frame
            self._show_current()
        else:
            self.nframes = 0
            self.pv.set_frame(None)
        self._draw_timeline()

    def _ensure_cap(self):
        path = self.tv["video"].get()
        if self.play_cap is None or self.play_path != path:
            if self.play_cap:
                self.play_cap.release()
            self.play_cap = cv2.VideoCapture(path)
            self.play_path = path
            self._cap_pos = -1       # -1 = nothing consumed yet, so frame 0 is the next read()
        return self.play_cap

    def _grab(self, idx):
        """Raw frame `idx`, reading sequentially where possible (seeking is slow)."""
        cap = self._ensure_cap()
        if not cap or not cap.isOpened():
            return None
        if idx == getattr(self, "_cap_pos", -99):
            return self.raw_frame
        if 0 < idx - getattr(self, "_cap_pos", -99) <= 8:
            for _ in range(idx - self._cap_pos - 1):
                cap.grab()
        else:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok:
            return None
        self._cap_pos = idx
        return frame

    def _f_colour(self):
        return self.colour_labels.get(self.tv["colour"].get(), "luma")

    def _f_upscale(self):
        try:
            return float(self.tv["upscale"].get())
        except ValueError:
            return 1.0

    def _ghost_for(self, idx, proc_shape):
        """The marked box (interpolated between marks) in processed-frame pixels."""
        if not self.marks:
            return None
        if self._boxes is None:          # cached: playback asks for this on every frame
            _, self._boxes = marks_to_inside(self.marks, max(self.nframes, max(self.marks) + 1))
        if idx >= len(self._boxes) or self._boxes[idx] is None:
            return None
        return box_to_proc(self._boxes[idx], proc_shape, self.crop)

    def _show_current(self, decode=False):
        if self.raw_frame is None:
            return
        idx = self.cur_idx
        mode = self.tv["mode"].get()
        if mode == "crop":
            # the crop is dragged on the FULL frame, so show it uncropped
            self.pv.set_frame(self.raw_frame, self.crop)
        else:
            proc = prep_frame(self.raw_frame, self.crop, self._f_upscale())
            hits = []
            if decode and not self.playing:
                vis, hits = frame_at(self.tv["video"].get(), idx, METHOD_SETS[self.tv["methods"].get()],
                                     self._f_colour(), self.crop, self._f_upscale(),
                                     self._ghost_for(idx, proc.shape))
                if vis is not None:
                    self.pv.set_frame(vis, None)
                    self._update_pos()
                    return
            stored = None
            if self.last_result and idx < len(self.last_result["frames_list"]):
                stored = self.last_result["frames_list"][idx]
            fake = []
            if stored and stored["corners"]:
                class _H:
                    pass
                h = _H()
                h.text, h.corners, h.method = stored["text"], np.array(stored["corners"], np.float32), stored["method"]
                fake = [h]
            vis = draw_overlay(proc, fake, idx, self.fps,
                               self.last_result["accepted"] if self.last_result else None,
                               self._ghost_for(idx, proc.shape))
            self.pv.set_frame(vis, None)
        self._update_pos()

    def _update_pos(self):
        self.pos_lbl.configure(text=f"  frame {self.cur_idx}/{max(self.nframes - 1, 0)}"
                                    f"   t={self.cur_idx / max(self.fps, 1e-6):.2f}s")
        self._draw_timeline(marker=self.cur_idx)

    # ------------------------------------------------------------------ playback
    def _play_toggle(self):
        if self.playing:
            self._pause()
        else:
            if self.nframes and self.cur_idx >= self.nframes - 1:
                self._seek(0)                 # at the end: rewind and show frame 0
            self.playing = True
            self.play_btn.configure(text="Pause")
            self._play_base, self._play_t0 = self.cur_idx, time.perf_counter()
            self._tick()

    def _pause(self):
        self.playing = False
        if hasattr(self, "play_btn"):
            self.play_btn.configure(text="Play")
        if self._tick_id:
            try:
                self.root.after_cancel(self._tick_id)
            except Exception:
                pass
            self._tick_id = None

    def _tick(self):
        if not self.playing:
            return
        mult = float(self.tv["speed"].get().rstrip("x"))
        target = self._play_base + int((time.perf_counter() - self._play_t0) * self.fps * mult)
        if self.nframes and target >= self.nframes - 1:
            target = self.nframes - 1
            self._pause()
        if target != self.cur_idx:
            f = self._grab(target)
            if f is None:
                self._pause()
            else:
                self.raw_frame, self.cur_idx = f, target
                self._show_current()
        self._tick_id = self.root.after(16, self._tick) if self.playing else None

    def _seek(self, idx):
        self._pause()
        if not self.nframes:
            return
        idx = max(0, min(int(idx), self.nframes - 1))
        f = self._grab(idx)
        if f is not None:
            self.raw_frame, self.cur_idx = f, idx
            self._show_current()

    def _step(self, d):
        self._seek(self.cur_idx + d)

    # ------------------------------------------------------------------ crop & marks
    def _mode_changed(self):
        self.pv.set_mode(self.tv["mode"].get())
        self._show_current()

    def _on_box(self, frac, mode):
        if mode == "crop":
            self.crop = tuple(round(float(v), 4) for v in frac)
            self.tv["crop_txt"].set("crop " + ",".join(f"{v:.2f}" for v in self.crop))
            self._show_current()
        elif mode == "mark":
            # the box is in the SHOWN (cropped) image; store it against the original frame
            if self.crop:
                cx0, cy0, cx1, cy1 = self.crop
                w, h = cx1 - cx0, cy1 - cy0
                frac = (cx0 + frac[0] * w, cy0 + frac[1] * h, cx0 + frac[2] * w, cy0 + frac[3] * h)
            self.marks[self.cur_idx] = tuple(round(float(v), 5) for v in frac)
            self._marks_changed()
            self._show_current()

    def _clear_crop(self):
        self.crop = None
        self.tv["crop_txt"].set("none")
        self._show_current()

    def _auto_trim(self):
        if self.raw_frame is None:
            return
        b = auto_trim_box(self.raw_frame)
        # a box covering (almost) the whole frame means there was no border to trim
        if not b or (b[2] - b[0] > 0.98 and b[3] - b[1] > 0.98):
            messagebox.showinfo("Auto-trim", "No uniform border found on this frame - it already "
                                             "looks like full-frame footage.\n\nIf this is a screen "
                                             "recording with window edges or UI around the video, "
                                             "drag the crop by hand in 'Set crop' mode.")
            return
        self.crop = tuple(round(float(v), 4) for v in b)
        self.tv["crop_txt"].set("crop " + ",".join(f"{v:.2f}" for v in self.crop))
        self.tv["mode"].set("crop")
        self._mode_changed()

    def _marks_changed(self, save=True):
        self._boxes = None
        self.tv["marks_txt"].set(f"{len(self.marks)} mark" + ("" if len(self.marks) == 1 else "s"))
        if save and self.tv["video"].get():
            try:
                save_marks(self.tv["video"].get(), self.marks, self.crop)
            except OSError as e:
                messagebox.showerror("Marks", f"Couldn't save marks: {e}")
        has = bool(self.marks)
        for b in (self.brute_btn, self.calib_btn, self.recon_btn):
            b.configure(state="normal" if has else "disabled")
        self._draw_timeline(marker=self.cur_idx)

    def _del_mark(self):
        if self.marks.pop(self.cur_idx, None) is not None:
            self._marks_changed()
            self._show_current()

    def _clear_marks(self):
        if self.marks and messagebox.askyesno("Marks", f"Delete all {len(self.marks)} marks?"):
            self.marks = {}
            self._marks_changed()
            self._show_current()

    # ------------------------------------------------------------------ jobs
    def _busy_ui(self, on):
        for b in (self.test_btn, self.cmp_btn, self.brute_btn, self.calib_btn, self.recon_btn):
            b.configure(state="disabled" if on else "normal")
        self.test_stop.configure(state="normal" if on else "disabled")
        if not on:
            self._marks_changed(save=False)

    def _run_test(self):
        if self.test_worker.busy():
            return
        path = self.tv["video"].get()
        if not os.path.exists(path):
            messagebox.showerror("Test", "Pick a video file first.")
            return
        self._pause()
        V = self.tv
        save = os.path.splitext(path)[0] + "_checked.mp4" if V["save"].get() == "1" else None
        self.annotated = save
        kw = dict(methods=METHOD_SETS[V["methods"].get()],
                  pattern=r"^\d{2}$" if V["two_digits"].get() == "1" else "",
                  needed=int(V["needed"].get() or 3), expect=V["expect"].get(), save=save,
                  color_mode=self._f_colour(), crop=self.crop, upscale=self._f_upscale())
        self.job = "test"
        self._busy_ui(True)
        self.test_open.configure(state="disabled")
        self.verdict.configure(text="Testing...", foreground="#333")
        self.res_txt.delete("1.0", "end")
        self.last_result = None
        self._draw_timeline()
        live = V["live"].get() == "1"
        self.test_worker.start(lambda w: analyze_video(path, progress=w.progress, stop=w.stopped,
                                                       preview=w.preview if live else None, **kw))

    def _compare_colours(self):
        if self.test_worker.busy():
            return
        path = self.tv["video"].get()
        if not os.path.exists(path):
            messagebox.showerror("Compare", "Pick a video file first.")
            return
        self._pause()
        V = self.tv
        self.job = "colours"
        self._busy_ui(True)
        self.verdict.configure(text="Running the test once per colour mode...", foreground="#333")
        self.res_txt.delete("1.0", "end")
        kw = dict(methods=METHOD_SETS[V["methods"].get()],
                  pattern=r"^\d{2}$" if V["two_digits"].get() == "1" else "",
                  needed=int(V["needed"].get() or 3), expect=V["expect"].get(),
                  crop=self.crop, upscale=self._f_upscale())
        self.test_worker.start(lambda w: compare_colours(path, progress=w.progress,
                                                         stop=w.stopped, **kw))

    def _reconstruct(self):
        """Match the marked box on THIS frame against every possible code and show the working."""
        if self.test_worker.busy() or self.raw_frame is None:
            return
        self._pause()
        idx = self.cur_idx
        if self._boxes is None and self.marks:
            _, self._boxes = marks_to_inside(self.marks, max(self.nframes, max(self.marks) + 1))
        box = self.marks.get(idx) or (self._boxes[idx] if self._boxes and idx < len(self._boxes) else None)
        if box is None:
            messagebox.showinfo("Reconstruct", "Mark the QR on this frame first (Mark QR mode, drag a box round "
                                               "it), or move to a frame between two marks.")
            return
        h, w = self.raw_frame.shape[:2]
        mx, my = 0.25 * (box[2] - box[0]) * w, 0.25 * (box[3] - box[1]) * h
        x0, y0 = int(max(0, box[0] * w - mx)), int(max(0, box[1] * h - my))
        x1, y1 = int(min(w, box[2] * w + mx)), int(min(h, box[3] * h + my))
        gray = to_gray(self.raw_frame[y0:y1, x0:x1].copy(), self._f_colour())
        self.job = "recon"
        self._busy_ui(True)
        self.verdict.configure(text="Matching against all possible codes...", foreground="#333")
        self.res_txt.delete("1.0", "end")

        def job(w_):
            from reconstruct import PriorMatcher, render_report
            if self._pm is None:
                self._pm = PriorMatcher()
            r = self._pm.match(gray)
            return (r, render_report(r) if r else None, idx)
        self.test_worker.start(job)

    def _recon_done(self, data):
        r, img, idx = data
        if r is None:
            self.verdict.configure(text="No dark square found in the box: nothing to match.",
                                   foreground="#c0392b")
            return
        ok = r["score"] >= 0.60 and r["margin"] >= 0.10
        self.verdict.configure(
            text=(f"Reconstructed: code {r['text']}" if ok else
                  f"Best guess {r['text']}, NOT confident - don't trust it"),
            foreground="#1a7f37" if ok else "#b8860b")
        self.res_txt.delete("1.0", "end")
        self.res_txt.insert("1.0", (
            f"Frame {idx}\n"
            f"Best match:  '{r['text']}'   score {r['score']:.2f}\n"
            f"Runner-up:   '{r['runner_up']}'   score {r['runner_score']:.2f}\n"
            f"Margin:      {r['margin']:.2f}   (needs >= 0.10, and score >= 0.60)\n"
            f"Matched as:  QR v{r['version']}, error correction {r['ecc']}, mask {r['mask']}, "
            f"{r['mode']} mode, blur {r['sigma']:.2f} module\n\n"
            "How to read the picture: left = what the camera saw, warped upright; then the best\n"
            "candidate blurred to the same softness; then the clean code it believes is there;\n"
            "right = where they disagree (bright = bad). Few bright spots = a convincing match.\n\n"
            "It can only answer with one of the 100 two-digit codes it was given. A code in some\n"
            "other format will simply not match (low score), it will not produce a confident wrong one."))
        self.pv.set_frame(img, None)

    def _try_hard(self):
        if self.test_worker.busy() or not self.marks:
            return
        self._pause()
        self.job = "brute"
        self._busy_ui(True)
        self.verdict.configure(text="Brute forcing the marked frames...", foreground="#333")
        self.res_txt.delete("1.0", "end")
        pat = r"^\d{2}$" if self.tv["two_digits"].get() == "1" else None
        path, marks = self.tv["video"].get(), dict(self.marks)
        cm, crop, up = self._f_colour(), self.crop, self._f_upscale()
        fast = None
        if self.last_result and self.last_result["path"] == path:
            fast = {f["frame"] for f in self.last_result["frames_list"] if f["text"]}
        self.test_worker.start(lambda w: brute_force_marks(path, marks, pat, cm, crop, up,
                                                           fast_read=fast, progress=w.progress,
                                                           stop=w.stopped))

    def _calibrate(self):
        if self.test_worker.busy() or not self.marks:
            return
        self._pause()
        self.job = "calib"
        self._busy_ui(True)
        self.verdict.configure(text="Fitting the ROI gate to your marks...", foreground="#333")
        self.res_txt.delete("1.0", "end")
        path, marks = self.tv["video"].get(), dict(self.marks)
        cm, crop, up = self._f_colour(), self.crop, self._f_upscale()
        self.test_worker.start(lambda w: calibrate_from_marks(path, marks, cm, crop, up,
                                                              progress=w.progress, stop=w.stopped))

    def _test_msg(self, kind, data):
        if kind == "progress":
            i, n = data
            self.test_prog.configure(maximum=max(n, i, 1), value=i)
        elif kind == "preview":
            self.pv.set_frame(data, None)
        elif kind == "error":
            self._busy_ui(False)
            self.verdict.configure(text="Error", foreground="#c0392b")
            messagebox.showerror("Test", data)
        elif kind == "done":
            self._busy_ui(False)
            if self.job == "test":
                self._test_done(data)
            elif self.job == "brute":
                self._brute_done(data)
            elif self.job == "colours":
                self._colours_done(data)
            elif self.job == "recon":
                self._recon_done(data)
            else:
                self._calib_done(data)

    def _test_done(self, r):
        self.last_result = r
        if self.annotated and os.path.exists(self.annotated):
            self.test_open.configure(state="normal")
        if r["accepted"] and r["correct"] is not False:
            self.verdict.configure(text=f"READ: code {r['accepted']} at {r['accepted_t']:.2f} s",
                                   foreground="#1a7f37")
        elif r["accepted"]:
            self.verdict.configure(text=f"WRONG CODE: read {r['accepted']}, expected {r['expect']}",
                                   foreground="#c0392b")
        else:
            self.verdict.configure(text="NOT READ: no code accepted", foreground="#c0392b")
        self.res_txt.delete("1.0", "end")
        tip = ("\n\nTip: click the timeline to jump to a frame, Play to watch it, and 'Mark QR' to "
               "box the code on a red frame. Then 'Try hard on marks'.")
        self.res_txt.insert("1.0", summary_text(r) + tip)
        if r.get("accept_img") is not None:
            self.pv.set_frame(r["accept_img"], None)
        self._draw_timeline(marker=self.cur_idx)

    def _colours_done(self, rows):
        if not rows:
            self.verdict.configure(text="No colour modes ran.", foreground="#c0392b")
            return
        best = rows[0]
        got = best["read_in_view"] if best["read_in_view"] is not None else best["reads"]
        tot = best["in_view"] if best["in_view"] is not None else best["frames"]
        self.verdict.configure(text=f"Best colour mode: {best['mode']} ({got}/{tot} frames read)",
                               foreground="#1a7f37")
        self.res_txt.delete("1.0", "end")
        self.res_txt.insert("1.0", colour_text(rows))
        self.tv["colour"].set(COLOR_MODES[best["mode"]])

    def _brute_done(self, res):
        got = res["n_read"]
        if res.get("know_fast") and res["n_rescued"]:
            self.verdict.configure(text=f"Fast pipeline missed {res['n_rescued']} readable frames "
                                        f"(code {', '.join(res['codes'])})", foreground="#b8860b")
        elif got:
            self.verdict.configure(text=f"Readable after all: {got}/{res['n']} marked frames "
                                        f"(code {', '.join(res['codes'])})", foreground="#1a7f37")
        else:
            self.verdict.configure(text=f"Not readable: 0/{res['n']} marked frames, even brute forced",
                                   foreground="#c0392b")
        self.res_txt.delete("1.0", "end")
        self.res_txt.insert("1.0", brute_text(res))
        rep = next((r for r in res["reports"] if r["text"]), None) or (res["reports"] or [None])[0]
        if rep is not None and rep.get("crop") is not None:
            self.pv.set_frame(rep["crop"], None)

    def _calib_done(self, data):
        params, rep = data
        self.verdict.configure(text=f"ROI gate fitted: finds the QR in {100 * rep['after_hit']:.0f}% of "
                                    f"marked frames (was {100 * rep['before_hit']:.0f}%)",
                               foreground="#1a7f37" if rep["after_hit"] >= rep["before_hit"] else "#c0392b")
        self.res_txt.delete("1.0", "end")
        self.res_txt.insert("1.0", calib_text(params, rep))

    # ------------------------------------------------------------------ timeline
    def _timeline_click(self, ev, decode=False):
        if self.test_worker.busy() or not self.nframes:
            return
        n = self.nframes
        idx = min(n - 1, max(0, int(ev.x / max(self.timeline.winfo_width(), 1) * n)))
        self._seek(idx)
        if decode and self.tv["mode"].get() != "crop":
            self._show_current(decode=True)

    def _draw_timeline(self, marker=None):
        c = self.timeline
        c.delete("all")
        W, H = max(c.winfo_width(), 10), max(c.winfo_height(), 10)
        r = self.last_result
        n = len(r["frames_list"]) if r and r["frames_list"] else self.nframes
        if not n:
            return
        top, bot = 12, H - 16
        if r and r["frames_list"]:
            for i, f in enumerate(r["frames_list"]):
                x0, x1 = i * W / n, (i + 1) * W / n
                if f["text"]:
                    col = "#2ea043" if (not r["expect"] or f["text"] == r["expect"]) else "#8e44ad"
                elif f["inside"]:
                    col = "#e5534b"
                elif f["inside"] == 0:
                    col = "#d0d0d0"
                else:
                    col = "#ececec"
                c.create_rectangle(x0, top, max(x1, x0 + 1), bot, fill=col, outline="")
        else:
            c.create_rectangle(0, top, W, bot, fill="#e8e8e8", outline="")
            if self.marks:
                inside, _ = marks_to_inside(self.marks, n)
                for i, v in enumerate(inside):
                    if v:
                        c.create_rectangle(i * W / n, top, max((i + 1) * W / n, i * W / n + 1), bot,
                                           fill="#f0c36d", outline="")
        for k in self.marks:
            if 0 <= k < n:
                x = (k + 0.5) * W / n
                c.create_line(x, 2, x, top + 4, fill="#e8820c", width=3)
        if r and r["accepted_frame"] is not None:
            x = (r["accepted_frame"] + 0.5) * W / n
            c.create_line(x, top - 4, x, bot, fill="#1f6feb", width=3)
        if marker is not None and 0 <= marker < n:
            x = (marker + 0.5) * W / n
            c.create_line(x, top - 6, x, bot + 4, fill="#000", width=2)
        c.create_text(4, H - 2, text="0 s", anchor="sw", fill="#555", font=("Segoe UI", 8))
        c.create_text(W - 4, H - 2, text=f"{n / max(self.fps, 1e-6):.1f} s", anchor="se",
                      fill="#555", font=("Segoe UI", 8))


def main():
    root = tk.Tk()
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()
