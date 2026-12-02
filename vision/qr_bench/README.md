# Drona QR test bench

Synthetic drone footage of a QR on the ground, with the real-world problems
(vibration, motion blur, rolling-shutter jello, glare, bad exposure, noise,
compression), plus the decode pipeline that will actually fly and a benchmark
that tells you how often it reads the code and how fast.

Everything runs on Windows. No drone, no Ubuntu, no Gazebo.

## The app (easiest way)

After the one-time setup below, **double-click `run_app.bat`** (or run `python app.py`).

- **Tab 1, Generate flight video:** pick the camera, then set altitude, speed, video length, light,
  vibration and how the QR is printed. The "What to expect" box updates live: QR size in pixels,
  motion/vibration blur, how long the QR stays in view, plus warnings. Press **Generate video**,
  then **Test this video ->**.
- **Tab 2, Test a video:** pick any video (generated, or real footage from a pole, phone or the Pi)
  and press **Run test**. You get READ / NOT READ, when the code was accepted, the read rate, and
  decode speed. The timeline shows green where it read the QR and red where the QR was in view but
  not read. **Click the timeline to see any frame.** Tick *Save annotated copy* for a video with
  the detections drawn on.
  - **Play it back:** play/pause, step a frame or ten, jump to either end, and 0.25x / 0.5x / 1x /
    2x / 3x / 4x. Playback is independent of decode speed, so changing the reader doesn't change
    how fast the video plays.
  - **Colour:** which single channel the decoder works on - luma (default), luma from an RGB
    source (channels swapped), or the blue / green / red channel on its own. **Compare colours**
    runs the whole test once per mode and ranks them.
  - **Set crop:** drag a box on the frame. Use it on a screen recording, where the player window
    and desktop sit around the real footage - that bright junk competes with the paper for the
    decoder's attention. **Auto-trim** guesses the borders for you. Crops are stored as fractions,
    so they survive a change of resolution. Note a crop also narrows the field of view, so only
    crop away what isn't footage.
  - **Mark QR:** drag a box round the code on any frame. See the next section for what that does.

The same test without the window:
```powershell
python video_test.py my_footage.mp4
python video_test.py screen_rec.mp4 --crop 0.12,0.08,0.88,0.92 --colour green
python video_test.py my_footage.mp4 --compare-colours
python video_test.py my_footage.mp4 --brute        # uses the marks you drew in the app
python video_test.py my_footage.mp4 --calibrate
```

## Marking the QR by hand: what it does and doesn't do

Drawing a box **cannot** teach the decoder to read a code it can't resolve. zxing either recovers
the modules or it doesn't, and a box adds no pixels. What marks genuinely buy you:

1. **Ground truth on real footage.** Generated videos come with a labels file, so the app knows
   which frames held the QR. Real footage has nothing, so "read in 40% of frames" is meaningless -
   40% of *what*? Mark the code every 15-20 frames and the app fills in the frames between
   (interpolating the box), so the read rate is measured against frames where the QR really was
   there. Marks are saved next to the video as `<video>_marks.json`.
2. **Try hard on marks.** The full brute-force sweep on that one crop, with no flight time limit:
   every colour channel, several upscales, a dozen enhancements, a deskew, and zxing's other
   binarizers and its `is_pure` path, which the flight ladder never touches. Roughly 1-2 s a frame.
   - It reads -> the frame **was** readable and the fast pipeline missed it. The report names the
     exact recipe that cracked it, and says `[fast: MISSED]` so you know it's a real gap.
   - It fails -> the information is not in those pixels. No decoder change helps; fly lower,
     print bigger, shorten the shutter, or damp the mount. The report prints px/module,
     contrast and sharpness so you can see which of those it is.
3. **Fit ROI gate.** `paper_rois()` is the cheap gate that decides *where* the slow steps may look,
   and it has thresholds. Your marks are positive examples, empty frames are negatives, and the app
   fits the thresholds by coordinate descent: maximise "found the real QR", penalise junk proposals
   (which cost decode time). It saves to `roi_tuning.json`, which `decoder.py` loads automatically -
   on the Pi too. **This is the only part that really learns from your boxes**, and it changes where
   the decoder looks, never what zxing can decode.

A worked example from a test run here: fitting moved `bright_frac` 0.6 -> 0.8 and
`ink_contrast_rel` 0.3 -> 0.42, which kept the QR found in 100% of marked frames while dropping
junk proposals from 1.5 to 0.2 per empty frame. That is decode time saved on every empty frame.

## Reconstructing blurred or foggy codes (prior match)

A normal decoder reads blind, and once blur smears neighbouring modules together it fails. Our
code is only 2 digits, so there are just **100 possible QR codes**, and `reconstruct.py` knows all
of them. It finds the code in the picture, warps it upright, averages the pixels inside each of
the 21x21 modules, and compares that soft grid against every candidate, each one blurred by
several amounts so the comparison allows for the blur in the image. The best fit wins, but only
if it beats the runner-up by a clear margin. It can read images too soft for any blind decoder
because it uses what we already know about the answer.

**Use it three ways**
- **In the app:** mark the QR on a frame (Mark QR), then **Reconstruct this frame**. You get four
  panels: what the camera saw, the best candidate blurred to match, the clean code it believes is
  there, and where they disagree.
- **In the flight pipeline:** pick the reader *Default + prior match (2-digit codes)*, or add
  `match` to the methods list. It runs last, only after every other step failed on a bright
  patch, so frames that already read cost nothing extra.
- **From the terminal:** `python reconstruct.py crop.png --out report.png`, or on a video frame:
  `python reconstruct.py footage.mp4 --frame 42 --box 0.40,0.35,0.60,0.62 --out report.png`

**Measured** (560 generated frames, A3 print with and without margin, random ground, 3-6 m, tilt
and yaw, noise; blur is a Gaussian measured in modules, so 0.5 = half a module wide):

| Blur | Normal reader | Prior match |
|---|---|---|
| 0.25 module | 87.5% | 100% |
| 0.40 | 43.8% | 93.8% |
| 0.55 | 3.8% | 51% |
| 0.70 | 0% | 17.5% |
| 1.00 | 0% | 0% |

At 1.0 module the contrast between neighbouring modules is gone (about 99% attenuated), so
nothing can read it, and the matcher correctly refuses instead of guessing.

**Safety.** Wrong answers: **0 of 560**. It also gave **0 false accepts** on bare ground, a blank
A3 sheet, and impostor codes that are *not* one of the 100 (`123`, `AB`, `7x`, `HELLO`). The accept
test is score >= 0.60 **and** margin >= 0.10 (margin = best score minus the runner-up's). Every wrong
or impostor answer seen had margin <= 0.07, so 0.10 leaves a buffer, at the cost of discarding about
a quarter of the correct frames. The 3-frame consensus then applies on top as usual. The impostor
sample is small (60), so treat zero as "none seen", not "impossible".

**In a full flight pass** (12 generated videos: 6 m, overcast, 4 ms shutter, 3 m/s, camera shake from
0.7 to 1.5 degrees, A3 print edge to edge on grass; 528 frames with the code in view):

| | Normal reader | + prior match |
|---|---|---|
| Frames where the code was read | 37% | **51%** |
| Videos where the code was accepted | 8 of 12 | **10 of 12** |
| Wrong reads | 0 | 0 |

Where both accepted it, match got there 0.15 to 0.9 s sooner. The two rescues were at 1.0 and 1.5
degrees of shake, where the normal reader never accepted a code at all. It does nothing for a
well-damped mount (below about 0.7 degrees the normal reader already reads everything) and nothing
past about 1.2 degrees, where the information really is gone. So it is insurance for a bad mount or
dim light, not a replacement for fixing the vibration. These numbers use my estimate of vibration,
so check them on real footage.

**Speed:** about 35 ms per match on the machine used for testing, and the Pi will be slower. To keep
the flight loop fast it only runs on every 3rd frame that nothing else could read, and only on the
largest bright patch (`match_every` and `match_rois` in the decoder). Mean cost in the sweep was
about +10 ms per frame. The first run builds the candidate bank (~9 s) and caches it in
`bank_cache/` (56 MB); copy that folder to the Pi to skip the rebuild.

**What it assumes** (if any of this is wrong it simply won't match)
1. **The payload format.** 2-digit numbers `00`-`99`, as the plain text. If the real code carries a
   prefix or a different length (`DRONA-42`), change `--template` / `--count`, or the bank holds
   the wrong codes and nothing will match.
2. **The QR version.** The bank is version 1 (21x21 modules), which is what 2 digits need. A bigger
   code (the organisers may add data or pick a larger version) needs `--versions 1,2,3`.
3. **How it was encoded.** It tries all four error-correction levels, all eight masks, and numeric
   and byte mode (6,400 variants), so most generators are covered.
4. **A3 on the ground.** It locates the code from the bright paper sheet (A3, QR centred, either
   edge to edge or with a margin) and falls back to the dark ink. A very different layout may not
   localise.

**What it is not.** It does not make a blurred image sharp, and it cannot create information that
is not there. It extends the readable blur from roughly 0.3 to 0.5 module. For scale: 1 ms at 4 m/s
of motion at 5 m is about 1.4 px of smear, well under half a module, so on a clean, well-damped
flight it is not what saves you. It matters at the margins: higher than planned, dim light, bad
vibration (see the flight-pass table above).

## Training and testing a QR detector (optional)

A *detector* answers "is there a QR in view, and where?" even when it is too small or blurry to
decode. The point is a stop/descend trigger at long range. It does not read the digits: zxing
and the prior match still do that. Whether it beats the current sheet finder (`gate`) is
something to **measure**, not assume; the two scripts below do that.

```
python export_dataset.py --out data/yolo --videos 100         # about 20 s per video on a 2-core machine
# -> data/yolo/yolo_train_bundle.zip: upload it to Google Drive, open train_detector.ipynb in Colab,
#    pick a T4 GPU, run the cells top to bottom, download best.onnx
pip install onnxruntime
python detector_eval.py --videos data/yolo/eval_videos --detector gate --detector onnx:best.onnx
```

Train in Colab with `train_detector.ipynb` (free GPU, no setup), or on your own GPU with `pip install ultralytics`. Never on the Pi.

* `export_dataset.py` renders varied flights (3-6.5 m, 1.5-4.5 m/s, light, exposure, vibration,
  ground, sheet, QR position, payload) and writes YOLO images + labels. Train and validation are
  split **by video**, never by frame. The box is the QR pattern, not the sheet. Validation
  videos are kept in `eval_videos/` for the scoring step.
* `detector_eval.py` scores any number of detectors on the same frames and prints: recall by how
  big the QR looks, false alarms, false **stops** per minute (using a "k consecutive frames"
  stop rule), how many frames earlier than the first successful decode it would have stopped,
  and ms/frame. Run it **on the Pi** for the real timing.
* A detection counts when the QR's centre is inside the box and the box is under 8x the QR's
  area. A whole-frame box scores nothing.
* The scorer was checked with detectors whose answer is known: reading the truth gives 100 %
  recall and 0 false alarms; "never fires" gives 0 recall; "whole frame" and "always wrong" give
  0 recall and 100 % false alarms on empty frames.
* The ONNX loader handles the usual single-class YOLO output layouts (v5/v8/v11 style, and
  end-to-end with NMS built in). The coordinate mapping through the letterbox was checked
  against known boxes.

### Testing with a QR that isn't a 2-digit code

The bench assumes the mission's 2-digit code. A sheet with a longer message (for example a team name and event
code) has a bigger QR *version*, so more, smaller modules at the same size and distance:

| QR | modules | px per module at 3 m | 4.5 m | 6 m |
|---|---|---|---|---|
| 2 digits (v1) | 21 x 21 | 8.2 | 5.5 | 4.1 |
| 53-character message (v4, ECC M) | 33 x 33 | 5.2 | 3.5 | 2.6 |

In the simulator (overcast, 2 ms shutter, light vibration) the long message read every in-view frame at 3 m and 4.5 m
and only 2 of 42 at 6 m, while the 2-digit code read everything at all three. So a long-message sheet reads worse
from far away than the mission's code will. That is the density, not a fault in the reader. To test the real
mission case, print a 2-digit sheet with `make_print_sheet.py`.

To use a non-2-digit code:
* **App:** untick the 2-digit option, and put the full text in the expected-code box.
* **Command line:** `--pattern ""` for `run_source.py` / `video_test.py`; `--payload "the full text"` for `detector_eval.py`.
* The **prior-match reconstructor does not apply** (it compares against the 100 possible 2-digit codes).
* The trained detector was trained on 21 x 21 codes, so a denser code may score differently. Treat it as a separate test.

### Confirming detector boxes (`verify.py`)

A detector can draw a box on a person or a window grille. `verify.py` is a second stage that looks *inside* the
box for QR structure and either confirms or rejects it. It is a post-filter, not something inside the network.

Checks: a decode attempt (certain if it works), **three finder-pattern blobs in a right-angled layout** (the
strongest clue, tolerant to blur), edges running in two perpendicular directions (a grid, not stripes), clean
ink/paper split, texture across the whole box, and OpenCV's own finder detector. They are combined by a small
logistic model (`verify_weights.json`). Boxes clearly elongated and not cut by the frame edge are rejected by a plain
rule.

```
python verify.py crop.png                       # score a whole image
python verify.py frame.png 620 850 662 893      # score one box
python detector_eval.py --videos C:\clips --detector onnx:best.onnx --detector onnx:best.onnx+verify
python detector_eval.py ... --detector onnx:best.onnx+verify=0.2       # your own threshold: lower = more lenient
```

**Measured, shipped weights** (fitted on 12 simulated flights, 3 with the 53-character message, plus real photographs of
non-QR things from scikit-image: bricks, text, gravel, coins ...):
* 6 new simulated flights, never used in fitting, boxes like a detector would draw: **80 % of QR boxes confirmed,
  0 of 482 empty-ground boxes confirmed**, about 11 ms per box on a 2-core cloud machine.
* In-sample operating points: best separation keeps 82 % of QR crops and passes 1.6 % of non-QR crops; a looser setting
  keeps 92 % and passes 30 %.
* On six boxes cropped from two phone photos of a screen: the clear QR confirmed (0.86), the four false boxes (a person,
  window bars, plates) rejected. The tiny, blurred QR in the other photo was **not** confirmed (0.07): there is no
  visible structure to confirm at that size. That is six crops, an anecdote and not a measurement.

**What it can and can't do.** About one real QR in five is blurred past recognition by its structure; the verifier
cannot confirm those, and a stricter threshold means more of them are left unconfirmed. So use it as tiers, not as a
veto: *confirmed* (decoded, or structure seen) is safe to act on; *detected but unconfirmed* is a candidate to keep
tracking or to get closer to. It is built for the **tight boxes of the trained model**; the gate's loose sheet boxes
dilute the structure and lose most recall, so don't use `gate+verify`.

**Fit it on your footage.** The shipped weights have never seen a real QR or real clutter. With clips you have marked
(and some with no QR in view), this adds your real QR crops as positives and every box the detector draws where there is
no QR as hard negatives (people, grilles, whatever it falsely flagged):
```
python verify.py fit --videos C:\drona\real_clips --detector onnx:best.onnx --builtin-negs --out verify_weights.json
```
It prints held-out separation and the operating points before saving. Needs at least some clip stretches with no QR.

### Is the Pi fast enough? (`pi_bench.py`, `export_sizes.ipynb`)

The detector runs on the Pi, so measure it there. The trained weights can be exported at smaller sizes with no
retraining: open `export_sizes.ipynb` in Colab (needs `best.pt` on your Drive) to get `best_640.onnx`, `best_480.onnx`
and `best_320.onnx`.

```
python pi_bench.py best_640.onnx best_480.onnx best_320.onnx --threads 1,2,4 --video clip.mp4
python pi_bench.py best_480.onnx --threads 3 --seconds 600 --video clip.mp4       # 10 minute heat test
python detector_eval.py --videos C:\clips --detector onnx:best_640.onnx --detector onnx:best_480.onnx --detector onnx:best_320.onnx
```

The first prints ms/frame per size and thread count against a 5 fps budget. The heat test prints temperature,
clock speed and the Pi's throttling and under-voltage flags every 30 s and tells you if the speed drifted. The last
shows what each size costs in recall and false alarms on your clips. Pick the smallest size that doesn't lose QRs.

### Teaching the detector what is NOT a QR (`export_real_frames.py`, `finetune_real.ipynb`)

The simulator never showed the model a person, a stair railing or a scooter, so on real footage it boxes them.
Fix: fine-tune on your own frames.

1. **PC:** `python export_real_frames.py scan --videos C:\drona\real_clips --model best_480.onnx --out C:\drona\real_ds`
   (add `--crop NAME.mp4=x0,y0,x1,y1` to cut HUD widgets off a screen recording; `--holdout NAME.mp4` to choose the test clip).
   Clips with marks use your marked box. Clips without marks use the detector + `verify.py` (a zxing read counts as certain);
   everything not labelled in a picture becomes background, so people and stairs turn into hard negatives for free.
2. **You:** open `real_ds\review\` and delete every picture whose red box is not on a QR. This step is what makes the labels trustworthy.
3. **PC:** `python export_real_frames.py finalize --out C:\drona\real_ds` -> `real_bundle.zip`. Upload it to Drive.
4. **Colab:** `finetune_real.ipynb`. It starts from `best.pt`, mixes the simulated and real sets (real pictures repeated 3x),
   prints precision/recall on the held-out clip before and after, shows pictures, and exports `best_real_{640,480,320}.onnx`.
5. **PC:** score the held-out clip with `detector_eval.py` (commands at the end of the notebook).

Limits: a handful of clips from one yard teaches that yard. Always judge on a clip the model never saw, ideally from another place.

### Scoring on real footage

1. **Film** your printed A3 QR at 3, 4, 5, 6 m, moving like the drone will (a phone is fine to start;
   the real camera is better). One clip per distance, with a few seconds of empty ground before and after.
2. **Mark it** in the app: *Test video* tab, load the clip, switch to **mark** mode, and drag a box on the QR.
   Mark the **first frame where any part of the QR appears**, then every 10-15 frames, then the **last frame where
   any part of it is visible**. Marks save by themselves next to the video as `<clip>_marks.json`. If it's a screen
   recording, set the crop first: the saved crop is applied when scoring.
3. **Score**:
```
python detector_eval.py --videos path\to\clips --detector gate --detector onnx:best.onnx --payload 42 --save-video out
```
   `--payload` is the 2 digits actually printed (leave it out to accept any 2 digits).
   `--save-video out` writes `<clip>_detections.mp4` files: **green** = where you marked the QR, coloured boxes
   = what each detector found. Watch these before reading the numbers.

How the truth is built from your marks: frames between two marks less than 90 frames apart count as "QR present"
with an interpolated box; **everything outside your marked stretch counts as "no QR"**. So a detector box on a QR you
forgot to mark is scored as a false alarm. Clips with no marks at all are still run and reported (how many frames got a
box, when the first stop-worthy run happened) but not scored.

**What it showed on the first small run (2 held-out videos, simulated):** the current gate finds the
QR in every in-view frame, but it also fires on 35-50 % of frames with no QR, because it
latches onto bright non-QR things (a yellow object, a bare bright patch of dirt). As the
front end for the decoder that costs a few ms, but as a stop trigger it would stop falsely.
That is the case a trained detector might fix. The sample is tiny and the distractors are my
simulated ones, so treat it as a reason to test, not a result. Real footage with real clutter
decides.

**Pi power/heat:** a detector adds load. Run it only during the search phase, at about 5 fps, in
its own low-priority process, and check `vcgencmd measure_temp` and `vcgencmd get_throttled`
under a 10-minute full load before flying.

## Which colour channel?

The ground is coloured in the simulation (grass green, dirt brown), so the channel matters. On
generated grass footage, same video, same reader:

| Colour mode | Read | ms/frame |
|---|---|---|
| green | 25/25 in view | 28 |
| luma (default) | 25/25 | 40 |
| luma from RGB source | 25/25 | 38 |
| mean of channels | 24/25 | 73 |
| red | 18/25 | 42 |
| **blue** | **0/25** | 77 |

Blue is the trap: grass reflects almost no blue, so dark grass and dark ink end up the same shade
and the code disappears. There is deliberately **no "auto" channel** option - picking the
highest-variance channel measures the grass texture, not the paper/ink contrast, and it scored 7
out of 32 when tried. Use **Compare colours** on your own footage instead and copy the winner to
the Pi. `luma_rgb` is there to test the RGB/BGR mix-up: picamera2's `RGB888` and some screen
recorders hand over RGB where OpenCV expects BGR.

## Files

| File | What it is |
|---|---|
| `camera_model.py` | Pinhole camera looking down. Also a planner: QR size vs altitude → pixels |
| `scene.py` | Ground (procedural or your photos) + printed QR, rendered from any camera pose |
| `degrade.py` | Blur / vibration / jello / glare / exposure / noise / JPEG |
| `generator.py` | Makes still-frame datasets and fly-over videos with ground-truth labels |
| `decoder.py` | **Flight code.** zxing-cpp + fallback ladder + 3-frame consensus + colour modes, the brute-force sweep and the ROI fitting |
| `reconstruct.py` | Prior-match reader for blurred codes: compares against all 100 possible codes. Also the *Reconstruct this frame* button. Cache in `bank_cache/` |
| `roi_tuning.json` | Written by *Fit ROI gate*; loaded automatically by `decoder.py` if present. Delete it to go back to the defaults |
| `frame_source.py` | **Flight code.** Video / folder / webcam / Pi camera, always the newest frame |
| `benchmark.py` | Decode rate and timing, broken down by altitude, QR size, blur |
| `run_source.py` | Runs the full pipeline on any source, like in flight |
| `app.py` / `run_app.bat` | The window app (both tabs) |
| `video_test.py` | Video check used by the app's Test tab; also works on its own |
| `export_dataset.py` | Simulated flights as a YOLO dataset (split by video) + held-out videos for scoring |
| `train_detector.ipynb` | Google Colab notebook: unpack the bundle, train YOLOv8n, export `best.onnx` |
| `make_print_sheet.py` | Print-ready A3 test sheet with a 2-digit QR (edge to edge or with white margin), exact size at 300 dpi |
| `pi_bench.py` | Run on the Pi: ms/frame per model size and thread count, plus a heat/throttle test |
| `export_sizes.ipynb` | Colab notebook: re-export `best.pt` at 640/480/320 px, no retraining |
| `verify.py` / `verify_weights.json` | Confirms detector boxes by QR structure (finder triplet, grid, ink); `fit` refits on your footage |
| `export_real_frames.py` | Real clips -> labelled training pictures (marks or detector+verify), review folder, held-out clip, `real_bundle.zip` |
| `finetune_real.ipynb` | Colab notebook: fine-tune `best.pt` on simulated + real frames, before/after score on the held-out clip, export 3 ONNX sizes |
| `detector_eval.py` | Scores detectors (`gate`, `onnx:<file>`) head to head: recall by QR size, false stops/min, lead time, ms/frame |

## 1. One-time setup (Windows)

1. Install **Python 3.11 or 3.12** from python.org. On the first installer screen tick
   **"Add python.exe to PATH"**. Keep "tcl/tk and IDLE" ticked (the app needs it; it's on by default).
2. Copy this `drona_qr_bench` folder somewhere, e.g. `C:\drona\drona_qr_bench`.
3. Open **PowerShell** in that folder (Shift + right-click in the folder → *Open PowerShell window here*).
4. Create and activate a virtual environment:
   ```powershell
   py -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
   If PowerShell refuses ("running scripts is disabled"), run this once, then activate again:
   `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`
5. Install the libraries:
   ```powershell
   pip install -r requirements.txt
   ```
   Don't also install `opencv-python`: it clashes with `opencv-contrib-python`.
   Tested against numpy 2.5 and numpy 2.0, so a fresh install is fine (nothing here uses the
   2-D `np.cross` that numpy 2 removed).
6. Check it works:
   ```powershell
   python camera_model.py --qr 1.0
   ```
   You should get a table of QR size in pixels at each altitude.

Each new PowerShell session: `cd` to the folder and run `.\.venv\Scripts\Activate.ps1` again.

## Team Drona setup (copy these)

Arducam IMX296 global shutter, 6 mm lens: 1440x1080, 45° HFOV, 60 fps. A3 QR. 3-6 m, 2-4 m/s.
`--rs 0` because a global shutter has no jello. `--tilt 12` because the drone leans at 4 m/s.
`--sheet a3_full` = QR printed edge to edge on A3 (no white margin left/right, the worst case);
`--sheet a3_quiet` = QR with its white margin inside the A3 width.

```powershell
python benchmark.py --synth 250 --width 1440 --height 1080 --hfov 45 --alt 3,8 --speed 2,4 --rs 0 --tilt 12 --sheet a3_full --exposure 0.5,1
python generator.py pass --sheet a3_full --width 1440 --height 1080 --hfov 45 --alt 5 --speed 4 --exposure 1 --rs 0 --wobble 4 --fps 60 --out data\a3_5m.mp4
python run_source.py data\a3_5m.mp4 --show
```
On the Pi: `python run_source.py picam --exposure-us 1000 --colour green`
(shutter capped at 1 ms, auto gain up to 16x, decoding the channel that won *Compare colours*)

## Light levels, vibration and blur: the knobs

| Knob | What it simulates | Typical values |
|---|---|---|
| `--lux` | Light level. Turns on the real-sensor model: dim light means higher gain and more noise | `sun`, `overcast`, `shade`, `sunset`, `dusk`, `night`, or a number / `lo,hi` |
| `--exposure` | Shutter time CAP in ms. In bright light the shutter gets shorter on its own | `1` for 4 m/s |
| `--max-gain` | Highest gain the camera may use | `16` (IMX296) |
| `--speed` | Drone speed: smears the image along the track | `2,4` m/s |
| `--vib` | Frame vibration reaching the camera, degrees | `0.1` well-damped, `0.3` OK, `0.6+` bad mount |
| `--wobble` (pass) / `--tilt` (stills) | Slow attitude changes from wind and manoeuvring | `4` / `12` |
| `--rs` | Rolling-shutter jello. Always `0` for the IMX296 global shutter | `0` |
| `--defocus`, `--jpeg`, `--glare-p` | Lens softness, stream compression, sun glare | defaults are fine |
| `--colour` (pass) | How frames are written: `bgr` normal, `grey` mono camera, `rgb` channels swapped | `bgr` |

```powershell
# how does the reader hold up as the light drops?
python benchmark.py --synth 150 --width 1440 --height 1080 --hfov 45 --alt 3,6 --speed 2,4 --rs 0 --tilt 12 --sheet a3_full --exposure 1 --lux overcast
python benchmark.py --synth 150 --width 1440 --height 1080 --hfov 45 --alt 3,6 --speed 2,4 --rs 0 --tilt 12 --sheet a3_full --exposure 1 --lux dusk
# a fly-over video at sunset
python generator.py pass --sheet a3_full --width 1440 --height 1080 --hfov 45 --alt 5 --speed 4 --exposure 1 --rs 0 --fps 60 --lux sunset --out data\sunset.mp4
```
Test results (A3 edge-to-edge QR, 3-6 m, 2-4 m/s, 1 ms cap): sun 85%, overcast 84%, shade 86%,
sunset 87%, dusk 77%, night 43%. At night a longer shutter makes it WORSE (vibration blur):
4 ms gave 33%, 8 ms 12%. Night needs light on the target, not a slower shutter.

## 2. Plan altitude from QR size

```powershell
python camera_model.py --qr 1.0            # replace 1.0 with the real printed QR side in metres
python camera_model.py --qr 1.0 --hfov 102 # if you use the wide Camera Module 3
```
Keep the QR **≥ 100 px across**. The last line tells you the maximum search altitude.

## 3. Look at what the generator makes

```powershell
python generator.py stills --n 30 --qr-size 1.0 --out data\look
```
Open `data\look` and flip through the images. `labels.csv` has every frame's altitude,
QR pixel size, blur and so on. To use real ground, put top-down photos of grass or your
field in a folder and add `--ground-dir photos\ground`.

## 4. Benchmark the decoder

```powershell
# all default conditions, compare the weak OpenCV baseline with the flight decoder
python benchmark.py --synth 300 --qr-size 1.0 --config opencv --config zxing --config zxing,clahe,sharpen,upscale

# what shutter speed does to you (the most important experiment)
python benchmark.py --synth 200 --exposure 6,15     # auto exposure in daylight
python benchmark.py --synth 200 --exposure 1,2      # locked fast shutter
```
How to read the output:
- **Decoded correctly** is the main number. Push it up.
- **Wrong text read** must stay 0.
- **Time per frame** matters on the Pi, not the PC. Run the same command on the Pi later.
- The tables by QR size / altitude / blur show **where** it fails, which tells you what to fix.

Test runs here gave: OpenCV detector 13%, zxing 25% with a 6–15 ms shutter, zxing 89–92% with
a 1–2 ms shutter. **Lock the shutter fast on the real camera.**

## 5. Run the flight pipeline on video

```powershell
python generator.py pass --alt 10 --speed 2 --exposure 2  --vib 0.4 --payload 37 --out data\pass_fast.mp4
python generator.py pass --alt 10 --speed 2 --exposure 12 --vib 0.4 --payload 37 --out data\pass_slow.mp4
python run_source.py data\pass_fast.mp4 --show
python run_source.py data\pass_slow.mp4 --show
```
`--show` opens a window with the detection overlay (press `q` to quit).
`CODE ACCEPTED` is what would be sent to the GCS: the same 2-digit code read in 3 frames.

## 6. Real footage (no drone needed)

Print the QR at competition size. Film it looking straight down from a terrace or a pole at
5–12 m: walk, sway, shake, in full sun and in shade. Use the Pi camera if you can (same sensor
as flight). Then:
```powershell
python run_source.py my_footage.mp4 --show
python run_source.py webcam:0 --show        # or live from a webcam / phone-as-webcam
```

## 7. On the Pi

**What goes on the Pi** (about 150 KB of code + one model; nothing else is needed):
`decoder.py reconstruct.py frame_source.py run_source.py verify.py verify_weights.json detector_eval.py video_test.py pi_bench.py`
and one `best_real_<size>.onnx`. Not needed there: `app.py`, `generator.py`, `scene.py`, the simulator, Colab notebooks, `reconstruct`'s bank cache.

**Set up (once), over Tailscale SSH:**
```bash
sudo apt update && sudo apt install -y python3-picamera2 python3-venv     # picamera2 is a system package
python3 -m venv --system-site-packages ~/drona_env && source ~/drona_env/bin/activate
pip install numpy opencv-python-headless zxing-cpp qrcode onnxruntime pillow
# do NOT install scikit-image / scipy there (about 140 MB, only used to refit the verifier on a PC)
```
(`--system-site-packages` is what lets the venv see `picamera2`. If numpy/opencv versions fight, use `sudo apt install python3-opencv`
instead of the pip opencv.)

**Copy from Windows** (PowerShell, in your project folder; Tailscale SSH supports scp):
```
scp decoder.py reconstruct.py frame_source.py run_source.py verify.py verify_weights.json detector_eval.py video_test.py pi_bench.py best_real_480.onnx pi@<tailscale-name>:~/qr/
```

**Check it, in this order:**
```bash
cd ~/qr && source ~/drona_env/bin/activate
python run_source.py picam --exposure-us 1000          # camera works, decoder works
python pi_bench.py best_real_640.onnx best_real_480.onnx best_real_320.onnx --threads 1,2,4 --video clip.mp4
python pi_bench.py best_real_480.onnx --threads 2 --seconds 300 --video clip.mp4     # heat test: speed drift, throttling flags
```
`pi_bench.py` prints this process's RAM and the free disk space, so those numbers are measured, not guessed.

Rough budget (estimates from published Pi 5 numbers and measurements on a PC; confirm with `pi_bench.py`):
disk ~0.3 GB for the Python environment + ~12 MB per model (size doesn't depend on the input size) + the flight video you record
(about 0.2-0.4 GB for 5 min at 5-10 Mbit/s); RAM ~0.3-0.6 GB for the whole pipeline of 8 GB; CPU: the detector at 480 px
about 65-105 ms per run, so run it every 2nd-3rd frame, not every frame, with 2 threads, and leave the other cores to the rest of the Pi.
Power: a Pi 5 under load wants a solid 5 V / 5 A feed and a heatsink or fan; `pi_bench.py` reports under-voltage and throttling.

Run the pipeline itself:
```bash
python run_source.py picam --exposure-us 1000 --show
python benchmark.py --dataset data/stills    # real timing on the Pi CPU
```
`picam` caps the shutter at 1 ms and runs its own auto-exposure: shorter shutter in bright sun
(a fixed 1 ms blows the picture out to white), gain up to 16x in dim light. Never raise the cap
to fix a dark picture: that brings the blur back.

## Optional: WeChat CNN decoder

`wechat` is a slower fallback, off by default. In classic mode it added nothing in tests. To try
its CNN mode, download `detect.prototxt`, `detect.caffemodel`, `sr.prototxt`, `sr.caffemodel` from
the `WeChatCV/opencv_3rdparty` repo (wechat_qrcode branch) into a folder, then:
```powershell
python benchmark.py --synth 200 --config zxing,clahe,sharpen,upscale,wechat --wechat-models models\wechat
```

## Next: SITL virtual camera

Mission Planner's SITL + a `SimCameraSource` that calls `Scene.render()` from the drone's
MAVLink position, through `degrade.apply_all()`. Same scene, same degradations, same decoder,
now inside the full search → approach → decode → send → RTL loop.
