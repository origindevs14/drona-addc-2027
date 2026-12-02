"""
run_source.py - run the real pipeline (latest-frame grab -> decode -> 3-frame consensus)
on any source, the way it will run in flight.

    python run_source.py data/pass_10m.mp4 --show            # synthetic pass, live window
    python run_source.py my_pole_footage.mp4 --show          # real footage shot from a pole
    python run_source.py webcam:0 --show                     # point a webcam at a printed QR
    python run_source.py picam --exposure-us 1000            # on the Pi (shutter cap, auto gain)
    python run_source.py data/pass_10m.mp4 --no-realtime     # every frame, no drops (accuracy only)

Prints when the code is ACCEPTED (what would be sent to the GCS), plus fps and dropped frames.
"""
import argparse
import time
import cv2
import numpy as np

from decoder import QRDecoder, CodeConsensus
from frame_source import open_source

ALL_DEFAULT = "zxing,ink,clahe,sharpen,upscale"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", help="video file, image folder, webcam:N or picam")
    ap.add_argument("--methods", default=ALL_DEFAULT)
    ap.add_argument("--wechat-models")
    ap.add_argument("--pattern", default=r"^\d{2}$", help="regex the code must match ('' = anything)")
    ap.add_argument("--needed", type=int, default=3, help="matching reads before accepting")
    ap.add_argument("--no-realtime", action="store_true", help="video files: deliver every frame, no drops")
    ap.add_argument("--show", action="store_true", help="live window with overlay (press q to quit)")
    ap.add_argument("--save", help="write annotated video here")
    ap.add_argument("--exposure-us", type=int, default=1000, help="picam only: shutter CAP in us (shorter in bright light)")
    ap.add_argument("--max-gain", type=float, default=16.0, help="picam only")
    ap.add_argument("--keep-going", action="store_true", help="don't stop after the code is accepted")
    ap.add_argument("--colour", "--color", dest="colour", default="luma",
                    help="channel the decoder works on: luma, luma_rgb, green, red, blue, mean. "
                         "Use whatever won 'Compare colours' in the app on your footage")
    a = ap.parse_args()

    kw = {"exposure_us": a.exposure_us, "max_gain": a.max_gain} if a.source == "picam" else {}
    src = open_source(a.source, realtime=not a.no_realtime, **kw)
    dec = QRDecoder(methods=a.methods.split(","), wechat_model_dir=a.wechat_models,
                    color_mode=a.colour)
    cons = CodeConsensus(pattern=a.pattern or None, needed=a.needed)
    writer = None
    n, reads, t0 = 0, 0, time.perf_counter()
    times = []
    accepted_at = None

    while True:
        frame = src.latest()
        if frame is None:
            break
        n += 1
        t1 = time.perf_counter()
        hits = dec.decode(frame)
        times.append((time.perf_counter() - t1) * 1000)
        reads += bool(hits)
        code = cons.feed(hits)
        if code and accepted_at is None:
            accepted_at = time.perf_counter() - t0
            print(f"[{accepted_at:6.2f} s] CODE ACCEPTED: {code}  (frame {n}, via {hits[0].method if hits else '-'})")
            if not a.keep_going and not a.show and not a.save:
                break

        if a.show or a.save:
            vis = frame.copy()
            for h in hits:
                cv2.polylines(vis, [h.corners.astype(np.int32)], True, (0, 255, 0), 4)
                cv2.putText(vis, f"{h.text} ({h.method})", tuple(h.corners[0].astype(int)),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 255, 0), 3)
            status = f"ACCEPTED {cons.accepted}" if cons.accepted else "searching"
            cv2.putText(vis, f"{status} | frame {n} | {times[-1]:.0f} ms", (20, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 255), 3)
            if a.save:
                if writer is None:
                    writer = cv2.VideoWriter(a.save, cv2.VideoWriter_fourcc(*"mp4v"), 15,
                                             (vis.shape[1], vis.shape[0]))
                writer.write(vis)
            if a.show:
                disp = cv2.resize(vis, (960, int(960 * vis.shape[0] / vis.shape[1])))
                cv2.imshow("Drona QR", disp)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

    src.close()
    if writer:
        writer.release()
    if a.show:
        cv2.destroyAllWindows()
    el = time.perf_counter() - t0
    t = np.array(times) if times else np.array([0.0])
    print(f"\nProcessed {n} frames in {el:.1f} s ({n / max(el, 1e-6):.1f} fps), "
          f"dropped {getattr(src, 'dropped', 0)} (decoder too slow for camera rate)")
    print(f"Frames with a read: {reads}   decode time mean {t.mean():.0f} ms, p95 {np.percentile(t, 95):.0f} ms")
    print(f"Result: {'CODE ' + cons.accepted + f' at {accepted_at:.2f} s' if cons.accepted else 'NO CODE ACCEPTED'}")


if __name__ == "__main__":
    main()
