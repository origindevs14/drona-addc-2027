"""
Make a print-ready A3 test sheet: one QR, as large as the sheet allows, like the mission's.

    python make_print_sheet.py 42                       # QR 297 mm wide, edge to edge  -> qr_42_a3.png / .pdf
    python make_print_sheet.py 42 --layout quiet        # QR + 4-module white margin fitted to 297 mm
    python make_print_sheet.py 07 --ecc M --out my_sheet

Print rules (they matter, or your distance tests mean nothing):
  * A3 paper, portrait, matte if you can. Print at "Actual size" / 100 %. NOT "fit to page".
  * Measure the printed QR width with a ruler: 297 mm for --layout full. If it's off, your
    pixels-per-module numbers are off by the same ratio.
  * Don't laminate glossy or put it behind plastic: glare is a different test.

The default (--layout full) matches the simulator's "a3_full" sheet. The organisers' real print
margin is not known; use --layout quiet if their code has the normal white border.
"""
import argparse

import numpy as np
import qrcode
from PIL import Image

DPI = 300
A3_W_MM, A3_H_MM = 297.0, 420.0
W_PX, H_PX = int(round(A3_W_MM / 25.4 * DPI)), int(round(A3_H_MM / 25.4 * DPI))      # 3508 x 4961


def build(payload, ecc="M", layout="full"):
    lvl = dict(L=qrcode.constants.ERROR_CORRECT_L, M=qrcode.constants.ERROR_CORRECT_M,
               Q=qrcode.constants.ERROR_CORRECT_Q, H=qrcode.constants.ERROR_CORRECT_H)[ecc]
    q = qrcode.QRCode(error_correction=lvl, border=0)
    q.add_data(payload)
    q.make(fit=True)
    m = np.array(q.get_matrix(), bool)                       # True = dark module
    border = 0 if layout == "full" else 4
    n = m.shape[0] + 2 * border
    mod = W_PX // n                                          # whole pixels per module: crisp edges
    code = np.pad(m, border, constant_values=False)
    img = np.kron(~code, np.ones((mod, mod), bool))          # True = white
    sheet = np.ones((H_PX, W_PX), bool)
    y0, x0 = (H_PX - img.shape[0]) // 2, (W_PX - img.shape[1]) // 2
    sheet[y0:y0 + img.shape[0], x0:x0 + img.shape[1]] = img
    info = dict(version=q.version, modules=m.shape[0], mod_px=mod,
                qr_mm=m.shape[0] * mod / DPI * 25.4, module_mm=mod / DPI * 25.4)
    return Image.fromarray((sheet * 255).astype(np.uint8), "L"), info


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("payload", help="what the QR says, e.g. 42")
    ap.add_argument("--layout", choices=("full", "quiet"), default="full")
    ap.add_argument("--ecc", choices=list("LMQH"), default="M")
    ap.add_argument("--out", help="file name without extension (default qr_<payload>_a3)")
    a = ap.parse_args()
    img, info = build(a.payload, a.ecc, a.layout)
    out = a.out or f"qr_{a.payload}_a3"
    img.save(out + ".png", dpi=(DPI, DPI))
    img.convert("RGB").save(out + ".pdf", resolution=DPI)
    print(f"Wrote {out}.png and {out}.pdf  (A3 {W_PX}x{H_PX} px at {DPI} dpi)")
    print(f"QR version {info['version']}, {info['modules']}x{info['modules']} modules, "
          f"{info['mod_px']} px each = {info['module_mm']:.2f} mm per module")
    print(f"QR pattern should measure {info['qr_mm']:.0f} mm wide after printing at 100 %")


if __name__ == "__main__":
    main()
