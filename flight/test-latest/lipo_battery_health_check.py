#!/usr/bin/env python3
"""
lipo_battery_health_check.py  (was battery_check.py)
Decide from a few bench measurements whether a LiPo pack is healthy, damaged or dead.

No drone, no Pixhawk, no special hardware: you need a multimeter (or the cell readout of your charger's
"battery meter" screen), and optionally a load with a known current (watt meter) and the mAh figure the charger
reports after a charge.  Run it with no arguments and it asks for each value (press Enter to skip a test):

    python3 lipo_battery_health_check.py

Or give the values on the command line (comma-separated, one value per cell):

    python3 lipo_battery_health_check.py --cells 3 --capacity 2200 --rest 4.18,4.19,4.17 --charged \
        --load 4.02,4.03,4.01 --amps 8 --mah-in 1900 --start-v 3.55

FIXED in this version (test-latest)
  * --capacity is only demanded when a test needs it (load / capacity); a quick resting-voltage check works without.
  * Zero/negative amps or zero hours no longer crash with a division by zero; they are rejected with a message.
  * A charged pack averaging 4.21-4.22 V per cell got no verdict line at all; it now does.
  * Typing a wrong number of cell values in interactive mode asks again instead of quitting.

HOW TO TAKE THE READINGS
  1. REST  : pack unplugged from everything for >= 30 min.  Measure each cell on the balance lead
             (cell 1 = black wire to first pin, etc.) or use the charger's battery-meter screen.
  2. CHARGED: if the pack was just fully charged by the charger, add --charged.  A healthy pack then rests at
             about 4.10-4.20 V per cell; ABOVE 4.22 V means the charger overcharged it.
  3. LOAD  : connect a load that draws a few amps (watt meter in line; a 55 W car bulb gives ~4 A) and read each
             cell's voltage and the current WHILE it is running.  Do it right after the REST reading, on a full pack,
             for only ~10 seconds.  Bigger current = better estimate; below ~2 A the number is coarse.
  4. CAPACITY: discharge the pack to ~3.5-3.6 V per cell (rest reading), then charge it fully and note the mAh the
             charger reports it put in.  Give that as --mah-in and the rest voltage you started from as --start-v.
"""
import argparse
import statistics
import sys

# Resting-voltage -> state of charge (%), typical LiPo curve.  Good to a few percent at best.
SOC = [(4.20, 100), (4.15, 95), (4.11, 90), (4.08, 85), (4.02, 80), (3.98, 75), (3.95, 70), (3.91, 65),
       (3.87, 60), (3.85, 55), (3.84, 50), (3.82, 45), (3.80, 40), (3.79, 35), (3.77, 30), (3.75, 25),
       (3.73, 20), (3.71, 15), (3.69, 10), (3.61, 5), (3.27, 0)]

LEVELS = {"OK": 0, "NOTE": 1, "WARN": 2, "FAIL": 3}


def soc(v):
    if v >= SOC[0][0]:
        return 100.0
    if v <= SOC[-1][0]:
        return 0.0
    for (v1, s1), (v2, s2) in zip(SOC, SOC[1:]):
        if v2 <= v <= v1:
            return s2 + (s1 - s2) * (v - v2) / (v1 - v2)
    return 0.0


class Report:
    def __init__(self):
        self.items = []

    def add(self, level, text):
        self.items.append((level, text))

    def worst(self):
        return max((LEVELS[l] for l, _ in self.items), default=0)

    def show(self):
        for level, text in self.items:
            print(f"  [{level:<4}] {text}")


def check_rest(rep, rest, charged, pack_v):
    n = len(rest)
    print(f"Resting cell voltages: {', '.join(f'{v:.3f}' for v in rest)} V  (sum {sum(rest):.2f} V)")
    for i, v in enumerate(rest, 1):
        if v < 2.5:
            rep.add("FAIL", f"Cell {i} is at {v:.2f} V: dead (below 2.5 V). Do not charge it; retire the pack.")
        elif v < 3.0:
            rep.add("FAIL", f"Cell {i} is at {v:.2f} V: over-discharged below 3.0 V and damaged. Retire the pack.")
        elif v > 4.25:
            rep.add("FAIL", f"Cell {i} is at {v:.2f} V: OVERCHARGED (max 4.20 V). Fire risk. Stop using this charger.")
        elif v > 4.22:
            rep.add("WARN", f"Cell {i} is at {v:.2f} V: above 4.20 V, the charger overshoots.")
    spread = max(rest) - min(rest)
    lbl = f"Cell imbalance {spread * 1000:.0f} mV (cell {rest.index(min(rest)) + 1} lowest, cell {rest.index(max(rest)) + 1} highest)."
    if spread < 0.02:
        rep.add("OK", lbl + " Balanced.")
    elif spread < 0.05:
        rep.add("NOTE", lbl + " Slight; a balance charge should fix it.")
    elif spread < 0.10:
        rep.add("WARN", lbl + " Poor. Balance charge it and re-test; if it comes back, a cell is weak.")
    else:
        rep.add("FAIL", lbl + " One cell is far from the others: a damaged cell.")
    avg = sum(rest) / n
    if charged:
        if avg < 4.10:
            rep.add("WARN", f"Average {avg:.3f} V per cell after a 'full' charge: it should rest at 4.10-4.20 V. "
                            "Either the charger stopped early or the cells are aged.")
        elif avg <= 4.21:
            rep.add("OK", f"Average {avg:.3f} V per cell after charging: the charger finished at the correct voltage.")
        else:
            rep.add("NOTE", f"Average {avg:.3f} V per cell after charging: at the very top of the range (max 4.20 V). "
                            "Watch the charger on the next cycles.")
    else:
        rep.add("NOTE", f"Average {avg:.3f} V per cell is roughly {soc(avg):.0f}% charge.")
    if pack_v is not None:
        d = abs(pack_v - sum(rest))
        if d > 0.08:
            rep.add("WARN", f"Main connector reads {pack_v:.2f} V but the cells add up to {sum(rest):.2f} V "
                            f"({d:.2f} V apart): a bad balance lead or a poor main connection.")


def check_load(rep, rest, load, amps, cap_mah, predict_a):
    n = len(rest)
    ref = max(15.0 / (cap_mah / 1000.0), 3.0)   # rough healthy IR per cell, mOhm
    if amps < 2:
        rep.add("NOTE", f"Only {amps:g} A of load: the internal-resistance figure below is coarse. Use 5 A or more.")
    irs = [(r - l) / amps * 1000.0 for r, l in zip(rest, load)]
    print("Internal resistance per cell (mOhm): " + ", ".join(f"{x:.1f}" for x in irs))
    pack_ir = sum(irs)
    print(f"Pack internal resistance: {pack_ir:.1f} mOhm   (healthy cell ~{ref:.0f} mOhm or less for {cap_mah:g} mAh)")
    for i, x in enumerate(irs, 1):
        if x < 0:
            rep.add("NOTE", f"Cell {i}: the loaded voltage reads higher than at rest. Re-take the readings.")
    worst = max(irs)
    if worst <= 2 * ref:
        rep.add("OK", f"Internal resistance is fine (worst cell {worst:.1f} mOhm).")
    elif worst <= 3.5 * ref:
        rep.add("WARN", f"Internal resistance is high (worst cell {worst:.1f} mOhm vs ~{ref:.0f} healthy): the pack "
                        "is aging and will sag on throttle punches.")
    else:
        rep.add("FAIL", f"Internal resistance is very high (worst cell {worst:.1f} mOhm vs ~{ref:.0f} healthy): "
                        "this pack will collapse under flight load.")
    pos = [x for x in irs if x > 0]
    if len(pos) >= 2:
        med = statistics.median(pos)
        for i, x in enumerate(irs, 1):
            if x > 1.6 * med and x > ref:
                rep.add("WARN", f"Cell {i} has {x:.1f} mOhm, about {x / med:.1f}x the other cells: a weak cell.")
    sag = pack_ir * predict_a / 1000.0
    rep.add("NOTE", f"At {predict_a:g} A (your flight current?) this pack would sag by about {sag:.2f} V "
                    f"from {sum(rest):.2f} V to ~{sum(rest) - sag:.2f} V.")


def check_capacity(rep, mah_in, start_v, cap_mah):
    s = soc(start_v)
    if start_v > 3.75:
        rep.add("NOTE", f"Started at {start_v:.2f} V per cell ({s:.0f}% charge); capacity can't be estimated "
                        "reliably above ~3.75 V. Start the test from 3.5-3.6 V per cell.")
        return
    est = mah_in / (1.0 - s / 100.0)
    pct = 100.0 * est / cap_mah
    print(f"Estimated capacity: {est:.0f} mAh = {pct:.0f}% of the {cap_mah:g} mAh label")
    if pct >= 85:
        rep.add("OK", f"Capacity is {pct:.0f}% of the label.")
    elif pct >= 70:
        rep.add("WARN", f"Capacity is only {pct:.0f}% of the label: the pack is worn.")
    else:
        rep.add("FAIL", f"Capacity is only {pct:.0f}% of the label: the pack is spent.")


def check_physical(rep, puffed, hot, damaged):
    if puffed:
        rep.add("FAIL", "The pack is puffed/swollen. Do not charge or fly it; discharge it safely and dispose of it.")
    if hot:
        rep.add("WARN", "The pack got hot at rest or in a normal charge: a sign of high internal resistance or a bad cell.")
    if damaged:
        rep.add("WARN", "Visible damage (dents, torn wrap, exposed cell, bent leads): don't fly it.")


def check_selfdischarge(rep, v1, v2, hours, n):
    if hours <= 0:
        rep.add("NOTE", "Self-discharge check skipped: the hours between readings must be more than 0.")
        return
    drop = (v1 - v2) / n
    per_day = drop / hours * 24.0
    if per_day > 0.05:
        rep.add("WARN", f"The pack lost {per_day * 1000:.0f} mV per cell per day while resting: it leaks too fast "
                        "(internal short or damaged cells).")
    else:
        rep.add("OK", f"Self-discharge is fine ({per_day * 1000:.0f} mV per cell per day).")


# ---- input helpers ---------------------------------------------------------------------------------------
def parse_list(s, n, name):
    try:
        vals = [float(x) for x in s.replace(" ", ",").split(",") if x.strip()]
    except ValueError:
        sys.exit(f"{name}: could not read numbers from '{s}'")
    if len(vals) != n:
        sys.exit(f"{name}: expected {n} values (one per cell), got {len(vals)}")
    return vals


def ask_list(prompt, n, skip=False):
    """Ask until exactly n numbers are typed (or Enter when skip=True).  Returns the raw string."""
    while True:
        s = ask(prompt, str, skip=skip)
        if s is None:
            return None
        try:
            vals = [float(x) for x in s.replace(" ", ",").split(",") if x.strip()]
        except ValueError:
            print("  could not read those numbers, try again")
            continue
        if len(vals) == n:
            return s
        print(f"  need exactly {n} values (one per cell), got {len(vals)} - try again")


def ask(prompt, cast=float, default=None, skip=False):
    suffix = " (Enter = skip)" if skip else (f" [{default}]" if default is not None else "")
    while True:
        s = input(f"{prompt}{suffix}: ").strip()
        if not s:
            if skip:
                return None
            if default is not None:
                return default
            continue
        try:
            return cast(s)
        except ValueError:
            print("  not a number, try again")


def yesno(prompt):
    return input(f"{prompt} [y/N]: ").strip().lower().startswith("y")


def interactive(a):
    print("\nBattery check. Press Enter to skip any test you can't do.\n")
    a.cells = ask("Number of cells in series (3 for 3S)", int, a.cells)
    a.capacity = ask("Label capacity in mAh", float, a.capacity or 2200.0)
    a.rest = ask_list(f"Resting voltage of each cell, {a.cells} values separated by commas", a.cells)
    a.charged = yesno("Was it just fully charged by the charger and left for 30+ min?")
    a.pack_v = ask("Voltage at the MAIN connector", float, skip=True)
    s = ask_list(f"Loaded voltage of each cell, {a.cells} values (while drawing current)", a.cells, skip=True)
    a.load = s
    if s:
        a.amps = ask("Load current in amps at that moment", float)
        while a.amps <= 0:
            a.amps = ask("  the current must be more than 0 A", float)
    a.mah_in = ask("mAh the charger put in, charging from near-empty to full", float, skip=True)
    if a.mah_in:
        a.start_v = ask("Average resting voltage per cell you started from", float)
    v1 = ask("Pack voltage after the full charge (for the self-discharge check)", float, skip=True)
    if v1:
        v2 = ask("Pack voltage now", float)
        h = ask("Hours between the two readings", float)
        a.sd = (v1, v2, h)
    a.puffed = yesno("Is the pack puffed/swollen?")
    a.hot = yesno("Does it get hot at rest or during a normal charge?")
    a.damaged = yesno("Any dents, torn wrap, exposed cell or bent leads?")
    return a


def main():
    ap = argparse.ArgumentParser(description="LiPo pack health check from bench measurements",
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--cells", type=int, default=3)
    ap.add_argument("--capacity", type=float, help="label capacity in mAh")
    ap.add_argument("--rest", help="resting cell voltages, comma separated")
    ap.add_argument("--charged", action="store_true", help="the rest reading was taken after a full charge")
    ap.add_argument("--pack-v", type=float, help="voltage at the main connector")
    ap.add_argument("--load", help="loaded cell voltages, comma separated")
    ap.add_argument("--amps", type=float, help="load current for --load")
    ap.add_argument("--mah-in", type=float, help="mAh the charger put in from near-empty to full")
    ap.add_argument("--start-v", type=float, help="rest voltage per cell that charge started from")
    ap.add_argument("--selfdis", nargs=3, type=float, metavar=("V1", "V2", "HOURS"),
                    help="pack voltage after charge, pack voltage later, hours between")
    ap.add_argument("--predict-a", type=float, default=15.0, help="current to predict sag at (default 15 A)")
    ap.add_argument("--puffed", action="store_true")
    ap.add_argument("--hot", action="store_true")
    ap.add_argument("--damaged", action="store_true")
    a = ap.parse_args()
    a.sd = tuple(a.selfdis) if a.selfdis else None
    if not a.rest:
        a = interactive(a)
    if not a.capacity and (a.load or a.mah_in):
        sys.exit("--capacity (label mAh) is required for the load and capacity tests")
    if a.capacity is not None and a.capacity <= 0:
        sys.exit("--capacity must be more than 0")
    rest = parse_list(a.rest, a.cells, "--rest")

    rep = Report()
    print("\n=== Measurements ===")
    check_physical(rep, a.puffed, a.hot, a.damaged)
    check_rest(rep, rest, a.charged, a.pack_v)
    if a.load:
        if not a.amps or a.amps <= 0:
            sys.exit("--load needs --amps > 0 (the current while you measured)")
        check_load(rep, rest, parse_list(a.load, a.cells, "--load"), a.amps, a.capacity, a.predict_a)
    if a.mah_in:
        if a.start_v is None:
            sys.exit("--mah-in needs --start-v")
        check_capacity(rep, a.mah_in, a.start_v, a.capacity)
    if a.sd:
        check_selfdischarge(rep, a.sd[0], a.sd[1], a.sd[2], a.cells)

    print("\n=== Findings ===")
    rep.show()
    w = rep.worst()
    print("\n=== Verdict ===")
    if w >= 3:
        print("  RETIRE this pack. Don't charge it again unattended and don't fly it.")
    elif w == 2:
        print("  MARGINAL. Not for the autonomous mission. Ground tests only until you've compared it with a known-good pack.")
    else:
        print("  Looks healthy enough to fly. Re-run this after each charge cycle for a few cycles to watch the trend.")
    if a.charged and max(rest) > 4.22:
        print("\n  CHARGER WARNING: the cells rested above 4.20 V after charging. Stop using this charger/supply "
              "combination until it's checked.")
    print("\nNote: a multimeter test can show a bad pack but can't prove a good one. The real proof is flying the "
          "same drone on a known-good pack and watching whether motor 4 still flags thrust loss.")


if __name__ == "__main__":
    main()
