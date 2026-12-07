"""Ablation: which of the learned numbers does the work, and which one only fits the practised circle?

    uv run p18_ablate.py                  # seed 0, writes ablation.csv
    uv run p18_ablate.py --seed 1

Variants (all at T = 3 s), each a copy of the learned theta with some numbers set back to 0:
    twin        theta = 0
    learned     the full learned theta
    lead only   only the lead (time shift) kept
    shift only  only the centre shift (dx, dy, dz) kept
Each is drawn on circle / heart / square, starting the shape at phase 0 (as trained) and 180 degrees
(a start point it never practised). Every number goes to ablation.csv.
Needs learned_drawing/learned_seed<N>.json from the main run. Read-only: changes nothing else.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import pathlib

import numpy as np

import p18_drawing_rl as m
from p18_drawing_rl import HERE, N_PARAM, SHAPES, T_TRAIN, command, draw


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dir", default=str(HERE / "learned_drawing"))
    ap.add_argument("--out", default=str(HERE / "ablation.csv"))
    ap.add_argument("--seed-mode", default="sequential", choices=("sequential", "first"),
                    help="how the IK poses are computed (same switch as in p18_drawing_rl.py)")
    args = ap.parse_args()
    os.environ["P18_SEED_MODE"] = args.seed_mode

    from soc4180.actions import G1

    best = np.array(json.loads((pathlib.Path(args.dir) / f"learned_seed{args.seed}.json").read_text(encoding="utf-8"))["best"])
    lead_only, shift_only = np.zeros(N_PARAM), np.zeros(N_PARAM)
    lead_only[0] = best[0]
    shift_only[2:5] = best[2:5]
    variants = {"twin": np.zeros(N_PARAM), "learned": best, "lead only": lead_only, "shift only": shift_only}
    lead, scale, shift = command(best)
    print(f"IK seeding: {args.seed_mode}")
    print(f"learned theta -> lead {lead * 1000:.0f} ms, scale {scale:.3f}, shift (mm) {np.round(shift * 1000, 1)}\n")

    orig = m.shape
    g = G1()
    rows = []
    for phase in (0, 180):
        m.shape = lambda name, phi, ph=phase: orig(name, phi + math.radians(ph))   # draw() looks `shape` up at call time
        for shp in SHAPES:
            for label, th in variants.items():
                g.reset()
                rms, worst, fell = draw(th, shp, T_TRAIN, g=g)
                rows.append(dict(seed=args.seed, phase_deg=phase, shape=shp, variant=label,
                                 rms_mm=round(rms, 2), worst_mm=round(worst, 2), fell=int(fell)))
    m.shape = orig

    with open(args.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows to {args.out}\n")

    print(f"{'phase':>5} {'shape':>7}  " + "  ".join(f"{v:>10}" for v in variants) + "   (RMS, mm)")
    for phase in (0, 180):
        for shp in SHAPES:
            cells = [next(r for r in rows if r["phase_deg"] == phase and r["shape"] == shp and r["variant"] == v)["rms_mm"]
                     for v in variants]
            print(f"{phase:>5} {shp:>7}  " + "  ".join(f"{c:>10.2f}" for c in cells))
    print(f"\nfell in any run: {any(r['fell'] for r in rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
