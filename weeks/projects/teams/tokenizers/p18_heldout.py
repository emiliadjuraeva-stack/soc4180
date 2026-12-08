"""CHECK A from proposal.md: the held-out star, started at phase 0 AND 180 degrees, with the run-2 thetas.

    uv run p18_heldout.py                 # seeds 0 1 2, writes heldout.csv and prints CHECK A
    uv run p18_heldout.py --seeds 0       # one seed, faster

The learner only ever drew the circle, starting at phase 0. Here the star (never practised) is drawn
starting at phase 0 and at phase 180 degrees (a start point never practised either), with
    twin      theta = 0
    learned   the run-2 theta (learned_drawing_fixed/learned_seed<N>.json, IK seeded from the first waypoint)

CHECK A (the rule is copied unchanged from proposal.md, written 2026-12-08 before this script was run):
on the star, at both start phases, in every seed, learned RMS <= 0.5 x twin RMS and the robot stands.
Commit this file BEFORE the first run, so the rule is on record before the result.

p18_gallery.py is a different, earlier test (star and infinity, phase 0 only, its own CHECK GALLERY).
Read-only: changes nothing else.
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
from p18_drawing_rl import HERE, N_PARAM, T_TRAIN, draw

SHAPE = "star"
PHASES = (0, 180)
A_NEEDED = 0.50         # CHECK A: learned RMS <= (1 - this) * twin RMS


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--dir", default=str(HERE / "learned_drawing_fixed"))
    ap.add_argument("--seed-mode", default="first", choices=("sequential", "first"),
                    help="how the IK poses are computed; run 2 (the final experiment) uses first")
    ap.add_argument("--out", default=str(HERE / "heldout.csv"))
    args = ap.parse_args()
    os.environ["P18_SEED_MODE"] = args.seed_mode

    from soc4180.actions import G1

    orig = m.shape
    g = G1()
    rows = []
    try:
        for seed in args.seeds:
            best = np.array(json.loads((pathlib.Path(args.dir) / f"learned_seed{seed}.json").read_text(encoding="utf-8"))["best"])
            for phase in PHASES:
                m.shape = lambda name, phi, ph=phase: orig(name, phi + math.radians(ph))   # draw() looks `shape` up at call time
                for who, th in (("twin", np.zeros(N_PARAM)), ("learned", best)):
                    g.reset()
                    rms, worst, fell = draw(th, SHAPE, T_TRAIN, g=g)
                    rows.append(dict(seed=seed, phase_deg=phase, shape=SHAPE, who=who, T_s=T_TRAIN,
                                     rms_mm=round(rms, 2), worst_mm=round(worst, 2), fell=int(fell), seed_mode=args.seed_mode))
    finally:
        m.shape = orig

    with open(args.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows to {args.out}\n")

    get = lambda s, ph, who: next(r for r in rows if r["seed"] == s and r["phase_deg"] == ph and r["who"] == who)  # noqa: E731
    ok = True
    print(f"{SHAPE}, RMS in mm at T = {T_TRAIN:g} s, twin -> learned (reduction)")
    for seed in args.seeds:
        cells = []
        for ph in PHASES:
            a, b = get(seed, ph, "twin"), get(seed, ph, "learned")
            cells.append(f"phase {ph:>3}: {a['rms_mm']:.2f} -> {b['rms_mm']:.2f} ({100 * (1 - b['rms_mm'] / a['rms_mm']):.0f}%)")
            ok &= (not b["fell"]) and b["rms_mm"] <= (1 - A_NEEDED) * a["rms_mm"]
        print(f"  seed {seed}   " + "   ".join(cells))
    print(f"\nCHECK A {'PASS' if ok else 'FAIL'}  (rule: on the star, at start phases 0 and 180, in every seed the learned "
          f"RMS <= {1 - A_NEEDED:.0%} of the twin's and the robot stands)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
