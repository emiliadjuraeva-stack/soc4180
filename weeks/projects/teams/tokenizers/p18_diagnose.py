"""Where does the remaining error come from? Twin vs learned, one shape, T = 3 s.

    uv run p18_diagnose.py                       # seed 0, circle
    uv run p18_diagnose.py --seed 1 --shape heart

Prints, for the twin (theta = 0) and the learned theta:
  - the RMS error over the whole drawing and with the first 0.5 / 1.0 / 1.5 s left out
    (if the RMS drops a lot, the error is a start-up transient, not the drawing itself);
  - the mean offset of the palm from the ideal shape (a constant shift, in mm);
  - the time shift tau that makes the ideal shape fit the palm best (a lag, in ms),
    to compare with the learned lead.
Needs learned_drawing/learned_seed<N>.json from the main run. Read-only: changes nothing.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib

import numpy as np

import p18_drawing_rl as m
from p18_drawing_rl import CENTRE, HERE, N_PARAM, SHAPES, T_TRAIN, command, draw


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--shape", default="circle", choices=SHAPES)
    ap.add_argument("--dir", default=str(HERE / "learned_drawing"))
    ap.add_argument("--phase", type=float, default=0.0,
                    help="start the shape this many degrees later (try 180): does the big error stay at the same TIME or the same PLACE?")
    args = ap.parse_args()
    if args.phase:
        orig = m.shape
        m.shape = lambda name, phi: orig(name, phi + math.radians(args.phase))   # draw() looks `shape` up at call time

    from soc4180.actions import G1

    best = np.array(json.loads((pathlib.Path(args.dir) / f"learned_seed{args.seed}.json").read_text(encoding="utf-8"))["best"])
    lead, scale, shift = command(best)
    print(f"learned theta -> lead {lead * 1000:.0f} ms, scale {scale:.3f}, shift (mm) {np.round(shift * 1000, 1)}\n")

    g = G1()
    for label, th in (("twin", np.zeros(N_PARAM)), ("learned", best)):
        g.reset()
        rms, worst, fell, (t, P, want) = draw(th, args.shape, T_TRAIN, g=g, record=True)
        e = np.linalg.norm(P - want, axis=1) * 1000.0
        print(f"== {label}: RMS {rms:.2f} mm, worst {worst:.1f} mm, {'FELL' if fell else 'stood'}")
        for skip in (0.0, 0.5, 1.0, 1.5):
            keep = t >= skip
            print(f"   RMS without the first {skip:.1f} s: {np.sqrt(np.mean(e[keep] ** 2)):.2f} mm")
        print(f"   error at t = 0: {e[0]:.1f} mm; at the end: {e[-1]:.1f} mm")
        edges = np.arange(0.0, T_TRAIN + 0.01, 0.5)
        prof = [np.sqrt(np.mean(e[(t >= a) & (t < b + 1e-9)] ** 2)) for a, b in zip(edges[:-1], edges[1:])]
        print("   RMS per 0.5 s window:", "  ".join(f"{x:.1f}" for x in prof))
        print(f"   mean offset of the palm (x, y, z): {np.round((P - want).mean(axis=0) * 1000, 1)} mm")

        sub = slice(None, None, 4)                       # every 4th sample is enough
        taus = np.arange(-0.15, 0.1501, 0.01)
        errs = []
        for tau in taus:
            w = np.array([g.to_world(CENTRE + np.array([0.0, *m.shape(args.shape, 2 * math.pi * (tt - tau) / T_TRAIN)]))
                          for tt in t[sub]])
            errs.append(np.sqrt(np.mean(np.sum((P[sub] - w) ** 2, axis=1))) * 1000.0)
        k = int(np.argmin(errs))
        print(f"   best time shift tau = {taus[k] * 1000:+.0f} ms (RMS {errs[k]:.2f} mm there; "
              f"tau > 0 means the palm lags the ideal)\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
