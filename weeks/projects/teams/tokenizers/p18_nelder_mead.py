"""CHECK B from proposal.md: does RL beat a plain non-learning optimiser on the same five numbers?

    uv run p18_nelder_mead.py                    # starts 0 1 2, writes nelder_mead.csv and prints CHECK B
    uv run p18_nelder_mead.py --seeds 0          # one start, faster
    uv run p18_nelder_mead.py --max-seconds 3600 # stop after an hour; run again to resume

THE CONTROL. Nelder-Mead (downhill simplex, no gradients, no learning) on the same five numbers theta,
the same reward as the RL learner (G = -RMS / 10 mm, -10 if the robot falls; drawn on the circle at
T = 3 s, phase 0), the same bounds (command() clips theta to +-1), the same IK seeding as run 2 (first)
and the same budget: 403 drawings, which is what one RL seed used (31 updates x 13 drawings).
Three different starting points: start <N> is drawn from numpy's generator seeded with [1000, N],
uniform in [-0.5, 0.5] for each number. Nelder-Mead is written out below (numpy only), so no new
dependency is needed.

CHECK B (copied unchanged from proposal.md, written 2026-12-08 before this script was run):
in every seed, RL's circle RMS <= 0.8 x Nelder-Mead's RMS.
RL's RMS is read from results_fixed.csv (who = learned, shape = circle, T_s = 3.0, same seed number).
The prediction is that CHECK B FAILS (RL does not beat Nelder-Mead by 20 %). A FAIL is reported as a FAIL.
Commit this file BEFORE the first run, so the rule is on record before the result.

Every evaluated theta is saved in nelder_mead/nm_seed<N>.json, so the run can be resumed and checked.
The final table also draws the best theta on the heart, the square and the star (for comparison with RL).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import pathlib
import time

import numpy as np

from p18_drawing_rl import HERE, N_PARAM, T_TRAIN, command, draw

BUDGET = 31 * 13        # drawings per RL seed: (updates + 1) x (2 * pairs + 1) with the defaults 30 and 6
STEP = 0.3              # size of the first simplex (the same as the RL exploration sigma)
B_NEEDED = 0.80         # CHECK B: RL RMS <= this x Nelder-Mead RMS, in every seed


def start_point(seed):
    return np.random.default_rng([1000, seed]).uniform(-0.5, 0.5, N_PARAM)


class Objective:
    """f(theta) = RMS / 10 mm (+10 if the robot fell) = -reward. Every call is one drawing, logged and cached."""

    def __init__(self, path, budget, deadline):
        self.path, self.budget, self.deadline = path, budget, deadline
        self.log = json.loads(path.read_text(encoding="utf-8"))["evals"] if path.exists() else []
        self.replay = list(self.log)        # resume: earlier drawings are read back, not redrawn

    class Stop(Exception):
        pass

    def __call__(self, theta):
        theta = np.clip(np.asarray(theta, float), -1.0, 1.0)
        if self.replay:
            e = self.replay.pop(0)
            if np.allclose(e["theta"], theta):
                return e["f"]
            raise RuntimeError(f"{self.path} does not match this run; delete it to start again")
        if len(self.log) >= self.budget or time.time() > self.deadline:
            raise Objective.Stop
        rms, worst, fell = draw(theta)
        f = rms / 10.0 + (10.0 if fell else 0.0)
        self.log.append(dict(theta=theta.tolist(), f=f, rms_mm=rms, worst_mm=worst, fell=int(fell)))
        self.path.write_text(json.dumps(dict(evals=self.log), indent=1), encoding="utf-8")
        return f


def nelder_mead(f, x0, step):
    """Standard Nelder-Mead (reflection 1, expansion 2, contraction 0.5, shrink 0.5). Runs until f raises Stop."""
    n = len(x0)
    xs = [np.array(x0, float)] + [np.array(x0, float) + step * np.eye(n)[i] for i in range(n)]
    xs = [np.clip(x, -1.0, 1.0) for x in xs]
    fs = [f(x) for x in xs]
    while True:
        order = np.argsort(fs)
        xs, fs = [xs[i] for i in order], [fs[i] for i in order]
        c = np.mean(xs[:-1], axis=0)
        xr = np.clip(c + (c - xs[-1]), -1.0, 1.0)
        fr = f(xr)
        if fs[0] <= fr < fs[-2]:
            xs[-1], fs[-1] = xr, fr
        elif fr < fs[0]:
            xe = np.clip(c + 2.0 * (c - xs[-1]), -1.0, 1.0)
            fe = f(xe)
            xs[-1], fs[-1] = (xe, fe) if fe < fr else (xr, fr)
        else:
            xc = np.clip(c + 0.5 * (xs[-1] - c), -1.0, 1.0)
            fc = f(xc)
            if fc < fs[-1]:
                xs[-1], fs[-1] = xc, fc
            else:
                for i in range(1, n + 1):
                    xs[i] = xs[0] + 0.5 * (xs[i] - xs[0])
                    fs[i] = f(xs[i])


def rl_circle_rms(path, seed):
    with open(path, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if int(r["seed"]) == seed and r["who"] == "learned" and r["shape"] == "circle" and float(r["T_s"]) == T_TRAIN:
                return float(r["rms_mm"])
    raise LookupError(f"no learned circle row for seed {seed} at T = {T_TRAIN} in {path}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--budget", type=int, default=BUDGET)
    ap.add_argument("--max-seconds", type=float, default=1e9, help="stop after this long; run again to resume")
    ap.add_argument("--dir", default=str(HERE / "nelder_mead"))
    ap.add_argument("--rl", default=str(HERE / "results_fixed.csv"), help="RL results to compare with (run 2)")
    ap.add_argument("--seed-mode", default="first", choices=("sequential", "first"))
    ap.add_argument("--out", default=str(HERE / "nelder_mead.csv"))
    args = ap.parse_args()
    os.environ["P18_SEED_MODE"] = args.seed_mode
    d = pathlib.Path(args.dir)
    d.mkdir(parents=True, exist_ok=True)
    deadline = time.time() + args.max_seconds

    best = {}
    for seed in args.seeds:
        f = Objective(d / f"nm_seed{seed}.json", args.budget, deadline)
        try:
            nelder_mead(f, start_point(seed), STEP)
        except Objective.Stop:
            pass
        done = len(f.log) >= args.budget
        if not f.log:
            print(f"start {seed}: no drawing made yet\n\nNelder-Mead paused: run the same command again to continue")
            return 0
        b = min(f.log, key=lambda e: e["f"])
        best[seed] = np.array(b["theta"])
        print(f"start {seed}: {len(f.log)}/{args.budget} drawings{'' if done else ' (paused)'}; best circle RMS {b['rms_mm']:.2f} mm")
        if not done:
            print("\nNelder-Mead paused: run the same command again to continue")
            return 0

    rows = []
    for seed in args.seeds:
        lead, scale, shift = command(best[seed])
        for shp in ("circle", "heart", "square", "star"):
            rms, worst, fell = draw(best[seed], shp, T_TRAIN)
            rows.append(dict(seed=seed, who="nelder-mead", shape=shp, T_s=T_TRAIN, rms_mm=round(rms, 2), worst_mm=round(worst, 2),
                             fell=int(fell), drawings=args.budget, lead_s=round(lead, 3), scale=round(scale, 3),
                             dx_mm=round(shift[0] * 1000, 1), dy_mm=round(shift[1] * 1000, 1), dz_mm=round(shift[2] * 1000, 1)))
    with open(args.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {len(rows)} rows to {args.out}\n")

    ok = True
    print(f"circle RMS in mm at T = {T_TRAIN:g} s, same budget ({args.budget} drawings)")
    for seed in args.seeds:
        nm = next(r for r in rows if r["seed"] == seed and r["shape"] == "circle")["rms_mm"]
        rl = rl_circle_rms(args.rl, seed)
        ok &= rl <= B_NEEDED * nm
        print(f"  seed {seed}   RL {rl:.2f}   Nelder-Mead {nm:.2f}   RL / NM = {rl / nm:.2f}")
    print(f"\nCHECK B {'PASS' if ok else 'FAIL'}  (rule: in every seed RL's circle RMS <= {B_NEEDED:.0%} of Nelder-Mead's)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
