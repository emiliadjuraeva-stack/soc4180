"""A brush in the hand: does the learned correction survive a heavier hand?

    uv run p18_payload.py                  # fixed-pose experiment, seeds 0 1 2, writes payload.csv

The learner never saw a payload. Here extra mass (a brush and a palette) is added to the right
hand, and the circle and the heart are drawn with
    twin        theta = 0
    learned     the full learned theta (lead + scale + shift)
    lead only   only the lead (the part that was measured as a lag of ~30 ms)
for payloads of 0, 0.25, 0.5 and 1.0 kg.
CHECK PAYLOAD (decided 2026-12-08, before the first run): at 0.5 kg, in EVERY seed, the learned RMS
is at most 70% of the twin's on the circle and on the heart, and the robot stands.
Needs learned_drawing_fixed/learned_seed<N>.json. The model's mass is changed only inside this
script and restored at the end.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import pathlib

import mujoco
import numpy as np

from p18_drawing_rl import HERE, N_PARAM, T_TRAIN, draw

PAYLOADS = (0.0, 0.25, 0.5, 1.0)
SHAPES2 = ("circle", "heart")
NEEDED = 0.30


def hand_body(model):
    names = [(i, mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i) or "") for i in range(model.nbody)]
    for key in ("right_hand_palm", "right_wrist_yaw", "right_hand"):
        for i, n in names:
            if key in n:
                return i, n
    raise SystemExit("no right hand or wrist body found; bodies with 'right': " + ", ".join(n for _, n in names if "right" in n))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--dir", default=str(HERE / "learned_drawing_fixed"))
    ap.add_argument("--seed-mode", default="first", choices=("sequential", "first"))
    ap.add_argument("--out", default=str(HERE / "payload.csv"))
    args = ap.parse_args()
    os.environ["P18_SEED_MODE"] = args.seed_mode

    from soc4180.actions import G1

    g = G1()
    bid, bname = hand_body(g.model)
    base_mass = float(g.model.body_mass[bid])
    print(f"payload goes on body '{bname}' (its own mass {base_mass:.3f} kg)\n")

    variants = {"twin": np.zeros(N_PARAM)}
    for seed in args.seeds:
        best = np.array(json.loads((pathlib.Path(args.dir) / f"learned_seed{seed}.json").read_text(encoding="utf-8"))["best"])
        lead_only = np.zeros(N_PARAM)
        lead_only[0] = best[0]
        variants[f"learned s{seed}"] = best
        variants[f"lead only s{seed}"] = lead_only

    rows = []
    try:
        for payload in PAYLOADS:
            g.model.body_mass[bid] = base_mass + payload
            mujoco.mj_setConst(g.model, g.data)
            for shp in SHAPES2:
                for label, th in variants.items():
                    g.reset()
                    rms, worst, fell = draw(th, shp, T_TRAIN, g=g)
                    rows.append(dict(payload_kg=payload, shape=shp, variant=label, rms_mm=round(rms, 2),
                                     worst_mm=round(worst, 2), fell=int(fell)))
            print(f"payload {payload:g} kg done")
    finally:
        g.model.body_mass[bid] = base_mass
        mujoco.mj_setConst(g.model, g.data)

    with open(args.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {len(rows)} rows to {args.out}\n")

    get = lambda p, shp, v: next(r for r in rows if r["payload_kg"] == p and r["shape"] == shp and r["variant"] == v)   # noqa: E731
    for shp in SHAPES2:
        print(f"{shp}: RMS in mm (twin / learned / lead only), mean of the seeds")
        for p in PAYLOADS:
            tw = get(p, shp, "twin")["rms_mm"]
            le = np.mean([get(p, shp, f"learned s{s}")["rms_mm"] for s in args.seeds])
            lo = np.mean([get(p, shp, f"lead only s{s}")["rms_mm"] for s in args.seeds])
            print(f"  {p:4g} kg   {tw:6.2f} / {le:6.2f} / {lo:6.2f}")
    t0 = get(0.0, SHAPES2[0], "twin")["rms_mm"]
    t1 = get(PAYLOADS[-1], SHAPES2[0], "twin")["rms_mm"]
    if abs(t0 - t1) < 0.005:
        print("\nWARNING: the twin is identical at 0 and 1 kg: the added mass probably had no effect "
              "(reset() may rebuild the model). Do not use these numbers.")
    ok = all((not get(0.5, shp, f"learned s{s}")["fell"]) and
             get(0.5, shp, f"learned s{s}")["rms_mm"] <= (1 - NEEDED) * get(0.5, shp, "twin")["rms_mm"]
             for s in args.seeds for shp in SHAPES2)
    print(f"\nfell in any run: {any(r['fell'] for r in rows)}")
    print(f"CHECK PAYLOAD {'PASS' if ok else 'FAIL'}  (rule: at 0.5 kg, in every seed, learned <= {1 - NEEDED:.0%} of the twin's "
          f"on circle and heart, and the robot stands)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
