"""Gallery: two NEW shapes (star, infinity) that neither the learner nor the main test ever saw.

    uv run p18_gallery.py                         # the fixed-pose experiment: learned_drawing_fixed, seeds 0 1 2
    uv run p18_gallery.py --seeds 0               # one seed, faster

For each seed it draws the star and the infinity with theta = 0 (twin) and with the learned theta
(trained on the circle only), prints the table, writes gallery.csv and gallery_seed<N>.png
(ideal dashed, twin red, learned green; needs matplotlib), and decides CHECK GALLERY:
the rule (decided 2026-12-08, before the first run): in EVERY seed the learned RMS on BOTH new shapes
is at most 50% of the twin's, and the robot stands.
Needs learned_drawing_fixed/learned_seed<N>.json. Read-only otherwise.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import pathlib

import numpy as np

from p18_drawing_rl import EXTRA_SHAPES, HERE, N_PARAM, T_TRAIN, command, draw

GALLERY_NEEDED = 0.50


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--dir", default=str(HERE / "learned_drawing_fixed"))
    ap.add_argument("--seed-mode", default="first", choices=("sequential", "first"),
                    help="how the IK poses are computed; the final experiment uses first")
    ap.add_argument("--out", default=str(HERE / "gallery.csv"))
    ap.add_argument("--plot", default="gallery", help="prefix of the PNG files; empty string: no pictures")
    args = ap.parse_args()
    os.environ["P18_SEED_MODE"] = args.seed_mode

    from soc4180.actions import G1

    g = G1()
    rows, traces = [], {}
    for seed in args.seeds:
        best = np.array(json.loads((pathlib.Path(args.dir) / f"learned_seed{seed}.json").read_text(encoding="utf-8"))["best"])
        lead, scale, shift = command(best)
        for shp in EXTRA_SHAPES:
            for who, th in (("twin", np.zeros(N_PARAM)), ("learned", best)):
                g.reset()
                rms, worst, fell, tr = draw(th, shp, T_TRAIN, g=g, record=True)
                traces[(seed, shp, who)] = (rms, tr)
                rows.append(dict(seed=seed, who=who, shape=shp, T_s=T_TRAIN, rms_mm=round(rms, 2), worst_mm=round(worst, 2),
                                 fell=int(fell), seed_mode=args.seed_mode))
    with open(args.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows to {args.out}\n")

    get = lambda s, who, shp: next(r for r in rows if r["seed"] == s and r["who"] == who and r["shape"] == shp)   # noqa: E731
    ok = True
    print("RMS in mm at T = 3 s, twin -> learned (reduction)")
    for seed in args.seeds:
        cells = []
        for shp in EXTRA_SHAPES:
            a, b = get(seed, "twin", shp), get(seed, "learned", shp)
            cells.append(f"{shp}: {a['rms_mm']:.2f} -> {b['rms_mm']:.2f} ({100 * (1 - b['rms_mm'] / a['rms_mm']):.0f}%)")
            ok &= (not b["fell"]) and b["rms_mm"] <= (1 - GALLERY_NEEDED) * a["rms_mm"]
        print(f"  seed {seed}   " + "   ".join(cells))
    print(f"\nCHECK GALLERY {'PASS' if ok else 'FAIL'}  (rule: in every seed the learned RMS on both new shapes <= "
          f"{1 - GALLERY_NEEDED:.0%} of the twin's and the robot stands)")

    if args.plot:
        try:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError:
            print("matplotlib is not installed; skipping the pictures")
            return 0
        for seed in args.seeds:
            fig, axes = plt.subplots(1, len(EXTRA_SHAPES), figsize=(4 * len(EXTRA_SHAPES), 4))
            for ax, shp in zip(axes, EXTRA_SHAPES):
                for who, col in (("twin", "tab:red"), ("learned", "tab:green")):
                    rms, (t, P, want) = traces[(seed, shp, who)]
                    ax.plot(P[:, 1] * 100, P[:, 2] * 100, color=col, lw=1.2, label=f"{who} ({rms:.1f} mm)")
                ax.plot(want[:, 1] * 100, want[:, 2] * 100, "k--", lw=1, label="ideal")
                ax.set_title(shp)
                ax.set_aspect("equal")
                ax.legend(fontsize=7)
            out = f"{args.plot}_seed{seed}.png"
            fig.savefig(out, dpi=120, bbox_inches="tight")
            print("saved", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
