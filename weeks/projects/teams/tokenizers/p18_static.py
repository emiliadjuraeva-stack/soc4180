"""Why does the error grow at the end of the drawing? A check with no learning and no lead (theta = 0).

    uv run p18_static.py --slow          # circle, start phase 0, plus a very slow drawing (T = 30 s)
    uv run p18_static.py --phase 180     # the same shape started 180 degrees later

Part 1 (always): the robot is sent to every 8th commanded waypoint and HELD there for 2 s, so there is
no lag. It prints how far the palm is from the ideal point at that waypoint (the STATIC error).
  - The first and the last waypoint ask for the same point. If their static errors differ a lot, the
    pose found by the IK for the last waypoint is not the same as for the first one.
Part 2 (--slow): the drawing itself, but 10 times slower, error per window. If the error at the
  end is still large, it is not a lag.
Read-only: changes nothing in your results.
"""

from __future__ import annotations

import argparse
import math

import numpy as np

import p18_drawing_rl as m
from p18_drawing_rl import CENTRE, HAND, N_PARAM, N_WAY, SHAPES, command, draw


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shape", default="circle", choices=SHAPES)
    ap.add_argument("--phase", type=float, default=0.0, help="start the shape this many degrees later")
    ap.add_argument("--slow", action="store_true", help="also draw with T = 30 s (only with the default seeding)")
    ap.add_argument("--seed-mode", default="sequential", choices=("sequential", "first"),
                    help="sequential: every waypoint's IK starts from the previous one (what draw() does); "
                         "first: every waypoint's IK starts from the first waypoint's pose")
    args = ap.parse_args()

    from soc4180.actions import G1

    if args.phase:
        orig = m.shape
        m.shape = lambda name, phi: orig(name, phi + math.radians(args.phase))   # draw() looks `shape` up at call time

    g = G1()
    th = np.zeros(N_PARAM)                                   # the twin: no lead, no scale, no shift
    _, scale, shift = command(th)
    cmd = lambda phi: CENTRE + shift + np.array([0.0, *(scale * np.array(m.shape(args.shape, phi)))])   # noqa: E731
    ideal = lambda phi: CENTRE + np.array([0.0, *m.shape(args.shape, phi)])                                # noqa: E731

    first, _ = g._reach_pose(HAND, cmd(0.0), base=g.pose.copy())
    base, poses, infos = g.pose.copy(), [], []
    for ph in np.linspace(0.0, 2 * math.pi, N_WAY + 1):      # the same loop as in draw() when seed-mode is sequential
        seed = first if args.seed_mode == "first" else base
        base, info = g._reach_pose(HAND, cmd(ph), base=seed)
        poses.append(base.copy())
        infos.append(info)
    print(f"shape {args.shape}, start phase {args.phase:g} deg, IK seeding: {args.seed_mode}")
    print(f"IK result for the first waypoint: {repr(infos[0])[:90]}")
    print(f"IK result for the last waypoint : {repr(infos[-1])[:90]}\n")

    print("PART 1: static error at held waypoints (2 s hold each)")
    for k in range(0, N_WAY + 1, 8):
        g._act(f"hold {k}", [(2.0, poses[k])])
        palm = g.palm(HAND).copy()
        want = g.to_world(ideal(2 * math.pi * k / N_WAY))
        d = (palm - want) * 1000.0
        print(f"  waypoint {k:2d} (shape angle {360 * k / N_WAY:3.0f} deg): static error {np.linalg.norm(d):5.1f} mm, "
              f"vector (x, y, z) {np.round(d, 1)} mm")

    if args.slow and args.seed_mode == "sequential":
        g.reset()
        T = 30.0
        print(f"\nPART 2: the drawing at T = {T:g} s (10x slower than usual)")
        rms, worst, fell, (t, P, want) = draw(th, args.shape, T, g=g, record=True)
        e = np.linalg.norm(P - want, axis=1) * 1000.0
        edges = np.linspace(0.0, T, 7)
        prof = [np.sqrt(np.mean(e[(t >= a) & (t < b + 1e-9)] ** 2)) for a, b in zip(edges[:-1], edges[1:])]
        print(f"  RMS {rms:.2f} mm, worst {worst:.1f} mm, {'FELL' if fell else 'stood'}")
        print("  RMS per window of 5 s:", "  ".join(f"{x:.1f}" for x in prof))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
