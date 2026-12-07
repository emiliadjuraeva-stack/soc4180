"""G1 the Artist: can RL teach the G1 to cancel its own hand error and draw a shape accurately?

    uv run p18_drawing_rl.py --seeds 0                 # learn seed 0, test it, write results.csv
    uv run p18_drawing_rl.py --seeds 0 1 2 --no-viewer # three seeds, headless (what the report needs)
    uv run p18_drawing_rl.py --replay 0                # watch seed 0's learned drawing in the viewer
    uv run p18_drawing_rl.py --replay 0 --twin         # ... and the untrained twin
    uv run p18_drawing_rl.py --plot results            # save PNGs of ideal / twin / learned traces (needs matplotlib)

THE TASK. The right hand traces a shape in the air in front of the chest: a circle (8 cm radius) in
3 s. The robot commands the hand through the shape with IK, but the real palm does not follow
perfectly: servos sag under the arm's weight and lag behind the command. The error between where the
palm is and where the ideal shape says it should be is the number to beat (RMS, millimetres).

THE LEARNER is week 8's antithetic parameter-space policy gradient, on five numbers that correct the
command (the same learner as the P16 example, a different thing to learn):

    theta[0]  lead     command the shape this many seconds AHEAD (cancels lag)         +-0.15 s
    theta[1]  scale    draw the commanded shape bigger or smaller (cancels shrinking)  x exp(0.3 theta)
    theta[2:5] shift   move the commanded centre by (dx, dy, dz) (cancels sag)         +-2 cm each

    repeat: draw PAIRS random directions eps; draw the circle with theta +- sigma*eps;
            G = -RMS error / 10 mm  (and -10 if the robot fell);   theta <- theta + lr * mean[(G+ - G-) eps] / (2 sigma)

TWIN. The same drawing with theta = 0 (no correction, NOT trained).
GENERALISATION. The learner only ever draws the circle. It is tested on a heart and a square it never
saw: does the correction transfer, or did it memorise the circle?

VIEWER. MuJoCo cannot draw a line in the air, so in --replay the palm's path is shown as red dots
and the ideal shape as blue dots.

Method (weeks/projects/README.md): prediction and CHECK are fixed BEFORE the final runs; every number in
the report comes from results.csv; a fall is judged by margins, never by a float read off the fall.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import pathlib
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent

# =============================================================================
# 1. QUESTION, PREDICTION and CHECK -- written 2026-12-06, before the first learning run.
# =============================================================================
QUESTION = ("Can policy-gradient RL, from the drawing error alone, learn five numbers that make the G1 "
            "trace a circle at least 40% more accurately -- and does that correction also help on a "
            "heart and a square it never practised?")
PREDICTION = (
    "In every seed the learned correction cuts the circle's RMS error at T = 3 s by at least 40% "
    "compared with the untrained twin (twin about 10-11 mm in my probe, so learned <= about 6 mm). "
    "Reason: most of the error is a roughly constant offset and a lag, and the five numbers can "
    "cancel exactly those. On the heart and the square I expect a smaller gain (10-30%): the offset "
    "carries over, the shape-specific part does not. The robot stands in every run.")
IMPROVE_NEEDED = 0.40       # CHECK: learned RMS <= (1 - this) * twin RMS on the circle AND stands, in EVERY seed
TRANSFER_NEEDED = 0.10      # CHECK TRANSFER (decided 2026-12-07, before the final run): the same on the heart AND the square, 10%, in EVERY seed

# =============================================================================
# 2. Shapes, the drawing, the error.
# =============================================================================
HAND, N_WAY, T_TRAIN = "right", 48, 3.0
CENTRE = np.array([0.32, -0.16, 1.00])      # robot frame: 32 cm ahead, in front of the right shoulder, chest height
RADIUS = 0.08
SIGMA, LR, BOUND, N_PARAM = 0.3, 0.3, 1.0, 5
SHAPES = ("circle", "heart", "square")


def shape(name, phi):
    """Offset (y, z) in metres from the centre, phi in 0..2pi; the same size class as the circle."""
    if name == "circle":
        return RADIUS * math.cos(phi), RADIUS * math.sin(phi)
    if name == "heart":
        y = 16 * math.sin(phi) ** 3
        z = 13 * math.cos(phi) - 5 * math.cos(2 * phi) - 2 * math.cos(3 * phi) - math.cos(4 * phi)
        return RADIUS * y / 16.0, RADIUS * (z + 2.0) / 16.0 * 1.0
    if name == "square":                                      # a smooth square (superellipse, p = 6)
        c, s = math.cos(phi), math.sin(phi)
        k = (abs(c) ** 6 + abs(s) ** 6) ** (-1 / 6)
        return RADIUS * c * k * 0.9, RADIUS * s * k * 0.9
    raise ValueError(name)


def command(theta):
    """theta -> (lead seconds, scale, centre shift in metres)."""
    th = np.clip(np.asarray(theta, float), -BOUND, BOUND)
    return 0.15 * th[0], math.exp(0.3 * th[1]), 0.02 * th[2:5]


_ROBOT = None


def seed_mode():
    """"sequential": every waypoint's IK starts from the previous one (the original method).
    "first": every waypoint's IK starts from the first waypoint's pose (closes the loop).
    Read from an environment variable so that the worker processes see it too."""
    return os.environ.get("P18_SEED_MODE", "sequential")


def robot():
    """One G1 per worker process, reset between tries (building one takes memory and time)."""
    global _ROBOT
    from soc4180.actions import G1

    if _ROBOT is None:
        _ROBOT = G1()
    else:
        _ROBOT.reset()
    return _ROBOT


def draw(theta, name="circle", T=T_TRAIN, g=None, record=False, on_draw=None):
    """Draw `name` once with these corrections. Returns (rms mm, worst mm, fell[, trace]).

    on_draw(palm_position): optional callback, called on every tick of the drawing itself
    (not during the move to the start point). Used by the viewer to leave a trail.
    """
    from soc4180.actions import _Pose

    g = g or robot()
    lead, scale, shift = command(theta)
    ideal = lambda phi: CENTRE + np.array([0.0, *shape(name, phi)])                      # noqa: E731
    cmd = lambda phi: CENTRE + shift + np.array([0.0, *(scale * np.array(shape(name, phi)))])   # noqa: E731
    first = None
    if seed_mode() == "first":
        first, _ = g._reach_pose(HAND, cmd(0.0), base=g.pose.copy())
    base, poses = g.pose.copy(), []
    for ph in np.linspace(0.0, 2 * math.pi, N_WAY + 1):
        base, _ = g._reach_pose(HAND, cmd(ph), base=first if first is not None else base)
        poses.append(base.copy())
    g._act("to start", [(1.5, poses[0])])
    ts, ps = [], []

    prev = g.on_tick            # FIX: keep the caller's callback (the viewer's sync) instead of overwriting it

    def tick(gg):
        ts.append(gg.data.time)
        palm = gg.palm(HAND).copy()
        ps.append(palm)
        if on_draw is not None:
            on_draw(palm)
        if prev is not None:
            prev(gg)

    g.on_tick = tick
    t0 = g.data.time

    def pose_at(s):
        x = float(np.clip(s + lead / T, 0.0, 1.0)) * N_WAY
        i = int(min(math.floor(x), N_WAY - 1))
        return _Pose.blend(poses[i], poses[i + 1], x - i)

    try:
        g._run(T, pose_at)
    finally:
        g.on_tick = prev        # FIX: restore, not None
    t, P = np.array(ts) - t0, np.array(ps)
    want = np.array([g.to_world(ideal(2 * math.pi * tt / T)) for tt in t])
    e = np.linalg.norm(P - want, axis=1) * 1000.0
    out = (float(np.sqrt(np.mean(e ** 2))), float(e.max()), bool(g.fallen))
    return (*out, (t, P, want)) if record else out


# =============================================================================
# 3. The learner (week 8's), resumable, one process per try.
# =============================================================================
def reward(theta) -> float:
    rms, _, fell = draw(theta)
    return float(-rms / 10.0 - (10.0 if fell else 0.0))


def learn(seed, updates, pairs, jobs, path, max_seconds):
    if path.exists():
        st = json.loads(path.read_text(encoding="utf-8"))
        theta, best, best_G, k, history = np.array(st["theta"]), np.array(st["best"]), st["best_G"], st["k"], st["history"]
        print(f"seed {seed}: resumed at update {k}")
    else:
        theta, best, best_G, k, history = np.zeros(N_PARAM), np.zeros(N_PARAM), -1e9, 0, []
    started = time.time()
    print(f"{'update':>6} {'G(theta)':>9} {'RMS mm':>7} {'mean G of tries':>16}")
    with ProcessPoolExecutor(jobs) as ex:
        while k <= updates and time.time() - started < max_seconds:
            eps = np.random.default_rng([seed, k]).standard_normal((pairs, N_PARAM))
            tries = [theta] + [theta + SIGMA * e for e in eps] + [theta - SIGMA * e for e in eps]
            G = np.array(list(ex.map(reward, tries)))
            g0, Gp, Gm = G[0], G[1:1 + pairs], G[1 + pairs:]
            print(f"{k:6d} {g0:9.3f} {-10 * g0:7.2f} {np.mean(G[1:]):16.3f}", flush=True)
            history.append(dict(update=k, G=float(g0), rms_mm=float(-10 * g0), mean_tries=float(np.mean(G[1:]))))
            if g0 > best_G:
                best, best_G = theta.copy(), float(g0)
            if k < updates:
                theta = np.clip(theta + LR * np.mean((Gp - Gm)[:, None] * eps, axis=0) / (2 * SIGMA), -BOUND, BOUND)
            k += 1
            path.write_text(json.dumps(dict(theta=theta.tolist(), best=best.tolist(), best_G=best_G, k=k, seed=seed,
                                            history=history), indent=1), encoding="utf-8")
    done = k > updates
    print(f"seed {seed}: {'finished' if done else 'paused'} at update {k}; best RMS {-10 * best_G:.2f} mm")
    return best, done


def _test(args):
    theta, name, T = args
    rms, worst, fell = draw(theta, name, T)
    return rms, worst, fell


# =============================================================================
# 4. The method: test, results.csv, CHECK, replay, plot.
# =============================================================================
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="G1 the Artist: learn to draw accurately.")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--updates", type=int, default=30)
    ap.add_argument("--pairs", type=int, default=6)
    ap.add_argument("--jobs", type=int, default=0, help="worker processes (0: all cores, at most 2*pairs+1)")
    ap.add_argument("--max-seconds", type=float, default=1e9, help="stop learning after this long; run again to resume")
    ap.add_argument("--dir", default=str(HERE / "learned_drawing"))
    ap.add_argument("--out", default=str(HERE / "results.csv"))
    ap.add_argument("--no-viewer", action="store_true")
    ap.add_argument("--seed-mode", default="sequential", choices=("sequential", "first"),
                    help="how the IK poses of the shape are computed (use --dir and --out with new names for 'first')")
    ap.add_argument("--replay", type=int, metavar="SEED")
    ap.add_argument("--twin", action="store_true", help="with --replay: the untrained twin")
    ap.add_argument("--shape", default="circle", choices=SHAPES, help="with --replay")
    ap.add_argument("--plot", metavar="PREFIX", help="save PNGs of ideal / twin / learned traces for each seed")
    args = ap.parse_args(argv)
    os.environ["P18_SEED_MODE"] = args.seed_mode          # before any worker process starts
    jobs = args.jobs or min(os.cpu_count() or 1, 2 * args.pairs + 1)
    d = pathlib.Path(args.dir)
    d.mkdir(exist_ok=True)

    if args.replay is not None:
        st = json.loads((d / f"learned_seed{args.replay}.json").read_text(encoding="utf-8"))
        return show(np.zeros(N_PARAM) if args.twin else np.array(st["best"]), args.shape,
                    "untrained twin" if args.twin else f"learned, seed {args.replay}")

    print(f"QUESTION   {QUESTION}\nPREDICTION {PREDICTION}\n")
    thetas, unfinished = {}, False
    for seed in args.seeds:
        th, done = learn(seed, args.updates, args.pairs, jobs, d / f"learned_seed{seed}.json", args.max_seconds)
        thetas[seed], unfinished = th, unfinished or not done
    if unfinished:
        print("\nlearning paused: run the same command again to continue")
        return 0

    rows = []
    with ProcessPoolExecutor(jobs) as ex:
        for seed in args.seeds:
            for who, th in (("learned", thetas[seed]), ("twin", np.zeros(N_PARAM))):
                jobs_ = [(th, name, T) for name in SHAPES for T in (6.0, 3.0, 1.5)]
                for (_, name, T), (rms, worst, fell) in zip(jobs_, ex.map(_test, jobs_)):
                    lead, scale, shift = command(th)
                    rows.append(dict(seed=seed, who=who, shape=name, T_s=T, rms_mm=round(rms, 2), worst_mm=round(worst, 2),
                                     fell=int(fell), lead_s=round(lead, 3), scale=round(scale, 3),
                                     dx_mm=round(shift[0] * 1000, 1), dy_mm=round(shift[1] * 1000, 1), dz_mm=round(shift[2] * 1000, 1)))
    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {len(rows)} rows to {args.out}\n")

    get = lambda s, who, shp, T: next(r for r in rows if r["seed"] == s and r["who"] == who and r["shape"] == shp and r["T_s"] == T)  # noqa: E731
    print(f"{'seed':>4}  " + "  ".join(f"{shp + ' (twin -> learned, mm)':>34}" for shp in SHAPES[:1]) + "   heart            square")
    ok_all, ok_transfer = True, True
    for s in args.seeds:
        cells = []
        for shp in SHAPES:
            a, b = get(s, "twin", shp, T_TRAIN), get(s, "learned", shp, T_TRAIN)
            cells.append(f"{a['rms_mm']:5.1f} -> {b['rms_mm']:5.1f} ({100 * (1 - b['rms_mm'] / a['rms_mm']):+3.0f}%)")
        print(f"{s:>4}  " + "   ".join(cells))
        a, b = get(s, "twin", "circle", T_TRAIN), get(s, "learned", "circle", T_TRAIN)
        ok_all &= (not b["fell"]) and b["rms_mm"] <= (1 - IMPROVE_NEEDED) * a["rms_mm"]
        for shp in ("heart", "square"):
            a2, b2 = get(s, "twin", shp, T_TRAIN), get(s, "learned", shp, T_TRAIN)
            ok_transfer &= (not b2["fell"]) and b2["rms_mm"] <= (1 - TRANSFER_NEEDED) * a2["rms_mm"]
    print(f"\nCHECK {'PASS' if ok_all else 'FAIL'}  (rule: in every seed the learned circle RMS <= {1 - IMPROVE_NEEDED:.0%} "
          f"of the twin's and the robot stands)")
    print(f"CHECK TRANSFER {'PASS' if ok_transfer else 'FAIL'}  (rule: in every seed the learned heart AND square RMS <= "
          f"{1 - TRANSFER_NEEDED:.0%} of the twin's and the robot stands)")
    if args.plot:
        plot(args.plot, args.seeds, thetas)
    if not args.no_viewer and len(args.seeds) == 1:
        show(thetas[args.seeds[0]], "circle", f"learned, seed {args.seeds[0]}")
    return 0


def plot(prefix, seeds, thetas):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is not installed; skipping --plot")
        return
    from soc4180.actions import G1

    g = G1()
    for seed in seeds:
        fig, axes = plt.subplots(1, len(SHAPES), figsize=(4 * len(SHAPES), 4))
        for ax, name in zip(axes, SHAPES):
            for label, th, col in (("twin", np.zeros(N_PARAM), "tab:red"), ("learned", thetas[seed], "tab:green")):
                g.reset()
                rms, _, _, (t, P, want) = draw(th, name, T_TRAIN, g=g, record=True)
                ax.plot(P[:, 1] * 100, P[:, 2] * 100, color=col, lw=1.2, label=f"{label} ({rms:.1f} mm)")
            ax.plot(want[:, 1] * 100, want[:, 2] * 100, "k--", lw=1, label="ideal")
            ax.set_title(name)
            ax.set_aspect("equal")
            ax.legend(fontsize=7)
        out = f"{prefix}_seed{seed}.png"
        fig.savefig(out, dpi=120, bbox_inches="tight")
        print("saved", out)


def _dot(scn, pos, rgba, radius=0.004):
    """Add one small sphere to the viewer's user scene (MuJoCo cannot draw a line in the air)."""
    import mujoco

    if scn.ngeom >= scn.maxgeom:
        return
    mujoco.mjv_initGeom(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE,
                        np.array([radius, 0.0, 0.0]), np.asarray(pos, float),
                        np.eye(3).flatten(), np.array(rgba, dtype=np.float32))
    scn.ngeom += 1


def show(theta, name, label) -> int:
    """Run the drawing headless, record every frame, then replay it in the viewer (the template's method)."""
    import mujoco
    import soc4180
    from soc4180.actions import G1

    if soc4180.is_colab():
        print("the interactive viewer does not work in Colab; use --plot instead")
        return 0
    g1 = G1()
    frames, marks = [], []      # frames: (sim time, qpos); marks: (frame index, palm position) during the drawing only
    g1.on_tick = lambda g: frames.append((g.data.time, g.data.qpos.copy()))
    rms, worst, fell = draw(theta, name, T_TRAIN, g=g1, on_draw=lambda p: marks.append((len(frames), p)))
    g1.on_tick = None
    print(f"\n{label}, {name}: RMS error {rms:.1f} mm, worst {worst:.1f} mm, {'FELL' if fell else 'stood'}")
    print("replaying; blue dots = ideal shape, red dots = where the palm actually went; close the window to stop")

    ideal = [g1.to_world(CENTRE + np.array([0.0, *shape(name, ph)]))
             for ph in np.linspace(0.0, 2 * math.pi, 96, endpoint=False)]
    trail_pts = [p for _, p in marks][::10]
    trail_at = [i for i, _ in marks][::10]
    with soc4180.launch_viewer(g1.model, g1.data, passive=True) as viewer:
        has_scn = hasattr(viewer, "user_scn")
        if not has_scn:
            print("(this viewer has no user scene: the dots are not shown, only the arm)")
        while viewer.is_running():
            last_t, last_draw_t, shown = frames[0][0], -1.0, 0
            for i, (t, q) in enumerate(frames):
                if not viewer.is_running():
                    break
                if t - last_draw_t < 1 / 30:            # ~30 frames per second is enough to watch
                    continue
                g1.data.qpos[:] = q
                mujoco.mj_forward(g1.model, g1.data)
                if has_scn:
                    while shown < len(trail_at) and trail_at[shown] <= i:
                        shown += 1
                    with viewer.lock():
                        scn = viewer.user_scn
                        scn.ngeom = 0
                        for p in ideal:
                            _dot(scn, p, (0.2, 0.5, 1.0, 1.0), 0.003)
                        for p in trail_pts[:shown]:
                            _dot(scn, p, (1.0, 0.1, 0.1, 1.0), 0.004)
                viewer.sync()
                time.sleep(max(0.0, t - last_t))
                last_t, last_draw_t = t, t
            time.sleep(1.0)
    return 0

if __name__ == "__main__":
    sys.exit(main())
