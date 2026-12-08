# G1 the Artist

**Team:** Tokenizers

Can reinforcement learning teach the Unitree G1 humanoid (in MuJoCo) to cancel its own hand error and
draw a shape in the air accurately, and does the correction still work on shapes it never practised?

![Run 2, seed 0: ideal, twin and learned traces](results_fixed_seed0.png)

## The idea

The G1's right hand traces a shape in front of the chest: a circle of 8 cm radius drawn in 3 s.
The hand is moved along the shape with IK, but the palm does not follow the command exactly:
the servos sag under the arm's weight and lag behind the command. The **RMS distance between the
palm and the ideal shape (mm)** is the number we try to reduce.

The learner corrects the *command* with five numbers:

| θ        | Meaning                                     | What it cancels | Range        |
|----------|---------------------------------------------|-----------------|--------------|
| θ[0]     | lead: command the shape this far ahead      | lag             | ±0.15 s      |
| θ[1]     | scale: draw the commanded shape bigger/smaller | shrinking    | × e^(0.3·θ)  |
| θ[2:5]   | shift: move the centre by (dx, dy, dz)      | sag / offset    | ±2 cm each   |

**Learner:** antithetic parameter-space policy gradient (the week-8 learner, as in the P16 example).
Each update draws random directions ε, draws the circle with θ ± σε and moves θ along
`mean[(G+ − G−)·ε] / (2σ)`, where `G = −RMS / 10 mm` (−10 if the robot falls).

**Twin:** the same drawing with θ = 0 (no correction, not trained).

**Generalisation:** the learner only ever draws the circle. It is tested on a heart and a square,
plus a star and an infinity sign in the gallery, and with a payload in the hand.

## Results

All numbers come from the CSV files in this folder (T = 3 s, 3 learner seeds; the robot stood in every run).

### Run 2: IK seeded from the first waypoint (`results_fixed.csv`)

| Shape            | Twin RMS | Learned RMS (3 seeds) | Change        |
|------------------|---------:|----------------------:|---------------|
| circle (trained) | 5.73 mm  | 1.14 – 1.32 mm        | −77 … −80 %   |
| heart (unseen)   | 6.37 mm  | 1.44 mm               | −77 %         |
| square (unseen)  | 6.04 mm  | 1.19 – 1.35 mm        | −78 … −80 %   |
| star (gallery)   | 7.36 mm  | 1.75 – 1.88 mm        | −74 … −76 %   |
| infinity (gallery) | 5.79 mm | 1.21 – 1.40 mm       | −76 … −79 %   |

With a payload (`payload.csv`) the correction holds: at 0.5 kg the learned RMS is 1.11–1.34 mm on the
circle (twin 5.75) and 1.55–1.59 mm on the heart (twin 6.53). The "lead only" variant reaches about 2.1 mm,
so most of the gain comes from cancelling the lag.

### Run 1: IK seeded sequentially (`results.csv`), kept for the record

Twin 12.57 mm, learned 7.42–7.47 mm on the circle (−40 … −41 %). The pre-registered CHECK (−40 %)
passed only narrowly (7.47 against a limit of 7.54).

### Why there are two runs

The diagnosis showed that the twin's error depended on where the circle started (6.25 mm when started
180° later). Part of the "error" was an artifact of how the IK was seeded, not the robot. Run 2 seeds every
waypoint's IK from the first waypoint. This change was made **after** seeing run 1, so the run-2 check is
post hoc and reported as such. The run-1 θ evaluated on the fixed measurement gives 4.95 mm (−14 %), so the
first correction mostly fitted the artifact. Both runs are kept and labelled.

### Known limits

- The simulator is deterministic: the twin is identical in every seed and learned runs differ by about
  0.1 mm. The 3 seeds test learner repeatability, not robustness.
- The held-out star test (CHECK A, `p18_heldout.py`) and the Nelder-Mead control (CHECK B,
  `p18_nelder_mead.py`) are written but not run yet: see `report.md`.

## Requirements

- Python with [`uv`](https://docs.astral.sh/uv/)
- the course package `soc4180` (provides the `G1` robot in `soc4180.actions`) and MuJoCo
- `numpy`; `matplotlib` for the PNG plots (optional)

The scripts are meant to be run from the course repository, where `soc4180` is available.

## How to run

```bash
# the final experiment (run 2): learn, test, write results_fixed.csv and print the CHECK lines
uv run project.py --no-viewer
uv run project.py --replay 0                         # watch it in the viewer

# run 1 (sequential IK seeding), kept for the record
uv run p18_drawing_rl.py --seeds 0 1 2 --no-viewer

# watch a drawing in the MuJoCo viewer (palm = red dots, ideal shape = blue dots)
uv run project.py --replay 0 --twin                  # untrained twin
uv run project.py --replay 0 --shape all --compare --magnify 5

# plots of ideal / twin / learned traces
uv run project.py --plot results_fixed
```

`project.py` passes `--seed-mode first --dir learned_drawing_fixed --out results_fixed.csv` to
`p18_drawing_rl.py`; any option you give overrides these.

Useful options of `p18_drawing_rl.py`: `--updates` (default 30), `--pairs` (default 6), `--jobs`
(worker processes, 0 = all cores), `--max-seconds` (stop early; running again resumes).

### Analysis scripts

All of them read the saved θ and change nothing else.

| Script            | What it does                                                                 | Output                 |
|-------------------|-------------------------------------------------------------------------------|------------------------|
| `p18_ablate.py`   | twin / learned / lead only / shift only, start phase 0° and 180°               | `ablation*.csv`        |
| `p18_diagnose.py` | splits the error into start-up transient, constant offset and lag             | printed                |
| `p18_static.py`   | holds the hand at waypoints (no lag) and draws 10× slower to find the cause   | printed                |
| `p18_gallery.py`  | star and infinity, never seen; CHECK GALLERY                                  | `gallery.csv`, `gallery_seed*.png` |
| `p18_payload.py`  | 0 – 1 kg added to the hand; CHECK PAYLOAD                                     | `payload.csv`          |
| `p18_heldout.py`  | held-out star at start phases 0° and 180°; CHECK A                            | `heldout.csv`          |
| `p18_nelder_mead.py` | Nelder-Mead on the same five numbers, same budget (403 drawings); CHECK B  | `nelder_mead.csv`, `nelder_mead/` |

```bash
uv run p18_ablate.py --seed 0 --seed-mode first --dir learned_drawing_fixed --out ablation_fixed2.csv
uv run p18_diagnose.py --seed 1 --shape heart
uv run p18_static.py --slow
uv run p18_gallery.py
uv run p18_payload.py
uv run p18_heldout.py
uv run p18_nelder_mead.py --max-seconds 3600         # resumable: run again to continue
```

## Files

| File / folder                         | Contents                                                        |
|---------------------------------------|-----------------------------------------------------------------|
| `project.py`                          | entry point: runs the final experiment (run 2)                  |
| `p18_drawing_rl.py`                   | the experiment: shapes, twin, learner, tests, CHECK, viewer, plots |
| `proposal.md`                         | question, predictions, checks and the honest history of the runs |
| `report.md`                           | the report (draft)                                              |
| `results.csv`, `results_seed*.png`    | run 1                                                           |
| `results_fixed.csv`, `results_fixed_seed*.png` | run 2                                                  |
| `ablation.csv`, `ablation_fixed.csv`, `ablation_fixed2.csv` | ablations: run 1, run-1 θ on fixed measurement, θ retrained for run 2 |
| `gallery.csv`, `gallery_seed*.png`    | star and infinity                                               |
| `payload.csv`                         | payload test                                                    |
| `learned_drawing/`, `learned_drawing_fixed/` | learned θ and learning curves per seed (`learned_seed<N>.json`) |

## Method

The prediction and the CHECK are written before the final runs (dated in the header of
`p18_drawing_rl.py` and in `proposal.md`). Every number in the report comes from a CSV written by a script.
Margins are judged, never the third decimal. A failed check is reported as a FAIL.
