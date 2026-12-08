# G1 the Artist: report (DRAFT)

Team: Tokenizers (TODO: names)
Project: P14 (own proposal). Topic approval: TODO (date; it was requested late, see proposal.md).

> Draft status. Every number below comes from a CSV in this folder, named under each table.
> Sections marked **TODO** wait for runs that have not been done yet (CHECK A, CHECK B).

## 1. Question

Can policy-gradient RL, from the drawing error alone, learn five numbers (lead, scale, dx, dy, dz)
that make the G1 trace a shape accurately? Does the correction hold on shapes and a start point it
never practised? Does RL add anything over a plain non-learning optimiser on the same five numbers?

**Quantity:** RMS distance between the palm and the ideal shape along the drawing (mm), T = 3 s, 3 learner seeds.

## 2. Predictions (dated, written before the runs they predict)

- **2026-12-06** (header of `p18_drawing_rl.py`): the learned correction cuts the circle's RMS by at
  least 40 % in every seed; a smaller gain (10-30 %) on the heart and the square; the robot stands.
  CHECK: circle −40 %. CHECK TRANSFER (fixed 2026-12-07): heart and square −10 %.
- **2026-12-08** (`proposal.md`, before the held-out runs): on the never-seen star, at start phases 0 and
  180, learned RMS ≤ 50 % of the twin's in every seed (**CHECK A**, predicted PASS). Nelder-Mead with the
  same budget gets within 20 % of RL (**CHECK B**: RL ≤ 0.8 × NM, predicted FAIL).
  Reason: lag and offset do not depend on the shape, and a smooth 5-parameter search does not need RL.
- **2026-12-08** (docstrings of `p18_gallery.py` and `p18_payload.py`, before their first runs):
  CHECK GALLERY (star and infinity, ≤ 50 %) and CHECK PAYLOAD (0.5 kg, circle and heart, ≤ 70 %).

## 3. Method

**Task.** The right hand traces a shape of the size of an 8 cm circle in front of the chest in T = 3 s.
The hand is commanded along 48 waypoints with IK; servos lag and sag, so the palm misses the shape.

**What is learned.** Five numbers that correct the *command*: a lead in time (±0.15 s, cancels lag),
a scale (cancels shrinking) and a centre shift (dx, dy, dz, ±2 cm each, cancels sag).

**Learner.** Week 8's antithetic parameter-space policy gradient: 30 updates, 6 pairs, σ = 0.3, lr = 0.3,
reward G = −RMS / 10 mm (−10 if the robot falls). It only ever draws the circle, starting at phase 0.
One seed uses 403 drawings.

**Twin.** The same drawing with θ = 0 (no correction). Only the correction changes.

**Extra control (CHECK B).** Nelder-Mead on the same five numbers, same reward, same 403 drawings,
3 starting points (`p18_nelder_mead.py`).

**Seeds and margins.** 3 learner seeds. The simulator is deterministic: the twin is identical in every
seed, so the seeds test learner repeatability, not robustness. Results are judged by percentages, never
by the third decimal; a fall would be judged by `fell`, and the robot stood in every run reported here.

## 4. Results

### 4.1 Run 1: IK seeded sequentially (`results.csv`)

| T = 3 s | twin | learned (seeds 0-2) | change |
|---|---:|---:|---|
| circle | 12.57 | 7.42 – 7.47 | −41 … −40 % |
| heart  | 6.72  | 4.55 – 4.58 | −32 % |
| square | 11.79 | 7.12 – 7.18 | −40 … −39 % |

CHECK **PASS** narrowly (7.47 against a limit of 7.54). CHECK TRANSFER **PASS**.

### 4.2 Diagnosis: part of the error was not the robot

The twin's circle error depended on where the circle started: 12.57 mm at phase 0, 6.25 mm at phase 180
(`ablation.csv`). In run 1 each waypoint's IK started from the previous one, so the pose found for the
last waypoint was not the one found for the first, although both ask for the same point
(`p18_static.py`, `p18_diagnose.py`). Run 2 seeds every waypoint's IK from the first waypoint.

This change was made **after** seeing run 1, so the check of run 2 is post hoc and is reported as such.
Run 1's θ, measured the fixed way, gives 4.95 mm against a twin of 5.73 (−14 %, `ablation_fixed.csv`):
the first correction mostly fitted the artifact.

### 4.3 Run 2: IK seeded from the first waypoint (`results_fixed.csv`)

| T = 3 s | twin | learned (seeds 0-2) | change |
|---|---:|---:|---|
| circle (trained) | 5.73 | 1.14 – 1.32 | −80 … −77 % |
| heart  | 6.37 | 1.44 | −77 % |
| square | 6.04 | 1.19 – 1.35 | −80 … −78 % |

Learned θ in all seeds: lead 32-34 ms, scale 1.002-1.007, shift within 0.5 mm sideways and 1.4-1.8 mm down.
The three seeds agree closely. CHECK **PASS**, CHECK TRANSFER **PASS** (post hoc, see 4.2).

Speed (circle, learned seeds 0-2 vs twin): T = 6 s 0.76-0.99 vs 3.37 mm; T = 1.5 s 2.06-2.19 vs 10.97 mm.

### 4.4 Which numbers do the work (`ablation_fixed2.csv`, seed 0)

| phase 0, RMS mm | twin | learned | lead only | shift only |
|---|---:|---:|---:|---:|
| circle | 5.73 | 1.32 | 2.10 | 5.47 |
| heart  | 6.37 | 1.44 | 2.21 | 6.12 |
| square | 6.04 | 1.35 | 2.18 | 5.77 |

The lead alone removes most of the error; the shift alone almost nothing. At phase 180 the full
correction still helps (circle 1.61, square 2.10 mm RMS), but its worst-case error on the square is
larger than the lead-only variant's (7.62 vs 5.09 mm): the extra four numbers partly fit the practised start point.

### 4.5 Unseen shapes and a payload

`gallery.csv` (phase 0): star 7.36 → 1.75-1.88 mm, infinity 5.79 → 1.21-1.40 mm. CHECK GALLERY **PASS**.

`payload.csv`, 0.5 kg in the hand: circle 5.75 → 1.11-1.34 mm, heart 6.53 → 1.55-1.59 mm. CHECK PAYLOAD **PASS**.
Up to 1 kg the twin barely changes (circle 5.81 mm) and the learned error stays under 1.9 mm.

### 4.6 CHECK A: held-out star at phases 0 and 180 (`heldout.csv`) — TODO

Run `uv run p18_heldout.py` (after committing it) and paste the table and the CHECK A line here.

### 4.7 CHECK B: RL against Nelder-Mead (`nelder_mead.csv`) — TODO

Run `uv run p18_nelder_mead.py` (after committing it) and paste the table and the CHECK B line here.
If Nelder-Mead matches RL, the answer is that RL adds nothing on this problem.

## 5. Answer

TODO after 4.6 and 4.7. What is already measured: with the IK artifact removed, five global numbers
learned on the circle cut the drawing error by about 77-80 %, and the same numbers work on the heart, the
square, the star and the infinity sign, and with up to 1 kg in the hand. Most of the gain is the lead,
which cancels a lag of about 30 ms.

## 6. Limits

- The simulator is deterministic: 3 seeds show the learner is repeatable, not that the result is robust.
- Run 2's fix was chosen after seeing run 1; its checks are post hoc.
- One robot, one hand, one size of shape, one drawing time for training.

## 7. Sources

- Course: `templates/actions_demo.py` (G1 actions), `examples/p16_learn_timing.py` (the week-8 learner
  and the twin structure), `soc4180.actions`.
- AI assistant (Claude).

