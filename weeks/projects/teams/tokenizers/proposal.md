# G1 the Artist

Team: Tokenizers (<names>)
Written: week 14.
Topic approval (P14): given by the instructor on <approval date>; it was requested late.
Starting points (cited in the report): templates/actions_demo.py, examples/p16_learn_timing.py
(the week-8 learner and the twin structure).

## Question
Can policy-gradient RL, from the drawing error alone, learn five numbers (lead, scale,
dx, dy, dz) that make the G1 trace a shape accurately, and does the correction hold on a
shape and a start point it never practised? Does RL add anything over a plain
non-learning optimiser on the same five numbers?

## Quantity that answers it
RMS hand error along the drawn trajectory (mm), T = 3 s, 3 learner seeds.
Train shape: circle. Tested: heart, square (already measured), star (new, held out).

## Honest history (what already exists, and when)
- We started before approval: first learning run 2026-12-06 22:56.
- The prediction and the first CHECK are in the header of p18_drawing_rl.py (dated 2026-12-06
  and 2026-12-07). There was no git history then, so this commit is the first dated record.
- Run 1, `results.csv` (IK seeded sequentially): twin 12.57 mm, learned 7.42-7.47 mm on the
  circle (-40 to -41 %). The CHECK (-40 %) passed narrowly (7.47 against a limit of 7.54).
- Diagnosis: the twin's error depended on the start point (6.25 mm when the circle starts
  180 deg later), so part of the "error" was an IK-seeding artifact, not the robot.
- Run 2, `results_fixed.csv` (IK seeded from the first waypoint), changed AFTER seeing run 1:
  twin 5.73 mm, learned 1.14-1.32 mm on the circle (-77 to -80 %). Heart and square: about -77 %.
  Run 2's check is post hoc and is reported as such.
- Run-1 thetas on the fixed measurement: 4.95 mm against a twin of 5.73 (-14 %), so the first
  correction mostly fitted the artifact.
- Known limit: the simulator is deterministic (the twin is identical in every seed, learned runs
  differ by about 0.1 mm), so the 3 seeds test learner repeatability, not robustness.

## Prediction for the new runs (written 2026-12-08, before they are run)
- Star (never seen), start phase 0 and 180, using the run-2 thetas: learned RMS is at most
  50 % of the twin's, in every seed.
- A non-RL optimiser (Nelder-Mead, same budget of about 400 drawings, 3 different starting
  points) reaches an RMS within 20 % of RL's. In other words, RL does not beat it by 20 %.
- Reason: lag and offset do not depend on the shape, so five global numbers should carry over.
  The search is a smooth 5-parameter problem, where a simple optimiser is as good as RL.
  The four parameters beyond the lead may overfit the practised start point (the lead-only
  variant had a smaller worst error at phase 180).

## Twin
Same drawing with theta = 0 (no correction, not trained). Only the correction changes.

## Extra control
Nelder-Mead on the same five numbers, same reward, same budget. If it matches RL, we report
that RL adds nothing here.

## Check (to be frozen in a SEPARATE commit before the held-out runs)
CHECK A: on the star, at both start phases, in every seed, learned RMS <= 0.5 x twin RMS and
the robot stands.
CHECK B: in every seed, RL's circle RMS <= 0.8 x Nelder-Mead's RMS.
(We predict A PASS and B FAIL. A FAIL is reported as a FAIL.)

## Method rules we follow
Every number comes from a results_*.csv written by the script. Margins and counts are judged,
never the third decimal. Run 1 and run 2 are both kept and labelled.

## Files in this folder
- project.py: entry point (calls main() of p18_drawing_rl.py).
- p18_drawing_rl.py: the experiment (twin, learner, sweep, CHECK line).
- p18_ablate.py, p18_diagnose.py, p18_static.py: ablations and the error diagnosis.
- results.csv, results_seed*.png: run 1. results_fixed.csv, results_fixed_seed*.png: run 2.
- ablation*.csv: ablations for run 1 and run 2 (ablation_fixed2 uses thetas retrained on run 2).
- learned_drawing/, learned_drawing_fixed/: trained parameters and learning curves per seed.
