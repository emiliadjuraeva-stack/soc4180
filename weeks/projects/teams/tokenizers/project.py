"""Entry point: runs the final experiment (run 2: IK seeded from the first waypoint).

    uv run project.py --no-viewer        # three seeds, headless: results_fixed.csv and the CHECK lines
    uv run project.py --replay 0         # watch seed 0's learned drawing in the viewer

Any option of p18_drawing_rl.py can be given and overrides the defaults below.
Run 1 (the original, sequential IK seeding) is: uv run p18_drawing_rl.py --seeds 0 1 2 --no-viewer
"""

import sys

from p18_drawing_rl import HERE, main

RUN2 = ["--seed-mode", "first", "--dir", str(HERE / "learned_drawing_fixed"), "--out", str(HERE / "results_fixed.csv")]

if __name__ == "__main__":     # needed on Windows: worker processes import this file again and must not rerun the experiment
    raise SystemExit(main(RUN2 + sys.argv[1:]))   # argparse: a later option wins, so the user's options override RUN2
