"""python tests/test_slip.py - one-day slip below the MA must not reset the day count."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "screener"))
from build import run_with_slip  # noqa: E402


def run(close, ma):
    return run_with_slip(np.array(close, float), np.array(ma, float))


# real closes and MA150 values, 2026-11-25 .. 2026-12-07
AMZN = ([244.43, 254.12, 258.74, 262.48, 262.47, 258.78, 254.52, 255.26],
        [255.23, 255.16, 255.15, 255.16, 255.16, 255.12, 255.03, 254.91])
META = ([609.89, 628.96, 633.47, 647.97, 646.30, 627.51, 625.70, 650.60],
        [626.80, 626.49, 626.19, 626.03, 625.88, 625.99, 626.10, 626.37])
XYZ = ([76.10, 77.68, 77.04, 79.51, 79.81, 78.12, 76.94, 77.87],
       [76.85, 76.89, 76.93, 77.00, 77.07, 77.12, 77.15, 77.19])
M = [100] * 8
assert run(*AMZN) == (6, 1)
assert run(*META) == (7, 1)
assert run(*XYZ) == (7, 1)
assert run([90, 101, 102, 102, 102, 102, 98.5, 101], M) == (1, 0)      # 1.5% below: resets
assert run([90, 101, 102, 102, 102, 99.5, 99.5, 101], M) == (1, 0)     # two closes below: resets
assert run([90, 101, 99.5, 102, 102, 99.5, 101, 101], M) == (5, 2)     # only one slip is forgiven
assert run([90, 101, 102, 102, 102, 102, 102, 99.5], M) == (0, 0)      # below today: no recovery yet
assert run([90, 90, 101, 102, 102, 102, 102, 102], M) == (6, 0)        # no slip
print("ok")
