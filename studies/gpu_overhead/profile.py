"""cProfile of the card's iterations on measure.py's case: ``python -m
studies.gpu_overhead.profile [fine_mm]``."""
from __future__ import annotations

import cProfile
import pstats
import sys

from fyta.cfd import fv3d, gpu
from studies.gpu_overhead.measure import case


def main(fine_mm: float) -> None:
    assert gpu.available()
    cs = case(fine_mm)
    warm = fv3d.solve(cs, max_iter=40, tol=1e-12, device="gpu", precision="single")
    pr = cProfile.Profile()
    pr.enable()
    fv3d.solve(cs, max_iter=100, tol=1e-12, device="gpu", precision="single", init=warm)
    gpu._cp.cuda.Device().synchronize()
    pr.disable()
    pstats.Stats(pr).sort_stats("tottime").print_stats(25)


if __name__ == "__main__":
    main(float(sys.argv[1]) if len(sys.argv) > 1 else 2.0)
