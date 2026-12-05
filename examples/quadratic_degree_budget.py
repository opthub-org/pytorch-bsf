"""Replay quadratic interval degree thresholds with the finite sample risk API."""

from math import isclose

import torch

from torch_bsf import BezierSpace, Points
from torch_bsf.sampling import skeleton_finite_sample_risk


def _variance(space: BezierSpace, left: int, right: int, interior: list[float]) -> float:
    rows = [[1.0, 0.0]] * left + [[1 - position, position] for position in interior] + [[0.0, 1.0]] * right
    return skeleton_finite_sample_risk(space, Points(torch.tensor(rows, dtype=torch.float64)))


def main() -> None:
    affine = BezierSpace.simplex(dimension=1, degree=1)
    quadratic = BezierSpace.simplex(dimension=1, degree=2)
    print("budget interior_site affine_variance quadratic_variance midpoint_variance degree_threshold")
    for left, interior, right, site, expected in (
        (1, 3, 2, 0.4820267968, 1.1621427978),
        (2, 5, 3, 0.4897280216, 0.6324754484),
        (3, 6, 3, 0.5, 0.5),
        (3, 7, 4, 0.4927590271, 0.4401741535),
    ):
        budget = left + interior + right
        half = budget // 2
        affine_variance = _variance(affine, half, budget - half, [])
        variance = _variance(quadratic, left, right, [site] * interior)
        midpoint = _variance(quadratic, left, right, [0.5] * interior)
        threshold = (15 / 2) * (variance - affine_variance)
        assert isclose(threshold, expected, rel_tol=1e-9)
        assert (variance < midpoint) == (site != 0.5)
        print(budget, f"{site:.8f}", f"{affine_variance:.8f}", f"{variance:.8f}", f"{midpoint:.8f}", f"{threshold:.8f}")

    split = _variance(quadratic, 1, 1, [0.4, 0.6] * 5)
    midpoint = _variance(quadratic, 1, 1, [0.5] * 10)
    assert isclose(split, 23 / 72) and isclose(midpoint, 8 / 25)
    print(f"one_reading_per_endpoint split_variance={split:.8f} midpoint_variance={midpoint:.8f}")


if __name__ == "__main__":
    main()
