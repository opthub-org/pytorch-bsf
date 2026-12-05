"""Compare single and paired site displacements with four readings."""

from collections.abc import Callable
from math import isclose, sqrt

import torch

from torch_bsf import BezierSpace
from torch_bsf.optimization import gram_matrix


def _accepted_width(excess: Callable[[float], float], width: float, tolerance: float) -> float:
    lower, upper = 0.0, width
    assert 0 < tolerance < excess(upper)
    for _ in range(42):
        middle = (lower + upper) / 2
        if excess(middle) <= tolerance:
            lower = middle
        else:
            upper = middle
    return (lower + upper) / 2


def main() -> None:
    space = BezierSpace.simplex(dimension=1, degree=3)
    proper = [space.control_index((2, 1)), space.control_index((1, 2))]
    gram = gram_matrix(space)[proper][:, proper]

    def design(sites: tuple[float, ...]) -> torch.Tensor:
        x = torch.tensor(sites, dtype=torch.float64)
        return space.basis(torch.stack((1 - x, x), dim=-1)).to_dense()[:, proper]

    left, right = 1 / 3, 2 / 3
    fixed = design((right, right))
    fixed_information = fixed.T @ fixed

    def risk(first: float, second: float, correlation: float = 0) -> float:
        rows = design((first, second))
        mean = (rows[0] + rows[1]) / 2
        difference = (rows[0] - rows[1]) / 2
        information = (fixed_information + 2 * mean.outer(mean)) / (1 + correlation)
        information += 2 * difference.outer(difference) / (1 - correlation)
        return float(torch.linalg.solve(information, gram).trace())

    reference = risk(left, left)
    assert isclose(reference, 27 / 70, rel_tol=1e-12)

    def single(offset: float) -> float:
        return risk(left + offset, left) / reference - 1

    def pair(offset: float) -> float:
        return risk(left + offset, left - offset) / reference - 1

    step = 1e-4
    slope = (single(step) - single(-step)) / (2 * step)
    curvature = pair(step) / step**2
    assert isclose(slope, 15 / 16, rel_tol=1e-6)
    assert isclose(curvature, 27 / 8, rel_tol=1e-6)
    print(f"reference_risk={reference:.8g} single_slope={slope:.8g} pair_curvature={curvature:.8g}")
    print("relative_tolerance single_proposals paired_proposals single_scaled paired_scaled")
    width = 1 / 20
    for tolerance in (1e-3, 1e-4, 1e-5):
        single_cost = width / _accepted_width(single, width, tolerance)
        pair_cost = width / _accepted_width(pair, width, tolerance)
        print(
            f"{tolerance:.6g} {single_cost:.7g} {pair_cost:.7g} "
            f"{single_cost * tolerance:.7g} {pair_cost * sqrt(tolerance):.7g}"
        )

    cases = ((0.1, 2, 2.0), (3 / 14, 4, 90801 / 352), (0.4, 2, -39 / 8))
    for correlation, order, expected in cases:
        correlated_reference = risk(left, left, correlation)
        assert isclose(correlated_reference, (1 + correlation) * reference, rel_tol=1e-12)
        # Extrapolate the even expansion to reduce truncation and cancellation.
        estimates = []
        for offset in (4e-3, 2e-3):
            relative_risk = risk(left + offset, left - offset, correlation) / correlated_reference
            estimates.append((relative_risk - 1) / offset**order)
        coefficient = (4 * estimates[1] - estimates[0]) / 3
        assert isclose(coefficient, expected, rel_tol=1e-6)
        print(f"within_pair_correlation={correlation:g} leading_order={order} coefficient={coefficient:.8g}")


if __name__ == "__main__":
    main()
