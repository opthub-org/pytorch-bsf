"""Replay prediction-optimal interior sites with exact simplex boundaries."""

from collections.abc import Callable
from math import factorial, isclose, prod

import torch

from torch_bsf import BezierSpace
from torch_bsf.optimization import gram_matrix


def _bisect(score: Callable[[float], float], lower: float, upper: float) -> float:
    for _ in range(54):
        midpoint = (lower + upper) / 2
        if score(midpoint) > 0:
            upper = midpoint
        else:
            lower = midpoint
    return (lower + upper) / 2


def _radius(coordinates: int) -> float:
    def polynomial(radius: float) -> float:
        return (
            coordinates * (3 * coordinates + 1) * radius**4 + (coordinates**2 - 1) * radius**2 - (coordinates - 2) * radius - 1
        )

    return _bisect(polynomial, 0, 1)


def _best_random_shape(coordinates: int) -> tuple[float, float]:
    offsets = [index / coordinates for index in range(1, coordinates)]
    constant_shift = 2 + 1 / coordinates
    derivative_shift = constant_shift + (3 * coordinates + 1) / (coordinates * (coordinates - 1))

    def equation(shape: float) -> float:
        return 1 - sum(
            offset * (shape + derivative_shift) / ((shape + step) * (shape + step + offset))
            for step in (0, 1)
            for offset in offsets
        )

    shape = _bisect(equation, 2, 4 * coordinates)
    constant = (
        12
        * 2 ** (coordinates - 2)
        * factorial(coordinates - 1)
        * coordinates ** (2 * coordinates + 2)
        / factorial(3 * coordinates + 1)
    )
    linear = (coordinates - 1) * (shape + constant_shift) + (3 * coordinates + 1) / coordinates
    scale = prod(1 + offset / (shape + step) for step in (0, 1) for offset in offsets)
    return shape, constant * linear * scale


def _compare(dimension: int) -> None:
    coordinates = dimension + 1
    radius = _radius(coordinates)
    space = BezierSpace.simplex(dimension, degree=dimension + 2)
    proper = [space.control_index(tuple(2 if j == i else 1 for j in range(coordinates))) for i in range(coordinates)]
    gram = gram_matrix(space)[proper][:, proper]
    sites = torch.full((coordinates, coordinates), (1 - radius) / coordinates, dtype=torch.float64)
    sites += radius * torch.eye(coordinates, dtype=sites.dtype)
    design = space.basis(sites).to_dense()[:, proper]
    print(f"dimension={dimension} barycentric_site={sites[0].tolist()}")
    print("readings conditional_risk scaled_risk relative_to_design_bound")
    optimal = None
    for total in (coordinates, 2 * coordinates, 2 * coordinates + 1):
        base, extra = divmod(total, coordinates)
        counts = torch.full((coordinates,), float(base), dtype=sites.dtype)
        counts[:extra] += 1
        information = design.T @ (counts[:, None] * design)
        risk = torch.linalg.solve(information, gram).trace().item()
        if optimal is None:
            optimal = total * risk
        predicted_ratio = 1 + extra * (coordinates - extra) / (coordinates**2 * base * (base + 1))
        ratio = total * risk / optimal
        assert isclose(ratio, predicted_ratio, rel_tol=1e-11)
        print(total, f"{risk:.8f}", f"{total * risk:.8f}", f"{ratio:.8f}")
    shape, coefficient = _best_random_shape(coordinates)
    assert optimal is not None and optimal < coefficient < coordinates
    print(f"dirichlet_population_optimal_shape={shape:.8f} scaled_risk={coefficient:.8f}")


def main() -> None:
    for dimension in (2, 3):
        _compare(dimension)


if __name__ == "__main__":
    main()
