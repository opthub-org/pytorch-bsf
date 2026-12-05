"""Replay probability-optimal cubic placements on regular interval graphs."""

from itertools import combinations
from math import isclose, sqrt

import torch

from torch_bsf import BezierSpace, Points, SimploidalSet
from torch_bsf.optimization import gram_matrix

DTYPE = torch.float64


def _energies(radius_squared: float) -> tuple[float, float]:
    u = radius_squared
    return (35 * u**2 - 28 * u + 9) / (105 * (1 - u) ** 2), 2 * (7 * u + 1) / (105 * u * (1 - u) ** 2)


def _optimal_radius_squared(valence: int) -> float:
    def derivative(u: float) -> float:
        vertex, interior = _energies(u)
        vertex_derivative = (42 * u - 10) / (105 * (1 - u) ** 3)
        interior_derivative = 2 * (14 * u**2 + 3 * u - 1) / (105 * u**2 * (1 - u) ** 3)
        return vertex_derivative / sqrt(valence * vertex) + interior_derivative / sqrt(interior)

    lower, upper = (sqrt(65) - 3) / 28, 5 / 21
    assert derivative(lower) < 0 < derivative(upper)
    for _ in range(50):
        midpoint = (lower + upper) / 2
        if derivative(midpoint) < 0:
            lower = midpoint
        else:
            upper = midpoint
    return (lower + upper) / 2


def _replay(
    graph: tuple[tuple[int, int], ...],
    valence: int,
) -> tuple[float, float, float]:
    domain = SimploidalSet()
    edges = [domain.add_simplex(1) for _ in graph]
    representatives = {}
    for edge, endpoints in zip(edges, graph, strict=True):
        for side, vertex in enumerate(endpoints):
            endpoint = edge.face(0, 1 - side)
            if vertex in representatives:
                domain.identify(representatives[vertex][0], endpoint)
            else:
                representatives[vertex] = (endpoint, edge, side)
    space = BezierSpace.on_set(domain, degree=3)
    gram = gram_matrix(space)
    vertex_rows = [(edge, torch.tensor([[1 - side, side]], dtype=DTYPE)) for _, edge, side in representatives.values()]

    def risk_coefficient(radius_squared: float) -> float:
        distance = sqrt(radius_squared)
        t = (1 - distance) / 2
        interior = torch.tensor([[1 - t, t], [t, 1 - t]], dtype=DTYPE)
        points = Points.from_cells(space, vertex_rows + [(edge, interior) for edge in edges])
        basis = space.basis(points).to_dense()
        cardinal = torch.linalg.inv(basis)
        scales = (cardinal * (gram @ cardinal)).sum(dim=0).sqrt()
        probabilities = scales / scales.sum()
        information = basis.T @ (probabilities[:, None] * basis)
        risk = torch.linalg.solve(information, gram).trace().item()
        assert isclose(risk, scales.sum().square().item(), rel_tol=1e-12)
        return risk

    u = _optimal_radius_squared(valence)
    optimal = risk_coefficient(u)
    vertex, interior = _energies(u)
    predicted = len(edges) * (2 * (sqrt(vertex / valence) + sqrt(interior))) ** 2
    equally_spaced = risk_coefficient(1 / 9)
    assert isclose(optimal, predicted, rel_tol=1e-12)
    assert optimal < equally_spaced
    return u, optimal, equally_spaced


def main() -> None:
    print("graph valence radius_squared optimal_risk equally_spaced_risk")
    graphs = (
        ("five_cycle", 2, tuple((i, (i + 1) % 5) for i in range(5))),
        ("complete_four", 3, tuple(combinations(range(4), 2))),
        ("complete_five", 4, tuple(combinations(range(5), 2))),
    )
    previous = 5 / 21
    for name, valence, graph in graphs:
        u, risk, baseline = _replay(graph, valence)
        assert u < previous
        previous = u
        print(name, valence, f"{u:.10f}", f"{risk:.9f}", f"{baseline:.9f}")


if __name__ == "__main__":
    main()
