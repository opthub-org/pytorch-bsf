"""Replay transfer-matching designs for simplices with one proper control."""

from itertools import combinations, permutations
from math import prod, sqrt

import torch

from torch_bsf import BezierSpace
from torch_bsf.optimization import gram_matrix

DTYPE = torch.float64


def _orbit_design(point: tuple[float, ...]) -> tuple[torch.Tensor, torch.Tensor]:
    sites = torch.tensor(sorted(set(permutations(point))), dtype=DTYPE)
    return sites, torch.full((len(sites),), 1 / len(sites), dtype=DTYPE)


def _tetrahedron() -> tuple[torch.Tensor, torch.Tensor]:
    points, rows = [], []
    for integers in ((5, 18, 18, 19), (6, 6, 7, 41), (6, 7, 7, 40), (6, 18, 18, 18), (7, 7, 23, 23)):
        orbit = tuple(entry / 60 for entry in integers)
        e2 = sum(prod(pair) for pair in combinations(orbit, 2))
        e3 = sum(prod(triple) for triple in combinations(orbit, 3))
        rows.append((1, e2, e3, prod(orbit), e2**2))
        points.append(_orbit_design(orbit))
    moments = torch.tensor([1, 1 / 3, 2 / 45, 1 / 495, 37 / 330], dtype=DTYPE)
    masses = torch.linalg.solve(torch.tensor(rows, dtype=DTYPE).T, moments)
    sites = torch.cat([sites for sites, _ in points])
    weights = torch.cat([mass * weights for mass, (_, weights) in zip(masses, points, strict=True)])
    assert bool((weights > 0).all())
    return sites, weights


def _coefficient(points: torch.Tensor, cubature_weights: torch.Tensor) -> float:
    coordinates = points.shape[1]
    space = BezierSpace.simplex(dimension=coordinates - 1, degree=coordinates)
    proper = space.control_index((1,) * coordinates)
    gram = gram_matrix(space)
    evaluations = space.basis(points).to_dense()
    proper_rows = evaluations[:, proper]
    weights = cubature_weights / points.prod(dim=1)
    weights = weights / weights.sum()
    information = (weights * proper_rows.square()).sum()
    transfer = ((weights * proper_rows) @ evaluations) / information
    torch.testing.assert_close(transfer, gram[proper] / gram[proper, proper], atol=1e-11, rtol=1e-11)
    return (gram[proper, proper] / information).item()


def main() -> None:
    larger = (1 + sqrt(1 / 5)) / 2
    companion = torch.tensor([[0, 0, 1 / 42], [1, 0, -2 / 7], [0, 1, 1]], dtype=DTYPE)
    roots = torch.linalg.eigvals(companion)
    assert roots.imag.abs().max() < 1e-13
    print("dimension sites interior_risk_coefficient")
    for sites, weights, expected in (
        (*_orbit_design((larger, 1 - larger)), 5 / 6),
        (*_orbit_design(tuple(roots.real.tolist())), 7 / 10),
        (*_tetrahedron(), 65580234907450 / 99234380584647),
    ):
        coefficient = _coefficient(sites, weights)
        assert abs(coefficient - expected) < 1e-10
        print(sites.shape[1] - 1, len(sites), f"{coefficient:.9f}")


if __name__ == "__main__":
    main()
