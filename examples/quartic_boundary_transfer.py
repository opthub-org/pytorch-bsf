"""Replay quartic boundary error transfer for several interior designs."""

from itertools import permutations
from math import sqrt

import torch

from torch_bsf import BezierSpace
from torch_bsf.optimization import gram_matrix

# The exact-boundary optimal radial parameter, rounded to float64.
EXACT_BOUNDARY_RADIUS = 0.3415540332988447


def _orbit(radius: float) -> torch.Tensor:
    return torch.full((3, 3), (1 - radius) / 3, dtype=torch.float64) + radius * torch.eye(3, dtype=torch.float64)


def _interior_weights(points: torch.Tensor, cubature_weights: torch.Tensor) -> torch.Tensor:
    weights = cubature_weights / points.prod(dim=1)
    return weights / weights.sum()


def _seven_sites() -> tuple[torch.Tensor, torch.Tensor]:
    minus, plus = (1 - sqrt(21)) / 10, (1 + sqrt(21)) / 10
    left = (plus / 7 - 1 / 28) / (plus - minus)
    masses = torch.tensor((left / minus**2, (1 / 7 - left) / plus**2), dtype=torch.float64)
    points = torch.cat((torch.full((1, 3), 1 / 3, dtype=torch.float64), _orbit(minus), _orbit(plus)))
    cubature_weights = torch.cat((torch.tensor([9 / 28], dtype=torch.float64), (masses / 3).repeat_interleave(3)))
    return points, _interior_weights(points, cubature_weights)


def _ten_sites() -> tuple[torch.Tensor, torch.Tensor]:
    # The isolated critical root from the companion proof, evaluated in float64.
    radius = -0.35223896504834246
    u0, v0 = 1 / 3, 1 / 27
    u1, v1 = (1 - radius**2) / 3, (1 - 3 * radius**2 + 2 * radius**3) / 27
    slope = (v1 - v0) / (u1 - u0)
    offset = v0 - slope * u0
    residual = 1 / 42 - offset - slope * (2 / 7)
    u2 = (1 / 140 - offset * (2 / 7) - slope / 12) / residual
    values_u = torch.tensor([u0, u1, u2], dtype=torch.float64)
    moments = torch.stack((torch.ones_like(values_u), values_u, values_u.square()))
    weights = torch.linalg.solve(moments, torch.tensor([1, 2 / 7, 1 / 12], dtype=torch.float64))
    v2 = offset + slope * u2 + residual / weights[2].item()
    companion = torch.tensor([[0, 0, v2], [1, 0, -u2], [0, 1, 1]], dtype=torch.float64)
    eigenvalues = torch.linalg.eigvals(companion)
    assert eigenvalues.imag.abs().max() < 1e-12
    other_sites = torch.tensor(list(permutations(eigenvalues.real.tolist())), dtype=torch.float64)
    points = torch.cat((torch.full((1, 3), 1 / 3, dtype=torch.float64), _orbit(radius), other_sites))
    cubature_weights = torch.cat((weights[:1], (weights[1:2] / 3).repeat(3), (weights[2:] / 6).repeat(6)))
    return points, _interior_weights(points, cubature_weights)


def main() -> None:
    space = BezierSpace.simplex(dimension=2, degree=4)
    proper = [space.control_index(index) for index in ((2, 1, 1), (1, 2, 1), (1, 1, 2))]
    boundary = [index for index in range(space.n_controls) if index not in proper]
    gram = gram_matrix(space)
    aa, ab, bb = gram[proper][:, proper], gram[proper][:, boundary], gram[boundary][:, boundary]
    uniform_transfer = torch.linalg.solve(aa, ab)
    uniform_boundary_risk = (bb - ab.T @ uniform_transfer).trace().item()

    print("design interior sites interior_risk_coefficient boundary_risk_coefficient")
    print("uniform continuous", len(proper), f"{uniform_boundary_risk:.8f}")
    for label, points, weights in (
        ("exact_boundary_sites", _orbit(EXACT_BOUNDARY_RADIUS), torch.full((3,), 1 / 3, dtype=torch.float64)),
        ("seven_site_cubature", *_seven_sites()),
        ("ten_site_cubature", *_ten_sites()),
    ):
        basis = space.basis(points).to_dense()
        a, b = basis[:, proper], basis[:, boundary]
        information = a.T @ (weights[:, None] * a)
        transfer = torch.linalg.solve(information, a.T @ (weights[:, None] * b))
        interior_risk = torch.linalg.solve(information, aa).trace()
        residual_gram = bb - ab.T @ transfer - transfer.T @ ab + transfer.T @ aa @ transfer
        boundary_risk = residual_gram.trace()
        if len(points) > len(proper):
            torch.testing.assert_close(transfer, uniform_transfer)
        if len(points) == 7:
            torch.testing.assert_close(interior_risk, torch.tensor(1341 / 560, dtype=torch.float64))
        if len(points) == 10:
            torch.testing.assert_close(interior_risk, torch.tensor(2.393789492657334, dtype=torch.float64))
        print(label, len(points), f"{interior_risk:.8f}", f"{boundary_risk:.8f}")


if __name__ == "__main__":
    main()
