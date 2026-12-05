"""Replay a correlated boundary mode that preserves the optimal interior sites."""

import torch
from optimal_simplex_sites import _radius

from torch_bsf import BezierSpace
from torch_bsf.optimization import gram_matrix


def _alternating_coefficients(space: BezierSpace) -> torch.Tensor:
    coefficients = torch.zeros(space.n_controls, dtype=torch.float64)
    for squared in range(3):
        for offset, sign in ((1, -1), (2, 1)):
            cubic = [0, 0, 0]
            cubic[squared] = 2
            cubic[(squared + offset) % 3] = 1
            # Degree-elevate the cubic Bernstein coefficient sign/3.
            for axis in range(3):
                quartic = cubic.copy()
                quartic[axis] += 1
                index = space.control_index(tuple(quartic))
                coefficients[index] += sign * quartic[axis] / 12
    return coefficients


def main() -> None:
    space = BezierSpace.simplex(dimension=2, degree=4)
    proper = [space.control_index(index) for index in ((2, 1, 1), (1, 2, 1), (1, 1, 2))]
    boundary = [index for index in range(space.n_controls) if index not in proper]
    gram = gram_matrix(space)
    aa, ab, bb = gram[proper][:, proper], gram[proper][:, boundary], gram[boundary][:, boundary]
    mode = _alternating_coefficients(space)
    torch.testing.assert_close(mode[proper], torch.zeros_like(mode[proper]))
    point = torch.tensor([[0.15, 0.3, 0.55]], dtype=mode.dtype)
    x, y, z = point[0]
    expected = (x - y) * (y - z) * (z - x)
    torch.testing.assert_close((space.basis(point).to_dense() @ mode)[0], expected)
    boundary_mode = mode[boundary]

    radius = _radius(3)
    points = torch.full((3, 3), (1 - radius) / 3, dtype=mode.dtype) + radius * torch.eye(3, dtype=mode.dtype)
    basis = space.basis(points).to_dense()
    fixed_transfer = torch.linalg.solve(basis[:, proper], basis[:, boundary])
    uniform_transfer = torch.linalg.solve(aa, ab)
    rank = int(torch.linalg.matrix_rank(fixed_transfer - uniform_transfer))
    assert rank == 3
    for transfer in (fixed_transfer, uniform_transfer):
        fitted = transfer @ boundary_mode
        torch.testing.assert_close(fitted, torch.zeros_like(fitted), atol=1e-14, rtol=0)
    coefficient = boundary_mode @ bb @ boundary_mode
    torch.testing.assert_close(coefficient, torch.tensor(1 / 840, dtype=mode.dtype))
    print(f"transfer_difference_rank={rank} kernel_dimension={len(boundary) - rank}")
    print(f"alternating_mode_boundary_coefficient={coefficient.item():.9f}")


if __name__ == "__main__":
    main()
