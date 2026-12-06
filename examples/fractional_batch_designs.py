"""Check budget-feasible rounding of fractional replicate allocations."""

from fractions import Fraction
from math import ceil

import torch
from matrix_replicate_batches import _minimax_weights

from torch_bsf import BezierSpace
from torch_bsf.optimization import gram_matrix


def _check_site_grid() -> None:
    space = BezierSpace.simplex(1, degree=1)
    sites = torch.tensor((1 / 9, 4 / 9, 8 / 9), dtype=torch.float64)
    gram = gram_matrix(space)
    covariance_vertices = torch.diag_embed(sites.new_tensor(((1, 2, 3), (3, 2, 1))))
    design = space.basis(torch.stack((1 - sites, sites), dim=-1)).to_dense()
    original, _ = _minimax_weights(covariance_vertices, design, gram)
    gram_floor = torch.linalg.eigvalsh(gram)[0].item()

    for resolution in (256, 1024):
        snapped = (sites * resolution).round() / resolution
        grid_design = space.basis(torch.stack((1 - snapped, snapped), dim=-1)).to_dense()
        rounded, _ = _minimax_weights(covariance_vertices, grid_design, gram)
        # The total cost is 9, the smallest action cost is 2, and the linear basis is 2-Lipschitz.
        information_error = 9 / resolution
        upper = original / (1 - information_error * original / gram_floor)
        assert rounded <= upper
        print(f"site_grid={resolution} risk={rounded:.9g} upper_bound={upper:.9g}")


def main() -> None:
    space = BezierSpace.simplex(1, degree=2)
    sites = torch.tensor(((1, 0), (0.75, 0.25), (0.25, 0.75), (0, 1)), dtype=torch.float64)
    design = space.basis(sites).to_dense()
    gram = gram_matrix(space)

    budget = 113
    costs = (5, 7, 6, 4)
    shares = (Fraction(1, 4),) * len(costs)
    fractional = tuple(budget * share / cost for share, cost in zip(shares, costs, strict=True))
    factor = 1 - Fraction(sum(costs), budget)
    rounded = tuple(ceil(factor * count) for count in fractional)
    rounded_cost = sum(cost * count for cost, count in zip(costs, rounded, strict=True))
    assert rounded_cost <= budget
    assert all(after >= factor * before for after, before in zip(rounded, fractional, strict=True))

    # Each diagonal entry is a batch-mean variance for one site at a covariance vertex.
    variances = sites.new_tensor(((2, 3, 1, 4), (4, 1, 3, 2)))
    fractional_cov = torch.diag_embed(variances / sites.new_tensor([float(count) for count in fractional]))
    rounded_cov = torch.diag_embed(variances / sites.new_tensor(rounded))
    fractional_risk, _ = _minimax_weights(fractional_cov, design, gram)
    rounded_risk, weights = _minimax_weights(rounded_cov, design, gram)
    bound = fractional_risk / float(factor)
    assert rounded_risk <= bound + 1e-12
    torch.testing.assert_close(weights @ design, torch.eye(design.shape[1], dtype=weights.dtype))

    print(f"budget={budget} rounded_cost={rounded_cost} rounded_batches={rounded}")
    print(f"fractional_risk={fractional_risk:.9g} rounded_risk={rounded_risk:.9g} upper_bound={bound:.9g}")
    for step in range(5):
        mix = step / 4
        covariance = torch.lerp(rounded_cov[0], rounded_cov[1], mix)
        risk = (gram @ weights @ covariance @ weights.T).trace().item()
        assert risk <= bound + 1e-12
    _check_site_grid()


if __name__ == "__main__":
    main()
