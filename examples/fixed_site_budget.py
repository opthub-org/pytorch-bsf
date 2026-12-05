"""Allocate an observation budget on two joined quadratic intervals."""

import torch

from torch_bsf import BezierSpace, Points, SimploidalSet
from torch_bsf.optimization import gram_matrix, optimal_fixed_site_budget


def main() -> None:
    domain = SimploidalSet()
    left, right = domain.add_simplex(1), domain.add_simplex(1)
    domain.identify(left.face(0, 1), right.face(0, 1))
    space = BezierSpace.on_set(domain, degree=2)
    dtype = torch.float64
    sites = Points.from_cells(
        space,
        [
            (left, torch.tensor([[1, 0], [0.5, 0.5], [0, 1]], dtype=dtype)),
            (right, torch.tensor([[0.5, 0.5], [0, 1]], dtype=dtype)),
        ],
    )
    variances = torch.tensor([1, 2, 2, 1, 3], dtype=dtype)
    costs = torch.tensor([1, 1, 1, 2, 1], dtype=dtype)
    evaluation_weights = {left: 2 / 3, right: 1 / 3}
    plan = optimal_fixed_site_budget(
        space,
        sites,
        observation_variances=variances,
        observation_costs=costs,
        evaluation_weights=evaluation_weights,
    )
    basis = space.basis(sites).to_dense()
    gram = gram_matrix(space, cell_weights=evaluation_weights)

    def coefficient(shares: torch.Tensor) -> torch.Tensor:
        information = basis.T @ ((shares / (variances * costs))[:, None] * basis)
        return torch.linalg.solve(information, gram).trace()

    optimal = coefficient(plan.budget_fractions)
    equal = coefficient(torch.full_like(plan.budget_fractions, 1 / len(sites)))
    torch.testing.assert_close(optimal, torch.tensor(plan.risk_coefficient, dtype=dtype))
    assert optimal < equal
    print("budget_fractions", *(f"{share:.6f}" for share in plan.budget_fractions.tolist()))
    print(f"prediction_risk_coefficient={optimal:.9f} equal_budget={equal:.9f}")


if __name__ == "__main__":
    main()
