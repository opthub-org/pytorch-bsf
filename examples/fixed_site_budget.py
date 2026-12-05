"""Allocate an observation budget on two joined quadratic intervals."""

from itertools import combinations, pairwise, product

import torch

from torch_bsf import BezierSpace, Points, SimploidalSet
from torch_bsf.optimization import (
    gram_matrix,
    optimal_fixed_site_budget,
    optimal_fixed_site_cost_counts,
    optimal_fixed_site_counts,
)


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

    n = 9
    count_plan = optimal_fixed_site_counts(
        space, sites, n, observation_variances=variances, evaluation_weights=evaluation_weights
    )

    def count_risk(counts: tuple[int, ...]) -> torch.Tensor:
        information = basis.T @ ((torch.tensor(counts, dtype=dtype) / variances)[:, None] * basis)
        return torch.linalg.solve(information, gram).trace()

    best_risk = min(
        count_risk(tuple(right - left for left, right in pairwise((0, *cuts, n))))
        for cuts in combinations(range(1, n), len(sites) - 1)
    )
    torch.testing.assert_close(torch.tensor(count_plan.risk, dtype=dtype), best_risk)
    print("integer_counts", *count_plan.counts, f"risk={count_plan.risk:.9f}")

    prices = (1, 1, 1, 2, 1)
    budget = 10
    cost_plan = optimal_fixed_site_cost_counts(
        space,
        sites,
        budget,
        observation_costs=prices,
        observation_variances=variances,
        evaluation_weights=evaluation_weights,
    )
    choices = [range(1, (budget - sum(prices)) // price + 2) for price in prices]
    best_cost_risk = min(
        count_risk(counts)
        for counts in product(*choices)
        if sum(price * count for price, count in zip(prices, counts, strict=True)) <= budget
    )
    torch.testing.assert_close(torch.tensor(cost_plan.risk, dtype=dtype), best_cost_risk)
    spent = sum(price * count for price, count in zip(prices, cost_plan.counts, strict=True))
    print("costed_counts", *cost_plan.counts, f"spent={spent} risk={cost_plan.risk:.9f}")

    extended = optimal_fixed_site_cost_counts(
        space,
        sites,
        spent + 2,
        observation_costs=prices,
        observation_variances=variances,
        minimum_counts=cost_plan.counts,
        maximum_counts=(None, None, cost_plan.counts[2], None, None),
        evaluation_weights=evaluation_weights,
    )
    assert extended.counts[2] == cost_plan.counts[2]
    assert all(new >= old for new, old in zip(extended.counts, cost_plan.counts, strict=True))
    assert extended.risk < cost_plan.risk
    print("extended_counts", *extended.counts, f"risk={extended.risk:.9f}")


if __name__ == "__main__":
    main()
