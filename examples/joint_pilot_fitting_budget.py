"""Compare calibrated batch fitting with a fixed total reading budget."""

from math import sqrt

import torch

from torch_bsf import BezierSpace
from torch_bsf.optimization import gram_matrix


def main() -> None:
    space = BezierSpace.simplex(1, degree=2)
    sites = torch.tensor(((1, 0), (0.5, 0.5), (0, 1)), dtype=torch.float64)
    design = space.basis(sites).to_dense()
    gram = gram_matrix(space)
    within = torch.diag(sites.new_tensor((1, 2, 1)))
    inverse = torch.linalg.inv(design)
    trace = (gram @ inverse @ within @ inverse.T).trace()

    opening, price, pilot_depth = 6, 1, 3
    lower, upper = 0.4, 1.5
    depths = torch.arange(2, 5, dtype=sites.dtype)
    costs = opening + price * depths
    inverse_depths = depths.reciprocal()
    min_risk = (costs * (lower + inverse_depths)).min().item()
    slope = (costs[-1] - costs[0]).item() / min_risk
    beta = lower + min(1 / pilot_depth, inverse_depths[-1].item())
    quadratic = ((1 / pilot_depth - inverse_depths).square().max().item()) / (4 * beta**4)
    pilot_cost = opening + price * pilot_depth
    pilot_loss = (
        max(
            pilot_cost * (shared + 1 / pilot_depth) / (costs * (shared + inverse_depths)).min().item()
            for shared in (lower, upper)
        )
        - 1
    )
    rng = torch.Generator().manual_seed(20261206)
    print("budget pilots shared new_risk reuse_risk oracle_lower reuse_ratio_bound")
    for budget in (180, 720):
        pilots = int((budget / pilot_cost) ** (2 / 3))
        fresh_budget = budget - pilots * pilot_cost
        df_between, df_within = pilots - 1, pilots * (pilot_depth - 1)
        tau = (upper + 1 / pilot_depth) * sqrt((1 + 2 / df_between) * (df_within - 2) / (df_within - 4) - 1)
        rounding_budget = budget - costs[-1].item()
        rho = pilots * pilot_cost / rounding_budget
        bound = (
            budget
            / rounding_budget
            * ((1 + rho * pilot_loss) * (1 + quadratic * tau**2) + slope * tau + quadratic * slope * (upper - lower) * tau**2)
        )
        for shared in (0.4, 0.75, 1.5):
            offsets = torch.randn(12_000, pilots, 1, dtype=sites.dtype, generator=rng)
            readings = torch.randn(12_000, pilots, pilot_depth, dtype=sites.dtype, generator=rng)
            observations = shared**0.5 * offsets + readings
            means = observations.mean(dim=-1, keepdim=True)
            within_ms = (observations - means).square().sum(dim=(1, 2)) / df_within
            between_ms = means.squeeze(-1).var(dim=1, correction=1)
            estimate = ((df_within - 2) / df_within * between_ms / within_ms - 1 / pilot_depth).clamp(lower, upper)
            chosen = (costs * (estimate[:, None] + inverse_depths)).argmin(dim=1)
            batches = (fresh_budget / costs[chosen]).floor()
            v0 = (shared + 1 / pilot_depth) / pilots
            v1 = (shared + inverse_depths[chosen]) / batches
            estimated_v0 = (estimate + 1 / pilot_depth) / pilots
            estimated_v1 = (estimate + inverse_depths[chosen]) / batches
            weight = estimated_v1 / (estimated_v0 + estimated_v1)
            new = trace * v1.mean()
            reused = trace * (weight.square() * v0 + (1 - weight).square() * v1).mean()
            oracle_lower = trace * (costs * (shared + inverse_depths)).min() / budget
            assert reused < new and reused <= bound * oracle_lower
            print(f"{budget} {pilots} {shared} {new:.7g} {reused:.7g} {oracle_lower:.7g} {bound:.7g}")


if __name__ == "__main__":
    main()
