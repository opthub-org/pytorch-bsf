"""Replay sequential pilot stopping for two adjacent Bezier reading depths."""

from math import log, sqrt
from random import Random

import torch

from torch_bsf import BezierSpace
from torch_bsf.optimization import gram_matrix


def _pilot_estimate(rng: Random, block: int, shared: float) -> float:
    between = rng.gammavariate((block - 1) / 2, 2 / (block - 1))
    within = rng.gammavariate(block / 2, 2 / block)
    return min(1.25, max(0.75, (shared + 0.5) * between / within - 0.5))


def _pilot(rng: Random, budget: int, shared: float) -> tuple[int, float]:
    lower, upper = 0.75, 1.25
    total, block = 0, 2
    limit = budget // 16
    if limit < block:
        raise ValueError("The budget cannot cover the first pilot block.")
    while True:
        estimate = _pilot_estimate(rng, block, shared)
        radius = min(upper - lower, 32 * (upper + 0.5) * sqrt(log(budget) / block))
        total += block
        if abs(estimate - 1) > radius or total + 2 * block > limit:
            return total, estimate
        block *= 2


def main() -> None:
    space = BezierSpace.simplex(1, degree=1)
    sites = torch.tensor(((0.8, 0.2), (0.2, 0.8)), dtype=torch.float64)
    design = space.basis(sites).to_dense()
    gram = gram_matrix(space)
    within = sites.new_tensor(((2, 1), (1, 3)))
    inverse = torch.linalg.inv(design)
    trace = (gram @ inverse @ within @ inverse.T).trace().item()

    budget = 2**30
    rng = Random(20261206)
    print("shared pilot_batches pilot_share prediction_risk oracle_risk_lower_bound")
    for shared in (0.75, 0.98, 1.0, 1.25):
        pilots, estimate = _pilot(rng, budget, shared)
        depth = 2 if estimate >= 1 else 3
        fresh = (budget - 8 * pilots) // (6 + depth)
        predicted_pilot_variance = (estimate + 0.5) / pilots
        predicted_fresh_variance = (estimate + 1 / depth) / fresh
        weight = predicted_fresh_variance / (predicted_pilot_variance + predicted_fresh_variance)
        actual_covariance = (weight**2 * (shared + 0.5) / pilots + (1 - weight) ** 2 * (shared + 1 / depth) / fresh) * within
        actual_risk = (gram @ inverse @ actual_covariance @ inverse.T).trace().item()
        oracle_lower = trace * min((6 + m) * (shared + 1 / m) for m in (2, 3)) / budget
        assert 8 * pilots <= budget / 2
        assert oracle_lower * (1 - 1e-12) <= actual_risk <= 1.02 * oracle_lower
        print(f"{shared} {pilots} {8 * pilots / budget:.6g} {actual_risk:.8g} {oracle_lower:.8g}")


if __name__ == "__main__":
    main()
