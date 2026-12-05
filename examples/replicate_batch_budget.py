"""Check a fixed reading budget with independent batches of correlated repeats."""

from fractions import Fraction
from math import isclose

import torch

from torch_bsf import BezierSpace
from torch_bsf.optimization import gram_matrix


def _precision(counts: tuple[int, ...], shared: Fraction) -> Fraction:
    return sum((count / (1 + shared * count) for count in counts), Fraction(0))


def _optimal_counts(budget: int, opening: int, price: int, shared: Fraction) -> tuple[int, ...]:
    best_precision = Fraction(0)
    best_counts: tuple[int, ...] = ()
    for batches in range(1, budget // (opening + price) + 1):
        depth, larger = divmod((budget - batches * opening) // price, batches)
        counts = (depth,) * (batches - larger) + (depth + 1,) * larger
        precision = _precision(counts, shared)
        if precision > best_precision:
            best_precision = precision
            best_counts = counts
    return best_counts


def _gls_risk(
    counts: tuple[int, ...], shared: Fraction, design: torch.Tensor, gram: torch.Tensor, within: torch.Tensor
) -> float:
    batch_covariances = [(float(shared) + 1 / count) * within for count in counts]
    stacked = design.repeat(len(counts), 1)
    information = stacked.T @ torch.linalg.solve(torch.block_diag(*batch_covariances), stacked)
    return torch.linalg.solve(information, gram).trace().item()


def _check_uncertain_shared_variance(design: torch.Tensor, gram: torch.Tensor, within: torch.Tensor) -> None:
    budget, opening, price = 37, 7, 2
    endpoints = (Fraction(0), Fraction(1))
    endpoint_oracles = [(t, _precision(_optimal_counts(budget, opening, price, t), t)) for t in endpoints]
    candidates = []
    for depth in range(1, (budget - opening) // price + 1):
        counts = (depth,) * (budget // (opening + price * depth))
        worst_ratio = max(oracle / _precision(counts, t) for t, oracle in endpoint_oracles)
        candidates.append((worst_ratio, counts))
    worst_ratio, counts = min(candidates)
    assert (worst_ratio, counts) == (Fraction(3, 2), (5, 5))

    mixed_depths = torch.tensor((5, 6), dtype=design.dtype)
    mixed_weights = mixed_depths / mixed_depths.sum()
    inverse = torch.linalg.inv(design)
    uniform_ratios, mixed_ratios = [], []
    print("shared uniform_risk_to_oracle_risk mixed_risk_to_oracle_risk")
    for step in range(5):
        shared = Fraction(step, 4)
        oracle_counts = _optimal_counts(budget, opening, price, shared)
        oracle_risk = _gls_risk(oracle_counts, shared, design, gram, within)
        uniform_ratio = _gls_risk(counts, shared, design, gram, within) / oracle_risk
        batch_covariances = (float(shared) + mixed_depths.reciprocal())[:, None, None] * within
        mixed_covariance = (mixed_weights.square()[:, None, None] * batch_covariances).sum(dim=0)
        mixed_risk = (gram @ inverse @ mixed_covariance @ inverse.T).trace().item()
        mixed_ratio = mixed_risk / oracle_risk
        uniform_ratios.append(uniform_ratio)
        mixed_ratios.append(mixed_ratio)
        print(f"{shared} {uniform_ratio:.9g} {mixed_ratio:.9g}")
    assert isclose(max(uniform_ratios), float(worst_ratio), rel_tol=1e-12)
    assert isclose(max(mixed_ratios), 15 / 11, rel_tol=1e-12)


def main() -> None:
    space = BezierSpace.simplex(1, degree=2)
    coordinates = torch.tensor(((1, 0), (0.5, 0.5), (0, 1)), dtype=torch.float64)
    design = space.basis(coordinates).to_dense()
    gram = gram_matrix(space)
    within = torch.diag(torch.tensor((1, 2, 1), dtype=torch.float64))
    inverse = torch.linalg.inv(design)
    risk_numerator = (gram @ inverse @ within @ inverse.T).trace().item()
    print("shared batches smaller_depth larger_batches population_risk")
    for shared in (Fraction(1, 100), Fraction(1, 8), Fraction(1, 2), Fraction(2)):
        counts = _optimal_counts(137, 12, 2, shared)
        exact_risk = risk_numerator / float(_precision(counts, shared))
        direct_risk = _gls_risk(counts, shared, design, gram, within)
        assert isclose(direct_risk, exact_risk, rel_tol=1e-12)
        print(f"{shared} {len(counts)} {counts[0]} {sum(n > counts[0] for n in counts)} {exact_risk:.9g}")
    _check_uncertain_shared_variance(design, gram, within)


if __name__ == "__main__":
    main()
