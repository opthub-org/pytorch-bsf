"""Check the covariance and risk scales near a batch-depth transition."""

from math import sqrt

import torch

from torch_bsf import BezierSpace
from torch_bsf.optimization import gram_matrix


def main() -> None:
    space = BezierSpace.simplex(1, degree=1)
    sites = torch.tensor(((1.0, 0.0), (0.0, 1.0)), dtype=torch.float64)
    design = space.basis(sites).to_dense()
    gram = gram_matrix(space)
    within = sites.new_tensor(((2, 1), (1, 3)))
    inverse = torch.linalg.inv(design)
    trace = (gram @ inverse @ within @ inverse.T).trace().item()

    print("budget transcript_kl_upper scaled_risk_excess_with_equal_spending")
    for budget in (2**28, 2**32, 2**36):
        shift = 1 / (8 * sqrt(budget))
        minus, plus = 1 - shift, 1 + shift
        divergence_upper = within.shape[0] * (2 * shift / 0.75) ** 2 * budget / 14
        assert sqrt(divergence_upper / 2) < 0.5
        for depth in (2, 3):
            identity = torch.eye(depth, dtype=sites.dtype)
            shared = torch.ones_like(identity)
            covariance_minus = torch.kron(identity + minus * shared, within)
            covariance_plus = torch.kron(identity + plus * shared, within)
            whitened = torch.linalg.solve(covariance_plus, covariance_minus)
            divergence = (whitened.trace() - whitened.shape[0] - torch.linalg.slogdet(whitened).logabsdet).item() / 2
            assert -1e-12 <= divergence <= 7 * divergence_upper / budget

        batches = (budget // 16, budget // 18)
        worst = 1.0
        for multiplier in (minus, plus):
            precision = sum(count / (multiplier + 1 / depth) for count, depth in zip(batches, (2, 3), strict=True))
            risk = trace / precision
            oracle_bound = trace * min((6 + depth) * (multiplier + 1 / depth) for depth in (2, 3)) / (budget - 9)
            worst = max(worst, risk / oracle_bound)
        assert worst > 1
        print(f"{budget} {divergence_upper:.9g} {sqrt(budget) * (worst - 1):.9g}")


if __name__ == "__main__":
    main()
