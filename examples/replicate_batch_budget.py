"""Check a fixed reading budget with independent batches of correlated repeats."""

from fractions import Fraction
from math import isclose

import torch

from torch_bsf import BezierSpace
from torch_bsf.optimization import gram_matrix


def _optimal_counts(budget: int, opening: int, price: int, shared: Fraction) -> tuple[int, ...]:
    best_precision = Fraction(0)
    best_counts: tuple[int, ...] = ()
    for batches in range(1, budget // (opening + price) + 1):
        depth, larger = divmod((budget - batches * opening) // price, batches)
        counts = (depth,) * (batches - larger) + (depth + 1,) * larger
        precision = sum((count / (1 + shared * count) for count in counts), Fraction(0))
        if precision > best_precision:
            best_precision = precision
            best_counts = counts
    return best_counts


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
        precision = sum((count / (1 + shared * count) for count in counts), Fraction(0))
        batch_covariances = [(float(shared) + 1 / count) * within for count in counts]
        stacked = design.repeat(len(counts), 1)
        information = stacked.T @ torch.linalg.solve(torch.block_diag(*batch_covariances), stacked)
        exact_risk = risk_numerator / float(precision)
        direct_risk = torch.linalg.solve(information, gram).trace().item()
        assert isclose(direct_risk, exact_risk, rel_tol=1e-12)
        print(f"{shared} {len(counts)} {counts[0]} {sum(n > counts[0] for n in counts)} {exact_risk:.9g}")


if __name__ == "__main__":
    main()
