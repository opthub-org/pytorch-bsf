"""Find the exact risk range when the observation covariance is in a matrix interval."""

import torch

from torch_bsf import BezierSpace
from torch_bsf.optimization import gram_matrix


def _extremum(
    displaced: torch.Tensor, reference: torch.Tensor, tolerance: float, sign: int, bounds: tuple[float, float]
) -> float:
    lower, upper = bounds
    for _ in range(54):
        ratio = (lower + upper) / 2
        eigenvalues = torch.linalg.eigvalsh(displaced - ratio * reference)
        difference = eigenvalues.sum() + sign * tolerance * eigenvalues.abs().sum()
        if difference > 0:
            lower = ratio
        else:
            upper = ratio
    ratio = (lower + upper) / 2
    eigenvalues, vectors = torch.linalg.eigh(displaced - ratio * reference)
    covariance = (vectors * (1 + sign * tolerance * eigenvalues.sign())) @ vectors.T
    assert (torch.linalg.eigvalsh(covariance).sub(1).abs() <= tolerance + 1e-12).all()
    realized = float((covariance @ displaced).trace() / (covariance @ reference).trace())
    assert abs(realized - ratio) < 1e-12
    return ratio


def main() -> None:
    space = BezierSpace.simplex(1, degree=2)
    gram = gram_matrix(space)
    root_variances = torch.tensor((0.5, 1, 3), dtype=torch.float64).sqrt()

    def risk_matrix(sites: tuple[float, ...]) -> torch.Tensor:
        x = torch.tensor(sites, dtype=torch.float64)
        design = space.basis(torch.stack((1 - x, x), dim=-1)).to_dense()
        cardinal = torch.linalg.inv(design) * root_variances
        return cardinal.T @ gram @ cardinal

    displaced, reference = risk_matrix((0, 0.55, 1)), risk_matrix((0, 0.5, 1))
    factor_inverse = torch.linalg.inv(torch.linalg.cholesky(reference))
    extremes = torch.linalg.eigvalsh(factor_inverse @ displaced @ factor_inverse.T)
    bounds = float(extremes[0]), float(extremes[-1])
    nominal = float(displaced.trace() / reference.trace())
    print(f"nominal_factor={nominal:.9g} all_covariances=({bounds[0]:.9g}, {bounds[1]:.9g})")
    print("covariance_tolerance lowest_factor highest_factor")
    for tolerance in (0, 0.2, 0.5, 0.9, 0.999):
        lower = _extremum(displaced, reference, tolerance, -1, bounds)
        upper = _extremum(displaced, reference, tolerance, 1, bounds)
        assert lower <= nominal + 1e-12 and nominal <= upper + 1e-12
        print(f"{tolerance:.6g} {lower:.9g} {upper:.9g}")


if __name__ == "__main__":
    main()
