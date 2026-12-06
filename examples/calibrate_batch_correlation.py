"""Calibrate Gaussian batch correlation and reuse the pilot mean."""

import torch

from torch_bsf import BezierSpace
from torch_bsf.optimization import gram_matrix


def _f_quantile(probability: float) -> float:
    """Invert the F(4, 10) distribution for five batches of three readings."""
    lower, upper = 0.0, 1.0
    for _ in range(50):
        midpoint = (lower + upper) / 2
        cdf = 1 - (1 - midpoint) ** 5 * (1 + 5 * midpoint)
        if cdf < probability:
            lower = midpoint
        else:
            upper = midpoint
    beta_quantile = (lower + upper) / 2
    return 10 * beta_quantile / (4 * (1 - beta_quantile))


def main() -> None:
    space = BezierSpace.simplex(1, degree=2)
    sites = torch.tensor(((1.0, 0.0), (0.5, 0.5), (0.0, 1.0)), dtype=torch.float64)
    design = space.basis(sites).to_dense()
    gram = gram_matrix(space)
    control = sites.new_tensor((1.0, 2.0, 0.0))
    mean = design @ control
    covariance = sites.new_tensor(((2, 1, 0), (1, 2, 0), (0, 0, 1)))
    root = torch.linalg.cholesky(covariance)
    inverse = torch.linalg.inv(design)
    trace = (gram @ inverse @ covariance @ inverse.T).trace()

    batches, depth, trials = 5, 3, 20_000
    f_low, f_high = _f_quantile(0.025), _f_quantile(0.975)
    rng = torch.Generator().manual_seed(20261206)
    print("shared interval_coverage fit_risk_low_contrast fit_risk_high_contrast predicted_risk")
    for shared, expected in ((0.0, 0.975), (0.25, 0.95)):
        group_error = torch.randn(trials, batches, 1, 3, generator=rng, dtype=sites.dtype) @ root.T
        read_error = torch.randn(trials, batches, depth, 3, generator=rng, dtype=sites.dtype) @ root.T
        observations = mean + shared**0.5 * group_error + read_error
        projected = observations[..., 0]
        means = projected.mean(dim=2)
        within = ((projected - means[:, :, None]).square().sum(dim=(1, 2))) / (batches * (depth - 1))
        between = (means - means.mean(dim=1, keepdim=True)).square().sum(dim=1) / (batches - 1)
        statistic = between / within
        lower = (statistic / f_high - 1 / depth).clamp_min(0)
        upper = (statistic / f_low - 1 / depth).clamp_min(0)
        coverage = ((lower <= shared) & (shared <= upper)).to(sites.dtype).mean().item()
        assert abs(coverage - expected) < 0.009

        grand_mean = observations.mean(dim=(1, 2))
        errors = torch.linalg.solve(design, grand_mean.T).T - control
        squared_prediction_error = ((errors @ gram) * errors).sum(dim=1)
        small_contrast = statistic <= statistic.median()
        risks = (squared_prediction_error[small_contrast].mean(), squared_prediction_error[~small_contrast].mean())
        predicted_risk = trace * (shared + 1 / depth) / batches
        for risk in risks:
            torch.testing.assert_close(risk, predicted_risk, rtol=0.04, atol=0)
        print(f"{shared} {coverage:.6g} {risks[0]:.6g} {risks[1]:.6g} {predicted_risk:.6g}")


if __name__ == "__main__":
    main()
