"""Compare reused and independent coordinates after a geometric chart assignment."""

from math import pi, sqrt
from statistics import NormalDist

import torch

from torch_bsf import BezierModel, BezierSpace, Points, SimploidalSet

DTYPE = torch.float64
SEPARATION = 0.4
CONTRAST = 0.1
READINGS = 480
TRIALS = 2048


def _chart_centers() -> torch.Tensor:
    domain = SimploidalSet()
    edges = (domain.add_simplex(1), domain.add_simplex(1))
    space = BezierSpace.on_set(domain, degree=1)
    coefficients = torch.empty((space.n_controls, 3), dtype=DTYPE)
    for edge, sign in zip(edges, (-1, 1), strict=True):
        for index, position in (((1, 0), -1), ((0, 1), 1)):
            control = space.control_index(index, cell=edge)
            coefficients[control] = torch.tensor([position, sign * SEPARATION, sign * CONTRAST], dtype=DTYPE)
    model = BezierModel(space, coefficients)
    sites = Points.from_cells(space, [(edge, [[0.5, 0.5]]) for edge in edges])
    return model(sites)[:, 1:]


def _replay(centers: torch.Tensor, rho: float, generator: torch.Generator) -> None:
    normal = NormalDist()
    attenuation = 2 * normal.cdf(SEPARATION) - 1
    kappa = 2 * normal.pdf(SEPARATION)
    residual = sqrt(1 - rho**2)
    corrected_variance = ((1 - attenuation**2) * (CONTRAST - rho * SEPARATION) ** 2 + residual**2) / attenuation**2
    assignment_variance = (1 + SEPARATION**2 - (attenuation * SEPARATION + kappa) ** 2) / attenuation**2
    fresh_variance = (1 + (1 - attenuation**2) * CONTRAST**2) / attenuation**2
    raw_bias = rho * kappa / attenuation
    raw_variance = (1 + CONTRAST**2 - (attenuation * CONTRAST + rho * kappa) ** 2) / attenuation**2

    def calibrated_mse(pairs: int) -> float:
        n = READINGS - 2 * pairs
        return corrected_variance / n + residual**2 / (pairs - 2) * (kappa**2 / attenuation**2 + assignment_variance / n)

    pairs = min(range(3, READINGS // 2), key=calibrated_mse)
    n = READINGS - 2 * pairs
    means = centers[torch.randint(2, (TRIALS, READINGS), generator=generator)]
    noise = torch.randn((TRIALS, READINGS, 2), generator=generator, dtype=DTYPE)
    assignment = means[..., 0] + noise[..., 0]
    coordinate = means[..., 1] + rho * noise[..., 0] + residual * noise[..., 1]
    signed = assignment.sign()
    raw = (signed * coordinate).mean(dim=1) / attenuation

    fresh_n = READINGS // 2
    fresh_y = means[:, :fresh_n, 1] + torch.randn((TRIALS, fresh_n), generator=generator, dtype=DTYPE)
    fresh = (signed[:, :fresh_n] * fresh_y).mean(dim=1) / attenuation

    repeat_differences = torch.randn((TRIALS, pairs, 2), generator=generator, dtype=DTYPE)
    x = repeat_differences[..., 0]
    y = rho * x + residual * repeat_differences[..., 1]
    slope = (x * y).sum(dim=1) / x.square().sum(dim=1)
    corrected = (signed[:, :n] * (coordinate[:, :n] - slope[:, None] * assignment[:, :n])).mean(dim=1) / attenuation
    corrected = corrected + slope * SEPARATION

    for name, estimate, bias, mse in (
        ("reuse", raw, raw_bias, raw_variance / READINGS + raw_bias**2),
        ("fresh", fresh, 0.0, fresh_variance / fresh_n),
        ("calibrated", corrected, 0.0, calibrated_mse(pairs)),
    ):
        errors = estimate - CONTRAST
        observed_bias = errors.mean().item()
        observed_mse = errors.square().mean().item()
        assert abs(observed_bias - bias) < 5 * sqrt(mse / TRIALS)
        assert abs(observed_mse / mse - 1) < 0.15
        print(rho, pairs, name, f"{bias:.6f}", f"{observed_bias:.6f}", f"{mse:.6f}", f"{observed_mse:.6f}")


@torch.inference_mode()
def main() -> None:
    generator = torch.Generator().manual_seed(610_327)
    centers = _chart_centers()
    print("rho calibration_pairs method analytic_bias simulated_bias analytic_mse simulated_mse")
    for rho in (0.0, 0.55, 0.85):
        _replay(centers, rho, generator)

    standard_normal = NormalDist()
    grid = torch.linspace(-10, 10, 10_001, dtype=DTYPE)
    density = (-grid.square() / 2).exp() / sqrt(2 * pi)
    print("separation sign_to_posterior_variance_ratio")
    for separation in (0.02, 0.4, 2.0):
        attenuation = 2 * standard_normal.cdf(separation) - 1
        posterior_second_moment = torch.trapezoid(density * (separation * (grid + separation)).tanh().square(), grid).item()
        centered_contrast = CONTRAST - 0.85 * separation
        second_moment = centered_contrast**2 + 1 - 0.85**2
        sign_variance = second_moment / attenuation**2 - centered_contrast**2
        posterior_variance = second_moment / posterior_second_moment - centered_contrast**2
        ratio = sign_variance / posterior_variance
        assert ratio > 1
        if separation == 0.02:
            assert abs(ratio - pi / 2) < 1e-3
        print(separation, f"{ratio:.6f}")


if __name__ == "__main__":
    main()
