"""Initialize a value-only Bézier fit from a recovered quadratic graph arc.

Run from the repository root with python examples/implicit_arc_initialization.py.
"""

import torch

from torch_bsf import BezierModel, BezierSpace, fit_point_cloud


def quadratic_arc(
    space: BezierSpace,
    tangent: torch.Tensor,
    normal: torch.Tensor,
    coefficients: tuple[float, float, float],
    interval: tuple[float, float],
) -> BezierModel:
    """Convert a quadratic graph on an occupied interval to Bernstein controls."""
    constant, slope, curvature = coefficients
    left, right = interval
    start = left * tangent + (constant + slope * left + curvature * left**2) * normal
    end = right * tangent + (constant + slope * right + curvature * right**2) * normal
    initial_derivative = tangent + (slope + 2 * curvature * left) * normal
    middle = start + (right - left) * initial_derivative / 2

    controls = torch.empty((space.n_controls, len(tangent)), dtype=tangent.dtype)
    for index, value in (((2, 0), start), ((1, 1), middle), ((0, 2), end)):
        controls[space.control_index(index)] = value
    return BezierModel(space, controls)


def main() -> None:
    space = BezierSpace.simplex(dimension=1, degree=2)
    tangent = torch.tensor([0.6, 0.8], dtype=torch.float64)
    normal = torch.tensor([-0.8, 0.6], dtype=torch.float64)
    interval = (-0.25, 0.5)
    curvature = 0.65

    unit = torch.linspace(0, 1, 41, dtype=torch.float64)
    parameters = torch.stack((1 - unit, unit), dim=1)
    position = interval[0] + (interval[1] - interval[0]) * unit
    clean = position[:, None] * tangent + curvature * position[:, None] ** 2 * normal
    exact = quadratic_arc(space, tangent, normal, (0.0, 0.0, curvature), interval)
    torch.testing.assert_close(exact(parameters), clean, rtol=0, atol=1e-14)

    generator = torch.Generator().manual_seed(3209)
    values = clean + 0.002 * torch.randn(clean.shape, dtype=clean.dtype, generator=generator)
    # A fitted graph summary supplies a starting curve, with no latent coordinates.
    initial = quadratic_arc(space, tangent, normal, (0.005, -0.01, 0.59), interval)
    result = fit_point_cloud(space, values, initial=initial).require_success()
    assert result.objective_history[-1] < result.objective_history[0]
    print(f"status={result.status}")
    print(f"initial_objective={result.objective_history[0]:.8g}")
    print(f"final_objective={result.objective_history[-1]:.8g}")


if __name__ == "__main__":
    main()
