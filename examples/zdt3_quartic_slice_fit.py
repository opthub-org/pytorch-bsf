"""Replay two-radius ZDT3 calibration and fit the known Pareto charts."""

from math import sqrt

import torch
from zdt3_structure_fit import FITTING_CALLS, PARETO_INTERVALS, ROWS, _chart_model, _tensor_value

from torch_bsf import BezierSpace

DIMENSION = 29
CALIBRATION_CALLS = 256
SEED = 3_760_924
NOISE = 0.01
CURVATURE = 9.0 / DIMENSION
DTYPE = torch.float64


def _sign_block(rows: int) -> torch.Tensor:
    matrix = torch.ones((1, 1), dtype=DTYPE)
    while len(matrix) < rows:
        matrix = torch.cat((torch.cat((matrix, matrix), dim=1), torch.cat((matrix, -matrix), dim=1)))
    return matrix[:, :DIMENSION]


def _excess(points: torch.Tensor, hidden: torch.Tensor, quartic: torch.Tensor) -> torch.Tensor:
    squared = (points - hidden).square()
    return CURVATURE * (squared * (1 + quartic * squared)).sum(dim=-1)


def _contrast(
    signs: torch.Tensor, radius: float, hidden: torch.Tensor, quartic: torch.Tensor, generator: torch.Generator
) -> torch.Tensor:
    vertices = torch.stack((0.5 + radius * signs, 0.5 - radius * signs))
    values = _excess(vertices, hidden, quartic)
    values = values + NOISE * torch.randn(values.shape, generator=generator, dtype=DTYPE)
    return -(signs.T @ (values[0] - values[1])) / (4 * CURVATURE * radius * len(signs))


def _fit_charts(nuisance: float, generator: torch.Generator) -> float:
    space = BezierSpace.simplex(dimension=1, degree=3)
    rows_per_chart, extra = divmod(FITTING_CALLS // ROWS, len(PARETO_INTERVALS))
    risk = 0.0
    calls = 0
    for index, (lower, upper) in enumerate(PARETO_INTERVALS):
        left, width = sqrt(lower), sqrt(upper) - sqrt(lower)
        local = torch.linspace(0, 1, ROWS, dtype=DTYPE).repeat(rows_per_chart + (index < extra))
        positions = left + width * local
        observations = _tensor_value(positions) + (nuisance - 1) - positions * (sqrt(nuisance) - 1)
        observations += NOISE * torch.randn(observations.shape, generator=generator, dtype=DTYPE)
        fitted = _chart_model(space, local, observations)
        coordinate = torch.linspace(lower, upper, 257, dtype=DTYPE)
        points = coordinate.sqrt()
        local = (points - left) / width
        prediction = fitted(torch.stack((1 - local, local), dim=1))[:, 0]
        risk += torch.trapezoid((prediction - _tensor_value(points)).square(), coordinate).item()
        calls += len(observations)
    assert calls == FITTING_CALLS
    return risk


def main() -> None:
    generator = torch.Generator().manual_seed(SEED)
    hidden = 0.12 + 0.76 * torch.rand(DIMENSION, dtype=DTYPE, generator=generator)
    quartic = 0.35 + 0.65 * torch.rand(DIMENSION, dtype=DTYPE, generator=generator)
    outer_signs = _sign_block(32)
    inner_signs = outer_signs.repeat(3, 1)
    outer = _contrast(outer_signs, 0.5, hidden, quartic, torch.Generator().manual_seed(SEED + 1))
    inner = _contrast(inner_signs, 0.25, hidden, quartic, torch.Generator().manual_seed(SEED + 2))
    basic = (4 * inner - outer) / 3
    higher = (8 / 3) * (outer - inner)
    same_sign = (basic.sign() * higher).clamp_min(0)
    magnitude = 2 * basic.abs() / (1 + (1 + 8 * same_sign * basic.abs()).sqrt())
    calibrated = 0.5 + basic.sign() * magnitude.clamp_max(0.5)

    vertex_signs = _sign_block(CALIBRATION_CALLS // 2)
    vertex = (0.5 + _contrast(vertex_signs, 0.5, hidden, quartic, torch.Generator().manual_seed(SEED + 1))).clamp(0, 1)
    assert 2 * (len(outer_signs) + len(inner_signs)) == 2 * len(vertex_signs) == CALIBRATION_CALLS

    print(f"seed={SEED} calibration_calls={CALIBRATION_CALLS} fitting_calls={FITTING_CALLS}")
    print("policy slice_squared_error fitted_integrated_squared_error")
    results = {}
    for name, estimate in (("vertex", vertex), ("two_radius", calibrated)):
        error = (estimate - hidden).square().sum().item()
        nuisance = 1 + _excess(estimate, hidden, quartic).item()
        risk = _fit_charts(nuisance, torch.Generator().manual_seed(SEED + 3))
        results[name] = error, risk
        print(name, f"{error:.8g}", f"{risk:.8g}")
    assert all(left < right for left, right in zip(results["two_radius"], results["vertex"], strict=True))


if __name__ == "__main__":
    main()
