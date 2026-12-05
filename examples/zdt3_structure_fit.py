"""Replay a fixed ZDT3 budget for structure discovery and Bézier fitting."""

from math import pi, sin, sqrt

import torch

from torch_bsf import BezierSpace, Samples, fit

STRUCTURAL_CALLS = 129
FITTING_CALLS = 255
ROWS = 5
SEED = 85_914
PARETO_INTERVALS = ((0, 0.083002), (0.182229, 0.257762), (0.409314, 0.453882), (0.618397, 0.652512), (0.823332, 0.851833))


def _value(point: float) -> float:
    coordinate = point**2
    return 1 - point - coordinate * sin(10 * pi * coordinate)


def _tensor_value(points: torch.Tensor) -> torch.Tensor:
    coordinate = points.square()
    return 1 - points - coordinate * torch.sin(10 * pi * coordinate)


def _intervals(values: dict[float, float]) -> list[tuple[float, float, float]]:
    """Return uncertified intervals and their Lipschitz widths."""
    points = sorted(values)
    witness = values[points[0]]
    retained = []
    for left, right in zip(points[:-1], points[1:], strict=True):
        witness = min(witness, values[left])
        lipschitz_width = (1 + 2 * right + 20 * pi * right**3) * (right - left)
        lower = (values[left] + values[right] - lipschitz_width) / 2
        if lower <= witness:
            retained.append((left, right, lipschitz_width))
    return retained


def _discover(adaptive: bool) -> list[tuple[float, float]]:
    values = {0.0: _value(0.0), 1.0: _value(1.0)}
    for i in range(1, STRUCTURAL_CALLS - 1):
        if adaptive:
            left, right, _ = max(_intervals(values), key=lambda interval: interval[2])
            point = (left + right) / 2
        else:
            point = sqrt(i / (STRUCTURAL_CALLS - 1))
        values[point] = _value(point)
    assert len(values) == STRUCTURAL_CALLS
    components: list[tuple[float, float]] = []
    for left, right, _ in _intervals(values):
        if components and components[-1][1] == left:
            components[-1] = (components[-1][0], right)
        else:
            components.append((left, right))
    return components


def _fit_risk(components: list[tuple[float, float]], degree: int, seed: int) -> float:
    generator = torch.Generator().manual_seed(seed)
    dtype = torch.float64
    space = BezierSpace.simplex(dimension=1, degree=degree)
    blocks, extra = divmod(FITTING_CALLS // ROWS, len(components))
    integrated = 0.0
    measured = 0
    for i, (left, right) in enumerate(components):
        readings = blocks + (i < extra)
        u = torch.linspace(0, 1, ROWS, dtype=dtype).repeat(readings)
        observations = _tensor_value(left + (right - left) * u) + 0.025 * torch.randn(
            u.shape, dtype=dtype, generator=generator
        )
        samples = Samples(torch.stack((1 - u, u), dim=1), observations[:, None])
        model = fit(space, samples).require_success().model
        measured += len(u)
        for start, end in PARETO_INTERVALS:
            low, high = max(start, left**2), min(end, right**2)
            if low < high:
                t = torch.linspace(low, high, 257, dtype=dtype)
                coordinate = t.sqrt()
                local = (coordinate - left) / (right - left)
                prediction = model(torch.stack((1 - local, local), dim=1))[:, 0]
                integrated += torch.trapezoid((prediction - _tensor_value(coordinate)).square(), t).item()
    assert measured == FITTING_CALLS
    return integrated


def main() -> None:
    print(f"seed={SEED} structure_calls={STRUCTURAL_CALLS} fitting_calls={FITTING_CALLS}")
    print("query_strategy degree candidate_components retained_length pareto_integrated_squared_error")
    for policy in ("uniform", "adaptive"):
        components = _discover(adaptive=policy == "adaptive")
        assert all(any(left**2 <= start and right**2 >= end for left, right in components) for start, end in PARETO_INTERVALS)
        retained_length = sum(right**2 - left**2 for left, right in components)
        for degree in (1, 2, 3):
            error = _fit_risk(components, degree, SEED)
            print(policy, degree, len(components), f"{retained_length:.6f}", f"{error:.8f}")


if __name__ == "__main__":
    main()
