"""Replay a fixed ZDT3 budget for structure discovery and Bézier fitting."""

from argparse import ArgumentParser
from math import pi, sin, sqrt
from statistics import median

import numpy as np
import torch

from torch_bsf import BezierModel, BezierSpace, Samples, fit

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


def _chart_model(space: BezierSpace, local: torch.Tensor, observations: torch.Tensor) -> BezierModel:
    samples = Samples(torch.stack((1 - local, local), dim=1), observations[:, None])
    return fit(space, samples).require_success().model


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
        model = _chart_model(space, u, observations)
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


def _structure_replay() -> None:
    print(f"seed={SEED} structure_calls={STRUCTURAL_CALLS} fitting_calls={FITTING_CALLS}")
    print("query_strategy degree candidate_components retained_length pareto_integrated_squared_error")
    for policy in ("uniform", "adaptive"):
        components = _discover(adaptive=policy == "adaptive")
        assert all(any(left**2 <= start and right**2 >= end for left, right in components) for start, end in PARETO_INTERVALS)
        retained_length = sum(right**2 - left**2 for left, right in components)
        for degree in (1, 2, 3):
            error = _fit_risk(components, degree, SEED)
            print(policy, degree, len(components), f"{retained_length:.6f}", f"{error:.8f}")


def _train_pair(
    components: list[tuple[float, float]], rng: torch.Generator, noise: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    nodes, weights = np.polynomial.legendre.leggauss(5)
    local = torch.from_numpy((1 + nodes) / 2)
    local_barycentric = torch.stack((1 - local, local), dim=1)
    first_space, second_space = (BezierSpace.simplex(dimension=1, degree=degree) for degree in (2, 3))
    blocks, extra = divmod(FITTING_CALLS // ROWS, len(components))
    first, second, means, measure = [], [], [], []
    for index, (left, right) in enumerate(components):
        local_training = torch.linspace(0, 1, ROWS, dtype=torch.float64).repeat(blocks + (index < extra))
        means_training = _tensor_value(left + (right - left) * local_training)
        observations = means_training + noise * torch.randn(means_training.shape, dtype=torch.float64, generator=rng)
        first.append(_chart_model(first_space, local_training, observations)(local_barycentric)[:, 0])
        second.append(_chart_model(second_space, local_training, observations)(local_barycentric)[:, 0])
        validation_parameters = left + (right - left) * local
        means.append(_tensor_value(validation_parameters))
        measure.append(torch.from_numpy(weights) * (right - left) * validation_parameters)
    return torch.cat(first), torch.cat(second), torch.cat(means), torch.cat(measure)


def _validation_counts(contrast: torch.Tensor, budget: int, optimize: bool) -> torch.Tensor:
    counts = torch.ones(len(contrast), dtype=torch.long)
    squared = contrast.square()
    for step in range(budget - len(counts)):
        index = int(torch.argmax(squared / (counts * (counts + 1)))) if optimize else step % len(counts)
        counts[index] += 1
    return counts


def _paired_replay() -> None:
    seed = 5_981_002
    trials, budget, noise = 256, 100, 0.16
    rng = torch.Generator().manual_seed(seed)
    components = _discover(adaptive=True)
    variance: list[list[float]] = [[], []]
    higher_loss = [0, 0]
    for _ in range(trials):
        first, second, means, weights = _train_pair(components, rng, noise)
        contrast = weights * (first - second)
        offset = torch.dot(weights, first.square() - second.square())
        truth = torch.dot(weights, (first - means).square() - (second - means).square())
        plans = [_validation_counts(contrast, budget, optimize) for optimize in (False, True)]
        assert all(counts.sum().item() == budget for counts in plans)
        max_count = max(int(counts.max()) for counts in plans)
        readings = means[:, None] + noise * torch.randn((len(means), max_count), dtype=torch.float64, generator=rng)
        prefix = readings.cumsum(dim=1)
        for index, counts in enumerate(plans):
            averages = prefix[torch.arange(len(means)), counts - 1] / counts
            estimate = offset - 2 * torch.dot(contrast, averages)
            variance[index].append((4 * noise**2 * (contrast.square() / counts).sum()).item())
            higher_loss[index] += int(estimate * truth < 0)
        assert variance[1][-1] <= variance[0][-1] + 1e-14

    print(f"seed={seed} trials={trials} structural={STRUCTURAL_CALLS} fit={FITTING_CALLS} validation={budget}")
    print("validation_policy median_variance higher_loss_selected")
    for index, label in enumerate(("equal", "paired_optimal")):
        print(label, f"{median(variance[index]):.9g}", higher_loss[index])


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--paired-validation", action="store_true", help="compare degrees using independent readings")
    if parser.parse_args().paired_validation:
        _paired_replay()
    else:
        _structure_replay()


if __name__ == "__main__":
    main()
