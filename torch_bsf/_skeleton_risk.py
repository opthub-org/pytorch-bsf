"""Closed risk formulas for skeleton fits and lattice designs."""

import math
import sys
from collections.abc import Callable, Iterator, Sequence
from fractions import Fraction

import torch

from torch_bsf._kernels.combinatorics import _indices
from torch_bsf._skeleton import _skeleton_stages
from torch_bsf.core import BezierSpace, Cell


def _integer_polynomial_product(left: list[int], right: list[int]) -> list[int]:
    coefficients = [0] * (len(left) + len(right) - 1)
    for i, a in enumerate(left):
        for j, b in enumerate(right):
            coefficients[i + j] += a * b
    return coefficients


def _kernel_product(left: list[list[int]], right: list[list[int]]) -> list[list[int]]:
    """Multiply two bivariate coefficient tables, retaining the same rectangle."""
    width = len(left)
    return [
        [sum(left[i][j] * right[h - i][ell - j] for i in range(h + 1) for j in range(ell + 1)) for ell in range(width)]
        for h in range(width)
    ]


def _exact_trace_kernel(power: int, maximum: int) -> tuple[list[list[int]], int]:
    """Compute the outside-coordinate kernel power after clearing denominators."""
    if not maximum:
        return [[1]], 1
    result = [[int(h == ell == 0) for ell in range(maximum + 1)] for h in range(maximum + 1)]
    if not power:
        return result, 1
    scale = math.lcm(*range(1, maximum + 2)) ** 2
    denominator = scale**power
    base = [
        [math.comb(h + ell, h) * (scale // ((h + 1) * (ell + 1))) for ell in range(maximum + 1)] for h in range(maximum + 1)
    ]
    while power:
        if power & 1:
            result = _kernel_product(result, base)
        power >>= 1
        if power:
            base = _kernel_product(base, base)
    return result, denominator


def _exact_simplex_face_traces(vertices: int, degree: int) -> tuple[Fraction, ...]:
    """Evaluate the proved scalar angular-mode sum in rational arithmetic."""
    if vertices == 2 and degree > 1:
        return Fraction(1, degree * (degree + 2)), Fraction(degree - 1)
    factorial = [math.factorial(i) for i in range(3 * degree)]
    volume = math.prod(range(vertices, vertices + 2 * degree))
    traces = []
    for size in range(1, min(vertices, degree) + 1):
        residual = degree - size
        kernel, denominator = _exact_trace_kernel(vertices - size, residual)
        total = 0
        for mode in range(residual + 1 if size > 1 else 1):
            multiplicity = math.comb(mode + size - 2, size - 2) if size > 1 else 1
            radial = [
                (-1) ** h * math.comb(residual - mode, h) * math.comb(residual + mode + 3 * size - 1, h) * factorial[h]
                for h in range(residual - mode + 1)
            ]
            total += multiplicity * sum(
                radial[h] * radial[ell] * factorial[2 * degree + size - h - ell - 1] * kernel[h][ell]
                for h in range(len(radial))
                for ell in range(len(radial))
            )
        traces.append(Fraction(total, factorial[size - 1] * volume * denominator))
    return tuple(traces)


def _lattice_factor_weights(vertices: int, degree: int, patterns: set[tuple[int, ...]]) -> dict[tuple[int, ...], int]:
    """Integrate squared simplex cardinal functions in a common integer scale."""
    factorials = [math.factorial(j) for j in range(2 * degree + 1)]
    tails = [1] * len(factorials)
    for j in reversed(range(2 * degree)):
        tails[j] = (vertices + j) * tails[j + 1]

    polynomials = [[1]]
    for a in range(degree):
        polynomials.append(_integer_polynomial_product(polynomials[-1], [a * a, -2 * degree * a, degree**2]))
    # Uniform simplex moments contribute j! for each power j in each factor.
    moments = [[coef * factorials[j] for j, coef in enumerate(poly)] for poly in polynomials]

    weights = {}
    for pattern in patterns:
        coefficients = [1]
        for a in pattern:
            coefficients = _integer_polynomial_product(coefficients, moments[a])
        multinomial = factorials[degree] // math.prod(factorials[a] for a in pattern)
        weights[pattern] = multinomial**2 * sum(c * t for c, t in zip(coefficients, tails, strict=True))
    return weights


def _lattice_factor_cross_weight(vertices: int, degree: int, pairs: tuple[tuple[int, int], ...]) -> int:
    """Integrate a pair of simplex cardinals in the same scale as their squares."""
    factorials = [math.factorial(j) for j in range(2 * degree + 1)]
    falling = [[1]]
    for order in range(degree):
        falling.append(_integer_polynomial_product(falling[-1], [-order, degree]))
    coefficients = [1]
    for a, b in pairs:
        polynomial = _integer_polynomial_product(falling[a], falling[b])
        moments = [value * factorials[j] for j, value in enumerate(polynomial)]
        coefficients = _integer_polynomial_product(coefficients, moments)
    tails = [1] * (2 * degree + 1)
    for j in reversed(range(2 * degree)):
        tails[j] = (vertices + j) * tails[j + 1]
    multinomial_product = factorials[degree] ** 2 // math.prod(factorials[a] * factorials[b] for a, b in pairs)
    return multinomial_product * sum(value * tail for value, tail in zip(coefficients, tails, strict=True))


def _risk_contribution(weight: float, trace: float) -> float:
    """Retain structural zeros, rejecting positive contributions without normal float64 precision."""
    value = weight * trace
    if not math.isfinite(value):
        raise ValueError("assembled risk is not finite in float64.")
    if trace < 0:
        raise ValueError("closed risk is unreliable in float64: a negative trace was computed.")
    if weight > 0 and trace > 0 and value < sys.float_info.min:
        raise ValueError("assembled risk underflow: a positive trace has insufficient float64 relative precision.")
    return value


def _graph_chart_terms(cell: Cell, chart: int, weight: float, owners: dict[int, int]) -> Iterator[tuple[int, float]]:
    if not cell.dimensions:
        yield chart, weight
        return
    degree = cell.degree[0]
    left, right = owners[cell.controls[0]], owners[cell.controls[-1]]
    if left == right:
        loop = 2 / ((degree + 1) * (degree + 1 + (-1) ** degree))
        yield left, _risk_contribution(weight, loop)
    else:
        endpoint = _risk_contribution(weight, 1 / (degree * (degree + 2)))
        yield left, endpoint
        yield right, endpoint
    if degree > 1:
        yield chart, _risk_contribution(weight, degree - 1)


def _linear_chart_terms(cell: Cell, weight: float, owners: dict[int, int], pair_limit: int) -> Iterator[tuple[int, float]]:
    fibers: dict[int, list[int]] = {}
    for i, control in enumerate(cell.controls):
        fibers.setdefault(control, []).append(i)
    if len(fibers) == 1:
        # The assembled basis is identically one, even with identified corners.
        yield owners[cell.controls[0]], weight
        return
    if sum(len(fiber) ** 2 for fiber in fibers.values()) > pair_limit:
        raise ValueError("linear risk exceeds the local corner-pair limit; pass explicit sampling shares.")
    corners = [tuple(alpha.index(1) for alpha in index) for index in _indices(cell.dimensions, cell.degree)]
    denominator = math.prod((a + 1) * (a + 2) for a in cell.dimensions)
    for control, fiber in fibers.items():
        numerator = sum(2 ** sum(a == b for a, b in zip(corners[i], corners[j], strict=True)) for i in fiber for j in fiber)
        yield owners[control], _risk_contribution(weight, numerator / denominator)


def _regular_chart_terms(
    cell: Cell,
    weight: float,
    owners: dict[int, int],
    factor_coefficients: Callable[[int, int], tuple[float, ...]],
    factors: dict[tuple[int, int], tuple[float, ...]],
) -> Iterator[tuple[int, float]]:
    traces = []
    for a, d in zip(cell.dimensions, cell.degree, strict=True):
        key = (a, d)
        if key not in factors:
            values = factor_coefficients(a, d)
            factors[key] = tuple(value / math.comb(a + 1, m + 1) ** 2 for m, value in enumerate(values))
        traces.append(factors[key])
    # Each local control is distinct. The proper controls of one owner have the same support.
    seen = set()
    for control, index in zip(cell.controls, _indices(cell.dimensions, cell.degree), strict=True):
        owner = owners[control]
        if owner in seen:
            continue
        seen.add(owner)
        value = math.prod(trace[sum(v > 0 for v in alpha) - 1] for trace, alpha in zip(traces, index, strict=True))
        yield owner, _risk_contribution(weight, value)


def _fitting_chart_dependencies(cells: Sequence[Cell], owners: dict[int, int], charts: Sequence[int]) -> set[int]:
    """Find fitting cells whose proper controls can influence the selected charts."""
    dependencies = set(charts)
    pending = list(dependencies)
    while pending:
        for control in cells[pending.pop()].controls:
            owner = owners[control]
            if owner not in dependencies:
                dependencies.add(owner)
                pending.append(owner)
    return dependencies


def _closed_chart_terms(
    cells: Sequence[Cell],
    charts: Sequence[int],
    owners: dict[int, int],
    factor_coefficients: Callable[[int, int], tuple[float, ...]],
    pair_limit: int,
) -> Callable[[int, float], Iterator[tuple[int, float]]] | None:
    relevant = [cells[i] for i in _fitting_chart_dependencies(cells, owners, charts)]
    if all(sum(cell.dimensions) <= 1 for cell in relevant):
        return lambda chart, weight: _graph_chart_terms(cells[chart], chart, weight, owners)
    if all(d == 1 for cell in relevant for d in cell.degree):
        return lambda chart, weight: _linear_chart_terms(cells[chart], weight, owners, pair_limit)
    if all(len(set(cell.controls)) == len(cell.controls) for cell in relevant):
        factors: dict[tuple[int, int], tuple[float, ...]] = {}
        return lambda chart, weight: _regular_chart_terms(cells[chart], weight, owners, factor_coefficients, factors)
    return None


def _closed_chart_risk_terms(
    space: BezierSpace,
    owners: dict[int, int],
    charts: Sequence[int],
    factor_coefficients: Callable[[int], Callable[[int, int], tuple[float, ...]]],
    pair_limit: int,
) -> list[Iterator[tuple[int, float]] | None]:
    result = []
    for chart in charts:
        factors = factor_coefficients(len(space.cells[chart].dimensions))
        terms = _closed_chart_terms(space.cells, [chart], owners, factors, pair_limit)
        result.append(None if terms is None else terms(chart, 1.0))
    return result


def _closed_risk_coefficients(
    space: BezierSpace,
    weights: torch.Tensor,
    factor_coefficients: Callable[[int, int], tuple[float, ...]],
    pair_limit: int,
) -> dict[int, float] | None:
    """Select only proved closed-form cases; return None for general identified nonlinear sets."""
    stages = _skeleton_stages(space)
    owners = {control: cid for cid, proper in stages for control in proper}
    charts = [i for i, weight in enumerate(weights.tolist()) if weight]
    terms = _closed_chart_terms(space.cells, charts, owners, factor_coefficients, pair_limit)
    if terms is None:
        return None
    contributions: dict[int, list[float]] = {cid: [] for cid, _ in stages}
    for chart, (_, weight) in enumerate(zip(space.cells, weights.tolist(), strict=True)):
        if weight:
            for owner, value in terms(chart, weight):
                contributions[owner].append(value)
    return {cid: math.fsum(values) for cid, values in contributions.items()}
