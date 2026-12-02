"""Select candidate chart weights from a continuous row-budget relaxation."""

from collections import Counter
from collections.abc import Callable, Sequence
from decimal import (
    MAX_EMAX,
    MIN_EMIN,
    ROUND_HALF_EVEN,
    Context,
    Decimal,
    DecimalException,
    DivisionByZero,
    InvalidOperation,
    Overflow,
    localcontext,
)
from fractions import Fraction
from math import isfinite, sqrt
from typing import TypeVar

_Real = TypeVar("_Real", float, Decimal)
_CHART_RELAXATION_WORK_LIMIT = 1 << 18


class _ChartRelaxationWorkExhausted(Exception):
    """End an optional weight trial after its score-evaluation allowance."""


def _continuous_chart_scores(
    groups: Sequence[dict[tuple[_Real, _Real], int]],
    weights: Sequence[_Real],
    total: _Real,
    zero: _Real,
    root: Callable[[_Real], _Real],
) -> list[_Real]:
    faces = [
        (j, cost, floor, multiplicity, root(cost * max(zero, weight)))
        for j, (group, weight) in enumerate(zip(groups, weights, strict=True))
        for (cost, floor), multiplicity in group.items()
    ]
    remaining = total - sum((floor * size for _, _, floor, size, base in faces if not base), zero)
    active = [index for index, (_, _, _, _, base) in enumerate(faces) if base]
    level = zero
    while active:
        level = remaining / sum((faces[index][3] * faces[index][4] for index in active), zero)
        keep = [index for index in active if level * faces[index][4] >= faces[index][2]]
        if len(keep) == len(active):
            break
        remaining -= sum(
            (faces[index][2] * faces[index][3] for index in active if level * faces[index][4] < faces[index][2]),
            zero,
        )
        active = keep
    scores = [zero] * len(weights)
    for chart, cost, floor, size, base in faces:
        scores[chart] += size * cost / max(floor, level * base)
    return scores


def _refine_continuous_weights(
    scores_at: Callable[[Sequence[_Real], _Real], list[_Real]],
    weights: list[_Real],
    lower: Sequence[_Real],
    upper: Sequence[_Real],
    total: _Real,
    zero: _Real,
    one: _Real,
    tolerance: _Real,
    steps: int,
) -> list[_Real]:
    two = one + one
    for _ in range(24 * len(weights)):
        scores = scores_at(weights, total)
        high = max(
            (i for i, w in enumerate(weights) if w < upper[i] - tolerance),
            key=scores.__getitem__,
            default=None,
        )
        low = min(
            (i for i, w in enumerate(weights) if w > lower[i] + tolerance),
            key=scores.__getitem__,
            default=None,
        )
        if high is None or low is None or scores[high] - scores[low] <= tolerance * max(one, scores[high]):
            return scores
        first, second = weights[high], weights[low]
        left, right = zero, min(upper[high] - first, second - lower[low])
        for _ in range(steps):
            middle = (left + right) / two
            weights[high], weights[low] = first + middle, second - middle
            evaluated = scores_at(weights, total)
            if evaluated[high] > evaluated[low]:
                left = middle
            else:
                right = middle
        weights[high], weights[low] = first + left, second - left
    return scores_at(weights, total)


def _worst_continuous_risk(
    scores: Sequence[_Real],
    lower: Sequence[_Real],
    upper: Sequence[_Real],
    zero: _Real,
    one: _Real,
) -> _Real:
    remaining = max(zero, one - sum(lower, zero))
    risk = sum((w * value for w, value in zip(lower, scores, strict=True)), zero)
    for i in sorted(range(len(scores)), key=scores.__getitem__, reverse=True):
        added = min(remaining, upper[i] - lower[i])
        risk += added * scores[i]
        remaining -= added
        if remaining <= zero:
            break
    return risk


def _numeric_floor_chart_weights(
    costs: Sequence[Sequence[_Real]],
    minima: Sequence[Sequence[_Real]],
    initial: list[_Real],
    lower: Sequence[_Real],
    upper: Sequence[_Real],
    goal: _Real,
    first: _Real,
    zero: _Real,
    one: _Real,
    tolerance: _Real,
    steps: int,
    root: Callable[[_Real], _Real],
    work_limit: int,
) -> list[_Real]:
    work = work_limit
    distinct = [Counter(zip(group, floors, strict=True)) for group, floors in zip(costs, minima, strict=True)]
    faces = sum(map(len, distinct))

    def score_at(weights: Sequence[_Real], total: _Real) -> list[_Real]:
        nonlocal work
        work -= faces
        if work < 0:
            raise _ChartRelaxationWorkExhausted
        return _continuous_chart_scores(distinct, weights, total, zero, root)

    last = one
    for _ in range(steps):
        total = (first + last) / (one + one)
        if total in (first, last):
            break
        try:
            scores = _refine_continuous_weights(score_at, initial, lower, upper, total, zero, one, tolerance, steps)
        except _ChartRelaxationWorkExhausted:
            break
        if _worst_continuous_risk(scores, lower, upper, zero, one) > goal:
            first = total
        else:
            last = total
    return initial


def _decimal_floor_chart_weights(
    costs: Sequence[Sequence[Fraction]],
    minima: Sequence[Sequence[Fraction]],
    lower: Sequence[Fraction],
    upper: Sequence[Fraction],
    initial: Sequence[Fraction],
    target: Fraction,
    first: Fraction,
    digits: int,
    work_limit: int,
) -> list[Decimal]:
    def decimal(value: Fraction) -> Decimal:
        return Decimal(value.numerator) / Decimal(value.denominator)

    precision = Context(
        prec=digits,
        rounding=ROUND_HALF_EVEN,
        Emin=MIN_EMIN,
        Emax=MAX_EMAX,
        traps=[InvalidOperation, DivisionByZero, Overflow],
    )
    with localcontext(precision):
        zero, one = Decimal(0), Decimal(1)
        return _numeric_floor_chart_weights(
            [list(map(decimal, row)) for row in costs],
            [list(map(decimal, row)) for row in minima],
            list(map(decimal, initial)),
            list(map(decimal, lower)),
            list(map(decimal, upper)),
            decimal(target),
            decimal(first),
            zero,
            one,
            Decimal(10) ** (8 - digits),
            4 * digits,
            Decimal.sqrt,
            work_limit,
        )


def relaxed_floor_chart_weights(
    groups: Sequence[Sequence[Fraction]],
    floors: Sequence[Sequence[int]],
    lower: Sequence[Fraction],
    upper: Sequence[Fraction],
    initial: Sequence[Fraction],
    target: Fraction,
    minimum_total: int,
    maximum_total: int,
) -> tuple[Fraction, ...] | None:
    """Select an admissible rational trial profile. Estimates supply no budget certificate."""
    if minimum_total > maximum_total:
        return None
    scale = max(max(group) for group in groups)
    target_scale = target * maximum_total / scale
    scaled = [[cost / scale for cost in row] for row in groups]
    floor_ratios = [[Fraction(floor, maximum_total) for floor in row] for row in floors]
    first = Fraction(minimum_total, maximum_total)
    work_limit = _CHART_RELAXATION_WORK_LIMIT
    if maximum_total - minimum_total > work_limit:
        work_limit *= 4
    bit_size = maximum_total.bit_length()
    if bit_size > 42:
        digits = min(120, max(34, bit_size * 30103 // 100_000 + 20))
        try:
            values = _decimal_floor_chart_weights(
                scaled,
                floor_ratios,
                lower,
                upper,
                initial,
                target_scale,
                first,
                digits,
                work_limit,
            )
        except DecimalException:
            return None
        fractions = list(map(Fraction, values))
    else:
        try:
            goal = float(target_scale)
        except OverflowError:
            return None
        costs = [list(map(float, row)) for row in scaled]
        minima = [list(map(float, row)) for row in floor_ratios]
        if not isfinite(goal) or not goal or any(value < 1e-280 for row in costs + minima for value in row):
            return None
        weights = _numeric_floor_chart_weights(
            costs,
            minima,
            list(map(float, initial)),
            list(map(float, lower)),
            list(map(float, upper)),
            goal,
            float(first),
            0.0,
            1.0,
            1e-14,
            52,
            sqrt,
            work_limit,
        )
        fractions = [Fraction(w).limit_denominator(1 << 52) for w in weights]
    exact = [min(hi, max(lo, w)) for w, lo, hi in zip(fractions, lower, upper, strict=True)]
    difference = 1 - sum(exact, Fraction(0))
    for i, (lo, hi) in enumerate(zip(lower, upper, strict=True)):
        step = min(hi - exact[i], max(lo - exact[i], difference))
        exact[i] += step
        difference -= step
        if not difference:
            return tuple(exact)
    return None
