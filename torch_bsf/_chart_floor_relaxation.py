"""Select candidate chart weights from a continuous row-budget relaxation."""

from collections import Counter
from collections.abc import Callable, Iterator, Sequence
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
from functools import partial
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
    charge: Callable[[int], None] | None = None,
    *,
    clamp_first: bool = True,
) -> list[_Real]:
    faces = [
        (j, cost, floor, multiplicity, root(cost * max(zero, weight)))
        for j, (group, weight) in enumerate(zip(groups, weights, strict=True))
        for (cost, floor), multiplicity in group.items()
    ]
    remaining = total - sum((floor * size for _, _, floor, size, base in faces if not base), zero)
    active = [i for i, (_, _, _, _, base) in enumerate(faces) if base]
    spend = charge or (lambda _: None)
    level = zero
    # The bounded trial retains the initial sorted sweep and its
    # score-evaluation allowance. The continuation tries cheap clamping first.
    scans = max(2, (len(active) - 1).bit_length()) if clamp_first else 0
    for _ in range(scans):
        if not active:
            break
        spend(len(active))
        level = remaining / sum((faces[i][3] * faces[i][4] for i in active), zero)
        keep = [i for i in active if level * faces[i][4] >= faces[i][2]]
        if len(keep) == len(active):
            break
        remaining -= sum(
            (faces[i][2] * faces[i][3] for i in active if level * faces[i][4] < faces[i][2]),
            zero,
        )
        active = keep
    else:
        if active:
            spend(len(active) * (1 + (len(active) - 1).bit_length()))
            extra = remaining - sum((faces[i][2] * faces[i][3] for i in active), zero)
            thresholds = sorted(
                ((faces[i][2] / faces[i][4], faces[i][2], faces[i][3], faces[i][4]) for i in active),
                key=lambda entry: entry[0],
            )
            weight, active_floors = zero, zero
            for threshold, floor, size, base in thresholds:
                if weight and extra + active_floors <= threshold * weight:
                    break
                weight += size * base
                active_floors += size * floor
            level = (extra + active_floors) / weight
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
    work_limit: int | None,
) -> Iterator[tuple[list[_Real], bool]]:
    work = work_limit
    resumed = False
    distinct = [Counter(zip(group, floors, strict=True)) for group, floors in zip(costs, minima, strict=True)]
    faces = sum(map(len, distinct))

    def charge(units: int) -> None:
        nonlocal work
        if work is not None:
            work -= units
            if work < 0:
                raise _ChartRelaxationWorkExhausted

    def score_at(weights: Sequence[_Real], total: _Real) -> list[_Real]:
        charge(faces)
        return _continuous_chart_scores(
            distinct, weights, total, zero, root, charge if resumed else None, clamp_first=resumed or work is None
        )

    last = one
    remaining = steps
    while remaining:
        total = (first + last) / (one + one)
        if total in (first, last):
            break
        try:
            scores = _refine_continuous_weights(score_at, initial, lower, upper, total, zero, one, tolerance, steps)
        except _ChartRelaxationWorkExhausted:
            if resumed:
                break
            yield initial.copy(), True
            assert work_limit is not None
            # A continuation may narrow exact windows without spending the
            # entire numerical iteration budget on a wide Decimal instance.
            work = 4 * work_limit
            resumed = True
            continue
        remaining -= 1
        if _worst_continuous_risk(scores, lower, upper, zero, one) > goal:
            first = total
        else:
            last = total
    yield initial.copy(), False


def _decimal_floor_chart_weights(
    costs: Sequence[Sequence[Fraction]],
    minima: Sequence[Sequence[Fraction]],
    lower: Sequence[Fraction],
    upper: Sequence[Fraction],
    initial: Sequence[Fraction],
    target: Fraction,
    first: Fraction,
    digits: int,
    work_limit: int | None,
) -> Iterator[tuple[list[Decimal], bool]]:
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
        trial = _numeric_floor_chart_weights(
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
    while True:
        with localcontext(precision):
            weights = next(trial, None)
        if weights is None:
            return
        yield weights


def _exact_trial_weights(
    fractions: Sequence[Fraction], lower: Sequence[Fraction], upper: Sequence[Fraction]
) -> tuple[Fraction, ...]:
    exact = [min(hi, max(lo, w)) for w, lo, hi in zip(fractions, lower, upper, strict=True)]
    difference = 1 - sum(exact, Fraction(0))
    for i, (lo, hi) in enumerate(zip(lower, upper, strict=True)):
        step = min(hi - exact[i], max(lo - exact[i], difference))
        exact[i] += step
        difference -= step
        if not difference:
            break
    assert not difference
    return tuple(exact)


def floor_chart_weight_trials(
    groups: Sequence[Sequence[Fraction]],
    floors: Sequence[Sequence[int]],
    lower: Sequence[Fraction],
    upper: Sequence[Fraction],
    initial: Sequence[Fraction],
    target: Fraction,
    minimum_total: int,
    maximum_total: int,
) -> Iterator[tuple[tuple[Fraction, ...], bool]]:
    """Yield the bounded trial and its continuation as exact feasible weights."""
    if minimum_total > maximum_total:
        return
    scale = max(max(group) for group in groups)
    target_scale = target * maximum_total / scale
    scaled = [[cost / scale for cost in row] for row in groups]
    floor_ratios = [[Fraction(floor, maximum_total) for floor in row] for row in floors]
    first = Fraction(minimum_total, maximum_total)
    work_limit = _CHART_RELAXATION_WORK_LIMIT
    if maximum_total - minimum_total > work_limit:
        work_limit *= 4
    bit_size = maximum_total.bit_length()
    trials: Callable[[], Iterator[tuple[list[Decimal], bool]] | Iterator[tuple[list[float], bool]]]
    if bit_size > 42:
        digits = min(120, max(34, bit_size * 30103 // 100_000 + 20))
        trials = partial(
            _decimal_floor_chart_weights,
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
    else:
        try:
            goal = float(target_scale)
        except OverflowError:
            return
        costs = [list(map(float, row)) for row in scaled]
        minima = [list(map(float, row)) for row in floor_ratios]
        if not isfinite(goal) or not goal or any(value < 1e-280 for row in costs + minima for value in row):
            return
        trials = partial(
            _numeric_floor_chart_weights,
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
    try:
        for values, may_resume in trials():
            fractions = [Fraction(value) for value in values]
            if bit_size <= 42:
                fractions = [value.limit_denominator(1 << 52) for value in fractions]
            yield _exact_trial_weights(fractions, lower, upper), may_resume
    except DecimalException:
        return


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
    """Return the first admissible rational trial profile."""
    first_trial = next(
        floor_chart_weight_trials(groups, floors, lower, upper, initial, target, minimum_total, maximum_total),
        None,
    )
    return None if first_trial is None else first_trial[0]
