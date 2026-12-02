"""Exact risk-target counts for two faces under several evaluation profiles."""

from bisect import bisect_left
from collections.abc import Callable, Iterator, Sequence
from fractions import Fraction
from itertools import accumulate
from math import ceil, isqrt, lcm
from typing import overload

_SparseProfile = tuple[tuple[int, Fraction], ...]
_BoundedFrame = tuple[int, Iterator[tuple[int, ...]]]
_BOUNDED_PROFILE_WORK_LIMIT = 1 << 20


class _RobustSpecializationUnavailable(ValueError):
    """Signal that a specialized robust solver cannot return an exact witness."""


class _BoundedRobustWorkLimit(ValueError):
    """The bounded profile search has spent its local work allowance."""


class _PrivateBudgetLowerBound:
    def __init__(self, costs: Sequence[Fraction], floors: Sequence[int], bits: int) -> None:
        self.scale = max(costs)
        roots_and_floors = []
        for cost, floor in zip(costs, floors, strict=True):
            relative = cost / self.scale
            numerator, denominator = isqrt(relative.numerator), isqrt(relative.denominator)
            if numerator**2 == relative.numerator and denominator**2 == relative.denominator:
                root = Fraction(numerator, denominator)
            else:
                root = Fraction(isqrt((relative.numerator << (2 * bits)) // relative.denominator), 1 << bits)
            if root:
                roots_and_floors.append((root, floor))
        self.active = sorted(roots_and_floors, key=lambda item: item[1] / item[0])
        self.roots = list(accumulate((root for root, _ in self.active), initial=Fraction(0)))
        self.floors = list(accumulate((floor for _, floor in self.active), initial=0))
        self.suffix_risks = list(
            reversed(list(accumulate((root**2 / floor for root, floor in reversed(self.active)), initial=Fraction(0))))
        )

    def extra(self, target: Fraction) -> Fraction:
        normalized = target / self.scale
        if normalized >= self.suffix_risks[0]:
            return Fraction(0)

        def next_inactive(index: int) -> bool:
            root, floor = self.active[index]
            return self.roots[index] * root <= (normalized - self.suffix_risks[index]) * floor

        end = bisect_left(range(1, len(self.active)), True, key=next_inactive) + 1
        return self.roots[end] ** 2 / (normalized - self.suffix_risks[end]) - self.floors[end]


def _bounded_profile_branch(
    counts: tuple[int, ...], profiles: Sequence[_SparseProfile], target: Fraction, remaining: int
) -> _SparseProfile | None:
    support: _SparseProfile = ()
    for profile in profiles:
        excess = sum(cost / counts[i] for i, cost in profile) - target
        if excess <= 0:
            continue
        gain = max(cost / (counts[i] * (counts[i] + 1)) for i, cost in profile)
        if ceil(excess / gain) > remaining:
            return None
        if not support or len(profile) < len(support):
            support = profile
    return support


def _bounded_profile_children(counts: tuple[int, ...], support: _SparseProfile) -> Iterator[tuple[int, ...]]:
    ordered = sorted(support, key=lambda item: -item[1] / (counts[item[0]] * (counts[item[0]] + 1)))
    for face, _ in ordered:
        yield (*counts[:face], counts[face] + 1, *counts[face + 1 :])


def _bounded_robust_counts_at_allowance(
    profiles: Sequence[_SparseProfile], floors: Sequence[int], target: Fraction, extra_rows: int, charge: Callable[[int], None]
) -> tuple[int, ...] | None:
    profile_work = sum(map(len, profiles))

    pending: list[_BoundedFrame] = [(0, iter((tuple(floors),)))]
    visited: set[tuple[int, ...]] = set()
    best = None
    while pending:
        used, children = pending[-1]
        counts = next(children, None) if used <= extra_rows else None
        if counts is None:
            pending.pop()
            continue
        fresh = counts not in visited
        charge(len(floors) + (profile_work if fresh else 0))
        if not fresh:
            continue
        visited.add(counts)
        support = _bounded_profile_branch(counts, profiles, target, extra_rows - used)
        if support is None:
            continue
        if not support:
            best, extra_rows = counts, used - 1
            continue
        pending.append((used + 1, _bounded_profile_children(counts, support)))
    return best


def _probe_two_robust_rows(
    profiles: Sequence[_SparseProfile],
    floors: Sequence[int],
    target: Fraction,
    work: int,
) -> tuple[tuple[int, ...] | None, int | None]:
    probe_limit = min(work, max(1 << 14, 8 * (len(floors) + sum(map(len, profiles)))))
    probe_work = probe_limit

    def spend(units: int) -> None:
        nonlocal probe_work
        probe_work -= units
        if probe_work < 0:
            raise _BoundedRobustWorkLimit

    try:
        counts = _bounded_robust_counts_at_allowance(profiles, floors, target, 2, spend)
    except _BoundedRobustWorkLimit:
        return None, None
    return counts, probe_limit - probe_work


def _try_shallow_robust_specialization(
    profiles: Sequence[_SparseProfile],
    floors: Sequence[int],
    target: Fraction,
    extra_rows: int,
    work: int | None,
    specialize: Callable[[], tuple[bool, Sequence[int] | None]],
) -> tuple[bool, Sequence[int] | None, int | None]:
    used = None
    if work is not None:
        counts, used = _probe_two_robust_rows(profiles, floors, target, work)
        if used is not None and (counts is not None or extra_rows == 2):
            return True, counts, used
    resolved, result = specialize()
    return resolved, result, used


def _minimum_bounded_robust_counts(
    profiles: Sequence[_SparseProfile],
    floors: Sequence[int],
    target: Fraction,
    extra_rows: int,
    *,
    specialize: Callable[[], tuple[bool, Sequence[int] | None]] | None = None,
    charge: Callable[[int], None] | None = None,
) -> Sequence[int] | None:
    """Search binding profiles within a nonnegative allowance above the floors."""
    work = _BOUNDED_PROFILE_WORK_LIMIT

    def default_charge(units: int) -> None:
        nonlocal work
        work -= units
        if work < 0:
            raise _BoundedRobustWorkLimit("The bounded robust target search exceeds its work limit.")

    spend = default_charge if charge is None else charge
    limit = min(1, extra_rows)
    exhaustion = None
    try:
        counts = _bounded_robust_counts_at_allowance(profiles, floors, target, limit, spend)
    except _BoundedRobustWorkLimit as error:
        counts, exhaustion = None, error
    if counts is not None or (exhaustion is None and limit == extra_rows):
        return counts
    if specialize is not None:
        resolved, result, used = _try_shallow_robust_specialization(
            profiles, floors, target, extra_rows, work if exhaustion is None else None, specialize
        )
        if resolved:
            return result
        work -= used or 0
        limit = 2 if used is not None else limit
    if exhaustion is not None:
        raise exhaustion

    while True:
        limit = min(2 * limit, extra_rows)
        counts = _bounded_robust_counts_at_allowance(profiles, floors, target, limit, spend)
        if counts is not None or limit == extra_rows:
            return counts


def _feasible_first_counts(
    budget: int,
    floors: tuple[int, int],
    profiles: Sequence[tuple[int, int, int]],
) -> tuple[int, int] | None:
    lower, upper = floors[0], budget - floors[1]
    for target, first, second in profiles:
        linear = second - first - target * budget
        discriminant = linear**2 - 4 * target * first * budget
        if discriminant < 0:
            return None
        radius = isqrt(discriminant)
        width = 2 * target
        lower = max(lower, -((linear + radius) // width))
        upper = min(upper, (radius - linear) // width)
        if lower > upper:
            return None
    return lower, upper


@overload
def _minimum_two_face_robust_counts(
    coefficients: Sequence[tuple[Fraction, Fraction]],
    floors: tuple[int, int],
    target: Fraction,
    *,
    maximum_total: None = None,
    charge: Callable[[int], None] | None = None,
) -> tuple[int, int]: ...


@overload
def _minimum_two_face_robust_counts(
    coefficients: Sequence[tuple[Fraction, Fraction]],
    floors: tuple[int, int],
    target: Fraction,
    *,
    maximum_total: int | None,
    charge: Callable[[int], None] | None = None,
) -> tuple[int, int] | None: ...


def _minimum_two_face_robust_counts(
    coefficients: Sequence[tuple[Fraction, Fraction]],
    floors: tuple[int, int],
    target: Fraction,
    *,
    maximum_total: int | None = None,
    charge: Callable[[int], None] | None = None,
) -> tuple[int, int] | None:
    """Return counts of smallest total meeting every rational risk constraint."""
    scaled = []
    for first, second in coefficients:
        values = (target, first, second)
        scale = lcm(*(int(value.denominator) for value in values))
        a, b, c = (int(value.numerator) * (scale // int(value.denominator)) for value in values)
        scaled.append((a, b, c))
    # Each risk contribution individually must meet the target.
    floors = (
        max(floors[0], max(-(-first // target) for target, first, _ in scaled)),
        max(floors[1], max(-(-second // target) for target, _, second in scaled)),
    )
    equal = max(-(-(first + second) // target) for target, first, second in scaled)
    lower, upper = sum(floors), sum(max(floor, equal) for floor in floors)
    spend = charge or (lambda _: None)

    def feasible(total: int) -> tuple[int, int] | None:
        spend(len(scaled))
        return _feasible_first_counts(total, floors, scaled)

    if maximum_total is not None and maximum_total < upper:
        upper = maximum_total
        if lower > upper or feasible(upper) is None:
            return None
    while lower < upper:
        middle = (lower + upper) // 2
        if feasible(middle) is None:
            lower = middle + 1
        else:
            upper = middle
    counts = feasible(lower)
    assert counts is not None
    return counts[0], lower - counts[0]
