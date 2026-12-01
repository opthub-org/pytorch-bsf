"""Exact finite allocation with arbitrary risk and minimum-count order."""

import sys
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction


@dataclass(frozen=True, slots=True)
class _AssignedFace:
    face: int
    count: int
    previous: "_AssignedFace | None"


_State = tuple[int, int, int]
_ARBITRARY_COUNT_WORK_LIMIT = 1 << 18


class _CountAllocationWorkLimit(ValueError):
    """The exact allocation exhausted its search budget."""


def _minimum_arbitrary_count_allocation(
    coefficients: Sequence[Fraction], minima: Sequence[int], budget: int, max_distinct_counts: int
) -> list[int] | None:
    """Return an exact optimum by storing counts that remain eligible for reuse."""
    size = len(minima)
    slack = budget - sum(minima)
    width = slack + 1
    # Charge the cost-table entries before allocation and scale transition
    # work by the size of the integers that represent reusable counts.
    work_left = _ARBITRARY_COUNT_WORK_LIMIT - size * width
    mask_words = 1 + slack // sys.int_info.bits_per_digit
    if work_left < 0:
        raise _CountAllocationWorkLimit("Exact finite count allocation exceeds the work limit.")

    order = sorted(range(size), key=minima.__getitem__)
    states: dict[_State, tuple[Fraction, _AssignedFace | None]] = {(0, 0, 0): (Fraction(0), None)}
    for i, face in enumerate(order):
        floor = minima[face]
        last = i + 1 == size
        shift = 0 if last else min(width, minima[order[i + 1]] - floor)
        transitions = len(states) if last else sum(width - used for used, _, _ in states)
        work_left -= transitions * mask_words
        if work_left < 0:
            raise _CountAllocationWorkLimit("Exact finite count allocation exceeds the work limit.")
        updates: dict[_State, tuple[Fraction, _AssignedFace | None]] = {}
        face_risk = [coefficients[face] / (floor + extra) for extra in range(width)]
        for (used, retired, mask), (risk, path) in states.items():
            remaining = slack - used
            choices = (remaining,) if last else range(remaining + 1)
            for extra in choices:
                with_face = mask | (1 << extra)
                active = with_face.bit_count()
                if retired + active > max_distinct_counts:
                    continue
                kept = with_face >> shift
                key = used + extra, retired + active - kept.bit_count(), kept
                candidate = risk + face_risk[extra]
                best = updates.get(key)
                if best is None or candidate < best[0]:
                    updates[key] = candidate, _AssignedFace(face, floor + extra, path)
        if not updates:
            return None
        states = updates

    _, path = min(states.values(), key=lambda entry: entry[0])
    counts = [0] * size
    while path is not None:
        counts[path.face] = path.count
        path = path.previous
    return counts
