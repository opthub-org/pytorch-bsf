"""A minimum-cut reference for robust bipartite edge-profile counts."""

from bisect import bisect_left
from collections import deque
from collections.abc import Callable, Iterable, Iterator, Sequence
from fractions import Fraction
from itertools import accumulate
from math import ceil

from torch_bsf._robust_risk_budget import _RobustSpecializationUnavailable

_CUT_ARC_LIMIT = 1 << 17
_CUT_SEARCH_LIMIT = 1 << 23


class _ThresholdCutArcLimit(_RobustSpecializationUnavailable):
    """Signal that the planned cut exceeds the arc cap before any work is charged."""


class _ProportionalCutWork:
    def __init__(self, remaining: int) -> None:
        self.remaining = remaining
        self.reconstruction_fixed_work = 0
        self.reconstruction_row_allowance = 0
        self.reconstruction_bulk_work: int | None = None
        self.rounding_work = 0
        self.round_separately = False

    @property
    def reconstruction_work(self) -> int:
        linear = self.reconstruction_fixed_work + 3 * self.reconstruction_row_allowance
        return linear if self.reconstruction_bulk_work is None else min(linear, self.reconstruction_bulk_work)

    def __call__(self, units: int) -> None:
        self.remaining -= units
        if self.remaining < 0:
            raise _RobustSpecializationUnavailable("The proportional block cut exceeds its work limit.")


class _Cut:
    def __init__(self, nodes: int, charge: Callable[[int], None]) -> None:
        self.residual: list[dict[int, int]] = [{} for _ in range(nodes)]
        self.remaining_work = _CUT_SEARCH_LIMIT
        self.charge = charge

    def add(self, first: int, second: int, value: int) -> None:
        if first != second:
            self.residual[first][second] = self.residual[first].get(second, 0) + value
            self.residual[second].setdefault(first, 0)

    def source_side(self) -> set[int]:
        while True:
            parent: dict[int, int] = {0: -1}
            queue = deque([0])
            while queue and 1 not in parent:
                first = queue.popleft()
                units = len(self.residual[first])
                self.remaining_work -= units
                if self.remaining_work < 0:
                    raise _RobustSpecializationUnavailable("The exact robust target cut exceeds the work limit.")
                self.charge(units)
                for second, capacity in self.residual[first].items():
                    if capacity and second not in parent:
                        parent[second] = first
                        queue.append(second)
            if 1 not in parent:
                return set(parent)
            path = []
            vertex = 1
            while vertex:
                first = parent[vertex]
                path.append((first, vertex))
                vertex = first
            amount = min(self.residual[u][v] for u, v in path)
            for u, v in path:
                self.residual[u][v] -= amount
                self.residual[v][u] += amount


_Link = tuple[int, Fraction, Fraction]


def _required_count(count: int, first: Fraction, second: Fraction, target: Fraction) -> int:
    return ceil(second / (target - first / count))


def _label_interval(
    profiles: Sequence[Sequence[_Link]], minima: Sequence[int], target: Fraction
) -> tuple[list[int], list[int]]:
    floors = [
        max(minimum, max((1 + first // target for _, first, _ in links), default=1))
        for minimum, links in zip(minima, profiles, strict=True)
    ]
    uniform = [
        max(floor, max((ceil((first + second) / target) for _, first, second in links), default=1))
        for floor, links in zip(floors, profiles, strict=True)
    ]
    slack = sum(uniform) - sum(floors)
    caps = [
        min(
            floor + slack,
            max(floor, max((_required_count(floors[u], second, first, target) for u, first, second in links), default=1)),
        )
        for floor, links in zip(floors, profiles, strict=True)
    ]
    return floors, caps


class _NonBipartiteSupport(ValueError):
    """The evaluation profiles contain an odd cycle."""


def _left_vertices(neighbors: Sequence[Sequence[int]]) -> list[int]:
    sides = [0] * len(neighbors)
    for seed in range(len(neighbors)):
        if sides[seed]:
            continue
        sides[seed] = 1
        queue = deque([seed])
        while queue:
            vertex = queue.popleft()
            for other in neighbors[vertex]:
                if sides[other] == sides[vertex]:
                    raise _NonBipartiteSupport
                if not sides[other]:
                    sides[other] = -sides[vertex]
                    queue.append(other)
    return [vertex for vertex, side in enumerate(sides) if side == 1]


def _plateau_starts(
    low: int, high: int, other_low: int, other_high: int, first: Fraction, second: Fraction, target: Fraction
) -> Iterator[int]:
    count = low
    while count < high:
        required = min(other_high + 1, _required_count(count, first, second, target))
        if required <= other_low:
            return
        residual = target - second / (required - 1)
        if residual <= 0:
            return
        count = max(count + 1, ceil(first / residual))
        if count <= high:
            yield count


def _count_labels(
    profiles: Sequence[Sequence[_Link]],
    floors: Sequence[int],
    caps: Sequence[int],
    target: Fraction,
    charge: Callable[[int], None],
) -> list[list[int]]:
    labels = []
    work = _CUT_ARC_LIMIT
    for u, links in enumerate(profiles):
        breaks = {floors[u]}
        for v, first, second in links:
            for count in _plateau_starts(floors[u], caps[u], floors[v], caps[v], first, second, target):
                work -= 1
                if work < 0:
                    raise _RobustSpecializationUnavailable("The exact robust target cut exceeds the label limit.")
                charge(1)
                breaks.add(count)
        labels.append(sorted(breaks))
    return labels


def _add_threshold_chains(
    network: _Cut, labels: Sequence[Sequence[int]], offsets: Sequence[int], left: set[int], barrier: int
) -> None:
    for v, (counts, start) in enumerate(zip(labels, offsets, strict=True)):
        for i, count in enumerate(counts[1:]):
            node = start + i
            cost = count - counts[i]
            if v in left:
                network.add(node, 1, cost)
                if i:
                    network.add(node, node - 1, barrier)
            else:
                network.add(0, node, cost)
                if i:
                    network.add(node - 1, node, barrier)


def _minimum_bipartite_edge_target_counts(
    neighbors: Sequence[Sequence[int]],
    left: set[int],
    target: Fraction,
    *,
    charge: Callable[[int], None] | None = None,
) -> tuple[int, ...]:
    """Return minimum-total feasible unit-floor counts for equal-edge profiles."""
    half = Fraction(1, 2)
    profiles = [[(u, half, half) for u in group] for group in neighbors]
    return _minimum_weighted_cut_counts(profiles, [1] * len(neighbors), target, left, charge=charge)


def _minimum_weighted_cut_counts(
    profiles: Sequence[Sequence[_Link]],
    minima: Sequence[int],
    target: Fraction,
    left: set[int],
    *,
    charge: Callable[[int], None] | None = None,
) -> tuple[int, ...]:
    spend = charge or (lambda _: None)
    floors, caps = _label_interval(profiles, minima, target)
    labels = _count_labels(profiles, floors, caps, target, spend)

    def required(_u: int, _v: int, first: Fraction, second: Fraction, count: int) -> int:
        return _required_count(count, first, second, target)

    return _minimum_threshold_cut_counts(profiles, labels, left, required, spend)


def _block_count_labels(
    links: Sequence[Sequence[_Link]],
    floors: Sequence[int],
    caps: Sequence[int],
    required: Callable[[int, int, Fraction, Fraction, int], int],
) -> list[list[int]]:
    labels = []
    for i, row in enumerate(links):
        breaks = {floors[i]}
        for j, first, second in row:
            total = floors[i]
            while total < caps[i]:
                need = required(i, j, first, second, total)
                if need == floors[j]:
                    break
                total = required(j, i, second, first, need - 1)
                if total <= caps[i]:
                    breaks.add(total)
        labels.append(sorted(breaks))
    return labels


def _minimum_threshold_cut_counts(
    profiles: Sequence[Sequence[_Link]],
    labels: Sequence[Sequence[int]],
    left: set[int],
    required: Callable[[int, int, Fraction, Fraction, int], int],
    spend: Callable[[int], None],
) -> tuple[int, ...]:
    requirements = (
        (u, i, v, required(u, v, first, second, count))
        for u in sorted(left)
        for v, first, second in profiles[u]
        for i, count in enumerate(labels[u])
    )
    implications = sum(len(labels[v]) * len(profiles[v]) for v in left)
    return _minimum_threshold_cut_from_arcs(labels, left, requirements, implications, spend)


def _minimum_proportional_threshold_cut(
    links: Sequence[Sequence[_Link]],
    floors: Sequence[int],
    caps: Sequence[int],
    left: set[int],
    score: Callable[[int, int], Fraction],
    required: Callable[[int, int, Fraction, Fraction, int], int],
    target: Fraction,
    work: _ProportionalCutWork,
) -> tuple[int, ...]:
    remaining = work.remaining
    allowance = min(remaining, _CUT_ARC_LIMIT)
    work.remaining = allowance
    result = None
    try:
        result = _minimum_asymmetric_block_cut(links, floors, caps, left, score, required, target, work)
    except _RobustSpecializationUnavailable:
        pass
    finally:
        used = allowance - work.remaining if result is not None else 0
        work.remaining = remaining - used
    if result is not None:
        return result
    labels = _block_count_labels(links, floors, caps, required)
    return _minimum_threshold_cut_counts(links, labels, left, required, work)


def _one_row_alternatives(
    links: Sequence[Sequence[_Link]],
    floors: Sequence[int],
    left: set[int],
    score: Callable[[int, int], Fraction],
    target: Fraction,
    spend: Callable[[int], None],
) -> list[tuple[int, int, Fraction, Fraction, bool, bool]] | None:
    choices = []
    for i in sorted(left):
        for j, a, b in links[i]:
            spend(1)
            first, second = a * score(i, floors[i]), b * score(j, floors[j])
            if first + second <= target:
                continue
            first_one = a * score(i, floors[i] + 1) + second <= target
            second_one = first + b * score(j, floors[j] + 1) <= target
            if not (first_one or second_one):
                return None
            choices.append((i, j, a, b, first_one, second_one))
    return choices


def _minimum_asymmetric_block_cut(
    links: Sequence[Sequence[_Link]],
    floors: Sequence[int],
    caps: Sequence[int],
    left: set[int],
    score: Callable[[int, int], Fraction],
    required: Callable[[int, int, Fraction, Fraction, int], int],
    target: Fraction,
    spend: Callable[[int], None],
) -> tuple[int, ...] | None:
    choices = _one_row_alternatives(links, floors, left, score, target, spend)
    if choices is None:
        return None
    levels = [{floor} for floor in floors]
    alternatives = []
    for i, j, a, b, first_one, second_one in choices:
        first_level = floors[i] + 1 if first_one else required(j, i, b, a, floors[j])
        second_level = floors[j] + 1 if second_one else required(i, j, a, b, floors[i])
        if first_level <= caps[i]:
            levels[i].add(first_level)
        if second_level <= caps[j]:
            levels[j].add(second_level)
        alternatives.append((i, first_level, j, second_level))
    labels = [sorted(values) for values in levels]
    requirements = (
        (i, bisect_left(labels[i], first_level) - 1, j, second_level) for i, first_level, j, second_level in alternatives
    )
    return _minimum_threshold_cut_from_arcs(labels, left, requirements, len(alternatives), spend)


def _threshold_cut_arc_allowance(thresholds: int, implications: int) -> int | None:
    arcs = 2 * thresholds + implications
    return arcs if arcs <= _CUT_ARC_LIMIT else None


def _unit_threshold_cut_work_upper_bound(source_degree: int, arcs: int) -> int | None:
    # The unit source arcs bound the number of augmentations. Every BFS
    # scans at most two residual entries per arc, including its last search.
    search = (source_degree + 1) * 2 * arcs
    return arcs + search if search <= _CUT_SEARCH_LIMIT else None


def _minimum_threshold_cut_from_arcs(
    labels: Sequence[Sequence[int]],
    left: set[int],
    requirements: Iterable[tuple[int, int, int, int]],
    implications: int,
    spend: Callable[[int], None],
) -> tuple[int, ...]:
    offsets = list(accumulate((len(counts) - 1 for counts in labels), initial=2))
    arcs = _threshold_cut_arc_allowance(offsets[-1] - 2, implications)
    if arcs is None:
        raise _ThresholdCutArcLimit("The exact robust target cut exceeds the label limit.")
    spend(arcs)
    network = _Cut(offsets[-1], spend)
    barrier = 1 + sum(counts[-1] - counts[0] for counts in labels)
    _add_threshold_chains(network, labels, offsets[:-1], left, barrier)

    for u, i, v, required in requirements:
        needed = bisect_left(labels[v], required)
        if not needed:
            continue
        consequence = offsets[u] + i if i < len(labels[u]) - 1 else 1
        premise = offsets[v] + needed - 1 if needed < len(labels[v]) else 0
        network.add(premise, consequence, barrier)
    side = network.source_side()
    return tuple(
        counts[sum((node in side) == (v in left) for node in range(offsets[v], offsets[v + 1]))]
        for v, counts in enumerate(labels)
    )


def _minimum_weighted_bipartite_target_counts(
    supports: Sequence[Sequence[tuple[int, Fraction]]],
    floors: Sequence[int],
    target: Fraction,
    *,
    charge: Callable[[int], None] | None = None,
) -> tuple[int, ...]:
    """Return exact minimum-total counts for weighted profiles on at most two faces."""
    profiles: list[list[_Link]] = [[] for _ in floors]
    minima = list(floors)
    for support in supports:
        if len(support) == 1:
            vertex, cost = support[0]
            minima[vertex] = max(minima[vertex], ceil(cost / target))
        elif len(support) == 2:
            (u, first), (v, second) = support
            profiles[u].append((v, first, second))
            profiles[v].append((u, second, first))
    neighbors = [[other for other, _, _ in links] for links in profiles]
    left = set(_left_vertices(neighbors))
    return _minimum_weighted_cut_counts(profiles, minima, target, left, charge=charge)
