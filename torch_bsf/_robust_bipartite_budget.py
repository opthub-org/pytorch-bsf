"""Minimum vertex-cover witnesses for bipartite robust evaluation profiles."""

from collections import deque
from collections.abc import Callable, Collection, Iterable, Iterator, Sequence
from fractions import Fraction
from functools import partial
from heapq import heapify, heappop, heappush
from itertools import combinations
from math import ceil, gcd, isqrt
from typing import NamedTuple

from torch_bsf._robust_cover import (
    _COVER_WORK_LIMIT,
    _adjacency,
    _adjacency_edge_components,
    _edge_components,
    _minimum_bounded_evaluation_counts,
    _minimum_connected_evaluation_counts,
)
from torch_bsf._robust_cut_budget import (
    _left_vertices,
    _minimum_bipartite_edge_target_counts,
    _minimum_threshold_cut_from_arcs,
    _minimum_weighted_bipartite_target_counts,
    _NonBipartiteSupport,
    _ProportionalCutWork,
    _threshold_cut_arc_allowance,
    _ThresholdCutArcLimit,
    _unit_threshold_cut_work_upper_bound,
)
from torch_bsf._robust_interval_cover import _one_row_hits
from torch_bsf._robust_odd_path_cover import _plan_odd_path_cover
from torch_bsf._robust_risk_budget import _RobustSpecializationUnavailable, _SparseProfile
from torch_bsf._robust_two_terminal_cover import (
    _CliqueBoundaryPlan,
    _equality_terminal_neighbors,
    _EqualityTerminalPlan,
    _HubTerminalPlan,
    _plan_gray_boundary_cover,
    _plan_two_terminal_cover,
    _SmallBoundaryPlan,
    _solve_clique_boundary_cover,
    _solve_gray_boundary_cover,
    _solve_small_boundary_cover,
)


def _alternating_layers(
    roots: Sequence[int], neighbors: Sequence[Sequence[int]], mate: Sequence[int], charge: Callable[[int], None]
) -> tuple[list[int], int | None, set[int]]:
    distance = [-1] * len(neighbors)
    for vertex in roots:
        distance[vertex] = 0
    reached_right: set[int] = set()
    queue = deque(roots)
    terminal = None
    while queue:
        vertex = queue.popleft()
        depth = distance[vertex]
        if terminal is not None and depth > terminal:
            break
        charge(len(neighbors[vertex]))
        for other in neighbors[vertex]:
            if other == mate[vertex]:
                continue
            reached_right.add(other)
            linked = mate[other]
            if linked < 0:
                terminal = depth
            elif terminal is None and distance[linked] < 0:
                distance[linked] = depth + 1
                queue.append(linked)
    return distance, terminal, reached_right


def _augment_layer(
    root: int,
    terminal: int,
    distance: list[int],
    remaining: Sequence[Iterator[int]],
    mate: list[int],
    charge: Callable[[int], None],
) -> None:
    left_path = [root]
    right_path: list[int] = []
    while left_path:
        vertex = left_path[-1]
        depth = distance[vertex]
        for other in remaining[vertex]:
            charge(1)
            linked = mate[other]
            if linked < 0 and depth == terminal:
                right_path.append(other)
                for u, v in zip(left_path, right_path, strict=True):
                    mate[u], mate[v] = v, u
                    distance[u] = -1
                return
            if depth < terminal and linked >= 0 and distance[linked] == depth + 1:
                left_path.append(linked)
                right_path.append(other)
                break
        else:
            distance[vertex] = -1
            left_path.pop()
            if right_path:
                right_path.pop()


def _matching_cover(
    left: Sequence[int], neighbors: Sequence[Sequence[int]], mate: list[int], charge: Callable[[int], None] | None = None
) -> set[int]:
    """Augment vertex-disjoint shortest paths in batches, then extract a cover."""
    spend = charge or (lambda _: None)
    while True:
        spend(len(left) + len(neighbors))
        roots = [vertex for vertex in left if mate[vertex] < 0]
        distance, terminal, reached_right = _alternating_layers(roots, neighbors, mate, spend)
        if terminal is None:
            spend(len(left))
            return {vertex for vertex in left if distance[vertex] < 0} | reached_right
        spend(len(neighbors))
        remaining = [iter(adjacent) for adjacent in neighbors]
        for vertex in roots:
            _augment_layer(vertex, terminal, distance, remaining, mate, spend)


def _minimum_two_row_block_cover(
    links: Sequence[Sequence[tuple[int, Fraction, Fraction]]],
    floors: Sequence[int],
    score: Callable[[int, int], Fraction],
    target: Fraction,
    spend: Callable[[int], None],
) -> tuple[int, ...] | None:
    size = len(floors)
    neighbors: list[set[int]] = [set() for _ in range(2 * size)]
    for i, charts in enumerate(links):
        for j, a, b in charts:
            if j <= i:
                continue
            spend(1)
            first, second = a * score(i, floors[i]), b * score(j, floors[j])
            if first + second <= target:
                continue
            if a * score(i, floors[i] + 1) + second <= target or first + b * score(j, floors[j] + 1) <= target:
                return None
            if a * score(i, floors[i] + 2) + second > target or first + b * score(j, floors[j] + 2) > target:
                return None
            neighbors[i].add(size + j)
            neighbors[j].add(size + i)
            neighbors[size + i].add(j)
            neighbors[size + j].add(i)
    cover = _matching_cover(range(size), [sorted(row) for row in neighbors], [-1] * (2 * size), spend)
    return tuple(floor + (i in cover) + (size + i in cover) for i, floor in enumerate(floors))


class _PairDemandExceedsAllowance(ValueError):
    """An exact pair demand exceeds the rows available above the floors."""


_PAIR_ROW_DEMAND_LABEL_LIMIT = 16


def _pair_row_sum_demand(
    risk: Callable[[int, int], Fraction], target: Fraction, maximum: int = _PAIR_ROW_DEMAND_LABEL_LIMIT
) -> int | None:
    def endpoints_pass(total: int) -> bool:
        return risk(total, 0) <= target and risk(0, total) <= target

    upper = min(maximum, _PAIR_ROW_DEMAND_LABEL_LIMIT)
    if upper < 2:
        return None
    lower = 2
    while not endpoints_pass(upper):
        if upper == maximum:
            return None
        lower, upper = upper + 1, min(maximum, 2 * upper)
    while lower < upper:
        middle = (lower + upper) // 2
        if endpoints_pass(middle):
            upper = middle
        else:
            lower = middle + 1

    # At the first total whose endpoints pass, only the preceding
    # total can contradict a pure row-sum constraint.
    return lower if _minimum_pair_risk_at(risk, lower - 1) > target else None


def _minimum_pair_risk_at(risk: Callable[[int, int], Fraction], total: int) -> Fraction:
    left, right = 0, total
    while left < right:
        middle = (left + right) // 2
        if risk(middle, total - middle) <= risk(middle + 1, total - middle - 1):
            right = middle
        else:
            left = middle + 1
    return risk(left, total - left)


def _pair_charts_exceed_allowance(
    links: Sequence[Sequence[tuple[int, Fraction, Fraction]]],
    floors: Sequence[int],
    score: Callable[[int, int], Fraction],
    target: Fraction,
    allowance: int,
    spend: Callable[[int], None],
) -> bool:
    def minimum(i: int, j: int, a: Fraction, b: Fraction) -> Fraction:
        def risk(x: int, y: int) -> Fraction:
            spend(1)
            return a * score(i, floors[i] + x) + b * score(j, floors[j] + y)

        return _minimum_pair_risk_at(risk, allowance)

    return any(minimum(i, j, a, b) > target for i, charts in enumerate(links) for j, a, b in charts if j > i)


def _chart_pair_row_demand(
    i: int,
    link: tuple[int, Fraction, Fraction],
    floors: Sequence[int],
    score: Callable[[int, int], Fraction],
    target: Fraction,
    spend: Callable[[int], None],
    *,
    maximum: int = _PAIR_ROW_DEMAND_LABEL_LIMIT,
) -> int | None:
    j, a, b = link
    first, second = a * score(i, floors[i]), b * score(j, floors[j])
    if first + second <= target:
        return 0
    after_i, after_j = a * score(i, floors[i] + 1), b * score(j, floors[j] + 1)
    left, right = after_i + second <= target, first + after_j <= target
    if left or right:
        return 1 if left and right else None
    if (
        after_i + after_j <= target
        and a * score(i, floors[i] + 2) + second <= target
        and first + b * score(j, floors[j] + 2) <= target
    ):
        return 2

    def risk(x: int, y: int) -> Fraction:
        spend(1)
        return a * score(i, floors[i] + x) + b * score(j, floors[j] + y)

    return _pair_row_sum_demand(risk, target, maximum)


def _minimum_mixed_row_block_cover(
    links: Sequence[Sequence[tuple[int, Fraction, Fraction]]],
    floors: Sequence[int],
    score: Callable[[int, int], Fraction],
    target: Fraction,
    spend: Callable[[int], None],
    *,
    maximum: int = _PAIR_ROW_DEMAND_LABEL_LIMIT,
) -> tuple[int, ...] | None:
    # Keep the small-demand certificate available when its proven
    # minimum already exceeds the caller's allowance.
    allowance = maximum
    maximum = max(allowance, _PAIR_ROW_DEMAND_LABEL_LIMIT)
    demands: dict[tuple[int, int], int] = {}
    for i, charts in enumerate(links):
        for j, a, b in charts:
            if j <= i:
                continue
            spend(1)
            demand = _chart_pair_row_demand(i, (j, a, b), floors, score, target, spend, maximum=maximum)
            if demand is None:
                return None
            if demand > allowance:
                raise _PairDemandExceedsAllowance
            if demand:
                demands[i, j] = max(demand, demands.get((i, j), 0))
    if not demands:
        return tuple(floors)

    return _minimum_detected_row_block_cover(demands, floors, spend)


_DemandComponents = tuple[tuple[tuple[int, int], ...], ...]


class _CactusTopology(NamedTuple):
    # The wrapper distinguishes a checked noncactus from an unchecked graph.
    blocks: list[tuple[int, ...]] | None


class _PendantFallbackAdjacency(NamedTuple):
    neighbors: dict[int, set[int]]
    preview_work: int
    leafless: bool = False


def _minimum_detected_row_block_cover(
    demands: dict[tuple[int, int], int], floors: Sequence[int], spend: Callable[[int], None]
) -> tuple[int, ...] | None:
    size = len(floors)
    # Shared preparation includes the pendant eligibility and cut topology scans.
    spend(4 * size + 6 * len(demands))
    if not demands:
        return tuple(floors)
    if isinstance(spend, _ProportionalCutWork) and spend.reconstruction_row_allowance:
        incident = [0] * size
        for (i, j), demand in demands.items():
            incident[i] = max(incident[i], demand)
            incident[j] = max(incident[j], demand)
        # Giving each endpoint half its largest incident demand, rounded
        # up, satisfies every residual edge. The integer optimum uses no
        # more rows than this witness or the caller's cap if feasible.
        upper = sum((demand + 1) // 2 for demand in incident)
        spend.reconstruction_row_allowance = min(spend.reconstruction_row_allowance, upper)
    scale = gcd(*demands.values())
    largest = max(demands.values())
    cut_labels_fit = largest <= _PAIR_ROW_DEMAND_LABEL_LIMIT * scale
    deferred: list[_PendantFallbackAdjacency] | None = [] if cut_labels_fit else None
    component_cache: list[_DemandComponents] = []
    cactus_cache: list[_CactusTopology] = []
    if (
        isinstance(spend, _ProportionalCutWork)
        and (
            integer := _try_row_demand_certificate(
                demands, floors, scale, largest, spend, deferred, component_cache, cactus_cache
            )
        )
        is not None
    ):
        return integer
    components = component_cache[0] if component_cache else None
    cactus = cactus_cache[0] if cactus_cache else None
    if isinstance(spend, _ProportionalCutWork) and scale % 2:
        # Leave room for a first matching phase over all potential tight
        # edges. The exact tight graph and its further search costs depend on
        # the witness. Even-scaled doubled labels need no rounding.
        spend.rounding_work = _doubled_row_cover_rounding_work(size, len(demands))
    fold_graph = _odd_path_fallback_adjacency(size, len(demands), scale, components, deferred)
    increments_twice = None
    if cut_labels_fit:
        # At unit scale, preserve the existing mapping without copying
        # its entries. The doubled planners treat these demands as read-only.
        reduced = demands if scale == 1 else {edge: demand // scale for edge, demand in demands.items()}
        doubled = _try_global_doubled_cut_row_cover(
            size,
            reduced,
            spend,
            integer_variants=scale == 1,
            pendant_graph=deferred[0] if deferred else fold_graph,
            components=components,
            cactus=cactus,
        )
        if doubled is not None:
            increments_twice = [scale * value for value in doubled]
    if increments_twice is None:
        spend(_doubled_row_cover_preparation(size, len(demands)))
        folded = _try_odd_path_row_cover(size, demands, spend, fold_graph)
        if folded is not None:
            return tuple(floor + increase for floor, increase in zip(floors, folded, strict=True))
        increments_twice = _weighted_doubled_row_cover(
            size,
            demands,
            spend,
            label_limit=_PAIR_ROW_DEMAND_LABEL_LIMIT,
            components=components,
            cactus=cactus,
            prepared=True,
            ordered_neighbors=fold_graph.neighbors if fold_graph is not None else None,
        )
    return _round_doubled_row_cover(floors, demands, spend, increments_twice)


def _round_doubled_row_cover(
    floors: Sequence[int], demands: dict[tuple[int, int], int], spend: Callable[[int], None], increments_twice: Sequence[int]
) -> tuple[int, ...]:
    rounded = [increment // 2 for increment in increments_twice]
    tight = [(i, j) for (i, j), demand in demands.items() if rounded[i] + rounded[j] < demand]
    if not tight:
        return tuple(floor + increase for floor, increase in zip(floors, rounded, strict=True))

    # Integer component plans have no deficits. On the other components,
    # complementary slackness saturates each fractional vertex via tight
    # edges. Integer demands make both endpoints of each such edge fractional.
    cover = _minimum_tight_edge_cover(len(floors), tight, spend, fractional_perfect=True)
    return tuple(floor + increase + offset - 1 for floor, increase, offset in zip(floors, rounded, cover, strict=True))


def _odd_path_fallback_adjacency(
    width: int,
    edges: int,
    scale: int,
    components: _DemandComponents | None,
    deferred: Sequence[_PendantFallbackAdjacency] | None,
) -> _PendantFallbackAdjacency | None:
    # A cubic core with R ports and one ordinary edge has 4R vertices and
    # 9R/2 + 1 edges after its cubic edges are replaced by three-edge paths.
    if scale != 1 or 8 * edges != 9 * width + 8 or components is None or len(components) != 1 or deferred is None or deferred:
        return None
    # Use the same component edge order as both original fallback planners.
    return _PendantFallbackAdjacency(_adjacency(components[0]), 0)


def _try_odd_path_row_cover(
    size: int,
    demands: dict[tuple[int, int], int],
    spend: Callable[[int], None],
    graph: _PendantFallbackAdjacency | None,
) -> list[int] | None:
    if graph is None or not isinstance(spend, _ProportionalCutWork):
        return None
    edges = len(demands)
    legacy_work = spend.remaining + _doubled_row_cover_preparation(size, edges)
    active = len(graph.neighbors)
    if edges - active + 2 <= 4 or _doubled_assignment_work(active) <= legacy_work:
        return None
    # Weighted preparation has already been paid. Reusing its ordered
    # neighborhoods saves two endpoint-insertion builds and a unit-GCD scan
    # even if the new plan declines.
    credit = 5 * edges
    trial = _ProportionalCutWork(credit)
    try:
        plan = _plan_odd_path_cover(graph.neighbors, demands, trial)
    except _RobustSpecializationUnavailable:
        return None
    if plan is None:
        return None
    # A simple cubic quotient cannot be a cactus. Subdivision preserves
    # this obstruction. Its many ports exclude a theta, and the preceding
    # degree/excess check excludes a single-root forest. The global route
    # already declined. The middle edges are disjoint and give a lower
    # bound on the remaining doubled cut's flow.
    if _doubled_cut_minimum_work(plan.source_degree, plan.minimum_flow, 0) <= legacy_work:
        return None
    prices = plan.shore_prices
    quote = _pendant_threshold_cut_work(len(plan.colors), len(plan.demands), sum(prices), plan.implications, min(prices))
    setup = credit - trial.remaining + 16 * size + 20 * edges
    if quote is None or setup + sum(quote) > spend.remaining - spend.reconstruction_work:
        return None
    spend(setup)
    core = list(plan.colors)
    indices = {port: i for i, port in enumerate(core)}
    source_side = int(prices[1] < prices[0])
    source_vertices = {indices[port] for port in core if plan.colors[port] == source_side}
    weighted = [(indices[i], indices[j], amount) for i, j, amount in plan.demands]
    counts, used = _solve_pendant_threshold_cut(
        [plan.maxima.get(port, 0) for port in core], weighted, source_vertices, plan.implications, quote
    )
    spend(used)
    increments = [0] * size
    for port, count in zip(core, counts, strict=True):
        increments[port] = plan.floors[port] + count
    for first, near, far, second, a, middle, c in plan.paths.values():
        increments[near] = max(0, a - increments[first])
        increments[far] = max(0, middle - increments[near], c - increments[second])
    return increments


def _try_row_demand_certificate(
    demands: dict[tuple[int, int], int],
    floors: Sequence[int],
    scale: int,
    largest: int,
    spend: _ProportionalCutWork,
    deferred: list[_PendantFallbackAdjacency] | None,
    component_cache: list[_DemandComponents],
    cactus_cache: list[_CactusTopology],
) -> tuple[int, ...] | None:
    if scale != largest:
        if deferred is None:
            return None
        size, edges = len(floors), len(demands)
        fallback = _doubled_row_cover_preparation(size, edges)
        assignment_allowance = spend.remaining - spend.reconstruction_work - fallback
        if scale % 2:
            rounding = _doubled_row_cover_rounding_work(size, edges)
            fallback += rounding
            # The weighted route can still choose assignment after its
            # rounding-reserved trial plans prove unaffordable.
            assignment_allowance -= rounding
        return _try_pendant_pair_row_demand_cover(
            demands,
            floors,
            spend,
            fallback_work=fallback,
            deferred=deferred,
            assignment_allowance=assignment_allowance,
            component_cache=component_cache,
            cactus_cache=cactus_cache,
            original_scale=scale,
        )
    if scale % 2:
        return _try_uniform_odd_row_demand_cover(demands, floors, scale, spend)
    return None


class _PendantDemandPair(NamedTuple):
    root: int
    first: int
    second: int
    first_demand: int
    second_demand: int
    pair_demand: int


def _pendant_demand_pair(
    first: int, row: set[int], neighbors: dict[int, set[int]], demands: dict[tuple[int, int], int]
) -> _PendantDemandPair | None:
    second, root = row
    if len(neighbors[second]) != 2:
        second, root = root, second
    # The two private vertices have no other edges. A higher-degree
    # root cannot also be a private vertex, and ordering counts each pair once.
    if first < second and len(neighbors[second]) == 2 and len(neighbors[root]) > 2 and root in neighbors[second]:
        return _PendantDemandPair(
            root,
            first,
            second,
            demands[min(first, root), max(first, root)],
            demands[min(second, root), max(second, root)],
            demands[first, second],
        )
    return None


def _eligible_pendant_pairs(
    neighbors: dict[int, set[int]], demands: dict[tuple[int, int], int]
) -> list[_PendantDemandPair] | None:
    pairs: list[_PendantDemandPair] = []
    distinct_roots = False
    for first, row in neighbors.items():
        degree = len(row)
        if degree == 1:
            return None
        if degree != 2:
            continue
        pair = _pendant_demand_pair(first, row, neighbors, demands)
        if pair is not None:
            distinct_roots |= bool(pairs) and pair.root != pairs[0].root
            pairs.append(pair)
    return pairs if distinct_roots else None


def _pendant_pair_shifts(pairs: Sequence[_PendantDemandPair]) -> tuple[dict[int, int], set[int], bool]:
    shifts: dict[int, int] = {}
    private: set[int] = set()
    blocks_maximum_matching = False
    for root, first, second, a, b, demand in pairs:
        private.update((first, second))
        # A pair edge below either incident maximum is not tight in the
        # legacy maximum-label witness. If both leaves exceed that edge,
        # they can only use the common root; otherwise the weaker leaf
        # has no tight edge, since the root has the higher maximum.
        blocks_maximum_matching |= demand < max(a, b)
        # Below this floor, a unit on the root saves at least a unit on the
        # private pair. Other attached pairs can only become cheaper.
        shifts[root] = max(shifts.get(root, 0), a - demand, b - demand, (a + b - demand + 1) // 2)
    return shifts, private, blocks_maximum_matching


def _pendant_positive_residuals(
    demands: dict[tuple[int, int], int], increments: Sequence[int], private: set[int]
) -> tuple[list[tuple[int, int]], int, bool]:
    residual_edges = []
    maximum_demand = 0
    mixed = False
    for (i, j), demand in demands.items():
        if i in private or j in private:
            continue
        residual = demand - increments[i] - increments[j]
        if residual <= 0:
            continue
        if residual != maximum_demand:
            mixed = mixed or maximum_demand > 0
            maximum_demand = max(maximum_demand, residual)
        residual_edges.append((i, j))
    return residual_edges, maximum_demand, mixed


def _pendant_pair_topology(
    demands: dict[tuple[int, int], int],
    *,
    assignment_allowance: int,
    component_cache: list[_DemandComponents],
    cactus_cache: list[_CactusTopology],
    cactus_allowance: int,
) -> tuple[dict[int, set[int]], list[_PendantDemandPair]] | None:
    neighbors = _adjacency(demands)
    # Keep the legacy component order from this adjacency even when the
    # pendant shape is rejected. Fallback planning can skip a graph rebuild.
    components = tuple(_adjacency_edge_components(neighbors, order_edges=False))
    component_cache.append(components)
    if len(components) != 1:
        return None
    if _doubled_assignment_work(len(neighbors)) <= assignment_allowance:
        # Leave the legacy route its full budget for an affordable assignment.
        # A rejected probe could otherwise force a more expensive cut.
        return None
    if len(demands) <= len(neighbors):
        return None
    # A single eligibility pass fits the saved edge-key copy on an early veto.
    pairs = _eligible_pendant_pairs(neighbors, demands)
    if pairs is None:
        return None
    width, edges = len(neighbors), len(demands)
    if _doubled_cactus_plan_work(width, edges, cactus_allowance) is not None:
        # Use the legacy root and canonical cycle orientation. Traversal can
        # reorder sibling blocks, whose upward maxima and downward updates commute.
        blocks = _rooted_cactus_blocks(neighbors, min(neighbors))
        cactus_cache.append(_CactusTopology(blocks))
        if blocks is not None:
            return None
    return neighbors, pairs


class _PendantCutSizing(NamedTuple):
    vertices: int
    edges: int
    thresholds: int
    implications: int
    sources: int
    scale: int
    bipartite: bool = True
    smaller_shore: int = 0
    regular: bool = True
    active_shift_sum: int = 0


def _size_pendant_residual_component(
    seed: int,
    neighbors: dict[int, set[int]],
    residual: Callable[[int, int, int], int],
    shifts: dict[int, int],
    sides: dict[int, int],
    spend: _ProportionalCutWork,
) -> _PendantCutSizing | None:
    sides[seed] = 0
    pending = deque([seed])
    prices = [0, 0]
    shore_sizes = [0, 0]
    edges = implications = scale = 0
    bipartite = regular = True
    active_shift_sum = previous_peak = previous_degree = 0
    while pending:
        spend(1)
        vertex = pending.popleft()
        side = sides[vertex]
        shift = shifts.get(vertex, 0)
        peak = degree = 0
        for other in neighbors[vertex]:
            spend(1)
            demand = residual(vertex, other, shift)
            if demand <= 0:
                continue
            degree = 1 if demand > peak else degree + (demand == peak)
            peak = max(peak, demand)
            if other not in sides:
                sides[other] = 1 - side
                pending.append(other)
            elif sides[other] == side:
                bipartite = False
            # Once an odd cycle is known, an odd demand rules out the
            # even-rescaling certificate. No further scan can restore it.
            if not bipartite and (scale % 2 or demand % 2):
                return None
            if vertex < other:
                spend(1)
                edges += 1
                implications += demand
                scale = gcd(scale, demand)
        if peak:
            spend(1)
            regular &= not previous_peak or (peak == previous_peak and degree == previous_degree)
            previous_peak, previous_degree = peak, degree
            active_shift_sum += shift
            shore_sizes[side] += 1
            prices[side] += peak
    return _PendantCutSizing(
        sum(shore_sizes),
        edges,
        sum(prices),
        implications,
        min(prices),
        scale,
        bipartite,
        min(shore_sizes),
        regular,
        active_shift_sum,
    )


def _size_pendant_residual_cut(
    neighbors: dict[int, set[int]],
    demands: dict[tuple[int, int], int],
    shifts: dict[int, int],
    private: set[int],
    spend: _ProportionalCutWork,
    parts: list[_PendantCutSizing] | None = None,
) -> _PendantCutSizing | None:
    # Keep the incident maximum and its multiplicity within the same paid
    # adjacency scan. Retain only scalar sizes for each active component.
    def residual(first: int, second: int, shift: int) -> int:
        if second in private:
            return 0
        return demands[min(first, second), max(first, second)] - shift - shifts.get(second, 0)

    sides: dict[int, int] = {}
    vertices = edges = thresholds = implications = sources = scale = 0
    bipartite = regular = True
    active_shift_sum = 0
    for seed in neighbors:
        spend(1)
        if seed in private or seed in sides:
            continue
        spend(1)
        part = _size_pendant_residual_component(seed, neighbors, residual, shifts, sides, spend)
        if part is None:
            return None
        if part.edges and parts is not None:
            parts.append(part)
        bipartite &= part.bipartite
        if not bipartite and edges and part.edges:
            return None
        vertices += part.vertices
        edges += part.edges
        thresholds += part.thresholds
        implications += part.implications
        sources += part.sources
        scale = gcd(scale, part.scale)
        regular &= part.regular
        active_shift_sum += part.active_shift_sum
    return _PendantCutSizing(
        vertices,
        edges,
        thresholds,
        implications,
        sources,
        scale,
        bipartite,
        regular=regular,
        active_shift_sum=active_shift_sum,
    )


def _pendant_cut_slack(sizing: _PendantCutSizing, allowance: int, fallback_work: int) -> int | None:
    width, edges, thresholds, implications, sources, scale, _, _, _, _ = sizing
    if not edges:
        return allowance
    ordinary = allowance - _pendant_weighted_setup(width, edges)
    # The exact cut's source side is one shore per component. Reserve a full
    # vertex scan for sizing so either orientation of equal side prices fits.
    scan = 2 * width + edges
    for divisor in (1, scale) if scale > 1 else (1,):
        setup = 6 * width + 5 * edges if divisor > 1 else 0
        work = _pendant_threshold_cut_work(width, edges, thresholds // divisor, implications // divisor, sources // divisor)
        if work is not None:
            required = setup + max(scan, work[0] + work[1] - fallback_work)
            if required <= ordinary:
                return ordinary - required
    return None


class _PendantCutPlan(NamedTuple):
    slack: int
    split_preparation: int | None = None
    regular: bool = False


def _plan_split_pendant_cut(
    sizing: _PendantCutSizing,
    parts: Sequence[_PendantCutSizing],
    allowance: int,
    fallback_work: int,
    spend: _ProportionalCutWork,
) -> _PendantCutPlan | None:
    if len(parts) < 2:
        return None
    width, edges = sizing.vertices, sizing.edges
    ordinary = allowance - _pendant_weighted_setup(width, edges)
    preparation = 6 * width + 12 * edges
    solve = 2 * width
    cyclic = False
    for part in parts:
        # The sizing traversal already computed both shores' maxima, the
        # implication count and this component's common demand factor.
        spend(24)
        vertices, links, thresholds, implications, sources, scale, _, _, _, _ = part
        cyclic |= links >= vertices
        work = _pendant_threshold_cut_work(vertices, links, thresholds // scale, implications // scale, sources // scale)
        if work is None:
            return None
        # Include the local ordering, index, normalization and rescaling.
        preparation += (10 + vertices.bit_length()) * vertices + 12 * links
        solve += sum(work)
        required = preparation + max(0, solve - fallback_work)
        if required > ordinary:
            return None
    return _PendantCutPlan(ordinary - required, preparation) if cyclic else None


class _PendantEvenCutPlan(NamedTuple):
    scale: int
    setup: int
    upper: int


def _plan_even_pendant_cut(sizing: _PendantCutSizing, allowance: int, fallback_work: int) -> _PendantEvenCutPlan | None:
    width, edges, scale = sizing.vertices, sizing.edges, sizing.scale
    if scale < 2 or scale % 2:
        return None
    # Each normalized maximum occurs on both copies, and only one copy's
    # thresholds leave the source. Every original edge has two orientations.
    source_degree = sizing.thresholds // scale
    implications = 2 * sizing.implications // scale
    arcs = _threshold_cut_arc_allowance(2 * source_degree, implications)
    if arcs is None:
        return None
    upper = _unit_threshold_cut_work_upper_bound(source_degree, arcs)
    # Include vertex ordering, compact labels, parameter scans and rescaling.
    setup = (12 + width.bit_length()) * width + 10 * edges
    if upper is None or setup > allowance or setup + upper > allowance + fallback_work:
        return None
    return _PendantEvenCutPlan(scale, setup, upper)


class _PendantAssignmentPlan(NamedTuple):
    rows: int
    columns: int
    work: int


def _plan_pendant_assignment(
    sizing: _PendantCutSizing,
    parts: Sequence[_PendantCutSizing],
    allowance: int,
    fallback_work: int,
    spend: _ProportionalCutWork,
) -> _PendantAssignmentPlan | None:
    spend(24 + len(parts))
    width, edges = sizing.vertices, sizing.edges
    rows = sum(part.smaller_shore for part in parts)
    columns = width - rows
    setup = _pendant_weighted_setup(width, edges)
    # Include orientation, compact edge lookup and recovery. Augmentation k
    # has at most k passes over both column scans and a path of at most k edges.
    work = (8 + width.bit_length()) * width + 8 * edges + rows * (rows + 5) * (columns + 1)
    return (
        _PendantAssignmentPlan(rows, columns, work)
        if setup <= allowance and setup + work <= allowance + fallback_work
        else None
    )


def _pendant_regular_cover_fits(
    sizing: _PendantCutSizing,
    width: int,
    edges: int,
    pair_count: int,
    allowance: int,
    legacy_work: int,
    cactus: _CactusTopology | None,
    original_scale: int,
) -> bool:
    if _doubled_assignment_work(width) <= legacy_work or _pendant_weighted_setup(sizing.vertices, sizing.edges) > allowance:
        return False
    # The accepted topology already rules out trees, cycles, leaves, and any
    # structure whose cycles all meet one vertex: it contains two disjoint
    # pendant triangles. Check that even a legacy cactus attempt cannot win.
    if cactus is None and _doubled_cactus_plan_work(width, edges, legacy_work) is not None:
        return False
    # The regular maximum-demand edges of each residual component admit a
    # perfect matching by Hall. Lift it and add the disjoint private edges,
    # each of positive demand. After original normalization this gives a
    # lower bound for both source degree and flow in the doubled cut.
    lower = (sizing.thresholds + 2 * (sizing.active_shift_sum + pair_count)) // original_scale
    return _doubled_cut_minimum_work(lower, lower, 0) > legacy_work


def _prepare_guaranteed_pendant_cut(
    size: int,
    neighbors: dict[int, set[int]],
    demands: dict[tuple[int, int], int],
    pairs: Sequence[_PendantDemandPair],
    allowance: int,
    fallback_work: int,
    deferred: list[_PendantFallbackAdjacency],
    *,
    legacy_work: int | None = None,
    cactus: _CactusTopology | None = None,
    original_scale: int | None = None,
) -> tuple[list[int], set[int], _PendantCutPlan | _PendantEvenCutPlan | _PendantAssignmentPlan] | None:
    # The connected fallback reuses adjacency and skips an E-entry GCD scan.
    # Its avoided tuple, adjacency insertions and GCD visits fund this scan.
    # Reusing the established leaflessness also saves the eligibility pass.
    credit = 4 * len(demands)
    trial = _ProportionalCutWork(credit)
    plan: _PendantCutPlan | _PendantEvenCutPlan | _PendantAssignmentPlan | None = None
    trial(5 * len(pairs))
    shifts, private, blocks_maximum_matching = _pendant_pair_shifts(pairs)
    parts: list[_PendantCutSizing] = []
    try:
        sizing = _size_pendant_residual_cut(neighbors, demands, shifts, private, trial, parts)
        if sizing is not None:
            trial(24)
            if sizing.bipartite:
                slack = _pendant_cut_slack(sizing, allowance, fallback_work)
                plan = (
                    _plan_split_pendant_cut(sizing, parts, allowance, fallback_work, trial)
                    if slack is None
                    else _PendantCutPlan(slack)
                )
                if plan is None:
                    plan = _plan_pendant_assignment(sizing, parts, allowance, fallback_work, trial)
                if (
                    plan is None
                    and sizing.regular
                    and blocks_maximum_matching
                    and legacy_work is not None
                    and original_scale is not None
                    and trial.remaining >= 16
                ):
                    trial(16)
                    if _pendant_regular_cover_fits(
                        sizing, len(neighbors), len(demands), len(pairs), allowance, legacy_work, cactus, original_scale
                    ):
                        plan = _PendantCutPlan(0, regular=True)
            else:
                plan = _plan_even_pendant_cut(sizing, allowance, fallback_work)
    except _RobustSpecializationUnavailable:
        pass
    if plan is None:
        deferred.append(_PendantFallbackAdjacency(neighbors, min(credit, credit - trial.remaining), leafless=True))
        return None
    return [shifts.get(i, 0) for i in range(size)], private, plan


def _try_pendant_pair_row_demand_cover(
    demands: dict[tuple[int, int], int],
    floors: Sequence[int],
    spend: _ProportionalCutWork,
    *,
    fallback_work: int,
    deferred: list[_PendantFallbackAdjacency],
    assignment_allowance: int,
    component_cache: list[_DemandComponents],
    cactus_cache: list[_CactusTopology],
    original_scale: int | None = None,
) -> tuple[int, ...] | None:
    allowance = spend.remaining - spend.reconstruction_work - fallback_work
    # Cover the shifts, residual sizing scans and recovery before matching.
    fixed_work = 16 * len(floors) + 12 * len(demands)
    if fixed_work > allowance:
        return None
    cactus_allowance = allowance + _doubled_row_cover_preparation(len(floors), len(demands))
    topology = _pendant_pair_topology(
        demands,
        assignment_allowance=assignment_allowance,
        component_cache=component_cache,
        cactus_cache=cactus_cache,
        cactus_allowance=cactus_allowance,
    )
    if topology is None:
        return None
    neighbors, pairs = topology
    plan = _prepare_guaranteed_pendant_cut(
        len(floors),
        neighbors,
        demands,
        pairs,
        allowance - fixed_work,
        fallback_work,
        deferred,
        legacy_work=spend.remaining,
        cactus=cactus_cache[-1] if cactus_cache else None,
        original_scale=original_scale,
    )
    if plan is None:
        return None
    increments, private, guaranteed = plan
    if isinstance(guaranteed, _PendantEvenCutPlan):
        spend(fixed_work + _run_even_pendant_cut(demands, increments, private, guaranteed))
        _reconstruct_pendant_pairs(pairs, increments)
        return tuple(floor + increase for floor, increase in zip(floors, increments, strict=True))
    if isinstance(guaranteed, _PendantAssignmentPlan) or guaranteed.regular:
        edges, _, _ = _pendant_positive_residuals(demands, increments, private)
        assignment = guaranteed if isinstance(guaranteed, _PendantAssignmentPlan) else None
        amounts, work = _pendant_mixed_weight_cover(
            demands,
            increments,
            edges,
            allowance - fixed_work,
            matching_slack=0,
            assignment=assignment,
            regular=assignment is None,
        )
        assert amounts is not None
        spend(fixed_work + work)
        for vertex, amount in amounts.items():
            increments[vertex] += amount
        _reconstruct_pendant_pairs(pairs, increments)
        return tuple(floor + increase for floor, increase in zip(floors, increments, strict=True))
    slack = guaranteed.slack
    edges, maximum, mixed = _pendant_positive_residuals(demands, increments, private)
    cover, residual_work, nonbipartite = _pendant_residual_cover(demands, increments, edges, maximum, mixed, slack)
    assert not nonbipartite
    spent = fixed_work + residual_work
    if cover is not None:
        spend(spent)
        for vertex in cover:
            increments[vertex] += maximum
    else:
        amounts, weighted_work = _pendant_mixed_weight_cover(
            demands,
            increments,
            edges,
            allowance - spent,
            fallback_work=fallback_work,
            matching_slack=max(0, slack - residual_work) if mixed else 0,
            split_preparation=guaranteed.split_preparation,
        )
        assert amounts is not None
        spend(spent + weighted_work)
        for vertex, amount in amounts.items():
            increments[vertex] += amount
    _reconstruct_pendant_pairs(pairs, increments)
    return tuple(floor + increase for floor, increase in zip(floors, increments, strict=True))


def _reconstruct_pendant_pairs(pairs: Sequence[_PendantDemandPair], increments: list[int]) -> None:
    for root, first, second, a, _, demand in pairs:
        increments[first] = max(0, a - increments[root])
        increments[second] = demand - increments[first]


def _run_even_pendant_cut(
    demands: dict[tuple[int, int], int], increments: list[int], private: set[int], plan: _PendantEvenCutPlan
) -> int:
    edges, _, _ = _pendant_positive_residuals(demands, increments, private)
    vertices = sorted({vertex for edge in edges for vertex in edge})
    index = {vertex: i for i, vertex in enumerate(vertices)}
    normalized = {(index[i], index[j]): (demands[i, j] - increments[i] - increments[j]) // plan.scale for i, j in edges}
    maxima, _, implications, _ = _doubled_cut_parameters(len(vertices), normalized)
    trial = _ProportionalCutWork(plan.upper)
    doubled = _doubled_cut_row_cover(maxima, normalized, implications, trial)
    assert doubled is not None
    # Averaging the two copies gives an optimum at the normalized scale.
    # Multiplying by the even factor makes these averages integral.
    half_scale = plan.scale // 2
    for vertex, value in zip(vertices, doubled, strict=True):
        increments[vertex] += value * half_scale
    return plan.setup + plan.upper - trial.remaining


def _pendant_residual_cover(
    demands: dict[tuple[int, int], int],
    increments: Sequence[int],
    residual_edges: list[tuple[int, int]],
    maximum: int,
    mixed: bool,
    allowance: int,
) -> tuple[set[int] | None, int, bool]:
    width = len({vertex for edge in residual_edges for vertex in edge})
    edges = len(residual_edges)
    # Include compact indexing, sorting and bipartite coloring before matching.
    setup = 6 * width + 8 * edges + (width + 2 * edges) * width.bit_length()
    coloring_work = setup + edges
    strongest = residual_edges
    if mixed:
        # Include both adjacencies and the extra pass to orient components.
        setup += 8 * width + 10 * edges
        if setup > allowance:
            return None, 0, False
        strongest = [(i, j) for i, j in residual_edges if demands[i, j] - increments[i] - increments[j] == maximum]
    matching_work = _matching_phase_work_bound(width, len(strongest))
    if setup + matching_work > allowance:
        # The mixed route only scanned edges to select the strongest ones.
        return None, edges if mixed else 0, False
    trial = _ProportionalCutWork(matching_work)
    cover: set[int] | None
    fallback_work = 0
    if mixed:
        cover, fallback_work, nonbipartite = _strongest_pendant_cover(residual_edges, strongest, trial, allowance - setup)
        if nonbipartite:
            return None, coloring_work, True
    else:
        cover = _bipartite_tight_cover(residual_edges, trial)
        if cover is None:
            return None, coloring_work, True
    return cover, setup + matching_work - trial.remaining + fallback_work, False


def _strongest_pendant_cover(
    edges: Sequence[tuple[int, int]], strongest: Sequence[tuple[int, int]], spend: _ProportionalCutWork, allowance: int
) -> tuple[set[int] | None, int, bool]:
    vertices = sorted({vertex for edge in edges for vertex in edge})
    indices = {vertex: i for i, vertex in enumerate(vertices)}
    neighbors: list[list[int]] = [[] for _ in vertices]
    for first, second in edges:
        i, j = indices[first], indices[second]
        neighbors[i].append(j)
        neighbors[j].append(i)
    # Use the full graph for coloring so the selected sides cover even
    # the edges absent from the strongest-edge matching.
    try:
        cover = {vertices[i] for i in _left_vertices(neighbors)}
    except _NonBipartiteSupport:
        return None, 0, True
    strongest_neighbors: list[list[int]] = [[] for _ in vertices]
    for first, second in strongest:
        i, j = indices[first], indices[second]
        strongest_neighbors[i].append(j)
        strongest_neighbors[j].append(i)
    # Only the smaller side of an imbalanced component can be saturated.
    # For equal sides either choice requires a perfect matching.
    for component in _edge_components(edges, order_edges=False):
        members = {vertex for edge in component for vertex in edge}
        if 2 * len(cover & members) > len(members):
            cover.symmetric_difference_update(members)
    left = [i for i, vertex in enumerate(vertices) if vertex in cover]
    mate = [-1] * len(vertices)
    before = spend.remaining
    _matching_cover(left, strongest_neighbors, mate, spend)
    strongest_size = sum(mate[i] >= 0 for i in left)
    if strongest_size == len(left):
        return cover, 0, False

    # The saturated side suffices when available. Otherwise the same mates
    # seed the full matching, whose minimum cover can cross the bipartition.
    full_matching_work = _matching_phase_work_bound(len(vertices), len(edges))
    cover_work = 2 * len(vertices)
    if before - spend.remaining + full_matching_work + cover_work > allowance:
        return None, 0, False
    trial = _ProportionalCutWork(full_matching_work)
    selected = _matching_cover(left, neighbors, mate, trial)
    # The strongest edges give the lower bound; the full cover pays one
    # maximum demand per selected vertex.
    spent = full_matching_work + cover_work - trial.remaining
    if len(selected) != strongest_size:
        return None, spent, False
    return {vertices[i] for i in selected}, spent, False


def _pendant_weighted_setup(width: int, edges: int) -> int:
    # Include adjacency, component prices and the optional matching graph.
    return 18 * width + 22 * edges + (width + 2 * edges) * width.bit_length()


def _orient_pendant_component(
    members: set[int], cover: set[int], indices: dict[int, int], maxima: Sequence[int], smaller_shore: bool
) -> None:
    if smaller_shore:
        first = len(cover & members)
        second = len(members) - first
        if first != second:
            if first > second:
                cover.symmetric_difference_update(members)
            return
    selected = sum(maxima[indices[v]] for v in members if v in cover)
    unselected = sum(maxima[indices[v]] for v in members if v not in cover)
    if selected > unselected:
        cover.symmetric_difference_update(members)


def _pendant_mixed_weight_cover(
    demands: dict[tuple[int, int], int],
    increments: Sequence[int],
    edges: list[tuple[int, int]],
    allowance: int,
    *,
    fallback_work: int = 0,
    matching_slack: int,
    split_preparation: int | None = None,
    assignment: _PendantAssignmentPlan | None = None,
    regular: bool = False,
) -> tuple[dict[int, int] | None, int]:
    active = {vertex for edge in edges for vertex in edge}
    width, edge_count = len(active), len(edges)
    setup = _pendant_weighted_setup(width, edge_count)
    if setup > allowance:
        return None, 0
    vertices = sorted(active)
    indices = {vertex: i for i, vertex in enumerate(vertices)}
    neighbors: list[list[int]] = [[] for _ in vertices]
    maxima = [0] * width
    weighted = []
    for first, second in edges:
        i, j = indices[first], indices[second]
        demand = demands[first, second] - increments[first] - increments[second]
        neighbors[i].append(j)
        neighbors[j].append(i)
        maxima[i] = max(maxima[i], demand)
        maxima[j] = max(maxima[j], demand)
        weighted.append((i, j, demand))
    try:
        cover = {vertices[i] for i in _left_vertices(neighbors)}
    except _NonBipartiteSupport:
        return None, setup
    if regular:
        # The regular maximum-demand support has a perfect matching, and
        # either shore attains its weight while meeting every residual edge.
        return {vertex: maxima[indices[vertex]] for vertex in cover}, setup
    # Cuts and matching certificates prefer the cheaper shore. Assignment
    # uses the smaller shore per component and keeps the price tie-break.
    for component in _edge_components(edges, order_edges=False):
        members = {vertex for edge in component for vertex in edge}
        _orient_pendant_component(members, cover, indices, maxima, assignment is not None)

    left = [i for i, vertex in enumerate(vertices) if vertex in cover]
    selected_indices = set(left)
    if assignment is not None:
        assigned = _pendant_rectangular_assignment(maxima, weighted, selected_indices, assignment)
        return dict(zip(vertices, assigned, strict=True)), setup + assignment.work
    maximum_neighbors: list[list[int]] = [[] for _ in vertices]
    matching_edges = 0
    for i, j, demand in weighted:
        anchor = i if i in selected_indices else j
        if demand == maxima[anchor]:
            maximum_neighbors[i].append(j)
            maximum_neighbors[j].append(i)
            matching_edges += 1
    available = min(allowance - setup, matching_slack)
    saturated, matching_work = _pendant_maximum_matching(left, maximum_neighbors, matching_edges, available)
    setup += matching_work
    if saturated:
        return {vertex: maxima[indices[vertex]] for vertex in cover}, setup
    counts, cut_work = (
        _pendant_component_threshold_cut(maxima, weighted, selected_indices, split_preparation)
        if split_preparation is not None
        else _pendant_bipartite_residual_cut(
            maxima, weighted, selected_indices, allowance - setup, fallback_work=fallback_work
        )
    )
    return None if counts is None else dict(zip(vertices, counts, strict=True)), setup + cut_work


def _pendant_rectangular_assignment(
    maxima: Sequence[int], weighted: Sequence[tuple[int, int, int]], source_vertices: set[int], plan: _PendantAssignmentPlan
) -> tuple[int, ...]:
    width = len(maxima)
    first = sorted(source_vertices)
    second = [i for i in range(width) if i not in source_vertices]
    assert (len(first), len(second)) == (plan.rows, plan.columns)
    demands = {(i, j): demand for i, j, demand in weighted}
    largest = max(maxima)

    def cost(row: int, column: int) -> int:
        i, j = first[row - 1], second[column - 1]
        return largest - demands.get((min(i, j), max(i, j)), 0)

    left, right = _minimum_rectangular_assignment(plan.rows, plan.columns, cost)
    # Right potentials only decrease. The last matched column retains its
    # initial zero potential, which bounds every left potential by largest.
    # Unmatched columns stay at zero, so the nonnegative dual attains the
    # total matching demand, including zero-valued missing edges.
    counts = [0] * width
    for i, value in zip(first, left[1:], strict=True):
        counts[i] = largest - value
    for j, value in zip(second, right[1:], strict=True):
        counts[j] = -value
    return tuple(counts)


def _pendant_maximum_matching(
    left: Sequence[int], neighbors: Sequence[Sequence[int]], edges: int, allowance: int
) -> tuple[bool, int]:
    quote = _matching_phase_work_bound(len(neighbors), edges)
    if quote > allowance:
        return False, 0
    trial = _ProportionalCutWork(quote)
    mate = [-1] * len(neighbors)
    _matching_cover(left, neighbors, mate, trial)
    return all(mate[i] >= 0 for i in left), quote - trial.remaining


def _pendant_bipartite_residual_cut(
    maxima: Sequence[int],
    weighted: Sequence[tuple[int, int, int]],
    source_vertices: set[int],
    allowance: int,
    *,
    fallback_work: int = 0,
) -> tuple[tuple[int, ...] | None, int]:
    # The cut quote is a proof of admission. A rejected quote still scans
    # the vertex maxima, residual edges, and source side.
    sizing = len(maxima) + len(weighted) + len(source_vertices)
    if sizing > allowance:
        return None, 0
    # A cut only starts after its full quote fits. The guaranteed witness
    # can use the fallback reserve, which still protects every failed probe.
    raw = _pendant_threshold_cut(maxima, weighted, source_vertices, allowance + fallback_work)
    if raw is not None:
        return raw
    # Include the declined raw preflight, GCD scan, copies and witness rescaling.
    normalization = 6 * len(maxima) + 5 * len(weighted)
    if normalization > allowance:
        return None, sizing
    scale = checked = 0
    for _, _, demand in weighted:
        checked += 1
        scale = gcd(scale, demand)
        if scale == 1:
            break
    if scale <= 1:
        return None, sizing + checked

    if normalization + sizing > allowance:
        return None, sizing + len(weighted)

    # Bipartite incidence is totally unimodular, so multiplying all
    # integer demands scales the optimum by the same factor.
    reduced_maxima = [maximum // scale for maximum in maxima]
    reduced = [(i, j, demand // scale) for i, j, demand in weighted]
    solved = _pendant_threshold_cut(reduced_maxima, reduced, source_vertices, allowance - normalization + fallback_work)
    if solved is None:
        return None, normalization + sizing - len(maxima)
    counts, work = solved
    return tuple(scale * count for count in counts), normalization + work


def _pendant_threshold_cut_work(
    width: int, edges: int, thresholds: int, implications: int, source_degree: int
) -> tuple[int, int] | None:
    arcs = _threshold_cut_arc_allowance(thresholds, implications)
    if arcs is None:
        return None
    # Max-incident caps keep every source threshold arc at unit capacity.
    quote = _unit_threshold_cut_work_upper_bound(source_degree, arcs)
    if quote is None:
        return None
    return 4 * width + 3 * edges + 4 * thresholds + 2 * implications, quote


def _pendant_threshold_cut(
    maxima: Sequence[int], weighted: Sequence[tuple[int, int, int]], source_vertices: set[int], allowance: int
) -> tuple[tuple[int, ...], int] | None:
    implications = sum(demand for _, _, demand in weighted)
    work = _pendant_threshold_cut_work(
        len(maxima), len(weighted), sum(maxima), implications, sum(maxima[i] for i in source_vertices)
    )
    if work is None or sum(work) > allowance:
        return None
    return _solve_pendant_threshold_cut(maxima, weighted, source_vertices, implications, work)


def _solve_pendant_threshold_cut(
    maxima: Sequence[int],
    weighted: Sequence[tuple[int, int, int]],
    source_vertices: set[int],
    implications: int,
    work: tuple[int, int],
) -> tuple[tuple[int, ...], int]:
    setup, quote = work
    labels = [range(demand + 1) for demand in maxima]
    left = set(range(len(maxima))) - source_vertices
    oriented = ((j, i, demand) if i in source_vertices else (i, j, demand) for i, j, demand in weighted)
    requirements = ((i, increase, j, demand - increase) for i, j, demand in oriented for increase in range(demand))
    trial = _ProportionalCutWork(quote)
    counts = _minimum_threshold_cut_from_arcs(labels, left, requirements, implications, trial)
    return counts, setup + quote - trial.remaining


def _pendant_component_threshold_cut(
    maxima: Sequence[int], weighted: Sequence[tuple[int, int, int]], source_vertices: set[int], preparation: int
) -> tuple[tuple[int, ...], int]:
    # Every component quote already fits. Build and solve one local network
    # at a time with the same compact order and orientation as the joint cut.
    counts = [0] * len(maxima)
    used = preparation + 2 * len(maxima)
    demands = {(i, j): demand for i, j, demand in weighted}
    for component in _edge_components(tuple(demands), order_edges=False):
        vertices = sorted({vertex for edge in component for vertex in edge})
        indices = {vertex: i for i, vertex in enumerate(vertices)}
        scale = gcd(*(demands[edge] for edge in component))
        reduced_maxima = [maxima[vertex] // scale for vertex in vertices]
        reduced = [(indices[i], indices[j], demands[i, j] // scale) for i, j in component]
        sources = {indices[vertex] for vertex in vertices if vertex in source_vertices}
        implications = sum(demand for _, _, demand in reduced)
        work = _pendant_threshold_cut_work(
            len(vertices), len(component), sum(reduced_maxima), implications, sum(reduced_maxima[i] for i in sources)
        )
        assert work is not None
        part, spent = _solve_pendant_threshold_cut(reduced_maxima, reduced, sources, implications, work)
        for vertex, count in zip(vertices, part, strict=True):
            counts[vertex] = scale * count
        used += spent
    return tuple(counts), used


def _try_uniform_odd_row_demand_cover(
    demands: dict[tuple[int, int], int], floors: Sequence[int], demand: int, spend: _ProportionalCutWork
) -> tuple[int, ...] | None:
    matching = _try_matching_row_demand_cover(demands, floors, demand, spend)
    if matching is not None:
        return matching
    return _try_matching_endpoint_row_cover(demands, floors, demand, spend)


def _try_matching_row_demand_cover(
    demands: dict[tuple[int, int], int], floors: Sequence[int], demand: int, spend: _ProportionalCutWork
) -> tuple[int, ...] | None:
    allowance = spend.remaining - spend.reconstruction_work
    fixed_work = 16 * len(floors) + 12 * len(demands)
    if fixed_work > allowance:
        return None
    neighbors = _adjacency(tuple(demands))
    if len(neighbors) % 2:
        # Reserve the residual matching precheck before attempting an odd support.
        fixed_work += 3 * len(neighbors) + 2 * len(demands)
        if fixed_work > allowance:
            return None
    cover = _row_demand_cover_candidate(neighbors, len(demands))
    if cover is None:
        return None

    vertices = tuple(neighbors)
    indices = {vertex: i for i, vertex in enumerate(vertices)}
    left = [i for i, vertex in enumerate(vertices) if vertex in cover]
    crossing: list[list[int]] = [[] for _ in vertices]
    for i, j in demands:
        if (i in cover) != (j in cover):
            first, second = indices[i], indices[j]
            crossing[first].append(second)
            crossing[second].append(first)
    matching_work = _matching_phase_work_bound(len(vertices), sum(len(crossing[i]) for i in left))
    if fixed_work + matching_work > allowance:
        return None
    trial = _ProportionalCutWork(matching_work)
    mate = [-1] * len(vertices)
    _matching_cover(left, crossing, mate, trial)
    if any(mate[i] < 0 for i in left):
        return None

    # The matching has one edge per cover vertex. Assigning the entire
    # demand to each cover vertex attains the bound even with unmatched
    # vertices outside the cover.
    spend(fixed_work + matching_work - trial.remaining)
    if 2 * len(cover) < len(vertices):
        return tuple(floor + (demand if i in cover else 0) for i, floor in enumerate(floors))
    # Keep the half-label construction when the matching covers the support.
    half = demand // 2
    return tuple(floor + (half + (i in cover) if i in neighbors else 0) for i, floor in enumerate(floors))


def _row_demand_cover_candidate(neighbors: dict[int, set[int]], edges: int) -> set[int] | None:
    width = len(neighbors)
    if edges <= width or any(len(row) == 1 for row in neighbors.values()):
        return None
    # A high-degree set is only a candidate. Keep the inexpensive
    # bipartite and cactus routes available and check the resulting cover.
    excluded = {vertex for vertex, row in neighbors.items() if len(row) > 3}
    if not excluded or _is_bipartite_or_cactus_demand_support(neighbors, edges):
        return None
    if width % 2 and _residual_matching_lower_bound(neighbors, excluded) > width // 2:
        return None
    cover = _color_tight_deletion_cover(neighbors, excluded)
    if cover is None or 2 * len(cover) > width:
        return None
    return cover if all(vertex in cover or row <= cover for vertex, row in neighbors.items()) else None


def _residual_matching_lower_bound(neighbors: dict[int, set[int]], excluded: set[int]) -> int:
    # The candidate includes the excluded vertices. Every edge of a
    # disjoint matching on the remaining vertices adds one more to its size.
    occupied = set(excluded)
    bound = len(excluded)
    for vertex, row in neighbors.items():
        if vertex in occupied:
            continue
        for other in row:
            if other not in occupied:
                occupied.update((vertex, other))
                bound += 1
                break
    return bound


def _is_bipartite_or_cactus_demand_support(neighbors: dict[int, set[int]], edges: int) -> bool:
    return _is_bipartite_tight_block(neighbors) or (
        2 * edges <= 3 * (len(neighbors) - 1) and _all_demand_components_are_cacti(neighbors)
    )


def _all_demand_components_are_cacti(neighbors: dict[int, set[int]]) -> bool:
    seen: set[int] = set()
    for root in neighbors:
        if root in seen:
            continue
        blocks = _rooted_cactus_blocks(neighbors, root)
        if blocks is None:
            return False
        for block in blocks:
            seen.update(block)
    return True


def _try_matching_endpoint_row_cover(
    demands: dict[tuple[int, int], int], floors: Sequence[int], demand: int, spend: _ProportionalCutWork
) -> tuple[int, ...] | None:
    # Include the shape checks, greedy matching, two implication graph
    # traversals and a pass to validate the selected endpoints.
    size, edges = len(floors), len(demands)
    work = 24 * size + 30 * edges
    if work > spend.remaining - spend.reconstruction_work:
        return None
    neighbors = _adjacency(tuple(demands))
    if edges <= len(neighbors) or any(len(row) == 1 for row in neighbors.values()):
        return None
    if _is_bipartite_or_cactus_demand_support(neighbors, edges):
        return None
    mate = [-1] * size
    for vertex in range(size):
        row = neighbors.get(vertex)
        if mate[vertex] >= 0 or row is None:
            continue
        other = min((u for u in row if mate[u] < 0), default=None)
        if other is not None:
            mate[vertex], mate[other] = other, vertex
    cover = _matching_endpoint_cover(demands, mate)
    if cover is None:
        return None
    # Every matched edge requires demand rows. A cover selecting exactly
    # one endpoint of each pair attains that lower bound.
    spend(work)
    return tuple(floor + (demand if i in cover else 0) for i, floor in enumerate(floors))


def _matching_endpoint_cover(edges: Collection[tuple[int, int]], mate: Sequence[int]) -> set[int] | None:
    # The two endpoints of a matched pair are complementary literals.
    # An unmatched endpoint is false, turning its edges into unit clauses.
    graph: list[list[int]] = [[] for _ in mate]
    reverse: list[list[int]] = [[] for _ in mate]
    for i, j in edges:
        if mate[i] < 0 and mate[j] < 0:
            return None
        for vertex, other in ((i, j), (j, i)):
            partner = mate[vertex]
            if partner >= 0:
                literal = other if mate[other] >= 0 else vertex
                graph[partner].append(literal)
                reverse[literal].append(partner)

    component = _implication_components(graph, reverse)
    if any(other >= 0 and component[vertex] == component[other] for vertex, other in enumerate(mate)):
        return None
    cover = {vertex for vertex, other in enumerate(mate) if other >= 0 and component[vertex] > component[other]}
    return cover if all(i in cover or j in cover for i, j in edges) else None


def _implication_components(graph: Sequence[Sequence[int]], reverse: Sequence[Sequence[int]]) -> list[int]:
    # Kosaraju's second pass gives labels in topological order of the
    # implications. Select the later of each pair of opposite literals.
    labels = [-1] * len(graph)
    for label, root in enumerate(reversed(_implication_finish_order(graph))):
        if labels[root] >= 0:
            continue
        labels[root] = label
        pending = [root]
        for vertex in pending:
            for other in reverse[vertex]:
                if labels[other] < 0:
                    labels[other] = label
                    pending.append(other)
    return labels


def _implication_finish_order(graph: Sequence[Sequence[int]]) -> list[int]:
    visited = [False] * len(graph)
    finished: list[int] = []
    for root in range(len(graph)):
        if visited[root]:
            continue
        visited[root] = True
        pending = [(root, iter(graph[root]))]
        while pending:
            vertex, adjacent = pending[-1]
            other = next(adjacent, None)
            if other is None:
                finished.append(vertex)
                pending.pop()
            elif not visited[other]:
                visited[other] = True
                pending.append((other, iter(graph[other])))
    return finished


def _minimum_tight_edge_cover(
    size: int, tight: Sequence[tuple[int, int]], spend: Callable[[int], None], *, fractional_perfect: bool = False
) -> tuple[int, ...]:
    separate = isinstance(spend, _ProportionalCutWork) and spend.round_separately
    if not separate:
        bipartite = _bipartite_tight_cover(tight, spend)
        if bipartite is not None:
            return tuple(1 + (i in bipartite) for i in range(size))
    components = _edge_components(tight, order_edges=False)
    planning_meter = spend if isinstance(spend, _ProportionalCutWork) else None
    selected: set[int] = set()
    remaining: list[tuple[int, int]] = []
    while (component := next(components, None)) is not None:
        whole_graph = len(component) == len(tight)
        cover = _existing_tight_component_cover(
            component, spend, whole_graph=whole_graph, separate=separate, fractional_perfect=fractional_perfect
        )
        if cover is not None:
            selected.update(cover)
            continue
        if whole_graph and fractional_perfect and planning_meter is not None:
            # The two-terminal preflight uses the avoided generic decomposition.
            return _minimum_connected_evaluation_counts(size, component, charge=spend)
        if planning_meter is not None and not whole_graph:
            # The direct prefix has already spent exactly what the existing
            # route needs. Keep the unresolved suffix intact until admission.
            suffix = (component, *components)
            planned = _try_disconnected_tight_cover(suffix, planning_meter)
            if planned is not None:
                selected.update(planned)
                break
            components = iter(suffix)
            next(components)
            planning_meter = None
        remaining.extend(component)
    counts = _minimum_bounded_evaluation_counts(size, remaining, charge=spend) if remaining else (1,) * size
    return tuple(count + (i in selected) for i, count in enumerate(counts))


def _existing_tight_component_cover(
    component: Sequence[tuple[int, int]],
    spend: Callable[[int], None],
    *,
    whole_graph: bool,
    separate: bool,
    fractional_perfect: bool,
) -> set[int] | None:
    if separate:
        local = _bipartite_tight_cover(component, spend)
        if local is not None:
            return local
    neighbors = _adjacency(component)
    direct = _simple_tight_component_cover(neighbors, len(component))
    if direct is not None:
        spend(len(component))
        return direct()
    specialized = _try_tight_block_cover(
        component, neighbors, spend, whole_graph=whole_graph, fractional_perfect=fractional_perfect
    )
    if specialized is None and whole_graph and fractional_perfect and isinstance(spend, _ProportionalCutWork):
        return _try_two_terminal_tight_cover(neighbors, len(component), spend)
    return specialized


def _try_two_terminal_tight_cover(neighbors: dict[int, set[int]], edges: int, spend: _ProportionalCutWork) -> set[int] | None:
    # Reuse adjacency and fund the preflight from the sole connected generic
    # fallback's avoided 2E endpoint inserts and 2E incidence visits.
    credit = 4 * edges
    trial = _ProportionalCutWork(credit)
    try:
        plan = _plan_two_terminal_cover(neighbors, trial)
    except _RobustSpecializationUnavailable:
        return None
    if plan is None:
        return None
    if isinstance(plan, (_CliqueBoundaryPlan, _SmallBoundaryPlan)):
        return _try_boundary_tight_cover(neighbors, edges, plan, trial, spend)
    width = len(plan.core)
    edge_bound = plan.augmented_edges
    # Reserve compact adjacency, sorting and recovery before building edges.
    setup = credit - trial.remaining + 12 * (len(neighbors) + edges)
    setup += (width + 2 * edge_bound) * width.bit_length()
    if setup + _matching_phase_work_bound(width, edge_bound) > spend.remaining - spend.reconstruction_work:
        return None
    spend(setup)
    if isinstance(plan, _EqualityTerminalPlan):
        return _solve_equality_terminal_cover(neighbors, plan, spend)
    if isinstance(plan, _HubTerminalPlan):
        return _solve_hub_terminal_cover(neighbors, plan, spend)
    compressed = [(i, j) for i in plan.core for j in neighbors[i] if i < j and j in plan.core]
    # Each gadget has a constant cost plus one if neither port is selected.
    # Adding a port costs at most that penalty, so an ordinary edge between
    # opposite-color ports preserves the optimum.
    compressed.extend((gadget.first, gadget.second) for gadget in plan.gadgets)
    # The shared bipartite builder collapses duplicate edges. The quote
    # allows for every edge before that collapse.
    selected = _bipartite_tight_cover(compressed, spend)
    assert selected is not None
    for first, second, hubs, first_group, second_group in plan.gadgets:
        assert first in selected or second in selected
        selected.update(hubs)
        selected.update(first_group if second in selected else second_group)
    return selected


def _try_boundary_tight_cover(
    neighbors: dict[int, set[int]],
    edges: int,
    plan: _CliqueBoundaryPlan | _SmallBoundaryPlan,
    trial: _ProportionalCutWork,
    spend: _ProportionalCutWork,
) -> set[int] | None:
    setup = 4 * edges - trial.remaining + 12 * (len(neighbors) + edges)
    available = spend.remaining - spend.reconstruction_work
    if isinstance(plan, _CliqueBoundaryPlan):
        if setup > available:
            return None
        spend(setup)
        return _solve_clique_boundary_cover(plan)
    if setup + plan.work <= available:
        spend(setup + plan.work)
        return _solve_small_boundary_cover(neighbors, plan)
    gray = _plan_gray_boundary_cover(neighbors, plan, trial)
    work = 4 * edges - trial.remaining + 12 * (len(neighbors) + edges)
    if gray is None or work + gray.work > available:
        return None
    spend(work + gray.work)
    return _solve_gray_boundary_cover(neighbors, plan, gray)


def _solve_hub_terminal_cover(neighbors: dict[int, set[int]], plan: _HubTerminalPlan, spend: _ProportionalCutWork) -> set[int]:
    compressed = [(i, j) for i in plan.core for j in plan.quotient[i] if i < j and j in plan.core]
    selected = _bipartite_tight_cover(compressed, spend)
    assert selected is not None
    selected.update(plan.forced)
    # Any nonempty port selection costs four rows including the private
    # cover. Selecting all ports keeps that price and preserves every hard
    # edge. An unselected class pays three rows for its private arms.
    for hub, ports in plan.groups.items():
        selected.update(ports if hub in selected else neighbors[hub])
    return selected


def _solve_equality_terminal_cover(
    neighbors: dict[int, set[int]], plan: _EqualityTerminalPlan, spend: _ProportionalCutWork
) -> set[int]:
    compressed = [
        (i, j) for i in plan.core for j in _equality_terminal_neighbors(neighbors, plan, i) if i < j and j in plan.core
    ]
    selected = _bipartite_tight_cover(compressed, spend)
    assert selected is not None
    selected.update(plan.forced)
    # A mixed port assignment pays for its center. Selecting the missing
    # port lets us drop the center for the same cost. Each contracted pair
    # then costs one for its center, plus one for selecting both ports.
    for vertex, pair in plan.pairs.items():
        selected.add(pair.partner if vertex in selected else pair.center)
    return selected


def _simple_tight_component_cover(neighbors: dict[int, set[int]], edges: int) -> Callable[[], set[int]] | None:
    if all(len(row) == 2 for row in neighbors.values()):
        return lambda: set(_ordered_cycle(neighbors, min(neighbors))[::2])
    width = len(neighbors)
    if width <= 3 or 2 * edges != width * (width - 1):
        return None

    def clique_cover() -> set[int]:
        vertices = sorted(neighbors)
        # The generic cover keeps the greedy matched vertices for odd
        # cliques and omits the penultimate label for even cliques.
        omitted = vertices[-1 if width % 2 else -2]
        return set(vertices) - {omitted}

    return clique_cover


def _bipartite_tight_cover(tight: Sequence[tuple[int, int]], spend: Callable[[int], None]) -> set[int] | None:
    # Keep the relative vertex order for coloring and matching ties.
    # Isolated blocks cannot be selected by the tight-edge cover.
    vertices = sorted({vertex for edge in tight for vertex in edge})
    indices = {vertex: i for i, vertex in enumerate(vertices)}
    compact = ((indices[i], indices[j]) for i, j in tight)
    try:
        offsets = _minimum_bipartite_evaluation_counts(len(vertices), compact, Fraction(3, 4), charge=spend)
    except _NonBipartiteSupport:
        return None
    return {vertex for vertex, offset in zip(vertices, offsets, strict=True) if offset == 2}


class _TightDenseBlock(NamedTuple):
    parent: int
    neighbors: dict[int, set[int]]
    clique: bool
    independent: set[int] | None = None
    transversal: int | None = None


_TightRoundingBlock = tuple[int, ...] | _TightDenseBlock


class _TightBlockPlan(NamedTuple):
    blocks: list[_TightRoundingBlock]
    fixed_work: int
    matching_work: int


class _TightComponentPlan(NamedTuple):
    work: int
    solve: Callable[[Callable[[int], None]], set[int]]
    mixed: bool = False


def _try_disconnected_tight_cover(
    components: Sequence[Sequence[tuple[int, int]]], spend: _ProportionalCutWork
) -> set[int] | None:
    # Every component must have a certified route before any of the
    # new plans can spend. The old solver retains its whole allowance
    # if the aggregate cannot fit or any support is unrecognized.
    available = spend.remaining - spend.reconstruction_work
    separate = spend.round_separately
    first = _first_mixed_tight_component(components, available, separate=separate)
    if first is None:
        return None
    first_index, first_plan = first
    plans = []
    for index, component in enumerate(components):
        plan = first_plan if index == first_index else _plan_tight_component(component, available, separate=separate)
        if plan is None or plan.work > available:
            return None
        available -= plan.work
        plans.append(plan)
    return {vertex for plan in plans for vertex in plan.solve(spend)}


def _first_mixed_tight_component(
    components: Sequence[Sequence[tuple[int, int]]], allowance: int, *, separate: bool
) -> tuple[int, _TightComponentPlan] | None:
    # A connected mixed support has at least two independent cycles
    # and cannot be a whole clique. Skip these direct cases without
    # building plans, and keep only the first genuine mixed route.
    for index, component in enumerate(components):
        edges = len(component)
        if edges < 5:
            continue
        width = len({vertex for edge in component for vertex in edge})
        if edges <= width or 2 * edges == width * (width - 1):
            continue
        plan = _plan_tight_component(component, allowance, separate=separate)
        if plan is None or plan.work > allowance:
            return None
        if plan.mixed:
            return index, plan
    return None


def _plan_tight_component(
    component: Sequence[tuple[int, int]], allowance: int, *, separate: bool
) -> _TightComponentPlan | None:
    edges = len(component)
    if edges > allowance:
        return None
    neighbors = _adjacency(component)
    width = len(neighbors)
    root = min(neighbors)
    bipartite = _is_bipartite_tight_block(neighbors)
    if separate and bipartite:
        return _matching_tight_component_plan(component, width)
    direct = _simple_tight_component_cover(neighbors, edges)
    if direct is None and 2 * edges <= 3 * (width - 1):
        cactus = _rooted_cactus_blocks(neighbors, root)
        if cactus is not None:
            direct = partial(_solve_cactus_tight_cover, cactus, component)
    if direct is not None:

        def solve(spend: Callable[[int], None]) -> set[int]:
            spend(edges)
            return direct()

        return _TightComponentPlan(edges, solve)
    if bipartite:
        return _matching_tight_component_plan(component, width)
    plan = _plan_tight_rounding_blocks(neighbors, root, 8 * edges, allowance)
    if plan is None:
        return None
    return _TightComponentPlan(
        plan.fixed_work + plan.matching_work, partial(_solve_mixed_tight_block_plan, plan, root), mixed=True
    )


def _matching_tight_component_plan(component: Sequence[tuple[int, int]], width: int) -> _TightComponentPlan:
    def solve(spend: Callable[[int], None]) -> set[int]:
        match = _bipartite_tight_cover(component, spend)
        assert match is not None
        return match

    return _TightComponentPlan(_matching_phase_work_bound(width, len(component)), solve)


def _try_tight_block_cover(
    component: Sequence[tuple[int, int]],
    neighbors: dict[int, set[int]],
    spend: Callable[[int], None],
    *,
    whole_graph: bool,
    fractional_perfect: bool = False,
) -> set[int] | None:
    root = min(neighbors)
    edges = len(component)
    allowance = spend.remaining - spend.reconstruction_work if isinstance(spend, _ProportionalCutWork) else 0
    cactus = None
    if whole_graph and edges <= allowance:
        # Reserve the linear block passes and both states of every matching
        # solve before this optional route can spend from the shared budget.
        plan = _plan_tight_rounding_blocks(neighbors, root, 8 * edges, allowance)
        if plan is None:
            return _try_fractional_deletion_cover(neighbors, edges, allowance, spend) if fractional_perfect else None
        cactus = [block for block in reversed(plan.blocks) if not isinstance(block, _TightDenseBlock)]
        if len(cactus) < len(plan.blocks):
            return _solve_mixed_tight_block_plan(plan, root, spend)
    elif 2 * edges <= 3 * (len(neighbors) - 1):
        cactus = _rooted_cactus_blocks(neighbors, root)

    if cactus is None:
        return None
    # A fixed number of linear passes is charged as one edge scan.
    spend(edges)
    return _solve_cactus_tight_cover(cactus, component)


def _try_fractional_deletion_cover(
    neighbors: dict[int, set[int]], edges: int, allowance: int, spend: Callable[[int], None]
) -> set[int] | None:
    # One degree pass and a coloring pass over the existing adjacency.
    width = len(neighbors)
    coloring_work = 8 * width + 6 * edges
    work = coloring_work
    if work > allowance:
        return None
    deleted = max(neighbors, key=lambda v: len(neighbors[v]))
    selected = _color_tight_deletion_cover(neighbors, (deleted,))
    recognition_work = 32 * width + 16 * edges
    no_single_deletion = False
    if selected is None and work + recognition_work + coloring_work <= allowance:
        work += recognition_work
        transversal = _tight_block_bipartite_deletion(neighbors, deleted)
        no_single_deletion = transversal is None
        if transversal is not None:
            work += coloring_work
            selected = _color_tight_deletion_cover(neighbors, (transversal,))
    if selected is None:
        # At odd order a second deletion still permits the lower bound
        # to be attained by taking the smaller sides after coloring.
        if width % 2 == 0 or work + coloring_work > allowance:
            return None
        other = max((v for v in neighbors if v != deleted), key=lambda v: len(neighbors[v]))
        work += coloring_work
        pair = (deleted, other)
        selected = _color_tight_deletion_cover(neighbors, pair)
        third_work = work + coloring_work
        if selected is None and no_single_deletion and third_work > allowance:
            # On stored adjacency the negative singleton scan needs
            # at most 10 vertex passes and one pass over each adjacency
            # entry (DFS, postorder, and parity/candidate scans).
            # This fits recognition_work - coloring_work = 24v + 10e.
            # Keep the original charge for the pair and any third
            # coloring that fit with the original recognition quote.
            third_work = work
        if selected is None and third_work <= allowance:
            third = max((v for v in neighbors if v not in pair), key=lambda v: len(neighbors[v]))
            work = third_work
            selected = _color_tight_deletion_cover(neighbors, (*pair, third))
    # The fractional perfect matching gives the lower bound for any
    # integer cover. A three-deletion coloring can exceed that bound.
    if selected is None or len(selected) != (width + 1) // 2:
        return None
    spend(work)
    return selected


def _color_tight_deletion_cover(neighbors: dict[int, set[int]], deleted: tuple[int, ...] | set[int]) -> set[int] | None:
    colors = dict.fromkeys(deleted, -1)
    selected = set(deleted)
    for first in neighbors:
        if first in colors:
            continue
        colors[first] = 0
        pending = [first]
        sides: tuple[list[int], list[int]] = ([], [])
        for vertex in pending:
            side = colors[vertex]
            sides[side].append(vertex)
            for other in neighbors[vertex]:
                if other in deleted:
                    continue
                color = colors.get(other)
                if color is None:
                    colors[other] = 1 - side
                    pending.append(other)
                elif color == side:
                    return None
        smaller = min(sides, key=len)
        selected.update(smaller)
    return selected


def _solve_cactus_tight_cover(cactus: list[tuple[int, ...]], component: Sequence[tuple[int, int]]) -> set[int]:
    counts = _cactus_row_cover(cactus, dict.fromkeys(component, 1), 1)
    return {vertex for vertex, count in counts.items() if count}


def _solve_mixed_tight_block_plan(plan: _TightBlockPlan, root: int, spend: Callable[[int], None]) -> set[int]:
    spend(plan.fixed_work)
    return _mixed_tight_block_cover(plan.blocks, root, spend)


def _plan_tight_rounding_blocks(
    neighbors: dict[int, set[int]], root: int, block_work: int, allowance: int
) -> _TightBlockPlan | None:
    blocks: list[_TightRoundingBlock] = []
    matching_work = 0
    for parent, edges in _biconnected_edge_blocks(neighbors, root):
        if len(edges) == 1:
            blocks.append(edges[0])
            continue
        local = _adjacency(edges)
        cycle = _cactus_cycle_order(parent, local)
        if cycle is not None:
            blocks.append(cycle)
            continue
        width = len(local)
        clique = 2 * len(edges) == width * (width - 1)
        independent = None
        transversal = None
        if not clique:
            if _is_bipartite_tight_block(local):
                # Either parent state removes the parent and its incident edges.
                matching_work += 2 * _matching_phase_work_bound(width - 1, len(edges) - len(local[parent]))
            else:
                independent = _split_block_independent_vertices(local)
                if independent is not None:
                    # Include degree bucketing and both residual scans in
                    # the charge for the selected route.
                    block_work += 16 * width + 4 * len(edges)
                else:
                    # Charge the iterative certificate and up to four
                    # compact residual scans only on admission.
                    block_work += 32 * width + 16 * len(edges)
                    if block_work + matching_work > allowance:
                        return None
                    transversal = _tight_block_bipartite_deletion(local, parent)
                    if transversal is None:
                        return None
                    matching_work += _transversal_block_matching_work(local, parent, transversal, len(edges))
        if block_work + matching_work > allowance:
            return None
        blocks.append(_TightDenseBlock(parent, local, clique, independent, transversal))
    return _TightBlockPlan(blocks, block_work, matching_work)


def _is_bipartite_tight_block(neighbors: dict[int, set[int]]) -> bool:
    indices = {vertex: i for i, vertex in enumerate(neighbors)}
    compact = [tuple(indices[v] for v in row) for row in neighbors.values()]
    try:
        _left_vertices(compact)
    except _NonBipartiteSupport:
        return False
    return True


def _split_block_independent_vertices(neighbors: dict[int, set[int]]) -> set[int] | None:
    buckets: list[list[int]] = [[] for _ in neighbors]
    for vertex, row in neighbors.items():
        buckets[len(row)].append(vertex)
    order = [vertex for bucket in reversed(buckets) for vertex in bucket]
    size = next((i for i, vertex in enumerate(order) if len(neighbors[vertex]) < i), len(order))
    clique_degrees = sum(len(neighbors[vertex]) for vertex in order[:size])
    independent = set(order[size:])
    independent_degrees = sum(len(neighbors[vertex]) for vertex in independent)
    # Subtraction cancels all crossing edges. Equality requires every
    # edge in the clique part and no edge in the independent part.
    if clique_degrees - independent_degrees != size * (size - 1):
        return None
    return independent


def _tight_block_bipartite_deletion(neighbors: dict[int, set[int]], root: int) -> int | None:
    # Count each parity of fundamental cycle across the DFS tree edges.
    depth = {root: 0}
    parents = {root: -1}
    order = [root]
    stack = [(root, iter(neighbors[root]))]
    across = {vertex: [0, 0] for vertex in neighbors}
    ending_at_parent = {vertex: [0, 0] for vertex in neighbors}
    odd_at_ancestor = dict.fromkeys(neighbors, 0)
    while stack:
        vertex, adjacent = stack[-1]
        other = next(adjacent, None)
        if other is None:
            stack.pop()
        elif other not in depth:
            depth[other] = len(stack)
            parents[other] = vertex
            order.append(other)
            stack.append((other, iter(neighbors[other])))
        elif other != parents[vertex] and depth[other] < depth[vertex]:
            parity = (depth[vertex] - depth[other] + 1) % 2
            across[vertex][parity] += 1
            across[other][parity] -= 1
            child = stack[depth[other] + 1][0]
            ending_at_parent[child][parity] += 1
            odd_at_ancestor[other] += parity

    # A deletion must meet every odd fundamental cycle. Each child
    # subtree must also meet the ancestors above the deleted vertex
    # through back edges of a single parity, so its colors can be flipped.
    mixed_children: set[int] = set()
    for child in reversed(order[1:]):
        parent = parents[child]
        if across[child][0] > ending_at_parent[child][0] and across[child][1] > ending_at_parent[child][1]:
            mixed_children.add(parent)
        across[parent][0] += across[child][0]
        across[parent][1] += across[child][1]
    total_odd = sum(odd_at_ancestor.values())
    return min(
        (v for v in order if v not in mixed_children and across[v][1] + odd_at_ancestor[v] == total_odd),
        key=lambda v: (v != root, v),
        default=None,
    )


def _transversal_block_matching_work(neighbors: dict[int, set[int]], parent: int, transversal: int, edges: int) -> int:
    width = len(neighbors) - 1
    edges -= len(neighbors[parent])
    if parent == transversal:
        return 2 * _matching_phase_work_bound(width, edges)
    adjacent = transversal in neighbors[parent]
    edges -= len(neighbors[transversal]) - adjacent
    # Parent omission already forces its neighbors into the cover.
    return (3 if adjacent else 4) * _matching_phase_work_bound(width - 1, edges)


def _mixed_tight_block_cover(blocks: Sequence[_TightRoundingBlock], root: int, spend: Callable[[int], None]) -> set[int]:
    differences: dict[int, int] = {}
    choices = []
    for block in blocks:
        vertices: Iterable[int]
        if isinstance(block, _TightDenseBlock):
            parent = block.parent
            vertices = block.neighbors
            adjacent = block.neighbors[parent]
        else:
            parent = block[0]
            vertices = block[1:]
            adjacent = {block[1], block[-1]}
        # Including a parent relaxes child constraints. All differences
        # are therefore at most one, and nonpositive vertices can be forced.
        forced = {v for v in vertices if v != parent and differences.get(v, 1) <= 0}
        excluded = _conditioned_tight_block_cover(block, forced | adjacent, spend)
        included = _conditioned_tight_block_cover(block, forced, spend)
        differences[parent] = (
            differences.get(parent, 1)
            + sum(differences.get(v, 1) for v in included)
            - sum(differences.get(v, 1) for v in excluded)
        )
        choices.append((parent, excluded, included))

    selected = {root} if differences.get(root, 1) < 0 else set()
    for parent, excluded, included in reversed(choices):
        selected.update(included if parent in selected else excluded)
    return selected


def _conditioned_tight_block_cover(block: _TightRoundingBlock, forced: set[int], spend: Callable[[int], None]) -> set[int]:
    if not isinstance(block, _TightDenseBlock):
        # Removing the parent leaves a path. Further deletions start
        # independent runs, each covered by its second, fourth, ... vertex.
        take_next = False
        for vertex in block[1:]:
            if vertex in forced:
                take_next = False
            elif take_next:
                forced.add(vertex)
                take_next = False
            else:
                take_next = True
        return forced

    residual = block.neighbors.keys() - forced - {block.parent}
    if block.clique:
        if residual:
            residual.remove(max(residual))
        return forced | residual
    if block.independent is not None:
        independent = residual & block.independent
        # Taking one clique vertex can improve on the entire independent
        # part only when it has no residual neighbor there.
        extra = min((v for v in residual - independent if block.neighbors[v].isdisjoint(independent)), default=None)
        if extra is not None:
            independent.add(extra)
        return forced | (residual - independent)

    if block.transversal is not None:
        return forced | _transversal_block_cover(block.neighbors, residual, block.transversal, spend)
    return forced | _bipartite_block_cover(block.neighbors, sorted(residual), spend)


def _transversal_block_cover(
    neighbors: dict[int, set[int]], residual: set[int], vertex: int, spend: Callable[[int], None]
) -> set[int]:
    def cover(kept: set[int]) -> set[int]:
        return _bipartite_block_cover(neighbors, [other for other in neighbors if other in kept], spend)

    if vertex not in residual:
        return cover(residual)
    residual.remove(vertex)
    adjacent = residual & neighbors[vertex]
    excluded = adjacent | cover(residual - adjacent)
    included = {vertex} | cover(residual)
    return included if len(included) < len(excluded) else excluded


def _bipartite_block_cover(neighbors: dict[int, set[int]], vertices: Sequence[int], spend: Callable[[int], None]) -> set[int]:
    indices = {vertex: i for i, vertex in enumerate(vertices)}
    edges = ((indices[u], indices[v]) for u in vertices for v in neighbors[u] if v in indices and u < v)
    counts = _minimum_bipartite_evaluation_counts(len(vertices), edges, Fraction(3, 4), charge=spend)
    return {vertex for vertex, count in zip(vertices, counts, strict=True) if count == 2}


class _DoubledCoverPlan(NamedTuple):
    work: int
    solve: Callable[[], dict[int, int]]
    rounding_vertices: int | None = None
    solve_integer: Callable[[], dict[int, int]] | None = None

    def integer_variant(self) -> "_DoubledCoverPlan | None":
        if self.solve_integer is None:
            return None
        return _DoubledCoverPlan(self.work, self.solve_integer, 0)

    def run(self, spend: Callable[[int], None]) -> dict[int, int]:
        spend(self.work)
        return self.solve()


class _DoubledCutRoute(NamedTuple):
    lower: int
    upper: int | None
    solve: Callable[[Callable[[int], None]], list[int] | None]


def _try_global_doubled_cut_row_cover(
    size: int,
    reduced: dict[tuple[int, int], int],
    spend: Callable[[int], None],
    *,
    integer_variants: bool = False,
    pendant_graph: _PendantFallbackAdjacency | None = None,
    components: _DemandComponents | None = None,
    cactus: _CactusTopology | None = None,
) -> list[int] | None:
    # The caller's preparation charge covers the demand and component scans.
    if not isinstance(spend, _ProportionalCutWork):
        maxima, _, implications, _ = _doubled_cut_parameters(size, reduced)
        return _doubled_cut_row_cover(maxima, reduced, implications, spend)

    components, connected_neighbors = _doubled_fallback_components(reduced, spend, pendant_graph, components=components)
    rounding_work = spend.rounding_work
    if rounding_work and len(components) > 1:
        # All split cuts and structured plans restore their component's
        # common scale. An even scale creates no tight rounding edges.
        odd_edges = sum(len(component) for component in components if gcd(*(reduced[edge] for edge in component)) % 2)
        rounding_work = 3 * size + 2 * odd_edges
    available = spend.remaining - spend.reconstruction_work - rounding_work
    alternatives = _plan_global_doubled_components(
        reduced, components, available, pendant_graph=pendant_graph if connected_neighbors is not None else None, cactus=cactus
    )
    if not integer_variants:
        alternatives = [plan._replace(solve_integer=None) if plan is not None else None for plan in alternatives]
    cuts = _split_doubled_component_cuts(size, reduced, components) if len(components) != 1 else None
    if cuts is not None and rounding_work:
        available = _reserve_split_rounding(cuts, alternatives, available, spend, integer_variants=integer_variants)
    complete = [plan for plan in alternatives if plan is not None]
    plans = complete if len(complete) == len(components) and sum(plan.work for plan in complete) <= available else None
    if cuts is None:
        return _choose_connected_doubled_cover(size, reduced, plans, available, spend, integer_variants=integer_variants)
    cut = _combine_split_doubled_cover_routes(size, cuts, alternatives, available)
    return _choose_global_doubled_cover(size, cut, plans, available, spend)


def _doubled_fallback_components(
    demands: dict[tuple[int, int], int],
    spend: _ProportionalCutWork,
    pendant_graph: _PendantFallbackAdjacency | None,
    *,
    components: _DemandComponents | None = None,
) -> tuple[_DemandComponents, dict[int, set[int]] | None]:
    if pendant_graph is None:
        if components is None:
            components = tuple(_edge_components(tuple(demands), order_edges=False))
        return components, None
    # Normalizing labels keeps the edges and their order. Sharing one
    # adjacency saves the E-entry tuple of edge keys and 2E endpoint
    # insertions. A connected plan also skips the already known GCD
    # scan of E demands. With separate component adjacencies, pay the debit.
    if components is None:
        components = tuple(_adjacency_edge_components(pendant_graph.neighbors, order_edges=False))
    if len(components) == 1:
        return components, pendant_graph.neighbors
    spend(pendant_graph.preview_work)
    return components, None


def _choose_connected_doubled_cover(
    size: int,
    demands: dict[tuple[int, int], int],
    plans: Sequence[_DoubledCoverPlan] | None,
    available: int,
    spend: _ProportionalCutWork,
    *,
    integer_variants: bool,
) -> list[int] | None:
    maxima, source_degree, implications, minimum_flow = _doubled_cut_parameters(size, demands)
    arcs = _threshold_cut_arc_allowance(2 * source_degree, implications)
    cut = None
    if arcs is not None:
        lower = _doubled_cut_minimum_work(source_degree, minimum_flow, arcs)
        if lower <= spend.remaining:
            solve = partial(_doubled_cut_row_cover, maxima, demands, implications)
            cut = _DoubledCutRoute(lower, _unit_threshold_cut_work_upper_bound(source_degree, arcs), solve)
    if cut is None or not spend.rounding_work:
        return _choose_global_doubled_cover(size, cut, plans, available, spend)

    integer = None
    if plans is not None:
        rounding_bound = _bounded_tight_rounding_work(demands)
        plan = plans[0]
        if rounding_bound is not None:
            fully_reserved = spend.remaining - spend.reconstruction_work - rounding_bound
            if plan.work <= fully_reserved:
                return _choose_global_doubled_cover(size, cut, plans, fully_reserved, spend)
        plan_rounding = _small_tight_rounding_work(plan.rounding_vertices)
        if plan_rounding is not None and plan.work + plan_rounding + spend.reconstruction_work <= spend.remaining:
            # This reserve only applies to the structured witness.
            return _choose_global_doubled_cover(size, None, plans, available, spend)
        integer = plan.integer_variant()

    before = spend.remaining
    probe_allowance = 0 if cut.upper is None else available - cut.upper
    integral = integer or _plan_integral_cover_from_matching(
        range(size),
        demands,
        maxima,
        available,
        spend,
        probe_allowance=probe_allowance,
        round_maximum=integer_variants and plans is not None,
    )
    available -= before - spend.remaining
    if integral is not None:
        return _choose_global_doubled_cover(size, None, (integral,), available, spend)

    # Do not displace the threshold cut on the strength of an incomplete
    # rounding reserve. Keep the structured route if the cut cannot fit.
    if plans is None or (
        cut.lower + _doubled_cut_source_neighbor_work(maxima, demands, source_degree, minimum_flow) <= spend.remaining
    ):
        return cut.solve(spend)
    return _choose_global_doubled_cover(size, None, plans, available, spend)


def _bounded_tight_rounding_work(demands: dict[tuple[int, int], int]) -> int | None:
    neighbors = _adjacency(tuple(demands))
    root = min(neighbors)
    if not (
        _consistent_rounding_parities(neighbors, demands, root) or _bounded_tight_rounding_blocks(neighbors, demands, root)
    ):
        return None
    return _matching_phase_work_bound(len(neighbors), len(demands))


def _small_tight_rounding_work(size: int | None) -> int | None:
    if size is None or size >= _COVER_WORK_LIMIT.bit_length():
        return None
    edges = size * (size - 1) // 2
    # Each search iteration removes at least one vertex on a path of
    # a binary search tree, and the cover-size search uses at most
    # size.bit_length() such searches. Sum edge charges across components.
    branch_work = edges * ((1 << (size + 1)) - 1) * size.bit_length()
    if branch_work > _COVER_WORK_LIMIT:
        return None
    return max(branch_work + edges, _matching_phase_work_bound(size, edges))


def _matching_phase_work_bound(size: int, edges: int) -> int:
    pairs = size // 2
    prefix = isqrt(pairs)
    # After prefix blocking phases, each remaining augmenting path uses
    # at least prefix+1 edges of a maximum matching, disjointly.
    phases = prefix + pairs // (prefix + 1)
    # Two scans of left adjacencies and three vertex passes per
    # successful phase. The final search needs only one edge scan.
    return phases * (3 * size + 2 * edges) + 3 * size + edges


def _consistent_rounding_parities(neighbors: dict[int, set[int]], demands: dict[tuple[int, int], int], root: int) -> bool:
    # The low bit tracks ordinary bipartite coloring. The high bit tracks
    # demand parity. On tight edges, xoring the demand labels with the
    # parities of the rounded-down counts also gives opposite colors.
    possible = 0b11
    colors = {root: 0}
    pending = [root]
    for vertex in pending:
        for other in neighbors[vertex]:
            parity = demands[min(vertex, other), max(vertex, other)] % 2
            color = colors[vertex] ^ (1 + 2 * parity)
            known = colors.get(other)
            if known is None:
                colors[other] = color
                pending.append(other)
            else:
                possible &= ~(known ^ color)
                if not possible:
                    return False
    return True


def _bounded_tight_rounding_blocks(neighbors: dict[int, set[int]], demands: dict[tuple[int, int], int], root: int) -> bool:
    # Each cycle lies in one block. If each block has bipartite tight
    # edges by either coloring, no odd tight cycle can cross blocks.
    bipartite_tight = True
    # Separately, a tight subgraph of a cactus is still a cactus and
    # its nonbipartite components take one charged pass.
    cactus = 2 * len(demands) <= 3 * (len(neighbors) - 1)
    for ancestor, edges in _biconnected_edge_blocks(neighbors, root):
        if len(edges) == 1:
            continue
        block = _adjacency(edges)
        cactus = cactus and all(len(adjacent) == 2 for adjacent in block.values())
        bipartite_tight = bipartite_tight and _consistent_rounding_parities(block, demands, ancestor)
        if not (cactus or bipartite_tight):
            return False
    return True


def _plan_global_doubled_components(
    reduced: dict[tuple[int, int], int],
    components: Sequence[Sequence[tuple[int, int]]],
    allowance: int,
    *,
    pendant_graph: _PendantFallbackAdjacency | None = None,
    cactus: _CactusTopology | None = None,
) -> list[_DoubledCoverPlan | None]:
    # Mixed routes can replace some of these alternatives with cheaper cuts.
    # Evaluate individual affordability and account for their sum when selecting a route.
    neighbors = None if pendant_graph is None else pendant_graph.neighbors
    leafless = pendant_graph is not None and pendant_graph.leafless
    return [
        _plan_normalized_doubled_component(
            component, reduced, allowance, neighbors=neighbors, cactus=cactus, leafless=leafless
        )
        for component in components
    ]


def _plan_normalized_doubled_component(
    component: Sequence[tuple[int, int]],
    demands: dict[tuple[int, int], int],
    allowance: int,
    *,
    neighbors: dict[int, set[int]] | None = None,
    cactus: _CactusTopology | None = None,
    leafless: bool = False,
) -> _DoubledCoverPlan | None:
    # An unrelated component's demands must not enlarge this search.
    # Rescaling an optimum preserves its doubled objective and feasibility.
    # Supplied neighbors cover the whole connected graph, whose
    # demands the global caller has already normalized.
    scale = 1 if neighbors is not None else gcd(*(demands[edge] for edge in component))
    if neighbors is None:
        neighbors = _adjacency(component)
    if scale == 1:
        return _plan_doubled_component(component, neighbors, demands, allowance, cactus=cactus, leafless=leafless)
    reduced = {edge: demands[edge] // scale for edge in component}
    plan = _plan_doubled_component(component, neighbors, reduced, allowance, cactus=cactus, leafless=leafless)
    if plan is None:
        return None

    def solve() -> dict[int, int]:
        return {vertex: scale * count for vertex, count in plan.solve().items()}

    # A normalized integer optimum cannot in general be rescaled.
    return _DoubledCoverPlan(plan.work, solve, plan.rounding_vertices if scale % 2 else 0)


def _choose_global_doubled_cover(
    size: int,
    cut: _DoubledCutRoute | None,
    plans: Sequence[_DoubledCoverPlan] | None,
    available: int,
    spend: _ProportionalCutWork,
) -> list[int] | None:
    if plans is None:
        # An exact cut needs no optional reserve when it is the only route.
        return cut.solve(spend) if cut is not None and cut.lower <= spend.remaining else None
    plan_work = sum(plan.work for plan in plans)
    if cut is not None and cut.lower < plan_work:
        if cut.upper is not None and cut.upper <= plan_work:
            return cut.solve(spend)
        trial = _try_reserved_doubled_cut(cut.solve, cut.lower, plan_work, available, spend)
        if trial is not None:
            return trial

    counts = [0] * size
    for plan in plans:
        for vertex, value in plan.run(spend).items():
            counts[vertex] = value
    return counts


def _plan_doubled_component(
    component: Sequence[tuple[int, int]],
    neighbors: dict[int, set[int]],
    demands: dict[tuple[int, int], int],
    allowance: int,
    *,
    cactus: _CactusTopology | None = None,
    leafless: bool = False,
) -> _DoubledCoverPlan | None:
    width = len(neighbors)
    if len(component) == width - 1:
        tree = _doubled_tree_plan(component, width, min(neighbors), demands)
        return tree if tree.work <= allowance else None
    # A connected pendant refusal already performed this vertex pass.
    if leafless or all(len(adjacent) > 1 for adjacent in neighbors.values()):
        plan = _plan_doubled_structured_core_cover(component, neighbors, demands, allowance, cactus=cactus)
    else:
        plan = _plan_doubled_cactus_cover(neighbors, len(component), demands, allowance, cactus=cactus)
        if plan is None:
            plan = _plan_doubled_leaf_core_cover(component, neighbors, demands, allowance)
    if plan is not None:
        return plan
    if _doubled_assignment_work(width) <= allowance:
        return _doubled_assignment_plan(component, neighbors, demands)
    return None


def _chart_row_core_size(neighbors: dict[int, set[int]]) -> int:
    degrees = {vertex: len(adjacent) for vertex, adjacent in neighbors.items()}
    leaves = deque(vertex for vertex, degree in degrees.items() if degree == 1)
    while leaves:
        leaf = leaves.popleft()
        degrees[leaf] = 0
        for neighbor in neighbors[leaf]:
            if degrees[neighbor]:
                degrees[neighbor] -= 1
                if degrees[neighbor] == 1:
                    leaves.append(neighbor)
    return sum(degree >= 2 for degree in degrees.values())


def _plan_doubled_leaf_core_cover(
    component: Sequence[tuple[int, int]],
    neighbors: dict[int, set[int]],
    demands: dict[tuple[int, int], int],
    allowance: int,
) -> _DoubledCoverPlan | None:
    allowance = min(allowance, _doubled_assignment_work(len(neighbors)) - 1)
    edges = len(component)
    rearms = max(demands[edge] for edge in component).bit_length() - 1
    heap_bits = (max(map(len, neighbors.values())) * (rearms + 1)).bit_length()
    # Degrees only decrease, so each vertex enters the leaf queue once.
    # A surviving alarm halves the residual. Each edge starts with two
    # entries and has at most two pushes per rearm; every pop uses one
    # of these entries. Each endpoint heap holds at most degree*(rearms+1).
    peel_work = 4 * edges + 2 * len(neighbors) + (4 * rearms + 2) * edges * heap_bits
    if peel_work > allowance:
        return None
    # The weighted residual has minimum degree two and lies inside the
    # original unweighted 2-core. Assignment work is superadditive in size.
    core_size = _chart_row_core_size(neighbors)
    work = peel_work + _doubled_assignment_work(core_size)
    if work > allowance:
        return None

    def solve() -> dict[int, int]:
        # The plan's work already includes peeling and every residual assignment.
        remaining, shifts = _peel_chart_row_demand_leaves(component, demands, neighbors, lambda _: None)
        counts = {vertex: 2 * value for vertex, value in shifts.items()}
        for core in _edge_components(tuple(remaining), order_edges=False):
            vertices = {vertex for edge in core for vertex in edge}
            cover = _doubled_assignment_plan(core, vertices, remaining).solve()
            for vertex, value in cover.items():
                counts[vertex] = counts.get(vertex, 0) + value
        return counts

    # A peeled coordinate contributes only an integer shift; only the
    # residual core can supply fractional vertices to tight rounding.
    return _DoubledCoverPlan(work, solve, core_size)


def _doubled_cut_parameters(size: int, reduced: dict[tuple[int, int], int]) -> tuple[list[int], int, int, int]:
    maxima = [0] * size
    source_degree = implications = minimum_flow = 0
    used: set[int] = set()
    for (i, j), demand in reduced.items():
        first, second = max(maxima[i], demand), max(maxima[j], demand)
        source_degree += first - maxima[i] + second - maxima[j]
        maxima[i], maxima[j] = first, second
        implications += 2 * demand
        if i not in used and j not in used:
            used.update((i, j))
            # A matching edge supplies one disjoint unit path per
            # threshold in each of its two orientations.
            minimum_flow += 2 * demand
    return maxima, source_degree, implications, minimum_flow


def _doubled_cut_minimum_work(source_degree: int, minimum_flow: int, arcs: int) -> int:
    # Source arcs have unit capacity. Each augmenting BFS and the final
    # BFS charge the fixed source degree before visiting another vertex.
    return arcs + (minimum_flow + 1) * source_degree


def _doubled_cut_source_neighbor_work(
    maxima: Sequence[int], demands: dict[tuple[int, int], int], source_degree: int, minimum_flow: int
) -> int:
    # For the right threshold k, every incidence of demand at least k
    # gives a distinct implication. Also count the reverse source arc
    # and the chain entries for preceding and following thresholds.
    incident = [[0] * (maximum + 1) for maximum in maxima]
    for (i, j), demand in demands.items():
        incident[i][demand] += 1
        incident[j][demand] += 1
    multiplicities: dict[int, int] = {}
    for counts in incident:
        maximum = len(counts) - 1
        covering = 0
        for k in range(maximum, 0, -1):
            covering += counts[k]
            degree = 1 + (k > 1) + (k < maximum) + covering
            multiplicities[degree] = multiplicities.get(degree, 0) + 1

    # Before augmentation a, BFS scans all S-a unsaturated source
    # neighbors before reaching a sink predecessor. The sum of the S-a
    # smallest degrees is a lower bound. In ascending rank j (1-based),
    # degree j occurs in min(F, S-j+1) such sums.
    work = 0
    remaining = source_degree
    for degree, count in sorted(multiplicities.items()):
        full = min(count, max(0, remaining - minimum_flow + 1))
        tail = count - full
        occurrences = full * minimum_flow + tail * (2 * (remaining - full) - tail + 1) // 2
        work += degree * occurrences
        remaining -= count
    return work


def _doubled_cut_row_cover(
    maxima: Sequence[int],
    reduced: dict[tuple[int, int], int],
    implications: int,
    spend: Callable[[int], None],
) -> list[int] | None:
    size = len(maxima)
    labels = [range(demand + 1) for demand in maxima] * 2
    left_indices = set(range(size))
    requirements = (
        (u, increase, size + v, demand - increase)
        for (i, j), demand in reduced.items()
        for u, v in ((i, j), (j, i))
        for increase in range(demand)
    )
    try:
        doubled = _minimum_threshold_cut_from_arcs(labels, left_indices, requirements, implications, spend)
    except _ThresholdCutArcLimit:
        # Admission includes chains and implications and charges no cut work on refusal.
        return None
    return [doubled[i] + doubled[size + i] for i in range(size)]


def _split_doubled_cut_inputs(
    size: int,
    reduced: dict[tuple[int, int], int],
    components: Sequence[Sequence[tuple[int, int]]],
) -> Iterator[tuple[list[int], dict[tuple[int, int], int]]]:
    component_of = [-1] * size
    for index, component in enumerate(components):
        for i, j in component:
            component_of[i] = component_of[j] = index

    vertices: list[list[int]] = [[] for _ in components]
    local_index = [0] * size
    for vertex, index in enumerate(component_of):
        if index >= 0:
            local_index[vertex] = len(vertices[index])
            vertices[index].append(vertex)

    demands: list[dict[tuple[int, int], int]] = [{} for _ in components]
    # Keep the global insertion order of requirements and the relative
    # order of vertices, which determine the residual BFS tie choices.
    for (i, j), demand in reduced.items():
        demands[component_of[i]][local_index[i], local_index[j]] = demand
    return zip(vertices, demands, strict=True)


class _DoubledCutComponent(NamedTuple):
    vertices: list[int]
    demands: dict[tuple[int, int], int]
    maxima: list[int]
    implications: int
    scale: int

    def solve(self, spend: Callable[[int], None]) -> list[int] | None:
        return _doubled_cut_row_cover(self.maxima, self.demands, self.implications, spend)

    def store(self, doubled: list[int], counts: list[int]) -> None:
        for vertex, value in zip(self.vertices, doubled, strict=True):
            counts[vertex] = value * self.scale


class _SplitDoubledCoverPlan(NamedTuple):
    lower: int
    upper: int | None
    plan: _DoubledCoverPlan | _DoubledCutComponent


def _plan_split_doubled_cut_row_cover(
    size: int,
    reduced: dict[tuple[int, int], int],
    components: Sequence[Sequence[tuple[int, int]]],
    *,
    alternatives: Sequence[_DoubledCoverPlan | None] | None = None,
    allowance: int | None = None,
) -> _DoubledCutRoute | None:
    cuts = _split_doubled_component_cuts(size, reduced, components)
    return _combine_split_doubled_cover_routes(size, cuts, alternatives, allowance)


def _split_doubled_component_cuts(
    size: int, reduced: dict[tuple[int, int], int], components: Sequence[Sequence[tuple[int, int]]]
) -> list[_SplitDoubledCoverPlan | None]:
    return [
        _plan_split_component_cut(vertices, demands)
        for vertices, demands in _split_doubled_cut_inputs(size, reduced, components)
    ]


def _reserve_split_rounding(
    cuts: Sequence[_SplitDoubledCoverPlan | None],
    alternatives: list[_DoubledCoverPlan | None],
    available: int,
    spend: _ProportionalCutWork,
    *,
    integer_variants: bool,
) -> int:
    # A speculative matching must leave a complete cut route affordable.
    # If a cut has no certified upper bound, use only linear certificates.
    cut_bounds = [cut.upper for cut in cuts if cut is not None and cut.upper is not None]
    cut_reserve = sum(cut_bounds) if len(cut_bounds) == len(cuts) else available
    spend.round_separately = False
    for i, (cut, alternative) in enumerate(zip(cuts, alternatives, strict=True)):
        integer = alternative.integer_variant() if alternative is not None else None
        if integer is not None:
            alternatives[i] = integer
            continue
        if cut is None or alternative is None:
            continue
        cheaper = alternative.work < cut.lower
        component = cut.plan
        assert isinstance(component, _DoubledCutComponent)
        if component.scale % 2 == 0:
            continue
        rounding = _bounded_tight_rounding_work(component.demands)
        local_rounding = _small_tight_rounding_work(alternative.rounding_vertices)
        if local_rounding is not None:
            rounding = local_rounding if rounding is None else min(rounding, local_rounding)
        if rounding is not None and alternative.work + rounding <= available:
            reserve = 0 if cheaper else rounding
            available -= reserve
            # Each certified component pays for its own matching phases.
            spend.round_separately |= reserve > 0
            continue
        before = spend.remaining
        integral = _plan_integral_cover_from_matching(
            component.vertices,
            component.demands,
            component.maxima,
            available,
            spend,
            scale=component.scale,
            probe_allowance=0 if cheaper else available - cut_reserve,
            round_maximum=integer_variants,
        )
        available -= before - spend.remaining
        if integral is not None and (not cheaper or integral.work <= alternative.work):
            alternatives[i] = integral
            continue
        if cheaper:
            continue
        # The incomplete first-phase estimate cannot authorize this
        # replacement. Retain the alternative if the cut is impossible.
        _, source, _, flow = _doubled_cut_parameters(len(component.vertices), component.demands)
        extra = _doubled_cut_source_neighbor_work(component.maxima, component.demands, source, flow)
        if cut.lower + extra <= spend.remaining:
            alternatives[i] = None
    return available


def _plan_integral_cover_from_matching(
    vertices: Sequence[int],
    demands: dict[tuple[int, int], int],
    maxima: Sequence[int],
    available: int,
    spend: _ProportionalCutWork,
    *,
    scale: int = 1,
    probe_allowance: int = 0,
    round_maximum: bool = False,
) -> _DoubledCoverPlan | None:
    work = 2 * len(maxima) + len(demands)
    odd = tuple(i for i, label in enumerate(maxima) if scale % 2 and label % 2)
    round_work = 0
    if odd:
        if not round_maximum:
            return None
        bound = _small_tight_rounding_work(len(odd))
        if bound is None:
            return None
        round_work = bound
        work += len(maxima) + len(demands) + 2 * len(odd) + round_work
        # Use only the linear optimality certificates before paying for rounding.
        probe_allowance = 0
    if work > available:
        return None
    active = sum(label > 0 for label in maxima)

    # Half the largest incident demand at each vertex is feasible.
    # A matching of tight edges covering all active vertices certifies equality.
    partners = [-1] * len(maxima)
    matched = 0
    for (i, j), demand in demands.items():
        if partners[i] < 0 and partners[j] < 0 and maxima[i] + maxima[j] == 2 * demand:
            partners[i], partners[j] = j, i
            matched += 2
    if matched != active:
        # Linear tight-support checks are part of the component preparation.
        # A general matching search needs a separate, fully charged reserve.
        work += len(maxima) + 5 * len(demands)
        if work > available or not _tight_support_certifies_maximum_cover(
            demands, maxima, active, partners, min(probe_allowance, available - work), spend
        ):
            return None

    def solve() -> dict[int, int]:
        labels = (
            _round_certified_maximum_labels(demands, maxima, odd, scale, round_work)
            if odd
            else (scale * label for label in maxima)
        )
        return dict(zip(vertices, labels, strict=True))

    return _DoubledCoverPlan(work, solve, 0)


def _round_certified_maximum_labels(
    demands: dict[tuple[int, int], int], maxima: Sequence[int], odd: Sequence[int], scale: int, allowance: int
) -> list[int]:
    # Both endpoints must have odd doubled labels and attain their
    # shared demand for flooring to introduce a one-row deficit.
    indices = {i: index for index, i in enumerate(odd)}
    tight = [
        (indices[i], indices[j])
        for (i, j), demand in demands.items()
        if i in indices and j in indices and maxima[i] == maxima[j] == demand
    ]
    offsets = _minimum_tight_edge_cover(len(odd), tight, _ProportionalCutWork(allowance))
    labels = [2 * (scale * maximum // 2) for maximum in maxima]
    for i, offset in zip(odd, offsets, strict=True):
        labels[i] += 2 * (offset - 1)
    return labels


def _tight_support_certifies_maximum_cover(
    demands: dict[tuple[int, int], int],
    maxima: Sequence[int],
    active: int,
    partners: list[int],
    probe_allowance: int,
    spend: _ProportionalCutWork,
) -> bool:
    neighbors: list[list[int]] = [[] for _ in maxima]
    for (i, j), demand in demands.items():
        if maxima[i] + maxima[j] == 2 * demand:
            neighbors[i].append(j)
            neighbors[j].append(i)
    left = [i for i, row in enumerate(neighbors) if row]
    if len(left) != active:
        return False
    # The degree-two components are cycles. Half of each cycle
    # inequality, summed around the cycle, attains the same bound.
    if all(len(neighbors[i]) == 2 for i in left):
        return True
    if _complete_tight_matching_with_triangles(neighbors, left, partners):
        return True
    return (
        probe_allowance > 0
        and not _has_unbalanced_tight_component(neighbors, left)
        and _has_perfect_tight_double(neighbors, left, probe_allowance, spend)
    )


def _complete_tight_matching_with_triangles(
    neighbors: Sequence[Sequence[int]], active: Sequence[int], partners: list[int]
) -> bool:
    # Unmatched vertices form an independent set in the tight graph.
    # Cover each with an unused matched edge and two incident tight
    # edges. Assigning one-half to each triangle edge and one to each
    # remaining matched edge gives a feasible objective lower bound.
    unmatched = [i for i in active if partners[i] < 0]
    for vertex in unmatched:
        adjacent = set(neighbors[vertex])
        for first in neighbors[vertex]:
            second = partners[first]
            if second in adjacent:
                partners[first] = partners[second] = -1
                break
        else:
            return False
    return True


def _has_unbalanced_tight_component(neighbors: Sequence[Sequence[int]], active: Sequence[int]) -> bool:
    colors = [0] * len(neighbors)
    for root in active:
        if colors[root]:
            continue
        colors[root] = 1
        pending = [root]
        balance = 0
        bipartite = True
        while pending:
            vertex = pending.pop()
            color = colors[vertex]
            balance += color
            for other in neighbors[vertex]:
                if not colors[other]:
                    colors[other] = -color
                    pending.append(other)
                elif colors[other] == color:
                    bipartite = False
        if bipartite and balance:
            # Either side of the larger class in the double has too
            # few neighbors to be saturated.
            return True
    return False


def _has_perfect_tight_double(
    neighbors: Sequence[Sequence[int]], left: Sequence[int], available: int, spend: _ProportionalCutWork
) -> bool:
    width = len(neighbors)
    edges = sum(map(len, neighbors))
    preparation = 4 * width + edges
    bound = preparation + _matching_phase_work_bound(2 * width, edges)
    if bound > min(available, spend.remaining):
        return False

    spend(preparation)
    doubled = [[width + j for j in row] for row in neighbors]
    doubled.extend([] for _ in neighbors)
    # In a perfect matching of the double, each original vertex appears
    # twice. Half the sum of the matched tight inequalities is a lower
    # bound attained by the candidate. Odd tight cycles are allowed.
    return len(_matching_cover(left, doubled, [-1] * (2 * width), spend)) == len(left)


def _combine_split_doubled_cover_routes(
    size: int,
    cuts: Sequence[_SplitDoubledCoverPlan | None],
    alternatives: Sequence[_DoubledCoverPlan | None] | None,
    allowance: int | None,
) -> _DoubledCutRoute | None:
    plans: list[_SplitDoubledCoverPlan] = []
    bounded: list[_SplitDoubledCoverPlan] = []
    for index, cut in enumerate(cuts):
        alternative = alternatives[index] if alternatives is not None else None
        fallback = None if alternative is None else _SplitDoubledCoverPlan(alternative.work, alternative.work, alternative)
        plan = fallback if cut is None or (fallback is not None and fallback.lower < cut.lower) else cut
        if plan is None:
            return None
        plans.append(plan)
        if allowance is not None:
            # A lower cut bound does not guarantee a cheaper solve.
            preferred = (
                fallback
                if cut is None or (fallback is not None and (cut.upper is None or fallback.lower < cut.upper))
                else cut
            )
            assert preferred is not None
            bounded.append(preferred)

    upper = _split_doubled_cover_upper(plans)
    if allowance is not None:
        bounded_upper = _split_doubled_cover_upper(bounded)
        if bounded_upper is not None and bounded_upper <= allowance:
            if upper is None or bounded_upper < upper:
                plans, upper = bounded, bounded_upper
        elif any(plan is not other for plan, other in zip(plans, bounded, strict=True)):
            return _DoubledCutRoute(
                sum(plan.lower for plan in plans),
                None,
                partial(_solve_deferred_split_doubled_cover, size, plans, bounded, allowance),
            )
    return _DoubledCutRoute(
        sum(plan.lower for plan in plans), upper, partial(_solve_split_doubled_cover, size, [plan.plan for plan in plans])
    )


def _plan_split_component_cut(vertices: list[int], demands: dict[tuple[int, int], int]) -> _SplitDoubledCoverPlan | None:
    # Scaling all demands and doubled labels within a component by the
    # same factor preserves feasibility and scales its optimal objective.
    scale = gcd(*demands.values())
    if scale > 1:
        demands = {edge: demand // scale for edge, demand in demands.items()}
    maxima, source_degree, implications, minimum_flow = _doubled_cut_parameters(len(vertices), demands)
    arcs = _threshold_cut_arc_allowance(2 * source_degree, implications)
    if arcs is None:
        return None
    return _SplitDoubledCoverPlan(
        _doubled_cut_minimum_work(source_degree, minimum_flow, arcs),
        _unit_threshold_cut_work_upper_bound(source_degree, arcs),
        _DoubledCutComponent(vertices, demands, maxima, implications, scale),
    )


def _split_doubled_cover_upper(plans: Sequence[_SplitDoubledCoverPlan]) -> int | None:
    total = 0
    for plan in plans:
        if plan.upper is None:
            return None
        total += plan.upper
    return total


def _solve_split_doubled_cover(
    size: int, plans: Sequence[_DoubledCoverPlan | _DoubledCutComponent], spend: Callable[[int], None]
) -> list[int]:
    # With equal labels, a component's barrier stays positive during its
    # unit augmentations. The global BFS restricted to that component follows
    # the same paths, and each successful global search scans at least the arcs
    # in the local search. The final global search covers all components.
    counts = [0] * size
    for plan in plans:
        if isinstance(plan, _DoubledCoverPlan):
            for vertex, value in plan.run(spend).items():
                counts[vertex] = value
        else:
            doubled = plan.solve(spend)
            assert doubled is not None
            plan.store(doubled, counts)
    return counts


def _solve_deferred_split_doubled_cover(
    size: int,
    plans: Sequence[_SplitDoubledCoverPlan],
    bounded: Sequence[_SplitDoubledCoverPlan],
    allowance: int,
    spend: Callable[[int], None],
) -> list[int]:
    if not isinstance(spend, _ProportionalCutWork):
        return _solve_split_doubled_cover(size, [plan.plan for plan in plans], spend)

    required: list[_DoubledCoverPlan | _DoubledCutComponent] = []
    optional: list[tuple[_DoubledCutComponent, int, _DoubledCoverPlan]] = []
    for plan, preferred in zip(plans, bounded, strict=True):
        if isinstance(plan.plan, _DoubledCutComponent) and isinstance(preferred.plan, _DoubledCoverPlan):
            optional.append((plan.plan, plan.lower, preferred.plan))
        else:
            required.append(preferred.plan)

    # Use the actual cost of every required route before considering
    # speculative cuts. The reserved downstream work excludes these solves.
    downstream = spend.remaining - allowance
    counts = _solve_split_doubled_cover(size, required, spend)
    fallback_work = sum(plan.work for _, _, plan in optional)
    for cut, lower, fallback in optional:
        available = spend.remaining - downstream
        fallback_work -= fallback.work
        if fallback.work + fallback_work <= available:
            doubled = _try_reserved_doubled_cut(cut.solve, lower, fallback.work, available - fallback_work, spend)
        else:
            # The known fallbacks cannot all fit. Use the cheaper cut
            # lower bound without spending work on two routes.
            doubled = cut.solve(spend)
        if doubled is not None:
            cut.store(doubled, counts)
        else:
            for vertex, value in fallback.run(spend).items():
                counts[vertex] = value
    return counts


def _local_doubled_cut_order_work(width: int, edges: int) -> int:
    return width * width.bit_length() + edges * edges.bit_length()


def _ordered_doubled_cut_row_cover(
    vertices: Sequence[int],
    maxima: Sequence[int],
    reduced: dict[tuple[int, int], int],
    implications: int,
    spend: Callable[[int], None],
) -> list[int] | None:
    spend(_local_doubled_cut_order_work(len(vertices), len(reduced)))
    order = sorted(range(len(vertices)), key=vertices.__getitem__)
    new_index = [0] * len(vertices)
    for i, old_index in enumerate(order):
        new_index[old_index] = i
    # Restore the previous local BFS order only for a cut that actually runs.
    ordered = dict(
        sorted(
            ((min(new_index[i], new_index[j]), max(new_index[i], new_index[j])), demand) for (i, j), demand in reduced.items()
        )
    )
    doubled = _doubled_cut_row_cover([maxima[i] for i in order], ordered, implications, spend)
    if doubled is None:
        return None
    result = [0] * len(vertices)
    for i, value in zip(order, doubled, strict=True):
        result[i] = value
    return result


class _OrderedDoubledCut(NamedTuple):
    vertices: list[int]
    scale: int
    route: _DoubledCutRoute

    def run(self, fallback_work: int, spend: Callable[[int], None], pending_work: int) -> dict[int, int] | None:
        lower, upper, solve = self.route
        if isinstance(spend, _ProportionalCutWork):
            available = spend.remaining - spend.reconstruction_work - spend.rounding_work - pending_work
            if fallback_work <= available and (upper is None or upper > fallback_work):
                values = _try_reserved_doubled_cut(solve, lower, fallback_work, available, spend)
                return self.rescale(values)
        return self.rescale(solve(spend))

    def rescale(self, values: list[int] | None) -> dict[int, int] | None:
        if values is None:
            return None
        return {vertex: self.scale * value for vertex, value in zip(self.vertices, values, strict=True)}


def _plan_ordered_doubled_cut(
    component: Sequence[tuple[int, int]],
    neighbors: dict[int, set[int]],
    demands: dict[tuple[int, int], int],
    label_limit: int,
) -> _OrderedDoubledCut | None:
    if not label_limit:
        return None
    # Unrelated demand scales cannot change which solver a component uses.
    scale = gcd(*(demands[edge] for edge in component))
    if max(demands[edge] for edge in component) > label_limit * scale:
        return None
    vertices = list(neighbors)
    indices = {vertex: i for i, vertex in enumerate(vertices)}
    reduced = {(indices[i], indices[j]): demands[i, j] // scale for i, j in component}
    maxima, source_degree, implications, minimum_flow = _doubled_cut_parameters(len(vertices), reduced)
    arcs = _threshold_cut_arc_allowance(2 * source_degree, implications)
    if arcs is None:
        return None
    order_work = _local_doubled_cut_order_work(len(vertices), len(reduced))
    lower = order_work + _doubled_cut_minimum_work(source_degree, minimum_flow, arcs)
    upper = _unit_threshold_cut_work_upper_bound(source_degree, arcs)
    solve = partial(_ordered_doubled_cut_row_cover, vertices, maxima, reduced, implications)
    return _OrderedDoubledCut(vertices, scale, _DoubledCutRoute(lower, None if upper is None else upper + order_work, solve))


def _try_reserved_doubled_cut(
    solve: Callable[[Callable[[int], None]], list[int] | None],
    lower: int,
    fallback_work: int,
    available: int,
    spend: _ProportionalCutWork,
) -> list[int] | None:
    # Reserve the complete fallback. Spend at most half the slack on a
    # trial so that an overrun leaves additional work for rounding.
    allowance = min(fallback_work, (available - fallback_work) // 2)
    if lower > allowance:
        return None

    def charge_trial(units: int) -> None:
        nonlocal allowance
        if units > allowance:
            raise _RobustSpecializationUnavailable("The proportional block cut exceeds its trial work limit.")
        allowance -= units
        spend(units)

    try:
        return solve(charge_trial)
    except _RobustSpecializationUnavailable:
        return None


def _doubled_row_cover_preparation(size: int, edges: int) -> int:
    return size + 2 * edges


def _doubled_row_cover_rounding_work(size: int, edges: int) -> int:
    return 3 * size + 2 * edges


def _weighted_doubled_row_cover(
    size: int,
    demands: dict[tuple[int, int], int],
    spend: Callable[[int], None],
    *,
    label_limit: int = 0,
    components: _DemandComponents | None = None,
    cactus: _CactusTopology | None = None,
    prepared: bool = False,
    ordered_neighbors: dict[int, set[int]] | None = None,
) -> list[int]:
    if not prepared:
        spend(_doubled_row_cover_preparation(size, len(demands)))
    increments_twice = [0] * size
    if components is None:
        components = tuple(_edge_components(tuple(demands), order_edges=False))
    fallbacks: Sequence[_DoubledCoverPlan | None] = [None] * len(components)
    if isinstance(spend, _ProportionalCutWork):
        available = spend.remaining - spend.reconstruction_work - spend.rounding_work
        shared = _PendantFallbackAdjacency(ordered_neighbors, 0) if ordered_neighbors is not None else None
        fallbacks = _plan_global_doubled_components(demands, components, available, pendant_graph=shared, cactus=cactus)

    # Settle components without a known fallback first. Their actual
    # charge determines which optional cuts can reserve all later plans.
    required, optional = [], []
    for component, plan in zip(components, fallbacks, strict=True):
        if plan is None:
            required.append((component, None, 2 * len(component)))
        else:
            optional.append((component, plan, plan.work))
    routes = [*required, *optional]
    pending_work = sum(reserve for _, _, reserve in routes)
    for component, plan, reserve in routes:
        pending_work -= reserve
        cover = _doubled_component_row_cover(
            component,
            demands,
            spend,
            label_limit=label_limit,
            pending_work=pending_work,
            fallback=plan,
            cactus=cactus,
            ordered_neighbors=ordered_neighbors,
        )
        for vertex, value in cover.items():
            increments_twice[vertex] = value
    return increments_twice


def _doubled_component_row_cover(
    component: tuple[tuple[int, int], ...],
    demands: dict[tuple[int, int], int],
    spend: Callable[[int], None],
    *,
    label_limit: int = 0,
    pending_work: int = 0,
    fallback: _DoubledCoverPlan | None = None,
    cactus: _CactusTopology | None = None,
    ordered_neighbors: dict[int, set[int]] | None = None,
) -> dict[int, int]:
    active = {vertex for edge in component for vertex in edge}
    width, root = len(active), min(active)
    if len(component) == width - 1:
        plan = fallback if fallback is not None else _doubled_tree_plan(component, width, root, demands)
        return plan.run(spend)
    neighbors = ordered_neighbors if ordered_neighbors is not None else _adjacency(component)
    leafless = all(len(adjacent) > 1 for adjacent in neighbors.values())
    cover = _try_doubled_component_cover(
        component,
        neighbors,
        demands,
        spend,
        leafless=leafless,
        label_limit=label_limit,
        pending_work=pending_work,
        fallback=fallback,
        cactus=cactus,
    )
    if cover is not None:
        return cover
    if fallback is not None:
        return fallback.run(spend)
    if leafless:
        return _doubled_assignment_core_cover(component, neighbors, demands, spend)
    remaining, shifts = _peel_chart_row_demand_leaves(component, demands, neighbors, spend)
    counts = {vertex: 2 * value for vertex, value in shifts.items()}
    pending_core_edges = len(remaining)
    for core in _edge_components(tuple(remaining), order_edges=False):
        pending_core_edges -= len(core)
        cover = _doubled_core_row_cover(
            core, remaining, spend, label_limit=label_limit, pending_work=pending_work + 2 * pending_core_edges
        )
        for vertex, value in cover.items():
            counts[vertex] = counts.get(vertex, 0) + value
    return counts


def _try_doubled_component_cover(
    component: Sequence[tuple[int, int]],
    neighbors: dict[int, set[int]],
    demands: dict[tuple[int, int], int],
    spend: Callable[[int], None],
    *,
    leafless: bool,
    label_limit: int,
    pending_work: int,
    fallback: _DoubledCoverPlan | None = None,
    cactus: _CactusTopology | None = None,
) -> dict[int, int] | None:
    if leafless and len(component) == len(neighbors):
        cut = None
    else:
        cut = _plan_ordered_doubled_cut(component, neighbors, demands, label_limit)
    if cut is None:
        return (
            None
            if fallback is not None
            else _try_doubled_component_structure(component, neighbors, demands, spend, leafless, None, cactus=cactus)
        )

    cut_work = cut.route.lower
    if fallback is not None:
        # The caller already reserved this plan and every later solve.
        return cut.run(fallback.work, spend, pending_work) if cut_work < fallback.work else None

    work_limit = min(cut_work, spend.remaining) if isinstance(spend, _ProportionalCutWork) else cut_work
    structured = _try_doubled_component_structure(component, neighbors, demands, spend, leafless, work_limit, cactus=cactus)
    if structured is not None:
        return structured
    if not leafless or work_limit < cut_work:
        # Peel first and choose again using the remaining core.
        return None
    assignment_work = _doubled_assignment_work(len(neighbors))
    if assignment_work < cut_work:
        return _doubled_assignment_core_cover(component, neighbors, demands, spend)
    return cut.run(assignment_work, spend, pending_work)


def _try_doubled_component_structure(
    component: Sequence[tuple[int, int]],
    neighbors: dict[int, set[int]],
    demands: dict[tuple[int, int], int],
    spend: Callable[[int], None],
    leafless: bool,
    work_limit: int | None,
    *,
    cactus: _CactusTopology | None = None,
) -> dict[int, int] | None:
    if leafless:
        return _try_doubled_structured_core_cover(component, neighbors, demands, spend, work_limit=work_limit, cactus=cactus)
    # Before a cut, check unicyclic components as well. Without a cut
    # candidate, a single cycle with attached leaves can use peeling.
    if len(component) > len(neighbors) or work_limit is not None:
        plan = _plan_doubled_cactus_cover(neighbors, len(component), demands, work_limit, cactus=cactus)
        return None if plan is None else plan.run(spend)
    return None


def _doubled_core_row_cover(
    core: Sequence[tuple[int, int]],
    demands: dict[tuple[int, int], int],
    spend: Callable[[int], None],
    *,
    label_limit: int,
    pending_work: int,
) -> dict[int, int]:
    neighbors = _adjacency(core)
    cover = _try_doubled_component_cover(
        core, neighbors, demands, spend, leafless=True, label_limit=label_limit, pending_work=pending_work
    )
    if cover is not None:
        return cover
    return _doubled_assignment_core_cover(core, neighbors, demands, spend)


def _try_doubled_structured_core_cover(
    core: Sequence[tuple[int, int]],
    neighbors: dict[int, set[int]],
    demands: dict[tuple[int, int], int],
    spend: Callable[[int], None],
    *,
    work_limit: int | None = None,
    cactus: _CactusTopology | None = None,
) -> dict[int, int] | None:
    plan = _plan_doubled_structured_core_cover(core, neighbors, demands, work_limit, cactus=cactus)
    return None if plan is None else plan.run(spend)


def _plan_doubled_structured_core_cover(
    core: Sequence[tuple[int, int]],
    neighbors: dict[int, set[int]],
    demands: dict[tuple[int, int], int],
    work_limit: int | None,
    *,
    cactus: _CactusTopology | None = None,
) -> _DoubledCoverPlan | None:
    width = len(neighbors)
    assignment_work = _doubled_assignment_work(width)
    # A connected leafless graph with as many edges as vertices is a cycle.
    if len(core) == width:
        cycle_work = width * (12 if width % 2 else 20)
        # On every simple cycle (width >= 3), this work is below full assignment.
        if work_limit is not None and cycle_work > work_limit:
            return None
        return _DoubledCoverPlan(cycle_work, partial(_doubled_simple_cycle_cover, neighbors, min(neighbors), demands))
    maximum = min(work_limit, assignment_work - 1) if work_limit is not None else assignment_work - 1
    if 16 * len(core) > maximum:
        return None
    plan = _plan_doubled_cactus_cover(neighbors, len(core), demands, maximum, cactus=cactus)
    if plan is not None:
        return plan
    paths = _theta_paths(neighbors)
    if paths is not None:
        first = _theta_endpoint_demand(paths, demands, 0, 1)
        last = _theta_endpoint_demand(paths, demands, -1, -2)
        upper = 2 * min(first, last)
        steps = min(upper.bit_length(), (2 * len(paths) + 1).bit_length() + 5)
        theta_work = 16 * len(core) + 6 * len(paths) * (1 + 2 * steps)
        if theta_work <= maximum:
            if last < first:
                paths = [path[::-1] for path in paths]
            return _DoubledCoverPlan(theta_work, partial(_doubled_theta_cover, paths, demands, upper))
    return _plan_doubled_root_forest_cover(neighbors, len(core), demands, maximum)


def _doubled_tree_plan(
    component: Sequence[tuple[int, int]], width: int, root: int, demands: dict[tuple[int, int], int]
) -> _DoubledCoverPlan:
    def solve() -> dict[int, int]:
        return {vertex: 2 * value for vertex, value in _tree_row_cover(component, demands, root).items()}

    return _DoubledCoverPlan(8 * width, solve, 0)


def _doubled_assignment_work(width: int) -> int:
    return width * (width + 1) ** 2


def _doubled_assignment_core_cover(
    core: Sequence[tuple[int, int]],
    vertices: Collection[int],
    demands: dict[tuple[int, int], int],
    spend: Callable[[int], None],
) -> dict[int, int]:
    return _doubled_assignment_plan(core, vertices, demands).run(spend)


def _doubled_assignment_plan(
    core: Sequence[tuple[int, int]], vertices: Collection[int], demands: dict[tuple[int, int], int]
) -> _DoubledCoverPlan:
    def solve() -> dict[int, int]:
        active = sorted(vertices)
        largest = max(demands[edge] for edge in core)
        labels = _weighted_doubled_component(active, demands, largest)
        return dict(zip(active, labels, strict=True))

    return _DoubledCoverPlan(_doubled_assignment_work(len(vertices)), solve, len(vertices))


def _doubled_cactus_plan_work(width: int, edges: int, work_limit: int | None) -> int | None:
    work = 48 * edges
    if 2 * edges > 3 * (width - 1) or work >= _doubled_assignment_work(width):
        return None
    return None if work_limit is not None and work > work_limit else work


def _plan_doubled_cactus_cover(
    neighbors: dict[int, set[int]],
    edges: int,
    demands: dict[tuple[int, int], int],
    work_limit: int | None,
    *,
    cactus: _CactusTopology | None = None,
) -> _DoubledCoverPlan | None:
    work = _doubled_cactus_plan_work(len(neighbors), edges, work_limit)
    if work is None:
        return None
    blocks = _rooted_cactus_blocks(neighbors, min(neighbors)) if cactus is None else cactus.blocks
    if blocks is None:
        return None
    return _DoubledCoverPlan(work, partial(_cactus_row_cover, blocks, demands, 2))


def _doubled_simple_cycle_cover(
    neighbors: dict[int, set[int]], root: int, demands: dict[tuple[int, int], int]
) -> dict[int, int]:
    order = _ordered_cycle(neighbors, root)
    weights = _cycle_edge_demands(order, demands, 2)
    counts = _odd_cycle_row_cover(weights) if len(weights) % 2 else _even_cycle_row_cover(weights)
    return dict(zip(order, counts, strict=True))


def _cycle_edge_demands(order: Sequence[int], demands: dict[tuple[int, int], int], scale: int) -> tuple[int, ...]:
    return tuple(scale * demands[min(i, j), max(i, j)] for i, j in zip(order, (*order[1:], order[0]), strict=True))


def _theta_paths(neighbors: dict[int, set[int]]) -> list[tuple[int, ...]] | None:
    hubs = [vertex for vertex, adjacent in neighbors.items() if len(adjacent) > 2]
    if len(hubs) != 2:
        return None
    left, right = sorted(hubs)
    if len(neighbors[left]) != len(neighbors[right]):
        return None
    internal: set[int] = set()
    paths: list[tuple[int, ...]] = []
    for first in neighbors[left]:
        order = [left]
        previous, current = left, first
        while current != right:
            if current == left or current in internal:
                return None
            internal.add(current)
            order.append(current)
            following = next(vertex for vertex in neighbors[current] if vertex != previous)
            previous, current = current, following
        paths.append((*order, right))
    return paths if len(internal) == len(neighbors) - 2 else None


def _theta_endpoint_demand(
    paths: Sequence[tuple[int, ...]], demands: dict[tuple[int, int], int], endpoint: int, adjacent: int
) -> int:
    terminal_edges = ((path[endpoint], path[adjacent]) for path in paths)
    return max(demands[min(i, j), max(i, j)] for i, j in terminal_edges)


def _doubled_theta_cover(paths: Sequence[tuple[int, ...]], demands: dict[tuple[int, int], int], upper: int) -> dict[int, int]:
    weights = [tuple(2 * demands[min(i, j), max(i, j)] for i, j in zip(path, path[1:], strict=False)) for path in paths]
    lower = 0
    direct = max((path[0] for path in weights if len(path) == 1), default=0)
    profiles = [_theta_path_terms(path) for path in weights if len(path) > 1]

    def minimum(left: int) -> tuple[int, int]:
        right = max(0, direct - left)
        total = left
        for profile in profiles:
            without_right, with_right = _theta_path_hinges(profile, left)
            total += without_right
            right = max(right, with_right - without_right)
        return total + right, right

    if (2 * len(paths) + 1).bit_length() + 5 < upper.bit_length():
        left = _theta_breakpoint_minimum(profiles, direct, upper, minimum)
    else:
        while lower < upper:
            middle = (lower + upper) // 2
            if minimum(middle)[0] <= minimum(middle + 1)[0]:
                upper = middle
            else:
                lower = middle + 1
        left = lower
    _, right = minimum(left)
    counts = {paths[0][0]: left, paths[0][-1]: right}
    for path, edge_demands in zip(paths, weights, strict=True):
        counts.update(zip(path[1:-1], _theta_path_interior(edge_demands, left, right), strict=True))
    return counts


def _theta_path_hinges(profile: tuple[int, int, int, int | None], left: int) -> tuple[int, int]:
    constant, a, b, both = profile
    return max(constant, a - left), b if both is None else max(b, both - left)


def _theta_breakpoint_minimum(
    profiles: Sequence[tuple[int, int, int, int | None]],
    direct: int,
    upper: int,
    minimum: Callable[[int], tuple[int, int]],
) -> int:
    knots = [0, upper]
    for constant, a, b, both in profiles:
        if 0 < a - constant < upper:
            knots.append(a - constant)
        if both is not None and 0 < both - b < upper:
            knots.append(both - b)
    order = sorted(knots)
    low, high = 0, len(order) - 1
    while low < high:
        middle = (low + high) // 2
        left = order[middle]
        if minimum(left)[0] <= minimum(left + 1)[0]:
            high = middle
        else:
            low = middle + 1
    if low == 0:
        return 0

    start, stop = order[low - 1], order[low]
    # Each threshold is affine on this interval. For each slope, only
    # its largest value at the start can contribute to the envelope.
    heights = {0: 0, -1: direct - start}
    for profile in profiles:
        base, shifted = _theta_path_hinges(profile, start)
        next_base, next_shifted = _theta_path_hinges(profile, start + 1)
        height = shifted - base
        slope = next_shifted - next_base - height
        heights[slope] = max(height, heights.get(slope, height))
    candidates = {start, stop}
    for (slope_a, height_a), (slope_b, height_b) in combinations(heights.items(), 2):
        cross = (height_b - height_a) // (slope_a - slope_b)
        candidates.update(start + offset for offset in (cross, cross + 1) if 0 < offset < stop - start)
    return min(candidates, key=lambda left: (minimum(left)[0], left))


def _theta_path_terms(weights: tuple[int, ...]) -> tuple[int, int, int, int | None]:
    if len(weights) == 2:
        return 0, weights[0], weights[1], None
    return (
        _maximum_path_matching(weights[1:-1])[0],
        weights[0] + _maximum_path_matching(weights[2:-1])[0],
        weights[-1] + _maximum_path_matching(weights[1:-2])[0],
        weights[0] + weights[-1] + _maximum_path_matching(weights[2:-2])[0],
    )


def _theta_path_interior(weights: tuple[int, ...], left: int, right: int) -> tuple[int, ...]:
    if len(weights) == 1:
        return ()
    first, last = max(0, weights[0] - left), max(0, weights[-1] - right)
    if len(weights) == 2:
        return (max(first, last),)
    adjusted = (first, *weights[1:-1], last)
    return tuple(_cycle_path_cover(adjusted, 0)[1:])


def _plan_doubled_root_forest_cover(
    neighbors: dict[int, set[int]],
    edges: int,
    demands: dict[tuple[int, int], int],
    work_limit: int,
) -> _DoubledCoverPlan | None:
    # After ruling out a simple cycle, deleting a vertex must
    # drop the edge count to at most n - 2.
    # The excess over degree two bounds this search to two candidates.
    min_degree = edges - len(neighbors) + 2
    for root, adjacent in neighbors.items():
        if len(adjacent) < min_degree:
            continue
        incident = {child: 2 * demands[min(root, child), max(root, child)] for child in adjacent}
        upper = max(incident.values())
        work = 32 * edges + 3 * len(neighbors) * (1 + 2 * upper.bit_length())
        if work <= work_limit:
            forest = _forest_edges_without_root(neighbors, root)
            if forest is not None:
                solve = partial(_cover_with_fixed_root_search, neighbors, demands, root, incident, forest, upper)
                return _DoubledCoverPlan(work, solve, solve_integer=partial(solve, step=2))
    return None


def _forest_edges_without_root(neighbors: dict[int, set[int]], root: int) -> list[tuple[int, int]] | None:
    parent = {root: -1}
    edges: list[tuple[int, int]] = []
    for seed in neighbors:
        if seed in parent:
            continue
        parent[seed] = -1
        order = [seed]
        for vertex in order:
            for child in neighbors[vertex]:
                if child in (root, parent[vertex]):
                    continue
                if child in parent:
                    return None
                parent[child] = vertex
                order.append(child)
                edges.append((vertex, child))
    edges.reverse()
    return edges


def _cover_with_fixed_root_search(
    neighbors: dict[int, set[int]],
    demands: dict[tuple[int, int], int],
    root: int,
    incident: dict[int, int],
    forest: Sequence[tuple[int, int]],
    upper: int,
    *,
    step: int = 1,
) -> dict[int, int]:
    weights = [2 * demands[min(i, j), max(i, j)] for i, j in forest]

    def evaluate(count: int) -> dict[int, int]:
        counts = dict.fromkeys(neighbors, 0)
        counts.update((vertex, max(0, demand - count)) for vertex, demand in incident.items())
        counts[root] = count
        for (parent, child), demand in zip(forest, weights, strict=True):
            counts[parent] = max(counts[parent], demand - counts[child])
        return counts

    # Fixed-root forest elimination gives the LP optimum at every root
    # value, so its objective is convex in that value. With an even
    # root label the unary floors and all restored labels are even, and
    # the same elimination is exact for integer counts in original units.
    lower, last = 0, upper // step
    while lower < last:
        middle = (lower + last) // 2
        if sum(evaluate(step * middle).values()) <= sum(evaluate(step * (middle + 1)).values()):
            last = middle
        else:
            lower = middle + 1
    return evaluate(step * lower)


def _biconnected_edge_blocks(neighbors: dict[int, set[int]], root: int) -> Iterator[tuple[int, list[tuple[int, int]]]]:
    # Yield each rooted block when its last DFS descendant is complete.
    discovered = {root: 0}
    low = {root: 0}
    parent = {root: -1}
    pending = [(root, iter(neighbors[root]))]
    edges: list[tuple[int, int]] = []
    while pending:
        vertex, adjacent = pending[-1]
        for other in adjacent:
            if other == parent[vertex]:
                continue
            if other not in discovered:
                parent[other] = vertex
                low[other] = discovered[other] = len(discovered)
                edges.append((vertex, other))
                pending.append((other, iter(neighbors[other])))
                break
            if discovered[other] < discovered[vertex]:
                edges.append((vertex, other))
                low[vertex] = min(low[vertex], discovered[other])
        else:
            pending.pop()
            ancestor = parent[vertex]
            if ancestor < 0:
                continue
            low[ancestor] = min(low[ancestor], low[vertex])
            if low[vertex] >= discovered[ancestor]:
                block = [edges.pop()]
                while block[-1] != (ancestor, vertex):
                    block.append(edges.pop())
                yield ancestor, block


def _cactus_cycle_order(parent: int, neighbors: dict[int, set[int]]) -> tuple[int, ...] | None:
    if any(len(adjacent) != 2 for adjacent in neighbors.values()):
        return None
    return tuple(_ordered_cycle(neighbors, parent))


def _rooted_cactus_blocks(neighbors: dict[int, set[int]], root: int) -> list[tuple[int, ...]] | None:
    blocks: list[tuple[int, ...]] = []
    for ancestor, edges in _biconnected_edge_blocks(neighbors, root):
        order = edges[0] if len(edges) == 1 else _cactus_cycle_order(ancestor, _adjacency(edges))
        if order is None:
            return None
        blocks.append(order)
    blocks.reverse()
    return blocks


def _cactus_row_cover(blocks: Sequence[tuple[int, ...]], demands: dict[tuple[int, int], int], scale: int) -> dict[int, int]:
    floors: dict[int, int] = {}
    reduced: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
    for order in reversed(blocks):
        root = order[0]
        adjusted: tuple[int, ...]
        if len(order) == 2:
            child = order[1]
            demand = scale * demands[min(root, child), max(root, child)]
            end = max(0, demand - floors.get(child, 0))
            adjusted = (end,)
        else:
            weights = _cycle_edge_demands(order, demands, scale)
            local_floor = (0, *(floors.get(i, 0) for i in order[1:]))
            adjusted = tuple(
                max(0, demand - local_floor[i] - local_floor[(i + 1) % len(order)]) for i, demand in enumerate(weights)
            )
            end = _cycle_attachment_end(adjusted)
        floors[root] = max(floors.get(root, 0), end)
        reduced.append((order, adjusted))

    counts = floors.copy()
    for order, weights in reversed(reduced):
        root = counts[order[0]]
        if len(order) == 2:
            child = order[1]
            counts[child] = floors.get(child, 0) + max(0, weights[0] - root)
        else:
            local = _cycle_path_cover(weights, root)
            for child, extra in zip(order[1:], local[1:], strict=True):
                counts[child] = floors.get(child, 0) + extra
    return counts


def _cycle_attachment_end(weights: tuple[int, ...]) -> int:
    base = _maximum_path_matching(weights[1:-1])[0]
    one = max(
        weights[0] + _maximum_path_matching(weights[2:-1])[0],
        weights[-1] + _maximum_path_matching(weights[1:-2])[0],
    )
    two = weights[0] + weights[-1] + _maximum_path_matching(weights[2:-2])[0]
    return max(0, one - base, (two - base + 1) // 2)


def _ordered_cycle(neighbors: dict[int, set[int]], root: int) -> list[int]:
    order = [root]
    previous, current = -1, root
    while len(order) < len(neighbors):
        child = min(vertex for vertex in neighbors[current] if vertex != previous)
        order.append(child)
        previous, current = current, child
    return order


def _cycle_path_cover(weights: tuple[int, ...], first: int) -> list[int]:
    width = len(weights)
    floors = [first, max(0, weights[0] - first), *([0] * (width - 3)), max(0, weights[-1] - first)]
    counts = floors.copy()
    child = 0
    for i in range(width - 2, 0, -1):
        child = max(0, weights[i] - floors[i] - floors[i + 1] - child)
        counts[i] += child
    return counts


def _odd_cycle_row_cover(weights: tuple[int, ...]) -> tuple[int, ...]:
    tight_twice = [sum(weight if i % 2 == 0 else -weight for i, weight in enumerate(weights))]
    for weight in weights[:-1]:
        tight_twice.append(2 * weight - tight_twice[-1])
    root = min(range(len(weights)), key=tight_twice.__getitem__)
    if tight_twice[root] < 0:
        cycle = weights[root:] + weights[:root]
        counts = _cycle_path_cover(cycle, 0)
        return tuple(counts[(i - root) % len(weights)] for i in range(len(weights)))
    return tuple(value // 2 + (value % 2 if i % 2 == 0 else 0) for i, value in enumerate(tight_twice))


def _maximum_path_matching(weights: tuple[int, ...]) -> tuple[int, list[int]]:
    prefix = [0, 0]
    for weight in weights:
        prefix.append(max(prefix[-1], prefix[-2] + weight))
    selected: list[int] = []
    end = len(weights)
    while end > 0:
        if prefix[end + 1] > prefix[end]:
            selected.append(end - 1)
            end -= 2
        else:
            end -= 1
    return prefix[-1], selected


def _even_cycle_row_cover(weights: tuple[int, ...]) -> tuple[int, ...]:
    width = len(weights)
    skip_last, selected = _maximum_path_matching(weights[:-1])
    take_last, inside = _maximum_path_matching(weights[1:-2])
    if take_last + weights[-1] > skip_last:
        selected = [width - 1, *(i + 1 for i in inside)]

    if 2 * len(selected) < width:
        covered = {vertex for edge in selected for vertex in (edge, (edge + 1) % width)}
        root = next(i for i in range(width) if i not in covered)
        counts = _cycle_path_cover(weights[root:] + weights[:root], 0)
    else:
        root = selected[0] % 2
        cycle = weights[root:] + weights[:root]
        matched, other = cycle[::2], cycle[1::2]
        size = width // 2
        first = [0] * size
        for i in range(2 * size):
            j = i % size
            first[(j + 1) % size] = max(0, first[j] + other[j] - matched[j])
        counts = [value for a, x in zip(matched, first, strict=True) for value in (x, a - x)]
    return tuple(counts[(i - root) % width] for i in range(width))


def _peel_chart_row_demand_leaves(
    component: Sequence[tuple[int, int]],
    demands: dict[tuple[int, int], int],
    neighbors: dict[int, set[int]],
    spend: Callable[[int], None],
) -> tuple[dict[tuple[int, int], int], dict[int, int]]:
    spend(4 * len(component))
    generations = dict.fromkeys(component, 0)
    shifts = dict.fromkeys(neighbors, 0)
    alarms = _demand_expiration_heaps(component, demands, neighbors)

    queue: deque[int] = deque()
    pending_leaves: dict[int, list[int]] = {}

    def enqueue_leaf(leaf: int) -> None:
        parent = next(iter(neighbors[leaf]))
        if parent not in pending_leaves:
            pending_leaves[parent] = []
            queue.append(parent)
        pending_leaves[parent].append(leaf)

    for vertex, adjacent in neighbors.items():
        if len(adjacent) == 1:
            enqueue_leaf(vertex)
    while queue:
        parent = queue.popleft()
        leaves = pending_leaves.pop(parent)
        spend(1 + len(leaves))
        # Moving the sole leaf demands to their parent preserves an optimum.
        # Batch exposed leaves without examining the parent's other neighbors.
        shift = max(
            (demands[min(parent, leaf), max(parent, leaf)] - shifts[leaf] for leaf in leaves if len(neighbors[leaf]) == 1),
            default=shifts[parent],
        )
        if shift == shifts[parent]:
            continue
        shifts[parent] = shift
        for neighbor in _expire_shifted_demand_edges(parent, demands, shifts, generations, alarms, spend):
            neighbors[parent].remove(neighbor)
            neighbors[neighbor].remove(parent)
            if len(neighbors[neighbor]) == 1:
                enqueue_leaf(neighbor)
        if len(neighbors[parent]) == 1:
            enqueue_leaf(parent)

    remaining = {(i, j): demands[i, j] - shifts[i] - shifts[j] for i, j in generations}
    return remaining, {vertex: value for vertex, value in shifts.items() if value}


def _demand_expiration_heaps(
    component: Sequence[tuple[int, int]],
    demands: dict[tuple[int, int], int],
    vertices: Iterable[int],
) -> dict[int, list[tuple[int, int, int]]]:
    alarms: dict[int, list[tuple[int, int, int]]] = {vertex: [] for vertex in vertices}
    for i, j in component:
        half = (demands[i, j] + 1) // 2
        alarms[i].append((half, j, 0))
        alarms[j].append((half, i, 0))
    for heap in alarms.values():
        heapify(heap)
    return alarms


def _expire_shifted_demand_edges(
    parent: int,
    demands: dict[tuple[int, int], int],
    shifts: dict[int, int],
    generations: dict[tuple[int, int], int],
    alarms: dict[int, list[tuple[int, int, int]]],
    spend: Callable[[int], None],
) -> Iterator[int]:
    shift = shifts[parent]
    heap = alarms[parent]
    while heap and heap[0][0] <= shift:
        spend(len(heap).bit_length())
        _, neighbor, generation = heappop(heap)
        edge = (min(parent, neighbor), max(parent, neighbor))
        if generations.get(edge) != generation:
            continue
        residual = demands[edge] - shift - shifts[neighbor]
        if residual <= 0:
            del generations[edge]
            yield neighbor
            continue
        # Shifts below half the last residual at both endpoints leave the
        # edge active. A crossed alarm at least halves a surviving residual.
        # The new generation invalidates the other endpoint's old alarm.
        generation += 1
        generations[edge] = generation
        half = (residual + 1) // 2
        other_heap = alarms[neighbor]
        spend((len(heap) + 1).bit_length() + (len(other_heap) + 1).bit_length())
        heappush(heap, (shift + half, neighbor, generation))
        heappush(other_heap, (shifts[neighbor] + half, parent, generation))


def _tree_row_cover(component: Sequence[tuple[int, int]], demands: dict[tuple[int, int], int], root: int) -> dict[int, int]:
    neighbors = _adjacency(component)
    parent = {root: -1}
    order = [root]
    for vertex in order:
        for child in neighbors[vertex]:
            if child != parent[vertex]:
                parent[child] = vertex
                order.append(child)
    counts: dict[int, int] = {}
    for vertex in reversed(order):
        best = 0
        for child in neighbors[vertex]:
            if child == parent[vertex]:
                continue
            edge = (min(vertex, child), max(vertex, child))
            increase = demands[edge] - counts[child]
            if increase > best:
                best = increase
        counts[vertex] = best
    return counts


def _weighted_doubled_component(active: Sequence[int], demands: dict[tuple[int, int], int], largest: int) -> list[int]:
    width = len(active)

    def cost(row: int, column: int) -> int:
        i, j = active[row - 1], active[column - 1]
        return largest - demands.get((min(i, j), max(i, j)), 0)

    left, right = _minimum_rectangular_assignment(width, width, cost)
    return [largest - left[i] - right[i] for i in range(1, width + 1)]


def _minimum_rectangular_assignment(rows: int, columns: int, cost: Callable[[int, int], int]) -> tuple[list[int], list[int]]:
    """Return minimum-cost assignment potentials for rows <= columns."""
    # The dummy column is the unmatched root of each augmenting search.
    left, right, mate = [0] * (rows + 1), [0] * (columns + 1), [0] * (columns + 1)
    for root in range(1, rows + 1):
        mate[0] = root
        predecessor = [0] * (columns + 1)
        slack: list[int | None] = [None] * (columns + 1)
        reached = [False] * (columns + 1)
        column = 0
        while mate[column]:
            reached[column] = True
            row = mate[column]
            delta = None
            next_column = 0
            for j in range(1, columns + 1):
                if reached[j]:
                    continue
                reduced = cost(row, j) - left[row] - right[j]
                value = slack[j]
                if value is None or reduced < value:
                    value = slack[j] = reduced
                    predecessor[j] = column
                if delta is None or value < delta:
                    delta, next_column = value, j
            assert delta is not None
            for j, value in enumerate(slack):
                if reached[j]:
                    left[mate[j]] += delta
                    right[j] -= delta
                else:
                    assert value is not None
                    slack[j] = value - delta
            column = next_column
        while column:
            previous = predecessor[column]
            mate[column] = mate[previous]
            column = previous
    return left, right


def _matched_edge_counts(target: Fraction) -> tuple[int, int]:
    budget = max(2, ceil(2 / target))
    smaller, larger = budget // 2, (budget + 1) // 2
    if Fraction(1, 2 * smaller) + Fraction(1, 2 * larger) > target:
        smaller = larger
    return smaller, larger


def _minimum_bipartite_evaluation_counts(
    size: int, edges: Iterable[tuple[int, int]], target: Fraction, *, charge: Callable[[int], None] | None = None
) -> tuple[int, ...]:
    """Return robust counts from a bipartite cover or perfect matching."""
    adjacent: list[set[int]] = [set() for _ in range(size)]
    for u, v in edges:
        adjacent[u].add(v)
        adjacent[v].add(u)
    neighbors = [sorted(group) for group in adjacent]
    left = _left_vertices(neighbors)
    mate = [-1] * size
    cover = _matching_cover(left, neighbors, mate, charge)
    if target >= Fraction(3, 4):
        return tuple(1 + (vertex in cover) for vertex in range(size))
    left_set = set(left)
    if any(neighbors[v] and mate[v] < 0 for v in range(size)):
        return _minimum_bipartite_edge_target_counts(neighbors, left_set, target, charge=charge)
    smaller, larger = _matched_edge_counts(target)
    counts = [1] * size
    for vertex, neighborhood in enumerate(neighbors):
        if neighborhood:
            counts[vertex] = smaller if vertex in left_set else larger
    return tuple(counts)


def _minimum_edge_profile_robust_counts(
    supports: Sequence[_SparseProfile], floors: Sequence[int], target: Fraction, *, charge: Callable[[int], None] | None = None
) -> tuple[int, ...]:
    """Recognize evaluation profiles that impose vertex cover constraints."""
    if any(len(support) > 2 for support in supports):
        raise _RobustSpecializationUnavailable(
            "With more than two faces, each profile may have positive coefficients on at most two faces."
        )
    if all(len(support) == 2 and _one_row_hits(support, floors, target) for support in supports):
        pairs = [(support[0][0], support[1][0]) for support in supports]
        try:
            offsets = _minimum_bipartite_evaluation_counts(len(floors), pairs, Fraction(3, 4), charge=charge)
        except _NonBipartiteSupport:
            offsets = _minimum_bounded_evaluation_counts(len(floors), pairs, charge=charge)
        return tuple(floor + offset - 1 for floor, offset in zip(floors, offsets, strict=True))
    pair_cost = supports[0][0][1]
    equal_edges = all(floor == 1 for floor in floors) and all(
        len(support) == 2 and all(cost == pair_cost for _, cost in support) for support in supports
    )
    if not equal_edges:
        try:
            return _minimum_weighted_bipartite_target_counts(supports, floors, target, charge=charge)
        except _NonBipartiteSupport as error:
            raise _RobustSpecializationUnavailable("Weighted pair profiles require a bipartite support graph.") from error
    edges = [(support[0][0], support[1][0]) for support in supports]
    effective_target = target / (2 * pair_cost)
    try:
        return _minimum_bipartite_evaluation_counts(len(floors), edges, effective_target, charge=charge)
    except _NonBipartiteSupport as error:
        if effective_target < Fraction(3, 4):
            raise _RobustSpecializationUnavailable("A target below 3/4 requires a bipartite graph.") from error
        return _minimum_bounded_evaluation_counts(len(floors), edges, charge=charge)
