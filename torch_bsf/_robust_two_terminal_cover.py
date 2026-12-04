"""Tight vertex covers with a bipartite core and small two-terminal pieces."""

from collections import deque
from collections.abc import Callable, Collection, Iterable, Iterator, Sequence
from functools import partial
from itertools import chain
from typing import NamedTuple

from torch_bsf._robust_cut_budget import _ProportionalCutWork


class _TwoTerminalGadget(NamedTuple):
    first: int
    second: int
    hubs: tuple[int, ...]
    first_group: tuple[int, ...]
    second_group: tuple[int, ...]


class _TwoTerminalPlan(NamedTuple):
    core: set[int]
    augmented_edges: int
    gadgets: list[_TwoTerminalGadget]


class _EqualityPorts(NamedTuple):
    partner: int
    center: int


class _EqualityTerminalPlan(NamedTuple):
    core: set[int]
    augmented_edges: int
    representatives: dict[int, int]
    pairs: dict[int, _EqualityPorts]
    forced: set[int]


class _HubTerminalPlan(NamedTuple):
    core: set[int]
    augmented_edges: int
    quotient: dict[int, set[int]]
    groups: dict[int, tuple[int, ...]]
    forced: set[int]


class _SmallBoundaryPiece(NamedTuple):
    vertices: list[int]
    touches_left: bool
    touches_right: bool


class _SmallBoundaryPlan(NamedTuple):
    left: set[int]
    right: set[int]
    pieces: list[_SmallBoundaryPiece]
    work: int


class _GrayBoundaryPlan(NamedTuple):
    orders: tuple[list[int], list[int]]
    work: int


class _CliqueBoundaryPiece(NamedTuple):
    vertices: list[int]
    ports: list[int]
    boundary: int


class _CliqueBoundaryPlan(NamedTuple):
    hubs: dict[int, int]
    selected: int
    pieces: list[_CliqueBoundaryPiece]


def _plan_two_terminal_cover(
    neighbors: dict[int, set[int]], trial: _ProportionalCutWork
) -> _TwoTerminalPlan | _EqualityTerminalPlan | _HubTerminalPlan | _SmallBoundaryPlan | _CliqueBoundaryPlan | None:
    shore_size = 2
    private, core, degree_six, private_degrees = _two_terminal_partition(neighbors, 4, trial)
    if not private and degree_six is not None:
        shore_size = 3
        private, core, _, private_degrees = _two_terminal_partition(neighbors, 6, trial)
    if not private or not core:
        return None
    if private_degrees == {2}:
        return _plan_equality_terminal_cover(neighbors, private, core, trial)
    if private_degrees <= {2, 3}:
        return _plan_hub_terminal_cover(neighbors, private, core, trial)
    if private_degrees == {3, 4}:
        # The ordinary small two-terminal pieces require degree four at
        # every private vertex. Reuse the degree partition on this branch.
        planner = _plan_clique_boundary_cover if len(core) > 26 else _plan_small_boundary_cover
        return planner(neighbors, private, core, trial)
    if private_degrees == {2, 4}:
        gadgets = _guarded_square_gadgets(neighbors, private, core, trial)
        if gadgets is None:
            return None
    else:
        gadgets = _two_terminal_private_gadgets(neighbors, private, core, shore_size, trial)
        if gadgets is None:
            return None
    # A degree-six private piece has a triangle through each vertex. Seed
    # there to expose a mixed case cheaply. A successful coloring visits
    # every core row and pays the same amount for any starting vertex.
    seed = degree_six if private_degrees == {4} else None
    edge_count = _two_terminal_augmented_bipartite_edges(neighbors, core, gadgets, trial, seed=seed)
    if edge_count is not None:
        return _TwoTerminalPlan(core, edge_count, gadgets)
    return None if seed is None else _mixed_tripartite_plan(neighbors, core, gadgets, trial)


def _plan_small_boundary_cover(
    neighbors: dict[int, set[int]], private: set[int], core: set[int], trial: _ProportionalCutWork
) -> _SmallBoundaryPlan | None:
    shores = _complete_boundary_shores(neighbors, core, trial)
    if shores is None:
        return None
    left, right = shores
    pieces = []
    setup_work = 0
    left_work = right_work = 1
    # The initial partition, shore check and component traversals visit at
    # most two vertex lists and both incidences of each edge. The private
    # set is consumed in place. Cover tables are built only after admission.
    while private:
        vertices = [private.pop()]
        touches_left = touches_right = False
        for vertex in vertices:
            row = neighbors[vertex]
            trial(1 + len(row))
            for other in row:
                if other in private:
                    private.remove(other)
                    vertices.append(other)
                    if len(vertices) > 4:
                        return None
                touches_left |= other in left
                touches_right |= other in right
        width = len(vertices)
        pieces.append(_SmallBoundaryPiece(vertices, touches_left, touches_right))
        # Each mask tests at most six local edges and then takes at most
        # `width` superset updates. Each hub mask tests only the pieces
        # incident to its shore and does one lookup for each such piece.
        setup_work += 8 * (width + 1) * (1 << width)
        if touches_left:
            left_work += 5 + 2 * width
        if touches_right:
            right_work += 5 + 2 * width
    work = setup_work + (1 << len(left)) * left_work + (1 << len(right)) * right_work
    return _SmallBoundaryPlan(left, right, pieces, work)


def _complete_boundary_shores(
    neighbors: dict[int, set[int]], core: set[int], trial: _ProportionalCutWork, *, maximum: int = 26
) -> tuple[set[int], set[int]] | None:
    if len(core) > maximum:
        return None
    trial(len(core))
    right = neighbors[min(core)] & core
    left = core - right
    if not right:
        return None
    for vertex in core:
        row = neighbors[vertex]
        trial(len(row))
        if row & core != (right if vertex in left else left):
            return None
    return left, right


def _plan_clique_boundary_cover(
    neighbors: dict[int, set[int]], private: set[int], core: set[int], trial: _ProportionalCutWork
) -> _CliqueBoundaryPlan | None:
    shores = _complete_boundary_shores(neighbors, core, trial, maximum=32)
    if shores is None:
        return None
    left, right = shores
    trial(2 * len(core))
    hubs = {v: 1 << i for i, v in enumerate(core)}
    left_mask = sum(hubs[v] for v in left)
    right_mask = sum(hubs[v] for v in right)
    pieces = []
    left_ports: list[int] = []
    right_ports: list[int] = []
    while private:
        piece = _clique_boundary_piece(neighbors, private, hubs, trial)
        if piece is None:
            return None
        pieces.append(piece)
        if not piece.boundary & right_mask:
            left_ports.append(piece.boundary)
        elif not piece.boundary & left_mask:
            right_ports.append(piece.boundary)
    hit_left = _certified_port_hits(left_ports, trial)
    if hit_left is None:
        return None
    hit_right = _certified_port_hits(right_ports, trial)
    if hit_right is None:
        return None
    # Every hub cover includes a full shore. Each private clique needs its
    # baseline k-1 rows if any port is hit, or k if none is hit. An unhit
    # port set can be hit by adding one hub at the same unit cost.
    selected = min((right_mask | hit_left, left_mask | hit_right), key=lambda mask: (mask.bit_count(), -mask))
    return _CliqueBoundaryPlan(hubs, selected, pieces)


def _clique_boundary_piece(
    neighbors: dict[int, set[int]], private: set[int], hubs: dict[int, int], trial: _ProportionalCutWork
) -> _CliqueBoundaryPiece | None:
    vertices = [private.pop()]
    ports = []
    degree_sum = boundary = 0
    for v in vertices:
        row = neighbors[v]
        trial(1 + len(row))
        degree_sum += len(row)
        linked = 0
        for u in row:
            if u in private:
                private.remove(u)
                vertices.append(u)
                if len(vertices) > 4:
                    return None
            linked |= hubs.get(u, 0)
        if linked.bit_count() != 1:
            return None
        ports.append(linked)
        boundary |= linked
    width = len(vertices)
    # Each of k private vertices has one hub neighbor and at most k-1
    # private neighbors. Equality in the degree sum forces every private edge.
    if width not in (3, 4) or degree_sum != width * width:
        return None
    return _CliqueBoundaryPiece(vertices, ports, boundary)


def _certified_port_hits(port_sets: Sequence[int], trial: _ProportionalCutWork) -> int | None:
    trial(len(port_sets))
    unique = dict.fromkeys(port_sets)
    minimal = []
    for ports in unique:
        trial(1)
        subset = (ports - 1) & ports
        while subset:
            trial(1)
            if subset in unique:
                break
            subset = (subset - 1) & ports
        else:
            minimal.append(ports)

    used = lower = 0
    trial(len(minimal))
    for ports in minimal:
        if not ports & used:
            used |= ports
            lower += 1
    selected = 0
    while minimal and selected.bit_count() < lower:
        counts: dict[int, int] = {}
        for ports in minimal:
            while ports:
                trial(1)
                bit = ports & -ports
                counts[bit] = counts.get(bit, 0) + 1
                ports ^= bit
        trial(len(counts) + len(minimal))
        best = max(counts, key=lambda bit: (counts[bit], -bit))
        selected |= best
        minimal = [ports for ports in minimal if not ports & best]
    # A disjoint packing is a lower bound for every hitting set. Accept
    # only if a hit set of that size has been found.
    return None if minimal else selected


def _solve_clique_boundary_cover(plan: _CliqueBoundaryPlan) -> set[int]:
    selected = {v for v, port in plan.hubs.items() if port & plan.selected}
    for piece in plan.pieces:
        omit = min(v for v, port in zip(piece.vertices, piece.ports, strict=True) if port & plan.selected)
        selected.update(v for v in piece.vertices if v != omit)
    return selected


class _BoundaryCoverTable(NamedTuple):
    vertices: list[int]
    ports: tuple[int, ...]
    covers: list[int]


def _boundary_cover_table(
    neighbors: dict[int, set[int]], piece: _SmallBoundaryPiece, bits: dict[int, int]
) -> _BoundaryCoverTable:
    vertices = sorted(piece.vertices)
    local = {v: 1 << i for i, v in enumerate(vertices)}
    edges = [local[v] | local[u] for v in vertices for u in neighbors[v] if v < u and u in local]
    ports = tuple(sum(bits.get(u, 0) for u in neighbors[v]) for v in vertices)
    states = 1 << len(vertices)
    best = [mask if all(mask & edge for edge in edges) else states - 1 for mask in range(states)]
    # The table minimizes over supersets of each private set forced by
    # unselected hubs. Each pass makes one more bit optional in the superset.
    for bit in local.values():
        for mask in range(states):
            alternative = best[mask | bit]
            if alternative.bit_count() < best[mask].bit_count():
                best[mask] = alternative
    return _BoundaryCoverTable(vertices, ports, best)


def _solve_small_boundary_cover(neighbors: dict[int, set[int]], plan: _SmallBoundaryPlan) -> set[int]:
    hubs = sorted(plan.left | plan.right)
    bits = {v: 1 << i for i, v in enumerate(hubs)}
    tables = [_boundary_cover_table(neighbors, piece, bits) for piece in plan.pieces]

    best_cost, best_excluded = len(neighbors) + 1, 0
    for side, is_left in ((plan.left, True), (plan.right, False)):
        shore = sum(bits[v] for v in side)
        active = []
        constant = len(hubs)
        for piece, table in zip(plan.pieces, tables, strict=True):
            touches = piece.touches_left if is_left else piece.touches_right
            if touches:
                active.append(table)
            else:
                constant += table.covers[0].bit_count()
        # Every hub cover includes a complete shore of this induced complete
        # bipartite graph. Only the other shore can contain unselected hubs.
        excluded = shore
        while True:
            cost = constant - excluded.bit_count()
            for table in active:
                forced = sum(1 << i for i, ports in enumerate(table.ports) if ports & excluded)
                cost += table.covers[forced].bit_count()
            if (cost, excluded) < (best_cost, best_excluded):
                best_cost, best_excluded = cost, excluded
            if not excluded:
                break
            excluded = (excluded - 1) & shore

    return _recover_boundary_cover(bits, tables, best_excluded)


def _recover_boundary_cover(bits: dict[int, int], tables: Sequence[_BoundaryCoverTable], best_excluded: int) -> set[int]:
    selected = {v for v in bits if not bits[v] & best_excluded}
    for table in tables:
        forced = sum(1 << i for i, ports in enumerate(table.ports) if ports & best_excluded)
        selected.update(v for i, v in enumerate(table.vertices) if table.covers[forced] & (1 << i))
    return selected


def _plan_gray_boundary_cover(
    neighbors: dict[int, set[int]], plan: _SmallBoundaryPlan, trial: _ProportionalCutWork
) -> _GrayBoundaryPlan | None:
    left, right = len(plan.left), len(plan.right)
    hubs = left + right
    # Fixed-comparison selection sort on each shore, with one degree-based
    # key per hub. It needs no further inspection of the adjacency rows.
    ranking_work = 8 * hubs + left * (left - 1) + right * (right - 1)
    if ranking_work > trial.remaining:
        return None
    trial(ranking_work)
    left_order, left_spokes, left_visits = _gray_boundary_order(neighbors, plan.left, right)
    right_order, right_spokes, right_visits = _gray_boundary_order(neighbors, plan.right, left)
    # The table bound 8(k+1)2**k is at most 160k for private width k<=4.
    # Quote without rescanning the pieces before the full solve is admitted.
    table_work = 160 * (len(neighbors) - hubs)
    incidence_work = 2 * len(neighbors) + 6 * (left_spokes + right_spokes)
    gray_work = 12 * ((1 << left) + (1 << right)) + 16 * (left_visits + right_visits)
    return _GrayBoundaryPlan((left_order, right_order), table_work + incidence_work + gray_work)


def _gray_boundary_order(neighbors: dict[int, set[int]], shore: set[int], opposite: int) -> tuple[list[int], int, int]:
    # The induced complete bipartite graph accounts for exactly `opposite`
    # neighbors at each hub. Put smaller spoke counts in faster Gray bits.
    ranked = [(len(neighbors[v]) - opposite, v) for v in shore]
    for i in range(len(ranked)):
        best = i
        for j in range(i + 1, len(ranked)):
            if ranked[j] < ranked[best]:
                best = j
        ranked[i], ranked[best] = ranked[best], ranked[i]
    order = []
    spokes = visits = 0
    for j, (degree, vertex) in enumerate(ranked):
        order.append(vertex)
        spokes += degree
        # The j-th Gray bit flips once for each step divisible by 2**j
        # and not by 2**(j+1), excluding the final step back to zero.
        visits += degree * (1 << (len(ranked) - j - 1))
    return order, spokes, visits


def _solve_gray_boundary_cover(neighbors: dict[int, set[int]], plan: _SmallBoundaryPlan, gray: _GrayBoundaryPlan) -> set[int]:
    bits = {v: 1 << i for i, v in enumerate(sorted(plan.left | plan.right))}
    tables = [_boundary_cover_table(neighbors, piece, bits) for piece in plan.pieces]
    incident: dict[int, list[tuple[int, int, int]]] = {bit: [] for bit in bits.values()}
    for index, table in enumerate(tables):
        for i, ports in enumerate(table.ports):
            pending = ports
            while pending:
                bit = pending & -pending
                incident[bit].append((index, 1 << i, ports))
                pending ^= bit
    empty_cost = len(bits) + sum(table.covers[0].bit_count() for table in tables)
    left_best = _gray_boundary_shore(gray.orders[0], tables, bits, incident, empty_cost)
    right_best = _gray_boundary_shore(gray.orders[1], tables, bits, incident, empty_cost)
    return _recover_boundary_cover(bits, tables, min(left_best, right_best)[1])


def _gray_boundary_shore(
    order: Sequence[int],
    tables: Sequence[_BoundaryCoverTable],
    bits: dict[int, int],
    incident: dict[int, list[tuple[int, int, int]]],
    cost: int,
) -> tuple[int, int]:
    forced = [0] * len(tables)
    excluded = 0
    best = (cost, excluded)
    for step in range(1, 1 << len(order)):
        hub = order[(step & -step).bit_length() - 1]
        bit = bits[hub]
        excluded ^= bit
        cost += -1 if excluded & bit else 1
        for index, vertex, ports in incident[bit]:
            old = forced[index]
            new = old | vertex if ports & excluded else old & ~vertex
            if old != new:
                forced[index] = new
                covers = tables[index].covers
                cost += covers[new].bit_count() - covers[old].bit_count()
        # Keep the old tie order in the original hub labels, irrespective of
        # the Gray bit positions used for this traversal.
        best = min(best, (cost, excluded))
    return best


def _two_terminal_partition(
    neighbors: dict[int, set[int]], private_degree: int, trial: _ProportionalCutWork
) -> tuple[set[int], set[int], int | None, set[int]]:
    trial(len(neighbors))
    private: set[int] = set()
    core: set[int] = set()
    private_degrees: set[int] = set()
    degree_six = None
    for vertex, row in neighbors.items():
        degree = len(row)
        if degree <= private_degree:
            private.add(vertex)
            private_degrees.add(degree)
        else:
            core.add(vertex)
            if degree == 6 and degree_six is None:
                degree_six = vertex
    return private, core, degree_six, private_degrees


def _mixed_tripartite_plan(
    neighbors: dict[int, set[int]], original_core: set[int], small: list[_TwoTerminalGadget], trial: _ProportionalCutWork
) -> _TwoTerminalPlan | None:
    # Retain the validated degree-four components. Their ports must still
    # belong to the new core when the degree-six components move out of it.
    trial(len(original_core) + 2 * len(small))
    core: set[int] = set()
    private: set[int] = set()
    for vertex in original_core:
        degree = len(neighbors[vertex])
        if degree == 6:
            private.add(vertex)
        elif degree >= 7:
            core.add(vertex)
        else:
            return None
    if not core or any(piece.first not in core or piece.second not in core for piece in small):
        return None
    large = _two_terminal_private_gadgets(neighbors, private, core, 3, trial)
    if large is None:
        return None
    small.extend(large)
    edge_count = _two_terminal_augmented_bipartite_edges(neighbors, core, small, trial)
    return None if edge_count is None else _TwoTerminalPlan(core, edge_count, small)


def _plan_equality_terminal_cover(
    neighbors: dict[int, set[int]], centers: set[int], core: set[int], trial: _ProportionalCutWork
) -> _EqualityTerminalPlan | None:
    trial(len(core))
    representatives = {vertex: vertex for vertex in core}
    pairs: dict[int, _EqualityPorts] = {}
    forced: set[int] = set()
    for center in centers:
        trial(5)
        first, second = sorted(neighbors[center])
        if any(representatives.get(port) != port or port in pairs for port in (first, second)):
            return None
        pairs[first] = _EqualityPorts(second, center)
        representatives[second] = first
        if second in neighbors[first]:
            forced.add(first)
    # Without an internal edge a bipartite quotient would imply the
    # original support was already bipartite.
    if not forced:
        return None
    trial(len(representatives))
    plan = _EqualityTerminalPlan(set(representatives.values()) - forced, 0, representatives, pairs, forced)
    edges = _equality_bipartite_edge_count(neighbors, plan, trial)
    return plan._replace(augmented_edges=edges) if edges is not None else None


def _equality_terminal_neighbors(neighbors: dict[int, set[int]], plan: _EqualityTerminalPlan, vertex: int) -> Iterator[int]:
    pair = plan.pairs.get(vertex)
    row = neighbors[vertex]
    adjacent = row if pair is None else chain(row, neighbors[pair.partner])
    for raw in adjacent:
        yield plan.representatives.get(raw, -1)


def _equality_bipartite_edge_count(
    neighbors: dict[int, set[int]], plan: _EqualityTerminalPlan, trial: _ProportionalCutWork
) -> int | None:
    adjacent = partial(_equality_terminal_neighbors, neighbors, plan)
    return _terminal_bipartite_edge_count(plan.core, adjacent, trial)


def _terminal_bipartite_edge_count(
    core: set[int], adjacent: Callable[[int], Iterable[int]], trial: _ProportionalCutWork
) -> int | None:
    colors: dict[int, bool] = {}
    incidences = 0
    for seed in core:
        trial(1)
        if seed in colors:
            continue
        colors[seed] = False
        pending = deque([seed])
        while pending:
            vertex = pending.popleft()
            trial(1)
            opposite = not colors[vertex]
            for other in adjacent(vertex):
                trial(1)
                if other not in core:
                    continue
                incidences += 1
                if other not in colors:
                    pending.append(other)
                    colors[other] = opposite
                elif colors[other] != opposite:
                    return None
    return incidences // 2


def _hub_arm_ports(
    neighbors: dict[int, set[int]],
    hub: int,
    core: set[int],
    representatives: dict[int, int],
    used: set[int],
    trial: _ProportionalCutWork,
) -> tuple[int, ...] | None:
    arms = neighbors[hub]
    trial(len(arms))
    ports = []
    for arm in arms:
        row = neighbors[arm]
        trial(1 + len(row))
        if len(row) != 2 or arm in used:
            return None
        (port,) = row - {hub}
        if port not in core or port in representatives:
            return None
        ports.append(port)
        representatives[port] = hub
    used.update(arms)
    used.add(hub)
    return tuple(ports)


def _plan_hub_terminal_cover(
    neighbors: dict[int, set[int]], private: set[int], core: set[int], trial: _ProportionalCutWork
) -> _HubTerminalPlan | None:
    # The earlier two-terminal gadgets require private degree four or six.
    # A mixed degree-two/three partition can instead contain three-arm hubs.
    representatives: dict[int, int] = {}
    groups: dict[int, tuple[int, ...]] = {}
    used: set[int] = set()
    for hub in private:
        trial(1)
        if len(neighbors[hub]) != 3:
            continue
        ports = _hub_arm_ports(neighbors, hub, core, representatives, used, trial)
        if ports is None:
            return None
        groups[hub] = ports
    if len(used) != len(private) or len(representatives) != len(core):
        return None

    quotient, forced = _hub_port_quotient(neighbors, representatives, groups, trial)
    if not forced:
        return None
    trial(len(groups))
    remaining = set(groups) - forced
    edges = _terminal_bipartite_edge_count(remaining, quotient.__getitem__, trial)
    return None if edges is None else _HubTerminalPlan(remaining, edges, quotient, groups, forced)


def _hub_port_quotient(
    neighbors: dict[int, set[int]],
    representatives: dict[int, int],
    groups: dict[int, tuple[int, ...]],
    trial: _ProportionalCutWork,
) -> tuple[dict[int, set[int]], set[int]]:
    trial(len(groups))
    quotient: dict[int, set[int]] = {hub: set() for hub in groups}
    forced: set[int] = set()
    for port, first in representatives.items():
        adjacent = neighbors[port]
        trial(1 + len(adjacent))
        for other in adjacent:
            if other <= port or other not in representatives:
                continue
            second = representatives[other]
            if first == second:
                forced.add(first)
            elif second not in quotient[first]:
                trial(2)
                quotient[first].add(second)
                quotient[second].add(first)
    return quotient, forced


class _GuardedSquareAttachment(NamedTuple):
    port: int
    peer: int
    joins: set[int]


def _guarded_square_rows(
    neighbors: dict[int, set[int]], private: set[int], core: set[int], trial: _ProportionalCutWork
) -> tuple[dict[int, tuple[list[int], list[int]]], dict[int, _GuardedSquareAttachment]] | None:
    anchors: dict[int, tuple[list[int], list[int]]] = {}
    attachments: dict[int, _GuardedSquareAttachment] = {}
    for vertex in private:
        trial(1)
        row = neighbors[vertex]
        if len(row) != 4:
            continue
        trial(len(row))
        ports, joins, peers = [], [], []
        for other in row:
            if other in core:
                ports.append(other)
            elif len(neighbors[other]) == 4:
                joins.append(other)
            else:
                peers.append(other)
        if len(joins) != 2:
            return None
        if not ports:
            anchors[vertex] = (joins, peers)
        elif len(ports) == 1:
            attachments[vertex] = _GuardedSquareAttachment(ports[0], peers[0], set(joins))
        else:
            return None
    return anchors, attachments


def _guarded_square_gadgets(
    neighbors: dict[int, set[int]], private: set[int], core: set[int], trial: _ProportionalCutWork
) -> list[_TwoTerminalGadget] | None:
    rows = _guarded_square_rows(neighbors, private, core, trial)
    if rows is None:
        return None
    anchors, attachments = rows
    used: set[int] = set()
    gadgets = []
    trial(len(anchors))
    for anchor, (joins, peers) in anchors.items():
        piece = _guarded_square_component(neighbors, anchor, joins, peers, attachments, trial)
        if piece is None:
            return None
        gadget, vertices = piece
        # A checked component has just one guard anchor.
        trial(len(vertices))
        used.update(vertices)
        gadgets.append(gadget)
    return gadgets if len(used) == len(private) else None


def _guarded_square_component(
    neighbors: dict[int, set[int]],
    anchor: int,
    joins: list[int],
    guard: list[int],
    attachments: dict[int, _GuardedSquareAttachment],
    trial: _ProportionalCutWork,
) -> tuple[_TwoTerminalGadget, set[int]] | None:
    first, second = sorted(joins)
    trial(2)
    first_port, second_port = attachments.get(first), attachments.get(second)
    if (
        first_port is None
        or second_port is None
        or first_port.joins != {anchor, second}
        or second_port.joins != {anchor, first}
    ):
        return None
    p, second_peer = first_port.port, first_port.peer
    q, first_peer = second_port.port, second_port.peer
    first_row, second_row = neighbors[first_peer], neighbors[second_peer]
    trial(2 + len(first_row) + len(second_row))
    if p == q or len(first_row) != 2 or len(second_row) != 2 or second not in first_row or first not in second_row:
        return None
    (first_extra,) = second_row - {first}
    (second_extra,) = first_row - {second}
    first_shore: tuple[int, ...] = (first, first_peer)
    second_shore: tuple[int, ...] = (second, second_peer)
    if first_extra != first_peer or second_extra != second_peer:
        # The main hexagon has one extra vertex on each shore.
        trial(2 + len(neighbors[first_extra]) + len(neighbors[second_extra]))
        if neighbors[first_extra] != {second_peer, second_extra} or neighbors[second_extra] != {first_peer, first_extra}:
            return None
        first_shore += (first_extra,)
        second_shore += (second_extra,)
    guard_first, guard_second = sorted(guard)
    shores = _guarded_cycle_shores(neighbors, anchor, guard_first, guard_second, trial)
    if shores is None:
        return None
    guard_shore, guard_opposite = shores
    # The guard shore meets both coupling edges. A minimum cover of an even
    # cycle is one of its alternating shores, so the off port fixes the main
    # shore. Both ports off would require both adjacent attachment vertices.
    gadget = _TwoTerminalGadget(p, q, guard_shore, first_shore, second_shore)
    vertices = {*first_shore, *second_shore, *guard_shore, *guard_opposite}
    return gadget, vertices


def _guarded_cycle_shores(
    neighbors: dict[int, set[int]],
    anchor: int,
    guard_first: int,
    guard_second: int,
    trial: _ProportionalCutWork,
) -> tuple[tuple[int, ...], tuple[int, ...]] | None:
    first_row = neighbors[guard_first]
    trial(1 + len(first_row))
    (anchor_peer,) = first_row - {anchor}
    second_row, peer_row = neighbors[guard_second], neighbors[anchor_peer]
    trial(2 + len(second_row) + len(peer_row))
    if len(peer_row) != 2:
        return None
    (second_anchor_peer,) = second_row - {anchor}
    (guard_middle,) = peer_row - {guard_first}
    if second_anchor_peer == anchor_peer and guard_middle == guard_second:
        return (anchor, anchor_peer), (guard_first, guard_second)
    trial(2 + len(neighbors[second_anchor_peer]) + len(neighbors[guard_middle]))
    if neighbors[second_anchor_peer] != {guard_second, guard_middle} or neighbors[guard_middle] != {
        anchor_peer,
        second_anchor_peer,
    }:
        return None
    return (anchor, anchor_peer, second_anchor_peer), (guard_first, guard_second, guard_middle)


def _two_terminal_private_gadgets(
    neighbors: dict[int, set[int]], private: set[int], core: set[int], shore_size: int, trial: _ProportionalCutWork
) -> list[_TwoTerminalGadget] | None:
    trial(len(private))
    unseen = private.copy()
    gadgets = []
    while unseen:
        gadget = _two_terminal_private_component(neighbors, core, unseen, shore_size, trial)
        if gadget is None:
            return None
        gadgets.append(gadget)
    return gadgets


def _two_terminal_private_component(
    neighbors: dict[int, set[int]], core: set[int], unseen: set[int], shore_size: int, trial: _ProportionalCutWork
) -> _TwoTerminalGadget | None:
    group = [unseen.pop()]
    hubs = []
    attachments: dict[int, list[int]] = {}
    for vertex in group:
        row = neighbors[vertex]
        trial(1 + len(row))
        if len(row) != 2 * shore_size:
            return None
        port = None
        for other in row:
            if other in unseen:
                unseen.remove(other)
                group.append(other)
                if len(group) > 3 * shore_size - 1:
                    return None
            if other in core:
                if port is not None:
                    return None
                port = other
        if port is None:
            hubs.append(vertex)
        else:
            attachments.setdefault(port, []).append(vertex)
    return _two_terminal_gadget(neighbors, hubs, attachments, shore_size, trial)


def _two_terminal_gadget(
    neighbors: dict[int, set[int]],
    hubs: Sequence[int],
    attachments: dict[int, list[int]],
    shore_size: int,
    trial: _ProportionalCutWork,
) -> _TwoTerminalGadget | None:
    if len(hubs) != shore_size - 1 or len(attachments) != 2:
        return None
    (first, first_group), (second, second_group) = attachments.items()
    if len(first_group) != shore_size or len(second_group) != shore_size:
        return None
    # Six attached vertices need five membership checks each. Preserve
    # the existing quote for the smaller gadget.
    trial(20 if shore_size == 2 else 32)
    # The port, the hub group and the opposite shore fill each attached
    # vertex's degree. The hub degrees then determine their rows as well.
    if not (
        _attached_shore(neighbors, hubs, first_group, second_group)
        and _attached_shore(neighbors, hubs, second_group, first_group)
    ):
        return None
    return _TwoTerminalGadget(first, second, tuple(hubs), tuple(first_group), tuple(second_group))


def _attached_shore(
    neighbors: dict[int, set[int]], hubs: Collection[int], first: Collection[int], second: Collection[int]
) -> bool:
    return all(all(other in neighbors[vertex] for other in chain(hubs, second)) for vertex in first)


def _two_terminal_augmented_bipartite_edges(
    neighbors: dict[int, set[int]],
    core: set[int],
    gadgets: Sequence[_TwoTerminalGadget],
    trial: _ProportionalCutWork,
    *,
    seed: int | None = None,
) -> int | None:
    # Replace each connected private piece by its port edge. Because the
    # original component is connected, the augmented core needs one seed.
    # Charge both port incidences here and again when traversing them.
    trial(2 * len(gadgets))
    ports: dict[int, list[int]] = {}
    for gadget in gadgets:
        ports.setdefault(gadget.first, []).append(gadget.second)
        ports.setdefault(gadget.second, []).append(gadget.first)
    if seed is None:
        seed = next(iter(core))
    colors = {seed: 0}
    pending = deque([seed])
    incidences = 0
    while pending:
        vertex = pending.popleft()
        side = colors[vertex]
        row = neighbors[vertex]
        added: Sequence[int] = ports.get(vertex, ())
        trial(1 + len(row) + len(added))
        for other in chain(row, added):
            if other not in core:
                continue
            incidences += 1
            if other not in colors:
                colors[other] = 1 - side
                pending.append(other)
            elif colors[other] == side:
                return None
    return incidences // 2 if len(colors) == len(core) else None
