"""Tight vertex covers with a bipartite core and small two-terminal pieces."""

from collections import deque
from collections.abc import Collection, Iterator, Sequence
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


def _plan_two_terminal_cover(
    neighbors: dict[int, set[int]], trial: _ProportionalCutWork
) -> _TwoTerminalPlan | _EqualityTerminalPlan | None:
    shore_size = 2
    private, core, has_degree_six, only_centers = _two_terminal_partition(neighbors, 4, trial)
    if not private and has_degree_six:
        shore_size = 3
        private, core, _, only_centers = _two_terminal_partition(neighbors, 6, trial)
    if not private or not core:
        return None
    if only_centers:
        return _plan_equality_terminal_cover(neighbors, private, core, trial)
    trial(len(private))
    unseen = private.copy()
    gadgets = []
    while unseen:
        gadget = _two_terminal_private_component(neighbors, core, unseen, shore_size, trial)
        if gadget is None:
            return None
        gadgets.append(gadget)
    edge_count = _two_terminal_augmented_bipartite_edges(neighbors, core, gadgets, trial)
    if edge_count is None:
        return None
    return _TwoTerminalPlan(core, edge_count, gadgets)


def _two_terminal_partition(
    neighbors: dict[int, set[int]], private_degree: int, trial: _ProportionalCutWork
) -> tuple[set[int], set[int], bool, bool]:
    trial(len(neighbors))
    private: set[int] = set()
    core: set[int] = set()
    has_degree_six = False
    only_centers = True
    for vertex, row in neighbors.items():
        degree = len(row)
        if degree <= private_degree:
            private.add(vertex)
            only_centers &= degree == 2
        else:
            core.add(vertex)
            has_degree_six |= degree == 6
    return private, core, has_degree_six, only_centers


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
    colors: dict[int, bool] = {}
    incidences = 0
    for seed in plan.core:
        trial(1)
        if seed in colors:
            continue
        colors[seed] = False
        pending = deque([seed])
        while pending:
            vertex = pending.popleft()
            trial(1)
            opposite = not colors[vertex]
            for other in _equality_terminal_neighbors(neighbors, plan, vertex):
                trial(1)
                if other not in plan.core:
                    continue
                incidences += 1
                if other not in colors:
                    pending.append(other)
                    colors[other] = opposite
                elif colors[other] != opposite:
                    return None
    return incidences // 2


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
    neighbors: dict[int, set[int]], core: set[int], gadgets: Sequence[_TwoTerminalGadget], trial: _ProportionalCutWork
) -> int | None:
    # Replace each connected private piece by its port edge. Because the
    # original component is connected, the augmented core needs one seed.
    # Charge both port incidences here and again when traversing them.
    trial(2 * len(gadgets))
    ports: dict[int, list[int]] = {}
    for gadget in gadgets:
        ports.setdefault(gadget.first, []).append(gadget.second)
        ports.setdefault(gadget.second, []).append(gadget.first)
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
