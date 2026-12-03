"""Tight vertex covers with a bipartite core and small two-terminal pieces."""

from collections import deque
from collections.abc import Collection, Sequence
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


def _plan_two_terminal_cover(neighbors: dict[int, set[int]], trial: _ProportionalCutWork) -> _TwoTerminalPlan | None:
    shore_size = 2
    private, core, has_degree_six = _two_terminal_partition(neighbors, 4, trial)
    if not private and has_degree_six:
        shore_size = 3
        private, core, _ = _two_terminal_partition(neighbors, 6, trial)
    if not private or not core:
        return None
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
) -> tuple[set[int], set[int], bool]:
    trial(len(neighbors))
    private: set[int] = set()
    core: set[int] = set()
    has_degree_six = False
    for vertex, row in neighbors.items():
        degree = len(row)
        (private if degree <= private_degree else core).add(vertex)
        has_degree_six |= degree == 6
    return private, core, has_degree_six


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
