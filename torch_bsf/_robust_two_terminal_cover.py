"""Tight vertex covers with a bipartite core and small two-terminal pieces."""

from collections import deque
from collections.abc import Collection, Sequence
from typing import NamedTuple

from torch_bsf._robust_cut_budget import _ProportionalCutWork


class _TwoTerminalGadget(NamedTuple):
    first: int
    second: int
    hub: int
    first_group: tuple[int, ...]
    second_group: tuple[int, ...]


class _TwoTerminalPlan(NamedTuple):
    colors: dict[int, int]
    core_edges: int
    gadgets: list[_TwoTerminalGadget]


def _plan_two_terminal_cover(neighbors: dict[int, set[int]], trial: _ProportionalCutWork) -> _TwoTerminalPlan | None:
    trial(len(neighbors))
    private: set[int] = set()
    core: set[int] = set()
    for vertex, row in neighbors.items():
        (private if len(row) <= 4 else core).add(vertex)
    if not private or not core:
        return None
    trial(len(private))
    unseen = private.copy()
    gadgets = []
    while unseen:
        gadget = _two_terminal_private_component(neighbors, core, unseen, trial)
        if gadget is None:
            return None
        gadgets.append(gadget)
    coloring = _two_terminal_core_coloring(neighbors, core, trial)
    if coloring is None:
        return None
    colors, core_edges = coloring
    trial(2 * len(gadgets))
    if any(colors[gadget.first] == colors[gadget.second] for gadget in gadgets):
        return None
    return _TwoTerminalPlan(colors, core_edges, gadgets)


def _two_terminal_private_component(
    neighbors: dict[int, set[int]], core: set[int], unseen: set[int], trial: _ProportionalCutWork
) -> _TwoTerminalGadget | None:
    group = [unseen.pop()]
    hubs = []
    attachments: dict[int, list[int]] = {}
    for vertex in group:
        row = neighbors[vertex]
        trial(1 + len(row))
        if len(row) != 4:
            return None
        port = None
        for other in row:
            if other in unseen:
                unseen.remove(other)
                group.append(other)
                if len(group) > 5:
                    return None
            if other in core:
                if port is not None:
                    return None
                port = other
        if port is None:
            hubs.append(vertex)
        else:
            attachments.setdefault(port, []).append(vertex)
    return _two_terminal_gadget(neighbors, hubs, attachments, trial)


def _two_terminal_gadget(
    neighbors: dict[int, set[int]],
    hubs: Sequence[int],
    attachments: dict[int, list[int]],
    trial: _ProportionalCutWork,
) -> _TwoTerminalGadget | None:
    if len(hubs) != 1 or len(attachments) != 2:
        return None
    (first, first_group), (second, second_group) = attachments.items()
    if len(first_group) != 2 or len(second_group) != 2:
        return None
    hub = hubs[0]
    trial(20)
    # Each private vertex has degree four. Checking the hub and opposite
    # pair fixes the other three edges of every attached vertex.
    if not (
        _attached_pair(neighbors, hub, first_group, second_group) and _attached_pair(neighbors, hub, second_group, first_group)
    ):
        return None
    return _TwoTerminalGadget(first, second, hub, tuple(first_group), tuple(second_group))


def _attached_pair(neighbors: dict[int, set[int]], hub: int, first: Collection[int], second: Collection[int]) -> bool:
    return all(hub in neighbors[vertex] and all(other in neighbors[vertex] for other in second) for vertex in first)


def _two_terminal_core_coloring(
    neighbors: dict[int, set[int]], core: set[int], trial: _ProportionalCutWork
) -> tuple[dict[int, int], int] | None:
    colors: dict[int, int] = {}
    incidences = 0
    trial(len(core))
    for seed in core:
        if seed in colors:
            continue
        colors[seed] = 0
        pending = deque([seed])
        while pending:
            vertex = pending.popleft()
            side = colors[vertex]
            row = neighbors[vertex]
            trial(1 + len(row))
            for other in row:
                if other not in core:
                    continue
                incidences += 1
                if other not in colors:
                    colors[other] = 1 - side
                    pending.append(other)
                elif colors[other] == side:
                    return None
    return colors, incidences // 2
