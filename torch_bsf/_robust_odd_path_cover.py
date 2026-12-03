"""Scalar planning for row covers on cubic cores with private odd paths."""

from collections import deque
from typing import NamedTuple

from torch_bsf._robust_cut_budget import _ProportionalCutWork


class _PrivateOddPath(NamedTuple):
    first: int
    near: int
    far: int
    second: int
    first_demand: int
    middle_demand: int
    last_demand: int


class _OddPathCoverPlan(NamedTuple):
    paths: dict[tuple[int, int], _PrivateOddPath]
    floors: dict[int, int]
    colors: dict[int, int]
    demands: list[tuple[int, int, int]]
    maxima: dict[int, int]
    shore_prices: tuple[int, int]
    implications: int
    source_degree: int
    minimum_flow: int


def _odd_path_core_seed(neighbors: dict[int, set[int]], trial: _ProportionalCutWork) -> int | None:
    vertex = next(iter(neighbors))
    previous = None
    # A private vertex is at most two steps from a port in either direction.
    for _ in range(2):
        row = neighbors[vertex]
        trial(1 + len(row))
        if len(row) > 2:
            return vertex
        if len(row) != 2:
            return None
        previous, vertex = vertex, next(other for other in row if other != previous)
    return vertex if len(neighbors[vertex]) > 2 else None


def _trace_private_odd_path(
    port: int,
    near: int,
    neighbors: dict[int, set[int]],
    demands: dict[tuple[int, int], int],
    trial: _ProportionalCutWork,
) -> _PrivateOddPath | None:
    near_row = neighbors[near]
    trial(1 + len(near_row))
    (far,) = near_row - {port}
    far_row = neighbors[far]
    trial(1 + len(far_row))
    if len(far_row) != 2:
        return None
    (other,) = far_row - {near}
    if port == other or len(neighbors[other]) <= 2:
        return None
    trial(4)
    return _PrivateOddPath(
        port,
        near,
        far,
        other,
        demands[min(port, near), max(port, near)],
        demands[min(near, far), max(near, far)],
        demands[min(far, other), max(far, other)],
    )


class _OddPathTopology(NamedTuple):
    paths: dict[tuple[int, int], _PrivateOddPath]
    colors: dict[int, int]
    ordinary: tuple[int, int, int]
    floors: dict[int, int]
    raw_maxima: dict[int, int]
    private_maxima: int
    minimum_flow: int


def _trace_odd_path_core(
    neighbors: dict[int, set[int]], demands: dict[tuple[int, int], int], seed: int, trial: _ProportionalCutWork
) -> _OddPathTopology | None:
    colors = {seed: 0}
    pending = deque([seed])
    private: set[int] = set()
    paths: dict[tuple[int, int], _PrivateOddPath] = {}
    ordinary = None
    floors: dict[int, int] = {}
    raw_maxima: dict[int, int] = {}
    private_maxima = minimum_flow = 0
    while pending:
        port = pending.popleft()
        row = neighbors[port]
        trial(1 + len(row))
        degree = 0
        for other in row:
            if len(neighbors[other]) != 2:
                if port < other:
                    trial(2)
                    if ordinary is not None:
                        return None
                    ordinary = (port, other, demands[port, other])
                continue
            degree += 1
            if other in private:
                continue
            path = _trace_private_odd_path(port, other, neighbors, demands, trial)
            if path is None or path.far in private or not _add_odd_path(path, paths, colors, pending):
                return None
            private.update((other, path.far))
            second, a, middle, c = path.second, path.first_demand, path.middle_demand, path.last_demand
            # The conditional private optimum at port counts p, q is
            # max(middle, a-p, c-q, a+c-p-q). At unit prices, its savings
            # fund repairs to both port floors and the folded edge.
            floors[port] = max(floors.get(port, 0), a - middle)
            floors[second] = max(floors.get(second, 0), c - middle)
            raw_maxima[port] = max(raw_maxima.get(port, 0), a)
            raw_maxima[second] = max(raw_maxima.get(second, 0), c)
            private_maxima += max(a, middle) + max(c, middle)
            minimum_flow += 2 * middle
        if degree != 3:
            return None
    if ordinary is None or len(colors) + len(private) != len(neighbors):
        return None
    return _OddPathTopology(paths, colors, ordinary, floors, raw_maxima, private_maxima, minimum_flow)


def _add_odd_path(
    path: _PrivateOddPath,
    paths: dict[tuple[int, int], _PrivateOddPath],
    colors: dict[int, int],
    pending: deque[int],
) -> bool:
    first, second = path.first, path.second
    key = min(first, second), max(first, second)
    if key in paths or colors.get(second) == colors[first]:
        return False
    if second not in colors:
        colors[second] = 1 - colors[first]
        pending.append(second)
    paths[key] = path
    return True


def _plan_odd_path_cover(
    neighbors: dict[int, set[int]], demands: dict[tuple[int, int], int], trial: _ProportionalCutWork
) -> _OddPathCoverPlan | None:
    seed = _odd_path_core_seed(neighbors, trial)
    if seed is None:
        return None
    topology = _trace_odd_path_core(neighbors, demands, seed, trial)
    if topology is None:
        return None
    paths, colors, (u, v, direct_demand), floors, raw_maxima, private_maxima, minimum_flow = topology
    if direct_demand > floors[u] + floors[v]:
        return None

    weights, maxima, prices, implications = _odd_path_residual_demands(paths, floors, colors, trial)
    trial(len(colors))
    raw_maxima[u] = max(raw_maxima[u], direct_demand)
    raw_maxima[v] = max(raw_maxima[v], direct_demand)
    source_degree = private_maxima + sum(raw_maxima.values())
    return _OddPathCoverPlan(paths, floors, colors, weights, maxima, prices, implications, source_degree, minimum_flow)


def _odd_path_residual_demands(
    paths: dict[tuple[int, int], _PrivateOddPath],
    floors: dict[int, int],
    colors: dict[int, int],
    trial: _ProportionalCutWork,
) -> tuple[list[tuple[int, int, int]], dict[int, int], tuple[int, int], int]:
    maxima: dict[int, int] = {}
    prices = [0, 0]
    implications = 0
    demands = []
    for (u, v), path in paths.items():
        trial(1)
        # The opposite floor cancels the opposite excess above the middle
        # demand. Adding a port's floor to its residual cap therefore stays
        # within that port's original maximum incident demand.
        demand = path.first_demand + path.last_demand - path.middle_demand - floors[u] - floors[v]
        if demand <= 0:
            continue
        implications += demand
        demands.append((u, v, demand))
        for port in (u, v):
            old = maxima.get(port, 0)
            if demand > old:
                maxima[port] = demand
                prices[colors[port]] += demand - old
    return demands, maxima, (prices[0], prices[1]), implications
