"""Compare replicate allocation across alternative Bezier site designs."""

from itertools import product

import torch
from matrix_replicate_batches import _minimax_weights

from torch_bsf import BezierSpace
from torch_bsf.optimization import gram_matrix


def _balanced_choices(budget: int, opening: int, price: int) -> list[tuple[int, ...]]:
    choices: list[tuple[int, ...]] = [()]
    for groups in range(1, budget // (opening + price) + 1):
        for total in range(groups, (budget - groups * opening) // price + 1):
            smaller, larger = divmod(total, groups)
            choices.append((smaller,) * (groups - larger) + (smaller + 1,) * larger)
    return choices


def main() -> None:
    space = BezierSpace.simplex(1, degree=1)
    sites = torch.tensor(((1.0, 0.0), (0.0, 1.0), (0.75, 0.25), (0.25, 0.75)), dtype=torch.float64)
    rows = space.basis(sites).to_dense()
    types = (rows[:1], rows[1:2], rows[2:])
    gram = gram_matrix(space)
    budget = 13
    costs = ((1, 1), (2, 1), (4, 2))
    scenarios = (
        (
            (sites.new_tensor([[1]]), sites.new_tensor([[2]])),
            (sites.new_tensor([[0]]), sites.new_tensor([[1]])),
            (sites.new_tensor([[3, 0], [0, 2]]), sites.new_tensor([[6, 1], [1, 8]])),
        ),
        (
            (sites.new_tensor([[0]]), sites.new_tensor([[1]])),
            (sites.new_tensor([[2]]), sites.new_tensor([[3]])),
            (sites.new_tensor([[3, 1], [1, 3]]), sites.new_tensor([[9, 0], [0, 6]])),
        ),
    )

    options = [_balanced_choices(budget, h, c) for h, c in costs]
    designs = {}
    for allocation in product(*options):
        cost = sum(h * len(counts) + c * sum(counts) for (h, c), counts in zip(costs, allocation, strict=True))
        if cost > budget or not (allocation[2] or (allocation[0] and allocation[1])):
            continue
        plan = tuple((kind, depth) for kind, depths in enumerate(allocation) for depth in depths)
        designs[plan] = torch.cat([types[kind] for kind, _ in plan])

    def batch_covariance(plan: tuple[tuple[int, int], ...], scenario: tuple) -> torch.Tensor:
        return torch.block_diag(*(scenario[kind][0] + scenario[kind][1] / depth for kind, depth in plan))

    def oracle(scenario: tuple) -> torch.Tensor:
        risks = []
        for plan, design in designs.items():
            covariance = batch_covariance(plan, scenario)
            information = design.T @ torch.linalg.solve(covariance, design)
            risks.append(torch.linalg.solve(information, gram).trace())
        return torch.stack(risks).min()

    benchmarks = [oracle(scenario) for scenario in scenarios]
    results = {}
    for plan, design in designs.items():
        vertices = torch.stack(
            [batch_covariance(plan, scenario) / value for scenario, value in zip(scenarios, benchmarks, strict=True)]
        )
        results[plan] = _minimax_weights(vertices, design, gram)
    best = min(results, key=lambda plan: results[plan][0])
    upper, weights = results[best]
    torch.testing.assert_close(weights @ designs[best], torch.eye(rows.shape[1], dtype=weights.dtype))
    single = min(bound for plan, (bound, _) in results.items() if len({kind for kind, _ in plan}) == 1)
    assert upper < single and {kind for kind, _ in best} >= {0, 1}
    print(f"batch_types_and_depths={best} worst_relative_risk={upper:.9g} one_design_relative_risk={single:.9g}")

    print("vertex_mixture relative_risk")
    for step in range(5):
        mix = step / 4
        scenario = tuple((torch.lerp(s, t, mix), torch.lerp(v, w, mix)) for (s, v), (t, w) in zip(*scenarios, strict=True))
        actual = weights @ batch_covariance(best, scenario) @ weights.T
        ratio = (gram @ actual).trace() / oracle(scenario)
        assert ratio.item() <= upper + 1e-12
        print(f"{mix} {ratio:.9g}")


if __name__ == "__main__":
    main()
