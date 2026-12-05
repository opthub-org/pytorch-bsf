"""Add the smallest subset of reference sites needed for a quintic risk ceiling."""

from itertools import combinations

import torch

from torch_bsf import BezierSpace
from torch_bsf.optimization import gram_matrix


def _risk(eigenvalues: torch.Tensor) -> float:
    if eigenvalues.min() <= 0:
        return float("inf")
    return float(eigenvalues.reciprocal().sum())


def _relaxed_risk(eigenvalues: torch.Tensor, count: int, trace_budget: float) -> float:
    spectrum = eigenvalues.clamp_min(0)
    for active in range(1, count + 1):
        level = (trace_budget + spectrum[:active].sum()) / active
        if active == count or level <= spectrum[active]:
            break
    spectrum[:count] = torch.maximum(spectrum[:count], level)
    return _risk(spectrum)


def _added_count(rows: torch.Tensor, fixed: torch.Tensor, ceiling: float, tau: float) -> tuple[int, int, int, float]:
    information = rows.T @ rows
    eigenvalues, eigenvectors = torch.linalg.eigh(information)
    prior = _risk(eigenvalues)
    if prior <= ceiling:
        return 0, 0, 0, prior

    projected = fixed @ eigenvectors[:, eigenvalues < tau]
    bound = projected.shape[1]
    choices = range(len(fixed))
    determinant_subset = max(
        combinations(choices, bound),
        key=lambda subset: float(torch.linalg.slogdet(projected[list(subset)]).logabsdet),
    )

    def risk_with(subset: tuple[int, ...]) -> float:
        added = fixed[list(subset)]
        return _risk(torch.linalg.eigvalsh(information + added.T @ added))

    certified = risk_with(determinant_subset)
    assert certified <= ceiling * (1 + 1e-10)
    max_energy = float(fixed.square().sum(dim=1).max())
    first = next(
        count
        for count in range(1, bound + 1)
        if _relaxed_risk(eigenvalues, count, count * max_energy) <= ceiling * (1 + 1e-10)
    )
    for count in range(first, bound):
        for subset in combinations(choices, count):
            repaired = risk_with(subset)
            if repaired <= ceiling:
                return first, bound, count, repaired
    return first, bound, bound, certified


def main() -> None:
    space = BezierSpace.simplex(dimension=2, degree=5)
    proper = [space.control_index((i, j, 5 - i - j)) for i in range(1, 4) for j in range(1, 5 - i)]
    gram = gram_matrix(space)[proper][:, proper]
    lower = torch.linalg.cholesky(gram)

    def whiten(points: torch.Tensor) -> torch.Tensor:
        proper_basis = space.basis(points).to_dense()[:, proper]
        return torch.linalg.solve_triangular(lower, proper_basis.T, upper=False).T

    dtype = torch.float64
    lattice = torch.tensor([(i, j, 2 - i - j) for i in range(3) for j in range(3 - i)], dtype=dtype) / 2
    fixed = whiten(0.12 + 0.64 * lattice)
    spectrum = torch.linalg.eigvalsh(fixed.T @ fixed)
    dimensions = len(proper)
    a = float(spectrum[0]) / (1 + dimensions**2 // 4)
    b = 1 + float(spectrum[-1]) / a

    seed, trials = 20261213, 1024
    generator = torch.Generator().manual_seed(seed)
    uniform = torch.rand((trials, 8, 3), dtype=dtype, generator=generator)
    exponential = -uniform.clamp_min(torch.finfo(dtype).tiny).log()
    sites = exponential / exponential.sum(dim=-1, keepdim=True)
    rows = whiten(sites.reshape(-1, 3)).reshape(trials, 8, dimensions)
    print(f"seed={seed} trials={trials}")
    print("risk_ceiling mean_lower_count mean_certified_count mean_minimal_count max_risk_after_adding")
    for factor in (1.1, 2.0, 5.0):
        ceiling = factor * dimensions / a
        tau = b * dimensions / (ceiling - dimensions / a)
        results = [_added_count(draw, fixed, ceiling, tau) for draw in rows]
        minima, bounds, counts, risks = zip(*results, strict=True)
        print(
            f"{ceiling:.7g} {sum(minima) / trials:.7g} {sum(bounds) / trials:.7g} {sum(counts) / trials:.7g} {max(risks):.7g}"
        )


if __name__ == "__main__":
    main()
