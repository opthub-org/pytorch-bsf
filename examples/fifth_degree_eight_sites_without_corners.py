"""Replay quintic designs with and without vertex neighborhoods."""

import numpy as np
import torch

from torch_bsf import BezierSpace
from torch_bsf.optimization import gram_matrix


def main() -> None:
    seed = 20261214
    rng = np.random.default_rng(seed)
    trials, width, limit = 4096, 9, 0.75
    uniform = rng.dirichlet(np.ones(3), size=(trials, width))
    retained = []
    remaining = trials * width
    while remaining:
        candidates = rng.dirichlet(np.ones(3), size=2 * remaining)
        accepted = candidates[candidates.max(axis=1) <= limit][:remaining]
        retained.append(accepted)
        remaining -= len(accepted)
    trimmed = np.concatenate(retained).reshape(trials, width, 3)

    space = BezierSpace.simplex(dimension=2, degree=5)
    proper = [space.control_index((i, j, 5 - i - j)) for i in range(1, 4) for j in range(1, 5 - i)]
    gram = gram_matrix(space)[proper][:, proper]
    percentiles = torch.tensor([0.5, 0.9, 0.99], dtype=torch.float64)
    print(f"seed={seed} trials={trials}")
    print("design rows median_risk 90th_percentile 99th_percentile")
    for name, sites in (("uniform", uniform), ("without_vertex_neighborhoods", trimmed)):
        barycentric = torch.from_numpy(sites.reshape(-1, 3))
        basis = space.basis(barycentric).to_dense()[:, proper].reshape(trials, width, len(proper))
        previous = torch.full((trials,), torch.inf, dtype=torch.float64)
        for rows in (7, 8, 9):
            _, singular, right = torch.linalg.svd(basis[:, :rows], full_matrices=False)
            risk = (((right @ gram) * right).sum(dim=-1) / singular.square()).sum(dim=-1)
            assert (risk <= previous * (1 + 1e-10)).all()
            previous = risk
            print(name, rows, *(f"{value:.6g}" for value in torch.quantile(risk, percentiles).tolist()))


if __name__ == "__main__":
    main()
