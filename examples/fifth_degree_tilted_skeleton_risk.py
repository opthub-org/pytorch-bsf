"""Replay finite-moment quintic allocations with Beta and Dirichlet sites."""

from itertools import combinations

import numpy as np
import torch
from quartic_triangle_risk_moments import _risk

from torch_bsf import BezierSpace, Points
from torch_bsf.optimization import gram_matrix
from torch_bsf.sampling import skeleton_finite_sample_risk


def _design(rng: np.random.Generator, shape: float, edge_rows: int, interior_rows: int) -> Points:
    chunks = [np.eye(3)]
    for left, right in combinations(range(3), 2):
        edge = np.zeros((edge_rows, 3))
        edge[:, left] = rng.beta(shape, shape, size=edge_rows)
        edge[:, right] = 1 - edge[:, left]
        chunks.append(edge)
    chunks.append(rng.dirichlet((shape,) * 3, size=interior_rows))
    return Points(torch.from_numpy(np.concatenate(chunks)))


def _replay_interior_quantiles(space: BezierSpace, gram: torch.Tensor, proper: list[int]) -> None:
    rng = np.random.default_rng(20261206)
    trials = 4096
    proper_gram = gram[proper][:, proper]
    quantiles = torch.tensor((0.5, 0.9, 0.99), dtype=torch.float64)
    print(f"interior_seed=20261206 trials={trials}")
    print("shapes rows median_risk 90th_percentile 99th_percentile")
    for rows, shapes in ((27, (1.0, 1.0, 1.0)), (27, (1.25, 1.5, 1.5)), (8, (1.3, 1.3, 1.3))):
        sites = torch.from_numpy(rng.dirichlet(shapes, size=(trials, rows)))
        design = space.basis(sites.reshape(-1, 3)).to_dense()[:, proper].reshape(trials, rows, len(proper))
        _, singular, right = torch.linalg.svd(design, full_matrices=False)
        energy = ((right @ proper_gram) * right).sum(dim=-1)
        risks = (energy / singular.square()).sum(dim=-1)
        print(shapes, rows, *(f"{value:.7g}" for value in torch.quantile(risks, quantiles).tolist()))


def main() -> None:
    space = BezierSpace.simplex(dimension=2, degree=5)
    rng = np.random.default_rng(20261211)
    trials = 128
    print(f"seed=20261211 trials={trials}")
    print("target_moment shape edge_rows interior_rows total_rows median_risk 90th_percentile 99th_percentile")
    for order, edge_rows, interior_rows in ((1, 8, 8), (2, 16, 12)):
        for shape in (1.0, 21 / 20):
            risks = []
            for _ in range(trials):
                points = _design(rng, shape, edge_rows, interior_rows)
                assert len(points) == 3 + 3 * edge_rows + interior_rows
                risks.append(skeleton_finite_sample_risk(space, points))
            assert np.isfinite(risks).all()
            quantiles = np.quantile(risks, (0.5, 0.9, 0.99))
            print(order, shape, edge_rows, interior_rows, len(points), *(f"{value:.7g}" for value in quantiles))

    gram = gram_matrix(space)
    proper = [space.control_index((i, j, 5 - i - j)) for i in range(1, 4) for j in range(1, 5 - i)]
    print("interior_shapes rows median_risk 90th_percentile 99th_percentile")
    for shapes in ((1, 1, 1), (1.25, 1.5, 1.5)):
        designs = rng.dirichlet(shapes, size=(trials, 18))[..., :2].tolist()
        risks = [_risk(space, gram, proper, [tuple(point) for point in design]) for design in designs]
        print(shapes, 18, *(f"{value:.7g}" for value in np.quantile(risks, (0.5, 0.9, 0.99))))
    _replay_interior_quantiles(space, gram, proper)


if __name__ == "__main__":
    main()
