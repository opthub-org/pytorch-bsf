"""Replay covariance-uniform risk for randomized PyTorch-BSF interpolation."""

from math import isclose

import numpy as np
import torch
from numpy.typing import NDArray

from torch_bsf import BezierSpace, Points, SimploidalSet
from torch_bsf.optimization import gram_matrix


def _changing_loop_variance() -> None:
    domain = SimploidalSet()
    loop = domain.add_simplex(1)
    domain.identify(loop.face(0, 1), loop.face(0, 0))
    space = BezierSpace.on_set(domain, degree=2)
    gram = gram_matrix(space)
    variance_slope = 1.25

    def risk_ratio(offset: float) -> float:
        coordinates = torch.tensor(((1, 0), (0.5 - offset, 0.5 + offset)), dtype=torch.float64)
        points = Points.from_cells(space, [(loop, coordinates)])
        inverse = torch.linalg.inv(space.basis(points).to_dense())
        energies = (inverse.T @ gram @ inverse).diagonal()
        return float((energies[0] + (1 + variance_slope * offset) * energies[1]) / (11 / 15))

    step = 1e-4
    plus, minus = risk_ratio(step), risk_ratio(-step)
    linear = (plus - minus) / (2 * step)
    quadratic = (plus + minus - 2) / (2 * step**2)
    assert isclose(linear, 8 * variance_slope / 11, rel_tol=1e-6)
    assert isclose(quadratic, 48 / 11, rel_tol=1e-6)
    print(f"varying_loop_variance_linear={linear:.8g} quadratic={quadratic:.8g}")


def main() -> None:
    space = BezierSpace.simplex(1, degree=3)

    def design(x: NDArray[np.float64]) -> NDArray[np.float64]:
        coordinates = torch.from_numpy(np.stack((1 - x, x), axis=-1)).reshape(-1, 2)
        return space.basis(coordinates).to_dense().numpy().reshape(*x.shape, space.n_controls)

    centers = np.arange(4) / 3
    reference = design(centers)
    gram = gram_matrix(space).numpy()
    factor = np.linalg.cholesky(gram).T
    factor_inverse = np.linalg.inv(factor)
    a = factor @ np.linalg.inv(reference)
    moving = a[:, 1:3]
    norms = np.linalg.norm(moving, axis=0)
    cardinal_alignment = np.linalg.norm(moving / norms, ord=2)

    seed, trials, half_width = 20261218, 40_000, 0.1
    rng = np.random.default_rng(seed)
    offsets = rng.uniform(-half_width, half_width, size=(2, trials))
    rows = design(centers[1:3, None] + offsets)
    deviations = ((rows - reference[1:3, None]) @ factor_inverse) * norms[:, None, None]
    distances = np.linalg.norm(deviations, axis=-1)

    print(f"seed={seed} proposed={trials} cardinal_alignment={cardinal_alignment:.8g}")
    print("epsilon mean_proposals lowest_risk_factor highest_risk_factor certificate")
    for epsilon in (0.4, 0.2, 0.1):
        radius = epsilon / (np.sqrt(2) * cardinal_alignment)
        designs = np.repeat(reference[None, ...], 256, axis=0)
        proposal_count = 0.0
        for index, (values, distance) in enumerate(zip(rows, distances, strict=True), start=1):
            accepted = values[distance <= radius]
            assert len(accepted)
            designs[:, index] = accepted[rng.integers(len(accepted), size=len(designs))]
            proposal_count += trials / len(accepted)
        normalized = a @ designs @ factor_inverse
        inverse = np.linalg.inv(normalized)
        _, singular, right = np.linalg.svd(inverse)
        lower, upper = float(singular[:, -1].min() ** 2), float(singular[:, 0].max() ** 2)
        certificate = (1 - epsilon) ** -2
        assert lower >= (1 + epsilon) ** -2 and upper <= certificate

        worst = int(np.argmax(singular[:, 0]))
        noise_direction = np.linalg.solve(a, right[worst, 0])
        reference_risk = np.linalg.norm(a @ noise_direction) ** 2
        moved_risk = np.linalg.norm(factor @ np.linalg.solve(designs[worst], noise_direction)) ** 2
        assert abs(moved_risk / reference_risk - upper) < 1e-12
        print(f"{epsilon:.7g} {proposal_count:.8g} {lower:.8g} {upper:.8g} {certificate:.8g}")
    _changing_loop_variance()


if __name__ == "__main__":
    main()
