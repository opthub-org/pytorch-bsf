"""Replay calibration of covariance risk intervals with Gaussian pilot pairs."""

from math import ceil, log, sqrt

import numpy as np
import torch
from numpy.typing import NDArray

from torch_bsf import BezierSpace
from torch_bsf.optimization import gram_matrix

Array = NDArray[np.float64]


def _contrasts(candidates: Array, ceiling: float) -> tuple[Array, Array, Array]:
    space = BezierSpace.simplex(1, degree=2)
    x = torch.from_numpy(candidates)
    sites = torch.stack((torch.zeros_like(x), x, torch.ones_like(x)), dim=1)
    coordinates = torch.stack((1 - sites, sites), dim=-1).reshape(-1, 2)
    designs = space.basis(coordinates).to_dense().reshape(len(x), 3, 3)
    inverse = torch.linalg.inv(designs)
    matrices = (inverse.mT @ gram_matrix(space) @ inverse).numpy()
    reference = matrices[len(candidates) // 2]
    return matrices - ceiling * reference, matrices, reference


def main() -> None:
    seed, trials, width = 20261219, 128, 3
    eta, alpha, ceiling = 0.25, 0.05, 1.03
    net_pairs = ceil(32 / eta**2 * (width * log(9) + log(2 / alpha)))
    limit = eta / (1 + sqrt(1 - eta**2))
    gaussian_pairs = ceil(((sqrt(width) + sqrt(2 * log(2 / alpha))) / limit) ** 2)
    rng = np.random.default_rng(seed)
    covariance = np.array([[1, 0.25, -0.15], [0.25, 0.7, 0.2], [-0.15, 0.2, 1.5]])
    factor = np.linalg.cholesky(covariance)
    factor_inverse = np.linalg.inv(factor)
    candidates = np.linspace(0.35, 0.65, 61)
    contrasts, risks, reference = _contrasts(candidates, ceiling)
    uniform_count = int(np.count_nonzero(np.linalg.eigvalsh(contrasts)[:, -1] <= 0))
    ratios = np.einsum("nij,ij->n", risks, covariance) / np.sum(reference * covariance)
    plans = (
        ("net", net_pairs, 1 - eta, 1 + eta),
        ("singular_values", gaussian_pairs, (1 - limit) ** 2, (1 + limit) ** 2),
    )
    print(f"seed={seed} trials={trials} candidates={len(candidates)} ceiling={ceiling:g}")
    print(f"all_covariance_accepted={uniform_count}")
    print("plan pilot_pairs scalar_pilot_readings covered_trials mean_accepted highest_true_risk_factor")
    for label, pairs, low, high in plans:
        midpoint = (1 / low + 1 / high) / 2
        half_width = (high - low) / (high + low)
        assert abs(half_width - eta) < 1e-12
        accepted_counts, maximum_ratios = [], []
        covered = 0
        for _ in range(trials):
            differences = rng.normal(size=(pairs, width)) @ factor.T
            sample = differences.T @ differences / pairs
            sample_eigenvalues = np.linalg.eigvalsh(factor_inverse @ sample @ factor_inverse.T)
            on_interval = sample_eigenvalues[0] >= low and sample_eigenvalues[-1] <= high
            interval_factor = np.linalg.cholesky(midpoint * sample)
            eigenvalues = np.linalg.eigvalsh(interval_factor.T @ contrasts @ interval_factor)
            accepted = (eigenvalues.sum(axis=1) + half_width * np.abs(eigenvalues).sum(axis=1)) <= 0
            assert accepted.any()
            accepted_counts.append(np.count_nonzero(accepted))
            maximum_ratios.append(np.max(ratios[accepted]))
            if on_interval:
                covered += 1
                assert maximum_ratios[-1] <= ceiling + 1e-12
        print(f"{label} {pairs} {2 * pairs * width} {covered} {np.mean(accepted_counts):.7g} {max(maximum_ratios):.7g}")


if __name__ == "__main__":
    main()
