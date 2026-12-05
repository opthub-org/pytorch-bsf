"""Replay Gaussian mean risk with known and unknown replicate dependence."""

import numpy as np
from gaussian_covariance_pilots import _contrasts


def main() -> None:
    seed, trials = 20261222, 30_000
    rng = np.random.default_rng(seed)
    sites = np.array([0.5, 0.53])
    _, risk_matrices, _ = _contrasts(sites, 1.0)
    covariance = np.array([[1, 0.25, -0.15], [0.25, 0.7, 0.25], [-0.15, 0.25, 1]])
    factor = np.linalg.cholesky(covariance)
    energies = np.einsum("kij,ij->k", risk_matrices, covariance)

    indices = np.arange(5)
    serial_covariance = 0.4 ** np.abs(indices[:, None] - indices)
    weights = np.linalg.solve(serial_covariance, np.ones(len(indices)))
    precision = weights.sum()
    independent = rng.normal(size=(trials, len(indices), 3)) @ factor.T
    serial = np.linalg.cholesky(serial_covariance) @ independent
    mean = (weights / precision) @ serial
    realized = np.einsum("ni,ij,nj->n", mean, risk_matrices[0], mean).mean()
    assert abs(realized / (energies[0] / precision) - 1) < 0.035
    print(f"seed={seed} trials={trials} precision_sum={precision:.8g}")
    print(f"serial_mean_risk={realized:.8g} exact={energies[0] / precision:.8g}")

    counts = np.array([6, 8])
    base_errors = [rng.normal(size=(trials, int(count), 3)) @ factor.T for count in counts]
    shared = rng.normal(size=(2, trials, 3)) @ factor.T
    upper = energies[1] / energies[0]
    lower = upper * counts[0] / counts[1]
    print(f"risk_ratio_bounds=({lower:.8g}, {upper:.8g})")
    print("common_error_scale baseline_risk baseline_exact candidate_risk candidate_exact exact_ratio")
    for common in (0.0, 0.3, 2.0, 20.0):
        exact = (common + 1 / counts) * energies
        risk = []
        for rows, shift, matrix in zip(base_errors, shared, risk_matrices, strict=True):
            observations = rows + np.sqrt(common) * shift[:, None]
            means = observations.mean(axis=1)
            residuals = observations - means[:, None]
            assert np.allclose(residuals, rows - rows.mean(axis=1, keepdims=True), atol=1e-13, rtol=0)
            risk.append(np.einsum("ni,ij,nj->n", means, matrix, means).mean())
        assert np.all(np.abs(np.array(risk) / exact - 1) < 0.04)
        ratio = exact[1] / exact[0]
        assert lower - 1e-14 <= ratio <= upper
        print(f"{common:.6g} {risk[0]:.8g} {exact[0]:.8g} {risk[1]:.8g} {exact[1]:.8g} {ratio:.8g}")


if __name__ == "__main__":
    main()
