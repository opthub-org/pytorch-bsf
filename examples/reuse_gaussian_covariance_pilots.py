"""Replay covariance calibration and reuse of the selected Gaussian sample mean."""

import numpy as np
from gaussian_covariance_pilots import _contrasts


def main() -> None:
    seed, trials, repeats = 20261221, 24_000, 6
    rng = np.random.default_rng(seed)
    sites = np.array([0.47, 0.5, 0.53])
    _, risks, _ = _contrasts(sites, 1.0)
    covariance = np.array([[1, 0.25, -0.15], [0.25, 0.7, 0.25], [-0.15, 0.25, 1]])
    factor = np.linalg.cholesky(covariance)
    noise = rng.normal(size=(trials, len(sites), repeats, 3)) @ factor.T
    means = noise.mean(axis=2)
    contrasts = noise - means[:, :, None, :]
    contrast_count = len(sites) * (repeats - 1)
    pooled = np.einsum("tkmi,tkmj->tij", contrasts, contrasts) / contrast_count
    estimated_risks = np.einsum("kij,tij->tk", risks, pooled) / repeats
    selected = np.argmin(estimated_risks, axis=1)
    observed_risks = np.einsum("tki,kij,tkj->tk", means, risks, means)
    exact = np.einsum("kij,ij->k", risks, covariance) / repeats

    print(f"seed={seed} trials={trials} scalar_readings={3 * repeats * len(sites)} usable_contrasts={contrast_count}")
    print("midpoint selections exact_conditional_risk observed_risk observed_mean_component")
    for j, site in enumerate(sites):
        used = selected == j
        count = int(np.count_nonzero(used))
        realized = observed_risks[used, j]
        mean_component = float(np.max(np.abs(means[used, j].mean(axis=0))))
        assert count > 100
        standard_error = realized.std(ddof=1) / np.sqrt(count)
        assert abs(realized.mean() - exact[j]) <= 5 * standard_error
        print(f"{site:g} {count} {exact[j]:.8g} {realized.mean():.8g} {mean_component:.7g}")


if __name__ == "__main__":
    main()
