"""Compare calibration cost with proposal savings on a finite design set."""

from math import ceil, floor, log, sqrt

import numpy as np
from gaussian_covariance_pilots import _contrasts


def main() -> None:
    seed, trials, width = 20261220, 128, 3
    eta, alpha, ceiling, safeguard = 0.25, 0.05, 1.03, 1.06
    b = eta / (1 + sqrt(1 - eta**2))
    pairs = ceil(((sqrt(width) + sqrt(2 * log(2 / alpha))) / b) ** 2)
    pilot_cost = 2 * pairs * width
    rng = np.random.default_rng(seed)
    true_covariance = np.array([[1, 0.25, -0.15], [0.25, 0.7, 0.2], [-0.15, 0.2, 1.5]])
    factor = np.linalg.cholesky(true_covariance)
    candidates = np.linspace(0.35, 0.65, 61)
    contrasts, risks, reference = _contrasts(candidates, ceiling)
    base = np.linalg.eigvalsh(contrasts)[:, -1] <= 0
    guard = np.linalg.eigvalsh(risks - safeguard * reference)[:, -1] <= 0
    ratios = np.einsum("nij,ij->n", risks, true_covariance) / np.sum(reference * true_covariance)
    base_probability = np.mean(base)
    assert base_probability > 0

    pilot_probabilities = []
    for _ in range(trials):
        differences = rng.normal(size=(pairs, width)) @ factor.T
        sample = differences.T @ differences / pairs
        nominal_factor = np.linalg.cholesky(sample * (1 + b**2) / (1 - b**2) ** 2)
        eigenvalues = np.linalg.eigvalsh(nominal_factor.T @ contrasts @ nominal_factor)
        interval_accepted = eigenvalues.sum(axis=1) + eta * np.abs(eigenvalues).sum(axis=1) <= 0
        accepted = base | (interval_accepted & guard)
        assert np.all(ratios[accepted] <= safeguard + 1e-12)
        pilot_probabilities.append(np.mean(accepted))

    # Construct a wrong pilot interval that accepts a design exceeding the safeguard.
    # This check makes the two rules differ even though the simulated pilots cover well.
    bad_index = int(np.argmax(ratios))
    eigenvalues, eigenvectors = np.linalg.eigh(contrasts[bad_index])
    assert ratios[bad_index] > safeguard and eigenvalues[0] < 0
    bad_direction = eigenvectors[:, 0]
    strength = 1 + (1 + eta) * np.abs(eigenvalues).sum() / (-eigenvalues[0] * (1 - eta))
    wrong_factor = np.linalg.cholesky(np.eye(width) + strength * np.outer(bad_direction, bad_direction))
    wrong_eigenvalues = np.linalg.eigvalsh(wrong_factor.T @ contrasts[bad_index] @ wrong_factor)
    assert wrong_eigenvalues.sum() + eta * np.abs(wrong_eigenvalues).sum() < 0
    assert not guard[bad_index]

    probabilities = np.array(pilot_probabilities)
    calibrated_count = float(np.mean(1 / probabilities))
    base_count = 1 / base_probability
    saved = base_count - calibrated_count
    assert saved > 0 and calibrated_count >= 1 / np.mean(probabilities) - 1e-12
    print(f"scalar_pilot_cost={pilot_cost} average_proposals_without_pilots={base_count:.7g}")
    print(f"with_pilots={calibrated_count:.7g} savings_per_fit={saved:.7g}")
    print(f"conditional_ceiling={ceiling:g} safeguard={safeguard:g} average_bound={ceiling + alpha * (safeguard - ceiling):g}")
    print(f"wrong_interval_candidate_risk={ratios[bad_index]:.7g} passed_safeguard={bool(guard[bad_index])}")
    print("proposal_price_in_scalar_readings first_beneficial_fit_count")
    for price in (0.01, 0.1, 1):
        print(f"{price:g} {floor(pilot_cost / (price * saved)) + 1}")


if __name__ == "__main__":
    main()
