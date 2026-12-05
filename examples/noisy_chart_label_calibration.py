"""Validate omitted support with a calibrated, independently measured chart proxy."""

from argparse import ArgumentParser
from math import ceil, log, sqrt

import torch

TRIALS = 256
SITES = 8_192
ERROR = 0.10
ERROR_LIMIT = 0.20
MINIMUM_OMISSION = 0.04
SEED = 94_156


def _flip(generator: torch.Generator, probability: float) -> torch.Tensor:
    return torch.rand((TRIALS, SITES), generator=generator) < probability


def _disagreement_rate(first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
    return (first != second).to(torch.float64).mean(dim=-1)


def _constant_accuracy_replay() -> None:
    torch.set_num_threads(1)
    generator = torch.Generator().manual_seed(SEED)
    cutoff = (1 - 2 * ERROR_LIMIT) * MINIMUM_OMISSION / 2
    print(f"seed={SEED} trials={TRIALS} sites_per_group={SITES} proxy_error={ERROR:g}")
    print("omission proxy_disagreement reference_error corrected_with_known_error rejections")
    for omission in (0.0, MINIMUM_OMISSION):
        chart = _flip(generator, 0.5)
        coordinate_branch = chart ^ _flip(generator, omission)
        proxy = chart ^ _flip(generator, ERROR)
        reference_chart = _flip(generator, 0.5)
        reference_proxy = reference_chart ^ _flip(generator, ERROR)
        disagreement = _disagreement_rate(proxy, coordinate_branch)
        reference_error = _disagreement_rate(reference_proxy, reference_chart)
        centered = disagreement - reference_error
        calibrated = (disagreement - ERROR) / (1 - 2 * ERROR)
        rejections = int((centered > cutoff).sum())
        torch.testing.assert_close(calibrated.mean(), calibrated.new_tensor(omission), rtol=0, atol=0.003)
        print(
            f"{omission:.2f} {disagreement.mean().item():.5f} {reference_error.mean().item():.5f} "
            f"{calibrated.mean().item():.5f} {rejections}"
        )


def _accuracy(positions: torch.Tensor) -> torch.Tensor:
    return torch.where(positions < 0.25, 0.42, 0.70) * positions


def _matched_position_replay() -> None:
    torch.set_num_threads(1)
    seed, batch, trials = 7_306_050, 16, 192
    generator = torch.Generator().manual_seed(seed)
    omission = 0.2
    cutoff = 1 - sqrt(1 - omission)
    information = (4 / 3 - cutoff) * cutoff**3
    reference_weight = cutoff**2 * (0.5 - log(cutoff))
    sites = ceil(8 / (0.4**2 * information))
    references = ceil(8 * (reference_weight / information) ** 2 / 0.4**2)
    threshold = 0.4 * information / 2

    def random(count: int) -> torch.Tensor:
        return torch.rand((batch, count), dtype=torch.float64, generator=generator)

    print(f"seed={seed} trials={trials} validation_sites={sites} references={references}")
    print("omission matched_reference_rejections endpoint_reference_rejections")
    for omitted_mass in (0.0, omission):
        matched_rejections = endpoint_rejections = 0
        for _ in range(trials // batch):
            positions = random(sites)
            visibility = (cutoff / positions.clamp_min(cutoff)).square()
            accuracy = _accuracy(positions)
            probability = (1 - accuracy) / 2
            if omitted_mass:
                probability += accuracy * visibility
            disagreements = (random(sites) < probability).to(torch.float64)
            weighted = (positions * visibility * (disagreements - 0.5)).mean(dim=1)

            head = random(references) < cutoff**2 / (2 * reference_weight)
            quantiles = random(references)
            locations = torch.where(head, cutoff * quantiles.sqrt(), cutoff ** (1 - quantiles))
            matched = (random(references) < (1 + _accuracy(locations)) / 2).to(torch.float64).mean(dim=1)
            match_score = weighted + reference_weight * (matched - 0.5)

            endpoint = (random(references) < 0.85).to(torch.float64).mean(dim=1)
            profile_weight = (positions.square() * visibility).mean(dim=1)
            endpoint_score = weighted + profile_weight * (endpoint - 0.5)
            matched_rejections += int((match_score > threshold).sum())
            endpoint_rejections += int((endpoint_score > threshold).sum())
        print(f"{omitted_mass:g} {matched_rejections} {endpoint_rejections}")


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--matched-positions", action="store_true", help="compare two position-dependent reference designs")
    if parser.parse_args().matched_positions:
        _matched_position_replay()
    else:
        _constant_accuracy_replay()


if __name__ == "__main__":
    main()
