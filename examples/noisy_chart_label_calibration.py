"""Validate omitted support with a calibrated, independently measured chart proxy."""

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


def main() -> None:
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


if __name__ == "__main__":
    main()
