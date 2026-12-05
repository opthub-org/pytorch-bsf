"""Compare repeat-reading corrections on a seeded two-output point cloud."""

import torch


def gaussian_moments(observations: torch.Tensor, direction: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return the joint noise covariance, latent covariance and projected fourth moment."""
    sites, depth, _ = observations.shape[-3:]
    means = observations.mean(dim=-2)
    within_site = (observations - means.unsqueeze(-2)).flatten(-3, -2)
    degrees_of_freedom = sites * (depth - 1)
    noise_covariance = within_site.mT @ within_site / degrees_of_freedom

    centered = means - means.mean(dim=-2, keepdim=True)
    observed_covariance = centered.mT @ centered / (sites - 1)
    latent_covariance = observed_covariance - noise_covariance / depth

    projected_means = means @ direction
    noise_variance = direction @ noise_covariance @ direction
    projected_second = projected_means.square().mean(dim=-1)
    projected_fourth = projected_means.pow(4).mean(dim=-1)
    variance_squared = noise_variance.square() / (1 + 2 / degrees_of_freedom)
    corrected_fourth = projected_fourth - 6 * noise_variance * projected_second / depth + 3 * variance_squared / depth**2
    return noise_covariance, latent_covariance, corrected_fourth


def main() -> None:
    torch.set_num_threads(1)
    generator = torch.Generator().manual_seed(18_412)
    dtype = torch.float64
    experiments, sites, depth = 256, 384, 4
    direction = torch.tensor([0.6, 0.8], dtype=dtype)
    location = torch.tensor([0.9, -0.1], dtype=dtype)
    noise_factor = torch.tensor([[0.8, 0.0], [0.75, 0.4]], dtype=dtype)
    signs = 2 * torch.randint(2, (experiments, sites, 1), generator=generator) - 1
    latent = location + 0.7 * signs * direction
    shape = (experiments, sites, depth, 2)
    standard_gaussian = torch.randn(shape, dtype=dtype, generator=generator)
    gaussian = latent.unsqueeze(-2) + standard_gaussian @ noise_factor.mT
    noise, covariance, corrected = gaussian_moments(gaussian, direction)
    uncorrected = (gaussian.mean(dim=-2) @ direction).pow(4).mean(dim=-1)

    standard_exponential = torch.empty(shape, dtype=dtype).exponential_(generator=generator) - 1
    non_gaussian = latent.unsqueeze(-2) + standard_exponential @ noise_factor.mT
    # Four separate errors enter each product at a site.
    independent_product = (non_gaussian @ direction).prod(dim=-1).mean(dim=-1)

    target_covariance = 0.7**2 * torch.outer(direction, direction)
    projected_center = location @ direction
    target_fourth = ((projected_center + 0.7).pow(4) + (projected_center - 0.7).pow(4)) / 2
    torch.testing.assert_close(noise.mean(dim=0), noise_factor @ noise_factor.mT, atol=0.015, rtol=0)
    torch.testing.assert_close(covariance.mean(dim=0), target_covariance, atol=0.015, rtol=0)
    torch.testing.assert_close(corrected.mean(), target_fourth, atol=0.04, rtol=0)
    torch.testing.assert_close(independent_product.mean(), target_fourth, atol=0.04, rtol=0)
    print(f"seed=18412 experiments={experiments} sites={sites} depth={depth}")
    print(f"latent fourth moment                       {target_fourth.item():.5f}")
    print(f"uncorrected Gaussian site means            {uncorrected.mean().item():.5f}")
    print(f"corrected Gaussian site means              {corrected.mean().item():.5f}")
    print(f"distinct repeats with non-Gaussian errors  {independent_product.mean().item():.5f}")


if __name__ == "__main__":
    main()
