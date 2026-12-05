"""Randomize six quintic interpolation sites under a conditional-risk bound."""

from math import pi

import torch

from torch_bsf import BezierSpace
from torch_bsf.optimization import gram_matrix


def main() -> None:
    space = BezierSpace.simplex(dimension=2, degree=5)
    proper = [space.control_index((i, j, 5 - i - j)) for i in range(1, 4) for j in range(1, 5 - i)]
    dtype = torch.float64
    lattice = torch.tensor([(i, j) for i in range(3) for j in range(3 - i)], dtype=dtype) / 2
    centers = 0.12 + 0.64 * lattice

    def design(xy: torch.Tensor) -> torch.Tensor:
        barycentric = torch.cat((xy, 1 - xy.sum(dim=-1, keepdim=True)), dim=-1)
        return space.basis(barycentric).to_dense()[:, proper]

    inverse = torch.linalg.inv(design(centers))
    reference_gram = inverse.T @ gram_matrix(space)[proper][:, proper] @ inverse
    reference_risk = reference_gram.trace()
    seed, trials, disk_radius = 20261215, 40_000, 0.08
    generator = torch.Generator().manual_seed(seed)
    offsets = 1e-6 * torch.eye(2, dtype=dtype)
    basis = torch.eye(len(proper), dtype=dtype)
    proposals, distances, area_factors = [], [], []
    for i, center in enumerate(centers):
        angle = 2 * pi * torch.rand(trials, dtype=dtype, generator=generator)
        radial = disk_radius * torch.rand(trials, dtype=dtype, generator=generator).sqrt()
        xy = center + radial[:, None] * torch.stack((angle.cos(), angle.sin()), dim=-1)
        cardinal = design(xy) @ inverse
        proposals.append(cardinal)
        distances.append((cardinal - basis[i]).norm(dim=-1))
        tangent = (design(center + offsets) - design(center - offsets)) @ inverse / 2e-6
        area_factors.append(torch.linalg.det(tangent @ tangent.T).sqrt() * disk_radius**2)
    root_factors = torch.stack(area_factors).sqrt()
    shares = root_factors / root_factors.sum()
    limit = root_factors.sum().square()
    print(f"seed={seed} proposals_per_site={trials} reference_risk={reference_risk:.8g}")
    print("epsilon scaled_proposal_cost ellipsoid_limit min_risk_ratio max_risk_ratio")
    for epsilon in (0.24, 0.16, 0.12):
        radii = epsilon * shares.sqrt()
        accepted = [rows[distance <= radius] for rows, distance, radius in zip(proposals, distances, radii, strict=True)]
        assert all(len(rows) for rows in accepted)
        scaled_cost = epsilon**2 * sum(trials / len(rows) for rows in accepted)
        matrices = torch.stack([rows[torch.randint(len(rows), (256,), generator=generator)] for rows in accepted], dim=1)
        inverse_relative = torch.linalg.inv(matrices)
        risk = torch.einsum("ij,...ik,...jk->...", reference_gram, inverse_relative, inverse_relative)
        relative = risk / reference_risk
        assert (relative >= (1 + epsilon) ** -2).all()
        assert (relative <= (1 - epsilon) ** -2).all()
        print(f"{epsilon:.7g} {scaled_cost:.8g} {limit:.8g} {relative.min():.8g} {relative.max():.8g}")


if __name__ == "__main__":
    main()
