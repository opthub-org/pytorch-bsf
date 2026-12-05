"""Replay fifth-degree prediction risk with fixed and uniform interior sites."""

from itertools import product
from math import log, sqrt

import torch

from torch_bsf import BezierSpace
from torch_bsf.optimization import gram_matrix

DTYPE = torch.float64


def _risks(space: BezierSpace, points: torch.Tensor, proper: list[int], gram: torch.Tensor) -> torch.Tensor:
    rows = points.shape[-2]
    barycentric = torch.cat((points, 1 - points.sum(dim=-1, keepdim=True)), dim=-1)
    basis = space.basis(barycentric.reshape(-1, 3)).to_dense()[:, proper].reshape(-1, rows, len(proper))
    _, singular, right = torch.linalg.svd(basis, full_matrices=False)
    energies = ((right @ gram) * right).sum(dim=-1)
    return (energies / singular.square()).sum(dim=-1)


def main() -> None:
    space = BezierSpace.simplex(dimension=2, degree=5)
    proper = [space.control_index((i, j, 5 - i - j)) for i in range(1, 4) for j in range(1, 5 - i)]
    full_gram = gram_matrix(space)
    gram = full_gram[proper][:, proper]
    a, b, s = 1 / 4, 1 / 3, 1 / 12
    anchors = torch.tensor(list(product((a - s, a + s), (b - s, b + s))), dtype=DTYPE)
    circle = 1 / 3 + s * torch.tensor([(1, 0), (0, 1), (-1, 0), (0, -1), (3 / 5, 4 / 5)], dtype=DTYPE)

    x = a + 5 * s / 4
    y = b + sqrt(s**2 + (b**2 - s**2) / (a**2 - s**2) * ((x - a) ** 2 - s**2))
    corners = torch.tensor([[1, 2], [2, 1], [3, 4]], dtype=DTYPE)
    radii = (1e-3, 5e-4, 2e-4)
    configurations = torch.stack(
        [torch.cat((anchors, torch.tensor([[x, y + radius]], dtype=DTYPE), radius * corners)) for radius in radii]
    )
    risks = _risks(space, configurations, proper, gram)
    print("corner_radius conditional_risk radius_to_sixth_times_risk")
    for radius, risk in zip(radii, risks.tolist(), strict=True):
        print(f"{radius:.0e}", f"{risk:.7g}", f"{radius**6 * risk:.7g}")
    assert abs(log((risks[-1] / risks[-2]).item()) / log(radii[-2] / radii[-1]) - 6) < 0.06

    trials = 4096
    generator = torch.Generator().manual_seed(20261205)
    uniforms = torch.rand((trials, 8, 3), generator=generator, dtype=DTYPE)
    exponentials = -uniforms.clamp_min(torch.finfo(DTYPE).tiny).log()
    uniform = (exponentials / exponentials.sum(dim=-1, keepdim=True))[..., :2]
    hybrid = torch.cat((anchors.expand(trials, -1, -1), uniform[:, 4:]), dim=1)
    hybrid_circle = torch.cat((circle.expand(trials, -1, -1), uniform[:, 5:]), dim=1)
    print(f"seed=20261205 trials={trials}")
    print("design median_risk 90th_percentile 99th_percentile")
    percentiles = torch.tensor([0.5, 0.9, 0.99], dtype=DTYPE)
    for label, points in (
        ("four_fixed_four_uniform", hybrid),
        ("five_fixed_three_uniform", hybrid_circle),
        ("eight_uniform", uniform),
    ):
        quantiles = torch.quantile(_risks(space, points, proper, gram), percentiles)
        print(label, *(f"{value:.6g}" for value in quantiles.tolist()))


if __name__ == "__main__":
    main()
