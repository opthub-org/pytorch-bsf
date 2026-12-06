"""Certify a fractional batch budget and bound its integer rounding."""

import torch
from matrix_replicate_batches import _fit, _weighted_risks

from torch_bsf import BezierSpace
from torch_bsf.optimization import gram_matrix


def _certificate(
    counts: torch.Tensor, variances: torch.Tensor, design: torch.Tensor, gram: torch.Tensor
) -> tuple[float, float, torch.Tensor]:
    active = counts > 0
    vertices = torch.diag_embed(variances[:, active] / counts[active])
    covariance, weights = _fit(vertices.mean(dim=0), design[active])
    risk = (gram @ covariance).trace()
    metric = covariance @ gram @ covariance
    sensitivity = counts.sum() * ((design @ metric) * design).sum(dim=1) / variances.mean(dim=0)
    lower = risk.square() / sensitivity.max()
    upper = _weighted_risks(vertices, weights, gram).max()
    return lower.item(), upper.item(), weights


def main() -> None:
    space = BezierSpace.simplex(1, degree=1)
    sites = torch.tensor(((1.0, 0.0), (0.0, 1.0), (0.5, 0.5)), dtype=torch.float64)
    design = space.basis(sites).to_dense()
    gram = gram_matrix(space)
    variances = sites.new_tensor(((1, 3, 2), (3, 1, 2)))
    budget = 11
    trial = sites.new_tensor((3 / 5, 2 / 5, 0)) * budget
    lower, upper, _ = _certificate(trial, variances, design, gram)
    optimum = sites.new_tensor((0.5, 0.5, 0)) * budget
    certified_lower, certified_upper, weights = _certificate(optimum, variances, design, gram)
    assert lower < certified_lower <= certified_upper + 1e-12 < upper
    torch.testing.assert_close(sites.new_tensor(certified_lower), sites.new_tensor(8 / (3 * budget)))
    torch.testing.assert_close(sites.new_tensor(certified_upper), sites.new_tensor(certified_lower))

    active = optimum > 0
    scale = 1 - active.sum().item() / budget
    rounded = (scale * optimum[active]).ceil()
    assert rounded.sum() <= budget
    torch.testing.assert_close(weights @ design[active], torch.eye(design.shape[1], dtype=sites.dtype))
    covariance_vertices = torch.diag_embed(variances[:, active] / rounded)
    rounded_upper = _weighted_risks(covariance_vertices, weights, gram).max().item()
    assert certified_lower <= rounded_upper <= certified_upper / scale
    print(f"trial_lower={lower:.9g} trial_upper={upper:.9g} certified_fractional={certified_upper:.9g}")
    print(f"rounded_counts={rounded.to(torch.int64).tolist()} integer_upper={rounded_upper:.9g}")


if __name__ == "__main__":
    main()
