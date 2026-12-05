"""Build a union of padded support boxes from exact Bézier subdivisions."""

from math import cos, sin

import torch

from torch_bsf import BezierModel, BezierSpace, Samples, fit
from torch_bsf.sampling import grid
from torch_bsf.splitting import EdgeSplit, subdivide


def _chart(angle: float, curvature: float) -> BezierModel:
    space = BezierSpace.simplex(dimension=1, degree=2)
    points = grid(space, 11)
    parameter = points.parameters[:, 1].to(torch.float64)
    position = -0.8 + 1.5 * parameter
    tangent = parameter.new_tensor([cos(angle), sin(angle)])
    normal = parameter.new_tensor([-sin(angle), cos(angle)])
    outputs = position[:, None] * tangent + curvature * position[:, None].square() * normal
    return fit(space, Samples(points, outputs)).require_success().model


def _envelope(models: tuple[BezierModel, ...], levels: int, allowance: float) -> tuple[torch.Tensor, torch.Tensor]:
    pieces = models
    for _ in range(levels):
        pieces = tuple(
            child for model in pieces for child in subdivide(model, cell=0, policy=EdgeSplit(0, 1, fraction=0.5)).models
        )
    directions, bounds = [], []
    for piece in pieces:
        controls = piece.coefficients.detach()
        endpoints = piece(torch.eye(2, dtype=controls.dtype, device=controls.device)).detach()
        tangent = endpoints[1] - endpoints[0]
        if tangent.norm() == 0:
            tangent = tangent.new_tensor([1.0, 0.0])
        tangent = tangent / tangent.norm()
        normal = torch.stack((-tangent[1], tangent[0]))
        facets = torch.stack((tangent, -tangent, normal, -normal))
        directions.append(facets)
        bounds.append((controls @ facets.mT).amax(dim=0) + allowance)
    return torch.stack(directions), torch.stack(bounds)


def _separation(points: torch.Tensor, directions: torch.Tensor, bounds: torch.Tensor) -> torch.Tensor:
    violations = torch.einsum("...d,rfd->...rf", points, directions) - bounds
    return violations.amax(dim=-1).amin(dim=-1)


def main() -> None:
    models = (_chart(0, 0.55), _chart(0.86, -0.65))
    curve_points = torch.cat([model(grid(model.space, 401)).detach() for model in models])
    probes = curve_points.new_tensor([[0.0, 0.33], [0.9, 0.55 * 0.9**2]])
    print("pieces_per_chart largest_curve_gap transverse_probe endpoint_probe")
    for levels in (0, 1, 2):
        directions, bounds = _envelope(models, levels, allowance=0.025)
        covered = _separation(curve_points, directions, bounds).max().item()
        gaps = _separation(probes, directions, bounds)
        assert covered <= -0.025 + 1e-10
        print(f"{2**levels:d} {covered:.6f} {gaps[0].item():.6f} {gaps[1].item():.6f}")


if __name__ == "__main__":
    main()
