"""Replay the quadratic acceptance rule at the midpoint of a Bézier loop."""

from math import isclose, sqrt

import torch

from torch_bsf import BezierSpace, Points, SimploidalSet
from torch_bsf.optimization import gram_matrix


def main() -> None:
    domain = SimploidalSet()
    loop = domain.add_simplex(1)
    domain.identify(loop.face(0, 1), loop.face(0, 0))
    space = BezierSpace.on_set(domain, degree=2)
    gram = gram_matrix(space)
    dtype = torch.float64

    def design(sites: torch.Tensor) -> torch.Tensor:
        barycentric = torch.stack((1 - sites, sites), dim=-1)
        return space.basis(Points.from_cells(space, [(loop, barycentric)])).to_dense()

    reference = design(torch.tensor((0, 0.5), dtype=dtype))
    inverse = torch.linalg.inv(reference)
    reference_risk = (inverse.T @ gram @ inverse).trace()
    assert isclose(float(reference_risk), 11 / 15, rel_tol=1e-12)
    step = 1e-4
    nearby = design(torch.tensor((0, 0.5 + step), dtype=dtype))
    nearby_inverse = torch.linalg.inv(nearby)
    relative_risk = (nearby_inverse.T @ gram @ nearby_inverse).trace() / reference_risk
    assert isclose(float((relative_risk - 1) / step**2), 48 / 11, rel_tol=1e-6)

    trials = 65_536
    sites = (torch.arange(trials, dtype=dtype) + 0.5) / trials
    cardinal = design(sites) @ inverse
    unit = torch.tensor((0, 1), dtype=dtype)
    endpoint = torch.tensor((1, 0), dtype=dtype)
    distance = (cardinal - unit).norm(dim=-1)
    torch.testing.assert_close(distance, 4 * sqrt(2) * (sites - 0.5).square(), rtol=0, atol=1e-14)

    print(f"reference_risk={reference_risk:.8g} relative_quadratic_coefficient=48/11")
    print("radius grid_acceptance exact_acceptance max_relative_risk")
    for radius in (0.12, 0.06, 0.03, 0.015):
        accepted = cardinal[distance <= radius]
        probability = len(accepted) / trials
        exact_probability = 2 * sqrt(radius / (4 * sqrt(2)))
        assert abs(probability - exact_probability) < 2 / trials
        relative_designs = torch.stack((endpoint.expand_as(accepted), accepted), dim=1)
        displaced_inverse = inverse @ torch.linalg.inv(relative_designs)
        risk = torch.einsum("ij,...ik,...jk->...", gram, displaced_inverse, displaced_inverse)
        risk_ratio = risk / reference_risk
        assert (risk_ratio <= (1 - radius) ** -2).all()
        print(f"{radius:.6g} {probability:.8g} {exact_probability:.8g} {risk_ratio.max():.8g}")


if __name__ == "__main__":
    main()
