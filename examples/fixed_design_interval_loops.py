"""Replay fixed-site probability designs on Bézier interval loops."""

from math import isclose, sqrt

import torch

from torch_bsf import BezierSpace, Points, SimploidalSet
from torch_bsf.optimization import gram_matrix

DTYPE = torch.float64


def _risk(space: BezierSpace, points: Points) -> float:
    basis = space.basis(points).to_dense()
    gram = gram_matrix(space)
    cardinal = torch.linalg.inv(basis)
    scales = (cardinal * (gram @ cardinal)).sum(dim=0).sqrt()
    probabilities = scales / scales.sum()
    information = basis.T @ (probabilities[:, None] * basis)
    risk = torch.linalg.solve(information, gram).trace().item()
    assert isclose(risk, scales.sum().square().item(), rel_tol=1e-12)
    return risk


def _barycentric(sites: tuple[float, ...]) -> torch.Tensor:
    return torch.tensor([(1 - t, t) for t in sites], dtype=DTYPE)


def main() -> None:
    domain = SimploidalSet()
    loop = domain.add_simplex(1)
    domain.identify(loop.face(0, 1), loop.face(0, 0))
    quadratic = BezierSpace.on_set(domain, degree=2)
    points = Points.from_cells(quadratic, [(loop, _barycentric((0.0, 0.5)))])
    risk = _risk(quadratic, points)
    assert isclose(risk, (sqrt(1 / 5) + sqrt(8 / 15)) ** 2, rel_tol=1e-12)
    print(f"quadratic_loop_risk={risk:.9f}")

    cubic = BezierSpace.on_set(domain, degree=3)
    lower = (1 - sqrt(0.184176103)) / 2
    cubic_points = Points.from_cells(cubic, [(loop, _barycentric((0.0, lower, 1 - lower)))])
    risk = _risk(cubic, cubic_points)
    assert isclose(risk, 2.564713355, rel_tol=1e-9)
    print(f"cubic_loop_risk={risk:.9f}")

    edge = domain.add_simplex(1)
    domain.identify(loop.face(0, 1), edge.face(0, 1))
    mixed = BezierSpace.on_set(domain, degree=2)

    def mixed_risk(site: float) -> float:
        sites = Points.from_cells(mixed, [(loop, _barycentric((0.0, 0.5))), (edge, _barycentric((site, 1.0)))])
        return _risk(mixed, sites)

    optimal = mixed_risk(0.509646751)
    baseline = mixed_risk(0.5)
    assert isclose(optimal, 2.886646620, rel_tol=1e-9)
    assert optimal < baseline
    print(f"loop_with_ordinary_edge_risk={optimal:.9f} two_midpoints={baseline:.9f}")


if __name__ == "__main__":
    main()
