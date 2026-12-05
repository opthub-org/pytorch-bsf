"""Compare curvature and prediction designs on stars of quadratic intervals."""

from math import isclose, sqrt

import torch

from torch_bsf import BezierSpace, Points, SimploidalSet
from torch_bsf.optimization import gram_matrix

DTYPE = torch.float64


def _information(basis: torch.Tensor, allocation: list[float]) -> torch.Tensor:
    weights = torch.tensor(allocation, dtype=DTYPE)
    weights = weights / weights.sum()
    return basis.T @ (weights[:, None] * basis)


def _coefficients(edge_count: int, site: float) -> tuple[float, float]:
    domain = SimploidalSet()
    edges = [domain.add_simplex(1) for _ in range(edge_count)]
    center = edges[0].face(0, 1)
    for edge in edges[1:]:
        domain.identify(center, edge.face(0, 1))
    space = BezierSpace.on_set(domain, degree=2)
    coordinates = [
        (edges[0], [[1.0, 0.0]]),
        *((edge, [[0.0, 1.0]]) for edge in edges),
        *((edge, [[1.0 - site, site]]) for edge in edges),
    ]
    points = Points.from_cells(space, [(edge, torch.tensor(rows, dtype=DTYPE)) for edge, rows in coordinates])
    basis = space.basis(points).to_dense()
    edge_scale = sqrt(edge_count)
    allocation = [1 - site, *([site / edge_scale] * edge_count), *([1 / edge_scale] * edge_count)]
    information = _information(basis, allocation)
    contrasts = torch.zeros((edge_count, space.n_controls), dtype=DTYPE)
    for row, edge in enumerate(edges):
        contrasts[row, space.control_index((2, 0), cell=edge)] = -0.5
        contrasts[row, space.control_index((0, 2), cell=edge)] = -0.5
        contrasts[row, space.control_index((1, 1), cell=edge)] = 1
    geometry = torch.linalg.solve(information, contrasts.T)
    curvature = ((contrasts * geometry.T).sum() / edge_count).item()

    def endpoint_energy(transfer: float) -> float:
        return 1 / 5 - transfer / 5 + 2 * transfer**2 / 15

    center_scale = sqrt(endpoint_energy((1 - site) / (2 * site)))
    outer_scale = sqrt(endpoint_energy(site / (2 * (1 - site))) / edge_count)
    proper_scale = sqrt(2 / (15 * edge_count)) / (2 * site * (1 - site))
    prediction_allocation = [center_scale, *([outer_scale] * edge_count), *([proper_scale] * edge_count)]
    prediction = torch.linalg.solve(_information(basis, prediction_allocation), gram_matrix(space)).trace().item()
    return curvature, prediction


def _mixed_prediction(sites: tuple[float, float, float]) -> float:
    domain = SimploidalSet()
    quadratic, cubic = domain.add_simplex(1), domain.add_simplex(1)
    domain.identify(quadratic.face(0, 1), cubic.face(0, 1))
    space = BezierSpace.on_set(domain, degree={quadratic: 2, cubic: 3}, default_degree=2)
    site_q, site_c0, site_c1 = sites
    points = Points.from_cells(
        space,
        [
            (quadratic, torch.tensor([[1, 0], [0, 1]], dtype=DTYPE)),
            (cubic, torch.tensor([[0, 1]], dtype=DTYPE)),
            (quadratic, torch.tensor([[1 - site_q, site_q]], dtype=DTYPE)),
            (cubic, torch.tensor([[1 - site_c0, site_c0], [1 - site_c1, site_c1]], dtype=DTYPE)),
        ],
    )
    gram = gram_matrix(space, cell_weights={quadratic: 0.4, cubic: 0.6})
    basis = space.basis(points).to_dense()
    cardinal = torch.linalg.inv(basis)
    allocation = (cardinal * (gram @ cardinal)).sum(dim=0).sqrt()
    return torch.linalg.solve(_information(basis, allocation.tolist()), gram).trace().item()


def main() -> None:
    print("edges optimal_interior_site curvature_variance midpoint_curvature_variance")
    for edges in (1, 2, 4, 16):
        a, b = 1 + sqrt(edges), 2 * sqrt(edges)
        site = sqrt(a) / (sqrt(a) + sqrt(b))
        optimum, _ = _coefficients(edges, site)
        midpoint, _ = _coefficients(edges, 0.5)
        assert isclose(optimum, (sqrt(a) + sqrt(b)) ** 4 / 4, rel_tol=1e-11)
        assert isclose(midpoint, (a + b) ** 2, rel_tol=1e-11)
        print(edges, f"{site:.8f}", f"{optimum:.8f}", f"{midpoint:.8f}")
    site = 0.50768839
    _, optimum = _coefficients(2, site)
    _, midpoint = _coefficients(2, 0.5)
    assert isclose(optimum, 3.6635898686903556, rel_tol=1e-10) and optimum < midpoint
    print(f"two_edge_prediction_site={site:.8f} risk={optimum:.8f} midpoint={midpoint:.8f}")

    mixed = _mixed_prediction((0.506712162, 0.286951514, 0.721731011))
    uniform = _mixed_prediction((0.5, 1 / 3, 2 / 3))
    assert isclose(mixed, 4.557847431, rel_tol=1e-9) and isclose(uniform, 4.767620302, rel_tol=1e-9)
    print(f"mixed_degree_prediction={mixed:.9f} equally_spaced={uniform:.9f}")


if __name__ == "__main__":
    main()
