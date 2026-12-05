"""Compare prediction designs when observation variance and cost vary by site."""

from math import isclose, sqrt

import torch

from torch_bsf import BezierSpace, Points, SimploidalSet
from torch_bsf.optimization import gram_matrix

DTYPE = torch.float64


def _barycentric(t: torch.Tensor) -> torch.Tensor:
    return torch.stack((1 - t, t), dim=-1)


def _information(basis: torch.Tensor, budgets: torch.Tensor, products: torch.Tensor) -> torch.Tensor:
    return basis.T @ ((budgets / products)[:, None] * basis)


def _affine() -> None:
    domain = SimploidalSet()
    edge = domain.add_simplex(1)
    space = BezierSpace.on_set(domain, degree=1)
    gram = gram_matrix(space)

    def coefficient(x: list[float], budgets: list[float], epsilon: float) -> float:
        sites = torch.tensor(x, dtype=DTYPE)
        points = Points.from_cells(space, [(edge, _barycentric((sites + 1) / 2))])
        basis = space.basis(points).to_dense()
        info = _information(basis, torch.tensor(budgets, dtype=DTYPE), epsilon + sites.square())
        return torch.linalg.solve(info, gram).trace().item()

    print("epsilon optimal_risk two_endpoint_risk")
    for epsilon in (0.25, 1.0, 3.0, 6.0):
        radius = min((epsilon / 3) ** 0.25, 1.0)
        risk = coefficient([-radius, radius], [0.5, 0.5], epsilon)
        endpoints = coefficient([-1, 1], [0.5, 0.5], epsilon)
        slope = min(1 / (1 + sqrt(3 * epsilon)), 1 / (1 + epsilon))
        assert isclose(risk, epsilon / (1 - slope) + 1 / (3 * slope), rel_tol=1e-12)
        if radius < 1:
            center = (sqrt(3 * epsilon) - epsilon) / (1 + sqrt(3 * epsilon))
            outer = (1 - center) / 2
            assert isclose(risk, coefficient([-1, 0, 1], [outer, center, outer], epsilon), rel_tol=1e-12)
            assert risk < endpoints
        else:
            assert isclose(risk, endpoints, rel_tol=1e-12)
        print(epsilon, f"{risk:.9f}", f"{endpoints:.9f}")


def _quadratics() -> None:
    domain = SimploidalSet()
    left, right = domain.add_simplex(1), domain.add_simplex(1)
    domain.identify(left.face(0, 1), right.face(0, 1))
    space = BezierSpace.on_set(domain, degree=2)
    gram = gram_matrix(space)
    grid = torch.linspace(0, 1, 257, dtype=DTYPE)

    def left_product(t: torch.Tensor) -> torch.Tensor:
        return 2 + t + t.square()

    def right_product(t: torch.Tensor) -> torch.Tensor:
        return 2 - t + t**3

    def risk(sites: tuple[float, float], *, certify: bool) -> float:
        left_t = torch.tensor([0, sites[0], 1], dtype=DTYPE)
        right_t = torch.tensor([sites[1], 1], dtype=DTYPE)
        points = Points.from_cells(space, [(left, _barycentric(left_t)), (right, _barycentric(right_t))])
        basis = space.basis(points).to_dense()
        cardinal = torch.linalg.inv(basis)
        energies = (cardinal * (gram @ cardinal)).sum(dim=0)
        products = torch.cat((left_product(left_t), right_product(right_t)))
        scales = (products * energies).sqrt()
        info = _information(basis, scales / scales.sum(), products)
        inverse = torch.linalg.inv(info)
        cover = inverse @ gram @ inverse
        coefficient = torch.trace(gram @ inverse).item()
        assert isclose(coefficient, scales.sum().square().item(), rel_tol=1e-12)
        if certify:
            for edge, cost_variance in ((left, left_product), (right, right_product)):
                evaluations = Points.from_cells(space, [(edge, _barycentric(grid))])
                curves = space.basis(evaluations).to_dense()
                sensitivities = ((curves @ cover) * curves).sum(dim=1) / cost_variance(grid)
                assert sensitivities.max().item() <= coefficient + 1e-8
        return coefficient

    chosen = risk((0.47809951, 0.51467013), certify=True)
    midpoint = risk((0.5, 0.5), certify=False)
    assert isclose(chosen, 8.467049500, rel_tol=1e-10) and chosen < midpoint
    print(f"two_glued_quadratics risk={chosen:.9f} midpoint={midpoint:.9f}")


if __name__ == "__main__":
    _affine()
    _quadratics()
