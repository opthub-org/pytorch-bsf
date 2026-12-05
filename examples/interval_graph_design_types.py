"""Replay shared site patterns on interval graphs with mixed degrees and weights."""

from itertools import product
from math import isclose

import torch

from torch_bsf import BezierSpace, Points, SimploidalSet
from torch_bsf.optimization import gram_matrix

DTYPE = torch.float64


def _barycentric(t: tuple[float, ...]) -> torch.Tensor:
    return torch.tensor([(1 - value, value) for value in t], dtype=DTYPE)


def main() -> None:
    graph = (
        *((i, 3 + i, 2) for i in range(3)),
        *((i, 6 + j, 3) for i, j in product(range(3), repeat=2) if i != j),
    )
    domain = SimploidalSet()
    edges = [domain.add_simplex(1) for _ in graph]
    degrees = {}
    representatives = {}
    for edge, (left, right, degree) in zip(edges, graph, strict=True):
        degrees[edge] = degree
        for side, vertex in enumerate((left, right)):
            endpoint = edge.face(0, 1 - side)
            if vertex in representatives:
                domain.identify(representatives[vertex][0], endpoint)
            else:
                representatives[vertex] = (endpoint, edge, side)
    space = BezierSpace.on_set(domain, degree=degrees, default_degree=2)
    weights = {edge: (degree - 1) / 15 for edge, degree in degrees.items()}
    gram = gram_matrix(space, cell_weights=weights)
    vertices = [(edge, _barycentric((float(side),))) for _, edge, side in representatives.values()]

    def coefficient(sites: dict[int, tuple[float, ...]], *, certify: bool) -> float:
        interiors = [(edge, _barycentric(sites[degree])) for edge, degree in degrees.items()]
        points = Points.from_cells(space, vertices + interiors)
        basis = space.basis(points).to_dense()
        cardinal = torch.linalg.inv(basis)
        scales = (cardinal * (gram @ cardinal)).sum(dim=0).sqrt()
        fractions = scales / scales.sum()
        information = basis.T @ (fractions[:, None] * basis)
        inverse = torch.linalg.inv(information)
        risk = (gram @ inverse).trace().item()
        assert isclose(risk, scales.sum().square().item(), rel_tol=1e-12)
        if certify:
            grid = torch.linspace(0, 1, 257, dtype=DTYPE)
            barycentric = torch.stack((1 - grid, grid), dim=1)
            evaluation = Points.from_cells(space, [(edge, barycentric) for edge in edges])
            rows = space.basis(evaluation).to_dense()
            sensitivity = ((rows @ (inverse @ gram @ inverse)) * rows).sum(dim=1)
            assert sensitivity.max().item() <= risk + 1e-7
        return risk

    optimal = coefficient({2: (0.51153569,), 3: (0.28525709, 0.71811419)}, certify=True)
    baseline = coefficient({2: (0.5,), 3: (1 / 3, 2 / 3)}, certify=False)
    assert isclose(optimal, 19.181859086, rel_tol=1e-10)
    assert optimal < baseline
    print(f"common_type_sites={optimal:.9f} equally_spaced_sites={baseline:.9f}")


if __name__ == "__main__":
    main()
