"""Replay conic and repeated-line risk growth in a degree-five triangle."""

from itertools import product
from math import cos, log, log2, pi, sin, sqrt

import torch
from quartic_triangle_risk_moments import _risk

from torch_bsf import BezierSpace
from torch_bsf.optimization import gram_matrix
from torch_bsf.sampling import sample_skeleton_with_counts, skeleton_finite_sample_risk


def _patterns(width: float) -> dict[str, list[tuple[float, float]]]:
    radius = 0.19
    angles = [2 * pi * index / 5 for index in range(5)]
    anchors = [(0.3 + radius * cos(angle), 0.3 + radius * sin(angle)) for angle in angles]
    anchors.append((0.3 + (radius + width) * cos(pi / 7), 0.3 + (radius + width) * sin(pi / 7)))
    triangular_grid = ((0, 0), (1, 0), (2, 0), (0, 1), (1, 1), (0, 2))
    strip = [(0.15 + 0.1 * i, 1 / 3 + width * j) for i, j in triangular_grid]
    return {"conic": anchors, "repeated_line": strip}


def _uniform_designs(space: BezierSpace, gram: torch.Tensor, proper: list[int], max_rows: int) -> None:
    trials, seed = 4096, 20261206
    generator = torch.Generator().manual_seed(seed)
    dtype = torch.float64
    uniform = torch.rand((trials, max_rows, 3), dtype=dtype, generator=generator)
    raw = -uniform.clamp_min(torch.finfo(dtype).tiny).log()
    barycentric = raw / raw.sum(dim=-1, keepdim=True)
    basis = space.basis(barycentric.reshape(-1, 3)).to_dense()[:, proper].reshape(trials, max_rows, len(proper))
    proper_gram = gram[proper][:, proper]
    percentiles = torch.tensor([0.5, 0.9, 0.99], dtype=dtype)
    previous = torch.full((trials,), torch.inf, dtype=dtype)
    print(f"seed={seed} trials={trials} generated_rows={max_rows}")
    print("uniform_rows median_risk 90th_percentile 99th_percentile")
    for rows in range(7, max_rows + 1):
        risks = _risks(basis[:, :rows], proper_gram)
        assert (risks <= previous * (1 + 1e-10)).all()
        previous = risks
        quantiles = torch.quantile(risks, percentiles)
        print(rows, *(f"{risk:.6g}" for risk in quantiles.tolist()))


def _edge_designs(space: BezierSpace, gram: torch.Tensor, proper: list[int]) -> None:
    dtype = torch.float64
    proper_gram = gram[proper][:, proper]
    grid = torch.tensor(list(product((1.0, 1.5, 2.0), (0.15, 0.25, 0.4, 0.55, 0.65)))[:-1], dtype=dtype)
    radii = (5e-4, 2e-4)
    coordinates = [grid * torch.tensor([radius, 1], dtype=dtype) for radius in radii]
    xy = torch.stack(coordinates)
    barycentric = torch.cat((xy, 1 - xy.sum(dim=-1, keepdim=True)), dim=-1)
    basis = space.basis(barycentric.reshape(-1, 3)).to_dense()[:, proper].reshape(2, len(grid), len(proper))
    risk = _risks(basis, proper_gram)
    slope = log((risk[-1] / risk[0]).item()) / log(radii[0] / radii[1])
    assert abs(slope - 6) < 0.02
    print(f"fourteen_rows_near_edge_growth={slope:.7f}")


def _risks(basis: torch.Tensor, gram: torch.Tensor) -> torch.Tensor:
    _, singular, right = torch.linalg.svd(basis, full_matrices=False)
    energies = ((right @ gram) * right).sum(dim=-1)
    return (energies / singular.square()).sum(dim=-1)


def _corner_designs(space: BezierSpace, gram: torch.Tensor, proper: list[int]) -> None:
    ordinates = (0.14, 0.16, 0.18, 0.2, 0.22)
    corner = ((0.52, 0.74), (0.87, 0.66), (0.63, 0.91), (0.93, 0.86))
    radii = (2**-9, 2**-10, 2**-11)
    proper_gram = gram[proper][:, proper]
    previous: dict[str, float] = {}
    print("radius corner_fixture conditional_risk log2_risk_ratio")
    for radius in radii:
        residual = [(radius * x, radius * y) for x, y in corner]
        simple = [(y - y**2 - radius / 2, y) for y in ordinates] + residual[:3]
        repeated = [(y - radius / 4 + sqrt(radius * y), y) for y in ordinates] + residual
        for label, sites in (("simple", simple), ("repeated", repeated)):
            xy = torch.tensor(sites, dtype=torch.float64)
            barycentric = torch.cat((xy, 1 - xy.sum(dim=-1, keepdim=True)), dim=-1)
            basis = space.basis(barycentric).to_dense()[:, proper]
            risk = _risks(basis, proper_gram).item()
            slope = log2(risk / previous[label]) if label in previous else float("nan")
            print(f"{radius:.6g} {label} {risk:.8g} {slope:.5f}")
            previous[label] = risk


def main() -> None:
    degree = 5
    space = BezierSpace.simplex(dimension=2, degree=degree)
    proper = [space.control_index((i, j, degree - i - j)) for i in range(1, degree - 1) for j in range(1, degree - i)]
    assert len(proper) == 6
    gram = gram_matrix(space)
    previous: dict[str, float] = {}
    slopes: dict[str, float] = {}
    print("width path conditional_risk log2_risk_ratio")
    for depth in range(5, 11):
        for label, coordinates in _patterns(2.0**-depth).items():
            risk = _risk(space, gram, proper, coordinates)
            if label in previous:
                slopes[label] = log2(risk / previous[label])
            print(f"2^-{depth} {label} {risk:.8g} {slopes.get(label, float('nan')):.5f}")
            previous[label] = risk
    assert abs(slopes["conic"] - 2) < 0.05
    assert abs(slopes["repeated_line"] - 4) < 0.05
    _corner_designs(space, gram, proper)
    for max_rows in (10, 14):
        _uniform_designs(space, gram, proper, max_rows)
    _edge_designs(space, gram, proper)
    vertices = {(0,): 1, (1,): 1, (2,): 1}
    for edge_rows, interior_rows, total in ((9, 8, 38), (9, 9, 39), (10, 9, 42), (17, 13, 67)):
        counts = {**vertices, (0, 1): edge_rows, (0, 2): edge_rows, (1, 2): edge_rows, (0, 1, 2): interior_rows}
        points = sample_skeleton_with_counts(space, counts, seed=20261206)
        assert len(points) == total
        realized = skeleton_finite_sample_risk(space, points)
        print(f"uniform_skeleton_rows={len(points)} conditional_risk={realized:.6g}")


if __name__ == "__main__":
    main()
