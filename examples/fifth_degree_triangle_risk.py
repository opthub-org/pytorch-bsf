"""Replay conic and repeated-line risk growth in a degree-five triangle."""

from math import cos, log2, pi, sin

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


def _uniform_designs(space: BezierSpace, gram: torch.Tensor, proper: list[int]) -> None:
    trials, max_rows, seed = 4096, 10, 20261206
    generator = torch.Generator().manual_seed(seed)
    dtype = torch.float64
    uniform = torch.rand((trials, max_rows, 3), dtype=dtype, generator=generator)
    raw = -uniform.clamp_min(torch.finfo(dtype).tiny).log()
    barycentric = raw / raw.sum(dim=-1, keepdim=True)
    basis = space.basis(barycentric.reshape(-1, 3)).to_dense()[:, proper].reshape(trials, max_rows, len(proper))
    proper_gram = gram[proper][:, proper]
    percentiles = torch.tensor([0.5, 0.9, 0.99], dtype=dtype)
    previous = torch.full((trials,), torch.inf, dtype=dtype)
    print(f"seed={seed} trials={trials}")
    print("uniform_rows median_risk 90th_percentile 99th_percentile")
    for rows in (7, 8, 9, 10):
        _, singular, right = torch.linalg.svd(basis[:, :rows], full_matrices=False)
        energies = ((right @ proper_gram) * right).sum(dim=-1)
        risks = (energies / singular.square()).sum(dim=-1)
        assert (risks <= previous * (1 + 1e-10)).all()
        previous = risks
        quantiles = torch.quantile(risks, percentiles)
        print(rows, *(f"{risk:.6g}" for risk in quantiles.tolist()))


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
    _uniform_designs(space, gram, proper)
    counts = {(0,): 1, (1,): 1, (2,): 1, (0, 1): 9, (0, 2): 9, (1, 2): 9, (0, 1, 2): 8}
    points = sample_skeleton_with_counts(space, counts, seed=20261206)
    assert len(points) == 38
    realized = skeleton_finite_sample_risk(space, points)
    print(f"uniform_skeleton_rows={len(points)} conditional_risk={realized:.6g}")


if __name__ == "__main__":
    main()
