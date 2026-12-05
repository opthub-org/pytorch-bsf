"""Replay a coupled degree choice on a path of four Bézier interval charts."""

from math import isclose

import torch

from torch_bsf import BezierSpace, Points, SimploidalSet
from torch_bsf.sampling import skeleton_finite_sample_risk

_EVALUATION_WEIGHTS = (1 / 20, 1 / 20, 1 / 200, 179 / 200)
_AFFINE_BIAS = (27 / 4000, 281 / 40000, 0.0, 0.0)


def _prediction_risk(upgraded: tuple[int, ...], counts: tuple[int, ...]) -> float:
    domain = SimploidalSet()
    edges = [domain.add_simplex(1) for _ in _EVALUATION_WEIGHTS]
    for previous, following in zip(edges[:-1], edges[1:], strict=True):
        domain.identify(previous.face(0, 0), following.face(0, 1))
    vertices = [(edges[0], [1.0, 0.0]), *((edge, [0.0, 1.0]) for edge in edges)]
    degrees = {edge: 1 + (i in upgraded) for i, edge in enumerate(edges)}
    space = BezierSpace.on_set(domain, degree=degrees, default_degree=1)
    samples = [
        (edge, torch.tensor([site] * count, dtype=torch.float64))
        for (edge, site), count in zip(vertices, counts[: len(vertices)], strict=True)
    ]
    samples.extend(
        (edges[edge], torch.full((count, 2), 0.5, dtype=torch.float64))
        for edge, count in zip(upgraded, counts[len(vertices) :], strict=True)
    )
    design = Points.from_cells(space, samples)
    assert len(design) == sum(counts) == 40
    weights = dict(zip(edges, _EVALUATION_WEIGHTS, strict=True))
    variance = skeleton_finite_sample_risk(space, design, evaluation_weights=weights)
    bias = sum(value for i, value in enumerate(_AFFINE_BIAS) if i not in upgraded)
    return variance + bias


def main() -> None:
    affine = _prediction_risk((), (3, 5, 4, 14, 14))
    print("upgraded_edges counts prediction_risk_change")
    for edges, counts, expected in (
        ((0,), (2, 4, 3, 14, 13, 4), 23 / 819000),
        ((1,), (3, 4, 2, 14, 13, 4), 337 / 10920000),
        ((2,), (3, 5, 3, 14, 14, 1), 191 / 50400),
        ((3,), (3, 4, 3, 8, 7, 15), 20539 / 840000),
        ((0, 1), (2, 3, 2, 13, 12, 4, 4), -1123 / 10920000),
    ):
        change = _prediction_risk(edges, counts) - affine
        assert isclose(change, expected, rel_tol=1e-9, abs_tol=1e-12)
        print(edges, counts, f"{change:+.8f}")


if __name__ == "__main__":
    main()
