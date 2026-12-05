"""Replay conditional risk along three quartic Bézier design paths."""

from math import log2

import torch

from torch_bsf import BezierSpace, FixedControls, Samples, fit
from torch_bsf.optimization import gram_matrix


def _designs(h: float) -> dict[str, list[tuple[float, float]]]:
    return {
        "interior": [(0.25, 0.125), (0.25, 0.375), (0.25 + h, 0.25)],
        "vertex": [(0.125 - h, 0.25), (0.25 - h, 0.5), (h, h / 2), (h / 2, h)],
        "edge": [(h, 0.125), (h / 2, 0.25), (h / 4, 0.375), (h / 3, 0.5)],
    }


def _risk(space: BezierSpace, gram: torch.Tensor, proper: list[int], coordinates: list[tuple[float, float]]) -> float:
    points = torch.tensor([(x, y, 1 - x - y) for x, y in coordinates], dtype=torch.float64)
    size = len(points)
    zero = torch.zeros(size, dtype=torch.float64)
    fixed = FixedControls({index: zero for index in range(space.n_controls) if index not in proper})
    samples = Samples(points, torch.eye(size, dtype=torch.float64))
    fitted = fit(space, samples, fixed=fixed).require_success().model.coefficients.detach()
    risk = (fitted * (gram @ fitted)).sum()

    basis = space.basis(points).to_dense()[:, proper]
    estimator = torch.linalg.pinv(basis)
    proper_gram = gram[proper][:, proper]
    reference = (estimator * (proper_gram @ estimator)).sum()
    torch.testing.assert_close(risk, reference)
    return risk.item()


def _random_designs(space: BezierSpace, gram: torch.Tensor, proper: list[int]) -> None:
    trials, rows = 4096, 7
    generator = torch.Generator().manual_seed(24_618)
    uniform = torch.rand((trials, rows, 2, 3), generator=generator, dtype=torch.float64)
    exponentials = -uniform.clamp_min(torch.finfo(torch.float64).tiny).log()
    proper_gram = gram[proper][:, proper]
    print(f"seed=24618 random_designs={trials} rows={rows}")
    print("dirichlet_shape median_risk q95_risk q99_risk")
    for shape in (1, 2):
        raw = exponentials[:, :, :shape].sum(dim=2)
        points = raw / raw.sum(dim=2, keepdim=True)
        basis = space.basis(points.reshape(-1, 3)).to_dense()[:, proper].reshape(trials, rows, len(proper))
        estimator = torch.linalg.pinv(basis)
        risks = (estimator * (proper_gram @ estimator)).sum(dim=(-2, -1))
        quantiles = torch.quantile(risks, torch.tensor([0.5, 0.95, 0.99], dtype=torch.float64))
        print(shape, *(f"{risk:.7g}" for risk in quantiles.tolist()))


def main() -> None:
    space = BezierSpace.simplex(dimension=2, degree=4)
    gram = gram_matrix(space)
    proper = [space.control_index(index) for index in ((2, 1, 1), (1, 2, 1), (1, 1, 2))]
    previous = {}
    slopes = {}
    print("scale path conditional_risk log2_risk_ratio")
    for depth in range(5, 11):
        for name, coordinates in _designs(2.0**-depth).items():
            risk = _risk(space, gram, proper, coordinates)
            if name in previous:
                slopes[name] = log2(risk / previous[name])
            print(f"2^-{depth} {name} {risk:.8g} {slopes.get(name, float('nan')):.5f}")
            previous[name] = risk
    for name, power in (("interior", 2), ("vertex", 6), ("edge", 4)):
        assert abs(slopes[name] - power) < 0.05
    _random_designs(space, gram, proper)


if __name__ == "__main__":
    main()
