"""Replay stage-dependent pilot stopping in the Bezier prediction risk."""

from math import e, log, sqrt
from random import Random

import torch
from sequential_pilot_depth import _pilot_estimate

from torch_bsf import BezierSpace
from torch_bsf.optimization import gram_matrix


def main() -> None:
    space = BezierSpace.simplex(1, degree=1)
    sites = torch.tensor(((0.8, 0.2), (0.2, 0.8)), dtype=torch.float64)
    design = space.basis(sites).to_dense()
    gram = gram_matrix(space)
    within = sites.new_tensor(((2, 1), (1, 3)))
    inverse = torch.linalg.inv(design)
    trace = (gram @ inverse @ within @ inverse.T).trace().item()

    rng = Random(20261206)
    print("budget shared expected_prediction_risk oracle_lower_bound scaled_relative_excess")
    for budget in (2**20, 2**24, 2**28):
        blocks = []
        cost_batches, block = 0, 2
        while cost_batches + block <= budget // 16:
            blocks.append(block)
            cost_batches += block
            block *= 2
        largest = blocks[-1]
        tail = 1 / (256 * (1.25 + 0.5) ** 2)
        radii = [sqrt(2 * log(e * largest / size) / (tail * size)) for size in blocks]
        for shared in (1 - 16 / sqrt(largest), 1.0, 1 + 16 / sqrt(largest)):
            total = 0.0
            for _ in range(256):
                pilots = 0
                for size, radius in zip(blocks, radii, strict=True):
                    pilots += size
                    estimate = _pilot_estimate(rng, size, shared)
                    if abs(estimate - 1) > radius:
                        break
                depth = 2 if estimate >= 1 else 3
                fresh = (budget - 8 * pilots) // (6 + depth)
                assert pilots * 8 + fresh * (6 + depth) <= budget
                nominal_pilot = (estimate + 0.5) / pilots
                nominal_fresh = (estimate + 1 / depth) / fresh
                weight = nominal_fresh / (nominal_pilot + nominal_fresh)
                total += trace * (weight**2 * (shared + 0.5) / pilots + (1 - weight) ** 2 * (shared + 1 / depth) / fresh)
            mean = total / 256
            oracle = trace * min((6 + depth) * (shared + 1 / depth) for depth in (2, 3)) / budget
            scaled = sqrt(budget) * (mean / oracle - 1)
            assert -1e-9 <= scaled < 100
            print(f"{budget} {shared:.9g} {mean:.9g} {oracle:.9g} {scaled:.9g}")


if __name__ == "__main__":
    main()
