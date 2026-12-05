"""Replay corner risk across reading counts with four perturbed fixed sites."""

from itertools import product
from math import log

import torch
from fifth_degree_hybrid_triangle import _risks

from torch_bsf import BezierSpace
from torch_bsf.optimization import gram_matrix

DTYPE = torch.float64


def main() -> None:
    space = BezierSpace.simplex(dimension=2, degree=5)
    proper = [space.control_index((i, j, 5 - i - j)) for i in range(1, 4) for j in range(1, 5 - i)]
    gram = gram_matrix(space)[proper][:, proper]
    base = torch.tensor(list(product((1 / 6, 1 / 3), (1 / 4, 5 / 12))), dtype=DTYPE)
    offsets = 1e-4 * torch.tensor([[1, 1], [2, -1], [-1, 1], [-1, -2]], dtype=DTYPE)
    fixed = base + offsets
    # The reference point lies on the conic through the fixed sites and the tested corner.
    reference = torch.tensor([0.3541666666666667, 0.4527611926442408], dtype=DTYPE)
    directions = torch.tensor([[1, 2], [2, 1], [3, 4], [1, 4], [4, 2]], dtype=DTYPE)
    radii = (4e-4, 2e-4)
    print("uniform_readings corner_growth predicted_risk_tail_power")
    for m in range(3, 7):
        points = torch.stack(
            [
                torch.cat((fixed, (reference + torch.tensor([0, radius], dtype=DTYPE))[None], radius * directions[: m - 1]))
                for radius in radii
            ]
        )
        risk = _risks(space, points, proper, gram)
        slope = log((risk[1] / risk[0]).item()) / log(radii[0] / radii[1])
        assert abs(slope - 6) < 0.08
        print(m, f"{slope:.6f}", f"{(2 * m - 1) / 6:.6f}")


if __name__ == "__main__":
    main()
