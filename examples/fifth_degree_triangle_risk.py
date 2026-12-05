"""Replay conic and repeated-line risk growth in a degree-five triangle."""

from math import cos, log2, pi, sin

from quartic_triangle_risk_moments import _risk

from torch_bsf import BezierSpace
from torch_bsf.optimization import gram_matrix


def _patterns(width: float) -> dict[str, list[tuple[float, float]]]:
    radius = 0.19
    angles = [2 * pi * index / 5 for index in range(5)]
    anchors = [(0.3 + radius * cos(angle), 0.3 + radius * sin(angle)) for angle in angles]
    anchors.append((0.3 + (radius + width) * cos(pi / 7), 0.3 + (radius + width) * sin(pi / 7)))
    triangular_grid = ((0, 0), (1, 0), (2, 0), (0, 1), (1, 1), (0, 2))
    strip = [(0.15 + 0.1 * i, 1 / 3 + width * j) for i, j in triangular_grid]
    return {"conic": anchors, "repeated_line": strip}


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


if __name__ == "__main__":
    main()
