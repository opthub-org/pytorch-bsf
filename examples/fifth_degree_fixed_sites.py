"""Replay certified integer designs for a fifth-degree Bézier triangle."""

from quartic_triangle_risk_moments import _risk

from torch_bsf import BezierSpace
from torch_bsf.optimization import gram_matrix

_CERTIFIED_LOWER_BOUND = 3.7564307


def _sites(a: float, b: float, per_site: int, at_center: int) -> list[tuple[float, float]]:
    coordinates = []
    for repeated in (a, b):
        other = 1.0 - 2.0 * repeated
        coordinates.extend([(repeated, repeated), (repeated, other), (other, repeated)] * per_site)
    return coordinates + [(1.0 / 3.0, 1.0 / 3.0)] * at_center


def main() -> None:
    degree = 5
    space = BezierSpace.simplex(dimension=2, degree=degree)
    proper = [space.control_index((i, j, degree - i - j)) for i in range(1, degree - 1) for j in range(1, degree - i)]
    gram = gram_matrix(space)
    print("readings risk_coefficient relative_gap_upper_bound")
    for a, b, per_site, at_center, gap_limit in (
        (0.14907, 0.41697, 1, 0, 0.011),
        (0.15563, 0.43377, 1, 1, 0.009),
        (0.15363, 0.42921, 3, 2, 0.001),
    ):
        coordinates = _sites(a, b, per_site, at_center)
        count = len(coordinates)
        coefficient = count * _risk(space, gram, proper, coordinates)
        gap_bound = coefficient / _CERTIFIED_LOWER_BOUND - 1.0
        assert 0 < gap_bound < gap_limit
        print(f"{count:2d} {coefficient:.9f} {gap_bound:.6%}")


if __name__ == "__main__":
    main()
