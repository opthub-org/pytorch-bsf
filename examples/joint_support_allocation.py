"""Plan shared support-validation and polynomial fitting sites on two intervals."""

from math import ceil, isclose

from torch_bsf import BezierSpace, Points
from torch_bsf.sampling import skeleton_finite_sample_risk

ROWS = [[1.0, 0.0], [0.5, 0.5], [0.0, 1.0]]
COSTS = (1, 3)
NOISE_VARIANCE = (1.0, 0.04)
CHART_WEIGHTS = (0.65, 0.35)
TOLERANCE = 0.1
REQUIRED_EXPOSURE = 8.0
BUDGET = 240


def _allocate(risk_per_block: tuple[float, float], floors: tuple[int, int]) -> tuple[int, int]:
    # Each block has one first reading at each of the three parameter rows.
    first_charge, second_charge = (cost * len(ROWS) for cost in COSTS)
    min_first, min_second = floors
    max_first = (BUDGET - min_second * second_charge) // first_charge
    candidates = ((first, (BUDGET - first * first_charge) // second_charge) for first in range(min_first, max_first + 1))
    return min(candidates, key=lambda pair: risk_per_block[0] / pair[0] + risk_per_block[1] / pair[1])


def main() -> None:
    space = BezierSpace.simplex(1, degree=2)
    unit = skeleton_finite_sample_risk(space, Points(ROWS))
    first_variance, second_variance = NOISE_VARIANCE
    risk_per_block = (unit * first_variance, unit * second_variance)
    first_weight, second_weight = CHART_WEIGHTS
    floors = (
        ceil(REQUIRED_EXPOSURE * first_weight / (TOLERANCE * len(ROWS))),
        ceil(REQUIRED_EXPOSURE * second_weight / (TOLERANCE * len(ROWS))),
    )
    print("plan counts validation_exposure geometry_risk")
    for label, minimum in (("geometry", (1, 1)), ("joint", floors)):
        blocks = _allocate(risk_per_block, minimum)
        counts = tuple(block * len(ROWS) for block in blocks)
        exposure = TOLERANCE * min(count / weight for count, weight in zip(counts, CHART_WEIGHTS, strict=True))
        risk = sum(value / block for value, block in zip(risk_per_block, blocks, strict=True))
        checked = sum(
            variance * skeleton_finite_sample_risk(space, Points(ROWS * block))
            for variance, block in zip(NOISE_VARIANCE, blocks, strict=True)
        )
        assert isclose(risk, checked, rel_tol=1e-10)
        assert sum(count * cost for count, cost in zip(counts, COSTS, strict=True)) <= BUDGET
        if label == "joint":
            assert exposure >= REQUIRED_EXPOSURE
        print(f"{label} {counts} {exposure:.5f} {risk:.6f}")


if __name__ == "__main__":
    main()
