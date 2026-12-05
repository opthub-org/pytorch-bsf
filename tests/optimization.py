"""Objective minimization, exact constraints and stopping honesty."""

import math
import warnings
from fractions import Fraction
from itertools import product

import numpy as np
import pytest
import torch
from hypothesis import given

from tests.strategies import extreme_scalings
from torch_bsf import (
    BezierModel,
    BezierSpace,
    FixedControls,
    Points,
    PreconditionedSGD,
    QuadraticPenalty,
    Simploid,
    SimploidalSet,
    minimize,
)
from torch_bsf._costed_counts import minimum_cost_counts
from torch_bsf.optimization import optimal_fixed_site_budget, optimal_fixed_site_cost_counts, optimal_fixed_site_counts
from torch_bsf.results import ConvergenceWarning
from torch_bsf.sampling import grid


def test_fixed_site_budget_uses_site_order_and_cost_times_variance():
    space = BezierSpace.simplex(1, degree=1)
    sites = Points([[0.0, 1.0], [1.0, 0.0]])
    plan = optimal_fixed_site_budget(space, sites, observation_variances=[1.0, 9.0], observation_costs=[4.0, 1.0])
    # With identity interpolation, only the Gram, square roots, and log normalization contribute error.
    tolerance = 64 * 2**-53
    torch.testing.assert_close(plan.budget_fractions, torch.tensor([0.4, 0.6], dtype=torch.float64), rtol=tolerance, atol=0)
    assert plan.risk_coefficient == pytest.approx(25 / 3, rel=tolerance)
    balanced = optimal_fixed_site_budget(
        space, sites, observation_variances=[1e280, 1e-280], observation_costs=[1e-280, 1e280]
    )
    # Both sites have identical log scales. Logs of the inputs have magnitude below 650.
    torch.testing.assert_close(balanced.budget_fractions, torch.full((2,), 0.5, dtype=torch.float64), rtol=tolerance, atol=0)
    assert balanced.risk_coefficient == pytest.approx(4 / 3, rel=8 * 650 * 2**-53)


def test_fixed_site_budget_checks_design_and_inputs():
    space = BezierSpace.simplex(1, degree=1)
    sites = Points([[1.0, 0.0], [0.0, 1.0]])
    with pytest.raises(TypeError, match="must be Points"):
        optimal_fixed_site_budget(space, sites.parameters)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="one site per global control"):
        optimal_fixed_site_budget(space, Points([[1.0, 0.0]]))
    with pytest.raises(ValueError, match="rank deficient"):
        optimal_fixed_site_budget(space, Points([[1.0, 0.0], [1.0, 0.0]]))
    with pytest.raises(ValueError, match="observation_variances"):
        optimal_fixed_site_budget(space, sites, observation_variances=[0.0, 1.0])
    with pytest.raises(ValueError, match="real values"):
        optimal_fixed_site_budget(space, sites, observation_variances=torch.tensor([1j, 1j]))
    with pytest.raises(ValueError, match="observation_costs"):
        optimal_fixed_site_budget(space, sites, observation_costs=[1.0])
    with pytest.raises(ValueError, match="represented"):
        optimal_fixed_site_budget(space, sites, observation_variances=1e300, observation_costs=1e300)


def test_fixed_site_counts_match_exhaustive_affine_search():
    space = BezierSpace.simplex(1, degree=1)
    sites = Points([[1.0, 0.0], [0.0, 1.0]])
    for n in range(2, 14):
        allocation = optimal_fixed_site_counts(space, sites, n, observation_variances=[1.0, 9.0])
        assert sum(allocation.counts) == n
        left, right = allocation.counts
        # Identity interpolation with affine cardinal energies of one third.
        tolerance = 32 * 2**-53
        assert allocation.risk == pytest.approx((1 / left + 9 / right) / 3, rel=tolerance)
        assert allocation.risk == pytest.approx(min((1 / first + 9 / (n - first)) / 3 for first in range(1, n)), rel=tolerance)
    with pytest.raises(ValueError, match="n must be"):
        optimal_fixed_site_counts(space, sites, 1)


def test_fixed_site_counts_preserve_integer_ties_at_large_budgets():
    domain = SimploidalSet()
    interval = domain.add_simplex(1)
    space = BezierSpace.on_set(domain, degree=1)
    sites = Points.from_cells(space, [(interval, [[1, 0], [0, 1]])])
    weights: dict[int | Simploid, float] = {interval.face(0, 1): 1.0, interval.face(0, 0): 1.0}
    n = 10**10 + 1
    allocation = optimal_fixed_site_counts(space, sites, n, evaluation_weights=weights)
    assert allocation.counts == (n // 2 + 1, n // 2)
    # The diagonal evaluation Gram is half the identity.
    expected = sum(0.5 / count for count in allocation.counts)
    assert allocation.risk == pytest.approx(expected, rel=16 * 2**-53)


def test_fixed_site_cost_counts_handle_unequal_prices():
    space = BezierSpace.simplex(1, degree=1)
    sites = Points([[1.0, 0.0], [0.0, 1.0]])
    for costs, budget in (((2, 3), 8), ((4, 6), 17), ((300001, 400000), 1100001)):
        allocation = optimal_fixed_site_cost_counts(
            space, sites, budget, observation_costs=costs, observation_variances=[9.0, 12.0]
        )
        assert allocation.counts == (1, 2)
        assert allocation.risk == pytest.approx(5.0)
    same_cost = optimal_fixed_site_cost_counts(space, sites, 17, observation_costs=(2, 2))
    assert same_cost == optimal_fixed_site_counts(space, sites, 8)


def test_fixed_site_cost_counts_validate_prices_and_budget():
    space = BezierSpace.simplex(1, degree=1)
    sites = Points([[1.0, 0.0], [0.0, 1.0]])
    with pytest.raises(ValueError, match="one entry per site"):
        optimal_fixed_site_cost_counts(space, sites, 8, observation_costs=(2,))
    with pytest.raises(ValueError, match="observation_costs must be an integer"):
        optimal_fixed_site_cost_counts(space, sites, 8, observation_costs=(True, 2))
    with pytest.raises(ValueError, match="budget must be an integer >= 5"):
        optimal_fixed_site_cost_counts(space, sites, 4, observation_costs=(2, 3))


def test_fixed_site_cost_counts_keep_existing_readings_and_respect_caps():
    space = BezierSpace.simplex(1, degree=1)
    sites = Points([[1.0, 0.0], [0.0, 1.0]])
    existing = optimal_fixed_site_cost_counts(
        space, sites, 8, observation_costs=(2, 3), observation_variances=(9.0, 12.0), minimum_counts=(2, 1)
    )
    assert existing.counts == (2, 1)
    assert existing.risk == pytest.approx(5.5)
    saturated = optimal_fixed_site_cost_counts(space, sites, 30, observation_costs=(2, 3), maximum_counts=(2, 4))
    assert saturated.counts == (2, 4)
    partial = optimal_fixed_site_cost_counts(
        space, sites, 13, observation_costs=(2, 3), minimum_counts=(3, 1), maximum_counts=(None, 1)
    )
    assert partial.counts == (5, 1)


def test_fixed_site_cost_counts_validate_count_bounds():
    space = BezierSpace.simplex(1, degree=1)
    sites = Points([[1.0, 0.0], [0.0, 1.0]])
    with pytest.raises(ValueError, match="minimum_counts must have one entry per site"):
        optimal_fixed_site_cost_counts(space, sites, 8, observation_costs=(2, 3), minimum_counts=(2,))
    with pytest.raises(ValueError, match="maximum_counts must have one entry per site"):
        optimal_fixed_site_cost_counts(space, sites, 8, observation_costs=(2, 3), maximum_counts=(None,))
    with pytest.raises(ValueError, match="maximum_counts must be an integer >= 2"):
        optimal_fixed_site_cost_counts(
            space, sites, 8, observation_costs=(2, 3), minimum_counts=(2, 1), maximum_counts=(1, None)
        )
    with pytest.raises(ValueError, match="budget must be an integer >= 7"):
        optimal_fixed_site_cost_counts(space, sites, 6, observation_costs=(2, 3), minimum_counts=(2, 1))


def test_costed_count_windows_match_enumeration():
    costs = (2, 3, 5)
    coefficients = [Fraction(17, 3), Fraction(12, 7), Fraction(14, 5)]
    for budget in range(sum(costs), 41):
        returned = minimum_cost_counts(coefficients, costs, budget)
        candidates = product(*(range(1, (budget - sum(costs)) // cost + 2) for cost in costs))
        feasible = [counts for counts in candidates if sum(cost * n for cost, n in zip(costs, counts, strict=True)) <= budget]
        assert returned in feasible
        risk = sum(a / n for a, n in zip(coefficients, returned, strict=True))
        assert risk == min(sum(a / n for a, n in zip(coefficients, counts, strict=True)) for counts in feasible)


def test_costed_count_reference_handles_a_saturated_largest_weight():
    costs = (2, 3, 7)
    budget = 10**30
    coefficients = [Fraction(1), Fraction(10**40), Fraction(10_000)]
    counts = minimum_cost_counts(coefficients, costs, budget, [10**10, 5, 19], (None, 7, 19))
    assert counts == ((budget - 3 * 7 - 7 * 19) // 2, 7, 19)


def test_quadratic_convergence_and_copy():
    space = BezierSpace.simplex(1, degree=2)
    initial = BezierModel(space, torch.zeros(space.n_controls, 1, dtype=torch.float64))

    def target(y, t):
        return (y[:, 0] - 3).square()

    result = minimize(
        initial, target, points=grid(space, 20), method=PreconditionedSGD(max_iter=200, step_size=0.1, gradient_tolerance=1e-7)
    )
    assert result.success
    assert result.objective < 1e-12
    assert torch.count_nonzero(initial.coefficients) == 0
    assert result.model is not initial


def test_budget_and_fixed_values():
    space = BezierSpace.simplex(1, degree=1)
    initial = BezierModel(space, [[0.0], [0.0]])
    with pytest.warns(ConvergenceWarning):
        result = minimize(
            initial,
            lambda y, t: (y[:, 0] - 2).square(),
            fixed=FixedControls({0: [1.0]}),
            method=PreconditionedSGD(max_iter=1),
            seed=5,
        )
    assert not result.success and result.status == "iteration_limit"
    assert result.model.coefficients[0].item() == 1
    with pytest.raises(RuntimeError):
        result.require_success()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("preconditioner", ["gram", "none"])
def test_half_precision_metric_solve_is_promoted(dtype, preconditioner):
    space = BezierSpace.simplex(1, degree=1)
    initial = BezierModel(space, torch.zeros(2, 1, dtype=dtype))
    with pytest.warns(ConvergenceWarning):
        result = minimize(
            initial,
            lambda y, p: (y[:, 0] - 1).square(),
            points=grid(space, 4),
            method=PreconditionedSGD(max_iter=2, step_size=0.1, preconditioner=preconditioner),
        )
    assert result.model.coefficients.dtype == torch.float32
    assert initial.coefficients.dtype == dtype
    assert torch.isfinite(result.model.coefficients).all()
    assert result.objective < 1
    assert torch.count_nonzero(initial.coefficients) == 0


@pytest.mark.parametrize("ending", ["all_fixed", "gradient_tolerance", "callback_stop", "iteration_limit"])
def test_large_unpenalized_objective(ending):
    space = BezierSpace.simplex(1, degree=1)
    initial = BezierModel(space, torch.full((2, 1), 1e200, dtype=torch.float64))
    fixed = FixedControls({0: [1e200], 1: [1e200]}) if ending == "all_fixed" else None
    method = PreconditionedSGD(max_iter=1, gradient_tolerance=1e-6 if ending == "gradient_tolerance" else None)

    def run():
        return minimize(
            initial,
            lambda y, p: y[:, 0] if ending == "all_fixed" else y[:, 0] * 0,
            points=grid(space, 4),
            method=method,
            callback=(lambda record, model: True) if ending == "callback_stop" else None,
            fixed=fixed,
        )

    if ending == "iteration_limit":
        with pytest.warns(ConvergenceWarning):
            result = run()
    else:
        result = run()
    assert result.status == ending
    assert math.isfinite(result.objective)
    # Four-term basis evaluation and the mean introduce at most eight float64 roundings.
    assert result.objective == pytest.approx(1e200 if ending == "all_fixed" else 0, rel=8 * 2**-53, abs=0)


@given(scale=extreme_scalings(500))
def test_penalty_scale_invariance(scale):
    space = BezierSpace.simplex(1, degree=1)
    initial = BezierModel(space, torch.tensor([[scale], [-scale]], dtype=torch.float64))
    result = minimize(
        initial,
        lambda y, p: y[:, 0] * 0,
        points=grid(space, 4),
        penalty=QuadraticPenalty(ridge=(1 / scale) ** 2, smoothness=(1 / scale) ** 2),
        fixed=FixedControls({0: [scale], 1: [-scale]}),
    )
    # Powers of two scale exactly; ridge is 2 and the single edge contributes 4.
    assert result.objective == 6.0


@pytest.mark.parametrize("ending", ["all_fixed", "gradient_tolerance", "callback_stop", "iteration_limit"])
def test_unrepresentable_objective_raises(ending):
    space = BezierSpace.simplex(1, degree=1)
    initial = BezierModel(space, torch.full((2, 1), 1e200, dtype=torch.float64))
    with pytest.raises(ArithmeticError, match="objective"):
        minimize(
            initial,
            lambda y, p: y[:, 0] * 0,
            points=grid(space, 4),
            penalty=QuadraticPenalty(ridge=1),
            fixed=FixedControls({0: [1e200], 1: [1e200]}) if ending == "all_fixed" else None,
            method=PreconditionedSGD(max_iter=1, gradient_tolerance=1 if ending == "gradient_tolerance" else None),
            callback=(lambda record, model: True) if ending == "callback_stop" else None,
        )


def test_nonfinite_update_raises():
    space = BezierSpace.simplex(1, degree=1)
    initial = BezierModel(space, torch.zeros(2, 1, dtype=torch.float64))
    with pytest.raises(ArithmeticError, match="update"):
        minimize(
            initial,
            lambda y, p: y[:, 0] * 1e100,
            points=grid(space, 4),
            method=PreconditionedSGD(max_iter=1, step_size=1e300, preconditioner="none"),
        )


@pytest.mark.parametrize("ridge,smoothness,expected", [(1e-300, 0, 2e100), (0, 1e-300, 4e100)])
def test_small_weight_avoids_intermediate_square_overflow(ridge, smoothness, expected):
    space = BezierSpace.simplex(1, degree=1)
    initial = BezierModel(space, torch.tensor([[1e200], [-1e200]], dtype=torch.float64))
    result = minimize(
        initial,
        lambda y, p: y[:, 0] * 0,
        points=grid(space, 4),
        penalty=QuadraticPenalty(ridge=ridge, smoothness=smoothness),
        fixed=FixedControls({0: [1e200], 1: [-1e200]}),
    )
    # sqrt, scaling, subtraction, square and sum incur at most eight float64 roundings.
    assert result.objective == pytest.approx(expected, rel=8 * 2**-53)


def test_representable_large_loss_mean():
    space = BezierSpace.simplex(1, degree=1)
    initial = BezierModel(space, torch.zeros(2, 1, dtype=torch.float64))
    result = minimize(
        initial, lambda y, p: y[:, 0] * 0 + 1e308, points=grid(space, 4), fixed=FixedControls({0: [0.0], 1: [0.0]})
    )
    assert result.objective == pytest.approx(1e308, rel=8 * 2**-53)


def test_large_constant_controls_have_zero_smoothness():
    space = BezierSpace.simplex(1, degree=1)
    initial = BezierModel(space, torch.full((2, 1), 1e200, dtype=torch.float64))
    result = minimize(
        initial,
        lambda y, p: y[:, 0] * 0,
        points=grid(space, 4),
        penalty=QuadraticPenalty(smoothness=1e300),
        fixed=FixedControls({0: [1e200], 1: [1e200]}),
    )
    assert result.objective == 0


@pytest.mark.parametrize("coefficient,weight", [(1e30, 1e-100), (1e-30, 1e100)])
@pytest.mark.parametrize("kind", ["ridge", "smoothness"])
def test_float32_penalty_weights_are_not_narrowed(coefficient, weight, kind):
    space = BezierSpace.simplex(1, degree=1)
    controls = torch.tensor([[coefficient], [-coefficient]], dtype=torch.float32)
    initial = BezierModel(space, controls)
    result = minimize(
        initial,
        lambda y, p: y[:, 0] * 0,
        points=grid(space, 4),
        penalty=QuadraticPenalty(**{kind: weight}),
        fixed=FixedControls({0: controls[0], 1: controls[1]}),
    )
    actual = float(controls[0, 0])
    expected = (2 if kind == "ridge" else 4) * weight * actual * actual
    # Input rounding is captured in actual; eight float64 operations bound evaluation.
    assert result.objective == pytest.approx(expected, rel=8 * 2**-53, abs=0)
    assert result.model.coefficients.dtype == torch.float32


@pytest.mark.parametrize("kind", ["ridge", "smoothness"])
def test_penalty_near_float64_maximum(kind):
    space = BezierSpace.simplex(1, degree=1)
    coefficient = math.sqrt(torch.finfo(torch.float64).max / 2)
    controls = torch.tensor([[coefficient], [0]], dtype=torch.float64)
    initial = BezierModel(space, controls)
    result = minimize(
        initial,
        lambda y, p: y[:, 0] * 0,
        points=grid(space, 4),
        penalty=QuadraticPenalty(**{kind: 2}),
        fixed=FixedControls({0: controls[0], 1: controls[1]}),
    )
    expected = 2 * coefficient * coefficient
    assert math.isfinite(expected)
    # Identical multiplication order gives an exact boundary reference.
    assert result.objective == expected


def test_smoothness_with_unrepresentable_difference():
    space = BezierSpace.simplex(1, degree=1)
    controls = torch.tensor([[1e308], [-1e308]], dtype=torch.float64)
    initial = BezierModel(space, controls)
    result = minimize(
        initial,
        lambda y, p: y[:, 0] * 0,
        points=grid(space, 4),
        penalty=QuadraticPenalty(smoothness=1e-320),
        fixed=FixedControls({0: controls[0], 1: controls[1]}),
    )
    # The half-difference is 1e308; a power-of-two rescale introduces no rounding.
    assert result.objective == (1e308 * 1e-320) * 1e308 * 4


@pytest.mark.parametrize("preconditioner,expected_ratio", [("none", 1 / 3), ("gram", 1 / 5)])
def test_float32_large_ridge_keeps_representable_update(preconditioner, expected_ratio):
    space = BezierSpace.simplex(1, degree=1)
    initial = BezierModel(space, torch.full((2, 1), 1e-30, dtype=torch.float32))
    with pytest.warns(ConvergenceWarning):
        result = minimize(
            initial,
            lambda y, p: y[:, 0] * 0,
            points=grid(space, 4),
            penalty=QuadraticPenalty(ridge=1e40),
            method=PreconditionedSGD(max_iter=1, step_size=1e-40, preconditioner=preconditioner),
        )
    # Uniform coefficients are an eigenvector of the degree-one Gram with
    # eigenvalue 1/2; identity has eigenvalue 1. Six float32 gradient/update
    # roundings plus float64 solve roundoff are bounded by 32u32.
    torch.testing.assert_close(result.model.coefficients, initial.coefficients * expected_ratio, rtol=32 * 2**-24, atol=0)
    assert result.model.coefficients.dtype == torch.float32


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS device is unavailable")
@pytest.mark.parametrize("preconditioner", ["none", "gram"])
@pytest.mark.parametrize("coefficient,weight,step_size", [(1, 0, 0.01), (1e30, 1e-100, 0.01), (1e-30, 1e40, 1e-40)])
def test_mps_optimizer_keeps_device_with_wide_penalties(preconditioner, coefficient, weight, step_size):
    space = BezierSpace.simplex(1, degree=1)
    initial = BezierModel(space, torch.full((2, 1), coefficient, dtype=torch.float32, device="mps"))
    with pytest.warns(ConvergenceWarning):
        result = minimize(
            initial,
            lambda y, p: y[:, 0] * 0,
            points=grid(space, 4),
            penalty=QuadraticPenalty(ridge=weight),
            method=PreconditionedSGD(max_iter=1, step_size=step_size, preconditioner=preconditioner),
        )
    assert result.model.coefficients.device.type == "mps"
    assert result.model.coefficients.dtype == torch.float32
    assert math.isfinite(result.objective)
    updated = result.model.coefficients.detach().cpu().double().flatten().tolist()
    expected_objective = sum((weight * value) * value for value in updated)
    assert result.objective == pytest.approx(expected_objective, rel=16 * 2**-53, abs=0)
    metric_eigenvalue = 1 if preconditioner == "none" else 0.5
    ratio = metric_eigenvalue / (metric_eigenvalue + 2 * step_size * weight)
    # Float32 basis/backprop plus transfers and a wide solve: 64u32 allows
    # MPS accumulation differences without hiding a lost update.
    torch.testing.assert_close(result.model.coefficients.cpu(), initial.coefficients.cpu() * ratio, rtol=64 * 2**-24, atol=0)


@pytest.mark.parametrize("preconditioner", ["none", "gram"])
@pytest.mark.parametrize("step_decay", ["constant", "sqrt"])
def test_scale_smoothness_before_accumulating_edges(preconditioner, step_decay):
    from torch_bsf.optimization import gram_matrix

    space = BezierSpace.simplex(1, degree=2)
    controls = torch.tensor([[0.0], [1e-160], [0.0]], dtype=torch.float64)
    initial = BezierModel(space, controls)
    metric = gram_matrix(space) if preconditioner == "gram" else torch.eye(3, dtype=torch.float64)
    laplacian = torch.tensor([[1, -1, 0], [-1, 2, -1], [0, -1, 1]], dtype=torch.float64)
    expected = controls.clone()
    for k in range(2):
        alpha = 1e-310 / math.sqrt(k + 1) if step_decay == "sqrt" else 1e-310
        # Zero data gradient makes the regularized update A^-1 M P. Scale the
        # scalar edge weight before forming L so its middle diagonal is finite.
        expected = torch.linalg.solve(metric + ((1e308 * alpha) * 2) * laplacian, metric @ expected)
    with pytest.warns(ConvergenceWarning):
        result = minimize(
            initial,
            lambda y, p: y[:, 0] * 0,
            points=grid(space, 4),
            penalty=QuadraticPenalty(smoothness=1e308),
            method=PreconditionedSGD(max_iter=2, step_size=1e-310, step_decay=step_decay, preconditioner=preconditioner),
        )
    # Two equivalent 3x3 solves/updates and large-gradient multiplication are
    # bounded by 2048 float64 roundings (including the modest Gram condition).
    torch.testing.assert_close(result.model.coefficients, expected, rtol=2048 * 2**-53, atol=0)


@pytest.mark.parametrize("kind", ["maximum", "cancellation", "subnormal"])
def test_finite_extreme_loss_mean_and_gradient(kind):
    from torch_bsf.optimization import _objective

    maximum = torch.finfo(torch.float64).max
    tiny = math.ulp(0.0)
    losses = {"maximum": [maximum] * 3, "cancellation": [maximum, 3 * tiny, -maximum], "subnormal": [tiny] * 3}[kind]
    expected = maximum if kind == "maximum" else tiny
    space = BezierSpace.simplex(0, degree=0)
    initial = BezierModel(space, torch.zeros(1, 1, dtype=torch.float64))
    points = Points(torch.empty(3, 0, dtype=torch.float64))

    def loss(y, p):
        return y[:, 0] + torch.tensor(losses, dtype=torch.float64)

    objective = _objective(initial, loss, points, QuadraticPenalty())
    (gradient,) = torch.autograd.grad(objective, initial.coefficients)
    assert objective.item() == expected
    # The three derivative contributions are 1/3; their rounded sum is one.
    torch.testing.assert_close(gradient, torch.ones_like(gradient), rtol=4 * 2**-53, atol=0)
    result = minimize(initial, loss, points=points, method=PreconditionedSGD(gradient_tolerance=1))
    assert result.success and result.status == "gradient_tolerance"
    assert result.objective == expected


def test_finite_update_when_step_product_overflows():
    space = BezierSpace.simplex(0, degree=0)
    initial = BezierModel(space, torch.tensor([[1e308]], dtype=torch.float64))
    with pytest.warns(ConvergenceWarning):
        result = minimize(
            initial,
            lambda y, p: torch.where(y[:, 0] > 0, 2 * (y[:, 0] - 1e308), y[:, 0] + 1e308),
            points=Points(torch.empty(1, 0, dtype=torch.float64)),
            method=PreconditionedSGD(max_iter=1, step_size=1e308, preconditioner="none"),
        )
    # The exact update 1e308 - 1e308*2 is representable, though the product is not.
    assert result.model.coefficients.item() == -1e308


def test_large_step_does_not_underflow_direction_before_scaling():
    space = BezierSpace.simplex(0, degree=0)
    initial = BezierModel(space, torch.tensor([[1e-300]], dtype=torch.float64))
    with pytest.warns(ConvergenceWarning):
        result = minimize(
            initial,
            lambda y, p: y[:, 0] * 0,
            points=Points(torch.empty(1, 0, dtype=torch.float64)),
            penalty=QuadraticPenalty(ridge=1),
            method=PreconditionedSGD(max_iter=1, step_size=1e100, preconditioner="none"),
        )
    # The exact implicit-ridge result is below the smallest subnormal. Compare
    # in initial-coefficient units to allow 64u of cancellation in the update.
    assert abs(result.model.coefficients.item() / 1e-300) <= 64 * 2**-53


@pytest.mark.parametrize("preconditioner", ["none", "gram"])
def test_unrepresentable_step_matrix_raises(preconditioner):
    space = BezierSpace.simplex(0, degree=0)
    initial = BezierModel(space, torch.tensor([[1e-100]], dtype=torch.float64))
    with pytest.raises(ArithmeticError, match="metric matrix"):
        minimize(
            initial,
            lambda y, p: y[:, 0] * 0,
            points=Points(torch.empty(1, 0, dtype=torch.float64)),
            penalty=QuadraticPenalty(ridge=1e300),
            method=PreconditionedSGD(max_iter=1, step_size=1e100, preconditioner=preconditioner),
        )


def test_update_outside_model_dtype_raises():
    space = BezierSpace.simplex(0, degree=0)
    initial = BezierModel(space, torch.zeros(1, 1, dtype=torch.float32))
    with pytest.raises(ArithmeticError, match="update"):
        minimize(
            initial,
            lambda y, p: y[:, 0] * 1e30,
            points=Points(torch.empty(1, 0, dtype=torch.float32)),
            method=PreconditionedSGD(max_iter=1, step_size=1e20, preconditioner="none"),
        )


@pytest.mark.parametrize("step_decay", ["constant", "sqrt"])
def test_regularizer_topology_is_prepared_once(step_decay):
    from unittest.mock import patch

    import torch_bsf.optimization as optimization

    space = BezierSpace.simplex(1, degree=2)
    initial = BezierModel(space, torch.zeros(3, 1, dtype=torch.float64))
    with (
        patch("torch.zeros", wraps=torch.zeros) as zeros,
        patch("torch_bsf.optimization._regularizer", wraps=optimization._regularizer) as assemble,
        pytest.warns(ConvergenceWarning),
    ):
        minimize(
            initial,
            lambda y, p: (y[:, 0] - 1).square(),
            points=grid(space, 4),
            penalty=QuadraticPenalty(ridge=0.1, smoothness=0.1),
            method=PreconditionedSGD(max_iter=5, preconditioner="none", step_decay=step_decay),
        )
    # The only zeros(3,3) allocation is the unweighted topology, irrespective
    # of iteration count/decay. Constant matrices assemble only once.
    assert sum(call.args[:2] == (3, 3) for call in zeros.call_args_list) == 1
    assert assemble.call_count == (1 if step_decay == "constant" else 5)


def test_smoothness_overflowing_difference_has_finite_gradient():
    from torch_bsf.optimization import _objective

    space = BezierSpace.simplex(1, degree=1)
    initial = BezierModel(space, torch.tensor([[1e308], [-1e308]], dtype=torch.float64))
    points = grid(space, 2)
    penalty = QuadraticPenalty(smoothness=1e-310)

    def loss(y, p):
        return y[:, 0] * 0

    objective = _objective(initial, loss, points, penalty)
    (gradient,) = torch.autograd.grad(objective, initial.coefficients)
    expected = (penalty.smoothness * 1e308) * 4
    # Four weighted products/transfers bound gradient rounding; the subnormal
    # input weight is included in expected rather than treated as exact1e-310.
    torch.testing.assert_close(
        gradient, torch.tensor([[expected], [-expected]], dtype=torch.float64), rtol=16 * 2**-53, atol=0
    )
    assert math.isfinite(objective.item())
    with pytest.warns(ConvergenceWarning):
        result = minimize(
            initial, loss, points=points, penalty=penalty, method=PreconditionedSGD(max_iter=1, preconditioner="none")
        )
    assert math.isfinite(result.objective)


@pytest.mark.parametrize("ridge", [0, 0.1])
def test_plain_sgd_does_not_allocate_dense_metric(ridge):
    from unittest.mock import patch

    space = BezierSpace.simplex(1, degree=3)
    initial = BezierModel(space, torch.zeros(4, 2, dtype=torch.float64))
    with (
        patch("torch.eye", side_effect=AssertionError("unexpected identity")),
        patch("torch.linalg.solve", side_effect=AssertionError("unexpected solve")),
        patch("torch.linalg.lu_factor", side_effect=AssertionError("unexpected factorization")),
        pytest.warns(ConvergenceWarning),
    ):
        result = minimize(
            initial,
            lambda y, p: (y - 1).square().sum(1),
            points=grid(space, 4),
            penalty=QuadraticPenalty(ridge=ridge),
            method=PreconditionedSGD(max_iter=5, preconditioner="none"),
        )
    assert result.n_iterations == 5


@pytest.mark.parametrize("step_decay", ["constant", "sqrt"])
@pytest.mark.parametrize("smoothness", [0, 0.1])
def test_preconditioner_factorization_reused(step_decay, smoothness):
    from unittest.mock import patch

    space = BezierSpace.simplex(1, degree=3)
    initial = BezierModel(space, torch.zeros(4, 1, dtype=torch.float64))
    with patch("torch.linalg.lu_factor", wraps=torch.linalg.lu_factor) as factor, pytest.warns(ConvergenceWarning):
        minimize(
            initial,
            lambda y, p: (y[:, 0] - 1).square(),
            points=grid(space, 4),
            penalty=QuadraticPenalty(smoothness=smoothness),
            method=PreconditionedSGD(max_iter=5, step_decay=step_decay),
        )
    assert factor.call_count == (5 if smoothness and step_decay == "sqrt" else 1)


@pytest.mark.parametrize("preconditioner", ["none", "gram"])
@pytest.mark.parametrize("step_decay", ["constant", "sqrt"])
@pytest.mark.parametrize("ridge,smoothness", [(0, 0), (0.1, 0), (0, 0.1), (0.1, 0.1)])
@pytest.mark.parametrize("constrained", [True, False])
def test_cached_updates_match_reference(preconditioner, step_decay, ridge, smoothness, constrained):
    from torch_bsf.optimization import gram_matrix

    space = BezierSpace.simplex(1, degree=2)
    points = grid(space, 4)
    initial = BezierModel(space, torch.tensor([[0.0, 0.1], [0.2, 0.3], [0.4, 0.5]], dtype=torch.float64))
    reference = initial.coefficients.detach().clone().requires_grad_()
    free = torch.tensor([not constrained, True, True])
    metric = gram_matrix(space) if preconditioner == "gram" else torch.eye(3, dtype=torch.float64)
    regularizer = torch.eye(3, dtype=torch.float64) * ridge
    for i, j in space.adjacency().tolist():
        regularizer[i, i] += smoothness
        regularizer[j, j] += smoothness
        regularizer[i, j] -= smoothness
        regularizer[j, i] -= smoothness
    basis = space.basis(points)
    for k in range(5):
        value = (basis.matmat(reference) - 1).square().sum(1).mean() + ridge * reference.square().sum()
        edges = space.adjacency()
        value = value + smoothness * (reference[edges[:, 0]] - reference[edges[:, 1]]).square().sum()
        (gradient,) = torch.autograd.grad(value, reference)
        alpha = 0.01 / math.sqrt(k + 1) if step_decay == "sqrt" else 0.01
        direction = torch.linalg.solve((metric + 2 * alpha * regularizer)[free][:, free], gradient[free])
        with torch.no_grad():
            reference[free] -= alpha * direction
    with pytest.warns(ConvergenceWarning):
        result = minimize(
            initial,
            lambda y, p: (y - 1).square().sum(1),
            points=points,
            fixed=FixedControls({0: initial.coefficients[0]}) if constrained else None,
            penalty=QuadraticPenalty(ridge=ridge, smoothness=smoothness),
            method=PreconditionedSGD(max_iter=5, step_size=0.01, preconditioner=preconditioner, step_decay=step_decay),
            seed=0,
        )
    # Five small updates with <=3 control solves, summations and penalty scaling:
    # 512u allows accumulated float64 roundoff in equivalent LU/diagonal paths.
    torch.testing.assert_close(result.model.coefficients, reference, rtol=512 * 2**-53, atol=512 * 2**-53)


@given(scale=extreme_scalings(400))
def test_diagonal_sgd_scale_invariance(scale):
    space = BezierSpace.simplex(1, degree=1)
    controls = torch.tensor([[scale], [-scale]], dtype=torch.float64)
    initial = BezierModel(space, controls)
    with pytest.warns(ConvergenceWarning):
        result = minimize(
            initial,
            lambda y, p: y[:, 0].square(),
            points=grid(space, 1),
            penalty=QuadraticPenalty(ridge=0.25),
            method=PreconditionedSGD(max_iter=1, step_size=0.1, preconditioner="none"),
            seed=0,
        )
    # Endpoints give gradient=P, so the regularized update multiplies by 6/7.
    # Six scalar operations in the update plus penalty gradients fit within 32u.
    torch.testing.assert_close(
        result.model.coefficients / scale, torch.tensor([[6 / 7], [-6 / 7]], dtype=torch.float64), rtol=32 * 2**-53, atol=0
    )


@pytest.mark.parametrize("wrap", [np.array, tuple, list, lambda x: np.array(x[0]), lambda x: np.array(x * 2)])
def test_preconditioner_rejects_non_string_choice(wrap):
    value = wrap(["gram"])
    with pytest.raises(ValueError, match="preconditioner"):
        PreconditionedSGD(preconditioner=value)


@pytest.mark.parametrize("option", ("gram", "none"))
@pytest.mark.parametrize("string_type", [str, np.str_])
def test_preconditioner_accepts_string_choice(string_type, option):
    value = string_type(option)
    PreconditionedSGD(preconditioner=value)


@pytest.mark.parametrize("wrap", [np.array, tuple, list, lambda x: np.array(x[0]), lambda x: np.array(x * 2)])
def test_step_decay_rejects_non_string_choice(wrap):
    value = wrap(["sqrt"])
    with pytest.raises(ValueError, match="step_decay"):
        PreconditionedSGD(step_decay=value)


@pytest.mark.parametrize("option", ("constant", "sqrt"))
@pytest.mark.parametrize("string_type", [str, np.str_])
def test_step_decay_accepts_string_choice(string_type, option):
    value = string_type(option)
    PreconditionedSGD(step_decay=value)


def _quadratic_loss(calls: list[int] | None = None):
    def loss(y, t):
        if calls is not None:
            calls.append(len(t))
        return (y[:, 0] - 3).square()

    return loss


@pytest.mark.parametrize("batch_size", [None, 21, 50])
def test_full_batch_tolerance_evaluates_loss_once_per_iteration(batch_size):
    space = BezierSpace.simplex(1, degree=2)
    initial = BezierModel(space, torch.zeros(space.n_controls, 1, dtype=torch.float64))
    calls: list[int] = []
    with pytest.warns(ConvergenceWarning):
        result = minimize(
            initial,
            _quadratic_loss(calls),
            points=grid(space, 20),
            method=PreconditionedSGD(max_iter=3, batch_size=batch_size, gradient_tolerance=1e-30),
            seed=0,
        )
    # One full-sample evaluation per iteration, plus one final check reused as the objective.
    assert calls == [21] * 4
    assert [record.iteration for record in result.history] == [0, 1, 2]


def test_full_batch_tolerance_history_reports_full_objective():
    space = BezierSpace.simplex(1, degree=2)
    initial = BezierModel(space, torch.zeros(space.n_controls, 1, dtype=torch.float64))
    with pytest.warns(ConvergenceWarning):
        result = minimize(
            initial,
            _quadratic_loss(),
            points=grid(space, 20),
            method=PreconditionedSGD(max_iter=1, gradient_tolerance=1e-30),
        )
    assert result.history[0].loss == 9.0


def test_partial_minibatch_tolerance_keeps_separate_evaluations():
    space = BezierSpace.simplex(1, degree=2)
    initial = BezierModel(space, torch.zeros(space.n_controls, 1, dtype=torch.float64))
    calls: list[int] = []
    with pytest.warns(ConvergenceWarning):
        minimize(
            initial,
            _quadratic_loss(calls),
            points=grid(space, 20),
            method=PreconditionedSGD(max_iter=2, batch_size=5, gradient_tolerance=1e-30),
            seed=0,
        )
    assert calls == [21, 5, 21, 5, 21]


@pytest.mark.parametrize("batch_size", [None, 7])
def test_tolerance_reached_by_last_update_succeeds(batch_size):
    space = BezierSpace.simplex(1, degree=2)
    initial = BezierModel(space, torch.zeros(space.n_controls, 1, dtype=torch.float64))
    points = grid(space, 20)

    def run(max_iter):
        method = PreconditionedSGD(max_iter=max_iter, step_size=0.1, batch_size=batch_size, gradient_tolerance=1e-7)
        return minimize(initial, _quadratic_loss(), points=points, method=method, seed=3)

    reference = run(200)
    assert reference.success and reference.n_iterations > 0
    # The budget ends exactly at the update that reaches the tolerance.
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        result = run(reference.n_iterations)
    assert result.success and result.status == "gradient_tolerance"
    assert result.n_iterations == reference.n_iterations
    assert result.objective == reference.objective
    torch.testing.assert_close(result.model.coefficients, reference.model.coefficients, rtol=0, atol=0)
    result.require_success()


def test_tolerance_reached_by_single_update_succeeds():
    space = BezierSpace.simplex(1, degree=1)
    initial = BezierModel(space, torch.zeros(space.n_controls, 1, dtype=torch.float64))
    # The unpreconditioned gradient of the mean of (y - 3)^2 on both vertices is
    # -3 per control, so one step of size 1 lands exactly on the minimizer.
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        result = minimize(
            initial,
            _quadratic_loss(),
            points=grid(space, 2),
            method=PreconditionedSGD(max_iter=1, step_size=1, preconditioner="none", gradient_tolerance=0),
        )
    assert result.success and result.status == "gradient_tolerance"
    assert result.n_iterations == 1 and result.objective == 0


def test_callback_stop_is_not_promoted_to_convergence():
    space = BezierSpace.simplex(1, degree=1)
    initial = BezierModel(space, torch.zeros(space.n_controls, 1, dtype=torch.float64))
    result = minimize(
        initial,
        _quadratic_loss(),
        points=grid(space, 2),
        method=PreconditionedSGD(max_iter=1, step_size=1, preconditioner="none", gradient_tolerance=0),
        callback=lambda record, model: True,
    )
    assert not result.success and result.status == "callback_stop"


def _glued_triangles(degree):
    from torch_bsf import SimploidalSet

    domain = SimploidalSet()
    left, right = domain.add_simplex(2), domain.add_simplex(2)
    domain.identify(left.face(0, 0), right.face(0, 1))
    return BezierSpace.on_set(domain, degree=degree)


@pytest.mark.parametrize(
    "space",
    [
        BezierSpace.simplex(1, degree=3),
        BezierSpace.simplex(3, degree=4),
        BezierSpace.simploid((2, 1), degree=2),
        _glued_triangles(3),
    ],
    ids=["segment", "tetrahedron", "prism", "glued"],
)
@pytest.mark.parametrize("constrained", [False, True])
def test_vectorized_regularizer_matches_edge_loop(space, constrained):
    from torch_bsf.optimization import _prepare_regularizer

    n = space.n_controls
    model = BezierModel(space, torch.zeros(n, 1, dtype=torch.float64))
    free = torch.ones(n, dtype=torch.bool)
    if constrained:
        free[::3] = False
    # The former per-edge assembly, kept here as the reference.
    topology = torch.zeros(n, n, dtype=torch.float64)
    for i, j in space.adjacency().tolist():
        topology[i, i] += 1
        topology[j, j] += 1
        topology[i, j] -= 1
        topology[j, i] -= 1
    penalty = QuadraticPenalty(ridge=0.1, smoothness=0.3)
    for alpha in (1.0, 0.07):
        expected = topology[free][:, free] * ((penalty.smoothness * alpha) * 2)
        expected.diagonal().add_((penalty.ridge * alpha) * 2)
        matrix = _prepare_regularizer(model, penalty, free)(alpha)
        assert matrix is not None and torch.equal(matrix, expected)


def _evaluate_with_validation(self, points, groups):
    # The former evaluation: copy, regroup and revalidate on every call.
    return self(points)


@pytest.mark.parametrize("multi_cell", [False, True])
@pytest.mark.parametrize(
    "method,penalty,constrained",
    [
        (PreconditionedSGD(max_iter=15, step_size=0.1), QuadraticPenalty(), False),
        (PreconditionedSGD(max_iter=15, step_size=0.1, batch_size=7, step_decay="sqrt"), QuadraticPenalty(0.01, 0.05), True),
        (
            PreconditionedSGD(max_iter=15, step_size=0.1, preconditioner="none", batch_size=5),
            QuadraticPenalty(smoothness=0.05),
            False,
        ),
        (PreconditionedSGD(max_iter=15, step_size=0.1, gradient_tolerance=1e-3), QuadraticPenalty(ridge=0.01), True),
    ],
)
def test_minimize_hot_path_matches_validated_evaluation(multi_cell, method, penalty, constrained):
    from unittest.mock import patch

    from torch_bsf.sampling import sample

    space = _glued_triangles(2) if multi_cell else BezierSpace.simploid((1, 1), degree=2)
    initial = BezierModel(space, torch.zeros(space.n_controls, 2, dtype=torch.float64))
    target = torch.tensor([1.0, -0.5], dtype=torch.float64)

    def loss(values, points):
        return (values - target).square().sum(1) * (1 + points.parameters[:, 0])

    def run():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            return minimize(
                initial,
                loss,
                method=method,
                points=sample(space, 30, seed=1),
                seed=3,
                penalty=penalty,
                fixed=FixedControls({0: [0.3, -0.2]}) if constrained else None,
            )

    fast = run()
    with patch.object(BezierModel, "_evaluate", _evaluate_with_validation):
        reference = run()
    assert torch.equal(fast.model.coefficients, reference.model.coefficients)
    assert fast.history == reference.history
    assert (fast.objective, fast.status, fast.n_iterations) == (reference.objective, reference.status, reference.n_iterations)


def test_minimize_validates_the_batch_once():
    from unittest.mock import patch

    space = _glued_triangles(2)
    initial = BezierModel(space, torch.zeros(space.n_controls, 1, dtype=torch.float64))
    with (
        patch.object(BezierSpace, "_validate_groups", autospec=True, side_effect=BezierSpace._validate_groups) as check,
        patch("torch_bsf.core.Points.__init__", autospec=True, side_effect=Points.__init__) as construct,
        pytest.warns(ConvergenceWarning),
    ):
        minimize(
            initial,
            lambda y, p: (y[:, 0] - 1).square(),
            n_samples=20,
            seed=0,
            method=PreconditionedSGD(max_iter=10, batch_size=4, gradient_tolerance=0.0),
        )
    # Only minimize's own up-front validation; minibatches are neither revalidated nor copied twice.
    assert check.call_count == 1
    assert construct.call_count <= 2


@pytest.mark.parametrize(
    "coordinates,message",
    [([[0.5, 0.6]], "barycentric"), ([[float("nan"), 1.0]], "finite"), ([[0.5, 0.25, 0.25]], "width")],
)
def test_minimize_still_rejects_invalid_points(coordinates, message):
    space = BezierSpace.simplex(1, degree=2)
    initial = BezierModel(space, torch.zeros(3, 1, dtype=torch.float64))
    with pytest.raises(ValueError, match=message):
        minimize(initial, lambda y, p: y[:, 0], points=Points(torch.tensor(coordinates, dtype=torch.float64)))
