"""Exact and estimator-level checks of the assembled-domain risk theorem.

Independent Fraction and quadrature references also check the public skeleton APIs.
"""

import math
from dataclasses import replace
from fractions import Fraction
from itertools import combinations, pairwise, product
from typing import cast
from unittest.mock import patch

import numpy as np
import pytest
import torch
from hypothesis import example, given, settings
from hypothesis import strategies as st

from tests.sampling import _condition, _exact_solve, _rational_gram, _rational_skeleton_risk
from torch_bsf import BezierModel, BezierSpace, FixedControls, Points, Samples, SimploidalSet, fit
from torch_bsf._kernels.combinatorics import _indices
from torch_bsf.fitting import fit_skeleton_regression
from torch_bsf.sampling import (
    _factor_counted_coefficients,
    _merge_trace_histograms,
    _powered_coefficients,
    _product_trace_classes,
    _repeat_trace_counts,
    _trace_intervals,
    optimal_grouped_skeleton_weights,
    optimal_pooled_skeleton_weights,
    optimal_skeleton_ratio,
    sample_skeleton,
    skeleton_finite_sample_risk,
    skeleton_pooled_product_log_risk_ratio,
    skeleton_product_log_risk_ratio,
    skeleton_risk_coefficients,
)


@pytest.mark.parametrize("loop", [False, True])
def test_finite_risk_matches_integrated_observation_impulses(loop):
    space = _space("loop", 2) if loop else BezierSpace.simplex(1, degree=2)
    edge = max(range(space.n_cells), key=lambda cid: sum(space.cells[cid].dimensions))
    parameters = torch.tensor([[1, 0], [0.85, 0.15], [0.6, 0.4], [0.2, 0.8], [0, 1]], dtype=torch.float64)
    points = Points(parameters, [edge] * len(parameters))
    # One response column per observation gives the fit's exact linear response.
    fitted = fit_skeleton_regression(space, Samples(points, torch.eye(len(points), dtype=torch.float64))).require_success()
    # Three Gauss nodes exactly integrate the squared degree-two responses.
    nodes, weights = np.polynomial.legendre.leggauss(3)
    t = torch.from_numpy((nodes + 1) / 2)
    evaluation = Points(torch.stack((1 - t, t), dim=1), [edge] * len(t))
    expected = (torch.from_numpy(weights / 2) @ fitted.model(evaluation).square().sum(dim=1)).item()
    assert skeleton_finite_sample_risk(space, points) == pytest.approx(expected, rel=1e-12)
    if loop:
        vertex = next(cid for cid, cell in enumerate(space.cells) if not cell.dimensions)
        assert skeleton_finite_sample_risk(space, points, evaluation_weights={edge: 3.0, vertex: 1.0}) == pytest.approx(
            0.75 * expected + 0.25 / 2, rel=1e-12
        )


def test_finite_risk_rejects_rank_deficient_face():
    space = BezierSpace.simplex(1, degree=3)
    points = Points([[1.0, 0.0], [0.5, 0.5], [0.5, 0.5], [0.0, 1.0]])
    with pytest.raises(ValueError, match=r"rank-deficient design .* \(0, 1\)"):
        skeleton_finite_sample_risk(space, points)


def test_finite_risk_rejects_non_point_input():
    space = BezierSpace.simplex(1, degree=2)
    with pytest.raises(TypeError, match="points must be Points"):
        skeleton_finite_sample_risk(space, cast(Points, object()))


def test_finite_risk_reports_numeric_overflow():
    space = BezierSpace.simplex(1, degree=2)
    points = Points(torch.tensor([[1.0, 0.0], [1.0, 1e-160], [0.0, 1.0]], dtype=torch.float64))
    with pytest.raises(ValueError, match="not finite in float64"):
        skeleton_finite_sample_risk(space, points)


def test_finite_risk_reports_gram_factorization_failure(monkeypatch):
    space = BezierSpace.simplex(1, degree=2)
    points = Points([[1.0, 0.0], [0.5, 0.5], [0.0, 1.0]])
    singular_gram = torch.zeros(space.n_controls, space.n_controls, dtype=torch.float64)
    monkeypatch.setattr("torch_bsf.sampling._local_gram", lambda cell: singular_gram)
    with pytest.raises(ValueError, match="a matrix factorization failed"):
        skeleton_finite_sample_risk(space, points)


def _space(kind, degree):
    domain = SimploidalSet()
    if kind == "point":
        domain.add_simplex(0)
    elif kind == "vertices":
        domain.add_vertex()
        domain.add_vertex()
    elif kind == "isolated":
        domain.add_simplex(1)
        domain.add_vertex()
    elif kind in ("segment", "loop", "chain", "disconnected"):
        left = domain.add_simplex(1)
        if kind == "loop":
            domain.identify(left.face(0, 0), left.face(0, 1))
        elif kind in ("chain", "disconnected"):
            right = domain.add_simplex(1)
            if kind == "chain":
                domain.identify(left.face(0, 0), right.face(0, 1))
    elif kind == "mixed":
        triangle, square = domain.add_simplex(2), domain.add_simploid((1, 1))
        domain.identify(triangle.face(0, 0), square.face(0, 0))
        return BezierSpace.on_set(domain, degree={triangle: degree, square: (1, degree)})
    elif kind == "triangles":
        left, right = domain.add_simplex(2), domain.add_simplex(2)
        domain.identify(left.face(0, 0), right.face(0, 1))
    else:
        _surface(domain, kind)
    return BezierSpace.on_set(domain, degree=degree)


def _surface(domain, kind):
    square = domain.add_simploid((1, 1))
    if kind == "sphere":
        for j in range(2):
            edge = square.face(1, j)
            domain.degenerate(edge, edge.face(0, 0), 0, -1)
    else:
        assert kind == "torus"
        domain.identify(square.face(1, 0), square.face(1, 1))
    domain.identify(square.face(0, 0), square.face(0, 1))


def _assembled_grams(space):
    """Scatter exact local moments, summing every occurrence of an identified control."""
    grams, stages = [], []
    for cell_id, cell in enumerate(space.cells):
        alphas = [sum(index, ()) for index in _indices(cell.dimensions, cell.degree)]
        local = _rational_gram(
            cell.dimensions, cell.degree, alphas, tuple(range(cell.width)), range(len(alphas)), range(len(alphas))
        )
        gram = [[Fraction(0)] * space.n_controls for _ in range(space.n_controls)]
        for i, row in enumerate(cell.controls):
            for j, column in enumerate(cell.controls):
                gram[row][column] += local[i][j]
        grams.append(gram)
        proper = tuple(cell.controls[i] for i, alpha in enumerate(alphas) if all(a > 0 for a in alpha))
        if proper:
            stages.append((cell_id, proper))
    stages.sort(key=lambda stage: sum(space.cells[stage[0]].dimensions))
    assert sorted(row for _, proper in stages for row in proper) == list(range(space.n_controls))
    return grams, stages


def _population_system(space, grams, stages):
    """Assemble the theorem's unit block triangular normal equations, then solve once."""
    p = space.n_controls
    system = [[Fraction(0)] * p for _ in range(p)]
    blocks = []
    for cell_id, proper in stages:
        gram = grams[cell_id]
        h = [[gram[i][j] for j in proper] for i in proper]
        normalized = _exact_solve(h, [gram[i] for i in proper])
        for i, row in enumerate(proper):
            system[row] = normalized[i]
        blocks.append(h)
    identity = [[Fraction(i == j) for j in range(p)] for i in range(p)]
    return _exact_solve(system, identity), blocks


def _traces(metric, propagation, stages, blocks):
    p = len(metric)
    result = []
    for (_, proper), h in zip(stages, blocks, strict=True):
        inner = [
            [sum(propagation[r][i] * metric[r][c] * propagation[c][j] for r in range(p) for c in range(p)) for j in proper]
            for i in proper
        ]
        solved = _exact_solve(h, inner)
        result.append(sum(solved[i][i] for i in range(len(proper))))
    return result


def _metric(grams, weights):
    return [
        [sum(w * g[i][j] for w, g in zip(weights, grams, strict=True)) for j in range(len(grams[0]))]
        for i in range(len(grams[0]))
    ]


def _quadrature(cell):
    """Independent Gauss integration after stick breaking, exact for basis products."""
    factors = []
    for dimension, degree in zip(cell.dimensions, cell.degree, strict=True):
        nodes, weights = np.polynomial.legendre.leggauss(degree + dimension + 1)
        nodes, weights = (nodes + 1) / 2, weights / 2
        factor_rows = []
        for indices in product(range(len(nodes)), repeat=dimension):
            remaining, weight, coordinates = 1.0, float(math.factorial(dimension)), []
            for j, i in enumerate(indices):
                coordinates.append(remaining * nodes[i])
                remaining *= 1 - nodes[i]
                weight *= weights[i] * (1 - nodes[i]) ** (dimension - j - 1)
            factor_rows.append((coordinates + [remaining], weight))
        factors.append(factor_rows)
    rows = list(product(*factors))
    parameters = torch.tensor([sum((x[0] for x in row), []) for row in rows], dtype=torch.float64)
    quadrature_weights = torch.tensor([math.prod(x[1] for x in row) for row in rows], dtype=torch.float64)
    return parameters, quadrature_weights


def _integrated_risk(space, covariance, chart_weights):
    """Evaluate covariance directly in each chart, independently of the assembled metric."""
    risk = 0.0
    for cell_id, chart_weight in enumerate(chart_weights):
        if chart_weight:
            parameters, weights = _quadrature(space.cells[cell_id])
            design = space.basis(Points.from_cells(space, [(cell_id, parameters)])).to_dense()
            variances = ((design @ covariance) * design).sum(1)
            risk += float(chart_weight) * (weights @ variances).item()
    return risk


_U = torch.finfo(torch.float64).eps / 2


def _quadrature_error(cell, n_controls):
    # First-order reference-test budget, not an all-degree bound for leggauss. These rules have order <= 6.
    # D^2 budgets low-order node/weight generation; 2*width budgets basis operations; n_q and p budget
    # positive Gram reductions and repeated-control accumulation. Eight covers both evaluation paths
    # and higher-order terms. gamma(k) = k U / (1 - k U) bounds k floating-point operations.
    assert max((d + a + 1 for d, a in zip(cell.degree, cell.dimensions, strict=True)), default=0) <= 6
    n_rows = math.prod((d + a + 1) ** a for d, a in zip(cell.degree, cell.dimensions, strict=True))
    operations = n_rows + sum(cell.degree) ** 2 + 2 * cell.width + n_controls
    return 8 * operations * _U / (1 - operations * _U)


def _propagation_error(space, stages, propagation, blocks):
    # Each local normalization amplifies Gram errors by cond(H); the unit triangular solve by cond(P).
    # Summing over all stages is conservative (same-dimension stages do not recursively amplify).
    # Four covers the two Gram/solve paths, SVD backward error and higher-order terms.
    gram_error = max(_quadrature_error(cell, space.n_controls) for cell in space.cells)
    return 4 * len(stages) * _condition(propagation) * max(_condition(h) for h in blocks) * gram_error


_CASES = [
    ("point", 1),
    ("vertices", 1),
    ("isolated", 2),
    ("segment", 3),
    ("loop", 1),
    ("loop", 3),
    ("chain", 2),
    ("disconnected", 2),
    ("triangles", 3),
    ("mixed", 2),
    ("torus", 2),
    ("sphere", 2),
]


@pytest.mark.parametrize(("kind", "degree"), _CASES)
def test_assembled_risk_matches_sequential_fits_and_independent_integration(kind, degree):
    space = _space(kind, degree)
    grams, stages = _assembled_grams(space)
    propagation, blocks = _population_system(space, grams, stages)
    fitted = torch.zeros(space.n_controls, space.n_controls, dtype=torch.float64)
    # Every stage receives its own columns of deterministic innovations. Fitting through the public
    # constrained solver checks the signs, repeated boundary controls, and sharing between all later cells.
    for cell_id, proper in stages:
        parameters, weights = _quadrature(space.cells[cell_id])
        points = Points.from_cells(space, [(cell_id, parameters)])
        design = space.basis(points).to_dense()
        exact = torch.tensor(grams[cell_id], dtype=torch.float64)
        gram_error = _quadrature_error(space.cells[cell_id], space.n_controls)
        assert torch.allclose(design.T @ (weights[:, None] * design), exact, atol=gram_error, rtol=gram_error)
        values = torch.zeros(len(points), space.n_controls, dtype=torch.float64)
        values[:, list(proper)] = design[:, list(proper)]
        fixed = FixedControls({i: fitted[i] for i in range(space.n_controls) if i not in proper})
        result = fit(space, Samples(points, values, weights=weights), fixed=fixed).require_success()
        fitted[list(proper)] = result.model.coefficients.detach()[list(proper)]
    propagation_error = _propagation_error(space, stages, propagation, blocks)
    exact_propagation = torch.tensor(propagation, dtype=torch.float64)
    absolute_error = propagation_error * torch.linalg.matrix_norm(exact_propagation, ord=2).item()
    assert torch.allclose(fitted, exact_propagation, atol=absolute_error, rtol=propagation_error)
    # Nonuniform evaluation includes lower cells as well as maximal cells. It is independent of
    # the nonuniform sampling shares. Positive chart weights make the global metric definite.
    weights = [Fraction(i + 1, sum(range(1, space.n_cells + 1))) for i in range(space.n_cells)]
    metric = _metric(grams, weights)
    traces = _traces(metric, propagation, stages, blocks)
    assert all(c > 0 for c in traces)
    shares = [Fraction(i + 1, sum(range(1, len(stages) + 1))) for i in range(len(stages))]
    covariance = torch.zeros_like(fitted)
    for (_, proper), h, q in zip(stages, blocks, shares, strict=True):
        e = fitted[:, list(proper)]
        covariance += e @ torch.linalg.solve(torch.tensor(h, dtype=torch.float64), e.T) / float(q)
    observed = _integrated_risk(space, covariance, weights)
    expected = float(sum(c / q for c, q in zip(traces, shares, strict=True)))
    # Write risk as ||G_mu^(1/2) P B^(1/2)||_F^2 with B=blockdiag(H_s^-1/q_s). Perturbing P gives
    # a relative first-order term 2*cond(P)*sqrt(cond(G_mu))*eta_P. Perturbing the H solves contributes
    # cond(H)*eta_Q. Eight covers both evaluation paths, integration, reductions and higher orders.
    gram_error = max(_quadrature_error(cell, space.n_controls) for cell in space.cells)
    weighted_condition = max(1, _condition(propagation) * math.sqrt(_condition(metric)))
    trace_error = 8 * (weighted_condition * propagation_error + max(_condition(h) for h in blocks) * gram_error + gram_error)
    assert observed == pytest.approx(expected, rel=trace_error, abs=0)


@pytest.mark.parametrize(("kind", "degree"), [("chain", 2), ("loop", 2), ("loop", 1)])
def test_assembled_hand_computed_coefficients(kind, degree):
    space = _space(kind, degree)
    grams, stages = _assembled_grams(space)
    propagation, blocks = _population_system(space, grams, stages)
    weights = [Fraction(int(i in space.main_cells), len(space.main_cells)) for i in range(space.n_cells)]
    traces = _traces(_metric(grams, weights), propagation, stages, blocks)
    by_dimension = [
        [c for (cell_id, _), c in zip(stages, traces, strict=True) if sum(space.cells[cell_id].dimensions) == m]
        for m in range(2)
    ]
    coefficients = [len(cs) * sum(cs) for cs in by_dimension]
    if kind == "chain":
        assert sorted(by_dimension[0]) == [Fraction(1, 16), Fraction(1, 16), Fraction(1, 8)]
        assert coefficients == [Fraction(3, 4), Fraction(2)]
    elif degree == 2:
        # Both local endpoints are the same noise source: the cross term changes c_v from 1/4 to 1/6.
        assert coefficients == [Fraction(1, 6), Fraction(1)]
    else:
        # A linear loop has just one global constant control, despite two local endpoint occurrences.
        assert coefficients == [Fraction(1), Fraction(0)]


@pytest.mark.parametrize(
    ("dimensions", "degrees"),
    [((1,), (d,)) for d in range(1, 5)] + [((1, 1), (2, 3)), ((2, 1), (2, 1)), ((2,), (3,))],
)
def test_assembled_formula_reduces_to_the_single_product(dimensions, degrees):
    domain = SimploidalSet()
    cell = domain.add_simploid(dimensions)
    space = BezierSpace.on_set(domain, degree={cell: degrees})
    grams, stages = _assembled_grams(space)
    propagation, blocks = _population_system(space, grams, stages)
    traces = _traces(grams[space.main_cells[0]], propagation, stages, blocks)
    coefficients = []
    for dimension in range(sum(dimensions) + 1):
        cs = [c for (cell_id, _), c in zip(stages, traces, strict=True) if sum(space.cells[cell_id].dimensions) == dimension]
        coefficients.append(len(cs) * sum(cs))
    assert coefficients == _rational_skeleton_risk(dimensions, degrees)


def test_grouped_weights_recover_dimension_and_cell_optima():
    domain = SimploidalSet()
    top = domain.add_simploid((1, 2))
    space = BezierSpace.on_set(domain, degree={top: (2, 3)})
    dimension_plan = optimal_skeleton_ratio(space, allocation="dimension")
    cell_plan = optimal_skeleton_ratio(space, allocation="cell")
    by_dimension: dict[int, list[int]] = {}
    for cid in cell_plan.cell_weights:
        by_dimension.setdefault(sum(space.cells[cid].dimensions), []).append(cid)
    dimension = optimal_grouped_skeleton_weights(space, list(by_dimension.values()))
    individual = optimal_grouped_skeleton_weights(space, [[cid] for cid in dimension])
    assert dimension == pytest.approx(dimension_plan.cell_weights)
    assert individual == pytest.approx(cell_plan.cell_weights)
    assert sample_skeleton(space, 300, cell_weights=dimension, seed=0).parameters.shape[0] == 300


def test_grouped_weights_validate_partition_and_zero_risk():
    domain = SimploidalSet()
    top = domain.add_simplex(1)
    left, right = top.face(0, 0), top.face(0, 1)
    space = BezierSpace.on_set(domain, degree=2)
    with pytest.raises(ValueError, match="nonempty"):
        optimal_grouped_skeleton_weights(space, [[], [top, left, right]])
    with pytest.raises(ValueError, match="only once"):
        optimal_grouped_skeleton_weights(space, [[left, space.cell_id(left)], [top, right]])
    with pytest.raises(ValueError, match="cover every cell"):
        optimal_grouped_skeleton_weights(space, [[left, right]])
    linear = BezierSpace.on_set(domain, degree=1)
    with pytest.raises(ValueError, match="only cells with proper controls"):
        optimal_grouped_skeleton_weights(linear, [[top, left, right]])
    with pytest.raises(ValueError, match="only an infimum"):
        optimal_grouped_skeleton_weights(space, [[left], [top, right]], evaluation_weights={left: 1})
    weights = optimal_grouped_skeleton_weights(space, [[top, left, right]], evaluation_weights={left: 1})
    assert list(weights.values()) == pytest.approx([1 / 3] * 3)


def test_product_log_risk_ratio_matches_dimension_and_shape_optima():
    segment = BezierSpace.simplex(1, degree=2)
    triangle = BezierSpace.simplex(2, degree=3)
    product_space = BezierSpace.simploid((1, 2), degree=(2, 3))
    coefficients = skeleton_risk_coefficients(product_space)
    expected = sum(math.sqrt(c) for c in coefficients) ** 2 / product_space.n_controls
    assert math.exp(skeleton_product_log_risk_ratio((segment, triangle))) == pytest.approx(expected)

    # Separate coordinates distinguish the face dimension of each factor.
    labels = (((0, 0), (-1, 0)), ((0, 0), (0, 1), (0, 2)))
    shape_risk = (
        math.prod(sum(math.sqrt(c) for c in skeleton_risk_coefficients(factor)) for factor in (segment, triangle)) ** 2
        / product_space.n_controls
    )
    assert math.exp(skeleton_product_log_risk_ratio((segment, triangle), labels=labels)) == pytest.approx(shape_risk)


def test_product_log_risk_ratio_handles_many_factors():
    segment = BezierSpace.simplex(1, degree=2)
    repeats = 1600
    # The all-at-once benchmark exceeds float64, and the smallest terms in
    # the log-domain reduction can underflow after rescaling.
    expected = repeats * math.log((1.5 + math.sqrt(2)) / 3)
    with np.errstate(under="raise"):
        assert skeleton_product_log_risk_ratio((segment,) * repeats) == pytest.approx(expected, rel=1e-10)
    assert skeleton_product_log_risk_ratio(()) == 0.0


def test_product_log_risk_ratio_rejects_invalid_factors_and_labels():
    segment = BezierSpace.simplex(1, degree=2)
    product_space = BezierSpace.simploid((1, 1), degree=2)
    with pytest.raises(ValueError, match="standalone"):
        skeleton_product_log_risk_ratio((product_space,))
    unused_control = replace(segment, n_controls=4)
    repeated_control = replace(segment, cells=(replace(segment.cells[0], controls=(0, 0, 2)),))
    for invalid in (unused_control, repeated_control):
        with pytest.raises(ValueError, match="every control exactly once"):
            skeleton_product_log_risk_ratio((segment, invalid))
    with pytest.raises(ValueError, match="one vector per active dimension"):
        skeleton_product_log_risk_ratio((segment,), labels=(((0,),),))
    with pytest.raises(ValueError, match="integers"):
        skeleton_product_log_risk_ratio((segment,), labels=(((0,), (True,)),))
    with pytest.raises(ValueError, match="same length"):
        skeleton_product_log_risk_ratio((segment,), labels=(((0,), (1, 0)),))


def test_product_log_risk_ratio_stays_near_zero_when_the_exact_risks_tie():
    # Pool all faces within each factor. The three risk ratios are 5/4, 8/5, and 1/2.
    quadratic = BezierSpace.simplex(1, degree=2)
    cubic = BezierSpace.simplex(1, degree=3)
    triangle = BezierSpace.simplex(2, degree=1)
    pairs = [(quadratic, ((), ())), (cubic, ((), ())), (triangle, ((),))]
    for order in (pairs * 800, [pair for pair in pairs for _ in range(800)]):
        factors = [factor for factor, _ in order]
        labels = [label for _, label in order]
        assert skeleton_product_log_risk_ratio(factors, labels=labels) == pytest.approx(0, abs=1e-8)


def test_pooled_product_risk_matches_weights_on_an_addressable_product():
    factors = (BezierSpace.simplex(1, degree=2), BezierSpace.simplex(2, degree=3))
    domain = SimploidalSet()
    cell = domain.add_simploid((1, 2))
    space = BezierSpace.on_set(domain, degree={cell: (2, 3)})
    traces = skeleton_risk_coefficients(space, allocation="cell")
    for limit in (1, 2, 4, 6, 100):
        weights = optimal_pooled_skeleton_weights(space, limit)
        expected = math.log(math.fsum(traces[cid] / weight for cid, weight in weights.items()) / space.n_controls)
        assert skeleton_pooled_product_log_risk_ratio(factors, limit) == pytest.approx(expected, abs=1e-13)


@given(segments=st.integers(1, 4), triangles=st.integers(1, 4), limit=st.integers(1, 6))
def test_pooled_product_on_shared_trace_levels_matches_enumerated_faces(segments, triangles, limit):
    segment = BezierSpace.simplex(1, degree=2)
    triangle = BezierSpace.simplex(2, degree=2)
    factors = (segment,) * segments + (triangle,) * triangles
    counts = [0] * (len(factors) + 1)
    for dimensions in product((0, 1), repeat=len(factors)):
        counts[sum(dimensions)] += math.prod(2 - m for m in dimensions[:segments]) * 3**triangles
    trace_sums = [count * 8**m for m, count in enumerate(counts)]
    groups = min(limit, len(counts))
    sums = []
    for splits in combinations(range(1, len(counts)), groups - 1):
        roots = [math.sqrt(sum(counts[a:b]) * sum(trace_sums[a:b])) for a, b in pairwise((0, *splits, len(counts)))]
        sums.append(math.fsum(roots))
    # Minimum traces are 1/8 and 1/24, and full control counts are 3 and 6.
    expected = 2 * math.log(min(sums)) - segments * math.log(24) - triangles * math.log(144)
    assert skeleton_pooled_product_log_risk_ratio(factors, limit) == pytest.approx(expected, abs=1e-12)
    unrestricted = math.fsum(n * math.sqrt(8**i) for i, n in enumerate(counts))
    excess = skeleton_pooled_product_log_risk_ratio(factors, limit, reference="unrestricted")
    assert excess == pytest.approx(2 * math.log(min(sums) / unrestricted), abs=1e-12)


def test_pooled_product_combines_shared_trace_levels_alongside_other_factors(monkeypatch):
    repeats = 32
    shapes = ((1, 2), (2, 2)) * repeats + ((2, 3),)
    factors = tuple(BezierSpace.simplex(dim, degree=degree) for dim, degree in shapes)

    def cubic_only(profile, count, limit):
        assert len(profile) == 3
        return _repeat_trace_counts(profile, count, limit)

    monkeypatch.setattr("torch_bsf.sampling._repeat_trace_counts", cubic_only)
    classes, _, _ = _product_trace_classes(factors, shapes, 2)
    assert classes is not None
    assert len(classes) == 3 * (2 * repeats + 1)
    assert sum(count for count, _ in classes) == 18**repeats * 7
    assert classes[0][0] == 6**repeats * 3
    assert classes[-1][0] == 3**repeats


def test_pooled_product_uses_exact_support_bound_for_shared_levels(monkeypatch):
    segment = BezierSpace.simplex(1, degree=2)
    triangle = BezierSpace.simplex(2, degree=2)
    repeats = 6000
    factors = (segment, triangle) * repeats
    expected = repeats * (skeleton_product_log_risk_ratio((segment,)) + skeleton_product_log_risk_ratio((triangle,)))
    evaluated = []

    def record(factor, shape):
        evaluated.append(shape)
        return _factor_counted_coefficients(factor, shape)

    monkeypatch.setattr("torch_bsf.sampling._factor_counted_coefficients", record)
    monkeypatch.setattr(
        "torch_bsf.sampling._combine_trace_profiles",
        lambda *_: pytest.fail("a budget covering all shared trace levels should skip the table"),
    )
    assert skeleton_pooled_product_log_risk_ratio(factors, 2 * repeats + 1) == pytest.approx(expected, abs=1e-10)
    assert evaluated == [(1, 2), (2, 2)]


@settings(max_examples=24, deadline=None)
@given(dimension=st.integers(2, 5), degree=st.integers(3, 4), repeats=st.integers(4, 20))
@example(dimension=2, degree=3, repeats=32)
@example(dimension=5, degree=4, repeats=24)
def test_repeated_dimension_risk_matches_explicit_label_convolution(dimension, degree, repeats):
    factors = (BezierSpace.simplex(dimension, degree=degree),) * repeats
    labels = (tuple((m,) for m in range(min(dimension + 1, degree))),) * repeats
    expected = skeleton_product_log_risk_ratio(factors, labels=labels)
    with patch("torch_bsf.sampling._powered_coefficients", wraps=_powered_coefficients) as powers:
        grouped = skeleton_product_log_risk_ratio(factors)
    assert grouped == pytest.approx(expected, abs=1e-12)
    assert powers.call_count == 2


@pytest.mark.parametrize("coefficient", [0.0, -1.0, math.inf, math.nan])
def test_repeated_dimension_risk_rejects_invalid_factor_coefficients(coefficient, monkeypatch):
    segment = BezierSpace.simplex(1, degree=2)
    monkeypatch.setattr("torch_bsf.sampling._factor_counted_coefficients", lambda *_: [(2, coefficient), (1, 1.0)])
    with pytest.raises(ValueError, match="factor risk coefficients must be finite and positive"):
        skeleton_product_log_risk_ratio((segment,) * 4)


def test_pooled_product_uses_factor_totals_for_one_group(monkeypatch):
    monkeypatch.setattr(
        "torch_bsf.sampling.skeleton_product_log_risk_ratio",
        lambda *_args, **_kwargs: pytest.fail("a single group should use factor totals"),
    )
    segment = BezierSpace.simplex(1, degree=1)
    repeats = 4096
    expected = repeats * math.log(2 / 3)
    assert skeleton_pooled_product_log_risk_ratio((segment,) * repeats, 1) == pytest.approx(expected, abs=1e-11)


def test_pooled_product_keeps_constant_factors_out_of_the_trace_table(monkeypatch):
    tri = BezierSpace.simplex(2, degree=3)
    segment = BezierSpace.simplex(1, degree=1)
    observed: list[list[tuple[int, float | Fraction]]] = []

    def record(classes, groups):
        observed.append(list(classes))
        return _trace_intervals(classes, groups)

    monkeypatch.setattr("torch_bsf.sampling._trace_intervals", record)
    base = skeleton_pooled_product_log_risk_ratio((tri,) * 4, 3)
    factors = (tri,) * 4 + (segment,) * 256
    grouped = skeleton_pooled_product_log_risk_ratio(factors, 3)
    assert len(observed) == 2 and observed[0] == observed[1]
    assert grouped == pytest.approx(base + 256 * math.log(2 / 3), abs=1e-12)


def test_repeated_trace_histograms_count_collisions():
    profile = {Fraction(1, 4): 1, Fraction(1, 2): 2, Fraction(1): 3}
    expected: dict[Fraction, int] = {}
    for shape in product(profile.items(), repeat=3):
        trace = math.prod((value for value, _ in shape), start=Fraction(1))
        count = math.prod(n for _, n in shape)
        expected[trace] = expected.get(trace, 0) + count
    assert _repeat_trace_counts(profile, 3, 7) == expected


def test_repeated_trace_histograms_check_realized_support():
    profile = {Fraction(1): 1, Fraction(2): 1, Fraction(3): 1}
    with pytest.raises(ValueError, match="Exact product trace table exceeds the memory limit"):
        _repeat_trace_counts(profile, 4, 9)


def test_pooled_product_risk_extracts_common_scale(monkeypatch):
    factors = (BezierSpace.simplex(1, degree=2),) * 8
    profiles = [(2, 1.0), (1, 2.0)]
    monkeypatch.setattr("torch_bsf.sampling._factor_counted_coefficients", lambda *_: profiles)
    observed = []

    def record(classes, groups):
        observed.append(list(classes))
        return _trace_intervals(classes, groups)

    monkeypatch.setattr("torch_bsf.sampling._trace_intervals", record)
    base = skeleton_pooled_product_log_risk_ratio(factors, 3)
    profiles[:] = [(count, 3 * c) for count, c in profiles]
    scaled = skeleton_pooled_product_log_risk_ratio(factors, 3)
    assert len(observed) == 2 and observed[0] == observed[1]
    assert scaled == pytest.approx(base + len(factors) * math.log(3), abs=1e-12)


def test_pooled_product_rejects_intractable_intermediate_table():
    triangle = BezierSpace.simplex(2, degree=3)
    factors = (triangle,) * 4096
    with pytest.raises(ValueError, match="Exact product trace table exceeds the memory limit"):
        skeleton_pooled_product_log_risk_ratio(factors, 2)
    assert math.isfinite(skeleton_pooled_product_log_risk_ratio(factors, 1))
    assert math.isfinite(skeleton_pooled_product_log_risk_ratio(factors, math.comb(len(factors) + 2, 2)))


def test_pooled_product_reserves_memory_for_live_histograms(monkeypatch):
    factors = (BezierSpace.simplex(1, degree=2), BezierSpace.simplex(2, degree=3))
    expected = skeleton_pooled_product_log_risk_ratio(factors, 2)
    monkeypatch.setattr("torch_bsf.sampling._PRODUCT_TRACE_TABLE_BYTES", 1200)
    with pytest.raises(ValueError, match="Exact product trace table exceeds the memory limit"):
        skeleton_pooled_product_log_risk_ratio(factors, 2)
    monkeypatch.setattr("torch_bsf.sampling._PRODUCT_TRACE_TABLE_BYTES", 8000)
    assert skeleton_pooled_product_log_risk_ratio(factors, 2) == expected


def test_pooled_product_builds_the_same_intermediate_tables_after_reordering(monkeypatch):
    shapes = ((1, 2),) * 5 + ((1, 3),) * 3 + ((5, 2),) * 2
    factors = tuple(BezierSpace.simplex(dim, degree=degree) for dim, degree in shapes)
    sizes = []

    def record(left, right, limit):
        sizes.append((len(left), len(right)))
        return _merge_trace_histograms(left, right, limit)

    monkeypatch.setattr("torch_bsf.sampling._merge_trace_histograms", record)
    forward = _product_trace_classes(factors, shapes, 2)
    forward_sizes = list(sizes)
    sizes.clear()
    backward = _product_trace_classes(factors[::-1], shapes[::-1], 2)
    assert forward[0] is not None and forward == backward
    assert len(forward_sizes) == 2 and forward_sizes == sizes


def test_pooled_product_reserves_memory_for_partition_prefixes(monkeypatch):
    segment = BezierSpace.simplex(1, degree=2)
    factors = (segment,) * 9000
    monkeypatch.setattr("torch_bsf.sampling._PRODUCT_PARTITION_WORK", 2**60)
    with pytest.raises(ValueError, match="Exact product partition tables exceed the memory limit"):
        skeleton_pooled_product_log_risk_ratio(factors, 9000)


def test_pooled_product_reserves_memory_for_sorting_trace_classes(monkeypatch):
    segment = BezierSpace.simplex(1, degree=2)
    monkeypatch.setattr("torch_bsf.sampling._PRODUCT_TRACE_TABLE_BYTES", 3500)
    with pytest.raises(ValueError, match="Sorted product trace list exceeds the memory limit"):
        skeleton_pooled_product_log_risk_ratio((segment,) * 16, 2)


def test_pooled_product_reserves_memory_for_recovered_intervals(monkeypatch):
    segment = BezierSpace.simplex(1, degree=2)
    monkeypatch.setattr("torch_bsf.sampling._PRODUCT_TRACE_TABLE_BYTES", 8400)
    with pytest.raises(ValueError, match="Exact product partition tables exceed the memory limit"):
        skeleton_pooled_product_log_risk_ratio((segment,) * 16, 16)


@pytest.mark.parametrize(("repeats", "groups"), [(8000, 4000), (6500, 6496)])
def test_pooled_product_rejects_excessive_interval_work(repeats, groups):
    segment = BezierSpace.simplex(1, degree=2)
    factors = (segment,) * repeats
    with pytest.raises(ValueError, match="Exact product partition exceeds the work limit"):
        skeleton_pooled_product_log_risk_ratio(factors, groups)
    assert math.isfinite(skeleton_pooled_product_log_risk_ratio(factors, repeats + 1))


def test_pooled_product_rejects_underflowed_face_trace(monkeypatch):
    segment = BezierSpace.simplex(1, degree=2)
    monkeypatch.setattr("torch_bsf.sampling._factor_counted_coefficients", lambda *_: [(2, math.ulp(0.0)), (1, 1.0)])
    with pytest.raises(ValueError, match="factor face traces must be positive and finite"):
        skeleton_pooled_product_log_risk_ratio((segment,) * 2, 2)


def test_pooled_product_risk_recovers_twenty_four_group_example(monkeypatch):
    triangle = BezierSpace.simplex(2, degree=3)
    factors = (triangle,) * 32
    grouped = skeleton_pooled_product_log_risk_ratio(factors, 24)
    monkeypatch.setattr(
        "torch_bsf.sampling._product_trace_classes",
        lambda *_: pytest.fail("the shape-optimal budget should skip the trace table"),
    )
    shape = skeleton_pooled_product_log_risk_ratio(factors, math.comb(34, 2))
    assert 0.0483 < math.expm1(grouped - shape) < 0.0484
    assert skeleton_pooled_product_log_risk_ratio((), 1) == 0.0
    with pytest.raises(ValueError, match="n_groups"):
        skeleton_pooled_product_log_risk_ratio((triangle,), 0)


def test_pooled_product_preserves_tiny_losses_from_the_unrestricted_optimum():
    triangle = BezierSpace.simplex(2, degree=3)
    factors = (triangle,) * 32
    for groups, lower, upper in [(559, 2.60556e-29, 2.60557e-29), (560, 5.0484e-30, 5.0485e-30)]:
        excess = skeleton_pooled_product_log_risk_ratio(factors, groups, reference="unrestricted")
        assert lower < math.expm1(excess) < upper
    assert skeleton_pooled_product_log_risk_ratio(factors, 561, reference="unrestricted") == 0.0
    assert skeleton_pooled_product_log_risk_ratio((), 1, reference="unrestricted") == 0.0
    with pytest.raises(ValueError, match="reference"):
        skeleton_pooled_product_log_risk_ratio(factors, 24, reference="shape")  # type: ignore[arg-type]


def test_single_group_excess_uses_the_exact_difference_of_nearby_traces(monkeypatch):
    segment = BezierSpace.simplex(1, degree=2)
    edge = Fraction(math.nextafter(1.0, math.inf))
    monkeypatch.setattr("torch_bsf.sampling._exact_factor_trace_profile", lambda *_: {Fraction(1): 1, edge: 1})
    excess = skeleton_pooled_product_log_risk_ratio((segment,) * 1000, 1, reference="unrestricted")
    assert excess == pytest.approx(1000 * 2.0**-108, rel=1e-12, abs=0.0)


def test_unrestricted_product_comparison_coalesces_exact_rational_ties():
    segment = BezierSpace.simplex(1, degree=2)
    cubic = BezierSpace.simplex(4, degree=3)
    linear = BezierSpace.simplex(2, degree=1)
    # The products (1/8)(1/15) and (1)(1/120) share one exact trace.
    factors = (segment, cubic)
    assert skeleton_pooled_product_log_risk_ratio(factors, 5, reference="unrestricted") == 0.0
    loss = skeleton_pooled_product_log_risk_ratio(factors, 4, reference="unrestricted")
    assert loss > 0
    assert skeleton_pooled_product_log_risk_ratio((*factors, linear), 4, reference="unrestricted") == loss


def test_unrestricted_reference_avoids_the_float64_gram_calculation(monkeypatch):
    long_curve = BezierSpace.simplex(1, degree=15)
    wide_simplex = BezierSpace.simplex(21, degree=4)
    monkeypatch.setattr(
        "torch_bsf.sampling._factor_counted_coefficients", lambda *_: pytest.fail("unexpected Gram calculation")
    )
    assert skeleton_pooled_product_log_risk_ratio((long_curve,), 1, reference="unrestricted") > 0.0
    assert skeleton_pooled_product_log_risk_ratio((wide_simplex,), 2, reference="unrestricted") > 0.0
    assert skeleton_pooled_product_log_risk_ratio((wide_simplex,), 4, reference="unrestricted") == 0.0


def test_unrestricted_reference_caps_rational_kernel_work(monkeypatch):
    triangle = BezierSpace.simplex(2, degree=3)
    monkeypatch.setattr("torch_bsf.sampling._PRODUCT_PARTITION_WORK", 1)
    with pytest.raises(ValueError, match="Exact factor trace calculation exceeds the work limit"):
        skeleton_pooled_product_log_risk_ratio((triangle,), 1, reference="unrestricted")


def test_pooled_product_retains_a_representable_subnormal_log_excess():
    segment = BezierSpace.simplex(1, degree=2)
    excess = skeleton_pooled_product_log_risk_ratio((segment,) * 845, 845, reference="unrestricted")
    # The exact log excess is between 4e-324 and 4.5e-324.
    assert excess == math.ulp(0.0)


def test_constant_trace_factors_add_no_single_group_excess():
    linear = BezierSpace.simplex(2, degree=1)
    segment = BezierSpace.simplex(1, degree=2)
    assert skeleton_pooled_product_log_risk_ratio((linear,) * 8, 1, reference="unrestricted") == 0.0
    base = skeleton_pooled_product_log_risk_ratio((segment,), 1, reference="unrestricted")
    assert skeleton_pooled_product_log_risk_ratio((linear, segment, linear), 1, reference="unrestricted") == base


def test_pooled_weights_match_exhaustive_two_group_partitions():
    domain = SimploidalSet()
    _ = domain.add_simplex(2)
    space = BezierSpace.on_set(domain, degree=3)
    traces = skeleton_risk_coefficients(space, allocation="cell")
    ids = list(traces)
    values = []
    for assignment in product((False, True), repeat=len(ids) - 1):
        sides: tuple[list[int], list[int]] = ([ids[0]], [])
        for cid, side in zip(ids[1:], assignment, strict=True):
            sides[side].append(cid)
        if sides[1]:
            root = sum(math.sqrt(len(group) * sum(traces[cid] for cid in group)) for group in sides)
            values.append(root**2)

    weights = optimal_pooled_skeleton_weights(space, 2)
    assert len(set(weights.values())) <= 2
    assert sum(traces[cid] / weight for cid, weight in weights.items()) == pytest.approx(min(values))
    assert sample_skeleton(space, 120, cell_weights=weights, seed=0).parameters.shape[0] == 120
    assert optimal_pooled_skeleton_weights(space, 1) == pytest.approx(dict.fromkeys(ids, 1 / len(ids)))
    assert optimal_pooled_skeleton_weights(space, len(ids) + 1) == pytest.approx(
        optimal_skeleton_ratio(space, allocation="cell").cell_weights
    )
    assert optimal_pooled_skeleton_weights(space, len(ids) - 1) == pytest.approx(
        optimal_skeleton_ratio(space, allocation="cell").cell_weights
    )


def test_pooled_weights_require_positive_traces_and_group_limit():
    space = _space("segment", 2)
    with pytest.raises(ValueError, match="n_groups"):
        optimal_pooled_skeleton_weights(space, 0)
    vertex = next(cid for cid, cell in enumerate(space.cells) if not cell.dimensions)
    with pytest.raises(ValueError, match="positive risk"):
        optimal_pooled_skeleton_weights(space, 2, evaluation_weights={vertex: 1})


def test_pooled_weights_share_one_group_for_identical_traces():
    domain = SimploidalSet()
    for _ in range(64):
        domain.add_vertex()
    space = BezierSpace.on_set(domain, degree=1)
    weights = optimal_pooled_skeleton_weights(space, 32)
    assert weights == pytest.approx(dict.fromkeys(range(space.n_cells), 1 / 64))


def test_pooled_weights_resolve_small_cost_differences_with_a_dominant_trace():
    domain = SimploidalSet()
    vertices = [domain.add_vertex() for _ in range(4)]
    space = BezierSpace.on_set(domain, degree=1)
    evaluation = dict(zip(vertices, (1e-100, 2e-100, 1e-40, 1.0), strict=True))
    expected = optimal_grouped_skeleton_weights(
        space, [vertices[:2], vertices[2:3], vertices[3:]], evaluation_weights=evaluation
    )
    weights = optimal_pooled_skeleton_weights(space, 3, evaluation_weights=evaluation)
    assert weights == pytest.approx(expected, rel=1e-13, abs=0.0)


def test_first_trace_reduction_prefers_the_rightmost_tied_pair():
    classes = [(1, 1.0), (1, 49.0), (1, 289.0)]
    # Both pair costs exceed the sum of their singleton costs by exactly two.
    assert _trace_intervals(classes, 2) == [(0, 1), (1, 3)]


@given(
    classes=st.lists(
        st.tuples(
            st.integers(1, 6),
            st.one_of(
                st.integers(-250, 250).map(lambda power: 10.0**power),
                st.sampled_from([math.nextafter(1.0, 0.0), 1.0, math.nextafter(1.0, math.inf)]),
            ),
        ),
        min_size=2,
        max_size=8,
        unique_by=lambda pair: pair[1],
    ),
    data=st.data(),
)
def test_trace_partition_matches_unpruned_search(classes, data):
    ordered = sorted(classes, key=lambda pair: pair[1])
    size = len(ordered)
    groups = data.draw(st.integers(1, size))

    def root_cost(left, right):
        interval = ordered[left:right]
        return math.sqrt(sum(count for count, _ in interval)) * math.sqrt(
            math.fsum(count * trace for count, trace in interval)
        )

    intervals = _trace_intervals(ordered, groups)
    assert intervals[0][0] == 0 and intervals[-1][1] == size
    assert len(intervals) == groups
    assert all(right == following for (_, right), (following, _) in pairwise(intervals))
    actual = math.fsum(root_cost(left, right) for left, right in intervals)
    expected = min(
        math.fsum(root_cost(left, right) for left, right in zip((0, *cuts), (*cuts, size), strict=True))
        for cuts in combinations(range(1, size), groups - 1)
    )
    assert actual == pytest.approx(expected, rel=1e-13, abs=0.0)


def test_zero_evaluation_weight_leaves_active_controls_with_zero_trace():
    # Only the left endpoint is evaluated. Errors on the other vertex and the interior have zero
    # trace, but they still need data if the estimator is to fit every global control.
    space = _space("segment", 2)
    grams, stages = _assembled_grams(space)
    propagation, blocks = _population_system(space, grams, stages)
    vertex = next(i for i, cell in enumerate(space.cells) if not cell.dimensions)
    traces = _traces(grams[vertex], propagation, stages, blocks)
    assert sorted(traces) == [Fraction(0), Fraction(0), Fraction(1)]


@pytest.mark.parametrize(("kind", "degree"), _CASES)
def test_cell_and_dimension_optimal_allocations(kind, degree):
    space = _space(kind, degree)
    grams, stages = _assembled_grams(space)
    propagation, blocks = _population_system(space, grams, stages)
    traces = _traces(grams[space.main_cells[0]], propagation, stages, blocks)
    # With zero traces, the formula gives an infimum over strictly positive allocations.
    positive = [float(c) for c in traces if c]
    root_sum = sum(math.sqrt(c) for c in positive)
    optimum = sum(c / (math.sqrt(c) / root_sum) for c in positive)
    groups = []
    for dimension in range(max(sum(cell.dimensions) for cell in space.cells) + 1):
        cs = [c for (cell_id, _), c in zip(stages, traces, strict=True) if sum(space.cells[cell_id].dimensions) == dimension]
        if cs:
            groups.append(cs)
    grouped = [len(cs) * sum(cs) for cs in groups]
    fractions = [Fraction(i + 1, sum(range(1, len(groups) + 1))) for i in range(len(groups))]
    # Evaluate the original cell objective under equal shares within groups, independently of a_g.
    cell_risk = sum(c / (rho / len(cs)) for cs, rho in zip(groups, fractions, strict=True) for c in cs)
    group_risk = sum(a / rho for a, rho in zip(grouped, fractions, strict=True))
    assert cell_risk == group_risk
    group_root_sum = sum(math.sqrt(a) for a in grouped)
    optimal_fractions = [math.sqrt(a) / group_root_sum for a in grouped]
    cell_risk_at_group_optimum = sum(
        float(c) / (rho / len(cs)) for cs, rho in zip(groups, optimal_fractions, strict=True) for c in cs if c
    )
    grouped_optimum = sum(math.sqrt(a) for a in grouped) ** 2
    # Positive conversions/square roots/divisions/sums: fewer than eight operations per stage/group
    # in either path. Sixteen covers both paths and higher-order roundings; no cancellation occurs.
    rounding = 16 * (len(stages) + len(groups) + 2) * _U
    assert optimum == pytest.approx(root_sum**2, rel=rounding, abs=0)
    assert cell_risk_at_group_optimum == pytest.approx(grouped_optimum, rel=rounding, abs=0)
    assert optimum <= grouped_optimum * (1 + rounding)


@pytest.mark.parametrize(("kind", "degree"), _CASES)
def test_global_all_at_once_risk_with_matching_and_different_evaluation_weights(kind, degree):
    space = _space(kind, degree)
    grams, _ = _assembled_grams(space)
    chart_weights = [Fraction(int(i in space.main_cells), len(space.main_cells)) for i in range(space.n_cells)]
    design_metric = _metric(grams, chart_weights)
    parameters, weights = [], []
    for cell_id in space.main_cells:
        t, w = _quadrature(space.cells[cell_id])
        parameters.append((cell_id, t))
        weights.append(w * float(chart_weights[cell_id]))
    points = Points.from_cells(space, parameters)
    row_weights = torch.cat(weights)
    # Under these deterministic quadrature weights, responses with covariance diag(1 / weights)
    # reproduce the population OLS covariance. Identity innovations extract the whole influence map.
    innovations = torch.diag(row_weights.rsqrt())
    result = fit(space, Samples(points, innovations, weights=row_weights)).require_success()
    influence = result.model.coefficients.detach()
    covariance = influence @ influence.T
    observed = _integrated_risk(space, covariance, chart_weights)
    # Gram perturbation/weighted-SVD errors are amplified by cond(G_nu); using the Gram condition
    # rather than its square root is conservative for the design solve. Two influence factors,
    # integration and trace reduction fit within a factor of eight, including higher-order terms.
    gram_error = max(_quadrature_error(cell, space.n_controls) for cell in space.cells)
    trace_error = 8 * _condition(design_metric) * gram_error
    assert observed == pytest.approx(space.n_controls, rel=trace_error, abs=0)
    evaluation_weights = [Fraction(i + 1, sum(range(1, space.n_cells + 1))) for i in range(space.n_cells)]
    evaluation_metric = _metric(grams, evaluation_weights)
    solved = _exact_solve(design_metric, evaluation_metric)
    expected = float(sum(solved[i][i] for i in range(space.n_controls)))
    observed = _integrated_risk(space, covariance, evaluation_weights)
    # Different evaluation weights additionally amplify norm-to-relative-risk error by cond(G_mu).
    assert observed == pytest.approx(expected, rel=trace_error * _condition(evaluation_metric), abs=0)


def _fit_error(result, scale):
    # Backward-stable local SVD solves and basis/reduction rounding, propagated through
    # at most dimension+1 levels; use measured design conditioning as in tests/fitting.py.
    kappa = max(face.diagnostics.data.condition_number for face in result.faces.values())
    size = max(face.diagnostics.n_samples for face in result.faces.values()) + result.model.space.n_controls
    levels = max(sum(c.dimensions) for c in result.model.space.cells) + 1
    return 8 * size * _U * kappa * (1 + kappa) ** levels * max(1.0, scale)


@pytest.mark.parametrize(("kind", "degree"), _CASES)
@pytest.mark.parametrize("nonuniform", [False, True])
def test_public_risk_matches_exact_propagation_and_chart_integrals(kind, degree, nonuniform):
    from torch_bsf.sampling import _assembled_risk_system

    space = _space(kind, degree)
    grams, stages = _assembled_grams(space)
    propagation, blocks = _population_system(space, grams, stages)
    weights = (
        [Fraction(i + 1, sum(range(1, space.n_cells + 1))) for i in range(space.n_cells)]
        if nonuniform
        else [Fraction(int(i in space.main_cells), len(space.main_cells)) for i in range(space.n_cells)]
    )
    evaluation = {i: float(w) for i, w in enumerate(weights)} if nonuniform else None
    expected = _traces(_metric(grams, weights), propagation, stages, blocks)
    actual = skeleton_risk_coefficients(space, evaluation_weights=evaluation, allocation="cell")
    tolerance = 8 * _propagation_error(space, stages, propagation, blocks)
    assert list(actual) == [cid for cid, _ in stages]
    assert list(actual.values()) == pytest.approx([float(c) for c in expected], rel=tolerance, abs=0)
    owners = {control: cid for cid, proper in stages for control in proper}
    observed_stages, _, observed_p, _, bound = _assembled_risk_system(space, dict(stages), owners, list(range(space.n_cells)))
    assert observed_stages == stages and 0 < bound <= 1e-6
    assert torch.allclose(observed_p, torch.tensor(propagation, dtype=torch.float64), rtol=tolerance, atol=tolerance)
    coefficients = skeleton_risk_coefficients(space, evaluation_weights=evaluation)
    grouped = []
    for m in range(max(sum(c.dimensions) for c in space.cells) + 1):
        cs = [c for (cid, _), c in zip(stages, expected, strict=True) if sum(space.cells[cid].dimensions) == m]
        grouped.append(float(len(cs) * sum(cs)))
    assert coefficients == pytest.approx(grouped, rel=tolerance, abs=0)
    parameters, innovations, row_weights = [], [], []
    for cid, proper in stages:
        t, w = _quadrature(space.cells[cid])
        chart = Points.from_cells(space, [(cid, t)])
        design = space.basis(chart).to_dense()
        response = torch.zeros(len(chart), space.n_controls, dtype=torch.float64)
        response[:, list(proper)] = design[:, list(proper)]
        parameters.append((cid, t))
        innovations.append(response)
        row_weights.append(w)
    observations = Samples(Points.from_cells(space, parameters), torch.cat(innovations), weights=torch.cat(row_weights))
    public = fit_skeleton_regression(space, observations).require_success()
    assert torch.allclose(public.model.coefficients, observed_p, rtol=tolerance, atol=tolerance)
    # Independently vary the sampling shares; integrate the covariance in charts without using G_mu.
    covariance = torch.zeros(space.n_controls, space.n_controls, dtype=torch.float64)
    shares = [Fraction(i + 1, sum(range(1, len(stages) + 1))) for i in range(len(stages))]
    for (_, proper), h, q in zip(stages, blocks, shares, strict=True):
        e = observed_p[:, list(proper)]
        covariance += e @ torch.linalg.solve(torch.tensor(h, dtype=torch.float64), e.T) / float(q)
    assert _integrated_risk(space, covariance, weights) == pytest.approx(
        sum(c / float(q) for c, q in zip(actual.values(), shares, strict=True)), rel=tolerance, abs=0
    )
    # Both optimizers must minimize the original cell objective under their respective constraints.
    cell_q = optimal_skeleton_ratio(space, evaluation_weights=evaluation, allocation="cell").cell_weights
    dim_q = optimal_skeleton_ratio(space, evaluation_weights=evaluation, allocation="dimension").ratio
    assert sum(cell_q.values()) == pytest.approx(1) and sum(dim_q) == pytest.approx(1)
    cell_risk = sum(float(c) / cell_q[cid] for (cid, _), c in zip(stages, expected, strict=True))
    assert cell_risk == pytest.approx(sum(math.sqrt(float(c)) for c in expected) ** 2, rel=tolerance, abs=0)
    group_risk = 0.0
    for m, rho in enumerate(dim_q):
        cs = [c for (cid, _), c in zip(stages, expected, strict=True) if sum(space.cells[cid].dimensions) == m]
        if cs:
            group_risk += sum(float(c) / (rho / len(cs)) for c in cs)
    assert group_risk == pytest.approx(sum(math.sqrt(a) for a in grouped) ** 2, rel=tolerance, abs=0)


@pytest.mark.parametrize(("kind", "degree"), _CASES)
@pytest.mark.parametrize("method", ["random", "sobol"])
@pytest.mark.parametrize("allocation", ["dimension", "cell"])
def test_public_assembled_sample_fit_predict(kind, degree, method, allocation):
    space = _space(kind, degree)
    _, stages = _assembled_grams(space)
    cell_weights = optimal_skeleton_ratio(space, allocation="cell").cell_weights if allocation == "cell" else None
    state = torch.random.get_rng_state().clone()
    points = sample_skeleton(space, 350, method=method, seed=13, cell_weights=cell_weights, allocation=allocation)
    assert torch.equal(torch.random.get_rng_state(), state)
    repeat = sample_skeleton(space, 350, method=method, seed=13, cell_weights=cell_weights, allocation=allocation)
    assert torch.equal(points.parameters, repeat.parameters) and torch.equal(points.cell_ids, repeat.cell_ids)
    assert len(points) == 350
    assert set(points.cell_ids.tolist()) == {cid for cid, _ in stages}
    space.validate(points)
    truth = BezierModel(space, torch.arange(space.n_controls * 2, dtype=torch.float64).reshape(-1, 2) / 7)
    result = fit_skeleton_regression(space, Samples(points, truth(points).detach())).require_success()
    assert list(result.faces) == [cid for cid, _ in stages]
    assert sum(face.diagnostics.n_samples for face in result.faces.values()) == 350
    error = _fit_error(result, truth.coefficients.abs().max().item())
    assert torch.allclose(result.model.coefficients, truth.coefficients, rtol=0, atol=error)
    for cid in range(space.n_cells):
        parameters, _ = _quadrature(space.cells[cid])
        chart = Points.from_cells(space, [(cid, parameters)])
        assert torch.allclose(result.model(chart), truth(chart), rtol=0, atol=2 * error)
