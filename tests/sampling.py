import math
import warnings
from collections import Counter
from collections.abc import Iterator, Sequence
from fractions import Fraction
from functools import cache
from itertools import combinations, combinations_with_replacement, count, product
from math import comb
from random import Random
from unittest.mock import patch
from weakref import ReferenceType, ref

import numpy as np
import pytest
import torch
from hypothesis import example, given
from hypothesis import strategies as st

from tests.strategies import degrees, seeds, simploid_types
from torch_bsf import BezierSpace, Points, Samples, Simploid, SimploidalSet, fit_skeleton_regression, sampling
from torch_bsf._arbitrary_finite_counts import _minimum_arbitrary_count_allocation
from torch_bsf._finite_budget import _guaranteed_count_budget
from torch_bsf._finite_counts import _minimum_two_count_allocation
from torch_bsf._kernels._sampling import simplex_grid, simplex_random, simplex_sobol
from torch_bsf._kernels.combinatorics import _indices, _simplex_indices
from torch_bsf._ordered_finite_counts import _minimum_ordered_count_allocation
from torch_bsf._skeleton import (
    _blocks,
    _control_faces,
    _faces_with_interior_controls,
    _interior_and_boundary,
    _skeleton_observations,
)
from torch_bsf._skeleton_risk import _exact_simplex_face_traces
from torch_bsf.sampling import (
    _RISK_RELATIVE_ERROR,
    _exponentials,
    _face_gram,
    _face_trace_sums,
    _gram_condition,
    _n_skeleton_faces,
    _skeleton_counts,
    _skeleton_fractions,
    finite_skeleton_counts,
    grid,
    guaranteed_skeleton_count_budget,
    minimum_skeleton_count_budget,
    optimal_skeleton_ratio,
    sample,
    sample_skeleton,
    skeleton_count_budget_threshold,
    skeleton_finite_sample_risk,
    skeleton_risk_coefficients,
)

# ---------------------------------------------------------------------------
# grid
# ---------------------------------------------------------------------------


def test_grid_of_no_cells_is_empty_cpu_float64():
    space = BezierSpace.simplex(2, degree=2)
    points = grid(space, cells=[])
    assert points.parameters.dtype == grid(space).parameters.dtype == torch.float64
    assert points.parameters.shape == (0, space.width)
    assert points.cell_ids.dtype == torch.long and len(points.cell_ids) == 0


# ---------------------------------------------------------------------------
# simplex_grid
# ---------------------------------------------------------------------------


@example(n_params=0, degree=0)
@example(n_params=1, degree=5)
@example(n_params=3, degree=0)
@given(n_params=st.integers(0, 5), degree=st.integers(0, 6))
def test_simplex_grid_shape_and_coordinates(n_params, degree):
    result = simplex_grid(n_params, degree)
    count = 1 if n_params == 0 or degree == 0 else comb(degree + n_params - 1, n_params - 1)
    assert result.shape == (count, n_params)
    assert torch.isfinite(result).all() and ((result >= 0) & (result <= 1)).all()
    if n_params:
        assert len(torch.unique(result, dim=0)) == count
    if n_params:
        # Float32 division and n_params-term summation: at most (n_params + 1) unit roundoffs.
        bound = (n_params + 1) * torch.finfo(result.dtype).eps / 2
        assert ((result.sum(dim=1) - 1).abs() <= bound).all()
    if degree > 0:
        # Each coordinate is an integer lattice coordinate divided by degree.
        integer_coordinates = result * degree
        assert ((integer_coordinates - integer_coordinates.round()).abs() <= degree * torch.finfo(result.dtype).eps).all()


def test_simplex_grid_invalid_n_params():
    with pytest.raises(ValueError, match="non-negative"):
        simplex_grid(-1, 3)


# ---------------------------------------------------------------------------
# simplex_random
# ---------------------------------------------------------------------------


@example(n_params=1, n_samples=0, seed=0)
@example(n_params=1, n_samples=1, seed=0)
@given(n_params=st.integers(1, 8), n_samples=st.integers(0, 64), seed=seeds())
def test_simplex_random_shape_and_coordinates(n_params, n_samples, seed):
    result = simplex_random(n_params, n_samples, seed=seed)
    assert result.shape == (n_samples, n_params)
    assert torch.isfinite(result).all() and ((result >= 0) & (result <= 1)).all()
    # Dirichlet normalization is float64, then one float32 cast and a row reduction.
    bound = (n_params + 2) * torch.finfo(result.dtype).eps / 2
    assert ((result.sum(dim=1) - 1).abs() <= bound).all()
    assert torch.equal(result, simplex_random(n_params, n_samples, seed=seed))


def test_simplex_random_invalid_n_params():
    with pytest.raises(ValueError, match="positive"):
        simplex_random(0, 5)


def test_simplex_random_invalid_n_samples():
    with pytest.raises(ValueError, match="non-negative"):
        simplex_random(3, -1)


def test_simplex_random_different_seeds_differ():
    """Different seeds produce different results (with very high probability)."""
    r1 = simplex_random(3, 50, seed=0)
    r2 = simplex_random(3, 50, seed=1)
    assert not torch.equal(r1, r2)


@given(seed=seeds())
def test_simplex_random_seed_does_not_mutate_global_state(seed):
    """Using seed= should not change the global numpy random state."""
    import numpy as np

    rng_state_before = np.random.get_state()
    simplex_random(3, 20, seed=seed)
    rng_state_after = np.random.get_state()
    assert isinstance(rng_state_before, tuple) and isinstance(rng_state_after, tuple)
    # Compare both the 'key' array and the position index in the MT state
    assert (rng_state_before[1] == rng_state_after[1]).all()
    assert rng_state_before[2:] == rng_state_after[2:]


# ---------------------------------------------------------------------------
# simplex_sobol
# ---------------------------------------------------------------------------

try:
    from scipy.stats import qmc  # noqa: F401
except ImportError:
    _has_scipy = False
else:
    _has_scipy = True

_scipy_skip = pytest.mark.skipif(
    not _has_scipy,
    reason="scipy.stats.qmc is required for simplex_sobol",
)


@_scipy_skip
@example(n_params=2, exponent=0, seed=0)
@given(n_params=st.integers(2, 8), exponent=st.integers(0, 6), seed=seeds())
def test_simplex_sobol_shape_and_coordinates(n_params, exponent, seed):
    n_samples = 2**exponent
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = simplex_sobol(n_params, n_samples, seed=seed)
    assert not [w for w in caught if issubclass(w.category, UserWarning)]
    assert result.shape == (n_samples, n_params)
    assert torch.isfinite(result).all() and ((result >= 0) & (result <= 1)).all()
    # Sorted differences are computed in float64, then cast and summed in float32.
    bound = (n_params + 2) * torch.finfo(result.dtype).eps / 2
    assert ((result.sum(dim=1) - 1).abs() <= bound).all()
    assert torch.equal(result, simplex_sobol(n_params, n_samples, seed=seed))


@_scipy_skip
@given(n_params=st.integers(2, 8))
def test_simplex_sobol_zero_samples(n_params):
    assert simplex_sobol(n_params, 0).shape == (0, n_params)


@_scipy_skip
def test_simplex_sobol_invalid_n_params():
    with pytest.raises(ValueError, match="at least 2"):
        simplex_sobol(1, 5)


@_scipy_skip
def test_simplex_sobol_invalid_n_samples():
    with pytest.raises(ValueError, match="non-negative"):
        simplex_sobol(2, -1)


@_scipy_skip
@given(n_samples=st.integers(3, 256).filter(lambda n: n & (n - 1) != 0))
def test_simplex_sobol_non_power_of_two_warns(n_samples):
    """Non-power-of-2 sample sizes should emit exactly one UserWarning."""
    with pytest.warns(UserWarning, match="not a power of 2") as w:
        result = simplex_sobol(3, n_samples, seed=0)
    assert len(w) == 1, f"Expected exactly 1 UserWarning, got {len(w)}: {w}"
    # Result is still valid despite the warning.
    assert result.shape == (n_samples, 3)
    assert ((result.sum(dim=1) - 1).abs() <= 5 * torch.finfo(result.dtype).eps / 2).all()


@_scipy_skip
def test_simplex_sobol_different_seeds_differ():
    """Different seeds produce different samples (with very high probability)."""
    r1 = simplex_sobol(3, 64, seed=0)
    r2 = simplex_sobol(3, 64, seed=1)
    assert not torch.equal(r1, r2)


def test_simplex_sobol_scipy_import_error(monkeypatch):
    """simplex_sobol should raise ImportError when scipy is not available."""
    import builtins
    import sys

    monkeypatch.delitem(sys.modules, "scipy", raising=False)
    monkeypatch.delitem(sys.modules, "scipy.stats", raising=False)
    monkeypatch.delitem(sys.modules, "scipy.stats.qmc", raising=False)

    real_import = builtins.__import__

    def _import_without_scipy(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "scipy" or name.startswith("scipy."):
            raise ImportError("No module named 'scipy'")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", _import_without_scipy)

    # Re-import the function from a fresh copy of the module to bypass the cached import.
    import importlib

    import torch_bsf._kernels._sampling as sampling_mod

    importlib.reload(sampling_mod)

    with pytest.raises(ImportError, match="scipy"):
        sampling_mod.simplex_sobol(3, 4)


@pytest.mark.parametrize("wrap", [np.array, tuple, list, lambda x: np.array(x[0]), lambda x: np.array(x * 2)])
def test_method_rejects_non_string_choice(wrap):
    value = wrap(["sobol"])
    with pytest.raises(ValueError, match="method"):
        sample(BezierSpace.simplex(1, degree=1), 2, seed=0, method=value)


@pytest.mark.parametrize("option", ("random", "sobol"))
@pytest.mark.parametrize("string_type", [str, np.str_])
def test_method_accepts_string_choice(string_type, option):
    value = string_type(option)
    sample(BezierSpace.simplex(1, degree=1), 2, seed=0, method=value)


@pytest.mark.parametrize("sampler", [sample, sample_skeleton])
@pytest.mark.parametrize("n", [0, 1, 2, 50])
@pytest.mark.parametrize("seed", [0, 3])
def test_sobol_sampling_is_independent_of_default_dtype(sampler, n, seed):
    space = BezierSpace.simplex(2, degree=3)
    original_dtype = torch.get_default_dtype()
    random_state = torch.random.get_rng_state().clone()
    results = []
    try:
        for dtype in (torch.float32, torch.float64):
            torch.set_default_dtype(dtype)
            with patch("torch.set_default_dtype", side_effect=AssertionError("sampling must not change default dtype")):
                results.append(sampler(space, n, seed=seed, method="sobol"))
            assert torch.get_default_dtype() == dtype
    finally:
        torch.set_default_dtype(original_dtype)
    assert torch.equal(torch.random.get_rng_state(), random_state)
    assert all(result.parameters.dtype == torch.float64 for result in results)
    assert results[0].parameters.shape == (n, space.width)
    assert torch.equal(results[0].parameters, results[1].parameters)
    assert torch.equal(results[0].cell_ids, results[1].cell_ids)


@pytest.mark.parametrize("n", [0, 1, 2, 16])
@pytest.mark.parametrize("seed", [0, 3])
def test_sobol_exponentials_match_float64_reference(n, seed):
    original_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        generator = torch.Generator().manual_seed(seed)
        local_seed = int(torch.randint(2**31, (1,), generator=generator))
        engine = torch.quasirandom.SobolEngine(3, scramble=True, seed=local_seed)
        uniforms = engine.draw(n, dtype=torch.float64) if n else torch.empty(0, 3, dtype=torch.float64)
        expected = -uniforms.clamp_min(torch.finfo(torch.float64).tiny).log()
        torch.set_default_dtype(torch.float32)
        actual = _exponentials(torch.Generator().manual_seed(seed), n, 3, "sobol")
    finally:
        torch.set_default_dtype(original_dtype)
    assert actual.dtype == torch.float64
    assert torch.equal(actual, expected)


# ---------------------------------------------------------------------------
# skeleton_risk_coefficients and optimal_skeleton_ratio
# ---------------------------------------------------------------------------

U = 2**-53

# Table 1 of Tanaka et al. (AAAI 2020, arXiv:1906.06924): (n_vertices, degree) -> a_0, a_1, ... as printed.
_PAPER_COEFFICIENTS = {
    (2, 2): ("0.5", "1.0"),
    (3, 2): ("0.375", "3.0"),
    (4, 2): ("0.4571", "5.142"),
    (5, 2): ("0.625", "7.142"),
    (6, 2): ("0.8214", "8.928"),
    (7, 2): ("1.020", "10.5"),
    (8, 2): ("1.212", "11.87"),
    (2, 3): ("0.2666", "2.0"),
    (3, 3): ("0.1464", "3.535", "1.0"),
    (4, 3): ("0.1650", "4.714", "5.333"),
    (5, 3): ("0.2083", "6.666", "13.33"),
    (6, 3): ("0.2575", "9.740", "24.24"),
    (7, 3): ("0.3119", "13.84", "37.12"),
    (8, 3): ("0.3723", "18.73", "51.17"),
}

# Table 2 of the same paper: the minimum of N times the risk, (sum_m sqrt(a_m))^2.
_PAPER_OPTIMAL_RISKS = {
    (2, 2): "2.91421",
    (3, 2): "5.49632",
    (4, 2): "8.66660",
    (5, 2): "11.9936",
    (6, 2): "15.1663",
    (7, 2): "18.0687",
    (8, 2): "20.6799",
    (2, 3): "3.72726",
    (3, 3): "10.6472",
    (4, 3): "23.8821",
    (5, 3): "44.7548",
    (6, 3): "73.1387",
    (7, 3): "107.570",
    (8, 3): "146.206",
}


def _printed_unit(text: str) -> float:
    """One unit in the last printed digit; the paper truncates or rounds to it."""
    return 10.0 ** -len(text.partition(".")[2])


@pytest.mark.parametrize(("n_vertices", "degree"), sorted(_PAPER_COEFFICIENTS))
def test_skeleton_risk_coefficients_match_paper_tables(n_vertices, degree):
    space = BezierSpace.simplex(n_vertices - 1, degree=degree)
    coefficients = skeleton_risk_coefficients(space)
    printed = _PAPER_COEFFICIENTS[n_vertices, degree]
    assert len(coefficients) == n_vertices
    for value, text in zip(coefficients, printed, strict=False):
        assert abs(value - float(text)) < _printed_unit(text)
    assert all(value == 0 for value in coefficients[len(printed) :])
    optimum = sum(math.sqrt(a) for a in coefficients) ** 2
    text = _PAPER_OPTIMAL_RISKS[n_vertices, degree]
    assert abs(optimum - float(text)) < _printed_unit(text)


def _exact_solve(matrix: list[list[Fraction]], rhs: list[list[Fraction]]) -> list[list[Fraction]]:
    """Gauss-Jordan elimination over the rationals (the Gram blocks are positive definite)."""
    n = len(matrix)
    rows = [matrix[i][:] + rhs[i][:] for i in range(n)]
    for col in range(n):
        pivot = next(r for r in range(col, n) if rows[r][col])
        rows[col], rows[pivot] = rows[pivot], rows[col]
        rows[col] = [x / rows[col][col] for x in rows[col]]
        for r in range(n):
            if r != col and rows[r][col]:
                rows[r] = [x - rows[r][col] * y for x, y in zip(rows[r], rows[col], strict=True)]
    return [row[n:] for row in rows]


def _bernstein_moment(a: tuple[int, ...], b: tuple[int, ...], face: frozenset[int], degree: int) -> Fraction:
    """The Gram entry of the Bernstein polynomials ``a`` and ``b`` under the uniform distribution on ``face``."""
    k = len(face) - 1
    multinomials = Fraction(math.factorial(degree) ** 2, math.prod(math.factorial(x) for x in a + b))
    moment = Fraction(math.factorial(k) * math.prod(math.factorial(a[i] + b[i]) for i in face))
    return multinomials * moment / math.factorial(2 * degree + k)


@cache  # Pure; callers only read the returned lists.
def _exact_coefficients(
    n_vertices: int, degree: int
) -> tuple[list[Fraction], list[list[list[Fraction]]], list[list[Fraction]]]:
    """An independent rational evaluation of the risk coefficients, the Gram matrices it solves with, and the errors.

    ``errors[i][k]`` is the error of control ``i`` per unit error of the interior control ``k`` of its face, in the
    order of :func:`_simplex_indices`.
    """
    alpha = _simplex_indices(n_vertices, degree)
    support = [frozenset(i for i, a in enumerate(x) if a) for x in alpha]
    n = len(alpha)
    errors = [[Fraction(0)] * n for _ in range(n)]
    blocks = []
    for size in range(1, min(degree, n_vertices) + 1):
        for vertices in combinations(range(n_vertices), size):
            face = frozenset(vertices)
            interior = [i for i in range(n) if support[i] == face]
            boundary = [i for i in range(n) if support[i] < face]
            g_tt = [[_bernstein_moment(alpha[i], alpha[j], face, degree) for j in interior] for i in interior]
            g_tb = [[_bernstein_moment(alpha[i], alpha[j], face, degree) for j in boundary] for i in interior]
            rhs = [
                [sum((g_tb[r][c] * errors[boundary[c]][k] for c in range(len(boundary))), Fraction(0)) for k in range(n)]
                for r in range(len(interior))
            ]
            for r, row in enumerate(_exact_solve(g_tt, rhs)):
                errors[interior[r]] = [-x for x in row]
                errors[interior[r]][interior[r]] = Fraction(1)
            blocks.append((size, interior, g_tt))
    full = [[_bernstein_moment(a, b, frozenset(range(n_vertices)), degree) for b in alpha] for a in alpha]
    coefficients = [Fraction(0)] * n_vertices
    for size, interior, g_tt in blocks:
        e = [[errors[i][j] for j in interior] for i in range(n)]
        ge = [[sum((full[i][k] * e[k][j] for k in range(n)), Fraction(0)) for j in range(len(interior))] for i in range(n)]
        ete = [
            [sum((e[k][i] * ge[k][j] for k in range(n)), Fraction(0)) for j in range(len(interior))]
            for i in range(len(interior))
        ]
        solved = _exact_solve(g_tt, ete)
        coefficients[size - 1] += comb(n_vertices, size) * sum(solved[i][i] for i in range(len(interior)))
    return coefficients, [full] + [g_tt for _, _, g_tt in blocks], errors


def _condition(matrix: list[list[Fraction]]) -> float:
    return float(torch.linalg.cond(torch.tensor([[float(x) for x in row] for row in matrix], dtype=torch.float64)).item())


@pytest.mark.parametrize(("n_vertices", "degree"), [(m, d) for m in range(2, 6) for d in range(1, 5)])
def test_skeleton_risk_coefficients_match_exact_rationals(n_vertices, degree):
    coefficients = skeleton_risk_coefficients(BezierSpace.simplex(n_vertices - 1, degree=degree))
    exact, grams, _ = _exact_coefficients(n_vertices, degree)
    n = len(grams[0])
    kappa = max(_condition(g) for g in grams)
    # Gram entries have relative errors of at most (2M + 2) U (one rounding per binomial and the division).
    # To first order, each of the at most M levels of solves adds (2M + 2 + n) * kappa * U relative error
    # (entry perturbation plus backward-stable elimination), and the final traces add n U.
    bound = (n_vertices * (2 * n_vertices + 2 + n) * kappa + n) * U
    for value, reference in zip(coefficients, exact, strict=True):
        assert abs(value - float(reference)) <= bound * float(reference)


@given(n_vertices=st.integers(2, 12))
def test_linear_skeleton_risk_has_closed_form(n_vertices):
    # Degree one has only vertex controls, each a mean of N^(0) / M rows: a_0 = M * M * E[t_1^2] = 2M / (M + 1).
    coefficients = skeleton_risk_coefficients(BezierSpace.simplex(n_vertices - 1, degree=1))
    # The vertex Gram blocks are exactly one; the M diagonal Gram entries have relative errors of at most
    # (2M + 2) U and are summed with M more roundings.
    assert abs(coefficients[0] - 2 * n_vertices / (n_vertices + 1)) <= (3 * n_vertices + 3) * U * coefficients[0]
    assert coefficients[1:] == (0.0,) * (n_vertices - 1)


@given(n_vertices=st.integers(2, 5), degree=st.integers(1, 6))
def test_skeleton_risk_coefficients_structure(n_vertices, degree):
    space = BezierSpace.simplex(n_vertices - 1, degree=degree)
    coefficients = skeleton_risk_coefficients(space)
    assert all(a > 0 for a in coefficients[:degree]) and all(a == 0 for a in coefficients[degree:])
    if degree >= n_vertices:
        # The top face is the whole simplex and nothing depends on its controls, so a_{M-1} is
        # tr(G_TT^{-1} G_TT) = C(D - 1, M - 1), the number of interior controls, computed with the same G_TT.
        # A backward-stable solve gives each diagonal entry an error of at most about n * kappa * U.
        interior = comb(degree - 1, n_vertices - 1)
        alpha = torch.tensor(_simplex_indices(n_vertices, degree))
        inner = alpha[(alpha > 0).all(1)]
        g_tt = _face_gram(inner, inner, range(n_vertices), (n_vertices - 1,), (degree,))
        kappa = torch.linalg.cond(g_tt).item()
        assert abs(coefficients[-1] - interior) <= 2 * interior * (interior * kappa + 1) * U * interior
    ratio = optimal_skeleton_ratio(space, allocation="dimension").ratio
    # Square roots, a sum of M terms and divisions: a few M roundings in total.
    assert all(r >= 0 for r in ratio) and abs(sum(ratio) - 1) <= 4 * n_vertices * U
    optimum = sum(math.sqrt(a) for a in coefficients) ** 2
    # Cauchy-Schwarz: the optimal ratio beats any other, e.g. equal shares on the k skeletons with controls.
    k = min(degree, n_vertices)
    assert optimum <= sum(a * k for a in coefficients if a) * (1 + 8 * n_vertices * U)
    achieved = sum(a / r for a, r in zip(coefficients, ratio, strict=True) if a)
    assert abs(achieved - optimum) <= 8 * n_vertices * U * optimum


# The table of docs/advanced/skeleton_sampling.rst: degree -> N R* / (sigma^2 L) for M = 2, ..., 6, as printed.
_DOCS_OPTIMAL_RISKS = {
    1: ("1.333", "1.5", "1.6", "1.667", "1.714"),
    2: ("2.914", "5.496", "8.667", "11.99", "15.17"),
    3: ("3.727", "10.65", "23.88", "44.75", "73.14"),
    4: ("4.581", "15.07", "43.04", "104.9", "220.2"),
    5: ("5.467", "20.20", "64.12", "184.3", "471.8"),
    6: ("6.374", "26.17", "90.36", "283.9", "824.0"),
}

# Entries of that table in which inductive skeleton fitting beats all-at-once least squares.
_DOCS_SKELETON_WINS = {(m, 1) for m in range(2, 7)} | {(m, 2) for m in range(2, 7)} | {(2, d) for d in range(1, 7)}
_DOCS_SKELETON_WINS |= {(3, 5), (3, 6)}


@pytest.mark.parametrize("degree", sorted(_DOCS_OPTIMAL_RISKS))
@pytest.mark.parametrize("n_vertices", range(2, 7))
def test_skeleton_risk_documented_comparison(n_vertices, degree):
    text = _DOCS_OPTIMAL_RISKS[degree][n_vertices - 2]
    optimum = sum(math.sqrt(a) for a in skeleton_risk_coefficients(BezierSpace.simplex(n_vertices - 1, degree=degree))) ** 2
    # Printed to four significant digits, rounded to nearest.
    assert abs(optimum - float(text)) <= _printed_unit(text) / 2
    # All-at-once least squares on uniform rows has risk (number of controls) / N.
    all_at_once = comb(degree + n_vertices - 1, degree)
    assert (optimum < all_at_once) == ((n_vertices, degree) in _DOCS_SKELETON_WINS)
    # The winner is decided beyond the error of the optimum (15.07 versus 15 is closest): relative errors of at
    # most _RISK_RELATIVE_ERROR in each a_m halve under the square roots and double under the square.
    assert abs(optimum - all_at_once) > 2 * _RISK_RELATIVE_ERROR * optimum


# P_{D,m} as printed in the risk monograph verification chapter.
# https://github.com/NaokiHamada/simploidal-asymptotic-risk
# (D, m) -> (factor, coefficients from the highest power of M), so that
# a_m = C(M, m + 1)^2 P_{D,m}(M) / (M)_{2D}. _counted_risk_polynomial regenerates it.
_RISK_POLYNOMIALS = {
    (1, 0): (Fraction(2), (1,)),
    (2, 0): (Fraction(3, 2), (3, -15, 28)),
    (2, 1): (Fraction(120), (1,)),
    (3, 0): (Fraction(1, 2), (9, -114, 835, -2610, 3320)),
    (3, 1): (Fraction(360), (3, -21, 58)),
    (3, 2): (Fraction(20160), (1,)),
    (4, 0): (Fraction(5, 8), (5, -115, 1825, -14765, 71250, -174840, 181152)),
    (4, 1): (Fraction(105, 2), (63, -1050, 9481, -38654, 67512)),
    (4, 2): (Fraction(136080), (3, -27, 94)),
    (4, 3): (Fraction(6652800), (1,)),
    (5, 0): (Fraction(1, 128), (225, -8100, 223650, -3352440, 33885265, -210684820, 810530924, -1692775952, 1526667648)),
    (5, 1): (Fraction(840), (7, -203, 3573, -34441, 201644, -629700, 867312)),
    (5, 2): (Fraction(56700), (45, -930, 9971, -49694, 106152)),
    (5, 3): (Fraction(79833600), (3, -33, 136)),
    (5, 4): (Fraction(3632428800), (1,)),
    (6, 0): (
        Fraction(7, 1536),
        (
            189,
            -9765,
            416010,
            -9917418,
            170241981,
            -1939736421,
            15319824604,
            -79461497164,
            261855225632,
            -485208011456,
            394380100608,
        ),
    ),
    (6, 1): (
        Fraction(63, 40),
        (4725, -207900, 5933250, -99912240, 1132957965, -8261943780, 38361752764, -100723167440, 118578731904),
    ),
    (6, 2): (Fraction(155925), (55, -1925, 38401, -431519, 2952160, -11026484, 18273744)),
    (6, 3): (Fraction(21621600), (117, -2886, 35695, -208734, 519368)),
    (6, 4): (Fraction(68108040000), (3, -39, 184)),
    (6, 5): (Fraction(2964061900800), (1,)),
    (7, 0): (
        Fraction(1, 10368),
        (
            3969,
            -277830,
            16911909,
            -585892314,
            15245701191,
            -274563067842,
            3631411308511,
            -34078439471286,
            227106974533684,
            -1028193132036840,
            3014866953859072,
            -5083595030097792,
            3804385671687168,
        ),
    ),
    (7, 1): (
        Fraction(315, 8),
        (
            189,
            -11655,
            488100,
            -12550518,
            229047537,
            -2894482743,
            25831659094,
            -156730040300,
            621915070424,
            -1437930406240,
            1507450665216,
        ),
    ),
    (7, 2): (
        Fraction(31185, 4),
        (2475, -128700, 4016430, -76100640, 969732275, -8107098420, 43614175604, -135327928048, 189756997248),
    ),
    (7, 3): (Fraction(151351200), (91, -3731, 83699, -1072645, 8358906, -36008544, 68795424)),
    (7, 4): (Fraction(363242880000), (9, -258, 3607, -24086, 67896)),
    (7, 5): (Fraction(80029671321600), (3, -45, 238)),
    (7, 6): (Fraction(3379030566912000), (1,)),
    (8, 0): (
        Fraction(1, 1536),
        (
            243,
            -22113,
            1822905,
            -86413257,
            3170012139,
            -82654759071,
            1640539616043,
            -24125599635171,
            266382561743494,
            -2157428183555988,
            12638903353801912,
            -51381774261439680,
            137262734136374272,
            -214224590422872576,
            149755742713294848,
        ),
    ),
    (8, 1): (
        Fraction(55, 384),
        (
            43659,
            -3580038,
            206363619,
            -7485895494,
            199202107797,
            -3823026542874,
            54535243641473,
            -568795558812642,
            4306623724542524,
            -22811488486847928,
            80426058871064384,
            -168310145729971584,
            161038581507542016,
        ),
    ),
    (8, 2): (
        Fraction(27027, 16),
        (
            19305,
            -1383525,
            61604400,
            -1734571410,
            34500231285,
            -483666978405,
            4831926907690,
            -33375332254980,
            152661774969416,
            -413966621739552,
            513284796940032,
        ),
    ),
    (8, 3): (
        Fraction(4729725, 2),
        (20475, -1228500, 42200550, -891274440, 12638555275, -118800088180, 722231576084, -2559256843376, 4107713331840),
    ),
    (8, 4): (Fraction(1543782240000), (17, -799, 19941, -286433, 2496802, -12115512, 26028000)),
    (8, 5): (Fraction(31678411564800), (171, -5586, 86965, -650590, 2040000)),
    (8, 6): (Fraction(124179373334016000), (3, -51, 298)),
    (8, 7): (Fraction(5129368400572416000), (1,)),
}


def _risk_polynomial_coefficients(degree: int, m: int) -> list[Fraction]:
    """The coefficients of P_{D,m}, from the highest power of M."""
    factor, coefficients = _RISK_POLYNOMIALS[degree, m]
    return [factor * c for c in coefficients]


def _risk_polynomial(degree: int, m: int, n_vertices: int) -> Fraction:
    value = Fraction(0)
    for c in _risk_polynomial_coefficients(degree, m):
        value = value * n_vertices + c
    return value


def _rising(n_vertices: int, k: int) -> int:
    """The rising factorial (M)_k."""
    return math.prod(range(n_vertices, n_vertices + k))


def _falling_polynomial(offset: int, s: int) -> list[Fraction]:
    """The coefficients of (M - offset)(M - offset - 1) ... (M - offset - s + 1), lowest power of M first."""
    coefficients = [Fraction(1)]
    for i in range(s):
        shifted = [Fraction(0)] + coefficients
        coefficients = [x - (offset + i) * y for x, y in zip(shifted, coefficients + [Fraction(0)], strict=True)]
    return coefficients


def _tabulated_coefficient(degree: int, m: int, n_vertices: int) -> Fraction:
    return comb(n_vertices, m + 1) ** 2 * _risk_polynomial(degree, m, n_vertices) / _rising(n_vertices, 2 * degree)


def _pair_representatives(
    weighted: dict[tuple[int, ...], list[Fraction]], face_size: int, group_sizes: tuple[int, ...]
) -> list[tuple[tuple[int, ...], list[Fraction], int]]:
    # The stabilizer of a permutes positions with equal outside exponents. Sum one b per such orbit.
    groups = []
    start = face_size
    for size in group_sizes:
        groups.append(tuple(range(start, start + size)))
        start += size
    result = []
    for b, w in weighted.items():
        if any(b[i] < b[j] for group in groups for i, j in zip(group, group[1:], strict=False)):
            continue
        multiplicity = math.prod(
            math.factorial(len(group)) // math.prod(math.factorial(c) for c in Counter(b[i] for i in group).values())
            for group in groups
        )
        result.append((b, w, multiplicity))
    return result


def _counted_risk_polynomial(degree: int, m: int) -> list[Fraction]:
    """P_{D,m} by the counting in the proof of the rational dependence on M, lowest power of M first.

    The errors from the face I = {0, ..., m} reach controls with at most D - m - 1 vertices outside I, so every class
    of pairs of such controls occurs on a simplex with V = 2D - m - 1 vertices. A class with s vertices outside I
    occurs (M - m - 1)(M - m - 2) ... (M - m - s) / ((V - m - 1) ... (V - m - s)) times as often on M vertices as
    on V. Propagation reduction constructs E_I from the solve on m + 2 vertices. The pair sum keeps one
    representative a per orbit of permutations outside I. Its multiplicity is q! / prod_k n_k!, where
    q = V - m - 1 and n_k counts outside exponents equal to k, including zeros. For fixed a, keep one b per
    orbit of its stabilizer, multiplying the same multinomial formula within each equal-exponent group.
    """
    n_vertices = 2 * degree - m - 1
    face = tuple(range(m + 1))
    # Propagation reduction: solve on just one extra vertex, then distribute its exponent.
    local = _simplex_indices(m + 2, degree)
    interior = [a for a in local if all(a[i] for i in face) and not a[-1]]
    top = [a for a in local if all(a)]
    n = len(interior)
    g_tt = [[_bernstein_moment(a, b, frozenset(range(m + 2)), degree) for b in top] for a in top]
    rhs = [[-_bernstein_moment(a, b, frozenset(range(m + 2)), degree) for b in interior] for a in top]
    local_errors = dict(zip(top, _exact_solve(g_tt, rhs), strict=True))
    local_errors.update({a: [Fraction(int(i == j)) for j in range(n)] for i, a in enumerate(interior)})
    errors = {}
    for a in _simplex_indices(n_vertices, degree):
        if all(a[i] for i in face):
            outside = a[m + 1 :]
            scale = Fraction(sum(outside) + 1, math.prod(x + 1 for x in outside))
            errors[a] = [scale * e for e in local_errors[a[: m + 1] + (sum(outside),)]]
    interior = [a[: m + 1] + (0,) * (n_vertices - m - 1) for a in interior]
    g_face = [[_bernstein_moment(a, b, frozenset(face), degree) for b in interior] for a in interior]
    covariance = _exact_solve(g_face, [[Fraction(int(i == j)) for j in range(n)] for i in range(n)])
    weighted = {
        b: [sum((covariance[i][j] * e[j] for j in range(n)), Fraction(0)) for i in range(n)] for b, e in errors.items()
    }

    representatives: dict[tuple[int, ...], list[tuple[tuple[int, ...], list[Fraction], int]]] = {}
    by_outside: dict[int, Fraction] = {}
    for a, e in errors.items():
        outside = a[m + 1 :]
        if outside != tuple(sorted(outside, reverse=True)):
            continue
        # Fix a representative under permutations outside I; summing all b makes the summand invariant.
        multiplicity = math.factorial(len(outside)) // math.prod(math.factorial(k) for k in Counter(outside).values())
        groups = tuple(Counter(outside).values())
        if groups not in representatives:
            representatives[groups] = _pair_representatives(weighted, m + 1, groups)
        for b, w, b_multiplicity in representatives[groups]:
            # Times 1 / (M)_{2D}, this is C_{ab} times the Gram entry of a and b on the whole simplex.
            value = sum((x * y for x, y in zip(e, w, strict=True)), Fraction(0)) * Fraction(
                math.factorial(degree) ** 2 * math.prod(math.factorial(x + y) for x, y in zip(a, b, strict=True)),
                math.prod(math.factorial(x) for x in a + b),
            )
            s = sum(1 for v in range(m + 1, n_vertices) if a[v] or b[v])
            by_outside[s] = by_outside.get(s, Fraction(0)) + multiplicity * b_multiplicity * value
    polynomial = [Fraction(0)] * (2 * (degree - m - 1) + 1)
    for s, value in by_outside.items():
        scale = value / math.prod(range(n_vertices - m - s, n_vertices - m))
        for power, c in enumerate(_falling_polynomial(m + 1, s)):
            polynomial[power] += scale * c
    return polynomial


@pytest.mark.parametrize(("degree", "m"), sorted(_RISK_POLYNOMIALS))
def test_risk_polynomial_table_is_the_counting(degree, m):
    assert _counted_risk_polynomial(degree, m) == _risk_polynomial_coefficients(degree, m)[::-1]


@pytest.mark.parametrize(
    ("n_vertices", "degree"),
    [(n, d) for n in range(2, 7) for d in range(1, 5)]
    + [(n, 5) for n in range(2, 6)]
    + [(n, d) for n in (2, 3) for d in (6, 7, 8)]
    + [(4, 6)],
)
def test_risk_polynomials_match_exact_coefficients(n_vertices, degree):
    # The table comes from counting classes of control pairs; the helper evaluates the definition directly.
    exact, _, _ = _exact_coefficients(n_vertices, degree)
    for m in range(degree):
        assert _tabulated_coefficient(degree, m, n_vertices) == (exact[m] if m < n_vertices else 0)


@pytest.mark.parametrize(("n_vertices", "degree"), [(n, d) for n in (7, 8) for d in range(1, 6)] + [(6, 5)])
def test_risk_polynomials_match_higher_dimensions(n_vertices, degree):
    coefficients = skeleton_risk_coefficients(BezierSpace.simplex(n_vertices - 1, degree=degree))
    for m in range(degree):
        reference = float(_tabulated_coefficient(degree, m, n_vertices))
        # The coefficients are guaranteed to _RISK_RELATIVE_ERROR; converting the reference adds one rounding.
        assert abs(coefficients[m] - reference) <= (_RISK_RELATIVE_ERROR + U) * reference


@pytest.mark.parametrize("degree", range(1, 9))
def test_risk_polynomials_match_the_closed_forms(degree):
    for n_vertices in range(degree, 30):
        # Faces with D vertices.
        rising = _rising(n_vertices, 2 * degree)
        top = Fraction(comb(n_vertices, degree) ** 2 * math.factorial(3 * degree - 1), math.factorial(degree - 1) * rising)
        assert _tabulated_coefficient(degree, degree - 1, n_vertices) == top
    for n_vertices in range(degree - 1, 30) if degree >= 2 else ():
        # Faces with D - 1 vertices, including M = D - 1, where the face is the whole simplex.
        rising = _rising(n_vertices, 2 * degree)
        quadratic = 3 * n_vertices**2 - (6 * degree + 3) * n_vertices + 3 * degree**2 + 15 * degree - 14
        second = Fraction(
            comb(n_vertices, degree - 1) ** 2 * (degree - 1) * math.factorial(3 * degree - 3) * quadratic,
            4 * math.factorial(degree - 2) * rising,
        )
        assert _tabulated_coefficient(degree, degree - 2, n_vertices) == second


def _large_dimension_limit(degree: int, m: int) -> Fraction:
    """The uniform limit in the theory, including vertices and the two highest active skeletons."""
    size = m + 1
    n = degree - size
    return Fraction(
        math.factorial(3 * size - 1) * comb(n + 3 * size - 1, n) ** 2,
        math.factorial(size - 1) * math.factorial(size) ** 2 * 4**n,
    )


@pytest.mark.parametrize("degree", range(1, 9))
def test_risk_polynomial_limits_in_high_dimensions(degree):
    # The degree bound 2(D - m - 1) is attained, so a_m tends to the leading coefficient over (m + 1)!^2.
    limits = []
    for m in range(degree):
        coefficients = _risk_polynomial_coefficients(degree, m)
        assert len(coefficients) == 2 * (degree - m - 1) + 1
        limits.append(coefficients[0] / math.factorial(m + 1) ** 2)
        assert limits[-1] == _large_dimension_limit(degree, m)
    assert limits[0] == Fraction(2 * degree**2 * (degree + 1) ** 2, 4**degree)
    top = Fraction(math.factorial(3 * degree - 1), math.factorial(degree - 1) * math.factorial(degree) ** 2)
    assert limits[degree - 1] == top
    if degree >= 2:
        second = Fraction(3 * math.factorial(3 * degree - 3), 4 * math.factorial(degree - 2) ** 2 * math.factorial(degree - 1))
        assert limits[degree - 2] == second
    # The exact coefficients converge too, with a residual c / M + O(1 / M^2): doubling M halves it.
    residual, half = (_tabulated_coefficient(degree, 0, n) - limits[0] for n in (10**6, 2 * 10**6))
    assert residual and abs(2 * half - residual) < abs(residual) / 1000


def _triangle_jacobi_modes(degree: int) -> list[dict[tuple[int, ...], Fraction]]:
    """Edge-error modes via the documented homogeneous Jacobi sums, converted to Bernstein controls."""
    n = degree - 2
    modes = []
    for k in range(n + 1):
        polynomial: dict[tuple[int, ...], int] = {}
        for h in range(k + 1):
            angular = (-1) ** (k - h) * comb(k + 2, h) * comb(k + 2, k - h)
            for j in range(n - k + 1):
                radial = (-1) ** (n - k - j) * comb(n - k, j) * comb(n + k + 5, n - k - j)
                for ell in range(j + 1):
                    alpha = (1 + h + ell, 1 + k - h + j - ell, n - k - j)
                    polynomial[alpha] = polynomial.get(alpha, 0) + angular * radial * comb(j, ell)
        modes.append(
            {
                alpha: Fraction(value * math.prod(math.factorial(a) for a in alpha), math.factorial(degree) * (alpha[2] + 1))
                for alpha, value in polynomial.items()
            }
        )
    return modes


# Every triangular edge mode and its reconstructed risk, not just a few fitted scalar values.
_TRIANGLE_EDGE_RISKS = {
    2: Fraction(3),
    3: Fraction(99, 28),
    4: Fraction(71, 20),
    5: Fraction(188, 55),
    6: Fraction(81259, 25025),
    7: Fraction(123021, 40040),
    8: Fraction(179861, 61880),
    9: Fraction(67983599, 24690120),
    10: Fraction(2600151, 994840),
}


def _harmonic(n: int) -> Fraction:
    return sum((Fraction(1, j) for j in range(1, n + 1)), Fraction(0))


def _triangle_edge_risk(degree: int) -> Fraction:
    return 18 * (_harmonic(degree - 1) + _harmonic(2 * degree + 2) - _harmonic(degree + 3)) / (2 * degree + 3)


@pytest.mark.parametrize("degree", sorted(_TRIANGLE_EDGE_RISKS))
def test_triangle_jacobi_extension_matches_exact_propagation_and_risk(degree):
    alpha = _simplex_indices(3, degree)
    edge = [i for i, a in enumerate(alpha) if a[0] and a[1] and not a[2]]
    modes = _triangle_jacobi_modes(degree)
    exact, grams, errors = _exact_coefficients(3, degree)
    boundary = [[mode.get(alpha[i], Fraction(0)) for mode in modes] for i in edge]
    identity = [[Fraction(int(i == j)) for j in range(len(edge))] for i in range(len(edge))]
    inverse = _exact_solve(boundary, identity)
    # Recover all propagation columns from their independent Jacobi boundary modes.
    reconstructed = [
        [
            sum((mode.get(a, Fraction(0)) * inverse[k][j] for k, mode in enumerate(modes)), Fraction(0))
            for j in range(len(edge))
        ]
        for a in alpha
    ]
    assert reconstructed == [[row[j] for j in edge] for row in errors]
    gram_edge = [[_bernstein_moment(alpha[i], alpha[j], frozenset((0, 1)), degree) for j in edge] for i in edge]
    gram_full = grams[0]
    ge = [
        [sum((g * e[j] for g, e in zip(row, reconstructed, strict=True)), Fraction(0)) for j in range(len(edge))]
        for row in gram_full
    ]
    ete = [
        [sum((e[i] * g[j] for e, g in zip(reconstructed, ge, strict=True)), Fraction(0)) for j in range(len(edge))]
        for i in range(len(edge))
    ]
    trace = _exact_solve(gram_edge, ete)
    # Three equivalent edges, and C(3, 2) from the allocation convention.
    risk = 9 * sum(trace[i][i] for i in range(len(edge)))
    assert risk == exact[1] == _TRIANGLE_EDGE_RISKS[degree] == _triangle_edge_risk(degree)


def _codimension_one_risk(size: int, degree: int) -> Fraction:
    n = degree - size
    return (
        size
        * (size + 1) ** 2
        * sum(
            (
                Fraction(comb(k + size - 2, size - 2) if size >= 2 else int(k == 0), (n - k + 1) * (n + k + 3 * size))
                for k in range(n + 1)
            ),
            Fraction(0),
        )
    )


@pytest.mark.parametrize(("size", "degree"), [(s, d) for s in range(1, 5) for d in range(s, s + 4)])
def test_codimension_one_norm_sum_matches_general_scalar_sum(size, degree):
    assert _codimension_one_risk(size, degree) == _scalar_risk_sum(size + 1, degree, size)


def _codimension_one_harmonics(size: int, degree: int) -> Fraction:
    """The fixed-dimension harmonic formula, with size - 2 correction terms."""
    n = degree - size
    r = size - 2
    b = n + 3 * size
    first = comb(degree - 1, r) * (_harmonic(degree - 1) - _harmonic(r))
    second = (
        (-1 if r % 2 else 1)
        * comb(b - 1, r)
        * (
            _harmonic(b + n)
            - _harmonic(b - 1)
            + sum(
                ((-1 if j % 2 else 1) * Fraction(comb(n + j, j), j * comb(b - 1, j)) for j in range(1, r + 1)),
                Fraction(0),
            )
        )
    )
    return Fraction(size * (size + 1) ** 2, 2 * degree + size + 1) * (first + second)


@pytest.mark.parametrize(("size", "offset"), [(s, n) for s in range(2, 11) for n in (0, 1, 2, 5, 20)])
def test_codimension_one_harmonics_match_independent_mode_norm_sum(size, offset):
    # Compare the bounded correction sum to the original degree-length sum of positive mode norms.
    # In particular, n=0 exercises the boundary where the entire sum has only one angular mode.
    degree = size + offset
    assert _codimension_one_harmonics(size, degree) == _codimension_one_risk(size, degree)


@pytest.mark.parametrize(("size", "degree"), [(s, d) for s in (2, 3, 4, 10) for d in (100, 250)])
def test_codimension_one_harmonics_at_high_degrees(size, degree):
    assert _codimension_one_harmonics(size, degree) == _codimension_one_risk(size, degree)


def _tetrahedron_facet_harmonics(degree: int) -> Fraction:
    return Fraction(24, degree + 2) * (
        (degree - 1) * _harmonic(degree - 1) - 1 - (degree + 5) * (_harmonic(2 * degree + 3) - _harmonic(degree + 5))
    )


@pytest.mark.parametrize("degree", [3, 4, 5, 8, 20, 100, 250])
def test_tetrahedron_facet_explicit_formula_matches_mode_norm_sum(degree):
    assert _tetrahedron_facet_harmonics(degree) == _codimension_one_risk(3, degree)


@pytest.mark.parametrize(("degree", "expected"), [(3, Fraction(16, 3)), (4, Fraction(612, 55)), (5, Fraction(2364, 143))])
def test_tetrahedron_facet_harmonics_match_independent_gram_propagation(degree, expected):
    exact, _, _ = _exact_coefficients(4, degree)
    assert _tetrahedron_facet_harmonics(degree) == exact[2] == expected


@pytest.mark.parametrize("degree", [2, 3, 8, 9, 10, 20, 50, 100])
def test_triangle_edge_harmonics_match_the_single_rational_sum(degree):
    assert _triangle_edge_risk(degree) == _codimension_one_risk(2, degree)


def _curve_error(degree: int, k: int) -> Fraction:
    """The Bernstein coefficient b_k of the error along an edge from a unit error at a vertex, ``k`` = its exponent."""
    return Fraction((-1) ** (degree - k) * k * comb(degree + 2, k + 1), degree * (degree + 2))


@cache
def _vertex_kernel_power(s: int, p: int, q: int) -> Fraction:
    """[x^p y^q](F - 1)^s of thm-skeleton-vertex-sum, using only rational arithmetic."""
    if s == 0:
        return Fraction(int(p == q == 0))
    if s > p + q:
        return Fraction(0)
    return sum(
        (
            Fraction(comb(i + j, i), (i + 1) * (j + 1)) * _vertex_kernel_power(s - 1, p - i, q - j)
            for i in range(p + 1)
            for j in range(q + 1)
            if i + j
        ),
        Fraction(0),
    )


def _vertex_kernel(r: int, p: int, q: int) -> Fraction:
    return sum((comb(r, s) * _vertex_kernel_power(s, p, q) for s in range(min(r, p + q) + 1)), Fraction(0))


def _scalar_risk_sum(n_vertices: int, degree: int, size: int) -> Fraction:
    """The scalar angular-mode sum, with no propagation solve or Gram inverse."""
    n = degree - size
    total = Fraction(0)
    for k in range(n + 1):
        multiplicity = comb(k + size - 2, size - 2) if size >= 2 else int(k == 0)
        radial = [(-1) ** h * comb(n - k, h) * comb(n + k + 3 * size - 1, h) for h in range(n - k + 1)]
        total += multiplicity * sum(
            (
                radial[h]
                * radial[ell]
                * math.factorial(2 * degree + size - h - ell - 1)
                * math.factorial(h)
                * math.factorial(ell)
                * _vertex_kernel(n_vertices - size, h, ell)
                for h in range(n - k + 1)
                for ell in range(n - k + 1)
            ),
            Fraction(0),
        )
    return comb(n_vertices, size) ** 2 * total / (math.factorial(size - 1) * _rising(n_vertices, 2 * degree))


def _third_face_polynomial(degree: int, n_vertices: int) -> Fraction:
    """P_{D,D-3}(M) from the degree-independent quartic, not fitted table entries."""
    s = degree - 2
    q = n_vertices - s
    quartic = (
        9 * (3 * s + 1) * q**4
        - 78 * (3 * s + 1) * q**3
        + (432 * s**2 + 1209 * s + 547) * q**2
        - 2 * (648 * s**2 + 1221 * s + 623) * q
        + 288 * (s + 1) ** 2 * (3 * s + 2)
    )
    return Fraction(math.factorial(3 * s - 1) * s**2 * (3 * s + 1) * quartic, 64 * math.factorial(s - 1))


@pytest.mark.parametrize(("n_vertices", "degree"), [(m, d) for m in (2, 3, 4) for d in range(1, 6)])
def test_scalar_risk_sum_matches_independent_gram_recursion(n_vertices, degree):
    exact, _, _ = _exact_coefficients(n_vertices, degree)
    traces = _exact_simplex_face_traces(n_vertices, degree)
    for size in range(1, min(degree, n_vertices) + 1):
        assert _scalar_risk_sum(n_vertices, degree, size) == exact[size - 1]
        assert traces[size - 1] == exact[size - 1] / comb(n_vertices, size) ** 2


@pytest.mark.parametrize("degree", range(3, 9))
def test_third_face_quartic_matches_all_tabulated_polynomial_coefficients(degree):
    # Both sides have degree at most four: five exact evaluations certify polynomial equality.
    for n_vertices in range(degree - 2, degree + 3):
        assert _third_face_polynomial(degree, n_vertices) == _risk_polynomial(degree, degree - 3, n_vertices)


def test_third_face_quartic_outside_the_degree_table():
    # Independent local Gram solve and orbit counting at D=9; no quartic data is used by the reference.
    coefficients = _counted_risk_polynomial(9, 6)
    assert len(coefficients) == 5
    assert coefficients[-1] / math.factorial(7) ** 2 == _large_dimension_limit(9, 6)
    for n_vertices in range(7, 12):
        reference = sum((c * n_vertices**i for i, c in enumerate(coefficients)), Fraction(0))
        assert _third_face_polynomial(9, n_vertices) == reference


@pytest.mark.parametrize("degree", [3, 4, 5, 8, 9, 12, 30])
def test_third_face_quartic_at_the_top_face_boundary(degree):
    size = degree - 2
    risk = _third_face_polynomial(degree, size) / _rising(size, 2 * degree)
    assert risk == comb(degree - 1, size - 1)


def _vertex_risk_sum(n_vertices: int, degree: int) -> Fraction:
    numerator = sum(
        (
            (degree - k + 1)
            * _curve_error(degree, k)
            * (degree - ell + 1)
            * _curve_error(degree, ell)
            * comb(k + ell, k)
            * _vertex_kernel(n_vertices - 1, degree - k, degree - ell)
            for k in range(1, degree + 1)
            for ell in range(1, degree + 1)
        ),
        Fraction(0),
    )
    return n_vertices**2 * math.factorial(degree) ** 2 * numerator / _rising(n_vertices, 2 * degree)


def _vertex_risk_polynomial(degree: int) -> list[Fraction]:
    """Coefficients of the finite binomial expansion, lowest power of M first."""
    polynomial = [Fraction(0)] * (2 * degree - 1)
    for s in range(2 * degree - 1):
        coefficient = math.factorial(degree) ** 2 * sum(
            (
                (degree - k + 1)
                * _curve_error(degree, k)
                * (degree - ell + 1)
                * _curve_error(degree, ell)
                * comb(k + ell, k)
                * _vertex_kernel_power(s, degree - k, degree - ell)
                for k in range(1, degree + 1)
                for ell in range(1, degree + 1)
            ),
            Fraction(0),
        )
        for power, value in enumerate(_falling_polynomial(1, s)):
            polynomial[power] += coefficient * value / math.factorial(s)
    return polynomial


def _triangle_vertex_risk(degree: int) -> Fraction:
    d = degree
    bracket = (
        4 * _harmonic(d)
        - 2 * _harmonic(2 * d + 1)
        + Fraction(1, d)
        + Fraction(1, d + 1)
        + Fraction(1, d + 2)
        - Fraction(1, d * (2 * d + 1) * comb(2 * d, d))
    )
    return Fraction(18, d * (d + 1) * (d + 2) * (d + 3)) * bracket


def _triangle_vertex_single_sum(degree: int) -> Fraction:
    weighted = sum(
        (comb(degree + 1, h + 2) * comb(degree + 1, h) * _harmonic(h + 1) for h in range(degree)),
        Fraction(0),
    )
    return Fraction(36, degree * (degree + 1) * (degree + 2) * (degree + 3) * comb(2 * degree + 2, degree - 1)) * weighted


@pytest.mark.parametrize("degree", range(1, 11))
def test_triangle_vertex_closed_form_matches_independent_gram_recursion(degree):
    exact, _, _ = _exact_coefficients(3, degree)
    assert _triangle_vertex_risk(degree) == exact[0]


@pytest.mark.parametrize("degree", range(1, 13))
def test_triangle_vertex_closed_form_matches_the_original_kernel_sum(degree):
    assert _triangle_vertex_risk(degree) == _vertex_risk_sum(3, degree)


@pytest.mark.parametrize("degree", [1, 2, 3, 8, 10, 20, 81, 100])
def test_triangle_vertex_closed_form_matches_the_single_sum_beyond_exploration(degree):
    assert _triangle_vertex_risk(degree) == _triangle_vertex_single_sum(degree)


@pytest.mark.parametrize("degree", [1, 2, 3, 8, 12, 81, 100])
def test_triangle_vertex_telescoping_certificate_and_boundary_terms(degree):
    d = degree
    denominator = d * (d + 1) * (d + 2) * (d + 3)
    c = Fraction((2 * d + 3) * (d**2 + 2 * d - 1), denominator)
    weights = [comb(d + 1, h + 2) * comb(d + 1, h) for h in range(d + 1)]
    certificate = [weights[h] * Fraction((h + 2) * ((d**2 + 2 * d - 1) * h - 1), denominator * (h + 1)) for h in range(d + 1)]
    for h in range(d):
        assert weights[h] * (Fraction(1, h + 2) - c) == certificate[h + 1] - certificate[h]
    assert certificate[0] == Fraction(-1, (d + 2) * (d + 3))
    assert certificate[d] == 0
    weighted_reciprocals = sum((Fraction(weights[h], h + 2) for h in range(d)), Fraction(0))
    assert weighted_reciprocals == c * comb(2 * d + 2, d - 1) + Fraction(1, (d + 2) * (d + 3))


@pytest.mark.parametrize(("n_vertices", "degree"), [(m, d) for m in (3, 4) for d in range(1, 6)])
def test_vertex_double_sum_matches_exact_coefficients(n_vertices, degree):
    exact, _, _ = _exact_coefficients(n_vertices, degree)
    assert _vertex_risk_sum(n_vertices, degree) == exact[0]


@pytest.mark.parametrize("degree", range(1, 11))
def test_vertex_double_sum_reduces_to_curve_risk(degree):
    assert _vertex_risk_sum(2, degree) == Fraction(4, degree * (degree + 2))


@pytest.mark.parametrize("degree", sorted({d for d, m in _RISK_POLYNOMIALS if m == 0}))
def test_vertex_binomial_expansion_matches_polynomial_and_limit(degree):
    polynomial = _vertex_risk_polynomial(degree)
    assert polynomial == _risk_polynomial_coefficients(degree, 0)[::-1]
    # M^2 / (M)_{2D} leaves the leading coefficient as the large-M limit.
    assert polynomial[-1] == Fraction(2 * degree**2 * (degree + 1) ** 2, 4**degree)


@pytest.mark.parametrize("p", range(11))
def test_vertex_triangle_boundary_kernel_is_harmonic(p):
    harmonic = sum((Fraction(1, j) for j in range(1, p + 2)), Fraction(0))
    assert _vertex_kernel(2, p, 0) == _vertex_kernel(2, 0, p) == 2 * harmonic / (p + 2)


@pytest.mark.parametrize("degree", range(1, 11))
def test_curve_risk_closed_form(degree):
    exact, _, errors = _exact_coefficients(2, degree)
    assert exact == [Fraction(4, degree * (degree + 2)), Fraction(degree - 1)]
    # Bernstein coefficients of the error from a unit error at vertex 0, whose coordinate is x = t_0.
    alpha = _simplex_indices(2, degree)
    vertex = alpha.index((degree, 0))
    for i, (k, _) in enumerate(alpha):
        assert errors[i][vertex] == _curve_error(degree, k)
    # The corollary that inductive fitting wins on curves.
    assert (math.sqrt(degree - 1) + 2 / math.sqrt(degree * (degree + 2))) ** 2 < degree + 1


@pytest.mark.parametrize("degree", range(1, 11))
def test_curve_error_is_a_combination_of_legendre_derivatives(degree):
    def legendre_derivative(n: int) -> list[Fraction]:
        # P_n(2x - 1) has Bernstein coefficients (-1)^(n - k) C(n, k); differentiate, then raise the degree to D.
        c = [(-1) ** (n - k) * comb(n, k) for k in range(n + 1)]
        derivative = [Fraction(n * (c[k + 1] - c[k])) for k in range(n)]
        while len(derivative) < degree + 1:
            r = len(derivative)
            derivative = [
                (Fraction(k, r) * derivative[k - 1] if k else Fraction(0))
                + (Fraction(r - k, r) * derivative[k] if k < r else Fraction(0))
                for k in range(r + 1)
            ]
        return derivative

    low, high = legendre_derivative(degree), legendre_derivative(degree + 1)
    for k in range(degree + 1):
        combination = (low[k] / (degree * (degree + 1)) + high[k] / ((degree + 1) * (degree + 2))) / 2
        assert combination == _curve_error(degree, k)


@pytest.mark.parametrize("degree", range(11, 15))
def test_curve_risk_closed_form_at_high_degrees(degree):
    a = skeleton_risk_coefficients(BezierSpace.simplex(1, degree=degree))
    assert abs(a[0] - 4 / (degree * (degree + 2))) <= (_RISK_RELATIVE_ERROR + U) * a[0]
    assert abs(a[1] - (degree - 1)) <= _RISK_RELATIVE_ERROR * a[1]


@pytest.mark.parametrize(("n_vertices", "degree"), [(3, 3), (4, 3), (3, 4), (4, 4), (5, 4), (4, 5), (5, 5)])
def test_propagation_reduces_to_one_more_vertex(n_vertices, degree):
    _, _, errors = _exact_coefficients(n_vertices, degree)
    alpha = _simplex_indices(n_vertices, degree)
    index = {a: i for i, a in enumerate(alpha)}
    for size in range(1, min(degree, n_vertices)):
        face = tuple(range(size))
        interior = [i for i, a in enumerate(alpha) if all(a[v] for v in face) and not any(a[size:])]
        for i, a in enumerate(alpha):
            if not all(a[v] for v in face) or not any(a[size:]):
                continue
            # The control of the face with the one extra vertex `size` that carries all n outside units.
            n = sum(a[size:])
            one_more = index[a[:size] + (n,) + (0,) * (n_vertices - size - 1)]
            scale = Fraction(n + 1, math.prod(x + 1 for x in a[size:]))
            for k in interior:
                assert errors[i][k] == scale * errors[one_more][k]
        if size == 1:
            # Propagation from a vertex, with the curve coefficients b_k.
            for i, a in enumerate(alpha):
                if a[0]:
                    assert errors[i][interior[0]] == (degree - a[0] + 1) * _curve_error(degree, a[0]) / math.prod(
                        x + 1 for x in a[1:]
                    )


@pytest.mark.parametrize("degree", range(1, 6))
def test_vertex_error_at_the_center_of_a_degree_face(degree):
    _, _, errors = _exact_coefficients(degree, degree)
    alpha = _simplex_indices(degree, degree)
    vertex, center = alpha.index((degree,) + (0,) * (degree - 1)), alpha.index((1,) * degree)
    assert errors[center][vertex] == Fraction((-1) ** (degree - 1) * (degree + 1), 2**degree)


@pytest.mark.parametrize(
    ("degree", "a_0", "a_1"),
    [
        (3, Fraction(41, 280), Fraction(99, 28)),
        (4, Fraction(79, 1120), Fraction(71, 20)),
        (5, Fraction(1189, 30800), Fraction(188, 55)),
        (6, Fraction(2557, 110880), Fraction(81259, 25025)),
    ],
)
def test_triangle_closed_forms_match_documented_values(degree, a_0, a_1):
    exact, _, _ = _exact_coefficients(3, degree)
    assert exact[1] == a_1
    assert exact[0] == a_0
    assert _triangle_vertex_risk(degree) == a_0
    assert _triangle_edge_risk(degree) == a_1


def test_degree_two_wins_in_every_dimension():
    # a_0 = 3M (3M^2 - 15M + 28) / (2 (M+1)(M+2)(M+3)) and a_1 = 30 M (M - 1)^2 / ((M+1)(M+2)(M+3)), as cubics that
    # agree with the table at more than three points.
    for n_vertices in range(2, 12):
        cubic = (n_vertices + 1) * (n_vertices + 2) * (n_vertices + 3)
        a_0 = Fraction(3 * n_vertices * (3 * n_vertices**2 - 15 * n_vertices + 28), 2 * cubic)
        assert _tabulated_coefficient(2, 0, n_vertices) == a_0
        assert _tabulated_coefficient(2, 1, n_vertices) == Fraction(30 * n_vertices * (n_vertices - 1) ** 2, cubic)
    # Clearing denominators: 9 (M+1)(M+2)(M+3) - 3M (3M^2 - 15M + 28) = 99M^2 + 15M + 54 and
    # (M+1)(M+2)(M+3) - M (M - 1)^2 = 8M^2 + 10M + 6, both positive, give a_0 < 9/2 and a_1 < 30.
    # Identities of cubics, checked at more than four points (which need not be vertex counts).
    for n_vertices in range(-3, 4):
        cubic = (n_vertices + 1) * (n_vertices + 2) * (n_vertices + 3)
        assert (
            9 * cubic - 3 * n_vertices * (3 * n_vertices**2 - 15 * n_vertices + 28)
            == 99 * n_vertices**2 + 15 * n_vertices + 54
        )
        assert cubic - n_vertices * (n_vertices - 1) ** 2 == 8 * n_vertices**2 + 10 * n_vertices + 6
    # (sqrt(9/2) + sqrt(30))^2 = 69/2 + 2 sqrt(135) < 58, because 4 * 135 < (58 - 69/2)^2.
    assert (58 - Fraction(69, 2)) ** 2 > 4 * 135
    # M = 11 is the first dimension where the all-at-once risk C(M + 1, 2) exceeds 58; smaller M are checked in
    # test_skeleton_wins_exactly_where_documented.
    assert comb(10 + 1, 2) <= 58 < comb(11 + 1, 2)


# Dimensions (vertex counts) in which optimal inductive skeleton fitting does not beat all-at-once least squares, as
# in the proposition "Where inductive fitting wins".
_SKELETON_LOSSES = {
    1: set(),
    2: set(),
    3: set(range(3, 11)),
    4: set(range(3, 20)),
    5: set(range(4, 29)),
    6: set(range(4, 39)),
    7: set(range(4, 49)),
    8: set(range(5, 60)),
}


def test_skeleton_losses_agree_with_the_documented_table():
    table = {(n_vertices, degree) for degree in _DOCS_OPTIMAL_RISKS for n_vertices in range(2, 7)}
    wins = {(n_vertices, degree) for n_vertices, degree in table if n_vertices not in _SKELETON_LOSSES[degree]}
    assert wins == _DOCS_SKELETON_WINS & table


@pytest.mark.parametrize("degree", range(1, 9))
def test_skeleton_wins_exactly_where_documented(degree):
    # a_m <= sum |p_i| / (m + 1)!^2 for every M, because C(M, m+1)^2 <= M^(2m+2) / (m+1)!^2, (M)_{2D} >= M^(2D) and
    # P_{D,m} has degree at most 2(D - m - 1).
    bounds = [
        sum(abs(c) for c in _risk_polynomial_coefficients(degree, m)) / math.factorial(m + 1) ** 2 for m in range(degree)
    ]
    # The float sums below take D conversions, D square roots, D - 1 additions and a square: relative errors of at
    # most 4 (D + 1) U.
    rounding = 4 * (degree + 1) * U
    bound = sum(math.sqrt(b) for b in bounds) ** 2 * (1 + rounding)
    last = next(n for n in count(2) if comb(n + degree - 1, degree) > bound)
    if degree >= 3:
        # The thresholds quoted in the proof.
        assert last == {3: 55, 4: 111, 5: 190, 6: 295, 7: 429, 8: 593}[degree]
    losses = set()
    for n_vertices in range(2, last + 1):
        optimum = sum(math.sqrt(_tabulated_coefficient(degree, m, n_vertices)) for m in range(degree)) ** 2
        all_at_once = comb(n_vertices + degree - 1, degree)
        assert abs(optimum - all_at_once) > rounding * all_at_once
        if optimum >= all_at_once:
            losses.add(n_vertices)
    assert losses == _SKELETON_LOSSES[degree]


@pytest.mark.parametrize(
    ("dimension", "degree"),
    # Ill-conditioned; binomials beyond float64; and 46376 controls, which must be rejected before allocation.
    [(2, 40), (1, 600), (4, 30)],
)
def test_skeleton_risk_coefficients_reject_ill_conditioned_degrees(dimension, degree):
    space = BezierSpace.simplex(dimension, degree=degree)
    with pytest.raises(ValueError, match="degree is too large"):
        skeleton_risk_coefficients(space)
    with pytest.raises(ValueError, match="Pass ratio explicitly"):
        sample_skeleton(space, 4)


@pytest.mark.parametrize(
    ("dimension", "degree", "condition"), [(2, 12, r"3\.7e\+07"), (3, 11, r"1\.7e\+07"), (4, 9, r"2\.0e\+06")]
)
def test_skeleton_risk_coefficients_keep_the_documented_simplex_limits(dimension, degree, condition):
    # The largest accepted degrees documented for 3, 4 and 5 vertices. One degree more, the edge block still passes and
    # the Gram matrix on the whole simplex rejects the space before the face-by-face computation (and its
    # n_controls x n_controls error matrix) starts.
    assert len(skeleton_risk_coefficients(BezierSpace.simplex(dimension, degree=degree))) == dimension + 1
    with (
        patch("torch_bsf.sampling._face_trace_sums", side_effect=AssertionError("the computation started")),
        pytest.raises(ValueError, match=rf"\(condition number {condition}\)"),
    ):
        skeleton_risk_coefficients(BezierSpace.simplex(dimension, degree=degree + 1))


def _assert_gram_condition(dimensions, degree):
    alpha = torch.tensor([sum(index, ()) for index in _indices(dimensions, degree)])
    width, n_controls = sum(a + 1 for a in dimensions), len(alpha)
    eigenvalues = torch.linalg.eigvalsh(_face_gram(alpha, alpha, range(width), dimensions, degree))
    computed = (eigenvalues[-1] / eigenvalues[0]).item()
    exact = _gram_condition(dimensions, degree)
    # The Gram entries are nonnegative with relative errors of at most (2 * width + 2) * U, so they move every
    # eigenvalue by at most that fraction of the largest one; the backward-stable symmetric eigensolver adds about
    # n_controls * U of it. The computed condition number then has a relative error of at most (kappa + 1) (2 * width + 2 +
    # n_controls) * U to first order, and the closed form one rounding; a factor of 2 covers higher orders.
    bound = 2 * (exact + 1) * (2 * width + 2 + n_controls) * U
    assert abs(computed - exact) <= bound * exact


@given(dimensions=simploid_types(), data=st.data())
def test_gram_condition_is_the_product_of_closed_forms(dimensions, data):
    # Under the uniform distribution on a simploid, the Gram matrix on the whole simploid is, up to the order of the
    # controls, the Kronecker product of the factors' Gram matrices, so its condition number is the product of theirs,
    # C(2 d + a, d) for a factor of dimension a and degree d.
    _assert_gram_condition(dimensions, data.draw(degrees(dimensions, min_degree=1)))


@pytest.mark.parametrize(
    ("dimension", "degree"),
    [(1, 14), (2, 12), (3, 11), (4, 9), (5, 8), (6, 8), (7, 7), (12, 3), (15, 2), (49, 1)],
)
def test_gram_condition_of_simplices_has_a_closed_form(dimension, degree):
    # Up to the largest accepted degrees documented for 2 to 8 vertices, where the condition number reaches 7.8e7,
    # and on wider simplices of low degree, whose acceptance the closed form decides without building their Gram
    # matrices.
    _assert_gram_condition((dimension,), (degree,))


@pytest.mark.parametrize(
    ("dimensions", "degree", "condition"),
    # Factor condition numbers: 3 for a segment of degree 1, 4 for a triangle of degree 1, 35 for a segment of
    # degree 3. The spaces have 4096, 19683, 1024 and 768 controls. The last case mixes dimensions and degrees, so it
    # fails if a factor is paired with another factor's degree.
    [
        ((1,) * 12, (1,) * 12, r"5\.3e\+05"),
        ((2,) * 9, (1,) * 9, r"2\.6e\+05"),
        ((1,) * 5, (3,) * 5, r"5\.3e\+07"),
        ((1, 1, 1, 1, 2), (3, 3, 3, 3, 1), r"6\.0e\+06"),
    ],
)
def test_skeleton_risk_coefficients_reject_many_factors_before_allocation(dimensions, degree, condition):
    # The condition number of the Gram matrix on the whole simploid grows with the number of factors. It has a closed
    # form, so it is checked before any Gram matrix of a factor is built: only the small edge block is, and the
    # factor-by-factor computation never starts.
    space = BezierSpace.simploid(dimensions, degree=degree)
    with (
        patch("torch_bsf.sampling._face_gram", wraps=_face_gram) as face_gram,
        patch("torch_bsf.sampling._face_trace_sums", side_effect=AssertionError("the computation started")),
        pytest.raises(ValueError, match=rf"\(condition number {condition}\)\. Pass ratio explicitly"),
    ):
        sample_skeleton(space, 10, seed=0)
    assert [len(call.args[0]) for call in face_gram.call_args_list] == ([max(degree) - 1] if max(degree) >= 2 else [])


def test_skeleton_risk_coefficients_reject_wide_simplices_before_allocation():
    # A simplex is its own only factor, so the Gram matrix of its factor has n_controls rows: 20349 here, 3.3 GB in
    # float64. The 4 x 4 edge block passes, and the closed-form condition number C(26, 5) = 65780 of the Gram matrix
    # rejects the space before that matrix is built. BezierSpace.simplex(30, degree=5), with 324632 controls, is
    # rejected in the same way, but constructing that space alone takes about a minute.
    space = BezierSpace.simplex(16, degree=5)
    with (
        patch("torch_bsf.sampling._face_gram", wraps=_face_gram) as face_gram,
        patch("torch_bsf.sampling._face_trace_sums", side_effect=AssertionError("the computation started")),
        pytest.raises(ValueError, match=r"\(condition number 6\.6e\+04\)"),
    ):
        skeleton_risk_coefficients(space)
    assert [len(call.args[0]) for call in face_gram.call_args_list] == [4]


def test_skeleton_risk_coefficients_accept_simplices_up_to_22_vertices_at_degree_4():
    # The widest accepted simplex documented, with 12650 controls, passes every check made before the computation,
    # which is not run here because it needs several matrices of 1.3 GB. One vertex more is rejected by the closed
    # form C(30, 4) = 27405.
    started = AssertionError("the computation started")
    with (
        patch("torch_bsf.sampling._face_trace_sums", side_effect=started),
        pytest.raises(AssertionError, match="the computation started"),
    ):
        skeleton_risk_coefficients(BezierSpace.simplex(21, degree=4))
    with (
        patch("torch_bsf.sampling._face_trace_sums", side_effect=started),
        pytest.raises(ValueError, match=r"\(condition number 2\.7e\+04\)"),
    ):
        skeleton_risk_coefficients(BezierSpace.simplex(22, degree=4))


def test_skeleton_risk_coefficients_check_the_product_of_the_factors_block_conditions():
    # The blocks G_TT of a product face are Kronecker products of the factors' blocks, so their condition numbers
    # multiply. Each factor's 1e5 passes the check alone on this space, but their product 1e10 must not.
    def ill_conditioned(dimensions, degree):
        return _face_trace_sums(dimensions, degree)[0], 1e5

    with (
        patch("torch_bsf.sampling._face_trace_sums", side_effect=ill_conditioned),
        pytest.raises(ValueError, match=r"\(condition number 1\.0e\+10\)"),
    ):
        skeleton_risk_coefficients(BezierSpace.simploid((1, 2), degree=(2, 1)))


def test_skeleton_risk_coefficients_of_eight_triangles_are_computed_factor_by_factor():
    # 6561 controls, accepted with the condition number 4 ** 8 = 65536 (bound 8.2e-7); the computation on all
    # controls of the product took two minutes. Degree one has only vertex controls, so, as on each triangle,
    # a_0 = prod_j 2 M_j / (M_j + 1) = (3 / 2) ** 8, and no Gram matrix has more rows than a factor has controls.
    # On each triangle, the three vertex traces 1 / 6 are each rounded once and summed with two roundings (3 U); the
    # seven products of the factors' sums and the factor 3 ** 8 add one rounding each: 32 U to first order, doubled
    # for higher orders.
    space = BezierSpace.simploid((2,) * 8, degree=(1,) * 8)
    with patch("torch_bsf.sampling._face_gram", wraps=_face_gram) as face_gram:
        a = skeleton_risk_coefficients(space)
    assert a == pytest.approx((1.5**8,) + (0.0,) * 16, rel=64 * U, abs=0)
    assert max(len(call.args[0]) for call in face_gram.call_args_list) == 3


@given(dimensions=simploid_types(min_factors=2), data=st.data())
def test_skeleton_risk_coefficients_match_the_computation_on_all_controls(dimensions, data):
    # The factor-by-factor coefficients against the computation on all controls of the product, with the errors of
    # the product propagated face by face. Both satisfy the first-order relative error bound of the conditioning
    # check, so they differ by at most twice that bound; another factor of 2 covers higher orders.
    degree = data.draw(degrees(dimensions, min_degree=1))
    space = BezierSpace.simploid(dimensions, degree=degree)
    width, n_controls, levels = sum(a + 1 for a in dimensions), space.n_controls, sum(dimensions) + 1
    bound = (levels * (2 * width + 2 + n_controls) * _gram_condition(dimensions, degree) + n_controls) * U
    on_all_controls = [
        _n_skeleton_faces(dimensions, degree, m) * s for m, s in enumerate(_face_trace_sums(dimensions, degree)[0])
    ]
    assert skeleton_risk_coefficients(space) == pytest.approx(on_all_controls, rel=4 * bound, abs=0)


def _two_glued_segments() -> BezierSpace:
    domain = SimploidalSet()
    left, right = domain.add_simplex(1), domain.add_simplex(1)
    domain.identify(left.face(0, 0), right.face(0, 1))
    return BezierSpace.on_set(domain, degree=2)


@pytest.mark.parametrize(
    "space",
    [
        BezierSpace.simplex(2, degree=0),
        BezierSpace.simploid((1, 1), degree=(2, 0)),
    ],
)
def test_skeleton_methods_reject_other_spaces(space):
    with pytest.raises(ValueError, match="positive degree"):
        skeleton_risk_coefficients(space)
    with pytest.raises(ValueError, match="positive degree"):
        sample_skeleton(space, 4)


def test_sample_skeleton_default_ratio_needs_a_well_conditioned_degree():
    space = BezierSpace.simplex(2, degree=13)
    with pytest.raises(ValueError, match="Pass ratio explicitly"):
        sample_skeleton(space, 4)
    assert len(sample_skeleton(space, 4, ratio=[1, 1, 1], seed=0).parameters) == 4


def test_skeleton_methods_reject_non_spaces():
    with pytest.raises(TypeError, match="BezierSpace"):
        optimal_skeleton_ratio(2, allocation="dimension")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# sample_skeleton
# ---------------------------------------------------------------------------


def _face_counts(points, n_vertices):
    support = points.parameters > 0
    return {
        face: int((support == torch.tensor([i in face for i in range(n_vertices)])).all(1).sum())
        for size in range(1, n_vertices + 1)
        for face in combinations(range(n_vertices), size)
    }


def _assert_largest_remainder(points, fractions, n_vertices):
    """Rows per skeleton are the floor or ceiling of n times its fraction, split among faces within one row."""
    counts = _face_counts(points, n_vertices)
    n = len(points.parameters)
    assert sum(counts.values()) == n
    # The fractions carry a few M roundings of relative error (see test_skeleton_risk_coefficients_structure).
    slack = n * 4 * n_vertices * U
    for size in range(1, n_vertices + 1):
        level = [counts[face] for face in combinations(range(n_vertices), size)]
        quota = n * fractions[size - 1]
        assert math.floor(quota - slack) <= sum(level) <= math.ceil(quota + slack)
        assert max(level) - min(level) <= 1
        if fractions[size - 1] == 0:
            assert sum(level) == 0


@example(n_vertices=2, degree=2, n=0, seed=0, method="random")
@example(n_vertices=3, degree=3, n=1, seed=0, method="sobol")
@given(
    n_vertices=st.integers(2, 5),
    degree=st.integers(1, 4),
    n=st.integers(0, 300),
    seed=seeds(),
    method=st.sampled_from(["random", "sobol"]),
)
def test_sample_skeleton_allocates_optimal_counts(n_vertices, degree, n, seed, method):
    space = BezierSpace.simplex(n_vertices - 1, degree=degree)
    points = sample_skeleton(space, n, seed=seed, method=method)
    t = points.parameters
    assert t.shape == (n, n_vertices) and t.dtype == torch.float64 and (points.cell_ids == 0).all()
    assert (t >= 0).all()
    # Normalizing at most n_vertices exponentials: one division and a sum of n_vertices terms per row.
    assert ((t.sum(1) - 1).abs() <= (n_vertices + 1) * U * 2).all()
    _assert_largest_remainder(points, optimal_skeleton_ratio(space, allocation="dimension").ratio, n_vertices)
    assert torch.equal(t, sample_skeleton(space, n, seed=seed, method=method).parameters)


@given(
    n_vertices=st.integers(2, 6),
    data=st.data(),
    n=st.integers(0, 500),
    seed=seeds(),
)
def test_sample_skeleton_allocates_explicit_ratios(n_vertices, data, n, seed):
    ratio = data.draw(
        st.lists(
            st.one_of(st.just(0.0), st.floats(0, 1e308), st.floats(0, 1)), min_size=n_vertices, max_size=n_vertices
        ).filter(lambda r: max(r) > 0)
    )
    points = sample_skeleton(BezierSpace.simplex(n_vertices - 1, degree=2), n, ratio=ratio, seed=seed)
    largest = max(ratio)
    fractions = [r / largest for r in ratio]
    _assert_largest_remainder(points, [f / sum(fractions) for f in fractions], n_vertices)


def test_sample_skeleton_chooses_extra_row_faces_at_random():
    # Four vertices and one or three rows on the 0-skeleton: one row per chosen vertex, picked by rejection
    # sampling (1 row) or by a random permutation (3 rows). Over 400 seeds each vertex is chosen with
    # probability rows / 4; five binomial standard errors bound the seeded frequencies.
    space = BezierSpace.simplex(3, degree=1)
    seeds_ = 400
    for rows in (1, 3):
        hits = torch.zeros(4)
        for seed in range(seeds_):
            hits += (sample_skeleton(space, rows, ratio=[1, 0, 0, 0], seed=seed).parameters > 0).sum(0)
        p = rows / 4
        assert ((hits / seeds_ - p).abs() <= 5 * math.sqrt(p * (1 - p) / seeds_)).all()


def test_sample_skeleton_spreads_few_rows_over_wide_skeletons():
    # 24 vertices have C(24, 12) = 2704156 faces of size 12; each of the few rows there lands on a distinct face.
    space = BezierSpace.simplex(23, degree=1)
    real_combinations = combinations

    def small_combinations(vertices, size):
        # Listing every face of a middle skeleton would take seconds; the few rows there must not need it.
        assert size not in range(4, 21)
        return real_combinations(vertices, size)

    with patch("torch_bsf.sampling.combinations", small_combinations):
        points = sample_skeleton(space, 48, ratio=[1.0] * 24, seed=0)
    sizes = (points.parameters > 0).sum(1)
    assert sizes.bincount(minlength=25)[1:].tolist() == [2] * 24
    middle = points.parameters[sizes == 12] > 0
    assert len({tuple(row.tolist()) for row in middle}) == 2
    again = sample_skeleton(space, 48, ratio=[1.0] * 24, seed=0)
    assert torch.equal(points.parameters, again.parameters)


def test_sample_skeleton_uses_explicit_ratio_and_local_generator():
    space = BezierSpace.simplex(2, degree=3)
    torch.manual_seed(123)
    state = torch.get_rng_state()
    points = sample_skeleton(space, 10, ratio=[0, 1, 1], seed=4)
    assert torch.equal(state, torch.get_rng_state())
    counts = _face_counts(points, 3)
    assert [counts[f] for f in [(0, 1), (0, 2), (1, 2)]] in ([2, 2, 1], [2, 1, 2], [1, 2, 2])
    assert counts[(0, 1, 2)] == 5 and counts[(0,)] == counts[(1,)] == counts[(2,)] == 0
    assert not torch.equal(points.parameters, sample_skeleton(space, 10, ratio=[0, 1, 1], seed=5).parameters)


def test_sample_skeleton_faces_are_uniform():
    # On an edge, the first coordinate is uniform: its mean 1/2 and variance 1/12 have standard errors
    # sqrt(1/12 / n) and sqrt(1/180 / n); five standard errors make a seeded failure practically impossible.
    space = BezierSpace.simplex(1, degree=2)
    n = 20000
    t = sample_skeleton(space, n, ratio=[0, 1], seed=0).parameters[:, 0]
    assert abs(t.mean().item() - 0.5) <= 5 * math.sqrt(1 / 12 / n)
    assert abs(t.var().item() - 1 / 12) <= 5 * math.sqrt(1 / 180 / n)


def test_sample_skeleton_faces_of_larger_simplices_are_uniform():
    # Uniform on a triangle face of a tetrahedron: E t_i = 1/3 and E t_i^2 = 1/6 (variances 2/9 - 1/9 and
    # 2/15 - 1/36 per row), zero off the face.
    space = BezierSpace.simplex(3, degree=3)
    n = 20000
    t = sample_skeleton(space, n, ratio=[0, 0, 1, 0], seed=0).parameters
    face = t[(t[:, 3] == 0) & (t[:, :3] > 0).all(1)]
    assert len(face) * 4 >= n - 3 and ((t > 0).sum(1) == 3).all()
    assert (face[:, :3].mean(0) - 1 / 3).abs().max() <= 5 * math.sqrt(1 / 18 / len(face))
    assert ((face[:, :3] ** 2).mean(0) - 1 / 6).abs().max() <= 5 * math.sqrt((2 / 15 - 1 / 36) / len(face))


def test_sample_skeleton_accepts_ratio_entries_near_the_float64_limit():
    space = BezierSpace.simplex(2, degree=2)
    for ratio in ([1e308, 1e308, 1e308], torch.full((3,), 1e308, dtype=torch.float64), [2**1000] * 3):
        counts = _face_counts(sample_skeleton(space, 7, ratio=ratio, seed=0), 3)
        assert [sum(counts[f] for f in combinations(range(3), k)) for k in (1, 2, 3)] in ([3, 2, 2], [2, 3, 2], [2, 2, 3])


@pytest.mark.parametrize(
    "ratio",
    [
        [1.0],
        [1.0, -1.0],
        [0.0, 0.0],
        [float("nan"), 1.0],
        [float("inf"), 1.0],
        [[1.0, 1.0]],
        ["a", "b"],
        [True, False],
        [1j, 1.0],
        [True, 1.0],
        [torch.tensor(True), 1.0],
        [torch.tensor(1.0, device="meta"), 1.0],
        [np.array(1.0), 1.0],
        np.array([True, False]),
        np.array([1 + 1j, 1.0]),
        np.array([1.0, 1.0], dtype=np.complex64),
        torch.tensor([True, False]),
        torch.tensor([1j, 1.0]),
        torch.ones(2, device="meta"),
        object(),
    ],
)
def test_sample_skeleton_rejects_bad_ratio(ratio):
    with pytest.raises(ValueError, match="ratio"):
        sample_skeleton(BezierSpace.simplex(1, degree=2), 4, ratio=ratio)


def test_sample_skeleton_rejects_bad_arguments():
    space = BezierSpace.simplex(1, degree=2)
    with pytest.raises(ValueError, match="method"):
        sample_skeleton(space, 4, method="grid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="method"):
        sample_skeleton(space, 4, method=np.array(["sobol"]))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="n must"):
        sample_skeleton(space, -1)


# ---------------------------------------------------------------------------
# skeletons of simploids
# ---------------------------------------------------------------------------

_SIMPLOIDS = [((1, 1), (1, 1)), ((1, 1), (2, 2)), ((1, 1), (3, 1)), ((2, 1), (2, 2)), ((2, 1), (2, 3)), ((1, 1, 1), (2, 1, 2))]

_PRODUCT_THEORY_CASES = _SIMPLOIDS + [
    ((2, 1), (2, 1)),
    ((1, 1), (2, 3)),
    ((3, 1), (2, 2)),
    ((2, 2), (2, 2)),
    ((1, 1, 1), (1, 2, 3)),
    ((1, 1, 1, 1), (1, 1, 1, 1)),
]


def _skeleton_faces(dimensions, m):
    """Every face of dimension ``m``, listed by brute force over vertex subsets with one vertex in each factor."""
    blocks = _blocks(dimensions)
    width = sum(a + 1 for a in dimensions)
    return [
        face
        for size in range(len(dimensions), width + 1)
        for face in combinations(range(width), size)
        if all(any(i in block for i in face) for block in blocks) and size - len(dimensions) == m
    ]


def _sampled_faces(dimensions, degree, m):
    """The faces of dimension ``m`` with interior controls, or all of them when none has any."""
    faces = _skeleton_faces(dimensions, m)
    blocks = _blocks(dimensions)
    active = [f for f in faces if all(sum(i in b for i in f) <= d for b, d in zip(blocks, degree, strict=True))]
    return active or faces


@pytest.mark.parametrize(("dimensions", "degree"), _SIMPLOIDS)
def test_simploid_faces_are_products_of_factor_faces(dimensions, degree):
    for m in range(sum(dimensions) + 1):
        assert _n_skeleton_faces(dimensions, degree, m) == len(_sampled_faces(dimensions, degree, m))
    expected = [
        face
        for m in range(sum(dimensions) + 1)
        for face in _sampled_faces(dimensions, degree, m)
        if all(sum(i in block for i in face) <= d for block, d in zip(_blocks(dimensions), degree, strict=True))
    ]
    assert _faces_with_interior_controls(dimensions, degree) == expected


def test_square_risk_coefficients_have_closed_forms():
    # Degree 1: the four vertex controls are vertex means, each with N / 4 rows, and the squared bilinear basis
    # functions integrate to 1 / 9 each, so a_0 = 4 * 4 / 9. It is computed factor by factor: each segment's vertex
    # traces 1 / 3 are rounded once and add exactly, the product of the two segments' sums adds one rounding, and the
    # factor 4 is exact: 3 U to first order, so 8 U bounds the relative error.
    a = skeleton_risk_coefficients(BezierSpace.simploid((1, 1), degree=1))
    assert a == pytest.approx((16 / 9, 0, 0), rel=8 * U, abs=0)


@pytest.mark.parametrize(("dimensions", "degree"), _SIMPLOIDS)
def test_simploid_risk_coefficients_match_brute_force_propagation(dimensions, degree):
    # An independent evaluation of the same risk in exact rational arithmetic: Gram matrices from the moments of
    # the uniform distribution and the multinomial coefficients, Gauss-Jordan solves, and the error propagated
    # face by face. Float64 agrees to the 1e-6 relative error that skeleton_risk_coefficients guarantees.
    a = skeleton_risk_coefficients(BezierSpace.simploid(dimensions, degree=degree))
    assert len(a) == sum(dimensions) + 1
    assert a == pytest.approx(_rational_skeleton_risk(dimensions, degree), rel=1e-6, abs=0)


def _rational_solve(matrix, right):
    """Gauss-Jordan elimination of ``matrix x = right`` over the rationals."""
    n = len(matrix)
    augmented = [list(matrix[i]) + list(right[i]) for i in range(n)]
    for col in range(n):
        pivot = next(r for r in range(col, n) if augmented[r][col] != 0)
        augmented[col], augmented[pivot] = augmented[pivot], augmented[col]
        for r in range(n):
            if r != col and augmented[r][col] != 0:
                factor = augmented[r][col] / augmented[col][col]
                augmented[r] = [x - factor * y for x, y in zip(augmented[r], augmented[col], strict=True)]
    return [[x / augmented[i][i] for x in augmented[i][n:]] for i in range(n)]


def _rational_gram(dimensions, degree, alphas, face, rows, columns):
    """Bernstein Gram entries under the uniform distribution on ``face``, the product of its factors' faces."""
    blocks = _blocks(dimensions)

    def moment(exponents):
        # E t^alpha on the uniform k-simplex: k! prod(alpha!) / (|alpha| + k)!.
        k = len(exponents) - 1
        return Fraction(
            math.factorial(k) * math.prod(math.factorial(e) for e in exponents), math.factorial(sum(exponents) + k)
        )

    def entry(r, c):
        value = Fraction(1)
        for block, d in zip(blocks, degree, strict=True):
            if any(alphas[r][i] + alphas[c][i] for i in block if i not in face):
                return Fraction(0)
            multinomials = [
                math.factorial(d) // math.prod(math.factorial(a[i]) for i in block) for a in (alphas[r], alphas[c])
            ]
            value *= multinomials[0] * multinomials[1] * moment([alphas[r][i] + alphas[c][i] for i in block if i in face])
        return value

    return [[entry(r, c) for c in columns] for r in rows]


@cache  # Pure; callers only read the returned lists.
def _rational_product_propagation(dimensions, degree):
    """Exact face traces and propagated errors, with controls in the order of :func:`_indices`."""
    alphas = [sum(index, ()) for index in _indices(tuple(dimensions), tuple(degree))]
    n = len(alphas)
    supports = [tuple(i for i, v in enumerate(alpha) if v) for alpha in alphas]
    # errors[k][j]: the error of control k per unit noise in the estimate of control j on its own face.
    errors = [[Fraction(0)] * n for _ in range(n)]
    faces = []
    for face in _faces_with_interior_controls(dimensions, degree):
        interior = [k for k in range(n) if supports[k] == face]
        boundary = [k for k in range(n) if supports[k] != face and set(supports[k]) <= set(face)]
        g_tt = _rational_gram(dimensions, degree, alphas, face, interior, interior)
        g_tb = _rational_gram(dimensions, degree, alphas, face, interior, boundary)
        propagated = [[sum(row[j] * errors[b][c] for j, b in enumerate(boundary)) for c in range(n)] for row in g_tb]
        solved = _rational_solve(g_tt, propagated)
        for i, k in enumerate(interior):
            errors[k] = [-x for x in solved[i]]
            errors[k][k] = Fraction(1)
        faces.append((face, interior, g_tt))
    full = _rational_gram(dimensions, degree, alphas, tuple(range(len(alphas[0]))), range(n), range(n))
    traces = []
    for face, interior, g_tt in faces:
        columns = [[errors[r][k] for r in range(n)] for k in interior]
        inner = [[sum(x * full[r][c] * y[c] for r, x in enumerate(u) for c in range(n)) for y in columns] for u in columns]
        trace = sum(row[i] for i, row in enumerate(_rational_solve(g_tt, inner)))
        traces.append((face, trace))
    return traces, errors


def _rational_face_traces(dimensions, degree):
    """Independent product-face Gram traces, retaining exact rational values."""
    return _rational_product_propagation(dimensions, degree)[0]


def _rational_skeleton_risk(dimensions, degree):
    coefficients = [Fraction(0)] * (sum(dimensions) + 1)
    for face, trace in _rational_face_traces(dimensions, degree):
        m = len(face) - len(dimensions)
        coefficients[m] += len(_sampled_faces(dimensions, degree, m)) * trace
    return coefficients


def _scalar_product_risk(dimensions, degree):
    """The theory's face-count formula, using scalar simplex sums without any Gram solve."""
    factors = [
        [_scalar_risk_sum(a + 1, d, r + 1) for r in range(min(a + 1, d))] for a, d in zip(dimensions, degree, strict=True)
    ]
    shapes = list(product(*(range(len(factor)) for factor in factors)))
    coefficients = []
    for m in range(sum(dimensions) + 1):
        n_faces, traces = 0, Fraction(0)
        for shape in shapes:
            if sum(shape) != m:
                continue
            counts = [comb(a + 1, r + 1) for a, r in zip(dimensions, shape, strict=True)]
            n_faces += math.prod(counts)
            traces += math.prod(factors[i][r] / counts[i] for i, r in enumerate(shape))
        coefficients.append(n_faces * traces)
    return coefficients, factors


@pytest.mark.parametrize(("dimensions", "degree"), _PRODUCT_THEORY_CASES)
def test_simploid_scalar_product_formula_matches_exact_propagation(dimensions, degree):
    # The factor scalar sums and face counts are independent of the full product's rational Gram recursion.
    coefficients, _ = _scalar_product_risk(dimensions, degree)
    assert coefficients == _rational_skeleton_risk(dimensions, degree)
    numerical = skeleton_risk_coefficients(BezierSpace.simploid(dimensions, degree=degree))
    assert numerical == pytest.approx(coefficients, rel=1e-6, abs=0)


@pytest.mark.parametrize(("dimensions", "degree"), _PRODUCT_THEORY_CASES)
def test_simploid_propagation_is_the_kronecker_product_of_its_factors(dimensions, degree):
    # lem-skeleton-product-propagation: compare every matrix entry, before taking any Gram trace. The factors
    # use the independent simplex recursion, and all operations are rational, so no rounding tolerance is needed.
    _, errors = _rational_product_propagation(dimensions, degree)
    kronecker = [[Fraction(1)]]
    for dimension, d in zip(dimensions, degree, strict=True):
        _, _, factor_errors = _exact_coefficients(dimension + 1, d)
        kronecker = [[x * y for x in row for y in factor_row] for row in kronecker for factor_row in factor_errors]
    assert errors == kronecker


@pytest.mark.parametrize(("dimensions", "degree"), [((1, 2), (2, 3)), ((2, 2), (3, 4))])
def test_simploid_top_risk_coefficient_counts_interior_controls(dimensions, degree):
    # cor-skeleton-product-closed-forms: the full product face has no superfaces. Each factor degree is at least
    # its vertex count, so the product has interior controls. Converting the integer reference is exact here.
    a = skeleton_risk_coefficients(BezierSpace.simploid(dimensions, degree=degree))
    interior = math.prod(comb(d - 1, dimension) for dimension, d in zip(dimensions, degree, strict=True))
    assert a[-1] == pytest.approx(interior, rel=_RISK_RELATIVE_ERROR, abs=0)


@pytest.mark.parametrize("dimensions", [(1, 1), (2, 3), (1, 1, 1, 1)])
def test_linear_simploid_risk_has_only_a_vertex_coefficient(dimensions):
    # cor-skeleton-product-closed-forms: only vertices are active. The runtime error is bounded by
    # _RISK_RELATIVE_ERROR, and converting the exact rational reference adds one rounding.
    a = skeleton_risk_coefficients(BezierSpace.simploid(dimensions, degree=1))
    exact = math.prod(Fraction(2 * (dimension + 1), dimension + 2) for dimension in dimensions)
    assert a[0] == pytest.approx(float(exact), rel=_RISK_RELATIVE_ERROR + U, abs=0)
    assert a[1:] == (0.0,) * sum(dimensions)


@pytest.mark.parametrize("k", [1, 2, 3])
@pytest.mark.parametrize("degree", [1, 2, 3])
def test_equal_degree_segments_have_binomial_optimal_allocation(k, degree):
    # cor-skeleton-product-closed-forms and its binomial allocation. The runtime coefficients have relative
    # error at most _RISK_RELATIVE_ERROR; the exact reference is rounded once on conversion to float.
    space = BezierSpace.simploid((1,) * k, degree=degree)
    coefficients = skeleton_risk_coefficients(space)
    a_0, a_1 = Fraction(4, degree * (degree + 2)), degree - 1
    exact = [comb(k, m) ** 2 * a_1**m * a_0 ** (k - m) for m in range(k + 1)]
    assert coefficients == pytest.approx([float(a) for a in exact], rel=_RISK_RELATIVE_ERROR + U, abs=0)
    p = math.sqrt(a_1) / (math.sqrt(a_0) + math.sqrt(a_1))
    binomial = [comb(k, m) * p**m * (1 - p) ** (k - m) for m in range(k + 1)]
    # Square roots and normalization propagate coefficient error by at most epsilon/(1-epsilon).
    # Evaluating and normalizing the k+1 terms adds at most 16(k+1) U at these k and degrees.
    rel = _RISK_RELATIVE_ERROR / (1 - _RISK_RELATIVE_ERROR) + 16 * (k + 1) * U
    assert optimal_skeleton_ratio(space, allocation="dimension").ratio == pytest.approx(binomial, rel=rel, abs=0)
    optimum = sum(math.sqrt(a) for a in coefficients) ** 2
    assert optimum == pytest.approx((math.sqrt(a_0) + math.sqrt(a_1)) ** (2 * k), rel=rel, abs=0)
    # The coefficient error and rounding above are far below the winning margin in these cases.
    assert optimum < space.n_controls


def test_a_product_can_win_although_a_factor_loses():
    # The open-questions example: coefficient errors bounded by _RISK_RELATIVE_ERROR are far below both
    # winning margins and half a unit in the printed last decimal place.
    triangle = skeleton_risk_coefficients(BezierSpace.simplex(2, degree=3))
    prism = skeleton_risk_coefficients(BezierSpace.simploid((2, 1), degree=(3, 1)))
    triangle_risk = sum(math.sqrt(a) for a in triangle) ** 2
    prism_risk = sum(math.sqrt(a) for a in prism) ** 2
    assert triangle_risk > 10
    assert prism_risk < 20
    assert abs(triangle_risk - 10.65) <= _printed_unit("10.65") / 2
    assert abs(prism_risk - 14.20) <= _printed_unit("14.20") / 2


@pytest.mark.parametrize(("dimensions", "degree"), _PRODUCT_THEORY_CASES + [((2, 1), (3, 1)), ((1, 2, 1), (1, 2, 1))])
def test_simploid_shape_allocation_factorizes_the_optimum(dimensions, degree):
    coefficients, factors = _scalar_product_risk(dimensions, degree)
    blocks = _blocks(dimensions)
    by_shape: dict[tuple[int, ...], list[Fraction]] = {}
    by_dimension: dict[int, list[Fraction]] = {}
    for face, trace in _rational_face_traces(dimensions, degree):
        shape = tuple(sum(i in block for i in face) - 1 for block in blocks)
        by_shape.setdefault(shape, []).append(trace)
        by_dimension.setdefault(sum(shape), []).append(trace)
    assert set(by_shape) == set(product(*(range(len(factor)) for factor in factors)))
    shape_coefficients = []
    for shape, traces in by_shape.items():
        assert all(trace == traces[0] for trace in traces)
        coefficient = len(traces) * sum(traces)
        assert coefficient == math.prod(factors[i][r] for i, r in enumerate(shape))
        shape_coefficients.append(coefficient)
    direct = sum(math.sqrt(a) for a in shape_coefficients) ** 2
    factorized = math.prod(sum(math.sqrt(a) for a in factor) ** 2 for factor in factors)
    dimension_based = sum(math.sqrt(a) for a in coefficients) ** 2
    # Positive square roots, sums and products have no cancellation. There are at most prod(len(factor))
    # shape terms; 16 U per term and factor bounds the two evaluations' first-order relative rounding errors.
    tolerance = 16 * (len(shape_coefficients) + len(factors)) * U
    assert direct == pytest.approx(factorized, rel=tolerance, abs=0)
    assert factorized <= dimension_based * (1 + tolerance)
    # The Cauchy-Schwarz equality condition is exact in the rational traces. Numerical risk comparisons use
    # the same rounding bound; unequal cases must be separated by more than that bound in these examples.
    equal_traces = all(all(trace == traces[0] for trace in traces) for traces in by_dimension.values())
    if equal_traces:
        assert factorized == pytest.approx(dimension_based, rel=tolerance, abs=0)
    else:
        assert factorized < dimension_based * (1 - tolerance)
    if sum(d > 1 for d in degree) <= 1:
        assert equal_traces


def _assert_simploid_rows(space, degree, points, n, fractions):
    """Every row lies on one sampled face, and rows per skeleton follow ``fractions`` as in a simplex."""
    dimensions = space.cells[0].dimensions
    t = points.parameters
    assert t.shape == (n, space.width) and t.dtype == torch.float64 and (points.cell_ids == 0).all() and (t >= 0).all()
    for block in _blocks(dimensions):
        # Normalizing at most len(block) exponentials: one division and a sum per row.
        assert ((t[:, block.start : block.stop].sum(1) - 1).abs() <= (len(block) + 1) * U * 2).all()
    support = t > 0
    dimension_of_row = support.sum(1) - len(dimensions)
    assert (dimension_of_row[1:] >= dimension_of_row[:-1]).all()
    # The fractions carry a few roundings per level of relative error, as in _assert_largest_remainder.
    slack = n * 4 * space.width * U
    on_faces = 0
    for m in range(sum(dimensions) + 1):
        faces = _sampled_faces(dimensions, degree, m)
        level = [int((support == torch.tensor([i in face for i in range(space.width)])).all(1).sum()) for face in faces]
        on_faces += sum(level)
        assert math.floor(n * fractions[m] - slack) <= sum(level) <= math.ceil(n * fractions[m] + slack)
        assert max(level) - min(level) <= 1
        if fractions[m] == 0:
            assert sum(level) == 0
    assert on_faces == n


@pytest.mark.parametrize(("dimensions", "degree"), _SIMPLOIDS)
@pytest.mark.parametrize("method", ["random", "sobol"])
@pytest.mark.parametrize("n", [0, 1, 157])
def test_sample_skeleton_of_simploids_places_each_row_on_one_face(dimensions, degree, method, n):
    space = BezierSpace.simploid(dimensions, degree=degree)
    points = sample_skeleton(space, n, seed=3, method=method)
    _assert_simploid_rows(space, degree, points, n, optimal_skeleton_ratio(space, allocation="dimension").ratio)
    assert torch.equal(points.parameters, sample_skeleton(space, n, seed=3, method=method).parameters)


@given(
    dimensions=simploid_types(min_factors=2),
    data=st.data(),
    n=st.integers(0, 300),
    seed=seeds(),
    method=st.sampled_from(["random", "sobol"]),
)
def test_sample_skeleton_of_simploids_allocates_ratios(dimensions, data, n, seed, method):
    degree = data.draw(degrees(dimensions, min_degree=1))
    space = BezierSpace.simploid(dimensions, degree=degree)
    levels = sum(dimensions) + 1
    ratio = data.draw(
        st.none()
        | st.lists(st.one_of(st.just(0.0), st.floats(0, 1e308), st.floats(0, 1)), min_size=levels, max_size=levels).filter(
            lambda r: max(r) > 0
        )
    )
    points = sample_skeleton(space, n, ratio=ratio, seed=seed, method=method)
    if ratio is None:
        fractions = list(optimal_skeleton_ratio(space, allocation="dimension").ratio)
    else:
        largest = max(ratio)
        scaled = [r / largest for r in ratio]
        fractions = [f / sum(scaled) for f in scaled]
    _assert_simploid_rows(space, degree, points, n, fractions)
    assert torch.equal(points.parameters, sample_skeleton(space, n, ratio=ratio, seed=seed, method=method).parameters)


def _simplex_skeleton_reference(width: int, counts: list[int], seed: int, method: str) -> torch.Tensor:
    """The simplex-only ``sample_skeleton`` before simploids, with the same torch draws in the same order."""
    generator = torch.Generator().manual_seed(seed)

    def exponentials(n: int, size: int) -> torch.Tensor:
        if method == "random":
            uniforms = torch.rand(n, size, generator=generator, dtype=torch.float64)
        else:
            engine = torch.quasirandom.SobolEngine(
                size, scramble=True, seed=int(torch.randint(2**31, (1,), generator=generator))
            )
            uniforms = torch.empty(n, size, dtype=torch.float64)
            if n:
                uniforms[0] = engine.quasi.to(torch.float64) / 2**engine.MAXBIT
                if n > 1:
                    engine.fast_forward(1)
                    uniforms[1:] = engine.draw(n - 1, dtype=torch.float64)
        return -uniforms.clamp_min(torch.finfo(torch.float64).tiny).log()

    blocks = [torch.zeros(0, width, dtype=torch.float64)]
    for size, total in enumerate(counts, start=1):
        n_faces = comb(width, size)
        if 2 * total < n_faces:
            chosen: set[tuple[int, ...]] = set()
            while len(chosen) < total:
                chosen.add(tuple(sorted(torch.randperm(width, generator=generator)[:size].tolist())))
            faces = [(face, 1) for face in sorted(chosen)]
        else:
            per_face = torch.full((n_faces,), total // n_faces, dtype=torch.long)
            per_face[torch.randperm(n_faces, generator=generator)[: total % n_faces]] += 1
            faces = [(f, r) for f, r in zip(combinations(range(width), size), per_face.tolist(), strict=True) if r]
        for face, rows in faces:
            draws = exponentials(rows, size)
            block = torch.zeros(rows, width, dtype=torch.float64)
            block[:, face] = draws / draws.sum(1, keepdim=True)
            blocks.append(block)
    return torch.cat(blocks)


@pytest.mark.parametrize("dimension, degree", [(1, 3), (2, 2), (3, 2), (6, 2), (23, 1)])
@pytest.mark.parametrize("n", [0, 5, 50])
@pytest.mark.parametrize("method", ["random", "sobol"])
def test_sample_skeleton_of_a_simplex_keeps_its_draws(dimension, degree, n, method):
    # Generalizing to simploids must not change any simplex draw. Literals would pin one torch version's generator,
    # so the reference reruns the simplex-only algorithm with the installed torch. The wide simplex samples its
    # edges by rejection; the others mostly split equally.
    space = BezierSpace.simplex(dimension, degree=degree)
    ratio = [1.0] * (dimension + 1)
    counts = _skeleton_counts(n, _skeleton_fractions(ratio, dimension + 1))
    expected = _simplex_skeleton_reference(dimension + 1, counts, 7, method)
    assert torch.equal(sample_skeleton(space, n, ratio=ratio, seed=7, method=method).parameters, expected)


def test_sample_skeleton_skips_empty_levels():
    # Listing the face shapes of a level costs up to 2**n_factors, so levels without rows must not list them.
    space = BezierSpace.simploid((1,) * 4, degree=(1,) * 4)
    with patch("torch_bsf.sampling._face_counts", wraps=sampling._face_counts) as face_counts:
        points = sample_skeleton(space, 3, ratio=[1, 0, 0, 0, 0], seed=0)
    assert points.parameters.shape == (3, 8)
    assert [call.args[2:4] for call in face_counts.call_args_list] == [(0, 3)]


def test_skeleton_risk_coefficients_of_a_triangle_are_unchanged():
    space = BezierSpace.simplex(2, degree=2)
    assert skeleton_risk_coefficients(space) == (0.375, 3.0, 0.0)


def test_sample_skeleton_of_a_prism_chooses_edges_uniformly():
    # The nine edges of a prism: six triangle edges at an end of the interval and three intervals at a vertex.
    # With 2 rows, rejection sampling picks two distinct edges, each with probability 2 / 9; with 6 rows, a
    # random permutation does. Five binomial standard errors bound the seeded frequencies.
    space = BezierSpace.simploid((2, 1), degree=2)
    edges = _skeleton_faces((2, 1), 1)
    seeds_ = 600
    for rows in (2, 6):
        hits: Counter[tuple[int, ...]] = Counter()
        for seed in range(seeds_):
            support = sample_skeleton(space, rows, ratio=[0, 1, 0, 0], seed=seed).parameters > 0
            faces = {tuple(row.nonzero().flatten().tolist()) for row in support}
            assert len(faces) == rows and faces <= set(edges)
            hits.update(faces)
        p = rows / 9
        assert all(abs(hits[edge] / seeds_ - p) <= 5 * math.sqrt(p * (1 - p) / seeds_) for edge in edges)


def test_sample_skeleton_of_a_square_is_uniform_on_its_interior():
    # On the square, each first coordinate of a factor is uniform and the factors are independent.
    space = BezierSpace.simploid((1, 1), degree=2)
    n = 20000
    t = sample_skeleton(space, n, ratio=[0, 0, 1], seed=0).parameters
    u, v = t[:, 0], t[:, 2]
    assert abs(u.mean().item() - 0.5) <= 5 * math.sqrt(1 / 12 / n)
    assert abs(v.var().item() - 1 / 12) <= 5 * math.sqrt(1 / 180 / n)
    assert abs(((u - 0.5) * (v - 0.5)).mean().item()) <= 5 * math.sqrt(1 / 144 / n)


def test_sample_skeleton_of_a_simploid_checks_the_ratio_length():
    space = BezierSpace.simploid((2, 1), degree=2)
    with pytest.raises(ValueError, match="ratio must have 4 "):
        sample_skeleton(space, 4, ratio=[1, 1, 1])
    assert len(sample_skeleton(space, 4, ratio=[1, 1, 1, 1], seed=0).parameters) == 4


def test_sample_skeleton_skips_faces_without_interior_controls():
    # On a prism of degree (2, 1), the intervals at the triangle vertices have no interior controls, so every edge
    # row goes to the six triangle edges; with no square face having interior controls, a ratio on the
    # 2-skeleton spreads over all five two-dimensional faces.
    space = BezierSpace.simploid((2, 1), degree=(2, 1))
    support = sample_skeleton(space, 60, ratio=[0, 1, 0, 0], seed=0).parameters > 0
    assert set(support[:, :3].sum(1).tolist()) == {2} and set(support[:, 3:].sum(1).tolist()) == {1}
    support = sample_skeleton(space, 50, ratio=[0, 0, 1, 0], seed=0).parameters > 0
    assert len({tuple(row.tolist()) for row in support}) == 5
    points = sample_skeleton(space, 300, seed=0)
    assert "Ignored" not in fit_skeleton_regression(space, Samples(points, points.parameters[:, :1])).message


def _unrestricted_face_trace_sums(dimensions: Sequence[int], degree: Sequence[int]) -> tuple[list[float], float]:
    """Reference from master 60781a5ef: all noise columns and one contraction per face."""
    alpha = torch.tensor([sum(index, ()) for index in _indices(dimensions, degree)], dtype=torch.long)
    control_faces = _control_faces(dimensions, degree)
    # Built first, so that its temporaries are freed before the error matrix of the same size is allocated.
    full = _face_gram(alpha, alpha, range(alpha.shape[1]), dimensions, degree)
    # Control errors as linear maps of the independent face noises: on face I,
    # e_T = eta_I - G_TT^{-1} G_TB e_B, where T are the controls interior to I and B those on its boundary.
    errors = torch.zeros(len(alpha), len(alpha), dtype=torch.float64)
    face_grams: list[tuple[int, torch.Tensor, torch.Tensor]] = []
    for face in _faces_with_interior_controls(dimensions, degree):
        interior, boundary = (torch.tensor(k, dtype=torch.long) for k in _interior_and_boundary(control_faces, face))
        gram = _face_gram(alpha[interior], alpha[torch.cat([interior, boundary])], face, dimensions, degree)
        g_tt, g_tb = gram[:, : len(interior)], gram[:, len(interior) :]
        errors[interior] = -torch.linalg.solve(g_tt, g_tb @ errors[boundary])
        errors[interior[:, None], interior] = torch.eye(len(interior), dtype=torch.float64)
        face_grams.append((len(face) - len(dimensions), interior, g_tt))
    sums = [0.0] * (sum(dimensions) + 1)
    for m, interior, g_tt in face_grams:
        propagated = errors[:, interior]
        sums[m] += torch.linalg.solve(g_tt, propagated.T @ full @ propagated).trace().item()
    return sums, max(torch.linalg.cond(g_tt).item() for _, _, g_tt in face_grams)


@given(dimensions=simploid_types(max_width=6), data=st.data())
def test_face_trace_sums_match_unrestricted_propagation(dimensions, data):
    degree = data.draw(degrees(dimensions, min_degree=1))
    actual, condition = _face_trace_sums(dimensions, degree)
    expected, original_condition = _unrestricted_face_trace_sums(dimensions, degree)
    n = len(_indices(dimensions, degree))
    width, levels = sum(a + 1 for a in dimensions), sum(dimensions) + 1
    # Each computation obeys check's bound: entry perturbations plus backward-stable solves per level,
    # and the final trace reduction. Twice their sum covers the first-order comparison and higher orders.
    bound = (levels * (2 * width + 2 + n) * _gram_condition(dimensions, degree) + n) * U
    assert actual == pytest.approx(expected, rel=4 * bound, abs=0)
    assert condition == original_condition


@pytest.mark.parametrize("n", [0, 1, 4, 17])
@pytest.mark.parametrize("method", ["random", "sobol"])
def test_assembled_skeleton_rounds_exact_budgets(n, method):
    space = _two_glued_segments()
    cells = skeleton_risk_coefficients(space, allocation="cell")
    points = sample_skeleton(space, n, ratio=[2, 3], method=method, seed=4)
    assert len(points) == n and points.parameters.shape == (n, space.width)
    by_dimension = [sum(sum(space.cells[cid].dimensions) == m for cid in points.cell_ids.tolist()) for m in range(2)]
    # Independently round the two quotas, breaking dimension ties by increasing dimension.
    quotas = [n * 2 / 5, n * 3 / 5]
    expected = [math.floor(q) for q in quotas]
    if sum(expected) < n:
        expected[0 if quotas[0] - expected[0] >= quotas[1] - expected[1] else 1] += 1
    assert by_dimension == expected
    for m in range(2):
        counts = [int((points.cell_ids == cid).sum()) for cid in cells if sum(space.cells[cid].dimensions) == m]
        assert max(counts) - min(counts) <= 1
    shares = {cid: i + 1 for i, cid in enumerate(cells)}
    points = sample_skeleton(space, n, cell_weights=shares, method=method, seed=4)
    total = sum(shares.values())
    cell_quotas = {cid: n * w / total for cid, w in shares.items()}
    cell_counts = {cid: math.floor(q) for cid, q in cell_quotas.items()}
    for cid in sorted(cell_counts, key=lambda cid: (cell_counts[cid] - cell_quotas[cid], cid))[
        : n - sum(cell_counts.values())
    ]:
        cell_counts[cid] += 1
    assert {cid: int((points.cell_ids == cid).sum()) for cid in cells} == cell_counts


def test_finite_allocation_recovers_a_feasible_cubic_simplex_design():
    space = BezierSpace.simplex(4, degree=3)
    budget = 64
    old = sample_skeleton(space, budget, seed=0)
    with pytest.raises(ValueError, match="rank-deficient"):
        skeleton_finite_sample_risk(space, old)
    expected = finite_skeleton_counts(space, budget)
    points = sample_skeleton(space, budget, allocation="finite", seed=0)
    assert len(points) == budget
    actual = Counter(tuple(row.nonzero().flatten().tolist()) for row in points.parameters)
    assert actual == expected
    for face, minimum in Counter(_control_faces((4,), (3,))).items():
        assert actual[face] >= minimum
    assert math.isfinite(skeleton_finite_sample_risk(space, points))
    with pytest.raises(ValueError, match="n must be an integer >= 35"):
        sample_skeleton(space, 34, allocation="finite", seed=0)
    with pytest.raises(ValueError, match="cannot be combined"):
        sample_skeleton(space, budget, allocation="finite", ratio=[1, 1, 1, 0, 0])


def test_finite_allocation_ignores_inactive_face_counts_outside_float64():
    dimension = 12
    space = BezierSpace.simplex(dimension, degree=1)

    def face_count(n, k):
        # Simulate a wide simplex's combinatorial count on an inactive level.
        return 10**400 if (n, k) == (dimension + 1, 6) else comb(n, k)

    with patch("torch_bsf.sampling.math.comb", side_effect=face_count):
        counts = finite_skeleton_counts(space, dimension + 1)
    assert counts == {(vertex,): 1 for vertex in range(dimension + 1)}


def test_finite_simploid_allocation_minimizes_the_cell_objective():
    dimensions, degree = (2, 1), (2, 3)
    bare = BezierSpace.simploid(dimensions, degree=degree)
    domain = SimploidalSet()
    top = domain.add_simploid(dimensions)
    assembled = BezierSpace.on_set(domain, degree={top: degree})
    minimum = Counter(_control_faces(dimensions, degree))
    # Identify corresponding cells by pushing barycenters from the top chart.
    rows = torch.zeros(len(minimum), bare.width, dtype=torch.float64)
    for i, face in enumerate(minimum):
        for block in _blocks(dimensions):
            support = [v for v in face if v in block]
            rows[i, support] = 1 / len(support)
    points = Points(rows, [assembled.cell_id(top)] * len(minimum))
    canonical, _ = _skeleton_observations(assembled, points)
    coefficients = skeleton_risk_coefficients(assembled, allocation="cell")
    face_cost = dict(zip(minimum, [coefficients[cid] for cid in canonical.cell_ids.tolist()], strict=True))
    n = bare.n_controls + 2
    chosen = finite_skeleton_counts(bare, n)

    def objective(counts):
        return math.fsum(face_cost[face] / counts[face] for face in minimum)

    candidates = (minimum + Counter(extra) for extra in combinations_with_replacement(minimum, 2))
    assert objective(chosen) == pytest.approx(min(map(objective, candidates)), rel=1e-12)
    assert all(chosen[face] >= count for face, count in minimum.items())
    samples = sample_skeleton(bare, n, allocation="finite", method="sobol", seed=3)
    assert Counter(tuple(row.nonzero().flatten().tolist()) for row in samples.parameters) == chosen


def test_finite_assembled_allocation_reserves_rows_on_zero_risk_cells():
    domain = SimploidalSet()
    segment = domain.add_simplex(1)
    space = BezierSpace.on_set(domain, degree=2)
    vertex = space.cell_id(segment.face(0, 0))
    selected = finite_skeleton_counts(space, 7, evaluation_weights={vertex: 1})
    assert selected[vertex] == 5
    assert sorted(selected.values()) == [1, 1, 5]
    assert finite_skeleton_counts(space, 7, evaluation_weights={vertex: 1}, max_distinct_counts=2) == selected
    samples = sample_skeleton(space, 7, allocation="finite", evaluation_weights={vertex: 1}, seed=4)
    assert Counter(samples.cell_ids.tolist()) == selected


def test_two_count_allocation_samples_the_noninterval_edge_optimum():
    domain = SimploidalSet()
    edge = domain.add_simplex(1)
    first, second = (face for face in domain if face != edge)
    space = BezierSpace.on_set(domain, degree=5)
    evaluation = {edge: 0.001, first: 0.05, second: 0.949}
    expected = {space.cell_id(edge): 4, space.cell_id(first): 2, space.cell_id(second): 4}
    assert finite_skeleton_counts(space, 10, evaluation_weights=evaluation, max_distinct_counts=2) == expected
    points = sample_skeleton(
        space, 10, method="lattice", allocation="finite", evaluation_weights=evaluation, max_distinct_counts=2
    )
    assert Counter(points.cell_ids.tolist()) == expected


def test_finite_count_limits_cover_bare_spaces_and_infeasible_budgets():
    segment = BezierSpace.simplex(1, degree=5)
    assert finite_skeleton_counts(segment, 6, max_distinct_counts=2) == {(0,): 1, (1,): 1, (0, 1): 4}
    assert set(finite_skeleton_counts(segment, 12, max_distinct_counts=1).values()) == {4}
    with pytest.raises(ValueError, match="requested max_distinct_counts"):
        finite_skeleton_counts(segment, 9, max_distinct_counts=1)
    triangle = BezierSpace.simplex(2, degree=5)
    with pytest.raises(ValueError, match="requested max_distinct_counts"):
        finite_skeleton_counts(triangle, triangle.n_controls, max_distinct_counts=2)
    with pytest.raises(ValueError, match="requested max_distinct_counts"):
        finite_skeleton_counts(triangle, triangle.n_controls + 1, max_distinct_counts=2)
    assert finite_skeleton_counts(segment, 12, max_distinct_counts=3) == finite_skeleton_counts(segment, 12)
    with pytest.raises(ValueError, match="max_distinct_counts must be an integer >= 1"):
        finite_skeleton_counts(segment, 12, max_distinct_counts=0)
    with pytest.raises(ValueError, match="requires allocation='finite'"):
        sample_skeleton(segment, 12, max_distinct_counts=2)


@given(
    faces=st.lists(st.tuples(st.integers(1, 6), st.fractions(0, 9, max_denominator=12)), min_size=2, max_size=6),
    extra=st.integers(0, 5),
)
@example(faces=[(1, Fraction(1)), (4, Fraction(0))], extra=3)
@example(faces=[(1, Fraction(1))] * 4, extra=4)
def test_two_count_solver_matches_exhaustive_allocations(faces: list[tuple[int, Fraction]], extra: int) -> None:
    minima, coefficients = zip(*faces, strict=True)
    budget = sum(minima) + extra
    selected = _minimum_two_count_allocation(coefficients, minima, budget)

    def objective(counts):
        return sum(coefficient / n for coefficient, n in zip(coefficients, counts, strict=True))

    candidates = []
    for extras in combinations_with_replacement(range(len(faces)), extra):
        increments: Counter[int] = Counter(extras)
        allocation = [minimum + increments[i] for i, minimum in enumerate(minima)]
        if len(set(allocation)) <= 2:
            candidates.append(objective(allocation))
    if not candidates:
        assert selected is None
    else:
        assert selected is not None and sum(selected) == budget and len(set(selected)) <= 2
        assert all(n >= p for n, p in zip(selected, minima, strict=True))
        assert objective(selected) == min(candidates)


def test_unrestricted_finite_allocation_selects_exact_marginals_at_large_budgets():
    domain = SimploidalSet()
    vertices = [domain.add_vertex() for _ in range(4)]
    space = BezierSpace.on_set(domain, degree=1)
    weights = dict(zip(vertices, (0.0, 1.0, 4.0, 4.0), strict=True))
    coefficients = skeleton_risk_coefficients(space, allocation="cell", evaluation_weights=weights)
    budget = 10**60 + 3
    counts = finite_skeleton_counts(space, budget, evaluation_weights=weights)
    assert sum(counts.values()) == budget
    assert counts[space.cell_id(vertices[0])] == 1
    last = max(
        (-Fraction(cost) / (counts[face] * (counts[face] - 1)), face)
        for face, cost in coefficients.items()
        if counts[face] > 1
    )
    next_gain = min((-Fraction(cost) / (counts[face] * (counts[face] + 1)), face) for face, cost in coefficients.items())
    assert last <= next_gain


def test_batched_marginal_counts_match_row_by_row_and_keep_zero_ties():
    from torch_bsf.sampling import _minimum_risk_counts

    minima = [7, 1, 3, 3]
    costs = [Fraction(1), Fraction(0), Fraction(4), Fraction(4)]
    expected = minima.copy()
    for _ in range(900):
        index = min(range(len(costs)), key=lambda i: (-costs[i] / (expected[i] * (expected[i] + 1)), i))
        expected[index] += 1
    assert _minimum_risk_counts(sum(minima) + 900, minima, costs) == expected
    assert _minimum_risk_counts(10**30, minima, [0, 0, 0, 0]) == [10**30 - 7, 1, 3, 3]


def test_large_finite_count_limit_tries_an_unrestricted_risk_optimum(monkeypatch):
    from torch_bsf.sampling import _finite_risk_counts, _minimum_risk_counts

    def unused(*_):
        pytest.fail("the unrestricted risk certificate should avoid constrained search")

    monkeypatch.setattr("torch_bsf._ordered_finite_counts._minimum_constrained_counts", unused)
    scale = 10**30
    base = [scale + 4, scale + 1, scale + 2, scale + 8]
    costs = [Fraction(count * (count + 1)) for count in base]
    budget = sum(base) + 1
    default = _minimum_risk_counts(budget, [1] * 4, costs)
    assert default == [base[0] + 1, *base[1:]]
    assert _finite_risk_counts(budget, [1] * 4, costs, 3) == [base[0], base[2], base[2], base[3]]

    space = BezierSpace.simplex(16, degree=1)
    counts = finite_skeleton_counts(space, 17 * 10**9 + 1, max_distinct_counts=3)
    assert Counter(counts.values()) == {10**9: 16, 10**9 + 1: 1}


def test_large_finite_count_limit_balances_equal_risks_before_cutoff_search(monkeypatch):
    from torch_bsf import sampling

    def unexpected(*_):
        raise AssertionError("a balanced count profile has known optimal risk")

    monkeypatch.setattr(sampling, "_minimum_risk_counts", unexpected)
    space = BezierSpace.simplex(16, degree=1)
    count = 10**1000
    counts = finite_skeleton_counts(space, 17 * count + 1, max_distinct_counts=3)
    assert list(counts.values()) == [count + 1] + [count] * 16


def test_large_count_limit_bounds_the_optional_marginal_cutoff_work(monkeypatch):
    from torch_bsf import _ordered_finite_counts as allocation

    def unexpected(*_):
        raise AssertionError("the opportunistic marginal search exceeds its work budget")

    fallback = []

    def constrained(costs, floors, total, limit):
        fallback.append((costs, floors, total, limit))
        return None

    monkeypatch.setattr(allocation, "_minimum_constrained_counts", constrained)
    costs = list(map(Fraction, range(32)))
    floors = [1] * 32
    total = 10**1000
    assert allocation._minimum_ordered_count_allocation(costs, floors, total, 3, unrestricted_search=unexpected) is None
    assert fallback == [(costs, floors, total, 3)]


def test_marginal_tie_count_search_matches_all_tie_subsets(monkeypatch):
    from torch_bsf import _marginal_ties as ties
    from torch_bsf.sampling import _minimum_risk_counts

    minima = [1, 1, 2, 4, 4, 5]
    costs = [Fraction(floor * (floor + 1)) for floor in minima]
    for extra in range(len(costs) + 1):
        unrestricted = _minimum_risk_counts(sum(minima) + extra, minima, costs)
        expected = min(
            len({floor + (i in selected) for i, floor in enumerate(minima)})
            for selected in combinations(range(len(costs)), extra)
        )
        actual = ties._minimum_distinct_marginal_optimum(costs, minima, unrestricted)
        assert actual is not None and sum(actual) == sum(unrestricted)
        assert len(set(actual)) == expected
        assert sum(c / n for c, n in zip(costs, actual, strict=True)) == sum(
            c / n for c, n in zip(costs, unrestricted, strict=True)
        )
    assert ties._minimum_distinct_marginal_optimum([Fraction(0)] * 6, minima, minima) is None
    monkeypatch.setattr(ties, "_TIE_STATE_LIMIT", 0)
    unrestricted = _minimum_risk_counts(sum(minima) + 3, minima, costs)
    assert ties._minimum_distinct_marginal_optimum(costs, minima, unrestricted) is None


def test_finite_allocation_and_lattice_sampling_support_three_counts(monkeypatch):
    domain = SimploidalSet()
    vertices = [domain.add_vertex() for _ in range(5)]
    space = BezierSpace.on_set(domain, degree=1)
    weights = dict(zip(vertices, (1.0, 4.0, 9.0, 16.0, 25.0), strict=True))
    selected = finite_skeleton_counts(space, 15, evaluation_weights=weights, max_distinct_counts=3)
    assert len(set(selected.values())) == 3
    points = sample_skeleton(
        space, 15, evaluation_weights=weights, allocation="finite", method="lattice", max_distinct_counts=3
    )
    assert Counter(points.cell_ids.tolist()) == selected
    assert len(set(finite_skeleton_counts(space, 15, evaluation_weights=weights).values())) > 3
    monkeypatch.setattr("torch_bsf._ordered_finite_counts._ORDERED_COUNT_WORK_LIMIT", 1)
    assert finite_skeleton_counts(space, 15, evaluation_weights=weights, max_distinct_counts=3) == selected
    monkeypatch.setattr("torch_bsf._floor_penalty._PENALTY_SEGMENT_LIMIT", 0)
    for limit in (1, 66):
        monkeypatch.setattr("torch_bsf._arbitrary_finite_counts._ARBITRARY_COUNT_WORK_LIMIT", limit)
        with pytest.raises(ValueError, match="Exact finite count allocation exceeds the work limit"):
            finite_skeleton_counts(space, 15, evaluation_weights=weights, max_distinct_counts=3)


def test_three_count_allocation_handles_incompatible_risk_and_floor_order():
    domain = SimploidalSet()
    edge = domain.add_simplex(1)
    left, right = [face for face in domain if face != edge]
    vertex = domain.add_vertex()
    space = BezierSpace.on_set(domain, degree=5)
    evaluation = {edge: 0.001, left: 0.05, right: 0.9, vertex: 0.049}
    selected = finite_skeleton_counts(space, 12, evaluation_weights=evaluation, max_distinct_counts=3)
    minima = (4, 1, 1, 1)
    ids = tuple(space.cell_id(face) for face in (edge, left, right, vertex))
    coefficients = skeleton_risk_coefficients(space, evaluation_weights=evaluation, allocation="cell")
    costs = tuple(Fraction(coefficients[cid]) for cid in ids)
    candidates = []
    for extras in combinations_with_replacement(range(len(ids)), 12 - sum(minima)):
        additions = Counter(extras)
        counts = [floor + additions[i] for i, floor in enumerate(minima)]
        if len(set(counts)) <= 3:
            candidates.append(sum(c / n for c, n in zip(costs, counts, strict=True)))
    assert sum(c / selected[cid] for c, cid in zip(costs, ids, strict=True)) == min(candidates)
    points = sample_skeleton(
        space, 12, method="lattice", allocation="finite", evaluation_weights=evaluation, max_distinct_counts=3
    )
    assert Counter(points.cell_ids.tolist()) == selected


def test_finite_allocation_returns_a_forced_large_count_directly():
    domain = SimploidalSet()
    vertex = domain.add_vertex()
    space = BezierSpace.on_set(domain, degree=1)
    count = 10**30
    assert finite_skeleton_counts(space, count, max_distinct_counts=3) == {space.cell_id(vertex): count}


def test_large_count_windows_compare_two_roots_exactly():
    from torch_bsf._large_finite_counts import _compare_root_sum

    terms = (Fraction(2), Fraction(8))
    offset = Fraction(1, 10**2000)
    assert _compare_root_sum(terms, Fraction(9)) > 0
    assert _compare_root_sum(terms, 18 - offset) > 0
    assert _compare_root_sum(terms, Fraction(18)) == 0
    assert _compare_root_sum(terms, 18 + offset) < 0


def test_finite_counts_use_the_two_root_comparison_in_a_three_group_window(monkeypatch):
    domain = SimploidalSet()
    vertices = [domain.add_vertex() for _ in range(4)]
    space = BezierSpace.on_set(domain, degree=1)
    weights = dict(zip(vertices, (1, 2, 3, 4), strict=True))
    monkeypatch.setattr("torch_bsf._large_finite_counts._MAX_ROOT_PRECISION", 64)
    counts = finite_skeleton_counts(space, 10**12 + 1, evaluation_weights=weights, max_distinct_counts=3)
    assert tuple(counts[space.cell_id(vertex)] for vertex in vertices) == (
        162446550336,
        229734114645,
        303909667510,
        303909667510,
    )


def test_robust_target_counts_require_a_common_allocation_across_profiles():
    from torch_bsf.sampling import minimum_robust_skeleton_risk_counts

    domain = SimploidalSet()
    first, second = domain.add_vertex(), domain.add_vertex()
    space = BezierSpace.on_set(domain, degree=1)
    profiles = [{first: 1}, {second: 1}]
    result = minimum_robust_skeleton_risk_counts(space, Fraction(3, 4), profiles)
    assert result == {space.cell_id(first): 2, space.cell_id(second): 2}
    denominator = 10**65 + 7
    assert set(minimum_robust_skeleton_risk_counts(space, Fraction(1, denominator), profiles).values()) == {denominator}
    assert minimum_robust_skeleton_risk_counts(BezierSpace.simplex(0, degree=1), Fraction(1, 5), [None]) == {0: 5}
    assert minimum_robust_skeleton_risk_counts(space, 1, [None]) == {space.cell_id(first): 1, space.cell_id(second): 1}

    with pytest.raises(ValueError, match="nonempty sequence"):
        minimum_robust_skeleton_risk_counts(space, Fraction(3, 4), [])
    third, fourth = domain.add_vertex(), domain.add_vertex()
    larger = BezierSpace.on_set(domain, degree=1)
    with pytest.raises(ValueError, match="more than two faces"):
        minimum_robust_skeleton_risk_counts(
            larger, Fraction(1, 10), [{first: 1, second: 1, third: 1}, {second: 1, third: 1, fourth: 1}]
        )


def test_robust_target_intersects_the_integer_intervals_for_mixed_profiles():
    from torch_bsf._robust_risk_budget import _feasible_first_counts
    from torch_bsf.sampling import minimum_robust_skeleton_risk_counts

    domain = SimploidalSet()
    first, second = domain.add_vertex(), domain.add_vertex()
    space = BezierSpace.on_set(domain, degree=1)
    profiles = [{first: 1, second: 3}, {first: 7, second: 1}]
    assert minimum_robust_skeleton_risk_counts(space, Fraction(1, 8), profiles) == {
        space.cell_id(first): 8,
        space.cell_id(second): 8,
    }
    assert _feasible_first_counts(5, (1, 1), [(1, 2, 2)]) is None


def test_robust_target_uses_a_minimum_cover_for_bipartite_evaluation_profiles():
    from torch_bsf.sampling import minimum_robust_skeleton_risk_counts

    domain = SimploidalSet()
    vertices = [domain.add_vertex() for _ in range(5)]
    space = BezierSpace.on_set(domain, degree=1)
    edges = [(0, 1), (1, 2), (2, 3), (3, 0)]
    profiles = [{vertices[u]: 1, vertices[v]: 1} for u, v in edges]
    result = minimum_robust_skeleton_risk_counts(space, Fraction(3, 4), profiles)
    counts = [result[space.cell_id(vertex)] for vertex in vertices]
    assert sum(counts) == 7
    assert counts[4] == 1
    assert all(Fraction(1, 2 * counts[u]) + Fraction(1, 2 * counts[v]) <= Fraction(3, 4) for u, v in edges)
    assert sum(minimum_robust_skeleton_risk_counts(space, 1, profiles).values()) == 5


def test_capped_robust_target_cuts_proportional_blocks_on_a_cycle(monkeypatch):
    from torch_bsf import _robust_risk_budget

    monkeypatch.setattr(_robust_risk_budget, "_BOUNDED_PROFILE_WORK_LIMIT", 1)
    domain = SimploidalSet()
    vertices = [domain.add_vertex() for _ in range(9)]
    space = BezierSpace.on_set(domain, degree=1)
    supports = [[2 * i, 2 * i + 1, 2 * ((i + 1) % 4), 2 * ((i + 1) % 4) + 1] for i in range(4)]
    profiles = [{vertices[i]: 1 for i in row} for row in supports]
    target = Fraction(7, 8)
    solve = sampling.minimum_robust_skeleton_risk_counts
    with pytest.raises(ValueError, match="max_additional_rows"):
        solve(space, target, profiles, max_additional_rows=1)
    sparse = [tuple((i, Fraction(1, 4)) for i in row) for row in supports]
    assert sampling._minimum_proportional_bipartite_counts(sparse, [1] * 8, target, 9) is None
    result = solve(space, target, profiles, max_additional_rows=2)
    counts = [result[space.cell_id(vertex)] for vertex in vertices]
    assert counts[8] == 1 and sum(counts) == 11
    assert all(sum(Fraction(1, 4 * counts[i]) for i in row) <= target for row in supports)


def test_one_row_robust_witness_precedes_proportional_block_cut(monkeypatch):
    def unexpected(*args):
        raise AssertionError("The first bounded round has already certified a one-row optimum.")

    monkeypatch.setattr(sampling, "_minimum_proportional_bipartite_counts", unexpected)
    profiles = [((0, Fraction(2)), (1, Fraction(1)), (2, Fraction(1) - Fraction(i, 1000))) for i in range(100)]
    profiles.append(((0, Fraction(2)), (1, Fraction(1)), (3, Fraction(1))))
    result = sampling._minimum_robust_component_with_allowance(profiles, [1] * 4, Fraction(3), 100_000)
    assert result == (2, 1, 1, 1)


def test_small_bounded_robust_witness_precedes_proportional_block_cut(monkeypatch):
    def unexpected(*args):
        raise AssertionError("The bounded search already certifies the optimum.")

    monkeypatch.setattr(sampling, "_minimum_proportional_bipartite_counts", unexpected)
    profiles = [tuple((face, Fraction(1, 4)) for face in (0, 1, 2 * i, 2 * i + 1)) for i in range(1, 101)]
    floors = [1] * 202
    counts = sampling._minimum_robust_component_with_allowance(profiles, floors, Fraction(17, 24), 1000)
    assert sum(counts) == sum(floors) + 3


def test_proportional_block_cut_can_finish_after_the_shallow_search_reaches_its_limit(monkeypatch):
    from torch_bsf import _robust_risk_budget

    monkeypatch.setattr(_robust_risk_budget, "_BOUNDED_PROFILE_WORK_LIMIT", 1)
    profiles = [
        tuple((face, Fraction(1, 4)) for face in (2 * i, 2 * i + 1, 2 * j, 2 * j + 1))
        for i, j in ((0, 1), (1, 2), (2, 3), (3, 0))
    ]
    result = sampling._minimum_robust_component_with_allowance(profiles, [1] * 8, Fraction(7, 8), 2)
    assert sum(result) == 10
    assert all(sum(cost / result[i] for i, cost in profile) <= Fraction(7, 8) for profile in profiles)
    monkeypatch.setattr(sampling, "_BOUNDED_PROFILE_WORK_LIMIT", 1)
    with pytest.raises(ValueError, match="bounded robust target search exceeds its work limit"):
        sampling._minimum_robust_component_with_allowance(profiles, [1] * 8, Fraction(7, 8), 2)


def test_one_row_proportional_block_cover_uses_matching_with_a_large_cap(monkeypatch):
    def unexpected(*args, **kwargs):
        raise AssertionError("Matching provides the budget without a threshold cut.")

    monkeypatch.setattr(sampling, "_minimum_proportional_threshold_cut", unexpected)
    profiles = [
        tuple((face, Fraction(1, 4)) for face in (2 * i, 2 * i + 1, 2 * j, 2 * j + 1)) for i in range(3) for j in range(3, 8)
    ]
    solve = sampling._minimum_proportional_bipartite_counts
    assert solve(profiles, [1] * 16, Fraction(7, 8), 18) is None
    counts = solve(profiles, [1] * 16, Fraction(7, 8), 10**100)
    assert counts is not None and sum(counts) == 19
    assert all(sum(cost / counts[i] for i, cost in profile) <= Fraction(7, 8) for profile in profiles)


def test_proportional_block_cut_retains_unary_constraints_and_distinct_floors():
    one = Fraction(1)
    profiles = [((0, one), (1, one)), ((0, one), (1, one), (2, one))]
    solve = sampling._minimum_proportional_bipartite_counts
    assert solve(profiles, [1, 1, 1, 4], one, 7) is None
    assert solve(profiles, [1, 1, 1, 4], one, 8) is None
    result = solve(profiles, [1, 1, 1, 4], one, 13)
    assert result == [3, 3, 3, 4]


def test_bounded_cut_fallback_keeps_the_budget_error_for_two_face_profiles(monkeypatch):
    from torch_bsf import _robust_risk_budget

    def unexpected(*args):
        raise AssertionError("Weighted pair profiles use the existing two-face paths.")

    monkeypatch.setattr(_robust_risk_budget, "_BOUNDED_PROFILE_WORK_LIMIT", 0)
    monkeypatch.setattr(sampling, "_minimum_proportional_bipartite_counts", unexpected)
    profiles = [((0, Fraction(1)), (1, Fraction(1)))]
    with pytest.raises(ValueError, match="bounded robust target search exceeds its work limit"):
        sampling._bounded_counts_with_proportional_cut(profiles, [1, 1], Fraction(1), 2, None)


def test_proportional_block_cut_checks_caps_and_exhaustion_before_search(monkeypatch):
    one = Fraction(1)
    profiles = [((0, one), (1, one), (2, one)), ((2, one), (3, one), (4, one))]
    floors = [1] * 5
    solve = sampling._minimum_proportional_bipartite_counts
    assert solve(profiles, floors, one, 5) is None
    assert solve(profiles, floors, Fraction(3), 5) == floors
    monkeypatch.setattr(sampling, "_BOUNDED_PROFILE_WORK_LIMIT", 1)
    with pytest.raises(sampling._RobustSpecializationUnavailable, match="block cut exceeds"):
        solve(profiles, floors, one, 20)


def test_two_row_proportional_block_cover_handles_an_odd_cycle(monkeypatch):
    from torch_bsf import _robust_risk_budget

    monkeypatch.setattr(_robust_risk_budget, "_BOUNDED_PROFILE_WORK_LIMIT", 1)
    domain = SimploidalSet()
    vertices = [domain.add_vertex() for _ in range(6)]
    space = BezierSpace.on_set(domain, degree=1)
    supports = [(2 * i, 2 * i + 1, 2 * j, 2 * j + 1) for i, j in ((0, 1), (1, 2), (2, 0))]
    profiles = [{vertices[i]: 1 for i in row} for row in supports]
    target = Fraction(4, 5)
    solve = sampling.minimum_robust_skeleton_risk_counts
    with pytest.raises(ValueError, match="max_additional_rows"):
        solve(space, target, profiles, max_additional_rows=2)
    counts = solve(space, target, profiles, max_additional_rows=3)
    assert sum(counts.values()) == 9
    assert all(sum(Fraction(1, 4 * counts[space.cell_id(vertices[i])]) for i in row) <= target for row in supports)


def test_two_row_block_cover_checks_both_solo_thresholds():
    from torch_bsf._robust_bipartite_budget import _minimum_two_row_block_cover

    half = Fraction(1, 2)
    links = [[(1, half, half)], [(0, half, half)]]

    def score(index, count):
        return Fraction(1, count)

    args = links, [1, 1], score
    assert _minimum_two_row_block_cover(*args, Fraction(1), lambda _: None) == (1, 1)
    assert _minimum_two_row_block_cover(*args, Fraction(3, 4), lambda _: None) is None
    assert _minimum_two_row_block_cover(*args, Fraction(3, 5), lambda _: None) is None


def test_nonbipartite_proportional_blocks_decline_non_sum_thresholds():
    quarter = Fraction(1, 4)
    profiles = [tuple((face, quarter) for face in (2 * i, 2 * i + 1, 2 * j, 2 * j + 1)) for i, j in ((0, 1), (1, 2), (2, 0))]
    with pytest.raises(sampling._NonBipartiteSupport):
        sampling._minimum_proportional_bipartite_counts(profiles, [1] * 6, Fraction(7, 10), 12)


@pytest.mark.parametrize(("demands", "expected"), [((1, 1, 1), 2), ((1, 1, 2), 2), ((1, 2, 2), 3)])
def test_mixed_chart_block_demands_on_an_odd_cycle(demands, expected):
    # At a block subtotal of 2, 3, or 4 the reciprocal sums are 2, 3/2, and 1.
    # With target 1, cost 2/7 gives demand one and cost 1/3 gives demand two.
    pairs = ((0, 1), (1, 2), (0, 2))
    profiles = [
        tuple((face, Fraction(2, 7) if demand == 1 else Fraction(1, 3)) for face in (2 * i, 2 * i + 1, 2 * j, 2 * j + 1))
        for (i, j), demand in zip(pairs, demands, strict=True)
    ]
    solve = sampling._minimum_proportional_bipartite_counts
    assert solve(profiles, [1] * 6, Fraction(1), 5 + expected) is None
    counts = solve(profiles, [1] * 6, Fraction(1), 6 + expected)
    assert counts is not None
    assert sum(counts) == 6 + expected
    assert all(sum(cost / counts[i] for i, cost in profile) <= 1 for profile in profiles)


def test_mixed_block_cover_keeps_the_floors_when_charts_already_suffice():
    from torch_bsf._robust_bipartite_budget import _minimum_mixed_row_block_cover

    half = Fraction(1, 2)
    links = [[(1, half, half)], [(0, half, half)]]

    def score(_, count):
        return Fraction(1, count)

    assert _minimum_mixed_row_block_cover(links, [2, 2], score, half, lambda _: None) == (2, 2)


def test_public_robust_sampling_with_mixed_odd_cycle_block_demands(monkeypatch):
    from torch_bsf import _robust_risk_budget

    monkeypatch.setattr(_robust_risk_budget, "_BOUNDED_PROFILE_WORK_LIMIT", 1)
    domain = SimploidalSet()
    common, b0, b1, c0, c1 = [domain.add_vertex() for _ in range(5)]
    space = BezierSpace.on_set(domain, degree=1)
    weights = (
        {common: 5 / 16, b0: 11 / 32, b1: 11 / 32},
        {common: 5 / 16, c0: 11 / 32, c1: 11 / 32},
        {v: 0.25 for v in (b0, b1, c0, c1)},
    )
    target = Fraction(55, 64)
    solve = sampling.minimum_robust_skeleton_risk_counts
    with pytest.raises(ValueError, match="max_additional_rows"):
        solve(space, target, weights, max_additional_rows=1)
    counts = solve(space, target, weights, max_additional_rows=2)
    assert sum(counts.values()) == 7
    assert all(sum(mass / counts[space.cell_id(v)] for v, mass in chart.items()) <= target for chart in weights)


def test_public_robust_sampling_with_a_three_row_demand_on_every_edge(monkeypatch):
    from torch_bsf import _robust_risk_budget

    monkeypatch.setattr(_robust_risk_budget, "_BOUNDED_PROFILE_WORK_LIMIT", 1)
    domain = SimploidalSet()
    blocks = [[domain.add_vertex() for _ in range(4)] for _ in range(3)]
    space = BezierSpace.on_set(domain, degree=1)
    weights = [{vertex: 0.125 for vertex in (*blocks[i], *blocks[j])} for i, j in ((0, 1), (1, 2), (0, 2))]
    target = Fraction(13, 16)
    solve = sampling.minimum_robust_skeleton_risk_counts
    with pytest.raises(ValueError, match="max_additional_rows"):
        solve(space, target, weights, max_additional_rows=4)
    counts = solve(space, target, weights, max_additional_rows=5)
    assert sum(counts.values()) == 17
    assert all(sum(Fraction(1, 8 * counts[space.cell_id(v)]) for v in chart) <= target for chart in weights)


def test_pair_row_sum_demand_rejects_an_endpoint_that_cannot_meet_the_first_total():
    from torch_bsf._robust_bipartite_budget import _pair_row_sum_demand

    def pair_risk(x, y):
        return Fraction(1, 1 + x) + Fraction(1, 1 + y)

    assert _pair_row_sum_demand(pair_risk, Fraction(1)) is None
    assert _pair_row_sum_demand(pair_risk, Fraction(1, 10)) is None


def test_asymmetric_proportional_block_cut_uses_one_arc_per_chart(monkeypatch):
    from torch_bsf import _robust_cut_budget

    cut = _robust_cut_budget._minimum_threshold_cut_from_arcs

    def check_arcs(labels, left, requirements, implications, spend):
        assert implications == 4
        return cut(labels, left, requirements, implications, spend)

    monkeypatch.setattr(_robust_cut_budget, "_minimum_threshold_cut_from_arcs", check_arcs)
    half = Fraction(1, 2)
    profiles = [((0, half), (1, half), (2, Fraction(3)))]
    profiles.extend(((0, half), (1, half), (i, Fraction(11, 4))) for i in range(3, 6))
    solve = sampling._minimum_proportional_bipartite_counts
    assert solve(profiles, [1] * 6, Fraction(13, 4), 8) is None
    assert solve(profiles, [1] * 6, Fraction(13, 4), 9) == [2, 2, 2, 1, 1, 1]


def test_asymmetric_cut_checks_all_candidates_before_inverting_requirements():
    from torch_bsf._robust_cut_budget import _minimum_asymmetric_block_cut

    one, three = Fraction(1), Fraction(3)
    links = [[(1, three, one), (2, three, three)], [(0, one, three)], [(0, three, three)]]

    def score(index, count):
        return Fraction(1, count)

    def unexpected(*args):
        raise AssertionError("The second chart blocks the asymmetric representation.")

    assert (
        _minimum_asymmetric_block_cut(links, [1] * 3, [4] * 3, {0}, score, unexpected, Fraction(13, 4), lambda _: None) is None
    )


def test_asymmetric_cut_preserves_the_general_cut_budget_after_probe_exhaustion(monkeypatch):
    from torch_bsf import _robust_cut_budget

    def exhaust(links, floors, caps, left, score, required, target, spend):
        spend(spend.remaining + 1)

    monkeypatch.setattr(_robust_cut_budget, "_minimum_asymmetric_block_cut", exhaust)
    half = Fraction(1, 2)
    profiles = [((0, half), (1, half), (2, Fraction(3)))]
    profiles.extend(((0, half), (1, half), (i, Fraction(11, 4))) for i in range(3, 6))
    result = sampling._minimum_proportional_bipartite_counts(profiles, [1] * 6, Fraction(13, 4), 9)
    assert result == [2, 2, 2, 1, 1, 1]


def test_proportional_block_cut_ignores_a_chart_already_feasible_at_the_floors():
    one = Fraction(1)
    profiles = [
        ((0, Fraction(1, 8)), (1, Fraction(1, 8)), (3, Fraction(1, 4))),
        ((0, one), (1, one), (2, one)),
    ]
    target = Fraction(3, 2)
    counts = sampling._minimum_proportional_bipartite_counts(profiles, [1] * 4, target, 10)
    assert counts == [2, 2, 2, 1]


def test_proportional_block_cut_clamps_oversized_caps_to_a_feasible_budget(monkeypatch):
    solve_cut = sampling._minimum_proportional_cut_totals

    def cut(links, minima, costs, floors, caps, target, spend):
        assert caps == [10] * 4
        return solve_cut(links, minima, costs, floors, caps, target, spend)

    monkeypatch.setattr(sampling, "_minimum_proportional_cut_totals", cut)
    profiles = [
        tuple((face, Fraction(1, 4)) for face in (2 * i, 2 * i + 1, 2 * j, 2 * j + 1))
        for i, j in ((0, 1), (1, 2), (2, 3), (3, 0))
    ]
    target = Fraction(3, 4)
    counts = sampling._minimum_proportional_bipartite_counts(profiles, [1] * 8, target, 10**1000)
    assert counts is not None and sum(counts) == 12
    assert all(sum(cost / counts[i] for i, cost in row) <= target for row in profiles)


def test_proportional_block_cut_rejects_charts_using_three_recovered_blocks():
    one = Fraction(1)
    profiles = [
        ((0, one), (1, one), (2, one), (3, one)),
        ((0, one), (1, one), (4, one)),
        ((2, one), (5, one)),
        ((3, one), (6, one)),
    ]
    with pytest.raises(sampling._RobustSpecializationUnavailable):
        sampling._minimum_proportional_bipartite_counts(profiles, [1] * 7, one, 15)


def test_robust_target_uses_bounded_exact_search_for_nonbipartite_profiles(monkeypatch):
    from torch_bsf.sampling import minimum_robust_skeleton_risk_counts

    domain = SimploidalSet()
    vertices = [domain.add_vertex() for _ in range(5)]
    space = BezierSpace.on_set(domain, degree=1)
    edges = [(u, (u + 1) % len(vertices)) for u in range(len(vertices))]
    profiles = [{vertices[u]: 1, vertices[v]: 1} for u, v in edges]
    result = minimum_robust_skeleton_risk_counts(space, Fraction(3, 4), profiles)
    counts = [result[space.cell_id(vertex)] for vertex in vertices]
    assert sum(counts) == 8
    assert all(counts[u] + counts[v] >= 3 for u, v in edges)
    monkeypatch.setattr("torch_bsf._robust_cover._COVER_WORK_LIMIT", 0)
    with pytest.raises(ValueError, match="exceeds the work limit"):
        minimum_robust_skeleton_risk_counts(space, Fraction(3, 4), profiles)


def test_robust_target_perfect_matching_supports_smaller_targets():
    from torch_bsf.sampling import minimum_robust_skeleton_risk_counts

    domain = SimploidalSet()
    vertices = [domain.add_vertex() for _ in range(5)]
    space = BezierSpace.on_set(domain, degree=1)
    edges = [(0, 1), (1, 2), (2, 3), (3, 0)]
    profiles = [{vertices[u]: 1, vertices[v]: 1} for u, v in edges]
    target = Fraction(7, 12)
    result = minimum_robust_skeleton_risk_counts(space, target, profiles)
    assert sum(result.values()) == 9

    denominator = 10**65 + 7
    large = minimum_robust_skeleton_risk_counts(space, Fraction(1, denominator), profiles)
    assert sum(large.values()) == 4 * denominator + 1
    assert sum(minimum_robust_skeleton_risk_counts(space, target, profiles[:2]).values()) == 8
    with pytest.raises(ValueError, match="requires a bipartite graph"):
        minimum_robust_skeleton_risk_counts(space, target, [*profiles, {vertices[0]: 1, vertices[2]: 1}])


def test_robust_target_cut_handles_unmatched_bipartite_faces(monkeypatch):
    from torch_bsf.sampling import minimum_robust_skeleton_risk_counts

    domain = SimploidalSet()
    vertices = [domain.add_vertex() for _ in range(9)]
    space = BezierSpace.on_set(domain, degree=1)
    profiles = [{vertices[0]: 1, vertices[leaf]: 1} for leaf in range(1, 8)]
    target = Fraction(3, 5)
    result = minimum_robust_skeleton_risk_counts(space, target, profiles)
    assert tuple(result[space.cell_id(vertex)] for vertex in vertices) == (5,) + (1,) * 8
    with pytest.raises(ValueError, match="exceeds the label limit"):
        minimum_robust_skeleton_risk_counts(space, Fraction(1, 10**50), profiles)
    monkeypatch.setattr("torch_bsf._robust_cut_budget._CUT_SEARCH_LIMIT", 0)
    with pytest.raises(ValueError, match="exceeds the work limit"):
        minimum_robust_skeleton_risk_counts(space, target, profiles)


def test_robust_target_supports_weighted_pairs_and_single_face_profiles():
    from torch_bsf.sampling import minimum_robust_skeleton_risk_counts

    domain = SimploidalSet()
    vertices = [domain.add_vertex() for _ in range(9)]
    space = BezierSpace.on_set(domain, degree=1)
    profiles = [{vertices[0]: 3, vertices[leaf]: 1} for leaf in range(1, 8)]
    result = minimum_robust_skeleton_risk_counts(space, Fraction(1, 2), profiles)
    assert tuple(result[space.cell_id(vertex)] for vertex in vertices) == (3,) + (1,) * 8
    unary = minimum_robust_skeleton_risk_counts(space, Fraction(1, 2), [*profiles, {vertices[1]: 1}])
    assert tuple(unary[space.cell_id(vertex)] for vertex in vertices) == (3, 2) + (1,) * 7
    with pytest.raises(ValueError, match="Weighted pair profiles require a bipartite"):
        minimum_robust_skeleton_risk_counts(space, Fraction(1, 2), [*profiles, {vertices[1]: 1, vertices[2]: 1}])


def test_robust_target_accepts_individual_thresholds_on_a_weighted_odd_cycle():
    domain = SimploidalSet()
    vertices = [domain.add_vertex() for _ in range(3)]
    space = BezierSpace.on_set(domain, degree=1)
    profiles = [{vertices[i]: 3, vertices[(i + 1) % 3]: 1} for i in range(3)]
    targets = (Fraction(7, 8), Fraction(15, 16), Fraction(9, 10))
    counts = sampling.minimum_robust_skeleton_risk_counts(space, targets, profiles)
    assert sum(counts.values()) == 5
    for i, target in enumerate(targets):
        first = counts[space.cell_id(vertices[i])]
        second = counts[space.cell_id(vertices[(i + 1) % 3])]
        assert Fraction(3, 4 * first) + Fraction(1, 4 * second) <= target
    assert sum(sampling.minimum_robust_skeleton_risk_counts(space, (*targets[:2], 1), profiles).values()) == 4
    with pytest.raises(ValueError, match="one risk target per"):
        sampling.minimum_robust_skeleton_risk_counts(space, targets[:2], profiles)


def test_robust_weighted_pair_cover_handles_unequal_floors():
    from torch_bsf._robust_bipartite_budget import _minimum_edge_profile_robust_counts

    floors = (2, 3, 4)
    pair_profiles = [
        tuple((i, Fraction(floors[i] * (floors[i] + 1), floors[left] + floors[right] + 1)) for i in (left, right))
        for left, right in ((0, 1), (1, 2), (0, 2))
    ]
    actual = _minimum_edge_profile_robust_counts(pair_profiles, floors, Fraction(1))
    assert sum(actual) == sum(floors) + 2
    assert all(sum(cost / actual[i] for i, cost in profile) <= 1 for profile in pair_profiles)


def test_robust_target_with_an_explicit_allowance_handles_general_supports(monkeypatch):
    domain = SimploidalSet()
    vertices = [domain.add_vertex() for _ in range(5)]
    space = BezierSpace.on_set(domain, degree=1)
    supports = ((0, 1, 2), (1, 2, 3), (0, 2, 4))
    profiles = [dict.fromkeys((vertices[i] for i in support), 1) for support in supports]
    target = Fraction(2, 3)
    counts = sampling.minimum_robust_skeleton_risk_counts(space, target, profiles, max_additional_rows=3)
    assert sum(counts.values()) == 8
    assert all(sum(Fraction(1, 3 * counts[space.cell_id(vertices[i])]) for i in support) <= target for support in supports)
    with pytest.raises(ValueError, match="within max_additional_rows"):
        sampling.minimum_robust_skeleton_risk_counts(space, target, profiles, max_additional_rows=2)
    monkeypatch.setattr("torch_bsf._robust_risk_budget._BOUNDED_PROFILE_WORK_LIMIT", 0)
    with pytest.raises(ValueError, match="bounded robust target search exceeds"):
        sampling.minimum_robust_skeleton_risk_counts(space, target, profiles, max_additional_rows=3)


def test_individual_targets_keep_the_perfect_matching_shortcut():
    domain = SimploidalSet()
    vertices = [domain.add_vertex() for _ in range(5)]
    space = BezierSpace.on_set(domain, degree=1)
    path_profiles = [{vertices[i]: 1, vertices[i + 1]: 1} for i in range(3)]
    point = {vertices[-1]: 1}
    scale = 10**8
    tiny = Fraction(1, scale)
    first = sampling.minimum_robust_skeleton_risk_counts(space, (1, tiny, tiny, tiny), [point, *path_profiles])
    last = sampling.minimum_robust_skeleton_risk_counts(space, (tiny, tiny, tiny, 1), [*path_profiles, point])
    assert first == last
    assert sum(first.values()) == 4 * scale + 1


def test_bounded_single_profile_does_not_depend_on_weight_order():
    domain = SimploidalSet()
    vertices = [domain.add_vertex() for _ in range(30)]
    space = BezierSpace.on_set(domain, degree=1)
    for vertex in (vertices[0], vertices[-1]):
        weights = dict.fromkeys(vertices, 1)
        weights[vertex] = 10000
        counts = sampling.minimum_robust_skeleton_risk_counts(space, Fraction(1, 5), [weights], max_additional_rows=5)
        assert sum(counts.values()) == 35
        assert counts[space.cell_id(vertex)] == 6


def test_robust_target_compresses_large_label_plateaus():
    from torch_bsf.sampling import minimum_robust_skeleton_risk_counts

    domain = SimploidalSet()
    vertices = [domain.add_vertex() for _ in range(4)]
    space = BezierSpace.on_set(domain, degree=1)
    scale = 1 << 17
    epsilon = 1 / scale**3
    weights = [{vertices[0]: 1 - epsilon, leaf: epsilon} for leaf in vertices[1:]]
    budget = minimum_robust_skeleton_risk_counts(space, Fraction(1, scale), weights)
    assert tuple(budget[space.cell_id(vertex)] for vertex in vertices) == (scale + 1, 1, 1, 1)


def test_robust_cover_combines_disconnected_odd_components():
    from torch_bsf._robust_cover import _minimum_bounded_evaluation_counts

    edges = [(3 * i + u, 3 * i + v) for i in range(16) for u, v in ((0, 1), (0, 2), (1, 2))]
    counts = _minimum_bounded_evaluation_counts(48, edges)
    assert sum(counts) == 80
    assert all(counts[u] + counts[v] >= 3 for u, v in edges)


def test_robust_target_hits_overlapping_interval_profiles_with_one_extra_row():
    from torch_bsf.sampling import minimum_robust_skeleton_risk_counts

    domain = SimploidalSet()
    vertices = [domain.add_vertex() for _ in range(7)]
    space = BezierSpace.on_set(domain, degree=1)
    profiles = [dict.fromkeys(vertices[:4], 1), dict.fromkeys(vertices[3:], 1)]
    result = minimum_robust_skeleton_risk_counts(space, Fraction(7, 8), profiles)
    assert tuple(result[space.cell_id(vertex)] for vertex in vertices) == (1, 1, 1, 2, 1, 1, 1)


def test_sample_skeleton_with_counts_uses_robust_witness_in_fitting_order():
    from torch_bsf.sampling import minimum_robust_skeleton_risk_counts, sample_skeleton_with_counts

    domain = SimploidalSet()
    vertices = [domain.add_vertex() for _ in range(4)]
    space = BezierSpace.on_set(domain, degree=1)
    profiles = [{vertices[0]: 1, vertex: 1} for vertex in vertices[1:]]
    counts = minimum_robust_skeleton_risk_counts(space, Fraction(3, 5), profiles)
    points = sample_skeleton_with_counts(space, dict(reversed(tuple(counts.items()))), method="lattice")
    assert points.cell_ids.tolist() == [cid for cid, count in counts.items() for _ in range(count)]


def test_sample_skeleton_with_counts_validates_bare_control_floors():
    from torch_bsf.sampling import sample_skeleton_with_counts

    space = BezierSpace.simplex(1, degree=3)
    counts = {(0,): 2, (1,): 3, (0, 1): 4}
    points = sample_skeleton_with_counts(space, counts, method="sobol", seed=7)
    expected = Counter({(True, False): 2, (False, True): 3, (True, True): 4})
    assert Counter(tuple(row) for row in (points.parameters > 0).tolist()) == expected
    with pytest.raises(ValueError, match="exactly the active"):
        sample_skeleton_with_counts(space, {(0,): 2})
    with pytest.raises(ValueError, match="integer >= 2"):
        sample_skeleton_with_counts(space, {**counts, (0, 1): 1})


def test_robust_target_uses_independent_budgets_on_disjoint_supports():
    from torch_bsf.sampling import minimum_robust_skeleton_risk_counts

    domain = SimploidalSet()
    vertices = [domain.add_vertex() for _ in range(9)]
    space = BezierSpace.on_set(domain, degree=1)
    first = dict.fromkeys(vertices[:4], 1)
    second = dict.fromkeys(vertices[4:8], 1)
    counts = minimum_robust_skeleton_risk_counts(space, Fraction(1, 2), [first, second, first])
    assert tuple(counts[space.cell_id(vertex)] for vertex in vertices) == (2,) * 8 + (1,)


def test_robust_target_conditions_on_one_shared_face(monkeypatch):
    from torch_bsf import sampling

    domain = SimploidalSet()
    vertices = [domain.add_vertex() for _ in range(7)]
    space = BezierSpace.on_set(domain, degree=1)
    profiles = [dict.fromkeys((vertices[i] for i in indices), 1) for indices in ((0, 1, 3, 5), (0, 2, 4, 6))]
    counts = sampling.minimum_robust_skeleton_risk_counts(space, Fraction(1, 2), profiles)
    assert tuple(counts[space.cell_id(vertex)] for vertex in vertices) == (2,) * 7
    monkeypatch.setattr(sampling, "_SHARED_ROBUST_WORK_LIMIT", 0)
    with pytest.raises(ValueError, match="shared-face robust target search exceeds"):
        sampling.minimum_robust_skeleton_risk_counts(space, Fraction(1, 2), profiles)


def test_robust_target_absorbs_a_unary_constraint_before_searching_shared_counts(monkeypatch):
    domain = SimploidalSet()
    vertices = [domain.add_vertex() for _ in range(4)]
    space = BezierSpace.on_set(domain, degree=1)
    bound = 2 * 10**60
    profiles = [dict.fromkeys(vertices, 1), {vertices[0]: 1}]
    monkeypatch.setattr(sampling, "_SHARED_ROBUST_WORK_LIMIT", 0)
    counts = sampling.minimum_robust_skeleton_risk_counts(space, Fraction(1, bound), profiles)
    assert tuple(counts.values()) == (bound,) * 4


def test_robust_target_prunes_a_dense_shared_count_interval():
    domain = SimploidalSet()
    shared, a, b, c, d = [domain.add_vertex() for _ in range(5)]
    space = BezierSpace.on_set(domain, degree=1)
    scale = 4 * 10**60
    profiles = [{shared: 2, a: 1, b: 1}, {shared: 2, c: 1, d: 1}]
    counts = sampling.minimum_robust_skeleton_risk_counts(space, Fraction(1, scale), profiles)
    assert counts[space.cell_id(shared)] == 3 * scale // 2
    assert all(counts[space.cell_id(vertex)] == 3 * scale // 4 for vertex in (a, b, c, d))


def test_robust_shared_count_bound_retains_binding_private_floors():
    scale = 10**60
    tiny = Fraction(1, scale**3)
    half = Fraction(1, 2)
    profiles = (((0, Fraction(1)), (1, tiny), (2, half)), ((0, Fraction(1)), (3, tiny), (4, half)))
    target = Fraction(1, scale) + tiny / scale
    assert sampling._minimum_shared_robust_counts(profiles, [1, scale, 1, scale, 1], target) == [
        2 * scale,
        scale,
        scale,
        scale,
        scale,
    ]


def test_robust_shared_count_scan_stops_on_its_lower_certificate():
    scale = 10**60
    cost = Fraction(1, 2) + Fraction(1, 8 * scale)
    profiles = (((0, Fraction(1)), (1, cost)), ((0, Fraction(1)), (2, cost)))
    counts = sampling._minimum_shared_robust_counts(profiles, [1, 1, 1], Fraction(1, scale))
    assert counts is not None
    assert sum(counts) == 4 * scale + 1


def test_robust_shared_face_can_meet_its_private_floors_after_a_unary_bound():
    domain = SimploidalSet()
    shared, a, b, c = [domain.add_vertex() for _ in range(4)]
    space = BezierSpace.on_set(domain, degree=1)
    costs = [{shared: 1}, {shared: 4, a: 2, b: 1, c: 1}]
    counts = sampling.minimum_robust_skeleton_risk_counts(space, Fraction(3, 4), costs)
    assert tuple(counts.values()) == (2, 1, 1, 1)


def test_robust_target_on_bare_and_addressable_positive_dimensional_spaces():
    bare = BezierSpace.simplex(1, degree=1)
    bare_counts = sampling.minimum_robust_skeleton_risk_counts(bare, Fraction(1, 4), [None])
    assert set(bare_counts) == {(0,), (1,)}
    assert sum(bare_counts.values()) == 6
    assert sum(Fraction(1, 3 * count) for count in bare_counts.values()) <= Fraction(1, 4)
    domain = SimploidalSet()
    edge = domain.add_simplex(1)
    vertex = edge.face(0, 0)
    space = BezierSpace.on_set(domain, degree=2)
    counts = sampling.minimum_robust_skeleton_risk_counts(space, Fraction(1, 2), [{vertex: 1}])
    assert sum(counts.values()) == 4
    assert counts[space.cell_id(vertex)] == 2
    assert len(sampling.sample_skeleton_with_counts(space, counts, method="lattice")) == 4
    incomplete = {face: n for face, n in counts.items() if face != space.cell_id(vertex)}
    with pytest.raises(ValueError, match="exactly the active skeleton faces"):
        sampling.sample_skeleton_with_counts(space, incomplete)


def test_robust_exact_budget_checks_graph_and_interval_boundaries(monkeypatch):
    from torch_bsf._robust_bipartite_budget import _minimum_bipartite_evaluation_counts
    from torch_bsf._robust_cover import _bounded_cover, _CoverWork
    from torch_bsf._robust_cut_budget import _minimum_weighted_bipartite_target_counts, _plateau_starts
    from torch_bsf._robust_risk_budget import _minimum_two_face_robust_counts

    half = Fraction(1, 2)
    assert _minimum_bipartite_evaluation_counts(4, [(0, 1), (1, 2), (2, 3), (0, 3)], Fraction(2, 3)) == (2,) * 4
    cycle = tuple(sorted((min(i, (i + 1) % 6), max(i, (i + 1) % 6)) for i in range(6)))
    assert _bounded_cover(cycle, 2, _CoverWork(100)) is None
    assert not list(_plateau_starts(20, 30, 1, 10, half, half, Fraction(1, 4)))
    assert _minimum_two_face_robust_counts([(Fraction(1), Fraction(4))], (1, 1), Fraction(1)) == (3, 6)
    monkeypatch.setattr("torch_bsf._robust_cut_budget._CUT_ARC_LIMIT", 0)
    profiles = [((0, half), (1, half)), ((0, half), (2, half))]
    with pytest.raises(ValueError, match="cut exceeds the label limit"):
        _minimum_weighted_bipartite_target_counts(profiles, [1, 1, 1], Fraction(3, 5))


def test_robust_target_uses_each_components_applicable_solver(monkeypatch):
    from torch_bsf.sampling import minimum_robust_skeleton_risk_counts

    domain = SimploidalSet()
    vertices = [domain.add_vertex() for _ in range(103)]
    space = BezierSpace.on_set(domain, degree=1)
    edges = [*(zip(range(99), range(1, 100), strict=True)), (100, 101), (101, 102), (100, 102)]
    profiles = [{vertices[u]: 1, vertices[v]: 1} for u, v in edges]
    monkeypatch.setattr("torch_bsf._robust_cover._COVER_WORK_LIMIT", 30)
    counts = minimum_robust_skeleton_risk_counts(space, Fraction(3, 4), profiles)
    assert sum(counts.values()) == 103 + 50 + 2
    assert all(counts[space.cell_id(vertices[u])] + counts[space.cell_id(vertices[v])] >= 3 for u, v in edges)


def test_robust_point_profile_normalizes_two_entries_without_a_dense_scan(monkeypatch):
    domain = SimploidalSet()
    left, right = domain.add_vertex(), domain.add_vertex()
    space = BezierSpace.on_set(domain, degree=1)
    left_id, right_id = space.cell_id(left), space.cell_id(right)

    def unexpected(*_):
        raise AssertionError("pair profiles need no dense reduction")

    monkeypatch.setattr(sampling, "_evaluation_probabilities", unexpected)
    aliased: dict[int | Simploid, float] = {left_id: 1, left: 2}
    counts = sampling.minimum_robust_skeleton_risk_counts(space, Fraction(1, 2), [aliased, {right: 1}])
    assert counts == {left_id: 2, right_id: 2}
    with pytest.raises(ValueError, match="positive sum"):
        sampling.minimum_robust_skeleton_risk_counts(space, Fraction(1, 2), [{left: 0}])
    with pytest.raises(ValueError, match="underflow"):
        sampling.minimum_robust_skeleton_risk_counts(space, Fraction(1, 2), [{left: 1e-320, right: 1}])


def test_robust_matcher_handles_a_long_alternating_path():
    from torch_bsf._robust_bipartite_budget import _matching_cover

    width = 2000
    left = list(range(width))
    neighbors = [[i + width, i + width + 1] if i + 1 < width else [width] for i in left]
    neighbors += [[] for _ in left]
    mate = [-1] * (2 * width)
    cover = _matching_cover(left, neighbors, mate)
    assert cover == set(left)
    assert all(mate[mate[i]] == i for i in range(2 * width))


def test_sample_skeleton_with_counts_accepts_integer_subclass_face_keys():
    from enum import IntEnum

    class Face(IntEnum):
        FIRST = 0
        SECOND = 1

    bare = BezierSpace.simplex(1, degree=1)
    points = sampling.sample_skeleton_with_counts(bare, {(Face.FIRST,): 1, (Face.SECOND,): 2}, method="lattice")
    assert len(points) == 3
    domain = SimploidalSet()
    domain.add_vertex()
    domain.add_vertex()
    space = BezierSpace.on_set(domain, degree=1)
    points = sampling.sample_skeleton_with_counts(space, {Face.FIRST: 1, Face.SECOND: 2}, method="lattice")
    assert points.cell_ids.tolist() == [0, 1, 1]
    with pytest.raises(ValueError, match="face identifiers"):
        sampling.sample_skeleton_with_counts(space, {0: 1, True: 2})


def test_box_robust_targets_match_exhaustive_weight_and_count_grids():
    from itertools import product

    from torch_bsf.sampling import minimum_box_robust_skeleton_risk_counts, sample_skeleton_with_counts

    domain = SimploidalSet()
    points = [domain.add_vertex() for _ in range(3)]
    space = BezierSpace.on_set(domain, degree=1)
    faces = [space.cell_id(point) for point in points]
    limits = [(1, 3), (0, 2), (0, 2)]
    bounds = {point: (Fraction(lo, 4), Fraction(hi, 4)) for point, (lo, hi) in zip(points, limits, strict=True)}
    weights = [row for row in product(*(range(lo, hi + 1) for lo, hi in limits)) if sum(row) == 4]

    def risk(counts):
        return max(sum(Fraction(mass, 4 * count) for mass, count in zip(row, counts, strict=True)) for row in weights)

    for target in (Fraction(3, 4), Fraction(1, 2), Fraction(2, 5)):
        counts = minimum_box_robust_skeleton_risk_counts(space, target, bounds, max_additional_rows=9)
        actual = tuple(counts[face] for face in faces)
        assert risk(actual) <= target
        assert sum(actual) == min(sum(row) for row in product(range(1, 11), repeat=3) if risk(row) <= target)
        sampled = sample_skeleton_with_counts(space, counts)
        assert Counter(sampled.cell_ids.tolist()) == counts
        with pytest.raises(ValueError, match="No box-constrained robust design"):
            minimum_box_robust_skeleton_risk_counts(space, target, bounds, max_additional_rows=sum(actual) - 4)


def test_box_robust_targets_handle_fixed_weights_and_invalid_inputs(monkeypatch):
    from torch_bsf.sampling import minimum_box_robust_skeleton_risk_counts

    domain = SimploidalSet()
    low, high = domain.add_vertex(), domain.add_vertex()
    space = BezierSpace.on_set(domain, degree=1)
    left, right = space.cell_id(low), space.cell_id(high)
    target = Fraction(1, 2)
    lower_fixed = {left: (Fraction(1, 4), 1), right: (Fraction(3, 4), 1)}
    upper_fixed = {left: (0, Fraction(1, 4)), right: (0, Fraction(3, 4))}
    for bounds in (lower_fixed, upper_fixed):
        result = minimum_box_robust_skeleton_risk_counts(space, target, bounds, max_additional_rows=2)
        assert sum(result.values()) == 4
        assert Fraction(1, 4 * result[left]) + Fraction(3, 4 * result[right]) == target
        assert minimum_box_robust_skeleton_risk_counts(space, 1, bounds, max_additional_rows=0) == {left: 1, right: 1}
        with pytest.raises(ValueError, match="No box-constrained robust design"):
            minimum_box_robust_skeleton_risk_counts(space, target, bounds, max_additional_rows=1)

    for invalid in (None, {left: (0, 1)}, {left: (0, 1), low: (0, 1), right: (0, 1)}):
        with pytest.raises(ValueError, match="one interval per point"):
            minimum_box_robust_skeleton_risk_counts(space, target, invalid, max_additional_rows=2)  # type: ignore[arg-type]
    for interval in ((True, 1), (0, float("inf")), (0.75, 0.25), (0,), (0, 1.25)):
        with pytest.raises(ValueError, match="lower <= upper"):
            minimum_box_robust_skeleton_risk_counts(space, target, {left: interval, right: (0, 1)}, max_additional_rows=2)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="probability vector"):
        minimum_box_robust_skeleton_risk_counts(space, target, {left: (0, 0), right: (0, 0)}, max_additional_rows=2)
    with pytest.raises(ValueError, match="disjoint point cells"):
        minimum_box_robust_skeleton_risk_counts(BezierSpace.simplex(1, degree=1), target, {}, max_additional_rows=2)

    point_masses = {left: (0, 1), right: (0, 1)}
    large = 10**50
    result = minimum_box_robust_skeleton_risk_counts(
        space, Fraction(1, large), point_masses, max_additional_rows=2 * (large - 1)
    )
    assert result == {left: large, right: large}
    with pytest.raises(ValueError, match="No box-constrained robust design"):
        minimum_box_robust_skeleton_risk_counts(space, Fraction(1, large), point_masses, max_additional_rows=2 * large - 3)

    three_points = SimploidalSet()
    a, b, c = [three_points.add_vertex() for _ in range(3)]
    three_space = BezierSpace.on_set(three_points, degree=1)
    variable_bounds = {a: (0, Fraction(3, 4)), b: (0, Fraction(7, 8)), c: (0, Fraction(1))}
    for limit in (1, 3):
        monkeypatch.setattr("torch_bsf._robust_box_weights._BOX_WEIGHT_WORK_LIMIT", limit)
        with pytest.raises(ValueError, match="exceeds its work limit"):
            minimum_box_robust_skeleton_risk_counts(three_space, Fraction(3, 4), variable_bounds, max_additional_rows=3)


def test_symmetric_box_robust_targets_resolve_huge_budgets_without_search(monkeypatch):
    from torch_bsf.sampling import minimum_box_robust_skeleton_risk_counts

    domain = SimploidalSet()
    vertices = [domain.add_vertex() for _ in range(4)]
    space = BezierSpace.on_set(domain, degree=1)

    def unexpected_search(*args):
        raise AssertionError("Identical intervals should use the closed form.")

    monkeypatch.setattr("torch_bsf.sampling._minimum_box_point_counts", unexpected_search)
    base = 10**80
    cap = 4 * (base - 1)
    bounds = dict.fromkeys(vertices, (Fraction(1, 5), Fraction(1, 2)))
    exact = minimum_box_robust_skeleton_risk_counts(space, Fraction(1, base), bounds, max_additional_rows=cap)
    assert sorted(exact.values()) == [base] * 4

    target = Fraction(1, base + 1) + Fraction(3, 5 * base * (base + 1))
    counts = minimum_box_robust_skeleton_risk_counts(space, target, bounds, max_additional_rows=cap + 2)
    assert sorted(counts.values()) == [base, base, base + 1, base + 1]
    with pytest.raises(ValueError, match="No box-constrained robust design"):
        minimum_box_robust_skeleton_risk_counts(space, target, bounds, max_additional_rows=cap + 1)

    bounds = dict.fromkeys(vertices, (Fraction(0), Fraction(1, 2)))
    counts = minimum_box_robust_skeleton_risk_counts(space, target, bounds, max_additional_rows=cap + 3)
    assert sorted(counts.values()) == [base, base + 1, base + 1, base + 1]


def test_large_box_row_allowance_preserves_shallow_optimum():
    from torch_bsf.sampling import minimum_box_robust_skeleton_risk_counts

    domain = SimploidalSet()
    vertices = [domain.add_vertex() for _ in range(720)]
    space = BezierSpace.on_set(domain, degree=1)
    bounds = dict.fromkeys(vertices, (Fraction(0), 1))
    bounds[vertices[0]] = (Fraction(1, 2), 1)
    counts = minimum_box_robust_skeleton_risk_counts(space, Fraction(3, 4), bounds, max_additional_rows=720)
    assert sum(counts.values()) == 721 and counts[space.cell_id(vertices[0])] == 2


def test_two_point_boxes_use_the_exact_endpoint_constraints(monkeypatch):
    from torch_bsf.sampling import minimum_box_robust_skeleton_risk_counts

    domain = SimploidalSet()
    a, b = [domain.add_vertex() for _ in range(2)]
    space = BezierSpace.on_set(domain, degree=1)
    bounds = {a: (0, Fraction(1, 2)), b: (0, Fraction(3, 4))}

    def unexpected_threshold_search(*args):
        raise AssertionError("The two endpoints suffice to certify the two-point box.")

    monkeypatch.setattr("torch_bsf.sampling._minimum_box_point_counts", unexpected_threshold_search)
    target = Fraction(1, 1000)
    counts = minimum_box_robust_skeleton_risk_counts(space, target, bounds, max_additional_rows=1998)
    assert counts == {space.cell_id(a): 1000, space.cell_id(b): 1000}
    for cap in (100, 1997):
        with pytest.raises(ValueError, match="within max_additional_rows"):
            minimum_box_robust_skeleton_risk_counts(space, target, bounds, max_additional_rows=cap)


def test_box_weight_bounds_tighten_under_the_probability_constraint():
    from torch_bsf.sampling import minimum_box_robust_skeleton_risk_counts

    domain = SimploidalSet()
    points = [domain.add_vertex() for _ in range(3)]
    space = BezierSpace.on_set(domain, degree=1)
    half, quarter = Fraction(1, 2), Fraction(1, 4)
    implicit = dict(zip(points, ((half, half), (quarter, quarter), (Fraction(0), Fraction(1))), strict=True))
    explicit = dict(zip(points, ((half, half), (quarter, quarter), (quarter, quarter)), strict=True))
    target = Fraction(1, 1000)
    plan = minimum_box_robust_skeleton_risk_counts(space, target, implicit, max_additional_rows=2997)
    assert plan == minimum_box_robust_skeleton_risk_counts(space, target, explicit, max_additional_rows=2997)
    assert sum(plan.values()) == 2915


def test_uniform_weight_lower_bound_certifies_a_heterogeneous_point_box(monkeypatch):
    from torch_bsf.sampling import minimum_box_robust_skeleton_risk_counts

    domain = SimploidalSet()
    points = [domain.add_vertex() for _ in range(3)]
    space = BezierSpace.on_set(domain, degree=1)
    caps = (Fraction(1, 2), Fraction(3, 4), Fraction(1))
    bounds = {cell: (0, cap) for cell, cap in zip(points, caps, strict=True)}

    def unexpected_threshold(*args):
        raise AssertionError("The balanced witness attains the uniform-weight lower bound.")

    monkeypatch.setattr("torch_bsf._robust_box_weights._minimum_threshold_counts", unexpected_threshold)
    counts = minimum_box_robust_skeleton_risk_counts(space, Fraction(1, 500), bounds, max_additional_rows=1497)
    assert list(counts.values()) == [500] * 3
    with pytest.raises(ValueError, match="within max_additional_rows"):
        minimum_box_robust_skeleton_risk_counts(space, Fraction(1, 500), bounds, max_additional_rows=1496)


def test_zero_weight_points_stay_at_the_floor_and_preserve_two_point_dispatch(monkeypatch):
    from torch_bsf.sampling import minimum_box_robust_skeleton_risk_counts

    domain = SimploidalSet()
    a, b, ignored = [domain.add_vertex() for _ in range(3)]
    space = BezierSpace.on_set(domain, degree=1)
    bounds = {a: (0, Fraction(1, 2)), b: (0, Fraction(3, 4)), ignored: (0, Fraction(0))}

    def unexpected_threshold(*args):
        raise AssertionError("Only the two positively weighted cells need optimization.")

    monkeypatch.setattr("torch_bsf.sampling._minimum_box_point_counts", unexpected_threshold)
    counts = minimum_box_robust_skeleton_risk_counts(space, Fraction(1, 1000), bounds, max_additional_rows=1998)
    assert list(counts.values()) == [1000, 1000, 1]


def test_box_allowance_rejects_a_target_below_each_possible_inverse_count(monkeypatch):
    from torch_bsf.sampling import minimum_box_robust_skeleton_risk_counts

    domain = SimploidalSet()
    a, b, c = [domain.add_vertex() for _ in range(3)]
    space = BezierSpace.on_set(domain, degree=1)
    bounds = {a: (Fraction(1, 2), Fraction(3, 4)), b: (Fraction(0), Fraction(1, 2)), c: (Fraction(0), Fraction(1, 3))}

    def unexpected_threshold(*args):
        raise AssertionError("Every inverse count exceeds the target under this allowance.")

    monkeypatch.setattr("torch_bsf.sampling._minimum_box_point_counts", unexpected_threshold)
    with pytest.raises(ValueError, match="within max_additional_rows"):
        minimum_box_robust_skeleton_risk_counts(space, Fraction(1, 10000), bounds, max_additional_rows=9998)


def test_best_balanced_point_box_witness_attains_the_uniform_budget_bound(monkeypatch):
    from torch_bsf.sampling import minimum_box_robust_skeleton_risk_counts

    domain = SimploidalSet()
    points = [domain.add_vertex() for _ in range(3)]
    space = BezierSpace.on_set(domain, degree=1)
    caps = (Fraction(2, 5), Fraction(1, 2), Fraction(3, 5))
    bounds = {cell: (Fraction(1, 10), cap) for cell, cap in zip(points, caps, strict=True)}

    def unexpected_threshold(*args):
        raise AssertionError("The best balanced design meets the uniform lower bound.")

    monkeypatch.setattr("torch_bsf._robust_box_weights._minimum_threshold_counts", unexpected_threshold)
    counts = minimum_box_robust_skeleton_risk_counts(space, Fraction(2, 3999), bounds, max_additional_rows=5997)
    assert list(counts.values()) == [1999, 2000, 2000]
    with pytest.raises(ValueError, match="within max_additional_rows"):
        minimum_box_robust_skeleton_risk_counts(space, Fraction(2, 3999), bounds, max_additional_rows=5995)


def test_asymmetric_box_can_use_an_exact_certificate_from_one_weight_distribution(monkeypatch):
    from torch_bsf.sampling import minimum_box_robust_skeleton_risk_counts

    domain = SimploidalSet()
    a, b, c = [domain.add_vertex() for _ in range(3)]
    space = BezierSpace.on_set(domain, degree=1)
    bounds = {a: (Fraction(1, 2), Fraction(3, 4)), b: (Fraction(1, 8), Fraction(3, 8)), c: (Fraction(1, 8), Fraction(3, 8))}

    def unexpected_threshold(*args):
        raise AssertionError("The clipped weight distribution certifies this integer optimum.")

    monkeypatch.setattr("torch_bsf._robust_box_weights._minimum_threshold_counts", unexpected_threshold)
    counts = minimum_box_robust_skeleton_risk_counts(space, Fraction(1, 1000), bounds, max_additional_rows=2997)
    assert list(counts.values()) == [1207, 854, 854]


def test_box_lower_bound_combines_a_mandatory_count_and_uniform_pair(monkeypatch):
    from torch_bsf.sampling import minimum_box_robust_skeleton_risk_counts

    domain = SimploidalSet()
    a, b, c = [domain.add_vertex() for _ in range(3)]
    space = BezierSpace.on_set(domain, degree=1)
    caps = {a: (0, Fraction(1, 2)), b: (0, Fraction(3, 4)), c: (0, Fraction(1))}

    def unexpected_threshold(*args):
        raise AssertionError("A point mass and a uniform pair certify the count bound.")

    monkeypatch.setattr("torch_bsf._robust_box_weights._minimum_threshold_counts", unexpected_threshold)
    scale = 10**30
    target = Fraction(1, scale) - Fraction(1, 4 * scale * (scale + 1))
    counts = minimum_box_robust_skeleton_risk_counts(space, target, caps, max_additional_rows=3 * scale - 1)
    assert list(counts.values()) == [scale, scale + 1, scale + 1]
    with pytest.raises(ValueError, match="within max_additional_rows"):
        minimum_box_robust_skeleton_risk_counts(space, target, caps, max_additional_rows=3 * scale - 2)


def test_point_box_threshold_trials_start_at_the_mandatory_floors(monkeypatch):
    from torch_bsf._robust_box_weights import _point_threshold_trials

    lower = [Fraction(0)] * 3
    upper = [Fraction(1, 2), Fraction(3, 4), Fraction(1)]
    actual = []

    def record(_lower, _caps, floors, offset, threshold, target, extra, work):
        assert floors == [10, 12, 13]
        actual.append(threshold)
        return None, work

    monkeypatch.setattr("torch_bsf._robust_box_weights._minimum_threshold_counts", record)
    result, _ = _point_threshold_trials(lower, upper, [10, 12, 13], Fraction(1, 10), 1, 37, 1000)
    assert result is None
    assert actual == [Fraction(1, i) for i in (10, 11, 12, 13)]


def test_uniform_point_box_lower_bound_uses_the_exact_integer_inverse(monkeypatch):
    from torch_bsf.sampling import minimum_box_robust_skeleton_risk_counts

    domain = SimploidalSet()
    a, b, c = [domain.add_vertex() for _ in range(3)]
    space = BezierSpace.on_set(domain, degree=1)
    caps = {a: (0, Fraction(3, 8)), b: (0, Fraction(3, 8)), c: (0, Fraction(1, 2))}

    def unexpected_threshold(*args):
        raise AssertionError("The integer uniform-profile budget certifies the balanced witness.")

    monkeypatch.setattr("torch_bsf._robust_box_weights._minimum_threshold_counts", unexpected_threshold)
    scale = 10**50
    target = Fraction(3, 3 * scale + 1)
    counts = minimum_box_robust_skeleton_risk_counts(space, target, caps, max_additional_rows=3 * scale - 1)
    assert sorted(counts.values()) == [scale, scale + 1, scale + 1]
    with pytest.raises(ValueError, match="within max_additional_rows"):
        minimum_box_robust_skeleton_risk_counts(space, target, caps, max_additional_rows=3 * scale - 2)


def test_mandatory_point_threshold_trials_charge_work_and_keep_a_certified_candidate():
    from torch_bsf._robust_box_weights import _minimum_threshold_counts, _point_threshold_trials

    lower = [Fraction(0)] * 3
    caps = [Fraction(1, 2), Fraction(3, 4), Fraction(1)]
    floors = [2, 2, 2]
    target = Fraction(9, 20)
    counts, _ = _point_threshold_trials(lower, caps, floors, target, 2, 8, 1000)
    assert counts == [2, 3, 3]
    for work in (2, 3):
        with pytest.raises(ValueError, match="exceeds its work limit"):
            _minimum_threshold_counts(lower, caps, floors, Fraction(1, 3), Fraction(1, 3), target, 2, work)


@pytest.mark.parametrize(
    ("bounds", "target", "allowance", "expected"),
    (
        (((0, 4), (1, 3), (1, 3), (6, 7)), Fraction(1, 2), 2, None),
        (((0, 3), (1, 9), (0, 7), (3, 4), (0, 8)), Fraction(5, 12), 3, None),
        (((0, 1), (1, 5), (0, 9), (1, 11)), Fraction(3, 4), 11, (1, 1, 2, 2)),
    ),
)
def test_point_box_certificates_allow_fallback_and_reject_impossible_budgets(bounds, target, allowance, expected):
    from torch_bsf.sampling import minimum_box_robust_skeleton_risk_counts

    domain = SimploidalSet()
    points = [domain.add_vertex() for _ in bounds]
    space = BezierSpace.on_set(domain, degree=1)
    weights = {point: (Fraction(lo, 12), Fraction(hi, 12)) for point, (lo, hi) in zip(points, bounds, strict=True)}
    if expected is None:
        with pytest.raises(ValueError, match="within max_additional_rows"):
            minimum_box_robust_skeleton_risk_counts(space, target, weights, max_additional_rows=allowance)
    else:
        counts = minimum_box_robust_skeleton_risk_counts(space, target, weights, max_additional_rows=allowance)
        assert tuple(counts.values()) == expected


def test_wide_point_box_only_searches_thresholds_with_enough_capacity():
    from torch_bsf.sampling import minimum_box_robust_skeleton_risk_counts

    domain = SimploidalSet()
    points = [domain.add_vertex() for _ in range(1800)]
    space = BezierSpace.on_set(domain, degree=1)
    caps = dict.fromkeys(points, (0, Fraction(1, 900)))
    caps[points[0]] = (0, Fraction(1, 899))
    counts = minimum_box_robust_skeleton_risk_counts(space, Fraction(3, 4), caps, max_additional_rows=1350)
    assert sum(counts.values()) == 3150 and counts[space.cell_id(points[0])] == 2


def test_uniform_tie_eliminates_an_entire_budget_when_balanced_counts_fail(monkeypatch):
    from torch_bsf.sampling import minimum_box_robust_skeleton_risk_counts

    domain = SimploidalSet()
    a, b, c = [domain.add_vertex() for _ in range(3)]
    space = BezierSpace.on_set(domain, degree=1)
    caps = {a: (0, Fraction(1, 2)), b: (0, Fraction(1, 2)), c: (0, Fraction(3, 4))}

    def unexpected_threshold(*args):
        raise AssertionError("Exact equality for the uniform profile rules out all unbalanced counts.")

    monkeypatch.setattr("torch_bsf._robust_box_weights._minimum_threshold_counts", unexpected_threshold)
    scale = 10**40
    target = (2 * Fraction(1, scale) + Fraction(1, scale + 1)) / 3
    counts = minimum_box_robust_skeleton_risk_counts(space, target, caps, max_additional_rows=3 * scale - 1)
    assert sorted(counts.values()) == [scale, scale + 1, scale + 1]
    with pytest.raises(ValueError, match="within max_additional_rows"):
        minimum_box_robust_skeleton_risk_counts(space, target, caps, max_additional_rows=3 * scale - 2)


def test_box_targets_allocate_disjoint_multi_face_charts_exactly():
    from torch_bsf.sampling import minimum_box_robust_skeleton_risk_counts, sample_skeleton_with_counts

    domain = SimploidalSet()
    a, b = [domain.add_simplex(1) for _ in range(2)]
    ignored = domain.add_vertex()
    space = BezierSpace.on_set(domain, degree=2)
    charts = (a, b)
    bounds = {a: (Fraction(1, 6), Fraction(3, 4)), b: (Fraction(1, 4), Fraction(5, 6))}
    costs = [skeleton_risk_coefficients(space, allocation="cell", evaluation_weights={chart: 1.0}) for chart in charts]
    endpoints = (Fraction(1, 6), Fraction(3, 4))

    def worst(counts):
        per_chart = [sum(Fraction(mass) / counts[cid] for cid, mass in row.items()) for row in costs]
        return max(w * per_chart[0] + (1 - w) * per_chart[1] for w in endpoints)

    target = Fraction(1, 2)
    counts = minimum_box_robust_skeleton_risk_counts(space, target, bounds, max_additional_rows=15)
    assert sum(counts.values()) == 13 and worst(counts) <= target
    assert counts[space.cell_id(ignored)] == 1
    assert Counter(sample_skeleton_with_counts(space, counts).cell_ids.tolist()) == counts
    for increments in combinations_with_replacement(range(space.n_cells), 5):
        candidate = dict.fromkeys(counts, 1)
        for face in increments:
            candidate[face] += 1
        assert worst(candidate) > target
    with pytest.raises(ValueError, match="within max_additional_rows"):
        minimum_box_robust_skeleton_risk_counts(space, target, bounds, max_additional_rows=5)


def test_fixed_and_two_face_robust_inverses_use_the_shared_budget():
    from torch_bsf._robust_risk_budget import _minimum_two_face_robust_counts

    profile = ((0, Fraction(3)), (1, Fraction(1)))
    denied = sampling._endpoint_slice_charger(0)
    with pytest.raises(ValueError, match="bounded robust target search exceeds its work limit"):
        sampling._minimum_robust_component_with_allowance((profile,), [1, 1], Fraction(1, 10), 100, charge=denied)
    with pytest.raises(ValueError, match="bounded robust target search exceeds its work limit"):
        _minimum_two_face_robust_counts(
            [(Fraction(3), Fraction(1)), (Fraction(1), Fraction(3))],
            (1, 1),
            Fraction(1, 10),
            maximum_total=80,
            charge=sampling._endpoint_slice_charger(0),
        )


def test_symmetric_shared_chart_residue_search_respects_its_work_limit(monkeypatch):
    from torch_bsf import _robust_box_weights

    support = ((0, Fraction(2)),), [((i, Fraction(1)),) for i in (1, 2, 3)]
    floors = [1] * 4
    solve = _robust_box_weights._minimum_symmetric_shared_chart_counts
    solvers = sampling._minimum_risk_counts, sampling._minimum_target_risk_budget
    monkeypatch.setattr(_robust_box_weights, "_BOX_WEIGHT_WORK_LIMIT", 0)
    assert solve(support, floors, Fraction(0), Fraction(1, 2), Fraction(3), 100, *solvers) == floors
    with pytest.raises(ValueError, match="bounded robust target search exceeds its work limit"):
        solve(support, floors, Fraction(0), Fraction(1, 2), Fraction(1, 2), 100, *solvers)


def test_capped_duplicate_risk_profiles_reduce_to_two_chart_endpoints(monkeypatch):
    def unavailable(*args):
        raise sampling._RobustSpecializationUnavailable("The original separation needs a grouped inverse.")

    monkeypatch.setattr(sampling, "_minimum_separated_box_counts", unavailable)
    profiles = [tuple(enumerate(map(Fraction, row))) for row in ((1, 3), (1, 3), (3, 1), (3, 1))]
    lower = [Fraction(1, 8), Fraction(0), Fraction(0), Fraction(1, 8)]
    upper = [Fraction(1, 4), Fraction(1, 2), Fraction(1, 2), Fraction(1, 4)]
    n = 10**12
    args = profiles, [1, 1], lower, upper, Fraction(1, n)
    solve = sampling._minimum_overlapping_box_chart_counts
    assert solve(*args, 8 * n - 2, unrestricted=False) == [4 * n, 4 * n]
    assert solve(*args, 8 * n - 3, unrestricted=False) is None


def test_duplicates_expose_a_single_dominating_profile_in_an_unrestricted_box():
    domain = SimploidalSet()
    vertices = [domain.add_vertex() for _ in range(3)]
    charts = []
    for multiplicity in (1, 1, 2, 3):
        chart = domain.add_simplex(3 * multiplicity - 1)
        for i, corner in enumerate(chart.vertices()):
            domain.identify(vertices[i % 3], corner)
        charts.append(chart)
    space = BezierSpace.on_set(domain, degree=1)
    bounds = {chart: (0, Fraction(1, 2) if i == 1 else 1) for i, chart in enumerate(charts)}
    solve = sampling.minimum_box_robust_skeleton_risk_counts
    target = Fraction(1, 1000)
    assert solve(space, target, bounds, max_additional_rows=1497) == {space.cell_id(vertex): 500 for vertex in vertices}
    with pytest.raises(ValueError, match="within max_additional_rows"):
        solve(space, target, bounds, max_additional_rows=1496)


def test_duplicate_chart_aggregation_defers_generic_enumeration_until_after_separation(monkeypatch):
    domain = SimploidalSet()
    vertices = [domain.add_vertex() for _ in range(4)]
    charts = []
    for support in ((0, 1), (0, 1), (2, 3), (0, 1, 2, 3)):
        chart = domain.add_simplex(len(support) - 1)
        for i, corner in zip(support, chart.vertices(), strict=True):
            domain.identify(vertices[i], corner)
        charts.append(chart)
    space = BezierSpace.on_set(domain, degree=1)
    bounds = {chart: (0, Fraction(1, 2) if i == 1 else 1) for i, chart in enumerate(charts)}

    def unexpected(*args, **kwargs):
        raise AssertionError("The specialized probe leaves unsupported profiles to separation.")

    monkeypatch.setattr(sampling, "_minimum_bounded_robust_counts", unexpected)
    solve = sampling.minimum_box_robust_skeleton_risk_counts
    expected = {space.cell_id(vertex): 67 for vertex in vertices}
    assert solve(space, Fraction(1, 100), bounds, max_additional_rows=264) == expected


def test_capped_duplicate_stars_preserve_the_original_certifying_chart_order(monkeypatch):
    def unexpected(*args, **kwargs):
        raise AssertionError("The original capped chart order gives a single certifying cut.")

    monkeypatch.setattr(sampling, "_minimum_symmetric_shared_chart_counts", unexpected)
    size, n = 9, 10**12
    edges: list[tuple[tuple[int, Fraction], ...]] = [((0, Fraction(1)), (i, Fraction(1))) for i in range(1, size + 1)]
    profiles = edges * 2
    args = profiles, [1] * (size + 1), [Fraction(0)] * len(profiles), [Fraction(1, size)] * len(profiles)
    solve = sampling._minimum_overlapping_box_chart_counts
    target = Fraction(4, 3 * n)
    assert solve(*args, target, 12 * n - size - 1, unrestricted=False) == [3 * n] + [n] * size


@pytest.mark.parametrize("perturbed", [False, True])
def test_duplicate_chart_pairs_keep_an_original_certifying_interior_cut(monkeypatch, perturbed):
    def unexpected(*args, **kwargs):
        raise AssertionError("The original separation certifies the row budget.")

    monkeypatch.setattr(sampling, "_minimum_two_overlapping_box_chart_counts", unexpected)
    weight = Fraction(1234, 3001)
    difference = (Fraction(-5, 6), Fraction(1, 6), Fraction(4, 6))
    first = tuple((i, 1 + (1 - weight) * cost) for i, cost in enumerate(difference))
    second = tuple((i, 1 - weight * cost) for i, cost in enumerate(difference))
    lower = [Fraction(0)] * 3
    n = 10**75 if perturbed else 10**62
    upper = [weight + (Fraction(2, n) if perturbed else 0), Fraction(4, 5), Fraction(1, 3)]
    args = [first, second, first], [1] * 3, lower, upper, Fraction(3, n)
    solve = sampling._minimum_overlapping_box_chart_counts
    assert solve(*args, 3 * n - 3, unrestricted=False) == [n] * 3
    assert solve(*args, 3 * n - 4, unrestricted=False) is None


def test_unrestricted_duplicate_probe_shares_work_across_components(monkeypatch):
    charges = []

    def solve(profiles, floors, target, allowance, *, charge, allow_enumeration):
        assert not allow_enumeration
        charges.append(charge)
        charge(2)
        return [2] * len(floors)

    monkeypatch.setattr(sampling, "_BOUNDED_PROFILE_WORK_LIMIT", 3)
    monkeypatch.setattr(sampling, "_minimum_robust_component_with_allowance", solve)
    profiles: list[tuple[tuple[int, Fraction], ...]] = [
        ((0, Fraction(1)), (1, Fraction(1))),
        ((2, Fraction(1)), (3, Fraction(1))),
    ]
    inverse = sampling._try_unrestricted_duplicate_chart_counts
    assert inverse(profiles, [1] * 4, Fraction(1), 4) == (False, None)
    assert len(charges) == 2 and charges[0] is charges[1]


def test_grouped_chart_pairs_fold_single_face_endpoints_into_count_floors(monkeypatch):
    def unexpected(*args, **kwargs):
        raise AssertionError("A single-face score sets a row floor before the other endpoint is solved.")

    a = tuple((i, Fraction(c, 21)) for i, c in enumerate((1, 3, 6)))
    point = ((0, Fraction(1)),)
    profiles = [a, point, a]
    floor = [1] * 3
    lower = [Fraction(0)] * 3
    upper = [Fraction(1, 4), Fraction(1), Fraction(1, 2)]
    n = 10**62
    target = Fraction(1, n)
    args = profiles, floor, lower, upper, target
    expected = sampling._minimum_separated_box_counts(*args, 10 * n)
    assert expected is not None

    def unavailable(*args):
        raise sampling._RobustSpecializationUnavailable

    monkeypatch.setattr(sampling, "_minimum_separated_box_counts", unavailable)
    monkeypatch.setattr(sampling, "_minimum_box_endpoint_counts", unexpected)
    allowance = sum(expected) - sum(floor)
    solve = sampling._minimum_overlapping_box_chart_counts
    result = solve(*args, allowance, unrestricted=False)
    assert result is not None and sum(result) == sum(expected) and result[0] >= n
    assert solve(*args, allowance - 1, unrestricted=False) is None


def test_unrestricted_grouped_triangles_use_the_two_chart_endpoint_solver():
    domain = SimploidalSet()
    a, b = [domain.add_simplex(2) for _ in range(2)]
    for i in range(3):
        domain.identify(a.face(0, i), b.face(0, i))
    edge = a.face(0, 0)
    space = BezierSpace.on_set(domain, degree=2)
    n = 10**62
    solve = sampling.minimum_box_robust_skeleton_risk_counts
    target = Fraction(1, n)
    expected = solve(space, target, {a: (0, 1), edge: (0, 1)}, max_additional_rows=10 * n)
    split = {a: (0, Fraction(1, 2)), edge: (0, Fraction(1)), b: (0, Fraction(1, 2))}
    cap = sum(expected.values()) - len(expected)
    assert sum(solve(space, target, split, max_additional_rows=cap).values()) == sum(expected.values())
    with pytest.raises(ValueError, match="within max_additional_rows"):
        solve(space, target, split, max_additional_rows=cap - 1)


def test_grouped_chart_endpoints_only_allocate_on_active_fitting_faces(monkeypatch):
    original = sampling._minimum_box_endpoint_counts
    active = (2, 61, 1005)
    floors = [1] * 10_000
    floors[active[0]], floors[active[2]] = 2, 3

    def solve(profiles, minima, target, allowance, *, charge):
        assert minima == [2, 1, 3]
        assert charge is not None
        return original(profiles, minima, target, allowance, charge=charge)

    def unavailable(*args):
        raise sampling._RobustSpecializationUnavailable

    monkeypatch.setattr(sampling, "_minimum_separated_box_counts", unavailable)
    monkeypatch.setattr(sampling, "_minimum_box_endpoint_counts", solve)
    first = tuple((i, Fraction(c)) for i, c in zip(active, (1, 3, 2), strict=True))
    second = tuple((i, Fraction(c)) for i, c in zip(active, (3, 1, 2), strict=True))
    n = 10**12
    args = [first, first, second], floors, [Fraction(0)] * 3, [Fraction(1, 4), Fraction(1, 2), Fraction(3, 4)]
    result = sampling._minimum_overlapping_box_chart_counts(*args, Fraction(6, n), 3 * n - 6, unrestricted=False)
    expected = floors.copy()
    for i in active:
        expected[i] = n
    assert result == expected
    assert sampling._minimum_overlapping_box_chart_counts(*args, Fraction(6, n), 3 * n - 7, unrestricted=False) is None


def test_wide_grouped_capped_pair_preserves_its_original_certificate(monkeypatch):
    def unexpected(*args, **kwargs):
        raise AssertionError("The original capped search certifies the optimum before endpoint probing.")

    monkeypatch.setattr(sampling, "_minimum_two_overlapping_box_chart_counts", unexpected)
    size, n = 4000, 18
    a = tuple((i, 1 + Fraction(3 if i % 2 else -1, 32)) for i in range(size))
    b = tuple((i, 4 - 3 * cost) for i, cost in a)
    lower, upper = sampling._tightened_box_weights([Fraction(0)] * 3, [Fraction(1, 2), Fraction(1, 2), Fraction(1, 4)])
    args = [a, b, a], [1] * size, lower, upper, Fraction(size, n)
    assert sampling._minimum_overlapping_box_chart_counts(*args, size * (n - 1), unrestricted=False) == [n] * size


def test_grouped_endpoint_probes_respect_the_bounded_work_allowance(monkeypatch):
    def endpoint(*args, charge):
        charge(11)
        raise AssertionError("The endpoint probe must exhaust its work allowance.")

    monkeypatch.setattr(sampling, "_BOUNDED_PROFILE_WORK_LIMIT", 10)
    monkeypatch.setattr(sampling, "_minimum_box_endpoint_counts", endpoint)
    a = ((0, Fraction(1)), (1, Fraction(3)))
    b = ((0, Fraction(3)), (1, Fraction(2)))
    profiles: list[tuple[tuple[int, Fraction], ...]] = [a, b, a]
    args = profiles, [1] * 2, [Fraction(0)] * 3, [Fraction(1, 4), Fraction(4, 5), Fraction(1, 2)]
    with pytest.raises(ValueError, match="bounded robust target search exceeds its work limit"):
        sampling._minimum_overlapping_box_chart_counts(*args, Fraction(2), 20, unrestricted=False)


def test_duplicate_weight_uncertainty_can_leave_a_fixed_grouped_profile():
    a = ((0, Fraction(3)), (1, Fraction(1)))
    b = ((0, Fraction(1)), (1, Fraction(3)))
    weights = [Fraction(0), Fraction(0), Fraction(1, 2)], [Fraction(1, 2)] * 3
    solve = sampling._minimum_overlapping_box_chart_counts
    assert solve([a, a, b], [1, 1], *weights, Fraction(2), 2, unrestricted=False) == [2, 2]


@pytest.mark.parametrize("kind", ["specialized", "endpoint", "original_grouped", "original_endpoint"])
def test_grouped_chart_probes_preserve_unexpected_value_errors(monkeypatch, kind):
    def fail(*args, **kwargs):
        raise ValueError("invalid chart search state")

    a = ((0, Fraction(1)), (1, Fraction(3)))
    b = ((0, Fraction(3)), (1, Fraction(1)))
    c = ((0, Fraction(2)), (1, Fraction(2)))
    profiles: list[tuple[tuple[int, Fraction], ...]] = [a, b]
    floors, lower, upper, target, allowance = [1, 1], [Fraction(0)] * 2, [Fraction(1)] * 2, Fraction(1), 20
    grouped = profiles, lower, upper
    with pytest.raises(ValueError, match="invalid chart search state"):
        if kind == "specialized":
            monkeypatch.setattr(sampling, "_allocate_robust_profile_counts", fail)
            sampling._try_unrestricted_duplicate_chart_counts(profiles, floors, target, allowance)
        elif kind == "endpoint":

            def unavailable(*args):
                raise sampling._RobustSpecializationUnavailable

            monkeypatch.setattr(sampling, "_minimum_separated_box_counts", unavailable)
            monkeypatch.setattr(sampling, "_minimum_box_endpoint_counts", fail)
            sampling._minimum_two_grouped_chart_counts(
                profiles, floors, lower, upper, target, allowance, ungrouped=grouped, grouped_unrestricted=True
            )
        elif kind == "original_grouped":
            monkeypatch.setattr(sampling, "_minimum_capped_overlapping_chart_counts", fail)
            larger_profiles: list[tuple[tuple[int, Fraction], ...]] = [a, b, c]
            larger = larger_profiles, [Fraction(0)] * 3, [Fraction(1, 2)] * 3
            sampling._minimum_grouped_capped_chart_counts(larger, grouped, floors, target, allowance)
        else:
            monkeypatch.setattr(sampling, "_minimum_separated_box_counts", fail)
            sampling._minimum_two_grouped_chart_counts(
                profiles, floors, lower, upper, target, allowance, ungrouped=grouped, grouped_unrestricted=False
            )


@pytest.mark.parametrize("tied", [False, True])
def test_grouped_endpoint_work_exhaustion_runs_original_separation_once(monkeypatch, tied):
    def exhausted(*args, **kwargs):
        raise ValueError("The bounded robust target search exceeds its work limit.")

    a = ((0, Fraction(1)), (1, Fraction(3)))
    b = ((0, Fraction(3)), (1, Fraction(1 if tied else 2)))
    monkeypatch.setattr(sampling, "_try_unrestricted_duplicate_chart_counts", lambda *args: (False, None))
    monkeypatch.setattr(sampling, "_minimum_box_endpoint_counts", exhausted)
    original = sampling._minimum_separated_box_counts
    attempts = 0

    def separate(*args):
        nonlocal attempts
        attempts += 1
        return exhausted() if tied else original(*args)

    monkeypatch.setattr(sampling, "_minimum_separated_box_counts", separate)
    profiles: list[tuple[tuple[int, Fraction], ...]] = [a, b, a]
    args = profiles, [1] * 2, [Fraction(0)] * 3, [Fraction(1, 2), Fraction(1), Fraction(1, 2)]
    solve = sampling._minimum_overlapping_box_chart_counts
    if tied:
        with pytest.raises(ValueError, match="bounded robust target search exceeds its work limit"):
            solve(*args, Fraction(2), 2, unrestricted=False)
    else:
        assert solve(*args, Fraction(2), 3, unrestricted=False) == [3, 2]
    assert attempts == 1


def test_grouped_unrestricted_charts_retry_after_original_separation_exhausts():
    shape = [tuple((i, Fraction(3 if i == j else 1, 10)) for i in range(3)) for j in range(3)]
    profiles = shape * 10_000
    args = profiles, [1] * 3, [Fraction(0)] * len(profiles), [Fraction(1, 2)] * len(profiles)
    solve = sampling._minimum_overlapping_box_chart_counts
    assert solve(*args, Fraction(13, 50), 3, unrestricted=False) == [2, 2, 2]
    assert solve(*args, Fraction(13, 50), 2, unrestricted=False) is None


def test_grouped_capped_star_can_finish_after_original_separation_exhausts(monkeypatch):
    def exhausted(*args, **kwargs):
        raise ValueError("The bounded robust target search exceeds its work limit.")

    monkeypatch.setattr(sampling, "_minimum_separated_box_counts", exhausted)
    profiles: list[tuple[tuple[int, Fraction], ...]] = [
        ((0, Fraction(1)), (leaf, Fraction(1))) for leaf in range(1, 8) for _ in range(2)
    ]
    expected = [3_645_752_759] + [1_377_965_022] * 7
    args = profiles, [1] * 8, [Fraction(0)] * 14, [Fraction(1, 14), Fraction(1, 7)] * 7
    solve = sampling._minimum_overlapping_box_chart_counts
    target = Fraction(1, 1_000_000_398)
    allowance = sum(expected) - 8
    assert solve(*args, target, allowance, unrestricted=False) == expected
    assert solve(*args, target, allowance - 1, unrestricted=False) is None


def test_chart_separation_solves_disconnected_cut_supports_independently(monkeypatch):
    def unexpected_joint_search(*args, **kwargs):
        raise AssertionError("Separate cut supports should use independent inverses.")

    monkeypatch.setattr(sampling, "_minimum_box_endpoint_counts", unexpected_joint_search)
    profiles = [((0, Fraction(1)), (1, Fraction(2))), ((2, Fraction(2)), (3, Fraction(1))), ((0, Fraction(1)),)]
    args = profiles, [1] * 4, [Fraction(0)] * 3, [Fraction(1), Fraction(1), Fraction(1, 2)], Fraction(1, 10)
    solve = sampling._minimum_separated_box_counts
    counts = solve(*args, 114)
    assert counts is not None and sum(counts) == 118
    assert solve(*args, 113) is None


def test_bipartite_matching_uses_the_shared_work_budget():
    from torch_bsf._robust_bipartite_budget import _minimum_bipartite_evaluation_counts

    edges = [(0, 1), (1, 2), (2, 3), (3, 0)]
    with pytest.raises(ValueError, match="bounded robust target search exceeds its work limit"):
        _minimum_bipartite_evaluation_counts(4, edges, Fraction(3, 4), charge=sampling._endpoint_slice_charger(0))
    work: list[int] = []
    counts = _minimum_bipartite_evaluation_counts(4, edges, Fraction(3, 4), charge=work.append)
    assert sum(counts) == 6 and sum(work) >= len(edges)


def test_endpoint_mixture_probes_debit_the_fitted_support_size():
    profile = tuple(enumerate((Fraction(2), Fraction(1), Fraction(1))))
    work: list[int] = []
    assert sampling._box_endpoint_mixture_profiles([profile, profile], [1, 1, 1], 1000, work.append) == (profile,)
    assert work[0] == 3 and sum(work) > 3


def test_chart_separation_solves_two_binding_profiles_on_two_fitted_faces():
    profiles = [tuple(enumerate(map(Fraction, row))) for row in ((3, 1), (2, 2), (1, 3))]
    n = 10**10
    args = profiles, [1, 1], [Fraction(0)] * 3, [Fraction(1, 2)] * 3, Fraction(1, n)
    solve = sampling._minimum_separated_box_counts
    assert solve(*args, 8 * n - 2) == [4 * n, 4 * n]
    assert solve(*args, 8 * n - 3) is None


def test_overlapping_chart_separation_uses_a_single_cumulative_work_limit(monkeypatch):
    profiles: list[tuple[tuple[int, Fraction], ...]] = [((i, Fraction(1)),) for i in range(8)]
    profiles.extend((((8, Fraction(1, 3)), (9, Fraction(1, 3))), ((8, Fraction(1)),)))
    minima = [1] * 10
    lower = [Fraction(0)] * 8 + [Fraction(1, 2000)] * 2
    upper = [Fraction(999, 4000)] * 8 + lower[8:]
    args = profiles, minima, lower, upper, Fraction(499, 500), 4
    monkeypatch.setattr(sampling, "_BOUNDED_PROFILE_WORK_LIMIT", 2800)
    with pytest.raises(ValueError, match="bounded robust target search exceeds its work limit"):
        sampling._minimum_separated_box_counts(*args)
    assert sampling._minimum_separated_box_counts(*args[:-1], 0) is None


def test_chart_separation_retains_the_shared_face_solver_for_multi_face_blocks():
    profiles = [((0, Fraction(1)), (1 + 2 * i, Fraction(1)), (2 + 2 * i, Fraction(1))) for i in range(3)]
    args = profiles, [1] * 7, [Fraction(0)] * 3, [Fraction(1)] * 3, Fraction(3, 2)
    solve = sampling._minimum_separated_box_counts
    assert solve(*args, 7) == [2] * 7
    assert solve(*args, 6) is None


def test_chart_separation_charges_endpoint_transfers_to_the_same_work_limit(monkeypatch):
    rows = ((15, 14, 13, 9), (2, 5, 20, 20), (21, 3, 18, 13))
    profiles = [tuple(enumerate(map(Fraction, row))) for row in rows]
    args = profiles, [1] * 4, [Fraction(0)] * 3, [Fraction(2, 3)] * 3, Fraction(8), 25
    solve = sampling._minimum_separated_box_counts
    result = solve(*args)
    assert result is not None and sum(result) == 27
    monkeypatch.setattr(sampling, "_BOUNDED_PROFILE_WORK_LIMIT", 100)
    with pytest.raises(ValueError, match="bounded robust target search exceeds its work limit"):
        solve(*args)


def test_a_capped_parallel_chart_preserves_the_unrestricted_cover_budget():
    domain = SimploidalSet()
    vertices = [domain.add_vertex() for _ in range(26)]
    pairs = list(combinations(range(len(vertices)), 2))
    charts = []
    for u, v in [*pairs, pairs[0]]:
        edge = domain.add_simplex(1)
        domain.identify(vertices[u], edge.face(0, 0))
        domain.identify(vertices[v], edge.face(0, 1))
        charts.append(edge)
    space = BezierSpace.on_set(domain, degree=1)
    bounds = {edge: (0, Fraction(1)) for edge in charts}
    bounds[charts[-1]] = (0, Fraction(1, 2))
    solve = sampling.minimum_box_robust_skeleton_risk_counts
    assert sum(solve(space, Fraction(1, 2), bounds, max_additional_rows=25).values()) == 51
    with pytest.raises(ValueError, match="within max_additional_rows"):
        solve(space, Fraction(1, 2), bounds, max_additional_rows=24)


def test_bipartite_threshold_cut_debits_its_label_and_residual_work():
    from torch_bsf._robust_cut_budget import _minimum_weighted_bipartite_target_counts

    half = Fraction(1, 2)
    rows = [((0, half), (1, half)), ((0, half), (2, half))]
    spent: list[int] = []
    assert _minimum_weighted_bipartite_target_counts(rows, [1, 1, 1], Fraction(3, 5), charge=spent.append) == (2, 2, 2)
    assert len(spent) > len(rows)
    charge = sampling._endpoint_slice_charger(sum(spent) - 1)
    with pytest.raises(ValueError, match="bounded robust target search exceeds its work limit"):
        _minimum_weighted_bipartite_target_counts(rows, [1, 1, 1], Fraction(3, 5), charge=charge)


def test_symmetric_shared_chart_support_is_independent_of_face_order():
    from torch_bsf._robust_box_weights import _symmetric_shared_chart_support

    common, private = Fraction(2), Fraction(1)
    profiles = [((i, private), (3, common)) for i in range(3)]
    assert _symmetric_shared_chart_support(profiles, [1, 1, 1, 2]) == (((3, common),), [[(i, private)] for i in range(3)])
    assert _symmetric_shared_chart_support(profiles, [1, 1, 2, 2]) is None
    disjoint = [((i, private), (i + 3, common)) for i in range(3)]
    assert _symmetric_shared_chart_support(disjoint, [1] * 6) is None
    profiles[-1] = ((2, private), (3, common + 1))
    assert _symmetric_shared_chart_support(profiles, [1, 1, 1, 2]) is None


def test_symmetric_shared_vertex_box_certifies_the_minimum_public_budget(monkeypatch):
    def unexpected(*args, **kwargs):
        raise AssertionError("Singleton blocks use the scalar residue inverse.")

    monkeypatch.setattr(sampling, "_minimum_target_risk_budget", unexpected)
    domain = SimploidalSet()
    edges = [domain.add_simplex(1) for _ in range(6)]
    center = edges[0].face(0, 0)
    for edge in edges[1:]:
        domain.identify(center, edge.face(0, 0))
    space = BezierSpace.on_set(domain, degree=1)
    bounds = dict.fromkeys(edges, (0, Fraction(1, 3)))
    solve = sampling.minimum_box_robust_skeleton_risk_counts
    target = Fraction(1, 10)
    counts = solve(space, target, bounds, max_additional_rows=33)
    assert counts[space.cell_id(center)] == 10
    assert sorted(counts.values()) == [5] * 6 + [10]
    with pytest.raises(ValueError, match="within max_additional_rows"):
        solve(space, target, bounds, max_additional_rows=32)


def test_symmetric_private_blocks_with_sufficient_floors_require_no_search():
    from torch_bsf import _robust_box_weights

    common = ((0, Fraction(1)), (1, Fraction(19)))
    private = [((i, Fraction(1)), (i + 1, Fraction(19))) for i in (2, 4, 6)]
    floors = [1, 19] * 4

    def unexpected_allocation(*args, **kwargs):
        raise AssertionError("The floor design meets the target.")

    assert (
        _robust_box_weights._minimum_symmetric_shared_chart_counts(
            (common, private),
            floors,
            Fraction(0),
            Fraction(1, 2),
            Fraction(4),
            10**18,
            unexpected_allocation,
            sampling._minimum_target_risk_budget,
        )
        == floors
    )


def test_symmetric_private_block_search_progresses_from_the_floors():
    from torch_bsf import _robust_box_weights

    n = 10**12
    common = ((0, Fraction(n)), (1, Fraction(n)))
    cost = Fraction(1, n**2)
    private = [((i, cost), (i + 1, cost)) for i in range(2, 66, 2)]
    floors = [n, n] + [1] * 64
    target = 1 + Fraction(n, n + 1) + 2 * cost

    def count_solver(total, minimum, coefficients, *, charge):
        assert total <= sum(minimum) + 2
        return sampling._minimum_risk_counts(total, minimum, coefficients, charge=charge)

    counts = _robust_box_weights._minimum_symmetric_shared_chart_counts(
        (common, private),
        floors,
        Fraction(0),
        Fraction(1, 2),
        target,
        10**18,
        count_solver,
        sampling._minimum_target_risk_budget,
    )
    assert counts is not None and sum(counts) == sum(floors) + 1


def test_symmetric_chart_blocks_certify_the_public_tetrahedral_budget():
    domain = SimploidalSet()
    charts = [domain.add_simplex(3) for _ in range(4)]
    for i in (0, 1):
        shared = charts[0].face(0, 0).face(0, 0).face(0, i)
        for chart in charts[1:]:
            domain.identify(shared, chart.face(0, 0).face(0, 0).face(0, i))
    space = BezierSpace.on_set(domain, degree=1)
    stages = sampling._skeleton_stages(space)
    rows = sampling._box_chart_risk_rows(space, stages, [space.cell_id(chart) for chart in charts])
    coefficient = next(iter(next(iter(rows)).values()))
    n = 100_000_000
    target = 3 * Fraction(coefficient) / n
    bounds = dict.fromkeys(charts, (Fraction(1, 8), Fraction(1, 2)))
    solve = sampling.minimum_box_robust_skeleton_risk_counts
    extra = 12 * n - 10
    counts = solve(space, target, bounds, max_additional_rows=extra)
    assert sorted(counts.values()) == [n] * 8 + [2 * n] * 2
    with pytest.raises(ValueError, match="within max_additional_rows"):
        solve(space, target, bounds, max_additional_rows=extra - 1)


def test_three_capped_charts_with_shared_support_and_a_fixed_profile():
    from torch_bsf.sampling import minimum_box_robust_skeleton_risk_counts

    domain = SimploidalSet()
    edge = domain.add_simplex(1)
    endpoint, other = [face for face in domain if face != edge]
    space = BezierSpace.on_set(domain, degree=2)
    bounds = dict.fromkeys((edge, endpoint, other), (Fraction(0), Fraction(3, 4)))
    target = Fraction(1, 2)
    counts = minimum_box_robust_skeleton_risk_counts(space, target, bounds, max_additional_rows=20)
    coefficients = [skeleton_risk_coefficients(space, allocation="cell", evaluation_weights={chart: 1.0}) for chart in bounds]
    scores = [sum(Fraction(cost) / counts[i] for i, cost in row.items()) for row in coefficients]
    worst = sorted(scores, reverse=True)
    assert (3 * worst[0] + worst[1]) / 4 <= target
    minimum = sum(len(proper) for _, proper in sampling._skeleton_stages(space))
    with pytest.raises(ValueError, match="within max_additional_rows"):
        minimum_box_robust_skeleton_risk_counts(space, target, bounds, max_additional_rows=sum(counts.values()) - minimum - 1)
    counts = minimum_box_robust_skeleton_risk_counts(
        space, Fraction(1, 2), {edge: (1, 1), endpoint: (0, 0)}, max_additional_rows=20
    )
    assert sum(counts.values()) == 6


def test_chart_threshold_work_limit_respects_floor_and_one_row_witnesses(monkeypatch):
    from torch_bsf._robust_box_weights import _minimum_box_chart_increments

    groups = [([Fraction(1)], [1]) for _ in range(3)]
    lower = [Fraction(0)] * 3
    upper = [Fraction(1, 4), Fraction(1, 2), Fraction(3, 4)]
    solver = sampling._minimum_risk_counts
    target = Fraction(7, 8)

    def fixed_with_second_row(costs, floors, target, allowance):
        if len(costs) == 3 and allowance == 1:
            return [1, 2, 1]
        return sampling._minimum_fixed_weight_counts(costs, floors, target, allowance)

    assert _minimum_box_chart_increments(groups, lower, upper, Fraction(1), 0, solver, fixed_with_second_row) == [0, 0, 0]
    assert _minimum_box_chart_increments(groups, lower, upper, target, 0, solver, fixed_with_second_row) is None
    assert _minimum_box_chart_increments(groups, lower, upper, target, 1, solver, fixed_with_second_row) == [0, 0, 1]
    monkeypatch.setattr("torch_bsf._robust_box_weights._BOX_WEIGHT_WORK_LIMIT", 0)
    with pytest.raises(ValueError, match="exceeds its work limit"):
        _minimum_box_chart_increments(groups, lower, upper, target, 1, solver, fixed_with_second_row)


def test_minimum_skeleton_risk_budget_meets_the_exact_target():
    from torch_bsf.sampling import minimum_skeleton_risk_budget

    domain = SimploidalSet()
    low, high = domain.add_vertex(), domain.add_vertex()
    space = BezierSpace.on_set(domain, degree=1)
    weights = {low: 1.0, high: 4.0}
    coefficients = skeleton_risk_coefficients(space, allocation="cell", evaluation_weights=weights)
    relaxed_budget = 3 * 10**50 + 1
    target = 9 * Fraction(coefficients[space.cell_id(low)]) / relaxed_budget

    def risk(budget: int) -> Fraction:
        counts = finite_skeleton_counts(space, budget, evaluation_weights=weights)
        return sum((Fraction(cost) / counts[face] for face, cost in coefficients.items()), Fraction(0))

    budget = minimum_skeleton_risk_budget(space, target, evaluation_weights=weights)
    assert budget == relaxed_budget + 1
    assert risk(budget) <= target < risk(budget - 1)


def test_finite_target_budget_compares_the_computed_population_coefficients():
    from torch_bsf.sampling import minimum_skeleton_risk_budget

    space = BezierSpace.simplex(1, degree=1)
    target = Fraction(1, 3) - Fraction(1, 2**57)
    budget = minimum_skeleton_risk_budget(space, target)
    counts = finite_skeleton_counts(space, budget)
    vertex_trace, _ = skeleton_risk_coefficients(space)
    modeled_risk = sum(Fraction(vertex_trace) / (4 * count) for count in counts.values())
    assert modeled_risk <= target < Fraction(1, 3)
    assert budget == 4


def test_target_risk_budget_with_one_or_two_distinct_counts():
    from torch_bsf.sampling import minimum_skeleton_risk_budget

    domain = SimploidalSet()
    handles = [domain.add_vertex() for _ in range(4)]
    weights = dict(zip(handles, (1, 1, 7, 7), strict=True))
    space = BezierSpace.on_set(domain, degree=1)
    target = Fraction(1, 5)
    assert minimum_skeleton_risk_budget(space, target, evaluation_weights=weights) == 17
    assert minimum_skeleton_risk_budget(space, target, evaluation_weights=weights, max_distinct_counts=1) == 20
    budget = minimum_skeleton_risk_budget(space, target, evaluation_weights=weights, max_distinct_counts=2)
    assert budget == 18

    for total in (17, budget):
        counts = finite_skeleton_counts(space, total, evaluation_weights=weights, max_distinct_counts=2)
        risk = sum(Fraction(weights[h], 16 * counts[space.cell_id(h)]) for h in handles)
        assert (risk <= target) == (total == budget)

    for invalid in (False, 0, 1.5):
        with pytest.raises(ValueError, match="max_distinct_counts"):
            minimum_skeleton_risk_budget(space, target, max_distinct_counts=invalid)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_distinct_counts"):
        minimum_skeleton_risk_budget(space, target, allocation="exact", max_distinct_counts=2)


def test_target_risk_budget_for_three_distinct_counts():
    from torch_bsf.sampling import minimum_skeleton_risk_budget

    domain = SimploidalSet()
    handles = [domain.add_vertex() for _ in range(4)]
    weights = dict(zip(handles, (1, 4, 9, 18), strict=True))
    space = BezierSpace.on_set(domain, degree=1)
    target = Fraction(1, 6)
    assert minimum_skeleton_risk_budget(space, target, evaluation_weights=weights) == 20
    budget = minimum_skeleton_risk_budget(space, target, evaluation_weights=weights, max_distinct_counts=3)
    assert budget == 21
    for total in (20, 21):
        counts = finite_skeleton_counts(space, total, evaluation_weights=weights, max_distinct_counts=3)
        assert len(set(counts.values())) <= 3
        risk = sum(Fraction(weights[h], 32 * counts[space.cell_id(h)]) for h in handles)
        assert (risk <= target) == (total == 21)


def test_grouped_target_budget_reuses_a_tied_unrestricted_optimum():
    from torch_bsf.sampling import minimum_skeleton_risk_budget

    domain = SimploidalSet()
    vertices = [domain.add_vertex() for _ in range(4)]
    space = BezierSpace.on_set(domain, degree=1)
    masses = (10000100000, 10100, 10302, 7179748782)
    weights = dict(zip(vertices, masses, strict=True))
    target = sum(Fraction(mass, sum(masses) * n) for mass, n in zip(masses, (100000, 101, 101, 84733), strict=True))
    assert minimum_skeleton_risk_budget(space, target, evaluation_weights=weights, max_distinct_counts=3) == 184935


def test_grouped_target_budget_with_unordered_floors_and_resource_limits(monkeypatch):
    from torch_bsf import _grouped_target_budget, sampling

    costs = list(map(Fraction, (2, 3, 0, 0)))
    floors = [1, 2, 1, 4]
    lower, upper = _grouped_target_budget._grouped_target_budget_window(costs, floors, Fraction(2), 3, 8)
    assert lower <= 11 <= upper
    assert sampling._minimum_finite_target_risk_budget(costs, floors, Fraction(2), 3) == 11
    monkeypatch.setattr("torch_bsf._grouped_target_budget._GROUPED_TARGET_WORK_LIMIT", 0)
    with pytest.raises(_grouped_target_budget._WindowSearchLimit):
        _grouped_target_budget._grouped_target_budget_window(costs, floors, Fraction(2), 3, 8)
    assert sampling._minimum_finite_target_risk_budget(costs, floors, Fraction(2), 3) == 11

    monkeypatch.setattr("torch_bsf._grouped_target_budget._grouped_target_budget_window", lambda *_: (10, 100))
    with pytest.raises(ValueError, match="precision limit"):
        sampling._minimum_grouped_target_risk_budget(list(map(Fraction, (0, 2, 0, 3))), floors, Fraction(2), 3, 8)


def test_penalized_grouped_budget_can_skip_partition_enumeration(monkeypatch):
    from torch_bsf._grouped_target_budget import _grouped_target_budget_window
    from torch_bsf.sampling import _minimum_target_risk_budget

    def unexpected(*_):
        raise AssertionError("the dual certificate and rounded witness already bound the optimum")

    monkeypatch.setattr("torch_bsf._grouped_target_budget._ordered_partitions", unexpected)
    costs = [Fraction(value) for value in (1, 4, 9, 16) for _ in range(12)]
    floors = [1] * 48
    target = Fraction(1, 10**10)
    unrestricted = _minimum_target_risk_budget(costs, floors, target)
    assert _grouped_target_budget_window(costs, floors, target, 3, unrestricted) == (
        146054025894518,
        146054025894528,
    )


def test_penalized_grouped_budget_preserves_a_duality_gap_and_precision_limit(monkeypatch):
    from torch_bsf import _floor_penalty as penalty

    costs = list(map(Fraction, (1, 1, 9, 9)))
    floors = [12, 12, 12, 36]
    bound, groups = penalty._penalized_budget_lower_bound(costs, floors, 2, Fraction(15, 16), Fraction(48))
    assert bound <= 83
    assert len(groups) == 2

    def terms(*values):
        return tuple(map(Fraction, values))

    assert not penalty._less(terms(2, 8), terms(18))
    assert not penalty._less(terms(7, 2, 8), terms(7, 18))
    assert penalty._less(terms(1, 3), terms(8))
    assert not penalty._less(terms(8), terms(1, 3))
    approximation = Fraction(886731088897, 627013566048)
    close = (Fraction(3) + 2 * approximation,)
    assert penalty._less(terms(1, 2), close) == (approximation**2 > 2)
    monkeypatch.setattr(penalty, "_PENALTY_COMPARISON_BITS", 32)
    with pytest.raises(penalty._WindowSearchLimit):
        penalty._less(terms(1, 2), close)


def test_penalized_grouped_budget_keeps_exact_partition_search_as_a_fallback(monkeypatch):
    from torch_bsf._grouped_target_budget import _grouped_target_budget_window

    costs = list(map(Fraction, (1, 4, 9, 18)))
    floors = [1] * 4
    target = Fraction(16, 3)
    expected = _grouped_target_budget_window(costs, floors, target, 3, 20)
    monkeypatch.setattr("torch_bsf._floor_penalty._PENALTY_SEGMENT_LIMIT", 0)
    fallback = _grouped_target_budget_window(costs, floors, target, 3, 20)
    assert expected[0] <= 21 <= expected[1]
    assert fallback[0] <= 21 <= fallback[1]
    assert _grouped_target_budget_window([Fraction(1)] * 4, floors, Fraction(1), 3, 16) == (16, 16)
    monkeypatch.setattr("torch_bsf._grouped_target_budget._GROUPED_TARGET_WORK_LIMIT", 0)
    with pytest.raises(ValueError, match="grouped target risk search exceeds"):
        sampling._minimum_grouped_target_risk_budget(costs, floors, target, 3, 20)


def test_unordered_grouped_budget_reports_exhausted_forward_allocator():
    costs = list(map(Fraction, (0, 1, 4, 9)))
    with pytest.raises(ValueError, match="allocation exceeds the work limit"):
        sampling._minimum_finite_target_risk_budget(costs, [10, 1, 1, 1], Fraction(36, 1000), 3)


def test_penalty_certificate_recovers_a_grouped_allocation_at_the_inverse_budget():
    from torch_bsf.sampling import minimum_skeleton_risk_budget

    domain = SimploidalSet()
    vertices = [domain.add_vertex() for _ in range(4)]
    space = BezierSpace.on_set(domain, degree=1)
    weights = dict(zip(vertices, (1, 17, 10000**2, 20000**2), strict=True))
    target = Fraction(2 * 30006**2, 500000018 * 600119)
    budget = minimum_skeleton_risk_budget(space, target, evaluation_weights=weights, max_distinct_counts=3)
    assert budget == 300060
    counts = finite_skeleton_counts(space, budget, evaluation_weights=weights, max_distinct_counts=3)
    assert tuple(counts[space.cell_id(vertex)] for vertex in vertices) == (30, 30, 100000, 200000)


def test_grouped_witness_does_not_round_an_exact_rational_sum_up():
    from torch_bsf._floor_penalty import _ceil_root_sum_upper
    from torch_bsf.sampling import _minimum_finite_target_risk_budget

    assert _ceil_root_sum_upper([Fraction(1, 9), Fraction(4, 9)]) == 1
    costs = list(map(Fraction, (2, 16, 8192**2, 16384**2)))
    assert _minimum_finite_target_risk_budget(costs, [1] * 4, Fraction(24582, 10), 3) == 245820


@pytest.mark.parametrize(
    ("masses", "target", "limit", "expected"),
    [
        ((5989, 329200, 936600, 361600000, 6879000000), Fraction(1, 581939), 4, (644, 6625, 6625, 158344, 690637)),
        ((1, 1, 1, 10000, 20000), Fraction(1, 100), 3, (1, 1, 1, 82, 115)),
    ],
)
def test_grouped_inverse_recovers_after_count_search_limits(masses, target, limit, expected):
    from torch_bsf.sampling import minimum_skeleton_risk_budget

    domain = SimploidalSet()
    vertices = [domain.add_vertex() for _ in masses]
    space = BezierSpace.on_set(domain, degree=1)
    weights = dict(zip(vertices, masses, strict=True))
    budget = minimum_skeleton_risk_budget(space, target, evaluation_weights=weights, max_distinct_counts=limit)
    assert budget == sum(expected)
    counts = finite_skeleton_counts(space, budget, evaluation_weights=weights, max_distinct_counts=limit)
    assert tuple(counts[space.cell_id(vertex)] for vertex in vertices) == expected


def test_grouped_inverse_samples_the_least_floor_compatible_budget():
    from torch_bsf.sampling import minimum_skeleton_risk_budget

    space = BezierSpace.simplex(4, degree=9)
    budget = minimum_skeleton_risk_budget(space, 10**10, max_distinct_counts=3)
    assert budget == 820
    counts = finite_skeleton_counts(space, budget, max_distinct_counts=3)
    assert sum(counts.values()) == budget
    assert set(counts.values()) == {8, 28, 70}
    points = sample_skeleton(space, budget, allocation="finite", method="lattice", max_distinct_counts=3)
    assert len(points) == budget

    faces, floors, raw_costs = sampling._finite_bare_risk_profile(space.cells[0])
    costs = [Fraction(cost) for cost in raw_costs]
    floor_risk = sum(cost / floor for cost, floor in zip(costs, floors, strict=True))
    largest_gain = max(cost / (floor * (floor + 1)) for cost, floor in zip(costs, floors, strict=True))
    target = floor_risk - largest_gain / 2
    assert minimum_skeleton_risk_budget(space, target) == sum(floors) + 1
    assert sum(cost / counts[face] for face, cost in zip(faces, costs, strict=True)) <= target
    assert minimum_skeleton_risk_budget(space, target, max_distinct_counts=3) == budget


def test_grouped_inverse_reports_the_same_work_limit_for_an_unusable_shortcut():
    costs = [Fraction(0)] * 259 + [Fraction(1, 256)] * 252 + [Fraction(1, 64)]
    floors = [1] * len(costs)
    target = Fraction(254, 256 * 2**260)
    with pytest.raises(ValueError, match="allocation exceeds the work limit"):
        sampling._minimum_finite_target_risk_budget(costs, floors, target, 3)


def test_grouped_inverse_checks_risk_at_the_first_floor_compatible_budget(monkeypatch):
    from torch_bsf._capped_risk_budget import _minimum_two_count_risk_budget
    from torch_bsf._finite_budget import _minimum_floor_budget_counts

    floors = [1, 2, 3, 4]
    zeros = [Fraction(0)] * 4
    costs = [*zeros[:3], Fraction(1)]
    assert _minimum_two_count_risk_budget(zeros, floors, Fraction(1), 10) == 12
    assert sampling._minimum_finite_target_risk_budget(costs, floors, Fraction(1, 5), 3) == 12
    monkeypatch.setattr("torch_bsf._finite_budget._FLOOR_OPTIMUM_WORK_LIMIT", 0)
    assert _minimum_floor_budget_counts(costs, floors, 11, 3) is None


def test_grouped_inverse_checks_nearby_budgets_before_unordered_partitions(monkeypatch):
    from torch_bsf.sampling import minimum_skeleton_risk_budget

    domain = SimploidalSet()
    vertices = [domain.add_vertex() for _ in range(4)]
    edges = [domain.add_simplex(1) for _ in range(6)]
    degrees = dict(zip(edges, (3, 3, 4, 4, 5, 5), strict=True))
    space = BezierSpace.on_set(domain, degree=degrees, default_degree=1)
    weights = {vertices[0]: 1, edges[0]: 1, edges[2]: 1}

    def unexpected(*_):
        raise AssertionError("nearby budgets should be checked first")

    monkeypatch.setattr("torch_bsf._grouped_target_budget._unordered_partitions", unexpected)
    assert minimum_skeleton_risk_budget(space, Fraction(3, 5), evaluation_weights=weights, max_distinct_counts=3) == 40


def test_two_count_target_risk_search_handles_residues_and_work_boundary(monkeypatch):
    from torch_bsf.sampling import _minimum_finite_target_risk_budget

    k = 10**50
    costs = list(map(Fraction, (1, 1, 100, 100)))
    assert _minimum_finite_target_risk_budget(costs, [1] * 4, Fraction(484, 22 * k + 2), 2) == 22 * k + 4
    assert _minimum_finite_target_risk_budget([Fraction(0)] * 3, [1, 2, 3], Fraction(1), 2) == 7

    costs = list(map(Fraction, (0, 4, 3, 8, 2, 4, 3)))
    floors = [2, 14, 2, 14, 14, 11, 2]
    assert _minimum_finite_target_risk_budget(costs, floors, Fraction(2), 2) == 82
    monkeypatch.setattr("torch_bsf._capped_risk_budget._TWO_COUNT_TARGET_WORK_LIMIT", 0)
    with pytest.raises(ValueError, match="work limit"):
        _minimum_finite_target_risk_budget(costs, floors, Fraction(2), 2)


def test_minimum_skeleton_risk_budget_respects_bare_floors_and_validation(monkeypatch):
    from torch_bsf._large_finite_counts import _WindowSearchLimit
    from torch_bsf.sampling import _minimum_target_risk_budget, minimum_skeleton_risk_budget

    space = BezierSpace.simplex(1, degree=1)
    assert _minimum_target_risk_budget([Fraction(1), Fraction(16)], [100, 1], Fraction(201, 100)) == 108
    assert minimum_skeleton_risk_budget(space, Fraction(1, 4)) == 6
    assert minimum_skeleton_risk_budget(space, 1) == space.n_controls
    assert minimum_skeleton_risk_budget(BezierSpace.simploid((2, 1), degree=1), Fraction(1, 8)) == 17
    for invalid in (True, 0, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="target_risk must be"):
            minimum_skeleton_risk_budget(space, invalid)

    def exhaust_precision(*_):
        raise _WindowSearchLimit

    monkeypatch.setattr("torch_bsf.sampling._compare_root_sum", exhaust_precision)
    assert minimum_skeleton_risk_budget(space, Fraction(1, 4)) == 6


def test_target_risk_budget_search_groups_repeated_activation_thresholds(monkeypatch):
    from torch_bsf import sampling

    compare = sampling._compare_root_sum
    comparisons = []

    def counted(terms, target):
        comparisons.append(len(terms))
        return compare(terms, target)

    monkeypatch.setattr(sampling, "_compare_root_sum", counted)
    size = 4096
    assert sampling._minimum_target_risk_budget([Fraction(1, size)] * size, [1] * size, Fraction(99, 100)) == 4178
    assert len(comparisons) <= 2 * size.bit_length()
    assert set(comparisons) == {1}


def test_target_risk_budget_bounds_scale_with_very_small_targets(monkeypatch):
    from torch_bsf import sampling

    monkeypatch.setattr("torch_bsf._large_finite_counts._MAX_ROOT_PRECISION", 80)
    allocations = []
    costs = [Fraction(1), Fraction(2), Fraction(3)]

    def rounded(total, floors, coefficients):
        allocations.append(total)
        return direct(total, floors, coefficients)

    direct = sampling._minimum_risk_counts
    monkeypatch.setattr(sampling, "_minimum_risk_counts", rounded)
    budget = sampling._minimum_target_risk_budget(costs, [1, 1, 1], Fraction(1, 2**160))
    assert budget.bit_length() == 165
    assert 1 <= len(allocations) <= 3


def test_target_risk_budget_never_searches_below_the_floors(monkeypatch):
    from torch_bsf.sampling import _minimum_target_risk_budget

    monkeypatch.setattr("torch_bsf._large_finite_counts._MAX_ROOT_PRECISION", 1)
    costs = list(map(Fraction, (1, 2, 8)))
    assert _minimum_target_risk_budget(costs, [3, 4, 8], Fraction(44, 27)) == 17


def test_minimum_skeleton_risk_budget_targets_the_conditional_lattice_risk():
    from torch_bsf.sampling import minimum_skeleton_risk_budget

    domain = SimploidalSet()
    domain.add_simplex(1)
    spaces = (
        (BezierSpace.simplex(1, degree=2), Fraction(1, 2)),
        (BezierSpace.simplex(0, degree=1), Fraction(2, 5)),
        (BezierSpace.on_set(domain, degree=2), Fraction(1, 2)),
        (BezierSpace.simploid((1, 1), degree=(1, 2)), Fraction(1, 5)),
    )
    for space, target in spaces:
        budget = minimum_skeleton_risk_budget(space, target, allocation="exact")
        if target == Fraction(1, 2):
            assert budget == 5
        if space.n_controls == 1:
            assert budget == 3
        assert budget > space.n_controls
        points = sample_skeleton(space, budget, allocation="exact", method="lattice")
        fewer = sample_skeleton(space, budget - 1, allocation="exact", method="lattice")
        assert skeleton_finite_sample_risk(space, points) <= float(target) < skeleton_finite_sample_risk(space, fewer)
    with pytest.raises(ValueError, match="allocation"):
        minimum_skeleton_risk_budget(spaces[0][0], Fraction(1, 2), allocation="random")  # type: ignore[arg-type]


def test_exact_lattice_risk_budget_normalizes_relative_weights_as_rationals():
    from torch_bsf.sampling import minimum_skeleton_risk_budget

    for size in (3, 5):
        domain = SimploidalSet()
        handles = [domain.add_simplex(0) for _ in range(size)]
        space = BezierSpace.on_set(domain, degree=1)
        smaller_target = 1 - Fraction(1, 2**55)
        assert minimum_skeleton_risk_budget(space, 1, allocation="exact") == size
        assert minimum_skeleton_risk_budget(space, smaller_target, allocation="exact") == size + 1
        weights = dict.fromkeys(handles, 3)
        assert minimum_skeleton_risk_budget(space, 1, allocation="exact", evaluation_weights=weights) == size
        assert minimum_skeleton_risk_budget(space, smaller_target, allocation="exact", evaluation_weights=weights) == size + 1


def test_exact_lattice_risk_budget_accepts_numpy_weights():
    from torch_bsf.sampling import minimum_skeleton_risk_budget

    domain = SimploidalSet()
    weights = {domain.add_vertex(): np.int64(2**62), domain.add_vertex(): np.int64(2**62)}
    space = BezierSpace.on_set(domain, degree=1)
    assert minimum_skeleton_risk_budget(space, Fraction(1, 4), allocation="exact", evaluation_weights=weights) == 8  # type: ignore[arg-type]


def test_lattice_target_fraction_accepts_numpy_integer_components():
    from torch_bsf.sampling import minimum_skeleton_risk_budget

    space = BezierSpace.simplex(1, degree=1)
    denominator = 2**62
    target = Fraction(np.int64(1), np.int64(denominator))  # type: ignore[call-overload]
    expected = (4 * denominator + 2) // 3
    assert minimum_skeleton_risk_budget(space, target, allocation="exact") == expected


def test_exact_lattice_risk_budget_certifies_identified_controls(monkeypatch):
    from torch_bsf.sampling import minimum_skeleton_risk_budget

    domain = SimploidalSet()
    loop = domain.add_simplex(1)
    vertex = domain.identify(loop.face(0, 0), loop.face(0, 1))
    linear = BezierSpace.on_set(domain, degree=1)
    assert minimum_skeleton_risk_budget(linear, 1 - Fraction(1, 2**55), allocation="exact") == 2

    quadratic = BezierSpace.on_set(domain, degree=2)
    target = Fraction(5, 18)
    assert minimum_skeleton_risk_budget(quadratic, target, allocation="exact") == 5
    assert minimum_skeleton_risk_budget(quadratic, target - Fraction(1, 2**56), allocation="exact") == 6
    points = sample_skeleton(quadratic, 5, allocation="exact", method="lattice")
    assert Counter(points.cell_ids.tolist()) == {quadratic.cell_id(vertex): 2, quadratic.cell_id(loop): 3}

    monkeypatch.setattr("torch_bsf.sampling._IDENTIFIED_LATTICE_WORK_LIMIT", 0)
    monkeypatch.setattr("torch_bsf._rational_lattice._RATIONAL_LATTICE_CONTROLS", 1)
    with pytest.raises(ValueError, match="dense rational work limits"):
        minimum_skeleton_risk_budget(quadratic, target, allocation="exact")
    assert torch.equal(points.cell_ids, sample_skeleton(quadratic, 5, allocation="exact", method="lattice").cell_ids)


def test_exact_lattice_budget_certifies_an_ill_conditioned_collapsed_chart():
    from torch_bsf.sampling import minimum_skeleton_risk_budget

    domain = SimploidalSet()
    square = domain.add_simploid((1, 1))
    edge = square.face(0, 0)
    domain.degenerate(edge, edge.face(0, 0), 0, -1)
    space = BezierSpace.on_set(domain, degree={square: (1, 10)})
    assert minimum_skeleton_risk_budget(space, 6, allocation="exact") == space.n_controls == 12
    points = sample_skeleton(space, space.n_controls, allocation="exact", method="lattice")
    assert len(points) == space.n_controls


def test_minimum_skeleton_count_budget_is_achievable_without_risk_evaluation(monkeypatch):
    triangle = BezierSpace.simplex(2, degree=5)
    assert minimum_skeleton_count_budget(triangle, 1) == 42
    assert minimum_skeleton_count_budget(triangle, 2) == 27
    assert minimum_skeleton_count_budget(triangle, 3) == triangle.n_controls
    assert minimum_skeleton_count_budget(triangle, 100) == triangle.n_controls
    result = finite_skeleton_counts(triangle, 27, max_distinct_counts=2)
    assert sorted(result.values()) == [1, 1, 1, 6, 6, 6, 6]
    with pytest.raises(ValueError, match="requested max_distinct_counts"):
        finite_skeleton_counts(triangle, 26, max_distinct_counts=2)
    monkeypatch.setattr("torch_bsf.sampling._single_factor_trace_sums", lambda *_: pytest.fail("unexpected risk calculation"))
    assert minimum_skeleton_count_budget(triangle, 2) == 27


def test_product_minimum_count_budget_matches_the_assembled_floors():
    from dataclasses import replace

    dimensions, degrees = (2, 1), (5, 4)
    bare = BezierSpace.simploid(dimensions, degree=degrees)
    domain = SimploidalSet()
    cell = domain.add_simploid(dimensions)
    assembled = BezierSpace.on_set(domain, degree={cell: degrees})
    for limit in (1, 2, 3, 30):
        assert minimum_skeleton_count_budget(bare, limit) == minimum_skeleton_count_budget(assembled, limit)
        assert guaranteed_skeleton_count_budget(bare, limit) == guaranteed_skeleton_count_budget(assembled, limit)
    with pytest.raises(ValueError, match="max_distinct_counts must be an integer >= 1"):
        minimum_skeleton_count_budget(bare, 0)
    missing_control = replace(BezierSpace.simplex(0, degree=0), n_controls=2)
    with pytest.raises(ValueError, match="addressable faces"):
        minimum_skeleton_count_budget(missing_control, 10)
    with pytest.raises(ValueError, match="addressable faces"):
        guaranteed_skeleton_count_budget(missing_control, 10)
    segment = BezierSpace.simplex(1, degree=2)
    missing_bare = replace(segment, n_controls=4)
    duplicate_bare = replace(segment, cells=(replace(segment.cells[0], controls=(0, 0, 1)),))
    identified_bare = replace(duplicate_bare, n_controls=2, _edges=())
    for invalid in (missing_bare, duplicate_bare, identified_bare):
        for limit in (1, 10):
            with pytest.raises(ValueError, match="declared controls"):
                minimum_skeleton_count_budget(invalid, limit)
            with pytest.raises(ValueError, match="declared controls"):
                guaranteed_skeleton_count_budget(invalid, limit)


def test_guaranteed_skeleton_count_budget_reserves_one_face():
    triangle = BezierSpace.simplex(2, degree=5)
    assert guaranteed_skeleton_count_budget(triangle, 1) is None
    assert guaranteed_skeleton_count_budget(triangle, 2) == 30
    assert guaranteed_skeleton_count_budget(triangle, 3) == 21
    assert guaranteed_skeleton_count_budget(triangle, 21) == 21
    for budget in range(30, 37):
        counts = finite_skeleton_counts(triangle, budget, max_distinct_counts=2)
        assert sum(counts.values()) == budget
        assert len(set(counts.values())) <= 2
    domain = SimploidalSet()
    domain.add_vertex()
    assert guaranteed_skeleton_count_budget(BezierSpace.on_set(domain, degree=1), 1) == 1


def test_guaranteed_count_budget_handles_a_singleton_lowest_floor():
    assert _guaranteed_count_budget({1: 1, 4: 3}, 2) == 13


def test_exact_skeleton_count_budget_threshold_can_improve_the_sufficient_total():
    cubic = BezierSpace.simplex(2, degree=3)
    assert skeleton_count_budget_threshold(cubic, 1) is None
    assert skeleton_count_budget_threshold(cubic, 2) == 10
    assert guaranteed_skeleton_count_budget(cubic, 2) == 13
    assert skeleton_count_budget_threshold(BezierSpace.simplex(2, degree=5), 2) == 30
    tetrahedron = BezierSpace.simplex(3, degree=5)
    assert minimum_skeleton_count_budget(tetrahedron, 3) == 56
    assert guaranteed_skeleton_count_budget(tetrahedron, 3) == 65
    assert skeleton_count_budget_threshold(tetrahedron, 3) == 58
    assert skeleton_count_budget_threshold(tetrahedron, 4) == 56
    with pytest.raises(ValueError, match="requested max_distinct_counts"):
        finite_skeleton_counts(tetrahedron, 57, max_distinct_counts=3)
    counts = finite_skeleton_counts(tetrahedron, 58, max_distinct_counts=3)
    assert (sum(counts.values()), len(set(counts.values()))) == (58, 3)


def test_exact_skeleton_count_budget_threshold_limits_search_work(monkeypatch):
    cubic = BezierSpace.simplex(2, degree=3)
    tetrahedron = BezierSpace.simplex(3, degree=5)
    monkeypatch.setattr("torch_bsf._exact_count_budget._MAX_THRESHOLD_SEARCH_WORK", 1)
    for space, limit in ((cubic, 2), (tetrahedron, 3)):
        with pytest.raises(ValueError, match="exceeds the search work limit"):
            skeleton_count_budget_threshold(space, limit)


@given(
    faces=st.lists(st.tuples(st.integers(1, 8), st.fractions(0, 30, max_denominator=10)), min_size=4, max_size=6),
    extra=st.integers(0, 5),
    offset=st.sampled_from([0, 10**20]),
)
def test_arbitrary_count_solver_matches_exhaustive_allocations(
    faces: list[tuple[int, Fraction]], extra: int, offset: int
) -> None:
    minima = [floor + (offset if i % 2 else 0) for i, (floor, _) in enumerate(faces)]
    costs = [cost for _, cost in faces]
    budget = sum(minima) + extra
    selected = _minimum_arbitrary_count_allocation(costs, minima, budget, 3)

    def objective(counts: Sequence[int]) -> Fraction:
        return sum((c / n for c, n in zip(costs, counts, strict=True)), Fraction(0))

    feasible = []
    for extras in combinations_with_replacement(range(len(faces)), extra):
        additions = Counter(extras)
        counts = [floor + additions[i] for i, floor in enumerate(minima)]
        if len(set(counts)) <= 3:
            feasible.append(objective(counts))
    if not feasible:
        assert selected is None
    else:
        assert selected is not None and sum(selected) == budget and len(set(selected)) <= 3
        assert all(count >= floor for floor, count in zip(minima, selected, strict=True))
        assert objective(selected) == min(feasible)


def test_large_finite_budget_search_for_three_distinct_counts():
    space = BezierSpace.simplex(2, degree=5)
    counts = finite_skeleton_counts(space, 10**10, max_distinct_counts=3)
    assert Counter(counts.values()) == {145708149: 3, 1371089650: 3, 5449606603: 1}


def test_large_budget_search_balances_equal_coefficients():
    space = BezierSpace.simplex(16, degree=1)
    base = 10**9
    counts = finite_skeleton_counts(space, 17 * base, max_distinct_counts=4)
    assert Counter(counts.values()) == {base: 17}
    counts = finite_skeleton_counts(space, 17 * base + 1, max_distinct_counts=4)
    assert Counter(counts.values()) == {base: 16, base + 1: 1}


def test_large_budget_windows_preserve_exact_comparisons_and_exhaustion(monkeypatch):
    from torch_bsf import _large_finite_counts as solver

    costs = [Fraction(cost) for cost in (1, 1, 4, 9)]
    minima = [2, 1, 3, 1]
    scale = 10**40
    assert _minimum_ordered_count_allocation(costs, minima, 7 * scale + 1, 3) == [
        scale,
        scale,
        2 * scale,
        3 * scale + 1,
    ]
    assert _minimum_ordered_count_allocation(costs, minima, 7 * scale + 2, 3) == [
        scale,
        scale,
        2 * scale + 1,
        3 * scale + 1,
    ]
    assert solver._minimum_large_budget_count_allocation([Fraction(0), *costs[1:]], minima, 20, 3) is None
    assert solver._minimum_large_budget_count_allocation(costs, minima, 20, 3) is None
    monkeypatch.setattr(solver, "_LARGE_COUNT_WORK_LIMIT", 1)
    with pytest.raises(ValueError, match="exceeds the work limit"):
        _minimum_ordered_count_allocation(costs, minima, 7 * scale + 2, 3)


def test_large_budget_search_outward_root_comparisons(monkeypatch):
    from decimal import Decimal, localcontext

    from torch_bsf import _large_finite_counts as solver

    terms = (Fraction(1), Fraction(2), Fraction(3))
    with localcontext() as context:
        context.prec = 80
        squared_sum = (1 + Decimal(2).sqrt() + Decimal(3).sqrt()) ** 2
        below = Fraction(int(squared_sum * 10**27), 10**27)
    assert solver._compare_root_sum(terms, below) == 1
    assert solver._compare_root_sum(terms, Fraction(0)) == 1
    assert solver._compare_root_sum((Fraction(1), Fraction(4)), Fraction(9)) == 0
    monkeypatch.setattr(solver, "_MAX_ROOT_PRECISION", 32)
    with pytest.raises(solver._WindowSearchLimit):
        solver._compare_root_sum(terms, below)


def test_large_finite_budget_search_with_zero_risk_and_three_counts():
    domain = SimploidalSet()
    vertices = [domain.add_vertex() for _ in range(4)]
    space = BezierSpace.on_set(domain, degree=1)
    weights = dict(zip(vertices, (0.0, 1.0, 4.0, 1.0), strict=True))
    scale = 10**45
    counts = finite_skeleton_counts(space, 4 * scale + 1, max_distinct_counts=3, evaluation_weights=weights)
    assert [counts[space.cell_id(vertex)] for vertex in vertices] == [1, scale, 2 * scale, scale]


def test_large_budget_search_uses_the_least_zero_group_total():
    from torch_bsf import _large_finite_counts as solver

    work = solver._Work(100)
    assert solver._least_zero_counts([(2, 1), (3, 2)], 5, 12, work) == (3, 2)
    assert solver._least_zero_counts([(2, 1), (10, 1)], 6, 13, work) is None
    assert solver._minimum_large_budget_count_allocation([Fraction(0)] * 3, [1, 2, 3], 13, 2) == [5, 4, 4]
    assert solver._minimum_large_budget_count_allocation([Fraction(0)] * 3, [1, 2, 3], 6, 2) is None
    assert solver._minimum_large_budget_count_allocation([Fraction(-1)] * 3, [1, 2, 3], 100, 2) is None


@given(
    floors=st.lists(st.integers(1, 8), min_size=4, max_size=6),
    extra=st.integers(0, 5),
    offset=st.sampled_from([0, 10**20]),
    data=st.data(),
)
def test_ordered_count_solver_matches_exhaustive_allocations(
    floors: list[int], extra: int, offset: int, data: st.DataObject
) -> None:
    minima = [floor + offset for floor in sorted(floors)]
    size = len(minima)
    costs = sorted(data.draw(st.lists(st.fractions(0, 30, max_denominator=10), min_size=size, max_size=size)))
    limit = data.draw(st.integers(3, size - 1))
    budget = sum(minima) + extra

    def objective(counts: Sequence[int]) -> Fraction:
        return sum((c / n for c, n in zip(costs, counts, strict=True)), Fraction(0))

    feasible = []
    for extras in combinations_with_replacement(range(size), extra):
        additions = Counter(extras)
        counts = [floor + additions[i] for i, floor in enumerate(minima)]
        if len(set(counts)) <= limit:
            feasible.append(objective(counts))
    selected = _minimum_ordered_count_allocation(costs, minima, budget, limit)
    if not feasible:
        assert selected is None
    else:
        assert selected is not None and sum(selected) == budget and len(set(selected)) <= limit
        assert all(count >= floor for floor, count in zip(minima, selected, strict=True))
        assert objective(selected) == min(feasible)


def test_skeleton_lattice_cycles_through_proper_nodes():
    space = BezierSpace.simplex(1, degree=4)
    points = sample_skeleton(space, 12, method="lattice", allocation="finite", seed=1)
    alternate = sample_skeleton(space, 12, method="lattice", allocation="finite", seed=2)
    assert torch.equal(points.parameters, alternate.parameters)
    interior = points.parameters[(points.parameters > 0).all(dim=1)]
    nodes = torch.tensor([[0.75, 0.25], [0.5, 0.5], [0.25, 0.75]], dtype=torch.float64)
    assert len(interior) > len(nodes)
    assert torch.equal(interior, nodes[torch.arange(len(interior)) % len(nodes)])
    with pytest.raises(ValueError, match="requires allocation='finite'"):
        sample_skeleton(space, 12, method="lattice")


@pytest.mark.parametrize("assembled", [False, True])
def test_skeleton_lattice_identifies_all_proper_controls_of_a_product(assembled):
    if assembled:
        domain = SimploidalSet()
        top = domain.add_simploid((1, 1))
        space = BezierSpace.on_set(domain, degree={top: (3, 4)})
    else:
        space = BezierSpace.simploid((1, 1), degree=(3, 4))
    points = sample_skeleton(space, space.n_controls, method="lattice", allocation="finite")
    assert len(points) == space.n_controls
    coefficients = torch.arange(space.n_controls, dtype=torch.float64)[:, None]
    design = space.basis(points).to_dense()
    values = design @ coefficients
    result = fit_skeleton_regression(space, Samples(points, values)).require_success()
    # The minimum-budget fit solves the square global interpolation system.
    # Allow 64 p U backward error for basis evaluation, products and staged
    # SVD solves, then amplify it by the design's infinity-norm condition.
    atol = 64 * space.n_controls * U * torch.linalg.cond(design, p=math.inf).item() * coefficients.abs().max().item()
    torch.testing.assert_close(result.model.coefficients, coefficients, rtol=0, atol=atol)
    assert math.isfinite(skeleton_finite_sample_risk(space, points))


def test_skeleton_lattice_cubic_simplex_risk():
    space = BezierSpace.simplex(4, degree=3)
    points = sample_skeleton(space, 64, method="lattice", allocation="finite")
    assert skeleton_finite_sample_risk(space, points) == pytest.approx(2557 / 8400, rel=1e-12)


def test_exact_lattice_replication_reaches_cubic_simplex_optimum():
    space = BezierSpace.simplex(4, degree=3)
    points = sample_skeleton(space, 64, method="lattice", allocation="exact")
    replicates = Counter(tuple(row.tolist()) for row in points.parameters)
    by_dimension = Counter((sum(t > 0 for t in node) - 1, count) for node, count in replicates.items())
    assert by_dimension == {(0, 1): 5, (1, 1): 11, (1, 2): 9, (2, 3): 10}
    assert skeleton_finite_sample_risk(space, points) == pytest.approx(4871 / 16800, rel=1e-12)


def test_exact_lattice_replication_scales_past_dense_control_limit():
    space = BezierSpace.simploid((1,) * 10, degree=1)
    points = sample_skeleton(space, 1031, method="lattice", allocation="exact")
    replicates = Counter(map(tuple, points.parameters.tolist()))
    assert Counter(replicates.values()) == {1: 1017, 2: 7}


def test_exact_lattice_replication_preserves_face_and_node_order():
    space = BezierSpace.simploid((2, 1), degree=(3, 5))
    exact = sample_skeleton(space, space.n_controls, method="lattice", allocation="exact")
    finite = sample_skeleton(space, space.n_controls, method="lattice", allocation="finite")
    assert torch.equal(exact.parameters, finite.parameters)
    assert torch.equal(exact.cell_ids, finite.cell_ids)


def test_exact_lattice_replication_matches_dense_risk_for_mixed_degree_product():
    dimensions, degrees = (2, 1), (2, 3)
    bare = BezierSpace.simploid(dimensions, degree=degrees)
    domain = SimploidalSet()
    top = domain.add_simploid(dimensions)
    assembled = BezierSpace.on_set(domain, degree={top: degrees})
    weights = {top: 1}
    n = 57
    bare_points = sample_skeleton(bare, n, method="lattice", allocation="exact")
    assembled_points = sample_skeleton(assembled, n, method="lattice", allocation="exact", evaluation_weights=weights)
    assert skeleton_finite_sample_risk(bare, bare_points) == pytest.approx(
        skeleton_finite_sample_risk(assembled, assembled_points, evaluation_weights=weights), rel=1e-12
    )


def test_exact_lattice_replication_uses_assembled_evaluation_weights():
    domain = SimploidalSet()
    segment = domain.add_simplex(1)
    space = BezierSpace.on_set(domain, degree=2)
    vertex = space.cell_id(segment.face(0, 0))
    points = sample_skeleton(space, 7, method="lattice", allocation="exact", evaluation_weights={vertex: 1})
    counts = Counter(points.cell_ids.tolist())
    assert counts[vertex] == 5
    assert sorted(counts.values()) == [1, 1, 5]
    assert skeleton_finite_sample_risk(space, points, evaluation_weights={vertex: 1}) == pytest.approx(1 / 5, rel=1e-12)


def test_regular_glued_lattice_accumulates_shared_vertex_risk():
    domain = SimploidalSet()
    left, right = domain.add_simplex(1), domain.add_simplex(1)
    shared = domain.identify(left.face(0, 0), right.face(0, 1))
    space = BezierSpace.on_set(domain, degree=2)
    weights = {left: 1, right: 3}
    points = sample_skeleton(space, 7, method="lattice", allocation="exact", evaluation_weights=weights)
    counts = Counter(points.cell_ids.tolist())
    # After doubling the right midpoint, the shared vertex wins the exact
    # three-way tie with the two midpoints by fitting order.
    assert counts[space.cell_id(left)] == 1
    assert counts[space.cell_id(right)] == 2
    assert counts[space.cell_id(shared)] == 2
    assert skeleton_finite_sample_risk(space, points, evaluation_weights=weights) == pytest.approx(8 / 15, rel=1e-12)


def test_regular_glued_lattice_scales_past_dense_control_limit():
    domain = SimploidalSet()
    edges = [domain.add_simplex(1) for _ in range(180)]
    space = BezierSpace.on_set(domain, degree=2)
    points = sample_skeleton(space, 570, method="lattice", allocation="exact")
    counts = Counter(points.cell_ids.tolist())
    assert space.n_controls == 540
    assert len(counts) == 540
    assert {i for i, count in counts.items() if count == 2} == {space.cell_id(e) for e in edges[:30]}
    assert max(counts.values()) == 2


def test_lattice_replication_accounts_for_endpoint_cross_terms_on_a_loop():
    domain = SimploidalSet()
    loop = domain.add_simplex(1)
    vertex = domain.identify(loop.face(0, 0), loop.face(0, 1))
    space = BezierSpace.on_set(domain, degree=2)
    points = sample_skeleton(space, 5, method="lattice", allocation="exact")
    assert Counter(points.cell_ids.tolist()) == {space.cell_id(vertex): 2, space.cell_id(loop): 3}
    assert skeleton_finite_sample_risk(space, points) == pytest.approx(5 / 18, rel=1e-12)


def test_identified_cardinal_energies_match_rational_assembly_on_a_product(monkeypatch):
    from torch_bsf import sampling

    domain = SimploidalSet()
    square = domain.add_simploid((1, 1))
    domain.identify(square.face(0, 0).face(0, 0), square.face(0, 1).face(0, 1))
    space = BezierSpace.on_set(domain, degree=2)

    assert sampling._can_sum_chart_lattice_energies(space)
    points, costs, _ = sampling._exact_lattice_design(space, False, None, require_certified=True)
    monkeypatch.setattr(sampling, "_IDENTIFIED_LATTICE_WORK_LIMIT", 0)
    dense_points, dense_costs, _ = sampling._exact_lattice_design(space, False, None, require_certified=True)

    assert torch.equal(points.cell_ids, dense_points.cell_ids)
    assert torch.equal(points.parameters, dense_points.parameters)
    assert costs == dense_costs


def test_identified_lattice_inversion_can_use_large_exact_loop_cardinals():
    from torch_bsf.sampling import minimum_skeleton_risk_budget

    domain = SimploidalSet()
    loop = domain.add_simplex(1)
    domain.identify(loop.face(0, 0), loop.face(0, 1))
    space = BezierSpace.on_set(domain, degree=20)

    assert minimum_skeleton_risk_budget(space, 10**25, allocation="exact") == 20
    assert len(sample_skeleton(space, 22, allocation="exact", method="lattice")) == 22

    rank_deficient = BezierSpace.on_set(domain, degree=45)
    assert minimum_skeleton_risk_budget(rank_deficient, 10**50, allocation="exact") == 45
    with pytest.raises(ValueError, match="rank-deficient design"):
        sample_skeleton(rank_deficient, 45, allocation="exact", method="lattice")

    deficient_after_repeats = BezierSpace.on_set(domain, degree=35)
    assert len(sample_skeleton(deficient_after_repeats, 35, allocation="exact", method="lattice")) == 35
    with pytest.raises(ValueError, match="rank-deficient design"):
        sample_skeleton(deficient_after_repeats, 100, allocation="exact", method="lattice")


@pytest.mark.parametrize(("degree", "slack"), [(7, 0), (9, 1)])
def test_identified_product_checks_only_the_proper_rank(degree, slack):
    from torch_bsf.sampling import minimum_skeleton_risk_budget

    domain = SimploidalSet()
    product_cell = domain.add_simploid((1, 1, 1, 1))
    low = high = product_cell
    for _ in range(4):
        low = low.face(0, 0)
        high = high.face(0, 1)
    domain.identify(low, high)
    space = BezierSpace.on_set(domain, degree=degree)
    budget = minimum_skeleton_risk_budget(space, 10**10, allocation="exact")
    assert budget == (degree + 1) ** 4 - 1
    assert len(sample_skeleton(space, budget + slack, allocation="exact", method="lattice")) == budget + slack


def test_identified_simplex_rank_check_skips_boundary_columns():
    domain = SimploidalSet()
    simplex = domain.add_simplex(6)
    first = last = simplex
    for dimension in range(6, 0, -1):
        first = first.face(0, 0)
        last = last.face(0, dimension)
    domain.identify(first, last)
    space = BezierSpace.on_set(domain, degree=12)
    assert space.n_controls == 18563
    assert len(sample_skeleton(space, space.n_controls, allocation="exact", method="lattice")) == space.n_controls


def test_lattice_rank_near_cutoff_uses_the_default_fitting_design():
    domain = SimploidalSet()
    loop = domain.add_simplex(1)
    domain.identify(loop.face(0, 0), loop.face(0, 1))
    space = BezierSpace.on_set(domain, degree=32)
    size = 941
    nodes, costs, _ = sampling._exact_lattice_design(space, False, None)
    repeats = sampling._minimum_risk_counts(size, [1] * space.n_controls, costs)
    rows = torch.repeat_interleave(torch.arange(space.n_controls), torch.tensor(repeats))
    points = Points(nodes.parameters[rows], nodes.cell_ids[rows])
    result = fit_skeleton_regression(space, Samples(points, torch.zeros((size, 1), dtype=torch.float64)))
    if result.faces[space.cell_id(loop)].diagnostics.data.rank == 31:
        sampled = sample_skeleton(space, size, allocation="exact", method="lattice")
        assert torch.equal(sampled.parameters, points.parameters)
    else:
        with pytest.raises(ValueError, match="rank-deficient design"):
            sample_skeleton(space, size, allocation="exact", method="lattice")


def test_lattice_rank_rejects_unresolved_blocks_at_the_work_limit(monkeypatch):
    domain = SimploidalSet()
    loop = domain.add_simplex(1)
    domain.identify(loop.face(0, 0), loop.face(0, 1))
    space = BezierSpace.on_set(domain, degree=12)
    monkeypatch.setattr(sampling, "_ASSEMBLED_RISK_ENTRIES", 100)
    with pytest.raises(ValueError, match="proper-design rank check limit"):
        sample_skeleton(space, space.n_controls, allocation="exact", method="lattice")

    monkeypatch.setattr(sampling, "_ASSEMBLED_RISK_ENTRIES", 1)
    relative = torch.finfo(torch.float64).eps / 100
    factor = torch.diag(torch.tensor((1.0, relative), dtype=torch.float64))
    norms = factor.square().sum(dim=1)
    with pytest.raises(ValueError, match="proper-design rank check limit"):
        sampling._replicated_lattice_block_full_rank([(factor, relative, norms)], [1, 2])

    cid, proper = sampling._skeleton_stages(space)[-1]
    with pytest.raises(ValueError, match="proper-design rank check limit"):
        sampling._fitting_lattice_rank(space, cid, proper, torch.empty(0, 2), [1] * len(proper))


def test_identified_lattice_work_ignores_unevaluated_cross_moments():
    from torch_bsf.sampling import minimum_skeleton_risk_budget

    domain = SimploidalSet()
    for _ in range(40):
        loop = domain.add_simplex(1)
        vertex = loop.face(0, 0)
        domain.identify(vertex, loop.face(0, 1))
    space = BezierSpace.on_set(domain, degree=30)
    weights = {next(i for i, cell in enumerate(space.cells) if not cell.dimensions): 1.0}
    budget = minimum_skeleton_risk_budget(space, 1, allocation="exact", evaluation_weights=weights)
    assert budget == 1200
    assert len(sample_skeleton(space, budget, allocation="exact", method="lattice", evaluation_weights=weights)) == budget
    assert minimum_skeleton_risk_budget(space, 10**30, allocation="exact") == budget
    assert len(sample_skeleton(space, budget, allocation="exact", method="lattice")) == budget


def test_identified_lattice_reuses_squared_moments_on_unmodified_factors():
    from torch_bsf.sampling import minimum_skeleton_risk_budget

    domain = SimploidalSet()
    left, right = [domain.add_simploid((1, 1)) for _ in range(2)]
    for chart in (left, right):
        domain.identify(chart.face(0, 0), chart.face(0, 1))
    space = BezierSpace.on_set(domain, degree={left: (1, 30), right: (1, 31)})
    budget = minimum_skeleton_risk_budget(space, 10**30, allocation="exact")
    assert budget == 63
    assert len(sample_skeleton(space, budget, allocation="exact", method="lattice")) == budget


def test_rational_lattice_work_ignores_unevaluated_inactive_charts():
    from torch_bsf.sampling import minimum_skeleton_risk_budget

    domain = SimploidalSet()
    cube = domain.add_simploid((1,) * 6)
    corners = []
    for bits in product(range(2), repeat=6):
        vertex = cube
        for bit in bits:
            vertex = vertex.face(0, bit)
        corners.append(vertex)
    first, *others = corners
    for vertex in others:
        first = domain.identify(first, vertex)
    square = domain.add_simploid((1, 1))
    edge = square.face(0, 0)
    domain.degenerate(edge, edge.face(0, 0), 0, -1)
    space = BezierSpace.on_set(domain, degree=1)
    weights = {next(i for i, cell in enumerate(space.cells) if not cell.dimensions): 1.0}
    budget = minimum_skeleton_risk_budget(space, 1, allocation="exact", evaluation_weights=weights)
    assert budget == 4
    assert len(sample_skeleton(space, budget, allocation="exact", method="lattice", evaluation_weights=weights)) == budget


def test_lattice_replication_handles_a_collapsed_face_and_a_bare_point():
    domain = SimploidalSet()
    square = domain.add_simploid((1, 1))
    edge = square.face(0, 0)
    collapsed = domain.degenerate(edge, edge.face(0, 0), 0, -1).base
    space = BezierSpace.on_set(domain, degree=1)
    vertex = space.cell_id(collapsed)
    points = sample_skeleton(space, 5, method="lattice", allocation="exact", evaluation_weights={vertex: 1})
    assert Counter(points.cell_ids.tolist())[vertex] == 3
    point = BezierSpace.simplex(0, degree=1)
    assert len(sample_skeleton(point, 3, method="lattice", allocation="exact")) == 3


def test_exact_lattice_replication_validates_the_request():
    space = BezierSpace.simplex(1, degree=2)
    with pytest.raises(ValueError, match="requires method='lattice'"):
        sample_skeleton(space, 6, allocation="exact")
    with pytest.raises(ValueError, match="takes no explicit ratio"):
        sample_skeleton(space, 6, allocation="exact", method="lattice", ratio=[1, 1])
    with pytest.raises(ValueError, match="n must be an integer >= 3"):
        sample_skeleton(space, 2, allocation="exact", method="lattice")


def test_exact_lattice_replication_checks_dense_limits_and_conditioning(monkeypatch):
    domain = SimploidalSet()
    loop = domain.add_simplex(1)
    domain.identify(loop.face(0, 0), loop.face(0, 1))
    wide = BezierSpace.on_set(domain, degree=513)
    with pytest.raises(ValueError, match="exceeds the dense risk limits"):
        sample_skeleton(wide, wide.n_controls, method="lattice", allocation="exact")
    ill_conditioned = BezierSpace.on_set(domain, degree=20)
    monkeypatch.setattr("torch_bsf.sampling._IDENTIFIED_LATTICE_WORK_LIMIT", 0)
    monkeypatch.setattr("torch_bsf._rational_lattice._RATIONAL_LATTICE_CONTROLS", 0)
    with pytest.raises(ValueError, match="ill-conditioned"):
        sample_skeleton(ill_conditioned, ill_conditioned.n_controls, method="lattice", allocation="exact")


@pytest.mark.parametrize(
    "weights", [{}, {0: -1}, {0: float("nan")}, {0: float("inf")}, {0: 0}, {0: True}, {0: "1"}, {99: 1}, {True: 1}, [1]]
)
def test_skeleton_evaluation_weights_are_validated(weights):
    space = _two_glued_segments()
    with pytest.raises(ValueError):
        skeleton_risk_coefficients(space, evaluation_weights=weights)
    with pytest.raises(ValueError):
        sample_skeleton(space, 0, ratio=[1, 1], evaluation_weights=weights)
    with pytest.raises(ValueError):
        sample_skeleton(space, 0, cell_weights=weights)


def test_assembled_weight_aliases_and_normalization():
    domain = SimploidalSet()
    segment = domain.add_simplex(1)
    space = BezierSpace.on_set(domain, degree=2)
    cid = space.cell_id(segment)
    expected = skeleton_risk_coefficients(space)
    aliases: dict[int | Simploid, float] = {cid: 2, segment: 3}
    assert skeleton_risk_coefficients(space, evaluation_weights=aliases) == expected
    p = sample_skeleton(space, 5, cell_weights=aliases, seed=0)
    assert p.cell_ids.tolist() == [cid] * 5
    with pytest.raises(ValueError, match="positive sum"):
        overflowing: dict[int | Simploid, float] = {cid: 1e308, segment: 1e308}
        skeleton_risk_coefficients(space, evaluation_weights=overflowing)
    with pytest.raises(ValueError, match="belong"):
        skeleton_risk_coefficients(space, evaluation_weights={SimploidalSet().add_vertex(): 1})


def test_skeleton_zero_cells_and_zero_groups_have_different_optima():
    domain = SimploidalSet()
    segment = domain.add_simplex(1)
    linear = BezierSpace.on_set(domain, degree=1)
    vertex = linear.cell_id(segment.face(0, 0))
    weights = {vertex: 1}
    cells = skeleton_risk_coefficients(linear, evaluation_weights=weights, allocation="cell")
    assert sorted(cells.values()) == [0, 1]
    assert skeleton_risk_coefficients(linear, evaluation_weights=weights) == (2, 0)
    assert optimal_skeleton_ratio(linear, evaluation_weights=weights, allocation="dimension").ratio == (1, 0)
    assert len(sample_skeleton(linear, 6, evaluation_weights=weights)) == 6
    with pytest.raises(ValueError, match="zero-risk active cells.*infimum"):
        optimal_skeleton_ratio(linear, evaluation_weights=weights, allocation="cell")
    quadratic = BezierSpace.on_set(domain, degree=2)
    assert skeleton_risk_coefficients(quadratic, evaluation_weights=weights) == (2, 0)
    with pytest.raises(ValueError, match="zero-risk active groups.*infimum"):
        optimal_skeleton_ratio(quadratic, evaluation_weights=weights, allocation="dimension")
    with pytest.raises(ValueError, match="Pass ratio explicitly"):
        sample_skeleton(quadratic, 10, evaluation_weights=weights)
    points = sample_skeleton(quadratic, 30, ratio=[1, 1], evaluation_weights=weights, seed=0)
    result = fit_skeleton_regression(quadratic, Samples(points, torch.ones(30, 1))).require_success()
    assert len(result.faces) == 3


def test_assembled_sampling_validates_allocation_controls():
    space = _two_glued_segments()
    with pytest.raises(ValueError, match="mutually exclusive"):
        sample_skeleton(space, 2, ratio=[1, 1], cell_weights={0: 1})
    triangle_domain = SimploidalSet()
    triangle = triangle_domain.add_simplex(2)
    linear = BezierSpace.on_set(triangle_domain, degree=1)
    with pytest.raises(ValueError, match="proper controls"):
        sample_skeleton(linear, 2, cell_weights={triangle: 1})
    with pytest.raises(ValueError, match="without active cells"):
        sample_skeleton(linear, 2, ratio=[0, 0, 1])
    with pytest.raises(ValueError, match="allocation"):
        skeleton_risk_coefficients(space, allocation="wrong")  # type: ignore[call-overload]
    with pytest.raises(ValueError, match="allocation"):
        optimal_skeleton_ratio(space, allocation="wrong")  # type: ignore[arg-type]
    bare = BezierSpace.simplex(1, degree=2)
    with pytest.raises(ValueError, match="addressable faces"):
        skeleton_risk_coefficients(bare, allocation="cell")
    with pytest.raises(ValueError, match="addressable faces"):
        sample_skeleton(bare, 2, cell_weights={0: 1})


def test_assembled_risk_limits_do_not_prevent_explicit_sampling(monkeypatch):
    from tests.simploidal_risk import _space

    space = _space("torus", 2)
    monkeypatch.setattr(sampling, "_ASSEMBLED_RISK_CONTROLS", 1)
    with pytest.raises(ValueError, match="dense limit"):
        skeleton_risk_coefficients(space)
    assert len(sample_skeleton(space, 2, ratio=[1, 1, 1], seed=0)) == 2
    assert len(sample_skeleton(space, 2, cell_weights={0: 1}, seed=0)) == 2
    monkeypatch.setattr(sampling, "_ASSEMBLED_RISK_CONTROLS", 512)
    monkeypatch.setattr(sampling, "_ASSEMBLED_RISK_ENTRIES", 1)
    with pytest.raises(ValueError, match="dense limit"):
        skeleton_risk_coefficients(space)


def test_assembled_risk_rejects_unreliable_computations(monkeypatch):
    domain = SimploidalSet()
    domain.add_simplex(2)
    high = BezierSpace.on_set(domain, degree=16)
    with pytest.raises(ValueError, match="unreliable"):
        skeleton_risk_coefficients(high)
    assert len(sample_skeleton(high, 3, ratio=[1, 1, 1], seed=0)) == 3
    from tests.simploidal_risk import _space

    space = _space("torus", 2)
    with (
        patch("torch_bsf.sampling._gram_condition", side_effect=OverflowError),
        pytest.raises(ValueError, match="unreliable"),
    ):
        skeleton_risk_coefficients(space)
    with (
        patch("torch.linalg.cond", return_value=torch.tensor(1e30)),
        pytest.raises(ValueError, match="propagated roundoff"),
    ):
        skeleton_risk_coefficients(space)
    with (
        patch("torch.linalg.cholesky", side_effect=torch.linalg.LinAlgError("failed")),
        pytest.raises(ValueError, match="factorization failed"),
    ):
        skeleton_risk_coefficients(space)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_assembled_risk_rejects_nonfinite_propagation_before_conditioning(value):
    from tests.simploidal_risk import _space

    space = _space("torus", 2)
    with (
        patch(
            "torch.linalg.solve_triangular",
            return_value=torch.full((space.n_controls, space.n_controls), value, dtype=torch.float64),
        ),
        patch("torch.linalg.cond") as condition,
        pytest.raises(ValueError, match="unreliable.*propagation is not finite"),
    ):
        skeleton_risk_coefficients(space)
    condition.assert_not_called()


@pytest.mark.parametrize("value", [float("nan"), float("inf"), 1e308])
def test_assembled_risk_rejects_invalid_propagation_condition(value):
    from tests.simploidal_risk import _space

    with (
        patch("torch.linalg.cond", return_value=torch.tensor(value, dtype=torch.float64)),
        pytest.raises(ValueError, match="unreliable"),
    ):
        skeleton_risk_coefficients(_space("torus", 2))


@pytest.mark.parametrize("method", ["random", "sobol"])
def test_single_vertex_skeleton(method):
    space = BezierSpace.simplex(0, degree=0)
    assert skeleton_risk_coefficients(space) == (1,)
    assert optimal_skeleton_ratio(space, allocation="cell").cell_weights == {0: 1}
    points = sample_skeleton(space, 4, seed=0, method=method)
    assert points.parameters.shape == (4, 0) and points.cell_ids.tolist() == [0] * 4
    result = fit_skeleton_regression(space, Samples(points, [1, 2, 3, 4])).require_success()
    assert list(result.faces) == [0]
    assert result.model.coefficients.item() == pytest.approx(2.5)


def test_assembled_risk_rejects_nonfinite_trace():
    solve = torch.linalg.solve_triangular

    def overflow_trace(a, b, **kwargs):
        result = solve(a, b, **kwargs)
        return result if kwargs.get("unitriangular") else torch.full_like(result, float("inf"))

    with (
        patch("torch.linalg.solve_triangular", side_effect=overflow_trace),
        pytest.raises(ValueError, match="not finite"),
    ):
        from tests.simploidal_risk import _space

        skeleton_risk_coefficients(_space("torus", 2))


@pytest.mark.parametrize("weight", [Fraction(1, 2), np.float64(0.5)])
def test_assembled_sampling_and_evaluation_accept_real_weights(weight):
    space = _two_glued_segments()
    weights = {cid: weight for cid in space.main_cells}
    assert skeleton_risk_coefficients(space, evaluation_weights=weights) == skeleton_risk_coefficients(space)
    points = sample_skeleton(space, 8, cell_weights=weights, seed=0)
    assert len(points) == 8 and set(points.cell_ids.tolist()) == set(space.main_cells)


@pytest.mark.parametrize("weight", [10**1000, Fraction(1, 10**1000)])
def test_assembled_weight_conversion_fails_with_value_error(weight):
    space = _two_glued_segments()
    with pytest.raises(ValueError, match="evaluation_weights"):
        skeleton_risk_coefficients(space, evaluation_weights={space.main_cells[0]: weight})
    with pytest.raises(ValueError, match="cell_weights"):
        sample_skeleton(space, 1, cell_weights={space.main_cells[0]: weight})


@pytest.mark.parametrize("weights", [(1.0, 5e-324), (1.0, 2.3e-308), (1e308, 1e-308)])
def test_assembled_positive_risk_underflow_is_not_a_structural_zero(weights):
    from tests.simploidal_risk import _space

    space = _space("disconnected", 2)
    evaluation = dict(zip(space.main_cells, weights, strict=True))
    with pytest.raises(ValueError, match="underflow"):
        skeleton_risk_coefficients(space, evaluation_weights=evaluation, allocation="cell")
    with pytest.raises(ValueError, match="underflow"):
        optimal_skeleton_ratio(space, evaluation_weights=evaluation, allocation="cell")


def test_assembled_small_normal_risks_retain_relative_precision():
    from tests.simploidal_risk import _space

    space = _space("disconnected", 2)
    left, right = space.main_cells
    coefficients = skeleton_risk_coefficients(space, evaluation_weights={left: 1.0, right: 1e-300}, allocation="cell")
    assert coefficients[right] == pytest.approx(1e-300, rel=1e-6, abs=0)
    for _, _, vertex, _ in space._topology[right]:
        assert coefficients[vertex] == pytest.approx(1.25e-301, rel=1e-6, abs=0)
    # A subnormal raw weight is harmless when its normalized measure is exactly representable.
    assert skeleton_risk_coefficients(BezierSpace.simplex(0, degree=0), evaluation_weights={0: 5e-324}) == (1.0,)


@pytest.fixture(scope="module")
def assembled_space_factory():
    from tests.simploidal_risk import _space

    return _space


@given(
    kind=st.sampled_from(["chain", "loop", "triangles", "mixed", "sphere", "torus", "vertices", "isolated"]),
    degree=st.integers(1, 3),
    n=st.integers(0, 60),
    seed=seeds(),
    method=st.sampled_from(["random", "sobol"]),
    data=st.data(),
)
def test_assembled_skeleton_allocation_property(assembled_space_factory, kind, degree, n, seed, method, data):
    space = assembled_space_factory(kind, degree)
    levels = max(sum(c.dimensions) for c in space.cells) + 1
    # Proper-control cardinalities are the independent combinatorial formula in the theorem.
    active = [
        cid
        for cid, c in enumerate(space.cells)
        if math.prod(comb(d - 1, a) for a, d in zip(c.dimensions, c.degree, strict=True))
    ]
    groups = [[cid for cid in active if sum(space.cells[cid].dimensions) == m] for m in range(levels)]
    scores = data.draw(st.lists(st.integers(1, 10), min_size=levels, max_size=levels))
    ratio = [score if group else 0 for score, group in zip(scores, groups, strict=True)]
    state = torch.random.get_rng_state().clone()
    points = sample_skeleton(space, n, ratio=ratio, method=method, seed=seed)
    assert torch.equal(torch.random.get_rng_state(), state)
    assert len(points) == n and set(points.cell_ids.tolist()).issubset(active)
    repeat = sample_skeleton(space, n, ratio=ratio, method=method, seed=seed)
    assert torch.equal(points.parameters, repeat.parameters) and torch.equal(points.cell_ids, repeat.cell_ids)
    for m, group in enumerate(groups):
        counts = [int((points.cell_ids == cid).sum()) for cid in group]
        quota = n * ratio[m] / sum(ratio)
        assert math.floor(quota) <= sum(counts) <= math.ceil(quota)
        if counts:
            assert max(counts) - min(counts) <= 1
    for cid in active:
        local = points.parameters[points.cell_ids == cid]
        for block in _blocks(space.cells[cid].dimensions):
            # Positive sum followed by division: the sum has at most block.width roundings.
            tolerance = 8 * len(block) * 2**-53
            assert torch.allclose(local[:, block].sum(1), torch.ones(len(local), dtype=torch.float64), rtol=0, atol=tolerance)


@pytest.mark.parametrize("negative", [Fraction(-1, 10**1000)])
def test_assembled_negative_weight_cannot_underflow_into_zero(negative):
    space = _two_glued_segments()
    left, right = space.main_cells
    weights = {left: 1.0, right: negative}
    with pytest.raises(ValueError, match="evaluation_weights.*nonnegative"):
        skeleton_risk_coefficients(space, evaluation_weights=weights)
    with pytest.raises(ValueError, match="cell_weights.*nonnegative"):
        sample_skeleton(space, 4, cell_weights=weights)


def test_auto_allocation_prefers_cells_and_reuses_a_stable_plan():
    from torch_bsf import SkeletonAllocation

    space = _two_glued_segments()
    plan = optimal_skeleton_ratio(space)
    manual = optimal_skeleton_ratio(space, allocation="cell")
    dimension = optimal_skeleton_ratio(space, allocation="dimension")
    assert isinstance(plan, SkeletonAllocation) and isinstance(dimension, SkeletonAllocation)
    assert plan.strategy == "cell" and plan.fallback_reason is None
    assert plan.cell_weights == manual.cell_weights
    assert dimension.strategy == "dimension" and dimension.fallback_reason is None
    c = skeleton_risk_coefficients(space, allocation="cell")
    cell_risk = sum(value / plan.cell_weights[cid] for cid, value in c.items())
    dimension_risk = sum(value / dimension.cell_weights[cid] for cid, value in c.items())
    assert cell_risk < dimension_risk
    # A group has at most three terms; Python 3.11 sum can differ from fsum by one ulp.
    expected_ratio = tuple(
        sum(q for cid, q in plan.cell_weights.items() if sum(space.cells[cid].dimensions) == m) for m in range(2)
    )
    assert plan.ratio == pytest.approx(expected_ratio, rel=3 * torch.finfo(torch.float64).eps, abs=0)
    with pytest.raises(TypeError):
        plan.cell_weights[0] = 0  # type: ignore[index]
    for selected in [plan, dimension]:
        points = sample_skeleton(space, 97, allocation=selected, seed=4)
        repeat = sample_skeleton(space, 97, allocation=selected.strategy, seed=4)
        assert torch.equal(points.parameters, repeat.parameters) and torch.equal(points.cell_ids, repeat.cell_ids)
    assert torch.equal(
        sample_skeleton(space, 97, seed=4).parameters, sample_skeleton(space, 97, allocation=plan, seed=4).parameters
    )


def test_auto_allocation_falls_back_only_when_dimension_groups_rescue_zero_cells():
    domain = SimploidalSet()
    segment = domain.add_simplex(1)
    space = BezierSpace.on_set(domain, degree=1)
    weights = {segment.face(0, 0): 1.0}
    plan = optimal_skeleton_ratio(space, evaluation_weights=weights)
    assert plan.strategy == "dimension" and plan.fallback_reason == "zero_cell_coefficients"
    assert plan.ratio == (1.0, 0.0) and list(plan.cell_weights.values()) == [0.5, 0.5]
    sampled = sample_skeleton(space, 7, allocation=plan, seed=6)
    direct = sample_skeleton(space, 7, allocation="dimension", evaluation_weights=weights, seed=6)
    assert torch.equal(sampled.parameters, direct.parameters) and torch.equal(sampled.cell_ids, direct.cell_ids)
    fit_skeleton_regression(space, Samples(sampled, torch.ones(7, 1))).require_success()
    with pytest.raises(ValueError, match="zero-risk active cells"):
        optimal_skeleton_ratio(space, allocation="cell", evaluation_weights=weights)
    quadratic = BezierSpace.on_set(domain, degree=2)
    with pytest.raises(ValueError, match="zero-risk active groups"):
        optimal_skeleton_ratio(quadratic, evaluation_weights=weights)


@pytest.mark.parametrize(
    "message", ["invalid evaluation_weights", "float64 underflow", "unreliable in float64", "dense limit"]
)
def test_auto_allocation_does_not_hide_errors_or_retry_the_same_risk_calculation(message):
    space = _two_glued_segments()
    with (
        patch("torch_bsf.sampling.skeleton_risk_coefficients", side_effect=ValueError(message)) as coefficients,
        pytest.raises(ValueError, match=message),
    ):
        optimal_skeleton_ratio(space)
    assert coefficients.call_count == 1


@pytest.mark.parametrize("method", ["random", "sobol"])
def test_auto_allocation_keeps_unassembled_fast_path_and_seeded_rows(method):
    space = BezierSpace.simploid((2, 1), degree=(3, 2))
    with patch(
        "torch_bsf.sampling._cell_risk_coefficients", side_effect=AssertionError("must not enumerate assembled controls")
    ):
        plan = optimal_skeleton_ratio(space)
        assert plan.strategy == "dimension" and plan.fallback_reason == "single_cell_fast_path"
        assert not plan.cell_weights
        points = sample_skeleton(space, 81, allocation=plan, method=method, seed=2)
        old = sample_skeleton(space, 81, ratio=plan.ratio, method=method, seed=2)
    assert torch.equal(points.parameters, old.parameters) and torch.equal(points.cell_ids, old.cell_ids)


def test_allocation_plan_space_and_explicit_share_validation():
    from dataclasses import replace

    space = _two_glued_segments()
    plan = optimal_skeleton_ratio(space)
    with pytest.raises(ValueError, match="incompatible space"):
        sample_skeleton(BezierSpace.simplex(1, degree=2), 4, allocation=plan)
    with pytest.raises(ValueError, match="mutually exclusive"):
        sample_skeleton(space, 4, allocation=plan, ratio=[1, 1])
    with pytest.raises(ValueError, match="mutually exclusive"):
        sample_skeleton(space, 4, allocation=plan, cell_weights={0: 1})
    with pytest.raises(ValueError, match="dimension allocation"):
        sample_skeleton(space, 4, allocation="cell", ratio=[1, 1])
    with pytest.raises(ValueError, match="cell_weights require"):
        sample_skeleton(space, 4, allocation="dimension", cell_weights={0: 1})
    with pytest.raises(ValueError, match="allocation"):
        sample_skeleton(space, 4, allocation="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="strategy"):
        sample_skeleton(space, 4, allocation=replace(plan, strategy="invalid"))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="addressable faces"):
        optimal_skeleton_ratio(BezierSpace.simplex(1, degree=2), allocation="cell")
    assert len(sample_skeleton(space, 4, allocation="cell", cell_weights={0: 1})) == 4


@given(n=st.integers(0, 150), seed=seeds(), method=st.sampled_from(["random", "sobol"]))
def test_auto_allocation_sampling_property(n, seed, method):
    space = _two_glued_segments()
    plan = optimal_skeleton_ratio(space)
    state = torch.random.get_rng_state().clone()
    points = sample_skeleton(space, n, allocation=plan, method=method, seed=seed)
    assert torch.equal(torch.random.get_rng_state(), state)
    assert len(points) == n
    counts = {cid: int((points.cell_ids == cid).sum()) for cid in plan.cell_weights}
    for cid, q in plan.cell_weights.items():
        quota = n * q
        assert math.floor(quota) <= counts[cid] <= math.ceil(quota)
    direct = sample_skeleton(space, n, allocation="auto", method=method, seed=seed)
    assert torch.equal(points.parameters, direct.parameters) and torch.equal(points.cell_ids, direct.cell_ids)


def test_closed_paths_retain_work_limits_and_explicit_sampling_bypasses(monkeypatch):
    from tests.simploidal_risk import _space

    triangle_domain = SimploidalSet()
    triangle_domain.add_simplex(2)
    regular = BezierSpace.on_set(triangle_domain, degree=2)
    monkeypatch.setattr(sampling, "_ASSEMBLED_RISK_CONTROLS", 1)
    with pytest.raises(ValueError, match="512 controls per simplex factor"):
        optimal_skeleton_ratio(regular)
    assert len(sample_skeleton(regular, 5, ratio=[1, 1, 0], seed=0)) == 5
    monkeypatch.setattr(sampling, "_ASSEMBLED_RISK_ENTRIES", 1)
    linear = _space("sphere", 1)
    with pytest.raises(ValueError, match="corner-pair limit"):
        optimal_skeleton_ratio(linear)
    assert len(sample_skeleton(linear, 5, ratio=[1, 0, 0], seed=0)) == 5
    # A single identified global corner is exactly constant; no pair expansion is needed.
    torus = _space("torus", 1)
    assert skeleton_risk_coefficients(torus, allocation="cell") == {0: 1.0}


@pytest.mark.parametrize("bad_trace", [float("nan"), float("inf"), -1.0])
def test_closed_incidence_rejects_nonphysical_factor_traces(bad_trace):
    domain = SimploidalSet()
    domain.add_simplex(2)
    space = BezierSpace.on_set(domain, degree=2)
    with (
        patch("torch_bsf.sampling._face_trace_sums", return_value=([bad_trace, bad_trace, 0.0], 1.0)),
        pytest.raises(ValueError, match="not finite|unreliable"),
    ):
        optimal_skeleton_ratio(space)


def test_incidence_condition_overflow_is_reported_as_numerical_failure():
    domain = SimploidalSet()
    domain.add_simplex(2)
    space = BezierSpace.on_set(domain, degree=2)
    with (
        patch("torch_bsf.sampling._gram_condition", side_effect=OverflowError),
        pytest.raises(ValueError, match="incidence risk is unreliable"),
    ):
        optimal_skeleton_ratio(space)


def test_robust_target_skips_unbounded_inversion_when_single_profile_exceeds_allowance(monkeypatch):
    from torch_bsf.sampling import minimum_robust_skeleton_risk_counts

    domain = SimploidalSet()
    vertices = [domain.add_vertex() for _ in range(3)]
    space = BezierSpace.on_set(domain, degree=1)

    def unexpected_inverse(*args):
        raise AssertionError("An infeasible allowed total does not need the unbounded inverse.")

    monkeypatch.setattr("torch_bsf.sampling._minimum_target_risk_budget", unexpected_inverse)
    with pytest.raises(ValueError, match="within max_additional_rows"):
        minimum_robust_skeleton_risk_counts(space, Fraction(1, 2**8192), [dict.fromkeys(vertices, 1.0)], max_additional_rows=1)
    monkeypatch.undo()
    counts = minimum_robust_skeleton_risk_counts(space, Fraction(1, 2), [dict.fromkeys(vertices, 1.0)], max_additional_rows=3)
    assert counts == dict.fromkeys(map(space.cell_id, vertices), 2)


def test_robust_target_with_allowance_decomposes_disjoint_binding_profiles():
    from torch_bsf.sampling import minimum_robust_skeleton_risk_counts

    domain = SimploidalSet()
    points = [domain.add_vertex() for _ in range(30)]
    space = BezierSpace.on_set(domain, degree=1)
    pairs = list(zip(points[::2], points[1::2], strict=True))
    profiles = [dict.fromkeys(pair, 1.0) for pair in pairs]
    target = Fraction(3, 4)
    counts = minimum_robust_skeleton_risk_counts(space, target, profiles, max_additional_rows=15)
    assert all(sorted(counts[space.cell_id(point)] for point in pair) == [1, 2] for pair in pairs)
    with pytest.raises(ValueError, match="within max_additional_rows"):
        minimum_robust_skeleton_risk_counts(space, target, profiles, max_additional_rows=14)


def test_robust_target_with_allowance_keeps_the_exact_interval_solver(monkeypatch):
    from torch_bsf.sampling import minimum_robust_skeleton_risk_counts

    domain = SimploidalSet()
    points = [domain.add_vertex() for _ in range(10)]
    space = BezierSpace.on_set(domain, degree=1)
    profiles = [dict.fromkeys(points[start : start + 3], 1.0) for start in range(8)]

    def unexpected_bounded_search(*args):
        raise AssertionError("One-row interval constraints have an exact direct solver.")

    monkeypatch.setattr("torch_bsf.sampling._minimum_bounded_robust_counts", unexpected_bounded_search)
    counts = minimum_robust_skeleton_risk_counts(space, Fraction(7, 8), profiles, max_additional_rows=3)
    assert sum(counts.values()) == 13
    with pytest.raises(ValueError, match="within max_additional_rows"):
        minimum_robust_skeleton_risk_counts(space, Fraction(7, 8), profiles, max_additional_rows=2)


def test_capped_robust_pairs_keep_the_bipartite_cover_solver(monkeypatch):
    from torch_bsf.sampling import minimum_robust_skeleton_risk_counts

    domain = SimploidalSet()
    points = [domain.add_vertex() for _ in range(28)]
    space = BezierSpace.on_set(domain, degree=1)
    profiles = [{left: 1.0, right: 1.0} for left in points[:14] for right in points[14:]]

    def unexpected_generic_search(*args):
        raise AssertionError("The bipartite cover should run before the generic search.")

    monkeypatch.setattr("torch_bsf.sampling._minimum_bounded_robust_counts", unexpected_generic_search)
    counts = minimum_robust_skeleton_risk_counts(space, Fraction(3, 4), profiles, max_additional_rows=14)
    assert sorted(counts.values()) == [1] * 14 + [2] * 14
    with pytest.raises(ValueError, match="within max_additional_rows"):
        minimum_robust_skeleton_risk_counts(space, Fraction(3, 4), profiles, max_additional_rows=13)


def test_robust_targets_discard_duplicate_looser_profiles():
    from torch_bsf.sampling import minimum_robust_skeleton_risk_counts

    domain = SimploidalSet()
    points = [domain.add_vertex() for _ in range(4)]
    space = BezierSpace.on_set(domain, degree=1)
    profiles = [{left: 1.0, right: 1.0} for left, right in zip(points[:-1], points[1:], strict=True)]
    target = Fraction(1, 10**8)
    expected = minimum_robust_skeleton_risk_counts(space, target, profiles)
    assert minimum_robust_skeleton_risk_counts(space, [target] * 3 + [2 * target], [*profiles, profiles[0]]) == expected
    assert minimum_robust_skeleton_risk_counts(space, [2 * target] + [target] * 3, [profiles[0], *profiles]) == expected


def test_bounded_robust_branch_stops_before_copying_ruled_out_siblings(monkeypatch):
    from torch_bsf import _robust_risk_budget as robust

    original = robust._bounded_profile_children

    def first_child_only(counts, support):
        yield next(original(counts, support))
        raise AssertionError("A one-row optimum rules out every other one-row candidate.")

    monkeypatch.setattr(robust, "_bounded_profile_children", first_child_only)
    profiles = (((0, Fraction(1)), (2, Fraction(1, 2))), ((0, Fraction(1)), (3, Fraction(1, 2))))
    assert robust._minimum_bounded_robust_counts(profiles, [1] * 4, Fraction(1), 2) == (2, 1, 1, 1)


def test_robust_count_cap_accounts_for_unary_floor_raises_and_odd_edges():
    from torch_bsf.sampling import minimum_robust_skeleton_risk_counts

    domain = SimploidalSet()
    a, b, c = [domain.add_vertex() for _ in range(3)]
    space = BezierSpace.on_set(domain, degree=1)
    with pytest.raises(ValueError, match="within max_additional_rows"):
        minimum_robust_skeleton_risk_counts(space, Fraction(1, 4), [{a: 1}], max_additional_rows=2)
    edges = [dict.fromkeys(pair, 1) for pair in ((a, b), (b, c), (c, a))]
    counts = minimum_robust_skeleton_risk_counts(space, Fraction(3, 4), edges, max_additional_rows=2)
    assert sorted(counts.values()) == [1, 2, 2]


def test_robust_shared_bound_returns_zero_at_floors_and_stops_after_its_window():
    from torch_bsf._robust_risk_budget import _PrivateBudgetLowerBound

    bound = _PrivateBudgetLowerBound([Fraction(1)], [2], 8)
    assert bound.extra(Fraction(1, 2)) == 0
    best = [1, 9]

    def candidate(count):
        assert count == 1
        return best, 4

    def relaxed(count):
        return Fraction(2 + (count - 1) ** 2)

    assert sampling._scan_shared_counts(candidate, relaxed, 1, 1, 1, best) == best


def test_capped_robust_solutions_keep_matching_and_odd_cycle_shortcuts(monkeypatch):
    domain = SimploidalSet()
    path = [domain.add_vertex() for _ in range(4)]
    space = BezierSpace.on_set(domain, degree=1)
    profiles = [dict.fromkeys(edge, 1) for edge in zip(path[:-1], path[1:], strict=True)]

    def unexpected_enumeration(*args):
        raise AssertionError("A supported structure should solve this budget directly.")

    monkeypatch.setattr("torch_bsf.sampling._minimum_bounded_robust_counts", unexpected_enumeration)
    counts = sampling.minimum_robust_skeleton_risk_counts(space, Fraction(1, 100), profiles, max_additional_rows=396)
    assert list(counts.values()) == [100] * 4

    domain = SimploidalSet()
    cycle = [domain.add_vertex() for _ in range(31)]
    space = BezierSpace.on_set(domain, degree=1)
    profiles = [dict.fromkeys(edge, 1) for edge in zip(cycle, [*cycle[1:], cycle[0]], strict=True)]
    counts = sampling.minimum_robust_skeleton_risk_counts(space, Fraction(3, 4), profiles, max_additional_rows=16)
    assert sum(counts.values()) == 47


def test_capped_two_face_budget_intersects_intervals_only_within_the_allowed_total():
    domain = SimploidalSet()
    a, b = [domain.add_vertex() for _ in range(2)]
    space = BezierSpace.on_set(domain, degree=1)
    profiles = [{a: 1, b: 31}, {a: 1, b: 15}]
    target = Fraction(1, 3)
    counts = sampling.minimum_robust_skeleton_risk_counts(space, target, profiles, max_additional_rows=3)
    assert sum(counts.values()) == 5
    for cap in (0, 2):
        with pytest.raises(ValueError, match="within max_additional_rows"):
            sampling.minimum_robust_skeleton_risk_counts(space, target, profiles, max_additional_rows=cap)


def test_capped_odd_cover_can_fall_back_to_bounded_profile_search(monkeypatch):
    domain = SimploidalSet()
    a, b, c = [domain.add_vertex() for _ in range(3)]
    space = BezierSpace.on_set(domain, degree=1)
    edges = [dict.fromkeys(edge, 1) for edge in ((a, b), (b, c), (c, a))]
    monkeypatch.setattr("torch_bsf._robust_cover._COVER_WORK_LIMIT", 0)
    counts = sampling.minimum_robust_skeleton_risk_counts(space, Fraction(3, 4), edges, max_additional_rows=2)
    assert sorted(counts.values()) == [1, 2, 2]


def test_tight_allowance_rules_out_a_component_before_specialized_search(monkeypatch):
    domain = SimploidalSet()
    a, b, c = [domain.add_vertex() for _ in range(3)]
    space = BezierSpace.on_set(domain, degree=1)
    profiles = [{a: 1, b: 1}, {a: 1, c: 1}]

    def unexpected_specialization(*args, **kwargs):
        raise AssertionError("No permitted count vector can satisfy even one of the profiles.")

    monkeypatch.setattr("torch_bsf.sampling._minimum_robust_component_counts", unexpected_specialization)
    for allowance in (0, 1):
        with pytest.raises(ValueError, match="within max_additional_rows"):
            sampling.minimum_robust_skeleton_risk_counts(space, Fraction(1, 2**1000), profiles, max_additional_rows=allowance)


def test_loose_single_profile_allowance_keeps_the_feasible_search_ceiling(monkeypatch):
    domain = SimploidalSet()
    points = [domain.add_vertex() for _ in range(3)]
    space = BezierSpace.on_set(domain, degree=1)
    original = sampling._minimum_risk_counts

    def bounded_trial(budget, floors, costs):
        assert budget <= 6
        return original(budget, floors, costs)

    monkeypatch.setattr("torch_bsf.sampling._minimum_risk_counts", bounded_trial)
    counts = sampling.minimum_robust_skeleton_risk_counts(
        space, Fraction(1, 2), [dict.fromkeys(points, 1)], max_additional_rows=2**500
    )
    assert list(counts.values()) == [2, 2, 2]


def test_shared_face_search_under_an_allowance_matches_its_unlimited_witness():
    domain = SimploidalSet()
    a, b, c, d, e = [domain.add_vertex() for _ in range(5)]
    space = BezierSpace.on_set(domain, degree=1)
    profiles = [{a: 2, b: 1, c: 1}, {a: 1, d: 2, e: 1}]
    target = Fraction(3, 8)
    unrestricted = sampling.minimum_robust_skeleton_risk_counts(space, target, profiles)
    needed = sum(unrestricted.values()) - len(unrestricted)
    result = sampling.minimum_robust_skeleton_risk_counts(space, target, profiles, max_additional_rows=needed)
    assert sum(result.values()) == sum(unrestricted.values())
    with pytest.raises(ValueError, match="within max_additional_rows"):
        sampling.minimum_robust_skeleton_risk_counts(space, target, profiles, max_additional_rows=needed - 1)


def test_bounded_search_tries_shallow_allocations_before_a_generous_allowance():
    domain = SimploidalSet()
    common, repeated = [domain.add_vertex() for _ in range(2)]
    private = [domain.add_vertex() for _ in range(300)]
    partners = [repeated, repeated, *(domain.add_vertex() for _ in range(298))]
    space = BezierSpace.on_set(domain, degree=1)
    profiles = [{common: 2, first: 3, second: 3} for first, second in zip(private, partners, strict=True)]
    target = Fraction(7, 8)
    counts = sampling.minimum_robust_skeleton_risk_counts(space, target, profiles, max_additional_rows=300)
    assert counts[space.cell_id(common)] == 2
    assert sum(counts.values()) == space.n_controls + 1


def test_capped_single_profile_retains_a_tight_radical_budget_window(monkeypatch):
    domain = SimploidalSet()
    points = [domain.add_vertex() for _ in range(4)]
    space = BezierSpace.on_set(domain, degree=1)
    original = sampling._minimum_risk_counts
    trials = []

    def record(budget, floors, costs):
        trials.append(budget)
        return original(budget, floors, costs)

    monkeypatch.setattr("torch_bsf.sampling._minimum_risk_counts", record)
    scale = 2**256
    counts = sampling.minimum_robust_skeleton_risk_counts(
        space, Fraction(1, scale), [dict.fromkeys(points, 1)], max_additional_rows=4 * (scale - 1)
    )
    assert list(counts.values()) == [scale] * 4
    assert len(trials) < 10


def test_many_shared_profiles_finish_on_the_first_exact_count_plateaus(monkeypatch):
    size = 64
    profiles = [
        ((0, Fraction(1, 4)), (2 * i + 1, Fraction(3, 20)), (2 * i + 2, Fraction(3, 20) + Fraction(i, 10000)))
        for i in range(size)
    ]

    def unexpected_relaxation(*args):
        raise AssertionError("Two exact count plateaus certify the shared-face optimum.")

    monkeypatch.setattr("torch_bsf.sampling._PrivateBudgetLowerBound", unexpected_relaxation)
    counts = sampling._minimum_shared_robust_counts(profiles, [1] * (2 * size + 1), Fraction(1, 2))
    assert counts == [2] + [1] * (2 * size)


def test_shared_plateau_prefix_tracks_its_unvisited_boundary():
    def candidate(count):
        return [count, 10 - count], count + 1

    initial = candidate(1)
    assert sampling._first_shared_plateaus(candidate, 1, initial, 1, 1, 8) == ([1, 9], 4)
    assert sampling._first_shared_plateaus(candidate, 1, initial, 4, 6, 10) == ([1, 9], None)

    size = 32
    profiles = [((0, Fraction(1)), (2 * i + 1, Fraction(1)), (2 * i + 2, Fraction(1))) for i in range(size)]
    floors = [1] * (2 * size + 1)
    with pytest.raises(ValueError, match="within max_additional_rows"):
        sampling._minimum_shared_robust_counts(profiles, floors, Fraction(1, 4), maximum_total=sum(floors))


def test_one_shared_face_evaluation_checks_the_lowest_plateau_first(monkeypatch):
    profile_size = 16
    small = Fraction(1, 16 * (profile_size - 1))
    profiles = []
    for owner in range(2):
        first = 1 + owner * profile_size
        profiles.append(
            ((0, Fraction(7, 16)), (first, Fraction(1, 2)), *((i, small) for i in range(first + 1, first + profile_size)))
        )
    floors = [1] * (1 + 2 * profile_size)
    monkeypatch.setattr("torch_bsf.sampling._SHARED_ROBUST_WORK_LIMIT", len(floors))
    counts = sampling._minimum_shared_robust_counts(profiles, floors, Fraction(3, 4))
    assert counts is not None
    assert counts[0] == 1
    assert sum(counts) == sum(floors) + 2


def test_shared_relaxation_reuses_the_exact_initial_count(monkeypatch):
    profiles = [
        ((0, Fraction(9, 32)), (1, Fraction(3, 8)), (2, Fraction(11, 32))),
        ((0, Fraction(3, 16)), (3, Fraction(5, 8)), (4, Fraction(3, 16))),
    ]
    original = sampling._shared_counts_at
    tried = []

    def record(floors, blocks, shared, count, target):
        assert count not in tried
        tried.append(count)
        return original(floors, blocks, shared, count, target)

    monkeypatch.setattr("torch_bsf.sampling._shared_counts_at", record)
    counts = sampling._minimum_shared_robust_counts(profiles, [1] * 5, Fraction(31, 32))
    assert counts is not None and sum(counts) == 6
    assert tried == [1, 2]


def test_shared_private_search_never_inverts_an_impossible_capped_target(monkeypatch):
    size = 32
    small = Fraction(1, 16)
    profiles = [((0, Fraction(7, 8)), (2 * i + 1, small), (2 * i + 2, small)) for i in range(size)]
    floors = [1] * (2 * size + 1)
    original = sampling._minimum_target_risk_budget

    def check(costs, minima, target, *, feasible_total=None):
        assert target >= sum(costs)
        assert feasible_total == 2
        return original(costs, minima, target, feasible_total=feasible_total)

    monkeypatch.setattr("torch_bsf.sampling._minimum_target_risk_budget", check)
    counts = sampling._minimum_shared_robust_counts(
        profiles, floors, Fraction(7, 8) + Fraction(1, 2**256), maximum_total=sum(floors) + 1
    )
    assert counts == [2] + [1] * (2 * size)


def test_two_shared_face_evaluations_start_at_the_first_two_plateaus(monkeypatch):
    size = 25
    padding = tuple((i, Fraction(1, 2**60)) for i in range(5, size))
    profiles = [
        ((0, Fraction(29, 32)), (1, Fraction(1, 32)), (2, Fraction(2, 32)), *padding),
        ((0, Fraction(29, 32)), (3, Fraction(1, 32)), (4, Fraction(2, 32))),
    ]
    floors = [1] * size
    original = sampling._shared_counts_at
    examined = []

    def record(floors, blocks, shared, count, target):
        examined.append(count)
        return original(floors, blocks, shared, count, target)

    monkeypatch.setattr("torch_bsf.sampling._SHARED_ROBUST_WORK_LIMIT", 2 * size)
    monkeypatch.setattr("torch_bsf.sampling._shared_counts_at", record)
    counts = sampling._minimum_shared_robust_counts(profiles, floors, Fraction(7, 32))
    assert counts == [6, 1, 2, 1, 2] + [1] * (size - 5)
    assert examined == [5, 6]


def test_three_shared_face_evaluations_are_used_on_the_lowest_plateaus(monkeypatch):
    block_count = 32
    floors = [1] * (1 + 2 * block_count)
    profiles = [((0, Fraction(5)), (2 * i + 1, Fraction(7, 20)), (2 * i + 2, Fraction(1, 1000))) for i in range(block_count)]
    original = sampling._shared_counts_at
    examined = []

    def record(floors, blocks, shared, count, target):
        examined.append(count)
        return original(floors, blocks, shared, count, target)

    monkeypatch.setattr("torch_bsf.sampling._SHARED_ROBUST_WORK_LIMIT", 3 * len(floors))
    monkeypatch.setattr("torch_bsf.sampling._shared_counts_at", record)
    counts = sampling._minimum_shared_robust_counts(profiles, floors, Fraction(1))
    assert counts == [8] + [1] * (len(floors) - 1)
    assert examined == [6, 7, 8]


def test_wide_shared_components_keep_all_available_evaluations_for_plateaus(monkeypatch):
    size = 64
    profiles = []
    for i in range(size):
        triple = (101, 46, 109) if i < size // 2 else (15, 218, 23)
        profiles.append(
            tuple((index, Fraction(cost, 256)) for index, cost in zip((0, 2 * i + 1, 2 * i + 2), triple, strict=True))
        )
    floors = [1] * (1 + 2 * size)
    original = sampling._shared_counts_at
    examined = []

    def record(floors, blocks, shared, count, target):
        examined.append(count)
        return original(floors, blocks, shared, count, target)

    monkeypatch.setattr("torch_bsf.sampling._SHARED_ROBUST_WORK_LIMIT", 4 * len(floors))
    monkeypatch.setattr("torch_bsf.sampling._shared_counts_at", record)
    result = sampling._minimum_shared_robust_counts(profiles, floors, Fraction(91, 256))
    assert result is not None and result[0] == 8
    assert examined == [2, 3, 4, 8]
    monkeypatch.undo()
    capped = sampling._minimum_shared_robust_counts(profiles, floors, Fraction(91, 256), maximum_total=10**9)
    assert capped is not None and sum(capped) == sum(result)

    def unexpected_aggregate(*args, **kwargs):
        raise AssertionError("A tight evaluation budget preserves the exact scan order.")

    monkeypatch.setattr(sampling, "_shared_aggregate_bound", unexpected_aggregate)
    monkeypatch.setattr("torch_bsf.sampling._SHARED_ROBUST_WORK_LIMIT", 9 * len(floors))
    tight_work = sampling._minimum_shared_robust_counts(profiles, floors, Fraction(91, 256), maximum_total=10**9)
    assert tight_work is not None and sum(tight_work) == sum(result)


def test_permuted_identical_charts_can_invert_huge_balanced_budgets(monkeypatch):
    from torch_bsf import _robust_box_weights

    def unexpected_prefix(*args, **kwargs):
        raise AssertionError("Balanced chart totals bypass score enumeration.")

    monkeypatch.setattr(_robust_box_weights, "_chart_risk_prefix", unexpected_prefix)
    n = 10**55
    groups = [([Fraction(1), Fraction(4)], [1, 2]), ([Fraction(4), Fraction(1)], [2, 1]), ([Fraction(1), Fraction(4)], [1, 2])]
    lower, upper = [Fraction(0)] * 3, [Fraction(1, 2)] * 3
    target = Fraction(3, n)
    solver = sampling._minimum_risk_counts
    assert (
        _robust_box_weights._minimum_box_chart_increments(
            groups, lower, upper, target, 9 * n - 10, solver, sampling._minimum_fixed_weight_counts
        )
        is None
    )
    assert (
        _robust_box_weights._minimum_box_chart_increments(
            groups, lower, upper, target, 9 * n + 100, solver, sampling._minimum_fixed_weight_counts
        )
        == [3 * n - 3] * 3
    )


def test_identical_assembled_chart_boxes_use_balanced_extra_rows(monkeypatch):
    from torch_bsf import _robust_box_weights
    from torch_bsf.sampling import minimum_box_robust_skeleton_risk_counts

    domain = SimploidalSet()
    charts = [domain.add_simplex(1) for _ in range(3)]
    space = BezierSpace.on_set(domain, degree=2)
    bounds = dict.fromkeys(charts, (Fraction(0), Fraction(1, 2)))
    costs = [
        Fraction(value)
        for value in skeleton_risk_coefficients(space, allocation="cell", evaluation_weights={charts[0]: 1.0}).values()
        if value
    ]
    assert len(costs) == 3
    local_total = 10**35
    local_counts = sampling._minimum_risk_counts(local_total, [1] * 3, costs)
    target = sum((a / n for a, n in zip(costs, local_counts, strict=True)), Fraction(0))

    def unexpected_prefix(*args, **kwargs):
        raise AssertionError("Repeated assembled charts have the same local score sequence.")

    monkeypatch.setattr(_robust_box_weights, "_chart_risk_prefix", unexpected_prefix)
    counts = minimum_box_robust_skeleton_risk_counts(space, target, bounds, max_additional_rows=3 * local_total - 9)
    assert sum(counts.values()) == 3 * local_total
    with pytest.raises(ValueError, match="within max_additional_rows"):
        minimum_box_robust_skeleton_risk_counts(space, target, bounds, max_additional_rows=3 * local_total - 10)


def test_unrestricted_chart_box_solves_each_assembled_target_separately(monkeypatch):
    from torch_bsf import _robust_box_weights
    from torch_bsf.sampling import minimum_box_robust_skeleton_risk_counts, minimum_skeleton_risk_budget

    domain = SimploidalSet()
    charts = [domain.add_simplex(1), domain.add_vertex()]
    excluded = domain.add_vertex()
    space = BezierSpace.on_set(domain, degree=2)
    bounds = dict.fromkeys(charts, (0, 1))
    target = Fraction(1, 10**45)
    extra = sum(
        minimum_skeleton_risk_budget(space, target, evaluation_weights={chart: 1.0}) - space.n_cells for chart in charts
    )

    def unexpected_prefix(*args, **kwargs):
        raise AssertionError("The charts meet an unrestricted target separately.")

    monkeypatch.setattr(_robust_box_weights, "_chart_risk_prefix", unexpected_prefix)
    counts = minimum_box_robust_skeleton_risk_counts(space, target, bounds, max_additional_rows=extra)
    assert sum(counts.values()) == space.n_cells + extra
    assert counts[space.cell_id(excluded)] == 1
    with pytest.raises(ValueError, match="within max_additional_rows"):
        minimum_box_robust_skeleton_risk_counts(space, target, bounds, max_additional_rows=extra - 1)


def test_disjoint_chart_box_rejects_optimistic_full_allowance(monkeypatch):
    from torch_bsf import _robust_box_weights

    def unexpected_prefix(*args, **kwargs):
        raise AssertionError("Giving every chart the whole allowance still misses the target.")

    monkeypatch.setattr(_robust_box_weights, "_chart_risk_prefix", unexpected_prefix)
    n = 10**55
    groups = [([Fraction(1), Fraction(4)], [1, 1]), ([Fraction(1), Fraction(9)], [1, 1])]
    assert (
        _robust_box_weights._minimum_box_chart_increments(
            groups,
            [Fraction(0)] * 2,
            [Fraction(3, 4)] * 2,
            Fraction(1, n),
            n,
            sampling._minimum_risk_counts,
            sampling._minimum_fixed_weight_counts,
        )
        is None
    )


def test_disjoint_chart_box_can_fail_the_combined_mandatory_totals(monkeypatch):
    from torch_bsf import _robust_box_weights

    def unexpected_prefix(*args, **kwargs):
        raise AssertionError("The forced chart totals already exceed the allowance.")

    monkeypatch.setattr(_robust_box_weights, "_chart_risk_prefix", unexpected_prefix)
    n = 10**55
    groups = [([Fraction(1), Fraction(1)], [1, 1])] * 2
    assert (
        _robust_box_weights._minimum_box_chart_increments(
            groups,
            [Fraction(0)] * 2,
            [Fraction(3, 4), Fraction(2, 3)],
            Fraction(1, n),
            4 * n,
            sampling._minimum_risk_counts,
            sampling._minimum_fixed_weight_counts,
        )
        is None
    )


def test_disjoint_assembled_chart_box_can_certify_a_fixed_weight_optimum(monkeypatch):
    from torch_bsf import _robust_box_weights

    domain = SimploidalSet()
    first, second = [domain.add_simplex(1) for _ in range(2)]
    space = BezierSpace.on_set(domain, degree=2)
    bounds = {first: (Fraction(1, 4), Fraction(2, 3)), second: (Fraction(1, 5), Fraction(3, 4))}
    target = Fraction(707, 242604)

    def unexpected_thresholds(*args, **kwargs):
        raise AssertionError("The admissible half-and-half profile certifies the design.")

    monkeypatch.setattr(_robust_box_weights, "_chart_risk_prefix", unexpected_thresholds)
    counts = sampling.minimum_box_robust_skeleton_risk_counts(space, target, bounds, max_additional_rows=1994)
    assert sum(counts.values()) == 2000


@pytest.mark.parametrize(
    "dimensions,degree,identified", [((1,), 2, False), ((2,), 1, False), ((2,), 2, False), ((1, 1), 2, True)]
)
def test_box_chart_risk_rows_match_individual_measures(dimensions, degree, identified, monkeypatch):
    domain = SimploidalSet()
    chart = domain.add_simploid(dimensions)
    if identified:
        domain.identify(chart.face(0, 0).face(0, 0), chart.face(0, 1).face(0, 1))
    other = domain.add_vertex()
    space = BezierSpace.on_set(domain, degree=degree)
    charts = [space.cell_id(chart), space.cell_id(other)]
    stages = sampling._skeleton_stages(space)
    builds = []
    original = sampling._assembled_risk_system

    def record_system(space, stages, owners, charts):
        builds.append(space)
        return original(space, stages, owners, charts)

    with monkeypatch.context() as patch:
        patch.setattr(sampling, "_assembled_risk_system", record_system)
        actual = list(sampling._box_chart_risk_rows(space, stages, charts))
    assert builds == ([space] if identified else [])
    for cid, row in zip(charts, actual, strict=True):
        expected = skeleton_risk_coefficients(space, allocation="cell", evaluation_weights={cid: 1.0})
        assert row == pytest.approx({key: value for key, value in expected.items() if value}, rel=1e-14)


def test_two_chart_box_searches_an_exact_discrete_convex_split(monkeypatch):
    from torch_bsf import _robust_box_weights

    domain = SimploidalSet()
    edge, point = domain.add_simplex(1), domain.add_vertex()
    space = BezierSpace.on_set(domain, degree=2)
    bounds = dict.fromkeys((edge, point), (0, Fraction(3, 4)))

    def unexpected_prefix(*args, **kwargs):
        raise AssertionError("Two chart risk sequences can be inverted by bisection.")

    monkeypatch.setattr(_robust_box_weights, "_chart_risk_prefix", unexpected_prefix)
    counts = sampling.minimum_box_robust_skeleton_risk_counts(space, Fraction(1, 300), bounds, max_additional_rows=1500)
    assert sum(counts.values()) == 1175
    with pytest.raises(ValueError, match="within max_additional_rows"):
        sampling.minimum_box_robust_skeleton_risk_counts(space, Fraction(1, 300), bounds, max_additional_rows=1170)


def test_admissible_fixed_chart_can_rule_out_a_shared_allowance():
    from torch_bsf import _robust_box_weights

    groups = [([Fraction(1)], [1])] * 2
    assert (
        _robust_box_weights._minimum_box_chart_increments(
            groups,
            [Fraction(0)] * 2,
            [Fraction(3, 4), Fraction(4, 5)],
            Fraction(9, 20),
            2,
            sampling._minimum_risk_counts,
            sampling._minimum_fixed_weight_counts,
        )
        is None
    )


def test_mandatory_chart_subtotals_can_certify_the_entire_allowance(monkeypatch):
    from torch_bsf import _robust_box_weights

    domain = SimploidalSet()
    edge = domain.add_simplex(1)
    points = [domain.add_vertex() for _ in range(2)]
    space = BezierSpace.on_set(domain, degree=1)
    scale = 200_000
    bounds = dict.fromkeys((edge, *points), (0, 1 - Fraction(1, scale**3)))

    def unexpected_prefix(*args, **kwargs):
        raise AssertionError("The mandatory chart counts already meet the risk target.")

    monkeypatch.setattr(_robust_box_weights, "_chart_risk_prefix", unexpected_prefix)
    counts = sampling.minimum_box_robust_skeleton_risk_counts(space, Fraction(1, scale), bounds, max_additional_rows=666_663)
    assert sorted(counts.values()) == [133_333, 133_334, 200_000, 200_000]


def test_chart_threshold_allowance_can_expand_past_one_row():
    from torch_bsf import _robust_box_weights

    groups = [([Fraction(1)], [1]) for _ in range(3)]
    lower = [Fraction(0)] * 3
    capacities = [Fraction(1, 4), Fraction(1, 2), Fraction(3, 4)]
    counts = _robust_box_weights._minimum_chart_threshold_increments(groups, lower, capacities, Fraction(1), Fraction(3, 5), 6)
    assert counts is not None and sum(counts) == 3


def test_sparse_chart_terms_keep_the_endpoint_cross_term_for_a_loop():
    domain = SimploidalSet()
    loop = domain.add_simplex(1)
    vertex = domain.identify(loop.face(0, 0), loop.face(0, 1))
    space = BezierSpace.on_set(domain, degree=2)
    chart, endpoint = space.cell_id(loop), space.cell_id(vertex)
    rows = list(sampling._box_chart_risk_rows(space, sampling._skeleton_stages(space), [chart]))
    assert rows == [{endpoint: 1 / 6, chart: 1.0}]


def test_box_chart_risk_ignores_unweighted_ill_conditioned_cells():
    domain = SimploidalSet()
    point = domain.add_vertex()
    square = domain.add_simploid((1, 1))
    domain.identify(square.face(0, 0).face(0, 0), square.face(0, 1).face(0, 1))
    space = BezierSpace.on_set(domain, degree=8)

    counts = sampling.minimum_box_robust_skeleton_risk_counts(space, 1, {point: (1, 1)}, max_additional_rows=0)
    assert counts == {cid: len(proper) for cid, proper in sampling._skeleton_stages(space)}


def test_dense_chart_risk_only_allocates_controls_of_fitting_dependencies():
    domain = SimploidalSet()
    for _ in range(sampling._ASSEMBLED_RISK_CONTROLS):
        domain.add_vertex()
    square = domain.add_simploid((1, 1))
    domain.identify(square.face(0, 0).face(0, 0), square.face(0, 1).face(0, 1))
    space = BezierSpace.on_set(domain, degree=2)
    chart = space.cell_id(square)
    stages = sampling._skeleton_stages(space)
    assert space.n_controls > sampling._ASSEMBLED_RISK_CONTROLS

    (row,) = sampling._box_chart_risk_rows(space, stages, [chart])
    weighted = skeleton_risk_coefficients(space, allocation="cell", evaluation_weights={chart: 1})
    assert row == {cid: value for cid, value in weighted.items() if value}
    assert set(row) == {cid for cid, proper in stages if set(proper).intersection(space.cells[chart].controls)}
    assert sum(row.values()) > 1


def test_dense_chart_trace_validates_positive_underflow_and_bad_factorizations(monkeypatch):
    floor = torch.finfo(torch.float64).tiny
    with pytest.raises(ValueError, match="risk underflow"):
        sampling._weight_assembled_trace(torch.tensor([floor], dtype=torch.float64), 0.5)

    domain = SimploidalSet()
    edge = domain.add_simplex(1)
    space = BezierSpace.on_set(domain, degree=2)
    stages, charts = sampling._skeleton_stages(space), [space.cell_id(edge)]
    monkeypatch.setattr(sampling, "_closed_chart_risk_terms", lambda *args: [None])

    with monkeypatch.context() as patch:
        patch.setattr(
            sampling, "_assembled_chart_trace", lambda *args: torch.full((len(stages),), torch.inf, dtype=torch.float64)
        )
        with pytest.raises(ValueError, match="risk is not finite"):
            list(sampling._box_chart_risk_rows(space, stages, charts))

    def invalid_system(*args):
        raise torch.linalg.LinAlgError("nonpositive Gram block")

    monkeypatch.setattr(sampling, "_assembled_risk_system", invalid_system)
    with pytest.raises(ValueError, match="Gram factorization failed"):
        list(sampling._box_chart_risk_rows(space, stages, charts))


def test_large_heterogeneous_two_chart_box_uses_a_tight_budget_bracket(monkeypatch):
    domain = SimploidalSet()
    edge, point = domain.add_simplex(1), domain.add_vertex()
    space = BezierSpace.on_set(domain, degree=2)
    bounds = dict.fromkeys((edge, point), (0, Fraction(3, 4)))
    target = Fraction(1, 10**35)
    optimum = 391421356237309504880168872420969808
    solve = sampling._minimum_risk_counts
    evaluations = 0

    def count_calls(*args):
        nonlocal evaluations
        evaluations += 1
        assert evaluations < 1000
        return solve(*args)

    monkeypatch.setattr(sampling, "_minimum_risk_counts", count_calls)
    counts = sampling.minimum_box_robust_skeleton_risk_counts(space, target, bounds, max_additional_rows=5 * 10**35)
    assert sum(counts.values()) == optimum
    first = skeleton_risk_coefficients(space, allocation="cell", evaluation_weights={edge: 1})
    second = skeleton_risk_coefficients(space, allocation="cell", evaluation_weights={point: 1})
    scores = [sum(Fraction(cost) / counts[cid] for cid, cost in c.items()) for c in (first, second)]
    assert (3 * max(scores) + min(scores)) / 4 <= target


def test_robust_box_selects_closed_formula_for_each_chart(monkeypatch):
    domain = SimploidalSet()
    loop = domain.add_simplex(1)
    domain.identify(loop.face(0, 0), loop.face(0, 1))
    triangle = domain.add_simplex(2)
    space = BezierSpace.on_set(domain, degree={loop: 14}, default_degree=2)

    def unexpected_dense(*args):
        raise AssertionError("Individually the graph and simplex have closed forms.")

    monkeypatch.setattr(sampling, "_assembled_risk_system", unexpected_dense)
    counts = sampling.minimum_box_robust_skeleton_risk_counts(
        space, 100, {loop: (0, 1), triangle: (0, 1)}, max_additional_rows=0
    )
    assert counts == {cid: len(proper) for cid, proper in sampling._skeleton_stages(space)}


def test_unweighted_product_factors_do_not_amplify_chart_roundoff():
    domain = SimploidalSet()
    tetrahedron = domain.add_simplex(3)
    domain.add_simploid((1, 1))
    space = BezierSpace.on_set(domain, degree={tetrahedron: 10}, default_degree=2)
    counts = sampling.minimum_box_robust_skeleton_risk_counts(space, 100, {tetrahedron: (1, 1)}, max_additional_rows=0)
    assert counts == {cid: len(proper) for cid, proper in sampling._skeleton_stages(space)}


@pytest.mark.parametrize("second_floor", [1, 2])
def test_box_chart_allocates_between_two_balanced_classes(second_floor, monkeypatch):
    from torch_bsf import _robust_box_weights

    def unexpected_thresholds(*args):
        raise AssertionError("The two classes can be solved by residue-wise bisection.")

    monkeypatch.setattr(_robust_box_weights, "_minimum_chart_threshold_increments", unexpected_thresholds)
    groups = [([Fraction(1)], [1]), ([Fraction(1)], [second_floor]), ([Fraction(1), Fraction(9)], [1, 1])]
    target, optimum = Fraction(1, 10**9), 14_656_854_250
    lower, upper = [Fraction(0)] * 3, [Fraction(1, 2)] * 3
    floor_total = sum(sum(floors) for _, floors in groups)
    for allowance in (optimum - floor_total, 10**11):
        counts = _robust_box_weights._minimum_box_chart_increments(
            groups, lower, upper, target, allowance, sampling._minimum_risk_counts, sampling._minimum_fixed_weight_counts
        )
        assert counts is not None and sum(counts) + floor_total == optimum
        scores = []
        for (costs, floors), extra in zip(groups, counts, strict=True):
            plan = sampling._minimum_risk_counts(sum(floors) + extra, floors, costs)
            scores.append(sum(cost / count for cost, count in zip(costs, plan, strict=True)))
        assert sum(sorted(scores)[-2:]) / 2 <= target
    assert (
        _robust_box_weights._minimum_box_chart_increments(
            groups,
            lower,
            upper,
            target,
            optimum - floor_total - 1,
            sampling._minimum_risk_counts,
            sampling._minimum_fixed_weight_counts,
        )
        is None
    )


def test_two_chart_classes_preserve_interchangeability_across_mandatory_ties(monkeypatch):
    from torch_bsf import _robust_box_weights

    def unexpected_thresholds(*args):
        raise AssertionError("A tie on the last mandatory row preserves all later scores.")

    monkeypatch.setattr(_robust_box_weights, "_minimum_chart_threshold_increments", unexpected_thresholds)
    n = 10**9
    one, ratio = Fraction(1), Fraction(n + 2, n)
    groups = [([one, ratio], [n, n + 1]), ([ratio, one], [n + 1, n]), ([one, Fraction(4)], [1, 1])]
    increments = _robust_box_weights._minimum_box_chart_increments(
        groups,
        [Fraction(0)] * 3,
        [Fraction(1, 2)] * 3,
        Fraction(1, n),
        10**11,
        sampling._minimum_risk_counts,
        sampling._minimum_fixed_weight_counts,
    )
    assert increments is not None and sum(increments) + sum(sum(floors) for _, floors in groups) == 16_985_281_383


def test_box_robust_public_three_chart_budget_avoids_threshold_work_limit(monkeypatch):
    from torch_bsf import _robust_box_weights

    def unexpected_thresholds(*args):
        raise AssertionError("The two identical points can be balanced as a class.")

    monkeypatch.setattr(_robust_box_weights, "_minimum_chart_threshold_increments", unexpected_thresholds)
    domain = SimploidalSet()
    edge, point_a, point_b = domain.add_simplex(1), domain.add_vertex(), domain.add_vertex()
    space = BezierSpace.on_set(domain, degree=2)
    bounds = dict.fromkeys((edge, point_a, point_b), (0, Fraction(1, 2)))
    target = Fraction(1, 10_000)
    optimum = 48_714
    floors = sum(len(proper) for _, proper in sampling._skeleton_stages(space))
    counts = sampling.minimum_box_robust_skeleton_risk_counts(space, target, bounds, max_additional_rows=50_000)
    assert sum(counts.values()) == optimum
    with pytest.raises(ValueError, match="max_additional_rows"):
        sampling.minimum_box_robust_skeleton_risk_counts(space, target, bounds, max_additional_rows=optimum - floors - 1)


def test_chart_threshold_bulk_selects_exact_prefixes_and_ties():
    from itertools import pairwise, product

    from torch_bsf import _robust_box_weights

    scores = [list(map(Fraction, row)) for row in ((12, 8, 5, 3, 2), (11, 7, 4, 3, 2), (10, 6, 4, 2, 1))]
    gaps = [[a - b for a, b in pairwise(row)] for row in scores]
    lower, caps = [Fraction(1, 8), Fraction(0), Fraction(1, 4)], [Fraction(1, 2)] * 3
    solve = _robust_box_weights._minimum_threshold_chart_counts

    for threshold, cap in product((Fraction(3), Fraction(5), Fraction(12)), range(5)):

        def risk(q, threshold=threshold):
            return sum(
                lo * row[k] + hi * max(0, row[k] - threshold) for lo, hi, row, k in zip(lower, caps, scores, q, strict=True)
            )

        best: dict[int, Fraction] = {}
        for counts in product(range(cap + 1), repeat=3):
            total = sum(counts)
            if total <= cap:
                score = risk(counts)
                best[total] = min(best.get(total, score), score)
        for target in (*best.values(), min(best.values()) - Fraction(1, 16)):
            result, _ = solve(scores, gaps, lower, caps, threshold, target, cap, 1000)
            optimum = min((n for n, score in best.items() if score <= target), default=None)
            assert (None if result is None else sum(result)) == optimum
            if result is not None:
                assert risk(result) <= target

    with pytest.raises(ValueError, match="work limit"):
        solve(scores, gaps, lower, caps, Fraction(5), Fraction(0), 3, 0)


def test_chart_optimistic_bound_reuses_only_the_residual_allowance(monkeypatch):
    from torch_bsf import _robust_box_weights

    def unexpected_prefix(*args):
        raise AssertionError("The optimistic residual budget already rules out the target.")

    monkeypatch.setattr(_robust_box_weights, "_chart_risk_prefix", unexpected_prefix)
    groups = [
        (list(map(Fraction, costs)), floors)
        for costs, floors in (
            ((4, 3), [10_000_001, 11_000_001]),
            ((4, 7), [13_000_001, 13_000_001]),
            ((4, 6), [5_000_001, 4_000_001]),
        )
    ]
    assert (
        _robust_box_weights._minimum_box_chart_increments(
            groups,
            [Fraction(0)] * 3,
            [Fraction(1, 2)] * 3,
            Fraction(1, 10**6),
            6_000_000,
            sampling._minimum_risk_counts,
            sampling._minimum_fixed_weight_counts,
        )
        is None
    )


def test_dense_disconnected_charts_reuse_the_same_stage_indexes(monkeypatch):
    domain = SimploidalSet()
    squares = [domain.add_simploid((1, 1)) for _ in range(3)]
    for square in squares:
        domain.identify(square.face(0, 0).face(0, 0), square.face(0, 1).face(0, 1))
    space = BezierSpace.on_set(domain, degree=2)
    charts = [space.cell_id(square) for square in squares]
    indexes = []
    assemble = sampling._assembled_risk_system

    def record_indexes(space, stages, owners, charts):
        indexes.append((id(stages), id(owners)))
        result = assemble(space, stages, owners, charts)
        assert len(result[1]) == len(set(space.cells[charts[0]].controls))
        return result

    monkeypatch.setattr(sampling, "_assembled_risk_system", record_indexes)
    rows = list(sampling._box_chart_risk_rows(space, sampling._skeleton_stages(space), charts))
    assert len(rows) == len(indexes) == 3
    assert len(set(indexes)) == 1
    assert all(set(first).isdisjoint(second) for first, second in combinations(rows, 2))


@pytest.mark.parametrize("private_cells,cap_multiplier", [(1, 4), (2, 5)])
def test_large_capped_shared_components_can_certify_infeasibility_before_plateaus(monkeypatch, private_cells, cap_multiplier):
    size, scale = 32, 10**50
    floors = [1] * (1 + size * private_cells)
    profiles = [
        (
            (0, Fraction(1)),
            *((1 + block * private_cells + cell, Fraction(1, size * private_cells)) for cell in range(private_cells)),
        )
        for block in range(size)
    ]

    def unexpected_plateau(*args, **kwargs):
        raise AssertionError("The convex relaxation rules out the row cap.")

    monkeypatch.setattr(sampling, "_shared_counts_with_cap", unexpected_plateau)
    with pytest.raises(ValueError, match="max_additional_rows"):
        sampling._minimum_shared_robust_counts(profiles, floors, Fraction(1, scale), maximum_total=cap_multiplier * scale - 1)


def test_large_capped_shared_component_can_certify_its_relaxed_minimizer(monkeypatch):
    size, scale = 32, 10**40
    profiles = [((0, Fraction(1)), (i + 1, Fraction(1, size))) for i in range(size)]
    original = sampling._shared_counts_with_cap
    examined = []

    def record(floors, blocks, shared, count, target, maximum_total):
        examined.append(count)
        return original(floors, blocks, shared, count, target, maximum_total)

    monkeypatch.setattr(sampling, "_shared_counts_with_cap", record)
    result = sampling._minimum_shared_robust_counts(profiles, [1] * (size + 1), Fraction(1, scale), maximum_total=5 * scale)
    assert result == [2 * scale] + [2 * scale // size] * size
    assert examined == [2 * scale]


def test_shared_count_scan_rechecks_its_left_bound_after_an_incumbent():
    examined = []

    def candidate(count):
        examined.append(count)
        return ([4, 7], 5) if count == 4 else (None, None)

    def relaxed(count):
        return 10 + Fraction((count - 10) ** 2, 40)

    assert sampling._scan_shared_counts(candidate, relaxed, 4, 10, 0, None, 11) == [4, 7]
    assert examined == [4, 10]


@pytest.mark.parametrize("private_cells", [2, 3])
def test_shared_singleton_star_can_reject_the_full_private_row_lattice(monkeypatch, private_cells):
    scale = 10**35
    time = scale - Fraction(1, 32)
    target = 1 / time
    coefficients = [Fraction(1, private_cells) + j / (8 * time) for j in (1, -1, 0)[:private_cells]]
    profiles = [((0, Fraction(1)), (i + 1, cost)) for i, cost in enumerate(coefficients)]
    floors = [1] * (private_cells + 1)
    assert not sampling._singleton_star_cap_rejects(profiles, floors, target, 4 * scale + private_cells)

    def unexpected_edge_solver(*args, **kwargs):
        raise AssertionError("The private row lattice already rules out the cap.")

    monkeypatch.setattr(sampling, "_minimum_edge_profile_robust_counts", unexpected_edge_solver)
    with pytest.raises(ValueError, match="max_additional_rows"):
        sampling._minimum_many_face_robust_counts(profiles, floors, target, maximum_total=4 * scale)


def test_large_capped_shared_component_can_finish_early_plateaus_without_floor_bounds(monkeypatch):
    size = 32
    profiles = [((0, Fraction(17, 40)), (2 * i + 1, Fraction(23, 80)), (2 * i + 2, Fraction(23, 80))) for i in range(size)]

    def unexpected_floor_bounds(*args, **kwargs):
        raise AssertionError("The first plateaus already give the answer.")

    monkeypatch.setattr(sampling, "_shared_aggregate_bound", unexpected_floor_bounds)
    counts = sampling._minimum_shared_robust_counts(profiles, [1] * (2 * size + 1), Fraction(1, 2), maximum_total=10**9)
    assert counts is not None and counts[0] == 7
    assert all(sorted(counts[2 * i + 1 : 2 * i + 3]) == [1, 2] for i in range(size))


def test_cap_certificates_preserve_one_row_witnesses(monkeypatch):
    size = 32

    def unexpected_bound(*args, **kwargs):
        raise AssertionError("One extra row already certifies the total.")

    monkeypatch.setattr(sampling, "_capped_shared_interval", unexpected_bound)
    pairs = [((0, Fraction(1, 2)), (i + 1, Fraction(1, 2))) for i in range(size)]
    assert not sampling._singleton_star_cap_rejects(pairs, [1] * (size + 1), Fraction(3, 4), 2 * size)
    triples = [((0, Fraction(1, 2)), (2 * i + 1, Fraction(1, 4)), (2 * i + 2, Fraction(1, 4))) for i in range(size)]
    minimum = [1] * (2 * size + 1)
    result = sampling._minimum_shared_robust_counts(triples, minimum, Fraction(3, 4), maximum_total=len(minimum) + 1)
    assert result == [2, *minimum[1:]]


def test_singleton_star_skips_residues_when_a_uniform_design_fits(monkeypatch):
    size = 32
    pairs = [((0, Fraction(1, 2)), (i + 1, Fraction(1, 2))) for i in range(size)]
    floors = [1] * (size + 1)

    def unexpected_interval(*args, **kwargs):
        raise AssertionError("A uniform allocation proves that the cap is feasible.")

    with monkeypatch.context() as patch:
        patch.setattr(sampling, "_capped_shared_interval", unexpected_interval)
        assert not sampling._singleton_star_cap_rejects(pairs, floors, Fraction(2, 3), 10**50)
        assert not sampling._singleton_star_cap_rejects(pairs, floors, Fraction(2, 3), len(floors) + 2)
        assert not sampling._singleton_star_cap_rejects(pairs, floors, Fraction(1, 3), 2 * size + 6)
    assert sampling._singleton_star_cap_rejects(pairs, floors, Fraction(1, 10), len(floors))
    assert sampling._singleton_star_cap_rejects(pairs, floors, Fraction(1, 3), len(floors) + 1)
    scale = 10**35
    larger = [((0, Fraction(1)), (1, Fraction(1, 2))), ((0, Fraction(1)), (2, Fraction(1, 2)))]
    assert sampling._singleton_star_cap_rejects(larger, [1, 1, 1], Fraction(1, scale), 4 * scale - 1)


def test_shared_relaxed_interval_rejects_a_cap_below_its_count_floor():
    assert sampling._capped_shared_interval(Fraction, 3, 2, 10) is None


@pytest.mark.parametrize("size,denominator", [(64, 10**6), (32, 1 << 6000)])
def test_wide_capped_stars_with_expensive_rational_bounds_keep_the_plateau_order(monkeypatch, size, denominator):
    profiles = []
    for i in range(size):
        shared = Fraction(17, 40) + Fraction(i + 1, denominator + i)
        private = (1 - shared) / 2
        profiles.append(((0, shared), (2 * i + 1, private), (2 * i + 2, private)))
    floors = [1] * (2 * size + 1)

    def unexpected_aggregate(*args, **kwargs):
        raise AssertionError("Many unrelated rational shapes retain the exact plateau scan.")

    monkeypatch.setattr(sampling, "_shared_aggregate_bound", unexpected_aggregate)
    result = sampling._minimum_shared_robust_counts(profiles, floors, Fraction(1, 2), maximum_total=4 * size)
    assert result is not None and sum(result) == 3 * size + 7


def test_singleton_stars_defer_irregular_exact_sums_to_the_pair_solver(monkeypatch):
    size = 64
    pairs = [((0, Fraction(1, 2)), (i + 1, Fraction(1, 2) + Fraction(i + 1, 10**6))) for i in range(size)]

    def unexpected_bound(*args, **kwargs):
        raise AssertionError("Distinct rational shapes use the existing pair solver.")

    monkeypatch.setattr(sampling, "_shared_floor_bound", unexpected_bound)
    assert not sampling._singleton_star_cap_rejects(pairs, [1] * (size + 1), Fraction(19, 50), 2 * size + 2)


def test_shared_floor_bound_evaluates_each_repeated_shape_once(monkeypatch):
    calls = []

    class RecordBound(sampling._PrivateBudgetLowerBound):
        def extra(self, target):
            calls.append(target)
            return super().extra(target)

    monkeypatch.setattr(sampling, "_PrivateBudgetLowerBound", RecordBound)
    blocks = [([2 * i + 1, 2 * i + 2], [Fraction(1), Fraction(1)], [1, 1], Fraction(1)) for i in range(64)]
    relaxed = sampling._shared_floor_bound(blocks, 128, Fraction(1), 32)
    assert relaxed(2) == 514
    assert relaxed(3) == 387
    assert calls == [Fraction(1, 2), Fraction(2, 3)]


def test_shared_large_floor_can_certify_the_third_count_without_joint_bounds(monkeypatch):
    size, scale = 32, 1 << 500
    share = Fraction(5, 4 * scale**2)
    profiles = [((0, Fraction(1)), (2 * i + 1, share), (2 * i + 2, share)) for i in range(size)]
    floors = [1] * (2 * size + 1)

    def unexpected_bounds(*args, **kwargs):
        raise AssertionError("The failing private blocks prove that the floor-only design is cheapest.")

    monkeypatch.setattr(sampling, "_shared_aggregate_bound", unexpected_bounds)
    assert sampling._minimum_shared_robust_counts(profiles, floors, Fraction(1, scale), maximum_total=4 * scale) == [
        scale + 3,
        *floors[1:],
    ]


def test_large_shared_floor_preserves_the_first_binding_plateau(monkeypatch):
    size, floor = 32, 1 << 10000
    profiles = [((0, Fraction(1, 2)), (2 * i + 1, Fraction(1, 4)), (2 * i + 2, Fraction(1, 4))) for i in range(size)]
    floors = [floor] + [1] * (2 * size)

    def unexpected_bound(*args, **kwargs):
        raise AssertionError("The lower floor already gives the best private totals.")

    monkeypatch.setattr(sampling, "_shared_aggregate_bound", unexpected_bound)
    result = sampling._minimum_shared_robust_counts(profiles, floors, Fraction(1, 2), maximum_total=2 * floor)
    assert result is not None and result[0] == floor and sum(result) == floor + 3 * size


def test_shared_relaxation_precision_tracks_adjustable_rows(monkeypatch):
    domain = SimploidalSet()
    vertices = [domain.add_vertex() for _ in range(65)]
    space = BezierSpace.on_set(domain, degree=1)
    profiles = [{vertices[0]: 61, vertices[2 * i + 1]: 1, vertices[2 * i + 2]: 2} for i in range(32)]
    profiles.append({vertices[1]: 1})
    floor = 1 << 2000
    bound = sampling._shared_floor_bound
    precisions = []

    def record_precision(blocks, others, target, bits):
        precisions.append(bits)
        return bound(blocks, others, target, bits)

    monkeypatch.setattr(sampling, "_shared_floor_bound", record_precision)
    result = sampling.minimum_robust_skeleton_risk_counts(
        space, [Fraction(1, 20)] * 32 + [Fraction(1, floor)], profiles, max_additional_rows=floor + 199
    )
    assert precisions and max(precisions) == 32
    assert result[space.cell_id(vertices[0])] == 51
    assert sum(result.values()) == floor + 64 + 81


def test_shared_rational_work_guard_accounts_for_distinct_private_floors(monkeypatch):
    domain = SimploidalSet()
    vertices = [domain.add_vertex() for _ in range(65)]
    space = BezierSpace.on_set(domain, degree=1)
    profiles = [{vertices[0]: 2, vertices[2 * i + 1]: 1, vertices[2 * i + 2]: 1} for i in range(32)]
    private_floors = [(1 << 16384) + 2 * i + 1 for i in range(32)]
    profiles.extend({vertices[2 * i + 1]: 1} for i in range(32))

    def unexpected_bound(*args):
        raise AssertionError("Distinct large denominators exceed the rational-work budget.")

    monkeypatch.setattr(sampling, "_shared_floor_bound", unexpected_bound)
    result = sampling.minimum_robust_skeleton_risk_counts(
        space,
        [Fraction(1, 20)] * 32 + [Fraction(1, n) for n in private_floors],
        profiles,
        max_additional_rows=sum(private_floors) + 300,
    )
    assert sum(result.values()) == sum(private_floors) + 253


def test_singleton_residue_search_reuses_repeated_private_shapes(monkeypatch):
    size = 256
    profiles = [((0, Fraction(1, 2)), (i + 1, Fraction(1, 2))) for i in range(size)]
    floors = [1] * (size + 1)
    search = sampling._singleton_offset_minimum
    evaluations = []

    def record_shape(shape, target, first, last, available, size, charge):
        evaluations.append(shape)
        return search(shape, target, first, last, available, size, charge)

    monkeypatch.setattr(sampling, "_singleton_offset_minimum", record_shape)
    scale = 1 << 1200
    assert not sampling._singleton_star_cap_rejects(profiles, floors, Fraction(1, 2 * scale), 289 * scale + size)
    assert len(evaluations) == 1


def test_shared_refinement_skips_many_distinct_high_precision_counts(monkeypatch):
    domain = SimploidalSet()
    vertices = [domain.add_vertex() for _ in range(35)]
    space = BezierSpace.on_set(domain, degree=1)
    scale = 1 << 500
    profiles = [
        {vertices[-1]: 1},
        {vertices[0]: 2, vertices[1]: 15, vertices[2]: 15},
        {vertices[0]: 255, vertices[3]: 1},
        *({vertices[0]: 63, vertices[3 + i]: 1} for i in range(1, 31)),
        {vertices[33]: 1},
    ]
    targets = [
        Fraction(1, scale),
        Fraction(4, 3 * scale),
        Fraction(1, scale),
        *(Fraction(256, i * scale) for i in range(1, 31)),
        Fraction(1, 9 * scale // 10),
    ]

    def unexpected_bound(*args):
        raise AssertionError("The row range and distinct shapes make the refinement too expensive.")

    monkeypatch.setattr(sampling, "_shared_floor_bound", unexpected_bound)
    with pytest.raises(ValueError, match="max_additional_rows"):
        sampling.minimum_robust_skeleton_risk_counts(
            space, targets, profiles, max_additional_rows=scale - 1 + (9 * scale // 10 - 1) + 23 * scale // 10
        )


def test_shared_floor_with_one_private_row_certifies_the_first_shared_count(monkeypatch):
    size, scale = 32, 1 << 500
    small = Fraction(1, 8 * scale**2)
    profiles = [((0, Fraction(1)), (2 * i + 1, small), (2 * i + 2, small)) for i in range(size - 1)]
    profiles.append(((0, Fraction(1, scale)), (63, Fraction(1, 2 * scale)), (64, Fraction(1, 2 * scale))))
    floors = [1] * 65

    def unexpected_bound(*args):
        raise AssertionError("Only one private block needs another row at the first shared count.")

    monkeypatch.setattr(sampling, "_shared_aggregate_bound", unexpected_bound)
    result = sampling._minimum_shared_robust_counts(profiles, floors, Fraction(1, scale), maximum_total=4 * scale)
    assert result is not None and result[0] == scale + 1 and sum(result) == scale + 66


def test_chart_budget_search_expands_from_a_weak_fixed_profile():
    from torch_bsf import _robust_box_weights

    groups = [([Fraction(1)], [1])] * 2
    lower, upper = [Fraction(0)] * 2, [Fraction(3, 4)] * 2
    target = Fraction(1, 4)
    solve = _robust_box_weights._minimum_two_chart_increments
    assert solve(groups, lower, upper, target, 7, sampling._minimum_risk_counts, minimum_total=0) == [3, 3]
    assert solve(groups, lower, upper, target, 5, sampling._minimum_risk_counts, minimum_total=0) is None


def test_optional_chart_classes_use_balanced_floors_or_report_infeasibility():
    from torch_bsf import _robust_box_weights

    groups = [([Fraction(1)], [1])] * 3
    lower, upper = [Fraction(0)] * 3, [Fraction(1, 2)] * 3
    solve = _robust_box_weights._minimum_chart_increments_at_floors
    solvers = (sampling._minimum_risk_counts, sampling._minimum_fixed_weight_counts)
    target = Fraction(7, 25)

    assert solve(groups, lower, upper, target, 9, *solvers, original_classes=None) == [3, 3, 3]
    assert solve(groups, lower, upper, target, 7, *solvers, original_classes=None) is None
    assert solve(groups, lower, upper, target, 0, *solvers, original_classes=None) is None

    classes = ([0, 1], [2])
    two_classes = _robust_box_weights._minimum_two_class_increments
    assert two_classes(groups, lower, upper, target, 8, solvers[0], classes=classes, minimum_total=0) is None


@pytest.mark.parametrize("unequal_shares", [False, True])
def test_shared_residues_apply_to_private_block_totals(monkeypatch, unequal_shares):
    scale = 10**35
    time = scale - Fraction(1, 64 if unequal_shares else 32)
    target = 1 / time
    first_share = Fraction(1, 4) + Fraction(1, 16 * scale) if unequal_shares else Fraction(1, 2) + 1 / (8 * time)
    second_cell_cost = (1 - first_share) / 4
    profiles = [((0, Fraction(1)), (1, first_share)), ((0, Fraction(1)), (2, second_cell_cost), (3, second_cell_cost))]
    floors = [1] * 4
    original = sampling._shared_counts_with_cap
    examined = []

    def record(floors, blocks, shared, count, target, maximum_total):
        examined.append(count)
        assert len(examined) <= 3
        return original(floors, blocks, shared, count, target, maximum_total)

    monkeypatch.setattr(sampling, "_shared_counts_with_cap", record)
    with pytest.raises(ValueError, match="max_additional_rows"):
        sampling._minimum_shared_robust_counts(profiles, floors, target, maximum_total=4 * scale)


def test_small_residue_windows_and_uniform_estimates_skip_extra_work(monkeypatch):
    def equal_bound(count: int) -> Fraction:
        return Fraction(1)

    def much_larger_bound(count: int) -> Fraction:
        return Fraction(10**9)

    assert not sampling._weighted_block_residues_reject([equal_bound] * 2, 1, 100, 120)
    assert not sampling._weighted_block_residues_reject([equal_bound, much_larger_bound], 1, 100, 120)
    blocks = [([1], [Fraction(1)], [1], Fraction(1))] * 9

    def unexpected_block_bound(*args):
        raise AssertionError("These bounds would not improve the exact plateau checks.")

    monkeypatch.setattr(sampling, "_private_block_row_bound", unexpected_block_bound)
    assert not sampling._private_block_window_rejects(blocks, Fraction, Fraction(1), 2, 100, 8, 110, 32)
    assert not sampling._private_block_window_rejects(blocks[:2], Fraction, Fraction(1), 2, 8, 4, 12, 32)


def test_shared_center_certificate_skips_private_residue_search(monkeypatch):
    n = 10**35
    profiles = [
        ((0, Fraction(1)), (1, Fraction(1, 2))),
        ((0, Fraction(1)), (2, Fraction(1, 8)), (3, Fraction(1, 8))),
    ]

    def unexpected_residue_search(*args):
        raise AssertionError("The convex center already proves the integer optimum.")

    monkeypatch.setattr(sampling, "_private_block_window_rejects", unexpected_residue_search)
    result = sampling._minimum_shared_robust_counts(profiles, [1] * 4, Fraction(1, n), maximum_total=4 * n)
    assert result == [2 * n, n, n // 2, n // 2]


def test_fixed_and_unrestricted_boxes_allow_overlapping_assembled_charts():
    domain = SimploidalSet()
    edge = domain.add_simplex(1)
    endpoint = next(face for face in domain if face != edge)
    space = BezierSpace.on_set(domain, degree=2)
    target = Fraction(1, 2)
    components = (edge, endpoint)
    profiles = [{chart: 1.0} for chart in components]

    expected = sampling.minimum_robust_skeleton_risk_counts(space, target, profiles, max_additional_rows=20)
    bounds = dict.fromkeys(components, (0, 1))
    cap = sum(expected.values()) - len(expected)
    actual = sampling.minimum_box_robust_skeleton_risk_counts(space, target, bounds, max_additional_rows=cap)
    assert actual == expected
    with pytest.raises(ValueError, match="within max_additional_rows"):
        sampling.minimum_box_robust_skeleton_risk_counts(space, target, bounds, max_additional_rows=cap - 1)

    half = Fraction(1, 2)
    fixed = dict.fromkeys(components, (half, half))
    actual = sampling.minimum_box_robust_skeleton_risk_counts(space, target, fixed, max_additional_rows=20)
    separate = [skeleton_risk_coefficients(space, allocation="cell", evaluation_weights=profile) for profile in profiles]
    effective = [sum((Fraction(float(row[cid])) / 2 for row in separate), Fraction(0)) for cid in actual]
    assert sum(cost / actual[cid] for cid, cost in zip(actual, effective, strict=True)) <= target
    assert sum(actual.values()) == sampling._minimum_target_risk_budget(effective, [1] * space.n_cells, target)


def test_two_overlapping_chart_weights_require_both_endpoints():
    domain = SimploidalSet()
    edge = domain.add_simplex(1)
    point = next(face for face in domain if face != edge)
    space = BezierSpace.on_set(domain, degree=2)
    bounds = {edge: (Fraction(0), Fraction(3, 4)), point: (Fraction(1, 3), Fraction(3, 4))}
    target = Fraction(1, 2)
    coefficients = [
        skeleton_risk_coefficients(space, allocation="cell", evaluation_weights={chart: 1.0}) for chart in (edge, point)
    ]
    result = sampling.minimum_box_robust_skeleton_risk_counts(space, target, bounds, max_additional_rows=12)

    def risk(rows):
        a, b = (sum(Fraction(coef) / rows[face] for face, coef in chart.items()) for chart in coefficients)
        return max(w * a + (1 - w) * b for w in (Fraction(1, 4), Fraction(2, 3)))

    assert risk(result) <= target
    total = sum(result.values())
    for increments in combinations_with_replacement(tuple(result), total - len(result) - 1):
        counts = Counter(increments)
        assert risk({face: counts[face] + 1 for face in result}) > target


def test_chart_endpoint_certificates_cover_crossing_and_dominated_profiles():
    n = 10**26
    target = Fraction(1, n)
    floors = [1, 1, 1]
    solve = sampling._minimum_box_endpoint_counts
    examples = (
        (((Fraction(2), Fraction(2), Fraction(2)), (Fraction(4), Fraction(4), Fraction(4))), (12 * n,) * 3),
        (((Fraction(3, 2), Fraction(1, 2), Fraction(1)), (Fraction(1, 2), Fraction(3, 2), Fraction(1))), (3 * n,) * 3),
        (((Fraction(9), Fraction(9), Fraction(4)), (Fraction(3), Fraction(3), Fraction(10))), (24 * n, 24 * n, 16 * n)),
    )
    for (first, second), expected in examples:
        profiles = [tuple(enumerate(coefficients)) for coefficients in (first, second)]
        allowance = sum(expected) - sum(floors)
        assert solve(profiles, floors, target, allowance) == list(expected)
        assert solve(profiles[::-1], floors, target, allowance - 1) is None


def test_noncentral_box_endpoint_mixture_is_an_exact_large_budget_certificate(monkeypatch):
    n = 10**30
    target = Fraction(1, n)
    minima = [1, 1, 1]
    endpoints = [
        tuple(enumerate((Fraction(3, 5), Fraction(3, 5), Fraction(5, 2)))),
        tuple(enumerate((Fraction(3, 10), Fraction(21, 20), Fraction(5, 2)))),
    ]
    exact = sampling._minimum_box_profile_counts

    def only_fixed_profiles(profiles, *args, **kwargs):
        assert len(profiles) == 1
        return exact(profiles, *args, **kwargs)

    monkeypatch.setattr(sampling, "_minimum_box_profile_counts", only_fixed_profiles)
    assert sampling._minimum_box_endpoint_counts(endpoints, minima, target, 10 * n - 3) == [2 * n, 3 * n, 5 * n]
    assert sampling._minimum_box_endpoint_counts(endpoints, minima, target, 10 * n - 4) is None


def test_binding_box_floors_do_not_make_mixture_certification_depend_on_a_tight_cap(monkeypatch):
    n = 10**30
    floors = [1, 1, 3 * n, 7]
    target = Fraction(24, n)
    endpoints = [tuple(enumerate(map(Fraction, row))) for row in ((10, 20, 12), (4, 26, 21))]
    exact = sampling._minimum_box_profile_counts

    def only_fixed_profiles(profiles, *args, **kwargs):
        assert len(profiles) == 1
        return exact(profiles, *args, **kwargs)

    monkeypatch.setattr(sampling, "_minimum_box_profile_counts", only_fixed_profiles)
    assert sampling._minimum_box_endpoint_counts(endpoints, floors, target, 6 * n) == [n, 2 * n, 3 * n, 7]
    assert sampling._minimum_box_endpoint_counts(endpoints, floors, target, 3 * n - 3) is None


def test_endpoint_trial_profiles_defer_integer_gap_to_exact_profile_search(monkeypatch):
    floors = [1, 1, 1]
    target = Fraction(5, 3)
    endpoints = [tuple(enumerate(map(Fraction, row))) for row in ((1, 5, 4), (3, 2, 4))]
    assert sampling._try_box_endpoint_certificates(endpoints, floors, target, 14)[:2] == (False, None)
    counts = sampling._minimum_box_endpoint_counts(endpoints, floors, target, 14)
    assert counts is not None and sum(counts) == 17
    assert all(sum(cost / counts[i] for i, cost in profile) <= target for profile in endpoints)

    def repeated_mixtures(*args):
        return tuple(endpoints)

    monkeypatch.setattr(sampling, "_box_endpoint_mixture_profiles", repeated_mixtures)
    assert sampling._try_box_endpoint_certificates(endpoints, floors, target, 1000)[:2] == (False, None)


def test_equal_endpoint_risks_give_a_stationary_mixture():
    profile = tuple(enumerate((Fraction(2), Fraction(1), Fraction(1))))
    assert sampling._box_endpoint_mixture_profiles([profile, profile], [1, 1, 1], 1000) == (profile,)


def test_box_profile_errors_distinguish_unavailable_rows_from_invalid_risks(monkeypatch):
    def invalid_profiles(*args):
        raise ValueError("invalid robust profile")

    monkeypatch.setattr(sampling, "_allocate_robust_profile_counts", invalid_profiles)
    with pytest.raises(ValueError, match="invalid robust profile"):
        sampling._minimum_box_profile_counts((((0, Fraction(1)),),), [1], Fraction(1), 1)


def test_box_risk_rejects_an_empty_fitting_support(monkeypatch):
    domain = SimploidalSet()
    edge = domain.add_simplex(1)
    space = BezierSpace.on_set(domain, degree=2)
    monkeypatch.setattr(sampling, "_box_chart_risk_rows", lambda *args: iter(({},)))
    with pytest.raises(ValueError, match="nonempty fitting supports"):
        sampling.minimum_box_robust_skeleton_risk_counts(space, 1, {edge: (1, 1)}, max_additional_rows=1)


def test_tied_mean_optimum_preserves_the_large_endpoint_certificate(monkeypatch):
    n = 10**30
    floors = [1, 1, 1]
    target = Fraction(2, n) + Fraction(1, n + 1)
    endpoints = [
        tuple(enumerate(row))
        for row in ((Fraction(3, 2), Fraction(1, 2), Fraction(1)), (Fraction(1, 2), Fraction(3, 2), Fraction(1)))
    ]
    exact = sampling._minimum_box_profile_counts

    def only_fixed_profiles(profiles, *args, **kwargs):
        assert len(profiles) == 1
        return exact(profiles, *args, **kwargs)

    monkeypatch.setattr(sampling, "_minimum_box_profile_counts", only_fixed_profiles)
    assert sampling._minimum_box_endpoint_counts(endpoints, floors, target, 3 * n - 2) == [n, n, n + 1]
    assert sampling._minimum_box_endpoint_counts(endpoints, floors, target, 3 * n - 3) is None


def test_endpoint_certificate_can_start_at_a_profile_already_met_by_floors():
    first = ((0, Fraction(1)), (1, Fraction(1)), (2, Fraction(1)))
    second = ((0, Fraction(3)), (1, Fraction(1)))
    assert sampling._minimum_box_endpoint_counts([first, second], [1, 1, 1], Fraction(3), 1) == [2, 1, 1]


def test_tied_endpoint_certificate_can_require_several_row_exchanges(monkeypatch):
    n = 10**30
    row = (Fraction(3, 2),) * 4 + (Fraction(1, 2),) * 4
    endpoints = [tuple(enumerate(row)), tuple(enumerate(row[::-1]))]
    floors = [1] * 8
    target = Fraction(4, n) + Fraction(4, n + 1)
    exact = sampling._minimum_box_profile_counts

    def only_fixed_profiles(profiles, *args, **kwargs):
        assert len(profiles) == 1
        return exact(profiles, *args, **kwargs)

    monkeypatch.setattr(sampling, "_minimum_box_profile_counts", only_fixed_profiles)
    counts = sampling._minimum_box_endpoint_counts(endpoints, floors, target, 8 * n - 4)
    assert counts is not None
    assert sorted(counts[:4]) == sorted(counts[4:]) == [n, n, n + 1, n + 1]
    assert sampling._minimum_box_endpoint_counts(endpoints, floors, target, 8 * n - 5) is None


@pytest.mark.parametrize(("needed", "selected"), [((0, 2), (0,)), ((2, 0), (1,)), ((2, 2), None)])
def test_tied_endpoint_gains_must_reach_both_endpoint_targets(needed, selected):
    from torch_bsf._endpoint_marginals import _select_tied_gains

    gains = [(Fraction(1), Fraction(3), 0), (Fraction(3), Fraction(1), 1)]
    assert _select_tied_gains(gains, 1, Fraction(needed[0]), Fraction(needed[1])) == selected


def test_integer_endpoint_gap_does_not_require_search_from_original_floors(monkeypatch):
    n = 10**30
    target = Fraction(4, 2 * n) + Fraction(4, 2 * n + 1) + Fraction(1, n)
    profiles = [tuple(enumerate(map(Fraction, row))) for row in ((5, 3, 1), (3, 5, 1))]
    exact = sampling._minimum_box_profile_counts

    def only_short_robust_search(profiles, minima, target, allowance, **kwargs):
        if len(profiles) == 2:
            assert allowance <= 3
        return exact(profiles, minima, target, allowance, **kwargs)

    monkeypatch.setattr(sampling, "_minimum_box_profile_counts", only_short_robust_search)
    assert sampling._minimum_box_endpoint_counts(profiles, [1, 1, 1], target, 5 * n - 2) is None
    assert sampling._minimum_box_endpoint_counts(profiles, [1, 1, 1], target, 6 * n) == [2 * n + 1, 2 * n + 1, n]


def test_near_tied_endpoint_rows_can_use_the_exact_mixture_budget(monkeypatch):
    n = 10**30
    target = Fraction(5, n) - Fraction(9, 10 * n * n)
    profiles = [tuple(enumerate(map(Fraction, row))) for row in ((0, 5, 3, 1), (0, 3, 5, 1))]
    exact = sampling._minimum_box_profile_counts

    def only_fixed_profiles(profiles, *args, **kwargs):
        assert len(profiles) == 1
        return exact(profiles, *args, **kwargs)

    monkeypatch.setattr(sampling, "_minimum_box_profile_counts", only_fixed_profiles)
    assert sampling._minimum_box_endpoint_counts(profiles, [7, 1, 1, 1], target, 5 * n - 2) == [7, 2 * n, 2 * n, n + 1]
    assert sampling._minimum_box_endpoint_counts(profiles, [7, 1, 1, 1], target, 5 * n - 3) is None


def test_endpoint_count_windows_find_a_feasible_budget_beyond_the_mixture_optimum():
    rows = ((1, 5, 7, 1), (7, 1, 0, 1))
    profiles = [tuple((i, Fraction(cost)) for i, cost in enumerate(row) if cost) for row in rows]
    floors = [2, 3, 1, 1]
    target = Fraction(7, 4)
    counts = sampling._minimum_box_endpoint_counts(profiles, floors, target, 21)
    assert counts is not None and sum(counts) == 28
    assert max(sum(Fraction(c, a) for c, a in zip(row, counts, strict=True)) for row in rows) <= target
    assert sampling._minimum_box_endpoint_counts(profiles, floors, target, 20) is None


def test_unrestricted_two_chart_box_uses_endpoint_certificate_for_multiple_shared_faces(monkeypatch):
    n = 10**25
    first, second = (tuple(enumerate(map(Fraction, row))) for row in ((5, 3, 1), (3, 5, 1)))
    target = Fraction(5, n) - Fraction(9, 10 * n * n)
    exact = sampling._minimum_box_profile_counts

    def only_fixed_profiles(profiles, *args, **kwargs):
        assert len(profiles) == 1
        return exact(profiles, *args, **kwargs)

    monkeypatch.setattr(sampling, "_minimum_box_profile_counts", only_fixed_profiles)
    solve = sampling._minimum_overlapping_box_chart_counts
    args = ([first, second], [1, 1, 1], [Fraction(0)] * 2, [Fraction(1)] * 2, target)
    assert solve(*args, 5 * n - 2, unrestricted=True) == [2 * n, 2 * n, n + 1]
    assert solve(*args, 5 * n - 3, unrestricted=True) is None


def test_endpoint_mixture_certificate_can_require_a_multiple_row_transfer(monkeypatch):
    n = 10**30
    rows = tuple(tuple(Fraction(cost, 8) for cost in row) for row in ((10, 11, 3), (6, 5, 13)))
    profiles = [tuple(enumerate(row)) for row in rows]
    target = Fraction(3, n) - Fraction(99, 100 * n * n)
    exact = sampling._minimum_box_profile_counts

    def only_fixed_profiles(profiles, *args, **kwargs):
        assert len(profiles) == 1
        return exact(profiles, *args, **kwargs)

    monkeypatch.setattr(sampling, "_minimum_box_profile_counts", only_fixed_profiles)
    counts = sampling._minimum_box_endpoint_counts(profiles, [1, 1, 1], target, 3 * n - 2)
    assert counts is not None and sum(counts) == 3 * n + 1
    assert max(sum(c / a for c, a in zip(row, counts, strict=True)) for row in rows) <= target
    assert sampling._minimum_box_endpoint_counts(profiles, [1, 1, 1], target, 3 * n - 3) is None


def test_rational_endpoint_tangents_exclude_a_large_infeasible_row_cap(monkeypatch):
    n = 10**30
    rows = ((Fraction(3, 2), Fraction(3, 2), Fraction(0)), (Fraction(1, 2), Fraction(1, 2), Fraction(2)))
    profiles = [tuple((i, cost) for i, cost in enumerate(row) if cost) for row in rows]
    target = Fraction(3, n) - Fraction(3, 4 * n * n)
    exact = sampling._minimum_box_profile_counts

    def only_fixed_profiles(profiles, *args, **kwargs):
        assert len(profiles) == 1
        return exact(profiles, *args, **kwargs)

    monkeypatch.setattr(sampling, "_minimum_box_profile_counts", only_fixed_profiles)
    solve = sampling._minimum_box_endpoint_counts
    assert solve(profiles, [1, 1, 1], target, 3 * n - 2) is None
    counts = solve(profiles, [1, 1, 1], target, 3 * n - 1)
    assert counts is not None and sum(counts) == 3 * n + 2
    assert all(sum(c / a for c, a in zip(row, counts, strict=True)) <= target for row in rows)


def test_tied_endpoint_residues_exclude_an_infeasible_mixture_budget(monkeypatch):
    deviations = tuple(range(-25, 26, 2))
    rows = [tuple((i, Fraction(104 + sign * a)) for i, a in enumerate(deviations)) for sign in (1, -1)]
    exact = sampling._minimum_box_profile_counts

    def only_fixed_profiles(profiles, *args, **kwargs):
        assert len(profiles) == 1
        return exact(profiles, *args, **kwargs)

    monkeypatch.setattr(sampling, "_minimum_box_profile_counts", only_fixed_profiles)
    assert sampling._minimum_box_endpoint_counts(rows, [1] * 26, Fraction(2028), 13) is None


def test_triangle_and_edge_box_resolve_a_one_row_gap_using_grouped_profiles():
    domain = SimploidalSet()
    triangle = domain.add_simplex(2)
    edge = triangle.face(0, 0)
    space = BezierSpace.on_set(domain, degree=2)
    target = Fraction(1, 1000)
    weight = Fraction(1, 10)
    bounds = dict.fromkeys((triangle, edge), (weight, 1 - weight))
    solve = sampling.minimum_box_robust_skeleton_risk_counts
    counts = solve(space, target, bounds, max_additional_rows=10000)
    assert sum(counts.values()) == 5685
    first, second = (
        skeleton_risk_coefficients(space, allocation="cell", evaluation_weights={chart: 1.0}) for chart in (triangle, edge)
    )
    risks = [sum(Fraction(cost) / counts[i] for i, cost in profile.items()) for profile in (first, second)]
    assert max(w * risks[0] + (1 - w) * risks[1] for w in (weight, 1 - weight)) <= target
    minimum = sum(len(proper) for _, proper in sampling._skeleton_stages(space))
    with pytest.raises(ValueError, match="within max_additional_rows"):
        solve(space, target, bounds, max_additional_rows=5684 - minimum)


def test_unrestricted_chart_pair_certification_survives_an_independent_chart():
    domain = SimploidalSet()
    triangle = domain.add_simplex(2)
    edge = triangle.face(0, 0)
    point = domain.add_vertex()
    space = BezierSpace.on_set(domain, degree=3)
    bounds = dict.fromkeys((triangle, edge, point), (0, 1))
    target = Fraction(1, 100)
    solve = sampling.minimum_box_robust_skeleton_risk_counts
    counts = solve(space, target, bounds, max_additional_rows=10000)
    assert sum(counts.values()) == 1190
    for chart in bounds:
        coefficients = skeleton_risk_coefficients(space, allocation="cell", evaluation_weights={chart: 1.0})
        assert sum(Fraction(cost) / counts[i] for i, cost in coefficients.items()) <= target
    minimum = sum(len(proper) for _, proper in sampling._skeleton_stages(space))
    with pytest.raises(ValueError, match="within max_additional_rows"):
        solve(space, target, bounds, max_additional_rows=1189 - minimum)


def test_tied_endpoint_residues_retest_after_extreme_gain_choices():
    from torch_bsf._endpoint_marginals import _select_tied_gains

    mixed, size = 1024, 15
    deviations = (*range(-(2 * size - 3), 2 * size - 2, 2), -1000, 1000)
    gains = [(Fraction(mixed + value), Fraction(mixed - value), i) for i, value in enumerate(deviations)]
    needed = Fraction(mixed * size)
    assert _select_tied_gains(gains, size, needed, needed) is None


def test_tied_endpoint_search_charges_the_same_bounded_work_budget(monkeypatch):
    n = 100
    rows = (
        (Fraction(3, 2), Fraction(1, 2), Fraction(1)),
        (Fraction(1, 2), Fraction(3, 2), Fraction(1)),
    )
    profiles = [tuple(enumerate(row)) for row in rows]
    target = Fraction(2, n) + Fraction(1, n + 1)
    monkeypatch.setattr(sampling, "_BOUNDED_PROFILE_WORK_LIMIT", 0)
    with pytest.raises(ValueError, match="bounded robust target search exceeds its work limit"):
        sampling._minimum_box_endpoint_counts(profiles, [1, 1, 1], target, 3 * n - 2)


def test_two_balanced_endpoint_groups_solve_the_fixed_total_gap_at_large_scale():
    from torch_bsf._endpoint_marginals import _mixture_slice_counts

    n = 10**30
    first = (Fraction(3, 2), Fraction(3, 2), Fraction(1, 2), Fraction(1, 2))
    rows, floors, costs = (first, first[::-1]), [1] * 4, [Fraction(1)] * 4
    target = Fraction(4, n) - Fraction(3, 4 * n * n)
    profiles = [tuple(enumerate(row)) for row in rows]
    assert sampling._minimum_box_endpoint_counts(profiles, floors, target, 4 * n - 3) is None
    work: list[int] = []
    counts = _mixture_slice_counts(
        costs, rows, floors, [n + 1, n + 1, n, n], target, sampling._minimum_risk_counts, work.append
    )
    assert 0 < sum(work) < 24 * n.bit_length()
    assert counts is not None and sum(counts) == 4 * n + 2
    assert all(sum(c / a for c, a in zip(row, counts, strict=True)) <= target for row in rows)


def test_endpoint_slices_find_a_later_budget_from_a_weaker_exact_profile():
    from torch_bsf._endpoint_marginals import _endpoint_slice_charger

    first = ((0, Fraction(4)),)
    second = ((1, Fraction(3)), (2, Fraction(5)))
    minima = [1, 1, 1]
    target = Fraction(1)
    result = sampling._minimum_box_endpoint_counts_near_bound(
        [first, second], minima, target, 25, (first, [4, 1, 1]), _endpoint_slice_charger(10000)
    )
    assert result is not None
    assert sum(result) == 20
    assert all(sum(cost / result[i] for i, cost in row) <= target for row in (first, second))


def test_grouped_endpoint_slices_balance_unequal_floors_and_reject_negative_slack():
    from torch_bsf._endpoint_marginals import _balanced_endpoint_group, _endpoint_slice_charger, _mixture_slice_counts

    assert _balanced_endpoint_group([1, 7, 3], 13) == [3, 7, 3]
    fixed = [Fraction(1), Fraction(2), Fraction(3)]
    profiles = (fixed, [Fraction(2), Fraction(1), Fraction(3)])
    optimum = [1, 1, 1]
    assert (
        _mixture_slice_counts(
            fixed, profiles, optimum, optimum, Fraction(1), sampling._minimum_risk_counts, _endpoint_slice_charger(100)
        )
        is None
    )


def test_tied_endpoint_gains_respect_pure_mixtures_and_wide_feasible_intervals():
    from torch_bsf._endpoint_marginals import _select_tied_gains, _tied_residue_can_meet_targets

    pure = [(Fraction(1), Fraction(1), 0), (Fraction(2), Fraction(1), 1)]
    assert _tied_residue_can_meet_targets(pure, 1, Fraction(2), Fraction(1))
    gains = [(Fraction(i), Fraction(6 - i), i) for i in range(1, 7)]
    selected = _select_tied_gains(gains, 3, Fraction(7), Fraction(4))
    assert selected is not None and len(selected) == 3
    assert 7 <= sum(selected) <= 14
    pair = [(Fraction(1), Fraction(3), 0), (Fraction(3), Fraction(1), 1)]
    assert _select_tied_gains(pair, 1, Fraction(5, 2), Fraction(5, 2)) is None


def test_endpoint_slice_can_adjust_three_distinct_groups_at_a_large_budget():
    n = 10**30
    rows = ((Fraction(9, 14), Fraction(5, 14), Fraction(2)), (Fraction(19, 14), Fraction(23, 14), Fraction(0)))
    profiles = [tuple((i, cost) for i, cost in enumerate(row) if cost) for row in rows]
    target = Fraction(3, n) - Fraction(99, 100 * n * n)
    solve = sampling._minimum_box_endpoint_counts
    counts = solve(profiles, [1, 1, 1], target, 3 * n - 2)
    assert counts is not None and sum(counts) == 3 * n + 1
    assert all(sum(c / a for c, a in zip(row, counts, strict=True)) <= target for row in rows)
    assert solve(profiles, [1, 1, 1], target, 3 * n - 3) is None


def test_unrestricted_chart_boxes_ignore_duplicate_parallel_edge_profiles():
    domain = SimploidalSet()
    triangle = domain.add_simplex(2)
    edge = triangle.face(0, 0)
    parallel = domain.add_simplex(1)
    for i in (0, 1):
        domain.identify(edge.face(0, i), parallel.face(0, i))
    space = BezierSpace.on_set(domain, degree=1)
    target = Fraction(1, 10000)
    bounds = dict.fromkeys((triangle, edge, parallel), (0, 1))
    solve = sampling.minimum_box_robust_skeleton_risk_counts
    counts = solve(space, target, bounds, max_additional_rows=100000)
    assert sum(counts.values()) == 16668
    minimum = sum(len(proper) for _, proper in sampling._skeleton_stages(space))
    with pytest.raises(ValueError, match="within max_additional_rows"):
        solve(space, target, bounds, max_additional_rows=16667 - minimum)


def test_endpoint_tangent_lattice_respects_constant_slopes():
    from torch_bsf._endpoint_marginals import _endpoint_tangent_lattice_allows

    endpoints = [[Fraction(1), Fraction(1)]] * 2
    reference, floors = [2, 2], [1, 1]
    assert _endpoint_tangent_lattice_allows(endpoints, reference, floors, 4, Fraction(1))
    assert not _endpoint_tangent_lattice_allows(endpoints, reference, floors, 4, Fraction(9, 10))


@pytest.mark.parametrize("perturbations", [0, 1, 2])
def test_endpoint_tangent_lattice_rejects_a_large_cap_before_slice_search(monkeypatch, perturbations):
    from torch_bsf import sampling

    def unexpected_slice(*args):
        raise AssertionError("The tangent lattice excludes the entire budget.")

    monkeypatch.setattr(sampling, "_mixture_slice_counts", unexpected_slice)
    n = 10**30
    deviations = (-5, 1, 4)
    rows = tuple(tuple(1 + Fraction(sign * a, 6) for a in deviations) for sign in (-1, 1))
    rows = tuple((row[0] + Fraction(int(i < perturbations), n**4), *row[1:]) for i, row in enumerate(rows))
    target = Fraction(3, n) - Fraction(11, 12 * n * n)
    profiles = [tuple(enumerate(row)) for row in rows]
    assert sampling._minimum_box_endpoint_counts(profiles, [1, 1, 1], target, 3 * n - 2) is None


def test_shared_endpoint_tail_subtotal_prunes_a_large_triangle_and_edge_slice():
    domain = SimploidalSet()
    triangle = domain.add_simplex(2)
    edge = triangle.face(0, 0)
    space = BezierSpace.on_set(domain, degree=4)
    target = Fraction(1, 10**10)
    interval = (Fraction(1, 10), Fraction(9, 10))
    bounds = dict.fromkeys((triangle, edge), interval)
    solve = sampling.minimum_box_robust_skeleton_risk_counts
    counts = solve(space, target, bounds, max_additional_rows=10**14)
    total = 156_127_867_516
    assert sum(counts.values()) == total
    minimum = sum(len(proper) for _, proper in sampling._skeleton_stages(space))
    with pytest.raises(ValueError, match="within max_additional_rows"):
        solve(space, target, bounds, max_additional_rows=total - minimum - 1)


def test_equivalent_endpoint_transfers_share_one_probe_per_ordered_pair(monkeypatch):
    from torch_bsf import _endpoint_marginals as endpoint_marginals

    original = endpoint_marginals._best_endpoint_transfer
    probes = []

    def record(*args):
        probes.append(args)
        return original(*args)

    monkeypatch.setattr(endpoint_marginals, "_best_endpoint_transfer", record)
    first = [Fraction(1)] * 128 + [Fraction(2)] * 128
    floors, counts = [1] * 256, [2] * 256
    solve = endpoint_marginals._endpoint_transfer_counts
    assert solve(first, first[::-1], floors, counts, Fraction(1)) is None
    assert len(probes) == 2
    monkeypatch.setattr(endpoint_marginals, "_ENDPOINT_TRANSFER_WORK_LIMIT", 0)
    assert solve(first, first[::-1], floors, counts, Fraction(1)) is None
    assert len(probes) == 2


@pytest.mark.parametrize("commensurate", [True, False])
def test_chart_budget_windows_limit_the_heterogeneous_score_tables(commensurate, monkeypatch):
    from torch_bsf import _robust_box_weights

    build = _robust_box_weights._chart_risk_prefix
    widths = []

    def bounded_prefix(costs, floors, length):
        widths.append(length)
        assert length < 128
        return build(costs, floors, length)

    monkeypatch.setattr(_robust_box_weights, "_chart_risk_prefix", bounded_prefix)
    costs: tuple[tuple[int, ...], ...]
    if commensurate:
        costs = ((1,), (1, 1), (1, 1, 1))
        cap, target, limit, optimum = Fraction(3, 4), Fraction(10, 10_000_000_001), 14_000_000_000, 14_000_000_003
    else:
        costs = ((7, 9), (9, 2), (3, 7))
        cap, target, limit, optimum = Fraction(1, 2), Fraction(1, 1000), 200_000, 70_526
    groups = [(list(map(Fraction, row)), [1] * len(row)) for row in costs]
    total_floors = sum(map(len, costs))
    args = (groups, [Fraction(0)] * 3, [cap] * 3, target)
    solvers = (sampling._minimum_risk_counts, sampling._minimum_fixed_weight_counts)
    result = _robust_box_weights._minimum_box_chart_increments(*args, limit, *solvers)
    assert result is not None and sum(result) + total_floors == optimum
    scores = sorted(
        sum(cost / count for cost, count in zip(row, sampling._minimum_risk_counts(sum(f) + extra, f, row), strict=True))
        for (row, f), extra in zip(groups, result, strict=True)
    )
    assert cap * scores[-1] + (1 - cap) * scores[-2] <= target
    assert widths
    assert _robust_box_weights._minimum_box_chart_increments(*args, optimum - total_floors - 1, *solvers) is None


def test_chart_floor_sensitive_profile_certifies_with_no_score_tables(monkeypatch):
    from torch_bsf import _robust_box_weights

    def unexpected_prefix(*args):
        raise AssertionError("The highest-risk fixed profile certifies both bounds.")

    monkeypatch.setattr(_robust_box_weights, "_chart_risk_prefix", unexpected_prefix)
    monkeypatch.setattr(_robust_box_weights, "floor_chart_weight_trials", unexpected_prefix)
    n = 10**9
    groups = [
        ([Fraction(1)] * 2, [1, 1]),
        ([Fraction(4)] * 2, [1, 1]),
        ([Fraction(9)] * 2, [100 * n] * 2),
    ]
    solve = _robust_box_weights._minimum_box_chart_increments
    args = (groups, [Fraction(0)] * 3, [Fraction(1, 2)] * 3, Fraction(1, n))
    solvers = (sampling._minimum_risk_counts, sampling._minimum_fixed_weight_counts)
    assert solve(*args, 18 * n - 4, *solvers) == [6 * n - 2, 12 * n - 2, 0]
    assert solve(*args, 18 * n - 5, *solvers) is None


def test_chart_target_marginals_certify_binding_heterogeneous_floors(monkeypatch):
    from torch_bsf import _robust_box_weights

    def unexpected_prefix(*args):
        raise AssertionError("The chart-specific rates certify the integer budget.")

    monkeypatch.setattr(_robust_box_weights, "_chart_risk_prefix", unexpected_prefix)
    n = 10**8
    groups = [
        ([Fraction(1)] * 2, [3 * n, 1]),
        ([Fraction(1)] * 2, [1, 1]),
        ([Fraction(1)] * 2, [5 * n, 1]),
    ]
    solve = _robust_box_weights._minimum_box_chart_increments
    args = (groups, [Fraction(0)] * 3, [Fraction(3, 4)] * 3, Fraction(1, n))
    solvers = (sampling._minimum_risk_counts, sampling._minimum_fixed_weight_counts)
    expected = [3 * n // 2 - 1, 4 * n - 2, 5 * n // 4 - 1]
    assert solve(*args, 10 * n, *solvers) == expected
    assert solve(*args, sum(expected) - 1, *solvers) is None


def test_chart_risk_order_uses_the_verified_cap_to_drop_a_never_worst_chart(monkeypatch):
    from torch_bsf import _robust_box_weights

    def unexpected_prefix(*args):
        raise AssertionError("Within the feasible budget only two charts can carry evaluation mass.")

    monkeypatch.setattr(_robust_box_weights, "_chart_risk_prefix", unexpected_prefix)
    n = 10**7
    groups = [
        (list(map(Fraction, (10, 7))), [1, n // 2]),
        (list(map(Fraction, (5, 1))), [20 * n, 10 * n]),
        (list(map(Fraction, (5, 8))), [10 * n, 3 * n]),
    ]
    args = (groups, [Fraction(0)] * 3, [Fraction(2, 3)] * 3, Fraction(1, n))
    solvers = (sampling._minimum_risk_counts, sampling._minimum_fixed_weight_counts)
    result = _robust_box_weights._minimum_box_chart_increments(*args, 1000 * n, *solvers)
    assert result is not None and result[1] == 0
    assert sum(result) + sum(sum(floors) for _, floors in groups) == 893_823_112
    assert _robust_box_weights._minimum_box_chart_increments(*args, sum(result) - 1, *solvers) is None


def test_chart_integer_marginal_cutoff_can_certify_an_equal_target_design():
    from torch_bsf import _robust_box_weights

    n = 10**30
    factors = (1, 4, 9)
    groups = [([Fraction(cost)] * 2, [1, 1]) for cost in factors]
    goal = Fraction(1, n)
    plans = [[2 * cost * n] * 2 for cost in factors]
    lower, upper = [Fraction(0)] * 3, [Fraction(3, 4)] * 3
    solve = _robust_box_weights._marginal_chart_profile
    profile = solve(groups, plans, lower, upper, goal)
    assert profile is not None and sum(profile) == 1
    assert all(lo <= weight <= hi for lo, weight, hi in zip(lower, profile, upper, strict=True))
    optimum = sum(map(sum, plans)) - 6
    weighted = [w * c for w, (costs, _) in zip(profile, groups, strict=True) for c in costs]
    assert sampling._minimum_fixed_weight_counts(weighted, [1] * 6, goal, optimum - 1) is None
    assert solve(groups, plans, lower, [Fraction(1, 2)] * 3, goal) is None


@pytest.mark.parametrize("n, optimum", [(10**10, 155_703_858_327), (10**14, 1_557_038_583_260_388)])
def test_continuous_floor_weights_certify_a_large_asymmetric_box(monkeypatch, n, optimum):
    from decimal import ROUND_DOWN, Inexact, localcontext

    from torch_bsf import _robust_box_weights

    def unexpected_thresholds(*args, **kwargs):
        raise AssertionError("The rational trial weight certifies the integer minimum.")

    monkeypatch.setattr(_robust_box_weights, "_minimum_chart_threshold_increments", unexpected_thresholds)
    groups = [([Fraction(1)] * 2, [large, 1]) for large in (4 * n, 5 * n, n)]
    target = Fraction(1, n)
    floors = sum(sum(local) for _, local in groups)
    args = (groups, [Fraction(1, 5)] * 3, [Fraction(1, 2)] * 3, target)
    solvers = (sampling._minimum_risk_counts, sampling._minimum_fixed_weight_counts)
    with localcontext() as ambient:
        ambient.traps[Inexact] = True
        ambient.rounding = ROUND_DOWN
        ambient.Emin, ambient.Emax = -2, 2
        result = _robust_box_weights._minimum_box_chart_increments(*args, 10 * n, *solvers)
    assert result is not None and sum(result) + floors == optimum
    scores = sorted(
        sum(Fraction(1, count) for count in sampling._minimum_risk_counts(sum(local) + extra, local, costs))
        for (costs, local), extra in zip(groups, result, strict=True)
    )
    assert scores[0] / 5 + 3 * scores[1] / 10 + scores[2] / 2 <= target
    assert _robust_box_weights._minimum_box_chart_increments(*args, sum(result) - 1, *solvers) is None


def test_chart_threshold_search_stops_at_its_certified_minimum(monkeypatch):
    from torch_bsf import _robust_box_weights

    floor = [Fraction(0)] * 3
    cap = [Fraction(1, 2)] * 3
    rows = [[Fraction(1, n + 1) for n in range(401)] for _ in floor]
    fixed_min = 300
    rank = _robust_box_weights._minimum_threshold_chart_counts
    matched = False

    def stop_at_minimum(*args):
        nonlocal matched
        assert not matched
        result, work = rank(*args)
        matched = result is not None and sum(result) == fixed_min
        return result, work

    monkeypatch.setattr(_robust_box_weights, "_minimum_threshold_chart_counts", stop_at_minimum)
    result, _ = _robust_box_weights._minimum_chart_allowance(
        rows, floor, cap, Fraction(1), Fraction(1, 101), 400, 100_000, minimum_total=fixed_min
    )
    assert matched and result == [100, 100, 100]


def test_chart_allowance_skips_thresholds_excluded_by_the_local_risk_bounds(monkeypatch):
    from torch_bsf import _robust_box_weights

    thresholds = []

    def inspect_threshold(scores, decreases, lower, capacities, threshold, target, allowance, work):
        thresholds.append(threshold)
        return None, work

    monkeypatch.setattr(_robust_box_weights, "_minimum_threshold_chart_counts", inspect_threshold)
    scores = ((Fraction(10),), (Fraction(1),))
    lower = (Fraction(2, 5),) * 2
    capacities = (Fraction(1, 2),) * 2
    solve = _robust_box_weights._minimum_chart_allowance
    assert solve(scores, lower, capacities, Fraction(1, 5), Fraction(13, 2), 1, 100) == (None, 100)
    assert thresholds == [10]
    assert solve(scores, lower, capacities, Fraction(1, 5), Fraction(6), 1, 100) == (None, 100)
    assert thresholds == [10]


def test_chart_relaxation_skips_inconsistent_totals_and_unsafe_float_scales():
    from torch_bsf._chart_floor_relaxation import relaxed_floor_chart_weights

    costs, floors = [[Fraction(1)], [Fraction(2)]], [[1], [1]]
    lower, upper, weights = [Fraction(0)] * 2, [Fraction(1)] * 2, [Fraction(1, 2)] * 2
    assert relaxed_floor_chart_weights(costs, floors, lower, upper, weights, Fraction(1), 4, 3) is None
    assert relaxed_floor_chart_weights(costs, floors, lower, upper, weights, Fraction(10**400), 2, 4) is None
    assert relaxed_floor_chart_weights(costs, floors, lower, upper, weights, Fraction(1, 10**400), 2, 4) is None


def test_chart_window_rejects_a_too_small_total_and_checks_table_work(monkeypatch):
    from torch_bsf import _robust_box_weights

    groups = [([Fraction(1)], [1])] * 3
    lower, caps = [Fraction(0)] * 3, [Fraction(1, 2)] * 3
    solve = _robust_box_weights._minimum_chart_threshold_increments
    args = (groups, lower, caps, Fraction(1), Fraction(1, 3), 2)
    assert solve(*args, minimum_total=3) is None
    monkeypatch.setattr(_robust_box_weights, "_BOX_WEIGHT_WORK_LIMIT", 2)
    with pytest.raises(ValueError, match="exceeds its work limit"):
        solve(*args, widths=[0, 0, 0])


def test_chart_tilts_reject_a_locally_unattainable_risk_under_the_cap():
    from torch_bsf import _robust_box_weights

    groups = [([Fraction(1)], [1]), ([Fraction(2)], [1])]
    solver, fixed = sampling._minimum_risk_counts, sampling._minimum_fixed_weight_counts
    lower, upper = [Fraction(0)] * 2, [Fraction(1)] * 2
    assert (
        _robust_box_weights._chart_marginal_windows(
            groups, [Fraction(1), Fraction(0)], lower, upper, 0, Fraction(1), 0, solver, fixed
        )
        is None
    )
    assert (
        _robust_box_weights._chart_marginal_windows(
            groups, [Fraction(1), Fraction(0)], lower, upper, 0, Fraction(1, 2), 0, solver, fixed
        )
        is None
    )
    tightened = _robust_box_weights._chart_marginal_windows(
        groups, [Fraction(1, 2)] * 2, lower, [Fraction(1, 2), Fraction(3, 4)], 0, Fraction(2), 0, solver, fixed
    )
    assert tightened == ([0, 0], [0, 0])
    assert _robust_box_weights._floor_sensitive_chart_weights(groups, lower, upper, Fraction(1), 0, fixed) is None


def test_chart_supporting_marginal_respects_binding_weights_and_local_optima():
    from torch_bsf import _robust_box_weights

    frac = Fraction
    assert _robust_box_weights._largest_supporting_marginal(
        [frac(1), frac(1)], [frac(0), frac(3, 4)], [frac(1), frac(1)]
    ) == frac(1, 4)
    groups = [([frac(1), frac(10)], [1, 1]), ([frac(5)], [1])]
    lower, upper = [frac(0)] * 2, [frac(1)] * 2
    solve = _robust_box_weights._marginal_chart_profile
    assert solve(groups, [[2, 1], [1]], lower, upper, frac(1)) is None
    assert solve(groups, [[1, 1], [1]], lower, upper, frac(1)) is None
    assert solve(groups, [[1, 2], [1]], lower, [frac(0), frac(1)], frac(1)) is None


def test_chart_window_can_finish_at_a_feasible_upper_budget_or_reject_the_cap():
    from torch_bsf import _robust_box_weights

    groups = [([Fraction(1)], [1])] * 2
    solve = _robust_box_weights._minimum_chart_window_from_profile
    solver, fixed = sampling._minimum_risk_counts, sampling._minimum_fixed_weight_counts
    lower, upper, weights = [Fraction(0)] * 2, [Fraction(3, 4)] * 2, [Fraction(1, 2)] * 2
    half = Fraction(1, 2)
    assert solve(groups, lower, upper, weights, [half, half], half, 2, half, 5, solver, fixed) == [1, 1]
    assert solve(groups, lower, upper, weights, [Fraction(1)] * 2, Fraction(1), 0, Fraction(3, 4), 0, solver, fixed) is None


def test_chart_relaxation_can_defer_if_the_decimal_context_cannot_represent_a_trial(monkeypatch):
    from decimal import InvalidOperation

    from torch_bsf import _chart_floor_relaxation

    def cannot_refine(*args):
        raise InvalidOperation

    monkeypatch.setattr(_chart_floor_relaxation, "_decimal_floor_chart_weights", cannot_refine)
    costs, floors = [[Fraction(1)], [Fraction(2)]], [[1], [1]]
    lower, upper, weights = [Fraction(0)] * 2, [Fraction(1)] * 2, [Fraction(1, 2)] * 2
    solve = _chart_floor_relaxation.relaxed_floor_chart_weights
    assert solve(costs, floors, lower, upper, weights, Fraction(1, 10**20), 2, 10**20) is None


def test_chart_window_rechecks_the_reduced_box_after_finding_an_incumbent():
    from torch_bsf import _robust_box_weights

    groups = [([Fraction(1)], [1]), ([Fraction(4)], [1]), ([Fraction(1, 100)], [1])]
    lower, upper = [Fraction(0)] * 3, [Fraction(1), Fraction(1), Fraction(1, 4)]
    weights = [Fraction(1, 2), Fraction(1, 2), Fraction(0)]
    scores = [Fraction(1, 6), Fraction(1, 3), Fraction(1, 100)]
    args = groups, lower, upper, weights, scores, Fraction(1, 3), 16, Fraction(1, 4)
    solvers = sampling._minimum_risk_counts, sampling._minimum_fixed_weight_counts
    solve = _robust_box_weights._minimum_chart_window_from_profile
    assert solve(*args, 17, *solvers) is None
    assert solve(*args, 22, *solvers) == [3, 15, 0]


def test_chart_windows_start_small_even_when_the_allowance_is_large():
    from torch_bsf import _robust_box_weights

    n = 10**9
    groups = [([Fraction(1)], [1]), ([Fraction(2)], [2]), ([Fraction(n)], [n])]
    lower = [Fraction(0), Fraction(0), Fraction(1, 5)]
    upper = [Fraction(3, 5), Fraction(3, 5), Fraction(1, 5)]
    args = groups, lower, upper, Fraction(21, 50)
    solvers = sampling._minimum_risk_counts, sampling._minimum_fixed_weight_counts
    solve = _robust_box_weights._minimum_box_chart_increments
    assert solve(*args, 8, *solvers) is None
    assert solve(*args, n, *solvers) == [4, 5, 0]


@pytest.mark.parametrize(
    ("target", "expected"),
    [(2, None), (Fraction(5, 2), (1, 1)), (Fraction(11, 4), (1, 2)), (Fraction(7, 2), (1, Fraction(7, 2)))],
)
def test_chart_hinge_bound_starts_at_the_largest_minimizer(target, expected):
    from torch_bsf import _robust_box_weights

    optimistic_range = _robust_box_weights._optimistic_chart_threshold_range
    assert (
        optimistic_range([Fraction(1), Fraction(3)], [Fraction(0)] * 2, [Fraction(3, 4)] * 2, Fraction(1), target) == expected
    )


def test_chart_hinge_range_skips_inactive_breakpoints():
    from torch_bsf._robust_box_weights import _optimistic_chart_threshold_range as threshold_range

    # At the largest minimizing threshold, all capacities for smaller scores
    # are strictly inactive. The two equal scores there straddle the mass cutoff.
    smallest = [Fraction(1, i) for i in range(2, 258)] + [Fraction(1)] * 2 + [Fraction(2)]
    lower = [Fraction(0)] * len(smallest)
    capacities = [Fraction(1, 2)] * len(smallest)
    assert threshold_range(smallest, lower, capacities, Fraction(1), Fraction(7, 5)) is None
    assert threshold_range(smallest, lower, capacities, Fraction(1), Fraction(7, 4)) == (1, Fraction(3, 2))


def test_optional_chart_relaxation_respects_its_local_work_allowance(monkeypatch):
    from torch_bsf import _chart_floor_relaxation

    def unexpected_score(*args):
        raise AssertionError("A trial whose allowance is exhausted should reuse its initial profile.")

    monkeypatch.setattr(_chart_floor_relaxation, "_CHART_RELAXATION_WORK_LIMIT", 0)
    monkeypatch.setattr(_chart_floor_relaxation, "_continuous_chart_scores", unexpected_score)
    groups, floors = [[Fraction(1)], [Fraction(2)]], [[1], [1]]
    lower, upper = [Fraction(0)] * 2, [Fraction(1)] * 2
    initial = [Fraction(1, 2)] * 2
    solve = _chart_floor_relaxation.relaxed_floor_chart_weights
    assert solve(groups, floors, lower, upper, initial, Fraction(1), 2, 10**14) == tuple(initial)


def test_progressive_chart_window_rounds_a_certified_bound_to_the_next_power_of_two(monkeypatch):
    from torch_bsf import _robust_box_weights

    groups = [
        ([Fraction(21), Fraction(40)], [111, 174]),
        ([Fraction(9)], [151]),
        ([Fraction(15)], [89]),
        ([Fraction(12), Fraction(13)], [166, 31]),
    ]
    lower = [Fraction(0), Fraction(1, 20), Fraction(1, 20), Fraction(0)]
    upper = [Fraction(9, 20), Fraction(1, 4), Fraction(1, 2), Fraction(2, 5)]
    capacities = [hi - lo for lo, hi in zip(lower, upper, strict=True)]
    exact = _robust_box_weights._minimum_chart_allowance
    probes = []

    def record(scores, lower, caps, remaining, target, allowance, work, *, minimum_total):
        probes.append(allowance)
        return exact(scores, lower, caps, remaining, target, allowance, work, minimum_total=minimum_total)

    monkeypatch.setattr(_robust_box_weights, "_minimum_chart_allowance", record)
    counts = _robust_box_weights._minimum_chart_threshold_increments(
        groups, lower, capacities, Fraction(9, 10), Fraction(8, 25), 424, minimum_total=29
    )
    assert counts == [0, 0, 0, 32]
    assert probes == [29, 32]


def test_near_floor_chart_budget_uses_an_exact_probe_before_relaxation(monkeypatch):
    from torch_bsf import _robust_box_weights

    def unexpected_relaxation(*args):
        raise AssertionError("The small exact budget does not need a continuous trial.")

    monkeypatch.setattr(_robust_box_weights, "floor_chart_weight_trials", unexpected_relaxation)
    faces = 500
    groups = [([Fraction(n)] * faces, [n] * faces) for n in (100, 150, 200)]
    target = faces - Fraction(1, 600)
    lower, upper = [Fraction(0)] * 3, [Fraction(1, 2)] * 3
    solve = _robust_box_weights._minimum_box_chart_increments
    solvers = sampling._minimum_risk_counts, sampling._minimum_fixed_weight_counts
    assert solve(groups, lower, upper, target, 1000, *solvers) == [1, 1, 0]


@pytest.mark.parametrize(
    ("n", "allocation_work", "expected_trials", "expected_total"),
    [
        (486_426, 4096, [True], 8_477_727),
        (486_426, 10**7, [True, False], 8_477_727),
        (16_000_000, 4096, [True, False], 278_846_191),
    ],
)
def test_chart_weight_relaxation_resumes_when_exact_threshold_search_is_wide(
    monkeypatch, n, allocation_work, expected_trials, expected_total
):
    from torch_bsf import _robust_box_weights

    monkeypatch.setattr(_robust_box_weights, "_CHART_TRIAL_ALLOCATION_WORK_LIMIT", allocation_work)
    trials = _robust_box_weights.floor_chart_weight_trials
    yielded = []

    def trace(*args):
        for weights, resumable in trials(*args):
            yielded.append(resumable)
            yield weights, resumable

    monkeypatch.setattr(_robust_box_weights, "floor_chart_weight_trials", trace)
    costs = [Fraction(1), Fraction(1), *(Fraction(i, n**4) for i in range(1, 121))]
    groups = [(costs, [x * n, 1, *([1] * 120)]) for x in (5, 6, 2)]
    lower, upper = [Fraction(1, 5)] * 3, [Fraction(1, 2)] * 3
    witness = _robust_box_weights._minimum_box_chart_increments(
        groups, lower, upper, Fraction(1, n), 15 * n, sampling._minimum_risk_counts, sampling._minimum_fixed_weight_counts
    )
    assert yielded == expected_trials
    assert witness is not None and sum(witness) + sum(sum(floors) for _, floors in groups) == expected_total


def test_near_floor_probe_expands_until_its_work_budget_is_used(monkeypatch):
    from torch_bsf import _robust_box_weights

    def unexpected_relaxation(*args):
        raise AssertionError("The bounded exact probe should find the 22-row expansion.")

    monkeypatch.setattr(_robust_box_weights, "floor_chart_weight_trials", unexpected_relaxation)
    domain = SimploidalSet()
    charts = [domain.add_simplex(2) for _ in range(40)]
    space = BezierSpace.on_set(domain, degree=9)
    stages = sampling._skeleton_stages(space)
    row = next(sampling._box_chart_risk_rows(space, stages, [space.cell_id(charts[0])]))
    floors = dict(stages)
    target = sum(Fraction(c) / len(floors[i]) for i, c in row.items()) - Fraction(1, 10000)
    bounds = {chart: (0, Fraction(80 + i, 1600)) for i, chart in enumerate(charts)}
    counts = sampling.minimum_box_robust_skeleton_risk_counts(space, target, bounds, max_additional_rows=10**6)
    assert sum(counts.values()) - sum(map(len, floors.values())) == 22


def test_an_exhausted_near_floor_probe_leaves_room_for_other_chart_certificates(monkeypatch):
    from torch_bsf import _robust_box_weights

    groups = [([Fraction(cost)], [floor]) for cost, floor in ((8, 5), (7, 4), (2, 6))]
    args = groups, [Fraction(0)] * 3, [Fraction(3, 10), Fraction(7, 10), Fraction(3, 5)], Fraction(1), Fraction(1, 4)
    with pytest.raises(ValueError, match="exceeds its work limit"):
        _robust_box_weights._minimum_chart_threshold_increments(*args, 30, minimum_total=14, work_limit=96)

    for work_limit in (0, 96):
        monkeypatch.setattr(_robust_box_weights, "_BOX_WEIGHT_WORK_LIMIT", work_limit)
        assert _robust_box_weights._near_floor_chart_probe(*args, 14, 1000) is None


def test_near_floor_chart_probe_surfaces_unexpected_solver_errors(monkeypatch):
    from torch_bsf import _robust_box_weights

    def invalid_chart(*args, **kwargs):
        raise ValueError("Invalid chart score")

    monkeypatch.setattr(_robust_box_weights, "_minimum_chart_threshold_increments", invalid_chart)
    groups = [([Fraction(1)], [1])] * 3
    with pytest.raises(ValueError, match="Invalid chart score"):
        _robust_box_weights._near_floor_chart_probe(
            groups, [Fraction(0)] * 3, [Fraction(1, 2)] * 3, Fraction(1), Fraction(1, 2), 1, 1000
        )


def test_repeated_chart_floors_keep_the_large_decimal_budget_certificate(monkeypatch):
    from torch_bsf import _robust_box_weights

    def unexpected_thresholds(*args, **kwargs):
        raise AssertionError("The floor-aware profile certifies the minimum.")

    monkeypatch.setattr(_robust_box_weights, "_minimum_chart_threshold_increments", unexpected_thresholds)
    n = 10**35
    groups = [([Fraction(1)] * 4, [x * n, 1, x * n, 1]) for x in (4, 5, 1)]
    floors = sum(sum(minima) for _, minima in groups)
    target = Fraction(2, n)
    lower, upper = [Fraction(1, 5)] * 3, [Fraction(1, 2)] * 3
    solvers = sampling._minimum_risk_counts, sampling._minimum_fixed_weight_counts
    result = _robust_box_weights._minimum_box_chart_increments(groups, lower, upper, target, 20 * n, *solvers)
    assert result is not None
    assert floors + sum(result) == 3114077166520775107202316787812672734


def test_small_band_above_the_chart_bound_is_checked_before_continuous_relaxation(monkeypatch):
    from torch_bsf import _robust_box_weights

    def unexpected_relaxation(*args):
        raise AssertionError("The nearby exact budget does not need a continuous trial.")

    monkeypatch.setattr(_robust_box_weights, "floor_chart_weight_trials", unexpected_relaxation)
    groups = [([Fraction(a)], [floor]) for a, floor in zip((1, 2, 3, 4), (997, 2001, 3004, 3996), strict=True)]
    upper = [Fraction(7, 10), Fraction(1, 2), Fraction(7, 10), Fraction(7, 10)]
    solve = _robust_box_weights._minimum_box_chart_increments
    args = (groups, [Fraction(0)] * 4, upper, Fraction(999, 10**6))
    solvers = sampling._minimum_risk_counts, sampling._minimum_fixed_weight_counts
    assert solve(*args, 1000, *solvers) == [5, 1, 0, 9]
    assert solve(*args, 14, *solvers) is None


def test_chart_tilt_limits_exclude_the_recipient_from_the_donor_minimum():
    from torch_bsf import _robust_box_weights as chart_budgets

    weights = [Fraction(1, 2), Fraction(1, 4), Fraction(1, 4)]
    lower = [Fraction(1, 2), Fraction(1, 8), Fraction(0)]
    upper = [Fraction(1)] * 3
    assert chart_budgets._chart_tilt_masses(weights, lower, upper) == [Fraction(1, 2), 0, 0]

    size = 2000
    fixed = [Fraction(1, 2 * size)] * size
    weights = [*fixed, Fraction(1, 6), Fraction(1, 6), Fraction(1, 6)]
    lower = [*fixed, Fraction(0), Fraction(0), Fraction(0)]
    upper = [*fixed, Fraction(1, 2), Fraction(1, 2), Fraction(1, 2)]
    assert chart_budgets._chart_tilt_masses(weights, lower, upper) == [0] * len(weights)


def test_dominated_charts_do_not_consume_exact_threshold_work():
    from torch_bsf import _robust_box_weights

    groups = [
        ([Fraction(12)], [24]),
        (list(map(Fraction, (24, 6, 24, 16))), [7, 33, 29, 35]),
        (list(map(Fraction, (7, 6, 3))), [15, 22, 25]),
    ]
    inactive = 4500
    groups += [([Fraction(1, 10**8)], [1])] * inactive
    lower = [Fraction(1, 20)] + [Fraction(0)] * (inactive + 2)
    upper = [Fraction(13, 20), Fraction(11, 20), Fraction(13, 20)] + [Fraction(1, 10**8)] * inactive
    counts = _robust_box_weights._minimum_box_chart_increments(
        groups,
        lower,
        upper,
        Fraction(266579651, 167475000),
        162,
        sampling._minimum_risk_counts,
        sampling._minimum_fixed_weight_counts,
    )
    assert counts == [0, 25, 0] + [0] * inactive


@pytest.mark.parametrize("reverse", [False, True])
def test_tightened_chart_caps_keep_different_mandatory_subtotals_separate(reverse):
    from torch_bsf import _robust_box_weights

    groups = [([Fraction(12)], [1]), ([Fraction(12)], [1]), ([Fraction(240000)], [100000])]
    caps = [Fraction(4, 5), Fraction(7, 10)]
    if reverse:
        caps.reverse()
    args = groups, [Fraction(0)] * 3, [*caps, Fraction(2, 5)], Fraction(8951, 8950)
    solvers = sampling._minimum_risk_counts, sampling._minimum_fixed_weight_counts
    solve = _robust_box_weights._minimum_box_chart_increments
    assert solve(*args, 358, *solvers) == [179, 179, 0]
    assert solve(*args, 357, *solvers) is None


def test_continuous_chart_relaxation_crosses_staggered_floor_breakpoints():
    from decimal import Decimal, localcontext

    from torch_bsf._chart_floor_relaxation import _continuous_chart_scores

    with localcontext() as context:
        context.prec = 70
        scale = Decimal(2)
        floors = [scale**i for i in range(80)]
        groups = [{(Decimal(1), floor): 1 for floor in floors}]
        # The first three rows sit at a common level. The remaining floors bind.
        total = 3 * Decimal(5) + sum(floors[3:])
        (risk,) = _continuous_chart_scores(groups, [Decimal(1)], total, Decimal(0), Decimal.sqrt)
        assert risk == 3 / Decimal(5) + sum(1 / floor for floor in floors[3:])


def test_proportional_endpoint_groups_share_an_exact_weighted_subtotal(monkeypatch):
    original = sampling._minimum_risk_counts
    weighted_groups = []

    def record(total, floors, costs, **kwargs):
        weighted_groups.append(tuple(costs))
        return original(total, floors, costs, **kwargs)

    monkeypatch.setattr(sampling, "_endpoint_transfer_counts", lambda *args, **kwargs: None)
    monkeypatch.setattr(sampling, "_minimum_risk_counts", record)
    n = 10**30
    rows = (
        (Fraction(3, 2), Fraction(6), Fraction(1, 2), Fraction(2)),
        (Fraction(1, 2), Fraction(2), Fraction(3, 2), Fraction(6)),
    )
    profiles = [tuple(enumerate(row)) for row in rows]
    target = Fraction(6, n) - Fraction(3, 4 * n * n)
    solve = sampling._minimum_box_endpoint_counts
    assert solve(profiles, [1] * 4, target, 6 * n - 3) is None
    counts = solve(profiles, [1] * 4, target, 6 * n - 2)
    assert counts is not None and sum(counts) == 6 * n + 2
    assert (Fraction(2), Fraction(8)) in weighted_groups
    assert all(sum(c / a for c, a in zip(row, counts, strict=True)) <= target for row in rows)


def test_shared_face_certificate_charges_each_private_allocation(monkeypatch):
    costs = [Fraction(1), Fraction(2)]
    floors = [1, 1, 1, 1, 1]
    blocks = [
        ([1, 2], costs, [1, 1], Fraction(1)),
        ([3, 4], costs, [1, 1], Fraction(1)),
    ]
    target, shared_count = Fraction(1, 1000), 4000
    candidate, _ = sampling._shared_counts_with_cap(floors, blocks, 0, shared_count, target, 20_000)
    assert candidate is not None
    original = sampling._minimum_risk_counts
    charged: list[int] = []
    allocations: list[int] = []

    def allocate(total, minima, coefficients, **kwargs):
        allocations.append(len(minima))
        return original(total, minima, coefficients, **kwargs)

    monkeypatch.setattr(sampling, "_minimum_risk_counts", allocate)
    assert (
        sampling._shared_counts_with_cap(floors, blocks, 0, shared_count, target, 20_000, charge=charged.append)[0]
        == candidate
    )
    assert len(allocations) > len(blocks)
    assert sum(charged) >= sum(allocations)

    charged.clear()
    allocations.clear()
    assert sampling._shared_counts_with_cap(floors, blocks, 0, shared_count, target, 4010, charge=charged.append)[0] is None
    assert allocations == [2] and sum(charged) > 2


def test_endpoint_window_charges_rejected_tangent_caps():
    from torch_bsf._endpoint_marginals import _minimum_counts_near_mixture_bound

    costs = [Fraction(1)] * 2
    charged: list[int] = []

    def unexpected(*args):
        raise AssertionError("Rejected tangent caps require no allocation.")

    assert (
        _minimum_counts_near_mixture_bound(
            costs,
            ([Fraction(2)] * 2, [Fraction(0)] * 2),
            [50, 50],
            [1, 1],
            [50, 50],
            Fraction(41, 1000),
            103,
            unexpected,
            unexpected,
            charged.append,
        )
        is None
    )
    assert charged == [2] + [4] * 5


def test_shared_face_relaxation_debits_each_bound_evaluation():
    profiles = [((0, Fraction(1)), (1 + 2 * i, Fraction(1)), (2 + 2 * i, Fraction(2))) for i in range(3)]
    scale = 1 << 250
    charge = sampling._endpoint_slice_charger(100)
    with pytest.raises(ValueError, match="bounded robust target search exceeds its work limit"):
        sampling._minimum_shared_robust_counts(profiles, [1] * 7, Fraction(1, scale), maximum_total=30 * scale, charge=charge)

    _, blocks = sampling._shared_robust_blocks(profiles, [1] * 7, Fraction(1, scale), 0)
    work: list[int] = []
    relaxed = sampling._shared_floor_bound(blocks, 6, Fraction(1, scale), 32, charge=work.append)
    assert relaxed(2 * scale) > 2 * scale
    assert relaxed(3 * scale) > 3 * scale
    assert work == [2, 2]


def test_chart_separation_passes_only_evaluated_floors_to_each_cut_solver(monkeypatch):
    original = sampling._minimum_unrestricted_box_counts
    calls: list[int] = []

    def solve_cuts(profiles, floors, target, allowance, **kwargs):
        calls.append(len(floors))
        assert all(i < 4 for row in profiles for i, _ in row)
        return original(profiles, floors, target, allowance, **kwargs)

    monkeypatch.setattr(sampling, "_minimum_unrestricted_box_counts", solve_cuts)
    indices = [45, 199, 770, 1000]
    profiles = [
        ((indices[0], Fraction(1)), (indices[1], Fraction(2))),
        ((indices[2], Fraction(2)), (indices[3], Fraction(1))),
        ((indices[0], Fraction(1)),),
    ]
    floors = [17] * 4000
    for i in indices:
        floors[i] = 1
    args = profiles, floors, [Fraction(0)] * 3, [Fraction(1), Fraction(1), Fraction(1, 2)], Fraction(1, 10)
    counts = sampling._minimum_separated_box_counts(*args, 114)
    assert counts is not None
    assert sum(counts[i] for i in indices) == 118
    assert all(count == 17 for i, count in enumerate(counts) if i not in indices)
    assert len(calls) >= 2 and set(calls) == {4}
    assert sampling._minimum_separated_box_counts(*args, 113) is None


def test_endpoint_group_bisection_debits_even_when_no_slice_is_visited():
    from torch_bsf._endpoint_marginals import _mixture_group_totals

    n = 10**100
    first = [Fraction(3), Fraction(1)]
    second = [Fraction(1), Fraction(3)]
    args = [Fraction(2)] * 2, (first, second), [1, 1], [n, n], Fraction(4, n), Fraction(1, n**2)

    def score(_index, count):
        return Fraction(1, count)

    work: list[int] = []
    assert _mixture_group_totals(*args, score, work.append) == [n, n]
    assert sum(work) > 1000
    with pytest.raises(ValueError, match="bounded robust target search exceeds its work limit"):
        _mixture_group_totals(*args, score, sampling._endpoint_slice_charger(100))


def test_endpoint_tail_tangent_charges_each_uncached_suffix_once():
    from torch_bsf._endpoint_marginals import _endpoint_tail_tangent

    size = 12
    first = [Fraction(i) for i in range(1, 1 + size)]
    second = first[::-1]
    bounds = [(1, 4)] * size
    order = list(range(size))
    reference = [2] * size

    def score(_index, count):
        return Fraction(1, count)

    work: list[int] = []
    lookup = _endpoint_tail_tangent((first, second), bounds, order, reference, score, work.append)
    lookup(1, 24)
    lookup(1, 23)
    lookup(2, 22)
    assert len(work) == 2 and work[0] >= 22 and work[1] >= 20
    limited = _endpoint_tail_tangent((first, second), bounds, order, reference, score, sampling._endpoint_slice_charger(10))
    with pytest.raises(ValueError, match="bounded robust target search exceeds its work limit"):
        limited(1, 24)


def test_fixed_profile_bulk_marginal_scans_debit_each_face(monkeypatch):
    count = 1 << 250
    floors = [1] * 4
    costs = list(map(Fraction, (3, 11, 19, 31)))
    original = sampling._marginal_counts_above
    visited: list[int] = []

    def record(cutoff, scaled, minimum, total):
        visited.append(len(minimum))
        return original(cutoff, scaled, minimum, total)

    monkeypatch.setattr(sampling, "_marginal_counts_above", record)
    with pytest.raises(ValueError, match="bounded robust target search exceeds its work limit"):
        sampling._minimum_risk_counts(count, floors, costs, charge=sampling._endpoint_slice_charger(20))
    assert visited == [4] * 4

    visited.clear()
    work: list[int] = []
    seen = sampling._minimum_risk_counts(count, floors, costs, charge=work.append)
    assert sum(seen) == count and sum(work) >= sum(visited) + len(floors)


def test_fixed_risk_inverse_charges_activation_before_comparing_roots(monkeypatch):
    size = 2048
    costs = [Fraction(10**6 + i, 10**6) for i in range(size)]
    floors = [1] * size
    baseline = sum(costs, Fraction(0))
    target = 3 * baseline / 4
    compared: list[int] = []
    original = sampling._compare_root_sum

    def trace(terms, bound, **kwargs):
        compared.append(len(terms))
        return original(terms, bound, **kwargs)

    monkeypatch.setattr(sampling, "_compare_root_sum", trace)
    with pytest.raises(ValueError, match="bounded robust target search exceeds its work limit"):
        sampling._minimum_target_risk_budget(costs, floors, target, charge=sampling._endpoint_slice_charger(size))
    assert compared == []

    work: list[int] = []
    result = sampling._active_target_risk(costs, floors, baseline, target, work.append)
    assert result[1] == size
    assert len(compared) >= 10
    assert sum(work) >= 2 * sum(compared)


def test_large_standalone_endpoint_budget_keeps_the_original_probe_allowance():
    domain = SimploidalSet()
    triangle = domain.add_simplex(2)
    edge = triangle.face(0, 0)
    space = BezierSpace.on_set(domain, degree=2)
    bounds = dict.fromkeys((triangle, edge), (Fraction(1, 10), Fraction(9, 10)))
    n = 10**100
    target = Fraction(1, n)
    result = sampling.minimum_box_robust_skeleton_risk_counts(space, target, bounds, max_additional_rows=10 * n)
    assert sum(result.values()) < 10 * n
    stages = sampling._skeleton_stages(space)
    rows = sampling._box_chart_risk_rows(space, stages, [space.cell_id(triangle), space.cell_id(edge)])
    first, second = (sum(Fraction(cost) / result[i] for i, cost in row.items()) for row in rows)
    assert all(w * first + (1 - w) * second <= target for w in bounds[triangle])


def test_chart_separation_limits_work_before_expanding_supports(monkeypatch):
    class UnreadSupport(tuple[tuple[int, Fraction], ...]):
        def __iter__(self):
            raise AssertionError("No fitting-face remap fits in the first-round allowance.")

    monkeypatch.setattr(sampling, "_BOUNDED_PROFILE_WORK_LIMIT", 0)
    with pytest.raises(ValueError, match="bounded robust target search exceeds its work limit"):
        sampling._minimum_separated_box_counts(
            [UnreadSupport(((0, Fraction(1)),))], [1], [Fraction(0)], [Fraction(1)], Fraction(1), 0
        )


def test_matching_phase_debits_full_component_setup(monkeypatch):
    from torch_bsf import _robust_bipartite_budget

    def unexpected(*args):
        raise AssertionError("The phase allowance cannot allocate the distance array.")

    monkeypatch.setattr(_robust_bipartite_budget, "_alternating_layers", unexpected)
    with pytest.raises(ValueError, match="bounded robust target search exceeds its work limit"):
        _robust_bipartite_budget._matching_cover([0, 1], [[2], [3], [0], [1]], [-1] * 4, sampling._endpoint_slice_charger(5))


def test_interval_cover_shortcut_debits_shared_search_work():
    profiles = [((i, Fraction(1, 2)), (i + 1, Fraction(1, 2))) for i in range(2)]
    solve = sampling._minimum_robust_component_with_allowance
    args = profiles, [1, 1, 1], Fraction(3, 4), 6
    with pytest.raises(ValueError, match="bounded robust target search exceeds its work limit"):
        solve(*args, charge=sampling._endpoint_slice_charger(0))
    work: list[int] = []
    assert solve(*args, charge=work.append) == (1, 2, 1)
    assert sum(work) >= 7


def test_continuous_chart_scoring_clamps_two_floors_before_sorting_a_wide_tail():
    from torch_bsf._chart_floor_relaxation import _continuous_chart_scores

    group = {(1.0 + i / 10**8, 1.0): 1 for i in range(20_000)}
    group[1.0, 16_000.0] = group[1.0, 2.0] = 1
    charged: list[int] = []
    result = _continuous_chart_scores([group], [1.0], 45_000.0, 0.0, math.sqrt, charged.append)
    base = sum(math.sqrt(cost) for cost, floor in group if floor == 1.0)
    assert result == pytest.approx([base**2 / 28_998 + 1 / 16_000 + 1 / 2])
    assert charged == [20_002, 20_001, 20_000]


def test_continuous_chart_weight_trials_preserve_the_probability_box_in_decimal():
    from torch_bsf._chart_floor_relaxation import _continuous_chart_scores, floor_chart_weight_trials

    assert _continuous_chart_scores([{(1.0, 2.0): 1}], [0.0], 2.0, 0.0, math.sqrt) == [0.5]
    lower = [Fraction(1, 5)] * 3
    upper = [Fraction(1, 2)] * 3
    n = 10**20
    trials = list(
        floor_chart_weight_trials(
            [[Fraction(k)] for k in (1, 2, 3)],
            [[n], [2 * n], [1]],
            lower,
            upper,
            [Fraction(1, 3)] * 3,
            Fraction(1, n),
            8 * n,
            8 * n,
        )
    )
    assert len(trials) == 1
    weights, resumable = trials[0]
    assert not resumable and sum(weights) == 1
    assert all(lo <= weight <= hi for lo, weight, hi in zip(lower, weights, upper, strict=True))


def test_chart_threshold_probe_counts_distinct_feasible_thresholds(monkeypatch):
    from torch_bsf import _robust_box_weights as chart_budgets

    estimate = chart_budgets._chart_threshold_probe_work
    groups = [([Fraction(1)], [1]), ([Fraction(2)], [1]), ([Fraction(3)], [1])]
    args = groups, sampling._minimum_risk_counts, [0] * 3, [4] * 3, [Fraction(0)] * 3, [Fraction(1)] * 3, Fraction(1)
    monkeypatch.setattr(chart_budgets, "_CHART_TRIAL_THRESHOLD_WORK_LIMIT", 12)
    assert estimate(*args, Fraction(1, 10), 10) == 0
    assert estimate(*args, Fraction(10), 10) == 15

    # Identical streams and a flat zero-cost stream contribute each score only once.
    monkeypatch.setattr(chart_budgets, "_CHART_TRIAL_THRESHOLD_WORK_LIMIT", 21)
    groups[:] = [([Fraction(1)], [1]), ([Fraction(1)], [1]), ([Fraction(0)], [1])]
    assert estimate(*args, Fraction(1, 3), 10) == 9
    assert estimate(*args, Fraction(1, 3), 0) == 9

    groups[:] = [([Fraction(k)], [1]) for k in (11, 7, 5)]
    half_caps = (*args[:-2], [Fraction(1, 2)] * 3, Fraction(1))
    assert estimate(*half_caps, Fraction(10), 10) == 24


def test_resumed_chart_weights_can_certify_feasibility_or_reject_the_cap(monkeypatch):
    from torch_bsf import _robust_box_weights as chart_budgets

    groups = [([Fraction(1)], [1])] * 3
    lower, upper = [Fraction(0)] * 3, [Fraction(1, 2)] * 3
    monkeypatch.setattr(chart_budgets, "_chart_marginal_windows", lambda *args: ([0] * 3, [3] * 3))
    monkeypatch.setattr(chart_budgets, "_chart_threshold_probe_work", lambda *args: 10**6)
    solve = chart_budgets._minimum_chart_window_with_all_active_charts
    solvers = sampling._minimum_risk_counts, sampling._minimum_fixed_weight_counts
    initial = [Fraction(1, 4), Fraction(3, 8), Fraction(3, 8)]
    refined = (Fraction(1, 3),) * 3

    assert solve(groups, lower, upper, initial, 0, Fraction(1, 2), 3, *solvers, None, iter([(refined, False)])) == [1, 1, 1]
    assert solve(groups, lower, upper, initial, 0, Fraction(1, 2), 2, *solvers, None, iter([(refined, False)])) is None


@pytest.mark.parametrize(("retry", "both_exhaust"), [(False, False), (True, False), (True, True)])
def test_resumed_chart_profile_intersects_the_original_exact_windows(monkeypatch, retry, both_exhaust):
    from torch_bsf import _robust_box_weights as chart_budgets

    groups = [([Fraction(1)], [1])] * 3
    lower, upper = [Fraction(0)] * 3, [Fraction(1, 2)] * 3
    monkeypatch.setattr(chart_budgets, "_chart_threshold_probe_work", lambda *args: None if retry else 10**6)
    initial = [Fraction(1, 4), Fraction(3, 8), Fraction(3, 8)]
    refined = (Fraction(1, 3),) * 3
    target = Fraction(7, 8)
    solvers = sampling._minimum_risk_counts, sampling._minimum_fixed_weight_counts
    visited: list[tuple[Fraction, ...]] = []

    def windows(local_groups, weights, local_lower, local_upper, minimum, goal, allowance, *callbacks):
        assert local_groups == groups and local_lower == lower and local_upper == upper
        assert goal == target and allowance == 3
        visited.append(tuple(weights))
        if weights == refined:
            assert minimum == 1
            return [1, 0, 0], [2, 3, 3]
        return [0, 0, 0], [3, 1, 1]

    exact = chart_budgets._minimum_chart_threshold_increments

    attempts: list[list[int]] = []

    def check_intersection(*args, **kwargs):
        attempts.append(kwargs["widths"])
        if retry and len(attempts) == 1:
            assert attempts[0] == [3, 1, 1]
            raise chart_budgets._ChartThresholdWorkExhausted(chart_budgets._WORK_ERROR)
        assert kwargs["widths"] == [1, 1, 1] and args[-1] == 2
        if both_exhaust:
            raise chart_budgets._ChartThresholdWorkExhausted(chart_budgets._WORK_ERROR)
        return exact(*args, **kwargs)

    monkeypatch.setattr(chart_budgets, "_chart_marginal_windows", windows)
    monkeypatch.setattr(chart_budgets, "_minimum_chart_threshold_increments", check_intersection)
    solve = chart_budgets._minimum_chart_window_with_all_active_charts

    def run():
        return solve(groups, lower, upper, initial, 0, target, 3, *solvers, None, iter([(refined, False)]))

    if both_exhaust:
        with pytest.raises(chart_budgets._ChartThresholdWorkExhausted):
            run()
        assert len(attempts) == 2
    else:
        result = run()
        assert result is not None and sorted(result) == [0, 1, 1]
    assert visited == [tuple(initial), refined]


def test_chart_threshold_probe_advances_adjacent_exact_scores_with_one_heap(monkeypatch):
    from torch_bsf import _robust_box_weights as chart_budgets

    monkeypatch.setattr(chart_budgets, "_CHART_TRIAL_THRESHOLD_WORK_LIMIT", 1200)
    costs = [[Fraction(k), Fraction(0)] for k in (1, 2, 3)]
    calls: list[int] = []
    original = sampling._minimum_risk_counts

    def allocate(total, minima, coefficients):
        calls.append(total)
        return original(total, minima, coefficients)

    args = [(row, [1, 1]) for row in costs], allocate
    width = 200
    threshold = Fraction(2, width + 1)
    feasible = {cost / n for cost, _ in costs for n in range(1, width + 2) if cost / n >= threshold}
    result = chart_budgets._chart_threshold_probe_work(
        *args, [0] * 3, [width] * 3, [Fraction(0)] * 3, [Fraction(1, 2)] * 3, Fraction(1), Fraction(10), width
    )
    assert result == 3 * min(len(feasible), 401)
    assert 0 < len(calls) < 75


def test_chart_relaxation_stops_after_the_continuation_work_budget(monkeypatch):
    from torch_bsf import _chart_floor_relaxation as relaxation

    original = relaxation._continuous_chart_scores
    visits: list[bool] = []

    def traced(groups, weights, total, zero, root, charge, *, clamp_first):
        visits.append(clamp_first)
        return original(groups, weights, total, zero, root, charge, clamp_first=clamp_first)

    monkeypatch.setattr(relaxation, "_continuous_chart_scores", traced)
    trials = relaxation._numeric_floor_chart_weights(
        [[1.0]], [[0.25]], [1.0], [1.0], [1.0], 2.0, 0.25, 0.0, 1.0, 1e-14, 100, math.sqrt, 1
    )
    assert list(trials) == [([1.0], True), ([1.0], False)]
    assert visits == [False, True, True]


def test_chart_threshold_probe_respects_the_joint_row_budget_floor():
    from torch_bsf import _robust_box_weights as chart_budgets

    groups = [[Fraction(k, 1000)] for k in (1000, 1001, 1002)]
    width = 4000
    result = chart_budgets._chart_threshold_probe_work(
        [(costs, [1]) for costs in groups],
        sampling._minimum_risk_counts,
        [0] * 3,
        [width] * 3,
        [Fraction(0)] * 3,
        [Fraction(1, 2)] * 3,
        Fraction(1),
        Fraction(1, 1950),
        width,
    )
    assert result == 462


def test_chart_threshold_probe_stops_before_expensive_exact_allocations():
    from torch_bsf import _robust_box_weights as chart_budgets

    def unexpected(*args):
        raise AssertionError("One allocation already exceeds the probe work allowance.")

    groups = [([Fraction(1)] * 501, [1] * 501)] * 3
    width = 4000
    lower = [Fraction(0)] * 3
    caps = [Fraction(1, 2)] * 3
    estimate = chart_budgets._chart_threshold_probe_work
    assert estimate(groups, unexpected, [0] * 3, [width] * 3, lower, caps, Fraction(1), Fraction(1), width) is None

    width = 10**6
    assert estimate(groups, unexpected, [0] * 3, [width] * 3, lower, caps, Fraction(1), Fraction(1), width) is None


@pytest.mark.parametrize("exhausted", [False, True])
def test_unchanged_chart_weights_keep_the_original_exact_search_result(monkeypatch, exhausted):
    from torch_bsf import _robust_box_weights as chart_budgets

    groups = [([Fraction(1)], [1])] * 3
    lower, upper = [Fraction(0)] * 3, [Fraction(1, 2)] * 3
    weights = (Fraction(1, 3),) * 3
    monkeypatch.setattr(chart_budgets, "_chart_marginal_windows", lambda *args: ([0] * 3, [3] * 3))
    monkeypatch.setattr(chart_budgets, "_chart_threshold_probe_work", lambda *args: None if exhausted else 10**6)
    solve = chart_budgets._minimum_chart_window_with_all_active_charts
    solvers = sampling._minimum_risk_counts, sampling._minimum_fixed_weight_counts

    def run():
        return solve(groups, lower, upper, weights, 0, Fraction(1, 2), 3, *solvers, None, iter([(weights, False)]))

    if not exhausted:
        assert run() == [1, 1, 1]
        return

    def deny(*args, **kwargs):
        raise chart_budgets._ChartThresholdWorkExhausted(chart_budgets._WORK_ERROR)

    monkeypatch.setattr(chart_budgets, "_minimum_chart_threshold_increments", deny)
    with pytest.raises(ValueError, match="exceeds its work limit"):
        run()


def test_exhausted_intersection_retries_the_original_chart_windows(monkeypatch):
    from torch_bsf import _robust_box_weights as chart_budgets

    monkeypatch.setattr(chart_budgets, "_BOX_WEIGHT_WORK_LIMIT", 21_000)
    groups = [([Fraction(cost)], [floor]) for cost, floor in ((543, 143), (506, 763), (1150, 552))]
    lower, upper = [Fraction(0)] * 3, [Fraction(3, 5)] * 3
    target, allowance = Fraction(1, 2), 5259
    initial = [Fraction(7, 20), Fraction(7, 20), Fraction(3, 10)]
    focus = (Fraction(1, 4), Fraction(3, 16), Fraction(9, 16))
    fixed = sampling._minimum_fixed_weight_counts
    trial = chart_budgets._fixed_chart_candidate(groups, lower, upper, target, allowance, fixed, weights=initial)
    assert trial is not None
    rows, scores, _ = trial
    risk = chart_budgets._box_upper_risk(scores, lower, upper, Fraction(1))
    result = chart_budgets._minimum_chart_window_from_profile(
        groups,
        lower,
        upper,
        initial,
        scores,
        risk,
        sum(rows),
        target,
        allowance,
        sampling._minimum_risk_counts,
        fixed,
        refinement=iter([(focus, False)]),
    )
    assert result == [943, 249, 1748]


@pytest.mark.parametrize("original_exhausted", [False, True])
def test_unchanged_chart_window_does_not_repeat_exhausted_exact_work(original_exhausted):
    from torch_bsf import _robust_box_weights as chart_budgets

    failure = chart_budgets._ChartThresholdWorkExhausted(chart_budgets._WORK_ERROR)
    calls = []

    def solve(*args):
        calls.append(args)
        raise failure

    window = [0] * 3, [3] * 3, 2
    with pytest.raises(chart_budgets._ChartThresholdWorkExhausted):
        chart_budgets._finish_chart_window_search(solve, window, original_exhausted, window)
    assert calls == ([] if original_exhausted else [window])


def test_chart_threshold_probe_charges_the_bulk_allocator_above_the_build_threshold():
    from torch_bsf import _robust_box_weights as chart_budgets

    def unexpected(*args):
        raise AssertionError("Bulk gain bisection needs more than the optional probe allowance.")

    groups = [([Fraction(1)] * 100, [10**9] * 100)] * 3
    width = 3701
    lower = [Fraction(0)] * 3
    caps = [Fraction(1, 2)] * 3
    estimate = chart_budgets._chart_threshold_probe_work
    assert estimate(groups, unexpected, [0] * 3, [width] * 3, lower, caps, Fraction(1), Fraction(1), width) is None


def test_resumed_chart_bounds_can_certify_even_if_the_candidate_risk_increases(monkeypatch):
    from torch_bsf import _robust_box_weights as chart_budgets

    monkeypatch.setattr(chart_budgets, "_BOX_WEIGHT_WORK_LIMIT", 1200)
    groups = [([Fraction(c)], [floor]) for c, floor in ((73, 26), (19, 53), (46, 6))]
    lower, upper = [Fraction(0)] * 3, [Fraction(3, 5)] * 3
    weights = [Fraction(1, 3)] * 3
    focus = (Fraction(3, 5), Fraction(1, 5), Fraction(1, 5))
    target, allowance = Fraction(1, 2), 500
    fixed = sampling._minimum_fixed_weight_counts
    original = chart_budgets._fixed_chart_candidate(groups, lower, upper, target, allowance, fixed, weights=weights)
    refined = chart_budgets._fixed_chart_candidate(groups, lower, upper, target, allowance, fixed, weights=list(focus))
    assert original is not None and refined is not None
    rows, scores, _ = original
    risk = chart_budgets._box_upper_risk(scores, lower, upper, Fraction(1))
    assert chart_budgets._box_upper_risk(refined[1], lower, upper, Fraction(1)) > risk
    result = chart_budgets._minimum_chart_window_from_profile(
        groups,
        lower,
        upper,
        weights,
        scores,
        risk,
        sum(rows),
        target,
        allowance,
        sampling._minimum_risk_counts,
        fixed,
        refinement=iter([(focus, False)]),
    )
    assert result == [120, 0, 86]


def test_symmetric_uniform_witness_avoids_residue_search_for_multi_face_blocks(monkeypatch):
    from torch_bsf import _robust_box_weights

    def unexpected(*args):
        raise AssertionError("The exact fixed-weight optimum already certifies the box target.")

    monkeypatch.setattr(_robust_box_weights, "_minimum_feasible_chart_split", unexpected)
    n = 1000
    common = ((0, Fraction(4)), (1, Fraction(4)))
    private = [((i, Fraction(1)), (i + 1, Fraction(1))) for i in range(2, 10, 2)]
    floors = [1] * 10
    solve = _robust_box_weights._minimum_symmetric_shared_chart_counts
    args = (common, private), floors, Fraction(1, 8), Fraction(1, 2), Fraction(4, n)
    solvers = sampling._minimum_risk_counts, sampling._minimum_target_risk_budget
    assert solve(*args, 16 * n - 10, *solvers) == [4 * n, 4 * n] + [n] * 8
    assert solve(*args, 16 * n - 11, *solvers) is None


def test_symmetric_multi_face_box_searches_residues_when_the_uniform_witness_fails():
    common = ((0, Fraction(1)), (1, Fraction(1)))
    profiles: list[tuple[tuple[int, Fraction], ...]] = [
        (*common, (i, Fraction(1)), (i + 1, Fraction(1))) for i in range(2, 8, 2)
    ]
    floors = [1] * 8
    lower, upper = [Fraction(0)] * 3, [Fraction(1, 2)] * 3
    solve = sampling._try_symmetric_shared_box_counts
    args = profiles, floors, lower, upper, Fraction(5, 2)
    assert solve(*args, 4) == (True, None)
    assert solve(*args, 5) == (True, [2, 2, 2, 1, 2, 1, 2, 1])
    assert solve(*args[:-1], Fraction(1, 10**300), 1) == (True, None)


def test_concentrated_shared_chart_box_uses_a_sparse_certificate(monkeypatch):
    def forbidden(*args):
        raise AssertionError("The separating profile certifies the exact robust optimum.")

    monkeypatch.setattr(sampling, "_minimum_symmetric_shared_chart_counts", forbidden)
    size, count = 1500, 10**100
    cost = Fraction(100 * count**2)
    profiles: list[tuple[tuple[int, Fraction], ...]] = [((0, cost), (1, cost), (i + 2, Fraction(1))) for i in range(size)]
    args = profiles, [1] * (size + 2), [Fraction(0)] * size, [Fraction(1, 2)] * size, Fraction(200 * count + 1)
    solve = sampling._minimum_overlapping_box_chart_counts
    assert solve(*args, 2 * count - 2, unrestricted=False) == [count, count] + [1] * size
    assert solve(*args, 2 * count - 3, unrestricted=False) is None


def test_concentrated_box_can_certify_with_two_sparse_cuts(monkeypatch):
    def forbidden(*args):
        raise AssertionError("The second sparse cut certifies the robust minimum.")

    monkeypatch.setattr(sampling, "_minimum_symmetric_shared_chart_counts", forbidden)
    size, count = 5000, 10**12
    cost = Fraction(count**2, 2)
    profiles: list[tuple[tuple[int, Fraction], ...]] = [((0, cost), (1, cost), (i + 2, Fraction(3))) for i in range(size)]
    args = profiles, [1] * (size + 2), [Fraction(0)] * size, [Fraction(1, 2)] * size
    target = cost / count + cost / (count + 1) + 3
    original = sampling._minimum_unrestricted_box_counts
    rounds = []

    def track(cuts, *args, **kwargs):
        rounds.append(len(cuts))
        return original(cuts, *args, **kwargs)

    monkeypatch.setattr(sampling, "_minimum_unrestricted_box_counts", track)
    answer = sampling._minimum_overlapping_box_chart_counts(*args, target, 2 * count - 1, unrestricted=False)
    assert answer is not None and len(rounds) == 2
    assert sorted(answer[:2]) == [count, count + 1] and answer[2:] == [1] * size


@pytest.mark.parametrize(
    "message",
    [
        "The bounded robust target search exceeds its work limit.",
        "invalid sparse allocation state",
        None,
    ],
)
def test_concentrated_box_fallback_preserves_the_symmetric_inverse(monkeypatch, message):
    original = sampling._minimum_separated_box_counts

    def sparse(*args, **kwargs):
        if message is not None:
            raise ValueError(message)
        return original(*args, **kwargs)

    monkeypatch.setattr(sampling, "_minimum_separated_box_counts", sparse)
    common = ((0, Fraction(1)), (1, Fraction(1)))
    profiles: list[tuple[tuple[int, Fraction], ...]] = [(*common, (i + 2, Fraction(4))) for i in range(6)]
    args = profiles, [1] * 8, [Fraction(0)] * 6, [Fraction(1, 2)] * 6, Fraction(3)
    solve = sampling._try_symmetric_shared_box_counts
    if message == "invalid sparse allocation state":
        with pytest.raises(ValueError, match=message):
            solve(*args, 12)
    else:
        assert solve(*args, 12) == (True, [2, 2] + [2] * 6)


def test_concentrated_box_keeps_its_original_work_error_if_both_paths_exhaust(monkeypatch):
    from torch_bsf import _robust_box_weights

    error = ValueError("The bounded robust target search exceeds its work limit.")

    def sparse(*args):
        raise error

    monkeypatch.setattr(sampling, "_minimum_separated_box_counts", sparse)
    monkeypatch.setattr(_robust_box_weights, "_BOX_WEIGHT_WORK_LIMIT", 0)
    common = ((0, Fraction(1)), (1, Fraction(1)))
    profiles: list[tuple[tuple[int, Fraction], ...]] = [(*common, (i + 2, Fraction(4))) for i in range(6)]
    args = profiles, [1] * 8, [Fraction(0)] * 6, [Fraction(1, 2)] * 6, Fraction(3)
    with pytest.raises(ValueError) as exc:
        sampling._try_symmetric_shared_box_counts(*args, 12)
    assert exc.value is error


def test_wide_multi_face_boxes_skip_the_dense_symmetric_inverse(monkeypatch):
    def forbidden(*args):
        raise AssertionError("The sparse overlap path avoids preparing a dense profile.")

    monkeypatch.setattr(sampling, "_symmetric_shared_chart_support", forbidden)
    size = 22_000
    common = ((0, Fraction(1)), (1, Fraction(1)))
    profiles: list[tuple[tuple[int, Fraction], ...]] = [(*common, (i + 2, Fraction(2))) for i in range(size)]
    args = profiles, [1] * (size + 2), [Fraction(0)] * size, [Fraction(2, size)] * size
    assert sampling._try_symmetric_shared_box_counts(*args, Fraction(1, 2), size) == (False, None)


def test_symmetric_probe_propagates_allocation_errors(monkeypatch):
    def fail(*args):
        raise ValueError("unexpected allocation error")

    monkeypatch.setattr(sampling, "_minimum_symmetric_shared_chart_counts", fail)
    profiles: list[tuple[tuple[int, Fraction], ...]] = [((0, Fraction(1)), (i + 1, Fraction(1))) for i in range(3)]
    args = profiles, [1] * 4, [Fraction(0)] * 3, [Fraction(1, 2)] * 3
    with pytest.raises(ValueError, match="unexpected allocation error"):
        sampling._try_symmetric_shared_box_counts(*args, Fraction(1), 10)


def test_symmetric_shared_chart_box_rejects_a_tiny_target_with_one_extra_row():
    domain = SimploidalSet()
    charts = [domain.add_simplex(1) for _ in range(64)]
    shared = charts[0].face(0, 0)
    for chart in charts[1:]:
        domain.identify(shared, chart.face(0, 0))
    space = BezierSpace.on_set(domain, degree=1)
    bounds = dict.fromkeys(charts, (0, Fraction(1, 32)))
    with pytest.raises(ValueError, match="within max_additional_rows"):
        sampling.minimum_box_robust_skeleton_risk_counts(space, Fraction(1, 10**300), bounds, max_additional_rows=1)


def test_fixed_profile_inverse_observes_the_total_row_cap(monkeypatch):
    original = sampling._minimum_risk_counts
    cap = 8

    def at_cap(total, floors, costs):
        assert total <= cap
        return original(total, floors, costs)

    monkeypatch.setattr(sampling, "_minimum_risk_counts", at_cap)
    solve = sampling._minimum_target_risk_budget
    costs, floors = [Fraction(1), Fraction(4)], [1, 3]
    assert solve(costs, floors, Fraction(11, 10), total_cap=2) == 3
    assert solve(costs, floors, Fraction(11, 10), total_cap=cap) == cap + 1
    assert solve(costs, floors, Fraction(17, 15), total_cap=cap) == cap


def test_sparse_separation_can_finish_after_exhausted_shared_block_work(monkeypatch):
    from torch_bsf import _robust_box_weights

    monkeypatch.setattr(_robust_box_weights, "_BOX_WEIGHT_WORK_LIMIT", 0)
    size = 12
    common = ((0, Fraction(1)), (1, Fraction(1)))
    profiles: list[tuple[tuple[int, Fraction], ...]] = [
        (*common, (i, Fraction(1)), (i + 1, Fraction(1))) for i in range(2, 2 + 2 * size, 2)
    ]
    floors = [1] * (2 + 2 * size)
    lower = [Fraction(0)] * size
    upper = [Fraction(1, 8)] * size
    answer = sampling._minimum_overlapping_box_chart_counts(
        profiles, floors, lower, upper, Fraction(7, 2), 1, unrestricted=False
    )
    assert answer is not None and sum(answer) == sum(floors) + 1
    assert sorted(answer[:2]) == [1, 2] and answer[2:] == floors[2:]


def test_coefficient_dominance_reduces_overlapping_chart_box_to_fixed_weights(monkeypatch):
    def unexpected_separation(*args, **kwargs):
        raise AssertionError("Dominance gives a single worst-case weight profile.")

    monkeypatch.setattr(sampling, "_minimum_separated_box_counts", unexpected_separation)
    profiles = [tuple(enumerate(map(Fraction, row))) for row in ((8, 5), (4, 7), (4, 5), (4, 4))]
    lower = [Fraction(0), Fraction(0), Fraction(1, 8), Fraction(0)]
    upper = [Fraction(3, 8), Fraction(1, 4), Fraction(1, 2), Fraction(1, 2)]
    assert sampling._dominance_restricted_chart_upper(profiles, lower, upper, work_limit=0) == tuple(upper)
    assert sampling._dominance_restricted_chart_upper(profiles, lower, upper, work_limit=24) == (
        Fraction(3, 8),
        Fraction(1, 4),
        Fraction(3, 8),
        Fraction(0),
    )
    mixed_grid = [Fraction(3, 8), Fraction(1, 3), Fraction(1, 2), Fraction(1, 2)]
    assert sampling._dominance_restricted_chart_upper(profiles, lower, mixed_grid, work_limit=24) == (
        Fraction(3, 8),
        Fraction(1, 3),
        Fraction(7, 24),
        Fraction(0),
    )
    grouped = sampling._group_overlapping_chart_box(profiles, lower, upper)
    assert sampling._restrict_overlapping_chart_box(*grouped) == (
        profiles[:3],
        [Fraction(3, 8), Fraction(1, 4), Fraction(3, 8)],
        [Fraction(3, 8), Fraction(1, 4), Fraction(3, 8)],
    )
    n = 10**25
    args = profiles, [1, 1], lower, upper, Fraction(11, n)
    assert sampling._minimum_overlapping_box_chart_counts(*args, 2 * n - 2, unrestricted=False) == [n, n]
    assert sampling._minimum_overlapping_box_chart_counts(*args, 2 * n - 3, unrestricted=False) is None


def test_chart_dominance_keeps_probability_at_mandatory_floors():
    profiles = [((0, Fraction(2)),), (), ((0, Fraction(1)),)]
    lower = [Fraction(0), Fraction(1, 8), Fraction(1, 8)]
    upper = [Fraction(1), Fraction(1, 4), Fraction(1, 2)]
    assert sampling._dominance_restricted_chart_upper(profiles, lower, upper) == (
        Fraction(3, 4),
        Fraction(1, 8),
        Fraction(1, 8),
    )
    fixed = [Fraction(1, 2), Fraction(1, 4), Fraction(1, 4)]
    assert sampling._dominance_restricted_chart_upper(profiles, fixed, upper) == tuple(upper)
    lower_one = [Fraction(1, 2), Fraction(1, 4), Fraction(0)]
    upper_one = [Fraction(1, 2), Fraction(1, 4), Fraction(1, 2)]
    assert sampling._dominance_restricted_chart_upper(profiles, lower_one, upper_one) == tuple(upper_one)
    assert sampling._dominance_restricted_chart_upper(profiles, lower, upper, work_limit=2) == (
        Fraction(3, 4),
        Fraction(1, 8),
        Fraction(1, 2),
    )


def test_chart_dominance_tries_the_highest_priorities_before_the_work_cutoff():
    rows: list[tuple[int | Fraction, ...]] = [
        *((Fraction(i, 204), Fraction(51 - i, 204), 0, 0, 0) for i in range(1, 51)),
        (Fraction(1, 4), Fraction(1, 4), 1, 0, 0),
        (Fraction(1, 4), Fraction(1, 4), 0, 3, 0),
        (Fraction(1, 4), Fraction(1, 4), 0, 0, 5),
    ]
    profiles = [tuple((i, Fraction(cost)) for i, cost in enumerate(row) if cost) for row in rows]
    lower, upper = [Fraction(0)] * len(rows), [Fraction(1)] * len(rows)
    assert sampling._dominance_restricted_chart_upper(profiles, lower, upper) == (Fraction(0),) * 50 + (Fraction(1),) * 3


def test_two_face_prefix_scales_variable_capacities_on_one_grid(monkeypatch):
    def unexpected(*args):
        raise AssertionError("The probability grid gives integer prefix updates.")

    monkeypatch.setattr(sampling, "_indexed_dominance_upper", unexpected)
    size = 3200
    rows = [(Fraction(9), Fraction(5)), (Fraction(8), Fraction(7)), (Fraction(6), Fraction(8))]
    rows.extend((Fraction(i, size + 1), Fraction(1)) for i in range(1, size + 1))
    profiles = [tuple(enumerate(row)) for row in rows]
    lower = [Fraction(0)] * len(rows)
    upper = [Fraction(1, 4), Fraction(1, 6), Fraction(2, 3)]
    upper.extend(Fraction(1, k) for k in (4, 6) * (size // 2))
    caps = sampling._dominance_restricted_chart_upper(profiles, lower, upper)
    assert caps == tuple(upper[:3]) + (Fraction(0),) * size


@pytest.mark.parametrize("divisors", [(2**64, 3), (2**40, 3**26)])
def test_two_face_prefix_retains_fractional_updates_for_a_large_grid(divisors):
    capacities = [Fraction(1, d) for d in divisors]
    scale, increments = sampling._dominance_capacity_units(capacities, range(2))
    assert scale == 1
    assert increments is capacities


def test_large_probability_denominator_respects_the_fractional_prefix_work_limit():
    profiles = [tuple(enumerate(map(Fraction, row))) for row in ((1, 1), (1, 3), (2, 2))]
    lower = [Fraction(0)] * 3
    upper = [Fraction(1, 2), Fraction(1, 2**64), Fraction(1, 4)]
    assert sampling._two_face_dominance_upper(profiles, lower, upper, upper, Fraction(1), range(3), 6) is None


def test_equal_totals_skip_two_face_prefix_before_capacity_scaling(monkeypatch):
    def unexpected(*args):
        raise AssertionError("Equal totals rule out dominance among distinct profiles.")

    monkeypatch.setattr(sampling, "_dominance_capacity_units", unexpected)
    profiles = [tuple(enumerate(map(Fraction, row))) for row in ((2, 3), (3, 2), (1, 4))]
    lower, upper = [Fraction(0)] * 3, [Fraction(3, 4)] * 3
    assert sampling._dominance_restricted_chart_upper(profiles, lower, upper) == tuple(upper)


def test_chart_dominance_preserves_two_face_profiles_with_opposite_orders():
    profiles = [
        ((0, Fraction(3)), (1, Fraction(2))),
        ((0, Fraction(2)), (1, Fraction(4))),
        ((0, Fraction(1)), (1, Fraction(6))),
    ]
    lower, upper = [Fraction(0)] * 3, [Fraction(3, 4)] * 3
    assert sampling._dominance_restricted_chart_upper(profiles, lower, upper) == tuple(upper)


@pytest.mark.parametrize(
    "reduced_error",
    [
        None,
        ValueError("The bounded robust target search exceeds its work limit."),
        sampling._RobustSpecializationUnavailable(),
    ],
)
def test_overlapping_chart_separation_reuses_the_floor_mixture(monkeypatch, reduced_error):
    original = sampling._maximizing_chart_weights
    calls = 0

    def maximize(*args):
        nonlocal calls
        calls += 1
        return original(*args)

    monkeypatch.setattr(sampling, "_maximizing_chart_weights", maximize)
    profiles: list[tuple[tuple[int, Fraction], ...]] = [
        ((0, Fraction(3)), (1, Fraction(2))),
        ((0, Fraction(2)), (1, Fraction(4))),
        ((0, Fraction(1)), (1, Fraction(6))),
    ]
    if reduced_error is not None:
        original_capped = sampling._minimum_capped_overlapping_chart_counts

        def exhaust_reduced(active, *args, **kwargs):
            if len(active) == 3:
                raise reduced_error
            return original_capped(active, *args, **kwargs)

        monkeypatch.setattr(sampling, "_minimum_capped_overlapping_chart_counts", exhaust_reduced)
        profiles.append(((0, Fraction(1)), (1, Fraction(1))))
    lower, upper = [Fraction(0)] * len(profiles), [Fraction(3, 4)] * len(profiles)
    solve = sampling._minimum_overlapping_box_chart_counts
    assert solve(profiles, [1, 1], lower, upper, Fraction(1), 1, unrestricted=False) is None
    assert calls == 1


def test_overlapping_chart_floor_probe_scores_each_distinct_profile_once(monkeypatch):
    original = sampling._maximizing_chart_weights
    sizes = []

    def maximize(scores, *args):
        sizes.append(len(scores))
        return original(scores, *args)

    monkeypatch.setattr(sampling, "_maximizing_chart_weights", maximize)
    first: tuple[tuple[int, Fraction], ...] = ((0, Fraction(2)), (1, Fraction(2)))
    second: tuple[tuple[int, Fraction], ...] = ((0, Fraction(1)), (1, Fraction(3)))
    profiles: list[tuple[tuple[int, Fraction], ...]] = [first] * 10 + [second] * 10
    lower, upper = [Fraction(0)] * 20, [Fraction(1, 16)] * 20
    solve = sampling._minimum_overlapping_box_chart_counts
    assert solve(profiles, [1, 1], lower, upper, Fraction(4), 2, unrestricted=False) == [1, 1]
    assert sizes == [2]


def test_chart_dominance_skips_ranking_when_all_charts_have_a_private_face(monkeypatch):
    def unexpected(*args):
        raise AssertionError("A private face rules out dominance.")

    monkeypatch.setattr(sampling, "_dominance_restricted_chart_upper", unexpected)
    profiles: list[tuple[tuple[int, Fraction], ...]] = [
        ((0, Fraction(i)), (1, Fraction(1)), (i + 1, Fraction(1))) for i in range(1, 8)
    ]
    lower, upper = [Fraction(0)] * 7, [Fraction(1, 2)] * 7
    solve = sampling._minimum_overlapping_box_chart_counts
    assert solve(profiles, [1] * 9, lower, upper, Fraction(1), 1, unrestricted=False) is None


def test_grouping_into_an_unrestricted_box_keeps_its_direct_certificate(monkeypatch):
    def unexpected(*args):
        raise AssertionError("The greatest profile already gives the exact budget.")

    monkeypatch.setattr(sampling, "_probe_capped_box_floors", unexpected)
    greatest = ((0, Fraction(2)), (1, Fraction(2)))
    weaker = ((0, Fraction(1)), (1, Fraction(2)))
    profiles: list[tuple[tuple[int, Fraction], ...]] = [greatest, weaker, greatest]
    lower = [Fraction(0)] * 3
    upper = [Fraction(1, 2), Fraction(1), Fraction(1, 2)]
    solve = sampling._minimum_overlapping_box_chart_counts
    assert solve(profiles, [1, 1], lower, upper, Fraction(1), 6, unrestricted=False) == [4, 4]


def test_dominance_can_expose_an_unrestricted_box_with_two_binding_charts(monkeypatch):
    def unexpected(*args, **kwargs):
        raise AssertionError("The unrestricted robust certificate gives the exact budget.")

    monkeypatch.setattr(sampling, "_minimum_two_grouped_chart_counts", unexpected)
    profiles = [tuple(enumerate(map(Fraction, row))) for row in ((3, 2), (2, 3), (1, 1))]
    lower = [Fraction(0)] * 3
    upper = [Fraction(1), Fraction(1), Fraction(3, 4)]
    solve = sampling._minimum_overlapping_box_chart_counts
    assert solve(profiles, [1, 1], lower, upper, Fraction(5, 2), 2, unrestricted=False) == [2, 2]


def test_dominance_exhaustion_keeps_the_duplicate_grouped_box_as_a_fallback():
    dimension = 2000
    coefficients = (4, 6, 8), (3, 2, 2), (7, 3, 6)
    first, dominated, second = (tuple((i, Fraction(row[i % 3])) for i in range(dimension)) for row in coefficients)
    profiles = [first, second, *([dominated] * 600)]
    lower = [Fraction(0)] * len(profiles)
    upper = [Fraction(5, 8), Fraction(1), *([Fraction(7, 4800)] * 600)]
    target = Fraction(14, 5) * Fraction(dimension, 3 * 10**8)
    allowance = 6 * dimension * 10**8
    solve = sampling._minimum_overlapping_box_chart_counts
    assert solve(profiles, [1] * dimension, lower, upper, target, allowance, unrestricted=False) is None


@pytest.mark.parametrize("unexpected_error", [False, True])
def test_dominance_reduces_the_first_capped_search(monkeypatch, unexpected_error):
    original = sampling._minimum_capped_overlapping_chart_counts
    sizes = []

    def capped(profiles, *args, **kwargs):
        sizes.append(len(profiles))
        if unexpected_error:
            raise ValueError("invalid bounds")
        return original(profiles, *args, **kwargs)

    monkeypatch.setattr(sampling, "_minimum_capped_overlapping_chart_counts", capped)
    profiles = [tuple(enumerate(map(Fraction, row))) for row in ((8, 5), (4, 7), (3, 8), (4, 4))]
    lower, upper = [Fraction(0)] * 4, [Fraction(3, 4)] * 4
    solve = sampling._minimum_overlapping_box_chart_counts
    if unexpected_error:
        with pytest.raises(ValueError, match="invalid bounds"):
            solve(profiles, [1, 1], lower, upper, Fraction(1), 1, unrestricted=False)
    else:
        assert solve(profiles, [1, 1], lower, upper, Fraction(1), 1, unrestricted=False) is None
    assert sizes == [3]


def test_overlapping_chart_floor_probe_respects_the_sparse_work_limit(monkeypatch):
    def unexpected(*args):
        raise AssertionError("The sparse work limit is checked before sorting chart scores.")

    monkeypatch.setattr(sampling, "_maximizing_chart_weights", unexpected)
    monkeypatch.setattr(sampling, "_BOUNDED_PROFILE_WORK_LIMIT", 8)
    profiles: list[tuple[tuple[int, Fraction], ...]] = [
        ((0, Fraction(3)), (1, Fraction(2))),
        ((0, Fraction(2)), (1, Fraction(4))),
        ((0, Fraction(1)), (1, Fraction(6))),
    ]
    lower, upper = [Fraction(0)] * 3, [Fraction(3, 4), Fraction(1, 2), Fraction(3, 4)]
    solve = sampling._minimum_overlapping_box_chart_counts
    with pytest.raises(ValueError, match="bounded robust target search exceeds its work limit"):
        solve(profiles, [1, 1], lower, upper, Fraction(1), 1, unrestricted=False)


def test_chart_dominance_preserves_distinct_profiles_with_equal_coefficient_totals():
    profiles = [((0, Fraction(2)),), ((0, Fraction(1)), (1, Fraction(1))), ((1, Fraction(2)),)]
    lower = [Fraction(0), Fraction(1, 4), Fraction(0)]
    upper = [Fraction(3, 4), Fraction(1, 2), Fraction(3, 4)]
    assert sampling._dominance_restricted_chart_upper(profiles, lower, upper) == tuple(upper)
    solve = sampling._minimum_overlapping_box_chart_counts
    assert solve(profiles, [1, 2], lower, upper, Fraction(15, 8), 0, unrestricted=False) == [1, 2]
    assert solve(profiles, [1, 2], lower, upper, Fraction(15, 8), 5, unrestricted=False) == [1, 2]
    assert solve(profiles, [1, 2], lower, upper, Fraction(14, 8), 0, unrestricted=False) is None


def test_two_proportional_chart_families_reduce_to_four_exact_profiles():
    rows = ((1, 0), (3, 0), (0, 1), (0, 3))
    profiles = [tuple((i, Fraction(cost)) for i, cost in enumerate(row) if cost) for row in rows]
    lower = [Fraction(0)] * 4
    upper = [Fraction(1), Fraction(1, 4)] * 2
    assert sampling._two_chart_family_frontier(profiles, lower, upper) == (
        ((1, Fraction(3, 2)),),
        ((0, Fraction(3, 4)), (1, Fraction(5, 4))),
        ((0, Fraction(5, 4)), (1, Fraction(3, 4))),
        ((0, Fraction(3, 2)),),
    )
    n = 10**24
    args = profiles, [1, 1], lower, upper, Fraction(2, n)
    assert sampling._minimum_overlapping_box_chart_counts(*args, 2 * n - 2, unrestricted=False) == [n, n]
    assert sampling._minimum_overlapping_box_chart_counts(*args, 2 * n - 3, unrestricted=False) is None


def test_proportional_chart_frontier_keeps_zero_chart_mass_and_capacity_endpoints():
    profiles = [((0, Fraction(2)),), ((1, Fraction(1)),), ()]
    lower = [Fraction(0)] * 3
    upper = [Fraction(1, 2), Fraction(3, 4), Fraction(1, 2)]
    assert sampling._two_chart_family_frontier(profiles, lower, upper) == (
        ((0, Fraction(1, 2)), (1, Fraction(3, 4))),
        ((0, Fraction(1)), (1, Fraction(1, 2))),
    )
    upper = [Fraction(1, 4), Fraction(1, 4), Fraction(3, 4)]
    assert sampling._two_chart_family_frontier(profiles, lower, upper) == (((0, Fraction(1, 2)), (1, Fraction(1, 4))),)
    assert sampling._two_chart_family_frontier(profiles[::2], lower[::2], [Fraction(1)] * 2) is None


def test_proportional_chart_frontier_keeps_fixed_zero_mass_separate_in_both_orders():
    first, second = (3, 18, 4, 1), (1, 4, 18, 3)
    rows: list[tuple[tuple[int, Fraction], ...]] = [
        tuple((i, Fraction(scale * cost)) for i, cost in enumerate(direction))
        for direction in (first, second)
        for scale in (25, 22)
    ]
    rows.extend(tuple((i, Fraction(scale * cost)) for i, cost in enumerate(first)) for scale in range(26, 56))
    rows.append(())
    fixed = [Fraction(1, 2**300)] * 30 + [Fraction(1, 3**190)]
    lower = [Fraction(0)] * 4 + fixed
    upper = [Fraction(7, 10), Fraction(1, 2)] * 2 + fixed
    frontier = sampling._two_chart_family_frontier(rows, lower, upper)
    other = sampling._two_chart_family_frontier(rows[::-1], lower[::-1], upper[::-1])
    assert frontier is not None and other is not None
    assert set(frontier) == set(other)


def test_proportional_chart_frontier_can_leave_the_second_profile_violated():
    profiles = (((0, Fraction(3)),), ((1, Fraction(2)),))
    assert sampling._try_chart_family_certificate(profiles, [1, 1], Fraction(1), 3) == (False, None, False)


def test_proportional_chart_families_on_a_glued_edge_and_tetrahedron_space(monkeypatch):
    domain = SimploidalSet()
    vertices = [domain.add_vertex() for _ in range(4)]
    charts = []
    for endpoints in (vertices[:2], vertices[2:]):
        for multiplicity in (1, 2):
            chart = domain.add_simplex(2 * multiplicity - 1)
            for i, corner in enumerate(chart.vertices()):
                domain.identify(endpoints[i // multiplicity], corner)
            charts.append(chart)
    space = BezierSpace.on_set(domain, degree=1)
    ids = [space.cell_id(chart) for chart in charts]
    strong, weak, *_ = sampling._box_chart_risk_rows(space, sampling._skeleton_stages(space), ids)
    n = 1000
    target = (Fraction(next(iter(strong.values()))) + Fraction(next(iter(weak.values())))) / n
    bounds = {chart: (0, Fraction(1, 4) if i % 2 == 0 else 1) for i, chart in enumerate(charts)}

    def unexpected_separation(*args, **kwargs):
        raise AssertionError("The mean of the two worst profiles certifies the optimum.")

    monkeypatch.setattr(sampling, "_minimum_separated_box_counts", unexpected_separation)
    solve = sampling.minimum_box_robust_skeleton_risk_counts
    assert solve(space, target, bounds, max_additional_rows=4 * n - 4) == {space.cell_id(vertex): n for vertex in vertices}
    with pytest.raises(ValueError, match="within max_additional_rows"):
        solve(space, target, bounds, max_additional_rows=4 * n - 5)


def test_proportional_chart_frontier_checks_the_expanded_work_before_combining_profiles(monkeypatch):
    def unexpected(*args):
        raise AssertionError("The expanded frontier exceeds the work allowance.")

    monkeypatch.setattr(sampling, "_combine_chart_profiles", unexpected)
    size = 400
    profiles: list[tuple[tuple[int, Fraction], ...]] = [((0, Fraction(i)),) for i in range(1, size + 1)]
    profiles.append(tuple((i, Fraction(1)) for i in range(1, 201)))
    lower = [Fraction(0)] * len(profiles)
    upper = [Fraction(1, size)] * size + [Fraction(1)]
    assert sampling._two_chart_family_frontier(profiles, lower, upper) is None


def test_proportional_chart_certificate_leaves_its_work_limit_to_separation(monkeypatch):
    def exhaust(profiles, floors, target, allowance, *, charge):
        charge(sampling._BOUNDED_PROFILE_WORK_LIMIT + 1)
        raise AssertionError("The optional certificate exceeded its work allowance.")

    monkeypatch.setattr(sampling, "_minimum_box_profile_counts", exhaust)
    profiles = (((0, Fraction(2)),), ((1, Fraction(2)),))
    assert sampling._try_chart_family_certificate(profiles, [1, 1], Fraction(1), 4) == (False, None, False)


def test_proportional_chart_frontier_skips_incommensurate_mass_prefixes(monkeypatch):
    def unexpected(*args):
        raise AssertionError("The mass and moment prefixes would have a large denominator.")

    monkeypatch.setattr(sampling, "_chart_family_moment", unexpected)
    profiles: list[tuple[tuple[int, Fraction], ...]] = [((0, Fraction(i)),) for i in range(1, 41)]
    profiles.append(((1, Fraction(1)),))
    lower = [Fraction(0)] * len(profiles)
    denominators = [11**51, 13**50, 17**48]
    upper = [Fraction(1, denominators[i % 3]) for i in range(40)] + [Fraction(1)]
    assert sampling._two_chart_family_frontier(profiles, lower, upper) is None


def test_proportional_chart_frontier_skips_incommensurate_scale_prefixes(monkeypatch):
    def unexpected(*args):
        raise AssertionError("The normalized moments would have a large denominator.")

    monkeypatch.setattr(sampling, "_chart_family_moment", unexpected)
    scales = [Fraction(1), 1 + Fraction(1, 11**130), 1 + Fraction(1, 13**130)]
    profiles = [((int(i == 0), scale),) for i, scale in enumerate(scales)] + [((0, Fraction(1)),)] * 32
    assert sampling._two_chart_family_frontier(profiles, [Fraction(0)] * 35, [Fraction(3, 4)] * 35) is None


def test_proportional_chart_frontier_preserves_a_large_common_cost_scale():
    scale = 2**257
    rows = [
        tuple((i, Fraction(scale * factor * cost)) for i, cost in enumerate(direction))
        for direction in ((3, 18, 4, 1), (1, 4, 18, 3))
        for factor in (25, 22)
    ]
    lower = [Fraction(0)] * 4
    upper = [Fraction(7, 10), Fraction(1, 2)] * 2
    frontier = sampling._two_chart_family_frontier(rows, lower, upper)
    assert frontier is not None
    normalized = [tuple((i, cost / scale) for i, cost in row) for row in rows]
    assert frontier == tuple(
        tuple((i, cost * scale) for i, cost in row)
        for row in (sampling._two_chart_family_frontier(normalized, lower, upper) or ())
    )


def test_proportional_chart_frontier_keeps_mass_and_scale_denominators_separate():
    rows: list[tuple[tuple[int, Fraction], ...]] = [
        tuple((i, Fraction(factor * cost)) for i, cost in enumerate(direction))
        for direction in ((3, 18, 4, 1), (1, 4, 18, 3))
        for factor in (25, 22 - Fraction(1, 13**130))
    ]
    lower = [Fraction(0)] * 4
    cap = Fraction(7, 10) - Fraction(1, 11**130)
    upper = [cap, Fraction(1, 2)] * 2
    frontier = sampling._two_chart_family_frontier(rows, lower, upper)
    reversed_frontier = sampling._two_chart_family_frontier(rows[::-1], lower, upper[::-1])
    assert frontier is not None and reversed_frontier is not None
    assert set(frontier) == set(reversed_frontier)


def test_proportional_chart_certificate_pools_zero_floors_in_either_order():
    first_denominator, zero_denominator, second_denominator = 3**190, 5**135, 2**290
    first_floor = Fraction(first_denominator - 2, 32 * first_denominator)
    second_floor = Fraction(1, second_denominator)
    first, second = (3, 18, 4, 1), (1, 4, 18, 3)
    rows: list[tuple[tuple[int, Fraction], ...]] = [
        tuple((i, cost * Fraction(scale)) for i, cost in enumerate(direction))
        for direction, scale in (
            (first, 25),
            (second, 25),
            (first, 22),
            (second, 22),
            (first, 1),
            (second, first_floor / second_floor),
        )
    ]
    rows.extend([()] * 28)
    lower = (
        [Fraction(0)] * 4
        + [
            first_floor,
            second_floor,
            Fraction(1, 16 * zero_denominator),
            Fraction(1, 16 * first_denominator),
        ]
        + [Fraction(0)] * 26
    )
    upper = [Fraction(7, 10)] * 2 + [Fraction(1, 2)] * 2 + lower[4:]
    x, y = 22_717_595_574_442, 53_277_484_153_830
    expected = [x, y, y, x]
    target = (2 * first_floor + 25 * (1 - sum(lower))) * (Fraction(4, x) + Fraction(22, y))
    for profiles, floors, caps in ((rows, lower, upper), (rows[::-1], lower[::-1], upper[::-1])):
        assert (
            sampling._minimum_capped_overlapping_chart_counts(profiles, [1] * 4, floors, caps, target, sum(expected) - 4)
            == expected
        )


def test_proportional_chart_certificate_recovers_after_symmetric_search_exhaustion():
    directions = ((400, 499, 301), (400, 101, 699))
    rows = [
        tuple((i, Fraction(scale * cost)) for i, cost in enumerate(direction))
        for direction, scales in zip(directions, ((100, 99), (99, 98)), strict=True)
        for scale in scales
    ]
    lower = [Fraction(0)] * 4
    upper = [Fraction(1, 2)] * 4
    n = 10**12
    assert sampling._minimum_overlapping_box_chart_counts(
        rows, [1, 1, 1], lower, upper, Fraction(119_400, n), 3 * n - 3, unrestricted=False
    ) == [n, n, n]


@pytest.mark.parametrize("message", ["The bounded robust target search exceeds its work limit.", "Unexpected symmetric error"])
def test_proportional_chart_certificate_preserves_a_symmetric_search_failure(monkeypatch, message):
    failure = ValueError(message)

    def fail(*args, **kwargs):
        raise failure

    monkeypatch.setattr(sampling, "_try_symmetric_shared_box_counts", fail)
    rows: list[tuple[tuple[int, Fraction], ...]] = [((i, Fraction(1)),) for i in range(3)]
    lower = [Fraction(0)] * 3
    upper = [Fraction(1, 2)] * 3
    with pytest.raises(ValueError) as caught:
        sampling._minimum_capped_overlapping_chart_counts(rows, [1, 1, 1], lower, upper, Fraction(1, 2), 10)
    assert caught.value is failure


def test_proportional_chart_frontier_preserves_a_wide_input_denominator():
    rows = [
        tuple((i, multiplier * cost) for i, cost in enumerate(direction))
        for direction, denominator in (((3, 18, 4, 1), 2**300), ((1, 4, 18, 3), 3**190))
        for multiplier in (Fraction(25), Fraction(22) - Fraction(1, denominator))
    ]
    rows.extend(
        tuple((i, Fraction(scale * cost)) for i, cost in enumerate(direction))
        for direction in ((3, 18, 4, 1), (1, 4, 18, 3))
        for scale in range(26, 41)
    )
    fixed = [Fraction(1, 10**30)] * 30
    lower = [Fraction(0)] * 4 + fixed
    upper = [Fraction(7, 10), Fraction(1, 2)] * 2 + fixed
    assert sampling._two_chart_family_frontier(rows, lower, upper) is not None
    n = 10**12
    counts = sampling._minimum_overlapping_box_chart_counts(
        rows, [1] * 4, lower, upper, Fraction(17_950, 1219 * n), 160 * n, unrestricted=False
    )
    assert counts == [22_717_595_574_442, 53_277_484_153_830, 53_277_484_153_830, 22_717_595_574_442]


def test_proportional_chart_frontier_preserves_incommensurate_large_integer_scales():
    first = 2**300
    second = first - 1
    common = first * second
    scales = (25 * common + first, 25 * common + second, 22 * common)
    rows = [
        tuple((i, Fraction(scale * cost)) for i, cost in enumerate(direction))
        for direction in ((3, 18, 4, 1), (1, 4, 18, 3))
        for scale in scales
    ]
    lower = [Fraction(0)] * 6
    upper = [Fraction(7, 10), Fraction(1, 5), Fraction(1, 2)] * 2
    assert sampling._two_chart_family_frontier(rows, lower, upper) is not None
    n = 10**12
    counts = sampling._minimum_overlapping_box_chart_counts(
        rows, [1] * 4, lower, upper, Fraction(718 * scales[0], 1219 * n), 160 * n, unrestricted=False
    )
    assert counts == [22_717_595_574_442, 53_277_484_153_830, 53_277_484_153_830, 22_717_595_574_442]


def test_proportional_chart_frontier_combines_fixed_mass_moments():
    rows: list[tuple[tuple[int, Fraction], ...]] = [
        tuple((i, scale * cost) for i, cost in enumerate(direction))
        for direction, epsilon in (((3, 18, 4, 1), Fraction(1, 2**300)), ((1, 4, 18, 3), Fraction(1, 3**200)))
        for scale in (Fraction(25), Fraction(22), 25 + epsilon, 25 - epsilon)
    ]
    lower = [Fraction(0)] * 2 + [Fraction(1, 100)] * 2
    upper = [Fraction(17, 25), Fraction(1, 2), *lower[2:]]
    zeros = [Fraction(0)] * 32
    rows.extend([()] * len(zeros))
    lower = lower * 2 + zeros
    upper = upper * 2 + zeros
    assert sampling._two_chart_family_frontier(rows, lower, upper) is not None
    counts = sampling._minimum_overlapping_box_chart_counts(
        rows, [1] * 4, lower, upper, Fraction(17_950, 1219), 160, unrestricted=False
    )
    assert counts == [23, 53, 53, 23]


def test_proportional_chart_frontier_bounds_growth_in_the_reduced_fixed_moment():
    one = Fraction(1)
    scales = [one + Fraction(1, 11**130), one + Fraction(1, 13**130), *[one] * 31]
    rows = [((0, scale),) for scale in scales] + [((1, one),)]
    fixed = [Fraction(1, 100)] * len(scales)
    lower = [*fixed, Fraction(0)]
    upper = [*fixed, one]
    assert sampling._two_chart_family_frontier(rows, lower, upper) is None


def test_proportional_chart_frontier_measures_prefix_growth_within_each_family():
    rows = [
        tuple((i, scale * cost) for i, cost in enumerate(direction))
        for direction, denominator in (((3, 18, 4, 1), 2**300), ((1, 4, 18, 3), 3**190))
        for scale in (Fraction(25), *(22 - Fraction(i, denominator) for i in range(1, 18)))
    ]
    lower = [Fraction(0)] * len(rows)
    upper = [Fraction(7, 10), *[Fraction(3, 170)] * 17] * 2
    assert sampling._two_chart_family_frontier(rows, lower, upper) is not None
    n = 10**12
    counts = sampling._minimum_overlapping_box_chart_counts(
        rows, [1] * 4, lower, upper, Fraction(17_950, 1219 * n), 160 * n, unrestricted=False
    )
    assert counts == [22_717_595_574_442, 53_277_484_153_830, 53_277_484_153_830, 22_717_595_574_442]


def test_proportional_chart_frontier_uses_reduced_optional_weighted_moments():
    divisors = 2**316, 3**199
    product = divisors[0] * divisors[1]
    scales = (Fraction(25), *(22 - Fraction(i, divisors[i % 2]) for i in range(1, 35)))
    rows = [
        tuple((i, scale * cost) for i, cost in enumerate(direction))
        for direction in ((3, 18, 4, 1), (1, 4, 18, 3))
        for scale in scales
    ]
    lower = [Fraction(0)] * len(rows)
    upper = [Fraction(7, 10), *[Fraction(3 * product, 340 * product + 1)] * 34] * 2
    assert sampling._two_chart_family_frontier(rows, lower, upper) is not None

    wide = [((0, Fraction(2)),)] + [((0, Fraction(1)),)] * 32 + [((1, Fraction(1)),)]
    lower = [Fraction(0)] * len(wide)
    upper = [Fraction(1, 2**3000), *[Fraction(1, 3**1893)] * 32, Fraction(1)]
    assert sampling._two_chart_family_frontier(wide, lower, upper) is None


def test_wide_proportional_chart_frontier_is_invariant_to_a_common_risk_scale():
    cap = Fraction(7 * 2**500, 10 * 2**500 - 1)
    scales = (Fraction(25), Fraction(22), *(20 + Fraction(i, 2**20) for i in range(1, 34)))
    rows = [
        tuple((i, scale * cost) for i, cost in enumerate(direction))
        for direction in ((3, 18, 4, 1), (1, 4, 18, 3))
        for scale in scales
    ]
    lower = [Fraction(0)] * len(rows)
    upper = [cap, Fraction(9, 32), *[Fraction(1, 4096)] * 33] * 2
    n = 10**12
    for unit in (Fraction(1), Fraction(1, 2**300)):
        profiles = [tuple((i, unit * cost) for i, cost in row) for row in rows]
        counts = sampling._minimum_overlapping_box_chart_counts(
            profiles, [1] * 4, lower, upper, Fraction(17_950, 1219 * n) * unit, 160 * n, unrestricted=False
        )
        assert counts == [22_717_595_574_442, 53_277_484_153_830, 53_277_484_153_830, 22_717_595_574_442]


@pytest.mark.parametrize("has_fixed_mass", [True, False])
def test_wide_proportional_family_handles_distinct_mass_and_scale_factors(has_fixed_mass):
    cap = Fraction(7, 10) - Fraction(1, 11**130)
    common_caps = [cap, Fraction(9, 32), *[Fraction(1, 4096)] * 33]
    if has_fixed_mass:
        scales = (Fraction(25), Fraction(22), *(20 + Fraction(i, 2**20) for i in range(1, 34)), Fraction(21))
        fixed_mass = Fraction(1, 13**130)
        lower = ([Fraction(0)] * 35 + [fixed_mass]) * 2
        upper = (common_caps + [fixed_mass]) * 2
    else:
        denominator = 13**130
        scales = (
            Fraction(25),
            22 - Fraction(1, denominator),
            Fraction(41, 2),
            *(21 - Fraction(i, denominator) for i in range(1, 33)),
        )
        lower = [Fraction(0)] * 70
        upper = common_caps * 2
    rows = [
        tuple((i, scale * cost) for i, cost in enumerate(direction))
        for direction in ((3, 18, 4, 1), (1, 4, 18, 3))
        for scale in scales
    ]
    n = 10**12
    counts = sampling._minimum_overlapping_box_chart_counts(
        rows, [1] * 4, lower, upper, Fraction(17_950, 1219 * n), 160 * n, unrestricted=False
    )
    assert counts == [22_717_595_574_442, 53_277_484_153_830, 53_277_484_153_830, 22_717_595_574_442]


def test_wide_proportional_family_keeps_capacity_factors_cancelled_in_individual_moments():
    first, second = 2**300, 3**200
    product = first * second
    scales: tuple[int, ...] = (25 * product, 22 * product, 21 * product, 20 * product + 1, 20 * product + 2)
    scales += tuple(19 * product + i for i in range(30))
    rows = [
        tuple((i, scale * Fraction(cost)) for i, cost in enumerate(direction))
        for direction in ((3, 18, 4, 1), (1, 4, 18, 3))
        for scale in scales
    ]
    lower = [Fraction(0)] * len(rows)
    upper = [
        Fraction(7, 10),
        Fraction(9, 32),
        Fraction(1, product),
        Fraction(1, first),
        Fraction(1, second),
        *[Fraction(1, 4096)] * 30,
    ] * 2
    n = 10**12
    counts = sampling._minimum_overlapping_box_chart_counts(
        rows, [1] * 4, lower, upper, Fraction(17_950 * product, 1219 * n), 160 * n, unrestricted=False
    )
    assert counts == [22_717_595_574_442, 53_277_484_153_830, 53_277_484_153_830, 22_717_595_574_442]


def test_chart_family_starting_sum_preserves_neighboring_cancellations():
    first = 2**300
    second = first - 1
    terms = [
        Fraction(1, 48 * first),
        Fraction(first - 1, 48 * first),
        Fraction(1, 64 * second),
        Fraction(second - 1, 64 * second),
        *[Fraction(1, 2**i) for i in range(8, 39)],
    ]
    assert sampling._chart_family_starting_sum(terms, True) == sum(terms)


def test_chart_family_mass_curve_checks_fixed_moments_in_original_units():
    first, second = 2**300, 3**190
    masses = [
        Fraction(1, 16 * first),
        Fraction(first - 1, 16 * first),
        Fraction(1, 16 * second),
        Fraction(second - 1, 16 * second),
    ]
    scales = [21, 20, 19, 18]
    charts = [(Fraction(scale * first), lo, Fraction(0)) for scale, lo in zip(scales, masses, strict=True)]
    assert sampling._chart_family_mass_curve(charts, True) == (
        [Fraction(0)],
        [sum(scale * mass * first for scale, mass in zip(scales, masses, strict=True))],
        [],
    )


def test_chart_family_mass_curve_recovers_fixed_moments_on_the_primitive_grid():
    first, second = 2**300, 3**190
    unit = Fraction(1, first * second)
    floor, capacity = Fraction(1, 8), Fraction(1, 2)
    charts = [
        (Fraction(1, first), floor, Fraction(0)),
        (Fraction(1, second), floor, Fraction(0)),
        (unit, Fraction(0), capacity),
    ]
    baseline = (Fraction(1, first) + Fraction(1, second)) * floor
    assert sampling._chart_family_mass_curve(charts, True) == (
        [Fraction(0), capacity],
        [baseline, baseline + unit * capacity],
        [unit],
    )


def test_chart_family_mass_curve_keeps_input_units_when_the_raw_curve_fits(monkeypatch):
    def unexpected(*args):
        raise AssertionError("The input units already fit the arithmetic budget.")

    monkeypatch.setattr(sampling, "_common_chart_family_scale", unexpected)
    scales = [Fraction(i) for i in range(1, 128)] + [Fraction(1, 2**100_000)]
    capacity = Fraction(1, 256)
    charts = [(scale, Fraction(0), capacity) for scale in scales]
    curve = sampling._chart_family_mass_curve(charts, True)
    assert curve is not None
    masses, moments, _ = curve
    assert masses[-1] == Fraction(1, 2)
    assert moments[-1] == capacity * sum(scales)


def test_chart_family_mass_curve_rejects_capacity_growth_before_rescaling(monkeypatch):
    def unexpected(*args):
        raise AssertionError("Rescaling costs cannot help the capacity grid.")

    monkeypatch.setattr(sampling, "_common_chart_family_scale", unexpected)
    zero = Fraction(0)
    charts = [(Fraction(4), zero, Fraction(1, 2**300)), (Fraction(1, 2**100_000), zero, zero)]
    charts.extend([(Fraction(2), zero, Fraction(1, 3**190))] * 32)
    assert sampling._chart_family_mass_curve(charts, True) is None


def test_chart_family_mass_curve_bounds_numerator_growth_on_a_primitive_grid(monkeypatch):
    original = sampling._chart_family_curve_moments
    calls = 0

    def one_pass(*args):
        nonlocal calls
        calls += 1
        assert calls == 1
        return original(*args)

    monkeypatch.setattr(sampling, "_chart_family_curve_moments", one_pass)
    first, second = 3**190, 5**130
    zero, capacity = Fraction(0), Fraction(1, 256)
    charts = [(Fraction(1), zero, capacity)] * 130 + [
        (Fraction(1, first), zero, capacity),
        (Fraction(1, second), zero, capacity),
        (Fraction(1, first * second * 2**50_000), Fraction(1, 4096), zero),
    ]
    assert sampling._chart_family_mass_curve(charts, True) is None
    assert calls == 1


def test_chart_family_curve_defers_the_fixed_baseline_when_optional_moments_fail():
    class FixedBaseline(Fraction):
        def __add__(self, other):
            raise AssertionError("The optional moments exceeded their arithmetic allowance.")

    capacity = Fraction(1, 4)
    changes = [(Fraction(1, 3**190), capacity), (Fraction(1, 5**130), capacity)]
    assert sampling._chart_family_curve_moments(changes, FixedBaseline(1), (560, (1, 0))) is None


def test_chart_family_moment_budget_measures_gains_after_capacity_cancellation():
    zero = Fraction(0)
    charts = [(Fraction(2**100_000), zero, Fraction(1, 2**100_000))]
    charts.extend(
        (Fraction(1, denominator), zero, Fraction(1, 1024)) for denominator in (3**192, 5**132, 7**112) for _ in range(11)
    )
    assert sampling._chart_family_mass_curve(charts, True) is None


def test_chart_family_certificate_bounds_the_average_of_tied_profiles(monkeypatch):
    profiles = tuple(
        ((0, weight), (1, 1 - weight))
        for denominator in (3**6400, 5**4400)
        for weight in (Fraction(i, denominator) for i in range(1, 18))
    )

    def unexpected(*args, **kwargs):
        raise AssertionError("The tied profiles exceed the averaging budget.")

    monkeypatch.setattr(sampling, "_minimum_box_profile_counts", unexpected)
    assert sampling._try_chart_family_certificate(profiles, [1, 1], Fraction(1, 2), 10) == (False, None, False)
    frontier = sampling._ChartFamilyFrontier(
        (((0, Fraction(1)),), ((1, Fraction(1)),)),
        {
            profile: sampling._ChartFamilyWeight(
                profile[0][1], profile[1][1], sampling._ChartFamilyKnot(profile[0][1], False), order
            )
            for order, profile in enumerate(sorted(profiles, key=lambda row: row[0][1]))
        },
        Fraction(1),
    )
    assert sampling._chart_family_factorized_mean(profiles, 1, frontier, Fraction(1), Fraction(1), Fraction(1)) is None
    monkeypatch.setattr(sampling, "_CHART_FAMILY_WORK_LIMIT", 256)
    assert sampling._try_chart_family_certificate(profiles, [1, 1], Fraction(1, 2), 10, frontier=frontier) == (
        False,
        None,
        True,
    )


def test_chart_family_certificate_averages_tied_profiles_that_share_a_grid():
    profiles = tuple(((0, weight), (1, 1 - weight)) for weight in (Fraction(i, 35) for i in range(1, 35)))
    assert sampling._chart_family_certificate_mean(profiles, 1) is None
    assert sampling._try_chart_family_certificate(profiles, [1, 1], Fraction(1, 2), 2) == (True, [2, 2], False)


@pytest.mark.parametrize(
    ("first_denominator", "second_denominator", "risk_scale", "add_zero_cap"),
    [
        (2**300, 3**190, Fraction(1), False),
        (2**5000, 3**3154, Fraction(1), False),
        (2**12_000 * 3**190, 2**12_000 * 5**130, Fraction(1), False),
        (2**10_000, 3**6310, Fraction(1), False),
        (2**10_000, 3**6310, Fraction(3, 5), False),
        (2**10_000, 3**6310, Fraction(1), True),
    ],
    ids=["moderate", "wide", "shared-factor", "compact-cut", "scaled-compact-cut", "unused-chart"],
)
def test_chart_family_certificate_averages_tied_profiles_from_independent_grids(
    first_denominator, second_denominator, risk_scale, add_zero_cap
):
    rows = []
    upper = []
    for direction, denominator, last_scale, first_cap, copies in (
        ((3, 18, 4, 1), first_denominator, Fraction(99, 100), 377, 40),
        ((1, 4, 18, 3), second_denominator, Fraction(98, 100), 440, 26),
    ):
        rows.extend([tuple((i, risk_scale * cost) for i, cost in enumerate(direction))] * (copies + 1))
        rows.append(tuple((i, risk_scale * last_scale * cost) for i, cost in enumerate(direction)))
        upper.extend([Fraction(first_cap, 1000) + Fraction(1, denominator), *[Fraction(1, 200)] * copies])
        upper.append(Fraction(1, 20))
        if add_zero_cap:
            rows.append(tuple((i, 1_000_000 * risk_scale * cost) for i, cost in enumerate(direction)))
            upper.append(Fraction(0))
    n = 10**12
    assert sampling._minimum_capped_overlapping_chart_counts(
        rows, [1] * 4, [Fraction(0)] * len(rows), upper, risk_scale * Fraction(718, 1219 * n), 160 * n
    ) == [22_717_595_574_442, 53_277_484_153_830, 53_277_484_153_830, 22_717_595_574_442]


@pytest.mark.parametrize(
    ("lower", "upper", "limit", "expected"),
    [
        (Fraction(0), Fraction(1), 1, Fraction(0)),
        (Fraction(2, 5), Fraction(3, 5), 2, Fraction(1, 2)),
        (Fraction(1, 3), Fraction(2, 5), 3, Fraction(1, 3)),
        (Fraction(3, 5), Fraction(2, 3), 3, Fraction(2, 3)),
        (Fraction(3, 11), Fraction(3, 11), 11, Fraction(3, 11)),
        (Fraction(3, 11), Fraction(3, 11), 10, None),
    ],
)
def test_simplest_chart_family_mass_includes_endpoints(lower, upper, limit, expected):
    assert sampling._simplest_chart_family_mass(lower, upper, limit) == expected


def test_simplest_chart_family_mass_checks_a_narrow_wide_grid():
    center = Fraction(1, 3)
    gap = Fraction(1, 3 * 2**20_000)
    assert sampling._simplest_chart_family_mass(center - gap, center + gap, 65_536) == center
    assert sampling._simplest_chart_family_mass(center + gap, center + 2 * gap, 65_536) is None


def test_chart_family_certificate_tries_a_compact_mass_near_the_tied_mean():
    rows = []
    lower = []
    upper = []
    for direction, denominator in (((3, 18, 4, 1), 2**12_000), ((1, 4, 18, 3), 5**5168)):
        capacities = (
            (Fraction(1), Fraction(0), Fraction(3, 10) + Fraction(1, denominator)),
            *[(Fraction(1), Fraction(0), Fraction(3, 800))] * 32,
            (Fraction(99, 100), Fraction(0), Fraction(3, 80)),
            (Fraction(1, 2), Fraction(1, 8), Fraction(0)),
        )
        for scale, floor, optional in capacities:
            rows.append(tuple((i, scale * cost) for i, cost in enumerate(direction)))
            lower.append(floor)
            upper.append(floor + optional)

    # The simplest tied mass, 1/3, fails the box check. The nearby
    # approximation to the tied mean at 3/8 certifies the optimum.
    n = 10**12
    args = (rows, [1] * 4, lower, upper, Fraction(7, 8) * Fraction(718, 1219 * n), 160 * n)
    expected = [22_717_595_574_442, 53_277_484_153_830, 53_277_484_153_830, 22_717_595_574_442]
    assert sampling._minimum_capped_overlapping_chart_counts(*args) == expected
    assert sampling._minimum_overlapping_box_chart_counts(*args, unrestricted=False) == expected


def test_chart_family_compact_cut_cancels_wide_original_reference_scales(monkeypatch):
    faces, charts_per_family = 240, 17
    tiny = Fraction(1, 2**1074)
    first = (tiny, 3 * tiny, *([Fraction(1)] * (faces - 2)))
    second = (3 * tiny, tiny, *([Fraction(1)] * (faces - 2)))
    rows = [tuple(enumerate(first))] * charts_per_family + [tuple(enumerate(second))] * charts_per_family
    rows.extend(tuple((i, 2 * value) for i, value in enumerate(row)) for row in (first, second))
    assert all(Fraction.from_float(float(cost)) == cost for row in rows for _, cost in row)
    lower = [Fraction(0)] * (2 * charts_per_family) + [Fraction(1, 10)] * 2
    upper = []
    for denominators in ((3**7571, 5**5168, 7**4274), (11**3469, 13**3243, 17**2936)):
        capacities = [Fraction(39, 100), *(Fraction(200 - i, 100_000) for i in range(1, charts_per_family))]
        for i, denominator in zip((1, 3, 5), denominators, strict=True):
            capacities[i] += Fraction(1, denominator)
            capacities[i + 1] -= Fraction(1, denominator)
        upper.extend(capacities)
    upper.extend([Fraction(1, 10)] * 2)

    assert sampling._wide_common_chart_denominator(rows) == 1
    frontier = sampling._chart_family_frontier_data(rows, lower, upper)
    assert frontier is not None
    first_weight, second_weight = Fraction(3, 5) * first[0], Fraction(3, 5) * second[0]
    work = sampling._CHART_FAMILY_WORK_LIMIT
    assert sampling._chart_family_cut_words(frontier.directions, (first_weight, second_weight)) == 16_736 > work
    active = tuple(frontier.weights)
    assert len(active) == 2 * charts_per_family
    first_risk, second_risk = (sum((value for _, value in row), Fraction(0)) for row in frontier.directions)
    worst = sum(first) * Fraction(6, 5)
    assert sampling._chart_family_factorized_mean(active, work, frontier, first_risk, second_risk, worst) is None
    assert sampling._chart_family_certificate_mean(active, work) is None
    n = 8
    expected = [1, 1, *([n] * (faces - 2))]
    budget = sum(expected)
    without_references = frontier._replace(references=None)
    assert not tuple(sampling._chart_family_compact_cuts(active, without_references, first_risk, second_risk, worst, budget))
    compact = next(sampling._chart_family_compact_cuts(active, frontier, first_risk, second_risk, worst, budget))
    assert compact == tuple(enumerate(Fraction(3, 5) * (a + b) for a, b in zip(first, second, strict=True)))

    def unreachable(*args, **kwargs):
        pytest.fail("the reference-scale cut should certify the optimum before separation")

    solve_reference = sampling._chart_family_equal_reference_cut
    cuts = []

    def checked(*args):
        cut = solve_reference(*args)
        if cut is not None:
            cuts.append(cut)
        return cut

    monkeypatch.setattr(sampling, "_chart_family_equal_reference_cut", checked)
    monkeypatch.setattr(sampling, "_minimum_separated_box_counts", unreachable)
    target = Fraction(6, 5) * (4 * tiny + Fraction(faces - 2, n))
    counts = sampling._minimum_overlapping_box_chart_counts(
        rows, [1] * faces, lower, upper, target, budget - faces, unrestricted=False
    )
    assert counts == expected
    assert cuts == [compact]


def test_chart_family_certificate_prioritizes_ordinary_compact_cuts(monkeypatch):
    faces = 245
    tiny = Fraction(1, 2**1022)
    first = tuple(enumerate([tiny, 3 * tiny, Fraction(17, 16), Fraction(13, 16), *[Fraction(1)] * (faces - 4)]))
    second = tuple(enumerate([3 * tiny, tiny, Fraction(15, 16), Fraction(15, 16), *[Fraction(1)] * (faces - 4)]))
    center = Fraction(3, 10)
    masses = [center - Fraction(1, 160) + Fraction(i, 100_000) for i in range(-16, 16)]
    masses.append(Fraction(3126, 6250))
    for index, (base, exponent) in enumerate(((3, 15_000), (5, 10_000), (7, 8000), (11, 6500))):
        masses[2 * index + 2] += Fraction(1, base**exponent)
    first_lower = [Fraction(33 - i, 5610) for i in range(33)]
    first_upper = [
        lo + mass - previous for lo, mass, previous in zip(first_lower, masses, [Fraction(0), *masses[:-1]], strict=True)
    ]
    rows = [*([first] * 33), second, tuple((i, 3 * cost) for i, cost in second)]
    lower = [*first_lower, Fraction(0), Fraction(1, 10)]
    upper = [*first_upper, Fraction(4, 5) - masses[0], Fraction(1, 10)]
    minima = [1] * faces
    bound = [1, 1, *([9] * (faces - 2))]
    bound[4] += 1
    first_knot = sampling._combine_chart_profiles((first, second), (Fraction(1, 10) + masses[0], Fraction(11, 10) - masses[0]))
    target = sum((cost / bound[i] for i, cost in first_knot), Fraction(0))

    def unexpected(*args, **kwargs):
        raise AssertionError("The ordinary compact candidates should get the work allowance first.")

    monkeypatch.setattr(sampling, "_chart_family_equal_reference_cut", unexpected)
    monkeypatch.setattr(sampling, "_minimum_separated_box_counts", unexpected)
    counts = sampling._minimum_overlapping_box_chart_counts(
        rows, minima, lower, upper, target, sum(bound) - faces, unrestricted=False
    )
    assert counts is not None
    assert sum(counts) == 2190
    scores = [sum((cost / counts[i] for i, cost in row), Fraction(0)) for row in rows]
    capacities = [hi - lo for lo, hi in zip(lower, upper, strict=True)]
    probabilities = sampling._maximizing_chart_weights(scores, lower, capacities, 1 - sum(lower, Fraction(0)))
    assert sum(probability * score for probability, score in zip(probabilities, scores, strict=True)) <= target


def test_chart_family_reference_cut_charges_the_weight_divisions_before_doing_them():
    class UninspectedWeight(Fraction):
        def __truediv__(self, other):
            raise AssertionError("A reference-scale division exceeded its arithmetic budget.")

    rows = (((0, Fraction(1)),), ((0, Fraction(2)),))
    weight = UninspectedWeight(1, 2**16_000)
    assert sampling._chart_family_equal_reference_cut(rows, (weight, weight), lambda _: False) is None


@pytest.mark.parametrize(
    ("allowance", "charges"),
    [(2, [2, 2]), (4, [2, 2, 2]), (6, [2, 2, 2, 1]), (7, [2, 2, 2, 1, 1]), (8, [2, 2, 2, 1, 1])],
)
def test_chart_family_reference_cut_guards_each_work_charge(allowance, charges):
    rows = (((0, Fraction(1, 2)),), ((0, Fraction(1, 3)),))
    weights = rows[0][0][1], rows[1][0][1]
    spent = []

    def spend(units):
        spent.append(units)
        return sum(spent) <= allowance

    cut = sampling._chart_family_equal_reference_cut(rows, weights, spend)
    assert spent == charges
    assert cut == (((0, Fraction(5, 6)),) if allowance == 8 else None)


def test_chart_family_mean_cut_does_not_require_a_small_denominator_in_a_narrow_tie(monkeypatch):
    total = Fraction(6, 10**6)
    center = total / 2 + Fraction(1, 2**40)
    half_width = total / 3
    rows, lower, upper = [], [], []
    first, second = (3, 18, 4, 1), (1, 4, 18, 3)
    for direction, denominator, start in (
        (first, 2**12_000, center - half_width),
        (second, 5**5168, total - center - half_width),
    ):
        rows.extend([tuple((i, Fraction(cost)) for i, cost in enumerate(direction))] * 41)
        rows.append(tuple((i, Fraction(99 * cost, 100)) for i, cost in enumerate(direction)))
        upper.extend([start + Fraction(1, denominator), *[half_width / 20] * 41])
        lower.extend([Fraction(0)] * 42)
    rows.append(tuple((i, (2 * center - total) / (1 - total) * cost) for i, cost in enumerate(second)))
    lower.append(1 - total)
    upper.append(1 - total)
    lower, upper = sampling._tightened_box_weights(lower, upper)

    def unreachable(*args, **kwargs):
        pytest.fail("the mean cut should certify the optimum before separation")

    monkeypatch.setattr(sampling, "_minimum_separated_box_counts", unreachable)
    n = 10**12
    assert sampling._minimum_overlapping_box_chart_counts(
        rows, [1] * 4, lower, upper, 2 * center * Fraction(718, 1219 * n), 160 * n, unrestricted=False
    ) == [22_717_595_574_442, 53_277_484_153_830, 53_277_484_153_830, 22_717_595_574_442]


@pytest.mark.parametrize("power", [22, 78, 200])
def test_chart_family_mean_cut_increases_precision_for_very_narrow_ties(monkeypatch, power):
    shift = Fraction(1, 10**power)
    width = shift / 10
    directions = (3, 18, 4, 1), (1, 4, 18, 3)
    rows, lower, upper = [], [], []
    for sign, direction, denominator in zip((1, -1), directions, (2**12_000, 5**5168), strict=True):
        capacities = (
            (Fraction(1), Fraction(0), Fraction(3, 8) + sign * shift - width + Fraction(1, denominator)),
            *[(Fraction(1), Fraction(0), width / 10)] * 20,
            (Fraction(99, 100), Fraction(0), Fraction(1, 10)),
            (Fraction(1, 2) + (16 * shift if sign < 0 else 0), Fraction(1, 8), Fraction(0)),
        )
        for scale, floor, optional in capacities:
            rows.append(tuple((i, scale * cost) for i, cost in enumerate(direction)))
            lower.append(floor)
            upper.append(floor + optional)

    def unreachable(*args, **kwargs):
        pytest.fail("the estimated mean cut should certify the optimum before separation")

    monkeypatch.setattr(sampling, "_minimum_separated_box_counts", unreachable)
    budget = 152 * 10 ** (power + 3)
    floors = [1] * 4
    costs = [(Fraction(7, 16) + shift) * (a + b) for a, b in zip(*directions, strict=True)]
    expected = sampling._minimum_risk_counts(budget, floors, costs)
    assert expected == expected[::-1]
    target = sum((cost / count for cost, count in zip(costs, expected, strict=True)), Fraction(0))
    assert sampling._minimum_capped_overlapping_chart_counts(rows, floors, lower, upper, target, budget - 4) == expected


def test_chart_family_bounds_the_reconstructed_coefficients_of_every_compact_cut(monkeypatch):
    first = ((0, Fraction(1)),)
    second = ((1, Fraction(1)),)
    baseline = Fraction(1, 2**4096)
    profiles: dict[sampling._SparseProfile, sampling._ChartFamilyWeight] = {}
    for order, mass in enumerate((Fraction(1, 3), Fraction(1, 2), Fraction(2, 3))):
        a, b = baseline + mass, baseline + 1 - mass
        knot = sampling._ChartFamilyKnot(mass, False)
        profiles[((0, a), (1, b))] = sampling._ChartFamilyWeight(a, b, knot, order)
    frontier = sampling._ChartFamilyFrontier((first, second), profiles, Fraction(1))

    def unexpected(*args, **kwargs):
        pytest.fail("the wide fixed coefficient should be rejected before expanding the cut")

    monkeypatch.setattr(sampling, "_CHART_FAMILY_WORK_LIMIT", 64)
    monkeypatch.setattr(sampling, "_combine_chart_profiles", unexpected)
    assert (
        tuple(sampling._chart_family_compact_cuts(tuple(profiles), frontier, Fraction(1), Fraction(1), 1 + 2 * baseline, 10))
        == ()
    )


def test_chart_family_mean_keeps_an_admissible_grid_point_before_the_exact_midpoint(monkeypatch):
    shift = Fraction(1, 10**200)
    width = shift / 10
    center = Fraction(3, 8) + shift
    first, second = (3, 18, 4, 1), (1, 4, 18, 3)
    first_knots = [
        center - width + (4 * width) / 101 + i * (2 * width - 4 * width / 101) / 100 + Fraction(1, 2**12_000)
        for i in range(101)
    ]
    first_caps = [b - a for a, b in zip((Fraction(0), *first_knots[:-1]), first_knots, strict=True)]
    second_caps = [Fraction(3, 4) - (center - 2 * width) + Fraction(1, 5**5168)]
    rows, lower, upper = [], [], []
    for direction, caps, fixed_scale in (
        (first, first_caps, Fraction(1, 2)),
        (second, second_caps, Fraction(1, 2) + 16 * shift),
    ):
        for scale, floor, optional in (
            *((Fraction(1), Fraction(0), cap) for cap in caps),
            (Fraction(99, 100), Fraction(0), Fraction(1, 10)),
            (fixed_scale, Fraction(1, 8), Fraction(0)),
        ):
            rows.append(tuple((i, scale * cost) for i, cost in enumerate(direction)))
            lower.append(floor)
            upper.append(floor + optional)

    def unreachable(*args, **kwargs):
        pytest.fail("the admissible grid mean should certify the box directly")

    monkeypatch.setattr(sampling, "_minimum_separated_box_counts", unreachable)
    budget = 152 * 10**203
    floors = [1] * 4
    costs = [(Fraction(7, 16) + shift) * (a + b) for a, b in zip(first, second, strict=True)]
    expected = sampling._minimum_risk_counts(budget, floors, costs)
    assert expected == expected[::-1]
    target = sum((cost / count for cost, count in zip(costs, expected, strict=True)), Fraction(0))
    assert sampling._minimum_capped_overlapping_chart_counts(rows, floors, lower, upper, target, budget - 4) == expected


@pytest.mark.parametrize(("two_power", "five_power"), [(300, 129), (12_000, 5168)])
def test_chart_family_certificate_recombines_the_grid_between_reduced_knots(two_power, five_power):
    p, q = 2**two_power, 5**five_power
    knots = [Fraction(1, 2) + Fraction(1000 * i + 114 - i * i, 100_003) for i in range(-18, 19)]
    offsets = (
        Fraction(1, p),
        Fraction(1, q),
        -Fraction(1, 2 * p),
        -Fraction(1, 3 * q),
        -Fraction(1, 3 * p),
        -Fraction(1, 7 * q),
        -Fraction(1, 6 * p),
        -Fraction(11, 21 * q),
    )
    for i, delta in enumerate(offsets, 1):
        knots[i] += delta
    first = tuple((i, Fraction(cost)) for i, cost in enumerate((3, 18, 4, 1)))
    second = tuple((i, Fraction(cost)) for i, cost in enumerate((1, 4, 18, 3)))
    rows = [first] * (len(knots) - 1) + [second]
    rows.extend(
        tuple((i, cost * scale) for i, cost in row)
        for row, scale in (
            (first, Fraction(99, 100)),
            (second, Fraction(98, 100)),
        )
    )
    upper = [b - a for a, b in zip([Fraction(0), *knots[1:-1]], knots[1:], strict=True)]
    upper.extend([1 - knots[0], Fraction(1, 20), Fraction(1, 20)])
    n = 10**12
    assert sampling._minimum_capped_overlapping_chart_counts(
        rows, [1] * 4, [Fraction(0)] * len(rows), upper, Fraction(718, 1219 * n), 160 * n
    ) == [22_717_595_574_442, 53_277_484_153_830, 53_277_484_153_830, 22_717_595_574_442]


def test_chart_family_budgeted_sum_preserves_incompatible_denominators(monkeypatch):
    numerators = dict.fromkeys((2**300, 3**190, 5**129, 7**110, 11**87, 13**81, 17**74, 19**71, 23**67), 1)
    monkeypatch.setattr(sampling, "_CHART_FAMILY_WORK_LIMIT", 32)
    result = sampling._chart_family_budgeted_sum(numerators, 16384)
    assert result is not None
    assert result[0] == sum((Fraction(n, d) for d, n in numerators.items()), Fraction(0))


def test_chart_family_grid_growth_checks_the_exact_bit_boundary():
    subtotal = sampling._chart_family_grid_subtotals
    assert subtotal({2**300 + 1: 1, 2**256: 1}) == [Fraction(1, 2**300 + 1) + Fraction(1, 2**256)]
    denominators = (2**301 - 1, 2**256 + 1)
    assert subtotal(dict.fromkeys(denominators, 1)) == [Fraction(1, denominator) for denominator in reversed(denominators)]


def test_chart_family_averages_native_knots_before_restoring_wide_fixed_moments(monkeypatch):
    fixed = Fraction(1, 5**58_000)
    rows, lower, upper = [], [], []
    for direction, denominator, tail, cap, copies in (
        ((3, 18, 4, 1), 2**10_000, Fraction(99, 100), 377, 40),
        ((1, 4, 18, 3), 3**6310, Fraction(98, 100), 440, 26),
    ):
        rows.extend([tuple((i, Fraction(cost)) for i, cost in enumerate(direction))] * (copies + 1))
        rows.append(tuple((i, tail * cost) for i, cost in enumerate(direction)))
        rows.append(tuple((i, Fraction(cost, 2)) for i, cost in enumerate(direction)))
        lower.extend([Fraction(0)] * (copies + 2) + [fixed])
        upper.extend([Fraction(cap, 1000) + Fraction(1, denominator), *[Fraction(1, 200)] * copies, Fraction(1, 20), fixed])

    def unreachable(*args, **kwargs):
        pytest.fail("the mean of the native knot terms should certify the box")

    monkeypatch.setattr(sampling, "_minimum_separated_box_counts", unreachable)
    n = 10**12
    assert sampling._minimum_capped_overlapping_chart_counts(
        rows, [1] * 4, lower, upper, (1 - fixed) * Fraction(718, 1219 * n), 160 * n
    ) == [22_717_595_574_442, 53_277_484_153_830, 53_277_484_153_830, 22_717_595_574_442]


def test_chart_family_direct_mean_recovers_cancellation_between_fixed_and_optional_moments(monkeypatch):
    first, second = (3, 7, 9, 1) * 4, (1, 9, 7, 3) * 4
    grids = (5**14_643, 2**34_000)
    size = 34
    knots = [
        Fraction(7, 20) + Fraction(i, 10 * size) - Fraction(i * i, 100 * size**2) + Fraction(1, grids[i % 2])
        for i in range(size)
    ]
    mean = sum(knots, Fraction(0)) / size
    left_caps = [b - a for a, b in zip((Fraction(0), *knots[:-1]), knots, strict=True)]
    rows, lower, upper = [], [], []
    for direction, caps, fixed in (
        (first, left_caps, Fraction(1, 2) - mean),
        (second, [Fraction(3, 4) - knots[0]], mean - Fraction(1, 4)),
    ):
        for scale, lo, hi in (
            *((Fraction(1), Fraction(0), cap) for cap in caps),
            (Fraction(63, 64), Fraction(0), Fraction(1, 5)),
            (Fraction(1), fixed, fixed),
        ):
            rows.append(tuple((i, scale * cost) for i, cost in enumerate(direction)))
            lower.append(lo)
            upper.append(hi)

    solve = sampling._minimum_box_profile_counts
    calls = []

    def checked(profiles, *args, **kwargs):
        assert len(profiles) == 1
        calls.append(tuple(cost for _, cost in profiles[0]))
        return solve(profiles, *args, **kwargs)

    monkeypatch.setattr(sampling, "_minimum_box_profile_counts", checked)
    n = 10**100
    assert (
        sampling._minimum_capped_overlapping_chart_counts(rows, [1] * 16, lower, upper, Fraction(48, n), 24 * n - 16)
        == [n, 2 * n, 2 * n, n] * 4
    )
    assert calls == [(2, 8, 8, 2) * 4]


def test_chart_family_normalization_respects_early_support_budget(monkeypatch):
    class UnreadSupport(tuple[tuple[int, Fraction], ...]):
        def __iter__(self):
            pytest.fail("an oversized support should be rejected from its length")

    profile = UnreadSupport(((0, Fraction(1, 2**300)),))
    profiles: list[tuple[tuple[int, Fraction], ...]] = [profile] * 3
    lower = [Fraction(0)] * 3
    upper = [Fraction(1, 2), Fraction(3, 4), Fraction(1)]
    monkeypatch.setattr(sampling, "_BOUNDED_PROFILE_WORK_LIMIT", 1)
    monkeypatch.setattr(sampling, "_CHART_FAMILY_WORK_LIMIT", 1)
    with pytest.raises(ValueError, match="The bounded robust target search exceeds its work limit."):
        sampling._minimum_capped_overlapping_chart_counts(profiles, [1], lower, upper, Fraction(1), 1)


@pytest.mark.parametrize("repeat", [1, 4])
def test_chart_family_search_removes_a_wide_common_coefficient_denominator(repeat, monkeypatch):
    center = Fraction(32_768, 65_537)
    gap = Fraction(1, 10**11)
    unit = Fraction(1, 2**280_000)
    directions = (3, 15, 10, 1), (1, 10, 15, 3)
    rows = [
        tuple((j, unit * Fraction((100 - i) * cost, 100)) for j, cost in enumerate(direction * repeat))
        for direction in directions
        for i in range(20)
    ]
    rows.append(())
    lower = [Fraction(0)] * 40 + [1 - 2 * center]
    upper = ([center + gap] + [gap / 10] * 19) * 2 + [lower[-1]]
    divisor = sampling._wide_common_chart_denominator(rows)
    assert divisor > 1
    solve = sampling._minimum_box_profile_counts
    classify = sampling._chart_family_box
    frontier = sampling._chart_family_frontier_from_box
    widths = []
    classified = []
    frontier_probes = []

    def checked(profiles, *args, **kwargs):
        assert len(profiles) == 1
        widths.append(max(cost.denominator.bit_length() for _, cost in profiles[0]))
        return solve(profiles, *args, **kwargs)

    def checked_classification(profiles, *args):
        assert profiles is rows
        box = classify(profiles, *args)
        assert box is not None
        classified.append(box)
        return box

    def checked_frontier(box, *args, **kwargs):
        original = classified[0]
        assert box.directions is original.directions
        assert box.zero is original.zero
        for charts, raw_charts in ((box.first, original.first), (box.second, original.second)):
            for (scale, lo, cap), (raw_scale, raw_lo, raw_cap) in zip(charts, raw_charts, strict=True):
                assert scale == raw_scale * divisor
                assert lo == raw_lo and cap == raw_cap
        assert box.references is original.references
        assert box.references[0] is rows[0]
        assert box.references[1] is rows[20]
        frontier_probes.append(box)
        result = frontier(box, *args, **kwargs)
        assert result is not None and result.references is original.references
        profile, moment = next(iter(result.weights.items()))
        weights = tuple(
            (optional + fixed) / reference[0][1]
            for optional, fixed, reference in zip(
                (moment.first, moment.second), result.fixed_moments, box.references, strict=True
            )
        )
        assert sampling._combine_chart_profiles(box.references, weights) == profile
        return result

    monkeypatch.setattr(sampling, "_minimum_box_profile_counts", checked)
    monkeypatch.setattr(sampling, "_chart_family_box", checked_classification)
    monkeypatch.setattr(sampling, "_chart_family_frontier_from_box", checked_frontier)
    n = 10**12
    assert (
        sampling._minimum_capped_overlapping_chart_counts(
            rows, [1] * (4 * repeat), lower, upper, 14 * repeat * center * unit / n, (14 * n - 4) * repeat
        )
        == [2 * n, 5 * n, 5 * n, 2 * n] * repeat
    )
    assert len(widths) == 1 and widths[0] < 128
    assert len(classified) == len(frontier_probes) == 1


def test_chart_family_keeps_a_compact_original_frontier_before_scaling(monkeypatch):
    denominator = 2**40_000
    scale = Fraction(denominator + 1, denominator)
    mass = 1 / scale
    count = 300
    repeat = 8
    first, second = (
        tuple((i, scale * cost) for i, cost in enumerate(direction * repeat)) for direction in ((3, 15, 10, 1), (1, 10, 15, 3))
    )
    profiles = [first, *[second] * count, ()]
    lower = [Fraction(0)] * (count + 1) + [1 - mass]
    upper = [mass * Fraction(2, 3), *[mass * Fraction(2, 3 * count)] * count, 1 - mass]
    n = 10**6
    target = Fraction(7 * repeat, n)
    allowance = 14 * repeat * n - len(first)
    build = sampling._chart_family_frontier_from_box
    attempts = []

    def checked_frontier(box, *args, **kwargs):
        result = build(box, *args, **kwargs)
        attempts.append((box.first[0][0] == first[0][1], kwargs["coefficient_bit_budget"], result is not None))
        return result

    monkeypatch.setattr(sampling, "_chart_family_frontier_from_box", checked_frontier)
    assert sampling._try_capped_chart_family_counts(profiles, [1] * len(first), lower, upper, target, allowance) == (
        True,
        [2 * n, 5 * n, 5 * n, 2 * n] * repeat,
    )
    assert attempts == [(True, None, True)]

    def decline_original(*args, **kwargs):
        assert len(attempts) == 2
        return sampling._ChartFamilyCertificate(False, None)

    monkeypatch.setattr(sampling, "_try_chart_family_certificate", decline_original)
    assert sampling._try_capped_chart_family_counts(profiles, [1] * len(first), lower, upper, target, allowance) == (
        False,
        None,
    )
    assert attempts == [(True, None, True), (True, None, True), (False, sampling._CHART_FAMILY_SCALED_FRONTIER_BITS, False)]


def test_chart_family_rejects_a_third_direction_before_searching_for_a_common_denominator(monkeypatch):
    count = 100
    divisor = 2**40_000
    coprime = divisor + 1
    profiles = [
        tuple((j, Fraction(2 * i + 2 * j + 1, divisor * (coprime + 2 * (i % 2)))) for j in range(4)) for i in range(count)
    ]
    lower = [Fraction(0)] * count
    upper = [Fraction(1, 2)] * (count - 1) + [Fraction(1, 3)]

    def unexpected(*args):
        pytest.fail("a third chart direction rules out coefficient normalization")

    monkeypatch.setattr(sampling, "_wide_common_chart_denominator", unexpected)
    assert (
        sampling._minimum_capped_overlapping_chart_counts(profiles, [1] * 4, lower, upper, Fraction(1, divisor * coprime), 20)
        is None
    )


def test_chart_family_scaling_preserves_cancellation_in_general_separation(monkeypatch):
    denominator = 2**280_000
    mass = Fraction(denominator, denominator + 1)
    profiles: list[sampling._SparseProfile] = [((0, 1 / mass), (2 * i + 1, 1 / mass), (2 * i + 2, 1 / mass)) for i in range(8)]
    profiles.append(())
    lower = [Fraction(0)] * 8 + [1 - mass]
    upper = [mass] * 8 + [1 - mass]
    target = Fraction(1, 1000)
    separate = sampling._minimum_separated_box_counts
    calls = []

    def checked_separation(rows, minima, lo, hi, risk, allowance, weights):
        assert rows is profiles
        assert risk == target
        calls.append(risk)
        return separate(rows, minima, lo, hi, risk, allowance, weights)

    monkeypatch.setattr(sampling, "_minimum_separated_box_counts", checked_separation)
    assert (
        sampling._minimum_capped_overlapping_chart_counts(profiles, [1] * 17, lower, upper, target, 51_000)
        == [6618] + [2356] * 16
    )
    assert calls == [target]


def test_chart_family_retries_cancellation_in_the_original_coefficient_units(monkeypatch):
    denominator = 2**40_000
    grids = (3**7571, 5**5168, 7**4274)
    scale, center = Fraction(denominator + 1, denominator), Fraction(5, 12)
    fixed = center / scale - Fraction(1, 3)
    rows, lower, upper = [], [], []
    families = (((3, 15, 10, 1), Fraction(13, 40)), ((1, 10, 15, 3), Fraction(3, 10)))
    for family, (direction, start) in enumerate(families, 1):
        offsets = [Fraction(family, grids[i % 3]) for i in range(25)]
        optional = [start + offsets[0]]
        optional.extend(Fraction(3000 - i, 1_000_000) + offsets[i] - offsets[i - 1] for i in range(1, 25))
        for multiplier, lo, cap in (
            *((scale, Fraction(0), capacity) for capacity in optional),
            (scale * Fraction(99, 100), Fraction(0), Fraction(1, 20)),
            (scale, fixed, Fraction(0)),
        ):
            rows.append(tuple((i, multiplier * cost) for i, cost in enumerate(direction * 4)))
            lower.append(lo)
            upper.append(lo + cap)
    rows.append(())
    lower.append(1 - 2 * center / scale)
    upper.append(lower[-1])
    divisor = sampling._wide_common_chart_denominator(rows)
    assert divisor > 1
    n = 10**30
    target = 56 * center / n
    classifications = []
    probes = []
    classify = sampling._chart_family_box
    build = sampling._chart_family_frontier_from_box
    certify = sampling._try_chart_family_certificate

    class TrackedWeights(dict[sampling._SparseProfile, sampling._ChartFamilyWeight]):
        pass

    released_frontiers: list[ReferenceType[TrackedWeights]] = []

    def checked_build(*args, **kwargs):
        assert all(previous() is None for previous in released_frontiers)
        frontier = build(*args, **kwargs)
        assert frontier is not None
        weights = TrackedWeights(frontier.weights)
        released_frontiers.append(ref(weights))
        return frontier._replace(weights=weights)

    def checked_classification(*args):
        box = classify(*args)
        assert box is not None
        classifications.append(box.directions)
        return box

    def checked(profiles, minima, trial_target, allowance, *, frontier):
        assert frontier.directions is classifications[0]
        result = certify(profiles, minima, trial_target, allowance, frontier=frontier)
        probes.append((trial_target == target * divisor, result.certified))
        return result

    def unreachable(*args, **kwargs):
        pytest.fail("the original-scale certificate should avoid separation")

    monkeypatch.setattr(sampling, "_chart_family_box", checked_classification)
    monkeypatch.setattr(sampling, "_chart_family_frontier_from_box", checked_build)
    monkeypatch.setattr(sampling, "_try_chart_family_certificate", checked)
    monkeypatch.setattr(sampling, "_minimum_separated_box_counts", unreachable)
    counts = sampling._minimum_capped_overlapping_chart_counts(rows, [1] * 16, lower, upper, target, 56 * n - 16)
    assert counts == [2 * n, 5 * n, 5 * n, 2 * n] * 4
    assert probes == [(True, False), (False, True)]
    assert len(classifications) == 1
    assert len(released_frontiers) == 2


def test_chart_family_retries_simple_masses_before_a_reflection_shift(monkeypatch):
    floor = Fraction(1, 2**40_000)
    first, second = (3, 15, 10, 1), (1, 10, 15, 3)
    rows, lower, upper = [], [], []

    def add(direction, scale, lo, capacity):
        rows.append(tuple((i, Fraction(scale * cost)) for i, cost in enumerate(direction * 4)))
        lower.append(lo)
        upper.append(lo + capacity)

    add(first, 2, Fraction(0), Fraction(1, 8) - 2 * floor)
    add(first, 1, Fraction(0), Fraction(3, 5) - Fraction(1, 8) + 2 * floor)
    add(first, 2, floor, Fraction(0))
    add(second, 3, floor, Fraction(0))
    add(second, 2, Fraction(1, 8) - floor, Fraction(0))
    grids = (3**7571, 5**5168, 7**4274)
    previous = Fraction(0)
    for i in range(40):
        mass = Fraction(29, 100) + Fraction(600 * i - 3 * i * i, 100_000) + Fraction(1, grids[i % 3])
        add(second, 1, Fraction(0), mass - previous)
        previous = mass
    add(second, Fraction(63, 64), Fraction(0), Fraction(1, 5))

    probes = []
    certify = sampling._try_chart_family_certificate

    def checked(profiles, minima, target, allowance, *, frontier):
        result = certify(profiles, minima, target, allowance, frontier=frontier)
        probes.append((frontier.first_shifted, result.certified, result.tried_compact_cuts))
        return result

    def unreachable(*args, **kwargs):
        pytest.fail("the optional-mass certificate should avoid separation")

    monkeypatch.setattr(sampling, "_try_chart_family_certificate", checked)
    monkeypatch.setattr(sampling, "_minimum_separated_box_counts", unreachable)
    n = 10**30
    counts = sampling._minimum_capped_overlapping_chart_counts(rows, [1] * 16, lower, upper, Fraction(35, n), 56 * n - 16)
    assert counts == [2 * n, 5 * n, 5 * n, 2 * n] * 4
    assert probes == [(True, False, True), (False, True, True)]


@pytest.mark.parametrize("reverse", [False, True])
def test_chart_family_does_not_retry_an_unchanged_certificate(reverse, monkeypatch):
    count = 24
    floor = Fraction(1, 2**10_000)
    first, second = (2, 18, 4, 0), (0, 4, 18, 3)
    rows = [tuple((i, Fraction(scale * cost)) for i, cost in enumerate(second) if cost) for scale in range(count, 0, -1)]
    rows.append(tuple((i, Fraction(cost)) for i, cost in enumerate(first) if cost))
    lower = [Fraction(0)] * count + [floor]
    upper = [Fraction(1, 2 * count)] * count + [floor + Fraction(3, 4)]
    if not reverse:
        rows.reverse()
        lower.reverse()
        upper.reverse()
    original = sampling._chart_family_frontier_data(rows, lower, upper, shift_coordinates=False)
    assert original is not None
    assert len(original.weights) == 14
    shift = sampling._chart_family_reflection_shift
    certify = sampling._try_chart_family_certificate
    shifts = []
    probes = []

    def checked_shift(curve, other, charts, available, check_start):
        shifted, mass = shift(curve, other, charts, available, check_start)
        shifts.append(mass != available)
        return shifted, mass

    def first_grid(frontier):
        return [
            (profile, weight.first, weight.second, weight.knot.first_mass(frontier.available), weight.knot.reflected)
            for profile, weight in frontier.weights.items()
        ]

    def checked_certificate(*args, frontier):
        assert list(frontier.weights) == list(original.weights)
        assert (first_grid(frontier) == first_grid(original)) is reverse
        result = certify(*args, frontier=frontier)
        probes.append(result)
        return result

    monkeypatch.setattr(sampling, "_chart_family_reflection_shift", checked_shift)
    monkeypatch.setattr(sampling, "_try_chart_family_certificate", checked_certificate)
    assert sampling._try_capped_chart_family_counts(rows, [1] * 4, lower, upper, Fraction(1), 10_000) == (False, None)
    assert shifts == [not reverse, reverse]
    assert probes == [(False, None, False)]


def test_chart_family_certificate_preserves_cancellations_on_five_wide_grids():
    knots = [Fraction(1, 2) + Fraction(1000 * i + 114 - i * i, 100_003) for i in range(-18, 19)]
    denominators = (2**12_000, 3**7571, 5**5168, 7**4274, 11**3469)
    for group, denominator in enumerate(denominators):
        offsets = (
            Fraction(1, denominator),
            -Fraction(1, 2 * denominator),
            -Fraction(1, 3 * denominator),
            -Fraction(1, 6 * denominator),
        )
        for i, value in enumerate(offsets, 1 + 4 * group):
            knots[i] += value
    first = tuple((i, Fraction(cost)) for i, cost in enumerate((3, 18, 4, 1)))
    second = tuple((i, Fraction(cost)) for i, cost in enumerate((1, 4, 18, 3)))
    rows = [first] * (len(knots) - 1) + [second]
    rows.extend(
        tuple((i, cost * scale) for i, cost in row)
        for row, scale in (
            (first, Fraction(99, 100)),
            (second, Fraction(98, 100)),
            (first, Fraction(1, 2)),
        )
    )
    upper = [b - a for a, b in zip([Fraction(0), *knots[1:-1]], knots[1:], strict=True)]
    upper.extend([1 - knots[0], Fraction(1, 20), Fraction(1, 20), Fraction(1, 100_003 * 60 * math.prod(denominators))])
    n = 10**12
    assert sampling._minimum_capped_overlapping_chart_counts(
        rows, [1] * 4, [Fraction(0)] * len(rows), upper, Fraction(718, 1219 * n), 160 * n
    ) == [22_717_595_574_442, 53_277_484_153_830, 53_277_484_153_830, 22_717_595_574_442]


def test_chart_family_certificate_combines_factors_exposed_separately_in_both_families():
    capacities = [Fraction(405, 1000), *(Fraction(200 - i, 20_000) for i in range(1, 21))]
    for first, denominator in ((1, 2**300), (3, 3**190)):
        capacities[first] += Fraction(1, denominator)
        capacities[first + 1] -= Fraction(1, denominator)
    rows = []
    for direction in ((3, 18, 4, 1), (1, 4, 18, 3)):
        rows.extend([tuple((i, Fraction(cost)) for i, cost in enumerate(direction))] * len(capacities))
        rows.append(tuple((i, Fraction(99 * cost, 100)) for i, cost in enumerate(direction)))
    upper = [*capacities, Fraction(1, 20)] * 2
    n = 10**12
    args = (rows, [1] * 4, [Fraction(0)] * len(rows), upper, Fraction(718, 1219 * n), 160 * n)
    expected = [22_717_595_574_442, 53_277_484_153_830, 53_277_484_153_830, 22_717_595_574_442]
    assert sampling._minimum_capped_overlapping_chart_counts(*args) == expected
    assert sampling._minimum_overlapping_box_chart_counts(*args, unrestricted=False) == expected


def test_chart_family_certificate_averages_many_tied_profiles_on_a_wide_shared_grid():
    capacities = [Fraction(260, 1000), *(Fraction(2000 - i, 400_000) for i in range(1, 101))]
    for i in range(1, 100, 2):
        delta = Fraction(1, 2 ** (10_000 - i))
        capacities[i] += delta
        capacities[i + 1] -= delta
    other = capacities.copy()
    delta = Fraction(1, 3_000_000_000)
    other[1] -= delta
    other[2] += delta
    other[-1] += delta
    rows = []
    for direction in ((3, 18, 4, 1), (1, 4, 18, 3)):
        rows.extend([tuple((i, Fraction(cost)) for i, cost in enumerate(direction))] * len(capacities))
        rows.append(tuple((i, Fraction(99 * cost, 100)) for i, cost in enumerate(direction)))
    upper = [*capacities, Fraction(1, 20), *other, Fraction(1, 20)]
    n = 10**12
    args = (rows, [1] * 4, [Fraction(0)] * len(rows), upper, Fraction(718, 1219 * n), 160 * n)
    expected = [22_717_595_574_442, 53_277_484_153_830, 53_277_484_153_830, 22_717_595_574_442]
    assert sampling._minimum_capped_overlapping_chart_counts(*args) == expected
    assert sampling._minimum_overlapping_box_chart_counts(*args, unrestricted=False) == expected


def test_chart_family_mass_curve_rescales_optional_moments_if_needed():
    first, second = 2**300, 3**190
    zero, capacity = Fraction(0), Fraction(1, 128)
    charts = [(Fraction(1, first), zero, capacity)] * 17
    charts.extend([(Fraction(1, second), zero, capacity)] * 16)
    charts.append((Fraction(1, first * second), zero, zero))
    curve = sampling._chart_family_mass_curve(charts, True)
    assert curve is not None
    masses, moments, scales = curve
    assert masses[-1] == 33 * capacity
    assert moments[-1] == capacity * sum(scales)


def test_chart_family_frontier_retains_absolute_masses_after_floor_cancellation():
    floor = Fraction(1, 2**10_000)
    capacities = [Fraction(1, 2) - floor, *[Fraction(1, 4096)] * 40]
    scales = [Fraction(2), *(Fraction(4096 + i, 4096) for i in range(40))]
    charts = list(zip(scales, [floor, *[Fraction(0)] * 40], capacities, strict=True))
    curve = sampling._chart_family_mass_curve(charts, True)
    assert curve is not None
    assert curve[0][0] == floor
    assert all(mass.denominator <= 4096 for mass in curve[0][1:])
    rows: list[tuple[tuple[int, Fraction], ...]] = [((0, 3 * scale), (1, scale)) for scale in scales]
    rows.append(((0, Fraction(1)), (1, Fraction(4))))
    lower = [floor, *[Fraction(0)] * 41]
    upper = [Fraction(1, 2), *capacities[1:], Fraction(3, 4)]
    assert sampling._minimum_capped_overlapping_chart_counts(rows, [1, 1], lower, upper, Fraction(6), 10) == [2, 1]


@pytest.mark.parametrize("wide_moments", [False, True])
def test_chart_family_absolute_curve_still_bounds_later_arithmetic(wide_moments):
    floor = Fraction(1, 2**300)
    charts = [(Fraction(2), floor, Fraction(1, 2) - floor)]
    charts.extend(
        (Fraction(1, denominator), Fraction(0), Fraction(1, 1024))
        if wide_moments
        else (Fraction(1), Fraction(0), Fraction(1, denominator))
        for denominator in (3**190, 5**129, 7**110)
        for _ in range(11)
    )
    assert sampling._chart_family_mass_curve(charts, True) is None


def test_chart_family_frontier_retains_absolute_masses_after_later_cancellation():
    tiny = Fraction(1, 2**10_000)
    floor = Fraction(1, 4) - tiny
    scales = [Fraction(3), Fraction(2), *(Fraction(1) + Fraction(i, 80) for i in range(40))]
    capacities = [Fraction(1, 4), tiny, *[Fraction(1, 160)] * 40]
    lower = [Fraction(0), floor, *[Fraction(0)] * 40]
    curve = sampling._chart_family_mass_curve(list(zip(scales, lower, capacities, strict=True)), True)
    assert curve is not None
    assert curve[0][:3] == [floor, floor + Fraction(1, 4), Fraction(1, 2)]
    assert all(mass.denominator <= 160 for mass in curve[0][2:])


@pytest.mark.parametrize("second_capacity", [Fraction(1, 8), Fraction(1, 16), Fraction(1, 32)])
def test_chart_family_skips_width_checks_before_a_guarded_feasible_window(monkeypatch, second_capacity):
    den = (1 << 131_072) - 1
    floor = Fraction(Random(12).getrandbits(131_069), den)
    start, step, end = Fraction(den // 2, den), Fraction(1, den), Fraction(15, 16)
    last_wide = start + 120 * step
    charts = [
        (Fraction(3), floor, Fraction(0)),
        (Fraction(3), Fraction(0), start - floor),
        *[(Fraction(1), Fraction(0), step)] * 120,
        (Fraction(1, 2), Fraction(0), end - last_wide),
    ]
    rows = [((0, scale), (1, 2 * scale)) for scale, _, _ in charts]
    rows.append(((0, Fraction(2)), (1, Fraction(1))))
    lower = [lo for _, lo, _ in charts] + [Fraction(0)]
    upper = [lo + capacity for _, lo, capacity in charts] + [second_capacity]

    measured: list[Fraction] = []
    width = sampling._chart_family_difference_denominator_bits

    def record(absolute, origin, common=None):
        measured.append(absolute)
        return width(absolute, origin, common)

    monkeypatch.setattr(sampling, "_chart_family_difference_denominator_bits", record)
    frontier = sampling._chart_family_frontier_data(rows, lower, upper, shift_coordinates=False)
    assert frontier is not None and frontier.fixed_moments == (3 * floor, Fraction(0))
    available = min(Fraction(1), end + second_capacity)
    masses = sorted({available - second_capacity, end})
    expected = []
    for mass in masses:
        a, b = 3 * start + 120 * step + (mass - last_wide) / 2, available - mass
        expected.append(((0, a + 2 * b), (1, 2 * a + b)))
    assert list(frontier.weights) == expected
    assert measured == ([last_wide] if second_capacity == Fraction(1, 8) else [])


def test_chart_family_measures_wide_dyadic_prefixes_without_normalizing_differences(monkeypatch):
    class DyadicMass(Fraction):
        def __add__(self, other):
            return DyadicMass(super().__add__(other))

        def __sub__(self, other):
            pytest.fail("The dyadic width follows from the numerator's trailing zero bits")

    bits = 131_072
    den = 1 << bits
    floor = DyadicMass(Random(127).getrandbits(bits - 2) | 1, den)
    start = Fraction(den // 2 + 1, den)
    step = Fraction(2, den)
    near = [start + i * step for i in range(251)]
    changes = [
        (Fraction(3), start - floor),
        *[(Fraction(2), step)] * 250,
        (Fraction(1), Fraction(3, 4) - near[-1]),
    ]
    differences = (mass.numerator - floor.numerator for mass in near)
    # Subtracting one from a positive integer turns its trailing zeros into ones.
    budget = bits + sum((delta - 1).bit_count() - delta.bit_count() + 1 for delta in differences)
    monkeypatch.setattr(sampling, "_CHART_FAMILY_PREFIX_BIT_BUDGET", budget)
    assert sampling._chart_family_absolute_masses(changes, floor, None, late_cancellation=False) == (
        [floor, *near, Fraction(3, 4)],
        False,
    )
    monkeypatch.setattr(sampling, "_CHART_FAMILY_PREFIX_BIT_BUDGET", budget - 1)
    assert sampling._chart_family_absolute_masses(changes, floor, None, late_cancellation=False) == (None, True)


@pytest.mark.parametrize("scale", [1, 3])
def test_chart_family_limits_optional_odd_grid_width_probes(monkeypatch, scale):
    den = (1 << 1024) - 1
    floor, narrow, end = Fraction(den // 8, den), Fraction(1, 4), Fraction(3, 4)
    start = Fraction(den // 2, den) if scale == 1 else Fraction(den + 1, scale * den)
    prefixes = [floor, narrow, start, end]
    changes = [(Fraction(1), right - left) for left, right in zip(prefixes[:-1], prefixes[1:], strict=True)]
    monkeypatch.setattr(sampling, "_CHART_FAMILY_GRID_REDUCTION_WORK", 0)
    width = sampling._chart_family_difference_denominator_bits

    with patch.object(sampling, "_chart_family_difference_denominator_bits", wraps=width) as measured:
        assert sampling._chart_family_absolute_masses(changes, floor, None, late_cancellation=False) == (prefixes, False)
        assert [call.args[0] for call in measured.call_args_list] == [floor]
    assert sampling._chart_family_absolute_masses(changes, floor, None, late_cancellation=False, minimum_absolute=start) == (
        None,
        True,
    )

    budget = (1024 + 256, (1, 1))
    masses, retained, retry = sampling._chart_family_absolute_mass_trial(changes, floor, budget, True, start)
    assert masses == prefixes and retained is not None and not retry


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize(("binary_exponent", "mixed_exponent"), [(90_000, 0), (65_536, 2), (512, 1024), (0, 0)])
def test_chart_family_measures_mixed_binary_grids_without_forming_a_difference(reverse, binary_exponent, mixed_exponent):
    class UnsubtractedMass(Fraction):
        def __sub__(self, other):
            pytest.fail("The reduced denominators already determine the difference denominator")

    mixed = Fraction((1 << 131_068) + 1, ((1 << 131_072) - 1) << mixed_exponent)
    binary = Fraction(1, 1 << binary_exponent)
    expected = (binary - mixed).denominator.bit_length()
    first, second = (mixed, binary) if reverse else (binary, mixed)
    assert sampling._chart_family_difference_denominator_bits(UnsubtractedMass(first), second) == expected


def test_chart_family_equal_binary_exponents_can_cancel_in_mixed_grid_differences():
    power = 1 << 512
    binary = Fraction(1, power)
    mixed = Fraction(1, power * (power + 1))
    expected = (power + 1).bit_length()
    assert sampling._chart_family_difference_denominator_bits(binary, mixed) == expected
    assert sampling._chart_family_difference_denominator_bits(mixed, binary) == expected


def test_chart_family_absolute_prefixes_stay_narrow_after_early_cancellation():
    wide_additions: list[int] = []

    class ObservedMass(Fraction):
        def __add__(self, other):
            if max(self.denominator.bit_length(), other.denominator.bit_length()) > 256:
                wide_additions.append(self.denominator.bit_length())
            return ObservedMass(super().__add__(other))

    floor = ObservedMass(1, 2**65_536)
    values = [(Fraction(2), Fraction(1, 4) - floor), *[(Fraction(1), Fraction(1, 8192))] * 4000]
    masses, retry = sampling._chart_family_absolute_masses(values, floor, None, late_cancellation=False)
    assert masses == [floor, *(Fraction(1, 4) + Fraction(i, 8192) for i in range(4001))]
    assert not retry and 1 <= len(wide_additions) <= 2


@pytest.mark.parametrize(("bits", "repeat", "seed"), [(65_536, 300, 310), (200_000, 100, 47)])
def test_chart_family_reuses_denominator_gcd_for_a_repeated_odd_grid(monkeypatch, bits, repeat, seed):
    random = Random(seed)
    floor_den = random.getrandbits(bits) | (1 << (bits - 1)) | 1
    tail_den = random.getrandbits(bits) | (1 << (bits - 1)) | 1
    floor = Fraction(random.getrandbits(bits - 4), floor_den)
    start = Fraction(1, 4)
    step = Fraction(1, tail_den)
    changes = [(Fraction(2), start - floor), *[(Fraction(1), step)] * repeat]
    expected = [floor, *(start + i * step for i in range(repeat + 1))]
    original = math.gcd
    reduced_grids: list[int] = []

    def observe(first, second):
        if second == floor.denominator and first != second and first.bit_length() > 256:
            reduced_grids.append(first)
        return original(first, second)

    monkeypatch.setattr(sampling.math, "gcd", observe)
    masses, retry = sampling._chart_family_absolute_masses(
        changes, floor, sampling._chart_family_capacity_budget(changes, 1), late_cancellation=False
    )
    assert masses == expected and not retry
    assert len(reduced_grids) == len(set(reduced_grids)) < 10


def test_chart_family_keeps_exact_prefix_charge_across_distinct_grid_reductions():
    grid = 2**401 - 1
    floor = Fraction(1, 3 * grid)
    added = Fraction(2, 3)
    absolute = floor + added
    expected = absolute.denominator.bit_length() - added.denominator.bit_length()
    cached: dict[int, int] = {}
    measure = sampling._chart_family_measure_prefix_width
    work = sampling._CHART_FAMILY_GRID_REDUCTION_WORK
    assert measure(absolute, floor, cached, work)[0] == expected
    assert cached == {grid: grid}
    assert measure(absolute, floor, cached, work)[0] == expected
    for i in range(410, 420):
        other = Fraction(1, 2**i - 1)
        expected_other = max(0, other.denominator.bit_length() - (other - floor).denominator.bit_length())
        assert measure(other, floor, cached, work)[0] == expected_other
    assert len(cached) == 8 and grid not in cached
    assert measure(absolute, floor, cached, work)[0] == expected
    assert len(cached) == 8 and cached[grid] == grid


def test_chart_family_floor_grid_bit_boundary_can_have_positive_charge():
    common = 2**401 - 1
    cofactor = 2**400 + 1
    numerator = 3 * pow(cofactor, -1, common) % common
    if numerator % 3 == 0:
        numerator += common
    absolute = Fraction(numerator, 3 * common)
    floor = Fraction(1, common * cofactor)

    assert 2 * common.bit_length() == floor.denominator.bit_length()
    assert (absolute - floor).denominator == 3 * cofactor
    assert sampling._chart_family_measure_prefix_width(absolute, floor, {}, sampling._CHART_FAMILY_GRID_REDUCTION_WORK)[0] == 1


def test_chart_family_computes_only_one_required_gcd_for_an_oversized_prefix_grid():
    floor = Fraction(1, 2**2_200_000 - 1)
    absolute = Fraction(1, 2**2_200_000 - 3)
    cached: dict[int, int] = {}
    work = sampling._CHART_FAMILY_GRID_REDUCTION_WORK
    gcd = sampling._chart_family_bounded_gcd
    with patch.object(sampling, "_chart_family_bounded_gcd", wraps=gcd) as reductions:
        width, remaining = sampling._chart_family_measure_prefix_width(absolute, floor, cached, work)
        assert width == 0 and 0 < remaining < work
        assert sampling._chart_family_measure_prefix_width(absolute, floor, cached, 0) == (0, 0)
    reductions.assert_called_once_with(absolute.denominator, floor.denominator, work)


def test_chart_family_meters_unknown_denominator_gcd_before_optional_width():
    first, second = (1 << 262_144) + 1, (1 << 262_143) + 1
    for _ in range(24):
        first, second = second, first + second
    floor, absolute = Fraction(1, first), Fraction(1, second)
    work = sampling._CHART_FAMILY_GRID_REDUCTION_WORK
    cached: dict[int, int] = {}
    with patch.object(sampling, "_chart_family_difference_denominator_bits") as measure:
        width, remaining = sampling._chart_family_measure_prefix_width(absolute, floor, cached, work)
    assert width is None and remaining < 0 and not cached
    measure.assert_not_called()


def test_chart_family_retries_a_bounded_absolute_curve_after_optional_moment_refusal():
    floor = Fraction(1, 2**65_536)
    charts = [(Fraction(18 - i), Fraction(0), Fraction(1, 64)) for i in range(16)]
    charts.append((Fraction(2), floor, Fraction(1, 128) - floor))
    charts.extend((1 + Fraction(j, den), Fraction(0), Fraction(1, 4096)) for den in (3**170, 5**116) for j in (-1, 1))
    charts.extend([(Fraction(1), Fraction(0), Fraction(1, 4096))] * 36)
    rows: list[tuple[tuple[int, Fraction], ...]] = [((0, scale), (1, 4 * scale)) for scale, _, _ in charts]
    rows.append(((0, Fraction(1, 16)), (1, Fraction(1, 8))))
    lower = [lo for _, lo, _ in charts] + [Fraction(0)]
    upper = [lo + capacity for _, lo, capacity in charts] + [1 - Fraction(33, 128)]

    target = Fraction(1, 10**8)
    assert sampling._try_capped_chart_family_counts(rows, [1, 1], lower, upper, target, 100 // target) == (
        True,
        [806_556_401, 1_606_251_226],
    )


def test_chart_family_certifies_after_clipping_wide_dyadic_prefixes():
    floor = Fraction(1, 2**65_536)
    start = Fraction(1, 4)
    step = Fraction(1, 1024)
    charts = [
        *[(Fraction(3), Fraction(0), step)] * 130,
        (Fraction(2), floor, start - 130 * step - floor),
        (Fraction(1), Fraction(0), Fraction(1, 3**170)),
        (Fraction(1), Fraction(0), Fraction(1, 5**116)),
    ]
    rows: list[tuple[tuple[int, Fraction], ...]] = [((0, scale), (1, 4 * scale)) for scale, _, _ in charts]
    rows.append(((0, Fraction(1, 16)), (1, Fraction(1, 8))))
    lower = [lo for _, lo, _ in charts] + [Fraction(0)]
    upper = [lo + capacity for _, lo, capacity in charts] + [1 - start]
    frontier = sampling._chart_family_frontier_data(rows, lower, upper)
    assert frontier is not None and len(frontier.weights) == 3
    assert sampling._try_capped_chart_family_counts(rows, [1, 1], lower, upper, Fraction(1, 10**8), 10**10) == (
        True,
        [199_783_945, 392_557_382],
    )


@pytest.mark.parametrize(("floor_bits", "tail_power"), [(65_536, 180), (65_536, 41_349), (524_288, 180)])
def test_chart_family_certifies_a_wide_support_after_the_short_cancellation_probe(monkeypatch, floor_bits, tail_power):
    floor = Fraction(1, 2**floor_bits)
    start = Fraction(1, 4)
    prefix = Fraction(130, 1024)
    minimum = Fraction(3, 16) + Fraction(1, 3**170) if floor_bits == 524_288 else Fraction(0)
    charts = [(2 + Fraction(i, 512), Fraction(0), Fraction(1, 1024)) for i in range(130)]
    prefix_moment = sum(scale * capacity for scale, _, capacity in charts)
    charts.extend(
        [
            (Fraction(1), floor, start - prefix - floor),
            (Fraction(3, 4), Fraction(0), Fraction(3, 4) + Fraction(1, 3**tail_power)),
        ]
    )
    center = (max(prefix, minimum) + start) / 2
    difference = 3 * (prefix_moment + center - prefix) / (1 - center)
    repeat = 30
    rows = [tuple((i, scale * cost) for i, cost in enumerate((1, 4) * repeat)) for scale, _, _ in charts]
    rows.append(tuple(enumerate(((5 + difference) / 2, (5 - difference) / 2) * repeat)))
    lower = [lo for _, lo, _ in charts] + [Fraction(0)]
    upper = [lo + capacity for _, lo, capacity in charts] + [1 - minimum]

    def unreachable(*args, **kwargs):
        pytest.fail("the guarded absolute curve should certify the optimum before separation")

    monkeypatch.setattr(sampling, "_minimum_separated_box_counts", unreachable)
    expected = 10**100
    target = 5 * repeat * (prefix_moment + 1 - prefix) / expected
    assert sampling._minimum_overlapping_box_chart_counts(
        rows, [1] * (2 * repeat), lower, upper, target, 2 * repeat * (expected - 1), unrestricted=False
    ) == [expected] * (2 * repeat)


@pytest.mark.parametrize(("bits", "fits"), [(30_000, False), (35_000, False), (63_000, False), (100_000, True)])
def test_chart_family_guarded_cancellation_accounts_for_mass_and_moment_payload(monkeypatch, bits, fits):
    floor = Fraction(1, 2**512)
    step = Fraction(1, 1024)
    charts = [
        *[(Fraction(2), Fraction(0), step)] * 40,
        (Fraction(1), floor, Fraction(1, 4) - 40 * step - floor),
    ]
    changes = [(scale, capacity) for scale, _, capacity in charts]
    budget = sampling._chart_family_capacity_budget(changes, 1)
    monkeypatch.setattr(sampling, "_CHART_FAMILY_SCALED_FRONTIER_BITS", bits)
    monkeypatch.setattr(sampling, "_CHART_FAMILY_CANCELLATION_BIT_BUDGET", 0)
    result, _ = sampling._chart_family_absolute_curve(charts, changes, True, budget, late_cancellation=True)
    assert (result is not None) == fits


def test_chart_family_guarded_scan_checks_work_and_actual_cancellation(monkeypatch):
    floor = Fraction(1, 2**512)
    step = Fraction(1, 1024)
    changes = [(Fraction(2), step)] * 40
    capacity = Fraction(1, 4) - 40 * step - floor
    budget = sampling._chart_family_capacity_budget([*changes, (Fraction(1), capacity)], 1)
    assert sampling._chart_family_guarded_absolute_masses(changes, floor, budget) == (None, None)

    changes.append((Fraction(1), capacity))
    masses, remaining = sampling._chart_family_guarded_absolute_masses(changes, floor, budget)
    assert masses is not None and masses[-1] == Fraction(1, 4)
    assert remaining is not None and remaining > 0
    monkeypatch.setattr(sampling, "_CHART_FAMILY_GRID_COMPARISON_WORK", 256)
    assert sampling._chart_family_guarded_absolute_masses(changes, floor, budget) == (None, None)


def test_chart_family_guarded_scan_rejects_oversized_temporary_before_addition(monkeypatch):
    class UnaddedFloor(Fraction):
        def __add__(self, other):
            pytest.fail("the unreduced numerator and denominator exceed the temporary limit")

    floor = UnaddedFloor(1, 2**4000)
    changes = [(Fraction(1), Fraction(1, 2**6000 - 1))]
    budget = sampling._chart_family_capacity_budget(changes, 1)
    monkeypatch.setattr(sampling, "_CHART_FAMILY_SCALED_FRONTIER_BITS", 10_000)
    assert sampling._chart_family_guarded_absolute_masses(changes, floor, budget) == (None, None)


def test_chart_family_stops_a_guarded_prefix_stream_after_a_refused_addition(monkeypatch):
    floor = Fraction(1, 2**4096)
    changes = [(Fraction(1), Fraction(1, 3**258)), (Fraction(1), Fraction(1, 4))]
    budget = sampling._chart_family_capacity_budget(changes, 1)
    monkeypatch.setattr(sampling, "_CHART_FAMILY_GRID_COMPARISON_WORK", 0)
    assert list(sampling._chart_family_bounded_prefixes(changes, floor)) == [None]
    with patch.object(sampling, "_chart_family_bounded_addition", wraps=sampling._chart_family_bounded_addition) as add:
        assert sampling._chart_family_guarded_absolute_masses(changes, floor, budget) == (None, None)
    add.assert_called_once_with(floor, changes[0][1], 0)


def test_chart_family_guarded_scan_charges_the_starting_floor_before_additions(monkeypatch):
    floor = Fraction(1, 2**4096)
    changes = [(Fraction(1), Fraction(1, 4) - floor)]
    budget = sampling._chart_family_capacity_budget(changes, 1)
    monkeypatch.setattr(sampling, "_CHART_FAMILY_SCALED_FRONTIER_BITS", 4096)
    with patch.object(sampling, "_chart_family_bounded_prefixes") as prefixes:
        assert sampling._chart_family_guarded_absolute_masses(changes, floor, budget) == (None, None)
    prefixes.assert_not_called()


@pytest.mark.parametrize("denominator", [2**512, 2**512 - 1])
def test_chart_family_aligned_addition_respects_the_temporary_payload_cap(monkeypatch, denominator):
    left = Fraction(denominator - 1, denominator)
    right = Fraction(1, denominator)
    add = (
        sampling._chart_family_guarded_dyadic_sum
        if denominator % 2 == 0
        else sampling._chart_family_guarded_shared_denominator_sum
    )
    work = 1000
    projected = 1 + left.numerator.bit_length() + denominator.bit_length()
    monkeypatch.setattr(sampling, "_CHART_FAMILY_SCALED_FRONTIER_BITS", projected)
    assert add(left, right, work)[0] == 1
    monkeypatch.setattr(sampling, "_CHART_FAMILY_SCALED_FRONTIER_BITS", projected - 1)
    assert add(left, right, work) == (None, work)


@pytest.mark.parametrize(
    ("left", "right"),
    [
        (Fraction(2**90 - 1, 2**90), Fraction(1, 2**90)),
        (Fraction(3, 2**80), Fraction(1, 2**81)),
        (Fraction(-3, 2**80), Fraction(3, 2**80)),
    ],
)
def test_chart_family_guarded_dyadic_sum_handles_alignment_carry_and_zero(left, right):
    result, remaining = sampling._chart_family_guarded_dyadic_sum(left, right, 100)
    assert result == left + right
    assert 0 <= remaining < 100


def test_chart_family_guarded_scan_uses_a_provably_cheaper_dyadic_plan_before_exhaustion(monkeypatch):
    floor, step = Fraction(1, 2**4900), Fraction(1, 2**3200)
    start = Fraction(1, 4)
    count = 36
    tail = Fraction(1, 3**174)
    changes = [(Fraction(2), step)] * count + [
        (Fraction(1), start - count * step - floor),
        (Fraction(1, 2), tail),
    ]
    budget = sampling._chart_family_capacity_budget(changes, 1)
    monkeypatch.setattr(sampling, "_CHART_FAMILY_GRID_COMPARISON_WORK", 100_000)
    masses, remaining = sampling._chart_family_guarded_absolute_masses(changes, floor, budget)
    assert masses == [*(floor + i * step for i in range(count + 1)), start, start + tail]
    assert remaining is not None and remaining > 0


def test_chart_family_guarded_dyadic_sum_reserves_remaining_normalization_work(monkeypatch):
    denominator = 1 << 64_000
    left, right = Fraction(denominator // 2 + 1, denominator), Fraction(1, denominator)

    def unexpected(*args):
        pytest.fail("the canonical Fraction construction does not fit the remaining work")

    monkeypatch.setattr(sampling, "Fraction", unexpected)
    result, remaining = sampling._chart_family_guarded_dyadic_sum(left, right, 10_000)
    assert result is None and remaining < 0


def test_chart_family_certifies_after_a_guarded_dyadic_addition_cancels_a_wide_floor(monkeypatch):
    floor = Fraction(1, 2**1_600_000)
    tiny, step = Fraction(1, 3**170), Fraction(1, 1024)
    charts = [
        (Fraction(3), floor, Fraction(1, 4) - floor),
        (Fraction(2), Fraction(0), Fraction(1, 8) - tiny),
        (Fraction(2), Fraction(0), tiny),
        *[(Fraction(1), Fraction(0), step)] * 30,
        (Fraction(1, 2), Fraction(0), Fraction(1, 8) + floor),
    ]
    start = Fraction(3, 8)
    center = start + 15 * step
    difference = 3 * (1 + center - start) / (1 - center)
    repeat = 30
    rows = [tuple((i, scale * cost) for i, cost in enumerate((1, 4) * repeat)) for scale, _, _ in charts]
    rows.append(tuple(enumerate(((5 + difference) / 2, (5 - difference) / 2) * repeat)))
    lower = [lo for _, lo, _ in charts] + [Fraction(0)]
    upper = [lo + cap for _, lo, cap in charts] + [Fraction(1)]
    count = 10**100
    target = 5 * repeat * (2 - start) / count

    def unexpected(*args, **kwargs):
        pytest.fail("cancelling the denominator only requires aligned integer addition")

    monkeypatch.setattr(sampling, "_minimum_separated_box_counts", unexpected)
    assert sampling._minimum_overlapping_box_chart_counts(
        rows, [1] * (2 * repeat), lower, upper, target, 2 * repeat * (count - 1), unrestricted=False
    ) == [count] * (2 * repeat)


def test_chart_family_guarded_scan_cancels_a_wide_shared_odd_denominator(monkeypatch):
    factor = 2**65_537 + 1
    denominator = 3 * factor
    floor = Fraction(1, denominator)
    capacity = Fraction(factor - 1, denominator)
    assert floor.denominator == capacity.denominator
    changes = [(Fraction(1), capacity)]
    budget = sampling._chart_family_capacity_budget(changes, 1)
    monkeypatch.setattr(sampling, "_CHART_FAMILY_GRID_COMPARISON_WORK", 500_000)
    result, remaining = sampling._chart_family_guarded_absolute_masses(changes, floor, budget)
    assert result == [floor, Fraction(1, 3)]
    assert remaining is not None and remaining > 0


def test_chart_family_shared_denominator_sum_rejects_an_unaffordable_reduction(monkeypatch):
    denominator = 2**4096 - 1
    random = Random(632)
    left = Fraction(1, denominator)
    right = Fraction(random.getrandbits(4095) | (1 << 4094), denominator)
    while right.denominator != denominator:
        right = Fraction(random.getrandbits(4095) | (1 << 4094), denominator)

    def unexpected(*args):
        pytest.fail("the shared-grid Euclidean reduction exhausted the allowance")

    monkeypatch.setattr(sampling, "Fraction", unexpected)
    assert sampling._chart_family_guarded_shared_denominator_sum(left, right, 1000) == (None, 0)


def test_chart_family_shared_denominator_sum_meters_exact_cancellation():
    left = Fraction(1, 2**512 - 1)
    add = sampling._chart_family_guarded_shared_denominator_sum
    assert add(left, -left, 15) == (None, -1)
    assert add(left, -left, 16) == (Fraction(0), 0)


def test_chart_family_canceled_mass_still_checks_the_starting_moment():
    floor = Fraction(1, 2**512)
    changes = [(Fraction(1, 3**330), Fraction(1, 4) - 2 * floor)]
    scale, capacity = changes[0]
    charts = [(scale, floor, capacity), (Fraction(1, 5**225), floor, Fraction(0))]
    build = sampling._chart_family_absolute_curve
    assert build(charts, changes, True, None) == (None, False)
    result, retry = build(charts, changes, False, None)
    assert result is not None and not retry
    assert result.curve[0] == [2 * floor, Fraction(1, 4)]
    assert result.curve[1] == [result.fixed_moment, result.fixed_moment + scale * capacity]


def test_chart_family_reserves_the_combined_moment_product_payload():
    changes = [(Fraction(3, 2), Fraction(1, 4))]
    starting_moment = Fraction(1, 8)
    moments = sampling._chart_family_absolute_moments
    assert moments(changes, starting_moment, 1, None, 16) == [Fraction(1, 2)]
    assert moments(changes, starting_moment, 1, None, 12) is None


def test_chart_family_certifies_with_a_dyadic_cutoff_and_distinct_profiles(monkeypatch):
    floor = Fraction(1, 2**1_048_576)
    start, step = Fraction(1, 4), Fraction(1, 1024)
    minimum = start + Fraction(1, 2**16_384)
    left_tail, right_tail = Fraction(1, 16) + Fraction(1, 3**170), Fraction(1, 5**116)
    n = 150
    charts = [(3 + Fraction(2 * i - (n - 1), 1024), Fraction(0), step) for i in range(n)]
    moment = sum(scale * cap for scale, _, cap in charts) + 2 * (start - n * step)
    charts.extend(
        [
            (Fraction(2), floor, start - n * step - floor),
            (Fraction(1), Fraction(0), left_tail),
            (Fraction(1, 2), Fraction(0), right_tail),
        ]
    )
    center = (minimum + start + left_tail) / 2
    difference = 3 * (moment + center - start) / (1 - center)
    repeat = 10
    rows = [tuple((i, scale * cost) for i, cost in enumerate((1, 4) * repeat)) for scale, _, _ in charts]
    rows.append(tuple(enumerate(((5 + difference) / 2, (5 - difference) / 2) * repeat)))
    assert len(set(rows)) == len(rows)
    lower = [lo for _, lo, _ in charts] + [Fraction(0)]
    upper = [lo + cap for _, lo, cap in charts] + [1 - minimum]
    count = 10**100
    target = 5 * repeat * (moment + 1 - start) / count

    def unexpected(*args, **kwargs):
        pytest.fail("the dyadic cutoff can be scanned with bounded shifts")

    monkeypatch.setattr(sampling, "_minimum_separated_box_counts", unexpected)
    assert sampling._minimum_overlapping_box_chart_counts(
        rows, [1] * (2 * repeat), lower, upper, target, 2 * repeat * (count - 1), unrestricted=False
    ) == [count] * (2 * repeat)


def test_chart_family_certifies_after_repeated_prefixes_share_a_mixed_cutoff(monkeypatch):
    floor = Fraction(1, 2**524_288)
    start, prefix = Fraction(1, 4), Fraction(130, 1024)
    minimum = Fraction(3, 16) + Fraction(1, 3**45_000)
    charts = [(2 + Fraction(i, 512), Fraction(0), Fraction(1, 1024)) for i in range(130)]
    moment = sum(scale * cap for scale, _, cap in charts)
    charts.extend(
        [
            (Fraction(1), floor, start - prefix - floor),
            (Fraction(3, 4), Fraction(0), Fraction(3, 4) + Fraction(1, 3**180)),
        ]
    )
    center = Fraction(7, 32)
    difference = 3 * (moment + center - prefix) / (1 - center)
    repeat = 30
    rows = [tuple((i, scale * cost) for i, cost in enumerate((1, 4) * repeat)) for scale, _, _ in charts]
    rows.append(tuple(enumerate(((5 + difference) / 2, (5 - difference) / 2) * repeat)))
    lower = [lo for _, lo, _ in charts] + [Fraction(0)]
    upper = [lo + cap for _, lo, cap in charts] + [1 - minimum]
    count = 10**100
    target = 5 * repeat * (moment + 1 - prefix) / count

    def unexpected(*args, **kwargs):
        pytest.fail("the repeated grid needs only one cutoff conversion")

    monkeypatch.setattr(sampling, "_minimum_separated_box_counts", unexpected)
    assert sampling._minimum_overlapping_box_chart_counts(
        rows, [1] * (2 * repeat), lower, upper, target, 2 * repeat * (count - 1), unrestricted=False
    ) == [count] * (2 * repeat)


def test_chart_family_certifies_a_wide_prefix_with_many_small_suffix_knots(monkeypatch):
    floor = Fraction(1, 2**640_000)
    start, step = Fraction(1, 4), Fraction(1, 1024)
    prefix = 16 * step
    charts = [(2 + Fraction(i, 512), Fraction(0), step) for i in range(16)]
    moment = sum(scale * cap for scale, _, cap in charts) + start - prefix
    largest_suffix_scale = Fraction(1, 2) + Fraction(114, 512)
    center = start + step / 2
    difference = 3 * (moment + largest_suffix_scale * (center - start)) / (1 - center)
    charts.append((Fraction(1), floor, start - prefix - floor))
    charts.extend((Fraction(1, 2) + Fraction(i, 512), Fraction(0), step) for i in range(115))
    charts.append((Fraction(1, 4), Fraction(0), Fraction(1, 3**180)))
    repeat = 60
    rows = [tuple((i, scale * cost) for i, cost in enumerate((1, 4) * repeat)) for scale, _, _ in charts]
    rows.append(
        tuple(enumerate(((5 * largest_suffix_scale + difference) / 2, (5 * largest_suffix_scale - difference) / 2) * repeat))
    )
    lower = [lo for _, lo, _ in charts] + [Fraction(23, 32)]
    upper = [lo + cap for _, lo, cap in charts] + [1 - floor]
    count = 10**100
    target = 5 * repeat * (moment + largest_suffix_scale * (1 - start)) / count

    def unexpected(*args, **kwargs):
        pytest.fail("the canonical masses and moments fit the guarded branch")

    monkeypatch.setattr(sampling, "_minimum_separated_box_counts", unexpected)
    assert sampling._minimum_overlapping_box_chart_counts(
        rows, [1] * (2 * repeat), lower, upper, target, 2 * repeat * (count - 1), unrestricted=False
    ) == [count] * (2 * repeat)


def test_chart_family_guarded_cancellation_bounds_fixed_products_before_they_cancel(monkeypatch):
    formed: list[int] = []

    class ObservedScale(Fraction):
        def __mul__(self, other):
            formed.append(self.denominator.bit_length())
            return super().__mul__(other)

    floor = Fraction(1, 2**512)
    step = Fraction(1, 1024)
    denominator = 2**200_000 - 1
    charts = [
        (ObservedScale(1, denominator), Fraction(1, 8), Fraction(0)),
        (ObservedScale(denominator - 1, denominator), Fraction(1, 8), Fraction(0)),
        *[(Fraction(2), Fraction(0), step)] * 40,
        (Fraction(1), floor, Fraction(1, 4) - 40 * step - floor),
    ]
    changes = [(scale, capacity) for scale, _, capacity in charts if capacity]
    budget = sampling._chart_family_capacity_budget(changes, 1)
    monkeypatch.setattr(sampling, "_CHART_FAMILY_CANCELLATION_BIT_BUDGET", 0)
    monkeypatch.setattr(sampling, "_CHART_FAMILY_SCALED_FRONTIER_BITS", 100_000)
    result, _ = sampling._chart_family_absolute_curve(charts, changes, True, budget, late_cancellation=True)
    assert result is None and not formed

    monkeypatch.setattr(sampling, "_CHART_FAMILY_SCALED_FRONTIER_BITS", 1_000_000)
    result, _ = sampling._chart_family_absolute_curve(charts, changes, True, budget, late_cancellation=True)
    assert result is not None and result.fixed_moment == Fraction(1, 8) + floor
    assert formed == [200_000, 200_000]


def test_chart_family_moment_refusal_does_not_replay_the_absolute_curve(monkeypatch):
    floor = Fraction(1, 2**8192)
    charts = [(Fraction(4), floor, Fraction(1, 4) - floor)]
    charts.extend([(Fraction(2), Fraction(0), Fraction(1, 8192))] * 4000)
    charts.extend((1 + Fraction(1, den), Fraction(0), Fraction(1, 8192)) for den in (3**5170, 5**3500))
    original = sampling._chart_family_absolute_masses
    probes: list[bool] = []

    def observe(*args, **kwargs):
        probes.append(kwargs["late_cancellation"])
        return original(*args, **kwargs)

    monkeypatch.setattr(sampling, "_chart_family_absolute_masses", observe)
    assert sampling._chart_family_mass_curve_data(charts, True, 1) is None
    assert probes == [False]


def test_chart_family_dyadic_bracket_keeps_exact_predecessors_and_ties(monkeypatch):
    den = 1 << 1024
    floor, previous, following = Fraction(-5, den), Fraction(-3, den), Fraction(-1, den // 2)
    values = [floor, previous, following]
    between = Fraction(-5, 2 * den)
    monkeypatch.setattr(sampling, "_CHART_FAMILY_GRID_COMPARISON_WORK", 150)
    tied = sampling._chart_family_absolute_bracket(iter(values), previous, None, floor)
    assert tied is not None and tied[0] == (previous,)
    bracket = sampling._chart_family_absolute_bracket(iter(values), between, None, floor)
    assert bracket is not None and bracket[0] == (previous, following)


@pytest.mark.parametrize(("denominator", "quotient", "exact"), [(6, -4, True), (8, -6, False)])
def test_chart_family_cutoff_conversion_preserves_signed_floor_and_ties(denominator, quotient, exact):
    converted = sampling._chart_family_cutoff_at_denominator(Fraction(-2, 3), denominator, 100)
    assert converted is not None and converted[:2] == (quotient, exact)
    assert sampling._chart_family_cutoff_at_denominator(Fraction(-2, 3), denominator, 0) is None


def test_chart_family_cutoff_conversion_reserves_the_unreduced_payload(monkeypatch):
    convert = sampling._chart_family_cutoff_at_denominator
    minimum, denominator = Fraction(3, 17), 2**1024
    assert convert(minimum, denominator, 100_000) is not None
    monkeypatch.setattr(sampling, "_CHART_FAMILY_SCALED_FRONTIER_BITS", 1024)
    assert convert(minimum, denominator, 100_000) is None


def test_chart_family_cached_cutoff_still_charges_for_each_comparison():
    minimum, mass = Fraction(1, 3), Fraction(5, 16)
    converted = sampling._chart_family_cutoff_at_denominator(minimum, mass.denominator, 100)
    assert converted is not None
    quotient, exact, _ = converted
    cached = {mass.denominator: (quotient, exact)}
    compare = sampling._chart_family_bracket_order
    assert compare(mass, minimum, 1, False, True, cached, 2) == (-1, 0)
    assert compare(mass, minimum, 1, False, True, cached, 1) == (None, -1)


def test_chart_family_bracket_reuses_a_negative_cutoff_on_the_same_grid(monkeypatch):
    denominator = 1 << 8192
    minimum = Fraction(-1, (1 << 1023) + 1)
    quotient, remainder = divmod(minimum.numerator * denominator, minimum.denominator)
    assert remainder and quotient % 2
    values = [Fraction(quotient + i, denominator) for i in range(-14, 3, 2)]
    monkeypatch.setattr(sampling, "_CHART_FAMILY_GRID_COMPARISON_WORK", 12_000)
    with patch.object(
        sampling, "_chart_family_cutoff_at_denominator", wraps=sampling._chart_family_cutoff_at_denominator
    ) as convert:
        bracket = sampling._chart_family_absolute_bracket(iter(values), minimum, None, values[0])
    assert bracket is not None and bracket[0] == tuple(values[-2:])
    convert.assert_called_once()


def test_chart_family_bracket_meters_exact_prefix_comparisons(monkeypatch):
    floor = Fraction(1, 2**1024)
    minimum = Fraction(3, 16) + Fraction(1, 3**170)
    masses = [floor, floor + Fraction(1, 8), Fraction(1, 4)]
    result = sampling._chart_family_absolute_bracket(iter(masses), minimum, None, floor)
    assert result is not None and result[0] == tuple(masses[1:])
    monkeypatch.setattr(sampling, "_CHART_FAMILY_GRID_COMPARISON_WORK", 200)
    assert sampling._chart_family_absolute_bracket(iter(masses), minimum, None, floor) is None


@pytest.mark.parametrize(("prefix_budget", "expected_probes"), [(1 << 20, [False]), (0, [False, True])])
def test_chart_family_does_not_retry_after_completing_a_noncancelling_scan(monkeypatch, prefix_budget, expected_probes):
    denominator = 2**4096
    charts = [(Fraction(3), Fraction(1, denominator), Fraction(0))]
    charts.extend([(Fraction(3), Fraction(0), Fraction(2, denominator))] * 1000)
    charts.extend((Fraction(1, den), Fraction(0), Fraction(2, denominator)) for den in (3**190, 5**130))
    original = sampling._chart_family_absolute_masses
    probes: list[bool] = []

    def observe(*args, **kwargs):
        probes.append(kwargs["late_cancellation"])
        return original(*args, **kwargs)

    def unexpected(*args, **kwargs):
        pytest.fail("a full scan already ruled out cancellation")

    monkeypatch.setattr(sampling, "_CHART_FAMILY_PREFIX_BIT_BUDGET", prefix_budget)
    monkeypatch.setattr(sampling, "_chart_family_absolute_masses", observe)
    monkeypatch.setattr(sampling, "_chart_family_guarded_absolute_masses", unexpected)
    assert sampling._chart_family_mass_curve_data(charts, True, 1) is None
    assert probes == expected_probes


def test_chart_family_window_skips_a_fixed_family_with_a_wide_floor(monkeypatch):
    fixed = [(Fraction(1), Fraction(1, 2**1000), Fraction(0))]
    other = [(Fraction(1), Fraction(0), Fraction(1, 2))]

    def unexpected(*args):
        pytest.fail("an absolute cutoff cannot affect a family with no optional capacity")

    with monkeypatch.context() as ctx:
        ctx.setattr(sampling, "_chart_family_starting_sum", unexpected)
        assert sampling._chart_family_absolute_minimum(fixed, other, ()) is None

    charts = [*fixed, (Fraction(1), Fraction(0), Fraction(1, 2))]
    assert sampling._chart_family_absolute_minimum(charts, other, ()) == Fraction(1, 2)


def test_chart_family_window_checks_combined_cost_after_individually_valid_sums(monkeypatch):
    floor = Fraction(1, 2**512)
    other_cap, zero_floor = Fraction(1, 3**325), Fraction(1, 5**207)
    charts = [(Fraction(1), floor, Fraction(1, 4))]
    other = [(Fraction(1), Fraction(0), other_cap)]
    minimum = sampling._chart_family_absolute_minimum
    assert minimum(charts, other, (zero_floor,)) == 1 - zero_floor - other_cap
    monkeypatch.setattr(sampling, "_CHART_FAMILY_GRID_COMPARISON_WORK", 100)
    assert minimum(charts, other, (zero_floor,)) is None


def test_chart_family_window_bounds_unrelated_wide_denominators(monkeypatch):
    starting_sum = sampling._chart_family_starting_sum

    def guarded_sum(terms, check):
        assert check
        return starting_sum(terms, check)

    monkeypatch.setattr(sampling, "_chart_family_starting_sum", guarded_sum)
    primes = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47)
    capacities = [Fraction(1, prime**16_384) for prime in primes]
    charts = [(Fraction(1), Fraction(1, 2**512), Fraction(1, 2))]
    other = [(Fraction(1), Fraction(0), capacity) for capacity in capacities]
    assert sampling._chart_family_absolute_minimum(charts, other, ()) is None
    assert sampling._chart_family_absolute_minimum(charts, (), capacities) is None
    assert sampling._chart_family_absolute_minimum(charts, [(Fraction(1), Fraction(0), Fraction(1, 2))], ()) == Fraction(1, 2)


def test_chart_family_exempts_the_fixed_floor_from_capacity_growth_limits():
    binary, ternary = Fraction(1, 2**300), Fraction(1, 3**190)
    charts = [
        (Fraction(2), binary + ternary, Fraction(1, 2) - binary),
        (Fraction(2), Fraction(0), Fraction(1, 4) - ternary),
        *((1 + Fraction(i, 128), Fraction(0), Fraction(1, 1024)) for i in range(31)),
    ]
    uncut = sampling._chart_family_mass_curve(charts, True)
    assert uncut is not None and uncut[0][0] == binary + ternary
    rows: list[tuple[tuple[int, Fraction], ...]] = [((0, scale), (1, 4 * scale)) for scale, _, _ in charts]
    rows.append(((0, Fraction(1, 16)), (1, Fraction(1, 8))))
    lower = [lo for _, lo, _ in charts] + [Fraction(0)]
    upper = [lo + capacity for _, lo, capacity in charts] + [Fraction(1, 4)]
    frontier = sampling._chart_family_frontier_data(rows, lower, upper)
    assert frontier is not None and len(frontier.weights) == 32
    assert sampling._try_capped_chart_family_counts(rows, [1, 1], lower, upper, Fraction(1, 10**8), 10**10) == (
        True,
        [463_578_796, 925_098_419],
    )


def test_chart_family_late_probe_preserves_an_affordable_suffix_after_early_cancellation(monkeypatch):
    floor = Fraction(1, 2**512)
    start, step = Fraction(1, 4), Fraction(1, 1024)
    changes = [(Fraction(2), start - floor), *[(Fraction(1), step)] * 50]
    budget = sampling._chart_family_capacity_budget(changes, 1)
    monkeypatch.setattr(sampling, "_CHART_FAMILY_GRID_COMPARISON_WORK", 80)
    assert sampling._chart_family_guarded_absolute_masses(changes, floor, budget) == (None, None)
    assert sampling._chart_family_absolute_masses(changes, floor, budget, late_cancellation=True) == (
        [floor, *(start + i * step for i in range(51))],
        False,
    )


def test_chart_family_late_probe_checks_work_before_adding_unrelated_wide_mass():
    class UnaddedFloor(Fraction):
        def __add__(self, other):
            pytest.fail("the late probe cannot afford the first cross-grid addition")

    floor = UnaddedFloor(1, (1 << 2_200_000) - 17)
    changes = [(Fraction(1), Fraction(1, (1 << 2_200_000) - (1 << 1_100_000) - 1))]
    budget = sampling._chart_family_capacity_budget(changes, 1)
    assert floor.denominator.bit_length() < sampling._CHART_FAMILY_CANCELLATION_BIT_BUDGET
    assert sampling._chart_family_absolute_masses(changes, floor, budget, late_cancellation=True) == (None, False)


def test_chart_family_late_probe_keeps_metering_when_given_a_window_hint():
    floor = Fraction(1, (1 << 131_072) - 1)
    visited = 0

    class ObservedChanges(list[tuple[Fraction, Fraction]]):
        def __iter__(self):
            nonlocal visited
            for value in super().__iter__():
                visited += 1
                yield value

    changes = ObservedChanges([(Fraction(2), Fraction(1, 1024))] * 240)
    guard = 131_328, (1, 0)
    assert sampling._chart_family_absolute_masses(changes, floor, guard, late_cancellation=True) == (None, True)
    expected = visited
    visited = 0
    assert sampling._chart_family_absolute_masses(
        changes, floor, guard, late_cancellation=True, minimum_absolute=Fraction(1, 2)
    ) == (None, True)
    assert visited == expected == 63


def test_chart_family_keeps_feasible_knots_after_a_bounded_wide_prefix(monkeypatch):
    floor = Fraction(1, 2**65_536)
    start = Fraction(33, 128)
    tail = Fraction(1, 3**170)
    charts = [(Fraction(18 - i), Fraction(0), Fraction(1, 64)) for i in range(16)]
    charts.append((Fraction(2), floor, Fraction(1, 128) - floor))
    charts.extend((1 + Fraction(i, 4096), Fraction(0), tail) for i in range(40))

    curve = sampling._chart_family_mass_curve(charts, True)
    assert curve is not None
    assert curve[0][0] == floor
    assert curve[0][17:] == [start + i * tail for i in range(41)]

    rows = [((0, scale), (1, 2 * scale)) for scale, _, _ in charts]
    rows.append(((0, Fraction(2)), (1, Fraction(1))))
    lower = [lo for _, lo, _ in charts] + [Fraction(0)]
    upper = [lo + capacity for _, lo, capacity in charts] + [1 - start]
    frontier = sampling._chart_family_frontier_data(rows, lower, upper)
    assert frontier is not None
    assert [weight.knot.first_mass(frontier.available) for weight in frontier.weights.values()] == curve[0][17:]

    monkeypatch.setattr(sampling, "_CHART_FAMILY_CANCELLATION_BIT_BUDGET", 1 << 20)
    changes = [(scale, capacity) for scale, _, capacity in sorted(charts, reverse=True)]
    budget = sampling._chart_family_capacity_budget(changes, 1)
    assert sampling._chart_family_absolute_masses(changes, floor, budget, late_cancellation=True) == (None, True)
    with patch.object(
        sampling, "_chart_family_guarded_absolute_masses", wraps=sampling._chart_family_guarded_absolute_masses
    ) as guarded:
        assert sampling._chart_family_mass_curve(charts, True) == curve
    guarded.assert_called_once()


@pytest.mark.parametrize("reverse", [False, True])
def test_chart_family_frontier_keeps_a_narrow_reflected_grid_and_exact_compact_cuts(reverse):
    count = 80
    floor = Fraction(1, 2**10_000)
    first, second = (3, 18, 4, 0), (0, 4, 18, 3)
    rows = [tuple((i, Fraction(cost)) for i, cost in enumerate(first) if cost)]
    rows.extend(tuple((i, Fraction(scale * cost)) for i, cost in enumerate(second) if cost) for scale in range(1, count + 1))
    lower = [floor, *[Fraction(0)] * count]
    upper = [floor + Fraction(3, 4), *[Fraction(1, 2 * count)] * count]
    if reverse:
        rows.reverse()
        lower.reverse()
        upper.reverse()

    frontier = sampling._chart_family_frontier_data(rows, lower, upper)
    assert frontier is not None
    directions, weights, available = frontier.directions, frontier.weights, frontier.available
    expected = [Fraction(i, 2 * count) for i in range(count, 3 * count // 2 + 1)]
    expected.append(Fraction(3, 4) + floor)
    if reverse:
        expected = [1 - mass for mass in reversed(expected)]
    masses = [weight.knot.first_mass(available) for weight in weights.values()]
    assert masses == expected
    assert sum(mass.denominator.bit_length() > 256 for mass in masses) == 1

    def risk(profile):
        return sum((cost for _, cost in profile), Fraction(0))

    worst = max(map(risk, weights))
    active = [profile for profile in weights if risk(profile) == worst]
    assert len(active) == 2
    cuts = tuple(sampling._chart_family_compact_cuts(active, frontier, risk(directions[0]), risk(directions[1]), worst, 4))

    def profile(first_mass):
        # The second family is filled at first_mass=1/2 and loses only
        # its smallest scale over the tied interval.
        second_moment = Fraction(count + 1, 4) - (first_mass - Fraction(1, 2))
        return tuple((i, first_mass * a + second_moment * b) for i, (a, b) in enumerate(zip(first, second, strict=True)))

    grid = 1 << 130
    tied_masses = [weights[profile].knot.first_mass(available) for profile in active]
    rounded = Fraction(sum(mass * grid // 1 for mass in tied_masses), len(tied_masses) * grid)
    if reverse:
        rounded = 1 - rounded
    assert cuts == (
        profile(Fraction(1, 2)),
        profile(Fraction(1, 2) + Fraction(1, 4 * count)),
        profile(rounded),
    )


def test_chart_family_reflection_shift_uses_only_feasible_knots():
    count = 24
    tiny = Fraction(1, 2**10_000)
    mandatory = [tiny, Fraction(1, 8) - tiny / 2]
    rows = [((0, Fraction(1)), (1, Fraction(2))), ((0, Fraction(2)), (1, Fraction(4)))]
    rows.extend(((0, Fraction(i)), (1, Fraction(2 * i))) for i in range(3, count + 3))
    rows.extend(((0, Fraction(2 * i)), (1, Fraction(i))) for i in range(1, 2 * count + 1))
    lower = [*mandatory, *[Fraction(0)] * (3 * count)]
    first_capacity, second_capacity = Fraction(3, 8), Fraction(1, 2)
    upper = [*mandatory, *[first_capacity / count] * count, *[second_capacity / (2 * count)] * (2 * count)]

    frontier = sampling._chart_family_frontier_data(rows, lower, upper)
    assert frontier is not None
    masses = [weight.knot.first_mass(frontier.available) for weight in frontier.weights.values()]
    assert masses == [first_capacity - tiny / 2, first_capacity]


def test_chart_family_reflection_shift_keeps_interpolation_endpoints():
    floor = Fraction(1, 2**10_000)
    masses = [Fraction(i, 4) for i in range(5)]
    moments = [2 * mass for mass in masses]
    slopes = [Fraction(2)] * 4
    other_masses = [Fraction(i, 100) for i in range(26)]
    other = other_masses, other_masses, [Fraction(1)] * 25
    available = Fraction(13, 16) - floor
    curve, shifted = sampling._chart_family_reflection_shift(
        (masses, moments, slopes), other, [(Fraction(1), floor, Fraction(0))], available, True
    )
    assert shifted == Fraction(13, 16)
    assert curve[0] == [mass + floor for mass in masses[2:]]
    assert sampling._chart_family_moment(curve, shifted) == 2 * available
    assert sampling._chart_family_moment(curve, shifted - other_masses[-1]) == 2 * (available - other_masses[-1])


@pytest.mark.parametrize("budget", [29_996, 30_000, 30_003])
def test_chart_family_reflection_shift_bounds_retained_grid_copies(monkeypatch, budget):
    floor = Fraction(1, 2**10_000)
    available = 1 - floor
    masses = [Fraction(0), Fraction(1, 4), Fraction(1, 2)]
    curve = masses, masses, [Fraction(1)] * 2
    other_masses = [Fraction(i, 32) for i in range(33)]
    other = other_masses, other_masses, [Fraction(1)] * 32
    charts = [(Fraction(1), floor, Fraction(0))]
    monkeypatch.setattr(sampling, "_CHART_FAMILY_PREFIX_BIT_BUDGET", budget)
    copy = sampling._chart_family_shifted_masses
    with patch.object(sampling, "_chart_family_shifted_masses", wraps=copy) as copied:
        shifted, shifted_available = sampling._chart_family_reflection_shift(curve, other, charts, available, True)
    assert copied.call_count == (budget >= 29_997)
    if budget < 30_003:
        assert shifted is curve
        assert shifted_available == available
    else:
        assert shifted[0] == [mass + floor for mass in masses]
        assert shifted_available == 1


def test_chart_family_reflection_shift_preserves_cancellation_on_the_original_grid():
    count = 1000
    floor = Fraction(1, 2**40_000)
    first = ((0, Fraction(1)), (1, Fraction(2)))
    rows = [first] + [((0, Fraction(2 * scale)), (1, Fraction(scale))) for scale in range(count + 1, 0, -1)]
    lower = [floor] + [Fraction(0)] * (count + 1)
    upper = [Fraction(3, 4) + floor, Fraction(1, 4) - floor] + [Fraction(1, 2 * count)] * count
    frontier = sampling._chart_family_frontier_data(rows, lower, upper)
    assert frontier is not None
    expected = [Fraction(1, 4) + Fraction(i, 2 * count) for i in range(count + 1)]
    assert [weight.knot.first_mass(frontier.available) for weight in frontier.weights.values()] == expected


def test_chart_family_rounding_compares_wide_shared_grid_remainders_directly(monkeypatch):
    den = 1 << 20_000
    available = Fraction(den - 1, den)
    grid = 1 << 130
    zero = Fraction(0)

    def weight(mass, order):
        return sampling._ChartFamilyWeight(zero, zero, sampling._ChartFamilyKnot(mass, True), order)

    knots = [weight(Fraction(den // 2 + i, den), i) for i in (1, 3, 5)]
    expected = sum((item.knot.first_mass(available) * grid) // 1 for item in knots)
    monkeypatch.setattr(sampling, "_CHART_FAMILY_GRID_COMPARISON_WORK", 0)
    assert sampling._chart_family_grid_total(knots, available, grid) == expected
    assert sampling._chart_family_grid_total([weight(Fraction(1, 3), 0)], available, grid) is None


def test_chart_family_rounding_reduces_shared_factors_on_unequal_grids():
    den = 1 << 131_072
    available = 1 - Fraction(1, den)
    grid = 1 << 130
    zero = Fraction(0)
    knots = [
        sampling._ChartFamilyWeight(zero, zero, sampling._ChartFamilyKnot(Fraction(i, 1024) - Fraction(1, 3 * den), True), i)
        for i in range(1, 200)
    ]
    assert all(weight.knot.mass.denominator == 3 * den for weight in knots)
    expected = sum(weight.knot.first_mass(available) * grid // 1 for weight in knots)
    assert sampling._chart_family_grid_total(knots, available, grid) == expected


def test_chart_family_rounding_reduces_a_repeated_grid_before_spending_its_comparison_budget(monkeypatch):
    den = 1 << 1_048_566
    available = 1 - Fraction(1, den)
    grid = 1 << 130
    zero = Fraction(0)
    knots = [
        sampling._ChartFamilyWeight(zero, zero, sampling._ChartFamilyKnot(Fraction(i, 1024) - Fraction(1, 3 * den), True), i)
        for i in range(1, 4)
    ]
    # The shared power of two is eliminated even without Euclidean work.
    monkeypatch.setattr(sampling, "_CHART_FAMILY_GRID_REDUCTION_WORK", 0)
    expected = sum(grid - i * (grid // 1024) - 1 for i in range(1, 4))
    assert sampling._chart_family_grid_total(knots, available, grid) == expected


def test_chart_family_grid_keeps_wide_history_across_narrow_reflections():
    den = (1 << 1_048_496) - 1
    wide = 3 * den
    available = 1 - Fraction(1, den)
    grid = 1 << 130
    zero = Fraction(0)
    knots: list[sampling._ChartFamilyWeight] = []
    for i in reversed(range(1, 9)):
        center = i * (wide // 17)
        # wide is odd and divisible by 17. This offset makes the
        # wide numerator coprime to both 17 and wide // 17.
        numerator = center - (2 if (center - 1) % 17 == 0 else 1)
        for mass in (Fraction(i, 17), Fraction(numerator, wide)):
            knots.append(sampling._ChartFamilyWeight(zero, zero, sampling._ChartFamilyKnot(mass, True), len(knots)))
        assert knots[-1].knot.mass.denominator == wide

    # Both reflections are below 1 - i / 17 by less than one
    # seventeenth of a grid step, preserving the integer floor.
    expected = 2 * sum((17 - i) * grid // 17 for i in range(1, 9))
    with patch.object(sampling, "_chart_family_grid_cofactors", wraps=sampling._chart_family_grid_cofactors) as reduce:
        assert sampling._chart_family_grid_total(knots, available, grid) == expected
    reduce.assert_called_once()


def test_chart_family_simple_reflections_use_the_ordinary_comparison_path(monkeypatch):
    zero = Fraction(0)
    available = Fraction(7, 9)
    knots = [sampling._ChartFamilyWeight(zero, zero, sampling._ChartFamilyKnot(Fraction(i, 11), True), i) for i in range(1, 4)]

    def unexpected(*args):
        pytest.fail("Small cross-products should use the ordinary comparison allowance")

    monkeypatch.setattr(sampling, "_chart_family_grid_cofactors", unexpected)
    assert sampling._chart_family_grid_total(knots, available, 32) == sum(
        (available - Fraction(i, 11)) * 32 // 1 for i in range(1, 4)
    )


def test_chart_family_rounding_uses_smaller_complement_products_under_the_same_budget(monkeypatch):
    denominator = 1 << 8192
    available = Fraction(3, 4) - Fraction(1, denominator)
    grid = 1 << 130
    zero = Fraction(0)
    knots = [
        sampling._ChartFamilyWeight(
            zero,
            zero,
            sampling._ChartFamilyKnot(Fraction(1, 8) + Fraction(i, 8192) - Fraction(1, denominator + (-1) ** i), True),
            i,
        )
        for i in range(12)
    ]
    expected = sum(weight.knot.first_mass(available) * grid // 1 for weight in knots)
    monkeypatch.setattr(sampling, "_CHART_FAMILY_GRID_COMPARISON_WORK", 12_000)
    assert sampling._chart_family_grid_total(knots, available, grid) == expected
    monkeypatch.setattr(sampling, "_CHART_FAMILY_GRID_COMPARISON_WORK", 1)
    assert sampling._chart_family_grid_total(knots, available, grid) is None


def test_chart_family_rounding_preserves_strict_borrow_with_equal_complements_and_mixed_knots():
    denominator = (1 << 8192) - 13
    available = Fraction(3, 4) - Fraction(1, denominator)
    grid = 1 << 130
    zero = Fraction(0)
    reflected_tie = Fraction(1, 8) - Fraction(1, denominator)
    assert reflected_tie.denominator != available.denominator
    assert (available - reflected_tie) * grid == 5 * grid // 8
    knots = [
        sampling._ChartFamilyKnot(reflected_tie, True),
        sampling._ChartFamilyKnot(Fraction(1, 8) - Fraction(1, denominator - 2), True),
        sampling._ChartFamilyKnot(Fraction(1, denominator - 4), True),
        sampling._ChartFamilyKnot(Fraction(1, 2), True),
        sampling._ChartFamilyKnot(Fraction(3, 7), False),
    ]
    weights = [sampling._ChartFamilyWeight(zero, zero, knot, i) for i, knot in enumerate(knots)]
    expected = [knot.first_mass(available) * grid // 1 for knot in knots]
    for weight, rounded in zip(weights, expected, strict=True):
        assert sampling._chart_family_grid_total([weight], available, grid) == rounded
    assert sampling._chart_family_grid_total(weights, available, grid) == sum(expected)


def test_chart_family_rounding_bounds_factor_search_on_unrelated_wide_grids():
    first = (1 << 2_200_000) - 17
    second = (1 << 2_200_000) - (1 << 1_100_000) - 1
    grid = 1 << 130
    # Choose remainders near one half so neither representation fits.
    first_mass = Fraction(first - pow(2 * grid, -1, first), first)
    second_mass = Fraction(second - pow(2 * grid, -1, second), second)
    mass, available = sorted((first_mass, second_mass))
    zero = Fraction(0)
    knot = sampling._ChartFamilyWeight(zero, zero, sampling._ChartFamilyKnot(mass, True), 0)
    assert sampling._chart_family_grid_total([knot], available, grid) is None


def test_chart_family_frontier_keeps_wide_zero_risk_mass_out_of_stored_knots():
    count = 1024
    floor = Fraction(1, 2**65_536)
    rows = [tuple((i, Fraction(cost)) for i, cost in enumerate((3, 18, 4, 1)))]
    rows.extend(tuple((i, Fraction(count + j, count) * cost) for i, cost in enumerate((1, 4, 18, 3))) for j in range(count))
    rows.append(())
    lower = [*[Fraction(0)] * (count + 1), floor]
    upper = [Fraction(3, 4), *[Fraction(1, count)] * count, floor]
    frontier = sampling._chart_family_frontier_data(rows, lower, upper)
    assert frontier is not None
    assert frontier.available == 1 - floor
    knots = [weight.knot for weight in frontier.weights.values()]
    assert knots[0] == (Fraction(0), False)
    assert knots[-1] == (Fraction(3, 4), False)
    assert knots[1:-1] == [(Fraction(i, count), True) for i in range(count - 1, count // 4 - 1, -1)]
    assert max(knot.mass.denominator for knot in knots) == count


def test_chart_family_knot_comparison_aligns_unequal_dyadic_denominators():
    class DyadicMass(Fraction):
        def __lt__(self, other):
            pytest.fail("Dyadic comparison aligns numerator exponents")

    den = 1 << 262_144
    offset = den // 2
    first = DyadicMass(offset + 1, den)
    second = DyadicMass(2 * offset + 3, 2 * den)
    assert sampling._chart_family_compare_masses(first, second) == -1
    assert sampling._chart_family_compare_masses(second, first) == 1


def test_chart_family_knot_comparison_cancels_binary_factors_on_mixed_grids():
    class MixedMass(Fraction):
        def __lt__(self, other):
            pytest.fail("The mixed grid shares a wide binary factor")

    den = 1 << 262_144
    numerator = den // 2 + 1
    first = MixedMass(numerator, den)
    second = MixedMass(7 * numerator + 2, 7 * den)
    assert sampling._chart_family_compare_masses(first, second) == -1
    assert sampling._chart_family_compare_masses(second, first) == 1


def test_chart_family_knot_merge_caches_reduced_odd_cofactors():
    den = (1 << 131_072) - 1
    available = Fraction(1)
    direct = Fraction(3 * den + 7**125, 6 * den)
    reflected = [Fraction(5 * den + 7**i, 10 * den) for i in range(1, 121)]
    first = [Fraction(0), direct, available]
    second = [Fraction(0), *(available - mass for mass in reversed(reflected)), available]
    assert direct.denominator == 3 * den
    assert all(mass.denominator == 5 * den for mass in reflected)
    with patch.object(sampling, "_chart_family_grid_cofactors", wraps=sampling._chart_family_grid_cofactors) as reduce:
        knots = sampling._chart_family_knots(first, second, available, Fraction(0), available, 123)
    reduce.assert_called_once()
    assert knots is not None
    assert [knot.first_mass(available) for knot in knots] == [Fraction(0), *reflected, direct, available]
    assert sampling._chart_family_knots(first, second, available, Fraction(0), available, 122) is None


def test_chart_family_knot_merge_uses_one_transient_reflection_per_second_index():
    reflections: list[Fraction] = []

    class NativeMass(Fraction):
        def __add__(self, other):
            pytest.fail("Ordering uses the cached reflection instead of a normalized sum")

    class AvailableMass(Fraction):
        def __sub__(self, other):
            reflections.append(other)
            return super().__sub__(other)

    available = AvailableMass(1 - Fraction(1, 2**65_536))
    first = [NativeMass(0), *(NativeMass(i, 1024) for i in range(1, 81)), NativeMass(1)]
    second = [Fraction(0), Fraction(1, 8), Fraction(1, 4), Fraction(1, 2), Fraction(available)]
    low, high = Fraction(0), Fraction(available)
    limit = len(first) + len(second) - 2
    result = sampling._chart_family_knots(first, second, available, low, high, limit)
    assert result == [
        *(sampling._ChartFamilyKnot(x, False) for x in first[:-1]),
        *(sampling._ChartFamilyKnot(y, True) for y in reversed(second[:-1])),
    ]
    # Two subtractions clip the grid. The first grid then advances through
    # all its interior knots while the comparison index stays fixed.
    assert reflections == [low, high, second[-2]]


@pytest.mark.parametrize("middle", [Fraction(2, 5), Fraction(3, 5)])
def test_chart_family_knot_merge_bounds_the_union_of_both_grids(middle):
    zero, one = Fraction(0), Fraction(1)
    masses = [zero, Fraction(1, 5), middle, one]
    assert sampling._chart_family_knots(masses, masses, one, zero, one, 0) is None
    assert sampling._chart_family_knots(masses, masses, one, zero, one, 4) is None
    knots = sampling._chart_family_knots(masses, masses, one, zero, one, 6)
    assert knots is not None
    assert [knot.first_mass(one) for knot in knots] == sorted({*masses, *(one - mass for mass in masses)})


def test_chart_family_checks_denominator_limits_before_clipping_absolute_prefixes():
    floor = Fraction(1, 2**20_000)
    limit = floor.denominator.bit_length()
    first_capacity = floor / 5
    minimum = Fraction(1, 2)
    changes = [(Fraction(1), first_capacity), (Fraction(1), minimum - floor - first_capacity)]
    assert (floor + first_capacity).denominator.bit_length() == limit + 1
    build = sampling._chart_family_absolute_masses
    assert build(changes, floor, (limit, (1, 0)), late_cancellation=False, minimum_absolute=minimum) == (None, True)
    assert build(changes, floor, (limit + 1, (1, 0)), late_cancellation=False, minimum_absolute=minimum) == (
        [minimum],
        False,
    )


def test_chart_family_rounding_charges_reduced_products_after_factor_recovery(monkeypatch):
    denominator = 1 << 1000
    available = 1 - Fraction(1, denominator)
    zero = Fraction(0)
    knot = sampling._ChartFamilyKnot(Fraction(1, 2) - Fraction(1, 3 * denominator), True)
    weight = sampling._ChartFamilyWeight(zero, zero, knot, 0)
    expected = knot.first_mass(available) // 1
    assert sampling._chart_family_grid_total([weight], available, 1) == expected
    monkeypatch.setattr(sampling, "_CHART_FAMILY_GRID_COMPARISON_WORK", 0)
    assert sampling._chart_family_grid_total([weight], available, 1) is None


def test_chart_family_frontier_screens_an_oversized_grid_before_reflection(monkeypatch):
    count = 1024
    floor = Fraction(1, 2**65_536)
    rows = [tuple((i, Fraction(i + 1)) for i in range(12))]
    rows.extend(tuple((i, Fraction(count + j, count) * (12 - i)) for i in range(12)) for j in range(count))
    rows.append(())
    lower = [*[Fraction(0)] * (count + 1), floor]
    upper = [Fraction(3, 4), *[Fraction(1, count)] * count, floor]
    merge = sampling._chart_family_knots
    subtracted = []

    class CountedAvailable(Fraction):
        def __sub__(self, other):
            subtracted.append(other)
            return super().__sub__(other)

    def checked(first, second, available, low, high, limit):
        assert limit == sampling._CHART_FAMILY_WORK_LIMIT // 24
        return merge(first, second, CountedAvailable(available), low, high, limit)

    monkeypatch.setattr(sampling, "_chart_family_knots", checked)
    assert sampling._chart_family_frontier_data(rows, lower, upper) is None
    assert subtracted == [Fraction(0), Fraction(3, 4)]


def test_chart_family_rejects_wide_grid_copies_when_choosing_a_mass_origin():
    unit = 2**16_000
    zero = Fraction(0)
    floor = Fraction(1, unit)
    capacity = Fraction(1, 3**120)
    charts = [(Fraction(unit), floor, zero), *[(Fraction(1), zero, capacity)] * 128]
    other_charts = [(Fraction(1), zero, Fraction(1, 256))] * 384
    curve = sampling._chart_family_mass_curve(charts, True)
    other = sampling._chart_family_mass_curve(other_charts, True)
    assert curve is not None and other is not None
    shifted, available = sampling._chart_family_reflection_shift(curve, other, charts, 1 - floor, True)
    assert shifted is curve
    assert available == 1 - floor

    charts.append((Fraction(1, 2), zero, Fraction(1, 4) - floor))
    late = sampling._chart_family_mass_curve(charts, True)
    assert late is not None
    assert late[0] == [*(i * capacity for i in range(129)), 128 * capacity + Fraction(1, 4) - floor]


def test_proportional_chart_frontier_keeps_the_same_primitives_after_risk_rescaling():
    first = 2**300
    second = first - 1
    scales = [25 * first, 22 * first, *((i + 1) * first for i in range(16)), *((i + 1) * second for i in range(17))]
    rows: list[tuple[tuple[int, Fraction], ...]] = [
        tuple((i, Fraction(scale * cost)) for i, cost in enumerate(direction))
        for direction in ((3, 18, 4, 1), (1, 4, 18, 3))
        for scale in scales
    ] + [(), ()]
    lower = [Fraction(0)] * len(rows)
    upper = [Fraction(7, 10), Fraction(9, 32), *[Fraction(1, 4096)] * 33] * 2
    upper += [Fraction(1, 3**190), Fraction(1, 5**130)]
    unit = Fraction(1, first * second)
    scaled = [tuple((i, unit * cost) for i, cost in row) for row in rows]
    frontier = sampling._two_chart_family_frontier
    ordinary = frontier(rows, lower, upper)
    assert ordinary is not None
    assert frontier(scaled, lower, upper) == tuple(tuple((i, unit * cost) for i, cost in row) for row in ordinary)
    n = 10**12
    target = Fraction(17_950 * first, 1219 * n)
    solve = sampling._minimum_capped_overlapping_chart_counts
    ordinary_counts = solve(rows, [1] * 4, lower, upper, target, 160 * n)
    assert ordinary_counts is not None
    assert solve(scaled, [1] * 4, lower, upper, unit * target, 160 * n) == ordinary_counts


def test_chart_family_rescaling_keeps_the_fixed_moment_growth_guard():
    zero = Fraction(0)
    charts = [(Fraction(2), Fraction(1, denominator), zero) for denominator in (3**190, 5**130)]
    assert sampling._chart_family_mass_curve(charts, True) is None


def test_chart_family_mass_curve_bounds_moments_when_capacity_prefixes_cancel():
    zero = Fraction(0)
    first_mass = Fraction(1, 3**190)
    second_mass = Fraction(1, 4) + Fraction(1, 5**130)
    third_mass = Fraction(1, 2) + Fraction(1, 7**110)
    charts = [
        (Fraction(6), zero, first_mass),
        (Fraction(4), zero, second_mass - first_mass),
        (Fraction(2), zero, third_mass - second_mass),
        *[(Fraction(2), zero, Fraction(1, 256))] * 30,
    ]
    assert sampling._chart_family_mass_curve(charts, True) is None


def test_chart_family_mass_curve_certifies_optional_moments_from_separate_grids():
    zero = Fraction(0)
    charts = [
        (Fraction(3), zero, Fraction(1, 2**300)),
        *[(Fraction(2), zero, Fraction(1, 128))] * 31,
        (1 + Fraction(1, 3**190), zero, Fraction(1, 8)),
        (Fraction(1), zero, Fraction(1, 16)),
        (Fraction(1, 5**140), zero, zero),
    ]
    curve = sampling._chart_family_mass_curve(charts, True)
    assert curve is not None
    masses, moments, scales = curve
    assert len(scales) == 34
    assert masses[-1] == sum(capacity for _, _, capacity in charts)
    assert moments[-1] == sum(scale * capacity for scale, _, capacity in charts)


def test_chart_family_frontier_keeps_the_positive_profiles_when_the_zero_grid_is_too_large():
    rows: list[tuple[tuple[int, Fraction], ...]] = [((0, Fraction(3)),), ((1, Fraction(2)),)]
    expected = sampling._two_chart_family_frontier(rows, [Fraction(0)] * 2, [Fraction(1)] * 2)
    assert expected is not None
    assert (
        sampling._two_chart_family_frontier(
            [*rows, (), ()],
            [Fraction(0)] * 4,
            [Fraction(1)] * 2 + [Fraction(1, 2**300), Fraction(1, 3**190)],
        )
        == expected
    )


def test_proportional_chart_frontier_cancels_floors_across_positive_and_zero_charts():
    first, second = 2**300, 3**190
    a, b = ((0, Fraction(1)),), ((1, Fraction(1)),)
    rows = [a, b, a, a, *[()] * 30]
    lower = [
        Fraction(0),
        Fraction(0),
        Fraction(1, 64 * first),
        Fraction(1, 64 * second),
        Fraction(first - 1, 64 * first),
        Fraction(second - 1, 64 * second),
        *[Fraction(0)] * 28,
    ]
    # Scales cancel the two large fixed-weight factors in the risk moment.
    rows[2] = ((0, Fraction(first)),)
    rows[3] = ((0, Fraction(second)),)
    upper = [Fraction(7, 8), Fraction(7, 8), *lower[2:]]
    profiles = sampling._two_chart_family_frontier(rows, lower, upper)
    assert profiles is not None
    for first_count, second_count in ((1, 1), (2, 3), (3, 2)):
        counts = [first_count, second_count]
        risk = max(sum(cost / counts[i] for i, cost in profile) for profile in profiles)
        base = Fraction(1, 32 * first_count)
        fill = Fraction(7, 8) / min(counts) + Fraction(3, 32) / max(counts)
        assert risk == base + fill


def test_chart_family_frontier_keeps_input_capacity_factors_from_zero_risk_charts():
    first, second = 2**300, 3**190
    a, b = ((0, Fraction(1)),), ((1, Fraction(1)),)
    rows = [a] * 34 + [b, ()]
    lower = [Fraction(0)] * len(rows)
    upper = [Fraction(7, 8), *[Fraction(1, first)] * 16, *[Fraction(1, second)] * 17, Fraction(1), Fraction(1, first * second)]
    profiles = sampling._two_chart_family_frontier(rows, lower, upper)
    assert profiles is not None
    capacity = sum(upper[:34])
    assert max(sum(cost / (1, 2)[i] for i, cost in profile) for profile in profiles) == (1 + capacity) / 2


def test_chart_family_frontier_skips_other_curves_after_rejecting_a_family(monkeypatch):
    original = sampling._chart_family_mass_curve_data
    visited: list[int] = []

    def check_only_first(charts, *args, **kwargs):
        visited.append(len(charts))
        assert len(charts) == 33
        return original(charts, *args, **kwargs)

    monkeypatch.setattr(sampling, "_chart_family_mass_curve_data", check_only_first)
    rows = [((0, Fraction(2)),)] + [((0, Fraction(1)),)] * 32 + [((1, Fraction(1)),)] * 64
    lower = [Fraction(0)] * len(rows)
    upper = [Fraction(1, 2**3000), *[Fraction(1, 3**1893)] * 32, *[Fraction(1, 64)] * 64]
    assert sampling._two_chart_family_frontier(rows, lower, upper) is None
    assert visited == [33]


def test_chart_family_frontier_checks_mandatory_mass_before_optional_curves(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("The mandatory mass already exceeds the arithmetic budget.")

    monkeypatch.setattr(sampling, "_chart_family_mass_curve_data", unexpected)
    rows = [((0, Fraction(1)),)] * 33 + [((1, Fraction(1)),)]
    lower = [Fraction(1, 2**300), Fraction(1, 3**190), *[Fraction(0)] * 32]
    upper = [*lower[:-1], Fraction(1)]
    assert sampling._two_chart_family_frontier(rows, lower, upper) is None


def test_chart_family_frontier_does_not_credit_unrelated_zero_capacity_factors():
    rows = [((0, Fraction(1)),), *[((1, Fraction(1)),)] * 33, ()]
    lower = [Fraction(0)] * len(rows)
    upper = [Fraction(1), Fraction(1, 3**190), *[Fraction(1, 5**130)] * 32, Fraction(1, 2**1000)]
    assert sampling._two_chart_family_frontier(rows, lower, upper) is None


def test_chart_family_frontier_preserves_the_shared_capacity_boundary():
    first = (2**300 // 20_480) * 20_480
    second = 2**256 + 1
    rows = [
        tuple((i, scale * cost) for i, cost in enumerate(direction))
        for direction, scales in (
            ((3, 18, 4, 1), (Fraction(25), Fraction(22), *(21 - Fraction(i, 2) for i in range(31)))),
            ((1, 4, 18, 3), (Fraction(25), Fraction(22))),
        )
        for scale in scales
    ]
    rows.append(())
    lower = [Fraction(0)] * len(rows)
    upper = [
        Fraction(7, 10),
        Fraction(9, 32),
        Fraction(1, first),
        Fraction(1, second),
        *[Fraction(1, 4096)] * 29,
        Fraction(7, 10),
        Fraction(1, 2),
        Fraction(1, 3 * first),
    ]
    n = 10**12
    counts = sampling._minimum_overlapping_box_chart_counts(
        rows, [1] * 4, lower, upper, Fraction(17_950, 1219 * n), 160 * n, unrestricted=False
    )
    assert counts == [22_717_595_574_442, 53_277_484_153_830, 53_277_484_153_830, 22_717_595_574_442]


def test_public_robust_sampling_with_a_scaled_seventeen_row_demand(monkeypatch):
    from torch_bsf import _robust_risk_budget

    monkeypatch.setattr(_robust_risk_budget, "_BOUNDED_PROFILE_WORK_LIMIT", 1)
    domain = SimploidalSet()
    blocks = [[domain.add_vertex() for _ in range(32)] for _ in range(3)]
    space = BezierSpace.on_set(domain, degree=1)
    weights = [{vertex: 1 / 64 for vertex in (*blocks[i], *blocks[j])} for i, j in ((0, 1), (1, 2), (0, 2))]
    target = Fraction(111, 128)
    solve = sampling.minimum_robust_skeleton_risk_counts
    with pytest.raises(ValueError, match="max_additional_rows"):
        solve(space, target, weights, max_additional_rows=25)
    counts = solve(space, target, weights, max_additional_rows=26)
    assert sum(counts.values()) == 122
    assert all(sum(Fraction(1, 64 * counts[space.cell_id(v)]) for v in chart) <= target for chart in weights)


def test_scaled_block_cover_handles_distinct_demands_with_a_common_factor():
    from torch_bsf._robust_bipartite_budget import _minimum_mixed_row_block_cover

    demand_edges = ((0, 1, 17), (1, 2, 34), (0, 2, 34))
    links: list[list[tuple[int, Fraction, Fraction]]] = [[], [], []]
    for i, j, demand in demand_edges:
        scale = Fraction(1, 398 - demand)
        links[i].append((j, scale, scale))
        links[j].append((i, scale, scale))

    def score(_, count):
        return Fraction(max(200 - count, 0))

    result = _minimum_mixed_row_block_cover(links, [1, 1, 1], score, Fraction(1), lambda _: None, maximum=100)
    assert result is not None
    assert sum(result) == 46
    assert all(result[i] + result[j] >= demand + 2 for i, j, demand in demand_edges)


def test_public_robust_sampling_certifies_caps_below_a_detected_pair_demand(monkeypatch):
    from torch_bsf import _robust_risk_budget

    monkeypatch.setattr(_robust_risk_budget, "_BOUNDED_PROFILE_WORK_LIMIT", 1)
    from torch_bsf import _robust_bipartite_budget

    def unexpected(*args):
        raise AssertionError("A single pair already exceeds the remaining allowance.")

    monkeypatch.setattr(_robust_bipartite_budget, "_minimum_detected_row_block_cover", unexpected)
    domain = SimploidalSet()
    blocks = [[domain.add_vertex() for _ in range(32)] for _ in range(3)]
    space = BezierSpace.on_set(domain, degree=1)
    charts = [{vertex: 1 for vertex in block} for block in blocks]
    charts.extend({vertex: 1 for vertex in (*blocks[i], *blocks[j])} for i, j in ((0, 1), (1, 2), (0, 2)))
    targets = [Fraction(63, 64)] * 3 + [Fraction(123, 128)] * 3
    with pytest.raises(ValueError, match="max_additional_rows"):
        sampling.minimum_robust_skeleton_risk_counts(space, targets, charts, max_additional_rows=5)


def test_public_robust_sampling_certifies_a_pair_shortfall_after_unary_floors():
    domain = SimploidalSet()
    blocks = [[domain.add_vertex() for _ in range(32)] for _ in range(5)]
    space = BezierSpace.on_set(domain, degree=1)
    charts = [{vertex: 1 for vertex in block} for block in blocks]
    charts.extend({vertex: 1 for vertex in (*blocks[i], *blocks[(i + 1) % 5])} for i in range(5))
    targets = [Fraction(63, 64)] * 5 + [Fraction(109, 128)] * 5
    with pytest.raises(ValueError, match="max_additional_rows"):
        sampling.minimum_robust_skeleton_risk_counts(space, targets, charts, max_additional_rows=21)


def test_scaled_block_cover_normalizes_small_uniform_demands_before_the_cut():
    from torch_bsf._robust_bipartite_budget import _minimum_detected_row_block_cover

    width = 92
    demands = {(i, j): 16 for i in range(width) for j in range(i + 1, width)}
    counts = _minimum_detected_row_block_cover(demands, [1] * width, lambda _: None)
    assert counts == (9,) * width


@pytest.mark.parametrize(("width", "omit"), [(522, 0), (524, 2)])
def test_public_robust_sampling_keeps_the_common_scale_cut_within_its_work_budget(width, omit):
    from torch_bsf import _robust_bipartite_budget as budget

    domain = SimploidalSet()
    blocks = [[domain.add_vertex() for _ in range(4)] for _ in range(width)]
    space = BezierSpace.on_set(domain, degree=1)
    weights = [
        {vertex: 1 / 8 for block in (i, (i + step) % width) for vertex in blocks[block]}
        for step in (1, 2)
        for i in range(width)
    ]
    if omit:
        del weights[-omit:]
    target = Fraction(3, 4)
    with (
        patch.object(budget, "_doubled_cut_row_cover", wraps=budget._doubled_cut_row_cover) as cut,
        patch.object(budget, "_weighted_doubled_row_cover", side_effect=AssertionError("expected the direct cut")),
    ):
        counts = sampling.minimum_robust_skeleton_risk_counts(space, target, weights, max_additional_rows=2 * width)
    cut.assert_called_once()
    # A perfect matching of step-one charts needs four additional rows per chart.
    assert sum(counts.values()) == 6 * width
    for chart in weights:
        assert sum(Fraction(1, 8 * counts[space.cell_id(vertex)]) for vertex in chart) <= target


def test_block_cover_preserves_local_demand_scale_with_an_unrelated_edge():
    from torch_bsf._robust_bipartite_budget import _minimum_detected_row_block_cover

    ring = 120
    demands = {(min(i, j), max(i, j)): 18 for i in range(ring) for step in (1, 2) for j in ((i + step) % ring,)}
    demands[ring, ring + 1] = 19
    floors = [1] * ring + [4, 7, 11]
    counts = _minimum_detected_row_block_cover(demands, floors, sampling._endpoint_slice_charger(1 << 20))
    assert counts is not None
    increases = [count - floor for count, floor in zip(counts, floors, strict=True)]
    # A perfect matching in the ring and the disjoint edge certify the lower bound.
    assert sum(increases) == 18 * (ring // 2) + 19
    assert increases[-1] == 0
    assert all(increases[i] + increases[j] >= demand for (i, j), demand in demands.items())


@pytest.mark.parametrize("demand", [8, 16])
def test_public_robust_sampling_prefers_assignment_to_a_costly_local_cut(demand):
    width = 80
    domain = SimploidalSet()
    blocks = [[domain.add_vertex() for _ in range(32)] for _ in range(width + 2)]
    blocks.append([domain.add_vertex() for _ in range(4)])
    space = BezierSpace.on_set(domain, degree=1)
    supports: list[tuple[int, ...]] = [(i, (i + step) % width) for step in (1, 2) for i in range(width)]
    targets = [Fraction(128 - demand, 128)] * width + [Fraction(129 - demand, 128)] * width
    extra, singleton = width + 1, width + 2
    supports.extend(((width, extra), (0, singleton), (width, singleton), (singleton,)))
    targets.extend((Fraction(111, 128), Fraction(3, 4), Fraction(3, 4), Fraction(1, 2)))
    weights = [{vertex: 1 / (len(support) * len(blocks[i])) for i in support for vertex in blocks[i]} for support in supports]
    # A matching of first-neighbor charts certifies the ring cost.
    minimum = demand * (width // 2) + 17 + 4
    counts = sampling.minimum_robust_skeleton_risk_counts(space, targets, weights, max_additional_rows=minimum)
    assert sum(counts.values()) == sum(map(len, blocks)) + minimum
    for chart, target in zip(weights, targets, strict=True):
        assert sum(Fraction.from_float(weight) / counts[space.cell_id(vertex)] for vertex, weight in chart.items()) <= target


def test_public_robust_sampling_reserves_assignment_for_a_shared_scale_cut():
    from torch_bsf import _robust_bipartite_budget as budget

    width = 80
    domain = SimploidalSet()
    blocks = [[domain.add_vertex() for _ in range(32)] for _ in range(width)]
    space = BezierSpace.on_set(domain, degree=1)
    charts = [(i, (i + step) % width, 8 - step) for step in (1, 2) for i in range(width)]
    weights = [{vertex: 1 / 64 for block in (i, j) for vertex in blocks[block]} for i, j, _ in charts]
    targets = [Fraction(128 - demand, 128) for _, _, demand in charts]
    # Matched first-neighbor edges need seven rows each; alternating four and three attains it.
    minimum = 7 * (width // 2)
    with patch.object(budget, "_doubled_cut_row_cover", side_effect=AssertionError("trial lower bound exceeds slack")):
        counts = sampling.minimum_robust_skeleton_risk_counts(space, targets, weights, max_additional_rows=minimum)
    assert sum(counts.values()) == 32 * width + minimum
    for chart, target in zip(weights, targets, strict=True):
        assert sum(Fraction(1, 64 * counts[space.cell_id(vertex)]) for vertex in chart) <= target


@pytest.mark.parametrize("allowance", [336, 8064])
def test_public_robust_sampling_reserves_reconstruction_for_a_feasible_total(allowance):
    from torch_bsf import _robust_bipartite_budget as budget

    width, faces = 96, 84
    domain = SimploidalSet()
    blocks = [[domain.add_vertex() for _ in range(faces)] for _ in range(width)]
    space = BezierSpace.on_set(domain, degree=1)
    charts = [(i, (i + step) % width, 8 - step) for step in (1, 2) for i in range(width)]
    weights = [dict.fromkeys(blocks[i] + blocks[j], 1) for i, j, _ in charts]
    targets = [1 - Fraction(demand, 4 * faces) for _, _, demand in charts]
    # An alternating matching of demand-seven edges certifies 336.
    with (
        patch.object(budget, "_weighted_doubled_component", wraps=budget._weighted_doubled_component) as assignment,
        patch.object(budget, "_doubled_cut_row_cover", side_effect=AssertionError("expected the affordable assignment")),
    ):
        counts = sampling.minimum_robust_skeleton_risk_counts(space, targets, weights, max_additional_rows=allowance)
    assignment.assert_called_once()
    assert sum(counts.values()) == width * faces + 336
    for chart, target in zip(weights, targets, strict=True):
        assert sum(Fraction(1, len(chart) * counts[space.cell_id(vertex)]) for vertex in chart) <= target


def test_proportional_reconstruction_keeps_the_tighter_certified_reserve():
    from torch_bsf._robust_cut_budget import _ProportionalCutWork

    spend = _ProportionalCutWork(1 << 20)
    spend.reconstruction_fixed_work = 12
    spend.reconstruction_row_allowance = 100
    assert spend.reconstruction_work == 312

    spend.reconstruction_bulk_work = 120
    assert spend.reconstruction_work == 120
    # Residual pair demands can subsequently shrink the linear reserve.
    spend.reconstruction_row_allowance = 7
    assert spend.reconstruction_work == 33


def test_public_robust_sampling_reserves_bulk_reconstruction_for_a_large_odd_cycle():
    from torch_bsf import _robust_bipartite_budget as budget

    size, scale = 221, 4000
    demands = {(min(i, j), max(i, j)): scale * (2 + i % 2) for i in range(size) for j in ((i + 1) % size,)}
    floor = 8 * max(demands.values()) ** 2
    domain = SimploidalSet()
    blocks = [[domain.add_vertex() for _ in range(2 if i == 0 else 1)] for i in range(size)]
    space = BezierSpace.on_set(domain, degree=1)
    weights = [{vertex: 1.0} for block in blocks for vertex in block]
    targets = [Fraction(len(block), floor) for block in blocks for _ in block]
    for (i, j), demand in demands.items():
        endpoint = Fraction(1, floor) + Fraction(1, floor + demand)
        half = (demand - 1) // 2
        below = Fraction(1, floor + half) + Fraction(1, floor + demand - 1 - half)
        assert endpoint < below
        weights.append({vertex: 1 / len(blocks[u]) ** 2 for u in (i, j) for vertex in blocks[u]})
        targets.append((endpoint + below) / 2 * (Fraction.from_float(2 / 3) if i == 0 else Fraction(1, 2)))

    # The disjoint heavy edges require 12,000 each. Split them 8,000/4,000
    # along the rim, reversing the final pair so both edges at block zero pass.
    minimum = (size // 2) * 3 * scale
    allowance = size * floor + minimum - len(space.cells)
    with patch.object(budget, "_doubled_cut_row_cover", side_effect=AssertionError("expected bounded cycle plan")):
        counts = sampling.minimum_robust_skeleton_risk_counts(space, targets, weights, max_additional_rows=allowance)
    assert sum(counts.values()) - size * floor == minimum == 1_320_000
    for chart, target in zip(weights, targets, strict=True):
        mass = sum(chart.values())
        assert (
            sum(Fraction.from_float(weight / mass) / counts[space.cell_id(vertex)] for vertex, weight in chart.items())
            <= target
        )


def test_public_robust_sampling_keeps_a_cut_when_assignment_would_spend_reconstruction_work():
    from torch_bsf import _robust_bipartite_budget as budget

    width, faces = 100, 14
    domain = SimploidalSet()
    blocks = [[domain.add_vertex() for _ in range(faces)] for _ in range(width)]
    space = BezierSpace.on_set(domain, degree=1)
    edges = [(i, (i + step) % width) for step in (1, 2) for i in range(width)]
    weights = [dict.fromkeys(blocks[i] + blocks[j], 1) for i, j in edges]
    targets = [1 - Fraction(4 + ((i, j) == (0, 1)), 4 * faces) for i, j in edges]
    # The perfect matching through (0, 1) needs an extra row above two per block.
    minimum = 2 * width + 1
    with (
        patch.object(budget, "_weighted_doubled_component", side_effect=AssertionError("assignment leaves no reserve")),
        patch.object(budget, "_doubled_cut_row_cover", wraps=budget._doubled_cut_row_cover) as cut,
    ):
        counts = sampling.minimum_robust_skeleton_risk_counts(space, targets, weights, max_additional_rows=minimum)
    cut.assert_called_once()
    assert sum(counts.values()) == width * faces + minimum == 1601
    for chart, target in zip(weights, targets, strict=True):
        assert sum(Fraction(1, len(chart) * counts[space.cell_id(vertex)]) for vertex in chart) <= target


def test_proportional_robust_sampling_keeps_the_normalized_forest_after_refusing_a_cut():
    from torch_bsf import _robust_bipartite_budget as budget

    width, faces = 3500, 4
    edges = [(0, i) for i in range(1, width)] + [(i, i + 1) for i in range(1, width - 1)]
    binding = [tuple((i * faces + face, Fraction(1, 2 * faces)) for i in edge for face in range(faces)) for edge in edges]
    floors = [1] * (width * faces)
    target = Fraction(3, 4)
    # Each edge in a perfect matching requires four additional rows.
    minimum = 2 * width
    with (
        patch.object(budget, "_doubled_cut_row_cover", side_effect=AssertionError("cut exceeds budget")),
        patch.object(budget, "_cover_with_fixed_root_search", wraps=budget._cover_with_fixed_root_search) as forest,
    ):
        counts = sampling._minimum_proportional_bipartite_counts(binding, floors, target, len(floors) + minimum)
    forest.assert_called_once()
    assert counts is not None and sum(counts) == len(floors) + minimum == 21000
    assert all(sum(cost / counts[i] for i, cost in chart) <= target for chart in binding)


def test_shared_scale_cut_trial_keeps_the_reserved_global_assignment():
    from torch_bsf import _robust_bipartite_budget as budget
    from torch_bsf._robust_cut_budget import _ProportionalCutWork
    from torch_bsf._robust_risk_budget import _RobustSpecializationUnavailable

    width = 40
    reduced = {(min(i, j), max(i, j)): 5 - step for i in range(width) for step in (1, 2) for j in ((i + step) % width,)}
    initial = 1 << 20
    work = _ProportionalCutWork(initial)
    work.reconstruction_fixed_work = width
    solve_cut = budget._doubled_cut_row_cover
    trial: list[int] = []

    def observe(*args, **kwargs):
        before = work.remaining
        try:
            return solve_cut(*args, **kwargs)
        except _RobustSpecializationUnavailable:
            trial.append(before - work.remaining)
            raise

    with patch.object(budget, "_doubled_cut_row_cover", observe):
        counts = budget._try_global_doubled_cut_row_cover(width, reduced, work)
    assert counts is not None
    assert sum(counts) == 4 * width
    assert all(counts[i] + counts[j] >= 2 * demand for (i, j), demand in reduced.items())
    assert len(trial) == 1
    assignment = budget._doubled_assignment_work(width)
    assert 0 < trial[0] <= assignment
    assert initial - work.remaining == trial[0] + assignment
    assert work.remaining >= work.reconstruction_work


def test_public_robust_sampling_uses_guaranteed_cheaper_cuts_for_pending_components():
    from torch_bsf import _robust_bipartite_budget as budget

    width = 99
    domain = SimploidalSet()
    blocks = [[domain.add_vertex() for _ in range(4 if i < 2 * width else 32)] for i in range(2 * width + 3)]
    space = BezierSpace.on_set(domain, degree=1)
    supports: list[tuple[int, ...]] = [
        (start + i, start + (i + step) % width) for start in (0, width) for i in range(width) for step in (1, 2)
    ]
    targets = [Fraction(7, 8)] * len(supports)
    pair, unary = 2 * width, 2 * width + 2
    supports.extend(((pair, pair + 1), (pair, unary), (0, unary), (width, unary), (unary,)))
    targets.extend((Fraction(111, 128), Fraction(3, 4), Fraction(3, 4), Fraction(3, 4), Fraction(1, 2)))
    weights = [{vertex: 1 / (len(support) * len(blocks[i])) for i in support for vertex in blocks[i]} for support in supports]
    # The four-regular rings each need one row per vertex. Add the pair and unary requirements.
    minimum = 2 * width + 17 + 32
    with patch.object(budget, "_doubled_assignment_core_cover", side_effect=AssertionError("expected bounded cheaper cuts")):
        counts = sampling.minimum_robust_skeleton_risk_counts(space, targets, weights, max_additional_rows=minimum)
    assert sum(counts.values()) == sum(map(len, blocks)) + minimum
    for chart, target in zip(weights, targets, strict=True):
        assert sum(Fraction.from_float(weight) / counts[space.cell_id(vertex)] for vertex, weight in chart.items()) <= target


def test_proportional_chart_cover_does_not_sort_a_large_demand_tree():
    size = 30_000
    blocks = [range(size + 32 * j, size + 32 * (j + 1)) for j in range(3)]
    unary = size + 96
    binding: list[tuple[tuple[int, Fraction], ...]] = [((i, Fraction(2, 3)), (i + 1, Fraction(2, 3))) for i in range(size - 1)]
    for i, j in combinations(range(3), 2):
        binding.append(tuple((vertex, Fraction(2, 111)) for vertex in (*blocks[i], *blocks[j])))
    binding.extend((((0, Fraction(2, 3)), (unary, Fraction(2, 3))), ((unary, Fraction(2)),)))
    floors = [1] * (unary + 1)
    # Independent optima of the path, demand-17 triangle and unary chart.
    minimum = size // 2 + 26 + 1
    counts = sampling._minimum_proportional_bipartite_counts(binding, floors, Fraction(1), len(floors) + minimum)
    assert counts is not None
    assert sum(counts) == len(floors) + minimum
    assert all(sum(cost / counts[i] for i, cost in chart) <= 1 for chart in binding)


def test_block_cover_charges_an_overrun_cut_trial_once_before_reserved_assignment(monkeypatch):
    from torch_bsf import _robust_bipartite_budget as budget
    from torch_bsf._robust_cut_budget import _ProportionalCutWork
    from torch_bsf._robust_risk_budget import _RobustSpecializationUnavailable

    width = 40
    demands = {(min(i, j), max(i, j)): 5 - step for i in range(width) for step in (1, 2) for j in ((i + step) % width,)}
    demands[width, width + 1] = 17
    floors = [1] * (width + 2)
    work = _ProportionalCutWork(1 << 20)
    solve_cut = budget._ordered_doubled_cut_row_cover
    trial_work = []

    def record_overrun(*args, **kwargs):
        before = work.remaining
        try:
            return solve_cut(*args, **kwargs)
        except _RobustSpecializationUnavailable:
            trial_work.append(before - work.remaining)
            raise

    monkeypatch.setattr(budget, "_ordered_doubled_cut_row_cover", record_overrun)
    counts = budget._minimum_detected_row_block_cover(demands, floors, work)
    assert counts is not None
    assert sum(counts) - len(floors) == 4 * (width // 2) + 17
    assert all(counts[i] + counts[j] - 2 >= demand for (i, j), demand in demands.items())
    assert len(trial_work) == 1
    assert 0 < trial_work[0] <= budget._doubled_assignment_work(width)

    monkeypatch.setattr(budget, "_PAIR_ROW_DEMAND_LABEL_LIMIT", 0)
    assignment_only = _ProportionalCutWork(1 << 20)
    assert budget._minimum_detected_row_block_cover(demands, floors, assignment_only) == counts
    assert assignment_only.remaining - work.remaining == trial_work[0]


def _pair_profile_with_exact_sum_demand(i: int, j: int, floor: int, demand: int) -> tuple[tuple[int, Fraction], ...]:
    # The endpoints are worst at the demanded sum. One fewer row
    # fails even at the most balanced split.
    endpoint = Fraction(1, floor) + Fraction(1, floor + demand)
    half = (demand - 1) // 2
    below = Fraction(1, floor + half) + Fraction(1, floor + demand - 1 - half)
    assert endpoint < below
    cost = 2 / (endpoint + below)
    return (i, cost), (j, cost)


@pytest.mark.parametrize("reverse", [False, True])
def test_proportional_block_cover_reserves_later_assignment_work(reverse):
    from torch_bsf import _robust_bipartite_budget as budget

    rings = [(80, (4, 3)), (70, (19, 18))]
    if reverse:
        rings.reverse()
    floor, start = 1000, 0
    binding = []
    for size, demands in rings:
        for step, demand in enumerate(demands, 1):
            for i in range(size):
                binding.append(_pair_profile_with_exact_sum_demand(start + i, start + (i + step) % size, floor, demand))
        start += size
    floors = [floor] * (start + 1)
    # Alternating first-neighbor edges give a matching bound in both rings.
    minimum = 40 * 4 + 35 * 19
    with (
        patch.object(budget, "_weighted_doubled_component", wraps=budget._weighted_doubled_component) as assignment,
        patch.object(budget, "_ordered_doubled_cut_row_cover", side_effect=AssertionError("later plan needs this work")),
    ):
        counts = sampling._minimum_proportional_bipartite_counts(binding, floors, Fraction(1), sum(floors) + minimum)
    assert [len(call.args[0]) for call in assignment.call_args_list] == [size for size, _ in rings]
    assert counts is not None
    assert sum(counts) - sum(floors) == minimum == 825
    assert all(sum(cost / counts[i] for i, cost in chart) <= 1 for chart in binding)


def test_proportional_block_cover_normalizes_a_fan_before_planning_its_forest():
    from torch_bsf import _robust_bipartite_budget as budget

    width, floor = 7000, 1000
    fan = [(0, i) for i in range(1, width)]
    fan.extend((i, i + 1) for i in range(1, width - 1))
    binding = [_pair_profile_with_exact_sum_demand(i, j, floor, 8) for i, j in fan]
    binding.append(_pair_profile_with_exact_sum_demand(width, width + 1, floor, 9))
    binding.append(((0, Fraction(1)), (width, Fraction(1))))
    floors = [floor] * (width + 3)
    # Match the first spoke, alternate along the path and add the separate pair.
    minimum = 4 * width + 9
    with patch.object(budget, "_cover_with_fixed_root_search", wraps=budget._cover_with_fixed_root_search) as forest:
        counts = sampling._minimum_proportional_bipartite_counts(binding, floors, Fraction(1), sum(floors) + minimum)
    forest.assert_called_once()
    assert len(forest.call_args.args[0]) == width
    assert set(forest.call_args.args[1].values()) == {1}
    assert counts is not None
    assert sum(counts) - sum(floors) == minimum == 28_009
    assert all(sum(cost / counts[i] for i, cost in chart) <= 1 for chart in binding)


@pytest.mark.parametrize("extra_edge", [False, True])
def test_doubled_cover_normalizes_a_large_fan_independently_of_other_components(extra_edge):
    from torch_bsf import _robust_bipartite_budget as budget
    from torch_bsf._robust_cut_budget import _ProportionalCutWork

    width = 7_000
    demands = {(0, i): 180_000 for i in range(1, width)}
    demands.update({(i, i + 1): 170_000 for i in range(1, width - 1)})
    if extra_edge:
        demands[width, width + 1] = 1
    size = width + 2 * extra_edge
    floors = [1] * size
    # Match the hub to the first leaf, then take alternating path edges.
    minimum = 180_000 + (width - 2) // 2 * 170_000 + extra_edge
    with patch.object(budget, "_cover_with_fixed_root_search", wraps=budget._cover_with_fixed_root_search) as forest:
        counts = budget._minimum_detected_row_block_cover(demands, floors, _ProportionalCutWork(1 << 20))
    forest.assert_called_once()
    assert set(forest.call_args.args[1].values()) == {17, 18}
    assert counts is not None
    assert sum(counts) - size == minimum
    assert all(counts[i] + counts[j] >= 2 + demand for (i, j), demand in demands.items())


def test_proportional_block_cover_rounds_only_incident_tight_vertices():
    from torch_bsf import _robust_bipartite_budget as budget

    demands = {
        (0, 4): 8,
        (0, 6): 16,
        (0, 7): 2,
        (1, 2): 8,
        (1, 3): 2,
        (1, 8): 16,
        (1, 11): 15,
        (1, 15): 2,
        (2, 5): 2,
        (2, 14): 4,
        (3, 8): 2,
        (4, 9): 16,
        (7, 14): 4,
        (7, 15): 13,
        (8, 11): 8,
        (8, 14): 1,
        (9, 10): 1,
        (9, 15): 3,
        (11, 12): 6,
    }
    size, floor = 65_000, 1_000
    binding = [_pair_profile_with_exact_sum_demand(i, j, floor, demand) for (i, j), demand in demands.items()]
    anchor = tuple((i, Fraction(33_335, 100)) for i in range(16, 19))
    # The anchor connects the large component, then its raised hard
    # floor discharges all of these auxiliary profiles.
    binding.extend((anchor, ((0, Fraction(1, 1000)), *anchor)))
    binding.extend((*anchor, (i, Fraction(1, 1000))) for i in range(19, size))
    floors = [floor] * size
    with (
        patch.object(
            budget, "_minimum_bipartite_evaluation_counts", wraps=budget._minimum_bipartite_evaluation_counts
        ) as cover,
        patch.object(budget, "_minimum_tight_edge_cover", wraps=budget._minimum_tight_edge_cover) as rounding,
    ):
        counts = sampling._minimum_proportional_bipartite_counts(binding, floors, Fraction(1), size * floor + 200)
    cover.assert_called_once()
    rounding.assert_called_once()
    active = {vertex for edge in rounding.call_args.args[1] for vertex in edge}
    assert cover.call_args.args[0] == len(active) < size
    assert counts is not None
    assert sum(counts) == size * floor + 72
    assert all(sum(cost / counts[i] for i, cost in chart) <= 1 for chart in binding)


def test_tight_bipartite_rounding_only_charges_incident_vertices():
    from torch_bsf._robust_bipartite_budget import _minimum_tight_edge_cover
    from torch_bsf._robust_cut_budget import _ProportionalCutWork

    edges = [(19, 5_000), (23, 51_000)]
    work = _ProportionalCutWork(22)
    offsets = _minimum_tight_edge_cover(65_000, edges, work)
    assert work.remaining == 0
    assert [i for i, offset in enumerate(offsets) if offset == 2] == [19, 23]


def test_public_robust_sampling_keeps_the_cut_when_full_rounding_is_uncertified():
    from torch_bsf import _robust_bipartite_budget as budget

    ring, rings, faces = 24, 4, 100
    size = ring * rings
    domain = SimploidalSet()
    blocks = [[domain.add_vertex() for _ in range(faces)] for _ in range(size)]
    space = BezierSpace.on_set(domain, degree=1)
    demands = {
        (min(i, j), max(i, j)): 3
        for start in range(0, size, ring)
        for step in (1, 2)
        for k in range(ring)
        for i, j in ((start + k, start + (k + step) % ring),)
    }
    demands.update({(start - 1, start): 2 for start in range(ring, size, ring)})
    weights = [dict.fromkeys(blocks[i] + blocks[j], 1) for i, j in demands]
    coefficient = Fraction.from_float(1 / (2 * faces))
    targets = [coefficient * (2 * faces - Fraction(demand, 2)) for demand in demands.values()]
    # Each triple of consecutive blocks needs five extra rows.
    # The repeating one-two-two allocation meets every ring and bridge.
    minimum = 5 * (size // 3)
    with (
        patch.object(budget, "_doubled_cut_row_cover", wraps=budget._doubled_cut_row_cover) as cut,
        patch.object(budget, "_weighted_doubled_component", side_effect=AssertionError("rounding cost is uncertified")),
    ):
        counts = sampling.minimum_robust_skeleton_risk_counts(space, targets, weights, max_additional_rows=minimum)
    cut.assert_called_once()
    assert sum(counts.values()) == faces * size + minimum == 9760
    for chart, target in zip(weights, targets, strict=True):
        assert sum(coefficient / counts[space.cell_id(vertex)] for vertex in chart) <= target


def test_public_robust_sampling_keeps_split_cuts_when_full_rounding_is_uncertified():
    from torch_bsf import _robust_bipartite_budget as budget

    ring, rings, faces = 24, 4, 96
    size = ring * rings
    triangle, anchor = size, size + 3
    domain = SimploidalSet()
    blocks = [[domain.add_vertex() for _ in range(faces)] for _ in range(anchor + 1)]
    space = BezierSpace.on_set(domain, degree=1)
    demands = {
        (min(i, j), max(i, j)): 3
        for start in range(0, size, ring)
        for step in (1, 2)
        for k in range(ring)
        for i, j in ((start + k, start + (k + step) % ring),)
    }
    demands.update({(start - 1, start): 1 for start in range(ring, size, ring)})
    demands.update(dict.fromkeys(combinations(range(triangle, anchor), 2), 1))
    weights = [dict.fromkeys(blocks[i] + blocks[j], 1) for i, j in demands]
    coefficient = Fraction.from_float(1 / (2 * faces))
    targets = [coefficient * (2 * faces - Fraction(demand, 2)) for demand in demands.values()]
    weights.append(dict.fromkeys(blocks[anchor], 1))
    weights.extend(dict.fromkeys(blocks[i] + blocks[anchor], 1) for i in (0, triangle))
    targets.extend((Fraction.from_float(1 / faces) * Fraction(faces, 2), *((coefficient * Fraction(3 * faces, 2),) * 2)))
    # Disjoint triples within the rings, the separate triangle and
    # the anchor's increased floor give an additive lower bound.
    minimum = 5 * (size // 3) + 2 + faces
    with patch.object(budget, "_doubled_cut_row_cover", wraps=budget._doubled_cut_row_cover) as cut:
        counts = sampling.minimum_robust_skeleton_risk_counts(space, targets, weights, max_additional_rows=minimum)
    assert any(len(call.args[0]) == size for call in cut.call_args_list)
    assert sum(counts.values()) == faces * len(blocks) + minimum == 9858
    for chart, target in zip(weights, targets, strict=True):
        mass = Fraction.from_float(1 / len(chart))
        assert sum(mass / counts[space.cell_id(vertex)] for vertex in chart) <= target


@pytest.mark.parametrize(("size", "expected"), [(83, 8549), (84, 8652), (110, 11330)])
def test_public_robust_sampling_certifies_an_integral_connected_cover_before_trying_a_cut(size, expected):
    from torch_bsf import _robust_bipartite_budget as budget

    faces = 100
    domain = SimploidalSet()
    blocks = [[domain.add_vertex() for _ in range(faces)] for _ in range(size)]
    space = BezierSpace.on_set(domain, degree=1)
    demands = {(min(i, j), max(i, j)): 7 - step for step in (1, 2) for i in range(size) for j in ((i + step) % size,)}
    weights = [dict.fromkeys(blocks[i] + blocks[j], 1) for i, j in demands]
    coefficient = Fraction.from_float(1 / (2 * faces))
    targets = [coefficient * (2 * faces - Fraction(demand, 2)) for demand in demands.values()]
    # Half the sum of all adjacent inequalities requires three extra rows
    # per block, attained uniformly. An odd ring has no undirected perfect matching.
    minimum = 3 * size
    with patch.object(budget, "_doubled_cut_row_cover", wraps=budget._doubled_cut_row_cover) as cut:
        counts = sampling.minimum_robust_skeleton_risk_counts(space, targets, weights, max_additional_rows=minimum)
    cut.assert_not_called()
    assert sum(counts.values()) == faces * size + minimum == expected
    for chart, target in zip(weights, targets, strict=True):
        assert sum(coefficient / counts[space.cell_id(vertex)] for vertex in chart) <= target


def test_public_robust_sampling_certifies_a_dense_integral_cover_with_a_tight_triangle():
    from torch_bsf import _robust_bipartite_budget as budget

    size, faces = 17, 256
    domain = SimploidalSet()
    blocks = [[domain.add_vertex() for _ in range(faces)] for _ in range(size)]
    space = BezierSpace.on_set(domain, degree=1)
    demands = dict.fromkeys(combinations(range(size), 2), 16)
    demands[0, 1] = 15
    weights = [dict.fromkeys(blocks[i] + blocks[j], 1) for i, j in demands]
    coefficient = Fraction(1, 2 * faces)
    targets = [coefficient * (2 * faces - Fraction(demand, 2)) for demand in demands.values()]
    # Seven disjoint demand-16 pairs and the triangle on the remaining
    # three vertices certify an aggregate lower bound of eight per block.
    minimum = 8 * size
    with (
        patch.object(budget, "_doubled_cut_row_cover", wraps=budget._doubled_cut_row_cover) as cut,
        patch.object(budget, "_has_perfect_tight_double", wraps=budget._has_perfect_tight_double) as matching,
    ):
        counts = sampling.minimum_robust_skeleton_risk_counts(space, targets, weights, max_additional_rows=minimum)
    cut.assert_not_called()
    matching.assert_not_called()
    assert sum(counts.values()) == faces * size + minimum == 4488
    for chart, target in zip(weights, targets, strict=True):
        assert sum(coefficient / counts[space.cell_id(vertex)] for vertex in chart) <= target


@pytest.mark.parametrize("split", (False, True))
def test_proportional_sampling_rounds_only_the_odd_maxima_of_a_certified_cover(split):
    from torch_bsf import _robust_bipartite_budget as budget

    size, faces = 40, 16
    demands = {(min(i, j), max(i, j)): 12 for i in range(size) for step in (1, 2) for j in ((i + step) % size,)}
    demands[0, 1] = 13
    if split:
        demands.update(dict.fromkeys(combinations(range(size, size + 3), 2), 1))
    # Alternating adjacent pairs, including (0, 1), require 241 rows.
    # Six per block plus one at an endpoint of that pair is feasible.
    with (
        patch.object(budget, "_doubled_cut_row_cover", wraps=budget._doubled_cut_row_cover) as cut,
        patch.object(budget, "_minimum_tight_edge_cover", wraps=budget._minimum_tight_edge_cover) as rounding,
    ):
        if not split:
            domain = SimploidalSet()
            blocks = [[domain.add_vertex() for _ in range(faces)] for _ in range(size)]
            space = BezierSpace.on_set(domain, degree=1)
            weights = [dict.fromkeys(blocks[i] + blocks[j], 1) for i, j in demands]
            targets = [1 - Fraction(demand, 4 * faces) for demand in demands.values()]
            counts = sampling.minimum_robust_skeleton_risk_counts(space, targets, weights, max_additional_rows=241)
            assert sum(counts.values()) == 881
            for chart, target in zip(weights, targets, strict=True):
                assert sum(Fraction(1, 2 * faces * counts[space.cell_id(vertex)]) for vertex in chart) <= target
        else:
            profiles = [
                tuple((faces * vertex + offset, Fraction(2, 4 * faces - demand)) for vertex in edge for offset in range(faces))
                for edge, demand in demands.items()
            ]
            floors = [1] * ((size + 3) * faces)
            split_counts = sampling._minimum_proportional_bipartite_counts(profiles, floors, Fraction(1), len(floors) + 243)
            assert split_counts is not None
            assert sum(split_counts) == 931
            for profile in profiles:
                assert sum(coefficient / split_counts[face] for face, coefficient in profile) <= 1
    assert all(len(call.args[0]) != size for call in cut.call_args_list)
    assert [(call.args[0], call.args[1]) for call in rounding.call_args_list if call.args[0] == 2] == [(2, [(0, 1)])]


def test_certified_maximum_cover_rounds_actual_scale_with_a_full_work_reserve():
    from torch_bsf import _robust_bipartite_budget as budget
    from torch_bsf._robust_cut_budget import _ProportionalCutWork

    vertices = range(5)
    demands = dict.fromkeys(combinations(vertices, 2), 1)
    maxima = [1] * 5
    spend = _ProportionalCutWork(10_000)
    assert budget._plan_integral_cover_from_matching(vertices, demands, maxima, 10_000, spend, scale=3) is None
    plan = budget._plan_integral_cover_from_matching(vertices, demands, maxima, 10_000, spend, scale=3, round_maximum=True)
    assert plan is not None
    assert spend.remaining == 10_000
    assert (
        budget._plan_integral_cover_from_matching(vertices, demands, maxima, plan.work - 1, spend, scale=3, round_maximum=True)
        is None
    )
    # Demand three on a five-clique needs four blocks at count two and
    # the remaining block at one. Scaling a rounded demand-one solution
    # would give twelve rows instead of nine.
    run = _ProportionalCutWork(plan.work)
    counts = plan.run(run)
    assert run.remaining == 0
    assert sum(counts.values()) == 18
    assert all(value % 2 == 0 for value in counts.values())
    assert all(counts[i] + counts[j] >= 6 for i, j in demands)


def test_public_robust_sampling_certifies_integral_split_covers_before_trying_cuts():
    from torch_bsf import _robust_bipartite_budget as budget

    ring, faces = 70, 8
    anchor = 2 * ring
    domain = SimploidalSet()
    blocks = [[domain.add_vertex() for _ in range(faces)] for _ in range(anchor + 1)]
    space = BezierSpace.on_set(domain, degree=1)
    demands = {
        (min(i, j), max(i, j)): 6
        for start in (0, ring)
        for step in (1, 2)
        for k in range(ring)
        for i, j in ((start + k, start + (k + step) % ring),)
    }
    for start in (0, ring):
        demands[start, start + 1] = 5
    weights = [dict.fromkeys(blocks[i] + blocks[j], 1) for i, j in demands]
    coefficient = Fraction(1, 2 * faces)
    targets = [coefficient * (2 * faces - Fraction(demand, 2)) for demand in demands.values()]
    weights.append(dict.fromkeys(blocks[anchor], 1))
    weights.extend(dict.fromkeys(blocks[i] + blocks[anchor], 1) for i in (0, ring))
    targets.extend((Fraction(1, 2), *((coefficient * Fraction(3 * faces, 2),) * 2)))
    # Alternating nearest-neighbor edges avoid the demand-five pair and
    # cover both rings. Each matched pair needs six rows, attained by three per block.
    minimum = 3 * anchor + faces
    with patch.object(budget, "_doubled_cut_row_cover", wraps=budget._doubled_cut_row_cover) as cut:
        counts = sampling.minimum_robust_skeleton_risk_counts(space, targets, weights, max_additional_rows=minimum)
    cut.assert_not_called()
    assert sum(counts.values()) == faces * len(blocks) + minimum == 1556
    for chart, target in zip(weights, targets, strict=True):
        mass = Fraction(1, len(chart))
        assert sum(mass / counts[space.cell_id(vertex)] for vertex in chart) <= target


def test_tight_double_cover_probes_charge_the_shared_budget_once():
    from torch_bsf import _robust_bipartite_budget as budget
    from torch_bsf._robust_cut_budget import _ProportionalCutWork

    spend = _ProportionalCutWork(1000)
    # A chorded five-cycle has a fractional perfect matching and no
    # triangle containing the unmatched vertex for this greedy order.
    witness = dict.fromkeys(((0, 1), (2, 3), (1, 2), (3, 4), (0, 4), (0, 2)), 6)
    assert budget._plan_integral_cover_from_matching(range(5), witness, [6] * 5, 1000, spend, probe_allowance=20) is None
    assert spend.remaining == 1000

    shared_pair = {(0, 1): 6} | {(i, j): 6 for i in (0, 1) for j in (2, 3, 4)}
    assert budget._plan_integral_cover_from_matching(range(5), shared_pair, [6] * 5, 1000, spend) is None
    assert spend.remaining == 1000

    # The bipartition is balanced, but vertices 0 and 1 share their sole neighbor.
    deficient = dict.fromkeys(((0, 3), (1, 3), (2, 3), (2, 4), (2, 5)), 6)
    assert budget._plan_integral_cover_from_matching(range(6), deficient, [6] * 6, 1000, spend, probe_allowance=1000) is None
    assert 0 < spend.remaining < 1000

    before = spend.remaining
    plan = budget._plan_integral_cover_from_matching(range(5), witness, [6] * 5, before, spend, probe_allowance=before)
    assert plan is not None
    assert 0 < spend.remaining < before
    assert plan.work == 3 * 5 + 6 * len(witness)
    before = spend.remaining
    assert plan.run(spend) == dict.fromkeys(range(5), 6)
    assert spend.remaining == before - plan.work


@pytest.mark.parametrize(
    ("demands", "maxima"),
    [({(0, 1): 6, (0, 2): 6}, [6, 6, 6]), ({(0, 1): 4, (1, 2): 6}, [4, 6, 6])],
)
def test_tight_double_cover_rejects_linear_hall_obstructions_without_searching(demands, maxima):
    from torch_bsf import _robust_bipartite_budget as budget
    from torch_bsf._robust_cut_budget import _ProportionalCutWork

    spend = _ProportionalCutWork(1000)
    assert budget._plan_integral_cover_from_matching(range(3), demands, maxima, 1000, spend, probe_allowance=1000) is None
    assert spend.remaining == 1000


@pytest.mark.parametrize(("work", "calls"), [(30_000, 0), (300_000, 1)])
def test_connected_tight_double_cover_probes_only_with_a_cut_reserve(work, calls):
    from torch_bsf import _robust_bipartite_budget as budget
    from torch_bsf._robust_cut_budget import _ProportionalCutWork

    size = 17
    # The demand-six cycle is a witness. Two disjoint chord cycles
    # prevent the simple-cycle and root-forest shortcuts without adding
    # a tight triangle around any unmatched vertex.
    demands = {(min(i, j), max(i, j)): 6 for i in range(size) for j in ((i + 1) % size,)}
    demands.update({(0, 3): 6, (6, 9): 6, (0, 5): 5})
    spend = _ProportionalCutWork(work)
    with patch.object(budget, "_has_perfect_tight_double", wraps=budget._has_perfect_tight_double) as matching:
        counts = budget._minimum_detected_row_block_cover(demands, [0] * size, spend)
    assert matching.call_count == calls
    assert counts is not None
    assert sum(counts) == 3 * size
    assert all(counts[i] + counts[j] >= demand for (i, j), demand in demands.items())
    assert 0 < spend.remaining < work


def test_proportional_cover_retains_the_shared_cut_budget_on_repeated_hall_obstructions():
    from torch_bsf import _robust_bipartite_budget as budget

    components, width, faces = 155, 14, 4
    local = {(i, j): 2 for i in range(6) for j in range(6, width)}
    local[0, 1] = 1
    profiles = [
        tuple(
            (faces * (start + vertex) + offset, Fraction(2, 4 * faces - demand)) for vertex in edge for offset in range(faces)
        )
        for start in range(0, components * width, width)
        for edge, demand in local.items()
    ]
    floors = [1] * (components * width * faces)
    # Six disjoint cross-edges require twelve extra rows. Giving two
    # to each smaller-side block attains that bound and covers the weak edge.
    expected = len(floors) + 12 * components
    with patch.object(budget, "_has_perfect_tight_double", side_effect=AssertionError("threshold route needs its budget")):
        counts = sampling._minimum_proportional_bipartite_counts(profiles, floors, Fraction(1), expected)
    assert counts is not None
    assert sum(counts) == expected == 10540
    for profile in profiles:
        assert sum(coefficient / counts[face] for face, coefficient in profile) <= 1


def test_bipartite_tight_component_uses_matching_with_an_unrelated_odd_component():
    from torch_bsf import _robust_bipartite_budget as budget
    from torch_bsf._robust_cut_budget import _ProportionalCutWork

    first, second = (0, 4, 6), (2, 8, 9)
    edges = [(min(i, j), max(i, j)) for i in first for j in second]
    edges.extend(combinations((11, 13, 17), 2))
    width = 20
    work = _ProportionalCutWork(100)
    work.round_separately = True
    with patch.object(budget, "_minimum_bounded_evaluation_counts", side_effect=AssertionError("expected local matching")):
        offsets = budget._minimum_tight_edge_cover(width, edges, work)
    assert sum(offsets) - width == 5
    assert all(offsets[i] + offsets[j] >= 3 for i, j in edges)


def test_separately_reserved_bipartite_rounding_charges_additive_component_work():
    from torch_bsf._robust_bipartite_budget import _minimum_tight_edge_cover
    from torch_bsf._robust_cut_budget import _ProportionalCutWork

    first = [(0, 2), (0, 3), (1, 2)]
    second = [(4, 5)]
    width = 6
    charges: list[int] = []
    for component in (first, second):
        _minimum_tight_edge_cover(width, component, charges.append)
    work = _ProportionalCutWork(sum(charges))
    work.round_separately = True
    offsets = _minimum_tight_edge_cover(width, first + second, work)
    assert work.remaining == 0
    assert sum(offsets) - width == 3
    assert all(offsets[i] + offsets[j] >= 3 for i, j in first + second)


def test_connected_cut_source_and_neighbor_work_bound_covers_metered_cuts():
    from torch_bsf import _robust_bipartite_budget as budget

    rng = Random(816127)
    for size in (2, 3, 5, 8, 12):
        for _ in range(8):
            demands = {
                edge: rng.randrange(1, 10)
                for edge in combinations(range(size), 2)
                if edge[1] == edge[0] + 1 or rng.randrange(4) == 0
            }
            maxima, source, implications, flow = budget._doubled_cut_parameters(size, demands)
            arcs = budget._threshold_cut_arc_allowance(2 * source, implications)
            assert arcs is not None
            lower = budget._doubled_cut_minimum_work(source, flow, arcs)
            lower += budget._doubled_cut_source_neighbor_work(maxima, demands, source, flow)
            charged: list[int] = []
            assert budget._doubled_cut_row_cover(maxima, demands, implications, charged.append) is not None
            assert lower <= sum(charged)


def test_signed_demand_parities_bound_all_matching_phases():
    from torch_bsf import _robust_bipartite_budget as budget

    width = 96
    ring = {(min(i, j), max(i, j)) for i in range(width) for j in ((i + 1) % width,)}
    chords = {(min(i, j), max(i, j)) for i in range(width) for j in ((i + 2) % width,)}
    demands = dict.fromkeys(ring, 7) | dict.fromkeys(chords, 6)
    bound = budget._bounded_tight_rounding_work(demands)
    assert bound is not None
    work: list[int] = []
    counts = budget._minimum_tight_edge_cover(width, sorted(ring), work.append)
    assert sum(counts) - width == width // 2
    assert sum(work) <= bound
    assert budget._bounded_tight_rounding_work(dict.fromkeys(ring | chords, 7)) is None


def _mixed_rounding_block_demands() -> dict[tuple[int, int], int]:
    # The cycle square has consistent demand labels but has triangles.
    demands = {(min(i, j), max(i, j)): 4 - step for i in range(6) for step in (1, 2) for j in ((i + step) % 6,)}
    # This bipartite block has an odd demand-parity sum on a four-cycle.
    demands.update({(u, v): 3 for u, v in ((0, 6), (0, 7), (6, 8), (6, 9), (7, 8), (7, 9))})
    demands[0, 6] = 2
    return demands


def test_mixed_blocks_certify_bipartite_tight_rounding():
    from torch_bsf import _robust_bipartite_budget as budget
    from torch_bsf._robust_cover import _adjacency

    demands = _mixed_rounding_block_demands()
    neighbors = _adjacency(tuple(demands))
    assert not budget._consistent_rounding_parities(neighbors, demands, 0)
    assert budget._rooted_cactus_blocks(neighbors, 0) is None
    assert budget._bounded_tight_rounding_work(demands) == 246

    # A nonbipartite tight cycle in one block cannot borrow the cactus
    # guarantee when another block is not a cycle or bridge.
    with_odd_tight_triangle = demands | {(0, 10): 3, (10, 11): 3, (0, 11): 3}
    assert budget._bounded_tight_rounding_work(with_odd_tight_triangle) is None


def test_mixed_block_matching_agrees_with_brute_force_rounding(monkeypatch):
    from torch_bsf import _robust_bipartite_budget as budget

    def unexpected(*args):
        pytest.fail("certified tight edges should use bipartite matching")

    monkeypatch.setattr(budget, "_edge_components", unexpected)
    rng = Random(20261203)
    support = _mixed_rounding_block_demands()
    for _ in range(50):
        width = 10
        doubled = tuple(rng.randrange(2, 10) for _ in range(width))
        labels = tuple(rng.randrange(2) for _ in range(6))
        demands = {}
        for u, v in support:
            largest = (doubled[u] + doubled[v]) // 2
            parity = (labels[u] ^ labels[v]) if v < 6 else rng.randrange(2)
            demands[u, v] = largest - (largest - parity) % 2
        floors = tuple(value // 2 for value in doubled)
        tight = [edge for edge, demand in demands.items() if sum(floors[v] for v in edge) < demand]
        bound = budget._bounded_tight_rounding_work(demands)
        assert bound is not None
        charged: list[int] = []
        counts = budget._minimum_tight_edge_cover(width, tight, charged.append)
        choices = (range(lo, (value + 1) // 2 + 1) for lo, value in zip(floors, doubled, strict=True))
        expected = min(
            sum(try_counts)
            for try_counts in product(*choices)
            if all(try_counts[u] + try_counts[v] >= demand for (u, v), demand in demands.items())
        )
        witness = tuple(lo + bump - 1 for lo, bump in zip(floors, counts, strict=True))
        assert sum(witness) == expected
        assert all(witness[u] + witness[v] >= demand for (u, v), demand in demands.items())
        assert sum(charged) <= bound


def test_public_robust_sampling_certifies_mixed_rounding_blocks(monkeypatch):
    from torch_bsf import _robust_bipartite_budget as budget

    copies, width, faces = 4, 10, 8
    mixed = _mixed_rounding_block_demands()
    demands = {(u + start, v + start): demand for start in range(0, copies * width, width) for (u, v), demand in mixed.items()}
    demands.update({(i - width, i): 2 for i in range(width, copies * width, width)})
    domain = SimploidalSet()
    blocks = [[domain.add_vertex() for _ in range(faces)] for _ in range(copies * width)]
    space = BezierSpace.on_set(domain, degree=1)
    coefficient = Fraction(1, 2 * faces)
    weights = [dict.fromkeys(blocks[i] + blocks[j], 1) for i, j in demands]
    targets = [coefficient * (2 * faces - Fraction(demand, 2)) for demand in demands.values()]
    bound = budget._bounded_tight_rounding_work
    reserves = []

    def checked(demands):
        reserve = bound(demands)
        assert reserve is not None
        reserves.append(reserve)
        return reserve

    monkeypatch.setattr(budget, "_bounded_tight_rounding_work", checked)
    # Each pair in a disjoint matching of demand three needs three rows.
    minimum = copies * (width // 2) * 3
    counts = sampling.minimum_robust_skeleton_risk_counts(space, targets, weights, max_additional_rows=minimum)
    assert sum(counts.values()) == copies * width * faces + minimum
    assert len(reserves) == 1
    for chart, target in zip(weights, targets, strict=True):
        assert sum(coefficient / counts[space.cell_id(vertex)] for vertex in chart) <= target


def _triangle_and_bipartite_rounding_edges() -> tuple[tuple[int, int], ...]:
    return (
        *combinations((0, 1, 2), 2),
        *((i, j) for i in (3, 4, 5) for j in (6, 7, 8)),
        *combinations((9, 10, 11), 2),
        (0, 3),
        (6, 9),
    )


def test_mixed_tight_block_rounding_matches_brute_force(monkeypatch):
    from torch_bsf import _robust_bipartite_budget as budget

    rng = Random(797177)

    def unexpected(*args, **kwargs):
        pytest.fail("these connected blocks should use the mixed cover")

    monkeypatch.setattr(budget, "_minimum_bounded_evaluation_counts", unexpected)
    for _ in range(60):
        edges = list(combinations(range(4), 2))
        root = rng.randrange(4)
        # A bipartite K2,3 block attached to one clique vertex.
        edges.extend((i, j) for i in (root, 4) for j in (5, 6, 7))
        size = 8
        if rng.choice((False, True)):
            root = rng.randrange(size)
            cycle = (root, 8, 9, 10, 11)
            edges.extend(zip(cycle, cycle[1:] + cycle[:1], strict=True))
            size = 12
        labels = list(range(size))
        rng.shuffle(labels)
        edges = [(min(labels[u], labels[v]), max(labels[u], labels[v])) for u, v in edges]
        rng.shuffle(edges)
        counts = budget._minimum_tight_edge_cover(size, edges, budget._ProportionalCutWork(10_000))
        assert all(counts[u] + counts[v] >= 3 for u, v in edges)
        expected = min(sum(choice) for choice in product((0, 1), repeat=size) if all(choice[u] or choice[v] for u, v in edges))
        assert sum(counts) - size == expected


def test_mixed_tight_rounding_keeps_the_generic_and_reconstruction_allowances(monkeypatch):
    from torch_bsf import _robust_bipartite_budget as budget
    from torch_bsf._robust_cover import _adjacency

    edges = _triangle_and_bipartite_rounding_edges()
    # Each of the two bipartite state solves has at most five remaining
    # vertices and six edges. The triangles and bridges just use scans.
    bound = 8 * len(edges) + 2 * budget._matching_phase_work_bound(5, 6)
    reconstruction = 51
    generic = budget._minimum_bounded_evaluation_counts
    seen = []

    def checked_generic(size, edges, *, charge):
        seen.append(charge.remaining)
        return generic(size, edges, charge=charge)

    monkeypatch.setattr(budget, "_minimum_bounded_evaluation_counts", checked_generic)
    for available in (bound, bound - 1):
        spend = budget._ProportionalCutWork(available + reconstruction)
        spend.reconstruction_fixed_work = reconstruction
        counts = budget._minimum_tight_edge_cover(12, edges, spend)
        assert sum(counts) == 19
        assert spend.remaining >= reconstruction
    assert seen == [bound - 1 + reconstruction]

    # A square of a six-cycle is neither bipartite, a clique nor a cycle.
    unsupported = (
        *edges,
        *(
            (i, j)
            for i, j in (
                (0, 12),
                (12, 13),
                (13, 14),
                (14, 15),
                (15, 16),
                (0, 16),
                (0, 13),
                (12, 14),
                (13, 15),
                (14, 16),
                (0, 15),
                (12, 16),
            )
        ),
    )
    spend = budget._ProportionalCutWork(1_000)
    assert budget._try_tight_block_cover(unsupported, _adjacency(unsupported), spend, whole_graph=True) is None
    assert spend.remaining == 1_000


def test_tight_rounding_preserves_cactus_witness_and_charge():
    from torch_bsf import _robust_bipartite_budget as budget

    edges = tuple(edge for i in (1, 3, 5) for edge in ((0, i), (i, i + 1), (0, i + 1)))
    charged: list[int] = []
    cactus = budget._minimum_tight_edge_cover(7, edges, charged.append)
    spend = budget._ProportionalCutWork(100)
    spend.reconstruction_fixed_work = 50
    assert budget._minimum_tight_edge_cover(7, edges, spend) == cactus
    assert charged == [len(edges)]
    assert spend.remaining == 100 - len(edges)


def test_public_robust_sampling_rounds_mixed_tight_blocks_within_the_shared_budget(monkeypatch):
    from torch_bsf import _robust_bipartite_budget as budget

    copies, width, faces = 24, 12, 8
    tile = _triangle_and_bipartite_rounding_edges()
    edges = [(u + start, v + start) for start in range(0, copies * width, width) for u, v in tile]
    edges.extend((i - 1, i) for i in range(width, copies * width, width))
    domain = SimploidalSet()
    blocks = [[domain.add_vertex() for _ in range(faces)] for _ in range(copies * width)]
    space = BezierSpace.on_set(domain, degree=1)
    coefficient = Fraction(1, 2 * faces)
    weights = [dict.fromkeys(blocks[i] + blocks[j], 1) for i, j in edges]
    target = coefficient * (2 * faces - Fraction(3, 2))
    # Each triangle needs five rows and the K3,3 needs nine.
    minimum = 19 * copies

    def unexpected(*args, **kwargs):
        pytest.fail("the mixed cover should avoid generic branch search")

    monkeypatch.setattr(budget, "_minimum_bounded_evaluation_counts", unexpected)
    counts = sampling.minimum_robust_skeleton_risk_counts(space, target, weights, max_additional_rows=minimum)
    assert sum(counts.values()) == copies * width * faces + minimum == 2760
    for chart in weights:
        assert sum(coefficient / counts[space.cell_id(vertex)] for vertex in chart) <= target


def _two_terminal_tight_gadget_edges(copies, degree, *, split_core=False, private_shore=2):
    shore = copies // 2 if split_core else copies
    edges = [(i, copies + i // shore * shore + (i + shift) % shore) for i in range(copies) for shift in range(1, degree + 1)]
    start = 2 * copies
    for first in range(copies):
        second = copies + (first + shore) % copies
        size = private_shore if isinstance(private_shore, int) else private_shore[first]
        left = tuple(range(start, start + size))
        right = tuple(range(start + size, start + 2 * size))
        hubs = range(start + 2 * size, start + 3 * size - 1)
        edges.extend(product(left, right))
        edges.extend(product(left + right, hubs))
        edges.extend((first, i) for i in left)
        edges.extend((second, i) for i in right)
        start += 3 * size - 1
    return edges


def test_public_robust_sampling_rounds_mixed_tripartite_private_gadgets():
    from torch_bsf import _robust_bipartite_budget as budget
    from torch_bsf import _robust_two_terminal_cover as terminal

    small, large, faces = 15, 20, 8
    domain = SimploidalSet()
    blocks = [[domain.add_vertex() for _ in range(faces)] for _ in range(7 * small + 10 * large)]
    space = BezierSpace.on_set(domain, degree=1)
    edges = _two_terminal_tight_gadget_edges(small + large, 14, private_shore=[2] * small + [3] * large)
    adjacency = budget._adjacency(edges)
    credit = 4 * len(edges)
    trial = budget._ProportionalCutWork(credit)
    plan = terminal._plan_two_terminal_cover(adjacency, trial)
    assert isinstance(plan, terminal._TwoTerminalPlan) and len(plan.gadgets) == small + large
    needed = credit - trial.remaining
    assert terminal._plan_two_terminal_cover(adjacency, budget._ProportionalCutWork(needed)) == plan
    with pytest.raises(budget._RobustSpecializationUnavailable, match="work limit"):
        terminal._plan_two_terminal_cover(adjacency, budget._ProportionalCutWork(needed - 1))

    weights = [dict.fromkeys(blocks[i] + blocks[j], 1) for i, j in edges]
    target = 1 - Fraction(3, 4 * faces)
    # The added port edges form a perfect matching. The small pieces require
    # three private rows and the large pieces require five private rows.
    minimum = 11 * small + 16 * large
    with patch.object(budget, "_minimum_connected_evaluation_counts", side_effect=AssertionError("expected mixed cover")):
        counts = sampling.minimum_robust_skeleton_risk_counts(space, target, weights, max_additional_rows=minimum)
        with pytest.raises(ValueError, match="No robust design meets its targets within max_additional_rows"):
            sampling.minimum_robust_skeleton_risk_counts(space, target, weights, max_additional_rows=minimum - 1)
    assert sum(counts.values()) == 2925
    assert all(sum(Fraction(1, 2 * faces * counts[space.cell_id(vertex)]) for vertex in chart) <= target for chart in weights)


def test_two_terminal_five_vertex_recognition_keeps_its_degree_six_core():
    from torch_bsf import _robust_bipartite_budget as budget
    from torch_bsf import _robust_two_terminal_cover as terminal

    copies = 48
    edges = _two_terminal_tight_gadget_edges(copies, 12)
    edges = [(i, j) for i, j in edges if i != 0 or j not in range(copies + 5, copies + 13)]
    neighbors = budget._adjacency(edges)
    assert len(neighbors[0]) == 6
    work = 4352
    with patch.object(terminal, "_mixed_tripartite_plan", side_effect=AssertionError("expected old five-vertex route")):
        trial = budget._ProportionalCutWork(work)
        plan = terminal._plan_two_terminal_cover(neighbors, trial)
        assert isinstance(plan, terminal._TwoTerminalPlan) and 0 in plan.core
        assert trial.remaining == 0
        with pytest.raises(budget._RobustSpecializationUnavailable, match="work limit"):
            terminal._plan_two_terminal_cover(neighbors, budget._ProportionalCutWork(work - 1))


@pytest.mark.parametrize(
    "reason", ("unfunded", "crossed_private", "crossed_large", "private_port", "nonbipartite_quotient", "degree_five_core")
)
def test_mixed_tripartite_recognition_declines_without_matching(reason):
    from torch_bsf import _robust_bipartite_budget as budget

    small, large, degree = (32, 12, 12) if reason == "unfunded" else (15, 20, 14)
    copies = small + large
    edges = _two_terminal_tight_gadget_edges(copies, degree, private_shore=[2] * small + [3] * large)
    if reason == "crossed_private":
        first, second = 2 * copies, 2 * copies + 5 * small
        edges.remove((first, first + 2))
        edges.remove((second, second + 3))
        edges.extend(((first, second + 3), (second, first + 2)))
    elif reason == "crossed_large":
        first = 2 * copies + 5 * small + 8 * (large - 2)
        second = first + 8
        edges.remove((first, first + 3))
        edges.remove((second, second + 3))
        edges.extend(((first, second + 3), (second, first + 3)))
    elif reason == "private_port":
        # A valid small piece can have a degree-six port in the original
        # partition. It cannot use a vertex moved into a private piece.
        first = 2 * copies
        last = first + 5 * small + 8 * (large - 1)
        hub = last + 6
        edges.remove((0, first))
        edges.remove((0, first + 1))
        edges.remove((last, hub))
        edges.remove((last + 1, hub))
        edges.extend(((first, hub), (first + 1, hub), (0, last), (0, last + 1)))
    elif reason == "nonbipartite_quotient":
        edges.append((0, 1))
    elif reason == "degree_five_core":
        edges = [(i, j) for i, j in edges if i != 0 or j not in range(copies + 4, copies + 15)]
    work = 100_000
    spend = budget._ProportionalCutWork(work)
    with patch.object(budget, "_bipartite_tight_cover", side_effect=AssertionError("matched an unadmitted quotient")):
        assert budget._try_two_terminal_tight_cover(budget._adjacency(edges), len(edges), spend) is None
    assert spend.remaining == work


@pytest.mark.parametrize("layout", ("one_core", "two_cores", "relabelled_cores"))
def test_public_robust_sampling_rounds_two_terminal_tight_gadgets(layout):
    from torch_bsf import _robust_bipartite_budget as budget

    copies, faces = 48, 8
    domain = SimploidalSet()
    blocks = [[domain.add_vertex() for _ in range(faces)] for _ in range(7 * copies)]
    space = BezierSpace.on_set(domain, degree=1)
    edges = _two_terminal_tight_gadget_edges(copies, degree=12, split_core=layout != "one_core")
    if layout == "relabelled_cores":
        shore = copies // 2
        # Swap both shores of the second core component. Terminal edges
        # still make the augmented core bipartite.
        relabel = [(i + copies) % (2 * copies) if i < 2 * copies and i // shore % 2 else i for i in range(7 * copies)]
        edges = [(relabel[i], relabel[j]) for i, j in edges]
    weights = [dict.fromkeys(blocks[i] + blocks[j], 1) for i, j in edges]
    target = 1 - Fraction(3, 4 * faces)
    minimum = 11 * copies
    with (
        patch.object(budget, "_try_two_terminal_tight_cover", wraps=budget._try_two_terminal_tight_cover) as solve,
        patch.object(
            budget, "_minimum_connected_evaluation_counts", side_effect=AssertionError("expected compressed core cover")
        ),
    ):
        counts = sampling.minimum_robust_skeleton_risk_counts(space, target, weights, max_additional_rows=minimum)
        with pytest.raises(ValueError, match="No robust design meets its targets within max_additional_rows"):
            sampling.minimum_robust_skeleton_risk_counts(space, target, weights, max_additional_rows=minimum - 1)
    assert solve.call_count == 2
    assert sum(counts.values()) == 3216
    assert all(sum(Fraction(1, 2 * faces * counts[space.cell_id(vertex)]) for vertex in chart) <= target for chart in weights)


@pytest.mark.parametrize(
    ("remove", "add"),
    (
        (None, ((0, 1), (0, 2), (1, 2))),
        (((24, 26), (29, 31)), ((24, 29), (26, 31))),
        (((0, 24), (0, 25)), ((12, 24), (12, 25))),
        (((0, 24),), ((12, 24),)),
        (((24, 26), (25, 27)), ((24, 25), (26, 27))),
    ),
    ids=("no_core", "joined_private_groups", "one_port", "unequal_port_groups", "wrong_cross_edges"),
)
def test_two_terminal_cover_refuses_malformed_private_groups_without_spending(remove, add):
    from torch_bsf import _robust_bipartite_budget as budget

    edges = set(add)
    if remove is not None:
        edges.update(set(_two_terminal_tight_gadget_edges(12, 10)).difference(remove))
    neighbors = budget._adjacency(edges)
    spend = budget._ProportionalCutWork(80_000)
    with patch.object(budget, "_bipartite_tight_cover", side_effect=AssertionError("matched an invalid core")):
        assert budget._try_two_terminal_tight_cover(neighbors, len(edges), spend) is None
    assert spend.remaining == 80_000


def test_public_robust_sampling_rounds_eight_vertex_two_terminal_gadgets():
    from torch_bsf import _robust_bipartite_budget as budget
    from torch_bsf import _robust_two_terminal_cover as terminal

    copies, faces = 32, 8
    domain = SimploidalSet()
    blocks = [[domain.add_vertex() for _ in range(faces)] for _ in range(10 * copies)]
    space = BezierSpace.on_set(domain, degree=1)
    edges = _two_terminal_tight_gadget_edges(copies, degree=12, private_shore=3)
    credit = 4 * len(edges)
    trial = budget._ProportionalCutWork(credit)
    plan = terminal._plan_two_terminal_cover(budget._adjacency(edges), trial)
    assert isinstance(plan, terminal._TwoTerminalPlan) and plan.augmented_edges == 13 * copies
    assert credit - trial.remaining == 152 * copies
    weights = [dict.fromkeys(blocks[i] + blocks[j], 1) for i, j in edges]
    target = 1 - Fraction(3, 4 * faces)
    # A perfect core matching requires one core row per gadget. Each
    # hardened port edge leaves a private optimum of five rows.
    minimum = 16 * copies
    with (
        patch.object(budget, "_try_two_terminal_tight_cover", wraps=budget._try_two_terminal_tight_cover) as solve,
        patch.object(budget, "_minimum_connected_evaluation_counts", side_effect=AssertionError("expected compressed core")),
    ):
        counts = sampling.minimum_robust_skeleton_risk_counts(space, target, weights, max_additional_rows=minimum)
        with pytest.raises(ValueError, match="No robust design meets its targets within max_additional_rows"):
            sampling.minimum_robust_skeleton_risk_counts(space, target, weights, max_additional_rows=minimum - 1)
    assert solve.call_count == 2
    assert sum(counts.values()) == 3072
    assert all(sum(Fraction(1, 2 * faces * counts[space.cell_id(vertex)]) for vertex in chart) <= target for chart in weights)


@pytest.mark.parametrize("reason", ("recognition credit", "private shape"))
def test_eight_vertex_terminal_recognition_refuses_without_a_matching_debit(reason):
    from torch_bsf import _robust_bipartite_budget as budget
    from torch_bsf import _robust_two_terminal_cover as terminal

    copies = 32
    edges = _two_terminal_tight_gadget_edges(copies, degree=9, private_shore=3)
    if reason == "private shape":
        edges = _two_terminal_tight_gadget_edges(copies, degree=12, private_shore=3)
        start = 2 * copies
        # Preserve every degree while replacing two cross edges by edges
        # inside the two private shores.
        edges.remove((start, start + 3))
        edges.remove((start + 1, start + 4))
        edges.extend(((start, start + 1), (start + 3, start + 4)))
    neighbors = budget._adjacency(edges)
    trial = budget._ProportionalCutWork(20_000)
    plan = terminal._plan_two_terminal_cover(neighbors, trial)
    if reason == "recognition credit":
        assert plan is not None
        assert 20_000 - trial.remaining == 146 * copies > 4 * len(edges)
    else:
        assert plan is None
    spend = budget._ProportionalCutWork(100_000)
    with patch.object(budget, "_bipartite_tight_cover", side_effect=AssertionError("recognition must finish first")):
        assert budget._try_two_terminal_tight_cover(neighbors, len(edges), spend) is None
    assert spend.remaining == 100_000


def _two_terminal_equality_edges(copies: int) -> list[tuple[int, int]]:
    edges: list[tuple[int, int]] = []
    for i in range(copies):
        for offset in range(6):
            j = copies + (i + offset) % copies
            edges.extend(((3 * i, 3 * j), (3 * i + 1, 3 * j + 1)))
    for i in range(2 * copies):
        edges.extend(((3 * i, 3 * i + 2), (3 * i + 1, 3 * i + 2)))
    edges.extend((3 * i, 3 * i + 1) for shore in (0, copies) for i in range(shore, shore + copies // 4))
    return edges


@pytest.mark.parametrize(("copies", "reverse", "expected"), ((24, False, 1374), (32, False, 1832), (32, True, 1832)))
def test_public_robust_sampling_rounds_two_terminal_equality_centers(copies, reverse, expected):
    from torch_bsf import _robust_bipartite_budget as budget

    faces = 8
    width = 6 * copies
    edges = _two_terminal_equality_edges(copies)
    if reverse:
        edges = [(width - 1 - j, width - 1 - i) for i, j in edges]
    domain = SimploidalSet()
    blocks = [[domain.add_vertex() for _ in range(faces)] for _ in range(width)]
    space = BezierSpace.on_set(domain, degree=1)
    weights = [dict.fromkeys(blocks[i] + blocks[j], 1) for i, j in edges]
    target = 1 - Fraction(3, 4 * faces)
    # There are 2r centers, 2k forced pairs, and r-k identity matching
    # edges after removing those pairs. Round up 3r+k of the 6r blocks.
    minimum = 9 * copies + copies // 4
    with (
        patch.object(budget, "_solve_equality_terminal_cover", wraps=budget._solve_equality_terminal_cover) as solve,
        patch.object(budget, "_minimum_connected_evaluation_counts", side_effect=AssertionError("expected equality cover")),
    ):
        counts = sampling.minimum_robust_skeleton_risk_counts(space, target, weights, max_additional_rows=minimum)
        with pytest.raises(ValueError, match="No robust design meets its targets within max_additional_rows"):
            sampling.minimum_robust_skeleton_risk_counts(space, target, weights, max_additional_rows=minimum - 1)
    assert solve.call_count == 2
    assert sum(counts.values()) == expected
    assert all(sum(Fraction(1, 2 * faces * counts[space.cell_id(vertex)]) for vertex in chart) <= target for chart in weights)


def test_two_terminal_equality_cover_reserves_complete_work_before_matching():
    from torch_bsf import _robust_bipartite_budget as budget
    from torch_bsf import _robust_two_terminal_cover as terminal

    copies = 32
    edges = _two_terminal_equality_edges(copies)
    neighbors = budget._adjacency(edges)
    credit = 4 * len(edges)
    trial = budget._ProportionalCutWork(credit)
    plan = terminal._plan_two_terminal_cover(neighbors, trial)
    assert isinstance(plan, terminal._EqualityTerminalPlan)
    recognition = credit - trial.remaining
    assert recognition == 1536 and len(plan.core) == 48 and plan.augmented_edges == 258
    reconstruction = 87
    width = len(plan.core)
    quoted = (
        recognition
        + 12 * (len(neighbors) + len(edges))
        + (width + 2 * plan.augmented_edges) * width.bit_length()
        + budget._matching_phase_work_bound(width, plan.augmented_edges)
        + reconstruction
    )
    for limit in (quoted - 1, quoted):
        spend = budget._ProportionalCutWork(limit)
        spend.reconstruction_fixed_work = reconstruction
        with patch.object(budget, "_bipartite_tight_cover", wraps=budget._bipartite_tight_cover) as match:
            selected = budget._try_two_terminal_tight_cover(neighbors, len(edges), spend)
        if limit < quoted:
            match.assert_not_called()
            assert selected is None and spend.remaining == limit
        else:
            match.assert_called_once()
            assert selected is not None and len(selected) == 104
            assert all(i in selected or j in selected for i, j in edges)
            assert spend.remaining >= reconstruction


@pytest.mark.parametrize("reason", ("shared_port", "nonbipartite_quotient", "already_bipartite"))
def test_two_terminal_equality_cover_rejects_unsuitable_support_without_debit(reason):
    from torch_bsf import _robust_bipartite_budget as budget

    copies = 16
    edges = _two_terminal_equality_edges(copies)
    if reason == "shared_port":
        edges.extend(((0, 6 * copies), (3, 6 * copies)))
    elif reason == "nonbipartite_quotient":
        edges.append((12, 15))
    else:
        edges = [(i, j) for i, j in edges if i // 3 != j // 3 or j % 3 == 2]
    limit = 100_000
    spend = budget._ProportionalCutWork(limit)
    with patch.object(budget, "_bipartite_tight_cover", wraps=budget._bipartite_tight_cover) as match:
        selected = budget._try_two_terminal_tight_cover(budget._adjacency(edges), len(edges), spend)
    match.assert_not_called()
    assert selected is None and spend.remaining == limit


def _three_port_hub_tight_edges(shore, degree, forced):
    edges = [
        (7 * left + port, 7 * (shore + (left + shift) % shore) + port)
        for left in range(shore)
        for shift in range(degree)
        for port in range(3)
    ]
    for group in range(2 * shore):
        start = 7 * group
        edges.extend((start + port, start + port + 3) for port in range(3))
        edges.extend((start + port + 3, start + 6) for port in range(3))
        if group % shore < forced:
            edges.append((start, start + 1))
    return edges


@pytest.mark.parametrize("relabel", (False, True))
def test_public_robust_sampling_rounds_three_port_hubs(relabel):
    from torch_bsf import _robust_bipartite_budget as budget

    shore, degree, forced, faces = 24, 12, 4, 8
    width = 14 * shore
    edges = _three_port_hub_tight_edges(shore, degree, forced)
    if relabel:
        rng = Random(371)
        labels = list(range(width))
        rng.shuffle(labels)
        edges = [(labels[i], labels[j]) for i, j in edges]
        rng.shuffle(edges)
    domain = SimploidalSet()
    blocks = [[domain.add_vertex() for _ in range(faces)] for _ in range(width)]
    space = BezierSpace.on_set(domain, degree=1)
    weights = [dict.fromkeys(blocks[i] + blocks[j], 1) for i, j in edges]
    target = 1 - Fraction(3, 4 * faces)
    # A fractional perfect matching proves the unit-cover rounding lower
    # bound. Each hub costs three, and the forced classes plus the remaining
    # diagonal matching require another shore + forced selected classes.
    minimum = 21 * shore + forced
    with patch.object(budget, "_solve_hub_terminal_cover", wraps=budget._solve_hub_terminal_cover) as solve:
        counts = sampling.minimum_robust_skeleton_risk_counts(space, target, weights, max_additional_rows=minimum)
        with pytest.raises(ValueError, match="No robust design meets its targets within max_additional_rows"):
            sampling.minimum_robust_skeleton_risk_counts(space, target, weights, max_additional_rows=minimum - 1)
    assert solve.call_count == 2
    assert sum(counts.values()) == 3196
    assert all(sum(Fraction(1, 2 * faces * counts[space.cell_id(vertex)]) for vertex in chart) <= target for chart in weights)


@pytest.mark.parametrize("reason", ("shared_port", "odd_quotient", "mixed_center", "joined_hubs", "unforced", "underfunded"))
def test_three_port_hub_cover_refuses_without_spending(reason):
    from torch_bsf import _robust_bipartite_budget as budget

    forced = 0 if reason == "unforced" else 4
    edges = _three_port_hub_tight_edges(24, 12, forced)
    if reason == "shared_port":
        edges.remove((7, 10))
        edges.append((0, 10))
    elif reason == "odd_quotient":
        edges.append((7 * 8, 7 * 9))
    elif reason == "mixed_center":
        edges.extend(((0, 336), (7, 336)))
    elif reason == "joined_hubs":
        # Keep all degrees while making two hubs adjacent in place of arms.
        edges.remove((3, 6))
        edges.remove((10, 13))
        edges.extend(((6, 13), (3, 10)))
    neighbors = budget._adjacency(edges)
    work = 29_000 if reason == "underfunded" else 233_105
    spend = budget._ProportionalCutWork(work)
    with patch.object(budget, "_bipartite_tight_cover", side_effect=AssertionError("matched an unadmitted quotient")):
        assert budget._try_two_terminal_tight_cover(neighbors, len(edges), spend) is None
    assert spend.remaining == work


def _guarded_square_tight_edges(copies: int, degree: int) -> list[tuple[int, int]]:
    interior = tuple(product((0, 1), (2, 3))) + tuple(product((4, 5), (6, 7)))
    interior += ((4, 0), (4, 2), (0, 8), (2, 9))
    edges = [(i, copies + (i + j) % copies) for i in range(copies) for j in range(1, degree + 1)]
    for i in range(copies):
        start = 2 * copies + 8 * i
        indices = [*range(start, start + 8), i, copies + i]
        edges.extend((indices[a], indices[b]) for a, b in interior)
    return edges


def _guarded_hexagon_tight_edges(
    copies: int, degree: int, *, main_size: int = 6, guard_size: int = 4
) -> list[tuple[int, int]]:
    private = main_size + guard_size
    interior = tuple((i, (i + 1) % main_size) for i in range(main_size))
    interior += tuple((main_size + i, main_size + (i + 1) % guard_size) for i in range(guard_size))
    interior += ((main_size, 0), (main_size, 1), (0, private), (1, private + 1))
    edges = [(i, copies + (i + shift) % copies) for i in range(copies) for shift in range(1, degree + 1)]
    for i in range(copies):
        start = 2 * copies + private * i
        indices = [*range(start, start + private), i, copies + i]
        edges.extend((indices[a], indices[b]) for a, b in interior)
    return edges


def _small_boundary_tight_graph(shore_size):
    size = 2 * shore_size
    edges = list(product(range(shore_size), range(shore_size, size)))
    for offset in range(shore_size):
        for width in (3, 4):
            vertices = range(size, size + width)
            edges.extend(combinations(vertices, 2))
            ports = ((offset + j) % shore_size + shore_size * (offset % 3 if offset % 3 < 2 else j % 2) for j in range(width))
            edges.extend(zip(ports, vertices, strict=True))
            size += width
    return size, edges


@pytest.mark.parametrize("seed", (None, 3))
@pytest.mark.parametrize(
    "shore_size,minimum,total", ((10, 153, 873), (12, 184, 1048), (13, 199, 1135), (14, 214, 1222), (16, 245, 1397))
)
def test_public_robust_sampling_conditions_on_small_tight_boundary(seed, shore_size, minimum, total):
    from torch_bsf import _robust_bipartite_budget as budget

    size, edges = _small_boundary_tight_graph(shore_size)
    labels = list(range(size))
    if seed is not None:
        Random(seed).shuffle(labels)
    faces = 8
    domain = SimploidalSet()
    blocks = [[domain.add_vertex() for _ in range(faces)] for _ in range(size)]
    space = BezierSpace.on_set(domain, degree=1)
    weights = [dict.fromkeys(blocks[labels[i]] + blocks[labels[j]], 1) for i, j in edges]
    target = 1 - Fraction(3, 4 * faces)
    with (
        patch.object(budget, "_minimum_connected_evaluation_counts", side_effect=AssertionError("expected small boundary")),
        patch.object(budget, "_solve_gray_boundary_cover", wraps=budget._solve_gray_boundary_cover) as gray,
        patch.object(budget, "_solve_clique_boundary_cover", wraps=budget._solve_clique_boundary_cover) as clique,
    ):
        counts = sampling.minimum_robust_skeleton_risk_counts(space, target, weights, max_additional_rows=minimum)
        with pytest.raises(ValueError, match="No robust design meets its targets within max_additional_rows"):
            sampling.minimum_robust_skeleton_risk_counts(space, target, weights, max_additional_rows=minimum - 1)
    assert gray.call_count == (2 if 12 <= shore_size <= 13 else 0)
    assert clique.call_count == (2 if shore_size >= 14 else 0)
    assert sum(counts.values()) == total
    assert all(sum(Fraction(1, 2 * faces * counts[space.cell_id(vertex)]) for vertex in chart) <= target for chart in weights)


@pytest.mark.parametrize("reason", ("oversized", "no_shore", "noncomplete", "wide_component", "unfunded", "funded"))
def test_small_tight_boundary_reserves_the_full_cover(reason):
    from torch_bsf import _robust_bipartite_budget as budget
    from torch_bsf import _robust_two_terminal_cover as terminal

    size, edges = _small_boundary_tight_graph(17 if reason == "oversized" else 10)
    if reason == "no_shore":
        size = 8
        edges = [*combinations(range(3), 2), *combinations(range(3, 7), 2), *product(range(7), (7,))]
    elif reason == "noncomplete":
        edges.remove((0, 10))
    if reason == "wide_component":
        edges.append((20, 27))
    neighbors = budget._adjacency(edges)
    trial = budget._ProportionalCutWork(4 * len(edges))
    plan = terminal._plan_two_terminal_cover(neighbors, trial)
    if reason in ("funded", "unfunded"):
        assert isinstance(plan, terminal._SmallBoundaryPlan)
        assert sum(len(piece.vertices) for piece in plan.pieces) + len(plan.left | plan.right) == size
        if reason == "funded":
            available = 4 * len(edges) - trial.remaining + 12 * (size + len(edges)) + plan.work + 53
        else:
            ranking = terminal._plan_gray_boundary_cover(neighbors, plan, trial)
            assert ranking is not None
            available = 4 * len(edges) - trial.remaining + 12 * (size + len(edges)) + ranking.work + 52
    else:
        assert plan is None
        available = 1 << 20
    meter = budget._ProportionalCutWork(available)
    meter.reconstruction_fixed_work = 53
    cover = budget._try_two_terminal_tight_cover(neighbors, len(edges), meter)
    if reason == "funded":
        assert cover is not None and len(cover) == 63
        assert all(u in cover or v in cover for u, v in edges)
        assert meter.remaining == 53
    else:
        assert cover is None and meter.remaining == available


def test_gray_tight_boundary_reserves_work_and_uses_old_witness():
    from torch_bsf import _robust_bipartite_budget as budget
    from torch_bsf import _robust_two_terminal_cover as terminal

    size, edges = _small_boundary_tight_graph(12)
    # Preserve degrees but give each of these private vertices two distinct
    # hub neighbors. Their forced bits must survive either hub being removed.
    edges.remove((24, 25))
    edges.extend(((2, 24), (14, 25)))
    neighbors = budget._adjacency(edges)
    trial = budget._ProportionalCutWork(4 * len(edges))
    plan = terminal._plan_two_terminal_cover(neighbors, trial)
    assert isinstance(plan, terminal._SmallBoundaryPlan)
    ranking_work = 8 * 24 + 2 * (12 * 11)
    thin = budget._ProportionalCutWork(ranking_work - 1)
    assert terminal._plan_gray_boundary_cover(neighbors, plan, thin) is None
    assert thin.remaining == ranking_work - 1
    ranking = terminal._plan_gray_boundary_cover(neighbors, plan, trial)
    assert ranking is not None
    expected = terminal._solve_small_boundary_cover(neighbors, plan)
    work = 4 * len(edges) - trial.remaining + 12 * (size + len(edges)) + ranking.work
    for available in (work - 1, work):
        meter = budget._ProportionalCutWork(available + 53)
        meter.reconstruction_fixed_work = 53
        cover = budget._try_two_terminal_tight_cover(neighbors, len(edges), meter)
        if available == work:
            assert cover == expected and meter.remaining == 53
        else:
            assert cover is None and meter.remaining == available + 53


@pytest.mark.parametrize("reason", ("funded", "short", "left_gap", "right_gap", "many_ports", "nonclique", "merged"))
def test_clique_tight_boundary_requires_both_exact_shore_certificates(reason):
    from torch_bsf import _robust_bipartite_budget as budget
    from torch_bsf import _robust_two_terminal_cover as terminal

    size, edges = _small_boundary_tight_graph(14)
    if reason in ("left_gap", "right_gap"):
        # Three pairwise-intersecting triples have no shared port. The greedy
        # disjoint lower bound is one but every hit set has size at least two.
        offset = 14 * (reason == "right_gap")
        edges = list(product(range(14), range(14, 28)))
        size = 28
        for ports in ((0, 1, 2), (0, 3, 4), (1, 3, 5), (0, 1, 14, 15)):
            clique = range(size, size + len(ports))
            edges.extend(combinations(clique, 2))
            shifted = (port + offset if len(ports) == 3 else port for port in ports)
            edges.extend(zip(shifted, clique, strict=True))
            size += len(ports)
    elif reason == "many_ports":
        edges.append((13, 28))
    elif reason == "nonclique":
        edges.remove((31, 33))
        edges.remove((32, 34))
    elif reason == "merged":
        edges.append((28, 35))
    neighbors = budget._adjacency(edges)
    trial = budget._ProportionalCutWork(4 * len(edges))
    plan = terminal._plan_two_terminal_cover(neighbors, trial)
    if reason in ("funded", "short"):
        assert isinstance(plan, terminal._CliqueBoundaryPlan)
        work = 4 * len(edges) - trial.remaining + 12 * (size + len(edges))
        available = work + 53 - (reason == "short")
    else:
        assert plan is None
        available = 1 << 20
    spend = budget._ProportionalCutWork(available)
    spend.reconstruction_fixed_work = 53
    cover = budget._try_two_terminal_tight_cover(neighbors, len(edges), spend)
    if reason == "funded":
        assert cover is not None and len(cover) == 88
        assert all(u in cover or v in cover for u, v in edges)
        assert spend.remaining == 53
    else:
        assert cover is None and spend.remaining == available


def test_public_robust_sampling_rounds_private_guarded_hexagons():
    from torch_bsf import _robust_bipartite_budget as budget

    copies, faces = 41, 8
    domain = SimploidalSet()
    blocks = [[domain.add_vertex() for _ in range(faces)] for _ in range(12 * copies)]
    space = BezierSpace.on_set(domain, degree=1)
    edges = _guarded_hexagon_tight_edges(copies, 14)
    weights = [dict.fromkeys(blocks[i] + blocks[j], 1) for i, j in edges]
    target = 1 - Fraction(3, 4 * faces)
    # Each gadget has five constant private rows. The added port edges form
    # a perfect matching, so the minimum rounding cover has six rows per gadget.
    minimum = 18 * copies
    with patch.object(budget, "_minimum_connected_evaluation_counts", side_effect=AssertionError("expected hexagon cover")):
        counts = sampling.minimum_robust_skeleton_risk_counts(space, target, weights, max_additional_rows=minimum)
        with pytest.raises(ValueError, match="No robust design meets its targets within max_additional_rows"):
            sampling.minimum_robust_skeleton_risk_counts(space, target, weights, max_additional_rows=minimum - 1)
    assert sum(counts.values()) == 4674
    assert all(sum(Fraction(1, 2 * faces * counts[space.cell_id(vertex)]) for vertex in chart) <= target for chart in weights)


@pytest.mark.parametrize("main_size, copies, degree, minimum, total", ((4, 41, 14, 738, 4674), (6, 36, 18, 756, 4788)))
def test_public_robust_sampling_rounds_private_cycles_with_hexagon_guards(main_size, copies, degree, minimum, total):
    from torch_bsf import _robust_bipartite_budget as budget
    from torch_bsf import _robust_two_terminal_cover as terminal

    faces = 8
    domain = SimploidalSet()
    blocks = [[domain.add_vertex() for _ in range(faces)] for _ in range((main_size + 8) * copies)]
    space = BezierSpace.on_set(domain, degree=1)
    edges = _guarded_hexagon_tight_edges(copies, degree, main_size=main_size, guard_size=6)
    neighbors = budget._adjacency(edges)
    credit = 4 * len(edges)
    trial = budget._ProportionalCutWork(credit)
    plan = terminal._plan_two_terminal_cover(neighbors, trial)
    assert isinstance(plan, terminal._TwoTerminalPlan) and len(plan.gadgets) == copies
    assert all(
        len(piece.hubs) == 3 and len(piece.first_group) == len(piece.second_group) == main_size // 2 for piece in plan.gadgets
    )
    needed = credit - trial.remaining
    assert terminal._plan_two_terminal_cover(neighbors, budget._ProportionalCutWork(needed)) == plan
    with pytest.raises(budget._RobustSpecializationUnavailable, match="work limit"):
        terminal._plan_two_terminal_cover(neighbors, budget._ProportionalCutWork(needed - 1))

    weights = [dict.fromkeys(blocks[i] + blocks[j], 1) for i, j in edges]
    target = 1 - Fraction(3, 4 * faces)
    with patch.object(budget, "_minimum_connected_evaluation_counts", side_effect=AssertionError("expected hexagon guard")):
        counts = sampling.minimum_robust_skeleton_risk_counts(space, target, weights, max_additional_rows=minimum)
        with pytest.raises(ValueError, match="No robust design meets its targets within max_additional_rows"):
            sampling.minimum_robust_skeleton_risk_counts(space, target, weights, max_additional_rows=minimum - 1)
    assert sum(counts.values()) == total
    assert all(sum(Fraction(1, 2 * faces * counts[space.cell_id(vertex)]) for vertex in chart) <= target for chart in weights)


def test_double_hexagon_cover_reserves_solve_and_reconstruction_before_matching():
    from torch_bsf import _robust_bipartite_budget as budget
    from torch_bsf import _robust_two_terminal_cover as terminal

    copies = 36
    edges = _guarded_hexagon_tight_edges(copies, 18, guard_size=6)
    neighbors = budget._adjacency(edges)
    credit = 4 * len(edges)
    trial = budget._ProportionalCutWork(credit)
    plan = terminal._plan_two_terminal_cover(neighbors, trial)
    assert isinstance(plan, terminal._TwoTerminalPlan)
    width = len(plan.core)
    reserve = 6_300
    quote = (
        credit
        - trial.remaining
        + 12 * (len(neighbors) + len(edges))
        + (width + 2 * plan.augmented_edges) * width.bit_length()
        + budget._matching_phase_work_bound(width, plan.augmented_edges)
        + reserve
    )
    spend = budget._ProportionalCutWork(quote - 1)
    spend.reconstruction_fixed_work = reserve
    with patch.object(budget, "_bipartite_tight_cover", side_effect=AssertionError("matched without reconstruction reserve")):
        assert budget._try_two_terminal_tight_cover(neighbors, len(edges), spend) is None
    assert spend.remaining == quote - 1

    spend = budget._ProportionalCutWork(quote)
    spend.reconstruction_fixed_work = reserve
    cover = budget._try_two_terminal_tight_cover(neighbors, len(edges), spend)
    assert cover is not None and len(cover) == 7 * copies
    assert all(i in cover or j in cover for i, j in edges)
    assert spend.remaining >= reserve


@pytest.mark.parametrize(
    "reason",
    ("crossed_guard", "guard_port", "guard_peer_degree", "crossed_double_guard", "recognition_credit", "solver_budget"),
)
def test_hexagon_guard_cover_declines_without_spending(reason):
    from torch_bsf import _robust_bipartite_budget as budget

    copies = 32
    size = 6 if reason == "crossed_double_guard" else 4
    degree = {"crossed_double_guard": 18, "recognition_credit": 9}.get(reason, 14)
    edges = _guarded_hexagon_tight_edges(copies, degree, main_size=size, guard_size=6)
    start = 2 * copies
    if reason == "crossed_guard":
        edges.remove((start + 6, start + 7))
        edges.remove((start + 16, start + 17))
        edges.extend(((start + 6, start + 17), (start + 16, start + 7)))
    elif reason == "crossed_double_guard":
        edges.remove((start + 8, start + 9))
        edges.remove((start + 20, start + 21))
        edges.extend(((start + 8, start + 21), (start + 20, start + 9)))
    elif reason == "guard_port":
        edges.extend(((start + 6, 2), (start + 6, 3)))
    elif reason == "guard_peer_degree":
        # Keep the classification of both attachments in the second piece while
        # giving the first guard's peer four neighbors.
        second_piece = start + 10
        edges.remove((second_piece, second_piece + 1))
        edges.extend(((start + 6, second_piece), (start + 6, second_piece + 1)))
    work = 1_000 if reason == "solver_budget" else 100_000
    spend = budget._ProportionalCutWork(work)
    with patch.object(budget, "_bipartite_tight_cover", side_effect=AssertionError("matched an unadmitted quotient")):
        assert budget._try_two_terminal_tight_cover(budget._adjacency(edges), len(edges), spend) is None
    assert spend.remaining == work


@pytest.mark.parametrize("reason", ("crossed_middle", "first_peer_port", "second_peer_port", "recognition_credit"))
def test_guarded_hexagon_cover_declines_without_spending(reason):
    from torch_bsf import _robust_bipartite_budget as budget

    copies = 32
    edges = _guarded_hexagon_tight_edges(copies, 9 if reason == "recognition_credit" else 14)
    start = 2 * copies
    if reason == "crossed_middle":
        edges.remove((start + 3, start + 4))
        edges.remove((start + 13, start + 14))
        edges.extend(((start + 3, start + 14), (start + 13, start + 4)))
    elif reason != "recognition_credit":
        # Preserve the private degree set while adding unrecognized ports.
        peer = start + (2 if reason == "first_peer_port" else 5)
        edges.extend(((peer, 2), (peer, 3)))
    spend = budget._ProportionalCutWork(100_000)
    with patch.object(budget, "_bipartite_tight_cover", side_effect=AssertionError("matched an unadmitted quotient")):
        assert budget._try_two_terminal_tight_cover(budget._adjacency(edges), len(edges), spend) is None
    assert spend.remaining == 100_000


def test_public_robust_sampling_rounds_private_guarded_squares():
    from torch_bsf import _robust_bipartite_budget as budget

    copies, faces = 48, 8
    domain = SimploidalSet()
    blocks = [[domain.add_vertex() for _ in range(faces)] for _ in range(10 * copies)]
    space = BezierSpace.on_set(domain, degree=1)
    edges = _guarded_square_tight_edges(copies, 12)
    weights = [dict.fromkeys(blocks[i] + blocks[j], 1) for i, j in edges]
    target = 1 - Fraction(3, 4 * faces)
    # The four private rows per gadget and a perfect port matching pay
    # for five rounding increments per gadget, on top of the floors.
    minimum = 15 * copies
    with (
        patch.object(budget, "_try_two_terminal_tight_cover", wraps=budget._try_two_terminal_tight_cover) as solve,
        patch.object(
            budget, "_minimum_connected_evaluation_counts", side_effect=AssertionError("expected guarded-square cover")
        ),
    ):
        counts = sampling.minimum_robust_skeleton_risk_counts(space, target, weights, max_additional_rows=minimum)
        with pytest.raises(ValueError, match="No robust design meets its targets within max_additional_rows"):
            sampling.minimum_robust_skeleton_risk_counts(space, target, weights, max_additional_rows=minimum - 1)
    assert solve.call_count == 2
    assert sum(counts.values()) == 4560
    assert all(sum(Fraction(1, 2 * faces * counts[space.cell_id(vertex)]) for vertex in chart) <= target for chart in weights)


@pytest.mark.parametrize(
    "reason", ("wrong_join", "missing_port", "one_port", "extra_port", "crossed_guards", "nonbipartite_core", "unfunded")
)
def test_guarded_square_cover_declines_without_spending(reason):
    from torch_bsf import _robust_bipartite_budget as budget

    copies, degree = 16, 12
    edges = _guarded_square_tight_edges(copies, degree)
    start = 2 * copies
    limit = 100_000
    if reason == "wrong_join":
        # Preserve every degree while breaking the two squares.
        edges.remove((start + 4, start + 2))
        edges.remove((start + 1, start + 3))
        edges.extend(((start + 4, start + 1), (start + 2, start + 3)))
    elif reason == "missing_port":
        edges.remove((start, 0))
        edges.remove((start + 5, start + 6))
        edges.extend(((start, start + 5), (start + 6, 0)))
    elif reason == "one_port":
        edges.remove((start + 2, copies))
        edges.append((start + 2, 0))
    elif reason == "extra_port":
        edges.remove((start, start + 3))
        edges.remove((0, copies + 1))
        edges.extend(((start, copies + 1), (start + 3, 0)))
    elif reason == "crossed_guards":
        edges.remove((start + 5, start + 6))
        edges.remove((start + 13, start + 14))
        edges.extend(((start + 5, start + 14), (start + 13, start + 6)))
    elif reason == "nonbipartite_core":
        edges.append((0, 1))
    else:
        limit = 1_000
    spend = budget._ProportionalCutWork(limit)
    with patch.object(budget, "_bipartite_tight_cover", side_effect=AssertionError("matched an unavailable cover")):
        assert budget._try_two_terminal_tight_cover(budget._adjacency(edges), len(edges), spend) is None
    assert spend.remaining == limit


@pytest.mark.parametrize("anchor_first", (False, True))
def test_guarded_square_cover_scans_each_degree_four_row_once(anchor_first):
    from torch_bsf import _robust_bipartite_budget as budget

    class CountedRow(set[int]):
        scans = 0

        def __iter__(self) -> Iterator[int]:
            self.scans += 1
            return super().__iter__()

    copies = 16
    labels = list(range(10 * copies))
    if anchor_first:
        for index in range(copies):
            start = 2 * copies + 8 * index
            labels[start], labels[start + 4] = labels[start + 4], labels[start]
    edges = [(labels[first], labels[second]) for first, second in _guarded_square_tight_edges(copies, 11)]
    neighbors = budget._adjacency(edges)
    degree_four_rows = []
    for vertex, adjacent in neighbors.items():
        if len(adjacent) == 4:
            row = CountedRow(adjacent)
            neighbors[vertex] = row
            degree_four_rows.append(row)

    trial = budget._ProportionalCutWork(86 * copies)
    plan = budget._plan_two_terminal_cover(neighbors, trial)
    assert plan is not None
    assert trial.remaining == 0
    assert len(degree_four_rows) == 3 * copies
    assert all(row.scans == 1 for row in degree_four_rows)


def test_two_terminal_cover_reserves_complete_work_before_matching():
    from torch_bsf import _robust_bipartite_budget as budget

    copies, degree = 12, 10
    edges = _two_terminal_tight_gadget_edges(copies, degree)
    neighbors = budget._adjacency(edges)
    width = 2 * copies
    recognition = (67 + 2 * degree) * copies
    compressed_edges = (degree + 1) * copies
    reconstruction = 87
    quote = (
        recognition
        + 12 * (len(neighbors) + len(edges))
        + (width + 2 * compressed_edges) * width.bit_length()
        + budget._matching_phase_work_bound(width, compressed_edges)
        + reconstruction
    )
    solve = budget._bipartite_tight_cover
    for limit in (quote - 1, quote):
        spend = budget._ProportionalCutWork(limit)
        spend.reconstruction_fixed_work = reconstruction
        with patch.object(budget, "_bipartite_tight_cover", wraps=solve) as matching:
            selected = budget._try_two_terminal_tight_cover(neighbors, len(edges), spend)
        if limit == quote:
            matching.assert_called_once()
            assert selected is not None and len(selected) == 4 * copies
            assert all(i in selected or j in selected for i, j in edges)
            assert spend.remaining >= reconstruction
        else:
            matching.assert_not_called()
            assert selected is None and spend.remaining == limit


def test_two_terminal_cover_respects_preflight_cap_with_repeated_ports():
    from torch_bsf import _robust_bipartite_budget as budget
    from torch_bsf import _robust_two_terminal_cover as terminal

    copies, degree = 12, 10
    edges = _two_terminal_tight_gadget_edges(copies, degree)
    first_gadget = edges[copies * degree : copies * degree + 12]
    extra = {i: i + 5 * copies for i in range(2 * copies, 2 * copies + 5)}
    edges.extend((extra.get(i, i), extra.get(j, j)) for i, j in first_gadget)
    neighbors = budget._adjacency(edges)
    assert terminal._plan_two_terminal_cover(neighbors, budget._ProportionalCutWork(20_000)) is not None
    # The extra valid gadget repeats its ports and exceeds the saved generic
    # work, even though the complete matching would otherwise be affordable.
    spend = budget._ProportionalCutWork(20_000)
    with patch.object(budget, "_bipartite_tight_cover", side_effect=AssertionError("unfunded recognition")):
        assert budget._try_two_terminal_tight_cover(neighbors, len(edges), spend) is None
    assert spend.remaining == 20_000


@pytest.mark.parametrize("reason", ("underfunded", "same_port_color", "wrong_private_shape"))
def test_declined_two_terminal_rounding_preserves_generic_order_and_debit(reason):
    from torch_bsf import _robust_bipartite_budget as budget
    from torch_bsf import _robust_cover as generic

    if reason == "underfunded":
        copies, degree, limit, reconstruction = 48, 12, 48_000, 2300
    elif reason == "same_port_color":
        copies, degree, limit, reconstruction = 18, 12, 250_000, 0
    else:
        copies, degree, limit, reconstruction = 12, 6, 100_000, 100
    edges = _two_terminal_tight_gadget_edges(copies, degree)
    if reason == "same_port_color":
        # The new port joins vertices on the same side of the original
        # connected core. It closes an odd cycle in the augmented graph.
        edges = [(1, v) if u == copies and v in (2 * copies + 2, 2 * copies + 3) else (u, v) for u, v in edges]
    elif reason == "wrong_private_shape":
        edges.append((0, 2 * copies + 4))

    def run(solve):
        spend = budget._ProportionalCutWork(limit)
        spend.reconstruction_fixed_work = reconstruction
        try:
            counts = solve(spend)
        except budget._RobustSpecializationUnavailable as error:
            return str(error), spend.remaining
        return counts, spend.remaining

    width = 7 * copies
    expected = run(lambda spend: generic._minimum_bounded_evaluation_counts(width, edges, charge=spend))
    with (
        patch.object(budget, "_matching_cover", side_effect=AssertionError("matched an unadmitted core")),
        patch.object(budget, "_try_two_terminal_tight_cover", wraps=budget._try_two_terminal_tight_cover) as preview,
        patch.object(generic, "_edge_components", side_effect=AssertionError("rebuilt the canonical connected component")),
    ):
        got = run(lambda spend: budget._minimum_tight_edge_cover(width, edges, spend, fractional_perfect=True))
    preview.assert_called_once()
    assert got == expected


def test_split_tight_rounding_certifies_nonuniform_demands_within_its_reserve():
    from torch_bsf import _robust_bipartite_budget as budget
    from torch_bsf._robust_cover import _adjacency

    edges = (*combinations(range(3), 2), *product(range(3), (3, 4)))
    neighbors = _adjacency(edges)
    doubled = (3, 5, 7, 1, 3)
    demands = {(i, j): (doubled[i] + doubled[j]) // 2 for i, j in edges}
    floors = [value // 2 for value in doubled]
    expected = min(
        sum(counts)
        for counts in product(*(range(floor, floor + 2) for floor in floors))
        if all(counts[i] + counts[j] >= demand for (i, j), demand in demands.items())
    )
    reconstruction = 53
    bound = 8 * len(edges) + 16 * len(neighbors) + 4 * len(edges)
    spend = budget._ProportionalCutWork(bound + reconstruction)
    spend.reconstruction_fixed_work = reconstruction
    selected = budget._try_tight_block_cover(edges, neighbors, spend, whole_graph=True)
    assert selected is not None
    counts = [floor + (i in selected) for i, floor in enumerate(floors)]
    assert all(counts[i] + counts[j] >= demand for (i, j), demand in demands.items())
    assert sum(counts) == expected == 10
    assert spend.remaining == reconstruction

    for allowance, whole_graph in ((bound - 1, True), (bound, False)):
        before = allowance + reconstruction
        spend = budget._ProportionalCutWork(before)
        spend.reconstruction_fixed_work = reconstruction
        assert budget._try_tight_block_cover(edges, neighbors, spend, whole_graph=whole_graph) is None
        assert spend.remaining == before


def test_split_block_residual_can_add_one_clique_vertex_to_the_independent_set():
    from torch_bsf import _robust_bipartite_budget as budget
    from torch_bsf._robust_cover import _adjacency

    edges = (*combinations(range(3), 2), (0, 3), (1, 3), (1, 4), (2, 4))
    neighbors = _adjacency(edges)
    independent = budget._split_block_independent_vertices(neighbors)
    assert independent == {3, 4}
    block = budget._TightDenseBlock(1, neighbors, clique=False, independent=independent)
    for forced in ({3}, {0, 3}, set()):
        residual = neighbors.keys() - {1}
        residual_edges = [(i, j) for i, j in edges if i in residual and j in residual]
        cover = budget._conditioned_tight_block_cover(block, forced, lambda _: pytest.fail("unexpected matching"))
        expected = min(
            len(choice)
            for size in range(len(residual) + 1)
            for subset in combinations(residual, size)
            for choice in (set(subset),)
            if forced <= choice and all(i in choice or j in choice for i, j in residual_edges)
        )
        assert forced <= cover
        assert all(i in cover or j in cover for i, j in residual_edges)
        assert len(cover) == expected
    assert budget._conditioned_tight_block_cover(block, {3}, lambda _: pytest.fail("unexpected matching")) == {2, 3}


def test_public_robust_sampling_rounds_split_blocks_after_a_threshold_cut():
    from torch_bsf import _robust_bipartite_budget as budget

    copies, width, faces = 24, 14, 8
    tile = (
        *combinations((0, 1, 2), 2),
        *product((0, 1, 2), (3, 4)),
        *product((5, 6, 7), (8, 9, 10)),
        *combinations((11, 12, 13), 2),
        (0, 5),
        (8, 11),
    )
    edges = [(i + start, j + start) for start in range(0, copies * width, width) for i, j in tile]
    edges.extend((i - 1, i) for i in range(width, copies * width, width))
    domain = SimploidalSet()
    blocks = [[domain.add_vertex() for _ in range(faces)] for _ in range(copies * width)]
    space = BezierSpace.on_set(domain, degree=1)
    coefficient = Fraction(1, 2 * faces)
    weights = [dict.fromkeys(blocks[i] + blocks[j], 1) for i, j in edges]
    target = coefficient * (2 * faces - Fraction(3, 2))
    # An odd five-cycle requires eight rows in the split block. Disjoint
    # pairs require nine in K3,3, and the triangle requires five.
    minimum = (8 + 9 + 5) * copies
    with (
        patch.object(budget, "_doubled_cut_row_cover", wraps=budget._doubled_cut_row_cover) as cut,
        patch.object(budget, "_mixed_tight_block_cover", wraps=budget._mixed_tight_block_cover) as mixed,
        patch.object(budget, "_minimum_bounded_evaluation_counts", side_effect=AssertionError("expected split block cover")),
    ):
        counts = sampling.minimum_robust_skeleton_risk_counts(space, target, weights, max_additional_rows=minimum)
    cut.assert_called_once()
    mixed.assert_called_once()
    assert sum(counts.values()) == copies * width * faces + minimum == 3216
    for chart in weights:
        assert sum(coefficient / counts[space.cell_id(vertex)] for vertex in chart) <= target


def _chorded_six_cycle() -> tuple[tuple[int, int], ...]:
    return (*((i, i + 1) for i in range(5)), (0, 5), (0, 2))


@pytest.mark.parametrize(("parent", "kernels"), [(0, 2), (1, 3), (3, 4)])
def test_single_vertex_deletion_tight_block_reserves_every_conditioned_matching(parent, kernels):
    from torch_bsf import _robust_bipartite_budget as budget
    from torch_bsf._robust_cover import _adjacency

    edges = _chorded_six_cycle()
    neighbors = _adjacency(edges)
    assert budget._tight_block_bipartite_deletion(neighbors, parent) == 0
    residual_width = len(neighbors) - (1 if parent == 0 else 2)
    residual_edges = sum(parent not in edge and 0 not in edge for edge in edges)
    matching = kernels * budget._matching_phase_work_bound(residual_width, residual_edges)
    fixed = 8 * len(edges) + 32 * len(neighbors) + 16 * len(edges)
    plan = budget._plan_tight_rounding_blocks(neighbors, parent, 8 * len(edges), fixed + matching)
    assert plan is not None
    blocks = plan.blocks
    block_work = plan.fixed_work
    assert block_work == fixed
    assert plan.matching_work == matching
    reconstruction = 52
    spend = budget._ProportionalCutWork(fixed + matching + reconstruction)
    spend.reconstruction_fixed_work = reconstruction
    spend(block_work)
    with patch.object(budget, "_bipartite_block_cover", wraps=budget._bipartite_block_cover) as cover:
        selected = budget._mixed_tight_block_cover(blocks, parent, spend)
    assert cover.call_count == kernels
    assert len(selected) == 3
    assert all(i in selected or j in selected for i, j in edges)
    assert spend.remaining >= reconstruction


def test_single_vertex_deletion_tight_rounding_refuses_without_a_debit():
    from torch_bsf import _robust_bipartite_budget as budget
    from torch_bsf._robust_cover import _adjacency

    edges = _chorded_six_cycle()
    neighbors = _adjacency(edges)
    fixed = 8 * len(edges) + 32 * len(neighbors) + 16 * len(edges)
    matching = budget._transversal_block_matching_work(neighbors, 0, 0, len(edges))
    reconstruction = 52
    for allowance in (fixed - 1, fixed + matching - 1):
        spend = budget._ProportionalCutWork(allowance + reconstruction)
        spend.reconstruction_fixed_work = reconstruction
        assert budget._try_tight_block_cover(edges, neighbors, spend, whole_graph=True) is None
        assert spend.remaining == allowance + reconstruction

    # Removing the hub of an odd wheel leaves the odd rim. Removing
    # any rim vertex still leaves a triangle through the hub.
    wheel = ((0, 1), (1, 2), (2, 3), (3, 4), (0, 4), *((i, 5) for i in range(5)))
    spend = budget._ProportionalCutWork(1000)
    assert budget._try_tight_block_cover(wheel, _adjacency(wheel), spend, whole_graph=True) is None
    assert spend.remaining == 1000


@pytest.mark.parametrize("entry", (3, 4))
def test_public_robust_sampling_rounds_blocks_with_one_vertex_bipartite_deletions(entry):
    from torch_bsf import _robust_bipartite_budget as budget

    copies, width, faces = 24, 12, 8
    tile = (
        *combinations((0, 1, 2), 2),
        *((i + 3, j + 3) for i, j in _chorded_six_cycle()),
        *combinations((9, 10, 11), 2),
        (0, entry),
        (6, 9),
    )
    edges = [(i + start, j + start) for start in range(0, copies * width, width) for i, j in tile]
    edges.extend((i - 1, i) for i in range(width, copies * width, width))
    domain = SimploidalSet()
    blocks = [[domain.add_vertex() for _ in range(faces)] for _ in range(copies * width)]
    space = BezierSpace.on_set(domain, degree=1)
    coefficient = Fraction(1, 2 * faces)
    weights = [dict.fromkeys(blocks[i] + blocks[j], 1) for i, j in edges]
    target = coefficient * (2 * faces - Fraction(3, 2))
    # Each triangle needs five rows. Each middle block has three
    # disjoint demand-three edges and needs nine.
    minimum = 19 * copies
    with (
        patch.object(budget, "_doubled_cut_row_cover", wraps=budget._doubled_cut_row_cover) as cut,
        patch.object(budget, "_mixed_tight_block_cover", wraps=budget._mixed_tight_block_cover) as mixed,
        patch.object(budget, "_minimum_bounded_evaluation_counts", side_effect=AssertionError("expected local deletion")),
        patch.object(budget, "_cover_with_fixed_root_search", side_effect=AssertionError("unexpected root forest")),
        patch.object(budget, "_weighted_doubled_component", side_effect=AssertionError("unexpected assignment")),
    ):
        counts = sampling.minimum_robust_skeleton_risk_counts(space, target, weights, max_additional_rows=minimum)
    cut.assert_called_once()
    mixed.assert_called_once()
    blocks, _, _ = mixed.call_args.args
    certified = [block for block in blocks if isinstance(block, budget._TightDenseBlock) and block.transversal is not None]
    assert len(certified) == copies
    assert all((block.parent == block.transversal) == (entry == 3) for block in certified)
    assert sum(counts.values()) == copies * width * faces + minimum == 2760
    for chart in weights:
        assert sum(coefficient / counts[space.cell_id(vertex)] for vertex in chart) <= target


def _shared_root_chorded_cycles(copies: int, *, paths: int = 0) -> tuple[tuple[int, int], ...]:
    edges: list[tuple[int, int]] = []
    for first in range(1, 6 * copies + 1, 6):
        edges.extend(((0, first), (0, first + 2), (0, first + 5)))
        edges.extend((i, i + 1) for i in range(first, first + 5))
    first, second = 6 * copies + 1, 6 * copies + 2
    edges.extend(((0, first), (0, second), (first, second)))
    for first in range(second + 1, second + 1 + 2 * paths, 2):
        edges.extend(((1, first), (first, first + 1), (2, first + 1)))
    return tuple(edges)


def _subdivided_links_of_chorded_cycles(
    petals: int, links: Sequence[tuple[int, int]] = ((0, 1), (1, 2), (2, 0))
) -> tuple[tuple[int, int], ...]:
    edges: list[tuple[int, int]] = []
    roots = []
    width = 0
    centers = 1 + max(max(edge) for edge in links)
    for index in range(centers):
        copies = petals // centers + (index < petals % centers)
        roots.append(width)
        edges.extend((i + width, j + width) for i, j in _shared_root_chorded_cycles(copies))
        width += 6 * copies + 3
    for index, (i, j) in enumerate(links):
        subdivision = width + index
        edges.extend(((roots[i], subdivision), (roots[j], subdivision)))
    return tuple(edges)


@pytest.mark.parametrize(
    ("petals", "centers", "links", "expected"),
    ((89, 3, 3, 5187), (90, 3, 3, 5244), (91, 4, 6, 5355), (92, 4, 6, 5412), (92, 4, 5, 5404)),
)
def test_public_uniform_odd_row_demands_use_a_matching_certificate(petals, centers, links, expected):
    from torch_bsf import _robust_bipartite_budget as budget

    width, faces = 6 * petals + 3 * centers + links, 8
    domain = SimploidalSet()
    blocks = [[domain.add_vertex() for _ in range(faces)] for _ in range(width)]
    space = BezierSpace.on_set(domain, degree=1)
    edges = (
        _subdivided_links_of_chorded_cycles(petals)
        if centers == 3
        else _subdivided_links_of_chorded_cycles(petals, list(combinations(range(centers), 2))[:links])
    )
    weights = [dict.fromkeys(blocks[i] + blocks[j], 1) for i, j in edges]
    coefficient = Fraction(1, 2 * faces)
    target = 1 - Fraction(3, 4 * faces)
    # Pair each center with a subdivision from a spanning unicycle and
    # pair the private path and triangle vertices. Each pair needs three rows.
    minimum = 3 * (3 * petals + 2 * centers)
    with (
        patch.object(budget, "_try_matching_row_demand_cover", wraps=budget._try_matching_row_demand_cover) as certified,
        patch.object(budget, "_try_matching_endpoint_row_cover", side_effect=AssertionError("expected the preceding witness")),
        patch.object(budget, "_doubled_cut_row_cover", side_effect=AssertionError("expected a matching witness")),
        patch.object(budget, "_weighted_doubled_component", side_effect=AssertionError("unexpected assignment")),
    ):
        counts = sampling.minimum_robust_skeleton_risk_counts(space, target, weights, max_additional_rows=minimum)
    certified.assert_called_once()
    assert sum(counts.values()) == faces * width + minimum == expected
    assert all(sum(coefficient / counts[space.cell_id(v)] for v in chart) <= target for chart in weights)


def _demand_pairs_with_high_degree_decoy(pairs: int) -> tuple[tuple[int, int], ...]:
    edges = [(2 * i, 2 * i + 1) for i in range(pairs)]
    edges.extend((1, 2 * i) for i in range(1, pairs))
    edges.extend(((0, 3), (0, 5)))
    edges.extend((2 * i + 1, 2 * i + 2) for i in range(1, pairs - 1))
    edges.extend(((0, 2 * pairs - 1), (0, 2), (0, 4), (2, 4)))
    return tuple(edges)


@pytest.mark.parametrize(("pairs", "expected"), ((250, 4750), (255, 4845)))
def test_public_uniform_odd_row_demands_choose_matched_endpoints_around_a_decoy(pairs, expected):
    from torch_bsf import _robust_bipartite_budget as budget

    width, faces = 2 * pairs, 8
    domain = SimploidalSet()
    blocks = [[domain.add_vertex() for _ in range(faces)] for _ in range(width)]
    space = BezierSpace.on_set(domain, degree=1)
    edges = _demand_pairs_with_high_degree_decoy(pairs)
    weights = [dict.fromkeys(blocks[i] + blocks[j], 1) for i, j in edges]
    coefficient = Fraction(1, 2 * faces)
    target = 1 - Fraction(3, 4 * faces)
    # Choosing vertex 1 would force both 3 and 5, leaving edge 2--4
    # uncovered once the matching pairs 2--3 and 4--5 are enforced.
    minimum = 3 * pairs
    with (
        patch.object(budget, "_try_matching_row_demand_cover", wraps=budget._try_matching_row_demand_cover) as matching,
        patch.object(budget, "_try_matching_endpoint_row_cover", wraps=budget._try_matching_endpoint_row_cover) as endpoints,
        patch.object(budget, "_doubled_cut_row_cover", side_effect=AssertionError("expected the endpoint certificate")),
        patch.object(budget, "_minimum_tight_edge_cover", side_effect=AssertionError("expected an integral certificate")),
    ):
        counts = sampling.minimum_robust_skeleton_risk_counts(space, target, weights, max_additional_rows=minimum)
    matching.assert_called_once()
    endpoints.assert_called_once()
    assert sum(counts.values()) == faces * width + minimum == expected
    assert all(counts[space.cell_id(v)] == 1 for v in blocks[1])
    assert all(sum(coefficient / counts[space.cell_id(v)] for v in chart) <= target for chart in weights)


def test_matching_endpoint_cover_forces_unmatched_vertices_out_of_the_cover():
    from torch_bsf import _robust_bipartite_budget as budget

    star = ((0, 1), (0, 2), (0, 3))
    assert budget._matching_endpoint_cover(star, (1, 0, -1, -1)) == {0}
    triangle = ((0, 1), (0, 2), (1, 2))
    assert budget._matching_endpoint_cover(triangle, (1, 0, -1)) is None
    assert budget._matching_endpoint_cover(((0, 1),), (-1, -1)) is None


def test_matching_endpoint_refusal_keeps_the_exact_legacy_cover_and_work():
    from torch_bsf import _robust_bipartite_budget as budget

    demands = dict.fromkeys(combinations(range(4), 2), 3)
    probe = budget._ProportionalCutWork(10000)
    with patch.object(budget, "_matching_endpoint_cover", wraps=budget._matching_endpoint_cover) as endpoints:
        assert budget._try_matching_endpoint_row_cover(demands, [0] * 4, 3, probe) is None
    endpoints.assert_called_once()
    assert probe.remaining == 10000

    def outcome():
        spend = budget._ProportionalCutWork(10000)
        spend.reconstruction_fixed_work = 53
        counts = budget._minimum_detected_row_block_cover(demands, [0] * 4, spend)
        assert counts is not None and sum(counts) == 7
        return counts, spend.remaining, spend.rounding_work, spend.reconstruction_work

    with patch.object(budget, "_try_matching_endpoint_row_cover", return_value=None):
        existing = outcome()
    assert outcome() == existing


def test_matching_endpoint_cover_reserves_implication_and_reconstruction_work():
    from torch_bsf import _robust_bipartite_budget as budget

    pairs = 6
    width = 2 * pairs
    demands = dict.fromkeys(_demand_pairs_with_high_degree_decoy(pairs), 3)
    work = 24 * width + 30 * len(demands)
    reconstruction = 53
    for allowance, calls in ((work - 1, 0), (work, 1)):
        spend = budget._ProportionalCutWork(allowance + reconstruction)
        spend.reconstruction_fixed_work = reconstruction
        with patch.object(budget, "_matching_endpoint_cover", wraps=budget._matching_endpoint_cover) as endpoints:
            counts = budget._try_matching_endpoint_row_cover(demands, [0] * width, 3, spend)
        assert endpoints.call_count == calls
        if allowance < work:
            assert counts is None and spend.remaining == allowance + reconstruction
        else:
            assert counts is not None and sum(counts) == 3 * pairs
            assert counts[1] == 0 and all(counts[i] + counts[j] >= 3 for i, j in demands)
            assert spend.remaining == reconstruction


@pytest.mark.parametrize("cycle_first", (False, True))
def test_public_matching_certificate_checks_all_residual_demand_components(cycle_first):
    from torch_bsf import _robust_bipartite_budget as budget

    petals, faces = 200, 8
    width = 6 * petals + 16
    ring_first = 4 if cycle_first else 0
    cycle = 0 if cycle_first else width - 4
    ring_edges = [(i + ring_first, j + ring_first) for i, j in _subdivided_links_of_chorded_cycles(petals)]
    cycle_edges = [(cycle, cycle + 1), (cycle + 1, cycle + 2), (cycle + 2, cycle + 3), (cycle, cycle + 3)]
    edges = (*ring_edges, *cycle_edges, (cycle, ring_first))
    domain = SimploidalSet()
    blocks = [[domain.add_vertex() for _ in range(faces)] for _ in range(width)]
    space = BezierSpace.on_set(domain, degree=1)
    weights = [dict.fromkeys(blocks[i] + blocks[j], 1) for i, j in edges]
    # The unary requirement raises the cycle endpoint's floor by one
    # row and satisfies the link, leaving a separate residual cycle.
    weights.append(dict.fromkeys(blocks[cycle], 1))
    targets = [Fraction(29, 32)] * len(ring_edges)
    targets.extend(Fraction(28 if cycle in edge else 29, 32) for edge in cycle_edges)
    targets.extend((Fraction(31, 32), Fraction(15, 16)))
    minimum = 3 * width // 2 + 1
    with patch.object(budget, "_doubled_cut_row_cover", side_effect=AssertionError("expected both matching components")):
        counts = sampling.minimum_robust_skeleton_risk_counts(space, targets, weights, max_additional_rows=minimum)
    assert sum(counts.values()) == faces * width + minimum == 11553
    assert all(
        sum(Fraction(1, len(chart) * counts[space.cell_id(v)]) for v in chart) <= target
        for chart, target in zip(weights, targets, strict=True)
    )


def test_balanced_row_demand_certificate_leaves_bipartite_and_cactus_routes_available():
    from torch_bsf import _robust_bipartite_budget as budget

    bipartite = tuple(product((0, 1), range(2, 6)))
    cactus = (
        *(edge for start in (1, 3, 5) for edge in combinations((0, start, start + 1), 2)),
        *combinations((7, 8, 9), 2),
        (0, 7),
        (10, 11),
        (11, 12),
        (12, 13),
        (10, 13),
    )
    for edges, width in ((bipartite, 6), (cactus, 14)):
        spend = budget._ProportionalCutWork(10000)
        demands = dict.fromkeys(edges, 3)
        with patch.object(budget, "_matching_cover", side_effect=AssertionError("expected existing cheap route")):
            assert budget._try_matching_row_demand_cover(demands, [0] * width, 3, spend) is None
        assert spend.remaining == 10000


@pytest.mark.parametrize("odd_width", [False, True])
def test_row_demand_cover_requires_saturation_without_debiting_refusals(odd_width):
    from torch_bsf import _robust_bipartite_budget as budget
    from torch_bsf._robust_cover import _adjacency

    # Cover vertices 2 and 3 share their only outside neighbor, vertex 7.
    edges = (*combinations(range(4), 2), *product((0, 1), (4, 5, 6)), (2, 7), (3, 7))
    if odd_width:
        edges = (*edges, (0, 8), (1, 8))
    demands = dict.fromkeys(edges, 3)
    floors = [0] * (8 + odd_width)
    assert budget._row_demand_cover_candidate(_adjacency(edges), len(edges)) == {0, 1, 2, 3}
    spend = budget._ProportionalCutWork(10_000)
    with patch.object(budget, "_matching_cover", wraps=budget._matching_cover) as matching:
        assert budget._try_matching_row_demand_cover(demands, floors, 3, spend) is None
    matching.assert_called_once()
    assert spend.remaining == 10_000

    def outcome():
        meter = budget._ProportionalCutWork(10_000)
        meter.reconstruction_fixed_work = 53
        counts = budget._minimum_detected_row_block_cover(demands, floors, meter)
        return counts, meter.remaining, meter.rounding_work, meter.reconstruction_work

    with patch.object(budget, "_try_matching_row_demand_cover", return_value=None):
        existing = outcome()
    assert outcome() == existing


@pytest.mark.parametrize("balanced", [True, False])
def test_matching_row_demand_cover_preserves_the_reconstruction_reserve(balanced):
    from torch_bsf import _robust_bipartite_budget as budget
    from torch_bsf._robust_cover import _adjacency

    edges = (
        _subdivided_links_of_chorded_cycles(3)
        if balanced
        else _subdivided_links_of_chorded_cycles(3, list(combinations(range(4), 2))[:5])
    )
    demands = dict.fromkeys(edges, 3)
    neighbors = _adjacency(edges)
    width = len(neighbors)
    cover = budget._row_demand_cover_candidate(neighbors, len(edges))
    assert cover is not None
    crossing = sum((i in cover) != (j in cover) for i, j in edges)
    fixed = 16 * width + 12 * len(edges)
    if width % 2:
        fixed += 3 * width + 2 * len(edges)
    required = fixed + budget._matching_phase_work_bound(width, crossing)
    reconstruction = 53
    for allowance, calls in ((fixed - 1, 0), (required - 1, 0), (required, 1)):
        spend = budget._ProportionalCutWork(allowance + reconstruction)
        spend.reconstruction_fixed_work = reconstruction
        with patch.object(budget, "_matching_cover", wraps=budget._matching_cover) as matching:
            counts = budget._try_matching_row_demand_cover(demands, [0] * width, 3, spend)
        assert matching.call_count == calls
        if allowance < required:
            assert counts is None and spend.remaining == allowance + reconstruction
        else:
            expected = tuple(1 + (i in cover) if balanced else 3 * (i in cover) for i in range(width))
            assert counts is not None and counts == expected and sum(counts) == 3 * len(cover)
            assert all(counts[i] + counts[j] >= 3 for i, j in edges)
            assert spend.remaining >= reconstruction


@pytest.mark.parametrize(
    ("side_width", "residual", "weak_residual", "expected"),
    (
        (24, 1, 0, 1368),
        (25, 1, 0, 1425),
        (22, 2, 0, 1276),
        (23, 2, 0, 1334),
        (19, 3, 0, 1121),
        (20, 3, 0, 1180),
        (22, 2, 1, 1276),
        (23, 2, 1, 1334),
        (20, 3, 2, 1180),
        (21, 3, 2, 1239),
    ),
)
def test_public_robust_sampling_contracts_pendant_pairs_before_a_costly_cut(side_width, residual, weak_residual, expected):
    from torch_bsf import _robust_bipartite_budget as budget

    core, faces = 2 * side_width, 8
    demands = {
        (i, side_width + (i + shift) % side_width): 4 + (residual if shift < 2 else weak_residual)
        for i in range(side_width)
        for shift in range(3)
    }
    for root in range(core):
        first = core + 2 * root
        demands[root, first] = demands[root, first + 1] = 3
        demands[first, first + 1] = 2
    domain = SimploidalSet()
    blocks = [[domain.add_vertex() for _ in range(faces)] for _ in range(3 * core)]
    space = BezierSpace.on_set(domain, degree=1)
    weights = [dict.fromkeys(blocks[i] + blocks[j], 1) for i, j in demands]
    targets = [1 - Fraction(demand, 4 * faces) for demand in demands.values()]
    # Two rows per core vertex and two per private pair give the base
    # cost 8r. Each of the r matched cycle edges needs the strongest demand.
    minimum = (8 + residual) * side_width
    with (
        patch.object(budget, "_try_pendant_pair_row_demand_cover", wraps=budget._try_pendant_pair_row_demand_cover) as solve,
        patch.object(budget, "_doubled_cut_row_cover", side_effect=AssertionError("expected pendant pair contraction")),
    ):
        counts = sampling.minimum_robust_skeleton_risk_counts(space, targets, weights, max_additional_rows=minimum)
        solve.assert_called_once()
        if side_width in (21, 23, 25):
            with pytest.raises(ValueError, match="No robust design meets its targets within max_additional_rows"):
                sampling.minimum_robust_skeleton_risk_counts(space, targets, weights, max_additional_rows=minimum - 1)
    assert sum(counts.values()) == 3 * core * faces + minimum == expected
    assert all(
        sum(Fraction(1, 2 * faces * counts[space.cell_id(vertex)]) for vertex in chart) <= target
        for chart, target in zip(weights, targets, strict=True)
    )


def _two_pendant_pairs_on_a_bipartite_core() -> dict[tuple[int, int], int]:
    demands = {(i, j): 4 if i == 0 else 1 for i, j in product(range(2), range(2, 5))}
    demands.update({(0, 5): 5, (0, 6): 2, (5, 6): 2, (0, 7): 1, (0, 8): 4, (7, 8): 3})
    return demands


def _pendant_fixture_pairs(neighbors, demands):
    from torch_bsf import _robust_bipartite_budget as budget

    return [
        pair
        for first, row in neighbors.items()
        if len(row) == 2 and (pair := budget._pendant_demand_pair(first, row, neighbors, demands)) is not None
    ]


def _pendant_fixture_residual(demands, width):
    from torch_bsf import _robust_bipartite_budget as budget

    pairs = _pendant_fixture_pairs(budget._adjacency(demands), demands)
    shifts, private, _ = budget._pendant_pair_shifts(pairs)
    increments = [shifts.get(i, 0) for i in range(width)]
    edges, maximum, mixed = budget._pendant_positive_residuals(demands, increments, private)
    return pairs, increments, edges, maximum, mixed


@pytest.mark.parametrize(("residual", "expected"), ((1, (5, 2, 1, 1, 1, 2, 2, 1, 4)), (4, (8, 5, 1, 1, 1, 1, 3, 1, 4))))
def test_pendant_residual_matching_reconstructs_unequal_shared_root_pairs(residual, expected):
    from torch_bsf import _robust_bipartite_budget as budget

    demands = _two_pendant_pairs_on_a_bipartite_core()
    for edge in product(range(2), range(2, 5)):
        demands[edge] += residual - 1
    pairs, increments, edges, maximum, mixed = _pendant_fixture_residual(demands, 9)
    width = 5
    setup = 6 * width + 8 * len(edges) + (width + 2 * len(edges)) * width.bit_length()
    required = setup + budget._matching_phase_work_bound(width, len(edges))
    with patch.object(budget, "_bipartite_tight_cover", wraps=budget._bipartite_tight_cover) as match:
        assert budget._pendant_residual_cover(demands, increments, edges, maximum, mixed, required - 1) == (None, 0, False)
        match.assert_not_called()
        cover, work, odd = budget._pendant_residual_cover(demands, increments, edges, maximum, mixed, required)
    match.assert_called_once()
    assert cover is not None and 0 < work <= required and not odd
    for vertex in cover:
        increments[vertex] += maximum
    budget._reconstruct_pendant_pairs(pairs, increments)
    assert tuple(1 + count for count in increments) == expected


def test_reconstruct_pendant_pairs_after_floors_meet_every_edge():
    from torch_bsf import _robust_bipartite_budget as budget

    demands = dict.fromkeys(product(range(2), range(2, 5)), 4)
    for root in range(5):
        first = 5 + 2 * root
        demands.update({(root, first): 3, (root, first + 1): 3, (first, first + 1): 2})
    pairs, increments, edges, maximum, mixed = _pendant_fixture_residual(demands, 15)
    assert (edges, maximum, mixed) == ([], 0, False)
    budget._reconstruct_pendant_pairs(pairs, increments)
    assert increments == [2] * 5 + [1] * 10


@pytest.mark.parametrize("obstruction", ("shared root", "cactus", "leaf"))
def test_pendant_topology_declines_unsupported_shapes_before_sizing(obstruction):
    from torch_bsf import _robust_bipartite_budget as budget

    demands = _two_pendant_pairs_on_a_bipartite_core()
    if obstruction != "shared root":
        demands.update({(1, 9): 3, (1, 10): 3, (9, 10): 2})
    if obstruction == "cactus":
        del demands[0, 4], demands[1, 4]
    if obstruction == "leaf":
        demands[4, 11] = 1
    cache: list[budget._DemandComponents] = []
    assert (
        budget._pendant_pair_topology(
            demands, assignment_allowance=0, component_cache=cache, cactus_cache=[], cactus_allowance=10_000
        )
        is None
    )
    assert len(cache) == 1 and set(cache[0][0]) == demands.keys()


def test_mixed_pendant_pair_cover_checks_the_strongest_matching_and_its_budget():
    from torch_bsf import _robust_bipartite_budget as budget

    demands = _two_pendant_pairs_on_a_bipartite_core()
    for j in range(2, 5):
        demands[0, j] += 1

    def solve(allowance):
        _, increments, edges, maximum, mixed = _pendant_fixture_residual(demands, 9)
        assert mixed
        return budget._pendant_residual_cover(demands, increments, edges, maximum, mixed, allowance)

    matching = budget._matching_cover
    with patch.object(budget, "_matching_cover", wraps=matching) as match:
        cover, work, odd = solve(10_000)
    assert cover is None and work > 0 and not odd
    assert match.call_count == 2

    # A second strongest neighbor saturates the selected two-vertex side.
    demands[1, 3] += 1
    width, edges, strongest = 5, 6, 4
    setup = 14 * width + 18 * edges + (width + 2 * edges) * width.bit_length()
    required = setup + budget._matching_phase_work_bound(width, strongest)
    for allowance, expected_work in ((setup - 1, 0), (required - 1, edges)):
        with patch.object(budget, "_matching_cover", side_effect=AssertionError("unfunded match")):
            assert solve(allowance) == (None, expected_work, False)
    with patch.object(budget, "_matching_cover", wraps=matching) as match:
        cover, work, odd = solve(required)
    assert cover == {0, 1} and 0 < work <= required and not odd
    match.assert_called_once()

    demands[2, 3] = 1
    with patch.object(budget, "_matching_cover", side_effect=AssertionError("matched an odd residual")):
        cover, work, odd = solve(10_000)
    assert cover is None and work > 0 and odd


@pytest.mark.parametrize("swap_seed", (False, True))
def test_public_mixed_pendant_pair_cover_is_invariant_under_relabeling(swap_seed):
    from torch_bsf import _robust_bipartite_budget as budget

    shorter, faces = 23, 8
    core = 2 * shorter + 1
    demands = {(i, shorter + (i + shift) % shorter): 6 if shift < 2 else 5 for i in range(shorter) for shift in range(3)}
    demands.update({(i, core - 1): 5 for i in range(3)})
    for root in range(core):
        first = core + 2 * root
        demands[root, first] = demands[root, first + 1] = 3
        demands[first, first + 1] = 2
    if swap_seed:
        labels = list(range(3 * core))
        labels[0], labels[core - 1] = labels[core - 1], labels[0]
        demands = {(min(labels[i], labels[j]), max(labels[i], labels[j])): d for (i, j), d in demands.items()}

    domain = SimploidalSet()
    blocks = [[domain.add_vertex() for _ in range(faces)] for _ in range(3 * core)]
    space = BezierSpace.on_set(domain, degree=1)
    weights = [dict.fromkeys(blocks[i] + blocks[j], 1) for i, j in demands]
    targets = [1 - Fraction(demand, 4 * faces) for demand in demands.values()]
    # The last core vertex has only weak edges. The strongest edges
    # saturate the side with 23 vertices in either labeling.
    minimum = 4 * core + 2 * shorter
    with patch.object(budget, "_doubled_cut_row_cover", side_effect=AssertionError("expected strongest-edge witness")):
        counts = sampling.minimum_robust_skeleton_risk_counts(space, targets, weights, max_additional_rows=minimum)
    assert sum(counts.values()) == 3 * core * faces + minimum == 1362
    assert all(
        sum(Fraction(1, 2 * faces * counts[space.cell_id(vertex)]) for vertex in chart) <= target
        for chart, target in zip(weights, targets, strict=True)
    )


def test_mixed_pendant_pair_cover_orients_disconnected_residual_components_independently():
    from torch_bsf import _robust_bipartite_budget as budget

    local = _two_pendant_pairs_on_a_bipartite_core()
    for j in range(2, 5):
        local[0, j] += 1
    local[1, 3] += 1
    labels = [11, 10, 9, *range(12, 18)]
    demands = {**local, **{(min(labels[i], labels[j]), max(labels[i], labels[j])): d for (i, j), d in local.items()}}
    pairs, increments, edges, maximum, mixed = _pendant_fixture_residual(demands, 18)
    cover, _, odd = budget._pendant_residual_cover(demands, increments, edges, maximum, mixed, 10_000)
    assert cover is not None and not odd
    for vertex in cover:
        increments[vertex] += maximum
    budget._reconstruct_pendant_pairs(pairs, increments)
    assert sum(increments) == 24
    assert all(increments[i] + increments[j] >= demand for (i, j), demand in demands.items())


def _hall_deficient_pendant_demands(copies: int) -> dict[tuple[int, int], int]:
    local = {(i, 5): 5 for i in range(3)}
    local.update({(3, j): 5 for j in range(5, 9)})
    local.update({(4, j): 5 for j in range(6, 9)})
    local.update({(0, 5): 6, (3, 6): 6, (4, 7): 6})
    demands = {(9 * group + i, 9 * group + j): demand for group in range(copies) for (i, j), demand in local.items()}
    for group in range(copies):
        i, j = 9 * group + 3, 9 * ((group + 1) % copies) + 8
        demands[min(i, j), max(i, j)] = 5
    for root in range(9 * copies):
        first = 9 * copies + 2 * root
        demands[root, first] = demands[root, first + 1] = 3
        demands[first, first + 1] = 2
    return demands


@pytest.mark.parametrize(("copies", "expected"), ((5, 1290), (6, 1548)))
def test_public_pendant_pair_cover_uses_the_full_cover_after_side_refusal(copies, expected):
    from torch_bsf import _robust_bipartite_budget as budget

    faces = 8
    demands = _hall_deficient_pendant_demands(copies)
    domain = SimploidalSet()
    blocks = [[domain.add_vertex() for _ in range(faces)] for _ in range(27 * copies)]
    space = BezierSpace.on_set(domain, degree=1)
    weights = [dict.fromkeys(blocks[i] + blocks[j], 1) for i, j in demands]
    targets = [1 - Fraction(demand, 4 * faces) for demand in demands.values()]
    # Each component contributes 36 rows before the three strongest-edge
    # pairs require six more. The weak connecting edges meet the same cover.
    minimum = 42 * copies
    with patch.object(budget, "_doubled_cut_row_cover", side_effect=AssertionError("expected full-cover witness")):
        counts = sampling.minimum_robust_skeleton_risk_counts(space, targets, weights, max_additional_rows=minimum)
        if copies == 6:
            with pytest.raises(ValueError, match="No robust design meets its targets within max_additional_rows"):
                sampling.minimum_robust_skeleton_risk_counts(space, targets, weights, max_additional_rows=minimum - 1)
    assert sum(counts.values()) == 27 * copies * faces + minimum == expected
    assert all(
        sum(Fraction(1, 2 * faces * counts[space.cell_id(vertex)]) for vertex in chart) <= target
        for chart, target in zip(weights, targets, strict=True)
    )


def test_full_pendant_cover_reuses_strongest_mates_and_respects_its_work_quote():
    from torch_bsf import _robust_bipartite_budget as budget

    demands = _hall_deficient_pendant_demands(1)
    matching = budget._matching_cover
    phases: list[tuple[int, int, int]] = []

    def record(left, neighbors, mate, spend):
        initial = sum(mate[i] >= 0 for i in left)
        before = spend.remaining
        cover = matching(left, neighbors, mate, spend)
        phases.append((initial, len(cover), before - spend.remaining))
        return cover

    def solve(allowance):
        phases.clear()
        pairs, increments, edges, maximum, mixed = _pendant_fixture_residual(demands, 27)
        with patch.object(budget, "_matching_cover", side_effect=record):
            cover, work, odd = budget._pendant_residual_cover(demands, increments, edges, maximum, mixed, allowance)
        assert not odd
        if cover is None:
            return None, work
        for vertex in cover:
            increments[vertex] += maximum
        budget._reconstruct_pendant_pairs(pairs, increments)
        return increments, work

    first, _ = solve(10_000)
    assert first is not None and sum(first) == 42
    assert [(initial, end) for initial, end, _ in phases] == [(0, 3), (3, 3)]
    width, edges = 9, 10
    setup = 14 * width + 18 * edges + (width + 2 * edges) * width.bit_length()
    strongest_work = budget._matching_phase_work_bound(width, 3)
    second_quote = budget._matching_phase_work_bound(width, edges) + 2 * width
    required = setup + max(strongest_work, phases[0][2] + second_quote)
    counts, work = solve(required - 1)
    assert counts is None and work == setup + phases[0][2]
    assert [(initial, end) for initial, end, _ in phases] == [(0, 3)]
    counts, work = solve(required)
    assert counts == first and work <= required
    assert [(initial, end) for initial, end, _ in phases] == [(0, 3), (3, 3)]

    demands[4, 7] = 5
    counts, work = solve(10_000)
    assert counts is None and work > 0
    assert [(initial, end) for initial, end, _ in phases] == [(0, 2), (2, 3)]


@pytest.mark.parametrize(
    ("side_width", "raise_weak", "swap_seed", "expected"),
    (
        (23, False, False, 1333),
        (24, False, False, 1392),
        (24, False, True, 1392),
        (24, True, False, 1392),
        (24, True, True, 1392),
    ),
)
def test_public_pendant_pair_cover_certifies_vertex_maxima_on_the_cheaper_side(side_width, raise_weak, swap_seed, expected):
    from torch_bsf import _robust_bipartite_budget as budget

    core, faces = 2 * side_width, 8
    demands = {
        (i, side_width + (i + shift) % side_width): 5
        + (i % 3 if shift == 0 else int(raise_weak and shift == 1 and i % 3 == 2))
        for i in range(side_width)
        for shift in range(3)
    }
    for root in range(core):
        first = core + 2 * root
        demands[root, first] = demands[root, first + 1] = 3
        demands[first, first + 1] = 2
    if swap_seed:
        labels = list(range(3 * core))
        labels[0], labels[side_width] = labels[side_width], labels[0]
        demands = {(min(labels[i], labels[j]), max(labels[i], labels[j])): d for (i, j), d in demands.items()}
    domain = SimploidalSet()
    blocks = [[domain.add_vertex() for _ in range(faces)] for _ in range(3 * core)]
    space = BezierSpace.on_set(domain, degree=1)
    weights = [dict.fromkeys(blocks[i] + blocks[j], 1) for i, j in demands]
    targets = [1 - Fraction(demand, 4 * faces) for demand in demands.values()]
    # The diagonal matching pays each left vertex's residual maximum.
    # Raising weak edges can increase the right side's cost alone.
    minimum = 8 * side_width + sum(1 + i % 3 for i in range(side_width))
    with (
        patch.object(budget, "_doubled_cut_row_cover", side_effect=AssertionError("expected vertex maxima witness")),
        patch.object(budget, "_pendant_mixed_weight_cover", wraps=budget._pendant_mixed_weight_cover) as certify,
    ):
        counts = sampling.minimum_robust_skeleton_risk_counts(space, targets, weights, max_additional_rows=minimum)
        certify.assert_called_once()
        if side_width == 24 and not raise_weak and not swap_seed:
            with pytest.raises(ValueError, match="No robust design meets its targets within max_additional_rows"):
                sampling.minimum_robust_skeleton_risk_counts(space, targets, weights, max_additional_rows=minimum - 1)
    assert sum(counts.values()) == 3 * core * faces + minimum == expected
    assert all(
        sum(Fraction(1, 2 * faces * counts[space.cell_id(vertex)]) for vertex in chart) <= target
        for chart, target in zip(weights, targets, strict=True)
    )


@pytest.mark.parametrize(
    ("exceptional_root", "second_demand", "pair_demand"),
    ((None, 3, 2), (0, 2, 2), (0, 3, 3), (1, 3, 3)),
)
def test_public_pendant_regular_maximum_certificate(exceptional_root, second_demand, pair_demand):
    from torch_bsf import _robust_bipartite_budget as budget

    shore, faces, strong, weak = 150, 8, 6, 5
    core = 2 * shore
    demands = {(i, shore + (i + step) % shore): strong if step < 2 else weak for i in range(shore) for step in range(3)}
    for root in range(core):
        first = core + 2 * root
        if root == exceptional_root:
            demands.update({(root, first): 3, (root, first + 1): second_demand, (first, first + 1): pair_demand})
        else:
            demands.update({(root, first): 3, (root, first + 1): 3, (first, first + 1): 2})
    domain = SimploidalSet()
    blocks = [[domain.add_vertex() for _ in range(faces)] for _ in range(3 * core)]
    space = BezierSpace.on_set(domain, degree=1)
    weights = [dict.fromkeys(blocks[i] + blocks[j], 1) for i, j in demands]
    targets = [1 - Fraction(demand, 4 * faces) for demand in demands.values()]
    # Either exception leaves the shifted core unchanged. Moving the
    # larger private edge from root 0 to root 1 relabels the same graph
    # and changes whether the first private pair blocks the old witness.
    minimum = (strong + 4) * shore + pair_demand - 2
    with (
        patch.object(budget, "_minimum_rectangular_assignment", side_effect=AssertionError("unexpected assignment")),
        patch.object(budget, "_matching_cover", side_effect=AssertionError("unexpected matching search")),
        patch.object(budget, "_minimum_threshold_cut_from_arcs", side_effect=AssertionError("unexpected threshold cut")),
    ):
        counts = sampling.minimum_robust_skeleton_risk_counts(space, targets, weights, max_additional_rows=minimum)
        with pytest.raises(ValueError, match="No robust design meets its targets within max_additional_rows"):
            sampling.minimum_robust_skeleton_risk_counts(space, targets, weights, max_additional_rows=minimum - 1)
    assert sum(counts.values()) == 3 * core * faces + minimum
    assert all(
        sum(Fraction(1, 2 * faces * counts[space.cell_id(vertex)]) for vertex in chart) <= target
        for chart, target in zip(weights, targets, strict=True)
    )


def test_pendant_split_prices_both_parts_before_aggregate_refusal():
    from torch_bsf import _robust_bipartite_budget as budget

    width, pair_count, faces = 300, 226, 8
    size = width + 2 * pair_count
    shifts = [2 * (i < pair_count) for i in range(width)]
    demands: dict[tuple[int, int], int] = {}
    for start in (0, 150):
        for i in range(150):
            a, b = start + i, start + (i + 1) % 150
            demands[min(a, b), max(a, b)] = 3 - i % 2 + shifts[a] + shifts[b]
    demands.update({(0, 150): 4, (0, 2): 4})
    for root in range(pair_count):
        first = width + 2 * root
        demands.update({(root, first): 3, (root, first + 1): 3, (first, first + 1): 2})
    domain = SimploidalSet()
    blocks = [[domain.add_vertex() for _ in range(faces)] for _ in range(size)]
    space = BezierSpace.on_set(domain, degree=1)
    weights = [dict.fromkeys(blocks[i] + blocks[j], 1) for i, j in demands]
    targets = [1 - Fraction(demand, 4 * faces) for demand in demands.values()]
    price_split = budget._plan_split_pendant_cut

    def record_split(sizing, parts, allowance, fallback_work, work):
        assert [part.vertices for part in parts] == [150, 150]
        assert work.remaining == 56
        assert price_split(sizing, parts, allowance, fallback_work, work) is None
        assert work.remaining == 8

    with (
        patch.object(budget, "_plan_split_pendant_cut", side_effect=record_split) as split,
        patch.object(budget, "_pendant_regular_cover_fits", side_effect=AssertionError("unfunded regular proof executed")),
        patch.object(budget, "_pendant_positive_residuals", side_effect=AssertionError("unfunded split materialized")),
        patch.object(budget, "_minimum_threshold_cut_from_arcs", side_effect=AssertionError("unfunded cut executed")),
        patch.object(budget, "_minimum_rectangular_assignment", side_effect=AssertionError("unfunded assignment executed")),
        pytest.raises(ValueError, match="exceeds its work limit"),
    ):
        sampling.minimum_robust_skeleton_risk_counts(space, targets, weights, max_additional_rows=1354)
    split.assert_called_once()


def test_pendant_regular_certificate_one_short_leaves_scalar_credit_unused():
    from torch_bsf import _robust_bipartite_budget as budget

    width, pair_count = 300, 221
    size = width + 2 * pair_count
    shifts = [2 * (i < pair_count) for i in range(width)]
    demands: dict[tuple[int, int], int] = {}
    for i in range(width):
        j = (i + 1) % width
        demands[min(i, j), max(i, j)] = 10 - i % 2 + shifts[i] + shifts[j]
    demands[0, 2] = 4
    for root in range(pair_count):
        first = width + 2 * root
        demands.update({(root, first): 3, (root, first + 1): 3, (first, first + 1): 2})

    neighbors = budget._adjacency(demands)
    pairs = budget._eligible_pendant_pairs(neighbors, demands)
    deferred: list[budget._PendantFallbackAdjacency] = []
    assert pairs is not None
    with patch.object(budget, "_pendant_regular_cover_fits", side_effect=AssertionError("unfunded regular proof executed")):
        assert (
            budget._prepare_guaranteed_pendant_cut(
                size, neighbors, demands, pairs, 700_000, 7_000, deferred, legacy_work=900_000, original_scale=1
            )
            is None
        )
    assert len(deferred) == 1 and deferred[0].preview_work == 4 * len(demands) - 15


def test_pendant_regular_certificate_preserves_unobstructed_legacy_options():
    from torch_bsf import _robust_bipartite_budget as budget

    sizing = budget._PendantCutSizing(100, 150, 600, 850, 300, 1, active_shift_sum=200)
    setup = budget._pendant_weighted_setup(sizing.vertices, sizing.edges)
    # A valid residual certificate need not rule out an original maximum
    # matching, a structured plan, or an affordable threshold or assignment.
    fits = budget._pendant_regular_cover_fits
    assert fits(sizing, 300, 450, 100, setup, 1_000_000, None, 1)
    assert not fits(sizing, 300, 450, 100, setup - 1, 1_000_000, None, 1)
    lower = 1200
    assert not fits(sizing, 300, 450, 100, setup, lower * (lower + 1), None, 1)
    assert not fits(sizing, 300, 390, 100, setup, 1_000_000, None, 1)
    assignment = budget._doubled_assignment_work(110)
    assert not fits(sizing, 110, 450, 100, setup, assignment, None, 1)

    assert not fits(sizing, 300, 450, 100, setup, 1_000_000, None, 2)

    pair = budget._PendantDemandPair(0, 100, 101, 3, 3, 3)
    assert not budget._pendant_pair_shifts([pair])[-1]
    weaker_incidence = pair._replace(second_demand=2, pair_demand=2)
    assert budget._pendant_pair_shifts([pair, weaker_incidence])[-1]
    assert budget._pendant_pair_shifts([weaker_incidence, pair])[-1]


def test_pendant_maximum_side_cover_respects_the_matching_quote():
    from torch_bsf import _robust_bipartite_budget as budget

    width = 5
    demands = {(i, j): 6 if i == 0 else 5 for i, j in product(range(2), range(2, 5))}
    for root in range(width):
        first = width + 2 * root
        demands.update({(root, first): 3, (root, first + 1): 3, (first, first + 1): 2})
    pairs, increments, edges, maximum, mixed = _pendant_fixture_residual(demands, 15)
    earlier, earlier_work, odd = budget._pendant_residual_cover(demands, increments, edges, maximum, mixed, 10_000)
    assert earlier is None and earlier_work > 0 and not odd
    setup = budget._pendant_weighted_setup(width, len(edges))
    quote = budget._matching_phase_work_bound(width, len(edges))
    solve = budget._pendant_mixed_weight_cover
    with patch.object(budget, "_pendant_bipartite_residual_cut", return_value=(None, 0)):
        assert solve(demands, increments, edges, setup - 1, matching_slack=quote) == (None, 0)
        assert solve(demands, increments, edges, setup + quote, matching_slack=quote - 1) == (None, setup)
    amounts, work = solve(demands, increments, edges, setup + quote, matching_slack=quote)
    assert amounts is not None and setup < work <= setup + quote
    for vertex, amount in amounts.items():
        increments[vertex] += amount
    budget._reconstruct_pendant_pairs(pairs, increments)
    assert tuple(increments) == (4, 3, 2, 2, 2, 0, 2, 0, 2, 1, 1, 1, 1, 1, 1)

    demands[2, 3] = 5
    _, increments, edges, _, _ = _pendant_fixture_residual(demands, 15)
    assert solve(demands, increments, edges, 10_000, matching_slack=10_000) == (
        None,
        budget._pendant_weighted_setup(width, len(edges)),
    )


def test_pendant_maximum_side_cover_orients_each_connected_component():
    from torch_bsf import _robust_bipartite_budget as budget

    demands = {(i, j): 2 - i for i, j in product(range(2), range(2, 5))}
    demands.update({(i, j): 10 - j for i, j in product(range(5, 8), range(8, 10))})
    plan = budget._pendant_mixed_weight_cover(demands, [0] * 10, list(demands), 10_000, matching_slack=10_000)
    assert plan is not None
    counts, _ = plan
    assert counts == {0: 2, 1: 1, 8: 2, 9: 1}


def test_pendant_maximum_side_cover_requires_a_matching_of_the_selected_maxima():
    from torch_bsf import _robust_bipartite_budget as budget

    # The first two left vertices share their unique maximum-demand neighbor.
    demands = {(i, j): 7 if (i < 2) == (j == 3) else 5 for i, j in product(range(3), range(3, 6))}
    for root in range(6):
        first = 6 + 2 * root
        demands.update({(root, first): 3, (root, first + 1): 3, (first, first + 1): 2})
    _, increments, edges, _, _ = _pendant_fixture_residual(demands, 18)
    with patch.object(budget, "_pendant_bipartite_residual_cut", return_value=(None, 0)) as cut:
        counts, work = budget._pendant_mixed_weight_cover(demands, increments, edges, 10_000, matching_slack=10_000)
    cut.assert_called_once()
    assert counts is None and work > 0


def _weighted_pendant_path_ring(copies, scale=1):
    width = 4 * copies
    demands = {}
    for copy in range(copies):
        left, right, other_left, other_right = range(4 * copy, 4 * copy + 4)
        following = 4 * ((copy + 1) % copies) + 3
        demands[left, right] = demands[other_left, other_right] = 4 + 2 * scale
        demands[right, other_left] = 4 + 3 * scale
        demands[min(left, following), max(left, following)] = 4 + scale
        demands[min(other_left, following), max(other_left, following)] = 4 + scale
    for root in range(width):
        first = width + 2 * root
        demands[root, first] = demands[root, first + 1] = 3
        demands[first, first + 1] = 2
    return demands


@pytest.mark.parametrize("sizing_fits", (False, True))
def test_unaffordable_pendant_cut_leaves_the_full_legacy_work_allowance(sizing_fits):
    from torch_bsf import _robust_bipartite_budget as budget

    copies = 100
    demands = _weighted_pendant_path_ring(copies)
    floors = [0] * (12 * copies)
    size, edges = len(floors), len(demands)
    preparation = 4 * size + 6 * edges
    reconstruction = 53
    fallback = (size + 2 * edges) + (3 * size + 2 * edges)
    fixed_pendant = 16 * size + 12 * edges
    limit = (1 << 20) if sizing_fits else preparation + reconstruction + fallback + fixed_pendant - 1
    meter = budget._ProportionalCutWork(limit)
    meter.reconstruction_fixed_work = reconstruction

    class FallbackReached(Exception):
        pass

    def record_fallback(_size, _reduced, spend, *, integer_variants, pendant_graph, components, cactus):
        assert integer_variants
        assert (pendant_graph is not None) == sizing_fits
        if pendant_graph is not None:
            assert pendant_graph.preview_work <= 4 * edges
        assert (components is not None) == sizing_fits
        if components is not None:
            assert len(components) == 1 and set(components[0]) == demands.keys()
        assert spend.remaining >= reconstruction + fallback
        assert spend.rounding_work == 3 * size + 2 * edges
        assert spend.remaining == limit - preparation
        raise FallbackReached

    with (
        patch.object(budget, "_matching_cover", side_effect=AssertionError("matched without a guaranteed cut")),
        patch.object(budget, "_try_global_doubled_cut_row_cover", side_effect=record_fallback) as doubled,
        pytest.raises(FallbackReached),
    ):
        budget._minimum_detected_row_block_cover(demands, floors, meter)
    doubled.assert_called_once()


def test_affordable_assignment_preserves_the_proportional_reconstruction_budget():
    from torch_bsf import _robust_bipartite_budget as budget

    core = (
        (4, 8, 6, 4, 5),
        (0, 2, 5, 6, 0),
        (0, 7, 4, 8, 7),
        (1, 7, 3, 6, 2),
        (7, 1, 5, 7, 3),
    )
    demands = {(i, j): value for i, row in enumerate(core) for j, value in enumerate(row, 5) if value}
    demands.update(dict.fromkeys(((0, 10), (0, 11), (10, 11), (5, 12), (5, 13), (12, 13)), 2))
    faces = 5_218
    binding = [
        tuple((vertex * faces + k, Fraction(2, 4 * faces - demand)) for vertex in edge for k in range(faces))
        for edge, demand in demands.items()
    ]
    floors = [1] * (14 * faces)
    # Matching the core with (7, 8, 9, 6, 5) requires 33 rows.
    # The two disjoint private edges require four more.
    allowance = 37
    with (
        patch.object(budget, "_prepare_guaranteed_pendant_cut", side_effect=AssertionError("unexpected residual setup")),
        patch.object(budget, "_doubled_assignment_plan", wraps=budget._doubled_assignment_plan) as assignment,
    ):
        counts = sampling._minimum_proportional_bipartite_counts(binding, floors, Fraction(1), len(floors) + allowance)
    assignment.assert_called_once()
    assert counts is not None and sum(counts) == len(floors) + allowance
    assert all(sum(coefficient / counts[index] for index, coefficient in chart) <= 1 for chart in binding)


def test_single_pendant_root_preserves_the_root_forest_budget():
    from torch_bsf import _robust_bipartite_budget as budget

    path_size = 8_200
    size = path_size + 3
    demands = {(0, vertex): 2 for vertex in range(1, size)}
    demands.update({(vertex, vertex + 1): 2 for vertex in range(1, path_size)})
    demands[path_size + 1, path_size + 2] = 1
    meter = budget._ProportionalCutWork(1 << 20)
    meter.reconstruction_fixed_work = 53
    with (
        patch.object(budget, "_prepare_guaranteed_pendant_cut", side_effect=AssertionError("unexpected residual setup")),
        patch.object(budget, "_plan_doubled_root_forest_cover", wraps=budget._plan_doubled_root_forest_cover) as forest,
    ):
        witness = budget._minimum_detected_row_block_cover(demands, [0] * size, meter)
    forest.assert_called_once()
    # The path has a matching of size path_size/2 disjoint from the
    # three-vertex triangle, which needs three more rows.
    assert witness is not None and sum(witness) == path_size + 3
    assert all(witness[i] + witness[j] >= demand for (i, j), demand in demands.items())
    assert meter.remaining == 80_789


def _nonbipartite_pendant_gadget_chain(copies):
    width = 5
    template = {(i, j): 6 if i == 0 else 5 for i, j in product(range(2), range(2, 5))}
    template[2, 3] = 5
    for root in range(width):
        leaf = width + 2 * root
        template[root, leaf] = template[root, leaf + 1] = 3
        template[leaf, leaf + 1] = 2
    demands = {(15 * k + i, 15 * k + j): demand for k in range(copies) for (i, j), demand in template.items()}
    demands.update({(15 * k, 15 * (k + 1)): 4 for k in range(copies - 1)})
    return demands


def _stretched_cubic_row_demands(shore):
    demands = {(0, 1): 2}
    for first in range(shore):
        for step in range(3):
            second = shore + (first + step) % shore
            near = 2 * shore + 2 * (3 * first + step)
            far = near + 1
            middle = 3 if step < 2 else 2
            demands[first, near] = demands[second, far] = middle + 1
            demands[near, far] = middle
    return demands


def test_public_robust_sampling_folds_private_odd_paths():
    from torch_bsf import _robust_bipartite_budget as budget

    shore, faces = 46, 8
    demands = _stretched_cubic_row_demands(shore)
    domain = SimploidalSet()
    blocks = [[domain.add_vertex() for _ in range(faces)] for _ in range(8 * shore)]
    space = BezierSpace.on_set(domain, degree=1)
    weights = [dict.fromkeys(blocks[i] + blocks[j], 1) for i, j in demands]
    targets = [1 - Fraction(demand, 4 * faces) for demand in demands.values()]
    # The middle edges cost eight per shore vertex. Each port needs one
    # row, and after those floors the strong diagonal matching costs three.
    minimum = 13 * shore
    with patch.object(budget, "_weighted_doubled_row_cover", side_effect=AssertionError("expected folded path cover")):
        counts = sampling.minimum_robust_skeleton_risk_counts(space, targets, weights, max_additional_rows=minimum)
        with pytest.raises(ValueError, match="No robust design meets its targets within max_additional_rows"):
            sampling.minimum_robust_skeleton_risk_counts(space, targets, weights, max_additional_rows=minimum - 1)
    assert sum(counts.values()) == 3542
    assert all(
        sum(Fraction(1, 2 * faces * counts[space.cell_id(vertex)]) for vertex in chart) <= target
        for chart, target in zip(weights, targets, strict=True)
    )


@pytest.mark.parametrize("seam_demand", (2, 3))
def test_odd_path_cover_preserves_the_weighted_fallback_on_refusal(seam_demand):
    from torch_bsf import _robust_bipartite_budget as budget

    shore, work = 46, 270_000
    demands = _stretched_cubic_row_demands(shore)
    # Demand three exceeds the two certified port floors. Demand two is
    # structurally eligible but its full cut quote exceeds this allowance.
    demands[0, 1] = seam_demand
    floors = [0] * (8 * shore)

    def attempt():
        meter = budget._ProportionalCutWork(work)
        meter.reconstruction_fixed_work = 87
        with pytest.raises(budget._RobustSpecializationUnavailable) as failure:
            budget._minimum_detected_row_block_cover(demands, floors, meter)
        return str(failure.value), meter.remaining

    with patch.object(budget, "_odd_path_fallback_adjacency", return_value=None):
        expected = attempt()
    with (
        patch.object(budget, "_try_odd_path_row_cover", wraps=budget._try_odd_path_row_cover) as fold,
        patch.object(budget, "_solve_pendant_threshold_cut", side_effect=AssertionError("unfunded folded cut")),
    ):
        assert attempt() == expected
    fold.assert_called_once()


def test_odd_path_preparation_keeps_the_weighted_assignment_order():
    from torch_bsf import _robust_bipartite_budget as budget

    shore = 4
    demands = _stretched_cubic_row_demands(shore)
    floors = [0] * (8 * shore)

    def attempt():
        meter = budget._ProportionalCutWork(100_000)
        counts = budget._minimum_detected_row_block_cover(demands, floors, meter)
        assert counts is not None and sum(counts) == 13 * shore
        return counts, meter.remaining

    with patch.object(budget, "_try_global_doubled_cut_row_cover", return_value=None):
        with (
            patch.object(budget, "_odd_path_fallback_adjacency", return_value=None),
            patch.object(budget, "_adjacency", wraps=budget._adjacency) as original,
        ):
            expected = attempt()
        with patch.object(budget, "_adjacency", wraps=budget._adjacency) as shared:
            assert attempt() == expected
        # The weighted planner and executor share one ordered adjacency.
        # Their tight-rounding adjacency is built separately in both runs.
        assert sum(isinstance(call.args[0], tuple) for call in original.call_args_list) == 2
        assert sum(isinstance(call.args[0], tuple) for call in shared.call_args_list) == 1


@pytest.mark.parametrize(
    "edges",
    (((0, 1),), ((0, 1), (1, 2), (2, 3), (3, 4), (0, 4))),
    ids=("leaf_seed", "no_port"),
)
def test_odd_path_recognition_rejects_a_seed_without_a_port(edges):
    from torch_bsf import _robust_bipartite_budget as budget
    from torch_bsf import _robust_odd_path_cover as odd

    demands = dict.fromkeys(edges, 1)
    trial = budget._ProportionalCutWork(50)
    assert odd._plan_odd_path_cover(budget._adjacency(demands), demands, trial) is None


@pytest.mark.parametrize(
    ("remove", "add"),
    (
        (((12, 13), (6, 13)), ((6, 12),)),
        (((12, 13),), ((12, 48), (13, 48))),
        ((), ((0, 2),)),
        ((), ((0, 48), (48, 49), (9, 49))),
        (((0, 1),), ()),
        ((), ((0, 48), (48, 49), (6, 49))),
    ),
    ids=("short_path", "long_path", "extra_ordinary_edge", "fourth_arm", "no_ordinary_edge", "parallel_paths"),
)
def test_odd_path_cover_declines_unsupported_shapes_without_spending(remove, add):
    from torch_bsf import _robust_bipartite_budget as budget

    demands = _stretched_cubic_row_demands(6)
    for edge in remove:
        demands.pop(edge)
    demands.update(dict.fromkeys(add, 3))
    neighbors = budget._adjacency(demands)
    graph = budget._PendantFallbackAdjacency(neighbors, 0)
    spend = budget._ProportionalCutWork(10_000)
    with patch.object(budget, "_pendant_threshold_cut_work", side_effect=AssertionError("quoted an invalid shape")):
        assert budget._try_odd_path_row_cover(len(neighbors), demands, spend, graph) is None
    assert spend.remaining == 10_000


@pytest.mark.parametrize(("shore", "work"), ((3, 8_000), (46, 1_100_000)), ids=("discovery_credit", "legacy_cut"))
def test_odd_path_cover_preserves_discovery_and_legacy_cut_allowances(shore, work):
    from torch_bsf import _robust_bipartite_budget as budget

    demands = _stretched_cubic_row_demands(shore)
    if shore == 3:
        # Starting inside this path uses the remaining discovery credit.
        first = (6, 7)
        demands = {first: demands[first], **demands}
    graph = budget._PendantFallbackAdjacency(budget._adjacency(demands), 0)
    spend = budget._ProportionalCutWork(work)
    with patch.object(budget, "_pendant_threshold_cut_work", side_effect=AssertionError("quoted an unadmitted path")):
        assert budget._try_odd_path_row_cover(8 * shore, demands, spend, graph) is None
    assert spend.remaining == work


def test_odd_path_preflight_keeps_a_deferred_adjacency():
    from torch_bsf import _robust_bipartite_budget as budget

    demands = _stretched_cubic_row_demands(6)
    prior = budget._PendantFallbackAdjacency(budget._adjacency(demands), 17)
    deferred = [prior]
    with patch.object(budget, "_adjacency", side_effect=AssertionError("replaced an earlier preview")):
        assert budget._odd_path_fallback_adjacency(48, len(demands), 1, (tuple(demands),), deferred) is None
    assert deferred == [prior]


def test_odd_path_cover_prices_only_positive_folded_demands():
    from torch_bsf import _robust_bipartite_budget as budget
    from torch_bsf import _robust_odd_path_cover as odd

    demands = _stretched_cubic_row_demands(6)
    demands[0, 12] = demands[6, 13] = 1
    trial = budget._ProportionalCutWork(20_000)
    plan = odd._plan_odd_path_cover(budget._adjacency(demands), demands, trial)
    assert plan is not None
    assert (0, 6) not in {(i, j) for i, j, _ in plan.demands}


def test_pendant_residual_sizing_stops_at_its_budget_and_ignores_removed_edges():
    from torch_bsf import _robust_bipartite_budget as budget

    neighbors = {0: {1, 2}, 1: {0, 2}, 2: {0, 1}}
    demands = {(0, 1): 1, (0, 2): 1, (1, 2): 1}
    size = budget._size_pendant_residual_cut
    with pytest.raises(budget._RobustSpecializationUnavailable, match="work limit"):
        size(neighbors, demands, {}, set(), budget._ProportionalCutWork(6))
    assert size(neighbors, demands, {}, set(), budget._ProportionalCutWork(30)) is None
    expected = budget._PendantCutSizing(2, 1, 2, 1, 1, 1)
    assert size(neighbors, demands, {1: 1}, set(), budget._ProportionalCutWork(30)) == expected
    assert size(neighbors, demands, {}, {1}, budget._ProportionalCutWork(30)) == expected


def test_nonbipartite_pendant_rejection_stops_after_the_first_coloring():
    from torch_bsf import _robust_bipartite_budget as budget

    demands = _nonbipartite_pendant_gadget_chain(1)
    meter = budget._ProportionalCutWork(5000)
    meter.reconstruction_fixed_work = 53
    with (
        patch.object(budget, "_pendant_positive_residuals", side_effect=AssertionError("built residual edges after veto")),
        patch.object(budget, "_pendant_mixed_weight_cover", side_effect=AssertionError("repeated residual coloring")),
    ):
        counts = budget._minimum_detected_row_block_cover(demands, [0] * 15, meter)
    assert counts is not None and sum(counts) == 24
    assert all(counts[i] + counts[j] >= demand for (i, j), demand in demands.items())
    # The old doubled route leaves 613. Its reused adjacency covers the
    # five private pairs and eleven lazy steps within the shared budget.
    assert meter.remaining == 613


def test_connected_pendant_refusal_reuses_the_adjacency_before_the_tight_fallback():
    from torch_bsf import _robust_bipartite_budget as budget
    from torch_bsf import _robust_cover as cover

    demands = _nonbipartite_pendant_gadget_chain(8)
    meter = budget._ProportionalCutWork(849_400)
    meter.reconstruction_fixed_work = 53
    adjacency = cover._adjacency
    builds = []

    def record_build(edges):
        neighbors = adjacency(edges)
        if len(edges) == len(demands) and set(edges) == demands.keys():
            builds.append(neighbors)
        return neighbors

    with (
        patch.object(budget, "_adjacency", side_effect=record_build),
        patch.object(cover, "_adjacency", side_effect=record_build),
        patch.object(budget, "gcd", wraps=budget.gcd) as scale,
        patch.object(budget, "_try_global_doubled_cut_row_cover", wraps=budget._try_global_doubled_cut_row_cover) as fallback,
        patch.object(budget, "_plan_normalized_doubled_component", wraps=budget._plan_normalized_doubled_component) as plan,
        patch.object(budget, "_pendant_positive_residuals", side_effect=AssertionError("built residual edges after veto")),
    ):
        counts = budget._minimum_detected_row_block_cover(demands, [0] * 120, meter)
    assert counts == ((4, 3, 2, 3, 2) + (1,) * 10) * 8
    assert meter.remaining == 114
    assert len(builds) == 1
    plan.assert_called_once()
    assert plan.call_args.kwargs["neighbors"] is builds[0]
    assert plan.call_args.kwargs["leafless"]
    assert fallback.call_args.args[1] is demands
    assert sum(len(call.args) == len(demands) for call in scale.call_args_list) == 1


@pytest.mark.parametrize(("scale", "limit", "expected"), ((1, 26_129, 48), (2, 8_117, 94)))
def test_disconnected_pendant_support_reuses_legacy_component_discovery(scale, limit, expected):
    from torch_bsf import _robust_bipartite_budget as budget
    from torch_bsf import _robust_cover as cover

    gadget = _nonbipartite_pendant_gadget_chain(1)
    demands = {(15 * k + i, 15 * k + j): scale * value for k in range(2) for (i, j), value in gadget.items()}
    meter = budget._ProportionalCutWork(limit)
    meter.reconstruction_fixed_work = 53
    with (
        patch.object(budget, "_prepare_guaranteed_pendant_cut", side_effect=AssertionError("unexpected residual setup")),
        patch.object(budget, "_adjacency_edge_components", wraps=budget._adjacency_edge_components) as discover,
        patch.object(budget, "_doubled_fallback_components", wraps=budget._doubled_fallback_components) as fallback,
    ):
        counts = budget._minimum_detected_row_block_cover(demands, [0] * 30, meter)
    discover.assert_called_once()
    fallback.assert_called_once()
    assert fallback.call_args.args[2] is None
    assert fallback.call_args.kwargs["components"] == tuple(cover._edge_components(tuple(demands), order_edges=False))
    assert counts is not None and sum(counts) == expected
    assert all(counts[i] + counts[j] >= demand for (i, j), demand in demands.items())
    assert meter.remaining == 53


@pytest.mark.parametrize(("limit", "remaining"), ((15_456, 53), (16_000, 597)))
def test_affordable_assignment_preserves_the_weighted_pendant_fallback(limit, remaining):
    from torch_bsf import _robust_bipartite_budget as budget

    demands = _weighted_pendant_path_ring(2, 30)
    demands[1, 2] += 1
    meter = budget._ProportionalCutWork(limit)
    meter.reconstruction_fixed_work = 53
    with (
        patch.object(budget, "_prepare_guaranteed_pendant_cut", side_effect=AssertionError("unexpected residual setup")),
        patch.object(budget, "_weighted_doubled_row_cover", wraps=budget._weighted_doubled_row_cover) as weighted,
    ):
        counts = budget._minimum_detected_row_block_cover(demands, [0] * 24, meter)
    weighted.assert_called_once()
    assert counts is not None and sum(counts) == 273
    assert all(counts[i] + counts[j] >= demand for (i, j), demand in demands.items())
    assert meter.remaining == remaining


def _late_odd_pendant_gadget_chain(copies):
    template = {(i, j): 5 for i, j in product(range(2), range(2, 5))}
    for root in range(5):
        leaf = 5 + 2 * root
        template[root, leaf] = template[root, leaf + 1] = 3
        template[leaf, leaf + 1] = 2
    demands = {
        (15 * k + i, 15 * k + j): demand
        for k in range(copies)
        for (i, j), demand in (template | ({(2, 3): 5} if k == copies - 1 else {})).items()
    }
    demands.update({(15 * k, 15 * (k + 1)): 4 for k in range(copies - 1)})
    return demands


def test_complete_pendant_sizing_finds_a_late_odd_edge_without_matching_setup():
    from torch_bsf import _robust_bipartite_budget as budget

    demands = _late_odd_pendant_gadget_chain(8)
    floors = [0] * 120
    neighbors = budget._adjacency(tuple(demands))
    pairs = _pendant_fixture_pairs(neighbors, demands)
    shifts, private, _ = budget._pendant_pair_shifts(pairs)
    short = len(neighbors) + len(demands)
    size = budget._size_pendant_residual_cut
    with pytest.raises(budget._RobustSpecializationUnavailable, match="work limit"):
        size(neighbors, demands, shifts, private, budget._ProportionalCutWork(short))
    credit = 4 * len(demands)
    complete = credit - 5 * len(pairs)
    trial = budget._ProportionalCutWork(complete)
    assert size(neighbors, demands, shifts, private, trial) is None
    visits = complete - trial.remaining
    assert short < visits <= complete

    reconstruction = 53
    fixed = 16 * len(floors) + 12 * len(demands)
    limit = fixed + reconstruction + 48 * len(demands)
    meter = budget._ProportionalCutWork(limit)
    meter.reconstruction_fixed_work = reconstruction
    deferred: list[budget._PendantFallbackAdjacency] = []
    with patch.object(budget, "_pendant_positive_residuals", side_effect=AssertionError("built residual edges after veto")):
        assert (
            budget._try_pendant_pair_row_demand_cover(
                demands,
                floors,
                meter,
                fallback_work=0,
                deferred=deferred,
                assignment_allowance=0,
                component_cache=[],
                cactus_cache=[],
            )
            is None
        )
    assert len(deferred) == 1 and deferred[0].preview_work == 5 * len(pairs) + visits
    assert meter.remaining == limit
    components, shared = budget._doubled_fallback_components(demands, meter, deferred[0])
    assert len(components) == 1 and shared is deferred[0].neighbors
    assert meter.remaining == limit


@pytest.mark.parametrize(("scale", "faces", "expected"), ((1, 219, 26_457), (2, 164, 20_033)))
def test_proportional_pendant_late_odd_rejection_preserves_the_legacy_reconstruction_budget(scale, faces, expected):
    from torch_bsf import _robust_bipartite_budget as budget

    demands = {edge: scale * value for edge, value in _late_odd_pendant_gadget_chain(8).items()}
    width = 120
    # Raising the five roots and solving the private pairs costs 20 per
    # gadget. Seven shifted bipartite gadgets need two further rows each.
    # The last has an odd triangle and a disjoint edge requiring three.
    allowance = scale * (20 * 8 + 7 * 2 + 3)
    binding = [
        tuple((v * faces + k, Fraction(2, 4 * faces - demand)) for v in (i, j) for k in range(faces))
        for (i, j), demand in demands.items()
    ]
    floors = [1] * (faces * width)
    with patch.object(budget, "_pendant_positive_residuals", side_effect=AssertionError("built residual edges after veto")):
        counts = sampling._minimum_proportional_bipartite_counts(binding, floors, Fraction(1), len(floors) + allowance)
    assert counts is not None and sum(counts) == expected
    assert all(sum(coefficient / counts[index] for index, coefficient in chart) <= 1 for chart in binding)


def test_uniform_odd_pendant_residual_is_refused_after_coloring():
    from torch_bsf import _robust_bipartite_budget as budget

    demands = {(0, 1): 2, (0, 2): 2, (1, 2): 2}
    with patch.object(budget, "_matching_cover", side_effect=AssertionError("matched a nonbipartite residual")):
        refused = budget._pendant_residual_cover(demands, [0] * 3, list(demands), 2, False, 10_000)
    assert refused == (None, 63, True)


@pytest.mark.parametrize(("limit", "remaining"), ((59_700, 20), (100_000, 15_112)))
def test_pendant_rejection_reuses_topology_on_an_ordinary_bipartite_graph(limit, remaining):
    from torch_bsf import _robust_bipartite_budget as budget
    from torch_bsf import _robust_cover as cover

    demands = {(i, 20 + j): 4 if i == j else 2 for i, j in product(range(20), repeat=2)}
    components = tuple(cover._edge_components(tuple(demands), order_edges=False))
    meter = budget._ProportionalCutWork(limit)
    meter.reconstruction_fixed_work = 20
    with (
        patch.object(budget, "_adjacency", wraps=budget._adjacency) as build,
        patch.object(cover, "_adjacency", side_effect=AssertionError("rebuilt original adjacency")),
        patch.object(budget, "_doubled_fallback_components", wraps=budget._doubled_fallback_components) as fallback,
    ):
        counts = budget._minimum_detected_row_block_cover(demands, [0] * 40, meter)
    # One original adjacency and the legacy normalized planner's adjacency.
    assert build.call_count == 2
    fallback.assert_called_once()
    assert fallback.call_args.args[2] is None
    assert fallback.call_args.kwargs["components"] == components
    assert counts is not None and sum(counts) == 80 and meter.remaining == remaining
    assert all(counts[i] + counts[j] >= value for (i, j), value in demands.items())


def test_single_root_pendant_rejection_keeps_the_exact_legacy_allowance():
    from torch_bsf import _robust_bipartite_budget as budget

    width = 120
    demands = {(min(i, j), max(i, j)): 2 if i % 2 else 4 for i in range(width) for j in ((i + 1) % width,)}
    demands.update({(0, 3): 2, (1, width): 2, (1, width + 1): 2, (width, width + 1): 2})
    meter = budget._ProportionalCutWork(165_118)
    meter.reconstruction_fixed_work = 20
    with (
        patch.object(budget, "_eligible_pendant_pairs", wraps=budget._eligible_pendant_pairs) as inspect,
        patch.object(budget, "_prepare_guaranteed_pendant_cut", side_effect=AssertionError("sized a single-root residual")),
        patch.object(budget, "_plan_normalized_doubled_component", wraps=budget._plan_normalized_doubled_component) as plan,
    ):
        counts = budget._minimum_detected_row_block_cover(demands, [0] * (width + 2), meter)
    inspect.assert_called_once()
    plan.assert_called_once()
    assert plan.call_args.kwargs["neighbors"] is None
    assert not plan.call_args.kwargs["leafless"]
    assert counts is not None and sum(counts) == 242 and meter.remaining == 20
    assert all(counts[i] + counts[j] >= value for (i, j), value in demands.items())


def test_scaled_pendant_refusal_reuses_direct_edge_iteration():
    from torch_bsf import _robust_bipartite_budget as budget

    demands = {(i, 8 + j): 4 if i == j else 2 for i, j in product(range(8), repeat=2)}
    demands.update(dict.fromkeys(((0, 16), (0, 17), (16, 17), (8, 18), (8, 19), (18, 19)), 2))
    meter = budget._ProportionalCutWork(6_838)
    meter.reconstruction_fixed_work = 20
    with (
        patch.object(budget, "_adjacency", wraps=budget._adjacency) as build,
        patch.object(budget, "_doubled_fallback_components", wraps=budget._doubled_fallback_components) as fallback,
    ):
        counts = budget._minimum_detected_row_block_cover(demands, [0] * 20, meter)
    build.assert_called_once()
    assert build.call_args.args[0] is demands
    assert fallback.call_args.args[2].preview_work == 4 * len(demands) == 280
    assert fallback.call_args.args[2].leafless
    assert counts is not None and sum(counts) == 36 and meter.remaining == 20
    assert all(counts[i] + counts[j] >= value for (i, j), value in demands.items())


@pytest.mark.parametrize("reverse_edges", (False, True))
def test_pendant_rejection_reuses_the_rooted_cactus_plan(reverse_edges):
    from torch_bsf import _robust_bipartite_budget as budget

    copies = 20
    demands = {(3 * i + a, 3 * i + b): v for i in range(copies) for a, b, v in ((0, 1, 4), (0, 2, 2), (1, 2, 2))}
    demands.update({(3 * i, 3 * i + 3): 2 for i in range(copies - 1)})
    if reverse_edges:
        demands = dict(reversed(tuple(demands.items())))
    meter = budget._ProportionalCutWork(4_526)
    meter.reconstruction_fixed_work = 20
    with patch.object(budget, "_rooted_cactus_blocks", wraps=budget._rooted_cactus_blocks) as build:
        counts = budget._minimum_detected_row_block_cover(demands, [0] * (3 * copies), meter)
    build.assert_called_once()
    assert build.call_args.args[1] == 0
    assert counts == (2, 2, 0) * copies and meter.remaining == 20


@pytest.mark.parametrize(("scale", "limit", "minimum", "remaining"), ((1, 1_749, 40, 375), (2, 1_573, 80, 199)))
def test_funded_pendant_recovery_can_skip_an_unaffordable_cactus_probe(scale, limit, minimum, remaining):
    from torch_bsf import _robust_bipartite_budget as budget

    demands = {(i, j): 2 for i, j in product(range(2), range(2, 5))}
    for root in range(5):
        first = 5 + 2 * root
        demands.update({(root, first): 3, (root, first + 1): 3, (first, first + 1): 2})
    demands = {(15 * offset + i, 15 * offset + j): scale * value for offset in range(2) for (i, j), value in demands.items()}
    demands[0, 15] = 2 * scale
    meter = budget._ProportionalCutWork(limit)
    meter.reconstruction_fixed_work = 53
    with patch.object(budget, "_rooted_cactus_blocks", side_effect=AssertionError("unaffordable cactus probe")):
        counts = budget._minimum_detected_row_block_cover(demands, [0] * 30, meter)
    assert counts is not None and sum(counts) == minimum and meter.remaining == remaining
    assert all(counts[i] + counts[j] >= value for (i, j), value in demands.items())


def test_unfittable_original_labels_skip_the_pendant_preflight():
    from torch_bsf import _robust_bipartite_budget as budget

    demands = _weighted_pendant_path_ring(2, 30)
    demands[1, 2] += 1
    meter = budget._ProportionalCutWork(15_456)
    meter.reconstruction_fixed_work = 53
    with patch.object(budget, "_try_pendant_pair_row_demand_cover", side_effect=AssertionError("no shared preview credit")):
        counts = budget._minimum_detected_row_block_cover(demands, [0] * 24, meter)
    assert counts is not None and sum(counts) == 273 and meter.remaining == 53


def test_disconnected_pendant_fallback_settles_the_deferred_preview():
    from torch_bsf import _robust_bipartite_budget as budget

    demands = _nonbipartite_pendant_gadget_chain(2)
    del demands[0, 15]
    neighbors = budget._adjacency(tuple(demands))
    debit = 53
    meter = budget._ProportionalCutWork(1000)
    components, shared = budget._doubled_fallback_components(
        demands, meter, budget._PendantFallbackAdjacency(neighbors, debit)
    )
    assert len(components) == 2 and shared is None
    assert meter.remaining == 1000 - debit


def test_capped_pendant_sizing_preserves_the_original_fallback():
    from torch_bsf import _robust_bipartite_budget as budget

    demands = _weighted_pendant_path_ring(2)
    reconstruction = 53
    meter = budget._ProportionalCutWork(100_000)
    meter.reconstruction_fixed_work = reconstruction
    deferred: list[budget._PendantFallbackAdjacency] = []
    components: list[budget._DemandComponents] = []
    with patch.object(
        budget, "_pendant_positive_residuals", side_effect=AssertionError("built residual after exhausting sizing")
    ):
        assert (
            budget._try_pendant_pair_row_demand_cover(
                demands,
                [0] * 24,
                meter,
                fallback_work=0,
                deferred=deferred,
                assignment_allowance=0,
                component_cache=components,
                cactus_cache=[],
            )
            is None
        )
    assert len(deferred) == 1 and deferred[0].preview_work == 4 * len(demands)
    assert len(components) == 1 and meter.remaining == 100_000


def test_declined_pendant_matching_quote_does_not_debit_unbuilt_adjacency():
    from torch_bsf import _robust_bipartite_budget as budget

    demands = _nonbipartite_pendant_gadget_chain(1)
    del demands[2, 3]
    _, increments, edges, maximum, mixed = _pendant_fixture_residual(demands, 15)
    width = 5
    setup = 14 * width + 18 * len(edges) + (width + 2 * len(edges)) * width.bit_length()
    with patch.object(budget, "_left_vertices", side_effect=AssertionError("unaffordable coloring")):
        assert budget._pendant_residual_cover(demands, increments, edges, maximum, mixed, setup) == (None, len(edges), False)


@pytest.mark.parametrize(("ring", "faces", "expected"), ((False, 110, 13_392), (False, 114, 13_872), (True, 84, 10_280)))
def test_public_nonbipartite_pendant_rejection_leaves_work_for_the_doubled_cut(ring, faces, expected):
    from torch_bsf import _robust_bipartite_budget as budget

    if ring:
        copies, width = 10, 120
        demands = _weighted_pendant_path_ring(copies)
        demands.update({(4 * k, 4 * k + 2): 5 for k in range(copies)})
        # Both outer edges in each shifted path are a matching of weight 4.
        minimum = 20 * copies
    else:
        copies, width = 8, 120
        demands = _nonbipartite_pendant_gadget_chain(copies)
        # The shifted triangle needs three rows and its disjoint edge one.
        # The two raised root floors already satisfy each demand-4 bridge.
        minimum = 24 * copies
    domain = SimploidalSet()
    blocks = [[domain.add_vertex() for _ in range(faces)] for _ in range(width)]
    space = BezierSpace.on_set(domain, degree=1)
    weights = [dict.fromkeys(blocks[i] + blocks[j], 1) for i, j in demands]
    targets = [1 - Fraction(demand, 4 * faces) for demand in demands.values()]
    with patch.object(budget, "_pendant_positive_residuals", side_effect=AssertionError("built residual edges after veto")):
        counts = sampling.minimum_robust_skeleton_risk_counts(space, targets, weights, max_additional_rows=minimum)
    assert sum(counts.values()) == width * faces + minimum == expected
    assert all(
        sum(Fraction(1, 2 * faces * counts[space.cell_id(vertex)]) for vertex in chart) <= target
        for chart, target in zip(weights, targets, strict=True)
    )


def test_public_pendant_demands_use_the_computed_chart_weights_at_a_rounding_boundary():
    copies, faces = 8, 115
    demands = _nonbipartite_pendant_gadget_chain(copies)
    domain = SimploidalSet()
    blocks = [[domain.add_vertex() for _ in range(faces)] for _ in range(15 * copies)]
    space = BezierSpace.on_set(domain, degree=1)
    weights = [dict.fromkeys(blocks[i] + blocks[j], 1) for i, j in demands]
    targets = [1 - Fraction(demand, 4 * faces) for demand in demands.values()]
    coefficient = Fraction.from_float(1 / (2 * faces))
    for demand, target in zip(demands.values(), targets, strict=True):
        assert coefficient * (2 * faces - Fraction(demand + 1, 2)) <= target
        assert target < coefficient * (2 * faces - Fraction(demand, 2))

    # Each computed edge demand is one higher. The five private pairs and
    # raised root floors require 30 rows per gadget, plus one for its residual star.
    minimum = 31 * copies
    with pytest.raises(ValueError, match="No robust design meets its targets within max_additional_rows") as rejected:
        sampling.minimum_robust_skeleton_risk_counts(space, targets, weights, max_additional_rows=24 * copies)
    assert type(rejected.value) is ValueError
    counts = sampling.minimum_robust_skeleton_risk_counts(space, targets, weights, max_additional_rows=minimum)
    assert sum(counts.values()) == len(blocks) * faces + minimum
    assert all(
        sum(coefficient / counts[space.cell_id(vertex)] for vertex in chart) <= target
        for chart, target in zip(weights, targets, strict=True)
    )


@pytest.mark.parametrize(("copies", "swap_seed", "expected"), ((11, False, 1276), (12, False, 1392), (12, True, 1392)))
def test_public_pendant_residual_cut_solves_unequal_demands(copies, swap_seed, expected):
    from torch_bsf import _robust_bipartite_budget as budget

    faces = 8
    demands = _weighted_pendant_path_ring(copies)
    if swap_seed:
        indices = list(range(12 * copies))
        indices[0], indices[1] = indices[1], indices[0]
        demands = {(min(indices[i], indices[j]), max(indices[i], indices[j])): d for (i, j), d in demands.items()}
    domain = SimploidalSet()
    blocks = [[domain.add_vertex() for _ in range(faces)] for _ in range(12 * copies)]
    space = BezierSpace.on_set(domain, degree=1)
    weights = [dict.fromkeys(blocks[i] + blocks[j], 1) for i, j in demands]
    targets = [1 - Fraction(demand, 4 * faces) for demand in demands.values()]
    # Contraction spends 16 rows per copy. The two outer edges bound its
    # residual optimum by four, attained by (1, 1, 2, 0) including every weak link.
    minimum = 20 * copies
    with (
        patch.object(budget, "_doubled_cut_row_cover", side_effect=AssertionError("expected the direct residual cut")),
        patch.object(budget, "_pendant_bipartite_residual_cut", wraps=budget._pendant_bipartite_residual_cut) as direct,
    ):
        counts = sampling.minimum_robust_skeleton_risk_counts(space, targets, weights, max_additional_rows=minimum)
        direct.assert_called_once()
        if copies == 12 and not swap_seed:
            with pytest.raises(ValueError, match="No robust design meets its targets within max_additional_rows"):
                sampling.minimum_robust_skeleton_risk_counts(space, targets, weights, max_additional_rows=minimum - 1)
    assert sum(counts.values()) == 12 * copies * faces + minimum == expected
    assert all(
        sum(Fraction(1, 2 * faces * counts[space.cell_id(vertex)]) for vertex in chart) <= target
        for chart, target in zip(weights, targets, strict=True)
    )


def _nonbipartite_pendant_cycle_demands(width: int, scale: int, *, mixed: bool) -> dict[tuple[int, int], int]:
    demands = {(i, i + 1): 4 + 2 * scale for i in range(width - 1)}
    demands[0, width - 1] = 4 + 2 * scale
    demands[0, 2] = 6 if mixed else 4 + 2 * scale
    for root in range(width):
        first = width + 2 * root
        demands[root, first] = demands[root, first + 1] = 3
        demands[first, first + 1] = 2
    return demands


@pytest.mark.parametrize(("width", "scale", "mixed", "expected"), ((61, 2, True, 2562), (49, 3, False, 2107)))
def test_public_pendant_residual_cut_rescales_an_even_nonbipartite_core(width, scale, mixed, expected):
    from torch_bsf import _robust_bipartite_budget as budget

    faces = 12
    demands = _nonbipartite_pendant_cycle_demands(width, scale, mixed=mixed)
    domain = SimploidalSet()
    blocks = [[domain.add_vertex() for _ in range(faces)] for _ in range(3 * width)]
    space = BezierSpace.on_set(domain, degree=1)
    weights = [dict.fromkeys(blocks[i] + blocks[j], 1) for i, j in demands]
    targets = [1 - Fraction(demand, 4 * faces) for demand in demands.values()]
    # Each private pair and its root needs four rows after contraction.
    # The odd cycle inequalities give the remaining lower bound, attained
    # by giving every root the same additional count, including the chord.
    minimum = (4 + scale) * width
    with patch.object(budget, "_doubled_cut_row_cover", wraps=budget._doubled_cut_row_cover) as cut:
        with pytest.raises(ValueError, match="No robust design meets its targets within max_additional_rows"):
            sampling.minimum_robust_skeleton_risk_counts(space, targets, weights, max_additional_rows=minimum - 1)
        for limit in (minimum, minimum + 1):
            counts = sampling.minimum_robust_skeleton_risk_counts(space, targets, weights, max_additional_rows=limit)
            assert sum(counts.values()) == 3 * width * faces + minimum == expected
            assert all(
                sum(Fraction(1, 2 * faces * counts[space.cell_id(vertex)]) for vertex in chart) <= target
                for chart, target in zip(weights, targets, strict=True)
            )
    assert cut.call_count == 3
    assert all(len(call.args[0]) == width for call in cut.call_args_list)


@pytest.mark.parametrize("odd", (False, True))
def test_guaranteed_even_pendant_cut_preserves_the_fallback_on_refusal(odd):
    from torch_bsf import _robust_bipartite_budget as budget

    width = 29
    size = 3 * width
    demands = _nonbipartite_pendant_cycle_demands(width, 2, mixed=True)
    edges = len(demands)
    neighbors = budget._adjacency(demands)
    pairs = budget._eligible_pendant_pairs(neighbors, demands)
    assert pairs is not None
    shifts, private, _ = budget._pendant_pair_shifts(pairs)
    prep = 4 * size + 6 * edges
    fixed = 16 * size + 12 * edges
    fallback = 4 * size + 4 * edges
    reconstruction = 53
    scalar = budget._ProportionalCutWork(4 * edges)
    scalar(5 * len(pairs))
    parts: list[budget._PendantCutSizing] = []
    sizing = budget._size_pendant_residual_cut(neighbors, demands, shifts, private, scalar, parts)
    assert sizing is not None and not sizing.bipartite and sizing.scale == 2 and len(parts) == 1
    plan = budget._plan_even_pendant_cut(sizing, 1 << 20, fallback)
    assert plan is not None
    required = max(plan.setup, plan.setup + plan.upper - fallback)
    limit = prep + fixed + required + fallback + reconstruction

    class LegacyFallbackReached(Exception):
        pass

    def record_fallback(_size, reduced, spend, *, integer_variants, pendant_graph, components, cactus):
        assert reduced is demands and integer_variants and pendant_graph is not None
        assert pendant_graph.leafless and 0 < pendant_graph.preview_work <= 4 * edges
        assert cactus is not None and cactus.blocks is None
        assert components is not None and len(components) == 1
        assert spend.remaining == trial_limit - prep
        _, shared = budget._doubled_fallback_components(reduced, spend, pendant_graph, components=components)
        assert shared is pendant_graph.neighbors and spend.remaining == trial_limit - prep
        raise LegacyFallbackReached

    if odd:
        demands[0, 2] = 5
        trial_limit = limit
    else:
        trial_limit = limit - 1
    meter = budget._ProportionalCutWork(trial_limit)
    meter.reconstruction_fixed_work = reconstruction
    with (
        patch.object(budget, "_pendant_positive_residuals", side_effect=AssertionError("built an unfunded even cut")),
        patch.object(budget, "_try_global_doubled_cut_row_cover", side_effect=record_fallback),
        pytest.raises(LegacyFallbackReached),
    ):
        budget._minimum_detected_row_block_cover(demands, [0] * size, meter)

    if not odd:
        meter = budget._ProportionalCutWork(limit)
        meter.reconstruction_fixed_work = reconstruction
        with (
            patch.object(budget, "_matching_cover", side_effect=AssertionError("matched before the certified even cut")),
            patch.object(budget, "_run_even_pendant_cut", wraps=budget._run_even_pendant_cut) as even,
        ):
            counts = budget._minimum_detected_row_block_cover(demands, [0] * size, meter)
        even.assert_called_once()
        assert counts is not None and sum(counts) == 6 * width
        assert all(counts[i] + counts[j] >= demand for (i, j), demand in demands.items())
        assert meter.remaining >= reconstruction


@pytest.mark.parametrize(("width", "factor"), ((3, 3), (201, 2), (10_001, 2)))
def test_guaranteed_even_pendant_cut_refuses_invalid_or_oversized_quotes(width, factor):
    from torch_bsf import _robust_bipartite_budget as budget

    # One lower demand leaves all maxima unchanged and keeps the specified
    # common factor. The larger widths exceed search and arc caps respectively.
    thresholds = 8 * width * factor
    sizing = budget._PendantCutSizing(width, width, thresholds, thresholds - factor, 0, factor, False)
    assert budget._plan_even_pendant_cut(sizing, 1 << 30, 0) is None


def test_guaranteed_even_pendant_cut_declines_when_a_shift_splits_the_core():
    from torch_bsf import _robust_bipartite_budget as budget

    widths = 5
    size = 3 * widths
    first = _nonbipartite_pendant_cycle_demands(widths, 2, mixed=True)
    demands = first | {(i + size, j + size): demand for (i, j), demand in first.items()} | {(0, size): 4}
    neighbors = budget._adjacency(demands)
    pairs = budget._eligible_pendant_pairs(neighbors, demands)
    assert pairs is not None
    deferred: list[budget._PendantFallbackAdjacency] = []
    result = budget._prepare_guaranteed_pendant_cut(2 * size, neighbors, demands, pairs, 1 << 16, 0, deferred)
    assert result is None
    assert len(deferred) == 1 and 0 < deferred[0].preview_work <= 4 * len(demands)


def test_even_nonbipartite_pendant_cut_leaves_disconnected_residuals_to_existing_components():
    from torch_bsf import _robust_bipartite_budget as budget

    demands = {(0, 1): 4, (0, 2): 4, (0, 3): 4, (1, 2): 2, (2, 3): 2, (0, 4): 4, (0, 5): 4, (4, 5): 4}
    width = 276
    for first in range(6, width, 3):
        demands.update(dict.fromkeys(combinations(range(first, first + 3), 2), 2))
    meter = budget._ProportionalCutWork(1 << 20)
    with (
        patch.object(
            budget, "_run_even_pendant_cut", side_effect=AssertionError("expected legacy connected components")
        ) as probe,
        patch.object(budget, "_doubled_cut_row_cover", side_effect=AssertionError("expected independent structured routes")),
    ):
        counts = budget._minimum_detected_row_block_cover(demands, [0] * width, meter)
    probe.assert_not_called()
    assert counts == (3, 1, 1, 1, 2, 2, *((1,) * (width - 6)))
    assert meter.remaining == (1 << 20) - 6306


def _coprime_pendant_path_ring(copies, scale, unequal=False):
    demands = _weighted_pendant_path_ring(copies, scale)
    demands[2, 7] += 1
    if unequal:
        root = 12 * copies
        demands[0, root] = 4 + scale
        demands[2, root] = 5 + scale
        demands[root, root + 1] = demands[root, root + 2] = 3
        demands[root + 1, root + 2] = 2
    return demands


@pytest.mark.parametrize(
    ("copies", "scale", "unequal", "swap_seed", "expect_assignment", "expected"),
    (
        (19, 3, False, False, False, 4180),
        (20, 3, False, False, True, 4400),
        (20, 3, False, True, True, 4400),
        (20, 3, True, False, True, 4452),
        (20, 3, True, True, True, 4452),
        (14, 4, False, False, False, 3136),
        (15, 4, False, False, True, 3360),
    ),
)
def test_public_pendant_residual_uses_rectangular_assignment(copies, scale, unequal, swap_seed, expect_assignment, expected):
    from torch_bsf import _robust_bipartite_budget as budget

    faces = 16
    width = 12 * copies + 3 * unequal
    demands = _coprime_pendant_path_ring(copies, scale, unequal)
    if swap_seed:
        indices = list(range(width))
        indices[0], indices[1] = indices[1], indices[0]
        demands = {(min(indices[i], indices[j]), max(indices[i], indices[j])): d for (i, j), d in demands.items()}
    domain = SimploidalSet()
    blocks = [[domain.add_vertex() for _ in range(faces)] for _ in range(width)]
    space = BezierSpace.on_set(domain, degree=1)
    weights = [dict.fromkeys(blocks[i] + blocks[j], 1) for i, j in demands]
    targets = [1 - Fraction(demand, 4 * faces) for demand in demands.values()]
    # In each residual gadget the outer matching pays four times the scale.
    # The extra weak link is met by the left endpoint taking twice the scale.
    minimum = (16 + 4 * scale) * copies + 4 * unequal
    augment = budget._minimum_rectangular_assignment
    with (
        patch.object(budget, "_doubled_cut_row_cover", side_effect=AssertionError("expected a direct pendant certificate")),
        patch.object(budget, "_minimum_rectangular_assignment", wraps=augment) as assignment,
    ):
        counts = sampling.minimum_robust_skeleton_risk_counts(space, targets, weights, max_additional_rows=minimum)
        if expect_assignment:
            assignment.assert_called_once()
            assert assignment.call_args.args[:2] == (2 * copies, 2 * copies + unequal)
        else:
            assignment.assert_not_called()
        if copies == 20 and not swap_seed:
            with pytest.raises(ValueError, match="No robust design meets its targets within max_additional_rows"):
                sampling.minimum_robust_skeleton_risk_counts(space, targets, weights, max_additional_rows=minimum - 1)
    assert sum(counts.values()) == width * faces + minimum == expected
    assert all(
        sum(Fraction(1, 2 * faces * counts[space.cell_id(vertex)]) for vertex in chart) <= target
        for chart, target in zip(weights, targets, strict=True)
    )


def test_public_acyclic_pendant_refusal_keeps_funded_maximum_labels():
    from torch_bsf import _robust_bipartite_budget as budget

    width, faces = 96, 32
    demands = {(min(i, (i + 1) % width), max(i, (i + 1) % width)): 2 for i in range(1, width, 2)}
    demands.update({(i, i + 1): 8 + 2 * (i % 4 == 0) for i in range(0, width, 2)})
    demands[0, 2] = 1
    for root in range(width):
        first = width + 2 * root
        amount = 4 if root == 0 else 2
        demands.update({(root, first): amount, (root, first + 1): amount, (first, first + 1): amount})
    domain = SimploidalSet()
    blocks = [[domain.add_vertex() for _ in range(faces)] for _ in range(3 * width)]
    blocks[:width] = [blocks[i // 2 if i % 2 else width // 2 + i // 2] for i in range(width)]
    space = BezierSpace.on_set(domain, degree=1)
    weights = [dict.fromkeys(blocks[i] + blocks[j], 1) for i, j in demands]
    targets = [1 - Fraction(demand, 4 * faces) for demand in demands.values()]
    legacy = budget._minimum_detected_row_block_cover
    work_used: list[int] = []

    def record_cover(demands, floors, spend):
        available = spend.remaining
        counts = legacy(demands, floors, spend)
        work_used.append(available - spend.remaining)
        return counts

    with (
        patch.object(budget, "_minimum_detected_row_block_cover", side_effect=record_cover),
        patch.object(budget, "_plan_integral_cover_from_matching", wraps=budget._plan_integral_cover_from_matching) as match,
        patch.object(budget, "_minimum_rectangular_assignment", side_effect=AssertionError("unexpected assignment")),
        patch.object(budget, "_minimum_threshold_cut_from_arcs", side_effect=AssertionError("unexpected threshold cut")),
    ):
        counts = sampling.minimum_robust_skeleton_risk_counts(space, targets, weights, max_additional_rows=626)
        with pytest.raises(ValueError, match="No robust design meets its targets within max_additional_rows"):
            sampling.minimum_robust_skeleton_risk_counts(space, targets, weights, max_additional_rows=625)
    assert match.call_count == 2 and work_used == [4423, 4423]
    assert sum(counts.values()) == 9842
    assert all(
        sum(Fraction(1, 2 * faces * counts[space.cell_id(vertex)]) for vertex in chart) <= target
        for chart, target in zip(weights, targets, strict=True)
    )


def test_public_pendant_split_pricing_preserves_funded_rectangular_assignment():
    from torch_bsf import _robust_bipartite_budget as budget

    faces, core, pair_count = 16, 138, 125
    size = core + 2 * pair_count
    shifts = [2 * (i < pair_count) for i in range(core)]
    demands: dict[tuple[int, int], int] = {}
    for start, width, amount in ((0, 64, 11), (64, 66, 1), (130, 8, 1)):
        for i in range(width):
            a, b = start + i, start + (i + 1) % width
            demands[min(a, b), max(a, b)] = amount + shifts[a] + shifts[b] - (start == 0 and i == 0)
    demands.update({(0, 64): 4, (64, 130): 2, (64, 66): 4})
    for root in range(pair_count):
        first = core + 2 * root
        demands.update({(root, first): 3, (root, first + 1): 3, (first, first + 1): 2})
    domain = SimploidalSet()
    blocks = [[domain.add_vertex() for _ in range(faces)] for _ in range(size)]
    space = BezierSpace.on_set(domain, degree=1)
    weights = [dict.fromkeys(blocks[i] + blocks[j], 1) for i, j in demands]
    targets = [1 - Fraction(demand, 4 * faces) for demand in demands.values()]
    with patch.object(budget, "_minimum_rectangular_assignment", wraps=budget._minimum_rectangular_assignment) as assign:
        counts = sampling.minimum_robust_skeleton_risk_counts(space, targets, weights, max_additional_rows=889)
        with pytest.raises(ValueError, match="No robust design meets its targets within max_additional_rows"):
            sampling.minimum_robust_skeleton_risk_counts(space, targets, weights, max_additional_rows=888)
    assign.assert_called()
    assert all(call.args[:2] == (69, 69) for call in assign.call_args_list)
    assert sum(counts.values()) == 7097
    assert all(
        sum(Fraction(1, 2 * faces * counts[space.cell_id(vertex)]) for vertex in chart) <= target
        for chart, target in zip(weights, targets, strict=True)
    )


def test_guaranteed_rectangular_assignment_preserves_legacy_work_at_one_short():
    from torch_bsf import _robust_bipartite_budget as budget

    copies, scale = 20, 3
    size = 12 * copies + 3
    demands = _coprime_pendant_path_ring(copies, scale, unequal=True)
    edges = len(demands)
    neighbors = budget._adjacency(demands)
    pairs = budget._eligible_pendant_pairs(neighbors, demands)
    assert pairs is not None
    shifts, private, _ = budget._pendant_pair_shifts(pairs)
    prep = 4 * size + 6 * edges
    fixed = 16 * size + 12 * edges
    fallback = 4 * size + 4 * edges
    reconstruction = 53
    scalar = budget._ProportionalCutWork(4 * edges)
    scalar(5 * len(pairs))
    parts: list[budget._PendantCutSizing] = []
    sizing = budget._size_pendant_residual_cut(neighbors, demands, shifts, private, scalar, parts)
    assert sizing is not None and sizing.bipartite and sizing.scale == 1 and len(parts) == 1
    scalar(24)
    plan = budget._plan_pendant_assignment(sizing, parts, 1 << 20, fallback, scalar)
    assert plan is not None and (plan.rows, plan.columns) == (40, 41)

    pricing_work = 24 + len(parts)
    priced_refusal = budget._ProportionalCutWork(pricing_work)
    assert budget._plan_pendant_assignment(sizing, parts, 0, 0, priced_refusal) is None
    assert priced_refusal.remaining == 0
    unpriced_refusal = budget._ProportionalCutWork(pricing_work - 1)
    with (
        patch.object(budget, "_pendant_weighted_setup", side_effect=AssertionError("unfunded assignment was priced")),
        pytest.raises(budget._RobustSpecializationUnavailable),
    ):
        budget._plan_pendant_assignment(sizing, parts, 0, 0, unpriced_refusal)

    setup = budget._pendant_weighted_setup(sizing.vertices, sizing.edges)
    quoted = max(setup, setup + plan.work - fallback)
    assert budget._pendant_cut_slack(sizing, quoted, fallback) is None
    limit = prep + fixed + quoted + fallback + reconstruction

    class LegacyFallbackReached(Exception):
        pass

    def record_fallback(_size, reduced, spend, *, integer_variants, pendant_graph, components, cactus):
        assert reduced is demands and integer_variants and pendant_graph is not None
        assert pendant_graph.leafless and 0 < pendant_graph.preview_work <= 4 * edges
        assert cactus is not None and cactus.blocks is None
        assert components is not None and len(components) == 1
        assert spend.remaining == limit - 1 - prep
        _, shared = budget._doubled_fallback_components(reduced, spend, pendant_graph, components=components)
        assert shared is pendant_graph.neighbors and spend.remaining == limit - 1 - prep
        raise LegacyFallbackReached

    short = budget._ProportionalCutWork(limit - 1)
    short.reconstruction_fixed_work = reconstruction
    with (
        patch.object(budget, "_pendant_positive_residuals", side_effect=AssertionError("materialized an unfunded assignment")),
        patch.object(budget, "_try_global_doubled_cut_row_cover", side_effect=record_fallback),
        pytest.raises(LegacyFallbackReached),
    ):
        budget._minimum_detected_row_block_cover(demands, [0] * size, short)

    exact = budget._ProportionalCutWork(limit)
    exact.reconstruction_fixed_work = reconstruction
    with (
        patch.object(budget, "_matching_cover", side_effect=AssertionError("matched before the certified assignment")),
        patch.object(budget, "_pendant_bipartite_residual_cut", side_effect=AssertionError("repeated the declined cut")),
        patch.object(budget, "_minimum_rectangular_assignment", wraps=budget._minimum_rectangular_assignment) as assign,
    ):
        counts = budget._minimum_detected_row_block_cover(demands, [0] * size, exact)
    assign.assert_called_once()
    assert assign.call_args.args[:2] == (40, 41)
    assert counts is not None and sum(counts) == 564
    assert all(counts[i] + counts[j] >= demand for (i, j), demand in demands.items())
    assert exact.remaining == reconstruction


def test_rectangular_assignment_combines_the_smaller_shores_of_separate_components():
    from torch_bsf import _robust_bipartite_budget as budget

    demands = {(0, 1): 5, (0, 2): 3, (3, 5): 7, (4, 5): 2}
    neighbors = budget._adjacency(tuple(demands))
    scalar = budget._ProportionalCutWork(100)
    parts: list[budget._PendantCutSizing] = []
    sizing = budget._size_pendant_residual_cut(neighbors, demands, {}, set(), scalar, parts)
    assert sizing is not None and sizing.bipartite
    plan = budget._plan_pendant_assignment(sizing, parts, 10_000, 0, scalar)
    assert plan is not None and (plan.rows, plan.columns) == (2, 4)
    with patch.object(budget, "_pendant_rectangular_assignment", wraps=budget._pendant_rectangular_assignment) as assign:
        counts, used = budget._pendant_mixed_weight_cover(
            demands, [0] * 6, list(demands), 10_000, matching_slack=0, assignment=plan
        )
    assert assign.call_args.args[2] == {0, 5}
    assert counts is not None and sum(counts.values()) == 12
    assert all(counts[i] + counts[j] >= demand for (i, j), demand in demands.items())
    assert used == budget._pendant_weighted_setup(6, 4) + plan.work


def _split_pendant_path_rings(copies):
    width = 4 * copies
    first = list(range(width)) + list(range(2 * width, 4 * width))
    second = list(range(width, 2 * width)) + list(range(4 * width, 6 * width))
    demands = {(0, width): 4}
    for labels, scale in ((first, 2), (second, 3)):
        for (i, j), demand in _weighted_pendant_path_ring(copies, scale).items():
            demands[labels[i], labels[j]] = demand
    return demands


@pytest.mark.parametrize(
    ("copies", "swap_seed", "expect_split", "expected"),
    ((11, False, False, 4796), (12, False, True, 5232), (12, True, True, 5232), (18, False, True, 7848)),
)
def test_public_pendant_residual_cut_splits_after_applying_floors(copies, swap_seed, expect_split, expected):
    from torch_bsf import _robust_bipartite_budget as budget

    faces = 16
    demands = _split_pendant_path_rings(copies)
    if swap_seed:
        indices = list(range(24 * copies))
        indices[0], indices[1] = indices[1], indices[0]
        demands = {(min(indices[i], indices[j]), max(indices[i], indices[j])): d for (i, j), d in demands.items()}
    domain = SimploidalSet()
    blocks = [[domain.add_vertex() for _ in range(faces)] for _ in range(24 * copies)]
    space = BezierSpace.on_set(domain, degree=1)
    weights = [dict.fromkeys(blocks[i] + blocks[j], 1) for i, j in demands]
    targets = [1 - Fraction(demand, 4 * faces) for demand in demands.values()]
    # The demand-4 bridge is met by the two forced root increments.
    # Each separated copy costs 16 plus four times its residual scale.
    minimum = 52 * copies
    with (
        patch.object(budget, "_doubled_cut_row_cover", side_effect=AssertionError("expected direct residual cuts")),
        patch.object(budget, "_pendant_component_threshold_cut", wraps=budget._pendant_component_threshold_cut) as split,
        patch.object(budget, "_solve_pendant_threshold_cut", wraps=budget._solve_pendant_threshold_cut) as cut,
    ):
        counts = sampling.minimum_robust_skeleton_risk_counts(space, targets, weights, max_additional_rows=minimum)
        assert split.call_count == expect_split
        expected_maxima = [10 * copies, 10 * copies] if expect_split else [50 * copies]
        assert [sum(call.args[0]) for call in cut.call_args_list] == expected_maxima
        if copies == 12 and not swap_seed:
            with pytest.raises(ValueError, match="No robust design meets its targets within max_additional_rows"):
                sampling.minimum_robust_skeleton_risk_counts(space, targets, weights, max_additional_rows=minimum - 1)
    assert sum(counts.values()) == 24 * copies * faces + minimum == expected
    assert all(
        sum(Fraction(1, 2 * faces * counts[space.cell_id(vertex)]) for vertex in chart) <= target
        for chart, target in zip(weights, targets, strict=True)
    )


def test_guaranteed_pendant_split_certifies_all_work_before_materializing_the_residual():
    from torch_bsf import _robust_bipartite_budget as budget

    copies = 12
    size = 24 * copies
    demands = _split_pendant_path_rings(copies)
    edges = len(demands)
    neighbors = budget._adjacency(demands)
    pairs = budget._eligible_pendant_pairs(neighbors, demands)
    assert pairs is not None
    shifts, private, _ = budget._pendant_pair_shifts(pairs)
    setup = 4 * size + 6 * edges
    fixed = 16 * size + 12 * edges
    fallback = 4 * size + 4 * edges
    reconstruction = 53
    scalar = budget._ProportionalCutWork(4 * edges)
    scalar(5 * len(pairs))
    parts: list[budget._PendantCutSizing] = []
    sizing = budget._size_pendant_residual_cut(neighbors, demands, shifts, private, scalar, parts)
    assert sizing is not None and sizing.scale == 1
    assert [part.scale for part in parts] == [2, 3]
    scalar(24)
    plan = budget._plan_split_pendant_cut(sizing, parts, 1 << 20, fallback, scalar)
    assert plan is not None and plan.split_preparation is not None
    quoted = (1 << 20) - plan.slack
    assert budget._pendant_cut_slack(sizing, quoted, fallback) is None
    limit = setup + fixed + quoted + fallback + reconstruction

    class LegacyFallbackReached(Exception):
        pass

    def record_fallback(_width, reduced, spend, *, integer_variants, pendant_graph, components, cactus):
        assert integer_variants and reduced is demands and pendant_graph is not None
        assert pendant_graph.leafless and 0 < pendant_graph.preview_work <= 4 * edges
        assert spend.remaining == limit - 1 - setup
        assert components is not None and len(components) == 1
        assert cactus is not None and cactus.blocks is None
        restored, shared = budget._doubled_fallback_components(reduced, spend, pendant_graph, components=components)
        assert restored is components and shared is pendant_graph.neighbors
        assert spend.remaining == limit - 1 - setup
        raise LegacyFallbackReached

    short = budget._ProportionalCutWork(limit - 1)
    short.reconstruction_fixed_work = reconstruction
    with (
        patch.object(budget, "_pendant_positive_residuals", side_effect=AssertionError("materialized a refused split")),
        patch.object(budget, "_try_global_doubled_cut_row_cover", side_effect=record_fallback),
        pytest.raises(LegacyFallbackReached),
    ):
        budget._minimum_detected_row_block_cover(demands, [0] * size, short)

    exact = budget._ProportionalCutWork(limit)
    exact.reconstruction_fixed_work = reconstruction
    with (
        patch.object(budget, "_pendant_bipartite_residual_cut", side_effect=AssertionError("repeated the joint quote")),
        patch.object(budget, "_pendant_component_threshold_cut", wraps=budget._pendant_component_threshold_cut) as split,
    ):
        witness = budget._minimum_detected_row_block_cover(demands, [0] * size, exact)
    split.assert_called_once()
    assert witness is not None and sum(witness) == 52 * copies
    assert all(witness[i] + witness[j] >= demand for (i, j), demand in demands.items())
    assert exact.remaining >= reconstruction


def test_guaranteed_pendant_split_rejects_a_component_above_the_arc_cap():
    from torch_bsf import _robust_bipartite_budget as budget

    # A broad cycle with one demand lowered from 16 to 15 has unit GCD.
    # Every vertex still has incident maximum 16.
    width = 10_000
    small = budget._PendantCutSizing(2, 1, 2, 1, 1, 1)
    large = budget._PendantCutSizing(width, width, 16 * width, 16 * width - 1, 8 * width, 1)
    joint = budget._PendantCutSizing(width + 2, width + 1, 16 * width + 2, 16 * width, 8 * width + 1, 1)
    scalar = budget._ProportionalCutWork(48)
    assert budget._plan_split_pendant_cut(joint, (small, large), 1 << 24, 0, scalar) is None
    assert scalar.remaining == 0


@pytest.mark.parametrize("scale", (1, 3))
def test_pendant_residual_cut_reserves_prior_probes_and_reconstruction(scale):
    from torch_bsf import _robust_bipartite_budget as budget

    copies = 12
    demands = _weighted_pendant_path_ring(copies, scale)
    floors = [0] * (12 * copies)
    reconstruction, fallback = 53, 1_392
    fixed = 16 * len(floors) + 12 * len(demands)
    width, edges = 4 * copies, 5 * copies
    setup = budget._pendant_weighted_setup(width, edges)
    quote = 4 * width + 3 * edges + 4 * (10 * copies) + 2 * (9 * copies)
    quote += (29 * copies) * (1 + 2 * (5 * copies + 1))
    if scale > 1:
        quote += 6 * width + 5 * edges
    required = reconstruction + fixed + setup + quote
    for total in (required - 1, required):
        spend = budget._ProportionalCutWork(total)
        spend.reconstruction_fixed_work = reconstruction
        with (
            patch.object(budget, "_minimum_threshold_cut_from_arcs", wraps=budget._minimum_threshold_cut_from_arcs) as cut,
            patch.object(
                budget,
                "_pendant_rectangular_assignment",
                wraps=budget._pendant_rectangular_assignment,
            ) as assign,
        ):
            result = budget._try_pendant_pair_row_demand_cover(
                demands,
                floors,
                spend,
                fallback_work=fallback,
                deferred=[],
                assignment_allowance=0,
                component_cache=[],
                cactus_cache=[],
            )
        if total == required:
            cut.assert_called_once()
            assign.assert_not_called()
        else:
            cut.assert_not_called()
            assign.assert_called_once()
        assert result is not None and sum(result) == (16 + 4 * scale) * copies
        assert all(result[i] + result[j] >= demand for (i, j), demand in demands.items())
        assert reconstruction <= spend.remaining < total


@pytest.mark.parametrize("demand", (1000, 1 << 15))
def test_pendant_raw_residual_cut_refuses_excessive_search_or_arc_quote(demand):
    from torch_bsf import _robust_bipartite_budget as budget

    with patch.object(budget, "_minimum_threshold_cut_from_arcs", side_effect=AssertionError("unaffordable cut")):
        assert budget._pendant_threshold_cut([demand, demand], [(0, 1, demand)], {1}, 1 << 24) is None


@pytest.mark.parametrize(
    ("copies", "scale", "swap_seed", "expect_gcd", "expected"),
    (
        (19, 3, False, False, 4180),
        (20, 3, False, True, 4400),
        (20, 3, True, True, 4400),
        (14, 4, False, False, 3136),
        (15, 4, False, True, 3360),
    ),
)
def test_public_pendant_residual_cut_retries_with_common_gcd(copies, scale, swap_seed, expect_gcd, expected):
    from torch_bsf import _robust_bipartite_budget as budget

    faces = 16
    demands = _weighted_pendant_path_ring(copies, scale)
    if swap_seed:
        indices = list(range(12 * copies))
        indices[0], indices[1] = indices[1], indices[0]
        demands = {(min(indices[i], indices[j]), max(indices[i], indices[j])): d for (i, j), d in demands.items()}
    domain = SimploidalSet()
    blocks = [[domain.add_vertex() for _ in range(faces)] for _ in range(12 * copies)]
    space = BezierSpace.on_set(domain, degree=1)
    weights = [dict.fromkeys(blocks[i] + blocks[j], 1) for i, j in demands]
    targets = [1 - Fraction(demand, 4 * faces) for demand in demands.values()]
    minimum = (16 + 4 * scale) * copies
    raw_cut = budget._pendant_threshold_cut
    with (
        patch.object(budget, "_doubled_cut_row_cover", side_effect=AssertionError("expected a direct residual cut")),
        patch.object(budget, "_pendant_threshold_cut", wraps=raw_cut) as cut,
    ):
        counts = sampling.minimum_robust_skeleton_risk_counts(space, targets, weights, max_additional_rows=minimum)
        expected_maxima = [10 * copies * scale, 10 * copies] if expect_gcd else [10 * copies * scale]
        assert [sum(call.args[0]) for call in cut.call_args_list] == expected_maxima
        if copies == 20 and not swap_seed:
            with pytest.raises(ValueError, match="No robust design meets its targets within max_additional_rows"):
                sampling.minimum_robust_skeleton_risk_counts(space, targets, weights, max_additional_rows=minimum - 1)
    assert sum(counts.values()) == 12 * copies * faces + minimum == expected
    assert all(
        sum(Fraction(1, 2 * faces * counts[space.cell_id(vertex)]) for vertex in chart) <= target
        for chart, target in zip(weights, targets, strict=True)
    )


def test_pendant_residual_gcd_preserves_the_work_reserve_and_declines_coprime_demands():
    from torch_bsf import _robust_bipartite_budget as budget

    direct = budget._pendant_bipartite_residual_cut
    raw = budget._pendant_threshold_cut
    source = {1, 3}
    maxima = [6, 9, 9, 6]
    weighted = [(0, 1, 6), (1, 2, 9), (2, 3, 6)]
    normalization = 6 * 4 + 5 * 3
    setup = 4 * 4 + 3 * 3 + 4 * 10 + 2 * 7
    arcs = 27
    quote = normalization + setup + arcs * (1 + 2 * (5 + 1))
    sizing = len(maxima) + len(weighted) + len(source)
    for allowance, calls, refused_work in (
        (0, 0, 0),
        (normalization - 1, 1, sizing),
        (normalization, 1, sizing + len(weighted)),
        (quote - 1, 2, normalization + sizing - len(maxima)),
        (quote, 2, None),
    ):
        with patch.object(budget, "_pendant_threshold_cut", wraps=raw) as cut:
            counts, used = direct(maxima, weighted, source, allowance)
        assert cut.call_count == calls
        if allowance == quote:
            assert counts is not None
            assert sum(counts) == 12 and used <= allowance
            assert all(counts[i] + counts[j] >= demand for i, j, demand in weighted)
            reduced = raw([2, 3, 3, 2], [(0, 1, 2), (1, 2, 3), (2, 3, 2)], source, quote - normalization)
            assert reduced is not None and used == normalization + reduced[1]
        else:
            assert counts is None and used == refused_work

    with patch.object(budget, "_pendant_threshold_cut", wraps=raw) as cut:
        assert direct([6, 7, 7, 6], [(0, 1, 6), (1, 2, 7), (2, 3, 6)], source, quote) == (None, 11)
    cut.assert_called_once()


def test_guaranteed_pendant_cover_reconstructs_an_empty_residual():
    from torch_bsf import _robust_bipartite_budget as budget

    demands = dict.fromkeys(product(range(2), range(2, 8)), 4)
    for root in range(8):
        first = 8 + 2 * root
        demands.update({(root, first): 3, (root, first + 1): 3, (first, first + 1): 2})
    meter = budget._ProportionalCutWork(1_500)
    meter.reconstruction_fixed_work = 53
    with (
        patch.object(budget, "_try_global_doubled_cut_row_cover", side_effect=AssertionError("expected empty residual")),
        patch.object(budget, "_pendant_bipartite_residual_cut", side_effect=AssertionError("empty residual needed a cut")),
    ):
        counts = budget._minimum_detected_row_block_cover(demands, [0] * 24, meter)
    assert counts == (2,) * 8 + (1,) * 16
    assert meter.remaining >= meter.reconstruction_work


def test_refused_pendant_cut_preserves_tight_legacy_assignment():
    from torch_bsf import _robust_bipartite_budget as budget

    demands = {
        (0, 2): 15,
        (0, 3): 8,
        (0, 4): 14,
        (1, 2): 16,
        (1, 3): 8,
        (1, 4): 2,
        (0, 5): 3,
        (0, 6): 3,
        (5, 6): 2,
        (1, 7): 3,
        (1, 8): 3,
        (7, 8): 2,
    }
    meter = budget._ProportionalCutWork(1_105)
    meter.reconstruction_fixed_work = 53
    with patch.object(budget, "_pendant_positive_residuals", side_effect=AssertionError("built an unquoted residual")):
        counts = budget._minimum_detected_row_block_cover(demands, [0] * 9, meter)
    assert counts is not None and sum(counts) == 34 and meter.remaining == 53
    assert all(counts[i] + counts[j] >= demand for (i, j), demand in demands.items())


@pytest.mark.parametrize(("scale", "limit", "minimum"), ((1, 57_317, 240), (3, 57_905, 336)))
def test_pendant_cut_preserves_an_admitted_legacy_work_limit(scale, limit, minimum):
    from torch_bsf import _robust_bipartite_budget as budget

    copies = 12
    demands = _weighted_pendant_path_ring(copies, scale)
    floors = [0] * (12 * copies)
    meter = budget._ProportionalCutWork(limit)
    meter.reconstruction_fixed_work = 53
    with patch.object(budget, "_try_global_doubled_cut_row_cover", side_effect=AssertionError("expected pendant cut")):
        counts = budget._minimum_detected_row_block_cover(demands, floors, meter)
    assert counts is not None and sum(counts) == minimum
    assert meter.remaining == 34_733
    assert all(counts[i] + counts[j] >= demand for (i, j), demand in demands.items())


@pytest.mark.parametrize("scale", (1, 3))
def test_pendant_cut_can_use_fallback_reserve_only_after_full_admission(scale):
    from torch_bsf import _robust_bipartite_budget as budget

    maxima = [2 * scale, 3 * scale, 3 * scale, 2 * scale]
    weighted = [(0, 1, 2 * scale), (1, 2, 3 * scale), (2, 3, 2 * scale)]
    sources = {1, 3}
    normalization = 6 * len(maxima) + 5 * len(weighted) if scale > 1 else 0
    quote = normalization + 4 * 4 + 3 * 3 + 4 * 10 + 2 * 7 + 27 * (1 + 2 * (5 + 1))
    fallback = 17
    for available in (quote - fallback - 1, quote - fallback):
        solve = budget._minimum_threshold_cut_from_arcs
        with patch.object(budget, "_minimum_threshold_cut_from_arcs", wraps=solve) as cut:
            counts, work = budget._pendant_bipartite_residual_cut(maxima, weighted, sources, available, fallback_work=fallback)
        if available + fallback == quote:
            cut.assert_called_once()
            assert counts is not None and sum(counts) == 4 * scale
            assert work <= available + fallback
        else:
            cut.assert_not_called()
            assert counts is None and 0 < work <= available


@pytest.mark.parametrize(
    ("copies", "paths", "global_deletion"), ((89, 0, False), (90, 0, True), (45, 136, False), (46, 139, True))
)
def test_public_robust_sampling_rounds_tight_graph_after_one_global_deletion(copies, paths, global_deletion):
    from torch_bsf import _robust_bipartite_budget as budget

    width, faces = 6 * copies + 3 + 2 * paths, 8
    domain = SimploidalSet()
    blocks = [[domain.add_vertex() for _ in range(faces)] for _ in range(width)]
    space = BezierSpace.on_set(domain, degree=1)
    edges = _shared_root_chorded_cycles(copies, paths=paths)
    weights = [dict.fromkeys(blocks[i] + blocks[j], 1) for i, j in edges]
    coefficient = Fraction(1, 2 * faces)
    target = 1 - Fraction(3, 4 * faces)
    # Match each even residual path and each added pair of internal
    # vertices. Along with half the triangle inequalities, these edges
    # give a lower bound of 3 * width / 2. The smaller color sides plus
    # the shared root attain its ceiling after adding one row per block.
    minimum = (3 * width + 1) // 2
    with (
        patch.object(budget, "_doubled_cut_row_cover", wraps=budget._doubled_cut_row_cover) as cut,
        patch.object(budget, "_mixed_tight_block_cover", wraps=budget._mixed_tight_block_cover) as mixed,
        patch.object(budget, "_try_fractional_deletion_cover", wraps=budget._try_fractional_deletion_cover) as deletion,
        patch.object(budget, "_tight_block_bipartite_deletion", wraps=budget._tight_block_bipartite_deletion) as recognizer,
        patch.object(budget, "_minimum_bounded_evaluation_counts", side_effect=AssertionError("expected a certificate")),
        patch.object(budget, "_cover_with_fixed_root_search", side_effect=AssertionError("unexpected root forest")),
        patch.object(budget, "_weighted_doubled_component", side_effect=AssertionError("unexpected assignment")),
    ):
        counts = sampling.minimum_robust_skeleton_risk_counts(space, target, weights, max_additional_rows=minimum)
    cut.assert_called_once()
    assert deletion.call_count == global_deletion
    assert mixed.call_count == (not global_deletion)
    whole_graph_calls = [call.args for call in recognizer.call_args_list if len(call.args[0]) == width]
    if global_deletion and paths:
        ((neighbors, decoy),) = whole_graph_calls
        assert len(neighbors[decoy]) == paths + 2 > 3 * copies + 2
    else:
        assert whole_graph_calls == []
    assert sum(counts.values()) == faces * width + minimum
    assert all(sum(coefficient / counts[space.cell_id(v)] for v in chart) <= target for chart in weights)


def test_single_global_tight_deletion_reserves_work_and_declines_without_a_charge():
    from torch_bsf import _robust_bipartite_budget as budget
    from torch_bsf._robust_cover import _adjacency

    edges = _shared_root_chorded_cycles(2)
    neighbors = _adjacency(edges)
    charge = 8 * len(neighbors) + 6 * len(edges)
    reconstruction = 53
    for allowance in (charge - 1, charge):
        spend = budget._ProportionalCutWork(allowance + reconstruction)
        spend.reconstruction_fixed_work = reconstruction
        selected = budget._try_fractional_deletion_cover(neighbors, len(edges), allowance, spend)
        if allowance < charge:
            assert selected is None and spend.remaining == allowance + reconstruction
        else:
            assert selected is not None and len(selected) == 8
            assert all(i in selected or j in selected for i, j in edges)
            assert spend.remaining == reconstruction

    wheel = ((0, 1), (1, 2), (2, 3), (3, 4), (0, 4), *((i, 5) for i in range(5)))
    star = tuple((0, vertex) for vertex in range(1, 7))
    for rejected in (wheel, star):
        spend = budget._ProportionalCutWork(1000)
        assert budget._try_fractional_deletion_cover(_adjacency(rejected), len(rejected), 1000, spend) is None
        assert spend.remaining == 1000


def test_global_deletion_recognizer_reserves_the_second_coloring_after_a_decoy():
    from torch_bsf import _robust_bipartite_budget as budget
    from torch_bsf._robust_cover import _adjacency

    edges = _shared_root_chorded_cycles(2, paths=7)
    neighbors = _adjacency(edges)
    width = len(neighbors)
    first = 8 * width + 6 * len(edges)
    total = 2 * first + 32 * width + 16 * len(edges)
    reconstruction = 53
    for allowance, colorings in ((first - 1, 0), (total - 1, 3), (total, 2)):
        spend = budget._ProportionalCutWork(allowance + reconstruction)
        spend.reconstruction_fixed_work = reconstruction
        with (
            patch.object(budget, "_color_tight_deletion_cover", wraps=budget._color_tight_deletion_cover) as color,
            patch.object(budget, "_tight_block_bipartite_deletion", wraps=budget._tight_block_bipartite_deletion) as recognize,
        ):
            selected = budget._try_fractional_deletion_cover(neighbors, len(edges), allowance, spend)
        assert color.call_count == colorings
        assert recognize.call_count == (allowance == total)
        if allowance < total:
            assert selected is None and spend.remaining == allowance + reconstruction
        else:
            assert color.call_args.args[1] == (0,)
            assert selected is not None and len(selected) == (width + 1) // 2
            assert all(i in selected or j in selected for i, j in edges)
            assert spend.remaining == reconstruction


def _paired_root_chorded_cycles(copies: int, *, shared_vertex: bool = True) -> tuple[tuple[int, int], ...]:
    family = 6 * copies + 3
    left = _shared_root_chorded_cycles(copies)
    right = tuple((i + family, j + family) for i, j in left)
    bridge = ((0, 2 * family), (family, 2 * family)) if shared_vertex else ((0, family),)
    return (*left, *right, *bridge)


@pytest.mark.parametrize(("copies", "expected", "colorings"), ((44, 5083, 0), (45, 5197, 2), (46, None, 0)))
def test_public_robust_sampling_rounds_an_odd_tight_graph_after_two_deletions(copies, expected, colorings):
    from torch_bsf import _robust_bipartite_budget as budget
    from torch_bsf._robust_risk_budget import _BoundedRobustWorkLimit

    width, faces = 12 * copies + 7, 8
    domain = SimploidalSet()
    blocks = [[domain.add_vertex() for _ in range(faces)] for _ in range(width)]
    space = BezierSpace.on_set(domain, degree=1)
    edges = _paired_root_chorded_cycles(copies)
    weights = [dict.fromkeys(blocks[i] + blocks[j], 1) for i, j in edges]
    coefficient = Fraction(1, 2 * faces)
    target = 1 - Fraction(3, 4 * faces)
    minimum = (3 * width + 1) // 2
    rounding = budget._minimum_tight_edge_cover
    charges: list[int] = []

    def measured(size, tight, spend, **kwargs):
        before = spend.remaining
        counts = rounding(size, tight, spend, **kwargs)
        charges.append(before - spend.remaining)
        return counts

    with (
        patch.object(budget, "_doubled_cut_row_cover", wraps=budget._doubled_cut_row_cover) as cut,
        patch.object(budget, "_minimum_tight_edge_cover", side_effect=measured),
        patch.object(budget, "_color_tight_deletion_cover", wraps=budget._color_tight_deletion_cover) as color,
    ):
        if expected is None:
            with pytest.raises(_BoundedRobustWorkLimit):
                sampling.minimum_robust_skeleton_risk_counts(space, target, weights, max_additional_rows=minimum)
        else:
            counts = sampling.minimum_robust_skeleton_risk_counts(space, target, weights, max_additional_rows=minimum)
            assert sum(counts.values()) == faces * width + minimum == expected
            assert all(sum(coefficient / counts[space.cell_id(v)] for v in chart) <= target for chart in weights)
            assert charges == [17488 if colorings else 41390]
    cut.assert_called_once()
    assert color.call_count == colorings


def _three_root_chorded_cycles(petals: int, *, closing_cycle: int, chord: int) -> tuple[tuple[int, int], ...]:
    edges: list[tuple[int, int]] = []
    roots = []
    width = 0
    for index in range(3):
        copies = petals // 3 + (index < petals % 3)
        root = width
        roots.append(root)
        closing = root + 6 * copies + 1
        for vertex in range(root + 1, closing, 6):
            edges.extend(((root, vertex), (root, vertex + chord), (root, vertex + 5)))
            edges.extend((i, i + 1) for i in range(vertex, vertex + 5))
        closing_end = closing + closing_cycle - 2
        edges.extend(((root, closing), (root, closing_end)))
        edges.extend((i, i + 1) for i in range(closing, closing_end))
        width = closing_end + 1
    first, middle, last = roots
    edges.extend(((first, width), (middle, width), (middle, width + 1), (last, width + 1)))
    return tuple(edges)


def _overlapping_odd_cycles_with_three_deletion_vertices(petals: int) -> tuple[tuple[int, int], ...]:
    edges = [
        (0, 1),
        (0, 2),
        (1, 2),
        (0, 3),
        (3, 4),
        (4, 5),
        (1, 5),
        (1, 6),
        (2, 6),
        (2, 7),
        (7, 8),
        (8, 9),
        (9, 10),
        (2, 10),
    ]
    for i in range(petals):
        root = 1 + i % 2
        start = 11 + 6 * i
        edges.extend(((root, start), (root, start + 3), (root, start + 5), (0, start + 2), (0, start + 4)))
        edges.extend((v, v + 1) for v in range(start, start + 5))
    return tuple(sorted(edges))


@pytest.mark.parametrize(
    ("edges", "faces", "limit", "expected"),
    (
        (_overlapping_odd_cycles_with_three_deletion_vertices(87), 6, 1_045_576, 3998),
        (_overlapping_odd_cycles_with_three_deletion_vertices(87), 6, None, 3998),
        ((*_three_root_chorded_cycles(90, closing_cycle=3, chord=2), (182, 365), (364, 548)), 7, 1_045_576, 4684),
        ((*_three_root_chorded_cycles(90, closing_cycle=3, chord=2), (182, 365), (364, 548)), 7, None, 4684),
        ((*_three_root_chorded_cycles(90, closing_cycle=5, chord=3), (184, 367), (368, 556)), 7, 1_065_371, 4735),
        ((*_three_root_chorded_cycles(90, closing_cycle=5, chord=3), (184, 367), (368, 556)), 7, 1_069_000, 4735),
    ),
    ids=("overlap-lower", "overlap-default", "short-lower", "short-default", "long-lower", "long-upper"),
)
def test_public_robust_sampling_preserves_three_deletions_at_recognition_limits(monkeypatch, edges, faces, limit, expected):
    width = 1 + max(j for _, j in edges)
    domain = SimploidalSet()
    blocks = [[domain.add_vertex() for _ in range(faces)] for _ in range(width)]
    space = BezierSpace.on_set(domain, degree=1)
    weights = [dict.fromkeys(blocks[i] + blocks[j], 1) for i, j in edges]
    coefficient = Fraction(1, 2 * faces)
    target = 1 - Fraction(3, 4 * faces)
    minimum = (3 * width + 1) // 2
    if limit is not None:
        monkeypatch.setattr(sampling, "_BOUNDED_PROFILE_WORK_LIMIT", limit)
    counts = sampling.minimum_robust_skeleton_risk_counts(space, target, weights, max_additional_rows=minimum)
    assert sum(counts.values()) == faces * width + minimum == expected
    assert all(sum(coefficient / counts[space.cell_id(v)] for v in chart) <= target for chart in weights)


def test_three_global_tight_deletions_survive_negative_recognition_on_a_subdivided_wheel():
    from torch_bsf import _robust_bipartite_budget as budget

    wheel = [*((i, (i + 1) % 5) for i in range(5)), *((i, 5) for i in range(5))]
    edges = [(5, 6), (5, 7), (7, 8)]
    for index, (u, v) in enumerate(wheel):
        first = 21 + 2 * index
        edges.extend(((u, first), (first, first + 1), (first + 1, v)))
    for first in (*range(9, 21, 2), *range(41, 541, 2)):
        edges.extend(((7, first), (first, first + 1)))
    edges = sorted((min(i, j), max(i, j)) for i, j in edges)
    width, size = 541, len(edges)
    coloring_work = 8 * width + 6 * size
    threshold = 2 * coloring_work + 32 * width + 16 * size
    reconstruction = 53
    for allowance, charge, recognition in (
        (threshold - 1, 3 * coloring_work, False),
        (threshold, threshold, True),
        (threshold + coloring_work - 1, threshold, True),
        (threshold + coloring_work, threshold + coloring_work, True),
    ):
        spend = budget._ProportionalCutWork(allowance + reconstruction)
        spend.reconstruction_fixed_work = reconstruction
        with (
            patch.object(budget, "_tight_block_bipartite_deletion", wraps=budget._tight_block_bipartite_deletion) as recognize,
            patch.object(budget, "_minimum_bounded_evaluation_counts", side_effect=AssertionError("The third coloring fits")),
        ):
            counts = budget._minimum_tight_edge_cover(width, edges, spend, fractional_perfect=True)
        assert sum(len(visit.args[0]) == width for visit in recognize.call_args_list) == recognition
        assert sum(counts) == width + (width + 1) // 2 == 812
        assert all(counts[i] + counts[j] >= 3 for i, j in edges)
        assert spend.remaining == allowance + reconstruction - charge >= reconstruction


def test_two_global_tight_deletions_charge_only_attempted_passes():
    from torch_bsf import _robust_bipartite_budget as budget
    from torch_bsf._robust_cover import _adjacency

    edges = _paired_root_chorded_cycles(2)
    neighbors = _adjacency(edges)
    width = len(neighbors)
    first = 8 * width + 6 * len(edges)
    pair = 2 * first
    with_recognition = pair + 32 * width + 16 * len(edges)
    reconstruction = 53
    for allowance, colorings, recognition in ((pair - 1, 1, False), (pair, 2, False), (with_recognition, 2, True)):
        spend = budget._ProportionalCutWork(allowance + reconstruction)
        spend.reconstruction_fixed_work = reconstruction
        with (
            patch.object(budget, "_color_tight_deletion_cover", wraps=budget._color_tight_deletion_cover) as color,
            patch.object(budget, "_tight_block_bipartite_deletion", wraps=budget._tight_block_bipartite_deletion) as recognize,
        ):
            selected = budget._try_fractional_deletion_cover(neighbors, len(edges), allowance, spend)
        assert color.call_count == colorings
        assert recognize.call_count == recognition
        if allowance < pair:
            assert selected is None and spend.remaining == allowance + reconstruction
        else:
            assert set(color.call_args.args[1]) == {0, 15}
            assert selected is not None and len(selected) == (width + 1) // 2
            assert all(i in selected or j in selected for i, j in edges)
            assert spend.remaining == reconstruction


def test_global_tight_deletions_decline_even_order_and_multiple_odd_cycles_without_charging():
    from torch_bsf import _robust_bipartite_budget as budget
    from torch_bsf._robust_cover import _adjacency

    even = _paired_root_chorded_cycles(1, shared_vertex=False)
    triangles = tuple(edge for start in (0, 3, 6) for edge in combinations(range(start, start + 3), 2))
    odd = (*triangles, (0, 3), (3, 6))
    for edges, colorings in ((even, 1), (odd, 3)):
        spend = budget._ProportionalCutWork(1000)
        with patch.object(budget, "_color_tight_deletion_cover", wraps=budget._color_tight_deletion_cover) as color:
            assert budget._try_fractional_deletion_cover(_adjacency(edges), len(edges), 1000, spend) is None
        assert color.call_count == colorings
        assert spend.remaining == 1000


def test_generic_tight_cover_cannot_assume_a_fractional_perfect_matching():
    from torch_bsf import _robust_bipartite_budget as budget

    # Deleting vertex 1 permits a cover of size four by coloring. The
    # exact cover has three vertices and no size-four lower bound applies.
    edges = ((0, 2), (0, 5), (0, 6), (1, 2), (1, 3), (1, 4), (1, 5), (2, 3), (2, 4))
    spend = budget._ProportionalCutWork(200)
    with patch.object(budget, "_try_fractional_deletion_cover", side_effect=AssertionError("requires a dual witness")):
        counts = budget._minimum_tight_edge_cover(7, edges, spend)
    assert counts == (2, 2, 2, 1, 1, 1, 1)


def test_disconnected_degree_two_supports_keep_the_lazy_direct_route():
    from torch_bsf import _robust_bipartite_budget as budget

    edges = tuple(edge for start in range(0, 60, 3) for edge in combinations(range(start, start + 3), 2))
    spend = budget._ProportionalCutWork(1000)
    with patch.object(budget, "_try_disconnected_tight_cover", side_effect=AssertionError("expected direct cycles")):
        counts = budget._minimum_tight_edge_cover(60, edges, spend)
    assert sum(counts) - 60 == 40
    assert spend.remaining == 1000 - len(edges)


def test_disconnected_cliques_do_not_build_unused_component_plans():
    from torch_bsf import _robust_bipartite_budget as budget

    edges = tuple(edge for start in range(0, 60, 4) for edge in combinations(range(start, start + 4), 2))
    spend = budget._ProportionalCutWork(1000)
    with patch.object(budget, "_plan_tight_component", side_effect=AssertionError("expected direct cliques")):
        counts = budget._minimum_tight_edge_cover(60, edges, spend)
    assert counts == (2, 2, 1, 2) * 15
    assert spend.remaining == 1000 - len(edges)


def test_disconnected_cacti_are_decomposed_once():
    from torch_bsf import _robust_bipartite_budget as budget

    petals = (*combinations((0, 1, 2), 2), *combinations((0, 3, 4), 2))
    edges = tuple((u + start, v + start) for start in range(0, 50, 5) for u, v in petals)
    spend = budget._ProportionalCutWork(1000)
    with (
        patch.object(budget, "_try_disconnected_tight_cover", side_effect=AssertionError("expected direct cacti")),
        patch.object(budget, "_rooted_cactus_blocks", wraps=budget._rooted_cactus_blocks) as decomposition,
    ):
        counts = budget._minimum_tight_edge_cover(50, edges, spend)
    assert decomposition.call_count == 10
    assert sum(counts) - 50 == 30
    assert spend.remaining == 1000 - len(edges)


@pytest.mark.parametrize("supported", (False, True))
def test_disconnected_tight_rounding_preserves_the_legacy_prefix_checkpoint(supported):
    from torch_bsf import _robust_bipartite_budget as budget

    prefix = tuple(combinations((0, 1, 2), 2))
    mixed = tuple((i + 3, j + 3) for i, j in _triangle_and_bipartite_rounding_edges())
    wheel = (*((i, i + 1) for i in range(15, 19)), (15, 19), *((i, 20) for i in range(15, 20)))
    edges = (*prefix, *mixed) if supported else (*prefix, *mixed, *wheel)
    round_suffix = budget._try_disconnected_tight_cover

    def check_suffix(components, spend):
        assert len(components) == (1 if supported else 2)
        assert all(i >= 3 and j >= 3 for component in components for i, j in component)
        assert spend.remaining == 100_000 - len(prefix)
        chosen = round_suffix(components, spend)
        if not supported:
            assert chosen is None
            assert spend.remaining == 100_000 - len(prefix)
        return chosen

    def outcome():
        spend = budget._ProportionalCutWork(100_000)
        spend.reconstruction_fixed_work = 53
        return budget._minimum_tight_edge_cover(21, edges, spend), spend.remaining

    with patch.object(budget, "_try_disconnected_tight_cover", side_effect=check_suffix) as planning:
        counts, left = outcome()
    planning.assert_called_once()
    if supported:
        assert counts[:3] == (2, 1, 2)
        assert sum(counts) - 21 == 9
        assert left >= 53
    else:
        with patch.object(budget, "_try_disconnected_tight_cover", return_value=None):
            assert outcome() == (counts, left)


@pytest.mark.parametrize("separate", (False, True))
def test_disconnected_tight_cover_reserves_all_components_before_spending(separate):
    from torch_bsf import _robust_bipartite_budget as budget
    from torch_bsf._robust_cover import _edge_components
    from torch_bsf._robust_risk_budget import _RobustSpecializationUnavailable

    mixed = _triangle_and_bipartite_rounding_edges()
    triangle = tuple(combinations((12, 13, 14), 2))
    bipartite = tuple(product((15, 16), (17, 18, 19)))
    cactus = (*combinations((20, 21, 22), 2), *combinations((20, 23, 24), 2))
    supported = (*mixed, *triangle, *bipartite, *cactus)
    wheel = (*((i, i + 1) for i in range(15, 19)), (15, 19), *((i, 20) for i in range(15, 20)))
    unsupported = (*mixed, *triangle, *wheel)
    components = tuple(_edge_components(supported, order_edges=False))
    plans = [budget._plan_tight_component(component, 100_000, separate=separate) for component in components]
    assert all(plan is not None for plan in plans)
    upper = sum(plan.work for plan in plans if plan is not None)
    reconstruction = 53

    def meter(allowance):
        spend = budget._ProportionalCutWork(allowance + reconstruction)
        spend.reconstruction_fixed_work = reconstruction
        spend.round_separately = separate
        return spend

    cover = budget._try_disconnected_tight_cover(components, spend := meter(upper))
    assert cover is not None
    assert len(cover) == 7 + 2 + 2 + 3
    assert all(i in cover or j in cover for i, j in supported)
    assert spend.remaining >= reconstruction

    def outcome(edges, allowance):
        spend = meter(allowance)
        result: object
        try:
            result = budget._minimum_tight_edge_cover(25, edges, spend)
        except _RobustSpecializationUnavailable as error:
            result = (type(error), str(error))
        return result, spend.remaining

    for edges, allowance in ((supported, upper - 1), (unsupported, 10_000), ((*triangle, *bipartite), 10_000)):
        spend = meter(allowance)
        components = tuple(_edge_components(edges, order_edges=False))
        assert budget._try_disconnected_tight_cover(components, spend) is None
        assert spend.remaining == allowance + reconstruction
        with patch.object(budget, "_try_disconnected_tight_cover", return_value=None):
            incumbent = outcome(edges, allowance)
        assert outcome(edges, allowance) == incumbent


@pytest.mark.parametrize("public", (False, True))
def test_proportional_sampling_rounds_disconnected_mixed_tight_components(public):
    from torch_bsf import _robust_bipartite_budget as budget

    copies, width, faces = 24, 12, 8
    tile = (
        *combinations((0, 1, 2), 2),
        *((i + 3, j + 3) for i, j in _chorded_six_cycle()),
        *combinations((9, 10, 11), 2),
        (0, 3),
        (6, 9),
    )
    middle, anchor = copies // 2 * width, copies * width
    edges = [(i + start, j + start) for start in range(0, anchor, width) for i, j in tile]
    edges.extend((i - 1, i) for i in range(width, anchor, width) if i != middle)
    domain = SimploidalSet()
    blocks = [[domain.add_vertex() for _ in range(faces)] for _ in range(anchor + 1)]
    space = BezierSpace.on_set(domain, degree=1)
    coefficient = Fraction(1, 2 * faces)
    weights = [dict.fromkeys(blocks[i] + blocks[j], 1) for i, j in edges]
    targets = [coefficient * (2 * faces - Fraction(3, 2))] * len(weights)
    # The anchor needs another eight rows. Both linking charts are
    # satisfied at the resulting floors, leaving two tight components.
    weights.append(dict.fromkeys(blocks[anchor], 1))
    weights.extend(dict.fromkeys(blocks[i] + blocks[anchor], 1) for i in (0, middle))
    targets.extend((Fraction(1, 2), Fraction(3, 4), Fraction(3, 4)))
    minimum = 19 * copies + faces
    expected = faces * (anchor + 1) + minimum
    with (
        patch.object(budget, "_try_disconnected_tight_cover", wraps=budget._try_disconnected_tight_cover) as rounding,
        patch.object(budget, "_doubled_cut_row_cover", wraps=budget._doubled_cut_row_cover) as cut,
        patch.object(budget, "_minimum_bounded_evaluation_counts", side_effect=AssertionError("expected component plans")),
        patch.object(budget, "_cover_with_fixed_root_search", side_effect=AssertionError("unexpected root forest")),
        patch.object(budget, "_weighted_doubled_component", side_effect=AssertionError("unexpected assignment")),
    ):
        if public:
            counts = sampling.minimum_robust_skeleton_risk_counts(space, targets, weights, max_additional_rows=minimum)
            assert sum(counts.values()) == expected == 2776
            for chart, target in zip(weights, targets, strict=True):
                assert sum(Fraction(1, len(chart) * counts[space.cell_id(v)]) for v in chart) <= target
        else:
            indices = {vertex: i for i, vertex in enumerate(vertex for block in blocks for vertex in block)}
            binding = [
                tuple((indices[vertex], Fraction(1, len(chart)) / target) for vertex in chart)
                for chart, target in zip(weights, targets, strict=True)
            ]
            contiguous = sampling._minimum_proportional_bipartite_counts(binding, [1] * len(indices), Fraction(1), expected)
            assert contiguous is not None and sum(contiguous) == expected == 2776
            for profile in binding:
                assert sum(coefficient / contiguous[i] for i, coefficient in profile) <= 1
    rounding.assert_called_once()
    assert len(rounding.call_args.args[0]) == 2
    assert cut.call_count == 2


def test_public_robust_sampling_rounds_complete_components_within_the_cover_budget():
    from torch_bsf import _robust_bipartite_budget as budget

    cliques, width, faces = 10, 10, 7
    domain = SimploidalSet()
    blocks = [[domain.add_vertex() for _ in range(faces)] for _ in range(cliques * width)]
    space = BezierSpace.on_set(domain, degree=1)
    demands = {}
    for i in range(cliques):
        demands.update(dict.fromkeys(combinations(range(i * width, (i + 1) * width), 2), 3))
        first, second = i * width, ((i + 1) % cliques) * width
        demands[min(first, second), max(first, second)] = 2
    weights = [dict.fromkeys(blocks[i] + blocks[j], 1) for i, j in demands]
    targets = [1 - Fraction(demand, 4 * faces) for demand in demands.values()]
    # At most one block per clique can increase by fewer than two rows.
    # If it gets zero, the others need three. Increases of one or two meet the bridge demands.
    minimum = cliques * (2 * width - 1)
    with patch.object(budget, "_minimum_bounded_evaluation_counts", side_effect=AssertionError("expected complete covers")):
        counts = sampling.minimum_robust_skeleton_risk_counts(space, targets, weights, max_additional_rows=minimum)
    assert sum(counts.values()) == faces * len(blocks) + minimum == 890
    for chart, target in zip(weights, targets, strict=True):
        assert sum(Fraction(1, len(chart) * counts[space.cell_id(vertex)]) for vertex in chart) <= target


def test_public_robust_sampling_uses_an_affordable_cactus_before_a_shared_scale_cut():
    triangles = 300
    width = 2 * triangles + 1
    domain = SimploidalSet()
    blocks = [[domain.add_vertex() for _ in range(4)] for _ in range(width)]
    space = BezierSpace.on_set(domain, degree=1)
    supports = [edge for a in range(1, width, 2) for edge in ((0, a), (a, a + 1), (0, a + 1))]
    target = Fraction(15, 16)
    weights = [{vertex: 1 / 8 for i in support for vertex in blocks[i]} for support in supports]
    # Each petal requires a row, and using the hub costs one more row.
    minimum = triangles + 1
    counts = sampling.minimum_robust_skeleton_risk_counts(space, target, weights, max_additional_rows=minimum)
    assert sum(counts.values()) == 4 * width + minimum
    for chart in weights:
        assert sum(Fraction(1, 8 * counts[space.cell_id(vertex)]) for vertex in chart) <= target


def test_public_robust_sampling_plans_a_shared_scale_fan_and_tree():
    from torch_bsf import _robust_bipartite_budget as budget

    width = 550
    domain = SimploidalSet()
    blocks = [[domain.add_vertex() for _ in range(4)] for _ in range(width)]
    blocks.extend([domain.add_vertex() for _ in range(32)] for _ in range(2))
    blocks.append([domain.add_vertex() for _ in range(4)])
    space = BezierSpace.on_set(domain, degree=1)
    supports: list[tuple[int, ...]] = [(0, i) for i in range(1, width)]
    supports.extend((i, i + 1) for i in range(1, width - 1))
    targets = [Fraction(7, 8)] * len(supports)
    extra, singleton = width + 1, width + 2
    supports.extend(((width, extra), (0, singleton), (width, singleton), (singleton,)))
    targets.extend((Fraction(110, 128), Fraction(3, 4), Fraction(3, 4), Fraction(1, 2)))
    weights = [{vertex: 1 / (len(support) * len(blocks[i])) for i in support for vertex in blocks[i]} for support in supports]
    # Match the fan's first spoke and alternating path edges, then add the pair and singleton.
    minimum = width + 18 + 4
    with patch.object(budget, "_doubled_cut_row_cover", side_effect=AssertionError("unexpected threshold cut")):
        counts = sampling.minimum_robust_skeleton_risk_counts(space, targets, weights, max_additional_rows=minimum)
    assert sum(counts.values()) == sum(map(len, blocks)) + minimum
    for chart, target in zip(weights, targets, strict=True):
        assert sum(Fraction.from_float(weight) / counts[space.cell_id(vertex)] for vertex, weight in chart.items()) <= target


def test_public_robust_sampling_plans_shared_scale_leaf_peeling():
    from torch_bsf import _robust_bipartite_budget as budget

    width = 600
    domain = SimploidalSet()
    blocks = [[domain.add_vertex() for _ in range(4)] for _ in range(width)]
    space = BezierSpace.on_set(domain, degree=1)
    supports = [*combinations(range(4), 2), *((i, i + 1) for i in range(3, width - 1))]
    weights = [{vertex: 1 / 8 for i in support for vertex in blocks[i]} for support in supports]
    target = Fraction(15, 16)
    # The clique needs three rows and the path outside it needs one per matched edge.
    minimum = 3 + (width - 4) // 2
    with patch.object(budget, "_doubled_cut_row_cover", side_effect=AssertionError("unexpected threshold cut")):
        counts = sampling.minimum_robust_skeleton_risk_counts(space, target, weights, max_additional_rows=minimum)
    assert sum(counts.values()) == 4 * width + minimum
    for chart in weights:
        assert sum(Fraction(1, 8 * counts[space.cell_id(vertex)]) for vertex in chart) <= target


def test_leaf_core_plans_bound_actual_work_and_match_full_assignments():
    from torch_bsf import _robust_bipartite_budget as budget
    from torch_bsf._robust_cover import _adjacency, _edge_components

    rng = Random(8122)
    for _ in range(32):
        size = rng.randrange(14, 24)
        edges = list(combinations(range(4), 2))
        edges.extend((rng.randrange(i), i) for i in range(4, size))
        demands = {edge: rng.randrange(1, 17) for edge in edges}

        plan = budget._plan_doubled_leaf_core_cover(edges, _adjacency(edges), demands, 1 << 20)
        assert plan is not None
        used: list[int] = []
        remaining, _ = budget._peel_chart_row_demand_leaves(edges, demands, _adjacency(edges), used.append)
        residual_work = sum(
            budget._doubled_assignment_work(len(_adjacency(core))) for core in _edge_components(tuple(remaining))
        )
        assert sum(used) + residual_work <= plan.work

        actual = plan.solve()
        assert plan.rounding_vertices is not None
        assert sum(value % 2 for value in actual.values()) <= plan.rounding_vertices
        expected = budget._weighted_doubled_component(list(range(size)), demands, max(demands.values()))
        assert sum(actual.values()) == sum(expected)
        assert all(actual.get(i, 0) + actual.get(j, 0) >= 2 * value for (i, j), value in demands.items())


def _mixed_ring_and_fan_edges(ring: int, fan: int) -> list[tuple[int, int]]:
    edges = [(i, (i + step) % ring) for step in (1, 2) for i in range(ring)]
    edges.extend((ring, ring + i) for i in range(1, fan))
    edges.extend((ring + i, ring + i + 1) for i in range(1, fan - 1))
    return edges


@pytest.mark.parametrize(("width", "components"), [(275, 1), (15, 220)])
def test_proportional_sampling_retains_integral_root_forest_fallbacks(width, components):
    from torch_bsf import _robust_bipartite_budget as budget

    faces = 4
    local = {(0, i): 2 for i in range(1, width)} | {(i, i + 1): 2 for i in range(1, width - 1)}
    local[1, 2] = 3
    # Disjoint rim pairs cost width rows per fan. A zero-row hub
    # would force at least two rows on every rim vertex.
    minimum = (width + 1) * components
    with (
        patch.object(budget, "_doubled_cut_row_cover", wraps=budget._doubled_cut_row_cover) as cut,
        patch.object(budget, "_cover_with_fixed_root_search", wraps=budget._cover_with_fixed_root_search) as forest,
    ):
        if components == 1:
            domain = SimploidalSet()
            blocks = [[domain.add_vertex() for _ in range(faces)] for _ in range(width)]
            space = BezierSpace.on_set(domain, degree=1)
            weights = [dict.fromkeys(blocks[i] + blocks[j], 1) for i, j in local]
            targets = [1 - Fraction(demand, 4 * faces) for demand in local.values()]
            counts = sampling.minimum_robust_skeleton_risk_counts(space, targets, weights, max_additional_rows=minimum)
            assert sum(counts.values()) == 1376
            for chart, target in zip(weights, targets, strict=True):
                assert sum(Fraction(1, 2 * faces * counts[space.cell_id(vertex)]) for vertex in chart) <= target
        else:
            profiles = [
                tuple(
                    (faces * (start + vertex) + offset, Fraction(2, 4 * faces - demand))
                    for vertex in edge
                    for offset in range(faces)
                )
                for start in range(0, width * components, width)
                for edge, demand in local.items()
            ]
            floors = [1] * (width * components * faces)
            split_counts = sampling._minimum_proportional_bipartite_counts(
                profiles, floors, Fraction(1), len(floors) + minimum
            )
            assert split_counts is not None
            assert sum(split_counts) == 16720
            for profile in profiles:
                assert sum(coefficient / split_counts[face] for face, coefficient in profile) <= 1
    cut.assert_not_called()
    assert forest.call_count == components
    assert all(call.kwargs.get("step") == 2 for call in forest.call_args_list)


def test_integral_root_forest_variant_preserves_the_doubled_relaxation():
    from torch_bsf import _robust_bipartite_budget as budget
    from torch_bsf._robust_cover import _adjacency

    demands = dict.fromkeys(combinations(range(3), 2), 1)
    plan = budget._plan_doubled_root_forest_cover(_adjacency(tuple(demands)), len(demands), demands, 1000)
    assert plan is not None
    assert plan.solve() == dict.fromkeys(range(3), 1)
    integer = plan.integer_variant()
    assert integer is not None
    counts = integer.solve()
    assert sum(counts.values()) == 4
    assert all(value % 2 == 0 for value in counts.values())
    assert all(counts[i] + counts[j] >= 2 * demand for (i, j), demand in demands.items())


def test_cover_without_pair_demands_keeps_the_floors():
    from torch_bsf import _robust_bipartite_budget as budget
    from torch_bsf._robust_cut_budget import _ProportionalCutWork

    floors = (2, 1, 7)
    spend = _ProportionalCutWork(4 * len(floors))
    assert budget._minimum_detected_row_block_cover({}, floors, spend) == floors
    assert spend.remaining == 0


def test_doubled_leaf_core_and_cycle_plans_respect_exact_work_caps():
    from torch_bsf import _robust_bipartite_budget as budget
    from torch_bsf._robust_cover import _adjacency

    cycle = {(0, 1): 1, (0, 2): 2, (1, 2): 3}
    cycle_edges = tuple(cycle)
    cycle_neighbors = _adjacency(cycle_edges)
    cycle_plan = budget._plan_doubled_structured_core_cover(cycle_edges, cycle_neighbors, cycle, None)
    assert cycle_plan is not None
    assert budget._plan_doubled_structured_core_cover(cycle_edges, cycle_neighbors, cycle, cycle_plan.work - 1) is None

    with_tail = cycle | {(i, i + 1): 2 for i in range(2, 29)}
    edges = tuple(with_tail)
    neighbors = _adjacency(edges)
    plan = budget._plan_doubled_leaf_core_cover(edges, neighbors, with_tail, 100_000)
    assert plan is not None
    # The first cap excludes even peeling. The second excludes combining
    # the bounded remainder with the full peel.
    for cap in (0, plan.work - 1):
        assert budget._plan_doubled_leaf_core_cover(edges, neighbors, with_tail, cap) is None
    assert budget._plan_doubled_leaf_core_cover(edges, neighbors, with_tail, plan.work) is not None


def test_public_robust_sampling_combines_a_cut_with_a_root_forest():
    from torch_bsf import _robust_bipartite_budget as budget

    ring, fan = 110, 540
    unary = ring + fan
    domain = SimploidalSet()
    blocks = [[domain.add_vertex() for _ in range(8)] for _ in range(unary + 1)]
    space = BezierSpace.on_set(domain, degree=1)
    supports: list[tuple[int, ...]] = list(_mixed_ring_and_fan_edges(ring, fan))
    targets = [Fraction(7, 8)] * len(supports)
    supports.extend(((0, unary), (ring, unary), (unary,)))
    targets.extend((Fraction(3, 4), Fraction(3, 4), Fraction(1, 2)))
    weights = [{vertex: 1 / (8 * len(support)) for i in support for vertex in blocks[i]} for support in supports]
    # Each matched ring/fan edge needs four rows, and the unary block needs eight.
    minimum = 2 * (ring + fan) + 8
    with (
        patch.object(budget, "_doubled_cut_row_cover", wraps=budget._doubled_cut_row_cover) as cut,
        patch.object(budget, "_cover_with_fixed_root_search", wraps=budget._cover_with_fixed_root_search) as forest,
    ):
        counts = sampling.minimum_robust_skeleton_risk_counts(space, targets, weights, max_additional_rows=minimum)
    cut.assert_called_once()
    assert len(cut.call_args.args[0]) == ring
    forest.assert_called_once()
    assert len(forest.call_args.args[0]) == fan
    assert sum(counts.values()) == 8 * len(blocks) + minimum == 6516
    for chart, target in zip(weights, targets, strict=True):
        assert sum(Fraction.from_float(weight) / counts[space.cell_id(vertex)] for vertex, weight in chart.items()) <= target


@pytest.mark.parametrize(
    ("width", "other", "pair_demand", "expected"),
    [(80, 110, 0, 6534), (80, 200, 0, 9504), (60, 410, 17, 15_805)],
)
def test_public_robust_sampling_keeps_an_affordable_assignment_in_a_mixed_cut_plan(width, other, pair_demand, expected):
    from torch_bsf import _robust_bipartite_budget as budget

    faces = 32
    pair = width + other
    unary = pair + 2 * bool(pair_demand)
    domain = SimploidalSet()
    blocks = [[domain.add_vertex() for _ in range(faces)] for _ in range(unary + 1)]
    space = BezierSpace.on_set(domain, degree=1)
    charts = [
        (start + i, start + (i + step) % size, 8 - step if start == 0 else 2)
        for start, size in ((0, width), (width, other))
        for step in (1, 2)
        for i in range(size)
    ]
    attached = [0, width]
    if pair_demand:
        charts.append((pair, pair + 1, pair_demand))
        attached.append(pair)
    supports: list[tuple[int, ...]] = [(i, j) for i, j, _ in charts]
    supports.extend((i, unary) for i in attached)
    supports.append((unary,))
    targets = [1 - Fraction(demand, 4 * faces) for _, _, demand in charts]
    targets.extend([Fraction(3, 4)] * len(attached) + [Fraction(1, 2)])
    weights = [{vertex: 1 / (faces * len(support)) for i in support for vertex in blocks[i]} for support in supports]
    # First-neighbor matchings certify both rings. The extra pair and unary
    # chart have independent lower bounds.
    minimum = 7 * (width // 2) + other + pair_demand + faces
    calls = []
    solve_assignment, solve_cut = budget._weighted_doubled_component, budget._doubled_cut_row_cover

    def record_assignment(vertices, *args):
        calls.append(("assignment", len(vertices)))
        return solve_assignment(vertices, *args)

    def record_cut(maxima, *args):
        calls.append(("cut", len(maxima)))
        return solve_cut(maxima, *args)

    with (
        patch.object(budget, "_weighted_doubled_component", side_effect=record_assignment),
        patch.object(budget, "_doubled_cut_row_cover", side_effect=record_cut),
    ):
        counts = sampling.minimum_robust_skeleton_risk_counts(space, targets, weights, max_additional_rows=minimum)
    routes = [("assignment", width), ("cut", other)]
    if other != 110:
        routes.reverse()
    assert calls == routes
    assert sum(counts.values()) == faces * len(blocks) + minimum == expected
    for chart, target in zip(weights, targets, strict=True):
        assert sum(Fraction.from_float(weight) / counts[space.cell_id(vertex)] for vertex, weight in chart.items()) <= target


def test_mixed_cut_plan_uses_less_work_than_all_component_cuts():
    from torch_bsf import _robust_bipartite_budget as budget
    from torch_bsf._robust_cover import _edge_components

    ring, fan = 110, 540
    size = ring + fan
    demands = {(min(i, j), max(i, j)): 1 for i, j in _mixed_ring_and_fan_edges(ring, fan)}
    components = tuple(_edge_components(tuple(demands), order_edges=False))
    alternatives = budget._plan_global_doubled_components(demands, components, 1 << 20)
    assert [plan is not None for plan in alternatives] == [False, True]
    cuts = budget._plan_split_doubled_cut_row_cover(size, demands, components)
    mixed = budget._plan_split_doubled_cut_row_cover(size, demands, components, alternatives=alternatives)
    assert cuts is not None and mixed is not None
    cut_work: list[int] = []
    mixed_work: list[int] = []
    original = cuts.solve(cut_work.append)
    result = mixed.solve(mixed_work.append)
    assert original is not None and result is not None
    assert sum(original) == sum(result) == size
    assert all(result[i] + result[j] >= 2 * demand for (i, j), demand in demands.items())
    assert mixed.lower <= sum(mixed_work) < sum(cut_work)


def test_shared_scale_cover_considers_mixed_routes_with_a_complete_fallback():
    from torch_bsf import _robust_bipartite_budget as budget
    from torch_bsf._robust_cover import _edge_components
    from torch_bsf._robust_cut_budget import _ProportionalCutWork

    ring, fan = 80, 540
    size = ring + fan
    demands = {(min(i, j), max(i, j)): 1 for i, j in _mixed_ring_and_fan_edges(ring, fan)}
    limit = 1 << 20
    components = tuple(_edge_components(tuple(demands), order_edges=False))
    alternatives = budget._plan_global_doubled_components(demands, components, limit)
    plans = [plan for plan in alternatives if plan is not None]
    assert len(plans) == len(components) == 2
    fallback_work = sum(plan.work for plan in plans)
    assert fallback_work < limit

    work = _ProportionalCutWork(limit)
    with (
        patch.object(budget, "_doubled_cut_row_cover", wraps=budget._doubled_cut_row_cover) as cut,
        patch.object(budget, "_cover_with_fixed_root_search", wraps=budget._cover_with_fixed_root_search) as forest,
    ):
        counts = budget._try_global_doubled_cut_row_cover(size, demands, work)
    cut.assert_called_once()
    assert len(cut.call_args.args[0]) == ring
    forest.assert_called_once()
    assert len(forest.call_args.args[0]) == fan
    assert counts is not None
    # Each even component has a perfect matching, so the doubled total is size.
    assert sum(counts) == size
    assert all(counts[i] + counts[j] >= 2 for i, j in demands)
    assert limit - work.remaining < fallback_work


def test_public_robust_sampling_splits_disconnected_shared_scale_rings():
    from torch_bsf import _robust_bipartite_budget as budget

    width = 300
    domain = SimploidalSet()
    blocks = [[domain.add_vertex() for _ in range(4)] for _ in range(2 * width + 3)]
    space = BezierSpace.on_set(domain, degree=1)
    supports: list[tuple[int, ...]] = [
        (start + i, start + (i + step) % width) for start in (0, width) for i in range(width) for step in (1, 2)
    ]
    targets = [Fraction(7, 8)] * len(supports)
    pair, singleton = 2 * width, 2 * width + 2
    supports.extend(((pair, pair + 1), (0, singleton), (width, singleton), (pair, singleton), (singleton,)))
    targets.extend((Fraction(3, 4),) * 4 + (Fraction(1, 2),))
    weights = [{vertex: 1 / (4 * len(support)) for i in support for vertex in blocks[i]} for support in supports]
    # Each matched ring edge needs two rows. The separate pair and singleton need four each.
    minimum = 2 * width + 8
    with patch.object(budget, "_doubled_cut_row_cover", wraps=budget._doubled_cut_row_cover) as cut:
        counts = sampling.minimum_robust_skeleton_risk_counts(space, targets, weights, max_additional_rows=minimum)
    assert [len(call.args[0]) for call in cut.call_args_list] == [width, width, 2]
    assert all(set(call.args[1].values()) == {1} for call in cut.call_args_list)
    assert sum(counts.values()) == 4 * len(blocks) + minimum
    for chart, target in zip(weights, targets, strict=True):
        assert sum(Fraction.from_float(weight) / counts[space.cell_id(vertex)] for vertex, weight in chart.items()) <= target


@pytest.mark.parametrize(
    ("width", "rings", "ring_demand", "pair_demand", "block_size", "rows"),
    [
        pytest.param(120, 1, 6, 1, 32, 4273, id="independent-scales"),
        pytest.param(258, 4, 2, 4, 4, 5180, id="independent-admission"),
    ],
)
def test_public_robust_sampling_admits_disconnected_cuts_on_component_bounds(
    width, rings, ring_demand, pair_demand, block_size, rows
):
    from torch_bsf import _robust_bipartite_budget as budget

    pair = rings * width
    singleton = pair + 2
    domain = SimploidalSet()
    blocks = [[domain.add_vertex() for _ in range(block_size)] for _ in range(singleton)]
    blocks.append([domain.add_vertex() for _ in range(4)])
    space = BezierSpace.on_set(domain, degree=1)
    starts = range(0, pair, width)
    supports: list[tuple[int, ...]] = [
        (start + i, start + (i + step) % width) for start in starts for step in (1, 2) for i in range(width)
    ]
    targets = [1 - Fraction(ring_demand, 4 * block_size)] * len(supports)
    supports.extend(((pair, pair + 1), *((start, singleton) for start in starts), (pair, singleton), (singleton,)))
    targets.extend((1 - Fraction(pair_demand, 4 * block_size), *((Fraction(3, 4),) * (rings + 1)), Fraction(1, 2)))
    weights = [{vertex: 1 / (len(support) * len(blocks[i])) for i in support for vertex in blocks[i]} for support in supports]
    # A perfect matching certifies each ring's demand lower bound.
    minimum = rings * (width // 2) * ring_demand + pair_demand + 4
    with patch.object(budget, "_doubled_cut_row_cover", wraps=budget._doubled_cut_row_cover) as cut:
        counts = sampling.minimum_robust_skeleton_risk_counts(space, targets, weights, max_additional_rows=minimum)
    assert [len(call.args[0]) for call in cut.call_args_list if len(call.args[0]) > 2] == [width] * rings
    assert all(set(call.args[1].values()) == {1} for call in cut.call_args_list)
    assert sum(counts.values()) == sum(map(len, blocks)) + minimum == rows
    for chart, target in zip(weights, targets, strict=True):
        assert sum(Fraction.from_float(weight) / counts[space.cell_id(vertex)] for vertex, weight in chart.items()) <= target


def test_split_threshold_cuts_preserve_witnesses_and_do_not_increase_charged_work():
    from torch_bsf import _robust_bipartite_budget as budget
    from torch_bsf._robust_cover import _edge_components
    from torch_bsf._robust_cut_budget import _ProportionalCutWork

    rng = Random(1241)
    groups = ((0, 3, 6, 8), (1, 4, 7, 9), (2, 5))
    size = 11  # Also include an isolated vertex.
    for _ in range(32):
        edges = [(i, j) for group in groups for i, j in combinations(group, 2) if j - i <= 3 or rng.random() < 0.5]
        rng.shuffle(edges)
        demands = {edge: rng.randrange(1, 9) for edge in edges}
        components = tuple(_edge_components(tuple(demands), order_edges=False))
        # Give each component GCD one so both networks use identical labels.
        for component in components:
            demands[component[0]] = 1
        maxima, _, implications, _ = budget._doubled_cut_parameters(size, demands)
        global_charges: list[int] = []
        original = budget._doubled_cut_row_cover(maxima, demands, implications, global_charges.append)
        assert original is not None
        assert all(original[i] + original[j] >= 2 * value for (i, j), value in demands.items())
        work = _ProportionalCutWork(sum(global_charges) + 3)
        work.reconstruction_fixed_work = 3
        cut = budget._plan_split_doubled_cut_row_cover(size, demands, components)
        split = budget._choose_global_doubled_cover(size, cut, None, work.remaining - work.reconstruction_work, work)
        # Identical doubled witnesses also preserve objective and tight rounded edges.
        assert split == original
        assert work.remaining >= work.reconstruction_work


def test_split_threshold_cut_can_certify_without_reserving_reconstruction():
    from torch_bsf import _robust_bipartite_budget as budget
    from torch_bsf._robust_cut_budget import _ProportionalCutWork

    demands = {(0, 1): 1, (2, 3): 1}
    components = (((0, 1),), ((2, 3),))
    work = _ProportionalCutWork(128)
    work.reconstruction_fixed_work = work.remaining
    cut = budget._plan_split_doubled_cut_row_cover(4, demands, components)
    counts = budget._choose_global_doubled_cover(4, cut, None, 0, work)
    assert counts is not None
    # The four doubled rows already rule out an allowance of one.
    assert sum(counts) == 4


def test_global_plan_combines_forest_theta_tree_and_assignment_components():
    from torch_bsf import _robust_bipartite_budget as budget
    from torch_bsf._robust_cut_budget import _ProportionalCutWork

    width = 120
    demands = dict.fromkeys([(0, i) for i in range(1, width)] + [(i, i + 1) for i in range(1, width - 1)], 1)
    paths = 5
    end = width + 2 + 2 * paths
    for a in range(width + 2, end, 2):
        demands.update(dict.fromkeys(((width, a), (a, a + 1), (width + 1, a + 1)), 1))
    demands.update(dict.fromkeys(combinations(range(end, end + 4), 2), 1))
    demands.update(dict.fromkeys(((i, i + 1) for i in range(end + 4, end + 7)), 1))
    floors = [1] * (end + 8)
    with patch.object(budget, "_doubled_cut_row_cover", side_effect=AssertionError("unexpected threshold cut")):
        counts = budget._minimum_detected_row_block_cover(demands, floors, _ProportionalCutWork(1 << 20))
    assert counts is not None
    # Independent minima of the fan, theta, clique and path.
    assert sum(counts) - len(floors) == width // 2 + (paths + 1) + 3 + 2
    assert all(counts[i] + counts[j] - 2 >= demand for (i, j), demand in demands.items())


def test_global_cactus_cover_handles_disconnected_demand_components():
    from torch_bsf import _robust_bipartite_budget as budget
    from torch_bsf._robust_cut_budget import _ProportionalCutWork

    triangles = 60
    width = 2 * triangles + 1
    demands = {edge: 1 for a in range(1, width, 2) for edge in ((0, a), (a, a + 1), (0, a + 1))}
    demands[width, width + 1] = 1
    floors = [1] * (width + 2)
    with patch.object(budget, "_doubled_cut_row_cover", side_effect=AssertionError("unexpected threshold cut")):
        counts = budget._minimum_detected_row_block_cover(demands, floors, _ProportionalCutWork(1 << 20))
    assert counts is not None
    assert sum(counts) - len(floors) == triangles + 2
    assert all(counts[i] + counts[j] - 2 >= demand for (i, j), demand in demands.items())


@pytest.mark.parametrize(
    ("width", "leaf", "disjoint"),
    [
        pytest.param(1601, False, False, id="global-arc-limit"),
        pytest.param(1601, True, True, id="component-arc-limit"),
        pytest.param(1601, False, True, id="large-component-cycle"),
        pytest.param(501, False, True, id="component-work-limit"),
    ],
)
def test_block_cover_uses_the_cycle_solver_when_a_cut_cannot_fit(width, leaf, disjoint):
    from torch_bsf._robust_bipartite_budget import _minimum_detected_row_block_cover

    demands = {(i, i + 1): 30 + 2 * (i % 2) for i in range(width - 1)}
    demands[0, width - 1] = 32
    size = width
    if leaf:
        # With a leaf, the component proceeds to the local run's arc check.
        demands[width - 1, size] = 2
        size += 1
    if disjoint:
        demands[size, size + 1] = 33
        size += 2
    floors = [1] * size
    counts = _minimum_detected_row_block_cover(demands, floors, sampling._endpoint_slice_charger(1 << 20))
    assert counts is not None
    # The demand-32 path edges and optional separate demand-33 edge form a matching.
    assert sum(counts) - len(floors) == 32 * (width // 2) + 33 * disjoint
    assert all(counts[i] + counts[j] - 2 >= demand for (i, j), demand in demands.items())


def test_block_cover_uses_the_cactus_solver_before_a_small_label_cut():
    from torch_bsf._robust_bipartite_budget import _minimum_detected_row_block_cover

    triangles = 150
    width = 2 * triangles + 1
    demands = {edge: value for a in range(1, width, 2) for edge, value in (((0, a), 30), ((0, a + 1), 32), ((a, a + 1), 30))}
    demands[width, width + 1] = 33
    floors = [1] * (width + 2)
    counts = _minimum_detected_row_block_cover(demands, floors, sampling._endpoint_slice_charger(1 << 20))
    assert counts is not None
    # At hub count h each petal needs at least max(30, 62 - 2h) rows, minimized jointly at h = 16.
    assert sum(counts) - len(floors) == 16 + 30 * triangles + 33
    assert all(counts[i] + counts[j] - 2 >= demand for (i, j), demand in demands.items())


@pytest.mark.parametrize(("triangles", "pair_demand"), [(300, 17), (650, 17), (650, 18)])
def test_public_robust_sampling_prefers_a_cactus_to_a_small_label_cut_with_expensive_search(triangles, pair_demand):
    width = 2 * triangles + 1
    domain = SimploidalSet()
    blocks = [[domain.add_vertex() for _ in range(4)] for _ in range(width)]
    blocks.extend([domain.add_vertex() for _ in range(32)] for _ in range(2))
    blocks.append([domain.add_vertex() for _ in range(4)])
    space = BezierSpace.on_set(domain, degree=1)
    supports: list[tuple[int, ...]] = [edge for a in range(1, width, 2) for edge in ((0, a), (a, a + 1), (0, a + 1))]
    targets = [Fraction(7, 8)] * len(supports)
    extra, singleton = width + 1, width + 2
    supports.extend(((width, extra), (0, singleton), (width, singleton), (singleton,)))
    targets.extend((Fraction(128 - pair_demand, 128), Fraction(3, 4), Fraction(3, 4), Fraction(1, 2)))
    weights = [{vertex: 1 / (len(support) * len(blocks[i])) for i in support for vertex in blocks[i]} for support in supports]
    # The cactus needs two rows per petal and one at the hub. Add the pair demand and four singleton rows.
    minimum = 2 * triangles + 1 + pair_demand + 4
    counts = sampling.minimum_robust_skeleton_risk_counts(space, targets, weights, max_additional_rows=minimum)
    assert sum(counts.values()) == sum(map(len, blocks)) + minimum
    for chart, target in zip(weights, targets, strict=True):
        assert sum(Fraction.from_float(weight) / counts[space.cell_id(vertex)] for vertex, weight in chart.items()) <= target


def test_block_cover_uses_a_unicyclic_cactus_before_a_small_label_cut():
    from torch_bsf._robust_bipartite_budget import _minimum_detected_row_block_cover

    cycle = 151
    demands = {(i, i + 1): 15 + i % 2 for i in range(cycle - 1)}
    demands[0, cycle - 1] = 16
    demands[0, cycle] = 1
    demands[cycle + 1, cycle + 2] = 17
    floors = [1] * (cycle + 3)
    counts = _minimum_detected_row_block_cover(demands, floors, sampling._endpoint_slice_charger(1 << 20))
    assert counts is not None
    # The demand-16 path edges, the leaf edge and the disjoint edge form a matching.
    assert sum(counts) - len(floors) == 16 * (cycle // 2) + 1 + 17
    assert all(counts[i] + counts[j] - 2 >= demand for (i, j), demand in demands.items())


def test_block_cover_uses_the_theta_solver_before_a_small_label_cut():
    from torch_bsf._robust_bipartite_budget import _minimum_detected_row_block_cover

    paths = 150
    width = 2 * paths + 2
    demands = {edge: value for a in range(2, width, 2) for edge, value in (((0, a), 30), ((a, a + 1), 32), ((1, a + 1), 30))}
    demands[width, width + 1] = 33
    floors = [1] * (width + 2)
    counts = _minimum_detected_row_block_cover(demands, floors, sampling._endpoint_slice_charger(1 << 20))
    assert counts is not None
    # Each path interior needs max(32, 60 - h) rows for combined hub count h, minimized jointly at h = 28.
    assert sum(counts) - len(floors) == 28 + 32 * paths + 33
    assert all(counts[i] + counts[j] - 2 >= demand for (i, j), demand in demands.items())


def test_block_cover_uses_the_root_forest_solver_before_a_small_label_cut():
    from torch_bsf._robust_bipartite_budget import _minimum_detected_row_block_cover

    width = 302
    demands = {(0, a): 30 + 2 * (a % 2) for a in range(1, width)}
    demands.update({(a, a + 1): 32 for a in range(1, width - 1)})
    demands[width, width + 1] = 33
    floors = [1] * (width + 2)
    counts = _minimum_detected_row_block_cover(demands, floors, sampling._endpoint_slice_charger(1 << 20))
    assert counts is not None
    # The first spoke and alternating path edges form a perfect matching of demand 32.
    assert sum(counts) - len(floors) == 32 * (width // 2) + 33
    assert all(counts[i] + counts[j] - 2 >= demand for (i, j), demand in demands.items())


@pytest.mark.parametrize("width", [350, 1600])
def test_public_robust_sampling_peels_a_path_before_choosing_a_local_cut(width):
    domain = SimploidalSet()
    blocks = [[domain.add_vertex() for _ in range(4)] for _ in range(width + 4)]
    blocks.extend([domain.add_vertex() for _ in range(32)] for _ in range(2))
    blocks.append([domain.add_vertex() for _ in range(4)])
    space = BezierSpace.on_set(domain, degree=1)
    supports: list[tuple[int, ...]] = [(i, i + 1) for i in range(width - 1)]
    supports.extend(combinations(range(width, width + 4), 2))
    targets = [Fraction(7, 8)] * len(supports)
    pair, singleton = width + 4, width + 6
    supports.extend(((0, width), (pair, pair + 1), (0, singleton), (pair, singleton), (singleton,)))
    targets.extend((Fraction(15, 16), Fraction(111, 128), Fraction(3, 4), Fraction(3, 4), Fraction(1, 2)))
    weights = [{vertex: 1 / (len(support) * len(blocks[i])) for i in support for vertex in blocks[i]} for support in supports]
    # Match the path and clique independently and add the pair and singleton requirements.
    minimum = width + 4 + 17 + 4
    counts = sampling.minimum_robust_skeleton_risk_counts(space, targets, weights, max_additional_rows=minimum)
    assert sum(counts.values()) == sum(map(len, blocks)) + minimum
    for chart, target in zip(weights, targets, strict=True):
        assert sum(Fraction.from_float(weight) / counts[space.cell_id(vertex)] for vertex, weight in chart.items()) <= target


def test_public_robust_sampling_uses_the_tree_solver_for_a_small_label_component():
    path_blocks = 700
    domain = SimploidalSet()
    blocks = [[domain.add_vertex() for _ in range(4)] for _ in range(path_blocks)]
    blocks.extend([domain.add_vertex() for _ in range(32)] for _ in range(3))
    space = BezierSpace.on_set(domain, degree=1)
    a, b, c = range(path_blocks, path_blocks + 3)
    supports = [(i, i + 1) for i in range(path_blocks - 1)] + [(0, a), (a, b), (a, c), (b, c), (0,)]
    weights = [{vertex: 1 / (len(support) * len(blocks[i])) for i in support for vertex in blocks[i]} for support in supports]
    targets = [Fraction(7, 8)] * (path_blocks - 1) + [Fraction(3, 4)]
    targets.extend(Fraction(128 - demand, 128) for demand in (17, 19, 21))
    targets.append(Fraction(1, 2))
    # A matching on the remaining path, the singleton and the triangle give disjoint lower bounds.
    minimum = 2 * ((path_blocks - 1) // 2) + 4 + (17 + 19 + 21 + 1) // 2
    counts = sampling.minimum_robust_skeleton_risk_counts(space, targets, weights, max_additional_rows=minimum)
    assert sum(counts.values()) == sum(map(len, blocks)) + minimum
    for chart, target in zip(weights, targets, strict=True):
        assert sum(Fraction.from_float(weight) / counts[space.cell_id(vertex)] for vertex, weight in chart.items()) <= target


def test_public_robust_sampling_with_large_pair_demands_without_a_common_factor(monkeypatch):
    from torch_bsf import _robust_risk_budget

    monkeypatch.setattr(_robust_risk_budget, "_BOUNDED_PROFILE_WORK_LIMIT", 1)
    domain = SimploidalSet()
    blocks = [[domain.add_vertex() for _ in range(32)] for _ in range(3)]
    space = BezierSpace.on_set(domain, degree=1)
    weights = [{vertex: 1 / 64 for vertex in (*blocks[i], *blocks[j])} for i, j in ((0, 1), (1, 2), (0, 2))]
    targets = [Fraction(128 - demand, 128) for demand in (17, 19, 21)]
    solve = sampling.minimum_robust_skeleton_risk_counts
    with pytest.raises(ValueError, match="max_additional_rows"):
        solve(space, targets, weights, max_additional_rows=28)
    counts = solve(space, targets, weights, max_additional_rows=29)
    assert sum(counts.values()) == 125
    for chart, target in zip(weights, targets, strict=True):
        assert sum(Fraction(1, 64 * counts[space.cell_id(v)]) for v in chart) <= target


def test_weighted_doubled_row_cover_budgets_disjoint_demand_components():
    from torch_bsf._robust_bipartite_budget import _weighted_doubled_row_cover

    demands = {
        edge: demand for i in range(0, 360, 3) for edge, demand in (((i, i + 1), 17), ((i, i + 2), 21), ((i + 1, i + 2), 19))
    }
    spend = sampling._endpoint_slice_charger(16_384)
    assert _weighted_doubled_row_cover(360, demands, spend) == [19, 15, 23] * 120


def test_weighted_doubled_row_cover_solves_a_long_demand_tree_with_linear_work():
    from torch_bsf._robust_bipartite_budget import _weighted_doubled_row_cover

    demands = {(i, i + 1): 17 for i in range(399)}
    spend = sampling._endpoint_slice_charger(16_384)
    counts = _weighted_doubled_row_cover(400, demands, spend)
    assert sum(counts) == 6_800
    assert all(counts[i] + counts[j] >= 2 * demand for (i, j), demand in demands.items())


def test_weighted_doubled_row_cover_peels_a_long_tail_from_an_odd_core():
    from torch_bsf._robust_bipartite_budget import _weighted_doubled_row_cover

    demands = {(0, 1): 17, (0, 2): 21, (1, 2): 19, (0, 3): 1}
    demands.update({(i, i + 1): 17 for i in range(3, 402)})
    spend = sampling._endpoint_slice_charger(16_384)
    counts = _weighted_doubled_row_cover(403, demands, spend)
    assert sum(counts) == 6_857
    assert all(counts[i] + counts[j] >= 2 * demand for (i, j), demand in demands.items())


def test_weighted_doubled_row_cover_searches_a_long_odd_cycle_by_a_path():
    from torch_bsf._robust_bipartite_budget import _weighted_doubled_row_cover

    width, base = 101, 10**80 + 17
    demands = {(i, i + 1): base for i in range(width - 1)}
    demands[0, width - 1] = base + 2
    spend = sampling._endpoint_slice_charger(16_384)
    counts = _weighted_doubled_row_cover(width, demands, spend)
    assert sum(counts) == sum(demands.values())
    assert all(counts[i] + counts[j] >= 2 * demand for (i, j), demand in demands.items())


def test_weighted_doubled_row_cover_keeps_the_work_budget_on_leafless_graphs():
    from torch_bsf._robust_bipartite_budget import _weighted_doubled_row_cover

    width = 98
    demands = {(min(i, j), max(i, j)): 17 for i in range(width) for step in range(1, 5) for j in ((i + step) % width,)}
    work = width + len(demands) * (2 + len(demands).bit_length()) + width * (width + 1) ** 2
    counts = _weighted_doubled_row_cover(width, demands, sampling._endpoint_slice_charger(work))
    assert sum(counts) == 17 * width


def test_weighted_doubled_row_cover_searches_a_large_even_cycle_in_linear_work():
    from torch_bsf._robust_bipartite_budget import _weighted_doubled_row_cover

    width, base = 102, 10**80 + 17
    demands = {(i, i + 1): base for i in range(width - 1)}
    demands[0, width - 1] = base + 2
    counts = _weighted_doubled_row_cover(width, demands, sampling._endpoint_slice_charger(16_384))
    assert sum(counts) == width * base + 4
    assert all(counts[i] + counts[j] >= 2 * demand for (i, j), demand in demands.items())


def test_mixed_row_cover_rounds_a_long_fractional_odd_cycle_in_linear_work():
    from torch_bsf._robust_bipartite_budget import _minimum_detected_row_block_cover

    width, base = 101, 10**80 + 17
    demands = {(i, i + 1): base for i in range(width - 1)}
    demands[0, width - 1] = base + 2
    counts = _minimum_detected_row_block_cover(demands, [1] * width, sampling._endpoint_slice_charger(16_384))
    assert counts is not None
    assert sum(counts) - width == (sum(demands.values()) + 1) // 2
    assert all(counts[i] + counts[j] - 2 >= demand for (i, j), demand in demands.items())


def test_weighted_doubled_row_cover_solves_sixty_cycles_with_one_shared_block():
    from torch_bsf._robust_bipartite_budget import _weighted_doubled_row_cover

    demands = {edge: demand for i in range(1, 121, 2) for edge, demand in (((0, i), 17), ((i, i + 1), 19), ((0, i + 1), 21))}
    counts = _weighted_doubled_row_cover(121, demands, sampling._endpoint_slice_charger(16_384))
    assert counts[0] == 19
    assert sum(counts) == 60 * 38 + 19
    assert all(counts[i] + counts[j] >= 2 * demand for (i, j), demand in demands.items())


def test_rooted_cactus_blocks_rejects_a_theta_graph():
    from torch_bsf._robust_bipartite_budget import _rooted_cactus_blocks
    from torch_bsf._robust_cover import _adjacency

    edges = [(root, leaf) for root in (0, 1) for leaf in (2, 3, 4)]
    assert _rooted_cactus_blocks(_adjacency(edges), 0) is None


def test_doubled_cactus_cover_recovers_counts_through_distinct_attachments():
    from torch_bsf._robust_bipartite_budget import _cactus_row_cover, _rooted_cactus_blocks
    from torch_bsf._robust_cover import _adjacency

    demands = {(0, 1): 3, (1, 2): 3, (0, 2): 3, (1, 3): 2, (3, 4): 2, (4, 5): 3, (3, 5): 2, (0, 6): 1}
    blocks = _rooted_cactus_blocks(_adjacency(tuple(demands)), 0)
    assert blocks is not None
    counts = _cactus_row_cover(blocks, demands, 2)
    assert sum(counts.values()) == 16
    assert all(counts[i] + counts[j] >= 2 * demand for (i, j), demand in demands.items())


def test_mixed_row_cover_rounds_a_cactus_of_tight_triangles_without_generic_search():
    from torch_bsf._robust_bipartite_budget import _minimum_detected_row_block_cover

    width = 52
    demands = {(0, 1): 100, (1, 2): 3, (2, 3): 100, (0, 3): 3}
    for i in range(4, width, 3):
        demands.update({(1, i): 27, (i, i + 1): 17, (i + 1, i + 2): 19, (i, i + 2): 21})
    counts = _minimum_detected_row_block_cover(demands, [1] * width, sampling._endpoint_slice_charger(16_384))
    assert counts is not None
    assert sum(counts) == 716
    assert all(counts[i] + counts[j] - 2 >= demand for (i, j), demand in demands.items())


@pytest.mark.parametrize(("triangles", "blocks"), [(2, 1900), (3, 1700)])
def test_tight_cactus_rounding_preserves_the_work_budget_of_small_components(triangles, blocks):
    from torch_bsf._robust_bipartite_budget import _minimum_detected_row_block_cover

    width = 2 * triangles + 1
    demands = {
        edge: 19 if root == 0 else 17
        for root in range(0, width * blocks, width)
        for i in range(root + 1, root + width, 2)
        for edge in ((root, i), (root, i + 1), (i, i + 1))
    }
    counts = _minimum_detected_row_block_cover(demands, [1] * (width * blocks), sampling._endpoint_slice_charger(1 << 20))
    assert counts is not None
    assert sum(counts) == width * blocks + 10 + 19 * triangles + (9 + 17 * triangles) * (blocks - 1)
    assert all(counts[i] + counts[j] - 2 >= demand for (i, j), demand in demands.items())


def test_weighted_doubled_row_cover_solves_many_paths_between_two_hubs():
    from torch_bsf._robust_bipartite_budget import _weighted_doubled_row_cover

    width, base = 62, 10**180
    demands = {edge: demand for i in range(2, width) for edge, demand in (((0, i), base + i % 2), ((1, i), base + i % 3))}
    counts = _weighted_doubled_row_cover(width, demands, sampling._endpoint_slice_charger(16_384))
    assert sum(counts) == 4 * base + 6
    assert all(counts[i] + counts[j] >= 2 * demand for (i, j), demand in demands.items())


@pytest.mark.parametrize("small_hub", [0, 1])
def test_theta_cover_uses_the_smaller_endpoint_search_range(small_hub):
    from torch_bsf._robust_bipartite_budget import _weighted_doubled_row_cover

    width, large = 82, 10**180
    demands = {(hub, i): 1 if hub == small_hub else large for i in range(2, width) for hub in range(2)}
    counts = _weighted_doubled_row_cover(width, demands, sampling._endpoint_slice_charger(16_384))
    assert counts[small_hub] == 2
    assert counts[1 - small_hub] == 2 * large
    assert sum(counts) == 2 * large + 2


def test_theta_cover_reconstructs_interior_counts_on_mixed_length_paths():
    from torch_bsf._robust_bipartite_budget import _doubled_theta_cover, _theta_paths
    from torch_bsf._robust_cover import _adjacency

    demands = {(0, 1): 5, (0, 2): 2, (1, 2): 2, (0, 3): 1, (3, 4): 3, (1, 4): 4}
    paths = _theta_paths(_adjacency(tuple(demands)))
    assert paths is not None
    counts = _doubled_theta_cover(paths, demands, 10)
    assert all(counts[i] + counts[j] >= 2 * demand for (i, j), demand in demands.items())
    optimum = min(
        sum(rows)
        for rows in product(range(11), range(11), range(5), range(7), range(9))
        if all(rows[i] + rows[j] >= 2 * demand for (i, j), demand in demands.items())
    )
    assert sum(counts.values()) == optimum


def test_weighted_doubled_row_cover_solves_a_fan_below_the_assignment_limit():
    from torch_bsf._robust_bipartite_budget import _weighted_doubled_row_cover

    width, demand = 63, 10**20
    demands = {(0, i): demand + 1 for i in range(1, width)}
    demands.update({(i, i + 1): demand for i in range(1, width - 1)})
    counts = _weighted_doubled_row_cover(width, demands, sampling._endpoint_slice_charger(65_536))
    assert counts == [demand + 2] + [demand] * (width - 1)


def test_leaf_demand_reduction_can_remove_every_edge_of_a_cyclic_component():
    from torch_bsf._robust_bipartite_budget import _peel_chart_row_demand_leaves
    from torch_bsf._robust_cover import _adjacency

    demands = {(0, 1): 9, (0, 2): 4, (1, 2): 7, (0, 3): 6, (0, 4): 1}
    edges = tuple(demands)
    rest, shifts = _peel_chart_row_demand_leaves(edges, demands, _adjacency(edges), lambda _: None)
    assert not rest
    assert shifts == {0: 6, 1: 7}


def test_doubled_cover_batches_leaves_that_share_a_neighbor():
    from torch_bsf._robust_bipartite_budget import _weighted_doubled_row_cover

    width, base = 303, 10**5
    demands = {(0, 1): base + 1, (0, 2): base + 3, (1, 2): base + 5}
    demands.update({(0, i): i + 17 for i in range(3, width)})
    counts = _weighted_doubled_row_cover(width, demands, sampling._endpoint_slice_charger(16_384))
    assert sum(counts) == 3 * base + 9
    assert not any(counts[3:])
    assert all(counts[i] + counts[j] >= 2 * demand for (i, j), demand in demands.items())


@pytest.mark.parametrize(("demands", "optimum"), [((9, 1, 1), 9), ((10, 1, 1, 10, 1, 1), 20)])
def test_doubled_cycle_cover_can_start_at_an_uncovered_vertex(demands, optimum):
    from torch_bsf._robust_bipartite_budget import _weighted_doubled_row_cover

    width = len(demands)
    edges = [(i, i + 1) for i in range(width - 1)] + [(0, width - 1)]
    weights = dict(zip(edges, demands, strict=True))
    counts = _weighted_doubled_row_cover(width, weights, lambda _: None)
    assert sum(counts) == 2 * optimum
    assert all(counts[i] + counts[j] >= 2 * weight for (i, j), weight in weights.items())


@pytest.mark.parametrize("width", [4, 5, 9, 10])
def test_tight_cover_rounds_complete_components_with_the_generic_tie_break(width):
    from torch_bsf._robust_bipartite_budget import _minimum_tight_edge_cover
    from torch_bsf._robust_cover import _minimum_bounded_evaluation_counts

    vertices = list(range(1, 3 * width, 3))
    edges = list(combinations(vertices, 2))
    size = vertices[-1] + 2
    counts = _minimum_tight_edge_cover(size, edges, sampling._endpoint_slice_charger(len(edges)))
    assert counts == _minimum_bounded_evaluation_counts(size, edges)
    assert sum(counts) - size == width - 1
    assert all(counts[i] + counts[j] >= 3 for i, j in edges)


def test_tight_triangle_rounds_within_the_previous_cover_work_budget():
    from torch_bsf._robust_bipartite_budget import _minimum_tight_edge_cover

    edges = [(0, 1), (0, 2), (1, 2)]
    counts = _minimum_tight_edge_cover(3, edges, sampling._endpoint_slice_charger(4))
    assert sum(counts) == 5
    assert all(counts[i] + counts[j] >= 3 for i, j in edges)


def test_doubled_cactus_cover_handles_leaves_exposed_one_at_a_time():
    from torch_bsf._robust_bipartite_budget import _weighted_doubled_row_cover

    triangles = 1100
    width = 2 * triangles + 2
    demands = {(0, width - 1): 1}
    for i in range(1, triangles + 1):
        first, second = 2 * i - 1, 2 * i
        demands.update({(0, first): i, (0, second): i + 2, (first, second): 1})
    counts = _weighted_doubled_row_cover(width, demands, sampling._endpoint_slice_charger(1 << 18))
    assert sum(counts) == 4 * triangles + 2
    assert all(counts[i] + counts[j] >= 2 * value for (i, j), value in demands.items())


def test_block_cover_peels_repeated_hub_leaves_before_a_non_cactus_core():
    from torch_bsf._robust_bipartite_budget import _minimum_detected_row_block_cover

    triangles = 1100
    leaf = 2 * triangles + 1
    clique = (0, leaf + 1, leaf + 2, leaf + 3)
    width = leaf + 4
    demands = {(0, leaf): 1}
    for i in range(1, triangles + 1):
        first, second = 2 * i - 1, 2 * i
        demands.update({(0, first): i, (0, second): i + 2, (first, second): 1})
    demands.update({(i, j): 1105 for i in clique for j in clique if i < j})
    counts = _minimum_detected_row_block_cover(demands, [1] * width, sampling._endpoint_slice_charger(1 << 20))
    assert counts is not None
    # The last hub edge, other petal edges, and the clique triangle without the hub have disjoint vertices.
    assert sum(counts) - width == 1102 + (triangles - 1) + (3 * 1105 + 1) // 2
    assert all(counts[i] + counts[j] - 2 >= demand for (i, j), demand in demands.items())


@pytest.mark.parametrize("extra_cycle", [False, True])
def test_shared_path_recognition_rejects_cycles_linked_by_a_bridge(extra_cycle):
    from torch_bsf._robust_bipartite_budget import _forest_edges_without_root, _theta_paths
    from torch_bsf._robust_cover import _adjacency

    edges = [(0, 1), (0, 2), (1, 2), (0, 3), (3, 4), (3, 5), (4, 5)]
    if extra_cycle:
        edges += [(0, 6), (0, 7), (6, 7)]
    neighbors = _adjacency(edges)
    assert _theta_paths(neighbors) is None
    assert _forest_edges_without_root(neighbors, 0) is None


def test_theta_breakpoints_can_choose_zero_at_a_shared_endpoint():
    from torch_bsf._robust_bipartite_budget import _doubled_theta_cover

    large = 10**180
    paths = ((0, 1), (0, 2, 3, 1), (0, 4, 5, 1))
    edges = ((0, 1), (0, 2), (2, 3), (1, 3), (0, 4), (4, 5), (1, 5))
    weights = dict(zip(edges, (2 * large, large, 2 * large, 3 * large, large, 2 * large, large), strict=True))
    counts = _doubled_theta_cover(paths, weights, 4 * large)
    assert counts[0] == 0
    assert sum(counts.values()) == 12 * large
    assert all(counts[i] + counts[j] >= 2 * weight for (i, j), weight in weights.items())
