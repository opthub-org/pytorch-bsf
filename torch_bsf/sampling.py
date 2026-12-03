"""Domain-aware random and deterministic sampling, using local random generators.

Skeleton sampling and its optimal ratio follow the asymptotic risk analysis of
inductive skeleton fitting by Tanaka et al. (AAAI 2020), extended to every
dimension and degree and to products of simplices.
"""

import heapq
import math
import numbers
import sys
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict, deque
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from fractions import Fraction
from functools import cache, lru_cache, partial
from itertools import accumulate, chain, combinations, islice, pairwise, product
from typing import Literal, NamedTuple, TypeVar, cast, overload

import numpy as np
import torch
from torch.nn import functional as F

from torch_bsf import _grouped_target_budget, _marginal_ties
from torch_bsf._arbitrary_finite_counts import _CountAllocationWorkLimit
from torch_bsf._capped_risk_budget import _minimum_two_count_risk_budget
from torch_bsf._endpoint_marginals import (
    _endpoint_slice_charger,
    _endpoint_transfer_counts,
    _minimum_counts_near_mixture_bound,
    _mixture_slice_counts,
    _tied_endpoint_counts,
)
from torch_bsf._exact_count_budget import _exact_count_budget_threshold
from torch_bsf._finite_budget import _guaranteed_count_budget, _minimum_count_budget
from torch_bsf._finite_counts import _minimum_two_count_allocation
from torch_bsf._kernels.combinatorics import SimploidIndex, _indices, _simplex_indices, bernstein_basis
from torch_bsf._large_finite_counts import _compare_root_sum, _root_sum_square_ceiling_bounds, _WindowSearchLimit
from torch_bsf._ordered_finite_counts import _minimum_ordered_count_allocation
from torch_bsf._problem import LeastSquaresProblem
from torch_bsf._rational_lattice import _assembled_rational_lattice_energies, _rational_lattice_within_limits
from torch_bsf._robust_box_weights import (
    _maximizing_chart_weights,
    _minimum_box_chart_increments,
    _minimum_box_point_counts,
    _minimum_independent_chart_increments,
    _minimum_symmetric_point_counts,
    _minimum_symmetric_shared_chart_counts,
    _symmetric_shared_chart_support,
    _tightened_box_weights,
)
from torch_bsf._skeleton import (
    _bare_skeleton_stages,
    _blocks,
    _control_faces,
    _faces_with_interior_controls,
    _interior_and_boundary,
    _single_skeleton,
    _skeleton_cell,
    _skeleton_observations,
    _skeleton_stages,
)
from torch_bsf._skeleton_risk import (
    _closed_chart_risk_terms,
    _closed_risk_coefficients,
    _exact_simplex_face_traces,
    _fitting_chart_dependencies,
    _lattice_factor_cross_weight,
    _lattice_factor_weights,
)
from torch_bsf._validation import _choice
from torch_bsf.core import BezierSpace, Cell, Points, QuadraticPenalty, Samples, _integer
from torch_bsf.geometry import Simploid
from torch_bsf.results import SkeletonAllocation

from ._robust_bipartite_budget import (
    _matching_cover,
    _minimum_edge_profile_robust_counts,
    _minimum_mixed_row_block_cover,
    _minimum_two_row_block_cover,
    _pair_charts_exceed_allowance,
    _PairDemandExceedsAllowance,
)
from ._robust_cut_budget import _left_vertices, _minimum_proportional_threshold_cut, _NonBipartiteSupport, _ProportionalCutWork
from ._robust_interval_cover import _minimum_interval_robust_counts, _one_row_hits
from ._robust_risk_budget import (
    _BOUNDED_PROFILE_WORK_LIMIT,
    _BoundedRobustWorkLimit,
    _minimum_bounded_robust_counts,
    _minimum_two_face_robust_counts,
    _PrivateBudgetLowerBound,
    _RobustSpecializationUnavailable,
    _SparseProfile,
)

_WeightInterval = tuple[float | int | Fraction, float | int | Fraction]
_WeightBounds = Mapping[int, _WeightInterval] | Mapping[Simploid, _WeightInterval] | Mapping[int | Simploid, _WeightInterval]
_CellWeights = Mapping[int, float] | Mapping[Simploid, float] | Mapping[int | Simploid, float]
_SkeletonFace = TypeVar("_SkeletonFace", bound=int | tuple[int, ...])
_RiskTarget = float | int | Fraction


def _generator(seed: int | None) -> torch.Generator:
    generator = torch.Generator()
    if seed is None:
        generator.seed()
    else:
        generator.manual_seed(seed)
    return generator


def _probabilities(space: BezierSpace, weights: _CellWeights | None) -> torch.Tensor:
    probability = torch.zeros(space.n_cells, dtype=torch.float64)
    if weights is None:
        probability[list(space.main_cells)] = 1.0
    else:
        for cell, weight in weights.items():
            if not math.isfinite(weight) or weight < 0:
                raise ValueError("cell_weights must be finite and nonnegative.")
            probability[space.cell_id(cell)] += weight
    if not torch.isfinite(probability.sum()) or not probability.sum() > 0:
        raise ValueError("cell_weights must have a positive sum.")
    return probability / probability.sum()


def _exponentials(generator: torch.Generator, n: int, width: int, method: str) -> torch.Tensor:
    """Standard exponential draws whose normalized blocks are uniform on simplices."""
    if method == "random":
        uniforms = torch.rand(n, width, generator=generator, dtype=torch.float64)
    else:
        local_seed = int(torch.randint(2**31, (1,), generator=generator))
        engine = torch.quasirandom.SobolEngine(width, scramble=True, seed=local_seed)
        uniforms = torch.empty(n, width, dtype=torch.float64)
        if n:
            # SobolEngine caches its first point in the default dtype; reconstruct it before rounding.
            uniforms[0] = engine.quasi.to(torch.float64) / 2**engine.MAXBIT
            if n > 1:
                engine.fast_forward(1)
                uniforms[1:] = engine.draw(n - 1, dtype=torch.float64)
    return -uniforms.clamp_min(torch.finfo(torch.float64).tiny).log()


def sample(
    space: BezierSpace,
    n: int,
    *,
    method: Literal["random", "sobol"] = "random",
    seed: int | None = None,
    cell_weights: _CellWeights | None = None,
) -> Points:
    """Sample a space, uniformly within each selected cell's simplex factors.

    Cell probabilities default to equal weights on maximal cells, rather than
    an unspecified geometric volume. Sobol coordinates use exponential
    normalization of scrambled quasi-random uniforms. Cell selection remains
    categorical random sampling. Neither method resets global random state.

    Parameters
    ----------
    space : BezierSpace
        Compiled domain to sample, with cell-local barycentric coordinate blocks.
    n : int
        Nonnegative number of coordinate rows to draw.
    method : {"random", "sobol"}, optional
        Uniform source used before exponential normalization within each factor.
    seed : int, optional
        Seed for a local generator; omitted to seed it nondeterministically.
    cell_weights : mapping, optional
        Nonnegative weights by cell ID or builder handle, normalized to probabilities; defaults to equal maximal-cell weights.

    Returns
    -------
    Points
        CPU float64 coordinates with explicit cell IDs and padding to the space width.

    Examples
    --------
    >>> from torch_bsf import BezierSpace
    >>> from torch_bsf.sampling import sample
    >>> sample(BezierSpace.simplex(2, degree=3), 5, seed=0).parameters.shape
    torch.Size([5, 3])
    """
    _integer(n, "n")
    _choice(method, "method", ("random", "sobol"), message="method must be 'random' or 'sobol'.")
    generator = _generator(seed)
    probability = _probabilities(space, cell_weights)
    ids = torch.multinomial(probability, n, replacement=True, generator=generator) if n else torch.empty(0, dtype=torch.long)
    parameters = torch.zeros(n, space.width, dtype=torch.float64)
    for cid in torch.unique(ids).tolist():
        info = space.cells[cid]
        rows = torch.nonzero(ids == cid).flatten()
        if not info.width:
            continue
        exponentials = _exponentials(generator, len(rows), info.width, method)
        offset = 0
        for dimension in info.dimensions:
            block = exponentials[:, offset : offset + dimension + 1]
            parameters[rows, offset : offset + dimension + 1] = block / block.sum(1, keepdim=True)
            offset += dimension + 1
    return Points(parameters, ids)


def grid(space: BezierSpace, resolution: int = 10, *, cells: Sequence[int | Simploid] | None = None) -> Points:
    """Create tensor-product barycentric grids on the selected cells.

    ``resolution=0`` gives a cell's barycenter. Boundary points of different
    cells remain distinct parameter-domain points even when their images agree.

    Parameters
    ----------
    space : BezierSpace
        Compiled domain on which to construct cell-local grids.
    resolution : int, optional
        Nonnegative lattice degree per factor; zero selects each cell's barycenter.
    cells : sequence of int or Simploid, optional
        Ordered cell IDs or original builder handles; defaults to the maximal cells.

    Returns
    -------
    Points
        Concatenated CPU float64 grid rows with explicit cell IDs and padded coordinate widths.
    """
    _integer(resolution, "resolution")
    selected = list(space.main_cells) if cells is None else [space.cell_id(c) for c in cells]
    coordinates, identifiers = [], []
    for cid in selected:
        info = space.cells[cid]
        if resolution:
            indices = _indices(info.dimensions, (resolution,) * len(info.dimensions))
            t = torch.tensor([[v / resolution for factor in alpha for v in factor] for alpha in indices], dtype=torch.float64)
            t = t.reshape(len(indices), info.width)
        else:
            t = torch.tensor([[1 / (d + 1) for d in info.dimensions for _ in range(d + 1)]], dtype=torch.float64)
        coordinates.append(F.pad(t, (0, space.width - info.width)))
        identifiers.append(torch.full((len(t),), cid, dtype=torch.long))
    if not coordinates:
        return Points(torch.empty(0, space.width, dtype=torch.float64), torch.empty(0, dtype=torch.long))
    return Points(torch.cat(coordinates), torch.cat(identifiers))


_RISK_RELATIVE_ERROR = 1e-6
"""Largest first-order relative error bound accepted by :func:`skeleton_risk_coefficients`."""

_UNIT_ROUNDOFF = torch.finfo(torch.float64).eps / 2


def _face_gram(
    rows: torch.Tensor, columns: torch.Tensor, face: Sequence[int], dimensions: Sequence[int], degree: Sequence[int]
) -> torch.Tensor:
    r"""Gram matrix of Bernstein polynomials under the uniform distribution on a face.

    ``rows`` and ``columns`` hold concatenated multi-indices of the simploid with factor ``dimensions`` and
    ``degree``, and the uniform distribution on a face is the product of the uniform distributions on its
    factors. On a :math:`k`-simplex, :math:`E[t^\alpha] = k!\,\alpha! / (|\alpha| + k)!`, so the factor of the
    entry for :math:`a, b` is :math:`\prod_i \binom{a_i + b_i}{a_i} / (\binom{2D}{D} \binom{2D + k}{k})`.
    Each binomial, and the product of the exact integer denominators, is rounded once, so an entry has a
    relative error of at most ``(2 * len(face) + 2) * U``. This bound, which the conditioning check of
    :func:`skeleton_risk_coefficients` relies on, is why the lgamma-based Gram matrix of
    ``torch_bsf._kernels.sgd`` is not reused.
    """
    face = list(face)
    top = max(degree)
    binomials = torch.tensor(
        [[float(math.comb(i, j)) for j in range(top + 1)] for i in range(2 * top + 1)], dtype=torch.float64
    )
    # Multiplying one coordinate at a time keeps memory at O(len(rows) * len(columns)) for wide simplices.
    numerators = torch.ones(len(rows), len(columns), dtype=torch.float64)
    for i in face:
        a, b = rows[:, i, None], columns[None, :, i]
        numerators *= binomials[a + b, a.expand(-1, len(columns))]
    denominator = 1
    for block, d in zip(_blocks(dimensions), degree, strict=True):
        k = len(set(block).intersection(face)) - 1
        denominator *= math.comb(2 * d, d) * math.comb(2 * d + k, k)
    return numerators / float(denominator)


def _gram_condition(dimensions: Sequence[int], degree: Sequence[int]) -> float:
    r"""Condition number of the Gram matrix of Bernstein polynomials under the uniform distribution on a simploid.

    On a :math:`k`-simplex, the Gram matrix of degree :math:`D` has the eigenvalues
    :math:`D!\,(D + k)! / ((D - j)!\,(D + j + k)!)` for :math:`j = 0, \dots, D`, up to a common factor
    (Kirby, Numerische Mathematik 135, 2017), so its condition number is :math:`\binom{2D + k}{D}`. On a simploid,
    the Gram matrix is, up to the order of the controls, the Kronecker product of its factors' matrices, so its
    condition number is the product of theirs. The caller ensures that the product fits in float64.
    """
    return float(math.prod(math.comb(2 * d + a, d) for a, d in zip(dimensions, degree, strict=True)))


def _face_trace_sums(dimensions: Sequence[int], degree: Sequence[int]) -> tuple[list[float], float]:
    r"""Risk traces of the faces of a simploid, summed by face dimension, and the largest condition number of their blocks.

    The trace of a face :math:`I` with interior controls :math:`T` is
    :math:`\mathrm{tr}(G^I_{TT}{}^{-1} E_I^\top G E_I)`, where :math:`G^I` and :math:`G` are the Gram matrices under
    the uniform distributions on :math:`I` and on the simploid, and :math:`E_I` maps the noise of the least-squares
    estimate of the controls :math:`T` to the errors of all controls. With :math:`n_I` observations on :math:`I`, that
    noise has the covariance :math:`\sigma^2 G^I_{TT}{}^{-1} / n_I`, so the face adds :math:`\sigma^2 L / n_I` times
    its trace to the risk of :func:`skeleton_risk_coefficients`; the sums leave out :math:`1 / n_I`. The condition
    number is the largest one of the blocks :math:`G^I_{TT}`. On a simplex, vertex symmetry reduces the noise
    columns to one representative face per dimension; all control rows are retained.
    """
    alpha = torch.tensor([sum(index, ()) for index in _indices(dimensions, degree)], dtype=torch.long)
    control_faces = _control_faces(dimensions, degree)
    faces = _faces_with_interior_controls(dimensions, degree)
    # Vertex permutations preserve a simplex's uniform Gram matrices and traces. Keep one face's noise per
    # dimension, but propagate it to ALL controls, including controls outside that representative face.
    representatives = {len(face): face for face in reversed(faces)} if len(dimensions) == 1 else {}
    noises = [i for i, face in enumerate(control_faces) if not representatives or face == representatives[len(face)]]
    positions = torch.full((len(alpha),), -1, dtype=torch.long)
    positions[noises] = torch.arange(len(noises))
    # Built first, so that its temporaries are freed before the error matrix is allocated.
    full = _face_gram(alpha, alpha, range(alpha.shape[1]), dimensions, degree)
    errors = torch.zeros(len(alpha), len(noises), dtype=torch.float64)
    face_grams: list[tuple[int, torch.Tensor, torch.Tensor, int]] = []
    condition = 1.0
    for face in faces:
        interior, boundary = (torch.tensor(k, dtype=torch.long) for k in _interior_and_boundary(control_faces, face))
        closure = torch.cat([interior, boundary])
        gram = _face_gram(alpha[interior], alpha[closure], face, dimensions, degree)
        g_tt, g_tb = gram[:, : len(interior)], gram[:, len(interior) :]
        # Boundary errors depend only on noises in the closure of this face; other columns stay zero.
        columns = positions[closure]
        columns = columns[columns >= 0]
        if len(columns):
            errors[interior[:, None], columns] = -torch.linalg.solve(g_tt, g_tb @ errors[boundary[:, None], columns])
        own = positions[interior]
        active = own >= 0
        errors[interior[active], own[active]] = 1.0
        # Check every original block, even when symmetry removes its noise columns.
        condition = max(condition, torch.linalg.cond(g_tt).item())
        if not representatives or face == representatives[len(face)]:
            multiplicity = math.comb(dimensions[0] + 1, len(face)) if representatives else 1
            face_grams.append((len(face) - len(dimensions), own, g_tt, multiplicity))
    return _batched_face_traces(full, errors, face_grams, sum(dimensions) + 1), condition


def _batched_face_traces(
    full: torch.Tensor,
    errors: torch.Tensor,
    face_grams: list[tuple[int, torch.Tensor, torch.Tensor, int]],
    levels: int,
) -> list[float]:
    """Contract the propagated errors with the full Gram matrix once per face dimension."""
    sums = [0.0] * levels
    for m in range(levels):
        blocks = [(columns, gram, count) for level, columns, gram, count in face_grams if level == m]
        if not blocks:
            continue
        propagated = errors[:, torch.cat([columns for columns, _, _ in blocks])]
        weighted = full @ propagated
        offset = 0
        for columns, gram, count in blocks:
            stop = offset + len(columns)
            trace = torch.linalg.solve(gram, propagated[:, offset:stop].T @ weighted[:, offset:stop]).trace().item()
            sums[m] += count * trace
            offset = stop
    return sums


def _shapes(dimensions: Sequence[int], m: int) -> list[tuple[int, ...]]:
    """Vertex counts per factor of the faces of dimension ``m``, in lexicographic order."""
    if len(dimensions) <= 1:
        return [(m + 1,)[: len(dimensions)]] if 0 <= m <= sum(dimensions) else []
    return [(s, *rest) for s in range(1, min(dimensions[0], m) + 2) for rest in _shapes(dimensions[1:], m - s + 1)]


def _n_faces(dimensions: Sequence[int], sizes: Sequence[int]) -> int:
    """The number of faces with ``sizes`` vertices per factor."""
    return math.prod(math.comb(a + 1, s) for a, s in zip(dimensions, sizes, strict=True))


def _sampled_shapes(dimensions: Sequence[int], degree: Sequence[int], m: int) -> list[tuple[int, ...]]:
    """Shapes of the faces of the ``m``-skeleton that receive its rows.

    These are the faces with interior controls (at most ``degree`` vertices in every factor), or every face of
    dimension ``m`` when none has interior controls. On a simplex, the faces of one dimension are all alike.
    """
    shapes = _shapes(dimensions, m)
    return [sizes for sizes in shapes if all(s <= d for s, d in zip(sizes, degree, strict=True))] or shapes


def _n_skeleton_faces(dimensions: Sequence[int], degree: Sequence[int], m: int) -> int:
    """The number of faces of the ``m``-skeleton that receive its rows."""
    return sum(_n_faces(dimensions, sizes) for sizes in _sampled_shapes(dimensions, degree, m))


def _float_weight(weight: float, name: str) -> float:
    """Convert real weights before tensor accumulation, retaining the distinction between zero and underflow."""
    message = f"{name} must contain finite nonnegative real weights representable in float64."
    if isinstance(weight, bool) or not isinstance(weight, numbers.Real) or weight < 0:
        raise ValueError(message)
    try:
        converted = float(weight)
    except OverflowError as error:
        raise ValueError(message) from error
    if not math.isfinite(converted) or converted < 0:
        raise ValueError(message)
    if weight > 0 and converted == 0:
        raise ValueError(f"{name} underflow: a positive weight is not representable in float64.")
    return converted


def _evaluation_probabilities(
    space: BezierSpace, weights: _CellWeights | None, name: str = "evaluation_weights"
) -> torch.Tensor:
    """Normalize chart evaluation weights, combining ID/handle aliases and rejecting invalid entries."""
    if weights is not None and not isinstance(weights, Mapping):
        raise ValueError(f"{name} must be a mapping of finite nonnegative real weights.")
    converted = None if weights is None else {cell: _float_weight(w, name) for cell, w in weights.items()}
    try:
        probability = _probabilities(space, converted)
    except ValueError as error:
        raise ValueError(str(error).replace("cell_weights", name)) from error
    if converted is not None and any(w > 0 and probability[space.cell_id(cell)] == 0 for cell, w in converted.items()):
        raise ValueError(f"{name} underflow: normalized positive weights are not representable in float64.")
    return probability


_ASSEMBLED_RISK_CONTROLS = 512
_ASSEMBLED_RISK_ENTRIES = 4_000_000


def _local_gram(cell: Cell) -> torch.Tensor:
    """Integrate products of local Bernstein basis functions under uniform evaluation."""
    indices = torch.tensor([sum(alpha, ()) for alpha in _indices(cell.dimensions, cell.degree)], dtype=torch.long)
    return (
        _face_gram(indices, indices, tuple(range(cell.width)), cell.dimensions, cell.degree)
        if cell.dimensions
        else torch.ones(1, 1, dtype=torch.float64)
    )


def _assembled_gram(cell: Cell, positions: dict[int, int]) -> torch.Tensor:
    """Scatter local moments, retaining cross terms of every repeated global control."""
    local = _local_gram(cell)
    columns = torch.tensor([positions[i] for i in cell.controls], dtype=torch.long)
    gram = torch.zeros(len(positions), len(positions), dtype=torch.float64)
    gram.index_put_((columns[:, None], columns[None, :]), local, accumulate=True)
    return gram


def _assembled_risk_system(
    space: BezierSpace, stages: Mapping[int, tuple[int, ...]], owners: dict[int, int], charts: Sequence[int]
) -> tuple[list[tuple[int, tuple[int, ...]]], dict[int, int], torch.Tensor, list[torch.Tensor], float]:
    """Build the unit triangular population system on the active fitting dependencies."""
    dependencies = _fitting_chart_dependencies(space.cells, owners, charts)
    cells = [space.cells[i] for i in dependencies]
    active_stages = sorted(
        (cid for cid in dependencies if cid in stages), key=lambda cid: (sum(space.cells[cid].dimensions), cid)
    )
    controls = sorted(control for cid in active_stages for control in stages[cid])
    positions = {control: i for i, control in enumerate(controls)}
    local_stages = [(cid, tuple(positions[i] for i in stages[cid])) for cid in active_stages]
    p = len(controls)
    if p > _ASSEMBLED_RISK_CONTROLS or sum(len(c.controls) ** 2 for c in cells) > _ASSEMBLED_RISK_ENTRIES:
        raise ValueError("assembled risk exceeds the dense limit (512 global controls or 4000000 local Gram entries).")
    width = max(cell.width for cell in cells)
    levels = max(sum(cell.dimensions) for cell in cells) + 1
    # Check local conditioning before allocating moment tables or dense matrices.
    try:
        condition = max(_gram_condition(cell.dimensions, cell.degree) for cell in cells)
    except OverflowError:
        condition = math.inf
    # A moment entry has relative error <= (2*width+2)*U; backward-stable local
    # solves/reductions add O(p*U), amplified by the local Gram condition number.
    # Dependencies span at most `levels` dimensions. The factor eight budgets
    # both moment/whitening paths, solve and trace rounding, and higher orders.
    scale = 8 * levels * (2 * width + p + 2) * _UNIT_ROUNDOFF
    if not scale * condition <= _RISK_RELATIVE_ERROR:
        raise ValueError("assembled risk is unreliable in float64: local Gram condition number is too large.")
    system = torch.eye(p, dtype=torch.float64)
    blocks = []
    for cid, proper in local_stages:
        gram = _assembled_gram(space.cells[cid], positions)
        h = gram[list(proper)][:, list(proper)]
        chol = torch.linalg.cholesky(h)
        system[list(proper)] = torch.cholesky_solve(gram[list(proper)], chol)
        # The proper block is mathematically the identity; assigning it exactly preserves unit triangularity.
        system[torch.tensor(proper)[:, None], torch.tensor(proper)[None, :]] = torch.eye(len(proper), dtype=torch.float64)
        blocks.append(chol)
    order = torch.tensor([i for _, proper in local_stages for i in proper], dtype=torch.long)
    ordered = system[order][:, order]
    inverse = torch.linalg.solve_triangular(ordered, torch.eye(p, dtype=torch.float64), upper=False, unitriangular=True)
    propagation = torch.empty_like(inverse)
    propagation[order[:, None], order[None, :]] = inverse
    if not torch.isfinite(propagation).all():
        raise ValueError("assembled risk is unreliable in float64: propagation is not finite.")
    propagation_condition = torch.linalg.cond(propagation).item()
    if not math.isfinite(propagation_condition):
        raise ValueError("assembled risk is unreliable in float64: propagation condition number is not finite.")
    # One propagation condition factor covers the unit triangular solve; a second
    # covers conversion of its normwise perturbation to the quadratic trace energy.
    # This is a conservative first-order reliability screen, not an all-degree certificate.
    amplification = max(1.0, propagation_condition)
    # Products overflow to infinity, which the screen below rejects.
    bound = scale * condition * amplification * amplification
    if not math.isfinite(bound) or bound > _RISK_RELATIVE_ERROR:
        raise ValueError("assembled risk is unreliable in float64: propagated roundoff exceeds 1e-6.")
    return local_stages, positions, propagation, blocks, bound


def _assembled_chart_trace(
    cell: Cell,
    positions: dict[int, int],
    stages: Sequence[tuple[int, tuple[int, ...]]],
    propagation: torch.Tensor,
    blocks: Sequence[torch.Tensor],
    stage_for_control: dict[int, int],
) -> torch.Tensor:
    root = torch.linalg.cholesky(_local_gram(cell)).T
    paths = propagation[[positions[i] for i in cell.controls]]
    reached = {stage_for_control[i] for i in paths.any(dim=0).nonzero().flatten().tolist()}
    traces = torch.zeros(len(stages), dtype=torch.float64)
    for stage in sorted(reached):
        _, proper = stages[stage]
        evaluated = root @ paths[:, list(proper)]
        whitened = torch.linalg.solve_triangular(blocks[stage], evaluated.T, upper=False)
        traces[stage] = whitened.square().sum()
    return traces


def _weight_assembled_trace(traces: torch.Tensor, weight: torch.Tensor | float) -> torch.Tensor:
    contribution = weight * traces
    if ((traces > 0) & (contribution < sys.float_info.min)).any():
        raise ValueError("assembled risk underflow: a positive trace has insufficient float64 relative precision.")
    return contribution


def _assembled_coefficients(space: BezierSpace, weights: torch.Tensor) -> dict[int, float]:
    """Evaluate the propagated cell traces as nonnegative squared norms under the chosen chart measure."""
    if ((weights > 0) & (weights < sys.float_info.min)).any():
        raise ValueError("assembled risk underflow: evaluation weights have insufficient float64 relative precision.")
    try:
        all_stages = dict(_skeleton_stages(space))
        owners = {control: cid for cid, proper in all_stages.items() for control in proper}
        charts = weights.nonzero().flatten().tolist()
        stages, positions, propagation, blocks, _ = _assembled_risk_system(space, all_stages, owners, charts)
        stage_for_control = {control: i for i, (_, proper) in enumerate(stages) for control in proper}
        traces = torch.zeros(len(stages), dtype=torch.float64)
        for cid in charts:
            unweighted = _assembled_chart_trace(space.cells[cid], positions, stages, propagation, blocks, stage_for_control)
            traces += _weight_assembled_trace(unweighted, weights[cid])
        if not torch.isfinite(traces).all():
            raise ValueError("assembled risk is not finite in float64.")
        result = dict.fromkeys(all_stages, 0.0)
        result.update((cid, value) for (cid, _), value in zip(stages, traces.tolist(), strict=True))
        return result
    except torch.linalg.LinAlgError as error:
        raise ValueError("assembled risk is unreliable in float64: a Gram factorization failed.") from error


def _incidence_factor_coefficients(n_factors: int, n_charts: int) -> Callable[[int, int], tuple[float, ...]]:
    @cache
    def factor_coefficients(a: int, d: int) -> tuple[float, ...]:
        """Bound compounded factor errors and positive chart accumulation before using incidence products."""
        n_controls = math.comb(a + d, d)
        try:
            condition = _gram_condition((a,), (d,))
        except OverflowError:
            condition = math.inf
        bound = ((a + 1) * (2 * (a + 1) + 2 + n_controls) * condition + n_controls) * _UNIT_ROUNDOFF
        # Factor relative errors add in products; four budgets the subsequent
        # divisions, products, positive reductions and higher-order terms.
        if 4 * (n_factors * bound + n_charts * _UNIT_ROUNDOFF) > _RISK_RELATIVE_ERROR:
            raise ValueError("incidence risk is unreliable in float64: factor roundoff exceeds 1e-6.")
        if n_controls > _ASSEMBLED_RISK_CONTROLS:
            raise ValueError("incidence risk exceeds the dense limit of 512 controls per simplex factor.")
        factor = BezierSpace.simplex(a, degree=d)
        return skeleton_risk_coefficients(factor)

    return factor_coefficients


def _cell_risk_coefficients(space: BezierSpace, weights: torch.Tensor) -> dict[int, float]:
    """Use proved closed forms when applicable; otherwise retain the dense identified-set algorithm."""
    if ((weights > 0) & (weights < sys.float_info.min)).any():
        raise ValueError("assembled risk underflow: evaluation weights have insufficient float64 relative precision.")
    active = weights.nonzero().flatten().tolist()
    factors = _incidence_factor_coefficients(max(len(space.cells[i].dimensions) for i in active), len(active))
    closed = _closed_risk_coefficients(space, weights, factors, _ASSEMBLED_RISK_ENTRIES)
    return _assembled_coefficients(space, weights) if closed is None else closed


@overload
def skeleton_risk_coefficients(  # noqa: D418 - numpydoc validates overload docstrings.
    space: BezierSpace,
    *,
    evaluation_weights: _CellWeights | None = None,
    allocation: Literal["dimension"] = "dimension",
) -> tuple[float, ...]:
    """Risk coefficients indexed by dimension.

    Parameters
    ----------
    space
        Compiled simploidal space.
    evaluation_weights
        Optional nonnegative chart weights for risk evaluation.
    allocation
        Select dimension-indexed results.

    Returns
    -------
    tuple of float
        Risk coefficients for the selected allocation.
    """
    ...


@overload
def skeleton_risk_coefficients(  # noqa: D418 - numpydoc validates overload docstrings.
    space: BezierSpace,
    *,
    evaluation_weights: _CellWeights | None = None,
    allocation: Literal["cell"],
) -> dict[int, float]:
    """Risk coefficients indexed by cell.

    Parameters
    ----------
    space
        Compiled simploidal space.
    evaluation_weights
        Optional nonnegative chart weights for risk evaluation.
    allocation
        Select cell-indexed results.

    Returns
    -------
    dict of int to float
        Risk coefficients for the selected allocation.
    """
    ...


def skeleton_risk_coefficients(
    space: BezierSpace,
    *,
    evaluation_weights: _CellWeights | None = None,
    allocation: Literal["dimension", "cell"] = "dimension",
) -> tuple[float, ...] | dict[int, float]:
    r"""Asymptotic risk coefficients of inductive skeleton fitting on a simploidal space.

    Inductive skeleton fitting estimates the controls interior to each face by
    least squares on that face's observations, holding the controls of lower
    faces at their estimates (see :func:`torch_bsf.fitting.fit_skeleton_regression`).
    With :math:`N^{(m)}` observations on the :math:`m`-skeleton, split equally
    among its faces and drawn uniformly on each, outputs of dimension :math:`L`
    and independent noise of variance :math:`\sigma^2`, the mean integrated
    squared error over the uniform domain satisfies

    .. math:: R = \sigma^2 L \sum_{m} a_m / N^{(m)} + o(1 / N).

    Coefficient ``m`` is :math:`a_m`. It is zero for skeletons whose faces
    have no interior controls (on a simplex, :math:`m \geq` degree). This
    extends the numerical tables of Tanaka et al. (AAAI 2020) to every
    dimension and degree.

    On a simploid, a product of simplices, a face is a product of one face per
    factor and the :math:`m`-skeleton consists of the faces of dimension
    :math:`m`. A face has interior controls when no factor has more vertices
    than its degree, and the :math:`N^{(m)}` observations are split equally
    among the faces of dimension :math:`m` with interior controls, as
    :func:`sample_skeleton` does with ``allocation="dimension"``. Observations and the error are uniform on
    the product.

    Parameters
    ----------
    space
        A simplex, simploid or assembled set with positive degrees in positive-dimensional factors.

    evaluation_weights
        Nonnegative chart weights by cell ID or builder handle, normalized to a
        probability measure; omitted cells have zero weight. Defaults to equal
        weights on maximal cells. ID/handle aliases add. Unknown cells, nonfinite
        or negative weights and a nonfinite or zero total are rejected.
    allocation
        ``"dimension"`` returns the usual tuple; ``"cell"`` returns a dictionary
        of active cell IDs to coefficients and requires addressable faces via
        ``BezierSpace.on_set`` (or a zero-dimensional space).

    Returns
    -------
    tuple of float or dict of int to float
        :math:`a_0, \dots, a_n` for a domain of dimension :math:`n`, which is
        :math:`M - 1` for a simplex with :math:`M` vertices.

    Raises
    ------
    TypeError
        If ``space`` is not a :class:`~torch_bsf.BezierSpace`.
    ValueError
        If a positive-dimensional factor has degree zero, weights are invalid,
        numerical reliability checks fail, or a computation limit is exceeded.
        For the original bare simplex algorithm, the largest accepted degree
        falls with the dimension: 14 for 2
        vertices, 12 for 3, 11 for 4, 9 for 5, 8 for 6 and 7, and 7 for 8. On
        a bare simploid, the condition number of the Gram matrix on the whole
        simploid is the product of those of its factors' Gram matrices, so it
        also grows with the number of factors: 12 segments of degree 1 are
        rejected.

    Notes
    -----
    On an assembled set, cell coefficients satisfy ``risk = sum(c_s / q_s)``
    up to the common noise/output/budget factor. Dimension coefficients are
    ``a_m = K_m * sum(c_s for dim(s) == m)``. The evaluator is independent of
    sampling allocation and may include lower cells. The model must be correctly
    specified, with independent homoscedastic noise, uniform within-cell designs
    and unregularized least squares. Graphs, linear factor degrees and regular
    complexes use the closed graph, corner-collision and weighted-incidence
    formulas, without global dense matrices. Incidences retain conditioned
    factor computations with at most 512 controls per factor. Nonlinear
    identified sets retain dense propagation, limited to 512 global controls
    and 4,000,000 local Gram entries, with local/propagated conditioning checks. Unrepresentable
    positive weights and subnormal weighted risk contributions raise a numerical
    reliability error instead of being classified as mathematical zeros. Zero coefficients
    do not remove active cells from the estimator. See :ref:`skeleton-risk-assembled`.

    On a face of a single simploid, the Gram matrices and the propagated errors are
    Kronecker products of those of its factor faces, so a face's trace
    :math:`\mathrm{tr}(G^I_{TT}{}^{-1} E_I^\top G E_I)` is the product of
    theirs. The coefficients are therefore computed factor by factor:
    :math:`a_m = K_m\, [x^m] \prod_j p_j(x)`, where :math:`K_m` is the number of
    faces of dimension :math:`m` with interior controls and the coefficient of
    :math:`x^s` in :math:`p_j` sums the traces of the :math:`s`-faces of factor
    :math:`j` on that simplex. Vertex permutation symmetry permits one
    representative noise source per face dimension, propagated to all controls.
    Matrix products are batched by dimension and propagation uses only noises
    in each face closure. The dense Gram matrix still needs quadratic memory
    in a factor's :math:`\binom{D + k}{D}` controls. At fixed degree, its
    construction and the trace contractions take quadratic rather than cubic
    time in that count, apart from the coordinate and face bookkeeping.
    The number of controls of the product does not enter these matrices.

    A simplex is its own only factor. The condition number of a
    factor's Gram matrix is :math:`\binom{2D + k}{D}` in closed form, so a
    space that the conditioning check rejects is rejected before anything of
    the size of a factor is allocated. Accepted wide simplices remain costly:
    the widest ones, such as :math:`M = 22` vertices (:math:`k = 21`) at
    degree 4 with 12650 controls, still need a dense float64 Gram matrix of
    1.3 GB and similarly sized temporaries during its construction. If an allocation fails, PyTorch raises ``RuntimeError``; on
    systems that overcommit memory, such as Linux by default, the process may
    be terminated instead.

    Examples
    --------
    >>> from torch_bsf import BezierSpace
    >>> from torch_bsf.sampling import skeleton_risk_coefficients
    >>> [round(a, 4) for a in skeleton_risk_coefficients(BezierSpace.simplex(2, degree=3))]
    [0.1464, 3.5357, 1.0]
    """
    single = _single_skeleton(space)
    _choice(allocation, "allocation", ("dimension", "cell"))
    weights = _evaluation_probabilities(space, evaluation_weights)
    if not single or allocation == "cell":
        coefficients = _cell_risk_coefficients(space, weights)
        if allocation == "cell":
            return coefficients
        levels = max(sum(c.dimensions) for c in space.cells) + 1
        groups = [[v for cid, v in coefficients.items() if sum(space.cells[cid].dimensions) == m] for m in range(levels)]
        return tuple(len(values) * math.fsum(values) for values in groups)
    cell = _skeleton_cell(space)
    dimensions, degree = cell.dimensions, cell.degree
    # The trace of a product face factors, so the sum by total dimension is
    # the convolution of the factor trace sums.
    trace_sums = [1.0]
    for sums in _single_factor_trace_sums(cell, space.n_controls):
        trace_sums = np.convolve(trace_sums, sums).tolist()
    # The N^(m) rows are split equally among the K_m faces of dimension m with interior controls, so n_I = N^(m) / K_m
    # and a_m is K_m times the sum of the traces. Levels without interior controls have no traces; skipping them also
    # skips the count of all their faces, which exceeds float64 on wide simplices of degree 1.
    return tuple(_n_skeleton_faces(dimensions, degree, m) * t if t else 0.0 for m, t in enumerate(trace_sums))


def _single_factor_trace_sums(cell: Cell, n_controls: int) -> list[list[float]]:
    """Compute the factor trace sums after the existing single-cell reliability checks."""
    dimensions, degree = cell.dimensions, cell.degree
    width, levels = cell.width, sum(dimensions) + 1

    def check(kappa: float) -> None:
        """Reject condition numbers exceeding the float64 relative-error budget.

        Parameters
        ----------
        kappa : float
            Largest Gram-matrix condition number encountered so far.
        """
        # Bernstein Gram matrices are ill-conditioned in the degree. Their entries have relative errors of at most
        # (2 * width + 2) * U. To first order, each of the at most ``levels`` face dimensions of solves then adds
        # (2 * width + 2 + n) * kappa * U relative error (entry perturbation plus backward-stable elimination),
        # and the final traces add n * U, kappa being the largest condition number of the Gram matrices.
        # On a simplex, this is the computation below. On K >= 2 factors, the computation runs on each factor, which
        # has at most as many face dimensions, coordinates and controls as the product and condition numbers of at
        # most kappa / 3 ** (K - 1), since every factor's Gram matrix has a condition number of at least
        # C(2 + a, 1) >= 3. The relative errors of the K factor traces of a face then add up to at most
        # K / 3 ** (K - 1) <= 2 / 3 of the first term, and the other third covers the roundings of the sums over
        # faces and of the products of factor traces.
        bound = (levels * (2 * width + 2 + n_controls) * kappa + n_controls) * _UNIT_ROUNDOFF
        if not bound <= _RISK_RELATIVE_ERROR:
            raise ValueError(f"degree is too large for the risk coefficients in float64 (condition number {kappa:.1e}).")

    # Reject hopeless spaces (high degrees, or many factors on a simploid) before anything of the size of a factor is
    # allocated: the largest denominator must fit in float64, which also bounds the closed form of _gram_condition;
    # the small Gram block of the controls interior to one edge of the factor of highest degree, among those whose
    # largest condition number enters the bound, must already pass it; and so must the Gram matrix on the whole
    # simploid, whose condition number has a closed form (see _gram_condition) that grows with the number of factors.
    # In exact arithmetic, the edge block passes whenever the closed form does (see the check after the computation);
    # it is checked first so that a space rejected at a high degree reports the condition number of that block.
    factors = list(zip(dimensions, degree, strict=True))
    if math.prod(math.comb(2 * d, d) * math.comb(2 * d + a, a) for a, d in factors) > sys.float_info.max:
        check(math.inf)
    top = max(degree)
    if top >= 2:
        edge = torch.tensor([[j, top - j] for j in range(1, top)], dtype=torch.long)
        check(torch.linalg.cond(_face_gram(edge, edge, (0, 1), (1,), (top,))).item())
    full_condition = _gram_condition(dimensions, degree)
    check(full_condition)
    # On a face I = I_1 x ... x I_K, the Gram matrices under the uniform distribution and the errors that eta_I passes
    # on (fixed by the orthogonality of the error on every larger face to its interior controls) are, up to the
    # order of the controls, Kronecker products of those of the factor faces I_j on their simplices. The face has
    # interior controls exactly when every I_j does, and its trace and the condition number of its block G_TT are the
    # products of theirs. The sum of the traces of the faces of dimension m is then the coefficient of x^m in the
    # product of the factors' polynomials of trace sums by face dimension.
    trace_sums, block_condition = [], 1.0
    for a, d in factors:
        sums, condition = _face_trace_sums((a,), (d,))
        trace_sums.append(sums)
        block_condition *= condition
    # In exact arithmetic, each block G_TT is a principal submatrix of the Gram matrix on its face and no worse
    # conditioned (Cauchy interlacing), and the closed form of _gram_condition grows with the face's dimension in every
    # factor, so no block is worse conditioned than the Gram matrix on the whole simploid; this check guards rounding.
    check(max(full_condition, block_condition))
    return trace_sums


def skeleton_finite_sample_risk(
    space: BezierSpace, points: Points, *, evaluation_weights: _CellWeights | None = None
) -> float:
    r"""Compute the conditional prediction risk of unweighted skeleton regression.

    Assume a correctly specified model and independent, mean-zero observation
    errors with common output covariance :math:`\Sigma`. The result is the
    integrated squared error against the noiseless model, averaged over noise
    conditional on the supplied points and normalized by
    :math:`\operatorname{tr}(\Sigma)`. It applies to the default dense solver
    of :func:`~torch_bsf.fitting.fit_skeleton_regression` on full-rank designs.

    Parameters
    ----------
    space
        Single simplex, simploid, or assembled Bézier space of positive degree.
    points
        Realized parameter coordinates with one row per observation.
    evaluation_weights
        Relative evaluation mass by compiled cell ID or handle. Each cell is
        evaluated uniformly. The default gives equal mass to maximal cells.

    Returns
    -------
    float
        Conditional risk per unit of total output noise variance.

    Raises
    ------
    TypeError
        If points is not a Points instance.
    ValueError
        If a fitted face or cell has a rank-deficient design, evaluation
        weights are invalid, or the risk cannot be computed in float64.
    """
    if not isinstance(points, Points):
        raise TypeError("points must be Points.")
    space.validate(points)
    stages: list[tuple[tuple[int, ...] | int, list[int], torch.Tensor]]
    if _single_skeleton(space):
        stages = list(_bare_skeleton_stages(_skeleton_cell(space), points))
    else:
        _, groups = _skeleton_observations(space, points)
        empty = torch.empty(0, dtype=torch.long)
        stages = [(cid, list(proper), groups.get(cid, empty)) for cid, proper in _skeleton_stages(space)]
    weights = _evaluation_probabilities(space, evaluation_weights)
    basis = space.basis(Points(points.parameters.detach(), points.cell_ids).to())
    wide = basis.points
    root = torch.zeros(space.n_controls, space.n_controls, dtype=torch.float64)
    try:
        for face, free, rows in stages:
            local_points = Points._trusted(wide.parameters[rows], wide.cell_ids[rows])
            design = basis._take(rows, local_points).to_dense()
            proper_design = design[:, free]
            u, singular, vh = torch.linalg.svd(proper_design, full_matrices=False)
            relative_cutoff = torch.finfo(root.dtype).eps * max(proper_design.shape)
            if len(singular) != len(free) or singular[-1] <= relative_cutoff * singular[0]:
                raise ValueError(f"rank-deficient design at skeleton face or cell {face}.")
            innovation = vh.T / singular
            # Each row group has independent noise. U.T maps its noise to a
            # proper-control-sized innovation with the same covariance.
            root[free] = -(innovation @ (u.T @ design)) @ root
            root[torch.tensor(free)[:, None], free] = innovation
        risk = torch.zeros((), dtype=torch.float64)
        for cid, weight in enumerate(weights):
            if weight:
                cell = space.cells[cid]
                gram_factor = torch.linalg.cholesky(_local_gram(cell)).T
                risk += (weight.sqrt() * (gram_factor @ root[list(cell.controls)])).square().sum()
    except torch.linalg.LinAlgError as error:
        raise ValueError("finite sample risk is unreliable in float64: a matrix factorization failed.") from error
    if not torch.isfinite(risk):
        raise ValueError("finite sample risk is not finite in float64.")
    return risk.item()


def _product_face_labels(
    active: Sequence[int], labels: Sequence[Sequence[Sequence[int]]] | None
) -> list[tuple[tuple[int, ...], ...]]:
    """Resolve a common integer label space for the active factor dimensions."""
    if labels is None:
        return [tuple((r,) for r in range(size)) for size in active]
    if len(labels) != len(active) or any(len(levels) != n for levels, n in zip(labels, active, strict=True)):
        raise ValueError("labels must provide one vector per active dimension of each factor.")
    if any(isinstance(x, bool) or not isinstance(x, numbers.Integral) for levels in labels for v in levels for x in v):
        raise ValueError("label coordinates must be integers.")
    if len({len(v) for levels in labels for v in levels}) > 1:
        raise ValueError("label vectors must have the same length.")
    return [tuple(tuple(int(x) for x in v) for v in levels) for levels in labels]


def _simplex_product_parameters(factors: Sequence[BezierSpace]) -> list[tuple[int, int]]:
    """Validate the independent simplex factors of an unglued product."""
    parameters = []
    for factor in factors:
        if not _single_skeleton(factor) or len(factor.cells[0].dimensions) != 1:
            raise ValueError("product risk requires standalone positive-dimensional simplex factors.")
        cell = factor.cells[0]
        if len(cell.controls) != factor.n_controls or len(set(cell.controls)) != factor.n_controls:
            raise ValueError("simplex factors must use every control exactly once.")
        parameters.append((cell.dimensions[0], cell.degree[0]))
    return parameters


def _factor_counted_coefficients(factor: BezierSpace, parameter: tuple[int, int]) -> list[tuple[int, float]]:
    """Return each active face count and the corresponding dimension risk coefficient."""
    dimension, degree = parameter
    coefficients = skeleton_risk_coefficients(factor)
    return [(math.comb(dimension + 1, m + 1), coefficients[m]) for m in range(min(dimension, degree - 1) + 1)]


def _log_sum(log_terms: Sequence[float]) -> float:
    """Take the log of a positive sum from logs of its terms."""
    largest = max(log_terms)
    return largest + math.log(math.fsum(math.exp(value - largest) for value in log_terms))


def _recurrence_coefficients(denominator: Sequence[int], numerator: Sequence[int], initial: int, degree: int) -> Iterator[int]:
    """Generate coefficients for A G' = B G, given A, B and G(0)."""
    previous = deque([initial], maxlen=max(1, len(denominator) - 1))
    yield initial
    for index in range(1, degree + 1):
        value = sum(
            (numerator[j - 1] - (index - j) * denominator[j]) * earlier
            for j, earlier in enumerate(reversed(previous), start=1)
        )
        coefficient = value // (index * denominator[0])
        yield coefficient
        previous.append(coefficient)


def _powered_coefficients(coefficients: Sequence[int], repeats: int) -> Iterator[int]:
    """Generate coefficients of a power of a polynomial with positive constant term."""
    # F G' = repeats F' G for G = F**repeats.
    derivative = [repeats * i * value for i, value in enumerate(coefficients) if i]
    return _recurrence_coefficients(coefficients, derivative, coefficients[0] ** repeats, (len(coefficients) - 1) * repeats)


def _log_integer_ratio(numerator: int, denominator: int) -> float:
    """Reduce a positive ratio to one binary bin before evaluating its logarithm."""
    exponent = numerator.bit_length() - denominator.bit_length()
    if exponent < 0:
        numerator <<= -exponent
    else:
        denominator <<= exponent
    return exponent * math.log(2) + math.log1p((numerator - denominator) / denominator)


def _repeated_dimension_log_risk_ratio(factor: BezierSpace, key: tuple[int, int], repeats: int) -> float:
    """Evaluate total-dimension labels on copies of one simplex factor."""
    profile = _factor_counted_coefficients(factor, key)
    if any(not math.isfinite(coefficient) or coefficient <= 0 for _, coefficient in profile):
        raise ValueError("factor risk coefficients must be finite and positive.")
    if len(profile) <= 2:
        # The total dimension determines all factor-dimension counts.
        return repeats * (_unrestricted_factor_log_risk(profile) - math.log(factor.n_controls))
    counts = [n for n, _ in profile]
    traces = [Fraction(coefficient) / n for n, coefficient in profile]
    scale = math.lcm(*(trace.denominator for trace in traces))
    trace_numerators = [trace.numerator * (scale // trace.denominator) for trace in traces]
    benchmark = (scale * factor.n_controls) ** repeats
    log_roots = [
        0.5 * _log_integer_ratio(count * trace, benchmark)
        for count, trace in zip(
            _powered_coefficients(counts, repeats), _powered_coefficients(trace_numerators, repeats), strict=True
        )
    ]
    return 2 * _log_sum(log_roots)


def skeleton_product_log_risk_ratio(
    factors: Sequence[BezierSpace],
    *,
    labels: Sequence[Sequence[Sequence[int]]] | None = None,
) -> float:
    r"""Compare optimal grouped skeleton risk to all-at-once risk on a product.

    Parameters
    ----------
    factors
        Standalone, positive-dimensional simplex spaces of positive degree.
        Uniform evaluation on their unglued product is assumed.
    labels
        For each factor with dimension :math:`a` and degree :math:`D`,
        one integer vector for each active face dimension
        :math:`0,\ldots,\min(a,D-1)` in that order. All vectors must have
        the same length. Product faces with the same vector sum receive
        equal sampling shares. The default one-coordinate label is the
        face dimension in each factor, giving total-dimension allocation.

    Returns
    -------
    float
        Natural logarithm of the minimum normalized grouped skeleton risk
        divided by the normalized risk of uniform all-at-once fitting.
        A negative value favors skeleton fitting when its magnitude
        exceeds the numerical uncertainty.

    Raises
    ------
    TypeError
        If a factor is not a BezierSpace.
    ValueError
        If a factor is not a standalone simplex of positive dimension and
        degree with independent controls, its risk coefficients cannot be
        computed reliably, or the labels do not match the active dimensions.

    See Also
    --------
    skeleton_risk_coefficients : Asymptotic risk coefficients for a compiled space.

    Notes
    -----
    Face counts and trace sums convolve over the additive labels. The
    calculation forms no product control or face arrays. It accumulates
    exact integer counts and logarithmic trace sums by group. The number
    of distinct label sums governs the size of the intermediate tables.
    With default labels and repeated identical simplex shapes, a
    coefficient recurrence evaluates counts and trace sums.

    Examples
    --------
    >>> from torch_bsf import BezierSpace
    >>> from torch_bsf.sampling import skeleton_product_log_risk_ratio
    >>> segment = BezierSpace.simplex(1, degree=2)
    >>> round(skeleton_product_log_risk_ratio((segment,) * 100), 4)
    -2.9012
    """
    parameters = _simplex_product_parameters(factors)
    if labels is None and len(parameters) >= 4 and len(set(parameters)) == 1:
        return _repeated_dimension_log_risk_ratio(factors[0], parameters[0], len(parameters))
    vectors = _product_face_labels([min(dim, degree - 1) + 1 for dim, degree in parameters], labels)
    width = len(vectors[0][0]) if vectors else 0
    groups: dict[tuple[int, ...], tuple[int, float]] = {(0,) * width: (1, 0.0)}
    cache: dict[tuple[int, int], list[tuple[int, float]]] = {}
    for factor, key, levels in zip(factors, parameters, vectors, strict=True):
        if key not in cache:
            log_controls = math.log(factor.n_controls)
            cache[key] = [(n, math.log(c) - math.log(n) - log_controls) for n, c in _factor_counted_coefficients(factor, key)]
        updated: dict[tuple[int, ...], tuple[int, float]] = {}
        for label, (count, log_trace_sum) in groups.items():
            for vector, (n, log_trace) in zip(levels, cache[key], strict=True):
                group = tuple(x + y for x, y in zip(label, vector, strict=True))
                prior_count, prior_log = updated.get(group, (0, -math.inf))
                term = log_trace_sum + log_trace
                log_total = max(prior_log, term) + math.log1p(math.exp(-abs(prior_log - term)))
                updated[group] = (prior_count + count * n, log_total)
        groups = updated

    roots = [0.5 * (math.log(count) + log_trace_sum) for count, log_trace_sum in groups.values()]
    return 2 * _log_sum(roots)


def optimal_skeleton_ratio(
    space: BezierSpace,
    *,
    evaluation_weights: _CellWeights | None = None,
    allocation: Literal["auto", "dimension", "cell"] = "auto",
) -> SkeletonAllocation:
    r"""Choose a skeleton allocation, preferring the individual-cell asymptotic optimum.

    Parameters
    ----------
    space
        Compiled simplex, simploid or assembled domain with positive factor degrees.
    evaluation_weights
        Risk measure, normalized independently of sampling shares as in
        :func:`skeleton_risk_coefficients`.
    allocation
        ``"auto"`` prefers cell shares proportional to ``sqrt(c_s)``. It selects
        equal-within-dimension shares only when zero-risk active cells prevent
        a cell minimum but every active dimension has positive coefficient.
        Bare simplex/simploid constructors directly use their original fast
        dimension path. ``"cell"`` and ``"dimension"`` select a strict method
        without fallback. Cell mode requires addressable faces via ``on_set``.

    Returns
    -------
    SkeletonAllocation
        One stable result type for every strategy. Inspect ``strategy`` and
        ``fallback_reason``; pass the whole result as ``sample_skeleton``'s
        ``allocation`` argument to preserve within-dimension fractions and
        the corresponding rounding rule. ``ratio`` gives dimension totals;
        ``cell_weights`` gives active-cell fractions on addressable spaces.

    Raises
    ------
    TypeError
        If ``space`` is not a BezierSpace.
    ValueError
        For invalid inputs, unreliable numerical evaluation, work-limit errors,
        or a zero coefficient in an active dimension. Strict cell allocation
        also rejects zero-coefficient active cells. Zero-coefficient cases
        describe a mathematical infimum, not an attained positive-allocation optimum.
        Numerical and input errors never trigger fallback.

    Examples
    --------
    >>> from torch_bsf import BezierSpace, SimploidalSet
    >>> from torch_bsf.sampling import optimal_skeleton_ratio, sample_skeleton
    >>> domain = SimploidalSet()
    >>> _ = domain.add_simplex(1)
    >>> space = BezierSpace.on_set(domain, degree=2)
    >>> plan = optimal_skeleton_ratio(space)
    >>> plan.strategy, plan.fallback_reason
    ('cell', None)
    >>> [round(r, 4) for r in plan.ratio]
    [0.4142, 0.5858]
    >>> len(sample_skeleton(space, 8, allocation=plan, seed=0))
    8
    """
    single = _single_skeleton(space)
    _choice(allocation, "allocation", ("auto", "dimension", "cell"))
    if single and allocation != "cell":
        coefficients = skeleton_risk_coefficients(space, evaluation_weights=evaluation_weights)
        roots = [math.sqrt(a) for a in coefficients]
        ratio = tuple(r / sum(roots) for r in roots)
        return SkeletonAllocation(space, "dimension", ratio, {}, "single_cell_fast_path" if allocation == "auto" else None)
    cells = skeleton_risk_coefficients(space, evaluation_weights=evaluation_weights, allocation="cell")
    stages = list(cells)
    levels = max(sum(cell.dimensions) for cell in space.cells) + 1
    groups = [[cid for cid in stages if sum(space.cells[cid].dimensions) == m] for m in range(levels)]
    grouped = [len(group) * math.fsum(cells[cid] for cid in group) for group in groups]
    zero_cells = any(c <= 0 for c in cells.values())
    if allocation == "cell" and zero_cells:
        raise ValueError(
            "zero-risk active cells have only an infimum under positive allocation; pass cell_weights explicitly."
        )
    if allocation != "dimension" and not zero_cells:
        roots_by_cell = {cid: math.sqrt(c) for cid, c in cells.items()}
        total = math.fsum(roots_by_cell.values())
        shares = {cid: root / total for cid, root in roots_by_cell.items()}
        ratio = tuple(math.fsum(shares[cid] for cid in group) for group in groups)
        return SkeletonAllocation(space, "cell", ratio, shares)
    if any(group and coefficient <= 0 for group, coefficient in zip(groups, grouped, strict=True)):
        raise ValueError("zero-risk active groups have only an infimum under positive allocation; pass ratio explicitly.")
    roots = [math.sqrt(a) for a in grouped]
    ratio = tuple(root / math.fsum(roots) for root in roots)
    shares = {cid: ratio[m] / len(group) for m, group in enumerate(groups) for cid in group}
    return SkeletonAllocation(space, "dimension", ratio, shares, "zero_cell_coefficients" if allocation == "auto" else None)


def optimal_grouped_skeleton_weights(
    space: BezierSpace,
    groups: Sequence[Sequence[int | Simploid]],
    *,
    evaluation_weights: _CellWeights | None = None,
) -> dict[int, float]:
    r"""Find optimal asymptotic cell shares constrained to be equal within groups.

    Parameters
    ----------
    space
        Domain with addressable cells created by :meth:`~BezierSpace.on_set`.
    groups
        Partition of the cells with proper controls. Each group must be
        nonempty. Cells may be compiled IDs or original builder handles.
    evaluation_weights
        Risk measure, normalized independently of the sample shares as in
        :func:`skeleton_risk_coefficients`.

    Returns
    -------
    dict[int, float]
        Sample shares by active cell ID. Pass these as ``cell_weights`` to
        :func:`sample_skeleton`.

    Raises
    ------
    TypeError
        If ``space`` is not a BezierSpace.
    ValueError
        If the groups do not partition the active cells, if a group has
        zero risk, or if the input or risk calculation is invalid.

    See Also
    --------
    optimal_skeleton_ratio : Optimize cell or total-dimension shares.
    skeleton_risk_coefficients : Compute the underlying asymptotic coefficients.

    Notes
    -----
    If ``c_s`` is the risk coefficient for a cell in group ``g``, the
    coefficient of the group's total share is
    :math:`|g|\sum_{s\in g}c_s`. The group shares are proportional to the
    square roots of those coefficients. A zero-risk cell is allowed in a
    group with positive risk. A zero-risk group has an infimum as its share
    tends to zero, with no attained optimum among positive shares.

    Examples
    --------
    >>> from torch_bsf import BezierSpace, SimploidalSet
    >>> from torch_bsf.sampling import optimal_grouped_skeleton_weights
    >>> domain = SimploidalSet()
    >>> _ = domain.add_simplex(1)
    >>> space = BezierSpace.on_set(domain, degree=2)
    >>> shares = optimal_grouped_skeleton_weights(space, [list(range(space.n_cells))])
    >>> [round(share, 3) for share in shares.values()]
    [0.333, 0.333, 0.333]
    """
    coefficients = skeleton_risk_coefficients(space, evaluation_weights=evaluation_weights, allocation="cell")
    cell_groups: list[tuple[int, ...]] = []
    seen: set[int] = set()
    for group in groups:
        ids = tuple(space.cell_id(cell) for cell in group)
        if not ids:
            raise ValueError("skeleton cell groups must be nonempty.")
        for cid in ids:
            if cid not in coefficients:
                raise ValueError("skeleton cell groups may contain only cells with proper controls.")
            if cid in seen:
                raise ValueError("each active cell must occur in only one group and only once.")
            seen.add(cid)
        cell_groups.append(ids)
    if seen != coefficients.keys():
        raise ValueError("skeleton cell groups must cover every cell with proper controls.")

    return _equal_group_weights(coefficients, cell_groups)


def _equal_group_weights(coefficients: Mapping[int, float], groups: Sequence[tuple[int, ...]]) -> dict[int, float]:
    """Optimize group shares for a validated partition of the active cells."""
    roots = [math.sqrt(len(group)) * math.hypot(*(math.sqrt(coefficients[cid]) for cid in group)) for group in groups]
    if any(root == 0 for root in roots):
        raise ValueError("zero-risk active groups have only an infimum under positive allocation.")
    total = math.fsum(roots)
    return {cid: root / total / len(group) for group, root in zip(groups, roots, strict=True) for cid in group}


def _trace_partition_row(previous: list[int], groups: int, cost: Callable[[int, int], int]) -> list[int]:
    """Compute one prefix-cost row using monotone optimal split indices."""
    width = len(previous) - 1
    row = [0] * len(previous)
    pending = [(0, width, 0, width)]
    while pending:
        first, last, low, high = pending.pop()
        if first > last:
            continue
        middle = (first + last) // 2
        value, split = min((previous[i] + cost(groups - 1 + i, groups + middle), i) for i in range(low, min(high, middle) + 1))
        row[middle] = value
        pending.append((middle + 1, last, split, high))
        pending.append((first, middle - 1, low, split))
    return row


def _trace_prefix_costs(groups: int, extra: int, cost: Callable[[int, int], int]) -> list[int]:
    """Keep only the current costs for prefixes of lengths groups through groups + extra."""
    row = [cost(0, end) for end in range(1, extra + 2)]
    for level in range(2, groups + 1):
        row = _trace_partition_row(row, level, cost)
    return row


def _trace_intervals(classes: Sequence[tuple[int, float | Fraction]], groups: int) -> list[tuple[int, int]]:
    """Find minimum-cost intervals of sorted dyadic traces with their multiplicities."""
    # Exact binary prefix sums avoid cancellation when a split leaves a tiny trace sum.
    ratios = [value.as_integer_ratio() for _, value in classes]
    denominator_power = max(denominator.bit_length() - 1 for _, denominator in ratios)
    counts = [0]
    traces = [0]
    for (count, _), (numerator, denominator) in zip(classes, ratios, strict=True):
        counts.append(counts[-1] + count)
        traces.append(traces[-1] + (count * numerator << (denominator_power - (denominator.bit_length() - 1))))

    # Reserve bits for squared differences of nearby traces and for summing the group costs.
    root_bits = 2 * sys.float_info.mant_dig + 16 + 2 * counts[-1].bit_length()

    def cost(left: int, right: int) -> int:
        radicand = (counts[right] - counts[left]) * (traces[right] - traces[left])
        # Compare fixed-point root sums so a large interval cannot erase a small cost difference.
        return math.isqrt(radicand << (2 * root_bits))

    intervals: list[tuple[int, int]] = []
    if groups == len(classes) - 1:
        # Every candidate differs from the full partition by one adjacent pair.
        # Prefer the rightmost pair on ties, as with the leftmost middle boundary below.
        singletons = (cost(i, i + 1) for i in range(len(classes)))
        _, negative_left = min((cost(i, i + 2) - left - right, -i) for i, (left, right) in enumerate(pairwise(singletons)))
        left = -negative_left
        intervals.extend((i, i + 1) for i in range(left))
        intervals.append((left, left + 2))
        intervals.extend((i, i + 1) for i in range(left + 2, len(classes)))
        return intervals

    def middle_boundary(left: int, right: int, first: int, second: int) -> int:
        # Release the cost rows before recursing into the two sides.
        extra = right - left - first - second
        forward = _trace_prefix_costs(first, extra, lambda a, b: cost(left + a, left + b))
        backward = _trace_prefix_costs(second, extra, lambda a, b: cost(right - b, right - a))
        return left + first + min(range(extra + 1), key=lambda i: forward[i] + backward[extra - i])

    pending = [(0, len(classes), groups)]
    while pending:
        left, right, group_count = pending.pop()
        if group_count == 1:
            intervals.append((left, right))
            continue
        if right - left == group_count:
            intervals.extend((index, index + 1) for index in range(left, right))
            continue

        # Find the middle boundary from forward and reversed costs without a full split history.
        first = group_count // 2
        middle = middle_boundary(left, right, first, group_count - first)
        pending.append((middle, right, group_count - first))
        pending.append((left, middle, first))
    return intervals


_PRODUCT_TRACE_TABLE_BYTES = 64 * 1024**2
_PRODUCT_TRACE_TABLE_ERROR = "Exact product trace table exceeds the memory limit."
_PRODUCT_PARTITION_WORK = 2**34
_PAIR_LIST_ENTRY_BYTES = sys.getsizeof((None, None)) + 2 * (sys.getsizeof([None]) - sys.getsizeof([]))
_TraceProfile = tuple[dict[Fraction, int], int, int, int]
_BinaryTraceBlocks = dict[tuple[Fraction, Fraction], list[_TraceProfile]]
_TraceHistogram = dict[Fraction, int]


def _trace_entry_bytes(trace_bits: int, count_bits: int) -> int:
    """Estimate the maximum bytes per histogram entry, including container overhead."""
    digits = sum((bits + sys.int_info.bits_per_digit - 1) // sys.int_info.bits_per_digit for bits in (trace_bits, count_bits))
    return 160 + digits * sys.int_info.sizeof_digit


def _repeat_trace_counts(profile: dict[Fraction, int], repeats: int, limit: int) -> dict[Fraction, int]:
    """Accumulate trace products over the histograms of one repeated factor."""
    # For positive traces, log turns multiplication into addition of ordered sets.
    if repeats * (len(profile) - 1) + 1 > limit:
        raise ValueError(_PRODUCT_TRACE_TABLE_ERROR)
    if repeats == 1:
        return profile
    entries = list(profile.items())
    last_trace, last_count = entries[-1]
    last_powers = [(Fraction(1), 1)]
    for _ in range(repeats):
        trace, count = last_powers[-1]
        last_powers.append((trace * last_trace, count * last_count))
    counts: dict[Fraction, int] = {}

    def choices(level: int, remaining: int, trace: Fraction, count: int) -> Iterator[tuple[int, int, Fraction, int]]:
        next_trace, next_count = entries[level]
        trace_power = Fraction(1)
        # For j factors in this class the multiplicity is binom(remaining, j) * next_count**j.
        multiplier = 1
        for j in range(remaining + 1):
            yield level + 1, remaining - j, trace * trace_power, count * multiplier
            trace_power *= next_trace
            multiplier = multiplier * (remaining - j) * next_count // (j + 1)

    pending: list[Iterator[tuple[int, int, Fraction, int]]] = [iter([(0, repeats, Fraction(1), 1)])]
    while pending:
        state = next(pending[-1], None)
        if state is None:
            pending.pop()
            continue
        level, remaining, trace, count = state
        if level < len(entries) - 1:
            pending.append(choices(level, remaining, trace, count))
            continue
        trace_power, count_power = last_powers[remaining]
        key = trace * trace_power
        counts[key] = counts.get(key, 0) + count * count_power
        if len(counts) > limit:
            raise ValueError(_PRODUCT_TRACE_TABLE_ERROR)
    return counts


def _multiply_linear(coefficients: list[int], constant: int, linear: int) -> list[int]:
    """Multiply an ascending coefficient row by a linear polynomial."""
    return [
        constant * current + linear * previous
        for previous, current in zip([0, *coefficients], [*coefficients, 0], strict=True)
    ]


def _binary_trace_counts(low: Fraction, high: Fraction, profiles: Sequence[_TraceProfile], limit: int) -> dict[Fraction, int]:
    """Convolve compatible two-level profiles by their high-trace count."""
    types: Counter[tuple[int, int]] = Counter()
    for profile, repeats, _, _ in profiles:
        types[profile[low], profile[high]] += repeats
    total = types.total()
    if total + 1 > limit:
        raise ValueError(_PRODUCT_TRACE_TABLE_ERROR)

    # For G = product F_i**k_i, the product rule gives A G' = B G.
    # Build A = product F_i and B = sum_i k_i F_i' product_{j != i} F_j.
    denominator, numerator = [1], [0]
    for (constant, linear), repeats in types.items():
        numerator = _multiply_linear(numerator, constant, linear)
        for index, value in enumerate(denominator):
            numerator[index] += repeats * linear * value
        denominator = _multiply_linear(denominator, constant, linear)
    initial = math.prod(constant**repeats for (constant, _), repeats in types.items())
    counts = _recurrence_coefficients(denominator, numerator, initial, total)
    low_int, high_int = low.numerator, high.numerator
    trace = low_int**total
    classes = {Fraction(trace): next(counts)}
    for count in counts:
        trace = trace // low_int * high_int
        classes[Fraction(trace)] = count
    return classes


def _split_trace_profiles(profiles: Sequence[_TraceProfile]) -> tuple[list[_TraceProfile], _BinaryTraceBlocks]:
    """Collect normalized two-level profiles with the same trace ratio."""
    other: list[_TraceProfile] = []
    binary: _BinaryTraceBlocks = {}
    for entry in profiles:
        profile, _, _, _ = entry
        if len(profile) == 2:
            low, high = sorted(profile)
            binary.setdefault((low, high), []).append(entry)
        else:
            other.append(entry)
    return other, binary


def _product_trace_blocks(
    other: Sequence[_TraceProfile], binary: _BinaryTraceBlocks
) -> Iterator[tuple[Callable[[int], _TraceHistogram], int, int, int, int]]:
    """Describe each histogram before allocating it, including temporary rows."""
    for profile, repeats, trace_bits, count_bits in sorted(other, key=lambda row: (sorted(row[0].items()), row[1])):
        # Repeated multilevel profiles also store powers for the last trace.
        tables = 2 if repeats > 1 else 1
        support = math.comb(repeats + len(profile) - 1, len(profile) - 1)
        yield partial(_repeat_trace_counts, profile, repeats), trace_bits, count_bits, tables, support
    for (low, high), block in sorted(binary.items()):
        trace_bits = sum(bits for _, _, bits, _ in block)
        count_bits = sum(bits for _, _, _, bits in block)
        support = 1 + sum(repeats for _, repeats, _, _ in block)
        yield partial(_binary_trace_counts, low, high, block), trace_bits, count_bits, 1, support


def _merge_trace_histograms(left: _TraceHistogram, right: _TraceHistogram, limit: int) -> _TraceHistogram:
    """Convolve two positive trace tables within the remaining output capacity."""
    if len(left) + len(right) - 1 > limit:
        raise ValueError(_PRODUCT_TRACE_TABLE_ERROR)
    merged: _TraceHistogram = {}
    for trace, count in left.items():
        for factor_trace, factor_count in right.items():
            product_trace = trace * factor_trace
            merged[product_trace] = merged.get(product_trace, 0) + count * factor_count
            if len(merged) > limit:
                raise ValueError(_PRODUCT_TRACE_TABLE_ERROR)
    return merged


def _combine_trace_profiles(other: Sequence[_TraceProfile], binary: _BinaryTraceBlocks) -> list[tuple[int, Fraction]]:
    """Combine normalized trace profiles and enforce the intermediate memory budget."""
    histogram: _TraceHistogram = {}
    trace_bits, count_bits = 0, 0
    blocks = sorted(_product_trace_blocks(other, binary), key=lambda row: row[4] * _trace_entry_bytes(row[1], row[2]))
    for expand, local_trace_bits, local_count_bits, tables, _ in blocks:
        available = _PRODUCT_TRACE_TABLE_BYTES - len(histogram) * _trace_entry_bytes(trace_bits, count_bits)
        local_entry_bytes = _trace_entry_bytes(local_trace_bits, local_count_bits)
        repeated_counts = expand(available // (tables * local_entry_bytes))
        available -= len(repeated_counts) * local_entry_bytes
        trace_bits += local_trace_bits
        count_bits += local_count_bits
        limit = available // _trace_entry_bytes(trace_bits, count_bits)
        histogram = _merge_trace_histograms(histogram, repeated_counts, limit) if histogram else repeated_counts
        del repeated_counts
    conversion_bytes = len(histogram) * (_trace_entry_bytes(trace_bits, count_bits) + _PAIR_LIST_ENTRY_BYTES)
    if conversion_bytes > _PRODUCT_TRACE_TABLE_BYTES:
        raise ValueError("Sorted product trace list exceeds the memory limit.")
    classes = [(count, trace) for trace, count in histogram.items()]
    del histogram
    classes.sort(key=lambda entry: entry[1])
    return classes


def _factor_trace_profile(coefficients: Sequence[tuple[int, float]]) -> dict[Fraction, int]:
    """Group the numerical per-face traces of a simplex factor."""
    profile: dict[Fraction, int] = {}
    for count, coefficient in coefficients:
        value = coefficient / (count * count)
        if not math.isfinite(value) or value <= 0:
            raise ValueError("factor face traces must be positive and finite in float64.")
        trace = Fraction(value)
        profile[trace] = profile.get(trace, 0) + count
    return profile


def _exact_factor_trace_profile(dimension: int, degree: int) -> dict[Fraction, int]:
    """Group mathematically equal per-face traces before multiplying factors."""
    vertices = dimension + 1
    if dimension > 1 and degree > 1:
        # The largest kernel has degree-1 in both coordinates. Bound the
        # bivariate convolution work across active sizes before building it.
        triangle = degree * (degree + 1) // 2
        coefficient_bits = 2 * dimension * degree * (2 + degree.bit_length())
        work = min(vertices, degree) * 2 * dimension.bit_length() * triangle**2
        if work * coefficient_bits > _PRODUCT_PARTITION_WORK:
            raise ValueError("Exact factor trace calculation exceeds the work limit.")
    profile: Counter[Fraction] = Counter()
    for size, trace in enumerate(_exact_simplex_face_traces(vertices, degree), start=1):
        profile[trace] += math.comb(vertices, size)
    return dict(profile)


def _normalized_trace_profile(profile: dict[Fraction, int], repeats: int) -> tuple[_TraceProfile, int, int]:
    """Extract a common scale, leaving integer traces and their size estimates."""
    denominator = math.lcm(*(trace.denominator for trace in profile))
    numerators = {trace.numerator * (denominator // trace.denominator): count for trace, count in profile.items()}
    divisor = math.gcd(*numerators)
    normalized = {Fraction(numerator // divisor): count for numerator, count in numerators.items()}
    trace_bits = repeats * max(trace.numerator.bit_length() for trace in normalized)
    count_bits = repeats * sum(normalized.values()).bit_length()
    return (normalized, repeats, trace_bits, count_bits), divisor, denominator


def _trace_classes_for_budget(profiles: list[_TraceProfile], n_groups: int) -> list[tuple[int, Fraction]] | None:
    """Build a product trace table only if its support might exceed the budget."""
    other, binary = _split_trace_profiles(profiles)
    support = math.prod(math.comb(repeats + len(profile) - 1, len(profile) - 1) for profile, repeats, _, _ in other)
    support *= math.prod(1 + sum(repeats for _, repeats, _, _ in block) for block in binary.values())
    return None if n_groups >= support else _combine_trace_profiles(other, binary)


def _exact_product_trace_classes(parameters: Sequence[tuple[int, int]], n_groups: int) -> list[tuple[int, Fraction]] | None:
    """Build exact product trace classes with all common scales removed."""
    profiles = []
    for key, repeats in Counter(parameters).items():
        profile = _exact_factor_trace_profile(*key)
        if len(profile) > 1:
            normalized, _, _ = _normalized_trace_profile(profile, repeats)
            profiles.append(normalized)
    return _trace_classes_for_budget(profiles, n_groups)


def _product_trace_classes(
    factors: Sequence[BezierSpace], parameters: Sequence[tuple[int, int]], n_groups: int
) -> tuple[list[tuple[int, Fraction]] | None, float, float]:
    """Return trace classes when needed, the common offset, and the unrestricted risk."""
    offsets = []
    shape_ratios = []
    profiles: list[_TraceProfile] = []
    representatives = dict(zip(parameters, factors, strict=True))
    for key, repeats in Counter(parameters).items():
        factor = representatives[key]
        coefficients = _factor_counted_coefficients(factor, key)
        factor_profile = _factor_trace_profile(coefficients)
        log_scale = -math.log(factor.n_controls)
        shape_ratios.append(repeats * (_unrestricted_factor_log_risk(coefficients) + log_scale))
        if len(factor_profile) == 1:
            trace, count = next(iter(factor_profile.items()))
            log_trace = math.log(trace)
            offsets.append(repeats * (log_scale + 2 * math.log(count) + log_trace))
            continue
        normalized, divisor, denominator = _normalized_trace_profile(factor_profile, repeats)
        offsets.append(repeats * (log_scale + math.log(divisor / denominator)))
        profiles.append(normalized)
    classes = _trace_classes_for_budget(profiles, n_groups)
    return classes, math.fsum(offsets), math.fsum(shape_ratios)


def _check_product_partition_resources(classes: Sequence[tuple[int, Fraction]], groups: int) -> None:
    """Estimate the fixed-point search's work and simultaneously live storage."""
    extra = len(classes) - groups
    count_bits = sum(count for count, _ in classes).bit_length()
    trace_bits = max(trace.numerator.bit_length() for _, trace in classes)
    # The first reduction checks only singletons and adjacent pairs.
    # Other budgets use monotone rows with O(groups * (extra+1) * log(extra+1)) roots.
    # Include the total counts and fixed-point shift in each radicand size.
    radicand_bits = trace_bits + 6 * count_bits + 4 * sys.float_info.mant_dig + 32
    # The extra factor reflects the growing cost per bit of large integer roots.
    root_work = radicand_bits * (1 + radicand_bits // 8192)
    roots = 2 * len(classes) - 1 if extra == 1 else groups * (extra + 1) * (extra + 1).bit_length()
    if roots * root_work > _PRODUCT_PARTITION_WORK:
        raise ValueError("Exact product partition exceeds the work limit.")
    class_bytes = sum(_trace_entry_bytes(trace.numerator.bit_length(), count.bit_length()) for count, trace in classes)
    prefix_bytes = (len(classes) + 1) * _trace_entry_bytes(trace_bits + count_bits, count_bits)
    # A forward row can remain live while a backward row is being replaced.
    row_bytes = 3 * (extra + 1) * _trace_entry_bytes((radicand_bits + 1) // 2, 0)
    interval_bytes = groups * (_PAIR_LIST_ENTRY_BYTES + 2 * sys.getsizeof(len(classes)))
    if class_bytes + prefix_bytes + row_bytes + interval_bytes > _PRODUCT_TRACE_TABLE_BYTES:
        raise ValueError("Exact product partition tables exceed the memory limit.")


def _unrestricted_factor_log_risk(profile: Sequence[tuple[int, float]]) -> float:
    return 2 * _log_sum([0.5 * math.log(coefficient) for _, coefficient in profile])


def _product_extreme_group_log_ratio(
    factors: Sequence[BezierSpace], parameters: Sequence[tuple[int, int]], *, one_group: bool
) -> float:
    """Use factor optima for a single group or the unrestricted shape budget."""
    representatives = dict(zip(parameters, factors, strict=True))
    ratios = []
    for key, repeats in Counter(parameters).items():
        factor = representatives[key]
        profile = _factor_counted_coefficients(factor, key)
        if one_group:
            count = sum(n for n, _ in profile)
            log_risk = math.log(count) + _log_sum([math.log(c) - math.log(n) for n, c in profile])
        else:
            log_risk = _unrestricted_factor_log_risk(profile)
        ratios.append(repeats * (log_risk - math.log(factor.n_controls)))
    return math.fsum(ratios)


def _log_merge_root_loss(n: int, trace_sum: int, m: int, next_sum: int) -> float:
    """Evaluate the increase when the second block has a strictly larger mean trace."""
    x, y = m * trace_sum, n * next_sum
    sqrt_ratio = math.exp(0.5 * _log_integer_ratio(x, y))
    # Rationalize sqrt(y) - sqrt(x) before taking its logarithm.
    gap = 0.5 * math.log(y) + _log_integer_ratio(y - x, y) - math.log1p(sqrt_ratio)
    root_sum = _log_sum(
        [
            0.5 * (math.log(count) + math.log(total))
            for count, total in ((n + m, trace_sum + next_sum), (n, trace_sum), (m, next_sum))
        ]
    )
    return 2 * gap - root_sum


def _pooled_trace_log_excess(classes: Sequence[tuple[int, Fraction]], intervals: Sequence[tuple[int, int]]) -> float:
    """Sum root-cost increases for sorted distinct classes on a common integer scale."""
    if len(classes) == len(intervals):
        return 0.0
    log_singletons = _log_sum([math.log(count) + 0.5 * math.log(trace.numerator) for count, trace in classes])
    losses = []
    for left, right in intervals:
        count, trace = classes[left]
        total = count * trace.numerator
        for index in range(left + 1, right):
            n, trace = classes[index]
            trace_sum = n * trace.numerator
            losses.append(_log_merge_root_loss(count, total, n, trace_sum))
            count += n
            total += trace_sum
    log_relative = _log_sum(losses) - log_singletons
    if log_relative < math.log(sys.float_info.min):
        # In the subnormal range the quadratic correction is negligible.
        # Keep the factor of two before rounding the exponential to float64.
        return math.exp(log_relative + math.log(2))
    return 2 * (max(0.0, log_relative) + math.log1p(math.exp(-abs(log_relative))))


def _one_group_product_log_excess(parameters: Sequence[tuple[int, int]]) -> float:
    """Factor the one-group excess into small simplex comparisons."""
    losses = []
    for key, repeats in Counter(parameters).items():
        profile = _exact_factor_trace_profile(*key)
        denominator = math.lcm(*(trace.denominator for trace in profile))
        classes = [(count, trace * denominator) for trace, count in sorted(profile.items())]
        losses.append(repeats * _pooled_trace_log_excess(classes, [(0, len(classes))]))
    return math.fsum(losses)


def skeleton_pooled_product_log_risk_ratio(
    factors: Sequence[BezierSpace], n_groups: int, *, reference: Literal["uniform", "unrestricted"] = "uniform"
) -> float:
    """Compare automatic risk pooling to a reference allocation on a product.

    Parameters
    ----------
    factors
        Standalone, positive-dimensional simplex spaces of positive degree
        with independent controls.
    n_groups
        Maximum number of groups of product faces that share a common
        sampling weight.
    reference : {"uniform", "unrestricted"}, optional
        Reference risk from uniform all-at-once fitting or the unrestricted
        optimal skeleton allocation. The default is ``"uniform"``.

    Returns
    -------
    float
        Natural logarithm of the minimum normalized grouped skeleton risk
        divided by the normalized reference risk.

    Raises
    ------
    TypeError
        If a factor is not a BezierSpace.
    ValueError
        If the group limit, reference, or factor spaces are invalid. The
        uniform reference also requires positive reliable float64 factor
        traces. The estimated memory or work may exceed the limits of the
        exact trace or partition calculation.

    See Also
    --------
    optimal_pooled_skeleton_weights : Select weights for an addressable cell space.
    skeleton_product_log_risk_ratio : Compare risks for specified additive labels.

    Notes
    -----
    Product trace classes use exact multiplications and counts. The
    unrestricted reference uses rational factor traces to preserve
    mathematical ties. The uniform reference uses numerical factor traces.
    The partition search uses
    the same interval optimization as the cell-wise helper. Its cost
    depends on the number of distinct trace products and the group limit.
    Factors with constant traces contribute a common risk multiplier.
    Uniform evaluation on the unglued product is assumed.
    The unrestricted comparison accumulates the increases in root cost
    within groups, preserving small losses without subtracting full risks.

    Examples
    --------
    >>> from torch_bsf import BezierSpace
    >>> from torch_bsf.sampling import skeleton_pooled_product_log_risk_ratio
    >>> triangle = BezierSpace.simplex(2, degree=3)
    >>> round(skeleton_pooled_product_log_risk_ratio((triangle,) * 32, 24), 4)
    2.0541
    """
    _integer(n_groups, "n_groups", 1)
    _choice(reference, "reference", ("uniform", "unrestricted"))
    unrestricted = reference == "unrestricted"
    parameters = _simplex_product_parameters(factors)
    if n_groups == 1:
        if unrestricted:
            return _one_group_product_log_excess(parameters)
        return _product_extreme_group_log_ratio(factors, parameters, one_group=True)
    # Permuting equal factors preserves the product trace, so each type contributes only its histograms.
    shape_bound = math.prod(
        math.comb(repeats + min(dim, degree - 1), min(dim, degree - 1))
        for (dim, degree), repeats in Counter(parameters).items()
    )
    if n_groups >= shape_bound:
        return 0.0 if unrestricted else _product_extreme_group_log_ratio(factors, parameters, one_group=False)

    if unrestricted:
        classes, log_offset, shape_log_ratio = _exact_product_trace_classes(parameters, n_groups), 0.0, 0.0
    else:
        classes, log_offset, shape_log_ratio = _product_trace_classes(factors, parameters, n_groups)
    if classes is None or n_groups >= len(classes):
        return 0.0 if unrestricted else shape_log_ratio
    _check_product_partition_resources(classes, n_groups)
    intervals = _trace_intervals(classes, n_groups)
    if unrestricted:
        return _pooled_trace_log_excess(classes, intervals)
    roots = []
    for left, right in intervals:
        count = sum(n for n, _ in classes[left:right])
        trace = sum((n * value for n, value in classes[left:right]), Fraction(0))
        roots.append(0.5 * (math.log(count) + math.log(trace.numerator) - math.log(trace.denominator)))
    return 2 * _log_sum(roots) + log_offset


def optimal_pooled_skeleton_weights(
    space: BezierSpace, n_groups: int, *, evaluation_weights: _CellWeights | None = None
) -> dict[int, float]:
    r"""Choose a risk-minimizing partition with a limit on its group count.

    Parameters
    ----------
    space
        Domain with addressable cells created by :meth:`~BezierSpace.on_set`.
    n_groups
        Maximum number of groups of active cells that share a common
        sampling weight. At most one group per distinct trace is used.
    evaluation_weights
        Risk measure as in :func:`skeleton_risk_coefficients`.

    Returns
    -------
    dict[int, float]
        Asymptotic sample shares by active cell ID. Pass these as
        ``cell_weights`` to :func:`sample_skeleton`.

    Raises
    ------
    TypeError
        If ``space`` is not a BezierSpace.
    ValueError
        If the group limit is invalid, an active cell has zero risk,
        or the risk coefficients cannot be computed.

    See Also
    --------
    optimal_grouped_skeleton_weights : Optimize weights for a prescribed partition.

    Notes
    -----
    The optimum uses consecutive groups in trace order. Cells with
    equal traces can share a group, and the dynamic program uses their
    multiplicities. For :math:`g` groups and :math:`d` distinct traces
    with :math:`1<g<d`, each search row has at most :math:`d-g+1`
    states. The search takes
    :math:`O(g(d-g+1)\log(d-g+1))` work and linear storage
    in the number of distinct traces after sorting.

    Examples
    --------
    >>> from torch_bsf import BezierSpace, SimploidalSet
    >>> from torch_bsf.sampling import optimal_pooled_skeleton_weights
    >>> domain = SimploidalSet()
    >>> _ = domain.add_simplex(1)
    >>> space = BezierSpace.on_set(domain, degree=2)
    >>> weights = optimal_pooled_skeleton_weights(space, 2)
    >>> len(set(weights.values()))
    2
    """
    _integer(n_groups, "n_groups", 1)
    coefficients = skeleton_risk_coefficients(space, evaluation_weights=evaluation_weights, allocation="cell")
    if any(value <= 0 for value in coefficients.values()):
        raise ValueError("automatic skeleton pooling requires positive risk for every active cell.")
    if n_groups == 1:
        return _equal_group_weights(coefficients, [tuple(coefficients)])
    by_trace: dict[float, list[int]] = {}
    for cid, trace in coefficients.items():
        by_trace.setdefault(trace, []).append(cid)
    ordered = sorted(by_trace)
    if n_groups >= len(ordered):
        groups = [tuple(by_trace[trace]) for trace in ordered]
    else:
        intervals = _trace_intervals([(len(by_trace[trace]), trace) for trace in ordered], n_groups)
        groups = [tuple(cid for trace in ordered[left:right] for cid in by_trace[trace]) for left, right in intervals]
    return _equal_group_weights(coefficients, groups)


def _real_entries(ratio: object) -> bool:
    """Whether a non-tensor ratio is a NumPy array or a sequence of real, non-boolean numbers."""
    if isinstance(ratio, np.ndarray):
        return ratio.dtype.kind in "iuf"

    def real(entry: object) -> bool:
        if isinstance(entry, torch.Tensor):
            return entry.ndim == 0 and entry.dtype != torch.bool and not entry.is_complex()
        return isinstance(entry, numbers.Real) and not isinstance(entry, bool)

    return isinstance(ratio, Sequence) and not isinstance(ratio, str) and all(real(entry) for entry in ratio)


def _skeleton_fractions(ratio: Sequence[float] | torch.Tensor | None, levels: int) -> list[float]:
    """Normalize explicit dimension shares after the allocation policy has been resolved."""
    message = f"ratio must have {levels} finite nonnegative real entries with a positive sum."
    if isinstance(ratio, torch.Tensor):
        if ratio.dtype == torch.bool or ratio.is_complex():
            raise ValueError(message)
        try:
            tensor = ratio.detach().cpu().to(torch.float64)
        except (RuntimeError, TypeError, NotImplementedError) as error:  # e.g. a meta tensor has no data to copy
            raise ValueError(message) from error
    else:
        if not _real_entries(ratio):
            raise ValueError(message)
        # Converting directly to float64 avoids float32 overflow of large entries and int64 overflow of huge integers.
        try:
            tensor = torch.as_tensor(ratio, dtype=torch.float64)
        except (TypeError, ValueError, RuntimeError) as error:
            raise ValueError(message) from error
    if tensor.shape != (levels,) or not torch.isfinite(tensor).all() or (tensor < 0).any() or not tensor.max() > 0:
        raise ValueError(message)
    # Scaling by the maximum first keeps the sum finite (at most levels) for entries near the float64 limit.
    tensor = tensor / tensor.max()
    return (tensor / tensor.sum()).tolist()


def _skeleton_counts(n: int, fractions: Sequence[float]) -> list[int]:
    """Largest-remainder rounding of ``n`` by fractions summing to one."""
    quotas = [n * f for f in fractions]
    counts = [math.floor(q) for q in quotas]
    by_remainder = sorted(range(len(fractions)), key=lambda m: (counts[m] - quotas[m], m))
    for m in by_remainder[: n - sum(counts)]:
        counts[m] += 1
    return counts


def _marginal_counts_above(cutoff: int, scaled: list[Fraction], minimum: list[int], n: int) -> list[int]:
    """Count the gain prefix on each face at a strict integer cutoff."""
    counts = []
    for coefficient, floor in zip(scaled, minimum, strict=True):
        if not coefficient:
            counts.append(floor)
            continue
        bound = (coefficient.numerator - 1) // (coefficient.denominator * cutoff)
        last = (math.isqrt(1 + 4 * bound) - 1) // 2
        counts.append(max(floor, min(n, last + 1)))
    return counts


def _bulk_risk_counts(n: int, minimum: list[int], costs: list[Fraction], charge: Callable[[int], None]) -> list[int]:
    """Select a gain prefix leaving at most as many extra rows as faces."""
    counts = minimum.copy()
    used = sum(counts)
    maximum = max(costs)
    if not maximum:
        counts[0] += n - used
        return counts
    scale = n * (n + 1) ** 2
    scaled = [cost * scale / maximum for cost in costs]
    low, high = n + 1, scale // 2
    # Above the lower cutoff, successive gains of each face differ by more than one.
    while high - low > 1 and n - used > len(minimum):
        charge(len(minimum))
        middle = (low + high) // 2
        proposed = _marginal_counts_above(middle, scaled, minimum, n)
        total = sum(proposed)
        if total <= n:
            high = middle
            counts, used = proposed, total
        else:
            low = middle
    return counts


def _minimum_risk_counts(
    n: int,
    minimum: list[int],
    coefficients: Sequence[float | int | Fraction],
    *,
    charge: Callable[[int], None] | None = None,
) -> list[int]:
    """Allocate the largest remaining marginal reductions of the separable risk."""
    spend = charge or (lambda _: None)
    spend(len(minimum))
    reserved = sum(minimum)
    _integer(n, "n", reserved)
    costs = [Fraction(coefficient) for coefficient in coefficients]
    if n - reserved > len(minimum) * int(n).bit_length():
        counts = _bulk_risk_counts(int(n), minimum, costs, spend)
        reserved = sum(counts)
    else:
        counts = minimum.copy()
    gains = [(-cost / (rows * (rows + 1)), i) for i, (cost, rows) in enumerate(zip(costs, counts, strict=True))]
    heapq.heapify(gains)
    if n > reserved:
        spend(n - reserved)
    for _ in range(n - reserved):
        _, i = gains[0]
        counts[i] += 1
        rows = counts[i]
        heapq.heapreplace(gains, (-costs[i] / (rows * (rows + 1)), i))
    return counts


def _finite_risk_counts(
    n: int, minimum: list[int], coefficients: Sequence[float | int | Fraction], max_distinct_counts: int | None
) -> list[int]:
    if len(minimum) == 1:
        return [n]
    if max_distinct_counts is None or (max_distinct_counts > 2 and max_distinct_counts >= len(minimum)):
        return _minimum_risk_counts(n, minimum, coefficients)
    if n == sum(minimum):
        if len(set(minimum)) <= max_distinct_counts:
            return minimum
    elif max_distinct_counts == 1:
        count, remainder = divmod(n, len(minimum))
        if not remainder and count >= max(minimum):
            return [count] * len(minimum)
    else:
        costs = [Fraction(coefficient) for coefficient in coefficients]
        if max_distinct_counts == 2:
            counts = _minimum_two_count_allocation(costs, minimum, n)
        else:
            counts = _minimum_ordered_count_allocation(
                costs, minimum, n, max_distinct_counts, unrestricted_search=_minimum_risk_counts
            )
        if counts is not None:
            return counts
    raise ValueError("The budget cannot meet the minimum row counts with the requested max_distinct_counts.")


def _finite_bare_risk_profile(cell: Cell) -> tuple[list[tuple[int, ...]], list[int], list[float]]:
    faces = _faces_with_interior_controls(cell.dimensions, cell.degree)
    traces = _single_factor_trace_sums(cell, len(cell.controls))
    per_face = [
        [value / math.comb(a + 1, m + 1) for m, value in enumerate(sums[:d])]
        for a, d, sums in zip(cell.dimensions, cell.degree, traces, strict=True)
    ]
    blocks = _blocks(cell.dimensions)
    shapes = [tuple(sum(v in block for v in face) - 1 for block in blocks) for face in faces]
    minimum = [math.prod(math.comb(d - 1, m) for d, m in zip(cell.degree, shape, strict=True)) for shape in shapes]
    coefficients = [math.prod(values[m] for values, m in zip(per_face, shape, strict=True)) for shape in shapes]
    return faces, minimum, coefficients


def _finite_risk_profile(
    space: BezierSpace, single: bool, weights: torch.Tensor
) -> tuple[Sequence[int | tuple[int, ...]], list[int], list[float]]:
    if single:
        return _finite_bare_risk_profile(_skeleton_cell(space))
    stages = _skeleton_stages(space)
    coefficients = _cell_risk_coefficients(space, weights)
    return [cid for cid, _ in stages], [len(proper) for _, proper in stages], [coefficients[cid] for cid, _ in stages]


def _factor_floor_histograms(cell: Cell) -> list[Counter[int]]:
    """Count the active faces of each proper-control count in each factor."""
    factors = []
    for dimension, degree in zip(cell.dimensions, cell.degree, strict=True):
        counts: Counter[int] = Counter()
        for face_dimension in range(min(dimension, degree - 1) + 1):
            counts[math.comb(degree - 1, face_dimension)] += math.comb(dimension + 1, face_dimension + 1)
        factors.append(counts)
    return factors


def _product_floor_histogram(factors: list[Counter[int]]) -> Counter[int]:
    """Combine factor floor multiplicities without listing individual faces."""
    histogram = Counter({1: 1})
    for factor in factors:
        combined: Counter[int] = Counter()
        for floor, count in histogram.items():
            for other_floor, other_count in factor.items():
                combined[floor * other_floor] += count * other_count
        histogram = combined
    return histogram


def _count_budget_cell(space: BezierSpace) -> Cell:
    """Check that the bare cell accounts for the declared controls."""
    cell = _skeleton_cell(space)
    if len(cell.controls) != space.n_controls or len(set(cell.controls)) != space.n_controls:
        raise ValueError("the bare skeleton cell does not account for all declared controls.")
    return cell


def minimum_skeleton_count_budget(space: BezierSpace, max_distinct_counts: int) -> int:
    """Find the least sample budget that permits a limit on distinct row counts.

    Parameters
    ----------
    space
        A simplex, simploid, or assembled space with positive factor degrees.
    max_distinct_counts
        Positive limit on the number of distinct per-face row counts.

    Returns
    -------
    int
        The smallest total with an integer allocation that gives every
        active face at least as many rows as its proper controls.

    Raises
    ------
    TypeError
        If the space is not a BezierSpace.
    ValueError
        If the count limit or the space is invalid.

    Notes
    -----
    The least budget is feasible. Larger budgets can still be infeasible,
    for example when a single allowed count must divide the total evenly
    among the active faces. This calculation uses only the minimum row
    counts. Use :func:`~finite_skeleton_counts` for risk-optimal counts at
    a specified budget.
    """
    single = _single_skeleton(space)
    _integer(max_distinct_counts, "max_distinct_counts", 1)
    if single:
        cell = _count_budget_cell(space)
        if max_distinct_counts >= space.n_controls:
            return space.n_controls
        factors = _factor_floor_histograms(cell)
        if max_distinct_counts == 1:
            return math.prod(max(counts) * sum(counts.values()) for counts in factors)
        histogram = _product_floor_histogram(factors)
    else:
        histogram = Counter(len(proper) for _, proper in _skeleton_stages(space))
    return _minimum_count_budget(histogram, max_distinct_counts)


def guaranteed_skeleton_count_budget(space: BezierSpace, max_distinct_counts: int) -> int | None:
    """Find a budget from which every larger budget permits the count limit.

    Parameters
    ----------
    space
        A simplex, simploid, or assembled space with positive factor degrees.
    max_distinct_counts
        Positive limit on the number of distinct per-face row counts.

    Returns
    -------
    int or None
        The smallest total that lets one face accept all further rows
        while the other faces use at most one fewer distinct count.
        Returns None when several faces must share a single count.

    Raises
    ------
    TypeError
        If the space is not a BezierSpace.
    ValueError
        If the count limit or the space is invalid.

    Notes
    -----
    Some smaller totals can also be feasible. This is a sufficient
    budget for the row-count constraints. The risk optimizer in
    :func:`~finite_skeleton_counts` also has a search work limit.
    """
    return _skeleton_count_threshold(space, max_distinct_counts, exact=False)


def skeleton_count_budget_threshold(space: BezierSpace, max_distinct_counts: int) -> int | None:
    """Find the least budget from which every total permits the count limit.

    Parameters
    ----------
    space
        A simplex, simploid, or assembled space with positive factor degrees.
    max_distinct_counts
        Positive limit on the number of distinct per-face row counts.

    Returns
    -------
    int or None
        The least total from which every budget can give each active
        face enough rows for its proper controls using the count limit.
        Returns None when several faces must share a single count.

    Raises
    ------
    TypeError
        If the space is not a BezierSpace.
    ValueError
        If the space or the count limit is invalid, or if the exact
        feasibility search exceeds its work limit.

    Notes
    -----
    Feasible totals may occur below this threshold. Use
    :func:`~guaranteed_skeleton_count_budget` for a sufficient budget
    when the exact threshold is expensive to compute.
    """
    return _skeleton_count_threshold(space, max_distinct_counts, exact=True)


def _skeleton_count_threshold(space: BezierSpace, max_distinct_counts: int, *, exact: bool) -> int | None:
    single = _single_skeleton(space)
    _integer(max_distinct_counts, "max_distinct_counts", 1)
    if single:
        cell = _count_budget_cell(space)
        if max_distinct_counts >= space.n_controls:
            return space.n_controls
        factors = _factor_floor_histograms(cell)
        if max_distinct_counts == 1:
            return space.n_controls if all(sum(counts.values()) == 1 for counts in factors) else None
        histogram = _product_floor_histogram(factors)
    else:
        histogram = Counter(len(proper) for _, proper in _skeleton_stages(space))
    threshold = _exact_count_budget_threshold if exact else _guaranteed_count_budget
    return threshold(histogram, max_distinct_counts)


def _first_budget(lower: int, upper: int, condition: Callable[[int], bool]) -> int:
    while lower < upper:
        middle = (lower + upper) // 2
        if condition(middle):
            upper = middle
        else:
            lower = middle + 1
    return lower


def _active_target_risk(
    coefficients: list[Fraction],
    minima: list[int],
    baseline: Fraction,
    target: Fraction,
    charge: Callable[[int], None] | None,
) -> tuple[tuple[Fraction, ...], int, int, Fraction]:
    spend = charge or (lambda _: None)
    size = len(coefficients)
    spend(size * (1 + max(0, size - 1).bit_length()))
    compare = _compare_root_sum if charge is None else partial(_compare_root_sum, charge=charge)
    by_threshold = sorted(
        ((cost, floor) for cost, floor in zip(coefficients, minima, strict=True) if cost),
        key=lambda face: face[1] ** 2 / face[0],
    )
    residual = list(accumulate((cost / floor for cost, floor in by_threshold), initial=target - baseline))

    def root_terms(end: int) -> tuple[Fraction, ...]:
        spend(end + 1)
        multiplicities = Counter(cost for cost, _ in by_threshold[:end])
        return tuple(cost * count**2 for cost, count in multiplicities.items())

    def inactive(index: int) -> bool:
        remaining_target = residual[index]
        if remaining_target <= 0:
            return False
        cost, floor = by_threshold[index]
        return compare(root_terms(index), (remaining_target * floor) ** 2 / cost) <= 0

    # Risk at successive activation thresholds is nonincreasing.
    active = _first_budget(0, len(by_threshold), inactive)
    inactive_rows = sum(minima) - sum(floor for _, floor in by_threshold[:active])
    return root_terms(active), active, inactive_rows, residual[active]


def _positive_risk_target(target_risk: float | int | Fraction) -> Fraction:
    message = "target_risk must be a finite positive number."
    if isinstance(target_risk, bool) or not isinstance(target_risk, (float, int, Fraction)):
        raise ValueError(message)
    try:
        target = Fraction(target_risk)
    except (ValueError, OverflowError) as error:
        raise ValueError(message) from error
    # Fraction can retain fixed-width NumPy integers supplied as its components.
    target = Fraction(int(target.numerator), int(target.denominator))
    if target <= 0:
        raise ValueError(message)
    return target


def _minimum_target_risk_budget(
    coefficients: list[Fraction],
    minima: list[int],
    target: Fraction,
    *,
    feasible_total: int | None = None,
    total_cap: int | None = None,
    charge: Callable[[int], None] | None = None,
) -> int:
    if total_cap is not None and total_cap < sum(minima):
        return total_cap + 1
    spend = charge or (lambda _: None)
    spend(len(minima))
    baseline = sum((cost / rows for cost, rows in zip(coefficients, minima, strict=True)), Fraction(0))
    if baseline <= target:
        return sum(minima)

    allocate = _minimum_risk_counts if charge is None else partial(_minimum_risk_counts, charge=charge)

    def meets_target(budget: int) -> bool:
        counts = allocate(budget, minima, coefficients)
        return sum(cost / count for cost, count in zip(coefficients, counts, strict=True)) <= target

    try:
        terms, active, inactive_rows, remaining_target = _active_target_risk(coefficients, minima, baseline, target, charge)
        spend(len(terms))
        lower_active, upper_active = _root_sum_square_ceiling_bounds(terms, remaining_target)
        lower = max(sum(minima) + 1, inactive_rows + lower_active)
        # Rounding up the relaxed counts uses fewer than active extra rows.
        upper = inactive_rows + upper_active + active - 1
    except _WindowSearchLimit:
        # Equal counts rounded up to each floor give a rational upper bound.
        equal = math.ceil(sum(coefficients, Fraction(0)) / target)
        lower, upper = sum(minima), sum(max(floor, equal) for floor in minima)
    if feasible_total is not None:
        upper = min(upper, feasible_total)
    if total_cap is not None:
        # Bisection never evaluates a budget at the infeasibility sentinel.
        upper = min(upper, total_cap + 1)
        lower = min(lower, upper)
    return _first_budget(lower, upper, meets_target)


def _scan_grouped_target_budget(
    coefficients: list[Fraction], minima: list[int], target: Fraction, limit: int, lower: int, upper: int
) -> int | None:
    if upper - lower >= 2 * len(minima):
        raise ValueError("the grouped target risk search exceeds the finite allocation precision limit.")
    # Validate the upper witness in the same allocator used by the sampler.
    for budget in range(lower, upper + 1):
        counts = _minimum_ordered_count_allocation(
            coefficients, minima, budget, limit, unrestricted_search=_minimum_risk_counts
        )
        if counts is not None and sum(cost / count for cost, count in zip(coefficients, counts, strict=True)) <= target:
            return budget
    return None


def _minimum_grouped_target_risk_budget(
    coefficients: list[Fraction], minima: list[int], target: Fraction, limit: int, unrestricted: int
) -> int:
    by_floor = sorted(zip(minima, coefficients, strict=True))
    aligned = all(a[1] <= b[1] for a, b in pairwise(by_floor))
    if not aligned:
        nearby = unrestricted + min(3, len(minima) - 1)
        try:
            found = _scan_grouped_target_budget(coefficients, minima, target, limit, unrestricted, nearby)
        except _CountAllocationWorkLimit:
            found = None
        if found is not None:
            return found
    window = _grouped_target_budget._grouped_target_budget_window
    try:
        lower, upper = window(coefficients, minima, target, limit, unrestricted)
        try:
            found = _scan_grouped_target_budget(coefficients, minima, target, limit, lower, upper)
        except _CountAllocationWorkLimit:
            if not aligned:
                raise
            lower, upper = window(coefficients, minima, target, limit, unrestricted, refine=True)
            found = _scan_grouped_target_budget(coefficients, minima, target, limit, lower, upper)
    except _WindowSearchLimit as error:
        raise ValueError("the grouped target risk search exceeds the finite allocation work or precision limits.") from error
    if found is None:
        raise ValueError("the grouped target risk window contains no feasible allocation.")
    return found


def _minimum_finite_target_risk_budget(
    coefficients: list[Fraction], minima: list[int], target: Fraction, max_distinct_counts: int | None
) -> int:
    if max_distinct_counts == 1:
        return len(minima) * max(max(minima), math.ceil(sum(coefficients, Fraction(0)) / target))
    budget = _minimum_target_risk_budget(coefficients, minima, target)
    if max_distinct_counts is None or len(minima) <= max_distinct_counts:
        return budget
    floor_budget = _minimum_count_budget(Counter(minima), max_distinct_counts)
    if budget <= floor_budget:
        counts = _finite_risk_counts(floor_budget, minima, coefficients, max_distinct_counts)
        if sum(cost / count for cost, count in zip(coefficients, counts, strict=True)) <= target:
            return floor_budget
        budget = floor_budget + 1
    unrestricted_counts = _minimum_risk_counts(budget, minima, coefficients)
    if len(set(unrestricted_counts)) <= max_distinct_counts:
        _finite_risk_counts(budget, minima, coefficients, max_distinct_counts)
        return budget
    if max_distinct_counts == 2:
        budget = _minimum_two_count_risk_budget(coefficients, minima, target, budget)
        _finite_risk_counts(budget, minima, coefficients, max_distinct_counts)
        return budget
    tied_counts = _marginal_ties._minimum_distinct_marginal_optimum(coefficients, minima, unrestricted_counts)
    if tied_counts is not None and len(set(tied_counts)) <= max_distinct_counts:
        _finite_risk_counts(budget, minima, coefficients, max_distinct_counts)
        return budget
    return _minimum_grouped_target_risk_budget(coefficients, minima, target, max_distinct_counts, budget)


def minimum_skeleton_risk_budget(
    space: BezierSpace,
    target_risk: float | int | Fraction,
    *,
    allocation: Literal["finite", "exact"] = "finite",
    evaluation_weights: _CellWeights | None = None,
    max_distinct_counts: int | None = None,
) -> int:
    """Find the smallest finite skeleton budget that meets a target risk.

    Parameters
    ----------
    space
        A simplex, simploid or assembled space with positive factor degrees.
    target_risk
        Positive target for the chosen normalized risk.
        Pass a Fraction to specify an exact rational threshold.
    allocation
        ``"finite"`` targets the population-Gram approximation using the
        same computed float64 coefficients as :func:`~finite_skeleton_counts`.
        It compares the sum of those coefficients divided by the row counts
        to the target in rational arithmetic. ``"exact"`` targets conditional
        risk over repeat counts on the fixed interpolation lattice.
        Ordinary face gluings use chart cardinal energies, including cross
        moments when chart nodes coincide. Other gluings use rational assembly
        within the dense work limits.
    evaluation_weights
        Evaluation measure as in :func:`~skeleton_risk_coefficients`.
    max_distinct_counts
        Positive limit on the distinct counts across active faces with
        ``allocation="finite"``. The default allows arbitrary counts.

    Returns
    -------
    int
        The least integer total yielding a finite allocation whose
        chosen risk is at most the target.

    Raises
    ------
    TypeError
        If the space is not a BezierSpace.
    ValueError
        If the space, target, allocation or evaluation weights are invalid, or the
        risk coefficients cannot be computed reliably, or the count-limited
        search exceeds its work or precision limits.

    Notes
    -----
    Use the same allocation and evaluation weights when sampling.
    With ``allocation="exact"``, use ``method="lattice"``. The budget
    guarantees the mathematical lattice risk. A float64 fit requires
    a numerically full-rank lattice design.
    """
    single = _single_skeleton(space)
    target = _positive_risk_target(target_risk)
    if single:
        _count_budget_cell(space)
    _choice(allocation, "allocation", ("finite", "exact"))
    if max_distinct_counts is not None:
        _integer(max_distinct_counts, "max_distinct_counts", 1)
        if allocation != "finite":
            raise ValueError('max_distinct_counts requires allocation="finite".')
    if allocation == "finite":
        weights = _evaluation_probabilities(space, evaluation_weights)
        _, minima, coefficients = _finite_risk_profile(space, single, weights)
        return _minimum_finite_target_risk_budget(
            [Fraction(cost) for cost in coefficients], minima, target, max_distinct_counts
        )

    bare_lattice = single or (space.n_cells == 1 and space.n_controls == 1 and not space.cells[0].dimensions)
    _, lattice_costs, _ = _exact_lattice_design(space, bare_lattice, evaluation_weights, require_certified=True)
    if bare_lattice:
        cell = space.cells[0]
        target *= math.prod(
            _lattice_energy_denominator(dimension + 1, degree)
            for dimension, degree in zip(cell.dimensions, cell.degree, strict=True)
        )
    minima = [1] * space.n_controls
    return _minimum_target_risk_budget([Fraction(cost) for cost in lattice_costs], minima, target)


_SHARED_ROBUST_WORK_LIMIT = 1 << 18
_ROBUST_ALLOWANCE_ERROR = "No robust design meets its targets within max_additional_rows."
_PrivateRiskBlock = tuple[list[int], list[Fraction], list[int], Fraction]
_SharedCandidate = Callable[[int], tuple[list[int] | None, int | None]]


def _next_shared_count(
    costs: list[Fraction],
    minima: list[int],
    target: Fraction,
    common: Fraction,
    budget: int,
    charge: Callable[[int], None] | None,
) -> int | None:
    if not common or budget <= sum(minima):
        return None
    allocate = _minimum_risk_counts if charge is None else partial(_minimum_risk_counts, charge=charge)
    reduced = allocate(budget - 1, minima, costs)
    room = target - sum(cost / count for cost, count in zip(costs, reduced, strict=True))
    return math.ceil(common / room) if room > 0 else None


def _shared_robust_blocks(
    profiles: Sequence[_SparseProfile], floors: list[int], target: Fraction, shared: int
) -> tuple[int, list[_PrivateRiskBlock]]:
    blocks: list[_PrivateRiskBlock] = []
    lower = floors[shared]
    for profile in profiles:
        common = next((cost for i, cost in profile if i == shared), Fraction(0))
        private = [(i, cost) for i, cost in profile if i != shared]
        lower = max(lower, common // target + 1)
        blocks.append(([i for i, _ in private], [cost for _, cost in private], [floors[i] for i, _ in private], common))
    return lower, blocks


def _shared_counts_at(
    base: list[int],
    blocks: Sequence[_PrivateRiskBlock],
    shared: int,
    count: int,
    target: Fraction,
    *,
    feasible_totals: Sequence[int] | None = None,
    charge: Callable[[int], None] | None = None,
) -> tuple[list[int], int | None]:
    inverse = _minimum_target_risk_budget if charge is None else partial(_minimum_target_risk_budget, charge=charge)
    allocate = _minimum_risk_counts if charge is None else partial(_minimum_risk_counts, charge=charge)
    counts = base.copy()
    counts[shared] = count
    changes = []
    for i, (private, costs, minima, common) in enumerate(blocks):
        limit = feasible_totals[i] if feasible_totals is not None else None
        budget = inverse(costs, minima, target - common / count, feasible_total=limit)
        for i, rows in zip(private, allocate(budget, minima, costs), strict=True):
            counts[i] = rows
        change = _next_shared_count(costs, minima, target, common, budget, charge)
        if change is not None:
            changes.append(change)
    return counts, min(changes, default=None)


def _shared_counts_with_cap(
    floors: list[int],
    blocks: Sequence[_PrivateRiskBlock],
    shared: int,
    count: int,
    target: Fraction,
    maximum_total: int,
    *,
    charge: Callable[[int], None] | None = None,
) -> tuple[list[int] | None, int | None]:
    extra = maximum_total - count - (sum(floors) - floors[shared])
    if extra < 0:
        return None, None
    limits = []
    allocate = _minimum_risk_counts if charge is None else partial(_minimum_risk_counts, charge=charge)
    for _, costs, minima, common in blocks:
        private_target = target - common / count
        limit = sum(minima) + extra
        equal = math.ceil(sum(costs) / private_target)
        ceiling = sum(max(floor, equal) for floor in minima)
        if limit < ceiling:
            at_limit = allocate(limit, minima, costs)
            risk = sum(cost / rows for cost, rows in zip(costs, at_limit, strict=True))
            if risk > private_target:
                # Every later shared count has at most the current private
                # allowance. Jump to where this block alone can become feasible.
                room = target - risk
                return None, math.ceil(common / room) if room > 0 else None
        limits.append(min(limit, ceiling))
    candidate = _shared_counts_at if charge is None else partial(_shared_counts_at, charge=charge)
    return candidate(floors, blocks, shared, count, target, feasible_totals=limits)


def _shared_count_cutoff(best: list[int] | None, maximum_total: int | None) -> int:
    if maximum_total is None:
        assert best is not None
        return sum(best)
    return min(sum(best), maximum_total + 1) if best is not None else maximum_total + 1


def _require_shared_witness(best: list[int] | None, maximum_total: int | None) -> list[int]:
    if best is None or (maximum_total is not None and sum(best) > maximum_total):
        raise ValueError(_ROBUST_ALLOWANCE_ERROR)
    return best


_SharedBlockShape = tuple[tuple[Fraction, ...], tuple[int, ...], Fraction]


def _block_shape(block: _PrivateRiskBlock) -> _SharedBlockShape:
    _, costs, floors, common = block
    return tuple(costs), tuple(floors), common


def _shared_block_shapes(
    blocks: Sequence[_PrivateRiskBlock],
) -> Counter[_SharedBlockShape]:
    return Counter(map(_block_shape, blocks))


def _shared_floor_bound(
    blocks: Sequence[_PrivateRiskBlock],
    others: int,
    target: Fraction,
    bits: int,
    *,
    charge: Callable[[int], None] | None = None,
) -> Callable[[int], Fraction]:
    shapes = _shared_block_shapes(blocks)
    work = sum(max(1, len(costs)) for costs, _, _ in shapes)
    bounds = [
        (_PrivateBudgetLowerBound(costs, minima, bits), common, copies) for (costs, minima, common), copies in shapes.items()
    ]

    def relaxed(count: int) -> Fraction:
        if charge is not None:
            charge(work)
        return Fraction(count + others) + sum(
            (copies * bound.extra(target - common / count) for bound, common, copies in bounds),
            Fraction(0),
        )

    return relaxed


def _shared_aggregate_bound(
    blocks: Sequence[_PrivateRiskBlock],
    others: int,
    target: Fraction,
    charge: Callable[[int], None] | None,
) -> Callable[[int], Fraction]:
    shapes = _shared_block_shapes(blocks)
    weighted = [(copies * sum(costs, Fraction(0)) / target, common / target) for (costs, _, common), copies in shapes.items()]
    mass = sum((weight for weight, _ in weighted), Fraction(0))
    average = sum((weight * ratio for weight, ratio in weighted), Fraction(0)) / mass
    private_floors = sum(copies * sum(minima) for (_, minima, _), copies in shapes.items())

    def aggregate(count: int) -> Fraction:
        if charge is not None:
            charge(1)
        # Jensen bounds the sum of the independent private row relaxations.
        return count + others - private_floors + max(Fraction(private_floors), mass * count / (count - average))

    return aggregate


def _shared_relaxed_center(relaxed: Callable[[int], Fraction], lower: int, upper: int) -> int:
    return _first_budget(lower, upper, lambda count: relaxed(count + 1) >= relaxed(count))


def _first_shared_count_under(relaxed: Callable[[int], Fraction], lower: int, center: int, cap: int) -> int:
    return _first_budget(lower, center, lambda count: relaxed(count) <= cap)


def _scan_shared_counts(
    candidate: _SharedCandidate,
    relaxed: Callable[[int], Fraction],
    lower: int,
    center: int,
    others: int,
    best: list[int] | None,
    maximum_total: int | None = None,
    *,
    upper: int | None = None,
) -> list[int] | None:
    stop_total = _shared_count_cutoff(best, maximum_total)
    certificate = math.ceil(relaxed(center))
    if stop_total <= certificate:
        return best
    x = _first_shared_count_under(relaxed, lower, center, stop_total - 1)
    while certificate < stop_total and x + others < stop_total and (upper is None or x <= upper):
        if x >= center and relaxed(x) > stop_total - 1:
            break
        counts, change = candidate(x)
        if counts is not None and sum(counts) < stop_total:
            best, stop_total = counts, sum(counts)
            if change is not None and change < center and stop_total > certificate and relaxed(change) > stop_total - 1:
                change = _first_shared_count_under(relaxed, change, center, stop_total - 1)
        if change is None:
            break
        x = change
    return best


def _first_shared_plateaus(
    candidate: _SharedCandidate,
    initial_count: int,
    initial_result: tuple[list[int] | None, int | None],
    lower: int,
    others: int,
    maximum_total: int | None,
    *,
    steps: int = 3,
) -> tuple[list[int] | None, int | None]:
    best = initial_result[0]
    stop_total = _shared_count_cutoff(best, maximum_total)
    count = lower
    for _ in range(steps):
        if count + others >= stop_total:
            return best, None
        counts, change = initial_result if count == initial_count else candidate(count)
        if counts is not None and sum(counts) < stop_total:
            best, stop_total = counts, sum(counts)
        if change is None:
            return best, None
        count = change
    return best, count if count + others < stop_total else None


def _capped_shared_interval(
    relaxed: Callable[[int], Fraction], lower: int, upper: int, cap: int
) -> tuple[int, int, int] | None:
    if upper < lower:
        return None
    center = _shared_relaxed_center(relaxed, lower, upper)
    if relaxed(center) > cap:
        return None
    left = _first_shared_count_under(relaxed, lower, center, cap)
    right = _first_budget(center, upper, lambda count: relaxed(count) > cap)
    if relaxed(right) > cap:
        right -= 1
    return left, center, right


def _private_block_row_bound(
    shape: _SharedBlockShape, target: Fraction, bits: int, *, charge: Callable[[int], None] | None = None
) -> Callable[[int], Fraction]:
    costs, floors, common = shape
    bound = _PrivateBudgetLowerBound(costs, floors, bits)
    floor_total = sum(floors)

    def required(count: int) -> Fraction:
        if charge is not None:
            charge(len(costs))
        return floor_total + bound.extra(target - common / count)

    return required


def _private_block_offset_minimum(
    required: Callable[[int], Fraction], first: int, last: int, available: int, period: int, share: int
) -> int:
    def offset(count: int) -> Fraction:
        return period * required(count) - share * (available - count)

    count = _shared_relaxed_center(offset, first, last)
    return math.ceil(offset(count))


def _singleton_offset_minimum(
    shape: _SharedBlockShape,
    target: Fraction,
    first: int,
    last: int,
    available: int,
    size: int,
    charge: Callable[[int], None] | None,
) -> int:
    costs, floors, common = shape

    def offset(count: int) -> Fraction:
        if charge is not None:
            charge(1)
        need = max(Fraction(floors[0]), costs[0] / (target - common / count))
        return size * need - (available - count)

    count = _shared_relaxed_center(offset, first, last)
    return math.ceil(offset(count))


def _shared_singleton_center(profiles: Sequence[_SparseProfile]) -> int | None:
    size = len(profiles)
    if size < 2 or any(len(profile) != 2 for profile in profiles):
        return None
    occurrences = Counter(face for profile in profiles for face, _ in profile)
    if len(occurrences) != size + 1:
        return None
    face, degree = occurrences.most_common(1)[0]
    return face if degree == size else None


def _uniform_block_residues_reject(bounds: Sequence[Callable[[int], Fraction]], first: int, last: int, available: int) -> bool:
    size = len(bounds)
    offsets = [_private_block_offset_minimum(bound, first, last, available, size, 1) for bound in bounds]
    residue_counts = Counter(offset % size for offset in offsets)
    total = sum(offset + (-offset) % size for offset in offsets)
    return _uniform_offsets_exclude_cap(residue_counts, total, first, last, available, size)


def _uniform_offsets_exclude_cap(
    residue_counts: Counter[int], total: int, first: int, last: int, available: int, size: int
) -> bool:
    for residue in range(size):
        # The private counts can use all rows. Their scaled offsets sum to
        # zero, and each has residue (shared count - available) modulo size.
        shared_residue = (residue + available) % size
        if total <= 0 and first + (shared_residue - first) % size <= last:
            return False
        total += size * (1 - residue_counts[(residue + 1) % size])
    return True


def _weighted_block_residues_reject(
    bounds: Sequence[Callable[[int], Fraction]], first: int, last: int, available: int
) -> bool:
    estimates = [bound((first + last) // 2) for bound in bounds]
    total = sum(estimates, Fraction(0))
    fractions = [(estimate / total).limit_denominator(64) for estimate in estimates]
    period = math.lcm(*(fraction.denominator for fraction in fractions))
    if not 1 < period <= 256 or sum(fractions) != 1:
        return False
    shares = [int(fraction * period) for fraction in fractions]
    if period == len(bounds) and all(share == 1 for share in shares):
        return False
    offsets = [
        _private_block_offset_minimum(bound, first, last, available, period, share)
        for bound, share in zip(bounds, shares, strict=True)
    ]
    # Every private block needs an integer total. Centering these totals
    # at unequal shares of the remaining rows still gives a zero sum.
    return all(
        sum(offset + (share * (count - available) - offset) % period for offset, share in zip(offsets, shares, strict=True))
        > 0
        for count in range(period)
        if first + (count - first) % period <= last
    )


def _singleton_star_cap_rejects(
    profiles: Sequence[_SparseProfile],
    floors: list[int],
    target: Fraction,
    cap: int,
    *,
    charge: Callable[[int], None] | None = None,
) -> bool:
    shared = _shared_singleton_center(profiles)
    if shared is None or all(_one_row_hits(profile, floors, target) for profile in profiles):
        return False
    uniform = math.ceil(max(sum(cost for _, cost in profile) for profile in profiles) / target)
    if sum(max(floor, uniform) for floor in floors) <= cap:
        return False
    size = len(profiles)
    lower, blocks = _shared_robust_blocks(profiles, floors, target, shared)
    others = sum(floors) - floors[shared]
    upper = cap - others
    if upper < lower:
        return True
    mandatory = [
        (max(minima[0], math.ceil(costs[0] / (target - common / upper))), minima[0], common, costs[0])
        for _, costs, minima, common in blocks
    ]
    upper -= sum(minimum - floor for minimum, floor, _, _ in mandatory)
    if upper < lower:
        return True
    if all(common / upper + cost / minimum <= target for minimum, _, common, cost in mandatory):
        return False
    if not _shared_bound_is_inexpensive(blocks, target, upper - lower):
        return False
    floor_bound = _shared_floor_bound if charge is None else partial(_shared_floor_bound, charge=charge)
    relaxed = floor_bound(blocks, others, target, 32)
    window = _capped_shared_interval(relaxed, lower, upper, cap)
    if window is None:
        return True
    first, _, last = window
    available = cap - others + sum(block[2][0] for block in blocks)
    if _singleton_residues_exclude_cap(blocks, target, first, last, available, size, charge=charge):
        return True
    if size > 8 or last - first < 64:
        return False
    bounds = [_private_block_row_bound(_block_shape(block), target, 32, charge=charge) for block in blocks]
    return _weighted_block_residues_reject(bounds, first, last, available)


def _singleton_residues_exclude_cap(
    blocks: Sequence[_PrivateRiskBlock],
    target: Fraction,
    first: int,
    last: int,
    available: int,
    size: int,
    *,
    charge: Callable[[int], None] | None = None,
) -> bool:
    residue_counts: Counter[int] = Counter()
    total = 0
    for shape, copies in _shared_block_shapes(blocks).items():
        offset = _singleton_offset_minimum(shape, target, first, last, available, size, charge)
        residue_counts[offset % size] += copies
        total += copies * (offset + (-offset) % size)
    return _uniform_offsets_exclude_cap(residue_counts, total, first, last, available, size)


def _private_block_window_rejects(
    blocks: Sequence[_PrivateRiskBlock],
    relaxed: Callable[[int], Fraction],
    target: Fraction,
    lower: int,
    upper: int,
    others: int,
    cap: int,
    bits: int,
    *,
    charge: Callable[[int], None] | None = None,
) -> bool:
    if len(blocks) > 8 or not _shared_bound_is_inexpensive(blocks, target, upper - lower):
        return False
    window = _capped_shared_interval(relaxed, lower, min(upper, cap - others), cap)
    if window is None:
        return True
    first, _, last = window
    # A few exact plateau checks are cheaper than independently minimizing
    # all block bounds across a short window.
    if last - first < 64:
        return False
    available = cap - others + sum(sum(floors) for _, _, floors, _ in blocks)
    bounds = [_private_block_row_bound(_block_shape(block), target, bits, charge=charge) for block in blocks]
    return _uniform_block_residues_reject(bounds, first, last, available) or _weighted_block_residues_reject(
        bounds, first, last, available
    )


def _minimum_large_capped_shared_counts(
    candidate: _SharedCandidate,
    blocks: Sequence[_PrivateRiskBlock],
    lower: int,
    others: int,
    target: Fraction,
    maximum_total: int,
    *,
    shared_floor: int,
    charge: Callable[[int], None] | None,
) -> list[int]:
    best = None
    if lower == shared_floor or lower <= others or maximum_total >= 8 * (lower + others):
        # At modest shared counts or with a loose cap, the first few plateaus
        # often settle the optimum before a wide rational bound is needed.
        first = candidate(lower)
        best, unexamined = _first_shared_plateaus(candidate, lower, first, lower, others, maximum_total)
        if unexamined is None:
            return _require_shared_witness(best, maximum_total)
        lower = unexamined
    cap = _shared_count_cutoff(best, maximum_total) - 1
    relaxed = _shared_aggregate_bound(blocks, others, target, charge)
    window = _capped_shared_interval(relaxed, lower, cap - others, cap)
    if window is None:
        return _require_shared_witness(best, maximum_total)
    left, center, right = window
    if right - left >= len(blocks):
        # Rows already committed to the other faces cannot increase the adjustable budget.
        precision = max(32, (cap - others).bit_length() + 8)
        floor_bound = _shared_floor_bound if charge is None else partial(_shared_floor_bound, charge=charge)
        relaxed = floor_bound(blocks, others, target, precision)
        center = _shared_relaxed_center(relaxed, left, right)
        if relaxed(center) > cap:
            return _require_shared_witness(best, maximum_total)
    if best is None and left > lower:
        center_result, _ = candidate(center)
        if center_result is not None and sum(center_result) <= cap:
            best = center_result
    best = _scan_shared_counts(candidate, relaxed, left, center, others, best, maximum_total, upper=right)
    return _require_shared_witness(best, maximum_total)


def _one_private_row(profile: _SparseProfile, counts: Sequence[int], shared: int, target: Fraction) -> int | None:
    gains = [(cost / (counts[i] * (counts[i] + 1)), i) for i, cost in profile if i != shared]
    gain, face = max(gains)
    gap = sum(cost / counts[i] for i, cost in profile) - target
    return face if gain >= gap else None


def _shared_floor_witness(
    profiles: Sequence[_SparseProfile], floors: list[int], shared: int, lower: int, upper: int, target: Fraction
) -> list[int] | None:
    counts = floors.copy()
    best_lower = lower + 2
    for count in range(lower, min(upper, lower + 2) + 1):
        counts[shared] = count
        failed = (profile for profile in profiles if sum(cost / counts[i] for i, cost in profile) > target)
        missed = list(islice(failed, max(1, lower + 2 - count)))
        if not missed:
            return counts if count <= best_lower else None
        if count == lower and lower < upper and len(missed) == 1:
            face = _one_private_row(missed[0], counts, shared, target)
            if face is not None:
                # The first shared count needs this row. Every higher shared count
                # already spends it on the shared face.
                counts[face] += 1
                return counts
        # With a fixed shared count, each failing block needs its own extra row.
        best_lower = min(best_lower, count + len(missed))
    return None


def _shared_bound_is_inexpensive(blocks: Sequence[_PrivateRiskBlock], target: Fraction, span: int) -> bool:
    # Distinct profiles can give the rational bound unrelated denominators.
    # Preserve the exact plateau scan when forming that sum could dominate it.
    shapes = _shared_block_shapes(blocks)
    if len(shapes) > 32:
        return False
    # Counts introduce separate rational denominators for each distinct shape.
    bits = max(target.numerator, target.denominator).bit_length()
    if len(shapes) * max(bits, span.bit_length()) > 4096:
        return False
    for costs, floors, common in shapes:
        bits += sum(floor.bit_length() for floor in floors)
        bits += sum(max(ratio.numerator, ratio.denominator).bit_length() for ratio in (*costs, common))
        if bits > 4096:
            return False
    return True


def _minimum_narrow_shared_counts(
    candidate: _SharedCandidate,
    blocks: Sequence[_PrivateRiskBlock],
    lower: int,
    others: int,
    target: Fraction,
    maximum_total: int | None,
    charge: Callable[[int], None] | None,
) -> list[int]:
    upper = maximum_total - others if maximum_total is not None else None
    start = max(lower, max(math.ceil(2 * common / target) for _, _, _, common in blocks))
    start = start if upper is None else min(start, upper)
    best, _ = candidate(start)
    best_total = _shared_count_cutoff(best, maximum_total)
    bits = max(32, best_total.bit_length() + 8)
    floor_bound = _shared_floor_bound if charge is None else partial(_shared_floor_bound, charge=charge)
    relaxed = floor_bound(blocks, others, target, bits)
    search_upper = best_total - others if upper is None else min(upper, best_total - others)
    center = _shared_relaxed_center(relaxed, lower, search_upper)
    center_result, _ = candidate(center)
    if center_result is not None and sum(center_result) < best_total:
        best = center_result
    if maximum_total is not None:
        cutoff = _shared_count_cutoff(best, maximum_total)
        if cutoff <= math.ceil(relaxed(center)) or _private_block_window_rejects(
            blocks, relaxed, target, lower, search_upper, others, cutoff - 1, bits, charge=charge
        ):
            return _require_shared_witness(best, maximum_total)
    best = _scan_shared_counts(candidate, relaxed, lower, center, others, best, maximum_total)
    return _require_shared_witness(best, maximum_total)


def _minimum_shared_robust_counts(
    profiles: Sequence[_SparseProfile],
    floors: list[int],
    target: Fraction,
    *,
    maximum_total: int | None = None,
    charge: Callable[[int], None] | None = None,
) -> list[int] | None:
    occurrences = Counter(i for profile in profiles for i, _ in profile)
    overlap = [i for i, copies in occurrences.items() if copies > 1]
    if len(overlap) != 1:
        return None
    shared = overlap[0]
    lower, blocks = _shared_robust_blocks(profiles, floors, target, shared)
    others = sum(floors) - floors[shared]
    upper = maximum_total - others if maximum_total is not None else None
    if upper is not None and upper < lower:
        raise ValueError(_ROBUST_ALLOWANCE_ERROR)
    available_work = _SHARED_ROBUST_WORK_LIMIT
    spend = charge or (lambda _: None)
    at_cap = _shared_counts_with_cap if charge is None else partial(_shared_counts_with_cap, charge=charge)
    at_count = _shared_counts_at if charge is None else partial(_shared_counts_at, charge=charge)

    @lru_cache(maxsize=2)
    def candidate(count: int) -> tuple[list[int] | None, int | None]:
        nonlocal available_work
        available_work -= len(floors)
        if available_work < 0:
            raise _RobustSpecializationUnavailable("The shared-face robust target search exceeds its work limit.")
        spend(len(floors))
        if maximum_total is not None:
            return at_cap(floors, blocks, shared, count, target, maximum_total)
        return at_count(floors, blocks, shared, count, target)

    evaluations = available_work // len(floors)
    # An exploratory center visit must leave room for the exact plateau scan.
    if (
        maximum_total is not None
        and len(blocks) >= 32
        and evaluations > 32
        and _shared_bound_is_inexpensive(blocks, target, maximum_total - others - lower)
    ):
        spend(len(floors) + sum(map(len, profiles)))
        witness = _shared_floor_witness(profiles, floors, shared, lower, maximum_total - others, target)
        return witness or _minimum_large_capped_shared_counts(
            candidate, blocks, lower, others, target, maximum_total, shared_floor=floors[shared], charge=charge
        )
    if len(blocks) >= 32 or evaluations <= 8:
        # Large components keep the exact plateau order within the work limit.
        initial = candidate(lower)
        best, unexamined = _first_shared_plateaus(candidate, lower, initial, lower, others, maximum_total, steps=evaluations)
        if unexamined is not None:
            raise _RobustSpecializationUnavailable("The shared-face robust target search exceeds its work limit.")
        return _require_shared_witness(best, maximum_total)
    return _minimum_narrow_shared_counts(candidate, blocks, lower, others, target, maximum_total, charge)


def _point_profile_weights(space: BezierSpace, profile: _CellWeights | None) -> _SparseProfile:
    if isinstance(profile, Mapping) and len(profile) <= 2:
        # With at most two entries, the sum rounds the same way as
        # the corresponding dense reduction with inserted zeros.
        name = "evaluation_weights"
        masses: dict[int, float] = defaultdict(float)
        for cell, weight in profile.items():
            mass = _float_weight(weight, name)
            masses[space.cell_id(cell)] += mass
        total = sum(masses.values())
        if not math.isfinite(total) or total <= 0:
            raise ValueError(f"{name} must have a positive sum.")
        normalized = [(i, value / total) for i, value in sorted(masses.items()) if value]
    else:
        weights = _evaluation_probabilities(space, profile)
        positive = torch.nonzero(weights).flatten()
        normalized = list(zip(positive.tolist(), weights[positive].tolist(), strict=True))
    if any(weight < sys.float_info.min for _, weight in normalized):
        raise ValueError("assembled risk underflow: evaluation weights have insufficient float64 relative precision.")
    return tuple((i, Fraction(cost)) for i, cost in normalized)


def _binding_robust_profiles(
    space: BezierSpace,
    single: bool,
    profiles: Sequence[_CellWeights | None],
    target: Fraction,
    scales: Sequence[Fraction],
) -> tuple[Sequence[int | tuple[int, ...]], list[int], list[_SparseProfile]]:
    faces: Sequence[int | tuple[int, ...]]
    if single:
        faces, floors, bare = _finite_bare_risk_profile(_skeleton_cell(space))
        cell_ids: list[int] = []
    else:
        stages = _skeleton_stages(space)
        cell_ids = [cid for cid, _ in stages]
        faces = cell_ids
        floors = [len(proper) for _, proper in stages]
        bare = []
    points_only = all(not cell.dimensions for cell in space.cells)
    binding: dict[_SparseProfile, Fraction] = {}
    for profile, scale in zip(profiles, scales, strict=True):
        if points_only:
            sparse = _point_profile_weights(space, profile)
        else:
            weights = _evaluation_probabilities(space, profile)
            if single:
                values = bare
            else:
                coefficients = _cell_risk_coefficients(space, weights)
                values = [coefficients[cid] for cid in cell_ids]
            sparse = tuple((i, Fraction(cost)) for i, cost in enumerate(values) if cost)
        if scale > binding.get(sparse, 0) and sum(cost / floors[i] for i, cost in sparse) * scale > target:
            binding[sparse] = scale
    scaled = dict.fromkeys(
        sparse if scale == 1 else tuple((i, cost * scale) for i, cost in sparse) for sparse, scale in binding.items()
    )
    return faces, floors, list(scaled)


def _minimum_single_profile_counts(
    profile: _SparseProfile,
    floors: list[int],
    target: Fraction,
    *,
    maximum_total: int | None = None,
    charge: Callable[[int], None] | None = None,
) -> list[int]:
    counts = floors.copy()
    allocate = _minimum_risk_counts if charge is None else partial(_minimum_risk_counts, charge=charge)
    inverse = _minimum_target_risk_budget if charge is None else partial(_minimum_target_risk_budget, charge=charge)
    costs = [cost for _, cost in profile]
    minima = [floors[i] for i, _ in profile]
    if maximum_total is None:
        budget = inverse(costs, minima, target)
    else:
        reserved = sum(minima)
        equal = math.ceil(sum(costs) / target)
        ceiling = sum(max(floor, equal) for floor in minima)
        limit = min(reserved + maximum_total - sum(floors), ceiling)

        def meets(budget: int) -> bool:
            candidate = allocate(budget, minima, costs)
            return sum(cost / count for cost, count in zip(costs, candidate, strict=True)) <= target

        if limit < reserved or (limit < ceiling and not meets(limit)):
            raise ValueError(_ROBUST_ALLOWANCE_ERROR)
        budget = inverse(costs, minima, target, feasible_total=limit)
    for (i, _), count in zip(profile, allocate(budget, minima, costs), strict=True):
        counts[i] = count
    return counts


def _proportional_cut_blocks(
    binding: Sequence[_SparseProfile], floors: Sequence[int]
) -> tuple[list[list[int]], list[list[Fraction]], list[list[int]], list[list[tuple[int, Fraction]]]]:
    columns: list[list[tuple[int, Fraction]]] = [[] for _ in floors]
    for chart, profile in enumerate(binding):
        for face, value in profile:
            columns[face].append((chart, value))
    groups: dict[_SparseProfile, list[tuple[int, Fraction]]] = {}
    for face, column in enumerate(columns):
        if column:
            pivot = column[0][1]
            key = tuple((chart, value / pivot) for chart, value in column)
            groups.setdefault(key, []).append((face, pivot))
    if len(groups) == len(floors):
        raise _RobustSpecializationUnavailable

    faces, costs, minima = [], [], []
    rows: list[list[tuple[int, Fraction]]] = [[] for _ in binding]
    for block, (direction, group) in enumerate(groups.items()):
        faces.append([face for face, _ in group])
        costs.append([value for _, value in group])
        minima.append([floors[face] for face, _ in group])
        for chart, scale in direction:
            rows[chart].append((block, scale))
            if len(rows[chart]) > 2:
                raise _RobustSpecializationUnavailable
    return faces, costs, minima, rows


def _proportional_block_cut_floors(
    rows: Sequence[Sequence[tuple[int, Fraction]]],
    costs: list[list[Fraction]],
    minima: list[list[int]],
    target: Fraction,
    slack: int,
    spend: Callable[[int], None],
) -> tuple[list[list[tuple[int, Fraction, Fraction]]], list[int]]:
    hard_floors = [sum(group) for group in minima]
    links: list[list[tuple[int, Fraction, Fraction]]] = [[] for _ in minima]
    for row in rows:
        if len(row) == 2:
            (i, first), (j, second) = row
            links[i].append((j, first, second))
            links[j].append((i, second, first))
        else:
            ((i, scale),) = row
            hard_floors[i] = max(
                hard_floors[i],
                _minimum_target_risk_budget(
                    costs[i], minima[i], target / scale, total_cap=sum(minima[i]) + slack, charge=spend
                ),
            )
    return links, hard_floors


def _uniform_chart_budget_bound(profiles: Sequence[_SparseProfile], floors: Sequence[int], target: Fraction) -> int:
    counts = list(floors)
    for profile in profiles:
        enough = math.ceil(sum((value for _, value in profile), Fraction(0)) / target)
        for i, _ in profile:
            counts[i] = max(counts[i], enough)
    return sum(counts)


def _minimum_proportional_bipartite_counts(
    binding: Sequence[_SparseProfile], floors: list[int], target: Fraction, cap: int
) -> list[int] | None:
    spend = _ProportionalCutWork(_BOUNDED_PROFILE_WORK_LIMIT)
    spend(len(floors) + sum(map(len, binding)))
    faces, costs, minima, rows = _proportional_cut_blocks(binding, floors)
    cap = min(cap, _uniform_chart_budget_bound(binding, floors, target))
    local_floor = sum(map(sum, minima))
    cap -= sum(floors) - local_floor
    links, hard_floors = _proportional_block_cut_floors(rows, costs, minima, target, cap - local_floor, spend)
    hard_floor_total = sum(hard_floors)
    slack = cap - hard_floor_total
    if slack < 0:
        return None
    # The heap allocator charges one unit per extra row. With a bulk
    # allocation the first n.bit_length() * width extra rows trigger at most
    # 3 * n.bit_length() - 1 threshold scans of width entries, leaving at
    # most width rows for the heap.
    spend.reconstruction_fixed_work = sum(map(len, minima)) + 3 * (hard_floor_total - local_floor)
    spend.reconstruction_row_allowance = slack
    caps = [floor + slack for floor in hard_floors]
    # Every admitted block total is at most its cap. With b bits and w
    # faces, either the heap costs at most w*b or the bulk scans and
    # final heap together cost at most 3*w*b, after the initial w units.
    spend.reconstruction_bulk_work = sum(
        len(block) * (1 + 3 * block_cap.bit_length()) for block, block_cap in zip(minima, caps, strict=True)
    )
    totals = _minimum_proportional_cut_totals(links, minima, costs, hard_floors, caps, target, spend)
    if totals is None or sum(totals) > cap:
        return None
    result = floors.copy()
    for indices, lo, values, total in zip(faces, minima, costs, totals, strict=True):
        for i, count in zip(indices, _minimum_risk_counts(total, lo, values, charge=spend), strict=True):
            result[i] = count
    return result


def _one_row_proportional_block_cover(
    links: Sequence[Sequence[tuple[int, Fraction, Fraction]]],
    floors: Sequence[int],
    left: Sequence[int],
    score: Callable[[int, int], Fraction],
    target: Fraction,
    spend: Callable[[int], None],
) -> tuple[int, ...] | None:
    neighbors: list[set[int]] = [set() for _ in floors]
    for i in left:
        for j, a, b in links[i]:
            spend(1)
            first, second = a * score(i, floors[i]), b * score(j, floors[j])
            if first + second <= target:
                continue
            if a * score(i, floors[i] + 1) + second > target or first + b * score(j, floors[j] + 1) > target:
                return None
            neighbors[i].add(j)
            neighbors[j].add(i)
    cover = _matching_cover(left, [sorted(row) for row in neighbors], [-1] * len(floors), spend)
    return tuple(floor + (i in cover) for i, floor in enumerate(floors))


def _minimum_proportional_cut_totals(
    links: Sequence[Sequence[tuple[int, Fraction, Fraction]]],
    minima: list[list[int]],
    costs: list[list[Fraction]],
    hard_floors: list[int],
    caps: list[int],
    target: Fraction,
    spend: _ProportionalCutWork,
) -> tuple[int, ...] | None:
    @lru_cache(maxsize=4096)
    def score(i: int, count: int) -> Fraction:
        if len(costs[i]) == 1:
            return costs[i][0] / count
        counts = _minimum_risk_counts(count, minima[i], costs[i], charge=spend)
        return sum((value / n for value, n in zip(costs[i], counts, strict=True)), Fraction(0))

    def required(i: int, j: int, first: Fraction, second: Fraction, count: int) -> int:
        spend(1)
        residual = (target - first * score(i, count)) / second
        if residual <= 0:
            return caps[j] + 1
        if len(costs[j]) == 1:
            return min(caps[j] + 1, max(hard_floors[j], math.ceil(costs[j][0] / residual)))
        minimum = _minimum_target_risk_budget(costs[j], minima[j], residual, total_cap=caps[j], charge=spend)
        return max(hard_floors[j], minimum)

    return _solve_proportional_cut_totals(links, hard_floors, caps, score, required, target, spend)


def _solve_proportional_cut_totals(
    links: Sequence[Sequence[tuple[int, Fraction, Fraction]]],
    hard_floors: list[int],
    caps: list[int],
    score: Callable[[int, int], Fraction],
    required: Callable[[int, int, Fraction, Fraction, int], int],
    target: Fraction,
    spend: _ProportionalCutWork,
) -> tuple[int, ...] | None:
    try:
        left = _left_vertices([[j for j, _, _ in row] for row in links])
    except _NonBipartiteSupport:
        allowance = caps[0] - hard_floors[0]
        if allowance < 2 and _pair_charts_exceed_allowance(links, hard_floors, score, target, allowance, spend):
            return None
        result = _minimum_two_row_block_cover(links, hard_floors, score, target, spend)
        if result is None:
            try:
                result = _minimum_mixed_row_block_cover(links, hard_floors, score, target, spend, maximum=allowance)
            except _PairDemandExceedsAllowance:
                return None
        if result is not None or _pair_charts_exceed_allowance(links, hard_floors, score, target, allowance, spend):
            return result
        raise
    fixed = caps == hard_floors
    if not fixed:
        cover = _one_row_proportional_block_cover(links, hard_floors, left, score, target, spend)
        if cover is not None:
            return cover
    if any(first * score(i, caps[i]) + second * score(j, caps[j]) > target for i in left for j, first, second in links[i]):
        return None
    if fixed:
        return tuple(hard_floors)
    return _minimum_proportional_threshold_cut(links, hard_floors, caps, set(left), score, required, target, spend)


def _minimum_many_face_robust_counts(
    binding: Sequence[_SparseProfile],
    floors: list[int],
    target: Fraction,
    *,
    maximum_total: int | None = None,
    charge: Callable[[int], None] | None = None,
) -> Sequence[int]:
    if len(binding) == 1:
        return _minimum_single_profile_counts(binding[0], floors, target)
    cover = _minimum_interval_robust_counts(binding, floors, target, charge=charge)
    if cover is not None:
        return cover
    if any(len(profile) > 2 for profile in binding):
        shared = _minimum_shared_robust_counts(binding, floors, target, maximum_total=maximum_total, charge=charge)
        if shared is not None:
            return shared
    if maximum_total is not None and _singleton_star_cap_rejects(binding, floors, target, maximum_total, charge=charge):
        raise ValueError(_ROBUST_ALLOWANCE_ERROR)
    return _minimum_edge_profile_robust_counts(binding, floors, target, charge=charge)


def _fold_unary_risk_profiles(binding: Sequence[_SparseProfile], floors: list[int], target: Fraction) -> list[_SparseProfile]:
    """Raise each unary floor, then keep the constraints that still bind."""
    remaining = []
    for profile in binding:
        if len(profile) == 1:
            index, cost = profile[0]
            floors[index] = max(floors[index], math.ceil(cost / target))
        else:
            remaining.append(profile)
    return [profile for profile in remaining if sum(cost / floors[i] for i, cost in profile) > target]


def _robust_profile_components(
    binding: Sequence[_SparseProfile],
) -> Iterator[tuple[list[int], list[_SparseProfile]]]:
    incidence: dict[int, list[int]] = defaultdict(list)
    for index, profile in enumerate(binding):
        for face, _ in profile:
            incidence[face].append(index)
    visited: set[int] = set()
    for start in range(len(binding)):
        if start in visited:
            continue
        pending = [start]
        faces: set[int] = set()
        profiles = []
        while pending:
            index = pending.pop()
            if index in visited:
                continue
            visited.add(index)
            profile = binding[index]
            profiles.append(profile)
            for face, _ in profile:
                if face not in faces:
                    faces.add(face)
                    pending.extend(incidence[face])
        indices = sorted(faces)
        local = {face: local_index for local_index, face in enumerate(indices)}
        yield indices, [tuple((local[face], cost) for face, cost in profile) for profile in profiles]


def _minimum_robust_component_counts(
    binding: Sequence[_SparseProfile],
    floors: list[int],
    target: Fraction,
    *,
    maximum_total: int | None = None,
    charge: Callable[[int], None] | None = None,
) -> Sequence[int]:
    if len(floors) > 2:
        return _minimum_many_face_robust_counts(binding, floors, target, maximum_total=maximum_total, charge=charge)
    two_face_costs = []
    for profile in binding:
        pair = dict(profile)
        two_face_costs.append((pair.get(0, Fraction(0)), pair.get(1, Fraction(0))))
    counts = _minimum_two_face_robust_counts(
        two_face_costs, (floors[0], floors[1]), target, maximum_total=maximum_total, charge=charge
    )
    if counts is None:
        raise ValueError(_ROBUST_ALLOWANCE_ERROR)
    return counts


def _profile_meets_robust_allowance(
    profile: _SparseProfile, floors: list[int], target: Fraction, allowance: int, charge: Callable[[int], None] | None = None
) -> bool:
    costs = [cost for _, cost in profile]
    minima = [floors[i] for i, _ in profile]
    limit = sum(minima) + allowance
    equal = math.ceil(sum(costs) / target)
    if limit >= sum(max(floor, equal) for floor in minima):
        return True
    allocate = _minimum_risk_counts if charge is None else partial(_minimum_risk_counts, charge=charge)
    candidate = allocate(limit, minima, costs)
    return sum(cost / count for cost, count in zip(costs, candidate, strict=True)) <= target


def _bounded_counts_with_proportional_cut(
    binding: Sequence[_SparseProfile],
    floors: list[int],
    target: Fraction,
    allowance: int,
    charge: Callable[[int], None] | None,
) -> Sequence[int] | None:
    try:
        return _minimum_bounded_robust_counts(binding, floors, target, allowance, charge=charge)
    except _BoundedRobustWorkLimit:
        if charge is not None or not any(len(profile) > 2 for profile in binding):
            raise
        try:
            return _minimum_proportional_bipartite_counts(binding, floors, target, sum(floors) + allowance)
        except (_NonBipartiteSupport, _RobustSpecializationUnavailable):
            pass
        raise


def _minimum_robust_component_with_allowance(
    binding: Sequence[_SparseProfile],
    floors: list[int],
    target: Fraction,
    allowance: int,
    *,
    charge: Callable[[int], None] | None = None,
    allow_enumeration: bool = True,
) -> Sequence[int]:
    if len(binding) == 1:
        return _minimum_single_profile_counts(binding[0], floors, target, maximum_total=sum(floors) + allowance, charge=charge)
    if not allowance or (
        len(floors) > 2
        and any(not _profile_meets_robust_allowance(profile, floors, target, allowance, charge) for profile in binding)
    ):
        raise ValueError(_ROBUST_ALLOWANCE_ERROR)
    maximum_total = sum(floors) + allowance
    counts: Sequence[int] | None
    try:
        counts = _minimum_robust_component_counts(binding, floors, target, maximum_total=maximum_total, charge=charge)
    except _RobustSpecializationUnavailable:
        if not allow_enumeration:
            raise
        counts = _bounded_counts_with_proportional_cut(binding, floors, target, allowance, charge)
    if counts is None or sum(counts) > maximum_total:
        raise ValueError(_ROBUST_ALLOWANCE_ERROR)
    return counts


def _allocate_robust_profile_counts(
    binding: Sequence[_SparseProfile],
    floors: list[int],
    target: Fraction,
    allowance: int | None,
    *,
    bounded_solver: Callable[
        [list[_SparseProfile], list[int], Fraction, int], Sequence[int]
    ] = _minimum_robust_component_with_allowance,
) -> list[int]:
    budget = sum(floors) + allowance if allowance is not None else None
    floors = floors.copy()
    binding = _fold_unary_risk_profiles(binding, floors, target)
    allowance = budget - sum(floors) if budget is not None else None
    if allowance is not None and allowance < 0:
        raise ValueError(_ROBUST_ALLOWANCE_ERROR)
    counts = floors.copy()
    for indices, profiles in _robust_profile_components(binding):
        local_floors = [floors[i] for i in indices]
        if allowance is None:
            local_counts = _minimum_robust_component_counts(profiles, local_floors, target)
        else:
            local_counts = bounded_solver(profiles, local_floors, target, allowance)
            allowance -= sum(local_counts) - sum(local_floors)
        for i, count in zip(indices, local_counts, strict=True):
            counts[i] = count
    return counts


def _robust_target_scales(targets: _RiskTarget | Sequence[_RiskTarget], size: int) -> tuple[Fraction, list[Fraction]]:
    if isinstance(targets, Sequence):
        if len(targets) != size:
            raise ValueError("Provide one risk target per evaluation profile.")
        values = [_positive_risk_target(target) for target in targets]
        common = values[0]
        return common, [common / target for target in values]
    return _positive_risk_target(targets), [Fraction(1)] * size


def minimum_robust_skeleton_risk_counts(
    space: BezierSpace,
    target_risk: _RiskTarget | Sequence[_RiskTarget],
    evaluation_weight_profiles: Sequence[_CellWeights | None],
    *,
    max_additional_rows: int | None = None,
) -> dict[int | tuple[int, ...], int]:
    """Find minimum-budget counts that meet the target for every evaluation profile.

    Parameters
    ----------
    space
        A space with one or two active skeleton faces, or with
        a supported family of disjoint, shared-face, interval, or pair profiles.
    target_risk
        Positive common target for the population-Gram approximation,
        or one positive target per evaluation profile in the same order.
        Pass a Fraction to specify an exact rational threshold.
    evaluation_weight_profiles
        A nonempty sequence of evaluation weight mappings. Each mapping
        defines its own chart distribution. An entry of None uses the
        default distribution for that profile.
    max_additional_rows
        Nonnegative allowance above the proper-control floors.
        When supplied, use a bounded exact search for any supports.

    Returns
    -------
    dict of int or tuple of int to int
        Per-face counts, keyed by cell ID or by bare face vertex tuple.
        Their sum is the least feasible total.

    Raises
    ------
    TypeError
        If the space is not a BezierSpace.
    ValueError
        If the space, risk target, or evaluation profiles are invalid,
        if profiles with more than two active faces are outside the supported
        cases, or if an exact search exceeds its work limit. Also
        raised when no design fits the requested additional rows.

    Notes
    -----
    The risk constraints use the computed float64 per-face coefficients
    for each profile, with rational comparisons at the threshold.
    If the floor counts already meet every constraint, they are optimal.
    Profiles supported on a single face raise that face's floor.
    Disconnected components of the remaining profile supports are
    solved independently.
    If the supports overlap only at one face, the solver can examine
    only the shared counts at which a private budget decreases.
    When one extra row anywhere in a binding profile's support meets its
    constraint, an interval support in fitting order can be handled by
    choosing its right endpoint in an earliest-ending interval search.
    With more than two active faces, a pair of positive coefficients
    in a profile defines an edge of the support graph. For bipartite
    graphs, a cut over count thresholds handles weighted pair profiles
    and individual floors. With unit floors and equal half-weight edge
    profiles, targets in [3/4, 1) use a minimum vertex cover, including
    on nonbipartite graphs within the exact search work limit. More
    generally, any binding pair whose target is met by raising either
    endpoint one row gives the same vertex cover constraint.
    With a finite row allowance, the bounded search can also recognize
    proportional blocks of fitting faces. When every binding profile uses
    at most two blocks and those pairs form a bipartite graph, a cut over
    block subtotals can certify the exact budget.
    When every binding pair needs exactly two extra rows from either
    block alone, matching on the doubled block graph also certifies
    the budget, including on nonbipartite support graphs.
    """
    single = _single_skeleton(space)
    if not isinstance(evaluation_weight_profiles, Sequence) or not evaluation_weight_profiles:
        raise ValueError("evaluation_weight_profiles must be a nonempty sequence of weight mappings.")
    target, scales = _robust_target_scales(target_risk, len(evaluation_weight_profiles))
    if single:
        _count_budget_cell(space)
    faces, floors, binding = _binding_robust_profiles(space, single, evaluation_weight_profiles, target, scales)
    allowance = _integer(max_additional_rows, "max_additional_rows") if max_additional_rows is not None else None
    counts = _allocate_robust_profile_counts(binding, floors, target, allowance)
    return dict(zip(faces, counts, strict=True))


def _probability_interval(bound: tuple[float | int | Fraction, float | int | Fraction]) -> tuple[Fraction, Fraction]:
    message = "Each evaluation weight interval must satisfy 0 <= lower <= upper <= 1."
    if (
        not isinstance(bound, tuple)
        or len(bound) != 2
        or any(isinstance(value, bool) or not isinstance(value, (float, int, Fraction)) for value in bound)
    ):
        raise ValueError(message)
    try:
        lo, hi = Fraction(bound[0]), Fraction(bound[1])
    except (ValueError, OverflowError) as error:
        raise ValueError(message) from error
    lo, hi = (Fraction(int(value.numerator), int(value.denominator)) for value in (lo, hi))
    if not 0 <= lo <= hi <= 1:
        raise ValueError(message)
    return lo, hi


def _box_weight_intervals(
    space: BezierSpace, evaluation_weight_bounds: _WeightBounds, point_cells: bool
) -> dict[int, tuple[Fraction, Fraction]]:
    message = (
        "evaluation_weight_bounds must give one interval per point cell."
        if point_cells
        else "evaluation_weight_bounds must map each evaluated chart to one interval."
    )
    if not isinstance(evaluation_weight_bounds, Mapping):
        raise ValueError(message)
    bounds: dict[int, tuple[Fraction, Fraction]] = {}
    for cell, bound in evaluation_weight_bounds.items():
        cid = space.cell_id(cell)
        if cid in bounds:
            raise ValueError(message)
        bounds[cid] = _probability_interval(bound)
    return bounds


def _minimum_fixed_weight_counts(
    weights: list[Fraction], floors: list[int], target: Fraction, allowance: int
) -> list[int] | None:
    limit = sum(floors) + allowance
    uniform = math.ceil(sum(weights) / target)
    if limit < sum(max(floor, uniform) for floor in floors):
        at_limit = _minimum_risk_counts(limit, floors, weights)
        if sum(weight / count for weight, count in zip(weights, at_limit, strict=True)) > target:
            return None
    budget = _minimum_target_risk_budget(weights, floors, target)
    return _minimum_risk_counts(budget, floors, weights)


def _minimum_two_point_box_counts(lower: list[Fraction], upper: list[Fraction], target: Fraction) -> list[int]:
    left = max(lower[0], 1 - upper[1])
    right = min(upper[0], 1 - lower[1])
    profiles = [(left, 1 - left), (right, 1 - right)]
    return list(_minimum_two_face_robust_counts(profiles, (1, 1), target))


def _dense_chart_risk_row(
    space: BezierSpace, stages: Mapping[int, tuple[int, ...]], owners: dict[int, int], chart: int
) -> dict[int, float]:
    try:
        dense_stages, positions, propagation, blocks, _ = _assembled_risk_system(space, stages, owners, [chart])
        stage_for_control = {control: i for i, (_, proper) in enumerate(dense_stages) for control in proper}
        row = _assembled_chart_trace(space.cells[chart], positions, dense_stages, propagation, blocks, stage_for_control)
        scores = _weight_assembled_trace(row, 1.0)
        if not torch.isfinite(scores).all():
            raise ValueError("assembled risk is not finite in float64.")
        return {cid: score for (cid, _), score in zip(dense_stages, scores.tolist(), strict=True) if score}
    except torch.linalg.LinAlgError as error:
        raise ValueError("assembled risk is unreliable in float64: a Gram factorization failed.") from error


def _box_chart_risk_rows(
    space: BezierSpace, stages: Sequence[tuple[int, tuple[int, ...]]], charts: list[int]
) -> Iterator[dict[int, float]]:
    @cache
    def factor_coefficients(n_factors: int) -> Callable[[int, int], tuple[float, ...]]:
        return _incidence_factor_coefficients(n_factors, 1)

    owners = {control: cid for cid, proper in stages for control in proper}
    stage_controls = dict(stages)
    closed = _closed_chart_risk_terms(space, owners, charts, factor_coefficients, _ASSEMBLED_RISK_ENTRIES)
    for chart, terms in zip(charts, closed, strict=True):
        if terms is None:
            yield _dense_chart_risk_row(space, stage_controls, owners, chart)
            continue
        contributions: dict[int, list[float]] = {}
        for owner, value in terms:
            contributions.setdefault(owner, []).append(value)
        yield {cid: math.fsum(values) for cid, values in contributions.items()}


def _minimum_box_profile_counts(
    profiles: Sequence[_SparseProfile],
    minima: list[int],
    target: Fraction,
    allowance: int,
    *,
    charge: Callable[[int], None] | None = None,
) -> list[int] | None:
    try:
        if charge is None:
            return _allocate_robust_profile_counts(profiles, minima, target, allowance)
        solve = partial(_minimum_robust_component_with_allowance, charge=charge)
        return _allocate_robust_profile_counts(profiles, minima, target, allowance, bounded_solver=solve)
    except ValueError as error:
        if str(error) == _ROBUST_ALLOWANCE_ERROR:
            return None
        raise


def _combine_chart_profiles(profiles: Sequence[_SparseProfile], weights: Sequence[Fraction]) -> _SparseProfile:
    combined: defaultdict[int, Fraction] = defaultdict(Fraction)
    for profile, mass in zip(profiles, weights, strict=True):
        if mass:
            for face, cost in profile:
                combined[face] += mass * cost
    return tuple(sorted(combined.items()))


def _box_endpoint_mixture_profiles(
    endpoints: list[_SparseProfile],
    minima: list[int],
    budget: int,
    charge: Callable[[int], None] | None = None,
) -> tuple[_SparseProfile, ...]:
    first, second = map(dict, endpoints)
    support = sorted(first.keys() | second.keys())
    zero = Fraction(0)
    a, b = [first.get(i, zero) for i in support], [second.get(i, zero) for i in support]
    floors = [minima[i] for i in support]
    budget -= sum(minima) - sum(floors)
    lo, hi = Fraction(0), Fraction(1)

    def profile(weight: Fraction) -> _SparseProfile:
        return _combine_chart_profiles(endpoints, (weight, 1 - weight))

    allocate = _minimum_risk_counts if charge is None else partial(_minimum_risk_counts, charge=charge)
    for _ in range(min(192, budget.bit_length() + 12)):
        weight = (lo + hi) / 2
        costs = [weight * start + (1 - weight) * end for start, end in zip(a, b, strict=True)]
        plan = allocate(budget, floors, costs)
        direction = sum(((start - end) / n for start, end, n in zip(a, b, plan, strict=True)), zero)
        if not direction:
            return (profile(weight),)
        if direction > 0:
            lo = weight
        else:
            hi = weight
    weight = (lo + hi) / 2
    return tuple(dict.fromkeys((profile(weight.limit_denominator(1024)), profile(weight))))


def _tied_box_endpoint_counts(
    fixed: _SparseProfile,
    endpoints: Sequence[_SparseProfile],
    minima: list[int],
    witness: list[int],
    target: Fraction,
    charge: Callable[[int], None] | None,
) -> list[int] | None:
    first, second = map(dict, endpoints)
    support = sorted(first.keys() | second.keys())
    costs = dict(fixed)
    zero = Fraction(0)
    selected = _tied_endpoint_counts(
        [costs.get(i, zero) for i in support],
        [first.get(i, zero) for i in support],
        [second.get(i, zero) for i in support],
        [minima[i] for i in support],
        [witness[i] for i in support],
        target,
        charge=charge,
    )
    if selected is None:
        return None
    plan = witness.copy()
    for i, value in zip(support, selected, strict=True):
        plan[i] = value
    return plan


def _try_box_endpoint_certificates(
    endpoints: list[_SparseProfile],
    minima: list[int],
    target: Fraction,
    allowance: int,
    *,
    charge: Callable[[int], None] | None = None,
    meter_probes: bool = True,
) -> tuple[bool, list[int] | None, tuple[_SparseProfile, list[int]] | None]:
    probe_charge = charge if meter_probes else None
    spend = probe_charge or (lambda _: None)
    solve = _minimum_box_profile_counts if probe_charge is None else partial(_minimum_box_profile_counts, charge=probe_charge)
    tested: set[_SparseProfile] = set()
    mean = _combine_chart_profiles(endpoints, (Fraction(1, 2), Fraction(1, 2)))
    trials = (*endpoints, mean)
    budget = sum(minima)
    best_risk = Fraction(0)
    bound: tuple[_SparseProfile, list[int]] | None = None
    for _ in range(8):
        previous = budget
        for fixed in trials:
            if fixed in tested:
                continue
            tested.add(fixed)
            spend(len(fixed))
            witness = solve((fixed,), minima, target, allowance)
            if witness is None:
                return True, None, None
            first, second = endpoints
            risk_first = sum((cost / witness[i] for i, cost in first), Fraction(0))
            risk_second = sum((cost / witness[i] for i, cost in second), Fraction(0))
            if max(risk_first, risk_second) <= target:
                return True, witness, None
            tied = _tied_box_endpoint_counts(fixed, endpoints, minima, witness, target, charge)
            if tied is not None:
                return True, tied, None
            total = sum(witness)
            mixture_risk = sum((cost / witness[i] for i, cost in fixed), Fraction(0))
            if total >= budget and (bound is None or total > budget or mixture_risk > best_risk):
                budget = total
                best_risk = mixture_risk
                bound = fixed, witness
        if allowance <= 512 or budget == previous:
            break
        trials = _box_endpoint_mixture_profiles(endpoints, minima, budget, probe_charge)
    return False, None, bound


def _minimum_box_endpoint_counts_near_bound(
    endpoints: list[_SparseProfile],
    minima: list[int],
    target: Fraction,
    allowance: int,
    bound: tuple[_SparseProfile, list[int]],
    charge: Callable[[int], None],
    *,
    meter_probes: bool = True,
) -> list[int] | None:
    fixed, witness = bound
    mixture, first, second = [[Fraction(0)] * len(minima) for _ in range(3)]
    for costs, profile in zip((mixture, first, second), (fixed, *endpoints), strict=True):
        for i, cost in profile:
            costs[i] = cost

    budget = sum(witness)

    probe_charge = charge if meter_probes else None
    allocate_group = _minimum_risk_counts if probe_charge is None else partial(_minimum_risk_counts, charge=probe_charge)

    def allocate(total: int, floors: list[int]) -> list[int]:
        return allocate_group(total, floors, mixture)

    def solve(raised: list[int], remaining: int) -> list[int] | None:
        start = sum(raised)
        low, high = max(start, budget), start + remaining

        def at(total: int) -> list[int] | None:
            optimum = allocate(total, raised)
            return _mixture_slice_counts(
                mixture, (first, second), raised, optimum, target, allocate_group, charge, meter_probes=meter_probes
            )

        counts = at(high)
        if counts is None:
            return None
        while low < high:
            middle = (low + high) // 2
            candidate = at(middle)
            if candidate is None:
                low = middle + 1
            else:
                counts, high = candidate, middle
        return counts

    def feasible_at(cap: int) -> list[int] | None:
        counts = witness.copy() if cap == budget else allocate(cap, minima)
        return _endpoint_transfer_counts(first, second, minima, counts, target, charge=probe_charge)

    tangent_reference = allocate(max(sum(minima), budget - 1), minima)
    return _minimum_counts_near_mixture_bound(
        mixture,
        (first, second),
        tangent_reference,
        minima,
        witness,
        target,
        allowance,
        solve,
        feasible_at,
        probe_charge or (lambda _: None),
    )


def _minimum_box_endpoint_counts(
    endpoints: list[_SparseProfile],
    minima: list[int],
    target: Fraction,
    allowance: int,
    *,
    charge: Callable[[int], None] | None = None,
) -> list[int] | None:
    solve = _minimum_box_profile_counts if charge is None else partial(_minimum_box_profile_counts, charge=charge)
    first, second = endpoints
    a, b = dict(first), dict(second)
    if all(cost <= b.get(i, 0) for i, cost in first):
        return solve((second,), minima, target, allowance)
    if all(cost <= a.get(i, 0) for i, cost in second):
        return solve((first,), minima, target, allowance)
    if len(a.keys() | b.keys()) > 2:
        spend = charge or _endpoint_slice_charger(_BOUNDED_PROFILE_WORK_LIMIT)
        resolved, counts, bound = _try_box_endpoint_certificates(
            endpoints, minima, target, allowance, charge=spend, meter_probes=charge is not None
        )
        if resolved:
            return counts
        if bound is not None:
            return _minimum_box_endpoint_counts_near_bound(
                endpoints, minima, target, allowance, bound, spend, meter_probes=charge is not None
            )
    return solve(endpoints, minima, target, allowance)


def _minimum_box_component_with_allowance(
    binding: list[_SparseProfile],
    floors: list[int],
    target: Fraction,
    allowance: int,
    *,
    charge: Callable[[int], None] | None = None,
) -> Sequence[int]:
    if len(binding) == 2 and len(dict(binding[0]).keys() & dict(binding[1]).keys()) > 1:
        counts = _minimum_box_endpoint_counts(binding, floors, target, allowance, charge=charge)
        if counts is None:
            raise ValueError(_ROBUST_ALLOWANCE_ERROR)
        return counts
    return _minimum_robust_component_with_allowance(binding, floors, target, allowance, charge=charge)


def _minimum_unrestricted_box_counts(
    profiles: list[_SparseProfile],
    floors: list[int],
    target: Fraction,
    allowance: int,
    *,
    charge: Callable[[int], None] | None = None,
) -> list[int] | None:
    try:
        return _allocate_robust_profile_counts(
            list(dict.fromkeys(profiles)),
            floors,
            target,
            allowance,
            bounded_solver=partial(_minimum_box_component_with_allowance, charge=charge),
        )
    except ValueError as error:
        if str(error) == _ROBUST_ALLOWANCE_ERROR:
            return None
        raise


def _sparse_box_round_work(profiles: Sequence[_SparseProfile]) -> int:
    size = len(profiles)
    return size * (1 + (size - 1).bit_length()) + sum(map(len, profiles))


def _minimum_separated_box_counts(
    profiles: Sequence[_SparseProfile],
    minima: list[int],
    lower: Sequence[Fraction],
    upper: Sequence[Fraction],
    target: Fraction,
    allowance: int,
    floor_weights: list[Fraction] | None = None,
) -> list[int] | None:
    charge = _endpoint_slice_charger(_BOUNDED_PROFILE_WORK_LIMIT)
    round_work = _sparse_box_round_work(profiles)
    charge(round_work)
    indices = sorted({i for profile in profiles for i, _ in profile})
    positions = {i: j for j, i in enumerate(indices)}
    profiles = [tuple((positions[i], cost) for i, cost in profile) for profile in profiles]
    local_floors = [minima[i] for i in indices]
    counts = local_floors
    constraints: list[_SparseProfile] = []
    capacities = [hi - lo for lo, hi in zip(lower, upper, strict=True)]
    remaining = 1 - sum(lower, Fraction(0))
    weights = floor_weights
    while True:
        if weights is None:
            scores = [sum((cost / counts[i] for i, cost in profile), Fraction(0)) for profile in profiles]
            weights = _maximizing_chart_weights(scores, lower, capacities, remaining)
            if sum((weight * risk for weight, risk in zip(weights, scores, strict=True)), Fraction(0)) <= target:
                restored = minima.copy()
                for i, count in zip(indices, counts, strict=True):
                    restored[i] = count
                return restored

        violated = _combine_chart_profiles(profiles, weights)
        weights = None
        coefficients = dict(violated)
        constraints = [profile for profile in constraints if any(cost > coefficients.get(i, 0) for i, cost in profile)]
        constraints.append(violated)
        candidate = _minimum_unrestricted_box_counts(constraints, local_floors, target, allowance, charge=charge)
        if candidate is None:
            return None
        counts = candidate
        charge(round_work + sum(map(len, constraints)))


def _try_symmetric_shared_box_counts(
    profiles: list[_SparseProfile],
    minima: list[int],
    lower: list[Fraction],
    upper: list[Fraction],
    target: Fraction,
    allowance: int,
    *,
    floor_weights: list[Fraction] | None = None,
) -> tuple[bool, list[int] | None]:
    if lower.count(lower[0]) != len(profiles) or upper.count(upper[0]) != len(profiles):
        return False, None
    # The multi-face inverse builds a dense averaged profile. Large
    # chart boxes can use sparse separation directly.
    if sum(map(len, profiles)) > 65_536 and any(len(profile) != 2 for profile in profiles):
        return False, None
    # A concentrated box preserves the existing sparse search, which
    # can certify the optimum without constructing a dense profile.
    if len(profiles[0]) > 2 and not lower[0] and (len(profiles) // 2) * upper[0] >= 1:
        try:
            return True, _minimum_separated_box_counts(profiles, minima, lower, upper, target, allowance, floor_weights)
        except ValueError as error:
            if str(error) != "The bounded robust target search exceeds its work limit.":
                raise
            certified, counts = _try_dense_symmetric_box_counts(profiles, minima, lower[0], upper[0], target, allowance)
            if certified:
                return True, counts
            raise
    return _try_dense_symmetric_box_counts(profiles, minima, lower[0], upper[0], target, allowance)


def _try_dense_symmetric_box_counts(
    profiles: list[_SparseProfile],
    minima: list[int],
    lower: Fraction,
    upper: Fraction,
    target: Fraction,
    allowance: int,
) -> tuple[bool, list[int] | None]:
    support = _symmetric_shared_chart_support(profiles, minima)
    if support is None:
        return False, None
    try:
        counts = _minimum_symmetric_shared_chart_counts(
            support, minima, lower, upper, target, allowance, _minimum_risk_counts, _minimum_target_risk_budget
        )
    except ValueError as error:
        if str(error) != "The bounded robust target search exceeds its work limit.":
            raise
        return False, None
    return True, counts


def _greatest_chart_profile(profiles: list[_SparseProfile]) -> _SparseProfile | None:
    candidate = max(profiles, key=lambda profile: sum(cost for _, cost in profile))
    coefficients = dict(candidate)
    if all(cost <= coefficients.get(i, 0) for profile in profiles for i, cost in profile):
        return candidate
    return None


def _try_unrestricted_duplicate_chart_counts(
    profiles: list[_SparseProfile], floors: list[int], target: Fraction, allowance: int
) -> tuple[bool, list[int] | None]:
    charge = _endpoint_slice_charger(_BOUNDED_PROFILE_WORK_LIMIT)
    greatest = _greatest_chart_profile(profiles)
    try:
        if greatest is not None:
            return True, _minimum_box_profile_counts((greatest,), floors, target, allowance, charge=charge)
        solve = partial(_minimum_robust_component_with_allowance, charge=charge, allow_enumeration=False)
        return True, _allocate_robust_profile_counts(profiles, floors, target, allowance, bounded_solver=solve)
    except _RobustSpecializationUnavailable:
        return False, None
    except ValueError as error:
        if str(error) == _ROBUST_ALLOWANCE_ERROR:
            return True, None
        if str(error) != "The bounded robust target search exceeds its work limit.":
            raise
        return False, None


def _opposite_two_face_order(profiles: Sequence[_SparseProfile]) -> bool:
    if len(profiles) < 2 or len(profiles[0]) != 2 or len(profiles[-1]) != 2:
        return False
    ordered = profiles if profiles[0][0][1] > profiles[-1][0][1] else reversed(profiles)
    return all(
        len(right) == 2
        and left[0][0] == right[0][0]
        and left[1][0] == right[1][0]
        and left[0][1] > right[0][1]
        and left[1][1] < right[1][1]
        for left, right in pairwise(ordered)
    )


def _dominance_capacity_units(
    capacities: Sequence[Fraction], active: Sequence[int]
) -> tuple[Fraction, Sequence[int | Fraction]]:
    capacity = capacities[active[0]]
    if all(capacities[i] == capacity for i in active):
        return capacity, (1,) * len(capacities)
    denominator = 1
    for i in active:
        divisor = capacities[i].denominator
        # Keep integer prefix arithmetic bounded on incommensurate inputs.
        if divisor.bit_length() > 64:
            return Fraction(1), capacities
        denominator = math.lcm(denominator, divisor)
        if denominator.bit_length() > 64:
            return Fraction(1), capacities
    increments = [0] * len(capacities)
    for i in active:
        value = capacities[i]
        increments[i] = value.numerator * (denominator // value.denominator)
    return Fraction(1, denominator), increments


def _two_face_dominance_upper(
    profiles: Sequence[_SparseProfile],
    lower: Sequence[Fraction],
    upper: Sequence[Fraction],
    capacities: Sequence[Fraction],
    remaining: Fraction,
    active: Sequence[int],
    work_limit: int,
) -> tuple[Fraction, ...] | None:
    size = len(active)
    if 2 * size > work_limit:
        return None
    support = tuple(face for face, _ in profiles[active[0]])
    if len(support) != 2 or any(tuple(face for face, _ in profiles[i]) != support for i in active):
        return None
    first, second = profiles[active[0]]
    total = first[1] + second[1]
    if all(profiles[i][0][1] + profiles[i][1][1] == total for i in active):
        return tuple(upper)
    scale, increments = _dominance_capacity_units(capacities, active)
    if increments is capacities and 2 * size * (1 + size.bit_length()) > work_limit:
        return None

    order = sorted(active, key=lambda i: (profiles[i][0][1], profiles[i][1][1], -i), reverse=True)
    if _opposite_two_face_order([profiles[i] for i in order]):
        return tuple(upper)
    levels = sorted({profiles[i][1][1] for i in active}, reverse=True)
    positions = {cost: j for j, cost in enumerate(levels, 1)}
    mass: list[int | Fraction] = [0] * (len(levels) + 1)
    capped = list(upper)
    for i in order:
        position = positions[profiles[i][1][1]]
        occupied: int | Fraction = 0
        # Each prefix queries previously seen charts with second cost at least this large.
        j = position
        while j:
            occupied += mass[j]
            j -= j & -j
        capped[i] = min(upper[i], lower[i] + max(Fraction(0), remaining - scale * occupied))
        j = position
        while j < len(mass):
            mass[j] += increments[i]
            j += j & -j
    return tuple(capped)


def _dominance_restricted_chart_upper(
    profiles: Sequence[_SparseProfile],
    lower: Sequence[Fraction],
    upper: Sequence[Fraction],
    *,
    work_limit: int = 65_536,
) -> tuple[Fraction, ...]:
    """Restrict optional chart mass using coefficientwise larger profiles."""
    remaining = 1 - sum(lower, Fraction(0))
    if not remaining:
        return tuple(upper)
    active = [i for i, (lo, hi) in enumerate(zip(lower, upper, strict=True)) if hi > lo]
    capacities = [hi - lo for lo, hi in zip(lower, upper, strict=True)]
    if len(active) < 2:
        return tuple(upper)
    two_face = _two_face_dominance_upper(profiles, lower, upper, capacities, remaining, active, work_limit)
    if two_face is not None:
        return two_face
    totals = [sum((cost for _, cost in profile), Fraction(0)) for profile in profiles]
    # Distinct nonnegative profiles with the same total cannot dominate each other.
    if len({totals[i] for i in active}) == 1:
        return tuple(upper)
    # Bound the optional sparse pairwise scan by the amount of input.
    work_limit = min(work_limit, 8 * sum(1 + len(profiles[i]) for i in active))
    priority = [(total, -i) for i, total in enumerate(totals)]
    return _indexed_dominance_upper(profiles, lower, upper, capacities, remaining, active, priority, work_limit)


def _indexed_dominance_upper(
    profiles: Sequence[_SparseProfile],
    lower: Sequence[Fraction],
    upper: Sequence[Fraction],
    capacities: Sequence[Fraction],
    remaining: Fraction,
    active: Sequence[int],
    priority: Sequence[tuple[Fraction, int]],
    work_limit: int,
) -> tuple[Fraction, ...]:
    members: dict[int, list[int]] = defaultdict(list)
    rows = [dict(profile) for profile in profiles]
    ordered = sorted(active, key=priority.__getitem__, reverse=True)
    for i in ordered:
        for face in rows[i]:
            members[face].append(i)

    trimmed = list(upper)
    for i in active:
        row = rows[i]
        # A dominating row must contain every face in this row.
        candidates = min((members[face] for face in row), key=len) if row else ordered
        occupied = Fraction(0)
        for j in candidates:
            if priority[j] <= priority[i]:
                break
            work_limit -= 1 + len(row)
            if work_limit < 0:
                return tuple(trimmed)
            if all(rows[j].get(face, 0) >= cost for face, cost in row.items()):
                occupied += capacities[j]
            if occupied >= remaining:
                break
        trimmed[i] = min(upper[i], lower[i] + max(Fraction(0), remaining - occupied))
    return tuple(trimmed)


def _group_overlapping_chart_box(
    profiles: list[_SparseProfile], lower: list[Fraction], upper: list[Fraction]
) -> tuple[list[_SparseProfile], list[Fraction], list[Fraction]]:
    if all(upper) and _opposite_two_face_order(profiles):
        return profiles, lower, upper
    grouped: dict[_SparseProfile, tuple[Fraction, Fraction]] = {}
    for profile, lo, hi in zip(profiles, lower, upper, strict=True):
        if hi:
            total_lower, total_upper = grouped.get(profile, (Fraction(0), Fraction(0)))
            grouped[profile] = total_lower + lo, min(Fraction(1), total_upper + hi)
    if len(grouped) == len(profiles):
        return profiles, lower, upper
    grouped_lower, grouped_upper = zip(*grouped.values(), strict=True)
    tight_lower, tight_upper = _tightened_box_weights(grouped_lower, grouped_upper)
    return list(grouped), tight_lower, tight_upper


def _restrict_overlapping_chart_box(
    profiles: list[_SparseProfile], lower: list[Fraction], upper: list[Fraction]
) -> tuple[list[_SparseProfile], list[Fraction], list[Fraction]]:
    if _opposite_two_face_order(profiles):
        return profiles, lower, upper
    tightened = _dominance_restricted_chart_upper(profiles, lower, upper)
    if tightened == tuple(upper):
        return profiles, lower, upper
    active = [i for i, cap in enumerate(tightened) if cap]
    reduced_lo, reduced_hi = _tightened_box_weights([lower[i] for i in active], [tightened[i] for i in active])
    return [profiles[i] for i in active], reduced_lo, reduced_hi


def _charts_have_private_faces(
    profiles: Sequence[_SparseProfile], lower: Sequence[Fraction], upper: Sequence[Fraction]
) -> bool:
    active = [profile for profile, lo, hi in zip(profiles, lower, upper, strict=True) if hi > lo]
    occurrences = Counter(face for profile in active for face, _ in profile)
    return all(any(occurrences[face] == 1 for face, _ in profile) for profile in active)


def _probe_capped_box_floors(
    profiles: Sequence[_SparseProfile],
    minima: list[int],
    lower: Sequence[Fraction],
    upper: Sequence[Fraction],
    target: Fraction,
    allowance: int,
) -> tuple[bool, list[int] | None, list[Fraction] | None]:
    if _sparse_box_round_work(profiles) > _BOUNDED_PROFILE_WORK_LIMIT:
        return False, None, None
    # When no chart can be dominated, let the original solver do the floor check.
    if allowance and _charts_have_private_faces(profiles, lower, upper):
        return False, None, None
    scores = [sum((cost if minima[i] == 1 else cost / minima[i] for i, cost in profile), Fraction(0)) for profile in profiles]
    capacities = [hi - lo for lo, hi in zip(lower, upper, strict=True)]
    weights = _maximizing_chart_weights(scores, lower, capacities, 1 - sum(lower, Fraction(0)))
    risk = sum((weight * score for weight, score in zip(weights, scores, strict=True)), Fraction(0))
    if risk <= target:
        return True, minima.copy(), None
    return not allowance, None, weights


def _try_unrestricted_grouped_box(
    box: tuple[list[_SparseProfile], list[Fraction], list[Fraction]],
    previous: tuple[list[_SparseProfile], list[Fraction], list[Fraction]],
    minima: list[int],
    target: Fraction,
    allowance: int,
) -> tuple[bool, list[int] | None]:
    profiles, lower, upper = box
    if box != previous and not any(lower) and all(cap == 1 for cap in upper):
        return _try_unrestricted_duplicate_chart_counts(profiles, minima, target, allowance)
    return False, None


def _try_dominance_restricted_chart_counts(
    reduced: tuple[list[_SparseProfile], list[Fraction], list[Fraction]],
    grouped: tuple[list[_SparseProfile], list[Fraction], list[Fraction]],
    minima: list[int],
    target: Fraction,
    allowance: int,
) -> tuple[bool, list[int] | None]:
    if reduced == grouped:
        return False, None
    profiles, lower, upper = reduced
    fixed = lower if sum(lower) == 1 else upper if sum(upper) == 1 else None
    if fixed is not None:
        combined = _combine_chart_profiles(profiles, fixed)
        return True, _minimum_box_profile_counts((combined,), minima, target, allowance)
    resolved, counts = _try_unrestricted_grouped_box(reduced, grouped, minima, target, allowance)
    if resolved:
        return True, counts
    try:
        if len(profiles) == 2:
            return True, _minimum_two_overlapping_box_chart_counts(
                profiles,
                minima,
                lower,
                upper,
                target,
                allowance,
                charge=_endpoint_slice_charger(_BOUNDED_PROFILE_WORK_LIMIT),
            )
        return True, _minimum_capped_overlapping_chart_counts(profiles, minima, lower, upper, target, allowance)
    except _RobustSpecializationUnavailable:
        return False, None
    except ValueError as error:
        if str(error) != "The bounded robust target search exceeds its work limit.":
            raise
    return False, None


_CHART_FAMILY_WORK_LIMIT = 16_384
_CHART_FAMILY_SCALED_FRONTIER_BITS = 64 << 20
_CHART_FAMILY_PREFIX_BIT_BUDGET = 1 << 20
_CHART_FAMILY_CANCELLATION_BIT_BUDGET = 8 * _CHART_FAMILY_PREFIX_BIT_BUDGET
_CHART_FAMILY_GRID_COMPARISON_WORK = 1 << 30
_CHART_FAMILY_GRID_REDUCTION_WORK = 1 << 22
_CHART_FAMILY_DENOMINATOR_GROWTH_BITS = 256
_CHART_FAMILY_UNGUARDED_CHARTS = 32
_ChartMassCurve = tuple[list[Fraction], list[Fraction], list[Fraction]]


class _ChartMassCurveData(NamedTuple):
    curve: _ChartMassCurve
    origin: Fraction
    fixed_moment: Fraction


def _chart_family_starting_sum(terms: Iterable[Fraction], check: bool) -> Fraction | None:
    if not check:
        return sum(terms, Fraction(0))
    # Combine equal denominators before measuring growth so their
    # numerators can cancel without building any long rational prefix.
    grouped: dict[int, int] = {}
    for term in terms:
        denominator = term.denominator
        grouped[denominator] = grouped.get(denominator, 0) + term.numerator
    limit = _CHART_FAMILY_DENOMINATOR_GROWTH_BITS + max((denominator.bit_length() for denominator in grouped), default=0)
    values = [Fraction(numerator, denominator) for denominator, numerator in grouped.items() if numerator]
    # Try the smaller denominators first, with the original group order
    # as a second bounded pass to preserve adjacent cancellations.
    for order in (sorted(values, key=lambda value: value.denominator), values):
        total = Fraction(0)
        for value in order:
            total += value
            if total.denominator.bit_length() > limit:
                break
        else:
            return total
    return None


def _common_chart_family_scale(charts: Sequence[tuple[Fraction, Fraction, Fraction]]) -> Fraction:
    # Coefficients from float inputs have a shared binary grid. Use its
    # primitive integer scales for the budget, keeping chart risks in
    # their original units when evaluating the resulting curve.
    denominators = [scale.denominator.bit_length() for scale, _, _ in charts]
    # Near-equal denominator lengths can admit a common grid about
    # twice as wide without increasing the primitive representation.
    aggregate = 2 * sum(denominators) // len(denominators) - 1
    limit = _CHART_FAMILY_DENOMINATOR_GROWTH_BITS + max(max(denominators), aggregate)
    grid = 1
    for scale, _, _ in charts:
        grid = math.lcm(grid, scale.denominator)
        if grid.bit_length() > limit:
            return Fraction(1)
    divisor = 0
    for scale, _, _ in charts:
        divisor = math.gcd(divisor, scale.numerator)
        if divisor == 1:
            break
    return Fraction(divisor, grid)


def _chart_family_rescaling_fits(charts: Sequence[tuple[Fraction, Fraction, Fraction]], unit: Fraction) -> bool:
    unit_denominator = unit.denominator.bit_length()
    if unit_denominator <= _CHART_FAMILY_DENOMINATOR_GROWTH_BITS:
        return True
    unit_numerator = unit.numerator.bit_length()
    growth = 0
    for scale, floor, capacity in charts:
        if floor or capacity:
            numerator = scale.numerator.bit_length()
            denominator = scale.denominator.bit_length()
            # Primitive scales are integers equal to the product of
            # scale.numerator / unit.numerator and unit.denominator / scale.denominator.
            projected = numerator - unit_numerator + 1 + unit_denominator - denominator + 1
            growth += projected - numerator - denominator - _CHART_FAMILY_DENOMINATOR_GROWTH_BITS
    return growth <= 0


def _chart_family_moment_factors_fit(
    changes: Sequence[tuple[Fraction, Fraction]], mass_bits: int, shared_credit: tuple[int, int]
) -> bool:
    # The exact moment denominator divides the product of the capacity
    # and scale grids, even when individual moments cancel some factors.
    scale_bits = _CHART_FAMILY_DENOMINATOR_GROWTH_BITS + max(scale.denominator.bit_length() for scale, _ in changes)
    mass_grid = scale_grid = 1
    for scale, capacity in changes:
        mass_grid = math.lcm(mass_grid, capacity.denominator)
        scale_grid = math.lcm(scale_grid, scale.denominator)
        if not _chart_family_denominator_fits(mass_grid, mass_bits, shared_credit) or scale_grid.bit_length() > scale_bits:
            return False
    return True


def _chart_zero_capacity_grid(denominators: Sequence[int]) -> int:
    limit = _CHART_FAMILY_DENOMINATOR_GROWTH_BITS + max(map(int.bit_length, denominators), default=1)
    grid = 1
    for denominator in denominators:
        grid = math.lcm(grid, denominator)
        if grid.bit_length() > limit:
            return 1
    return grid


def _chart_family_capacity_budget(changes: Sequence[tuple[Fraction, Fraction]], zero_grid: int) -> tuple[int, tuple[int, int]]:
    mass_bits = _CHART_FAMILY_DENOMINATOR_GROWTH_BITS + max(capacity.denominator.bit_length() for _, capacity in changes)
    if zero_grid == 1:
        return mass_bits, (1, 0)
    shared = 1
    for _, capacity in changes:
        shared = math.lcm(shared, math.gcd(zero_grid, capacity.denominator))
    if shared == 1:
        return mass_bits, (1, 0)
    # Compare growth with the shared factors canceled, retaining
    # the original grid's rounding at the bit-length boundary.
    limit = (1 << (zero_grid.bit_length() + _CHART_FAMILY_DENOMINATOR_GROWTH_BITS)) - 1
    return mass_bits, (shared, limit // zero_grid)


def _chart_family_denominator_fits(denominator: int, bits: int, shared_credit: tuple[int, int]) -> bool:
    if denominator.bit_length() <= bits:
        return True
    shared, limit = shared_credit
    return limit > 0 and denominator // math.gcd(denominator, shared) <= limit


def _chart_family_mass_curve(
    charts: Sequence[tuple[Fraction, Fraction, Fraction]], check_start: bool, zero_grid: int = 1
) -> _ChartMassCurve | None:
    data = _chart_family_mass_curve_data(charts, check_start, zero_grid)
    return None if data is None else data.curve


def _chart_family_mass_curve_data(
    charts: Sequence[tuple[Fraction, Fraction, Fraction]],
    check_start: bool,
    zero_grid: int,
    *,
    minimum_absolute: Fraction | None = None,
) -> _ChartMassCurveData | None:
    changes = [(scale, capacity) for scale, _, capacity in sorted(charts, reverse=True) if capacity]
    budget = _chart_family_capacity_budget(changes, zero_grid) if len(changes) > _CHART_FAMILY_UNGUARDED_CHARTS else None
    absolute, retry = _chart_family_absolute_curve(charts, changes, check_start, budget, minimum_absolute=minimum_absolute)
    if absolute is not None:
        return absolute
    optional = _chart_family_optional_curve(charts, changes, check_start, budget)
    if optional is not None:
        return _ChartMassCurveData(optional, optional[0][0], optional[1][0])
    if not retry:
        return None
    # A second mass meter can find a later cancellation. An absolute
    # moment refusal already checked the same complete series.
    late, _ = _chart_family_absolute_curve(charts, changes, check_start, budget, late_cancellation=True)
    return late


def _chart_family_optional_curve(
    charts: Sequence[tuple[Fraction, Fraction, Fraction]],
    changes: Sequence[tuple[Fraction, Fraction]],
    check_start: bool,
    budget: tuple[int, tuple[int, int]] | None,
) -> _ChartMassCurve | None:
    masses = _chart_family_mass_prefixes(changes, budget, Fraction(0))
    if masses is None:
        return None
    slopes = [scale for scale, _ in changes]
    moment = _chart_family_starting_sum((scale * lo for scale, lo, _ in charts if lo), check_start)
    if moment is not None:
        raw = _chart_family_curve_moments(changes, moment, budget)
        if raw is not None:
            return masses, raw, slopes
    # A tiny common scale can make ordinary coefficients much larger.
    # Keep the input units whenever the guarded curve already fits.
    unit = _common_chart_family_scale(charts)
    if unit == 1 or not _chart_family_rescaling_fits(charts, unit):
        return None
    if moment is None:
        moment = _chart_family_starting_sum((scale / unit * lo for scale, lo, _ in charts if lo), check_start)
    else:
        moment /= unit
    if moment is None:
        return None
    scaled = [(scale / unit, capacity) for scale, capacity in changes]
    moments = _chart_family_curve_moments(scaled, moment, budget)
    if moments is None:
        return None
    return masses, [unit * value for value in moments], slopes


def _chart_family_mass_prefixes(
    changes: Sequence[tuple[Fraction, Fraction]], budget: tuple[int, tuple[int, int]] | None, mass: Fraction
) -> list[Fraction] | None:
    masses = [mass]
    for _, capacity in changes:
        mass += capacity
        if budget is not None and not _chart_family_denominator_fits(mass.denominator, *budget):
            return None
        masses.append(mass)
    return masses


def _chart_family_shifted_masses(masses: Iterable[Fraction], floor: Fraction) -> list[Fraction] | None:
    remaining = _CHART_FAMILY_PREFIX_BIT_BUDGET
    shifted = []
    for mass in masses:
        absolute = mass + floor
        remaining -= absolute.denominator.bit_length()
        if remaining < 0:
            return None
        shifted.append(absolute)
    return shifted


def _chart_family_difference_denominator_bits(first: Fraction, second: Fraction, common: int | None = None) -> int:
    first_den, second_den = first.denominator, second.denominator
    first_dyadic = not first_den & (first_den - 1)
    second_dyadic = not second_den & (second_den - 1)
    if first_dyadic and second_dyadic:
        first_bits, second_bits = first_den.bit_length(), second_den.bit_length()
        common_bits = max(first_bits, second_bits)
        numerator = (first.numerator << (common_bits - first_bits)) - (second.numerator << (common_bits - second_bits))
        # The common denominator is a power of two. Remove only the
        # numerator's trailing zero bits, including exact cancellation.
        return max(1, common_bits + 1 - (numerator & -numerator).bit_length()) if numerator else 1
    if first_dyadic or second_dyadic:
        dyadic_den, mixed_den = (first_den, second_den) if first_dyadic else (second_den, first_den)
        dyadic_bits = dyadic_den.bit_length()
        mixed_twos = (mixed_den & -mixed_den).bit_length()
        if dyadic_bits != mixed_twos or mixed_twos == 1:
            # Unequal binary exponents give an odd aligned numerator.
            # The odd factors of the mixed denominator also survive.
            return mixed_den.bit_length() + max(0, dyadic_bits - mixed_twos)
    if first_den == second_den:
        numerator = first.numerator - second.numerator
        return (first_den // math.gcd(numerator, first_den)).bit_length()
    if common is None:
        return (first - second).denominator.bit_length()
    first_cofactor, second_cofactor = first_den // common, second_den // common
    numerator = first.numerator * second_cofactor - second.numerator * first_cofactor
    # The aligned numerator is coprime to both denominator cofactors,
    # so only factors of their original GCD can cancel.
    return (first_cofactor * (second_den // math.gcd(numerator, common))).bit_length()


def _chart_family_measure_prefix_width(
    absolute: Fraction, floor: Fraction, cached: dict[int, int], work: int
) -> tuple[int | None, int]:
    den, floor_den = absolute.denominator, floor.denominator
    den_bits, floor_bits = den.bit_length(), floor_den.bit_length()
    common = None
    if (
        den != floor_den
        and min(den_bits, floor_bits) > _CHART_FAMILY_DENOMINATOR_GROWTH_BITS
        and den & (den - 1)
        and floor_den & (floor_den - 1)
    ):
        common = cached.get(den)
        if common is None:
            # Small products admit the library GCD directly. Related large
            # grids can still reduce with a few metered Euclidean steps.
            direct_work = ((den_bits + 63) // 64) * ((floor_bits + 63) // 64)
            if direct_work <= work:
                common = math.gcd(den, floor_den)
                work -= direct_work
            else:
                common, work = _chart_family_bounded_gcd(den, floor_den, work)
                if common is None:
                    return None, work
            # Keep a few exact reductions for the fixed floor of this curve.
            if len(cached) == 8:
                del cached[next(iter(cached))]
            cached[den] = common
        # The difference denominator is at least den * floor_den /
        # common**2. The strict bit bound ensures common**2 < floor_den.
        if 2 * common.bit_length() < floor_bits:
            return 0, work
        common_bits = common.bit_length()
        # The aligned numerator can only cancel factors of the common grid.
        delta_bits = 2 + max(
            absolute.numerator.bit_length() + floor_bits - common_bits,
            floor.numerator.bit_length() + den_bits - common_bits,
        )
    elif den == floor_den and den & (den - 1):
        common_bits = den_bits
        delta_bits = (absolute.numerator - floor.numerator).bit_length()
    else:
        common_bits = delta_bits = 0
    # The ordinary absolute stream never normalizes these differences.
    # Meter the extra numerator GCD separately from the width it measures.
    work -= ((delta_bits + 63) // 64) * ((common_bits + 63) // 64)
    if work < 0:
        return None, work
    added_bits = _chart_family_difference_denominator_bits(absolute, floor, common)
    return max(0, den_bits - added_bits), work


def _chart_family_cutoff_at_denominator(minimum: Fraction, denominator: int, allowance: int) -> tuple[int, bool, int] | None:
    numerator_bits = minimum.numerator.bit_length()
    denominator_bits = denominator.bit_length()
    divisor_bits = minimum.denominator.bit_length()
    dyadic = not denominator & (denominator - 1)
    scale_bits = denominator_bits - 1 if dyadic else denominator_bits
    scaled_bits = numerator_bits + scale_bits
    quotient_bits = max(1, scaled_bits - divisor_bits + 2)
    quotient_words = (quotient_bits + 63) // 64
    if scaled_bits + quotient_bits > _CHART_FAMILY_SCALED_FRONTIER_BITS:
        return None
    numerator_words = (numerator_bits + 63) // 64
    denominator_words = (denominator_bits + 63) // 64
    scale_work = (scaled_bits + 63) // 64 if dyadic else numerator_words * denominator_words
    conversion_work = scale_work + ((divisor_bits + 63) // 64) * quotient_words
    if conversion_work + quotient_words > allowance:
        return None
    scaled = minimum.numerator << (denominator_bits - 1) if dyadic else minimum.numerator * denominator
    quotient, remainder = divmod(scaled, minimum.denominator)
    return quotient, remainder == 0, conversion_work


def _chart_family_bracket_order(
    mass: Fraction,
    minimum: Fraction,
    minimum_words: int,
    minimum_dyadic: bool,
    repeated_grid: bool,
    cached: dict[int, tuple[int, bool]],
    work: int,
) -> tuple[int | None, int]:
    den = mass.denominator
    mass_words = _chart_family_fraction_size(mass)
    if den == minimum.denominator or (minimum_dyadic and not den & (den - 1)):
        # Equal grids need only comparison. Dyadic grids align
        # with a shift, so both operations touch a linear word count.
        work -= minimum_words + mass_words
        return (_chart_family_compare_masses(mass, minimum) if work >= 0 else None), work

    direct = 2 * minimum_words * mass_words
    cutoff = cached.get(den)
    if cutoff is None and repeated_grid:
        converted = _chart_family_cutoff_at_denominator(minimum, den, min(direct, work) - mass_words)
        if converted is not None:
            quotient, exact, conversion_work = converted
            cutoff = quotient, exact
            cached.clear()
            cached[den] = cutoff
            work -= conversion_work
    if cutoff is None:
        work -= direct
        return (_chart_family_compare_masses(mass, minimum) if work >= 0 else None), work

    quotient, exact = cutoff
    work -= mass_words + (quotient.bit_length() + 63) // 64
    if work < 0:
        return None, work
    # A nonzero remainder puts the cutoff strictly above the quotient,
    # including when the quotient is negative.
    order = (mass.numerator > quotient) - (mass.numerator < quotient)
    return (-1 if not order and not exact else order), work


def _chart_family_absolute_bracket(
    masses: Iterator[Fraction], minimum: Fraction, budget: tuple[int, tuple[int, int]] | None, floor: Fraction
) -> tuple[tuple[Fraction, ...], int | None] | None:
    previous = None
    smallest = None
    minimum_den = minimum.denominator
    minimum_dyadic = not minimum_den & (minimum_den - 1)
    minimum_words = _chart_family_fraction_size(minimum)
    work = _CHART_FAMILY_GRID_COMPARISON_WORK
    cached: dict[int, tuple[int, bool]] = {}
    for mass in masses:
        repeated_grid = previous is not None and mass.denominator == previous.denominator
        order, work = _chart_family_bracket_order(mass, minimum, minimum_words, minimum_dyadic, repeated_grid, cached, work)
        if order is None:
            return None
        if order >= 0:
            bracket = (previous, mass) if previous is not None and order > 0 else (mass,)
            return bracket, smallest
        if mass is not floor and budget is not None and not _chart_family_denominator_fits(mass.denominator, *budget):
            return None
        previous = mass
        bits = mass.denominator.bit_length()
        smallest = bits if smallest is None else min(smallest, bits)
    assert previous is not None
    return (previous,), smallest


def _chart_family_guarded_fraction(numerator: int, denominator: int, work: int) -> tuple[Fraction | None, int]:
    # The public constructor can normalize the reduced operands again.
    work -= ((numerator.bit_length() + 63) // 64) * ((denominator.bit_length() + 63) // 64)
    if work < 0:
        return None, work
    return Fraction(numerator, denominator), work


def _chart_family_guarded_dyadic_sum(
    first: Fraction, second: Fraction, work: int, *, cheaper_than: int | None = None
) -> tuple[Fraction | None, int]:
    first_width, second_width = first.denominator.bit_length(), second.denominator.bit_length()
    width = max(first_width, second_width)
    first_shift, second_shift = width - first_width, width - second_width
    numerator_bits = 1 + max(first.numerator.bit_length() + first_shift, second.numerator.bit_length() + second_shift)
    if numerator_bits + width > _CHART_FAMILY_SCALED_FRONTIER_BITS:
        return None, work
    # Align, add, and remove trailing zero bits with linear word work.
    # Widths can only shrink in the reduced pair passed to Fraction.
    alignment_work = 4 * ((max(numerator_bits, width) + 63) // 64)
    if cheaper_than is not None:
        constructor_bound = ((numerator_bits + 63) // 64) * ((width + 63) // 64)
        if alignment_work + constructor_bound >= cheaper_than:
            return None, work
    work -= alignment_work
    if work < 0:
        return None, work
    numerator = (first.numerator << first_shift) + (second.numerator << second_shift)
    if not numerator:
        return Fraction(0), work
    exponent = width - 1
    canceled = min(exponent, (numerator & -numerator).bit_length() - 1)
    numerator >>= canceled
    exponent -= canceled
    return _chart_family_guarded_fraction(numerator, 1 << exponent, work)


def _chart_family_guarded_shared_denominator_sum(first: Fraction, second: Fraction, work: int) -> tuple[Fraction | None, int]:
    denominator = first.denominator
    numerator_bits = 1 + max(first.numerator.bit_length(), second.numerator.bit_length())
    width = denominator.bit_length()
    if numerator_bits + width > _CHART_FAMILY_SCALED_FRONTIER_BITS:
        return None, work
    work -= 2 * ((max(numerator_bits, width) + 63) // 64)
    if work < 0:
        return None, work
    numerator = first.numerator + second.numerator
    if not numerator:
        return Fraction(0), work
    # The shared denominator removes the cross-products. An arbitrary
    # odd grid still requires an exact, metered Euclidean reduction.
    reduced, divisor, work = _chart_family_grid_cofactors(abs(numerator), denominator, work)
    if not work:
        return None, work
    return _chart_family_guarded_fraction(-reduced if numerator < 0 else reduced, divisor, work)


def _chart_family_bounded_addition(mass: Fraction, capacity: Fraction, work: int) -> tuple[Fraction | None, int]:
    left_den, right_den = mass.denominator, capacity.denominator
    left_bits, right_bits = left_den.bit_length(), right_den.bit_length()
    numerator_bits = 1 + max(mass.numerator.bit_length() + right_bits, capacity.numerator.bit_length() + left_bits)
    raw_bits = numerator_bits + left_bits + right_bits
    raw_work = 2 * _chart_family_fraction_size(mass) * _chart_family_fraction_size(capacity)
    raw_fits = raw_bits <= _CHART_FAMILY_SCALED_FRONTIER_BITS and raw_work <= work
    if not (left_den & (left_den - 1) or right_den & (right_den - 1)):
        aligned, remaining = _chart_family_guarded_dyadic_sum(
            mass, capacity, work, cheaper_than=raw_work if raw_fits else None
        )
        if aligned is not None or not raw_fits:
            return aligned, remaining
    if raw_fits:
        return mass + capacity, work - raw_work
    if left_den == right_den:
        return _chart_family_guarded_shared_denominator_sum(mass, capacity, work)
    return None, work


def _chart_family_bounded_prefixes(
    changes: Sequence[tuple[Fraction, Fraction]], floor: Fraction, *, per_addition: bool = False
) -> Iterator[Fraction | None]:
    work = _CHART_FAMILY_GRID_COMPARISON_WORK
    mass = floor
    # At most one addition per input prefix. The late scan also caps
    # leading widths, while the guarded scan debits cumulative work.
    for _, capacity in changes:
        updated, remaining = _chart_family_bounded_addition(mass, capacity, work)
        yield updated
        if updated is None:
            return
        mass = updated
        if not per_addition:
            work = remaining


def _chart_family_guarded_absolute_masses(
    changes: Sequence[tuple[Fraction, Fraction]], floor: Fraction, budget: tuple[int, tuple[int, int]]
) -> tuple[list[Fraction] | None, int | None]:
    remaining = _CHART_FAMILY_SCALED_FRONTIER_BITS - _chart_family_rational_payload(floor)
    if remaining < 0:
        return None, None

    narrow = floor.denominator.bit_length() - _CHART_FAMILY_DENOMINATOR_GROWTH_BITS
    masses = [floor]
    canceled = False
    for mass in _chart_family_bounded_prefixes(changes, floor):
        if mass is None or not _chart_family_denominator_fits(mass.denominator, *budget):
            return None, None
        remaining -= _chart_family_rational_payload(mass)
        if remaining < 0:
            return None, None
        canceled = canceled or mass.denominator.bit_length() < narrow
        masses.append(mass)
    # A later knot can restore width without undoing the cancellation.
    return (masses, remaining) if canceled else (None, None)


def _chart_family_rational_payload(value: Fraction) -> int:
    return value.numerator.bit_length() + value.denominator.bit_length()


def _chart_family_absolute_masses(
    changes: Sequence[tuple[Fraction, Fraction]],
    floor: Fraction,
    budget: tuple[int, tuple[int, int]] | None,
    *,
    late_cancellation: bool,
    minimum_absolute: Fraction | None = None,
) -> tuple[list[Fraction] | None, bool]:
    probe = _CHART_FAMILY_CANCELLATION_BIT_BUDGET
    remaining = _CHART_FAMILY_PREFIX_BIT_BUDGET
    width_work = _CHART_FAMILY_GRID_REDUCTION_WORK
    floor_bits = floor.denominator.bit_length()
    narrow_bits = floor_bits - _CHART_FAMILY_DENOMINATOR_GROWTH_BITS
    canceled = False
    legacy_complete = not late_cancellation
    grid_gcds: dict[int, int] = {}
    prefixes: Iterator[Fraction | None]
    if late_cancellation:
        # The late probe meters every prefix of the original grid.
        prefixes = chain((floor,), _chart_family_bounded_prefixes(changes, floor, per_addition=True))
    else:
        raw_prefixes: Iterator[Fraction] = accumulate((capacity for _, capacity in changes), initial=floor)
        prefixes = raw_prefixes
        if minimum_absolute is not None:
            leading = _chart_family_absolute_bracket(raw_prefixes, minimum_absolute, budget, floor)
            if leading is None:
                return None, True
            bracket, smallest = leading
            legacy_complete = bracket[0] is floor
            canceled = smallest is not None and smallest < narrow_bits
            prefixes = chain(bracket, raw_prefixes)
    masses = []
    for absolute in prefixes:
        # A longer retry cannot afford an addition that exceeds
        # the full per-addition allowance or the shared growth limit.
        if absolute is None or (
            absolute is not floor and budget is not None and not _chart_family_denominator_fits(absolute.denominator, *budget)
        ):
            return None, False
        bits = absolute.denominator.bit_length()
        if late_cancellation and not canceled:
            probe -= bits
            if probe < 0:
                return None, True
        elif width_work >= 0 and 2 * bits > floor_bits:
            # The floor denominator divides the product of the absolute
            # and added denominators. At half the width the charge is zero.
            charge, width_work = _chart_family_measure_prefix_width(absolute, floor, grid_gcds, width_work)
            remaining -= charge or 0
        # Only an untrimmed ordinary stream can finish its legacy checks
        # after abandoning the optional width analysis.
        if remaining < 0 or (width_work < 0 and not legacy_complete):
            return None, True
        canceled = canceled or bits < narrow_bits
        masses.append(absolute)
    # Finishing without any narrow knot rules out cancellation on
    # every absolute representation of these same prefixes.
    return (masses if canceled else None), False


def _chart_family_absolute_mass_trial(
    changes: Sequence[tuple[Fraction, Fraction]],
    mass: Fraction,
    budget: tuple[int, tuple[int, int]] | None,
    late_cancellation: bool,
    minimum_absolute: Fraction | None,
) -> tuple[list[Fraction] | None, int | None, bool]:
    masses, retry = _chart_family_absolute_masses(
        changes, mass, budget, late_cancellation=late_cancellation, minimum_absolute=minimum_absolute
    )
    if not retry or not late_cancellation or budget is None:
        return masses, None, retry
    masses, bits = _chart_family_guarded_absolute_masses(changes, mass, budget)
    return masses, bits, False


def _chart_family_absolute_curve(
    charts: Sequence[tuple[Fraction, Fraction, Fraction]],
    changes: Sequence[tuple[Fraction, Fraction]],
    check_start: bool,
    budget: tuple[int, tuple[int, int]] | None,
    *,
    late_cancellation: bool = False,
    minimum_absolute: Fraction | None = None,
) -> tuple[_ChartMassCurveData | None, bool]:
    if not changes or all(lo.denominator.bit_length() <= _CHART_FAMILY_DENOMINATOR_GROWTH_BITS for _, lo, _ in charts):
        return None, False
    mass = _chart_family_starting_sum((lo for _, lo, _ in charts if lo), check_start)
    if mass is None:
        return None, False
    # An absolute prefix can remove denominator factors that would persist
    # in the same breakpoint expressed as added mass.
    shared = 1
    for _, capacity in changes:
        shared = math.lcm(shared, math.gcd(mass.denominator, capacity.denominator))
        if shared.bit_length() > _CHART_FAMILY_DENOMINATOR_GROWTH_BITS:
            break
    else:
        return None, False
    masses, bits, retry = _chart_family_absolute_mass_trial(changes, mass, budget, late_cancellation, minimum_absolute)
    if masses is None:
        return None, retry
    # Check mandatory products before their denominators can cancel in
    # the sum. Only the resulting moment remains during the gain pass.
    if (
        bits is not None
        and sum(_chart_family_rational_payload(scale) + _chart_family_rational_payload(lo) for scale, lo, _ in charts if lo)
        > bits
    ):
        return None, False
    moment = _chart_family_starting_sum((scale * lo for scale, lo, _ in charts if lo), check_start)
    if moment is None:
        return None, False
    start = len(changes) + 1 - len(masses)
    moments = _chart_family_absolute_moments(changes, moment, start, budget, bits)
    if moments is None:
        return None, False
    curve = masses, moments, [scale for scale, _ in changes[start:]]
    return _ChartMassCurveData(curve, mass, moment), False


def _chart_family_absolute_moments(
    changes: Sequence[tuple[Fraction, Fraction]],
    moment: Fraction,
    start: int,
    budget: tuple[int, tuple[int, int]] | None,
    bits: int | None,
) -> list[Fraction] | None:
    # Bound the transient products before constructing them. They
    # share the rational payload envelope with the retained curve.
    if bits is not None:
        bits -= _chart_family_rational_payload(moment) + sum(
            _chart_family_rational_payload(scale) + _chart_family_rational_payload(capacity) for scale, capacity in changes
        )
        if bits < 0:
            return None
    gains = [scale * capacity for scale, capacity in changes]
    moment_bits = _CHART_FAMILY_DENOMINATOR_GROWTH_BITS + max(
        moment.denominator.bit_length(), max(gain.denominator.bit_length() for gain in gains)
    )
    moments = [moment] if start == 0 else []
    for index, gain in enumerate(gains, start=1):
        moment += gain
        if budget is not None and not _chart_family_denominator_fits(moment.denominator, moment_bits, budget[1]):
            return None
        if index >= start:
            if bits is not None:
                bits -= _chart_family_rational_payload(moment)
                if bits < 0:
                    return None
            moments.append(moment)
    return moments


def _chart_family_curve_moments(
    changes: Sequence[tuple[Fraction, Fraction]], moment: Fraction, budget: tuple[int, tuple[int, int]] | None
) -> list[Fraction] | None:
    gains = [scale * capacity for scale, capacity in changes]
    if budget is not None:
        mass_bits, shared_credit = budget
        moment_bits = _CHART_FAMILY_DENOMINATOR_GROWTH_BITS + max(gain.denominator.bit_length() for gain in gains)
    moments = [Fraction(0)]
    added_moment = Fraction(0)
    for gain in gains:
        added_moment += gain
        if budget is not None and not _chart_family_denominator_fits(added_moment.denominator, moment_bits, shared_credit):
            if not _chart_family_moment_factors_fit(changes, mass_bits, shared_credit):
                return None
            budget = None
        moments.append(added_moment)
    # Apply the fixed baseline only after validating the optional grid.
    return [moment + value for value in moments] if moment else moments


def _chart_family_moment(curve: _ChartMassCurve, mass: Fraction) -> Fraction:
    masses, moments, slopes = curve
    index = bisect_right(masses, mass) - 1
    if index == len(slopes):
        return moments[index]
    return moments[index] + slopes[index] * (mass - masses[index])


def _chart_family_mandatory_mass(
    lower: Sequence[Fraction],
    first: Sequence[tuple[Fraction, Fraction, Fraction]],
    second: Sequence[tuple[Fraction, Fraction, Fraction]],
    zero: Sequence[Fraction],
    check: bool,
) -> Fraction | None:
    mass = _chart_family_starting_sum(lower, check)
    if mass is not None:
        return mass
    # The combined denominator can exceed a single budget even
    # when smaller exact sums fit. Preserve the independently
    # bounded sums and try either grouping with zero-risk floors.
    first_mass = _chart_family_starting_sum((lo for _, lo, _ in first), check)
    second_mass = _chart_family_starting_sum((lo for _, lo, _ in second), check)
    zero_mass = _chart_family_starting_sum(zero, check)
    if first_mass is not None and second_mass is not None and zero_mass is not None:
        return first_mass + second_mass + zero_mass
    for family, other_mass in ((first, second_mass), (second, first_mass)):
        if other_mass is not None:
            pooled = _chart_family_starting_sum(chain((lo for _, lo, _ in family), zero), check)
            if pooled is not None:
                return pooled + other_mass
    return None


def _chart_family_reflection_shift(
    curve: _ChartMassCurve,
    other: _ChartMassCurve,
    charts: Sequence[tuple[Fraction, Fraction, Fraction]],
    available: Fraction,
    check_start: bool,
) -> tuple[_ChartMassCurve, Fraction]:
    masses, moments, slopes = curve
    bits = available.denominator.bit_length()
    if masses[0] or len(masses) >= len(other[0]) or bits <= _CHART_FAMILY_DENOMINATOR_GROWTH_BITS:
        return curve, available
    floor = _chart_family_starting_sum((lo for _, lo, _ in charts if lo), check_start)
    if not floor:
        return curve, available
    floor_bits = floor.denominator.bit_length()
    shifted = available + floor
    savings = bits - shifted.denominator.bit_length()
    if savings <= 0:
        return curve, available
    # Count only reflected knots in the feasible interval. Retain the
    # adjacent knots of this curve for interpolation at its endpoints.
    other_masses = other[0]
    reflected_start = bisect_left(other_masses, available - masses[-1])
    reflected_end = bisect_right(other_masses, available)
    start = max(0, bisect_right(masses, available - other_masses[-1]) - 1)
    end = bisect_left(masses, available - other_masses[0]) + 1
    end = min(end, len(masses))
    # For reduced denominators B and D, the denominator of the
    # difference is at least B*D/gcd(B,D)**2 >= B/D. The shifted
    # denominator is at most B'*D. This bounds the saving even
    # when the original reflection cancels a wide factor.
    saved_bits = sum(savings - 2 * other_masses[i].denominator.bit_length() for i in range(reflected_start, reflected_end))
    # A coincident knot can use the direct coordinate. Remove at
    # most one knot's credit per retained knot on the shorter grid.
    copied = end - start
    possible_ties = min(copied, reflected_end - reflected_start)
    if saved_bits - savings * possible_ties <= floor_bits * copied:
        return curve, available
    relevant = masses[start:end]
    # Dividing the floor denominator by its gcd with each input
    # denominator gives a lower bound before any addition.
    minimum_bits = sum(max(1, floor_bits - mass.denominator.bit_length()) for mass in relevant)
    if floor_bits > _CHART_FAMILY_PREFIX_BIT_BUDGET or minimum_bits > _CHART_FAMILY_PREFIX_BIT_BUDGET:
        return curve, available
    shifted_masses = _chart_family_shifted_masses(relevant, floor)
    if shifted_masses is None:
        return curve, available
    return (shifted_masses, moments[start:end], slopes[start : end - 1]), shifted


class _ChartFamilyKnot(NamedTuple):
    mass: Fraction
    reflected: bool

    def first_mass(self, available: Fraction) -> Fraction:
        return available - self.mass if self.reflected else self.mass

    def coordinates(self, available: Fraction) -> tuple[Fraction, Fraction]:
        complement = available - self.mass
        return (complement, self.mass) if self.reflected else (self.mass, complement)


class _ChartFamilyWeight(NamedTuple):
    first: Fraction
    second: Fraction
    knot: _ChartFamilyKnot
    order: int


class _ChartFamilyFrontier(NamedTuple):
    directions: tuple[_SparseProfile, _SparseProfile]
    weights: dict[_SparseProfile, _ChartFamilyWeight]
    available: Fraction
    fixed_moments: tuple[Fraction, Fraction] = (Fraction(0), Fraction(0))
    first_shifted: bool = False
    references: tuple[_SparseProfile, _SparseProfile] | None = None


def _chart_family_compare_masses(first: Fraction, second: Fraction, cofactors: tuple[int, int] | None = None) -> int:
    a, b = first.numerator, second.numerator
    first_den, second_den = first.denominator, second.denominator
    if cofactors is not None:
        a *= cofactors[1]
        b *= cofactors[0]
    elif first_den != second_den:
        if first_den & (first_den - 1) or second_den & (second_den - 1):
            twos = min((first_den & -first_den).bit_length(), (second_den & -second_den).bit_length()) - 1
            if not twos:
                return -1 if first < second else 1
            a *= second_den >> twos
            b *= first_den >> twos
        else:
            difference = first_den.bit_length() - second_den.bit_length()
            a <<= max(0, -difference)
            b <<= max(0, difference)
    return (a > b) - (a < b)


def _chart_family_knot_cofactors(
    grids: tuple[int, int], cached: dict[tuple[int, int], tuple[int, int] | None], work: int
) -> tuple[tuple[int, int] | None, int]:
    a, b = grids
    # Binary sharing is already cheap. Bound the extra probes and keep
    # only a few repeated wide odd grid pairs for the duration of a merge.
    if (
        work > 0
        and len(cached) < 8
        and a != b
        and a & b & 1
        and min(a.bit_length(), b.bit_length()) > _CHART_FAMILY_DENOMINATOR_GROWTH_BITS
        and grids not in cached
    ):
        a, b, work = _chart_family_grid_cofactors(a, b, work)
        cached[grids] = None if (a, b) == grids else (a, b)
    return cached.get(grids), work


def _chart_family_knots(
    first: Sequence[Fraction], second: Sequence[Fraction], available: Fraction, low: Fraction, high: Fraction, limit: int
) -> list[_ChartFamilyKnot] | None:
    if limit < 1:
        return None
    first_low = bisect_left(first, low)
    use_first_low = first_low < len(first) and first[first_low] == low
    knots = [_ChartFamilyKnot(low, False) if use_first_low else _ChartFamilyKnot(second[-1], True)]
    if low == high:
        return knots

    # Clip both source grids before merging, and reject immediately if
    # one grid alone would exceed the limit with the two endpoints.
    i, first_end = bisect_right(first, low), bisect_left(first, high)
    j, second_end = bisect_left(second, available - low) - 1, bisect_right(second, available - high)
    if max(first_end - i, j - second_end + 1) + 2 > limit:
        return None
    reflected = low
    reflected_index = -1
    cofactors: dict[tuple[int, int], tuple[int, int] | None] = {}
    reduction_work = _CHART_FAMILY_GRID_REDUCTION_WORK
    while i < first_end and j >= second_end:
        if len(knots) + 1 >= limit:
            return None
        # Cache just the comparison coordinate. The retained knot
        # always refers to its native source mass.
        if j != reflected_index:
            reflected = available - second[j]
            reflected_index = j
        direct = first[i]
        grids = direct.denominator, reflected.denominator
        factors, reduction_work = _chart_family_knot_cofactors(grids, cofactors, reduction_work)
        order = _chart_family_compare_masses(direct, reflected, factors)
        if order <= 0:
            knots.append(_ChartFamilyKnot(direct, False))
            if order == 0:
                j -= 1
            i += 1
        else:
            knots.append(_ChartFamilyKnot(second[j], True))
            j -= 1
    if len(knots) + first_end - i + j - second_end + 2 > limit:
        return None
    knots.extend(_ChartFamilyKnot(first[i], False) for i in range(i, first_end))
    knots.extend(_ChartFamilyKnot(second[j], True) for j in range(j, second_end - 1, -1))
    first_high = bisect_left(first, high)
    use_first_high = first_high < len(first) and first[first_high] == high
    knots.append(_ChartFamilyKnot(high, False) if use_first_high else _ChartFamilyKnot(second[0], True))
    return knots


def _two_chart_family_frontier(
    rows: Sequence[_SparseProfile],
    lower: Sequence[Fraction],
    upper: Sequence[Fraction],
) -> tuple[_SparseProfile, ...] | None:
    data = _chart_family_frontier_data(rows, lower, upper)
    return None if data is None else tuple(data.weights)


class _ChartFamilyBox(NamedTuple):
    directions: tuple[_SparseProfile, _SparseProfile]
    first: list[tuple[Fraction, Fraction, Fraction]]
    second: list[tuple[Fraction, Fraction, Fraction]]
    zero: list[Fraction]
    zero_denominators: list[int]
    references: tuple[_SparseProfile, _SparseProfile]


def _chart_family_box(
    rows: Sequence[_SparseProfile], lower: Sequence[Fraction], upper: Sequence[Fraction]
) -> _ChartFamilyBox | None:
    families: dict[_SparseProfile, tuple[_SparseProfile, list[tuple[Fraction, Fraction, Fraction]]]] = {}
    zero = []
    zero_denominators = []
    for row, lo, hi in zip(rows, lower, upper, strict=True):
        scale = row[0][1] if row else Fraction(0)
        cap = hi - lo
        if not scale:
            zero.append(lo)
            zero_denominators.append(cap.denominator)
            continue
        direction = tuple((face, cost / scale) for face, cost in row)
        families.setdefault(direction, (row, []))[1].append((scale, lo, cap))
        if len(families) > 2:
            return None
    if len(families) != 2:
        return None
    ((first, (first_reference, a)), (second, (second_reference, b))) = families.items()
    return _ChartFamilyBox((first, second), a, b, zero, zero_denominators, (first_reference, second_reference))


def _chart_family_frontier_data(
    rows: Sequence[_SparseProfile],
    lower: Sequence[Fraction],
    upper: Sequence[Fraction],
    *,
    shift_coordinates: bool = True,
) -> _ChartFamilyFrontier | None:
    box = _chart_family_box(rows, lower, upper)
    return None if box is None else _chart_family_frontier_from_box(box, lower, shift_coordinates=shift_coordinates)


def _chart_family_absolute_minimum(
    charts: Sequence[tuple[Fraction, Fraction, Fraction]],
    other: Sequence[tuple[Fraction, Fraction, Fraction]],
    zero: Sequence[Fraction],
) -> Fraction | None:
    if not any(lo.denominator.bit_length() > _CHART_FAMILY_DENOMINATOR_GROWTH_BITS for _, lo, _ in charts):
        return None
    if not any(capacity for _, _, capacity in charts):
        return None
    # The optional window should remain cheap even for a small family
    # whose capacities use several unrelated wide denominators.
    maximum_other = _chart_family_starting_sum((lo + capacity for _, lo, capacity in other), True)
    if maximum_other is None:
        return None
    zero_floor = _chart_family_starting_sum(zero, True)
    if zero_floor is None:
        return None
    # If positive-family capacities cannot fill the remaining mass,
    # the bracket instead retains this family's final knot.
    if (
        2 * _chart_family_fraction_size(zero_floor) * _chart_family_fraction_size(maximum_other)
        > _CHART_FAMILY_GRID_COMPARISON_WORK
    ):
        return None
    return 1 - zero_floor - maximum_other


def _chart_family_frontier_from_box(
    box: _ChartFamilyBox,
    lower: Sequence[Fraction],
    *,
    shift_coordinates: bool = True,
    coefficient_bit_budget: int | None = None,
) -> _ChartFamilyFrontier | None:
    directions, a, b, zero, zero_denominators, references = box
    check_start = len(lower) > _CHART_FAMILY_UNGUARDED_CHARTS
    mandatory = _chart_family_mandatory_mass(lower, a, b, zero, check_start)
    if mandatory is None:
        return None
    # An existing factor shared with a zero-risk capacity is not
    # growth introduced by combining the positive-family prefixes.
    zero_grid = _chart_zero_capacity_grid(zero_denominators)
    first = _chart_family_mass_curve_data(
        a, check_start, zero_grid, minimum_absolute=_chart_family_absolute_minimum(a, b, zero)
    )
    if first is None:
        return None
    second = _chart_family_mass_curve_data(
        b, check_start, zero_grid, minimum_absolute=_chart_family_absolute_minimum(b, a, zero)
    )
    if second is None:
        return None
    curve_a, curve_b = first.curve, second.curve
    # Clipping can move the first retained knot past the actual origin.
    reserved = mandatory - first.origin - second.origin
    available = min(1 - reserved, curve_a[0][-1] + curve_b[0][-1])
    fixed = first.fixed_moment, second.fixed_moment
    first_shifted = False
    if shift_coordinates:
        original_available = available
        curve_a, available = _chart_family_reflection_shift(curve_a, curve_b, a, available, check_start)
        first_shifted = available != original_available
        # Moving the second curve and the available mass by the same amount
        # preserves every first-coordinate knot used by the certificate.
        curve_b, available = _chart_family_reflection_shift(curve_b, curve_a, b, available, check_start)
    return _chart_family_frontier_from_curves(
        directions,
        curve_a,
        curve_b,
        available,
        fixed,
        first_shifted=first_shifted,
        coefficient_bit_budget=coefficient_bit_budget,
        references=references,
    )


def _chart_family_frontier_from_curves(
    directions: tuple[_SparseProfile, _SparseProfile],
    curve_a: _ChartMassCurve,
    curve_b: _ChartMassCurve,
    available: Fraction,
    fixed: tuple[Fraction, Fraction],
    *,
    first_shifted: bool,
    coefficient_bit_budget: int | None = None,
    references: tuple[_SparseProfile, _SparseProfile] | None = None,
) -> _ChartFamilyFrontier | None:
    low = max(curve_a[0][0], available - curve_b[0][-1])
    high = min(curve_a[0][-1], available - curve_b[0][0])
    limit = _CHART_FAMILY_WORK_LIMIT // (len(directions[0]) + len(directions[1]))
    knots = _chart_family_knots(curve_a[0], curve_b[0], available, low, high, limit)
    if knots is None:
        return None
    frontier: dict[_SparseProfile, _ChartFamilyWeight] = {}
    for order, knot in enumerate(knots):
        x, y = knot.coordinates(available)
        weights = (_chart_family_moment(curve_a, x), _chart_family_moment(curve_b, y))
        profile = _combine_chart_profiles(directions, weights)
        if coefficient_bit_budget is not None and profile not in frontier:
            coefficient_bit_budget -= sum(cost.numerator.bit_length() + cost.denominator.bit_length() for _, cost in profile)
            if coefficient_bit_budget < 0:
                return None
        frontier.setdefault(profile, _ChartFamilyWeight(weights[0] - fixed[0], weights[1] - fixed[1], knot, order))
    return _ChartFamilyFrontier(directions, frontier, available, fixed, first_shifted=first_shifted, references=references)


def _chart_family_fraction_size(value: Fraction) -> int:
    return (max(abs(value.numerator).bit_length(), value.denominator.bit_length()) + 63) // 64


def _chart_family_addition_work(left: Fraction, right: Fraction) -> int:
    common = math.gcd(left.denominator, right.denominator)
    left_factor = ((left.denominator // common).bit_length() + 63) // 64
    right_factor = ((right.denominator // common).bit_length() + 63) // 64
    return max(_chart_family_fraction_size(left) * right_factor, _chart_family_fraction_size(right) * left_factor)


def _chart_family_grid_subtotals(numerators: dict[int, int]) -> list[Fraction]:
    # Keep terms on compatible grids together so reductions within each
    # grid happen before the subtotals meet unrelated denominator factors.
    groups: list[tuple[int, int, list[tuple[int, int]]]] = []
    group_limit = max(1, _CHART_FAMILY_WORK_LIMIT // len(numerators))
    subtotals = []
    for denominator, numerator in sorted(numerators.items(), reverse=True):
        for i, (grid, limit, terms) in enumerate(groups):
            factor = denominator // math.gcd(grid, denominator) if grid % denominator else 1
            bits = grid.bit_length() + factor.bit_length()
            if bits > limit + 1 or (bits == limit + 1 and factor > ((1 << limit) - 1) // grid):
                continue
            terms.append((denominator, numerator))
            groups[i] = (grid * factor, limit, terms)
            break
        else:
            if len(groups) == group_limit:
                subtotals.append(Fraction(numerator, denominator))
            else:
                limit = denominator.bit_length() + _CHART_FAMILY_DENOMINATOR_GROWTH_BITS
                groups.append((denominator, limit, [(denominator, numerator)]))
    subtotals.extend(Fraction(sum(value * (grid // divisor) for divisor, value in terms), grid) for grid, _, terms in groups)
    return sorted(subtotals, key=lambda value: value.denominator)


def _chart_family_budgeted_sum(numerators: dict[int, int], work: int) -> tuple[Fraction, int] | None:
    values = _chart_family_grid_subtotals(numerators)
    # Sum in balanced rounds. Charge for both operands before adding
    # so distinct grids can be combined if the rational work fits.
    while len(values) > 1:
        combined = []
        for left, right in zip(values[::2], values[1::2], strict=False):
            work -= _chart_family_addition_work(left, right)
            if work < 0:
                return None
            combined.append(left + right)
        if len(values) % 2:
            combined.append(values[-1])
        values = combined
    return values[0], work


def _chart_family_certificate_mean(active: Sequence[_SparseProfile], work: int) -> _SparseProfile | None:
    weight = Fraction(1, len(active))
    if len(active) <= _CHART_FAMILY_UNGUARDED_CHARTS:
        return _combine_chart_profiles(active, [weight] * len(active))
    work -= sum(map(len, active))
    if work < 0:
        return None
    grouped: dict[int, dict[int, int]] = defaultdict(dict)
    for profile in active:
        for index, cost in profile:
            numerators = grouped[index]
            denominator = cost.denominator
            numerators[denominator] = numerators.get(denominator, 0) + cost.numerator
    mean = []
    for index, costs in sorted(grouped.items()):
        result = _chart_family_budgeted_sum(costs, work)
        if result is None:
            return None
        total, work = result
        mean.append((index, weight * total))
    return tuple(mean)


def _chart_family_factorized_mean(
    active: Sequence[_SparseProfile],
    work: int,
    frontier: _ChartFamilyFrontier,
    first_risk: Fraction,
    second_risk: Fraction,
    worst: Fraction,
) -> _SparseProfile | None:
    work -= len(active)
    if work < 0:
        return None
    directions, weights = frontier.directions, frontier.weights
    first_fixed, second_fixed = frontier.fixed_moments
    numerators: tuple[dict[int, int], dict[int, int]] = ({}, {})
    reflected = 0
    for profile in active:
        weight = weights[profile]
        reflected += weight.knot.reflected
        value = weight.second if weight.knot.reflected else weight.first
        terms = numerators[weight.knot.reflected]
        denominator = value.denominator
        terms[denominator] = terms.get(denominator, 0) + value.numerator
    totals = []
    for terms in numerators:
        result = _chart_family_budgeted_sum(terms, work) if terms else (Fraction(0), work)
        if result is None:
            return None
        total, work = result
        totals.append(total)

    # Each knot is summed on its original family grid. For reflected
    # knots the common floor risk determines the other family's moment,
    # so fixed moments and the joint mass shift enter only once.
    first_total, second_total = totals
    variable = worst - first_risk * first_fixed - second_risk * second_fixed
    first_average = first_fixed + (first_total + (reflected * variable - second_risk * second_total) / first_risk) / len(
        active
    )
    second_average = (worst - first_risk * first_average) / second_risk
    return _combine_chart_profiles(directions, (first_average, second_average))


def _chart_family_cut_words(directions: Sequence[_SparseProfile], weights: Sequence[Fraction]) -> int:
    # Reserve both products and an addition carry for each face,
    # even when the two direction grids do not share factors.
    return sum(
        len(direction) * (_chart_family_fraction_size(weight) + 1)
        + sum(_chart_family_fraction_size(cost) for _, cost in direction)
        for direction, weight in zip(directions, weights, strict=True)
    )


def _chart_family_equal_reference_cut(
    references: tuple[_SparseProfile, _SparseProfile],
    weights: tuple[Fraction, Fraction],
    spend: Callable[[int], bool],
) -> _SparseProfile | None:
    pivots = references[0][0][1], references[1][0][1]
    division_work = sum(
        _chart_family_fraction_size(weight) * _chart_family_fraction_size(pivot)
        for weight, pivot in zip(weights, pivots, strict=True)
    )
    if not spend(division_work):
        return None
    first, second = (weight / pivot for weight, pivot in zip(weights, pivots, strict=True))
    if not first or first != second:
        return None
    if not spend(sum(map(len, references))):
        return None

    left, right = map(dict, references)
    zero = Fraction(0)
    words = _chart_family_fraction_size(first)
    remaining = _CHART_FAMILY_WORK_LIMIT
    cut = []
    for face in sorted(left.keys() | right.keys()):
        a, b = left.get(face, zero), right.get(face, zero)
        a_words, b_words = _chart_family_fraction_size(a), _chart_family_fraction_size(b)
        # Equal denominators only need a numerator addition before
        # reducing. Charge a full product bound for different grids.
        if not spend(a_words + b_words):
            return None
        if a.denominator != b.denominator and not spend(a_words * b_words):
            return None
        coefficient = a + b
        coefficient_words = _chart_family_fraction_size(coefficient)
        remaining -= coefficient_words + words + 1
        if remaining < 0 or not spend(coefficient_words * words):
            return None
        cut.append((face, first * coefficient))
    return tuple(cut)


def _simplest_chart_family_mass(lower: Fraction, upper: Fraction, limit: int) -> Fraction | None:
    # Each reciprocal step shares one continued-fraction term. The
    # accumulated map sends a reduced p/q back to (ap+bq)/(cp+dq).
    low_num, low_den = lower.as_integer_ratio()
    high_num, high_den = upper.as_integer_ratio()
    a, b, c, d = 1, 0, 0, 1
    while True:
        part, low_remainder = divmod(low_num, low_den)
        high_part, high_remainder = divmod(high_num, high_den)
        integer = part + bool(low_remainder)
        if integer <= high_part:
            denominator = c * integer + d
            if denominator <= limit:
                return Fraction(a * integer + b, denominator)
            return None

        low_num, low_den, high_num, high_den = high_den, high_remainder, low_den, low_remainder
        a, b, c, d = part * a + b, a, part * c + d, c
        # After inversion both the numerator and denominator are at
        # least one. The map preserves reducedness, so cp+dq is exact.
        if c + d > limit:
            return None


def _chart_family_bounded_gcd(first: int, second: int, work: int) -> tuple[int | None, int]:
    high, low = max(first, second), min(first, second)
    while low > 1:
        if not low & (low - 1):
            # A binary remainder can finish by inspecting the trailing bits.
            work -= (high.bit_length() + 63) // 64
            return (min(low, high & -high) if work >= 0 else None), work
        low_bits = low.bit_length()
        work -= low_bits * (high.bit_length() - low_bits + 1)
        if work < 0:
            return None, work
        high, low = low, high % low
    return (1 if low else high), work


def _chart_family_grid_cofactors(first: int, second: int, work: int) -> tuple[int, int, int]:
    # Removing a shared power of two needs no division. In particular,
    # D and 3D on a dyadic grid reduce before touching the Euclidean budget.
    twos = min((first & -first).bit_length(), (second & -second).bit_length()) - 1
    a, b = first >> twos, second >> twos
    common, work = _chart_family_bounded_gcd(a, b, work)
    if common is None:
        return a, b, 0
    return a // common, b // common, work


def _chart_family_grid_total(knots: Sequence[_ChartFamilyWeight], available: Fraction, grid: int) -> int | None:
    available_den = available.denominator
    available_whole, available_remainder = divmod(available.numerator * grid, available_den)
    available_bits = available_den.bit_length()
    available_words = (available_bits + 63) // 64
    remainder_words = (available_remainder.bit_length() + 63) // 64
    available_complement = available_den - available_remainder
    complement_words = (available_complement.bit_length() + 63) // 64
    work = _CHART_FAMILY_GRID_COMPARISON_WORK
    reduction_work = _CHART_FAMILY_GRID_REDUCTION_WORK
    prior_wide = cached = 0
    available_cofactor = knot_cofactor = 0
    total = 0
    for weight in knots:
        knot = weight.knot
        den = knot.mass.denominator
        whole, remainder = divmod(knot.mass.numerator * grid, den)
        if knot.reflected:
            # Borrow exactly when the reflected fractional part would be negative.
            if den == available_den or not available_remainder or not remainder:
                borrow = available_remainder < remainder
            else:
                den_bits = den.bit_length()
                den_words = (den_bits + 63) // 64
                remainder_size = (remainder.bit_length() + 63) // 64
                complement = den - remainder
                complement_size = (complement.bit_length() + 63) // 64
                direct = remainder_words * den_words + available_words * remainder_size
                mirrored = complement_words * den_words + available_words * complement_size
                wide = min(available_bits, den_bits) > _CHART_FAMILY_DENOMINATOR_GROWTH_BITS
                if den != cached and (min(direct, mirrored) > work or wide and den == prior_wide):
                    available_cofactor, knot_cofactor, reduction_work = _chart_family_grid_cofactors(
                        available_den, den, reduction_work
                    )
                    cached = den
                # Cheap narrow comparisons leave the wide-grid history intact.
                if wide:
                    prior_wide = den
                if den == cached:
                    first_factor, second_factor = available_cofactor, knot_cofactor
                    first_words = (first_factor.bit_length() + 63) // 64
                    second_words = (second_factor.bit_length() + 63) // 64
                    direct = remainder_words * second_words + first_words * remainder_size
                    mirrored = complement_words * second_words + first_words * complement_size
                else:
                    first_factor, second_factor = available_den, den
                work -= min(direct, mirrored)
                if work < 0:
                    return None
                if mirrored < direct:
                    # Comparing the distances to one reverses the strict
                    # ordering of the fractional remainders.
                    borrow = available_complement * second_factor > complement * first_factor
                else:
                    borrow = available_remainder * second_factor < remainder * first_factor
            whole = available_whole - whole - borrow
        total += whole
    return total


def _chart_family_compact_cuts(
    active: Sequence[_SparseProfile],
    frontier: _ChartFamilyFrontier,
    first_risk: Fraction,
    second_risk: Fraction,
    worst: Fraction,
    maximum_rows: int,
) -> Iterator[_SparseProfile]:
    weights, available, fixed = frontier.weights, frontier.available, frontier.fixed_moments
    knots = sorted((weights[profile] for profile in active), key=lambda item: item.order)
    lower, upper = knots[0].knot.first_mass(available), knots[-1].knot.first_mass(available)
    midpoint = (lower + upper) / 2
    simple_mass = _simplest_chart_family_mass(lower, upper, _CHART_FAMILY_WORK_LIMIT)

    def coefficients(mass: Fraction) -> tuple[Fraction, Fraction]:
        index = bisect_right(knots, mass, key=lambda item: item.knot.first_mass(available)) - 1
        current = knots[index]
        first_weight, left = current.first, current.knot.first_mass(available)
        if mass != left:
            following = knots[index + 1]
            right = following.knot.first_mass(available)
            first_weight += (mass - left) / (right - left) * (following.first - first_weight)
        first_weight += fixed[0]
        second_weight = (worst - first_risk * first_weight) / second_risk
        return first_weight, second_weight

    references = frontier.references
    deferred: list[tuple[Fraction, Fraction]] = []

    def compact(mass: Fraction) -> Iterator[_SparseProfile]:
        pair = coefficients(mass)
        if _chart_family_cut_words(frontier.directions, pair) <= _CHART_FAMILY_WORK_LIMIT:
            yield _combine_chart_profiles(frontier.directions, pair)
        elif references is not None:
            deferred.append(pair)

    if simple_mass is not None:
        yield from compact(simple_mass)

    width = upper - lower
    # Finer ties and larger row counts call for a finer approximation.
    # Allow a word-squared charge per knot at the fixed-grid precision.
    budget_bits = 64 * math.isqrt(_CHART_FAMILY_WORK_LIMIT // len(knots))
    width_bits = width.denominator.bit_length() - width.numerator.bit_length()
    bits = min((budget_bits - 3) // 2, max(64, width_bits + maximum_rows.bit_length() + 1))
    # Grid spacing stays below half the spacing between distinct fractions
    # with denominators of the chosen width.
    grid = 1 << (2 * bits + 2)
    total = _chart_family_grid_total(knots, available, grid)
    candidates: tuple[Fraction, ...] = (midpoint,)
    if total is not None:
        grid_mean = Fraction(total, grid * len(knots))
        near_mean = grid_mean.limit_denominator((1 << bits) - 1)
        # Reconstruction can move a usable grid point out of a narrow tie.
        candidates = (near_mean, grid_mean, midpoint)
    for mass in dict.fromkeys(candidates):
        if mass == simple_mass or not lower <= mass <= upper:
            continue
        yield from compact(mass)

    # Finish the ordinary compact candidates before a reference-scale cut
    # can use any of their shared row-search allowance.
    yield from _chart_family_reference_cuts(references, deferred)


def _chart_family_reference_cuts(
    references: tuple[_SparseProfile, _SparseProfile] | None, pairs: Sequence[tuple[Fraction, Fraction]]
) -> Iterator[_SparseProfile]:
    if references is None:
        return
    reference_work = _BOUNDED_PROFILE_WORK_LIMIT

    def spend_reference(units: int) -> bool:
        nonlocal reference_work
        reference_work -= units
        return reference_work >= 0

    for pair in pairs:
        cut = _chart_family_equal_reference_cut(references, pair, spend_reference)
        if cut is not None:
            yield cut


class _ChartFamilyCertificate(NamedTuple):
    certified: bool
    counts: list[int] | None
    tried_compact_cuts: bool = False


def _try_chart_family_certificate(
    profiles: tuple[_SparseProfile, ...],
    minima: list[int],
    target: Fraction,
    allowance: int,
    *,
    frontier: _ChartFamilyFrontier | None = None,
) -> _ChartFamilyCertificate:
    def risk(profile: _SparseProfile, counts: list[int]) -> Fraction:
        return sum((cost / counts[i] for i, cost in profile), Fraction(0))

    scores = [risk(profile, minima) for profile in profiles]
    worst = max(scores)
    active = [profile for profile, score in zip(profiles, scores, strict=True) if score == worst]
    work = min(_BOUNDED_PROFILE_WORK_LIMIT, _CHART_FAMILY_WORK_LIMIT)
    mean = (
        _chart_family_factorized_mean(
            active, work, frontier, risk(frontier.directions[0], minima), risk(frontier.directions[1], minima), worst
        )
        if frontier is not None and len(active) > _CHART_FAMILY_UNGUARDED_CHARTS
        else None
    )
    if mean is None:
        mean = _chart_family_certificate_mean(active, work)
    candidates: Iterable[_SparseProfile]
    if mean is not None:
        candidates = (mean,)
        # Exact averaging has its own arithmetic limit. Solving the
        # resulting single profile uses the ordinary row-search budget.
        work = _BOUNDED_PROFILE_WORK_LIMIT
    elif frontier is not None:
        first, second = frontier.directions
        candidates = _chart_family_compact_cuts(
            active, frontier, risk(first, minima), risk(second, minima), worst, sum(minima) + allowance
        )
    else:
        return _ChartFamilyCertificate(False, None)

    def spend(units: int) -> None:
        nonlocal work
        work -= units
        if work < 0:
            raise _RobustSpecializationUnavailable("The chart-family certificate exceeds its work limit.")

    for cut in candidates:
        try:
            witness = _minimum_box_profile_counts((cut,), minima, target, allowance, charge=spend)
        except _RobustSpecializationUnavailable:
            break
        if witness is None or all(risk(profile, witness) <= target for profile in profiles):
            return _ChartFamilyCertificate(True, witness, tried_compact_cuts=mean is None)
    return _ChartFamilyCertificate(False, None, tried_compact_cuts=mean is None)


def _minimum_overlapping_box_chart_counts(
    profiles: list[_SparseProfile],
    minima: list[int],
    lower: list[Fraction],
    upper: list[Fraction],
    target: Fraction,
    allowance: int,
    *,
    unrestricted: bool,
) -> list[int] | None:
    if unrestricted:
        return _minimum_unrestricted_box_counts(profiles, minima, target, allowance)
    original = profiles, lower, upper
    grouped = _group_overlapping_chart_box(*original)
    resolved, counts = _try_unrestricted_grouped_box(grouped, original, minima, target, allowance)
    if resolved:
        return counts
    profiles, lower, upper = grouped
    resolved, counts, weights = _probe_capped_box_floors(profiles, minima, lower, upper, target, allowance)
    if resolved:
        return counts
    reduced = _restrict_overlapping_chart_box(*grouped) if weights is not None else grouped
    resolved, counts = _try_dominance_restricted_chart_counts(reduced, grouped, minima, target, allowance)
    if resolved:
        return counts
    floor_weights = weights if grouped == original else None
    if grouped == original:
        return _minimum_capped_overlapping_chart_counts(
            profiles, minima, lower, upper, target, allowance, floor_weights=floor_weights
        )
    fixed = lower if sum(lower) == 1 else upper if sum(upper) == 1 else None
    if fixed is not None:
        combined = _combine_chart_profiles(profiles, fixed)
        return _minimum_box_profile_counts((combined,), minima, target, allowance)
    if len(profiles) == 2:
        grouped_unrestricted = not any(lower) and all(cap == 1 for cap in upper)
        return _minimum_two_grouped_chart_counts(
            profiles,
            minima,
            lower,
            upper,
            target,
            allowance,
            ungrouped=original,
            grouped_unrestricted=grouped_unrestricted,
            floor_weights=floor_weights,
        )
    return _minimum_grouped_capped_chart_counts(original, grouped, minima, target, allowance, floor_weights)


def _minimum_grouped_capped_chart_counts(
    original: tuple[list[_SparseProfile], list[Fraction], list[Fraction]],
    grouped: tuple[list[_SparseProfile], list[Fraction], list[Fraction]],
    minima: list[int],
    target: Fraction,
    allowance: int,
    floor_weights: list[Fraction] | None = None,
) -> list[int] | None:
    profiles, lower, upper = original
    try:
        return _minimum_capped_overlapping_chart_counts(
            profiles, minima, lower, upper, target, allowance, floor_weights=floor_weights
        )
    except ValueError as error:
        if str(error) != "The bounded robust target search exceeds its work limit.":
            raise
    profiles, lower, upper = grouped
    return _minimum_capped_overlapping_chart_counts(profiles, minima, lower, upper, target, allowance)


def _wide_common_chart_denominator(profiles: Sequence[_SparseProfile]) -> int:
    divisor = 0
    for profile in profiles:
        for _, cost in profile:
            if cost:
                divisor = math.gcd(divisor, cost.denominator)
                if divisor.bit_length() <= _CHART_FAMILY_DENOMINATOR_GROWTH_BITS:
                    return 1
    return divisor or 1


def _prefer_scaled_chart_family_frontier(box: _ChartFamilyBox, profiles: Sequence[_SparseProfile], divisor: int) -> bool:
    # Each positive capacity adds at most one knot. Distinct support bounds
    # how many coefficients each knot can retain.
    knots = 2 + sum(bool(cap) for _, _, cap in chain(box.first, box.second))
    support = len({face for direction in box.directions for face, _ in direction})
    entries = min(knots * support, _CHART_FAMILY_WORK_LIMIT)
    divisor_bits = divisor.bit_length()
    input_bits = max(
        cost.numerator.bit_length() + cost.denominator.bit_length() - divisor_bits + 1
        for profile in profiles
        for _, cost in profile
        if cost
    )
    probability_bits = max(
        max(max(lo.denominator.bit_length(), cap.denominator.bit_length()) for _, lo, cap in chain(box.first, box.second)),
        max((lo.denominator.bit_length() for lo in box.zero), default=0),
    )
    # Use the widest scaled coefficient or probability operand at each
    # estimated entry. Mixtures of independent grids can grow beyond this
    # projection, so scaled frontiers also charge their actual payload.
    projected = entries * max(input_bits, probability_bits)
    return projected <= _CHART_FAMILY_SCALED_FRONTIER_BITS


def _try_capped_chart_family_counts(
    profiles: list[_SparseProfile],
    minima: list[int],
    lower: list[Fraction],
    upper: list[Fraction],
    target: Fraction,
    allowance: int,
) -> tuple[bool, list[int] | None]:
    box = _chart_family_box(profiles, lower, upper)
    if box is None:
        return False, None
    divisor = _wide_common_chart_denominator(profiles)

    def scaled(charts: list[tuple[Fraction, Fraction, Fraction]]) -> list[tuple[Fraction, Fraction, Fraction]]:
        return [(Fraction(scale.numerator, scale.denominator // divisor), lo, cap) for scale, lo, cap in charts]

    # Scaling changes only the chart scales. Original reference rows
    # still represent the same directions, even when the moments are scaled.
    # Keep the original box for cancellation with probability factors.
    units: tuple[int, ...] = (1,)
    if divisor > 1:
        units = (divisor, 1) if _prefer_scaled_chart_family_frontier(box, profiles, divisor) else (1, divisor)
    for unit in units:
        trial = box._replace(first=scaled(box.first), second=scaled(box.second)) if unit > 1 else box
        trial_target = target * unit if unit > 1 else target
        coefficient_bit_budget = _CHART_FAMILY_SCALED_FRONTIER_BITS if unit > 1 else None
        frontier = _chart_family_frontier_from_box(trial, lower, coefficient_bit_budget=coefficient_bit_budget)
        while frontier is not None:
            certificate = _try_chart_family_certificate(
                tuple(frontier.weights), minima, trial_target, allowance, frontier=frontier
            )
            if certificate.certified:
                return True, certificate.counts
            retry_original_grid = frontier.first_shifted and certificate.tried_compact_cuts
            # Release the failed frontier before rebuilding in either
            # the original coordinates or the original coefficient units.
            del frontier
            if not retry_original_grid:
                break
            frontier = _chart_family_frontier_from_box(
                trial, lower, shift_coordinates=False, coefficient_bit_budget=coefficient_bit_budget
            )
    return False, None


def _minimum_capped_overlapping_chart_counts(
    profiles: list[_SparseProfile],
    minima: list[int],
    lower: list[Fraction],
    upper: list[Fraction],
    target: Fraction,
    allowance: int,
    *,
    floor_weights: list[Fraction] | None = None,
) -> list[int] | None:
    if len(profiles) == 2:
        return _minimum_two_overlapping_box_chart_counts(profiles, minima, lower, upper, target, allowance)
    symmetric_limit = None
    try:
        certified, counts = _try_symmetric_shared_box_counts(
            profiles, minima, lower, upper, target, allowance, floor_weights=floor_weights
        )
        if certified:
            return counts
    except ValueError as error:
        if str(error) != "The bounded robust target search exceeds its work limit.":
            raise
        symmetric_limit = error
    if sum(map(len, profiles)) <= _CHART_FAMILY_WORK_LIMIT:
        certified, result = _try_capped_chart_family_counts(profiles, minima, lower, upper, target, allowance)
        if certified:
            return result
    if symmetric_limit is not None:
        raise symmetric_limit
    return _minimum_separated_box_counts(profiles, minima, lower, upper, target, allowance, floor_weights)


def _minimum_two_grouped_chart_counts(
    profiles: list[_SparseProfile],
    minima: list[int],
    lower: list[Fraction],
    upper: list[Fraction],
    target: Fraction,
    allowance: int,
    *,
    ungrouped: tuple[list[_SparseProfile], list[Fraction], list[Fraction]],
    grouped_unrestricted: bool,
    floor_weights: list[Fraction] | None = None,
) -> list[int] | None:
    first, second = (sum(cost / minima[i] for i, cost in profile) for profile in profiles)
    original_profiles, original_lower, original_upper = ungrouped
    original_first = not grouped_unrestricted or first == second
    if original_first:
        try:
            return _minimum_separated_box_counts(
                original_profiles, minima, original_lower, original_upper, target, allowance, floor_weights
            )
        except _RobustSpecializationUnavailable:
            pass
        except ValueError as error:
            if str(error) != "The bounded robust target search exceeds its work limit.":
                raise
    # A grouped unrestricted box has two full endpoint constraints.
    # Give that exact inverse one work allowance per endpoint.
    work_limit = _BOUNDED_PROFILE_WORK_LIMIT * (2 if grouped_unrestricted else 1)
    try:
        return _minimum_two_overlapping_box_chart_counts(
            profiles,
            minima,
            lower,
            upper,
            target,
            allowance,
            charge=_endpoint_slice_charger(work_limit),
        )
    except ValueError as error:
        if original_first or str(error) != "The bounded robust target search exceeds its work limit.":
            raise
    return _minimum_separated_box_counts(
        original_profiles, minima, original_lower, original_upper, target, allowance, floor_weights
    )


def _minimum_two_overlapping_box_chart_counts(
    profiles: list[_SparseProfile],
    minima: list[int],
    lower: list[Fraction],
    upper: list[Fraction],
    target: Fraction,
    allowance: int,
    *,
    charge: Callable[[int], None] | None = None,
) -> list[int] | None:
    weights = (max(lower[0], 1 - upper[1]), min(upper[0], 1 - lower[1]))
    endpoints = [_combine_chart_profiles(profiles, (weight, 1 - weight)) for weight in weights]
    if any(len(endpoint) == 1 for endpoint in endpoints):
        return _minimum_box_profile_counts(endpoints, minima, target, allowance, charge=charge)
    solve = _minimum_box_endpoint_counts if charge is None else partial(_minimum_box_endpoint_counts, charge=charge)
    active = sorted({i for endpoint in endpoints for i, _ in endpoint})
    if len(active) == len(minima):
        return solve(endpoints, minima, target, allowance)
    positions = {i: j for j, i in enumerate(active)}
    local_endpoints = [tuple((positions[i], cost) for i, cost in endpoint) for endpoint in endpoints]
    local_minima = [minima[i] for i in active]
    counts = solve(local_endpoints, local_minima, target, allowance)
    if counts is None:
        return None
    restored = minima.copy()
    for i, count in zip(active, counts, strict=True):
        restored[i] = count
    return restored


def _realize_box_chart_increments(
    minima: list[int],
    indices: Sequence[Sequence[int]],
    groups: Sequence[tuple[list[Fraction], list[int]]],
    increments: Sequence[int],
) -> list[int]:
    counts = minima.copy()
    for support, (costs, group_floors), extra in zip(indices, groups, increments, strict=True):
        locally_optimal = _minimum_risk_counts(sum(group_floors) + extra, group_floors, costs)
        for j, count in zip(support, locally_optimal, strict=True):
            counts[j] = count
    return counts


def _minimum_box_chart_counts(
    space: BezierSpace,
    stages: list[tuple[int, tuple[int, ...]]],
    charts: list[int],
    lower: list[Fraction],
    upper: list[Fraction],
    target: Fraction,
    allowance: int,
) -> list[int] | None:
    fixed = lower if sum(lower) == 1 else upper if sum(upper) == 1 else None
    minima = [len(proper) for _, proper in stages]
    groups = []
    indices: list[list[int]] = []
    active_lower, active_upper = [], []
    assigned: set[int] = set()
    overlaps = False
    fixed_costs = [Fraction(0)] * len(stages)
    active = [i for i, cap in enumerate(fixed if fixed is not None else upper) if cap]
    coefficients = _box_chart_risk_rows(space, stages, [charts[i] for i in active])
    positions = {cid: i for i, (cid, _) in enumerate(stages)}
    for i, row in zip(active, coefficients, strict=True):
        lo, hi = lower[i], upper[i]
        supported = sorted((positions[cid], Fraction(cost)) for cid, cost in row.items() if cost)
        support = [face for face, _ in supported]
        if not support:
            raise ValueError("Evaluation charts must have nonempty fitting supports.")
        overlaps |= not assigned.isdisjoint(support)
        assigned.update(support)
        costs = [cost for _, cost in supported]
        if fixed is not None:
            for j, cost in zip(support, costs, strict=True):
                fixed_costs[j] += fixed[i] * cost
        groups.append((costs, [minima[j] for j in support]))
        indices.append(support)
        active_lower.append(lo)
        active_upper.append(hi)

    if fixed is not None:
        return _minimum_fixed_weight_counts(fixed_costs, minima, target, allowance)
    unrestricted = not any(active_lower) and all(cap == 1 for cap in active_upper)
    if overlaps:
        profiles = [tuple(zip(support, costs, strict=True)) for support, (costs, _) in zip(indices, groups, strict=True)]
        return _minimum_overlapping_box_chart_counts(
            profiles, minima, active_lower, active_upper, target, allowance, unrestricted=unrestricted
        )
    increments = (
        _minimum_independent_chart_increments(
            groups, [Fraction(1)] * len(groups), target, allowance, _minimum_fixed_weight_counts
        )
        if unrestricted
        else _minimum_box_chart_increments(
            groups, active_lower, active_upper, target, allowance, _minimum_risk_counts, _minimum_fixed_weight_counts
        )
    )
    return None if increments is None else _realize_box_chart_increments(minima, indices, groups, increments)


def _minimum_point_box_counts(
    lower: list[Fraction], upper: list[Fraction], target: Fraction, allowance: int
) -> list[int] | None:
    if target < Fraction(1, allowance + 1):
        return None
    floors = [1] * len(lower)
    if target >= 1:
        return floors
    lo_total, hi_total = sum(lower), sum(upper)
    if lo_total == 1 or hi_total == 1:
        fixed = lower if lo_total == 1 else upper
        return _minimum_fixed_weight_counts(fixed, floors, target, allowance)
    if not lo_total and all(cap in (0, 1) for cap in upper):
        required = math.ceil(1 / target)
        return [required if cap else 1 for cap in upper]
    if lower.count(lower[0]) == upper.count(upper[0]) == len(floors):
        return _minimum_symmetric_point_counts(len(floors), lower[0], upper[0], target)
    if len(floors) == 2:
        return _minimum_two_point_box_counts(lower, upper, target)
    return _minimum_box_point_counts(lower, upper, target, allowance, _minimum_fixed_weight_counts)


def _point_box_counts_with_inactive(
    lower: list[Fraction], upper: list[Fraction], target: Fraction, allowance: int
) -> list[int] | None:
    active = [i for i, hi in enumerate(upper) if hi]
    selected = _minimum_point_box_counts([lower[i] for i in active], [upper[i] for i in active], target, allowance)
    if selected is None:
        return None
    counts = [1] * len(upper)
    for i, count in zip(active, selected, strict=True):
        counts[i] = count
    return counts


def minimum_box_robust_skeleton_risk_counts(
    space: BezierSpace,
    target_risk: float | int | Fraction,
    evaluation_weight_bounds: Mapping[int, _WeightInterval]
    | Mapping[Simploid, _WeightInterval]
    | Mapping[int | Simploid, _WeightInterval],
    *,
    max_additional_rows: int,
) -> dict[int, int]:
    """Find minimum counts with interval-constrained evaluation weights.

    Parameters
    ----------
    space
        A space of point cells or addressable assembled charts.
        These charts may have overlapping fitting supports.
    target_risk
        A finite positive target for the worst risk over admissible weights.
    evaluation_weight_bounds
        (Lower, upper) probability intervals keyed by cell ID or handle.
        Supply every point cell for a point-only space. For assembled
        charts, omitted cells have zero evaluation weight.
        Admissible weight vectors sum to one.
        Fractions specify exact bounds. Float values use their exact
        binary values.
    max_additional_rows
        Nonnegative row allowance above the proper-control floors.

    Returns
    -------
    dict of int to int
        Counts keyed by cell ID. Their sum is the least feasible total.

    Raises
    ------
    TypeError
        If the space is not a BezierSpace.
    ValueError
        If the inputs are invalid, the target is infeasible within the row
        allowance, or the exact search exceeds its work limit.

    Notes
    -----
    At fixed counts, the worst distribution assigns available mass first
    to points with the largest inverse counts, subject to their intervals.
    The optimizer checks thresholds at reciprocals of attainable counts
    and allocates the rows at each threshold by exact marginal decreases.
    Identical intervals give a balanced optimal point design in closed form.
    For assembled charts, a score is the minimum population-Gram risk
    within its fitting support at a given subtotal. Independent chart
    scores supply the thresholds, using the computed float64 per-chart
    coefficients and exact rational combinations.
    Fixed weights give a single combined risk, including for charts
    with overlapping supports. With unrestricted weights, every chart
    must meet the target. Two overlapping charts use both endpoints of
    the admissible weight interval. With more overlapping charts, the
    search adds a worst admissible weight profile whenever the current
    design violates the risk target.
    Use :func:`~sample_skeleton_with_counts` to realize the resulting counts.
    """
    if _single_skeleton(space) or not space.n_cells:
        raise ValueError("Box-constrained evaluation weights require disjoint point cells or addressable assembled charts.")
    stages = _skeleton_stages(space)
    faces = [cid for cid, _ in stages]
    target = _positive_risk_target(target_risk)
    allowance = _integer(max_additional_rows, "max_additional_rows")
    point_cells = not any(cell.dimensions for cell in space.cells)
    bounds = _box_weight_intervals(space, evaluation_weight_bounds, point_cells)
    if point_cells and len(bounds) != len(faces):
        raise ValueError("evaluation_weight_bounds must give one interval per point cell.")
    charts = faces if point_cells else list(bounds)
    lower = [bounds[cid][0] for cid in charts]
    upper = [bounds[cid][1] for cid in charts]
    lo_total, hi_total = sum(lower, Fraction(0)), sum(upper, Fraction(0))
    if not lo_total <= 1 <= hi_total:
        raise ValueError("The evaluation weight intervals must admit a probability vector.")
    lower, upper = _tightened_box_weights(lower, upper)
    if point_cells:
        counts = _point_box_counts_with_inactive(lower, upper, target, allowance)
    else:
        counts = _minimum_box_chart_counts(space, stages, charts, lower, upper, target, allowance)
    if counts is None or sum(counts) > sum(len(proper) for _, proper in stages) + allowance:
        raise ValueError("No box-constrained robust design meets its target within max_additional_rows.")
    return dict(zip(faces, counts, strict=True))


def finite_skeleton_counts(
    space: BezierSpace, n: int, *, evaluation_weights: _CellWeights | None = None, max_distinct_counts: int | None = None
) -> dict[int | tuple[int, ...], int]:
    r"""Allocate an integer skeleton budget subject to proper-control row counts.

    For each active face :math:`s`, reserve one row per proper control.
    Distribute the remaining rows to minimize the population-Gram risk
    approximation :math:`\sum_s c_s/n_s`. Here :math:`c_s` is the face's
    asymptotic coefficient, while :math:`n_s` is its realized row count.
    At large budgets, a count limit can sometimes be met by reassigning
    tied marginal gains while preserving the unrestricted optimum.
    The default greedy allocation compares marginal reductions exactly for the
    computed coefficients, with ties broken in fitting order. At large
    budgets it selects a prefix of marginal gains in one search. With two
    permitted counts the exact search examines floor thresholds and group
    sizes. Larger effective limits use dynamic programming over the rows above
    the minimum counts. With a common order of risks and floors, the optimizer
    can exploit that order to reduce the search. At sufficiently large
    budgets it can also restrict positive-risk groups to windows near
    their relaxed counts and reserve the least compatible budget for
    zero-risk groups. Use ``allocation="finite"`` in
    :func:`~sample_skeleton` to sample these counts.

    Parameters
    ----------
    space
        A simplex, simploid or assembled space with positive factor degrees.
    n
        Total rows, at least the number of controls.
    evaluation_weights
        Evaluation measure as in :func:`~skeleton_risk_coefficients`.
    max_distinct_counts
        Positive limit on distinct per-face row counts. The default ``None``
        allows arbitrary counts. Every limit enforces the per-face minima
        and entire budget.

    Returns
    -------
    dict of int or tuple of int to int
        Row count by cell ID on addressable spaces and by vertex tuple
        on a bare simplex or simploid.

    Raises
    ------
    ValueError
        If the budget is insufficient or infeasible under the count limit,
        the count limit or evaluation weights are invalid, or risk
        coefficients cannot be computed reliably. Also raised if the exact
        count search exceeds its work limit.
    """
    single = _single_skeleton(space)
    _integer(n, "n", space.n_controls)
    if max_distinct_counts is not None:
        _integer(max_distinct_counts, "max_distinct_counts", 1)
    weights = _evaluation_probabilities(space, evaluation_weights)
    faces, minima, coefficients = _finite_risk_profile(space, single, weights)
    counts = _finite_risk_counts(n, minima, coefficients, max_distinct_counts)
    return dict(zip(faces, counts, strict=True))


def _face_counts(
    dimensions: Sequence[int], degree: Sequence[int], m: int, count: int, generator: torch.Generator
) -> list[tuple[tuple[int, ...], int]]:
    """Faces of the ``m``-skeleton that receive its rows, with their counts: an equal split, the remainder on random faces."""
    blocks, shapes = _blocks(dimensions), _sampled_shapes(dimensions, degree, m)
    faces_per_shape = [_n_faces(dimensions, sizes) for sizes in shapes]
    n_faces = sum(faces_per_shape)
    if 2 * count < n_faces:
        # Every face gets at most one row. Rejection sampling of distinct faces costs O(count) draws on average
        # and avoids listing all faces of a wide simplex. Drawing a shape in proportion to its number of faces,
        # then each factor's vertices uniformly, makes every face equally likely.
        weights = torch.tensor(faces_per_shape, dtype=torch.float64) if len(shapes) > 1 else None
        chosen: set[tuple[int, ...]] = set()
        while len(chosen) < count:
            sizes = shapes[0] if weights is None else shapes[int(torch.multinomial(weights, 1, generator=generator))]
            face: tuple[int, ...] = ()
            for block, size in zip(blocks, sizes, strict=True):
                vertices = torch.randperm(len(block), generator=generator)[:size].tolist()
                face += tuple(sorted(block.start + v for v in vertices))
            chosen.add(face)
        return [(face, 1) for face in sorted(chosen)]
    faces = sorted(
        sum(parts, ())
        for sizes in shapes
        for parts in product(*(combinations(block, size) for block, size in zip(blocks, sizes, strict=True)))
    )
    per_face = torch.full((n_faces,), count // n_faces, dtype=torch.long)
    per_face[torch.randperm(n_faces, generator=generator)[: count % n_faces]] += 1
    return [(face, rows) for face, rows in zip(faces, per_face.tolist(), strict=True) if rows]


def _interior_lattice(n: int, sizes: Sequence[int], degree: Sequence[int]) -> torch.Tensor:
    """Cycle through an interior interpolation lattice for the proper controls."""
    factors = [
        [tuple((value + 1) / d for value in alpha) for alpha in _simplex_indices(k, d - k)]
        for k, d in zip(sizes, degree, strict=True)
    ]
    nodes = torch.tensor([sum(parts, ()) for parts in product(*factors)], dtype=torch.float64)
    return nodes[torch.arange(n) % len(nodes)]


def _bare_lattice_design(cell: Cell) -> tuple[Points, list[int]]:
    """Enumerate the lattice in face order and multiply the integer factor weights."""
    indices = _indices(cell.dimensions, cell.degree)
    faces = _control_faces(cell.dimensions, cell.degree)
    # The stable sort preserves lattice order within each face.
    order = sorted(range(len(indices)), key=lambda i: (len(faces[i]), faces[i]))
    parameters = torch.empty(len(indices), cell.width, dtype=torch.float64)
    costs = [1] * len(indices)
    for factor, (block, degree) in enumerate(zip(_blocks(cell.dimensions), cell.degree, strict=True)):
        alphas = [indices[i][factor] for i in order]
        patterns = {alpha: tuple(sorted(a for a in alpha if a)) for alpha in set(alphas)}
        weights = _lattice_factor_weights(len(block), degree, set(patterns.values()))
        node_weights = {alpha: weights[pattern] for alpha, pattern in patterns.items()}
        costs = [cost * node_weights[alpha] for cost, alpha in zip(costs, alphas, strict=True)]
        parameters[:, block] = torch.tensor(alphas, dtype=torch.float64) / degree
    return Points(parameters), costs


_IDENTIFIED_LATTICE_WORK_LIMIT = 1 << 20


def _can_sum_chart_lattice_energies(space: BezierSpace) -> bool:
    """Check that every chart face has an ordinary face map."""
    return bool(space._topology) and all(
        sum(space.cells[base].dimensions) == sum(cell.dimensions) - 1
        for cell, faces in zip(space.cells, space._topology, strict=True)
        for _, _, base, _ in faces
    )


def _proper_lattice_factor(dimension: int, degree: int) -> torch.Tensor:
    size = math.comb(degree - 1, dimension)
    if size**2 > _ASSEMBLED_RISK_ENTRIES:
        raise ValueError("exact lattice sampling exceeds the proper-design rank check limit.")
    sites = _interior_lattice(size, (dimension + 1,), (degree,))
    reduced_degree = degree - dimension - 1
    indices = _simplex_indices(dimension + 1, reduced_degree)
    # For alpha = beta + 1, the proper basis is the degree-reduced
    # basis scaled by a row product and inverse column factorial ratios.
    scales = torch.tensor([math.prod(value + 1 for value in beta) for beta in indices], dtype=torch.float64)
    reduced = bernstein_basis((dimension,), (reduced_degree,), sites)
    return reduced * (scales[:, None] / scales)


_ProperLatticeFactor = tuple[torch.Tensor, float, torch.Tensor]


def _replicated_lattice_block_full_rank(factors: Sequence[_ProperLatticeFactor], repeats: Sequence[int]) -> bool | None:
    epsilon = torch.finfo(torch.float64).eps
    cutoff = epsilon * sum(repeats)
    margin = 8 * epsilon
    ratio = math.prod(relative for _, relative, _ in factors)
    low, high = min(repeats), max(repeats)
    # Scaling rows gives a lower bound on the relative singular value.
    if ratio * math.sqrt(low / high) > cutoff + margin:
        return True
    if low == high:
        return False if ratio < cutoff - margin else None
    if len(repeats) ** 2 > _ASSEMBLED_RISK_ENTRIES:
        # Bound the largest singular value using the Frobenius norm
        # of the extra rows above the uniform minimum replication.
        normalized_norms = torch.ones(1, dtype=torch.float64)
        for _, _, norms in factors:
            normalized_norms = torch.kron(normalized_norms, norms)
        extra = torch.tensor(repeats, dtype=torch.float64) - low
        inflation = math.sqrt(1 + (extra @ normalized_norms).item() / low)
        if ratio > (cutoff + margin) * inflation:
            return True
        raise ValueError("exact lattice sampling exceeds the proper-design rank check limit.")
    design = torch.ones((1, 1), dtype=torch.float64)
    for factor, _, _ in factors:
        design = torch.kron(design, factor)
    weights = torch.tensor(repeats, dtype=torch.float64).sqrt()
    singular = torch.linalg.svdvals(design * weights[:, None])
    relative = (singular[-1] / singular[0]).item()
    return None if abs(relative - cutoff) <= margin else relative > cutoff


def _fitting_lattice_rank(
    space: BezierSpace, cid: int, proper: Sequence[int], sites: torch.Tensor, repeats: Sequence[int]
) -> bool:
    n = sum(repeats)
    if max(n * len(space.cells[cid].controls), space.n_controls * len(proper)) > _ASSEMBLED_RISK_ENTRIES:
        raise ValueError("exact lattice sampling exceeds the proper-design rank check limit.")
    rows = torch.repeat_interleave(torch.arange(len(repeats)), torch.tensor(repeats))
    points = Points(sites[rows], torch.full((n,), cid, dtype=torch.long))
    outputs = torch.zeros((n, 1), dtype=torch.float64)
    free = torch.zeros(space.n_controls, dtype=torch.bool)
    free[list(proper)] = True
    coefficients = torch.zeros((space.n_controls, 1), dtype=torch.float64)
    problem = LeastSquaresProblem(space, Samples(points, outputs), QuadraticPenalty(), (free, coefficients))
    design = problem.dense()
    cutoff = torch.finfo(design.dtype).eps * max(design.shape)
    return int(torch.linalg.lstsq(design, outputs, rcond=cutoff, driver="gelsd").rank) == len(proper)


def _check_proper_lattice_ranks(space: BezierSpace, nodes: Points, counts: Sequence[int]) -> None:
    """Check the repeated proper designs using their compressed row blocks."""
    offset = 0
    cached: dict[tuple[int, int], _ProperLatticeFactor] = {}
    for cid, controls in _skeleton_stages(space):
        cell = space.cells[cid]
        end = offset + len(controls)
        repeats = counts[offset:end]
        sites = nodes.parameters[offset:end]
        offset = end
        keys = tuple(zip(cell.dimensions, cell.degree, strict=True))
        for key in keys:
            if key not in cached:
                factor = _proper_lattice_factor(*key)
                singular = torch.linalg.svdvals(factor)
                ratio = (singular[-1] / singular[0]).item()
                norms = (factor / singular[0]).square().sum(dim=1)
                cached[key] = factor, ratio, norms
        full_rank = _replicated_lattice_block_full_rank([cached[key] for key in keys], repeats)
        if full_rank is None:
            full_rank = _fitting_lattice_rank(space, cid, controls, sites, repeats)
        if not full_rank:
            raise ValueError(f"exact lattice sampling has a numerically rank-deficient design on cell {cid}.")


def _lattice_energy_denominator(vertices: int, degree: int) -> int:
    return math.factorial(degree) ** 2 * math.prod(range(vertices, vertices + 2 * degree))


class _CardinalCrossMoments:
    def __init__(self) -> None:
        self.work = _IDENTIFIED_LATTICE_WORK_LIMIT
        self.values: dict[tuple[int, int, tuple[tuple[int, int], ...]], Fraction] = {}

    def spend(self, amount: int) -> None:
        self.work -= amount
        if self.work < 0:
            raise _WindowSearchLimit

    def prepare(self, cell: Cell, first: SimploidIndex, second: SimploidIndex) -> None:
        for dimension, degree, left, right in zip(cell.dimensions, cell.degree, first, second, strict=True):
            vertices = dimension + 1
            self.spend(2 * vertices)
            if left == right:
                continue
            pairs = tuple(sorted(zip(left, right, strict=True)))
            key = (dimension, degree, pairs)
            if key not in self.values:
                self.spend((degree + 1) ** 3 + vertices * (degree + 1) ** 2)
                integer = _lattice_factor_cross_weight(vertices, degree, pairs)
                self.values[key] = Fraction(integer, _lattice_energy_denominator(vertices, degree))

    def product(
        self,
        cell: Cell,
        factors: Sequence[Mapping[tuple[int, ...], Fraction]],
        first: SimploidIndex,
        second: SimploidIndex,
    ) -> Fraction:
        moment = Fraction(1)
        for dimension, degree, diagonal, left, right in zip(cell.dimensions, cell.degree, factors, first, second, strict=True):
            if left == right:
                moment *= diagonal[left]
            else:
                pairs = tuple(sorted(zip(left, right, strict=True)))
                moment *= self.values[dimension, degree, pairs]
        return moment


def _lattice_identified_fibers(cell: Cell, indices: Sequence[SimploidIndex]) -> list[tuple[int, list[SimploidIndex]]]:
    if len(set(cell.controls)) == len(cell.controls):
        return []
    fibers: dict[int, list[SimploidIndex]] = {}
    for control, index in zip(cell.controls, indices, strict=True):
        fibers.setdefault(control, []).append(index)
    return [(control, group) for control, group in fibers.items() if len(group) > 1]


def _incidence_lattice_design(
    space: BezierSpace, probabilities: Sequence[Fraction], stages: Sequence[tuple[int, tuple[int, ...]]]
) -> tuple[Points, list[Fraction]]:
    """Sum exact cardinal energies across the incident charts of each node."""
    costs = [Fraction(0)] * space.n_controls
    factor_costs: dict[tuple[int, int], dict[tuple[int, ...], Fraction]] = {}
    crosses = _CardinalCrossMoments()
    for cell, weight in zip(space.cells, probabilities, strict=True):
        if not weight:
            continue
        indices = _indices(cell.dimensions, cell.degree)
        fibers = _lattice_identified_fibers(cell, indices)
        for _, fiber in fibers:
            for first, second in combinations(fiber, 2):
                crosses.prepare(cell, first, second)
        factors = []
        for dimension, degree in zip(cell.dimensions, cell.degree, strict=True):
            key = (dimension, degree)
            if key not in factor_costs:
                vertices = dimension + 1
                alphas = _simplex_indices(vertices, degree)
                patterns = {alpha: tuple(sorted(a for a in alpha if a)) for alpha in alphas}
                weights = _lattice_factor_weights(vertices, degree, set(patterns.values()))
                scale = _lattice_energy_denominator(vertices, degree)
                factor_costs[key] = {alpha: Fraction(weights[pattern], scale) for alpha, pattern in patterns.items()}
            factors.append(factor_costs[key])
        for control, index in zip(cell.controls, indices, strict=True):
            costs[control] += weight * math.prod(factor[alpha] for factor, alpha in zip(factors, index, strict=True))
        for control, fiber in fibers:
            for first, second in combinations(fiber, 2):
                costs[control] += 2 * weight * crosses.product(cell, factors, first, second)
    rows = ((cid, len(proper)) for cid, proper in stages)
    nodes = _draw_assembled_faces(space, space.n_controls, rows, "lattice", _generator(0))
    return nodes, [costs[control] for _, proper in stages for control in proper]


def _assembled_lattice_nodes(space: BezierSpace) -> tuple[Points, list[int]]:
    sampled = [(cid, len(proper)) for cid, proper in _skeleton_stages(space)]
    nodes = _draw_assembled_faces(space, space.n_controls, sampled, "lattice", _generator(0))
    return nodes, [cid for cid, _ in sampled]


def _assembled_lattice_design(space: BezierSpace, probabilities: torch.Tensor) -> tuple[Points, list[float]]:
    """Compute cardinal weights against a mixture of assembled chart measures."""
    p = space.n_controls
    evaluated = [(cell, weight) for cell, weight in zip(space.cells, probabilities, strict=True) if weight]
    entries = sum(len(cell.controls) ** 2 for cell, _ in evaluated)
    if p > _ASSEMBLED_RISK_CONTROLS or entries > _ASSEMBLED_RISK_ENTRIES:
        raise ValueError("exact lattice allocation exceeds the dense risk limits.")
    nodes, _ = _assembled_lattice_nodes(space)
    design = space.basis(nodes).to_dense()
    design_condition = torch.linalg.cond(design).item()
    gram_condition = max(_gram_condition(cell.dimensions, cell.degree) for cell, _ in evaluated)
    # Screen for amplification in both interpolation and the quadratic
    # Gram contractions before comparing marginal reductions.
    scale = 16 * (2 * space.width + p + 2) * _UNIT_ROUNDOFF
    if not scale * design_condition * gram_condition <= _RISK_RELATIVE_ERROR:
        raise ValueError("exact lattice allocation is unreliable in float64: an ill-conditioned design or evaluation Gram.")
    inverse = torch.linalg.solve(design, torch.eye(p, dtype=torch.float64))
    costs = torch.zeros(p, dtype=torch.float64)
    for cell, weight in evaluated:
        factor = torch.linalg.cholesky(_local_gram(cell)).T
        mapped = factor @ inverse[list(cell.controls)]
        costs += (weight.sqrt() * mapped).square().sum(dim=0)
    return nodes, costs.tolist()


def _rational_chart_masses(space: BezierSpace, evaluation_weights: _CellWeights | None) -> list[Fraction]:
    masses = [Fraction(0)] * space.n_cells
    if evaluation_weights is None:
        for cid in space.main_cells:
            masses[cid] = Fraction(1)
    else:
        for cell, weight in evaluation_weights.items():
            mass = (
                Fraction(int(weight.numerator), int(weight.denominator))
                if isinstance(weight, numbers.Rational)
                else Fraction(float(weight))
            )
            masses[space.cell_id(cell)] += mass
    total = sum(masses, Fraction(0))
    return [mass / total for mass in masses]


def _exact_lattice_design(
    space: BezierSpace, single: bool, evaluation_weights: _CellWeights | None, *, require_certified: bool = False
) -> tuple[Points, Sequence[float | int | Fraction], bool]:
    """Return the lattice, its weights and whether sampling needs a repeated rank check."""
    probabilities = _evaluation_probabilities(space, evaluation_weights)
    if single:
        nodes, costs = _bare_lattice_design(space.cells[0])
        return nodes, costs, False
    if _can_sum_chart_lattice_energies(space):
        repeated = any(len(set(cell.controls)) != len(cell.controls) for cell in space.cells)
        try:
            nodes, energies = _incidence_lattice_design(
                space, _rational_chart_masses(space, evaluation_weights), _skeleton_stages(space)
            )
            return nodes, energies, repeated
        except _WindowSearchLimit:
            pass
    if _rational_lattice_within_limits(space, probabilities.tolist()):
        masses = _rational_chart_masses(space, evaluation_weights)
        nodes, sampled = _assembled_lattice_nodes(space)
        return nodes, _assembled_rational_lattice_energies(space, sampled, masses), True
    if require_certified:
        raise ValueError("an exact lattice risk target exceeds the dense rational work limits.")
    nodes, approximate = _assembled_lattice_design(space, probabilities)
    return nodes, approximate, False


def _sample_exact_lattice(space: BezierSpace, single: bool, n: int, evaluation_weights: _CellWeights | None) -> Points:
    """Allocate repeats by the integrated squares of the cardinal polynomials."""
    p = space.n_controls
    _integer(n, "n", p)
    nodes, costs, check_rank = _exact_lattice_design(space, single, evaluation_weights)
    counts = _minimum_risk_counts(n, [1] * p, costs)
    if check_rank:
        _check_proper_lattice_ranks(space, nodes, counts)
    rows = torch.repeat_interleave(torch.arange(p), torch.tensor(counts))
    return Points(nodes.parameters[rows], nodes.cell_ids[rows])


def sample_skeleton(
    space: BezierSpace,
    n: int,
    *,
    ratio: Sequence[float] | torch.Tensor | None = None,
    method: Literal["random", "sobol", "lattice"] = "random",
    seed: int | None = None,
    evaluation_weights: _CellWeights | None = None,
    cell_weights: _CellWeights | None = None,
    allocation: Literal["auto", "dimension", "cell", "finite", "exact"] | SkeletonAllocation = "auto",
    max_distinct_counts: int | None = None,
) -> Points:
    """Stratified sample of a simploidal space for inductive skeleton fitting.

    Automatic allocation prefers individual-cell optimal shares and falls back
    to equal-within-dimension shares only when zero-risk cells can be rescued.
    Explicit ``ratio`` or dimension allocation first rounds each dimension's
    budget and splits it equally among active faces, with random remainder
    ties. Cell allocation uses one largest-remainder rounding in fitting order.
    All rows have exact zeros outside their face and are ordered by its dimension.

    A face of a simploid is a product of one face per simplex factor, and its
    random and Sobol rows are uniform on each factor's face. The faces of one skeleton can differ
    in shape: the edges of a prism are triangle edges at an end of the interval
    and intervals at a vertex of the triangle. A skeleton's rows then go only to
    its faces with interior controls (no factor has more vertices than its
    degree). For the original single-cell constructors, an explicit ratio may
    also sample a dimension with no interior controls, using all its faces;
    fitting ignores those rows. Assembled spaces sample active cells only and
    reject positive shares on dimensions without any active cells. On a single
    simplex, either every face of a skeleton has interior controls or none has.

    Parameters
    ----------
    space
        A simplex, simploid or assembled set with positive degrees in positive-dimensional factors.
    n
        Number of rows.
    ratio
        Relative sizes of the 0-, 1-, ..., n-skeletons of a domain of
        dimension n: n + 1 finite nonnegative real entries with a positive sum,
        that is, M entries for a simplex with M vertices. When omitted,
        ``allocation`` chooses the automatic plan, with no rows on skeletons
        without interior controls. Rows on faces without interior controls
        (with more vertices than the degree in some factor) are not used by
        :func:`~torch_bsf.fitting.fit_skeleton_regression`.
    method
        ``"random"`` or ``"sobol"`` coordinates within each face, as in :func:`sample`.
        ``"lattice"`` places observations on a deterministic interior
        interpolation lattice. Use ``allocation="finite"`` to cycle through
        each face's nodes, or ``allocation="exact"`` to optimize each node's
        repeat count.
    seed
        Seed of the local generator for ``"random"`` and ``"sobol"``.
        Lattice coordinates and counts are deterministic.

    evaluation_weights
        Evaluation measure used for automatic optimization. Validated
        independently of explicit sampling shares; see :func:`skeleton_risk_coefficients`.
    cell_weights
        Explicit active-cell shares by cell ID or builder handle, normalized to
        probabilities. Mutually exclusive with ``ratio``. Requires addressable
        faces (``BezierSpace.on_set`` or a zero-dimensional space). Pass the
        ``cell_weights`` field from :func:`optimal_skeleton_ratio` here.

    allocation
        ``"auto"`` (default), strict ``"cell"``, strict ``"dimension"``, ``"finite"``, or ``"exact"``
        strategy, or a reusable :class:`~torch_bsf.SkeletonAllocation` from
        :func:`optimal_skeleton_ratio`. Plans cannot be combined with explicit
        ``ratio`` or ``cell_weights`` and must match the space. Explicit shares
        override automatic optimization; contradictory strict methods raise.
        ``"finite"`` uses :func:`~finite_skeleton_counts` and requires at least
        one row per control in the total budget. It takes no explicit shares.
        ``"exact"`` with ``method="lattice"`` uses the same minimum budget and
        minimizes conditional risk over repeat counts on the fixed lattice
        using integer weights on a single simplex or simploid. Assembled
        spaces use rational chart moments for ordinary face gluing,
        including repeated controls, or rational assembly for small
        collapsed spaces. Larger assemblies may use float64 weights.
        It takes no explicit shares.
    max_distinct_counts
        With ``allocation="finite"``, limit the number of distinct per-face
        row counts. See :func:`~finite_skeleton_counts` for the requirements
        on larger limits. The default ``None`` allows arbitrary counts.

    Returns
    -------
    Points
        Exactly ``n`` CPU float64 rows. Assembled rows carry active nondegenerate
        cell IDs and zero padding. Largest-remainder rounding preserves the
        budget, even for ``n=0`` or budgets below the active-cell count; it does
        not guarantee sufficient rows or rank for fitting. The finite strategy
        guarantees the row counts needed on each face. Dimension shares are
        split equally within each dimension, with randomized remainder ties.
        Pass a plan to inspect its strategy and fallback reason before sampling.
        On assembled spaces, positive shares on empty dimensions or inactive cells are rejected.
        Explicit shares bypass risk conditioning and dense-computation limits.

    Raises
    ------
    TypeError
        If ``space`` is not a :class:`~torch_bsf.BezierSpace`.
    ValueError
        If a positive-dimensional factor has degree zero, ``n`` is not a nonnegative integer,
        ``method`` is unknown, or ``ratio`` is malformed. With the default
        ``ratio``, also if :func:`skeleton_risk_coefficients` rejects the space
        (too high a degree, or too many factors on a simploid); pass ``ratio``
        then. On assembled spaces with collapsed faces or repeated controls,
        exact lattice allocation checks numerical rank for the proper design
        blocks with their allocated repeats. The float64 weight fallback
        checks Gram conditioning and the dense risk limits.

    Examples
    --------
    >>> from torch_bsf import BezierSpace
    >>> from torch_bsf.sampling import sample_skeleton
    >>> points = sample_skeleton(BezierSpace.simplex(2, degree=2), 100, seed=0)
    >>> (points.parameters > 0).sum(1).bincount().tolist()
    [0, 26, 74]
    """
    single = _single_skeleton(space)
    _integer(n, "n")
    _choice(method, "method", ("random", "sobol", "lattice"), message="method must be 'random', 'sobol', or 'lattice'.")
    if max_distinct_counts is not None and allocation != "finite":
        raise ValueError("max_distinct_counts requires allocation='finite'.")
    if allocation == "exact":
        if ratio is not None or cell_weights is not None or method != "lattice":
            raise ValueError("exact allocation requires method='lattice' and takes no explicit ratio or cell_weights.")
        return _sample_exact_lattice(space, single, n, evaluation_weights)
    if method == "lattice" and allocation != "finite":
        raise ValueError("method='lattice' requires allocation='finite' or allocation='exact'.")
    if allocation == "finite":
        if ratio is not None or cell_weights is not None:
            raise ValueError("finite allocation cannot be combined with explicit ratio or cell_weights.")
        finite = finite_skeleton_counts(
            space, n, evaluation_weights=evaluation_weights, max_distinct_counts=max_distinct_counts
        )
        generator = _generator(seed)
        if single:
            faces = cast(Mapping[tuple[int, ...], int], finite)
            return _draw_bare_faces(_skeleton_cell(space), faces.items(), method, generator)
        cells = cast(Mapping[int, int], finite)
        return _draw_assembled_faces(space, n, cells.items(), method, generator)
    if evaluation_weights is not None:
        _evaluation_probabilities(space, evaluation_weights)
    ratio, cell_weights = _sampling_allocation(space, ratio, cell_weights, allocation, evaluation_weights)
    if not single or cell_weights is not None:
        return _sample_assembled_skeleton(space, n, ratio, method, seed, evaluation_weights, cell_weights)
    cell = _skeleton_cell(space)
    counts = _skeleton_counts(n, _skeleton_fractions(ratio, sum(cell.dimensions) + 1))
    generator = _generator(seed)
    # Generate each dimension's remainder assignment before drawing its face coordinates.
    sampled = (
        group
        for m, count in enumerate(counts)
        if count
        for group in _face_counts(cell.dimensions, cell.degree, m, count, generator)
    )
    return _draw_bare_faces(cell, sampled, method, generator)


def _valid_skeleton_face_key(key: object) -> bool:
    if isinstance(key, tuple):
        return all(isinstance(vertex, int) and not isinstance(vertex, bool) for vertex in key)
    return isinstance(key, int) and not isinstance(key, bool)


def sample_skeleton_with_counts(
    space: BezierSpace,
    counts: Mapping[_SkeletonFace, int],
    *,
    method: Literal["random", "sobol", "lattice"] = "random",
    seed: int | None = None,
) -> Points:
    """Draw skeleton points using an explicit per-face row count.

    Parameters
    ----------
    space
        A simplex, simploid or assembled space with positive factor degrees.
    counts
        One integer count per active face. Use cell IDs on assembled
        spaces and face vertex tuples on a bare simplex or simploid.
        Each count must cover the number of proper controls on the face.
    method
        Uniform random, scrambled Sobol, or fixed lattice coordinates.
    seed
        Seed for the local generator used for random and Sobol coordinates.

    Returns
    -------
    Points
        Samples in skeleton fitting order.

    Raises
    ------
    TypeError
        If the space is not a BezierSpace.
    ValueError
        If the counts, method, or skeleton space are invalid.
    """
    single = _single_skeleton(space)
    _choice(method, "method", ("random", "sobol", "lattice"), message="method must be 'random', 'sobol', or 'lattice'.")
    if not isinstance(counts, Mapping) or any(not _valid_skeleton_face_key(face) for face in counts):
        raise ValueError("counts must map face identifiers to integer row counts.")
    values = cast(Mapping[int | tuple[int, ...], int], counts)
    generator = _generator(seed)
    if single:
        cell = _count_budget_cell(space)
        proper = Counter(_control_faces(cell.dimensions, cell.degree))
        faces = _faces_with_interior_controls(cell.dimensions, cell.degree)
        if set(values) != set(faces):
            raise ValueError("counts must cover exactly the active skeleton faces.")
        rows = [(face, _integer(values[face], f"count for face {face}", proper[face])) for face in faces]
        return _draw_bare_faces(cell, rows, method, generator)
    stages = _skeleton_stages(space)
    if set(values) != {cid for cid, _ in stages}:
        raise ValueError("counts must cover exactly the active skeleton faces.")
    cell_rows = [(cid, _integer(values[cid], f"count for cell {cid}", len(proper))) for cid, proper in stages]
    return _draw_assembled_faces(space, sum(count for _, count in cell_rows), cell_rows, method, generator)


def _draw_bare_faces(
    cell: Cell, sampled: Iterable[tuple[tuple[int, ...], int]], method: str, generator: torch.Generator
) -> Points:
    # Each factor's coordinates on a face are normalized to sum to one; ends[j] bounds factor j's coordinates.
    blocks = _blocks(cell.dimensions)
    ends = torch.tensor([block.stop for block in blocks])
    chunks = [torch.zeros(0, cell.width, dtype=torch.float64)]
    for face, rows in sampled:
        chunk = torch.zeros(rows, cell.width, dtype=torch.float64)
        if method == "lattice":
            sizes = [sum(v in block for v in face) for block in blocks]
            chunk[:, face] = _interior_lattice(rows, sizes, cell.degree)
        else:
            exponentials = _exponentials(generator, rows, len(face), method)
            if len(ends) == 1:
                # A single simplex needs no per-factor sums; this path keeps its draws and values unchanged.
                chunk[:, face] = exponentials / exponentials.sum(1, keepdim=True)
            else:
                factor = torch.bucketize(torch.tensor(face), ends, right=True)
                sums = torch.zeros(rows, len(ends), dtype=torch.float64).index_add_(1, factor, exponentials)
                chunk[:, face] = exponentials / sums[:, factor]
        chunks.append(chunk)
    return Points(torch.cat(chunks))


def _sampling_allocation(
    space: BezierSpace,
    ratio: Sequence[float] | torch.Tensor | None,
    cell_weights: _CellWeights | None,
    allocation: Literal["auto", "dimension", "cell"] | SkeletonAllocation,
    evaluation_weights: _CellWeights | None,
) -> tuple[Sequence[float] | torch.Tensor | None, _CellWeights | None]:
    """Resolve an explicit plan or automatic policy, without silently overriding explicit shares."""
    if isinstance(allocation, SkeletonAllocation):
        if ratio is not None or cell_weights is not None:
            raise ValueError("allocation plans and explicit ratio/cell_weights are mutually exclusive.")
        if not space.compatible(allocation.space):
            raise ValueError("allocation plan belongs to an incompatible space.")
        _choice(allocation.strategy, "strategy", ("cell", "dimension"))
        return (None, allocation.cell_weights) if allocation.strategy == "cell" else (allocation.ratio, None)
    _choice(allocation, "allocation", ("auto", "dimension", "cell"))
    if ratio is not None or cell_weights is not None:
        if allocation == "cell" and ratio is not None:
            raise ValueError("ratio is a dimension allocation; select allocation='dimension' or 'auto'.")
        if allocation == "dimension" and cell_weights is not None:
            raise ValueError("cell_weights require allocation='cell' or 'auto'.")
        return ratio, cell_weights
    try:
        plan = optimal_skeleton_ratio(space, evaluation_weights=evaluation_weights, allocation=allocation)
    except ValueError as error:
        raise ValueError(f"{error} Pass ratio explicitly or supply cell_weights.") from error
    return (None, plan.cell_weights) if plan.strategy == "cell" else (plan.ratio, None)


def _assembled_counts(
    space: BezierSpace,
    stages: list[tuple[int, tuple[int, ...]]],
    n: int,
    ratio: Sequence[float] | torch.Tensor | None,
    evaluation_weights: _CellWeights | None,
    cell_weights: _CellWeights | None,
    generator: torch.Generator,
) -> list[int]:
    """Round either explicit cell shares or dimension shares followed by equal within-dimension shares."""
    if cell_weights is not None:
        if ratio is not None:
            raise ValueError("ratio and cell_weights are mutually exclusive.")
        probabilities = _evaluation_probabilities(space, cell_weights, "cell_weights")
        active = {cid for cid, _ in stages}
        if any(w > 0 and cid not in active for cid, w in enumerate(probabilities)):
            raise ValueError("cell_weights may assign positive mass only to cells with proper controls.")
        return _skeleton_counts(n, [probabilities[cid].item() for cid, _ in stages])
    levels = max(sum(c.dimensions) for c in space.cells) + 1
    fractions = _skeleton_fractions(ratio, levels)
    groups = [[k for k, (cid, _) in enumerate(stages) if sum(space.cells[cid].dimensions) == m] for m in range(levels)]
    if any(f > 0 and not group for f, group in zip(fractions, groups, strict=True)):
        raise ValueError("ratio assigns mass to a dimension without active cells.")
    counts = [0] * len(stages)
    for group, count in zip(groups, _skeleton_counts(n, fractions), strict=True):
        if not group or not count:
            continue
        extra = set(torch.randperm(len(group), generator=generator)[: count % len(group)].tolist())
        for j, k in enumerate(group):
            counts[k] = count // len(group) + int(j in extra)
    return counts


def _sample_assembled_skeleton(
    space: BezierSpace,
    n: int,
    ratio: Sequence[float] | torch.Tensor | None,
    method: str,
    seed: int | None,
    evaluation_weights: _CellWeights | None,
    cell_weights: _CellWeights | None,
) -> Points:
    """Draw exactly n rows, tagged with their active nondegenerate cells and padded to the space width."""
    stages = _skeleton_stages(space)
    generator = _generator(seed)
    counts = _assembled_counts(space, stages, n, ratio, evaluation_weights, cell_weights, generator)
    sampled = ((cid, count) for (cid, _), count in zip(stages, counts, strict=True))
    return _draw_assembled_faces(space, n, sampled, method, generator)


def _draw_assembled_faces(
    space: BezierSpace, n: int, sampled: Iterable[tuple[int, int]], method: str, generator: torch.Generator
) -> Points:
    parameters = torch.zeros(n, space.width, dtype=torch.float64)
    ids = torch.empty(n, dtype=torch.long)
    offset = 0
    for cid, count in sampled:
        cell = space.cells[cid]
        if count and cell.width:
            if method == "lattice":
                sizes = [a + 1 for a in cell.dimensions]
                parameters[offset : offset + count, : cell.width] = _interior_lattice(count, sizes, cell.degree)
            else:
                exponentials = _exponentials(generator, count, cell.width, method)
                for block in _blocks(cell.dimensions):
                    t = exponentials[:, block]
                    parameters[offset : offset + count, block] = t / t.sum(1, keepdim=True)
        ids[offset : offset + count] = cid
        offset += count
    return Points(parameters, ids)
