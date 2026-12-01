"""Value-only Bézier simplex and simploid fitting (Kobayashi et al., AAAI 2019).

Algorithm 2 alternates constrained Newton parameter updates and linear
least squares. Algorithm 3 fits faces in increasing support size, preserving
the controls already estimated on their boundaries.
"""

import math
import warnings
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from numbers import Integral
from typing import Any

import torch

from torch_bsf._kernels.combinatorics import _indices, _multinomial, _positions, _recursive_basis, _simplex_indices
from torch_bsf._numeric import _finite_mean
from torch_bsf._skeleton import _blocks, _control_faces, _faces_with_interior_controls
from torch_bsf.core import BezierModel, BezierSpace, Cell, FixedControls, Points, Samples, _integer
from torch_bsf.fitting import fit
from torch_bsf.results import ConvergenceWarning, FitResult


@dataclass(frozen=True)
class PointCloudFitResult:
    """A fitted surface and inferred barycentric rows in observation order.

    ``objective_history`` contains the initial mean squared Euclidean distance
    and each accepted alternating update (no division by output dimension).
    Success describes local numerical convergence, not global optimality or
    identification of a unique parameterization. All tensors are CPU float64.
    """

    model: BezierModel
    parameters: torch.Tensor
    objective_history: tuple[float, ...]
    success: bool
    status: str
    message: str
    n_iterations: int
    parameter_converged: bool
    control_result: FitResult | None

    def require_success(self) -> "PointCloudFitResult":
        """Raise with the termination message if convergence was not established.

        Returns
        -------
        PointCloudFitResult
            This result when convergence was established.
        """
        if not self.success:
            raise RuntimeError(self.message)
        return self


@dataclass(frozen=True)
class SkeletonFitResult:
    """Assembled model and local results keyed by sorted zero-based vertex IDs.

    Each face result contains local barycentric coordinates for that face's
    observations. On a simploid, factors in which the face is a single vertex
    have no local coordinates, so the columns are the face's vertices in the
    other factors, in key order. Previously fitted boundary controls remain
    exactly fixed.
    """

    model: BezierModel
    faces: dict[tuple[int, ...], PointCloudFitResult]
    success: bool
    status: str
    message: str

    def require_success(self) -> "SkeletonFitResult":
        """Raise if any face failed to converge.

        Returns
        -------
        SkeletonFitResult
            This result when every required face fit converged.
        """
        if not self.success:
            raise RuntimeError(self.message)
        return self


def _cell(space: BezierSpace) -> Cell:
    """The cell of a single simplex or simploid whose factors all have positive degree."""
    if not isinstance(space, BezierSpace):
        raise TypeError("space must be a BezierSpace.")
    if space.n_cells != 1:
        raise ValueError("point-cloud fitting requires a single simplex or simploid.")
    cell = space.cells[0]
    if any(d < 1 for d in cell.degree):
        raise ValueError("every positive-dimensional factor requires degree >= 1.")
    return cell


def _values(values: Any) -> torch.Tensor:
    raw = torch.as_tensor(values)
    if raw.is_complex():
        raise ValueError("values must be real.")
    # Preserve direct float64 parsing for Python inputs, but transfer tensors
    # before casting because MPS cannot represent float64.
    y = raw.detach().cpu().double() if isinstance(values, torch.Tensor) else torch.as_tensor(values, dtype=torch.float64).cpu()
    y = y.clone()
    if y.ndim != 2 or min(y.shape) < 1 or not torch.isfinite(y).all():
        raise ValueError("values must be finite with shape (n_samples, n_outputs), both positive.")
    return y


def _project(t: torch.Tensor) -> torch.Tensor:
    """Euclidean projection onto the probability simplex, including its boundary."""
    ordered = t.sort(dim=1, descending=True).values
    offset = ordered.cumsum(1) - 1
    count = torch.arange(1, t.shape[1] + 1, dtype=t.dtype)
    support = (ordered > offset / count).sum(1).clamp_min(1)
    threshold = offset.gather(1, support[:, None] - 1) / support[:, None]
    return (t - threshold).clamp_min(0)


def _project_factors(t: torch.Tensor, dimensions: tuple[int, ...]) -> torch.Tensor:
    """Euclidean projection onto a product of probability simplices, one per factor block."""
    if len(dimensions) == 1:
        return _project(t)
    return torch.cat([_project(t[:, block.start : block.stop]) for block in _blocks(dimensions)], 1)


def _barycenters(n: int, dimensions: tuple[int, ...]) -> torch.Tensor:
    """``n`` copies of the barycenter of every factor."""
    return torch.tensor([1 / (a + 1) for a in dimensions for _ in range(a + 1)], dtype=torch.float64).repeat(n, 1)


def _initial(space: BezierSpace, y: torch.Tensor, initial: BezierModel | None) -> BezierModel:
    cell = _cell(space)
    if initial is not None:
        if not isinstance(initial, BezierModel) or not initial.space.compatible(space) or initial.n_outputs != y.shape[1]:
            raise ValueError("initial must be a compatible BezierModel with the observed output dimension.")
        return BezierModel(space, initial.coefficients.detach().to(device="cpu").to(dtype=torch.float64))
    if not cell.dimensions:
        return BezierModel(space, _finite_mean(y, 0, keepdim=True))
    if len(cell.dimensions) > 1:
        raise ValueError("automatic initialization requires a single simplex; supply initial for a simploid.")
    if y.shape[1] != cell.width:
        raise ValueError("automatic initialization requires one output per vertex; supply initial for other embeddings.")
    vertices = y[y.argmin(0)]
    powers = torch.tensor([a[0] for a in _indices(cell.dimensions, cell.degree)], dtype=torch.float64)
    return BezierModel(space, (powers / cell.degree[0]) @ vertices)


class _Polynomial:
    """Analytic Bernstein derivatives, well-defined even at zero coordinates.

    A product basis function is a product of multinomial coefficients times a monomial in the concatenated
    coordinates, so ``powers`` holds the concatenated multi-indices and ``degrees`` the degree of each factor.
    """

    def __init__(self, model: BezierModel):
        cell = _cell(model.space)
        self.coefficients = model.coefficients.detach()
        self.dimensions, self.degrees = cell.dimensions, cell.degree
        indices = _indices(cell.dimensions, cell.degree)
        self.powers = torch.tensor([sum(a, ()) for a in indices], dtype=torch.long).reshape(len(indices), cell.width)
        self.high = max(cell.degree, default=0) >= 16
        self.factors = torch.tensor(
            [1.0] * len(self.powers)
            if self.high
            else [math.prod(_multinomial(d, factor) for d, factor in zip(cell.degree, a, strict=True)) for a in indices],
            dtype=torch.float64,
        )
        self.max_power = max(cell.degree, default=0)
        self._columns = torch.arange(cell.width)
        # Per derivative multi-index (``axes``), built on first use: the clamped powers and scaled factors of
        # the monomial terms, or for high degrees the lookups into the recursive basis of each factor.
        self._terms: dict[tuple[int, ...], tuple[torch.Tensor, torch.Tensor]] = {}
        self._lookups: dict[tuple[int, ...], list[tuple[slice, int, torch.Tensor, int]] | None] = {}

    def derivative(
        self, t: torch.Tensor, axes: tuple[int, ...] = (), memo: dict[Any, torch.Tensor] | None = None
    ) -> torch.Tensor:
        """The partial derivative along ``axes`` at ``t``.

        ``memo`` caches tables computed from ``t`` alone (powers of the coordinates or factor bases), so that
        several derivatives at the same ``t`` share them; pass the same dictionary only with the same ``t``.
        """
        if self.high:
            return self._high_derivative(t, axes, {} if memo is None else memo)
        terms = self._terms.get(axes)
        if terms is None:
            powers = self.powers.clone()
            factors = self.factors.clone()
            for axis in axes:
                factors *= powers[:, axis].clamp_min(0)
                powers[:, axis] -= 1
            terms = self._terms[axes] = (powers.clamp_min(0), factors)
        powers, factors = terms
        if memo is None:
            monomials = t[:, None, :].pow(powers[None, :, :])
        else:
            table = memo.get("powers")
            if table is None:
                # table[n, i, k] = t[n, i] ** k, the same values as raising t to each term's powers directly.
                table = memo["powers"] = t[:, :, None].pow(torch.arange(self.max_power + 1))
            monomials = table[:, self._columns, powers]
        basis = monomials.prod(2) * factors
        return basis @ self.coefficients

    def _high_derivative(self, t: torch.Tensor, axes: tuple[int, ...], memo: dict[Any, torch.Tensor]) -> torch.Tensor:
        # The derivative of a product basis function is the product of the derivatives of its factors.
        if axes not in self._lookups:
            self._lookups[axes] = self._high_lookups(axes)
        lookups = self._lookups[axes]
        if lookups is None:
            return torch.zeros((len(t), self.coefficients.shape[1]), dtype=t.dtype)
        derivative = torch.ones((len(t), len(self.powers)), dtype=t.dtype)
        for block, degree, indices, scale in lookups:
            key = ("basis", block.start, degree)
            padded = memo.get(key)
            if padded is None:
                basis = _recursive_basis(t[:, block.start : block.stop], degree)
                padded = memo[key] = torch.cat((torch.zeros_like(basis[:, :1]), basis), 1)
            derivative = derivative * (padded[:, indices] * scale)
        return derivative @ self.coefficients

    def _high_lookups(self, axes: tuple[int, ...]) -> list[tuple[slice, int, torch.Tensor, int]] | None:
        """Per factor: its block, derivative degree, 1-based basis positions of the terms (0 for none) and scale.

        ``None`` if the derivative vanishes because some factor is differentiated more often than its degree.
        """
        powers = self.powers.clone()
        for axis in axes:
            powers[:, axis] -= 1
        lookups = []
        for block, full in zip(_blocks(self.dimensions), self.degrees, strict=True):
            degree = full - sum(axis in block for axis in axes)
            if degree < 0:
                return None
            positions = {alpha: i + 1 for i, alpha in enumerate(_simplex_indices(len(block), degree))}
            indices = torch.tensor([positions.get(tuple(row), 0) for row in powers[:, block.start : block.stop].tolist()])
            lookups.append((slice(block.start, block.stop), degree, indices, math.prod(range(degree + 1, full + 1))))
        return lookups

    def geometry(self, t: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        memo: dict[Any, torch.Tensor] = {}
        residual = self.derivative(t, (), memo) - y
        width = t.shape[1]
        jacobian = torch.stack([self.derivative(t, (i,), memo) for i in range(width)], dim=2)
        gradient = torch.einsum("no,noi->ni", residual, jacobian)
        hessian = torch.einsum("noi,noj->nij", jacobian, jacobian)
        for i in range(width):
            for j in range(i, width):
                term = (residual * self.derivative(t, (i, j), memo)).sum(1)
                hessian[:, i, j] += term
                if i != j:
                    hessian[:, j, i] += term
        return residual.square().sum(1), gradient, hessian


def _line_search(
    poly: _Polynomial, t: torch.Tensor, direction: torch.Tensor, y: torch.Tensor, error: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Backtrack from ``t`` along ``direction``; return the best rows and their squared errors.

    ``error`` holds the squared errors at ``t``, as returned by :meth:`_Polynomial.geometry`. Each row stops at
    its first improving step, or once the steps no longer move it, and only the rows still searching are
    evaluated; every row is computed independently of the others.
    """
    best = t.clone()
    error = error.clone()
    rows = torch.arange(len(t))
    step = 1.0
    for _ in range(25):
        start = t[rows]
        candidate = _project_factors(start + step * direction[rows], poly.dimensions)
        candidate_error = (poly.derivative(candidate) - y[rows]).square().sum(1)
        improved = torch.isfinite(candidate_error) & (candidate_error < error[rows])
        best[rows[improved]], error[rows[improved]] = candidate[improved], candidate_error[improved]
        rows = rows[~improved & ((candidate - start).abs().amax(1) > 1e-15)]
        if not len(rows):
            break
        step *= 0.5
    return best, error


def _parameters(
    model: BezierModel, y: torch.Tensor, t: torch.Tensor, max_iter: int, tolerance: float
) -> tuple[torch.Tensor, bool]:
    poly = _Polynomial(model)
    # Eliminate the final barycentric coordinate of each factor, enforcing a unit sum per factor.
    tangent = torch.block_diag(*(torch.cat((torch.eye(a), -torch.ones(1, a))).to(torch.float64) for a in poly.dimensions))
    for _ in range(max_iter):
        error, gradient, hessian = poly.geometry(t, y)
        if not torch.isfinite(gradient).all() or not torch.isfinite(hessian).all():
            raise ArithmeticError("Non-finite parameter derivatives.")
        if (_project_factors(t - gradient, poly.dimensions) - t).abs().max().item() <= tolerance:
            return t, True
        reduced = tangent.T @ hessian @ tangent
        rhs = gradient @ tangent
        delta = -(torch.linalg.pinv(reduced, hermitian=True) @ rhs[:, :, None]).squeeze(2) @ tangent.T
        newton, newton_error = _line_search(poly, t, delta, y, error)
        # Indefinite/singular Hessians and active boundaries need a descent fallback.
        scale = hessian.abs().sum(2).amax(1).clamp_min(1e-12)
        descent, descent_error = _line_search(poly, t, -gradient / scale[:, None], y, error)
        use_newton = newton_error < descent_error
        t = torch.where(use_newton[:, None], newton, descent)
    _, gradient, _ = poly.geometry(t, y)
    return t, bool((_project_factors(t - gradient, poly.dimensions) - t).abs().max() <= tolerance)


def _settings(max_iter: int, parameter_max_iter: int, tolerance: float, parameter_tolerance: float) -> None:
    _integer(max_iter, "max_iter", 1)
    _integer(parameter_max_iter, "parameter_max_iter", 1)
    for name, value in (("tolerance", tolerance), ("parameter_tolerance", parameter_tolerance)):
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and nonnegative.")


def _parameter_stationary(model: BezierModel, y: torch.Tensor, t: torch.Tensor, tolerance: float) -> bool:
    if not t.shape[1]:
        return True
    poly = _Polynomial(model)
    memo: dict[Any, torch.Tensor] = {}
    residual = poly.derivative(t, (), memo) - y
    gradient = torch.stack([(residual * poly.derivative(t, (i,), memo)).sum(1) for i in range(t.shape[1])], 1)
    projected = _project_factors(t - gradient, poly.dimensions)
    return bool(torch.isfinite(gradient).all() and (projected - t).abs().max() <= tolerance)


def _apply_fixed(model: BezierModel, y: torch.Tensor, fixed: FixedControls | None) -> None:
    if fixed is None:
        return
    if not isinstance(fixed, FixedControls):
        raise TypeError("fixed must be FixedControls.")
    # Reuse the supervised problem's shape and index validation.
    from torch_bsf._problem import LeastSquaresProblem
    from torch_bsf.core import QuadraticPenalty

    space = model.space
    coordinates = _barycenters(len(y), space.cells[0].dimensions)
    problem = LeastSquaresProblem(space, Samples(coordinates, y), QuadraticPenalty(), fixed)
    with torch.no_grad():
        model.coefficients[~problem.free] = problem.fixed[~problem.free]


def fit_point_cloud(
    space: BezierSpace,
    values: Any,
    *,
    initial: BezierModel | None = None,
    fixed: FixedControls | None = None,
    max_iter: int = 100,
    parameter_max_iter: int = 100,
    tolerance: float = 1e-5,
    parameter_tolerance: float = 1e-5,
) -> PointCloudFitResult:
    """Fit values without supplied domain coordinates (paper Algorithm 2).

    Minimize the mean squared Euclidean distance by alternating parameter and
    control updates. Parameters use analytic first/second derivatives with
    projected Newton steps, backtracking and a gradient fallback. Controls use
    CPU float64 SVD least squares, never normal equations. ``fixed`` specifies
    exact controls throughout, including before the first parameter update.

    Automatic initialization uses the observed minimum of each output as a
    vertex and the affine grid between those vertices, as in the paper. It
    assumes minimization objectives and one output per vertex. Supply an
    ``initial`` model for arbitrary embeddings or a different orientation.
    No input model or observation is modified. Exhausting either iteration
    budget does not certify convergence.

    A simploid, a product of simplices, is fitted the same way: each row's
    coordinates stay on every factor's simplex, and Newton steps keep each
    factor's coordinate sum. Automatic initialization needs a single simplex,
    so supply ``initial`` for a simploid. Assembled spaces are not supported.

    ``tolerance`` bounds absolute change in root mean squared distance;
    ``parameter_tolerance`` bounds the projected gradient residual. The
    stopping rule uses the absolute change, correcting the signed-change
    expression printed in the paper. The objective uses the original units;
    scale observations explicitly when outputs have incompatible units.

    Parameters
    ----------
    space : BezierSpace
        Single simplex or simploid specifying the dimensions and polynomial degrees.
    values : array-like
        Finite observations of shape ``(n_samples, n_outputs)`` in the original output units.
    initial : BezierModel, optional
        Initial model with compatible space and output dimension; otherwise infer minimization
        vertices, which requires a single simplex.
    fixed : FixedControls, optional
        Coefficient rows kept exact throughout fitting, including initialization.
    max_iter : int, optional
        Positive budget of alternating parameter and control updates.
    parameter_max_iter : int, optional
        Positive iteration budget for each parameter-coordinate solve.
    tolerance : float, optional
        Finite nonnegative tolerance on the absolute change in root mean squared distance.
    parameter_tolerance : float, optional
        Finite nonnegative tolerance on the projected parameter-gradient residual.

    Returns
    -------
    PointCloudFitResult
        Model, inferred barycentric coordinates, objective history and convergence evidence.

    Raises
    ------
    TypeError
        If ``space`` is not a :class:`~torch_bsf.BezierSpace` or ``fixed`` is not
        :class:`~torch_bsf.FixedControls`.
    ValueError
        If ``space`` has several cells or a positive-dimensional factor of degree
        zero, ``values`` is not a finite two-dimensional array of the required
        shape, a setting is invalid, ``initial`` is incompatible, or automatic
        initialization is impossible. Non-numeric ``values`` raise the error of
        :func:`torch.as_tensor`.

    Examples
    --------
    Recover a bilinear map of a square, a product of two segments, from values
    alone.

    >>> import torch
    >>> from torch_bsf import BezierModel, BezierSpace, fit_point_cloud
    >>> from torch_bsf.sampling import grid
    >>> space = BezierSpace.simploid((1, 1), degree=1)
    >>> truth = BezierModel(space, torch.tensor([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]))
    >>> values = truth(grid(space, 4)).detach()
    >>> result = fit_point_cloud(space, values, initial=truth).require_success()
    >>> result.objective_history[-1] < 1e-12
    True
    """
    cell = _cell(space)
    _settings(max_iter, parameter_max_iter, tolerance, parameter_tolerance)
    y = _values(values)
    model = _initial(space, y, initial)
    _apply_fixed(model, y, fixed)
    t = _barycenters(len(y), cell.dimensions)
    control_result = None
    initial_residual = model(t).detach() - y
    history = [float(initial_residual.square().sum(1).mean())]
    if not math.isfinite(history[0]):
        message = "Initial point-cloud objective overflowed."
        warnings.warn(message, ConvergenceWarning, stacklevel=2)
        return PointCloudFitResult(model, t, tuple(history), False, "numerical_failure", message, 0, False, None)
    if not cell.dimensions and (initial_residual == 0).all():
        return PointCloudFitResult(model, t, tuple(history), True, "converged", "Exact initial fit.", 0, True, None)
    success, status, message, parameter_converged = False, "iteration_limit", "Alternating iteration limit reached.", False
    for _ in range(max_iter):
        try:
            if cell.dimensions:
                # Solve the inner problem more tightly than the final-model check:
                # the subsequent control update changes the parameter gradient.
                t, parameter_converged = _parameters(model, y, t, parameter_max_iter, parameter_tolerance * 0.1)
            else:
                parameter_converged = True
            solved = fit(space, Samples(t, y), fixed=fixed)
        except (torch.linalg.LinAlgError, ArithmeticError) as error:
            status, message = "numerical_failure", str(error)
            break
        control_result = solved
        if not solved.success:
            status, message = "control_failure", solved.message
            break
        objective = float((solved.model(t).detach() - y).square().sum(1).mean())
        if not math.isfinite(objective):
            status, message = "numerical_failure", "Point-cloud objective overflowed."
            break
        model = solved.model
        history.append(objective)
        parameter_converged = _parameter_stationary(model, y, t, parameter_tolerance)
        change = abs(math.sqrt(history[-2]) - math.sqrt(objective))
        if change <= tolerance and parameter_converged:
            success, status, message = True, "converged", "Alternating distance and parameter tolerances satisfied."
            break
    result = PointCloudFitResult(
        model, t, tuple(history), success, status, message, len(history) - 1, parameter_converged, control_result
    )
    if not success:
        warnings.warn(message, ConvergenceWarning, stacklevel=2)
    return result


def _interior_risk_points(space: BezierSpace, points: Points) -> Points:
    space.validate(points)
    if not len(points) or (points.parameters <= 0).any():
        raise ValueError("risk requires nonempty sets of strictly interior parameter points.")
    return Points(points.parameters.detach(), points.cell_ids).to()


def _risk_free_controls(coefficients: torch.Tensor, fixed: FixedControls | None) -> torch.Tensor:
    free = torch.ones(len(coefficients), dtype=torch.bool)
    if fixed is not None:
        for row, value in fixed.values.items():
            if row >= len(coefficients) or not torch.equal(coefficients[row], value):
                raise ValueError("fixed controls must match the reference model.")
            free[row] = False
    return free


def _normal_frames(poly: _Polynomial, points: Points) -> torch.Tensor:
    """Return orthonormal normal directions as rows, including at a vertex."""
    t = points.parameters
    if not poly.dimensions:
        return torch.eye(poly.coefficients.shape[1], dtype=t.dtype).expand(len(t), -1, -1)
    memo: dict[Any, torch.Tensor] = {}
    tangents = [
        poly.derivative(t, (i,), memo) - poly.derivative(t, (block.start,), memo)
        for block in _blocks(poly.dimensions)
        for i in range(block.start + 1, block.stop)
    ]
    jacobian = torch.stack(tangents, dim=2)
    left, singular, _ = torch.linalg.svd(jacobian, full_matrices=True)
    dimension = len(tangents)
    cutoff = torch.finfo(t.dtype).eps * max(jacobian.shape[1:]) * singular[:, 0]
    if singular.shape[1] != dimension or (singular[:, -1] <= cutoff).any():
        raise ValueError("the reference model must be immersive at every design and evaluation point.")
    normal: torch.Tensor = left[:, :, dimension:].transpose(1, 2)
    return normal


def _normal_design(normal: torch.Tensor, basis: torch.Tensor) -> torch.Tensor:
    return torch.einsum("np,nqr->nqpr", basis, normal).flatten(0, 1).flatten(1)


def _centered_control_span(coefficients: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Express centered control values in a subspace containing their differences."""
    centered = coefficients - coefficients[:1]
    span, _ = torch.linalg.qr(centered[1:].T, mode="reduced")
    projected: torch.Tensor = centered @ span
    return projected, span


def _linearized_prediction_risk(design: torch.Tensor, evaluation: torch.Tensor) -> float:
    _, singular, vh = torch.linalg.svd(design, full_matrices=False)
    relative_cutoff = torch.finfo(design.dtype).eps * max(design.shape)
    kept = singular > relative_cutoff * singular[0]
    directions = vh[kept]
    evaluated = evaluation @ directions.T
    # A reparameterization can leave both training and evaluation images unchanged.
    residual = evaluation - evaluated @ directions
    if torch.linalg.vector_norm(residual) > 32 * relative_cutoff * torch.linalg.vector_norm(evaluation):
        raise ValueError("the design does not identify normal displacement at the evaluation points.")
    risk = (evaluated / singular[kept]).square().sum().item()
    if not math.isfinite(risk):
        raise ValueError("point-cloud risk is not finite in float64.")
    return float(risk)


def point_cloud_small_noise_risk(
    model: BezierModel, points: Points, *, evaluation: Points | None = None, fixed: FixedControls | None = None
) -> float:
    """Compute the linearized local shape risk of a finite point-cloud design.

    This is the coefficient of per-output noise variance for the mean squared
    normal displacement of a locally fitted image. It profiles out the
    unknown training coordinates. The reference image is assumed to be
    correctly specified, with regular local fits and independent isotropic
    observation errors. The computation uses dense CPU float64 linear algebra
    in a subspace containing the affine directions of the controls, and a
    scalar design for its orthogonal complement.

    Parameters
    ----------
    model
        Reference Bézier simplex or simploid, for example a fitted model.
    points
        Reference coordinates of the observations, all strictly interior.
        Fitted coordinates may be used for a plug-in estimate.
    evaluation
        Strictly interior points defining an equally weighted evaluation
        measure. Defaults to the reference observation coordinates.
    fixed
        Controls held at their exact reference values during fitting.

    Returns
    -------
    float
        Linearized mean squared normal displacement per unit of per-output
        noise variance.

    Raises
    ------
    ValueError
        If coordinates are empty or on the boundary, fixed values do not
        match, the reference is nonimmersive at a supplied point, or normal
        displacement is unidentified at the evaluation points.
    """
    cell = _cell(model.space)
    points = _interior_risk_points(model.space, points)
    evaluation = points if evaluation is None else _interior_risk_points(model.space, evaluation)
    coefficients = model.coefficients.detach().cpu().double()
    free = _risk_free_controls(coefficients, fixed)
    if not free.any():
        return 0.0
    design = model.space.basis(points).to_dense()[:, free]
    target = model.space.basis(evaluation).to_dense()[:, free]
    output = model.n_outputs
    if not cell.dimensions:
        return output * _linearized_prediction_risk(design, target) / len(evaluation)
    reduced_coefficients, _ = _centered_control_span(coefficients)
    reduced = _Polynomial(BezierModel(model.space, reduced_coefficients))
    observed = _normal_design(_normal_frames(reduced, points), design)
    predicted = _normal_design(_normal_frames(reduced, evaluation), target)
    codimension = output - reduced_coefficients.shape[1]
    exterior = codimension * _linearized_prediction_risk(design, target) if codimension else 0.0
    interior = _linearized_prediction_risk(observed, predicted) if len(observed) else 0.0
    return (interior + exterior) / len(evaluation)


def _nondominated(y: torch.Tensor, face: tuple[int, ...]) -> torch.Tensor:
    selected = y[:, face].T.contiguous()  # (m, n): one row per objective
    n = selected.shape[1]
    keep = torch.empty(n, dtype=torch.bool)
    # Compare a block of points with all points at once, one objective at a time; the block size bounds the
    # auxiliary (block, n) masks to about 2**22 entries rather than an N x N x M dominance tensor.
    step = max(1, 2**22 // max(1, n))
    for start in range(0, n, step):
        point = selected[:, start : start + step, None]
        weak = torch.ones((point.shape[1], n), dtype=torch.bool)
        strict = torch.zeros((point.shape[1], n), dtype=torch.bool)
        for objective, value in zip(selected, point, strict=True):
            weak &= objective <= value
            strict |= objective < value
        keep[start : start + step] = ~(weak & strict).any(1)
    return y[keep]


def _lift(
    index: tuple[tuple[int, ...], ...], parts: list[list[int]], dimensions: Sequence[int], degree: Sequence[int]
) -> tuple[tuple[int, ...], ...]:
    """The global multi-index of a control of a face, given its multi-index on the face's local space.

    ``parts`` holds the face's vertex positions within each factor. ``index`` has one entry per factor with more
    than one vertex; a factor at one vertex puts its whole degree on that vertex.
    """
    local = iter(index)
    lifted = []
    for part, dimension, d in zip(parts, dimensions, degree, strict=True):
        factor = [0] * (dimension + 1)
        for v, power in zip(part, next(local) if len(part) > 1 else (d,), strict=True):
            factor[v] = power
        lifted.append(tuple(factor))
    return tuple(lifted)


def _point_cloud_face_controls(
    cell: Cell, required: Sequence[tuple[int, ...]]
) -> Iterator[tuple[tuple[int, ...], BezierSpace, list[int], list[int]]]:
    """Yield local spaces, global control rows and their proper local indices."""
    positions = _positions(cell.dimensions, cell.degree)
    control_faces = _control_faces(cell.dimensions, cell.degree)
    blocks = _blocks(cell.dimensions)
    for face in required:
        # Factors fixed at one vertex are absent from the local space.
        parts = [[i - block.start for i in face if i in block] for block in blocks]
        wide = [j for j, part in enumerate(parts) if len(part) > 1]
        local_space = BezierSpace.simploid([len(parts[j]) - 1 for j in wide], degree=[cell.degree[j] for j in wide])
        rows = [
            positions[_lift(index, parts, cell.dimensions, cell.degree)]
            for index in _indices(local_space.cells[0].dimensions, local_space.cells[0].degree)
        ]
        proper = [k for k, row in enumerate(rows) if not wide or control_faces[row] == face]
        yield face, local_space, rows, proper


@dataclass(frozen=True)
class _FaceNoiseTransfer:
    proper: torch.Tensor
    boundary: torch.Tensor
    innovation: torch.Tensor
    transfer: torch.Tensor
    noise_loading: torch.Tensor | None
    groups: torch.Tensor | None


def _face_noise_transfer(
    design: torch.Tensor,
    rows: list[int],
    proper: list[int],
    width: int,
    face: tuple[int, ...],
    projected_noise: torch.Tensor | None = None,
    groups: torch.Tensor | None = None,
) -> _FaceNoiseTransfer:
    columns = (torch.tensor(rows)[:, None] * width + torch.arange(width)).flatten()
    free = torch.zeros(len(rows), dtype=torch.bool)
    free[proper] = True
    free = free.repeat_interleave(width)
    local = design[:, free]
    u, singular, vh = torch.linalg.svd(local, full_matrices=False)
    relative_cutoff = torch.finfo(design.dtype).eps * max(local.shape)
    if len(singular) != local.shape[1] or singular[-1] <= relative_cutoff * singular[0]:
        raise ValueError(f"rank-deficient normal design at point-cloud skeleton face {face}.")
    # Keep one loading per observation in a common noise coordinate system.
    noise_loading = u.unsqueeze(2) if groups is not None else None
    if projected_noise is not None:
        noise_loading = u.reshape(*projected_noise.shape[:2], -1).transpose(1, 2) @ projected_noise
    return _FaceNoiseTransfer(columns[free], columns[~free], vh.T / singular, u.T @ design[:, ~free], noise_loading, groups)


def _skeleton_noise_energy(stages: list[_FaceNoiseTransfer], sensitivity: torch.Tensor, group_count: int) -> torch.Tensor:
    """Push evaluation sensitivities back through the face solves."""
    energy = sensitivity.new_zeros(())
    grouped = None
    for stage in reversed(stages):
        response = sensitivity[:, stage.proper] @ stage.innovation
        noise_response = response if stage.noise_loading is None else response @ stage.noise_loading
        if stage.groups is None:
            energy += noise_response.square().sum()
        else:
            if grouped is None:
                grouped = noise_response.new_zeros((group_count, *noise_response.shape[1:]))
            grouped.index_add_(0, stage.groups, noise_response)
        sensitivity[:, stage.boundary] -= response @ stage.transfer
    if grouped is not None:
        energy += grouped.square().sum()
    return energy


def _split_noise_factor(span: torch.Tensor, noise_factor: torch.Tensor | None) -> tuple[torch.Tensor | None, float]:
    outputs, width = span.shape
    if noise_factor is None:
        return None, float(outputs - width)
    if (
        noise_factor.layout != torch.strided
        or noise_factor.ndim != 2
        or noise_factor.shape[0] != outputs
        or noise_factor.shape[1] == 0
        or noise_factor.is_complex()
    ):
        raise ValueError("noise_factor must be a finite real dense matrix of shape (n_outputs, k), with k > 0.")
    factor = noise_factor.detach().cpu().double()
    if not torch.isfinite(factor).all():
        raise ValueError("noise_factor must contain finite values.")
    reduced_noise = span.T @ factor
    exterior_noise = (factor - span @ reduced_noise).square().sum().item() if width < outputs else 0.0
    return reduced_noise, float(exterior_noise)


def _observation_group_indices(
    face_points: Mapping[tuple[int, ...], Points],
    observation_groups: Mapping[tuple[int, ...], Sequence[int]] | None,
) -> tuple[dict[tuple[int, ...], torch.Tensor], int]:
    if observation_groups is None:
        return {}, 0
    if set(observation_groups) != set(face_points):
        raise ValueError("observation_groups must use the same face keys as face_points.")
    indices: dict[tuple[int, ...], torch.Tensor] = {}
    group_ids: dict[int, int] = {}
    for face, groups in observation_groups.items():
        if len(groups) != len(face_points[face]) or any(isinstance(g, bool) or not isinstance(g, Integral) for g in groups):
            raise ValueError("observation_groups must supply one integer group ID per observation on each face.")
        indices[face] = torch.tensor([group_ids.setdefault(int(g), len(group_ids)) for g in groups], dtype=torch.long)
    return indices, len(group_ids)


def _complement_noise_energy(stages: list[_FaceNoiseTransfer], target: torch.Tensor, group_count: int) -> torch.Tensor:
    if not group_count:
        return _skeleton_noise_energy(stages, target, 0)
    # Bound the shared-response storage by the number of groups, independently of evaluation size.
    return torch.stack([_skeleton_noise_energy(stages, row, group_count) for row in target.split(1)]).sum()


def skeleton_point_cloud_small_noise_risk(
    model: BezierModel,
    face_points: Mapping[tuple[int, ...], Points],
    *,
    evaluation: Points,
    noise_factor: torch.Tensor | None = None,
    observation_groups: Mapping[tuple[int, ...], Sequence[int]] | None = None,
) -> float:
    """Compute the local shape risk of inductive point-cloud skeleton fitting.

    Face membership is fixed. Observation errors are independent by default
    and may be shared through fixed group IDs. The noise on estimated
    boundary controls is propagated through higher-face fits. The result is the coefficient of
    squared noise scale in the mean squared normal displacement under
    regular small-noise fits.

    Parameters
    ----------
    model
        Reference Bézier simplex or simploid.
    face_points
        Reference coordinates by the face keys of a
        :class:`~SkeletonFitResult`. Coordinates are strictly interior in
        each face's local space, and vertices have zero coordinate columns.
    evaluation
        Strictly interior coordinates defining an equally weighted evaluation
        measure on the full domain.
    noise_factor
        Optional dense real matrix of shape ``(n_outputs, k)``, with
        positive ``k``. For factor ``H``, each observation has covariance
        ``H @ H.T`` times the squared noise scale. By default the covariance
        per unit of squared noise scale is the identity. The fit uses
        Euclidean least squares in both cases.
    observation_groups
        Optional integer IDs by face and row, with the same keys as
        ``face_points``. Rows with the same ID share the same error vector,
        including across faces. Errors of distinct groups are independent.

    Returns
    -------
    float
        Linearized mean squared normal displacement per unit of squared
        noise scale.

    Raises
    ------
    ValueError
        If faces, coordinate sets, the noise factor or group IDs are invalid, the reference is
        nonimmersive, a face has a rank-deficient proper-control design,
        or the risk overflows in float64.
    """
    cell = _cell(model.space)
    evaluation = _interior_risk_points(model.space, evaluation)
    required = _faces_with_interior_controls(cell.dimensions, cell.degree) if cell.dimensions else [(0,)]
    if set(face_points) != set(required):
        raise ValueError(f"face_points must contain exactly these sorted vertex tuples: {required}.")
    group_indices, group_count = _observation_group_indices(face_points, observation_groups)
    reduced, span = _centered_control_span(model.coefficients.detach().cpu().double())
    width = reduced.shape[1]
    exterior = model.n_outputs - width
    reduced_noise, exterior_noise = _split_noise_factor(span, noise_factor)
    scalar_stages, coupled_stages = [], []
    for face, space, rows, proper in _point_cloud_face_controls(cell, required):
        points = _interior_risk_points(space, face_points[face])
        basis = space.basis(points).to_dense()
        groups = group_indices.get(face)
        if exterior:
            scalar_stages.append(_face_noise_transfer(basis, rows, proper, 1, face, groups=groups))
        if width:
            poly = _Polynomial(BezierModel(space, reduced[rows]))
            frames = _normal_frames(poly, points)
            observed = _normal_design(frames, basis)
            projected_noise = frames if groups is not None else None
            if reduced_noise is not None:
                projected_noise = frames @ reduced_noise
            coupled_stages.append(_face_noise_transfer(observed, rows, proper, width, face, projected_noise, groups))
    target = model.space.basis(evaluation).to_dense()
    energy = target.new_zeros(())
    if width:
        poly = _Polynomial(BezierModel(model.space, reduced))
        # Only one evaluation row's coupled sensitivities are materialized at a time.
        for normal, basis in zip(_normal_frames(poly, evaluation), target, strict=True):
            sensitivity = (normal[:, None, :] * basis[None, :, None]).flatten(1)
            energy += _skeleton_noise_energy(coupled_stages, sensitivity, group_count)
    if exterior:
        energy += exterior_noise * _complement_noise_energy(scalar_stages, target, group_count)
    if not torch.isfinite(energy):
        raise ValueError("point-cloud skeleton risk is not finite in float64.")
    return energy.item() / len(evaluation)


def fit_skeleton(
    space: BezierSpace,
    values: Any,
    *,
    face_values: Mapping[tuple[int, ...], Any] | None = None,
    initial: BezierModel | None = None,
    max_iter: int = 100,
    parameter_max_iter: int = 100,
    tolerance: float = 1e-5,
    parameter_tolerance: float = 1e-5,
) -> SkeletonFitResult:
    """Fit faces inductively while fixing their boundaries (paper Algorithm 3).

    On a simplex, faces are sorted tuples of zero-based vertex IDs, and only
    support sizes up to ``min(degree, number_of_vertices)`` are needed. By
    default each face's samples are the nondominated points for its objective
    subset (all outputs are minimization objectives). This requires a single
    simplex and one output per vertex.
    ``face_values`` instead supplies every required face's value-only samples,
    allowing arbitrary embeddings with ``initial``. Full original output
    vectors must be retained on every face. No face memberships or coordinates
    are inferred from an arbitrary embedding.

    Vertex controls are sample means. Higher faces use ``fit_point_cloud``
    with all lower-face controls fixed exactly. Inspect ``faces`` for local
    stopping evidence; failure on a boundary stops assembly and returns the
    finite partial model with ``success=False``.

    A face of a simploid, a product of simplices, is a product of one face per
    factor, keyed by the sorted global coordinate indices of its vertices; the
    faces with at most ``degree`` vertices in every factor are needed. Each face
    is fitted on the product of its factors' faces. A simploid requires both
    ``face_values`` and ``initial``.

    Parameters
    ----------
    space : BezierSpace
        Single simplex or simploid specifying the dimensions and polynomial degrees.
    values : array-like
        Finite observations of shape ``(n_samples, n_outputs)`` in the original output units.
    face_values : mapping, optional
        Samples for every required sorted vertex tuple, retaining all output columns; otherwise extract nondominated faces.
    initial : BezierModel, optional
        Compatible initial model, required for embeddings that cannot use automatic minimization vertices.
    max_iter : int, optional
        Positive budget of alternating parameter and control updates.
    parameter_max_iter : int, optional
        Positive iteration budget for each parameter-coordinate solve.
    tolerance : float, optional
        Finite nonnegative tolerance on the absolute change in root mean squared distance.
    parameter_tolerance : float, optional
        Finite nonnegative tolerance on the projected parameter-gradient residual.

    Returns
    -------
    SkeletonFitResult
        Assembled model, per-face results and an explicit success or partial-failure state.

    Raises
    ------
    TypeError
        If ``space`` is not a :class:`~torch_bsf.BezierSpace`.
    ValueError
        If ``space`` has several cells or a positive-dimensional factor of degree
        zero, ``values`` or a ``face_values`` entry is not a finite
        two-dimensional array of the required shape, the ``face_values`` keys
        are not the required faces, a setting is invalid, ``initial`` is
        incompatible, or automatic initialization or face extraction is
        impossible. Non-numeric arrays raise the error of :func:`torch.as_tensor`.

    Examples
    --------
    Fit a bilinear square from values at its four corners.

    >>> import torch
    >>> from torch_bsf import BezierModel, BezierSpace, fit_skeleton
    >>> space = BezierSpace.simploid((1, 1), degree=1)
    >>> truth = BezierModel(space, torch.tensor([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]))
    >>> corners = {(0, 2): [[0.0, 0.0]], (0, 3): [[1.0, 0.0]], (1, 2): [[0.0, 1.0]], (1, 3): [[1.0, 1.0]]}
    >>> values = torch.tensor([v[0] for v in corners.values()])
    >>> result = fit_skeleton(space, values, face_values=corners, initial=truth).require_success()
    >>> sorted(result.faces), torch.equal(result.model.coefficients, truth.coefficients.double())
    ([(0, 2), (0, 3), (1, 2), (1, 3)], True)
    """
    cell = _cell(space)
    _settings(max_iter, parameter_max_iter, tolerance, parameter_tolerance)
    y = _values(values)
    model = _initial(space, y, initial)
    required = _faces_with_interior_controls(cell.dimensions, cell.degree) if cell.dimensions else [(0,)]
    automatic = len(cell.dimensions) == 1 and y.shape[1] == cell.width
    if face_values is None and cell.dimensions and not automatic:
        raise ValueError("automatic face extraction requires a single simplex and one output per vertex; supply face_values.")
    if face_values is not None and set(face_values) != set(required):
        raise ValueError(f"face_values must contain exactly these sorted vertex tuples: {required}.")
    data = {
        face: _values(face_values[face]) if face_values is not None else _nondominated(y, face) if cell.dimensions else y
        for face in required
    }
    if any(v.shape[1] != y.shape[1] for v in data.values()):
        raise ValueError("every face must retain the full observed output dimension.")
    faces: dict[tuple[int, ...], PointCloudFitResult] = {}
    for face, local_space, rows, proper in _point_cloud_face_controls(cell, required):
        free = set(proper)
        boundary = {k: model.coefficients[row].detach() for k, row in enumerate(rows) if k not in free}
        result = fit_point_cloud(
            local_space,
            data[face],
            initial=BezierModel(local_space, model.coefficients[rows]),
            fixed=FixedControls(boundary),
            max_iter=max_iter,
            parameter_max_iter=parameter_max_iter,
            tolerance=tolerance,
            parameter_tolerance=parameter_tolerance,
        )
        faces[face] = result
        with torch.no_grad():
            model.coefficients[rows] = result.model.coefficients
        if not result.success:
            return SkeletonFitResult(model, faces, False, result.status, f"Face {face}: {result.message}")
    return SkeletonFitResult(model, faces, True, "converged", "Every required face converged.")
