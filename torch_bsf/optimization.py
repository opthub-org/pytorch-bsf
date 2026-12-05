"""Objective minimization, separate from supervised least-squares regression."""

import functools
import math
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Literal

import torch

from torch_bsf._costed_counts import minimum_cost_counts
from torch_bsf._kernels.fitting import _laplacian
from torch_bsf._kernels.sgd import _simploid_gram
from torch_bsf._numeric import _finite_mean
from torch_bsf._validation import _choice
from torch_bsf.core import BezierModel, BezierSpace, FixedControls, Points, QuadraticPenalty, _integer, _point_groups
from torch_bsf.geometry import Simploid
from torch_bsf.results import ConvergenceWarning
from torch_bsf.sampling import _generator, _minimum_risk_counts, _probabilities, sample

Loss = Callable[[torch.Tensor, Points], torch.Tensor]


@dataclass(frozen=True)
class PreconditionedSGD:
    """Domain-metric SGD with a fixed sample set and uniform random minibatches."""

    max_iter: int = 100
    step_size: float = 0.05
    batch_size: int | None = None
    preconditioner: Literal["gram", "none"] = "gram"
    step_decay: Literal["constant", "sqrt"] = "constant"
    gradient_tolerance: float | None = None

    def __post_init__(self) -> None:
        _integer(self.max_iter, "max_iter", 1)
        if self.batch_size is not None:
            _integer(self.batch_size, "batch_size", 1)
        if not math.isfinite(self.step_size) or self.step_size <= 0:
            raise ValueError("step_size must be finite and positive.")
        _choice(self.preconditioner, "preconditioner", ("gram", "none"), message="unknown preconditioner or step_decay.")
        _choice(self.step_decay, "step_decay", ("constant", "sqrt"), message="unknown preconditioner or step_decay.")
        if self.gradient_tolerance is not None and (not math.isfinite(self.gradient_tolerance) or self.gradient_tolerance < 0):
            raise ValueError("gradient_tolerance must be finite and nonnegative.")


@dataclass(frozen=True)
class Iteration:
    """Pre-update minibatch loss and gradient norm at a zero-based iteration."""

    iteration: int
    loss: float
    gradient_norm: float


@dataclass(frozen=True)
class OptimizationResult:
    """An optimized copy, history and an honest stopping state.

    Budget exhaustion and a user callback are not convergence certificates.
    Only all-fixed or a checked full-sample gradient tolerance yield success.
    """

    model: BezierModel
    history: tuple[Iteration, ...]
    success: bool
    status: str
    message: str
    objective: float
    n_iterations: int
    seed: int | None

    def require_success(self) -> "OptimizationResult":
        """Raise if no convergence criterion was established.

        Returns
        -------
        OptimizationResult
            This result when its success flag is true.
        """
        if not self.success:
            raise RuntimeError(self.message)
        return self


def gram_matrix(space: BezierSpace, *, cell_weights: Mapping[int | Simploid, float] | None = None) -> torch.Tensor:
    """Compute the exact Bernstein Gram matrix for the sampling distribution.

    Parameters
    ----------
    space : BezierSpace
        Space whose globally shared Bernstein basis defines the matrix.
    cell_weights : mapping, optional
        Nonnegative cell weights, normalized to probabilities; defaults to equal maximal-cell weights.

    Returns
    -------
    torch.Tensor
        CPU float64 matrix of shape ``(space.n_controls, space.n_controls)``.
    """
    weights = _probabilities(space, cell_weights)
    gram = torch.zeros(space.n_controls, space.n_controls, dtype=torch.float64)
    covered = torch.zeros(space.n_controls, dtype=torch.bool)
    for cid in torch.nonzero(weights).flatten().tolist():
        cell = space.cells[cid]
        columns = torch.tensor(cell.controls)
        local = _simploid_gram(cell.dimensions, cell.degree) * weights[cid]
        gram.index_put_((columns[:, None].expand_as(local), columns[None, :].expand_as(local)), local, accumulate=True)
        covered[columns] = True
    if not covered.all():
        raise ValueError("sampling distribution does not cover every coefficient.")
    return gram


@dataclass(frozen=True)
class FixedSiteBudgetAllocation:
    """A continuous budget allocation at prescribed interpolation sites.

    Attributes
    ----------
    budget_fractions : torch.Tensor
        CPU float64 budget shares in the input site order.
    risk_coefficient : float
        Integrated prediction variance multiplied by total budget.
    """

    budget_fractions: torch.Tensor
    risk_coefficient: float


@dataclass(frozen=True)
class FixedSiteCountAllocation:
    """An integer allocation at prescribed interpolation sites.

    Attributes
    ----------
    counts : tuple of int
        Number of readings in the input site order.
    risk : float
        Integrated prediction variance at these counts.
    """

    counts: tuple[int, ...]
    risk: float


def _positive_site_values(values: float | Sequence[float] | torch.Tensor, size: int, name: str) -> torch.Tensor:
    if isinstance(values, torch.Tensor) and values.is_complex():
        raise ValueError(f"{name} must contain real values.")
    vector = torch.as_tensor(values, dtype=torch.float64, device="cpu").detach()
    if vector.ndim == 0:
        vector = vector.expand(size)
    if vector.shape != (size,) or not (torch.isfinite(vector) & (vector > 0)).all():
        raise ValueError(f"{name} must contain finite positive values, one per site or a scalar.")
    return vector


def _fixed_site_cardinal_norms(
    space: BezierSpace, sites: Points, evaluation_weights: Mapping[int | Simploid, float] | None
) -> torch.Tensor:
    if not isinstance(sites, Points):
        raise TypeError("sites must be Points.")
    size = space.n_controls
    if len(sites) != size:
        raise ValueError("the interpolation design must have one site per global control.")
    points = Points(sites.parameters.detach(), sites.cell_ids).to()
    basis = space.basis(points).to_dense()
    gram = gram_matrix(space, cell_weights=evaluation_weights)
    try:
        singular = torch.linalg.svdvals(basis)
        if singular[-1] <= torch.finfo(basis.dtype).eps * size * singular[0]:
            raise ValueError("the interpolation design is rank deficient in float64.")
        cardinals = torch.linalg.solve(basis, torch.eye(size, dtype=basis.dtype))
        norms: torch.Tensor = torch.linalg.vector_norm(torch.linalg.cholesky(gram).T @ cardinals, dim=0)
    except torch.linalg.LinAlgError as error:
        raise ValueError("a matrix factorization for the interpolation design failed in float64.") from error
    if not (torch.isfinite(norms) & (norms > 0)).all():
        raise ValueError("the cardinal norms cannot be represented in float64.")
    return norms


def optimal_fixed_site_budget(
    space: BezierSpace,
    sites: Points,
    *,
    observation_variances: float | Sequence[float] | torch.Tensor = 1.0,
    observation_costs: float | Sequence[float] | torch.Tensor = 1.0,
    evaluation_weights: Mapping[int | Simploid, float] | None = None,
) -> FixedSiteBudgetAllocation:
    r"""Minimize prediction variance at a prescribed interpolation design.

    Assume a correctly specified mean and independent readings. With exactly
    one site per global coefficient and an invertible evaluation matrix, the
    fitted mean interpolates the site averages. If :math:`E_j` is the integrated
    squared norm of the site's cardinal function, its optimal budget share
    is proportional to :math:`\sqrt{E_j v_j c_j}`, where :math:`v_j` and
    :math:`c_j` are the variance and cost of one reading.

    Parameters
    ----------
    space : BezierSpace
        Space whose global controls are fitted jointly.
    sites : Points
        Interpolation sites with one row per global control. Include a shared
        site once, using any incident chart for its coordinates.
    observation_variances : float, sequence of float or torch.Tensor, optional
        Positive variance per reading. A scalar applies to every site.
    observation_costs : float, sequence of float or torch.Tensor, optional
        Positive cost per reading. A scalar applies to every site.
    evaluation_weights : mapping, optional
        Relative evaluation mass per cell, with uniform evaluation within
        cells. The default gives equal mass to maximal cells.

    Returns
    -------
    FixedSiteBudgetAllocation
        Optimal continuous budget shares and the risk coefficient. With
        equal reading costs, budget fractions also give reading fractions.

    Raises
    ------
    TypeError
        If sites is not a Points instance.
    ValueError
        If the site matrix is not square and numerically full rank, the
        variance, cost or evaluation weights are invalid, or the allocation
        cannot be represented in float64.
    """
    size = space.n_controls
    variances = _positive_site_values(observation_variances, size, "observation_variances")
    costs = _positive_site_values(observation_costs, size, "observation_costs")
    norms = _fixed_site_cardinal_norms(space, sites, evaluation_weights)
    log_scales = norms.log() + (variances.log() + costs.log()) / 2
    log_total = torch.logsumexp(log_scales, dim=0)
    fractions = (log_scales - log_total).exp()
    coefficient = (2 * log_total).exp()
    if not (torch.isfinite(fractions) & (fractions > 0)).all() or not (0 < coefficient < torch.inf):
        raise ValueError("the budget allocation cannot be represented in float64.")
    return FixedSiteBudgetAllocation(fractions, coefficient.item())


def optimal_fixed_site_counts(
    space: BezierSpace,
    sites: Points,
    n: int,
    *,
    observation_variances: float | Sequence[float] | torch.Tensor = 1.0,
    evaluation_weights: Mapping[int | Simploid, float] | None = None,
) -> FixedSiteCountAllocation:
    r"""Allocate an exact number of independent readings at interpolation sites.

    For the full-rank square design of :func:`optimal_fixed_site_budget`,
    the integrated prediction variance is :math:`\sum_j E_j v_j/n_j`.
    Allocate at least one reading to every site and select subsequent
    counts by marginal gains, compared exactly for the computed cardinal
    norms and variances. Break ties in input order.

    Parameters
    ----------
    space : BezierSpace
        Space whose global controls are fitted jointly.
    sites : Points
        Interpolation sites with one row per global control.
    n : int
        Total number of readings, at least the number of sites.
    observation_variances : float, sequence of float or torch.Tensor, optional
        Positive variance per reading. A scalar applies to every site.
    evaluation_weights : mapping, optional
        Relative evaluation mass per cell, with uniform evaluation within
        cells. The default gives equal mass to maximal cells.

    Returns
    -------
    FixedSiteCountAllocation
        Optimal positive integer counts and their prediction variance.

    Raises
    ------
    TypeError
        If sites is not a Points instance.
    ValueError
        If the number of readings, the design or the evaluation weights
        are invalid, or the risk cannot be represented in float64.
    """
    size = space.n_controls
    _integer(n, "n", size)
    coefficients = _fixed_site_coefficients(space, sites, observation_variances, evaluation_weights)
    counts = _minimum_risk_counts(n, [1] * size, coefficients)
    return _fixed_site_count_result(coefficients, tuple(counts))


def optimal_fixed_site_cost_counts(
    space: BezierSpace,
    sites: Points,
    budget: int,
    *,
    observation_costs: Sequence[int],
    observation_variances: float | Sequence[float] | torch.Tensor = 1.0,
    minimum_counts: Sequence[int] | None = None,
    maximum_counts: Sequence[int | None] | None = None,
    evaluation_weights: Mapping[int | Simploid, float] | None = None,
) -> FixedSiteCountAllocation:
    r"""Allocate independent integer reading counts within a site-specific budget.

    Use one site per global coefficient, as in
    :func:`optimal_fixed_site_budget`. The objective is the integrated
    prediction variance :math:`\sum_i E_i v_i/n_i` for the computed
    cardinal norms and variances. The counts are positive integers
    satisfying :math:`\sum_i c_i n_i\le\text{budget}`.
    The search range depends on the integer prices after common-factor
    reduction. It can leave unused budget when another reading costs
    more than the remaining amount.

    Parameters
    ----------
    space : BezierSpace
        Space whose global controls are fitted jointly.
    sites : Points
        Interpolation sites with one row per global control.
    budget : int
        Maximum total cost, including previously counted readings.
    observation_costs : sequence of int
        Positive integer cost of one reading, in site order.
    observation_variances : float, sequence of float or torch.Tensor, optional
        Positive variance per reading. A scalar applies to every site.
    minimum_counts : sequence of int, optional
        Minimum final counts per site, with one reading per site by default.
        Use this for the counts of previously collected readings.
    maximum_counts : sequence of int or None, optional
        Maximum final counts per site. An entry of None leaves the site
        uncapped, and the default leaves every site uncapped.
    evaluation_weights : mapping, optional
        Relative evaluation mass per cell, with uniform evaluation within
        cells. The default gives equal mass to maximal cells.

    Returns
    -------
    FixedSiteCountAllocation
        Optimal positive integer counts and their prediction variance.

    Raises
    ------
    TypeError
        If sites is not a Points instance.
    ValueError
        If the prices, budget, design, variances or evaluation weights
        are invalid, or the risk cannot be represented in float64.
    """
    size = space.n_controls
    if len(observation_costs) != size:
        raise ValueError("observation_costs must have one entry per site.")
    costs = tuple(_integer(cost, "observation_costs", 1) for cost in observation_costs)
    if minimum_counts is not None and len(minimum_counts) != size:
        raise ValueError("minimum_counts must have one entry per site.")
    if maximum_counts is not None and len(maximum_counts) != size:
        raise ValueError("maximum_counts must have one entry per site.")
    minimum = [1] * size if minimum_counts is None else [_integer(count, "minimum_counts", 1) for count in minimum_counts]
    maximum = (
        (None,) * size
        if maximum_counts is None
        else tuple(
            None if high is None else _integer(high, "maximum_counts", low)
            for low, high in zip(minimum, maximum_counts, strict=True)
        )
    )
    _integer(budget, "budget", sum(cost * low for cost, low in zip(costs, minimum, strict=True)))
    coefficients = _fixed_site_coefficients(space, sites, observation_variances, evaluation_weights)
    if all(cost == costs[0] for cost in costs) and all(high is None for high in maximum):
        counts = tuple(_minimum_risk_counts(budget // costs[0], minimum, coefficients))
    else:
        counts = minimum_cost_counts(coefficients, costs, budget, minimum, maximum)
    return _fixed_site_count_result(coefficients, counts)


def _fixed_site_coefficients(
    space: BezierSpace,
    sites: Points,
    observation_variances: float | Sequence[float] | torch.Tensor,
    evaluation_weights: Mapping[int | Simploid, float] | None,
) -> list[Fraction]:
    size = space.n_controls
    variances = _positive_site_values(observation_variances, size, "observation_variances")
    norms = _fixed_site_cardinal_norms(space, sites, evaluation_weights)
    return [
        Fraction(norm) ** 2 * Fraction(variance) for norm, variance in zip(norms.tolist(), variances.tolist(), strict=True)
    ]


def _fixed_site_count_result(coefficients: list[Fraction], counts: tuple[int, ...]) -> FixedSiteCountAllocation:
    try:
        risk = float(sum(coefficient / count for coefficient, count in zip(coefficients, counts, strict=True)))
    except OverflowError as error:
        raise ValueError("the prediction risk cannot be represented in float64.") from error
    if not math.isfinite(risk) or risk <= 0:
        raise ValueError("the prediction risk cannot be represented in float64.")
    return FixedSiteCountAllocation(counts, risk)


def linear_scalarization(objective: Callable[[torch.Tensor], torch.Tensor]) -> Loss:
    """Turn differentiable objective values into a simplex-weighted loss.

    Parameters
    ----------
    objective : callable
        Differentiable map from predicted values to one objective per simplex coordinate.

    Returns
    -------
    callable
        Loss accepting predicted values and Points and returning one weighted objective per row.
    """

    def loss(values: torch.Tensor, points: Points) -> torch.Tensor:
        """Compute simplex-weighted objective sums.

        Parameters
        ----------
        values : torch.Tensor
            Predicted output rows passed to the objective function.
        points : Points
            Simplex weights matching the shape of the objective values.

        Returns
        -------
        torch.Tensor
            Weighted objective sum for each row.
        """
        outputs = objective(values)
        t = points.parameters
        if outputs.shape != t.shape or not torch.allclose(
            t.sum(1), torch.ones(len(t), device=t.device, dtype=t.dtype), atol=1e-6
        ):
            raise ValueError("linear scalarization requires simplex coordinates matching the objective dimension.")
        return (outputs * t).sum(1)

    return loss


def _optimization_device(tensor: torch.Tensor) -> torch.device:
    # MPS has no float64 kernels; autograd supports transfers to/from CPU.
    return torch.device("cpu") if tensor.device.type == "mps" else tensor.device


def _wide(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.to(device=_optimization_device(tensor)).to(dtype=torch.float64)


def _objective(
    model: BezierModel,
    loss: Loss,
    points: Points,
    penalty: QuadraticPenalty,
    *,
    groups: list[tuple[int, torch.Tensor]] | None = None,
    edges: torch.Tensor | None = None,
) -> torch.Tensor:
    # ``groups`` marks points already validated on the coefficient device and dtype: evaluate them
    # without copying or revalidating. ``edges`` is the adjacency, already on the penalty device.
    predicted = model(points) if groups is None else model._evaluate(points, groups)
    values = loss(predicted, points)
    if values.shape != (len(points),) or not torch.isfinite(values).all():
        raise ValueError("loss must return one finite value per sample.")
    # Keep Python-float penalty weights representable even with float32 controls.
    coefficients: torch.Tensor = model.coefficients
    if penalty.ridge or penalty.smoothness:
        coefficients = _wide(coefficients)
    objective = _finite_mean(values, 0)
    if penalty.ridge or penalty.smoothness:
        objective = _wide(objective)
    if penalty.ridge:
        objective = objective + ((coefficients * penalty.ridge) * coefficients).sum()
    if penalty.smoothness:
        if edges is None:
            edges = model.space.adjacency().to(coefficients.device)
        differences = coefficients[edges[:, 0]] - coefficients[edges[:, 1]]
        if torch.isfinite(differences).all():
            smoothness = ((differences * penalty.smoothness) * differences).sum()
        else:
            # Halve before subtracting: the true difference can exceed float64
            # while its weighted square remains representable.
            half = coefficients / 2
            differences = half[edges[:, 0]] - half[edges[:, 1]]
            # Fold the exact factor into the weight so backward never forms
            # an overflowing 4*difference before multiplying the tiny weight.
            smoothness = ((differences * (penalty.smoothness * 4)) * differences).sum()
        objective = objective + smoothness
    if not torch.isfinite(objective):
        raise ArithmeticError("loss and penalties produced a non-finite objective.")
    return objective


def _cpu_groups(cell_ids: torch.Tensor, device: torch.device) -> list[tuple[int, torch.Tensor]]:
    # Group CPU cell IDs (no device synchronization), then move the row indices once.
    return [(cid, rows.to(device)) for cid, rows in _point_groups(cell_ids)]


def _penalty_edges(model: BezierModel, penalty: QuadraticPenalty) -> torch.Tensor | None:
    # Smoothness penalties are evaluated on the widened coefficients, hence on the optimization device.
    return model.space.adjacency().to(_optimization_device(model.coefficients)) if penalty.smoothness else None


def _fix_controls(model: BezierModel, fixed: FixedControls | None) -> torch.Tensor:
    p = model.coefficients
    free = torch.ones(len(p), dtype=torch.bool, device=p.device)
    with torch.no_grad():
        for row, value in (fixed.values if fixed is not None else {}).items():
            if row >= len(p) or value.shape != (model.n_outputs,):
                raise ValueError("fixed coefficient does not match the model.")
            p[row] = value.to(p)
            free[row] = False
    return free


def _model_for_optimization(model: BezierModel) -> BezierModel:
    fitted = model.copy()
    if fitted.coefficients.dtype in (torch.float16, torch.bfloat16):
        fitted = fitted.to(dtype=torch.float32)
    return fitted


def _gradient(value: torch.Tensor, coefficients: torch.Tensor) -> torch.Tensor:
    (gradient,) = torch.autograd.grad(value, coefficients)
    if not torch.isfinite(gradient).all():
        raise ArithmeticError("loss produced a non-finite gradient.")
    return gradient


def _finite_metric(matrix: torch.Tensor) -> torch.Tensor:
    if not torch.isfinite(matrix).all():
        raise ArithmeticError("optimization metric matrix is not representable in float64.")
    return matrix


def _scaled_gradient(gradient: torch.Tensor, alpha: float) -> tuple[torch.Tensor, float]:
    wide = _wide(gradient)
    scaled = wide * alpha
    if torch.isfinite(scaled).all() and ((scaled != 0) | (wide == 0)).all():
        return scaled, 1.0
    return wide, alpha


def _updated_values(coefficients: torch.Tensor, alpha: float, direction: torch.Tensor) -> torch.Tensor:
    source, step = _wide(coefficients), _wide(direction)
    updated = source - alpha * step
    invalid = ~torch.isfinite(updated)
    if invalid.any() and torch.isfinite(step).all():
        # Rare overflow cancellation needs a fused product/subtraction. Exact
        # rationals also support Python versions without math.fma.
        selected = torch.nonzero(invalid.flatten()).flatten().cpu().tolist()
        source_cpu, step_cpu = source.detach().cpu().flatten(), step.detach().cpu().flatten()
        exact_alpha = Fraction.from_float(alpha)
        for index in selected:
            exact = Fraction.from_float(source_cpu[index].item()) - exact_alpha * Fraction.from_float(step_cpu[index].item())
            try:
                updated.flatten()[index] = float(exact)
            except OverflowError as error:
                raise ArithmeticError("optimization update produced non-finite coefficients.") from error
    return updated.to(dtype=coefficients.dtype).to(device=coefficients.device)


def _update(coefficients: torch.Tensor, free: torch.Tensor, alpha: float, direction: torch.Tensor) -> None:
    with torch.no_grad():
        updated = _updated_values(coefficients[free], alpha, direction)
        if not torch.isfinite(updated).all():
            raise ArithmeticError("optimization update produced non-finite coefficients.")
        coefficients[free] = updated


def _regularizer(
    topology: torch.Tensor | None, penalty: QuadraticPenalty, alpha: float, size: int, device: torch.device
) -> torch.Tensor:
    # Multiply step-scaled weights by an unweighted topology, whose integer
    # degrees cannot overflow. Topology/device transfer happens only once.
    matrix = (
        torch.zeros(size, size, dtype=torch.float64, device=device)
        if topology is None
        else topology * ((penalty.smoothness * alpha) * 2)
    )
    if penalty.ridge:
        matrix.diagonal().add_((penalty.ridge * alpha) * 2)
    return matrix


def _prepare_regularizer(
    model: BezierModel, penalty: QuadraticPenalty, free: torch.Tensor
) -> Callable[[float], torch.Tensor | None]:
    if not penalty.ridge and not penalty.smoothness:
        return lambda alpha: None
    selected = free.cpu()
    device = _optimization_device(model.coefficients)
    topology = None
    if penalty.smoothness:
        topology = _laplacian(model.space.adjacency(), len(free))[selected][:, selected].to(device=device)
    size = int(selected.sum().item())
    return lambda alpha: _regularizer(topology, penalty, alpha, size, device)


def _prepare_step(
    model: BezierModel,
    method: PreconditionedSGD,
    penalty: QuadraticPenalty,
    free: torch.Tensor,
    cell_weights: Mapping[int | Simploid, float] | None,
) -> Callable[[torch.Tensor, float], tuple[torch.Tensor, float]]:
    if method.preconditioner == "none" and not penalty.smoothness:
        if not penalty.ridge:
            return lambda gradient, alpha: (gradient, alpha)

        def diagonal_step(gradient: torch.Tensor, alpha: float) -> tuple[torch.Tensor, float]:
            denominator = 1 + (penalty.ridge * alpha) * 2
            if not math.isfinite(denominator):
                raise ArithmeticError("optimization metric matrix is not representable in float64.")
            rhs, update_alpha = _scaled_gradient(gradient, alpha)
            return rhs / denominator, update_alpha

        return diagonal_step
    metric = (
        gram_matrix(model.space, cell_weights=cell_weights)
        if method.preconditioner == "gram"
        else torch.eye(len(free), dtype=torch.float64)
    )
    selected = free.cpu()
    metric = metric[selected][:, selected].to(device=_optimization_device(model.coefficients))
    regularizer_for = _prepare_regularizer(model, penalty, free)
    regularized = bool(penalty.ridge or penalty.smoothness)
    factor: tuple[torch.Tensor, torch.Tensor] | None = None

    def step(gradient: torch.Tensor, alpha: float) -> tuple[torch.Tensor, float]:
        nonlocal factor
        if factor is None or (regularized and method.step_decay == "sqrt"):
            regularizer = regularizer_for(alpha)
            matrix = metric if regularizer is None else metric + regularizer
            factor = torch.linalg.lu_factor(_finite_metric(matrix))
        rhs, update_alpha = _scaled_gradient(gradient, alpha)
        result: torch.Tensor = torch.linalg.lu_solve(factor[0], factor[1], rhs)
        return result, update_alpha

    return step


def _minibatch(
    batch: Points, cell_ids: torch.Tensor, rows: torch.Tensor, device: torch.device
) -> tuple[Points, list[tuple[int, torch.Tensor]]]:
    """Rows ``rows`` (CPU indices) of a validated batch and their cell groups, without copying or revalidating twice."""
    # Indexing copies the rows, so the minibatch can wrap them directly (same rows as batch.take).
    selected = rows.to(device)
    return Points._trusted(batch.parameters[selected], batch.cell_ids[selected]), _cpu_groups(cell_ids[rows], device)


def minimize(
    model: BezierModel,
    loss: Loss,
    *,
    method: PreconditionedSGD = PreconditionedSGD(),
    points: Points | None = None,
    n_samples: int = 100,
    seed: int | None = None,
    cell_weights: Mapping[int | Simploid, float] | None = None,
    penalty: QuadraticPenalty = QuadraticPenalty(),
    fixed: FixedControls | None = None,
    callback: Callable[[Iteration, BezierModel], bool | None] | None = None,
) -> OptimizationResult:
    """Minimize a differentiable loss on a copied model with domain-aware SGD.

    Parameters
    ----------
    model
        Initial model; never mutated.
    loss
        ``loss(predicted_values, points)`` returning one loss per sample.
    method
        Typed preconditioned SGD settings, independent of Lightning. Float16
        and bfloat16 initial models are copied and promoted to float32 on the
        same device for basis evaluation and gradients. Metric solves and update
        arithmetic use float64 before casting back to the model dtype. On MPS,
        float64 penalties and solves run on CPU with differentiable transfers.
        The returned model then has float32 coefficients. A gradient tolerance
        is checked on the full sample before each update and after the last
        one; a minibatch covering every sample reuses that checked evaluation.
    points
        Fixed samples. Otherwise draw ``n_samples`` with the stated cell weights.
    n_samples, seed, cell_weights
        Sampling count, local random seed and explicit cell distribution.
    penalty, fixed
        Quadratic penalties and exact fixed coefficient values.
    callback
        Receives a pre-update Iteration and the current model. Returning True stops without claiming convergence.

    Returns
    -------
    OptimizationResult
        Copied model, pre-update history, final full-sample objective and stopping state.

    Raises
    ------
    ValueError
        The loss does not return one finite value per sample.
    ArithmeticError
        The combined objective, gradient or coefficient update is non-finite,
        or the step-scaled metric matrix cannot be represented in float64.
        Zero-weight penalties are not evaluated. Active penalties accumulate in
        float64 and apply weights before the final product, while gradients retain
        the model dtype. Truly unrepresentable results raise on every stopping path.
    """
    fitted = _model_for_optimization(model)
    p = fitted.coefficients
    batch = sample(model.space, n_samples, seed=seed, cell_weights=cell_weights) if points is None else points
    batch = batch.to(device=p.device, dtype=p.dtype)
    model.space.validate(batch)
    if not len(batch):
        raise ValueError("minimize requires at least one sample.")
    # The batch is validated once; every objective below reuses it without copies or revalidation.
    cell_ids = batch.cell_ids.cpu()
    full_groups = _cpu_groups(cell_ids, p.device)
    edges = _penalty_edges(fitted, penalty)

    # Evaluate the penalized objective on validated rows of the batch, given their cell groups.
    objective = functools.partial(_objective, fitted, loss, penalty=penalty, edges=edges)

    free = _fix_controls(fitted, fixed)
    if not free.any():
        return OptimizationResult(
            fitted,
            (),
            True,
            "all_fixed",
            "All coefficients are fixed.",
            objective(batch, groups=full_groups).item(),
            0,
            seed,
        )
    step_for = _prepare_step(fitted, method, penalty, free, cell_weights)
    generator = _generator(None if seed is None else seed + 1)
    history: list[Iteration] = []
    success, status, message = False, "iteration_limit", "Iteration budget exhausted; convergence was not established."
    tolerance = method.gradient_tolerance
    # A minibatch covering every sample only permutes the batch. With a gradient
    # tolerance, the checked full-sample objective and gradient are reused for
    # the update instead of re-evaluating a permuted copy.
    reuse_full = tolerance is not None and (method.batch_size is None or method.batch_size >= len(batch))
    # Full-sample objective already evaluated at the current coefficients, if any.
    checked: torch.Tensor | None = None
    # With a tolerance, one extra pass checks the state reached by the last update.
    for k in range(method.max_iter + (tolerance is not None)):
        if tolerance is not None:
            full = checked = objective(batch, groups=full_groups)
            full_grad = _gradient(full, p)
            if full_grad[free].norm().item() <= tolerance:
                success, status, message = True, "gradient_tolerance", "Full-sample gradient tolerance reached."
                break
            if k == method.max_iter:
                break
        if reuse_full:
            value, gradient = full, full_grad
        else:
            rows = torch.randperm(len(batch), generator=generator)[: method.batch_size or len(batch)]
            minibatch, groups = _minibatch(batch, cell_ids, rows, p.device)
            value = objective(minibatch, groups=groups)
            gradient = _gradient(value, p)
        record = Iteration(k, value.item(), gradient[free].norm().item())
        history.append(record)
        # The callback or the update may change the coefficients.
        checked = None
        if callback is not None and callback(record, fitted):
            status, message = "callback_stop", "Stopped by callback; convergence was not established."
            break
        alpha = method.step_size / math.sqrt(k + 1) if method.step_decay == "sqrt" else method.step_size
        direction, update_alpha = step_for(gradient[free], alpha)
        _update(p, free, update_alpha, direction)
    final = (objective(batch, groups=full_groups) if checked is None else checked).item()
    result = OptimizationResult(fitted, tuple(history), success, status, message, final, len(history), seed)
    if not success and status == "iteration_limit":
        warnings.warn(message, ConvergenceWarning, stacklevel=2)
    return result
