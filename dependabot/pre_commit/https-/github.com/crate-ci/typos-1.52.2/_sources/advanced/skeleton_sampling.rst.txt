Optimal skeleton sampling
=========================

When responses can be measured at chosen parameters, a simplex, or a product
of simplices, can be fitted face by face: vertices first, then edges, then larger faces, each time
estimating only the controls interior to the face from observations on that
face. This is the inductive skeleton fitting of :cite:t:`tanaka2020asymptotic`.
Its accuracy depends on how a budget of :math:`N` observations is split among
the skeletons. This guide shows how to compute the risk-minimizing allocation
and use it for sampling and fitting. The same functions accept simploids; see
:ref:`skeleton-sampling-simploids`.
The same APIs also accept assembled domains, with shared or degenerate faces,
isolated vertices and a chosen evaluation measure. See :doc:`simploidal_risk`
for an example and cell-specific allocation.


.. _skeleton-auto-allocation:

Automatic selection and manual strategies
-----------------------------------------

``optimal_skeleton_ratio`` always returns :class:`~torch_bsf.SkeletonAllocation`.
The default ``allocation="auto"`` prefers cell-optimal sampling on assembled
spaces. When zero-coefficient active cells prevent an attained cell minimum,
it falls back to equal-within-dimension allocation only if every active
dimension has positive coefficient. Other input, precision and computation
errors propagate; a numerical failure is never reclassified as a structural
zero. Specify ``"cell"`` or ``"dimension"`` to select a strict method directly.
Bare simplex/simploid constructors retain their original factorized dimension
path without first attempting an unsupported cell calculation.

Inspect ``plan.strategy`` and ``plan.fallback_reason`` to see the actual
choice. ``plan.ratio`` is the tuple of total shares by dimension, and
``plan.cell_weights`` contains per-cell shares on addressable spaces. The
latter is empty for a bare positive-dimensional simplex/simploid, whose faces
have no cell IDs. Pass the whole result to
``sample_skeleton(space, n, allocation=plan)`` to preserve both cell shares and
strategy-specific rounding. The plan is immutable and may be reused only on
compatible spaces. Explicit ``ratio`` and ``cell_weights`` remain available
and bypass optimization.

The coefficient function keeps its explicit mathematical meanings:
``skeleton_risk_coefficients(..., allocation="dimension")`` returns the
:math:`a_m` tuple, while ``allocation="cell"`` returns the :math:`c_s`
dictionary. It does not silently change between these quantities.

Assembled default draws can change for the same seed because cells of the
same dimension need not have equal risk coefficients. Select
``allocation="dimension"`` to retain the old sampling strategy. Bare
single-cell default draws retain their original values and order. See
:doc:`../migration` for return-type migration examples.

Sample, fit and compare
-----------------------

.. testcode:: skeleton

    import torch
    from torch_bsf import BezierModel, BezierSpace, Samples, fit_skeleton_regression
    from torch_bsf.sampling import optimal_skeleton_ratio, sample_skeleton, skeleton_risk_coefficients

    space = BezierSpace.simplex(2, degree=3)
    print([round(a, 4) for a in skeleton_risk_coefficients(space)])
    print([round(r, 3) for r in optimal_skeleton_ratio(space).ratio])

    truth = BezierModel(space, torch.linspace(-1, 1, space.n_controls, dtype=torch.float64)[:, None])
    points = sample_skeleton(space, 300, seed=0)
    noise = 0.01 * torch.randn(300, 1, generator=torch.Generator().manual_seed(1), dtype=torch.float64)
    result = fit_skeleton_regression(space, Samples(points, truth(points).detach() + noise)).require_success()
    assert sorted(result.faces)[:3] == [(0,), (0, 1), (0, 1, 2)]
    assert (result.model.coefficients - truth.coefficients).abs().max() < 0.1

.. testoutput:: skeleton

    [0.1464, 3.5357, 1.0]
    [0.117, 0.576, 0.306]

:func:`~torch_bsf.sampling.sample_skeleton` places 11.7% of the rows on
vertices, 57.6% on edges and 30.6% inside the triangle by default, splits each
skeleton's share equally among its faces, and draws uniformly on each face.
Pass ``ratio`` to choose other shares. :func:`~torch_bsf.fitting.fit_skeleton_regression`
assigns each row to the face spanned by its nonzero coordinates, so zeros must
be exact; it reports one :class:`~torch_bsf.FitResult` per face. Rows on
faces with more than :math:`D` vertices carry no information for this
estimator and are ignored, and rows of zero weight do not count towards the
row a face needs.

Use :func:`~torch_bsf.fit` instead when observations are not on faces or when
all of them should inform every control. Fitting stratified rows with ``fit``
is a different estimator, and the ratio below is not optimal for it.
:func:`~torch_bsf.fit_skeleton` is the value-only variant for unknown
parameters, discussed in :doc:`point_cloud`.

Asymptotic risk and optimal shares
----------------------------------

Suppose the model is correctly specified, the :math:`L` outputs have
independent mean-zero noise of variance :math:`\sigma^2`, and each active
face receives independent uniform samples with deterministic row counts.
For a simplex of degree :math:`D` with :math:`M` vertices, split the rows
equally among faces of the same dimension. Let :math:`\rho_m` be the
limiting share in dimension :math:`m`, positive in every active dimension.
For the mean integrated squared prediction error :math:`R_N` under uniform
evaluation on the simplex,

.. math::

   \lim_{N\to\infty} \frac{N R_N}{\sigma^2 L}
       = \sum_{m:\,a_m>0}\frac{a_m}{\rho_m},\qquad
   \rho_m^* = \frac{\sqrt{a_m}}{\sum_k\sqrt{a_k}},\qquad
   C^* = \left(\sum_m\sqrt{a_m}\right)^2.

:func:`~torch_bsf.sampling.skeleton_risk_coefficients` returns the
:math:`a_m` in dimension order. A face needs at least one proper control
to be active. For example, :math:`a_m=0` when :math:`m\ge D`; on a curve,
:math:`a_0=4/[D(D+2)]` and :math:`a_1=D-1`.

Joint least squares on uniform full-simplex samples has normalized
asymptotic risk :math:`\binom{D+M-1}{D}`. Under these designs, optimal
skeleton fitting has lower risk on curves at every degree and at degrees
one and two in every dimension with :math:`M\ge2`. On a tetrahedron it
wins at degrees one, two and eight onward. With five or six vertices, it
wins at degrees one and two and again from degree twelve or seventeen,
respectively. The degree-three triangle above has normalized risks
:math:`10.65` (skeleton) and :math:`10` (joint).

The research monograph contains the general coefficient formulas, closed
forms, large-degree and large-dimension results, and proofs.
`Read the PDF <https://github.com/NaokiHamada/simploidal-asymptotic-risk/releases/latest/download/asymptotic-risk.pdf>`_ or `download the TeX source <https://github.com/NaokiHamada/simploidal-asymptotic-risk/releases/latest/download/asymptotic-risk-tex.zip>`_.

.. _skeleton-sampling-simploids:

Products of simplices
---------------------

The same functions accept a single simploid, such as the prism
:math:`\Delta^2 \times \Delta^1` of :doc:`simploidal`. A face of a product
is a product of one face per factor, and its dimension is the sum of the
factor dimensions. The :math:`m`-skeleton consists of the faces of dimension
:math:`m`, so ``ratio`` has one entry per dimension from 0 to the dimension
of the product. Face keys are the sorted global coordinate indices of the
face's vertices, which list the vertices of every factor. On the prism,
coordinates 0 to 2 belong to the triangle and 3 to 4 to the interval, so
``(0, 3)`` is a corner and ``(0, 1, 3)`` a triangle edge at one end.

.. testcode:: skeleton

    prism = BezierSpace.simploid((2, 1), degree=(2, 1))
    print([round(a, 4) for a in skeleton_risk_coefficients(prism)])
    print([round(r, 3) for r in optimal_skeleton_ratio(prism).ratio])

    truth = BezierModel(prism, torch.linspace(-1, 1, prism.n_controls, dtype=torch.float64)[:, None])
    points = sample_skeleton(prism, 300, seed=0)
    result = fit_skeleton_regression(prism, Samples(points, truth(points).detach() + noise)).require_success()
    print(list(result.faces)[:2], list(result.faces)[6:8])

.. testoutput:: skeleton

    [0.5, 4.0, 0.0, 0.0]
    [0.261, 0.739, 0.0, 0.0]
    [(0, 3), (0, 4)] [(0, 1, 3), (0, 1, 4)]

A face has interior controls when no factor has more vertices than its
degree. Faces of one dimension can differ in shape. The edges of the prism
are six triangle edges at the two ends of the interval and three intervals at
the triangle vertices. With degree one along the interval, only the triangle
edges have interior controls.
:func:`~torch_bsf.sampling.sample_skeleton` therefore splits each skeleton's
rows equally among its faces with interior controls. It uses all faces of a
skeleton only when none has interior controls, which happens only when
``ratio`` asks for such a skeleton explicitly. The risk coefficients assume
the same split, a uniform distribution on each factor of a face, and error
integrated uniformly over the product. Here
:math:`(\sum_m \sqrt{a_m})^2 \approx 7.33` is below the 12 controls of the
prism, so the optimal skeleton design beats all-at-once least squares.

Product coefficients are computed from the simplex factors. If
:math:`a_r^{(i)}` is the coefficient of factor :math:`i` and
:math:`f_{i,r}` counts its active :math:`r`-faces, the coefficient
for a product skeleton of dimension :math:`m` is

.. math::

   A_m = \left(\sum_{\sum_i r_i=m}\prod_i f_{i,r_i}\right)
         \left(\sum_{\sum_i r_i=m}\prod_i\frac{a_{r_i}^{(i)}}{f_{i,r_i}}\right),

where only active factor dimensions enter the sums. Optimal shares by
total dimension are proportional to :math:`\sqrt{A_m}`.

Numerical limits
----------------

The risk limit describes growing row counts on every active face.
Inspect per-face rank and conditioning when fitting a finite sample.
The single-cell coefficient calculation screens the Bernstein Gram
condition number for float64 accuracy and can reject higher degrees or
products with many factors. If it raises a conditioning error, supply
an explicit ``ratio`` to sample without optimizing the allocation. See
:doc:`simploidal_risk` for the assembled-domain calculation.
