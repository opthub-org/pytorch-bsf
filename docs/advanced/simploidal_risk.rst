.. _skeleton-risk-assembled:

Skeleton sampling on assembled domains
======================================

For a space built with :meth:`~torch_bsf.BezierSpace.on_set`, each shared
cell is fitted once. Risk coefficients account for its contribution across
all incident charts. An active cell owns at least one proper control.

Two quadratic intervals with one shared endpoint illustrate the whole path:

.. testcode:: assembled-skeleton

    import torch
    from torch_bsf import BezierModel, BezierSpace, Samples, SimploidalSet
    from torch_bsf.fitting import fit_skeleton_regression
    from torch_bsf.sampling import (
        optimal_skeleton_ratio, sample_skeleton, skeleton_risk_coefficients,
    )

    domain = SimploidalSet()
    left, right = domain.add_simplex(1), domain.add_simplex(1)
    domain.identify(left.face(0, 0), right.face(0, 1))
    space = BezierSpace.on_set(domain, degree=2)
    print(tuple(round(a, 6) for a in skeleton_risk_coefficients(space)))
    plan = optimal_skeleton_ratio(space)
    assert plan.strategy == "cell" and plan.fallback_reason is None
    points = sample_skeleton(space, 120, allocation=plan, seed=0)
    truth = BezierModel(space, torch.arange(space.n_controls, dtype=torch.float64)[:, None])
    result = fit_skeleton_regression(space, Samples(points, truth(points).detach())).require_success()
    assert torch.allclose(result.model.coefficients, truth.coefficients)
    assert torch.allclose(result.model(points), truth(points))
    assert all(isinstance(cid, int) for cid in result.faces)
    assert sum(face.diagnostics.n_samples for face in result.faces.values()) == 120

.. testoutput:: assembled-skeleton

    (0.75, 2.0)

The default evaluation measure gives equal weight to maximal cells. Specify
``evaluation_weights`` separately from the sampling allocation to evaluate
another measure, including a mixture with lower-dimensional cells:

.. testcode:: assembled-skeleton

    evaluation = {left: 3.0, right: 1.0}
    c = skeleton_risk_coefficients(space, evaluation_weights=evaluation, allocation="cell")
    q = optimal_skeleton_ratio(space, evaluation_weights=evaluation, allocation="cell")
    points = sample_skeleton(space, 120, allocation=q, seed=0)
    assert set(c) == set(q.cell_weights) == set(result.faces)
    assert abs(sum(q.cell_weights.values()) - 1) < 1e-14
    risk_factor = sum(c[cid] / q.cell_weights[cid] for cid in c)
    assert abs(risk_factor - sum(value**0.5 for value in c.values())**2) < 1e-12

Joint degree and count choices on a fixed tree
----------------------------------------------

Assign degrees to individual interval charts with
:meth:`~torch_bsf.BezierSpace.on_set`. Shared endpoint readings
contribute to every incident chart's risk. A choice between affine and
quadratic charts also depends on the approximation bias of the affine
fits and the interior readings required for the quadratic fits.

.. code-block:: console

   python examples/tree_mixed_degree_budget.py

The replay allocates a common budget of 40 readings on a four-edge path.
It evaluates the exact optimized counts for each single-edge degree
upgrade and for a pair of upgrades, using the conditional risk API for
the assembled space and adding the known approximation bias. Each
single upgrade increases prediction risk relative to the affine fit.
Upgrading the first two edges together lowers it by about 0.000103 per
unit of output noise variance. The example restricts quadratic interior
readings to chart midpoints.

Curvature pilots for shared endpoints
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

If the pilot's goal is to estimate edge curvatures before choosing
degrees, optimize curvature variance. For a known graph of quadratic
intervals, a probability design uses one interior site on every edge
and samples each shared endpoint once as a location. The site
positions and replication weights depend on the incidence structure.

.. code-block:: console

   python examples/star_curvature_pilot.py

The example uses a star with equal weight on every edge and computes
curvature variance from the assembled PyTorch-BSF basis. With four
edges, the optimal site is at 0.464102 measured from the shared vertex.
The variance coefficient is 48.498711, compared with 49 at the
midpoint with optimal replication weights in both designs.

With two edges, the optimal curvature pilot site is at 0.480217,
while the optimal prediction site is at 0.507688. The example
computes prediction risk with the assembled uniform Gram matrix.

With degrees fixed, minimizing prediction risk over probability
designs requires one site at each vertex and :math:`d-1` interior
sites on each degree-:math:`d` edge. The sites and their replication
weights are optimized together. On a quadratic edge joined to a cubic
edge, the optimized coefficient is 4.55784743. Equally spaced sites
give 4.76762030 even with optimized weights.

The research companion gives the
`mixed-degree allocation and placement proofs <https://github.com/NaokiHamada/simploidal-asymptotic-risk/blob/265c553104d794aad2297792dc4eaedc65199fa1/docs/tree_mixed_degree_budget.rst>`_
and the
`Gaussian pilot error calculation <https://github.com/NaokiHamada/simploidal-asymptotic-risk/blob/265c553104d794aad2297792dc4eaedc65199fa1/docs/interval_degree_pilot.rst>`_.

Cell and dimension allocations
------------------------------

Under the noise and independent uniform sampling assumptions in
:doc:`skeleton_sampling`, each active cell :math:`s` consumes a share
:math:`q_s>0` of the asymptotic sample budget. For an evaluation measure
:math:`\mu` given by a mixture of uniform cell measures, the normalized
asymptotic risk and the optimum for positive coefficients are

.. math::

   C(q)=\lim_{N\to\infty}\frac{N R_N}{\sigma^2 L}
       =\sum_s\frac{c_s(\mu)}{q_s},\qquad
   q_s^*=\frac{\sqrt{c_s(\mu)}}{\sum_t\sqrt{c_t(\mu)}},\qquad
   C^*=\left(\sum_s\sqrt{c_s(\mu)}\right)^2.

``skeleton_risk_coefficients(..., allocation="cell")`` returns the
:math:`c_s` by cell ID. The default dimension mode returns
:math:`a_m=K_m\sum_{\dim s=m}c_s`, where :math:`K_m` counts the active
cells of dimension :math:`m`. It splits that dimension's rows equally
among those cells and optimizes shares in proportion to :math:`\sqrt{a_m}`.
Joint least squares with matching design and evaluation measures has
normalized risk equal to the global control count when the evaluation Gram
matrix is positive definite.

Every active cell needs positive sampling share for this risk limit.
If an active coefficient is zero, the cellwise optimum is an infimum.
See :ref:`skeleton-auto-allocation` for how the API handles this case.
Both ``evaluation_weights`` and explicit ``cell_weights`` accept cell IDs
or builder handles. Evaluation weights may cover any compiled cell, and
sampling weights may give positive mass only to active cells.

The coefficient routines use scalar formulas for graphs (including loops),
corner multiplicities at linear factor degrees, and face incidences on
regular glued complexes. Other nonlinear identified spaces use checked
dense propagation, limited to 512 global controls and 4,000,000 local
Gram entries. Use explicit ``ratio`` or ``cell_weights`` to sample without
risk optimization when a resource or conditioning check rejects the space.

Shared site patterns on interval graphs
---------------------------------------

An assembled interval graph can use different degrees and evaluation
weights on different edges. If every vertex in a class has the same
counts of incident edges by type and endpoint orientation, the optimal
design uses the same interior sites on each edge of a type. Each type
has a common degree, evaluation weight, and ordered endpoint classes.

.. code-block:: console

   python examples/interval_graph_design_types.py

The example compares shared site patterns on a graph with three
quadratic and six cubic edges. The probability designs optimize the
replication weight at each site using the assembled evaluation Gram.

The research companion gives the
`reduction by repeated incidence types <https://github.com/NaokiHamada/simploidal-asymptotic-risk/blob/bccd8c35af9152c314adf5311a79e32f29153266/docs/interval_graph_design_types.rst>`_.

Observation costs and variances on interval graphs
---------------------------------------------------

For independent readings, allocating a fraction :math:`q_j` of
the budget at a site with variance :math:`v_j` and cost :math:`c_j`
adds information proportional to :math:`q_j/(v_j c_j)`.
At fixed interpolation sites, the optimal budget fractions are
proportional to :math:`\sqrt{v_j c_j E_j}`, where :math:`E_j` is
the squared evaluation norm of that site's Lagrange cardinal.
Changing positions can change both the cardinal norms and the costs
and variances.

.. code-block:: console

   python examples/heteroscedastic_interval_design.py

The example computes the risk from the assembled Bézier basis.
On an affine interval with cost–variance product
:math:`a(x)=\varepsilon+x^2` on :math:`[-1,1]`, the optimal
two sites are inside the interval for :math:`\varepsilon<3`.
The same script checks the best interior positions and budget
fractions for two quadratic intervals that share one endpoint.

The research companion gives the
`conditions for optimal interpolation sites with varying costs and variances <https://github.com/NaokiHamada/simploidal-asymptotic-risk/blob/3b8a645fdc49bbabcd62964be13ab34ab3611aa5/docs/interval_graph_heteroscedastic_design.rst>`_.

The research monograph gives the full formulas and proofs.
`Read the PDF <https://github.com/NaokiHamada/simploidal-asymptotic-risk/releases/latest/download/asymptotic-risk.pdf>`_ or `download the TeX source <https://github.com/NaokiHamada/simploidal-asymptotic-risk/releases/latest/download/asymptotic-risk-tex.zip>`_.

Randomizing the midpoint of a quadratic loop
--------------------------------------------

With identified endpoints, the cardinal row at the midpoint of a
quadratic interval changes quadratically with displacement. Keeping
the shared endpoint fixed and sampling the second site uniformly,
the probability of meeting a small cardinal-distance threshold is
proportional to the square root of the threshold. The example
checks this relation and the conditional prediction-risk bound. The
`companion proof
<https://github.com/NaokiHamada/simploidal-asymptotic-risk/blob/659f99c2f9d46ef542656070f6900a618c606309/docs/quadratic_jitter_degeneracy.rst>`_
derives the loop formula and gives the result for several directions.

.. code-block:: console

   python examples/quadratic_loop_jitter.py

Optimal cubic sites on regular graphs
-------------------------------------

When every vertex has valence :math:`k` and every cubic interval has
equal evaluation weight, the optimal probability design uses the same
two interior sites on every edge. Their positions are symmetric about
the midpoint and move closer to it as :math:`k` increases. Each
shared vertex receives one replication weight.

.. code-block:: console

   python examples/regular_interval_graph_design.py

The example assembles a cycle and two complete graphs and checks the
per-observation risk coefficient from the PyTorch-BSF basis and Gram matrix.
On the five-cycle the optimal sites give a coefficient of 12.358324845.
Equally spaced sites give 13.324922690 when their replication weights
are optimized.

The research companion gives the
`regular-graph reduction and cubic site proof <https://github.com/NaokiHamada/simploidal-asymptotic-risk/blob/643c87774ef5a4fe3222d55e49dc153ca5df9ad5/docs/regular_interval_graph_design.rst>`_.

Custom groups of active cells
-----------------------------

:func:`~torch_bsf.sampling.optimal_grouped_skeleton_weights` minimizes
the same asymptotic risk with equal shares within a user-defined
partition. Each group :math:`g` receives a total share proportional
to :math:`\sqrt{|g|\sum_{s\in g}c_s}`. It returns per-cell weights
that can be passed directly to :func:`~torch_bsf.sampling.sample_skeleton`.
Group membership can encode features such as the face dimension
in each type of factor of a product.

:func:`~torch_bsf.sampling.optimal_pooled_skeleton_weights` chooses
the partition for a given group limit when every active cell has
positive risk. It orders the cells by their risk coefficients and
selects consecutive groups to minimize the asymptotic risk. The
returned weights can also be passed to ``sample_skeleton``.

For a large unglued product, use
:func:`~torch_bsf.sampling.skeleton_pooled_product_log_risk_ratio`
to evaluate the best risk achievable with a given group limit
relative to uniform all-at-once fitting. The calculation keeps
a count of faces at each distinct trace product, so it can
evaluate products whose full face and control arrays exceed
memory. Intermediate group budgets require an exact trace table.
Set ``reference="unrestricted"`` to measure only the increase
from sharing weights. This comparison sums positive increases
in root cost within groups and can resolve losses much smaller
than the floating-point spacing of the total risk. See the
`positive-increment formula <https://github.com/NaokiHamada/simploidal-asymptotic-risk/blob/2df7e75343f81df54ac418c017a9f9c297c0d479/docs/advanced/skeleton_risk_log_trace_intervals.rst#L878>`_.
Memory estimates include simultaneously live histograms and
partition tables. The expected number and size of integer square
roots also limit the interval search.
The one-group risk comes directly from the factors. The unrestricted risk
also comes from the factors when a bound on the number of
trace classes fits within the budget.
For sample shares on an addressable space, use
:func:`~torch_bsf.sampling.optimal_pooled_skeleton_weights`.
The research monograph gives the
`optimal interval grouping proof <https://github.com/NaokiHamada/simploidal-asymptotic-risk/blob/f45ee81b4dea9725dbad0f6939fbad4224fc3765/docs/advanced/skeleton_risk_log_trace_intervals.rst>`_,
variance bounds for the pooling excess, and small-tolerance group
counts for lattice traces such as repeated quadratic segments.
It also gives an explicit tolerance below which rational traces
require one group per distinct trace, and a formula for the
smallest risk increase when reducing that count by one.
Each additional group gives a smaller improvement in the
optimal risk.

For 32 cubic triangles, grouping by the counts of the three
factor face dimensions gives the unrestricted optimum with
561 distinct traces. At a tolerance of 5%, the minimum is
24 groups. The optimal relative excess is about 4.84% with 24
groups and 5.34% with 23 groups. The lower bound on every
23-group partition is given by the
`exact certificate <https://github.com/NaokiHamada/simploidal-asymptotic-risk/blob/aa0c042e8d1dd8ef8fc03629e29bb42971380492/docs/advanced/skeleton_risk_log_trace_intervals.rst#L841>`_.

.. testcode::

    from math import expm1
    from torch_bsf import BezierSpace
    from torch_bsf.sampling import skeleton_pooled_product_log_risk_ratio

    triangle = BezierSpace.simplex(2, degree=3)
    factors = (triangle,) * 32
    pooled = skeleton_pooled_product_log_risk_ratio(factors, 24, reference="unrestricted")
    smaller_budget = skeleton_pooled_product_log_risk_ratio(factors, 23, reference="unrestricted")
    assert expm1(pooled) < 0.05 < expm1(smaller_budget)
    almost_unrestricted = skeleton_pooled_product_log_risk_ratio(factors, 560, reference="unrestricted")
    assert 5.0484e-30 < expm1(almost_unrestricted) < 5.0485e-30
    two_reductions = skeleton_pooled_product_log_risk_ratio(factors, 559, reference="unrestricted")
    assert 2.60556e-29 < expm1(two_reductions) < 2.60557e-29

For prescribed additive labels across repeated factors,
:func:`~torch_bsf.sampling.skeleton_product_log_risk_ratio`
evaluates the finite product. When different factor types
repeat on separate scales, the
`multiscale grouping formulas <https://github.com/NaokiHamada/simploidal-asymptotic-risk/blob/39e8b37573b9c5c2d1b25568c9259a34373107a9/docs/advanced/skeleton_risk_multiscale_pooling.rst>`_
describe the large-product risk, including the effect of
types whose counts stay bounded.
When a numerical log-risk ratio is close to zero, exact rational
group coefficients also allow
`certified comparison with the uniform all-at-once benchmark <https://github.com/NaokiHamada/simploidal-asymptotic-risk/blob/ee1538f8a81669155d86b4d3b7a127a50e0b52b1/docs/advanced/skeleton_risk_vector_pooling.rst#finite-products-and-numerical-comparisons>`_.
The same coefficients can certify exact equality between two
groupings, including cases where the common risk is irrational.

For a quadratic segment, the interior and either endpoint can share
an allocation weight, with a separate group for the other endpoint.

.. testcode::

    from torch_bsf import BezierSpace, SimploidalSet
    from torch_bsf.sampling import optimal_grouped_skeleton_weights, sample_skeleton

    domain = SimploidalSet()
    segment = domain.add_simplex(1)
    left, right = segment.face(0, 0), segment.face(0, 1)
    space = BezierSpace.on_set(domain, degree=2)
    weights = optimal_grouped_skeleton_weights(space, [[left, segment], [right]])
    points = sample_skeleton(space, 60, cell_weights=weights, seed=0)
    assert weights[space.cell_id(left)] == weights[space.cell_id(segment)]
    assert points.parameters.shape[0] == 60

Two identical cubic triangles illustrate when grouping preserves
the exact cellwise optimum. The per-face risk trace on the
unglued product is the product of the two factor traces.
The trace of a face is therefore determined by its counts of
zero- and one-dimensional factors. The remaining factors have
dimension two. Compiled cells omit zero-dimensional factors
from their dimension tuples, so their count is two minus the
tuple length. At degree three every cell of this product has
proper controls.

.. testcode::

    from math import isclose

    from torch_bsf import BezierSpace, SimploidalSet
    from torch_bsf.sampling import optimal_grouped_skeleton_weights, optimal_skeleton_ratio

    domain = SimploidalSet()
    top = domain.add_simploid((2, 2))
    space = BezierSpace.on_set(domain, degree={top: (3, 3)})
    groups = {}
    for cell_id, cell in enumerate(space.cells):
        dims = cell.dimensions
        key = (2 - len(dims), dims.count(1))
        groups.setdefault(key, []).append(cell_id)

    weights = optimal_grouped_skeleton_weights(space, list(groups.values()))
    cell_weights = optimal_skeleton_ratio(space, allocation="cell").cell_weights
    assert len(groups) == 6 and len(weights) == 49
    assert all(isclose(weights[cid], cell_weights[cid], rel_tol=1e-12) for cid in weights)

The example uses uniform evaluation on the product. With a different
evaluation measure or with identified faces, grouping by these counts
can give different weights from the cellwise optimum.
Under uniform evaluation, the same two counts retain the optimum for
any number of identical cubic triangles. The
`minimal integer grouping theorem <https://github.com/NaokiHamada/simploidal-asymptotic-risk/blob/fb159e210deff0c6b5f94e35acdaee1a30ea282b/docs/advanced/skeleton_risk_minimal_integer_pooling.rst>`_
gives the minimum number of additive integer coordinates and the
growth of the number of groups for rational factor traces.

Integer budgets under a row-count limit
---------------------------------------

The optimum from :func:`~torch_bsf.sampling.finite_skeleton_counts`
can depend on the total budget modulo the number of active faces.
If two distinct counts are used on groups of two faces each, the
total has to be even. A large odd budget still requires different
group sizes.

For two independent linear segments with evaluation weights 1 and
100, the four endpoint risk coefficients are proportional to
:math:`(1,1,100,100)`. Scale the coefficients by 303 to obtain
these integers. With a limit of two counts, the scaled objective
multiplied by the budget tends to 484 along even budgets and
:math:`604+2\sqrt{603}\approx653.112` along odd ones. The
partition giving the even limit puts equal coefficients together.
The partition giving the odd limit isolates one low-weight endpoint
and gives the other three a common count.

.. testcode::

    from math import isclose, sqrt
    from torch_bsf import BezierSpace, SimploidalSet
    from torch_bsf.sampling import finite_skeleton_counts, skeleton_risk_coefficients

    domain = SimploidalSet()
    low, high = domain.add_simplex(1), domain.add_simplex(1)
    space = BezierSpace.on_set(domain, degree=1)
    weights = {low: 1., high: 100.}
    coefficients = skeleton_risk_coefficients(
        space, allocation="cell", evaluation_weights=weights,
    )

    def scaled_risk(budget):
        counts = finite_skeleton_counts(
            space, budget, max_distinct_counts=2, evaluation_weights=weights,
        )
        return 303 * budget * sum(coefficients[face] / count for face, count in counts.items())

    assert isclose(scaled_risk(22000), 484, rel_tol=1e-12)
    assert isclose(scaled_risk(22001), 604 + 2 * sqrt(603), rel_tol=1e-7)

The lower-order terms can have different periods. Consider one
linear segment and one isolated vertex that has zero evaluation
weight. With two row counts, the best large-budget allocation
gives both endpoints the same count and the isolated vertex one
row at odd budgets or two rows at even budgets. After scaling
the two nonzero coefficients to one, the objective is
:math:`4/(N-b)`, where :math:`b` is the isolated vertex count.
The leading term is :math:`4/N` and the second term is
:math:`4b/N^2`. The second term has period two on this
three-face skeleton.

.. testcode::

    domain = SimploidalSet()
    ignored = domain.add_vertex()
    segment = domain.add_simplex(1)
    space = BezierSpace.on_set(domain, degree=1)
    ignored_id = space.cell_id(ignored)
    for budget, reserved in ((120, 2), (121, 1)):
        counts = finite_skeleton_counts(
            space, budget, max_distinct_counts=2,
            evaluation_weights={ignored: 0., segment: 1.},
        )
        assert counts[ignored_id] == reserved
        assert all(count == (budget - reserved) // 2
                   for face, count in counts.items() if face != ignored_id)

With two vertices and positive coefficient ratio one to four,
the relaxed split is one third to two thirds. After scaling
the coefficients to 1 and 4, the leading term is :math:`9/N`.
The integer correction starts at order :math:`N^{-3}`. Its
coefficient is zero at multiples of three and :math:`9/2`
at the two other residues.

.. testcode::

    from fractions import Fraction

    domain = SimploidalSet()
    low, high = domain.add_vertex(), domain.add_vertex()
    space = BezierSpace.on_set(domain, degree=1)
    low_id, high_id = space.cell_id(low), space.cell_id(high)
    for budget in (600, 601, 602):
        counts = finite_skeleton_counts(space, budget, evaluation_weights={low: 1., high: 4.})
        risk = Fraction(1, counts[low_id]) + Fraction(4, counts[high_id])
        third_term = budget**3 * (risk - Fraction(9, budget))
        expected = Fraction(9, 2) if budget % 3 else 0
        assert abs(third_term - expected) < Fraction(10, budget)


Fixed sites on interval loops
------------------------------

An interval loop identifies its two endpoints to one global vertex.
Use one replication weight for that vertex. Its cardinal function on
the loop is the sum of the two endpoint cardinals, so its evaluation
energy includes their cross term.

.. code-block:: console

   python examples/fixed_design_interval_loops.py

The example reproduces the quadratic midpoint design and the optimal
symmetric sites on a cubic loop. It also joins a quadratic loop to an
ordinary interval. In that graph the ordinary edge's optimal interior
site moves slightly away from the shared vertex.
See the `fixed-site proof for loops <https://github.com/NaokiHamada/simploidal-asymptotic-risk/blob/e142292534eac705785d0a5766bd47fce3191288/docs/fixed_design_interval_loops.rst>`_.
