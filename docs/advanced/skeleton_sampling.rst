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

Finite-budget allocation
------------------------

Use ``allocation="finite"`` with :func:`~torch_bsf.sampling.sample_skeleton`
to reserve enough rows for the proper controls on every face. The total
budget must be at least the global control count. To inspect the integer
counts first, call :func:`~torch_bsf.sampling.finite_skeleton_counts`.
Set ``max_distinct_counts=2`` on either function to limit the allocation
to two distinct per-face counts. The optimizer still uses the entire
budget and gives every face the rows it needs for its proper controls.
It raises an error if these requirements cannot all be met.
Larger limits use an exact search whose work depends on the rows
above the minimum counts. A common ordering of the minimum counts
and risk coefficients can reduce that work.

Use :func:`~torch_bsf.sampling.minimum_skeleton_count_budget` to
compute the least total that permits a count limit. For a degree-five
triangle, at least 27 rows are needed when only two counts are allowed.
Use :func:`~torch_bsf.sampling.guaranteed_skeleton_count_budget`
to check a sufficient total from which every larger budget is feasible.
Giving the triangle's interior face all further rows guarantees that
every total from 30 onward permits two counts.

.. testcode::

    from torch_bsf import BezierSpace
    from torch_bsf.sampling import (
        guaranteed_skeleton_count_budget, minimum_skeleton_count_budget,
    )

    triangle = BezierSpace.simplex(2, degree=5)
    assert minimum_skeleton_count_budget(triangle, 2) == 27
    assert guaranteed_skeleton_count_budget(triangle, 2) == 30

Use :func:`~torch_bsf.sampling.skeleton_count_budget_threshold`
to find the exact smallest total after which there are no gaps.
For a degree-five tetrahedron and three counts, the least feasible
total is 56, 57 is infeasible, and every budget from 58 onward is
feasible.

.. testcode::

    from torch_bsf.sampling import skeleton_count_budget_threshold

    tetrahedron = BezierSpace.simplex(3, degree=5)
    assert minimum_skeleton_count_budget(tetrahedron, 3) == 56
    assert skeleton_count_budget_threshold(tetrahedron, 3) == 58

If the total is chosen to meet a target population-Gram risk,
use :func:`~torch_bsf.sampling.minimum_skeleton_risk_budget`.
It finds the least total when the per-face counts can vary freely
above their floors. The finite guarantee uses the computed float64
per-face coefficients that drive :func:`~torch_bsf.sampling.finite_skeleton_counts`,
with the final risk compared to the target using rational arithmetic.
On bare spaces, :func:`~torch_bsf.sampling.skeleton_risk_coefficients`
reports dimension aggregates.
For a linear segment, six rows suffice for
a target of one quarter, and five do not. With a cap on the
number of counts, the risk can increase at the next budget.
See :doc:`simploidal_risk` for an example.

.. testcode::

    from fractions import Fraction
    from torch_bsf.sampling import minimum_skeleton_risk_budget

    segment = BezierSpace.simplex(1, degree=1)
    assert minimum_skeleton_risk_budget(segment, Fraction(1, 4)) == 6


For finite allocation, pass ``max_distinct_counts`` to impose the same
limit on per-face row counts when selecting the budget. For two
permitted counts, increasing the total by one can change the feasible
group sizes. The inverse searches each residue modulo the number of
active faces, where adding one row to each face keeps the limit.
For larger limits, the floor-constrained continuous problem bounds the
candidate budgets. When floors and risks share an ordering, the continuous
problem only needs consecutive groups. A relaxed risk penalty can give a
lower bound quickly, and rounding a feasible partition gives an upper bound.
When these bounds are close enough, the inverse checks the intervening row
totals without enumerating every partition. A partition minimizing the
integer penalty at a candidate total also minimizes risk at that total.
This certificate can recover the allocation at large budgets. The search
uses work and precision limits for larger instances.

With ``allocation="exact"``, the target is the conditional risk
for optimally repeated nodes on the mathematical lattice. Using the
returned budget with a float64 fit requires a numerically full-rank
design. A quadratic segment needs five rows to reach a target of one half.

.. testcode::

    quadratic = BezierSpace.simplex(1, degree=2)
    assert minimum_skeleton_risk_budget(quadratic, Fraction(1, 2), allocation="exact") == 5

For assembled lattices with ordinary face gluing, each chart contributes
the squared sum of the cardinal functions for its coincident nodes.
For a loop this includes the cross moment of its two endpoint cardinals.
Collapsed faces can use a dense rational calculation within its work limits.
This calculation assembles Bernstein columns and Gram entries by global
control before computing the cardinal energies.


Let :math:`p_s` be the number of proper controls on face :math:`s` and
:math:`c_s` its asymptotic risk coefficient. The allocation starts with
:math:`n_s=p_s`, then minimizes the population-Gram approximation
:math:`\sum_s c_s/n_s` over the integer counts. Each extra row reduces the
objective by :math:`c_s/[n_s(n_s+1)]`. These reductions form a nonincreasing
sequence on each face, so repeatedly taking the largest available reduction
selects the best feasible set of increments. On a bare simploid, individual
face coefficients are products of the corresponding simplex-factor traces.

The following cubic simplex has 35 controls. With 64 observations, the
usual allocation rounds to fewer vertex observations than vertices. The
finite-budget strategy puts one row at each of the five vertices.

.. testcode::

    from collections import Counter
    from torch_bsf import BezierSpace
    from torch_bsf.sampling import finite_skeleton_counts, sample_skeleton

    space = BezierSpace.simplex(4, degree=3)
    counts = finite_skeleton_counts(space, 64)
    by_dimension = Counter()
    for face, rows in counts.items():
        by_dimension[len(face) - 1] += rows
    print([by_dimension[m] for m in range(5)])
    assert len(sample_skeleton(space, 64, allocation="finite", seed=0)) == 64

.. testoutput::

    [5, 20, 39, 0, 0]

This guarantees the row budget on each face. The realized basis still
depends on the locations of the rows. In particular, two rows needed for a
cubic edge can lie close together and give a large conditional risk. Use
:func:`~torch_bsf.sampling.skeleton_finite_sample_risk` to evaluate a realized
configuration.

If the row budgets must also share at most a fixed number of distinct
values, sorting faces by their risk coefficients can exclude the best
allocation. A face with a small coefficient may still need many rows for
its proper controls. On a degree-five edge, weight the evaluation measure
toward one endpoint. At budget 10, the edge needs at least four rows, and
the edge has the smallest risk coefficient. Sharing its count with the
endpoint with the largest coefficient beats either grouping formed by
splitting the sorted list into two intervals. The three coefficients and
the gap to the interval allocations have an
`exact derivation <https://github.com/NaokiHamada/simploidal-asymptotic-risk/blob/57dd988d7110d4902d63b0d33bc071e6774c7b1d/docs/advanced/finite_design_risk.rst#L558>`_.

.. testcode::

    from torch_bsf import BezierSpace
    from torch_bsf.geometry import SimploidalSet
    from torch_bsf.sampling import skeleton_risk_coefficients

    domain = SimploidalSet()
    edge = domain.add_simplex(1)
    first, second = (face for face in domain if face != edge)
    space = BezierSpace.on_set(domain, degree=5)
    coefficients = skeleton_risk_coefficients(
        space, allocation="cell", evaluation_weights={edge: 0.001, first: 0.05, second: 0.949}
    )
    c_edge, c_first, c_second = (coefficients[space.cell_id(face)] for face in (edge, first, second))
    assert c_edge < c_first < c_second
    # Scale the population objective by the total budget to compare shares.
    noninterval = c_edge / 0.4 + c_first / 0.2 + c_second / 0.4
    assert noninterval < 3 < min((c_first + c_second) / 0.3, c_second / 0.2)

One budget across evaluation measures
-------------------------------------

If the same counts must meet targets under several evaluation measures,
use :func:`~torch_bsf.sampling.minimum_robust_skeleton_risk_counts` for a
space with one or two active faces. For two isolated vertices, a target
of three quarters under both point masses requires two observations per
vertex. Pass a sequence of targets to impose a different threshold for
each distribution. The returned counts give the minimum total across all allocations
that satisfy both profiles. With unit floors, equal two-face weights
in each profile, and a target from three quarters up to one, the same
function supports larger evaluation graphs. It gives a second row to
the faces of a minimum vertex cover. Bipartite graphs use Hopcroft–Karp
matching. Other graphs use an exact search with a work limit.
A binding pair also gives a cover constraint with unequal weights or
floors if a single additional row at either endpoint meets its target.
For equal-weight pair profiles with unit floors and no additional-row
allowance, targets below three quarters require a bipartite evaluation
graph. With an allowance, the general search can also handle odd cycles.
A perfect matching gives the exact answer by assigning
the two optimal edge counts to its two parts. For other bipartite
graphs the inverse solves a cut over count thresholds, within
its label and work limits. The threshold cut also supports unequal
weights on the two faces of a profile, profiles on just one face,
and individual per-face floors. It keeps thresholds where an
incident profile changes the required count on its other face,
so long intervals with identical constraints use one label. If each
binding profile can be satisfied by one extra row at any face in its
support, consecutive supports in fitting order can also use an exact
interval-cover calculation. Pass the returned count mapping to
:func:`~torch_bsf.sampling.sample_skeleton_with_counts` to draw exactly
that design. Binding profiles on disjoint face sets can use any support
size and are solved as independent target allocations. When the supports
overlap only at one face, the solver can instead check where fixing its
row count changes a private target budget. With a row cap, convex
lower bounds can rule out ranges of shared counts. The integer totals
of private blocks can rule out further shared counts by their residue
classes, including when the blocks need unequal shares of the remaining
rows. Disconnected components
of the binding support graph are solved independently, each with
its applicable exact solver.
When the number of additional rows is small, pass
``max_additional_rows`` to search among all count vectors within
that allowance, including profiles with overlapping supports of
any size.

When the domain consists of disjoint points and each evaluation weight
has a known probability interval, use
:func:`~torch_bsf.sampling.minimum_box_robust_skeleton_risk_counts`.
The target applies to every weight vector in those intervals whose
entries sum to one. The search returns the least total within the
specified additional-row allowance. Use exact fractions for interval
endpoints that need to sum to exactly one.

.. testcode::

    from torch_bsf.geometry import SimploidalSet
    from torch_bsf.sampling import minimum_box_robust_skeleton_risk_counts, sample_skeleton_with_counts

    domain = SimploidalSet()
    a, b, c = (domain.add_vertex() for _ in range(3))
    points = BezierSpace.on_set(domain, degree=1)
    bounds = {point: (0, Fraction(1, 2)) for point in (a, b, c)}
    counts = minimum_box_robust_skeleton_risk_counts(
        points, Fraction(1, 2), bounds, max_additional_rows=3
    )
    assert sorted(counts.values()) == [2, 2, 2]
    assert len(sample_skeleton_with_counts(points, counts)) == 6

Here the worst distribution places half its mass on each of the two
points with the fewest rows. All three points need two rows to meet
the target. Identical probability intervals give a balanced allocation
through a closed-form budget calculation.

The same function also accepts addressable assembled charts whose
evaluated risks depend on disjoint fitting supports. Supply the weight
intervals for the evaluated charts. An omitted chart receives zero
weight. The optimizer first determines each chart's least risk at
each possible subtotal, then allocates rows across charts. Fitting
faces outside the evaluated supports stay at their proper-control floors.
When the charts have matching coefficients and floors up to permutation
and identical weight intervals, distributing the extra rows as evenly
as possible across charts minimizes the worst-case risk. The solver
then finds the minimum total by bisection.
If the charts form two groups with identical scores and weight intervals
within each group, the solver can balance each group separately and use
bisection on each possible remainder of the split.
For heterogeneous charts at large budgets, an admissible fixed
weight profile can bound the row subtotal of each chart. The solver
searches the remaining subtotal intervals below a feasible design
when it finds one.
When those intervals still give many distinct risk thresholds, the
solver can continue refining the fixed weights to narrow the exact
search.
If other charts can always absorb the remaining evaluation mass at
higher risk, a chart with zero lower weight can stay at its fitting floors.
If the weight intervals impose no restriction among the evaluated
charts, each chart must meet the target separately because the
evaluation measure may put all its mass on that chart.
Fixed weights combine chart coefficients even when their supports
overlap. Under unrestricted weights, every evaluated chart supplies
a robust profile. With two active charts, both endpoints of the
weight interval supply the constraints.
A mixture of those constraints can certify the minimum when its optimal
counts also meet both endpoint targets. When several rows have the
same mixture marginal gain, the solver checks whether reassigning those
rows can satisfy both endpoint targets at the same minimum budget.
When the mixture bound is insufficient to decide feasibility, the
solver uses it to raise the necessary counts before searching the
remaining rows.
Faces with proportional coefficient pairs can share a subtotal.
The solver minimizes their weighted reciprocal risk at each subtotal
and searches the subtotals within the mixture bound.
For more overlapping charts with weight bounds, the solver adds a
worst admissible weight profile whenever a candidate exceeds the
target. A candidate with minimum total for the collected profiles
is globally optimal as soon as it meets the worst-case target. The
separation rounds share the exact search work allowance.
Charts with the same fitted risk profile can share one interval obtained
by adding their lower bounds and their upper bounds.
When other charts have greater or equal coefficients on every fitted
face, their available weight can reduce the upper bound of a dominated
chart. All mandatory lower weights still contribute to the risk.
For charts supported on the same two fitting faces, the solver can
accumulate optional weight bounds in coefficient order. When the
capacities share a small common denominator, it adds integer multiples
of the common probability increment and converts each sum back to an
exact probability.

When the charts fall into two proportional coefficient families, the
worst risk can be computed at the breakpoints in the total weight
assigned to the two families. Each breakpoint supplies one exact
combined profile for the integer count search. The research derivation
also covers zero-risk charts in an abstract probability box. Their
mandatory probability and any excess above the two positive
families' capacity are reserved before computing the breakpoints.
The solver can use absolute family weights when a prefix of optional capacities
cancels a large denominator in the mandatory family weight. If the optional
mass grid or its weighted moments exceed their denominator budget, the solver
retries the absolute grid with a separate limit on its leading prefix widths.
A longer guarded pass checks for cancellation at any prefix. It limits
prefix arithmetic, and its retained masses, moments, and intermediate
products share the rational payload budget used for scaled frontiers.
Shifting the feasible portion of the shorter curve to absolute weights can
keep the other curve's reflected breakpoints on its original grid. The solver
accounts for possible cancellation in the original reflections before
changing coordinates, checks the shifted grid's width, and keeps
reflected breakpoints in their source coordinates until evaluation. When
several frontier constraints tie at the fitting floors, their average
gives a necessary constraint. The common floor risk lets each knot be
summed in its original family coordinates. The solver combines these
subtotals with the fixed contributions once. A rational mass inside the
tie interval also gives a necessary constraint and can avoid forming an exact average
on several wide denominator grids. The solver can also try the exact
interval midpoint. It checks the coefficient size of each candidate
before expansion. When two original chart profiles have the same
weight in a candidate, adding their coefficients before applying the
weight can cancel factors introduced by normalization. A minimum
allocation for a candidate constraint is optimal for the box if it
satisfies every frontier constraint. A wide
factor shared by all nonzero coefficient denominators can be removed
by multiplying the coefficients and target by the same integer. If
that scaled search cannot certify the allocation, the solver retries
the chart-family certificate in the original units, where probability
weights can cancel coefficient denominators.

When charts assign identical coefficients to their shared fitting faces
and have disjoint private blocks with identical coefficients and floors,
equal weight intervals permit another exact reduction. For a fixed
common subtotal, private subtotals differ by at most one. The solver
bisects each residue class of the common subtotal using the minimum
reciprocal risk within each block.

Budget certificates for overlapping charts
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For unrestricted evaluation probabilities, the largest individual
chart score determines feasibility. When the charts share a common
block and their remaining fitted blocks are disjoint, fix the common
subtotal and invert each private block against the remaining risk
target. This works whenever the coefficients on each block are
proportional across its charts, even if different charts scale the
common and private parts independently. A chart using only the
common block must share the same common coefficient direction.
For unrestricted weights, its largest coefficient scale imposes
a lower bound on the common subtotal.

Linearly interpolating the exact minimum risk within each block makes
each real private subtotal requirement convex in the common subtotal.
Minimize their sum plus the common subtotal over integer common
subtotals, then round the private subtotals up. The ceiling of the
relaxed minimum is a lower bound. When at least one private block
is present, the exact integer budget exceeds it by at most one fewer
than the number of private blocks. The gap is zero without private
blocks. Unused fitting
faces keep their row floors, which contribute the same constant to
both budgets. An exact search need only check the first common
subtotal and the subtotals where an integer private requirement
drops.

A block whose charts have zero common coefficient contributes its
exact integer requirement to the convex lower bound. The rounding
gap is at most one less than the number of private blocks with any
positive common coefficient, or zero if there are none. A block
with a positive common coefficient can still have a constant
fractional requirement when a private-only chart is binding.

The private-rounding bound also holds with interval-constrained weights.
Use the physical row floor for the common subtotal and keep
common-only charts in the robust risk constraint. At a fixed
integer common subtotal, relax the private subtotals to real
values and impose the full constraint. The resulting
minimum total is convex in the common subtotal. With at least one
private block, rounding up a relaxed optimum adds fewer rows than
there are private blocks. The integer gap can reach one fewer than
the number of private blocks with strictly capped probabilities. The
gap is zero for common-only charts.

At a fixed common subtotal and finite row cap, a linear program
describes the capped-weight relaxation. Use the affine lines
through consecutive integer risk points to describe each block
risk's epigraph. A block with a single permitted subtotal contributes
its fixed risk. One shared threshold
and a slack variable per chart describe the worst probability box,
so the program needs one set of chart constraints regardless of how
many extreme probability vectors the box has. Common-only charts
contribute constant scores at the fixed common subtotal.

With rational coefficients, probability bounds, and target, finite
subtotal and score bounds allow an exact lower certificate from
numerical linear-program multipliers. Write each inequality with
a residual that is nonpositive at feasible points. Add those
residuals to the objective with nonnegative multipliers and
minimize the affine expression over the variable bounds. Evaluating
the result with rational arithmetic gives a lower bound at the fixed
common subtotal.

Use the same variable bounds and private secant constraints across
candidate common subtotals. Each certified lower bound is then
a constant plus a nonnegative multiple of the common-block risk
and a positive multiple of the common subtotal. Taking the
pointwise maximum of several certificates preserves convexity
and gives a lower bound for the capped problem by a one-dimensional
integer search. For an uncapped integer bound, take the smaller
of its ceiling and the integer cap plus one.

Using a zero objective gives a feasibility certificate. Each
multiplier restricts feasible common subtotals to a convex sublevel
interval. Intersecting these intervals can rule out whole ranges
of candidate common row counts.

A fixed integer row cap also permits exact feasibility checks.
For a private subtotal with current bounds :math:`\ell_i,u_i`,
choose an integer :math:`\ell_i\leq m<u_i` and split at
:math:`n_i\leq m` and :math:`n_i\geq m+1`.
A failed target at the coordinatewise upper limits or a rational
certificate can discard a range. At a singleton, check both the
total row cap and the exact chart risks. This gives a finite
verification procedure even when the rounded relaxation leaves a gap.

With the common subtotal fixed, the private cap can strengthen the
upper-corner test. Fix a worst feasible chart weight vector at the
upper corner. A branch is infeasible if its lower limits already
exceed the cap. Use zero deficit if the upper limits fit, and use
their total minus the cap otherwise. For each private block with
room to remove rows, multiply its last backward step in risk by the
coefficient averaged with the fixed weights. Discrete convexity makes
this a lower bound on the loss per row removed from that block.
Assign the deficit to the cheapest losses first, up to each block's
available range. Adding this penalty to the upper-corner risk gives
a certified lower bound on every design in the branch.

Divide each removable row range into contiguous segments to
strengthen this certificate. At the upper count of each segment,
compute the increase in risk from removing one row. Use that
charge for up to the segment width. Assign the required deficit in
increasing order of these charges. Every refinement raises or preserves the bound at
the same chart weights. With singleton segments, the sorted
marginals give the exact minimum at those fixed weights.

Any feasible weights give a valid bound when both the corner risk
and the segment charges use those same weights. For two charts,
the certificate is affine in the first chart's weight between
intersections of the segment rates. Checking those intersections
and the endpoints of the admissible weight interval gives the
strongest such certificate. An interior weight can improve the
bound even when a single chart has the worst score at the upper
corner.

For any number of charts, a linear program can propose the
weights. Introduce a threshold for the last segment used by the
greedy deficit assignment. Maximize the weighted corner risk plus
the deficit times that threshold, less each segment's width times
the positive part of the threshold minus its weighted rate. The
positive parts use linear slack constraints. With rational probability
bounds, corner scores, and marginal risks, an exact rejection test
can use rational weights that satisfy the bounds and sum to one.
Evaluate the greedy certificate with those weights.

With singleton segments and optimized weights, the bound equals
the minimum over interpolated private counts of the maximum weighted
risk over the probability box. The private box and row cap remain
in force. Linear-programming duality exchanges the choice of
weights and the allocation of missing rows. Within each
block, using the earliest removals first weakly reduces every chart
risk, so a fractional last removal implements the interpolation.
The interpolated minimum is a lower bound for integer designs.

Tree and cycle budget certificates
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A theoretical budget certificate applies to a tree of disjoint fitting
blocks when each chart uses one block or the endpoints of an edge.
Under unrestricted weights and proportional directions within
each block, fixing a parent's subtotal imposes a minimum subtotal
on each child. A child can still benefit from taking more rows to
serve its own children. The minimum over its allowed subtotals
therefore uses a suffix minimum of the subtree budget. Computing
those minima from the leaves to the root gives the exact budget
within a finite row cap. Within each suffix, retain its first
feasible subtotal and each later subtotal where the children's
contribution drops.

For a connected tree with at least three blocks and a chart
using both endpoints of every edge, memberships identify the
blocks when the common directions have positive entries.
Charts on other edges distinguish adjacent blocks, and charts
on an incident edge distinguish nonadjacent blocks. After
recovering the classes, check that every nonzero chart uses one or
two classes, that the directions are proportional within each class,
and that the two-block supports form a tree.

In the unrestricted problem, a chart meeting its target at the
fitting floors stays feasible as counts increase. With a verified
block partition, omit these charts before forming the graph of
two-block supports. Keep isolated blocks as vertices, including
those with remaining single-block constraints. If the edges form
a forest, compute the exact minimum in each component. Their sum
must fit the row cap after deducting the floors of unused fitted faces.

When deleting a set of blocks leaves a forest, fixing their
integer subtotals also gives an exact capped search. Check charts
using only fixed blocks, deduct those rows from the cap, and turn
edges to an unfixed block into single-block risk constraints.
Apply the forest recurrence and minimize over the fixed subtotals.
A single cycle only needs one fixed subtotal.

At consecutive integer thresholds with two finite suffix budgets,
increasing the lower subtotal by one raises the minimum by at most
one row. The same
design works if its subtotal is already large enough. Otherwise
one extra row preserves all chart targets. Equal endpoint budgets
therefore certify a constant interval. If the increase equals the
interval length, each intermediate step increases by one row.

Bipartite chart block certificates
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The same proportional block model admits an exact minimum-cut
certificate when the two-block supports form a bipartite graph.
This includes even cycles and bipartite graphs with several cycles.
Deduct the floors of unused fitted faces from the total cap. A block's
individual cap is the remaining total minus the other blocks' floors.
For each unary chart, raise the floor of its block to the least
subtotal meeting its target. If no such subtotal fits the individual
cap, or if the sum of the raised floors exceeds the total cap, the
design is infeasible. Recompute individual caps from the raised floors.

For a remaining pair chart, fixing the subtotal on one block
determines the minimum subtotal that the other block needs. Use
one above the other block's cap if the chart cannot meet the target
within its interval.

The required subtotal is nonincreasing. If the current requirement
is :math:`r` above the other block's floor, its next drop occurs
at the first subtotal that meets the target with the other block
fixed at :math:`r-1`. Retain the first subtotal at each drop and
the floor. Lowering any subtotal to the preceding retained value
preserves feasibility at every allowed neighboring subtotal.
This permits the cut to skip long intervals with unchanged
requirements.

For the cut, a left-block node represents reaching a subtotal
threshold. A right-block node represents staying below a threshold.
A chain of implication arcs enforces the order within each block.
On the left, direct those arcs from higher thresholds to lower
ones. On the right, direct them from lower thresholds to higher
ones. A source-side set respecting the chains encodes one subtotal
per block.

The chart arcs enforce that failing a right-side requirement at
a given left subtotal forces the left subtotal to increase.
A requirement above the right cap has an always-true premise, so
its arc starts at the source. The consequence is reaching the
next retained left subtotal. If there is no retained successor,
its arc ends at the sink, even when the last retained subtotal
lies below the cap. A right requirement at or below the floor
needs no arc.
Give each implication arc more capacity than the sum of the
objective arcs. A minimum cut crossing an implication certifies
infeasibility. Otherwise, the objective arcs charge the differences
between adjacent retained subtotals, so the cut minimizes total rows.
Its decoded total must fit the original cap after deducting the
floors of unused fitted faces.

The blocks can also be identified from the chart coefficients.
For each active face, take its column of coefficients across all
charts and divide by the first positive entry. Faces with identical
normalized columns belong to one block. Each original column then
equals the common column of chart scales times a direction
coefficient. All-zero columns keep their fitting floors.

If any valid proportional partition has bipartite pair supports,
this grouping has them as well. Any two different blocks that
merge have exactly the same chart memberships. Since each of
those charts can use at most two blocks, the merged blocks can
only be the endpoints of an isolated edge. Their charts become
single-block constraints, and the other components stay bipartite.

For the cover reductions below, build the edge set only from
pair charts that still fail after all unary constraints have
raised the floors. When each of those charts meets its target
by adding one row to either block, it requires an extra row on
one of its endpoints. A minimum vertex cover on this remaining
edge set gives the least additional budget. For a bipartite
graph, maximum matching gives the cover size.

More generally, suppose that either block can meet a pair chart's
target on its own. Let :math:`d_i,d_j` be the least respective
increments from the floors that suffice. The chart requires
one of these two increments exactly when the smaller increment
is one row. If both exceed one row, the allocation with increments
:math:`d_i-1,d_j-1` already meets the target because the first
:math:`d_i-1` and :math:`d_j-1` rows each yield at least half
the required risk decrease by diminishing marginal gains.
If every chart is equivalent to the disjunction that either
block reaches its solo threshold, and each block has the same
threshold on all incident charts, a weighted vertex cover
minimizes total extra rows. The cover weights are the increments
to those thresholds.

For these exact disjunctions on a bipartite graph, different chart
thresholds can also share one block. Retain its floor and each
available subtotal threshold.
Each pair chart adds one implication from the right subtotal being
below its threshold to the left subtotal reaching its threshold.
A threshold above an individual cap forces the other block to meet
its alternative.

With disjoint proportional blocks and unrestricted weights,
suppose both solo increments are two rows on every binding pair
chart. Each chart then imposes :math:`x_i+x_j\geq2` on the two
increments. One row on each block suffices by diminishing
marginal gains. Make a left and right copy of each block. Each
original edge gives two edges, one from each endpoint's left
copy to the other's right copy. A minimum vertex cover in this
doubled bipartite graph gives the smallest total increment.
Count the selected copies of each block to recover its increment.
This certificate also applies when the original graph has odd cycles.


When each pair constraint reduces to a sum of integer increments,
the demands may also vary by edge. If an edge needs :math:`2d`
rows, impose demand :math:`d` on each of its two doubled edges.
The doubled linear program has an integer optimum. Summing the
two variables for each block recovers an exact integer budget.

For a common odd demand :math:`2t+1`, the budget above the
floors is :math:`t` times the two-row cover budget plus a
minimum vertex-cover size of the original graph. To decompose
a feasible allocation, subtract a row from every block already
receiving at least :math:`t+1` rows. Those blocks cover every
edge, and what remains meets demand :math:`2t` everywhere.

A perfect matching can certify a cover on half the active blocks.
For a common odd demand :math:`2t+1`, give :math:`t+1` increments
to each cover block and :math:`t` to every other active block.
The cover makes this allocation feasible. A matching across the
two sides certifies its budget because each matched edge requires
:math:`2t+1` increments. The solver reserves reconstruction work
before attempting the matching. See the
`subdivided-center construction <https://github.com/NaokiHamada/simploidal-asymptotic-risk/pull/164>`__.

For a cover with fewer than half the active blocks, the solver
can verify a matching that pairs every cover block with a distinct
block in its complement. Giving each cover block :math:`2t+1`
increments meets every demand and attains the matching bound.
See the
`crossing-matching certificate <https://github.com/NaokiHamada/simploidal-asymptotic-risk/pull/167>`__.

A matching also gives a lower bound when the solver verifies
its endpoints directly. A 2-SAT test selects exactly one endpoint
of each matched edge, fixes unmatched blocks at zero, and covers
every demand edge. Giving the full common demand to each selected
block attains the matching bound. See the
`odd-demand endpoint proof <https://github.com/NaokiHamada/simploidal-asymptotic-risk/pull/168>`__.


At fixed pair floors, find the first combined increment
whose endpoint splits both meet the target. All splits at
that total pass by discrete convexity. Check the preceding
total at its minimum-risk split. If that split fails, the
chart imposes a lower bound on the sum of the two increments.
The two searches take logarithmically many risk evaluations
in the row allowance.

At unit row prices, a private pair of blocks can be removed
when its only edges join the pair to each other and to one
common core block. Let :math:`p` be the demand inside the
pair and :math:`a,b` its demands to the core block. At core
increment :math:`k`, the pair requires
:math:`\max(p,(a-k)_+ +(b-k)_+)` rows. Raising the core
floor to the first count where the private cost is :math:`p`
preserves the optimum. Before this threshold, a unit at the
core block saves at least one private row.

On a bipartite residual core, a feasible allocation supported
on a cover attains the matching bound when every selected block
can be paired with a distinct block across the cover along an
edge whose demand equals the selected block's increment.
The solver reserves reconstruction work for the private and
core blocks. See the
`private-component floor reduction <https://github.com/NaokiHamada/simploidal-asymptotic-risk/pull/170>`__.

For a bipartite core where a matching certificate does not
apply, the solver can use a direct threshold cut within the
remaining work allowance. Each block needs thresholds only
up to its largest incident residual demand. If the unscaled
cut exceeds the allowance, dividing all demands by a common
factor can reduce both the threshold count and the work bound.
Bipartite incidence integrality ensures that multiplying the
resulting increments by the same factor gives an exact
integer minimum. See the
`direct threshold cut bound <https://github.com/NaokiHamada/simploidal-asymptotic-risk/pull/173>`__.

When neither joint cut fits, the shifted residual may still admit
separate cuts. This applies when the connected original demand graph
splits after applying the floors and at least one residual component
contains a cycle. Each component can use its own common factor. The
solver certifies the combined work from scalar component sizes before
building any residual cut graph.
See the
`componentwise normalization proof <https://github.com/NaokiHamada/simploidal-asymptotic-risk/pull/174>`__.

A connected residual core containing an odd cycle can use a doubled
cut when its demands have an even common divisor. The solver bounds
the normalized cut work before building the graph, divides the
demands by that factor, and solves the bipartite double. Adding the
two counts for each block and multiplying by half the factor gives
integer counts attaining the real lower bound.
See the
`even-scale doubled cut proof <https://github.com/NaokiHamada/simploidal-asymptotic-risk/pull/176>`__.

When the cut bounds exceed the allowance, a bipartite residual
can also be solved by a rectangular assignment. The solver puts
the smaller shore of each component on the row side and gives
missing edges weight zero. The assignment's integral dual
potentials give nonnegative increments attaining the minimum.
The work bound depends on the two shore sizes and is checked
before constructing the compact assignment inputs.
See the
`rectangular demand assignment proof <https://github.com/NaokiHamada/simploidal-asymptotic-risk/pull/178>`__.


A bipartite residual component can also use a matching certificate
when every block has the same maximum incident demand and the edges
at that demand give each block the same positive degree. Those edges
have a perfect matching. Assigning the maximum to one shore then
attains the matching lower bound. The solver uses this certificate
within the available shared pricing credit and reconstruction reserve.

A single private pair can rule out the original maximum-label
certificate. If its private demand satisfies :math:`p<\max(a,b)`,
the private edge cannot be tight. If both root demands exceed
:math:`p`, the two private blocks need their common root to match.
Otherwise the weaker private block has no tight edge. See the
`regular residual matching proof <https://github.com/NaokiHamada/simploidal-asymptotic-risk/pull/204>`__.

For a private three-edge path with demands :math:`a,b,c` in
order, the two inner blocks can be eliminated when their row
prices are one. The port floors are :math:`(a-b)_+` and
:math:`(c-b)_+`, and the ordinary replacement edge has demand
:math:`(a+c-b)_+` with private constant :math:`b`. The solver requires the
cubic graph of path replacement edges to be bipartite before any
zero-demand folded edges are removed. The floors must also meet
the one ordinary port edge. Once the work
bound fits, the solver uses a reserved cut budget and reconstructs
the private counts. See the
`varying-demand path proof <https://github.com/NaokiHamada/simploidal-asymptotic-risk/pull/197>`__.


For mixed integer demands, a half-integral optimum of the real
relaxation also gives a rounding certificate. Start with each
block's floor in that optimum. Round up a minimum vertex cover
of the tight edges between fractional blocks. This attains the
exact integer budget. A matching on the doubled graph with
weight equal to twice the real objective certifies the
half-integral optimum. Give each doubled edge the full demand
of its original edge as its matching weight.


If a connected tight graph has bipartite, clique, cycle, or split
blocks, a rooted block tree can compute the minimum cover. Each
attachment has two states, according to whether its row count is
rounded up. A split block partitions into a clique and an independent
set. After each attachment decision, the residual independent set
can either use the independent side or use one clique vertex together
with its nonneighbors on the independent side. The complement of a
largest such set gives the local cover. The solver checks the work
allowance before starting this block calculation. See the
`split-block proof <https://github.com/NaokiHamada/simploidal-asymptotic-risk/pull/148>`__.

The same calculation also admits a block that becomes bipartite after
deleting one vertex. If that vertex remains after the attachment decision
and forced selections, try both including it and excluding it from the
cover. Excluding it forces its remaining neighbors into the cover. Each
case leaves a bipartite cover, and the solver reserves work for both cases
before starting. See the
`block-local deletion proof <https://github.com/NaokiHamada/simploidal-asymptotic-risk/pull/151>`__.

If a block-cover plan is unavailable for a connected tight graph
from an optimal half-integral allocation, the solver can use its
work allowance to test a maximum-degree vertex. If deleting it leaves
a bipartite graph, take that vertex and the smaller color class of
each remaining component. The optimal fractional allocation gives
a lower bound that certifies this cover. See the
`single-deletion proof <https://github.com/NaokiHamada/simploidal-asymptotic-risk/pull/155>`__.

If the first coloring fails, the solver can search for a different
single deletion when the remaining allowance covers recognition and
another coloring. A valid deletion may have lower degree than the
first candidate, as in the
`higher-degree example <https://github.com/NaokiHamada/simploidal-asymptotic-risk/pull/158>`__.

For an odd-order tight component at unit prices, the solver can also
test deleting the two highest-degree vertices. It keeps the resulting
cover only when the two deleted vertices and the smaller color classes
reach the rounded fractional lower bound. See the
`two-deletion proof <https://github.com/NaokiHamada/simploidal-asymptotic-risk/pull/159>`__.

If this coloring fails and the work allowance permits another trial,
the solver can also delete the third highest-degree vertex. It accepts
the cover only if it reaches the rounded fractional lower bound. When a
completed recognition scan has ruled out every single deletion, a
tighter bound for that scan can leave room for the third trial while
preserving the work reserved for reconstructing the face counts. See the
`third-coloring work bound <https://github.com/NaokiHamada/simploidal-asymptotic-risk/pull/163>`__.

When private two-terminal components have complete tripartite
interiors of sizes two, two, and one, their rounding costs are
three selected blocks plus one if neither port is selected.
Each port is joined to an entire different size-two group.
Selecting a port costs one, so requiring a selected port for
each component preserves the optimum. A matching solves the
resulting cover when the graph of surviving blocks and added
port edges is bipartite. The solver reserves work for the
matching and reconstructs the selected private blocks.
See the two-port example in the
`positive penalty hardening proof <https://github.com/NaokiHamada/simploidal-asymptotic-risk/pull/194>`__.

The same reduction admits private interiors with group sizes
three, three, and two. Their private cost is five plus one
if neither port is selected, so the ordinary port edge and
matching argument still apply. See the
`weighted tripartite formula <https://github.com/NaokiHamada/simploidal-asymptotic-risk/pull/196>`__.

A private degree-two block in a unit-price tight cover costs
one unless both ports are selected. Selecting a missing port
in a mixed state saves the private block, so each recognized
pair can share a single selection in the reduced graph. An
edge inside a pair forces its selection. The solver uses a
matching when the remaining graph is bipartite and reconstructs
the private blocks from the selected pairs.
See the
`equality quotient proof <https://github.com/NaokiHamada/simploidal-asymptotic-risk/pull/198>`__.

A private hub with three two-edge arms gives a similar
reduction when the three ports of each hub form disjoint
groups. The solver can give all three ports the same
selection and represent them by one unit-price vertex.
It applies the reduction when an edge within a group forces
at least one group, and when the graph of the unforced groups
is bipartite. It then recovers each hub and its arm vertices
from the selected groups.
See the
`three-port hub proof <https://github.com/NaokiHamada/simploidal-asymptotic-risk/pull/199>`__.

The same reduction also applies when the private component consists
of two four-cycles. The two ports attach to adjacent vertices of
the first cycle. One vertex of the second cycle joins both
attachment vertices. The private cost is four selected blocks plus
one if neither port is selected. The solver adds the ordinary port
edge and reconstructs both squares from the selected port state.
See the
`two-square reduction proof <https://github.com/NaokiHamada/simploidal-asymptotic-risk/pull/216>`__.

Exact robust allocation can now reduce a private six-cycle with a four-cycle
guard in a connected tight graph. The two ports attach to adjacent vertices of
the six-cycle, and one vertex of the guard joins both attachment vertices.
When the reduced core is bipartite and the matching and recovery work fits
the budget, the solver recovers the private rows from alternating cycle
covers. For example, a graph with 41 such pieces is feasible with 738
additional rows (4,674 total) and infeasible at 737. Relabeling preserves the
reduction and its exact cover size. The preceding bounded search can reach its
work limit before the reduction is invoked.
See the
`coupled even-cycle proof <https://github.com/NaokiHamada/simploidal-asymptotic-risk/pull/218>`__.

The reduction also works with a main four-cycle and an
auxiliary six-cycle. The ports attach to adjacent vertices
of the four-cycle, and one vertex of the six-cycle joins
both attachment vertices. The solver selects the alternating
cover of the six-cycle that contains the joining vertex,
then recovers the four-cycle cover from the selected ports.
The augmented core must be bipartite, and the recognition,
matching, and recovery work must fit the existing allowance.

Both the main and auxiliary cycles can have six vertices.
For example, 36 such pieces give an exact design of 4,788
rows with 756 additions. An allowance of 755 additional
rows is infeasible.

A connected tight graph can use the exact two-terminal matching reduction with
both five-vertex and eight-vertex tripartite pieces. Each piece keeps its own
private recovery rule. The mixed reduction requires a bipartite augmented core
whose original vertices have degree at least seven, and the recognition,
matching, and recovery work must fit the existing limits. For example, with
15 smaller and 20 larger pieces, the solver returns 2,925 total rows with an
allowance of 485 additional rows and proves infeasibility at 484.
See the
`exact mixed tripartite cover proof <https://github.com/NaokiHamada/simploidal-asymptotic-risk/pull/223>`__.


The solver can also solve a connected tight graph by conditioning
on a small complete bipartite boundary. It takes the vertices of
degree greater than four as the boundary, which must induce a
complete bipartite graph. The table-based route handles boundaries
with at most 26 vertices. The private
vertices have degrees three or four, with both degrees present,
and each private component has at most four vertices. For each
boundary choice, the solver uses independent cover tables for the
remaining components. It checks the full solve and row reconstruction
work before using the tables. When rescanning the tables for every
boundary choice exceeds the work budget, the solver can visit the
choices in Gray order and update only the private vertices adjacent
to the boundary vertex whose selection changed. In the
20-boundary-vertex example with private triangles and
four-vertex cliques, 153 additional rows give a design
with 873 rows, and 152 additional rows are infeasible.
See the
`boundary-conditioned cover proof <https://github.com/NaokiHamada/simploidal-asymptotic-risk/pull/237>`__.

For boundaries with 27 to 32 vertices, a private component must be a
triangle or four-clique, with exactly one boundary neighbor per vertex.
For each choice of a full boundary shore, the solver compares a hitting
set on the other shore with a lower bound from disjoint port sets.
It uses the cover when both bounds agree and the work reserve fits.
In the 32-boundary-vertex example, 245 additional rows yield 1,397
rows in total, and 244 additional rows are infeasible. See the
`clique port hitting-set proof <https://github.com/NaokiHamada/simploidal-asymptotic-risk/pull/239>`__.


At the first unresolved component of a disconnected tight graph, the
solver can plan covers for that component and all those that follow.
It starts those plans only if their combined work bound leaves enough
work to reconstruct the individual face counts. See the
`disconnected rounding proof <https://github.com/NaokiHamada/simploidal-asymptotic-risk/pull/153>`__.


If all positive demands share a common factor, divide them
by it before constructing the doubled cut. Multiply the
resulting half-integral block totals by the factor before
rounding tight edges. For a uniform demand, this needs only
thresholds zero and one in the doubled graph, regardless of
the size of the demand.


When the reduced demands would still require many thresholds,
the doubled relaxation can instead be solved by a weighted
assignment. Complete the two copies with zero-weight edges.
The assignment's dual values recover a half-integral cover
whose arithmetic work depends on how many blocks are connected
by positive demands. Solve each connected component separately.
On a rooted tree component, a postorder recurrence gives the
minimum integer counts with linear work in the rooted edges.
The integer search still rounds only the tight edges between
fractional blocks.


A leaf attached by a positive demand can be removed by
adding that demand to its neighbor's count and reducing
the other demands at the neighbor. Apply this reduction
repeatedly before the weighted assignment on the remaining
cyclic component. For leaves sharing a neighbor, apply the
largest of their demands in one step. The resulting shift
meets all those leaf edges. Restoring the recorded counts
preserves the optimum.


For a simple cycle, a linear calculation gives an optimal
cover. Use alternating edge sums on an odd cycle and a
maximum-weight matching on an even cycle. Applying this
calculation to doubled demands gives the half-integral
cover used by the subsequent integer rounding.


The same idea applies to a cactus, whose blocks are bridges
or simple cycles. Root the blocks at their attachments. A child
bridge contributes one threshold to its parent and a child cycle
contributes at most two. Raising an attachment count to its largest
threshold cannot increase the cost, so the solver can propagate
that floor towards the root and restore the counts on the way back.


For internally disjoint paths connecting a pair of shared
blocks, fixing their two counts also leaves independent paths.
Each path's minimum interior count is the maximum of up to
four affine costs from the terminal-edge choices. The largest
threshold gives an optimal second count for any fixed first
count. The remaining discrete convex search gives the exact
half-integral cover on doubled demands. For large demands,
the search uses at most two breakpoints per path and checks
the integers beside the crossings of at most three lines
inside the last interval.


If one block meets every cycle, fixing its count gives floors
on its neighbors and leaves a forest. A pass from the leaves
to the roots minimizes the remaining counts for those floors.
The solver checks at most two candidate blocks in the
leafless graph and searches the count of a block that
passes the forest test.


A feasible subtotal vector from the interpolated risk model
also defines an exact rounding problem in its adjacent integer
intervals. Some charts force one or both blocks to increase.
Other charts can be met by increasing either block and give
a vertex-cover edge. Remove edges covered by forced increases
and solve the remaining cover. If the starting vector minimizes
the relaxation and the rounded total reaches its ceiling,
the rounded allocation is globally optimal.

For related capacity planning, consider rational transport with
equal row and column margins at each vertex and at most one
offered paid capacity per diagonal. If deleting a fixed number of
vertices leaves components with a fixed bound on positive-fee
opening sites, the monograph gives a polynomial time approximation
scheme for the fees and an exact feasibility check. See the
`small-separator proof <https://github.com/NaokiHamada/simploidal-asymptotic-risk/pull/233>`__.
With one shared vertex and the same bound on positive-fee sites per
component, symmetric capacities and equal clone margins admit a fully
polynomial scheme. See the
`one-hub interval proof <https://github.com/NaokiHamada/simploidal-asymptotic-risk/pull/234>`__.

When the undirected support of the off-diagonal arcs is a forest,
the row and column margins and opposite capacities may differ.
Each tree edge cut fixes its signed net flow. Reserving that flow
leaves equal residual margins and symmetric loads bounded by the
smaller remaining capacity in the two directions. With at most one
paid diagonal enlargement per vertex, the reduction gives exact
feasibility and uniform-fee optimization, and a fully polynomial
approximation scheme for nonnegative rational fees. See the
`directed forest proof <https://github.com/NaokiHamada/simploidal-asymptotic-risk/pull/257>`__.

With one cycle, the signed net on one cycle edge determines the
other cycle nets. Capped budget tables for attached trees give
feasible parameter intervals when the cycle edges are one-way.
When runs of bidirectional cycle edges have bounded length and
there is a one-way edge, small rational linear programs give the
corresponding intervals for those blocks. See the
`directed unicyclic proof <https://github.com/NaokiHamada/simploidal-asymptotic-risk/pull/259>`__.
The same capacity planning problem admits a fully polynomial
approximation scheme when the support's cycle rank and the
bidirectional block sizes in its 2-core are both bounded. See the
`bounded reciprocal core proof <https://github.com/NaokiHamada/simploidal-asymptotic-risk/pull/260>`__.

With integer clone margins, finite integer arc capacities, and integer
caps in every allowed diagonal mode, consider the signed net flows on
the edges outside a spanning forest. The projection of all real feasible
transports onto these coordinates can have several connected components
under one opening budget. When the capacities in opposite directions
are equal and the cycles are edge-disjoint, the number of regions is
bounded by the product of the integer grid sizes of the individual
cycles. The bound extends to general reciprocal supports by working
block by block, and to unequal opposite capacities by summing the
reciprocal grid sizes over directional excess choices. See the
`multicycle component bounds <https://github.com/NaokiHamada/simploidal-asymptotic-risk/pull/264>`__.

The monograph also gives two capacity reductions that preserve every
feasible diagonal mode. In a weakly connected component of the graph
of strongly connected components, one-way arcs between the components
can be deleted if each strong component has zero summed row-minus-column
margin. Within a bipartite block with zero block-local divergence at
each vertex, both directions can use the smaller capacities when the
tighter direction is consistent across the bipartition. See the
`directed preprocessing proof <https://github.com/NaokiHamada/simploidal-asymptotic-risk/pull/258>`__.

For integer transport on any support, suppose the two directions of
each edge have equal capacity and the row and column margins agree
at each vertex. If the diagonal capacity levels are integral and
each paid level exceeds the closed level by at most two units after
clipping both levels to the margin, capacitated matching minimizes
nonnegative rational opening fees.
An ordinary transportation flow with the chosen levels recovers an
integer transport. Allowing three units makes the budget decision
strongly NP-complete even on symmetric hub--leaf graphs with unit fees.
See the `two-unit matching threshold <https://github.com/NaokiHamada/simploidal-asymptotic-risk/pull/252>`__.

For the exact row-budget checks above, feasibility means that the
charted risks meet their targets with the available rows.

For interval-constrained chart probabilities, check an allocation against
the worst risk over the whole probability box. Giving a block its optional
row lowers every chart risk that uses it. Thus any failed subset of row
increases excludes all its own subsets. Each feasible allocation must
include an increase outside that failed subset. A failed subset that
becomes feasible whenever one more block is increased gives the strongest
constraint of this form for that subset.

A minimum hitting set of recorded constraints gives a lower bound on the
number of increases in the cell. If that set also meets the worst-risk
target, it attains the bound. Otherwise a failed superset gives a new
constraint. If a feasible witness attains the bound, its optimality
certificate extends from its own worst risk up to the smallest worst
risk of the recorded failed subsets, excluding that upper endpoint.
With no recorded failures, the interval has no upper endpoint.

A probability vector that witnesses a failure also bounds how many
blocks must be increased outside that failed subset. Weight the risk
decrease at each available block by the chart probabilities. The
shortest prefix of the largest weighted decreases that covers the
risk excess gives a lower bound on the number of additional rows.
If the failed subset is empty and the prefix also meets the target
over the whole probability box, it attains the minimum in the cell.


For a fixed allowance of :math:`k` rows, each probability vector
in the box gives a lower bound on the best worst-case risk. Take
the baseline risk at that probability and subtract the sum of
the :math:`k` largest weighted decreases. Maximizing this bound
over the probability box gives the exact risk for the relaxation
with fractional row increases between zero and one. If an integer
selection attains the bound over the full box, it is optimal within
the allowance.

With two charts, the first chart's probability ranges over an
interval and every weighted decrease is affine in that probability.
Evaluating the probability endpoints and the crossings between
weighted decreases therefore suffices to compute the bound.
The integer problem can still require more rows. With unrestricted
probabilities on :math:`m` charts, each having baseline risk two
and a private unit decrease, a fractional allowance of one meets
target :math:`2-1/m`. An integer allocation needs an increase in
every chart to meet that target.


To certify equality with the relaxation, select the largest
weighted decreases at a maximizing probability. When gains
tie at the last selected row, choose among those tied blocks
by comparing the two remaining chart risks. At an interior
probability the risks must be equal. At the left endpoint the
first chart's risk must be at most the second's. At the right
endpoint it must be at least the second's. For a singleton
probability interval, every choice among the tied blocks
attains the bound. An interior tie can require an exact
subset-sum calculation.

An exact search at fixed allowance can also work directly
with the two endpoint gains. For each count of selected
rows, retain one representative per distinct gain pair.
Discard a pair if another has at least as much gain at both
endpoints and strictly more at one. Adding the same later
rows preserves that comparison, so the discarded pairs
are never needed to compute the best worst-case risk. Rows
with identical gains at both endpoints are interchangeable
in this search, so it suffices to record how many are chosen.
Keeping each row count through the search gives the exact
worst-risk curve. Its first value that meets a target gives
the minimum row allowance within the curve.

With three charts, the feasible probabilities form a polygon,
segment, or point in the unit-sum plane. Its at most six vertices
are obtained by fixing two probabilities at their bounds and
solving for the third. Each allocation's worst risk is the
largest of its risks at those vertices. The same fixed-count
search can therefore compare vectors of gains at the vertices.
Keep one representative of identical vectors. A vector that has at
least as much gain at every vertex can replace a distinct dominated
vector under every remaining choice of rows.



At a fixed row count, one probability vertex can also be
redundant across every selection. Subtract the sum of the
smallest row-gain differences at that count from the floor
risk difference between two vertices. This gives the largest
possible risk difference between them. If it is at most zero,
the first vertex can be dropped from the worst-risk maximum.

Keeping the exact search state at every selected row count
also gives the three-chart budget curve in one pass. A vertex
can be dropped for the whole curve if the worst risk difference
across all counts up to the allowance is at most zero. In that
comparison, sum only the smallest negative gain differences,
up to the allowance.

For three charts, the fractional bound can peak inside the
probability polygon. Subdivide the polygon by the lines where two
weighted row gains are equal. The sum of the largest gains for the
chosen allowance is affine on each region, so the maximum of the
lower bound occurs at a vertex of this subdivision. Evaluating the
intersections of gain-tie lines with each other and with the
probability bounds, along with the original polygon vertices,
gives the exact fractional bound. Its difference from the exact
integer optimum measures the effect of requiring whole rows in
the cell.


Only ties between selected and unselected gains can bound a
region where the selected rows give the largest gains. At an
interior vertex of such a region, the active ties share the
cutoff value. Two independent ties that share one row are
therefore enough. The candidate enumeration can use just
probability-box vertices, gain ties on box boundaries, and
intersections where three gains coincide.

At any maximizing probability, an integer selection attaining the
fractional bound must take every row whose weighted gain is
strictly above the cutoff. It can choose the remaining rows
among those tied at the cutoff. Subtract the gains of the
already selected rows from the baseline risk at every probability
vertex and subtract their count from the row allowance. The
three-chart vertex search on the tied rows then decides whether the
reduced cell can attain the fractional bound.


The same reasoning applies with more charts. First fix any
probabilities that are constant on the box. At a maximizing
vertex of a region with the same largest gains, fix the
probabilities at active bounds. If some degrees of freedom
remain, equalities to a single cutoff gain supply the other
independent constraints. Testing these finite systems gives
the exact fractional bound, with more candidates as the number
of varying probabilities increases.


Deterministic interior designs
------------------------------

Combine ``allocation="finite"`` with ``method="lattice"`` to give every
face an interior interpolation lattice. For a simplex factor of degree
:math:`D` on a face with :math:`k` vertices, the points have barycentric
coordinates :math:`(\beta+\mathbf 1)/D`, where :math:`\beta` ranges over
the nonnegative integer tuples of sum :math:`D-k`. The lattice of a product
face is the product of the factor lattices. Each face receives one full
set of nodes before any repeats, and extra rows cycle through those nodes
in a fixed order.

Dividing each proper Bernstein basis function by the product of its
barycentric coordinates leaves a basis of degree :math:`D-k`, up to
column scaling. An affine change of variables maps the interior nodes to
the usual interpolation lattice for that degree. Thus the proper-control
design has full rank in exact arithmetic at the minimum budget. Check the
finite-sample risk to assess conditioning for the chosen degree and domain.
The full proof and the exact risk formula for repeats are in the
`finite-design chapter <https://github.com/NaokiHamada/simploidal-asymptotic-risk/blob/main/docs/advanced/finite_design_risk.rst>`__.

In the cubic simplex example, the lattice gives normalized conditional
risk :math:`2557/8400` with 64 rows.

.. testcode::

    from torch_bsf import BezierSpace
    from torch_bsf.sampling import sample_skeleton, skeleton_finite_sample_risk

    space = BezierSpace.simplex(4, degree=3)
    points = sample_skeleton(space, 64, allocation="finite", method="lattice")
    print(round(skeleton_finite_sample_risk(space, points), 6))

.. testoutput::

    0.304405

For the same fixed lattice, ``allocation="exact"`` optimizes the repeat
counts using conditional risk. Let :math:`A` be the matrix of basis
values at all distinct lattice nodes, one row per node. Every node keeps
at least one observation. For node :math:`j`, the risk weight is the
:math:`j`-th diagonal of :math:`A^{-\top}G_\mu A^{-1}`. The risk is the
sum of these weights divided by their respective repeat counts, so the
same marginal reduction rule applies at the node level. For a single simplex
or simploid, exact Dirichlet moments give integer weights up to a common
scale, and weights multiply across factors. With ordinary face gluing,
the node's risk weight sums rational cardinal moments across incident
charts, including the cross moments for repeated controls in one chart.
Small collapsed spaces use rational matrix assembly. Larger assemblies
may use a float64 solve subject to dense size and conditioning limits.

.. testcode::

    from torch_bsf import BezierSpace
    from torch_bsf.sampling import sample_skeleton, skeleton_finite_sample_risk

    space = BezierSpace.simplex(4, degree=3)
    points = sample_skeleton(space, 64, allocation="exact", method="lattice")
    print(f"{skeleton_finite_sample_risk(space, points):.6f}")

.. testoutput::

    0.289940

For this example, the minimum on the fixed lattice is
:math:`4871/16800`. All five vertices retain one row, nine of the twenty
edge nodes receive two, and each of the ten triangle nodes receives
three.

Randomizing around fixed interpolation sites
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For a square reference design with known coordinates, evaluate its
cardinal functions at each proposed replacement site. At site
:math:`i`, accept the proposal when its cardinal row is within
Euclidean distance :math:`r_i` of the corresponding unit row.
With independent errors of common variance, the prediction risk
is at most :math:`(1-\varepsilon)^{-2}` times the reference
risk whenever :math:`\sum_i r_i^2\le\varepsilon^2<1`.

.. code-block:: console

   python examples/quintic_jittered_interpolation_sites.py

The example chooses six reference sites on a quintic triangle with
known boundary controls. It checks the risk bound on sampled designs
and compares the number of coordinate proposals with the local
ellipsoid approximation. Each accepted design uses six response
observations. The `companion analysis
<https://github.com/NaokiHamada/simploidal-asymptotic-risk/blob/1c1e6b2574e06e844e27c33b2bc5b3779ed916fc/docs/certified_jittered_interpolation_sites.rst>`__
derives the leading proposal cost and its curvature correction.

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

When both parameters grow, the last degree at which skeleton fitting
has strictly larger risk is asymptotic to
:math:`(\sqrt{8\log 2}-1)M^2/\log M`. In the complementary direction,
the last vertex count at which it has strictly larger risk is
asymptotic to :math:`A_*D`, with :math:`A_*\approx12.007746`.
These comparisons use the normalized risk after taking the sample-size
limit at each fixed :math:`(M,D)`. For the next terms and the risk
profiles near the two boundaries, see the research monograph's proofs
for the
`high-degree boundary <https://github.com/NaokiHamada/simploidal-asymptotic-risk/blob/a259d3aef91e3c3d4317eff5d75f78009b006147/docs/advanced/skeleton_risk_logarithmic_transition.rst>`_
and the
`large-vertex boundary <https://github.com/NaokiHamada/simploidal-asymptotic-risk/blob/a259d3aef91e3c3d4317eff5d75f78009b006147/docs/advanced/skeleton_risk_interior_saddle.rst>`_.

The research monograph contains the general coefficient formulas, closed
forms, large-degree and large-dimension results, and proofs.
`Read the PDF <https://github.com/NaokiHamada/simploidal-asymptotic-risk/releases/latest/download/asymptotic-risk.pdf>`_ or `download the TeX source <https://github.com/NaokiHamada/simploidal-asymptotic-risk/releases/latest/download/asymptotic-risk-tex.zip>`_.

Finite-sample risk for a realized design
----------------------------------------

For fixed parameter rows, :func:`~torch_bsf.sampling.skeleton_finite_sample_risk`
computes the integrated prediction risk of unweighted skeleton regression
under a correctly specified model. The function returns risk per unit of
total output noise variance, without multiplying by the number of rows.

Let :math:`A_s` be the design for the proper controls on face :math:`s`,
:math:`B_s` the design for its previously fitted controls, and
:math:`E_s` the matrix of observation errors on that face. If each
:math:`A_s` has full column rank, the control errors obey

.. math::

   \Delta C_s = A_s^+ E_s - A_s^+ B_s \Delta C_{<s}.

The first term has covariance :math:`(A_s^\top A_s)^{-1}` per unit of
scalar noise variance, independently across faces. Substitution through the
second term propagates each innovation to all later controls. If :math:`H`
is a square root factor of the resulting scalar control covariance, so that
the covariance is :math:`HH^\top`, the normalized risk is
:math:`\operatorname{tr}(G_\mu HH^\top)`. Here :math:`G_\mu` is the
integrated basis Gram matrix under the evaluation measure. For vector errors
with common covariance :math:`\Sigma`, multiply by
:math:`\operatorname{tr}(\Sigma)` to obtain total squared Euclidean risk.
On an assembled domain, each shared control has one row of :math:`H`, used
at every occurrence on incident charts.

For independent uniform rows on each active face with positive limiting
shares, the empirical face Gram matrices converge almost surely to their
population counterparts. Every proper block has a positive definite
population Gram matrix. Thus the boundary transfer blocks converge, and
the innovation covariance multiplied by the total sample size converges
to the inverse population proper Gram block divided by the face share.
The resulting conditional risk times the total sample size converges to
the existing asymptotic coefficient. Convergence after averaging over
random designs also requires control of the inverse-Gram tails.

For a quadratic curve with :math:`n_0,n_2` observations at the endpoints
and :math:`n_1` at the midpoint, uniform evaluation gives normalized risk
:math:`(2/15)(1/n_0+1/n_2+4/n_1)`. At budget 12, the best midpoint
allocation is :math:`(3,6,3)`. Rounding the asymptotic endpoint share
:math:`1/(1+\sqrt{2})` for uniform interior sampling to five endpoint
observations gives :math:`(2,7,3)` up to reflection. Using the midpoint
for both allocations gives the following conditional comparison.

.. testcode::

    from torch_bsf import BezierSpace, Points
    from torch_bsf.sampling import skeleton_finite_sample_risk

    space = BezierSpace.simplex(1, degree=2)
    for left, middle, right in [(3, 6, 3), (2, 7, 3)]:
        points = Points([[1., 0.]] * left + [[0.5, 0.5]] * middle + [[0., 1.]] * right)
        print(f"{skeleton_finite_sample_risk(space, points):.6f}")

.. testoutput::

    0.177778
    0.187302

With independent uniform interior coordinates :math:`t_i`, the
proper-control innovation alone contributes
:math:`(2/15)/\sum_i[2t_i(1-t_i)]^2`. This term has infinite expectation
for one or two interior observations. On a neighborhood of the origin the
denominator is bounded above by :math:`4\sum_i t_i^2`, and radial integration
of its reciprocal diverges in dimensions one and two. The conditional risk
is finite almost surely in both cases. For three or more interior rows the
expected risk is finite. In fact, :math:`2t(1-t)\ge\min(t,1-t)`, so the
inverse denominator is integrable on each region obtained by splitting the
coordinates at :math:`1/2`. The squared transfer coefficients from the
endpoints are also bounded by a constant times this inverse denominator by
Cauchy–Schwarz. Fixed midpoint sampling avoids this tail in the quadratic
example.

For an interval of degree :math:`D\geq2`, suppose each endpoint has a fixed
positive row count and the :math:`n` known interior coordinates are
independent uniform draws. With uniform evaluation and independent noise
of common positive total variance, the proper design has full column rank
almost surely for :math:`n\geq D-1`. In that range the :math:`q`-th moment
of the conditional risk is finite exactly when :math:`n>2q(D-1)` for
:math:`q>0`. A cubic interval therefore needs two rows for almost-sure
proper rank, five for finite mean risk, and nine for a finite second
moment. The proof is in the
`finite-design chapter <https://github.com/NaokiHamada/simploidal-asymptotic-risk/blob/main/docs/advanced/finite_design_risk.rst#inverse-moments-for-uniform-interval-designs>`__.

For independent :math:`\operatorname{Beta}(a_L,a_R)` interior draws with
:math:`a_L,a_R\geq1`, the :math:`q`-th moment conditions become
:math:`n\min(a_L,a_R)>2q(D-1)` and, for :math:`D\geq3`,
:math:`n-1>2q(D-2)`. The endpoint and evaluation conditions above still
apply. For a cubic interval, ``Beta(2, 2)`` gives finite mean risk from
four interior rows and a finite second moment from six. To evaluate such
a design, pass the sampled coordinates directly as ``Points``.

.. testcode::

    import math

    import torch

    from torch_bsf import BezierSpace, Points
    from torch_bsf.sampling import skeleton_finite_sample_risk

    space = BezierSpace.simplex(1, degree=3)
    shape = torch.tensor(2.0, dtype=torch.float64)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        t = torch.distributions.Beta(shape, shape).sample((4,))
    interior = torch.stack((1 - t, t), dim=1)
    endpoints = torch.eye(2, dtype=t.dtype)
    design = Points(torch.cat((endpoints, interior)))
    risk = skeleton_finite_sample_risk(space, design)
    assert math.isfinite(risk)

This evaluates the conditional risk at one realized design. The
`Beta sampling theorem <https://github.com/NaokiHamada/simploidal-asymptotic-risk/blob/main/docs/advanced/finite_design_risk.rst#beta-sampling-on-an-interval>`__
gives the moment thresholds over repeated designs.

Joint placement and degree selection
------------------------------------

Joint design on two quadratic triangles
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Fit a correctly specified quadratic model on two triangles sharing an
edge, with independent centered errors of common positive total variance
and equal uniform evaluation mass on the two triangles. Among full-rank
skeleton designs at a fixed total row count with known coordinates, the
prediction-risk optimum uses edge midpoints.
Midpoints minimize both the edge's own noise contribution and the
contributions transferred from its endpoints. The exact lattice
allocator therefore solves the joint placement and count problem in
this case. See the
`joint design proof <https://github.com/NaokiHamada/simploidal-asymptotic-risk/blob/main/docs/advanced/finite_design_risk.rst#joint-placement-and-counts-on-quadratic-triangles>`__.

With 27 rows, three rows per active cell and independent uniform edge
coordinates give mean normalized risk greater than :math:`11/30`.
Moving those rows to midpoints gives :math:`19/90`. Optimizing the
counts at the midpoints gives :math:`511/2700`. With uniform edge
coordinates, even the best choice of counts has mean normalized risk
greater than
:math:`3/10`.

.. testcode::

    from math import isclose

    from torch_bsf import BezierSpace, SimploidalSet
    from torch_bsf.sampling import (
        finite_skeleton_counts,
        sample_skeleton,
        sample_skeleton_with_counts,
        skeleton_finite_sample_risk,
    )

    domain = SimploidalSet()
    left = domain.add_simplex(2)
    right = domain.add_simplex(2)
    domain.identify(left.face(0, 0), right.face(0, 1))
    space = BezierSpace.on_set(domain, degree=2)

    counts = {cell: 3 for cell in finite_skeleton_counts(space, 27)}
    equal = sample_skeleton_with_counts(space, counts, method="lattice")
    optimal = sample_skeleton(space, 27, method="lattice", allocation="exact")
    assert isclose(skeleton_finite_sample_risk(space, equal), 19 / 90)
    assert isclose(skeleton_finite_sample_risk(space, optimal), 511 / 2700)

Noisy endpoint estimates on an interval
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For a degree-:math:`d` interval, use exactly :math:`d-1` interior
sites when the endpoints are exact and the interior design is optimal.
If an independent positive definite endpoint covariance dominates,
the limiting design uses :math:`d` sites. It matches the uniform
boundary transfer, while minimizing interior variance among the designs
with that transfer.

.. code-block:: console

   python examples/noisy_interval_boundary_design.py

The example builds the Jacobi quadrature nodes and masses in PyTorch.
It checks the boundary transfer matrix and the interior risk coefficient
at degrees two through ten. It scales the proper Bernstein basis by
its uniform evaluation Gram to stabilize the calculation. The coefficient is
:math:`(d-1)(1-2/((d+1)(d+2)))`, giving :math:`5/6` for degree
two and :math:`9/5` for degree three.

The research monograph gives the
`support transition and limiting design proof <https://github.com/NaokiHamada/simploidal-asymptotic-risk/blob/a37011be80f1d860967e5228fbbbce7db558fe38/docs/interval_noisy_boundary_design.rst>`_.

Randomizing sites on glued triangles
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

With independent errors of variances :math:`\sigma_i^2`, scale the
deviation of cardinal row :math:`i` in column :math:`j` by
:math:`\sigma_j/\sigma_i` before applying its distance threshold.
When proposals are restricted to a small neighborhood of the
reference site, the proposal count depends on the dimension of its
sampling face. On two glued cubic triangles, balancing the local
proposal costs assigns smaller thresholds to edge sites than to the
triangle interiors in the small-perturbation limit.

.. code-block:: console

   python examples/mixed_dimension_jitter.py

The example keeps four vertices fixed, randomizes ten edge sites and
two interior sites, and checks the heteroscedastic risk bound on the
assembled space. The `companion analysis
<https://github.com/NaokiHamada/simploidal-asymptotic-risk/blob/df05043d68a39a24b1163d102b8d4f1d4c9f1120/docs/mixed_dimension_jitter.rst>`__
derives the proposal-count asymptotic.

Choosing a degree with approximation bias
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For a fixed full-rank design under a misspecified degree, add the
integrated squared bias of the fitted prediction averaged over noise
to the variance computed from that design.
Skeleton regression propagates approximation residuals on lower faces
through the same boundary transfers used for their observation errors.

For an interval whose true mean is an affine function plus
:math:`\gamma\,2t(1-t)`, consider twelve observations with independent
centered errors of variance :math:`\sigma^2>0` and uniform evaluation.
The best degree-one design uses six observations per endpoint and has
risk :math:`\sigma^2/9+2\gamma^2/15`. The best degree-two design uses
three per endpoint and six at the midpoint, giving
:math:`8\sigma^2/45`. Degree two gives smaller risk exactly when
:math:`\gamma^2>\sigma^2/2`. The
`bias formula and degree comparison <https://github.com/NaokiHamada/simploidal-asymptotic-risk/blob/main/docs/advanced/finite_design_risk.rst#risk-with-an-approximation-residual>`__
give the full assumptions and derivation.

At other integer budgets, the best quadratic design still repeats one
interior site. The midpoint is optimal when the budget is divisible by
four, with degree threshold :math:`\gamma^2/\sigma^2>6/N`.
When the budget is two more than a multiple of four, shifting the
site from the midpoint improves on the best midpoint design.

.. code-block:: console

   python examples/quadratic_degree_budget.py

The example evaluates the certified designs at budgets six, ten, twelve,
and fourteen with the finite sample risk API. At budget six, one left
endpoint reading, two right endpoint readings, and three observations
at :math:`t\approx0.48203` give the degree-two threshold
:math:`\gamma^2/\sigma^2>1.16214`.

If endpoint counts have already been fixed, a design can instead need
two interior sites. With one reading per endpoint and ten interior
readings, the example verifies that five readings at :math:`t=0.4`
and five at :math:`t=0.6` give variance coefficient :math:`23/72`.
Ten midpoint readings give :math:`8/25` at the same counts.
The `placement and degree proof
<https://github.com/NaokiHamada/simploidal-asymptotic-risk/blob/7baaf9e2ae90393682ec9c7f5d646572ee52d231/docs/advanced/finite_design_risk.rst#degree-selection-at-an-arbitrary-interval-budget>`_
gives the general integer threshold and the fixed-endpoint phase.

Allocating geometry observations after a gap search
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A structural pilot can consume an unknown number of observations.
With a hard total budget, record when it stops and use the remaining
rows for an independently collected fitting design. This preserves
the conditional noise assumptions of
:func:`~torch_bsf.sampling.skeleton_finite_sample_risk`
when the fitting noise is independent of the pilot.

For example, a separate membership oracle can distinguish full
interval support from a gap among eight known disjoint candidates.
Under noiseless membership, the minimum search cap for a binary
error probability of at most one fifth under every hypothesis is
six queries. Choose six distinct candidates uniformly in random
order, stop at the first hit, and report a gap with probability one
fifth if all six replies indicate presence. With twelve total
queries, a fixed split leaves six for fitting. Stopping at a hit
can leave more. Fit an affine mean evaluated uniformly on the
ambient interval using fresh endpoint observations whose errors are
mutually independent, centered, and have common variance. The
conditional risk per unit of this variance is computed from the
design returned by the exact lattice allocator.

.. testcode::

    from math import isclose

    from torch_bsf import BezierSpace
    from torch_bsf.sampling import sample_skeleton, skeleton_finite_sample_risk

    space = BezierSpace.simplex(1, degree=1)

    def risk_after_search(queries):
        points = sample_skeleton(
            space, 12 - queries, method="lattice", allocation="exact"
        )
        return skeleton_finite_sample_risk(space, points)

    fixed = risk_after_search(6)
    early = (2 * fixed + sum(risk_after_search(j) for j in range(1, 7))) / 8
    assert isclose(fixed, 2 / 9)
    assert isclose(early, 43 / 240)

The mixture giving :math:`43/240` conditions on the existence of
a gap and averages over the randomized search order. Under full
support, the same search uses all six queries and the risk stays
at :math:`2/9` per unit of variance. The binary structural error
is measured separately. See the
`structural search and geometry benchmark <https://github.com/NaokiHamada/simploidal-asymptotic-risk/blob/main/docs/gap_query_design.rst>`__.

Pooling controls at a candidate seam
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Suppose two labeled affine charts have a candidate seam at a pair of
endpoints. Fix positive observation counts at both outer endpoints
and take :math:`m` fresh observations at each seam endpoint. With
independent centered errors of variance :math:`\sigma^2`, pooling
the two endpoint controls reduces integrated prediction risk exactly
when their true difference in absolute value is below
:math:`\sigma\sqrt{2/m}`. This assumes uniform evaluation on each
chart and positive chart weights. The risks tie at equality.
An independent pilot can estimate the difference and defer the
decision if its confidence interval in absolute value contains
the threshold. See the
`seam risk and pilot bounds <https://github.com/NaokiHamada/simploidal-asymptotic-risk/blob/main/docs/seam_design.rst>`__.

.. _skeleton-sampling-simploids:

Low-rank boundary covariance
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The covariance can matter through its directions as well as its scale.
Let :math:`T_*` be the boundary transfer for the three-site design
and :math:`T_0` the uniform transfer. When the covariance is supported
on :math:`\ker(T_*-T_0)`, the three sites attain the smallest interior
coefficient and the smallest boundary coefficient simultaneously.
The kernel has dimension nine among the twelve boundary controls.

.. code-block:: console

   python examples/quartic_boundary_noise_subspace.py

The example uses the alternating mode
:math:`(x_1-x_2)(x_2-x_3)(x_3-x_1)`. It checks that both
transfers send its coefficient vector to zero and that its direct
boundary contribution to the integrated risk is :math:`1/840`
per unit variance in that mode.
The `covariance-subspace proof
<https://github.com/NaokiHamada/simploidal-asymptotic-risk/blob/7baaf9e2ae90393682ec9c7f5d646572ee52d231/docs/advanced/finite_design_risk.rst#boundary-covariance-supported-on-a-proper-subspace>`_
characterizes every covariance direction with this property.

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

Fixed boundary transfer with one proper control
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For a simplex whose degree equals its number of barycentric coordinates,
the fit has one proper control. If the independent boundary fit is noisy,
one design goal is to reproduce the boundary transfer of uniform interior
sampling while reducing the interior variance.

.. code-block:: console

   python examples/single_control_boundary_transfer.py

The replay checks the complete transfer with the PyTorch-BSF basis and
the uniform Gram matrix. The optimum interior coefficients are :math:`5/6`
on the quadratic interval and :math:`7/10` on the cubic triangle under
the transfer constraint. The quartic tetrahedron example uses 46 sites
and gives coefficient 0.660862037, within 0.5 percent of the global optimum
under the same constraint. The coefficient for a uniform probability
design is one in all three cases.
The `transfer-matching chapter
<https://github.com/NaokiHamada/simploidal-asymptotic-risk/blob/1d491e9c28e15427fa3739bd2bfbaae91694e7a9/docs/single_control_boundary_transfer.rst>`_
gives the exact cubature characterization and the certified gap.

Symmetric displacements of repeated sites
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

When two independent readings of equal variance are available at a
design site, moving them by opposite offsets cancels the first-order
change in their mean basis row. The full information also includes a
positive semidefinite contribution from the difference of the rows.
The example uses four readings on a cubic interval with known
endpoints and compares the proposal counts needed to meet the same
relative risk tolerance. It also evaluates known within-pair error
correlation. In this example, the quadratic change in risk becomes
negative when the correlation exceeds :math:`3/14`. At that threshold,
the first nonzero change is quartic in the displacement. The
`companion analysis
<https://github.com/NaokiHamada/simploidal-asymptotic-risk/blob/972531f999f381fff453ed53d5ff58fa7e65a102/docs/paired_site_jitter.rst>`_
gives the grouped-information bound and derives these coefficients.

.. code-block:: console

   python examples/paired_site_jitter.py

Random designs with one proper control
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Consider a positive-dimensional face whose positive-dimensional factors
each have as many vertices as their degree. This face has one proper
control. For :math:`n` independent
uniform interior rows on that face, its own observation noise contributes
a conditional risk whose :math:`q`-th moment is finite exactly when
:math:`n>2q`. This is the full risk for that face with exact fixed boundary
controls. With uniform evaluation and face dimension :math:`r`, the tail
is asymptotic to a positive constant times
:math:`x^{-n/2}(\log x)^{n(r-1)}`. In particular, the dimension changes
the logarithmic factor even though the mean is finite from three rows
on every such face. The derivation and leading constant are in the
`finite-design monograph <https://github.com/NaokiHamada/simploidal-asymptotic-risk/blob/main/docs/advanced/finite_design_risk.rst#risk-tails-with-one-proper-control>`__.

Risk moments in a degree-five triangle
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A degree-five triangle has six proper controls. With exact boundary
controls and independent symmetric Dirichlet interior designs of shape
above four thirds, the mean conditional prediction risk under uniform
evaluation is finite exactly from eight rows. With shape at least two,
the complete moment threshold from six rows is the smaller of
the conic power and the repeated-line power.

.. math::

   \mathbb E[R^s]<\infty
      \quad\Longleftrightarrow\quad
      s<\min\left\{\frac{n-5}{2},\frac{n-2}{4}\right\}.

For example, the second moment is finite from eleven rows.
With independent uniform interior sampling the mean risk is finite
from eight rows and infinite at six and seven. At eight rows every
positive risk moment of order below :math:`51/50` is finite. This
upper bound also holds for independent sampling densities bounded
relative to uniform. At nine uniform rows every positive risk
moment of order below :math:`9/8` is finite.
The research companion gives the
`proof of the exact mean-risk threshold <https://github.com/NaokiHamada/simploidal-asymptotic-risk/blob/4f918da2543460836ba2595dd5517ec1ec8f3f0c/docs/fifth_degree_eight_uniform_sites.rst>`_.

.. code-block:: bash

   python examples/fifth_degree_triangle_risk.py

The example computes the normalized conditional risk using PyTorch-BSF
fits and the uniform Bernstein Gram. Along one deterministic path,
the measurements approach a conic. Along the other they approach a
line on which a squared affine factor vanishes. Near the end of the
replay, halving the width multiplies the risks by about four and sixteen,
respectively. The sampling laws determine how often such configurations
occur. See the `companion proof <https://github.com/NaokiHamada/simploidal-asymptotic-risk/blob/dd5c5c7399d7abce43b1c8ed33a87a7f89f5fec7/docs/advanced/finite_design_risk.rst#moment-bounds-beyond-the-affine-proper-block>`_.
The script also compares risk quantiles for seven through ten rows
using nested uniform designs.
If the boundary is fitted too, the interval moment criterion
gives nine uniform rows per edge. Together with eight rows in
the triangle interior and one reading per
vertex gives a 38-reading skeleton design with finite mean risk
when the face designs are independent. The script reports the
conditional risk for one such skeleton.

Random designs on a quartic triangle
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Consider a correctly specified degree-four Bézier triangle with exact
fixed boundary controls. Fit its three proper controls by ordinary least
squares from independent uniform interior rows with known coordinates.
Conditional on every design, the errors are independent and centered with
the same fixed positive total variance. With uniform evaluation, the
design has full column rank almost surely from three rows. For
:math:`n\ge3`, the :math:`s`-th conditional risk moment is finite
exactly when

.. math::

   s<\beta_n,
   \qquad \beta_n=\min\left\{\frac{n-2}{2},\frac{2n-3}{6},\frac n4\right\}.

The three powers come from almost collinear interior points, a line
passing near a vertex with the other points clustered there, and all
points approaching an edge. The vertex configuration sets the moment
threshold at four and five rows. The mean is finite from five rows,
and the second moment is finite from nine. The
`quartic-triangle proof <https://github.com/NaokiHamada/simploidal-asymptotic-risk/blob/42391f930d42a89c013656e8bc7df0f3c8232569/docs/advanced/finite_design_risk.rst#inverse-moments-for-a-quartic-triangle>`__
derives the threshold by accounting for the probability of each
configuration.

.. code-block:: bash

   python examples/quartic_triangle_risk_moments.py

The example uses :func:`torch_bsf.fit` with exact boundary controls
and the uniform Bernstein Gram. It computes the conditional risk
along deterministic paths through each of the three configurations.
Halving the path scale near the end of the replay multiplies the risk
by approximately :math:`2^2`, :math:`2^6`, and :math:`2^4`, respectively.

A symmetric Dirichlet design with shape two assigns less mass near the
boundary while keeping uniform evaluation. Its moment threshold is
:math:`(n-2)/2`. With seven rows, the second moment is finite
for any symmetric Dirichlet shape above :math:`8/7`.
In the same script, the 99th percentile over 4,096 random
designs with seven rows was 13.51 for uniform sampling and 2.71
for shape two, after normalizing the conditional risk by the reading
variance.

For the full quartic triangle skeleton, use independent uniform
interior designs on each edge and on the triangle and at least one
reading per vertex. For full-rank designs, the moment threshold is
the minimum of :math:`\beta_n` and the three edge counts divided
by six. This gives minimum edge and interior counts of seven and
five for the mean, and thirteen and nine for the second moment.
More generally,
suppose the cell designs are independent, their sample counts are fixed,
each proper design has full rank almost surely, and the evaluation Gram
is positive definite. For :math:`q>0`, the conditional risk has a finite
:math:`q`-th moment exactly when the norm of the inverse proper Gram on
each cell has a finite :math:`q`-th moment. See the
`facewise moment criterion <https://github.com/NaokiHamada/simploidal-asymptotic-risk/blob/main/docs/advanced/finite_design_risk.rst#risk-moments-with-independent-face-designs>`__.

Excluding triangle vertex neighborhoods from random designs
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For a fifth-degree triangle with exact boundary controls, draw
independent uniform interior sites from the region where every
barycentric coordinate is at most :math:`1-\varepsilon`, with
:math:`0<\varepsilon<1/2`. Under uniform evaluation on the
whole triangle, the positive risk moments are finite exactly
for orders below :math:`1/2` at six readings, below :math:`1`
at seven, and below :math:`n/6` from eight readings onward.
At eight readings the cutoff is :math:`4/3`, compared with
:math:`7/6` when the design samples the entire triangle.
The research companion gives the
`exact moment proof <https://github.com/NaokiHamada/simploidal-asymptotic-risk/blob/9d0aad7f22424426ded86d001100e440d65073e9/docs/fifth_degree_trimmed_exact_cutoffs.rst>`_.

.. code-block:: console

   python examples/fifth_degree_eight_sites_without_corners.py

The example compares conditional-risk quantiles at seven, eight
and nine readings with and without the vertex neighborhoods.
With :math:`\varepsilon=1/4` the retained region occupies
:math:`13/16` of the triangle.

Fixed interior sites with an exact boundary
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

If a quartic triangle's boundary controls are exact and the measurement
sites can be chosen directly, use the three permutations of barycentric
coordinates approximately (0.561036, 0.219482, 0.219482). One reading at
each site gives a normalized conditional risk of about 0.491558 under
uniform evaluation. When the reading count is divisible by three,
equal replication at those sites attains the global minimum.
For other budgets, distributing readings as evenly as possible on the
same sites gives an explicit upper bound. With seven readings this bound
is about 3.70% above the optimal-design lower bound.

.. code-block:: bash

   python examples/optimal_simplex_sites.py

The example computes the conditional risk with the PyTorch-BSF basis
and uniform evaluation Gram. It checks the same construction for a
degree-five tetrahedron.
The `fixed-site proof
<https://github.com/NaokiHamada/simploidal-asymptotic-risk/blob/f19c73b25444f2a58a095e6071d338467756b1ce/docs/advanced/finite_design_risk.rst#optimal-fixed-sites-for-the-first-multivariate-proper-block>`__
also gives the effect of rounding and the changes for nonuniform evaluation.

For a random symmetric Dirichlet design, the large-sample risk
coefficient of the quartic triangle is minimized at shape approximately
3.100318. The coefficient there is 2.084797, and the uniform coefficient
is 3. The number of interior readings multiplies the normalized risk in
this comparison. The script computes both the random-design coefficient
and the conditional risk of the fixed sites.
The `companion study
<https://github.com/NaokiHamada/simploidal-asymptotic-risk/blob/9dcd0c618c161f36d5807c90fcfca6f237c1c473/docs/advanced/finite_design_risk.rst#optimal-dirichlet-shape-for-many-rows>`__
derives the large-sample coefficient.

Combining fixed and uniform sites on a fifth-degree triangle
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

With exact boundary controls, four fixed sites at the corners of an
interior rectangle and four uniform sites give finite mean prediction
risk for the six proper controls of a fifth-degree triangle. In the
coordinates :math:`(x,y,1-x-y)` use
:math:`(x,y)=(1/4\pm1/12,1/3\pm1/12)` with independent signs.
The risk moment threshold for this hybrid design is :math:`7/6`.

.. code-block:: console

   python examples/fifth_degree_hybrid_triangle.py

The replay reports conditional risk as samples approach a corner and
compares risk quantiles under the same evaluation law. It includes
eight uniform sites and a second hybrid design with five fixed sites
on an interior circle and three uniform sites. The latter has moment
threshold :math:`3/2`.

The research companion gives the
`tail and finite-moment proofs <https://github.com/NaokiHamada/simploidal-asymptotic-risk/blob/da6f3ee9b0984a90d81fd74ef09eb8a3a32bdf48/docs/fifth_degree_hybrid_triangle.rst>`_.

The four fixed sites can be perturbed within their respective
neighborhoods. With :math:`m\ge3` further uniform readings, the risk
tail decays with exponent :math:`(2m-1)/6`. With two uniform readings,
the tail is of order :math:`z^{-1/2}(\log z)^2` at risk threshold
:math:`z`.

See the
`sharp tail proof with perturbed sites <https://github.com/NaokiHamada/simploidal-asymptotic-risk/blob/2be35ed12b79b57f8cbd79e7f32d36496fe4fde6/docs/fifth_degree_hybrid_triangle.rst#risk-tails-for-other-uniform-counts-and-perturbed-fixed-sites>`_.

.. code-block:: console

   python examples/fifth_degree_hybrid_counts.py

Sharing first readings with a support test
------------------------------------------

When the first reading at each planned site can be used for a
known-coordinate fit, a support test and the fit can share those
sites. Plan the site counts before measuring. Reserve budget for
follow-up readings and use the first readings for the fit once the
candidate is accepted. The cost per site used in the allocation is
a planning charge that includes those follow-ups. Use the actual
charges to enforce a hard budget during acquisition.

Suppose independent validation sites on chart :math:`i` have
an omitted fraction :math:`\rho_i` and the test confirms an
omitted site with probability at least one half. The acceptance
probability is at most :math:`\exp(-\sum_i n_i\rho_i/2)`.
With a balanced fixed design, this bound also holds when omission
probabilities differ by parameter row, using their average as
:math:`\rho_i`. If the target is a weighted omitted mass of at
least :math:`\varepsilon`, where :math:`\varepsilon` is no
larger than any chart weight :math:`\alpha_i`, impose
:math:`n_i\ge K\alpha_i/\varepsilon` on every chart to
obtain a miss bound of :math:`e^{-K/2}`. This allocation assumes
that a validation method with the stated per-site confirmation
probability is already available. The `shared-budget proof`_
also treats conditional prediction risk after acceptance.

The example uses independent quadratic interval charts with
first-reading rows at the endpoints and midpoint. A balanced
block adds one independent site at each row. Repeating that
block scales its conditional risk by the inverse block count.
The script evaluates the exact prediction risk with
:func:`~torch_bsf.sampling.skeleton_finite_sample_risk`, then
chooses the integer block counts within the joint budget.

.. code-block:: console

   python examples/joint_support_allocation.py

At a planning budget of 240, geometry alone assigns 177 sites to
the first chart and 21 to the second. Its worst-case exposure is
6. The allocation with a required exposure of 8 assigns 150 and
30 sites, respectively. It attains exposure 8.57 and increases
the sum of the prediction risks from 0.01813 to 0.01920.

.. _shared-budget proof: https://github.com/NaokiHamada/simploidal-asymptotic-risk/blob/26669d7914bcae00c6985c258c40d7e9e088882f/docs/shared_validation_geometry_budget.rst


Cell allocation on a single product
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Faces with the same total dimension can have different factor
dimensions and different risk contributions. To let their allocations
differ, construct the product as a single top cell of a
:class:`~torch_bsf.SimploidalSet` and use ``allocation="cell"``.
For this product, symmetry gives the same optimal share to all faces
with the same tuple of factor dimensions, so cell allocation attains
the shape optimum.

.. testcode::

    from math import sqrt

    from torch_bsf import BezierSpace, SimploidalSet
    from torch_bsf.sampling import optimal_skeleton_ratio, sample_skeleton, skeleton_risk_coefficients

    domain = SimploidalSet()
    product = domain.add_simploid((1, 2))
    space = BezierSpace.on_set(domain, degree={product: (2, 3)})

    by_dimension = skeleton_risk_coefficients(space, allocation="dimension")
    by_cell = skeleton_risk_coefficients(space, allocation="cell")
    print(f"{sum(map(sqrt, by_dimension)) ** 2:.2f}")
    print(f"{sum(map(sqrt, by_cell.values())) ** 2:.2f}")

    plan = optimal_skeleton_ratio(space, allocation="cell")
    points = sample_skeleton(space, 300, allocation=plan, seed=0)
    assert len(points) == 300

.. testoutput::

    32.51
    31.03

For repeated products, equal shares within each total dimension can
raise the risk by an exponentially growing factor relative to shape
allocation. In particular, the two allocations can give opposite
comparisons with uniform all-at-once fitting. See the
`repeated-product theorem and examples <https://github.com/NaokiHamada/simploidal-asymptotic-risk/blob/cca7513e64d4b5b991008f4a42b6d8f1980436aa/docs/advanced/skeleton_risk_repeated_products.rst>`_.

For a product too large to compile as a single space, pass its
simplex factors to
:func:`~torch_bsf.sampling.skeleton_product_log_risk_ratio`.
It returns the natural logarithm of the ratio between the best
grouped skeleton risk and uniform all-at-once risk. A negative
value favors skeleton fitting, and a positive value favors
all-at-once fitting. The comparison is inconclusive when the
computed value is within rounding error of zero.
For factors with rational traces, the research tools can verify
strict signs with outward bounds. See the
`exact product comparison <https://github.com/NaokiHamada/simploidal-asymptotic-risk/blob/843bb0b44a9ce292cfe4402631a8f1dca7e54e30/docs/advanced/skeleton_risk_vector_pooling.rst>`_.

By default the groups are indexed
by total face dimension. The ``labels`` argument lets you sum
other face statistics across factors. The calculation uses the
cell counts and trace sums for each distinct label and skips
construction of the full product.
See the
`vector grouping proof <https://github.com/NaokiHamada/simploidal-asymptotic-risk/blob/c693e07f641303b3227d8149309fb86d2c0451a8/docs/advanced/skeleton_risk_vector_pooling.rst>`_.

For a mixture of quadratic segments and eleven-vertex cubic
simplices, summing the face dimension separately for each factor
type changes which fit has the lower risk.

.. testcode::

    from torch_bsf import BezierSpace
    from torch_bsf.sampling import skeleton_product_log_risk_ratio

    segment = BezierSpace.simplex(1, degree=2)
    simplex = BezierSpace.simplex(10, degree=3)
    factors = (segment, simplex) * 4
    labels = (((0, 0), (1, 0)), ((0, 0), (0, 1), (0, 2))) * 4
    assert skeleton_product_log_risk_ratio(factors) > 0
    assert skeleton_product_log_risk_ratio(factors, labels=labels) < 0

Quantized labels offer a smaller partition when a small increase
in risk is acceptable. For a simplex factor of dimension
:math:`a` and degree :math:`D`, use the active dimensions
:math:`m=0,\ldots,\min(a,D-1)`. Obtain each per-face trace by
dividing the dimension coefficient returned by
:func:`~torch_bsf.sampling.skeleton_risk_coefficients` by
:math:`\binom{a+1}{m+1}^2`. Round half the log of each active
trace, multiplied by a positive scale, to a single integer.
For an unglued product with :math:`k` factors and scale :math:`B`,
the grouped optimum is at most :math:`\exp(k/(4B^2))`
times the shape optimum when the half-log traces are exact.
For 32 cubic triangles, the example gives 261 groups and a
risk increase of about 0.056 percent. The shape optimum
uses 561 groups. See the
`quantized grouping theorem and exact example <https://github.com/NaokiHamada/simploidal-asymptotic-risk/blob/a0532ee1979d9c4c03cac43e29697363f1de8e27/docs/advanced/skeleton_risk_quantized_pooling.rst>`_.

.. testcode::

    from math import ceil, comb, expm1, log, log1p, sqrt

    from torch_bsf import BezierSpace
    from torch_bsf.sampling import skeleton_product_log_risk_ratio

    repeats = 32
    scale = ceil(sqrt(repeats / (4 * log1p(0.05))))
    triangle = BezierSpace.simplex(2, degree=3)
    factors = (triangle,) * repeats
    labels = tuple((round(scale * log(trace) / 2),) for trace in (41 / 2520, 11 / 28, 1))
    exact_labels = ((1, 0), (0, 1), (0, 0))
    grouped = skeleton_product_log_risk_ratio(factors, labels=(labels,) * repeats)
    shape = skeleton_product_log_risk_ratio(factors, labels=(exact_labels,) * repeats)
    groups = {
        i * labels[0][0] + j * labels[1][0]
        for i in range(repeats + 1)
        for j in range(repeats + 1 - i)
    }
    assert len(groups) == 261 and comb(repeats + 2, 2) == 561
    assert 0.00056 < expm1(grouped - shape) < 0.00057

Interior-biased random designs on a fifth-degree triangle
---------------------------------------------------------

For independent Dirichlet interior sites with parameters
:math:`1\le\kappa_i\le21/20` and known boundary controls, set
:math:`m=n-5`, :math:`\kappa_{\min}=\min_i\kappa_i`, and
:math:`\beta=\min_{i<j}(\kappa_i+\kappa_j)`.
For :math:`n\ge6`, a positive risk moment of order :math:`s`
is finite exactly when

.. math::
   s<\min\left\{\frac m2,\frac{1+m\beta}{6},
       \frac{7/2+m\beta}{8},\frac{\kappa_{\min} n}{6}\right\}.

The side cutoff :math:`\kappa_{\min}n/6` also holds for general
Dirichlet shapes at least one if :math:`\kappa_{\min}<3/2`,
:math:`n\ge10` and
:math:`(3/2-\kappa_{\min})(n-5)\ge5\kappa_{\min}-3`.
For instance, the cutoff is :math:`15/4` at eighteen interior
sites with smallest shape :math:`5/4`.

For a fully fitted triangular skeleton, take independent
:math:`\operatorname{Beta}(21/20,21/20)` sites on the edges and
the symmetric Dirichlet law of the same shape in the triangle.
One reading per vertex, eight per edge and eight in the triangle
give finite mean risk with 35 readings. Sixteen per edge and
twelve in the triangle give a finite second moment with 63 readings.
These are the minimum counts under these sampling laws.
The research companion gives the
`moment proofs and count calculations <https://github.com/NaokiHamada/simploidal-asymptotic-risk/blob/3bccb91049ca8ef05a195b1615224b04eab1edc9/docs/fifth_degree_weak_dirichlet_exact_cutoffs.rst>`_.

.. code-block:: console

   python examples/fifth_degree_tilted_skeleton_risk.py

The example compares realized conditional-risk quantiles for
uniform and tilted designs at the same counts. It constructs
the fitted skeleton sites as :class:`torch_bsf.Points` and
evaluates them with
:func:`torch_bsf.sampling.skeleton_finite_sample_risk`.
The eighteen-site comparison isolates the triangle interior
with known boundary controls. Additional seeded comparisons at
eight and twenty-seven sites record quantiles under the
corresponding stronger interior tilts.

Choosing fixed sites for a fifth-degree triangle
------------------------------------------------

With known boundary controls, six fixed interior sites suffice to estimate
the six proper controls of a fifth-degree triangle. Use the example below
to compare six-, seven-, and twenty-reading designs under independent
reading errors of common variance and uniform evaluation.

.. code-block:: console

   python examples/fifth_degree_fixed_sites.py

The example fits the response to each reading error with ``fit`` and
integrates its squared effect with the Bernstein Gram matrix. The risk
coefficients are 3.79725823, 3.78985198, and 3.75975673, respectively.
The excess over the global optimum is below 1.1%, 0.9%, and 0.1% at
those budgets. With six or seven independent uniform interior samples the
mean risk is infinite, so choosing the sites also changes whether the
mean exists. The `companion certificate
<https://github.com/NaokiHamada/simploidal-asymptotic-risk/blob/4e155df35c3de4871968090164c89051c90dd972/docs/advanced/finite_design_risk.rst#certified-fixed-sites-for-a-fifth-degree-triangle>`_
verifies the global lower bound with exact arithmetic.

Enforcing a conditional-risk ceiling with added sites
------------------------------------------------------

With known boundary controls, evaluate the proper design matrix
after the initial sites are available. Suppose a fixed set of
candidate sites forms an invertible proper design. To enforce a
prescribed risk ceiling, use the low-eigenvalue directions of the
realized information matrix to select additional sites from that set.
The selection depends on coordinates alone, so the observation errors
remain independent and mean zero conditional on the chosen design.

.. code-block:: console

   python examples/quintic_random_design_repair.py

The example uses eight uniform interior sites on a fifth-degree
triangle and a six-site fixed reference design. A determinant
criterion provides a guaranteed number of additional readings.
Checking smaller subsets against the conditional-risk formula then
finds the minimum number needed from the reference set. A lower
bound based on the maximum squared row norm skips subsets that
cannot meet the ceiling.
The research companion gives the
`spectral certificate and count lower bound <https://github.com/NaokiHamada/simploidal-asymptotic-risk/blob/e33955b56678a14da5a79957b07c535359e00ecf/docs/certified_random_design_repair.rst>`_.

Numerical limits
----------------

The risk limit describes growing row counts on every active face.
Inspect per-face rank and conditioning when fitting a finite sample.
The single-cell coefficient calculation screens the Bernstein Gram
condition number for float64 accuracy and can reject higher degrees or
products with many factors. If it raises a conditioning error, supply
an explicit ``ratio`` to sample without optimizing the allocation. See
:doc:`simploidal_risk` for the assembled-domain calculation.

Sequential calibration near a batch-depth transition
----------------------------------------------------

When the shared variance is uncertain and the best number of
readings can change between adjacent batch depths, use independent
Gaussian pilot blocks to decide when to stop calibration. The
contrast-based decisions preserve the distribution of the pilot
grand means, so those means can contribute to the final fit.

The examples compare a fixed confidence schedule, the covariance
separation on the two sides of the transition, and a schedule that
uses the current block size relative to the largest allowed block.
They use a fixed total acquisition budget and a known-covariance
benchmark. The `sequential calibration proof
<https://github.com/NaokiHamada/simploidal-asymptotic-risk/blob/d506cee17a78a600989f56b80fb3e2b94f7d4022/docs/sequential_pilot_depth.rst>`__
gives the conditional risk argument for reusing the pilot means.
The `allocation lower bound
<https://github.com/NaokiHamada/simploidal-asymptotic-risk/blob/99dfda064f28cec25d019190adb1e19381d4080c/docs/pilot_depth_lower_bound.rst>`__
gives the order of the excess risk for two nearby covariance values.
The `matching upper bound
<https://github.com/NaokiHamada/simploidal-asymptotic-risk/blob/ee22c3242ccef5258ffd32551eaec6a3ee8cacd0/docs/optimal_pilot_transition_rate.rst>`__
gives the stage-dependent rule with expected relative risk
:math:`1+O(B^{-1/2})`.

.. code-block:: console

   python examples/sequential_pilot_depth.py
   python examples/pilot_depth_lower_bound.py
   python examples/optimal_pilot_transition_rate.py

Interior sites with boundary uncertainty
----------------------------------------

When an independent boundary fit contributes noise, the interior
design changes how that noise reaches predictions. A quartic
triangle has a seven-site design that matches the boundary transfer
of uniform interior sampling. It consists of the barycenter and
two sets of three sites obtained by permuting barycentric
coordinates. Each site's observation weight is obtained from a
Dirichlet integration weight by dividing by the product of its
barycentric coordinates and then normalizing.

.. code-block:: bash

   python examples/quartic_boundary_transfer.py

The example compares probability designs under uniform evaluation.
With equal independent boundary coefficient variances, the three
sites optimized for an exact boundary give an interior coefficient
of 1.474673 and a boundary coefficient of 0.112030. The seven sites
give 2.394643 and 0.103333, respectively. Uniform interior sampling
gives 3 and 0.103333. The script also compares the complete transfer
matrices, so the equality of boundary transfer applies to
correlated boundary coefficient errors as well.
The `boundary-transfer proof
<https://github.com/NaokiHamada/simploidal-asymptotic-risk/blob/458c38ad8e408cd22c4d8145d2651e27800af898/docs/advanced/finite_design_risk.rst#seven-sites-suffice-for-quartic-boundary-transfer>`__
gives the exact weights and establishes seven as the minimum number
of sites that can match this transfer.

The ten-site design in the same example gives an interior coefficient
of 2.39378949 with the same boundary transfer. It minimizes the interior
coefficient over probability designs matching that transfer.
The `exact optimality certificate
<https://github.com/NaokiHamada/simploidal-asymptotic-risk/blob/e0890771e34a8f879c22b9be8e08727325f92680/docs/advanced/finite_design_risk.rst#the-exact-limiting-quartic-design>`__
gives the defining polynomial and verifies the global bound.
