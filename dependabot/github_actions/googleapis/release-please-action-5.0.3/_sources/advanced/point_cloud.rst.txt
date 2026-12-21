Fitting from values alone
=========================

Use ``fit_point_cloud`` when each observation is a point on a curve or
surface and its domain coordinate is unknown. The existing ``fit`` solves
a different problem: regression from known parameter/value pairs.

The value-only methods implement Algorithms 2 and 3 of
:cite:t:`kobayashi2019bezier`. Both support a single simplex or simploid,
but not assembled spaces; see :ref:`point-cloud-simploids`.
``fit_point_cloud`` returns a ``PointCloudFitResult``; ``fit_skeleton``
returns a ``SkeletonFitResult``. Each result holds an ordinary ``BezierModel``
in ``result.model`` for prediction, plotting and serialization. Inspect
``result.success``, ``result.status`` and ``result.message`` for numerical
termination, or call ``result.require_success()`` to raise on failure.

All-at-once fitting
-------------------

The unknowns are both the control points and a barycentric coordinate
for every observation. ``fit_point_cloud`` alternates two steps:

1. Hold the model fixed and minimize each point's squared distance to
   the surface using analytic first and second derivatives and Newton steps.
2. Hold the inferred coordinates fixed and solve for the controls using
   the existing float64 SVD least-squares implementation.

For example, fit a two-objective Schaffer front without providing its
parameter coordinates to the fitting routine. The examples on this
page share the named ``point-cloud-demo`` session: run them in page order;
the later examples reuse ``torch``, ``space`` and ``values`` from this one.

.. testcode:: point-cloud-demo

   import torch
   from torch_bsf import BezierSpace, fit_point_cloud

   u = torch.linspace(0, 1, 21, dtype=torch.float64)
   values = torch.stack((u**2, (1 - u)**2), dim=1)
   space = BezierSpace.simplex(dimension=1, degree=2)
   result = fit_point_cloud(space, values).require_success()

   assert result.success and result.status == "converged"
   assert result.parameters.shape == (len(values), 2)
   assert torch.all(result.parameters >= 0)
   torch.testing.assert_close(
       result.parameters.sum(1), torch.ones(len(values), dtype=torch.float64),
       rtol=0, atol=8 * torch.finfo(torch.float64).eps,
   )
   fitted_values = result.model(result.parameters)
   # Row i reconstructs values[i], rather than a reordered cloud.
   row_errors = (fitted_values - values).square().sum(1)
   assert row_errors.max() < 1e-12

``result.parameters`` contains the inferred barycentric rows in the
original observation order, with shape ``(n_observations, dimension + 1)``
for a positive-dimensional simplex. Here the 21 observations have two
barycentric coordinates each; ``result.model(result.parameters)[i]``
approximates ``values[i]``. A zero-dimensional simplex uses empty
coordinate rows, consistent with ``BezierSpace``. ``objective_history``
records mean squared Euclidean distances, starting with the initial model
and coordinates; ``control_result`` retains the last linear solve's
diagnostics. Controls supplied through ``fixed=FixedControls(...)`` remain
exact throughout fitting.

Automatic initialization places vertex ``i`` at the sample minimizing
output ``i``, then initializes the remaining controls on the affine grid
between vertices. This follows the paper and assumes minimization
objectives, with one output per vertex. Use ``initial=BezierModel(...)``
to specify another orientation or fit a simplex embedded in a different
output dimension. The initial model is copied.


Initializing a chart from a recovered graph arc
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

If a quadratic graph has already been recovered, use its
occupied interval to initialize the corresponding B?zier chart.
For a graph :math:`X(s)=s d+p(s)n` on :math:`[a,b]`, with
unit tangent coordinate :math:`d` and perpendicular
:math:`n`, use the two endpoint values as the outer
controls. The middle control is

.. math::

   X(a)+rac{b-a}{2}igl(d+p'(a)nigr).

This represents the quadratic graph exactly after mapping
:math:`s\in[a,b]` to barycentric coordinates. Use
:meth:`~torch_bsf.core.BezierSpace.control_index` to place the
three controls independently of their storage order.

.. literalinclude:: ../../examples/implicit_arc_initialization.py
   :pyobject: quadratic_arc

Run the example from the repository root to check the
conversion and refine a chart from noisy values with
``fit_point_cloud``.

.. code-block:: console

   python examples/implicit_arc_initialization.py

For multiple recovered arcs, supply the observations assigned
to each arc to its own fit. A geometric crossing in the
observed image alone leaves the abstract incidence unresolved.
The `implicit graph research example`_ covers recovering the
curve equations and occupied intervals from deconvolved
point-cloud moments.

.. _implicit graph research example: https://github.com/NaokiHamada/simploidal-asymptotic-risk/blob/8972b673679dff1fd167324c097339ec8acef24a/docs/implicit_polynomial_graph_support.rst

Local shape risk at a finite design
-----------------------------------

:func:`~torch_bsf.point_cloud.point_cloud_small_noise_risk` measures
the first-order sensitivity of the fitted image to independent isotropic
noise at a fixed number of observation points. Use it with a reference
model and reference coordinates, or plug in the model and the inferred
coordinates from a converged fit. With observation covariance
:math:`\sigma^2 I`, multiply the result by :math:`\sigma^2` to get the
leading mean squared normal displacement at the evaluation points.

Write :math:`F(u)` for the reference map and :math:`b_i` for the free-control
basis evaluated at training point :math:`u_i`. A first-order perturbation
of the fitted values is

.. math::

   (b_i^\top\otimes I)\,\delta c + DF(u_i)\,\delta u_i.

Minimizing over :math:`\delta u_i` removes the tangent component. Stack the
blocks :math:`Q_i^\top (b_i^\top\otimes I)` into :math:`A`, where :math:`Q_i`
has orthonormal columns spanning the normal space at :math:`u_i`. Build
:math:`B` in the same way at the :math:`m` evaluation points. For noise with
variance one per output, the linearized risk is

.. math::

   \frac{\|B A^+\|_F^2}{m},\qquad \ker A\subseteq\ker B.

The kernel condition permits unidentifiable control changes, such as
reparameterizations, that leave every evaluated normal displacement zero.
If the condition fails, the training design cannot determine the evaluated
shape to first order. Under a smooth local least-squares solution branch
with locally stable rank and sufficiently small noise, the expression
gives the leading risk at fixed sample size. It describes the image near
the evaluation points, where the fit is regular and the projected
coordinates remain interior. Boundary motion and switches to another
projection or fit require separate analysis.

With the default evaluation at the training coordinates, the coefficient
reduces to :math:`\operatorname{rank}(A)/n`. Use separate evaluation
coordinates to measure the sensitivity of predictions away from the observed
locations or to detect shape changes that the observations cannot identify.

The tangent spaces lie in the span of the control differences. The
implementation only forms the coupled design in a subspace of dimension
at most the control count minus one. Each orthogonal output direction uses
the same scalar Bézier design, even when the ambient dimension exceeds
the number of observed rows.

The following line in 128 output dimensions has four observations.
The normal fit has two scalar regression coefficients per normal direction,
so its risk coefficient at the training design is :math:`2(128-1)/4`.

.. testcode::

   import torch
   from torch_bsf import BezierModel, BezierSpace, Points
   from torch_bsf.point_cloud import point_cloud_small_noise_risk

   space = BezierSpace.simplex(1, degree=1)
   coefficients = torch.zeros(2, 128, dtype=torch.float64)
   coefficients[1, 0] = 1
   model = BezierModel(space, coefficients)
   points = Points([[0.8, 0.2], [0.6, 0.4], [0.4, 0.6], [0.2, 0.8]])
   print(round(point_cloud_small_noise_risk(model, points), 2))

.. testoutput::

   63.5

Inductive skeleton fitting
--------------------------

``fit_skeleton`` fits vertices first, then edges, then higher faces. Each
face keeps every previously estimated boundary control fixed exactly.
Only faces with at most ``min(degree, number_of_vertices)`` vertices are
needed: a degree-three simplex has no controls supported on four or more
vertices, even when its domain dimension is larger.

.. testcode:: point-cloud-demo

   from torch_bsf import fit_skeleton

   skeleton = fit_skeleton(space, values).require_success()
   model = skeleton.model
   assert skeleton.success and skeleton.status == "converged"
   assert set(skeleton.faces) == {(0,), (1,), (0, 1)}
   edge_result = skeleton.faces[(0, 1)]
   assert edge_result.success
   assert edge_result.parameters.shape == (len(values), 2)
   # The assembled edge retains the fitted vertex controls exactly.
   for vertex, powers in [(0, (2, 0)), (1, (0, 2))]:
       vertex_result = skeleton.faces[(vertex,)]
       assert vertex_result.success
       control = model.coefficients[space.control_index(powers)]
       assert torch.equal(control, vertex_result.model.coefficients[0])

``skeleton.faces`` maps sorted vertex-ID tuples to ``PointCloudFitResult``
objects. In this segment example, ``(0,)`` and ``(1,)`` identify the vertices
and ``(0, 1)`` identifies the whole edge. Each face has its own numerical
status and locally inferred coordinates; the assembled predictor is
``skeleton.model``.

By default, a face's samples are the points nondominated under the
objectives corresponding to its vertices, using the paper's definition
of ``X_J``. All output columns are retained. This extraction assumes that
output columns are minimization objectives and that the Pareto front has
the stated simplex structure. It takes quadratic time in sample count
per face and linear auxiliary memory. For larger data or observations
already separated by subproblem, supply the samples explicitly:

.. testcode:: point-cloud-demo

   faces = {
       (0,): values[:1],
       (1,): values[-1:],
       (0, 1): values,
   }
   explicit = fit_skeleton(space, values, face_values=faces).require_success()
   assert all(face.success for face in explicit.faces.values())
   for vertex, powers in [(0, (2, 0)), (1, (0, 2))]:
       control = explicit.model.coefficients[space.control_index(powers)]
       assert torch.equal(control, faces[(vertex,)][0])
   edge = explicit.faces[(0, 1)]
   assert edge.parameters.shape == (len(values), 2)
   row_errors = (edge.model(edge.parameters) - faces[(0, 1)]).square().sum(1)
   assert row_errors.max() < 1e-12

Face keys are sorted tuples of zero-based vertex IDs. Supply exactly all
required faces and full output vectors for each sample. No parameter
coordinates are needed. Explicit ``face_values`` and an ``initial`` model
also allow fitting arbitrary embeddings. A vertex with repeated or noisy
observations is fitted to their mean. Each face result contains coordinates
local to that face, in its supplied or extracted sample order. A failed
face stops assembly and leaves an explicitly unsuccessful partial result.

Local shape risk across the skeleton
-------------------------------------

Use :func:`~torch_bsf.point_cloud.skeleton_point_cloud_small_noise_risk`
for fixed face membership with independently measured rows on every face.
Its inputs are reference coordinates in the local spaces, in the same
format as ``SkeletonFitResult.faces[face].parameters``. Wrap the tensors
with ``Points``, including the empty coordinate columns at vertices.
The evaluation coordinates belong to the interior of the full domain.

Project the observation and control perturbations onto the normal spaces
of the reference face. Write :math:`A_s` for the projected proper-control
design, :math:`B_s` for the projected boundary-control design and
:math:`z_s` for the projected observation noise. With full column rank
for every :math:`A_s`, the linearized control errors obey

.. math::

   \delta c_s = A_s^+ z_s - A_s^+ B_s\,\delta c_{\partial s}.

At the interior stage of a degree-:math:`D\geq2` curve, let :math:`r`
be the dimension of the affine span of its control values. With endpoints
fixed during this stage, full rank requires :math:`n(r-1)\geq r(D-1)`
for :math:`n` interior observations. For fixed distinct interior
coordinates and :math:`r\geq2`, this condition is sufficient outside
a proper algebraic subset of the curve coefficients in an affine
:math:`r`-plane. A planar cubic therefore generically needs four interior
rows, and a cubic with a three-dimensional affine span needs three.
These thresholds use the control span dimension in any ambient space.
The proof is in the
`finite-design monograph <https://github.com/NaokiHamada/simploidal-asymptotic-risk/blob/main/docs/advanced/finite_design_risk.rst#local-shape-risk-from-point-clouds>`__.

The boundary errors can be correlated, since one earlier estimate may
influence several faces. At a given evaluation point, propagate its normal
sensitivities backward through the face solves, adding the contributions
of all dependent faces before taking the squared norm for each independent
noise source. The result is the coefficient of squared noise scale in
the mean squared normal displacement, under the same local regularity
conditions as the all-at-once diagnostic.

By default the observation noise has identity covariance per unit of
squared noise scale. To use a common directional covariance, pass
``noise_factor=H`` for covariance ``H @ H.T``. The factor has one row per
output and may have fewer columns than outputs. The fit still uses
Euclidean least squares. Within the centered control span the diagnostic
uses the projected factor. In the orthogonal complement it multiplies
one scalar-design risk by the squared norm of the complementary factor.

Use ``observation_groups`` for fixed groups that share a measurement
error. Provide one integer ID per observation in each face. The
diagnostic adds the responses of occurrences with the same ID before
computing their squared norm. For the same measured row used on two
faces, its two noiseless reference values must agree for this model
to apply. Automatic nondominated extraction can also change face
membership as values are perturbed. The group calculation assumes
fixed membership and regular strictly interior reference coordinates.

For a bilinear square in three output dimensions, each corner control is
estimated from one row. At the center, the four control perturbations
have equal weights of one quarter along the single normal direction.

.. testcode::

   import torch
   from torch_bsf import BezierModel, BezierSpace, Points
   from torch_bsf.point_cloud import skeleton_point_cloud_small_noise_risk

   space = BezierSpace.simploid((1, 1), degree=1)
   model = BezierModel(space, [[0, 0, 1], [0, 1, 1], [1, 0, 1], [1, 1, 1]])
   corner = Points(torch.empty(1, 0))
   faces = {key: corner for key in ((0, 2), (0, 3), (1, 2), (1, 3))}
   print(round(skeleton_point_cloud_small_noise_risk(model, faces, evaluation=Points([[0.5] * 4])), 3))

.. testoutput::

   0.25

.. _point-cloud-simploids:

Products of simplices
---------------------

A simploid, a product of simplices, is fitted the same way. Every row's
coordinates stay on each factor's simplex, and Newton steps keep each
factor's coordinate sum. Automatic initialization and automatic face
extraction rely on the Pareto-front structure of a single simplex, so a
simploid needs an ``initial`` model for ``fit_point_cloud``, and both
``initial`` and ``face_values`` for ``fit_skeleton``. Face keys are the sorted
global coordinate indices of a face's vertices, as in
:func:`~torch_bsf.fitting.fit_skeleton_regression`. The required faces are
those in which no factor has more vertices than its degree, and each face is
fitted on the product of its factors' faces. A factor in which the face is a
single vertex contributes no local coordinates, so a face's ``parameters``
hold the face's vertices in the other factors, in key order.

.. testcode:: point-cloud-demo

   from torch_bsf import BezierModel
   from torch_bsf.sampling import sample

   # A bilinear surface over the square, with one control per corner.
   square = BezierSpace.simploid((1, 1), degree=1)
   corners = torch.tensor(
       [[0.0, 0.0, 0.0], [1.0, 0.0, 0.2], [0.0, 1.0, 0.1], [1.0, 1.0, 1.0]], dtype=torch.float64
   )
   surface = BezierModel(square, corners)
   observed = surface(sample(square, 40, seed=0)).detach()

   square_fit = fit_point_cloud(square, observed, initial=surface).require_success()
   assert square_fit.objective_history[-1] < 1e-12
   assert square_fit.parameters.shape == (40, 4)

   corner_values = {(0, 2): corners[:1], (0, 3): corners[1:2], (1, 2): corners[2:3], (1, 3): corners[3:]}
   square_skeleton = fit_skeleton(square, corners, face_values=corner_values, initial=surface)
   print(sorted(square_skeleton.require_success().faces))

.. testoutput:: point-cloud-demo

   [(0, 2), (0, 3), (1, 2), (1, 3)]

Chart incidence from a passive point cloud
------------------------------------------

A passive cloud can determine the embedded curves while leaving
their abstract incidence unresolved. For example, consider two line
charts :math:`y=x` and :math:`y=-x` on :math:`[-1,1]`. Sample either chart
with probability one half, draw its parameter uniformly, and retain
only the resulting two-dimensional value. Identifying the two
preimages of the origin joins the abstract charts. This leaves the
law of the observed values unchanged, including after adding the
same measurement noise. Under equal prior probabilities for the
two incidence choices, any rule based on the cloud alone has average
error one half, regardless of the number of rows.

If you already have chart labels, you can use them to split the
observations and fit each chart separately. If you also know an
incidence relation, encode it when constructing the domain and
controls. A fit residual or a local shape-risk estimate concerns the
geometry of the chosen model. In this example the two incidence choices have the same image,
so distances to the image give the same residuals. The
`projected-chart research notes`_ give this example and describe
conditions under which an unlabeled cloud identifies polynomial
graph sheets.

.. _projected-chart research notes: https://github.com/NaokiHamada/simploidal-asymptotic-risk/blob/main/docs/projected_chart_geometry.rst#several-graph-charts-on-the-same-projected-interval

Coordinate reuse after assigning charts
---------------------------------------

A chart assigned from noisy geometry can share measurement error with
a coordinate used to estimate its shape. Correcting the assignment
error rate alone can then leave bias. For two charts with a Gaussian
error model and a known separation, the bias has an exact correction
using the regression of coordinate noise on assignment noise. Repeat
differences at a calibration site identify that regression.

.. code-block:: console

   python examples/geometry_assignment_coordinate_reuse.py

The example uses two affine Bézier charts and the same reading budget
for three estimators. It compares reuse, fresh validation readings,
and reuse after a calibration correction. The comparison charges both
readings in each calibration pair.
When the noise regression is known, the example also compares a
thresholded assignment with a score that uses the full assignment
coordinate.
The research companion gives the
`bias, calibration budget and score proofs <https://github.com/NaokiHamada/simploidal-asymptotic-risk/blob/bb27a4687fc562f067d1453ad0da7180fc3a76ae/docs/geometry_assignment_coordinate_reuse.rst>`_.

Screening projected width with repeat readings
----------------------------------------------

A narrow projected point cloud can be hard to distinguish from
a point blurred by measurement noise. If the acquisition system
records which readings were taken at the same latent point,
retain those labels. Independent readings at the same point
allow a width check before choosing a curve or surface model.

Fix a projection in advance and draw the latent points
independently. Read each point :math:`m\ge2` times, with centered
measurement errors independent across readings. For each pair
of points, split the readings at both points into two batches.
Compute the difference of projected batch means across the
points for each batch, then multiply the two differences.
The expected product is twice the latent projected variance.
A center shared by all the points cancels in the differences.

The example computes the block products for two pairs of
points with four readings per point. The middle axis indexes
the two point labels in each pair, and the last axis indexes
readings.

.. testcode:: point-cloud-demo

   projected = torch.tensor(
       [[[1.0, 3.0, 2.0, 4.0], [0.0, 2.0, 1.0, 3.0]],
        [[4.0, 6.0, 3.0, 5.0], [2.0, 4.0, 2.0, 4.0]]]
   )
   differences = projected[:, 0] - projected[:, 1]
   left, right = differences.tensor_split(2, dim=-1)
   products = left.mean(dim=-1) * right.mean(dim=-1)
   torch.testing.assert_close(products, torch.tensor([1.0, 2.0]))

To plan a screen, specify the minimum projected width
:math:`\Delta`, a positive lower bound on shape variance
after rescaling by that width, and an upper bound :math:`b`
on independent measurement variance. When :math:`b/\Delta^2`
is large, use a repeat count of order :math:`b/\Delta^2`
if the acquisition cap permits it. This balances the variance
of a batch mean with the squared width. Use independent
point pairs and a confidence-calibrated estimate of their
mean product for the decision. An unlabeled cloud alone
does not supply the repeat labels.
The `latent width research notes`_ compare singleton and repeat
sampling under these assumptions.

.. _latent width research notes: https://github.com/NaokiHamada/simploidal-asymptotic-risk/blob/a46ddd9f46fa705252fb07f7aa00560cea07b760/docs/projected_singleton_identifiability.rst

Reference measurements for shared offsets
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Independent resets remove an offset that is redrawn at each
reset. An offset that persists at a point also appears in
both batches of the repeat-width screen. If a reference with
known latent response is available at the same point under
the same reset, subtract the reference reading and add back
its known response. This removes the point and reset offsets
when both readings share them. Count both readings toward the
budget.

The example has two latent points and two resets per point.
Each target reading and its matching reference share an
offset. The reference response is 5 before that offset is
added.

.. testcode:: point-cloud-demo

   target = torch.tensor([[11.0, 12.0], [1.0, 7.0]])
   reference = torch.tensor([[15.0, 16.0], [3.0, 9.0]])
   corrected = target - reference + 5.0
   torch.testing.assert_close(corrected, torch.tensor([[1.0, 1.0], [3.0, 3.0]]))

If the reference requires a separate reset, point offsets
can still cancel but reset errors enter the difference.
References from independently opened points can instead
estimate how much variance the persistent offset contributes.
Record which protocol the instrument actually supports
before comparing repeat counts. The `reference-protocol
research notes`_ give the corresponding width costs.

If opening a point, resetting the instrument, and taking a
reading have different costs, account for them separately.
For :math:`m` independent resets at a point and
:math:`k` readings per reset, the cost per point is
:math:`c_0+m(d+ck)`, where :math:`c_0`, :math:`d`, and
:math:`c` are the respective costs. If the reset and
reading variances are :math:`\tau^2` and :math:`\sigma^2`,
the variance of the mean from those readings is
:math:`(\tau^2+\sigma^2/k)/m` after any persistent
offset has been removed. For corrected readings use the
variance of the reading difference. Compare the allowed
integer schedules against this variance and the opening cost. The
`repeat-budget research notes`_ give matching sample-order
bounds and state how independent reset assumptions enter
the comparison.

.. _reference-protocol research notes: https://github.com/NaokiHamada/simploidal-asymptotic-risk/blob/d5c97b5d7d4edd7262e608871ddf135f28b40ec3/docs/projected_singleton_identifiability.rst#matched-references-within-the-same-reset
.. _repeat-budget research notes: https://github.com/NaokiHamada/simploidal-asymptotic-risk/blob/6a7ba9c04f8132b4299a4e0bc5cafa122149b948/docs/projected_singleton_identifiability.rst#width-testing-with-a-capped-repeat-budget

Estimating a dominant axis from repeat readings
-----------------------------------------------

If the latent variation is approximately one-dimensional, repeat
readings can estimate its direction as well as its width. Use
independent pairs of sites. Split the repeat readings at each site
into two batches, then form the difference of the two site averages
within each batch. Under independent, centered reading errors, the
symmetrized cross-product of those differences, divided by two, has
expectation equal to the latent covariance. The factor of two comes
from differencing two independent sites drawn from the same latent
distribution.

Here each row is a pair of sites with two repeat readings per site
and two output coordinates. The noiseless fixture has dominant
direction proportional to :math:`(1,2)`.

.. testcode:: point-cloud-demo

   observations = torch.tensor(
       [
           [[[1.0, 2.0], [1.0, 2.0]], [[0.0, 0.0], [0.0, 0.0]]],
           [[[0.0, 0.0], [0.0, 0.0]], [[1.0, 2.0], [1.0, 2.0]]],
       ],
       dtype=torch.float64,
   )
   differences = observations[:, 0] - observations[:, 1]
   first, second = differences.chunk(2, dim=1)
   first_mean = first.mean(dim=1)
   second_mean = second.mean(dim=1)
   cross = first_mean.mT @ second_mean
   covariance = (cross + cross.mT) / (4 * len(differences))
   eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
   projected_std = eigenvalues[-1].clamp_min(0).sqrt()
   direction = eigenvectors[:, -1]
   projector = direction[:, None] * direction[None, :]

   torch.testing.assert_close(projected_std, observations.new_tensor(2.5).sqrt())
   expected = observations.new_tensor([[1.0, 2.0], [2.0, 4.0]]) / 5
   torch.testing.assert_close(projector, expected)

Keep the site labels and ensure the reading errors in the two batches
are independent after any reference correction. The projector makes
the arbitrary sign of the eigenvector immaterial. At zero latent
width the direction is unidentified, so apply a width screen before
interpreting an estimated direction. The `latent axis research notes`_
give finite-budget results for rank-one Gaussian data and a robust
estimator under second-moment bounds.

.. _latent axis research notes: https://github.com/NaokiHamada/simploidal-asymptotic-risk/blob/347e88af79d564dd3a54b390625df05fca59f066/docs/projected_latent_axis.rst

Calibrating moments from repeat readings
----------------------------------------

For a predetermined set of sites with the same repeat depth, the
scatter within sites estimates the common reading-error covariance.
The scatter between site means includes both latent variation and
reading error. Subtract the pooled within-site covariance divided by
the repeat depth to estimate the latent covariance. Use labeled,
independently sampled sites, with centered reading errors independent
of one another and of the latent site responses. The errors have a
common covariance. The covariance correction itself also applies to
non-Gaussian errors under these assumptions.

With Gaussian reading errors, the pooled within-site scatter is
independent of the site means, including after projection onto a
fixed output direction. If ``noise_variance`` is the pooled estimate
along the direction and ``degrees_of_freedom`` is the number of sites
times the repeat depth minus one per site, the unbiased estimate of
the squared noise variance is
``noise_variance.square() / (1 + 2 / degrees_of_freedom)``. This
factor matters when deconvolving a fourth moment. It accounts for
uncertainty in calibration. The projected site means in the code
are left uncentered for the raw fourth moment, while the covariance
uses centered means.

.. literalinclude:: ../../examples/repeat_moment_calibration.py
   :language: python
   :pyobject: gaussian_moments

When each site has at least four independent, centered readings,
the product of four distinct projected readings also estimates the
raw fourth moment, including with non-Gaussian errors. A common
perturbation shared across those readings does not cancel in the
product. For the Gaussian correction, collect the pooled residuals and site
means at predetermined sites and depths. When the instrument screens
first, take fresh batches at the selected sites. Their correction
targets the distribution of the selected site responses.

Run the example for both corrections on a two-coordinate fixture
with correlated reading errors. It checks the covariance matrices
and fourth moments against the known latent distribution.

.. code-block:: console

   python examples/repeat_moment_calibration.py

For the multivariate moment formulas and their assumptions, see
`Gaussian repeat deconvolution`_ and `independent repeat moments`_.

.. _Gaussian repeat deconvolution: https://github.com/NaokiHamada/simploidal-asymptotic-risk/blob/a80f5d29904db75846416008ae65e820e3b5c2ee/docs/wishart_repeat_deconvolution.rst
.. _independent repeat moments: https://github.com/NaokiHamada/simploidal-asymptotic-risk/blob/a80f5d29904db75846416008ae65e820e3b5c2ee/docs/independent_repeat_moments.rst

Numerical interpretation
------------------------

The parameter updates enforce nonnegative coordinates summing to one in
every simplex factor.
Projection, backtracking and a gradient fallback safeguard Newton updates
at boundaries and singular or indefinite Hessians. These safeguards extend
the paper's plain Newton description. The algorithm is a local nonlinear
method: different initializations can give different surfaces and domain
parameterizations are generally not identifiable from values alone.

``tolerance`` bounds the absolute change in root mean squared distance;
``parameter_tolerance`` bounds the projected gradient residual. The code
uses an absolute change rather than the signed stopping expression printed
in the paper. Success requires both stopping checks. Iteration exhaustion
returns ``success=False``, ``status="iteration_limit"`` and emits
``ConvergenceWarning``, preserving the finite model. Use ``require_success()`` when a failed fit must halt a
workflow. Convergence is a numerical stopping statement, not a certificate
of global optimality or reconstruction accuracy.

Distances and tolerances use the original output units. Normalize outputs
explicitly when their scales should contribute equally. These routines
do not automatically filter the input cloud to a Pareto front or infer
face memberships for arbitrary embeddings. Choose degree and validate
surface coverage separately from numerical convergence.
