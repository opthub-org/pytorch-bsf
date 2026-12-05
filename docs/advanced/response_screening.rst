Validating response-screened repeats
====================================

A repeat cap and a reading budget both affect whether to revisit
sites with large initial responses. This workflow applies when
the latent variation is approximately one-dimensional and the
repeat readings have independent errors after any reference
correction. The responses used in screening and follow-up
are centered at a supplied population center. Use an
independent pilot to supply a screening direction.

Choosing sites for follow-up
----------------------------

Project the first readings onto the pilot direction. Rank sites
by absolute projection, acquire fresh repeat readings at the
selected sites, and average the new readings after multiplying
each site's average by the sign of its screening projection.
The line spanned by the result is the fitted direction.

.. testcode:: screened-repeats-demo

   import torch

   pilot = torch.tensor([1.0, 0.0])
   first = torch.tensor([[0.2, 0.4], [-2.0, -1.0], [3.0, 1.0]])
   score = first @ pilot
   selected = score.abs().topk(2).indices

   # Follow-up averages from the selected sites in the returned order.
   follow_up = torch.tensor([[3.0, 6.0], [-2.0, -4.0]])
   mean = (follow_up * score[selected].sign()[:, None]).mean(dim=0)
   screened = mean / mean.norm()
   torch.testing.assert_close(screened, pilot.new_tensor([1.0, 2.0]) / 5**0.5)

Charge both screening and follow-up readings to the budget.
Only interpret the direction if the latent width and the
follow-up signal are large enough to estimate it. For
Gaussian latent variation, the `variance-dependent analysis`_
shows that common depth attains the optimal order when the
repeat cap times the latent-to-reading variance ratio is
at most one. Screening helped in several `low-dimensional
budget comparisons`_. A `weak-pilot example`_ in high
dimension favored common depth.

Validating the fitted direction
-------------------------------

Use independent, representative sites with two repeat batches
if comparing a screened direction with a fixed-design fit.
If the population center is unknown, pair independent sites
and difference their batch means. Divide each difference by
:math:`\sqrt 2` to retain the original latent covariance.
For centered batches, compute the product of the two batch
projections on each direction, then subtract the screened
product from the fixed product. Under the rank-one model a
negative expected difference favors screening. The `held-out comparison`_
gives a confidence threshold for the sign.

.. testcode:: screened-repeats-demo

   fixed = pilot
   # Two independent pairs of sites with a common nonzero center.
   left_sites = torch.tensor([[[11.0, 2.0], [10.0, 0.0]],
                              [[10.0, 0.0], [10.5, 1.0]]])
   right_sites = left_sites.clone()  # Identical readings in this noiseless fixture.
   left = (left_sites[:, 0] - left_sites[:, 1]) / 2**0.5
   right = (right_sites[:, 0] - right_sites[:, 1]) / 2**0.5
   contrast = (left @ fixed) * (right @ fixed)
   contrast -= (left @ screened) * (right @ screened)
   assert contrast.mean() < 0  # Noiseless fixture.

The comparison concerns two fitted directions. When a
:doc:`point_cloud` projection needs an absolute angular
tolerance, the `angular validation analysis`_ gives a separate
test under a rank-one Gaussian calibration model.

.. _variance-dependent analysis: https://github.com/NaokiHamada/simploidal-asymptotic-risk/blob/baee02ba8084dcb0ecda37b26463ca318c95aa16/docs/projected_weak_gaussian_screening.rst
.. _low-dimensional budget comparisons: https://github.com/NaokiHamada/simploidal-asymptotic-risk/blob/baee02ba8084dcb0ecda37b26463ca318c95aa16/docs/projected_gaussian_screening.rst#finite-budget-comparison
.. _weak-pilot example: https://github.com/NaokiHamada/simploidal-asymptotic-risk/blob/baee02ba8084dcb0ecda37b26463ca318c95aa16/docs/projected_weak_direction_pilot.rst#finite-budget-comparison-at-weak-pilot-overlap
.. _held-out comparison: https://github.com/NaokiHamada/simploidal-asymptotic-risk/blob/4d85a64ed99e5c64d7eb4aeef1bac6f93cf64ddc/docs/projected_held_out_screening.rst
.. _angular validation analysis: https://github.com/NaokiHamada/simploidal-asymptotic-risk/blob/4d85a64ed99e5c64d7eb4aeef1bac6f93cf64ddc/docs/projected_angular_validation.rst
