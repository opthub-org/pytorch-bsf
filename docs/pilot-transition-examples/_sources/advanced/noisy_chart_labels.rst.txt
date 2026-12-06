Validating support with a noisy chart label
===========================================

An independent chart label can help validate which regions of a
fitted point cloud are occupied. In a two-chart model, suppose a
coordinate can be assigned to one of two candidate branches. At a
retained site that coordinate branch agrees with the true chart.
At an omitted site it lies on the other branch. The chart itself is
hidden, but an independent proxy flips the true label with
probability :math:`\eta`, the same for both charts and for retained
and omitted sites. The two charts have equal sampling and target
weights in this example.

Let :math:`D` be one when the proxy and coordinate branch disagree.
Its expectation is :math:`\eta+(1-2\eta)\rho`, where :math:`\rho`
is the omitted fraction. Thus a disagreement rate of 0.10 can occur
with zero omission and a proxy error of 0.10. If the error rate is
known and below one half, subtract it and divide by :math:`1-2\eta`
to estimate the omitted fraction.

To decide whether the data show omission without assuming a known
error rate, collect independent reference sites with trusted chart
labels. Measure a proxy at each reference site through the same
label channel. Compare the two disagreement frequencies. Under no
omission their expected difference is zero. If the error rate is at
most :math:`\eta_{\max}<1/2` and omission is at least
:math:`\varepsilon`, the expected difference is at least
:math:`(1-2\eta_{\max})\varepsilon`. The example uses half this
separation as the rejection threshold for a fixed sample size.
Choose the validation and reference counts together for the
specified error probabilities. The `label calibration analysis`_
gives the finite-sample bounds.

.. code-block:: console

   python examples/noisy_chart_label_calibration.py

The script compares a clean candidate and a 4 percent omission
at a 10 percent proxy error rate. It checks the bias correction
with the simulated known error rate and runs the two-sample
reference comparison without using that rate in the decision.
The fixture treats the observed coordinate branch as exact. For a
label computed from the same noisy coordinates used to assign the
branch, first verify the conditional error model.

Matching reference positions
----------------------------

When the chart proxy has a different error rate across a chart,
a reference sample at one position can give the wrong baseline.
This replay uses a coordinate :math:`u\in[0,1]` and a label
channel whose accuracy changes along the coordinate. Its
validation statistic gives each disagreement weight
:math:`u r(u)`, where
:math:`r(u)=\min(1,(t/u)^2)` and
:math:`t=1-\sqrt{1-0.2}`.

The matched design draws trusted reference labels at positions
with density proportional to the same weight. This estimates the
weighted disagreement baseline without fitting a parametric
accuracy curve. The endpoint comparison measures references at
:math:`u=1` and uses the estimated endpoint accuracy to scale
a linear profile over the whole chart.

.. code-block:: console

   python examples/noisy_chart_label_calibration.py --matched-positions

Across 192 trials of a clean candidate, the matched and endpoint
designs reject 3 and 80 times, respectively. Both reject all 192
trials of the simulated 20 percent omission. Each trial uses
34,610 validation sites and 22,480 independently collected
references. The comparison assumes the reference and validation
proxies use the same conditional label channel.

The `matched-reference analysis`_ gives the finite-sample
calibration bound for this observation model.

.. _matched-reference analysis: https://github.com/NaokiHamada/simploidal-asymptotic-risk/blob/e70356bc71f7d5da8a37237676688fc3a77458e1/docs/nonparametric_label_calibration.rst


.. _label calibration analysis: https://github.com/NaokiHamada/simploidal-asymptotic-risk/blob/5ae79c5f354d7b4a08485ad38d440a4a55978d1a/docs/noisy_chart_labels.rst
