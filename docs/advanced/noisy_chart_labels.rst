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
The proxy channel acts independently of branch measurement error
in this example. For a label computed from the same noisy coordinates
used to assign the branch, first verify the conditional error model.

.. _label calibration analysis: https://github.com/NaokiHamada/simploidal-asymptotic-risk/blob/5ae79c5f354d7b4a08485ad38d440a4a55978d1a/docs/noisy_chart_labels.rst
