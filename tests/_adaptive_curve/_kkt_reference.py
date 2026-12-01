"""High-precision reference predictions for kernel regression tests."""

import mpmath as mp  # type: ignore[import-untyped]
import numpy as np


def kkt_prediction(matrix, trend, values, cross, prediction_trend):
    """Solve the full covariance and trend system independently at 80 digits."""
    p = trend.shape[1]
    saddle = np.block([[matrix, trend], [trend.T, np.zeros((p, p))]])
    evaluation = np.column_stack((cross, prediction_trend))
    output = np.empty((len(cross), values.shape[1]))
    with mp.workdps(80):
        system = mp.matrix(saddle.tolist())
        for column in range(values.shape[1]):
            solution = list(mp.lu_solve(system, mp.matrix([*values[:, column], *([0] * p)])))
            for i, row in enumerate(evaluation):
                output[i, column] = float(mp.fdot(row.tolist(), solution))
    return output
