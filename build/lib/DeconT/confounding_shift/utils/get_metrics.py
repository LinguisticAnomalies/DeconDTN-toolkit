import statsmodels.api as sm
import numpy as np


def get_regression(x, y):
    x = sm.add_constant(x)

    lr_fit = sm.OLS(y, x)
    results = lr_fit.fit()

    return results.params[-1], results


def get_coefLog10(x, y):
    x = np.log10(x)
    x = sm.add_constant(x)

    lr_fit = sm.OLS(y, x)
    results = lr_fit.fit()

    return results.params[-1], results
