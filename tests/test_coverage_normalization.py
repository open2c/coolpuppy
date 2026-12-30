import numpy as np

from coolpuppy.lib.puputils import norm_coverage


def test_coverage_normalization():
    snip = {"cov_start": [0, 2], "cov_end": [1, 1], "data": np.array([[1, 0], [1, 1]])}
    with np.errstate(all="raise"):
        result = norm_coverage(snip)
    np.testing.assert_allclose(result["data"], [[np.nan, 0], [0.5, 0.5]])
    np.testing.assert_allclose(np.nanmean(result["data"]), 1 / 3)


def test_all_zero_coverage():
    snip = {"cov_start": [0], "cov_end": [0, 0], "data": np.array([[1, 0]])}
    with np.errstate(all="raise"):
        result = norm_coverage(snip)
    np.testing.assert_allclose(result["data"], [[np.nan, 0]])
