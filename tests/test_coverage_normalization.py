import numpy as np

from coolpuppy.lib.puputils import norm_coverage


def test_coverage_normalization():
    snip = {"cov_start": [0, 2], "cov_end": [1, 1], "data": np.ones((2, 2))}
    with np.errstate(all="raise"):
        result = norm_coverage(snip)
    np.testing.assert_allclose(result["data"], [[0, 0], [0.5, 0.5]])
