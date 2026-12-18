import numpy as np

from coolpuppy.lib.numutils import norm_cis


def test_norm_cis_missing_corner_pixel():
    amap = np.array([[2.0, 0, 0], [0, 6, 0], [0, 0, np.nan]])
    np.testing.assert_allclose(norm_cis(amap, i=1), amap / 2)
    amap[-1, -1] = 4
    np.testing.assert_allclose(norm_cis(amap, i=1), amap / 3)
    np.testing.assert_array_equal(norm_cis(amap, i=0), amap)
