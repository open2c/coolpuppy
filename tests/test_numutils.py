import numpy as np

from coolpuppy.lib.numutils import norm_cis


def test_norm_cis_missing_corner_pixel():
    amap = np.array([[2.0, 0, 0], [0, 6, 0], [0, 0, np.nan]])
    np.testing.assert_allclose(norm_cis(amap, i=1), amap / 2)
    amap[-1, -1] = 4
    np.testing.assert_allclose(norm_cis(amap, i=1), amap / 3)
    np.testing.assert_array_equal(norm_cis(amap, i=0), amap)


def test_enrichment_square_size():
    from coolpuppy.lib.numutils import get_enrichment

    amap = np.arange(25.0).reshape(5, 5)
    amap[1, 1] = np.nan
    for n in (1, 2, 3, 5):
        start = (5 - n) // 2
        window = amap[start : start + n, start : start + n]
        np.testing.assert_allclose(get_enrichment(amap, n), np.nanmean(window))
    with np.testing.assert_raises(ValueError):
        get_enrichment(amap, 0)
    with np.testing.assert_raises(ValueError):
        get_enrichment(amap, 6)
