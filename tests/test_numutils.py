import warnings

import numpy as np
import pytest

from coolpuppy.lib.numutils import get_enrichment, norm_cis


def test_norm_cis_missing_corner_pixel():
    amap = np.array([[2.0, 0, 0], [0, 6, 0], [0, 0, np.nan]])
    np.testing.assert_allclose(norm_cis(amap, i=1), amap / 2)
    amap[-1, -1] = 4
    np.testing.assert_allclose(norm_cis(amap, i=1), amap / 3)
    np.testing.assert_array_equal(norm_cis(amap, i=0), amap)


def test_enrichment_square_size():
    amap = np.arange(25.0).reshape(5, 5)
    amap[1, 1] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for n in (1, 3, 5):
            start = (5 - n) // 2
            window = amap[start : start + n, start : start + n]
            np.testing.assert_allclose(get_enrichment(amap, n), np.nanmean(window))
    with np.testing.assert_raises(ValueError):
        get_enrichment(amap, 0)
    with np.testing.assert_raises(ValueError):
        get_enrichment(amap, 6)


@pytest.mark.parametrize("n", [2, 4])
def test_enrichment_even_square_is_deprecated(n):
    # Can't be centered in a pileup with an odd size, so it's rounded up
    amap = np.random.default_rng(0).random((5, 5))
    with pytest.warns(FutureWarning, match=f"using {n + 1} instead"):
        enrichment = get_enrichment(amap, n)
    assert enrichment == get_enrichment(amap, n + 1)


def test_enrichment_even_square_in_even_map():
    amap = np.arange(16.0).reshape(4, 4)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        np.testing.assert_allclose(get_enrichment(amap, 2), amap[1:3, 1:3].mean())
