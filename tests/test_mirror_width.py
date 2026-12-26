import numpy as np

from coolpuppy.lib.numutils import _copy_array_halves


def test_mirror_width():
    for width, expected in [(4, [3, 2, 2, 3]), (5, [4, 3, 2, 3, 4])]:
        data = np.arange(width)[None, :]
        assert _copy_array_halves(data) is data
        np.testing.assert_array_equal(data[0], expected)
