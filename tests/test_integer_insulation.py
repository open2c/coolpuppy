import numpy as np

from coolpuppy.lib.numutils import get_insulation_strength


def test_integer_insulation():
    counts = np.ones((8, 8), dtype=int)
    assert get_insulation_strength(counts) == 1.0
    np.testing.assert_array_equal(counts, np.ones((8, 8)))
