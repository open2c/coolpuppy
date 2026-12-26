import numpy as np

from coolpuppy.lib.numutils import get_domain_score


def test_masked_domain_score():
    pileup = np.ones((9, 9))
    pileup[3:6, 3:6] = 2
    pileup[3, 3:6] = np.nan
    pileup[0, 3] = np.nan
    np.testing.assert_allclose(get_domain_score(pileup), 2)
