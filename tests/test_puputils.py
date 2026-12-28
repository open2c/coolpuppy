import pandas as pd
import pytest

from coolpuppy.lib.puputils import bin_distance


@pytest.mark.parametrize(
    "distance, band",
    [
        (0, (0, 50000)),
        (1, (0, 50000)),
        (49999, (0, 50000)),
        (50000, (50000, 100000)),
        (50001, (50000, 100000)),
        (100000, (100000, 200000)),
        (150000, (100000, 200000)),
    ],
)
def test_bin_distance_band_includes_its_lower_edge(distance, band):
    snip = bin_distance(pd.Series({"chrom1": "chr1", "distance": distance}))
    assert snip["distance_band"] == band


def test_bin_distance_custom_edges():
    edges = [0, 10, 20]
    bands = [
        bin_distance(pd.Series({"chrom1": "chr1", "distance": d}), band_edges=edges)[
            "distance_band"
        ]
        for d in (0, 9, 10, 19)
    ]
    assert bands == [(0, 10), (0, 10), (10, 20), (10, 20)]
