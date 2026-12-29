# -*- coding: utf-8 -*-
import warnings

import numpy as np
from cooltools import numutils as ctutils


def _copy_array_halves(x):
    half = x.shape[1] // 2
    x[:, :half] = np.fliplr(x[:, x.shape[1] - half :])
    return x


def corner_cv(amap, i=4):
    """Get coefficient of variation for upper left and lower right corners of a pileup
    to estimate how noisy it is

    Parameters
    ----------
    amap : 2D array
        Pileup.
    i : int, optional
        How many bins to use from each upper left and lower right corner: final corner
        shape is i^2.
        The default is 4.

    Returns
    -------
    CV : float
        Coefficient of variation for the corner pixels.

    """
    corners = np.concatenate((amap[0:i, 0:i], amap[-i:, -i:]))
    corners = corners[np.isfinite(corners)]
    return np.std(corners) / np.mean(corners)


def norm_cis(amap, i=3):
    """Normalize the pileup by mean of pixels from upper left and lower right corners

    Parameters
    ----------
    amap : 2D array
        Pileup.
    i : int, optional
        How many bins to use from each upper left and lower right corner: final corner
        shape is i^2. 0 will not normalize.
        The default is 3.

    Returns
    -------
    amap : 2D array
        Normalized pileup.

    """
    if i > 0:
        corners = np.concatenate((amap[:i, :i], amap[-i:, -i:]))
        return amap / np.nanmean(corners)
    else:
        return amap


def get_enrichment(amap, n):
    """Get values from the center of a pileup for a square with side *n*

    Parameters
    ----------
    amap : 2D array
        Pileup.
    n : int
        Side of the central square to use. Has to be odd for pileups with an odd
        size (all pileups created by coolpuppy), otherwise the square can't be
        centered. Even values are rounded up to the next odd number with a warning,
        and will raise an error in a future version.

    Returns
    -------
    enrichment : float
        Mean of the pixels in the central square.

    """
    if not 1 <= n <= min(amap.shape):
        raise ValueError(f"Central square side must be between 1 and {min(amap.shape)}")
    if n % 2 == 0 and all(size % 2 == 1 for size in amap.shape):
        warnings.warn(
            f"A central square with an even side ({n}) can't be centered in a pileup "
            f"with an odd size, using {n + 1} instead. Even values will raise an "
            "error in a future version",
            FutureWarning,
            stacklevel=2,
        )
        n += 1
    row, col = ((size - n) // 2 for size in amap.shape)
    return np.nanmean(amap[row : row + n, col : col + n])


def _flank_pixels(size, flank):
    """Number of pixels on each side of a rescaled pileup of `size` pixels that
    correspond to the padding, when the ROI was padded by `flank` x its own length
    on each side (i.e. the ROI is 1 / (2 * flank + 1) of the total width)."""
    fp = int(round(size * flank / (2 * flank + 1)))
    if fp < 1 or 2 * fp >= size:
        raise ValueError(
            f"Can't separate the central domain from its flanks with rescale_flank={flank}"
            f" and a {size}x{size} pileup"
        )
    return fp


def get_local_enrichment(amap, flank=1):
    """Get values for a square from the central part of a pileup, ignoring padding

    Parameters
    ----------
    amap : 2D array
        Pileup.
    flank : float
        Relative padding used (rescale_flank), i.e. if 1 the central third is used,
        if 2 the central fifth is used, if 0.5 the central half.
        The default is 1.

    Returns
    -------
    enrichment : float
        Mean of the pixels in the central square.

    """
    c = _flank_pixels(amap.shape[0], flank)
    return np.nanmean(amap[c:-c, c:-c])


def get_domain_score(amap, flank=1):
    """Divide sum of values in a square from the central part of a matrix by the upper
    and right rectangles corresponding to interactions of the central region with
    its surroundings.

    Parameters
    ----------
    amap : 2D array
        Pileup.
    flank : float
        Relative padding used (rescale_flank), i.e. if 1 the central third is used,
        if 2 the central fifth is used, if 0.5 the central half.
        The default is 1.

    Returns
    -------
    score : float
        Domain score.

    """
    c = _flank_pixels(amap.shape[0], flank)
    central = np.nanmean(amap[c:-c, c:-c])
    top = amap[:c, c:-c]
    right = amap[c:-c, -c:]
    count = np.count_nonzero(~np.isnan(top)) + np.count_nonzero(~np.isnan(right))
    if count == 0:
        return np.nan
    return central / ((np.nansum(top) + np.nansum(right)) / count)


def get_insulation_strength(amap, ignore_central=0, ignore_diags=2):
    """Divide values in upper left and lower right corners over upper right and lower
    left, ignoring the central bins.

    Parameters
    ----------
    amap : 2D array
        Pileup.
    ignore_central : int, optional
        How many central bins to ignore. Has to be odd or 0. The default is 0.

    Returns
    -------
    float
        Insulation strength.

    """
    if ignore_diags and np.issubdtype(amap.dtype, np.integer):
        amap = amap.astype(float)
    for d in range(ignore_diags):
        amap = ctutils.fill_diag(amap, np.nan, d)
        if d != 0:
            amap = ctutils.fill_diag(amap, np.nan, -d)
    if ignore_central != 0 and ignore_central % 2 != 1:
        raise ValueError(f"ignore_central has to be odd (or 0), got {ignore_central}")
    i = (amap.shape[0] - ignore_central) // 2
    intra = np.nanmean(np.concatenate([amap[:i, :i].ravel(), amap[-i:, -i:].ravel()]))
    inter = np.nanmean(np.concatenate([amap[:i, -i:].ravel(), amap[-i:, :i].ravel()]))
    return intra / inter


def _prepare_single(item):
    """(Deprecated) Generate enrichment and corner CV, reformat into a list

    Parameters
    ----------
    item : tuple
        Key, (n, pileup).

    Returns
    -------
    list
        Concatenated list of key, n, enrichment1, enrichment3, cv3, cv5.

    """
    key, (n, amap) = item
    enr1 = get_enrichment(amap, 1)
    enr3 = get_enrichment(amap, 3)
    cv3 = corner_cv(amap, 3)
    cv5 = corner_cv(amap, 5)
    return list(key) + [n, enr1, enr3, cv3, cv5]
