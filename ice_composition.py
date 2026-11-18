"""Ice (grain-mantle) composition over the model grid.

Ice species are the grain-surface species, named with a ``J`` prefix in both
KOSMA-τ and Meudon networks (``JH2O``, ``JCO``, ``JCO2``, ``JCH3OH``, …).

For one model the share of ice species *i* in the total ice is the number
fraction of the clump-integrated ice

    f_i = X_i / Σ_j X_j,    X_i = ∫ n_i dV / ∫ n_H dV    (dimensionless)

where the sum runs over every ``J`` species in the network (atoms, radicals
and isotopologues included). The common 1/M_H normalisation of X cancels, so
f_i is the fraction of all ice molecules/atoms (by number, not by mass) that
are species *i*. Σ_i f_i = 1 in every model that has ice.
"""

import numpy as np


def ice_species(species):
    """Grain-surface species (``J`` + at least one character) in network order."""
    return [s for s in species if len(s) > 1 and s.startswith('J')]


def ice_fractions(x_by_species):
    """Number fraction of each ice species in the total ice.

    Parameters
    ----------
    x_by_species : dict[str, array_like]
        Clump-integrated abundance X_i (any common normalisation) per ice
        species; all arrays share one shape (e.g. a 2-D grid slice).

    Returns
    -------
    names : list[str]
    frac : ndarray, shape (n_species, *grid_shape)
        f_i = X_i / Σ_j X_j. NaN where any X_i is non-finite (missing model)
        or the total ice is not positive — no partial sums are reported.
    total : ndarray, shape grid_shape
        Σ_j X_j (NaN where undefined).
    """
    names = list(x_by_species)
    if not names:
        return [], np.empty((0,)), np.empty((0,))
    stack = np.stack([np.asarray(x_by_species[s], dtype=float) for s in names])
    total = stack.sum(axis=0)  # NaN propagates: a missing species voids the cell
    valid = np.isfinite(total) & (total > 0)
    total = np.where(valid, total, np.nan)
    with np.errstate(invalid='ignore', divide='ignore'):
        frac = np.where(valid, stack / total, np.nan)
    return names, frac, total


def dominant_ice(frac):
    """Index of the largest ice fraction per cell (-1 where undefined)."""
    if frac.size == 0:
        return np.empty(frac.shape[1:], dtype=int)
    defined = np.isfinite(frac).all(axis=0)
    idx = np.argmax(np.where(np.isfinite(frac), frac, -np.inf), axis=0)
    return np.where(defined, idx, -1)


def slice_mean_fractions(frac):
    """Mean f_i over the models of a slice (each model weighted equally).

    Σ_i of the result is 1 because every defined cell sums to 1.
    """
    flat = frac.reshape(frac.shape[0], -1)
    defined = np.isfinite(flat).all(axis=0)
    if not defined.any():
        return np.full(frac.shape[0], np.nan)
    return flat[:, defined].mean(axis=1)
