"""Carbon budget of one model: share of the carbon held by each carrier vs depth.

At every depth point the carbon in species *i* is N_C(i) · n_i, with N_C the number of
¹²C atoms in the species name and n_i [cm⁻³] its density. The budget is the fraction

    f_i(z) = N_C(i) n_i(z) / Σ_j N_C(j) n_j(z)        (dimensionless, Σ_i f_i = 1)

over every carbon-bearing species of the network, gas (``C+``, ``CO``, …) and ice (``J``
prefix). Normalising by the local carbon sum rather than by the elemental abundance makes
the result independent of the n_H / n_tot convention; in a converged model the sum equals
the elemental ¹²C abundance (KOSMA-τ XDR test node x4: closure 1.4e-3).

Names are KOSMA-τ species names (upper case). ¹³C isotopologues (``13C…``, ``C13CH``) count
only their ¹²C atoms, so they are a small part of "other" (¹³C/¹²C ≈ 1/67). A single digit
after C is a multiplier (``C2H2`` → 2); a two-digit number is an isotope label of the next
atom (``C18O`` → 1). ``CL``/``CA`` (chlorine, calcium) and the electron (``ELECTR``) are not
carbon. Meudon isotope markers (``C*``) are not recognised.
"""
import re

import numpy as np

_C_ATOM = re.compile(r'C(?![LA])(\d(?!\d))?')


def carbon_atoms(name):
    """Number of ¹²C atoms in a KOSMA-τ species name (0 for non-carbon species)."""
    if name in ('ELECTR', 'e-'):
        return 0
    core = re.sub(r'13C', '', re.sub(r'^J', '', name))
    return sum(int(m) if m else 1 for m in _C_ATOM.findall(core))


def carbon_budget(dens, species_idx, top=8):
    """Fraction of the carbon in each carrier at every depth point.

    Parameters
    ----------
    dens : ndarray, shape (n_depth, n_species)
        Number densities [cm⁻³] (relative densities work too: the common factor cancels).
    species_idx : dict[str, int]
        Species name → column of ``dens``.
    top : int
        Carriers kept by name, ranked by their largest fraction over depth; the rest are
        summed into ``other gas`` and ``other ices``. No carrier is dropped: Σ f = 1.

    Returns
    -------
    labels : list[str]
    frac : ndarray, shape (len(labels), n_depth)
        NaN at depths where the carbon sum is not positive or not finite.
    """
    dens = np.asarray(dens, dtype=float)
    carriers = {s: carbon_atoms(s) for s, i in species_idx.items()
                if dens.ndim == 2 and i < dens.shape[1]}
    carriers = {s: k for s, k in carriers.items() if k}
    if not carriers:
        return [], np.empty((0, dens.shape[0] if dens.ndim == 2 else 0))
    names = list(carriers)
    carbon = np.stack([carriers[s] * dens[:, species_idx[s]] for s in names])
    total = carbon.sum(axis=0)
    valid = np.isfinite(total) & (total > 0)
    with np.errstate(invalid='ignore', divide='ignore'):
        frac = np.where(valid, carbon / np.where(valid, total, 1.0), np.nan)

    peak = np.max(np.where(np.isfinite(frac), frac, -1.0), axis=1)
    order = list(np.argsort(-peak, kind='stable'))
    keep = order[:top]
    labels = [names[i] for i in keep]
    rows = [frac[i] for i in keep]
    for lab, is_ice in (('other gas', False), ('other ices', True)):
        rest = [i for i in order[top:] if names[i].startswith('J') == is_ice]
        if rest:
            labels.append(lab)
            rows.append(frac[rest].sum(axis=0))
    return labels, np.array(rows)
