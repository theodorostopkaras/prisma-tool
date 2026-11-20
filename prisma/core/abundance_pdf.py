"""Abundance PDF data (KoSens-style abundance vs ζ/n histograms)."""
import numpy as np
import h5py

from prisma import state
from prisma.constants import _PARAM_IDX, _PLANE_AXIS_SHORT, N_PARAMS, PARAM_DEFS
from prisma.core.axes import _x_raw
from prisma.core.grid_access import _tokens_from_values, tot_col_dens_hdf5_key
from prisma.core.labels import _physical_param_value
from prisma.core.slice_grids import _param_def, get_grid_scalar


def _col_dens_profile_key(species):
    """Per-depth column-density profile key ``cd_prof_<name>`` (KoSens)."""
    return 'cd_prof_' + tot_col_dens_hdf5_key(species)[len('cd_'):]


def _col_dens_profile_from_file(filepath, species):
    """Read the per-depth column-density profile for ``species`` from one file."""
    cache_key = (filepath, species)
    if cache_key in state._col_dens_profile_cache:
        return state._col_dens_profile_cache[cache_key]
    key = _col_dens_profile_key(species)
    prof = None
    if key in state._field_map:
        path, idx = state._field_map[key]
        try:
            with h5py.File(filepath, 'r') as hf:
                arr = np.asarray(hf[path][:], dtype=float)
            arr = np.squeeze(arr)
            idx = int(idx)
            if arr.ndim == 1:
                prof = arr
            elif arr.ndim == 2:
                if idx < arr.shape[1]:
                    prof = arr[:, idx]
                elif idx < arr.shape[0]:
                    prof = arr[idx, :]
        except (OSError, KeyError, TypeError, ValueError):
            prof = None
    state._col_dens_profile_cache[cache_key] = prof
    return prof


# Per-depth x quantities of the abundance PDF: key -> (axis title, log10?).
_APDF_X = {
    'zeta_n': ('log(\u03B6_H / n_H) [cm\u00B3 s\u207B\u00B9]', True),
    'Av': ('A_V [mag]', False),
    'nH': ('log n_H [cm\u207B\u00B3]', True),
    'NH': ('log N_H [cm\u207B\u00B2]', True),
    'NH2': ('log N(H\u2082) [cm\u207B\u00B2]', True),
}


def _apdf_x_raw(model, xvar):
    """Per-depth x values: local ζ_H/n_H (``'zeta_n'``) or a Profiles x quantity."""
    if xvar != 'zeta_n':
        return _x_raw(model, xvar)
    cosray, nH = model.get('cosray'), model.get('nH')
    if cosray is None or nH is None:
        return None
    c, p = np.asarray(cosray, dtype=float), np.asarray(nH, dtype=float)
    n = min(c.size, p.size)
    with np.errstate(divide='ignore', invalid='ignore'):
        return c[:n] / p[:n]


def _abundance_xy(x_arr, y_arr, log_x=True):
    """(x or log10 x, log10 abundance) for valid depth points."""
    x = np.asarray(x_arr, dtype=float)
    y = np.asarray(y_arr, dtype=float)
    n = min(x.size, y.size)
    if n == 0:
        return np.zeros(0), np.zeros(0)
    x, y = x[:n], y[:n]
    valid = np.isfinite(x) & np.isfinite(y) & (y > 0) & ((x > 0) if log_x else True)
    if not np.any(valid):
        return np.zeros(0), np.zeros(0)
    return (np.log10(x[valid]) if log_x else x[valid]), np.log10(y[valid])


def _binned_profile(x, y, n_bins=50, statistic='mean'):
    """KoSens ``_binned_profile``: statistic of y within equal-width x bins."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.size == 0:
        return np.zeros(0), np.zeros(0)
    edges = np.linspace(x.min(), x.max(), int(n_bins) + 1)
    ids = np.digitize(x, edges)
    func = np.median if statistic == 'median' else np.mean
    bx, by = [], []
    for b in range(1, int(n_bins) + 1):
        mask = ids == b
        if np.any(mask):
            bx.append(func(x[mask]))
            by.append(func(y[mask]))
    return np.asarray(bx), np.asarray(by)


def _apdf_split_value(model, tokens, split_key):
    """Panel value of one model: log10 of the split parameter (None = no split)."""
    if split_key not in _PARAM_IDX:
        return None
    if split_key == 'crir':
        cosray = model.get('cosray')
        v = float(np.asarray(cosray, dtype=float)[0]) if cosray is not None \
            and np.size(cosray) else np.nan
    else:
        v = _physical_param_value(split_key, tokens[_PARAM_IDX[split_key]], tokens=tokens)
    if not _param_def(split_key)['logscale']:
        return round(float(v), 2) if np.isfinite(v) else None
    return round(float(np.log10(v)), 1) if np.isfinite(v) and v > 0 else None


def _apdf_split_title(split_key, v):
    pdef = _param_def(split_key)
    sym = '\u03B6_H' if split_key == 'crir' else _PLANE_AXIS_SHORT[split_key][1]
    unit = f' {pdef["unit"]}' if pdef['unit'] else ''
    return f'{sym} = 10^{v:.1f}{unit}' if pdef['logscale'] else f'{sym} = {v:g}{unit}'



_APDF_YLABEL = {
    'rel': 'log \u03C7 (n/n_H)',
    'number': 'log n [cm\u207B\u00B3]',
    'column': 'log N [cm\u207B\u00B2]',
}


def _grid_trend_data(values, quantity, x_param, line_param):
    """One grid scalar per model of the (``x_param``, ``line_param``) subgrid.

    Every other parameter is held at the slider tokens.  ``quantity`` is any
    ``get_grid_scalar`` key (``species:X``, ``cdens:X``, ``colavg:X``, ``tgas_col``, …).
    Returns ``dict(x, line, val)`` with ``x`` / ``line`` log10 of the physical values.
    """
    if not (state._grid and state._grid.get('has_hdf5')) or x_param == line_param:
        return None
    base = _tokens_from_values(values)
    if base is None:
        return None
    ix, il = _PARAM_IDX[x_param], _PARAM_IDX[line_param]
    fixed = [(i, base[i]) for i in range(N_PARAMS) if i not in (ix, il)]
    xdef, ldef = PARAM_DEFS[ix], PARAM_DEFS[il]
    rows = []
    for tokens, path in (state._grid.get('files') or {}).items():
        if any(tokens[i] != tok for i, tok in fixed):
            continue
        rows.append((float(np.log10(xdef['decode'](tokens[ix]))),
                     float(np.log10(ldef['decode'](tokens[il]))),
                     get_grid_scalar(path, quantity)))
    if not rows:
        return None
    x, line, val = (np.array(c, dtype=float) for c in zip(*rows))
    return dict(x=x, line=line, val=val)
