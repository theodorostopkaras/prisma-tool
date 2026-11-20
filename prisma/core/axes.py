"""Depth-profile x axes, theme parsing and H/H₂ transition location."""
import numpy as np
from scipy.integrate import cumulative_trapezoid

from prisma import state
from prisma.constants import (
    DEFAULT_GRID_COLORMAP, DEFAULT_PLOT_THEME, GRID_COLORMAP_OPTIONS, PC_TO_CM, PLOT_THEMES
)


def _parse_plot_theme(value):
    return value if value in PLOT_THEMES else DEFAULT_PLOT_THEME


def _parse_grid_colorscale(value):
    allowed = {o['value'] for o in GRID_COLORMAP_OPTIONS}
    return value if value in allowed else DEFAULT_GRID_COLORMAP


def _theme_colors(theme='light'):
    return PLOT_THEMES.get(_parse_plot_theme(theme), PLOT_THEMES['light'])


def _parse_x_min(value):
    """Lower x-axis limit: a positive finite float, or None for the full HDF5 axis."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) and v > 0 else None


# xvar -> (axis title, hover name)
_XLABELS = {
    'Av': ('A<sub>V</sub> (mag)', 'A_V'),
    'nH': ('n<sub>H</sub> (cm<sup>-3</sup>)', 'n_H'),
    'depth': ('depth from surface (pc)', 'depth'),
    'NH': ('N<sub>H</sub> (cm<sup>-2</sup>)', 'N_H'),
    'NH2': ('N(H<sub>2</sub>) (cm<sup>-2</sup>)', 'N(H2)'),
}


def _x_raw(model, xvar):
    """Unmasked x-axis values for ``xvar``, or None when the model lacks the column.

    ``depth`` = r_max − r (pc); ``NH`` = ∫ n_H dl from the surface (cm⁻²).
    """
    if xvar in ('depth', 'NH'):
        radius = model.get('radius')
        if radius is None or not np.size(radius):
            return None
        radius = np.asarray(radius, dtype=float)
        if np.nanmax(radius) > 1e15:          # stored in cm
            radius = radius / PC_TO_CM
        depth = np.nanmax(radius) - radius
        if xvar == 'depth':
            return depth
        nH = model.get('nH')
        if nH is None or np.size(nH) != depth.size:
            return None
        order = np.argsort(depth)
        col = np.empty_like(depth)
        col[order] = cumulative_trapezoid(np.asarray(nH, dtype=float)[order],
                                          depth[order] * PC_TO_CM, initial=0.0)
        return col
    key = {'nH': 'nH', 'NH2': 'nh2_profile'}.get(xvar, 'av')
    arr = model.get(key)
    return None if arr is None or not np.size(arr) else np.asarray(arr, dtype=float)


def _xvals(model, xvar, xscale, x_min=None):
    """Return (x_array, x_label, x_type, x_range) with an explicit axis range.

    For ``type='log'`` Plotly expects ``range`` in log10 units.  For linear axes
    the range is in physical data units.

    ``x_min`` hides samples below it (any quantity); ``None`` keeps every HDF5
    sample (log axes still omit non-positive values, which cannot be drawn).
    A quantity missing from the model falls back to A_V, noted in the label.
    """
    xv = _x_raw(model, xvar)
    xl = _XLABELS.get(xvar, _XLABELS['Av'])[0]
    if xv is None:
        xv = np.asarray(model['av'], dtype=float)
        xl = f"{_XLABELS['Av'][0]}  ({_XLABELS.get(xvar, ('', xvar))[1]} not in this model)"
        x_min = None

    floor = _parse_x_min(x_min)
    if floor is not None:
        xv = np.where(xv >= floor, xv, np.nan)

    pos = xv[np.isfinite(xv) & (xv > 0)]
    if xscale == 'log' and pos.size:
        xv = np.where(np.isfinite(xv) & (xv > 0), xv, np.nan)
        lo_exp = float(np.floor(np.log10(pos.min())))
        if floor is not None:
            lo_exp = max(lo_exp, np.log10(floor))
        xrange = [lo_exp, float(np.ceil(np.log10(pos.max())))]
        xtype = 'log'
    else:
        finite = xv[np.isfinite(xv)]
        if finite.size:
            lo = float(np.nanmin(finite))
            hi = float(np.nanmax(finite))
        else:
            lo, hi = (floor if floor is not None else 0.0), 1.0
        if floor is not None:
            lo = max(lo, floor)
        if not np.isfinite(hi) or hi <= lo:
            hi = lo * 1.02 if lo else 1.0
        xrange = [lo, hi * 1.02]
        xtype = 'linear'
    return xv, xl, xtype, xrange


def _x_array(model, xvar, xscale, x_min=None):
    """x-array for a model, masked consistently with ``_xvals`` (for overlays)."""
    xv = _x_raw(model, xvar)
    if xv is None:
        return None
    floor = _parse_x_min(x_min)
    if floor is not None:
        xv = np.where(xv >= floor, xv, np.nan)
    if xscale == 'log':
        xv = np.where(np.isfinite(xv) & (xv > 0), xv, np.nan)
    return xv


def find_h_h2_transition(model, xvar):
    """x-coordinate (Av or nH) where x(H) = x(H2) (first crossing)."""
    idx_h = state._grid['species_idx'].get('H')
    idx_h2 = state._grid['species_idx'].get('H2')
    rel = model.get('rel') if model else None
    if idx_h is None or idx_h2 is None or rel is None or rel.ndim != 2:
        return None
    if idx_h >= rel.shape[1] or idx_h2 >= rel.shape[1]:
        return None
    ab_h = rel[:, idx_h].astype(float)
    ab_h2 = rel[:, idx_h2].astype(float)
    xv = _x_raw(model, xvar)
    if xv is None:
        return None

    diff = ab_h - ab_h2
    for i in range(len(diff) - 1):
        if diff[i] >= 0 > diff[i + 1]:
            x0, x1 = float(xv[i]), float(xv[i + 1])
            d0, d1 = float(diff[i]), float(diff[i + 1])
            frac = -d0 / (d1 - d0) if abs(d1 - d0) > 1e-100 else 0.5
            if x0 > 0 and x1 > 0:
                return 10 ** (np.log10(x0) + frac * (np.log10(x1) - np.log10(x0)))
            return x0 + frac * (x1 - x0)
    return None


def add_h_h2_vline(fig, x_cross, theme='light'):
    if x_cross is None:
        return
    t = _theme_colors(theme)
    fig.add_shape(type='line', xref='x', yref='paper',
                  x0=x_cross, x1=x_cross, y0=0, y1=1,
                  line=dict(color=t['vline'], width=1, dash='dot'))


def _temperature(model, key, yscale):
    arr = model.get(key) if model else None
    if arr is None:
        return None
    arr = np.asarray(arr, dtype=float)
    if arr.size == 0:
        return None
    if yscale == 'log':
        arr = np.where(arr > 0, arr, np.nan)
    return arr


_RATE_YLABEL = '\u0393, \u039B (erg cm<sup>-3</sup> s<sup>-1</sup>)'

_RATE_YLABEL_heating = '\u0393 (erg cm<sup>-3</sup> s<sup>-1</sup>)'
_RATE_YLABEL_cooling = '\u039B (erg cm<sup>-3</sup> s<sup>-1</sup>)'


_DASH_CYCLE = ['solid', 'dot', 'dash', 'dashdot']


_REACT_YLABEL = 'rate (cm<sup>-3</sup> s<sup>-1</sup>)'


def _reaction_y_range(ys_list, yscale, decade_pad=1.0):
    """Y-axis range from the currently displayed (top-N) reaction rates.

    Uses the raw min/max of those series (no filtering of small values), then
    pads by ``decade_pad`` orders of magnitude on both ends.  For log axes the
    returned range is in log10 units (Plotly convention).
    """
    chunks = []
    for y in ys_list:
        if y is None:
            continue
        vals = np.asarray(y, dtype=float)
        vals = vals[np.isfinite(vals)]
        if yscale == 'log':
            vals = vals[vals > 0]
        if vals.size:
            chunks.append(vals)
    if not chunks:
        return None
    allv = np.concatenate(chunks)
    lo, hi = float(np.min(allv)), float(np.max(allv))
    if not np.isfinite(lo) or not np.isfinite(hi):
        return None
    if yscale == 'log':
        if lo <= 0 or hi <= 0:
            return None
        return [float(np.log10(lo)) - decade_pad,
                float(np.log10(hi)) + decade_pad]
    # Linear: one decade of headroom around the data span.
    if hi <= 0 and lo <= 0:
        return [hi * 10.0 ** decade_pad, lo / 10.0 ** decade_pad]
    if lo <= 0:
        return [lo - abs(hi) * (10.0 ** decade_pad - 1), hi * 10.0 ** decade_pad]
    return [lo / 10.0 ** decade_pad, hi * 10.0 ** decade_pad]
