"""Cube viewer helpers: velocity windows, selections, fit guesses."""
import numpy as np

from prisma.core import obs_spectrum_fits as osf
from prisma.core import line_catalog as lc
from prisma.constants import (
    DEFAULT_CUBE_LINECAT, DEFAULT_CUBE_MAP_METRIC, DEFAULT_CUBE_SPEC_MODE, DEFAULT_OBS_V_HIGH,
    DEFAULT_OBS_V_LOW
)


def _cv_velocity_window(v_low, v_high):
    lo = float(v_low if v_low is not None else DEFAULT_OBS_V_LOW)
    hi = float(v_high if v_high is not None else DEFAULT_OBS_V_HIGH)
    if lo > hi:
        lo, hi = hi, lo
    return lo, hi


def _cv_spec_mode(spec_mode):
    mode = (spec_mode or DEFAULT_CUBE_SPEC_MODE).strip().lower()
    return 'mean' if mode == 'mean' else 'pixel'


def _cv_row_selection(cube, selection, spec_mode='pixel'):
    """Rows for the displayed spectrum: whole map, or the click / lasso selection."""
    if _cv_spec_mode(spec_mode) == 'mean':
        return list(range(int(cube.n_spectra)))
    if not selection:
        return []
    rows = selection.get('rows') or []
    out = []
    for r in rows:
        try:
            ri = int(r)
        except (TypeError, ValueError):
            continue
        if 0 <= ri < cube.n_spectra:
            out.append(ri)
    return out


def _cv_map_metric(metric):
    return (metric or DEFAULT_CUBE_MAP_METRIC).strip().lower()


def _cv_channel_marks(nchan):
    """Sparse slider marks so a 170-channel cube stays readable."""
    n = max(int(nchan or 1), 1)
    last = n - 1
    marks = {0: '0'}
    if last > 0:
        marks[last] = str(last)
        mid = last // 2
        if mid not in marks:
            marks[mid] = str(mid)
    return marks


_CV_CHMAP_COLS = 5
_CV_CHMAP_ROW_PX = 270


def _cv_float(x):
    try:
        f = float(x)
    except (TypeError, ValueError):
        return None
    return f if np.isfinite(f) else None


def _cv_identify_window_lines(cube, line_catalog, v_source, eu_max):
    """Catalog lines whose observed frequency falls in the cube's spectral window."""
    win = None if cube is None else cube.freq_window_ghz()
    line_rows, line_err = [], None
    if win is not None:
        try:
            eu = float(eu_max) if eu_max not in (None, '') else None
        except (TypeError, ValueError):
            eu = 150.0
        try:
            vsrc = float(v_source) if v_source is not None else 0.0
        except (TypeError, ValueError):
            vsrc = 0.0
        line_rows, line_err = lc.identify_lines(
            win[0], win[1], catalog=line_catalog or DEFAULT_CUBE_LINECAT,
            v_source_kms=vsrc, eu_max_k=eu)
    return win, line_rows, line_err


def _fit_guess_values(fit_result):
    """Fitted Peak / v0 / FWHM per component, rounded for the guess boxes; None if no fit."""
    if fit_result is None:
        return None
    return {
        'amp': [float(f'{a:.4g}') for a in fit_result.amplitudes],
        'v0': [round(float(c), 3) for c in fit_result.centers],
        'fwhm': [round(float(osf.sigma_to_fwhm(sg)), 3) for sg in fit_result.sigmas],
    }


_GUESS_KEYS = ('amp', 'v0', 'fwhm')


def _same_number(a, b):
    try:
        a, b = float(a), float(b)
    except (TypeError, ValueError):
        return False
    return abs(a - b) <= 1e-9 * max(1.0, abs(b))


def _is_auto_box(value, shown, i):
    """A box is 'auto' when empty or still showing the number the last fit put there."""
    return value in (None, '') or (i < len(shown) and _same_number(value, shown[i]))


def user_guesses(columns, shown):
    """Starting values for the fit: only numbers the user typed or changed.
    Boxes that are empty or still show the last fitted number count as auto
    (None), so every new fit starts from a fresh auto-guess of the current spectrum."""
    shown = shown or {}
    return [[None if _is_auto_box(v, shown.get(k) or [], i) else v
             for i, v in enumerate(col or [])]
            for k, col in zip(_GUESS_KEYS, columns)]


def _fmt_cv(val, unit='', decimals=3):
    if val is None:
        return '—'
    try:
        x = float(val)
    except (TypeError, ValueError):
        return '—'
    if not np.isfinite(x):
        return '—'
    text = f'{x:.{decimals}g}'
    return f'{text} {unit}'.strip()
