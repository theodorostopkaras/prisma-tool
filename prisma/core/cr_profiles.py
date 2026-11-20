"""CR attenuation profile data (ζ vs column) for the CR tab."""
import numpy as np

from prisma.core import cr_attenuation as cra
from prisma import state
from prisma.constants import _PARAM_IDX, N_PARAMS
from prisma.core.labels import _atten_disp, _physical_param_value, _sci_label
from prisma.core.grid_stats import _align_depth_profiles


def _tokens_key(tokens):
    return tuple(int(t) for t in tokens)


def _filepath_for_tokens(tokens):
    """Resolve an HDF5 path from a token tuple (main grid, then overlay)."""
    if not tokens:
        return None
    key = _tokens_key(tokens)
    if state._grid:
        path = state._grid.get('files', {}).get(key)
        if path:
            return path
    if state._overlay:
        path = state._overlay.get('files', {}).get(key)
        if path:
            return path
    return None


def _model_profile_label(tokens, include_atten=True):
    """Legend label from model token tuple: n_H, FUV χ, and ζ (optional atten tag)."""
    if not tokens or len(tokens) < N_PARAMS:
        return 'model'
    dens = _physical_param_value('density', tokens[_PARAM_IDX['density']], tokens=tokens)
    fuv = _physical_param_value('fuv', tokens[_PARAM_IDX['fuv']], tokens=tokens)
    zeta = _physical_param_value('crir', tokens[_PARAM_IDX['crir']], tokens=tokens)
    parts = [
        f'n<sub>H</sub> = {_sci_label(dens)} cm\u207b\u00b3',
        f'\u03c7 = {_sci_label(fuv)}',
        f'\u03b6 = {_sci_label(zeta)} s\u207b\u00b9',
    ]
    if include_atten:
        parts.append(f'atten {_atten_disp(tokens[_PARAM_IDX["atten"]])}')
    return ', '.join(parts)


def _cr_atten_profile_label(tokens):
    """Legend label for one CR attenuation model profile."""
    return _model_profile_label(tokens, include_atten=True)


def _plotly_log_range(vmin, vmax):
    """Plotly log-axis ``range`` is in log10(data) units, not linear data values."""
    return [float(np.log10(vmin)), float(np.log10(vmax))]


def _cr_atten_profile_curve(model, x_axis='nh2', extrapolate=True):
    """Return (x, zeta_h2) arrays for one loaded model."""
    if model is None:
        return None, None
    cosray = model.get('cosray')
    if cosray is None:
        return None, None
    zeta = cra.zeta_h2_from_cosray(cosray)
    if x_axis == 'av':
        x = model.get('av')
        x_label_kind = 'av'
    else:
        x = _cr_atten_nh_column(model)
        x_label_kind = 'nh2'
    if x is None:
        return None, None
    x, zeta = _align_depth_profiles(x, zeta)
    x = np.asarray(x, dtype=float)
    zeta = np.asarray(zeta, dtype=float)
    mask = np.isfinite(x) & np.isfinite(zeta) & (x > 0) & (zeta > 0)
    x, zeta = x[mask], zeta[mask]
    if x.size == 0:
        return None, None
    if extrapolate and x_label_kind == 'nh2':
        x, zeta = cra.extrapolate_profile_loglog(x, zeta, x_max=2.0 * cra.DEFAULT_NH2_MAX)
    return x, zeta


def _cr_atten_nh_column(model):
    """N_H = N(H) + 2 N(H₂) profile (KoSens ``CRIR_ratio`` x-axis)."""
    nh2, nh = model.get('nh2_profile'), model.get('nh_profile')
    if nh2 is None:
        return None
    nh2 = np.asarray(nh2, dtype=float)
    if nh is None:
        return 2.0 * nh2
    n = min(nh2.size, len(nh))
    return np.asarray(nh, dtype=float)[:n] + 2.0 * nh2[:n]


def _cr_atten_onset(model, x_axis, stopping_rate):
    """(x, ζ_H2) where N_eff = N(H2) + N(H)/2 first reaches ``stopping_rate`` (KoSens onset)."""
    nh2, nh, cosray = model.get('nh2_profile'), model.get('nh_profile'), model.get('cosray')
    x = model.get('av') if x_axis == 'av' else _cr_atten_nh_column(model)
    if any(v is None for v in (nh2, nh, cosray, x)) or stopping_rate <= 0:
        return None
    n = min(len(nh2), len(nh), len(cosray), len(x))
    hit = np.flatnonzero(cra.effective_column(nh2[:n], nh[:n]) >= stopping_rate)
    if not hit.size:
        return None
    return float(x[hit[0]]), float(cra.zeta_h2_from_cosray(cosray[hit[0]]))
