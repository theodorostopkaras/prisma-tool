"""Spectrum constants and observed-spectrum fit helpers."""
import os

import numpy as np

from prisma.core import obs_spectrum_fits as osf
from prisma.constants import DEFAULT_OBS_V_HIGH, DEFAULT_OBS_V_LOW


_SPECTRUM_GROUP = '/Integrated quantities/Spectrum'
_WAVELENGTH_TO_UM = {'micron': 1.0, 'um': 1.0, 'A': 1e-4, 'nm': 1e-3, 'cm': 1e4, 'm': 1e6}
_FREQUENCY_TO_GHZ = {'Hz': 1e-9, 'MHz': 1e-3, 'GHz': 1.0}
_C_UM_GHZ = 2.99792458e5  # c in µm·GHz: ν[GHz] = c / λ[µm]


# Spectral regimes in µm (IPAC infrared definitions; 91.2 nm = Lyman limit).
# Edges vary between sources; these are for orientation only.
SPECTRAL_REGIMES = (
    ('EUV', 0.01, 0.0912), ('FUV', 0.0912, 0.2), ('NUV', 0.2, 0.4),
    ('Vis', 0.4, 0.7), ('NIR', 0.7, 5.0), ('MIR', 5.0, 25.0),
    ('FIR', 25.0, 350.0), ('sub-mm', 350.0, 1000.0), ('mm', 1000.0, 1e4),
    ('cm', 1e4, 1e6),
)


def _obs_fit_val_err(val, err, decimals=3):
    if not np.isfinite(val):
        return '—'
    if not np.isfinite(err) or err == 0:
        return f'{val:.{decimals}g}'
    return f'{val:.{decimals}g} ± {err:.{decimals}g}'


def _run_obs_spectrum_fit(obs_path, obs_hdu, obs_row_mode, obs_row_index,
                          obs_v_low, obs_v_high, obs_n_gauss, do_fit,
                          amplitudes=None, centers=None, fwhms=None,
                          lock_user=False):
    """Load observational spectrum; optionally run Gaussian fit."""
    path = (obs_path or '').strip()
    if not path or not os.path.isfile(os.path.expanduser(path)):
        return None, None, None

    try:
        row = osf.parse_row_selection(obs_row_mode, obs_row_index)
        v_lo = float(obs_v_low if obs_v_low is not None else DEFAULT_OBS_V_LOW)
        v_hi = float(obs_v_high if obs_v_high is not None else DEFAULT_OBS_V_HIGH)
        hdu = int(obs_hdu if obs_hdu is not None else 1)
        n_g = max(1, int(obs_n_gauss or 1))
    except (TypeError, ValueError) as exc:
        return None, None, str(exc)

    try:
        if do_fit:
            result = osf.spectrum_fitting(
                path, row, v_lo, v_hi, hdu_index=hdu, n_gaussians=n_g,
                amplitudes=amplitudes, centers=centers, fwhms=fwhms,
                lock_user=bool(lock_user))
            return result.v, result.y, result
        v, y, _, _ = osf.extract_spectrum_only(path, row, v_lo, v_hi, hdu_index=hdu)
        return v, y, None
    except Exception as exc:
        return None, None, str(exc)


def _pv_spectrum_ylabel(quantity, bunit='K'):
    if quantity == 'tau':
        return '\u03c4'
    return f'T<sub>mb</sub> ({bunit})'


def _pv_spectrum_hover_y(quantity):
    if quantity == 'tau':
        return '\u03c4 = %{y:.4g}'
    return 'T<sub>mb</sub> = %{y:.4g} K'
