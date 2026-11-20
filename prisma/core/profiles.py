"""Depth-profile reading from per-model HDF5 files."""
import numpy as np
import h5py

from prisma import state
from prisma.constants import (
    COOLING_PATH, DENS_PATH, HEATING_PATH, KEY_AV, KEY_COSRAY, KEY_NELECTR, KEY_NH,
    KEY_NH2_PROFILE, KEY_NHI_PROFILE, KEY_RADIUS, KEY_TDUST, KEY_TGAS, RELDENS_PATH
)
from prisma.core.grid_access import _hdf5_wanted_field_map


# Newer KOSMA-τ stores the ζ(r) profile as ``zeta_local`` (Auxiliary) instead of a
# ``cosray`` column in Gas state; a grid can mix both layouts (KoSens fd03c61).
_FIELD_FALLBACKS = {KEY_COSRAY: ('zeta_local',)}
_PROFILE_FIELD_KEYS = {KEY_NH, KEY_AV, KEY_TGAS, KEY_TDUST, KEY_NELECTR, KEY_COSRAY,
                       'zeta_local', KEY_NH2_PROFILE, KEY_NHI_PROFILE, KEY_RADIUS}


def _read_field(hf, key, fmap=None):
    """Read a full depth profile for a metadata field key.

    ``fmap`` is this file's own field map (column layouts differ between files of
    one grid); it defaults to the grid-wide ``_field_map``.
    """
    fmap = state._field_map if fmap is None else fmap
    for name in (key, *_FIELD_FALLBACKS.get(key, ())):
        if name not in fmap:
            continue
        path, idx = fmap[name]
        try:
            arr = np.asarray(hf[path][:], dtype=float)
        except (KeyError, TypeError, OSError, ValueError):
            return None
        if arr.ndim == 1:
            return arr
        return arr[:, idx] if idx < arr.shape[1] else None
    return None


def _read_optional(hf, path):
    """Read a dataset that may be absent; return None on failure."""
    try:
        return np.asarray(hf[path][:], dtype=float)
    except (KeyError, TypeError):
        return None


def _relative_from_number_densities(dens, nH):
    """Convert n(species) [cm⁻³] to x = n / n_H when Relative densities are absent."""
    dens = np.asarray(dens, dtype=float)
    nH = np.asarray(nH, dtype=float)
    if dens.ndim != 2 or nH.size == 0:
        return dens
    nH_col = nH.reshape(-1, 1)
    n_rows = min(dens.shape[0], nH_col.shape[0])
    with np.errstate(divide='ignore', invalid='ignore'):
        return dens[:n_rows] / np.where(nH_col[:n_rows] > 0, nH_col[:n_rows], np.nan)


def get_model(filepath):
    """Load (and cache) the depth profiles needed for plotting one model."""
    if filepath in state._profile_cache:
        return state._profile_cache[filepath]
    model = _read_profiles(filepath, state._field_map)
    state._profile_cache[filepath] = model
    return model


def _read_profiles(filepath, fallback_fmap):
    """Read one model's depth profiles (uncached; also runs in the reader pool).

    ``fallback_fmap`` is passed explicitly because pool workers hold a stale copy
    of the grid-wide ``_field_map`` from the moment they were forked.
    """
    with h5py.File(filepath, 'r') as hf:
        fmap = _hdf5_wanted_field_map(hf, _PROFILE_FIELD_KEYS) or fallback_fmap
        nH = _read_field(hf, KEY_NH, fmap)
        dens = _read_optional(hf, DENS_PATH)
        rel = _read_optional(hf, RELDENS_PATH)
        if rel is None and dens is not None and nH is not None:
            rel = _relative_from_number_densities(dens, nH)
        if rel is None:
            rel = np.zeros((0, 0))
        if dens is None:
            dens = np.zeros((0, 0))
        model = dict(
            av     = _read_field(hf, KEY_AV, fmap),
            nH     = nH,
            tgas   = _read_field(hf, KEY_TGAS, fmap),
            tdust  = _read_field(hf, KEY_TDUST, fmap),
            nelectr = _read_field(hf, KEY_NELECTR, fmap),
            cosray = _read_field(hf, KEY_COSRAY, fmap),
            nh2_profile = _read_field(hf, KEY_NH2_PROFILE, fmap),
            nh_profile = _read_field(hf, KEY_NHI_PROFILE, fmap),
            radius = _read_field(hf, KEY_RADIUS, fmap),
            rel    = rel,
            dens   = dens,
            heat   = _read_optional(hf, HEATING_PATH),
            cool   = _read_optional(hf, COOLING_PATH),
        )
    return model
