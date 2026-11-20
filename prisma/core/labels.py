"""Parameter/species label and value helpers, chemistry model lookup."""
import os

import numpy as np
import h5py

from prisma import state
from prisma.constants import (
    _PARAM_IDX, CHEM_POS, DENS_PATH, KEY_NH2_PROFILE, PARAM_DEFS, PC_TO_CM, RELDENS_PATH
)
from prisma.core.grid_access import (
    _chem_path_for_phys, _chem_path_for_store, _grid_has_hdf5, _hdf5_column_floats,
    _hdf5_wanted_field_map, _tokens_for_path, _tokens_from_values, chem_file, current_file
)
from prisma.core.profiles import _read_optional


def _grid_decode_param(key, token):
    return _physical_param_value(key, token)


def chem_overlay_file(values):
    """Find the overlay chemistry file matching the current slider selection."""
    if not state._chem_overlay or not state._chem_overlay.get('files'):
        return None
    primary = chem_file(values)
    if not primary:
        return None
    ptok = _tokens_for_path(state._chem, primary)
    if ptok is None:
        tokens = _tokens_from_values(values)
        ptok = tuple(tokens) if tokens else None
    path = None
    if ptok is not None:
        path = (state._chem_overlay.get('for_primary') or {}).get(ptok)
    if not path and ptok is not None:
        path = _chem_path_for_store(state._chem_overlay, ptok, allow_by_non_atten=True)
    if not path:
        struct = current_file(values) if _grid_has_hdf5() else None
        if struct:
            phys = (state._grid.get('phys_by_path') or {}).get(struct)
            path = _chem_path_for_phys(state._chem_overlay, phys)
        if not path:
            pphys = (state._chem.get('phys_by_path') or {}).get(primary)
            path = _chem_path_for_phys(state._chem_overlay, pphys)
    if path and _same_data_path(path, primary):
        return None
    return path


_SUP = str.maketrans('0123456789-', '\u2070\u00B9\u00B2\u00B3\u2074\u2075\u2076\u2077\u2078\u2079\u207B')


def _sup(n):
    return str(n).translate(_SUP)


def _sci_label(v):
    """Compact scientific label with unicode superscripts, e.g. 10\u00B3 or 3.0\u00D710\u00B2."""
    if v == 0 or not np.isfinite(v):
        return '0'
    exp = int(np.floor(np.log10(abs(v))))
    man = v / 10.0 ** exp
    if abs(man - 1) < 0.02:
        return f'10{_sup(exp)}'
    return f'{man:.1f}\u00D710{_sup(exp)}'


def _atten_disp(token):
    try:
        return f'{int(round(float(token))):02d}'
    except (TypeError, ValueError):
        return str(token)


def _format_phys_number(val):
    """Format an HDF5 / decoded physical value for the info bar and sliders."""
    if val is None:
        return '—'
    try:
        val = float(val)
    except (TypeError, ValueError):
        return str(val)
    if not np.isfinite(val):
        return '—'
    if val == 0:
        return '0'
    av = abs(val)
    if av >= 1e4 or av < 1e-3:
        return f'{val:.4g}'
    return f'{val:.6g}'


def _phys_lookup(filepath, key):
    """Actual HDF5 value for ``key`` if this file was tagged from metadata."""
    if not filepath:
        return None
    for store in (state._grid, state._overlay, state._chem, state._chem_overlay):
        phys = (store or {}).get('phys_by_path', {}).get(filepath)
        if phys and phys.get(key) is not None:
            return phys[key]
    return None


def _path_for_param_token(key, token, store=None):
    """A model file whose encoded token on ``key`` matches ``token``."""
    store = store or state._grid
    files = (store or {}).get('files') or {}
    idx = _PARAM_IDX.get(key)
    if idx is None:
        return None
    for tokens, path in files.items():
        if len(tokens) > idx and tokens[idx] == token:
            return path
    return None


def _chem_model_path(values):
    """Chemistry HDF5 path for the current slider selection."""
    return chem_file(values) or chem_overlay_file(values)


def get_chem_model(filepath):
    """Minimal depth model from a chemistry HDF5 (A_V axis; structure when present)."""
    if not filepath:
        return None
    if filepath in state._profile_cache:
        return state._profile_cache[filepath]
    try:
        with h5py.File(filepath, 'r') as hf:
            av = np.asarray(hf[CHEM_POS][:], dtype=float)[:, 0]
            model = dict(av=av)
            fmap = _hdf5_wanted_field_map(hf, {'protdens', 'radius', 'distance', KEY_NH2_PROFILE})
            if KEY_NH2_PROFILE in fmap:
                nh2 = _hdf5_column_floats(hf, *fmap[KEY_NH2_PROFILE])
                if nh2 is not None:
                    model['nh2_profile'] = nh2
            if 'protdens' in fmap:
                nH = _hdf5_column_floats(hf, *fmap['protdens'])
                if nH is not None:
                    model['nH'] = nH
            radius_key = 'radius' if 'radius' in fmap else (
                'distance' if 'distance' in fmap else None)
            if radius_key:
                radius = _hdf5_column_floats(hf, *fmap[radius_key])
                if radius is not None and radius.size:
                    rad = np.asarray(radius, dtype=float)
                    if np.nanmax(rad) > 1e15:
                        rad = rad / PC_TO_CM
                    model['radius'] = rad
            dens = _read_optional(hf, DENS_PATH)
            if dens is not None:
                model['dens'] = dens
            rel = _read_optional(hf, RELDENS_PATH)
            if rel is not None:
                model['rel'] = rel
    except (OSError, KeyError, IndexError):
        return None
    state._profile_cache[filepath] = model
    return model


def _same_data_path(path_a, path_b):
    if not path_a or not path_b:
        return False
    try:
        return os.path.samefile(path_a, path_b)
    except (OSError, ValueError):
        return os.path.normpath(path_a) == os.path.normpath(path_b)


def _physical_param_value(key, token, filepath=None, tokens=None):
    """Prefer the HDF5 number; fall back to decoding the grid token."""
    path = filepath
    if path is None and tokens is not None:
        path = (state._grid.get('files') or {}).get(tuple(tokens))
        if path is None and state._overlay:
            path = (state._overlay.get('files') or {}).get(tuple(tokens))
    value = _phys_lookup(path, key)
    if value is not None:
        return float(value)
    if path is None:
        path = _path_for_param_token(key, token)
        if path is None and state._chem:
            path = _path_for_param_token(key, token, store=state._chem)
        if path is None and state._chem_overlay:
            path = _path_for_param_token(key, token, store=state._chem_overlay)
        value = _phys_lookup(path, key)
        if value is not None:
            return float(value)
    return PARAM_DEFS[_PARAM_IDX[key]]['decode'](token)


def _param_token_disp(sdef, token):
    """Slider / slice title text for one parameter token."""
    if sdef['key'] == 'atten':
        return _atten_disp(token)
    return _format_phys_number(_physical_param_value(sdef['key'], token))


def param_value_label(param, token):
    """Physical value formatted for a parameter (HDF5 value when available)."""
    if param['key'] == 'atten':
        return _atten_disp(token)
    val = _physical_param_value(param['key'], token)
    return _sci_label(val)


def build_marks(param, axis_tokens=None):
    """Slider marks for a parameter (decoded values), thinned to <=9 labels."""
    tokens = (axis_tokens or state._grid['axis_tokens'])[param['key']]
    n = len(tokens)
    max_marks = 9
    step = max(1, (n - 1) // (max_marks - 1)) if n > 1 else 1
    indices = list(range(0, n, step))
    if (n - 1) not in indices:
        indices.append(n - 1)
    return {i: param_value_label(param, tokens[i]) for i in indices}


def format_species_html(name):
    """Render a KOSMA-tau species name with HTML sub/superscripts for plotly."""
    if not name:
        return name
    # Leading isotope number -> superscript prefix (e.g. 13CO -> <sup>13</sup>CO).
    out = []
    i = 0
    n = len(name)
    if name[0].isdigit():
        j = 0
        while j < n and name[j].isdigit():
            j += 1
        out.append(f'<sup>{name[:j]}</sup>')
        i = j
    while i < n:
        c = name[i]
        if c == '+':
            out.append('<sup>+</sup>')
        elif c == '-':
            out.append('<sup>\u2212</sup>')
        elif c.isdigit():
            out.append(f'<sub>{c}</sub>')
        else:
            out.append(c)
        i += 1
    return ''.join(out)
