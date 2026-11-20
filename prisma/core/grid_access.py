"""Grid access: filename/HDF5 parameter decoding, slice planes, model lookup
for slider tokens, chemistry/SIMLINE pairing and per-model readers.
"""
import functools
from fractions import Fraction
import os
import re

import numpy as np
import h5py

from prisma.core import grid_fit as gf
from prisma.core import simline_spectra as ss
from prisma.core import grid_naming as gn
from prisma import state
from prisma.constants import (
    _PARAM_IDX, _PLANE_AXIS_SHORT, CHEM_GROUP, KEY_HEAT_CR, METADATA_PATH, N_PARAMS, PARAM_DEFS,
    PC_TO_CM, SIMLINE_DEFAULT_IDEF, SLICE_PLANE_SLOT_IDS, SPECIES_PATH
)


def _dec(x):
    return x.decode() if isinstance(x, bytes) else x



def _sorted_axis_tokens(key, tokens):
    """Sort filename tokens by decoded physical value (needed for CRIR: token↑ ⇒ ζ↓)."""
    pdef = PARAM_DEFS[_PARAM_IDX[key]]
    return sorted(set(tokens), key=lambda t: (pdef['decode'](t), t))


def order_axis_tokens_physically(axis_tokens):
    """Return axis_tokens with each axis ordered by ascending physical value."""
    return {p['key']: _sorted_axis_tokens(p['key'], axis_tokens.get(p['key']) or [])
            for p in PARAM_DEFS}


def _tokens_for_path(store, path):
    """Token tuple that maps to ``path`` in a scanned chemistry/HDF5 store."""
    if not store or not path:
        return None
    for tok, p in (store.get('files') or {}).items():
        if p == path:
            return tuple(tok)
    return None


def _varying_param_keys(axis_tokens):
    return [p['key'] for p in PARAM_DEFS if len(axis_tokens.get(p['key'], [])) > 1]


def _fixed_param_keys(axis_tokens):
    return [p['key'] for p in PARAM_DEFS if len(axis_tokens.get(p['key'], [])) == 1]


def _plane_title_html(xk, yk):
    xl, _ = _PLANE_AXIS_SHORT.get(xk, (xk, xk))
    yl, _ = _PLANE_AXIS_SHORT.get(yk, (yk, yk))
    return f'{xl} vs {yl}'


def _plane_title_plain(xk, yk):
    _, xp = _PLANE_AXIS_SHORT.get(xk, (xk, xk))
    _, yp = _PLANE_AXIS_SHORT.get(yk, (yk, yk))
    return f'{xp} vs {yp}'


def _inactive_slot_planes():
    return [dict(id=pid, x=None, y=None, slice=None, title='', active=False)
            for pid in SLICE_PLANE_SLOT_IDS]


def build_slice_planes(axis_tokens):
    """Build up to three 2-D slice planes from whichever parameters vary."""
    varying = _varying_param_keys(axis_tokens)
    fixed = _fixed_param_keys(axis_tokens)
    combos = []
    n = len(varying)
    if n >= 3:
        v0, v1, v2 = varying[0], varying[1], varying[2]
        combos = [(v0, v1, v2), (v0, v2, v1), (v1, v2, v0)]
    elif n == 2:
        sk = fixed[0] if fixed else varying[0]
        combos = [(varying[0], varying[1], sk)]
    elif n == 1:
        others = [p['key'] for p in PARAM_DEFS if p['key'] != varying[0]]
        if len(others) >= 2:
            combos = [(varying[0], others[0], others[1])]

    planes = []
    for i, pid in enumerate(SLICE_PLANE_SLOT_IDS):
        if i < len(combos):
            xk, yk, sk = combos[i]
            planes.append(dict(
                id=pid, x=xk, y=yk, slice=sk,
                title=_plane_title_html(xk, yk), active=True,
            ))
        else:
            planes.append(dict(id=pid, x=None, y=None, slice=None, title='', active=False))
    return planes


def configure_slice_planes(axis_tokens):
    """Assign slice-plane axes from the parameters that vary on disk."""
    state._SLICE_PLANES_ACTIVE = build_slice_planes(axis_tokens)


def active_slice_planes():
    if state._SLICE_PLANES_ACTIVE is not None:
        return state._SLICE_PLANES_ACTIVE
    return _inactive_slot_planes()


def _ie_plane_label(plane_id):
    for p in active_slice_planes():
        if p['id'] == plane_id and p.get('active'):
            return _plane_title_plain(p['x'], p['y'])
    return ''


def _plane_by_slot(slot_id):
    for p in active_slice_planes():
        if p['id'] == slot_id:
            return p
    return dict(id=slot_id, active=False)


def parse_filename(fname):
    """Return a tuple of 6 encoded tokens (DD, MM, FF, ZZ, CC, AA) or None.

    Works for both ``Model<tag>_DD_MM_FF_ZZ_CC_AA.hdf5`` and
    ``Model<tag>_DD_MM_FF_ZZ_CC.hdf5`` (missing ``AA`` -> atten 0), plus
    chemistry-grid ``chem_Model<tag>_…`` names.  Names that parse as numbers
    but are physical values (e.g. ``n_H=100000`` instead of token ``50``)
    return None so the HDF5 fallback can run.
    """
    stem = os.path.splitext(os.path.basename(fname))[0]
    tokens = gn.parse_model_tokens_from_stem(stem)
    if tokens is None or not gn.tokens_look_encoded(tokens):
        return None
    return tokens


def _hdf5_cell_float(cell):
    """Parse one HDF5 cell (numeric, bytes, or string) to float, or None."""
    if cell is None:
        return None
    if isinstance(cell, (bytes, np.bytes_)):
        text = cell.decode('utf-8', 'replace').strip()
        if not text:
            return None
        try:
            value = float(text)
        except ValueError:
            return None
        return value if np.isfinite(value) else None
    if isinstance(cell, str):
        text = cell.strip()
        if not text:
            return None
        try:
            value = float(text)
        except ValueError:
            return None
        return value if np.isfinite(value) else None
    try:
        value = float(cell)
    except (TypeError, ValueError):
        return None
    return value if np.isfinite(value) else None


def _hdf5_first_float(hf, path, idx):
    """First (surface / initial) value of a metadata-mapped HDF5 column."""
    try:
        arr = np.asarray(hf[path][:])
    except (KeyError, TypeError, OSError, ValueError):
        return None
    if arr.size == 0:
        return None
    if arr.ndim == 0:
        return _hdf5_cell_float(arr.item())
    if arr.ndim == 1:
        if 0 <= int(idx) < arr.size:
            value = _hdf5_cell_float(arr[int(idx)])
            if value is not None:
                return value
        return _hdf5_cell_float(arr[0])
    col = int(idx) if 0 <= int(idx) < arr.shape[1] else 0
    return _hdf5_cell_float(arr[0, col])


def _hdf5_wanted_field_map(hf, wanted):
    """Map selected metadata keys to ``(dataset_path, column_index)``."""
    field_map = {}
    if METADATA_PATH not in hf:
        return field_map
    try:
        md = hf[METADATA_PATH][:]
    except (KeyError, TypeError, OSError):
        return field_map
    for row in md:
        key = _dec(row[3])
        if key not in wanted or key in field_map:
            continue
        group = _dec(row[0])
        dset = _dec(row[1])
        try:
            idx = int(float(_dec(row[2])))
        except (ValueError, TypeError):
            continue
        path = group.rstrip('/') + '/' + dset
        field_map[key] = (path, idx)
        if len(field_map) >= len(wanted):
            break
    return field_map


_PDR_CONFIG_PATHS = ('Parameters/pdr_config.json', 'pdr_config.json')
_PDR_CONFIG_KEY_MAP = {
    'surface_density': 'density',
    'radiation_field_strength': 'fuv',
    'cosmic_ray_rate': 'crir',
    'metallicity': 'metal',
}
_PDR_CONFIG_RE = re.compile(
    r'"(surface_density|radiation_field_strength|cosmic_ray_rate|metallicity)"'
    r'\s*:\s*([-+0-9.eE]+)'
)


def _pdr_config_physicals(hf):
    """Fill missing grid params from an embedded ``pdr_config.json`` dataset."""
    out = {}
    ds = None
    for path in _PDR_CONFIG_PATHS:
        if path in hf:
            ds = hf[path]
            break
    if ds is None:
        return out
    try:
        arr = np.asarray(ds[()])
    except (TypeError, OSError, ValueError):
        return out
    chunks = []
    for cell in np.ravel(arr):
        if isinstance(cell, (bytes, np.bytes_)):
            chunks.append(cell.decode('utf-8', 'replace'))
        else:
            chunks.append(str(cell))
    for raw_key, raw_val in _PDR_CONFIG_RE.findall('\n'.join(chunks)):
        param = _PDR_CONFIG_KEY_MAP.get(raw_key)
        if param is None or param in out:
            continue
        value = _hdf5_cell_float(raw_val)
        if value is not None:
            out[param] = value
    return out


def _hdf5_column_floats(hf, path, idx):
    """Numeric values of one metadata-mapped column, or None."""
    try:
        arr = np.asarray(hf[path][:])
    except (KeyError, TypeError, OSError, ValueError):
        return None
    if arr.size == 0:
        return None
    if arr.ndim == 0:
        value = _hdf5_cell_float(arr.item())
        return np.array([value], dtype=float) if value is not None else None
    if arr.ndim == 1:
        cells = arr
    else:
        col = int(idx) if 0 <= int(idx) < arr.shape[1] else 0
        cells = arr[:, col]
    values = [_hdf5_cell_float(cell) for cell in np.ravel(cells)]
    values = [v for v in values if v is not None]
    return np.asarray(values, dtype=float) if values else None


def read_hdf5_grid_physicals(path):
    """Physical grid (and extra) values from one KOSMA-τ HDF5 file.

    Returns a dict with any of ``density``, ``mass``, ``fuv``, ``metal``,
    ``crir``, plus extras ``av_max`` and ``radius`` when those columns exist.
    Missing keys are omitted (not defaulted).
    """
    wanted = {
        'protdens', 'cmass', 'metal', 'radm_ini', 'cosray', 'zeta_local', 'zeta',
        'av', 'radius', 'distance',
    }
    phys = {}
    try:
        with h5py.File(path, 'r') as hf:
            fmap = _hdf5_wanted_field_map(hf, wanted)
            if 'protdens' in fmap:
                phys['density'] = _hdf5_first_float(hf, *fmap['protdens'])
            if 'cmass' in fmap:
                phys['mass'] = _hdf5_first_float(hf, *fmap['cmass'])
            if 'radm_ini' in fmap:
                phys['fuv'] = _hdf5_first_float(hf, *fmap['radm_ini'])
            if 'metal' in fmap:
                phys['metal'] = _hdf5_first_float(hf, *fmap['metal'])
            crir = None
            if 'cosray' in fmap:
                crir = _hdf5_first_float(hf, *fmap['cosray'])
            for alt in ('zeta_local', 'zeta'):   # renamed KOSMA-τ ζ (KoSens fd03c61)
                if crir is None and alt in fmap:
                    crir = _hdf5_first_float(hf, *fmap[alt])
            if crir is not None:
                phys['crir'] = abs(crir)
            for key, value in _pdr_config_physicals(hf).items():
                if phys.get(key) is None:
                    phys[key] = abs(value) if key == 'crir' else value
            if 'av' in fmap:
                av_col = _hdf5_column_floats(hf, *fmap['av'])
                if av_col is not None and av_col.size:
                    phys['av_max'] = float(np.nanmax(av_col))
            radius_key = 'radius' if 'radius' in fmap else (
                'distance' if 'distance' in fmap else None)
            if radius_key:
                rad_col = _hdf5_column_floats(hf, *fmap[radius_key])
                if rad_col is not None and rad_col.size:
                    radius = float(np.nanmax(rad_col))
                    if radius > 1e15:
                        radius = radius / PC_TO_CM
                    phys['radius'] = radius
    except OSError:
        return {}
    return {k: v for k, v in phys.items() if v is not None and np.isfinite(v)}


def parse_tokens_from_hdf5(path):
    """Encode grid tokens from KOSMA-τ HDF5 fields when the filename is nonstandard.

    Returns ``(tokens, phys)`` or ``None``.  ``phys`` holds the actual HDF5
    numbers used for display (not the rounded decoded tokens).
    """
    phys = read_hdf5_grid_physicals(path)
    tokens = gn.physical_values_to_tokens(
        density=phys.get('density'),
        mass=phys.get('mass'),
        fuv=phys.get('fuv'),
        metal=phys.get('metal'),
        crir=phys.get('crir'),
    )
    if tokens is None:
        return None
    return tokens, phys


def _clean_rate_label(label, kind):
    """Strip the 'Heating - ' / 'Cooling - ' prefix from a metadata label."""
    for prefix in ('Heating - ', 'Cooling - ', 'Heating-', 'Cooling-'):
        if label.startswith(prefix):
            return label[len(prefix):]
    return label


def _species_name_from_density_label(label, key=''):
    """Turn a Densities metadata label ``n(C+)`` into the species name ``C+``."""
    text = str(label or '').strip()
    match = re.match(r'^n\((.+)\)$', text)
    if match:
        name = match.group(1).strip()
        if name in ('e-', 'e'):
            return 'ELECTR'
        return name
    key = str(key or '').strip()
    if key.startswith('n_') and key != 'n_electr':
        return key[2:]
    if key == 'n_electr':
        return 'ELECTR'
    return text or None


def _add_isotope_caret(name):
    """KoSens ``add_isotope_caret``: insert ``^`` before isotope mass numbers.

    ``c18o`` → ``c^18o`` so the HDF5 key is ``cd_c^18o``; leading digits such as
    ``13co`` stay as-is (``cd_13co``).
    """
    text = str(name or '')
    parts = []
    last = 0
    for match in re.finditer(r'\d+', text):
        start, end = match.span()
        number = match.group()
        parts.append(text[last:start])
        if start > 0 and (
            (len(number) == 3)
            or (len(number) == 2 and int(number) >= 6)
            or (len(number) == 1 and int(number) >= 6)
        ):
            if len(number) == 3:
                parts.append(number[0] + '^' + number[1:])
            else:
                parts.append('^' + number)
        else:
            parts.append(number)
        last = end
    parts.append(text[last:])
    return ''.join(parts)


def tot_col_dens_hdf5_key(species):
    """KoSens ``dens_names_translation`` key for total column density.

    Metadata field ``cd_<name>`` in ``Integrated quantities/Column densities``
    (e.g. CO → ``cd_co``, C+ → ``cd_cp``, C18O → ``cd_c^18o``).
    """
    name = str(species or '').lower().replace('-', '_').replace('+', 'p').replace('^', '')
    if name in ('e', 'e-', 'electr'):
        name = 'electr'
    return 'cd_' + _add_isotope_caret(name)


def _species_from_density_metadata(md):
    """Species names ordered by Densities column index (older KOSMA-τ HDF5)."""
    by_idx = {}
    for row in md:
        dset = _dec(row[1])
        group = _dec(row[0])
        if dset != 'Densities' or 'Column' in group:
            continue
        try:
            idx = int(float(_dec(row[2])))
        except (ValueError, TypeError):
            continue
        if idx in by_idx:
            continue
        name = _species_name_from_density_label(_dec(row[4]), _dec(row[3]))
        if name:
            by_idx[idx] = name
    return [by_idx[i] for i in sorted(by_idx)]


def _read_species_list(hf, md):
    """Species names from ``species involved``, else Densities metadata labels."""
    if SPECIES_PATH in hf:
        try:
            return [_dec(x[0]) for x in hf[SPECIES_PATH][:]]
        except (KeyError, TypeError, OSError, ValueError):
            pass
    return _species_from_density_metadata(md)


def build_structure(sample_file):
    """Read metadata + species list from one representative file.

    Returns
    -------
    field_map : dict   field_key -> (hdf5_internal_path, column_index)
    species   : list[str]
    heat_comp : list[(label, idx)]  heating-rate components
    cool_comp : list[(label, idx)]  cooling-rate components
    cr_idx    : int | None          column index of CR heating
    """
    field_map = {}
    heat_comp, cool_comp = [], []
    cr_idx = None
    with h5py.File(sample_file, 'r') as hf:
        md = hf[METADATA_PATH][:]
        for row in md:
            group = _dec(row[0])
            dset = _dec(row[1])
            key = _dec(row[3])
            label = _dec(row[4])
            try:
                idx = int(float(_dec(row[2])))
            except (ValueError, TypeError):
                continue
            path = group.rstrip('/') + '/' + dset
            if key not in field_map:
                field_map[key] = (path, idx)
            if dset == 'Heating rates':
                heat_comp.append((_clean_rate_label(label, 'h'), idx))
                if key == KEY_HEAT_CR:
                    cr_idx = idx
            elif dset == 'Cooling rates':
                cool_comp.append((_clean_rate_label(label, 'c'), idx))
        species = _read_species_list(hf, md)
    heat_comp.sort(key=lambda t: t[1])
    cool_comp.sort(key=lambda t: t[1])
    return field_map, species, heat_comp, cool_comp, cr_idx


def _tokens_from_values(values):
    """Return the full token tuple for the current slider indices, or None."""
    try:
        return tuple(
            state._grid['axis_tokens'][PARAM_DEFS[d]['key']][int(values[d])]
            for d in range(N_PARAMS)
        )
    except (IndexError, KeyError, TypeError):
        return None


def current_file(values):
    """Map a list of slider indices (PARAM order) to a main-grid filepath."""
    if not state._grid:
        return None
    tokens = _tokens_from_values(values)
    if tokens is None:
        return None
    return state._grid['files'].get(tokens)


def overlay_file(values):
    """Find the overlay-grid file matching the current slider selection."""
    if not state._overlay:
        return None
    tokens = _tokens_from_values(values)
    if tokens is None:
        return None
    # Prefer an exact match (same attenuation), else match all other axes.
    return state._overlay['files'].get(tokens) \
        or state._overlay['by_non_atten'].get(tokens[:N_PARAMS - 1])


def _charge(token):
    t = token.strip()
    return t.count('+') - t.count('-') if t and t[-1] in '+-' else 0


def _reaction_label(raw):
    """Turn a metadata label 'Formation rate CO | A + B > C + D' into 'A + B \u2192 C + D'.

    KOSMA-\u03c4 metadata drops the '+' of the last product ('HEH+ + H2 > HE + H3',
    filed under H3+ formation), so a label one charge short on the right gets
    it back; balanced labels are never touched.
    """
    txt = raw.split('|')[-1].strip() if '|' in raw else raw.strip()
    txt = txt.replace(' > ', ' \u2192 ')
    lhs, arrow, rhs = txt.partition(' \u2192 ')
    if arrow and (sum(map(_charge, lhs.split(' + ')))
                  - sum(map(_charge, rhs.split(' + ')))) == 1:
        txt += '+'
    return txt


def build_chem_structure(sample_file):
    """Read the reaction labels (per species, formation & destruction) once.

    Returns
    -------
    species : list[str]   species that have a chemistry group
    labels  : dict        species -> {'formation': [...], 'destruction': [...]}
    """
    labels = {}
    with h5py.File(sample_file, 'r') as hf:
        species = list(hf[CHEM_GROUP].keys()) if CHEM_GROUP in hf else []
        md = hf[METADATA_PATH][:]
    # Group metadata rows by their dataset name (col 1), keeping (idx, label).
    by_dset = {}
    for row in md:
        dset = _dec(row[1])
        if not (dset.startswith('Formation rates ') or dset.startswith('Destruction rates ')):
            continue
        try:
            idx = int(float(_dec(row[2])))
        except (ValueError, TypeError):
            continue
        by_dset.setdefault(dset, []).append((idx, _reaction_label(_dec(row[4]))))
    for sp in species:
        form = sorted(by_dset.get(f'Formation rates {sp}', []))
        dest = sorted(by_dset.get(f'Destruction rates {sp}', []))
        labels[sp] = {
            'formation':   [lab for _, lab in form],
            'destruction': [lab for _, lab in dest],
        }
    return species, labels


def _chem_phys_signature(phys):
    """Rounded (n_H, M, chi, Z, zeta) tuple for cross-grid chemistry matching."""
    if not phys:
        return None
    sig = []
    for key in ('density', 'mass', 'fuv', 'metal', 'crir'):
        val = phys.get(key)
        if val is None:
            return None
        try:
            sig.append(round(float(val), 6))
        except (TypeError, ValueError):
            return None
    return tuple(sig)


def _chem_phys_match(a, b):
    """Same model by (n_H, M, χ, Z, ζ), compared relatively (ζ ~ 1e-17 rounds to 0).

    Chemistry HDF5 files carry no clump mass (no ``cmass`` field, none in their
    ``pdr_config.json``), so mass is compared only when both sides have it.
    """
    for key in ('density', 'mass', 'fuv', 'metal', 'crir'):
        va, vb = a.get(key), b.get(key)
        if va is None or vb is None:
            if key == 'mass':
                continue
            return False
        try:
            if not np.isclose(float(va), float(vb), rtol=1e-5, atol=0.0):
                return False
        except (TypeError, ValueError):
            return False
    return True


def _chem_path_for_phys(store, phys):
    """Chemistry file whose embedded physical parameters match ``phys``.

    Only a unique match is returned: without mass in the chemistry files, two
    models that differ only in mass cannot be told apart and get no file.
    """
    if not phys or not store:
        return None
    by_path = store.get('phys_by_path') or {}
    hits = [p for p in set((store.get('files') or {}).values())
            if by_path.get(p) and _chem_phys_match(phys, by_path[p])]
    return hits[0] if len(hits) == 1 else None


def parse_smli_filename(fname):
    """Parse ``{jtemp,jerg,tau}_<tag>_DD_MM_FF_ZZ_<species>.smli`` (or ``.smlc``).

    Returns (quantity_key, full_tokens, file_key, species) or None.
    ``file_key`` is the raw token run stored on disk (4–6 integers).
    """
    base = os.path.basename(fname)
    if base.endswith('.smli'):
        ext = '.smli'
    elif base.endswith('.smlc'):
        ext = '.smlc'
    else:
        return None

    idef = core = None
    for prefix, key in (('jtemp_', 'jtemp'), ('jerg_', 'jerg'), ('tau_', 'tau')):
        if base.startswith(prefix):
            idef, core = key, base[len(prefix):-len(ext)]
            break
    if idef is None:
        return None

    parts = core.split('_')
    tag_idx = gn.find_model_tag_index(parts)
    if tag_idx is None:
        return None
    n_tok = gn.param_token_count(parts, tag_idx)
    if n_tok < gn.MIN_GRID_PARAMS:
        return None
    start = tag_idx + 1
    try:
        raw = tuple(int(parts[start + i]) for i in range(n_tok))
    except (ValueError, IndexError):
        return None
    full = gn.expand_partial_tokens(raw)
    if full is None:
        return None

    sp_start = tag_idx + 1 + n_tok
    if sp_start >= len(parts):
        return None
    species = '_'.join(parts[sp_start:])
    file_key = gn.simline_file_key(full, n_tok)
    return idef, full, file_key, species


def read_smli_file(path):
    """Read one SIMLINE .smli file into a list of transition dicts."""
    if path in state._smli_cache:
        return state._smli_cache[path]
    if '::' in path:
        rows = state._smli_cache[path] = _read_hdf5_simline_rows(path)
        return rows
    rows = []
    with open(path, 'r', encoding='utf-8', errors='replace') as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            parts = line.split()
            if len(parts) < 2:
                continue
            transition = parts[0]
            if len(parts) >= 3:
                try:
                    freq = float(parts[1])
                    intensity = float(parts[2])
                except ValueError:
                    continue
            else:
                freq = np.nan
                try:
                    intensity = float(parts[1])
                except ValueError:
                    continue
            rows.append(dict(transition=transition, frequency=freq, intensity=intensity))
    state._smli_cache[path] = rows
    return rows


def _smli_transition_label(raw):
    """Turn ``1--0`` into ``1-0`` for display."""
    return str(raw).replace('--', '-')


def _transition_option_rows(rows):
    return [
        dict(
            idx=i,
            transition=r['transition'],
            frequency=r['frequency'],
            label=_smli_transition_option_label(i, r['transition'], r['frequency']),
            value=str(i),
        )
        for i, r in enumerate(rows)
    ]


# Newer KOSMA-τ HDF5 files embed the SIMLINE results; the values equal the
# jtemp_/jerg_/tau_ .smli tables, so no erg -> K km/s conversion is needed.
_HDF5_SIMLINE_GROUP = 'SIMLINE output'
_HDF5_SIMLINE_COLUMNS = {'jtemp': 'T_integrated', 'jerg': 'I_integrated', 'tau': 'tau_integrated'}


def _meudon_transition(upper, lower):
    """``v=0,J=2`` / ``v=0,J=1`` -> ``2--1`` (drops ``v=0`` and equal ``El`` fields)."""
    up = [f.split('=', 1) for f in upper.split(',')]
    lo = [f.split('=', 1) for f in lower.split(',')]
    if len(up) != len(lo) or any(len(f) != 2 for f in up + lo):
        return f'{upper}--{lower}'
    keep = [i for i, (u, l) in enumerate(zip(up, lo))
            if not (u == l and (u[0].lower() == 'el' or u == ['v', '0']))]
    return '_'.join(up[i][1] for i in keep) + '--' + '_'.join(lo[i][1] for i in keep)


# Level energies (cm⁻¹) from the SIMLINE LAMDA files give Meudon line frequencies,
# which the Meudon HDF5 does not store.  Frequencies come from the energies, not
# the LAMDA FREQ column (``ch+.lamda`` lists E_u/k there).  Species without a
# LAMDA file keep their legacy KoSens ``.INP`` file.
_APP_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_LEVEL_FILES = {
    '13CO': 'lamda_files/13co.lamda', '13C+': 'lamda_files/13c+.lamda',
    '13C': 'lamda_files/13cI_and_h2.lamda', '13CS': 'lamda_files/13cs.lamda',
    'C17O': 'lamda_files/c17o.lamda', 'C18O': 'lamda_files/c18o.lamda',
    'CH+': 'lamda_files/ch+.lamda', 'C+': 'lamda_files/c+_and_h2.lamda',
    'C': 'lamda_files/cI_and_h2.lamda', 'CO': 'lamda_files/co.lamda',
    'CS': 'lamda_files/cs.lamda', 'H13CN': 'lamda_files/h13cn.lamda',
    'H13CO+': 'lamda_files/h13co+.lamda', 'HC18O+': 'lamda_files/hc18o+.lamda',
    'HC3N': 'lamda_files/hc3n-h2.lamda', 'HCL': 'lamda_files/hcl.lamda',
    'HCN': 'lamda_files/hcn.lamda', 'HCO+': 'lamda_files/hco+_h2.lamda',
    'HCS+': 'lamda_files/hcs+.lamda', 'HNC': 'lamda_files/hnc.lamda',
    'N2H+': 'lamda_files/n2h+.lamda', 'OCS': 'lamda_files/ocs-h2.lamda',
    'O-H3O+': 'lamda_files/o-h3o+-h2.lamda', 'P-H3O+': 'lamda_files/p-h3o+-h2.lamda',
    'O-NH3': 'lamda_files/o-nh3.lamda', 'P-NH3': 'lamda_files/p-nh3.lamda',
    'OH': 'lamda_files/oh.lamda', 'O': 'lamda_files/oI-H2.lamda',
    'SI+': 'lamda_files/si+.lamda', 'SI': 'lamda_files/si.lamda',
    'S': 'lamda_files/s-h.lamda', 'SIO': 'lamda_files/sio_h2.lamda',
    'SIS': 'lamda_files/SiS.lamda', 'SO2': 'lamda_files/so2.lamda',
    'SO': 'lamda_files/SO_lowtemp.lamda',
    '13C18O': 'inp_files/C13O18.INP', 'O-H2CO': 'inp_files/o-H2CO.INP',
    'P-H2CO': 'inp_files/p-H2CO.INP', 'O-SIC2': 'inp_files/o-SiC2.INP',
}
_GHZ_PER_CM = 29.9792458


@functools.lru_cache(maxsize=None)
def _level_energies_by_j(species):
    """``{J: E [cm⁻¹]}`` from the species' LAMDA (or legacy ``.INP``) file; ``{}`` if none.

    J comes from the statistical weight g = 2J+1, not the label column, whose
    format differs per file (``13cI_and_h2.lamda`` even labels J=0 as ``1``).
    ponytail: levels sharing g (Λ-doublets, excited terms, hyperfine) keep the
    lowest energy, so only simple rotors / ground-term fine structure are exact;
    match on the label column if OH, OH+ or H2O frequencies are ever needed.
    """
    rel = _LEVEL_FILES.get(str(species).upper())
    if not rel:
        return {}
    try:
        with open(os.path.join(_APP_DIR, rel), encoding='utf-8', errors='replace') as fh:
            lines = fh.read().splitlines()
        if rel.endswith('.INP'):  # name / n_levels n_trans / id g E label
            n = int(lines[1].split()[0])
            rows = [(l.split()[1], l.split()[2]) for l in lines[2:2 + n]]
        else:  # LAMDA numeric rows after the name: weight / n_levels / id E g J
            data = [l.split() for l in lines if l.strip() and not l.lstrip().startswith('!')]
            data = [r for r in data[1:] if re.match(r'^[-+]?[\d.]', r[0])]
            n = int(data[1][0])
            rows = [(r[2], r[1]) for r in data[2:2 + n]]
        energies = {}
        for g, e in rows:
            j, e = (float(g) - 1) / 2, float(e)
            if j not in energies or e < energies[j]:
                energies[j] = e
        return energies
    except (OSError, IndexError, ValueError):
        return {}


def _meudon_level(level):
    """``v=0,J=2`` -> ``(2.0, None)``; ``El=2P,J=3/2`` -> ``(1.5, '2P')``; None if unmatched."""
    fields = dict(f.split('=', 1) for f in level.split(',') if '=' in f)
    if 'J' not in fields or fields.get('v', '0') != '0':
        return None
    if set(fields) - {'v', 'J', 'El', 'F'}:  # hyperfine F folds onto the rotational level
        return None
    try:
        return float(Fraction(fields['J'])), fields.get('El')
    except (ValueError, ZeroDivisionError):
        return None


def _meudon_frequency(species, upper, lower):
    """Line frequency [GHz] from molecular-data level energies, or NaN.

    Only lines within one electronic term match: the data files hold the
    J-resolved ground term, not excited terms such as C 1D.
    """
    up, lo = _meudon_level(upper), _meudon_level(lower)
    if up is None or lo is None or up[1] != lo[1]:
        return np.nan
    energies = _level_energies_by_j(species)
    e_up, e_lo = energies.get(up[0]), energies.get(lo[0])
    if e_up is None or e_lo is None or e_up == e_lo:
        return np.nan
    return abs(e_up - e_lo) * _GHZ_PER_CM


_MEUDON_LABEL_RE = re.compile(r'^I\((\S+) (.+)->(.+?)(?: angle \d+ deg)?\)?$')


@functools.lru_cache(maxsize=256)
def _meudon_line_columns(path):
    """Meudon PDR ``Line emission A<angle>`` layout from HDF5 metadata.

    Returns ``(angles, {species: [(raw_transition, column, GHz), ...]})``; every angle
    dataset shares the same column order.  ``((), {})`` for other files.
    """
    angles, lines, first = set(), {}, None
    try:
        with h5py.File(path, 'r') as hf:
            if METADATA_PATH not in hf:
                return (), {}
            md = hf[METADATA_PATH][:]
    except OSError:
        return (), {}
    for row in md:
        dset = _dec(row[1])
        if not dset.startswith('Line emission A'):
            continue
        angles.add(dset[len('Line emission A'):])
        first = first or dset
        if dset != first:
            continue
        match = _MEUDON_LABEL_RE.match(_dec(row[4]).strip())
        if not match:
            continue
        species = match.group(1).replace('_', '')
        try:
            col = int(float(_dec(row[2])))
        except (ValueError, TypeError):
            continue
        upper, lower = match.group(2), match.group(3)
        lines.setdefault(species, []).append(
            (_meudon_transition(upper, lower), col, _meudon_frequency(species, upper, lower)))
    return tuple(sorted(angles)), lines


def _erg_to_k_kms(intensity, freq_ghz):
    """erg cm⁻² s⁻¹ sr⁻¹ -> K km/s (Rayleigh-Jeans), as KoSens ``intensity_calc_to_K_km_per_s``.

    ∫T dv = I c³ / (2 k ν³); NaN when the frequency is unknown.
    """
    c_cgs, k_cgs = 2.99792458e10, 1.380649e-16
    nu = freq_ghz * 1e9
    if not np.isfinite(nu) or nu <= 0:
        return np.nan
    return intensity * c_cgs ** 3 / (2.0 * k_cgs * nu ** 3) / 1e5


def _read_hdf5_simline_rows(key):
    """Transition rows for a virtual ``<hdf5 path>::<group>::<idef>`` key.

    ``group`` is a KOSMA-τ ``SIMLINE output`` subgroup, or ``A<angle>/<species>``
    for Meudon PDR line emission: erg cm⁻² s⁻¹ sr⁻¹ on disk (``jerg``), converted
    to K km/s for ``jtemp`` with frequencies from ``lamda_files``.
    """
    path, grp, idef = key.rsplit('::', 2)
    if '/' in grp:
        angle, species = grp.split('/', 1)
        lines = _meudon_line_columns(path)[1].get(species, [])
        try:
            with h5py.File(path, 'r') as hf:
                values = np.ravel(hf[f'Integrated quantities/Intensities/Line emission {angle}'][0])
        except (OSError, KeyError):
            return []
        convert = _erg_to_k_kms if idef == 'jtemp' else (lambda i, _nu: i)
        return [dict(transition=t, frequency=nu, intensity=float(convert(values[c], nu)))
                for t, c, nu in lines if c < values.size]
    try:
        with h5py.File(path, 'r') as hf:
            ii = hf[f'{_HDF5_SIMLINE_GROUP}/{grp}/Integrated intensities']
            labels = [_dec(x) for x in ii['transition_labels'][()]]
            freqs = ii['frequencies'][()]
            values = ii[_HDF5_SIMLINE_COLUMNS[idef]][()]
    except (OSError, KeyError):
        return []
    return [dict(transition=t, frequency=float(f), intensity=float(v))
            for t, f, v in zip(labels, freqs, values)]


def _grid_has_hdf5():
    """True when the main grid comes from an HDF5 structure scan (not chemistry/SIMLINE)."""
    return bool(state._grid and state._grid.get('has_hdf5'))


def _grid_is_virtual():
    """True when parameter axes come from SIMLINE or chemistry, not an HDF5 grid."""
    return bool(state._grid and (state._grid.get('simline_only') or state._grid.get('chem_only')))


def _simline_sample_path(tok_tuple):
    if not state._simline or not tok_tuple:
        return None
    n = state._simline.get('filename_token_count', gn.N_GRID_PARAMS)
    file_key = gn.simline_file_key(tuple(tok_tuple), n)
    for file_key_stored, path in state._simline['files'].items():
        if file_key_stored[0] == file_key:
            return path
    return None


def _chem_sample_path(tok_tuple):
    """Chemistry HDF5 path for a parameter token tuple (chemistry-only mode)."""
    return _chem_path_for_store(state._chem, tok_tuple)


def _chem_path_for_store(store, tokens, *, allow_by_non_atten=False):
    """Resolve a chemistry HDF5 path from a token tuple.

    Primary chemistry uses exact matches only (like ``current_file`` on the HDF5
    grid).  Overlay chemistry also falls back to the non-attenuation key
    (like ``overlay_file``).
    """
    if not store or tokens is None:
        return None
    t = tuple(tokens)
    path = (store.get('files') or {}).get(t)
    if path or not allow_by_non_atten:
        return path
    return (store.get('by_non_atten') or {}).get(t[:N_PARAMS - 1])


def smli_file(tokens, species, idef, overlay=False):
    """Return the .smli path for one model point, or None."""
    store = state._simline_overlay if overlay else state._simline
    if not store:
        return None
    n = store.get('filename_token_count', gn.N_GRID_PARAMS)
    file_key = gn.simline_file_key(tuple(tokens), n)
    path = store['files'].get((file_key, species, idef))
    if path:
        return path
    # Attenuation token differs from the grid's (e.g. _00 grid, _40 .smli): match on the other axes.
    return store.get('by_non_atten', {}).get((file_key[:N_PARAMS - 1], species, idef))


def model_core_from_token_tuple(tok_tuple):
    """Model folder stem ``Model…_DD_MM_…`` for a full parameter token tuple."""
    if not tok_tuple:
        return None
    tok_tuple = tuple(tok_tuple)
    if state._grid and state._grid.get('token_cores'):
        core = state._grid['token_cores'].get(tok_tuple)
        if core:
            return core
    if state._grid and state._grid.get('files'):
        path = state._grid['files'].get(tok_tuple)
        if path:
            return os.path.splitext(os.path.basename(path))[0]
    spath = _simline_sample_path(tok_tuple)
    if spath:
        return gn.model_core_from_simline_path(spath)
    return None


def model_core_from_tokens(slider_values):
    """Model folder stem for the current slider selection."""
    return model_core_from_token_tuple(_tokens_from_values(slider_values))


def pv_fits_path(tokens, species, transition, quantity='intensity'):
    """Return the PV FITS path for one model point / species / transition."""
    if not state._simline or tokens is None or not species or transition is None:
        return None
    key = (tuple(tokens), species, str(transition))
    store_key = 'pv_tau_index' if quantity == 'tau' else 'pv_index'
    path = state._simline.get(store_key, {}).get(key)
    if path and os.path.isfile(path):
        return path
    model_core = model_core_from_token_tuple(tokens)
    if not model_core:
        return None
    candidate = ss.expected_pv_fits_path(
        state._simline['directory'], model_core, species, str(transition),
        quantity=quantity)
    return candidate if os.path.isfile(candidate) else None


def _sp_transition_options(tokens, species, quantity='intensity'):
    """Dropdown options for PV transitions at the current model point."""
    if not state._simline or tokens is None or not species:
        return []
    trans_key = 'pv_tau_transitions' if quantity == 'tau' else 'pv_transitions'
    raw_list = state._simline.get(trans_key, {}).get((tuple(tokens), species), [])
    if not raw_list:
        return []
    idef = 'tau' if quantity == 'tau' else SIMLINE_DEFAULT_IDEF
    smli_rows = {
        r['transition']: r
        for r in (state._simline['transitions'].get((species, idef)) or [])
    }

    def _sort_key(tr):
        row = smli_rows.get(tr)
        if row and np.isfinite(row.get('frequency', np.nan)):
            return (0, float(row['frequency']), '')
        return (1, 0.0, str(tr))

    opts = []
    for tr in sorted(raw_list, key=_sort_key):
        row = smli_rows.get(tr)
        label = row['label'] if row else _smli_transition_label(tr)
        opts.append({'label': label, 'value': tr})
    return opts


def get_smli_intensity(tokens, species, idef, transition_idx, overlay=False):
    """Intensity for one grid point and transition row index."""
    path = smli_file(tokens, species, idef, overlay=overlay)
    if not path:
        return np.nan
    rows = read_smli_file(path)
    try:
        idx = int(transition_idx)
    except (TypeError, ValueError):
        return np.nan
    # Row order differs between models (and between main / overlay grids), so the
    # transition is matched by rest frequency when it is known (KoSens
    # ``_resolve_smli_transition_row``); the index is only a fallback.
    opts = _simline_transition_options(species, idef)
    f_ref = opts[idx]['frequency'] if 0 <= idx < len(opts) else np.nan
    if np.isfinite(f_ref) and f_ref > 0:
        freqs = np.array([r['frequency'] for r in rows], dtype=float)
        ok = np.isfinite(freqs)
        if ok.any():
            j = int(np.nanargmin(np.where(ok, np.abs(freqs - f_ref), np.inf)))
            if abs(freqs[j] - f_ref) <= 1e-4 * f_ref:
                return float(rows[j]['intensity'])
            return np.nan  # line missing in this model
    try:
        return float(rows[idx]['intensity'])
    except IndexError:
        return np.nan


def _smli_transition_option_label(idx, transition, frequency):
    label = _smli_transition_label(transition)
    if np.isfinite(frequency):
        return f'{label}  ({frequency:.4g} GHz)'
    return label


def _intensity_unit_label(idef):
    if idef == 'jerg':
        return 'erg s\u207B\u00B9 cm\u207B\u00B2 sr\u207B\u00B9'
    if idef == 'tau':
        return '\u03c4'
    return 'K km/s'


def _quantity_axis_label(idef):
    """Y-axis / colorbar label for SIMLINE .smli quantities."""
    if idef == 'tau':
        return '\u03c4'
    unit = _intensity_unit_label(idef)
    return f'I [{unit}]'


def _simline_transition_options(species, idef):
    if not state._simline or not species:
        return []
    return list(state._simline['transitions'].get((species, idef), []))


def _default_simline_transition(species, idef):
    opts = _simline_transition_options(species, idef)
    return opts[0]['value'] if opts else None


def _grid_param_logscale(key):
    return PARAM_DEFS[_PARAM_IDX[key]]['logscale']


def _simline_line_key_options(idef):
    """Dropdown options for spectroscopic line keys in loaded SIMLINE."""
    keys = gf.list_simline_line_keys(state._simline, idef or SIMLINE_DEFAULT_IDEF)
    return [{'label': k, 'value': k} for k in keys]


def chem_file(values):
    """Find the primary chemistry HDF5 for the current slider selection."""
    if not state._chem:
        return None
    tokens = _tokens_from_values(values)
    if tokens is None:
        return None
    path = _chem_path_for_store(state._chem, tokens)
    if path or not _grid_has_hdf5():
        return path
    struct = current_file(values)
    if not struct:
        return None
    phys = (state._grid.get('phys_by_path') or {}).get(struct)
    return _chem_path_for_phys(state._chem, phys)


def _chem_labels(species, mode):
    """Reaction labels from the primary or overlay chemistry store."""
    for store in (state._chem, state._chem_overlay):
        labels = (store or {}).get('labels', {}).get(species, {}).get(mode, [])
        if labels:
            return labels
    return []


def _chem_labels_for_file(filepath, species, mode):
    """Reaction labels for a specific chemistry HDF5 path."""
    for store in (state._chem, state._chem_overlay):
        if not store:
            continue
        paths = set((store.get('files') or {}).values())
        paths.update((store.get('by_non_atten') or {}).values())
        if filepath in paths:
            return store.get('labels', {}).get(species, {}).get(mode, [])
    return _chem_labels(species, mode)
