"""2-D parameter-slice grids: grid scalars, contour data, resampling,
RGB channel data and input parsing.
"""
import os
import re

import numpy as np
import h5py

from prisma.core import grid_fit as gf
from prisma.core import grid_interp as gi
from prisma.core import cube_viewer as cv
from prisma.core import rgb_phase
from prisma import state
from prisma.constants import (
    _PARAM_IDX, DEFAULT_ERROR_DECIMATION, DEFAULT_ERROR_REL_THRESHOLD, DEFAULT_INTERP_CLIP,
    DEFAULT_INTERP_METHOD, DEFAULT_INTERP_NX, DEFAULT_INTERP_NY, INT_CONTOUR_COLORS,
    INT_EXTRA_CONTOUR_WIDTH, INT_OBS_BOUNDARY_COLOR, INT_OBS_BOUNDARY_JTEMP,
    INT_OBS_BOUNDARY_WIDTH, INT_SPAGHETTI_DEFAULT_ERROR_FRAC, INTERP_METHOD_OPTIONS, METADATA_PATH,
    N_PARAMS, PARAM_DEFS, PC_TO_CM, RGB_DEFAULT_GRID_SPECIES, SIMLINE_DEFAULT_IDEF,
    X_SHIFT_DIRECTION_OPTIONS, X_SHIFT_MATCH_RTOL, X_SHIFT_SCAN_DIRECTION
)
from prisma.core.grid_access import (
    _dec, _grid_has_hdf5, _intensity_unit_label, _simline_transition_options, _tokens_from_values,
    active_slice_planes, current_file, get_smli_intensity, overlay_file
)
from prisma.core.profiles import get_model
from prisma.core.parallel_load import preload_models
from prisma.core.labels import (
    _param_token_disp, _physical_param_value, format_species_html, get_chem_model
)
from prisma.core.grid_stats import (
    _chem_abundance, _GAS_GRAIN_HEAT_LABEL, _gas_grain_shell_split, _grid_model_triples,
    _integrated_x_for_species, _is_gas_grain_cooling_label, _total_column_density_from_hf,
    atten_mass_fraction, clump_column_nh, column_averaged_tgas, electron_fraction_edge,
    integrated_rel_abundance, total_column_density
)
from prisma.core.reactions import compute_reaction_contributions, get_reaction_data
from prisma.core.spectra import _C_UM_GHZ, _FREQUENCY_TO_GHZ, _SPECTRUM_GROUP, _WAVELENGTH_TO_UM


def _hc_x_title(data):
    """log10 axis title for the x parameter of a heat/cool data dict."""
    return _axis_label_contour(_param_def(data.get('x_key', 'crir')))


def _grid_heat_cool_dataframes(values, overlay=False, y_param='density', x_param='crir'):
    """Integrate heating/cooling per model over the (``y_param``, ``x_param``) subgrid.

    Every other parameter is held at the current slider tokens; the two chosen
    axes vary (default density and CRIR). Each component is volume-integrated KoSens-style
    (``4*pi*r^2 * rate dr``, rates already per volume, with radius flipped, prepended, converted pc->cm),
    and the gas-grain cooling channel is split into cooling vs dust->gas heating.

    Returns ``dict(x=..., y=..., x_key=..., y_key=..., heat={label: arr},
    cool={label: arr})`` with one entry per model (``x`` / ``y`` are log10 of the
    physical parameter values), or ``None`` when unavailable.  ``overlay=True``
    reads the attenuated twin of every main-grid model from the HDF5 overlay.
    """
    if not (state._grid and state._grid.get('has_hdf5')) or (overlay and not state._overlay):
        return None
    base = _tokens_from_values(values)
    if base is None:
        return None
    idx_y = _PARAM_IDX[y_param]
    idx_x = _PARAM_IDX[x_param]
    fixed = tuple((i, base[i]) for i in range(N_PARAMS) if i not in (idx_y, idx_x))
    fixed = fixed + (('overlay', state._overlay.get('directory')),) if overlay else fixed
    cache_key = fixed + (('y', y_param), ('x', x_param))
    if cache_key in state._heatcool_crir_cache:
        return state._heatcool_crir_cache[cache_key]

    y_def = PARAM_DEFS[idx_y]
    x_def = PARAM_DEFS[idx_x]
    y_vals, x_vals = [], []
    heat_acc = {lbl: [] for lbl, _ in state._heat_components}
    heat_acc[_GAS_GRAIN_HEAT_LABEL] = []
    cool_acc = {lbl: [] for lbl, _ in state._cool_components}

    n_fixed = len(fixed) - int(bool(overlay))
    preload_models((_overlay_path_for_tokens(t) if overlay else p)
                   for t, p in state._grid['files'].items()
                   if not any(t[i] != tok for i, tok in fixed[:n_fixed]))
    for tokens, path in state._grid['files'].items():
        if any(tokens[i] != tok for i, tok in fixed[:len(fixed) - int(bool(overlay))]):
            continue
        if overlay:
            path = _overlay_path_for_tokens(tokens)
            if not path:
                continue
        model = get_model(path)
        if model is None or model.get('heat') is None or model.get('radius') is None:
            continue
        radius = np.asarray(model['radius'], dtype=float)
        nH = np.asarray(model['nH'], dtype=float)
        if radius.size == 0 or nH.size == 0:
            continue
        r_comb = np.insert(radius[::-1], 0, 0.0) * PC_TO_CM
        m = r_comb.size
        # Rates are already per volume (erg cm⁻³ s⁻¹): no density weight
        # (KoSens ``total_heating_cooling_calculation``).
        shell = 4.0 * np.pi * r_comb ** 2

        def _integrate(col):
            c_comb = np.insert(col[::-1], 0, col[::-1][0])
            k = min(m, c_comb.size)
            return float(np.trapezoid(shell[:k] * c_comb[:k], r_comb[:k]))

        y_vals.append(float(np.log10(y_def['decode'](tokens[idx_y]))))
        x_vals.append(float(np.log10(x_def['decode'](tokens[idx_x]))))

        heat = np.asarray(model['heat'], dtype=float)
        for lbl, idx in state._heat_components:
            if idx < heat.shape[1]:
                heat_acc[lbl].append(_integrate(heat[:, idx]))
            else:
                heat_acc[lbl].append(np.nan)

        cool = model.get('cool')
        cool = np.asarray(cool, dtype=float) if cool is not None else None
        tgas, tdust = model.get('tgas'), model.get('tdust')
        gg_heat = np.nan
        for lbl, idx in state._cool_components:
            if cool is None or idx >= cool.shape[1]:
                cool_acc[lbl].append(np.nan)
                continue
            col = cool[:, idx]
            if _is_gas_grain_cooling_label(lbl):
                c_comb = np.insert(col[::-1], 0, col[::-1][0])
                cool_shell, heat_shell = _gas_grain_shell_split(c_comb, tgas, tdust)
                k = min(m, cool_shell.size)
                cool_acc[lbl].append(
                    float(np.trapezoid(shell[:k] * cool_shell[:k], r_comb[:k])))
                kh = min(m, heat_shell.size)
                gg_heat = float(np.trapezoid(shell[:kh] * heat_shell[:kh], r_comb[:kh]))
            else:
                cool_acc[lbl].append(_integrate(col))
        heat_acc[_GAS_GRAIN_HEAT_LABEL].append(gg_heat)

    if not y_vals:
        return None
    result = {
        'x': np.asarray(x_vals, dtype=float),
        'y': np.asarray(y_vals, dtype=float),
        'x_key': x_param,
        'y_key': y_param,
        'heat': {lbl: np.asarray(v, dtype=float) for lbl, v in heat_acc.items()},
        'cool': {lbl: np.asarray(v, dtype=float) for lbl, v in cool_acc.items()},
    }
    gg = result['heat'].get(_GAS_GRAIN_HEAT_LABEL)
    if gg is None or not np.any(np.isfinite(gg) & (gg != 0.0)):
        result['heat'].pop(_GAS_GRAIN_HEAT_LABEL, None)
    state._heatcool_crir_cache[cache_key] = result
    return result


def _family_profiles(values, vary, species, mode, top_k=3, context='fH2'):
    """Depth profiles of the models along ``vary`` (H3+ report Fig. 5, any species).

    Other parameters are held at the slider tokens.  Per model:
      * ``x``: x(species) = n/n_H vs A_V (chemistry ``Densities`` / ``protdens``);
      * ``ctx``: f_H2 = 2 n(H2)/n_H (``context='fH2'``) or x(context species);
      * ``local[label]``: local share of the ``mode`` rate in each depth cell,
            s_j(A_V) = |R_j(A_V)| / Σ_i |R_i(A_V)|     (NaN where Σ_i |R_i| = 0).
    The ``top_k`` reactions are those with the largest integrated share
    (``compute_reaction_contributions``, as the grid-share figure) in any model.
    Returns ``dict(models=[...], shown=[labels], vary=vary, fixed=[(key, value)])``.
    """
    if not state._chem or not species:
        return None
    base = _tokens_from_values(values)
    if base is None:
        return None
    vdef = _param_def(vary)
    models, best = [], {}
    for tokens, path, struct in _grid_model_triples(base, (vary,)):
        data = get_reaction_data(path, species, mode, cache=False)
        if data is None:
            continue
        chem = get_chem_model(path) or {}
        smod = (get_model(struct) if struct else None) or {}
        n_h = chem.get('nH', smod.get('nH'))
        mat = np.abs(np.asarray(data['matrix'], dtype=float))
        tot = mat.sum(axis=1)
        with np.errstate(invalid='ignore', divide='ignore'):
            local = np.where(tot[:, None] > 0, mat / tot[:, None], np.nan)
        base_model = smod or chem
        stats = compute_reaction_contributions(
            data['matrix'], {**base_model, 'av': base_model.get('av', data['av'])}, species)
        for j, st in stats.items():
            f = st.get('fraction_pct', np.nan)
            if np.isfinite(f):
                lab = data['labels'][j]
                best[lab] = max(best.get(lab, 0.0), f)
        if context == 'fH2':
            ctx = _chem_abundance(path, 'H2', n_h)
            ctx = None if ctx is None else 2.0 * ctx
        else:
            ctx = _chem_abundance(path, context, n_h)
        models.append(dict(value=float(np.log10(vdef['decode'](tokens[_PARAM_IDX[vary]]))),
                           av=data['av'], x=_chem_abundance(path, species, n_h), ctx=ctx,
                           local={lab: local[:, j] for j, lab in enumerate(data['labels'])}))
    if not models:
        return None
    models.sort(key=lambda m: m['value'])
    shown = sorted(best, key=best.get, reverse=True)[:max(1, int(top_k))]
    fixed = [(p['key'], p['decode'](base[i])) for i, p in enumerate(PARAM_DEFS)
             if p['key'] != vary
             and len(((state._grid or {}).get('axis_tokens') or {}).get(p['key'], [])) > 1]
    return dict(models=models, shown=shown, vary=vary, fixed=fixed)


def _middle_token(key):
    toks = state._grid['axis_tokens'][key]
    return toks[len(toks) // 2]


def _token_list_from_sliders(slider_values):
    """Full parameter token list from profile sliders, else grid midpoints."""
    if slider_values is not None:
        toks = _tokens_from_values(list(slider_values))
        if toks is not None:
            return list(toks)
    return [_middle_token(p['key']) for p in PARAM_DEFS]


def _sort_probe_axis(phys, logscale):
    phys = np.asarray(phys, dtype=float)
    if logscale:
        order = np.argsort(np.log10(np.maximum(phys, np.finfo(float).tiny)))
    else:
        order = np.argsort(phys)
    return phys[order], order


def _model_point_tokens(slider_values=None, int_slice_indices=None):
    """Resolve the full model token tuple for the current UI selection."""
    if not state._grid:
        return None
    if int_slice_indices and state._grid.get('simline_only'):
        tokens = _token_list_from_sliders(slider_values)
        for plane, idx in zip(active_slice_planes(), int_slice_indices):
            if not plane.get('active') or not plane.get('slice'):
                continue
            sk = plane['slice']
            try:
                tokens[_PARAM_IDX[sk]] = state._grid['axis_tokens'][sk][int(idx)]
            except (IndexError, TypeError, ValueError):
                pass
        return tuple(tokens)
    if slider_values is not None:
        toks = _tokens_from_values(list(slider_values))
        if toks is not None:
            return toks
    return tuple(_token_list_from_sliders(slider_values))


def _param_def(key):
    return PARAM_DEFS[_PARAM_IDX[key]]


def _plane_plot_axes(plane):
    """Return (x_key, y_key, slice_key); prefer ζ on the x-axis when it is plotted."""
    if not plane.get('active'):
        return plane.get('x'), plane.get('y'), plane.get('slice')
    xk, yk, sk = plane['x'], plane['y'], plane['slice']
    if yk == 'crir' and xk != 'crir':
        xk, yk = yk, xk
    return xk, yk, sk


def _axis_label(pdef):
    if pdef['key'] == 'density':
        return 'n<sub>H</sub> (cm<sup>-3</sup>)'
    if pdef['key'] == 'fuv':
        return '\u03C7 (Draine)'
    if pdef['key'] == 'crir':
        return '\u03B6 (s<sup>-1</sup>)'
    if pdef['key'] == 'mass':
        return 'M (M<sub>\u2299</sub>)'
    return pdef['name']


def _quantity_label(quantity):
    if quantity == 'tgas':
        return 'T<sub>gas</sub> (K)'
    if quantity == 'tgas_col':
        return '⟨T<sub>gas</sub>⟩<sub>N</sub> (K)'
    if quantity == 'atten_mass_frac':
        return 'f<sub>att</sub> = M<sub>att</sub>/M<sub>clump</sub>'
    if quantity == 'clump_column_N_H':
        return 'N<sub>H</sub> (cm<sup>-2</sup>)'
    if quantity == 'tdust':
        return 'T<sub>dust</sub> (K)'
    if quantity == 'nh':
        return 'n<sub>H</sub> (cm<sup>-3</sup>)'
    if quantity == 'xe':
        return 'x<sub>e</sub> = n(e<sup>-</sup>)/n<sub>H</sub>'
    if quantity.startswith('species:'):
        sp = quantity.split(':', 1)[1]
        return f'X<sub>{format_species_html(sp)}</sub>'
    if quantity.startswith('cdens:'):
        sp = quantity.split(':', 1)[1]
        return f'N({format_species_html(sp)}) (cm<sup>-2</sup>)'
    if quantity.startswith('colavg:'):
        sp = quantity.split(':', 1)[1]
        return f'⟨x({format_species_html(sp)})⟩ = N/N<sub>H</sub>'
    if quantity.startswith('X(') and ')/X(' in quantity:
        try:
            left, right = quantity.split(')/X(', 1)
            num = left[2:]
            den = right.rstrip(')')
            return (f'X<sub>{format_species_html(num)}</sub>/'
                    f'X<sub>{format_species_html(den)}</sub>')
        except ValueError:
            return quantity
    return quantity


def _as_str_list(value):
    """Normalize a dropdown value to a list of non-empty strings."""
    if value is None or value == '':
        return []
    if isinstance(value, (list, tuple)):
        return [str(v) for v in value if v is not None and v != '']
    return [str(value)]


def _first_str(value):
    items = _as_str_list(value)
    return items[0] if items else None


def get_grid_scalar(filepath, quantity):
    """Scalar for contour grids (species: integrated X; diagnostics: see labels)."""
    cache_key = (filepath, quantity)
    if cache_key in state._scalar_cache:
        return state._scalar_cache[cache_key]
    try:
        if str(quantity).startswith('cdens:'):
            val = total_column_density(filepath, quantity.split(':', 1)[1])
        elif quantity == 'clump_column_N_H':
            val = clump_column_nh(filepath)
        elif str(quantity).startswith('colavg:'):
            # ⟨x⟩ = N(X) / N_H, both KoSens ``cd_*`` integrated columns of the same model
            n_h = clump_column_nh(filepath)
            val = (total_column_density(filepath, quantity.split(':', 1)[1]) / n_h
                   if np.isfinite(n_h) and n_h > 0 else np.nan)
        else:
            model = get_model(filepath)
            if quantity == 'tgas':
                val = float(np.asarray(model['tgas'], float)[0])
            elif quantity == 'tgas_col':
                val = column_averaged_tgas(model)
            elif quantity == 'atten_mass_frac':
                val = atten_mass_fraction(model)
            elif quantity == 'tdust':
                val = float(np.asarray(model['tdust'], float)[0])
            elif quantity == 'nh':
                val = float(np.asarray(model['nH'], float)[0])
            elif quantity == 'xe':
                val = electron_fraction_edge(model)
            elif quantity.startswith('species:'):
                sp = quantity.split(':', 1)[1]
                val = integrated_rel_abundance(model, sp)
            else:
                val = np.nan
    except (IndexError, TypeError, ValueError):
        val = np.nan
    state._scalar_cache[cache_key] = val
    return val


def _axis_plot_coords(values, pdef):
    """Map physical axis values to plot coordinates (log params -> log10)."""
    arr = np.asarray(values, dtype=float)
    if pdef['logscale']:
        return np.where(arr > 0, np.log10(arr), np.nan)
    return arr


def _axis_label_contour(pdef):
    """Axis label matching KoSens grid plots (log10 on a linear axis)."""
    if pdef['key'] == 'density':
        return 'log<sub>10</sub> n<sub>H</sub> (cm<sup>-3</sup>)'
    if pdef['key'] == 'fuv':
        return 'log<sub>10</sub> \u03C7 (Draine)'
    if pdef['key'] == 'crir':
        return 'log<sub>10</sub> \u03B6 (s<sup>-1</sup>)'
    if pdef['key'] == 'mass':
        return 'log<sub>10</sub> M (M<sub>\u2299</sub>)'
    return pdef['name']


def _plot_coord_span(coords):
    """Span of axis values used for square-ish contour aspect ratio."""
    arr = np.asarray(coords, dtype=float)
    fin = arr[np.isfinite(arr)]
    if fin.size < 2:
        return 1.0
    span = float(np.max(fin) - np.min(fin))
    return span if span > 0 else 1.0


def _contour_data_aspect(x_plot, y_plot):
    """y/x span ratio in plot coordinates (log axes when applicable)."""
    return _plot_coord_span(y_plot) / _plot_coord_span(x_plot)


def _apply_zscale(Z, zscale):
    """Map physical Z to plot values; return (Zplot, zmin, zmax)."""
    Zplot = np.asarray(Z, dtype=float)
    if zscale == 'log':
        Zplot = np.where(Zplot > 0, np.log10(Zplot), np.nan)
    fin = Zplot[np.isfinite(Zplot)]
    if fin.size == 0:
        return Zplot, None, None
    zmin = float(np.nanmin(fin))
    zmax = float(np.nanmax(fin))
    if zmin == zmax:
        pad = 0.5 if zscale == 'log' else (abs(zmin) * 0.05 + 1e-30)
        zmin, zmax = zmin - pad, zmax + pad
    return Zplot, zmin, zmax


def _parse_int_extra_contour_levels(text):
    """Parse comma/semicolon/whitespace-separated intensity levels (physical units)."""
    if text is None:
        return []
    raw = str(text).strip()
    if not raw:
        return []
    levels = []
    for part in re.split(r'[,;\s]+', raw):
        if not part:
            continue
        try:
            v = float(part)
        except ValueError:
            continue
        if np.isfinite(v):
            levels.append(v)
    return levels


def _parse_int_extra_contour_colors(text, n_levels):
    """Parse CSS colors for extra contours; cycle palette when under-specified.

    Empty / blank → one colour per level from ``INT_CONTOUR_COLORS``.
    One colour → reuse for every level (legacy single-colour behaviour).
    Several colours → assign in order, cycling if fewer than ``n_levels``.
    """
    n = max(int(n_levels), 0)
    if n == 0:
        return []
    raw = (text or '').strip()
    if not raw:
        # Legacy single-contour default is black; multi-level uses a palette.
        if n == 1:
            return ['black']
        return [INT_CONTOUR_COLORS[i % len(INT_CONTOUR_COLORS)] for i in range(n)]
    colors = [c.strip() for c in re.split(r'[,;]+', raw) if c.strip()]
    if not colors:
        if n == 1:
            return ['black']
        return [INT_CONTOUR_COLORS[i % len(INT_CONTOUR_COLORS)] for i in range(n)]
    if len(colors) == 1:
        return [colors[0]] * n
    return [colors[i % len(colors)] for i in range(n)]


def _physical_to_plot_intensity(level, zscale):
    """Map a physical intensity level to the Z array used in contour plots."""
    if level is None or not np.isfinite(level):
        return None
    if zscale == 'log':
        if level <= 0:
            return None
        return float(np.log10(level))
    return float(level)


def _build_intensity_line_contours(idef, zscale, show_obs_boundary,
                                   extra_levels_text, extra_color):
    """Build line-only contour specs for observational and user levels."""
    lines = []
    if show_obs_boundary and idef == 'jtemp':
        lvl = _physical_to_plot_intensity(INT_OBS_BOUNDARY_JTEMP, zscale)
        if lvl is not None:
            lines.append(dict(
                level=lvl,
                color=INT_OBS_BOUNDARY_COLOR,
                width=INT_OBS_BOUNDARY_WIDTH,
                label=f'obs. limit ({INT_OBS_BOUNDARY_JTEMP:g} K km/s)',
            ))
    phys_levels = _parse_int_extra_contour_levels(extra_levels_text)
    colors = _parse_int_extra_contour_colors(extra_color, len(phys_levels))
    unit = _intensity_unit_label(idef)
    for phys, color in zip(phys_levels, colors):
        lvl = _physical_to_plot_intensity(phys, zscale)
        if lvl is not None:
            lines.append(dict(
                level=lvl,
                color=color,
                width=INT_EXTRA_CONTOUR_WIDTH,
                label=f'{phys:g} {unit}',
            ))
    return lines


def _parse_spaghetti_contour_spec(text, available_keys=None):
    """Parse named observed intensities for spaghetti / χ² intersection.

    Accepts JSON ``{"CO(1-0)": 1.2, ...}`` or line-oriented text::

        CO(1-0) = 1.2
        CO(2-1): 3.5 ± 0.7
        C+(158um): 5.0, 1.0

    Optional second number / ± term is the intensity error; otherwise
    ``INT_SPAGHETTI_DEFAULT_ERROR_FRAC`` of the level is used.

    Returns
    -------
    list of dict
        ``{name, level, error}`` for each successfully parsed entry.
    """
    if text is None:
        return []
    raw = str(text).strip()
    if not raw:
        return []

    available = set(available_keys or [])
    entries = []

    def _append(name, level, error=None):
        name = str(name).strip()
        if not name:
            return
        try:
            level = float(level)
        except (TypeError, ValueError):
            return
        if not np.isfinite(level):
            return
        if error is None:
            error = abs(level) * INT_SPAGHETTI_DEFAULT_ERROR_FRAC
        else:
            try:
                error = float(error)
            except (TypeError, ValueError):
                error = abs(level) * INT_SPAGHETTI_DEFAULT_ERROR_FRAC
        if not np.isfinite(error) or error <= 0:
            error = abs(level) * INT_SPAGHETTI_DEFAULT_ERROR_FRAC or 1e-30
        if available and name not in available:
            # Soft match: case-insensitive / unique prefix among available keys.
            lower = name.lower()
            matches = [k for k in available if k.lower() == lower]
            if not matches:
                matches = [k for k in available if k.lower().startswith(lower)]
            if len(matches) == 1:
                name = matches[0]
            else:
                return
        entries.append(dict(name=name, level=level, error=error))

    if raw.startswith('{'):
        try:
            data = gf.parse_json_dict(raw)
        except Exception:
            data = None
        if isinstance(data, dict):
            for k, v in data.items():
                if isinstance(v, (list, tuple)) and len(v) >= 1:
                    _append(k, v[0], v[1] if len(v) > 1 else None)
                elif isinstance(v, dict):
                    _append(k, v.get('level', v.get('value')),
                            v.get('error', v.get('err')))
                else:
                    _append(k, v)
            return entries

    line_re = re.compile(
        r'^\s*(.+?)\s*[=:]\s*([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)'
        r'(?:\s*(?:±|\+/-|\+\/\-|,|;)\s*'
        r'([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?))?\s*$'
    )
    for line in raw.splitlines():
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        m = line_re.match(line)
        if not m:
            continue
        _append(m.group(1), m.group(2), m.group(3))
    return entries


def compute_chi2_surface(x_plot, y_plot, grids, levels, errors):
    """Compute χ² = Σ ((Z − level)/error)² surface over the grid.

    Returns
    -------
    chi2_grid : 2-D array shaped (len(y_plot), len(x_plot))
        The χ² value at each grid point.
    """
    x_arr = np.asarray(x_plot, dtype=float)
    y_arr = np.asarray(y_plot, dtype=float)
    chi2_grid = np.zeros((y_arr.size, x_arr.size), dtype=float)
    
    for grid, level, err in zip(grids, levels, errors):
        z = np.asarray(grid, dtype=float)
        if z.shape == (y_arr.size, x_arr.size) and err > 0:
            residual = (z - level) / err
            chi2_grid += np.where(np.isfinite(residual), residual ** 2, 0)
    
    return chi2_grid


def find_nearest_contour_point(x_plot, y_plot, grids, levels, errors):
    """Minimise χ² = Σ ((Z − level)/error)² over plot-coordinate space.

    Uses multiple starting points to avoid local minima:
    - Grid center
    - Grid corners
    - Points near the minimum of the chi2 surface

    Parameters
    ----------
    x_plot, y_plot : 1-D arrays
        Plot-axis coordinates (log10 for logscale parameters).
    grids : sequence of 2-D arrays
        Intensity grids shaped ``(len(y_plot), len(x_plot))``.
    levels, errors : sequence of float
        Observed contour levels and uncertainties.

    Returns
    -------
    dict or None
        ``x``, ``y`` (plot coords), ``chi2``, ``relative_chi2``, ``chi2_surface`` on success.
    """
    from scipy.interpolate import RegularGridInterpolator
    from scipy.optimize import minimize

    if len(grids) < 1:
        return None
    x_arr = np.asarray(x_plot, dtype=float)
    y_arr = np.asarray(y_plot, dtype=float)
    if x_arr.size < 2 or y_arr.size < 2:
        return None
    x_min, x_max = float(np.nanmin(x_arr)), float(np.nanmax(x_arr))
    y_min, y_max = float(np.nanmin(y_arr)), float(np.nanmax(y_arr))
    if not np.isfinite([x_min, x_max, y_min, y_max]).all():
        return None

    # Compute chi2 surface for plotting and finding starting points
    chi2_surface = compute_chi2_surface(x_plot, y_plot, grids, levels, errors)
    
    # Find approximate minimum from grid (for starting point)
    finite_chi2 = np.where(np.isfinite(chi2_surface), chi2_surface, np.inf)
    min_idx = np.unravel_index(np.argmin(finite_chi2), finite_chi2.shape)
    grid_min_x = x_arr[min_idx[1]]
    grid_min_y = y_arr[min_idx[0]]

    interpolators = []
    for grid in grids:
        z = np.asarray(grid, dtype=float)
        if z.shape != (y_arr.size, x_arr.size):
            return None
        interpolators.append(RegularGridInterpolator(
            (y_arr, x_arr), z, method='linear',
            bounds_error=False, fill_value=np.nan,
        ))

    def chi2_func(pt):
        chi2 = 0.0
        for interp, level, err in zip(interpolators, levels, errors):
            val = float(interp([[pt[1], pt[0]]])[0])
            if np.isfinite(val) and err > 0:
                chi2 += ((val - level) / err) ** 2
        return chi2

    # Multiple starting points: center, corners, grid minimum, and intermediate points
    starting_points = [
        ((x_min + x_max) / 2.0, (y_min + y_max) / 2.0),  # center
        (grid_min_x, grid_min_y),                         # grid-based minimum
        (x_min, y_min), (x_max, y_min),                   # corners
        (x_min, y_max), (x_max, y_max),
        ((x_min + x_max) / 2.0, y_min),                   # edge midpoints
        ((x_min + x_max) / 2.0, y_max),
        (x_min, (y_min + y_max) / 2.0),
        (x_max, (y_min + y_max) / 2.0),
    ]
    
    best_result = None
    best_chi2 = np.inf
    
    for x0, y0 in starting_points:
        try:
            result = minimize(
                chi2_func,
                np.array([x0, y0]),
                method='L-BFGS-B',
                bounds=[(x_min, x_max), (y_min, y_max)],
            )
            if result.success and result.fun < best_chi2:
                best_chi2 = result.fun
                best_result = result
        except Exception:
            continue
    
    if best_result is None:
        # Fall back to grid minimum
        best_x, best_y = grid_min_x, grid_min_y
        best_chi2 = float(finite_chi2[min_idx])
    else:
        best_x = float(best_result.x[0])
        best_y = float(best_result.x[1])
        best_chi2 = float(best_result.fun)
    
    n = len(levels)
    return dict(
        x=best_x,
        y=best_y,
        chi2=best_chi2,
        relative_chi2=best_chi2 / n if n else best_chi2,
        chi2_surface=chi2_surface,
    )


def _overlay_path_for_tokens(tokens):
    """HDF5 overlay file for a full or attenuation-matched token tuple."""
    if not state._overlay:
        return None
    t = tuple(tokens)
    return state._overlay['files'].get(t) or state._overlay['by_non_atten'].get(t[:N_PARAMS - 1])


def _parse_optional_float(value):
    if value is None or value == '':
        return None
    try:
        v = float(value)
        return v if np.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def _parse_interp_resolution(value, default):
    try:
        n = int(value)
        return max(n, 2)
    except (TypeError, ValueError):
        return default


def _parse_interp_method(value):
    allowed = {o['value'] for o in INTERP_METHOD_OPTIONS}
    return value if value in allowed else DEFAULT_INTERP_METHOD


def _interp_config(ny, nx, x_lim, y_lim, method, clip):
    return dict(
        target_shape=(_parse_interp_resolution(ny, DEFAULT_INTERP_NY),
                      _parse_interp_resolution(nx, DEFAULT_INTERP_NX)),
        x_lim=_parse_optional_float(x_lim),
        y_lim=_parse_optional_float(y_lim),
        interpolation_method=_parse_interp_method(method),
        clip_to_bounds=bool(clip and 'clip' in clip),
        log_values=True,
    )


def _parse_error_decimation(value):
    try:
        n = int(value)
        return max(n, 2)
    except (TypeError, ValueError):
        return DEFAULT_ERROR_DECIMATION


def _parse_error_rel_threshold(value):
    try:
        v = float(value)
        return v if np.isfinite(v) and v >= 0 else DEFAULT_ERROR_REL_THRESHOLD
    except (TypeError, ValueError):
        return DEFAULT_ERROR_REL_THRESHOLD


# Bounded quantities where 0 is physical (f_att = 0: nothing attenuated): resampled in
# linear space, since log interpolation floors zeros to the smallest positive value.
_LINEAR_INTERP_QUANTITIES = frozenset({'atten_mass_frac'})


def _interp_for(quantity, interp_config):
    if quantity in _LINEAR_INTERP_QUANTITIES:
        return {**interp_config, 'log_values': False}
    return interp_config


def resample_slice_grid(x_phys, y_phys, Z, xdef, ydef,
                        target_shape=(DEFAULT_INTERP_NY, DEFAULT_INTERP_NX),
                        x_lim=None, y_lim=None,
                        method=DEFAULT_INTERP_METHOD,
                        clip_to_bounds=DEFAULT_INTERP_CLIP,
                        log_values=True,
                        interpolation_method=None,
                        smoothing_order=3):
    """Resample a native 2-D slice grid (KoSens ``resampled_grid_data`` + log axes)."""
    imethod = interpolation_method if interpolation_method is not None else method
    final_x, final_y, Z_new = gi.resample_grid_2d_kosens(
        x_phys, y_phys, Z,
        x_logscale=xdef['logscale'],
        y_logscale=ydef['logscale'],
        target_shape=target_shape,
        x_lim=x_lim,
        y_lim=y_lim,
        interpolation_method=imethod,
        smoothing_order=smoothing_order,
        clip_to_bounds=clip_to_bounds,
        log_values=log_values,
    )
    return final_x, final_y, Z_new, xdef, ydef


def _native_abundance_grid(plane, slice_token, quantity):
    """Native (unresampled) 2-D abundance / diagnostic grid for one slice plane."""
    xk, yk, sk = _plane_plot_axes(plane)
    x_tokens = state._grid['axis_tokens'][xk]
    y_tokens = state._grid['axis_tokens'][yk]
    xdef, ydef = _param_def(xk), _param_def(yk)

    nx, ny = len(x_tokens), len(y_tokens)
    Z = np.full((ny, nx), np.nan)
    for ix, xt in enumerate(x_tokens):
        for iy, yt in enumerate(y_tokens):
            tokens = [_middle_token(p['key']) for p in PARAM_DEFS]
            tokens[_PARAM_IDX[xk]] = xt
            tokens[_PARAM_IDX[yk]] = yt
            tokens[_PARAM_IDX[sk]] = slice_token
            path = state._grid['files'].get(tuple(tokens))
            if path:
                Z[iy, ix] = get_grid_scalar(path, quantity)

    x_phys = np.array([_physical_param_value(xdef['key'], t) for t in x_tokens], dtype=float)
    y_phys = np.array([_physical_param_value(ydef['key'], t) for t in y_tokens], dtype=float)
    x_phys, y_phys, Z = gi.align_grid_axes_ascending(
        x_phys, y_phys, Z, x_logscale=xdef['logscale'], y_logscale=ydef['logscale'],
    )
    return x_phys, y_phys, Z, xdef, ydef


def _native_intensity_grid(plane, slice_token, species, idef, transition_idx,
                           slider_values=None):
    """Native (unresampled) 2-D SIMLINE intensity grid for one slice plane."""
    xk, yk, sk = _plane_plot_axes(plane)
    x_tokens = state._grid['axis_tokens'][xk]
    y_tokens = state._grid['axis_tokens'][yk]
    xdef, ydef = _param_def(xk), _param_def(yk)

    nx, ny = len(x_tokens), len(y_tokens)
    Z = np.full((ny, nx), np.nan)
    for ix, xt in enumerate(x_tokens):
        for iy, yt in enumerate(y_tokens):
            tokens = _token_list_from_sliders(slider_values)
            tokens[_PARAM_IDX[xk]] = xt
            tokens[_PARAM_IDX[yk]] = yt
            tokens[_PARAM_IDX[sk]] = slice_token
            Z[iy, ix] = get_smli_intensity(
                tokens, species, idef, transition_idx)

    x_phys = np.array([_physical_param_value(xdef['key'], t) for t in x_tokens], dtype=float)
    y_phys = np.array([_physical_param_value(ydef['key'], t) for t in y_tokens], dtype=float)
    x_phys, y_phys, Z = gi.align_grid_axes_ascending(
        x_phys, y_phys, Z, x_logscale=xdef['logscale'], y_logscale=ydef['logscale'],
    )
    return x_phys, y_phys, Z, xdef, ydef


def _shift_panel_colorbar_title(xdef):
    if xdef['key'] == 'crir':
        return 'log<sub>10</sub>(\u03B6<sub>match</sub>/\u03B6<sub>nom</sub>) [dex]'
    if xdef['key'] == 'density':
        return 'log<sub>10</sub>(n<sub>match</sub>/n<sub>nom</sub>) [dex]'
    if xdef['key'] == 'fuv':
        return 'log<sub>10</sub>(\u03C7<sub>match</sub>/\u03C7<sub>nom</sub>) [dex]'
    return 'log<sub>10</sub>(x<sub>match</sub>/x<sub>nom</sub>) [dex]'


def _parse_shift_rtol(value):
    try:
        v = float(value)
        return v if np.isfinite(v) and v >= 0 else X_SHIFT_MATCH_RTOL
    except (TypeError, ValueError):
        return X_SHIFT_MATCH_RTOL


def _parse_shift_scan_direction(value):
    allowed = {o['value'] for o in X_SHIFT_DIRECTION_OPTIONS}
    return value if value in allowed else X_SHIFT_SCAN_DIRECTION


def build_slice_grid(plane, slice_token, quantity, interp_config=None):
    """Build a 2-D array Z[iy, ix] for one parameter plane at fixed ``slice_token``."""
    xk, yk, sk = _plane_plot_axes(plane)
    x_tokens = state._grid['axis_tokens'][xk]
    y_tokens = state._grid['axis_tokens'][yk]
    xdef, ydef = _param_def(xk), _param_def(yk)

    nx, ny = len(x_tokens), len(y_tokens)
    Z = np.full((ny, nx), np.nan)
    for ix, xt in enumerate(x_tokens):
        for iy, yt in enumerate(y_tokens):
            tokens = [_middle_token(p['key']) for p in PARAM_DEFS]
            tokens[_PARAM_IDX[xk]] = xt
            tokens[_PARAM_IDX[yk]] = yt
            tokens[_PARAM_IDX[sk]] = slice_token
            path = state._grid['files'].get(tuple(tokens))
            if path:
                Z[iy, ix] = get_grid_scalar(path, quantity)

    x_phys = np.array([_physical_param_value(xdef['key'], t) for t in x_tokens], dtype=float)
    y_phys = np.array([_physical_param_value(ydef['key'], t) for t in y_tokens], dtype=float)

    x_phys, y_phys, Z = gi.align_grid_axes_ascending(
        x_phys, y_phys, Z,
        x_logscale=xdef['logscale'],
        y_logscale=ydef['logscale'],
    )

    if interp_config:
        return resample_slice_grid(x_phys, y_phys, Z, xdef, ydef, **_interp_for(quantity, interp_config))
    return x_phys, y_phys, Z, xdef, ydef


def build_overlay_slice_grid(plane, slice_token, quantity, interp_config=None):
    """Like ``build_slice_grid`` but reads scalars from the overlay HDF5 grid."""
    xk, yk, sk = _plane_plot_axes(plane)
    x_tokens = state._grid['axis_tokens'][xk]
    y_tokens = state._grid['axis_tokens'][yk]
    xdef, ydef = _param_def(xk), _param_def(yk)

    nx, ny = len(x_tokens), len(y_tokens)
    Z = np.full((ny, nx), np.nan)
    for ix, xt in enumerate(x_tokens):
        for iy, yt in enumerate(y_tokens):
            tokens = [_middle_token(p['key']) for p in PARAM_DEFS]
            tokens[_PARAM_IDX[xk]] = xt
            tokens[_PARAM_IDX[yk]] = yt
            tokens[_PARAM_IDX[sk]] = slice_token
            path = _overlay_path_for_tokens(tokens)
            if path:
                Z[iy, ix] = get_grid_scalar(path, quantity)

    x_phys = np.array([_physical_param_value(xdef['key'], t) for t in x_tokens], dtype=float)
    y_phys = np.array([_physical_param_value(ydef['key'], t) for t in y_tokens], dtype=float)

    x_phys, y_phys, Z = gi.align_grid_axes_ascending(
        x_phys, y_phys, Z,
        x_logscale=xdef['logscale'],
        y_logscale=ydef['logscale'],
    )

    if interp_config:
        return resample_slice_grid(x_phys, y_phys, Z, xdef, ydef, **_interp_for(quantity, interp_config))
    return x_phys, y_phys, Z, xdef, ydef


def build_slice_grids_for_quantities(plane, slice_token, quantities, interp_config=None,
                                     overlay=False):
    """Build several 2-D slice maps from one walk over the model files.

    Species abundances are integrated together from each model's dens array so
    ``Add all species`` does not repeat the HDF5 / volume-integral work.
    """
    quantities = [q for q in dict.fromkeys(quantities) if q]
    if not quantities or not plane.get('active') or not state._grid:
        return {q: None for q in quantities}

    xk, yk, sk = _plane_plot_axes(plane)
    x_tokens = state._grid['axis_tokens'][xk]
    y_tokens = state._grid['axis_tokens'][yk]
    xdef, ydef = _param_def(xk), _param_def(yk)
    nx, ny = len(x_tokens), len(y_tokens)
    Zs = {q: np.full((ny, nx), np.nan) for q in quantities}

    species_qtys = [q for q in quantities if str(q).startswith('species:')]
    cdens_qtys = [q for q in quantities if str(q).startswith('cdens:')]
    other_qtys = [q for q in quantities if q not in species_qtys and q not in cdens_qtys]
    species_names = [q.split(':', 1)[1] for q in species_qtys]
    cdens_names = [q.split(':', 1)[1] for q in cdens_qtys]

    ixk, iyk, isk = _PARAM_IDX[xk], _PARAM_IDX[yk], _PARAM_IDX[sk]
    base_tokens = [_middle_token(p['key']) for p in PARAM_DEFS]

    def _cell_path(xt, yt):
        tokens = list(base_tokens)
        tokens[ixk] = xt
        tokens[iyk] = yt
        tokens[isk] = slice_token
        return (_overlay_path_for_tokens(tokens) if overlay
                else state._grid['files'].get(tuple(tokens)))

    if species_qtys:
        preload_models(_cell_path(xt, yt) for xt in x_tokens for yt in y_tokens)
    for ix, xt in enumerate(x_tokens):
        for iy, yt in enumerate(y_tokens):
            path = _cell_path(xt, yt)
            if not path:
                continue
            if species_qtys:
                model = get_model(path)
                xs = _integrated_x_for_species(model, species_names)
                for q, sp in zip(species_qtys, species_names):
                    val = xs[sp]
                    Zs[q][iy, ix] = val
                    state._scalar_cache[(path, q)] = val
            if cdens_qtys:
                try:
                    with h5py.File(path, 'r') as hf:
                        for q, sp in zip(cdens_qtys, cdens_names):
                            val = _total_column_density_from_hf(hf, sp)
                            Zs[q][iy, ix] = val
                            state._scalar_cache[(path, q)] = val
                except OSError:
                    pass
            for q in other_qtys:
                Zs[q][iy, ix] = get_grid_scalar(path, q)

    x_phys = np.array([_physical_param_value(xdef['key'], t) for t in x_tokens], dtype=float)
    y_phys = np.array([_physical_param_value(ydef['key'], t) for t in y_tokens], dtype=float)
    results = {}
    for q, Z in Zs.items():
        xp, yp, Zq = gi.align_grid_axes_ascending(
            x_phys, y_phys, Z,
            x_logscale=xdef['logscale'],
            y_logscale=ydef['logscale'],
        )
        if interp_config:
            results[q] = resample_slice_grid(xp, yp, Zq, xdef, ydef, **_interp_for(q, interp_config))
        else:
            results[q] = (xp, yp, Zq, xdef, ydef)
    return results


def _intensity_map_combos(species_value, transition_value, idef):
    """``(species, transition_idx)`` pairs that exist in the loaded SIMLINE grid.

    Transitions are encoded per species as ``'species||idx'`` (one dropdown per
    species), so an index is never applied to another species.  Order follows
    the species selection, then the transition selection.
    """
    idef = idef or SIMLINE_DEFAULT_IDEF
    species_list = _as_str_list(species_value)
    picked = {}
    for raw in _as_str_list(transition_value):
        sp, sep, idx = raw.rpartition('||')
        if sep and idx.lstrip('-').isdigit():
            picked.setdefault(sp, []).append(int(idx))
    combos = []
    for sp in species_list:
        n = len(_simline_transition_options(sp, idef))
        for tidx in dict.fromkeys(picked.get(sp, [])):
            if 0 <= tidx < n:
                combos.append((sp, tidx))
    return combos


def build_intensity_slice_grid(plane, slice_token, species, idef, transition_idx,
                               overlay=False, interp_config=None,
                               slider_values=None):
    """Build a 2-D SIMLINE intensity array for one parameter plane."""
    xk, yk, sk = _plane_plot_axes(plane)
    x_tokens = state._grid['axis_tokens'][xk]
    y_tokens = state._grid['axis_tokens'][yk]
    xdef, ydef = _param_def(xk), _param_def(yk)

    nx, ny = len(x_tokens), len(y_tokens)
    Z = np.full((ny, nx), np.nan)
    for ix, xt in enumerate(x_tokens):
        for iy, yt in enumerate(y_tokens):
            tokens = _token_list_from_sliders(slider_values)
            tokens[_PARAM_IDX[xk]] = xt
            tokens[_PARAM_IDX[yk]] = yt
            tokens[_PARAM_IDX[sk]] = slice_token
            Z[iy, ix] = get_smli_intensity(
                tokens, species, idef, transition_idx, overlay=overlay)

    x_phys = np.array([_physical_param_value(xdef['key'], t) for t in x_tokens], dtype=float)
    y_phys = np.array([_physical_param_value(ydef['key'], t) for t in y_tokens], dtype=float)

    x_phys, y_phys, Z = gi.align_grid_axes_ascending(
        x_phys, y_phys, Z,
        x_logscale=xdef['logscale'],
        y_logscale=ydef['logscale'],
    )

    if interp_config:
        return resample_slice_grid(x_phys, y_phys, Z, xdef, ydef, **interp_config)
    return x_phys, y_phys, Z, xdef, ydef


def _slice_token_from_index(plane, slice_idx):
    """Resolve the fixed-axis token for a slice plane slider index."""
    sk = plane['slice']
    slice_tokens = state._grid['axis_tokens'][sk]
    if not slice_tokens:
        return None
    try:
        return slice_tokens[int(slice_idx)]
    except (IndexError, TypeError, ValueError):
        return slice_tokens[0]


def _rgb_slice_title(plane, slice_token):
    sdef = _param_def(plane['slice'])
    slice_disp = _param_token_disp(sdef, slice_token)
    unit = f' {sdef["unit"]}' if sdef['unit'] else ''
    return (f'{plane["title"]}<br>'
            f'<sup style="font-size:11px">{sdef["name"]} = {slice_disp}{unit}</sup>')


def _default_rgb_grid_species(species_list):
    species_list = list(species_list or [])
    chosen = [s for s in RGB_DEFAULT_GRID_SPECIES if s in species_list]
    for s in species_list:
        if s not in chosen:
            chosen.append(s)
        if len(chosen) >= 3:
            break
    while len(chosen) < 3:
        chosen.append(None)
    return chosen[:3]


def _default_rgb_line_keys(idef):
    keys = gf.list_simline_line_keys(state._simline, idef or SIMLINE_DEFAULT_IDEF)
    chosen = []
    for base in RGB_DEFAULT_GRID_SPECIES:
        match = rgb_phase.exact_base_key(base, keys)
        if match:
            chosen.append(match)
    for k in keys:
        if k not in chosen:
            chosen.append(k)
        if len(chosen) >= 3:
            break
    while len(chosen) < 3:
        chosen.append(None)
    return chosen[:3]


def _resolve_simline_line(line_key, idef):
    """Return ``(species, transition_idx)`` for a spectroscopic line key."""
    if not line_key or not state._simline:
        return None
    lookup = gf.simline_line_lookup(state._simline, idef or SIMLINE_DEFAULT_IDEF)
    return lookup.get(line_key)


def _find_simline_base_line(base_name, idef, preferred_keys=None):
    """Find a SIMLINE line key whose bare species matches ``base_name``."""
    keys = list(preferred_keys or [])
    keys.extend(gf.list_simline_line_keys(state._simline, idef or SIMLINE_DEFAULT_IDEF))
    return rgb_phase.exact_base_key(base_name, keys)


def _parse_rgb_conv_factors(*values):
    """Three positive channel conversion factors (default 1)."""
    out = []
    for v in list(values)[:3]:
        try:
            f = float(v)
        except (TypeError, ValueError):
            f = 1.0
        if not np.isfinite(f) or f <= 0:
            f = 1.0
        out.append(f)
    while len(out) < 3:
        out.append(1.0)
    return out[:3]


def _channel_conv_factor(key, channel_keys, conv_factors):
    """Conversion factor for ``key`` if it is one of the RGB channels."""
    if not key or not channel_keys or not conv_factors:
        return 1.0
    try:
        return float(conv_factors[list(channel_keys).index(key)])
    except (ValueError, IndexError, TypeError):
        return 1.0


def _grid_rgb_transition_layers(plane, slice_token, flags, interp_config,
                                species_trio=None, conv_factors=None):
    """Optional H–H₂ / C–CO / CO–JCO ratio grids from HDF5 abundances."""
    flags = set(flags or [])
    species = list((state._grid or {}).get('species') or [])
    trio = list(species_trio or [])
    cfs = _parse_rgb_conv_factors(*(conv_factors or []))
    layers = []
    if 'hh2' in flags and 'H' in species and 'H2' in species:
        _, _, zh, _, _ = build_slice_grid(
            plane, slice_token, 'species:H', interp_config=interp_config)
        _, _, zh2, _, _ = build_slice_grid(
            plane, slice_token, 'species:H2', interp_config=interp_config)
        layers.append((rgb_phase.hh2_ratio(zh, zh2), '--', 'H-H2'))
    if 'cco' in flags:
        # Prefer RGB-channel C/CO (same data + conversion factors) like KoSens.
        c_sp = rgb_phase.exact_base_key('C', trio) or rgb_phase.exact_base_key('C', species)
        co_sp = rgb_phase.exact_base_key('CO', trio) or rgb_phase.exact_base_key('CO', species)
        if c_sp and co_sp:
            _, _, zc, _, _ = build_slice_grid(
                plane, slice_token, f'species:{c_sp}', interp_config=interp_config)
            _, _, zco, _, _ = build_slice_grid(
                plane, slice_token, f'species:{co_sp}', interp_config=interp_config)
            zc = zc * _channel_conv_factor(c_sp, trio, cfs)
            zco = zco * _channel_conv_factor(co_sp, trio, cfs)
            layers.append((rgb_phase.ratio_grid(zc, zco), '-', 'C-CO'))
    if 'cojco' in flags:
        co_sp = 'CO' if 'CO' in species else rgb_phase.exact_base_key('CO', species)
        jco_sp = 'JCO' if 'JCO' in species else rgb_phase.exact_base_key('JCO', species)
        if co_sp and jco_sp:
            _, _, zco, _, _ = build_slice_grid(
                plane, slice_token, f'species:{co_sp}', interp_config=interp_config)
            _, _, zjco, _, _ = build_slice_grid(
                plane, slice_token, f'species:{jco_sp}', interp_config=interp_config)
            layers.append((rgb_phase.ratio_grid(zco, zjco), '-.', 'CO-JCO'))
    return layers


def _intensity_rgb_transition_layers(plane, slice_token, flags, idef,
                                     channel_keys, interp_config, slider_values,
                                     conv_factors=None):
    """H–H₂ from HDF5; C–CO from SIMLINE intensities. No CO–JCO for lines."""
    flags = set(flags or [])
    channel_keys = list(channel_keys or [])
    cfs = _parse_rgb_conv_factors(*(conv_factors or []))
    layers = []
    if 'hh2' in flags and _grid_has_hdf5():
        species = list((state._grid or {}).get('species') or [])
        if 'H' in species and 'H2' in species:
            _, _, zh, _, _ = build_slice_grid(
                plane, slice_token, 'species:H', interp_config=interp_config)
            _, _, zh2, _, _ = build_slice_grid(
                plane, slice_token, 'species:H2', interp_config=interp_config)
            layers.append((rgb_phase.hh2_ratio(zh, zh2), '--', 'H-H2'))
    if 'cco' in flags and state._simline:
        c_key = _find_simline_base_line('C', idef, channel_keys)
        co_key = _find_simline_base_line('CO', idef, channel_keys)
        c_res = _resolve_simline_line(c_key, idef) if c_key else None
        co_res = _resolve_simline_line(co_key, idef) if co_key else None
        if c_res and co_res:
            _, _, zc, _, _ = build_intensity_slice_grid(
                plane, slice_token, c_res[0], idef, c_res[1],
                interp_config=interp_config, slider_values=slider_values)
            _, _, zco, _, _ = build_intensity_slice_grid(
                plane, slice_token, co_res[0], idef, co_res[1],
                interp_config=interp_config, slider_values=slider_values)
            zc = zc * _channel_conv_factor(c_key, channel_keys, cfs)
            zco = zco * _channel_conv_factor(co_key, channel_keys, cfs)
            layers.append((rgb_phase.ratio_grid(zc, zco), '-', 'C-CO'))
    return layers


def read_hdf5_spectrum(path):
    """Spectra stored under ``Integrated quantities/Spectrum`` (KOSMA-τ and Meudon).

    Column meaning and units come from the HDF5 metadata: wavelength / frequency
    columns are recognised by unit, every other column is a series.  Returns a
    list of ``dict(name, wavelength_um, frequency_ghz, series=[(label, unit, y)])``
    sorted by wavelength; ``[]`` when the file has no spectrum.
    """
    columns = {}
    try:
        with h5py.File(path, 'r') as hf:
            if METADATA_PATH not in hf:
                return []
            for row in hf[METADATA_PATH][:]:
                group = _dec(row[0]).strip()
                if not group.startswith(_SPECTRUM_GROUP):
                    continue
                dset = group.rstrip('/') + '/' + _dec(row[1]).strip()
                try:
                    col = int(float(_dec(row[2])))
                except (ValueError, TypeError):
                    continue
                columns.setdefault(dset, []).append(
                    (col, _dec(row[4]).strip(), _dec(row[6]).strip()))
            arrays = {d: np.asarray(hf[d][()], dtype=float)
                      for d in columns if d in hf and hf[d].ndim == 2}
    except OSError:
        return []

    spectra = []
    for dset, cols in columns.items():
        arr = arrays.get(dset)
        if arr is None:
            continue
        wl = nu = None
        series = []
        for col, label, unit in sorted(cols):
            if col >= arr.shape[1]:
                continue
            values = arr[:, col]
            if unit in _WAVELENGTH_TO_UM and wl is None:
                wl = values * _WAVELENGTH_TO_UM[unit]
            elif unit in _FREQUENCY_TO_GHZ and nu is None:
                nu = values * _FREQUENCY_TO_GHZ[unit]
            else:
                # KOSMA-τ writes 1e-70 for "no emission".
                y = np.where(np.abs(values) > 1e-60, values, np.nan)
                if np.any(np.isfinite(y)):
                    series.append((label, unit, y))
        if wl is None and nu is None or not series:
            continue
        with np.errstate(divide='ignore', invalid='ignore'):
            wl = wl if wl is not None else _C_UM_GHZ / nu
            nu = nu if nu is not None else _C_UM_GHZ / wl
        order = np.argsort(wl)
        spectra.append(dict(
            name=dset[len(_SPECTRUM_GROUP):].strip('/'),
            wavelength_um=wl[order], frequency_ghz=nu[order],
            series=[(label, unit, y[order]) for label, unit, y in series],
        ))
    return spectra


def _load_cv_cube(path, hdu):
    path = os.path.abspath(os.path.expanduser(str(path or '').strip()))
    if not path or not os.path.isfile(path):
        return None, 'Enter a CLASS MATRIX or spectral-cube FITS path (file or directory)'
    try:
        hdu_i = int(hdu) if hdu is not None else None
    except (TypeError, ValueError):
        hdu_i = None
    try:
        return cv.load_spectral_cube(path, hdu_index=hdu_i), None
    except Exception as exc:
        try:
            alt = cv.default_hdu_index(path)
            if hdu_i is None or alt != hdu_i:
                return cv.load_spectral_cube(path, hdu_index=alt), None
        except Exception:
            pass
        return None, str(exc)


def _overlay_variants_for_sliders(values):
    """All overlay models matching the current density / mass / FUV / metallicity."""
    if not state._overlay or not state._grid:
        return []
    tokens = _tokens_from_values(values)
    if tokens is None:
        return []
    prefix = tuple(tokens[:4])
    out = []
    for tok in state._overlay['files']:
        if tuple(tok[:4]) == prefix:
            out.append(list(tok))
    return sorted(out)


def _load_model_pair(values):
    """Return (model, overlay) for the selected grid point, or (None, None)."""
    if not state._grid:
        return None, None
    filepath = current_file(values)
    if filepath is None:
        return None, None
    model = get_model(filepath)
    ov_path = overlay_file(values)
    overlay = get_model(ov_path) if ov_path else None
    return model, overlay
