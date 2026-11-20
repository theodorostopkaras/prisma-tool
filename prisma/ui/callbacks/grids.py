"""Callbacks of the Grids tab."""
import os
import re
import time

import numpy as np
import dash
from dash import ALL, dcc, html, Input, MATCH, Output, State
from dash.exceptions import PreventUpdate

from prisma.core import grid_fit as gf
from prisma.core import rgb_phase
from prisma.core import map_fit_extras as mfe
from prisma.core import transition_fronts as tf
from prisma import state
from prisma.constants import (
    CHEM_DEFAULT_SPECIES, CONTOUR_DIAGNOSTICS, DEFAULT_CUSTOM, N_PARAMS, PARAM_DEFS,
    RGB_EXTRA_DEFAULT_SPECIES, SLICE_PLANES
)
from prisma.core.axes import _parse_grid_colorscale, _parse_plot_theme, _theme_colors
from prisma.core.grid_access import (
    _grid_has_hdf5, _plane_by_slot, _plane_title_plain, _varying_param_keys, active_slice_planes,
    tot_col_dens_hdf5_key
)
from prisma.core.labels import _param_token_disp, _physical_param_value, build_marks
from prisma.core.slice_grids import (
    _as_str_list, _default_rgb_grid_species, _interp_config, _interp_for, _middle_token,
    _param_def, _parse_rgb_conv_factors, _parse_shift_rtol, _parse_shift_scan_direction,
    _quantity_label, _slice_token_from_index, build_overlay_slice_grid, build_slice_grid,
    build_slice_grids_for_quantities
)
from prisma.core.abundance_pdf import _grid_trend_data
from prisma.core.grid_scan import (
    _scan_status_note, bootstrap_grid_from_chem, clear_chem, clear_chem_only_grid, scan_chem
)
from prisma.ui.styles import (
    _GRAPH_CFG, _GRID_FITS_AUTO, _SLICE_GRAPH_STYLE_COMPACT, _SLICE_GRAPH_STYLE_FULL,
    _SLICE_PANELS_COL_STYLE, _SLICE_PANELS_ROW_STYLE
)
from prisma.ui.figures.base import _g3d_axes, _g3d_axis, placeholder_fig
from prisma.ui.figures.grid_trends import fig_grid_trend
from prisma.ui.figures.abundance import fig_abundance_pdf
from prisma.ui.figures.slices import fig_contour_plane, make_contour_plots, make_grid_rgb_plots
from prisma.ui.figures.fronts3d import _g3d_front_depths, _g3d_regime_cube
from prisma.ui.app_instance import app
from prisma.ui.components import _option_text
from prisma.ui.callbacks.common import (
    _active_slice_plane_ids, _contour_cdens_options, _contour_quantity_options,
    _divided_slice_grid, _empty_grid_sync, _extra_panel_slice_idx, _extra_slice_caption,
    _extra_slice_graph_row, _grid_sync_from_axis_tokens, _grid_sync_outputs, _has_ice_grid,
    _match_output_id, _N_GRID_SYNC, _ratio_pair_parts, _ratio_pair_value, _rgb_slice_slider_inputs,
    _saved_extra_slices, _slice_axis_ui, _slice_index_for_plane, _slice_panel_row_style,
    _slice_seed_by_plane, _slider_value_inputs, _update_slice_label_bundle
)


_slice_slider_inputs = [Input(f'slice-slider-{p["id"]}', 'value') for p in SLICE_PLANES]
_slice_label_outputs = [Output(f'slice-label-{p["id"]}', 'children') for p in SLICE_PLANES]
_contour_outputs = [Output(f'plot-contour-{p["id"]}', 'figure') for p in SLICE_PLANES]


_rgb_outputs = [Output(f'plot-rgb-{p["id"]}', 'figure') for p in SLICE_PLANES]
_rgb_panel_style_outputs = [Output(f'rgb-panel-{p["id"]}', 'style') for p in SLICE_PLANES]
_rgb_graph_style_outputs = [Output(f'plot-rgb-{p["id"]}', 'style') for p in SLICE_PLANES]


def _combined_contour_quantities(abund, cdens):
    """Abundance/diagnostic selection, then column densities (both may be empty)."""
    return _as_str_list(abund) + _as_str_list(cdens)


def _species_from_contour_quantities(quantities):
    return [q.split(':', 1)[1] for q in _as_str_list(quantities)
            if str(q).startswith('species:')]


def _grid_ratio_dropdown(quantities, current=None):
    species = _species_from_contour_quantities(quantities)
    hint = ''
    if len(species) < 2:
        hint = ('Select at least two species in the quantity list to build '
                'abundance ratios.')
        return [], [], hint
    pairs = mfe.abundance_ratio_pairs(species)
    opts = [{'label': f'X({n})/X({d})', 'value': _ratio_pair_value(n, d)}
            for n, d in pairs]
    valid = {o['value'] for o in opts}
    kept = [v for v in _as_str_list(current) if v in valid]
    default = kept or ([opts[0]['value']] if opts else [])
    return opts, default, hint


def _plain_quantity_caption(quantity):
    if str(quantity).startswith('species:'):
        return f'X({quantity.split(":", 1)[1]})'
    if str(quantity).startswith('cdens:'):
        return f'N({quantity.split(":", 1)[1]})'
    for key, label in CONTOUR_DIAGNOSTICS:
        if key == quantity:
            return (label.replace('<sub>', '').replace('</sub>', '')
                    .replace('<sup>', '').replace('</sup>', ''))
    return str(quantity)


def _grid_ratio_caption(pair_value):
    num, den = _ratio_pair_parts(pair_value)
    return f'X({num}) / X({den})'


def _grid_contour_extra_figures(idents, zscale, shift_dir, shift_rtol,
                                interp_ny, interp_nx, interp_x_lim, interp_y_lim,
                                interp_method, interp_clip, plot_theme, grid_colorscale,
                                slice_indices):
    """Figures for dynamically created extra grid-slice graphs.

    Species that share a plane and slice index are filled in one grid walk.
    """
    theme = _parse_plot_theme(plot_theme)
    if not idents:
        return []
    if not state._grid:
        return [placeholder_fig('Load a grid directory', theme=theme)] * len(idents)
    colorscale = _parse_grid_colorscale(grid_colorscale)
    icfg = _interp_config(interp_ny, interp_nx, interp_x_lim, interp_y_lim,
                          interp_method, interp_clip)
    per_ident = len(slice_indices) == len(idents)
    groups = {}
    for i, ident in enumerate(idents):
        sl_idx = slice_indices[i] if per_ident else _slice_index_for_plane(
            ident['plane'], slice_indices)
        groups.setdefault((ident['plane'], sl_idx), []).append((i, ident))

    figs = [None] * len(idents)
    for (plane_id, sl_idx), items in groups.items():
        plane = _plane_by_slot(plane_id)
        if not plane.get('active'):
            pfig = placeholder_fig(theme=theme)
            for i, _ident in items:
                figs[i] = pfig
            continue
        slice_token = _slice_token_from_index(plane, sl_idx)
        qtys = [ident['qty'] for _, ident in items]
        grids = build_slice_grids_for_quantities(
            plane, slice_token, qtys, interp_config=icfg)
        ov_grids = {}
        if state._overlay:
            ov_grids = build_slice_grids_for_quantities(
                plane, slice_token, qtys, interp_config=icfg, overlay=True)
        for i, ident in items:
            grid = grids.get(ident['qty'])
            figs[i] = fig_contour_plane(
                plane, sl_idx, ident['qty'], zscale or 'log',
                shift_rtol=_parse_shift_rtol(shift_rtol),
                shift_scan_direction=_parse_shift_scan_direction(shift_dir),
                interp_config=icfg, colorscale=colorscale, theme=theme,
                slice_grid=grid, overlay_grid=ov_grids.get(ident['qty']),
                show_lines=False,
            )
    return figs


def _grid_ratio_figures(idents, zscale, shift_dir, shift_rtol,
                        interp_ny, interp_nx, interp_x_lim, interp_y_lim,
                        interp_method, interp_clip, plot_theme, grid_colorscale,
                        slice_indices):
    """KoSens abundance-ratio contour figures for extra ratio rows."""
    theme = _parse_plot_theme(plot_theme)
    if not idents:
        return []
    if not state._grid:
        return [placeholder_fig('Load a grid directory', theme=theme)] * len(idents)
    colorscale = _parse_grid_colorscale(grid_colorscale)
    icfg = _interp_config(interp_ny, interp_nx, interp_x_lim, interp_y_lim,
                          interp_method, interp_clip)
    per_ident = len(slice_indices) == len(idents)
    groups = {}
    for i, ident in enumerate(idents):
        sl_idx = slice_indices[i] if per_ident else _slice_index_for_plane(
            ident['plane'], slice_indices)
        groups.setdefault((ident['plane'], sl_idx), []).append((i, ident))

    figs = [None] * len(idents)
    for (plane_id, sl_idx), items in groups.items():
        plane = _plane_by_slot(plane_id)
        if not plane.get('active'):
            pfig = placeholder_fig(theme=theme)
            for i, _ident in items:
                figs[i] = pfig
            continue
        species = []
        for _i, ident in items:
            num, den = _ratio_pair_parts(ident['pair'])
            species.extend([num, den])
        qtys = [f'species:{s}' for s in dict.fromkeys(species) if s]
        slice_token = _slice_token_from_index(plane, sl_idx)
        grids = build_slice_grids_for_quantities(
            plane, slice_token, qtys, interp_config=icfg)
        ov_grids = {}
        if state._overlay:
            ov_grids = build_slice_grids_for_quantities(
                plane, slice_token, qtys, interp_config=icfg, overlay=True)
        for i, ident in items:
            num, den = _ratio_pair_parts(ident['pair'])
            label = f'X({num})/X({den})'
            grid = _divided_slice_grid(grids.get(f'species:{num}'),
                                       grids.get(f'species:{den}'))
            ov = _divided_slice_grid(ov_grids.get(f'species:{num}'),
                                     ov_grids.get(f'species:{den}')) if ov_grids else None
            figs[i] = fig_contour_plane(
                plane, sl_idx, label, zscale or 'log',
                shift_rtol=_parse_shift_rtol(shift_rtol),
                shift_scan_direction=_parse_shift_scan_direction(shift_dir),
                interp_config=icfg, colorscale=colorscale, theme=theme,
                slice_grid=grid, overlay_grid=ov, show_lines=False,
            )
    return figs


_slice_fixed_label_outputs = [Output(f'slice-fixed-label-{p["id"]}', 'children')
                              for p in SLICE_PLANES]
_slice_value_style_outputs = [Output(f'slice-label-{p["id"]}', 'style')
                              for p in SLICE_PLANES]


@app.callback(
    _slice_label_outputs + _slice_fixed_label_outputs + _slice_value_style_outputs,
    _slice_slider_inputs
    + [Input('grid-loaded', 'data'), Input('simline-state', 'data')],
)
def update_slice_labels(*args_in):
    return _update_slice_label_bundle(list(args_in[:len(SLICE_PLANES)]))


_slice_panel_style_outputs = [Output(f'slice-panel-{p["id"]}', 'style') for p in SLICE_PLANES]
_contour_graph_style_outputs = [Output(f'plot-contour-{p["id"]}', 'style') for p in SLICE_PLANES]


@app.callback(
    [Output('slice-panels-wrap', 'style'),
     *_slice_panel_style_outputs,
     *_contour_graph_style_outputs],
    Input('overlay-state', 'data'),
    Input('grid-loaded', 'data'),
    Input('simline-state', 'data'),
)
def update_slice_panels_layout(_overlay_state, _loaded, _simline_state):
    """Side-by-side equal-size panels without overlay; hide unused slice slots."""
    if state._overlay:
        wrap = _SLICE_PANELS_COL_STYLE
        full = True
    else:
        wrap = _SLICE_PANELS_ROW_STYLE
        full = False
    panel_styles = [
        _slice_panel_row_style(p.get('active'), full_width=full)
        for p in active_slice_planes()
    ]
    graph_styles = [
        _SLICE_GRAPH_STYLE_FULL if full and p.get('active') else
        (_SLICE_GRAPH_STYLE_COMPACT if p.get('active') else {'display': 'none'})
        for p in active_slice_planes()
    ]
    return (wrap, *panel_styles, *graph_styles)


@app.callback(
    [Output('rgb-panels-wrap', 'style'),
     *_rgb_panel_style_outputs,
     *_rgb_graph_style_outputs],
    Input('grid-loaded', 'data'),
    Input('simline-state', 'data'),
)
def update_rgb_panels_layout(_loaded, _simline_state):
    panel_styles = [
        _slice_panel_row_style(p.get('active'), full_width=False)
        for p in active_slice_planes()
    ]
    graph_styles = [
        _SLICE_GRAPH_STYLE_COMPACT if p.get('active') else {'display': 'none'}
        for p in active_slice_planes()
    ]
    return (_SLICE_PANELS_ROW_STYLE, *panel_styles, *graph_styles)


@app.callback(
    [Output(f'grid-rgb-sp{i}', 'options') for i in range(3)]
    + [Output(f'grid-rgb-sp{i}', 'value') for i in range(3)]
    + [Output('grid-rgb-extra', 'options'), Output('grid-rgb-extra', 'value')],
    Input('grid-loaded', 'data'),
    Input('simline-state', 'data'),
)
def update_grid_rgb_species(_loaded, _simline_state):
    if not state._grid or not _grid_has_hdf5():
        return ([],) * 3 + (None,) * 3 + ([], [])
    species = list(state._grid.get('species') or [])
    opts = [{'label': s, 'value': s} for s in species]
    defaults = _default_rgb_grid_species(species)
    extra = [k for k in (sp if sp in species else rgb_phase.exact_base_key(sp, species)
                         for sp in RGB_EXTRA_DEFAULT_SPECIES) if k]
    return (*[opts] * 3, *defaults, opts, extra)


@app.callback(
    _contour_outputs,
    [Input('contour-quantity', 'value'),
     Input('contour-cdens', 'value'),
     Input('contour-zscale', 'value'),
     Input('overlay-state', 'data'),
     Input('shift-scan-direction', 'value'),
     Input('shift-match-rtol', 'value'),
     Input('interp-ny', 'value'),
     Input('interp-nx', 'value'),
     Input('interp-x-lim', 'value'),
     Input('interp-y-lim', 'value'),
     Input('interp-method', 'value'),
     Input('interp-clip', 'value'),
     Input('plot-theme', 'value'),
     Input('grid-colorscale', 'value')]
    + _slice_slider_inputs,
    prevent_initial_call=True,
)
def update_contour_plots(abund, cdens, zscale, _overlay_state, shift_dir, shift_rtol,
                         interp_ny, interp_nx, interp_x_lim, interp_y_lim,
                         interp_method, interp_clip, plot_theme, grid_colorscale,
                         *slice_indices):
    theme = _parse_plot_theme(plot_theme)
    colorscale = _parse_grid_colorscale(grid_colorscale)
    quantity = _combined_contour_quantities(abund, cdens)
    if not state._grid or not quantity:
        p = placeholder_fig('Load a grid and pick a quantity', theme=theme)
        return (p,) * len(SLICE_PLANES)
    icfg = _interp_config(interp_ny, interp_nx, interp_x_lim, interp_y_lim,
                          interp_method, interp_clip)
    return make_contour_plots(
        quantity, zscale or 'log', list(slice_indices),
        shift_rtol=_parse_shift_rtol(shift_rtol),
        shift_scan_direction=_parse_shift_scan_direction(shift_dir),
        interp_config=icfg,
        colorscale=colorscale, theme=theme,
    )


@app.callback(
    Output('contour-quantity', 'value', allow_duplicate=True),
    Input('btn-contour-all-species', 'n_clicks'),
    State('contour-quantity', 'options'),
    State('contour-quantity', 'value'),
    prevent_initial_call=True,
)
def add_all_contour_species(_n, options, current):
    species_vals = [o['value'] for o in (options or [])
                    if str(o.get('value', '')).startswith('species:')]
    if not species_vals:
        raise PreventUpdate
    kept = [v for v in _as_str_list(current) if not str(v).startswith('species:')]
    return kept + species_vals


@app.callback(
    Output('contour-cdens', 'value', allow_duplicate=True),
    Input('btn-contour-all-cdens', 'n_clicks'),
    State('contour-cdens', 'options'),
    prevent_initial_call=True,
)
def add_all_contour_cdens(_n, options):
    vals = [o['value'] for o in (options or [])]
    if not vals:
        raise PreventUpdate
    return vals


@app.callback(
    Output('grid-contour-extra-rows', 'children'),
    Input('contour-quantity', 'value'),
    Input('contour-cdens', 'value'),
    Input('overlay-state', 'data'),
    Input('grid-loaded', 'data'),
    Input('simline-state', 'data'),
    State('contour-zscale', 'value'),
    State('shift-scan-direction', 'value'),
    State('shift-match-rtol', 'value'),
    State('interp-ny', 'value'),
    State('interp-nx', 'value'),
    State('interp-x-lim', 'value'),
    State('interp-y-lim', 'value'),
    State('interp-method', 'value'),
    State('interp-clip', 'value'),
    State('plot-theme', 'value'),
    State('grid-colorscale', 'value'),
    *[State(f'slice-slider-{p["id"]}', 'value') for p in SLICE_PLANES],
    State({'role': 'grid-extra-slider', 'qty': ALL, 'plane': ALL}, 'id'),
    State({'role': 'grid-extra-slider', 'qty': ALL, 'plane': ALL}, 'value'),
)
def build_grid_contour_extra_rows(abund, cdens, _overlay_state, _loaded, _simline_state,
                                  zscale, shift_dir, shift_rtol,
                                  interp_ny, interp_nx, interp_x_lim, interp_y_lim,
                                  interp_method, interp_clip, plot_theme, grid_colorscale,
                                  *rest):
    n_planes = len(SLICE_PLANES)
    slice_indices = list(rest[:n_planes])
    saved = _saved_extra_slices(rest[n_planes], rest[n_planes + 1] if len(rest) > n_planes + 1 else [])
    extras = _combined_contour_quantities(abund, cdens)[1:]
    if not extras:
        return []
    full_width = bool(state._overlay)
    plane_ids = _active_slice_plane_ids()
    seed = _slice_seed_by_plane(slice_indices)
    rows = []
    for qty in extras:
        idents = [
            {'role': 'grid-contour-extra', 'qty': qty, 'plane': pid}
            for pid in plane_ids
        ]
        sl_idxs = [_extra_panel_slice_idx(ident, seed, saved) for ident in idents]
        figs = _grid_contour_extra_figures(
            idents, zscale, shift_dir, shift_rtol,
            interp_ny, interp_nx, interp_x_lim, interp_y_lim,
            interp_method, interp_clip, plot_theme, grid_colorscale,
            sl_idxs,
        )
        rows.append(html.Div([
            _extra_slice_caption(_plain_quantity_caption(qty)),
            _extra_slice_graph_row(
                idents, full_width=full_width, figures=figs, slice_indices=sl_idxs,
            ),
        ]))
    return rows


def _fits_slug(text):
    return re.sub(r'[^A-Za-z0-9+.-]+', '_', str(text)).strip('_') or 'slice'


def _slice_fits_auto(qty, plane, slice_token, interp_config, grid):
    """Per-slice values for the ``auto`` cards of ``gf.KOSENS_HEADER_CARDS``."""
    x, y, Z, xdef, ydef = grid
    sdef = _param_def(plane['slice'])
    label = re.sub(r'<[^>]+>', '', _quantity_label(qty))
    unit = re.search(r'\(([^()]*)\)\s*$', label)
    method = interp_config.get('interpolation_method')
    method = method if isinstance(method, str) else 'interpolated'
    space = 'log' if _interp_for(qty, interp_config).get('log_values') else 'linear'
    if str(qty).startswith('species:'):
        modeltyp = 'abundance'
    elif str(qty).startswith('cdens:'):
        modeltyp = 'column density'
    else:
        modeltyp = str(qty)
    mass = None
    if 'mass' not in (xdef['key'], ydef['key']) and state._grid['axis_tokens'].get('mass'):
        m_tok = slice_token if sdef['key'] == 'mass' else _middle_token('mass')
        mass = float(_physical_param_value('mass', m_tok))
    finite = np.asarray(Z, dtype=float)[np.isfinite(Z)]
    auto = {
        'DATE': time.strftime('%Y-%m-%dT%H:%M:%S', time.gmtime()),
        'DATAMIN': float(finite.min()),
        'DATAMAX': float(finite.max()),
        'TITLE': _plain_quantity_caption(qty),
        'BUNIT': unit.group(1) if unit else None,
        'MASS': mass,
        'ORIGIN': 'PRISMA',
        'MODELTYP': modeltyp,
        'QUANTITY': qty,
        'QLABEL': _plain_quantity_caption(qty),
        'PLANE': _plane_title_plain(xdef['key'], ydef['key']),  # plotted x vs y
        'SLICEPAR': sdef['name'],
        'SLICEVAL': float(_physical_param_value(sdef['key'], slice_token)),
        'SLICEUNT': sdef['unit'],
        'INTERP': f'{method} in {space} space',
        'GRIDDIR': state._grid.get('directory', ''),
    }
    auto.update(gf.slice_axis_cards(
        x, y, x_name=xdef['name'], y_name=ydef['name'], x_unit=xdef['unit'],
        y_unit=ydef['unit'], x_log=xdef['logscale'], y_log=ydef['logscale']))
    return auto


def grid_fits_header_rows(previous=None):
    """Rows of the Export FITS header-card table for the loaded grid.

    ``default`` = grid-config value (cfg cards shared by every model) or the
    marker for per-slice cards; a value the user already typed is kept by key.
    """
    summary = state._model_config_summary or {}
    flat = next(iter((summary.get('flats') or {}).values()), None)
    varying = [v.get('path') for v in summary.get('varying') or ()]
    cfg = gf.config_header_defaults(flat, varying)
    typed = {r.get('key'): r.get('value', '') for r in previous or () if r.get('key')}
    rows = []
    for key, source, comment in gf.KOSENS_HEADER_CARDS:
        auto = source == 'auto'
        default = _GRID_FITS_AUTO if auto else cfg.get(key, '')
        rows.append(dict(key=key, value=typed.get(key, ''), default=default,
                         comment=comment, auto=auto))
    known = {k for k, _s, _c in gf.KOSENS_HEADER_CARDS}
    rows += [r for r in previous or () if r.get('key') not in known]  # user-added cards
    return rows


def export_grid_slices_fits(out_dir, quantities, slice_indices, extra_slices, interp_config,
                            header_rows=None):
    """Write every slice map shown on Grids → Maps to one FITS file each in ``out_dir``.

    The first quantity is the three main panels (their slice sliders); every other
    quantity is an extra row (its own sliders, ``extra_slices`` = saved
    ``{_extra_slice_key: index}``).  The arrays are the ones the panels plot:
    ``build_slice_grid`` for the main panels and ``build_slice_grids_for_quantities``
    for extra rows, resampled with ``interp_config``, in linear physical units
    (the log colour scale is display only).  With an overlay grid loaded its slice
    goes into the ``OVERLAY`` extension.  The header follows the KoSens card set:
    ``header_rows`` (the Export FITS table, default ``grid_fits_header_rows()``)
    resolved per file by ``gf.resolve_header_cards``.  Returns the written paths.
    """
    os.makedirs(out_dir, exist_ok=True)
    rows = header_rows if header_rows is not None else grid_fits_header_rows()
    seed = _slice_seed_by_plane(slice_indices)
    written = []
    for q_i, qty in enumerate(quantities):
        for plane in active_slice_planes():
            if not plane.get('active'):
                continue
            if q_i == 0:
                token = _slice_token_from_index(plane, seed.get(plane['id'], 0))
                grid = build_slice_grid(plane, token, qty, interp_config=interp_config)
                ov = (build_overlay_slice_grid(plane, token, qty, interp_config=interp_config)
                      if state._overlay else None)
            else:
                ident = {'qty': qty, 'plane': plane['id']}
                token = _slice_token_from_index(
                    plane, _extra_panel_slice_idx(ident, seed, extra_slices))
                grid = build_slice_grids_for_quantities(
                    plane, token, [qty], interp_config=interp_config)[qty]
                ov = (build_slice_grids_for_quantities(
                    plane, token, [qty], interp_config=interp_config, overlay=True)[qty]
                      if state._overlay else None)
            if grid is None or not np.any(np.isfinite(grid[2])):
                continue  # the panel shows "No model points" too
            x, y, Z, xdef, ydef = grid
            sdef = _param_def(plane['slice'])
            name = (f'{_fits_slug(_plain_quantity_caption(qty))}_{xdef["key"]}-{ydef["key"]}'
                    f'_{sdef["key"]}{_fits_slug(_param_token_disp(sdef, token))}.fits')
            cards = gf.resolve_header_cards(
                rows, _slice_fits_auto(qty, plane, token, interp_config, grid))
            written.append(gf.write_slice_fits(
                os.path.join(out_dir, name), Z, x, y, cards,
                overlay=None if ov is None else ov[2]))
    return written


@app.callback(
    Output('grid-fits-status', 'children'),
    Input('btn-grid-export-fits', 'n_clicks'),
    State('grid-fits-dir', 'value'),
    State('contour-quantity', 'value'),
    State('contour-cdens', 'value'),
    State('interp-ny', 'value'),
    State('interp-nx', 'value'),
    State('interp-x-lim', 'value'),
    State('interp-y-lim', 'value'),
    State('interp-method', 'value'),
    State('interp-clip', 'value'),
    *[State(f'slice-slider-{p["id"]}', 'value') for p in SLICE_PLANES],
    State({'role': 'grid-extra-slider', 'qty': ALL, 'plane': ALL}, 'id'),
    State({'role': 'grid-extra-slider', 'qty': ALL, 'plane': ALL}, 'value'),
    State('grid-fits-header', 'data'),
    prevent_initial_call=True,
)
def export_grid_fits(_n, out_dir, abund, cdens, interp_ny, interp_nx, interp_x_lim,
                     interp_y_lim, interp_method, interp_clip, *rest):
    """Grids → Maps: write the displayed slice maps to FITS files."""
    if not state._grid:
        return 'Load a grid first.'
    quantities = _combined_contour_quantities(abund, cdens)
    if not quantities:
        return 'Pick a quantity first.'
    out_dir = os.path.abspath(os.path.expanduser(
        (out_dir or '').strip() or os.path.join(os.getcwd(), 'grid_slices_fits')))
    n = len(SLICE_PLANES)
    icfg = _interp_config(interp_ny, interp_nx, interp_x_lim, interp_y_lim,
                          interp_method, interp_clip)
    rows = rest[n + 2] or grid_fits_header_rows()
    try:
        paths = export_grid_slices_fits(
            out_dir, quantities, list(rest[:n]), _saved_extra_slices(rest[n], rest[n + 1]),
            icfg, header_rows=rows)
    except OSError as exc:
        return f'Could not write FITS files: {exc}'
    except (ValueError, KeyError) as exc:  # astropy: illegal keyword or value
        return f'FITS header card problem: {exc}'
    if not paths:
        return 'No displayed slice has model values; nothing written.'
    return f'Wrote {len(paths)} FITS file(s) to {out_dir}'


@app.callback(
    Output('grid-fits-header', 'data'),
    Input('grid-loaded', 'data'),
    Input('btn-grid-fits-add-card', 'n_clicks'),
    State('grid-fits-header', 'data'),
)
def fill_grid_fits_header(_loaded, _n_add, rows):
    """Header-card defaults for the loaded grid (typed values kept); Add card appends."""
    if dash.callback_context.triggered_id == 'btn-grid-fits-add-card':
        return list(rows or []) + [dict(key='', value='', default='', comment='',
                                        auto=False)]
    return grid_fits_header_rows(rows)


@app.callback(
    Output('grid-ice-hint', 'children'),
    *[Output(f'ice-slice-block-{p["id"]}', 'style') for p in SLICE_PLANES],
    Input('grid-loaded', 'data'),
)
def ice_tab_visibility(_loaded):
    """Show one Ices block per active slice plane (grids with J species only)."""
    if not (state._grid and state._grid.get('has_hdf5')):
        hint = 'Load a grid directory.'
    elif not _has_ice_grid():
        hint = 'This grid has no ice (J-prefixed) species.'
    else:
        hint = ''
    styles = [{'marginBottom': '16px'} if not hint and _plane_by_slot(p['id']).get('active')
              else {'display': 'none'} for p in SLICE_PLANES]
    return [hint, *styles]


@app.callback(
    Output({'role': 'grid-contour-extra', 'qty': MATCH, 'plane': MATCH}, 'figure'),
    Output({'role': 'grid-extra-label', 'qty': MATCH, 'plane': MATCH}, 'children'),
    Output({'role': 'grid-extra-label', 'qty': MATCH, 'plane': MATCH}, 'style'),
    Output({'role': 'grid-extra-fixed', 'qty': MATCH, 'plane': MATCH}, 'children'),
    Input({'role': 'grid-extra-slider', 'qty': MATCH, 'plane': MATCH}, 'value'),
    Input('contour-zscale', 'value'),
    Input('overlay-state', 'data'),
    Input('shift-scan-direction', 'value'),
    Input('shift-match-rtol', 'value'),
    Input('interp-ny', 'value'),
    Input('interp-nx', 'value'),
    Input('interp-x-lim', 'value'),
    Input('interp-y-lim', 'value'),
    Input('interp-method', 'value'),
    Input('interp-clip', 'value'),
    Input('plot-theme', 'value'),
    Input('grid-colorscale', 'value'),
    prevent_initial_call=True,
)
def update_one_grid_contour_extra(slice_idx, zscale, _overlay_state, shift_dir,
                                  shift_rtol, interp_ny, interp_nx, interp_x_lim,
                                  interp_y_lim, interp_method, interp_clip, plot_theme,
                                  grid_colorscale):
    ident = _match_output_id()
    figs = _grid_contour_extra_figures(
        [ident], zscale, shift_dir, shift_rtol,
        interp_ny, interp_nx, interp_x_lim, interp_y_lim,
        interp_method, interp_clip, plot_theme, grid_colorscale,
        [slice_idx],
    )
    plane = _plane_by_slot(ident['plane'])
    fixed, val, style = _slice_axis_ui(plane, slice_idx)
    return figs[0], val, style, fixed


@app.callback(
    Output('grid-ratio-selector', 'options'),
    Output('grid-ratio-selector', 'value'),
    Output('grid-ratio-hint', 'children'),
    Input('contour-quantity', 'value'),
    State('grid-ratio-selector', 'value'),
)
def update_grid_ratio_selector(quantities, current):
    return _grid_ratio_dropdown(quantities, current)


@app.callback(
    Output('grid-ratio-selector', 'value', allow_duplicate=True),
    Input('btn-grid-all-ratios', 'n_clicks'),
    State('grid-ratio-selector', 'options'),
    prevent_initial_call=True,
)
def add_all_grid_ratios(_n, options):
    vals = [o['value'] for o in (options or [])]
    if not vals:
        raise PreventUpdate
    return vals


@app.callback(
    Output('grid-ratio-rows', 'children'),
    Input('grid-ratio-selector', 'value'),
    Input('overlay-state', 'data'),
    Input('grid-loaded', 'data'),
    Input('simline-state', 'data'),
    State('contour-zscale', 'value'),
    State('shift-scan-direction', 'value'),
    State('shift-match-rtol', 'value'),
    State('interp-ny', 'value'),
    State('interp-nx', 'value'),
    State('interp-x-lim', 'value'),
    State('interp-y-lim', 'value'),
    State('interp-method', 'value'),
    State('interp-clip', 'value'),
    State('plot-theme', 'value'),
    State('grid-colorscale', 'value'),
    *[State(f'slice-slider-{p["id"]}', 'value') for p in SLICE_PLANES],
    State({'role': 'grid-ratio-slider', 'pair': ALL, 'plane': ALL}, 'id'),
    State({'role': 'grid-ratio-slider', 'pair': ALL, 'plane': ALL}, 'value'),
)
def build_grid_ratio_rows(pairs, _overlay_state, _loaded, _simline_state,
                          zscale, shift_dir, shift_rtol,
                          interp_ny, interp_nx, interp_x_lim, interp_y_lim,
                          interp_method, interp_clip, plot_theme, grid_colorscale,
                          *rest):
    selected = _as_str_list(pairs)
    if not selected:
        return []
    n_planes = len(SLICE_PLANES)
    slice_indices = list(rest[:n_planes])
    saved = _saved_extra_slices(rest[n_planes], rest[n_planes + 1] if len(rest) > n_planes + 1 else [])
    full_width = bool(state._overlay)
    plane_ids = _active_slice_plane_ids()
    seed = _slice_seed_by_plane(slice_indices)
    rows = []
    for pair in selected:
        idents = [
            {'role': 'grid-ratio', 'pair': pair, 'plane': pid}
            for pid in plane_ids
        ]
        sl_idxs = [_extra_panel_slice_idx(ident, seed, saved) for ident in idents]
        figs = _grid_ratio_figures(
            idents, zscale, shift_dir, shift_rtol,
            interp_ny, interp_nx, interp_x_lim, interp_y_lim,
            interp_method, interp_clip, plot_theme, grid_colorscale,
            sl_idxs,
        )
        rows.append(html.Div([
            _extra_slice_caption(_grid_ratio_caption(pair)),
            _extra_slice_graph_row(
                idents, full_width=full_width, figures=figs, slice_indices=sl_idxs,
                slider_role='grid-ratio-slider',
                label_role='grid-ratio-label',
                fixed_role='grid-ratio-fixed',
            ),
        ]))
    return rows


@app.callback(
    Output({'role': 'grid-ratio', 'pair': MATCH, 'plane': MATCH}, 'figure'),
    Output({'role': 'grid-ratio-label', 'pair': MATCH, 'plane': MATCH}, 'children'),
    Output({'role': 'grid-ratio-label', 'pair': MATCH, 'plane': MATCH}, 'style'),
    Output({'role': 'grid-ratio-fixed', 'pair': MATCH, 'plane': MATCH}, 'children'),
    Input({'role': 'grid-ratio-slider', 'pair': MATCH, 'plane': MATCH}, 'value'),
    Input('contour-zscale', 'value'),
    Input('overlay-state', 'data'),
    Input('shift-scan-direction', 'value'),
    Input('shift-match-rtol', 'value'),
    Input('interp-ny', 'value'),
    Input('interp-nx', 'value'),
    Input('interp-x-lim', 'value'),
    Input('interp-y-lim', 'value'),
    Input('interp-method', 'value'),
    Input('interp-clip', 'value'),
    Input('plot-theme', 'value'),
    Input('grid-colorscale', 'value'),
    prevent_initial_call=True,
)
def update_one_grid_ratio(slice_idx, zscale, _overlay_state, shift_dir,
                          shift_rtol, interp_ny, interp_nx, interp_x_lim,
                          interp_y_lim, interp_method, interp_clip, plot_theme,
                          grid_colorscale):
    ident = _match_output_id()
    figs = _grid_ratio_figures(
        [ident], zscale, shift_dir, shift_rtol,
        interp_ny, interp_nx, interp_x_lim, interp_y_lim,
        interp_method, interp_clip, plot_theme, grid_colorscale,
        [slice_idx],
    )
    plane = _plane_by_slot(ident['plane'])
    fixed, val, style = _slice_axis_ui(plane, slice_idx)
    return figs[0], val, style, fixed


@app.callback(
    _rgb_outputs,
    [Input('grid-rgb-sp0', 'value'),
     Input('grid-rgb-sp1', 'value'),
     Input('grid-rgb-sp2', 'value'),
     Input('grid-rgb-cf0', 'value'),
     Input('grid-rgb-cf1', 'value'),
     Input('grid-rgb-cf2', 'value'),
     Input('grid-rgb-transitions', 'value'),
     Input('grid-rgb-extra', 'value'),
     Input('interp-ny', 'value'),
     Input('interp-nx', 'value'),
     Input('interp-x-lim', 'value'),
     Input('interp-y-lim', 'value'),
     Input('interp-method', 'value'),
     Input('interp-clip', 'value'),
     Input('plot-theme', 'value'),
     Input('grid-loaded', 'data')]
    + _rgb_slice_slider_inputs,
    prevent_initial_call=True,
)
def update_grid_rgb_plots(sp0, sp1, sp2, cf0, cf1, cf2, transitions, extra,
                          interp_ny, interp_nx, interp_x_lim, interp_y_lim,
                          interp_method, interp_clip, plot_theme, _loaded,
                          *slice_indices):
    theme = _parse_plot_theme(plot_theme)
    if not state._grid or not _grid_has_hdf5():
        p = placeholder_fig('Load an HDF5 grid for abundance RGB maps', theme=theme)
        return (p,) * len(SLICE_PLANES)
    icfg = _interp_config(interp_ny, interp_nx, interp_x_lim, interp_y_lim,
                          interp_method, interp_clip)
    return make_grid_rgb_plots(
        [sp0, sp1, sp2], transitions or [], list(slice_indices),
        interp_config=icfg, theme=theme,
        conv_factors=_parse_rgb_conv_factors(cf0, cf1, cf2),
        extra_species=extra or [],
    )


@app.callback(
    [Output('chem-status', 'children'),
     Output('chem-state', 'data'),
     Output('react-species', 'options'),
     Output('react-species', 'value')]
    + _grid_sync_outputs,
    Input('btn-load-chem', 'n_clicks'),
    Input('btn-clear-chem', 'n_clicks'),
    State('chem-dir-input', 'value'),
    State('chem-recursive-check', 'value'),
    State('chem-state', 'data'),
    State('react-species', 'value'),
    prevent_initial_call=True,
)
def handle_chem(n_load, n_clear, directory, recursive, state, cur_species):
    trigger = dash.callback_context.triggered[0]['prop_id'] if dash.callback_context.triggered else ''
    state = (state or 0)
    no_grid_sync = [dash.no_update] * _N_GRID_SYNC

    if trigger.startswith('btn-clear-chem'):
        was_chem_only = bool(state._grid and state._grid.get('chem_only'))
        clear_chem()
        clear_chem_only_grid()
        grid_sync = _empty_grid_sync(loaded=False) if was_chem_only else no_grid_sync
        return (html.Span('Chemistry grid cleared.', style={'color': 'var(--text-muted)'}),
                state + 1, [], None) + tuple(grid_sync)

    try:
        ch = scan_chem(directory or '', recursive=bool(recursive))
        bootstrapped = bootstrap_grid_from_chem()
    except Exception as exc:
        return (html.Span(f'\u2717  {exc}',
                          style={'color': '#d62728', 'fontWeight': '600'}),
                state + 1, [], None) + tuple(no_grid_sync)

    species = ch['species']
    # Order: common diagnostics first, then the rest alphabetically.
    preferred = [s for s in ('CO', 'C+', 'C', 'HCO+', 'H2O', 'OH', 'CH', 'CN', 'HCN', 'CS')
                 if s in species]
    rest = sorted(s for s in species if s not in preferred)
    opts = [{'label': s, 'value': s} for s in preferred + rest]
    value = cur_species if cur_species in species else \
        (CHEM_DEFAULT_SPECIES if CHEM_DEFAULT_SPECIES in species else (species[0] if species else None))

    note = _scan_status_note(ch.get('n_from_hdf5', 0), ch.get('n_skipped', 0))
    mode_note = ''
    if bootstrapped:
        cube = ' \u00D7 '.join(
            f'{len(state._grid["axis_tokens"][p["key"]])} {p["name"].split()[0]}'
            for p in PARAM_DEFS if len(state._grid['axis_tokens'][p['key']]) > 1
        ) or 'single model'
        mode_note = f'   \u2014   grid from filenames: {cube}  (chemistry-only mode)'
    elif _grid_has_hdf5():
        mode_note = '   \u2014   using loaded HDF5 grid axes'
    elif state._grid and state._grid.get('simline_only'):
        mode_note = '   \u2014   using line-intensity grid axes'
    elif state._chem and not bootstrapped and not _grid_has_hdf5():
        mode_note = ('   \u2014   chemistry loaded (clear line intensities or load HDF5 '
                     'for chemistry-only navigation)')
    grid_sync = (_grid_sync_from_axis_tokens(state._grid['axis_tokens']) if bootstrapped
                 else no_grid_sync)
    status = html.Span([
        html.Span('\u2713  Chemistry ', style={'color': '#2ca02c', 'fontWeight': '700'}),
        html.Code(ch['directory']),
        html.Span(f'   {ch["n_files"]} models, {len(species)} species{note}{mode_note}',
                  style={'color': 'var(--text)', 'marginLeft': '10px'}),
    ])
    return (status, state + 1, opts, value) + tuple(grid_sync)


@app.callback(
    Output('apdf-split', 'options'),
    Output('apdf-split', 'value'),
    Input('grid-loaded', 'data'),
    State('apdf-split', 'value'),
    prevent_initial_call=True,
)
def populate_apdf_split(_loaded, current):
    """Split choices: the pooled grid axes (ζ by default when it varies)."""
    axes3 = [k for k in _g3d_axes()
             if state._grid and len(state._grid['axis_tokens'].get(k, [])) > 1]
    opts = ([{'label': _param_def(k)['name'], 'value': k} for k in axes3]
            + [{'label': 'none', 'value': 'none'}])
    if current in axes3 or current == 'none':
        return opts, current
    return opts, 'crir' if 'crir' in axes3 else 'none'


@app.callback(
    Output('apdf-species', 'options'),
    Output('apdf-species', 'value'),
    Input('grid-loaded', 'data'),
    Input('grid-subtabs', 'value'),
    State('apdf-species', 'value'),
    prevent_initial_call=True,
)
def populate_apdf_species(_loaded, _subtab, current):
    if not (state._grid and state._grid.get('has_hdf5')):
        return [], []
    species = state._grid.get('species', [])
    species_idx = state._grid.get('species_idx', {})
    opts = [{'label': s, 'value': s} for s in species]
    kept = [s for s in _as_str_list(current) if s in species_idx]
    if kept:
        value = kept
    else:
        value = [s for s in DEFAULT_CUSTOM if s in species_idx][:3] or species[:1]
    return opts, value


def _trend_quantity_options(species):
    """Trends quantities: diagnostics, X, N and ⟨x⟩ = N/N_H for every species."""
    cd = [sp for sp in species if tot_col_dens_hdf5_key(sp) in state._field_map]
    opts = (_contour_quantity_options(species) + _contour_cdens_options(species)
            + [{'label': f'⟨x({sp})⟩ = N/N_H', 'value': f'colavg:{sp}'} for sp in cd])
    return [{**o, 'label': _option_text(o['label'])} for o in opts]


@app.callback(
    Output('trend-quantity', 'options'), Output('trend-quantity', 'value'),
    Output('trend-x', 'options'), Output('trend-x', 'value'),
    Output('trend-line', 'options'), Output('trend-line', 'value'),
    Input('grid-loaded', 'data'),
    State('trend-quantity', 'value'), State('trend-x', 'value'), State('trend-line', 'value'),
    prevent_initial_call=True,
)
def populate_grid_trend(_loaded, cur_q, cur_x, cur_line):
    """Grids → Trends: quantity list and the grid axes that vary."""
    if not (state._grid and state._grid.get('has_hdf5')):
        return [], None, [], cur_x, [], cur_line
    opts = _trend_quantity_options(state._grid.get('species', []))
    values = [o['value'] for o in opts]
    varying = _varying_param_keys(state._grid['axis_tokens'])
    if not values or not varying:
        return opts, None, [], cur_x, [], cur_line
    q = cur_q if cur_q in values else next(
        (v for v in ('colavg:ELECTR', 'colavg:e-', 'colavg:CO', 'species:CO')
         if v in values), values[0])
    axes = [{'label': _param_def(k)['name'], 'value': k} for k in varying]
    x = cur_x if cur_x in varying else ('fuv' if 'fuv' in varying else varying[0])
    rest = [k for k in varying if k != x] or [x]
    line = cur_line if cur_line in rest else ('density' if 'density' in rest else rest[0])
    return opts, q, axes, x, axes, line


@app.callback(
    Output('plot-grid-trend', 'figure'),
    _slider_value_inputs
    + [Input('trend-quantity', 'value'),
       Input('trend-x', 'value'),
       Input('trend-line', 'value'),
       Input('grid-loaded', 'data'),
       Input('plot-theme', 'value')],
    prevent_initial_call=True,
)
def update_grid_trend(*args_in):
    """Grids → Trends figure."""
    values = list(args_in[:N_PARAMS])
    quantity, x_param, line_param, _loaded, plot_theme = args_in[N_PARAMS:]
    theme = _parse_plot_theme(plot_theme)
    if not quantity:
        return placeholder_fig('Load an HDF5 grid', theme=theme)
    if x_param == line_param:
        return placeholder_fig('Pick different parameters for the x axis and the lines',
                               theme=theme)
    data = _grid_trend_data(values, quantity, x_param, line_param)
    return fig_grid_trend(data, quantity, x_param, line_param, theme=theme)


@app.callback(
    Output('g3d-slice-key', 'options'),
    Output('g3d-slice-key', 'value'),
    Input('grid-loaded', 'data'),
    State('g3d-slice-key', 'value'),
    prevent_initial_call=True,
)
def update_grid_3d_slice_keys(_loaded, current):
    """Slice-parameter choices follow the grid's 3-D axes (ζ by default)."""
    axes3 = _g3d_axes()
    opts = [{'label': _param_def(k)['name'], 'value': k} for k in axes3]
    return opts, current if current in axes3 else axes3[-1]


@app.callback(
    Output('g3d-slice', 'max'),
    Output('g3d-slice', 'marks'),
    Output('g3d-slice', 'value'),
    Output('g3d-slice-label', 'children'),
    Output('g3d-slice-wrap', 'style'),
    Input('g3d-slice-key', 'value'),
    Input('g3d-mode', 'value'),
    Input('grid-loaded', 'data'),
    State('g3d-slice', 'value'),
    State('g3d-slice-wrap', 'style'),
)
def update_grid_3d_slice(key, mode, _loaded, current, wrap_style):
    style = {**(wrap_style or {}), 'display': 'none' if mode == 'regime' else 'flex'}
    if not (state._grid and state._grid.get('axis_tokens') and key in state._grid['axis_tokens']):
        return 1, {}, 0, 'Slice value', style
    pdef = _param_def(key)
    n = len(state._grid['axis_tokens'][key])
    value = current if dash.ctx.triggered_id == 'grid-loaded' and current is not None else n // 2
    value = min(max(int(value), 0), max(n - 1, 0))
    unit = f' ({pdef["unit"]})' if pdef['unit'] else ''
    return max(n - 1, 0), build_marks(pdef), value, f'{pdef["name"]}{unit}', style


@app.callback(
    Output('g3d-fig', 'figure'),
    _slider_value_inputs
    + [Input('g3d-mode', 'value'),
       Input('g3d-fronts', 'value'),
       Input('g3d-centre', 'value'),
       Input('g3d-slice-key', 'value'),
       Input('g3d-slice', 'value'),
       Input('g3d-style', 'value'),
       Input('g3d-interp', 'value'),
       Input('g3d-interp-n', 'value')]
    + [Input(f'g3d-level-{f["key"]}', 'value') for f in tf.FRONTS]
    + [Input('grid-subtabs', 'value'),
       Input('grid-loaded', 'data'),
       Input('plot-theme', 'value')],
    prevent_initial_call=True,
)
def update_grid_3d(*args_in):
    values = list(args_in[:N_PARAMS])
    rest = list(args_in[N_PARAMS:])
    mode, fronts, centre, slice_key, slice_idx, style, interp, interp_n = rest[:8]
    level_vals = rest[8:8 + len(tf.FRONTS)]
    subtab, _loaded, plot_theme = rest[8 + len(tf.FRONTS):]
    style = 'points' if style == 'points' else 'filled'
    try:
        n_fine = min(max(int(interp_n), 10), 80) if interp else None
    except (TypeError, ValueError):
        n_fine = 30 if interp else None
    theme = _parse_plot_theme(plot_theme)
    if subtab != 'grid-3d':
        return dash.no_update
    if not (state._grid and state._grid.get('has_hdf5')):
        return placeholder_fig('3D fronts require an HDF5 model grid', theme=theme)
    missing = [sp for sp in tf.FRONT_SPECIES if sp not in state._grid['species_idx']]
    if missing:
        return placeholder_fig('Species missing from the network: ' + ', '.join(missing),
                               theme=theme)
    fronts = [k for k in _as_str_list(fronts) if k in tf.FRONT_BY_KEY]
    if not fronts:
        return placeholder_fig('Select at least one front', theme=theme)
    levels = {}
    for f, v in zip(tf.FRONTS, level_vals):
        try:
            levels[f['key']] = float(v)
        except (TypeError, ValueError):
            levels[f['key']] = f['default_level']
    t = _theme_colors(theme)
    dark = theme == 'dark'
    axes3 = _g3d_axes()
    if mode == 'regime':
        if any(len(state._grid['axis_tokens'][k]) < 2 for k in axes3):
            return placeholder_fig('Parameter regimes need three parameters that vary '
                                   'in the grid', theme=theme)
        coords, cube, labels = _g3d_regime_cube(values, list(tf.FRONT_BY_KEY))
        fine = None
        if n_fine:
            refined = {k: tf.refine(coords, v, n_fine) for k, v in cube.items()}
            fine = (next(iter(refined.values()))[0], {k: r[1] for k, r in refined.items()})
        return tf.fig_regime_cube(*coords, cube, levels, t, labels, fronts=fronts, dark=dark,
                                  style='volumes' if style == 'filled' else 'points',
                                  fine=fine, title='Parameter regimes: media and fronts',
                                  uirevision=f'g3d-regime|{theme}')
    slice_key = slice_key if slice_key in axes3 else axes3[-1]
    free = [k for k in axes3 if k != slice_key]
    if any(len(state._grid['axis_tokens'][k]) < 2 for k in free):
        return placeholder_fig('Front depth needs at least two values on both free axes',
                               theme=theme)
    if mode == 'media':
        coords, cube, labels3 = _g3d_regime_cube(values, list(tf.FRONT_BY_KEY))
        ax = axes3.index(slice_key)
        raw = list(state._grid['axis_tokens'][slice_key])  # slider order
        s_tok = raw[min(max(int(slice_idx or 0), 0), len(raw) - 1)]
        s_i = _g3d_axis(slice_key)[0].index(s_tok)    # cube (ascending) order
        xi, yi = [i for i in range(3) if i != ax]
        x, y = coords[xi], coords[yi]
        # cube axes follow axes3: take the slice, order as [y, x]
        fr2 = {k: np.take(v, s_i, axis=ax).T for k, v in cube.items()}
        fine = None
        if n_fine:
            refined = {k: tf.refine([y, x], v, n_fine) for k, v in fr2.items()}
            fine = (next(iter(refined.values()))[0], {k: r[1] for k, r in refined.items()})
        sdef = _param_def(slice_key)
        s_unit = f' {sdef["unit"]}' if sdef['unit'] else ''
        return tf.fig_media_map(x, y, fr2, levels, t, (labels3[xi], labels3[yi]),
                                fronts=fronts, dark=dark, style=style, fine=fine,
                                title=(f'Media  ({sdef["name"]} = '
                                       f'{_param_token_disp(sdef, s_tok)}{s_unit})'),
                                uirevision=f'g3d-media|{slice_key}|{theme}')
    x, y, depth, av_c, labels, slice_txt = _g3d_front_depths(
        slice_key, slice_idx, values, fronts, levels, bool(centre))
    if n_fine:
        depth = {k: tf.refine([y, x], v, n_fine)[1] for k, v in depth.items()}
        if av_c is not None:
            av_c = tf.refine([y, x], av_c, n_fine)[1]
        x = np.linspace(x.min(), x.max(), n_fine)
        y = np.linspace(y.min(), y.max(), n_fine)
    if not any(np.isfinite(d).any() for d in depth.values()):
        return placeholder_fig('No model reaches the selected fronts at this slice',
                               theme=theme)
    return tf.fig_front_surfaces(x, y, depth, t, labels, av_center=av_c, dark=dark,
                                 title=f'Front depth  ({slice_txt})',
                                 uirevision=f'g3d-depth|{slice_key}|{theme}')


@app.callback(
    Output('apdf-rows', 'children'),
    _slider_value_inputs
    + [Input('apdf-species', 'value'),
       Input('apdf-dens-choice', 'value'),
       Input('apdf-nbins', 'value'),
       Input('apdf-split', 'value'),
       Input('apdf-x', 'value'),
       Input('apdf-log-color', 'value'),
       Input('apdf-overplot-avg', 'value'),
       Input('grid-subtabs', 'value'),
       Input('grid-loaded', 'data'),
       Input('plot-theme', 'value')],
    prevent_initial_call=True,
)
def update_abundance_pdf(*args_in):
    values = list(args_in[:N_PARAMS])
    (species, dens_choice, nbins, split, xvar, log_color, overplot_avg,
     _subtab, _loaded, plot_theme) = args_in[N_PARAMS:]
    theme = _parse_plot_theme(plot_theme)
    if not (state._grid and state._grid.get('has_hdf5')):
        return [dcc.Graph(figure=placeholder_fig(
            'Abundance PDF requires an HDF5 model grid', theme=theme), config=_GRAPH_CFG)]
    selected = _as_str_list(species)
    if not selected:
        return [html.Div('Select one or more species to build abundance PDFs.',
                         className='kosma-muted', style={'padding': '8px'})]
    log_on = bool(log_color)
    over_on = bool(overplot_avg)
    try:
        nb = int(nbins)
    except (TypeError, ValueError):
        nb = 100
    rows = []
    for sp in selected:
        fig = fig_abundance_pdf(values, sp, dens_choice=(dens_choice or 'rel'),
                                n_bins=nb, split_key=split, xvar=xvar,
                                log_color=log_on, overplot_average=over_on,
                                theme=theme)
        rows.append(dcc.Graph(figure=fig, config=_GRAPH_CFG,
                              style={'marginBottom': '14px'}))
    return rows
