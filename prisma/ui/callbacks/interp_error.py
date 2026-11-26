"""Callbacks of the Interpolation tab."""
import numpy as np
import dash
from dash import html, Input, Output, State

from prisma.core import grid_interp as gi
from prisma import state
from prisma.constants import N_PARAMS, PARAM_DEFS, SIMLINE_DEFAULT_IDEF, SLICE_PLANES
from prisma.core.axes import _parse_grid_colorscale, _parse_plot_theme
from prisma.core.grid_access import (
    _default_simline_transition, _grid_has_hdf5, _ie_plane_label, _intensity_unit_label,
    _plane_title_plain, _simline_transition_options, active_slice_planes
)
from prisma.core.labels import _param_token_disp, format_species_html
from prisma.core.slice_grids import (
    _native_abundance_grid, _native_intensity_grid, _param_def, _quantity_label
)
from prisma.core.grid_scan import (
    _load_hdf5_simline, bootstrap_grid_from_simline, clear_simline, clear_simline_only_grid,
    scan_simline
)
from prisma.ui.figures.base import placeholder_fig
from prisma.ui.figures.slices import (
    _ie_analysis_config, _parse_error_metric, fig_interpolation_comparison
)
from prisma.ui.app_instance import app
from prisma.ui.callbacks.common import (
    _empty_grid_sync, _grid_sync_from_axis_tokens, _grid_sync_outputs, _N_GRID_SYNC,
    _simline_species_ui, _slice_axis_ui, _slider_value_inputs
)


_ie_slice_slider_inputs = [Input(f'ie-slice-slider-{p["id"]}', 'value') for p in SLICE_PLANES]
_ie_slice_label_outputs = [Output(f'ie-slice-label-{p["id"]}', 'children') for p in SLICE_PLANES]
_ie_abund_outputs = [Output(f'plot-ie-abund-{p["id"]}', 'figure') for p in SLICE_PLANES]
_ie_int_outputs = [Output(f'plot-ie-int-{p["id"]}', 'figure') for p in SLICE_PLANES]
_ie_abund_wrap_outputs = [Output(f'ie-abund-wrap-{p["id"]}', 'style') for p in SLICE_PLANES]
_ie_int_wrap_outputs = [Output(f'ie-int-wrap-{p["id"]}', 'style') for p in SLICE_PLANES]


_ie_slice_fixed_label_outputs = [Output(f'ie-slice-fixed-label-{p["id"]}', 'children')
                                 for p in SLICE_PLANES]
_ie_plane_title_outputs = [Output(f'ie-plane-title-{p["id"]}', 'children')
                           for p in SLICE_PLANES]


@app.callback(
    [Output('simline-status', 'children'),
     Output('simline-state', 'data'),
     Output('int-species', 'options'),
     Output('int-species', 'value'),
     Output('ie-int-species', 'options'),
     Output('ie-int-species', 'value'),
     Output('sp-species', 'options'),
     Output('sp-species', 'value')]
    + _grid_sync_outputs,
    Input('btn-load-simline', 'n_clicks'),
    Input('btn-clear-simline', 'n_clicks'),
    State('simline-dir-input', 'value'),
    State('simline-recursive-check', 'value'),
    State('simline-state', 'data'),
    State('int-species', 'value'),
    State('ie-int-species', 'value'),
    State('sp-species', 'value'),
    prevent_initial_call=True,
)
def handle_simline(n_load, n_clear, directory, recursive, store,
                   cur_species, cur_ie_species, cur_sp_species):
    trigger = dash.callback_context.triggered[0]['prop_id'] if dash.callback_context.triggered else ''
    store = (store or 0)
    no_grid_sync = [dash.no_update] * _N_GRID_SYNC

    if trigger.startswith('btn-clear-simline'):
        was_simline_only = bool(state._grid and state._grid.get('simline_only'))
        clear_simline()
        clear_simline_only_grid()
        grid_sync = _empty_grid_sync(loaded=False) if was_simline_only else no_grid_sync
        msg = 'Line intensities cleared.'
        if _grid_has_hdf5():
            _load_hdf5_simline()
        if state._simline:
            msg += '  Using intensities from the loaded HDF5 grid.'
        return ([html.Span(msg, style={'color': 'var(--text-muted)'}), store + 1]
                + _simline_species_ui(state._simline.get('species', []),
                                      cur_species, cur_ie_species, cur_sp_species)
                + grid_sync)

    try:
        sl = scan_simline(directory or '', recursive=bool(recursive))
    except Exception as exc:
        return ([html.Span(f'\u2717  {exc}',
                           style={'color': '#d62728', 'fontWeight': '600'}),
                store + 1, [], [], [], None, [], None]
                + no_grid_sync)

    bootstrapped = bootstrap_grid_from_simline()


    note = f'  ({sl["n_skipped"]} skipped)' if sl['n_skipped'] else ''
    pv_note = ''
    if sl.get('n_pv_files'):
        pv_note = f', {sl["n_pv_files"]} PV FITS'
    mode_note = ''
    if bootstrapped:
        cube = ' \u00D7 '.join(
            f'{len(state._grid["axis_tokens"][p["key"]])} {p["name"].split()[0]}'
            for p in PARAM_DEFS if len(state._grid['axis_tokens'][p['key']]) > 1
        ) or 'single model'
        mode_note = f'   \u2014   grid from filenames: {cube}  (line-intensity-only mode)'
    elif _grid_has_hdf5():
        mode_note = '   \u2014   using loaded HDF5 grid axes'
    grid_sync = (_grid_sync_from_axis_tokens(state._grid['axis_tokens']) if bootstrapped
                 else no_grid_sync)
    status = html.Span([
        html.Span('\u2713  Lines ', style={'color': '#9467bd', 'fontWeight': '700'}),
        html.Code(sl['directory']),
        html.Span(f'   {sl["n_files"]} files, {len(sl["species"])} species{pv_note}{note}{mode_note}',
                  style={'color': 'var(--text)', 'marginLeft': '10px'}),
    ])
    return ([status, store + 1]
            + _simline_species_ui(sl['species'], cur_species, cur_ie_species, cur_sp_species)
            + grid_sync)


@app.callback(
    Output('ie-int-transition', 'options'),
    Output('ie-int-transition', 'value'),
    Input('ie-int-species', 'value'),
    Input('ie-int-idef', 'value'),
    Input('simline-state', 'data'),
    State('ie-int-transition', 'value'),
)
def update_ie_int_transition(ie_species, ie_idef, _state, cur_ie_trans):
    if not state._simline:
        return [], None
    ie_opts = _simline_transition_options(
        ie_species, ie_idef or SIMLINE_DEFAULT_IDEF) if ie_species else []
    ie_dd = [{'label': o['label'], 'value': o['value']} for o in ie_opts]
    ie_valid = {o['value'] for o in ie_opts}
    ie_value = cur_ie_trans if cur_ie_trans in ie_valid else _default_simline_transition(
        ie_species, ie_idef)
    return ie_dd, ie_value


def _ie_slice_token(plane, idx):
    tokens = state._grid['axis_tokens'][plane['slice']]
    try:
        return tokens[int(idx)]
    except (IndexError, TypeError, ValueError):
        return tokens[0]


def _ie_quantity_unit(quantity):
    if quantity in ('tgas', 'tgas_col'):
        return 'K'
    if quantity == 'tdust':
        return 'K'
    if quantity == 'nh':
        return 'cm^-3'
    if quantity == 'xe':
        return 'n(e-)/nH'
    if quantity == 'atten_mass_frac':
        return 'M_att/M_clump'
    if quantity.startswith('species:'):
        return 'rel. abund.'
    if quantity.startswith('cdens:'):
        return 'cm^-2'
    return ''


@app.callback(
    _ie_slice_label_outputs + _ie_slice_fixed_label_outputs + _ie_plane_title_outputs,
    _ie_slice_slider_inputs
    + [Input('grid-loaded', 'data'), Input('simline-state', 'data')],
)
def update_ie_slice_labels(*args_in):
    n = len(SLICE_PLANES)
    slice_indices = list(args_in[:n])
    if not state._grid:
        empty = [''] * n
        return empty + empty + empty
    labels, fixed_labels, titles = [], [], []
    for plane, idx in zip(active_slice_planes(), slice_indices):
        fixed, val, _ = _slice_axis_ui(plane, idx)
        fixed_labels.append(fixed)
        labels.append(val)
        titles.append(_plane_title_plain(plane['x'], plane['y']) if plane.get('active') else '')
    return labels + fixed_labels + titles


def _ie_analyze_slice(x_phys, y_phys, Z, xdef, ydef, ie_cfg):
    """``(interpolation result, None)``, or ``(None, reason)`` when the slice can't be analysed."""
    if not np.any(np.isfinite(Z)):
        return None, None
    try:
        return gi.analyze_slice_interpolation(
            x_phys, y_phys, Z,
            x_logscale=xdef['logscale'],
            y_logscale=ydef['logscale'],
            **ie_cfg,
        ), None
    except gi.SliceTooSmallError as exc:
        return None, str(exc)


@app.callback(
    _ie_abund_outputs + _ie_int_outputs + _ie_abund_wrap_outputs + _ie_int_wrap_outputs,
    [Input('ie-quantity', 'value'),
     Input('ie-int-species', 'value'),
     Input('ie-int-transition', 'value'),
     Input('ie-int-idef', 'value'),
     Input('ie-flux-scale', 'value'),
     Input('grid-colorscale', 'value'),
     Input('plot-theme', 'value'),
     Input('ie-error-metric', 'value'),
     Input('ie-plot-contours', 'value'),
     Input('ie-decimation', 'value'),
     Input('ie-rel-threshold', 'value'),
     Input('grid-loaded', 'data'),
     Input('simline-state', 'data'),
     Input('ie-interp-ny', 'value'),
     Input('ie-interp-nx', 'value'),
     Input('ie-interp-x-lim', 'value'),
     Input('ie-interp-y-lim', 'value'),
     Input('ie-interp-method', 'value'),
     Input('ie-interp-clip', 'value')]
    + _slider_value_inputs
    + _ie_slice_slider_inputs,
    prevent_initial_call=True,
)
def update_ie_panels(*args_in):
    n_sl = N_PARAMS
    n_ie = len(_ie_slice_slider_inputs)
    n_fixed = len(args_in) - n_sl - n_ie
    slider_values = list(args_in[n_fixed:n_fixed + n_sl])
    slice_indices = list(args_in[n_fixed + n_sl:])
    (quantity, ie_species, ie_transition, ie_idef, flux_scale, grid_colorscale,
     plot_theme, error_metric, plot_contours, decimation, rel_threshold,
     _grid_loaded, _simline_state,
     interp_ny, interp_nx, interp_x_lim, interp_y_lim,
     interp_method, interp_clip) = args_in[:n_fixed]
    n = len(SLICE_PLANES)
    theme = _parse_plot_theme(plot_theme)
    colorscale = _parse_grid_colorscale(grid_colorscale)
    ie_cfg = _ie_analysis_config(
        interp_ny, interp_nx, interp_x_lim, interp_y_lim, interp_method, interp_clip,
        decimation, error_metric, rel_threshold,
    )
    zscale = flux_scale or 'log'
    err_metric = _parse_error_metric(error_metric)
    show_abund = bool(state._grid and quantity and _grid_has_hdf5())
    show_int = bool(state._grid and state._simline and ie_species and ie_transition is not None)

    abund_figs, int_figs = [], []
    abund_wrap, int_wrap = [], []
    wrap_show = {'display': 'block', 'marginBottom': '8px'}
    wrap_hide = {'display': 'none'}

    for plane, sidx in zip(active_slice_planes(), slice_indices):
        xdef = ydef = None
        if not plane.get('active'):
            # Single model / fewer varying axes: nothing to slice for this slot.
            abund_figs.append(placeholder_fig(theme=theme))
            int_figs.append(placeholder_fig(theme=theme))
            abund_wrap.append(wrap_hide)
            int_wrap.append(wrap_hide)
            continue
        if show_abund:
            slice_token = _ie_slice_token(plane, sidx)
            x_phys, y_phys, Z, xdef, ydef = _native_abundance_grid(
                plane, slice_token, quantity)
            result, too_small = _ie_analyze_slice(x_phys, y_phys, Z, xdef, ydef, ie_cfg)
            if result is not None:
                sk = plane['slice']
                sdef = _param_def(sk)
                slice_disp = _param_token_disp(sdef, slice_token)
                unit_l = _ie_quantity_unit(quantity)
                title = (f'Abundance / diagnostic &mdash; {_ie_plane_label(plane["id"])}'
                         f'<br><sup>{_quantity_label(quantity)}'
                         f'  (fixed {sdef["name"]} = {slice_disp})</sup>')
                abund_figs.append(fig_interpolation_comparison(
                    result, xdef, ydef, title=title, zscale=zscale,
                    color_map=colorscale,
                    error_metric=err_metric, plot_contours=plot_contours,
                    unit_label=unit_l or _quantity_label(quantity),
                    theme=theme,
                ))
                abund_wrap.append(wrap_show)
            else:
                abund_figs.append(placeholder_fig(too_small or 'No grid points for this slice',
                                                  theme=theme))
                abund_wrap.append(wrap_show)
        else:
            abund_figs.append(placeholder_fig('Load a main grid and pick a quantity', theme=theme))
            abund_wrap.append(wrap_hide)

        if show_int:
            slice_token = _ie_slice_token(plane, sidx)
            try:
                tidx = int(ie_transition)
            except (TypeError, ValueError):
                tidx = 0
            x_phys, y_phys, Z, xdef, ydef = _native_intensity_grid(
                plane, slice_token, ie_species, ie_idef or SIMLINE_DEFAULT_IDEF, tidx,
                slider_values=slider_values)
            result, too_small = _ie_analyze_slice(x_phys, y_phys, Z, xdef, ydef, ie_cfg)
            if result is not None:
                sk = plane['slice']
                sdef = _param_def(sk)
                slice_disp = _param_token_disp(sdef, slice_token)
                trans_rows = _simline_transition_options(ie_species, ie_idef)
                tlabel = trans_rows[tidx]['label'] if 0 <= tidx < len(trans_rows) else str(tidx)
                unit_l = _intensity_unit_label(ie_idef or SIMLINE_DEFAULT_IDEF)
                sp_html = format_species_html(ie_species)
                title = (f'Intensity &mdash; {_ie_plane_label(plane["id"])}'
                         f'<br><sup>{sp_html} {tlabel}'
                         f'  (fixed {sdef["name"]} = {slice_disp})</sup>')
                int_figs.append(fig_interpolation_comparison(
                    result, xdef, ydef, title=title, zscale=zscale,
                    color_map=colorscale,
                    error_metric=err_metric, plot_contours=plot_contours,
                    unit_label=unit_l,
                    theme=theme,
                ))
                int_wrap.append(wrap_show)
            else:
                int_figs.append(placeholder_fig(too_small or 'No line-intensity data for this slice',
                                                theme=theme))
                int_wrap.append(wrap_show)
        else:
            int_figs.append(placeholder_fig('Load line intensities and pick species / transition',
                                            theme=theme))
            int_wrap.append(wrap_hide)

    return abund_figs + int_figs + abund_wrap + int_wrap
