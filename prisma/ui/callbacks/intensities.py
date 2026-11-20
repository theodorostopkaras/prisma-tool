"""Callbacks of the Intensities tab."""
import re

import numpy as np
import pandas as pd
import dash
from dash import ALL, dcc, html, Input, MATCH, Output, State
from dash.exceptions import PreventUpdate

from prisma.core import grid_fit as gf
from prisma.core import map_fit_extras as mfe
from prisma.core import atten_compare as ac
from prisma import state
from prisma.constants import N_PARAMS, PARAM_DEFS, SIMLINE_DEFAULT_IDEF, SLICE_PLANES
from prisma.core.axes import _parse_grid_colorscale, _parse_plot_theme
from prisma.core.grid_access import (
    _plane_by_slot, _simline_line_key_options, _simline_transition_options, active_slice_planes,
    read_smli_file
)
from prisma.core.labels import _physical_param_value
from prisma.core.slice_grids import (
    _as_str_list, _build_intensity_line_contours, _intensity_map_combos, _interp_config,
    _parse_rgb_conv_factors, _parse_shift_rtol, _parse_shift_scan_direction,
    _parse_spaghetti_contour_spec, _slice_token_from_index, build_intensity_slice_grid
)
from prisma.core.grid_scan import (
    _scan_status_note, bootstrap_grid_from_chem, bootstrap_grid_from_simline, clear_main_grid,
    clear_simline, scan_directory
)
from prisma.ui.styles import (
    _CTRL_LABEL, _SLICE_GRAPH_STYLE_COMPACT, _SLICE_GRAPH_STYLE_FULL, _SLICE_PANELS_COL_STYLE,
    _SLICE_PANELS_ROW_STYLE
)
from prisma.ui.figures.base import placeholder_fig
from prisma.ui.figures.slices import (
    _spaghetti_status_children, fig_contour_plane, fig_intensity_contour_plane,
    make_intensity_contour_plots, make_intensity_rgb_plots, make_spaghetti_plots
)
from prisma.ui.figures.spectra import fig_intensity_spectrum
from prisma.ui.app_instance import app
from prisma.ui.components import _probe_table
from prisma.ui.callbacks.common import (
    _active_slice_plane_ids, _divided_slice_grid, _empty_param_slider_ui, _empty_slice_slider_ui,
    _extra_panel_slice_idx, _extra_slice_caption, _extra_slice_graph_row,
    _int_rgb_slice_slider_inputs, _int_spag_slice_slider_inputs, _match_output_id,
    _ratio_pair_parts, _ratio_pair_value, _saved_extra_slices, _simline_species_ui, _slice_axis_ui,
    _slice_index_for_plane, _slice_panel_row_style, _slice_seed_by_plane, _slider_value_inputs,
    _slider_wrap_styles, _species_dropdown_cfg, _ui_slider_config, _update_slice_label_bundle
)


# Outputs: status, controls style, then per-slider (max, marks, value, wrap-style),
# then species options + value.
_slider_outputs = []
for d in range(N_PARAMS):
    _slider_outputs += [
        Output(f'slider-{d}', 'max'),
        Output(f'slider-{d}', 'marks'),
        Output(f'slider-{d}', 'value'),
        Output({'role': 'slider-wrap', 'idx': d}, 'style'),
    ]

_slice_slider_outputs = []
for plane in SLICE_PLANES:
    pid = plane['id']
    _slice_slider_outputs += [
        Output(f'slice-slider-{pid}', 'max'),
        Output(f'slice-slider-{pid}', 'marks'),
        Output(f'slice-slider-{pid}', 'value'),
    ]


_rgb_slice_slider_outputs = []
for plane in SLICE_PLANES:
    pid = plane['id']
    _rgb_slice_slider_outputs += [
        Output(f'rgb-slice-slider-{pid}', 'max'),
        Output(f'rgb-slice-slider-{pid}', 'marks'),
        Output(f'rgb-slice-slider-{pid}', 'value'),
    ]


_int_slice_slider_outputs = []
for plane in SLICE_PLANES:
    pid = plane['id']
    _int_slice_slider_outputs += [
        Output(f'int-slice-slider-{pid}', 'max'),
        Output(f'int-slice-slider-{pid}', 'marks'),
        Output(f'int-slice-slider-{pid}', 'value'),
    ]

_int_slice_slider_inputs = [Input(f'int-slice-slider-{p["id"]}', 'value') for p in SLICE_PLANES]
_int_slice_label_outputs = [Output(f'int-slice-label-{p["id"]}', 'children') for p in SLICE_PLANES]
_int_contour_outputs = [Output(f'plot-int-contour-{p["id"]}', 'figure') for p in SLICE_PLANES]

_int_rgb_slice_slider_outputs = []
for plane in SLICE_PLANES:
    pid = plane['id']
    _int_rgb_slice_slider_outputs += [
        Output(f'int-rgb-slice-slider-{pid}', 'max'),
        Output(f'int-rgb-slice-slider-{pid}', 'marks'),
        Output(f'int-rgb-slice-slider-{pid}', 'value'),
    ]


_int_rgb_outputs = [Output(f'plot-int-rgb-{p["id"]}', 'figure') for p in SLICE_PLANES]
_int_rgb_panel_style_outputs = [Output(f'int-rgb-panel-{p["id"]}', 'style') for p in SLICE_PLANES]
_int_rgb_graph_style_outputs = [Output(f'plot-int-rgb-{p["id"]}', 'style') for p in SLICE_PLANES]

_int_spag_slice_slider_outputs = []
for plane in SLICE_PLANES:
    pid = plane['id']
    _int_spag_slice_slider_outputs += [
        Output(f'int-spag-slice-slider-{pid}', 'max'),
        Output(f'int-spag-slice-slider-{pid}', 'marks'),
        Output(f'int-spag-slice-slider-{pid}', 'value'),
    ]


_int_spag_outputs = [Output(f'plot-int-spag-{p["id"]}', 'figure') for p in SLICE_PLANES]
_int_spag_chi2_outputs = [Output(f'plot-int-spag-chi2-{p["id"]}', 'figure') for p in SLICE_PLANES]
_int_spag_panel_style_outputs = [Output(f'int-spag-panel-{p["id"]}', 'style') for p in SLICE_PLANES]
_int_spag_graph_style_outputs = [Output(f'plot-int-spag-{p["id"]}', 'style') for p in SLICE_PLANES]

_ie_slice_slider_outputs = []
for plane in SLICE_PLANES:
    pid = plane['id']
    _ie_slice_slider_outputs += [
        Output(f'ie-slice-slider-{pid}', 'max'),
        Output(f'ie-slice-slider-{pid}', 'marks'),
        Output(f'ie-slice-slider-{pid}', 'value'),
    ]


def _intensity_line_key(species, tidx, idef):
    opts = _simline_transition_options(species, idef)
    try:
        raw = opts[int(tidx)].get('transition')
    except (TypeError, ValueError, IndexError, AttributeError):
        return None
    if not raw:
        return None
    return gf.spectroscopic_line_key(species, raw)


def _selected_line_lookup(species, transition, idef):
    lookup = {}
    for sp, tidx in _intensity_map_combos(species, transition, idef):
        key = _intensity_line_key(sp, tidx, idef)
        if key:
            lookup[key] = (sp, tidx)
    return lookup


def _int_ratio_dropdown(species, transition, idef, current=None):
    hint = ''
    species_list = _as_str_list(species)
    trans_list = _as_str_list(transition)
    if not species_list:
        hint = ('Select a species and at least two transitions, or two or more '
                'species, to build line-intensity ratios.')
        return [], [], hint
    if not trans_list:
        hint = ('Select at least one transition to build line-intensity ratios.')
        return [], [], hint
    if len(species_list) < 2 and len(trans_list) < 2:
        hint = ('Select at least two transitions of this species, or a second '
                'species, to build line-intensity ratios.')
        return [], [], hint
    lookup = _selected_line_lookup(species, transition, idef)
    pairs = mfe.transition_ratio_pairs(list(lookup))
    opts = [{'label': f'{n}/{d}', 'value': _ratio_pair_value(n, d)}
            for n, d in pairs]
    valid = {o['value'] for o in opts}
    kept = [v for v in _as_str_list(current) if v in valid]
    default = kept or ([opts[0]['value']] if opts else [])
    if lookup and not pairs:
        hint = ('No ratios for these lines (need parseable spectroscopic '
                'keys with distinct energy levels; inter-molecule pairs must '
                'differ in priority).')
    return opts, default, hint


def _intensity_combo_caption(species, tidx, idef):
    opts = _simline_transition_options(species, idef)
    try:
        tlabel = opts[int(tidx)]['label']
    except (IndexError, TypeError, ValueError, KeyError):
        tlabel = str(tidx)
    return f'{species}  —  {tlabel}'


def _int_ratio_caption(pair_value):
    num, den = _ratio_pair_parts(pair_value)
    return f'{num} / {den}'


def _int_contour_extra_figures(idents, idef, zscale, shift_dir, shift_rtol,
                               interp_ny, interp_nx, interp_x_lim, interp_y_lim,
                               interp_method, interp_clip, obs_boundary, extra_contours,
                               extra_contour_color, plot_theme, grid_colorscale,
                               slider_values, slice_indices):
    """Figures for dynamically created extra intensity-slice graphs."""
    theme = _parse_plot_theme(plot_theme)
    if not idents:
        return []
    if not state._grid or not state._simline:
        p = placeholder_fig('Load grids and line intensities', theme=theme)
        return [p] * len(idents)
    colorscale = _parse_grid_colorscale(grid_colorscale)
    icfg = _interp_config(interp_ny, interp_nx, interp_x_lim, interp_y_lim,
                          interp_method, interp_clip)
    line_contours = _build_intensity_line_contours(
        idef or SIMLINE_DEFAULT_IDEF, zscale or 'log',
        bool(obs_boundary and 'show' in obs_boundary),
        extra_contours, extra_contour_color,
    )
    figs = []
    per_ident = len(slice_indices) == len(idents)
    for i, ident in enumerate(idents):
        try:
            tidx = int(ident['tidx'])
        except (TypeError, ValueError):
            tidx = 0
        sl_idx = slice_indices[i] if per_ident else _slice_index_for_plane(
            ident['plane'], slice_indices)
        plane = _plane_by_slot(ident['plane'])
        figs.append(fig_intensity_contour_plane(
            plane, sl_idx, ident['sp'], idef or SIMLINE_DEFAULT_IDEF, tidx, zscale or 'log',
            shift_rtol=_parse_shift_rtol(shift_rtol),
            shift_scan_direction=_parse_shift_scan_direction(shift_dir),
            interp_config=icfg, colorscale=colorscale, theme=theme,
            slider_values=slider_values, line_contours=line_contours,
        ))
    return figs


def _int_ratio_figures(idents, idef, zscale, shift_dir, shift_rtol,
                       interp_ny, interp_nx, interp_x_lim, interp_y_lim,
                       interp_method, interp_clip, plot_theme, grid_colorscale,
                       slider_values, slice_indices, species_value, transition_value):
    """KoSens line-intensity ratio contour figures."""
    theme = _parse_plot_theme(plot_theme)
    if not idents:
        return []
    if not state._grid or not state._simline:
        p = placeholder_fig('Load grids and line intensities', theme=theme)
        return [p] * len(idents)
    colorscale = _parse_grid_colorscale(grid_colorscale)
    icfg = _interp_config(interp_ny, interp_nx, interp_x_lim, interp_y_lim,
                          interp_method, interp_clip)
    lookup = _selected_line_lookup(species_value, transition_value, idef)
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
        needed = {}
        for _i, ident in items:
            num, den = _ratio_pair_parts(ident['pair'])
            for key in (num, den):
                combo = lookup.get(key)
                if combo:
                    needed[key] = combo
        line_grids = {}
        ov_line_grids = {}
        for key, (sp, tidx) in needed.items():
            line_grids[key] = build_intensity_slice_grid(
                plane, _slice_token_from_index(plane, sl_idx),
                sp, idef or SIMLINE_DEFAULT_IDEF, tidx,
                interp_config=icfg, slider_values=slider_values)
            if state._simline_overlay:
                ov_line_grids[key] = build_intensity_slice_grid(
                    plane, _slice_token_from_index(plane, sl_idx),
                    sp, idef or SIMLINE_DEFAULT_IDEF, tidx, overlay=True,
                    interp_config=icfg, slider_values=slider_values)
        for i, ident in items:
            num, den = _ratio_pair_parts(ident['pair'])
            label = f'{num}/{den}'
            grid = _divided_slice_grid(line_grids.get(num), line_grids.get(den))
            ov = _divided_slice_grid(ov_line_grids.get(num), ov_line_grids.get(den)
                                     ) if ov_line_grids else None
            figs[i] = fig_contour_plane(
                plane, sl_idx, label, zscale or 'log',
                shift_rtol=_parse_shift_rtol(shift_rtol),
                shift_scan_direction=_parse_shift_scan_direction(shift_dir),
                interp_config=icfg, colorscale=colorscale, theme=theme,
                slice_grid=grid, overlay_grid=ov, show_lines=False,
            )
    return figs


@app.callback(
    [Output('load-status', 'children'),
     Output('grid-loaded', 'data')]
    + _slider_outputs
    + _slice_slider_outputs
    + _int_slice_slider_outputs
    + _ie_slice_slider_outputs
    + _rgb_slice_slider_outputs
    + _int_rgb_slice_slider_outputs
    + _int_spag_slice_slider_outputs
    + [Output('species-selector', 'options'),
       Output('species-selector', 'value'),
       Output('contour-quantity', 'options'),
       Output('contour-quantity', 'value'),
       Output('contour-cdens', 'options'),
       Output('contour-cdens', 'value'),
       Output('ie-quantity', 'options'),
       Output('ie-quantity', 'value'),
       Output('simline-state', 'data', allow_duplicate=True),
       Output('int-species', 'options', allow_duplicate=True),
       Output('int-species', 'value', allow_duplicate=True),
       Output('ie-int-species', 'options', allow_duplicate=True),
       Output('ie-int-species', 'value', allow_duplicate=True),
       Output('sp-species', 'options', allow_duplicate=True),
       Output('sp-species', 'value', allow_duplicate=True),
       Output('hdf5-angle', 'options', allow_duplicate=True),
       Output('hdf5-angle', 'value', allow_duplicate=True),
       Output('hdf5-angle-wrap', 'style', allow_duplicate=True),
       Output('int-idef', 'value', allow_duplicate=True),
       Output('ie-int-idef', 'value', allow_duplicate=True)],
    Input('btn-load', 'n_clicks'),
    Input('btn-clear-grid', 'n_clicks'),
    State('dir-input', 'value'),
    State('recursive-check', 'value'),
    State('simline-state', 'data'),
    State('int-species', 'value'),
    State('ie-int-species', 'value'),
    State('sp-species', 'value'),
    prevent_initial_call=True,
)
def handle_load(n_clicks, n_clear, directory, recursive, simline_state,
                cur_species, cur_ie_species, cur_sp_species):
    hidden, shown = _slider_wrap_styles()
    empty_slice = _empty_slice_slider_ui()

    if dash.callback_context.triggered_id == 'btn-clear-grid':
        clear_main_grid()
        simline_ui = [dash.no_update] * 12
        if state._simline.get('from_hdf5'):
            # Intensities read from the cleared HDF5 files go with it.
            clear_simline()
            simline_ui = ([(simline_state or 0) + 1]
                          + _simline_species_ui([], cur_species, cur_ie_species,
                                                cur_sp_species)
                          + _hdf5_angle_ui())
        msg = 'HDF5 grid cleared.'
        # A standalone chemistry or line grid still defines the sliders.
        if bootstrap_grid_from_chem() or bootstrap_grid_from_simline():
            msg += '  Parameter axes now come from the loaded chemistry / line grid.'
            slider_cfg, slice_cfg, _ = _ui_slider_config(state._grid['axis_tokens'])
            dropdowns = list(_species_dropdown_cfg(state._grid['species'],
                                                   state._grid['species_idx']))
            return ([html.Span(msg, style={'color': 'var(--text-muted)'}), True]
                    + slider_cfg + slice_cfg * 6 + dropdowns + simline_ui)
        return ([html.Span(msg, style={'color': 'var(--text-muted)'}), False]
                + _empty_param_slider_ui(hidden) + empty_slice * 6
                + [[], [], [], [], [], [], [], None] + simline_ui)

    try:
        grid = scan_directory(directory or '', recursive=bool(recursive))
    except Exception as exc:
        err = html.Span(f'\u2717  {exc}', style={'color': '#d62728', 'fontWeight': '600'})
        empty = _empty_param_slider_ui(hidden)
        return ([err, False] + empty + empty_slice * 6
                + [[], [], [], [], [], [], [], None] + [dash.no_update] * 12)

    slider_cfg, slice_cfg, _ = _ui_slider_config(grid['axis_tokens'])
    sp_opts, defaults, cq_opts, cq_val, cd_opts, cd_val, ie_cq_opts, ie_cq_val = _species_dropdown_cfg(
        grid['species'], grid['species_idx'])

    cube = ' \u00D7 '.join(
        f'{len(grid["axis_tokens"][p["key"]])} {p["name"].split()[0]}'
        for p in PARAM_DEFS if len(grid['axis_tokens'][p['key']]) > 1
    ) or 'single model'

    note = _scan_status_note(grid.get('n_from_hdf5', 0), grid.get('n_skipped', 0))
    cfg_note = ''
    if state._model_config_summary and not state._model_config_summary.get('error'):
        cfg_note = f'   \u2014   {state._model_config_summary["n_configs"]} JSON configs'
    int_note = ''
    if state._simline.get('from_hdf5'):
        int_note = (f'   \u2014   intensities for {len(state._simline["species"])} '
                    'species from HDF5')
        if state._simline.get('angles'):
            int_note += f' (viewing angles {", ".join(state._simline["angles"])}\u00B0)'
    status = html.Span([
        html.Span('Loaded', className='status-chip ok'),
        html.Code(grid['directory'], style={'marginLeft': '8px'}),
        html.Span(f'  {grid["n_files"]} models  —  grid: {cube}{note}{cfg_note}{int_note}',
                  className='kosma-muted',
                  style={'marginLeft': '10px'}),
    ])

    if state._simline.get('from_hdf5'):
        simline_ui = [(simline_state or 0) + 1] + _simline_species_ui(
            state._simline['species'], cur_species, cur_ie_species, cur_sp_species)
        simline_ui += _hdf5_angle_ui()
    else:
        simline_ui = [dash.no_update] * 12
    return ([status, True] + slider_cfg + slice_cfg * 6
            + [sp_opts, defaults, cq_opts, cq_val, cd_opts, cd_val, ie_cq_opts, ie_cq_val]
            + simline_ui)


_int_slice_fixed_label_outputs = [Output(f'int-slice-fixed-label-{p["id"]}', 'children')
                                  for p in SLICE_PLANES]
_int_slice_value_style_outputs = [Output(f'int-slice-label-{p["id"]}', 'style')
                                    for p in SLICE_PLANES]


_int_slice_panel_style_outputs = [Output(f'int-slice-panel-{p["id"]}', 'style') for p in SLICE_PLANES]
_int_contour_graph_style_outputs = [Output(f'plot-int-contour-{p["id"]}', 'style') for p in SLICE_PLANES]


@app.callback(
    [Output('int-slice-panels-wrap', 'style'),
     *_int_slice_panel_style_outputs,
     *_int_contour_graph_style_outputs],
    Input('simline-overlay-state', 'data'),
    Input('grid-loaded', 'data'),
    Input('simline-state', 'data'),
)
def update_int_slice_panels_layout(_simline_overlay_state, _loaded, _simline_state):
    if state._simline_overlay:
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
    [Output('int-rgb-panels-wrap', 'style'),
     *_int_rgb_panel_style_outputs,
     *_int_rgb_graph_style_outputs],
    Input('grid-loaded', 'data'),
    Input('simline-state', 'data'),
)
def update_int_rgb_panels_layout(_loaded, _simline_state):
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
    [Output('int-spag-panels-wrap', 'style'),
     *_int_spag_panel_style_outputs,
     *_int_spag_graph_style_outputs],
    Input('grid-loaded', 'data'),
    Input('simline-state', 'data'),
)
def update_int_spag_panels_layout(_loaded, _simline_state):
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
    Output('int-spaghetti-lines', 'options'),
    Input('simline-state', 'data'),
    Input('int-idef', 'value'),
)
def update_spaghetti_line_options(_simline_state, idef):
    if not state._simline:
        return []
    return _simline_line_key_options(idef or SIMLINE_DEFAULT_IDEF)


@app.callback(
    Output('int-spaghetti-contours', 'value'),
    Input('int-spaghetti-lines', 'value'),
    State('int-spaghetti-contours', 'value'),
    prevent_initial_call=True,
)
def seed_spaghetti_contours_from_lines(selected, current_text):
    """Append newly selected line keys into the intensity text box."""
    selected = list(selected or [])
    if not selected:
        raise PreventUpdate
    current = current_text or ''
    available = gf.list_simline_line_keys(
        state._simline, SIMLINE_DEFAULT_IDEF) if state._simline else []
    # Re-parse with whatever keys we can; idef-specific keys come from dropdown.
    existing = {
        e['name'] for e in _parse_spaghetti_contour_spec(current, available_keys=None)
    }
    # Also treat bare "Name =" lines without a value as present.
    for line in current.splitlines():
        m = re.match(r'^\s*(.+?)\s*[=:]\s*', line)
        if m:
            existing.add(m.group(1).strip())
    additions = []
    for name in selected:
        if name not in existing:
            additions.append(f'{name} = ')
            existing.add(name)
    if not additions:
        raise PreventUpdate
    prefix = current.rstrip()
    sep = '\n' if prefix else ''
    return prefix + sep + '\n'.join(additions)


def _hdf5_angle_ui():
    """[angle options, angle value, wrap style, int-idef, ie-int-idef] for HDF5 intensities."""
    angles = state._simline.get('angles') or ()
    hidden = {'display': 'none', 'minWidth': '160px', 'marginRight': '12px'}
    if not angles:
        return [[], None, hidden, dash.no_update, dash.no_update]
    opts = [{'label': f' {a}\u00B0', 'value': a} for a in angles]
    return [opts, state._simline['angle'], {**hidden, 'display': 'block'}, dash.no_update, dash.no_update]


@app.callback(
    Output('int-transition-rows', 'children'),
    Input('int-species', 'value'),
    Input('int-idef', 'value'),
    Input('simline-state', 'data'),
    State('int-transition', 'data'),
)
def build_int_transition_rows(species, idef, _state, current):
    """One labelled transition dropdown (+ Add all) per selected species."""
    if not state._simline:
        return []
    idef = idef or SIMLINE_DEFAULT_IDEF
    current = set(_as_str_list(current))
    rows = []
    for sp in _as_str_list(species):
        opts = [{'label': o['label'], 'value': f"{sp}||{o['value']}"}
                for o in _simline_transition_options(sp, idef)]
        kept = [o['value'] for o in opts if o['value'] in current]
        value = kept or ([opts[0]['value']] if opts else [])
        rows.append(html.Div([
            html.Label(f'{sp} transitions', style={**_CTRL_LABEL, 'minWidth': '140px',
                                                   'marginBottom': '0'}),
            dcc.Dropdown(id={'role': 'int-tr', 'sp': sp}, options=opts, value=value,
                         multi=True, placeholder='No transitions', style={
                             'fontSize': '13px', 'flex': '1', 'minWidth': '220px'}),
            html.Button('Add all', id={'role': 'int-tr-all', 'sp': sp}, n_clicks=0,
                        className='btn btn-primary btn-sm', style={'marginLeft': '8px'}),
        ], style={'display': 'flex', 'alignItems': 'center', 'gap': '8px',
                  'marginBottom': '6px'}))
    return rows


@app.callback(
    Output('int-transition', 'data'),
    Input({'role': 'int-tr', 'sp': ALL}, 'value'),
)
def collect_int_transitions(values):
    return [v for vals in values for v in (vals or [])]


@app.callback(
    Output({'role': 'int-tr', 'sp': MATCH}, 'value'),
    Input({'role': 'int-tr-all', 'sp': MATCH}, 'n_clicks'),
    State({'role': 'int-tr', 'sp': MATCH}, 'options'),
    prevent_initial_call=True,
)
def add_all_int_transitions(n_clicks, options):
    if not n_clicks or not options:
        raise PreventUpdate
    return [o['value'] for o in options]


@app.callback(
    _int_slice_label_outputs + _int_slice_fixed_label_outputs + _int_slice_value_style_outputs,
    _int_slice_slider_inputs
    + [Input('grid-loaded', 'data'), Input('simline-state', 'data')],
)
def update_int_slice_labels(*args_in):
    return _update_slice_label_bundle(list(args_in[:len(SLICE_PLANES)]))


@app.callback(
    _int_contour_outputs,
    [Input('int-species', 'value'),
     Input('int-idef', 'value'),
     Input('int-transition', 'data'),
     Input('int-zscale', 'value'),
     Input('simline-state', 'data'),
     Input('simline-overlay-state', 'data'),
     Input('int-shift-scan-direction', 'value'),
     Input('int-shift-match-rtol', 'value'),
     Input('int-interp-ny', 'value'),
     Input('int-interp-nx', 'value'),
     Input('int-interp-x-lim', 'value'),
     Input('int-interp-y-lim', 'value'),
     Input('int-interp-method', 'value'),
     Input('int-interp-clip', 'value'),
     Input('int-obs-boundary', 'value'),
     Input('int-extra-contours', 'value'),
     Input('int-extra-contour-color', 'value'),
     Input('plot-theme', 'value'),
     Input('grid-colorscale', 'value')]
    + _slider_value_inputs
    + _int_slice_slider_inputs,
    prevent_initial_call=True,
)
def update_intensity_contours(*args_in):
    n_sl = N_PARAMS
    n_int = len(_int_slice_slider_inputs)
    n_fixed = len(args_in) - n_sl - n_int
    slider_values = list(args_in[n_fixed:n_fixed + n_sl])
    slice_indices = list(args_in[n_fixed + n_sl:])
    (species, idef, transition, zscale, _state, _ov_state,
     shift_dir, shift_rtol,
     interp_ny, interp_nx, interp_x_lim, interp_y_lim,
     interp_method, interp_clip, obs_boundary, extra_contours, extra_contour_color,
     plot_theme, grid_colorscale) = args_in[:n_fixed]
    theme = _parse_plot_theme(plot_theme)
    colorscale = _parse_grid_colorscale(grid_colorscale)
    if (not state._grid or not state._simline or not _as_str_list(species)
            or not _as_str_list(transition)):
        p = placeholder_fig('Load grids and line intensities', theme=theme)
        return (p,) * len(SLICE_PLANES)
    icfg = _interp_config(interp_ny, interp_nx, interp_x_lim, interp_y_lim,
                          interp_method, interp_clip)
    return make_intensity_contour_plots(
        species, idef, transition, zscale or 'log', slice_indices,
        shift_rtol=_parse_shift_rtol(shift_rtol),
        shift_scan_direction=_parse_shift_scan_direction(shift_dir),
        interp_config=icfg,
        colorscale=colorscale, theme=theme,
        slider_values=slider_values,
        show_obs_boundary=bool(obs_boundary and 'show' in obs_boundary),
        extra_contour_levels=extra_contours,
        extra_contour_color=extra_contour_color,
    )


@app.callback(
    Output('int-species', 'value', allow_duplicate=True),
    Input('btn-int-all-species', 'n_clicks'),
    State('int-species', 'options'),
    prevent_initial_call=True,
)
def add_all_int_species(_n, options):
    vals = [o['value'] for o in (options or [])]
    if not vals:
        raise PreventUpdate
    return vals


@app.callback(
    Output('int-contour-extra-rows', 'children'),
    Input('int-species', 'value'),
    Input('int-transition', 'data'),
    Input('int-idef', 'value'),
    Input('simline-state', 'data'),
    Input('simline-overlay-state', 'data'),
    Input('grid-loaded', 'data'),
    State('int-zscale', 'value'),
    State('int-shift-scan-direction', 'value'),
    State('int-shift-match-rtol', 'value'),
    State('int-interp-ny', 'value'),
    State('int-interp-nx', 'value'),
    State('int-interp-x-lim', 'value'),
    State('int-interp-y-lim', 'value'),
    State('int-interp-method', 'value'),
    State('int-interp-clip', 'value'),
    State('int-obs-boundary', 'value'),
    State('int-extra-contours', 'value'),
    State('int-extra-contour-color', 'value'),
    State('plot-theme', 'value'),
    State('grid-colorscale', 'value'),
    *[State(f'slider-{d}', 'value') for d in range(N_PARAMS)],
    *[State(f'int-slice-slider-{p["id"]}', 'value') for p in SLICE_PLANES],
    State({'role': 'int-extra-slider', 'sp': ALL, 'tidx': ALL, 'plane': ALL}, 'id'),
    State({'role': 'int-extra-slider', 'sp': ALL, 'tidx': ALL, 'plane': ALL}, 'value'),
)
def build_int_contour_extra_rows(species, transition, idef, _state, _ov_state, _loaded,
                                 zscale, shift_dir, shift_rtol,
                                 interp_ny, interp_nx, interp_x_lim, interp_y_lim,
                                 interp_method, interp_clip, obs_boundary, extra_contours,
                                 extra_contour_color, plot_theme, grid_colorscale,
                                 *rest):
    combos = _intensity_map_combos(species, transition, idef)[1:]
    if not combos:
        return []
    n_sl = N_PARAMS
    n_planes = len(SLICE_PLANES)
    slider_values = list(rest[:n_sl])
    slice_indices = list(rest[n_sl:n_sl + n_planes])
    saved = _saved_extra_slices(rest[n_sl + n_planes], rest[n_sl + n_planes + 1])
    full_width = bool(state._simline_overlay)
    plane_ids = _active_slice_plane_ids()
    seed = _slice_seed_by_plane(slice_indices)
    rows = []
    for sp, tidx in combos:
        idents = [
            {'role': 'int-contour-extra', 'sp': sp, 'tidx': str(tidx),
             'plane': pid}
            for pid in plane_ids
        ]
        sl_idxs = [_extra_panel_slice_idx(ident, seed, saved) for ident in idents]
        figs = _int_contour_extra_figures(
            idents, idef, zscale, shift_dir, shift_rtol,
            interp_ny, interp_nx, interp_x_lim, interp_y_lim,
            interp_method, interp_clip, obs_boundary, extra_contours,
            extra_contour_color, plot_theme, grid_colorscale,
            slider_values, sl_idxs,
        )
        rows.append(html.Div([
            _extra_slice_caption(_intensity_combo_caption(sp, tidx, idef)),
            _extra_slice_graph_row(
                idents, full_width=full_width, figures=figs, slice_indices=sl_idxs,
                slider_role='int-extra-slider',
                label_role='int-extra-label',
                fixed_role='int-extra-fixed',
            ),
        ]))
    return rows


@app.callback(
    Output({'role': 'int-contour-extra', 'sp': MATCH, 'tidx': MATCH, 'plane': MATCH}, 'figure'),
    Output({'role': 'int-extra-label', 'sp': MATCH, 'tidx': MATCH, 'plane': MATCH}, 'children'),
    Output({'role': 'int-extra-label', 'sp': MATCH, 'tidx': MATCH, 'plane': MATCH}, 'style'),
    Output({'role': 'int-extra-fixed', 'sp': MATCH, 'tidx': MATCH, 'plane': MATCH}, 'children'),
    Input({'role': 'int-extra-slider', 'sp': MATCH, 'tidx': MATCH, 'plane': MATCH}, 'value'),
    Input('int-idef', 'value'),
    Input('int-zscale', 'value'),
    Input('simline-state', 'data'),
    Input('simline-overlay-state', 'data'),
    Input('int-shift-scan-direction', 'value'),
    Input('int-shift-match-rtol', 'value'),
    Input('int-interp-ny', 'value'),
    Input('int-interp-nx', 'value'),
    Input('int-interp-x-lim', 'value'),
    Input('int-interp-y-lim', 'value'),
    Input('int-interp-method', 'value'),
    Input('int-interp-clip', 'value'),
    Input('int-obs-boundary', 'value'),
    Input('int-extra-contours', 'value'),
    Input('int-extra-contour-color', 'value'),
    Input('plot-theme', 'value'),
    Input('grid-colorscale', 'value'),
    *_slider_value_inputs,
    prevent_initial_call=True,
)
def update_one_int_contour_extra(slice_idx, idef, zscale, _state, _ov_state,
                                 shift_dir, shift_rtol, interp_ny, interp_nx,
                                 interp_x_lim, interp_y_lim, interp_method, interp_clip,
                                 obs_boundary, extra_contours, extra_contour_color,
                                 plot_theme, grid_colorscale, *slider_values):
    ident = _match_output_id()
    figs = _int_contour_extra_figures(
        [ident], idef, zscale, shift_dir, shift_rtol,
        interp_ny, interp_nx, interp_x_lim, interp_y_lim,
        interp_method, interp_clip, obs_boundary, extra_contours,
        extra_contour_color, plot_theme, grid_colorscale,
        list(slider_values), [slice_idx],
    )
    plane = _plane_by_slot(ident['plane'])
    fixed, val, style = _slice_axis_ui(plane, slice_idx)
    return figs[0], val, style, fixed


@app.callback(
    Output('int-ratio-selector', 'options'),
    Output('int-ratio-selector', 'value'),
    Output('int-ratio-hint', 'children'),
    Input('int-species', 'value'),
    Input('int-transition', 'data'),
    Input('int-idef', 'value'),
    State('int-ratio-selector', 'value'),
)
def update_int_ratio_selector(species, transition, idef, current):
    return _int_ratio_dropdown(species, transition, idef, current)


@app.callback(
    Output('int-ratio-selector', 'value', allow_duplicate=True),
    Input('btn-int-all-ratios', 'n_clicks'),
    State('int-ratio-selector', 'options'),
    prevent_initial_call=True,
)
def add_all_int_ratios(_n, options):
    vals = [o['value'] for o in (options or [])]
    if not vals:
        raise PreventUpdate
    return vals


@app.callback(
    Output('int-ratio-rows', 'children'),
    Input('int-ratio-selector', 'value'),
    Input('simline-state', 'data'),
    Input('simline-overlay-state', 'data'),
    Input('grid-loaded', 'data'),
    State('int-idef', 'value'),
    State('int-species', 'value'),
    State('int-transition', 'data'),
    State('int-zscale', 'value'),
    State('int-shift-scan-direction', 'value'),
    State('int-shift-match-rtol', 'value'),
    State('int-interp-ny', 'value'),
    State('int-interp-nx', 'value'),
    State('int-interp-x-lim', 'value'),
    State('int-interp-y-lim', 'value'),
    State('int-interp-method', 'value'),
    State('int-interp-clip', 'value'),
    State('plot-theme', 'value'),
    State('grid-colorscale', 'value'),
    *[State(f'slider-{d}', 'value') for d in range(N_PARAMS)],
    *[State(f'int-slice-slider-{p["id"]}', 'value') for p in SLICE_PLANES],
    State({'role': 'int-ratio-slider', 'pair': ALL, 'plane': ALL}, 'id'),
    State({'role': 'int-ratio-slider', 'pair': ALL, 'plane': ALL}, 'value'),
)
def build_int_ratio_rows(pairs, _state, _ov_state, _loaded,
                         idef, species, transition, zscale, shift_dir, shift_rtol,
                         interp_ny, interp_nx, interp_x_lim, interp_y_lim,
                         interp_method, interp_clip, plot_theme, grid_colorscale,
                         *rest):
    selected = _as_str_list(pairs)
    if not selected:
        return []
    n_sl = N_PARAMS
    n_planes = len(SLICE_PLANES)
    slider_values = list(rest[:n_sl])
    slice_indices = list(rest[n_sl:n_sl + n_planes])
    saved = _saved_extra_slices(rest[n_sl + n_planes], rest[n_sl + n_planes + 1])
    full_width = bool(state._simline_overlay)
    plane_ids = _active_slice_plane_ids()
    seed = _slice_seed_by_plane(slice_indices)
    rows = []
    for pair in selected:
        idents = [
            {'role': 'int-ratio', 'pair': pair, 'plane': pid}
            for pid in plane_ids
        ]
        sl_idxs = [_extra_panel_slice_idx(ident, seed, saved) for ident in idents]
        figs = _int_ratio_figures(
            idents, idef, zscale, shift_dir, shift_rtol,
            interp_ny, interp_nx, interp_x_lim, interp_y_lim,
            interp_method, interp_clip, plot_theme, grid_colorscale,
            slider_values, sl_idxs, species, transition,
        )
        rows.append(html.Div([
            _extra_slice_caption(_int_ratio_caption(pair)),
            _extra_slice_graph_row(
                idents, full_width=full_width, figures=figs, slice_indices=sl_idxs,
                slider_role='int-ratio-slider',
                label_role='int-ratio-label',
                fixed_role='int-ratio-fixed',
            ),
        ]))
    return rows


@app.callback(
    Output({'role': 'int-ratio', 'pair': MATCH, 'plane': MATCH}, 'figure'),
    Output({'role': 'int-ratio-label', 'pair': MATCH, 'plane': MATCH}, 'children'),
    Output({'role': 'int-ratio-label', 'pair': MATCH, 'plane': MATCH}, 'style'),
    Output({'role': 'int-ratio-fixed', 'pair': MATCH, 'plane': MATCH}, 'children'),
    Input({'role': 'int-ratio-slider', 'pair': MATCH, 'plane': MATCH}, 'value'),
    Input('int-idef', 'value'),
    Input('int-zscale', 'value'),
    Input('simline-state', 'data'),
    Input('simline-overlay-state', 'data'),
    Input('int-shift-scan-direction', 'value'),
    Input('int-shift-match-rtol', 'value'),
    Input('int-interp-ny', 'value'),
    Input('int-interp-nx', 'value'),
    Input('int-interp-x-lim', 'value'),
    Input('int-interp-y-lim', 'value'),
    Input('int-interp-method', 'value'),
    Input('int-interp-clip', 'value'),
    Input('plot-theme', 'value'),
    Input('grid-colorscale', 'value'),
    *_slider_value_inputs,
    State('int-species', 'value'),
    State('int-transition', 'data'),
    prevent_initial_call=True,
)
def update_one_int_ratio(slice_idx, idef, zscale, _state, _ov_state,
                         shift_dir, shift_rtol, interp_ny, interp_nx,
                         interp_x_lim, interp_y_lim, interp_method, interp_clip,
                         plot_theme, grid_colorscale, *rest):
    slider_values = list(rest[:N_PARAMS])
    species = rest[N_PARAMS] if len(rest) > N_PARAMS else None
    transition = rest[N_PARAMS + 1] if len(rest) > N_PARAMS + 1 else None
    ident = _match_output_id()
    figs = _int_ratio_figures(
        [ident], idef, zscale, shift_dir, shift_rtol,
        interp_ny, interp_nx, interp_x_lim, interp_y_lim,
        interp_method, interp_clip, plot_theme, grid_colorscale,
        slider_values, [slice_idx], species, transition,
    )
    plane = _plane_by_slot(ident['plane'])
    fixed, val, style = _slice_axis_ui(plane, slice_idx)
    return figs[0], val, style, fixed


@app.callback(
    list(_int_spag_outputs) + list(_int_spag_chi2_outputs) + [Output('int-spaghetti-status', 'children')],
    [Input('int-spaghetti-contours', 'value'),
     Input('int-spaghetti-options', 'value'),
     Input('int-idef', 'value'),
     Input('simline-state', 'data'),
     Input('grid-loaded', 'data'),
     Input('int-interp-ny', 'value'),
     Input('int-interp-nx', 'value'),
     Input('int-interp-x-lim', 'value'),
     Input('int-interp-y-lim', 'value'),
     Input('int-interp-method', 'value'),
     Input('int-interp-clip', 'value'),
     Input('plot-theme', 'value')]
    + _slider_value_inputs
    + _int_spag_slice_slider_inputs,
    prevent_initial_call=True,
)
def update_spaghetti_plots(*args_in):
    n_sl = N_PARAMS
    n_sp = len(_int_spag_slice_slider_inputs)
    n_fixed = len(args_in) - n_sl - n_sp
    slider_values = list(args_in[n_fixed:n_fixed + n_sl])
    slice_indices = list(args_in[n_fixed + n_sl:])
    (contour_text, options, idef, _state, _loaded,
     interp_ny, interp_nx, interp_x_lim, interp_y_lim,
     interp_method, interp_clip, plot_theme) = args_in[:n_fixed]
    theme = _parse_plot_theme(plot_theme)
    options = options or []
    n_planes = len(SLICE_PLANES)
    if not state._grid or not state._simline:
        p = placeholder_fig('Load grids and line intensities', theme=theme)
        return (p,) * n_planes + (p,) * n_planes + (
            _spaghetti_status_children(None, theme=theme),
        )
    icfg = _interp_config(interp_ny, interp_nx, interp_x_lim, interp_y_lim,
                          interp_method, interp_clip)
    spaghetti_figs, chi2_figs, chi2_info = make_spaghetti_plots(
        contour_text, idef or SIMLINE_DEFAULT_IDEF, slice_indices,
        interp_config=icfg, theme=theme, slider_values=slider_values,
        show_error_bands=('bands' in options),
        mark_closest=('chi2' in options),
    )
    return tuple(spaghetti_figs) + tuple(chi2_figs) + (_spaghetti_status_children(chi2_info, theme=theme),)


@app.callback(
    _int_rgb_outputs,
    [Input('int-rgb-sp0', 'value'),
     Input('int-rgb-sp1', 'value'),
     Input('int-rgb-sp2', 'value'),
     Input('int-rgb-cf0', 'value'),
     Input('int-rgb-cf1', 'value'),
     Input('int-rgb-cf2', 'value'),
     Input('int-idef', 'value'),
     Input('int-rgb-transitions', 'value'),
     Input('simline-state', 'data'),
     Input('grid-loaded', 'data'),
     Input('int-interp-ny', 'value'),
     Input('int-interp-nx', 'value'),
     Input('int-interp-x-lim', 'value'),
     Input('int-interp-y-lim', 'value'),
     Input('int-interp-method', 'value'),
     Input('int-interp-clip', 'value'),
     Input('plot-theme', 'value')]
    + _slider_value_inputs
    + _int_rgb_slice_slider_inputs,
    prevent_initial_call=True,
)
def update_intensity_rgb_plots(*args_in):
    n_sl = N_PARAMS
    n_int = len(_int_rgb_slice_slider_inputs)
    n_fixed = len(args_in) - n_sl - n_int
    slider_values = list(args_in[n_fixed:n_fixed + n_sl])
    slice_indices = list(args_in[n_fixed + n_sl:])
    (line0, line1, line2, cf0, cf1, cf2, idef, transitions, _state, _loaded,
     interp_ny, interp_nx, interp_x_lim, interp_y_lim,
     interp_method, interp_clip, plot_theme) = args_in[:n_fixed]
    theme = _parse_plot_theme(plot_theme)
    if not state._grid or not state._simline:
        p = placeholder_fig('Load grids and line intensities', theme=theme)
        return (p,) * len(SLICE_PLANES)
    icfg = _interp_config(interp_ny, interp_nx, interp_x_lim, interp_y_lim,
                          interp_method, interp_clip)
    return make_intensity_rgb_plots(
        [line0, line1, line2], idef, transitions or [], slice_indices,
        interp_config=icfg, theme=theme, slider_values=slider_values,
        conv_factors=_parse_rgb_conv_factors(cf0, cf1, cf2),
    )


@app.callback(
    Output('plot-int-spectrum', 'figure'),
    _slider_value_inputs
    + _int_slice_slider_inputs
    + [Input('int-species', 'value'),
       Input('int-idef', 'value'),
       Input('simline-state', 'data'),
       Input('grid-loaded', 'data'),
       Input('plot-theme', 'value')],
    prevent_initial_call=True,
)
def update_intensity_spectrum(*args_in):
    n_int = len(_int_slice_slider_inputs)
    values = list(args_in[:N_PARAMS])
    int_slices = list(args_in[N_PARAMS:N_PARAMS + n_int])
    species, idef, _state, _loaded, plot_theme = args_in[N_PARAMS + n_int:]
    return fig_intensity_spectrum(
        values, species, idef,
        theme=_parse_plot_theme(plot_theme),
        int_slice_indices=int_slices,
    )


@app.callback(
    Output('int-co-alpha-fig', 'figure'),
    Output('int-co-alpha-table', 'children'),
    Input('int-co-alpha-btn', 'n_clicks'),
    State('int-idef', 'value'),
    State('plot-theme', 'value'),
    prevent_initial_call=True,
)
def render_co_alpha(_n, idef, theme):
    idef = idef if idef in ('jtemp', 'jerg') else 'jtemp'
    lines = {j: [] for j in ac.CO_FREQ_GHZ}
    models = []
    for (key, species, i), path in ((state._simline or {}).get('files') or {}).items():
        if species != 'CO' or i != idef:
            continue
        rows = read_smli_file(path)
        for j, f in ac.CO_FREQ_GHZ.items():
            hit = [r['intensity'] for r in rows if abs(r['frequency'] - f) < 0.5]
            lines[j].append(hit[0] if hit else np.nan)
        models.append({p['key']: _physical_param_value(p['key'], key[k], filepath=path)
                       for k, p in enumerate(PARAM_DEFS) if k < len(key)})
    if not models:
        return ac.empty_fig('Load a grid with CO line intensities first.', theme), html.P('—', className='kosma-muted')
    alpha = ac.co_alpha(lines, idef)
    counts = ac.co_alpha_classes(alpha)
    if not sum(counts.values()):
        return (ac.empty_fig('No model has all six CO lines (5-4, 6-5, 7-6, 11-10, 12-11, 13-12).',
                             theme), html.P('—', className='kosma-muted'))
    df = pd.DataFrame(models).assign(alpha=alpha, cls=ac.co_alpha_class(alpha))
    df = df[df['cls'] != ''].sort_values('alpha')  # class is monotonic in alpha
    cols = [('cls', 'Class', ''), ('alpha', 'α', 'score')] + [
        (p['key'], f"{p['name']} [{p['unit']}]" if p['unit'] else p['name'], 'phys')
        for p in PARAM_DEFS if p['key'] in df.columns]
    return ac.fig_co_alpha_classes(counts, theme=theme), _probe_table(
        df.to_dict('records'), cols, max_rows=5000)
