"""Callbacks and helpers shared by several tabs (grid loading, sliders, theme,
slice planes, stores).
"""
import os

import numpy as np
import dash
from dash import dcc, html, Input, Output, State
from dash.exceptions import PreventUpdate
import plotly.graph_objects as go

from prisma.core import grid_fit as gf
from prisma import plot_style as ps
from prisma.core import map_fit_extras as mfe
from prisma.core import ice_composition as ic
from prisma.shell import update_check as uc
from prisma import state
from prisma.constants import (
    CONTOUR_DEFAULT_QUANTITY, CONTOUR_DIAGNOSTICS, DEFAULT_CUSTOM, N_PARAMS, PARAM_DEFS,
    PROBE_TYPICAL_SPECIES, SIMLINE_DEFAULT_IDEF, SIMLINE_DEFAULT_SPECIES, SLICE_PLANES
)
from prisma.core.axes import _parse_plot_theme, _theme_colors
from prisma.core.grid_access import (
    _chem_sample_path, _grid_has_hdf5, _plane_by_slot, _plane_title_plain, _simline_sample_path,
    _tokens_from_values, active_slice_planes, chem_file, current_file, tot_col_dens_hdf5_key
)
from prisma.core.labels import (
    _atten_disp, _format_phys_number, _param_token_disp, _physical_param_value, build_marks
)
from prisma.core.grid_stats import _DISTINCT_PALETTE
from prisma.core.slice_grids import (
    _as_str_list, _axis_label_contour, _axis_plot_coords, _param_def, _slice_token_from_index,
    build_slice_grids_for_quantities
)
from prisma.ui.styles import (
    _CTRL_LABEL, _GRAPH_CFG, _SLICE_GRAPH_CFG, _SLICE_GRAPH_STYLE, _SLICE_GRAPH_STYLE_FULL,
    _SLICE_PANEL_ROW, _SLICE_PANEL_ROW_FULL, _SLICE_PANELS_COL_STYLE, _SLICE_PANELS_ROW_STYLE
)
from prisma.ui.figures.base import _apply_title_box, _axis_style, _base_layout, placeholder_fig
from prisma.ui.app_instance import app
from prisma.ui.file_dialogs import (
    _native_pick_file, _native_pick_folder, _PATH_BROWSE, _resolve_browse_path
)


_rgb_slice_slider_inputs = [Input(f'rgb-slice-slider-{p["id"]}', 'value') for p in SLICE_PLANES]


_int_rgb_slice_slider_inputs = [
    Input(f'int-rgb-slice-slider-{p["id"]}', 'value') for p in SLICE_PLANES
]


_int_spag_slice_slider_inputs = [
    Input(f'int-spag-slice-slider-{p["id"]}', 'value') for p in SLICE_PLANES
]


def _contour_quantity_options(species):
    opts = [{'label': lb, 'value': v} for v, lb in CONTOUR_DIAGNOSTICS]
    opts += [{'label': f'X({s})', 'value': f'species:{s}'} for s in species]
    return opts


def _contour_cdens_options(species):
    return [{'label': f'N({s})', 'value': f'cdens:{s}'}
            for s in species if tot_col_dens_hdf5_key(s) in state._field_map]


def _default_contour_quantity(species_idx):
    if 'CO' in species_idx:
        return CONTOUR_DEFAULT_QUANTITY
    if species_idx:
        return f'species:{next(iter(species_idx))}'
    return 'tgas'


def _species_dropdown_cfg(species, species_idx):
    sp_opts = [{'label': s, 'value': s} for s in species]
    defaults = [s for s in DEFAULT_CUSTOM if s in species_idx][:3]
    cq_opts = _contour_quantity_options(species)
    cq_val = _default_contour_quantity(species_idx)
    cd_opts = _contour_cdens_options(species)
    return (sp_opts, defaults, cq_opts, [cq_val] if cq_val else [],
            cd_opts, [], list(cq_opts), cq_val)


def _active_slice_plane_ids():
    planes = [p for p in active_slice_planes() if p.get('active')]
    return [p['id'] for p in planes] or [p['id'] for p in SLICE_PLANES]


def _extra_slice_caption(text):
    return html.Div(text, style={
        'fontSize': '12px', 'fontWeight': '600', 'opacity': 0.88,
        'margin': '12px 0 4px', 'textAlign': 'center',
    })


def _match_output_id():
    """Pattern-matching component id of the first Output of this callback."""
    out = dash.callback_context.outputs_list[0]
    if isinstance(out, list):
        out = out[0]
    return out['id']


def _ratio_pair_value(num, den):
    return f'{num}||{den}'


def _ratio_pair_parts(value):
    text = str(value or '')
    if '||' in text:
        num, den = text.split('||', 1)
        return num, den
    if '/' in text:
        return text.split('/', 1)
    return text, ''


def _divided_slice_grid(num_grid, den_grid):
    if num_grid is None or den_grid is None:
        return None
    x_phys, y_phys, zn, xdef, ydef = num_grid
    _, _, zd, _, _ = den_grid
    if zn.shape != zd.shape:
        return None
    z_ratio = mfe.divide_ratio_grids(zn, zd)
    return x_phys, y_phys, z_ratio, xdef, ydef


def _pattern_role(ident, role):
    out = dict(ident)
    out['role'] = role
    return out


def _extra_slice_key(ident):
    return (ident.get('qty'), ident.get('sp'), ident.get('tidx'),
            ident.get('pair'), ident.get('plane'))


def _saved_extra_slices(ids, values):
    saved = {}
    for ident, val in zip(ids or [], values or []):
        if ident:
            saved[_extra_slice_key(ident)] = val
    return saved


def _slice_seed_by_plane(slice_indices):
    return {
        p['id']: (slice_indices[i] if i < len(slice_indices) else 0)
        for i, p in enumerate(SLICE_PLANES)
    }


def _extra_panel_slice_idx(ident, seed_by_plane, saved):
    key = _extra_slice_key(ident)
    if key in saved:
        return saved[key]
    return seed_by_plane.get(ident.get('plane'), 0)


def _extra_slice_slider_props(plane_id, value=None):
    plane = _plane_by_slot(plane_id)
    if not state._grid or not plane.get('active') or not plane.get('slice'):
        return dict(min=0, max=1, step=1, value=0, marks={},
                    tooltip={'placement': 'top', 'always_visible': False})
    sdef = _param_def(plane['slice'])
    tokens = state._grid['axis_tokens'][plane['slice']]
    n = len(tokens)
    vmax = max(n - 1, 0)
    try:
        ival = int(value) if value is not None else n // 2
    except (TypeError, ValueError):
        ival = n // 2
    ival = min(max(ival, 0), vmax)
    return dict(
        min=0, max=vmax, step=1, value=ival,
        marks=build_marks(sdef, state._grid['axis_tokens']),
        tooltip={'placement': 'top', 'always_visible': False},
    )


def _extra_slice_graph_row(idents, full_width=False, figures=None, slice_indices=None,
                           slider_role='grid-extra-slider',
                           label_role='grid-extra-label',
                           fixed_role='grid-extra-fixed'):
    """One row of extra slice panels, each with its own third-axis slider."""
    wrap = _SLICE_PANELS_COL_STYLE if full_width else {
        **_SLICE_PANELS_ROW_STYLE, 'marginTop': '4px',
    }
    panel = _SLICE_PANEL_ROW_FULL if full_width else _SLICE_PANEL_ROW
    gstyle = _SLICE_GRAPH_STYLE_FULL if full_width else _SLICE_GRAPH_STYLE
    if not figures or len(figures) != len(idents):
        figures = [placeholder_fig() for _ in idents]
    if not slice_indices or len(slice_indices) != len(idents):
        slice_indices = [0] * len(idents)
    children = []
    for ident, fig, sl_idx in zip(idents, figures, slice_indices):
        props = _extra_slice_slider_props(ident['plane'], sl_idx)
        fixed, val, style = _slice_axis_ui(_plane_by_slot(ident['plane']), props['value'])
        children.append(html.Div([
            html.Div([
                html.Label(fixed, id=_pattern_role(ident, fixed_role),
                           style={**_CTRL_LABEL, 'fontSize': '12px'}),
                dcc.Slider(id=_pattern_role(ident, slider_role), **props),
                html.Div(val, id=_pattern_role(ident, label_role), style=style),
            ], style={'padding': '0 4px 8px'}),
            dcc.Graph(
                id=ident,
                figure=fig,
                config=_SLICE_GRAPH_CFG,
                style=gstyle,
            ),
        ], style=panel))
    return html.Div(children, style=wrap)


def _slice_index_for_plane(plane_id, slice_indices):
    for i, p in enumerate(SLICE_PLANES):
        if p['id'] == plane_id and i < len(slice_indices):
            return slice_indices[i]
    return 0


def fig_ice_composition(plane, slice_idx, theme):
    """Ice composition of one slice plane: dominant-ice map + slice-mean shares.

    Uses native grid points (no interpolation: the dominant species is
    categorical). Fractions f_i = X_i / Σ_J X_J from ``ice_composition``.
    """
    if not plane.get('active'):
        return None
    ices = ic.ice_species(state._grid.get('species', []))
    token = _slice_token_from_index(plane, slice_idx)
    grids = build_slice_grids_for_quantities(plane, token, [f'species:{s}' for s in ices])
    if not grids or any(g is None for g in grids.values()):
        return None
    xp, yp, _z, xdef, ydef = next(iter(grids.values()))
    names, frac, _total = ic.ice_fractions({s: grids[f'species:{s}'][2] for s in ices})
    mean = ic.slice_mean_fractions(frac)
    if not np.any(np.isfinite(mean)):
        return None
    t = _theme_colors(theme)
    order = np.argsort(-np.nan_to_num(mean, nan=-1.0))
    dom = ic.dominant_ice(frac)
    dom_set = [i for i in order if np.any(dom == i)]
    color = {i: _DISTINCT_PALETTE[k % len(_DISTINCT_PALETTE)] for k, i in enumerate(dom_set)}
    sdef = _param_def(plane['slice'])
    unit = f' {sdef["unit"]}' if sdef['unit'] else ''
    where = f'{_plane_title_plain(plane["x"], plane["y"])} · {sdef["name"]} = ' \
            f'{_param_token_disp(sdef, token)}{unit}'

    # Dominant-ice map: z = position in dom_set, discrete colour per species.
    pos = {i: k for k, i in enumerate(dom_set)}
    zc = np.vectorize(lambda i: pos.get(i, np.nan), otypes=[float])(dom)
    top3 = np.argsort(-np.nan_to_num(frac, nan=-1.0), axis=0)[:3]
    hover = np.empty(dom.shape, dtype=object)
    for iy, ix in np.ndindex(dom.shape):
        hover[iy, ix] = '<br>'.join(
            f'{names[j]}: {100 * frac[j, iy, ix]:.3g}%' for j in top3[:, iy, ix]
        ) if dom[iy, ix] >= 0 else 'no model'
    n_c = max(len(dom_set), 1)
    cscale = []
    for k, i in enumerate(dom_set):
        cscale += [[k / n_c, color[i]], [(k + 1) / n_c, color[i]]]
    fmap = go.Figure(go.Heatmap(
        x=_axis_plot_coords(xp, xdef), y=_axis_plot_coords(yp, ydef), z=zc,
        zmin=-0.5, zmax=n_c - 0.5, colorscale=cscale or [[0, t['grid']], [1, t['grid']]],
        showscale=False, text=np.vectorize(
            lambda i: names[i] if i >= 0 else '', otypes=[object])(dom),
        texttemplate='%{text}', textfont=dict(size=10, color='white'),
        customdata=hover, hovertemplate='%{customdata}<extra></extra>', xgap=1, ygap=1,
    ))
    fmap.update_layout(**_base_layout(theme))
    fmap.update_layout(height=420, margin=dict(l=70, r=20, t=70, b=54))
    fmap.update_xaxes(**_axis_style(theme), title_text=_axis_label_contour(xdef),
                      title_font=ps.axis_title_font(t['font']))
    fmap.update_yaxes(**_axis_style(theme), title_text=_axis_label_contour(ydef),
                      title_font=ps.axis_title_font(t['font']))
    _apply_title_box(fmap, f'Dominant ice · {where}', theme)

    # Slice-mean share of every ice species, largest on top (log x keeps traces visible).
    keep = [i for i in order if np.isfinite(mean[i]) and mean[i] > 0]
    fbar = go.Figure(go.Bar(
        y=[names[i] for i in keep], x=[mean[i] for i in keep], orientation='h',
        marker_color=[color.get(i, t['axis_line']) for i in keep],
        text=[f'{100 * mean[i]:.3g}%' for i in keep], textposition='outside',
        cliponaxis=False, hovertemplate='%{y}: %{x:.3e}<extra></extra>',
    ))
    fbar.update_layout(**_base_layout(theme))
    fbar.update_layout(height=max(420, 17 * len(keep) + 130),
                       margin=dict(l=90, r=60, t=70, b=54))
    fbar.update_xaxes(**_axis_style(theme), type='log',
                      title_text='mean f = X<sub>i</sub> / Σ X<sub>ice</sub>',
                      title_font=ps.axis_title_font(t['font']))
    fbar.update_yaxes(**_axis_style(theme), autorange='reversed', dtick=1)
    _apply_title_box(fbar, f'Ice share (slice mean) · {where}', theme)
    return fmap, fbar


def _slider_wrap_styles():
    hidden = {'display': 'none', 'flex': '1 1 240px', 'minWidth': '210px',
              'marginRight': '24px', 'marginBottom': '8px'}
    shown = {**hidden, 'display': 'block'}
    return hidden, shown


def _ui_slider_config(axis_tokens):
    """Build Dash slider outputs from an ``axis_tokens`` dict."""
    hidden, shown = _slider_wrap_styles()
    slider_cfg = []
    for d, p in enumerate(PARAM_DEFS):
        tokens = axis_tokens[p['key']]
        n = len(tokens)
        varies = n > 1
        marks = build_marks(p, axis_tokens)
        value = n // 2
        slider_cfg += [max(n - 1, 0), marks, value, (shown if varies else hidden)]

    slice_cfg = []
    for plane in active_slice_planes():
        if plane.get('active') and plane.get('slice'):
            sdef = _param_def(plane['slice'])
            tokens = axis_tokens[plane['slice']]
            n = len(tokens)
            slice_cfg += [max(n - 1, 0), build_marks(sdef, axis_tokens), n // 2]
        else:
            slice_cfg += [1, {}, 0]
    return slider_cfg, slice_cfg, hidden


def _empty_param_slider_ui(hidden):
    empty = []
    for _ in range(N_PARAMS):
        empty += [1, {}, 0, hidden]
    return empty


def _empty_slice_slider_ui():
    empty = []
    for _ in SLICE_PLANES:
        empty += [1, {}, 0]
    return empty


def _interleave_slice_tab_cfgs(slice_cfg, n_tabs=6):
    """Match ``_grid_sync_outputs``: per plane, one (max, marks, value) block per tab.

    Tabs: contour slice, intensity slice, IE slice, grid RGB, intensity RGB,
    intensity spaghetti.
    ``handle_load`` uses grouped outputs (all of tab A, then B, …), so it can
    pass ``slice_cfg`` six times.  SIMLINE bootstrap uses interleaved outputs.
    """
    out = []
    for i in range(len(SLICE_PLANES)):
        plane = slice_cfg[i * 3:(i + 1) * 3]
        out += plane * n_tabs
    return out


_grid_sync_outputs = [Output('grid-loaded', 'data', allow_duplicate=True)]
for d in range(N_PARAMS):
    _grid_sync_outputs += [
        Output(f'slider-{d}', 'max', allow_duplicate=True),
        Output(f'slider-{d}', 'marks', allow_duplicate=True),
        Output(f'slider-{d}', 'value', allow_duplicate=True),
        Output({'role': 'slider-wrap', 'idx': d}, 'style', allow_duplicate=True),
    ]
for plane in SLICE_PLANES:
    pid = plane['id']
    _grid_sync_outputs += [
        Output(f'slice-slider-{pid}', 'max', allow_duplicate=True),
        Output(f'slice-slider-{pid}', 'marks', allow_duplicate=True),
        Output(f'slice-slider-{pid}', 'value', allow_duplicate=True),
        Output(f'int-slice-slider-{pid}', 'max', allow_duplicate=True),
        Output(f'int-slice-slider-{pid}', 'marks', allow_duplicate=True),
        Output(f'int-slice-slider-{pid}', 'value', allow_duplicate=True),
        Output(f'ie-slice-slider-{pid}', 'max', allow_duplicate=True),
        Output(f'ie-slice-slider-{pid}', 'marks', allow_duplicate=True),
        Output(f'ie-slice-slider-{pid}', 'value', allow_duplicate=True),
        Output(f'rgb-slice-slider-{pid}', 'max', allow_duplicate=True),
        Output(f'rgb-slice-slider-{pid}', 'marks', allow_duplicate=True),
        Output(f'rgb-slice-slider-{pid}', 'value', allow_duplicate=True),
        Output(f'int-rgb-slice-slider-{pid}', 'max', allow_duplicate=True),
        Output(f'int-rgb-slice-slider-{pid}', 'marks', allow_duplicate=True),
        Output(f'int-rgb-slice-slider-{pid}', 'value', allow_duplicate=True),
        Output(f'int-spag-slice-slider-{pid}', 'max', allow_duplicate=True),
        Output(f'int-spag-slice-slider-{pid}', 'marks', allow_duplicate=True),
        Output(f'int-spag-slice-slider-{pid}', 'value', allow_duplicate=True),
    ]
_grid_sync_outputs += [
    Output('species-selector', 'options', allow_duplicate=True),
    Output('species-selector', 'value', allow_duplicate=True),
    Output('contour-quantity', 'options', allow_duplicate=True),
    Output('contour-quantity', 'value', allow_duplicate=True),
    Output('contour-cdens', 'options', allow_duplicate=True),
    Output('contour-cdens', 'value', allow_duplicate=True),
    Output('ie-quantity', 'options', allow_duplicate=True),
    Output('ie-quantity', 'value', allow_duplicate=True),
]
_N_GRID_SYNC = len(_grid_sync_outputs)


def _empty_grid_sync(loaded=False):
    hidden, _ = _slider_wrap_styles()
    empty = _empty_param_slider_ui(hidden)
    empty_slice = _empty_slice_slider_ui()
    empty_dropdowns = [[], [], [], [], [], [], [], None]
    return ([loaded] + empty + _interleave_slice_tab_cfgs(empty_slice)
            + empty_dropdowns)


def _grid_sync_from_axis_tokens(axis_tokens):
    slider_cfg, slice_cfg, _ = _ui_slider_config(axis_tokens)
    species = state._grid.get('species', [])
    species_idx = state._grid.get('species_idx', {})
    sp_opts, defaults, cq_opts, cq_val, cd_opts, cd_val, ie_cq_opts, ie_cq_val = _species_dropdown_cfg(
        species, species_idx)
    return ([True] + slider_cfg + _interleave_slice_tab_cfgs(slice_cfg)
            + [sp_opts, defaults, cq_opts, cq_val, cd_opts, cd_val, ie_cq_opts, ie_cq_val])


@app.callback(
    [Output(spec['input'], 'value') for spec in _PATH_BROWSE],
    [Input(spec['button'], 'n_clicks') for spec in _PATH_BROWSE],
    [State(spec['input'], 'value') for spec in _PATH_BROWSE],
    prevent_initial_call=True,
)
def handle_path_browse(*args):
    """Open a native file or folder window and fill the matching path field."""
    n = len(_PATH_BROWSE)
    trig = getattr(dash.callback_context, 'triggered_id', None)
    idx = next((i for i, spec in enumerate(_PATH_BROWSE)
                if spec['button'] == trig), None)
    if idx is None:
        raise PreventUpdate
    spec = _PATH_BROWSE[idx]
    current = args[n + idx]
    if spec.get('mode') == 'directory':
        picked = _native_pick_folder(spec['title'], current)
    else:
        picked = _native_pick_file(spec['title'], current, spec.get('filetypes'))
    if not picked:
        raise PreventUpdate
    path = _resolve_browse_path(picked, spec.get('keep', 'folder'))
    if not path:
        raise PreventUpdate
    out = [dash.no_update] * n
    out[idx] = path
    return out


app.clientside_callback(
    """
    function(tab, loaded) {
        if (!loaded || tab === 'load') {
            return {'display': 'none'};
        }
        return {'display': 'block'};
    }
    """,
    Output('controls-wrap', 'style'),
    Input('main-tabs', 'value'),
    Input('grid-loaded', 'data'),
)


@app.callback(
    Output('update-badge', 'children'),
    Input('update-badge', 'id'),
)
def show_update_badge(_):
    """Header badge when GitHub has a newer PRISMA release (checked once per run)."""
    rel = uc.check_for_update()
    if rel is None:
        return None
    return html.Details(className='app-update', children=[
        html.Summary(f'Update {rel["tag_name"]}'),
        html.Div(className='app-update-panel', children=[
            html.P(f'PRISMA {rel["tag_name"]} is available (you have '
                   f'v{uc.__version__}). In the PRISMA folder run:'),
            html.Pre('git pull\npython -m pip install --upgrade -r requirements.txt'),
            html.P('then restart PRISMA.'),
            html.A("What's new", href=rel['html_url'], target='_blank'),
        ]),
    ])


# Per-slider value labels + model info bar.
_label_outputs = [Output(f'slabel-{d}', 'children') for d in range(N_PARAMS)]
_slider_value_inputs = [Input(f'slider-{d}', 'value') for d in range(N_PARAMS)]


@app.callback(
    _label_outputs + [Output('model-info', 'children')],
    _slider_value_inputs,
)
def update_labels(*values):
    if not state._grid:
        return [''] * N_PARAMS + ['']

    labels = []
    info = []
    filepath = current_file(values) if _grid_has_hdf5() else None
    chem_path = chem_file(values) if state._chem and not filepath else None
    phys = {}
    if filepath:
        phys = (state._grid.get('phys_by_path') or {}).get(filepath) or {}
    elif chem_path:
        phys = ((state._chem.get('phys_by_path') or {}).get(chem_path)
                or (state._grid.get('phys_by_path') or {}).get(chem_path) or {})
    for d, p in enumerate(PARAM_DEFS):
        tokens = state._grid['axis_tokens'][p['key']]
        try:
            tok = tokens[int(values[d])]
        except (IndexError, TypeError, ValueError):
            tok = tokens[0]
        varies = len(tokens) > 1
        if p['key'] == 'atten':
            disp = _atten_disp(tok)
        else:
            val = _physical_param_value(p['key'], tok, filepath=filepath or chem_path)
            disp = _format_phys_number(val)
        unit = f' {p["unit"]}' if p['unit'] else ''
        labels.append(f'{disp}{unit}')
        if phys and p['key'] not in phys and p['key'] in ('mass', 'atten'):
            continue
        info.append(html.Span(
            f'{p["name"]} = {disp}{unit}',
            style={'marginRight': '20px', 'color': p['color'],
                   'fontWeight': '600' if varies else '400',
                   'opacity': 1.0 if varies else 0.55}))
    if phys.get('av_max') is not None:
        info.append(html.Span(
            f'Max A_V = {_format_phys_number(phys["av_max"])} mag',
            style={'marginRight': '20px', 'color': 'var(--text)'}))
    if phys.get('radius') is not None:
        info.append(html.Span(
            f'Radius = {_format_phys_number(phys["radius"])} pc',
            style={'marginRight': '20px', 'color': 'var(--text)'}))

    if filepath:
        fname = os.path.basename(filepath)
    elif state._grid.get('simline_only'):
        tok = _tokens_from_values(values)
        spath = _simline_sample_path(tok)
        if spath:
            fname = f'{os.path.basename(spath)}  (line intensities only — no HDF5)'
        else:
            fname = 'Line-intensity model point (no HDF5)'
    elif state._grid.get('chem_only'):
        tok = _tokens_from_values(values)
        cpath = _chem_sample_path(tok)
        if cpath:
            fname = f'{os.path.basename(cpath)}  (chemistry only — no HDF5)'
        else:
            fname = 'Chemistry model point (no HDF5)'
    else:
        fname = '(no matching file)'
    info.append(html.Span(fname, style={'color': 'var(--text-muted)', 'fontSize': '12px'}))
    return labels + [info]


def _slice_axis_ui(plane, idx):
    """Return fixed-axis label, value label, and value style for one slice slot."""
    if not state._grid or not plane.get('active') or not plane.get('slice'):
        return '', '', {'display': 'none'}
    sdef = _param_def(plane['slice'])
    tokens = state._grid['axis_tokens'][plane['slice']]
    varies = len(tokens) > 1
    try:
        tok = tokens[int(idx)]
    except (IndexError, TypeError, ValueError):
        tok = tokens[0]
    if sdef['key'] == 'atten':
        disp = _atten_disp(tok)
    else:
        disp = _format_phys_number(_physical_param_value(sdef['key'], tok))
    unit = f' {sdef["unit"]}' if sdef['unit'] else ''
    role = 'Slice' if varies else 'Fixed'
    fixed_lbl = f'{role}: {sdef["name"]}{unit}'
    value_style = {
        'textAlign': 'center', 'color': sdef['color'],
        'fontSize': '13px', 'marginTop': '2px', 'fontWeight': '600',
    }
    return fixed_lbl, f'{disp}{unit}', value_style


def _update_slice_label_bundle(slice_indices):
    """Shared label/fixed-label/style bundle for one set of slice sliders."""
    n = len(SLICE_PLANES)
    if not state._grid:
        empty = [''] * n
        hide = {'display': 'none'}
        return empty + empty + [hide] * n
    labels, fixed_labels, styles = [], [], []
    for plane, idx in zip(active_slice_planes(), slice_indices):
        fixed, val, style = _slice_axis_ui(plane, idx)
        fixed_labels.append(fixed)
        labels.append(val)
        styles.append(style if val else {'display': 'none'})
    return labels + fixed_labels + styles


def _slice_panel_row_style(active, full_width=False):
    if not active:
        return {'display': 'none'}
    return _SLICE_PANEL_ROW_FULL if full_width else _SLICE_PANEL_ROW


def _has_ice_grid():
    return bool(state._grid and state._grid.get('has_hdf5')
                and ic.ice_species(state._grid.get('species', [])))


def _register_ice_plane_callbacks(pid):
    """Per plane: copy the Maps slider range on load, then draw on slider moves."""
    @app.callback(
        Output(f'ice-slice-slider-{pid}', 'max'),
        Output(f'ice-slice-slider-{pid}', 'marks'),
        Output(f'ice-slice-slider-{pid}', 'value'),
        Input(f'slice-slider-{pid}', 'max'),
        Input(f'slice-slider-{pid}', 'marks'),
        State(f'slice-slider-{pid}', 'value'),
    )
    def _sync_ice_slider(smax, marks, value):
        return smax, marks, value or 0

    @app.callback(
        Output(f'grid-ice-row-{pid}', 'children'),
        Output(f'ice-slice-fixed-label-{pid}', 'children'),
        Output(f'ice-slice-label-{pid}', 'children'),
        Output(f'ice-slice-label-{pid}', 'style'),
        Input(f'ice-slice-slider-{pid}', 'value'),
        Input('grid-subtabs', 'value'),
        Input('grid-loaded', 'data'),
        Input('plot-theme', 'value'),
    )
    def _ice_plane_row(sl_idx, subtab, _loaded, plot_theme):
        if subtab != 'grid-ices':
            raise PreventUpdate
        plane = _plane_by_slot(pid)
        fixed, val, style = _slice_axis_ui(plane, sl_idx)
        if not (_has_ice_grid() and plane.get('active')):
            return None, fixed, val, style
        figs = fig_ice_composition(plane, sl_idx, _parse_plot_theme(plot_theme))
        if figs is None:
            row = html.Div('No ice in the models of this slice.', className='kosma-muted')
        else:
            row = html.Div(
                [html.Div(dcc.Graph(figure=f, config=_GRAPH_CFG),
                          style={'flex': '1', 'minWidth': '380px'}) for f in figs],
                style={'display': 'flex', 'flexWrap': 'wrap', 'gap': '12px',
                       'alignItems': 'flex-start'})
        return row, fixed, val, style


for _p in SLICE_PLANES:
    _register_ice_plane_callbacks(_p['id'])


def _simline_species_ui(species, cur_species, cur_ie_species, cur_sp_species):
    """Intensity species dropdowns: [int opts, value, ie opts, value, sp opts, value]."""
    preferred = [s for s in ('CO', '13CO', 'C18O', 'HCO+', 'N2H+', 'CS', 'HCN', 'C+', 'CI')
                 if s in species]
    rest = sorted(s for s in species if s not in preferred)
    opts = [{'label': s, 'value': s} for s in preferred + rest]
    default_sp = (SIMLINE_DEFAULT_SPECIES if SIMLINE_DEFAULT_SPECIES in species
                  else (species[0] if species else None))
    kept_species = [s for s in _as_str_list(cur_species) if s in species]
    value = kept_species or ([default_sp] if default_sp else [])
    ie_default = value[0] if value else None
    ie_value = cur_ie_species if cur_ie_species in species else ie_default
    sp_value = cur_sp_species if cur_sp_species in species else ie_default
    return [opts, value, opts, ie_value, opts, sp_value]


@app.callback(
    Output('x-min', 'value'),
    Input('xvar-choice', 'value'),
    prevent_initial_call=True,
)
def reset_x_min(_xvar):
    # Units differ between quantities, so an old limit would silently hide data.
    return None


def _probe_available_tracers(quantity, idef):
    if quantity == 'intensity':
        return gf.list_simline_line_keys(state._simline, idef or SIMLINE_DEFAULT_IDEF)
    return list((state._grid or {}).get('species') or [])


def _probe_typical_tracers(names, quantity):
    names = list(names or [])
    if quantity == 'intensity':
        picked = [n for n in names if n.split('(')[0] in PROBE_TYPICAL_SPECIES]
        return picked[:12] or names[:8]
    picked = [s for s in PROBE_TYPICAL_SPECIES if s in names]
    return picked or names[:8]
