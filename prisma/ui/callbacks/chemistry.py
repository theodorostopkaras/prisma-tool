"""Callbacks of the Chemistry tab."""
import numpy as np
import dash
from dash import ALL, html, Input, Output, State

from prisma.core import chem_network
from prisma import state
from prisma.constants import _PLANE_AXIS_SHORT, CHEM_DEFAULT_NREAC, N_PARAMS
from prisma.core.axes import _parse_plot_theme
from prisma.core.grid_access import _varying_param_keys
from prisma.core.grid_stats import _group_shares, _HC_AXES, _hc_default_axes
from prisma.core.reactions import _grid_reaction_shares
from prisma.core.slice_grids import _family_profiles, _param_def
from prisma.ui.figures.base import placeholder_fig
from prisma.ui.figures.profiles import make_reaction_plots
from prisma.ui.figures.grid_trends import fig_family_profiles, fig_reaction_shares_vs_param
from prisma.ui.app_instance import app
from prisma.ui.callbacks.common import _slider_value_inputs


@app.callback(
    Output('plot-react-formation', 'figure'),
    Output('react-contrib-formation', 'children'),
    Output('plot-react-destruction', 'figure'),
    Output('react-contrib-destruction', 'children'),
    Output('plot-react-network', 'figure'),
    Output('react-network-status', 'children'),
    _slider_value_inputs
    + [Input('react-species', 'value'),
       Input('react-n', 'value'),
       Input('react-ranking', 'value'),
       Input('xscale', 'value'),
       Input('yscale', 'value'),
       Input('x-min', 'value'),
       Input('xvar-choice', 'value'),
       Input('chem-state', 'data'),
       Input('chem-overlay-state', 'data'),
       Input('plot-theme', 'value'),
       Input('react-chain-upstream', 'value'),
       Input('react-chain-downstream', 'value'),
       Input('react-chain-isotopes', 'value'),
       Input('react-chain-ice', 'value'),
       Input('react-species-label-size', 'value'),
       Input('react-partner-label-size', 'value'),
       Input('react-net-highlight', 'data'),
       Input('react-net-hidden', 'data'),
       Input('react-net-mode', 'value'),
       Input('react-dom-k', 'value'),
       Input('react-net-cr', 'value'),
       Input('react-chain-maxnodes', 'value'),
       Input('react-chain-branches', 'value')],
    prevent_initial_call=True,
)
def update_reaction_plots(*args_in):
    values = list(args_in[:N_PARAMS])
    (species, top_n, ranking, xscale, yscale, x_min, xvar, _chem_state, _chem_overlay_state,
     plot_theme, chain_up, chain_down, chain_iso, chain_ice,
     species_pt, partner_pt, net_highlight, net_hidden,
     net_mode, dom_k, net_cr, max_nodes, branches) = args_in[N_PARAMS:]
    top_n = top_n or CHEM_DEFAULT_NREAC
    return make_reaction_plots(values, species, xscale, yscale, top_n,
                               ranking_metric=ranking,
                               theme=_parse_plot_theme(plot_theme),
                               x_min=x_min, xvar=xvar,
                               chain_upstream=chain_up,
                               chain_downstream=chain_down,
                               chain_include_isotopes=bool(chain_iso and 'iso' in chain_iso),
                               chain_include_ice=bool(chain_ice and 'ice' in chain_ice),
                               network_highlight=net_highlight,
                               network_hidden=net_hidden,
                               partner_label_size=partner_pt,
                               species_label_size=species_pt,
                               network_mode=net_mode,
                               dominant_k=dom_k,
                               cr_only=bool(net_cr and 'cr' in net_cr),
                               network_max_nodes=max_nodes,
                               network_branches=branches)


@app.callback(
    Output('react-grid-x', 'options'), Output('react-grid-x', 'value'),
    Output('react-grid-y', 'options'), Output('react-grid-y', 'value'),
    Output('react-grid-panels', 'options'), Output('react-grid-panels', 'value'),
    Input('chem-state', 'data'),
    Input('grid-loaded', 'data'),
    Input('react-grid-y', 'value'),
    State('react-grid-x', 'value'),
    State('react-grid-panels', 'value'),
    prevent_initial_call=True,
)
def populate_react_grid_axes(_chem_state, _loaded, cur_y, cur_x, cur_panels):
    """Varying slider-grid parameters for the x axis / panels, and the panel values.

    ``_grid`` is the HDF5 grid, or the virtual one built from chemistry-only files.
    """
    axis_tokens = (state._grid or {}).get('axis_tokens')
    if not state._chem or not axis_tokens:
        return [], 'crir', [], 'density', [], []
    varying = _varying_param_keys(axis_tokens)
    keys = [k for k in _HC_AXES if k in varying] + [k for k in _HC_AXES if k not in varying]
    opts = [{'label': _param_def(k)['name'] + ('' if k in varying else ' (single value)'),
             'value': k} for k in keys]
    x, y = _hc_default_axes(varying)
    if cur_x in varying and cur_y in varying and cur_x != cur_y:
        x, y = cur_x, cur_y
    y_def = _param_def(y)
    pvals = sorted({round(float(np.log10(y_def['decode'](tok))), 3)
                    for tok in axis_tokens.get(y, [])})
    sym = _PLANE_AXIS_SHORT[y][1]
    popts = [{'label': f'log₁₀({sym}) = {v:.2f}', 'value': v} for v in pvals]
    kept = [v for v in (cur_panels or []) if v in pvals]
    return opts, x, opts, y, popts, kept or pvals[:3]


@app.callback(
    Output('plot-react-grid-share', 'figure'),
    _slider_value_inputs
    + [Input('react-species', 'value'),
       Input('react-n', 'value'),
       Input('react-grid-x', 'value'),
       Input('react-grid-y', 'value'),
       Input('react-grid-panels', 'value'),
       Input('react-grid-group', 'value'),
       Input('react-grid-style', 'value'),
       Input('chem-state', 'data'),
       Input('plot-theme', 'value')],
    prevent_initial_call=True,
)
def update_react_grid_share(*args_in):
    """Chemistry tab: reaction shares across the grid (formation +, destruction −)."""
    values = list(args_in[:N_PARAMS])
    (species, top_n, x_param, y_param, panels, group, style, _state,
     plot_theme) = args_in[N_PARAMS:]
    theme = _parse_plot_theme(plot_theme)
    if not state._chem or not species:
        return placeholder_fig('Load a chemistry grid and pick a species', theme=theme)
    x_param, y_param = x_param or 'crir', y_param or 'density'
    if x_param == y_param:
        return placeholder_fig('Pick different parameters for the x axis and the panels',
                               theme=theme)
    axes = dict(y_param=y_param, x_param=x_param)
    form = _grid_reaction_shares(values, species, 'formation', **axes)
    destr = _grid_reaction_shares(values, species, 'destruction', **axes)
    if not (form or destr):
        return placeholder_fig('No chemistry models for the current slider selection',
                               theme=theme)
    if group in ('partner', 'process'):
        form = _group_shares(form, species, 'formation', by=group)
        destr = _group_shares(destr, species, 'destruction', by=group)
    return fig_reaction_shares_vs_param(form, destr, panels, species,
                                        top_n=top_n or CHEM_DEFAULT_NREAC, theme=theme,
                                        style=style or 'area')


@app.callback(
    Output('react-fam-vary', 'options'), Output('react-fam-vary', 'value'),
    Output('react-fam-context', 'options'), Output('react-fam-context', 'value'),
    Input('chem-state', 'data'),
    Input('grid-loaded', 'data'),
    State('react-fam-vary', 'value'),
    State('react-fam-context', 'value'),
    prevent_initial_call=True,
)
def populate_react_family(_chem_state, _loaded, cur_vary, cur_ctx):
    """Model family: varying grid parameters and context-panel species."""
    axis_tokens = (state._grid or {}).get('axis_tokens')
    varying = _varying_param_keys(axis_tokens) if axis_tokens else []
    if not state._chem or not varying:
        return [], None, [], 'fH2'
    opts = [{'label': _param_def(k)['name'], 'value': k} for k in varying]
    vary = cur_vary if cur_vary in varying else ('fuv' if 'fuv' in varying else varying[0])
    species = state._chem.get('species') or []
    ctx_opts = ([{'label': 'f_H2 = 2n(H2)/n_H', 'value': 'fH2'}]
                + [{'label': f'x({sp})', 'value': sp} for sp in species])
    ctx = cur_ctx if cur_ctx == 'fH2' or cur_ctx in species else 'fH2'
    return opts, vary, ctx_opts, ctx


@app.callback(
    Output('plot-react-family', 'figure'),
    _slider_value_inputs
    + [Input('react-species', 'value'),
       Input('react-n', 'value'),
       Input('react-fam-vary', 'value'),
       Input('react-fam-mode', 'value'),
       Input('react-fam-context', 'value'),
       Input('chem-state', 'data'),
       Input('plot-theme', 'value')],
    prevent_initial_call=True,
)
def update_react_family(*args_in):
    """Chemistry tab: depth profiles of the model family along one parameter."""
    values = list(args_in[:N_PARAMS])
    species, top_n, vary, mode, context, _state, plot_theme = args_in[N_PARAMS:]
    theme = _parse_plot_theme(plot_theme)
    if not state._chem or not species or not vary:
        return placeholder_fig('Load a chemistry grid and pick a species', theme=theme)
    mode, context = mode or 'destruction', context or 'fH2'
    fam = _family_profiles(values, vary, species, mode,
                           top_k=top_n or CHEM_DEFAULT_NREAC, context=context)
    return fig_family_profiles(fam, species, mode, context=context, theme=theme)


@app.callback(
    [Output(f'net-slider-{d}', prop) for d in range(N_PARAMS) for prop in ('max', 'marks')]
    + [Output(f'net-slider-wrap-{d}', 'style') for d in range(N_PARAMS)]
    + [Output(f'net-slabel-{d}', 'children') for d in range(N_PARAMS)],
    [Input(f'slider-{d}', prop) for d in range(N_PARAMS) for prop in ('max', 'marks')]
    + [Input({'role': 'slider-wrap', 'idx': d}, 'style') for d in range(N_PARAMS)]
    + [Input(f'slabel-{d}', 'children') for d in range(N_PARAMS)],
)
def mirror_net_slider_props(*args):
    """Network sliders show the same range, marks, visibility and label as the grid sliders."""
    return list(args)


@app.callback(
    [Output(f'slider-{d}', 'value', allow_duplicate=True) for d in range(N_PARAMS)]
    + [Output(f'net-slider-{d}', 'value') for d in range(N_PARAMS)],
    [Input(f'slider-{d}', 'value') for d in range(N_PARAMS)]
    + [Input(f'net-slider-{d}', 'value') for d in range(N_PARAMS)],
    prevent_initial_call=True,
)
def sync_net_sliders(*vals):
    """Two-way sync: moving either copy moves the other (one callback, no loop)."""
    keep = [dash.no_update] * N_PARAMS  # don't echo into the moved copy (re-fires plots)
    if str(dash.callback_context.triggered_id or '').startswith('net-slider-'):
        return list(vals[N_PARAMS:]) + keep
    return keep + list(vals[:N_PARAMS])


@app.callback(Output('react-dom-k', 'disabled'), Input('react-net-mode', 'value'))
def toggle_react_dom_k(mode):
    """Reactions / species only applies in Dominant mode."""
    return mode != 'dominant'


@app.callback(
    Output('react-net-highlight', 'data'),
    Input('plot-react-network', 'clickData'),
    Input('btn-react-net-clear', 'n_clicks'),
    Input('react-species', 'value'),
    State('react-net-highlight', 'data'),
    prevent_initial_call=True,
)
def update_react_net_highlight(click_data, clear_clicks, species, current):
    """Click a species box to isolate its links; Clear / species change resets."""
    from dash import ctx
    import re
    trig = getattr(ctx, 'triggered_id', None)
    if trig in ('btn-react-net-clear', 'react-species'):
        return None
    if not click_data:
        return current
    pts = click_data.get('points') or []
    if not pts:
        return current
    pt = pts[0]
    # Node traces carry plain species names in customdata.
    name = None
    cd = pt.get('customdata')
    if isinstance(cd, (list, tuple)):
        cd = cd[0] if cd else None
    if cd is not None and str(cd).strip():
        name = str(cd).strip()
    if not name:
        # Fallback: marker text may be HTML-formatted (CO⁺, H₂O, …).
        raw = pt.get('text')
        if raw:
            plain = re.sub(r'<[^>]+>', '', str(raw)).strip()
            # Reject empty / multi-line hover garbage; species labels are short.
            if plain and '\n' not in plain and len(plain) <= 24:
                name = plain
    if not name:
        # Clicked an edge / empty area — keep current highlight.
        return current
    # Toggle off if the same box is clicked again.
    return None if current == name else name


def _hidden_species_bar(hidden):
    """Chip row of hidden species; click a chip to restore that box."""
    names = [str(n).strip() for n in (hidden or []) if str(n).strip()]
    if not names:
        return html.Div()
    chips = []
    for n in names:
        chips.append(html.Button(
            n,
            id={'type': 'react-net-unhide', 'name': n},
            n_clicks=0,
            title=f'Show {n} again',
            style={'padding': '3px 9px', 'fontSize': '12px', 'marginRight': '6px',
                   'marginBottom': '4px', 'border': '1px solid #c5b48a',
                   'borderRadius': '12px', 'backgroundColor': 'rgba(234, 179, 8, 0.14)',
                   'cursor': 'pointer', 'color': 'var(--text)'},
        ))
    return html.Div([
        html.Span('Hidden: ', style={'fontSize': '12px', 'color': 'var(--text-muted)',
                                     'marginRight': '6px'}),
        html.Div(chips, style={'display': 'inline'}),
        html.Span(' (click a name to restore)',
                  style={'fontSize': '12px', 'color': 'var(--text-muted)', 'marginLeft': '4px'}),
    ])


@app.callback(
    Output('react-net-hidden', 'data'),
    Input('btn-react-net-hide', 'n_clicks'),
    Input('btn-react-net-show-all', 'n_clicks'),
    Input({'type': 'react-net-unhide', 'name': ALL}, 'n_clicks'),
    Input('react-species', 'value'),
    State('react-net-highlight', 'data'),
    State('react-net-hidden', 'data'),
    prevent_initial_call=True,
)
def update_react_net_hidden(hide_clicks, show_all_clicks, _unhide_clicks,
                            species, highlight, current):
    """Hide the highlighted species, restore one chip, or restore all."""
    from dash import ctx
    trig = getattr(ctx, 'triggered_id', None)
    hidden = [str(n).strip() for n in (current or []) if str(n).strip()]
    if trig in ('react-species', 'btn-react-net-show-all'):
        return []
    if isinstance(trig, dict) and trig.get('type') == 'react-net-unhide':
        name = str(trig.get('name') or '').strip()
        return [n for n in hidden if n != name]
    if trig != 'btn-react-net-hide':
        return hidden
    name = str(highlight or '').strip()
    if not name:
        return hidden
    # The chemistry-tab species is the tree root and cannot be removed.
    if species and chem_network._species_match_key(name) == chem_network._species_match_key(species):
        return hidden
    if any(chem_network._species_match_key(n) == chem_network._species_match_key(name)
           for n in hidden):
        return hidden
    hidden.append(name)
    return hidden


@app.callback(
    Output('react-net-hidden-bar', 'children'),
    Input('react-net-hidden', 'data'),
)
def update_react_net_hidden_bar(hidden):
    return _hidden_species_bar(hidden)
