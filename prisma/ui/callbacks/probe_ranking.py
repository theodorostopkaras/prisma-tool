"""Callbacks of the Probe ranking tab."""
import threading

import dash
from dash import html, Input, Output, State
from dash.exceptions import PreventUpdate

from prisma.core import probe_ranking as pr
from prisma import state
from prisma.constants import N_PARAMS
from prisma.core.axes import _parse_grid_colorscale, _parse_plot_theme, _theme_colors
from prisma.core.labels import format_species_html
from prisma.core.slice_grids import _as_str_list
from prisma.core.probe_jobs import (
    _probe_float_list, _probe_heatmap_default_species, _probe_snapshot, _run_probe_ranking_worker
)
from prisma.ui.styles import _CTRL_BOX
from prisma.ui.figures.base import placeholder_fig
from prisma.ui.figures.probe import (
    _probe_env_figure_block, _probe_graph_style, _probe_heatmap_card, _probe_heatmap_grid,
    _probe_note_children, _probe_ranked_status
)
from prisma.ui.app_instance import app
from prisma.ui.components import _math_label, _probe_table
from prisma.ui.callbacks.common import _probe_available_tracers, _probe_typical_tracers


@app.callback(
    Output('pr-dom-species', 'options'),
    Output('pr-dom-species', 'value'),
    Input('pr-state', 'data'),
    State('pr-dom-species', 'value'),
    prevent_initial_call=True,
)
def sync_probe_dominance_species(_state, current):
    grids = (state._probe_results or {}).get('grids') or {}
    species = [s for s in grids if '/' not in str(s)]
    kept = [s for s in _as_str_list(current) if s in grids]
    return [{'label': s, 'value': s} for s in grids], kept or species[:4]


_PR_DOM_COLS = [
    ('species', 'Species', ''), ('slice', 'n_H', 'phys'),
    ('frac_cr', 'CR-dominated', 'pct'), ('frac_fuv', 'FUV-dominated', 'pct'),
    ('frac_mixed', 'Mixed', 'pct'), ('valid_frac', 'Valid', 'pct'),
    ('range_log_X', 'range log X', 'err'), ('median_abs_S_zeta', 'med |S_ζ|', 'err'),
    ('median_abs_S_chi', 'med |S_χ|', 'err'), ('median_iso_slope', 'iso slope', 'err'),
]


@app.callback(
    Output('pr-plot-dominance', 'figure'),
    Output('pr-dominance-table', 'children'),
    Input('pr-dom-species', 'value'),
    Input('pr-dom-slices', 'value'),
    Input('pr-dom-baseline', 'value'),
    Input('pr-dom-ratio', 'value'),
    Input('pr-dom-minab', 'value'),
    Input('pr-dom-smooth', 'value'),
    Input('plot-theme', 'value'),
    prevent_initial_call=True,
)
def update_probe_dominance(species, slices_text, baseline, ratio, min_ab, smooth, plot_theme):
    theme = _parse_plot_theme(plot_theme)
    grids = (state._probe_results or {}).get('grids') or {}
    species = [s for s in _as_str_list(species) if s in grids]
    if not grids or not species:
        return placeholder_fig('Compute a ranking, then pick species', theme=theme), ''
    slices = []
    for part in str(slices_text or '').replace(';', ',').split(','):
        try:
            if float(part) > 0:
                slices.append(float(part))
        except ValueError:
            continue
    slices = slices or [1e3, 1e5]
    panels, rows = pr.cr_fuv_dominance(
        grids, species, slice_values=slices,
        dominance_ratio=float(ratio or 3.0),
        min_abundance=float(min_ab) if min_ab is not None else pr.DEFAULT_MIN_ABUNDANCE,
        baseline_dex=float(baseline or 1.0), smooth=bool(smooth and 'on' in smooth))
    fig = pr.fig_cr_fuv_dominance(panels, species, len(slices),
                                  theme_colors=_theme_colors(theme), fmt=format_species_html)
    if fig is None:
        return placeholder_fig('The ranking grids have no (χ₀, ζ) plane', theme=theme), ''
    return fig, _probe_table(rows, _PR_DOM_COLS, max_rows=200)


def _probe_filter_flags(filter_value):
    if filter_value == 'species':
        return True, False
    if filter_value == 'ratios':
        return False, True
    return False, False


def _probe_regime_options(ranking):
    regimes = sorted((ranking or {}).get('crir_regimes') or [],
                     key=lambda r: (r.get('lo', 0.0), r.get('name', '')))
    opts = []
    for r in regimes:
        lo, hi = r.get('lo'), r.get('hi')
        if lo is not None and hi is not None:
            label = pr.crir_regime_label(lo, hi, wrap=False)
        else:
            label = r.get('label') or r['name']
        opts.append({'label': label, 'value': r['name']})
    return opts, [o['value'] for o in opts]


_PR_ENV_COLUMNS = [
    ('Rank', 'Rank', 'int'),
    ('Species', 'Tracer', 'str'),
    ('Regime', 'CRIR regime', 'str'),
    ('n', 'n_H', 'phys'),
    ('fuv', 'G₀', 'phys'),
    ('probe_score', 'S', 'score'),
    ('functional_factor', 'F', 'score'),
    ('variation_factor', 'V', 'score'),
    ('trend', 'Trend', 'str'),
    ('n_reversals', 'Reversals', 'int'),
    ('log_dynamic_range', 'Δlog y', 'score'),
    ('Quartile', 'Relative Q', 'str'),
    ('Absolute_Quartile', 'Absolute Q', 'str'),
    ('Is_Ratio', 'Ratio?', 'bool'),
]
_PR_ROBUST_COLUMNS = [
    ('Species', 'Tracer', 'str'),
    ('Regime', 'CRIR regime', 'str'),
    ('Peak_Probe_Score', 'Peak S', 'score'),
    ('Median_Probe_Score', 'Median S', 'score'),
    ('Best_n', 'Best n_H', 'phys'),
    ('Best_fuv', 'Best G₀', 'phys'),
    ('Frac_Good_Environments', 'Good env.', 'pct'),
    ('N_Good_Environments', 'N good', 'int'),
    ('N_Environments', 'N env.', 'int'),
    ('Is_Ratio', 'Ratio?', 'bool'),
]
_PR_SUMMARY_COLUMNS = [
    ('Rank', 'Rank', 'int'),
    ('Species', 'Tracer', 'str'),
    ('Regime', 'CRIR regime', 'str'),
    ('Median_Probe_Score', 'Median S', 'score'),
    ('Mean_Probe_Score', 'Mean S', 'score'),
    ('P25_Probe_Score', 'P25 S', 'score'),
    ('P75_Probe_Score', 'P75 S', 'score'),
    ('Max_Probe_Score', 'Max S', 'score'),
    ('Median_Functional', 'Median F', 'score'),
    ('Median_Variation', 'Median V', 'score'),
    ('Median_Spearman_Rho', 'Median ρ', 'score'),
    ('Median_Net_Log_Slope', 'Median slope', 'score'),
    ('Median_Log_Dynamic_Range', 'Median Δlog y', 'score'),
    ('Frac_Strong_Environments', 'Strong env.', 'pct'),
    ('Frac_Good_Environments', 'Good env.', 'pct'),
    ('Frac_Observable', 'Observable', 'pct'),
    ('Frac_Monotonic', 'Monotonic', 'pct'),
    ('Quartile', 'Quartile', 'str'),
    ('N_Environments', 'N env.', 'int'),
    ('Is_Ratio', 'Ratio?', 'bool'),
]
_PR_SLICE_COLUMNS = [
    ('Species', 'Tracer', 'str'),
    ('Regime', 'CRIR regime', 'str'),
    ('n', 'n_H', 'phys'),
    ('fuv', 'G₀', 'phys'),
    ('probe_score', 'S', 'score'),
    ('functional_factor', 'F', 'score'),
    ('variation_factor', 'V', 'score'),
    ('trend', 'Trend', 'str'),
    ('n_reversals', 'Reversals', 'int'),
    ('log_dynamic_range', 'Δlog y', 'score'),
    ('observable', 'Observable', 'bool'),
    ('score_status', 'Status', 'str'),
]


@app.callback(
    Output('pr-tracers', 'options'),
    Output('pr-tracers', 'value'),
    Output('pr-idef-wrap', 'style'),
    Input('grid-loaded', 'data'),
    Input('simline-state', 'data'),
    Input('pr-quantity', 'value'),
    Input('pr-idef', 'value'),
    Input('pr-btn-typical', 'n_clicks'),
    Input('pr-btn-all', 'n_clicks'),
    State('pr-tracers', 'value'),
)
def sync_probe_tracers(_loaded, _sim_state, quantity, idef, n_typ, n_all, current):
    quantity = quantity or 'rel_abund'
    names = _probe_available_tracers(quantity, idef)
    opts = [{'label': n, 'value': n} for n in names]
    trigger = (dash.callback_context.triggered[0]['prop_id'].split('.')[0]
               if dash.callback_context.triggered else '')
    valid = set(names)
    kept = [v for v in _as_str_list(current) if v in valid]
    if trigger == 'pr-btn-all':
        value = names
    elif trigger == 'pr-btn-typical' or trigger in (
            'pr-quantity', 'grid-loaded', 'simline-state', 'pr-idef', ''):
        value = _probe_typical_tracers(names, quantity)
    else:
        value = kept or _probe_typical_tracers(names, quantity)
    idef_style = dict(_CTRL_BOX)
    idef_style['minWidth'] = '160px'
    if quantity != 'intensity':
        idef_style['display'] = 'none'
    return opts, value, idef_style


@app.callback(
    Output('pr-status', 'children', allow_duplicate=True),
    Output('pr-progress-interval', 'disabled', allow_duplicate=True),
    Output('pr-progress-wrap', 'style', allow_duplicate=True),
    Output('pr-progress-fill', 'style', allow_duplicate=True),
    Output('pr-progress-label', 'children', allow_duplicate=True),
    Output('pr-btn-compute', 'disabled', allow_duplicate=True),
    Input('pr-btn-compute', 'n_clicks'),
    State('pr-quantity', 'value'),
    State('pr-tracers', 'value'),
    State('pr-include-ratios', 'value'),
    State('pr-idef', 'value'),
    State('pr-plateau-factor', 'value'),
    State('pr-min-abund', 'value'),
    State('pr-min-points', 'value'),
    State('pr-min-span', 'value'),
    State('pr-var-cap', 'value'),
    State('pr-good-score', 'value'),
    State('pr-regime-edges', 'value'),
    State('pr-interp-enable', 'value'),
    State('pr-interp-n', 'value'),
    *[State(f'slider-{d}', 'value') for d in range(N_PARAMS)],
    prevent_initial_call=True,
)
def handle_probe_ranking(n_clicks, quantity, tracers, include_ratios, idef,
                         plateau_factor, min_abund, min_points, min_span,
                         var_cap, good_score, regime_edges,
                         interp_enable, interp_n, *slider_values):
    if not n_clicks:
        raise PreventUpdate
    with state._probe_job_lock:
        if state._probe_progress['running']:
            return (
                html.Span('Ranking already running…', className='kosma-muted'),
                False,
                {'display': 'block'},
                {'width': f'{int(100 * state._probe_progress["frac"])}%'},
                state._probe_progress['message'] or 'Working…',
                True,
            )
        state._probe_progress['running'] = True
        state._probe_progress['frac'] = 0.0
        state._probe_progress['message'] = 'Starting…'
        state._probe_progress['error'] = None
    kwargs = dict(
        quantity=quantity,
        tracers=tracers,
        include_ratios='on' in (include_ratios or []),
        slider_values=list(slider_values),
        idef=idef,
        plateau_factor=plateau_factor,
        min_abundance=min_abund,
        min_points=min_points,
        min_span=min_span,
        var_cap=var_cap,
        good_score=good_score,
        regime_edges_text=regime_edges,
    )
    interp_target_shape = None
    if 'on' in (interp_enable or []):
        try:
            n = int(interp_n)
        except (TypeError, ValueError):
            n = 60
        interp_target_shape = (n, n, n)
    kwargs['interp_target_shape'] = interp_target_shape
    threading.Thread(
        target=_run_probe_ranking_worker, args=(kwargs,), daemon=True,
    ).start()
    return (
        html.Span([
            html.Span('Computing', className='status-chip'),
            html.Span('  Reading the grid and scoring tracers…',
                      className='kosma-muted', style={'marginLeft': '10px'}),
        ]),
        False,
        {'display': 'block'},
        {'width': '0%'},
        'Starting…',
        True,
    )


@app.callback(
    Output('pr-progress-fill', 'style', allow_duplicate=True),
    Output('pr-progress-label', 'children', allow_duplicate=True),
    Output('pr-progress-wrap', 'style', allow_duplicate=True),
    Output('pr-progress-interval', 'disabled', allow_duplicate=True),
    Output('pr-status', 'children', allow_duplicate=True),
    Output('pr-state', 'data'),
    Output('pr-btn-compute', 'disabled', allow_duplicate=True),
    Input('pr-progress-interval', 'n_intervals'),
    State('pr-state', 'data'),
    prevent_initial_call=True,
)
def poll_probe_ranking_progress(_n, store):
    snap = _probe_snapshot()
    pct = int(round(100.0 * float(snap.get('frac') or 0.0)))
    fill = {'width': f'{pct}%'}
    label = snap.get('message') or ''
    if label:
        label = f'{pct}%  ·  {label}'
    else:
        label = f'{pct}%'
    wrap = {'display': 'block'}
    if snap.get('running'):
        return fill, label, wrap, False, dash.no_update, dash.no_update, True

    if snap.get('token') == snap.get('seen_token'):
        raise PreventUpdate

    with state._probe_job_lock:
        state._probe_progress['seen_token'] = snap['token']

    if snap.get('error'):
        err = html.Span(f'\u2717  {snap["error"]}',
                        style={'color': '#d62728', 'fontWeight': '600'})
        return fill, label, wrap, True, err, (store or 0) + 1, False

    ranking = (state._probe_results or {}).get('ranking') or {}
    status = _probe_ranked_status(ranking) if ranking else html.Span(
        'Ranking finished.', className='kosma-muted')
    return {'width': '100%'}, '100%  ·  Done', wrap, True, status, (store or 0) + 1, False


@app.callback(
    Output('pr-n-values', 'options'),
    Output('pr-n-values', 'value'),
    Output('pr-fuv-values', 'options'),
    Output('pr-fuv-values', 'value'),
    Output('pr-regime', 'options'),
    Output('pr-regime', 'value'),
    Output('pr-hm-species', 'options'),
    Output('pr-hm-species', 'value', allow_duplicate=True),
    Output('pr-hm-regime', 'options'),
    Output('pr-hm-regime', 'value'),
    Output('pr-tr-species', 'options'),
    Output('pr-tr-species', 'value'),
    Output('pr-tr-n', 'options'),
    Output('pr-tr-n', 'value'),
    Output('pr-tr-fuv', 'options'),
    Output('pr-tr-fuv', 'value'),
    Output('pr-n-label', 'children'),
    Output('pr-fuv-label', 'children'),
    Output('pr-tr-n-label', 'children'),
    Output('pr-tr-fuv-label', 'children'),
    Input('pr-state', 'data'),
    State('pr-n-values', 'value'),
    State('pr-fuv-values', 'value'),
    State('pr-hm-species', 'value'),
    State('pr-tr-species', 'value'),
    prevent_initial_call=True,
)
def sync_probe_display_options(_state, cur_n, cur_fuv, cur_hm, cur_tr):
    ranking = (state._probe_results or {}).get('ranking') or {}
    n_levels = ranking.get('n_levels') or []
    fuv_levels = ranking.get('fuv_levels') or []
    n_opts = pr.level_options(n_levels)
    fuv_opts = pr.level_options(fuv_levels)
    n_default = pr.default_kosens_env_values(n_levels, pr.KOSENS_DEFAULT_N_ENV)
    fuv_default = pr.default_kosens_env_values(fuv_levels, pr.KOSENS_DEFAULT_FUV_ENV)
    n_valid = {o['value'] for o in n_opts}
    fuv_valid = {o['value'] for o in fuv_opts}
    n_val = [v for v in (cur_n or []) if v in n_valid] or n_default
    fuv_val = [v for v in (cur_fuv or []) if v in fuv_valid] or fuv_default

    reg_opts, reg_val = _probe_regime_options(ranking)
    hm_reg_opts = [{'label': 'All regimes', 'value': 'all'}] + reg_opts

    species = ranking.get('species_list') or []
    sp_opts = [{'label': s, 'value': s} for s in species]
    sp_valid = set(species)
    hm_kept = [s for s in _as_str_list(cur_hm) if s in sp_valid]
    hm_val = hm_kept or _probe_heatmap_default_species(ranking)

    summary = ranking.get('summary') or []
    top = []
    seen = set()
    for row in sorted(summary, key=lambda r: -(r.get('Median_Probe_Score') or -1)):
        if row['Species'] in seen:
            continue
        seen.add(row['Species'])
        top.append(row['Species'])
        if len(top) >= 6:
            break
    tr_kept = [s for s in _as_str_list(cur_tr) if s in sp_valid]
    tr_val = tr_kept or top or species[:6]
    n_mid = n_default[len(n_default) // 2] if n_default else None

    n_lab = _math_label(pr.axis_display_label(
        ranking.get('density_key', 'densities'), log=False, html=False))
    fuv_lab = _math_label(pr.axis_display_label(
        ranking.get('fuv_key', 'fuv_values'), log=False, html=False))
    return (
        n_opts, n_val, fuv_opts, fuv_val,
        reg_opts, reg_val,
        sp_opts, hm_val,
        hm_reg_opts, 'all',
        sp_opts, tr_val,
        n_opts, n_mid,
        fuv_opts, fuv_val,
        n_lab, fuv_lab, n_lab, fuv_lab,
    )


@app.callback(
    Output('pr-hm-species', 'value', allow_duplicate=True),
    Input('pr-hm-btn-all', 'n_clicks'),
    Input('pr-hm-btn-typical', 'n_clicks'),
    prevent_initial_call=True,
)
def pick_heatmap_species(_n_all, _n_typ):
    ranking = (state._probe_results or {}).get('ranking') or {}
    species = ranking.get('species_list') or []
    if not species:
        raise PreventUpdate
    trigger = (dash.callback_context.triggered[0]['prop_id'].split('.')[0]
               if dash.callback_context.triggered else '')
    if trigger == 'pr-hm-btn-all':
        return species
    return _probe_heatmap_default_species(ranking)


@app.callback(
    Output('pr-plot-env', 'children'),
    Output('pr-env-note', 'children'),
    Output('pr-table-env', 'children'),
    Output('pr-table-summary', 'children'),
    Output('pr-table-robust', 'children'),
    Output('pr-table-regime-top', 'children'),
    Output('pr-table-slice', 'children'),
    Output('pr-plot-heatmap', 'children'),
    Output('pr-hm-note', 'children'),
    Output('pr-plot-trends', 'figure'),
    Output('pr-plot-trends', 'style'),
    Input('pr-state', 'data'),
    Input('pr-n-values', 'value'),
    Input('pr-fuv-values', 'value'),
    Input('pr-regime', 'value'),
    Input('pr-top-n', 'value'),
    Input('pr-tracer-filter', 'value'),
    Input('pr-color-mode', 'value'),
    Input('pr-hm-species', 'value'),
    Input('pr-hm-metric', 'value'),
    Input('pr-hm-colorscale', 'value'),
    Input('pr-hm-regime', 'value'),
    Input('pr-hm-log', 'value'),
    Input('pr-tr-species', 'value'),
    Input('pr-tr-n', 'value'),
    Input('pr-tr-fuv', 'value'),
    Input('pr-tr-yscale', 'value'),
    Input('pr-tr-ncol', 'value'),
    Input('pr-tr-plateau', 'value'),
    Input('plot-theme', 'value'),
    Input('grid-colorscale', 'value'),
)
def render_probe_ranking(
        _state, n_values, fuv_values, regime, top_n, tracer_filter, color_mode,
        hm_species, hm_metric, hm_cscale, hm_regime, hm_log,
        tr_species, tr_n, tr_fuv, tr_yscale, tr_ncol, tr_plateau,
        plot_theme, grid_colorscale):
    theme = _parse_plot_theme(plot_theme)
    t = _theme_colors(theme)
    empty_env = placeholder_fig('Compute a ranking', theme=theme)
    empty_hm = placeholder_fig('Compute a ranking, then pick tracers', theme=theme)
    empty_tr = placeholder_fig('Compute a ranking, then pick tracers', theme=theme)
    empty_tbl = _probe_table([], [])
    empty_tr_style = _probe_graph_style(empty_tr, 480)
    empty_env_children = [_probe_env_figure_block(empty_env)]
    empty_hm_children = html.Div(
        [_probe_env_figure_block(empty_hm)], className='probe-heatmap-empty',
    )
    cached = state._probe_results or {}
    ranking = cached.get('ranking')
    grids = cached.get('grids') or {}
    grids_native = cached.get('grids_native') or grids
    if not ranking:
        return (empty_env_children, '', empty_tbl, empty_tbl, empty_tbl,
                empty_tbl, empty_tbl, empty_hm_children, '', empty_tr,
                empty_tr_style)

    species_only, ratios_only = _probe_filter_flags(tracer_filter)
    try:
        top_n = int(top_n or 8)
    except (TypeError, ValueError):
        top_n = 8
    regime_names = _as_str_list(regime)
    n_sel = _probe_float_list(n_values)
    fuv_sel = _probe_float_list(fuv_values)
    env_blocks = []
    for spec in pr._ordered_regimes(ranking, regime_names or None):
        env_fig = pr.fig_environment_ranking(
            ranking,
            regime=spec['name'],
            n_values=n_sel,
            fuv_values=fuv_sel,
            species_only=species_only,
            ratios_only=ratios_only,
            top_n=max(3, top_n),
            color_mode=color_mode or 'quartile',
            theme=t,
        ) or empty_env
        env_blocks.append(_probe_env_figure_block(
            env_fig, pr.explain_regime_plot(ranking, spec['name']),
        ))
    if not env_blocks:
        env_blocks = empty_env_children

    env_rows = pr.ranking_at_environments(
        ranking,
        n_values=n_sel,
        fuv_values=fuv_sel,
        all_environments=True,
        species_only=species_only,
        ratios_only=ratios_only,
    )
    if regime_names:
        env_rows = [r for r in env_rows if r.get('Regime') in regime_names]
    env_table = _probe_table(
        env_rows, _PR_ENV_COLUMNS, max_rows=200,
        empty='No environment ranking rows for this selection.')

    regime_top_rows = pr.top_tracers_per_regime(
        env_rows, top_n=5, species_only=species_only, ratios_only=ratios_only,
    )
    regime_top_table = _probe_table(
        regime_top_rows, _PR_ENV_COLUMNS, max_rows=200,
        empty='No regime leader rows.')

    slice_rows = list(ranking.get('slice_scores') or [])
    if regime_names:
        slice_rows = [r for r in slice_rows if r.get('Regime') in regime_names]
    if species_only:
        slice_rows = [r for r in slice_rows if '/' not in r.get('Species', '')]
    elif ratios_only:
        slice_rows = [r for r in slice_rows if '/' in r.get('Species', '')]
    slice_table = _probe_table(
        slice_rows, _PR_SLICE_COLUMNS, max_rows=200,
        empty='No per-environment slice scores.')

    hm_list = _as_str_list(hm_species)
    hm_regime_arg = None if hm_regime in (None, 'all') else hm_regime
    hm_notes = []
    hm_blocks = empty_hm_children
    if hm_list:
        pairs = pr.score_heatmap_figures(
            ranking, hm_list,
            regime=hm_regime_arg,
            value_col=hm_metric or 'probe_score',
            theme=t,
            colorscale=_parse_grid_colorscale(hm_cscale or grid_colorscale),
            use_log_colorbar='on' in (hm_log or []),
        )
        cards = []
        for sp, fig in pairs:
            msgs = []
            for spec in pr._ordered_regimes(ranking, hm_regime_arg):
                msg = pr.explain_regime_plot(ranking, spec['name'], species=[sp])
                if msg:
                    msgs.append(f'{sp}: {msg}')
            cards.append(_probe_heatmap_card(
                sp, fig, ' '.join(msgs) if msgs else None,
            ))
        if cards:
            hm_blocks = _probe_heatmap_grid(cards)
        else:
            hm_notes.append(
                'No heatmap to draw. Typical / Q1 (green) only includes tracers '
                'that reach the top quartile of median score in a CRIR regime.'
            )
    robust_rows = ranking.get('robustness') or []
    if regime_names:
        robust_show = [r for r in robust_rows if r.get('Regime') in regime_names]
    else:
        robust_show = robust_rows
    if species_only:
        robust_show = [r for r in robust_show if not r.get('Is_Ratio')]
    elif ratios_only:
        robust_show = [r for r in robust_show if r.get('Is_Ratio')]
    robust_table = _probe_table(
        robust_show, _PR_ROBUST_COLUMNS, max_rows=200,
        empty='No robustness rows.')

    try:
        ncol = int(tr_ncol or 3)
    except (TypeError, ValueError):
        ncol = 3
    tr_fig = pr.fig_response_curves(
        grids_native, ranking,
        species_list=_as_str_list(tr_species),
        n_level=float(tr_n) if tr_n not in (None, '') else None,
        fuv_values=_probe_float_list(tr_fuv),
        grid_type=ranking.get('quantity', 'rel_abund'),
        y_scale=tr_yscale or 'log',
        shade_plateaus='on' in (tr_plateau or []),
        ncol=max(1, min(4, ncol)),
        theme=t,
    ) or empty_tr
    summary_rows = ranking.get('summary') or []
    if regime_names:
        summary_show = [r for r in summary_rows if r.get('Regime') in regime_names]
    else:
        summary_show = summary_rows
    if species_only:
        summary_show = [r for r in summary_show if not r.get('Is_Ratio')]
    elif ratios_only:
        summary_show = [r for r in summary_show if r.get('Is_Ratio')]
    summary_table = _probe_table(
        summary_show, _PR_SUMMARY_COLUMNS, max_rows=200,
        empty='No summary rows.')

    return (
        env_blocks, '', env_table, summary_table, robust_table,
        regime_top_table, slice_table,
        hm_blocks, _probe_note_children(hm_notes),
        tr_fig, _probe_graph_style(tr_fig, 480),
    )
