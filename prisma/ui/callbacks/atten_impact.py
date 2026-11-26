"""Callbacks of the Attenuation impact tab."""
import threading

import numpy as np
import pandas as pd
import dash
from dash import dcc, html, Input, Output, State
from dash.exceptions import PreventUpdate

from prisma.core import probe_ranking as pr
from prisma.core import atten_compare as ac
from prisma import state
from prisma.constants import N_PARAMS
from prisma.core.axes import _parse_plot_theme, _theme_colors
from prisma.core.labels import _physical_param_value, format_species_html
from prisma.core.slice_grids import (
    _as_str_list, _parse_optional_float, _parse_shift_rtol, _parse_shift_scan_direction
)
from prisma.core.probe_jobs import _probe_axis_tokens, _probe_snapshot, _run_atten_impact_worker
from prisma.ui.styles import _GRAPH_CFG
from prisma.ui.figures.base import placeholder_fig
from prisma.ui.app_instance import app
from prisma.ui.docs_panel import _AI_ROW
from prisma.ui.components import _probe_table
from prisma.ui.callbacks.common import _probe_available_tracers, _probe_typical_tracers


@app.callback(
    Output('ai-obs-download', 'data'),
    Input('ai-obs-csv', 'n_clicks'),
    Input('ai-obs-compact', 'n_clicks'),
    Input('ai-obs-tex', 'n_clicks'),
    State('ai-d-grid', 'value'),
    prevent_initial_call=True,
)
def download_observer_table(_n_csv, _n_compact, _n_tex, d_grid):
    tab = (((state._atten_results or {}).get('workflow') or {}).get('observer') or {}).get(
        d_grid or 'native')
    if tab is None or not len(tab):
        raise PreventUpdate
    if dash.callback_context.triggered_id == 'ai-obs-tex':
        return dcc.send_string(ac.observer_table_tex(tab), 'observer_error_table_condensed.tex')
    if dash.callback_context.triggered_id == 'ai-obs-compact':
        return dcc.send_data_frame(ac.observer_compact(tab).to_csv,
                                   'observer_error_table_compact.csv', index=False)
    return dcc.send_data_frame(tab.to_csv, 'observer_error_table.csv', index=False)


@app.callback(
    Output('ai-tracers', 'options'),
    Output('ai-tracers', 'value'),
    Output('ai-idef-wrap', 'style'),
    Output('ai-density', 'options'),
    Output('ai-density', 'value'),
    Input('grid-loaded', 'data'),
    Input('simline-state', 'data'),
    Input('ai-quantity', 'value'),
    Input('ai-idef', 'value'),
    Input('ai-btn-typical', 'n_clicks'),
    Input('ai-btn-all', 'n_clicks'),
    State('ai-tracers', 'value'),
    State('ai-density', 'value'),
)
def sync_atten_tracers(_loaded, _sim_state, quantity, idef, _n_typ, _n_all, current, dens_now):
    quantity = quantity or 'rel_abund'
    names = _probe_available_tracers(quantity, idef)
    trigger = (dash.callback_context.triggered[0]['prop_id'].split('.')[0]
               if dash.callback_context.triggered else '')
    kept = [v for v in _as_str_list(current) if v in set(names)]
    if trigger == 'ai-btn-all':
        value = names
    elif trigger in ('ai-btn-typical', 'ai-quantity', 'grid-loaded', 'simline-state',
                     'ai-idef', ''):
        value = _probe_typical_tracers(names, quantity)
    else:
        value = kept or _probe_typical_tracers(names, quantity)
    idef_style = {'display': 'block' if quantity == 'intensity' else 'none'}
    dens = []
    if state._grid:
        for tok in _probe_axis_tokens('density'):
            v = _physical_param_value('density', tok)
            if v is not None and np.isfinite(v) and v > 0:
                dens.append(float(v))
    dens = sorted(set(dens))
    opts = [{'label': f'{pr.format_phys(v)} cm⁻³', 'value': v} for v in dens]
    dval = dens_now if dens_now in dens else (dens[len(dens) // 2] if dens else None)
    return [{'label': n, 'value': n} for n in names], value, idef_style, opts, dval


@app.callback(
    Output('ai-density-wrap', 'style'),
    Output('ai-env-wrap', 'style'),
    Output('ai-interp-n', 'value'),
    Input('ai-mode', 'value'),
)
def toggle_atten_mode(mode):
    # KoSens target_shape defaults: (24, 24, 24) in 3-D, (60, 60) for one slice.
    if mode == '3d':
        return {'display': 'none'}, {'display': 'block'}, 24
    return {'display': 'block'}, {'display': 'none'}, 60


@app.callback(
    Output('ai-status', 'children', allow_duplicate=True),
    Output('ai-progress-interval', 'disabled', allow_duplicate=True),
    Output('ai-progress-wrap', 'style', allow_duplicate=True),
    Output('ai-progress-fill', 'style', allow_duplicate=True),
    Output('ai-progress-label', 'children', allow_duplicate=True),
    Output('ai-btn-compute', 'disabled', allow_duplicate=True),
    Input('ai-btn-compute', 'n_clicks'),
    State('ai-quantity', 'value'),
    State('ai-tracers', 'value'),
    State('ai-include-ratios', 'value'),
    State('ai-idef', 'value'),
    State('ai-mode', 'value'),
    State('ai-density', 'value'),
    State('ai-interp-enable', 'value'),
    State('ai-interp-n', 'value'),
    State('ai-scan-dir', 'value'),
    State('ai-rtol', 'value'),
    State('ai-obs-limit', 'value'),
    *[State(f'slider-{d}', 'value') for d in range(N_PARAMS)],
    prevent_initial_call=True,
)
def handle_atten_impact(n_clicks, quantity, tracers, include_ratios, idef, mode, density,
                        interp_enable, interp_n, scan_dir, rtol, obs_limit, *slider_values):
    if not n_clicks:
        raise PreventUpdate
    with state._probe_job_lock:
        if state._atten_progress['running']:
            return (html.Span('Already running…', className='kosma-muted'), False,
                    {'display': 'block'},
                    {'width': f'{int(100 * state._atten_progress["frac"])}%'},
                    state._atten_progress['message'] or 'Working…', True)
        state._atten_progress.update(running=True, frac=0.0, message='Starting…', error=None)
    kwargs = dict(
        quantity=quantity, tracers=tracers, include_ratios='on' in (include_ratios or []),
        slider_values=list(slider_values), idef=idef, mode=mode or 'single', density=density,
        interp_n=_ai_val(interp_n, 60, int) if 'on' in (interp_enable or []) else None,
        scan_direction=_parse_shift_scan_direction(scan_dir),
        match_rtol=_parse_shift_rtol(rtol), obs_limit=_parse_optional_float(obs_limit),
    )
    threading.Thread(target=_run_atten_impact_worker, args=(kwargs,), daemon=True).start()
    return (html.Span([html.Span('Computing', className='status-chip'),
                       html.Span('  Reading both grids and running the shift search…',
                                 className='kosma-muted', style={'marginLeft': '10px'})]),
            False, {'display': 'block'}, {'width': '0%'}, 'Starting…', True)


@app.callback(
    Output('ai-progress-fill', 'style', allow_duplicate=True),
    Output('ai-progress-label', 'children', allow_duplicate=True),
    Output('ai-progress-wrap', 'style', allow_duplicate=True),
    Output('ai-progress-interval', 'disabled', allow_duplicate=True),
    Output('ai-status', 'children', allow_duplicate=True),
    Output('ai-state', 'data'),
    Output('ai-btn-compute', 'disabled', allow_duplicate=True),
    Input('ai-progress-interval', 'n_intervals'),
    State('ai-state', 'data'),
    prevent_initial_call=True,
)
def poll_atten_impact_progress(_n, store):
    snap = _probe_snapshot(state._atten_progress)
    pct = int(round(100.0 * float(snap.get('frac') or 0.0)))
    label = f'{pct}%  ·  {snap["message"]}' if snap.get('message') else f'{pct}%'
    wrap = {'display': 'block'}
    if snap.get('running'):
        return {'width': f'{pct}%'}, label, wrap, False, dash.no_update, dash.no_update, True
    if snap.get('token') == snap.get('seen_token'):
        raise PreventUpdate
    with state._probe_job_lock:
        state._atten_progress['seen_token'] = snap['token']
    if snap.get('error'):
        err = html.Span(f'✗  {snap["error"]}', style={'color': '#d62728', 'fontWeight': '600'})
        return {'width': f'{pct}%'}, label, wrap, True, err, (store or 0) + 1, False
    pixels = state._atten_results.get('pixels')
    n_sp = pixels['species'].nunique() if pixels is not None else 0
    status = html.Span(f'Done — {n_sp} tracers, {len(pixels) if pixels is not None else 0} '
                       'cells. Thresholds below now apply instantly.', className='kosma-muted')
    return {'width': '100%'}, '100%  ·  Done', wrap, True, status, (store or 0) + 1, False


def _ai_val(value, default, cast=float):
    try:
        v = cast(value)
    except (TypeError, ValueError):
        return default
    return v if np.isfinite(v) else default


def _ai_shift_edges(text):
    try:
        vals = sorted(float(p) for p in str(text or '').replace(';', ',').split(',') if p.strip())
    except ValueError:
        vals = []
    return [v for v in vals if v > 0] or [0.1, 0.3, 0.5, 1.0]


def _ai_table(df, columns, *, drop=(), max_rows=40, empty='Nothing to show.'):
    rows = df.to_dict('records') if df is not None and len(df) else []
    cols = [c for c in columns if c[0] not in drop and (not rows or c[0] in rows[0])]
    return _probe_table(rows, cols, max_rows=max_rows, empty=empty)


_AI_SUMMARY_COLS = [
    ('species', 'Species', ''), ('n_cells', 'Cells', 'int'), ('n_valid', 'With a model', 'int'),
    ('median_abs_shift_dex', 'median |Δ|', 'score'), ('mean_abs_shift_dex', 'mean |Δ|', 'score'),
    ('std_abs_shift_dex', 'std |Δ|', 'score'),
    ('max_abs_shift_dex', 'max |Δ|', 'score'), ('frac_observable', 'Observable', 'pct'),
]
_AI_WINNER_COLS = [
    ('n', 'n_H', 'phys'), ('n_bin', 'n_H bin', ''), ('x_bin', 'ζ bin', ''), ('y_bin', 'χ bin', ''),
    ('species', 'Winner', ''), ('median_abs_shift_dex', 'median |Δ|', 'score'),
    ('n_models', 'Cells', 'int'),
]
_AI_TOP_COLS = [
    ('species', 'Species', ''), ('n', 'n_H', 'phys'), ('x', 'ζ', 'phys'), ('y', 'χ', 'phys'),
    ('shift_dex', 'Δ [dex]', 'score'), ('slope_dex', 'S', 'score'),
    ('value_ref', 'Reference', 'phys'), ('value_atten', 'Attenuated', 'phys'),
]
_AI_RESPONSE_COLS = [
    ('species', 'Species', ''), ('error_dex', 'ζ error', 'err'), ('error_p10', 'p10', 'score'),
    ('error_p90', 'p90', 'score'), ('frac_observable', 'Observable', 'pct'),
    ('response_dex', 'R', 'score'), ('abs_response_dex', '|R|', 'score'),
    ('fuv_swing_dex', 'Swing', 'score'),
    ('g0_swing_dex', 'χ swing', 'score'), ('n_swing_dex', 'n_H swing', 'score'),
    ('fuv_trend', 'Trend', 'score'), ('cr_dominated', 'CR-dom.', 'bool'),
    ('den_contrib', 'den_contrib', 'score'),
    ('ranked', 'Left panel', 'bool'), ('probe_ranked', 'Right panel', 'bool'),
]
_AI_VERDICT_COLS = [
    ('species', 'Species', ''), ('verdict', 'Verdict', 'verdict'), ('answer', 'Answer', ''),
    ('cr_led', 'c', 'bool'), ('matters', 'm', 'bool'),
    ('frac_observable', 'Observable', 'pct'),
    ('error_dex', 'ζ error', 'err'), ('error_p90', 'p90', 'score'),
    ('response_dex', 'R', 'score'), ('abs_response_dex', '|R|', 'score'),
    ('fuv_swing_dex', 'Swing', 'score'),
    ('g0_swing_dex', 'χ swing', 'score'), ('n_swing_dex', 'n_H swing', 'score'),
    ('fuv_trend', 'Trend', 'score'),
    ('f_att', 'f_att', 'score'), ('n_cells', 'Cells', 'int'),
]
_AI_ZETA_COLS = [
    ('label', 'Species', ''), ('best_regime', 'Best regime', ''), ('zeta_range', 'ζ range', ''),
    ('zeta_observable', 'ζ observable', ''), ('chi_observable', 'χ observable', ''),
    ('verdict', 'Verdict', 'verdict'), ('abs_response_dex', '|R|', 'score'),
    ('fuv_swing_dex', 'Swing', 'score'), ('error_dex', 'ζ error', 'err'),
    ('frac_observable', 'Observable', 'pct'), ('whole_grid_verdict', 'Whole grid', 'verdict'),
    ('cr_led_regimes', 'CR-led in', ''),
]
_AI_IMPACT_COLS = [
    ('rank', 'Rank', 'int'), ('species', 'Species', ''),
    ('median_box_error_dex', 'median |Δ| over boxes', 'score'),
    ('median_box_abs_response_dex', 'median |R| over boxes', 'score'),
    ('mean_box_error_dex', 'mean |Δ| over boxes', 'score'),
    ('mean_box_abs_response_dex', 'mean |R| over boxes', 'score'),
    ('n_boxes', 'Boxes', 'int'), ('shown', 'Drawn', 'bool'),
]
_AI_BEST_REGIME_COLS = [
    ('species', 'Species', ''), ('cube_verdict', 'Whole cube', 'verdict'),
    ('n_crir_probe', 'Robust-probe boxes', 'int'), ('n_cr_led', 'CR-led boxes', 'int'),
    ('crir_probe_regimes', 'Robust probe in', ''), ('cr_led_regimes', 'CR-led in', ''),
]
_AI_SCOPE_COLS = [
    ('species', 'Species', ''), ('scope', 'Scope', ''), ('conditional_on', 'Depends on', ''),
    ('n_boxes_responding', 'Responding', 'int'), ('n_boxes', 'Boxes', 'int'),
    ('boxes_probe', 'Probe in', 'int'), ('median_abs_response_dex', 'median |R|', 'score'),
    ('within_ratio', 'χ swing / |R|', 'score'), ('within_n_ratio', 'n_H swing / |R|', 'score'),
    ('between_ratio', 'between / |R|', 'score'), ('between_n_dex', 'Δ over n_H', 'score'),
    ('between_chi_dex', 'Δ over χ', 'score'), ('between_zeta_dex', 'Δ over ζ', 'score'),
    ('r_fatt_corr', 'corr(R, f_att)', 'score'), ('r_per_fatt_dex', 'R / f_att', 'score'),
]
_AI_ENV_TALLY_COLS = [
    ('species', 'Species', ''), ('best_box_answer', 'Answer', ''),
    ('boxes_probe', 'Probe in', 'score'), ('boxes_cr_led', 'CR-led in', 'score'),
    ('boxes_fuv', 'FUV in', 'score'), ('boxes_graded', 'Graded boxes', 'score'),
    ('best_box', 'Best environment', ''), ('verdict', 'Verdict there', 'verdict'),
    ('abs_response_dex', '|R|', 'score'), ('g0_swing_dex', 'χ swing', 'score'),
    ('n_swing_dex', 'n_H swing', 'score'), ('error_dex', 'ζ error', 'err'),
]
_AI_OBSERVER_COLS = [
    ('species', 'Species', ''), ('environment', 'Box', ''),
    ('Delta_med', 'Δ', 'err'), ('Delta_lin_med', 'Δ_lin', 'err'),
    ('lin_ratio_med', 'lin_ratio', 'err'), ('S_zeta_med', 'S_ζ', 'err'),
    ('S_chi_med', 'S_χ', 'err'), ('r_med', 'r', 'err'), ('D_med', 'D', 'err'),
    ('frac_zero', 'unmatched', 'pct'), ('frac_flat', 'flat', 'pct'),
    ('f_att', 'f_att', 'err'),
    ('log_N_H', 'log N_H', 'err'), ('reliable', 'Reliable', 'bool'),
]
_AI_RENDER_OUTPUTS = [
    ('ai-notes', 'children'), ('ai-step1-figs', 'children'),
    ('ai-fig-winner', 'figure'), ('ai-tbl-summary', 'children'), ('ai-tbl-winners', 'children'),
    ('ai-tbl-top', 'children'), ('ai-step2-figs', 'children'),
    ('ai-tbl-response', 'children'), ('ai-tally', 'children'), ('ai-tbl-tracers', 'children'),
    ('ai-tbl-problematic', 'children'), ('ai-tbl-verdicts', 'children'),
    ('ai-tbl-followup', 'children'),
    ('ai-fig-zeta', 'figure'), ('ai-tbl-zeta', 'children'),
    ('ai-render', 'data'),
]
# Filled only while the "3-D environments" sub-tab is open (the slow part).
_AI_RENDER_3D_OUTPUTS = [
    ('ai-3d-wrap', 'style'), ('ai-3d-hint', 'style'),
    ('ai-fig-env-matrix', 'figure'), ('ai-tbl-best-regimes', 'children'),
    ('ai-tbl-env-tally', 'children'),
    ('ai-fig-impact-d', 'figure'),
    ('ai-fig-impact', 'figure'), ('ai-tbl-impact', 'children'),
    ('ai-fig-scope', 'figure'), ('ai-tbl-scope', 'children'),
    ('ai-tbl-observer', 'children'),
    ('ai-box-species', 'options'), ('ai-box-species', 'value'),
    ('ai-render-3d', 'data'),
]


@app.callback(
    *[Output(cid, prop) for cid, prop in _AI_RENDER_OUTPUTS],
    Input('ai-state', 'data'),
    Input('ai-shift-edges', 'value'),
    Input('ai-response-floor', 'value'),
    Input('ai-min-error', 'value'),
    Input('ai-max-species', 'value'),
    Input('ai-nx-bins', 'value'),
    Input('ai-ny-bins', 'value'),
    Input('ai-top-models', 'value'),
    Input('ai-probe-scale', 'value'),
    Input('ai-probe-min', 'value'),
    Input('ai-probe-max', 'value'),
    Input('ai-profile-scale', 'value'),
    Input('ai-zeta-bins', 'value'),
    Input('ai-filters', 'value'),
    Input('ai-env-n', 'value'),
    Input('ai-env-chi', 'value'),
    Input('ai-env-zeta', 'value'),
    Input('plot-theme', 'value'),
    State('ai-render', 'data'),
)
def render_atten_impact(_state, shift_edges, response_floor, min_error,
                        max_species, nx_bins, ny_bins, top_models,
                        probe_scale, probe_min, probe_max, profile_scale, zeta_bins, filters,
                        env_n, env_chi, env_zeta, plot_theme, render_n):
    theme = _parse_plot_theme(plot_theme)
    t = _theme_colors(theme)
    blank = placeholder_fig('Compute to fill this figure', theme=theme)
    blank_tbl = _probe_table([], [], empty='Compute to fill this table.')
    out = {
        'ai-notes': [], 'ai-tally': [], 'ai-render': (render_n or 0) + 1,
    }
    for cid, prop in _AI_RENDER_OUTPUTS:
        out.setdefault(cid, blank if prop == 'figure' else blank_tbl)

    def _result():
        return tuple(out[cid] for cid, _prop in _AI_RENDER_OUTPUTS)

    pixels = (state._atten_results or {}).get('pixels')
    if pixels is None:
        return _result()

    flags = filters or []
    three_d = state._atten_results.get('mode') == '3d'
    summary_kw = dict(
        shift_abs_edges=_ai_shift_edges(shift_edges),
        exclude_ice='ice' in flags, exclude_isotopologues='iso' in flags,
        n_x_bins=_ai_val(nx_bins, 4, int), n_y_bins=_ai_val(ny_bins, 4, int),
        n_top_models=_ai_val(top_models, 8, int),
        n_top_summary_species=None,  # step 1 draws them all, split over figures
    )
    response_kw = dict(max_species=None)  # step 2 draws them all, split over figures
    reconcile_kw = dict(response_floor_dex=_ai_val(response_floor, 0.1),
                        min_error_dex=_ai_val(min_error, 0.3))
    try:
        if three_d:  # one bin setting for step 1 and the environments
            summary_kw['regime_edges'] = {'n': ac.parse_axis_edges(env_n, pixels['n']),
                                          'y': ac.parse_axis_edges(env_chi, pixels['y']),
                                          'x': ac.parse_axis_edges(env_zeta, pixels['x'])}
        # Per-box grading is left to the 3-D sub-tab (render_atten_3d).
        wf = ac.run_workflow(pixels, summary_kw=summary_kw, response_kw=response_kw,
                             reconcile_kw=reconcile_kw,
                             require_catalog=three_d and 'catalog' in flags)
    except ValueError as exc:
        out['ai-notes'] = html.P(f'✗  {exc}', style={'color': '#d62728'})
        return _result()
    state._atten_results['workflow'] = wf
    state._atten_results['kw'] = (summary_kw, wf['response_kw'], reconcile_kw)

    fmt = format_species_html
    summary, table = wf['summary'], wf['response']['table']
    verdicts = wf['verdicts']
    where =(f'3-D: {pixels["i_n"].nunique()} density slices' if three_d
             else f'n_H = {pr.format_phys(float(pixels["n"].iloc[0]))} cm⁻³')
    notes = [f'{pixels["species"].nunique()} tracers · {len(pixels)} cells · {where} · scan '
             f'{state._atten_results.get("scan_direction")} · '
             f'{"isotopologues excluded" if "iso" in flags else "isotopologues included"}'
             + ('' if state._atten_results.get('interp') else ' · native models (no resampling)')]
    if state._atten_results.get('missing_overlay'):
        notes.append('No attenuated models for: '
                     + ', '.join(map(str, state._atten_results['missing_overlay'][:12])) + '.')
    if three_d and 'f_att' not in pixels.columns:
        notes.append('No CR-attenuated mass fraction f_att: load the attenuated grid as HDF5 '
                     'overlay to mark environments where attenuation never switched on.')
    notes += wf['notes'] + summary['notes'] + wf['response']['notes']
    out['ai-notes'] = html.Ul([html.Li(n) for n in notes], className='kosma-muted',
                              style={'fontSize': '12px', 'margin': '0 0 10px 18px'})

    per_figure = _ai_val(max_species, 10, int)

    def _tag(i, pages):
        return f'  ·  {i + 1}/{len(pages)}' if len(pages) > 1 else ''

    species_all = summary['species_summary']
    step1_pages = ac.species_pages(species_all, None, per_figure)
    scale_species = list(species_all.get('species', []))
    step1 = []
    for i, page in enumerate(step1_pages):
        kw = dict(species=list(page.get('species', [])), theme=t, fmt=fmt,
                  scale_species=scale_species, page=_tag(i, step1_pages))
        step1 += [dcc.Graph(figure=ac.fig_shift_bars(summary, **kw), config=_GRAPH_CFG),
                  dcc.Graph(figure=ac.fig_regime_heatmaps(summary, **kw), config=_GRAPH_CFG)]
    out['ai-step1-figs'] = step1
    out['ai-fig-winner'] = ac.fig_winner_map(summary, theme=t, fmt=fmt)
    out['ai-tbl-summary'] = _ai_table(summary['species_summary'], _AI_SUMMARY_COLS, max_rows=60)
    drop_n = () if three_d else ('n',)
    out['ai-tbl-winners'] = _ai_table(summary['regime_winners'], _AI_WINNER_COLS, drop=drop_n,
                                      max_rows=60)
    out['ai-tbl-top'] = _ai_table(summary['top_models'], _AI_TOP_COLS, drop=drop_n,
                                  max_rows=80)
    err_pages = ac.species_pages(table, 'ranked', per_figure)
    probe_pages = ac.species_pages(table, 'probe_ranked', per_figure, by='abs_response_dex')
    err_all, probe_all = pd.concat(err_pages), pd.concat(probe_pages)

    step2 = []
    for i in range(max(len(err_pages), len(probe_pages))):
        # Square figures (height fixed in atten_compare, width capped here) side by side.
        # Probe panel is wider: its legend sits to the right of the square plot.
        row = []
        if i < len(err_pages):
            row.append((ac.fig_error_bars(err_pages[i], theme=t, fmt=fmt, scale_table=err_all,
                                          page=_tag(i, err_pages)), 560, 680))
        if i < len(probe_pages):
            row.append((ac.fig_probe_plane(
                probe_pages[i], response_floor_dex=reconcile_kw['response_floor_dex'],
                axis_scale=probe_scale or 'log', axis_min=_ai_val(probe_min, None),
                axis_max=_ai_val(probe_max, None), theme=t, fmt=fmt,
                swing_label='χ swing of R (at fixed n_H)' if three_d else 'χ swing of R',
                scale_table=probe_all, page=_tag(i, probe_pages)), 760, 920))
        step2.append(html.Div(
            [html.Div(dcc.Graph(figure=f, config=_GRAPH_CFG),
                      style={'flex': f'1 1 {w}px', 'maxWidth': f'{mw}px'}) for f, w, mw in row],
            style={**_AI_ROW, 'gap': '16px'}))
        if i < len(probe_pages):
            step2.append(dcc.Graph(config=_GRAPH_CFG, figure=ac.fig_profiles(
                probe_pages[i], wf['response']['profiles'], x_scale=profile_scale or 'log',
                theme=t, fmt=fmt, page=_tag(i, probe_pages))))
    out['ai-step2-figs'] = step2
    out['ai-tbl-response'] = _ai_table(
        table, _AI_RESPONSE_COLS, max_rows=60,
        drop=() if three_d else ('g0_swing_dex', 'n_swing_dex'))

    counts = verdicts['table']['verdict'].value_counts()
    out['ai-tally'] = [
        html.Span(f'{v}: {int(counts[v])}', style={
            'background': ac.VERDICT_COLORS[v], 'color': '#0f172a', 'padding': '3px 10px',
            'borderRadius': '12px', 'fontSize': '12px', 'fontWeight': '600'})
        for v in ac.VERDICT_ORDER if v in counts]
    drop_3d = () if three_d else ('g0_swing_dex', 'n_swing_dex')
    out['ai-tbl-tracers'] = _ai_table(verdicts['tracers'], _AI_VERDICT_COLS, drop=drop_3d,
                                      empty='No CR-led species with these thresholds.')
    out['ai-tbl-problematic'] = _ai_table(verdicts['problematic'], _AI_VERDICT_COLS,
                                          drop=drop_3d, empty='No species with a ζ error.')
    out['ai-tbl-verdicts'] = _ai_table(verdicts['table'], _AI_VERDICT_COLS, drop=drop_3d,
                                       max_rows=80)
    probes = set(verdicts['table'].loc[verdicts['table']['verdict'] == 'robust attenuation probe', 'species'])
    winners = summary['regime_winners']
    follow = winners[winners['species'].isin(probes)] if len(winners) else winners
    out['ai-tbl-followup'] = _ai_table(
        follow, _AI_WINNER_COLS, drop=drop_n,
        empty='No robust attenuation probe wins a step-1 regime — the winner map ranks |Δ| alone, so the '
              'regime leaders may be G0-modulated species.')

    try:
        zr = ac.zeta_regime_verdicts(wf['pixels'], _ai_val(zeta_bins, 3, int), summary_kw,
                                     wf['response_kw'],
                                     reconcile_kw, whole=verdicts['table'])
    except ValueError as exc:
        zr = None
        out['ai-tbl-zeta'] = _probe_table([], [], empty=str(exc))
    if zr is not None and len(zr['regimes']):
        best = zr['best']
        out['ai-fig-zeta'] = ac.fig_verdict_matrix(
            zr['regimes'], col_key='regime', col_order=zr['levels'],
            col_labels=[f'{lv}<br>{zr["edges"][k]:.0e}–{zr["edges"][k + 1]:.0e}'
                        for k, lv in enumerate(zr['levels'])],
            species=(best['species'].tolist()[:40] if len(best)
                     else verdicts['table']['species'].tolist()[:40]),
            theme=t, fmt=fmt, title='Verdict per ζ regime', annot_col='abs_response_dex')
        out['ai-tbl-zeta'] = _ai_table(best, _AI_ZETA_COLS, max_rows=60,
                                       empty='No species is CR-led in any ζ regime.')

    return _result()


@app.callback(
    *[Output(cid, prop) for cid, prop in _AI_RENDER_3D_OUTPUTS],
    Input('ai-render', 'data'),
    Input('ai-subtabs', 'value'),
    Input('ai-min-f-att', 'value'),
    Input('ai-impact-metric', 'value'),
    Input('ai-impact-top', 'value'),
    Input('ai-impact-exclude', 'value'),
    Input('ai-impact-pair', 'value'),
    Input('ai-d-grid', 'value'),
    Input('plot-theme', 'value'),
    # Bins are State: changing them re-renders step 1, whose ai-render fires this callback.
    State('ai-env-n', 'value'),
    State('ai-env-chi', 'value'),
    State('ai-env-zeta', 'value'),
    State('ai-box-species', 'value'),
    State('ai-render-3d', 'data'),
)
def render_atten_3d(render_n, subtab, min_f_att, impact_metric, impact_top, impact_exclude,
                    impact_pair, d_grid, plot_theme, env_n, env_chi, env_zeta, box_current,
                    render3d_n):
    """The 3-D sub-tab: per-box grading, only while that sub-tab is open."""
    if subtab != 'ai-3d':
        raise PreventUpdate
    theme = _parse_plot_theme(plot_theme)
    t = _theme_colors(theme)
    blank = placeholder_fig('Compute in 3-D mode to fill this figure', theme=theme)
    blank_tbl = _probe_table([], [], empty='Compute in 3-D mode to fill this table.')
    out = {'ai-3d-wrap': {'display': 'none'}, 'ai-3d-hint': {'display': 'block'},
           'ai-box-species.options': [], 'ai-box-species.value': [],
           'ai-render-3d': (render3d_n or 0) + 1}

    def _key(cid, prop):
        return f'{cid}.{prop}' if cid == 'ai-box-species' else cid
    for cid, prop in _AI_RENDER_3D_OUTPUTS:
        out.setdefault(_key(cid, prop), blank if prop == 'figure' else blank_tbl)

    def _result():
        return tuple(out[_key(cid, prop)] for cid, prop in _AI_RENDER_3D_OUTPUTS)

    wf = (state._atten_results or {}).get('workflow')
    if not wf or state._atten_results.get('mode') != '3d' or 'kw' not in state._atten_results:
        return _result()
    pixels, verdicts = wf['pixels'], wf['verdicts']
    summary_kw, response_kw, reconcile_kw = state._atten_results['kw']
    fmt = format_species_html
    f_att_min = _ai_val(min_f_att, 0.0)
    # Grading is the slow part: redo it only when the cells, thresholds or bins changed.
    key = (render_n, str(env_n), str(env_chi), str(env_zeta))
    if (state._atten_results.get('cache_3d') or (None,))[0] != key:
        try:
            edges = {'n': ac.parse_axis_edges(env_n, pixels['n']),
                     'y': ac.parse_axis_edges(env_chi, pixels['y']),
                     'x': ac.parse_axis_edges(env_zeta, pixels['x'])}
        except ValueError as exc:
            out['ai-3d-hint'] = {'display': 'block', 'color': '#d62728'}
            out['ai-tbl-best-regimes'] = _probe_table([], [], empty=f'Bad bin edges: {exc}')
            return _result()
        wf['environments'] = ac.environment_verdicts(pixels, edges, summary_kw, response_kw,
                                                     reconcile_kw)
        wf['env_edges'] = edges
        wf.pop('observer', None)
        state._atten_results['cache_3d'] = (key,)
    out['ai-3d-wrap'], out['ai-3d-hint'] = {'display': 'block'}, {'display': 'none'}

    env = wf.get('environments') or {}
    if env.get('table') is not None and len(env['table']):
        env_labels = [e['label'] for e in env['environments'] if e['label'] in env['views']]
        best_boxes = ac.best_regimes(env['table'], verdicts['table'])
        n_levels = max(len({e['levels'].get('n_level') for e in env['environments']}), 1)
        out['ai-fig-env-matrix'] = ac.fig_verdict_matrix(
            env['table'], col_key='environment', col_order=env_labels,
            col_labels=ac.env_col_labels(env['environments'], env_labels),
            # KoSens: species CR-led somewhere, most CRIR-probe boxes first.
            species=(best_boxes['species'].tolist()
                     or verdicts['table']['species'].tolist())[:40], theme=t, fmt=fmt,
            title='Verdict per environment (n_H · χ · ζ)', env_info=env['environments'],
            group=len(env_labels) // n_levels if n_levels > 1 else None)
        out['ai-tbl-best-regimes'] = _ai_table(
            best_boxes, _AI_BEST_REGIME_COLS, max_rows=60,
            empty='No species is CR-led in any box.')
        out['ai-tbl-env-tally'] = _ai_table(
            ac.regime_tally(env['table']), _AI_ENV_TALLY_COLS, max_rows=60,
            empty='No environment could be graded with these thresholds.')
        impact_kw = dict(
            metric=impact_metric or 'error_dex', min_f_att=f_att_min,
            top_n=_ai_val(impact_top, 15, int),
            exclude_species=[p.strip() for p in str(impact_exclude or '').split(',')
                             if p.strip()])
        d_grid = d_grid or 'native'
        obs_by_grid = wf.setdefault('observer', {})
        if d_grid not in obs_by_grid and state._atten_results.get('ref_cubes'):
            # Without a separate native grid (resampling off) both choices are this one.
            src = (d_grid == 'native' and state._atten_results.get('native')) or {
                'pixels': pixels, 'ref_cubes': state._atten_results['ref_cubes']}
            graded = src['pixels'][src['pixels']['species'].isin(set(pixels['species']))]
            obs_by_grid[d_grid] = ac.observer_error_table(graded, src['ref_cubes'],
                                                          wf['env_edges'])
        obs_tab = obs_by_grid.get(d_grid)
        if obs_tab is not None and len(obs_tab):
            # KoSens notebook: D matrix first; its rows fix the |Δ| matrix's rows.
            d_kw = {**impact_kw, 'metric': 'D_med'}
            out['ai-fig-impact-d'] = ac.fig_impact_matrix(obs_tab, env['environments'],
                                                          theme=t, fmt=fmt, **d_kw)
            if impact_pair and 'on' in impact_pair:
                d_rank = ac.impact_ranking(obs_tab, env['environments'], **d_kw)[1]
                impact_kw['species_order'] = d_rank.loc[d_rank['shown'], 'species'].tolist()
        out['ai-fig-impact'] = ac.fig_impact_matrix(env['table'], env['environments'],
                                                    theme=t, fmt=fmt, **impact_kw)
        out['ai-tbl-impact'] = _ai_table(
            ac.impact_ranking(env['table'], env['environments'], **impact_kw)[1],
            _AI_IMPACT_COLS, max_rows=60)
        floor = reconcile_kw['response_floor_dex']
        scope = ac.probe_scope(env['table'], min_f_att=f_att_min, response_floor_dex=floor)
        out['ai-fig-scope'] = ac.fig_probe_scope(scope, response_floor_dex=floor, theme=t,
                                                 fmt=fmt)
        out['ai-tbl-scope'] = _ai_table(scope, _AI_SCOPE_COLS, max_rows=80,
                                        empty='No graded box.')
        out['ai-tbl-observer'] = _ai_table(
            obs_tab if obs_tab is not None else pd.DataFrame(), _AI_OBSERVER_COLS,
            max_rows=120, empty='No cells to tabulate.')
        box_species = scope['species'].tolist() if len(scope) else []
        out['ai-box-species.options'] = [{'label': sp, 'value': sp} for sp in box_species]
        kept = [sp for sp in _as_str_list(box_current) if sp in box_species]
        cond = scope.loc[scope['scope'] == 'conditional probe', 'species'].tolist() \
            if len(scope) else []
        out['ai-box-species.value'] = kept or (cond or box_species)[:3]
        state._atten_results['box_kw'] = dict(min_f_att=f_att_min, response_floor_dex=floor)
    return _result()


@app.callback(
    Output('ai-env-pick', 'data'),
    Output('ai-env-legend', 'figure'),
    Output('ai-env-name', 'children'),
    Input('ai-env-legend', 'clickData'),
    Input('ai-render-3d', 'data'),
    Input('plot-theme', 'value'),
    State('ai-env-pick', 'data'),
)
def pick_atten_environment(click, _render, plot_theme, current):
    t = _theme_colors(_parse_plot_theme(plot_theme))
    env = ((state._atten_results or {}).get('workflow') or {}).get('environments') or {}
    info, views = env.get('environments') or [], env.get('views') or {}
    labels = [e['label'] for e in info if e['label'] in views]
    if not labels:
        return None, ac.empty_fig('Compute in 3-D mode to fill this legend.', t), ''
    trigger = (dash.callback_context.triggered[0]['prop_id']
               if dash.callback_context.triggered else '')
    hit = click['points'][0].get('x') if click and trigger.startswith('ai-env-legend') else None
    selected = next((e for e in (hit, current) if e in labels), labels[0])
    return (selected, ac.fig_env_picker(info, labels, selected, theme=t),
            ac.env_col_labels(info, [selected])[0].replace('<br>', '  ·  '))


@app.callback(
    Output('ai-env-tracers', 'children'),
    Output('ai-env-problematic', 'children'),
    Input('ai-env-pick', 'data'),
    Input('ai-render-3d', 'data'),
)
def render_atten_environment(env, _render):
    wf = (state._atten_results or {}).get('workflow') or {}
    views = ((wf.get('environments') or {}).get('views') or {}).get(env)
    if not views:
        blank = _probe_table([], [], empty='Compute in 3-D mode, then pick an environment.')
        return blank, blank
    return (_ai_table(views['tracers'], _AI_VERDICT_COLS,
                      empty='No CR-led species in this environment.'),
            _ai_table(views['problematic'], _AI_VERDICT_COLS,
                      empty='No species with a ζ error here.'))


@app.callback(
    Output('ai-box-figs', 'children'),
    Input('ai-box-species', 'value'),
    Input('ai-slice-metric', 'value'),
    Input('ai-render-3d', 'data'),
    Input('plot-theme', 'value'),
)
def render_atten_boxes(species, metric, _render, plot_theme):
    t = _theme_colors(_parse_plot_theme(plot_theme))
    wf = (state._atten_results or {}).get('workflow') or {}
    env = (wf.get('environments') or {}).get('table')
    kw = (state._atten_results or {}).get('box_kw') or {}
    species = _as_str_list(species)
    if env is None or not len(env) or not species:
        return html.P('Compute in 3-D mode, then pick species.', className='kosma-muted')
    cube = (wf.get('verdicts') or {}).get('table')
    rows = []
    for sp in species:
        figs = (ac.fig_probe_boxes(env, cube, sp, theme=t, fmt=format_species_html, **kw),
                ac.fig_response_slices(env, sp, metric=metric or 'response_dex',
                                       min_f_att=kw.get('min_f_att', 0.0), theme=t,
                                       fmt=format_species_html))
        rows.append(html.Div(
            [html.Div(dcc.Graph(figure=f, config=_GRAPH_CFG),
                      style={'flex': f'1 1 {w}px', 'maxWidth': f'{mw}px'})
             for f, (w, mw) in zip(figs, ((620, 760), (700, 1100)))],
            style={**_AI_ROW, 'gap': '16px'}))
    return rows
