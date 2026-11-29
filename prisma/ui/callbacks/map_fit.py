"""Callbacks of the Map fit tab."""
import os

import dash
from dash import ALL, html, Input, MATCH, Output, State
from dash.exceptions import PreventUpdate

from prisma.core import grid_fit as gf
from prisma import state
from prisma.constants import SIMLINE_DEFAULT_IDEF
from prisma.core.axes import _parse_grid_colorscale, _parse_plot_theme
from prisma.core.probe_jobs import _probe_snapshot
from prisma.core.grid_scan import run_map_fit_job
from prisma.ui.figures.base import placeholder_fig
from prisma.ui.app_instance import app
from prisma.ui.file_dialogs import _FITS_FILETYPES, _native_pick_file
from prisma.ui.components import _fit_line_row


@app.callback(
    Output('fit-available-lines', 'children'),
    Output('fit-line-keys', 'data'),
    Input('simline-state', 'data'),
    Input('fit-idef', 'value'),
)
def update_fit_available_lines(_simline_state, idef):
    if not state._simline:
        return 'Load line intensities on the Load tab to see available line keys.', []
    keys = gf.list_fit_line_keys(state._simline, idef or SIMLINE_DEFAULT_IDEF)
    if not keys:
        return 'No transitions found for the selected intensity units.', []
    preview = ', '.join(keys[:12])
    suffix = f' … (+{len(keys) - 12} more)' if len(keys) > 12 else ''
    return html.Span([
        html.Strong(f'{len(keys)} lines available'),
        html.Span(f' (e.g. {preview}{suffix}). Each line is named by its transition and '
                  'rest frequency; type in the Line field to filter, or type A/B for an '
                  'observed ratio map.'),
    ]), keys


@app.callback(
    Output({'type': 'fit-line', 'index': MATCH}, 'options'),
    Input('fit-line-keys', 'data'),
    Input({'type': 'fit-line', 'index': MATCH}, 'search_value'),
    State({'type': 'fit-line', 'index': MATCH}, 'value'),
)
def fit_line_options(keys, search, value):
    """Loaded line keys, plus a typed or chosen ``A/B`` ratio name."""
    keys = list(keys or [])
    for extra in (value, (search or '').strip()):
        if extra and gf.is_ratio_name(extra) and extra not in keys:
            keys.append(extra)
    return [{'label': k, 'value': k} for k in keys]


@app.callback(
    Output('fit-line-rows', 'children'),
    Input('btn-fit-add-line', 'n_clicks'),
    Input('btn-fit-add-maps', 'n_clicks'),
    Input({'type': 'fit-row-del', 'index': ALL}, 'n_clicks'),
    State('fit-line-rows', 'children'),
    State({'type': 'fit-line', 'index': ALL}, 'value'),
    State({'type': 'fit-map', 'index': ALL}, 'value'),
    prevent_initial_call=True,
)
def edit_fit_line_rows(_n_add, _n_maps, _n_del, rows, lines, maps):
    """Add a Map-fit line row (or one row per picked map), or remove a row."""
    trig = dash.callback_context.triggered_id
    rows = list(rows or [])
    nxt = max((r['props']['id']['index'] for r in rows), default=-1) + 1
    if trig == 'btn-fit-add-line':
        return rows + [_fit_line_row(nxt)]
    if trig == 'btn-fit-add-maps':
        start = next((m for m in maps if m), '')
        picked = _native_pick_file('Select observed 2-D FITS maps (one line each)',
                                   start, _FITS_FILETYPES, multiple=True)
        paths = [os.path.abspath(os.path.expanduser(p.strip()))
                 for p in (picked or '').splitlines() if p.strip()]
        if not paths:
            raise PreventUpdate
        # Blank rows (no line, no map) are replaced by the picked maps.
        kept = [r for r, ln, mp in zip(rows, lines, maps) if ln or (mp or '').strip()]
        return kept + [_fit_line_row(nxt + i, p) for i, p in enumerate(paths)]
    if isinstance(trig, dict) and any(t['value'] for t in dash.callback_context.triggered):
        kept = [r for r in rows if r['props']['id']['index'] != trig['index']]
        return kept or [_fit_line_row(nxt)]
    raise PreventUpdate


def _fit_row_browse(n_clicks, current, title):
    if not n_clicks:
        raise PreventUpdate
    picked = _native_pick_file(title, current, _FITS_FILETYPES)
    if not picked:
        raise PreventUpdate
    return os.path.abspath(os.path.expanduser(picked))


@app.callback(
    Output({'type': 'fit-map', 'index': MATCH}, 'value'),
    Input({'type': 'fit-map-browse', 'index': MATCH}, 'n_clicks'),
    State({'type': 'fit-map', 'index': MATCH}, 'value'),
    prevent_initial_call=True,
)
def browse_fit_map(n_clicks, current):
    return _fit_row_browse(n_clicks, current, 'Select the observed 2-D FITS map')


@app.callback(
    Output({'type': 'fit-err', 'index': MATCH}, 'value'),
    Input({'type': 'fit-err-browse', 'index': MATCH}, 'n_clicks'),
    State({'type': 'fit-err', 'index': MATCH}, 'value'),
    State({'type': 'fit-map', 'index': MATCH}, 'value'),
    prevent_initial_call=True,
)
def browse_fit_err(n_clicks, current, map_path):
    try:
        float(current)
        current = ''  # a number is not a folder; start next to the map instead
    except (TypeError, ValueError):
        pass
    return _fit_row_browse(n_clicks, current or map_path, 'Select the error FITS map')


def _chi2_detail_figure(figs, key, default_msg, *, theme='light'):
    """Return a chi² analysis figure or a themed placeholder."""
    fig = figs.get(key)
    if fig is not None:
        return fig
    return placeholder_fig(default_msg, theme=theme)


@app.callback(
    Output('fit-status', 'children'),
    Output('fit-state', 'data'),
    Output('plot-fit-x', 'figure'),
    Output('plot-fit-y', 'figure'),
    Output('plot-fit-z', 'figure'),
    Output('plot-fit-chi2', 'figure'),
    Output('plot-fit-dominant', 'figure'),
    Output('plot-fit-kde', 'figure'),
    Output('plot-fit-chi2-pixel', 'figure'),
    Output('plot-fit-chi2-corner', 'figure'),
    Output('plot-fit-chi2-z', 'figure'),
    Output('plot-fit-chi2-bars', 'figure'),
    Output('plot-fit-species-contours', 'figure'),
    Output('plot-fit-species-fit-slices', 'figure'),
    Output('fit-progress-interval', 'disabled', allow_duplicate=True),
    Output('fit-progress-wrap', 'style', allow_duplicate=True),
    Output('fit-progress-fill', 'style', allow_duplicate=True),
    Output('fit-progress-label', 'children', allow_duplicate=True),
    Input('btn-run-map-fit', 'n_clicks'),
    State({'type': 'fit-line', 'index': ALL}, 'value'),
    State({'type': 'fit-map', 'index': ALL}, 'value'),
    State({'type': 'fit-err', 'index': ALL}, 'value'),
    State('fit-nh-map', 'value'),
    State('fit-output-dir', 'value'),
    State('fit-idef', 'value'),
    State('fit-nz', 'value'),
    State('fit-ny', 'value'),
    State('fit-nx', 'value'),
    State('fit-method', 'value'),
    State('fit-chi2-i', 'value'),
    State('fit-chi2-j', 'value'),
    State('fit-options', 'value'),
    State('fit-mode', 'value'),
    State('plot-theme', 'value'),
    State('grid-colorscale', 'value'),
    State('fit-state', 'data'),
    State('fit-ov-dist', 'value'),
    State('fit-ov-radii', 'value'),
    State('fit-ov-scale', 'value'),
    State('fit-ov-color', 'value'),
    prevent_initial_call=True,
)
def handle_map_fit(n_clicks, fit_lines, fit_maps, fit_errors, nh_map, output_dir, idef,
                   nz, ny, nx, method, chi2_i, chi2_j, fit_options, fit_mode,
                   plot_theme, grid_colorscale, store, ov_dist, ov_radii, ov_scale, ov_color):
    theme = _parse_plot_theme(plot_theme)
    colorscale = _parse_grid_colorscale(grid_colorscale)
    empty = placeholder_fig('Run a map fit', theme=theme)
    chi2_empty = placeholder_fig('Enable “χ² analysis at pixel” and run a fit', theme=theme)
    kde_empty = placeholder_fig('Run a map fit to see parameter KDEs', theme=theme)
    no_bar = (dash.no_update,) * 4
    if not n_clicks:
        return (dash.no_update, dash.no_update, empty, empty, empty, empty, empty, kde_empty,
                chi2_empty, chi2_empty, chi2_empty, chi2_empty, chi2_empty, chi2_empty) + no_bar
    with state._probe_job_lock:
        if state._fit_progress['running']:
            return (html.Span('A map fit is already running…', className='kosma-muted'),
                    *(dash.no_update,) * 13, *no_bar)
        state._fit_progress.update(running=True, frac=0.0, message='Starting…', error=None)

    opts = fit_options or []
    try:
        result = run_map_fit_job(
            fit_lines, fit_maps, fit_errors, nh_map, output_dir, idef, nz, ny, nx, method,
            chi2_i, chi2_j, opts, opts, opts, opts, atten_refit='atten' in opts,
            fit_method=fit_mode or 'chi2',
        )
    except Exception as exc:
        with state._probe_job_lock:
            state._fit_progress['running'] = False
        err = html.Span(f'\u2717  {exc}',
                        style={'color': '#d62728', 'fontWeight': '600'})
        return (err, (store or 0) + 1, empty, empty, empty, empty, empty, kde_empty,
                chi2_empty, chi2_empty, chi2_empty, chi2_empty, chi2_empty, chi2_empty,
                True, {'display': 'none'}, dash.no_update, dash.no_update)

    with state._probe_job_lock:  # before drawing, so a figure error cannot block later fits
        state._fit_progress.update(running=False, frac=1.0, message='Done')
    # WCS from the reference observed FITS (stored on the result)
    try:
        figs = gf.fit_result_figures(
            result, theme=theme, colorscale=colorscale,
            overlay=_fit_map_overlay(ov_dist, ov_radii, ov_scale, ov_color))
    except Exception as exc:  # the fit worked; say so instead of a silent blank page
        err = html.Span(f'\u2717  Fit finished and FITS saved to '
                        f'{result.get("output_dir", "")}, but drawing the figures failed: '
                        f'{type(exc).__name__}: {exc}',
                        style={'color': '#d62728', 'fontWeight': '600'})
        return (err, (store or 0) + 1, empty, empty, empty, empty, empty, kde_empty,
                chi2_empty, chi2_empty, chi2_empty, chi2_empty, chi2_empty, chi2_empty,
                True, {'display': 'none'}, dash.no_update, dash.no_update)
    ref = result.get('reference_line', '')
    nlines = len(result.get('lines_fitted') or [])
    axes_label = result.get('fit_axes_label') or result.get('fit_axis_config', {}).get('axis_x', '')
    status = html.Span([
        html.Span('\u2713  Map fit complete. ', style={'color': '#2ca02c', 'fontWeight': '700'}),
        html.Span('Bayesian grid posterior (median, 16–84 %). '
                  if result.get('fit_method') == 'bayes' else 'χ² minimum. '),
        html.Span(f'{nlines} line(s), fit axes: {axes_label}, reference footprint: {ref}'
                  + (', intensities per N_H. ' if result.get('column_density_corrected')
                     else '. ')),
        html.Span('FITS saved to '),
        html.Code(result.get('output_dir', '')),
        html.Span(f"  \u2014  x: {os.path.basename(result.get('x_fits_path', ''))}, "
                  f"y: {os.path.basename(result.get('y_fits_path', ''))}, "
                  f"z: {os.path.basename(result.get('z_fits_path', ''))}"),
    ])
    chi2_fig = figs.get('chi2', placeholder_fig('No reduced χ² map', theme=theme))
    dom_fig = figs.get(
        'chi2_dominant',
        placeholder_fig('No dominant χ² contributor map', theme=theme),
    )
    return (
        status, (store or 0) + 1,
        figs.get('x', empty), figs.get('y', empty),
        figs.get('z', empty), chi2_fig, dom_fig,
        _chi2_detail_figure(figs, 'kde', 'No KDE (need ≥2 valid pixels per axis)', theme=theme),
        _chi2_detail_figure(figs, 'chi2_pixel_map', 'No χ² map (run fit with χ² analysis)', theme=theme),
        _chi2_detail_figure(figs, 'chi2_corner', 'No χ² corner plot (enable χ² analysis)', theme=theme),
        _chi2_detail_figure(figs, 'chi2_z_profile', 'No third-axis χ² profile', theme=theme),
        _chi2_detail_figure(figs, 'chi2_bars', 'No observed vs model bars', theme=theme),
        _chi2_detail_figure(figs, 'species_contours', 'No species contours (enable χ² analysis)', theme=theme),
        _chi2_detail_figure(figs, 'species_fit_slices',
                            'No per-species fit slices (enable χ² analysis)', theme=theme),
        True, {'display': 'block'}, {'width': '100%'}, '100%  ·  Done',
    )


# Start the Map fit progress bar in the browser at the click, before the (long) fit
# callback returns; poll_fit_progress then redraws it from ``_fit_progress``.
app.clientside_callback(
    """
    function(n) {
        if (!n) { return window.dash_clientside.no_update; }
        return [false, {'display': 'block'}, {'width': '0%'}, '0%  ·  Starting…'];
    }
    """,
    Output('fit-progress-interval', 'disabled'),
    Output('fit-progress-wrap', 'style'),
    Output('fit-progress-fill', 'style'),
    Output('fit-progress-label', 'children'),
    Input('btn-run-map-fit', 'n_clicks'),
    prevent_initial_call=True,
)


@app.callback(
    Output('fit-progress-fill', 'style', allow_duplicate=True),
    Output('fit-progress-label', 'children', allow_duplicate=True),
    Input('fit-progress-interval', 'n_intervals'),
    prevent_initial_call=True,
)
def poll_fit_progress(_n):
    """Redraw the Map fit progress bar while a fit runs."""
    snap = _probe_snapshot(state._fit_progress)
    if not snap.get('running'):
        raise PreventUpdate
    pct = int(round(100.0 * float(snap.get('frac') or 0.0)))
    return {'width': f'{pct}%'}, f'{pct}%  ·  {snap.get("message") or "Working…"}'


@app.callback(
    Output('plot-fit-x', 'figure', allow_duplicate=True),
    Output('plot-fit-y', 'figure', allow_duplicate=True),
    Output('plot-fit-z', 'figure', allow_duplicate=True),
    Output('plot-fit-chi2', 'figure', allow_duplicate=True),
    Output('plot-fit-dominant', 'figure', allow_duplicate=True),
    Output('plot-fit-kde', 'figure', allow_duplicate=True),
    Output('plot-fit-chi2-pixel', 'figure', allow_duplicate=True),
    Output('plot-fit-chi2-corner', 'figure', allow_duplicate=True),
    Output('plot-fit-chi2-z', 'figure', allow_duplicate=True),
    Output('plot-fit-chi2-bars', 'figure', allow_duplicate=True),
    Output('plot-fit-species-contours', 'figure', allow_duplicate=True),
    Output('plot-fit-species-fit-slices', 'figure', allow_duplicate=True),
    Output('plot-fit-delta-att', 'figure'),
    Output('plot-fit-atten-x', 'figure'),
    Output('plot-fit-atten-y', 'figure'),
    Output('plot-fit-atten-z', 'figure'),
    Output('plot-fit-sigma-x', 'figure'),
    Output('plot-fit-sigma-y', 'figure'),
    Output('plot-fit-sigma-z', 'figure'),
    Output('plot-fit-edge', 'figure'),
    Output('plot-fit-posterior', 'figure'),
    Input('plot-theme', 'value'),
    Input('grid-colorscale', 'value'),
    Input('fit-state', 'data'),
    Input('fit-ov-dist', 'value'),
    Input('fit-ov-radii', 'value'),
    Input('fit-ov-scale', 'value'),
    Input('fit-ov-color', 'value'),
    prevent_initial_call=True,
)
def refresh_fit_figures_on_theme(plot_theme, grid_colorscale, _fit_state,
                                 ov_dist, ov_radii, ov_scale, ov_color):
    if not state._fit_results:
        return (dash.no_update,) * 21
    theme = _parse_plot_theme(plot_theme)
    colorscale = _parse_grid_colorscale(grid_colorscale)
    figs = gf.fit_result_figures(state._fit_results, theme=theme, colorscale=colorscale,
                                 overlay=_fit_map_overlay(ov_dist, ov_radii, ov_scale, ov_color))
    empty = placeholder_fig('Run a map fit', theme=theme)
    return (
        figs.get('x', empty), figs.get('y', empty),
        figs.get('z', empty),
        figs.get('chi2', placeholder_fig('No reduced χ² map', theme=theme)),
        figs.get('chi2_dominant', placeholder_fig('No dominant χ² contributor map', theme=theme)),
        _chi2_detail_figure(figs, 'kde', 'No KDE (need ≥2 valid pixels per axis)', theme=theme),
        _chi2_detail_figure(figs, 'chi2_pixel_map', 'No χ² map (run fit with χ² analysis)', theme=theme),
        _chi2_detail_figure(figs, 'chi2_corner', 'No χ² corner plot (enable χ² analysis)', theme=theme),
        _chi2_detail_figure(figs, 'chi2_z_profile', 'No third-axis χ² profile', theme=theme),
        _chi2_detail_figure(figs, 'chi2_bars', 'No observed vs model bars', theme=theme),
        _chi2_detail_figure(figs, 'species_contours', 'No species contours (enable χ² analysis)', theme=theme),
        _chi2_detail_figure(figs, 'species_fit_slices',
                            'No per-species fit slices (enable χ² analysis)', theme=theme),
        figs.get('delta_att', placeholder_fig(
            'No Δ map — load an attenuated line-intensity overlay and tick the Δ option',
            theme=theme)),
        *(figs.get(f'atten_{ax}', placeholder_fig(
            'No attenuated-CR fit — load an attenuated line-intensity overlay and tick Δ',
            theme=theme)) for ax in ('x', 'y', 'z')),
        *(figs.get(f'sigma_{ax}', placeholder_fig(
            'No σ map — choose the Bayesian method or tick “uncertainty maps”',
            theme=theme)) for ax in ('x', 'y', 'z')),
        figs.get('edge', placeholder_fig('Edge probability: Bayesian fit method only',
                                         theme=theme)),
        figs.get('posterior', placeholder_fig(
            'Enable “χ² analysis at pixel” and run a fit for the posterior at the pixel',
            theme=theme)),
    )


def _fit_map_overlay(dist, radii_text, scale, color):
    """Physical circle / scale-bar overlay spec for the fitted maps, or None."""
    try:
        dist = float(dist)
    except (TypeError, ValueError):
        return None
    radii = []
    for part in str(radii_text or '').replace(';', ',').split(','):
        try:
            if float(part) > 0:
                radii.append(float(part))
        except ValueError:
            continue
    if dist <= 0 or not (radii or scale):
        return None
    return {'distance_pc': dist, 'radii_pc': radii, 'scale_pc': scale or 0,
            'color': (color or 'red').strip() or 'red'}


@app.callback(
    Output('plot-fit-chi2-pixel', 'figure', allow_duplicate=True),
    Output('plot-fit-chi2-corner', 'figure', allow_duplicate=True),
    Output('plot-fit-chi2-z', 'figure', allow_duplicate=True),
    Output('plot-fit-chi2-bars', 'figure', allow_duplicate=True),
    Output('plot-fit-species-contours', 'figure', allow_duplicate=True),
    Output('plot-fit-species-fit-slices', 'figure', allow_duplicate=True),
    Output('plot-fit-posterior', 'figure', allow_duplicate=True),
    Input('fit-chi2-i', 'value'),
    Input('fit-chi2-j', 'value'),
    Input('fit-state', 'data'),
    State('plot-theme', 'value'),
    State('grid-colorscale', 'value'),
    prevent_initial_call=True,
)
def refresh_chi2_at_pixel(chi2_i, chi2_j, _fit_state, plot_theme, grid_colorscale):
    """Re-run χ² analysis when the pixel row/col changes after a fit."""
    theme = _parse_plot_theme(plot_theme)
    colorscale = _parse_grid_colorscale(grid_colorscale)
    chi2_empty = placeholder_fig('Run a map fit with χ² analysis enabled', theme=theme)
    if not state._fit_results or not state._fit_results.get('chi2_reanalysis'):
        return (chi2_empty,) * 7
    if chi2_i is None or chi2_j is None:
        figs = gf.chi2_analysis_figures(state._fit_results, theme=theme, colorscale=colorscale)
    else:
        try:
            pixel = (int(chi2_i), int(chi2_j))
        except (TypeError, ValueError):
            figs = gf.chi2_analysis_figures(state._fit_results, theme=theme, colorscale=colorscale)
        else:
            updated = gf.run_chi2_at_pixel(state._fit_results, pixel)
            if updated:
                state._fit_results.update({
                    k: updated[k]
                    for k in (
                        'chi2_analysis', 'chi2_analysis_pixel', 'chi2_observed_values',
                        'chi2_observed_errors', 'chi2_subtitle',
                    )
                    if k in updated
                })
            figs = gf.chi2_analysis_figures(
                state._fit_results, theme=theme, colorscale=colorscale, chi2_pixel=pixel,
            )
    return (
        _chi2_detail_figure(figs, 'chi2_pixel_map', 'No χ² map', theme=theme),
        _chi2_detail_figure(figs, 'chi2_corner', 'No χ² corner plot at this pixel', theme=theme),
        _chi2_detail_figure(figs, 'chi2_z_profile', 'No third-axis χ² profile', theme=theme),
        _chi2_detail_figure(figs, 'chi2_bars', 'No observed vs model bars', theme=theme),
        _chi2_detail_figure(figs, 'species_contours', 'No species contours at this pixel', theme=theme),
        _chi2_detail_figure(figs, 'species_fit_slices',
                            'No per-species fit slices at this pixel', theme=theme),
        gf.fig_posterior_marginals(
            gf.posterior_marginals_at_pixel(
                state._fit_results, state._fit_results.get('chi2_analysis_pixel')),
            state._fit_results, theme=theme, colorscale=colorscale,
        ) or placeholder_fig('No posterior at this pixel (outside the map, no valid '
                             'data, or no model within the χ² cap)', theme=theme),
    )
