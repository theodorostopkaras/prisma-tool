"""Callbacks of the Spectra tab."""
import os

import numpy as np
import dash
from dash import ALL, html, Input, Output, State
from dash.exceptions import PreventUpdate

from prisma.core import cube_viewer as cv
from prisma import state
from prisma.constants import (
    DEFAULT_CUBE_LINECAT, DEFAULT_CUBE_MAP_METRIC, DEFAULT_CUBE_SPEC_MODE, N_PARAMS,
    SIMLINE_DEFAULT_PV_QUANTITY
)
from prisma.core.axes import _parse_grid_colorscale, _parse_plot_theme
from prisma.core.grid_access import _sp_transition_options, _tokens_from_values
from prisma.core.cube_helpers import (
    _cv_channel_marks, _cv_float, _cv_map_metric, _cv_velocity_window, user_guesses
)
from prisma.core.slice_grids import _load_cv_cube
from prisma.ui.figures.spectra import fig_ir_spectrum, fig_simline_pv, fig_spectra_plot
from prisma.ui.figures.cube import (
    fig_cube_channel_maps, fig_cube_map, fig_cube_ppv, fig_cube_pv_cut, fig_cube_spectrum,
    guess_boxes_after_fit
)
from prisma.ui.app_instance import app
from prisma.ui.components import _gaussian_guess_rows, _lock_filled
from prisma.ui.callbacks.common import _slider_value_inputs


@app.callback(
    Output('sp-transition', 'options'),
    Output('sp-transition', 'value'),
    _slider_value_inputs
    + [Input('sp-species', 'value'),
       Input('sp-quantity', 'value'),
       Input('simline-state', 'data')],
    State('sp-transition', 'value'),
)
def update_sp_transition(*args_in):
    values = list(args_in[:N_PARAMS])
    species, quantity, _state = args_in[N_PARAMS:N_PARAMS + 3]
    cur_trans = args_in[-1]
    if not state._simline or not species:
        return [], []
    tokens = _tokens_from_values(values)
    opts = _sp_transition_options(tokens, species, quantity=quantity or SIMLINE_DEFAULT_PV_QUANTITY)
    dd_opts = [{'label': o['label'], 'value': o['value']} for o in opts]
    valid = {o['value'] for o in opts}
    if isinstance(cur_trans, list):
        kept = [t for t in cur_trans if t in valid]
    elif cur_trans in valid:
        kept = [cur_trans]
    else:
        kept = []
    if not kept and opts:
        kept = [opts[0]['value']]
    return dd_opts, kept


@app.callback(
    Output('obs-gauss-params', 'children'),
    Input('obs-n-gauss', 'value'),
    State({'type': 'obs-g-amp', 'index': ALL}, 'value'),
    State({'type': 'obs-g-v0', 'index': ALL}, 'value'),
    State({'type': 'obs-g-fwhm', 'index': ALL}, 'value'),
)
def update_obs_gauss_rows(n, amps, centers, fwhms):
    return _gaussian_guess_rows('obs', n, amps, centers, fwhms)


@app.callback(
    Output('plot-sp-spectrum', 'figure'),
    Output('sp-fit-summary', 'children'),
    _slider_value_inputs
    + [Input('sp-species', 'value'),
       Input('sp-transition', 'value'),
       Input('sp-positions', 'value'),
       Input('sp-quantity', 'value'),
       Input('obs-fits-path', 'value'),
       Input('obs-hdu', 'value'),
       Input('obs-row-mode', 'value'),
       Input('obs-row-index', 'value'),
       Input('obs-v-low', 'value'),
       Input('obs-v-high', 'value'),
       Input('obs-n-gauss', 'value'),
       Input('obs-overlay', 'value'),
       Input('obs-fit', 'value'),
       Input({'type': 'obs-g-amp', 'index': ALL}, 'value'),
       Input({'type': 'obs-g-v0', 'index': ALL}, 'value'),
       Input({'type': 'obs-g-fwhm', 'index': ALL}, 'value'),
       Input('obs-g-lock', 'value'),
       Input('simline-state', 'data'),
       Input('plot-theme', 'value')],
    prevent_initial_call=True,
)
def update_sp_spectrum(*args_in):
    values = list(args_in[:N_PARAMS])
    (species, transition, positions_text, pv_quantity, obs_path, obs_hdu, obs_row_mode,
     obs_row_index, obs_v_low, obs_v_high, obs_n_gauss,
     obs_overlay, obs_fit, gauss_amps, gauss_centers, gauss_fwhms, gauss_lock,
     _state, plot_theme) = args_in[N_PARAMS:]
    fig, summary, _err = fig_spectra_plot(
        values, species, transition, positions_text,
        obs_path=obs_path, obs_hdu=obs_hdu, obs_row_mode=obs_row_mode or 'mean',
        obs_row_index=obs_row_index, obs_v_low=obs_v_low, obs_v_high=obs_v_high,
        obs_n_gauss=obs_n_gauss,
        obs_overlay='on' in (obs_overlay or []),
        obs_fit='on' in (obs_fit or []),
        pv_quantity=pv_quantity or SIMLINE_DEFAULT_PV_QUANTITY,
        theme=_parse_plot_theme(plot_theme),
        gauss_amps=gauss_amps, gauss_centers=gauss_centers, gauss_fwhms=gauss_fwhms,
        gauss_lock=_lock_filled(gauss_lock),
    )
    return fig, summary if summary is not None else html.Div()


@app.callback(
    Output('plot-sp-pv', 'figure'),
    _slider_value_inputs
    + [Input('sp-species', 'value'),
       Input('sp-transition', 'value'),
       Input('sp-pos-min', 'value'),
       Input('sp-pos-max', 'value'),
       Input('sp-zscale', 'value'),
       Input('sp-colorscale', 'value'),
       Input('sp-quantity', 'value'),
       Input('simline-state', 'data'),
       Input('plot-theme', 'value')],
    prevent_initial_call=True,
)
def update_sp_pv(*args_in):
    values = list(args_in[:N_PARAMS])
    (species, transition, pos_min, pos_max, zscale,
     colorscale, pv_quantity, _state, plot_theme) = args_in[N_PARAMS:]
    if isinstance(transition, list):
        transition = transition[0] if transition else None
    return fig_simline_pv(
        values, species, transition, pos_min, pos_max,
        zscale or 'linear', _parse_grid_colorscale(colorscale),
        pv_quantity=pv_quantity or SIMLINE_DEFAULT_PV_QUANTITY,
        theme=_parse_plot_theme(plot_theme),
    )


@app.callback(
    Output('cv-files', 'options'),
    Output('cv-files', 'value'),
    Input('cv-path', 'value'),
    State('cv-files', 'value'),
)
def update_cv_file_list(path, current):
    """Cubes in the browsed folder. Picked cubes stay picked (and listed) when the
    folder changes, so cubes from several folders can be shown together."""
    opts = cv.list_cube_fits(path or '')
    current = [p for p in (current or []) if p]
    listed = {o['value'] for o in opts}
    for p in current:
        if p not in listed:
            opts.append({'label': f'{os.path.basename(p)}  —  '
                                  f'{cv.species_label_from_path(p)}  ({os.path.dirname(p)})',
                         'value': p})
    if not current and opts:
        current = [opts[0]['value']]
    return opts, current


@app.callback(
    Output('cv-file', 'data'),
    Output('cv-ppv-overlays', 'data'),
    Input('cv-files', 'value'),
    State('cv-file', 'data'),
)
def split_cv_files(files, main_now):
    """First picked cube = main (map, fit, regions); the rest are overlays."""
    files = [p for p in (files or []) if p]
    main = files[0] if files else None
    return (dash.no_update if main == main_now else main), files[1:]


@app.callback(
    Output('cv-hdu', 'value'),
    Input('cv-file', 'data'),
    prevent_initial_call=True,
)
def update_cv_hdu(path):
    if not path or not os.path.isfile(os.path.expanduser(str(path))):
        raise PreventUpdate
    return cv.default_hdu_index(path)


def _cv_numeric_circle(cube, ra_arcsec, dec_arcsec, radius, unit, distance_pc):
    """Circle region from typed numbers (KoSens ``_draw_pc_circles``: map centre, pc radius)."""
    ra_ax, dec_ax = np.asarray(cube.ra_axis_arcmin, float), np.asarray(cube.dec_axis_arcmin, float)
    x = float(ra_arcsec) / 60.0 if ra_arcsec is not None else 0.5 * (ra_ax.min() + ra_ax.max())
    y = float(dec_arcsec) / 60.0 if dec_arcsec is not None else 0.5 * (dec_ax.min() + dec_ax.max())
    if radius is None or radius <= 0:
        bmaj = (cube.header_extras or {}).get('BMAJ')
        r_arcsec = 0.5 * float(bmaj) * 3600.0 if bmaj else 2.0 * cube.grid_step_arcsec
    elif unit == 'pc':
        r_arcsec = cv.physical_radius_arcsec(radius, distance_pc)
    else:
        r_arcsec = float(radius)
    return cv.circle_shape(x, y, r_arcsec / 60.0)


@app.callback(
    Output('cv-selection', 'data'),
    Input('cv-file', 'data'),
    Input('cv-hdu', 'value'),
    Input('plot-cv-map', 'clickData'),
    Input('plot-cv-map', 'selectedData'),
    Input('plot-cv-map', 'relayoutData'),
    Input('cv-add-circle', 'n_clicks'),
    Input('cv-clear-regions', 'n_clicks'),
    State('cv-v-low', 'value'),
    State('cv-v-high', 'value'),
    State('cv-map-metric', 'value'),
    State('cv-channel', 'value'),
    State('cv-selection', 'data'),
    State('cv-circ-ra', 'value'),
    State('cv-circ-dec', 'value'),
    State('cv-circ-r', 'value'),
    State('cv-circ-unit', 'value'),
    State('cv-circ-dist', 'value'),
    prevent_initial_call=True,
)
def update_cv_selection(path, hdu, click_data, selected_data, relayout, _n_add, _n_clear,
                        v_low, v_high, metric, channel_index, current,
                        circ_ra, circ_dec, circ_r, circ_unit, circ_dist):
    trig = dash.callback_context.triggered[0]['prop_id'] if dash.callback_context.triggered else ''
    cube, err = _load_cv_cube(path, hdu)
    if cube is None:
        return None
    shapes = list((current or {}).get('shapes') or [])

    if trig.startswith('cv-clear-regions'):
        trig = 'cv-file'  # back to the brightest pixel
    elif trig.startswith('cv-add-circle') or trig.endswith('relayoutData'):
        if trig.startswith('cv-add-circle'):
            try:
                shapes.append(_cv_numeric_circle(cube, circ_ra, circ_dec, circ_r,
                                                 circ_unit, circ_dist))
            except ValueError:
                raise PreventUpdate
        else:
            new = cv.apply_relayout_shapes(relayout, shapes)
            if new is None:
                raise PreventUpdate  # zoom / pan only
            shapes = new
        if not shapes:
            trig = 'cv-file'
        else:
            rows = cv.rows_in_shapes(cube, shapes)
            sky = cv.selection_sky(cube, rows) if rows else {}
            return {'kind': 'region', 'rows': rows, 'shapes': shapes,
                    'iy': sky.get('iy'), 'ix': sky.get('ix')}

    if trig.startswith('cv-file') or trig.startswith('cv-hdu'):
        try:
            if _cv_map_metric(metric) in ('channel', 'chan', 'plane'):
                map2d = cv.channel_map(cube, channel_index)
            else:
                lo, hi = _cv_velocity_window(v_low, v_high)
                map2d = cv.collapse_map(
                    cube, lo, hi, metric=metric or DEFAULT_CUBE_MAP_METRIC)
            peak = cv.peak_cell(cube, map2d)
        except Exception:
            peak = None
        if peak is None:
            return None
        iy, ix, row = peak
        return {'kind': 'peak', 'rows': [row], 'iy': iy, 'ix': ix}

    if trig.endswith('selectedData') and selected_data and selected_data.get('points'):
        rows = cv.rows_from_selected_points(selected_data['points'], cube)
        if not rows:
            raise PreventUpdate
        sky = cv.selection_sky(cube, rows)
        return {
            'kind': 'region' if len(rows) > 1 else 'pixel',
            'rows': rows,
            'iy': sky.get('iy'),
            'ix': sky.get('ix'),
        }

    if trig.endswith('clickData') and click_data and click_data.get('points'):
        parsed = cv.parse_click_point(click_data['points'][0], cube)
        if parsed is None:
            raise PreventUpdate
        iy, ix, row = parsed
        return {'kind': 'pixel', 'rows': [row], 'iy': iy, 'ix': ix}

    raise PreventUpdate


@app.callback(
    Output('cv-channel', 'max'),
    Output('cv-channel', 'value'),
    Output('cv-channel', 'marks'),
    Output('cv-channel', 'disabled'),
    Input('cv-file', 'data'),
    Input('cv-hdu', 'value'),
    Input('cv-chan-prev', 'n_clicks'),
    Input('cv-chan-next', 'n_clicks'),
    State('cv-channel', 'value'),
)
def update_cv_channel(path, hdu, n_prev, n_next, current):
    cube, err = _load_cv_cube(path, hdu)
    if cube is None or cube.nchan < 1:
        return 0, 0, {0: '0'}, True
    last = cube.nchan - 1
    trig = getattr(dash.callback_context, 'triggered_id', None)
    if trig in ('cv-chan-prev', 'cv-chan-next') and cube.nchan > 1:
        cur = cv.clamp_channel(cube, current)
        if trig == 'cv-chan-prev':
            val = (cur - 1) % cube.nchan
        else:
            val = (cur + 1) % cube.nchan
    else:
        val = cv.default_channel_index(cube)
    return last, val, _cv_channel_marks(cube.nchan), cube.nchan <= 1


@app.callback(
    Output('cv-channel-label', 'children'),
    Input('cv-file', 'data'),
    Input('cv-hdu', 'value'),
    Input('cv-channel', 'value'),
)
def update_cv_channel_label(path, hdu, channel_index):
    cube, err = _load_cv_cube(path, hdu)
    if cube is None:
        return err or 'Load a cube to browse channels'
    return cv.channel_label(cube, channel_index)


@app.callback(
    Output('plot-cv-map', 'figure'),
    Input('cv-file', 'data'),
    Input('cv-hdu', 'value'),
    Input('cv-map-metric', 'value'),
    Input('cv-v-low', 'value'),
    Input('cv-v-high', 'value'),
    Input('cv-colorscale', 'value'),
    Input('cv-zscale', 'value'),
    Input('cv-selection', 'data'),
    Input('cv-spec-mode', 'value'),
    Input('cv-channel', 'value'),
    Input('plot-theme', 'value'),
    Input('cv-ppv-overlays', 'data'),
)
def update_cv_map(path, hdu, metric, v_low, v_high, colorscale, zscale,
                  selection, spec_mode, channel_index, plot_theme, overlays):
    return fig_cube_map(
        path, hdu, metric, v_low, v_high,
        _parse_grid_colorscale(colorscale), zscale or 'linear',
        selection=selection, spec_mode=spec_mode or DEFAULT_CUBE_SPEC_MODE,
        theme=_parse_plot_theme(plot_theme),
        channel_index=channel_index,
        overlays=overlays,
    )


@app.callback(
    Output('plot-cv-ppv', 'figure'),
    Input('cv-file', 'data'),
    Input('cv-hdu', 'value'),
    Input('cv-colorscale', 'value'),
    Input('plot-theme', 'value'),
    Input('cv-ppv-overlays', 'data'),
)
def update_cv_ppv(path, hdu, colorscale, plot_theme, overlays):
    return fig_cube_ppv(
        path, hdu, _parse_grid_colorscale(colorscale),
        theme=_parse_plot_theme(plot_theme), overlays=overlays,
    )


@app.callback(
    Output('plot-cv-chmaps', 'figure'),
    Input('cv-file', 'data'),
    Input('cv-hdu', 'value'),
    Input('cv-chmap-vstart', 'value'),
    Input('cv-chmap-vend', 'value'),
    Input('cv-chmap-bin', 'value'),
    Input('cv-colorscale', 'value'),
    Input('cv-zscale', 'value'),
    Input('plot-theme', 'value'),
)
def update_cv_chmaps(path, hdu, v_start, v_end, bin_kms, colorscale, zscale, plot_theme):
    return fig_cube_channel_maps(
        path, hdu, v_start, v_end, bin_kms,
        _parse_grid_colorscale(colorscale), zscale or 'linear',
        theme=_parse_plot_theme(plot_theme),
    )


@app.callback(
    Output('plot-cv-pvcut', 'figure'),
    Input('cv-file', 'data'),
    Input('cv-hdu', 'value'),
    Input('cv-pv-ra0', 'value'),
    Input('cv-pv-dec0', 'value'),
    Input('cv-pv-ra1', 'value'),
    Input('cv-pv-dec1', 'value'),
    Input('cv-pv-width', 'value'),
    Input('cv-v-low', 'value'),
    Input('cv-v-high', 'value'),
    Input('cv-colorscale', 'value'),
    Input('cv-zscale', 'value'),
    Input('plot-theme', 'value'),
)
def update_cv_pvcut(path, hdu, ra0, dec0, ra1, dec1, width, v_low, v_high,
                    colorscale, zscale, plot_theme):
    return fig_cube_pv_cut(
        path, hdu, ra0, dec0, ra1, dec1, width, v_low, v_high,
        _parse_grid_colorscale(colorscale), zscale or 'linear',
        theme=_parse_plot_theme(plot_theme),
    )


def pv_cut_from_relayout(relayout, current):
    """New (ra0, dec0, ra1, dec1) from a PV-map relayout event, or None if unrelated.

    Dragging the cut gives ``shapes[0].x0`` ... keys (only the moved end when an
    endpoint is dragged); drawing with the line tool gives the full ``shapes``
    list, whose last map-panel line becomes the cut.
    """
    if not relayout:
        return None
    shapes = relayout.get('shapes')
    if isinstance(shapes, list):
        lines = [sh for sh in shapes if sh.get('type') == 'line'
                 and sh.get('xref', 'x') == 'x' and sh.get('yref', 'y') == 'y']
        if not lines:
            return None
        sh = lines[-1]
        new = [sh.get('x0'), sh.get('y0'), sh.get('x1'), sh.get('y1')]
    else:
        keys = ('shapes[0].x0', 'shapes[0].y0', 'shapes[0].x1', 'shapes[0].y1')
        if not any(k in relayout for k in keys):
            return None
        new = [relayout.get(k, c) for k, c in zip(keys, current)]
    if any(_cv_float(x) is None for x in new):
        return None
    return tuple(round(float(x), 3) for x in new)


@app.callback(
    Output('cv-pv-ra0', 'value'),
    Output('cv-pv-dec0', 'value'),
    Output('cv-pv-ra1', 'value'),
    Output('cv-pv-dec1', 'value'),
    Input('plot-cv-pvcut', 'relayoutData'),
    State('cv-pv-ra0', 'value'),
    State('cv-pv-dec0', 'value'),
    State('cv-pv-ra1', 'value'),
    State('cv-pv-dec1', 'value'),
    State('cv-file', 'data'),
    State('cv-hdu', 'value'),
    prevent_initial_call=True,
)
def update_cv_pv_inputs(relayout, ra0, dec0, ra1, dec1, path, hdu):
    current = [ra0, dec0, ra1, dec1]
    if any(_cv_float(x) is None for x in current):
        # inputs still on 'auto': the shape being dragged is the default cut
        cube, _err = _load_cv_cube(path, hdu)
        if cube is None:
            raise PreventUpdate
        (a, b), (c, d) = cv.default_pv_cut(cube)
        current = [a, b, c, d]
    new = pv_cut_from_relayout(relayout, current)
    if new is None:
        raise PreventUpdate
    return new


@app.callback(
    Output('cv-gauss-params', 'children'),
    Input('cv-n-gauss', 'value'),
    State({'type': 'cv-g-amp', 'index': ALL}, 'value'),
    State({'type': 'cv-g-v0', 'index': ALL}, 'value'),
    State({'type': 'cv-g-fwhm', 'index': ALL}, 'value'),
)
def update_cv_gauss_rows(n, amps, centers, fwhms):
    return _gaussian_guess_rows('cv', n, amps, centers, fwhms)


@app.callback(
    Output('plot-cv-spectrum', 'figure'),
    Output('cv-stats', 'children'),
    Output('cv-line-table', 'children'),
    # same-callback circular outputs: fitted numbers go back into the boxes left
    # on auto (Dash allows this within one callback and does not re-trigger it)
    Output({'type': 'cv-g-amp', 'index': ALL}, 'value'),
    Output({'type': 'cv-g-v0', 'index': ALL}, 'value'),
    Output({'type': 'cv-g-fwhm', 'index': ALL}, 'value'),
    Output('cv-g-shown', 'data'),
    Input('cv-file', 'data'),
    Input('cv-hdu', 'value'),
    Input('cv-selection', 'data'),
    Input('cv-spec-mode', 'value'),
    Input('cv-v-low', 'value'),
    Input('cv-v-high', 'value'),
    Input('cv-n-gauss', 'value'),
    Input('cv-fit', 'value'),
    Input({'type': 'cv-g-amp', 'index': ALL}, 'value'),
    Input({'type': 'cv-g-v0', 'index': ALL}, 'value'),
    Input({'type': 'cv-g-fwhm', 'index': ALL}, 'value'),
    Input('cv-g-lock', 'value'),
    Input('cv-xaxis', 'value'),
    Input('cv-linecat', 'value'),
    Input('cv-mark-lines', 'value'),
    Input('cv-v-source', 'value'),
    Input('cv-eu-max', 'value'),
    Input('cv-channel', 'value'),
    Input('plot-theme', 'value'),
    Input('cv-g-reset', 'n_clicks'),
    Input('cv-ppv-overlays', 'data'),
    State('cv-g-shown', 'data'),
)
def update_cv_spectrum(path, hdu, selection, spec_mode, v_low, v_high, n_gauss, do_fit,
                       gauss_amps, gauss_centers, gauss_fwhms, gauss_lock,
                       xaxis, linecat, mark_lines, v_source, eu_max,
                       channel_index, plot_theme, _reset, overlays, shown):
    # all triggers, not just the first: typing in a box then clicking Reset commits
    # the box (blur) in the same update as the click
    reset = any(t.get('prop_id', '').startswith('cv-g-reset.')
                for t in dash.callback_context.triggered or [])
    columns = [gauss_amps, gauss_centers, gauss_fwhms]
    if reset:  # Reset to auto: drop the user's numbers, refit from auto-guesses
        guesses = [[None] * len(c) for c in columns]
    else:
        guesses = user_guesses(columns, shown)
    fig, summary, line_table, fit_guess = fig_cube_spectrum(
        path, hdu, selection, v_low, v_high, n_gauss,
        do_fit='on' in (do_fit or []),
        theme=_parse_plot_theme(plot_theme),
        gauss_amps=guesses[0], gauss_centers=guesses[1], gauss_fwhms=guesses[2],
        gauss_lock=_lock_filled(gauss_lock),
        xaxis=xaxis or 'velocity',
        line_catalog=linecat or DEFAULT_CUBE_LINECAT,
        mark_lines='on' in (mark_lines or []),
        v_source=v_source if v_source is not None else 0.0,
        eu_max=eu_max if eu_max is not None else 150.0,
        spec_mode=spec_mode or DEFAULT_CUBE_SPEC_MODE,
        channel_index=channel_index,
        overlays=overlays,
    )
    boxes, shown_new = guess_boxes_after_fit(fit_guess, columns, shown, reset=reset)
    return (fig,
            summary if summary is not None else html.Div(),
            line_table if line_table is not None else html.Div(),
            *boxes, shown_new)


@app.callback(
    Output('plot-ir-spectrum', 'figure'),
    _slider_value_inputs
    + [Input('ir-x-axis', 'value'),
       Input('ir-y-scale', 'value'),
       Input('ir-regimes', 'value'),
       Input('grid-loaded', 'data'),
       Input('plot-theme', 'value')],
    prevent_initial_call=True,
)
def update_ir_spectrum(*args_in):
    values = list(args_in[:N_PARAMS])
    x_axis, y_scale, regimes, _loaded, plot_theme = args_in[N_PARAMS:]
    return fig_ir_spectrum(values, x_axis, y_scale, theme=_parse_plot_theme(plot_theme),
                           show_regimes='on' in (regimes or []))
