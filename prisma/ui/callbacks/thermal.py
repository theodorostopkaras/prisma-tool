"""Callbacks of the Thermal tab."""
import numpy as np
from dash import Input, Output, State
from dash.exceptions import PreventUpdate

from prisma import state
from prisma.constants import _PLANE_AXIS_SHORT, N_PARAMS
from prisma.core.axes import _parse_plot_theme
from prisma.core.grid_access import _varying_param_keys
from prisma.core.grid_stats import (
    _COOL_NAME_DICT, _GAS_GRAIN_HEAT_LABEL, _HC_AXES, _hc_default_axes, _HEAT_NAME_DICT
)
from prisma.core.slice_grids import _axis_label_contour, _grid_heat_cool_dataframes, _param_def
from prisma.ui.figures.base import placeholder_fig
from prisma.ui.figures.profiles import make_thermal_plots
from prisma.ui.figures.grid_trends import (
    fig_absolute_heating_cooling_vs_crir, fig_heat_cool_share_bars,
    fig_heating_contributions_vs_crir, fig_rate_regime_boundary
)
from prisma.ui.app_instance import app
from prisma.ui.callbacks.common import _slider_value_inputs


@app.callback(
    Output('plot-thermal', 'figure'),
    Output('plot-heat-breakdown', 'figure'),
    Output('plot-cool-breakdown', 'figure'),
    _slider_value_inputs
    + [Input('xvar-choice', 'value'),
       Input('xscale', 'value'),
       Input('yscale', 'value'),
       Input('x-min', 'value'),
       Input('overlay-state', 'data'),
       Input('plot-theme', 'value')],
    prevent_initial_call=True,
)
def update_thermal_plots(*args_in):
    values = list(args_in[:N_PARAMS])
    xvar, xscale, yscale, x_min, _overlay_state, plot_theme = args_in[N_PARAMS:]
    return make_thermal_plots(values, xvar, xscale, yscale,
                              theme=_parse_plot_theme(plot_theme),
                              x_min=x_min)


@app.callback(
    Output('therm-crir-x', 'options'),
    Output('therm-crir-x', 'value'),
    Output('therm-crir-y', 'options'),
    Output('therm-crir-y', 'value'),
    Input('grid-loaded', 'data'),
    State('therm-crir-x', 'value'),
    State('therm-crir-y', 'value'),
    prevent_initial_call=True,
)
def populate_therm_crir_axes(_loaded, cur_x, cur_y):
    """Offer the grid parameters that vary in the loaded grid (fixed ones last)."""
    if not state._grid:
        return [], 'crir', [], 'density'
    varying = _varying_param_keys(state._grid['axis_tokens'])
    keys = ([k for k in _HC_AXES if k in varying]
            + [k for k in _HC_AXES if k not in varying])
    opts = [{'label': _param_def(k)['name'] + ('' if k in varying else ' (single value)'),
             'value': k} for k in keys]
    x, y = _hc_default_axes(varying)
    if cur_x in varying and cur_y in varying and cur_x != cur_y:
        x, y = cur_x, cur_y
    return opts, x, opts, y


@app.callback(
    Output('therm-crir-densities', 'options'),
    Output('therm-crir-densities', 'value'),
    Input('grid-loaded', 'data'),
    Input('thermal-subtabs', 'value'),
    Input('therm-crir-y', 'value'),
    State('therm-crir-densities', 'value'),
    prevent_initial_call=True,
)
def populate_therm_crir_densities(_loaded, _subtab, y_key, current):
    if not (state._grid and state._grid.get('has_hdf5')):
        return [], []
    y_key = y_key if y_key in _HC_AXES else 'density'
    y_def = _param_def(y_key)
    toks = state._grid['axis_tokens'].get(y_key, [])
    dvals = sorted({round(float(np.log10(y_def['decode'](t))), 3) for t in toks})
    sym = _PLANE_AXIS_SHORT[y_key][1]
    opts = [{'label': f'log\u2081\u2080({sym}) = {v:.2f}', 'value': v} for v in dvals]
    kept = [v for v in (current or []) if v in dvals]
    if kept:
        value = kept
    else:
        value = dvals[:3] if len(dvals) > 3 else dvals
    return opts, value


_REGIME_DEFAULTS = {'heat': ('Cosmic rays', 'Photo-electric effect'),
                    'cool': ('C+', 'O 63mu')}


def _parse_lim(text):
    """``'a, b'`` → ``(a, b)`` sorted, or None."""
    try:
        lo, hi = (float(p) for p in str(text).replace(';', ',').split(',') if p.strip())
    except (TypeError, ValueError):
        return None
    return (min(lo, hi), max(lo, hi))


@app.callback(
    Output('therm-regime-ch1', 'options'), Output('therm-regime-ch1', 'value'),
    Output('therm-regime-ch2', 'options'), Output('therm-regime-ch2', 'value'),
    Input('grid-loaded', 'data'),
    Input('therm-regime-kind', 'value'),
    State('therm-regime-ch1', 'value'),
    State('therm-regime-ch2', 'value'),
)
def update_regime_channels(_loaded, kind, ch1, ch2):
    comps = state._heat_components if kind == 'heat' else state._cool_components
    labels = [lbl for lbl, _ in comps]
    if kind == 'heat':
        labels.append(_GAS_GRAIN_HEAT_LABEL)
    names = _HEAT_NAME_DICT if kind == 'heat' else _COOL_NAME_DICT
    opts = [{'label': names.get(lbl, lbl), 'value': lbl} for lbl in labels]
    d1, d2 = _REGIME_DEFAULTS.get(kind, (None, None))
    ch1 = ch1 if ch1 in labels else (d1 if d1 in labels else (labels[:1] or [None])[0])
    ch2 = ch2 if ch2 in labels + ['all'] and ch2 != ch1 else (
        d2 if d2 in labels else 'all')
    return opts, ch1, [{'label': 'all other channels', 'value': 'all'}] + opts, ch2


@app.callback(
    Output('plot-rate-regime', 'figure'),
    _slider_value_inputs
    + [Input('therm-regime-kind', 'value'),
       Input('therm-regime-ch1', 'value'),
       Input('therm-regime-ch2', 'value'),
       Input('therm-crir-x', 'value'),
       Input('therm-crir-y', 'value'),
       Input('therm-regime-xlim', 'value'),
       Input('therm-regime-ylim', 'value'),
       Input('thermal-subtabs', 'value'),
       Input('overlay-state', 'data'),
       Input('plot-theme', 'value')],
    prevent_initial_call=True,
)
def update_rate_regime_plot(*args_in):
    values = list(args_in[:N_PARAMS])
    kind, ch1, ch2, x_param, y_param, xlim, ylim, subtab, _ov, plot_theme = \
        args_in[N_PARAMS:]
    if subtab != 'thermal-crir':
        raise PreventUpdate
    theme = _parse_plot_theme(plot_theme)
    if not (state._grid and state._grid.get('has_hdf5')):
        return placeholder_fig('The rate-regime map requires an HDF5 model grid', theme=theme)
    x_param, y_param = x_param or 'crir', y_param or 'density'
    if x_param == y_param:
        return placeholder_fig('Pick different parameters for the x axis and the panels',
                               theme=theme)
    data = _grid_heat_cool_dataframes(values, y_param=y_param, x_param=x_param)
    if not data:
        return placeholder_fig('No models for the current slider selection', theme=theme)
    data_att = _grid_heat_cool_dataframes(values, overlay=True, y_param=y_param,
                                          x_param=x_param) if state._overlay else None
    y_label = _axis_label_contour(_param_def(y_param))
    return fig_rate_regime_boundary(data, ch1, ch2 or 'all', kind=kind or 'heat',
                                    data_atten=data_att, y_label=y_label,
                                    x_lim=_parse_lim(xlim), y_lim=_parse_lim(ylim),
                                    theme=theme)


@app.callback(
    Output('plot-heat-contrib-crir', 'figure'),
    Output('plot-abs-heatcool-crir', 'figure'),
    Output('plot-heatcool-share', 'figure'),
    _slider_value_inputs
    + [Input('therm-crir-x', 'value'),
       Input('therm-crir-y', 'value'),
       Input('therm-crir-densities', 'value'),
       Input('therm-crir-threshold', 'value'),
       Input('therm-minrate', 'value'),
       Input('therm-minpoints', 'value'),
       Input('therm-show-totals', 'value'),
       Input('therm-topn', 'value'),
       Input('thermal-subtabs', 'value'),
       Input('overlay-state', 'data'),
       Input('plot-theme', 'value')],
    prevent_initial_call=True,
)
def update_heatcool_crir_plots(*args_in):
    values = list(args_in[:N_PARAMS])
    (x_param, y_param, densities, threshold, min_rate, min_points, show_totals, top_n,
     _subtab, _overlay_state, plot_theme) = args_in[N_PARAMS:]
    axes = dict(x_param=x_param or 'crir', y_param=y_param or 'density')
    theme = _parse_plot_theme(plot_theme)
    if not (state._grid and state._grid.get('has_hdf5')):
        ph = placeholder_fig('Grid-integrated heating/cooling requires an HDF5 model grid',
                             theme=theme)
        return ph, ph, ph
    if axes['x_param'] == axes['y_param']:
        ph = placeholder_fig('Pick different parameters for the x axis and the panels',
                             theme=theme)
        return ph, ph, ph
    data = _grid_heat_cool_dataframes(values, **axes)
    if not data:
        ph = placeholder_fig('No models for the current slider selection', theme=theme)
        return ph, ph, ph
    dens = [float(d) for d in (densities or [])]
    if not dens:
        ph = placeholder_fig('Select one or more panel values above', theme=theme)
        return ph, ph, ph
    try:
        thr = float(threshold)
    except (TypeError, ValueError):
        thr = 0.01
    try:
        mr = float(min_rate)
    except (TypeError, ValueError):
        mr = 0.0
    try:
        mp = int(min_points)
    except (TypeError, ValueError):
        mp = 2
    show = bool(show_totals)
    f1 = fig_heating_contributions_vs_crir(data, dens, threshold=thr, theme=theme)
    f3 = fig_absolute_heating_cooling_vs_crir(
        data, dens, min_rate=mr, min_points=max(1, mp), show_totals=show, theme=theme,
        top_n=int(top_n) if isinstance(top_n, (int, float)) and top_n > 0 else None)
    tn = int(top_n) if isinstance(top_n, (int, float)) and top_n > 0 else None
    datasets = [('Main grid', data)]
    if state._overlay:
        datasets.append(('Overlay (attenuated)',
                         _grid_heat_cool_dataframes(values, overlay=True, **axes)))
    f4 = fig_heat_cool_share_bars(datasets, dens, min_rate=mr, min_points=max(1, mp),
                                  top_n=tn, theme=theme)
    return f1, f3, f4
