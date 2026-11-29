"""Callbacks of the Profiles tab."""
from dash import Input, Output

from prisma.constants import N_PARAMS
from prisma.core.axes import _parse_plot_theme
from prisma.ui.figures.profiles import make_profile_plots
from prisma.ui.app_instance import app
from prisma.ui.callbacks.common import _slider_value_inputs


@app.callback(
    Output('plot-tgas', 'figure'),
    Output('plot-h-h2', 'figure'),
    Output('plot-cco', 'figure'),
    Output('plot-custom', 'figure'),
    Output('plot-carbon-budget', 'figure'),
    Output('plot-ice-composition', 'figure'),
    _slider_value_inputs
    + [Input('xvar-choice', 'value'),
       Input('xscale', 'value'),
       Input('yscale', 'value'),
       Input('x-min', 'value'),
       Input('species-selector', 'value'),
       Input('overlay-state', 'data'),
       Input('plot-theme', 'value')],
    prevent_initial_call=True,
)
def update_profile_plots(*args_in):
    values = list(args_in[:N_PARAMS])
    xvar, xscale, yscale, x_min, custom_species, _overlay_state, plot_theme = (
        args_in[N_PARAMS:])
    return make_profile_plots(values, xvar, xscale, yscale, custom_species or [],
                              theme=_parse_plot_theme(plot_theme),
                              x_min=x_min)
