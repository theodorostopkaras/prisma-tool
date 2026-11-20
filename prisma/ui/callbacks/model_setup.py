"""Callbacks of the Model setup tab."""
from dash import Input, Output

from prisma.core import model_config as mc
from prisma import state
from prisma.core.grid_access import _tokens_from_values
from prisma.ui.app_instance import app
from prisma.ui.callbacks.common import _slider_value_inputs


@app.callback(
    Output('model-setup-panel', 'children'),
    Input('grid-loaded', 'data'),
    _slider_value_inputs,
)
def update_model_setup_panel(loaded, *slider_values):
    if not loaded or not state._grid:
        return mc.build_model_setup_panel(None)
    tokens = _tokens_from_values(list(slider_values))
    return mc.build_model_setup_panel(state._model_config_summary, tokens)
