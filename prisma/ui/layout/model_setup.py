"""Layout of the Model setup tab."""
from dash import dcc, html

from prisma.ui.styles import _PAGE_INTRO, _TAB_SEL, _TAB_STYLE


def tab_model_setup():
    """``Model setup`` tab (``value='modelsetup'``)."""
    return dcc.Tab(label='Model setup', value='modelsetup', style=_TAB_STYLE,
            selected_style=_TAB_SEL, children=[
        html.Div(style={'paddingTop': '10px'}, children=[
            html.P('Simulation parameters from PDR config JSON files under '
                   '``Models/Model…/config_files/``. Shared settings are grouped '
                   'once; grid parameters that differ between models are listed '
                   'explicitly. Updates when you load a grid or move the sliders.',
                   style=_PAGE_INTRO),
            html.Div(id='model-setup-panel'),
        ]),
    ])
