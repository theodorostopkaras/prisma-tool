"""Layout of the Attenuation impact tab."""
from dash import dcc, html

from prisma.ui.styles import _TAB_SEL, _TAB_STYLE
from prisma.ui.components import _atten_impact_page


def tab_atten_impact():
    """``Attenuation impact`` tab (``value='attenimpact'``)."""
    return dcc.Tab(label='Attenuation impact', value='attenimpact', style=_TAB_STYLE,
            selected_style=_TAB_SEL, children=[
        html.Div(style={'paddingTop': '10px'}, children=_atten_impact_page()),
    ])
