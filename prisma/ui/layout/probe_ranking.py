"""Layout of the Probe ranking tab."""
from dash import dcc, html

from prisma.ui.styles import _TAB_SEL, _TAB_STYLE
from prisma.ui.components import _probe_ranking_page


def tab_probe_ranking():
    """``Probe ranking`` tab (``value='proberank'``)."""
    return dcc.Tab(label='Probe ranking', value='proberank', className='grp-cr',
            style=_TAB_STYLE,
            selected_style=_TAB_SEL, children=[
        html.Div(style={'paddingTop': '10px'}, children=_probe_ranking_page()),
    ])
