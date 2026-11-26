"""Layout of the Interpolation tab."""
from dash import dcc, html

from prisma.constants import SIMLINE_DEFAULT_IDEF, SIMLINE_IDEF_OPTIONS, SLICE_PLANES
from prisma.ui.styles import (
    _CTRL_BOX, _CTRL_LABEL, _PAGE_INTRO, _RADIO, _SLICE_PANELS_COL_STYLE, _TAB_SEL, _TAB_STYLE
)
from prisma.ui.components import (
    _choice, _ie_plane_section, _interp_control_row, _interp_error_control_row, _section,
    _section_row
)


def tab_interp_error():
    """``Interpolation`` tab (``value='interperror'``)."""
    return dcc.Tab(label='Interpolation', value='interperror',
            style=_TAB_STYLE,
            selected_style=_TAB_SEL, children=[
        html.Div(style={'paddingTop': '10px'}, children=[
            html.P('Compare native model grids with log-space resampling and '
                   'estimate interpolation error (decimate \u2192 re-interpolate on the '
                   'native mesh). Shows abundance / diagnostic grids when '
                   'the main HDF5 grid is loaded, and line-intensity grids when line '
                   'intensities are loaded.',
                   style=_PAGE_INTRO),
            html.Div([
                html.Div([
                    html.Label('Abundance / diagnostic quantity', style=_CTRL_LABEL),
                    dcc.Dropdown(id='ie-quantity', options=[], value=None,
                                 placeholder='Load a main grid\u2026',
                                 style={'fontSize': '13px'}),
                ], style={'flex': '2', 'minWidth': '220px', 'marginRight': '12px'}),
                html.Div([
                    html.Label('Line species', style=_CTRL_LABEL),
                    dcc.Dropdown(id='ie-int-species', options=[], value=None,
                                 placeholder='Load line intensities\u2026',
                                 style={'fontSize': '13px'}),
                ], style={'flex': '1', 'minWidth': '120px', 'marginRight': '12px'}),
                html.Div([
                    html.Label('Transition', style=_CTRL_LABEL),
                    dcc.Dropdown(id='ie-int-transition', options=[], value=None,
                                 placeholder='Select species\u2026',
                                 style={'fontSize': '13px'}),
                ], style={'flex': '1.2', 'minWidth': '160px', 'marginRight': '12px'}),
                html.Div([
                    html.Label('Quantity', style=_CTRL_LABEL),
                    _choice(id='ie-int-idef', options=SIMLINE_IDEF_OPTIONS,
                                   value=SIMLINE_DEFAULT_IDEF, **_RADIO),
                ], style={**_CTRL_BOX, 'marginRight': '0'}),
            ], className='kosma-panel',
            style={'display': 'flex', 'alignItems': 'flex-end', 'flexWrap': 'wrap',
                   'padding': '10px 14px'}),
            _section_row(
                _section('Interpolation & resampling', _interp_control_row(prefix='ie-'),
                         span=6),
                _section('Error metric & display', _interp_error_control_row(), span=6),
            ),
            html.Div([_ie_plane_section(p['id']) for p in SLICE_PLANES],
                     id='ie-panels-wrap', style=_SLICE_PANELS_COL_STYLE),
        ]),
    ])
