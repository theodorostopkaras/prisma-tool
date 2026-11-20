"""Layout of the CR attenuation tab."""
from dash import dcc, html

from prisma.core import cr_attenuation as cra
from prisma.constants import CR_ATTEN_XAXIS_OPTIONS
from prisma.ui.styles import _CTRL_LABEL, _GRAPH_CFG, _PAGE_INTRO, _RADIO, _TAB_SEL, _TAB_STYLE
from prisma.ui.figures.base import placeholder_fig
from prisma.ui.components import _choice


def tab_cr_attenuation():
    """``CR attenuation`` tab (``value='cratten'``)."""
    return dcc.Tab(label='CR attenuation', value='cratten', style=_TAB_STYLE,
            selected_style=_TAB_SEL, children=[
        html.Div(style={'paddingTop': '10px'}, children=[
            html.P('Cosmic-ray ionisation rate ζ<sub>H₂</sub> vs column density, '
                   'with reference bands 𝓛, 𝓗, 𝓤 for low, high and upper-limit CR spectra; '
                   'add one or more model profiles from the sliders or overlay grid.',
                   style=_PAGE_INTRO),
            html.Div([
                html.Div([
                    html.Label('X axis', style=_CTRL_LABEL),
                    _choice(id='cr-atten-xaxis', options=CR_ATTEN_XAXIS_OPTIONS,
                                   value='nh2', **_RADIO),
                ], style={'flex': '1', 'minWidth': '160px', 'marginRight': '12px'}),
                html.Div([
                    html.Label('Onset N_eff = N(H₂) + N(H)/2 (cm⁻²)', style=_CTRL_LABEL),
                    dcc.Input(id='cr-atten-stop-rate', type='number',
                              value=cra.DEFAULT_STOPPING_RATE,
                              placeholder='1e20',
                              style={'width': '100%', 'fontSize': '13px'}),
                ], style={'flex': '1', 'minWidth': '160px', 'marginRight': '12px'}),
                html.Div([
                    _choice(multi=True, 
                        id='cr-atten-options',
                        options=[
                            {'label': ' Reference 𝓛 / 𝓗 / 𝓤 bands', 'value': 'padovani'},
                            {'label': ' Extrapolate profiles to 10²⁵ cm⁻²', 'value': 'extrap'},
                            {'label': ' Attenuation onset markers (◆)', 'value': 'threshold'},
                        ],
                        value=['padovani', 'extrap', 'threshold'],
                        style={'fontSize': '13px'},
                    ),
                ], style={'flex': '1.6', 'minWidth': '240px'}),
            ], style={'display': 'flex', 'alignItems': 'flex-end', 'flexWrap': 'wrap',
                      'padding': '10px 14px',
                      'borderRadius': '8px', 'marginBottom': '10px'}),
            html.Div([
                html.Button('Add current model', id='cr-atten-add', n_clicks=0,
                            className='btn btn-primary',
                            style={'marginRight': '8px'}),
                html.Button('Add all overlay matches', id='cr-atten-add-overlay', n_clicks=0,
                            className='btn btn-overlay',
                            style={'marginRight': '8px'}),
                html.Button('Clear profiles', id='cr-atten-clear', n_clicks=0,
                            className='btn btn-danger-ghost'),
            ], style={'padding': '0 18px 10px'}),
            html.Div([
                html.Label('Profiles to plot', style=_CTRL_LABEL),
                _choice(multi=True, id='cr-atten-active', options=[], value=[],
                              style={'fontSize': '13px'}),
            ], style={'padding': '0 18px 12px'}),
            dcc.Loading(id='loading-cr-atten', type='circle', children=[
                dcc.Graph(id='plot-cr-atten', figure=placeholder_fig(), config=_GRAPH_CFG),
            ]),
        ]),
    ])
