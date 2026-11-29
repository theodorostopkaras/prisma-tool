"""Layout of the Profiles tab."""
from dash import dcc, html

from prisma.ui.styles import _GRAPH_CFG, _PAGE_INTRO, _TAB_SEL, _TAB_STYLE
from prisma.ui.figures.base import placeholder_fig


def tab_profiles():
    """``Profiles`` tab (``value='profiles'``)."""
    return dcc.Tab(label='Profiles', value='profiles', className='grp-profiles',
            style=_TAB_STYLE,
            selected_style=_TAB_SEL, children=[
        html.Div(style={'paddingTop': '10px'}, children=[
            html.P('Gas and dust temperatures plus H/H\u2082, C\u207A/C/CO and custom '
                   'species abundance profiles vs depth, the carbon budget and the '
                   'ice composition.',
                   style=_PAGE_INTRO),
            dcc.Loading(id='loading-profiles', type='circle', children=[
                html.Div([
                    html.Div([
                        dcc.Graph(id='plot-tgas', figure=placeholder_fig(), config=_GRAPH_CFG,
                                  style={'flex': '1', 'minWidth': '0'}),
                        dcc.Graph(id='plot-h-h2', figure=placeholder_fig(), config=_GRAPH_CFG,
                                  style={'flex': '1', 'minWidth': '0'}),
                    ], style={'display': 'flex', 'gap': '12px', 'marginBottom': '12px'}),
                    html.Div([
                        dcc.Graph(id='plot-cco', figure=placeholder_fig(), config=_GRAPH_CFG,
                                  style={'flex': '1', 'minWidth': '0'}),
                        html.Div([
                            html.Div([
                                html.Label('Species:', style={'fontWeight': '600', 'fontSize': '12px',
                                                              'whiteSpace': 'nowrap',
                                                              'marginRight': '8px'}),
                                dcc.Dropdown(id='species-selector', options=[], value=[], multi=True,
                                             placeholder='Select species to plot\u2026',
                                             style={'fontSize': '12px', 'flex': '1'}),
                            ], style={'display': 'flex', 'alignItems': 'center',
                                      'padding': '4px 0', 'marginBottom': '4px'}),
                            dcc.Graph(id='plot-custom', figure=placeholder_fig(), config=_GRAPH_CFG,
                                      style={'flex': '1'}),
                        ], style={'flex': '1', 'minWidth': '0', 'display': 'flex',
                                  'flexDirection': 'column'}),
                    ], style={'display': 'flex', 'gap': '12px'}),
                    dcc.Graph(id='plot-carbon-budget', figure=placeholder_fig(),
                              config=_GRAPH_CFG, style={'marginTop': '12px'}),
                    dcc.Graph(id='plot-ice-composition', figure=placeholder_fig(),
                              config=_GRAPH_CFG, style={'marginTop': '12px'}),
                ]),
            ]),
        ]),
    ])
