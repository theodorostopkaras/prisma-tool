"""Layout of the Thermal tab."""
from dash import dcc, html

from prisma.constants import NUM_INPUT_MAX
from prisma.ui.styles import (
    _CTRL_BOX, _CTRL_LABEL, _GRAPH_CFG, _NESTED_TAB_SEL, _NESTED_TAB_STYLE, _PAGE_INTRO, _RADIO,
    _TAB_SEL, _TAB_STYLE
)
from prisma.ui.figures.base import placeholder_fig
from prisma.ui.components import _choice, _section, _section_row


def tab_thermal():
    """``Thermal`` tab (``value='thermal'``)."""
    return dcc.Tab(label='Thermal', value='thermal', style=_TAB_STYLE,
            selected_style=_TAB_SEL, children=[
        html.Div(style={'paddingTop': '10px'}, children=[
            html.P('Thermal balance and per-component heating and cooling rates vs depth.',
                   style=_PAGE_INTRO),
            dcc.Tabs(id='thermal-subtabs', value='thermal-depth',
                     style={'marginTop': '4px'},
                     content_style={'paddingTop': '16px'}, children=[
                dcc.Tab(label='Depth profiles', value='thermal-depth',
                        style=_NESTED_TAB_STYLE, selected_style=_NESTED_TAB_SEL,
                        children=[
                    dcc.Loading(id='loading-thermal', type='circle', children=[
                        html.Div([
                            dcc.Graph(id='plot-thermal', figure=placeholder_fig(), config=_GRAPH_CFG,
                                      style={'flex': '1', 'minWidth': '0'}),
                            dcc.Graph(id='plot-heat-breakdown', figure=placeholder_fig(), config=_GRAPH_CFG,
                                      style={'flex': '1', 'minWidth': '0'}),
                        ], style={'display': 'flex', 'gap': '12px', 'marginBottom': '12px'}),
                        html.Div([
                            dcc.Graph(id='plot-cool-breakdown', figure=placeholder_fig(), config=_GRAPH_CFG,
                                      style={'flex': '1', 'minWidth': '0'}),
                            html.Div(style={'flex': '1', 'minWidth': '0'}),
                        ], style={'display': 'flex', 'gap': '12px'}),
                    ]),
                ]),
                dcc.Tab(label='Grid-integrated rates', value='thermal-crir',
                        style=_NESTED_TAB_STYLE, selected_style=_NESTED_TAB_SEL,
                        children=[
                    html.P('Grid-integrated diagnostics: each heating / cooling '
                           'mechanism is volume-integrated (\u222B 4\u03C0r\u00B2 rate n dr) per '
                           'model and plotted against the chosen x-axis parameter (\u03B6 '
                           'by default), one panel per selected value of the panel '
                           'parameter (n_H by default). Only parameters that vary in the '
                           'loaded grid are offered; all others are held at the current '
                           'slider values.',
                           style=_PAGE_INTRO),
                    html.Div([
                        html.Div([
                            html.Label('x axis', style=_CTRL_LABEL),
                            dcc.Dropdown(id='therm-crir-x', options=[], value='crir',
                                         clearable=False, style={'fontSize': '13px'}),
                        ], style={'minWidth': '170px', 'marginRight': '12px'}),
                        html.Div([
                            html.Label('Panels (y in the regime map)', style=_CTRL_LABEL),
                            dcc.Dropdown(id='therm-crir-y', options=[], value='density',
                                         clearable=False, style={'fontSize': '13px'}),
                        ], style={'minWidth': '170px', 'marginRight': '12px'}),
                        html.Div([
                            html.Label('Panel values  log\u2081\u2080', style=_CTRL_LABEL),
                            dcc.Dropdown(id='therm-crir-densities', options=[], value=[],
                                         multi=True,
                                         placeholder='Load a grid\u2026 then pick values',
                                         style={'fontSize': '13px'}),
                        ], style={'flex': '2', 'minWidth': '240px', 'marginRight': '12px'}),
                        html.Div([
                            html.Label('Stack threshold', style=_CTRL_LABEL),
                            dcc.Slider(id='therm-crir-threshold', min=0.0, max=0.3,
                                       step=0.01, value=0.01,
                                       marks={0: '0', 0.1: '0.1', 0.2: '0.2', 0.3: '0.3'},
                                       tooltip={'placement': 'bottom'}),
                        ], style={'flex': '1', 'minWidth': '180px', 'marginRight': '12px'}),
                    ], className='kosma-panel',
                       style={'display': 'flex', 'alignItems': 'flex-start',
                              'flexWrap': 'wrap', 'padding': '10px 14px',
                              'marginBottom': '12px'}),
                    _section_row(_section('Channel filtering', html.Div([
                        html.Div([
                            html.Label('Min rate floor [erg s\u207B\u00B9]', style=_CTRL_LABEL),
                            dcc.Input(id='therm-minrate', type='number', value=0,
                                      debounce=True, style={'width': '140px'}),
                        ], style={**_CTRL_BOX, 'minWidth': '160px'}),
                        html.Div([
                            html.Label('Top N channels (0 = all)', style=_CTRL_LABEL),
                            dcc.Input(id='therm-topn', type='number', value=0,
                                      min=0, max=NUM_INPUT_MAX, step=1, debounce=True,
                                      style={'width': '90px'}),
                        ], style={**_CTRL_BOX, 'minWidth': '140px'}),
                        html.Div([
                            html.Label('Min points / channel', style=_CTRL_LABEL),
                            dcc.Input(id='therm-minpoints', type='number', value=2,
                                      min=1, max=NUM_INPUT_MAX, step=1, debounce=True,
                                      style={'width': '90px'}),
                        ], style={**_CTRL_BOX, 'minWidth': '120px'}),
                        html.Div([
                            html.Label('Totals', style=_CTRL_LABEL),
                            dcc.Checklist(id='therm-show-totals',
                                          options=[{'label': ' show totals', 'value': 'on'}],
                                          value=['on'], **_RADIO),
                        ], style={**_CTRL_BOX, 'minWidth': '120px'}),
                    ], className='kosma-panel',
                       style={'display': 'flex', 'alignItems': 'flex-start',
                              'flexWrap': 'wrap', 'padding': '10px 14px',
                              'marginBottom': '12px'}), span=12)),
                    dcc.Loading(id='loading-thermal-crir', type='circle', children=[
                        dcc.Graph(id='plot-heat-contrib-crir', figure=placeholder_fig(),
                                  config=_GRAPH_CFG, style={'marginBottom': '12px'}),
                        dcc.Graph(id='plot-abs-heatcool-crir', figure=placeholder_fig(),
                                  config=_GRAPH_CFG, style={'marginBottom': '12px'}),
                        html.P('Share bars: each '
                               'channel\'s % of the total heating / cooling, same channels '
                               'as above. With an HDF5 overlay loaded, the attenuated grid '
                               'stands hatched next to the main grid at every x value.',
                               style=_PAGE_INTRO),
                        dcc.Graph(id='plot-heatcool-share', figure=placeholder_fig(),
                                  config=_GRAPH_CFG),
                    ]),
                    html.H4('Rate-regime map',
                            style={'fontSize': '14px', 'margin': '18px 0 6px'}),
                    html.P('One cell per model: which of two channels dominates the '
                           'grid-integrated rate. With the attenuated grid loaded as HDF5 '
                           'overlay, cells whose dominant channel flips are orange '
                           '(channel 2 \u2192 channel 1 when \u03B6 is attenuated) or '
                           'magenta (the reverse). Limits are log\u2081\u2080 “min, max”, '
                           'widened to whole cells. Axes follow the x-axis and panel '
                           'choices above; other parameters stay at the sliders.',
                           style=_PAGE_INTRO),
                    html.Div([
                        html.Div([
                            html.Label('Rates', style=_CTRL_LABEL),
                            _choice(id='therm-regime-kind', value='heat', options=[
                                {'label': ' heating', 'value': 'heat'},
                                {'label': ' cooling', 'value': 'cool'}], **_RADIO),
                        ], style={**_CTRL_BOX, 'minWidth': '100px'}),
                        html.Div([
                            html.Label('Channel 1', style=_CTRL_LABEL),
                            dcc.Dropdown(id='therm-regime-ch1', options=[], value=None,
                                         clearable=False, style={'fontSize': '13px'}),
                        ], style={**_CTRL_BOX, 'minWidth': '190px'}),
                        html.Div([
                            html.Label('Channel 2', style=_CTRL_LABEL),
                            dcc.Dropdown(id='therm-regime-ch2', options=[], value=None,
                                         clearable=False, style={'fontSize': '13px'}),
                        ], style={**_CTRL_BOX, 'minWidth': '190px'}),
                        html.Div([
                            html.Label('x limits', style=_CTRL_LABEL),
                            dcc.Input(id='therm-regime-xlim', type='text', value='',
                                      placeholder='-17, -13', debounce=True,
                                      style={'width': '110px'}),
                        ], style={**_CTRL_BOX, 'minWidth': '120px'}),
                        html.Div([
                            html.Label('y limits', style=_CTRL_LABEL),
                            dcc.Input(id='therm-regime-ylim', type='text', value='',
                                      placeholder='0, 4', debounce=True,
                                      style={'width': '110px'}),
                        ], style={**_CTRL_BOX, 'minWidth': '120px', 'marginRight': '0'}),
                    ], className='kosma-panel',
                       style={'display': 'flex', 'alignItems': 'flex-start',
                              'flexWrap': 'wrap', 'padding': '10px 14px',
                              'marginBottom': '12px'}),
                    dcc.Loading(type='circle', children=[
                        dcc.Graph(id='plot-rate-regime', figure=placeholder_fig(),
                                  config=_GRAPH_CFG),
                    ]),
                ]),
            ]),
        ]),
    ])
