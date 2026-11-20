"""Layout of the Chemistry tab."""
from dash import dcc, html

from prisma.core import chem_network
from prisma.constants import (
    CHEM_DEFAULT_NREAC, DEFAULT_REACT_RANKING, N_PARAMS, REACT_RANKING_OPTIONS
)
from prisma.ui.styles import (
    _CTRL_BOX, _CTRL_LABEL, _GRAPH_CFG, _PAGE_INTRO, _RADIO, _TAB_SEL, _TAB_STYLE
)
from prisma.ui.figures.base import placeholder_fig
from prisma.ui.components import _choice, _net_slider_block


def tab_chemistry():
    """``Chemistry`` tab (``value='chemistry'``)."""
    return dcc.Tab(label='Chemistry', value='chemistry', style=_TAB_STYLE, selected_style=_TAB_SEL,
            children=[
        html.Div(style={'paddingTop': '10px'}, children=[
            html.P('Top formation and destruction reactions for a selected species '
                   '(load a chemistry grid on the Load tab — standalone or with an HDF5 '
                   'structure grid; an optional overlay chemistry grid adds dashed '
                   'comparison curves). In chemistry-only mode the sliders index the '
                   'chemistry filenames; load an HDF5 grid for depth profiles and '
                   'abundance colormaps. Choose how reactions '
                   'are ranked: fractional contribution to the total rate, or '
                   'rate per X particle. '
                   'Below, separate formation and destruction networks show all '
                   'partners in those same top-N reactions (reactants left, products right). '
                   'Switch the network to Dominant to keep only the top reactions (by rate '
                   'contribution) of every species on the path, and tick cosmic-ray paths '
                   'only to see the routes started or ended by cosmic rays (CRP / CRPHOT / '
                   'CR-DES) or by the cosmic-ray ions H⁺, H₂⁺, H₃⁺, He⁺. '
                   'Dotted arrows are steps driven by those ions; in Dominant mode arrow '
                   'width follows each reaction\'s % contribution.',
                   style=_PAGE_INTRO),
            html.Div([
                html.Div([
                    html.Label('Reaction species', style=_CTRL_LABEL),
                    dcc.Dropdown(id='react-species', options=[], value=None,
                                 placeholder='Load a chemistry grid\u2026',
                                 style={'fontSize': '13px'}),
                ], style={'flex': '2', 'minWidth': '200px', 'marginRight': '12px'}),
                html.Div([
                    html.Label('Top reactions / depth point', style=_CTRL_LABEL),
                    dcc.Input(id='react-n', type='number', value=CHEM_DEFAULT_NREAC,
                              min=1, max=50, step=1,
                              style={'width': '90px', 'padding': '7px 9px', 'fontSize': '13px',
                                     'border': '1px solid var(--border)', 'borderRadius': '6px'}),
                ], style={'flex': '1', 'minWidth': '150px', 'marginRight': '12px'}),
                html.Div([
                    html.Label('Ranking metric', style=_CTRL_LABEL),
                    _choice(id='react-ranking', options=REACT_RANKING_OPTIONS,
                                   value=DEFAULT_REACT_RANKING, **_RADIO),
                ], style={**_CTRL_BOX, 'marginRight': '0'}),
            ], className='kosma-panel',
            style={'display': 'flex', 'alignItems': 'flex-start',
                   'padding': '10px 14px'}),
            dcc.Loading(id='loading-chemistry', type='circle', children=[
                html.Div([
                    html.Div([
                        dcc.Graph(id='plot-react-formation', figure=placeholder_fig(), config=_GRAPH_CFG,
                                  style={'width': '100%'}),
                        html.Div(id='react-contrib-formation'),
                    ], style={'flex': '1', 'minWidth': '0'}),
                    html.Div([
                        dcc.Graph(id='plot-react-destruction', figure=placeholder_fig(), config=_GRAPH_CFG,
                                  style={'width': '100%'}),
                        html.Div(id='react-contrib-destruction'),
                    ], style={'flex': '1', 'minWidth': '0'}),
                ], style={'display': 'flex', 'gap': '12px', 'marginTop': '12px',
                          'alignItems': 'flex-start'}),
            ]),
            html.H4('Reaction shares across the grid',
                    style={'fontSize': '14px', 'margin': '22px 0 6px', 'fontWeight': '600'}),
            html.P('Share of the total integrated formation (up) and destruction (down) '
                   'rate of the species above, per reaction, for every model along the '
                   'x-axis parameter, one panel per panel value; other parameters stay at '
                   'the slider values. A reaction is drawn when it is in the top N '
                   '(Top reactions above) of at least one shown model; grey = all others. '
                   'Group by partner sums the reactions with the same other reactant '
                   '(e⁻, hν, CR, CO, …) for destruction, or the same reactants for '
                   'formation; Process type groups into photo, cosmic rays, grain / '
                   'desorption, e⁻ recombination, ion–neutral and neutral–neutral.',
                   style=_PAGE_INTRO),
            html.Div([
                html.Div([
                    html.Label('x axis', style=_CTRL_LABEL),
                    dcc.Dropdown(id='react-grid-x', options=[], value='crir',
                                 clearable=False, style={'fontSize': '13px'}),
                ], style={'minWidth': '170px', 'marginRight': '12px'}),
                html.Div([
                    html.Label('Panels', style=_CTRL_LABEL),
                    dcc.Dropdown(id='react-grid-y', options=[], value='density',
                                 clearable=False, style={'fontSize': '13px'}),
                ], style={'minWidth': '170px', 'marginRight': '12px'}),
                html.Div([
                    html.Label('Panel values  log₁₀', style=_CTRL_LABEL),
                    dcc.Dropdown(id='react-grid-panels', options=[], value=[], multi=True,
                                 placeholder='Load a chemistry grid…',
                                 style={'fontSize': '13px'}),
                ], style={'flex': '2', 'minWidth': '240px', 'marginRight': '12px'}),
                html.Div([
                    html.Label('Group by', style=_CTRL_LABEL),
                    _choice(id='react-grid-group', value='reaction', options=[
                        {'label': 'Reaction', 'value': 'reaction'},
                        {'label': 'Partner', 'value': 'partner'},
                        {'label': 'Process type', 'value': 'process'}]),
                ], style={'marginRight': '12px'}),
                html.Div([
                    html.Label('Style', style=_CTRL_LABEL),
                    _choice(id='react-grid-style', value='area', options=[
                        {'label': 'Stacked areas', 'value': 'area'},
                        {'label': 'Lines', 'value': 'lines'}]),
                ]),
            ], className='kosma-panel',
               style={'display': 'flex', 'alignItems': 'flex-start', 'flexWrap': 'wrap',
                      'padding': '10px 14px', 'marginBottom': '10px'}),
            dcc.Loading(type='circle', children=dcc.Graph(
                id='plot-react-grid-share', figure=placeholder_fig(), config=_GRAPH_CFG,
                style={'width': '100%'})),
            html.H4('Model family profiles',
                    style={'fontSize': '14px', 'margin': '22px 0 6px', 'fontWeight': '600'}),
            html.P('Depth profiles of every model along one parameter (one colour per '
                   'model; other parameters at the slider values): a context profile, '
                   'the local share |R_j|/Σ|R| of the top N reactions of the species '
                   'above in each depth cell (line style = reaction), and its abundance.',
                   style=_PAGE_INTRO),
            html.Div([
                html.Div([
                    html.Label('Models along', style=_CTRL_LABEL),
                    dcc.Dropdown(id='react-fam-vary', options=[], value='fuv',
                                 clearable=False, style={'fontSize': '13px'}),
                ], style={'minWidth': '170px', 'marginRight': '12px'}),
                html.Div([
                    html.Label('Reactions', style=_CTRL_LABEL),
                    _choice(id='react-fam-mode', value='destruction', options=[
                        {'label': 'Destruction', 'value': 'destruction'},
                        {'label': 'Formation', 'value': 'formation'}]),
                ], style={'marginRight': '12px'}),
                html.Div([
                    html.Label('Context panel', style=_CTRL_LABEL),
                    dcc.Dropdown(id='react-fam-context', options=[], value='fH2',
                                 clearable=False, style={'fontSize': '13px'}),
                ], style={'minWidth': '200px'}),
            ], className='kosma-panel',
               style={'display': 'flex', 'alignItems': 'flex-start', 'flexWrap': 'wrap',
                      'padding': '10px 14px', 'marginBottom': '10px'}),
            dcc.Loading(type='circle', children=dcc.Graph(
                id='plot-react-family', figure=placeholder_fig(), config=_GRAPH_CFG,
                style={'width': '100%'})),
            html.H4('Reaction pathway network',
                    style={'fontSize': '14px', 'margin': '22px 0 6px', 'fontWeight': '600'}),
            html.Div(id='react-network-status', style={**_PAGE_INTRO, 'marginBottom': '8px'}),
            dcc.Store(id='react-net-highlight', data=None),
            dcc.Store(id='react-net-hidden', data=[]),
            html.Div([_net_slider_block(d) for d in range(N_PARAMS)],
                     className='kosma-panel',
                     style={'display': 'flex', 'flexWrap': 'wrap',
                            'alignItems': 'flex-start', 'padding': '12px 16px',
                            'marginBottom': '8px'}),
            html.Div([
                html.Div([
                    html.Label('Upstream depth', style=_CTRL_LABEL),
                    dcc.Input(id='react-chain-upstream', type='number',
                              min=0, max=6, step=1,
                              value=chem_network.DEFAULT_CHAIN_UPSTREAM,
                              style={'width': '90px', 'padding': '7px 9px', 'fontSize': '13px',
                                     'border': '1px solid var(--border)', 'borderRadius': '6px'}),
                ], style={'marginRight': '12px'}),
                html.Div([
                    html.Label('Downstream depth', style=_CTRL_LABEL),
                    dcc.Input(id='react-chain-downstream', type='number',
                              min=0, max=6, step=1,
                              value=chem_network.DEFAULT_CHAIN_DOWNSTREAM,
                              style={'width': '90px', 'padding': '7px 9px', 'fontSize': '13px',
                                     'border': '1px solid var(--border)', 'borderRadius': '6px'}),
                ], style={'marginRight': '12px'}),
                html.Div([
                    html.Label('Max nodes', style=_CTRL_LABEL,
                               title='Node cap of the network (empty = automatic, grows with depth)'),
                    dcc.Input(id='react-chain-maxnodes', type='number',
                              min=5, max=300, step=1, value=None, placeholder='auto',
                              debounce=True,
                              style={'width': '90px', 'padding': '7px 9px', 'fontSize': '13px',
                                     'border': '1px solid var(--border)', 'borderRadius': '6px'}),
                ], style={'marginRight': '12px'}),
                html.Div([
                    html.Label('Branches / species', style=_CTRL_LABEL,
                               title='Formation / destruction channels followed per '
                                     'neighbouring species'),
                    dcc.Input(id='react-chain-branches', type='number',
                              min=1, max=50, step=1,
                              value=chem_network.CHAIN_BRANCH_LIMIT, debounce=True,
                              style={'width': '90px', 'padding': '7px 9px', 'fontSize': '13px',
                                     'border': '1px solid var(--border)', 'borderRadius': '6px'}),
                ], style={'marginRight': '12px'}),
                html.Div([
                    html.Label('Species text', style=_CTRL_LABEL,
                               title='Font size of species names in the boxes (pt)'),
                    dcc.Input(id='react-species-label-size', type='number',
                              min=8, max=40, step=1,
                              value=chem_network.DEFAULT_SPECIES_LABEL_SIZE,
                              style={'width': '90px', 'padding': '7px 9px', 'fontSize': '13px',
                                     'border': '1px solid var(--border)', 'borderRadius': '6px'}),
                ], style={'marginRight': '12px'}),
                html.Div([
                    html.Label('Partner text', style=_CTRL_LABEL,
                               title='Font size of reaction partners on the arrows (pt)'),
                    dcc.Input(id='react-partner-label-size', type='number',
                              min=8, max=40, step=1,
                              value=chem_network.DEFAULT_PARTNER_LABEL_SIZE,
                              style={'width': '90px', 'padding': '7px 9px', 'fontSize': '13px',
                                     'border': '1px solid var(--border)', 'borderRadius': '6px'}),
                ], style={'marginRight': '22px'}),
                html.Div([
                    html.Label('Network', style=_CTRL_LABEL,
                               title='Dominant: every species keeps only its top '
                                     'reactions by rate contribution'),
                    _choice(id='react-net-mode',
                                   options=[{'label': ' Full', 'value': 'full'},
                                            {'label': ' Dominant', 'value': 'dominant'}],
                                   value='full', style={'minWidth': '120px'}, **_RADIO),
                ], style={'marginRight': '12px'}),
                html.Div([
                    html.Label('Reactions / species', style=_CTRL_LABEL,
                               title='Top formation / destruction reactions kept per '
                                     'species in Dominant mode'),
                    dcc.Input(id='react-dom-k', type='number',
                              min=1, max=10, step=1, value=3,
                              style={'width': '90px', 'padding': '7px 9px', 'fontSize': '13px',
                                     'border': '1px solid var(--border)', 'borderRadius': '6px'}),
                ], style={'marginRight': '12px'}),
                html.Div([
                    html.Label(' ', style=_CTRL_LABEL),
                    dcc.Checklist(
                        id='react-net-cr',
                        options=[{'label': ' cosmic-ray paths only', 'value': 'cr'}],
                        value=[],
                        style={'fontSize': '13px', 'whiteSpace': 'nowrap'}),
                ], title='Keep only routes that contain a '
                         'cosmic-ray reaction (CRP / CRPHOT / CR-DES) or a '
                         'cosmic-ray ion reactant (H+, H2+, H3+, He+)',
                   style={'marginRight': '22px', 'alignSelf': 'flex-end'}),
                html.Div([
                    html.Label('Include', style=_CTRL_LABEL),
                    dcc.Checklist(
                        id='react-chain-isotopes',
                        options=[{'label': ' isotopes', 'value': 'iso'}],
                        value=[],
                        style={'fontSize': '13px', 'whiteSpace': 'nowrap'}),
                ], style={'marginRight': '16px', 'alignSelf': 'flex-end'}),
                html.Div([
                    html.Label('\u00a0', style=_CTRL_LABEL),
                    dcc.Checklist(
                        id='react-chain-ice',
                        options=[{'label': ' ice / grain', 'value': 'ice'}],
                        value=[],
                        style={'fontSize': '13px', 'whiteSpace': 'nowrap'}),
                ], style={'marginRight': '12px', 'alignSelf': 'flex-end'}),
                html.Div([
                    html.Label('\u00a0', style=_CTRL_LABEL),
                    html.Button('Hide selected', id='btn-react-net-hide', n_clicks=0,
                                title='Click a species box, then hide it from the figure',
                                className='btn btn-ghost btn-sm',
                                style={'marginRight': '8px'}),
                    html.Button('Show all', id='btn-react-net-show-all', n_clicks=0,
                                title='Restore every hidden species',
                                className='btn btn-ghost btn-sm',
                                style={'marginRight': '8px'}),
                    html.Button('Clear highlight', id='btn-react-net-clear', n_clicks=0,
                                className='btn btn-danger-ghost btn-sm'),
                ], style={'alignSelf': 'flex-end'}),
            ], style={'display': 'flex', 'alignItems': 'flex-end',
                      'flexWrap': 'wrap', 'marginBottom': '8px'}),
            html.Div(id='react-net-hidden-bar', style={'marginBottom': '10px'}),
            dcc.Graph(
                id='plot-react-network',
                figure=placeholder_fig(),
                config={**_GRAPH_CFG, 'responsive': True},
                style={'width': '100%', 'maxWidth': '100%',
                       'height': '1020px', 'maxHeight': '1020px',
                       'minHeight': '720px', 'marginBottom': '16px',
                       'overflow': 'hidden'},
            ),
        ]),
    ])
