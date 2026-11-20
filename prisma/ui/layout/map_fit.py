"""Layout of the Map fit tab."""
from dash import dcc, html

from prisma.core import grid_fit as gf
from prisma.constants import (
    DEFAULT_INTERP_METHOD, INTERP_METHOD_OPTIONS, NUM_INPUT_MAX, SIMLINE_DEFAULT_IDEF,
    SIMLINE_MAPFIT_IDEF_OPTIONS
)
from prisma.ui.styles import (
    _CTRL_BOX, _CTRL_LABEL, _GRAPH_CFG, _PAGE_INTRO, _RADIO, _TAB_SEL, _TAB_STYLE
)
from prisma.ui.figures.base import placeholder_fig
from prisma.ui.docs_panel import _doc_details
from prisma.ui.components import _advanced_details, _choice, _fit_line_row, _path_browse_row


def tab_map_fit():
    """``Map fit`` tab (``value='mapfit'``)."""
    return dcc.Tab(label='Map fit', value='mapfit', style=_TAB_STYLE,
            selected_style=_TAB_SEL, children=[
        html.Div(style={'paddingTop': '10px'}, children=[
            html.P('Fit observational FITS intensity maps to the 3-D model line-intensity grid. '
                   'Requires a main grid and line intensities on the Load tab. The three fit axes are chosen '
                   'automatically from the varying parameters in the loaded grid '
                   '(density × FUV × ζ when all three vary; otherwise the first three '
                   'varying axes, e.g. density × mass × FUV for 4-token grids).',
                   style=_PAGE_INTRO),
            _doc_details('How the fit works: χ² minimum vs Bayesian grid posterior',
                         'map_fit_method.md', mathjax=True),
            html.Div([
                html.Div([
                    html.Label('Intensity units', style=_CTRL_LABEL),
                    _choice(id='fit-idef', options=SIMLINE_MAPFIT_IDEF_OPTIONS,
                                   value=SIMLINE_DEFAULT_IDEF, **_RADIO),
                ], style={'flex': '1.2', 'minWidth': '200px', 'marginRight': '12px'}),
                html.Div([
                    html.Label('3-D grid size (nz \u00d7 ny \u00d7 nx)', style=_CTRL_LABEL),
                    html.Div([
                        dcc.Input(id='fit-nz', type='number',
                                  value=gf.DEFAULT_TARGET_SHAPE_3D[0],
                                  min=2, max=200, step=1,
                                  style={'width': '58px', 'padding': '7px 6px',
                                         'fontSize': '13px', 'border': '1px solid var(--border)',
                                         'borderRadius': '6px'}),
                        html.Span(' \u00d7 ', style={'margin': '0 4px', 'color': 'var(--text-muted)'}),
                        dcc.Input(id='fit-ny', type='number',
                                  value=gf.DEFAULT_TARGET_SHAPE_3D[1],
                                  min=2, max=200, step=1,
                                  style={'width': '58px', 'padding': '7px 6px',
                                         'fontSize': '13px', 'border': '1px solid var(--border)',
                                         'borderRadius': '6px'}),
                        html.Span(' \u00d7 ', style={'margin': '0 4px', 'color': 'var(--text-muted)'}),
                        dcc.Input(id='fit-nx', type='number',
                                  value=gf.DEFAULT_TARGET_SHAPE_3D[2],
                                  min=2, max=200, step=1,
                                  style={'width': '58px', 'padding': '7px 6px',
                                         'fontSize': '13px', 'border': '1px solid var(--border)',
                                         'borderRadius': '6px'}),
                    ]),
                ], style={'flex': '1.1', 'minWidth': '200px', 'marginRight': '12px'}),
                html.Div([
                    html.Label('Interpolation method', style=_CTRL_LABEL),
                    dcc.Dropdown(id='fit-method', options=INTERP_METHOD_OPTIONS,
                                 value=DEFAULT_INTERP_METHOD, clearable=False,
                                 style={'fontSize': '13px'}),
                ], style={'flex': '1', 'minWidth': '120px', 'marginRight': '12px'}),
                html.Div([
                    html.Label('Output directory', style=_CTRL_LABEL),
                    _path_browse_row(
                        'fit-output-dir', 'btn-browse-fit-output',
                        placeholder='./map_fit_output (default)',
                        browse_title='Open a folder window and pick where map-fit output is written',
                    ),
                ], style={'flex': '2', 'minWidth': '220px'}),
            ], className='kosma-panel',
            style={'display': 'flex', 'alignItems': 'flex-end', 'flexWrap': 'wrap',
                   'padding': '10px 14px'}),
            html.Div([
                html.Div([
                    html.Label('Line', style=_CTRL_LABEL),
                    html.Label('Observed map (FITS)', style=_CTRL_LABEL),
                    html.Label('Error: number or FITS (blank = 20 %)', style=_CTRL_LABEL),
                    html.Span(),
                ], className='fit-line-row fit-line-head'),
                html.Div(id='fit-line-rows', children=[_fit_line_row(0)]),
                dcc.Store(id='fit-line-keys', data=[]),
                html.Div([
                    html.Button('Add line', id='btn-fit-add-line', n_clicks=0,
                                className='btn btn-ghost'),
                    html.Button('Add maps\u2026', id='btn-fit-add-maps', n_clicks=0,
                                className='btn btn-ghost',
                                title='Pick several observed FITS maps at once; '
                                      'each file becomes its own line row'),
                ], style={'display': 'flex', 'gap': '6px', 'marginTop': '2px'}),
                html.Div([
                    html.Label('Column density N_H map (optional, cm\u207b\u00b2): '
                               'FITS or a number', style=_CTRL_LABEL),
                    _path_browse_row(
                        'fit-nh-map', 'btn-browse-fit-nh',
                        placeholder='Blank = no correction (fit line ratios); '
                                    'N_H = N(H) + 2 N(H\u2082), not N(H\u2082)',
                        browse_title='Open a file window and pick the N_H column-density map',
                    ),
                    html.Div('Divides every observed line map and error by N_H and every '
                             'model intensity by its own clump N_H, as in KoSens. Ratios '
                             'are unaffected.',
                             style={'fontSize': '12px', 'color': 'var(--text-muted)',
                                    'marginTop': '4px'}),
                ], style={'marginTop': '12px', 'maxWidth': '760px'}),
            ], className='kosma-panel', style={'padding': '10px 14px'}),
            html.Div([
                html.Div([
                    html.Label('χ² analysis pixel (row, col)', style=_CTRL_LABEL),
                    html.Div([
                        dcc.Input(id='fit-chi2-i', type='number', value=98, min=0, max=NUM_INPUT_MAX, step=1,
                                  style={'width': '64px', 'padding': '7px 6px',
                                         'fontSize': '13px', 'border': '1px solid var(--border)',
                                         'borderRadius': '6px'}),
                        html.Span(', ', style={'margin': '0 4px'}),
                        dcc.Input(id='fit-chi2-j', type='number', value=48, min=0, max=NUM_INPUT_MAX, step=1,
                                  style={'width': '64px', 'padding': '7px 6px',
                                         'fontSize': '13px', 'border': '1px solid var(--border)',
                                         'borderRadius': '6px'}),
                    ]),
                ], style={'flex': '1', 'minWidth': '160px', 'marginRight': '12px'}),
                html.Div([
                    html.Label('Fit method', style=_CTRL_LABEL),
                    _choice(id='fit-mode', options=[
                        {'label': 'χ² minimum (best grid cell)', 'value': 'chi2'},
                        {'label': 'Bayesian grid posterior (median, 16–84 %)',
                         'value': 'bayes'},
                    ], value='chi2', style={'fontSize': '13px'}),
                ], style={'flex': '1.4', 'minWidth': '220px', 'marginRight': '12px'},
                    title='χ² minimum: lowest-χ² grid cell. Bayesian: posterior '
                          'exp(−χ²/2) × log-uniform prior on the grid; reports the '
                          'median, σ maps and edge probability. Same errors in both. '
                          'See “How the fit works” above.'),
                html.Div([
                    html.Label('Fit options', style=_CTRL_LABEL),
                    _choice(multi=True, 
                        id='fit-options',
                        options=[
                            {'label': ' create observed ratios', 'value': 'ratios'},
                            {'label': ' create model ratios', 'value': 'model_ratios'},
                            {'label': ' χ² analysis at pixel', 'value': 'chi2'},
                            {'label': ' uncertainty maps (slow)', 'value': 'unc'},
                            {'label': ' Δ (attenuation shift): refit with the '
                                      'attenuated overlay grid',
                             'value': 'atten'},
                        ],
                        value=['ratios', 'model_ratios', 'chi2', 'atten'],
                        style={'fontSize': '13px'},
                    ),
                ], style={'flex': '2', 'minWidth': '260px', 'marginRight': '12px'}),
                html.Div([
                    html.Button('Run map fit', id='btn-run-map-fit', n_clicks=0,
                                className='btn btn-success'),
                ], style={'flex': '0', 'alignSelf': 'flex-end'}),
            ], className='kosma-panel',
            style={'display': 'flex', 'alignItems': 'flex-end', 'flexWrap': 'wrap',
                   'padding': '10px 14px'}),
            html.Div(id='fit-progress-wrap', className='probe-progress',
                     style={'display': 'none'}, children=[
                html.Div(className='probe-progress-track', children=[
                    html.Div(id='fit-progress-fill', className='probe-progress-fill',
                             style={'width': '0%'}),
                ]),
                html.Div(id='fit-progress-label',
                         className='kosma-muted probe-progress-label'),
            ]),
            dcc.Interval(id='fit-progress-interval', interval=400, disabled=True,
                         n_intervals=0),
            _advanced_details('Map annotations (circles, scale bar)', html.Div([
                html.Div([
                    html.Label('Distance (pc)', style=_CTRL_LABEL),
                    dcc.Input(id='fit-ov-dist', type='number', min=0, max=NUM_INPUT_MAX, debounce=True,
                              placeholder='e.g. 1400', style={'width': '110px'}),
                ], style={**_CTRL_BOX, 'minWidth': '120px'}),
                html.Div([
                    html.Label('Circle radii (pc, comma-separated)', style=_CTRL_LABEL),
                    dcc.Input(id='fit-ov-radii', type='text', debounce=True,
                              placeholder='e.g. 0.5, 1', style={'width': '160px'}),
                ], style={**_CTRL_BOX, 'minWidth': '170px'}),
                html.Div([
                    html.Label('Scale bar (pc)', style=_CTRL_LABEL),
                    dcc.Input(id='fit-ov-scale', type='number', min=0, max=NUM_INPUT_MAX, debounce=True,
                              style={'width': '90px'}),
                ], style={**_CTRL_BOX, 'minWidth': '100px'}),
                html.Div([
                    html.Label('Colour', style=_CTRL_LABEL),
                    dcc.Input(id='fit-ov-color', type='text', value='red', debounce=True,
                              style={'width': '80px'}),
                ], style={**_CTRL_BOX, 'minWidth': '90px'}),
                html.Div('Circles of physical radius at the map centre and a scale bar '
                         'on every fitted map.',
                         style={'fontSize': '12px', 'opacity': 0.8, 'alignSelf': 'center'}),
            ], className='kosma-panel',
               style={'display': 'flex', 'alignItems': 'flex-end', 'flexWrap': 'wrap',
                      'padding': '10px 18px', 'margin': '8px 0'})),
            html.Div(id='fit-available-lines',
                     style={'padding': '0 18px 8px', 'fontSize': '12px', 'color': 'var(--text-muted)'}),
            html.Div(id='fit-status', style={'padding': '0 18px 12px'}),
            dcc.Store(id='fit-state', data=0),
            dcc.Loading(type='circle', children=[
                # Derived maps three per row: constant-CR fit, attenuated-CR fit,
                # then χ² / dominant line / Δ. The narrow-column height
                # comes from grid_fit._map_height.
                html.Div([
                    dcc.Graph(id='plot-fit-x', figure=placeholder_fig('Run a fit'),
                              config=_GRAPH_CFG, style={'width': '100%'}),
                    dcc.Graph(id='plot-fit-y', figure=placeholder_fig(),
                              config=_GRAPH_CFG, style={'width': '100%'}),
                    dcc.Graph(id='plot-fit-z', figure=placeholder_fig(),
                              config=_GRAPH_CFG, style={'width': '100%'}),
                    # Same parameters fitted with the attenuated-CR grids (row 2),
                    # on the constant-CR colour range; Δ below is log10(ζ_att/ζ).
                    dcc.Graph(id='plot-fit-atten-x', figure=placeholder_fig(),
                              config=_GRAPH_CFG, style={'width': '100%'}),
                    dcc.Graph(id='plot-fit-atten-y', figure=placeholder_fig(),
                              config=_GRAPH_CFG, style={'width': '100%'}),
                    dcc.Graph(id='plot-fit-atten-z', figure=placeholder_fig(),
                              config=_GRAPH_CFG, style={'width': '100%'}),
                    dcc.Graph(id='plot-fit-chi2', figure=placeholder_fig(),
                              config=_GRAPH_CFG, style={'width': '100%'}),
                    dcc.Graph(id='plot-fit-dominant', figure=placeholder_fig(),
                              config=_GRAPH_CFG, style={'width': '100%'}),
                    dcc.Graph(id='plot-fit-delta-att', figure=placeholder_fig(
                                  'Load an attenuated line-intensity overlay and run a fit '
                                  'for the Δ map'),
                              config=_GRAPH_CFG, style={'width': '100%'}),
                ], className='fit-fig-grid'),
                html.H4('Uncertainties', style={'padding': '0 18px', 'margin': '8px 0 4px',
                                                'fontSize': '15px', 'color': 'var(--text)'}),
                html.Div([
                    dcc.Graph(id='plot-fit-sigma-x', figure=placeholder_fig(),
                              config=_GRAPH_CFG, style={'width': '100%'}),
                    dcc.Graph(id='plot-fit-sigma-y', figure=placeholder_fig(),
                              config=_GRAPH_CFG, style={'width': '100%'}),
                    dcc.Graph(id='plot-fit-sigma-z', figure=placeholder_fig(),
                              config=_GRAPH_CFG, style={'width': '100%'}),
                    dcc.Graph(id='plot-fit-edge', figure=placeholder_fig(),
                              config=_GRAPH_CFG, style={'width': '100%'}),
                ], className='fit-fig-grid'),
                html.H4('Fitted parameter distributions', style={'padding': '0 18px',
                                                                'margin': '8px 0 4px',
                                                                'fontSize': '15px', 'color': 'var(--text)'}),
                html.Div([
                    dcc.Graph(id='plot-fit-kde', figure=placeholder_fig(),
                              config=_GRAPH_CFG, style={'width': '100%'}),
                ], style={'padding': '0 18px', 'marginBottom': '12px'}),
                html.H4('χ² analysis at pixel', style={'padding': '0 18px', 'margin': '8px 0 4px',
                                                       'fontSize': '15px', 'color': 'var(--text)'}),
                html.P('Set row/column above and re-run the fit, or change the pixel after a fit '
                         'to refresh the detailed χ² plots.',
                       style={'padding': '0 18px', 'margin': '0 0 8px', 'fontSize': '12px',
                              'color': 'var(--text-muted)'}),
                # Single χ² plots three per row; the multi-panel corner and contour
                # figures keep a full row so their panels stay readable.
                html.Div([
                    dcc.Graph(id='plot-fit-chi2-pixel', figure=placeholder_fig(),
                              config=_GRAPH_CFG, style={'width': '100%'}),
                    dcc.Graph(id='plot-fit-chi2-z', figure=placeholder_fig(),
                              config=_GRAPH_CFG, style={'width': '100%'}),
                    dcc.Graph(id='plot-fit-chi2-bars', figure=placeholder_fig(),
                              config=_GRAPH_CFG, style={'width': '100%'}),
                ], className='fit-fig-grid'),
                html.Div([
                    dcc.Graph(id='plot-fit-chi2-corner', figure=placeholder_fig(),
                              config=_GRAPH_CFG, style={'width': '100%'}),
                ], style={'padding': '0 18px', 'marginBottom': '12px'}),
                html.Div([
                    dcc.Graph(id='plot-fit-species-contours', figure=placeholder_fig(),
                              config=_GRAPH_CFG, style={'width': '100%'}),
                ], style={'padding': '0 18px', 'marginBottom': '12px'}),
                html.Div([
                    dcc.Graph(id='plot-fit-posterior', figure=placeholder_fig(),
                              config=_GRAPH_CFG, style={'width': '100%'}),
                ], style={'padding': '0 18px'}),
            ]),
        ]),
    ])
