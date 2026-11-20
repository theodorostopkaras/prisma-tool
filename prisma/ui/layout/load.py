"""Layout of the Load tab."""
from dash import dcc, html

from prisma.ui.styles import _PAGE_INTRO, _TAB_SEL, _TAB_STYLE
from prisma.ui.components import _browse_btn, _load_card


def tab_load(default_dir, recursive):
    """``Load`` tab (``value='load'``)."""
    return dcc.Tab(label='Load', value='load', className='grp-data',
            style=_TAB_STYLE, selected_style=_TAB_SEL,
            children=[
        html.Div(style={'paddingTop': '14px'}, children=[
            html.P('Load model grids and line-intensity directories to explore PDR models. '
                   'Click Browse to open a file window on this computer and pick any '
                   'model file in the folder you want (the folder is filled in for you), '
                   'or paste a path. Primary grids drive the parameter sliders; overlay '
                   'grids appear as dashed lines for comparison (e.g. attenuated vs. '
                   'unattenuated models).',
                   style=_PAGE_INTRO),

            html.Div(className='load-grid', children=[
                # Primary
                html.Div([
                    html.H3([
                        html.Span(className='accent-bar'),
                        'Primary grids',
                    ], className='load-section-title'),
                    html.P(
                        'Main HDF5 grid and line intensities that define the parameter space. '
                        'These populate the sliders and drive visualizations.',
                        className='load-section-desc',
                    ),
                    _load_card(
                        'HDF5 model grid',
                        'depth profiles, abundances, heating/cooling',
                        html.Div([
                            html.Div([
                                dcc.Input(
                                    id='dir-input', type='text', value=default_dir,
                                    placeholder='Browse or paste /path/to/pdrgrid_hdf5',
                                    className='kosma-input',
                                ),
                                _browse_btn('btn-browse-dir'),
                                dcc.Checklist(
                                    id='recursive-check',
                                    options=[{'label': ' recursive', 'value': 'rec'}],
                                    value=['rec'] if recursive else [],
                                    style={'fontSize': '13px', 'whiteSpace': 'nowrap',
                                           'alignSelf': 'center'},
                                ),
                                html.Button('Load grid', id='btn-load', n_clicks=0,
                                            className='btn btn-primary'),
                                html.Button('Clear', id='btn-clear-grid', n_clicks=0,
                                            className='btn btn-danger-ghost'),
                            ], className='load-card-row'),
                            html.Div(id='load-status', className='load-status'),
                        ]),
                        accent='blue',
                    ),
                    _load_card(
                        'Chemistry grid',
                        'reaction rates (can load standalone or with HDF5)',
                        html.Div([
                            html.Div([
                                dcc.Input(
                                    id='chem-dir-input', type='text', value='',
                                    placeholder='Browse or paste /path/to/chemistrygrid',
                                    className='kosma-input',
                                ),
                                _browse_btn('btn-browse-chem'),
                                dcc.Checklist(
                                    id='chem-recursive-check',
                                    options=[{'label': ' recursive', 'value': 'rec'}],
                                    value=[],
                                    style={'fontSize': '13px', 'whiteSpace': 'nowrap',
                                           'alignSelf': 'center'},
                                ),
                                html.Button('Load chemistry', id='btn-load-chem', n_clicks=0,
                                            className='btn btn-success'),
                                html.Button('Clear', id='btn-clear-chem', n_clicks=0,
                                            className='btn btn-danger-ghost'),
                            ], className='load-card-row'),
                            html.Div(id='chem-status', className='load-status'),
                        ]),
                        accent='green',
                    ),
                    dcc.Store(id='chem-state', data=0),
                    _load_card(
                        'Line-intensity directory',
                        'line intensities & spectra (can load standalone)',
                        html.Div([
                            html.Div([
                                dcc.Input(
                                    id='simline-dir-input', type='text', value='',
                                    placeholder='Browse or paste /path/to/line/intensities',
                                    className='kosma-input',
                                ),
                                _browse_btn('btn-browse-simline'),
                                dcc.Checklist(
                                    id='simline-recursive-check',
                                    options=[{'label': ' recursive', 'value': 'rec'}],
                                    value=[],
                                    style={'fontSize': '13px', 'whiteSpace': 'nowrap',
                                           'alignSelf': 'center'},
                                ),
                                html.Button('Load lines', id='btn-load-simline', n_clicks=0,
                                            className='btn btn-purple'),
                                html.Button('Clear', id='btn-clear-simline', n_clicks=0,
                                            className='btn btn-danger-ghost'),
                            ], className='load-card-row'),
                            html.Div(id='simline-status', className='load-status'),
                        ]),
                        accent='purple',
                    ),
                    dcc.Store(id='simline-state', data=0),
                ], className='kosma-panel load-section'),

                # Overlay
                html.Div([
                    html.H3([
                        html.Span(className='accent-bar overlay'),
                        'Overlay grids',
                        html.Span(' (comparison)', className='kosma-muted',
                                  style={'fontWeight': '400', 'fontSize': '13px',
                                         'marginLeft': '6px', 'letterSpacing': '0',
                                         'textTransform': 'none'}),
                    ], className='load-section-title'),
                    html.P(
                        'Secondary grids for comparison (e.g. attenuated CRIR models). '
                        'Overlays appear as dashed lines on profiles, reaction rates on the '
                        'Chemistry tab, and enable triple-panel intensity views.',
                        className='load-section-desc',
                    ),
                    _load_card(
                        'Overlay HDF5 grid',
                        'dashed lines on profiles',
                        html.Div([
                            html.Div([
                                dcc.Input(
                                    id='overlay-dir-input', type='text', value='',
                                    placeholder='Browse or paste /path/to/attenuated_grid_hdf5',
                                    className='kosma-input',
                                ),
                                _browse_btn('btn-browse-overlay'),
                                dcc.Checklist(
                                    id='overlay-recursive-check',
                                    options=[{'label': ' recursive', 'value': 'rec'}],
                                    value=[],
                                    style={'fontSize': '13px', 'whiteSpace': 'nowrap',
                                           'alignSelf': 'center'},
                                ),
                                html.Button('Load overlay', id='btn-load-overlay', n_clicks=0,
                                            className='btn btn-overlay'),
                                html.Button('Clear', id='btn-clear-overlay', n_clicks=0,
                                            className='btn btn-danger-ghost'),
                            ], className='load-card-row'),
                            html.Div(id='overlay-status', className='load-status'),
                        ]),
                        accent='overlay',
                    ),
                    dcc.Store(id='overlay-state', data=0),
                    _load_card(
                        'Overlay chemistry grid',
                        'dashed reaction rates on Chemistry tab',
                        html.Div([
                            html.Div([
                                dcc.Input(
                                    id='chem-overlay-dir-input', type='text', value='',
                                    placeholder='Browse or paste /path/to/attenuated_chemistrygrid',
                                    className='kosma-input',
                                ),
                                _browse_btn('btn-browse-chem-overlay'),
                                dcc.Checklist(
                                    id='chem-overlay-recursive-check',
                                    options=[{'label': ' recursive', 'value': 'rec'}],
                                    value=[],
                                    style={'fontSize': '13px', 'whiteSpace': 'nowrap',
                                           'alignSelf': 'center'},
                                ),
                                html.Button('Load overlay chemistry',
                                            id='btn-load-chem-overlay', n_clicks=0,
                                            className='btn btn-overlay'),
                                html.Button('Clear', id='btn-clear-chem-overlay',
                                            n_clicks=0, className='btn btn-danger-ghost'),
                            ], className='load-card-row'),
                            html.Div(id='chem-overlay-status', className='load-status'),
                        ]),
                        accent='overlay',
                    ),
                    dcc.Store(id='chem-overlay-state', data=0),
                    _load_card(
                        'Overlay line intensities',
                        'triple-panel shift on Intensities tab',
                        html.Div([
                            html.Div([
                                dcc.Input(
                                    id='simline-overlay-dir-input', type='text', value='',
                                    placeholder='Browse or paste /path/to/attenuated/line/intensities',
                                    className='kosma-input',
                                ),
                                _browse_btn('btn-browse-simline-overlay'),
                                dcc.Checklist(
                                    id='simline-overlay-recursive-check',
                                    options=[{'label': ' recursive', 'value': 'rec'}],
                                    value=[],
                                    style={'fontSize': '13px', 'whiteSpace': 'nowrap',
                                           'alignSelf': 'center'},
                                ),
                                html.Button('Load overlay lines',
                                            id='btn-load-simline-overlay', n_clicks=0,
                                            className='btn btn-overlay'),
                                html.Button('Clear', id='btn-clear-simline-overlay',
                                            n_clicks=0, className='btn btn-danger-ghost'),
                            ], className='load-card-row'),
                            html.Div(id='simline-overlay-status', className='load-status'),
                        ]),
                        accent='overlay',
                    ),
                    dcc.Store(id='simline-overlay-state', data=0),
                ], className='kosma-panel load-section'),
            ]),

            dcc.Store(id='cr-atten-profiles', data=[]),
        ]),
    ])
