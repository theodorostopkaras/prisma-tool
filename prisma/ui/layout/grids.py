"""Layout of the Grids tab."""
from dash import dcc, html

from prisma.constants import SLICE_PLANES
from prisma.core.abundance_pdf import _APDF_X
from prisma.ui.styles import (
    _ALL_BTN_STYLE, _CTRL_BOX, _CTRL_LABEL, _GRAPH_CFG, _NESTED_TAB_SEL, _NESTED_TAB_STYLE,
    _PAGE_INTRO, _RADIO, _SCALE_OPTIONS, _SEG, _SLICE_PANELS_ROW_STYLE, _TAB_SEL, _TAB_STYLE
)
from prisma.ui.figures.base import placeholder_fig
from prisma.ui.components import (
    _advanced_details, _choice, _grid_3d_layout, _grid_fits_header_table, _ice_slice_block,
    _interp_control_row, _path_browse_row, _rgb_grid_controls, _section, _section_row,
    _shift_control_row, _slice_panel
)


def tab_grids():
    """``Grids`` tab (``value='grids'``)."""
    return dcc.Tab(label='Grids', value='grids', className='grp-grids',
            style=_TAB_STYLE, selected_style=_TAB_SEL,
            children=[
        html.Div(style={'paddingTop': '10px'}, children=[
            html.P('Contour maps over the full model grid. Use the abundance box, the '
                   'column-density box, or both — the first selection fills the three '
                   'main panels, and every extra quantity gets its own row of slice maps. '
                   'Add all species / Add all column densities fill each box. Without an '
                   'overlay grid the three slice planes appear side by side as square '
                   'panels. Grids are resampled in log parameter space '
                   'before plotting. With an overlay loaded, each plane expands to three '
                   'sub-plots (reference, overlay, x-shift) stacked vertically.',
                   style=_PAGE_INTRO),
            html.Div([
                html.Div([
                    html.Div([
                        html.Label('Abundance / diagnostics', style=_CTRL_LABEL),
                        dcc.Dropdown(id='contour-quantity', options=[], value=[],
                                     multi=True,
                                     placeholder='Load a grid\u2026 then pick X(species) or a diagnostic',
                                     style={'fontSize': '13px'}),
                    ], style={'flex': '2', 'minWidth': '260px', 'marginRight': '12px'}),
                    html.Button('Add all species', id='btn-contour-all-species', n_clicks=0,
                                className='btn btn-primary btn-sm', style=_ALL_BTN_STYLE),
                    html.Div([
                        html.Label('Contour Z scale', style=_CTRL_LABEL),
                        _choice(id='contour-zscale', options=_SCALE_OPTIONS,
                                       value='log', **_SEG),
                    ], style={**_CTRL_BOX, 'marginLeft': '18px', 'marginRight': '0'}),
                ], style={'display': 'flex', 'alignItems': 'flex-start',
                          'flexWrap': 'wrap', 'width': '100%',
                          'marginBottom': '10px'}),
                html.Div([
                    html.Div([
                        html.Label('Column density N (cm\u207B\u00B2)', style=_CTRL_LABEL),
                        dcc.Dropdown(id='contour-cdens', options=[], value=[],
                                     multi=True,
                                     placeholder='Optional \u2014 pick N(species) to show alongside or instead of abundances',
                                     style={'fontSize': '13px'}),
                    ], style={'flex': '2', 'minWidth': '260px', 'marginRight': '12px'}),
                    html.Button('Add all column densities', id='btn-contour-all-cdens', n_clicks=0,
                                title='HDF5 Integrated quantities/Column densities (cd_*)',
                                className='btn btn-primary btn-sm', style=_ALL_BTN_STYLE),
                ], style={'display': 'flex', 'alignItems': 'flex-start',
                          'flexWrap': 'wrap', 'width': '100%'}),
            ], className='kosma-panel',
            style={'padding': '10px 14px', 'marginBottom': '10px'}),
            _section_row(
                _section('Interpolation & resampling', _interp_control_row(prefix=''),
                         span=8),
                _section('Attenuation x-shift matching', _shift_control_row(prefix=''),
                         span=4, cols=1),
            ),
            dcc.Tabs(id='grid-subtabs', value='grid-maps',
                     style={'marginTop': '4px'},
                     content_style={'paddingTop': '16px'}, children=[
                dcc.Tab(label='Maps', value='grid-maps',
                        style=_NESTED_TAB_STYLE, selected_style=_NESTED_TAB_SEL,
                        children=[
                    html.Div([
                        html.Div([
                            html.Label('Export displayed slices as FITS',
                                       style=_CTRL_LABEL),
                            _path_browse_row(
                                'grid-fits-dir', 'btn-browse-grid-fits',
                                placeholder='./grid_slices_fits (default)',
                                browse_title='Open a folder window and pick where '
                                             'the FITS slices are written',
                            ),
                        ], style={'flex': '2', 'minWidth': '260px',
                                  'marginRight': '12px'}),
                        html.Button('Export FITS', id='btn-grid-export-fits',
                                    n_clicks=0, className='btn btn-primary btn-sm',
                                    title='One FITS file per panel shown below: '
                                          'physical values, current slices and '
                                          'interpolation'),
                        dcc.Loading(type='circle', parent_style={'flexBasis': '100%'},
                                    children=html.Div(
                                        id='grid-fits-status', className='kosma-muted',
                                        style={'marginTop': '6px'})),
                        html.Div(_advanced_details(
                            'FITS header cards (KoSens layout)',
                            html.P('Type a value to override it in every exported file. '
                                   'Empty Value = the Default: from the grid config, '
                                   'computed per slice, or written empty. Delete a row '
                                   'to drop the card.', style=_PAGE_INTRO),
                            _grid_fits_header_table(),
                            html.Button('Add card', id='btn-grid-fits-add-card',
                                        n_clicks=0, className='btn btn-ghost btn-sm',
                                        style={'marginTop': '6px'}),
                        ), style={'flexBasis': '100%', 'marginTop': '8px'}),
                    ], className='kosma-panel',
                       style={'display': 'flex', 'alignItems': 'flex-end',
                              'flexWrap': 'wrap', 'padding': '10px 14px',
                              'marginBottom': '10px'}),
                    html.Div([_slice_panel(p['id']) for p in SLICE_PLANES],
                             id='slice-panels-wrap',
                             style=_SLICE_PANELS_ROW_STYLE),
                    dcc.Loading(id='loading-grid-contour-extra', type='circle', children=[
                        html.Div(id='grid-contour-extra-rows'),
                    ]),
                    _rgb_grid_controls(),
                ]),
                dcc.Tab(label='Ratios', value='grid-ratios',
                        style=_NESTED_TAB_STYLE, selected_style=_NESTED_TAB_SEL,
                        children=[
                    html.P('Abundance ratios from the species selected above '
                           '(needs two or more). Intra-list pairs use a fixed '
                           'molecule priority so the higher-priority species is in '
                           'the numerator (C⁺ > C > HCO⁺ > CO > ¹³CO > …). '
                           'Equal-priority pairs keep your selection order.',
                           style=_PAGE_INTRO),
                    html.Div([
                        html.Div([
                            html.Label('Abundance ratios', style=_CTRL_LABEL),
                            dcc.Dropdown(id='grid-ratio-selector', options=[], value=[],
                                         multi=True,
                                         placeholder='Select two or more species above\u2026',
                                         style={'fontSize': '13px'}),
                        ], style={'flex': '2', 'minWidth': '260px', 'marginRight': '12px'}),
                        html.Button('Add all ratios', id='btn-grid-all-ratios', n_clicks=0,
                                    className='btn btn-primary btn-sm', style=_ALL_BTN_STYLE),
                    ], className='kosma-panel',
                       style={'display': 'flex', 'alignItems': 'flex-start',
                              'flexWrap': 'wrap',
                              'padding': '10px 14px', 'marginBottom': '10px'}),
                    html.Div(id='grid-ratio-hint', className='kosma-muted',
                             style={'marginBottom': '8px'}),
                    dcc.Loading(id='loading-grid-ratios', type='circle', children=[
                        html.Div(id='grid-ratio-rows'),
                    ]),
                ]),
                dcc.Tab(label='Abundance PDF', value='grid-apdf',
                        style=_NESTED_TAB_STYLE, selected_style=_NESTED_TAB_SEL,
                        children=[
                    html.P('Abundance PDF: a 2-D histogram of species abundance '
                           'versus a per-depth x quantity (local \u03B6_H / n_H by '
                           'default), aggregating every depth point over the three grid '
                           'axes (n_H, \u03C7, \u03B6, or the axes that vary in the '
                           'grid; other parameters fixed to the sliders). "Split by" '
                           'makes one panel per value of a grid parameter; one figure is '
                           'produced per selected species.',
                           style=_PAGE_INTRO),
                    html.Div([
                        html.Div([
                            html.Label('Species', style=_CTRL_LABEL),
                            dcc.Dropdown(id='apdf-species', options=[], value=[],
                                         multi=True,
                                         placeholder='Load a grid\u2026 then pick species',
                                         style={'fontSize': '13px'}),
                        ], style={'flex': '2', 'minWidth': '240px', 'marginRight': '12px'}),
                        html.Div([
                            html.Label('Abundance', style=_CTRL_LABEL),
                            _choice(id='apdf-dens-choice',
                                           options=[{'label': 'relative n/n_H', 'value': 'rel'},
                                                    {'label': 'number n', 'value': 'number'},
                                                    {'label': 'column N', 'value': 'column'}],
                                           value='rel', **_RADIO),
                        ], style={**_CTRL_BOX, 'minWidth': '150px'}),
                        html.Div([
                            html.Label('x axis', style=_CTRL_LABEL),
                            dcc.Dropdown(id='apdf-x', value='zeta_n', clearable=False,
                                         options=[{'label': v[0], 'value': k}
                                                  for k, v in _APDF_X.items()],
                                         style={'fontSize': '13px'}),
                        ], style={**_CTRL_BOX, 'minWidth': '210px'}),
                        html.Div([
                            html.Label('Split by', style=_CTRL_LABEL),
                            dcc.Dropdown(id='apdf-split', value='crir', clearable=False,
                                         options=[{'label': 'none', 'value': 'none'}],
                                         style={'fontSize': '13px'}),
                        ], style={**_CTRL_BOX, 'minWidth': '170px'}),
                        html.Div([
                            html.Label('Histogram bins', style=_CTRL_LABEL),
                            dcc.Input(id='apdf-nbins', type='number', value=100,
                                      min=5, max=400, step=5, debounce=True,
                                      style={'width': '90px'}),
                        ], style={**_CTRL_BOX, 'minWidth': '120px'}),
                        html.Div([
                            html.Label('Options', style=_CTRL_LABEL),
                            dcc.Checklist(id='apdf-log-color',
                                          options=[{'label': ' log color', 'value': 'on'}],
                                          value=['on'], **_RADIO),
                            dcc.Checklist(id='apdf-overplot-avg',
                                          options=[{'label': ' binned average', 'value': 'on'}],
                                          value=[], **_RADIO),
                        ], style={**_CTRL_BOX, 'minWidth': '150px'}),
                    ], className='kosma-panel',
                       style={'display': 'flex', 'alignItems': 'flex-start',
                              'flexWrap': 'wrap', 'padding': '10px 14px',
                              'marginBottom': '12px'}),
                    dcc.Loading(id='loading-apdf', type='circle', children=[
                        html.Div(id='apdf-rows'),
                    ]),
                ]),
                dcc.Tab(label='Trends', value='grid-trends',
                        style=_NESTED_TAB_STYLE, selected_style=_NESTED_TAB_SEL,
                        children=[
                    html.P('A grid quantity against one parameter, one line per value of '
                           'a second parameter; the other parameters stay at the slider '
                           'values. ⟨x(X)⟩ = N(X)/N_H is the column-averaged abundance '
                           '(KoSens integrated columns, N_H = N(H) + 2N(H₂) + N(H⁺)).',
                           style=_PAGE_INTRO),
                    html.Div([
                        html.Div([
                            html.Label('Quantity', style=_CTRL_LABEL),
                            dcc.Dropdown(id='trend-quantity', options=[], value=None,
                                         clearable=False,
                                         placeholder='Load a grid…',
                                         style={'fontSize': '13px'}),
                        ], style={'flex': '2', 'minWidth': '260px', 'marginRight': '12px'}),
                        html.Div([
                            html.Label('x axis', style=_CTRL_LABEL),
                            dcc.Dropdown(id='trend-x', options=[], value='fuv',
                                         clearable=False, style={'fontSize': '13px'}),
                        ], style={'minWidth': '170px', 'marginRight': '12px'}),
                        html.Div([
                            html.Label('One line per', style=_CTRL_LABEL),
                            dcc.Dropdown(id='trend-line', options=[], value='density',
                                         clearable=False, style={'fontSize': '13px'}),
                        ], style={'minWidth': '170px'}),
                    ], className='kosma-panel',
                       style={'display': 'flex', 'alignItems': 'flex-start',
                              'flexWrap': 'wrap', 'padding': '10px 14px',
                              'marginBottom': '10px'}),
                    dcc.Loading(type='circle', children=dcc.Graph(
                        id='plot-grid-trend', figure=placeholder_fig(), config=_GRAPH_CFG,
                        style={'width': '100%'})),
                ]),
                dcc.Tab(label='Ices', value='grid-ices',
                        style=_NESTED_TAB_STYLE, selected_style=_NESTED_TAB_SEL,
                        children=[
                    html.P('Ice composition for grids with grain-surface (J-prefixed) '
                           'species. Each ice gets its share of the total ice, '
                           'f = X_i / Σ X_ice, from clump-integrated abundances '
                           '(number fraction). Left: the ice that dominates each '
                           'model of the slice (hover for the top three). Right: '
                           'the mean share of every ice over the slice, largest '
                           'first. Each plane has its own slice slider.',
                           style=_PAGE_INTRO),
                    html.Div(id='grid-ice-hint', className='kosma-muted'),
                    *[_ice_slice_block(p['id']) for p in SLICE_PLANES],
                ]),
                dcc.Tab(label='3D fronts', value='grid-3d',
                        style=_NESTED_TAB_STYLE, selected_style=_NESTED_TAB_SEL,
                        children=_grid_3d_layout()),
            ]),
        ]),
    ])
