"""Layout of the Intensities tab."""
from dash import dcc, html

from prisma.constants import SIMLINE_DEFAULT_IDEF, SIMLINE_IDEF_OPTIONS, SLICE_PLANES
from prisma.ui.styles import (
    _ALL_BTN_STYLE, _CTRL_BOX, _CTRL_LABEL, _GRAPH_CFG, _NESTED_TAB_SEL, _NESTED_TAB_STYLE,
    _PAGE_INTRO, _RADIO, _SCALE_OPTIONS, _SEG, _SLICE_PANELS_ROW_STYLE, _TAB_SEL, _TAB_STYLE
)
from prisma.ui.figures.base import placeholder_fig
from prisma.ui.components import (
    _choice, _int_contour_overlay_row, _int_slice_panel, _interp_control_row,
    _rgb_intensity_controls, _section, _section_row, _shift_control_row, _spaghetti_controls
)


def tab_intensities():
    """``Intensities`` tab (``value='intensities'``)."""
    return dcc.Tab(label='Intensities', value='intensities', style=_TAB_STYLE,
            selected_style=_TAB_SEL, children=[
        html.Div(style={'paddingTop': '10px'}, children=[
            html.P('Line intensities from the model HDF5 files or per-model .smli files. Select several '
                   'species and/or transitions (or Add all species / Add all transitions) '
                   'to overlay spectra and add extra contour rows under the main maps. '
                   'Without an overlay the three slice planes appear side by side as '
                   'square panels; grids are resampled in log parameter space before '
                   'plotting. With an overlay each plane expands to three sub-plots '
                   'side by side (reference, overlay, x-shift) stacked vertically.',
                   style=_PAGE_INTRO),
            html.Div([
                html.Div([
                    html.Label('Quantity', style=_CTRL_LABEL),
                    _choice(id='int-idef', options=SIMLINE_IDEF_OPTIONS,
                                   value=SIMLINE_DEFAULT_IDEF, **_RADIO),
                ], style={'flex': '1.4', 'minWidth': '220px', 'marginRight': '12px'}),
                html.Div([
                    html.Label('Viewing angle', style=_CTRL_LABEL),
                    _choice(id='hdf5-angle', options=[], value=None, **_RADIO),
                ], id='hdf5-angle-wrap',
                    style={'display': 'none', 'minWidth': '160px', 'marginRight': '12px'}),
                html.Div([
                    html.Label('Species', style=_CTRL_LABEL),
                    dcc.Dropdown(id='int-species', options=[], value=[],
                                 multi=True,
                                 placeholder='Load line intensities\u2026',
                                 style={'fontSize': '13px'}),
                ], style={'flex': '1.2', 'minWidth': '160px', 'marginRight': '8px'}),
                html.Button('Add all species', id='btn-int-all-species', n_clicks=0,
                            className='btn btn-primary btn-sm', style=_ALL_BTN_STYLE),
                html.Div([
                    html.Label('Contour Z scale', style=_CTRL_LABEL),
                    _choice(id='int-zscale', options=_SCALE_OPTIONS,
                                   value='log', **_SEG),
                ], style={**_CTRL_BOX, 'marginLeft': '12px', 'marginRight': '0'}),
                # One transition dropdown per selected species (for grid maps);
                # the flat selection ('species||idx') lives in the store.
                dcc.Store(id='int-transition', data=[]),
                html.Div(id='int-transition-rows',
                         style={'flexBasis': '100%', 'marginTop': '10px'}),
            ], className='kosma-panel',
            style={'display': 'flex', 'alignItems': 'flex-start',
                   'flexWrap': 'wrap',
                   'padding': '10px 14px', 'marginBottom': '10px'}),
            _section_row(
                _section('Interpolation & resampling', _interp_control_row(prefix='int-'),
                         span=6),
                _section('Attenuation x-shift matching', _shift_control_row(prefix='int-'),
                         span=2),
                _section('Contour overlays', _int_contour_overlay_row(),
                         span=4),
            ),
            dcc.Tabs(id='int-subtabs', value='int-maps',
                     style={'marginTop': '4px'}, children=[
                dcc.Tab(label='Maps', value='int-maps',
                        style=_NESTED_TAB_STYLE, selected_style=_NESTED_TAB_SEL,
                        children=[
                    dcc.Loading(id='loading-int-spectrum', type='circle', children=[
                        dcc.Graph(id='plot-int-spectrum', figure=placeholder_fig(),
                                  config=_GRAPH_CFG,
                                  style={'marginBottom': '12px'}),
                    ]),
                    html.Div([_int_slice_panel(p['id']) for p in SLICE_PLANES],
                             id='int-slice-panels-wrap',
                             style=_SLICE_PANELS_ROW_STYLE),
                    dcc.Loading(id='loading-int-contour-extra', type='circle', children=[
                        html.Div(id='int-contour-extra-rows'),
                    ]),
                    _spaghetti_controls(),
                    _rgb_intensity_controls(),
                ]),
                dcc.Tab(label='Ratios', value='int-ratios',
                        style=_NESTED_TAB_STYLE, selected_style=_NESTED_TAB_SEL,
                        children=[
                    html.P('Line-intensity ratios from the species and transitions '
                           'selected above. Intra-molecule (one species, two or more '
                           'transitions): higher-energy / lower-energy '
                           '(e.g. CO(2-1)/CO(1-0)). Inter-molecule (two or more species): '
                           'higher priority / lower '
                           '(C⁺ > C > HCO⁺ > CO > …).',
                           style=_PAGE_INTRO),
                    html.Div([
                        html.Div([
                            html.Label('Line ratios', style=_CTRL_LABEL),
                            dcc.Dropdown(id='int-ratio-selector', options=[], value=[],
                                         multi=True,
                                         placeholder='Select two transitions or two species\u2026',
                                         style={'fontSize': '13px'}),
                        ], style={'flex': '2', 'minWidth': '260px', 'marginRight': '12px'}),
                        html.Button('Add all ratios', id='btn-int-all-ratios', n_clicks=0,
                                    className='btn btn-primary btn-sm',
                                    style=_ALL_BTN_STYLE),
                    ], className='kosma-panel',
                       style={'display': 'flex', 'alignItems': 'flex-start',
                              'flexWrap': 'wrap',
                              'padding': '10px 14px', 'marginBottom': '10px'}),
                    html.Div(id='int-ratio-hint', className='kosma-muted',
                             style={'marginBottom': '8px'}),
                    dcc.Loading(id='loading-int-ratios', type='circle', children=[
                        html.Div(id='int-ratio-rows'),
                    ]),
                ]),
                dcc.Tab(label='CO SLED', value='int-co-sled',
                        style=_NESTED_TAB_STYLE, selected_style=_NESTED_TAB_SEL,
                        children=[
                    html.P('α = (L11-10 + L12-11 + L13-12) / (L5-4 + L6-5 + L7-6) per model; '
                           'class I α < 0.33, II 0.33–0.66, III > 0.66. Uses the CO lines of '
                           'the selected quantity (K km/s or erg).', style=_PAGE_INTRO),
                    html.Button('Count models', id='int-co-alpha-btn', n_clicks=0,
                                className='btn btn-primary btn-sm',
                                style={'marginBottom': '10px'}),
                    html.Div([
                        dcc.Graph(id='int-co-alpha-fig', figure=placeholder_fig(),
                                  config=_GRAPH_CFG,
                                  style={'width': '640px', 'height': '560px', 'flex': 'none'}),
                        html.Div(id='int-co-alpha-table',
                                 style={'flex': '1', 'minWidth': '320px', 'marginLeft': '12px'}),
                    ], style={'display': 'flex', 'alignItems': 'flex-start', 'flexWrap': 'wrap'}),
                ]),
            ]),
        ]),
    ])
