"""Layout of the Spectra tab."""
from dash import dcc, html

from prisma.constants import (
    _CV_COL_HEIGHT, _CV_PPV_HEIGHT, _CV_SPEC_HEIGHT, CUBE_LINECAT_OPTIONS, CUBE_MAP_METRIC_OPTIONS,
    CUBE_SPEC_MODE_OPTIONS, CUBE_XAXIS_OPTIONS, DEFAULT_CUBE_LINECAT, DEFAULT_CUBE_MAP_METRIC,
    DEFAULT_CUBE_SPEC_MODE, DEFAULT_GRID_COLORMAP, DEFAULT_OBS_V_HIGH, DEFAULT_OBS_V_LOW,
    GRID_COLORMAP_OPTIONS, NUM_INPUT_MAX, OBS_ROW_OPTIONS, SIMLINE_DEFAULT_PV_QUANTITY,
    SIMLINE_PV_QUANTITY_OPTIONS
)
from prisma.ui.styles import (
    _CUBE_MAP_CFG, _GRAPH_CFG, _NESTED_TAB_SEL, _NESTED_TAB_STYLE,
    _PAGE_INTRO, _RADIO, _SCALE_OPTIONS, _SEG, _TAB_SEL, _TAB_STYLE
)
from prisma.ui.figures.base import placeholder_fig
from prisma.ui.components import (
    _choice, _field, _fields, _gaussian_guess_panel, _path_browse_row, _section, _section_row
)

_NOTE = {'fontSize': '12px', 'margin': '0'}


def _num(id_, **kw):
    """Full-width number input of a ``_field``."""
    return dcc.Input(id=id_, type='number', style={'width': '100%'}, **kw)


def _model_spectrum_tab():
    return dcc.Tab(label='Model spectrum', value='sp-ir',
                   style=_NESTED_TAB_STYLE, selected_style=_NESTED_TAB_SEL, children=[
        html.P('Emission spectrum stored in the model HDF5 '
               '(Integrated quantities/Spectrum) for the model selected '
               'with the sliders (IR continuum in Jy, or emerging intensity '
               'perpendicular to the cloud surface, depending on the model file).',
               style=_PAGE_INTRO),
        _section_row(_section('Display', _fields(
            _field('x axis', _choice(id='ir-x-axis', value='wavelength', options=[
                {'label': ' Wavelength (µm)', 'value': 'wavelength'},
                {'label': ' Frequency (GHz)', 'value': 'frequency'},
            ], **_RADIO)),
            _field('y scale', _choice(id='ir-y-scale', value='log', options=[
                {'label': ' log', 'value': 'log'},
                {'label': ' linear', 'value': 'linear'},
            ], **_RADIO)),
            _field('Overlays', dcc.Checklist(id='ir-regimes', value=[], options=[
                {'label': ' Show spectral regimes (UV … cm)', 'value': 'on'},
            ], **_RADIO), span=2),
        ), span=12)),
        dcc.Loading(type='circle', children=[
            dcc.Graph(id='plot-ir-spectrum', figure=placeholder_fig(), config=_GRAPH_CFG),
        ]),
    ])


def _model_pv_tab():
    return dcc.Tab(label='Model PV', value='sp-simline',
                   style=_NESTED_TAB_STYLE, selected_style=_NESTED_TAB_SEL, children=[
        html.P('Velocity-resolved spectra and position–velocity diagrams from model '
               'PV FITS cubes (brightness temperature or optical depth), with optional '
               'observational CLASS MATRIX / cube FITS overlay and multi-Gaussian '
               'line fitting.',
               style=_PAGE_INTRO),
        _section_row(
            _section('Model line', _fields(
                _field('Quantity', _choice(id='sp-quantity',
                                           options=SIMLINE_PV_QUANTITY_OPTIONS,
                                           value=SIMLINE_DEFAULT_PV_QUANTITY, **_RADIO)),
                _field('Species', dcc.Dropdown(id='sp-species', options=[], value=None,
                                               placeholder='Load line intensities…',
                                               style={'fontSize': '13px'})),
                _field('Transition(s)', dcc.Dropdown(id='sp-transition', options=[], value=[],
                                                     multi=True,
                                                     placeholder='Select species…',
                                                     style={'fontSize': '13px'}), span=2),
                _field('Position offsets (arcsec)',
                       dcc.Input(id='sp-positions', type='text', value='',
                                 placeholder='empty = spatial mean; e.g. 0, 21, 42',
                                 style={'width': '100%', 'fontSize': '13px'}), span=2),
            ), step='1', span=8),
            _section('PV diagram', _fields(
                _field('PV Z scale', _choice(id='sp-zscale', options=_SCALE_OPTIONS,
                                             value='linear', **_RADIO)),
                _field('PV colormap', dcc.Dropdown(id='sp-colorscale',
                                                   options=GRID_COLORMAP_OPTIONS,
                                                   value=DEFAULT_GRID_COLORMAP,
                                                   style={'fontSize': '13px'})),
                _field('Position min (arcsec)', _num('sp-pos-min', value=None,
                                                     placeholder='auto')),
                _field('Position max (arcsec)', _num('sp-pos-max', value=None,
                                                     placeholder='auto')),
            ), step='2', span=4),
        ),
        _section_row(
            _section('Observed spectrum (optional) — FITS cube / CLASS MATRIX', _fields(
                _field('FITS file path', _path_browse_row(
                    'obs-fits-path', 'btn-browse-obs-fits',
                    placeholder='Browse or paste /path/to/cube.fits',
                    browse_title='Open a file window and pick a FITS cube or CLASS MATRIX file',
                ), span='full'),
                _field('HDU index', _num('obs-hdu', value=1, min=0, max=NUM_INPUT_MAX, step=1)),
                _field('Spectrum selection', dcc.Dropdown(id='obs-row-mode',
                                                          options=OBS_ROW_OPTIONS, value='peak',
                                                          style={'fontSize': '13px'}), span=2),
                _field('Row / pixel index', _num('obs-row-index', value=0, min=0,
                                                 max=NUM_INPUT_MAX, step=1)),
                _field('Line core low (km/s)', _num('obs-v-low', value=DEFAULT_OBS_V_LOW,
                                                    step=0.5)),
                _field('Line core high (km/s)', _num('obs-v-high', value=DEFAULT_OBS_V_HIGH,
                                                     step=0.5)),
                _field('Overlay', dcc.Checklist(id='obs-overlay', options=[
                    {'label': ' Overlay on model spectrum', 'value': 'on'},
                ], value=['on'], style={'fontSize': '13px'}), span=2),
            ), step='3', span=8),
            _section('Gaussian fit',
                     _fields(
                         _field('N Gaussians', _num('obs-n-gauss', value=1, min=1, max=6,
                                                    step=1)),
                         _field('Fit', dcc.Checklist(id='obs-fit', options=[
                             {'label': ' Fit Gaussians (+ continuum)', 'value': 'on'},
                         ], value=['on'], style={'fontSize': '13px'})),
                     ),
                     _gaussian_guess_panel('obs', 1),
                     step='4', span=4),
        ),
        dcc.Loading(id='loading-spectra', type='circle', children=[
            dcc.Graph(id='plot-sp-spectrum', figure=placeholder_fig(), config=_GRAPH_CFG,
                      style={'marginBottom': '8px'}),
            html.Div(id='sp-fit-summary', style={'padding': '0 18px 12px'}),
            dcc.Graph(id='plot-sp-pv', figure=placeholder_fig(), config=_GRAPH_CFG),
        ]),
    ])


def _cube_channel_control():
    return html.Div([
        html.Div(id='cv-channel-label', children='Load a cube to browse channels',
                 style={'fontSize': '13px', 'fontWeight': '600', 'marginBottom': '4px'}),
        html.Div([
            html.Button('◀', id='cv-chan-prev', n_clicks=0, className='btn btn-ghost btn-sm',
                        title='Previous channel',
                        style={'minWidth': '40px', 'marginRight': '10px'}),
            html.Div(
                dcc.Slider(id='cv-channel', min=0, max=0, step=1, value=0,
                           marks={0: '0'}, disabled=True, updatemode='drag',
                           tooltip={'placement': 'bottom', 'always_visible': False}),
                style={'flex': '1', 'minWidth': '200px', 'paddingTop': '6px'},
            ),
            html.Button('▶', id='cv-chan-next', n_clicks=0, className='btn btn-ghost btn-sm',
                        title='Next channel',
                        style={'minWidth': '40px', 'marginLeft': '10px'}),
        ], style={'display': 'flex', 'alignItems': 'center', 'width': '100%'}),
    ])


def _cube_regions_control():
    return html.Div([
        html.P('Draw a box, circle/ellipse or polygon with the map tool bar '
               '(drag/resize to edit, erase tool to delete); the spectrum is '
               'the mean over every pixel inside the regions. Or place a '
               'circle by numbers (empty centre = map centre, empty radius = half beam):',
               className='kosma-muted', style=_NOTE),
        _fields(
            _field('ΔRA (″)', _num('cv-circ-ra', step=1, placeholder='centre')),
            _field('ΔDec (″)', _num('cv-circ-dec', step=1, placeholder='centre')),
            _field('Radius', _num('cv-circ-r', min=0, max=NUM_INPUT_MAX,
                                  placeholder='beam/2')),
            _field('Unit', _choice(id='cv-circ-unit', options=[
                {'label': ' arcsec', 'value': 'arcsec'},
                {'label': ' pc', 'value': 'pc'}], value='arcsec', **_RADIO)),
            _field('Distance (pc)', _num('cv-circ-dist', min=0, max=NUM_INPUT_MAX,
                                         placeholder='for pc')),
            html.Div([
                html.Button('Add circle', id='cv-add-circle', n_clicks=0,
                            className='btn btn-ghost btn-sm'),
                html.Button('Clear regions', id='cv-clear-regions', n_clicks=0,
                            className='btn btn-danger-ghost btn-sm'),
            ], className='kosma-field', style={'display': 'flex', 'gap': '8px'}),
        ),
    ])


def _cube_viewer_tab():
    return dcc.Tab(label='Cube viewer', value='sp-cube',
                   style=_NESTED_TAB_STYLE, selected_style=_NESTED_TAB_SEL, children=[
        html.P('Interactive view of an observational spectral cube. CLASS/GILDAS '
               'MATRIX tables are gridded as-is (missing cells stay blank). '
               'CASA image cubes (``*.image.fits``, ``*.pbcor.fits``, 3-D or 4-D '
               'with a Stokes axis) load from the image HDU; extra BEAMS tables '
               'are ignored. Use the channel slider to step through spectral '
               'planes (Map → Channel), or collapse a moment / peak map. A '
               'downsampled 3-D position–position–velocity volume sits below, '
               'with intensity on the colorbar. Spectrum can be a clicked pixel, '
               'a box/lasso region average, or the mean of every filled cell. '
               'Pick several cubes (browse other folders to add more): the first is '
               'the main cube, the others add a map panel and their spectrum over '
               'the same sky (CARTA-style). '
               'LINE in the FITS header is ignored — the species label comes from '
               'the filename and RESTFREQ / RESTFRQ.',
               style=_PAGE_INTRO),
        dcc.Store(id='cv-selection', data=None),
        # split from ``cv-files``: main cube path, overlay paths (map, spectrum, PPV)
        dcc.Store(id='cv-file', data=None),
        dcc.Store(id='cv-ppv-overlays', data=[]),
        dcc.Store(id='cv-g-shown', data=None),  # numbers the last fit wrote into the boxes
        _section_row(
            _section('Load cube', _fields(
                _field('FITS file or directory', _path_browse_row(
                    'cv-path', 'btn-browse-cv-path',
                    placeholder='Browse or paste /path/to/cube.fits or folder',
                    browse_title='Open a file window and pick any FITS cube '
                                 'in the folder you want to load',
                ), span='full'),
                _field('Cubes (first = main, more = overlays)', dcc.Dropdown(
                    id='cv-files', options=[], value=[], multi=True,
                    placeholder='Browse or paste a path above…',
                    style={'fontSize': '13px'}), span=2),
                _field('HDU', _num('cv-hdu', value=1, min=0, max=NUM_INPUT_MAX, step=1)),
            ), step='1', span=6),
            _section('Map and spectrum', _fields(
                _field('Map', _choice(id='cv-map-metric', options=CUBE_MAP_METRIC_OPTIONS,
                                      value=DEFAULT_CUBE_MAP_METRIC, **_RADIO)),
                _field('Spectrum', _choice(id='cv-spec-mode', options=CUBE_SPEC_MODE_OPTIONS,
                                           value=DEFAULT_CUBE_SPEC_MODE, **_RADIO)),
                _field('Map Z scale', _choice(id='cv-zscale', options=_SCALE_OPTIONS,
                                              value='linear', **_SEG)),
                _field('Colormap', dcc.Dropdown(id='cv-colorscale',
                                                options=GRID_COLORMAP_OPTIONS,
                                                value=DEFAULT_GRID_COLORMAP,
                                                style={'fontSize': '13px'})),
                _field('Line core low (km/s)', _num('cv-v-low', value=DEFAULT_OBS_V_LOW,
                                                    step=0.5)),
                _field('Line core high (km/s)', _num('cv-v-high', value=DEFAULT_OBS_V_HIGH,
                                                     step=0.5)),
            ), step='2', span=6),
        ),
        _section_row(
            _section('Gaussian fit',
                     _fields(
                         _field('N Gaussians', _num('cv-n-gauss', value=1, min=1, max=6,
                                                    step=1)),
                         _field('Fit', dcc.Checklist(id='cv-fit', options=[
                             {'label': ' Fit Gaussians (+ continuum)', 'value': 'on'},
                         ], value=['on'], style={'fontSize': '13px'}), span=2),
                     ),
                     _gaussian_guess_panel('cv', 1, autofill=True),
                     step='3', span=6),
            _section('Line identification', _fields(
                _field('Spectrum X axis', _choice(id='cv-xaxis', options=CUBE_XAXIS_OPTIONS,
                                                  value='velocity', **_RADIO)),
                _field('Line catalog', dcc.Dropdown(id='cv-linecat',
                                                    options=CUBE_LINECAT_OPTIONS,
                                                    value=DEFAULT_CUBE_LINECAT,
                                                    style={'fontSize': '13px'})),
                _field('Source VLSR (km/s)', _num('cv-v-source', value=0.0, step=0.5)),
                _field('E_u max (K)', _num('cv-eu-max', value=150.0, min=0,
                                           max=NUM_INPUT_MAX, step=10)),
                _field('Markers', dcc.Checklist(id='cv-mark-lines', options=[
                    {'label': ' Mark lines on spectrum', 'value': 'on'},
                ], value=['on'], style={'fontSize': '13px'}), span=2),
            ), step='4', span=6),
        ),
        _section_row(
            _section('Spectral channel', _cube_channel_control(), span=6),
            _section('Regions', _cube_regions_control(), span=6),
        ),
        dcc.Loading(id='loading-cube-viewer', type='circle', children=[
            html.Div([
                dcc.Graph(id='plot-cv-map', figure=placeholder_fig(
                              'Paste a CLASS MATRIX or cube FITS path'),
                          config=_CUBE_MAP_CFG,
                          style={'flex': '1', 'minWidth': '0',
                                 'height': f'{_CV_COL_HEIGHT}px'}),
                html.Div([
                    dcc.Graph(id='plot-cv-spectrum',
                              figure=placeholder_fig('Click a map pixel or select a region'),
                              config=_GRAPH_CFG,
                              style={'height': f'{_CV_SPEC_HEIGHT}px', 'flex': 'none'}),
                    html.Div(id='cv-stats', className='kosma-panel',
                             style={'padding': '12px 16px', 'marginTop': '8px', 'flex': '1',
                                    'minHeight': '0', 'overflowY': 'auto'}),
                ], style={'flex': '1', 'minWidth': '0', 'height': f'{_CV_COL_HEIGHT}px',
                          'display': 'flex', 'flexDirection': 'column'}),
            ], style={'display': 'flex', 'gap': '12px', 'alignItems': 'stretch',
                      'flexWrap': 'wrap'}),
            # Each figure below has its controls in the card directly above it.
            dcc.Graph(id='plot-cv-ppv',
                      figure=placeholder_fig('3-D position–position–velocity volume'),
                      config=_GRAPH_CFG, style={'height': f'{_CV_PPV_HEIGHT}px'}),
            _section_row(_section(
                'Channel maps',
                _fields(
                    _field('From (km/s)', _num('cv-chmap-vstart', value=None, step=0.5,
                                               debounce=True, placeholder='e.g. 20')),
                    _field('To (km/s)', _num('cv-chmap-vend', value=None, step=0.5,
                                             debounce=True, placeholder='e.g. 25')),
                    _field('Bin width (km/s)', _num('cv-chmap-bin', value=1.0, min=0,
                                                    max=NUM_INPUT_MAX, step=0.1,
                                                    debounce=True,
                                                    placeholder='native channels')),
                ),
                html.P('Each panel is ∫T dv over its velocity bin; all panels share '
                       'one colour scale. Leave the bin empty (or below the channel '
                       'width) for one panel per native channel.',
                       className='kosma-muted', style=_NOTE),
                span=12), style={'marginTop': '12px'}),
            dcc.Graph(id='plot-cv-chmaps',
                      figure=placeholder_fig(
                          'Velocity channel maps: enter a velocity range above'),
                      config=_GRAPH_CFG),
            _section_row(_section(
                'PV cut',
                _fields(
                    *[_field(lbl, _num(cid, value=None, step=0.1, debounce=True,
                                       placeholder='auto'))
                      for lbl, cid in (('Start ΔRA (′)', 'cv-pv-ra0'),
                                       ('Start ΔDec (′)', 'cv-pv-dec0'),
                                       ('End ΔRA (′)', 'cv-pv-ra1'),
                                       ('End ΔDec (′)', 'cv-pv-dec1'))],
                    _field('Cut width (′)', _num('cv-pv-width', value=0, min=0,
                                                 max=NUM_INPUT_MAX, step=0.1,
                                                 debounce=True)),
                ),
                html.P('Straight cut between two map offsets (arcmin, as on the map '
                       'axes); offset 0 is the red dot. Drag the white line or its ends on '
                       'the map, or draw a new one with the line tool. A width > 0 '
                       'averages spectra across the cut. Leave empty for a horizontal cut '
                       'through the map centre. The velocity axis follows the line-core '
                       'window.',
                       className='kosma-muted', style=_NOTE),
                span=12), style={'marginTop': '12px'}),
            dcc.Graph(id='plot-cv-pvcut',
                      figure=placeholder_fig('PV cut: load a cube'),
                      config={**_GRAPH_CFG, 'modeBarButtonsToAdd': ['drawline']}),
            html.Div(id='cv-line-table', className='kosma-panel',
                     style={'padding': '14px 18px', 'marginTop': '12px',
                            'maxHeight': '420px', 'overflowY': 'auto'}),
        ]),
    ])


def tab_spectra():
    """``Spectra`` tab (``value='spectra'``)."""
    return dcc.Tab(label='Spectra', value='spectra', className='grp-obs', style=_TAB_STYLE,
            selected_style=_TAB_SEL, children=[
        html.Div(style={'paddingTop': '10px'}, children=[
            html.P('Model position–velocity cubes, or a cube viewer for '
                   'observational CLASS/GILDAS MATRIX tables and spectral image cubes: '
                   'collapse the map, click a pixel (or box/lasso a region), and plot '
                   'that spectrum.',
                   style=_PAGE_INTRO),
            dcc.Tabs(id='spectra-subtabs', value='sp-simline',
                     style={'marginTop': '4px'},
                     content_style={'paddingTop': '16px'}, children=[
                _model_spectrum_tab(),
                _model_pv_tab(),
                _cube_viewer_tab(),
            ]),
        ]),
    ])
