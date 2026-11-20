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
    _CTRL_BOX, _CTRL_LABEL, _CUBE_MAP_CFG, _GRAPH_CFG, _NESTED_TAB_SEL, _NESTED_TAB_STYLE,
    _PAGE_INTRO, _RADIO, _SCALE_OPTIONS, _SEG, _TAB_SEL, _TAB_STYLE
)
from prisma.ui.figures.base import placeholder_fig
from prisma.ui.components import (
    _advanced_details, _choice, _gaussian_guess_panel, _path_browse_row
)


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
                dcc.Tab(label='Model spectrum', value='sp-ir',
                        style=_NESTED_TAB_STYLE, selected_style=_NESTED_TAB_SEL,
                        children=[
                    html.P('Emission spectrum stored in the model HDF5 '
                           '(Integrated quantities/Spectrum) for the model selected '
                           'with the sliders (IR continuum in Jy, or emerging intensity '
                           'perpendicular to the cloud surface, depending on the model file).',
                           style=_PAGE_INTRO),
                    html.Div([
                        html.Div([
                            html.Label('x axis', style=_CTRL_LABEL),
                            _choice(id='ir-x-axis', value='wavelength', options=[
                                {'label': ' Wavelength (\u00b5m)', 'value': 'wavelength'},
                                {'label': ' Frequency (GHz)', 'value': 'frequency'},
                            ], **_RADIO),
                        ], style=_CTRL_BOX),
                        html.Div([
                            html.Label('y scale', style=_CTRL_LABEL),
                            _choice(id='ir-y-scale', value='log', options=[
                                {'label': ' log', 'value': 'log'},
                                {'label': ' linear', 'value': 'linear'},
                            ], **_RADIO),
                        ], style=_CTRL_BOX),
                        html.Div([
                            html.Label('Overlays', style=_CTRL_LABEL),
                            dcc.Checklist(id='ir-regimes', value=[], options=[
                                {'label': ' Show spectral regimes (UV \u2026 cm)',
                                 'value': 'on'},
                            ], **_RADIO),
                        ], style=_CTRL_BOX),
                    ], className='kosma-panel',
                        style={'display': 'flex', 'flexWrap': 'wrap', 'marginBottom': '12px'}),
                    dcc.Loading(type='circle', children=[
                        dcc.Graph(id='plot-ir-spectrum', figure=placeholder_fig(),
                                  config=_GRAPH_CFG),
                    ]),
                ]),
                dcc.Tab(label='Model PV', value='sp-simline',
                        style=_NESTED_TAB_STYLE, selected_style=_NESTED_TAB_SEL,
                        children=[
            html.P('Velocity-resolved spectra and position–velocity diagrams from model '
                   'PV FITS cubes (brightness temperature or optical depth), with optional '
                   'observational CLASS MATRIX / cube FITS overlay and multi-Gaussian '
                   'line fitting.',
                   style=_PAGE_INTRO),
            html.Div([
                html.Div([
                    html.Label('Quantity', style=_CTRL_LABEL),
                    _choice(id='sp-quantity', options=SIMLINE_PV_QUANTITY_OPTIONS,
                                   value=SIMLINE_DEFAULT_PV_QUANTITY, **_RADIO),
                ], style={'flex': '1.4', 'minWidth': '220px', 'marginRight': '12px'}),
                html.Div([
                    html.Label('Species', style=_CTRL_LABEL),
                    dcc.Dropdown(id='sp-species', options=[], value=None,
                                 placeholder='Load line intensities\u2026',
                                 style={'fontSize': '13px'}),
                ], style={'flex': '1', 'minWidth': '140px', 'marginRight': '12px'}),
                html.Div([
                    html.Label('Transition(s)', style=_CTRL_LABEL),
                    dcc.Dropdown(id='sp-transition', options=[], value=[],
                                 multi=True,
                                 placeholder='Select species\u2026',
                                 style={'fontSize': '13px'}),
                ], style={'flex': '1.8', 'minWidth': '240px', 'marginRight': '12px'}),
                html.Div([
                    html.Label('Position offsets (arcsec)', style=_CTRL_LABEL),
                    dcc.Input(id='sp-positions', type='text', value='',
                              placeholder='empty = spatial mean; e.g. 0, 21, 42',
                              style={'width': '100%', 'fontSize': '13px'}),
                ], style={'flex': '2', 'minWidth': '220px', 'marginRight': '12px'}),
                html.Div([
                    html.Label('PV Z scale', style=_CTRL_LABEL),
                    _choice(id='sp-zscale', options=_SCALE_OPTIONS,
                                   value='linear', **_RADIO),
                ], style={**_CTRL_BOX, 'marginRight': '12px'}),
                html.Div([
                    html.Label('PV colormap', style=_CTRL_LABEL),
                    dcc.Dropdown(id='sp-colorscale', options=GRID_COLORMAP_OPTIONS,
                                 value=DEFAULT_GRID_COLORMAP,
                                 style={'fontSize': '13px'}),
                ], style={'flex': '1', 'minWidth': '120px'}),
            ], className='kosma-panel',
            style={'display': 'flex', 'alignItems': 'flex-end', 'flexWrap': 'wrap',
                   'padding': '10px 14px'}),
            html.Div([
                html.Div([
                    html.Label('PV position min (arcsec)', style=_CTRL_LABEL),
                    dcc.Input(id='sp-pos-min', type='number', value=None,
                              placeholder='auto', style={'width': '100%'}),
                ], style={'flex': '1', 'minWidth': '140px', 'marginRight': '12px'}),
                html.Div([
                    html.Label('PV position max (arcsec)', style=_CTRL_LABEL),
                    dcc.Input(id='sp-pos-max', type='number', value=None,
                              placeholder='auto', style={'width': '100%'}),
                ], style={'flex': '1', 'minWidth': '140px'}),
            ], style={'display': 'flex', 'alignItems': 'flex-end',
                      'padding': '0 18px 12px', 'marginBottom': '4px'}),
            html.Div([
                html.H4('Observational spectrum (FITS cube / CLASS MATRIX)',
                        style={'margin': '0 0 8px', 'fontSize': '14px', 'color': 'var(--text)'}),
                html.Div([
                    html.Div([
                        html.Label('FITS file path', style=_CTRL_LABEL),
                        _path_browse_row(
                            'obs-fits-path', 'btn-browse-obs-fits',
                            placeholder='Browse or paste /path/to/cube.fits',
                            browse_title='Open a file window and pick a FITS cube or CLASS MATRIX file',
                        ),
                    ], style={'flex': '3', 'minWidth': '280px', 'marginRight': '12px'}),
                    html.Div([
                        html.Label('HDU index', style=_CTRL_LABEL),
                        dcc.Input(id='obs-hdu', type='number', value=1, min=0, max=NUM_INPUT_MAX, step=1,
                                  style={'width': '100%'}),
                    ], style={'flex': '0.6', 'minWidth': '70px', 'marginRight': '12px'}),
                    html.Div([
                        html.Label('Spectrum selection', style=_CTRL_LABEL),
                        dcc.Dropdown(id='obs-row-mode', options=OBS_ROW_OPTIONS,
                                     value='peak', style={'fontSize': '13px'}),
                    ], style={'flex': '1.4', 'minWidth': '180px', 'marginRight': '12px'}),
                    html.Div([
                        html.Label('Row / pixel index', style=_CTRL_LABEL),
                        dcc.Input(id='obs-row-index', type='number', value=0, min=0, max=NUM_INPUT_MAX,
                                  step=1, style={'width': '100%'}),
                    ], style={'flex': '0.8', 'minWidth': '90px', 'marginRight': '12px'}),
                    html.Div([
                        html.Label('N Gaussians', style=_CTRL_LABEL),
                        dcc.Input(id='obs-n-gauss', type='number', value=1, min=1,
                                  max=6, step=1, style={'width': '100%'}),
                    ], style={'flex': '0.7', 'minWidth': '80px'}),
                ], style={'display': 'flex', 'alignItems': 'flex-end', 'flexWrap': 'wrap',
                          'marginBottom': '10px'}),
                html.Div([
                    html.Div([
                        html.Label('Line core low (km/s)', style=_CTRL_LABEL),
                        dcc.Input(id='obs-v-low', type='number', value=DEFAULT_OBS_V_LOW,
                                  step=0.5, style={'width': '100%'}),
                    ], style={'flex': '1', 'minWidth': '120px', 'marginRight': '12px'}),
                    html.Div([
                        html.Label('Line core high (km/s)', style=_CTRL_LABEL),
                        dcc.Input(id='obs-v-high', type='number', value=DEFAULT_OBS_V_HIGH,
                                  step=0.5, style={'width': '100%'}),
                    ], style={'flex': '1', 'minWidth': '120px', 'marginRight': '12px'}),
                    html.Div([
                        dcc.Checklist(id='obs-overlay', options=[
                            {'label': ' Overlay on model spectrum', 'value': 'on'},
                        ], value=['on'], style={'fontSize': '13px'}),
                    ], style={'flex': '1.4', 'minWidth': '200px', 'marginRight': '12px'}),
                    html.Div([
                        dcc.Checklist(id='obs-fit', options=[
                            {'label': ' Fit Gaussians (+ continuum)', 'value': 'on'},
                        ], value=['on'], style={'fontSize': '13px'}),
                    ], style={'flex': '1.4', 'minWidth': '200px'}),
                ], style={'display': 'flex', 'alignItems': 'center', 'flexWrap': 'wrap'}),
                _advanced_details('Gaussian initial guesses', _gaussian_guess_panel('obs', 1)),
            ], className='kosma-panel',
                      style={'padding': '10px 14px', 'marginBottom': '10px'}),
            dcc.Loading(id='loading-spectra', type='circle', children=[
                dcc.Graph(id='plot-sp-spectrum', figure=placeholder_fig(), config=_GRAPH_CFG,
                          style={'marginBottom': '8px'}),
                html.Div(id='sp-fit-summary', style={'padding': '0 18px 12px'}),
                dcc.Graph(id='plot-sp-pv', figure=placeholder_fig(), config=_GRAPH_CFG),
            ]),
                ]),
                dcc.Tab(label='Cube viewer', value='sp-cube',
                        style=_NESTED_TAB_STYLE, selected_style=_NESTED_TAB_SEL,
                        children=[
            html.P('Interactive view of an observational spectral cube. CLASS/GILDAS '
                   'MATRIX tables are gridded as-is (missing cells stay blank). '
                   'CASA image cubes (``*.image.fits``, ``*.pbcor.fits``, 3-D or 4-D '
                   'with a Stokes axis) load from the image HDU; extra BEAMS tables '
                   'are ignored. Use the channel slider to step through spectral '
                   'planes (Map → Channel), or collapse a moment / peak map. A '
                   'downsampled 3-D position–position–velocity volume sits below, '
                   'with intensity on the colorbar. Spectrum can be a clicked pixel, '
                   'a box/lasso region average, or the mean of every filled cell. '
                   'LINE in the FITS header is ignored — the species label comes from '
                   'the filename and RESTFREQ / RESTFRQ.',
                   style=_PAGE_INTRO),
            dcc.Store(id='cv-selection', data=None),
            dcc.Store(id='cv-g-shown', data=None),  # numbers the last fit wrote into the boxes
            html.Div([
                html.Div([
                    html.Label('FITS file or directory', style=_CTRL_LABEL),
                        _path_browse_row(
                        'cv-path', 'btn-browse-cv-path',
                        placeholder='Browse or paste /path/to/cube.fits or folder',
                        browse_title='Open a file window and pick any FITS cube '
                                     'in the folder you want to load',
                    ),
                ], style={'flex': '2.4', 'minWidth': '260px', 'marginRight': '12px'}),
                html.Div([
                    html.Label('Cube', style=_CTRL_LABEL),
                    dcc.Dropdown(id='cv-file', options=[], value=None,
                                 placeholder='Browse or paste a path above\u2026',
                                 style={'fontSize': '13px'}),
                ], style={'flex': '2.2', 'minWidth': '240px', 'marginRight': '12px'}),
                html.Div([
                    html.Label('HDU', style=_CTRL_LABEL),
                    dcc.Input(id='cv-hdu', type='number', value=1, min=0, max=NUM_INPUT_MAX, step=1,
                              style={'width': '100%'}),
                ], style={'flex': '0.5', 'minWidth': '64px', 'marginRight': '12px'}),
                html.Div([
                    html.Label('Map', style=_CTRL_LABEL),
                    _choice(id='cv-map-metric', options=CUBE_MAP_METRIC_OPTIONS,
                                   value=DEFAULT_CUBE_MAP_METRIC, **_RADIO),
                ], style={'flex': '1.4', 'minWidth': '200px', 'marginRight': '12px'}),
                html.Div([
                    html.Label('Spectrum', style=_CTRL_LABEL),
                    _choice(id='cv-spec-mode', options=CUBE_SPEC_MODE_OPTIONS,
                                   value=DEFAULT_CUBE_SPEC_MODE, **_RADIO),
                ], style={'flex': '1.3', 'minWidth': '180px'}),
            ], className='kosma-panel',
               style={'display': 'flex', 'alignItems': 'flex-end', 'flexWrap': 'wrap',
                      'padding': '10px 14px', 'marginBottom': '10px'}),
            html.Div([
                html.Div([
                    html.Label('Spectral channel', style=_CTRL_LABEL),
                    html.Div(id='cv-channel-label',
                             children='Load a cube to browse channels',
                             style={'fontSize': '13px', 'fontWeight': '600',
                                    'marginBottom': '4px'}),
                    html.Div([
                        html.Button('◀', id='cv-chan-prev', n_clicks=0,
                                    className='btn btn-ghost btn-sm',
                                    title='Previous channel',
                                    style={'minWidth': '40px', 'marginRight': '10px'}),
                        html.Div(
                            dcc.Slider(
                                id='cv-channel', min=0, max=0, step=1, value=0,
                                marks={0: '0'}, disabled=True,
                                updatemode='drag',
                                tooltip={'placement': 'bottom',
                                         'always_visible': False},
                            ),
                            style={'flex': '1', 'minWidth': '200px',
                                   'paddingTop': '6px'},
                        ),
                        html.Button('▶', id='cv-chan-next', n_clicks=0,
                                    className='btn btn-ghost btn-sm',
                                    title='Next channel',
                                    style={'minWidth': '40px', 'marginLeft': '10px'}),
                    ], style={'display': 'flex', 'alignItems': 'center',
                              'width': '100%'}),
                ], style={'flex': '1', 'minWidth': '280px'}),
            ], className='kosma-panel',
               style={'display': 'flex', 'alignItems': 'flex-end',
                      'padding': '10px 14px', 'marginBottom': '10px'}),
            html.Div([
                html.Div([
                    html.Label('Line core low (km/s)', style=_CTRL_LABEL),
                    dcc.Input(id='cv-v-low', type='number', value=DEFAULT_OBS_V_LOW,
                              step=0.5, style={'width': '100%'}),
                ], style={'flex': '1', 'minWidth': '120px', 'marginRight': '12px'}),
                html.Div([
                    html.Label('Line core high (km/s)', style=_CTRL_LABEL),
                    dcc.Input(id='cv-v-high', type='number', value=DEFAULT_OBS_V_HIGH,
                              step=0.5, style={'width': '100%'}),
                ], style={'flex': '1', 'minWidth': '120px', 'marginRight': '12px'}),
                html.Div([
                    html.Label('Map Z scale', style=_CTRL_LABEL),
                    _choice(id='cv-zscale', options=_SCALE_OPTIONS,
                                   value='linear', **_SEG),
                ], style={**_CTRL_BOX, 'marginRight': '12px'}),
                html.Div([
                    html.Label('Colormap', style=_CTRL_LABEL),
                    dcc.Dropdown(id='cv-colorscale', options=GRID_COLORMAP_OPTIONS,
                                 value=DEFAULT_GRID_COLORMAP,
                                 style={'fontSize': '13px'}),
                ], style={'flex': '1', 'minWidth': '120px', 'marginRight': '12px'}),
                html.Div([
                    html.Label('N Gaussians', style=_CTRL_LABEL),
                    dcc.Input(id='cv-n-gauss', type='number', value=1, min=1,
                              max=6, step=1, style={'width': '100%'}),
                ], style={'flex': '0.7', 'minWidth': '80px', 'marginRight': '12px'}),
                html.Div([
                    dcc.Checklist(id='cv-fit', options=[
                        {'label': ' Fit Gaussians (+ continuum)', 'value': 'on'},
                    ], value=['on'], style={'fontSize': '13px', 'marginTop': '22px'}),
                ], style={'flex': '1.4', 'minWidth': '200px'}),
            ], className='kosma-panel',
               style={'display': 'flex', 'alignItems': 'flex-end', 'flexWrap': 'wrap',
                      'padding': '10px 14px', 'marginBottom': '10px'}),
            html.Div(_gaussian_guess_panel('cv', 1, autofill=True), className='kosma-panel',
                     style={'padding': '10px 14px', 'marginBottom': '10px'}),
            _advanced_details('Line identification', html.Div([
                html.Div([
                    html.Label('Spectrum X axis', style=_CTRL_LABEL),
                    _choice(id='cv-xaxis', options=CUBE_XAXIS_OPTIONS,
                                   value='velocity', **_RADIO),
                ], style={'flex': '1.2', 'minWidth': '180px', 'marginRight': '12px'}),
                html.Div([
                    html.Label('Line catalog', style=_CTRL_LABEL),
                    dcc.Dropdown(id='cv-linecat', options=CUBE_LINECAT_OPTIONS,
                                 value=DEFAULT_CUBE_LINECAT,
                                 style={'fontSize': '13px'}),
                ], style={'flex': '1.4', 'minWidth': '200px', 'marginRight': '12px'}),
                html.Div([
                    html.Label('Source VLSR (km/s)', style=_CTRL_LABEL),
                    dcc.Input(id='cv-v-source', type='number', value=0.0,
                              step=0.5, style={'width': '100%'}),
                ], style={'flex': '0.9', 'minWidth': '110px', 'marginRight': '12px'}),
                html.Div([
                    html.Label('E_u max (K)', style=_CTRL_LABEL),
                    dcc.Input(id='cv-eu-max', type='number', value=150.0,
                              min=0, max=NUM_INPUT_MAX, step=10, style={'width': '100%'}),
                ], style={'flex': '0.8', 'minWidth': '90px', 'marginRight': '12px'}),
                html.Div([
                    dcc.Checklist(id='cv-mark-lines', options=[
                        {'label': ' Mark lines on spectrum', 'value': 'on'},
                    ], value=['on'], style={'fontSize': '13px', 'marginTop': '22px'}),
                ], style={'flex': '1.2', 'minWidth': '180px'}),
            ], className='kosma-panel',
               style={'display': 'flex', 'alignItems': 'flex-end', 'flexWrap': 'wrap',
                      'padding': '10px 14px', 'marginBottom': '10px'})),
            html.Div([
                html.Div([
                    html.Strong('Regions', style={'fontSize': '13px'}),
                    html.Div('Draw a box, circle/ellipse or polygon with the map tool bar '
                             '(drag/resize to edit, erase tool to delete); the spectrum is '
                             'the mean over every pixel inside the regions. Or place a '
                             'circle by numbers (empty centre = map centre, empty radius = '
                             'half beam):',
                             style={'fontSize': '12px', 'opacity': 0.8, 'marginTop': '2px'}),
                ], style={'flex': '3', 'minWidth': '260px', 'marginRight': '12px'}),
                html.Div([
                    html.Label('ΔRA (″)', style=_CTRL_LABEL),
                    dcc.Input(id='cv-circ-ra', type='number', step=1, placeholder='centre',
                              style={'width': '100%'}),
                ], style={'flex': '0.7', 'minWidth': '80px', 'marginRight': '10px'}),
                html.Div([
                    html.Label('ΔDec (″)', style=_CTRL_LABEL),
                    dcc.Input(id='cv-circ-dec', type='number', step=1, placeholder='centre',
                              style={'width': '100%'}),
                ], style={'flex': '0.7', 'minWidth': '80px', 'marginRight': '10px'}),
                html.Div([
                    html.Label('Radius', style=_CTRL_LABEL),
                    dcc.Input(id='cv-circ-r', type='number', min=0, max=NUM_INPUT_MAX, placeholder='beam/2',
                              style={'width': '100%'}),
                ], style={'flex': '0.7', 'minWidth': '80px', 'marginRight': '10px'}),
                html.Div([
                    html.Label('Unit', style=_CTRL_LABEL),
                    _choice(id='cv-circ-unit', options=[
                        {'label': ' arcsec', 'value': 'arcsec'},
                        {'label': ' pc', 'value': 'pc'}], value='arcsec', style={'minWidth': '120px'}, **_RADIO),
                ], style={'marginRight': '10px'}),
                html.Div([
                    html.Label('Distance (pc)', style=_CTRL_LABEL),
                    dcc.Input(id='cv-circ-dist', type='number', min=0, max=NUM_INPUT_MAX,
                              placeholder='for pc', style={'width': '100%'}),
                ], style={'flex': '0.9', 'minWidth': '90px', 'marginRight': '10px'}),
                html.Button('Add circle', id='cv-add-circle', n_clicks=0,
                            className='btn btn-ghost btn-sm', style={'marginRight': '8px'}),
                html.Button('Clear regions', id='cv-clear-regions', n_clicks=0,
                            className='btn btn-danger-ghost btn-sm'),
            ], className='kosma-panel',
               style={'display': 'flex', 'alignItems': 'flex-end', 'flexWrap': 'wrap',
                      'padding': '10px 14px', 'marginBottom': '10px'}),
            dcc.Loading(id='loading-cube-viewer', type='circle', children=[
                html.Div([
                    dcc.Graph(id='plot-cv-map', figure=placeholder_fig(
                                  'Paste a CLASS MATRIX or cube FITS path'),
                              config=_CUBE_MAP_CFG,
                              style={'flex': '1', 'minWidth': '0',
                                     'height': f'{_CV_COL_HEIGHT}px'}),
                    html.Div([
                        dcc.Graph(id='plot-cv-spectrum',
                                  figure=placeholder_fig(
                                      'Click a map pixel or select a region'),
                                  config=_GRAPH_CFG,
                                  style={'height': f'{_CV_SPEC_HEIGHT}px',
                                         'flex': 'none'}),
                        html.Div(id='cv-stats', className='kosma-panel',
                                 style={'padding': '12px 16px',
                                        'marginTop': '8px',
                                        'flex': '1',
                                        'minHeight': '0',
                                        'overflowY': 'auto'}),
                    ], style={'flex': '1', 'minWidth': '0',
                              'height': f'{_CV_COL_HEIGHT}px',
                              'display': 'flex',
                              'flexDirection': 'column'}),
                ], style={'display': 'flex', 'gap': '12px',
                          'alignItems': 'stretch', 'flexWrap': 'wrap'}),
                html.Div([
                    html.Div([
                        html.Label('PPV overlay folder', style=_CTRL_LABEL),
                        _path_browse_row(
                            'cv-ppv-ovl-path', 'btn-browse-cv-ppv-ovl-path',
                            placeholder='Empty = same folder as the main cube',
                            browse_title='Pick any FITS cube in the folder to overlay from',
                        ),
                    ], style={'flex': '2', 'minWidth': '260px', 'marginRight': '12px'}),
                    html.Div([
                        html.Label('Overlay cubes (one colour each)', style=_CTRL_LABEL),
                        dcc.Dropdown(id='cv-ppv-overlays', options=[], value=[],
                                     multi=True,
                                     placeholder='Pick cubes to overplot…',
                                     style={'fontSize': '13px'}),
                    ], style={'flex': '3', 'minWidth': '280px'}),
                ], className='kosma-panel',
                   style={'display': 'flex', 'alignItems': 'flex-end', 'flexWrap': 'wrap',
                          'padding': '10px 14px', 'marginTop': '12px'}),
                dcc.Graph(id='plot-cv-ppv',
                          figure=placeholder_fig(
                              '3-D position–position–velocity volume'),
                          config=_GRAPH_CFG,
                          style={'height': f'{_CV_PPV_HEIGHT}px',
                                 'marginTop': '12px'}),
                html.Div([
                    html.Div([
                        html.Label('Channel maps from (km/s)', style=_CTRL_LABEL),
                        dcc.Input(id='cv-chmap-vstart', type='number', value=None,
                                  step=0.5, debounce=True, placeholder='e.g. 20',
                                  style={'width': '100%'}),
                    ], style={'flex': '1', 'minWidth': '140px', 'marginRight': '12px'}),
                    html.Div([
                        html.Label('to (km/s)', style=_CTRL_LABEL),
                        dcc.Input(id='cv-chmap-vend', type='number', value=None,
                                  step=0.5, debounce=True, placeholder='e.g. 25',
                                  style={'width': '100%'}),
                    ], style={'flex': '1', 'minWidth': '120px', 'marginRight': '12px'}),
                    html.Div([
                        html.Label('Bin width (km/s)', style=_CTRL_LABEL),
                        dcc.Input(id='cv-chmap-bin', type='number', value=1.0,
                                  min=0, max=NUM_INPUT_MAX, step=0.1, debounce=True,
                                  placeholder='native channels',
                                  style={'width': '100%'}),
                    ], style={'flex': '1', 'minWidth': '120px', 'marginRight': '12px'}),
                    html.P('Each panel is ∫T dv over its velocity bin; all panels share '
                           'one colour scale. Leave the bin empty (or below the channel '
                           'width) for one panel per native channel.',
                           style={'flex': '3', 'minWidth': '240px', 'margin': '0',
                                  'fontSize': '12px', 'opacity': '0.75'}),
                ], className='kosma-panel',
                   style={'display': 'flex', 'alignItems': 'flex-end', 'flexWrap': 'wrap',
                          'padding': '10px 14px', 'marginTop': '12px'}),
                dcc.Graph(id='plot-cv-chmaps',
                          figure=placeholder_fig(
                              'Velocity channel maps: enter a velocity range above'),
                          config=_GRAPH_CFG,
                          style={'marginTop': '12px'}),
                html.Div([
                    *[html.Div([
                        html.Label(lbl, style=_CTRL_LABEL),
                        dcc.Input(id=cid, type='number', value=None, step=0.1,
                                  debounce=True, placeholder='auto',
                                  style={'width': '100%'}),
                    ], style={'flex': '1', 'minWidth': '110px', 'marginRight': '12px'})
                      for lbl, cid in (('PV cut start ΔRA (′)', 'cv-pv-ra0'),
                                       ('start ΔDec (′)', 'cv-pv-dec0'),
                                       ('end ΔRA (′)', 'cv-pv-ra1'),
                                       ('end ΔDec (′)', 'cv-pv-dec1'))],
                    html.Div([
                        html.Label('Cut width (′)', style=_CTRL_LABEL),
                        dcc.Input(id='cv-pv-width', type='number', value=0,
                                  min=0, max=NUM_INPUT_MAX, step=0.1, debounce=True,
                                  style={'width': '100%'}),
                    ], style={'flex': '1', 'minWidth': '100px', 'marginRight': '12px'}),
                    html.P('Straight cut between two map offsets (arcmin, as on the map '
                           'axes); offset 0 is the red dot. Drag the white line or its ends on '
                           'the map, or draw a new one with the line tool. A width > 0 '
                           'averages spectra '
                           'across the cut. Leave empty for a horizontal cut through the '
                           'map centre. The velocity axis follows the line-core window.',
                           style={'flex': '3', 'minWidth': '240px', 'margin': '0',
                                  'fontSize': '12px', 'opacity': '0.75'}),
                ], className='kosma-panel',
                   style={'display': 'flex', 'alignItems': 'flex-end', 'flexWrap': 'wrap',
                          'padding': '10px 14px', 'marginTop': '12px'}),
                dcc.Graph(id='plot-cv-pvcut',
                          figure=placeholder_fig('PV cut: load a cube'),
                          config={**_GRAPH_CFG, 'modeBarButtonsToAdd': ['drawline']},
                          style={'marginTop': '12px'}),
                html.Div(id='cv-line-table', className='kosma-panel',
                         style={'padding': '14px 18px', 'marginTop': '12px',
                                'maxHeight': '420px', 'overflowY': 'auto'}),
            ]),
                ]),
            ]),
        ]),
    ])
