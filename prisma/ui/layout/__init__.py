"""Page layout: header, stores and the main tabs (one module per tab)."""
from dash import dcc, html

from prisma.shell import update_check as uc
from prisma.constants import (
    APP_MAX_WIDTH, AV_FLOOR, DEFAULT_GRID_COLORMAP, DEFAULT_PLOT_THEME, GRID_COLORMAP_OPTIONS,
    N_PARAMS, NUM_INPUT_MAX, PLOT_THEMES, UI_FONT
)
from prisma.ui.options import PLOT_THEME_OPTIONS
from prisma.ui.styles import _CTRL_BOX, _CTRL_LABEL, _SCALE_OPTIONS, _SEG, _XVAR_OPTIONS
from prisma.ui.components import _choice, _slider_block
from prisma.ui.layout.load import tab_load
from prisma.ui.layout.model_setup import tab_model_setup
from prisma.ui.layout.profiles import tab_profiles
from prisma.ui.layout.thermal import tab_thermal
from prisma.ui.layout.chemistry import tab_chemistry
from prisma.ui.layout.grids import tab_grids
from prisma.ui.layout.intensities import tab_intensities
from prisma.ui.layout.interp_error import tab_interp_error
from prisma.ui.layout.probe_ranking import tab_probe_ranking
from prisma.ui.layout.cr_attenuation import tab_cr_attenuation
from prisma.ui.layout.atten_impact import tab_atten_impact
from prisma.ui.layout.spectra import tab_spectra
from prisma.ui.layout.map_fit import tab_map_fit
from prisma.ui.layout.bug_report import tab_bug_report


def build_layout(default_dir='', recursive=False):
    """The whole PRISMA page; ``default_dir``/``recursive`` prefill the Load tab."""
    return html.Div(
        id='app-root',
        className=f'theme-{DEFAULT_PLOT_THEME}',
        style={'fontFamily': UI_FONT, 'maxWidth': APP_MAX_WIDTH,
               'margin': '0 auto', 'padding': '12px 24px 28px',
               'backgroundColor': PLOT_THEMES[DEFAULT_PLOT_THEME]['page_bg'],
               'color': PLOT_THEMES[DEFAULT_PLOT_THEME]['font'], 'minHeight': '100vh'},
        children=[

        # Header + compact theme toggle
        html.Div(id='app-header', className='app-header', children=[
            html.Img(src='/assets/prisma_logo.png', id='app-logo', className='app-logo',
                     alt='PRISMA'),
            html.Div(id='app-brand', className='app-brand', children=[
                html.H1([
                    html.Span('PRISMA', className='app-brand-name'),
                ], id='app-title', className='app-brand-title'),
                html.P(
                    'PDR Results Interactive Simulation Mapping & Analysis.',
                    id='app-subtitle',
                    className='app-brand-lead',
                ),
                html.Details(className='app-about', children=[
                    html.Summary('About'),
                    html.P(
                        'Browse photodissociation-region (PDR) model grids: depth profiles, '
                        'heating & cooling, chemistry, and line intensities across '
                        'density, FUV, cosmic-ray rate, and related parameters. Load an HDF5 '
                        'model directory and/or a line-intensity folder, then use the tabs '
                        'to explore profiles, 2-D grid slices, spectra, and map fits.',
                        id='app-blurb',
                    ),
                    html.P(f'Version {uc.__version__}', id='app-version'),
                ]),
            ]),
            html.Div(id='theme-toggle-wrap', className='theme-toggle', children=[
                html.Div(id='update-badge'),
                dcc.RadioItems(
                    id='plot-theme',
                    options=PLOT_THEME_OPTIONS,
                    value=DEFAULT_PLOT_THEME,
                    persistence=True, persistence_type='local',
                    className='theme-seg',
                    inputClassName='theme-seg-input',
                    labelClassName='theme-seg-btn',
                    labelStyle={'display': 'inline-flex', 'margin': '0'},
                ),
            ]),
        ]),

        dcc.Store(id='grid-loaded', data=False),

        # Shared profile controls (hidden until a grid is loaded; not shown on Load tab)
        html.Div(id='controls-wrap', style={'display': 'none'}, children=[
            html.Div([_slider_block(d) for d in range(N_PARAMS)],
                     id='controls-sliders-wrap',
                     className='kosma-panel',
                     style={'display': 'flex', 'flexWrap': 'wrap', 'alignItems': 'flex-start',
                            'padding': '12px 16px', 'marginTop': '4px'}),

            html.Div([
                html.Div([
                    html.Label('Grid colormap', style=_CTRL_LABEL),
                    dcc.Dropdown(id='grid-colorscale', options=GRID_COLORMAP_OPTIONS,
                                 value=DEFAULT_GRID_COLORMAP, clearable=False,
                                 className='kosma-dropdown', style={'fontSize': '13px'}),
                ], style={'flex': '1.2', 'minWidth': '140px', 'marginRight': '12px'}),
                html.Div([
                    html.Label('X-axis', style=_CTRL_LABEL),
                    _choice(id='xvar-choice', options=_XVAR_OPTIONS, value='Av', **_SEG),
                ], style=_CTRL_BOX),
                html.Div([
                    html.Label('X scale', style=_CTRL_LABEL),
                    _choice(id='xscale', options=_SCALE_OPTIONS, value='log', **_SEG),
                ], style=_CTRL_BOX),
                html.Div([
                    html.Label('Y scale', style=_CTRL_LABEL),
                    _choice(id='yscale', options=_SCALE_OPTIONS, value='log', **_SEG),
                ], style=_CTRL_BOX),
                html.Div([
                    html.Label('X-axis min', style=_CTRL_LABEL),
                    dcc.Input(id='x-min', type='number', value=None, min=0, max=NUM_INPUT_MAX, debounce=True,
                              placeholder=f'full HDF5 (e.g. {AV_FLOOR:g})',
                              style={'width': '100%', 'fontSize': '13px'}),
                ], style={**_CTRL_BOX, 'marginRight': '0'}),
            ], id='controls-axis-wrap',
               className='kosma-panel',
               style={'display': 'flex', 'flexWrap': 'wrap', 'alignItems': 'flex-start',
                      'padding': '12px 16px', 'marginTop': '8px'}),

            html.Div(id='model-info', className='kosma-panel', style={
                'display': 'flex', 'flexWrap': 'wrap', 'gap': '8px', 'alignItems': 'center',
                'padding': '8px 16px',
                'marginTop': '8px', 'marginBottom': '4px', 'fontSize': '13px'}),
        ]),

        dcc.Tabs(
            id='main-tabs',
            value='load',
            className='prisma-tabs',
            style={'marginTop': '0'},
            colors={'border': PLOT_THEMES[DEFAULT_PLOT_THEME]['tab_border'],
                    'primary': PLOT_THEMES[DEFAULT_PLOT_THEME]['accent'],
                    'background': PLOT_THEMES[DEFAULT_PLOT_THEME]['tab_bg']},
            children=[

            # --- Page 1: grid loaders -------------------------------------------
            tab_load(default_dir, recursive),

            # --- Page 2: model setup (JSON configs) -----------------------------
            tab_model_setup(),

            # --- Page 3: abundance profiles -------------------------------------
            tab_profiles(),

            # --- Page 3: heating & cooling --------------------------------------
            tab_thermal(),

            # --- Page 5: chemistry ----------------------------------------------
            tab_chemistry(),

            # --- Page 4: 2-D grid slices --------------------------------------
            tab_grids(),

            # --- Page 6: SIMLINE intensities ------------------------------------
            tab_intensities(),

            # --- Page 8: interpolation error check --------------------------------
            tab_interp_error(),

            # --- Probe ranking ---------------------------------------------------
            tab_probe_ranking(),

            # --- Page 9: CR attenuation profiles ----------------------------------
            tab_cr_attenuation(),

            # --- Attenuation impact (KoSens attenuation workflow) ---------------
            tab_atten_impact(),

            # --- Page 7: spectra (SimLine PV + CARTA-like cube viewer) ------------
            tab_spectra(),

            # --- Page 10: observational map fit ---------------------------------
            tab_map_fit(),

            # --- Page 11: bug report -> prefilled GitHub issue ------------------
            tab_bug_report(),
        ]),

        # Footer with export options
        html.Div([
            html.Hr(style={'margin': '16px 0 12px', 'borderColor': 'var(--border)'}),
            html.Div([
                html.Div([
                    html.Span('\u2B07 Export format for camera icon:', 
                              style={'fontWeight': '600', 'fontSize': '12px',
                                     'marginRight': '10px', 'color': 'var(--text)'}),
                    _choice(
                        id='export-format-selector',
                        options=[
                            {'label': ' PNG (raster)', 'value': 'png'},
                            {'label': ' SVG (vector)', 'value': 'svg'},
                        ],
                        value='png',
                        inline=True,
                        style={'fontSize': '12px'},
                        labelStyle={'marginRight': '16px', 'cursor': 'pointer'},
                        inputStyle={'marginRight': '4px'},
                    ),
                ], style={'display': 'flex', 'alignItems': 'center', 'justifyContent': 'center',
                          'flexWrap': 'wrap', 'gap': '4px'}),
                html.P([
                    'Select format above, then click the ',
                    html.Span('\U0001F4F7', style={'fontSize': '14px'}),
                    ' camera icon on any plot. ',
                    html.Span('SVG', style={'fontWeight': '600'}),
                    ' is vector format \u2014 ideal for papers & easily converted to PDF.',
                ], style={'color': 'var(--text-muted)', 'fontSize': '12px', 'textAlign': 'center', 'margin': '8px 0 6px'}),
            ], className='kosma-panel', style={'padding': '10px 14px', 'marginBottom': '10px'}),
            html.P('PRISMA  \u2014  PDR Results Interactive Simulation Mapping & Analysis',
                   style={'color': 'var(--text-muted)', 'fontSize': '11px', 'textAlign': 'center', 'margin': '0 0 6px'}),
        ]),
    ])
