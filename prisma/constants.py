"""Shared constants: HDF5 paths, grid parameter definitions, defaults and
option lists used by both the science core and the Dash UI.
"""

# Enlarge every dropdown's open menu so more species/options are visible at once
# (Dash defaults maxHeight to 200px, which only shows a few rows). Applies to all
# dcc.Dropdown instances across every tab unless a call passes its own maxHeight.
_DROPDOWN_MENU_MAX_HEIGHT = 360


OBS_ROW_OPTIONS = [
    {'label': ' Mean (all spectra / pixels)', 'value': 'mean'},
    {'label': ' Peak region (bright half)', 'value': 'peak'},
    {'label': ' Single row / pixel index', 'value': 'row'},
]
DEFAULT_OBS_V_LOW = -20.0
DEFAULT_OBS_V_HIGH = 20.0
DEFAULT_CUBE_MAP_METRIC = 'moment0'
CUBE_MAP_METRIC_OPTIONS = [
    {'label': ' Moment-0  ∫T dv  (K km/s)', 'value': 'moment0'},
    {'label': ' Peak T  (K)', 'value': 'peak'},
    {'label': ' Channel  (one spectral plane)', 'value': 'channel'},
]
CUBE_SPEC_MODE_OPTIONS = [
    {'label': ' Pixel / region', 'value': 'pixel'},
    {'label': ' Mean (whole map)', 'value': 'mean'},
]
DEFAULT_CUBE_SPEC_MODE = 'pixel'
CUBE_XAXIS_OPTIONS = [
    {'label': ' Velocity  (km/s)', 'value': 'velocity'},
    {'label': ' Frequency  (GHz)', 'value': 'frequency'},
]
CUBE_LINECAT_OPTIONS = [
    {'label': ' Local 3 mm catalog', 'value': 'local'},
    {'label': ' CDMS (online)', 'value': 'cdms'},
    {'label': ' JPL (online)', 'value': 'jpl'},
    {'label': ' CDMS + JPL (online)', 'value': 'cdms+jpl'},
]
DEFAULT_CUBE_LINECAT = 'local'
_CV_SPEC_HEIGHT = 360
_CV_COL_HEIGHT = 688  # spectrum + gap + measurements; map column matches this
_CV_PPV_HEIGHT = 540
DEFAULT_DIR = ''


MIN_AB = 1e-30                      # floor for log abundance plots
MIN_RATE = 1e-40                    # floor for log heating/cooling rate plots
AV_FLOOR = 1e-5                     # default x-axis minimum when A_V is plotted (mag)
METADATA_PATH   = 'Metadata/Metadata'
SPECIES_PATH    = 'Additional output/species involved'
RELDENS_PATH    = 'Local quantities/Densities/Relative densities'
DENS_PATH       = 'Local quantities/Densities/Densities'
HEATING_PATH    = 'Local quantities/Auxiliary/Thermal balance/Heating rates'
COOLING_PATH    = 'Local quantities/Auxiliary/Thermal balance/Cooling rates'

# Chemistry (reaction-rate) grid: a separate set of HDF5 files, one per model,
# named like ``chem_Model<tag>_DD_MM_FF_ZZ_CC_AA.hdf5``.  Per species they hold
# formation/destruction rate matrices (n_depth x n_reactions).
CHEM_GROUP   = 'Local quantities/Chemistry'        # parent group of per-species groups
CHEM_POS     = 'Local quantities/Positions'        # av axis for chem data (col 0)
CHEM_DEFAULT_SPECIES = 'CO'
CHEM_DEFAULT_NREAC = 3                              # top-N reactions per depth point
REACT_RANKING_OPTIONS = [
    {'label': ' Fractional contribution (% of total rate)', 'value': 'fractional_contribution'},
    {'label': ' Rate per X particle (s⁻¹)', 'value': 'mass_weighted_rate'},
]
DEFAULT_REACT_RANKING = 'fractional_contribution'

SIMLINE_DEFAULT_SPECIES = 'CO'
SIMLINE_DEFAULT_IDEF = 'jtemp'                      # jtemp, jerg, or tau
# KoSens-style observational detection limit on jtemp intensity maps (K km/s).
INT_OBS_BOUNDARY_JTEMP = 0.1
INT_OBS_BOUNDARY_COLOR = 'red'
INT_OBS_BOUNDARY_WIDTH = 2.5
INT_EXTRA_CONTOUR_WIDTH = 1.5
# Discrete palette for multi-level / spaghetti contours (Plotly tab20-like).
INT_CONTOUR_COLORS = [
    '#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd',
    '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf',
    '#aec7e8', '#ffbb78', '#98df8a', '#ff9896', '#c5b0d5',
    '#c49c94', '#f7b6d2', '#c7c7c7', '#dbdb8d', '#9edae5',
]
INT_SPAGHETTI_DEFAULT_ERROR_FRAC = 0.20
INT_SPAGHETTI_LINE_WIDTH = 2.5
INT_SPAGHETTI_BAND_OPACITY = 0.35
SIMLINE_IDEF_OPTIONS = [
    {'label': ' I [K km/s]  (jtemp)', 'value': 'jtemp'},
    {'label': ' I [erg s\u207B\u00B9 cm\u207B\u00B2 sr\u207B\u00B9]  (jerg)', 'value': 'jerg'},
    {'label': ' \u03c4  optical depth  (tau)', 'value': 'tau'},
]
SIMLINE_MAPFIT_IDEF_OPTIONS = [
    o for o in SIMLINE_IDEF_OPTIONS if o['value'] in ('jtemp', 'jerg')
]
SIMLINE_PV_QUANTITY_OPTIONS = [
    {'label': ' T<sub>mb</sub> [K]  (brightness temperature)', 'value': 'intensity'},
    {'label': ' \u03c4  optical depth  (tau)', 'value': 'tau'},
]
SIMLINE_DEFAULT_PV_QUANTITY = 'intensity'

# RGB phase-diagram defaults (KoSens ``plot_species_phase_diagram``).
RGB_DEFAULT_GRID_SPECIES = ('C+', 'C', 'CO')
RGB_CHANNEL_COLORS = (
    {'label': 'Channel 1 (blue)', 'color': '#00008B'},
    {'label': 'Channel 2 (green)', 'color': '#008000'},
    {'label': 'Channel 3 (red)', 'color': '#D62728'},
)
# Extra abundance channels join the fractional total (KoSens adds JCO in grey).
RGB_EXTRA_DEFAULT_SPECIES = ('JCO',)
RGB_EXTRA_COLORS = ((0.502, 0.502, 0.502), (1.0, 0.75, 0.0), (0.0, 0.75, 0.75),
                    (0.8, 0.2, 0.8), (0.55, 0.35, 0.15))
RGB_GRID_TRANSITION_OPTIONS = [
    {'label': ' H \u2194 H\u2082 (dashed)', 'value': 'hh2'},
    {'label': ' C \u2194 CO (solid)', 'value': 'cco'},
    {'label': ' CO \u2194 JCO (dash-dotted)', 'value': 'cojco'},
]
RGB_INT_TRANSITION_OPTIONS = [
    {'label': ' H \u2194 H\u2082 from HDF5 abundances (dashed)', 'value': 'hh2'},
    {'label': ' C \u2194 CO from line intensities (solid)', 'value': 'cco'},
]

# Attenuation x-shift matching (KoSens grid_attenuation_compare / plot_triple_grid_ratio)
X_SHIFT_MATCH_RTOL = 0.02
X_SHIFT_SCAN_DIRECTION = 'rightward_then_leftward'
X_SHIFT_DIRECTION_OPTIONS = [
    {'label': ' Rightward then leftward', 'value': 'rightward_then_leftward'},
    {'label': ' Rightward only', 'value': 'rightward'},
    {'label': ' Leftward only', 'value': 'leftward'},
]

# KoSens-style 2-D grid resampling (3d_grids.ipynb / grid_functions resample path)
DEFAULT_INTERP_NY = 60
DEFAULT_INTERP_NX = 60
DEFAULT_INTERP_METHOD = 'linear'
DEFAULT_INTERP_CLIP = False
DEFAULT_CONTOUR_PANEL_W = 520
# Square axes box (px) for every side-by-side Grid / Intensities / RGB panel.
# Domains leave a right strip for the colorbar; figure size is derived so the
# plotted box is exactly COMPACT_PLOT_BOX × COMPACT_PLOT_BOX pixels.
COMPACT_PLOT_BOX = 400
_COMPACT_FIG_MARGIN = dict(l=64, r=56, t=52, b=58)
_COMPACT_XDOMAIN = [0.0, 0.84]   # ~16% reserved for colorbar
_COMPACT_YDOMAIN = [0.0, 1.0]    # full paper height → square with x-domain span
_COMPACT_XSPAN = _COMPACT_XDOMAIN[1] - _COMPACT_XDOMAIN[0]
_COMPACT_YSPAN = _COMPACT_YDOMAIN[1] - _COMPACT_YDOMAIN[0]
_COMPACT_CBAR_X = _COMPACT_XDOMAIN[1] + 0.015  # chi²-style: just right of the plot
COMPACT_FIG_WIDTH = int(round(
    _COMPACT_FIG_MARGIN['l'] + COMPACT_PLOT_BOX / _COMPACT_XSPAN
    + _COMPACT_FIG_MARGIN['r']
))
COMPACT_FIG_HEIGHT = int(round(
    _COMPACT_FIG_MARGIN['t'] + COMPACT_PLOT_BOX / _COMPACT_YSPAN
    + _COMPACT_FIG_MARGIN['b']
))
# Page shell: wide enough for three compact panels side by side.
APP_MAX_WIDTH = 'min(1920px, 98vw)'
# Plot text sizes live in plot_style.py (PLOT_AXIS_FONT_SIZE, PLOT_TICK_FONT_SIZE, …).
# Legacy alias used by a few non-compact figure paths.
COMPACT_CONTOUR_PANEL_W = COMPACT_PLOT_BOX
INTERP_METHOD_OPTIONS = [
    {'label': ' Linear', 'value': 'linear'},
    {'label': ' Cubic', 'value': 'cubic'},
    {'label': ' Nearest', 'value': 'nearest'},
    {'label': ' Spline', 'value': 'spline'},
]
GRID_COLORMAP_OPTIONS = [
    {'label': ' Viridis', 'value': 'Viridis'},
    {'label': ' Magma', 'value': 'Magma'},
    {'label': ' Plasma', 'value': 'Plasma'},
    {'label': ' Inferno', 'value': 'Inferno'},
    {'label': ' Cividis', 'value': 'Cividis'},
    {'label': ' Turbo', 'value': 'Turbo'},
    {'label': ' Hot', 'value': 'Hot'},
    {'label': ' Blues', 'value': 'Blues'},
    {'label': ' YlOrRd', 'value': 'YlOrRd'},
]
DEFAULT_GRID_COLORMAP = 'Viridis'


DEFAULT_PLOT_THEME = 'dark'
# ponytail: Dash 4.2's Input stepper turns the value into NaN (blank box) when
# ``min`` is set without ``max``; every bounded-below number input gets this
# ceiling. Drop once fixed upstream (tests/test_number_inputs.py guards it).
NUM_INPUT_MAX = 1e12
PLOT_THEMES = {
    'light': dict(
        paper_bg='#ffffff',
        plot_bg='#ffffff',
        grid='#E4EBF5',
        axis_line='#C2CDDD',
        title='#0B2145',
        font='#22314A',
        muted='#5A6B85',
        heading='#0B2145',
        legend_bg='rgba(255,255,255,0.92)',
        legend_border='#DDE4EE',
        placeholder='#8FA0BC',
        placeholder_plot='#F2F5FA',
        contour_line='rgba(255,255,255,0.85)',
        vline='rgba(11,33,69,0.45)',
        controls_bg='#ffffff',
        page_bg='#F2F5FA',
        card_bg='#ffffff',
        card_border='#DDE4EE',
        input_bg='#ffffff',
        input_border='#C2CDDD',
        tab_border='#DDE4EE',
        tab_bg='#ffffff',
        tab_sel_bg='#EAF2FF',
        accent='#1560CE',
    ),
    'dark': dict(
        paper_bg='#18181B',
        plot_bg='#141416',
        grid='#27272A',
        axis_line='#3F3F46',
        title='#F4F4F5',
        font='#D9DADC',
        muted='#A1A1AA',
        heading='#F4F4F5',
        legend_bg='rgba(24,24,27,0.94)',
        legend_border='#3F3F46',
        placeholder='#A1A1AA',
        placeholder_plot='#141416',
        contour_line='rgba(255,255,255,0.35)',
        vline='rgba(228,228,231,0.45)',
        controls_bg='#18181B',
        page_bg='#0F0F11',
        card_bg='#18181B',
        card_border='#27272A',
        input_bg='#131316',
        input_border='#3F3F46',
        tab_border='#27272A',
        tab_bg='#141416',
        tab_sel_bg='#18181B',
        accent='#FFC93C',
    ),
}
UI_FONT = "'IBM Plex Sans', system-ui, -apple-system, 'Segoe UI', sans-serif"
DEFAULT_ERROR_DECIMATION = 2
DEFAULT_ERROR_REL_THRESHOLD = 0.01


ERROR_PANEL_CMAP = 'RdYlGn_r'

# Internal HDF5 metadata field keys (KOSMA-tau convention).
KEY_AV    = 'av'             # visual extinction profile (Positions, col 0)
KEY_NH    = 'protdens'       # proton/H nucleus density profile (Gas state, col 0)
KEY_TGAS  = 'tgas'           # gas temperature  (Gas state, col 2)
KEY_TDUST = 'tdust'          # dust temperature (Gas state, col 3)
KEY_NELECTR = 'n_electr'     # electron density n(e-) (Densities)
KEY_HEAT_CR = 'heatrate_cr'  # cosmic-ray heating component (Heating rates, col 3)
KEY_COSRAY  = 'cosray'       # CR ionisation rate profile (Gas state)
KEY_NH2_PROFILE = 'cd_prof_h2'  # H2 column-density profile (Local quantities)
KEY_NHI_PROFILE = 'cd_prof_h'    # atomic-H column-density profile (Local quantities)
KEY_RADIUS  = 'radius'       # radial profile (pc) for integrated abundances

CR_ATTEN_XAXIS_OPTIONS = [
    {'label': ' N<sub>H</sub> = N(H) + 2N(H₂) [cm⁻²]', 'value': 'nh2'},
    {'label': ' A<sub>V</sub> [mag]', 'value': 'av'},
]

PC_TO_CM = 3.08567758128e18  # parsec to cm

# Parameter definitions.  ``token_idx`` is the position of the value in the
# underscore-split filename (Model<tag>_DD_MM_FF_ZZ_CC_AA -> indices 1..6).
PARAM_DEFS = [
    dict(key='density', token_idx=1, name='Density n_H',     unit='cm\u207B\u00B3',
         color='#1f77b4', logscale=True, decode=lambda t: 10.0 ** (t / 10.0)),
    dict(key='mass',    token_idx=2, name='Clump mass',      unit='M\u2299',
         color='#9467bd', logscale=True, decode=lambda t: 10.0 ** (t / 10.0)),
    dict(key='fuv',     token_idx=3, name='FUV field \u03C7', unit='Draine',
         color='#ff7f0e', logscale=True, decode=lambda t: 10.0 ** (t / 10.0)),
    dict(key='metal',   token_idx=4, name='Metallicity Z',   unit='Z\u2299',
         color='#2ca02c', logscale=True, decode=lambda t: 10.0 ** ((t - 10.0) / 10.0)),
    dict(key='crir',    token_idx=5, name='Cosmic-ray rate \u03B6', unit='s\u207B\u00B9',
         color='#d62728', logscale=True, decode=lambda t: 10.0 ** (-t)),
    dict(key='atten',   token_idx=6, name='Attenuation',     unit='',
         color='#8c564b', logscale=False, decode=lambda t: float(t)),
]
N_PARAMS = len(PARAM_DEFS)
_PARAM_IDX = {p['key']: i for i, p in enumerate(PARAM_DEFS)}

# Three fixed UI slots; axes are assigned at load time from varying parameters.
SLICE_PLANE_SLOT_IDS = ('dens-fuv', 'dens-crir', 'fuv-crir')


SLICE_PLANES = [dict(id=pid) for pid in SLICE_PLANE_SLOT_IDS]

_PLANE_AXIS_SHORT = {
    'density': ('n<sub>H</sub>', 'nH'),
    'mass': ('M', 'M'),
    'fuv': ('FUV \u03C7', 'FUV'),
    'metal': ('Z', 'Z'),
    'crir': ('\u03B6', '\u03B6'),
    'atten': ('atten', 'atten'),
}

CONTOUR_DIAGNOSTICS = [
    ('tgas', 'T<sub>gas</sub> (cloud edge)'),
    ('tgas_col', 'T<sub>gas</sub> (column avg)'),
    ('atten_mass_frac', 'f<sub>att</sub> (CR-attenuated mass fraction)'),
    ('clump_column_N_H', 'N<sub>H</sub> = N(H) + 2N(H₂) + N(H⁺) (clump column)'),
    ('tdust', 'T<sub>dust</sub> (cloud edge)'),
    ('nh', 'n<sub>H</sub> (cloud edge)'),
    ('xe', 'x<sub>e</sub> = n(e<sup>-</sup>)/n<sub>H</sub> (cloud edge)'),
]
CONTOUR_DEFAULT_QUANTITY = 'species:CO'

COLORS = [
    '#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd',
    '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf',
]

DEFAULT_CUSTOM = ['HCO+', 'N2H+', 'O']
PROBE_TYPICAL_SPECIES = (
    'C+', 'C', 'CO', '13CO', 'C18O', 'HCO+', 'HCN', 'CN', 'N2H+',
    'OH', 'H2O', 'CH', 'CH+', 'O', 'e-', 'H', 'H2',
)
PROBE_QUANTITY_OPTIONS = [
    {'label': ' Clump-integrated X', 'value': 'rel_abund'},
    {'label': ' Column density N', 'value': 'column_density'},
    {'label': ' Line intensity', 'value': 'intensity'},
]


PROBE_COLOR_OPTIONS = [
    {'label': ' Relative quartile (this environment)', 'value': 'quartile'},
    {'label': ' Absolute score band', 'value': 'absolute'},
]
PROBE_METRIC_OPTIONS = [
    {'label': ' Probe score S', 'value': 'probe_score'},
    {'label': ' Functional factor F', 'value': 'functional_factor'},
    {'label': ' Variation factor V', 'value': 'variation_factor'},
]
