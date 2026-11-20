"""Shared inline styles and graph configs for layout and figure blocks."""
from dash import html

from prisma.constants import COMPACT_FIG_HEIGHT, COMPACT_FIG_WIDTH


# Options side by side, wrapping (layout lives in theme.css .radio-inline: Dash 4
# applies labelStyle to the inner text span, not the option row).
_RADIO = dict(className='radio-inline', labelStyle={'fontSize': '13px'})
_SEG = dict(
    className='seg-control',
    inputClassName='seg-input',
    labelClassName='seg-btn',
    labelStyle={'display': 'inline-flex', 'margin': '0'},
)
_SEG_STACK = dict(
    className='seg-control seg-stack',
    inputClassName='seg-input',
    labelClassName='seg-btn',
    labelStyle={'display': 'inline-flex', 'margin': '0'},
)


_SCALE_OPTIONS = [
    {'label': html.Span('log', className='seg-opt'), 'value': 'log'},
    {'label': html.Span('linear', className='seg-opt'), 'value': 'linear'},
]

_XVAR_OPTIONS = [
    {'label': html.Span('Aᵥ (mag)', className='seg-opt'), 'value': 'Av'},
    {'label': html.Span('n_H (cm⁻³)', className='seg-opt'), 'value': 'nH'},
    {'label': html.Span('depth (pc)', className='seg-opt'), 'value': 'depth'},
    {'label': html.Span('N_H (cm⁻²)', className='seg-opt'), 'value': 'NH'},
    {'label': html.Span('N(H₂) (cm⁻²)', className='seg-opt'), 'value': 'NH2'},
]


_CTRL_LABEL = {'fontWeight': '600', 'fontSize': '12px', 'display': 'block', 'marginBottom': '3px'}
_ALL_BTN_STYLE = {'marginTop': '22px'}
_CTRL_BOX = {'flex': '1', 'minWidth': '110px', 'marginRight': '12px'}
_GRAPH_CFG = {
    'toImageButtonOptions': {'format': 'png', 'scale': 2},
    'displaylogo': False,
    'modeBarButtonsToRemove': [
        'lasso2d', 'select2d', 'autoScale2d', 'hoverClosestCartesian',
        'hoverCompareCartesian', 'toggleSpikelines',
    ],
}
_CUBE_MAP_CFG = {
    'toImageButtonOptions': {'format': 'png', 'scale': 2},
    'displaylogo': False,
    'scrollZoom': True,
    # CARTA-style region tools: box, circle/ellipse, polygon, erase.
    'modeBarButtonsToAdd': ['drawrect', 'drawcircle', 'drawclosedpath', 'eraseshape'],
    'edits': {'shapePosition': True},
    'modeBarButtonsToRemove': [
        'autoScale2d', 'hoverClosestCartesian',
        'hoverCompareCartesian', 'toggleSpikelines',
    ],
}
_SLICE_GRAPH_CFG = {**_GRAPH_CFG, 'responsive': False}
_TAB_STYLE = {}
_TAB_SEL = {}


_NESTED_TAB_STYLE = {}
_NESTED_TAB_SEL = {}
_PAGE_INTRO = {'margin': '0 0 14px', 'fontSize': '13px', 'lineHeight': '1.5',
               'color': 'inherit', 'opacity': 0.88}
_PANEL_ROW = {
    'display': 'flex', 'alignItems': 'flex-end', 'flexWrap': 'wrap',
    'padding': '10px 14px', 'marginBottom': '10px',
}
_INPUT_STYLE = {
    'padding': '8px 10px', 'fontSize': '13px',
}


_GRID_FITS_AUTO = 'auto (per slice)'


_SLICE_GRAPH_STYLE_COMPACT = {
    'margin': '0 auto',
    'width': f'{COMPACT_FIG_WIDTH}px',
    'height': f'{COMPACT_FIG_HEIGHT}px',
}
_SLICE_GRAPH_STYLE_FULL = {
    'margin': '0 auto',
    'width': '100%',
    'height': 'auto',
}
_SLICE_GRAPH_STYLE = _SLICE_GRAPH_STYLE_COMPACT
_SLICE_PANEL_ROW = {
    'flex': f'0 0 {COMPACT_FIG_WIDTH}px',
    'width': f'{COMPACT_FIG_WIDTH}px',
    'maxWidth': f'{COMPACT_FIG_WIDTH}px',
    'display': 'flex',
    'flexDirection': 'column',
    'marginBottom': '8px',
}
_SLICE_PANEL_ROW_FULL = {
    'width': '100%',
    'maxWidth': '100%',
    'display': 'flex',
    'flexDirection': 'column',
    'marginBottom': '8px',
}
_SLICE_PANELS_ROW_STYLE = {
    'display': 'flex',
    'flexDirection': 'row',
    'flexWrap': 'wrap',
    'gap': '12px',
    'alignItems': 'flex-start',
    'justifyContent': 'center',
}
_SLICE_PANELS_COL_STYLE = {
    'display': 'flex',
    'flexDirection': 'column',
    'gap': '16px',
}
