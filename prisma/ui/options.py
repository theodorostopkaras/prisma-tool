"""UI option lists that embed Dash components (labels with markup)."""
from dash import html


PLOT_THEME_OPTIONS = [
    {
        'label': html.Span([
            html.Span(className='theme-ico theme-ico-sun'),
            html.Span('Light', className='theme-opt-text'),
        ], className='theme-opt'),
        'value': 'light',
    },
    {
        'label': html.Span([
            html.Span(className='theme-ico theme-ico-moon'),
            html.Span('Dark', className='theme-opt-text'),
        ], className='theme-opt'),
        'value': 'dark',
    },
]
ERROR_METRIC_OPTIONS = [
    {'label': html.Span('Relative (%)', className='seg-opt'), 'value': 'relative'},
    {'label': html.Span('Absolute', className='seg-opt'), 'value': 'absolute'},
]


PROBE_FILTER_OPTIONS = [
    {'label': html.Span('species', className='seg-opt'), 'value': 'species'},
    {'label': html.Span('ratios', className='seg-opt'), 'value': 'ratios'},
    {'label': html.Span('both', className='seg-opt'), 'value': 'both'},
]
