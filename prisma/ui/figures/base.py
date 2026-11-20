"""Shared Plotly figure styling: base layout, title boxes, axes, placeholder."""
import numpy as np
import plotly.graph_objects as go

from prisma.core import grid_naming as gn
from prisma import plot_style as ps
from prisma import state
from prisma.constants import DEFAULT_PLOT_THEME
from prisma.core.axes import _parse_plot_theme, _theme_colors
from prisma.core.labels import _physical_param_value
from prisma.core.slice_grids import _axis_label_contour, _axis_plot_coords, _param_def


def _base_layout(theme='light'):
    t = _theme_colors(theme)
    return dict(
        paper_bgcolor=t['paper_bg'],
        plot_bgcolor=t['plot_bg'],
        margin=dict(l=70, r=20, t=54, b=54),
        font=ps.layout_font(t['font']),
        height=320,
        legend=dict(bgcolor=t['legend_bg'], borderwidth=1, bordercolor=t['legend_border'],
                    font=ps.legend_font(t['font'])),
    )


def _title_box(text, theme, yshift=8):
    """Bold, boxed figure title (paper annotation) shared across all figures."""
    t = _theme_colors(theme)
    dark = _parse_plot_theme(theme) == 'dark'
    return dict(
        text=f'<b>{text}</b>', xref='paper', yref='paper',
        x=0.0, xanchor='left', y=1.0, yanchor='bottom', yshift=yshift,
        showarrow=False, align='left',
        font=dict(size=ps.PLOT_TITLE_FONT_SIZE + 2, color=t['title'],
                  family=ps.PLOT_FONT_FAMILY),
        bgcolor=('#1F1F23' if dark else '#EAF2FF'),
        bordercolor=('#52525B' if dark else t['accent']), borderwidth=1.2, borderpad=5,
    )


def _apply_title_box(fig, text, theme, yshift=8):
    """Add the shared bold/boxed title annotation to *fig* (no-op if blank)."""
    if text:
        fig.add_annotation(**_title_box(text, theme, yshift=yshift))
    return fig


def _apply_subject_box(fig, text, theme):
    """Boxed species/quantity label at the top right of a grid-slice panel."""
    if text:
        fig.add_annotation(**{**_title_box(text, theme, yshift=6),
                              'x': 1.0, 'xanchor': 'right', 'align': 'right'})
    return fig


def _axis_style(theme='light'):
    t = _theme_colors(theme)
    return dict(
        showgrid=True, gridcolor=t['grid'], gridwidth=1,
        zeroline=False, linecolor=t['axis_line'], mirror=True,
        exponentformat='e', showexponent='all',
        tickfont=ps.tick_font(t['font']),
    )


def _apply_layout(fig, title, xlabel, xtype, xrange, ylabel, ytype, theme='light',
                  uirevision_extra=''):
    t = _theme_colors(theme)
    uirev = f'{xtype}|{ytype}|{_parse_plot_theme(theme)}'
    if uirevision_extra:
        uirev = f'{uirev}|{uirevision_extra}'
    fig.update_layout(
        **_base_layout(theme),
        # Reset zoom/colorbar when log↔linear / A_V range changes (uirevision must change).
        uirevision=uirev,
        xaxis=dict(**_axis_style(theme),
                   title=dict(text=xlabel, font=ps.axis_title_font(t['font'])),
                   type=xtype, range=xrange, autorange=False),
        yaxis=dict(**_axis_style(theme),
                   title=dict(text=ylabel, font=ps.axis_title_font(t['font'])),
                   type=ytype, autorange=True),
    )
    _apply_title_box(fig, title, theme, yshift=6)


def _line(fig, xv, yv, color, label, dash='solid', width=2, overlay=False):
    """Add one line trace; overlay traces are dashed, thinner and translucent."""
    if xv is None or yv is None:
        return
    fig.add_trace(go.Scatter(
        x=xv, y=yv, mode='lines',
        line=dict(color=color, width=(width - 0.4) if overlay else width,
                  dash='dash' if overlay else dash),
        opacity=0.5 if overlay else 1.0,
        name=(label + ' \u00B7 att') if overlay else label,
        legendgroup=label,
    ))


def placeholder_fig(msg='Load a grid directory or HDF5 file to begin',
                    theme=DEFAULT_PLOT_THEME):
    t = _theme_colors(theme)
    fig = go.Figure()
    fig.add_annotation(text=msg, showarrow=False,
                       font=dict(size=14, color=t['placeholder']),
                       xref='paper', yref='paper', x=0.5, y=0.5)
    fig.update_layout(
        paper_bgcolor=t['paper_bg'], plot_bgcolor=t['placeholder_plot'],
        margin=dict(l=20, r=20, t=20, b=20), height=320,
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
    )
    return fig


def _hex_to_rgba(color, alpha):
    named = {
        'blue': '#1f77b4', 'green': '#2ca02c', 'orange': '#ff7f0e',
        'red': '#d62728',
    }
    hex_color = named.get(color, color)
    if isinstance(hex_color, str) and hex_color.startswith('#') and len(hex_color) == 7:
        r = int(hex_color[1:3], 16)
        g = int(hex_color[3:5], 16)
        b = int(hex_color[5:7], 16)
        return f'rgba({r},{g},{b},{alpha})'
    return f'rgba(128,128,128,{alpha})'


_G3D_AXES = ('density', 'fuv', 'crir')   # used when all three vary (and before a load)


def _g3d_axes():
    """Axes of the 3-D views: n_H, χ, ζ when all vary, else the grid's varying axes."""
    try:
        return gn.resolve_fit_axes(state._grid['axis_tokens']) if state._grid else _G3D_AXES
    except ValueError:
        return _G3D_AXES


def _g3d_axis(key):
    """Plot coordinates (log10) and label for one 3-D axis."""
    pdef = _param_def(key)
    toks = list(state._grid['axis_tokens'][key])
    phys = np.array([_physical_param_value(key, t) for t in toks], dtype=float)
    coords = _axis_plot_coords(phys, pdef)
    order = np.argsort(coords)
    return [toks[i] for i in order], coords[order], _axis_label_contour(pdef)
