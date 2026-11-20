"""CR attenuation figure (ζ vs column, Padovani band)."""
import numpy as np
import plotly.graph_objects as go

from prisma.core import cr_attenuation as cra
from prisma import plot_style as ps
from prisma import state
from prisma.constants import COLORS
from prisma.core.axes import _theme_colors
from prisma.core.profiles import get_model
from prisma.core.grid_stats import atten_mass_fraction
from prisma.core.cr_profiles import (
    _cr_atten_onset, _cr_atten_profile_curve, _cr_atten_profile_label, _filepath_for_tokens,
    _plotly_log_range
)
from prisma.ui.figures.base import _axis_style, _base_layout, _hex_to_rgba, placeholder_fig


def _add_padovani_band(fig, n_h2, zeta, color, name, show_legend=True):
    """Add a Padovani reference line and ± factor-of-2 band."""
    z_lo = zeta / 2.0
    z_hi = zeta * 2.0
    fig.add_trace(go.Scatter(
        x=n_h2, y=zeta, mode='lines',
        line=dict(color=color, width=2),
        name=name,
        legendgroup=name,
        showlegend=show_legend,
        hovertemplate='N<sub>H</sub> = %{x:.3g} cm⁻²<br>ζ = %{y:.3g} s⁻¹<extra></extra>',
    ))
    fig.add_trace(go.Scatter(
        x=np.concatenate([n_h2, n_h2[::-1]]),
        y=np.concatenate([z_hi, z_lo[::-1]]),
        fill='toself',
        fillcolor=_hex_to_rgba(color, 0.25),
        line=dict(width=0),
        showlegend=False,
        legendgroup=name,
        hoverinfo='skip',
    ))


def fig_cr_attenuation(profiles, active_keys, x_axis='nh2', show_padovani=True,
                       extrapolate=True, stopping_rate=None, show_threshold=True,
                       theme='light'):
    """ζ_H2 attenuation profiles with optional Padovani reference bands."""
    t = _theme_colors(theme)
    fig = go.Figure()
    stopping_rate = float(stopping_rate or cra.DEFAULT_STOPPING_RATE)
    x_axis = x_axis or 'nh2'
    active = set(active_keys or [])

    if show_padovani and x_axis == 'nh2':
        n_ref, (z_l, z_h, z_u) = cra.padovani_reference_grid()
        for _tag, _coef, color, name in cra.PADOVANI_MODELS:
            zeta = {'L': z_l, 'H': z_h, 'U': z_u}[_tag]
            # Padovani curves are in N(H₂); fully molecular gas has N_H = 2 N(H₂).
            _add_padovani_band(fig, 2.0 * n_ref, zeta, color, name)

    n_plotted = 0
    for entry in profiles or []:
        key = entry.get('key')
        if key not in active:
            continue
        path = _filepath_for_tokens(entry.get('tokens'))
        if not path:
            continue
        try:
            model = get_model(path)
        except Exception:
            continue
        x, zeta = _cr_atten_profile_curve(model, x_axis=x_axis, extrapolate=extrapolate)
        if x is None:
            continue
        color = COLORS[n_plotted % len(COLORS)]
        label = _cr_atten_profile_label(entry.get('tokens'))
        f_att = atten_mass_fraction(model)
        if np.isfinite(f_att):
            label += f' · f<sub>att</sub> = {f_att:.2f}'
        fig.add_trace(go.Scatter(
            x=x, y=zeta, mode='lines',
            line=dict(color=color, width=3),
            name=label, legendgroup=label,
            hovertemplate=(
                'x = %{x:.3g}<br>ζ<sub>H₂</sub> = %{y:.3g} s⁻¹<extra></extra>'
            ),
        ))
        onset = _cr_atten_onset(model, x_axis, stopping_rate) if show_threshold else None
        if onset is not None:
            fig.add_trace(go.Scatter(
                x=[onset[0]], y=[onset[1]], mode='markers', legendgroup=label,
                showlegend=False,
                marker=dict(color=color, size=12, symbol='diamond',
                            line=dict(color='black', width=1.5)),
                hovertemplate=('attenuation onset: N<sub>eff</sub> = N(H₂) + N(H)/2 = '
                               f'{stopping_rate:.3g} cm⁻²<br>x = %{{x:.3g}}<extra></extra>'),
            ))
        n_plotted += 1

    if not fig.data:
        msg = 'Add model profiles with the buttons above'
        if not state._grid:
            msg = 'Load a grid directory on the Load tab'
        return placeholder_fig(msg, theme=theme)

    if x_axis == 'av':
        x_title = 'A<sub>V</sub> (mag)'
        x_type = 'log'
        x_range = _plotly_log_range(1e-2, 1e3)
    else:
        x_title = 'N<sub>H</sub> = N(H) + 2N(H₂) (cm⁻²)'
        x_type = 'log'
        x_range = _plotly_log_range(2.0 * cra.DEFAULT_NH2_MIN, 2.0 * cra.DEFAULT_NH2_MAX)

    y_range = _plotly_log_range(cra.DEFAULT_ZETA_MIN, cra.DEFAULT_ZETA_MAX)

    layout_kw = {
        **_base_layout(theme),
        'height': 560,
        'title': dict(
            text='Cosmic-ray attenuation profiles',
            font=ps.title_font(t['title']), x=0.02, xanchor='left'),
        'xaxis': dict(**_axis_style(theme),
                      title=dict(text=x_title, font=ps.axis_title_font()),
                      type=x_type, range=x_range),
        'yaxis': dict(**_axis_style(theme),
                      title=dict(text='ζ<sub>H₂</sub> (s⁻¹)', font=ps.axis_title_font()),
                      type='log',
                      range=y_range),
        'showlegend': True,
        'legend': dict(font=ps.legend_font()),
    }
    fig.update_layout(**layout_kw)
    return fig
