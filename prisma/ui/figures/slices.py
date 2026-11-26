"""2-D parameter-slice figures: contours, spaghetti, RGB, interpolation,
attenuation triple grids.
"""
import numpy as np
from dash import html
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from prisma.core import grid_fit as gf
from prisma.core import rgb_phase
from prisma import plot_style as ps
from prisma.core import atten_compare as ac
from prisma import state
from prisma.constants import (
    _COMPACT_CBAR_X, _COMPACT_FIG_MARGIN, _COMPACT_XDOMAIN, _COMPACT_YDOMAIN, _COMPACT_YSPAN,
    COMPACT_FIG_HEIGHT, COMPACT_FIG_WIDTH, DEFAULT_CONTOUR_PANEL_W, DEFAULT_GRID_COLORMAP,
    ERROR_PANEL_CMAP, INT_CONTOUR_COLORS, INT_EXTRA_CONTOUR_WIDTH, INT_OBS_BOUNDARY_JTEMP,
    INT_SPAGHETTI_BAND_OPACITY, INT_SPAGHETTI_LINE_WIDTH, RGB_EXTRA_COLORS, SIMLINE_DEFAULT_IDEF,
    SLICE_PLANES, X_SHIFT_MATCH_RTOL, X_SHIFT_SCAN_DIRECTION
)
from prisma.core.axes import _parse_grid_colorscale, _parse_plot_theme, _theme_colors
from prisma.core.grid_access import (
    _grid_has_hdf5, _intensity_unit_label, _simline_transition_options, active_slice_planes
)
from prisma.core.labels import _param_token_disp, format_species_html
from prisma.core.slice_grids import (
    _apply_zscale, _axis_label_contour, _axis_plot_coords, _build_intensity_line_contours,
    _contour_data_aspect, _first_str, _grid_rgb_transition_layers, _intensity_map_combos,
    _intensity_rgb_transition_layers, _interp_config, _param_def, _parse_error_decimation,
    _parse_error_rel_threshold, _parse_rgb_conv_factors, _parse_shift_rtol,
    _parse_shift_scan_direction, _parse_spaghetti_contour_spec, _quantity_label,
    _resolve_simline_line, _rgb_slice_title, _shift_panel_colorbar_title, _slice_token_from_index,
    build_intensity_slice_grid, build_overlay_slice_grid, build_slice_grid,
    find_nearest_contour_point
)
from prisma.ui.options import ERROR_METRIC_OPTIONS
from prisma.ui.figures.base import _apply_subject_box, _hex_to_rgba, placeholder_fig


def _contour_colorbar(title, theme='light', zscale='log', compact=True):
    """Colorbar geometry; compact grids sit next to the plot like the χ² maps."""
    t = _theme_colors(theme)
    # Log mode plots log10(Z), so plain decimal ticks.  Linear mode often spans
    # many decades → scientific exponents on the colorbar.
    if zscale == 'log':
        tick_kw = dict(exponentformat='none', showexponent='none')
    else:
        tick_kw = dict(exponentformat='e', showexponent='all')
    if compact:
        pos_kw = dict(
            len=_COMPACT_YSPAN,
            lenmode='fraction',
            thickness=16,
            x=_COMPACT_CBAR_X,
            xanchor='left',
            xpad=2,
            y=0.5,
            yanchor='middle',
        )
    else:
        pos_kw = dict(
            len=0.82,
            thickness=14,
            x=1.02,
            xanchor='left',
            xpad=4,
            y=0.5,
            yanchor='middle',
        )
    return dict(
        title=dict(text=title, font=ps.cbar_title_font(t['font'])),
        tickfont=ps.cbar_tick_font(t['font']),
        outlinewidth=0,
        **pos_kw,
        **tick_kw,
    )


def _subplot_colorbar(title, x, theme='light', zscale='log', **extra):
    """Colorbar tucked against one panel in a 1×3 subplot row."""
    t = _theme_colors(theme)
    if zscale == 'log':
        tick_kw = dict(exponentformat='none', showexponent='none')
    else:
        tick_kw = dict(exponentformat='e', showexponent='all')
    return dict(
        title=dict(text=title, font=ps.cbar_title_font(t['font'])),
        tickfont=ps.cbar_tick_font(t['font']),
        len=0.88,
        thickness=12,
        x=x,
        xanchor='left',
        xpad=4,
        xref='paper',
        outlinewidth=0,
        **tick_kw,
        **extra,
    )


def _compact_slice_layout_kw(title, xlabel, ylabel, theme='light', uirevision='slice',
                             x_range=None, y_range=None, showgrid=True):
    """Identical figure box for every side-by-side slice panel.

    Uses a fixed width/height and shared axis domains.  Deliberately does
    *not* set ``scaleanchor``: equal log-decade scaling would shrink panels
    differently when the three planes have unequal axis spans (e.g. 4 vs 5
    decades), which makes the three plots look like different shapes.

    Optional ``x_range`` / ``y_range`` lock the data window (needed for RGB
    ``go.Image`` so Plotly does not re-derive a pixel-based aspect).
    """
    t = _theme_colors(theme)
    axis_common = dict(
        type='linear', showgrid=bool(showgrid), gridcolor=t['grid'],
        linecolor=t['axis_line'], tickfont=ps.tick_font(t['font']),
        constrain='domain',
        fixedrange=False,
    )
    xaxis = dict(
        title=dict(text=xlabel, font=ps.axis_title_font(t['font'])),
        domain=list(_COMPACT_XDOMAIN),
        **axis_common,
    )
    yaxis = dict(
        title=dict(text=ylabel, font=ps.axis_title_font(t['font'])),
        domain=list(_COMPACT_YDOMAIN),
        **axis_common,
    )
    if x_range is not None:
        xaxis['range'] = [float(x_range[0]), float(x_range[1])]
        xaxis['autorange'] = False
    else:
        xaxis['autorange'] = True
    if y_range is not None:
        yaxis['range'] = [float(y_range[0]), float(y_range[1])]
        yaxis['autorange'] = False
    else:
        yaxis['autorange'] = True
    return dict(
        title=dict(text=f'<b>{title}</b>', font=ps.title_font(t['title']),
                   x=0.02, xanchor='left'),
        paper_bgcolor=t['paper_bg'],
        plot_bgcolor=t['plot_bg'],
        width=COMPACT_FIG_WIDTH,
        height=COMPACT_FIG_HEIGHT,
        autosize=False,
        margin=dict(_COMPACT_FIG_MARGIN),
        font=ps.layout_font(t['font']),
        uirevision=uirevision,
        xaxis=xaxis,
        yaxis=yaxis,
    )


def _apply_square_contour_layout(fig, x_plot, y_plot, xdef, ydef, title,
                                 panel_w=DEFAULT_CONTOUR_PANEL_W,
                                 fixed_size=False, theme='light',
                                 zscale='log'):
    """Layout for a single contour panel.

    ``fixed_size=True`` — identical figsize and axis box for every panel in a
    side-by-side row (Grid / Intensities / RGB).
    """
    t = _theme_colors(theme)
    # Include zscale so colorbar range resets when switching log↔linear.
    uirev = f'contour|{zscale}|{_parse_plot_theme(theme)}'
    if fixed_size:
        fig.update_layout(**_compact_slice_layout_kw(
            title, _axis_label_contour(xdef), _axis_label_contour(ydef),
            theme=theme, uirevision=uirev,
        ))
        return fig

    title_kw = dict(text=f'<b>{title}</b>', font=ps.title_font(t['title']),
                    x=0.02, xanchor='left')
    axis_common = dict(
        type='linear', showgrid=True, gridcolor=t['grid'],
        linecolor=t['axis_line'], tickfont=ps.tick_font(t['font']),
        autorange=True,
    )
    aspect = _contour_data_aspect(x_plot, y_plot)
    fig_w = panel_w + 90
    fig_h = int(panel_w * aspect) + 106
    fig.update_layout(
        title=title_kw,
        paper_bgcolor=t['paper_bg'],
        plot_bgcolor=t['plot_bg'],
        width=fig_w,
        height=fig_h,
        autosize=False,
        margin=dict(l=60, r=56, t=52, b=54),
        font=ps.layout_font(t['font']),
        uirevision=uirev,
        xaxis=dict(
            title=dict(text=_axis_label_contour(xdef), font=ps.axis_title_font(t['font'])),
            constrain='domain',
            **axis_common,
        ),
        yaxis=dict(
            title=dict(text=_axis_label_contour(ydef), font=ps.axis_title_font(t['font'])),
            scaleanchor='x', scaleratio=aspect,
            constrain='domain',
            **axis_common,
        ),
    )
    return fig


def _contour_trace_kw(theme='light', show_lines=True):
    t = _theme_colors(theme)
    return dict(
        contours=dict(coloring='heatmap', showlines=show_lines,
                      labelfont=dict(color='white', size=10 if show_lines else 9)),
        line=dict(color=t['contour_line'], width=0.8 if show_lines else 0.6),
        connectgaps=False,
        hovertemplate='x=%{x:.3g}<br>y=%{y:.3g}<br>z=%{z:.3g}<extra></extra>',
    )


def _add_contour_level_lines(fig, x_plot, y_plot, z_plot, line_contours, row=None, col=None):
    """Overlay constant-intensity contour lines on an existing contour figure."""
    for spec in line_contours:
        trace = go.Contour(
            x=x_plot, y=y_plot, z=z_plot,
            contours=dict(
                coloring='none',
                showlabels=True,
                start=spec['level'], end=spec['level'], size=1,
                labelfont=dict(size=10, color=spec['color']),
            ),
            line=dict(color=spec['color'], width=spec.get('width', INT_EXTRA_CONTOUR_WIDTH)),
            showscale=False,
            hoverinfo='skip',
            name=spec.get('label', ''),
        )
        if row is not None and col is not None:
            fig.add_trace(trace, row=row, col=col)
        else:
            fig.add_trace(trace)


def _add_spaghetti_contour(fig, x_plot, y_plot, z, level, error, color, name,
                           show_band=True):
    """Draw one observed-level contour (+ optional ±error band) on ``fig``.
    
    Error bands are shown as filled regions between level-error and level+error,
    with thin dashed boundary lines.
    """
    z_arr = np.asarray(z, dtype=float)
    if not np.any(np.isfinite(z_arr)):
        return False
    drawn = False
    fill_color = _hex_to_rgba(color, INT_SPAGHETTI_BAND_OPACITY)

    # Draw error band as filled region between lower and upper contours
    if show_band and error is not None and error > 0:
        lo, hi = float(level - error), float(level + error)
        
        # Extract paths for lower and upper bounds
        paths_lo = gf._extract_contour_paths(x_plot, y_plot, z_arr, lo)
        paths_hi = gf._extract_contour_paths(x_plot, y_plot, z_arr, hi)
        
        # Create filled polygons between lower and upper contour paths
        # Try to pair paths and create filled regions
        if paths_lo and paths_hi:
            # For each pair of lo/hi paths, create a filled polygon
            for i, path_lo in enumerate(paths_lo):
                path_hi = paths_hi[i] if i < len(paths_hi) else paths_hi[-1]
                # Create closed polygon: go along hi path, then reverse along lo path
                poly_x = list(path_hi[:, 0]) + list(path_lo[::-1, 0]) + [path_hi[0, 0]]
                poly_y = list(path_hi[:, 1]) + list(path_lo[::-1, 1]) + [path_hi[0, 1]]
                fig.add_trace(go.Scatter(
                    x=poly_x, y=poly_y,
                    mode='lines',
                    line=dict(width=0),
                    fill='toself',
                    fillcolor=fill_color,
                    legendgroup=name,
                    showlegend=False,
                    hoverinfo='skip',
                ))
                drawn = True
        elif paths_lo or paths_hi:
            # If only one bound exists, draw it as a thin line
            for path in (paths_lo or paths_hi):
                fig.add_trace(go.Scatter(
                    x=path[:, 0], y=path[:, 1],
                    mode='lines',
                    line=dict(color=color, width=1.0, dash='dot'),
                    legendgroup=name,
                    showlegend=False,
                    hoverinfo='skip',
                    opacity=0.5,
                ))
                drawn = True
        
        # Draw boundary lines (thin dashed) for the error bounds
        for path in paths_lo:
            fig.add_trace(go.Scatter(
                x=path[:, 0], y=path[:, 1],
                mode='lines',
                line=dict(color=color, width=0.8, dash='dot'),
                legendgroup=name,
                showlegend=False,
                hoverinfo='skip',
                opacity=0.7,
            ))
        for path in paths_hi:
            fig.add_trace(go.Scatter(
                x=path[:, 0], y=path[:, 1],
                mode='lines',
                line=dict(color=color, width=0.8, dash='dot'),
                legendgroup=name,
                showlegend=False,
                hoverinfo='skip',
                opacity=0.7,
            ))

    # Draw the main contour line at the central level (on top)
    paths = gf._extract_contour_paths(x_plot, y_plot, z_arr, level)
    for i, path in enumerate(paths):
        fig.add_trace(go.Scatter(
            x=path[:, 0], y=path[:, 1],
            mode='lines',
            line=dict(color=color, width=INT_SPAGHETTI_LINE_WIDTH),
            legendgroup=name,
            name=name if i == 0 else None,
            showlegend=(i == 0),
            hoverinfo='skip',
        ))
        drawn = True
    
    if not paths:
        # Fallback: Plotly Contour line when matplotlib finds no path.
        fig.add_trace(go.Contour(
            x=x_plot, y=y_plot, z=z_arr,
            contours=dict(
                coloring='none', showlabels=False,
                start=level, end=level, size=1,
            ),
            line=dict(color=color, width=INT_SPAGHETTI_LINE_WIDTH),
            showscale=False,
            hoverinfo='skip',
            legendgroup=name,
            name=name,
            showlegend=True,
        ))
        fin = z_arr[np.isfinite(z_arr)]
        drawn = fin.size > 0 and float(np.nanmin(fin)) <= level <= float(np.nanmax(fin))

    return drawn


def fig_spaghetti_plane(plane, slice_idx, contour_entries, idef,
                        interp_config=None, theme='light', slider_values=None,
                        show_error_bands=True, mark_closest=True):
    """KoSens-style spaghetti plot: multi-line observed contours on one slice."""
    if not plane.get('active'):
        return placeholder_fig(theme=theme), None, None
    if not state._grid or not state._simline:
        return placeholder_fig('Load grids and line intensities', theme=theme), None, None
    if not contour_entries:
        return placeholder_fig(
            'Provide observed intensities (line = value) above', theme=theme), None, None

    sk = plane['slice']
    slice_tokens = state._grid['axis_tokens'][sk]
    if not slice_tokens:
        return placeholder_fig('No slice axis', theme=theme), None, None
    try:
        slice_token = slice_tokens[int(slice_idx)]
    except (IndexError, TypeError, ValueError):
        slice_token = slice_tokens[0]

    lookup = gf.simline_line_lookup(state._simline, idef or SIMLINE_DEFAULT_IDEF)
    names, grids, levels, errors, colors = [], [], [], [], []
    x_plot = y_plot = None
    xdef = ydef = None
    for i, entry in enumerate(contour_entries):
        resolved = lookup.get(entry['name'])
        if resolved is None:
            continue
        species, tidx = resolved
        x_phys, y_phys, Z, xd, yd = build_intensity_slice_grid(
            plane, slice_token, species, idef, tidx,
            interp_config=interp_config, slider_values=slider_values,
        )
        if not np.any(np.isfinite(Z)):
            continue
        if x_plot is None:
            x_plot = _axis_plot_coords(x_phys, xd)
            y_plot = _axis_plot_coords(y_phys, yd)
            xdef, ydef = xd, yd
        names.append(entry['name'])
        grids.append(Z)
        levels.append(float(entry['level']))
        errors.append(float(entry['error']))
        colors.append(INT_CONTOUR_COLORS[i % len(INT_CONTOUR_COLORS)])

    if not names or x_plot is None:
        return placeholder_fig('No matching lines for the given names',
                               theme=theme), None, None

    t = _theme_colors(theme)
    sdef = _param_def(sk)
    slice_disp = _param_token_disp(sdef, slice_token)
    slice_unit = f' {sdef["unit"]}' if sdef['unit'] else ''
    unit = _intensity_unit_label(idef)
    title = (f'{plane["title"]}<br>'
             f'<sup style="font-size:11px">{sdef["name"]} = {slice_disp}{slice_unit}'
             f'  \u2014  spaghetti contours [{unit}]</sup>')

    fig = go.Figure()
    n_drawn = 0
    for name, Z, level, err, color in zip(names, grids, levels, errors, colors):
        label = f'{name}  ({level:g} \u00b1 {err:g})'
        if _add_spaghetti_contour(
            fig, x_plot, y_plot, Z, level, err, color, label,
            show_band=show_error_bands,
        ):
            n_drawn += 1

    chi2_info = None
    if mark_closest and len(grids) >= 2:
        chi2_info = find_nearest_contour_point(
            x_plot, y_plot, grids, levels, errors,
        )
        if chi2_info is not None:
            fig.add_trace(go.Scatter(
                x=[chi2_info['x']], y=[chi2_info['y']],
                mode='markers',
                marker=dict(
                    symbol='star', size=14, color='red',
                    line=dict(width=1.5, color='white'),
                ),
                name=f'\u03c7\u00b2 min ({chi2_info["chi2"]:.3g})',
                showlegend=True,
            ))

    if n_drawn == 0:
        return placeholder_fig('Contours outside grid range for this slice',
                               theme=theme), None, chi2_info

    fig = _apply_square_contour_layout(
        fig, x_plot, y_plot, xdef, ydef, title,
        fixed_size=True, theme=theme, zscale='linear',
    )
    # Legend sits in the reserved right strip (axis domain ends at 0.84),
    # outside the heatmap and still inside this panel.
    fig.update_layout(
        showlegend=True,
        legend=dict(
            orientation='v',
            yanchor='top', y=1.0,
            xanchor='left', x=_COMPACT_CBAR_X,
            bgcolor=t['legend_bg'],
            bordercolor=t['legend_border'],
            borderwidth=1,
            font=ps.legend_font(t['font']),
            tracegroupgap=1,
            itemsizing='constant',
            itemwidth=30,
        ),
    )

    # Create chi2 surface figure
    chi2_fig = None
    if chi2_info is not None and 'chi2_surface' in chi2_info:
        chi2_surface = chi2_info['chi2_surface']
        chi2_title = (f'{plane["title"]} \u2014 \u03c7\u00b2 surface<br>'
                      f'<sup style="font-size:13px">{sdef["name"]} = {slice_disp}{slice_unit}'
                      f'  |  min \u03c7\u00b2 = {chi2_info["chi2"]:.3g}</sup>')

        # Use log scale for better visualization of chi2 variations
        chi2_log = np.log10(np.clip(chi2_surface, 1e-10, None))

        chi2_fig = go.Figure()
        chi2_fig.add_trace(go.Heatmap(
            x=x_plot, y=y_plot, z=chi2_log,
            colorscale='Viridis_r',
            colorbar=_contour_colorbar(
                'log\u2081\u2080(\u03c7\u00b2)', theme=theme, zscale='log',
            ),
            hovertemplate='x: %{x:.3g}<br>y: %{y:.3g}<br>log₁₀(χ²): %{z:.3g}<extra></extra>',
        ))
        # Mark the minimum
        chi2_fig.add_trace(go.Scatter(
            x=[chi2_info['x']], y=[chi2_info['y']],
            mode='markers',
            marker=dict(symbol='star', size=14, color='red',
                        line=dict(width=1.5, color='white')),
            name='\u03c7\u00b2 min',
            showlegend=False,
            hovertemplate=(
                f'χ² min = {chi2_info["chi2"]:.4g}<br>'
                f'x: {chi2_info["x"]:.4g}<br>y: {chi2_info["y"]:.4g}<extra></extra>'
            ),
        ))
        chi2_fig = _apply_square_contour_layout(
            chi2_fig, x_plot, y_plot, xdef, ydef, chi2_title,
            fixed_size=True, theme=theme, zscale='linear',
        )
        chi2_fig.update_layout(showlegend=False)
    
    return fig, chi2_fig, chi2_info


def make_spaghetti_plots(contour_text, idef, slice_indices,
                         interp_config=None, theme='light', slider_values=None,
                         show_error_bands=True, mark_closest=True):
    """Build spaghetti figures for every active slice plane.
    
    Returns
    -------
    spaghetti_figs : list of go.Figure
        Spaghetti contour figures (one per active slice plane).
    chi2_figs : list of go.Figure
        Chi2 surface figures (one per active slice plane).
    chi2_info : dict or None
        Info about the best chi2 minimum across all planes.
    """
    available = gf.list_simline_line_keys(state._simline, idef or SIMLINE_DEFAULT_IDEF) if state._simline else []
    entries = _parse_spaghetti_contour_spec(contour_text, available_keys=available)
    spaghetti_figs = []
    chi2_figs = []
    chi2_first = None
    for i, plane in enumerate(active_slice_planes()):
        if plane.get('active'):
            fig, chi2_fig, chi2_info = fig_spaghetti_plane(
                plane, slice_indices[i], entries, idef,
                interp_config=interp_config, theme=theme,
                slider_values=slider_values,
                show_error_bands=show_error_bands,
                mark_closest=mark_closest,
            )
        else:
            fig = placeholder_fig(theme=theme)
            chi2_fig = placeholder_fig(theme=theme)
            chi2_info = None
        spaghetti_figs.append(fig)
        chi2_figs.append(chi2_fig if chi2_fig else placeholder_fig('Need ≥1 line for χ² surface', theme=theme))
        if chi2_first is None and chi2_info is not None:
            chi2_first = dict(chi2_info)
            # Remove the surface from the summary dict (too large to store)
            chi2_first.pop('chi2_surface', None)
            chi2_first['plane'] = plane.get('title') or plane.get('id')
            chi2_first['n_lines'] = len(entries)
            chi2_first['names'] = [e['name'] for e in entries]
    return tuple(spaghetti_figs), tuple(chi2_figs), chi2_first


def _spaghetti_status_children(chi2_info, theme='light'):
    """Compact status line under the spaghetti controls."""
    t = _theme_colors(theme)
    if not chi2_info:
        return html.Span(
            'Enter at least two matched lines to mark the χ² closest point.',
            style={'fontSize': '12px', 'color': t['muted']},
        )
    names = ', '.join(chi2_info.get('names') or [])
    return html.Span([
        html.Span('χ² intersection  ', style={'fontWeight': '700', 'color': t['heading']}),
        html.Span(
            f'plane={chi2_info.get("plane", "?")}  '
            f'χ²={chi2_info["chi2"]:.4g}  '
            f'χ²/N={chi2_info["relative_chi2"]:.4g}  '
            f'(x,y)_plot=({chi2_info["x"]:.4g}, {chi2_info["y"]:.4g})',
            style={'fontSize': '12px', 'color': t['font']},
        ),
        html.Span(f'   [{names}]',
                  style={'fontSize': '11px', 'color': t['muted'], 'marginLeft': '6px'}),
    ])


def _multi_panel_layout_kw(theme='light', height=420):
    t = _theme_colors(theme)
    return dict(
        paper_bgcolor=t['paper_bg'],
        plot_bgcolor=t['plot_bg'],
        autosize=True,
        width=None,
        height=height,
        margin=dict(l=58, r=56, t=64, b=50),
        font=ps.layout_font(t['font']),
    )


def _subplot_axis_kw(theme='light'):
    t = _theme_colors(theme)
    return dict(showgrid=True, gridcolor=t['grid'], zeroline=False,
                linecolor=t['axis_line'], tickfont=ps.tick_font(t['font']))


def _parse_error_metric(value):
    allowed = {o['value'] for o in ERROR_METRIC_OPTIONS}
    return value if value in allowed else ERROR_METRIC_OPTIONS[0]['value']


def _ie_analysis_config(ny, nx, x_lim, y_lim, method, clip,
                        decimation, error_metric, rel_threshold):
    cfg = _interp_config(ny, nx, x_lim, y_lim, method, clip)
    cfg['decimation_factor'] = _parse_error_decimation(decimation)
    cfg['error_metric'] = _parse_error_metric(error_metric)
    cfg['relative_threshold'] = _parse_error_rel_threshold(rel_threshold)
    return cfg


def fig_interpolation_comparison(result, xdef, ydef, *, title, zscale, color_map,
                                 error_metric, plot_contours, unit_label,
                                 theme='light'):
    """Three-panel original / interpolated / error figure (KoSens ``plot_interpolation_comparison``)."""
    if not result or not np.any(np.isfinite(result['original_linear'])):
        return placeholder_fig('No data for interpolation check', theme=theme)

    x_plot_n = _axis_plot_coords(result['x_native'], xdef)
    y_plot_n = _axis_plot_coords(result['y_native'], ydef)
    x_plot_f = _axis_plot_coords(result['x_fine'], xdef)
    y_plot_f = _axis_plot_coords(result['y_fine'], ydef)

    orig = result['original_linear']
    interp = result['resampled_linear']
    err = result['error_grid']
    stats = result['error_stats']

    if zscale == 'log':
        z0, z0a, z0b = _apply_zscale(orig, 'log')
        z1, z1a, z1b = _apply_zscale(interp, 'log')
        flux_cbar = f'log<sub>10</sub>({unit_label})'
    else:
        z0, z0a, z0b = _apply_zscale(orig, 'linear')
        z1, z1a, z1b = _apply_zscale(interp, 'linear')
        flux_cbar = unit_label

    if error_metric == 'relative':
        err_title = 'Relative error (%)'
        err_cbar = 'Error (%)'
    else:
        err_title = f'Absolute error ({unit_label})'
        err_cbar = f'Error ({unit_label})'

    show_lines = bool(plot_contours and 'contours' in (plot_contours or []))
    t = _theme_colors(theme)
    cmap = _parse_grid_colorscale(color_map)
    contour_kw = _contour_trace_kw(theme, show_lines=show_lines)
    if not show_lines:
        contour_kw['contours'] = dict(coloring='heatmap', showlines=False,
                                      labelfont=dict(color='white', size=9))
        contour_kw['line']['width'] = 0
    flux_z = {}
    if z0a is not None and z1a is not None:
        flux_z = dict(zmin=min(z0a, z1a), zmax=max(z0b, z1b), zauto=False)

    mean_e = stats.get('mean_error', np.nan)
    max_e = stats.get('max_error', np.nan)
    med_e = stats.get('median_error', np.nan)
    stats_note = f'mean={mean_e:.3g}  max={max_e:.3g}  median={med_e:.3g}'

    xlab, ylab = _axis_label_contour(xdef), _axis_label_contour(ydef)
    fig = make_subplots(
        rows=1, cols=3,
        subplot_titles=['Original (native grid)', 'Interpolated (resampled)', err_title],
        horizontal_spacing=0.05,
        column_widths=[1, 1, 1],
    )
    fig.add_trace(go.Contour(
        x=x_plot_n, y=y_plot_n, z=z0, colorscale=cmap,
        colorbar=_subplot_colorbar(flux_cbar, 0.308, theme, zscale),
        **flux_z, **contour_kw), row=1, col=1)
    fig.add_trace(go.Contour(
        x=x_plot_f, y=y_plot_f, z=z1, colorscale=cmap,
        colorbar=_subplot_colorbar(flux_cbar, 0.658, theme, zscale),
        **flux_z, **contour_kw), row=1, col=2)
    fig.add_trace(go.Contour(
        x=x_plot_n, y=y_plot_n, z=err, colorscale=ERROR_PANEL_CMAP,
        colorbar=_subplot_colorbar(err_cbar, 1.006, theme, zscale='linear'),
        connectgaps=False,
        hovertemplate='x=%{x:.3g}<br>y=%{y:.3g}<br>z=%{z:.3g}<extra></extra>',
    ), row=1, col=3)

    axis_kw = _subplot_axis_kw(theme)
    for col in (1, 2, 3):
        xanchor = f'x{col}' if col > 1 else 'x'
        fig.update_xaxes(title_text=xlab, row=1, col=col, **axis_kw)
        fig.update_yaxes(
            title_text=ylab if col == 1 else '',
            scaleanchor=xanchor, scaleratio=1,
            row=1, col=col, **axis_kw,
        )

    fig.update_layout(
        title=dict(text=f'{title}<br><sup style="font-size:11px">{stats_note}</sup>',
                   font=ps.title_font(t['title']), x=0.01, xanchor='left'),
        uirevision=f'interp|{zscale}|{_parse_plot_theme(theme)}',
        **_multi_panel_layout_kw(theme, height=420),
    )
    return fig


def fig_triple_atten_grid(plane, slice_title, Z_ref, Z_atten, x_phys, y_phys,
                          xdef, ydef, zscale, quantity_cbar_title,
                          shift_rtol=X_SHIFT_MATCH_RTOL,
                          shift_scan_direction=X_SHIFT_SCAN_DIRECTION,
                          colorscale=DEFAULT_GRID_COLORMAP, theme='light',
                          line_contours=None, obs_limit=None):
    """Four side-by-side square panels: reference, overlay, horizontal x-shift Δ and vertical R (dex).

    The shift panel carries the per-row median |Δ| as a line on a top axis spanning the
    colour bar (KoSens ``overplot_delta_median``), over the cells of the rankings:
    unmatched cells, and cells below ``obs_limit`` in either grid, count as 0.
    Click its legend entry to hide it.
    """
    ny, nx = Z_ref.shape
    x_mesh = np.broadcast_to(np.asarray(x_phys, dtype=float), (ny, nx)).copy()
    scan_dir = _parse_shift_scan_direction(shift_scan_direction)
    rtol = _parse_shift_rtol(shift_rtol)
    shift = ac.horizontal_intensity_matched_x_shift_dex(
        Z_ref, Z_atten, x_mesh, match_rtol=rtol, scan_direction=scan_dir)

    x_plot = _axis_plot_coords(x_phys, xdef)
    y_plot = _axis_plot_coords(y_phys, ydef)

    with np.errstate(divide='ignore'):
        p0, z0min, z0max = _apply_zscale(Z_ref, zscale)
        p1, z1min, z1max = _apply_zscale(Z_atten, zscale)
    cbar_ref = quantity_cbar_title

    fin3 = shift[np.isfinite(shift)]
    # KoSens: full max|Δ|; a 99th-percentile limit saturated the tail at one colour.
    rmax = float(np.nanmax(np.abs(fin3))) if fin3.size else 0.5
    rmax = max(rmax, 0.02)
    if scan_dir == 'rightward':
        shift_cmap = 'YlOrRd'
        shift_vmin, shift_vmax = 0.0, rmax
    else:
        shift_cmap = 'RdBu_r'
        shift_vmin, shift_vmax = -rmax, rmax

    # R = log10(I_atten / I_ref) at fixed (x, y): the vertical counterpart of the x-shift.
    with np.errstate(divide='ignore', invalid='ignore'):
        r_map = np.where((Z_ref > 0) & (Z_atten > 0), np.log10(Z_atten / Z_ref), np.nan)
    fin_r = r_map[np.isfinite(r_map)]
    r_lim = max(float(np.nanmax(np.abs(fin_r))), 0.02) if fin_r.size else 0.5

    xlab, ylab = _axis_label_contour(xdef), _axis_label_contour(ydef)
    t = _theme_colors(theme)
    cmap = _parse_grid_colorscale(colorscale)
    contour_kw = _contour_trace_kw(theme, show_lines=True)
    contour_kw['contours']['labelfont'] = dict(color='white', size=9)
    contour_kw['line']['width'] = 0.6

    panel = 380
    fig = make_subplots(
        rows=1, cols=4,
        subplot_titles=[
            'Main grid (reference)',
            'Overlay grid (attenuated)',
            'Horizontal x-shift Δ (dex)',
            'Vertical shift R (dex)',
        ],
        horizontal_spacing=0.05,
        column_widths=[1, 1, 1, 1],
    )
    shift_trace_kw = dict(
        zmin=shift_vmin, zmax=shift_vmax,
        **({} if scan_dir == 'rightward' else {'zmid': 0}),
    )
    flux_z = {}
    if z0min is not None and z1min is not None:
        flux_z = dict(zmin=min(z0min, z1min), zmax=max(z0max, z1max), zauto=False)
    fig.add_trace(go.Contour(
        x=x_plot, y=y_plot, z=p0, colorscale=cmap,
        colorbar=_subplot_colorbar(cbar_ref, 0.2185, theme, zscale),
        **flux_z, **contour_kw), row=1, col=1)
    fig.add_trace(go.Contour(
        x=x_plot, y=y_plot, z=p1, colorscale=cmap,
        colorbar=_subplot_colorbar(cbar_ref, 0.4810, theme, zscale),
        **flux_z, **contour_kw), row=1, col=2)
    fig.add_trace(go.Contour(
        x=x_plot, y=y_plot, z=shift, colorscale=shift_cmap,
        colorbar=_subplot_colorbar(_shift_panel_colorbar_title(xdef), 0.7435, theme,
                                   zscale='linear'),
        **shift_trace_kw, **contour_kw), row=1, col=3)
    fig.add_trace(go.Contour(
        x=x_plot, y=y_plot, z=r_map, colorscale='RdBu_r', zmin=-r_lim, zmax=r_lim, zmid=0,
        colorbar=_subplot_colorbar('R = log<sub>10</sub>(I<sub>atten</sub>/I<sub>ref</sub>) [dex]',
                                   1.006, theme, zscale='linear'),
        **contour_kw), row=1, col=4)

    axis_kw = _subplot_axis_kw(theme)
    for col in (1, 2, 3, 4):
        xanchor = f'x{col}' if col > 1 else 'x'
        fig.update_xaxes(title_text=xlab, row=1, col=col, **axis_kw)
        fig.update_yaxes(
            title_text=ylab if col == 1 else '',
            scaleanchor=xanchor, scaleratio=1,
            row=1, col=col, **axis_kw,
        )

    obs = None if obs_limit is None else (Z_ref >= obs_limit) & (Z_atten >= obs_limit)
    d_row, row_ok = ac.row_median_delta(shift, Z_ref, Z_atten, x_mesh, obs)
    if d_row.size:
        fig.add_trace(go.Scatter(
            x=d_row, y=np.asarray(y_plot)[row_ok], xaxis='x5', yaxis='y3',
            mode='lines+markers', name='row median |Δ| (top axis)',
            line=dict(color='cyan', width=3),
            marker=dict(size=7, color='cyan', line=dict(color='black', width=1)),
            hovertemplate='row median |Δ| = %{x:.3f} dex<extra></extra>'))
        fig.update_layout(
            xaxis5=dict(overlaying='x3', anchor='y3', side='top',
                        range=[0.0 if scan_dir == 'rightward' else shift_vmin, shift_vmax],
                        showgrid=False, tickfont=dict(size=10, color=t['font']),
                        title=dict(text='row median |Δ| [dex]', standoff=2,
                                   font=dict(size=10, color=t['font']))),
            showlegend=True,
            legend=dict(orientation='h', x=0.74, xanchor='right', y=-0.16, yanchor='top'))
        for tr in fig.data[:-1]:
            tr.showlegend = False

    layout_kw = _multi_panel_layout_kw(theme, height=panel + 95)
    layout_kw.update(
        margin=dict(l=62, r=80, t=88 if d_row.size else 70, b=78 if d_row.size else 48),
        font=ps.layout_font(t['font']),
        title=dict(text=slice_title, font=ps.title_font(t['title']),
                   x=0.01, xanchor='left'),
        uirevision=f'triple|{zscale}|{_parse_plot_theme(theme)}',
    )
    fig.update_layout(**layout_kw)
    if line_contours:
        # KoSens ``plot_triple_grid_ratio``: the detection line is the 0.5 contour of
        # the joint mask (line detected in both grids), drawn on every panel.
        obs_specs = [c for c in line_contours if str(c.get('label', '')).startswith('obs. limit')]
        others = [c for c in line_contours if c not in obs_specs]
        if obs_specs and obs is not None:
            mask = obs.astype(float)
            spec = {**obs_specs[0], 'level': 0.5}
            for col in (1, 2, 3, 4):
                _add_contour_level_lines(fig, x_plot, y_plot, mask, [spec], row=1, col=col)
            for tr in fig.data[-4:]:
                tr.contours.showlabels = False
        if others:
            _add_contour_level_lines(fig, x_plot, y_plot, p0, others, row=1, col=1)
            _add_contour_level_lines(fig, x_plot, y_plot, p1, others, row=1, col=2)
    return fig


def fig_contour_plane(plane, slice_idx, quantity, zscale,
                      shift_rtol=X_SHIFT_MATCH_RTOL,
                      shift_scan_direction=X_SHIFT_SCAN_DIRECTION,
                      interp_config=None,
                      colorscale=DEFAULT_GRID_COLORMAP, theme='light',
                      slice_grid=None, overlay_grid=None, show_lines=True):
    """Contour plot for one (x, y) slice plane with the third axis on a slider.

    ``slice_grid`` / ``overlay_grid`` are optional precomputed
    ``(x_phys, y_phys, Z, xdef, ydef)`` tuples from
    ``build_slice_grids_for_quantities``.
    """
    if not plane.get('active'):
        return placeholder_fig(theme=theme)
    if not state._grid:
        return placeholder_fig('Load a grid directory', theme=theme)

    sk = plane['slice']
    slice_tokens = state._grid['axis_tokens'][sk]
    if not slice_tokens:
        return placeholder_fig('No slice axis', theme=theme)

    try:
        slice_token = slice_tokens[int(slice_idx)]
    except (IndexError, TypeError, ValueError):
        slice_token = slice_tokens[0]

    sdef = _param_def(sk)
    if slice_grid is not None:
        x_phys, y_phys, Z, xdef, ydef = slice_grid
    else:
        x_phys, y_phys, Z, xdef, ydef = build_slice_grid(
            plane, slice_token, quantity, interp_config=interp_config)

    if not np.any(np.isfinite(Z)):
        return placeholder_fig('No model points for this slice', theme=theme)

    slice_disp = _param_token_disp(sdef, slice_token)
    unit = f' {sdef["unit"]}' if sdef['unit'] else ''
    qlabel = _quantity_label(quantity)
    slice_title = (f'{plane["title"]}<br>'
                   f'<sup style="font-size:11px">{sdef["name"]} = {slice_disp}{unit}</sup>')

    if zscale == 'log':
        cbar_title = f'log<sub>10</sub>({qlabel})'
    else:
        cbar_title = qlabel

    cmap = _parse_grid_colorscale(colorscale)
    Z_ov = None
    if overlay_grid is not None:
        _, _, Z_ov, _, _ = overlay_grid
    elif state._overlay and slice_grid is None:
        _, _, Z_ov, _, _ = build_overlay_slice_grid(
            plane, slice_token, quantity, interp_config=interp_config)
    if Z_ov is not None and np.any(np.isfinite(Z_ov)):
        return _apply_subject_box(fig_triple_atten_grid(
            plane, slice_title, Z, Z_ov, x_phys, y_phys, xdef, ydef, zscale, cbar_title,
            shift_rtol=shift_rtol, shift_scan_direction=shift_scan_direction,
            colorscale=cmap, theme=theme), qlabel, theme)

    Zplot, zmin, zmax = _apply_zscale(Z, zscale)

    x_plot = _axis_plot_coords(x_phys, xdef)
    y_plot = _axis_plot_coords(y_phys, ydef)

    trace_kw = _contour_trace_kw(theme, show_lines=show_lines)
    if zmin is not None:
        trace_kw = {**trace_kw, 'zmin': zmin, 'zmax': zmax, 'zauto': False}
    fig = go.Figure(go.Contour(
        x=x_plot, y=y_plot, z=Zplot,
        colorscale=cmap,
        colorbar=_contour_colorbar(cbar_title, theme=theme, zscale=zscale),
        **trace_kw,
    ))
    _apply_square_contour_layout(
        fig, x_plot, y_plot, xdef, ydef, slice_title,
        fixed_size=True, theme=theme, zscale=zscale,
    )
    return _apply_subject_box(fig, qlabel, theme)


def make_contour_plots(quantity, zscale, slice_indices,
                       shift_rtol=X_SHIFT_MATCH_RTOL,
                       shift_scan_direction=X_SHIFT_SCAN_DIRECTION,
                       interp_config=None,
                       colorscale=DEFAULT_GRID_COLORMAP, theme='light'):
    """Return one contour figure per active slice-plane slot.

    ``quantity`` may be a single value or a list; the first entry is plotted
    on the primary three panels.
    """
    qty = _first_str(quantity)
    if not qty:
        return tuple(placeholder_fig('Load a grid and pick a quantity', theme=theme)
                     for _ in SLICE_PLANES)
    return tuple(
        fig_contour_plane(plane, slice_indices[i], qty, zscale,
                          shift_rtol=shift_rtol, shift_scan_direction=shift_scan_direction,
                          interp_config=interp_config,
                          colorscale=colorscale, theme=theme)
        if plane.get('active') else placeholder_fig(theme=theme)
        for i, plane in enumerate(active_slice_planes())
    )


def fig_intensity_contour_plane(plane, slice_idx, species, idef, transition_idx, zscale,
                                shift_rtol=X_SHIFT_MATCH_RTOL,
                                shift_scan_direction=X_SHIFT_SCAN_DIRECTION,
                                interp_config=None,
                                colorscale=DEFAULT_GRID_COLORMAP, theme='light',
                                slider_values=None,
                                line_contours=None):
    """Contour plot of SIMLINE intensity on one parameter slice plane."""
    if not plane.get('active'):
        return placeholder_fig(theme=theme)
    if not state._grid:
        return placeholder_fig('Load a grid or line intensities', theme=theme)
    if not state._simline:
        return placeholder_fig('Load line intensities on the Load tab', theme=theme)

    sk = plane['slice']
    slice_tokens = state._grid['axis_tokens'][sk]
    if not slice_tokens:
        return placeholder_fig('No slice axis', theme=theme)

    try:
        slice_token = slice_tokens[int(slice_idx)]
    except (IndexError, TypeError, ValueError):
        slice_token = slice_tokens[0]

    sdef = _param_def(sk)
    x_phys, y_phys, Z, xdef, ydef = build_intensity_slice_grid(
        plane, slice_token, species, idef, transition_idx, interp_config=interp_config,
        slider_values=slider_values)

    if not np.any(np.isfinite(Z)):
        return placeholder_fig('No line-intensity data for this slice', theme=theme)

    unit = _intensity_unit_label(idef)
    sp_html = format_species_html(species)
    trans_rows = _simline_transition_options(species, idef)
    try:
        tidx = int(transition_idx)
        tlabel = trans_rows[tidx]['label'] if 0 <= tidx < len(trans_rows) else str(transition_idx)
    except (TypeError, ValueError, IndexError):
        tlabel = str(transition_idx)

    if idef == 'tau':
        cbar_title = f'log<sub>10</sub>(\u03c4)' if zscale == 'log' else '\u03c4'
    elif zscale == 'log':
        cbar_title = f'log<sub>10</sub>(I) [{unit}]'
    else:
        cbar_title = f'I [{unit}]'

    slice_disp = _param_token_disp(sdef, slice_token)
    slice_unit = f' {sdef["unit"]}' if sdef['unit'] else ''
    slice_title = (f'{plane["title"]}<br>'
                   f'<sup style="font-size:11px">{sdef["name"]} = {slice_disp}{slice_unit}</sup>')
    subject = f'{sp_html} {tlabel}'.strip()

    cmap = _parse_grid_colorscale(colorscale)
    if state._simline_overlay:
        _, _, Z_ov, _, _ = build_intensity_slice_grid(
            plane, slice_token, species, idef, transition_idx, overlay=True,
            interp_config=interp_config, slider_values=slider_values)
        if np.any(np.isfinite(Z_ov)):
            return _apply_subject_box(fig_triple_atten_grid(
                plane, slice_title, Z, Z_ov, x_phys, y_phys, xdef, ydef, zscale, cbar_title,
                shift_rtol=shift_rtol, shift_scan_direction=shift_scan_direction,
                colorscale=cmap, theme=theme, line_contours=line_contours,
                obs_limit=INT_OBS_BOUNDARY_JTEMP if idef == 'jtemp' else None),
                subject, theme)

    Zplot, zmin, zmax = _apply_zscale(Z, zscale)

    x_plot = _axis_plot_coords(x_phys, xdef)
    y_plot = _axis_plot_coords(y_phys, ydef)

    trace_kw = _contour_trace_kw(theme, show_lines=True)
    if zmin is not None:
        trace_kw = {**trace_kw, 'zmin': zmin, 'zmax': zmax, 'zauto': False}
    fig = go.Figure(go.Contour(
        x=x_plot, y=y_plot, z=Zplot,
        colorscale=cmap,
        colorbar=_contour_colorbar(cbar_title, theme=theme, zscale=zscale),
        **trace_kw,
    ))
    if line_contours:
        _add_contour_level_lines(fig, x_plot, y_plot, Zplot, line_contours)
    _apply_square_contour_layout(
        fig, x_plot, y_plot, xdef, ydef, slice_title,
        fixed_size=True, theme=theme, zscale=zscale,
    )
    return _apply_subject_box(fig, subject, theme)


def make_intensity_contour_plots(species, idef, transition_idx, zscale, slice_indices,
                                 shift_rtol=X_SHIFT_MATCH_RTOL,
                                 shift_scan_direction=X_SHIFT_SCAN_DIRECTION,
                                 interp_config=None,
                                 colorscale=DEFAULT_GRID_COLORMAP, theme='light',
                                 slider_values=None,
                                 show_obs_boundary=True,
                                 extra_contour_levels=None,
                                 extra_contour_color='black'):
    """Return one SIMLINE intensity contour per active slice plane.

    ``species`` / ``transition_idx`` may be lists; the first valid
    (species, transition) pair is drawn on the primary three panels.
    """
    combos = _intensity_map_combos(species, transition_idx, idef)
    if not combos:
        return tuple(placeholder_fig('Load grids and pick species / transition',
                                     theme=theme)
                     for _ in SLICE_PLANES)
    species, tidx = combos[0]
    idef = idef or SIMLINE_DEFAULT_IDEF
    line_contours = _build_intensity_line_contours(
        idef, zscale or 'log', show_obs_boundary,
        extra_contour_levels, extra_contour_color,
    )
    return tuple(
        fig_intensity_contour_plane(
            plane, slice_indices[i], species, idef, tidx, zscale,
            shift_rtol=shift_rtol, shift_scan_direction=shift_scan_direction,
            interp_config=interp_config,
            colorscale=colorscale, theme=theme,
            slider_values=slider_values,
            line_contours=line_contours)
        if plane.get('active') else placeholder_fig(theme=theme)
        for i, plane in enumerate(active_slice_planes())
    )


def fig_grid_rgb_plane(plane, slice_idx, species_trio, transition_flags,
                       interp_config=None, theme='light', conv_factors=None,
                       extra_species=None):
    """RGB abundance dominance map for one grid slice plane.

    ``extra_species`` (e.g. JCO) are unscaled further channels in
    ``RGB_EXTRA_COLORS`` that join the fractional total.
    """
    if not plane.get('active'):
        return placeholder_fig(theme=theme)
    if not state._grid or not _grid_has_hdf5():
        return placeholder_fig('Load an HDF5 grid for abundance RGB maps', theme=theme)
    species_trio = list(species_trio or [])
    if len(species_trio) < 3 or any(not s for s in species_trio[:3]):
        return placeholder_fig('Select three species for the RGB channels', theme=theme)
    cfs = _parse_rgb_conv_factors(*(conv_factors or []))

    slice_token = _slice_token_from_index(plane, slice_idx)
    if slice_token is None:
        return placeholder_fig('No slice axis', theme=theme)

    extras = [sp for sp in dict.fromkeys(extra_species or [])
              if sp and sp not in species_trio[:3]][:len(RGB_EXTRA_COLORS)]
    channels = species_trio[:3] + extras
    grids = []
    x_phys = y_phys = xdef = ydef = None
    for sp in channels:
        x_phys, y_phys, Z, xdef, ydef = build_slice_grid(
            plane, slice_token, f'species:{sp}', interp_config=interp_config)
        grids.append(Z)
    if not any(np.any(np.isfinite(g)) for g in grids):
        return placeholder_fig('No abundance data for this RGB slice', theme=theme)

    labels = [format_species_html(sp) for sp in channels]
    subtitle = ' / '.join(labels)
    transitions = _grid_rgb_transition_layers(
        plane, slice_token, transition_flags, interp_config,
        species_trio=species_trio[:3], conv_factors=cfs)
    x_plot = _axis_plot_coords(x_phys, xdef)
    y_plot = _axis_plot_coords(y_phys, ydef)
    title = _rgb_slice_title(plane, slice_token)
    fig = rgb_phase.build_rgb_figure(
        grids, x_plot, y_plot,
        xlabel=_axis_label_contour(xdef),
        ylabel=_axis_label_contour(ydef),
        title=title,
        channel_labels=labels,
        colors=tuple(rgb_phase.DEFAULT_RGB_COLORS) + RGB_EXTRA_COLORS[:len(extras)],
        transitions=transitions,
        theme_colors=_theme_colors(theme),
        conv_factors=list(cfs) + [1.0] * len(extras),
        width=COMPACT_FIG_WIDTH,
        height=COMPACT_FIG_HEIGHT,
    )
    xr = list(fig.layout.xaxis.range) if fig.layout.xaxis.range else None
    yr = list(fig.layout.yaxis.range) if fig.layout.yaxis.range else None
    fig.update_layout(**_compact_slice_layout_kw(
        title, _axis_label_contour(xdef), _axis_label_contour(ydef),
        theme=theme, uirevision=f'rgb|{_parse_plot_theme(theme)}',
        x_range=xr, y_range=yr, showgrid=False,
    ))
    return _apply_subject_box(fig, subtitle, theme)


def fig_intensity_rgb_plane(plane, slice_idx, line_keys, idef, transition_flags,
                            interp_config=None, theme='light', slider_values=None,
                            conv_factors=None):
    """RGB line-intensity dominance map for one SIMLINE slice plane."""
    if not plane.get('active'):
        return placeholder_fig(theme=theme)
    if not state._grid or not state._simline:
        return placeholder_fig('Load a grid and line intensities', theme=theme)
    line_keys = list(line_keys or [])
    if len(line_keys) < 3 or any(not k for k in line_keys[:3]):
        return placeholder_fig('Select three lines for the RGB channels', theme=theme)
    idef = idef or SIMLINE_DEFAULT_IDEF
    cfs = _parse_rgb_conv_factors(*(conv_factors or []))

    slice_token = _slice_token_from_index(plane, slice_idx)
    if slice_token is None:
        return placeholder_fig('No slice axis', theme=theme)

    grids = []
    x_phys = y_phys = xdef = ydef = None
    labels = []
    for key in line_keys[:3]:
        resolved = _resolve_simline_line(key, idef)
        if not resolved:
            return placeholder_fig(f'Unknown line: {key}', theme=theme)
        sp, tidx = resolved
        x_phys, y_phys, Z, xdef, ydef = build_intensity_slice_grid(
            plane, slice_token, sp, idef, tidx,
            interp_config=interp_config, slider_values=slider_values)
        grids.append(Z)
        labels.append(key)
    if not any(np.any(np.isfinite(g)) for g in grids):
        return placeholder_fig('No line-intensity data for this RGB slice', theme=theme)

    transitions = _intensity_rgb_transition_layers(
        plane, slice_token, transition_flags, idef, line_keys[:3],
        interp_config, slider_values, conv_factors=cfs)
    x_plot = _axis_plot_coords(x_phys, xdef)
    y_plot = _axis_plot_coords(y_phys, ydef)
    subtitle = ' / '.join(labels)
    title = _rgb_slice_title(plane, slice_token)
    fig = rgb_phase.build_rgb_figure(
        grids, x_plot, y_plot,
        xlabel=_axis_label_contour(xdef),
        ylabel=_axis_label_contour(ydef),
        title=title,
        channel_labels=labels,
        transitions=transitions,
        theme_colors=_theme_colors(theme),
        conv_factors=cfs,
        width=COMPACT_FIG_WIDTH,
        height=COMPACT_FIG_HEIGHT,
    )
    xr = list(fig.layout.xaxis.range) if fig.layout.xaxis.range else None
    yr = list(fig.layout.yaxis.range) if fig.layout.yaxis.range else None
    fig.update_layout(**_compact_slice_layout_kw(
        title, _axis_label_contour(xdef), _axis_label_contour(ydef),
        theme=theme, uirevision=f'rgb-int|{_parse_plot_theme(theme)}',
        x_range=xr, y_range=yr, showgrid=False,
    ))
    return _apply_subject_box(fig, subtitle, theme)


def make_grid_rgb_plots(species_trio, transition_flags, slice_indices,
                        interp_config=None, theme='light', conv_factors=None,
                        extra_species=None):
    return tuple(
        fig_grid_rgb_plane(
            plane, slice_indices[i], species_trio, transition_flags,
            interp_config=interp_config, theme=theme, conv_factors=conv_factors,
            extra_species=extra_species)
        if plane.get('active') else placeholder_fig(theme=theme)
        for i, plane in enumerate(active_slice_planes())
    )


def make_intensity_rgb_plots(line_keys, idef, transition_flags, slice_indices,
                             interp_config=None, theme='light', slider_values=None,
                             conv_factors=None):
    return tuple(
        fig_intensity_rgb_plane(
            plane, slice_indices[i], line_keys, idef, transition_flags,
            interp_config=interp_config, theme=theme, slider_values=slider_values,
            conv_factors=conv_factors)
        if plane.get('active') else placeholder_fig(theme=theme)
        for i, plane in enumerate(active_slice_planes())
    )
