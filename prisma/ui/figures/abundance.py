"""Abundance PDF figure (2-D histogram of abundance vs ζ/n)."""
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from prisma import plot_style as ps
from prisma import state
from prisma.constants import _PARAM_IDX, N_PARAMS
from prisma.core.axes import _theme_colors
from prisma.core.grid_access import _tokens_from_values
from prisma.core.profiles import get_model
from prisma.core.parallel_load import preload_models
from prisma.core.grid_stats import _empty_panel_note
from prisma.core.abundance_pdf import (
    _abundance_xy, _apdf_split_title, _apdf_split_value, _APDF_X, _apdf_x_raw, _APDF_YLABEL,
    _binned_profile, _col_dens_profile_from_file
)
from prisma.ui.figures.base import _g3d_axes, placeholder_fig
from prisma.ui.figures.grid_trends import _apply_crir_layout


def _abundance_pdf_collect(values, species, dens_choice, xvar='zeta_n', split_key='crir'):
    """Collect per-model (split value, x, y) points over the grid.

    Models are pooled over the three grid axes of ``_g3d_axes()`` (n_H, χ, ζ
    when all vary); every other parameter is fixed to the current sliders.
    The split value is log10 of the model's ``split_key`` parameter (for ζ the
    surface value of the ζ_H profile, as KoSens), or ``None`` for no split.
    Returns a list of ``(split_value, x_arr, y_arr)``.
    """
    if not (state._grid and state._grid.get('has_hdf5')):
        return None
    base = _tokens_from_values(values)
    if base is None:
        return None
    pooled = {_PARAM_IDX[k] for k in _g3d_axes()}
    fixed = [(i, base[i]) for i in range(N_PARAMS) if i not in pooled]
    log_x = _APDF_X.get(xvar, _APDF_X['zeta_n'])[1]
    sp_idx = state._grid.get('species_idx', {}).get(species)
    out = []
    preload_models(p for t, p in state._grid['files'].items()
                   if not any(t[i] != tok for i, tok in fixed))
    for tokens, path in state._grid['files'].items():
        if any(tokens[i] != tok for i, tok in fixed):
            continue
        model = get_model(path)
        if model is None:
            continue
        x_raw = _apdf_x_raw(model, xvar)
        if x_raw is None:
            continue
        if dens_choice == 'column':
            y_arr = _col_dens_profile_from_file(path, species)
            if y_arr is None:
                continue
        else:
            arr = model.get('rel' if dens_choice == 'rel' else 'dens')
            if arr is None or getattr(arr, 'ndim', 0) != 2 or sp_idx is None \
                    or sp_idx >= arr.shape[1]:
                continue
            y_arr = arr[:, sp_idx]
        x, y = _abundance_xy(x_raw, y_arr, log_x=log_x)
        if x.size == 0:
            continue
        out.append((_apdf_split_value(model, tokens, split_key), x, y))
    return out


def _add_abundance_hist2d(fig, row, col, xs, ys, n_bins, log_color, show_cbar):
    if xs.size == 0:
        _empty_panel_note(fig, row, col, 'No data')
        return
    try:
        nb = int(n_bins)
    except (TypeError, ValueError):
        nb = 100
    nb = max(5, min(nb, 400))
    hist, xe, ye = np.histogram2d(xs, ys, bins=nb)
    z = hist.T
    z = np.where(z >= 1, z, np.nan)
    if log_color:
        z = np.log10(z)
    xc = 0.5 * (xe[:-1] + xe[1:])
    yc = 0.5 * (ye[:-1] + ye[1:])
    fig.add_trace(go.Heatmap(
        x=xc, y=yc, z=z, colorscale='Viridis', showscale=show_cbar,
        colorbar=(dict(title='log\u2081\u2080 counts' if log_color else 'counts')
                  if show_cbar else None),
        hovertemplate='\u03B6/n_H=%{x:.2f}<br>abund=%{y:.2f}<br>%{z:.2f}<extra></extra>'),
        row=row, col=col)


def fig_abundance_pdf(values, species, dens_choice='rel', n_bins=100,
                      split_key='crir', log_color=True, overplot_average=False,
                      theme='light', xvar='zeta_n'):
    """2D histogram of species abundance vs a per-depth x (default ζ_H/n_H, KoSens PDF).

    ``split_key``: grid parameter giving one panel per value, or ``'none'``.
    """
    xvar = xvar if xvar in _APDF_X else 'zeta_n'
    split_key = split_key if split_key in _PARAM_IDX else None
    models = _abundance_pdf_collect(values, species, dens_choice, xvar=xvar,
                                    split_key=split_key)
    if not models:
        return placeholder_fig(f'No abundance data for {species}', theme=theme)
    ylabel = _APDF_YLABEL.get(dens_choice, 'log abundance')
    xlabel = _APDF_X[xvar][0]
    if split_key:
        groups = {}
        for log_cr, x, y in models:
            if log_cr is None:
                continue
            groups.setdefault(log_cr, []).append((x, y))
        crs = sorted(groups.keys())
        if not crs:
            return placeholder_fig(f'No split values for {species}', theme=theme)
        n_cols = min(3, len(crs))
        n_rows = (len(crs) + n_cols - 1) // n_cols
        titles = [_apdf_split_title(split_key, c) for c in crs]
        fig = make_subplots(rows=n_rows, cols=n_cols, subplot_titles=titles,
                            horizontal_spacing=0.09, vertical_spacing=0.14)
        for gi, cr in enumerate(crs):
            r, c = gi // n_cols + 1, gi % n_cols + 1
            xs = np.concatenate([a for a, _ in groups[cr]])
            ys = np.concatenate([b for _, b in groups[cr]])
            _add_abundance_hist2d(fig, r, c, xs, ys, n_bins, log_color,
                                  show_cbar=(gi == 0))
            if overplot_average:
                bx, by = _binned_profile(xs, ys)
                if bx.size:
                    fig.add_trace(go.Scatter(x=bx, y=by, mode='lines',
                                  line=dict(color='#ff2d2d', width=2),
                                  name='Binned average',
                                  showlegend=(gi == 0)), row=r, col=c)
            fig.update_xaxes(title_text=xlabel, row=r, col=c)
            fig.update_yaxes(title_text=ylabel, row=r, col=c)
        height = 380 * n_rows
    else:
        xs = np.concatenate([x for _, x, _ in models])
        ys = np.concatenate([y for _, _, y in models])
        fig = make_subplots(rows=1, cols=1)
        _add_abundance_hist2d(fig, 1, 1, xs, ys, n_bins, log_color, show_cbar=True)
        if overplot_average:
            bx, by = _binned_profile(xs, ys)
            if bx.size:
                fig.add_trace(go.Scatter(x=bx, y=by, mode='lines',
                              line=dict(color='#ff2d2d', width=2),
                              name='Binned average'), row=1, col=1)
        fig.update_xaxes(title_text=xlabel, row=1, col=1)
        fig.update_yaxes(title_text=ylabel, row=1, col=1)
        height = 440
    _apply_crir_layout(fig, theme, height=height, legends='none',
                       title=f'Abundance PDF \u2014 {species}')
    if overplot_average:
        t = _theme_colors(theme)
        fig.update_layout(showlegend=True, legend=dict(
            bgcolor=t['legend_bg'], borderwidth=1, bordercolor=t['legend_border'],
            font=ps.legend_font(t['font']), orientation='h',
            xref='paper', x=0.5, xanchor='center',
            yref='paper', y=1.08, yanchor='bottom'))
    return fig
