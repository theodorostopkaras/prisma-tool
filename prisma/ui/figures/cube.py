"""Cube viewer figures and stats tables."""
import os

import numpy as np
import dash
from dash import html
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from prisma.core import obs_spectrum_fits as osf
from prisma.core import cube_viewer as cv
from prisma.core import line_catalog as lc
from prisma import plot_style as ps
from prisma.constants import (
    _CV_COL_HEIGHT, _CV_PPV_HEIGHT, _CV_SPEC_HEIGHT, DEFAULT_CUBE_MAP_METRIC, DEFAULT_GRID_COLORMAP
)
from prisma.core.axes import _theme_colors
from prisma.core.spectra import _obs_fit_val_err
from prisma.core.cube_helpers import (
    _CV_CHMAP_COLS, _CV_CHMAP_ROW_PX, _cv_float, _cv_identify_window_lines, _cv_map_metric,
    _cv_row_selection, _cv_spec_mode, _cv_velocity_window, _fit_guess_values, _fmt_cv, _GUESS_KEYS,
    _is_auto_box
)
from prisma.core.slice_grids import _apply_zscale, _load_cv_cube
from prisma.ui.figures.base import _axis_style, _base_layout, placeholder_fig
from prisma.ui.figures.slices import _contour_colorbar


_CV_CHANNEL_METRICS = ('channel', 'chan', 'plane')


def _cv_map2d(cube, metric_l, v_low, v_high, channel_index):
    """2-D map of one cube: a channel plane or a collapsed moment / peak map."""
    if metric_l in _CV_CHANNEL_METRICS:
        return cv.channel_map(cube, channel_index)
    lo, hi = _cv_velocity_window(v_low, v_high)
    return cv.collapse_map(cube, lo, hi, metric=metric_l or DEFAULT_CUBE_MAP_METRIC)


def _cv_overlay_channel(cube, ocube, channel_index):
    """Channel of ``ocube`` at the main cube's channel velocity; None if outside its band."""
    v0 = float(cube.velocity_kms[cv.clamp_channel(cube, channel_index)])
    ov = np.asarray(ocube.velocity_kms, float)
    if not np.isfinite(v0) or not (np.nanmin(ov) <= v0 <= np.nanmax(ov)):
        return None
    return int(np.nanargmin(np.abs(ov - v0)))


def _cv_panel_grid(n):
    """(rows, cols) for ``n`` maps in the tall map column: rows first."""
    rows = int(np.ceil(np.sqrt(n)))
    return rows, int(np.ceil(n / rows))


def fig_cube_map(path, hdu, metric, v_low, v_high, colorscale, zscale,
                 selection=None, spec_mode='pixel', theme='light',
                 channel_index=None, overlays=None):
    """Spatial map of a CLASS table or image cube, with selection overlay.

    ``overlays``: extra cube paths shown as extra panels in the same box, each in
    the main cube's sky frame (``cv.sky_shift_arcmin``) with its own colour scale.
    Clicks / lassos on any panel select the main-cube pixel at that sky position;
    region outlines are repeated (read-only) on every panel.
    """
    cube, err = _load_cv_cube(path, hdu)
    if cube is None:
        return placeholder_fig(err, theme=theme)
    metric_l = _cv_map_metric(metric)
    try:
        map2d = _cv_map2d(cube, metric_l, v_low, v_high, channel_index)
    except Exception as exc:
        return placeholder_fig(str(exc), theme=theme)

    t = _theme_colors(theme)
    unit = cube.intensity_unit or 'K'
    if metric_l in _CV_CHANNEL_METRICS:
        z_label = f'I ({unit})'
        z_hover = f'I = %{{z:.4g}} {unit}'
    elif metric_l == 'peak':
        z_label = f'Peak T ({unit})'
        z_hover = f'T<sub>peak</sub> = %{{z:.4g}} {unit}'
    else:
        z_label = '∫T dv (K km/s)'
        z_hover = '∫T dv = %{z:.4g} K km/s'
    cbar_zscale = zscale or 'linear'
    if zscale == 'log':
        z_label = f'log<sub>10</sub> {z_label}'
        z_hover = 'log<sub>10</sub> = %{z:.4g}'
        cbar_zscale = 'log'

    # panels: (label, x axis, y axis, map, customdata); overlays carry no customdata
    # so a click there falls back to x/y → nearest main-cube cell (same sky).
    panels = [(cube.species_label or os.path.basename(cube.path),
               cube.ra_axis_arcmin, cube.dec_axis_arcmin, map2d,
               cv.customdata_stack(cube))]
    for opath in [p for p in (overlays or []) if p and p != cube.path]:
        name = os.path.basename(opath)
        ocube, oerr = _load_cv_cube(opath, cv.default_hdu_index(opath))
        if ocube is None:
            panels.append((f'{name}: {oerr}', None, None, None, None))
            continue
        name = ocube.species_label or name
        ich = channel_index
        if metric_l in _CV_CHANNEL_METRICS:
            ich = _cv_overlay_channel(cube, ocube, channel_index)
            if ich is None:
                panels.append((f'{name}: channel velocity outside its band',
                               None, None, None, None))
                continue
        try:
            omap = _cv_map2d(ocube, metric_l, v_low, v_high, ich)
        except Exception as exc:
            panels.append((f'{name}: {exc}', None, None, None, None))
            continue
        dra, ddec = cv.sky_shift_arcmin(cube, ocube)
        panels.append((name, ocube.ra_axis_arcmin + dra, ocube.dec_axis_arcmin + ddec,
                       omap, None))

    n = len(panels)
    nr, nc = _cv_panel_grid(n)
    fig = make_subplots(
        rows=nr, cols=nc,
        subplot_titles=[p[0] for p in panels] if n > 1 else None,
        horizontal_spacing=0.2 if nc > 1 else 0.02,
        vertical_spacing=0.12 if nr > 1 else 0.02,
    )
    ax_style = {k: v for k, v in _axis_style(theme).items()
                if k not in ('exponentformat', 'showexponent')}
    for k, (label, xa, ya, z, custom) in enumerate(panels, start=1):
        r, c = (k - 1) // nc + 1, (k - 1) % nc + 1
        sfx = '' if k == 1 else str(k)
        fig.update_xaxes(row=r, col=c, **ax_style, autorange='reversed',
                         scaleanchor=f'y{sfx}', scaleratio=1, constrain='domain',
                         exponentformat='none', showexponent='none',
                         title=dict(text='ΔRA (arcmin)' if r == nr else '',
                                    font=ps.axis_title_font()))
        fig.update_yaxes(row=r, col=c, **ax_style, exponentformat='none',
                         showexponent='none',
                         title=dict(text='ΔDec (arcmin)' if c == 1 else '',
                                    font=ps.axis_title_font()))
        if z is None:
            continue
        zplot, zmin, zmax = _apply_zscale(z, zscale or 'linear')
        cbar = _contour_colorbar(z_label if n == 1 else '', theme=theme,
                                 zscale=cbar_zscale, compact=False)
        if n > 1:  # one colour scale per panel, against its right edge
            xd = fig.layout[f'xaxis{sfx}'].domain
            yd = fig.layout[f'yaxis{sfx}'].domain
            cbar.update(x=xd[1] + 0.01, y=0.5 * (yd[0] + yd[1]),
                        len=yd[1] - yd[0], thickness=10)
        heat_kw = dict(
            x=xa, y=ya, z=zplot,
            colorscale=colorscale or DEFAULT_GRID_COLORMAP,
            colorbar=cbar,
            hoverongaps=False,
            name=label,
            hovertemplate=(
                (f'{label}<br>' if n > 1 else '')
                + 'ΔRA = %{x:.3f}′<br>ΔDec = %{y:.3f}′<br>' + z_hover
                + ('<br>row = %{customdata[0]}' if custom is not None else '')
                + '<extra></extra>'
            ),
        )
        if custom is not None:
            heat_kw['customdata'] = custom
        if zmin is not None:
            heat_kw.update(zmin=zmin, zmax=zmax, zauto=False)
        fig.add_trace(go.Heatmap(**heat_kw), row=r, col=c)

    rows = _cv_row_selection(cube, selection, spec_mode)
    shapes = []
    for i, sh in enumerate((selection or {}).get('shapes') or []):
        line = {**(sh.get('line') or {}), 'color': cv.region_color(i), 'width': 2}
        shapes.append({**sh, 'xref': 'x', 'yref': 'y', 'editable': True, 'line': line})
    # read-only copies on the overlay panels; ``cv.apply_relayout_shapes`` drops them
    copies = [{**sh, 'xref': f'x{k}', 'yref': f'y{k}', 'editable': False,
               'name': cv.SHAPE_COPY_NAME}
              for k in range(2, n + 1) for sh in shapes]
    # Whole-map mean uses every filled cell — skip the X overlay (it would cover the map);
    # region masks show their outline instead of per-pixel markers.
    if (rows and not shapes and _cv_spec_mode(spec_mode) != 'mean'
            and len(rows) < cube.n_spectra):
        for k in range(1, n + 1):
            fig.add_trace(go.Scatter(
                x=cube.ra_off_deg[rows] * 60.0,
                y=cube.dec_off_deg[rows] * 60.0,
                mode='markers',
                marker=dict(
                    symbol='x',
                    size=12 if len(rows) == 1 else 8,
                    color='#f8fafc',
                    line=dict(color='#ef4444', width=1.6),
                ),
                name='selection',
                hoverinfo='skip',
            ), row=(k - 1) // nc + 1, col=(k - 1) % nc + 1)

    n_fill = cube.n_spectra
    n_tot = cube.ny * cube.nx
    title = (f'{cube.species_label}'
             f'  ·  {n_fill}/{n_tot} cells'
             f'  ·  {cube.grid_step_arcsec:.3g}″ grid')
    if n > 1:
        title = f'{n} maps  ·  {z_label}'
    if metric_l in _CV_CHANNEL_METRICS:
        title = f'{title}  ·  {cv.channel_label(cube, channel_index)}'
    fig.update_annotations(font=ps.axis_title_font())
    fig.update_layout(**{
        **_base_layout(theme),
        'height': _CV_COL_HEIGHT,
        'margin': dict(l=70, r=90 if n == 1 else 60, t=58 if n == 1 else 78, b=58),
        'title': dict(text=title, font=ps.title_font(t['title']),
                      x=0.02, xanchor='left'),
        'dragmode': 'zoom',
        'clickmode': 'event+select',
        'uirevision': f'cv-map|{cube.path}|{n}',
        'showlegend': False,
        'shapes': shapes + copies,
        'newshape': dict(line=dict(color='#22c55e', width=2),
                         fillcolor='rgba(34,197,94,0.08)'),
    })
    return fig


def fig_cube_channel_maps(path, hdu, v_start, v_end, bin_kms, colorscale, zscale,
                          theme='light'):
    """Grid of velocity channel maps (∫T dv per velocity bin), one shared colour scale."""
    cube, err = _load_cv_cube(path, hdu)
    if cube is None:
        return placeholder_fig(err, theme=theme)
    if cube.nchan < 2:
        return placeholder_fig('Channel maps need a cube with velocity channels', theme=theme)
    if v_start is None or v_end is None:
        return placeholder_fig('Enter a velocity range for the channel maps', theme=theme)
    try:
        panels = cv.channel_maps(cube, v_start, v_end,
                                 float(bin_kms) if bin_kms not in (None, '') else None)
    except Exception as exc:
        return placeholder_fig(str(exc), theme=theme)
    if not panels:
        v = cube.velocity_kms
        return placeholder_fig(
            f'No channels in {v_start}–{v_end} km/s '
            f'(cube covers {np.nanmin(v):.3g}–{np.nanmax(v):.3g} km/s)', theme=theme)

    t = _theme_colors(theme)
    stack, zmin, zmax = _apply_zscale(np.stack([m for _, _, m in panels]), zscale or 'linear')
    z_label = '∫T dv (K km/s)'
    if zscale == 'log':
        z_label = f'log<sub>10</sub> {z_label}'
    n = len(panels)
    ncols = min(n, _CV_CHMAP_COLS)
    nrows = -(-n // ncols)
    fig = make_subplots(rows=nrows, cols=ncols,
                        horizontal_spacing=0.012, vertical_spacing=0.03)
    ra, dec = cube.ra_axis_arcmin, cube.dec_axis_arcmin
    step_ra = abs(ra[1] - ra[0]) / 2 if ra.size > 1 else 0.5
    step_dec = abs(dec[1] - dec[0]) / 2 if dec.size > 1 else 0.5
    x_rng = [float(np.nanmax(ra)) + step_ra, float(np.nanmin(ra)) - step_ra]  # RA reversed
    y_rng = [float(np.nanmin(dec)) - step_dec, float(np.nanmax(dec)) + step_dec]
    ax = {k: v for k, v in _axis_style(theme).items()
          if k not in ('exponentformat', 'showexponent', 'showgrid')}
    for k, ((a, b, _m), z) in enumerate(zip(panels, stack)):
        r, c = divmod(k, ncols)
        fig.add_trace(go.Heatmap(
            x=ra, y=dec, z=z, coloraxis='coloraxis', hoverongaps=False,
            hovertemplate=(f'{a:.3g} – {b:.3g} km/s<br>ΔRA = %{{x:.3f}}′<br>'
                           'ΔDec = %{y:.3f}′<br>%{z:.4g}<extra></extra>'),
        ), row=r + 1, col=c + 1)
        sfx = '' if k == 0 else str(k + 1)
        bottom = k + ncols >= n
        fig.layout[f'xaxis{sfx}'].update(
            **ax, range=x_rng, showgrid=False, showticklabels=bottom,
            title=dict(text='ΔRA (arcmin)', font=ps.axis_title_font())
            if bottom and c == 0 else None)
        fig.layout[f'yaxis{sfx}'].update(
            **ax, range=y_rng, showgrid=False, showticklabels=c == 0,
            scaleanchor=f'x{sfx}', scaleratio=1, constrain='domain',
            title=dict(text='ΔDec (arcmin)', font=ps.axis_title_font())
            if bottom and c == 0 else None)
        fig.add_annotation(
            text=f'{a:.2f} – {b:.2f} km/s', showarrow=False,
            xref=f'x{sfx} domain', yref=f'y{sfx} domain', x=0.03, y=0.97,
            xanchor='left', yanchor='top', font=dict(size=11, color='#f8fafc'),
            bgcolor='rgba(15,23,42,0.55)', borderpad=2)
    coloraxis = dict(colorscale=colorscale or DEFAULT_GRID_COLORMAP,
                     colorbar=_contour_colorbar(z_label, theme=theme,
                                                zscale=zscale or 'linear', compact=False))
    if zmin is not None:
        coloraxis.update(cmin=zmin, cmax=zmax)
    fig.update_layout(**{
        **_base_layout(theme),
        'height': 90 + nrows * _CV_CHMAP_ROW_PX,
        'margin': dict(l=70, r=90, t=58, b=58),
        'title': dict(text=f'{cube.species_label}  ·  channel maps  ·  {n} panels',
                      font=ps.title_font(t['title']), x=0.02, xanchor='left'),
        'coloraxis': coloraxis,
        'showlegend': False,
        'uirevision': f'cv-chmap|{cube.path}',
    })
    return fig


def fig_cube_pv_cut(path, hdu, ra0, dec0, ra1, dec1, width, v_low, v_high,
                    colorscale, zscale, theme='light'):
    """Integrated map with the cut drawn on it (left) + PV diagram along the cut (right)."""
    cube, err = _load_cv_cube(path, hdu)
    if cube is None:
        return placeholder_fig(err, theme=theme)
    if cube.nchan < 2:
        return placeholder_fig('PV cuts need a cube with velocity channels', theme=theme)
    ends = [_cv_float(x) for x in (ra0, dec0, ra1, dec1)]
    if None in ends:  # incomplete cut -> horizontal cut through the map centre
        (ends[0], ends[1]), (ends[2], ends[3]) = cv.default_pv_cut(cube)
    lo, hi = _cv_velocity_window(v_low, v_high)
    try:
        pv = cv.pv_cut(cube, ends[:2], ends[2:], width_arcmin=_cv_float(width) or 0.0)
        mom0 = cv.collapse_map(cube, lo, hi, metric='moment0')
    except Exception as exc:
        return placeholder_fig(str(exc), theme=theme)
    if not np.any(np.isfinite(pv['pv'])):
        return placeholder_fig('The cut does not cross any filled map cells', theme=theme)
    # crop to the line-core window so the colour scale follows it too
    in_win = (pv['velocity_kms'] >= lo) & (pv['velocity_kms'] <= hi)
    if not np.any(in_win):
        v = pv['velocity_kms']
        return placeholder_fig(
            f'No channels in {lo:.3g}–{hi:.3g} km/s '
            f'(cube covers {v.min():.3g}–{v.max():.3g} km/s)', theme=theme)

    t = _theme_colors(theme)
    unit = cube.intensity_unit or 'K'
    zpv, zmin, zmax = _apply_zscale(pv['pv'][in_win], zscale or 'linear')
    z_label = f'T ({unit})' if zscale != 'log' else f'log<sub>10</sub> T ({unit})'
    zmap, _, _ = _apply_zscale(mom0, zscale or 'linear')
    cs = colorscale or DEFAULT_GRID_COLORMAP
    fig = make_subplots(rows=1, cols=2, column_widths=[0.38, 0.62],
                        horizontal_spacing=0.09,
                        subplot_titles=(f'∫T dv ({lo:.3g} – {hi:.3g} km/s) with cut',
                                        'PV diagram along the cut'))
    fig.add_trace(go.Heatmap(
        x=cube.ra_axis_arcmin, y=cube.dec_axis_arcmin, z=zmap, colorscale=cs,
        showscale=False, hoverongaps=False,
        hovertemplate='ΔRA = %{x:.3f}′<br>ΔDec = %{y:.3f}′<br>%{z:.4g}<extra></extra>',
    ), row=1, col=1)
    # cut = editable line shape (drag it / its ends; update_cv_pv_inputs syncs the
    # inputs); width band edges dotted; the start (offset 0) is the red dot
    fig.add_trace(go.Scatter(x=pv['path_ra'][:1], y=pv['path_dec'][:1], mode='markers',
                             marker=dict(size=10, color='#ef4444'),
                             hoverinfo='skip'), row=1, col=1)
    if pv['width_arcmin'] > 0:
        d = np.array([pv['path_ra'][1] - pv['path_ra'][0],
                      pv['path_dec'][1] - pv['path_dec'][0]])
        n = np.array([-d[1], d[0]]) / np.hypot(*d) * pv['width_arcmin'] / 2
        for sgn in (1, -1):
            fig.add_trace(go.Scatter(x=pv['path_ra'] + sgn * n[0],
                                     y=pv['path_dec'] + sgn * n[1], mode='lines',
                                     line=dict(color='#f8fafc', width=1, dash='dot'),
                                     hoverinfo='skip'), row=1, col=1)
    heat_kw = dict(
        x=pv['offset_arcsec'], y=pv['velocity_kms'][in_win], z=zpv, colorscale=cs,
        hoverongaps=False,
        colorbar=_contour_colorbar(z_label, theme=theme, zscale=zscale or 'linear',
                                   compact=False),
        hovertemplate='offset = %{x:.1f}″<br>v = %{y:.3g} km/s<br>%{z:.4g}<extra></extra>',
    )
    if zmin is not None:
        heat_kw.update(zmin=zmin, zmax=zmax, zauto=False)
    fig.add_trace(go.Heatmap(**heat_kw), row=1, col=2)

    ax = {k: v for k, v in _axis_style(theme).items()
          if k not in ('exponentformat', 'showexponent', 'showgrid')}
    fig.update_xaxes(**ax, showgrid=False)
    fig.update_yaxes(**ax, showgrid=False)
    fig.update_xaxes(title=dict(text='ΔRA (arcmin)', font=ps.axis_title_font()),
                     autorange='reversed', row=1, col=1)
    fig.update_yaxes(title=dict(text='ΔDec (arcmin)', font=ps.axis_title_font()),
                     scaleanchor='x', scaleratio=1, constrain='domain', row=1, col=1)
    fig.update_xaxes(title=dict(text='Offset along cut (arcsec)', font=ps.axis_title_font()),
                     row=1, col=2)
    fig.update_yaxes(title=dict(text='Velocity (km/s)', font=ps.axis_title_font()),
                     range=[lo, hi], row=1, col=2)
    w_txt = f'  ·  width {pv["width_arcmin"] * 60:.3g}″' if pv['width_arcmin'] > 0 else ''
    fig.update_layout(**{
        **_base_layout(theme),
        'height': 520,
        'margin': dict(l=70, r=90, t=80, b=58),
        'title': dict(text=(f'{cube.species_label}  ·  PV cut  ·  '
                            f'({ends[0]:.2f}′, {ends[1]:.2f}′) → '
                            f'({ends[2]:.2f}′, {ends[3]:.2f}′){w_txt}'),
                      font=ps.title_font(t['title']), x=0.02, xanchor='left'),
        'showlegend': False,
        'uirevision': f'cv-pvcut|{cube.path}|{lo}|{hi}',
        'shapes': [dict(type='line', xref='x', yref='y', editable=True,
                        x0=ends[0], y0=ends[1], x1=ends[2], y1=ends[3],
                        line=dict(color='#f8fafc', width=3))],
        'newshape': dict(line=dict(color='#22c55e', width=3)),
    })
    return fig


def _ppv_volume_trace(cube, shift=(0.0, 0.0), **style):
    """``go.Volume`` for one cube (offsets shifted into the reference frame), or None."""
    if cube.nchan < 2 or cube.ny < 2 or cube.nx < 2:
        return None
    arr = cv.ppv_volume_arrays(cube)
    vol = np.asarray(arr['intensity'], dtype=float)
    finite = np.isfinite(vol)
    if not np.any(finite):
        return None
    isomin = float(arr['isomin'])
    isomax = float(arr['isomax'])
    if not np.isfinite(isomax) or isomax <= isomin:
        isomax = isomin + 1e-6
    fill = np.where(finite, vol, isomin - abs(isomax - isomin) - 1.0)
    # vol is (ny, nx, nchan) matching (Dec, RA, v)
    dec, ra, vel = np.meshgrid(
        arr['dec_arcmin'] + shift[1], arr['ra_arcmin'] + shift[0],
        arr['velocity_kms'], indexing='ij')
    unit = cube.intensity_unit or 'K'
    return go.Volume(**{
        'x': ra.ravel(), 'y': dec.ravel(), 'z': vel.ravel(), 'value': fill.ravel(),
        'isomin': isomin, 'isomax': isomax,
        'opacity': 0.12, 'opacityscale': 'max', 'surface_count': 15,
        'caps': dict(x_show=False, y_show=False, z_show=False),
        'hovertemplate': (
            f'{cube.species_label}<br>'
            'ΔRA = %{x:.3f}′<br>ΔDec = %{y:.3f}′<br>'
            'v = %{z:.3g} km/s<br>'
            f'I = %{{value:.4g}} {unit}<extra></extra>'),
        'name': cube.species_label or os.path.basename(cube.path),
        **style,
    }), fill.shape


def fig_cube_ppv(path, hdu, colorscale, theme='light', overlays=None):
    """3-D position–position–velocity volume; colorbar is intensity.

    ``overlays``: extra cube paths drawn in the same scene, one solid colour
    each (the main cube switches to a solid colour too, with a legend).
    """
    cube, err = _load_cv_cube(path, hdu)
    if cube is None:
        return placeholder_fig(err, theme=theme)
    overlays = [p for p in (overlays or []) if p and p != cube.path]
    t = _theme_colors(theme)
    unit = cube.intensity_unit or 'K'

    def solid(i):
        c = cv.region_color(i)
        return dict(colorscale=[[0, c], [1, c]], showscale=False, showlegend=True)

    if overlays:
        main_style = solid(0)
    else:
        main_style = dict(colorscale=colorscale or DEFAULT_GRID_COLORMAP,
                          colorbar=_contour_colorbar(f'I ({unit})', theme=theme,
                                                     zscale='linear', compact=False))
    try:
        res = _ppv_volume_trace(cube, **main_style)
    except Exception as exc:
        return placeholder_fig(str(exc), theme=theme)
    if res is None:
        return placeholder_fig(
            'Need a 3-D cube (at least 2×2 pixels and 2 channels, finite voxels) for PPV',
            theme=theme)
    trace, (ny_s, nx_s, nz_s) = res
    fig = go.Figure(trace)
    skipped = []
    for i, opath in enumerate(overlays, start=1):
        ocube, oerr = _load_cv_cube(opath, cv.default_hdu_index(opath))
        try:
            ores = None if ocube is None else _ppv_volume_trace(
                ocube, cv.sky_shift_arcmin(cube, ocube), **solid(i))
        except Exception:
            ores = None
        if ores is None:
            skipped.append(os.path.basename(opath))
            continue
        fig.add_trace(ores[0])

    title = (f'{cube.species_label}  ·  PPV volume  '
             f'{nx_s}×{ny_s}×{nz_s} (downsampled)')
    if overlays:
        title = f'PPV volume  ·  {len(fig.data)} cubes (downsampled)'
    if skipped:
        title += f'  ·  skipped: {", ".join(skipped)}'
    axis_kw = dict(
        backgroundcolor=t['plot_bg'],
        gridcolor=t['grid'],
        showbackground=True,
        tickfont=ps.tick_font(t['font']),
    )
    fig.update_layout(**{
        **_base_layout(theme),
        'height': _CV_PPV_HEIGHT,
        'margin': dict(l=0, r=90, t=58, b=8),
        'title': dict(text=title, font=ps.title_font(t['title']),
                      x=0.02, xanchor='left'),
        'scene': dict(
            xaxis=dict(
                title=dict(text='ΔRA (arcmin)', font=ps.axis_title_font(t['font'])),
                autorange='reversed',
                **axis_kw,
            ),
            yaxis=dict(
                title=dict(text='ΔDec (arcmin)', font=ps.axis_title_font(t['font'])),
                **axis_kw,
            ),
            zaxis=dict(
                title=dict(text='v (km/s)', font=ps.axis_title_font(t['font'])),
                **axis_kw,
            ),
            aspectmode='cube',
            camera=dict(eye=dict(x=1.55, y=1.55, z=1.15)),
        ),
        'uirevision': f'cv-ppv|{cube.path}',
        'showlegend': bool(overlays),
        'legend': {**_base_layout(theme).get('legend', {}),
                   'x': 0.01, 'y': 0.98, 'xanchor': 'left', 'yanchor': 'top'},
    })
    return fig


def fig_cube_spectrum(path, hdu, selection, v_low, v_high, n_gauss, do_fit,
                      theme='light', gauss_amps=None, gauss_centers=None,
                      gauss_fwhms=None, gauss_lock=False,
                      xaxis='velocity', line_catalog='local',
                      mark_lines=True, v_source=0.0, eu_max=150.0,
                      spec_mode='pixel', channel_index=None, overlays=None):
    """Spectrum of the selected pixel / region, or the mean of the whole map.

    ``overlays``: extra cube paths whose spectrum over the same sky (see
    ``cv.matched_rows``) is overplotted on its own velocity / frequency axis,
    in the colour that cube has in the PPV volume (CARTA-style matched profiles).
    """
    cube, err = _load_cv_cube(path, hdu)
    win, line_rows, line_err = _cv_identify_window_lines(
        cube, line_catalog, v_source, eu_max)
    line_table = _line_id_table_layout(cube, win, line_rows, line_err, v_source)
    if cube is None:
        return placeholder_fig(err, theme=theme), html.Div(), line_table, None
    mode = _cv_spec_mode(spec_mode)
    rows = _cv_row_selection(cube, selection, mode)
    if not rows:
        empty_stats = html.Div([
            html.P(html.B('Pixel measurements'), style={'margin': '0 0 6px'}),
            html.P('Click a map pixel, or box/lasso a region, to measure '
                   'the spectrum — or switch Spectrum to Mean (whole map).',
                   style={'margin': '0', 'opacity': 0.75}),
        ], style={'fontSize': '13px'})
        return placeholder_fig(
            'Click a map pixel, or box/lasso a region in the toolbar',
            theme=theme), empty_stats, line_table, None
    try:
        v, y = cv.extract_spectrum(cube, rows)
        lo, hi = _cv_velocity_window(v_low, v_high)
        meas = cv.measure_spectrum(v, y, lo, hi)
        sky = cv.selection_sky(cube, rows)
    except Exception as exc:
        return placeholder_fig(str(exc), theme=theme), html.Span(
            str(exc), style={'color': '#d62728'}), line_table, None

    freq = cube.frequency_ghz
    use_freq = (xaxis == 'frequency') and freq is not None
    x = freq if use_freq else v
    if use_freq:
        x_title = 'Frequency (GHz)'
        x_hover = 'ν = %{x:.6f} GHz'
    else:
        x_title = 'V<sub>LSR</sub> (km/s)'
        x_hover = 'v = %{x:.3g} km/s'
        if xaxis == 'frequency' and freq is None:
            x_title = 'V<sub>LSR</sub> (km/s)  — no frequency axis in this file'

    def _x_at_v(vq):
        if use_freq:
            return lc.remap_velocity_to_axis(v, freq, vq)
        return vq

    t = _theme_colors(theme)
    fig = go.Figure()
    n_pix = len(rows)
    if mode == 'mean':
        spec_name = f'Map mean ({n_pix} pixels)'
    elif n_pix == 1:
        spec_name = 'Pixel spectrum'
    elif len((selection or {}).get('shapes') or []) > 1:
        spec_name = f'All regions mean ({n_pix} pixels)'
    else:
        spec_name = f'Region mean ({n_pix} pixels)'
    fig.add_trace(go.Scatter(
        x=x, y=y, mode='lines',
        line=dict(color='#d62728', width=2.0),
        name=f'{cube.species_label or os.path.basename(cube.path)} ({n_pix} px)',
        hovertemplate=x_hover + '<br>T = %{y:.4g} K<extra></extra>',
    ))
    shapes = (selection or {}).get('shapes') or []
    if mode != 'mean' and len(shapes) > 1:
        # One mean spectrum per region, in the colour of its outline on the map.
        for i, sh in enumerate(shapes):
            rows_i = [int(r) for r in cv.rows_in_shape(cube, sh)]
            if not rows_i:
                continue
            _v_i, y_i = cv.extract_spectrum(cube, rows_i)
            fig.add_trace(go.Scatter(
                x=x, y=y_i, mode='lines',
                line=dict(color=cv.region_color(i), width=1.6),
                name=f'Region {i + 1} ({len(rows_i)} px)',
                hovertemplate=x_hover + f'<br>Region {i + 1}: ' + 'T = %{y:.4g} K<extra></extra>',
            ))

    unit = cube.intensity_unit or 'K'
    skipped = []
    ovl_shapes = shapes if mode != 'mean' else None
    for i, opath in enumerate(p for p in (overlays or []) if p and p != cube.path):
        ocube, _oerr = _load_cv_cube(opath, cv.default_hdu_index(opath))
        orows = [] if ocube is None else cv.matched_rows(cube, rows, ocube, ovl_shapes)
        ofreq = None if ocube is None else ocube.frequency_ghz
        if not orows or (use_freq and ofreq is None):
            skipped.append(os.path.basename(opath))
            continue
        ov, oy = cv.extract_spectrum(ocube, orows)
        oname = f'{ocube.species_label or os.path.basename(opath)} ({len(orows)} px)'
        if (ocube.intensity_unit or 'K') != unit:
            oname += f' [{ocube.intensity_unit}]'
        fig.add_trace(go.Scatter(
            x=ofreq if use_freq else ov, y=oy, mode='lines',
            line=dict(color=cv.region_color(i + 1), width=1.6),
            name=oname,
            hovertemplate=x_hover + f'<br>{oname}: ' + 'T = %{y:.4g}<extra></extra>',
        ))

    if cube.nchan >= 1:
        ich = cv.clamp_channel(cube, channel_index)
        if use_freq and freq is not None and ich < freq.size:
            x_ch = float(freq[ich])
        else:
            x_ch = float(_x_at_v(cube.velocity_kms[ich]))
        if np.isfinite(x_ch):
            fig.add_vline(
                x=x_ch,
                line=dict(color='#f59e0b', width=1.8, dash='dash'),
            )

    fit_result = None
    fit_error = None
    if do_fit:
        try:
            n_g = max(1, int(n_gauss or 1))
            if mode == 'mean':
                kind = 'mean'
            elif n_pix == 1:
                kind = 'pixel'
            else:
                kind = 'region'
            fit_result = osf.fit_spectrum_arrays(
                v, y, lo, hi, n_gaussians=n_g,
                file_path=cube.path,
                spectrum_selection=kind,
                row_index=rows[0] if n_pix == 1 else None,
                n_spectra=cube.n_spectra,
                n_spectra_selected=n_pix,
                amplitudes=gauss_amps, centers=gauss_centers, fwhms=gauss_fwhms,
                lock_user=gauss_lock,
            )
        except Exception as exc:
            fit_error = str(exc)

    if fit_result is not None:
        x_fit = _x_at_v(fit_result.v)
        fig.add_trace(go.Scatter(
            x=x_fit, y=fit_result.cont, mode='lines',
            line=dict(color='#888', width=1.2, dash='dot'),
            name='Continuum',
            hovertemplate='continuum = %{y:.4g}<extra></extra>',
        ))
        for j in range(fit_result.n_components):
            comp = (fit_result.cont + fit_result.offset
                    + fit_result.gaussian_components[j])
            fig.add_trace(go.Scatter(
                x=x_fit, y=comp, mode='lines',
                line=dict(color='#ff7f0e', width=1.2, dash='dash'),
                name=f'Gauss {j + 1}',
                hovertemplate=f'Gauss {j + 1}<extra></extra>',
            ))
        fig.add_trace(go.Scatter(
            x=x_fit, y=fit_result.fit_total, mode='lines',
            line=dict(color='#2ca02c', width=2.0),
            name='Total fit',
            hovertemplate='fit = %{y:.4g}<extra></extra>',
        ))
        for vlim in (lo, hi):
            xv = _x_at_v(vlim)
            if np.isfinite(xv):
                fig.add_vline(x=float(xv), line=dict(color='white', width=3,
                                                     dash='dash'))

    if mark_lines and line_rows:
        y_span = np.nanmax(y) - np.nanmin(y) if np.any(np.isfinite(y)) else 1.0
        y0 = float(np.nanmin(y)) if np.any(np.isfinite(y)) else 0.0
        y1 = y0 + (y_span if np.isfinite(y_span) and y_span > 0 else 1.0)
        rest0 = cube.restfreq_ghz
        for rec in line_rows[:16]:
            if use_freq:
                xmark = rec['obs_ghz']
            elif rest0 is not None and np.isfinite(rest0):
                xmark = lc.radio_velocity_kms(rec['obs_ghz'], rest0)
            else:
                continue
            if not np.isfinite(xmark):
                continue
            label = f"{rec['species']} {rec['transition']}"
            fig.add_trace(go.Scatter(
                x=[xmark, xmark], y=[y0, y1],
                mode='lines',
                line=dict(color='rgba(99,102,241,0.55)', width=1, dash='dash'),
                name=label,
                hovertemplate=label + f"<br>ν₀ = {rec['rest_ghz']:.6f} GHz<extra></extra>",
                showlegend=False,
            ))

    title = f'{cube.species_label}  ·  {spec_name}'
    if skipped:
        title += f'  ·  no overlap: {", ".join(skipped)}'
    fig.update_layout(**{
        **_base_layout(theme),
        'height': _CV_SPEC_HEIGHT,
        'title': dict(text=title, font=ps.title_font(t['title']),
                      x=0.02, xanchor='left'),
        'xaxis': dict(**{k: v for k, v in _axis_style(theme).items()
                         if k not in ('exponentformat', 'showexponent')},
                      title=dict(text=x_title, font=ps.axis_title_font()),
                      type='linear', exponentformat='none', showexponent='none'),
        'yaxis': dict(**_axis_style(theme),
                      title=dict(text=f'T ({unit})', font=ps.axis_title_font()),
                      type='linear'),
        'showlegend': len([tr for tr in fig.data if tr.showlegend is not False]) > 1,
        'uirevision': f'cv-spec|{cube.path}|{"freq" if use_freq else "vel"}',
    })
    if freq is not None and np.any(np.isfinite(freq)):
        meas = dict(meas)
        ipeak = int(np.nanargmax(y)) if np.any(np.isfinite(y)) else None
        if ipeak is not None:
            meas['nu_peak_ghz'] = float(freq[ipeak])
        meas['nu_min_ghz'] = float(np.nanmin(freq))
        meas['nu_max_ghz'] = float(np.nanmax(freq))
    summary = _cube_stats_layout(cube, sky, meas, fit_result, lo, hi, spec_mode=mode,
                                 regions=(selection or {}).get('shapes'))
    if fit_error:
        summary = html.Div([
            html.Span(f'Fit failed: {fit_error}', style={'color': '#d62728'}),
            summary,
        ])
    return fig, summary, line_table, _fit_guess_values(fit_result)


def guess_boxes_after_fit(fit, columns, shown, reset=False):
    """Box values after a fit plus the record of what the fit wrote.

    Auto boxes (see ``user_guesses``; all of them on Reset) show the new fitted
    number, or go empty when the fit failed; boxes holding the user's own number
    get ``dash.no_update``. Returns ``(columns_out, shown_new)``.
    """
    shown = shown or {}
    fit = fit or {}
    out, new_shown = [], {}
    for k, col in zip(_GUESS_KEYS, columns):
        vals, prev = fit.get(k) or [], shown.get(k) or []
        col_out, rec = [], []
        for i, v in enumerate(col or []):
            if reset or _is_auto_box(v, prev, i):
                new = vals[i] if i < len(vals) else None
                col_out.append(new)
                rec.append(new)
            else:
                col_out.append(dash.no_update)
                rec.append(None)
        out.append(col_out)
        new_shown[k] = rec
    return out, new_shown


def _cube_stats_layout(cube, sky, meas, fit_result, v_low, v_high, spec_mode='pixel',
                       regions=None):
    """Small table of position + line measurements for the cube-viewer selection."""
    cell = {'padding': '3px 10px', 'borderBottom': '1px solid #DDE4EE'}
    left = {**cell, 'textAlign': 'left', 'color': 'var(--text-muted)', 'whiteSpace': 'nowrap'}
    right = {**cell, 'textAlign': 'right', 'fontVariantNumeric': 'tabular-nums'}

    def row(label, value):
        return html.Tr([html.Td(label, style=left), html.Td(value, style=right)])

    n_pix = int((sky or {}).get('n_pixels') or 0)
    mode = _cv_spec_mode(spec_mode)
    if mode == 'mean':
        kind = f'map mean ({n_pix} filled cells)'
    elif n_pix <= 1:
        kind = 'single pixel'
    else:
        kind = f'region mean ({n_pix} pixels)'
    cal = 'T_mb' if cube.is_main_beam else 'T (CLASS)'
    pos_rows = [
        row('Selection', kind),
        *([html.Tr([html.Td(f'Region {i + 1}', style={**left, 'color': cv.region_color(i),
                                                          'fontWeight': '600'}),
                    html.Td(cv.shape_summary(sh), style=right)])
           for i, sh in enumerate(regions)]
          if regions and mode != 'mean' else []),
        row('ΔRA, ΔDec',
            f'{_fmt_cv((sky or {}).get("ra_off_arcmin"), "′")} , '
            f'{_fmt_cv((sky or {}).get("dec_off_arcmin"), "′")}'),
    ]
    if mode != 'mean':
        pos_rows.append(row(
            'Grid cell (iy, ix)',
            f'{(sky or {}).get("iy", "—")}, {(sky or {}).get("ix", "—")}'))
    if mode != 'mean' and n_pix == 1 and (sky or {}).get('row_index') is not None:
        pos_rows.append(row('Table row', str(sky['row_index'])))
    if (sky or {}).get('ra_deg') is not None and (sky or {}).get('dec_deg') is not None:
        pos_rows.append(row(
            'RA, Dec (J2000)',
            f'{sky["ra_deg"]:.5f}°, {sky["dec_deg"]:.5f}°'))
    pos_rows.extend([
        row('Object', cube.object_name or '—'),
        row('Calibration', cal),
        row('Line window', f'{v_low:g} … {v_high:g} km/s'),
    ])
    if cube.restfreq_ghz:
        pos_rows.append(row('Rest frequency', f'{cube.restfreq_ghz:.6f} GHz'))
    if meas.get('nu_min_ghz') is not None:
        pos_rows.append(row(
            'Frequency coverage',
            f'{meas["nu_min_ghz"]:.5f} – {meas["nu_max_ghz"]:.5f} GHz'))

    meas_rows = [
        row('Peak T', _fmt_cv(meas.get('peak_k'), cube.intensity_unit)),
        row('v (peak)', _fmt_cv(meas.get('v_peak_kms'), 'km/s')),
        row('ν (peak)', _fmt_cv(meas.get('nu_peak_ghz'), 'GHz', decimals=6)),
        row('Centroid v', _fmt_cv(meas.get('centroid_kms'), 'km/s')),
        row('FWHM (half-max)', _fmt_cv(meas.get('fwhm_kms'), 'km/s')),
        row('∫T dv', _fmt_cv(meas.get('integrated_k_kms'), 'K km/s')),
        row('RMS (line-free)', _fmt_cv(meas.get('rms_k'), cube.intensity_unit)),
        row('S/N (peak/RMS)', _fmt_cv(meas.get('snr'))),
    ]

    tables = html.Div([
        html.Table(pos_rows, style={'borderCollapse': 'collapse', 'width': '100%'}),
        html.Table(meas_rows, style={'borderCollapse': 'collapse', 'width': '100%',
                                     'marginTop': '8px'}),
    ], style={'display': 'grid', 'gridTemplateColumns': '1fr 1fr', 'gap': '12px'})

    fit_block = html.Div()
    if fit_result is not None:
        fcell = {'padding': '4px 8px'}
        fcenter = {**fcell, 'textAlign': 'center'}
        head = html.Tr([
            html.Th('Component', style={**fcell, 'textAlign': 'left'}),
            html.Th('Peak (K)', style=fcenter),
            html.Th('v₀ (km/s)', style=fcenter),
            html.Th('FWHM (km/s)', style=fcenter),
            html.Th('σ (km/s)', style=fcenter),
            html.Th('∫I dv (K km/s)', style=fcenter),
        ], style={'backgroundColor': 'var(--accent-soft)'})
        grow = [head]
        errs = fit_result.param_errors
        for j in range(fit_result.n_components):
            k = 3 * j
            fwhm = float(fit_result.sigmas[j]) * cv.FWHM_SIGMA
            fwhm_err = (float(errs[k + 2]) * cv.FWHM_SIGMA
                        if errs.size > k + 2 else float('nan'))
            grow.append(html.Tr([
                html.Td(f'Gaussian {j + 1}', style=fcell),
                html.Td(_obs_fit_val_err(fit_result.amplitudes[j], errs[k]),
                        style=fcenter),
                html.Td(_obs_fit_val_err(fit_result.centers[j], errs[k + 1]),
                        style=fcenter),
                html.Td(_obs_fit_val_err(fwhm, fwhm_err), style=fcenter),
                html.Td(_obs_fit_val_err(fit_result.sigmas[j], errs[k + 2]),
                        style=fcenter),
                html.Td(f'{float(fit_result.integrated_intensity_per_component[j]):.4g}',
                        style=fcenter),
            ]))
        tot = _obs_fit_val_err(
            fit_result.integrated_intensity_total,
            fit_result.integrated_intensity_total_error)
        grow.append(html.Tr([
            html.Td('Total ∫I dv', style={**fcell, 'fontWeight': '600'}),
            html.Td(f'{tot} K km/s', colSpan=5,
                    style={**fcenter, 'fontWeight': '600'}),
        ], style={'backgroundColor': 'rgba(34, 197, 94, 0.10)'}))
        fit_block = html.Div([
            html.P('Gaussian fit', style={'margin': '10px 0 4px', 'fontWeight': '600'}),
            html.Table(grow, style={'borderCollapse': 'collapse', 'width': '100%'}),
        ])

    header = html.P([
        html.B('Pixel measurements'), ' — ',
        html.Code(os.path.basename(cube.path)),
        html.Span(f'  ·  {cube.source_kind.replace("_", " ")}',
                  style={'opacity': 0.7}),
    ], style={'margin': '0 0 8px'})
    return html.Div([header, tables, fit_block],
                    style={'fontSize': '13px', 'lineHeight': '1.45'})


def _line_id_table_layout(cube, freq_window, line_rows, error, v_source):
    """Table of catalog lines that fall in the cube's frequency window."""
    title = html.B('Possible lines in this window')
    if cube is None:
        return html.Div([
            html.P(title, style={'margin': '0 0 6px'}),
            html.P('Load a CLASS MATRIX or cube FITS file to list catalog lines '
                   'that fall in its frequency coverage.',
                   style={'margin': '0', 'opacity': 0.75}),
        ], style={'fontSize': '13px'})
    if freq_window is None:
        return html.Div([
            html.P([
                title,
                html.Span('  — no frequency axis in this file, so catalog '
                          'matching is not available.', style={'opacity': 0.75}),
            ], style={'margin': '0'}),
        ], style={'fontSize': '13px'})

    lo, hi = freq_window
    try:
        vsrc = float(v_source) if v_source is not None else 0.0
    except (TypeError, ValueError):
        vsrc = 0.0
    width_mhz = (hi - lo) * 1000.0
    species = getattr(cube, 'species_label', None) or ''
    header = html.P([
        title,
        html.Span(
            (f'  ·  {species}' if species else '')
            + f'  ·  {lo:.5f} – {hi:.5f} GHz  ({width_mhz:.1f} MHz)'
            + (f'  ·  source VLSR = {vsrc:g} km/s' if vsrc else ''),
            style={'opacity': 0.75}),
    ], style={'margin': '0 0 4px'})
    blurb = html.P(
        'Catalog matches in this cube’s frequency coverage — independent of '
        'the selected pixel. Purple markers on the spectrum use the same list.',
        style={'margin': '0 0 10px', 'opacity': 0.75, 'fontSize': '12px'})
    err_msg = (html.P(error, style={'color': '#d62728', 'margin': '0 0 8px',
                                    'whiteSpace': 'pre-line'})
               if error else None)
    if error and not line_rows:
        return html.Div([header, blurb, err_msg], style={'fontSize': '13px'})
    if not line_rows:
        return html.Div([
            header, blurb,
            html.P('No catalog lines in this window. A CLASS cube is typically '
                   '~50 MHz wide, so you usually see the target line and any '
                   'hyperfine components (e.g. N₂H⁺ 1–0). Try the CDMS or JPL '
                   'catalogue for a deeper search, raise the E_u limit, or '
                   'check the source VLSR.',
                   style={'margin': '0', 'opacity': 0.8}),
        ], style={'fontSize': '13px'})

    rest0 = getattr(cube, 'restfreq_ghz', None)
    show_v = rest0 is not None and np.isfinite(rest0) and rest0 > 0
    cell = {'padding': '3px 8px', 'borderBottom': '1px solid #DDE4EE'}
    center = {**cell, 'textAlign': 'center', 'fontVariantNumeric': 'tabular-nums'}
    heads = [
        html.Th('Species', style={**cell, 'textAlign': 'left'}),
        html.Th('Transition', style={**cell, 'textAlign': 'left'}),
        html.Th('ν₀ rest (GHz)', style=center),
        html.Th('ν obs (GHz)', style=center),
    ]
    if show_v:
        heads.append(html.Th('v (km/s)', style=center))
    heads += [html.Th('E_u (K)', style=center), html.Th('Catalog', style=center)]
    body = [html.Tr(heads, style={'backgroundColor': 'var(--accent-soft)'})]
    for rec in line_rows:
        eu = rec.get('eu_k')
        eu_s = f'{eu:.1f}' if eu is not None and np.isfinite(eu) else '—'
        cols = [
            html.Td(html.A(rec.get('species') or '—', href=rec['url'],
                           target='_blank', rel='noopener noreferrer',
                           title=f'Open {rec.get("source")} entry (tag {rec.get("tag", 0):06d})')
                    if rec.get('url') else (rec.get('species') or '—'),
                    style=cell),
            html.Td(rec.get('transition') or '—', style=cell),
            html.Td(f'{rec["rest_ghz"]:.6f}', style=center),
            html.Td(f'{rec["obs_ghz"]:.6f}', style=center),
        ]
        if show_v:
            v_line = lc.radio_velocity_kms(rec['obs_ghz'], rest0)
            cols.append(html.Td(
                f'{v_line:.2f}' if np.isfinite(v_line) else '—', style=center))
        cols += [html.Td(eu_s, style=center),
                 html.Td(rec.get('source', 'local'), style=center)]
        body.append(html.Tr(cols))
    note = html.P(
        f'{len(line_rows)} line(s). Rest frequencies from the '
        f'{" + ".join(sorted({r.get("source", "local") for r in line_rows}))} '
        'catalog; observed frequency uses '
        'the radio definition ν = ν₀ (1 − v/c).'
        + ('  v is LSR velocity of ν obs relative to the cube rest frequency.'
           if show_v else '')
        + ('  Click a species to open its CDMS / JPL catalogue entry.'
           if any(r.get('url') for r in line_rows) else ''),
        style={'margin': '8px 0 0', 'opacity': 0.7, 'fontSize': '12px'})
    return html.Div([
        header, blurb, err_msg,
        html.Table(body, style={'borderCollapse': 'collapse', 'width': '100%'}),
        note,
    ], style={'fontSize': '13px', 'lineHeight': '1.4'})
