"""Model / observed spectrum and SIMLINE PV figures."""
import os

import numpy as np
from dash import html
import plotly.graph_objects as go

from prisma.core import simline_spectra as ss
from prisma import plot_style as ps
from prisma import state
from prisma.constants import (
    COLORS, DEFAULT_OBS_V_HIGH, DEFAULT_OBS_V_LOW, SIMLINE_DEFAULT_IDEF,
    SIMLINE_DEFAULT_PV_QUANTITY
)
from prisma.core.axes import _parse_plot_theme, _theme_colors
from prisma.core.grid_access import (
    _grid_has_hdf5, _intensity_unit_label, _quantity_axis_label, _smli_transition_label,
    _tokens_from_values, current_file, pv_fits_path, read_smli_file, smli_file
)
from prisma.core.labels import format_species_html
from prisma.core.spectra import (
    _C_UM_GHZ, _obs_fit_val_err, _pv_spectrum_hover_y, _pv_spectrum_ylabel, _run_obs_spectrum_fit,
    SPECTRAL_REGIMES
)
from prisma.core.slice_grids import (
    _apply_zscale, _as_str_list, _model_point_tokens, read_hdf5_spectrum
)
from prisma.ui.figures.base import _axis_style, _base_layout, placeholder_fig
from prisma.ui.figures.slices import _contour_colorbar


_REGIME_FILLS = ('#7b61ff', '#1f77b4', '#17becf', '#2ca02c', '#bcbd22',
                 '#ff7f0e', '#d62728', '#e377c2', '#8c564b', '#7f7f7f')


def _add_spectral_regimes(fig, x_min, x_max, by_freq, theme):
    """Shade and label spectral regimes inside the plotted x range (log x axis)."""
    t = _theme_colors(theme)
    for (name, lo_um, hi_um), color in zip(SPECTRAL_REGIMES, _REGIME_FILLS):
        lo, hi = (_C_UM_GHZ / hi_um, _C_UM_GHZ / lo_um) if by_freq else (lo_um, hi_um)
        lo, hi = max(lo, x_min), min(hi, x_max)
        if lo >= hi:
            continue
        # Shapes / annotations on a log axis take log10 coordinates.
        x0, x1 = np.log10(lo), np.log10(hi)
        fig.add_shape(type='rect', xref='x', yref='paper', x0=x0, x1=x1, y0=0, y1=1,
                      fillcolor=color, opacity=0.10, line_width=0, layer='below')
        fig.add_annotation(x=(x0 + x1) / 2, y=1, xref='x', yref='paper',
                           yanchor='top', showarrow=False, text=name,
                           font=dict(size=11, color=t['font']))


def fig_ir_spectrum(values, x_axis='wavelength', y_scale='log', theme='light', show_regimes=False):
    """Emission spectrum of the selected model vs wavelength (µm) or frequency (GHz)."""
    path = current_file(values) if _grid_has_hdf5() else None
    if not path:
        return placeholder_fig('Load an HDF5 grid on the Load tab', theme=theme)
    spectra = read_hdf5_spectrum(path)
    if not spectra:
        return placeholder_fig('No spectrum in Integrated quantities/Spectrum for this model',
                               theme=theme)
    by_freq = x_axis == 'frequency'
    t = _theme_colors(theme)
    fig = go.Figure()
    units = []
    i = 0
    x_min, x_max = np.inf, -np.inf
    for spec in spectra:
        x = spec['frequency_ghz'] if by_freq else spec['wavelength_um']
        x_pos = x[np.isfinite(x) & (x > 0)]
        if x_pos.size:
            x_min, x_max = min(x_min, x_pos.min()), max(x_max, x_pos.max())
        wl_a = spec['wavelength_um'] * 1e4
        for label, unit, y in spec['series']:
            if by_freq and 'A-1' in unit.split():
                # I_λ [.. Å⁻¹] -> I_ν [.. Hz⁻¹]: I_ν = I_λ λ² / c, c in Å/s
                y = y * wl_a ** 2 / 2.99792458e18
                unit = ' '.join('Hz-1' if u == 'A-1' else u for u in unit.split())
            name = label if len(spectra) == 1 else f'{spec["name"]}: {label}'
            color = COLORS[i % len(COLORS)]
            i += 1
            units.append(unit)
            fig.add_trace(go.Scattergl(
                x=x, y=y, mode='lines', name=name,
                line=dict(color=color, width=1.2),
                hovertemplate=(f'{name}<br>'
                               + ('\u03bd = %{x:.4g} GHz' if by_freq else '\u03bb = %{x:.4g} \u00b5m')
                               + f'<br>%{{y:.4g}} {unit}<extra></extra>'),
            ))
    y_title = units[0] if len(set(units)) == 1 else ' / '.join(dict.fromkeys(units))
    model = os.path.splitext(os.path.basename(path))[0]
    fig.update_layout(
        **{**_base_layout(theme), 'height': 480},
        title=dict(text=f'Spectrum \u2014 {model}', font=ps.title_font(t['title']),
                   x=0.02, xanchor='left'),
        xaxis=dict(**_axis_style(theme), type='log',
                   title=dict(text='Frequency (GHz)' if by_freq else 'Wavelength (\u00b5m)',
                              font=ps.axis_title_font())),
        yaxis=dict(**_axis_style(theme), type='log' if y_scale == 'log' else 'linear',
                   title=dict(text=y_title, font=ps.axis_title_font())),
        showlegend=True,
        uirevision=f'{path}|{x_axis}|{y_scale}',
    )
    if show_regimes and x_min < x_max:
        _add_spectral_regimes(fig, x_min, x_max, by_freq, theme)
    return fig


def fig_intensity_spectrum(values, species, idef, theme='light', int_slice_indices=None):
    """All SIMLINE line intensities for the selected model point.

    ``species`` may be a list; each selected species is overplotted.
    """
    if not state._grid:
        return placeholder_fig('Load a grid or line intensities', theme=theme)
    if not state._simline:
        return placeholder_fig('Load line intensities on the Load tab', theme=theme)
    species_list = _as_str_list(species)
    if not species_list:
        return placeholder_fig('Select a species', theme=theme)

    tokens = _model_point_tokens(values, int_slice_indices)
    if tokens is None:
        return placeholder_fig('No model file for this parameter combination', theme=theme)

    idef = idef or SIMLINE_DEFAULT_IDEF
    unit = _intensity_unit_label(idef)
    ylab = _quantity_axis_label(idef)
    t = _theme_colors(theme)
    qty_word = 'optical depths' if idef == 'tau' else 'intensities'
    y_hover = '\u03c4 = %{y:.4g}' if idef == 'tau' else 'I = %{y:.4g}'

    fig = go.Figure()
    any_rows = False
    all_positive = True
    by_transition = False  # no frequencies known for a species: plot vs transition
    for i, sp in enumerate(species_list):
        path = smli_file(tokens, sp, idef)
        if not path:
            continue
        rows = read_smli_file(path)
        if not rows:
            continue
        any_rows = True
        freqs = np.array([r['frequency'] for r in rows], dtype=float)
        ints = np.array([r['intensity'] for r in rows], dtype=float)
        labels = [_smli_transition_label(r['transition']) for r in rows]
        color = COLORS[i % len(COLORS)]
        if not np.any(ints[np.isfinite(ints)] > 0):
            all_positive = False
        has_freq = bool(np.any(np.isfinite(freqs)))
        by_transition = by_transition or not has_freq
        x_hover = '\u03bd = %{x:.4g} GHz<br>' if has_freq else ''
        fig.add_trace(go.Scatter(
            x=freqs if has_freq else labels, y=ints, mode='lines+markers',
            marker=dict(size=5, color=color),
            line=dict(color=color, width=1.5),
            name=sp,
            text=labels,
            hovertemplate=f'{sp} %{{text}}<br>{x_hover}{y_hover}<extra></extra>',
        ))
    if not any_rows:
        return placeholder_fig('No .smli file for this model point / species', theme=theme)

    names = ', '.join(format_species_html(sp) for sp in species_list)
    fig.update_layout(
        **_base_layout(theme),
        title=dict(
            text=f'{names} line {qty_word}  [{unit}]',
            font=ps.title_font(t['title']), x=0.02, xanchor='left'),
        xaxis=dict(**_axis_style(theme),
                   title=dict(text='Transition' if by_transition else 'Frequency (GHz)',
                              font=ps.axis_title_font()),
                   type='category' if by_transition else 'linear'),
        yaxis=dict(**_axis_style(theme), title=dict(text=ylab, font=ps.axis_title_font()),
                   type='log' if idef != 'tau' and all_positive else 'linear'),
        showlegend=len(species_list) > 1,
    )
    return fig


def _obs_fit_summary_layout(result):
    """Dash-native layout for observational Gaussian fit results."""
    if result is None:
        return html.Div()

    sel = result.spectrum_selection
    sel_detail = ''
    if result.n_spectra_selected is not None and sel in ('mean', 'peak'):
        if sel == 'peak' and result.peak_n_selected is not None:
            sel_detail = (f' ({result.peak_n_selected} / {result.n_spectra} pixels')
            if result.peak_threshold is not None:
                sel_detail += f', threshold = {result.peak_threshold:.4g}'
            sel_detail += ')'
        else:
            sel_detail = f' ({result.n_spectra_selected} / {result.n_spectra} spectra)'

    cell = {'padding': '4px 10px'}
    center = {**cell, 'textAlign': 'center'}
    header_row = html.Tr([
        html.Th('Component', style={**cell, 'textAlign': 'left'}),
        html.Th('A (K)', style=center),
        html.Th('v₀ (km/s)', style=center),
        html.Th('σ (km/s)', style=center),
        html.Th('∫I dv (K km/s)', style=center),
    ], style={'backgroundColor': 'var(--accent-soft)'})

    rows = [header_row]
    errs = result.param_errors
    for j in range(result.n_components):
        k = 3 * j
        rows.append(html.Tr([
            html.Td(f'Gaussian {j + 1}', style=cell),
            html.Td(_obs_fit_val_err(result.amplitudes[j], errs[k]), style=center),
            html.Td(_obs_fit_val_err(result.centers[j], errs[k + 1]), style=center),
            html.Td(_obs_fit_val_err(result.sigmas[j], errs[k + 2]), style=center),
            html.Td(f'{float(result.integrated_intensity_per_component[j]):.4g}',
                    style=center),
        ]))

    off_err = errs[-1] if errs.size else float('nan')
    rows.append(html.Tr([
        html.Td('Offset (post-cont.)', style=cell),
        html.Td(_obs_fit_val_err(result.offset, off_err) + ' K',
                colSpan=4, style=center),
    ]))
    tot = _obs_fit_val_err(
        result.integrated_intensity_total, result.integrated_intensity_total_error)
    rows.append(html.Tr([
        html.Td('Total ∫I dv', style={**cell, 'fontWeight': '600'}),
        html.Td(f'{tot} K km/s', colSpan=4,
                style={**center, 'fontWeight': '600'}),
    ], style={'backgroundColor': 'rgba(34, 197, 94, 0.10)'}))

    meta = [
        html.P([
            html.B('Observational fit'), ' — ',
            html.Code(os.path.basename(result.file_path)),
        ], style={'margin': '0 0 4px'}),
        html.P(f'Selection: {sel}{sel_detail}',
               style={'margin': '0 0 4px'}),
        html.P(
            f'Noise (line-free): RMS = {result.noise_sigma_rms:.4g} K, '
            f'MAD = {result.noise_sigma_mad:.4g} K',
            style={'margin': '0 0 8px'}),
    ]
    if result.mean_noise_rms is not None:
        meta.append(html.P(
            f'Mean per-spectrum noise: RMS = {result.mean_noise_rms:.4g} K, '
            f'MAD = {result.mean_noise_mad:.4g} K',
            style={'margin': '0 0 8px'}))

    return html.Div(meta + [
        html.Table(rows, style={'borderCollapse': 'collapse', 'marginTop': '4px'}),
    ], style={'fontSize': '13px', 'lineHeight': '1.55'})


def fig_spectra_plot(values, species, transitions, positions_text,
                     obs_path=None, obs_hdu=None, obs_row_mode='mean',
                     obs_row_index=None, obs_v_low=None, obs_v_high=None,
                     obs_n_gauss=1, obs_overlay=False, obs_fit=False,
                     pv_quantity='intensity', theme='light',
                     gauss_amps=None, gauss_centers=None, gauss_fwhms=None,
                     gauss_lock=False):
    """SimLine PV spectra with optional observational overlay and Gaussian fit."""
    t = _theme_colors(theme)
    fig = go.Figure()
    bunit = 'K'
    pv_quantity = pv_quantity or SIMLINE_DEFAULT_PV_QUANTITY
    trace_idx = 0
    n_simline = 0
    has_simline_request = bool(species and transitions)
    simline_subtitle = ''

    if has_simline_request and state._grid and state._simline:
        if isinstance(transitions, (list, tuple)):
            trans_list = [tr for tr in transitions if tr]
        else:
            trans_list = [transitions] if transitions else []

        tokens = _tokens_from_values(values) if state._grid else None
        positions = ss.parse_position_list(positions_text)

        if tokens is not None and trans_list:
            y_hover = _pv_spectrum_hover_y(pv_quantity)
            for transition in trans_list:
                fits_path = pv_fits_path(tokens, species, transition, quantity=pv_quantity)
                if not fits_path:
                    continue
                try:
                    result = ss.load_and_average_spectrum(fits_path, positions=positions)
                    bunit, hdr_transition = ss.pv_header_info(fits_path)
                    if pv_quantity == 'tau':
                        bunit = '\u03c4'
                except Exception:
                    continue
                tr_label = hdr_transition or _smli_transition_label(transition)
                n_simline += 1
                if positions is None:
                    velocities, spectrum, _ = result
                    fig.add_trace(go.Scatter(
                        x=velocities, y=spectrum, mode='lines',
                        line=dict(color=COLORS[trace_idx % len(COLORS)], width=1.5, shape='hv'),
                        name=f'Model {tr_label}',
                        hovertemplate=(
                            f'{tr_label}<br>v = %{{x:.3g}} km/s'
                            f'<br>{y_hover}<extra></extra>'
                        ),
                    ))
                    trace_idx += 1
                else:
                    velocities, spectra, selected = result
                    spectra = np.atleast_2d(spectra)
                    selected = np.atleast_1d(selected)
                    for pos, spec in zip(selected, spectra):
                        pos_name = f'{pos:.2f}"'
                        trace_name = (f'Model {tr_label} @ {pos_name}'
                                      if len(trans_list) > 1 else f'Model {pos_name}')
                        fig.add_trace(go.Scatter(
                            x=velocities, y=spec, mode='lines',
                            line=dict(color=COLORS[trace_idx % len(COLORS)],
                                      width=1.5, shape='hv'),
                            name=trace_name,
                            hovertemplate=(
                                f'{tr_label}<br>offset = {pos:.3f}"<br>v = %{{x:.3g}} km/s'
                                f'<br>{y_hover}<extra></extra>'
                            ),
                        ))
                        trace_idx += 1

            if positions is None:
                simline_subtitle = 'model spatial mean'
            elif n_simline == 1:
                simline_subtitle = f'model, {len(selected)} position(s)'
            else:
                simline_subtitle = f'model, {n_simline} transitions'

    fit_result = None
    fit_error = None
    if obs_overlay or obs_fit:
        v_obs, y_obs, fit_or_err = _run_obs_spectrum_fit(
            obs_path, obs_hdu, obs_row_mode, obs_row_index,
            obs_v_low, obs_v_high, obs_n_gauss, do_fit=obs_fit,
            amplitudes=gauss_amps, centers=gauss_centers, fwhms=gauss_fwhms,
            lock_user=gauss_lock)
        if isinstance(fit_or_err, str):
            fit_error = fit_or_err
        elif fit_or_err is not None:
            fit_result = fit_or_err
            v_obs, y_obs = fit_result.v, fit_result.y

        if v_obs is not None and y_obs is not None and obs_overlay:
            sel = fit_result.spectrum_selection if fit_result else 'obs'
            fig.add_trace(go.Scatter(
                x=v_obs, y=y_obs, mode='lines',
                line=dict(color='#d62728', width=2.0),
                name=f'Observed ({sel})',
                hovertemplate='v = %{x:.3g} km/s<br>T<sub>mb</sub> = %{y:.4g} K<extra></extra>',
            ))
            trace_idx += 1

        if fit_result is not None:
            v_fit = fit_result.v
            fig.add_trace(go.Scatter(
                x=v_fit, y=fit_result.cont, mode='lines',
                line=dict(color='#888', width=1.2, dash='dot'),
                name='Obs continuum',
                hovertemplate='continuum = %{y:.4g}<extra></extra>',
            ))
            for j in range(fit_result.n_components):
                comp = fit_result.cont + fit_result.offset + fit_result.gaussian_components[j]
                fig.add_trace(go.Scatter(
                    x=v_fit, y=comp, mode='lines',
                    line=dict(color='#ff7f0e', width=1.2, dash='dash'),
                    name=f'Obs Gauss {j + 1}',
                    hovertemplate=f'Gauss {j + 1}<extra></extra>',
                ))
            fig.add_trace(go.Scatter(
                x=v_fit, y=fit_result.fit_total, mode='lines',
                line=dict(color='#2ca02c', width=2.0),
                name='Obs total fit',
                hovertemplate='fit = %{y:.4g}<extra></extra>',
            ))
            v_lo = float(obs_v_low if obs_v_low is not None else DEFAULT_OBS_V_LOW)
            v_hi = float(obs_v_high if obs_v_high is not None else DEFAULT_OBS_V_HIGH)
            for vlim, lbl in ((v_lo, 'line core low'), (v_hi, 'line core high')):
                fig.add_vline(x=vlim, line=dict(color='rgba(60,120,200,0.45)',
                                                width=1, dash='dot'))

    if not fig.data:
        if fit_error:
            return placeholder_fig(f'Observational spectrum: {fit_error}', theme=theme), None, fit_error
        if has_simline_request:
            if not state._grid:
                return placeholder_fig('Load a grid or line intensities', theme=theme), None, None
            if not state._simline:
                return placeholder_fig('Load line intensities on the Load tab',
                                       theme=theme), None, None
            return placeholder_fig('Select species and transition(s)', theme=theme), None, None
        if obs_path and str(obs_path).strip():
            return placeholder_fig('Enter a valid observational FITS path', theme=theme), None, None
        return placeholder_fig('Load model line data and/or an observational FITS cube',
                              theme=theme), None, None

    sp_html = format_species_html(species) if species else ''
    if n_simline == 1 and species:
        title = f'{sp_html} spectrum  [{simline_subtitle}]'
    elif n_simline > 1:
        title = f'{sp_html} — {n_simline} model transitions'
    elif fit_result is not None:
        title = f'Observed spectrum — {os.path.basename(fit_result.file_path)}'
    elif obs_overlay:
        title = 'Observed + model spectra'
    else:
        title = 'Spectra'

    if obs_overlay and n_simline > 0:
        title += ' + observation'
    elif fit_result is not None and not obs_overlay:
        title += ' (fit only)'

    layout_kw = {
        **_base_layout(theme),
        'height': 380,
        'title': dict(text=title, font=ps.title_font(t['title']),
                      x=0.02, xanchor='left'),
        'xaxis': dict(**_axis_style(theme),
                      title=dict(text='Velocity (km/s)', font=ps.axis_title_font()),
                      type='linear'),
        'yaxis': dict(**_axis_style(theme),
                      title=dict(text=_pv_spectrum_ylabel(pv_quantity, bunit),
                                 font=ps.axis_title_font()),
                      type='linear'),
        'showlegend': len(fig.data) > 1,
    }
    fig.update_layout(**layout_kw)
    summary = _obs_fit_summary_layout(fit_result) if fit_result else html.Div()
    if fit_error and not fit_result:
        summary = html.Span(fit_error, style={'color': '#d62728'})
    return fig, summary, fit_error


def fig_simline_spectrum(values, species, transitions, positions_text, theme='light'):
    """Backward-compatible wrapper (SimLine only, no observation)."""
    fig, _, _ = fig_spectra_plot(
        values, species, transitions, positions_text, theme=theme)
    return fig


def fig_simline_pv(values, species, transition, pos_min, pos_max, zscale,
                   colorscale, pv_quantity='intensity', theme='light'):
    """Position-velocity diagram from a SimLine PV FITS cube."""
    if not state._grid:
        return placeholder_fig('Load a grid or line intensities', theme=theme)
    if not state._simline:
        return placeholder_fig('Load line intensities on the Load tab', theme=theme)
    if isinstance(transition, (list, tuple)):
        transition = transition[0] if transition else None
    if not species or not transition:
        return placeholder_fig('Select species and transition', theme=theme)

    tokens = _tokens_from_values(values)
    if tokens is None:
        return placeholder_fig('No model file for this parameter combination', theme=theme)

    pv_quantity = pv_quantity or SIMLINE_DEFAULT_PV_QUANTITY
    fits_path = pv_fits_path(tokens, species, transition, quantity=pv_quantity)
    if not fits_path:
        return placeholder_fig('No PV FITS file for this transition', theme=theme)

    pos_range = None
    if pos_min is not None and pos_max is not None:
        try:
            p0, p1 = float(pos_min), float(pos_max)
            if np.isfinite(p0) and np.isfinite(p1):
                pos_range = (min(p0, p1), max(p0, p1))
        except (TypeError, ValueError):
            pos_range = None

    try:
        positions, velocities, data, header = ss.load_pv_diagram(
            fits_path, position_range=pos_range)
    except Exception as exc:
        return placeholder_fig(f'Could not read PV FITS: {exc}', theme=theme)

    zplot = np.asarray(data, dtype=float)
    bunit = ss.brightness_unit_from_header(header)
    if pv_quantity == 'tau':
        zplot, zmin, zmax = _apply_zscale(zplot, 'linear')
        z_label = '\u03c4'
        z_hover = '\u03c4 = %{z:.4g}'
        cbar_zscale = 'linear'
    elif zscale == 'log':
        zplot, zmin, zmax = _apply_zscale(zplot, 'log')
        z_label = f'log<sub>10</sub>(T<sub>mb</sub>) ({bunit})'
        z_hover = 'log<sub>10</sub> T<sub>mb</sub> = %{z:.4g}'
        cbar_zscale = 'log'
    else:
        zplot, zmin, zmax = _apply_zscale(zplot, 'linear')
        z_label = f'T<sub>mb</sub> ({bunit})'
        z_hover = 'T<sub>mb</sub> = %{z:.4g}'
        cbar_zscale = 'linear'
    tr_label = ss.transition_from_header(header) or _smli_transition_label(transition)
    sp_html = format_species_html(species)
    t = _theme_colors(theme)

    heat_kw = dict(
        x=positions, y=velocities, z=zplot,
        colorscale=colorscale or 'Inferno',
        colorbar=_contour_colorbar(z_label, theme=theme, zscale=cbar_zscale,
                                   compact=False),
        hovertemplate=(
            'offset = %{x:.3f}"<br>v = %{y:.3g} km/s'
            f'<br>{z_hover}<extra></extra>'
        ),
    )
    if zmin is not None:
        heat_kw.update(zmin=zmin, zmax=zmax, zauto=False)
    fig = go.Figure(go.Heatmap(**heat_kw))
    layout_kw = {
        **_base_layout(theme),
        'height': 520,
        'uirevision': f'pv|{cbar_zscale}|{_parse_plot_theme(theme)}',
        'title': dict(
            text=f'PV diagram — {sp_html} {tr_label}',
            font=ps.title_font(t['title']), x=0.02, xanchor='left'),
        'xaxis': dict(**_axis_style(theme),
                      title=dict(text='Position offset (arcsec)', font=ps.axis_title_font(t['font'])),
                      type='linear'),
        'yaxis': dict(**_axis_style(theme),
                      title=dict(text='Velocity (km/s)', font=ps.axis_title_font(t['font'])),
                      type='linear'),
    }
    fig.update_layout(**layout_kw)
    return fig
