#!/usr/bin/env python3
"""
PRISMA - PDR Results Interactive Simulation Mapping & Analysis
==============================================================

Interactive browser for KOSMA-tau / KoSens3D photodissociation-region (PDR)
model grids.

Unlike the original 3D-PDR explorer (which reads a single combined HDF5 file),
KoSens3D stores **one HDF5 file per model point**.  Each filename encodes the
model parameters:

    Model<tag>_DD_MM_FF_ZZ_CC_AA.hdf5
                |  |  |  |  |  |
                |  |  |  |  |  +-- AA : attenuation tag
                |  |  |  |  +----- CC : cosmic-ray ionisation rate  -> 10^(-CC) s^-1
                |  |  |  +-------- ZZ : metallicity                 -> 10^((ZZ-10)/10) Zsun
                |  |  +----------- FF : FUV field (Draine chi)      -> 10^(FF/10)
                |  +-------------- MM : clump mass                  -> 10^(MM/10) Msun
                +----------------- DD : gas density n_H             -> 10^(DD/10) cm^-3

When a filename does not follow that convention, grid values are read from the
HDF5 itself (``protdens``, ``cmass``, ``radm_ini``, ``metal``, ``cosray`` /
``zeta``).  A single imported model still loads; a set of such files still
builds a grid from whichever parameters vary.

The tool scans a directory of such files, works out which parameters vary,
and exposes one slider per varying parameter.  The current grid varies
density x FUV x CRIR (a 3-D cube) at fixed mass/metallicity, but the code is
written generically so that mass (or any other axis) can become a free
parameter without changes -- its slider simply appears once more than one
value is present on disk.

For each selected model the depth profiles (vs Av or n_H) of gas temperature,
H/H2, C+/C/CO and a set of custom species are plotted, mirroring the layout of
the original 3D-PDR explorer.

Usage:
    python app.py [--dir /path/to/pdrgrid_hdf5] [--recursive]
                  [--port 8050] [--host 127.0.0.1] [--debug]
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
import functools
import multiprocessing as mp
from fractions import Fraction
import os
import glob
import re
import shutil
import signal
import subprocess
import sys
import threading
import time

import numpy as np
import pandas as pd
from scipy.integrate import cumulative_trapezoid
import h5py

import dash
from dash import dcc, html, dash_table, Input, Output, State, ALL, MATCH
from dash.exceptions import PreventUpdate

_OrigDropdown = dcc.Dropdown


def _TallDropdown(*args, **kwargs):
    kwargs.setdefault('maxHeight', _DROPDOWN_MENU_MAX_HEIGHT)
    return _OrigDropdown(*args, **kwargs)


dcc.Dropdown = _TallDropdown
from plotly.colors import qualitative as pcq, sample_colorscale
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from prisma.core import grid_fit as gf
from prisma.core import grid_interp as gi
from prisma.core import model_config as mc
from prisma.core import simline_spectra as ss
from prisma.core import obs_spectrum_fits as osf
from prisma.core import cube_viewer as cv
from prisma.core import line_catalog as lc
from prisma.core import cr_attenuation as cra
from prisma.core import grid_naming as gn
from prisma.core import rgb_phase
from prisma.core import chem_network
from prisma import plot_style as ps
from prisma.core import map_fit_extras as mfe
from prisma.core import probe_ranking as pr
from prisma.core import atten_compare as ac
from prisma.core import transition_fronts as tf
from prisma.core import ice_composition as ic
from prisma.shell import update_check as uc
from prisma import state
from prisma.constants import (
    _COMPACT_CBAR_X, _COMPACT_FIG_MARGIN, _COMPACT_XDOMAIN, _COMPACT_YDOMAIN, _COMPACT_YSPAN,
    _CV_COL_HEIGHT, _CV_PPV_HEIGHT, _CV_SPEC_HEIGHT, _DROPDOWN_MENU_MAX_HEIGHT, _PARAM_IDX,
    _PLANE_AXIS_SHORT, APP_MAX_WIDTH, AV_FLOOR, CHEM_DEFAULT_NREAC, CHEM_DEFAULT_SPECIES, COLORS,
    COMPACT_FIG_HEIGHT, COMPACT_FIG_WIDTH, CONTOUR_DEFAULT_QUANTITY, CONTOUR_DIAGNOSTICS,
    CR_ATTEN_XAXIS_OPTIONS, CUBE_LINECAT_OPTIONS, CUBE_MAP_METRIC_OPTIONS, CUBE_SPEC_MODE_OPTIONS,
    CUBE_XAXIS_OPTIONS, DEFAULT_CONTOUR_PANEL_W, DEFAULT_CUBE_LINECAT, DEFAULT_CUBE_MAP_METRIC,
    DEFAULT_CUBE_SPEC_MODE, DEFAULT_CUSTOM, DEFAULT_DIR, DEFAULT_ERROR_DECIMATION,
    DEFAULT_ERROR_REL_THRESHOLD, DEFAULT_GRID_COLORMAP, DEFAULT_INTERP_METHOD, DEFAULT_INTERP_NX,
    DEFAULT_INTERP_NY, DEFAULT_OBS_V_HIGH, DEFAULT_OBS_V_LOW, DEFAULT_PLOT_THEME,
    DEFAULT_REACT_RANKING, ERROR_PANEL_CMAP, GRID_COLORMAP_OPTIONS, INT_CONTOUR_COLORS,
    INT_EXTRA_CONTOUR_WIDTH, INT_OBS_BOUNDARY_JTEMP, INT_SPAGHETTI_BAND_OPACITY,
    INT_SPAGHETTI_LINE_WIDTH, INTERP_METHOD_OPTIONS, N_PARAMS, NUM_INPUT_MAX, OBS_ROW_OPTIONS,
    PARAM_DEFS, PLOT_THEMES, PROBE_COLOR_OPTIONS, PROBE_METRIC_OPTIONS, PROBE_QUANTITY_OPTIONS,
    PROBE_TYPICAL_SPECIES, REACT_RANKING_OPTIONS, RGB_CHANNEL_COLORS, RGB_EXTRA_COLORS,
    RGB_EXTRA_DEFAULT_SPECIES, RGB_GRID_TRANSITION_OPTIONS, RGB_INT_TRANSITION_OPTIONS,
    SIMLINE_DEFAULT_IDEF, SIMLINE_DEFAULT_PV_QUANTITY, SIMLINE_DEFAULT_SPECIES,
    SIMLINE_IDEF_OPTIONS, SIMLINE_MAPFIT_IDEF_OPTIONS, SIMLINE_PV_QUANTITY_OPTIONS, SLICE_PLANES,
    UI_FONT, X_SHIFT_DIRECTION_OPTIONS, X_SHIFT_MATCH_RTOL, X_SHIFT_SCAN_DIRECTION
)
from prisma.core.axes import (
    _DASH_CYCLE, _parse_grid_colorscale, _parse_plot_theme, _parse_x_min, _RATE_YLABEL,
    _RATE_YLABEL_cooling, _RATE_YLABEL_heating, _REACT_YLABEL, _reaction_y_range, _temperature,
    _theme_colors, _x_array, _x_raw, _XLABELS, _xvals, add_h_h2_vline, find_h_h2_transition
)
from prisma.core.grid_access import (
    _chem_sample_path, _default_simline_transition, _grid_has_hdf5, _ie_plane_label,
    _intensity_unit_label, _plane_by_slot, _plane_title_plain, _quantity_axis_label,
    _simline_line_key_options, _simline_sample_path, _simline_transition_options,
    _smli_transition_label, _sp_transition_options, _tokens_from_values, _varying_param_keys,
    active_slice_planes, chem_file, current_file, pv_fits_path, read_smli_file, smli_file,
    tot_col_dens_hdf5_key
)
from prisma.core.profiles import get_model
from prisma.core.parallel_load import _start_load_pool, preload_models
from prisma.core.labels import (
    _atten_disp, _format_phys_number, _param_token_disp, _physical_param_value, _same_data_path,
    build_marks, chem_overlay_file, format_species_html, get_chem_model
)
from prisma.core.grid_stats import (
    _cell_edge_range, _cool_color, _COOL_NAME_DICT, _DISTINCT_PALETTE, _empty_panel_note,
    _FAMILY_DASHES, _GAS_GRAIN_HEAT_LABEL, _group_shares, _HC_AXES, _hc_default_axes,
    _hc_panel_titles, _hc_sym, _heat_color, _HEAT_NAME_DICT, _rate_column, _rate_total,
    _REGIME_COLORS, _regime_diff_grid, _select_panel, _top_n_rate_channels, atten_mass_fraction,
    species_abundance
)
from prisma.core.reactions import (
    _grid_reaction_shares, _parse_react_ranking, _reaction_legend_label,
    compute_reaction_contributions, get_reaction_data, select_top_reactions,
    sort_reactions_by_ranking
)
from prisma.core.spectra import (
    _C_UM_GHZ, _obs_fit_val_err, _pv_spectrum_hover_y, _pv_spectrum_ylabel, _run_obs_spectrum_fit,
    SPECTRAL_REGIMES
)
from prisma.core.cube_helpers import (
    _cv_channel_marks, _CV_CHMAP_COLS, _CV_CHMAP_ROW_PX, _cv_float, _cv_identify_window_lines,
    _cv_map_metric, _cv_row_selection, _cv_spec_mode, _cv_velocity_window, _fit_guess_values,
    _fmt_cv, _GUESS_KEYS, _is_auto_box, user_guesses
)
from prisma.core.slice_grids import (
    _apply_zscale, _as_str_list, _axis_label_contour, _axis_plot_coords,
    _build_intensity_line_contours, _contour_data_aspect, _default_rgb_grid_species,
    _default_rgb_line_keys, _family_profiles, _first_str, _grid_heat_cool_dataframes,
    _grid_rgb_transition_layers, _hc_x_title, _intensity_map_combos,
    _intensity_rgb_transition_layers, _interp_config, _interp_for, _load_cv_cube, _load_model_pair,
    _middle_token, _model_point_tokens, _native_abundance_grid, _native_intensity_grid,
    _overlay_variants_for_sliders, _param_def, _parse_error_decimation, _parse_error_rel_threshold,
    _parse_optional_float, _parse_rgb_conv_factors, _parse_shift_rtol, _parse_shift_scan_direction,
    _parse_spaghetti_contour_spec, _quantity_label, _resolve_simline_line, _rgb_slice_title,
    _shift_panel_colorbar_title, _slice_token_from_index, _token_list_from_sliders,
    build_intensity_slice_grid, build_overlay_slice_grid, build_slice_grid,
    build_slice_grids_for_quantities, find_nearest_contour_point, get_grid_scalar,
    read_hdf5_spectrum
)
from prisma.core.cr_profiles import (
    _cr_atten_onset, _cr_atten_profile_curve, _cr_atten_profile_label, _filepath_for_tokens,
    _plotly_log_range
)
from prisma.core.probe_jobs import (
    _probe_axis_tokens, _probe_float_list, _probe_heatmap_default_species, _probe_snapshot,
    _run_atten_impact_worker, _run_probe_ranking_worker
)
from prisma.core.abundance_pdf import (
    _abundance_xy, _apdf_split_title, _apdf_split_value, _APDF_X, _apdf_x_raw, _APDF_YLABEL,
    _binned_profile, _col_dens_profile_from_file, _grid_trend_data
)
from prisma.core.grid_scan import (
    _load_hdf5_simline, _scan_status_note, bootstrap_grid_from_chem, bootstrap_grid_from_simline,
    clear_chem, clear_chem_only_grid, clear_chem_overlay, clear_main_grid, clear_overlay,
    clear_simline, clear_simline_only_grid, clear_simline_overlay, run_map_fit_job, scan_chem,
    scan_chem_overlay, scan_directory, scan_overlay, scan_simline, scan_simline_hdf5,
    scan_simline_overlay
)


# --- CLI ----------------------------------------------------------------------


parser = argparse.ArgumentParser(description="PRISMA - PDR Results Interactive Simulation Mapping & Analysis")
parser.add_argument('--dir', default=DEFAULT_DIR, type=str,
                    help='Directory of per-model .hdf5 files, or a single .hdf5 model.')
parser.add_argument('--recursive', action='store_true',
                    help='Search the directory tree recursively for .hdf5 files.')
parser.add_argument('--port',  default=8050, type=int)
parser.add_argument('--host',  default='127.0.0.1')
parser.add_argument('--debug', action='store_true')
parser.add_argument('--browser', action='store_true',
                    help='serve to a browser tab instead of the PRISMA app window')
parser.add_argument('--install', action='store_true',
                    help='add PRISMA (with its icon) to the Linux applications menu and exit')
parser.add_argument('--load-workers', default=4, type=int,
                    help='processes reading model HDF5 files in parallel (1 = sequential; '
                         'Linux only)')
args, _ = parser.parse_known_args()

if args.install and __name__ == '__main__':
    from prisma.shell import desktop_window
    print('PRISMA added to the applications menu: '
          + desktop_window.install_desktop_entry())
    sys.exit(0)


# --- Constants ----------------------------------------------------------------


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


# --- Server-side data store ---------------------------------------------------
# Single global dict (last loaded directory wins).  For multi-user deployments
# move this into flask_caching keyed by session.


# --- Grid scanning ------------------------------------------------------------


# --- Profile reading ----------------------------------------------------------


# --- Parallel model reading ------------------------------------------------------


# ======================================================================
# KoSens grid-integrated heating / cooling vs CRIR  +  abundance PDF
# (ports of grid_functions.py plot_*_vs_crir and
#  universal_plot_functions.plot_abundance_pdf, matplotlib -> Plotly)
# ======================================================================


def _apply_crir_layout(fig, theme, height, title='', legends='single'):
    """Shared theming for the multi-panel CRIR / PDF figures.

    ``legends``: ``'heat_cool'`` draws two separate legends (heating above,
    cooling below) on the right; ``'single'`` one right-side legend;
    ``'none'`` hides it. Traces opt in via ``legend='legend'`` / ``'legend2'``.
    """
    t = _theme_colors(theme)
    right = 228 if legends in ('single', 'heat_cool') else 78
    fig.update_layout(
        paper_bgcolor=t['paper_bg'], plot_bgcolor=t['plot_bg'],
        font=ps.layout_font(t['font']), height=height,
        margin=dict(l=74, r=right, t=98, b=62),
    )
    common = dict(bgcolor=t['legend_bg'], borderwidth=1,
                  bordercolor=t['legend_border'], font=ps.legend_font(t['font']),
                  orientation='v', itemsizing='constant', itemwidth=36)
    if legends == 'heat_cool':
        # Heating grows down from the top, cooling grows up from the bottom; the
        # figure must be tall enough for both, or the cooling box covers heating rows.
        # ponytail: ~29 px per legend row at the theme legend font.
        rows = len({(tr.legend or 'legend', tr.name) for tr in fig.data
                    if tr.showlegend is not False and tr.name})
        fig.update_layout(height=max(height, 29 * rows + 250))
        fig.update_layout(
            showlegend=True,
            legend=dict(**common, title_text='<b>Heating</b>',
                        xref='paper', x=1.02, xanchor='left',
                        yref='paper', y=1.0, yanchor='top'),
            legend2=dict(**common, title_text='<b>Cooling</b>',
                         xref='paper', x=1.02, xanchor='left',
                         yref='paper', y=0.0, yanchor='bottom'),
        )
    elif legends == 'single':
        fig.update_layout(
            showlegend=True,
            legend=dict(**common, xref='paper', x=1.012, xanchor='left',
                        yref='paper', y=1.0, yanchor='top'),
        )
    else:
        fig.update_layout(showlegend=False)
    fig.update_xaxes(showgrid=True, gridcolor=t['grid'], zeroline=False,
                     linecolor=t['axis_line'], mirror=True,
                     tickfont=ps.tick_font(t['font']))
    fig.update_yaxes(showgrid=True, gridcolor=t['grid'], zeroline=False,
                     linecolor=t['axis_line'], mirror=True,
                     tickfont=ps.tick_font(t['font']))
    _apply_title_box(fig, title, theme, yshift=34)
    return fig


def fig_heat_cool_share_bars(datasets, densities, min_rate=0.0, min_points=2,
                             top_n=None, label_min=10.0, theme='light'):
    """Stacked % share of each channel in total heating (top) / cooling (bottom) vs x.

    KoSens ``plot_heating_cooling_share_bars``: ``datasets`` = ``[(label, data), …]``
    from ``_grid_heat_cool_dataframes`` (main grid, then the attenuated overlay).
    At each x value the grids stand side by side, the first plain, the next hatched.
    Share = |rate| / Σ|rates| of that model.  The stacked channels are those the
    absolute figure draws for the first grid; the rest of the total is grey "Other".
    Heating keeps the line-figure colours; cooling takes palette colours heating
    does not use.
    """
    dens_list = [float(d) for d in (densities or [])]
    datasets = [(lbl, d) for lbl, d in datasets if d]
    if not dens_list or not datasets:
        return placeholder_fig('Select at least one panel value', theme=theme)
    first = datasets[0][1]
    x_sym = _hc_sym(first['x_key'])
    rows_all = np.concatenate([o for o in (_select_panel(first, d)[0] for d in dens_list)
                               if o is not None] or [np.array([], dtype=int)])
    shown, colour = {}, {}
    for kind in ('heat', 'cool'):
        cols = list(first[kind])
        keep = [c for c in cols if first[kind][c].size
                and np.nanmax(np.abs(first[kind][c])) >= min_rate
                and any(int(np.sum(np.abs(first[kind][c][o]) >= min_rate)) >= min_points
                        for o in (_select_panel(first, d)[0] for d in dens_list)
                        if o is not None)]
        shown[kind] = _top_n_rate_channels(first[kind], keep, rows_all, top_n, min_rate)
        if kind == 'heat':
            for c in shown[kind]:
                colour['heat', c] = _DISTINCT_PALETTE[cols.index(c) % len(_DISTINCT_PALETTE)]
    used = {colour['heat', c].lower() for c in shown['heat']}
    free = iter(c for c in _DISTINCT_PALETTE if c.lower() not in used)
    for c in shown['cool']:
        colour['cool', c] = next(free, '#888888')

    n_cols = len(dens_list)
    fig = make_subplots(rows=2, cols=n_cols, shared_yaxes=True, shared_xaxes=True,
                        subplot_titles=_hc_panel_titles(first, dens_list),
                        vertical_spacing=0.09, horizontal_spacing=0.04)
    width = 0.88 / len(datasets)
    patterns = ['', '/', 'x', '.']
    seen = set()
    for row, kind in enumerate(('heat', 'cool'), start=1):
        names = _HEAT_NAME_DICT if kind == 'heat' else _COOL_NAME_DICT
        legend = 'legend' if kind == 'heat' else 'legend2'
        for ci, n_val in enumerate(dens_list, start=1):
            for k, (label, data) in enumerate(datasets):
                order, x = _select_panel(data, n_val)
                if order is None:
                    continue
                mat = np.abs(np.array([data[kind][c][order] for c in data[kind]], float))
                total = np.nansum(mat, axis=0)
                xpos = np.arange(len(order)) + (k - (len(datasets) - 1) / 2) * (width + 0.01)
                bottom = np.zeros(len(order))
                for c in shown[kind] + ['_other']:
                    if c == '_other':
                        v = np.clip(100.0 - bottom, 0, None)
                        name, color = 'Other', '#d9d9d9'
                    else:
                        if c not in data[kind]:
                            continue
                        with np.errstate(invalid='ignore', divide='ignore'):
                            v = np.nan_to_num(100.0 * np.abs(data[kind][c][order]) / total)
                        name, color = names.get(c, c), colour[kind, c]
                    key = (kind, c)
                    text = [f'{vi:.0f}%' if label_min is not None and vi >= label_min
                            and c != '_other' else '' for vi in v]
                    fig.add_trace(go.Bar(
                        x=xpos, y=v, base=bottom, width=width, name=name,
                        marker=dict(color=color, line=dict(color='black', width=0.4),
                                    pattern=dict(shape=patterns[k % len(patterns)])),
                        text=text, textposition='inside', insidetextanchor='middle',
                        textfont=dict(size=10), legendgroup=f'{kind}:{c}',
                        showlegend=key not in seen, legend=legend,
                        customdata=np.stack([x, np.full(len(x), k)], axis=-1),
                        hovertemplate=(f'{label}<br>{name}: %{{y:.1f}}%<br>'
                                       f'log {x_sym} = %{{customdata[0]:.2f}}'
                                       '<extra></extra>')),
                        row=row, col=ci)
                    seen.add(key)
                    bottom = bottom + v
            ticks = _select_panel(first, n_val)[1]
            if ticks is not None:
                fig.update_xaxes(tickvals=list(range(len(ticks))),
                                 ticktext=[f'{t:.1f}' for t in ticks], row=row, col=ci)
            if row == 2:
                fig.update_xaxes(title_text=_hc_x_title(first), row=2, col=ci)
    fig.update_layout(barmode='overlay', bargap=0.1)
    fig.update_yaxes(range=[0, 100], row=1, col=1, title_text='Heating share [%]')
    fig.update_yaxes(range=[0, 100], row=2, col=1, title_text='Cooling share [%]')
    title = f'Heating / cooling share per channel vs {x_sym}'
    if len(datasets) > 1:
        title += '  ·  ' + '  vs  '.join(
            f'{lbl} ({"plain" if k == 0 else "hatched"})' for k, (lbl, _d) in enumerate(datasets))
    return _apply_crir_layout(fig, theme, height=900, legends='heat_cool', title=title)


def fig_rate_regime_boundary(data, label_1, label_2, kind='heat', data_atten=None,
                             y_label='log\u2081\u2080(n) [cm\u207B\u00B3]', x_lim=None,
                             y_lim=None, theme='light'):
    """Where does ``label_1`` beat ``label_2``? KoSens ``plot_rate_regime_boundary``.

    One flat cell per model on the (x, y) grid: blue ``label_1 < label_2``, red
    ``label_1 > label_2``.  With the attenuated grid (``data_atten``) cells whose
    dominant channel flips are orange (``label_2`` → ``label_1`` when ζ is
    attenuated, e.g. PE → CR) or magenta (the reverse).  ``label_2='all'`` draws
    one panel per other channel.  ``x_lim`` / ``y_lim`` (log10) are widened to
    whole cells.
    """
    if not data or label_1 not in data[kind]:
        return placeholder_fig('Pick a channel present in this grid', theme=theme)
    block = data[kind]
    others = ([c for c in block if c != label_1 and np.any(np.isfinite(block[c]) & (block[c] != 0))]
              if label_2 == 'all' else [label_2])
    others = [c for c in others if c in block]
    if not others:
        return placeholder_fig('Pick a second channel', theme=theme)
    names = _HEAT_NAME_DICT if kind == 'heat' else _COOL_NAME_DICT
    xs, ys = np.unique(np.round(data['x'], 6)), np.unique(np.round(data['y'], 6))
    n_cols = min(3, len(others))
    n_rows = int(np.ceil(len(others) / n_cols))
    fig = make_subplots(rows=n_rows, cols=n_cols,
                        subplot_titles=[f'{names.get(label_1, label_1)} vs {names.get(c, c)}'
                                        for c in others],
                        horizontal_spacing=0.08, vertical_spacing=0.12)
    scale = [[b / 4, c] for i, c in enumerate(_REGIME_COLORS) for b in (i, i + 1)]  # stepped
    present = set()
    for p, other in enumerate(others):
        row, col = p // n_cols + 1, p % n_cols + 1
        diff = _regime_diff_grid(data, kind, label_1, other, xs, ys)
        regime = np.where(np.isfinite(diff), (diff > 0).astype(float), np.nan)
        if data_atten:
            d_att = _regime_diff_grid(data_atten, kind, label_1, other, xs, ys)
            regime = np.where((diff < 0) & (d_att > 0), 2.0, regime)
            regime = np.where((diff > 0) & (d_att < 0), 3.0, regime)
        present |= {int(v) for v in np.unique(regime[np.isfinite(regime)])}
        fig.add_trace(go.Heatmap(
            x=xs, y=ys, z=regime, zmin=-0.5, zmax=3.5, colorscale=scale, showscale=False,
            opacity=0.75, xgap=1, ygap=1, customdata=diff,
            hovertemplate=(f'log {_hc_sym(data["x_key"])} = %{{x:.2f}}<br>'
                           f'log {_hc_sym(data["y_key"])} = %{{y:.2f}}<br>'
                           'rate₁ − rate₂ = %{customdata:.3g}<extra></extra>')),
            row=row, col=col)
        fig.update_xaxes(title_text=_hc_x_title(data) if row == n_rows else None,
                         range=_cell_edge_range(xs, x_lim), row=row, col=col)
        fig.update_yaxes(title_text=y_label if col == 1 else None,
                         range=_cell_edge_range(ys, y_lim), row=row, col=col)
    l1 = names.get(label_1, label_1)
    l2 = names.get(label_2, label_2) if label_2 != 'all' else 'other'
    legend = {1: f'{l1} > {l2}', 0: f'{l1} < {l2}',
              2: f'{l2} \u2192 {l1} (\u03B6 atten.)', 3: f'{l1} \u2192 {l2} (\u03B6 atten.)'}
    for k, text in legend.items():
        if k in present:
            fig.add_trace(go.Scatter(x=[None], y=[None], mode='markers', name=text,
                                     marker=dict(symbol='square', size=14,
                                                 color=_REGIME_COLORS[k])))
    kind_name = 'heating' if kind == 'heat' else 'cooling'
    title = f'Dominant {kind_name} channel per model'
    if data_atten:
        title += '  ·  orange / magenta: flips when ζ is attenuated'
    return _apply_crir_layout(fig, theme, height=max(520, 420 * n_rows), legends='single',
                              title=title)


def _legend_box(fig, name, color, group, legend='legend'):
    """Legend-only filled square for a stacked-area layer (click toggles ``group``)."""
    fig.add_trace(go.Scatter(
        x=[None], y=[None], mode='markers', name=name, legend=legend, legendgroup=group,
        marker=dict(symbol='square', size=13, color=color,
                    line=dict(color='#1f1f1f', width=0.6))))


def fig_heating_contributions_vs_crir(data, densities, threshold=0.01, theme='light'):
    """Normalized stacked heating (0->+1) / cooling (0->-1) contributions vs x."""
    dens_list = [float(d) for d in (densities or [])]
    if not dens_list:
        return placeholder_fig('Select at least one panel value', theme=theme)
    t = _theme_colors(theme)
    n_cols = len(dens_list)
    titles = _hc_panel_titles(data, dens_list)
    fig = make_subplots(rows=1, cols=n_cols, shared_yaxes=True,
                        subplot_titles=titles, horizontal_spacing=0.05)
    heat_cols = list(data['heat'].keys())
    cool_cols = list(data['cool'].keys())
    seen = set()
    boxes = []  # legend squares, added after every fill (tonexty fills to the previous trace)
    for ci, n_val in enumerate(dens_list, start=1):
        order, x = _select_panel(data, n_val)
        if order is None:
            _empty_panel_note(fig, 1, ci)
            fig.update_xaxes(title_text=_hc_x_title(data), row=1, col=ci)
            continue

        def _stack(cols, dct, color_fn, name_dict, sign, prefix, legend_id):
            fig.add_trace(go.Scatter(x=x, y=np.zeros_like(x, dtype=float), mode='lines',
                          line=dict(width=0), hoverinfo='skip', showlegend=False),
                          row=1, col=ci)
            total = np.nansum([dct[c][order] for c in cols], axis=0)
            total = np.where(total == 0.0, np.nan, total)
            cum = np.zeros(len(x), dtype=float)
            for i, c in enumerate(cols):
                frac = np.nan_to_num(dct[c][order] / total, nan=0.0,
                                     posinf=0.0, neginf=0.0)
                if np.nanmax(frac) < threshold:
                    continue
                cum = cum + sign * frac
                key = prefix + c
                if key not in seen:
                    boxes.append((name_dict.get(c, c), color_fn(c, i), key, legend_id))
                seen.add(key)
                fig.add_trace(go.Scatter(
                    x=x, y=cum.copy(), mode='lines',
                    line=dict(width=0.55, color='#1f1f1f'),
                    fill='tonexty', fillcolor=color_fn(c, i),
                    name=name_dict.get(c, c), legendgroup=key, showlegend=False,
                    legend=legend_id, customdata=frac,
                    hovertemplate=name_dict.get(c, c) + ': %{customdata:.2f}<extra></extra>'),
                    row=1, col=ci)

        _stack(heat_cols, data['heat'], _heat_color, _HEAT_NAME_DICT, 1.0, 'h:', 'legend')
        _stack(cool_cols, data['cool'], _cool_color, _COOL_NAME_DICT, -1.0, 'c:', 'legend2')
        fig.add_hline(y=0.0, line=dict(color=t['axis_line'], width=1.2), row=1, col=ci)
        fig.update_yaxes(range=[-1.05, 1.05], row=1, col=ci)
        fig.update_xaxes(title_text=_hc_x_title(data), row=1, col=ci)
    for box in boxes:
        _legend_box(fig, *box)
    fig.update_yaxes(title_text='Normalized contribution (heat +, cool \u2212)', row=1, col=1)
    return _apply_crir_layout(fig, theme, height=640, legends='heat_cool',
                              title='Normalized heating / cooling contributions vs '
                              + _hc_sym(data['x_key']))


def _seq_colours(n, theme='light'):
    """``n`` colours along Plasma, without the end that vanishes on the background
    (yellow on white, dark blue on black)."""
    lo, hi = (0.0, 0.85) if _parse_plot_theme(theme) == 'light' else (0.2, 1.0)
    return sample_colorscale('Plasma', list(np.linspace(lo, hi, n)) if n > 1 else [lo])


def fig_family_profiles(fam, species, mode, context='fH2', theme='light'):
    """Three-panel depth profiles of a model family (``_family_profiles`` data).

    Colour = model (sequential over the varying parameter); in the middle panel the
    line style = reaction (solid, dashed, dotted, …; markers from the 7th on).
    """
    if not fam:
        return placeholder_fig('No chemistry models for the current slider selection',
                               theme=theme)
    t = _theme_colors(theme)
    ctx_title = ('f<sub>H₂</sub> = 2n(H₂)/n<sub>H</sub>' if context == 'fH2'
                 else f'x({format_species_html(context)})')
    verb = 'destruction' if mode == 'destruction' else 'formation'
    fig = make_subplots(rows=1, cols=3, horizontal_spacing=0.08, subplot_titles=[
        ctx_title, f'{format_species_html(species)} {verb}: local share',
        f'x({format_species_html(species)})'])
    sym = _hc_sym(fam['vary'])
    for m, c in zip(fam['models'], _seq_colours(len(fam['models']), theme)):
        name = f'log₁₀({sym}) = {m["value"]:.2f}'
        grp = f'm{m["value"]}'
        for col, y in ((1, m['ctx']), (3, m['x'])):
            if y is not None:
                fig.add_trace(go.Scatter(
                    x=m['av'], y=y, mode='lines', line=dict(color=c, width=2), name=name,
                    legendgroup=grp, showlegend=col == 3, legend='legend',
                    hovertemplate=f'{name}<br>A_V=%{{x:.3g}}<br>%{{y:.3g}}<extra></extra>'),
                    row=1, col=col)
        for k, lab in enumerate(fam['shown']):
            y = m['local'].get(lab)
            if y is None:
                continue
            fig.add_trace(go.Scatter(
                x=m['av'], y=y, mode='lines+markers' if k >= len(_FAMILY_DASHES) else 'lines',
                line=dict(color=c, width=1.8, dash=_FAMILY_DASHES[k % len(_FAMILY_DASHES)]),
                marker=dict(symbol=k, size=6, maxdisplayed=12), legendgroup=grp,
                showlegend=False, name=name,
                hovertemplate=(f'{lab}<br>{name}<br>A_V=%{{x:.3g}}<br>share=%{{y:.3f}}'
                               '<extra></extra>')), row=1, col=2)
    for k, lab in enumerate(fam['shown']):  # line-style key, in the second legend
        fig.add_trace(go.Scatter(
            x=[None], y=[None], name=lab, legend='legend2',
            mode='lines+markers' if k >= len(_FAMILY_DASHES) else 'lines',
            line=dict(color=t['font'], width=1.8,
                      dash=_FAMILY_DASHES[k % len(_FAMILY_DASHES)]),
            marker=dict(symbol=k, size=6, color=t['font'])))
    fig.update_xaxes(title_text='A<sub>V</sub> from surface (mag)')
    fig.update_yaxes(range=[-0.03, 1.03], row=1, col=2)
    fig.update_yaxes(type='log', exponentformat='power', row=1, col=3)
    if context != 'fH2':
        fig.update_yaxes(type='log', exponentformat='power', row=1, col=1)
    fixed = ', '.join(f'{_hc_sym(k)} = {v:.3g}' for k, v in fam['fixed'])
    fig = _apply_crir_layout(fig, theme, height=520, legends='heat_cool',
                             title=f'{format_species_html(species)} along {sym}'
                             + (f'  ({fixed})' if fixed else ''))
    fig.update_layout(legend_title_text='<b>Models</b>',
                      legend2_title_text='<b>Reactions</b>')
    return fig


def fig_reaction_shares_vs_param(form, destr, panels, species, top_n=3, theme='light',
                                 style='area'):
    """Normalized reaction shares vs x, one panel per value of the panel parameter.

    Reaction analogue of ``fig_heating_contributions_vs_crir``: formation shares
    stack 0 → +1, destruction 0 → −1 (``_grid_reaction_shares`` data).  A reaction
    is drawn when it is among the ``top_n`` largest shares in at least one model of
    the shown panels; the rest of each model's total is the grey "Other" layer, so
    every stack reaches ±1 and nothing is hidden.  ``style='lines'`` draws each share
    (and "Other") as its own line with markers instead of stacking them.
    """
    vals = [float(v) for v in (panels or [])]
    ref = form or destr
    if not vals or not ref:
        return placeholder_fig('Select at least one panel value', theme=theme)
    t = _theme_colors(theme)
    fig = make_subplots(rows=1, cols=len(vals), shared_yaxes=True,
                        subplot_titles=_hc_panel_titles(ref, vals), horizontal_spacing=0.05)
    shown = {}
    for kind, data in (('form', form), ('destr', destr)):
        if not data:
            continue
        rows = np.concatenate([o for o in (_select_panel(data, v)[0] for v in vals)
                               if o is not None] or [np.array([], dtype=int)])
        shown[kind] = _top_n_rate_channels(data['shares'], list(data['shares']), rows,
                                           top_n, 0.0)
    # One colour per reaction label, shared by formation and destruction; the
    # 20-colour palette is extended so >20 reactions do not repeat a colour.
    def _visible(c):  # near-black / near-white fills vanish in the dark / light theme
        r, g, b = (int(c[i:i + 2], 16) / 255 for i in (1, 3, 5))
        return 0.12 < 0.2126 * r + 0.7152 * g + 0.0722 * b < 0.9

    palette = [c for c in dict.fromkeys(
        c.lower() for c in _DISTINCT_PALETTE + pcq.Dark24 + pcq.Light24) if _visible(c)]
    colour = {lab: palette[i % len(palette)]
              for i, lab in enumerate(dict.fromkeys(shown.get('form', [])
                                                     + shown.get('destr', [])))}
    seen = set()
    boxes = []  # legend squares, added after every fill (tonexty fills to the previous trace)
    for ci, v in enumerate(vals, start=1):
        for kind, data, sign, legend in (('form', form, 1.0, 'legend'),
                                         ('destr', destr, -1.0, 'legend2')):
            if not data:
                continue
            order, x = _select_panel(data, v)
            if order is None:
                continue
            lines = style == 'lines'
            if not lines:
                fig.add_trace(go.Scatter(x=x, y=np.zeros(len(x)), mode='lines',
                                         line=dict(width=0), hoverinfo='skip',
                                         showlegend=False), row=1, col=ci)
            cum = np.zeros(len(x))
            for lab in shown[kind] + ['_other']:
                if lab == '_other':
                    frac = np.clip(1.0 - cum * sign, 0.0, None)
                    name, color = 'Other', t['muted']
                else:
                    frac = data['shares'][lab][order]
                    name, color = lab, colour[lab]
                cum = cum + sign * frac
                key = (kind, lab)
                if lines:
                    fig.add_trace(go.Scatter(
                        x=x, y=sign * frac, mode='lines+markers', name=name, legend=legend,
                        line=dict(width=2, color=color), marker=dict(size=7, color=color),
                        legendgroup=f'{kind}:{lab}', showlegend=key not in seen,
                        customdata=100.0 * frac,
                        hovertemplate=f'{name}: %{{customdata:.1f}}%<extra></extra>'),
                        row=1, col=ci)
                    seen.add(key)
                    continue
                if key not in seen:
                    boxes.append((name, color, f'{kind}:{lab}', legend))
                fig.add_trace(go.Scatter(
                    x=x, y=cum.copy(), mode='lines', line=dict(width=0.55, color='#1f1f1f'),
                    fill='tonexty', fillcolor=color, name=name, legend=legend,
                    legendgroup=f'{kind}:{lab}', showlegend=False,
                    customdata=100.0 * frac,
                    hovertemplate=f'{name}: %{{customdata:.1f}}%<extra></extra>'),
                    row=1, col=ci)
                seen.add(key)
        fig.add_hline(y=0.0, line=dict(color=t['axis_line'], width=1.2), row=1, col=ci)
        fig.update_xaxes(title_text=_hc_x_title(ref), row=1, col=ci)
    for box in boxes:
        _legend_box(fig, *box)
    fig.update_yaxes(range=[-1.05, 1.05])
    fig.update_yaxes(title_text='Share of total rate (formation +, destruction −)',
                     row=1, col=1)
    fig = _apply_crir_layout(
        fig, theme, height=640, legends='heat_cool',
        title=f'{format_species_html(species)}: reaction shares vs {_hc_sym(ref["x_key"])}')
    fig.update_layout(legend_title_text='<b>Formation</b>',
                      legend2_title_text='<b>Destruction</b>')
    return fig


def fig_absolute_heating_cooling_vs_crir(data, densities, min_rate=0.0,
                                         min_points=2, show_totals=True, theme='light',
                                         top_n=None):
    """Absolute heating (top row) and cooling (bottom row) vs x, log y."""
    dens_list = [float(d) for d in (densities or [])]
    if not dens_list:
        return placeholder_fig('Select at least one panel value', theme=theme)
    heat_cols = list(data['heat'].keys())
    cool_cols = list(data['cool'].keys())
    heat_cmap = {c: _DISTINCT_PALETTE[i % len(_DISTINCT_PALETTE)]
                 for i, c in enumerate(heat_cols)}
    cool_cmap = {c: _DISTINCT_PALETTE[i % len(_DISTINCT_PALETTE)]
                 for i, c in enumerate(cool_cols)}
    heat_keep = [c for c in heat_cols
                 if data['heat'][c].size and np.nanmax(np.abs(data['heat'][c])) >= min_rate]
    cool_keep = [c for c in cool_cols
                 if data['cool'][c].size and np.nanmax(np.abs(data['cool'][c])) >= min_rate]
    heat_all, cool_all = list(heat_keep), list(cool_keep)
    if top_n:
        rows = np.concatenate([o for o in (_select_panel(data, d)[0] for d in dens_list)
                               if o is not None] or [np.array([], dtype=int)])
        heat_keep = _top_n_rate_channels(data['heat'], heat_keep, rows, top_n, min_rate)
        cool_keep = _top_n_rate_channels(data['cool'], cool_keep, rows, top_n, min_rate)
    n_cols = len(dens_list)
    titles = _hc_panel_titles(data, dens_list)
    fig = make_subplots(rows=2, cols=n_cols, shared_xaxes=True, shared_yaxes='rows',
                        subplot_titles=titles, vertical_spacing=0.09,
                        horizontal_spacing=0.05)
    seen = set()
    for ci, n_val in enumerate(dens_list, start=1):
        order, x = _select_panel(data, n_val)
        if order is None:
            _empty_panel_note(fig, 1, ci)
            _empty_panel_note(fig, 2, ci)
            fig.update_xaxes(title_text=_hc_x_title(data), row=2, col=ci)
            continue
        for c in heat_keep:
            vals = np.abs(data['heat'][c][order])
            vals = np.where(vals >= min_rate, vals, np.nan)
            if int(np.sum(np.isfinite(vals))) < min_points:
                continue
            key = 'h:' + c
            show = key not in seen
            seen.add(key)
            fig.add_trace(go.Scatter(x=x, y=vals, mode='lines+markers',
                          line=dict(color=heat_cmap[c], width=2.2),
                          marker=dict(size=5),
                          name=_HEAT_NAME_DICT.get(c, c), legendgroup=key,
                          showlegend=show, legend='legend'), row=1, col=ci)
        if show_totals:
            tot = np.abs(np.nansum([data['heat'][c][order] for c in heat_all], axis=0))
            tot = np.where(tot >= min_rate, tot, np.nan)
            fig.add_trace(go.Scatter(x=x, y=tot, mode='lines',
                          line=dict(color='#111111', width=3),
                          name='Total heating', legendgroup='tot_h',
                          showlegend='tot_h' not in seen, legend='legend'),
                          row=1, col=ci)
            seen.add('tot_h')
        for c in cool_keep:
            vals = np.abs(data['cool'][c][order])
            vals = np.where(vals >= min_rate, vals, np.nan)
            if int(np.sum(np.isfinite(vals))) < min_points:
                continue
            key = 'c:' + c
            show = key not in seen
            seen.add(key)
            fig.add_trace(go.Scatter(x=x, y=vals, mode='lines+markers',
                          line=dict(color=cool_cmap[c], width=2.2, dash='dash'),
                          marker=dict(size=5, symbol='square'),
                          name=_COOL_NAME_DICT.get(c, c), legendgroup=key,
                          showlegend=show, legend='legend2'), row=2, col=ci)
        if show_totals:
            tot = np.abs(np.nansum([data['cool'][c][order] for c in cool_all], axis=0))
            tot = np.where(tot >= min_rate, tot, np.nan)
            fig.add_trace(go.Scatter(x=x, y=tot, mode='lines',
                          line=dict(color='#111111', width=3),
                          name='Total cooling', legendgroup='tot_c',
                          showlegend='tot_c' not in seen, legend='legend2'),
                          row=2, col=ci)
            seen.add('tot_c')
        fig.update_xaxes(title_text=_hc_x_title(data), row=2, col=ci)
    for ci in range(1, n_cols + 1):
        fig.update_yaxes(type='log', row=1, col=ci)
        fig.update_yaxes(type='log', row=2, col=ci)
    fig.update_yaxes(title_text='Heating [erg s\u207B\u00B9]', row=1, col=1)
    fig.update_yaxes(title_text='Cooling [erg s\u207B\u00B9]', row=2, col=1)
    return _apply_crir_layout(fig, theme, height=980, legends='heat_cool',
                              title='Absolute heating (top) and cooling (bottom) vs '
                              + _hc_sym(data['x_key']))


# --- Abundance PDF ----------------------------------------------------------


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


def fig_grid_trend(data, quantity, x_param, line_param, theme='light'):
    """Grid scalar vs ``x_param``, one line per ``line_param`` value (H3+ report Fig. 7 right).

    Log y axis: non-positive values cannot be drawn there and are left out by Plotly.
    """
    if not data:
        return placeholder_fig('No models for the current slider selection', theme=theme)
    t = _theme_colors(theme)
    lines = np.unique(data['line'])
    colours = _seq_colours(len(lines), theme)
    sym = _hc_sym(line_param)
    fig = go.Figure()
    for v, c in zip(lines, colours):
        m = data['line'] == v
        order = np.argsort(data['x'][m])
        fig.add_trace(go.Scatter(
            x=data['x'][m][order], y=data['val'][m][order], mode='lines+markers',
            name=f'log₁₀({sym}) = {v:.2f}', line=dict(color=c, width=2),
            marker=dict(size=7, color=c)))
    fig.update_layout(**_base_layout(theme))
    fig.update_layout(height=460, title=_quantity_label(quantity),
                      xaxis_title=_axis_label_contour(_param_def(x_param)),
                      yaxis_title=_quantity_label(quantity), yaxis_type='log',
                      yaxis_exponentformat='power',
                      legend=dict(bgcolor=t['legend_bg']))
    return fig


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


# --- Label helpers ------------------------------------------------------------


# --- Figure styling -----------------------------------------------------------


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


def fig_tgas(model, overlay, xvar, xscale, yscale, theme='light',
             x_min=None):
    xv, xl, xt, xr = _xvals(model, xvar, xscale, x_min=x_min)
    xvo = _x_array(overlay, xvar, xscale, x_min=x_min) if overlay else None
    fig = go.Figure()
    _line(fig, xv, _temperature(model, 'tgas', yscale), COLORS[0], 'T<sub>gas</sub>')
    _line(fig, xv, _temperature(model, 'tdust', yscale), COLORS[1], 'T<sub>dust</sub>', dash='dot')
    if overlay:
        _line(fig, xvo, _temperature(overlay, 'tgas', yscale), COLORS[0], 'T<sub>gas</sub>', overlay=True)
        _line(fig, xvo, _temperature(overlay, 'tdust', yscale), COLORS[1], 'T<sub>dust</sub>', overlay=True)
    _apply_layout(fig, 'Gas / Dust Temperature', xl, xt, xr, 'T (K)', yscale, theme=theme,
                  uirevision_extra=f'{xvar}|{_parse_x_min(x_min)}')
    return fig


def _fig_species(model, overlay, xvar, xscale, yscale, specs, title, theme='light',
                 x_min=None):
    xv, xl, xt, xr = _xvals(model, xvar, xscale, x_min=x_min)
    xvo = _x_array(overlay, xvar, xscale, x_min=x_min) if overlay else None
    fig = go.Figure()
    for name, color in specs:
        _line(fig, xv, species_abundance(model, name, yscale), color, format_species_html(name))
    if overlay:
        for name, color in specs:
            _line(fig, xvo, species_abundance(overlay, name, yscale), color,
                  format_species_html(name), overlay=True)
    _apply_layout(fig, title, xl, xt, xr, 'x(species)', yscale, theme=theme,
                  uirevision_extra=f'{xvar}|{_parse_x_min(x_min)}')
    return fig


def fig_h_h2(model, overlay, xvar, xscale, yscale, theme='light',
             x_min=None):
    return _fig_species(model, overlay, xvar, xscale, yscale,
                        [('H', COLORS[0]), ('H2', COLORS[1])], 'H / H<sub>2</sub>',
                        theme=theme, x_min=x_min)


def fig_cplus_c_co(model, overlay, xvar, xscale, yscale, theme='light',
                   x_min=None):
    return _fig_species(model, overlay, xvar, xscale, yscale,
                        [('C+', COLORS[3]), ('C', COLORS[2]), ('CO', COLORS[0])],
                        'C<sup>+</sup> / C / CO', theme=theme, x_min=x_min)


def fig_custom(model, overlay, xvar, xscale, yscale, sel_species, theme='light',
               x_min=None):
    specs = [(sp, COLORS[k % len(COLORS)]) for k, sp in enumerate(sel_species or [])]
    return _fig_species(model, overlay, xvar, xscale, yscale, specs, 'Custom Species',
                        theme=theme, x_min=x_min)


def fig_thermal(model, overlay, xvar, xscale, yscale, theme='light',
                x_min=None):
    """Total heating vs total cooling, with the cosmic-ray heating highlighted."""
    xv, xl, xt, xr = _xvals(model, xvar, xscale, x_min=x_min)
    xvo = _x_array(overlay, xvar, xscale, x_min=x_min) if overlay else None
    fig = go.Figure()
    _line(fig, xv, _rate_total(model['heat'], yscale), '#d62728', '\u0393 total (heating)')
    _line(fig, xv, _rate_total(model['cool'], yscale), '#1f77b4', '\u039B total (cooling)')
    _line(fig, xv, _rate_column(model['heat'], state._cr_heat_idx, yscale),
          '#ff7f0e', '\u0393 cosmic rays', dash='dash')
    if overlay:
        _line(fig, xvo, _rate_total(overlay['heat'], yscale), '#d62728', '\u0393 total (heating)', overlay=True)
        _line(fig, xvo, _rate_total(overlay['cool'], yscale), '#1f77b4', '\u039B total (cooling)', overlay=True)
        _line(fig, xvo, _rate_column(overlay['heat'], state._cr_heat_idx, yscale),
              '#ff7f0e', '\u0393 cosmic rays', overlay=True)
    _apply_layout(fig, 'Heating / Cooling balance  (CR highlighted)',
                  xl, xt, xr, _RATE_YLABEL, yscale, theme=theme,
                  uirevision_extra=f'{xvar}|{_parse_x_min(x_min)}')
    return fig


def _fig_rate_breakdown(model, overlay, xvar, xscale, yscale,
                        key, components, title, emphasize_idx=None, theme='light',
                        x_min=None):
    """Plot every component of a rate matrix (heating or cooling) individually.

    With more components than colours, the dash pattern is cycled too so all
    lines stay distinguishable.
    """
    xv, xl, xt, xr = _xvals(model, xvar, xscale, x_min=x_min)
    xvo = _x_array(overlay, xvar, xscale, x_min=x_min) if overlay else None
    fig = go.Figure()
    for k, (label, idx) in enumerate(components):
        emph = (emphasize_idx is not None and idx == emphasize_idx)
        color = '#ff7f0e' if emph else COLORS[k % len(COLORS)]
        dash = 'solid' if emph else _DASH_CYCLE[(k // len(COLORS)) % len(_DASH_CYCLE)]
        _line(fig, xv, _rate_column(model[key], idx, yscale),
              color, label, dash=dash, width=3.2 if emph else 1.6)
        if overlay:
            _line(fig, xvo, _rate_column(overlay[key], idx, yscale),
                  color, label, overlay=True)
    _apply_layout(fig, title, xl, xt, xr,
                  _RATE_YLABEL_heating if key == 'heat' else _RATE_YLABEL_cooling,
                  yscale, theme=theme,
                  uirevision_extra=f'{xvar}|{_parse_x_min(x_min)}')
    return fig


def fig_heat_breakdown(model, overlay, xvar, xscale, yscale, theme='light',
                       x_min=None):
    """All heating-rate components; cosmic-ray heating drawn thicker."""
    return _fig_rate_breakdown(model, overlay, xvar, xscale, yscale,
                               'heat', state._heat_components,
                               'Heating-rate components (all)', state._cr_heat_idx,
                               theme=theme, x_min=x_min)


def fig_cool_breakdown(model, overlay, xvar, xscale, yscale, theme='light',
                       x_min=None):
    """All cooling-rate components."""
    return _fig_rate_breakdown(model, overlay, xvar, xscale, yscale,
                               'cool', state._cool_components,
                               'Cooling-rate components (all)', theme=theme,
                               x_min=x_min)


_REACT_TABLE_STYLE = {
    'width': '100%', 'borderCollapse': 'collapse', 'fontSize': '12px',
    'marginTop': '8px',
}
_REACT_TABLE_CELL = {
    'padding': '4px 8px', 'borderBottom': '1px solid var(--border)',
    'verticalAlign': 'top',
}


def _reaction_contribution_table(order, labels, stats, mode, ranking_metric):
    """HTML summary table (KoSens ``top_reactions_plot`` console output)."""
    rate_label = 'formation' if mode == 'formation' else 'destruction'
    ranking_metric = _parse_react_ranking(ranking_metric)
    if not order:
        return html.P('No reactions to rank.', style={'fontSize': '12px', 'color': 'var(--text-muted)'})

    vol_method = next((stats[j]['method'] for j in order if j in stats), 'volume')
    if vol_method == 'volume':
        rate_hdr = 'Rate per X particle (s\u207B\u00B9)'
        weight_note = ('Volume integrals \u222B 4\u03C0 r\u00B2 R dr of the volumetric rates R '
                       '(cm\u207B\u00B3 s\u207B\u00B9); N_X = \u222B 4\u03C0 r\u00B2 n(X) dr for '
                       'the selected species.')
    else:
        rate_hdr = 'Integrated |rate|'
        weight_note = ('Structure grid unavailable \u2014 |rate| integrated over A_V.')

    if ranking_metric == 'mass_weighted_rate':
        rank_note = ('Reactions ordered by rate per X particle '
                     '(\u222B 4\u03C0 r\u00B2 R dr / \u222B 4\u03C0 r\u00B2 n(X) dr).')
    else:
        rank_note = ('Reactions ordered by share of the total '
                     f'{rate_label} rate (\u222B 4\u03C0 r\u00B2 R dr / '
                     '\u222B 4\u03C0 r\u00B2 R_tot dr).')

    hdr_wrate = {**_REACT_TABLE_CELL, **(
        {'fontWeight': '700'} if ranking_metric == 'mass_weighted_rate' else {})}
    hdr_pct = {**_REACT_TABLE_CELL, **(
        {'fontWeight': '700'} if ranking_metric == 'fractional_contribution' else {})}

    rows = []
    for i, j in enumerate(order, 1):
        lab = labels[j] if j < len(labels) else f'reaction {j}'
        st = stats.get(j, {})
        wrate = st.get('weighted_rate', np.nan)
        pct = st.get('fraction_pct', np.nan)
        rows.append(html.Tr([
            html.Td(f'{i}.', style={**_REACT_TABLE_CELL, 'width': '28px', 'color': 'var(--text-muted)'}),
            html.Td(lab, style={**_REACT_TABLE_CELL, 'fontFamily': 'monospace'}),
            html.Td(f'{wrate:.2e}' if np.isfinite(wrate) else '\u2014',
                    style={**_REACT_TABLE_CELL, 'whiteSpace': 'nowrap'}),
            html.Td(f'{pct:6.2f}%' if np.isfinite(pct) else '\u2014',
                    style={**_REACT_TABLE_CELL, 'whiteSpace': 'nowrap'}),
        ]))

    return html.Div([
        html.P(f'{rank_note} {weight_note}',
               style={'fontSize': '11px', 'color': 'var(--text-muted)', 'margin': '0 0 6px'}),
        html.Table([
            html.Thead(html.Tr([
                html.Th('#', style=_REACT_TABLE_CELL),
                html.Th('Reaction', style=_REACT_TABLE_CELL),
                html.Th(rate_hdr, style=hdr_wrate),
                html.Th(f'% of total {rate_label}', style=hdr_pct),
            ])),
            html.Tbody(rows),
        ], style=_REACT_TABLE_STYLE),
    ])


def fig_reactions(filepath, species, mode, xscale, yscale, top_n, model=None,
                  ranking_metric=DEFAULT_REACT_RANKING, theme='light',
                  x_min=None, overlay_filepath=None, xvar='Av'):
    """Top-N formation or destruction reactions for a species (vs ``xvar``)."""
    ranking_metric = _parse_react_ranking(ranking_metric)
    x_min = _parse_x_min(x_min)
    title = f'{species}: {"formation" if mode == "formation" else "destruction"} reactions'
    if filepath is None:
        return placeholder_fig('Load a chemistry grid to see reactions', theme=theme), {}, []

    data = get_reaction_data(filepath, species, mode)
    if data is None:
        return placeholder_fig(f'No {mode} data for {species}', theme=theme), {}, []

    matrix, av, labels = data['matrix'], data['av'], data['labels']
    order = select_top_reactions(matrix, av, top_n)
    if not order:
        return placeholder_fig(f'No non-zero {mode} reactions for {species}', theme=theme), {}, []

    if model is None:
        model = dict(av=av)
    elif model.get('av') is None:
        model = {**model, 'av': av}
    stats = compute_reaction_contributions(matrix, model, species)
    order = sort_reactions_by_ranking(order, stats, ranking_metric)

    def _react_axis(mdl, av_arr):
        # Reaction rows share the depth grid of ``mdl`` only when the lengths agree;
        # otherwise _xvals falls back to A_V and says so in the axis title.
        raw = _x_raw(mdl, xvar) if mdl else None
        ok = raw is not None and raw.size == np.size(av_arr)
        return _xvals({**mdl, 'av': av_arr} if ok else dict(av=av_arr), xvar, xscale,
                      x_min=x_min)

    xv, xl, xt, xr = _react_axis(model, av)
    xname = 'A_V' if 'not in this model' in xl else _XLABELS.get(xvar, _XLABELS['Av'])[1]
    x_ok = np.isfinite(xv)

    fig = go.Figure()
    # Y-range follows the currently plotted top-N reactions (±1 decade pad),
    # using only depth points that are actually drawn on the x-axis.
    displayed_ys = []
    for k, j in enumerate(order):
        # Rates may be signed (esp. destruction); plots show magnitudes.
        y = np.abs(matrix[:, j].astype(float))
        if yscale == 'log':
            y = np.where(y > 0, y, np.nan)
        y_plot = np.where(x_ok, y, np.nan)
        displayed_ys.append(y_plot)
        lab = labels[j] if j < len(labels) else f'reaction {j}'
        st = stats.get(j, {})
        pct = st.get('fraction_pct', np.nan)
        wrate = st.get('weighted_rate', np.nan)
        legend = _reaction_legend_label(lab, st, ranking_metric)
        hover = (
            f'{lab}<br>{xname}=%{{x:.3g}}<br>rate=%{{y:.3g}}'
            + (f'<br>rate per X particle={wrate:.2e} s⁻¹' if np.isfinite(wrate) else '')
            + (f'<br>contribution={pct:.2f}%' if np.isfinite(pct) else '')
            + '<extra></extra>'
        )
        fig.add_trace(go.Scatter(
            x=xv, y=y_plot, mode='lines',
            line=dict(color=COLORS[k % len(COLORS)], width=1.9, dash='solid'),
            name=legend,
            legendrank=k + 1,
            hovertemplate=hover,
        ))
    # Sum of every |reaction| column — always shown, independent of top-N.
    y_total = np.sum(np.abs(matrix), axis=1).astype(float)
    if yscale == 'log':
        y_total = np.where(y_total > 0, y_total, np.nan)
    y_total = np.where(x_ok, y_total, np.nan)
    total_name = f'Total {mode}'
    total_color = _theme_colors(theme)['title']  # near-black (light) / near-white (dark)
    fig.add_trace(go.Scatter(
        x=xv, y=y_total, mode='lines',
        line=dict(color=total_color, width=2.5),
        name=total_name,
        legendrank=0,
        hovertemplate=(
            f'{total_name}<br>{xname}=%{{x:.3g}}<br>rate=%{{y:.3g}}<extra></extra>'
        ),
    ))

    if overlay_filepath and not _same_data_path(overlay_filepath, filepath):
        odata = get_reaction_data(overlay_filepath, species, mode)
        if odata is not None:
            omodel = get_chem_model(overlay_filepath) if xvar != 'Av' else None
            oxv, _, _, _ = _react_axis(omodel, odata['av'])
            x_ok_o = np.isfinite(oxv)
            omatrix = odata['matrix']
            olabels = odata['labels']
            for k, j in enumerate(order):
                if j >= omatrix.shape[1]:
                    continue
                y = np.abs(omatrix[:, j].astype(float))
                if yscale == 'log':
                    y = np.where(y > 0, y, np.nan)
                y_plot = np.where(x_ok_o, y, np.nan)
                displayed_ys.append(y_plot)
                lab = olabels[j] if j < len(olabels) else f'reaction {j}'
                legend = _reaction_legend_label(lab, {}, ranking_metric) + ' \u00B7 att'
                fig.add_trace(go.Scatter(
                    x=oxv, y=y_plot, mode='lines',
                    line=dict(color=COLORS[k % len(COLORS)], width=1.5, dash='dash'),
                    opacity=0.5,
                    name=legend,
                    legendrank=k + 1,
                    hovertemplate=(
                        f'{lab}<br>{xname}=%{{x:.3g}}<br>rate=%{{y:.3g}}<extra></extra>'
                    ),
                ))
            y_ototal = np.sum(np.abs(omatrix), axis=1).astype(float)
            if yscale == 'log':
                y_ototal = np.where(y_ototal > 0, y_ototal, np.nan)
            y_ototal = np.where(x_ok_o, y_ototal, np.nan)
            displayed_ys.append(y_ototal)
            fig.add_trace(go.Scatter(
                x=oxv, y=y_ototal, mode='lines',
                line=dict(color=total_color, width=2.0, dash='dash'),
                opacity=0.5,
                name=f'{total_name} \u00B7 att',
                legendrank=0,
                hovertemplate=(
                    f'{total_name}<br>{xname}=%{{x:.3g}}<br>rate=%{{y:.3g}}<extra></extra>'
                ),
            ))

    yr = _reaction_y_range(displayed_ys, yscale)
    _apply_layout(fig, title, xl, xt, xr, _REACT_YLABEL, yscale, theme=theme,
                  uirevision_extra=f'{xvar}|{x_min}')
    yr_tag = f'{yr[0]:.4g}:{yr[1]:.4g}' if yr is not None else 'auto'
    fig.update_layout(
        legend=dict(font=ps.legend_font()),
        uirevision=(
            f'react|{xt}|{yscale}|{xvar}|{x_min}|{top_n}|{species}|{mode}|'
            f'{ranking_metric}|{yr_tag}|{_parse_plot_theme(theme)}'
        ),
    )
    if yr is not None:
        fig.update_yaxes(type=yscale, range=yr, autorange=False)
    else:
        fig.update_yaxes(type=yscale, autorange=True)
    return fig, stats, order


def make_reaction_plots(values, species, xscale, yscale, top_n,
                        ranking_metric=DEFAULT_REACT_RANKING, theme='light',
                        x_min=None, xvar='Av',
                        chain_upstream=None, chain_downstream=None,
                        chain_include_isotopes=False, chain_include_ice=False,
                        network_highlight=None, network_hidden=None,
                        partner_label_size=None, species_label_size=None,
                        network_mode='full', dominant_k=3, cr_only=False,
                        network_max_nodes=None, network_branches=None):
    """Return formation/destruction figures, tables, and pathway network.

    ``network_mode='dominant'`` keeps only each species' top-``dominant_k``
    reactions by rate contribution; ``cr_only`` then keeps cosmic-ray routes.
    """
    ranking_metric = _parse_react_ranking(ranking_metric)
    x_min = _parse_x_min(x_min)
    empty = html.Div()
    theme = _parse_plot_theme(theme)
    tc = _theme_colors(theme)
    net_placeholder = placeholder_fig(
        'Load a chemistry grid and pick a species', theme=theme)
    net_status = chem_network.status_message({})
    try:
        up = int(chain_upstream) if chain_upstream is not None else chem_network.DEFAULT_CHAIN_UPSTREAM
    except (TypeError, ValueError):
        up = chem_network.DEFAULT_CHAIN_UPSTREAM
    try:
        down = int(chain_downstream) if chain_downstream is not None else chem_network.DEFAULT_CHAIN_DOWNSTREAM
    except (TypeError, ValueError):
        down = chem_network.DEFAULT_CHAIN_DOWNSTREAM
    include_isotopes = bool(chain_include_isotopes)
    include_ice = bool(chain_include_ice)
    partner_pt = partner_label_size
    species_pt = species_label_size
    if not state._chem or not species:
        p = placeholder_fig('Load a chemistry grid and pick a species', theme=theme)
        return (p, empty, p, empty, net_placeholder, net_status)
    chem_path = chem_file(values)
    chem_overlay_path = chem_overlay_file(values)
    if chem_overlay_path and _same_data_path(chem_overlay_path, chem_path):
        chem_overlay_path = None
    struct_path = current_file(values) if _grid_has_hdf5() else None
    model = get_model(struct_path) if struct_path else get_chem_model(chem_path)
    if chem_path:
        fig_f, stats_f, order_f = fig_reactions(
            chem_path, species, 'formation', xscale, yscale, top_n, model=model,
            ranking_metric=ranking_metric, theme=theme, x_min=x_min, xvar=xvar,
            overlay_filepath=chem_overlay_path)
        fig_d, stats_d, order_d = fig_reactions(
            chem_path, species, 'destruction', xscale, yscale, top_n, model=model,
            ranking_metric=ranking_metric, theme=theme, x_min=x_min, xvar=xvar,
            overlay_filepath=chem_overlay_path)
        labels_f = (get_reaction_data(chem_path, species, 'formation') or {}).get('labels', [])
        labels_d = (get_reaction_data(chem_path, species, 'destruction') or {}).get('labels', [])
        tbl_f = _reaction_contribution_table(
            order_f, labels_f, stats_f, 'formation', ranking_metric)
        tbl_d = _reaction_contribution_table(
            order_d, labels_d, stats_d, 'destruction', ranking_metric)
        selected_f = [labels_f[i] for i in (order_f or []) if 0 <= int(i) < len(labels_f)]
        selected_d = [labels_d[i] for i in (order_d or []) if 0 <= int(i) < len(labels_d)]
    else:
        missing = placeholder_fig('No chemistry file for this model point', theme=theme)
        fig_f = fig_d = missing
        tbl_f = tbl_d = empty
        selected_f = selected_d = None
    picker = None
    if network_mode == 'dominant' and chem_path:
        try:
            k = max(1, int(dominant_k))
        except (TypeError, ValueError):
            k = 3

        def picker(sp, mode):
            """Top-k ``(label, % contribution)`` of ``sp`` by the tab's ranking metric."""
            data = get_reaction_data(chem_path, sp, mode)
            if not data:
                return []
            m = model if model and model.get('av') is not None else {
                **(model or {}), 'av': data['av']}
            st = compute_reaction_contributions(data['matrix'], m, sp)
            order = sort_reactions_by_ranking(list(st), st, ranking_metric)[:k]
            return [(data['labels'][j], st[j].get('fraction_pct')) for j in order]
    sp_html = format_species_html(species)
    fig_net, net_meta = chem_network.build_network_panels(
        state._chem.get('labels') or {}, species,
        upstream_depth=up, downstream_depth=down,
        include_isotopes=include_isotopes,
        include_ice=include_ice,
        highlight_species=network_highlight,
        theme_colors=tc,
        title=f'Reaction pathway network — {sp_html}',
        focal_formation=selected_f,
        focal_destruction=selected_d,
        hidden_species=network_hidden,
        partner_label_size=partner_pt,
        species_label_size=species_pt,
        reaction_picker=picker,
        cr_only=bool(cr_only),
        max_nodes=network_max_nodes,
        branch_limit=network_branches,
    )
    return (fig_f, tbl_f, fig_d, tbl_d, fig_net,
            chem_network.status_message(net_meta))


# --- 2-D parameter-slice contour grids ----------------------------------------


def _probe_note_children(messages):
    texts = [m for m in messages if m]
    if not texts:
        return ''
    if len(texts) == 1:
        return texts[0]
    return [html.P(m, style={'margin': '0 0 8px'}) for m in texts]


def _probe_env_figure_block(fig, note=None):
    children = []
    if note:
        children.append(html.P(note, className='probe-empty-note'))
    children.append(dcc.Graph(
        figure=fig, config=_GRAPH_CFG, mathjax=True,
        style=_probe_graph_style(fig, 480),
    ))
    return html.Div(children, style={'marginBottom': '20px'})


def _probe_heatmap_card(species, fig, note=None):
    children = [html.Div(species, className='probe-heatmap-name')]
    if note:
        children.append(html.P(note, className='probe-empty-note'))
    children.append(dcc.Graph(
        figure=fig, config=_GRAPH_CFG,
        style={**_probe_graph_style(fig, 300), 'width': '100%'},
    ))
    return html.Div(children, className='probe-heatmap-card')


def _probe_heatmap_grid(cards):
    return html.Div(cards, className='probe-heatmap-grid')


def _probe_graph_style(fig, fallback=420):
    h = fallback
    layout = getattr(fig, 'layout', None)
    raw = getattr(layout, 'height', None) if layout is not None else None
    try:
        if raw:
            h = int(raw)
    except (TypeError, ValueError):
        pass
    return {'height': f'{h}px'}


def _probe_ranked_status(ranking):
    n_tr = len(ranking.get('species_list') or [])
    n_env = len(ranking.get('n_levels') or []) * len(ranking.get('fuv_levels') or [])
    n_reg = len(ranking.get('crir_regimes') or [])
    qty = {'rel_abund': 'clump-integrated X',
           'column_density': 'column density',
           'intensity': 'line intensity'}.get(ranking.get('quantity'), 'quantity')
    return html.Span([
        html.Span('Ranked', className='status-chip ok'),
        html.Span(
            f'  {n_tr} tracers  ·  {n_env} environments  ·  {n_reg} CRIR '
            f'regime{"s" if n_reg != 1 else ""}  ·  {qty}',
            className='kosma-muted', style={'marginLeft': '10px'}),
    ])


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

    lookup = gf._line_lookup(state._simline, idef or SIMLINE_DEFAULT_IDEF)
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


def fig_cube_map(path, hdu, metric, v_low, v_high, colorscale, zscale,
                 selection=None, spec_mode='pixel', theme='light',
                 channel_index=None):
    """Spatial map of a CLASS table or image cube, with selection overlay."""
    cube, err = _load_cv_cube(path, hdu)
    if cube is None:
        return placeholder_fig(err, theme=theme)
    metric_l = _cv_map_metric(metric)
    try:
        if metric_l in ('channel', 'chan', 'plane'):
            map2d = cv.channel_map(cube, channel_index)
        else:
            lo, hi = _cv_velocity_window(v_low, v_high)
            map2d = cv.collapse_map(cube, lo, hi, metric=metric_l or DEFAULT_CUBE_MAP_METRIC)
    except Exception as exc:
        return placeholder_fig(str(exc), theme=theme)

    t = _theme_colors(theme)
    unit = cube.intensity_unit or 'K'
    if metric_l in ('channel', 'chan', 'plane'):
        z_label = f'I ({unit})'
        z_hover = f'I = %{{z:.4g}} {unit}'
        cbar_zscale = zscale or 'linear'
    elif metric_l == 'peak':
        z_label = f'Peak T ({unit})'
        z_hover = f'T<sub>peak</sub> = %{{z:.4g}} {unit}'
        cbar_zscale = zscale or 'linear'
    else:
        z_label = '∫T dv (K km/s)'
        z_hover = '∫T dv = %{z:.4g} K km/s'
        cbar_zscale = zscale or 'linear'
    zplot, zmin, zmax = _apply_zscale(map2d, zscale or 'linear')
    if zscale == 'log':
        z_label = f'log<sub>10</sub> {z_label}'
        z_hover = 'log<sub>10</sub> = %{z:.4g}'
        cbar_zscale = 'log'

    custom = cv.customdata_stack(cube)
    heat_kw = dict(
        x=cube.ra_axis_arcmin,
        y=cube.dec_axis_arcmin,
        z=zplot,
        customdata=custom,
        colorscale=colorscale or DEFAULT_GRID_COLORMAP,
        colorbar=_contour_colorbar(z_label, theme=theme, zscale=cbar_zscale,
                                   compact=False),
        hoverongaps=False,
        hovertemplate=(
            'ΔRA = %{x:.3f}′<br>ΔDec = %{y:.3f}′<br>'
            f'{z_hover}<br>row = %{{customdata[0]}}<extra></extra>'
        ),
    )
    if zmin is not None:
        heat_kw.update(zmin=zmin, zmax=zmax, zauto=False)
    fig = go.Figure(go.Heatmap(**heat_kw))

    rows = _cv_row_selection(cube, selection, spec_mode)
    shapes = [{**sh, 'editable': True,
               'line': {**(sh.get('line') or {}), 'color': cv.region_color(i), 'width': 2}}
              for i, sh in enumerate((selection or {}).get('shapes') or [])]
    # Whole-map mean uses every filled cell — skip the X overlay (it would cover the map);
    # region masks show their outline instead of per-pixel markers.
    if (rows and not shapes and _cv_spec_mode(spec_mode) != 'mean'
            and len(rows) < cube.n_spectra):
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
        ))

    n_fill = cube.n_spectra
    n_tot = cube.ny * cube.nx
    title = (f'{cube.species_label}'
             f'  ·  {n_fill}/{n_tot} cells'
             f'  ·  {cube.grid_step_arcsec:.3g}″ grid')
    if metric_l in ('channel', 'chan', 'plane'):
        title = f'{title}  ·  {cv.channel_label(cube, channel_index)}'
    fig.update_layout(**{
        **_base_layout(theme),
        'height': _CV_COL_HEIGHT,
        'margin': dict(l=70, r=90, t=58, b=58),
        'title': dict(text=title, font=ps.title_font(t['title']),
                      x=0.02, xanchor='left'),
        'xaxis': dict(
            **{k: v for k, v in _axis_style(theme).items()
               if k not in ('exponentformat', 'showexponent')},
            title=dict(text='ΔRA (arcmin)', font=ps.axis_title_font()),
            autorange='reversed',
            scaleanchor='y',
            scaleratio=1,
            constrain='domain',
            exponentformat='none',
            showexponent='none',
        ),
        'yaxis': dict(
            **{k: v for k, v in _axis_style(theme).items()
               if k not in ('exponentformat', 'showexponent')},
            title=dict(text='ΔDec (arcmin)', font=ps.axis_title_font()),
            exponentformat='none',
            showexponent='none',
        ),
        'dragmode': 'zoom',
        'clickmode': 'event+select',
        'uirevision': f'cv-map|{cube.path}',
        'showlegend': False,
        'shapes': shapes,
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
                      spec_mode='pixel', channel_index=None):
    """Spectrum of the selected pixel / region, or the mean of the whole map."""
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
        name=spec_name,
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

    unit = cube.intensity_unit or 'K'
    title = f'{cube.species_label}  ·  {spec_name}'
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


def make_profile_plots(values, xvar, xscale, yscale, custom_species, theme='light',
                       x_min=None):
    x_min = _parse_x_min(x_min)
    model, overlay = _load_model_pair(values)
    if model is None:
        if state._grid and state._grid.get('simline_only'):
            bad = placeholder_fig('Depth profiles require an HDF5 grid directory', theme=theme)
        elif state._grid and state._grid.get('chem_only'):
            bad = placeholder_fig('Depth profiles require an HDF5 model grid', theme=theme)
        elif not state._grid:
            bad = placeholder_fig(theme=theme)
        else:
            bad = placeholder_fig('No model file for this parameter combination', theme=theme)
        return (bad,) * 4
    x_cross = find_h_h2_transition(model, xvar)
    figs = [
        fig_tgas(model, overlay, xvar, xscale, yscale, theme=theme, x_min=x_min),
        fig_h_h2(model, overlay, xvar, xscale, yscale, theme=theme, x_min=x_min),
        fig_cplus_c_co(model, overlay, xvar, xscale, yscale, theme=theme, x_min=x_min),
        fig_custom(model, overlay, xvar, xscale, yscale, custom_species, theme=theme,
                   x_min=x_min),
    ]
    for f in figs:
        add_h_h2_vline(f, x_cross, theme=theme)
    return tuple(figs)


def make_thermal_plots(values, xvar, xscale, yscale, theme='light',
                       x_min=None):
    x_min = _parse_x_min(x_min)
    model, overlay = _load_model_pair(values)
    if model is None:
        if state._grid and state._grid.get('simline_only'):
            bad = placeholder_fig('Heating/cooling profiles require an HDF5 grid directory', theme=theme)
        elif state._grid and state._grid.get('chem_only'):
            bad = placeholder_fig('Heating/cooling profiles require an HDF5 model grid', theme=theme)
        elif not state._grid:
            bad = placeholder_fig(theme=theme)
        else:
            bad = placeholder_fig('No model file for this parameter combination', theme=theme)
        return (bad,) * 3
    return (
        fig_thermal(model, overlay, xvar, xscale, yscale, theme=theme, x_min=x_min),
        fig_heat_breakdown(model, overlay, xvar, xscale, yscale, theme=theme, x_min=x_min),
        fig_cool_breakdown(model, overlay, xvar, xscale, yscale, theme=theme, x_min=x_min),
    )


# --- App layout ---------------------------------------------------------------

app = dash.Dash(
    __name__,
    title='PRISMA - PDR Results Interactive Simulation Mapping & Analysis',
    meta_tags=[{'name': 'viewport', 'content': 'width=device-width, initial-scale=1'}],
    suppress_callback_exceptions=True,
)
server = app.server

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


def _option_text(label):
    """Plain-text form of an option label (strings, or html.Span('log', ...))."""
    if isinstance(label, str):
        return label.strip()
    kids = getattr(label, 'children', None)
    if isinstance(kids, str):
        return kids.strip()
    return label


def _choice(*, id, options=None, value=None, style=None, multi=False,
            persistence=None, persistence_type=None, **_radio_styling):
    """Dropdown standing in for RadioItems (single) or a multi-option Checklist
    (``multi=True``: pick any number). Same ``value`` shape as the control it
    replaces, so callbacks are unchanged; radio-only styling kwargs
    (``**_RADIO``, ``**_SEG``, labelStyle, ...) are accepted and ignored.
    """
    if isinstance(options, list):
        options = [{**o, 'label': _option_text(o.get('label'))} if isinstance(o, dict) else o
                   for o in options]
        labels = [o['label'] for o in options
                  if isinstance(o, dict) and isinstance(o.get('label'), str)]
    else:
        labels = []
    longest = max((len(t) for t in labels), default=14)
    min_w = min(max(int(longest * 7.2) + (70 if multi else 52), 110), 340)
    kw = {} if persistence is None else {'persistence': persistence,
                                          'persistence_type': persistence_type or 'local'}
    return dcc.Dropdown(
        id=id, options=options, value=value, multi=multi,
        clearable=multi, searchable=False,
        # min(...,100%): preferred width, but never wider than its own field box
        style={'minWidth': f'min({min_w}px, 100%)', 'fontSize': '13px', **(style or {})},
        **kw,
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

def _math_label(tex):
    """Inline MathJax for control labels (Dash html.Label cannot typeset TeX)."""
    return dcc.Markdown(tex, mathjax=True, className='probe-math-label')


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

BUG_REPORT_REPO = 'https://github.com/theodorostopkaras/prisma-tool'


def _bug_issue_url(title, body, steps):
    """GitHub 'new issue' URL prefilled with the report; the user submits it there."""
    import platform
    from urllib.parse import urlencode
    env = (f'- Python {platform.python_version()}, Dash {dash.__version__}\n'
           f'- {platform.platform()}')
    text = (f'### Description\n{(body or "").strip()}\n\n'
            f'### Steps to reproduce\n{(steps or "").strip()}\n\n'
            f'### Environment\n{env}\n')
    q = urlencode({'title': (title or '').strip() or '[Bug] ', 'body': text, 'labels': 'bug'})
    return f'{BUG_REPORT_REPO}/issues/new?{q}'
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


def _n_gaussians(value):
    try:
        n = int(value)
    except (TypeError, ValueError):
        n = 1
    return max(1, min(6, n))


def _lock_filled(value):
    return 'on' in (value or [])


def _gaussian_guess_rows(kind, n, amps=None, centers=None, fwhms=None):
    """One Peak / v0 / FWHM row per Gaussian component (optional user values)."""
    n = _n_gaussians(n)
    amps = list(amps or [])
    centers = list(centers or [])
    fwhms = list(fwhms or [])
    inp = {'width': '100%', 'fontSize': '13px'}

    def _kept(seq, i):
        if i < len(seq) and seq[i] not in (None, ''):
            return seq[i]
        return None

    rows = []
    for i in range(n):
        rows.append(html.Div([
            html.Div(f'G{i + 1}', style={
                'fontWeight': '600', 'fontSize': '13px', 'minWidth': '36px',
                'paddingTop': '22px',
            }),
            html.Div([
                html.Label('Peak T (K)', style=_CTRL_LABEL),
                dcc.Input(id={'type': f'{kind}-g-amp', 'index': i},
                          type='number', value=_kept(amps, i),
                          placeholder='auto', debounce=True, step=0.1,
                          style=inp),
            ], style={'flex': '1', 'minWidth': '110px', 'marginRight': '12px'}),
            html.Div([
                html.Label('v₀ (km/s)', style=_CTRL_LABEL),
                dcc.Input(id={'type': f'{kind}-g-v0', 'index': i},
                          type='number', value=_kept(centers, i),
                          placeholder='auto', debounce=True, step=0.1,
                          style=inp),
            ], style={'flex': '1', 'minWidth': '110px', 'marginRight': '12px'}),
            html.Div([
                html.Label('FWHM (km/s)', style=_CTRL_LABEL),
                dcc.Input(id={'type': f'{kind}-g-fwhm', 'index': i},
                          type='number', value=_kept(fwhms, i),
                          placeholder='auto', debounce=True, step=0.1,
                          min=0, max=NUM_INPUT_MAX, style=inp),
            ], style={'flex': '1', 'minWidth': '110px'}),
        ], style={'display': 'flex', 'alignItems': 'flex-end', 'flexWrap': 'wrap',
                  'marginBottom': '8px'}))
    return rows


def _gaussian_guess_panel(kind, n=1, autofill=False):
    intro = ('Optional Gaussian values — leave a field blank to auto-guess it. '
             'Filled values are starting points for the fit. Enable lock to hold '
             'filled values fixed (useful when a component is well known). Width '
             'is FWHM, not σ.')
    if autofill:
        intro += (' After each fit the boxes left on auto show the fitted numbers; they '
                  'stay auto (the next fit guesses afresh). Change a number to make it '
                  'your own starting value (or lock it); Reset to auto drops your numbers.')
    lock = dcc.Checklist(
        id=f'{kind}-g-lock',
        options=[{'label': ' Lock filled values (do not fit them)', 'value': 'on'}],
        value=[],
        style={'fontSize': '13px'},
    )
    if autofill:
        lock = html.Div([
            lock,
            html.Button('Reset to auto', id=f'{kind}-g-reset', n_clicks=0,
                        className='btn btn-ghost btn-sm'),
        ], style={'display': 'flex', 'alignItems': 'center', 'gap': '16px'})
    return html.Div([
        html.P(intro, style={**_PAGE_INTRO, 'marginBottom': '8px'}),
        html.Div(lock, style={'marginBottom': '8px'}),
        html.Div(id=f'{kind}-gauss-params',
                 children=_gaussian_guess_rows(kind, n)),
    ])


_GRID_FITS_AUTO = 'auto (per slice)'


def _grid_fits_header_table():
    """Editable KoSens header-card table for Grids → Maps → Export FITS."""
    cell = {'backgroundColor': 'var(--input-bg)', 'color': 'var(--text)',
            'border': '1px solid var(--border)', 'fontSize': '12px',
            'fontFamily': 'var(--mono)', 'padding': '3px 8px', 'textAlign': 'left'}
    return dash_table.DataTable(
        id='grid-fits-header',
        columns=[
            {'name': 'Key', 'id': 'key', 'editable': True},
            {'name': 'Value', 'id': 'value', 'editable': True},
            {'name': 'Default', 'id': 'default', 'editable': False},
            {'name': 'Comment', 'id': 'comment', 'editable': True},
        ],
        data=[], editable=True, row_deletable=True,
        style_table={'maxHeight': '360px', 'overflowY': 'auto', 'overflowX': 'auto',
                     'minWidth': '100%'},
        style_cell=cell,
        # Fixed widths: auto layout shrinks the (empty) Value column to nothing.
        style_cell_conditional=[
            {'if': {'column_id': col}, 'width': w, 'minWidth': w, 'maxWidth': w,
             'overflow': 'hidden', 'textOverflow': 'ellipsis'}
            for col, w in (('key', '110px'), ('value', '260px'), ('default', '260px'),
                           ('comment', '320px'))
        ],
        style_header={**cell, 'backgroundColor': 'var(--seg-bg)', 'fontWeight': '600'},
        style_data_conditional=[
            {'if': {'column_id': 'default'}, 'color': 'var(--text-muted)'},
        ],
        css=[{'selector': '.dash-spreadsheet td div', 'rule': 'line-height: 1.3;'}],
    )


def _advanced_details(summary, *children):
    """Collapsible card for advanced / secondary controls."""
    return html.Details(
        [html.Summary(summary),
         html.Div(list(children), className='kosma-details-body')],
        className='kosma-details',
        open=False,
    )


# Native file/folder dialogs for the Load tab. Dash runs locally, so a
# system chooser can browse the real filesystem; the text fields remain
# for paste / CLI ``--dir``. Dialogs run out-of-process (or via zenity /
# kdialog / osascript / PowerShell) because Dash callbacks are not on
# the Tk main thread.

_DIALOG_LOCK = threading.Lock()
_HDF5_FILETYPES = (
    ('HDF5 files', '*.hdf5 *.h5'),
    ('All files', '*.*'),
)
_SIMLINE_FILETYPES = (
    ('Line-intensity files', '*.smli *.smlc'),
    ('All files', '*.*'),
)
_FITS_FILETYPES = (
    ('FITS files', '*.fits *.fit *.fts *.FITS'),
    ('All files', '*.*'),
)
_PATH_BROWSE = (
    {
        'button': 'btn-browse-dir',
        'input': 'dir-input',
        'title': 'Select the HDF5 model grid folder',
        'filetypes': _HDF5_FILETYPES,
        'keep': 'folder',
        'mode': 'directory',
    },
    {
        'button': 'btn-browse-chem',
        'input': 'chem-dir-input',
        'title': 'Select the chemistry HDF5 grid folder',
        'filetypes': _HDF5_FILETYPES,
        'keep': 'folder',
        'mode': 'directory',
    },
    {
        'button': 'btn-browse-simline',
        'input': 'simline-dir-input',
        'title': 'Select the line-intensity output folder',
        'filetypes': _SIMLINE_FILETYPES,
        'keep': 'folder',
        'mode': 'directory',
    },
    {
        'button': 'btn-browse-overlay',
        'input': 'overlay-dir-input',
        'title': 'Select the overlay HDF5 grid folder',
        'filetypes': _HDF5_FILETYPES,
        'keep': 'folder',
        'mode': 'directory',
    },
    {
        'button': 'btn-browse-chem-overlay',
        'input': 'chem-overlay-dir-input',
        'title': 'Select the overlay chemistry HDF5 grid folder',
        'filetypes': _HDF5_FILETYPES,
        'keep': 'folder',
        'mode': 'directory',
    },
    {
        'button': 'btn-browse-simline-overlay',
        'input': 'simline-overlay-dir-input',
        'title': 'Select the overlay line-intensity output folder',
        'filetypes': _SIMLINE_FILETYPES,
        'keep': 'folder',
        'mode': 'directory',
    },
    {
        'button': 'btn-browse-obs-fits',
        'input': 'obs-fits-path',
        'title': 'Select a FITS cube or CLASS MATRIX file',
        'filetypes': _FITS_FILETYPES,
        'keep': 'file',
        'mode': 'file',
    },
    {
        'button': 'btn-browse-cv-path',
        'input': 'cv-path',
        'title': 'Select any FITS cube in the folder you want to load',
        'filetypes': _FITS_FILETYPES,
        'keep': 'folder',
        'mode': 'file',
    },
    {
        'button': 'btn-browse-cv-ppv-ovl-path',
        'input': 'cv-ppv-ovl-path',
        'title': 'Pick any FITS cube in the folder to overlay from',
        'filetypes': _FITS_FILETYPES,
        'keep': 'folder',
        'mode': 'file',
    },
    {
        'button': 'btn-browse-fit-nh',
        'input': 'fit-nh-map',
        'title': 'Select the N_H column-density FITS map',
        'filetypes': _FITS_FILETYPES,
        'keep': 'file',
        'mode': 'file',
    },
    {
        'button': 'btn-browse-fit-output',
        'input': 'fit-output-dir',
        'title': 'Select the map-fit output folder',
        'filetypes': None,
        'keep': 'folder',
        'mode': 'directory',
    },
    {
        'button': 'btn-browse-grid-fits',
        'input': 'grid-fits-dir',
        'title': 'Select the folder for the exported FITS slices',
        'filetypes': None,
        'keep': 'folder',
        'mode': 'directory',
    },
)
_LOAD_BROWSE = _PATH_BROWSE


def _dialog_start_dir(current):
    """Existing folder to open the native chooser in."""
    current = os.path.expanduser((current or '').strip())
    if current and os.path.isfile(current):
        current = os.path.dirname(os.path.abspath(current))
    elif current:
        current = os.path.abspath(current)
        while current and not os.path.isdir(current):
            parent = os.path.dirname(current)
            if parent == current:
                break
            current = parent
    if current and os.path.isdir(current):
        return current
    return os.path.expanduser('~')


def _load_source_from_pick(picked):
    """Map a chooser result to the path the Load fields expect.

    A picked model file uses its parent folder so the whole grid loads;
    a picked folder is kept as-is.
    """
    picked = os.path.abspath(os.path.expanduser((picked or '').strip()))
    if not picked:
        return ''
    if os.path.isfile(picked):
        return os.path.dirname(picked) or picked
    return picked


def _resolve_browse_path(picked, keep='folder'):
    """Turn a native-dialog result into the value written to a path field."""
    picked = os.path.abspath(os.path.expanduser((picked or '').strip()))
    if not picked:
        return ''
    if keep == 'folder':
        return _load_source_from_pick(picked)
    return picked


_DIALOG_PROCS = set()  # open Browse dialogs; closed together with the PRISMA window
_last_ping = [time.time()]  # last heartbeat from an open PRISMA page


@app.server.route('/_prisma_alive', methods=['POST'])
def _prisma_alive():
    """Heartbeat from assets/heartbeat.js; lets a menu-launched PRISMA quit with its tab."""
    _last_ping[0] = time.time()
    return '', 204


def _run_tracked(cmd, env=None):
    """``subprocess.run(cmd, capture_output=True, text=True)``, remembering the
    process while it runs so quitting PRISMA can close a dialog left open."""
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True, env=env)
    _DIALOG_PROCS.add(proc)
    try:
        out, err = proc.communicate()
    finally:
        _DIALOG_PROCS.discard(proc)
    return subprocess.CompletedProcess(cmd, proc.returncode, out, err)


def _run_dialog(cmd, env=None, multiple=False):
    """Run a chooser. ``None`` = backend missing/crashed; ``''`` = cancelled.

    ``multiple`` keeps every output line (one path per line) instead of the first.
    """
    # Choosers are system binaries: a conda/venv LD_LIBRARY_PATH makes them
    # load the env's libs (e.g. libffi) and crash (issue #1).
    env = dict(os.environ if env is None else env)
    env.pop('LD_LIBRARY_PATH', None)
    env.pop('LD_PRELOAD', None)
    try:
        proc = _run_tracked(cmd, env=env)
    except OSError:
        return None
    if proc.returncode == 1:  # zenity / kdialog Cancel
        return ''
    if proc.returncode != 0:  # crash / loader error -> try the next backend
        print(f'PRISMA: {os.path.basename(cmd[0])} failed '
              f'(exit {proc.returncode}): {(proc.stderr or "").strip()[:200]}',
              file=sys.stderr)
        return None
    text = (proc.stdout or '').strip()
    if multiple:
        return text
    return text.splitlines()[0].strip() if text else ''


def _first_dialog(*factories):
    """Try backends until one is available. Empty string means cancel."""
    saw_backend = False
    for factory in factories:
        result = factory()
        if result is None:
            continue
        saw_backend = True
        return result
    if not saw_backend:
        print('PRISMA: could not open a system file window; paste the path instead.',
              file=sys.stderr)
    return ''


def _zenity_filters(filetypes):
    args = []
    for name, pat in filetypes or ():
        zen_pat = ' '.join(
            p if p != '*.*' else '*' for p in pat.split())
        args.extend(['--file-filter', f'{name} | {zen_pat}'])
    return args


def _pick_zenity_file(title, start_dir, filetypes, multiple=False):
    exe = shutil.which('zenity')
    if not exe:
        return None
    cmd = [exe, '--file-selection', '--title', title,
           '--filename', os.path.join(start_dir, '')]
    if multiple:
        cmd.extend(['--multiple', '--separator', '\n'])
    cmd.extend(_zenity_filters(filetypes))
    return _run_dialog(cmd, multiple=multiple)


def _pick_kdialog_file(title, start_dir, filetypes, multiple=False):
    exe = shutil.which('kdialog')
    if not exe:
        return None
    if filetypes:
        filt = '|'.join(f'{pat}|{name}' for name, pat in filetypes)
    else:
        filt = '*'
    extra = ['--multiple', '--separate-output'] if multiple else []
    return _run_dialog(
        [exe, '--title', title, '--getopenfilename', start_dir, filt, *extra],
        multiple=multiple)


def _pick_osascript_file(title, start_dir, filetypes, multiple=False):
    if sys.platform != 'darwin':
        return None
    if not shutil.which('osascript'):
        return None

    def q(s):
        return (s or '').replace('\\', '\\\\').replace('"', '\\"')

    multi = ' with multiple selections allowed' if multiple else ''
    script = (
        f'try\n'
        f'  set theFiles to choose file with prompt "{q(title)}" '
        f'default location POSIX file "{q(start_dir)}"{multi}\n'
        f'  if class of theFiles is not list then set theFiles to {{theFiles}}\n'
        f'  set out to ""\n'
        f'  repeat with f in theFiles\n'
        f'    set out to out & POSIX path of f & linefeed\n'
        f'  end repeat\n'
        f'  return out\n'
        f'on error\n'
        f'  return ""\n'
        f'end try'
    )
    result = _run_dialog(['osascript', '-e', script], multiple=multiple)
    return result if result is not None else None


def _pick_windows_file(title, start_dir, filetypes, multiple=False):
    if sys.platform != 'win32':
        return None
    parts = []
    for name, pat in filetypes or (('All files', '*.*'),):
        win_pat = ';'.join(pat.split())
        parts.append(f'{name} ({win_pat})|{win_pat}')
    env = os.environ.copy()
    env['PRISMA_DLG_TITLE'] = title
    env['PRISMA_DLG_DIR'] = start_dir
    env['PRISMA_DLG_FILTER'] = '|'.join(parts)
    ps = (
        'Add-Type -AssemblyName System.Windows.Forms | Out-Null\n'
        '$dlg = New-Object System.Windows.Forms.OpenFileDialog\n'
        '$dlg.Title = $env:PRISMA_DLG_TITLE\n'
        '$dlg.InitialDirectory = $env:PRISMA_DLG_DIR\n'
        '$dlg.Filter = $env:PRISMA_DLG_FILTER\n'
        '$dlg.RestoreDirectory = $true\n'
        '$dlg.CheckFileExists = $true\n'
        f'$dlg.Multiselect = ${str(bool(multiple)).lower()}\n'
        '[void][System.Windows.Forms.Application]::EnableVisualStyles()\n'
        'if ($dlg.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) {\n'
        '    [Console]::Out.Write(($dlg.FileNames -join "`n"))\n'
        '}\n'
    )
    return _run_dialog(
        ['powershell', '-NoProfile', '-STA', '-Command', ps], env=env,
        multiple=multiple)


def _pick_tkinter(kind, title, start_dir, filetypes):
    """Chooser in a child process so Tk has its own main thread."""
    script = (
        'import sys\n'
        'from tkinter import Tk, filedialog\n'
        'root = Tk()\n'
        'root.withdraw()\n'
        'try:\n'
        '    root.wm_attributes("-topmost", True)\n'
        'except Exception:\n'
        '    pass\n'
        'try:\n'
        '    root.lift()\n'
        '    root.update()\n'
        'except Exception:\n'
        '    pass\n'
        'start, kind, title, raw = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]\n'
        'ft = []\n'
        'for part in raw.split(";;"):\n'
        '    if "|" in part:\n'
        '        name, pat = part.split("|", 1)\n'
        '        ft.append((name, pat))\n'
        'if kind == "file":\n'
        '    path = filedialog.askopenfilename(\n'
        '        title=title, initialdir=start or None,\n'
        '        filetypes=ft or [("All files", "*.*")])\n'
        'elif kind == "files":\n'
        '    path = "\\n".join(filedialog.askopenfilenames(\n'
        '        title=title, initialdir=start or None,\n'
        '        filetypes=ft or [("All files", "*.*")]))\n'
        'else:\n'
        '    path = filedialog.askdirectory(title=title, initialdir=start or None)\n'
        'try:\n'
        '    root.destroy()\n'
        'except Exception:\n'
        '    pass\n'
        'sys.stdout.write(path or "")\n'
    )
    encoded = ';;'.join(f'{name}|{pat}' for name, pat in (filetypes or ()))
    try:
        proc = _run_tracked(
            [sys.executable, '-c', script, start_dir or '', kind, title, encoded])
    except OSError:
        return None
    if proc.returncode != 0:
        err = (proc.stderr or '').lower()
        if 'display' in err or 'tclerror' in err:
            return None
        return ''
    return (proc.stdout or '').strip()


def _native_pick_file(title, start_dir, filetypes, multiple=False):
    """Open a native Open-file window. Returns a path or ``''`` if cancelled.

    With ``multiple`` the window allows several files and the result is one
    path per line (``''`` if cancelled).
    """
    start_dir = _dialog_start_dir(start_dir)
    tk_kind = 'files' if multiple else 'file'
    with _DIALOG_LOCK:
        if sys.platform == 'darwin':
            return _first_dialog(
                lambda: _pick_osascript_file(title, start_dir, filetypes, multiple),
                lambda: _pick_tkinter(tk_kind, title, start_dir, filetypes),
            )
        if sys.platform == 'win32':
            return _first_dialog(
                lambda: _pick_windows_file(title, start_dir, filetypes, multiple),
                lambda: _pick_tkinter(tk_kind, title, start_dir, filetypes),
            )
        return _first_dialog(
            lambda: _pick_zenity_file(title, start_dir, filetypes, multiple),
            lambda: _pick_kdialog_file(title, start_dir, filetypes, multiple),
            lambda: _pick_tkinter(tk_kind, title, start_dir, filetypes),
        )


def _pick_zenity_folder(title, start_dir):
    exe = shutil.which('zenity')
    if not exe:
        return None
    return _run_dialog([
        exe, '--file-selection', '--directory', '--title', title,
        '--filename', os.path.join(start_dir, ''),
    ])


def _pick_kdialog_folder(title, start_dir):
    exe = shutil.which('kdialog')
    if not exe:
        return None
    return _run_dialog(
        [exe, '--title', title, '--getexistingdirectory', start_dir])


def _pick_osascript_folder(title, start_dir):
    if sys.platform != 'darwin':
        return None
    if not shutil.which('osascript'):
        return None

    def q(s):
        return (s or '').replace('\\', '\\\\').replace('"', '\\"')

    script = (
        f'try\n'
        f'  set theFolder to choose folder with prompt "{q(title)}" '
        f'default location POSIX file "{q(start_dir)}"\n'
        f'  return POSIX path of theFolder\n'
        f'on error\n'
        f'  return ""\n'
        f'end try'
    )
    return _run_dialog(['osascript', '-e', script])


def _pick_windows_folder(title, start_dir):
    if sys.platform != 'win32':
        return None
    env = os.environ.copy()
    env['PRISMA_DLG_TITLE'] = title
    env['PRISMA_DLG_DIR'] = start_dir
    ps = (
        'Add-Type -AssemblyName System.Windows.Forms | Out-Null\n'
        '$dlg = New-Object System.Windows.Forms.FolderBrowserDialog\n'
        '$dlg.Description = $env:PRISMA_DLG_TITLE\n'
        '$dlg.SelectedPath = $env:PRISMA_DLG_DIR\n'
        '$dlg.ShowNewFolderButton = $true\n'
        '[void][System.Windows.Forms.Application]::EnableVisualStyles()\n'
        'if ($dlg.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) {\n'
        '    [Console]::Out.Write($dlg.SelectedPath)\n'
        '}\n'
    )
    return _run_dialog(
        ['powershell', '-NoProfile', '-STA', '-Command', ps], env=env)


def _native_pick_folder(title, start_dir):
    """Open a native folder window. Returns a path or ``''`` if cancelled."""
    start_dir = _dialog_start_dir(start_dir)
    with _DIALOG_LOCK:
        if sys.platform == 'darwin':
            return _first_dialog(
                lambda: _pick_osascript_folder(title, start_dir),
                lambda: _pick_tkinter('directory', title, start_dir, None),
            )
        if sys.platform == 'win32':
            return _first_dialog(
                lambda: _pick_windows_folder(title, start_dir),
                lambda: _pick_tkinter('directory', title, start_dir, None),
            )
        return _first_dialog(
            lambda: _pick_zenity_folder(title, start_dir),
            lambda: _pick_kdialog_folder(title, start_dir),
            lambda: _pick_tkinter('directory', title, start_dir, None),
        )


def _browse_btn(btn_id, *, title=None):
    return html.Button(
        'Browse', id=btn_id, n_clicks=0, className='btn btn-ghost',
        title=title or (
            'Open a folder window on this computer; select the grid folder '
            'without opening it'
        ),
    )


def _path_browse_row(input_id, browse_id, *, value='', placeholder='',
                     input_style=None, browse_title=None):
    """Text path field with a native-chooser Browse button."""
    style = {'width': '100%', 'fontSize': '13px'}
    if input_style:
        style.update(input_style)
    return html.Div([
        dcc.Input(
            id=input_id, type='text', value=value,
            placeholder=placeholder, className='kosma-input',
            style=style,
        ),
        _browse_btn(browse_id, title=browse_title),
    ], className='path-browse-row')


def _fit_line_row(index, map_path=''):
    """One Map-fit input row: line name, observed FITS map, error (number or FITS)."""
    def _path(kind, placeholder, title, value=''):
        return html.Div([
            dcc.Input(id={'type': f'fit-{kind}', 'index': index}, type='text', value=value,
                      placeholder=placeholder, className='kosma-input',
                      style={'width': '100%', 'fontSize': '13px'}),
            _browse_btn({'type': f'fit-{kind}-browse', 'index': index}, title=title),
        ], className='path-browse-row')

    return html.Div([
        # In-page dropdown, not a <datalist>: Qt WebEngine's native datalist popup
        # does not scroll. Typing filters; a typed ``A/B`` is offered as a ratio map.
        dcc.Dropdown(id={'type': 'fit-line', 'index': index}, options=[], value=None,
                     searchable=True, clearable=True, placeholder='Line, e.g. CO(3-2)',
                     style={'fontSize': '13px'}),
        _path('map', 'Browse or paste /path/to/map.fits',
              'Open a file window and pick the observed 2-D FITS map', map_path),
        _path('err', 'e.g. 0.05 or /path/to/error.fits',
              'Open a file window and pick the error FITS map'),
        html.Button('Remove', id={'type': 'fit-row-del', 'index': index}, n_clicks=0,
                    className='btn btn-ghost', title='Remove this line'),
    ], id={'type': 'fit-row', 'index': index}, className='fit-line-row')


def _load_card(title, subtitle, body, *, accent='blue'):
    """Neutral load-page card; the accent colours the dot before its title."""
    accent_cls = {
        'blue': '',
        'green': ' accent-green',
        'purple': ' accent-purple',
        'overlay': ' accent-overlay',
    }.get(accent, '')
    return html.Div([
        html.Div([
            html.Span(title, className='load-card-title'),
            html.Span(f' — {subtitle}', className='load-card-sub') if subtitle else None,
        ], className='load-card-head'),
        body,
    ], className=f'load-card{accent_cls}')


def _probe_table(rows, columns, *, max_rows=40, empty='Compute a ranking to fill this table.'):
    """Simple HTML table from list-of-dict rows and ``(key, header, fmt)`` columns."""
    if not rows:
        return html.P(empty, className='kosma-muted', style={'margin': '0', 'fontSize': '13px'})
    body = []
    for row in rows[:max_rows]:
        cells = []
        for key, _hdr, fmt in columns:
            val = row.get(key)
            if fmt == 'score':
                text = pr.format_score(val)
            elif fmt == 'phys':
                text = pr.format_phys(val)
            elif fmt == 'pct':
                text = '—' if val is None or not np.isfinite(val) else f'{100.0 * val:.0f}%'
            elif fmt == 'int':
                text = '—' if val is None or not np.isfinite(val) else str(int(val))
            elif fmt == 'bool':
                missing = val is None or (isinstance(val, float) and not np.isfinite(val))
                text = '—' if missing else ('yes' if val else 'no')
            elif fmt == 'err':
                text = pr.format_score(val) if val is None or not np.isfinite(val) \
                    else f'{val:.3f}'
            elif fmt == 'verdict':
                text = html.Span(str(val), style={
                    'background': ac.VERDICT_COLORS.get(str(val), '#e2e8f0'),
                    'color': '#0f172a', 'padding': '1px 8px', 'borderRadius': '10px',
                    'fontSize': '12px', 'whiteSpace': 'nowrap'})
            else:
                text = '—' if val is None or val == '' else str(val)
            cells.append(html.Td(text))
        body.append(html.Tr(cells))
    head = html.Thead(html.Tr([html.Th(hdr) for _k, hdr, _f in columns]))
    note = ''
    if len(rows) > max_rows:
        note = html.P(f'Showing {max_rows} of {len(rows)} rows.',
                      className='kosma-muted',
                      style={'fontSize': '12px', 'margin': '6px 0 0'})
    return html.Div([
        html.Div(html.Table([head, html.Tbody(body)]), className='probe-table-wrap'),
        note,
    ])


# Fields in a row start at the top, and every label reserves two lines with its text
# on the bottom line, so input boxes line up whatever the label or hint length.
_AI_ROW = {**_PANEL_ROW, 'alignItems': 'flex-start'}

_DOCS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'docs')


def _doc_section(fname, heading=None):
    """Markdown of ``docs/<fname>``, or of the section whose title starts with ``heading``.

    A section runs to the next heading of the same or higher level; fenced code
    is skipped when looking for headings.  Explainer PNGs are served from assets/.
    """
    try:
        with open(os.path.join(_DOCS_DIR, fname), encoding='utf-8') as fh:
            text = fh.read().replace('Figures/probe_margin/', '/assets/probe_margin/')
    except OSError:
        return f'*docs/{fname} not found.*'
    if heading is None:
        return text
    lines, fenced, heads = text.splitlines(), False, []
    for i, line in enumerate(lines):
        if line.startswith('```'):
            fenced = not fenced
        elif not fenced and line.startswith('#'):
            heads.append((i, len(line) - len(line.lstrip('#')), line.lstrip('#').strip()))
    for k, (i, level, title) in enumerate(heads):
        if title.startswith(heading):
            end = next((j for j, lv, _t in heads[k + 1:] if lv <= level), len(lines))
            return '\n'.join(lines[i:end])
    return f'*Section “{heading}” not found in docs/{fname}.*'


def _doc_details(summary, fname, heading=None, open_=False, mathjax=False):
    """Collapsible “how to read” panel for one docs/ section ($…$ maths with mathjax)."""
    return html.Details([
        html.Summary(summary),
        html.Div(dcc.Markdown(_doc_section(fname, heading), mathjax=mathjax),
                 className='kosma-details-body'),
    ], className='kosma-details', open=open_)


def _ai_field(label, control, hint):
    """Label + control; the explanation is the tooltip of the ⓘ and of the whole field."""
    return html.Div([
        html.Label([label, html.Span(' ⓘ', className='ai-hint-mark')], className='ai-label'),
        control,
    ], title=hint, className='ai-field')


def _ai_card(number, title, *children):
    """One numbered step of the setup panel."""
    return html.Div([
        html.Div([html.Span(number, className='ai-step-num'), html.Span(title)],
                 className='ai-step-head'),
        *children,
    ], className='kosma-panel ai-step')


def _ai_options(title, *fields):
    """The controls of one figure, shown beside that figure."""
    return html.Div([html.Div(title, className='ai-options-title'),
                     html.Div(list(fields), className='ai-grid')],
                    className='ai-options')


def _ai_number(id_, value, **kw):
    return dcc.Input(id=id_, type='number', value=value, debounce=True,
                     className='kosma-input', style={'width': '100%'}, **kw)


def _ai_text(id_, value):
    return dcc.Input(id=id_, type='text', value=value, debounce=True,
                     className='kosma-input', style={'width': '100%'})


def _ai_graph(id_):
    return dcc.Loading(type='circle', children=dcc.Graph(
        id=id_, figure=placeholder_fig('Compute to fill this figure'), config=_GRAPH_CFG))


def _ai_table_slot(id_):
    return html.Div(id=id_, children=_probe_table([], [], empty='Compute to fill this table.'))


def _atten_impact_page():
    """Layout for the Attenuation impact tab (KoSens attenuation workflow)."""
    def eq(expr, note):
        return html.Div([html.Span(expr, className='probe-eq'),
                         html.Span(note, className='kosma-muted')])

    info = html.Div(className='probe-info', children=[html.Div([
        html.Strong('What this page answers'),
        html.P('The main grid is the constant-cosmic-ray reference; the overlay grid loaded on '
               'the Load tab (the line-intensity overlay for line intensities) is its attenuated twin. '
               'Fitting a real — attenuated — source with the constant-CR grid returns the wrong '
               'ζ. This page measures by how much, for which tracers, and why, keeping two '
               'questions apart:', style={'margin': '6px 0 6px'}),
        html.Ul([
            html.Li([html.B('Which lines mislead me most if I ignore attenuation?'),
                     ' → a correction-priority list (3 · Verdicts, “Lines that mislead most”).']),
            html.Li([html.B('Which lines are the cleanest cosmic-ray probes?'),
                     ' → a line-selection list (3 · Verdicts, “Best CR probes”).']),
        ], style={'margin': '0 0 10px 18px', 'fontSize': '13px'}),
        html.Div(className='probe-math', children=[
            eq('Δ = log₁₀(ζ_match / ζ_nom)',
               'shift along ζ that reproduces the attenuated value = dex error in the inferred ζ '
               '(0.3 dex = ×2, 1 dex = ×10)'),
            eq('S = d log₁₀ I_ref / d log₁₀ ζ',
               'local CR sensitivity of the reference grid (dex per dex of ζ)'),
            eq('R = log₁₀(I_atten / I_ref)',
               'value lost at fixed ζ when attenuation is switched on (no matching needed)'),
            eq('|Δ| ≈ |R| / |S|',
               'on flat rows (S → 0) the shift blows up without meaning — hence the |S| gate'),
            eq('margin = |R| − swing',
               'response left after its own spread over the environment; > 0 → CR-led'),
        ]),
        html.P([html.B('Hard requirement: '),
                'the two grids must differ only in attenuation. Any other difference is '
                'indistinguishable from an attenuation shift in every figure below.'],
               style={'margin': '10px 0 4px'}),
        html.P('Read in order: 1 · Breadth (which species move, and where) → 2 · Magnitude & '
               'probe (how wrong is ζ; is the change cosmic rays or FUV) → 3 · Verdicts (one '
               'grade per species). The per-species maps (reference | attenuated | shift) are on '
               'Grids / Intensities once the overlay is loaded. Every step has a “How to read” '
               'panel; the Guide tab has the full documentation and the table of good values.',
               className='kosma-muted', style={'margin': '0'}),
    ])])

    selection = _ai_card('1', 'What to compare', html.Div([
        _ai_field('Quantity', _choice(id='ai-quantity', options=PROBE_QUANTITY_OPTIONS,
                                             value='rel_abund', **_RADIO),
                  'Line intensities need a line-intensity directory and its overlay; abundances '
                  'and column densities use the HDF5 grid and its overlay.'),
        html.Div(id='ai-idef-wrap', style={'display': 'none'}, children=_ai_field(
            'Intensity units', _choice(id='ai-idef', options=SIMLINE_MAPFIT_IDEF_OPTIONS,
                                              value=SIMLINE_DEFAULT_IDEF, **_RADIO),
            'Units of the line intensities.')),
        _ai_field('Filters', _choice(multi=True, id='ai-filters', value=['ice', 'catalog'], options=[
            {'label': ' exclude ice (J-species)', 'value': 'ice'},
            {'label': ' exclude isotopologues', 'value': 'iso'},
            {'label': ' 3-D: only species in CDMS/JPL', 'value': 'catalog'}], **_RADIO),
            'Ice species have no line emission. Run once with and once without isotopologues '
            'to separate the two investigations. In 3-D mode only species (and ratios whose '
            'both sides) have laboratory spectroscopy in CDMS or JPL are graded, as nothing '
            'else can be observed (H3+ and a few IR species are kept).'),
        _ai_field('Ratios', dcc.Checklist(id='ai-include-ratios',
                                          options=[{'label': ' include pairs', 'value': 'on'}],
                                          value=[], **_RADIO),
                  'Also test ratios of the selected tracers; den_contrib '
                  'tells when a ratio only restates its numerator.'),
        _ai_field('Species per figure', _ai_number('ai-max-species', 10, min=1, step=1),
                  'Steps 1 and 2 draw every selected species (after the filters) in as many '
                  'figures as it takes, all on one scale.'),
    ], className='ai-grid'), _ai_field('Tracers', html.Div([
        dcc.Dropdown(id='ai-tracers', options=[], value=[], multi=True,
                     placeholder='Load a grid… then pick species or lines',
                     style={'fontSize': '13px', 'flex': '1', 'minWidth': '240px'}),
        html.Button('Typical', id='ai-btn-typical', n_clicks=0, className='btn btn-ghost btn-sm'),
        html.Button('Add all', id='ai-btn-all', n_clicks=0, className='btn btn-primary btn-sm'),
    ], className='ai-tracer-row'),
        'Each tracer costs one shift search per density slice. “Add all” for a full survey '
        '(slower) — the point of the procedure is to find the movers.'))

    setup = _ai_card('2', 'Grid and resolution', html.Div([
        _ai_field('Mode', _choice(id='ai-mode', value='single', options=[
            {'label': ' single n_H slice', 'value': 'single'},
            {'label': ' full 3-D grid (n_H × χ × ζ)', 'value': '3d'}], **_RADIO),
            'Single: the (ζ, χ) plane at one density. 3-D: every '
            'density slice, pooled, plus verdicts per (n_H, χ, ζ) environment.'),
        html.Div(id='ai-density-wrap', children=_ai_field(
            'Density n_H [cm⁻³]',
            dcc.Dropdown(id='ai-density', options=[], value=None, clearable=False),
            'Slice used in single mode (the nearest native or resampled density).')),
        _ai_field('Resample to n per axis', html.Div([
            dcc.Checklist(id='ai-interp-enable', options=[{'label': ' on', 'value': 'on'}],
                          value=['on'], **_RADIO),
            _ai_number('ai-interp-n', 60, min=2, max=200, step=1)]),
            'Interpolate before the shift search: a single slice to n × n in ζ × χ '
            '(60 × 60, native densities), the 3-D grid to an n × n × n cube in ζ × χ × n_H '
            '(24³; the cost scales with n³). Off = native models only: faster, every cell a '
            'real model, but fractions over fewer cells.'),
    ], className='ai-grid'), html.Div(id='ai-env-wrap', style={'display': 'none'}, children=[
        html.Div('3-D bins — environments and step 1', className='ai-options-title'),
        html.Div([
            _ai_field('n_H bins', _ai_text('ai-env-n', '2'),
                      'A number = that many equal-log-width bins between the axis min and max '
                      '(3 → low / mid / high); “full” = no split; or comma-separated '
                      'edge values, e.g. 1e3, 1e4. Also the bins of the step-1 heatmaps and '
                      'winner map.'),
            _ai_field('χ bins', _ai_text('ai-env-chi', '2'),
                      'The same for the FUV field χ (Draine).'),
            _ai_field('ζ bins', _ai_text('ai-env-zeta', '2'),
                      'The same for ζ [s⁻¹]. 3 on all three axes gives 27 boxes such as '
                      '“low n_H · high χ · mid ζ”.'),
        ], className='ai-grid'),
    ]))

    thresholds = html.Details([
        html.Summary('Advanced — shift search and verdict thresholds'),
        html.Div([
            html.P('Every cell with a model counts, for every species: unmatched cells and cells '
                   'below the detection limit enter at Δ = 0 (and R = 0). No species is excluded; '
                   'the thresholds are labels on numbers, not cuts, and apply instantly.',
                   className='kosma-muted', style={'margin': '0 0 10px', 'fontSize': '12px'}),
            _ai_options(
                'Shift search — needs a new Compute',
                _ai_field('Scan direction', dcc.Dropdown(id='ai-scan-dir', value='rightward',
                                                         options=X_SHIFT_DIRECTION_OPTIONS,
                                                         clearable=False,
                                                         style={'fontSize': '13px'}),
                          'Rightward only (default) is the one that gives Δ its meaning as the ζ '
                          'error: attenuation dims the line, so a constant-CR fit lands at a '
                          'lower ζ. The others are diagnostics.'),
                _ai_field('Match tolerance (rtol)', _ai_number('ai-rtol', ac.X_SHIFT_MATCH_RTOL,
                                                               min=0, max=0.5, step=0.005),
                          'A match needs |I − I_target| ≤ rtol · I_target. Default 0.02 (2 %). '
                          'Larger = more matches, coarser Δ.'),
                _ai_field('Detection limit', _ai_number('ai-obs-limit', ac.OBS_INTENSITY_LIMIT,
                                                        min=0),
                          'Line intensities only, in grid units (0.1 = 100 mK for a grid in K). '
                          'A cell counts only where every line behind the key clears it in both '
                          'grids — ratios are judged on their two lines. Blank = no limit.')),
            _ai_options(
                'Verdict cascade',
                _ai_field('Response floor [dex]',
                          _ai_number('ai-response-floor', 0.1, min=0, step=0.05),
                          '|R| below this (0.1 ≈ 26 %) = the line barely responds → “no response”; '
                          'also the dotted line of the probe plane.'),
                _ai_field('ζ error that matters [dex]',
                          _ai_number('ai-min-error', 0.3, min=0, step=0.05),
                          'Is the ζ error worth correcting? 0.3 dex = factor 2. Below → “CR-led, '
                          'small bias”. Not applied to the Best-CR-probes list.')),
        ], className='kosma-details-body'),
    ], className='kosma-details', open=True)

    def step_intro(text):
        return html.P(text, style=_PAGE_INTRO)

    breadth = [
        step_intro('Which species move, and where? Species are ranked by their median |Δ| over '
                   'every cell with a model — unmatched and unobservable cells count as 0.'),
        _doc_details('How to read step 1', 'attenuation_workflow.md', '5. Stage 4'),
        _doc_details('Good values for step 1', 'attenuation_good_values.md', 'Step 1'),
        _ai_options(
            'Figure options',
            _ai_field('|Δ| bin edges [dex]', _ai_text('ai-shift-edges', '0.1, 0.3, 0.5, 1.0'),
                      'Bins of the stacked bars. 0.3 dex = ×2, 0.5 = ×3, 1 = ×10 in ζ.'),
            _ai_field('ζ bins (single slice)', _ai_number('ai-nx-bins', 4, min=1, max=20, step=1),
                      'Log-spaced ζ bins of the heatmaps and winner map in single-slice mode. '
                      'In 3-D the bins of the setup panel apply.'),
            _ai_field('χ bins (single slice)', _ai_number('ai-ny-bins', 4, min=1, max=20, step=1),
                      'Log-spaced χ bins of the heatmaps and winner map in single-slice mode. '
                      'In 3-D the bins of the setup panel apply.'),
            _ai_field('Top models per species', _ai_number('ai-top-models', 8, min=1, step=1),
                      'Largest-|Δ| cells kept per species (Top models table).')),
        dcc.Loading(type='circle', children=html.Div(
            id='ai-step1-figs', children=_probe_table([], [], empty='Compute to fill these figures.'))),
        _ai_graph('ai-fig-winner'),
        html.Strong('Species summary'), _ai_table_slot('ai-tbl-summary'),
        html.Strong('Regime winners'), _ai_table_slot('ai-tbl-winners'),
        html.Strong('Top models (largest |Δ| per species; check S before following one up)'), _ai_table_slot('ai-tbl-top'),
        _doc_details('Column guide', 'attenuation_workflow.md',
                     '`species_summary` and regime tables'),
    ]
    magnitude = [
        step_intro('How wrong is ζ if attenuation is ignored (left), and is the change cosmic '
                   'rays or the radiation field (right)? The two panels rank independently: the '
                   'ideal probe has a large response on a steep row and therefore a small error.'),
        _doc_details('How to read step 2', 'attenuation_workflow.md', '6. Stage 5'),
        _doc_details('Reading the error panel, bar by bar', 'probe_margin_explained.md',
                     '9. The left panel'),
        _doc_details('Reading the probe plane', 'probe_margin_explained.md',
                     '13. The right panel'),
        _doc_details('Good values for step 2', 'attenuation_good_values.md', 'Step 2'),
        _ai_options(
            'Figure options',
            _ai_field('Probe-plane axes', _choice(
                id='ai-probe-scale', value='log', options=[
                    {'label': ' logarithmic', 'value': 'log'},
                    {'label': ' linear', 'value': 'linear'}], **_RADIO),
                'Both axes share one range so the diagonal stays at 45°. Log zooms to the data; '
                'a zero swing is pinned to the lower edge.'),
            _ai_field('Probe-plane min [dex]', _ai_number('ai-probe-min', None, min=0),
                      'Lower limit of both axes. Blank = automatic (log needs > 0).'),
            _ai_field('Probe-plane max [dex]', _ai_number('ai-probe-max', None, min=0),
                      'Upper limit of both axes. Blank = automatic. Fix it to compare runs by '
                      'eye; species beyond it are clipped.'),
            _ai_field('Profile χ axis', _choice(
                id='ai-profile-scale', value='log', options=[
                    {'label': ' logarithmic', 'value': 'log'},
                    {'label': ' linear', 'value': 'linear'}], **_RADIO),
                'X axis of the R and Δ profiles.')),
        html.P('Profiles along χ: the curve the swing summarises. Left, the median change R at '
               'the same cell; right, the median shift Δ along ζ needed to match. A flat R '
               'profile is a clean probe; R that drifts or flips sign is not. Long lists split '
               'over several figures on one scale; a probe figure and the profiles below it '
               'hold the same species.',
               className='kosma-muted', style={'fontSize': '12px', 'margin': '10px 0 4px'}),
        dcc.Loading(type='circle', children=html.Div(
            id='ai-step2-figs', children=_probe_table([], [], empty='Compute to fill these figures.'))),
        html.Strong('Response table'), _ai_table_slot('ai-tbl-response'),
        _doc_details('Column guide', 'attenuation_workflow.md', 'Response table'),
    ]
    verdicts = [
        step_intro('One verdict per species from three questions asked in order — responds, '
                   'CR-led, matters. The first failing question names the verdict. No species '
                   'is excluded.'),
        _doc_details('How to read step 3', 'attenuation_workflow.md', '7. Stage 6'),
        _doc_details('Good values and verdicts', 'attenuation_good_values.md', 'Step 3'),
        html.Div(id='ai-tally', style={'display': 'flex', 'flexWrap': 'wrap', 'gap': '6px',
                                       'margin': '10px 0 12px'}),
        html.Div([
            html.Div([
                html.Strong('Best CR probes — line selection'),
                html.P('CR-led verdicts sorted by |R|. The “matters” cut is not applied: '
                       'a clean probe with a small ζ error is still a clean probe.',
                       className='kosma-muted', style={'fontSize': '12px', 'margin': '4px 0'}),
                _ai_table_slot('ai-tbl-tracers'),
            ], style={'flex': '1', 'minWidth': '380px', 'marginRight': '12px'}),
            html.Div([
                html.Strong('Lines that mislead most — correction priority'),
                html.P('Every species sorted by ζ error. A G0-modulated '
                       'species can lead it: the error is real, its cause is not cosmic rays.',
                       className='kosma-muted', style={'fontSize': '12px', 'margin': '4px 0'}),
                _ai_table_slot('ai-tbl-problematic'),
            ], style={'flex': '1', 'minWidth': '380px'}),
        ], style=_AI_ROW),
        html.Strong('All species, graded (cascade order)'), _ai_table_slot('ai-tbl-verdicts'),
        _doc_details('Column guide', 'attenuation_workflow.md', 'Reconciliation'),
        html.H4('Where does each species become CR-led? (ζ regimes)'),
        html.P('The ζ axis is cut into equal-log regimes and the three steps re-run on each; '
               'the χ swing still spans its full range inside a regime. A line inert at low ζ '
               'grades “no response” over the whole grid yet can be a clean probe at high ζ. '
               'Cell text: verdict and |R| [dex]. The top regime has less room for a rightward '
               'match, so it holds more Δ = 0 cells and its errors are conservative — a grid '
               'limit.',
               className='kosma-muted', style={'fontSize': '12px'}),
        _ai_options(
            'Figure options',
            _ai_field('ζ regimes', _ai_number('ai-zeta-bins', 3, min=1, max=8, step=1),
                      'Equal-log-width ζ regimes of this matrix.')),
        _ai_graph('ai-fig-zeta'),
        html.Strong('Best regime per species (CR-led in at least one regime)'),
        _ai_table_slot('ai-tbl-zeta'),
        html.Strong('Where to follow up the robust attenuation probes'),
        html.P('Step-1 regime winners restricted to species graded robust attenuation probe.',
               className='kosma-muted', style={'fontSize': '12px', 'margin': '4px 0'}),
        _ai_table_slot('ai-tbl-followup'),
        _doc_details('Where to go next', 'attenuation_workflow.md', '8. Stage 7'),
    ]
    three_d_tab = [
        step_intro('The same three steps re-run per (n_H, χ, ζ) box, the '
                   'attenuation impact matrix and the scope of each probe. Needs Mode = full '
                   '3-D grid and a Compute; it is only calculated when this sub-tab is open.'),
        _ai_options(
            'Impact matrix options',
            _ai_field('D grid', _choice(
                id='ai-d-grid', value='native', options=[
                    {'label': ' native models', 'value': 'native'},
                    {'label': ' resampled cube', 'value': 'interp'}], **_RADIO),
                'The grid behind the D matrix, its ranking and the observer table: the '
                'slopes of the models themselves, or of the resampled cube. The |Δ| matrix '
                'always uses the resampled cube. With resampling off they are the same grid.'),
            _ai_field('Metric', _choice(
                id='ai-impact-metric', value='error_dex', options=[
                    {'label': ' |Δ| (ζ error)', 'value': 'error_dex'},
                    {'label': ' |R| (response)', 'value': 'abs_response_dex'}], **_RADIO),
                '|Δ| is the dex error in ζ made by ignoring attenuation; |R| the change in '
                'the line at fixed conditions. |Δ| ≈ |R| / |S|, so |R| can rank a steep line '
                'above one whose ζ is more biased.'),
            _ai_field('Rows from D', dcc.Checklist(
                id='ai-impact-pair', value=['on'],
                options=[{'label': ' pair with D matrix', 'value': 'on'}], **_RADIO),
                'The impact matrix takes its rows from the CR-dominance (D) '
                'matrix, so each species sits in the same row of both.'),
            _ai_field('Rows', _ai_number('ai-impact-top', 15, min=1, step=1),
                      'Species drawn: the largest median over the attenuated boxes.'),
            _ai_field('Exclude', _ai_text('ai-impact-exclude', ''),
                      'Comma-separated species dropped before the ranking, e.g. CH3OH.'),
            _ai_field('min f_att', _ai_number('ai-min-f-att', 0.0, min=0, max=1, step=0.01),
                      'Boxes whose median CR-attenuated mass fraction is ≤ this never '
                      'switched attenuation on: blank in the impact matrix, left out of its '
                      'ranking and of the probe scope. Needs the attenuated grid as HDF5 '
                      'overlay.')),
        html.Div(id='ai-3d-hint', className='kosma-muted',
                 children='Compute in 3-D mode to fill this page.'),
        html.Div(id='ai-3d-wrap', style={'display': 'none'}, children=[
            html.H4('3-D · verdicts per environment'),
            html.P('Each column is a box from the bins in the setup panel: the three '
                   'steps re-run on its cells. The verdict tests only the χ part of the swing '
                   '(across χ at fixed n_H); the n_H part is largely the attenuation itself and '
                   'is reported, not penalised. Read a row to see where a species is a good or a bad tracer; pick an '
                   'environment below for its own lists. The strips under the matrix give each '
                   'column\'s n_H, χ and ζ level (light → dark = low → high); hover a cell for '
                   'the box and the ranges it covers. low / mid / high are cuts of the loaded '
                   'grid between its own min and max, not physical thresholds.',
                   className='kosma-muted', style={'fontSize': '12px'}),
            _ai_graph('ai-fig-env-matrix'),
            html.Strong('Where each species is a CR tracer (most robust-probe boxes first) — '
                        'the row order of the matrix'),
            _ai_table_slot('ai-tbl-best-regimes'),
            html.P('The same matrix as one row per species: in how many of the boxes '
                   'is it a robust attenuation probe, robust with small bias, or G0-modulated. A species whose '
                   '"Probe in" sits well below "Graded boxes" is a probe only in the environment '
                   'named beside it, not one you can quote for the whole grid.',
                   className='kosma-muted', style={'fontSize': '12px'}),
            _ai_table_slot('ai-tbl-env-tally'),
            html.H4('3-D · attenuation impact per environment'),
            html.P('Median |Δ| (the ζ error made by ignoring attenuation) per species and '
                   'environment, columns grouped by ζ; rows are the species with the largest '
                   'median over the boxes. ▲ / ▼: the line gets brighter / fainter '
                   'when attenuated. Strips under the matrix: χ, n_H and ζ level of each column. '
                   'With the attenuated grid loaded as HDF5 overlay a fourth strip carries the '
                   'CR-attenuated mass fraction f_att; columns with f_att ≤ min f_att never switched attenuation '
                   'on and are blank and left out of the ranking.',
                   className='kosma-muted', style={'fontSize': '12px'}),
            html.P('CR dominance D = |S_ζ|/(|S_ζ|+|S_χ|) per species and environment (median over '
                   'the box, 1-dex windowed slopes): 1 = the line follows ζ only, 0 = χ only. '
                   'Rows: the largest median D. With “pair with D matrix” the |Δ| matrix below '
                   'uses the same rows.',
                   className='kosma-muted', style={'fontSize': '12px'}),
            _ai_graph('ai-fig-impact-d'),
            _ai_graph('ai-fig-impact'),
            html.Strong('Impact ranking (every species, not only the rows drawn)'),
            _ai_table_slot('ai-tbl-impact'),
            html.H4('3-D · scope of each probe: everywhere, or only once n_H and χ are known?'),
            html.P('A box verdict asks whether a line is clean inside one environment; whether '
                   'its response is the same in every environment is a separate question. Only '
                   'boxes that respond (|R| ≥ response floor) enter. x: within-box swing / |R| '
                   '(left panel χ — it sets the class; right panel n_H — reported). y: spread of '
                   'the signed R between boxes / |R|. Universal probe: both below 1. Conditional '
                   'probe: clean inside each box, different between boxes — the table names the '
                   'axis that must be known.',
                   className='kosma-muted', style={'fontSize': '12px'}),
            _ai_graph('ai-fig-scope'),
            _ai_table_slot('ai-tbl-scope'),
            html.H4('3-D · observer error table'),
            html.P('An FUV field off by δ = log(χ₀_adopt/χ₀_true) gives '
                   'log(ζ_fit/ζ_true) ≃ −(S_χ/S_ζ)·δ; ignoring attenuation adds '
                   'Δ = log(ζ_match/ζ_const). Corrected rate: log ζ_corr = log ζ_fit + '
                   'median(Δ) ± σ_stat (stat) +σ_sys,+/−σ_sys,− (sys), with σ_stat² = '
                   'σ_fit² + (median(r)² + σ_r²)·σ_δ² and σ_sys,± the 84th/16th-percentile '
                   'offsets of Δ in the box. Per box: Δ (grid-'
                   'matched shift, unmatched = 0), its linear form Δ_lin = −R/S_ζ, '
                   'lin_ratio = Δ/Δ_lin (≈ 1 where the linear formula holds), S_ζ, S_χ, '
                   'r = S_χ/S_ζ and D = |S_ζ|/(|S_ζ|+|S_χ|); medians with 16–84 % ranges in the '
                   'downloads. Reliable: D ≥ 0.75 and at most half the cells unmatched.',
                   className='kosma-muted', style={'fontSize': '12px'}),
            html.Div([
                html.Button('Download CSV', id='ai-obs-csv', n_clicks=0,
                            className='btn btn-ghost btn-sm', style={'marginRight': '8px'}),
                html.Button('Download compact CSV', id='ai-obs-compact', n_clicks=0,
                            className='btn btn-ghost btn-sm', style={'marginRight': '8px'}),
                html.Button('Download LaTeX (reliable boxes)', id='ai-obs-tex', n_clicks=0,
                            className='btn btn-ghost btn-sm'),
                dcc.Download(id='ai-obs-download'),
            ], style={'margin': '4px 0 8px'}),
            _ai_table_slot('ai-tbl-observer'),
            html.Div([
                _ai_field('Species to inspect', dcc.Dropdown(id='ai-box-species', options=[],
                                                             value=[], multi=True),
                          'One row of figures per species: every box in the probe plane '
                          '(★ = whole cube), and its response per (n_H, χ) box and ζ level. '
                          'Default: the conditional probes.'),
                _ai_field('Slices show', _choice(
                    id='ai-slice-metric', value='response_dex', options=[
                        {'label': ' R (signed)', 'value': 'response_dex'},
                        {'label': ' |Δ| (ζ error)', 'value': 'error_dex'}], **_RADIO),
                    'Signed R uses a diverging scale, so sign flips between environments '
                    'stand out.'),
            ], className='ai-grid'),
            dcc.Loading(type='circle', children=html.Div(id='ai-box-figs')),
            html.Strong('Environment'),
            html.P('The strips of the impact matrix, in the same order: click a column to '
                   'choose its environment. The lists below are for that environment only.',
                   className='kosma-muted', style={'fontSize': '12px', 'margin': '4px 0'}),
            dcc.Store(id='ai-env-pick'),
            dcc.Graph(id='ai-env-legend', figure=placeholder_fig('Compute in 3-D mode to fill this legend'),
                      config={'displayModeBar': False}),
            html.Div(id='ai-env-name', style={'fontSize': '13px', 'fontWeight': '600',
                                              'margin': '4px 0 10px'}),
            html.Div([
                html.Div([html.Strong('Best CR probes here'), _ai_table_slot('ai-env-tracers')],
                         style={'flex': '1', 'minWidth': '380px', 'marginRight': '12px'}),
                html.Div([html.Strong('Lines that mislead most here'),
                          _ai_table_slot('ai-env-problematic')],
                         style={'flex': '1', 'minWidth': '380px'}),
            ], style=_AI_ROW),
            _doc_details('How the 3-D mode works', 'attenuation_good_values.md', '3-D mode'),
        ]),
    ]
    guide = [
        _doc_details('Good values — what to look for in every figure and table',
                     'attenuation_good_values.md', 'Good values', open_=True),
        _doc_details('Where each quantity lives in this tab', 'attenuation_good_values.md',
                     'Where each quantity lives'),
        _doc_details('3-D mode', 'attenuation_good_values.md', '3-D mode'),
        _doc_details('Pitfalls', 'attenuation_workflow.md', '10. Pitfalls'),
        _doc_details('probe_margin and the ζ error, in pictures (with a worked example)',
                     'probe_margin_explained.md'),
        _doc_details('The full workflow', 'attenuation_workflow.md'),
    ]

    def sub(label, value, children):
        return dcc.Tab(label=label, value=value, style=_NESTED_TAB_STYLE,
                       selected_style=_NESTED_TAB_SEL, children=children)

    return [
        html.P('Compare the constant-CR grid with its attenuated twin: which tracers move, how '
               'wrong the inferred ζ gets, whether a tracer reports cosmic rays or the radiation '
               'field, and one verdict per tracer — for one density slice or the whole 3-D grid.',
               style=_PAGE_INTRO),
        html.Details([html.Summary('What this page answers'), info], className='kosma-details'),
        selection, setup,
        html.Div([
            html.Button('Compute', id='ai-btn-compute', n_clicks=0, className='btn btn-primary'),
            html.Div(id='ai-status', className='load-status'),
        ], className='ai-run-bar'),
        html.Div(id='ai-progress-wrap', className='probe-progress', style={'display': 'none'},
                 children=[
            html.Div(className='probe-progress-track', children=[
                html.Div(id='ai-progress-fill', className='probe-progress-fill',
                         style={'width': '0%'})]),
            html.Div(id='ai-progress-label', className='kosma-muted probe-progress-label'),
        ]),
        dcc.Store(id='ai-state', data=0),
        dcc.Store(id='ai-render', data=0),
        dcc.Store(id='ai-render-3d', data=0),
        dcc.Interval(id='ai-progress-interval', interval=400, disabled=True, n_intervals=0),
        thresholds,
        html.Div(id='ai-notes'),
        dcc.Tabs(id='ai-subtabs', value='ai-breadth', style={'marginTop': '4px'},
                 content_style={'paddingTop': '16px'}, children=[
            sub('1 · Breadth', 'ai-breadth', breadth),
            sub('2 · Magnitude & probe', 'ai-magnitude', magnitude),
            sub('3 · Verdicts', 'ai-verdicts', verdicts),
            sub('4 · 3-D environments', 'ai-3d', three_d_tab),
            sub('Guide', 'ai-guide', guide),
        ]),
    ]


def _probe_ranking_page():
    """Layout for the Probe ranking tab."""
    info = html.Div(className='probe-info', children=[
        html.Div([
            html.Strong('How the score works'),
            html.P(
                'At each fixed environment (typically n_H × G₀) the selected quantity is '
                'read along the cosmic-ray axis ζ.  The axis is split into CRIR regimes '
                'so a high score always belongs to a specific cosmic-ray range rather than '
                'an average over the whole grid.',
                style={'margin': '6px 0 10px'},
            ),
            html.Div(className='probe-math', children=[
                html.Div([html.Span('S = F × V', className='probe-eq'),
                          html.Span('probe score in [0, 1]', className='kosma-muted')]),
                html.Div([html.Span('R = Δlog₁₀(y) / log₁₀(R_cap)', className='probe-eq'),
                          html.Span('dynamic range, default R_cap = 100', className='kosma-muted')]),
                html.Div([html.Span('V = R/(1+R)  (or min(R, 1) if R ≤ 1)', className='probe-eq'),
                          html.Span('variation factor', className='kosma-muted')]),
                html.Div([html.Span('F = (active log-ζ span) / (total log-ζ span)', className='probe-eq'),
                          html.Span('functional factor; halved if > 1 reversal', className='kosma-muted')]),
                html.Div([html.Span('|d log y / d log ζ| < log₁₀(f)', className='probe-eq'),
                          html.Span('plateau (uninformative); default f = 3 per decade', className='kosma-muted')]),
            ]),
            html.P(
                'Relative quartiles colour tracers within one environment.  Absolute bands '
                'are S ≥ 0.59 (strong), ≥ 0.39 (good), ≥ 0.20 (moderate), else weak.  '
                'Clump-integrated X uses ∫ 4π r² n dr / ∫ 4π r² n_H dr.',
                style={'margin': '10px 0 0'},
            ),
            html.P([
                html.Strong('Method. '),
                'The probe ranking follows the approach published by Albertsson, '
                'Kauffmann & Menten (2018), who mapped how cosmic-ray ionization '
                'drives the abundances of interstellar species to identify CRIR tracers:',
                html.Br(),
                html.Span([
                    'Albertsson, T., Kauffmann, J., & Menten, K. M. 2018, ',
                    html.I('Atlas of Cosmic-Ray-induced Astrochemistry'),
                    ', ApJ, 868, 40.  ',
                    html.A('doi:10.3847/1538-4357/aae775',
                           href='https://doi.org/10.3847/1538-4357/aae775',
                           target='_blank', rel='noopener noreferrer'),
                    '  ·  ',
                    html.A('ADS', href='https://ui.adsabs.harvard.edu/abs/2018ApJ...868...40A',
                           target='_blank', rel='noopener noreferrer'),
                    '  ·  ',
                    html.A('arXiv:1811.02862', href='https://arxiv.org/abs/1811.02862',
                           target='_blank', rel='noopener noreferrer'),
                ], className='kosma-muted'),
            ], style={'margin': '10px 0 0'}),
        ]),
    ])

    scoring = _advanced_details(
        'Scoring parameters',
        html.Div([
            html.Div([
                html.Label('Plateau factor f (per decade)', style=_CTRL_LABEL),
                dcc.Input(id='pr-plateau-factor', type='number', value=3.0,
                          min=1.05, max=20, step=0.25,
                          className='kosma-input', style={'width': '100%'}),
            ], style={**_CTRL_BOX, 'minWidth': '160px'}),
            html.Div([
                html.Label('Min observable value', style=_CTRL_LABEL),
                dcc.Input(id='pr-min-abund', type='number', value=1e-15,
                          className='kosma-input', style={'width': '100%'}),
            ], style={**_CTRL_BOX, 'minWidth': '150px'}),
            html.Div([
                html.Label('Min CRIR points', style=_CTRL_LABEL),
                dcc.Input(id='pr-min-points', type='number', value=4,
                          min=2, max=50, step=1,
                          className='kosma-input', style={'width': '100%'}),
            ], style={**_CTRL_BOX, 'minWidth': '120px'}),
            html.Div([
                html.Label('Min log₁₀ ζ span', style=_CTRL_LABEL),
                dcc.Input(id='pr-min-span', type='number', value=0.5,
                          min=0.1, max=4, step=0.1,
                          className='kosma-input', style={'width': '100%'}),
            ], style={**_CTRL_BOX, 'minWidth': '130px'}),
            html.Div([
                html.Label('Variation cap R_cap', style=_CTRL_LABEL),
                dcc.Input(id='pr-var-cap', type='number', value=100.0,
                          min=2, max=1e6, step=1,
                          className='kosma-input', style={'width': '100%'}),
            ], style={**_CTRL_BOX, 'minWidth': '130px'}),
            html.Div([
                html.Label('“Good” score threshold', style=_CTRL_LABEL),
                dcc.Input(id='pr-good-score', type='number', value=0.3,
                          min=0, max=1, step=0.05,
                          className='kosma-input', style={'width': '100%'}),
            ], style={**_CTRL_BOX, 'minWidth': '150px'}),
            html.Div([
                html.Label('Interpolation', style=_CTRL_LABEL),
                dcc.Checklist(
                    id='pr-interp-enable',
                    options=[{'label': ' resample grid before ranking (3-D)', 'value': 'on'}],
                    value=['on'],
                    **_RADIO,
                ),
                html.Label('Resample size n×n×n', style={**_CTRL_LABEL, 'marginTop': '8px'}),
                dcc.Input(
                    id='pr-interp-n',
                    type='number',
                    value=60,
                    min=2,
                    max=200,
                    step=1,
                    className='kosma-input',
                    style={'width': '100%'},
                ),
                html.Span(
                    'On by default: interpolate n × G₀ × ζ '
                    'to n×n×n, score, then snap to native nodes (median). '
                    'Turn off only for a fast native-grid preview.',
                    className='kosma-muted',
                    style={'fontSize': '11px', 'display': 'block', 'marginTop': '4px'},
                ),
            ], style={**_CTRL_BOX, 'minWidth': '240px', 'flex': '1.5'}),
            html.Div([
                html.Label('CRIR regime edges (s⁻¹)', style=_CTRL_LABEL),
                dcc.Input(id='pr-regime-edges', type='text', value='1e-16',
                          placeholder='1e-16   or  1e-17, 1e-15   or  full',
                          className='kosma-input', style={'width': '100%'}),
                html.Span('Interior splits only; grid min/max bound the outer regimes. '
                          'Use “full” for a single regime.',
                          className='kosma-muted',
                          style={'fontSize': '11px', 'display': 'block', 'marginTop': '4px'}),
            ], style={'flex': '1.6', 'minWidth': '220px', 'marginRight': '0'}),
        ], style=_PANEL_ROW),
    )

    return [
        html.P(
            'Rank species, column densities or line intensities as cosmic-ray probes '
            'on the loaded 3-D grid (n_H × G₀ × ζ, with mass, metallicity and attenuation '
            'held at the current sliders).  Choose tracers and scoring, compute once, '
            'then inspect the environment ranking, score heatmaps, and the '
            'response curves that the score is based on — three complementary views, '
            'not duplicate plots.',
            style=_PAGE_INTRO,
        ),
        info,
        html.Div([
            html.Div([
                html.Label('Quantity', style=_CTRL_LABEL),
                _choice(id='pr-quantity', options=PROBE_QUANTITY_OPTIONS,
                               value='rel_abund', **_RADIO),
            ], style={'flex': '1.2', 'minWidth': '180px', 'marginRight': '12px'}),
            html.Div([
                html.Label('Tracers', style=_CTRL_LABEL),
                dcc.Dropdown(id='pr-tracers', options=[], value=[], multi=True,
                             placeholder='Load a grid… then pick species or lines',
                             style={'fontSize': '13px'}),
            ], style={'flex': '2.4', 'minWidth': '260px', 'marginRight': '8px'}),
            html.Button('Typical', id='pr-btn-typical', n_clicks=0,
                        className='btn btn-ghost btn-sm', style=_ALL_BTN_STYLE),
            html.Button('Add all', id='pr-btn-all', n_clicks=0,
                        className='btn btn-primary btn-sm',
                        style={**_ALL_BTN_STYLE, 'marginLeft': '6px'}),
            html.Div([
                html.Label('Ratios', style=_CTRL_LABEL),
                dcc.Checklist(id='pr-include-ratios',
                              options=[{'label': ' include pairs', 'value': 'on'}],
                              value=[], **_RADIO),
            ], style={**_CTRL_BOX, 'minWidth': '130px', 'marginLeft': '12px'}),
            html.Div(id='pr-idef-wrap', children=[
                html.Label('Intensity units', style=_CTRL_LABEL),
                _choice(id='pr-idef', options=SIMLINE_MAPFIT_IDEF_OPTIONS,
                               value=SIMLINE_DEFAULT_IDEF, **_RADIO),
            ], style={**_CTRL_BOX, 'minWidth': '160px', 'display': 'none'}),
        ], className='kosma-panel', style=_PANEL_ROW),
        scoring,
        html.Div([
            html.Button('Compute ranking', id='pr-btn-compute', n_clicks=0,
                        className='btn btn-primary',
                        style={'marginRight': '12px'}),
            html.Div(id='pr-status', className='load-status',
                     style={'display': 'inline-block'}),
        ], style={'padding': '0 4px 12px'}),
        html.Div(id='pr-progress-wrap', className='probe-progress',
                 style={'display': 'none'}, children=[
            html.Div(className='probe-progress-track', children=[
                html.Div(id='pr-progress-fill', className='probe-progress-fill',
                         style={'width': '0%'}),
            ]),
            html.Div(id='pr-progress-label',
                     className='kosma-muted probe-progress-label'),
        ]),
        dcc.Store(id='pr-state', data=0),
        dcc.Interval(id='pr-progress-interval', interval=400, disabled=True,
                     n_intervals=0),
        dcc.Tabs(id='pr-subtabs', value='pr-env',
                 style={'marginTop': '4px'},
                 content_style={'paddingTop': '16px'}, children=[
                dcc.Tab(label='Environment ranking', value='pr-env',
                        style=_NESTED_TAB_STYLE, selected_style=_NESTED_TAB_SEL,
                        children=[
                    html.P('Top tracers at selected (n_H, G₀) nodes.  Each selected CRIR '
                           'regime is its own figure so low- and high-ζ rankings stay '
                           'independent.  Density is labelled to the left of each row.  '
                           'Green / Q1 colours only appear when at least one tracer has S > 0; '
                           'a note is shown when a regime or panel has nothing informative.',
                           style=_PAGE_INTRO),
                    html.Div([
                        html.Div([
                            html.Label(id='pr-n-label',
                                       children=_math_label(r'$n_{\mathrm{H}}$'),
                                       style=_CTRL_LABEL),
                            dcc.Dropdown(id='pr-n-values', options=[], value=[],
                                         multi=True, style={'fontSize': '13px'}),
                        ], style={'flex': '1.4', 'minWidth': '180px', 'marginRight': '12px'}),
                        html.Div([
                            html.Label(id='pr-fuv-label',
                                       children=_math_label(r'$G_0$'),
                                       style=_CTRL_LABEL),
                            dcc.Dropdown(id='pr-fuv-values', options=[], value=[],
                                         multi=True, style={'fontSize': '13px'}),
                        ], style={'flex': '1.4', 'minWidth': '180px', 'marginRight': '12px'}),
                        html.Div([
                            html.Label('CRIR regime', style=_CTRL_LABEL),
                            dcc.Dropdown(id='pr-regime', options=[], value=[],
                                         multi=True, style={'fontSize': '13px'}),
                        ], style={'flex': '1.6', 'minWidth': '200px', 'marginRight': '12px'}),
                        html.Div([
                            html.Label('Top N per panel', style=_CTRL_LABEL),
                            dcc.Input(id='pr-top-n', type='number', value=8,
                                      min=3, max=30, step=1,
                                      className='kosma-input', style={'width': '90px'}),
                        ], style={**_CTRL_BOX, 'minWidth': '110px'}),
                        html.Div([
                            html.Label('Show', style=_CTRL_LABEL),
                            _choice(id='pr-tracer-filter',
                                           options=PROBE_FILTER_OPTIONS,
                                           value='both', **_SEG),
                        ], style={**_CTRL_BOX, 'minWidth': '200px'}),
                        html.Div([
                            html.Label('Bar colours', style=_CTRL_LABEL),
                            _choice(id='pr-color-mode',
                                           options=PROBE_COLOR_OPTIONS,
                                           value='quartile', **_RADIO),
                        ], style={**_CTRL_BOX, 'minWidth': '220px', 'marginRight': '0'}),
                    ], className='kosma-panel', style=_PANEL_ROW),
                    html.Div(id='pr-env-note', className='probe-empty-note'),
                    html.Div(id='pr-plot-env'),
                ]),
                dcc.Tab(label='Tables', value='pr-tables',
                        style=_NESTED_TAB_STYLE, selected_style=_NESTED_TAB_SEL,
                        children=[
                    html.P('Ranking tables.  Each sub-tab shows a '
                           'different view of the last computed ranking; use the '
                           'Environment ranking tab for bar charts at selected '
                           '(n_H, G₀) nodes.',
                           style=_PAGE_INTRO),
                    dcc.Tabs(id='pr-table-subtabs', value='pr-tbl-env',
                             style={'marginTop': '4px'},
                             content_style={'paddingTop': '12px'},
                             children=[
                        dcc.Tab(label='Environment ranking', value='pr-tbl-env',
                                style=_NESTED_TAB_STYLE, selected_style=_NESTED_TAB_SEL,
                                children=[html.Div(id='pr-table-env')]),
                        dcc.Tab(label='Summary', value='pr-tbl-summary',
                                style=_NESTED_TAB_STYLE, selected_style=_NESTED_TAB_SEL,
                                children=[html.Div(id='pr-table-summary')]),
                        dcc.Tab(label='Robustness', value='pr-tbl-robust',
                                style=_NESTED_TAB_STYLE, selected_style=_NESTED_TAB_SEL,
                                children=[html.Div(id='pr-table-robust')]),
                        dcc.Tab(label='Regime leaders', value='pr-tbl-regime-top',
                                style=_NESTED_TAB_STYLE, selected_style=_NESTED_TAB_SEL,
                                children=[html.Div(id='pr-table-regime-top')]),
                        dcc.Tab(label='Slice scores', value='pr-tbl-slice',
                                style=_NESTED_TAB_STYLE, selected_style=_NESTED_TAB_SEL,
                                children=[html.Div(id='pr-table-slice')]),
                    ]),
                ]),
                dcc.Tab(label='Score heatmap', value='pr-heat',
                        style=_NESTED_TAB_STYLE, selected_style=_NESTED_TAB_SEL,
                        children=[
                    html.P('One figure per tracer: median probe score '
                           'on the native (n_H, G₀) plane after interpolating the cube '
                           '(default 60³).  CRIR regimes sit side by side.  Q1 (green) '
                           'is the top 25% by median score in a regime.',
                           style=_PAGE_INTRO),
                    html.Div([
                        html.Div([
                            html.Label('Tracers', style=_CTRL_LABEL),
                            dcc.Dropdown(id='pr-hm-species', options=[], value=[],
                                         multi=True, style={'fontSize': '13px'}),
                        ], style={'flex': '2', 'minWidth': '220px', 'marginRight': '8px'}),
                        html.Button('Q1 (green)', id='pr-hm-btn-typical', n_clicks=0,
                                    className='btn btn-ghost btn-sm', style=_ALL_BTN_STYLE),
                        html.Button('Add all', id='pr-hm-btn-all', n_clicks=0,
                                    className='btn btn-primary btn-sm',
                                    style={**_ALL_BTN_STYLE, 'marginLeft': '6px',
                                           'marginRight': '12px'}),
                        html.Div([
                            html.Label('Colour metric', style=_CTRL_LABEL),
                            dcc.Dropdown(id='pr-hm-metric', options=PROBE_METRIC_OPTIONS,
                                         value='probe_score', clearable=False,
                                         style={'fontSize': '13px'}),
                        ], style={'flex': '1.2', 'minWidth': '160px', 'marginRight': '12px'}),
                        html.Div([
                            html.Label('Colormap', style=_CTRL_LABEL),
                            dcc.Dropdown(id='pr-hm-colorscale',
                                         options=GRID_COLORMAP_OPTIONS,
                                         value=DEFAULT_GRID_COLORMAP, clearable=False,
                                         style={'fontSize': '13px'}),
                        ], style={'flex': '1', 'minWidth': '130px', 'marginRight': '12px'}),
                        html.Div([
                            html.Label('Regime', style=_CTRL_LABEL),
                            dcc.Dropdown(id='pr-hm-regime', options=[], value='all',
                                         clearable=False, style={'fontSize': '13px'}),
                        ], style={'flex': '1.4', 'minWidth': '180px', 'marginRight': '12px'}),
                        html.Div([
                            html.Label('Colour scale', style=_CTRL_LABEL),
                            dcc.Checklist(id='pr-hm-log',
                                          options=[{'label': ' log colour', 'value': 'on'}],
                                          value=[], **_RADIO),
                        ], style={**_CTRL_BOX, 'minWidth': '120px', 'marginRight': '0'}),
                    ], className='kosma-panel', style=_PANEL_ROW),
                    html.Div(id='pr-hm-note', className='probe-empty-note'),
                    html.Div(id='pr-plot-heatmap'),
                ]),
                dcc.Tab(label='Response vs CRIR', value='pr-trends',
                        style=_NESTED_TAB_STYLE, selected_style=_NESTED_TAB_SEL,
                        children=[
                    html.P('The curves behind the score: quantity versus ζ on the original '
                           'n × G₀ × ζ grid (not the interpolated cube).  Coloured lines are '
                           'G₀ values; grey bands mark local plateaus; dashed vertical lines '
                           'are regime boundaries.',
                           style=_PAGE_INTRO),
                    html.Div([
                        html.Div([
                            html.Label('Species / lines', style=_CTRL_LABEL),
                            dcc.Dropdown(id='pr-tr-species', options=[], value=[],
                                         multi=True, style={'fontSize': '13px'}),
                        ], style={'flex': '2', 'minWidth': '220px', 'marginRight': '12px'}),
                        html.Div([
                            html.Label(id='pr-tr-n-label',
                                       children=_math_label(r'$n_{\mathrm{H}}$'),
                                       style=_CTRL_LABEL),
                            dcc.Dropdown(id='pr-tr-n', options=[], value=None,
                                         clearable=False, style={'fontSize': '13px'}),
                        ], style={'flex': '1', 'minWidth': '140px', 'marginRight': '12px'}),
                        html.Div([
                            html.Label(id='pr-tr-fuv-label',
                                       children=_math_label(r'$G_0$'),
                                       style=_CTRL_LABEL),
                            dcc.Dropdown(id='pr-tr-fuv', options=[], value=[],
                                         multi=True, style={'fontSize': '13px'}),
                        ], style={'flex': '1.3', 'minWidth': '160px', 'marginRight': '12px'}),
                        html.Div([
                            html.Label('Y scale', style=_CTRL_LABEL),
                            _choice(id='pr-tr-yscale', options=_SCALE_OPTIONS,
                                           value='log', **_SEG),
                        ], style={**_CTRL_BOX, 'minWidth': '140px'}),
                        html.Div([
                            html.Label('Panels / row', style=_CTRL_LABEL),
                            dcc.Input(id='pr-tr-ncol', type='number', value=3,
                                      min=1, max=4, step=1,
                                      className='kosma-input', style={'width': '80px'}),
                        ], style={**_CTRL_BOX, 'minWidth': '110px'}),
                        html.Div([
                            html.Label('Plateaus', style=_CTRL_LABEL),
                            dcc.Checklist(id='pr-tr-plateau',
                                          options=[{'label': ' shade', 'value': 'on'}],
                                          value=['on'], **_RADIO),
                        ], style={**_CTRL_BOX, 'minWidth': '110px', 'marginRight': '0'}),
                    ], className='kosma-panel', style=_PANEL_ROW),
                    dcc.Graph(id='pr-plot-trends',
                              figure=placeholder_fig('Compute a ranking, then pick tracers'),
                              config=_GRAPH_CFG, mathjax=True, style={'height': '480px'}),
                ]),
                dcc.Tab(label='CR vs FUV dominance', value='pr-dominance',
                        style=_NESTED_TAB_STYLE, selected_style=_NESTED_TAB_SEL,
                        children=[
                    html.P('Complement to the ζ-only probe score: at each density, the local slopes '
                           'S_ζ = dlog X/dlog ζ and S_χ = dlog X/dlog χ₀ over a ±baseline/2 '
                           'window give D = |S_ζ|/(|S_ζ|+|S_χ|): 1 = X moves with ζ only '
                           '(clean CR tracer), 0 = with χ₀ only. Black lines are iso-X '
                           'contours: horizontal → CR tracer, vertical → FUV tracer. Uses the '
                           'reference (constant-CR) cube of the last ranking run.',
                           style=_PAGE_INTRO),
                    html.Div([
                        html.Div([
                            html.Label('Species / lines', style=_CTRL_LABEL),
                            dcc.Dropdown(id='pr-dom-species', options=[], value=[],
                                         multi=True, style={'fontSize': '13px'}),
                        ], style={'flex': '2', 'minWidth': '220px', 'marginRight': '12px'}),
                        html.Div([
                            html.Label('Densities n_H (cm⁻³)', style=_CTRL_LABEL),
                            dcc.Input(id='pr-dom-slices', type='text', value='1e3, 1e5',
                                      debounce=True, style={'width': '120px'}),
                        ], style={**_CTRL_BOX, 'minWidth': '130px'}),
                        html.Div([
                            html.Label('Baseline (dex)', style=_CTRL_LABEL),
                            dcc.Input(id='pr-dom-baseline', type='number', value=1.0,
                                      min=0.05, max=NUM_INPUT_MAX, step=0.1, debounce=True, style={'width': '80px'}),
                        ], style={**_CTRL_BOX, 'minWidth': '100px'}),
                        html.Div([
                            html.Label('Dominance ratio', style=_CTRL_LABEL),
                            dcc.Input(id='pr-dom-ratio', type='number', value=3.0,
                                      min=1, max=NUM_INPUT_MAX, step=0.5, debounce=True, style={'width': '80px'}),
                        ], style={**_CTRL_BOX, 'minWidth': '110px'}),
                        html.Div([
                            html.Label('Min abundance', style=_CTRL_LABEL),
                            dcc.Input(id='pr-dom-minab', type='number',
                                      value=pr.DEFAULT_MIN_ABUNDANCE, debounce=True,
                                      style={'width': '90px'}),
                        ], style={**_CTRL_BOX, 'minWidth': '110px'}),
                        html.Div([
                            html.Label('Mesh', style=_CTRL_LABEL),
                            dcc.Checklist(id='pr-dom-smooth',
                                          options=[{'label': ' fine mesh', 'value': 'on'}],
                                          value=[], **_RADIO),
                        ], style={**_CTRL_BOX, 'minWidth': '120px', 'marginRight': '0'}),
                    ], className='kosma-panel', style=_PANEL_ROW),
                    dcc.Loading(type='circle', children=[
                        dcc.Graph(id='pr-plot-dominance',
                                  figure=placeholder_fig('Compute a ranking, then pick species'),
                                  config=_GRAPH_CFG),
                        html.Div(id='pr-dominance-table', style={'marginTop': '10px'}),
                    ]),
                ]),
        ]),
    ]


def _slider_block(d):
    """One labelled slider for parameter index d (hidden until grid loads)."""
    p = PARAM_DEFS[d]
    unit = f'  ({p["unit"]})' if p['unit'] else ''
    return html.Div(id={'role': 'slider-wrap', 'idx': d},
                    style={'display': 'none', 'flex': '1 1 240px',
                           'minWidth': '210px', 'marginRight': '24px',
                           'marginBottom': '8px'},
                    children=[
        html.Label(f'{p["name"]}{unit}', style=_CTRL_LABEL),
        dcc.Slider(id=f'slider-{d}', min=0, max=1, step=1, value=0, marks={},
                   tooltip={'placement': 'top', 'always_visible': False}),
        html.Div(id=f'slabel-{d}',
                 style={'textAlign': 'center', 'color': p['color'],
                        'fontSize': '14px', 'marginTop': '2px', 'fontWeight': '600'}),
    ])


def _net_slider_block(d):
    """Copy of grid slider ``d`` next to the reaction network (kept in sync)."""
    p = PARAM_DEFS[d]
    unit = f'  ({p["unit"]})' if p['unit'] else ''
    return html.Div(id=f'net-slider-wrap-{d}', style={'display': 'none'}, children=[
        html.Label(f'{p["name"]}{unit}', style=_CTRL_LABEL),
        dcc.Slider(id=f'net-slider-{d}', min=0, max=1, step=1, value=0, marks={},
                   tooltip={'placement': 'top', 'always_visible': False}),
        html.Div(id=f'net-slabel-{d}',
                 style={'textAlign': 'center', 'color': p['color'],
                        'fontSize': '14px', 'marginTop': '2px', 'fontWeight': '600'}),
    ])


def _shift_control_row(prefix=''):
    """Attenuation x-shift controls; ``prefix`` distinguishes Grid vs Intensities tab IDs."""
    scan_id = f'{prefix}shift-scan-direction'
    rtol_id = f'{prefix}shift-match-rtol'
    return html.Div([
        html.Div([
            html.Label('X-shift scan direction', style=_CTRL_LABEL),
            dcc.Dropdown(
                id=scan_id, options=X_SHIFT_DIRECTION_OPTIONS,
                value=X_SHIFT_SCAN_DIRECTION, clearable=False,
                className='kosma-dropdown', style={'fontSize': '13px'}),
        ], style={'flex': '2', 'minWidth': '240px', 'marginRight': '12px'}),
        html.Div([
            html.Label('Intensity match tolerance (rtol)', style=_CTRL_LABEL),
            dcc.Input(id=rtol_id, type='number', value=X_SHIFT_MATCH_RTOL,
                      min=0, max=1, step=0.005,
                      className='kosma-input',
                      style={**_INPUT_STYLE, 'width': '100px'}),
            html.Span('  relative band around target intensity',
                      className='kosma-muted',
                      style={'fontSize': '11px', 'marginLeft': '8px'}),
        ], style={'flex': '1.2', 'minWidth': '200px'}),
    ], className='kosma-panel', style=_PANEL_ROW)


def _int_contour_overlay_row():
    """Observational boundary and optional user contour levels for intensity grids."""
    return html.Div([
        html.Div([
            html.Label('Observational boundary', style=_CTRL_LABEL),
            dcc.Checklist(
                id='int-obs-boundary',
                options=[{'label': f'  {INT_OBS_BOUNDARY_JTEMP:g} K km/s detection limit (red)',
                          'value': 'show'}],
                value=['show'],
                style={'fontSize': '13px'},
            ),
            html.Span('  jtemp only — observational detection limit',
                      className='kosma-muted',
                      style={'fontSize': '11px', 'marginLeft': '8px'}),
        ], style={'flex': '1.6', 'minWidth': '280px', 'marginRight': '12px'}),
        html.Div([
            html.Label('Extra contour levels', style=_CTRL_LABEL),
            dcc.Input(
                id='int-extra-contours', type='text', value='',
                placeholder='e.g. 0.5, 1, 5  (physical units of quantity)',
                className='kosma-input',
                style={**_INPUT_STYLE, 'width': '100%'}),
            html.Span('  comma-separated; drawn on all slice panels',
                      className='kosma-muted',
                      style={'fontSize': '11px', 'marginTop': '4px',
                             'display': 'block'}),
        ], style={'flex': '2', 'minWidth': '260px', 'marginRight': '12px'}),
        html.Div([
            html.Label('Extra contour color(s)', style=_CTRL_LABEL),
            dcc.Input(
                id='int-extra-contour-color', type='text', value='',
                placeholder='empty = auto palette; or black, #00ff00, cyan',
                className='kosma-input',
                style={**_INPUT_STYLE, 'width': '100%'}),
            html.Span('  one colour for all levels, or comma-separated per level',
                      className='kosma-muted',
                      style={'fontSize': '11px', 'marginTop': '4px',
                             'display': 'block'}),
        ], style={'flex': '1.2', 'minWidth': '180px'}),
    ], className='kosma-panel', style=_PANEL_ROW)


def _rgb_channel_dropdowns(prefix, placeholder):
    """Three channel selectors + conversion factors for an RGB phase diagram."""
    boxes = []
    for i, meta in enumerate(RGB_CHANNEL_COLORS):
        boxes.append(html.Div([
            html.Label(meta['label'], style={**_CTRL_LABEL, 'color': meta['color']}),
            dcc.Dropdown(
                id=f'{prefix}rgb-sp{i}',
                options=[], value=None, clearable=False,
                placeholder=placeholder,
                style={'fontSize': '13px'}),
            html.Label('Conversion factor',
                       style={**_CTRL_LABEL, 'fontSize': '11px', 'marginTop': '6px'}),
            dcc.Input(
                id=f'{prefix}rgb-cf{i}',
                type='number', value=1, min=0, max=NUM_INPUT_MAX, step='any',
                debounce=True,
                style={**_INPUT_STYLE, 'width': '100%'}),
        ], style={'flex': '1', 'minWidth': '150px',
                  'marginRight': '12px' if i < 2 else '0'}))
    return boxes


def _rgb_slice_panel(slot_id, *, prefix, plot_id):
    """One RGB panel with its own third-axis slider (same pattern as contour slices)."""
    return html.Div([
        html.Div([
            html.Label(id=f'{prefix}slice-fixed-label-{slot_id}',
                       style={**_CTRL_LABEL, 'fontSize': '12px'}),
            dcc.Slider(id=f'{prefix}slice-slider-{slot_id}', min=0, max=1, step=1,
                       value=0, marks={},
                       tooltip={'placement': 'top', 'always_visible': False}),
            html.Div(id=f'{prefix}slice-label-{slot_id}',
                     style={'textAlign': 'center', 'fontSize': '11px',
                            'marginTop': '2px', 'fontWeight': '600'}),
        ], style={'padding': '0 4px 8px'}),
        dcc.Graph(id=plot_id, figure=placeholder_fig(),
                  config=_SLICE_GRAPH_CFG, style=_SLICE_GRAPH_STYLE),
    ], id=f'{prefix}panel-{slot_id}', style=_SLICE_PANEL_ROW)


def _rgb_grid_controls():
    """Abundance RGB phase-diagram controls (Grid slices tab)."""
    return html.Div([
        html.H4('RGB phase diagram',
                style={'fontSize': '14px', 'margin': '18px 0 6px', 'fontWeight': '600'}),
        html.P('Fractional abundance dominance of three species (RGB map). '
               'Per-channel conversion factors scale each species before the mix '
               '(e.g. mass-density weights). Optional white contours mark chemistry transitions.',
               style={**_PAGE_INTRO, 'marginBottom': '8px'}),
        html.Div(
            _rgb_channel_dropdowns('grid-', 'Load a grid\u2026')
            + [html.Div([
                html.Label('Transition contours', style=_CTRL_LABEL),
                _choice(multi=True, 
                    id='grid-rgb-transitions',
                    options=RGB_GRID_TRANSITION_OPTIONS,
                    value=[],
                    style={'fontSize': '13px'}),
                html.Label('Extra channels (in the total)',
                           style={**_CTRL_LABEL, 'marginTop': '8px'}),
                dcc.Dropdown(id='grid-rgb-extra', options=[], value=[], multi=True,
                             placeholder='e.g. JCO (grey)', style={'fontSize': '13px'}),
            ], style={'flex': '1.4', 'minWidth': '220px'})],
            className='kosma-panel',
            style={'display': 'flex', 'alignItems': 'flex-start',
                   'padding': '10px 14px', 'marginBottom': '10px', 'flexWrap': 'wrap'}),
        html.Div(
            [_rgb_slice_panel(p['id'], prefix='rgb-', plot_id=f'plot-rgb-{p["id"]}')
             for p in SLICE_PLANES],
            id='rgb-panels-wrap',
            style=_SLICE_PANELS_ROW_STYLE,
        ),
    ])


def _rgb_intensity_controls():
    """Line-intensity RGB phase-diagram controls (Intensities tab)."""
    return html.Div([
        html.H4('RGB phase diagram',
                style={'fontSize': '14px', 'margin': '18px 0 6px', 'fontWeight': '600'}),
        html.P('Fractional intensity dominance of three lines. '
               'Per-channel conversion factors scale each line before the mix '
               '(and the C\u2194CO intensity contour). '
               'H\u2194H\u2082 uses HDF5 abundances when a PDR grid is loaded; '
               'CO\u2194JCO is unavailable for intensities (no ice line).',
               style={**_PAGE_INTRO, 'marginBottom': '8px'}),
        html.Div(
            _rgb_channel_dropdowns('int-', 'Load line intensities\u2026')
            + [html.Div([
                html.Label('Transition contours', style=_CTRL_LABEL),
                _choice(multi=True, 
                    id='int-rgb-transitions',
                    options=RGB_INT_TRANSITION_OPTIONS,
                    value=[],
                    style={'fontSize': '13px'}),
            ], style={'flex': '1.6', 'minWidth': '260px'})],
            className='kosma-panel',
            style={'display': 'flex', 'alignItems': 'flex-start',
                   'padding': '10px 14px', 'marginBottom': '10px', 'flexWrap': 'wrap'}),
        html.Div(
            [_rgb_slice_panel(p['id'], prefix='int-rgb-',
                              plot_id=f'plot-int-rgb-{p["id"]}')
             for p in SLICE_PLANES],
            id='int-rgb-panels-wrap',
            style=_SLICE_PANELS_ROW_STYLE,
        ),
    ])


def _spaghetti_controls():
    """KoSens-style multi-line spaghetti / χ² intersection (Intensities tab)."""
    example = (
        'CO(1-0) = 1.2\n'
        'CO(2-1) = 3.5 \u00b1 0.7\n'
        'C+(158um) = 5.0, 1.0'
    )
    return html.Div([
        html.H4('Spaghetti contours (observed intensities)',
                style={'fontSize': '14px', 'margin': '18px 0 6px', 'fontWeight': '600'}),
        html.P(
            'Overlay model = observed intensity contours for several lines '
            'on each parameter slice. Optional error '
            'bands default to 20% of the level; with two or more lines the χ² '
            'closest point in parameter space is marked (find_nearest_contour_points).',
            style={**_PAGE_INTRO, 'marginBottom': '8px'},
        ),
        html.Div([
            html.Div([
                html.Label('Lines (optional multi-select helper)', style=_CTRL_LABEL),
                dcc.Dropdown(
                    id='int-spaghetti-lines',
                    options=[], value=[], multi=True,
                    placeholder='Load line intensities\u2026 then pick lines to seed the text box',
                    style={'fontSize': '13px'}),
            ], style={'flex': '1.4', 'minWidth': '240px', 'marginRight': '12px'}),
            html.Div([
                html.Label('Observed intensities', style=_CTRL_LABEL),
                dcc.Textarea(
                    id='int-spaghetti-contours',
                    value='',
                    placeholder=example,
                    className='kosma-input',
                    style={**_INPUT_STYLE, 'width': '100%', 'height': '96px',
                           'fontFamily': 'monospace', 'resize': 'vertical'},
                ),
                html.Span(
                    '  JSON or lines: Name = value [± err]. Names must match the line keys.',
                    className='kosma-muted',
                    style={'fontSize': '11px', 'marginTop': '4px', 'display': 'block'},
                ),
            ], style={'flex': '2', 'minWidth': '280px', 'marginRight': '12px'}),
            html.Div([
                html.Label('Options', style=_CTRL_LABEL),
                _choice(multi=True, 
                    id='int-spaghetti-options',
                    options=[
                        {'label': '  error bands (±σ)', 'value': 'bands'},
                        {'label': '  mark χ² closest point', 'value': 'chi2'},
                    ],
                    value=['bands', 'chi2'],
                    style={'fontSize': '13px'},
                ),
            ], style={'flex': '1', 'minWidth': '180px'}),
        ], className='kosma-panel',
           style={'display': 'flex', 'alignItems': 'flex-start', 'flexWrap': 'wrap',
                  'padding': '10px 14px', 'marginBottom': '8px'}),
        html.Div(id='int-spaghetti-status', style={'padding': '0 18px 8px'}),
        # Spaghetti contour plots
        html.Div(
            [_rgb_slice_panel(p['id'], prefix='int-spag-',
                              plot_id=f'plot-int-spag-{p["id"]}')
             for p in SLICE_PLANES],
            id='int-spag-panels-wrap',
            style=_SLICE_PANELS_ROW_STYLE,
        ),
        # Chi2 surface plots (below spaghetti)
        html.Details([
            html.Summary('χ² surface plots'),
            html.Div([
                html.P('The χ² = Σ((Z − obs)/σ)² surface for each slice plane. '
                       'Lower values (darker) indicate better fit. The star marks the minimum.',
                       style={**_PAGE_INTRO, 'marginTop': '6px', 'marginBottom': '10px',
                              'padding': '0 16px'}),
                html.Div(
                    [html.Div([
                        dcc.Graph(id=f'plot-int-spag-chi2-{p["id"]}', figure=placeholder_fig(),
                                  config=_SLICE_GRAPH_CFG, style=_SLICE_GRAPH_STYLE),
                    ], id=f'int-spag-chi2-panel-{p["id"]}', style=_SLICE_PANEL_ROW)
                     for p in SLICE_PLANES],
                    id='int-spag-chi2-panels-wrap',
                    style={**_SLICE_PANELS_ROW_STYLE, 'flexWrap': 'nowrap',
                           'overflowX': 'auto', 'padding': '0 8px 12px'},
                ),
            ], className='kosma-details-body'),
        ], className='kosma-details', open=False),
    ])


def _interp_control_row(prefix=''):
    """KoSens-style grid interpolation controls (``3d_grids.ipynb``)."""
    ny_id = f'{prefix}interp-ny'
    nx_id = f'{prefix}interp-nx'
    xlim_id = f'{prefix}interp-x-lim'
    ylim_id = f'{prefix}interp-y-lim'
    method_id = f'{prefix}interp-method'
    clip_id = f'{prefix}interp-clip'
    input_style = {**_INPUT_STYLE, 'width': '72px'}
    return html.Div([
        html.Div([
            html.Label('Interpolated grid size (ny \u00d7 nx)', style=_CTRL_LABEL),
            html.Div([
                dcc.Input(id=ny_id, type='number', value=DEFAULT_INTERP_NY,
                          min=2, max=500, step=1, className='kosma-input', style=input_style),
                html.Span(' \u00d7 ', className='kosma-muted', style={'margin': '0 6px'}),
                dcc.Input(id=nx_id, type='number', value=DEFAULT_INTERP_NX,
                          min=2, max=500, step=1, className='kosma-input', style=input_style),
            ]),
        ], style={'flex': '1.1', 'minWidth': '170px', 'marginRight': '12px'}),
        html.Div([
            html.Label('X-axis log\u2081\u2080 limit (upper)', style=_CTRL_LABEL),
            dcc.Input(id=xlim_id, type='number', value=None, placeholder='no limit',
                      className='kosma-input', style={**input_style, 'width': '100px'}),
            html.Span('  keep points with log\u2081\u2080(x) < limit',
                      className='kosma-muted',
                      style={'fontSize': '11px', 'marginLeft': '6px'}),
        ], style={'flex': '1.4', 'minWidth': '220px', 'marginRight': '12px'}),
        html.Div([
            html.Label('Y-axis log\u2081\u2080 limit (upper)', style=_CTRL_LABEL),
            dcc.Input(id=ylim_id, type='number', value=None, placeholder='no limit',
                      className='kosma-input', style={**input_style, 'width': '100px'}),
            html.Span('  keep points with log\u2081\u2080(y) < limit',
                      className='kosma-muted',
                      style={'fontSize': '11px', 'marginLeft': '6px'}),
        ], style={'flex': '1.4', 'minWidth': '220px', 'marginRight': '12px'}),
        html.Div([
            html.Label('Interpolation method', style=_CTRL_LABEL),
            dcc.Dropdown(id=method_id, options=INTERP_METHOD_OPTIONS,
                         value=DEFAULT_INTERP_METHOD, clearable=False,
                         className='kosma-dropdown', style={'fontSize': '13px'}),
        ], style={'flex': '1', 'minWidth': '130px', 'marginRight': '12px'}),
        html.Div([
            html.Label('Clip to bounds', style=_CTRL_LABEL),
            dcc.Checklist(id=clip_id, options=[{'label': ' clip overshoot to [0, max]',
                                                'value': 'clip'}],
                          value=[], style={'fontSize': '13px'}),
        ], style={'flex': '1', 'minWidth': '160px'}),
    ], className='kosma-panel', style=_PANEL_ROW)


def _interp_error_control_row():
    """Decimation / error-metric controls for the interpolation-error tab."""
    input_style = {**_INPUT_STYLE, 'width': '72px'}
    return html.Div([
        html.Div([
            html.Label('Error decimation factor', style=_CTRL_LABEL),
            dcc.Input(id='ie-decimation', type='number', value=DEFAULT_ERROR_DECIMATION,
                      min=2, max=8, step=1, className='kosma-input', style=input_style),
            html.Span('  checkerboard decimation (default: 2)',
                      className='kosma-muted',
                      style={'fontSize': '11px', 'marginLeft': '8px'}),
        ], style={'flex': '1.3', 'minWidth': '220px', 'marginRight': '12px'}),
        html.Div([
            html.Label('Error metric', style=_CTRL_LABEL),
            _choice(id='ie-error-metric', options=ERROR_METRIC_OPTIONS,
                           value=ERROR_METRIC_OPTIONS[0]['value'], **_SEG),
        ], style={'flex': '1.2', 'minWidth': '200px', 'marginRight': '12px'}),
        html.Div([
            html.Label('Relative threshold', style=_CTRL_LABEL),
            dcc.Input(id='ie-rel-threshold', type='number',
                      value=DEFAULT_ERROR_REL_THRESHOLD, min=0, max=1, step=0.01,
                      className='kosma-input', style={**input_style, 'width': '90px'}),
            html.Span('  mask relative error below this fraction of max',
                      className='kosma-muted',
                      style={'fontSize': '11px', 'marginLeft': '8px'}),
        ], style={'flex': '1.5', 'minWidth': '260px', 'marginRight': '12px'}),
        html.Div([
            html.Label('Flux / abundance scale', style=_CTRL_LABEL),
            _choice(id='ie-flux-scale', options=_SCALE_OPTIONS,
                           value='log', **_SEG),
        ], style={**_CTRL_BOX, 'marginRight': '12px'}),
        html.Div([
            html.Label('Contour lines', style=_CTRL_LABEL),
            dcc.Checklist(id='ie-plot-contours',
                          options=[{'label': ' white contours on original & interpolated',
                                    'value': 'contours'}],
                          value=['contours'], style={'fontSize': '13px'}),
        ], style={'flex': '1.4', 'minWidth': '220px'}),
    ], className='kosma-panel', style=_PANEL_ROW)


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


def _slice_panel(slot_id):
    """One 2-D contour panel with its own third-axis slider (axes set at load time)."""
    return html.Div([
        html.Div([
            html.Label(id=f'slice-fixed-label-{slot_id}',
                       style={**_CTRL_LABEL, 'fontSize': '12px'}),
            dcc.Slider(id=f'slice-slider-{slot_id}', min=0, max=1, step=1, value=0, marks={},
                       tooltip={'placement': 'top', 'always_visible': False}),
            html.Div(id=f'slice-label-{slot_id}',
                     style={'textAlign': 'center', 'fontSize': '11px',
                            'marginTop': '2px', 'fontWeight': '600'}),
        ], style={'padding': '0 4px 8px'}),
        dcc.Graph(id=f'plot-contour-{slot_id}', figure=placeholder_fig(),
                  config=_SLICE_GRAPH_CFG,
                  style=_SLICE_GRAPH_STYLE),
    ], id=f'slice-panel-{slot_id}', style=_SLICE_PANEL_ROW)


def _ice_slice_block(slot_id):
    """Ices sub-tab: one slice plane with its own third-axis slider."""
    return html.Div([
        html.Div([
            html.Label(id=f'ice-slice-fixed-label-{slot_id}',
                       style={**_CTRL_LABEL, 'fontSize': '12px'}),
            dcc.Slider(id=f'ice-slice-slider-{slot_id}', min=0, max=1, step=1, value=0,
                       marks={}, tooltip={'placement': 'top', 'always_visible': False}),
            html.Div(id=f'ice-slice-label-{slot_id}'),
        ], style={'padding': '0 4px 8px', 'maxWidth': '760px'}),
        dcc.Loading(type='circle', children=html.Div(id=f'grid-ice-row-{slot_id}')),
    ], id=f'ice-slice-block-{slot_id}', style={'display': 'none'})


def _int_slice_panel(slot_id):
    """One SIMLINE intensity contour panel with its own third-axis slider."""
    return html.Div([
        html.Div([
            html.Label(id=f'int-slice-fixed-label-{slot_id}',
                       style={**_CTRL_LABEL, 'fontSize': '12px'}),
            dcc.Slider(id=f'int-slice-slider-{slot_id}', min=0, max=1, step=1, value=0, marks={},
                       tooltip={'placement': 'top', 'always_visible': False}),
            html.Div(id=f'int-slice-label-{slot_id}',
                     style={'textAlign': 'center', 'fontSize': '11px',
                            'marginTop': '2px', 'fontWeight': '600'}),
        ], style={'padding': '0 4px 8px'}),
        dcc.Graph(id=f'plot-int-contour-{slot_id}', figure=placeholder_fig(),
                  config=_SLICE_GRAPH_CFG,
                  style=_SLICE_GRAPH_STYLE),
    ], id=f'int-slice-panel-{slot_id}', style=_SLICE_PANEL_ROW)


def _ie_plane_section(slot_id):
    """One slice plane on the interpolation-error tab (abundance + intensity rows)."""
    slider_block = html.Div([
        html.Label(id=f'ie-slice-fixed-label-{slot_id}',
                   style={**_CTRL_LABEL, 'fontSize': '12px'}),
        dcc.Slider(id=f'ie-slice-slider-{slot_id}', min=0, max=1, step=1, value=0, marks={},
                   tooltip={'placement': 'top', 'always_visible': False}),
        html.Div(id=f'ie-slice-label-{slot_id}',
                 style={'textAlign': 'center', 'fontSize': '11px',
                        'marginTop': '2px', 'fontWeight': '600'}),
    ], style={'padding': '0 4px 8px', 'maxWidth': f'{COMPACT_FIG_WIDTH}px'})
    return html.Div([
        html.H4(id=f'ie-plane-title-{slot_id}', style={'fontSize': '14px', 'margin': '8px 0 4px',
                                                        'color': 'var(--text)', 'fontWeight': '600'}),
        slider_block,
        html.Div(id=f'ie-abund-wrap-{slot_id}', children=[
            dcc.Graph(id=f'plot-ie-abund-{slot_id}', figure=placeholder_fig(),
                      config=_SLICE_GRAPH_CFG,
                      style={'width': '100%', 'height': 'auto', 'marginBottom': '8px'}),
        ]),
        html.Div(id=f'ie-int-wrap-{slot_id}', children=[
            dcc.Graph(id=f'plot-ie-int-{slot_id}', figure=placeholder_fig(),
                      config=_SLICE_GRAPH_CFG,
                      style={'width': '100%', 'height': 'auto'}),
        ]),
    ], style={'marginBottom': '20px', 'paddingBottom': '12px',
              'borderBottom': '1px solid var(--border)'})


# --- Grids -> 3D fronts -------------------------------------------------------

_G3D_AXES = ('density', 'fuv', 'crir')   # used when all three vary (and before a load)


def _g3d_axes():
    """Axes of the 3-D views: n_H, χ, ζ when all vary, else the grid's varying axes."""
    try:
        return gn.resolve_fit_axes(state._grid['axis_tokens']) if state._grid else _G3D_AXES
    except ValueError:
        return _G3D_AXES


def _grid_3d_layout():
    level_inputs = [
        html.Div([
            html.Label(f'{f["label"]}: {f["rule"]} =',
                       style={**_CTRL_LABEL, 'color': f['colour']}),
            dcc.Input(id=f'g3d-level-{f["key"]}', type='number', value=f['default_level'],
                      min=0, max=1, step=0.01, debounce=True, style={'width': '90px'}),
        ], style={**_CTRL_BOX, 'minWidth': '150px'})
        for f in tf.FRONTS
    ]
    return [
        html.P('Photochemical fronts and media over the model grid: H/H\u2082 where '
               'x(H\u2082) = 0.25, C\u207a/C where x(C\u207a) = x(C), and C/CO where CO '
               'holds half the carbon (x_C = C\u207a + C + CO). The media lie between the '
               'fronts: ionized (C\u207a), atomic (C) and molecular (CO). '
               '"Front depth" draws, for every model of a parameter plane, the A_V at which '
               'each front sits; a hole means the clump is too thin to reach it. '
               '"Media map" colours a parameter plane by each clump\u2019s dominant medium, '
               'and "Parameter regimes" does the same over the whole 3-D parameter cube '
               '(n_H \u00d7 \u03c7 \u00d7 \u03b6, or the three axes that vary in the grid; '
               'column densities; filled points = molecular hydrogen, hollow = atomic). '
               '"Interpolate grid" resamples linearly in log parameter space; model points '
               'always show the real simulations. Mass, metallicity and '
               'attenuation follow the sliders above.',
               style=_PAGE_INTRO),
        html.Div([
            html.Div([
                html.Label('View', style=_CTRL_LABEL),
                _choice(id='g3d-mode',
                               options=[{'label': ' front depth', 'value': 'depth'},
                                        {'label': ' media map', 'value': 'media'},
                                        {'label': ' parameter regimes', 'value': 'regime'}],
                               value='depth', **_RADIO),
            ], style={**_CTRL_BOX, 'minWidth': '160px'}),
            html.Div([
                html.Label('Render', style=_CTRL_LABEL),
                _choice(id='g3d-style',
                               options=[{'label': ' filled (contours / volumes)',
                                         'value': 'filled'},
                                        {'label': ' model points', 'value': 'points'}],
                               value='filled', **_RADIO),
                dcc.Checklist(id='g3d-interp',
                              options=[{'label': ' interpolate grid', 'value': 'on'}],
                              value=[], **_RADIO),
                html.Div([
                    html.Span('points per axis ', className='kosma-muted',
                              style={'fontSize': '12px'}),
                    dcc.Input(id='g3d-interp-n', type='number', value=30, min=10, max=80,
                              step=5, debounce=True, style={'width': '80px'}),
                ], style={'marginTop': '4px'}),
            ], style={**_CTRL_BOX, 'minWidth': '210px'}),
            html.Div([
                html.Label('Fronts', style=_CTRL_LABEL),
                dcc.Checklist(id='g3d-fronts',
                              options=[{'label': ' ' + f['label'], 'value': f['key']}
                                       for f in tf.FRONTS],
                              value=[f['key'] for f in tf.FRONTS], **_RADIO),
                dcc.Checklist(id='g3d-centre',
                              options=[{'label': ' show clump centre', 'value': 'on'}],
                              value=['on'], **_RADIO),
            ], style={**_CTRL_BOX, 'minWidth': '190px'}),
            *level_inputs,
        ], className='kosma-panel',
           style={'display': 'flex', 'alignItems': 'flex-start', 'flexWrap': 'wrap',
                  'padding': '10px 14px', 'marginBottom': '10px'}),
        html.Div(id='g3d-slice-wrap', className='kosma-panel',
                 style={'display': 'flex', 'alignItems': 'flex-start', 'flexWrap': 'wrap',
                        'padding': '10px 14px', 'marginBottom': '10px'}, children=[
            html.Div([
                html.Label('Slice parameter (held fixed)', style=_CTRL_LABEL),
                dcc.Dropdown(id='g3d-slice-key',
                             options=[{'label': _param_def(k)['name'], 'value': k}
                                      for k in _G3D_AXES],
                             value='crir', clearable=False, style={'fontSize': '13px'}),
            ], style={**_CTRL_BOX, 'minWidth': '200px', 'maxWidth': '260px'}),
            html.Div([
                html.Label(id='g3d-slice-label', style=_CTRL_LABEL),
                dcc.Slider(id='g3d-slice', min=0, max=1, step=1, value=0, marks={}),
            ], style={'flex': '3', 'minWidth': '320px'}),
        ]),
        dcc.Loading(id='loading-g3d', type='circle', children=[
            dcc.Graph(id='g3d-fig', config=_GRAPH_CFG, style={'height': '700px'}),
        ]),
    ]


def _g3d_axis(key):
    """Plot coordinates (log10) and label for one 3-D axis."""
    pdef = _param_def(key)
    toks = list(state._grid['axis_tokens'][key])
    phys = np.array([_physical_param_value(key, t) for t in toks], dtype=float)
    coords = _axis_plot_coords(phys, pdef)
    order = np.argsort(coords)
    return [toks[i] for i in order], coords[order], _axis_label_contour(pdef)


def _g3d_front_depths(slice_key, slice_idx, slider_values, fronts, levels, want_centre):
    """Mode A data: A_V of each front over the two free axes at a fixed slice."""
    xk, yk = [k for k in _g3d_axes() if k != slice_key]
    xt, x, xl = _g3d_axis(xk)
    yt, y, yl = _g3d_axis(yk)
    stoks = list(state._grid['axis_tokens'][slice_key])
    s_tok = stoks[min(max(int(slice_idx or 0), 0), len(stoks) - 1)]
    base = _token_list_from_sliders(slider_values)
    base[_PARAM_IDX[slice_key]] = s_tok
    depth = {k: np.full((len(y), len(x)), np.nan) for k in fronts}
    centre = np.full((len(y), len(x)), np.nan)

    def _cell_path(xtok, ytok):
        toks = list(base)
        toks[_PARAM_IDX[xk]] = xtok
        toks[_PARAM_IDX[yk]] = ytok
        return state._grid['files'].get(tuple(toks))

    preload_models(_cell_path(a, b) for a in xt for b in yt)
    for ix, xtok in enumerate(xt):
        for iy, ytok in enumerate(yt):
            path = _cell_path(xtok, ytok)
            if not path:
                continue
            model = get_model(path)
            av = np.asarray(model['av'], dtype=float)
            if av.size:
                centre[iy, ix] = np.nanmax(av)
            fr = tf.front_fractions(model['rel'], state._grid['species_idx'])
            for k in fronts:
                if k in fr:
                    depth[k][iy, ix] = tf.front_depth(av, fr[k], levels[k],
                                                   tf.FRONT_BY_KEY[k]['rising'])
    sdef = _param_def(slice_key)
    s_disp = _param_token_disp(sdef, s_tok)
    s_unit = f' {sdef["unit"]}' if sdef['unit'] else ''
    return (x, y, depth, centre if want_centre else None,
            (xl, yl, 'A<sub>V</sub> (mag)'), f'{sdef["name"]} = {s_disp}{s_unit}')


def _g3d_regime_cube(slider_values, fronts):
    """Mode B data: column-integrated front fractions over the full 3-D parameter cube."""
    keys3 = _g3d_axes()
    axes = [_g3d_axis(k) for k in keys3]
    base = _token_list_from_sliders(slider_values)
    shape = tuple(len(a[1]) for a in axes)
    cube = {k: np.full(shape, np.nan) for k in fronts}
    for ijk in np.ndindex(shape):
        toks = list(base)
        for key, (atoks, _, _), i in zip(keys3, axes, ijk):
            toks[_PARAM_IDX[key]] = atoks[i]
        path = state._grid['files'].get(tuple(toks))
        if not path:
            continue
        cols = {sp: get_grid_scalar(path, f'cdens:{sp}') for sp in tf.FRONT_SPECIES}
        fr = tf.column_fractions(cols)
        for k in fronts:
            if k in fr:
                cube[k][ijk] = fr[k]
    return [a[1] for a in axes], cube, tuple(a[2] for a in axes)


app.layout = html.Div(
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
        dcc.Tab(label='Load', value='load', className='grp-data',
                style=_TAB_STYLE, selected_style=_TAB_SEL,
                children=[
            html.Div(style={'paddingTop': '14px'}, children=[
                html.P('Load model grids and line-intensity directories to explore PDR models. '
                       'Click Browse to open a file window on this computer and pick any '
                       'model file in the folder you want (the folder is filled in for you), '
                       'or paste a path. Primary grids drive the parameter sliders; overlay '
                       'grids appear as dashed lines for comparison (e.g. attenuated vs. '
                       'unattenuated models).',
                       style=_PAGE_INTRO),

                html.Div(className='load-grid', children=[
                    # Primary
                    html.Div([
                        html.H3([
                            html.Span(className='accent-bar'),
                            'Primary grids',
                        ], className='load-section-title'),
                        html.P(
                            'Main HDF5 grid and line intensities that define the parameter space. '
                            'These populate the sliders and drive visualizations.',
                            className='load-section-desc',
                        ),
                        _load_card(
                            'HDF5 model grid',
                            'depth profiles, abundances, heating/cooling',
                            html.Div([
                                html.Div([
                                    dcc.Input(
                                        id='dir-input', type='text', value=args.dir,
                                        placeholder='Browse or paste /path/to/pdrgrid_hdf5',
                                        className='kosma-input',
                                    ),
                                    _browse_btn('btn-browse-dir'),
                                    dcc.Checklist(
                                        id='recursive-check',
                                        options=[{'label': ' recursive', 'value': 'rec'}],
                                        value=['rec'] if args.recursive else [],
                                        style={'fontSize': '13px', 'whiteSpace': 'nowrap',
                                               'alignSelf': 'center'},
                                    ),
                                    html.Button('Load grid', id='btn-load', n_clicks=0,
                                                className='btn btn-primary'),
                                    html.Button('Clear', id='btn-clear-grid', n_clicks=0,
                                                className='btn btn-danger-ghost'),
                                ], className='load-card-row'),
                                html.Div(id='load-status', className='load-status'),
                            ]),
                            accent='blue',
                        ),
                        _load_card(
                            'Chemistry grid',
                            'reaction rates (can load standalone or with HDF5)',
                            html.Div([
                                html.Div([
                                    dcc.Input(
                                        id='chem-dir-input', type='text', value='',
                                        placeholder='Browse or paste /path/to/chemistrygrid',
                                        className='kosma-input',
                                    ),
                                    _browse_btn('btn-browse-chem'),
                                    dcc.Checklist(
                                        id='chem-recursive-check',
                                        options=[{'label': ' recursive', 'value': 'rec'}],
                                        value=[],
                                        style={'fontSize': '13px', 'whiteSpace': 'nowrap',
                                               'alignSelf': 'center'},
                                    ),
                                    html.Button('Load chemistry', id='btn-load-chem', n_clicks=0,
                                                className='btn btn-success'),
                                    html.Button('Clear', id='btn-clear-chem', n_clicks=0,
                                                className='btn btn-danger-ghost'),
                                ], className='load-card-row'),
                                html.Div(id='chem-status', className='load-status'),
                            ]),
                            accent='green',
                        ),
                        dcc.Store(id='chem-state', data=0),
                        _load_card(
                            'Line-intensity directory',
                            'line intensities & spectra (can load standalone)',
                            html.Div([
                                html.Div([
                                    dcc.Input(
                                        id='simline-dir-input', type='text', value='',
                                        placeholder='Browse or paste /path/to/line/intensities',
                                        className='kosma-input',
                                    ),
                                    _browse_btn('btn-browse-simline'),
                                    dcc.Checklist(
                                        id='simline-recursive-check',
                                        options=[{'label': ' recursive', 'value': 'rec'}],
                                        value=[],
                                        style={'fontSize': '13px', 'whiteSpace': 'nowrap',
                                               'alignSelf': 'center'},
                                    ),
                                    html.Button('Load lines', id='btn-load-simline', n_clicks=0,
                                                className='btn btn-purple'),
                                    html.Button('Clear', id='btn-clear-simline', n_clicks=0,
                                                className='btn btn-danger-ghost'),
                                ], className='load-card-row'),
                                html.Div(id='simline-status', className='load-status'),
                            ]),
                            accent='purple',
                        ),
                        dcc.Store(id='simline-state', data=0),
                    ], className='kosma-panel load-section'),

                    # Overlay
                    html.Div([
                        html.H3([
                            html.Span(className='accent-bar overlay'),
                            'Overlay grids',
                            html.Span(' (comparison)', className='kosma-muted',
                                      style={'fontWeight': '400', 'fontSize': '13px',
                                             'marginLeft': '6px', 'letterSpacing': '0',
                                             'textTransform': 'none'}),
                        ], className='load-section-title'),
                        html.P(
                            'Secondary grids for comparison (e.g. attenuated CRIR models). '
                            'Overlays appear as dashed lines on profiles, reaction rates on the '
                            'Chemistry tab, and enable triple-panel intensity views.',
                            className='load-section-desc',
                        ),
                        _load_card(
                            'Overlay HDF5 grid',
                            'dashed lines on profiles',
                            html.Div([
                                html.Div([
                                    dcc.Input(
                                        id='overlay-dir-input', type='text', value='',
                                        placeholder='Browse or paste /path/to/attenuated_grid_hdf5',
                                        className='kosma-input',
                                    ),
                                    _browse_btn('btn-browse-overlay'),
                                    dcc.Checklist(
                                        id='overlay-recursive-check',
                                        options=[{'label': ' recursive', 'value': 'rec'}],
                                        value=[],
                                        style={'fontSize': '13px', 'whiteSpace': 'nowrap',
                                               'alignSelf': 'center'},
                                    ),
                                    html.Button('Load overlay', id='btn-load-overlay', n_clicks=0,
                                                className='btn btn-overlay'),
                                    html.Button('Clear', id='btn-clear-overlay', n_clicks=0,
                                                className='btn btn-danger-ghost'),
                                ], className='load-card-row'),
                                html.Div(id='overlay-status', className='load-status'),
                            ]),
                            accent='overlay',
                        ),
                        dcc.Store(id='overlay-state', data=0),
                        _load_card(
                            'Overlay chemistry grid',
                            'dashed reaction rates on Chemistry tab',
                            html.Div([
                                html.Div([
                                    dcc.Input(
                                        id='chem-overlay-dir-input', type='text', value='',
                                        placeholder='Browse or paste /path/to/attenuated_chemistrygrid',
                                        className='kosma-input',
                                    ),
                                    _browse_btn('btn-browse-chem-overlay'),
                                    dcc.Checklist(
                                        id='chem-overlay-recursive-check',
                                        options=[{'label': ' recursive', 'value': 'rec'}],
                                        value=[],
                                        style={'fontSize': '13px', 'whiteSpace': 'nowrap',
                                               'alignSelf': 'center'},
                                    ),
                                    html.Button('Load overlay chemistry',
                                                id='btn-load-chem-overlay', n_clicks=0,
                                                className='btn btn-overlay'),
                                    html.Button('Clear', id='btn-clear-chem-overlay',
                                                n_clicks=0, className='btn btn-danger-ghost'),
                                ], className='load-card-row'),
                                html.Div(id='chem-overlay-status', className='load-status'),
                            ]),
                            accent='overlay',
                        ),
                        dcc.Store(id='chem-overlay-state', data=0),
                        _load_card(
                            'Overlay line intensities',
                            'triple-panel shift on Intensities tab',
                            html.Div([
                                html.Div([
                                    dcc.Input(
                                        id='simline-overlay-dir-input', type='text', value='',
                                        placeholder='Browse or paste /path/to/attenuated/line/intensities',
                                        className='kosma-input',
                                    ),
                                    _browse_btn('btn-browse-simline-overlay'),
                                    dcc.Checklist(
                                        id='simline-overlay-recursive-check',
                                        options=[{'label': ' recursive', 'value': 'rec'}],
                                        value=[],
                                        style={'fontSize': '13px', 'whiteSpace': 'nowrap',
                                               'alignSelf': 'center'},
                                    ),
                                    html.Button('Load overlay lines',
                                                id='btn-load-simline-overlay', n_clicks=0,
                                                className='btn btn-overlay'),
                                    html.Button('Clear', id='btn-clear-simline-overlay',
                                                n_clicks=0, className='btn btn-danger-ghost'),
                                ], className='load-card-row'),
                                html.Div(id='simline-overlay-status', className='load-status'),
                            ]),
                            accent='overlay',
                        ),
                        dcc.Store(id='simline-overlay-state', data=0),
                    ], className='kosma-panel load-section'),
                ]),

                dcc.Store(id='cr-atten-profiles', data=[]),
            ]),
        ]),

        # --- Page 2: model setup (JSON configs) -----------------------------
        dcc.Tab(label='Model setup', value='modelsetup', style=_TAB_STYLE,
                selected_style=_TAB_SEL, children=[
            html.Div(style={'paddingTop': '10px'}, children=[
                html.P('Simulation parameters from PDR config JSON files under '
                       '``Models/Model…/config_files/``. Shared settings are grouped '
                       'once; grid parameters that differ between models are listed '
                       'explicitly. Updates when you load a grid or move the sliders.',
                       style=_PAGE_INTRO),
                html.Div(id='model-setup-panel'),
            ]),
        ]),

        # --- Page 3: abundance profiles -------------------------------------
        dcc.Tab(label='Profiles', value='profiles', className='grp-profiles',
                style=_TAB_STYLE,
                selected_style=_TAB_SEL, children=[
            html.Div(style={'paddingTop': '10px'}, children=[
                html.P('Gas and dust temperatures plus H/H\u2082, C\u207A/C/CO and custom '
                       'species abundance profiles vs depth.',
                       style=_PAGE_INTRO),
                dcc.Loading(id='loading-profiles', type='circle', children=[
                    html.Div([
                        html.Div([
                            dcc.Graph(id='plot-tgas', figure=placeholder_fig(), config=_GRAPH_CFG,
                                      style={'flex': '1', 'minWidth': '0'}),
                            dcc.Graph(id='plot-h-h2', figure=placeholder_fig(), config=_GRAPH_CFG,
                                      style={'flex': '1', 'minWidth': '0'}),
                        ], style={'display': 'flex', 'gap': '12px', 'marginBottom': '12px'}),
                        html.Div([
                            dcc.Graph(id='plot-cco', figure=placeholder_fig(), config=_GRAPH_CFG,
                                      style={'flex': '1', 'minWidth': '0'}),
                            html.Div([
                                html.Div([
                                    html.Label('Species:', style={'fontWeight': '600', 'fontSize': '12px',
                                                                  'whiteSpace': 'nowrap',
                                                                  'marginRight': '8px'}),
                                    dcc.Dropdown(id='species-selector', options=[], value=[], multi=True,
                                                 placeholder='Select species to plot\u2026',
                                                 style={'fontSize': '12px', 'flex': '1'}),
                                ], style={'display': 'flex', 'alignItems': 'center',
                                          'padding': '4px 0', 'marginBottom': '4px'}),
                                dcc.Graph(id='plot-custom', figure=placeholder_fig(), config=_GRAPH_CFG,
                                          style={'flex': '1'}),
                            ], style={'flex': '1', 'minWidth': '0', 'display': 'flex',
                                      'flexDirection': 'column'}),
                        ], style={'display': 'flex', 'gap': '12px'}),
                    ]),
                ]),
            ]),
        ]),

        # --- Page 3: heating & cooling --------------------------------------
        dcc.Tab(label='Thermal', value='thermal', style=_TAB_STYLE,
                selected_style=_TAB_SEL, children=[
            html.Div(style={'paddingTop': '10px'}, children=[
                html.P('Thermal balance and per-component heating and cooling rates vs depth.',
                       style=_PAGE_INTRO),
                dcc.Tabs(id='thermal-subtabs', value='thermal-depth',
                         style={'marginTop': '4px'},
                         content_style={'paddingTop': '16px'}, children=[
                    dcc.Tab(label='Depth profiles', value='thermal-depth',
                            style=_NESTED_TAB_STYLE, selected_style=_NESTED_TAB_SEL,
                            children=[
                        dcc.Loading(id='loading-thermal', type='circle', children=[
                            html.Div([
                                dcc.Graph(id='plot-thermal', figure=placeholder_fig(), config=_GRAPH_CFG,
                                          style={'flex': '1', 'minWidth': '0'}),
                                dcc.Graph(id='plot-heat-breakdown', figure=placeholder_fig(), config=_GRAPH_CFG,
                                          style={'flex': '1', 'minWidth': '0'}),
                            ], style={'display': 'flex', 'gap': '12px', 'marginBottom': '12px'}),
                            html.Div([
                                dcc.Graph(id='plot-cool-breakdown', figure=placeholder_fig(), config=_GRAPH_CFG,
                                          style={'flex': '1', 'minWidth': '0'}),
                                html.Div(style={'flex': '1', 'minWidth': '0'}),
                            ], style={'display': 'flex', 'gap': '12px'}),
                        ]),
                    ]),
                    dcc.Tab(label='Grid-integrated rates', value='thermal-crir',
                            style=_NESTED_TAB_STYLE, selected_style=_NESTED_TAB_SEL,
                            children=[
                        html.P('Grid-integrated diagnostics: each heating / cooling '
                               'mechanism is volume-integrated (\u222B 4\u03C0r\u00B2 rate n dr) per '
                               'model and plotted against the chosen x-axis parameter (\u03B6 '
                               'by default), one panel per selected value of the panel '
                               'parameter (n_H by default). Only parameters that vary in the '
                               'loaded grid are offered; all others are held at the current '
                               'slider values.',
                               style=_PAGE_INTRO),
                        html.Div([
                            html.Div([
                                html.Label('x axis', style=_CTRL_LABEL),
                                dcc.Dropdown(id='therm-crir-x', options=[], value='crir',
                                             clearable=False, style={'fontSize': '13px'}),
                            ], style={'minWidth': '170px', 'marginRight': '12px'}),
                            html.Div([
                                html.Label('Panels (y in the regime map)', style=_CTRL_LABEL),
                                dcc.Dropdown(id='therm-crir-y', options=[], value='density',
                                             clearable=False, style={'fontSize': '13px'}),
                            ], style={'minWidth': '170px', 'marginRight': '12px'}),
                            html.Div([
                                html.Label('Panel values  log\u2081\u2080', style=_CTRL_LABEL),
                                dcc.Dropdown(id='therm-crir-densities', options=[], value=[],
                                             multi=True,
                                             placeholder='Load a grid\u2026 then pick values',
                                             style={'fontSize': '13px'}),
                            ], style={'flex': '2', 'minWidth': '240px', 'marginRight': '12px'}),
                            html.Div([
                                html.Label('Stack threshold', style=_CTRL_LABEL),
                                dcc.Slider(id='therm-crir-threshold', min=0.0, max=0.3,
                                           step=0.01, value=0.01,
                                           marks={0: '0', 0.1: '0.1', 0.2: '0.2', 0.3: '0.3'},
                                           tooltip={'placement': 'bottom'}),
                            ], style={'flex': '1', 'minWidth': '180px', 'marginRight': '12px'}),
                        ], className='kosma-panel',
                           style={'display': 'flex', 'alignItems': 'flex-start',
                                  'flexWrap': 'wrap', 'padding': '10px 14px',
                                  'marginBottom': '12px'}),
                        _advanced_details('Channel filtering', html.Div([
                            html.Div([
                                html.Label('Min rate floor [erg s\u207B\u00B9]', style=_CTRL_LABEL),
                                dcc.Input(id='therm-minrate', type='number', value=0,
                                          debounce=True, style={'width': '140px'}),
                            ], style={**_CTRL_BOX, 'minWidth': '160px'}),
                            html.Div([
                                html.Label('Top N channels (0 = all)', style=_CTRL_LABEL),
                                dcc.Input(id='therm-topn', type='number', value=0,
                                          min=0, max=NUM_INPUT_MAX, step=1, debounce=True,
                                          style={'width': '90px'}),
                            ], style={**_CTRL_BOX, 'minWidth': '140px'}),
                            html.Div([
                                html.Label('Min points / channel', style=_CTRL_LABEL),
                                dcc.Input(id='therm-minpoints', type='number', value=2,
                                          min=1, max=NUM_INPUT_MAX, step=1, debounce=True,
                                          style={'width': '90px'}),
                            ], style={**_CTRL_BOX, 'minWidth': '120px'}),
                            html.Div([
                                html.Label('Totals', style=_CTRL_LABEL),
                                dcc.Checklist(id='therm-show-totals',
                                              options=[{'label': ' show totals', 'value': 'on'}],
                                              value=['on'], **_RADIO),
                            ], style={**_CTRL_BOX, 'minWidth': '120px'}),
                        ], className='kosma-panel',
                           style={'display': 'flex', 'alignItems': 'flex-start',
                                  'flexWrap': 'wrap', 'padding': '10px 14px',
                                  'marginBottom': '12px'})),
                        dcc.Loading(id='loading-thermal-crir', type='circle', children=[
                            dcc.Graph(id='plot-heat-contrib-crir', figure=placeholder_fig(),
                                      config=_GRAPH_CFG, style={'marginBottom': '12px'}),
                            dcc.Graph(id='plot-abs-heatcool-crir', figure=placeholder_fig(),
                                      config=_GRAPH_CFG, style={'marginBottom': '12px'}),
                            html.P('Share bars: each '
                                   'channel\'s % of the total heating / cooling, same channels '
                                   'as above. With an HDF5 overlay loaded, the attenuated grid '
                                   'stands hatched next to the main grid at every x value.',
                                   style=_PAGE_INTRO),
                            dcc.Graph(id='plot-heatcool-share', figure=placeholder_fig(),
                                      config=_GRAPH_CFG),
                        ]),
                        html.H4('Rate-regime map',
                                style={'fontSize': '14px', 'margin': '18px 0 6px'}),
                        html.P('One cell per model: which of two channels dominates the '
                               'grid-integrated rate. With the attenuated grid loaded as HDF5 '
                               'overlay, cells whose dominant channel flips are orange '
                               '(channel 2 \u2192 channel 1 when \u03B6 is attenuated) or '
                               'magenta (the reverse). Limits are log\u2081\u2080 “min, max”, '
                               'widened to whole cells. Axes follow the x-axis and panel '
                               'choices above; other parameters stay at the sliders.',
                               style=_PAGE_INTRO),
                        html.Div([
                            html.Div([
                                html.Label('Rates', style=_CTRL_LABEL),
                                _choice(id='therm-regime-kind', value='heat', options=[
                                    {'label': ' heating', 'value': 'heat'},
                                    {'label': ' cooling', 'value': 'cool'}], **_RADIO),
                            ], style={**_CTRL_BOX, 'minWidth': '100px'}),
                            html.Div([
                                html.Label('Channel 1', style=_CTRL_LABEL),
                                dcc.Dropdown(id='therm-regime-ch1', options=[], value=None,
                                             clearable=False, style={'fontSize': '13px'}),
                            ], style={**_CTRL_BOX, 'minWidth': '190px'}),
                            html.Div([
                                html.Label('Channel 2', style=_CTRL_LABEL),
                                dcc.Dropdown(id='therm-regime-ch2', options=[], value=None,
                                             clearable=False, style={'fontSize': '13px'}),
                            ], style={**_CTRL_BOX, 'minWidth': '190px'}),
                            html.Div([
                                html.Label('x limits', style=_CTRL_LABEL),
                                dcc.Input(id='therm-regime-xlim', type='text', value='',
                                          placeholder='-17, -13', debounce=True,
                                          style={'width': '110px'}),
                            ], style={**_CTRL_BOX, 'minWidth': '120px'}),
                            html.Div([
                                html.Label('y limits', style=_CTRL_LABEL),
                                dcc.Input(id='therm-regime-ylim', type='text', value='',
                                          placeholder='0, 4', debounce=True,
                                          style={'width': '110px'}),
                            ], style={**_CTRL_BOX, 'minWidth': '120px', 'marginRight': '0'}),
                        ], className='kosma-panel',
                           style={'display': 'flex', 'alignItems': 'flex-start',
                                  'flexWrap': 'wrap', 'padding': '10px 14px',
                                  'marginBottom': '12px'}),
                        dcc.Loading(type='circle', children=[
                            dcc.Graph(id='plot-rate-regime', figure=placeholder_fig(),
                                      config=_GRAPH_CFG),
                        ]),
                    ]),
                ]),
            ]),
        ]),

        # --- Page 5: chemistry ----------------------------------------------
        dcc.Tab(label='Chemistry', value='chemistry', style=_TAB_STYLE, selected_style=_TAB_SEL,
                children=[
            html.Div(style={'paddingTop': '10px'}, children=[
                html.P('Top formation and destruction reactions for a selected species '
                       '(load a chemistry grid on the Load tab — standalone or with an HDF5 '
                       'structure grid; an optional overlay chemistry grid adds dashed '
                       'comparison curves). In chemistry-only mode the sliders index the '
                       'chemistry filenames; load an HDF5 grid for depth profiles and '
                       'abundance colormaps. Choose how reactions '
                       'are ranked: fractional contribution to the total rate, or '
                       'rate per X particle. '
                       'Below, separate formation and destruction networks show all '
                       'partners in those same top-N reactions (reactants left, products right). '
                       'Switch the network to Dominant to keep only the top reactions (by rate '
                       'contribution) of every species on the path, and tick cosmic-ray paths '
                       'only to see the routes started or ended by cosmic rays (CRP / CRPHOT / '
                       'CR-DES) or by the cosmic-ray ions H⁺, H₂⁺, H₃⁺, He⁺. '
                       'Dotted arrows are steps driven by those ions; in Dominant mode arrow '
                       'width follows each reaction\'s % contribution.',
                       style=_PAGE_INTRO),
                html.Div([
                    html.Div([
                        html.Label('Reaction species', style=_CTRL_LABEL),
                        dcc.Dropdown(id='react-species', options=[], value=None,
                                     placeholder='Load a chemistry grid\u2026',
                                     style={'fontSize': '13px'}),
                    ], style={'flex': '2', 'minWidth': '200px', 'marginRight': '12px'}),
                    html.Div([
                        html.Label('Top reactions / depth point', style=_CTRL_LABEL),
                        dcc.Input(id='react-n', type='number', value=CHEM_DEFAULT_NREAC,
                                  min=1, max=50, step=1,
                                  style={'width': '90px', 'padding': '7px 9px', 'fontSize': '13px',
                                         'border': '1px solid var(--border)', 'borderRadius': '6px'}),
                    ], style={'flex': '1', 'minWidth': '150px', 'marginRight': '12px'}),
                    html.Div([
                        html.Label('Ranking metric', style=_CTRL_LABEL),
                        _choice(id='react-ranking', options=REACT_RANKING_OPTIONS,
                                       value=DEFAULT_REACT_RANKING, **_RADIO),
                    ], style={**_CTRL_BOX, 'marginRight': '0'}),
                ], className='kosma-panel',
                style={'display': 'flex', 'alignItems': 'flex-start',
                       'padding': '10px 14px'}),
                dcc.Loading(id='loading-chemistry', type='circle', children=[
                    html.Div([
                        html.Div([
                            dcc.Graph(id='plot-react-formation', figure=placeholder_fig(), config=_GRAPH_CFG,
                                      style={'width': '100%'}),
                            html.Div(id='react-contrib-formation'),
                        ], style={'flex': '1', 'minWidth': '0'}),
                        html.Div([
                            dcc.Graph(id='plot-react-destruction', figure=placeholder_fig(), config=_GRAPH_CFG,
                                      style={'width': '100%'}),
                            html.Div(id='react-contrib-destruction'),
                        ], style={'flex': '1', 'minWidth': '0'}),
                    ], style={'display': 'flex', 'gap': '12px', 'marginTop': '12px',
                              'alignItems': 'flex-start'}),
                ]),
                html.H4('Reaction shares across the grid',
                        style={'fontSize': '14px', 'margin': '22px 0 6px', 'fontWeight': '600'}),
                html.P('Share of the total integrated formation (up) and destruction (down) '
                       'rate of the species above, per reaction, for every model along the '
                       'x-axis parameter, one panel per panel value; other parameters stay at '
                       'the slider values. A reaction is drawn when it is in the top N '
                       '(Top reactions above) of at least one shown model; grey = all others. '
                       'Group by partner sums the reactions with the same other reactant '
                       '(e⁻, hν, CR, CO, …) for destruction, or the same reactants for '
                       'formation; Process type groups into photo, cosmic rays, grain / '
                       'desorption, e⁻ recombination, ion–neutral and neutral–neutral.',
                       style=_PAGE_INTRO),
                html.Div([
                    html.Div([
                        html.Label('x axis', style=_CTRL_LABEL),
                        dcc.Dropdown(id='react-grid-x', options=[], value='crir',
                                     clearable=False, style={'fontSize': '13px'}),
                    ], style={'minWidth': '170px', 'marginRight': '12px'}),
                    html.Div([
                        html.Label('Panels', style=_CTRL_LABEL),
                        dcc.Dropdown(id='react-grid-y', options=[], value='density',
                                     clearable=False, style={'fontSize': '13px'}),
                    ], style={'minWidth': '170px', 'marginRight': '12px'}),
                    html.Div([
                        html.Label('Panel values  log₁₀', style=_CTRL_LABEL),
                        dcc.Dropdown(id='react-grid-panels', options=[], value=[], multi=True,
                                     placeholder='Load a chemistry grid…',
                                     style={'fontSize': '13px'}),
                    ], style={'flex': '2', 'minWidth': '240px', 'marginRight': '12px'}),
                    html.Div([
                        html.Label('Group by', style=_CTRL_LABEL),
                        _choice(id='react-grid-group', value='reaction', options=[
                            {'label': 'Reaction', 'value': 'reaction'},
                            {'label': 'Partner', 'value': 'partner'},
                            {'label': 'Process type', 'value': 'process'}]),
                    ], style={'marginRight': '12px'}),
                    html.Div([
                        html.Label('Style', style=_CTRL_LABEL),
                        _choice(id='react-grid-style', value='area', options=[
                            {'label': 'Stacked areas', 'value': 'area'},
                            {'label': 'Lines', 'value': 'lines'}]),
                    ]),
                ], className='kosma-panel',
                   style={'display': 'flex', 'alignItems': 'flex-start', 'flexWrap': 'wrap',
                          'padding': '10px 14px', 'marginBottom': '10px'}),
                dcc.Loading(type='circle', children=dcc.Graph(
                    id='plot-react-grid-share', figure=placeholder_fig(), config=_GRAPH_CFG,
                    style={'width': '100%'})),
                html.H4('Model family profiles',
                        style={'fontSize': '14px', 'margin': '22px 0 6px', 'fontWeight': '600'}),
                html.P('Depth profiles of every model along one parameter (one colour per '
                       'model; other parameters at the slider values): a context profile, '
                       'the local share |R_j|/Σ|R| of the top N reactions of the species '
                       'above in each depth cell (line style = reaction), and its abundance.',
                       style=_PAGE_INTRO),
                html.Div([
                    html.Div([
                        html.Label('Models along', style=_CTRL_LABEL),
                        dcc.Dropdown(id='react-fam-vary', options=[], value='fuv',
                                     clearable=False, style={'fontSize': '13px'}),
                    ], style={'minWidth': '170px', 'marginRight': '12px'}),
                    html.Div([
                        html.Label('Reactions', style=_CTRL_LABEL),
                        _choice(id='react-fam-mode', value='destruction', options=[
                            {'label': 'Destruction', 'value': 'destruction'},
                            {'label': 'Formation', 'value': 'formation'}]),
                    ], style={'marginRight': '12px'}),
                    html.Div([
                        html.Label('Context panel', style=_CTRL_LABEL),
                        dcc.Dropdown(id='react-fam-context', options=[], value='fH2',
                                     clearable=False, style={'fontSize': '13px'}),
                    ], style={'minWidth': '200px'}),
                ], className='kosma-panel',
                   style={'display': 'flex', 'alignItems': 'flex-start', 'flexWrap': 'wrap',
                          'padding': '10px 14px', 'marginBottom': '10px'}),
                dcc.Loading(type='circle', children=dcc.Graph(
                    id='plot-react-family', figure=placeholder_fig(), config=_GRAPH_CFG,
                    style={'width': '100%'})),
                html.H4('Reaction pathway network',
                        style={'fontSize': '14px', 'margin': '22px 0 6px', 'fontWeight': '600'}),
                html.Div(id='react-network-status', style={**_PAGE_INTRO, 'marginBottom': '8px'}),
                dcc.Store(id='react-net-highlight', data=None),
                dcc.Store(id='react-net-hidden', data=[]),
                html.Div([_net_slider_block(d) for d in range(N_PARAMS)],
                         className='kosma-panel',
                         style={'display': 'flex', 'flexWrap': 'wrap',
                                'alignItems': 'flex-start', 'padding': '12px 16px',
                                'marginBottom': '8px'}),
                html.Div([
                    html.Div([
                        html.Label('Upstream depth', style=_CTRL_LABEL),
                        dcc.Input(id='react-chain-upstream', type='number',
                                  min=0, max=6, step=1,
                                  value=chem_network.DEFAULT_CHAIN_UPSTREAM,
                                  style={'width': '90px', 'padding': '7px 9px', 'fontSize': '13px',
                                         'border': '1px solid var(--border)', 'borderRadius': '6px'}),
                    ], style={'marginRight': '12px'}),
                    html.Div([
                        html.Label('Downstream depth', style=_CTRL_LABEL),
                        dcc.Input(id='react-chain-downstream', type='number',
                                  min=0, max=6, step=1,
                                  value=chem_network.DEFAULT_CHAIN_DOWNSTREAM,
                                  style={'width': '90px', 'padding': '7px 9px', 'fontSize': '13px',
                                         'border': '1px solid var(--border)', 'borderRadius': '6px'}),
                    ], style={'marginRight': '12px'}),
                    html.Div([
                        html.Label('Max nodes', style=_CTRL_LABEL,
                                   title='Node cap of the network (empty = automatic, grows with depth)'),
                        dcc.Input(id='react-chain-maxnodes', type='number',
                                  min=5, max=300, step=1, value=None, placeholder='auto',
                                  debounce=True,
                                  style={'width': '90px', 'padding': '7px 9px', 'fontSize': '13px',
                                         'border': '1px solid var(--border)', 'borderRadius': '6px'}),
                    ], style={'marginRight': '12px'}),
                    html.Div([
                        html.Label('Branches / species', style=_CTRL_LABEL,
                                   title='Formation / destruction channels followed per '
                                         'neighbouring species'),
                        dcc.Input(id='react-chain-branches', type='number',
                                  min=1, max=50, step=1,
                                  value=chem_network.CHAIN_BRANCH_LIMIT, debounce=True,
                                  style={'width': '90px', 'padding': '7px 9px', 'fontSize': '13px',
                                         'border': '1px solid var(--border)', 'borderRadius': '6px'}),
                    ], style={'marginRight': '12px'}),
                    html.Div([
                        html.Label('Species text', style=_CTRL_LABEL,
                                   title='Font size of species names in the boxes (pt)'),
                        dcc.Input(id='react-species-label-size', type='number',
                                  min=8, max=40, step=1,
                                  value=chem_network.DEFAULT_SPECIES_LABEL_SIZE,
                                  style={'width': '90px', 'padding': '7px 9px', 'fontSize': '13px',
                                         'border': '1px solid var(--border)', 'borderRadius': '6px'}),
                    ], style={'marginRight': '12px'}),
                    html.Div([
                        html.Label('Partner text', style=_CTRL_LABEL,
                                   title='Font size of reaction partners on the arrows (pt)'),
                        dcc.Input(id='react-partner-label-size', type='number',
                                  min=8, max=40, step=1,
                                  value=chem_network.DEFAULT_PARTNER_LABEL_SIZE,
                                  style={'width': '90px', 'padding': '7px 9px', 'fontSize': '13px',
                                         'border': '1px solid var(--border)', 'borderRadius': '6px'}),
                    ], style={'marginRight': '22px'}),
                    html.Div([
                        html.Label('Network', style=_CTRL_LABEL,
                                   title='Dominant: every species keeps only its top '
                                         'reactions by rate contribution'),
                        _choice(id='react-net-mode',
                                       options=[{'label': ' Full', 'value': 'full'},
                                                {'label': ' Dominant', 'value': 'dominant'}],
                                       value='full', style={'minWidth': '120px'}, **_RADIO),
                    ], style={'marginRight': '12px'}),
                    html.Div([
                        html.Label('Reactions / species', style=_CTRL_LABEL,
                                   title='Top formation / destruction reactions kept per '
                                         'species in Dominant mode'),
                        dcc.Input(id='react-dom-k', type='number',
                                  min=1, max=10, step=1, value=3,
                                  style={'width': '90px', 'padding': '7px 9px', 'fontSize': '13px',
                                         'border': '1px solid var(--border)', 'borderRadius': '6px'}),
                    ], style={'marginRight': '12px'}),
                    html.Div([
                        html.Label(' ', style=_CTRL_LABEL),
                        dcc.Checklist(
                            id='react-net-cr',
                            options=[{'label': ' cosmic-ray paths only', 'value': 'cr'}],
                            value=[],
                            style={'fontSize': '13px', 'whiteSpace': 'nowrap'}),
                    ], title='Keep only routes that contain a '
                             'cosmic-ray reaction (CRP / CRPHOT / CR-DES) or a '
                             'cosmic-ray ion reactant (H+, H2+, H3+, He+)',
                       style={'marginRight': '22px', 'alignSelf': 'flex-end'}),
                    html.Div([
                        html.Label('Include', style=_CTRL_LABEL),
                        dcc.Checklist(
                            id='react-chain-isotopes',
                            options=[{'label': ' isotopes', 'value': 'iso'}],
                            value=[],
                            style={'fontSize': '13px', 'whiteSpace': 'nowrap'}),
                    ], style={'marginRight': '16px', 'alignSelf': 'flex-end'}),
                    html.Div([
                        html.Label('\u00a0', style=_CTRL_LABEL),
                        dcc.Checklist(
                            id='react-chain-ice',
                            options=[{'label': ' ice / grain', 'value': 'ice'}],
                            value=[],
                            style={'fontSize': '13px', 'whiteSpace': 'nowrap'}),
                    ], style={'marginRight': '12px', 'alignSelf': 'flex-end'}),
                    html.Div([
                        html.Label('\u00a0', style=_CTRL_LABEL),
                        html.Button('Hide selected', id='btn-react-net-hide', n_clicks=0,
                                    title='Click a species box, then hide it from the figure',
                                    className='btn btn-ghost btn-sm',
                                    style={'marginRight': '8px'}),
                        html.Button('Show all', id='btn-react-net-show-all', n_clicks=0,
                                    title='Restore every hidden species',
                                    className='btn btn-ghost btn-sm',
                                    style={'marginRight': '8px'}),
                        html.Button('Clear highlight', id='btn-react-net-clear', n_clicks=0,
                                    className='btn btn-danger-ghost btn-sm'),
                    ], style={'alignSelf': 'flex-end'}),
                ], style={'display': 'flex', 'alignItems': 'flex-end',
                          'flexWrap': 'wrap', 'marginBottom': '8px'}),
                html.Div(id='react-net-hidden-bar', style={'marginBottom': '10px'}),
                dcc.Graph(
                    id='plot-react-network',
                    figure=placeholder_fig(),
                    config={**_GRAPH_CFG, 'responsive': True},
                    style={'width': '100%', 'maxWidth': '100%',
                           'height': '1020px', 'maxHeight': '1020px',
                           'minHeight': '720px', 'marginBottom': '16px',
                           'overflow': 'hidden'},
                ),
            ]),
        ]),

        # --- Page 4: 2-D grid slices --------------------------------------
        dcc.Tab(label='Grids', value='grids', className='grp-grids',
                style=_TAB_STYLE, selected_style=_TAB_SEL,
                children=[
            html.Div(style={'paddingTop': '10px'}, children=[
                html.P('Contour maps over the full model grid. Use the abundance box, the '
                       'column-density box, or both — the first selection fills the three '
                       'main panels, and every extra quantity gets its own row of slice maps. '
                       'Add all species / Add all column densities fill each box. Without an '
                       'overlay grid the three slice planes appear side by side as square '
                       'panels. Grids are resampled in log parameter space '
                       'before plotting. With an overlay loaded, each plane expands to three '
                       'sub-plots (reference, overlay, x-shift) stacked vertically.',
                       style=_PAGE_INTRO),
                html.Div([
                    html.Div([
                        html.Div([
                            html.Label('Abundance / diagnostics', style=_CTRL_LABEL),
                            dcc.Dropdown(id='contour-quantity', options=[], value=[],
                                         multi=True,
                                         placeholder='Load a grid\u2026 then pick X(species) or a diagnostic',
                                         style={'fontSize': '13px'}),
                        ], style={'flex': '2', 'minWidth': '260px', 'marginRight': '12px'}),
                        html.Button('Add all species', id='btn-contour-all-species', n_clicks=0,
                                    className='btn btn-primary btn-sm', style=_ALL_BTN_STYLE),
                        html.Div([
                            html.Label('Contour Z scale', style=_CTRL_LABEL),
                            _choice(id='contour-zscale', options=_SCALE_OPTIONS,
                                           value='log', **_SEG),
                        ], style={**_CTRL_BOX, 'marginLeft': '18px', 'marginRight': '0'}),
                    ], style={'display': 'flex', 'alignItems': 'flex-start',
                              'flexWrap': 'wrap', 'width': '100%',
                              'marginBottom': '10px'}),
                    html.Div([
                        html.Div([
                            html.Label('Column density N (cm\u207B\u00B2)', style=_CTRL_LABEL),
                            dcc.Dropdown(id='contour-cdens', options=[], value=[],
                                         multi=True,
                                         placeholder='Optional \u2014 pick N(species) to show alongside or instead of abundances',
                                         style={'fontSize': '13px'}),
                        ], style={'flex': '2', 'minWidth': '260px', 'marginRight': '12px'}),
                        html.Button('Add all column densities', id='btn-contour-all-cdens', n_clicks=0,
                                    title='HDF5 Integrated quantities/Column densities (cd_*)',
                                    className='btn btn-primary btn-sm', style=_ALL_BTN_STYLE),
                    ], style={'display': 'flex', 'alignItems': 'flex-start',
                              'flexWrap': 'wrap', 'width': '100%'}),
                ], className='kosma-panel',
                style={'padding': '10px 14px', 'marginBottom': '10px'}),
                _advanced_details('Interpolation & resampling', _interp_control_row(prefix='')),
                _advanced_details('Attenuation x-shift matching', _shift_control_row(prefix='')),
                dcc.Tabs(id='grid-subtabs', value='grid-maps',
                         style={'marginTop': '4px'},
                         content_style={'paddingTop': '16px'}, children=[
                    dcc.Tab(label='Maps', value='grid-maps',
                            style=_NESTED_TAB_STYLE, selected_style=_NESTED_TAB_SEL,
                            children=[
                        html.Div([
                            html.Div([
                                html.Label('Export displayed slices as FITS',
                                           style=_CTRL_LABEL),
                                _path_browse_row(
                                    'grid-fits-dir', 'btn-browse-grid-fits',
                                    placeholder='./grid_slices_fits (default)',
                                    browse_title='Open a folder window and pick where '
                                                 'the FITS slices are written',
                                ),
                            ], style={'flex': '2', 'minWidth': '260px',
                                      'marginRight': '12px'}),
                            html.Button('Export FITS', id='btn-grid-export-fits',
                                        n_clicks=0, className='btn btn-primary btn-sm',
                                        title='One FITS file per panel shown below: '
                                              'physical values, current slices and '
                                              'interpolation'),
                            dcc.Loading(type='circle', parent_style={'flexBasis': '100%'},
                                        children=html.Div(
                                            id='grid-fits-status', className='kosma-muted',
                                            style={'marginTop': '6px'})),
                            html.Div(_advanced_details(
                                'FITS header cards (KoSens layout)',
                                html.P('Type a value to override it in every exported file. '
                                       'Empty Value = the Default: from the grid config, '
                                       'computed per slice, or written empty. Delete a row '
                                       'to drop the card.', style=_PAGE_INTRO),
                                _grid_fits_header_table(),
                                html.Button('Add card', id='btn-grid-fits-add-card',
                                            n_clicks=0, className='btn btn-ghost btn-sm',
                                            style={'marginTop': '6px'}),
                            ), style={'flexBasis': '100%', 'marginTop': '8px'}),
                        ], className='kosma-panel',
                           style={'display': 'flex', 'alignItems': 'flex-end',
                                  'flexWrap': 'wrap', 'padding': '10px 14px',
                                  'marginBottom': '10px'}),
                        html.Div([_slice_panel(p['id']) for p in SLICE_PLANES],
                                 id='slice-panels-wrap',
                                 style=_SLICE_PANELS_ROW_STYLE),
                        dcc.Loading(id='loading-grid-contour-extra', type='circle', children=[
                            html.Div(id='grid-contour-extra-rows'),
                        ]),
                        _rgb_grid_controls(),
                    ]),
                    dcc.Tab(label='Ratios', value='grid-ratios',
                            style=_NESTED_TAB_STYLE, selected_style=_NESTED_TAB_SEL,
                            children=[
                        html.P('Abundance ratios from the species selected above '
                               '(needs two or more). Intra-list pairs use a fixed '
                               'molecule priority so the higher-priority species is in '
                               'the numerator (C⁺ > C > HCO⁺ > CO > ¹³CO > …). '
                               'Equal-priority pairs keep your selection order.',
                               style=_PAGE_INTRO),
                        html.Div([
                            html.Div([
                                html.Label('Abundance ratios', style=_CTRL_LABEL),
                                dcc.Dropdown(id='grid-ratio-selector', options=[], value=[],
                                             multi=True,
                                             placeholder='Select two or more species above\u2026',
                                             style={'fontSize': '13px'}),
                            ], style={'flex': '2', 'minWidth': '260px', 'marginRight': '12px'}),
                            html.Button('Add all ratios', id='btn-grid-all-ratios', n_clicks=0,
                                        className='btn btn-primary btn-sm', style=_ALL_BTN_STYLE),
                        ], className='kosma-panel',
                           style={'display': 'flex', 'alignItems': 'flex-start',
                                  'flexWrap': 'wrap',
                                  'padding': '10px 14px', 'marginBottom': '10px'}),
                        html.Div(id='grid-ratio-hint', className='kosma-muted',
                                 style={'marginBottom': '8px'}),
                        dcc.Loading(id='loading-grid-ratios', type='circle', children=[
                            html.Div(id='grid-ratio-rows'),
                        ]),
                    ]),
                    dcc.Tab(label='Abundance PDF', value='grid-apdf',
                            style=_NESTED_TAB_STYLE, selected_style=_NESTED_TAB_SEL,
                            children=[
                        html.P('Abundance PDF: a 2-D histogram of species abundance '
                               'versus a per-depth x quantity (local \u03B6_H / n_H by '
                               'default), aggregating every depth point over the three grid '
                               'axes (n_H, \u03C7, \u03B6, or the axes that vary in the '
                               'grid; other parameters fixed to the sliders). "Split by" '
                               'makes one panel per value of a grid parameter; one figure is '
                               'produced per selected species.',
                               style=_PAGE_INTRO),
                        html.Div([
                            html.Div([
                                html.Label('Species', style=_CTRL_LABEL),
                                dcc.Dropdown(id='apdf-species', options=[], value=[],
                                             multi=True,
                                             placeholder='Load a grid\u2026 then pick species',
                                             style={'fontSize': '13px'}),
                            ], style={'flex': '2', 'minWidth': '240px', 'marginRight': '12px'}),
                            html.Div([
                                html.Label('Abundance', style=_CTRL_LABEL),
                                _choice(id='apdf-dens-choice',
                                               options=[{'label': 'relative n/n_H', 'value': 'rel'},
                                                        {'label': 'number n', 'value': 'number'},
                                                        {'label': 'column N', 'value': 'column'}],
                                               value='rel', **_RADIO),
                            ], style={**_CTRL_BOX, 'minWidth': '150px'}),
                            html.Div([
                                html.Label('x axis', style=_CTRL_LABEL),
                                dcc.Dropdown(id='apdf-x', value='zeta_n', clearable=False,
                                             options=[{'label': v[0], 'value': k}
                                                      for k, v in _APDF_X.items()],
                                             style={'fontSize': '13px'}),
                            ], style={**_CTRL_BOX, 'minWidth': '210px'}),
                            html.Div([
                                html.Label('Split by', style=_CTRL_LABEL),
                                dcc.Dropdown(id='apdf-split', value='crir', clearable=False,
                                             options=[{'label': 'none', 'value': 'none'}],
                                             style={'fontSize': '13px'}),
                            ], style={**_CTRL_BOX, 'minWidth': '170px'}),
                            html.Div([
                                html.Label('Histogram bins', style=_CTRL_LABEL),
                                dcc.Input(id='apdf-nbins', type='number', value=100,
                                          min=5, max=400, step=5, debounce=True,
                                          style={'width': '90px'}),
                            ], style={**_CTRL_BOX, 'minWidth': '120px'}),
                            html.Div([
                                html.Label('Options', style=_CTRL_LABEL),
                                dcc.Checklist(id='apdf-log-color',
                                              options=[{'label': ' log color', 'value': 'on'}],
                                              value=['on'], **_RADIO),
                                dcc.Checklist(id='apdf-overplot-avg',
                                              options=[{'label': ' binned average', 'value': 'on'}],
                                              value=[], **_RADIO),
                            ], style={**_CTRL_BOX, 'minWidth': '150px'}),
                        ], className='kosma-panel',
                           style={'display': 'flex', 'alignItems': 'flex-start',
                                  'flexWrap': 'wrap', 'padding': '10px 14px',
                                  'marginBottom': '12px'}),
                        dcc.Loading(id='loading-apdf', type='circle', children=[
                            html.Div(id='apdf-rows'),
                        ]),
                    ]),
                    dcc.Tab(label='Trends', value='grid-trends',
                            style=_NESTED_TAB_STYLE, selected_style=_NESTED_TAB_SEL,
                            children=[
                        html.P('A grid quantity against one parameter, one line per value of '
                               'a second parameter; the other parameters stay at the slider '
                               'values. ⟨x(X)⟩ = N(X)/N_H is the column-averaged abundance '
                               '(KoSens integrated columns, N_H = N(H) + 2N(H₂) + N(H⁺)).',
                               style=_PAGE_INTRO),
                        html.Div([
                            html.Div([
                                html.Label('Quantity', style=_CTRL_LABEL),
                                dcc.Dropdown(id='trend-quantity', options=[], value=None,
                                             clearable=False,
                                             placeholder='Load a grid…',
                                             style={'fontSize': '13px'}),
                            ], style={'flex': '2', 'minWidth': '260px', 'marginRight': '12px'}),
                            html.Div([
                                html.Label('x axis', style=_CTRL_LABEL),
                                dcc.Dropdown(id='trend-x', options=[], value='fuv',
                                             clearable=False, style={'fontSize': '13px'}),
                            ], style={'minWidth': '170px', 'marginRight': '12px'}),
                            html.Div([
                                html.Label('One line per', style=_CTRL_LABEL),
                                dcc.Dropdown(id='trend-line', options=[], value='density',
                                             clearable=False, style={'fontSize': '13px'}),
                            ], style={'minWidth': '170px'}),
                        ], className='kosma-panel',
                           style={'display': 'flex', 'alignItems': 'flex-start',
                                  'flexWrap': 'wrap', 'padding': '10px 14px',
                                  'marginBottom': '10px'}),
                        dcc.Loading(type='circle', children=dcc.Graph(
                            id='plot-grid-trend', figure=placeholder_fig(), config=_GRAPH_CFG,
                            style={'width': '100%'})),
                    ]),
                    dcc.Tab(label='Ices', value='grid-ices',
                            style=_NESTED_TAB_STYLE, selected_style=_NESTED_TAB_SEL,
                            children=[
                        html.P('Ice composition for grids with grain-surface (J-prefixed) '
                               'species. Each ice gets its share of the total ice, '
                               'f = X_i / Σ X_ice, from clump-integrated abundances '
                               '(number fraction). Left: the ice that dominates each '
                               'model of the slice (hover for the top three). Right: '
                               'the mean share of every ice over the slice, largest '
                               'first. Each plane has its own slice slider.',
                               style=_PAGE_INTRO),
                        html.Div(id='grid-ice-hint', className='kosma-muted'),
                        *[_ice_slice_block(p['id']) for p in SLICE_PLANES],
                    ]),
                    dcc.Tab(label='3D fronts', value='grid-3d',
                            style=_NESTED_TAB_STYLE, selected_style=_NESTED_TAB_SEL,
                            children=_grid_3d_layout()),
                ]),
            ]),
        ]),

        # --- Page 6: SIMLINE intensities ------------------------------------
        dcc.Tab(label='Intensities', value='intensities', style=_TAB_STYLE,
                selected_style=_TAB_SEL, children=[
            html.Div(style={'paddingTop': '10px'}, children=[
                html.P('Line intensities from the model HDF5 files or per-model .smli files. Select several '
                       'species and/or transitions (or Add all species / Add all transitions) '
                       'to overlay spectra and add extra contour rows under the main maps. '
                       'Without an overlay the three slice planes appear side by side as '
                       'square panels; grids are resampled in log parameter space before '
                       'plotting. With an overlay each plane expands to three sub-plots '
                       'side by side (reference, overlay, x-shift) stacked vertically.',
                       style=_PAGE_INTRO),
                html.Div([
                    html.Div([
                        html.Label('Quantity', style=_CTRL_LABEL),
                        _choice(id='int-idef', options=SIMLINE_IDEF_OPTIONS,
                                       value=SIMLINE_DEFAULT_IDEF, **_RADIO),
                    ], style={'flex': '1.4', 'minWidth': '220px', 'marginRight': '12px'}),
                    html.Div([
                        html.Label('Viewing angle', style=_CTRL_LABEL),
                        _choice(id='hdf5-angle', options=[], value=None, **_RADIO),
                    ], id='hdf5-angle-wrap',
                        style={'display': 'none', 'minWidth': '160px', 'marginRight': '12px'}),
                    html.Div([
                        html.Label('Species', style=_CTRL_LABEL),
                        dcc.Dropdown(id='int-species', options=[], value=[],
                                     multi=True,
                                     placeholder='Load line intensities\u2026',
                                     style={'fontSize': '13px'}),
                    ], style={'flex': '1.2', 'minWidth': '160px', 'marginRight': '8px'}),
                    html.Button('Add all species', id='btn-int-all-species', n_clicks=0,
                                className='btn btn-primary btn-sm', style=_ALL_BTN_STYLE),
                    html.Div([
                        html.Label('Contour Z scale', style=_CTRL_LABEL),
                        _choice(id='int-zscale', options=_SCALE_OPTIONS,
                                       value='log', **_SEG),
                    ], style={**_CTRL_BOX, 'marginLeft': '12px', 'marginRight': '0'}),
                    # One transition dropdown per selected species (for grid maps);
                    # the flat selection ('species||idx') lives in the store.
                    dcc.Store(id='int-transition', data=[]),
                    html.Div(id='int-transition-rows',
                             style={'flexBasis': '100%', 'marginTop': '10px'}),
                ], className='kosma-panel',
                style={'display': 'flex', 'alignItems': 'flex-start',
                       'flexWrap': 'wrap',
                       'padding': '10px 14px', 'marginBottom': '10px'}),
                _advanced_details('Interpolation & resampling', _interp_control_row(prefix='int-')),
                _advanced_details('Attenuation x-shift matching', _shift_control_row(prefix='int-')),
                _advanced_details('Contour overlays', _int_contour_overlay_row()),
                _advanced_details(
                    'CO SLED classes',
                    html.P('α = (L11-10 + L12-11 + L13-12) / (L5-4 + L6-5 + L7-6) per model; '
                           'class I α < 0.33, II 0.33–0.66, III > 0.66. Uses the CO lines of the '
                           'selected quantity (K km/s or erg).', className='kosma-muted',
                           style={'fontSize': '12px'}),
                    html.Button('Count models', id='int-co-alpha-btn', n_clicks=0,
                                className='btn btn-primary btn-sm'),
                    html.Div([
                        dcc.Graph(id='int-co-alpha-fig', figure=placeholder_fig(),
                                  config=_GRAPH_CFG, style={'width': '640px', 'height': '560px', 'flex': 'none'}),
                        html.Div(id='int-co-alpha-table',
                                 style={'flex': '1', 'minWidth': '320px', 'marginLeft': '12px'}),
                    ], style={'display': 'flex', 'alignItems': 'flex-start', 'flexWrap': 'wrap'})),
                dcc.Tabs(id='int-subtabs', value='int-maps',
                         style={'marginTop': '4px'}, children=[
                    dcc.Tab(label='Maps', value='int-maps',
                            style=_NESTED_TAB_STYLE, selected_style=_NESTED_TAB_SEL,
                            children=[
                        dcc.Loading(id='loading-int-spectrum', type='circle', children=[
                            dcc.Graph(id='plot-int-spectrum', figure=placeholder_fig(),
                                      config=_GRAPH_CFG,
                                      style={'marginBottom': '12px'}),
                        ]),
                        html.Div([_int_slice_panel(p['id']) for p in SLICE_PLANES],
                                 id='int-slice-panels-wrap',
                                 style=_SLICE_PANELS_ROW_STYLE),
                        dcc.Loading(id='loading-int-contour-extra', type='circle', children=[
                            html.Div(id='int-contour-extra-rows'),
                        ]),
                        _spaghetti_controls(),
                        _rgb_intensity_controls(),
                    ]),
                    dcc.Tab(label='Ratios', value='int-ratios',
                            style=_NESTED_TAB_STYLE, selected_style=_NESTED_TAB_SEL,
                            children=[
                        html.P('Line-intensity ratios from the species and transitions '
                               'selected above. Intra-molecule (one species, two or more '
                               'transitions): higher-energy / lower-energy '
                               '(e.g. CO(2-1)/CO(1-0)). Inter-molecule (two or more species): '
                               'higher priority / lower '
                               '(C⁺ > C > HCO⁺ > CO > …).',
                               style=_PAGE_INTRO),
                        html.Div([
                            html.Div([
                                html.Label('Line ratios', style=_CTRL_LABEL),
                                dcc.Dropdown(id='int-ratio-selector', options=[], value=[],
                                             multi=True,
                                             placeholder='Select two transitions or two species\u2026',
                                             style={'fontSize': '13px'}),
                            ], style={'flex': '2', 'minWidth': '260px', 'marginRight': '12px'}),
                            html.Button('Add all ratios', id='btn-int-all-ratios', n_clicks=0,
                                        className='btn btn-primary btn-sm',
                                        style=_ALL_BTN_STYLE),
                        ], className='kosma-panel',
                           style={'display': 'flex', 'alignItems': 'flex-start',
                                  'flexWrap': 'wrap',
                                  'padding': '10px 14px', 'marginBottom': '10px'}),
                        html.Div(id='int-ratio-hint', className='kosma-muted',
                                 style={'marginBottom': '8px'}),
                        dcc.Loading(id='loading-int-ratios', type='circle', children=[
                            html.Div(id='int-ratio-rows'),
                        ]),
                    ]),
                ]),
            ]),
        ]),

        # --- Page 8: interpolation error check --------------------------------
        dcc.Tab(label='Interpolation', value='interperror',
                style=_TAB_STYLE,
                selected_style=_TAB_SEL, children=[
            html.Div(style={'paddingTop': '10px'}, children=[
                html.P('Compare native model grids with log-space resampling and '
                       'estimate interpolation error (decimate \u2192 re-interpolate on the '
                       'native mesh). Shows abundance / diagnostic grids when '
                       'the main HDF5 grid is loaded, and line-intensity grids when line '
                       'intensities are loaded.',
                       style=_PAGE_INTRO),
                html.Div([
                    html.Div([
                        html.Label('Abundance / diagnostic quantity', style=_CTRL_LABEL),
                        dcc.Dropdown(id='ie-quantity', options=[], value=None,
                                     placeholder='Load a main grid\u2026',
                                     style={'fontSize': '13px'}),
                    ], style={'flex': '2', 'minWidth': '220px', 'marginRight': '12px'}),
                    html.Div([
                        html.Label('Line species', style=_CTRL_LABEL),
                        dcc.Dropdown(id='ie-int-species', options=[], value=None,
                                     placeholder='Load line intensities\u2026',
                                     style={'fontSize': '13px'}),
                    ], style={'flex': '1', 'minWidth': '120px', 'marginRight': '12px'}),
                    html.Div([
                        html.Label('Transition', style=_CTRL_LABEL),
                        dcc.Dropdown(id='ie-int-transition', options=[], value=None,
                                     placeholder='Select species\u2026',
                                     style={'fontSize': '13px'}),
                    ], style={'flex': '1.2', 'minWidth': '160px', 'marginRight': '12px'}),
                    html.Div([
                        html.Label('Quantity', style=_CTRL_LABEL),
                        _choice(id='ie-int-idef', options=SIMLINE_IDEF_OPTIONS,
                                       value=SIMLINE_DEFAULT_IDEF, **_RADIO),
                    ], style={**_CTRL_BOX, 'marginRight': '0'}),
                ], className='kosma-panel',
                style={'display': 'flex', 'alignItems': 'flex-end', 'flexWrap': 'wrap',
                       'padding': '10px 14px'}),
                _interp_control_row(prefix='ie-'),
                _advanced_details('Error metric & display', _interp_error_control_row()),
                html.Div([_ie_plane_section(p['id']) for p in SLICE_PLANES],
                         id='ie-panels-wrap', style=_SLICE_PANELS_COL_STYLE),
            ]),
        ]),

        # --- Probe ranking ---------------------------------------------------
        dcc.Tab(label='Probe ranking', value='proberank', className='grp-cr',
                style=_TAB_STYLE,
                selected_style=_TAB_SEL, children=[
            html.Div(style={'paddingTop': '10px'}, children=_probe_ranking_page()),
        ]),

        # --- Page 9: CR attenuation profiles ----------------------------------
        dcc.Tab(label='CR attenuation', value='cratten', style=_TAB_STYLE,
                selected_style=_TAB_SEL, children=[
            html.Div(style={'paddingTop': '10px'}, children=[
                html.P('Cosmic-ray ionisation rate ζ<sub>H₂</sub> vs column density, '
                       'with reference bands 𝓛, 𝓗, 𝓤 for low, high and upper-limit CR spectra; '
                       'add one or more model profiles from the sliders or overlay grid.',
                       style=_PAGE_INTRO),
                html.Div([
                    html.Div([
                        html.Label('X axis', style=_CTRL_LABEL),
                        _choice(id='cr-atten-xaxis', options=CR_ATTEN_XAXIS_OPTIONS,
                                       value='nh2', **_RADIO),
                    ], style={'flex': '1', 'minWidth': '160px', 'marginRight': '12px'}),
                    html.Div([
                        html.Label('Onset N_eff = N(H₂) + N(H)/2 (cm⁻²)', style=_CTRL_LABEL),
                        dcc.Input(id='cr-atten-stop-rate', type='number',
                                  value=cra.DEFAULT_STOPPING_RATE,
                                  placeholder='1e20',
                                  style={'width': '100%', 'fontSize': '13px'}),
                    ], style={'flex': '1', 'minWidth': '160px', 'marginRight': '12px'}),
                    html.Div([
                        _choice(multi=True, 
                            id='cr-atten-options',
                            options=[
                                {'label': ' Reference 𝓛 / 𝓗 / 𝓤 bands', 'value': 'padovani'},
                                {'label': ' Extrapolate profiles to 10²⁵ cm⁻²', 'value': 'extrap'},
                                {'label': ' Attenuation onset markers (◆)', 'value': 'threshold'},
                            ],
                            value=['padovani', 'extrap', 'threshold'],
                            style={'fontSize': '13px'},
                        ),
                    ], style={'flex': '1.6', 'minWidth': '240px'}),
                ], style={'display': 'flex', 'alignItems': 'flex-end', 'flexWrap': 'wrap',
                          'padding': '10px 14px',
                          'borderRadius': '8px', 'marginBottom': '10px'}),
                html.Div([
                    html.Button('Add current model', id='cr-atten-add', n_clicks=0,
                                className='btn btn-primary',
                                style={'marginRight': '8px'}),
                    html.Button('Add all overlay matches', id='cr-atten-add-overlay', n_clicks=0,
                                className='btn btn-overlay',
                                style={'marginRight': '8px'}),
                    html.Button('Clear profiles', id='cr-atten-clear', n_clicks=0,
                                className='btn btn-danger-ghost'),
                ], style={'padding': '0 18px 10px'}),
                html.Div([
                    html.Label('Profiles to plot', style=_CTRL_LABEL),
                    _choice(multi=True, id='cr-atten-active', options=[], value=[],
                                  style={'fontSize': '13px'}),
                ], style={'padding': '0 18px 12px'}),
                dcc.Loading(id='loading-cr-atten', type='circle', children=[
                    dcc.Graph(id='plot-cr-atten', figure=placeholder_fig(), config=_GRAPH_CFG),
                ]),
            ]),
        ]),

        # --- Attenuation impact (KoSens attenuation workflow) ---------------
        dcc.Tab(label='Attenuation impact', value='attenimpact', style=_TAB_STYLE,
                selected_style=_TAB_SEL, children=[
            html.Div(style={'paddingTop': '10px'}, children=_atten_impact_page()),
        ]),

        # --- Page 7: spectra (SimLine PV + CARTA-like cube viewer) ------------
        dcc.Tab(label='Spectra', value='spectra', className='grp-obs', style=_TAB_STYLE,
                selected_style=_TAB_SEL, children=[
            html.Div(style={'paddingTop': '10px'}, children=[
                html.P('Model position–velocity cubes, or a cube viewer for '
                       'observational CLASS/GILDAS MATRIX tables and spectral image cubes: '
                       'collapse the map, click a pixel (or box/lasso a region), and plot '
                       'that spectrum.',
                       style=_PAGE_INTRO),
                dcc.Tabs(id='spectra-subtabs', value='sp-simline',
                         style={'marginTop': '4px'},
                         content_style={'paddingTop': '16px'}, children=[
                    dcc.Tab(label='Model spectrum', value='sp-ir',
                            style=_NESTED_TAB_STYLE, selected_style=_NESTED_TAB_SEL,
                            children=[
                        html.P('Emission spectrum stored in the model HDF5 '
                               '(Integrated quantities/Spectrum) for the model selected '
                               'with the sliders (IR continuum in Jy, or emerging intensity '
                               'perpendicular to the cloud surface, depending on the model file).',
                               style=_PAGE_INTRO),
                        html.Div([
                            html.Div([
                                html.Label('x axis', style=_CTRL_LABEL),
                                _choice(id='ir-x-axis', value='wavelength', options=[
                                    {'label': ' Wavelength (\u00b5m)', 'value': 'wavelength'},
                                    {'label': ' Frequency (GHz)', 'value': 'frequency'},
                                ], **_RADIO),
                            ], style=_CTRL_BOX),
                            html.Div([
                                html.Label('y scale', style=_CTRL_LABEL),
                                _choice(id='ir-y-scale', value='log', options=[
                                    {'label': ' log', 'value': 'log'},
                                    {'label': ' linear', 'value': 'linear'},
                                ], **_RADIO),
                            ], style=_CTRL_BOX),
                            html.Div([
                                html.Label('Overlays', style=_CTRL_LABEL),
                                dcc.Checklist(id='ir-regimes', value=[], options=[
                                    {'label': ' Show spectral regimes (UV \u2026 cm)',
                                     'value': 'on'},
                                ], **_RADIO),
                            ], style=_CTRL_BOX),
                        ], className='kosma-panel',
                            style={'display': 'flex', 'flexWrap': 'wrap', 'marginBottom': '12px'}),
                        dcc.Loading(type='circle', children=[
                            dcc.Graph(id='plot-ir-spectrum', figure=placeholder_fig(),
                                      config=_GRAPH_CFG),
                        ]),
                    ]),
                    dcc.Tab(label='Model PV', value='sp-simline',
                            style=_NESTED_TAB_STYLE, selected_style=_NESTED_TAB_SEL,
                            children=[
                html.P('Velocity-resolved spectra and position–velocity diagrams from model '
                       'PV FITS cubes (brightness temperature or optical depth), with optional '
                       'observational CLASS MATRIX / cube FITS overlay and multi-Gaussian '
                       'line fitting.',
                       style=_PAGE_INTRO),
                html.Div([
                    html.Div([
                        html.Label('Quantity', style=_CTRL_LABEL),
                        _choice(id='sp-quantity', options=SIMLINE_PV_QUANTITY_OPTIONS,
                                       value=SIMLINE_DEFAULT_PV_QUANTITY, **_RADIO),
                    ], style={'flex': '1.4', 'minWidth': '220px', 'marginRight': '12px'}),
                    html.Div([
                        html.Label('Species', style=_CTRL_LABEL),
                        dcc.Dropdown(id='sp-species', options=[], value=None,
                                     placeholder='Load line intensities\u2026',
                                     style={'fontSize': '13px'}),
                    ], style={'flex': '1', 'minWidth': '140px', 'marginRight': '12px'}),
                    html.Div([
                        html.Label('Transition(s)', style=_CTRL_LABEL),
                        dcc.Dropdown(id='sp-transition', options=[], value=[],
                                     multi=True,
                                     placeholder='Select species\u2026',
                                     style={'fontSize': '13px'}),
                    ], style={'flex': '1.8', 'minWidth': '240px', 'marginRight': '12px'}),
                    html.Div([
                        html.Label('Position offsets (arcsec)', style=_CTRL_LABEL),
                        dcc.Input(id='sp-positions', type='text', value='',
                                  placeholder='empty = spatial mean; e.g. 0, 21, 42',
                                  style={'width': '100%', 'fontSize': '13px'}),
                    ], style={'flex': '2', 'minWidth': '220px', 'marginRight': '12px'}),
                    html.Div([
                        html.Label('PV Z scale', style=_CTRL_LABEL),
                        _choice(id='sp-zscale', options=_SCALE_OPTIONS,
                                       value='linear', **_RADIO),
                    ], style={**_CTRL_BOX, 'marginRight': '12px'}),
                    html.Div([
                        html.Label('PV colormap', style=_CTRL_LABEL),
                        dcc.Dropdown(id='sp-colorscale', options=GRID_COLORMAP_OPTIONS,
                                     value=DEFAULT_GRID_COLORMAP,
                                     style={'fontSize': '13px'}),
                    ], style={'flex': '1', 'minWidth': '120px'}),
                ], className='kosma-panel',
                style={'display': 'flex', 'alignItems': 'flex-end', 'flexWrap': 'wrap',
                       'padding': '10px 14px'}),
                html.Div([
                    html.Div([
                        html.Label('PV position min (arcsec)', style=_CTRL_LABEL),
                        dcc.Input(id='sp-pos-min', type='number', value=None,
                                  placeholder='auto', style={'width': '100%'}),
                    ], style={'flex': '1', 'minWidth': '140px', 'marginRight': '12px'}),
                    html.Div([
                        html.Label('PV position max (arcsec)', style=_CTRL_LABEL),
                        dcc.Input(id='sp-pos-max', type='number', value=None,
                                  placeholder='auto', style={'width': '100%'}),
                    ], style={'flex': '1', 'minWidth': '140px'}),
                ], style={'display': 'flex', 'alignItems': 'flex-end',
                          'padding': '0 18px 12px', 'marginBottom': '4px'}),
                html.Div([
                    html.H4('Observational spectrum (FITS cube / CLASS MATRIX)',
                            style={'margin': '0 0 8px', 'fontSize': '14px', 'color': 'var(--text)'}),
                    html.Div([
                        html.Div([
                            html.Label('FITS file path', style=_CTRL_LABEL),
                            _path_browse_row(
                                'obs-fits-path', 'btn-browse-obs-fits',
                                placeholder='Browse or paste /path/to/cube.fits',
                                browse_title='Open a file window and pick a FITS cube or CLASS MATRIX file',
                            ),
                        ], style={'flex': '3', 'minWidth': '280px', 'marginRight': '12px'}),
                        html.Div([
                            html.Label('HDU index', style=_CTRL_LABEL),
                            dcc.Input(id='obs-hdu', type='number', value=1, min=0, max=NUM_INPUT_MAX, step=1,
                                      style={'width': '100%'}),
                        ], style={'flex': '0.6', 'minWidth': '70px', 'marginRight': '12px'}),
                        html.Div([
                            html.Label('Spectrum selection', style=_CTRL_LABEL),
                            dcc.Dropdown(id='obs-row-mode', options=OBS_ROW_OPTIONS,
                                         value='peak', style={'fontSize': '13px'}),
                        ], style={'flex': '1.4', 'minWidth': '180px', 'marginRight': '12px'}),
                        html.Div([
                            html.Label('Row / pixel index', style=_CTRL_LABEL),
                            dcc.Input(id='obs-row-index', type='number', value=0, min=0, max=NUM_INPUT_MAX,
                                      step=1, style={'width': '100%'}),
                        ], style={'flex': '0.8', 'minWidth': '90px', 'marginRight': '12px'}),
                        html.Div([
                            html.Label('N Gaussians', style=_CTRL_LABEL),
                            dcc.Input(id='obs-n-gauss', type='number', value=1, min=1,
                                      max=6, step=1, style={'width': '100%'}),
                        ], style={'flex': '0.7', 'minWidth': '80px'}),
                    ], style={'display': 'flex', 'alignItems': 'flex-end', 'flexWrap': 'wrap',
                              'marginBottom': '10px'}),
                    html.Div([
                        html.Div([
                            html.Label('Line core low (km/s)', style=_CTRL_LABEL),
                            dcc.Input(id='obs-v-low', type='number', value=DEFAULT_OBS_V_LOW,
                                      step=0.5, style={'width': '100%'}),
                        ], style={'flex': '1', 'minWidth': '120px', 'marginRight': '12px'}),
                        html.Div([
                            html.Label('Line core high (km/s)', style=_CTRL_LABEL),
                            dcc.Input(id='obs-v-high', type='number', value=DEFAULT_OBS_V_HIGH,
                                      step=0.5, style={'width': '100%'}),
                        ], style={'flex': '1', 'minWidth': '120px', 'marginRight': '12px'}),
                        html.Div([
                            dcc.Checklist(id='obs-overlay', options=[
                                {'label': ' Overlay on model spectrum', 'value': 'on'},
                            ], value=['on'], style={'fontSize': '13px'}),
                        ], style={'flex': '1.4', 'minWidth': '200px', 'marginRight': '12px'}),
                        html.Div([
                            dcc.Checklist(id='obs-fit', options=[
                                {'label': ' Fit Gaussians (+ continuum)', 'value': 'on'},
                            ], value=['on'], style={'fontSize': '13px'}),
                        ], style={'flex': '1.4', 'minWidth': '200px'}),
                    ], style={'display': 'flex', 'alignItems': 'center', 'flexWrap': 'wrap'}),
                    _advanced_details('Gaussian initial guesses', _gaussian_guess_panel('obs', 1)),
                ], className='kosma-panel',
                          style={'padding': '10px 14px', 'marginBottom': '10px'}),
                dcc.Loading(id='loading-spectra', type='circle', children=[
                    dcc.Graph(id='plot-sp-spectrum', figure=placeholder_fig(), config=_GRAPH_CFG,
                              style={'marginBottom': '8px'}),
                    html.Div(id='sp-fit-summary', style={'padding': '0 18px 12px'}),
                    dcc.Graph(id='plot-sp-pv', figure=placeholder_fig(), config=_GRAPH_CFG),
                ]),
                    ]),
                    dcc.Tab(label='Cube viewer', value='sp-cube',
                            style=_NESTED_TAB_STYLE, selected_style=_NESTED_TAB_SEL,
                            children=[
                html.P('Interactive view of an observational spectral cube. CLASS/GILDAS '
                       'MATRIX tables are gridded as-is (missing cells stay blank). '
                       'CASA image cubes (``*.image.fits``, ``*.pbcor.fits``, 3-D or 4-D '
                       'with a Stokes axis) load from the image HDU; extra BEAMS tables '
                       'are ignored. Use the channel slider to step through spectral '
                       'planes (Map → Channel), or collapse a moment / peak map. A '
                       'downsampled 3-D position–position–velocity volume sits below, '
                       'with intensity on the colorbar. Spectrum can be a clicked pixel, '
                       'a box/lasso region average, or the mean of every filled cell. '
                       'LINE in the FITS header is ignored — the species label comes from '
                       'the filename and RESTFREQ / RESTFRQ.',
                       style=_PAGE_INTRO),
                dcc.Store(id='cv-selection', data=None),
                dcc.Store(id='cv-g-shown', data=None),  # numbers the last fit wrote into the boxes
                html.Div([
                    html.Div([
                        html.Label('FITS file or directory', style=_CTRL_LABEL),
                            _path_browse_row(
                            'cv-path', 'btn-browse-cv-path',
                            placeholder='Browse or paste /path/to/cube.fits or folder',
                            browse_title='Open a file window and pick any FITS cube '
                                         'in the folder you want to load',
                        ),
                    ], style={'flex': '2.4', 'minWidth': '260px', 'marginRight': '12px'}),
                    html.Div([
                        html.Label('Cube', style=_CTRL_LABEL),
                        dcc.Dropdown(id='cv-file', options=[], value=None,
                                     placeholder='Browse or paste a path above\u2026',
                                     style={'fontSize': '13px'}),
                    ], style={'flex': '2.2', 'minWidth': '240px', 'marginRight': '12px'}),
                    html.Div([
                        html.Label('HDU', style=_CTRL_LABEL),
                        dcc.Input(id='cv-hdu', type='number', value=1, min=0, max=NUM_INPUT_MAX, step=1,
                                  style={'width': '100%'}),
                    ], style={'flex': '0.5', 'minWidth': '64px', 'marginRight': '12px'}),
                    html.Div([
                        html.Label('Map', style=_CTRL_LABEL),
                        _choice(id='cv-map-metric', options=CUBE_MAP_METRIC_OPTIONS,
                                       value=DEFAULT_CUBE_MAP_METRIC, **_RADIO),
                    ], style={'flex': '1.4', 'minWidth': '200px', 'marginRight': '12px'}),
                    html.Div([
                        html.Label('Spectrum', style=_CTRL_LABEL),
                        _choice(id='cv-spec-mode', options=CUBE_SPEC_MODE_OPTIONS,
                                       value=DEFAULT_CUBE_SPEC_MODE, **_RADIO),
                    ], style={'flex': '1.3', 'minWidth': '180px'}),
                ], className='kosma-panel',
                   style={'display': 'flex', 'alignItems': 'flex-end', 'flexWrap': 'wrap',
                          'padding': '10px 14px', 'marginBottom': '10px'}),
                html.Div([
                    html.Div([
                        html.Label('Spectral channel', style=_CTRL_LABEL),
                        html.Div(id='cv-channel-label',
                                 children='Load a cube to browse channels',
                                 style={'fontSize': '13px', 'fontWeight': '600',
                                        'marginBottom': '4px'}),
                        html.Div([
                            html.Button('◀', id='cv-chan-prev', n_clicks=0,
                                        className='btn btn-ghost btn-sm',
                                        title='Previous channel',
                                        style={'minWidth': '40px', 'marginRight': '10px'}),
                            html.Div(
                                dcc.Slider(
                                    id='cv-channel', min=0, max=0, step=1, value=0,
                                    marks={0: '0'}, disabled=True,
                                    updatemode='drag',
                                    tooltip={'placement': 'bottom',
                                             'always_visible': False},
                                ),
                                style={'flex': '1', 'minWidth': '200px',
                                       'paddingTop': '6px'},
                            ),
                            html.Button('▶', id='cv-chan-next', n_clicks=0,
                                        className='btn btn-ghost btn-sm',
                                        title='Next channel',
                                        style={'minWidth': '40px', 'marginLeft': '10px'}),
                        ], style={'display': 'flex', 'alignItems': 'center',
                                  'width': '100%'}),
                    ], style={'flex': '1', 'minWidth': '280px'}),
                ], className='kosma-panel',
                   style={'display': 'flex', 'alignItems': 'flex-end',
                          'padding': '10px 14px', 'marginBottom': '10px'}),
                html.Div([
                    html.Div([
                        html.Label('Line core low (km/s)', style=_CTRL_LABEL),
                        dcc.Input(id='cv-v-low', type='number', value=DEFAULT_OBS_V_LOW,
                                  step=0.5, style={'width': '100%'}),
                    ], style={'flex': '1', 'minWidth': '120px', 'marginRight': '12px'}),
                    html.Div([
                        html.Label('Line core high (km/s)', style=_CTRL_LABEL),
                        dcc.Input(id='cv-v-high', type='number', value=DEFAULT_OBS_V_HIGH,
                                  step=0.5, style={'width': '100%'}),
                    ], style={'flex': '1', 'minWidth': '120px', 'marginRight': '12px'}),
                    html.Div([
                        html.Label('Map Z scale', style=_CTRL_LABEL),
                        _choice(id='cv-zscale', options=_SCALE_OPTIONS,
                                       value='linear', **_SEG),
                    ], style={**_CTRL_BOX, 'marginRight': '12px'}),
                    html.Div([
                        html.Label('Colormap', style=_CTRL_LABEL),
                        dcc.Dropdown(id='cv-colorscale', options=GRID_COLORMAP_OPTIONS,
                                     value=DEFAULT_GRID_COLORMAP,
                                     style={'fontSize': '13px'}),
                    ], style={'flex': '1', 'minWidth': '120px', 'marginRight': '12px'}),
                    html.Div([
                        html.Label('N Gaussians', style=_CTRL_LABEL),
                        dcc.Input(id='cv-n-gauss', type='number', value=1, min=1,
                                  max=6, step=1, style={'width': '100%'}),
                    ], style={'flex': '0.7', 'minWidth': '80px', 'marginRight': '12px'}),
                    html.Div([
                        dcc.Checklist(id='cv-fit', options=[
                            {'label': ' Fit Gaussians (+ continuum)', 'value': 'on'},
                        ], value=['on'], style={'fontSize': '13px', 'marginTop': '22px'}),
                    ], style={'flex': '1.4', 'minWidth': '200px'}),
                ], className='kosma-panel',
                   style={'display': 'flex', 'alignItems': 'flex-end', 'flexWrap': 'wrap',
                          'padding': '10px 14px', 'marginBottom': '10px'}),
                html.Div(_gaussian_guess_panel('cv', 1, autofill=True), className='kosma-panel',
                         style={'padding': '10px 14px', 'marginBottom': '10px'}),
                _advanced_details('Line identification', html.Div([
                    html.Div([
                        html.Label('Spectrum X axis', style=_CTRL_LABEL),
                        _choice(id='cv-xaxis', options=CUBE_XAXIS_OPTIONS,
                                       value='velocity', **_RADIO),
                    ], style={'flex': '1.2', 'minWidth': '180px', 'marginRight': '12px'}),
                    html.Div([
                        html.Label('Line catalog', style=_CTRL_LABEL),
                        dcc.Dropdown(id='cv-linecat', options=CUBE_LINECAT_OPTIONS,
                                     value=DEFAULT_CUBE_LINECAT,
                                     style={'fontSize': '13px'}),
                    ], style={'flex': '1.4', 'minWidth': '200px', 'marginRight': '12px'}),
                    html.Div([
                        html.Label('Source VLSR (km/s)', style=_CTRL_LABEL),
                        dcc.Input(id='cv-v-source', type='number', value=0.0,
                                  step=0.5, style={'width': '100%'}),
                    ], style={'flex': '0.9', 'minWidth': '110px', 'marginRight': '12px'}),
                    html.Div([
                        html.Label('E_u max (K)', style=_CTRL_LABEL),
                        dcc.Input(id='cv-eu-max', type='number', value=150.0,
                                  min=0, max=NUM_INPUT_MAX, step=10, style={'width': '100%'}),
                    ], style={'flex': '0.8', 'minWidth': '90px', 'marginRight': '12px'}),
                    html.Div([
                        dcc.Checklist(id='cv-mark-lines', options=[
                            {'label': ' Mark lines on spectrum', 'value': 'on'},
                        ], value=['on'], style={'fontSize': '13px', 'marginTop': '22px'}),
                    ], style={'flex': '1.2', 'minWidth': '180px'}),
                ], className='kosma-panel',
                   style={'display': 'flex', 'alignItems': 'flex-end', 'flexWrap': 'wrap',
                          'padding': '10px 14px', 'marginBottom': '10px'})),
                html.Div([
                    html.Div([
                        html.Strong('Regions', style={'fontSize': '13px'}),
                        html.Div('Draw a box, circle/ellipse or polygon with the map tool bar '
                                 '(drag/resize to edit, erase tool to delete); the spectrum is '
                                 'the mean over every pixel inside the regions. Or place a '
                                 'circle by numbers (empty centre = map centre, empty radius = '
                                 'half beam):',
                                 style={'fontSize': '12px', 'opacity': 0.8, 'marginTop': '2px'}),
                    ], style={'flex': '3', 'minWidth': '260px', 'marginRight': '12px'}),
                    html.Div([
                        html.Label('ΔRA (″)', style=_CTRL_LABEL),
                        dcc.Input(id='cv-circ-ra', type='number', step=1, placeholder='centre',
                                  style={'width': '100%'}),
                    ], style={'flex': '0.7', 'minWidth': '80px', 'marginRight': '10px'}),
                    html.Div([
                        html.Label('ΔDec (″)', style=_CTRL_LABEL),
                        dcc.Input(id='cv-circ-dec', type='number', step=1, placeholder='centre',
                                  style={'width': '100%'}),
                    ], style={'flex': '0.7', 'minWidth': '80px', 'marginRight': '10px'}),
                    html.Div([
                        html.Label('Radius', style=_CTRL_LABEL),
                        dcc.Input(id='cv-circ-r', type='number', min=0, max=NUM_INPUT_MAX, placeholder='beam/2',
                                  style={'width': '100%'}),
                    ], style={'flex': '0.7', 'minWidth': '80px', 'marginRight': '10px'}),
                    html.Div([
                        html.Label('Unit', style=_CTRL_LABEL),
                        _choice(id='cv-circ-unit', options=[
                            {'label': ' arcsec', 'value': 'arcsec'},
                            {'label': ' pc', 'value': 'pc'}], value='arcsec', style={'minWidth': '120px'}, **_RADIO),
                    ], style={'marginRight': '10px'}),
                    html.Div([
                        html.Label('Distance (pc)', style=_CTRL_LABEL),
                        dcc.Input(id='cv-circ-dist', type='number', min=0, max=NUM_INPUT_MAX,
                                  placeholder='for pc', style={'width': '100%'}),
                    ], style={'flex': '0.9', 'minWidth': '90px', 'marginRight': '10px'}),
                    html.Button('Add circle', id='cv-add-circle', n_clicks=0,
                                className='btn btn-ghost btn-sm', style={'marginRight': '8px'}),
                    html.Button('Clear regions', id='cv-clear-regions', n_clicks=0,
                                className='btn btn-danger-ghost btn-sm'),
                ], className='kosma-panel',
                   style={'display': 'flex', 'alignItems': 'flex-end', 'flexWrap': 'wrap',
                          'padding': '10px 14px', 'marginBottom': '10px'}),
                dcc.Loading(id='loading-cube-viewer', type='circle', children=[
                    html.Div([
                        dcc.Graph(id='plot-cv-map', figure=placeholder_fig(
                                      'Paste a CLASS MATRIX or cube FITS path'),
                                  config=_CUBE_MAP_CFG,
                                  style={'flex': '1', 'minWidth': '0',
                                         'height': f'{_CV_COL_HEIGHT}px'}),
                        html.Div([
                            dcc.Graph(id='plot-cv-spectrum',
                                      figure=placeholder_fig(
                                          'Click a map pixel or select a region'),
                                      config=_GRAPH_CFG,
                                      style={'height': f'{_CV_SPEC_HEIGHT}px',
                                             'flex': 'none'}),
                            html.Div(id='cv-stats', className='kosma-panel',
                                     style={'padding': '12px 16px',
                                            'marginTop': '8px',
                                            'flex': '1',
                                            'minHeight': '0',
                                            'overflowY': 'auto'}),
                        ], style={'flex': '1', 'minWidth': '0',
                                  'height': f'{_CV_COL_HEIGHT}px',
                                  'display': 'flex',
                                  'flexDirection': 'column'}),
                    ], style={'display': 'flex', 'gap': '12px',
                              'alignItems': 'stretch', 'flexWrap': 'wrap'}),
                    html.Div([
                        html.Div([
                            html.Label('PPV overlay folder', style=_CTRL_LABEL),
                            _path_browse_row(
                                'cv-ppv-ovl-path', 'btn-browse-cv-ppv-ovl-path',
                                placeholder='Empty = same folder as the main cube',
                                browse_title='Pick any FITS cube in the folder to overlay from',
                            ),
                        ], style={'flex': '2', 'minWidth': '260px', 'marginRight': '12px'}),
                        html.Div([
                            html.Label('Overlay cubes (one colour each)', style=_CTRL_LABEL),
                            dcc.Dropdown(id='cv-ppv-overlays', options=[], value=[],
                                         multi=True,
                                         placeholder='Pick cubes to overplot…',
                                         style={'fontSize': '13px'}),
                        ], style={'flex': '3', 'minWidth': '280px'}),
                    ], className='kosma-panel',
                       style={'display': 'flex', 'alignItems': 'flex-end', 'flexWrap': 'wrap',
                              'padding': '10px 14px', 'marginTop': '12px'}),
                    dcc.Graph(id='plot-cv-ppv',
                              figure=placeholder_fig(
                                  '3-D position–position–velocity volume'),
                              config=_GRAPH_CFG,
                              style={'height': f'{_CV_PPV_HEIGHT}px',
                                     'marginTop': '12px'}),
                    html.Div([
                        html.Div([
                            html.Label('Channel maps from (km/s)', style=_CTRL_LABEL),
                            dcc.Input(id='cv-chmap-vstart', type='number', value=None,
                                      step=0.5, debounce=True, placeholder='e.g. 20',
                                      style={'width': '100%'}),
                        ], style={'flex': '1', 'minWidth': '140px', 'marginRight': '12px'}),
                        html.Div([
                            html.Label('to (km/s)', style=_CTRL_LABEL),
                            dcc.Input(id='cv-chmap-vend', type='number', value=None,
                                      step=0.5, debounce=True, placeholder='e.g. 25',
                                      style={'width': '100%'}),
                        ], style={'flex': '1', 'minWidth': '120px', 'marginRight': '12px'}),
                        html.Div([
                            html.Label('Bin width (km/s)', style=_CTRL_LABEL),
                            dcc.Input(id='cv-chmap-bin', type='number', value=1.0,
                                      min=0, max=NUM_INPUT_MAX, step=0.1, debounce=True,
                                      placeholder='native channels',
                                      style={'width': '100%'}),
                        ], style={'flex': '1', 'minWidth': '120px', 'marginRight': '12px'}),
                        html.P('Each panel is ∫T dv over its velocity bin; all panels share '
                               'one colour scale. Leave the bin empty (or below the channel '
                               'width) for one panel per native channel.',
                               style={'flex': '3', 'minWidth': '240px', 'margin': '0',
                                      'fontSize': '12px', 'opacity': '0.75'}),
                    ], className='kosma-panel',
                       style={'display': 'flex', 'alignItems': 'flex-end', 'flexWrap': 'wrap',
                              'padding': '10px 14px', 'marginTop': '12px'}),
                    dcc.Graph(id='plot-cv-chmaps',
                              figure=placeholder_fig(
                                  'Velocity channel maps: enter a velocity range above'),
                              config=_GRAPH_CFG,
                              style={'marginTop': '12px'}),
                    html.Div([
                        *[html.Div([
                            html.Label(lbl, style=_CTRL_LABEL),
                            dcc.Input(id=cid, type='number', value=None, step=0.1,
                                      debounce=True, placeholder='auto',
                                      style={'width': '100%'}),
                        ], style={'flex': '1', 'minWidth': '110px', 'marginRight': '12px'})
                          for lbl, cid in (('PV cut start ΔRA (′)', 'cv-pv-ra0'),
                                           ('start ΔDec (′)', 'cv-pv-dec0'),
                                           ('end ΔRA (′)', 'cv-pv-ra1'),
                                           ('end ΔDec (′)', 'cv-pv-dec1'))],
                        html.Div([
                            html.Label('Cut width (′)', style=_CTRL_LABEL),
                            dcc.Input(id='cv-pv-width', type='number', value=0,
                                      min=0, max=NUM_INPUT_MAX, step=0.1, debounce=True,
                                      style={'width': '100%'}),
                        ], style={'flex': '1', 'minWidth': '100px', 'marginRight': '12px'}),
                        html.P('Straight cut between two map offsets (arcmin, as on the map '
                               'axes); offset 0 is the red dot. Drag the white line or its ends on '
                               'the map, or draw a new one with the line tool. A width > 0 '
                               'averages spectra '
                               'across the cut. Leave empty for a horizontal cut through the '
                               'map centre. The velocity axis follows the line-core window.',
                               style={'flex': '3', 'minWidth': '240px', 'margin': '0',
                                      'fontSize': '12px', 'opacity': '0.75'}),
                    ], className='kosma-panel',
                       style={'display': 'flex', 'alignItems': 'flex-end', 'flexWrap': 'wrap',
                              'padding': '10px 14px', 'marginTop': '12px'}),
                    dcc.Graph(id='plot-cv-pvcut',
                              figure=placeholder_fig('PV cut: load a cube'),
                              config={**_GRAPH_CFG, 'modeBarButtonsToAdd': ['drawline']},
                              style={'marginTop': '12px'}),
                    html.Div(id='cv-line-table', className='kosma-panel',
                             style={'padding': '14px 18px', 'marginTop': '12px',
                                    'maxHeight': '420px', 'overflowY': 'auto'}),
                ]),
                    ]),
                ]),
            ]),
        ]),

        # --- Page 10: observational map fit ---------------------------------
        dcc.Tab(label='Map fit', value='mapfit', style=_TAB_STYLE,
                selected_style=_TAB_SEL, children=[
            html.Div(style={'paddingTop': '10px'}, children=[
                html.P('Fit observational FITS intensity maps to the 3-D model line-intensity grid. '
                       'Requires a main grid and line intensities on the Load tab. The three fit axes are chosen '
                       'automatically from the varying parameters in the loaded grid '
                       '(density × FUV × ζ when all three vary; otherwise the first three '
                       'varying axes, e.g. density × mass × FUV for 4-token grids).',
                       style=_PAGE_INTRO),
                _doc_details('How the fit works: χ² minimum vs Bayesian grid posterior',
                             'map_fit_method.md', mathjax=True),
                html.Div([
                    html.Div([
                        html.Label('Intensity units', style=_CTRL_LABEL),
                        _choice(id='fit-idef', options=SIMLINE_MAPFIT_IDEF_OPTIONS,
                                       value=SIMLINE_DEFAULT_IDEF, **_RADIO),
                    ], style={'flex': '1.2', 'minWidth': '200px', 'marginRight': '12px'}),
                    html.Div([
                        html.Label('3-D grid size (nz \u00d7 ny \u00d7 nx)', style=_CTRL_LABEL),
                        html.Div([
                            dcc.Input(id='fit-nz', type='number',
                                      value=gf.DEFAULT_TARGET_SHAPE_3D[0],
                                      min=2, max=200, step=1,
                                      style={'width': '58px', 'padding': '7px 6px',
                                             'fontSize': '13px', 'border': '1px solid var(--border)',
                                             'borderRadius': '6px'}),
                            html.Span(' \u00d7 ', style={'margin': '0 4px', 'color': 'var(--text-muted)'}),
                            dcc.Input(id='fit-ny', type='number',
                                      value=gf.DEFAULT_TARGET_SHAPE_3D[1],
                                      min=2, max=200, step=1,
                                      style={'width': '58px', 'padding': '7px 6px',
                                             'fontSize': '13px', 'border': '1px solid var(--border)',
                                             'borderRadius': '6px'}),
                            html.Span(' \u00d7 ', style={'margin': '0 4px', 'color': 'var(--text-muted)'}),
                            dcc.Input(id='fit-nx', type='number',
                                      value=gf.DEFAULT_TARGET_SHAPE_3D[2],
                                      min=2, max=200, step=1,
                                      style={'width': '58px', 'padding': '7px 6px',
                                             'fontSize': '13px', 'border': '1px solid var(--border)',
                                             'borderRadius': '6px'}),
                        ]),
                    ], style={'flex': '1.1', 'minWidth': '200px', 'marginRight': '12px'}),
                    html.Div([
                        html.Label('Interpolation method', style=_CTRL_LABEL),
                        dcc.Dropdown(id='fit-method', options=INTERP_METHOD_OPTIONS,
                                     value=DEFAULT_INTERP_METHOD, clearable=False,
                                     style={'fontSize': '13px'}),
                    ], style={'flex': '1', 'minWidth': '120px', 'marginRight': '12px'}),
                    html.Div([
                        html.Label('Output directory', style=_CTRL_LABEL),
                        _path_browse_row(
                            'fit-output-dir', 'btn-browse-fit-output',
                            placeholder='./map_fit_output (default)',
                            browse_title='Open a folder window and pick where map-fit output is written',
                        ),
                    ], style={'flex': '2', 'minWidth': '220px'}),
                ], className='kosma-panel',
                style={'display': 'flex', 'alignItems': 'flex-end', 'flexWrap': 'wrap',
                       'padding': '10px 14px'}),
                html.Div([
                    html.Div([
                        html.Label('Line', style=_CTRL_LABEL),
                        html.Label('Observed map (FITS)', style=_CTRL_LABEL),
                        html.Label('Error: number or FITS (blank = 20 %)', style=_CTRL_LABEL),
                        html.Span(),
                    ], className='fit-line-row fit-line-head'),
                    html.Div(id='fit-line-rows', children=[_fit_line_row(0)]),
                    dcc.Store(id='fit-line-keys', data=[]),
                    html.Div([
                        html.Button('Add line', id='btn-fit-add-line', n_clicks=0,
                                    className='btn btn-ghost'),
                        html.Button('Add maps\u2026', id='btn-fit-add-maps', n_clicks=0,
                                    className='btn btn-ghost',
                                    title='Pick several observed FITS maps at once; '
                                          'each file becomes its own line row'),
                    ], style={'display': 'flex', 'gap': '6px', 'marginTop': '2px'}),
                    html.Div([
                        html.Label('Column density N_H map (optional, cm\u207b\u00b2): '
                                   'FITS or a number', style=_CTRL_LABEL),
                        _path_browse_row(
                            'fit-nh-map', 'btn-browse-fit-nh',
                            placeholder='Blank = no correction (fit line ratios); '
                                        'N_H = N(H) + 2 N(H\u2082), not N(H\u2082)',
                            browse_title='Open a file window and pick the N_H column-density map',
                        ),
                        html.Div('Divides every observed line map and error by N_H and every '
                                 'model intensity by its own clump N_H, as in KoSens. Ratios '
                                 'are unaffected.',
                                 style={'fontSize': '12px', 'color': 'var(--text-muted)',
                                        'marginTop': '4px'}),
                    ], style={'marginTop': '12px', 'maxWidth': '760px'}),
                ], className='kosma-panel', style={'padding': '10px 14px'}),
                html.Div([
                    html.Div([
                        html.Label('χ² analysis pixel (row, col)', style=_CTRL_LABEL),
                        html.Div([
                            dcc.Input(id='fit-chi2-i', type='number', value=98, min=0, max=NUM_INPUT_MAX, step=1,
                                      style={'width': '64px', 'padding': '7px 6px',
                                             'fontSize': '13px', 'border': '1px solid var(--border)',
                                             'borderRadius': '6px'}),
                            html.Span(', ', style={'margin': '0 4px'}),
                            dcc.Input(id='fit-chi2-j', type='number', value=48, min=0, max=NUM_INPUT_MAX, step=1,
                                      style={'width': '64px', 'padding': '7px 6px',
                                             'fontSize': '13px', 'border': '1px solid var(--border)',
                                             'borderRadius': '6px'}),
                        ]),
                    ], style={'flex': '1', 'minWidth': '160px', 'marginRight': '12px'}),
                    html.Div([
                        html.Label('Fit method', style=_CTRL_LABEL),
                        _choice(id='fit-mode', options=[
                            {'label': 'χ² minimum (best grid cell)', 'value': 'chi2'},
                            {'label': 'Bayesian grid posterior (median, 16–84 %)',
                             'value': 'bayes'},
                        ], value='chi2', style={'fontSize': '13px'}),
                    ], style={'flex': '1.4', 'minWidth': '220px', 'marginRight': '12px'},
                        title='χ² minimum: lowest-χ² grid cell. Bayesian: posterior '
                              'exp(−χ²/2) × log-uniform prior on the grid; reports the '
                              'median, σ maps and edge probability. Same errors in both. '
                              'See “How the fit works” above.'),
                    html.Div([
                        html.Label('Fit options', style=_CTRL_LABEL),
                        _choice(multi=True, 
                            id='fit-options',
                            options=[
                                {'label': ' create observed ratios', 'value': 'ratios'},
                                {'label': ' create model ratios', 'value': 'model_ratios'},
                                {'label': ' χ² analysis at pixel', 'value': 'chi2'},
                                {'label': ' uncertainty maps (slow)', 'value': 'unc'},
                                {'label': ' Δ (attenuation shift): refit with the '
                                          'attenuated overlay grid',
                                 'value': 'atten'},
                            ],
                            value=['ratios', 'model_ratios', 'chi2', 'atten'],
                            style={'fontSize': '13px'},
                        ),
                    ], style={'flex': '2', 'minWidth': '260px', 'marginRight': '12px'}),
                    html.Div([
                        html.Button('Run map fit', id='btn-run-map-fit', n_clicks=0,
                                    className='btn btn-success'),
                    ], style={'flex': '0', 'alignSelf': 'flex-end'}),
                ], className='kosma-panel',
                style={'display': 'flex', 'alignItems': 'flex-end', 'flexWrap': 'wrap',
                       'padding': '10px 14px'}),
                html.Div(id='fit-progress-wrap', className='probe-progress',
                         style={'display': 'none'}, children=[
                    html.Div(className='probe-progress-track', children=[
                        html.Div(id='fit-progress-fill', className='probe-progress-fill',
                                 style={'width': '0%'}),
                    ]),
                    html.Div(id='fit-progress-label',
                             className='kosma-muted probe-progress-label'),
                ]),
                dcc.Interval(id='fit-progress-interval', interval=400, disabled=True,
                             n_intervals=0),
                _advanced_details('Map annotations (circles, scale bar)', html.Div([
                    html.Div([
                        html.Label('Distance (pc)', style=_CTRL_LABEL),
                        dcc.Input(id='fit-ov-dist', type='number', min=0, max=NUM_INPUT_MAX, debounce=True,
                                  placeholder='e.g. 1400', style={'width': '110px'}),
                    ], style={**_CTRL_BOX, 'minWidth': '120px'}),
                    html.Div([
                        html.Label('Circle radii (pc, comma-separated)', style=_CTRL_LABEL),
                        dcc.Input(id='fit-ov-radii', type='text', debounce=True,
                                  placeholder='e.g. 0.5, 1', style={'width': '160px'}),
                    ], style={**_CTRL_BOX, 'minWidth': '170px'}),
                    html.Div([
                        html.Label('Scale bar (pc)', style=_CTRL_LABEL),
                        dcc.Input(id='fit-ov-scale', type='number', min=0, max=NUM_INPUT_MAX, debounce=True,
                                  style={'width': '90px'}),
                    ], style={**_CTRL_BOX, 'minWidth': '100px'}),
                    html.Div([
                        html.Label('Colour', style=_CTRL_LABEL),
                        dcc.Input(id='fit-ov-color', type='text', value='red', debounce=True,
                                  style={'width': '80px'}),
                    ], style={**_CTRL_BOX, 'minWidth': '90px'}),
                    html.Div('Circles of physical radius at the map centre and a scale bar '
                             'on every fitted map.',
                             style={'fontSize': '12px', 'opacity': 0.8, 'alignSelf': 'center'}),
                ], className='kosma-panel',
                   style={'display': 'flex', 'alignItems': 'flex-end', 'flexWrap': 'wrap',
                          'padding': '10px 18px', 'margin': '8px 0'})),
                html.Div(id='fit-available-lines',
                         style={'padding': '0 18px 8px', 'fontSize': '12px', 'color': 'var(--text-muted)'}),
                html.Div(id='fit-status', style={'padding': '0 18px 12px'}),
                dcc.Store(id='fit-state', data=0),
                dcc.Loading(type='circle', children=[
                    # Derived maps three per row: constant-CR fit, attenuated-CR fit,
                    # then χ² / dominant line / Δ. The narrow-column height
                    # comes from grid_fit._map_height.
                    html.Div([
                        dcc.Graph(id='plot-fit-x', figure=placeholder_fig('Run a fit'),
                                  config=_GRAPH_CFG, style={'width': '100%'}),
                        dcc.Graph(id='plot-fit-y', figure=placeholder_fig(),
                                  config=_GRAPH_CFG, style={'width': '100%'}),
                        dcc.Graph(id='plot-fit-z', figure=placeholder_fig(),
                                  config=_GRAPH_CFG, style={'width': '100%'}),
                        # Same parameters fitted with the attenuated-CR grids (row 2),
                        # on the constant-CR colour range; Δ below is log10(ζ_att/ζ).
                        dcc.Graph(id='plot-fit-atten-x', figure=placeholder_fig(),
                                  config=_GRAPH_CFG, style={'width': '100%'}),
                        dcc.Graph(id='plot-fit-atten-y', figure=placeholder_fig(),
                                  config=_GRAPH_CFG, style={'width': '100%'}),
                        dcc.Graph(id='plot-fit-atten-z', figure=placeholder_fig(),
                                  config=_GRAPH_CFG, style={'width': '100%'}),
                        dcc.Graph(id='plot-fit-chi2', figure=placeholder_fig(),
                                  config=_GRAPH_CFG, style={'width': '100%'}),
                        dcc.Graph(id='plot-fit-dominant', figure=placeholder_fig(),
                                  config=_GRAPH_CFG, style={'width': '100%'}),
                        dcc.Graph(id='plot-fit-delta-att', figure=placeholder_fig(
                                      'Load an attenuated line-intensity overlay and run a fit '
                                      'for the Δ map'),
                                  config=_GRAPH_CFG, style={'width': '100%'}),
                    ], className='fit-fig-grid'),
                    html.H4('Uncertainties', style={'padding': '0 18px', 'margin': '8px 0 4px',
                                                    'fontSize': '15px', 'color': 'var(--text)'}),
                    html.Div([
                        dcc.Graph(id='plot-fit-sigma-x', figure=placeholder_fig(),
                                  config=_GRAPH_CFG, style={'width': '100%'}),
                        dcc.Graph(id='plot-fit-sigma-y', figure=placeholder_fig(),
                                  config=_GRAPH_CFG, style={'width': '100%'}),
                        dcc.Graph(id='plot-fit-sigma-z', figure=placeholder_fig(),
                                  config=_GRAPH_CFG, style={'width': '100%'}),
                        dcc.Graph(id='plot-fit-edge', figure=placeholder_fig(),
                                  config=_GRAPH_CFG, style={'width': '100%'}),
                    ], className='fit-fig-grid'),
                    html.H4('Fitted parameter distributions', style={'padding': '0 18px',
                                                                    'margin': '8px 0 4px',
                                                                    'fontSize': '15px', 'color': 'var(--text)'}),
                    html.Div([
                        dcc.Graph(id='plot-fit-kde', figure=placeholder_fig(),
                                  config=_GRAPH_CFG, style={'width': '100%'}),
                    ], style={'padding': '0 18px', 'marginBottom': '12px'}),
                    html.H4('χ² analysis at pixel', style={'padding': '0 18px', 'margin': '8px 0 4px',
                                                           'fontSize': '15px', 'color': 'var(--text)'}),
                    html.P('Set row/column above and re-run the fit, or change the pixel after a fit '
                             'to refresh the detailed χ² plots.',
                           style={'padding': '0 18px', 'margin': '0 0 8px', 'fontSize': '12px',
                                  'color': 'var(--text-muted)'}),
                    # Single χ² plots three per row; the multi-panel corner and contour
                    # figures keep a full row so their panels stay readable.
                    html.Div([
                        dcc.Graph(id='plot-fit-chi2-pixel', figure=placeholder_fig(),
                                  config=_GRAPH_CFG, style={'width': '100%'}),
                        dcc.Graph(id='plot-fit-chi2-z', figure=placeholder_fig(),
                                  config=_GRAPH_CFG, style={'width': '100%'}),
                        dcc.Graph(id='plot-fit-chi2-bars', figure=placeholder_fig(),
                                  config=_GRAPH_CFG, style={'width': '100%'}),
                    ], className='fit-fig-grid'),
                    html.Div([
                        dcc.Graph(id='plot-fit-chi2-corner', figure=placeholder_fig(),
                                  config=_GRAPH_CFG, style={'width': '100%'}),
                    ], style={'padding': '0 18px', 'marginBottom': '12px'}),
                    html.Div([
                        dcc.Graph(id='plot-fit-species-contours', figure=placeholder_fig(),
                                  config=_GRAPH_CFG, style={'width': '100%'}),
                    ], style={'padding': '0 18px', 'marginBottom': '12px'}),
                    html.Div([
                        dcc.Graph(id='plot-fit-posterior', figure=placeholder_fig(),
                                  config=_GRAPH_CFG, style={'width': '100%'}),
                    ], style={'padding': '0 18px'}),
                ]),
            ]),
        ]),

        # --- Page 11: bug report -> prefilled GitHub issue ------------------
        dcc.Tab(label='Report a bug', value='bugreport', className='grp-help',
                style=_TAB_STYLE, selected_style=_TAB_SEL, children=[
            html.Div(className='kosma-panel', style={'padding': '16px', 'marginTop': '10px',
                                                      'maxWidth': '760px'}, children=[
                html.P(['Describe the problem below and press the button. A new GitHub issue opens in '
                        'your browser, already filled in. Review it there and click ',
                        html.B('Create'), ' (you need a GitHub account).'], style=_PAGE_INTRO),
                html.Label('Title', style={'fontWeight': '600', 'fontSize': '13px'}),
                dcc.Input(id='bug-title', type='text', className='kosma-input',
                          placeholder='e.g. Map fit crashes when a FITS map has NaN pixels',
                          style={'width': '100%', 'marginBottom': '12px'}),
                html.Label('What happened, and what did you expect?',
                           style={'fontWeight': '600', 'fontSize': '13px'}),
                dcc.Textarea(id='bug-body', className='kosma-input',
                             style={'width': '100%', 'height': '120px', 'marginBottom': '12px'}),
                html.Label('Steps to reproduce (page, files, settings)',
                           style={'fontWeight': '600', 'fontSize': '13px'}),
                dcc.Textarea(id='bug-steps', className='kosma-input',
                             placeholder='1. Load grid ...\n2. Open the Map fit page ...\n3. ...',
                             style={'width': '100%', 'height': '100px', 'marginBottom': '12px'}),
                html.P('Python, Dash and OS versions are added to the report automatically.',
                       className='kosma-muted', style={'fontSize': '12px'}),
                html.A('Open issue on GitHub', id='bug-submit', href=_bug_issue_url('', '', ''),
                       target='_blank', rel='noopener noreferrer', className='btn btn-primary'),
            ]),
        ]),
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


# --- Callbacks ----------------------------------------------------------------

# Outputs: status, controls style, then per-slider (max, marks, value, wrap-style),
# then species options + value.
_slider_outputs = []
for d in range(N_PARAMS):
    _slider_outputs += [
        Output(f'slider-{d}', 'max'),
        Output(f'slider-{d}', 'marks'),
        Output(f'slider-{d}', 'value'),
        Output({'role': 'slider-wrap', 'idx': d}, 'style'),
    ]

_slice_slider_outputs = []
for plane in SLICE_PLANES:
    pid = plane['id']
    _slice_slider_outputs += [
        Output(f'slice-slider-{pid}', 'max'),
        Output(f'slice-slider-{pid}', 'marks'),
        Output(f'slice-slider-{pid}', 'value'),
    ]

_slice_slider_inputs = [Input(f'slice-slider-{p["id"]}', 'value') for p in SLICE_PLANES]
_slice_label_outputs = [Output(f'slice-label-{p["id"]}', 'children') for p in SLICE_PLANES]
_contour_outputs = [Output(f'plot-contour-{p["id"]}', 'figure') for p in SLICE_PLANES]

_rgb_slice_slider_outputs = []
for plane in SLICE_PLANES:
    pid = plane['id']
    _rgb_slice_slider_outputs += [
        Output(f'rgb-slice-slider-{pid}', 'max'),
        Output(f'rgb-slice-slider-{pid}', 'marks'),
        Output(f'rgb-slice-slider-{pid}', 'value'),
    ]
_rgb_slice_slider_inputs = [Input(f'rgb-slice-slider-{p["id"]}', 'value') for p in SLICE_PLANES]
_rgb_slice_label_outputs = [Output(f'rgb-slice-label-{p["id"]}', 'children') for p in SLICE_PLANES]
_rgb_outputs = [Output(f'plot-rgb-{p["id"]}', 'figure') for p in SLICE_PLANES]
_rgb_panel_style_outputs = [Output(f'rgb-panel-{p["id"]}', 'style') for p in SLICE_PLANES]
_rgb_graph_style_outputs = [Output(f'plot-rgb-{p["id"]}', 'style') for p in SLICE_PLANES]

_int_slice_slider_outputs = []
for plane in SLICE_PLANES:
    pid = plane['id']
    _int_slice_slider_outputs += [
        Output(f'int-slice-slider-{pid}', 'max'),
        Output(f'int-slice-slider-{pid}', 'marks'),
        Output(f'int-slice-slider-{pid}', 'value'),
    ]

_int_slice_slider_inputs = [Input(f'int-slice-slider-{p["id"]}', 'value') for p in SLICE_PLANES]
_int_slice_label_outputs = [Output(f'int-slice-label-{p["id"]}', 'children') for p in SLICE_PLANES]
_int_contour_outputs = [Output(f'plot-int-contour-{p["id"]}', 'figure') for p in SLICE_PLANES]

_int_rgb_slice_slider_outputs = []
for plane in SLICE_PLANES:
    pid = plane['id']
    _int_rgb_slice_slider_outputs += [
        Output(f'int-rgb-slice-slider-{pid}', 'max'),
        Output(f'int-rgb-slice-slider-{pid}', 'marks'),
        Output(f'int-rgb-slice-slider-{pid}', 'value'),
    ]
_int_rgb_slice_slider_inputs = [
    Input(f'int-rgb-slice-slider-{p["id"]}', 'value') for p in SLICE_PLANES
]
_int_rgb_slice_label_outputs = [
    Output(f'int-rgb-slice-label-{p["id"]}', 'children') for p in SLICE_PLANES
]
_int_rgb_outputs = [Output(f'plot-int-rgb-{p["id"]}', 'figure') for p in SLICE_PLANES]
_int_rgb_panel_style_outputs = [Output(f'int-rgb-panel-{p["id"]}', 'style') for p in SLICE_PLANES]
_int_rgb_graph_style_outputs = [Output(f'plot-int-rgb-{p["id"]}', 'style') for p in SLICE_PLANES]

_int_spag_slice_slider_outputs = []
for plane in SLICE_PLANES:
    pid = plane['id']
    _int_spag_slice_slider_outputs += [
        Output(f'int-spag-slice-slider-{pid}', 'max'),
        Output(f'int-spag-slice-slider-{pid}', 'marks'),
        Output(f'int-spag-slice-slider-{pid}', 'value'),
    ]
_int_spag_slice_slider_inputs = [
    Input(f'int-spag-slice-slider-{p["id"]}', 'value') for p in SLICE_PLANES
]
_int_spag_slice_label_outputs = [
    Output(f'int-spag-slice-label-{p["id"]}', 'children') for p in SLICE_PLANES
]
_int_spag_outputs = [Output(f'plot-int-spag-{p["id"]}', 'figure') for p in SLICE_PLANES]
_int_spag_chi2_outputs = [Output(f'plot-int-spag-chi2-{p["id"]}', 'figure') for p in SLICE_PLANES]
_int_spag_panel_style_outputs = [Output(f'int-spag-panel-{p["id"]}', 'style') for p in SLICE_PLANES]
_int_spag_graph_style_outputs = [Output(f'plot-int-spag-{p["id"]}', 'style') for p in SLICE_PLANES]

_ie_slice_slider_outputs = []
for plane in SLICE_PLANES:
    pid = plane['id']
    _ie_slice_slider_outputs += [
        Output(f'ie-slice-slider-{pid}', 'max'),
        Output(f'ie-slice-slider-{pid}', 'marks'),
        Output(f'ie-slice-slider-{pid}', 'value'),
    ]

_ie_slice_slider_inputs = [Input(f'ie-slice-slider-{p["id"]}', 'value') for p in SLICE_PLANES]
_ie_slice_label_outputs = [Output(f'ie-slice-label-{p["id"]}', 'children') for p in SLICE_PLANES]
_ie_abund_outputs = [Output(f'plot-ie-abund-{p["id"]}', 'figure') for p in SLICE_PLANES]
_ie_int_outputs = [Output(f'plot-ie-int-{p["id"]}', 'figure') for p in SLICE_PLANES]
_ie_abund_wrap_outputs = [Output(f'ie-abund-wrap-{p["id"]}', 'style') for p in SLICE_PLANES]
_ie_int_wrap_outputs = [Output(f'ie-int-wrap-{p["id"]}', 'style') for p in SLICE_PLANES]


def _contour_quantity_options(species):
    opts = [{'label': lb, 'value': v} for v, lb in CONTOUR_DIAGNOSTICS]
    opts += [{'label': f'X({s})', 'value': f'species:{s}'} for s in species]
    return opts


def _contour_cdens_options(species):
    return [{'label': f'N({s})', 'value': f'cdens:{s}'}
            for s in species if tot_col_dens_hdf5_key(s) in state._field_map]


def _combined_contour_quantities(abund, cdens):
    """Abundance/diagnostic selection, then column densities (both may be empty)."""
    return _as_str_list(abund) + _as_str_list(cdens)


def _default_contour_quantity(species_idx):
    if 'CO' in species_idx:
        return CONTOUR_DEFAULT_QUANTITY
    if species_idx:
        return f'species:{next(iter(species_idx))}'
    return 'tgas'


def _species_dropdown_cfg(species, species_idx):
    sp_opts = [{'label': s, 'value': s} for s in species]
    defaults = [s for s in DEFAULT_CUSTOM if s in species_idx][:3]
    cq_opts = _contour_quantity_options(species)
    cq_val = _default_contour_quantity(species_idx)
    cd_opts = _contour_cdens_options(species)
    return (sp_opts, defaults, cq_opts, [cq_val] if cq_val else [],
            cd_opts, [], list(cq_opts), cq_val)


def _active_slice_plane_ids():
    planes = [p for p in active_slice_planes() if p.get('active')]
    return [p['id'] for p in planes] or [p['id'] for p in SLICE_PLANES]


def _extra_slice_caption(text):
    return html.Div(text, style={
        'fontSize': '12px', 'fontWeight': '600', 'opacity': 0.88,
        'margin': '12px 0 4px', 'textAlign': 'center',
    })


def _match_output_id():
    """Pattern-matching component id of the first Output of this callback."""
    out = dash.callback_context.outputs_list[0]
    if isinstance(out, list):
        out = out[0]
    return out['id']


def _ratio_pair_value(num, den):
    return f'{num}||{den}'


def _ratio_pair_parts(value):
    text = str(value or '')
    if '||' in text:
        num, den = text.split('||', 1)
        return num, den
    if '/' in text:
        return text.split('/', 1)
    return text, ''


def _species_from_contour_quantities(quantities):
    return [q.split(':', 1)[1] for q in _as_str_list(quantities)
            if str(q).startswith('species:')]


def _grid_ratio_dropdown(quantities, current=None):
    species = _species_from_contour_quantities(quantities)
    hint = ''
    if len(species) < 2:
        hint = ('Select at least two species in the quantity list to build '
                'abundance ratios.')
        return [], [], hint
    pairs = mfe.abundance_ratio_pairs(species)
    opts = [{'label': f'X({n})/X({d})', 'value': _ratio_pair_value(n, d)}
            for n, d in pairs]
    valid = {o['value'] for o in opts}
    kept = [v for v in _as_str_list(current) if v in valid]
    default = kept or ([opts[0]['value']] if opts else [])
    return opts, default, hint


def _intensity_line_key(species, tidx, idef):
    opts = _simline_transition_options(species, idef)
    try:
        raw = opts[int(tidx)].get('transition')
    except (TypeError, ValueError, IndexError, AttributeError):
        return None
    if not raw:
        return None
    return gf.spectroscopic_line_key(species, raw)


def _selected_line_lookup(species, transition, idef):
    lookup = {}
    for sp, tidx in _intensity_map_combos(species, transition, idef):
        key = _intensity_line_key(sp, tidx, idef)
        if key:
            lookup[key] = (sp, tidx)
    return lookup


def _int_ratio_dropdown(species, transition, idef, current=None):
    hint = ''
    species_list = _as_str_list(species)
    trans_list = _as_str_list(transition)
    if not species_list:
        hint = ('Select a species and at least two transitions, or two or more '
                'species, to build line-intensity ratios.')
        return [], [], hint
    if not trans_list:
        hint = ('Select at least one transition to build line-intensity ratios.')
        return [], [], hint
    if len(species_list) < 2 and len(trans_list) < 2:
        hint = ('Select at least two transitions of this species, or a second '
                'species, to build line-intensity ratios.')
        return [], [], hint
    lookup = _selected_line_lookup(species, transition, idef)
    pairs = mfe.transition_ratio_pairs(list(lookup))
    opts = [{'label': f'{n}/{d}', 'value': _ratio_pair_value(n, d)}
            for n, d in pairs]
    valid = {o['value'] for o in opts}
    kept = [v for v in _as_str_list(current) if v in valid]
    default = kept or ([opts[0]['value']] if opts else [])
    if lookup and not pairs:
        hint = ('No ratios for these lines (need parseable spectroscopic '
                'keys with distinct energy levels; inter-molecule pairs must '
                'differ in priority).')
    return opts, default, hint


def _divided_slice_grid(num_grid, den_grid):
    if num_grid is None or den_grid is None:
        return None
    x_phys, y_phys, zn, xdef, ydef = num_grid
    _, _, zd, _, _ = den_grid
    if zn.shape != zd.shape:
        return None
    z_ratio = mfe.divide_ratio_grids(zn, zd)
    return x_phys, y_phys, z_ratio, xdef, ydef


def _pattern_role(ident, role):
    out = dict(ident)
    out['role'] = role
    return out


def _extra_slice_key(ident):
    return (ident.get('qty'), ident.get('sp'), ident.get('tidx'),
            ident.get('pair'), ident.get('plane'))


def _saved_extra_slices(ids, values):
    saved = {}
    for ident, val in zip(ids or [], values or []):
        if ident:
            saved[_extra_slice_key(ident)] = val
    return saved


def _slice_seed_by_plane(slice_indices):
    return {
        p['id']: (slice_indices[i] if i < len(slice_indices) else 0)
        for i, p in enumerate(SLICE_PLANES)
    }


def _extra_panel_slice_idx(ident, seed_by_plane, saved):
    key = _extra_slice_key(ident)
    if key in saved:
        return saved[key]
    return seed_by_plane.get(ident.get('plane'), 0)


def _extra_slice_slider_props(plane_id, value=None):
    plane = _plane_by_slot(plane_id)
    if not state._grid or not plane.get('active') or not plane.get('slice'):
        return dict(min=0, max=1, step=1, value=0, marks={},
                    tooltip={'placement': 'top', 'always_visible': False})
    sdef = _param_def(plane['slice'])
    tokens = state._grid['axis_tokens'][plane['slice']]
    n = len(tokens)
    vmax = max(n - 1, 0)
    try:
        ival = int(value) if value is not None else n // 2
    except (TypeError, ValueError):
        ival = n // 2
    ival = min(max(ival, 0), vmax)
    return dict(
        min=0, max=vmax, step=1, value=ival,
        marks=build_marks(sdef, state._grid['axis_tokens']),
        tooltip={'placement': 'top', 'always_visible': False},
    )


def _extra_slice_graph_row(idents, full_width=False, figures=None, slice_indices=None,
                           slider_role='grid-extra-slider',
                           label_role='grid-extra-label',
                           fixed_role='grid-extra-fixed'):
    """One row of extra slice panels, each with its own third-axis slider."""
    wrap = _SLICE_PANELS_COL_STYLE if full_width else {
        **_SLICE_PANELS_ROW_STYLE, 'marginTop': '4px',
    }
    panel = _SLICE_PANEL_ROW_FULL if full_width else _SLICE_PANEL_ROW
    gstyle = _SLICE_GRAPH_STYLE_FULL if full_width else _SLICE_GRAPH_STYLE
    if not figures or len(figures) != len(idents):
        figures = [placeholder_fig() for _ in idents]
    if not slice_indices or len(slice_indices) != len(idents):
        slice_indices = [0] * len(idents)
    children = []
    for ident, fig, sl_idx in zip(idents, figures, slice_indices):
        props = _extra_slice_slider_props(ident['plane'], sl_idx)
        fixed, val, style = _slice_axis_ui(_plane_by_slot(ident['plane']), props['value'])
        children.append(html.Div([
            html.Div([
                html.Label(fixed, id=_pattern_role(ident, fixed_role),
                           style={**_CTRL_LABEL, 'fontSize': '12px'}),
                dcc.Slider(id=_pattern_role(ident, slider_role), **props),
                html.Div(val, id=_pattern_role(ident, label_role), style=style),
            ], style={'padding': '0 4px 8px'}),
            dcc.Graph(
                id=ident,
                figure=fig,
                config=_SLICE_GRAPH_CFG,
                style=gstyle,
            ),
        ], style=panel))
    return html.Div(children, style=wrap)


def _plain_quantity_caption(quantity):
    if str(quantity).startswith('species:'):
        return f'X({quantity.split(":", 1)[1]})'
    if str(quantity).startswith('cdens:'):
        return f'N({quantity.split(":", 1)[1]})'
    for key, label in CONTOUR_DIAGNOSTICS:
        if key == quantity:
            return (label.replace('<sub>', '').replace('</sub>', '')
                    .replace('<sup>', '').replace('</sup>', ''))
    return str(quantity)


def _intensity_combo_caption(species, tidx, idef):
    opts = _simline_transition_options(species, idef)
    try:
        tlabel = opts[int(tidx)]['label']
    except (IndexError, TypeError, ValueError, KeyError):
        tlabel = str(tidx)
    return f'{species}  —  {tlabel}'


def _grid_ratio_caption(pair_value):
    num, den = _ratio_pair_parts(pair_value)
    return f'X({num}) / X({den})'


def _int_ratio_caption(pair_value):
    num, den = _ratio_pair_parts(pair_value)
    return f'{num} / {den}'


def _slice_index_for_plane(plane_id, slice_indices):
    for i, p in enumerate(SLICE_PLANES):
        if p['id'] == plane_id and i < len(slice_indices):
            return slice_indices[i]
    return 0


def _grid_contour_extra_figures(idents, zscale, shift_dir, shift_rtol,
                                interp_ny, interp_nx, interp_x_lim, interp_y_lim,
                                interp_method, interp_clip, plot_theme, grid_colorscale,
                                slice_indices):
    """Figures for dynamically created extra grid-slice graphs.

    Species that share a plane and slice index are filled in one grid walk.
    """
    theme = _parse_plot_theme(plot_theme)
    if not idents:
        return []
    if not state._grid:
        return [placeholder_fig('Load a grid directory', theme=theme)] * len(idents)
    colorscale = _parse_grid_colorscale(grid_colorscale)
    icfg = _interp_config(interp_ny, interp_nx, interp_x_lim, interp_y_lim,
                          interp_method, interp_clip)
    per_ident = len(slice_indices) == len(idents)
    groups = {}
    for i, ident in enumerate(idents):
        sl_idx = slice_indices[i] if per_ident else _slice_index_for_plane(
            ident['plane'], slice_indices)
        groups.setdefault((ident['plane'], sl_idx), []).append((i, ident))

    figs = [None] * len(idents)
    for (plane_id, sl_idx), items in groups.items():
        plane = _plane_by_slot(plane_id)
        if not plane.get('active'):
            pfig = placeholder_fig(theme=theme)
            for i, _ident in items:
                figs[i] = pfig
            continue
        slice_token = _slice_token_from_index(plane, sl_idx)
        qtys = [ident['qty'] for _, ident in items]
        grids = build_slice_grids_for_quantities(
            plane, slice_token, qtys, interp_config=icfg)
        ov_grids = {}
        if state._overlay:
            ov_grids = build_slice_grids_for_quantities(
                plane, slice_token, qtys, interp_config=icfg, overlay=True)
        for i, ident in items:
            grid = grids.get(ident['qty'])
            figs[i] = fig_contour_plane(
                plane, sl_idx, ident['qty'], zscale or 'log',
                shift_rtol=_parse_shift_rtol(shift_rtol),
                shift_scan_direction=_parse_shift_scan_direction(shift_dir),
                interp_config=icfg, colorscale=colorscale, theme=theme,
                slice_grid=grid, overlay_grid=ov_grids.get(ident['qty']),
                show_lines=False,
            )
    return figs


def fig_ice_composition(plane, slice_idx, theme):
    """Ice composition of one slice plane: dominant-ice map + slice-mean shares.

    Uses native grid points (no interpolation: the dominant species is
    categorical). Fractions f_i = X_i / Σ_J X_J from ``ice_composition``.
    """
    if not plane.get('active'):
        return None
    ices = ic.ice_species(state._grid.get('species', []))
    token = _slice_token_from_index(plane, slice_idx)
    grids = build_slice_grids_for_quantities(plane, token, [f'species:{s}' for s in ices])
    if not grids or any(g is None for g in grids.values()):
        return None
    xp, yp, _z, xdef, ydef = next(iter(grids.values()))
    names, frac, _total = ic.ice_fractions({s: grids[f'species:{s}'][2] for s in ices})
    mean = ic.slice_mean_fractions(frac)
    if not np.any(np.isfinite(mean)):
        return None
    t = _theme_colors(theme)
    order = np.argsort(-np.nan_to_num(mean, nan=-1.0))
    dom = ic.dominant_ice(frac)
    dom_set = [i for i in order if np.any(dom == i)]
    color = {i: _DISTINCT_PALETTE[k % len(_DISTINCT_PALETTE)] for k, i in enumerate(dom_set)}
    sdef = _param_def(plane['slice'])
    unit = f' {sdef["unit"]}' if sdef['unit'] else ''
    where = f'{_plane_title_plain(plane["x"], plane["y"])} · {sdef["name"]} = ' \
            f'{_param_token_disp(sdef, token)}{unit}'

    # Dominant-ice map: z = position in dom_set, discrete colour per species.
    pos = {i: k for k, i in enumerate(dom_set)}
    zc = np.vectorize(lambda i: pos.get(i, np.nan), otypes=[float])(dom)
    top3 = np.argsort(-np.nan_to_num(frac, nan=-1.0), axis=0)[:3]
    hover = np.empty(dom.shape, dtype=object)
    for iy, ix in np.ndindex(dom.shape):
        hover[iy, ix] = '<br>'.join(
            f'{names[j]}: {100 * frac[j, iy, ix]:.3g}%' for j in top3[:, iy, ix]
        ) if dom[iy, ix] >= 0 else 'no model'
    n_c = max(len(dom_set), 1)
    cscale = []
    for k, i in enumerate(dom_set):
        cscale += [[k / n_c, color[i]], [(k + 1) / n_c, color[i]]]
    fmap = go.Figure(go.Heatmap(
        x=_axis_plot_coords(xp, xdef), y=_axis_plot_coords(yp, ydef), z=zc,
        zmin=-0.5, zmax=n_c - 0.5, colorscale=cscale or [[0, t['grid']], [1, t['grid']]],
        showscale=False, text=np.vectorize(
            lambda i: names[i] if i >= 0 else '', otypes=[object])(dom),
        texttemplate='%{text}', textfont=dict(size=10, color='white'),
        customdata=hover, hovertemplate='%{customdata}<extra></extra>', xgap=1, ygap=1,
    ))
    fmap.update_layout(**_base_layout(theme))
    fmap.update_layout(height=420, margin=dict(l=70, r=20, t=70, b=54))
    fmap.update_xaxes(**_axis_style(theme), title_text=_axis_label_contour(xdef),
                      title_font=ps.axis_title_font(t['font']))
    fmap.update_yaxes(**_axis_style(theme), title_text=_axis_label_contour(ydef),
                      title_font=ps.axis_title_font(t['font']))
    _apply_title_box(fmap, f'Dominant ice · {where}', theme)

    # Slice-mean share of every ice species, largest on top (log x keeps traces visible).
    keep = [i for i in order if np.isfinite(mean[i]) and mean[i] > 0]
    fbar = go.Figure(go.Bar(
        y=[names[i] for i in keep], x=[mean[i] for i in keep], orientation='h',
        marker_color=[color.get(i, t['axis_line']) for i in keep],
        text=[f'{100 * mean[i]:.3g}%' for i in keep], textposition='outside',
        cliponaxis=False, hovertemplate='%{y}: %{x:.3e}<extra></extra>',
    ))
    fbar.update_layout(**_base_layout(theme))
    fbar.update_layout(height=max(420, 17 * len(keep) + 130),
                       margin=dict(l=90, r=60, t=70, b=54))
    fbar.update_xaxes(**_axis_style(theme), type='log',
                      title_text='mean f = X<sub>i</sub> / Σ X<sub>ice</sub>',
                      title_font=ps.axis_title_font(t['font']))
    fbar.update_yaxes(**_axis_style(theme), autorange='reversed', dtick=1)
    _apply_title_box(fbar, f'Ice share (slice mean) · {where}', theme)
    return fmap, fbar


def _int_contour_extra_figures(idents, idef, zscale, shift_dir, shift_rtol,
                               interp_ny, interp_nx, interp_x_lim, interp_y_lim,
                               interp_method, interp_clip, obs_boundary, extra_contours,
                               extra_contour_color, plot_theme, grid_colorscale,
                               slider_values, slice_indices):
    """Figures for dynamically created extra intensity-slice graphs."""
    theme = _parse_plot_theme(plot_theme)
    if not idents:
        return []
    if not state._grid or not state._simline:
        p = placeholder_fig('Load grids and line intensities', theme=theme)
        return [p] * len(idents)
    colorscale = _parse_grid_colorscale(grid_colorscale)
    icfg = _interp_config(interp_ny, interp_nx, interp_x_lim, interp_y_lim,
                          interp_method, interp_clip)
    line_contours = _build_intensity_line_contours(
        idef or SIMLINE_DEFAULT_IDEF, zscale or 'log',
        bool(obs_boundary and 'show' in obs_boundary),
        extra_contours, extra_contour_color,
    )
    figs = []
    per_ident = len(slice_indices) == len(idents)
    for i, ident in enumerate(idents):
        try:
            tidx = int(ident['tidx'])
        except (TypeError, ValueError):
            tidx = 0
        sl_idx = slice_indices[i] if per_ident else _slice_index_for_plane(
            ident['plane'], slice_indices)
        plane = _plane_by_slot(ident['plane'])
        figs.append(fig_intensity_contour_plane(
            plane, sl_idx, ident['sp'], idef or SIMLINE_DEFAULT_IDEF, tidx, zscale or 'log',
            shift_rtol=_parse_shift_rtol(shift_rtol),
            shift_scan_direction=_parse_shift_scan_direction(shift_dir),
            interp_config=icfg, colorscale=colorscale, theme=theme,
            slider_values=slider_values, line_contours=line_contours,
        ))
    return figs


def _grid_ratio_figures(idents, zscale, shift_dir, shift_rtol,
                        interp_ny, interp_nx, interp_x_lim, interp_y_lim,
                        interp_method, interp_clip, plot_theme, grid_colorscale,
                        slice_indices):
    """KoSens abundance-ratio contour figures for extra ratio rows."""
    theme = _parse_plot_theme(plot_theme)
    if not idents:
        return []
    if not state._grid:
        return [placeholder_fig('Load a grid directory', theme=theme)] * len(idents)
    colorscale = _parse_grid_colorscale(grid_colorscale)
    icfg = _interp_config(interp_ny, interp_nx, interp_x_lim, interp_y_lim,
                          interp_method, interp_clip)
    per_ident = len(slice_indices) == len(idents)
    groups = {}
    for i, ident in enumerate(idents):
        sl_idx = slice_indices[i] if per_ident else _slice_index_for_plane(
            ident['plane'], slice_indices)
        groups.setdefault((ident['plane'], sl_idx), []).append((i, ident))

    figs = [None] * len(idents)
    for (plane_id, sl_idx), items in groups.items():
        plane = _plane_by_slot(plane_id)
        if not plane.get('active'):
            pfig = placeholder_fig(theme=theme)
            for i, _ident in items:
                figs[i] = pfig
            continue
        species = []
        for _i, ident in items:
            num, den = _ratio_pair_parts(ident['pair'])
            species.extend([num, den])
        qtys = [f'species:{s}' for s in dict.fromkeys(species) if s]
        slice_token = _slice_token_from_index(plane, sl_idx)
        grids = build_slice_grids_for_quantities(
            plane, slice_token, qtys, interp_config=icfg)
        ov_grids = {}
        if state._overlay:
            ov_grids = build_slice_grids_for_quantities(
                plane, slice_token, qtys, interp_config=icfg, overlay=True)
        for i, ident in items:
            num, den = _ratio_pair_parts(ident['pair'])
            label = f'X({num})/X({den})'
            grid = _divided_slice_grid(grids.get(f'species:{num}'),
                                       grids.get(f'species:{den}'))
            ov = _divided_slice_grid(ov_grids.get(f'species:{num}'),
                                     ov_grids.get(f'species:{den}')) if ov_grids else None
            figs[i] = fig_contour_plane(
                plane, sl_idx, label, zscale or 'log',
                shift_rtol=_parse_shift_rtol(shift_rtol),
                shift_scan_direction=_parse_shift_scan_direction(shift_dir),
                interp_config=icfg, colorscale=colorscale, theme=theme,
                slice_grid=grid, overlay_grid=ov, show_lines=False,
            )
    return figs


def _int_ratio_figures(idents, idef, zscale, shift_dir, shift_rtol,
                       interp_ny, interp_nx, interp_x_lim, interp_y_lim,
                       interp_method, interp_clip, plot_theme, grid_colorscale,
                       slider_values, slice_indices, species_value, transition_value):
    """KoSens line-intensity ratio contour figures."""
    theme = _parse_plot_theme(plot_theme)
    if not idents:
        return []
    if not state._grid or not state._simline:
        p = placeholder_fig('Load grids and line intensities', theme=theme)
        return [p] * len(idents)
    colorscale = _parse_grid_colorscale(grid_colorscale)
    icfg = _interp_config(interp_ny, interp_nx, interp_x_lim, interp_y_lim,
                          interp_method, interp_clip)
    lookup = _selected_line_lookup(species_value, transition_value, idef)
    per_ident = len(slice_indices) == len(idents)
    groups = {}
    for i, ident in enumerate(idents):
        sl_idx = slice_indices[i] if per_ident else _slice_index_for_plane(
            ident['plane'], slice_indices)
        groups.setdefault((ident['plane'], sl_idx), []).append((i, ident))

    figs = [None] * len(idents)
    for (plane_id, sl_idx), items in groups.items():
        plane = _plane_by_slot(plane_id)
        if not plane.get('active'):
            pfig = placeholder_fig(theme=theme)
            for i, _ident in items:
                figs[i] = pfig
            continue
        needed = {}
        for _i, ident in items:
            num, den = _ratio_pair_parts(ident['pair'])
            for key in (num, den):
                combo = lookup.get(key)
                if combo:
                    needed[key] = combo
        line_grids = {}
        ov_line_grids = {}
        for key, (sp, tidx) in needed.items():
            line_grids[key] = build_intensity_slice_grid(
                plane, _slice_token_from_index(plane, sl_idx),
                sp, idef or SIMLINE_DEFAULT_IDEF, tidx,
                interp_config=icfg, slider_values=slider_values)
            if state._simline_overlay:
                ov_line_grids[key] = build_intensity_slice_grid(
                    plane, _slice_token_from_index(plane, sl_idx),
                    sp, idef or SIMLINE_DEFAULT_IDEF, tidx, overlay=True,
                    interp_config=icfg, slider_values=slider_values)
        for i, ident in items:
            num, den = _ratio_pair_parts(ident['pair'])
            label = f'{num}/{den}'
            grid = _divided_slice_grid(line_grids.get(num), line_grids.get(den))
            ov = _divided_slice_grid(ov_line_grids.get(num), ov_line_grids.get(den)
                                     ) if ov_line_grids else None
            figs[i] = fig_contour_plane(
                plane, sl_idx, label, zscale or 'log',
                shift_rtol=_parse_shift_rtol(shift_rtol),
                shift_scan_direction=_parse_shift_scan_direction(shift_dir),
                interp_config=icfg, colorscale=colorscale, theme=theme,
                slice_grid=grid, overlay_grid=ov, show_lines=False,
            )
    return figs


def _slider_wrap_styles():
    hidden = {'display': 'none', 'flex': '1 1 240px', 'minWidth': '210px',
              'marginRight': '24px', 'marginBottom': '8px'}
    shown = {**hidden, 'display': 'block'}
    return hidden, shown


def _ui_slider_config(axis_tokens):
    """Build Dash slider outputs from an ``axis_tokens`` dict."""
    hidden, shown = _slider_wrap_styles()
    slider_cfg = []
    for d, p in enumerate(PARAM_DEFS):
        tokens = axis_tokens[p['key']]
        n = len(tokens)
        varies = n > 1
        marks = build_marks(p, axis_tokens)
        value = n // 2
        slider_cfg += [max(n - 1, 0), marks, value, (shown if varies else hidden)]

    slice_cfg = []
    for plane in active_slice_planes():
        if plane.get('active') and plane.get('slice'):
            sdef = _param_def(plane['slice'])
            tokens = axis_tokens[plane['slice']]
            n = len(tokens)
            slice_cfg += [max(n - 1, 0), build_marks(sdef, axis_tokens), n // 2]
        else:
            slice_cfg += [1, {}, 0]
    return slider_cfg, slice_cfg, hidden


def _empty_param_slider_ui(hidden):
    empty = []
    for _ in range(N_PARAMS):
        empty += [1, {}, 0, hidden]
    return empty


def _empty_slice_slider_ui():
    empty = []
    for _ in SLICE_PLANES:
        empty += [1, {}, 0]
    return empty


def _interleave_slice_tab_cfgs(slice_cfg, n_tabs=6):
    """Match ``_grid_sync_outputs``: per plane, one (max, marks, value) block per tab.

    Tabs: contour slice, intensity slice, IE slice, grid RGB, intensity RGB,
    intensity spaghetti.
    ``handle_load`` uses grouped outputs (all of tab A, then B, …), so it can
    pass ``slice_cfg`` six times.  SIMLINE bootstrap uses interleaved outputs.
    """
    out = []
    for i in range(len(SLICE_PLANES)):
        plane = slice_cfg[i * 3:(i + 1) * 3]
        out += plane * n_tabs
    return out


_grid_sync_outputs = [Output('grid-loaded', 'data', allow_duplicate=True)]
for d in range(N_PARAMS):
    _grid_sync_outputs += [
        Output(f'slider-{d}', 'max', allow_duplicate=True),
        Output(f'slider-{d}', 'marks', allow_duplicate=True),
        Output(f'slider-{d}', 'value', allow_duplicate=True),
        Output({'role': 'slider-wrap', 'idx': d}, 'style', allow_duplicate=True),
    ]
for plane in SLICE_PLANES:
    pid = plane['id']
    _grid_sync_outputs += [
        Output(f'slice-slider-{pid}', 'max', allow_duplicate=True),
        Output(f'slice-slider-{pid}', 'marks', allow_duplicate=True),
        Output(f'slice-slider-{pid}', 'value', allow_duplicate=True),
        Output(f'int-slice-slider-{pid}', 'max', allow_duplicate=True),
        Output(f'int-slice-slider-{pid}', 'marks', allow_duplicate=True),
        Output(f'int-slice-slider-{pid}', 'value', allow_duplicate=True),
        Output(f'ie-slice-slider-{pid}', 'max', allow_duplicate=True),
        Output(f'ie-slice-slider-{pid}', 'marks', allow_duplicate=True),
        Output(f'ie-slice-slider-{pid}', 'value', allow_duplicate=True),
        Output(f'rgb-slice-slider-{pid}', 'max', allow_duplicate=True),
        Output(f'rgb-slice-slider-{pid}', 'marks', allow_duplicate=True),
        Output(f'rgb-slice-slider-{pid}', 'value', allow_duplicate=True),
        Output(f'int-rgb-slice-slider-{pid}', 'max', allow_duplicate=True),
        Output(f'int-rgb-slice-slider-{pid}', 'marks', allow_duplicate=True),
        Output(f'int-rgb-slice-slider-{pid}', 'value', allow_duplicate=True),
        Output(f'int-spag-slice-slider-{pid}', 'max', allow_duplicate=True),
        Output(f'int-spag-slice-slider-{pid}', 'marks', allow_duplicate=True),
        Output(f'int-spag-slice-slider-{pid}', 'value', allow_duplicate=True),
    ]
_grid_sync_outputs += [
    Output('species-selector', 'options', allow_duplicate=True),
    Output('species-selector', 'value', allow_duplicate=True),
    Output('contour-quantity', 'options', allow_duplicate=True),
    Output('contour-quantity', 'value', allow_duplicate=True),
    Output('contour-cdens', 'options', allow_duplicate=True),
    Output('contour-cdens', 'value', allow_duplicate=True),
    Output('ie-quantity', 'options', allow_duplicate=True),
    Output('ie-quantity', 'value', allow_duplicate=True),
]
_N_GRID_SYNC = len(_grid_sync_outputs)


def _empty_grid_sync(loaded=False):
    hidden, _ = _slider_wrap_styles()
    empty = _empty_param_slider_ui(hidden)
    empty_slice = _empty_slice_slider_ui()
    empty_dropdowns = [[], [], [], [], [], [], [], None]
    return ([loaded] + empty + _interleave_slice_tab_cfgs(empty_slice)
            + empty_dropdowns)


def _grid_sync_from_axis_tokens(axis_tokens):
    slider_cfg, slice_cfg, _ = _ui_slider_config(axis_tokens)
    species = state._grid.get('species', [])
    species_idx = state._grid.get('species_idx', {})
    sp_opts, defaults, cq_opts, cq_val, cd_opts, cd_val, ie_cq_opts, ie_cq_val = _species_dropdown_cfg(
        species, species_idx)
    return ([True] + slider_cfg + _interleave_slice_tab_cfgs(slice_cfg)
            + [sp_opts, defaults, cq_opts, cq_val, cd_opts, cd_val, ie_cq_opts, ie_cq_val])


@app.callback(
    [Output(spec['input'], 'value') for spec in _PATH_BROWSE],
    [Input(spec['button'], 'n_clicks') for spec in _PATH_BROWSE],
    [State(spec['input'], 'value') for spec in _PATH_BROWSE],
    prevent_initial_call=True,
)
def handle_path_browse(*args):
    """Open a native file or folder window and fill the matching path field."""
    n = len(_PATH_BROWSE)
    trig = getattr(dash.callback_context, 'triggered_id', None)
    idx = next((i for i, spec in enumerate(_PATH_BROWSE)
                if spec['button'] == trig), None)
    if idx is None:
        raise PreventUpdate
    spec = _PATH_BROWSE[idx]
    current = args[n + idx]
    if spec.get('mode') == 'directory':
        picked = _native_pick_folder(spec['title'], current)
    else:
        picked = _native_pick_file(spec['title'], current, spec.get('filetypes'))
    if not picked:
        raise PreventUpdate
    path = _resolve_browse_path(picked, spec.get('keep', 'folder'))
    if not path:
        raise PreventUpdate
    out = [dash.no_update] * n
    out[idx] = path
    return out


@app.callback(
    [Output('load-status', 'children'),
     Output('grid-loaded', 'data')]
    + _slider_outputs
    + _slice_slider_outputs
    + _int_slice_slider_outputs
    + _ie_slice_slider_outputs
    + _rgb_slice_slider_outputs
    + _int_rgb_slice_slider_outputs
    + _int_spag_slice_slider_outputs
    + [Output('species-selector', 'options'),
       Output('species-selector', 'value'),
       Output('contour-quantity', 'options'),
       Output('contour-quantity', 'value'),
       Output('contour-cdens', 'options'),
       Output('contour-cdens', 'value'),
       Output('ie-quantity', 'options'),
       Output('ie-quantity', 'value'),
       Output('simline-state', 'data', allow_duplicate=True),
       Output('int-species', 'options', allow_duplicate=True),
       Output('int-species', 'value', allow_duplicate=True),
       Output('ie-int-species', 'options', allow_duplicate=True),
       Output('ie-int-species', 'value', allow_duplicate=True),
       Output('sp-species', 'options', allow_duplicate=True),
       Output('sp-species', 'value', allow_duplicate=True),
       Output('hdf5-angle', 'options', allow_duplicate=True),
       Output('hdf5-angle', 'value', allow_duplicate=True),
       Output('hdf5-angle-wrap', 'style', allow_duplicate=True),
       Output('int-idef', 'value', allow_duplicate=True),
       Output('ie-int-idef', 'value', allow_duplicate=True)],
    Input('btn-load', 'n_clicks'),
    Input('btn-clear-grid', 'n_clicks'),
    State('dir-input', 'value'),
    State('recursive-check', 'value'),
    State('simline-state', 'data'),
    State('int-species', 'value'),
    State('ie-int-species', 'value'),
    State('sp-species', 'value'),
    prevent_initial_call=True,
)
def handle_load(n_clicks, n_clear, directory, recursive, simline_state,
                cur_species, cur_ie_species, cur_sp_species):
    hidden, shown = _slider_wrap_styles()
    empty_slice = _empty_slice_slider_ui()

    if dash.callback_context.triggered_id == 'btn-clear-grid':
        clear_main_grid()
        simline_ui = [dash.no_update] * 12
        if state._simline.get('from_hdf5'):
            # Intensities read from the cleared HDF5 files go with it.
            clear_simline()
            simline_ui = ([(simline_state or 0) + 1]
                          + _simline_species_ui([], cur_species, cur_ie_species,
                                                cur_sp_species)
                          + _hdf5_angle_ui())
        msg = 'HDF5 grid cleared.'
        # A standalone chemistry or line grid still defines the sliders.
        if bootstrap_grid_from_chem() or bootstrap_grid_from_simline():
            msg += '  Parameter axes now come from the loaded chemistry / line grid.'
            slider_cfg, slice_cfg, _ = _ui_slider_config(state._grid['axis_tokens'])
            dropdowns = list(_species_dropdown_cfg(state._grid['species'],
                                                   state._grid['species_idx']))
            return ([html.Span(msg, style={'color': 'var(--text-muted)'}), True]
                    + slider_cfg + slice_cfg * 6 + dropdowns + simline_ui)
        return ([html.Span(msg, style={'color': 'var(--text-muted)'}), False]
                + _empty_param_slider_ui(hidden) + empty_slice * 6
                + [[], [], [], [], [], [], [], None] + simline_ui)

    try:
        grid = scan_directory(directory or '', recursive=bool(recursive))
    except Exception as exc:
        err = html.Span(f'\u2717  {exc}', style={'color': '#d62728', 'fontWeight': '600'})
        empty = _empty_param_slider_ui(hidden)
        return ([err, False] + empty + empty_slice * 6
                + [[], [], [], [], [], [], [], None] + [dash.no_update] * 12)

    slider_cfg, slice_cfg, _ = _ui_slider_config(grid['axis_tokens'])
    sp_opts, defaults, cq_opts, cq_val, cd_opts, cd_val, ie_cq_opts, ie_cq_val = _species_dropdown_cfg(
        grid['species'], grid['species_idx'])

    cube = ' \u00D7 '.join(
        f'{len(grid["axis_tokens"][p["key"]])} {p["name"].split()[0]}'
        for p in PARAM_DEFS if len(grid['axis_tokens'][p['key']]) > 1
    ) or 'single model'

    note = _scan_status_note(grid.get('n_from_hdf5', 0), grid.get('n_skipped', 0))
    cfg_note = ''
    if state._model_config_summary and not state._model_config_summary.get('error'):
        cfg_note = f'   \u2014   {state._model_config_summary["n_configs"]} JSON configs'
    int_note = ''
    if state._simline.get('from_hdf5'):
        int_note = (f'   \u2014   intensities for {len(state._simline["species"])} '
                    'species from HDF5')
        if state._simline.get('angles'):
            int_note += f' (viewing angles {", ".join(state._simline["angles"])}\u00B0)'
    status = html.Span([
        html.Span('Loaded', className='status-chip ok'),
        html.Code(grid['directory'], style={'marginLeft': '8px'}),
        html.Span(f'  {grid["n_files"]} models  —  grid: {cube}{note}{cfg_note}{int_note}',
                  className='kosma-muted',
                  style={'marginLeft': '10px'}),
    ])

    if state._simline.get('from_hdf5'):
        simline_ui = [(simline_state or 0) + 1] + _simline_species_ui(
            state._simline['species'], cur_species, cur_ie_species, cur_sp_species)
        simline_ui += _hdf5_angle_ui()
    else:
        simline_ui = [dash.no_update] * 12
    return ([status, True] + slider_cfg + slice_cfg * 6
            + [sp_opts, defaults, cq_opts, cq_val, cd_opts, cd_val, ie_cq_opts, ie_cq_val]
            + simline_ui)


@app.callback(
    Output('bug-submit', 'href'),
    Input('bug-title', 'value'),
    Input('bug-body', 'value'),
    Input('bug-steps', 'value'),
)
def update_bug_link(title, body, steps):
    return _bug_issue_url(title, body, steps)


app.clientside_callback(
    """
    function(tab, loaded) {
        if (!loaded || tab === 'load') {
            return {'display': 'none'};
        }
        return {'display': 'block'};
    }
    """,
    Output('controls-wrap', 'style'),
    Input('main-tabs', 'value'),
    Input('grid-loaded', 'data'),
)


@app.callback(
    Output('update-badge', 'children'),
    Input('update-badge', 'id'),
)
def show_update_badge(_):
    """Header badge when GitHub has a newer PRISMA release (checked once per run)."""
    rel = uc.check_for_update()
    if rel is None:
        return None
    return html.Details(className='app-update', children=[
        html.Summary(f'Update {rel["tag_name"]}'),
        html.Div(className='app-update-panel', children=[
            html.P(f'PRISMA {rel["tag_name"]} is available (you have '
                   f'v{uc.__version__}). In the PRISMA folder run:'),
            html.Pre('git pull\npython -m pip install --upgrade -r requirements.txt'),
            html.P('then restart PRISMA.'),
            html.A("What's new", href=rel['html_url'], target='_blank'),
        ]),
    ])


@app.callback(
    Output('app-root', 'style'),
    Output('app-root', 'className'),
    Output('app-header', 'style'),
    Output('controls-sliders-wrap', 'style'),
    Output('controls-axis-wrap', 'style'),
    Output('model-info', 'style'),
    Output('main-tabs', 'colors'),
    Input('plot-theme', 'value'),
    Input('grid-loaded', 'data'),
    Input('simline-state', 'data'),
)
def apply_plot_theme(theme, loaded, _simline_state):
    t = _theme_colors(theme)
    name = _parse_plot_theme(theme)
    root = {
        'fontFamily': UI_FONT, 'maxWidth': APP_MAX_WIDTH,
        'margin': '0 auto', 'padding': '12px 24px 28px',
        'backgroundColor': t['page_bg'], 'color': t['font'],
        'minHeight': '100vh',
    }
    header = {
        'display': 'flex', 'alignItems': 'center',
        'justifyContent': 'space-between', 'gap': '24px',
        'padding': '12px 16px', 'marginBottom': '12px',
        'borderRadius': '10px',
    }
    sliders = {
        'display': 'flex', 'flexWrap': 'wrap', 'alignItems': 'flex-start',
        'padding': '12px 16px', 'marginTop': '4px',
        'color': t['font'],
    }
    if loaded and state._grid and state._grid.get('simline_only'):
        axis = {'display': 'none'}
    else:
        axis = {
            'display': 'flex', 'alignItems': 'flex-start',
            'padding': '12px 16px', 'marginTop': '8px',
            'color': t['font'],
        }
    info = {
        'display': 'flex', 'flexWrap': 'wrap', 'gap': '8px', 'alignItems': 'center',
        'padding': '8px 16px',
        'marginTop': '8px', 'marginBottom': '4px', 'fontSize': '13px', 'color': t['font'],
    }
    tab_colors = {
        'border': t['tab_border'],
        'primary': t['accent'],
        'background': t['tab_bg'],
    }
    return root, f'theme-{name}', header, sliders, axis, info, tab_colors


# Per-slider value labels + model info bar.
_label_outputs = [Output(f'slabel-{d}', 'children') for d in range(N_PARAMS)]
_slider_value_inputs = [Input(f'slider-{d}', 'value') for d in range(N_PARAMS)]


@app.callback(
    Output('model-setup-panel', 'children'),
    Input('grid-loaded', 'data'),
    _slider_value_inputs,
)
def update_model_setup_panel(loaded, *slider_values):
    if not loaded or not state._grid:
        return mc.build_model_setup_panel(None)
    tokens = _tokens_from_values(list(slider_values))
    return mc.build_model_setup_panel(state._model_config_summary, tokens)


@app.callback(
    _label_outputs + [Output('model-info', 'children')],
    _slider_value_inputs,
)
def update_labels(*values):
    if not state._grid:
        return [''] * N_PARAMS + ['']

    labels = []
    info = []
    filepath = current_file(values) if _grid_has_hdf5() else None
    chem_path = chem_file(values) if state._chem and not filepath else None
    phys = {}
    if filepath:
        phys = (state._grid.get('phys_by_path') or {}).get(filepath) or {}
    elif chem_path:
        phys = ((state._chem.get('phys_by_path') or {}).get(chem_path)
                or (state._grid.get('phys_by_path') or {}).get(chem_path) or {})
    for d, p in enumerate(PARAM_DEFS):
        tokens = state._grid['axis_tokens'][p['key']]
        try:
            tok = tokens[int(values[d])]
        except (IndexError, TypeError, ValueError):
            tok = tokens[0]
        varies = len(tokens) > 1
        if p['key'] == 'atten':
            disp = _atten_disp(tok)
        else:
            val = _physical_param_value(p['key'], tok, filepath=filepath or chem_path)
            disp = _format_phys_number(val)
        unit = f' {p["unit"]}' if p['unit'] else ''
        labels.append(f'{disp}{unit}')
        if phys and p['key'] not in phys and p['key'] in ('mass', 'atten'):
            continue
        info.append(html.Span(
            f'{p["name"]} = {disp}{unit}',
            style={'marginRight': '20px', 'color': p['color'],
                   'fontWeight': '600' if varies else '400',
                   'opacity': 1.0 if varies else 0.55}))
    if phys.get('av_max') is not None:
        info.append(html.Span(
            f'Max A_V = {_format_phys_number(phys["av_max"])} mag',
            style={'marginRight': '20px', 'color': 'var(--text)'}))
    if phys.get('radius') is not None:
        info.append(html.Span(
            f'Radius = {_format_phys_number(phys["radius"])} pc',
            style={'marginRight': '20px', 'color': 'var(--text)'}))

    if filepath:
        fname = os.path.basename(filepath)
    elif state._grid.get('simline_only'):
        tok = _tokens_from_values(values)
        spath = _simline_sample_path(tok)
        if spath:
            fname = f'{os.path.basename(spath)}  (line intensities only — no HDF5)'
        else:
            fname = 'Line-intensity model point (no HDF5)'
    elif state._grid.get('chem_only'):
        tok = _tokens_from_values(values)
        cpath = _chem_sample_path(tok)
        if cpath:
            fname = f'{os.path.basename(cpath)}  (chemistry only — no HDF5)'
        else:
            fname = 'Chemistry model point (no HDF5)'
    else:
        fname = '(no matching file)'
    info.append(html.Span(fname, style={'color': 'var(--text-muted)', 'fontSize': '12px'}))
    return labels + [info]


def _slice_axis_ui(plane, idx):
    """Return fixed-axis label, value label, and value style for one slice slot."""
    if not state._grid or not plane.get('active') or not plane.get('slice'):
        return '', '', {'display': 'none'}
    sdef = _param_def(plane['slice'])
    tokens = state._grid['axis_tokens'][plane['slice']]
    varies = len(tokens) > 1
    try:
        tok = tokens[int(idx)]
    except (IndexError, TypeError, ValueError):
        tok = tokens[0]
    if sdef['key'] == 'atten':
        disp = _atten_disp(tok)
    else:
        disp = _format_phys_number(_physical_param_value(sdef['key'], tok))
    unit = f' {sdef["unit"]}' if sdef['unit'] else ''
    role = 'Slice' if varies else 'Fixed'
    fixed_lbl = f'{role}: {sdef["name"]}{unit}'
    value_style = {
        'textAlign': 'center', 'color': sdef['color'],
        'fontSize': '13px', 'marginTop': '2px', 'fontWeight': '600',
    }
    return fixed_lbl, f'{disp}{unit}', value_style


_slice_fixed_label_outputs = [Output(f'slice-fixed-label-{p["id"]}', 'children')
                              for p in SLICE_PLANES]
_slice_value_style_outputs = [Output(f'slice-label-{p["id"]}', 'style')
                              for p in SLICE_PLANES]
_int_slice_fixed_label_outputs = [Output(f'int-slice-fixed-label-{p["id"]}', 'children')
                                  for p in SLICE_PLANES]
_int_slice_value_style_outputs = [Output(f'int-slice-label-{p["id"]}', 'style')
                                    for p in SLICE_PLANES]
_ie_slice_fixed_label_outputs = [Output(f'ie-slice-fixed-label-{p["id"]}', 'children')
                                 for p in SLICE_PLANES]
_ie_plane_title_outputs = [Output(f'ie-plane-title-{p["id"]}', 'children')
                           for p in SLICE_PLANES]
_rgb_slice_fixed_label_outputs = [
    Output(f'rgb-slice-fixed-label-{p["id"]}', 'children') for p in SLICE_PLANES
]
_rgb_slice_value_style_outputs = [
    Output(f'rgb-slice-label-{p["id"]}', 'style') for p in SLICE_PLANES
]
_int_rgb_slice_fixed_label_outputs = [
    Output(f'int-rgb-slice-fixed-label-{p["id"]}', 'children') for p in SLICE_PLANES
]
_int_rgb_slice_value_style_outputs = [
    Output(f'int-rgb-slice-label-{p["id"]}', 'style') for p in SLICE_PLANES
]
_int_spag_slice_fixed_label_outputs = [
    Output(f'int-spag-slice-fixed-label-{p["id"]}', 'children') for p in SLICE_PLANES
]
_int_spag_slice_value_style_outputs = [
    Output(f'int-spag-slice-label-{p["id"]}', 'style') for p in SLICE_PLANES
]


def _update_slice_label_bundle(slice_indices):
    """Shared label/fixed-label/style bundle for one set of slice sliders."""
    n = len(SLICE_PLANES)
    if not state._grid:
        empty = [''] * n
        hide = {'display': 'none'}
        return empty + empty + [hide] * n
    labels, fixed_labels, styles = [], [], []
    for plane, idx in zip(active_slice_planes(), slice_indices):
        fixed, val, style = _slice_axis_ui(plane, idx)
        fixed_labels.append(fixed)
        labels.append(val)
        styles.append(style if val else {'display': 'none'})
    return labels + fixed_labels + styles


@app.callback(
    _slice_label_outputs + _slice_fixed_label_outputs + _slice_value_style_outputs,
    _slice_slider_inputs
    + [Input('grid-loaded', 'data'), Input('simline-state', 'data')],
)
def update_slice_labels(*args_in):
    return _update_slice_label_bundle(list(args_in[:len(SLICE_PLANES)]))


@app.callback(
    _rgb_slice_label_outputs + _rgb_slice_fixed_label_outputs
    + _rgb_slice_value_style_outputs,
    _rgb_slice_slider_inputs
    + [Input('grid-loaded', 'data'), Input('simline-state', 'data')],
)
def update_rgb_slice_labels(*args_in):
    return _update_slice_label_bundle(list(args_in[:len(SLICE_PLANES)]))


_slice_panel_style_outputs = [Output(f'slice-panel-{p["id"]}', 'style') for p in SLICE_PLANES]
_contour_graph_style_outputs = [Output(f'plot-contour-{p["id"]}', 'style') for p in SLICE_PLANES]
_int_slice_panel_style_outputs = [Output(f'int-slice-panel-{p["id"]}', 'style') for p in SLICE_PLANES]
_int_contour_graph_style_outputs = [Output(f'plot-int-contour-{p["id"]}', 'style') for p in SLICE_PLANES]


def _slice_panel_row_style(active, full_width=False):
    if not active:
        return {'display': 'none'}
    return _SLICE_PANEL_ROW_FULL if full_width else _SLICE_PANEL_ROW


@app.callback(
    [Output('slice-panels-wrap', 'style'),
     *_slice_panel_style_outputs,
     *_contour_graph_style_outputs],
    Input('overlay-state', 'data'),
    Input('grid-loaded', 'data'),
    Input('simline-state', 'data'),
)
def update_slice_panels_layout(_overlay_state, _loaded, _simline_state):
    """Side-by-side equal-size panels without overlay; hide unused slice slots."""
    if state._overlay:
        wrap = _SLICE_PANELS_COL_STYLE
        full = True
    else:
        wrap = _SLICE_PANELS_ROW_STYLE
        full = False
    panel_styles = [
        _slice_panel_row_style(p.get('active'), full_width=full)
        for p in active_slice_planes()
    ]
    graph_styles = [
        _SLICE_GRAPH_STYLE_FULL if full and p.get('active') else
        (_SLICE_GRAPH_STYLE_COMPACT if p.get('active') else {'display': 'none'})
        for p in active_slice_planes()
    ]
    return (wrap, *panel_styles, *graph_styles)


@app.callback(
    [Output('int-slice-panels-wrap', 'style'),
     *_int_slice_panel_style_outputs,
     *_int_contour_graph_style_outputs],
    Input('simline-overlay-state', 'data'),
    Input('grid-loaded', 'data'),
    Input('simline-state', 'data'),
)
def update_int_slice_panels_layout(_simline_overlay_state, _loaded, _simline_state):
    if state._simline_overlay:
        wrap = _SLICE_PANELS_COL_STYLE
        full = True
    else:
        wrap = _SLICE_PANELS_ROW_STYLE
        full = False
    panel_styles = [
        _slice_panel_row_style(p.get('active'), full_width=full)
        for p in active_slice_planes()
    ]
    graph_styles = [
        _SLICE_GRAPH_STYLE_FULL if full and p.get('active') else
        (_SLICE_GRAPH_STYLE_COMPACT if p.get('active') else {'display': 'none'})
        for p in active_slice_planes()
    ]
    return (wrap, *panel_styles, *graph_styles)


@app.callback(
    [Output('rgb-panels-wrap', 'style'),
     *_rgb_panel_style_outputs,
     *_rgb_graph_style_outputs],
    Input('grid-loaded', 'data'),
    Input('simline-state', 'data'),
)
def update_rgb_panels_layout(_loaded, _simline_state):
    panel_styles = [
        _slice_panel_row_style(p.get('active'), full_width=False)
        for p in active_slice_planes()
    ]
    graph_styles = [
        _SLICE_GRAPH_STYLE_COMPACT if p.get('active') else {'display': 'none'}
        for p in active_slice_planes()
    ]
    return (_SLICE_PANELS_ROW_STYLE, *panel_styles, *graph_styles)


@app.callback(
    [Output('int-rgb-panels-wrap', 'style'),
     *_int_rgb_panel_style_outputs,
     *_int_rgb_graph_style_outputs],
    Input('grid-loaded', 'data'),
    Input('simline-state', 'data'),
)
def update_int_rgb_panels_layout(_loaded, _simline_state):
    panel_styles = [
        _slice_panel_row_style(p.get('active'), full_width=False)
        for p in active_slice_planes()
    ]
    graph_styles = [
        _SLICE_GRAPH_STYLE_COMPACT if p.get('active') else {'display': 'none'}
        for p in active_slice_planes()
    ]
    return (_SLICE_PANELS_ROW_STYLE, *panel_styles, *graph_styles)


@app.callback(
    [Output('int-spag-panels-wrap', 'style'),
     *_int_spag_panel_style_outputs,
     *_int_spag_graph_style_outputs],
    Input('grid-loaded', 'data'),
    Input('simline-state', 'data'),
)
def update_int_spag_panels_layout(_loaded, _simline_state):
    panel_styles = [
        _slice_panel_row_style(p.get('active'), full_width=False)
        for p in active_slice_planes()
    ]
    graph_styles = [
        _SLICE_GRAPH_STYLE_COMPACT if p.get('active') else {'display': 'none'}
        for p in active_slice_planes()
    ]
    return (_SLICE_PANELS_ROW_STYLE, *panel_styles, *graph_styles)


@app.callback(
    [Output(f'grid-rgb-sp{i}', 'options') for i in range(3)]
    + [Output(f'grid-rgb-sp{i}', 'value') for i in range(3)]
    + [Output('grid-rgb-extra', 'options'), Output('grid-rgb-extra', 'value')],
    Input('grid-loaded', 'data'),
    Input('simline-state', 'data'),
)
def update_grid_rgb_species(_loaded, _simline_state):
    if not state._grid or not _grid_has_hdf5():
        return ([],) * 3 + (None,) * 3 + ([], [])
    species = list(state._grid.get('species') or [])
    opts = [{'label': s, 'value': s} for s in species]
    defaults = _default_rgb_grid_species(species)
    extra = [k for k in (sp if sp in species else rgb_phase.exact_base_key(sp, species)
                         for sp in RGB_EXTRA_DEFAULT_SPECIES) if k]
    return (*[opts] * 3, *defaults, opts, extra)


@app.callback(
    [Output(f'int-rgb-sp{i}', 'options') for i in range(3)]
    + [Output(f'int-rgb-sp{i}', 'value') for i in range(3)],
    Input('simline-state', 'data'),
    Input('int-idef', 'value'),
)
def update_int_rgb_lines(_simline_state, idef):
    if not state._simline:
        return ([],) * 3 + (None,) * 3
    opts = _simline_line_key_options(idef or SIMLINE_DEFAULT_IDEF)
    defaults = _default_rgb_line_keys(idef or SIMLINE_DEFAULT_IDEF)
    return (*[opts] * 3, *defaults)


@app.callback(
    Output('int-spaghetti-lines', 'options'),
    Input('simline-state', 'data'),
    Input('int-idef', 'value'),
)
def update_spaghetti_line_options(_simline_state, idef):
    if not state._simline:
        return []
    return _simline_line_key_options(idef or SIMLINE_DEFAULT_IDEF)


@app.callback(
    Output('int-spaghetti-contours', 'value'),
    Input('int-spaghetti-lines', 'value'),
    State('int-spaghetti-contours', 'value'),
    prevent_initial_call=True,
)
def seed_spaghetti_contours_from_lines(selected, current_text):
    """Append newly selected line keys into the intensity text box."""
    selected = list(selected or [])
    if not selected:
        raise PreventUpdate
    current = current_text or ''
    available = gf.list_simline_line_keys(
        state._simline, SIMLINE_DEFAULT_IDEF) if state._simline else []
    # Re-parse with whatever keys we can; idef-specific keys come from dropdown.
    existing = {
        e['name'] for e in _parse_spaghetti_contour_spec(current, available_keys=None)
    }
    # Also treat bare "Name =" lines without a value as present.
    for line in current.splitlines():
        m = re.match(r'^\s*(.+?)\s*[=:]\s*', line)
        if m:
            existing.add(m.group(1).strip())
    additions = []
    for name in selected:
        if name not in existing:
            additions.append(f'{name} = ')
            existing.add(name)
    if not additions:
        raise PreventUpdate
    prefix = current.rstrip()
    sep = '\n' if prefix else ''
    return prefix + sep + '\n'.join(additions)


@app.callback(
    _contour_outputs,
    [Input('contour-quantity', 'value'),
     Input('contour-cdens', 'value'),
     Input('contour-zscale', 'value'),
     Input('overlay-state', 'data'),
     Input('shift-scan-direction', 'value'),
     Input('shift-match-rtol', 'value'),
     Input('interp-ny', 'value'),
     Input('interp-nx', 'value'),
     Input('interp-x-lim', 'value'),
     Input('interp-y-lim', 'value'),
     Input('interp-method', 'value'),
     Input('interp-clip', 'value'),
     Input('plot-theme', 'value'),
     Input('grid-colorscale', 'value')]
    + _slice_slider_inputs,
    prevent_initial_call=True,
)
def update_contour_plots(abund, cdens, zscale, _overlay_state, shift_dir, shift_rtol,
                         interp_ny, interp_nx, interp_x_lim, interp_y_lim,
                         interp_method, interp_clip, plot_theme, grid_colorscale,
                         *slice_indices):
    theme = _parse_plot_theme(plot_theme)
    colorscale = _parse_grid_colorscale(grid_colorscale)
    quantity = _combined_contour_quantities(abund, cdens)
    if not state._grid or not quantity:
        p = placeholder_fig('Load a grid and pick a quantity', theme=theme)
        return (p,) * len(SLICE_PLANES)
    icfg = _interp_config(interp_ny, interp_nx, interp_x_lim, interp_y_lim,
                          interp_method, interp_clip)
    return make_contour_plots(
        quantity, zscale or 'log', list(slice_indices),
        shift_rtol=_parse_shift_rtol(shift_rtol),
        shift_scan_direction=_parse_shift_scan_direction(shift_dir),
        interp_config=icfg,
        colorscale=colorscale, theme=theme,
    )


@app.callback(
    Output('contour-quantity', 'value', allow_duplicate=True),
    Input('btn-contour-all-species', 'n_clicks'),
    State('contour-quantity', 'options'),
    State('contour-quantity', 'value'),
    prevent_initial_call=True,
)
def add_all_contour_species(_n, options, current):
    species_vals = [o['value'] for o in (options or [])
                    if str(o.get('value', '')).startswith('species:')]
    if not species_vals:
        raise PreventUpdate
    kept = [v for v in _as_str_list(current) if not str(v).startswith('species:')]
    return kept + species_vals


@app.callback(
    Output('contour-cdens', 'value', allow_duplicate=True),
    Input('btn-contour-all-cdens', 'n_clicks'),
    State('contour-cdens', 'options'),
    prevent_initial_call=True,
)
def add_all_contour_cdens(_n, options):
    vals = [o['value'] for o in (options or [])]
    if not vals:
        raise PreventUpdate
    return vals


@app.callback(
    Output('grid-contour-extra-rows', 'children'),
    Input('contour-quantity', 'value'),
    Input('contour-cdens', 'value'),
    Input('overlay-state', 'data'),
    Input('grid-loaded', 'data'),
    Input('simline-state', 'data'),
    State('contour-zscale', 'value'),
    State('shift-scan-direction', 'value'),
    State('shift-match-rtol', 'value'),
    State('interp-ny', 'value'),
    State('interp-nx', 'value'),
    State('interp-x-lim', 'value'),
    State('interp-y-lim', 'value'),
    State('interp-method', 'value'),
    State('interp-clip', 'value'),
    State('plot-theme', 'value'),
    State('grid-colorscale', 'value'),
    *[State(f'slice-slider-{p["id"]}', 'value') for p in SLICE_PLANES],
    State({'role': 'grid-extra-slider', 'qty': ALL, 'plane': ALL}, 'id'),
    State({'role': 'grid-extra-slider', 'qty': ALL, 'plane': ALL}, 'value'),
)
def build_grid_contour_extra_rows(abund, cdens, _overlay_state, _loaded, _simline_state,
                                  zscale, shift_dir, shift_rtol,
                                  interp_ny, interp_nx, interp_x_lim, interp_y_lim,
                                  interp_method, interp_clip, plot_theme, grid_colorscale,
                                  *rest):
    n_planes = len(SLICE_PLANES)
    slice_indices = list(rest[:n_planes])
    saved = _saved_extra_slices(rest[n_planes], rest[n_planes + 1] if len(rest) > n_planes + 1 else [])
    extras = _combined_contour_quantities(abund, cdens)[1:]
    if not extras:
        return []
    full_width = bool(state._overlay)
    plane_ids = _active_slice_plane_ids()
    seed = _slice_seed_by_plane(slice_indices)
    rows = []
    for qty in extras:
        idents = [
            {'role': 'grid-contour-extra', 'qty': qty, 'plane': pid}
            for pid in plane_ids
        ]
        sl_idxs = [_extra_panel_slice_idx(ident, seed, saved) for ident in idents]
        figs = _grid_contour_extra_figures(
            idents, zscale, shift_dir, shift_rtol,
            interp_ny, interp_nx, interp_x_lim, interp_y_lim,
            interp_method, interp_clip, plot_theme, grid_colorscale,
            sl_idxs,
        )
        rows.append(html.Div([
            _extra_slice_caption(_plain_quantity_caption(qty)),
            _extra_slice_graph_row(
                idents, full_width=full_width, figures=figs, slice_indices=sl_idxs,
            ),
        ]))
    return rows


def _fits_slug(text):
    return re.sub(r'[^A-Za-z0-9+.-]+', '_', str(text)).strip('_') or 'slice'


def _slice_fits_auto(qty, plane, slice_token, interp_config, grid):
    """Per-slice values for the ``auto`` cards of ``gf.KOSENS_HEADER_CARDS``."""
    x, y, Z, xdef, ydef = grid
    sdef = _param_def(plane['slice'])
    label = re.sub(r'<[^>]+>', '', _quantity_label(qty))
    unit = re.search(r'\(([^()]*)\)\s*$', label)
    method = interp_config.get('interpolation_method')
    method = method if isinstance(method, str) else 'interpolated'
    space = 'log' if _interp_for(qty, interp_config).get('log_values') else 'linear'
    if str(qty).startswith('species:'):
        modeltyp = 'abundance'
    elif str(qty).startswith('cdens:'):
        modeltyp = 'column density'
    else:
        modeltyp = str(qty)
    mass = None
    if 'mass' not in (xdef['key'], ydef['key']) and state._grid['axis_tokens'].get('mass'):
        m_tok = slice_token if sdef['key'] == 'mass' else _middle_token('mass')
        mass = float(_physical_param_value('mass', m_tok))
    finite = np.asarray(Z, dtype=float)[np.isfinite(Z)]
    auto = {
        'DATE': time.strftime('%Y-%m-%dT%H:%M:%S', time.gmtime()),
        'DATAMIN': float(finite.min()),
        'DATAMAX': float(finite.max()),
        'TITLE': _plain_quantity_caption(qty),
        'BUNIT': unit.group(1) if unit else None,
        'MASS': mass,
        'ORIGIN': 'PRISMA',
        'MODELTYP': modeltyp,
        'QUANTITY': qty,
        'QLABEL': _plain_quantity_caption(qty),
        'PLANE': _plane_title_plain(xdef['key'], ydef['key']),  # plotted x vs y
        'SLICEPAR': sdef['name'],
        'SLICEVAL': float(_physical_param_value(sdef['key'], slice_token)),
        'SLICEUNT': sdef['unit'],
        'INTERP': f'{method} in {space} space',
        'GRIDDIR': state._grid.get('directory', ''),
    }
    auto.update(gf.slice_axis_cards(
        x, y, x_name=xdef['name'], y_name=ydef['name'], x_unit=xdef['unit'],
        y_unit=ydef['unit'], x_log=xdef['logscale'], y_log=ydef['logscale']))
    return auto


def grid_fits_header_rows(previous=None):
    """Rows of the Export FITS header-card table for the loaded grid.

    ``default`` = grid-config value (cfg cards shared by every model) or the
    marker for per-slice cards; a value the user already typed is kept by key.
    """
    summary = state._model_config_summary or {}
    flat = next(iter((summary.get('flats') or {}).values()), None)
    varying = [v.get('path') for v in summary.get('varying') or ()]
    cfg = gf.config_header_defaults(flat, varying)
    typed = {r.get('key'): r.get('value', '') for r in previous or () if r.get('key')}
    rows = []
    for key, source, comment in gf.KOSENS_HEADER_CARDS:
        auto = source == 'auto'
        default = _GRID_FITS_AUTO if auto else cfg.get(key, '')
        rows.append(dict(key=key, value=typed.get(key, ''), default=default,
                         comment=comment, auto=auto))
    known = {k for k, _s, _c in gf.KOSENS_HEADER_CARDS}
    rows += [r for r in previous or () if r.get('key') not in known]  # user-added cards
    return rows


def export_grid_slices_fits(out_dir, quantities, slice_indices, extra_slices, interp_config,
                            header_rows=None):
    """Write every slice map shown on Grids → Maps to one FITS file each in ``out_dir``.

    The first quantity is the three main panels (their slice sliders); every other
    quantity is an extra row (its own sliders, ``extra_slices`` = saved
    ``{_extra_slice_key: index}``).  The arrays are the ones the panels plot:
    ``build_slice_grid`` for the main panels and ``build_slice_grids_for_quantities``
    for extra rows, resampled with ``interp_config``, in linear physical units
    (the log colour scale is display only).  With an overlay grid loaded its slice
    goes into the ``OVERLAY`` extension.  The header follows the KoSens card set:
    ``header_rows`` (the Export FITS table, default ``grid_fits_header_rows()``)
    resolved per file by ``gf.resolve_header_cards``.  Returns the written paths.
    """
    os.makedirs(out_dir, exist_ok=True)
    rows = header_rows if header_rows is not None else grid_fits_header_rows()
    seed = _slice_seed_by_plane(slice_indices)
    written = []
    for q_i, qty in enumerate(quantities):
        for plane in active_slice_planes():
            if not plane.get('active'):
                continue
            if q_i == 0:
                token = _slice_token_from_index(plane, seed.get(plane['id'], 0))
                grid = build_slice_grid(plane, token, qty, interp_config=interp_config)
                ov = (build_overlay_slice_grid(plane, token, qty, interp_config=interp_config)
                      if state._overlay else None)
            else:
                ident = {'qty': qty, 'plane': plane['id']}
                token = _slice_token_from_index(
                    plane, _extra_panel_slice_idx(ident, seed, extra_slices))
                grid = build_slice_grids_for_quantities(
                    plane, token, [qty], interp_config=interp_config)[qty]
                ov = (build_slice_grids_for_quantities(
                    plane, token, [qty], interp_config=interp_config, overlay=True)[qty]
                      if state._overlay else None)
            if grid is None or not np.any(np.isfinite(grid[2])):
                continue  # the panel shows "No model points" too
            x, y, Z, xdef, ydef = grid
            sdef = _param_def(plane['slice'])
            name = (f'{_fits_slug(_plain_quantity_caption(qty))}_{xdef["key"]}-{ydef["key"]}'
                    f'_{sdef["key"]}{_fits_slug(_param_token_disp(sdef, token))}.fits')
            cards = gf.resolve_header_cards(
                rows, _slice_fits_auto(qty, plane, token, interp_config, grid))
            written.append(gf.write_slice_fits(
                os.path.join(out_dir, name), Z, x, y, cards,
                overlay=None if ov is None else ov[2]))
    return written


@app.callback(
    Output('grid-fits-status', 'children'),
    Input('btn-grid-export-fits', 'n_clicks'),
    State('grid-fits-dir', 'value'),
    State('contour-quantity', 'value'),
    State('contour-cdens', 'value'),
    State('interp-ny', 'value'),
    State('interp-nx', 'value'),
    State('interp-x-lim', 'value'),
    State('interp-y-lim', 'value'),
    State('interp-method', 'value'),
    State('interp-clip', 'value'),
    *[State(f'slice-slider-{p["id"]}', 'value') for p in SLICE_PLANES],
    State({'role': 'grid-extra-slider', 'qty': ALL, 'plane': ALL}, 'id'),
    State({'role': 'grid-extra-slider', 'qty': ALL, 'plane': ALL}, 'value'),
    State('grid-fits-header', 'data'),
    prevent_initial_call=True,
)
def export_grid_fits(_n, out_dir, abund, cdens, interp_ny, interp_nx, interp_x_lim,
                     interp_y_lim, interp_method, interp_clip, *rest):
    """Grids → Maps: write the displayed slice maps to FITS files."""
    if not state._grid:
        return 'Load a grid first.'
    quantities = _combined_contour_quantities(abund, cdens)
    if not quantities:
        return 'Pick a quantity first.'
    out_dir = os.path.abspath(os.path.expanduser(
        (out_dir or '').strip() or os.path.join(os.getcwd(), 'grid_slices_fits')))
    n = len(SLICE_PLANES)
    icfg = _interp_config(interp_ny, interp_nx, interp_x_lim, interp_y_lim,
                          interp_method, interp_clip)
    rows = rest[n + 2] or grid_fits_header_rows()
    try:
        paths = export_grid_slices_fits(
            out_dir, quantities, list(rest[:n]), _saved_extra_slices(rest[n], rest[n + 1]),
            icfg, header_rows=rows)
    except OSError as exc:
        return f'Could not write FITS files: {exc}'
    except (ValueError, KeyError) as exc:  # astropy: illegal keyword or value
        return f'FITS header card problem: {exc}'
    if not paths:
        return 'No displayed slice has model values; nothing written.'
    return f'Wrote {len(paths)} FITS file(s) to {out_dir}'


@app.callback(
    Output('grid-fits-header', 'data'),
    Input('grid-loaded', 'data'),
    Input('btn-grid-fits-add-card', 'n_clicks'),
    State('grid-fits-header', 'data'),
)
def fill_grid_fits_header(_loaded, _n_add, rows):
    """Header-card defaults for the loaded grid (typed values kept); Add card appends."""
    if dash.callback_context.triggered_id == 'btn-grid-fits-add-card':
        return list(rows or []) + [dict(key='', value='', default='', comment='',
                                        auto=False)]
    return grid_fits_header_rows(rows)


def _has_ice_grid():
    return bool(state._grid and state._grid.get('has_hdf5')
                and ic.ice_species(state._grid.get('species', [])))


@app.callback(
    Output('grid-ice-hint', 'children'),
    *[Output(f'ice-slice-block-{p["id"]}', 'style') for p in SLICE_PLANES],
    Input('grid-loaded', 'data'),
)
def ice_tab_visibility(_loaded):
    """Show one Ices block per active slice plane (grids with J species only)."""
    if not (state._grid and state._grid.get('has_hdf5')):
        hint = 'Load a grid directory.'
    elif not _has_ice_grid():
        hint = 'This grid has no ice (J-prefixed) species.'
    else:
        hint = ''
    styles = [{'marginBottom': '16px'} if not hint and _plane_by_slot(p['id']).get('active')
              else {'display': 'none'} for p in SLICE_PLANES]
    return [hint, *styles]


def _register_ice_plane_callbacks(pid):
    """Per plane: copy the Maps slider range on load, then draw on slider moves."""
    @app.callback(
        Output(f'ice-slice-slider-{pid}', 'max'),
        Output(f'ice-slice-slider-{pid}', 'marks'),
        Output(f'ice-slice-slider-{pid}', 'value'),
        Input(f'slice-slider-{pid}', 'max'),
        Input(f'slice-slider-{pid}', 'marks'),
        State(f'slice-slider-{pid}', 'value'),
    )
    def _sync_ice_slider(smax, marks, value):
        return smax, marks, value or 0

    @app.callback(
        Output(f'grid-ice-row-{pid}', 'children'),
        Output(f'ice-slice-fixed-label-{pid}', 'children'),
        Output(f'ice-slice-label-{pid}', 'children'),
        Output(f'ice-slice-label-{pid}', 'style'),
        Input(f'ice-slice-slider-{pid}', 'value'),
        Input('grid-subtabs', 'value'),
        Input('grid-loaded', 'data'),
        Input('plot-theme', 'value'),
    )
    def _ice_plane_row(sl_idx, subtab, _loaded, plot_theme):
        if subtab != 'grid-ices':
            raise PreventUpdate
        plane = _plane_by_slot(pid)
        fixed, val, style = _slice_axis_ui(plane, sl_idx)
        if not (_has_ice_grid() and plane.get('active')):
            return None, fixed, val, style
        figs = fig_ice_composition(plane, sl_idx, _parse_plot_theme(plot_theme))
        if figs is None:
            row = html.Div('No ice in the models of this slice.', className='kosma-muted')
        else:
            row = html.Div(
                [html.Div(dcc.Graph(figure=f, config=_GRAPH_CFG),
                          style={'flex': '1', 'minWidth': '380px'}) for f in figs],
                style={'display': 'flex', 'flexWrap': 'wrap', 'gap': '12px',
                       'alignItems': 'flex-start'})
        return row, fixed, val, style


for _p in SLICE_PLANES:
    _register_ice_plane_callbacks(_p['id'])


@app.callback(
    Output({'role': 'grid-contour-extra', 'qty': MATCH, 'plane': MATCH}, 'figure'),
    Output({'role': 'grid-extra-label', 'qty': MATCH, 'plane': MATCH}, 'children'),
    Output({'role': 'grid-extra-label', 'qty': MATCH, 'plane': MATCH}, 'style'),
    Output({'role': 'grid-extra-fixed', 'qty': MATCH, 'plane': MATCH}, 'children'),
    Input({'role': 'grid-extra-slider', 'qty': MATCH, 'plane': MATCH}, 'value'),
    Input('contour-zscale', 'value'),
    Input('overlay-state', 'data'),
    Input('shift-scan-direction', 'value'),
    Input('shift-match-rtol', 'value'),
    Input('interp-ny', 'value'),
    Input('interp-nx', 'value'),
    Input('interp-x-lim', 'value'),
    Input('interp-y-lim', 'value'),
    Input('interp-method', 'value'),
    Input('interp-clip', 'value'),
    Input('plot-theme', 'value'),
    Input('grid-colorscale', 'value'),
    prevent_initial_call=True,
)
def update_one_grid_contour_extra(slice_idx, zscale, _overlay_state, shift_dir,
                                  shift_rtol, interp_ny, interp_nx, interp_x_lim,
                                  interp_y_lim, interp_method, interp_clip, plot_theme,
                                  grid_colorscale):
    ident = _match_output_id()
    figs = _grid_contour_extra_figures(
        [ident], zscale, shift_dir, shift_rtol,
        interp_ny, interp_nx, interp_x_lim, interp_y_lim,
        interp_method, interp_clip, plot_theme, grid_colorscale,
        [slice_idx],
    )
    plane = _plane_by_slot(ident['plane'])
    fixed, val, style = _slice_axis_ui(plane, slice_idx)
    return figs[0], val, style, fixed


@app.callback(
    Output('grid-ratio-selector', 'options'),
    Output('grid-ratio-selector', 'value'),
    Output('grid-ratio-hint', 'children'),
    Input('contour-quantity', 'value'),
    State('grid-ratio-selector', 'value'),
)
def update_grid_ratio_selector(quantities, current):
    return _grid_ratio_dropdown(quantities, current)


@app.callback(
    Output('grid-ratio-selector', 'value', allow_duplicate=True),
    Input('btn-grid-all-ratios', 'n_clicks'),
    State('grid-ratio-selector', 'options'),
    prevent_initial_call=True,
)
def add_all_grid_ratios(_n, options):
    vals = [o['value'] for o in (options or [])]
    if not vals:
        raise PreventUpdate
    return vals


@app.callback(
    Output('grid-ratio-rows', 'children'),
    Input('grid-ratio-selector', 'value'),
    Input('overlay-state', 'data'),
    Input('grid-loaded', 'data'),
    Input('simline-state', 'data'),
    State('contour-zscale', 'value'),
    State('shift-scan-direction', 'value'),
    State('shift-match-rtol', 'value'),
    State('interp-ny', 'value'),
    State('interp-nx', 'value'),
    State('interp-x-lim', 'value'),
    State('interp-y-lim', 'value'),
    State('interp-method', 'value'),
    State('interp-clip', 'value'),
    State('plot-theme', 'value'),
    State('grid-colorscale', 'value'),
    *[State(f'slice-slider-{p["id"]}', 'value') for p in SLICE_PLANES],
    State({'role': 'grid-ratio-slider', 'pair': ALL, 'plane': ALL}, 'id'),
    State({'role': 'grid-ratio-slider', 'pair': ALL, 'plane': ALL}, 'value'),
)
def build_grid_ratio_rows(pairs, _overlay_state, _loaded, _simline_state,
                          zscale, shift_dir, shift_rtol,
                          interp_ny, interp_nx, interp_x_lim, interp_y_lim,
                          interp_method, interp_clip, plot_theme, grid_colorscale,
                          *rest):
    selected = _as_str_list(pairs)
    if not selected:
        return []
    n_planes = len(SLICE_PLANES)
    slice_indices = list(rest[:n_planes])
    saved = _saved_extra_slices(rest[n_planes], rest[n_planes + 1] if len(rest) > n_planes + 1 else [])
    full_width = bool(state._overlay)
    plane_ids = _active_slice_plane_ids()
    seed = _slice_seed_by_plane(slice_indices)
    rows = []
    for pair in selected:
        idents = [
            {'role': 'grid-ratio', 'pair': pair, 'plane': pid}
            for pid in plane_ids
        ]
        sl_idxs = [_extra_panel_slice_idx(ident, seed, saved) for ident in idents]
        figs = _grid_ratio_figures(
            idents, zscale, shift_dir, shift_rtol,
            interp_ny, interp_nx, interp_x_lim, interp_y_lim,
            interp_method, interp_clip, plot_theme, grid_colorscale,
            sl_idxs,
        )
        rows.append(html.Div([
            _extra_slice_caption(_grid_ratio_caption(pair)),
            _extra_slice_graph_row(
                idents, full_width=full_width, figures=figs, slice_indices=sl_idxs,
                slider_role='grid-ratio-slider',
                label_role='grid-ratio-label',
                fixed_role='grid-ratio-fixed',
            ),
        ]))
    return rows


@app.callback(
    Output({'role': 'grid-ratio', 'pair': MATCH, 'plane': MATCH}, 'figure'),
    Output({'role': 'grid-ratio-label', 'pair': MATCH, 'plane': MATCH}, 'children'),
    Output({'role': 'grid-ratio-label', 'pair': MATCH, 'plane': MATCH}, 'style'),
    Output({'role': 'grid-ratio-fixed', 'pair': MATCH, 'plane': MATCH}, 'children'),
    Input({'role': 'grid-ratio-slider', 'pair': MATCH, 'plane': MATCH}, 'value'),
    Input('contour-zscale', 'value'),
    Input('overlay-state', 'data'),
    Input('shift-scan-direction', 'value'),
    Input('shift-match-rtol', 'value'),
    Input('interp-ny', 'value'),
    Input('interp-nx', 'value'),
    Input('interp-x-lim', 'value'),
    Input('interp-y-lim', 'value'),
    Input('interp-method', 'value'),
    Input('interp-clip', 'value'),
    Input('plot-theme', 'value'),
    Input('grid-colorscale', 'value'),
    prevent_initial_call=True,
)
def update_one_grid_ratio(slice_idx, zscale, _overlay_state, shift_dir,
                          shift_rtol, interp_ny, interp_nx, interp_x_lim,
                          interp_y_lim, interp_method, interp_clip, plot_theme,
                          grid_colorscale):
    ident = _match_output_id()
    figs = _grid_ratio_figures(
        [ident], zscale, shift_dir, shift_rtol,
        interp_ny, interp_nx, interp_x_lim, interp_y_lim,
        interp_method, interp_clip, plot_theme, grid_colorscale,
        [slice_idx],
    )
    plane = _plane_by_slot(ident['plane'])
    fixed, val, style = _slice_axis_ui(plane, slice_idx)
    return figs[0], val, style, fixed


@app.callback(
    _rgb_outputs,
    [Input('grid-rgb-sp0', 'value'),
     Input('grid-rgb-sp1', 'value'),
     Input('grid-rgb-sp2', 'value'),
     Input('grid-rgb-cf0', 'value'),
     Input('grid-rgb-cf1', 'value'),
     Input('grid-rgb-cf2', 'value'),
     Input('grid-rgb-transitions', 'value'),
     Input('grid-rgb-extra', 'value'),
     Input('interp-ny', 'value'),
     Input('interp-nx', 'value'),
     Input('interp-x-lim', 'value'),
     Input('interp-y-lim', 'value'),
     Input('interp-method', 'value'),
     Input('interp-clip', 'value'),
     Input('plot-theme', 'value'),
     Input('grid-loaded', 'data')]
    + _rgb_slice_slider_inputs,
    prevent_initial_call=True,
)
def update_grid_rgb_plots(sp0, sp1, sp2, cf0, cf1, cf2, transitions, extra,
                          interp_ny, interp_nx, interp_x_lim, interp_y_lim,
                          interp_method, interp_clip, plot_theme, _loaded,
                          *slice_indices):
    theme = _parse_plot_theme(plot_theme)
    if not state._grid or not _grid_has_hdf5():
        p = placeholder_fig('Load an HDF5 grid for abundance RGB maps', theme=theme)
        return (p,) * len(SLICE_PLANES)
    icfg = _interp_config(interp_ny, interp_nx, interp_x_lim, interp_y_lim,
                          interp_method, interp_clip)
    return make_grid_rgb_plots(
        [sp0, sp1, sp2], transitions or [], list(slice_indices),
        interp_config=icfg, theme=theme,
        conv_factors=_parse_rgb_conv_factors(cf0, cf1, cf2),
        extra_species=extra or [],
    )


@app.callback(
    Output('overlay-status', 'children'),
    Output('overlay-state', 'data'),
    Input('btn-load-overlay', 'n_clicks'),
    Input('btn-clear-overlay', 'n_clicks'),
    State('overlay-dir-input', 'value'),
    State('overlay-recursive-check', 'value'),
    State('overlay-state', 'data'),
    prevent_initial_call=True,
)
def handle_overlay(n_load, n_clear, directory, recursive, state):
    trigger = dash.callback_context.triggered[0]['prop_id'] if dash.callback_context.triggered else ''
    state = (state or 0)

    if trigger.startswith('btn-clear-overlay'):
        clear_overlay()
        return (html.Span('Overlay cleared.', style={'color': 'var(--text-muted)'}), state + 1)

    if not state._grid:
        return (html.Span('\u2717  Load a main grid first.',
                          style={'color': '#d62728', 'fontWeight': '600'}), state)
    try:
        ov = scan_overlay(directory or '', recursive=bool(recursive))
    except Exception as exc:
        return (html.Span(f'\u2717  {exc}',
                          style={'color': '#d62728', 'fontWeight': '600'}), state + 1)

    note = _scan_status_note(ov.get('n_from_hdf5', 0), ov.get('n_skipped', 0))
    status = html.Span([
        html.Span('\u2713  Overlay ', style={'color': '#8c564b', 'fontWeight': '700'}),
        html.Code(ov['directory']),
        html.Span(f'   {ov["n_files"]} models (dashed){note}',
                  style={'color': 'var(--text)', 'marginLeft': '10px'}),
    ])
    return (status, state + 1)


@app.callback(
    Output('simline-overlay-status', 'children'),
    Output('simline-overlay-state', 'data'),
    Input('btn-load-simline-overlay', 'n_clicks'),
    Input('btn-clear-simline-overlay', 'n_clicks'),
    State('simline-overlay-dir-input', 'value'),
    State('simline-overlay-recursive-check', 'value'),
    State('simline-overlay-state', 'data'),
    prevent_initial_call=True,
)
def handle_simline_overlay(n_load, n_clear, directory, recursive, state):
    trigger = dash.callback_context.triggered[0]['prop_id'] if dash.callback_context.triggered else ''
    state = (state or 0)

    if trigger.startswith('btn-clear-simline-overlay'):
        clear_simline_overlay()
        return (html.Span('Overlay line intensities cleared.', style={'color': 'var(--text-muted)'}), state + 1)

    if not state._simline:
        return (html.Span('\u2717  Load the main line intensities first.',
                          style={'color': '#d62728', 'fontWeight': '600'}), state)

    try:
        sl = scan_simline_overlay(directory or '', recursive=bool(recursive))
    except Exception as exc:
        return (html.Span(f'\u2717  {exc}',
                          style={'color': '#d62728', 'fontWeight': '600'}), state + 1)

    note = f'  ({sl["n_skipped"]} skipped)' if sl['n_skipped'] else ''
    status = html.Span([
        html.Span('\u2713  Overlay lines ', style={'color': '#8c564b', 'fontWeight': '700'}),
        html.Code(sl['directory']),
        html.Span(f'   {sl["n_files"]} files{note}',
                  style={'color': 'var(--text)', 'marginLeft': '10px'}),
    ])
    return (status, state + 1)


@app.callback(
    [Output('chem-overlay-status', 'children'),
     Output('chem-overlay-state', 'data')],
    Input('btn-load-chem-overlay', 'n_clicks'),
    Input('btn-clear-chem-overlay', 'n_clicks'),
    State('chem-overlay-dir-input', 'value'),
    State('chem-overlay-recursive-check', 'value'),
    State('chem-overlay-state', 'data'),
    prevent_initial_call=True,
)
def handle_chem_overlay(n_load, n_clear, directory, recursive, state):
    trigger = dash.callback_context.triggered[0]['prop_id'] if dash.callback_context.triggered else ''
    state = (state or 0)

    if trigger.startswith('btn-clear-chem-overlay'):
        clear_chem_overlay()
        return (html.Span('Overlay chemistry cleared.', style={'color': 'var(--text-muted)'}),
                state + 1)

    if not state._chem:
        return (html.Span('\u2717  Load a main chemistry grid first.',
                          style={'color': '#d62728', 'fontWeight': '600'}),
                state)

    try:
        ch = scan_chem_overlay(directory or '', recursive=bool(recursive))
    except Exception as exc:
        return (html.Span(f'\u2717  {exc}',
                          style={'color': '#d62728', 'fontWeight': '600'}),
                state + 1)

    note = _scan_status_note(ch.get('n_from_hdf5', 0), ch.get('n_skipped', 0))
    status = html.Span([
        html.Span('\u2713  Overlay chemistry ', style={'color': '#8c564b', 'fontWeight': '700'}),
        html.Code(ch['directory']),
        html.Span(f'   {ch["n_files"]} models (dashed){note}',
                  style={'color': 'var(--text)', 'marginLeft': '10px'}),
    ])
    return (status, state + 1)


@app.callback(
    [Output('chem-status', 'children'),
     Output('chem-state', 'data'),
     Output('react-species', 'options'),
     Output('react-species', 'value')]
    + _grid_sync_outputs,
    Input('btn-load-chem', 'n_clicks'),
    Input('btn-clear-chem', 'n_clicks'),
    State('chem-dir-input', 'value'),
    State('chem-recursive-check', 'value'),
    State('chem-state', 'data'),
    State('react-species', 'value'),
    prevent_initial_call=True,
)
def handle_chem(n_load, n_clear, directory, recursive, state, cur_species):
    trigger = dash.callback_context.triggered[0]['prop_id'] if dash.callback_context.triggered else ''
    state = (state or 0)
    no_grid_sync = [dash.no_update] * _N_GRID_SYNC

    if trigger.startswith('btn-clear-chem'):
        was_chem_only = bool(state._grid and state._grid.get('chem_only'))
        clear_chem()
        clear_chem_only_grid()
        grid_sync = _empty_grid_sync(loaded=False) if was_chem_only else no_grid_sync
        return (html.Span('Chemistry grid cleared.', style={'color': 'var(--text-muted)'}),
                state + 1, [], None) + tuple(grid_sync)

    try:
        ch = scan_chem(directory or '', recursive=bool(recursive))
        bootstrapped = bootstrap_grid_from_chem()
    except Exception as exc:
        return (html.Span(f'\u2717  {exc}',
                          style={'color': '#d62728', 'fontWeight': '600'}),
                state + 1, [], None) + tuple(no_grid_sync)

    species = ch['species']
    # Order: common diagnostics first, then the rest alphabetically.
    preferred = [s for s in ('CO', 'C+', 'C', 'HCO+', 'H2O', 'OH', 'CH', 'CN', 'HCN', 'CS')
                 if s in species]
    rest = sorted(s for s in species if s not in preferred)
    opts = [{'label': s, 'value': s} for s in preferred + rest]
    value = cur_species if cur_species in species else \
        (CHEM_DEFAULT_SPECIES if CHEM_DEFAULT_SPECIES in species else (species[0] if species else None))

    note = _scan_status_note(ch.get('n_from_hdf5', 0), ch.get('n_skipped', 0))
    mode_note = ''
    if bootstrapped:
        cube = ' \u00D7 '.join(
            f'{len(state._grid["axis_tokens"][p["key"]])} {p["name"].split()[0]}'
            for p in PARAM_DEFS if len(state._grid['axis_tokens'][p['key']]) > 1
        ) or 'single model'
        mode_note = f'   \u2014   grid from filenames: {cube}  (chemistry-only mode)'
    elif _grid_has_hdf5():
        mode_note = '   \u2014   using loaded HDF5 grid axes'
    elif state._grid and state._grid.get('simline_only'):
        mode_note = '   \u2014   using line-intensity grid axes'
    elif state._chem and not bootstrapped and not _grid_has_hdf5():
        mode_note = ('   \u2014   chemistry loaded (clear line intensities or load HDF5 '
                     'for chemistry-only navigation)')
    grid_sync = (_grid_sync_from_axis_tokens(state._grid['axis_tokens']) if bootstrapped
                 else no_grid_sync)
    status = html.Span([
        html.Span('\u2713  Chemistry ', style={'color': '#2ca02c', 'fontWeight': '700'}),
        html.Code(ch['directory']),
        html.Span(f'   {ch["n_files"]} models, {len(species)} species{note}{mode_note}',
                  style={'color': 'var(--text)', 'marginLeft': '10px'}),
    ])
    return (status, state + 1, opts, value) + tuple(grid_sync)


def _hdf5_angle_ui():
    """[angle options, angle value, wrap style, int-idef, ie-int-idef] for HDF5 intensities."""
    angles = state._simline.get('angles') or ()
    hidden = {'display': 'none', 'minWidth': '160px', 'marginRight': '12px'}
    if not angles:
        return [[], None, hidden, dash.no_update, dash.no_update]
    opts = [{'label': f' {a}\u00B0', 'value': a} for a in angles]
    return [opts, state._simline['angle'], {**hidden, 'display': 'block'}, dash.no_update, dash.no_update]


@app.callback(
    Output('simline-state', 'data', allow_duplicate=True),
    Input('hdf5-angle', 'value'),
    State('simline-state', 'data'),
    prevent_initial_call=True,
)
def handle_hdf5_angle(angle, state):
    """Switch the Meudon viewing angle used for HDF5 line intensities."""
    if not angle or not state._simline.get('angles') or angle == state._simline.get('angle'):
        raise PreventUpdate
    state._hdf5_line_angle = angle
    _load_hdf5_simline()
    if state._overlay and state._simline_overlay.get('from_hdf5'):
        state._simline_overlay = scan_simline_hdf5(
            state._overlay['files'], state._overlay['directory'], build_by_non_atten=True)
    return (state or 0) + 1


def _simline_species_ui(species, cur_species, cur_ie_species, cur_sp_species):
    """Intensity species dropdowns: [int opts, value, ie opts, value, sp opts, value]."""
    preferred = [s for s in ('CO', '13CO', 'C18O', 'HCO+', 'N2H+', 'CS', 'HCN', 'C+', 'CI')
                 if s in species]
    rest = sorted(s for s in species if s not in preferred)
    opts = [{'label': s, 'value': s} for s in preferred + rest]
    default_sp = (SIMLINE_DEFAULT_SPECIES if SIMLINE_DEFAULT_SPECIES in species
                  else (species[0] if species else None))
    kept_species = [s for s in _as_str_list(cur_species) if s in species]
    value = kept_species or ([default_sp] if default_sp else [])
    ie_default = value[0] if value else None
    ie_value = cur_ie_species if cur_ie_species in species else ie_default
    sp_value = cur_sp_species if cur_sp_species in species else ie_default
    return [opts, value, opts, ie_value, opts, sp_value]


@app.callback(
    [Output('simline-status', 'children'),
     Output('simline-state', 'data'),
     Output('int-species', 'options'),
     Output('int-species', 'value'),
     Output('ie-int-species', 'options'),
     Output('ie-int-species', 'value'),
     Output('sp-species', 'options'),
     Output('sp-species', 'value')]
    + _grid_sync_outputs,
    Input('btn-load-simline', 'n_clicks'),
    Input('btn-clear-simline', 'n_clicks'),
    State('simline-dir-input', 'value'),
    State('simline-recursive-check', 'value'),
    State('simline-state', 'data'),
    State('int-species', 'value'),
    State('ie-int-species', 'value'),
    State('sp-species', 'value'),
    prevent_initial_call=True,
)
def handle_simline(n_load, n_clear, directory, recursive, state,
                   cur_species, cur_ie_species, cur_sp_species):
    trigger = dash.callback_context.triggered[0]['prop_id'] if dash.callback_context.triggered else ''
    state = (state or 0)
    no_grid_sync = [dash.no_update] * _N_GRID_SYNC

    if trigger.startswith('btn-clear-simline'):
        was_simline_only = bool(state._grid and state._grid.get('simline_only'))
        clear_simline()
        clear_simline_only_grid()
        grid_sync = _empty_grid_sync(loaded=False) if was_simline_only else no_grid_sync
        msg = 'Line intensities cleared.'
        if _grid_has_hdf5():
            _load_hdf5_simline()
        if state._simline:
            msg += '  Using intensities from the loaded HDF5 grid.'
        return ([html.Span(msg, style={'color': 'var(--text-muted)'}), state + 1]
                + _simline_species_ui(state._simline.get('species', []),
                                      cur_species, cur_ie_species, cur_sp_species)
                + grid_sync)

    try:
        sl = scan_simline(directory or '', recursive=bool(recursive))
    except Exception as exc:
        return ([html.Span(f'\u2717  {exc}',
                           style={'color': '#d62728', 'fontWeight': '600'}),
                state + 1, [], [], [], None, [], None]
                + no_grid_sync)

    bootstrapped = bootstrap_grid_from_simline()


    note = f'  ({sl["n_skipped"]} skipped)' if sl['n_skipped'] else ''
    pv_note = ''
    if sl.get('n_pv_files'):
        pv_note = f', {sl["n_pv_files"]} PV FITS'
    mode_note = ''
    if bootstrapped:
        cube = ' \u00D7 '.join(
            f'{len(state._grid["axis_tokens"][p["key"]])} {p["name"].split()[0]}'
            for p in PARAM_DEFS if len(state._grid['axis_tokens'][p['key']]) > 1
        ) or 'single model'
        mode_note = f'   \u2014   grid from filenames: {cube}  (line-intensity-only mode)'
    elif _grid_has_hdf5():
        mode_note = '   \u2014   using loaded HDF5 grid axes'
    grid_sync = (_grid_sync_from_axis_tokens(state._grid['axis_tokens']) if bootstrapped
                 else no_grid_sync)
    status = html.Span([
        html.Span('\u2713  Lines ', style={'color': '#9467bd', 'fontWeight': '700'}),
        html.Code(sl['directory']),
        html.Span(f'   {sl["n_files"]} files, {len(sl["species"])} species{pv_note}{note}{mode_note}',
                  style={'color': 'var(--text)', 'marginLeft': '10px'}),
    ])
    return ([status, state + 1]
            + _simline_species_ui(sl['species'], cur_species, cur_ie_species, cur_sp_species)
            + grid_sync)


@app.callback(
    Output('int-transition-rows', 'children'),
    Input('int-species', 'value'),
    Input('int-idef', 'value'),
    Input('simline-state', 'data'),
    State('int-transition', 'data'),
)
def build_int_transition_rows(species, idef, _state, current):
    """One labelled transition dropdown (+ Add all) per selected species."""
    if not state._simline:
        return []
    idef = idef or SIMLINE_DEFAULT_IDEF
    current = set(_as_str_list(current))
    rows = []
    for sp in _as_str_list(species):
        opts = [{'label': o['label'], 'value': f"{sp}||{o['value']}"}
                for o in _simline_transition_options(sp, idef)]
        kept = [o['value'] for o in opts if o['value'] in current]
        value = kept or ([opts[0]['value']] if opts else [])
        rows.append(html.Div([
            html.Label(f'{sp} transitions', style={**_CTRL_LABEL, 'minWidth': '140px',
                                                   'marginBottom': '0'}),
            dcc.Dropdown(id={'role': 'int-tr', 'sp': sp}, options=opts, value=value,
                         multi=True, placeholder='No transitions', style={
                             'fontSize': '13px', 'flex': '1', 'minWidth': '220px'}),
            html.Button('Add all', id={'role': 'int-tr-all', 'sp': sp}, n_clicks=0,
                        className='btn btn-primary btn-sm', style={'marginLeft': '8px'}),
        ], style={'display': 'flex', 'alignItems': 'center', 'gap': '8px',
                  'marginBottom': '6px'}))
    return rows


@app.callback(
    Output('int-transition', 'data'),
    Input({'role': 'int-tr', 'sp': ALL}, 'value'),
)
def collect_int_transitions(values):
    return [v for vals in values for v in (vals or [])]


@app.callback(
    Output({'role': 'int-tr', 'sp': MATCH}, 'value'),
    Input({'role': 'int-tr-all', 'sp': MATCH}, 'n_clicks'),
    State({'role': 'int-tr', 'sp': MATCH}, 'options'),
    prevent_initial_call=True,
)
def add_all_int_transitions(n_clicks, options):
    if not n_clicks or not options:
        raise PreventUpdate
    return [o['value'] for o in options]


@app.callback(
    Output('ie-int-transition', 'options'),
    Output('ie-int-transition', 'value'),
    Input('ie-int-species', 'value'),
    Input('ie-int-idef', 'value'),
    Input('simline-state', 'data'),
    State('ie-int-transition', 'value'),
)
def update_ie_int_transition(ie_species, ie_idef, _state, cur_ie_trans):
    if not state._simline:
        return [], None
    ie_opts = _simline_transition_options(
        ie_species, ie_idef or SIMLINE_DEFAULT_IDEF) if ie_species else []
    ie_dd = [{'label': o['label'], 'value': o['value']} for o in ie_opts]
    ie_valid = {o['value'] for o in ie_opts}
    ie_value = cur_ie_trans if cur_ie_trans in ie_valid else _default_simline_transition(
        ie_species, ie_idef)
    return ie_dd, ie_value


@app.callback(
    Output('sp-transition', 'options'),
    Output('sp-transition', 'value'),
    _slider_value_inputs
    + [Input('sp-species', 'value'),
       Input('sp-quantity', 'value'),
       Input('simline-state', 'data')],
    State('sp-transition', 'value'),
)
def update_sp_transition(*args_in):
    values = list(args_in[:N_PARAMS])
    species, quantity, _state = args_in[N_PARAMS:N_PARAMS + 3]
    cur_trans = args_in[-1]
    if not state._simline or not species:
        return [], []
    tokens = _tokens_from_values(values)
    opts = _sp_transition_options(tokens, species, quantity=quantity or SIMLINE_DEFAULT_PV_QUANTITY)
    dd_opts = [{'label': o['label'], 'value': o['value']} for o in opts]
    valid = {o['value'] for o in opts}
    if isinstance(cur_trans, list):
        kept = [t for t in cur_trans if t in valid]
    elif cur_trans in valid:
        kept = [cur_trans]
    else:
        kept = []
    if not kept and opts:
        kept = [opts[0]['value']]
    return dd_opts, kept


@app.callback(
    Output('obs-gauss-params', 'children'),
    Input('obs-n-gauss', 'value'),
    State({'type': 'obs-g-amp', 'index': ALL}, 'value'),
    State({'type': 'obs-g-v0', 'index': ALL}, 'value'),
    State({'type': 'obs-g-fwhm', 'index': ALL}, 'value'),
)
def update_obs_gauss_rows(n, amps, centers, fwhms):
    return _gaussian_guess_rows('obs', n, amps, centers, fwhms)


@app.callback(
    Output('plot-sp-spectrum', 'figure'),
    Output('sp-fit-summary', 'children'),
    _slider_value_inputs
    + [Input('sp-species', 'value'),
       Input('sp-transition', 'value'),
       Input('sp-positions', 'value'),
       Input('sp-quantity', 'value'),
       Input('obs-fits-path', 'value'),
       Input('obs-hdu', 'value'),
       Input('obs-row-mode', 'value'),
       Input('obs-row-index', 'value'),
       Input('obs-v-low', 'value'),
       Input('obs-v-high', 'value'),
       Input('obs-n-gauss', 'value'),
       Input('obs-overlay', 'value'),
       Input('obs-fit', 'value'),
       Input({'type': 'obs-g-amp', 'index': ALL}, 'value'),
       Input({'type': 'obs-g-v0', 'index': ALL}, 'value'),
       Input({'type': 'obs-g-fwhm', 'index': ALL}, 'value'),
       Input('obs-g-lock', 'value'),
       Input('simline-state', 'data'),
       Input('plot-theme', 'value')],
    prevent_initial_call=True,
)
def update_sp_spectrum(*args_in):
    values = list(args_in[:N_PARAMS])
    (species, transition, positions_text, pv_quantity, obs_path, obs_hdu, obs_row_mode,
     obs_row_index, obs_v_low, obs_v_high, obs_n_gauss,
     obs_overlay, obs_fit, gauss_amps, gauss_centers, gauss_fwhms, gauss_lock,
     _state, plot_theme) = args_in[N_PARAMS:]
    fig, summary, _err = fig_spectra_plot(
        values, species, transition, positions_text,
        obs_path=obs_path, obs_hdu=obs_hdu, obs_row_mode=obs_row_mode or 'mean',
        obs_row_index=obs_row_index, obs_v_low=obs_v_low, obs_v_high=obs_v_high,
        obs_n_gauss=obs_n_gauss,
        obs_overlay='on' in (obs_overlay or []),
        obs_fit='on' in (obs_fit or []),
        pv_quantity=pv_quantity or SIMLINE_DEFAULT_PV_QUANTITY,
        theme=_parse_plot_theme(plot_theme),
        gauss_amps=gauss_amps, gauss_centers=gauss_centers, gauss_fwhms=gauss_fwhms,
        gauss_lock=_lock_filled(gauss_lock),
    )
    return fig, summary if summary is not None else html.Div()


@app.callback(
    Output('plot-sp-pv', 'figure'),
    _slider_value_inputs
    + [Input('sp-species', 'value'),
       Input('sp-transition', 'value'),
       Input('sp-pos-min', 'value'),
       Input('sp-pos-max', 'value'),
       Input('sp-zscale', 'value'),
       Input('sp-colorscale', 'value'),
       Input('sp-quantity', 'value'),
       Input('simline-state', 'data'),
       Input('plot-theme', 'value')],
    prevent_initial_call=True,
)
def update_sp_pv(*args_in):
    values = list(args_in[:N_PARAMS])
    (species, transition, pos_min, pos_max, zscale,
     colorscale, pv_quantity, _state, plot_theme) = args_in[N_PARAMS:]
    if isinstance(transition, list):
        transition = transition[0] if transition else None
    return fig_simline_pv(
        values, species, transition, pos_min, pos_max,
        zscale or 'linear', _parse_grid_colorscale(colorscale),
        pv_quantity=pv_quantity or SIMLINE_DEFAULT_PV_QUANTITY,
        theme=_parse_plot_theme(plot_theme),
    )


@app.callback(
    Output('cv-file', 'options'),
    Output('cv-file', 'value'),
    Input('cv-path', 'value'),
    State('cv-file', 'value'),
)
def update_cv_file_list(path, current):
    opts = cv.list_cube_fits(path or '')
    if not opts:
        return [], None
    values = {o['value'] for o in opts}
    if current in values:
        return opts, current
    return opts, opts[0]['value']


@app.callback(
    Output('cv-hdu', 'value'),
    Input('cv-file', 'value'),
    prevent_initial_call=True,
)
def update_cv_hdu(path):
    if not path or not os.path.isfile(os.path.expanduser(str(path))):
        raise PreventUpdate
    return cv.default_hdu_index(path)


def _cv_numeric_circle(cube, ra_arcsec, dec_arcsec, radius, unit, distance_pc):
    """Circle region from typed numbers (KoSens ``_draw_pc_circles``: map centre, pc radius)."""
    ra_ax, dec_ax = np.asarray(cube.ra_axis_arcmin, float), np.asarray(cube.dec_axis_arcmin, float)
    x = float(ra_arcsec) / 60.0 if ra_arcsec is not None else 0.5 * (ra_ax.min() + ra_ax.max())
    y = float(dec_arcsec) / 60.0 if dec_arcsec is not None else 0.5 * (dec_ax.min() + dec_ax.max())
    if radius is None or radius <= 0:
        bmaj = (cube.header_extras or {}).get('BMAJ')
        r_arcsec = 0.5 * float(bmaj) * 3600.0 if bmaj else 2.0 * cube.grid_step_arcsec
    elif unit == 'pc':
        r_arcsec = cv.physical_radius_arcsec(radius, distance_pc)
    else:
        r_arcsec = float(radius)
    return cv.circle_shape(x, y, r_arcsec / 60.0)


@app.callback(
    Output('pr-dom-species', 'options'),
    Output('pr-dom-species', 'value'),
    Input('pr-state', 'data'),
    State('pr-dom-species', 'value'),
    prevent_initial_call=True,
)
def sync_probe_dominance_species(_state, current):
    grids = (state._probe_results or {}).get('grids') or {}
    species = [s for s in grids if '/' not in str(s)]
    kept = [s for s in _as_str_list(current) if s in grids]
    return [{'label': s, 'value': s} for s in grids], kept or species[:4]


_PR_DOM_COLS = [
    ('species', 'Species', ''), ('slice', 'n_H', 'phys'),
    ('frac_cr', 'CR-dominated', 'pct'), ('frac_fuv', 'FUV-dominated', 'pct'),
    ('frac_mixed', 'Mixed', 'pct'), ('valid_frac', 'Valid', 'pct'),
    ('range_log_X', 'range log X', 'err'), ('median_abs_S_zeta', 'med |S_ζ|', 'err'),
    ('median_abs_S_chi', 'med |S_χ|', 'err'), ('median_iso_slope', 'iso slope', 'err'),
]


@app.callback(
    Output('pr-plot-dominance', 'figure'),
    Output('pr-dominance-table', 'children'),
    Input('pr-dom-species', 'value'),
    Input('pr-dom-slices', 'value'),
    Input('pr-dom-baseline', 'value'),
    Input('pr-dom-ratio', 'value'),
    Input('pr-dom-minab', 'value'),
    Input('pr-dom-smooth', 'value'),
    Input('plot-theme', 'value'),
    prevent_initial_call=True,
)
def update_probe_dominance(species, slices_text, baseline, ratio, min_ab, smooth, plot_theme):
    theme = _parse_plot_theme(plot_theme)
    grids = (state._probe_results or {}).get('grids') or {}
    species = [s for s in _as_str_list(species) if s in grids]
    if not grids or not species:
        return placeholder_fig('Compute a ranking, then pick species', theme=theme), ''
    slices = []
    for part in str(slices_text or '').replace(';', ',').split(','):
        try:
            if float(part) > 0:
                slices.append(float(part))
        except ValueError:
            continue
    slices = slices or [1e3, 1e5]
    panels, rows = pr.cr_fuv_dominance(
        grids, species, slice_values=slices,
        dominance_ratio=float(ratio or 3.0),
        min_abundance=float(min_ab) if min_ab is not None else pr.DEFAULT_MIN_ABUNDANCE,
        baseline_dex=float(baseline or 1.0), smooth=bool(smooth and 'on' in smooth))
    fig = pr.fig_cr_fuv_dominance(panels, species, len(slices),
                                  theme_colors=_theme_colors(theme), fmt=format_species_html)
    if fig is None:
        return placeholder_fig('The ranking grids have no (χ₀, ζ) plane', theme=theme), ''
    return fig, _probe_table(rows, _PR_DOM_COLS, max_rows=200)


@app.callback(
    Output('ai-obs-download', 'data'),
    Input('ai-obs-csv', 'n_clicks'),
    Input('ai-obs-compact', 'n_clicks'),
    Input('ai-obs-tex', 'n_clicks'),
    State('ai-d-grid', 'value'),
    prevent_initial_call=True,
)
def download_observer_table(_n_csv, _n_compact, _n_tex, d_grid):
    tab = (((state._atten_results or {}).get('workflow') or {}).get('observer') or {}).get(
        d_grid or 'native')
    if tab is None or not len(tab):
        raise PreventUpdate
    if dash.callback_context.triggered_id == 'ai-obs-tex':
        return dcc.send_string(ac.observer_table_tex(tab), 'observer_error_table_condensed.tex')
    if dash.callback_context.triggered_id == 'ai-obs-compact':
        return dcc.send_data_frame(ac.observer_compact(tab).to_csv,
                                   'observer_error_table_compact.csv', index=False)
    return dcc.send_data_frame(tab.to_csv, 'observer_error_table.csv', index=False)


@app.callback(
    Output('cv-selection', 'data'),
    Input('cv-file', 'value'),
    Input('cv-hdu', 'value'),
    Input('plot-cv-map', 'clickData'),
    Input('plot-cv-map', 'selectedData'),
    Input('plot-cv-map', 'relayoutData'),
    Input('cv-add-circle', 'n_clicks'),
    Input('cv-clear-regions', 'n_clicks'),
    State('cv-v-low', 'value'),
    State('cv-v-high', 'value'),
    State('cv-map-metric', 'value'),
    State('cv-channel', 'value'),
    State('cv-selection', 'data'),
    State('cv-circ-ra', 'value'),
    State('cv-circ-dec', 'value'),
    State('cv-circ-r', 'value'),
    State('cv-circ-unit', 'value'),
    State('cv-circ-dist', 'value'),
    prevent_initial_call=True,
)
def update_cv_selection(path, hdu, click_data, selected_data, relayout, _n_add, _n_clear,
                        v_low, v_high, metric, channel_index, current,
                        circ_ra, circ_dec, circ_r, circ_unit, circ_dist):
    trig = dash.callback_context.triggered[0]['prop_id'] if dash.callback_context.triggered else ''
    cube, err = _load_cv_cube(path, hdu)
    if cube is None:
        return None
    shapes = list((current or {}).get('shapes') or [])

    if trig.startswith('cv-clear-regions'):
        trig = 'cv-file'  # back to the brightest pixel
    elif trig.startswith('cv-add-circle') or trig.endswith('relayoutData'):
        if trig.startswith('cv-add-circle'):
            try:
                shapes.append(_cv_numeric_circle(cube, circ_ra, circ_dec, circ_r,
                                                 circ_unit, circ_dist))
            except ValueError:
                raise PreventUpdate
        else:
            new = cv.apply_relayout_shapes(relayout, shapes)
            if new is None:
                raise PreventUpdate  # zoom / pan only
            shapes = new
        if not shapes:
            trig = 'cv-file'
        else:
            rows = cv.rows_in_shapes(cube, shapes)
            sky = cv.selection_sky(cube, rows) if rows else {}
            return {'kind': 'region', 'rows': rows, 'shapes': shapes,
                    'iy': sky.get('iy'), 'ix': sky.get('ix')}

    if trig.startswith('cv-file') or trig.startswith('cv-hdu'):
        try:
            if _cv_map_metric(metric) in ('channel', 'chan', 'plane'):
                map2d = cv.channel_map(cube, channel_index)
            else:
                lo, hi = _cv_velocity_window(v_low, v_high)
                map2d = cv.collapse_map(
                    cube, lo, hi, metric=metric or DEFAULT_CUBE_MAP_METRIC)
            peak = cv.peak_cell(cube, map2d)
        except Exception:
            peak = None
        if peak is None:
            return None
        iy, ix, row = peak
        return {'kind': 'peak', 'rows': [row], 'iy': iy, 'ix': ix}

    if trig.endswith('selectedData') and selected_data and selected_data.get('points'):
        rows = cv.rows_from_selected_points(selected_data['points'], cube)
        if not rows:
            raise PreventUpdate
        sky = cv.selection_sky(cube, rows)
        return {
            'kind': 'region' if len(rows) > 1 else 'pixel',
            'rows': rows,
            'iy': sky.get('iy'),
            'ix': sky.get('ix'),
        }

    if trig.endswith('clickData') and click_data and click_data.get('points'):
        parsed = cv.parse_click_point(click_data['points'][0], cube)
        if parsed is None:
            raise PreventUpdate
        iy, ix, row = parsed
        return {'kind': 'pixel', 'rows': [row], 'iy': iy, 'ix': ix}

    raise PreventUpdate


@app.callback(
    Output('cv-channel', 'max'),
    Output('cv-channel', 'value'),
    Output('cv-channel', 'marks'),
    Output('cv-channel', 'disabled'),
    Input('cv-file', 'value'),
    Input('cv-hdu', 'value'),
    Input('cv-chan-prev', 'n_clicks'),
    Input('cv-chan-next', 'n_clicks'),
    State('cv-channel', 'value'),
)
def update_cv_channel(path, hdu, n_prev, n_next, current):
    cube, err = _load_cv_cube(path, hdu)
    if cube is None or cube.nchan < 1:
        return 0, 0, {0: '0'}, True
    last = cube.nchan - 1
    trig = getattr(dash.callback_context, 'triggered_id', None)
    if trig in ('cv-chan-prev', 'cv-chan-next') and cube.nchan > 1:
        cur = cv.clamp_channel(cube, current)
        if trig == 'cv-chan-prev':
            val = (cur - 1) % cube.nchan
        else:
            val = (cur + 1) % cube.nchan
    else:
        val = cv.default_channel_index(cube)
    return last, val, _cv_channel_marks(cube.nchan), cube.nchan <= 1


@app.callback(
    Output('cv-channel-label', 'children'),
    Input('cv-file', 'value'),
    Input('cv-hdu', 'value'),
    Input('cv-channel', 'value'),
)
def update_cv_channel_label(path, hdu, channel_index):
    cube, err = _load_cv_cube(path, hdu)
    if cube is None:
        return err or 'Load a cube to browse channels'
    return cv.channel_label(cube, channel_index)


@app.callback(
    Output('plot-cv-map', 'figure'),
    Input('cv-file', 'value'),
    Input('cv-hdu', 'value'),
    Input('cv-map-metric', 'value'),
    Input('cv-v-low', 'value'),
    Input('cv-v-high', 'value'),
    Input('cv-colorscale', 'value'),
    Input('cv-zscale', 'value'),
    Input('cv-selection', 'data'),
    Input('cv-spec-mode', 'value'),
    Input('cv-channel', 'value'),
    Input('plot-theme', 'value'),
)
def update_cv_map(path, hdu, metric, v_low, v_high, colorscale, zscale,
                  selection, spec_mode, channel_index, plot_theme):
    return fig_cube_map(
        path, hdu, metric, v_low, v_high,
        _parse_grid_colorscale(colorscale), zscale or 'linear',
        selection=selection, spec_mode=spec_mode or DEFAULT_CUBE_SPEC_MODE,
        theme=_parse_plot_theme(plot_theme),
        channel_index=channel_index,
    )


@app.callback(
    Output('plot-cv-ppv', 'figure'),
    Input('cv-file', 'value'),
    Input('cv-hdu', 'value'),
    Input('cv-colorscale', 'value'),
    Input('plot-theme', 'value'),
    Input('cv-ppv-overlays', 'value'),
)
def update_cv_ppv(path, hdu, colorscale, plot_theme, overlays):
    return fig_cube_ppv(
        path, hdu, _parse_grid_colorscale(colorscale),
        theme=_parse_plot_theme(plot_theme), overlays=overlays,
    )


@app.callback(
    Output('cv-ppv-overlays', 'options'),
    Input('cv-ppv-ovl-path', 'value'),
    Input('cv-path', 'value'),
    Input('cv-file', 'value'),
    State('cv-ppv-overlays', 'value'),
)
def update_cv_ppv_overlay_options(ovl_path, main_path, main_file, selected):
    """Cubes in the overlay folder (default: the main cube's folder), minus the main
    cube; already-picked cubes stay listed so overlays can mix folders."""
    opts = cv.list_cube_fits(ovl_path or main_path or '')
    opts = [o for o in opts if o['value'] != main_file]
    listed = {o['value'] for o in opts}
    for p in selected or []:
        if p not in listed and p != main_file:
            opts.append({'label': f'{os.path.basename(p)}  —  '
                                  f'{cv.species_label_from_path(p)}  ({os.path.dirname(p)})',
                         'value': p})
    return opts


@app.callback(
    Output('plot-cv-chmaps', 'figure'),
    Input('cv-file', 'value'),
    Input('cv-hdu', 'value'),
    Input('cv-chmap-vstart', 'value'),
    Input('cv-chmap-vend', 'value'),
    Input('cv-chmap-bin', 'value'),
    Input('cv-colorscale', 'value'),
    Input('cv-zscale', 'value'),
    Input('plot-theme', 'value'),
)
def update_cv_chmaps(path, hdu, v_start, v_end, bin_kms, colorscale, zscale, plot_theme):
    return fig_cube_channel_maps(
        path, hdu, v_start, v_end, bin_kms,
        _parse_grid_colorscale(colorscale), zscale or 'linear',
        theme=_parse_plot_theme(plot_theme),
    )


@app.callback(
    Output('plot-cv-pvcut', 'figure'),
    Input('cv-file', 'value'),
    Input('cv-hdu', 'value'),
    Input('cv-pv-ra0', 'value'),
    Input('cv-pv-dec0', 'value'),
    Input('cv-pv-ra1', 'value'),
    Input('cv-pv-dec1', 'value'),
    Input('cv-pv-width', 'value'),
    Input('cv-v-low', 'value'),
    Input('cv-v-high', 'value'),
    Input('cv-colorscale', 'value'),
    Input('cv-zscale', 'value'),
    Input('plot-theme', 'value'),
)
def update_cv_pvcut(path, hdu, ra0, dec0, ra1, dec1, width, v_low, v_high,
                    colorscale, zscale, plot_theme):
    return fig_cube_pv_cut(
        path, hdu, ra0, dec0, ra1, dec1, width, v_low, v_high,
        _parse_grid_colorscale(colorscale), zscale or 'linear',
        theme=_parse_plot_theme(plot_theme),
    )


def pv_cut_from_relayout(relayout, current):
    """New (ra0, dec0, ra1, dec1) from a PV-map relayout event, or None if unrelated.

    Dragging the cut gives ``shapes[0].x0`` ... keys (only the moved end when an
    endpoint is dragged); drawing with the line tool gives the full ``shapes``
    list, whose last map-panel line becomes the cut.
    """
    if not relayout:
        return None
    shapes = relayout.get('shapes')
    if isinstance(shapes, list):
        lines = [sh for sh in shapes if sh.get('type') == 'line'
                 and sh.get('xref', 'x') == 'x' and sh.get('yref', 'y') == 'y']
        if not lines:
            return None
        sh = lines[-1]
        new = [sh.get('x0'), sh.get('y0'), sh.get('x1'), sh.get('y1')]
    else:
        keys = ('shapes[0].x0', 'shapes[0].y0', 'shapes[0].x1', 'shapes[0].y1')
        if not any(k in relayout for k in keys):
            return None
        new = [relayout.get(k, c) for k, c in zip(keys, current)]
    if any(_cv_float(x) is None for x in new):
        return None
    return tuple(round(float(x), 3) for x in new)


@app.callback(
    Output('cv-pv-ra0', 'value'),
    Output('cv-pv-dec0', 'value'),
    Output('cv-pv-ra1', 'value'),
    Output('cv-pv-dec1', 'value'),
    Input('plot-cv-pvcut', 'relayoutData'),
    State('cv-pv-ra0', 'value'),
    State('cv-pv-dec0', 'value'),
    State('cv-pv-ra1', 'value'),
    State('cv-pv-dec1', 'value'),
    State('cv-file', 'value'),
    State('cv-hdu', 'value'),
    prevent_initial_call=True,
)
def update_cv_pv_inputs(relayout, ra0, dec0, ra1, dec1, path, hdu):
    current = [ra0, dec0, ra1, dec1]
    if any(_cv_float(x) is None for x in current):
        # inputs still on 'auto': the shape being dragged is the default cut
        cube, _err = _load_cv_cube(path, hdu)
        if cube is None:
            raise PreventUpdate
        (a, b), (c, d) = cv.default_pv_cut(cube)
        current = [a, b, c, d]
    new = pv_cut_from_relayout(relayout, current)
    if new is None:
        raise PreventUpdate
    return new


@app.callback(
    Output('cv-gauss-params', 'children'),
    Input('cv-n-gauss', 'value'),
    State({'type': 'cv-g-amp', 'index': ALL}, 'value'),
    State({'type': 'cv-g-v0', 'index': ALL}, 'value'),
    State({'type': 'cv-g-fwhm', 'index': ALL}, 'value'),
)
def update_cv_gauss_rows(n, amps, centers, fwhms):
    return _gaussian_guess_rows('cv', n, amps, centers, fwhms)


@app.callback(
    Output('plot-cv-spectrum', 'figure'),
    Output('cv-stats', 'children'),
    Output('cv-line-table', 'children'),
    # same-callback circular outputs: fitted numbers go back into the boxes left
    # on auto (Dash allows this within one callback and does not re-trigger it)
    Output({'type': 'cv-g-amp', 'index': ALL}, 'value'),
    Output({'type': 'cv-g-v0', 'index': ALL}, 'value'),
    Output({'type': 'cv-g-fwhm', 'index': ALL}, 'value'),
    Output('cv-g-shown', 'data'),
    Input('cv-file', 'value'),
    Input('cv-hdu', 'value'),
    Input('cv-selection', 'data'),
    Input('cv-spec-mode', 'value'),
    Input('cv-v-low', 'value'),
    Input('cv-v-high', 'value'),
    Input('cv-n-gauss', 'value'),
    Input('cv-fit', 'value'),
    Input({'type': 'cv-g-amp', 'index': ALL}, 'value'),
    Input({'type': 'cv-g-v0', 'index': ALL}, 'value'),
    Input({'type': 'cv-g-fwhm', 'index': ALL}, 'value'),
    Input('cv-g-lock', 'value'),
    Input('cv-xaxis', 'value'),
    Input('cv-linecat', 'value'),
    Input('cv-mark-lines', 'value'),
    Input('cv-v-source', 'value'),
    Input('cv-eu-max', 'value'),
    Input('cv-channel', 'value'),
    Input('plot-theme', 'value'),
    Input('cv-g-reset', 'n_clicks'),
    State('cv-g-shown', 'data'),
)
def update_cv_spectrum(path, hdu, selection, spec_mode, v_low, v_high, n_gauss, do_fit,
                       gauss_amps, gauss_centers, gauss_fwhms, gauss_lock,
                       xaxis, linecat, mark_lines, v_source, eu_max,
                       channel_index, plot_theme, _reset, shown):
    # all triggers, not just the first: typing in a box then clicking Reset commits
    # the box (blur) in the same update as the click
    reset = any(t.get('prop_id', '').startswith('cv-g-reset.')
                for t in dash.callback_context.triggered or [])
    columns = [gauss_amps, gauss_centers, gauss_fwhms]
    if reset:  # Reset to auto: drop the user's numbers, refit from auto-guesses
        guesses = [[None] * len(c) for c in columns]
    else:
        guesses = user_guesses(columns, shown)
    fig, summary, line_table, fit_guess = fig_cube_spectrum(
        path, hdu, selection, v_low, v_high, n_gauss,
        do_fit='on' in (do_fit or []),
        theme=_parse_plot_theme(plot_theme),
        gauss_amps=guesses[0], gauss_centers=guesses[1], gauss_fwhms=guesses[2],
        gauss_lock=_lock_filled(gauss_lock),
        xaxis=xaxis or 'velocity',
        line_catalog=linecat or DEFAULT_CUBE_LINECAT,
        mark_lines='on' in (mark_lines or []),
        v_source=v_source if v_source is not None else 0.0,
        eu_max=eu_max if eu_max is not None else 150.0,
        spec_mode=spec_mode or DEFAULT_CUBE_SPEC_MODE,
        channel_index=channel_index,
    )
    boxes, shown_new = guess_boxes_after_fit(fit_guess, columns, shown, reset=reset)
    return (fig,
            summary if summary is not None else html.Div(),
            line_table if line_table is not None else html.Div(),
            *boxes, shown_new)


@app.callback(
    _int_slice_label_outputs + _int_slice_fixed_label_outputs + _int_slice_value_style_outputs,
    _int_slice_slider_inputs
    + [Input('grid-loaded', 'data'), Input('simline-state', 'data')],
)
def update_int_slice_labels(*args_in):
    return _update_slice_label_bundle(list(args_in[:len(SLICE_PLANES)]))


@app.callback(
    _int_rgb_slice_label_outputs + _int_rgb_slice_fixed_label_outputs
    + _int_rgb_slice_value_style_outputs,
    _int_rgb_slice_slider_inputs
    + [Input('grid-loaded', 'data'), Input('simline-state', 'data')],
)
def update_int_rgb_slice_labels(*args_in):
    return _update_slice_label_bundle(list(args_in[:len(SLICE_PLANES)]))


@app.callback(
    _int_spag_slice_label_outputs + _int_spag_slice_fixed_label_outputs
    + _int_spag_slice_value_style_outputs,
    _int_spag_slice_slider_inputs
    + [Input('grid-loaded', 'data'), Input('simline-state', 'data')],
)
def update_int_spag_slice_labels(*args_in):
    return _update_slice_label_bundle(list(args_in[:len(SLICE_PLANES)]))


def _ie_slice_token(plane, idx):
    tokens = state._grid['axis_tokens'][plane['slice']]
    try:
        return tokens[int(idx)]
    except (IndexError, TypeError, ValueError):
        return tokens[0]


def _ie_quantity_unit(quantity):
    if quantity in ('tgas', 'tgas_col'):
        return 'K'
    if quantity == 'tdust':
        return 'K'
    if quantity == 'nh':
        return 'cm^-3'
    if quantity == 'xe':
        return 'n(e-)/nH'
    if quantity == 'atten_mass_frac':
        return 'M_att/M_clump'
    if quantity.startswith('species:'):
        return 'rel. abund.'
    if quantity.startswith('cdens:'):
        return 'cm^-2'
    return ''


@app.callback(
    _ie_slice_label_outputs + _ie_slice_fixed_label_outputs + _ie_plane_title_outputs,
    _ie_slice_slider_inputs
    + [Input('grid-loaded', 'data'), Input('simline-state', 'data')],
)
def update_ie_slice_labels(*args_in):
    n = len(SLICE_PLANES)
    slice_indices = list(args_in[:n])
    if not state._grid:
        empty = [''] * n
        return empty + empty + empty
    labels, fixed_labels, titles = [], [], []
    for plane, idx in zip(active_slice_planes(), slice_indices):
        fixed, val, _ = _slice_axis_ui(plane, idx)
        fixed_labels.append(fixed)
        labels.append(val)
        titles.append(_plane_title_plain(plane['x'], plane['y']) if plane.get('active') else '')
    return labels + fixed_labels + titles


def _ie_analyze_slice(x_phys, y_phys, Z, xdef, ydef, ie_cfg):
    """``(interpolation result, None)``, or ``(None, reason)`` when the slice can't be analysed."""
    if not np.any(np.isfinite(Z)):
        return None, None
    try:
        return gi.analyze_slice_interpolation(
            x_phys, y_phys, Z,
            x_logscale=xdef['logscale'],
            y_logscale=ydef['logscale'],
            **ie_cfg,
        ), None
    except gi.SliceTooSmallError as exc:
        return None, str(exc)


@app.callback(
    _ie_abund_outputs + _ie_int_outputs + _ie_abund_wrap_outputs + _ie_int_wrap_outputs,
    [Input('ie-quantity', 'value'),
     Input('ie-int-species', 'value'),
     Input('ie-int-transition', 'value'),
     Input('ie-int-idef', 'value'),
     Input('ie-flux-scale', 'value'),
     Input('grid-colorscale', 'value'),
     Input('plot-theme', 'value'),
     Input('ie-error-metric', 'value'),
     Input('ie-plot-contours', 'value'),
     Input('ie-decimation', 'value'),
     Input('ie-rel-threshold', 'value'),
     Input('grid-loaded', 'data'),
     Input('simline-state', 'data'),
     Input('ie-interp-ny', 'value'),
     Input('ie-interp-nx', 'value'),
     Input('ie-interp-x-lim', 'value'),
     Input('ie-interp-y-lim', 'value'),
     Input('ie-interp-method', 'value'),
     Input('ie-interp-clip', 'value')]
    + _slider_value_inputs
    + _ie_slice_slider_inputs,
    prevent_initial_call=True,
)
def update_ie_panels(*args_in):
    n_sl = N_PARAMS
    n_ie = len(_ie_slice_slider_inputs)
    n_fixed = len(args_in) - n_sl - n_ie
    slider_values = list(args_in[n_fixed:n_fixed + n_sl])
    slice_indices = list(args_in[n_fixed + n_sl:])
    (quantity, ie_species, ie_transition, ie_idef, flux_scale, grid_colorscale,
     plot_theme, error_metric, plot_contours, decimation, rel_threshold,
     _grid_loaded, _simline_state,
     interp_ny, interp_nx, interp_x_lim, interp_y_lim,
     interp_method, interp_clip) = args_in[:n_fixed]
    n = len(SLICE_PLANES)
    theme = _parse_plot_theme(plot_theme)
    colorscale = _parse_grid_colorscale(grid_colorscale)
    ie_cfg = _ie_analysis_config(
        interp_ny, interp_nx, interp_x_lim, interp_y_lim, interp_method, interp_clip,
        decimation, error_metric, rel_threshold,
    )
    zscale = flux_scale or 'log'
    err_metric = _parse_error_metric(error_metric)
    show_abund = bool(state._grid and quantity and _grid_has_hdf5())
    show_int = bool(state._grid and state._simline and ie_species and ie_transition is not None)

    abund_figs, int_figs = [], []
    abund_wrap, int_wrap = [], []
    wrap_show = {'display': 'block', 'marginBottom': '8px'}
    wrap_hide = {'display': 'none'}

    for plane, sidx in zip(active_slice_planes(), slice_indices):
        xdef = ydef = None
        if not plane.get('active'):
            # Single model / fewer varying axes: nothing to slice for this slot.
            abund_figs.append(placeholder_fig(theme=theme))
            int_figs.append(placeholder_fig(theme=theme))
            abund_wrap.append(wrap_hide)
            int_wrap.append(wrap_hide)
            continue
        if show_abund:
            slice_token = _ie_slice_token(plane, sidx)
            x_phys, y_phys, Z, xdef, ydef = _native_abundance_grid(
                plane, slice_token, quantity)
            result, too_small = _ie_analyze_slice(x_phys, y_phys, Z, xdef, ydef, ie_cfg)
            if result is not None:
                sk = plane['slice']
                sdef = _param_def(sk)
                slice_disp = _param_token_disp(sdef, slice_token)
                unit_l = _ie_quantity_unit(quantity)
                title = (f'Abundance / diagnostic &mdash; {_ie_plane_label(plane["id"])}'
                         f'<br><sup>{_quantity_label(quantity)}'
                         f'  (fixed {sdef["name"]} = {slice_disp})</sup>')
                abund_figs.append(fig_interpolation_comparison(
                    result, xdef, ydef, title=title, zscale=zscale,
                    color_map=colorscale,
                    error_metric=err_metric, plot_contours=plot_contours,
                    unit_label=unit_l or _quantity_label(quantity),
                    theme=theme,
                ))
                abund_wrap.append(wrap_show)
            else:
                abund_figs.append(placeholder_fig(too_small or 'No grid points for this slice',
                                                  theme=theme))
                abund_wrap.append(wrap_show)
        else:
            abund_figs.append(placeholder_fig('Load a main grid and pick a quantity', theme=theme))
            abund_wrap.append(wrap_hide)

        if show_int:
            slice_token = _ie_slice_token(plane, sidx)
            try:
                tidx = int(ie_transition)
            except (TypeError, ValueError):
                tidx = 0
            x_phys, y_phys, Z, xdef, ydef = _native_intensity_grid(
                plane, slice_token, ie_species, ie_idef or SIMLINE_DEFAULT_IDEF, tidx,
                slider_values=slider_values)
            result, too_small = _ie_analyze_slice(x_phys, y_phys, Z, xdef, ydef, ie_cfg)
            if result is not None:
                sk = plane['slice']
                sdef = _param_def(sk)
                slice_disp = _param_token_disp(sdef, slice_token)
                trans_rows = _simline_transition_options(ie_species, ie_idef)
                tlabel = trans_rows[tidx]['label'] if 0 <= tidx < len(trans_rows) else str(tidx)
                unit_l = _intensity_unit_label(ie_idef or SIMLINE_DEFAULT_IDEF)
                sp_html = format_species_html(ie_species)
                title = (f'Intensity &mdash; {_ie_plane_label(plane["id"])}'
                         f'<br><sup>{sp_html} {tlabel}'
                         f'  (fixed {sdef["name"]} = {slice_disp})</sup>')
                int_figs.append(fig_interpolation_comparison(
                    result, xdef, ydef, title=title, zscale=zscale,
                    color_map=colorscale,
                    error_metric=err_metric, plot_contours=plot_contours,
                    unit_label=unit_l,
                    theme=theme,
                ))
                int_wrap.append(wrap_show)
            else:
                int_figs.append(placeholder_fig(too_small or 'No line-intensity data for this slice',
                                                theme=theme))
                int_wrap.append(wrap_show)
        else:
            int_figs.append(placeholder_fig('Load line intensities and pick species / transition',
                                            theme=theme))
            int_wrap.append(wrap_hide)

    return abund_figs + int_figs + abund_wrap + int_wrap


@app.callback(
    _int_contour_outputs,
    [Input('int-species', 'value'),
     Input('int-idef', 'value'),
     Input('int-transition', 'data'),
     Input('int-zscale', 'value'),
     Input('simline-state', 'data'),
     Input('simline-overlay-state', 'data'),
     Input('int-shift-scan-direction', 'value'),
     Input('int-shift-match-rtol', 'value'),
     Input('int-interp-ny', 'value'),
     Input('int-interp-nx', 'value'),
     Input('int-interp-x-lim', 'value'),
     Input('int-interp-y-lim', 'value'),
     Input('int-interp-method', 'value'),
     Input('int-interp-clip', 'value'),
     Input('int-obs-boundary', 'value'),
     Input('int-extra-contours', 'value'),
     Input('int-extra-contour-color', 'value'),
     Input('plot-theme', 'value'),
     Input('grid-colorscale', 'value')]
    + _slider_value_inputs
    + _int_slice_slider_inputs,
    prevent_initial_call=True,
)
def update_intensity_contours(*args_in):
    n_sl = N_PARAMS
    n_int = len(_int_slice_slider_inputs)
    n_fixed = len(args_in) - n_sl - n_int
    slider_values = list(args_in[n_fixed:n_fixed + n_sl])
    slice_indices = list(args_in[n_fixed + n_sl:])
    (species, idef, transition, zscale, _state, _ov_state,
     shift_dir, shift_rtol,
     interp_ny, interp_nx, interp_x_lim, interp_y_lim,
     interp_method, interp_clip, obs_boundary, extra_contours, extra_contour_color,
     plot_theme, grid_colorscale) = args_in[:n_fixed]
    theme = _parse_plot_theme(plot_theme)
    colorscale = _parse_grid_colorscale(grid_colorscale)
    if (not state._grid or not state._simline or not _as_str_list(species)
            or not _as_str_list(transition)):
        p = placeholder_fig('Load grids and line intensities', theme=theme)
        return (p,) * len(SLICE_PLANES)
    icfg = _interp_config(interp_ny, interp_nx, interp_x_lim, interp_y_lim,
                          interp_method, interp_clip)
    return make_intensity_contour_plots(
        species, idef, transition, zscale or 'log', slice_indices,
        shift_rtol=_parse_shift_rtol(shift_rtol),
        shift_scan_direction=_parse_shift_scan_direction(shift_dir),
        interp_config=icfg,
        colorscale=colorscale, theme=theme,
        slider_values=slider_values,
        show_obs_boundary=bool(obs_boundary and 'show' in obs_boundary),
        extra_contour_levels=extra_contours,
        extra_contour_color=extra_contour_color,
    )


@app.callback(
    Output('int-species', 'value', allow_duplicate=True),
    Input('btn-int-all-species', 'n_clicks'),
    State('int-species', 'options'),
    prevent_initial_call=True,
)
def add_all_int_species(_n, options):
    vals = [o['value'] for o in (options or [])]
    if not vals:
        raise PreventUpdate
    return vals


@app.callback(
    Output('int-contour-extra-rows', 'children'),
    Input('int-species', 'value'),
    Input('int-transition', 'data'),
    Input('int-idef', 'value'),
    Input('simline-state', 'data'),
    Input('simline-overlay-state', 'data'),
    Input('grid-loaded', 'data'),
    State('int-zscale', 'value'),
    State('int-shift-scan-direction', 'value'),
    State('int-shift-match-rtol', 'value'),
    State('int-interp-ny', 'value'),
    State('int-interp-nx', 'value'),
    State('int-interp-x-lim', 'value'),
    State('int-interp-y-lim', 'value'),
    State('int-interp-method', 'value'),
    State('int-interp-clip', 'value'),
    State('int-obs-boundary', 'value'),
    State('int-extra-contours', 'value'),
    State('int-extra-contour-color', 'value'),
    State('plot-theme', 'value'),
    State('grid-colorscale', 'value'),
    *[State(f'slider-{d}', 'value') for d in range(N_PARAMS)],
    *[State(f'int-slice-slider-{p["id"]}', 'value') for p in SLICE_PLANES],
    State({'role': 'int-extra-slider', 'sp': ALL, 'tidx': ALL, 'plane': ALL}, 'id'),
    State({'role': 'int-extra-slider', 'sp': ALL, 'tidx': ALL, 'plane': ALL}, 'value'),
)
def build_int_contour_extra_rows(species, transition, idef, _state, _ov_state, _loaded,
                                 zscale, shift_dir, shift_rtol,
                                 interp_ny, interp_nx, interp_x_lim, interp_y_lim,
                                 interp_method, interp_clip, obs_boundary, extra_contours,
                                 extra_contour_color, plot_theme, grid_colorscale,
                                 *rest):
    combos = _intensity_map_combos(species, transition, idef)[1:]
    if not combos:
        return []
    n_sl = N_PARAMS
    n_planes = len(SLICE_PLANES)
    slider_values = list(rest[:n_sl])
    slice_indices = list(rest[n_sl:n_sl + n_planes])
    saved = _saved_extra_slices(rest[n_sl + n_planes], rest[n_sl + n_planes + 1])
    full_width = bool(state._simline_overlay)
    plane_ids = _active_slice_plane_ids()
    seed = _slice_seed_by_plane(slice_indices)
    rows = []
    for sp, tidx in combos:
        idents = [
            {'role': 'int-contour-extra', 'sp': sp, 'tidx': str(tidx),
             'plane': pid}
            for pid in plane_ids
        ]
        sl_idxs = [_extra_panel_slice_idx(ident, seed, saved) for ident in idents]
        figs = _int_contour_extra_figures(
            idents, idef, zscale, shift_dir, shift_rtol,
            interp_ny, interp_nx, interp_x_lim, interp_y_lim,
            interp_method, interp_clip, obs_boundary, extra_contours,
            extra_contour_color, plot_theme, grid_colorscale,
            slider_values, sl_idxs,
        )
        rows.append(html.Div([
            _extra_slice_caption(_intensity_combo_caption(sp, tidx, idef)),
            _extra_slice_graph_row(
                idents, full_width=full_width, figures=figs, slice_indices=sl_idxs,
                slider_role='int-extra-slider',
                label_role='int-extra-label',
                fixed_role='int-extra-fixed',
            ),
        ]))
    return rows


@app.callback(
    Output({'role': 'int-contour-extra', 'sp': MATCH, 'tidx': MATCH, 'plane': MATCH}, 'figure'),
    Output({'role': 'int-extra-label', 'sp': MATCH, 'tidx': MATCH, 'plane': MATCH}, 'children'),
    Output({'role': 'int-extra-label', 'sp': MATCH, 'tidx': MATCH, 'plane': MATCH}, 'style'),
    Output({'role': 'int-extra-fixed', 'sp': MATCH, 'tidx': MATCH, 'plane': MATCH}, 'children'),
    Input({'role': 'int-extra-slider', 'sp': MATCH, 'tidx': MATCH, 'plane': MATCH}, 'value'),
    Input('int-idef', 'value'),
    Input('int-zscale', 'value'),
    Input('simline-state', 'data'),
    Input('simline-overlay-state', 'data'),
    Input('int-shift-scan-direction', 'value'),
    Input('int-shift-match-rtol', 'value'),
    Input('int-interp-ny', 'value'),
    Input('int-interp-nx', 'value'),
    Input('int-interp-x-lim', 'value'),
    Input('int-interp-y-lim', 'value'),
    Input('int-interp-method', 'value'),
    Input('int-interp-clip', 'value'),
    Input('int-obs-boundary', 'value'),
    Input('int-extra-contours', 'value'),
    Input('int-extra-contour-color', 'value'),
    Input('plot-theme', 'value'),
    Input('grid-colorscale', 'value'),
    *_slider_value_inputs,
    prevent_initial_call=True,
)
def update_one_int_contour_extra(slice_idx, idef, zscale, _state, _ov_state,
                                 shift_dir, shift_rtol, interp_ny, interp_nx,
                                 interp_x_lim, interp_y_lim, interp_method, interp_clip,
                                 obs_boundary, extra_contours, extra_contour_color,
                                 plot_theme, grid_colorscale, *slider_values):
    ident = _match_output_id()
    figs = _int_contour_extra_figures(
        [ident], idef, zscale, shift_dir, shift_rtol,
        interp_ny, interp_nx, interp_x_lim, interp_y_lim,
        interp_method, interp_clip, obs_boundary, extra_contours,
        extra_contour_color, plot_theme, grid_colorscale,
        list(slider_values), [slice_idx],
    )
    plane = _plane_by_slot(ident['plane'])
    fixed, val, style = _slice_axis_ui(plane, slice_idx)
    return figs[0], val, style, fixed


@app.callback(
    Output('int-ratio-selector', 'options'),
    Output('int-ratio-selector', 'value'),
    Output('int-ratio-hint', 'children'),
    Input('int-species', 'value'),
    Input('int-transition', 'data'),
    Input('int-idef', 'value'),
    State('int-ratio-selector', 'value'),
)
def update_int_ratio_selector(species, transition, idef, current):
    return _int_ratio_dropdown(species, transition, idef, current)


@app.callback(
    Output('int-ratio-selector', 'value', allow_duplicate=True),
    Input('btn-int-all-ratios', 'n_clicks'),
    State('int-ratio-selector', 'options'),
    prevent_initial_call=True,
)
def add_all_int_ratios(_n, options):
    vals = [o['value'] for o in (options or [])]
    if not vals:
        raise PreventUpdate
    return vals


@app.callback(
    Output('int-ratio-rows', 'children'),
    Input('int-ratio-selector', 'value'),
    Input('simline-state', 'data'),
    Input('simline-overlay-state', 'data'),
    Input('grid-loaded', 'data'),
    State('int-idef', 'value'),
    State('int-species', 'value'),
    State('int-transition', 'data'),
    State('int-zscale', 'value'),
    State('int-shift-scan-direction', 'value'),
    State('int-shift-match-rtol', 'value'),
    State('int-interp-ny', 'value'),
    State('int-interp-nx', 'value'),
    State('int-interp-x-lim', 'value'),
    State('int-interp-y-lim', 'value'),
    State('int-interp-method', 'value'),
    State('int-interp-clip', 'value'),
    State('plot-theme', 'value'),
    State('grid-colorscale', 'value'),
    *[State(f'slider-{d}', 'value') for d in range(N_PARAMS)],
    *[State(f'int-slice-slider-{p["id"]}', 'value') for p in SLICE_PLANES],
    State({'role': 'int-ratio-slider', 'pair': ALL, 'plane': ALL}, 'id'),
    State({'role': 'int-ratio-slider', 'pair': ALL, 'plane': ALL}, 'value'),
)
def build_int_ratio_rows(pairs, _state, _ov_state, _loaded,
                         idef, species, transition, zscale, shift_dir, shift_rtol,
                         interp_ny, interp_nx, interp_x_lim, interp_y_lim,
                         interp_method, interp_clip, plot_theme, grid_colorscale,
                         *rest):
    selected = _as_str_list(pairs)
    if not selected:
        return []
    n_sl = N_PARAMS
    n_planes = len(SLICE_PLANES)
    slider_values = list(rest[:n_sl])
    slice_indices = list(rest[n_sl:n_sl + n_planes])
    saved = _saved_extra_slices(rest[n_sl + n_planes], rest[n_sl + n_planes + 1])
    full_width = bool(state._simline_overlay)
    plane_ids = _active_slice_plane_ids()
    seed = _slice_seed_by_plane(slice_indices)
    rows = []
    for pair in selected:
        idents = [
            {'role': 'int-ratio', 'pair': pair, 'plane': pid}
            for pid in plane_ids
        ]
        sl_idxs = [_extra_panel_slice_idx(ident, seed, saved) for ident in idents]
        figs = _int_ratio_figures(
            idents, idef, zscale, shift_dir, shift_rtol,
            interp_ny, interp_nx, interp_x_lim, interp_y_lim,
            interp_method, interp_clip, plot_theme, grid_colorscale,
            slider_values, sl_idxs, species, transition,
        )
        rows.append(html.Div([
            _extra_slice_caption(_int_ratio_caption(pair)),
            _extra_slice_graph_row(
                idents, full_width=full_width, figures=figs, slice_indices=sl_idxs,
                slider_role='int-ratio-slider',
                label_role='int-ratio-label',
                fixed_role='int-ratio-fixed',
            ),
        ]))
    return rows


@app.callback(
    Output({'role': 'int-ratio', 'pair': MATCH, 'plane': MATCH}, 'figure'),
    Output({'role': 'int-ratio-label', 'pair': MATCH, 'plane': MATCH}, 'children'),
    Output({'role': 'int-ratio-label', 'pair': MATCH, 'plane': MATCH}, 'style'),
    Output({'role': 'int-ratio-fixed', 'pair': MATCH, 'plane': MATCH}, 'children'),
    Input({'role': 'int-ratio-slider', 'pair': MATCH, 'plane': MATCH}, 'value'),
    Input('int-idef', 'value'),
    Input('int-zscale', 'value'),
    Input('simline-state', 'data'),
    Input('simline-overlay-state', 'data'),
    Input('int-shift-scan-direction', 'value'),
    Input('int-shift-match-rtol', 'value'),
    Input('int-interp-ny', 'value'),
    Input('int-interp-nx', 'value'),
    Input('int-interp-x-lim', 'value'),
    Input('int-interp-y-lim', 'value'),
    Input('int-interp-method', 'value'),
    Input('int-interp-clip', 'value'),
    Input('plot-theme', 'value'),
    Input('grid-colorscale', 'value'),
    *_slider_value_inputs,
    State('int-species', 'value'),
    State('int-transition', 'data'),
    prevent_initial_call=True,
)
def update_one_int_ratio(slice_idx, idef, zscale, _state, _ov_state,
                         shift_dir, shift_rtol, interp_ny, interp_nx,
                         interp_x_lim, interp_y_lim, interp_method, interp_clip,
                         plot_theme, grid_colorscale, *rest):
    slider_values = list(rest[:N_PARAMS])
    species = rest[N_PARAMS] if len(rest) > N_PARAMS else None
    transition = rest[N_PARAMS + 1] if len(rest) > N_PARAMS + 1 else None
    ident = _match_output_id()
    figs = _int_ratio_figures(
        [ident], idef, zscale, shift_dir, shift_rtol,
        interp_ny, interp_nx, interp_x_lim, interp_y_lim,
        interp_method, interp_clip, plot_theme, grid_colorscale,
        slider_values, [slice_idx], species, transition,
    )
    plane = _plane_by_slot(ident['plane'])
    fixed, val, style = _slice_axis_ui(plane, slice_idx)
    return figs[0], val, style, fixed


@app.callback(
    list(_int_spag_outputs) + list(_int_spag_chi2_outputs) + [Output('int-spaghetti-status', 'children')],
    [Input('int-spaghetti-contours', 'value'),
     Input('int-spaghetti-options', 'value'),
     Input('int-idef', 'value'),
     Input('simline-state', 'data'),
     Input('grid-loaded', 'data'),
     Input('int-interp-ny', 'value'),
     Input('int-interp-nx', 'value'),
     Input('int-interp-x-lim', 'value'),
     Input('int-interp-y-lim', 'value'),
     Input('int-interp-method', 'value'),
     Input('int-interp-clip', 'value'),
     Input('plot-theme', 'value')]
    + _slider_value_inputs
    + _int_spag_slice_slider_inputs,
    prevent_initial_call=True,
)
def update_spaghetti_plots(*args_in):
    n_sl = N_PARAMS
    n_sp = len(_int_spag_slice_slider_inputs)
    n_fixed = len(args_in) - n_sl - n_sp
    slider_values = list(args_in[n_fixed:n_fixed + n_sl])
    slice_indices = list(args_in[n_fixed + n_sl:])
    (contour_text, options, idef, _state, _loaded,
     interp_ny, interp_nx, interp_x_lim, interp_y_lim,
     interp_method, interp_clip, plot_theme) = args_in[:n_fixed]
    theme = _parse_plot_theme(plot_theme)
    options = options or []
    n_planes = len(SLICE_PLANES)
    if not state._grid or not state._simline:
        p = placeholder_fig('Load grids and line intensities', theme=theme)
        return (p,) * n_planes + (p,) * n_planes + (
            _spaghetti_status_children(None, theme=theme),
        )
    icfg = _interp_config(interp_ny, interp_nx, interp_x_lim, interp_y_lim,
                          interp_method, interp_clip)
    spaghetti_figs, chi2_figs, chi2_info = make_spaghetti_plots(
        contour_text, idef or SIMLINE_DEFAULT_IDEF, slice_indices,
        interp_config=icfg, theme=theme, slider_values=slider_values,
        show_error_bands=('bands' in options),
        mark_closest=('chi2' in options),
    )
    return tuple(spaghetti_figs) + tuple(chi2_figs) + (_spaghetti_status_children(chi2_info, theme=theme),)


@app.callback(
    _int_rgb_outputs,
    [Input('int-rgb-sp0', 'value'),
     Input('int-rgb-sp1', 'value'),
     Input('int-rgb-sp2', 'value'),
     Input('int-rgb-cf0', 'value'),
     Input('int-rgb-cf1', 'value'),
     Input('int-rgb-cf2', 'value'),
     Input('int-idef', 'value'),
     Input('int-rgb-transitions', 'value'),
     Input('simline-state', 'data'),
     Input('grid-loaded', 'data'),
     Input('int-interp-ny', 'value'),
     Input('int-interp-nx', 'value'),
     Input('int-interp-x-lim', 'value'),
     Input('int-interp-y-lim', 'value'),
     Input('int-interp-method', 'value'),
     Input('int-interp-clip', 'value'),
     Input('plot-theme', 'value')]
    + _slider_value_inputs
    + _int_rgb_slice_slider_inputs,
    prevent_initial_call=True,
)
def update_intensity_rgb_plots(*args_in):
    n_sl = N_PARAMS
    n_int = len(_int_rgb_slice_slider_inputs)
    n_fixed = len(args_in) - n_sl - n_int
    slider_values = list(args_in[n_fixed:n_fixed + n_sl])
    slice_indices = list(args_in[n_fixed + n_sl:])
    (line0, line1, line2, cf0, cf1, cf2, idef, transitions, _state, _loaded,
     interp_ny, interp_nx, interp_x_lim, interp_y_lim,
     interp_method, interp_clip, plot_theme) = args_in[:n_fixed]
    theme = _parse_plot_theme(plot_theme)
    if not state._grid or not state._simline:
        p = placeholder_fig('Load grids and line intensities', theme=theme)
        return (p,) * len(SLICE_PLANES)
    icfg = _interp_config(interp_ny, interp_nx, interp_x_lim, interp_y_lim,
                          interp_method, interp_clip)
    return make_intensity_rgb_plots(
        [line0, line1, line2], idef, transitions or [], slice_indices,
        interp_config=icfg, theme=theme, slider_values=slider_values,
        conv_factors=_parse_rgb_conv_factors(cf0, cf1, cf2),
    )


@app.callback(
    Output('plot-int-spectrum', 'figure'),
    _slider_value_inputs
    + _int_slice_slider_inputs
    + [Input('int-species', 'value'),
       Input('int-idef', 'value'),
       Input('simline-state', 'data'),
       Input('grid-loaded', 'data'),
       Input('plot-theme', 'value')],
    prevent_initial_call=True,
)
def update_intensity_spectrum(*args_in):
    n_int = len(_int_slice_slider_inputs)
    values = list(args_in[:N_PARAMS])
    int_slices = list(args_in[N_PARAMS:N_PARAMS + n_int])
    species, idef, _state, _loaded, plot_theme = args_in[N_PARAMS + n_int:]
    return fig_intensity_spectrum(
        values, species, idef,
        theme=_parse_plot_theme(plot_theme),
        int_slice_indices=int_slices,
    )


@app.callback(
    Output('x-min', 'value'),
    Input('xvar-choice', 'value'),
    prevent_initial_call=True,
)
def reset_x_min(_xvar):
    # Units differ between quantities, so an old limit would silently hide data.
    return None


@app.callback(
    Output('plot-tgas', 'figure'),
    Output('plot-h-h2', 'figure'),
    Output('plot-cco', 'figure'),
    Output('plot-custom', 'figure'),
    _slider_value_inputs
    + [Input('xvar-choice', 'value'),
       Input('xscale', 'value'),
       Input('yscale', 'value'),
       Input('x-min', 'value'),
       Input('species-selector', 'value'),
       Input('overlay-state', 'data'),
       Input('plot-theme', 'value')],
    prevent_initial_call=True,
)
def update_profile_plots(*args_in):
    values = list(args_in[:N_PARAMS])
    xvar, xscale, yscale, x_min, custom_species, _overlay_state, plot_theme = (
        args_in[N_PARAMS:])
    return make_profile_plots(values, xvar, xscale, yscale, custom_species or [],
                              theme=_parse_plot_theme(plot_theme),
                              x_min=x_min)


@app.callback(
    Output('plot-thermal', 'figure'),
    Output('plot-heat-breakdown', 'figure'),
    Output('plot-cool-breakdown', 'figure'),
    _slider_value_inputs
    + [Input('xvar-choice', 'value'),
       Input('xscale', 'value'),
       Input('yscale', 'value'),
       Input('x-min', 'value'),
       Input('overlay-state', 'data'),
       Input('plot-theme', 'value')],
    prevent_initial_call=True,
)
def update_thermal_plots(*args_in):
    values = list(args_in[:N_PARAMS])
    xvar, xscale, yscale, x_min, _overlay_state, plot_theme = args_in[N_PARAMS:]
    return make_thermal_plots(values, xvar, xscale, yscale,
                              theme=_parse_plot_theme(plot_theme),
                              x_min=x_min)


@app.callback(
    Output('plot-ir-spectrum', 'figure'),
    _slider_value_inputs
    + [Input('ir-x-axis', 'value'),
       Input('ir-y-scale', 'value'),
       Input('ir-regimes', 'value'),
       Input('grid-loaded', 'data'),
       Input('plot-theme', 'value')],
    prevent_initial_call=True,
)
def update_ir_spectrum(*args_in):
    values = list(args_in[:N_PARAMS])
    x_axis, y_scale, regimes, _loaded, plot_theme = args_in[N_PARAMS:]
    return fig_ir_spectrum(values, x_axis, y_scale, theme=_parse_plot_theme(plot_theme),
                           show_regimes='on' in (regimes or []))


@app.callback(
    Output('therm-crir-x', 'options'),
    Output('therm-crir-x', 'value'),
    Output('therm-crir-y', 'options'),
    Output('therm-crir-y', 'value'),
    Input('grid-loaded', 'data'),
    State('therm-crir-x', 'value'),
    State('therm-crir-y', 'value'),
    prevent_initial_call=True,
)
def populate_therm_crir_axes(_loaded, cur_x, cur_y):
    """Offer the grid parameters that vary in the loaded grid (fixed ones last)."""
    if not state._grid:
        return [], 'crir', [], 'density'
    varying = _varying_param_keys(state._grid['axis_tokens'])
    keys = ([k for k in _HC_AXES if k in varying]
            + [k for k in _HC_AXES if k not in varying])
    opts = [{'label': _param_def(k)['name'] + ('' if k in varying else ' (single value)'),
             'value': k} for k in keys]
    x, y = _hc_default_axes(varying)
    if cur_x in varying and cur_y in varying and cur_x != cur_y:
        x, y = cur_x, cur_y
    return opts, x, opts, y


@app.callback(
    Output('therm-crir-densities', 'options'),
    Output('therm-crir-densities', 'value'),
    Input('grid-loaded', 'data'),
    Input('thermal-subtabs', 'value'),
    Input('therm-crir-y', 'value'),
    State('therm-crir-densities', 'value'),
    prevent_initial_call=True,
)
def populate_therm_crir_densities(_loaded, _subtab, y_key, current):
    if not (state._grid and state._grid.get('has_hdf5')):
        return [], []
    y_key = y_key if y_key in _HC_AXES else 'density'
    y_def = _param_def(y_key)
    toks = state._grid['axis_tokens'].get(y_key, [])
    dvals = sorted({round(float(np.log10(y_def['decode'](t))), 3) for t in toks})
    sym = _PLANE_AXIS_SHORT[y_key][1]
    opts = [{'label': f'log\u2081\u2080({sym}) = {v:.2f}', 'value': v} for v in dvals]
    kept = [v for v in (current or []) if v in dvals]
    if kept:
        value = kept
    else:
        value = dvals[:3] if len(dvals) > 3 else dvals
    return opts, value


@app.callback(
    Output('apdf-split', 'options'),
    Output('apdf-split', 'value'),
    Input('grid-loaded', 'data'),
    State('apdf-split', 'value'),
    prevent_initial_call=True,
)
def populate_apdf_split(_loaded, current):
    """Split choices: the pooled grid axes (ζ by default when it varies)."""
    axes3 = [k for k in _g3d_axes()
             if state._grid and len(state._grid['axis_tokens'].get(k, [])) > 1]
    opts = ([{'label': _param_def(k)['name'], 'value': k} for k in axes3]
            + [{'label': 'none', 'value': 'none'}])
    if current in axes3 or current == 'none':
        return opts, current
    return opts, 'crir' if 'crir' in axes3 else 'none'


@app.callback(
    Output('apdf-species', 'options'),
    Output('apdf-species', 'value'),
    Input('grid-loaded', 'data'),
    Input('grid-subtabs', 'value'),
    State('apdf-species', 'value'),
    prevent_initial_call=True,
)
def populate_apdf_species(_loaded, _subtab, current):
    if not (state._grid and state._grid.get('has_hdf5')):
        return [], []
    species = state._grid.get('species', [])
    species_idx = state._grid.get('species_idx', {})
    opts = [{'label': s, 'value': s} for s in species]
    kept = [s for s in _as_str_list(current) if s in species_idx]
    if kept:
        value = kept
    else:
        value = [s for s in DEFAULT_CUSTOM if s in species_idx][:3] or species[:1]
    return opts, value


def _trend_quantity_options(species):
    """Trends quantities: diagnostics, X, N and ⟨x⟩ = N/N_H for every species."""
    cd = [sp for sp in species if tot_col_dens_hdf5_key(sp) in state._field_map]
    opts = (_contour_quantity_options(species) + _contour_cdens_options(species)
            + [{'label': f'⟨x({sp})⟩ = N/N_H', 'value': f'colavg:{sp}'} for sp in cd])
    return [{**o, 'label': _option_text(o['label'])} for o in opts]


@app.callback(
    Output('trend-quantity', 'options'), Output('trend-quantity', 'value'),
    Output('trend-x', 'options'), Output('trend-x', 'value'),
    Output('trend-line', 'options'), Output('trend-line', 'value'),
    Input('grid-loaded', 'data'),
    State('trend-quantity', 'value'), State('trend-x', 'value'), State('trend-line', 'value'),
    prevent_initial_call=True,
)
def populate_grid_trend(_loaded, cur_q, cur_x, cur_line):
    """Grids → Trends: quantity list and the grid axes that vary."""
    if not (state._grid and state._grid.get('has_hdf5')):
        return [], None, [], cur_x, [], cur_line
    opts = _trend_quantity_options(state._grid.get('species', []))
    values = [o['value'] for o in opts]
    varying = _varying_param_keys(state._grid['axis_tokens'])
    if not values or not varying:
        return opts, None, [], cur_x, [], cur_line
    q = cur_q if cur_q in values else next(
        (v for v in ('colavg:ELECTR', 'colavg:e-', 'colavg:CO', 'species:CO')
         if v in values), values[0])
    axes = [{'label': _param_def(k)['name'], 'value': k} for k in varying]
    x = cur_x if cur_x in varying else ('fuv' if 'fuv' in varying else varying[0])
    rest = [k for k in varying if k != x] or [x]
    line = cur_line if cur_line in rest else ('density' if 'density' in rest else rest[0])
    return opts, q, axes, x, axes, line


@app.callback(
    Output('plot-grid-trend', 'figure'),
    _slider_value_inputs
    + [Input('trend-quantity', 'value'),
       Input('trend-x', 'value'),
       Input('trend-line', 'value'),
       Input('grid-loaded', 'data'),
       Input('plot-theme', 'value')],
    prevent_initial_call=True,
)
def update_grid_trend(*args_in):
    """Grids → Trends figure."""
    values = list(args_in[:N_PARAMS])
    quantity, x_param, line_param, _loaded, plot_theme = args_in[N_PARAMS:]
    theme = _parse_plot_theme(plot_theme)
    if not quantity:
        return placeholder_fig('Load an HDF5 grid', theme=theme)
    if x_param == line_param:
        return placeholder_fig('Pick different parameters for the x axis and the lines',
                               theme=theme)
    data = _grid_trend_data(values, quantity, x_param, line_param)
    return fig_grid_trend(data, quantity, x_param, line_param, theme=theme)


_REGIME_DEFAULTS = {'heat': ('Cosmic rays', 'Photo-electric effect'),
                    'cool': ('C+', 'O 63mu')}


def _parse_lim(text):
    """``'a, b'`` → ``(a, b)`` sorted, or None."""
    try:
        lo, hi = (float(p) for p in str(text).replace(';', ',').split(',') if p.strip())
    except (TypeError, ValueError):
        return None
    return (min(lo, hi), max(lo, hi))


@app.callback(
    Output('therm-regime-ch1', 'options'), Output('therm-regime-ch1', 'value'),
    Output('therm-regime-ch2', 'options'), Output('therm-regime-ch2', 'value'),
    Input('grid-loaded', 'data'),
    Input('therm-regime-kind', 'value'),
    State('therm-regime-ch1', 'value'),
    State('therm-regime-ch2', 'value'),
)
def update_regime_channels(_loaded, kind, ch1, ch2):
    comps = state._heat_components if kind == 'heat' else state._cool_components
    labels = [lbl for lbl, _ in comps]
    if kind == 'heat':
        labels.append(_GAS_GRAIN_HEAT_LABEL)
    names = _HEAT_NAME_DICT if kind == 'heat' else _COOL_NAME_DICT
    opts = [{'label': names.get(lbl, lbl), 'value': lbl} for lbl in labels]
    d1, d2 = _REGIME_DEFAULTS.get(kind, (None, None))
    ch1 = ch1 if ch1 in labels else (d1 if d1 in labels else (labels[:1] or [None])[0])
    ch2 = ch2 if ch2 in labels + ['all'] and ch2 != ch1 else (
        d2 if d2 in labels else 'all')
    return opts, ch1, [{'label': 'all other channels', 'value': 'all'}] + opts, ch2


@app.callback(
    Output('plot-rate-regime', 'figure'),
    _slider_value_inputs
    + [Input('therm-regime-kind', 'value'),
       Input('therm-regime-ch1', 'value'),
       Input('therm-regime-ch2', 'value'),
       Input('therm-crir-x', 'value'),
       Input('therm-crir-y', 'value'),
       Input('therm-regime-xlim', 'value'),
       Input('therm-regime-ylim', 'value'),
       Input('thermal-subtabs', 'value'),
       Input('overlay-state', 'data'),
       Input('plot-theme', 'value')],
    prevent_initial_call=True,
)
def update_rate_regime_plot(*args_in):
    values = list(args_in[:N_PARAMS])
    kind, ch1, ch2, x_param, y_param, xlim, ylim, subtab, _ov, plot_theme = \
        args_in[N_PARAMS:]
    if subtab != 'thermal-crir':
        raise PreventUpdate
    theme = _parse_plot_theme(plot_theme)
    if not (state._grid and state._grid.get('has_hdf5')):
        return placeholder_fig('The rate-regime map requires an HDF5 model grid', theme=theme)
    x_param, y_param = x_param or 'crir', y_param or 'density'
    if x_param == y_param:
        return placeholder_fig('Pick different parameters for the x axis and the panels',
                               theme=theme)
    data = _grid_heat_cool_dataframes(values, y_param=y_param, x_param=x_param)
    if not data:
        return placeholder_fig('No models for the current slider selection', theme=theme)
    data_att = _grid_heat_cool_dataframes(values, overlay=True, y_param=y_param,
                                          x_param=x_param) if state._overlay else None
    y_label = _axis_label_contour(_param_def(y_param))
    return fig_rate_regime_boundary(data, ch1, ch2 or 'all', kind=kind or 'heat',
                                    data_atten=data_att, y_label=y_label,
                                    x_lim=_parse_lim(xlim), y_lim=_parse_lim(ylim),
                                    theme=theme)


@app.callback(
    Output('plot-heat-contrib-crir', 'figure'),
    Output('plot-abs-heatcool-crir', 'figure'),
    Output('plot-heatcool-share', 'figure'),
    _slider_value_inputs
    + [Input('therm-crir-x', 'value'),
       Input('therm-crir-y', 'value'),
       Input('therm-crir-densities', 'value'),
       Input('therm-crir-threshold', 'value'),
       Input('therm-minrate', 'value'),
       Input('therm-minpoints', 'value'),
       Input('therm-show-totals', 'value'),
       Input('therm-topn', 'value'),
       Input('thermal-subtabs', 'value'),
       Input('overlay-state', 'data'),
       Input('plot-theme', 'value')],
    prevent_initial_call=True,
)
def update_heatcool_crir_plots(*args_in):
    values = list(args_in[:N_PARAMS])
    (x_param, y_param, densities, threshold, min_rate, min_points, show_totals, top_n,
     _subtab, _overlay_state, plot_theme) = args_in[N_PARAMS:]
    axes = dict(x_param=x_param or 'crir', y_param=y_param or 'density')
    theme = _parse_plot_theme(plot_theme)
    if not (state._grid and state._grid.get('has_hdf5')):
        ph = placeholder_fig('Grid-integrated heating/cooling requires an HDF5 model grid',
                             theme=theme)
        return ph, ph, ph
    if axes['x_param'] == axes['y_param']:
        ph = placeholder_fig('Pick different parameters for the x axis and the panels',
                             theme=theme)
        return ph, ph, ph
    data = _grid_heat_cool_dataframes(values, **axes)
    if not data:
        ph = placeholder_fig('No models for the current slider selection', theme=theme)
        return ph, ph, ph
    dens = [float(d) for d in (densities or [])]
    if not dens:
        ph = placeholder_fig('Select one or more panel values above', theme=theme)
        return ph, ph, ph
    try:
        thr = float(threshold)
    except (TypeError, ValueError):
        thr = 0.01
    try:
        mr = float(min_rate)
    except (TypeError, ValueError):
        mr = 0.0
    try:
        mp = int(min_points)
    except (TypeError, ValueError):
        mp = 2
    show = bool(show_totals)
    f1 = fig_heating_contributions_vs_crir(data, dens, threshold=thr, theme=theme)
    f3 = fig_absolute_heating_cooling_vs_crir(
        data, dens, min_rate=mr, min_points=max(1, mp), show_totals=show, theme=theme,
        top_n=int(top_n) if isinstance(top_n, (int, float)) and top_n > 0 else None)
    tn = int(top_n) if isinstance(top_n, (int, float)) and top_n > 0 else None
    datasets = [('Main grid', data)]
    if state._overlay:
        datasets.append(('Overlay (attenuated)',
                         _grid_heat_cool_dataframes(values, overlay=True, **axes)))
    f4 = fig_heat_cool_share_bars(datasets, dens, min_rate=mr, min_points=max(1, mp),
                                  top_n=tn, theme=theme)
    return f1, f3, f4


@app.callback(
    Output('g3d-slice-key', 'options'),
    Output('g3d-slice-key', 'value'),
    Input('grid-loaded', 'data'),
    State('g3d-slice-key', 'value'),
    prevent_initial_call=True,
)
def update_grid_3d_slice_keys(_loaded, current):
    """Slice-parameter choices follow the grid's 3-D axes (ζ by default)."""
    axes3 = _g3d_axes()
    opts = [{'label': _param_def(k)['name'], 'value': k} for k in axes3]
    return opts, current if current in axes3 else axes3[-1]


@app.callback(
    Output('g3d-slice', 'max'),
    Output('g3d-slice', 'marks'),
    Output('g3d-slice', 'value'),
    Output('g3d-slice-label', 'children'),
    Output('g3d-slice-wrap', 'style'),
    Input('g3d-slice-key', 'value'),
    Input('g3d-mode', 'value'),
    Input('grid-loaded', 'data'),
    State('g3d-slice', 'value'),
    State('g3d-slice-wrap', 'style'),
)
def update_grid_3d_slice(key, mode, _loaded, current, wrap_style):
    style = {**(wrap_style or {}), 'display': 'none' if mode == 'regime' else 'flex'}
    if not (state._grid and state._grid.get('axis_tokens') and key in state._grid['axis_tokens']):
        return 1, {}, 0, 'Slice value', style
    pdef = _param_def(key)
    n = len(state._grid['axis_tokens'][key])
    value = current if dash.ctx.triggered_id == 'grid-loaded' and current is not None else n // 2
    value = min(max(int(value), 0), max(n - 1, 0))
    unit = f' ({pdef["unit"]})' if pdef['unit'] else ''
    return max(n - 1, 0), build_marks(pdef), value, f'{pdef["name"]}{unit}', style


@app.callback(
    Output('g3d-fig', 'figure'),
    _slider_value_inputs
    + [Input('g3d-mode', 'value'),
       Input('g3d-fronts', 'value'),
       Input('g3d-centre', 'value'),
       Input('g3d-slice-key', 'value'),
       Input('g3d-slice', 'value'),
       Input('g3d-style', 'value'),
       Input('g3d-interp', 'value'),
       Input('g3d-interp-n', 'value')]
    + [Input(f'g3d-level-{f["key"]}', 'value') for f in tf.FRONTS]
    + [Input('grid-subtabs', 'value'),
       Input('grid-loaded', 'data'),
       Input('plot-theme', 'value')],
    prevent_initial_call=True,
)
def update_grid_3d(*args_in):
    values = list(args_in[:N_PARAMS])
    rest = list(args_in[N_PARAMS:])
    mode, fronts, centre, slice_key, slice_idx, style, interp, interp_n = rest[:8]
    level_vals = rest[8:8 + len(tf.FRONTS)]
    subtab, _loaded, plot_theme = rest[8 + len(tf.FRONTS):]
    style = 'points' if style == 'points' else 'filled'
    try:
        n_fine = min(max(int(interp_n), 10), 80) if interp else None
    except (TypeError, ValueError):
        n_fine = 30 if interp else None
    theme = _parse_plot_theme(plot_theme)
    if subtab != 'grid-3d':
        return dash.no_update
    if not (state._grid and state._grid.get('has_hdf5')):
        return placeholder_fig('3D fronts require an HDF5 model grid', theme=theme)
    missing = [sp for sp in tf.FRONT_SPECIES if sp not in state._grid['species_idx']]
    if missing:
        return placeholder_fig('Species missing from the network: ' + ', '.join(missing),
                               theme=theme)
    fronts = [k for k in _as_str_list(fronts) if k in tf.FRONT_BY_KEY]
    if not fronts:
        return placeholder_fig('Select at least one front', theme=theme)
    levels = {}
    for f, v in zip(tf.FRONTS, level_vals):
        try:
            levels[f['key']] = float(v)
        except (TypeError, ValueError):
            levels[f['key']] = f['default_level']
    t = _theme_colors(theme)
    dark = theme == 'dark'
    axes3 = _g3d_axes()
    if mode == 'regime':
        if any(len(state._grid['axis_tokens'][k]) < 2 for k in axes3):
            return placeholder_fig('Parameter regimes need three parameters that vary '
                                   'in the grid', theme=theme)
        coords, cube, labels = _g3d_regime_cube(values, list(tf.FRONT_BY_KEY))
        fine = None
        if n_fine:
            refined = {k: tf.refine(coords, v, n_fine) for k, v in cube.items()}
            fine = (next(iter(refined.values()))[0], {k: r[1] for k, r in refined.items()})
        return tf.fig_regime_cube(*coords, cube, levels, t, labels, fronts=fronts, dark=dark,
                                  style='volumes' if style == 'filled' else 'points',
                                  fine=fine, title='Parameter regimes: media and fronts',
                                  uirevision=f'g3d-regime|{theme}')
    slice_key = slice_key if slice_key in axes3 else axes3[-1]
    free = [k for k in axes3 if k != slice_key]
    if any(len(state._grid['axis_tokens'][k]) < 2 for k in free):
        return placeholder_fig('Front depth needs at least two values on both free axes',
                               theme=theme)
    if mode == 'media':
        coords, cube, labels3 = _g3d_regime_cube(values, list(tf.FRONT_BY_KEY))
        ax = axes3.index(slice_key)
        raw = list(state._grid['axis_tokens'][slice_key])  # slider order
        s_tok = raw[min(max(int(slice_idx or 0), 0), len(raw) - 1)]
        s_i = _g3d_axis(slice_key)[0].index(s_tok)    # cube (ascending) order
        xi, yi = [i for i in range(3) if i != ax]
        x, y = coords[xi], coords[yi]
        # cube axes follow axes3: take the slice, order as [y, x]
        fr2 = {k: np.take(v, s_i, axis=ax).T for k, v in cube.items()}
        fine = None
        if n_fine:
            refined = {k: tf.refine([y, x], v, n_fine) for k, v in fr2.items()}
            fine = (next(iter(refined.values()))[0], {k: r[1] for k, r in refined.items()})
        sdef = _param_def(slice_key)
        s_unit = f' {sdef["unit"]}' if sdef['unit'] else ''
        return tf.fig_media_map(x, y, fr2, levels, t, (labels3[xi], labels3[yi]),
                                fronts=fronts, dark=dark, style=style, fine=fine,
                                title=(f'Media  ({sdef["name"]} = '
                                       f'{_param_token_disp(sdef, s_tok)}{s_unit})'),
                                uirevision=f'g3d-media|{slice_key}|{theme}')
    x, y, depth, av_c, labels, slice_txt = _g3d_front_depths(
        slice_key, slice_idx, values, fronts, levels, bool(centre))
    if n_fine:
        depth = {k: tf.refine([y, x], v, n_fine)[1] for k, v in depth.items()}
        if av_c is not None:
            av_c = tf.refine([y, x], av_c, n_fine)[1]
        x = np.linspace(x.min(), x.max(), n_fine)
        y = np.linspace(y.min(), y.max(), n_fine)
    if not any(np.isfinite(d).any() for d in depth.values()):
        return placeholder_fig('No model reaches the selected fronts at this slice',
                               theme=theme)
    return tf.fig_front_surfaces(x, y, depth, t, labels, av_center=av_c, dark=dark,
                                 title=f'Front depth  ({slice_txt})',
                                 uirevision=f'g3d-depth|{slice_key}|{theme}')


@app.callback(
    Output('apdf-rows', 'children'),
    _slider_value_inputs
    + [Input('apdf-species', 'value'),
       Input('apdf-dens-choice', 'value'),
       Input('apdf-nbins', 'value'),
       Input('apdf-split', 'value'),
       Input('apdf-x', 'value'),
       Input('apdf-log-color', 'value'),
       Input('apdf-overplot-avg', 'value'),
       Input('grid-subtabs', 'value'),
       Input('grid-loaded', 'data'),
       Input('plot-theme', 'value')],
    prevent_initial_call=True,
)
def update_abundance_pdf(*args_in):
    values = list(args_in[:N_PARAMS])
    (species, dens_choice, nbins, split, xvar, log_color, overplot_avg,
     _subtab, _loaded, plot_theme) = args_in[N_PARAMS:]
    theme = _parse_plot_theme(plot_theme)
    if not (state._grid and state._grid.get('has_hdf5')):
        return [dcc.Graph(figure=placeholder_fig(
            'Abundance PDF requires an HDF5 model grid', theme=theme), config=_GRAPH_CFG)]
    selected = _as_str_list(species)
    if not selected:
        return [html.Div('Select one or more species to build abundance PDFs.',
                         className='kosma-muted', style={'padding': '8px'})]
    log_on = bool(log_color)
    over_on = bool(overplot_avg)
    try:
        nb = int(nbins)
    except (TypeError, ValueError):
        nb = 100
    rows = []
    for sp in selected:
        fig = fig_abundance_pdf(values, sp, dens_choice=(dens_choice or 'rel'),
                                n_bins=nb, split_key=split, xvar=xvar,
                                log_color=log_on, overplot_average=over_on,
                                theme=theme)
        rows.append(dcc.Graph(figure=fig, config=_GRAPH_CFG,
                              style={'marginBottom': '14px'}))
    return rows


@app.callback(
    Output('plot-react-formation', 'figure'),
    Output('react-contrib-formation', 'children'),
    Output('plot-react-destruction', 'figure'),
    Output('react-contrib-destruction', 'children'),
    Output('plot-react-network', 'figure'),
    Output('react-network-status', 'children'),
    _slider_value_inputs
    + [Input('react-species', 'value'),
       Input('react-n', 'value'),
       Input('react-ranking', 'value'),
       Input('xscale', 'value'),
       Input('yscale', 'value'),
       Input('x-min', 'value'),
       Input('xvar-choice', 'value'),
       Input('chem-state', 'data'),
       Input('chem-overlay-state', 'data'),
       Input('plot-theme', 'value'),
       Input('react-chain-upstream', 'value'),
       Input('react-chain-downstream', 'value'),
       Input('react-chain-isotopes', 'value'),
       Input('react-chain-ice', 'value'),
       Input('react-species-label-size', 'value'),
       Input('react-partner-label-size', 'value'),
       Input('react-net-highlight', 'data'),
       Input('react-net-hidden', 'data'),
       Input('react-net-mode', 'value'),
       Input('react-dom-k', 'value'),
       Input('react-net-cr', 'value'),
       Input('react-chain-maxnodes', 'value'),
       Input('react-chain-branches', 'value')],
    prevent_initial_call=True,
)
def update_reaction_plots(*args_in):
    values = list(args_in[:N_PARAMS])
    (species, top_n, ranking, xscale, yscale, x_min, xvar, _chem_state, _chem_overlay_state,
     plot_theme, chain_up, chain_down, chain_iso, chain_ice,
     species_pt, partner_pt, net_highlight, net_hidden,
     net_mode, dom_k, net_cr, max_nodes, branches) = args_in[N_PARAMS:]
    top_n = top_n or CHEM_DEFAULT_NREAC
    return make_reaction_plots(values, species, xscale, yscale, top_n,
                               ranking_metric=ranking,
                               theme=_parse_plot_theme(plot_theme),
                               x_min=x_min, xvar=xvar,
                               chain_upstream=chain_up,
                               chain_downstream=chain_down,
                               chain_include_isotopes=bool(chain_iso and 'iso' in chain_iso),
                               chain_include_ice=bool(chain_ice and 'ice' in chain_ice),
                               network_highlight=net_highlight,
                               network_hidden=net_hidden,
                               partner_label_size=partner_pt,
                               species_label_size=species_pt,
                               network_mode=net_mode,
                               dominant_k=dom_k,
                               cr_only=bool(net_cr and 'cr' in net_cr),
                               network_max_nodes=max_nodes,
                               network_branches=branches)


@app.callback(
    Output('react-grid-x', 'options'), Output('react-grid-x', 'value'),
    Output('react-grid-y', 'options'), Output('react-grid-y', 'value'),
    Output('react-grid-panels', 'options'), Output('react-grid-panels', 'value'),
    Input('chem-state', 'data'),
    Input('grid-loaded', 'data'),
    Input('react-grid-y', 'value'),
    State('react-grid-x', 'value'),
    State('react-grid-panels', 'value'),
    prevent_initial_call=True,
)
def populate_react_grid_axes(_chem_state, _loaded, cur_y, cur_x, cur_panels):
    """Varying slider-grid parameters for the x axis / panels, and the panel values.

    ``_grid`` is the HDF5 grid, or the virtual one built from chemistry-only files.
    """
    axis_tokens = (state._grid or {}).get('axis_tokens')
    if not state._chem or not axis_tokens:
        return [], 'crir', [], 'density', [], []
    varying = _varying_param_keys(axis_tokens)
    keys = [k for k in _HC_AXES if k in varying] + [k for k in _HC_AXES if k not in varying]
    opts = [{'label': _param_def(k)['name'] + ('' if k in varying else ' (single value)'),
             'value': k} for k in keys]
    x, y = _hc_default_axes(varying)
    if cur_x in varying and cur_y in varying and cur_x != cur_y:
        x, y = cur_x, cur_y
    y_def = _param_def(y)
    pvals = sorted({round(float(np.log10(y_def['decode'](tok))), 3)
                    for tok in axis_tokens.get(y, [])})
    sym = _PLANE_AXIS_SHORT[y][1]
    popts = [{'label': f'log₁₀({sym}) = {v:.2f}', 'value': v} for v in pvals]
    kept = [v for v in (cur_panels or []) if v in pvals]
    return opts, x, opts, y, popts, kept or pvals[:3]


@app.callback(
    Output('plot-react-grid-share', 'figure'),
    _slider_value_inputs
    + [Input('react-species', 'value'),
       Input('react-n', 'value'),
       Input('react-grid-x', 'value'),
       Input('react-grid-y', 'value'),
       Input('react-grid-panels', 'value'),
       Input('react-grid-group', 'value'),
       Input('react-grid-style', 'value'),
       Input('chem-state', 'data'),
       Input('plot-theme', 'value')],
    prevent_initial_call=True,
)
def update_react_grid_share(*args_in):
    """Chemistry tab: reaction shares across the grid (formation +, destruction −)."""
    values = list(args_in[:N_PARAMS])
    (species, top_n, x_param, y_param, panels, group, style, _state,
     plot_theme) = args_in[N_PARAMS:]
    theme = _parse_plot_theme(plot_theme)
    if not state._chem or not species:
        return placeholder_fig('Load a chemistry grid and pick a species', theme=theme)
    x_param, y_param = x_param or 'crir', y_param or 'density'
    if x_param == y_param:
        return placeholder_fig('Pick different parameters for the x axis and the panels',
                               theme=theme)
    axes = dict(y_param=y_param, x_param=x_param)
    form = _grid_reaction_shares(values, species, 'formation', **axes)
    destr = _grid_reaction_shares(values, species, 'destruction', **axes)
    if not (form or destr):
        return placeholder_fig('No chemistry models for the current slider selection',
                               theme=theme)
    if group in ('partner', 'process'):
        form = _group_shares(form, species, 'formation', by=group)
        destr = _group_shares(destr, species, 'destruction', by=group)
    return fig_reaction_shares_vs_param(form, destr, panels, species,
                                        top_n=top_n or CHEM_DEFAULT_NREAC, theme=theme,
                                        style=style or 'area')


@app.callback(
    Output('react-fam-vary', 'options'), Output('react-fam-vary', 'value'),
    Output('react-fam-context', 'options'), Output('react-fam-context', 'value'),
    Input('chem-state', 'data'),
    Input('grid-loaded', 'data'),
    State('react-fam-vary', 'value'),
    State('react-fam-context', 'value'),
    prevent_initial_call=True,
)
def populate_react_family(_chem_state, _loaded, cur_vary, cur_ctx):
    """Model family: varying grid parameters and context-panel species."""
    axis_tokens = (state._grid or {}).get('axis_tokens')
    varying = _varying_param_keys(axis_tokens) if axis_tokens else []
    if not state._chem or not varying:
        return [], None, [], 'fH2'
    opts = [{'label': _param_def(k)['name'], 'value': k} for k in varying]
    vary = cur_vary if cur_vary in varying else ('fuv' if 'fuv' in varying else varying[0])
    species = state._chem.get('species') or []
    ctx_opts = ([{'label': 'f_H2 = 2n(H2)/n_H', 'value': 'fH2'}]
                + [{'label': f'x({sp})', 'value': sp} for sp in species])
    ctx = cur_ctx if cur_ctx == 'fH2' or cur_ctx in species else 'fH2'
    return opts, vary, ctx_opts, ctx


@app.callback(
    Output('plot-react-family', 'figure'),
    _slider_value_inputs
    + [Input('react-species', 'value'),
       Input('react-n', 'value'),
       Input('react-fam-vary', 'value'),
       Input('react-fam-mode', 'value'),
       Input('react-fam-context', 'value'),
       Input('chem-state', 'data'),
       Input('plot-theme', 'value')],
    prevent_initial_call=True,
)
def update_react_family(*args_in):
    """Chemistry tab: depth profiles of the model family along one parameter."""
    values = list(args_in[:N_PARAMS])
    species, top_n, vary, mode, context, _state, plot_theme = args_in[N_PARAMS:]
    theme = _parse_plot_theme(plot_theme)
    if not state._chem or not species or not vary:
        return placeholder_fig('Load a chemistry grid and pick a species', theme=theme)
    mode, context = mode or 'destruction', context or 'fH2'
    fam = _family_profiles(values, vary, species, mode,
                           top_k=top_n or CHEM_DEFAULT_NREAC, context=context)
    return fig_family_profiles(fam, species, mode, context=context, theme=theme)


@app.callback(
    [Output(f'net-slider-{d}', prop) for d in range(N_PARAMS) for prop in ('max', 'marks')]
    + [Output(f'net-slider-wrap-{d}', 'style') for d in range(N_PARAMS)]
    + [Output(f'net-slabel-{d}', 'children') for d in range(N_PARAMS)],
    [Input(f'slider-{d}', prop) for d in range(N_PARAMS) for prop in ('max', 'marks')]
    + [Input({'role': 'slider-wrap', 'idx': d}, 'style') for d in range(N_PARAMS)]
    + [Input(f'slabel-{d}', 'children') for d in range(N_PARAMS)],
)
def mirror_net_slider_props(*args):
    """Network sliders show the same range, marks, visibility and label as the grid sliders."""
    return list(args)


@app.callback(
    [Output(f'slider-{d}', 'value', allow_duplicate=True) for d in range(N_PARAMS)]
    + [Output(f'net-slider-{d}', 'value') for d in range(N_PARAMS)],
    [Input(f'slider-{d}', 'value') for d in range(N_PARAMS)]
    + [Input(f'net-slider-{d}', 'value') for d in range(N_PARAMS)],
    prevent_initial_call=True,
)
def sync_net_sliders(*vals):
    """Two-way sync: moving either copy moves the other (one callback, no loop)."""
    keep = [dash.no_update] * N_PARAMS  # don't echo into the moved copy (re-fires plots)
    if str(dash.callback_context.triggered_id or '').startswith('net-slider-'):
        return list(vals[N_PARAMS:]) + keep
    return keep + list(vals[:N_PARAMS])


@app.callback(Output('react-dom-k', 'disabled'), Input('react-net-mode', 'value'))
def toggle_react_dom_k(mode):
    """Reactions / species only applies in Dominant mode."""
    return mode != 'dominant'


@app.callback(
    Output('react-net-highlight', 'data'),
    Input('plot-react-network', 'clickData'),
    Input('btn-react-net-clear', 'n_clicks'),
    Input('react-species', 'value'),
    State('react-net-highlight', 'data'),
    prevent_initial_call=True,
)
def update_react_net_highlight(click_data, clear_clicks, species, current):
    """Click a species box to isolate its links; Clear / species change resets."""
    from dash import ctx
    import re
    trig = getattr(ctx, 'triggered_id', None)
    if trig in ('btn-react-net-clear', 'react-species'):
        return None
    if not click_data:
        return current
    pts = click_data.get('points') or []
    if not pts:
        return current
    pt = pts[0]
    # Node traces carry plain species names in customdata.
    name = None
    cd = pt.get('customdata')
    if isinstance(cd, (list, tuple)):
        cd = cd[0] if cd else None
    if cd is not None and str(cd).strip():
        name = str(cd).strip()
    if not name:
        # Fallback: marker text may be HTML-formatted (CO⁺, H₂O, …).
        raw = pt.get('text')
        if raw:
            plain = re.sub(r'<[^>]+>', '', str(raw)).strip()
            # Reject empty / multi-line hover garbage; species labels are short.
            if plain and '\n' not in plain and len(plain) <= 24:
                name = plain
    if not name:
        # Clicked an edge / empty area — keep current highlight.
        return current
    # Toggle off if the same box is clicked again.
    return None if current == name else name


def _hidden_species_bar(hidden):
    """Chip row of hidden species; click a chip to restore that box."""
    names = [str(n).strip() for n in (hidden or []) if str(n).strip()]
    if not names:
        return html.Div()
    chips = []
    for n in names:
        chips.append(html.Button(
            n,
            id={'type': 'react-net-unhide', 'name': n},
            n_clicks=0,
            title=f'Show {n} again',
            style={'padding': '3px 9px', 'fontSize': '12px', 'marginRight': '6px',
                   'marginBottom': '4px', 'border': '1px solid #c5b48a',
                   'borderRadius': '12px', 'backgroundColor': 'rgba(234, 179, 8, 0.14)',
                   'cursor': 'pointer', 'color': 'var(--text)'},
        ))
    return html.Div([
        html.Span('Hidden: ', style={'fontSize': '12px', 'color': 'var(--text-muted)',
                                     'marginRight': '6px'}),
        html.Div(chips, style={'display': 'inline'}),
        html.Span(' (click a name to restore)',
                  style={'fontSize': '12px', 'color': 'var(--text-muted)', 'marginLeft': '4px'}),
    ])


@app.callback(
    Output('react-net-hidden', 'data'),
    Input('btn-react-net-hide', 'n_clicks'),
    Input('btn-react-net-show-all', 'n_clicks'),
    Input({'type': 'react-net-unhide', 'name': ALL}, 'n_clicks'),
    Input('react-species', 'value'),
    State('react-net-highlight', 'data'),
    State('react-net-hidden', 'data'),
    prevent_initial_call=True,
)
def update_react_net_hidden(hide_clicks, show_all_clicks, _unhide_clicks,
                            species, highlight, current):
    """Hide the highlighted species, restore one chip, or restore all."""
    from dash import ctx
    trig = getattr(ctx, 'triggered_id', None)
    hidden = [str(n).strip() for n in (current or []) if str(n).strip()]
    if trig in ('react-species', 'btn-react-net-show-all'):
        return []
    if isinstance(trig, dict) and trig.get('type') == 'react-net-unhide':
        name = str(trig.get('name') or '').strip()
        return [n for n in hidden if n != name]
    if trig != 'btn-react-net-hide':
        return hidden
    name = str(highlight or '').strip()
    if not name:
        return hidden
    # The chemistry-tab species is the tree root and cannot be removed.
    if species and chem_network._species_match_key(name) == chem_network._species_match_key(species):
        return hidden
    if any(chem_network._species_match_key(n) == chem_network._species_match_key(name)
           for n in hidden):
        return hidden
    hidden.append(name)
    return hidden


@app.callback(
    Output('react-net-hidden-bar', 'children'),
    Input('react-net-hidden', 'data'),
)
def update_react_net_hidden_bar(hidden):
    return _hidden_species_bar(hidden)


@app.callback(
    Output('fit-available-lines', 'children'),
    Output('fit-line-keys', 'data'),
    Input('simline-state', 'data'),
    Input('fit-idef', 'value'),
)
def update_fit_available_lines(_simline_state, idef):
    if not state._simline:
        return 'Load line intensities on the Load tab to see available line keys.', []
    keys = gf.list_fit_line_keys(state._simline, idef or SIMLINE_DEFAULT_IDEF)
    if not keys:
        return 'No transitions found for the selected intensity units.', []
    preview = ', '.join(keys[:12])
    suffix = f' … (+{len(keys) - 12} more)' if len(keys) > 12 else ''
    return html.Span([
        html.Strong(f'{len(keys)} lines available'),
        html.Span(f' (e.g. {preview}{suffix}). Each line is named by its transition and '
                  'rest frequency; type in the Line field to filter, or type A/B for an '
                  'observed ratio map.'),
    ]), keys


@app.callback(
    Output({'type': 'fit-line', 'index': MATCH}, 'options'),
    Input('fit-line-keys', 'data'),
    Input({'type': 'fit-line', 'index': MATCH}, 'search_value'),
    State({'type': 'fit-line', 'index': MATCH}, 'value'),
)
def fit_line_options(keys, search, value):
    """Loaded line keys, plus a typed or chosen ``A/B`` ratio name."""
    keys = list(keys or [])
    for extra in (value, (search or '').strip()):
        if extra and gf.is_ratio_name(extra) and extra not in keys:
            keys.append(extra)
    return [{'label': k, 'value': k} for k in keys]


@app.callback(
    Output('fit-line-rows', 'children'),
    Input('btn-fit-add-line', 'n_clicks'),
    Input('btn-fit-add-maps', 'n_clicks'),
    Input({'type': 'fit-row-del', 'index': ALL}, 'n_clicks'),
    State('fit-line-rows', 'children'),
    State({'type': 'fit-line', 'index': ALL}, 'value'),
    State({'type': 'fit-map', 'index': ALL}, 'value'),
    prevent_initial_call=True,
)
def edit_fit_line_rows(_n_add, _n_maps, _n_del, rows, lines, maps):
    """Add a Map-fit line row (or one row per picked map), or remove a row."""
    trig = dash.callback_context.triggered_id
    rows = list(rows or [])
    nxt = max((r['props']['id']['index'] for r in rows), default=-1) + 1
    if trig == 'btn-fit-add-line':
        return rows + [_fit_line_row(nxt)]
    if trig == 'btn-fit-add-maps':
        start = next((m for m in maps if m), '')
        picked = _native_pick_file('Select observed 2-D FITS maps (one line each)',
                                   start, _FITS_FILETYPES, multiple=True)
        paths = [os.path.abspath(os.path.expanduser(p.strip()))
                 for p in (picked or '').splitlines() if p.strip()]
        if not paths:
            raise PreventUpdate
        # Blank rows (no line, no map) are replaced by the picked maps.
        kept = [r for r, ln, mp in zip(rows, lines, maps) if ln or (mp or '').strip()]
        return kept + [_fit_line_row(nxt + i, p) for i, p in enumerate(paths)]
    if isinstance(trig, dict) and any(t['value'] for t in dash.callback_context.triggered):
        kept = [r for r in rows if r['props']['id']['index'] != trig['index']]
        return kept or [_fit_line_row(nxt)]
    raise PreventUpdate


def _fit_row_browse(n_clicks, current, title):
    if not n_clicks:
        raise PreventUpdate
    picked = _native_pick_file(title, current, _FITS_FILETYPES)
    if not picked:
        raise PreventUpdate
    return os.path.abspath(os.path.expanduser(picked))


@app.callback(
    Output({'type': 'fit-map', 'index': MATCH}, 'value'),
    Input({'type': 'fit-map-browse', 'index': MATCH}, 'n_clicks'),
    State({'type': 'fit-map', 'index': MATCH}, 'value'),
    prevent_initial_call=True,
)
def browse_fit_map(n_clicks, current):
    return _fit_row_browse(n_clicks, current, 'Select the observed 2-D FITS map')


@app.callback(
    Output({'type': 'fit-err', 'index': MATCH}, 'value'),
    Input({'type': 'fit-err-browse', 'index': MATCH}, 'n_clicks'),
    State({'type': 'fit-err', 'index': MATCH}, 'value'),
    State({'type': 'fit-map', 'index': MATCH}, 'value'),
    prevent_initial_call=True,
)
def browse_fit_err(n_clicks, current, map_path):
    try:
        float(current)
        current = ''  # a number is not a folder; start next to the map instead
    except (TypeError, ValueError):
        pass
    return _fit_row_browse(n_clicks, current or map_path, 'Select the error FITS map')


def _chi2_detail_figure(figs, key, default_msg, *, theme='light'):
    """Return a chi² analysis figure or a themed placeholder."""
    fig = figs.get(key)
    if fig is not None:
        return fig
    return placeholder_fig(default_msg, theme=theme)


@app.callback(
    Output('fit-status', 'children'),
    Output('fit-state', 'data'),
    Output('plot-fit-x', 'figure'),
    Output('plot-fit-y', 'figure'),
    Output('plot-fit-z', 'figure'),
    Output('plot-fit-chi2', 'figure'),
    Output('plot-fit-dominant', 'figure'),
    Output('plot-fit-kde', 'figure'),
    Output('plot-fit-chi2-pixel', 'figure'),
    Output('plot-fit-chi2-corner', 'figure'),
    Output('plot-fit-chi2-z', 'figure'),
    Output('plot-fit-chi2-bars', 'figure'),
    Output('plot-fit-species-contours', 'figure'),
    Output('fit-progress-interval', 'disabled', allow_duplicate=True),
    Output('fit-progress-wrap', 'style', allow_duplicate=True),
    Output('fit-progress-fill', 'style', allow_duplicate=True),
    Output('fit-progress-label', 'children', allow_duplicate=True),
    Input('btn-run-map-fit', 'n_clicks'),
    State({'type': 'fit-line', 'index': ALL}, 'value'),
    State({'type': 'fit-map', 'index': ALL}, 'value'),
    State({'type': 'fit-err', 'index': ALL}, 'value'),
    State('fit-nh-map', 'value'),
    State('fit-output-dir', 'value'),
    State('fit-idef', 'value'),
    State('fit-nz', 'value'),
    State('fit-ny', 'value'),
    State('fit-nx', 'value'),
    State('fit-method', 'value'),
    State('fit-chi2-i', 'value'),
    State('fit-chi2-j', 'value'),
    State('fit-options', 'value'),
    State('fit-mode', 'value'),
    State('plot-theme', 'value'),
    State('grid-colorscale', 'value'),
    State('fit-state', 'data'),
    State('fit-ov-dist', 'value'),
    State('fit-ov-radii', 'value'),
    State('fit-ov-scale', 'value'),
    State('fit-ov-color', 'value'),
    prevent_initial_call=True,
)
def handle_map_fit(n_clicks, fit_lines, fit_maps, fit_errors, nh_map, output_dir, idef,
                   nz, ny, nx, method, chi2_i, chi2_j, fit_options, fit_mode,
                   plot_theme, grid_colorscale, state, ov_dist, ov_radii, ov_scale, ov_color):
    theme = _parse_plot_theme(plot_theme)
    colorscale = _parse_grid_colorscale(grid_colorscale)
    empty = placeholder_fig('Run a map fit', theme=theme)
    chi2_empty = placeholder_fig('Enable “χ² analysis at pixel” and run a fit', theme=theme)
    kde_empty = placeholder_fig('Run a map fit to see parameter KDEs', theme=theme)
    no_bar = (dash.no_update,) * 4
    if not n_clicks:
        return (dash.no_update, dash.no_update, empty, empty, empty, empty, empty, kde_empty,
                chi2_empty, chi2_empty, chi2_empty, chi2_empty, chi2_empty) + no_bar
    with state._probe_job_lock:
        if state._fit_progress['running']:
            return (html.Span('A map fit is already running…', className='kosma-muted'),
                    *(dash.no_update,) * 12, *no_bar)
        state._fit_progress.update(running=True, frac=0.0, message='Starting…', error=None)

    opts = fit_options or []
    try:
        result = run_map_fit_job(
            fit_lines, fit_maps, fit_errors, nh_map, output_dir, idef, nz, ny, nx, method,
            chi2_i, chi2_j, opts, opts, opts, opts, atten_refit='atten' in opts,
            fit_method=fit_mode or 'chi2',
        )
    except Exception as exc:
        with state._probe_job_lock:
            state._fit_progress['running'] = False
        err = html.Span(f'\u2717  {exc}',
                        style={'color': '#d62728', 'fontWeight': '600'})
        return (err, (state or 0) + 1, empty, empty, empty, empty, empty, kde_empty,
                chi2_empty, chi2_empty, chi2_empty, chi2_empty, chi2_empty,
                True, {'display': 'none'}, dash.no_update, dash.no_update)

    with state._probe_job_lock:  # before drawing, so a figure error cannot block later fits
        state._fit_progress.update(running=False, frac=1.0, message='Done')
    # WCS from the reference observed FITS (stored on the result)
    try:
        figs = gf.fit_result_figures(
            result, theme=theme, colorscale=colorscale,
            overlay=_fit_map_overlay(ov_dist, ov_radii, ov_scale, ov_color))
    except Exception as exc:  # the fit worked; say so instead of a silent blank page
        err = html.Span(f'\u2717  Fit finished and FITS saved to '
                        f'{result.get("output_dir", "")}, but drawing the figures failed: '
                        f'{type(exc).__name__}: {exc}',
                        style={'color': '#d62728', 'fontWeight': '600'})
        return (err, (state or 0) + 1, empty, empty, empty, empty, empty, kde_empty,
                chi2_empty, chi2_empty, chi2_empty, chi2_empty, chi2_empty,
                True, {'display': 'none'}, dash.no_update, dash.no_update)
    ref = result.get('reference_line', '')
    nlines = len(result.get('lines_fitted') or [])
    axes_label = result.get('fit_axes_label') or result.get('fit_axis_config', {}).get('axis_x', '')
    status = html.Span([
        html.Span('\u2713  Map fit complete. ', style={'color': '#2ca02c', 'fontWeight': '700'}),
        html.Span('Bayesian grid posterior (median, 16–84 %). '
                  if result.get('fit_method') == 'bayes' else 'χ² minimum. '),
        html.Span(f'{nlines} line(s), fit axes: {axes_label}, reference footprint: {ref}'
                  + (', intensities per N_H. ' if result.get('column_density_corrected')
                     else '. ')),
        html.Span('FITS saved to '),
        html.Code(result.get('output_dir', '')),
        html.Span(f"  \u2014  x: {os.path.basename(result.get('x_fits_path', ''))}, "
                  f"y: {os.path.basename(result.get('y_fits_path', ''))}, "
                  f"z: {os.path.basename(result.get('z_fits_path', ''))}"),
    ])
    chi2_fig = figs.get('chi2', placeholder_fig('No reduced χ² map', theme=theme))
    dom_fig = figs.get(
        'chi2_dominant',
        placeholder_fig('No dominant χ² contributor map', theme=theme),
    )
    return (
        status, (state or 0) + 1,
        figs.get('x', empty), figs.get('y', empty),
        figs.get('z', empty), chi2_fig, dom_fig,
        _chi2_detail_figure(figs, 'kde', 'No KDE (need ≥2 valid pixels per axis)', theme=theme),
        _chi2_detail_figure(figs, 'chi2_pixel_map', 'No χ² map (run fit with χ² analysis)', theme=theme),
        _chi2_detail_figure(figs, 'chi2_corner', 'No χ² corner plot (enable χ² analysis)', theme=theme),
        _chi2_detail_figure(figs, 'chi2_z_profile', 'No third-axis χ² profile', theme=theme),
        _chi2_detail_figure(figs, 'chi2_bars', 'No observed vs model bars', theme=theme),
        _chi2_detail_figure(figs, 'species_contours', 'No species contours (enable χ² analysis)', theme=theme),
        True, {'display': 'block'}, {'width': '100%'}, '100%  ·  Done',
    )


# Start the Map fit progress bar in the browser at the click, before the (long) fit
# callback returns; poll_fit_progress then redraws it from ``_fit_progress``.
app.clientside_callback(
    """
    function(n) {
        if (!n) { return window.dash_clientside.no_update; }
        return [false, {'display': 'block'}, {'width': '0%'}, '0%  ·  Starting…'];
    }
    """,
    Output('fit-progress-interval', 'disabled'),
    Output('fit-progress-wrap', 'style'),
    Output('fit-progress-fill', 'style'),
    Output('fit-progress-label', 'children'),
    Input('btn-run-map-fit', 'n_clicks'),
    prevent_initial_call=True,
)


@app.callback(
    Output('fit-progress-fill', 'style', allow_duplicate=True),
    Output('fit-progress-label', 'children', allow_duplicate=True),
    Input('fit-progress-interval', 'n_intervals'),
    prevent_initial_call=True,
)
def poll_fit_progress(_n):
    """Redraw the Map fit progress bar while a fit runs."""
    snap = _probe_snapshot(state._fit_progress)
    if not snap.get('running'):
        raise PreventUpdate
    pct = int(round(100.0 * float(snap.get('frac') or 0.0)))
    return {'width': f'{pct}%'}, f'{pct}%  ·  {snap.get("message") or "Working…"}'


@app.callback(
    Output('plot-fit-x', 'figure', allow_duplicate=True),
    Output('plot-fit-y', 'figure', allow_duplicate=True),
    Output('plot-fit-z', 'figure', allow_duplicate=True),
    Output('plot-fit-chi2', 'figure', allow_duplicate=True),
    Output('plot-fit-dominant', 'figure', allow_duplicate=True),
    Output('plot-fit-kde', 'figure', allow_duplicate=True),
    Output('plot-fit-chi2-pixel', 'figure', allow_duplicate=True),
    Output('plot-fit-chi2-corner', 'figure', allow_duplicate=True),
    Output('plot-fit-chi2-z', 'figure', allow_duplicate=True),
    Output('plot-fit-chi2-bars', 'figure', allow_duplicate=True),
    Output('plot-fit-species-contours', 'figure', allow_duplicate=True),
    Output('plot-fit-delta-att', 'figure'),
    Output('plot-fit-atten-x', 'figure'),
    Output('plot-fit-atten-y', 'figure'),
    Output('plot-fit-atten-z', 'figure'),
    Output('plot-fit-sigma-x', 'figure'),
    Output('plot-fit-sigma-y', 'figure'),
    Output('plot-fit-sigma-z', 'figure'),
    Output('plot-fit-edge', 'figure'),
    Output('plot-fit-posterior', 'figure'),
    Input('plot-theme', 'value'),
    Input('grid-colorscale', 'value'),
    Input('fit-state', 'data'),
    Input('fit-ov-dist', 'value'),
    Input('fit-ov-radii', 'value'),
    Input('fit-ov-scale', 'value'),
    Input('fit-ov-color', 'value'),
    prevent_initial_call=True,
)
def refresh_fit_figures_on_theme(plot_theme, grid_colorscale, _fit_state,
                                 ov_dist, ov_radii, ov_scale, ov_color):
    if not state._fit_results:
        return (dash.no_update,) * 20
    theme = _parse_plot_theme(plot_theme)
    colorscale = _parse_grid_colorscale(grid_colorscale)
    figs = gf.fit_result_figures(state._fit_results, theme=theme, colorscale=colorscale,
                                 overlay=_fit_map_overlay(ov_dist, ov_radii, ov_scale, ov_color))
    empty = placeholder_fig('Run a map fit', theme=theme)
    return (
        figs.get('x', empty), figs.get('y', empty),
        figs.get('z', empty),
        figs.get('chi2', placeholder_fig('No reduced χ² map', theme=theme)),
        figs.get('chi2_dominant', placeholder_fig('No dominant χ² contributor map', theme=theme)),
        _chi2_detail_figure(figs, 'kde', 'No KDE (need ≥2 valid pixels per axis)', theme=theme),
        _chi2_detail_figure(figs, 'chi2_pixel_map', 'No χ² map (run fit with χ² analysis)', theme=theme),
        _chi2_detail_figure(figs, 'chi2_corner', 'No χ² corner plot (enable χ² analysis)', theme=theme),
        _chi2_detail_figure(figs, 'chi2_z_profile', 'No third-axis χ² profile', theme=theme),
        _chi2_detail_figure(figs, 'chi2_bars', 'No observed vs model bars', theme=theme),
        _chi2_detail_figure(figs, 'species_contours', 'No species contours (enable χ² analysis)', theme=theme),
        figs.get('delta_att', placeholder_fig(
            'No Δ map — load an attenuated line-intensity overlay and tick the Δ option',
            theme=theme)),
        *(figs.get(f'atten_{ax}', placeholder_fig(
            'No attenuated-CR fit — load an attenuated line-intensity overlay and tick Δ',
            theme=theme)) for ax in ('x', 'y', 'z')),
        *(figs.get(f'sigma_{ax}', placeholder_fig(
            'No σ map — choose the Bayesian method or tick “uncertainty maps”',
            theme=theme)) for ax in ('x', 'y', 'z')),
        figs.get('edge', placeholder_fig('Edge probability: Bayesian fit method only',
                                         theme=theme)),
        figs.get('posterior', placeholder_fig(
            'Enable “χ² analysis at pixel” and run a fit for the posterior at the pixel',
            theme=theme)),
    )


def _fit_map_overlay(dist, radii_text, scale, color):
    """Physical circle / scale-bar overlay spec for the fitted maps, or None."""
    try:
        dist = float(dist)
    except (TypeError, ValueError):
        return None
    radii = []
    for part in str(radii_text or '').replace(';', ',').split(','):
        try:
            if float(part) > 0:
                radii.append(float(part))
        except ValueError:
            continue
    if dist <= 0 or not (radii or scale):
        return None
    return {'distance_pc': dist, 'radii_pc': radii, 'scale_pc': scale or 0,
            'color': (color or 'red').strip() or 'red'}


@app.callback(
    Output('plot-fit-chi2-pixel', 'figure', allow_duplicate=True),
    Output('plot-fit-chi2-corner', 'figure', allow_duplicate=True),
    Output('plot-fit-chi2-z', 'figure', allow_duplicate=True),
    Output('plot-fit-chi2-bars', 'figure', allow_duplicate=True),
    Output('plot-fit-species-contours', 'figure', allow_duplicate=True),
    Output('plot-fit-posterior', 'figure', allow_duplicate=True),
    Input('fit-chi2-i', 'value'),
    Input('fit-chi2-j', 'value'),
    Input('fit-state', 'data'),
    State('plot-theme', 'value'),
    State('grid-colorscale', 'value'),
    prevent_initial_call=True,
)
def refresh_chi2_at_pixel(chi2_i, chi2_j, _fit_state, plot_theme, grid_colorscale):
    """Re-run χ² analysis when the pixel row/col changes after a fit."""
    theme = _parse_plot_theme(plot_theme)
    colorscale = _parse_grid_colorscale(grid_colorscale)
    chi2_empty = placeholder_fig('Run a map fit with χ² analysis enabled', theme=theme)
    if not state._fit_results or not state._fit_results.get('chi2_reanalysis'):
        return (chi2_empty,) * 6
    if chi2_i is None or chi2_j is None:
        figs = gf.chi2_analysis_figures(state._fit_results, theme=theme, colorscale=colorscale)
    else:
        try:
            pixel = (int(chi2_i), int(chi2_j))
        except (TypeError, ValueError):
            figs = gf.chi2_analysis_figures(state._fit_results, theme=theme, colorscale=colorscale)
        else:
            updated = gf.run_chi2_at_pixel(state._fit_results, pixel)
            if updated:
                state._fit_results.update({
                    k: updated[k]
                    for k in (
                        'chi2_analysis', 'chi2_analysis_pixel', 'chi2_observed_values',
                        'chi2_observed_errors', 'chi2_subtitle',
                    )
                    if k in updated
                })
            figs = gf.chi2_analysis_figures(
                state._fit_results, theme=theme, colorscale=colorscale, chi2_pixel=pixel,
            )
    return (
        _chi2_detail_figure(figs, 'chi2_pixel_map', 'No χ² map', theme=theme),
        _chi2_detail_figure(figs, 'chi2_corner', 'No χ² corner plot at this pixel', theme=theme),
        _chi2_detail_figure(figs, 'chi2_z_profile', 'No third-axis χ² profile', theme=theme),
        _chi2_detail_figure(figs, 'chi2_bars', 'No observed vs model bars', theme=theme),
        _chi2_detail_figure(figs, 'species_contours', 'No species contours at this pixel', theme=theme),
        gf.fig_posterior_marginals(
            gf.posterior_marginals_at_pixel(
                state._fit_results, state._fit_results.get('chi2_analysis_pixel')),
            state._fit_results, theme=theme, colorscale=colorscale,
        ) or placeholder_fig('No posterior at this pixel (outside the map, no valid '
                             'data, or no model within the χ² cap)', theme=theme),
    )


@app.callback(
    Output('cr-atten-profiles', 'data'),
    Output('cr-atten-active', 'options'),
    Output('cr-atten-active', 'value'),
    Input('cr-atten-add', 'n_clicks'),
    Input('cr-atten-add-overlay', 'n_clicks'),
    Input('cr-atten-clear', 'n_clicks'),
    _slider_value_inputs,
    State('cr-atten-profiles', 'data'),
    State('cr-atten-active', 'value'),
    prevent_initial_call=True,
)
def manage_cr_atten_profiles(n_add, n_add_ov, n_clear, *args_in):
    slider_values = list(args_in[:N_PARAMS])
    profiles = list(args_in[N_PARAMS] or [])
    cur_active = list(args_in[N_PARAMS + 1] or [])

    trigger = (dash.callback_context.triggered[0]['prop_id'].split('.')[0]
               if dash.callback_context.triggered else '')

    def _entry(tokens):
        tokens = [int(t) for t in tokens]
        key = ','.join(str(t) for t in tokens)
        return {'key': key, 'tokens': tokens, 'label': _cr_atten_profile_label(tokens)}

    def _sync_options_active(data, active):
        opts = [
            {'label': _cr_atten_profile_label(p['tokens']), 'value': p['key']}
            for p in data
        ]
        valid = {o['value'] for o in opts}
        active = [k for k in active if k in valid]
        if not active and opts:
            active = [o['value'] for o in opts]
        return opts, active

    if trigger == 'cr-atten-clear':
        return [], [], []

    existing = {p['key']: p for p in profiles}

    if trigger == 'cr-atten-add':
        tokens = _tokens_from_values(slider_values)
        if tokens is not None and _filepath_for_tokens(tokens):
            existing[_entry(tokens)['key']] = _entry(tokens)

    elif trigger == 'cr-atten-add-overlay':
        for tokens in _overlay_variants_for_sliders(slider_values):
            if _filepath_for_tokens(tokens):
                ent = _entry(tokens)
                existing[ent['key']] = ent

    profiles = list(existing.values())
    opts, active = _sync_options_active(profiles, cur_active)
    return profiles, opts, active


@app.callback(
    Output('plot-cr-atten', 'figure'),
    Input('cr-atten-profiles', 'data'),
    Input('cr-atten-active', 'value'),
    Input('cr-atten-xaxis', 'value'),
    Input('cr-atten-options', 'value'),
    Input('cr-atten-stop-rate', 'value'),
    Input('plot-theme', 'value'),
    prevent_initial_call=True,
)
def update_cr_atten_plot(profiles, active, x_axis, options, stop_rate, plot_theme):
    opts = options or []
    return fig_cr_attenuation(
        profiles,
        active,
        x_axis=x_axis or 'nh2',
        show_padovani='padovani' in opts,
        extrapolate='extrap' in opts,
        stopping_rate=stop_rate,
        show_threshold='threshold' in opts,
        theme=_parse_plot_theme(plot_theme),
    )


def _probe_available_tracers(quantity, idef):
    if quantity == 'intensity':
        return gf.list_simline_line_keys(state._simline, idef or SIMLINE_DEFAULT_IDEF)
    return list((state._grid or {}).get('species') or [])


def _probe_typical_tracers(names, quantity):
    names = list(names or [])
    if quantity == 'intensity':
        picked = [n for n in names if n.split('(')[0] in PROBE_TYPICAL_SPECIES]
        return picked[:12] or names[:8]
    picked = [s for s in PROBE_TYPICAL_SPECIES if s in names]
    return picked or names[:8]


def _probe_filter_flags(filter_value):
    if filter_value == 'species':
        return True, False
    if filter_value == 'ratios':
        return False, True
    return False, False


def _probe_regime_options(ranking):
    regimes = sorted((ranking or {}).get('crir_regimes') or [],
                     key=lambda r: (r.get('lo', 0.0), r.get('name', '')))
    opts = []
    for r in regimes:
        lo, hi = r.get('lo'), r.get('hi')
        if lo is not None and hi is not None:
            label = pr.crir_regime_label(lo, hi, wrap=False)
        else:
            label = r.get('label') or r['name']
        opts.append({'label': label, 'value': r['name']})
    return opts, [o['value'] for o in opts]


_PR_ENV_COLUMNS = [
    ('Rank', 'Rank', 'int'),
    ('Species', 'Tracer', 'str'),
    ('Regime', 'CRIR regime', 'str'),
    ('n', 'n_H', 'phys'),
    ('fuv', 'G₀', 'phys'),
    ('probe_score', 'S', 'score'),
    ('functional_factor', 'F', 'score'),
    ('variation_factor', 'V', 'score'),
    ('trend', 'Trend', 'str'),
    ('n_reversals', 'Reversals', 'int'),
    ('log_dynamic_range', 'Δlog y', 'score'),
    ('Quartile', 'Relative Q', 'str'),
    ('Absolute_Quartile', 'Absolute Q', 'str'),
    ('Is_Ratio', 'Ratio?', 'bool'),
]
_PR_ROBUST_COLUMNS = [
    ('Species', 'Tracer', 'str'),
    ('Regime', 'CRIR regime', 'str'),
    ('Peak_Probe_Score', 'Peak S', 'score'),
    ('Median_Probe_Score', 'Median S', 'score'),
    ('Best_n', 'Best n_H', 'phys'),
    ('Best_fuv', 'Best G₀', 'phys'),
    ('Frac_Good_Environments', 'Good env.', 'pct'),
    ('N_Good_Environments', 'N good', 'int'),
    ('N_Environments', 'N env.', 'int'),
    ('Is_Ratio', 'Ratio?', 'bool'),
]
_PR_SUMMARY_COLUMNS = [
    ('Rank', 'Rank', 'int'),
    ('Species', 'Tracer', 'str'),
    ('Regime', 'CRIR regime', 'str'),
    ('Median_Probe_Score', 'Median S', 'score'),
    ('Mean_Probe_Score', 'Mean S', 'score'),
    ('P25_Probe_Score', 'P25 S', 'score'),
    ('P75_Probe_Score', 'P75 S', 'score'),
    ('Max_Probe_Score', 'Max S', 'score'),
    ('Median_Functional', 'Median F', 'score'),
    ('Median_Variation', 'Median V', 'score'),
    ('Median_Spearman_Rho', 'Median ρ', 'score'),
    ('Median_Net_Log_Slope', 'Median slope', 'score'),
    ('Median_Log_Dynamic_Range', 'Median Δlog y', 'score'),
    ('Frac_Strong_Environments', 'Strong env.', 'pct'),
    ('Frac_Good_Environments', 'Good env.', 'pct'),
    ('Frac_Observable', 'Observable', 'pct'),
    ('Frac_Monotonic', 'Monotonic', 'pct'),
    ('Quartile', 'Quartile', 'str'),
    ('N_Environments', 'N env.', 'int'),
    ('Is_Ratio', 'Ratio?', 'bool'),
]
_PR_SLICE_COLUMNS = [
    ('Species', 'Tracer', 'str'),
    ('Regime', 'CRIR regime', 'str'),
    ('n', 'n_H', 'phys'),
    ('fuv', 'G₀', 'phys'),
    ('probe_score', 'S', 'score'),
    ('functional_factor', 'F', 'score'),
    ('variation_factor', 'V', 'score'),
    ('trend', 'Trend', 'str'),
    ('n_reversals', 'Reversals', 'int'),
    ('log_dynamic_range', 'Δlog y', 'score'),
    ('observable', 'Observable', 'bool'),
    ('score_status', 'Status', 'str'),
]


@app.callback(
    Output('pr-tracers', 'options'),
    Output('pr-tracers', 'value'),
    Output('pr-idef-wrap', 'style'),
    Input('grid-loaded', 'data'),
    Input('simline-state', 'data'),
    Input('pr-quantity', 'value'),
    Input('pr-idef', 'value'),
    Input('pr-btn-typical', 'n_clicks'),
    Input('pr-btn-all', 'n_clicks'),
    State('pr-tracers', 'value'),
)
def sync_probe_tracers(_loaded, _sim_state, quantity, idef, n_typ, n_all, current):
    quantity = quantity or 'rel_abund'
    names = _probe_available_tracers(quantity, idef)
    opts = [{'label': n, 'value': n} for n in names]
    trigger = (dash.callback_context.triggered[0]['prop_id'].split('.')[0]
               if dash.callback_context.triggered else '')
    valid = set(names)
    kept = [v for v in _as_str_list(current) if v in valid]
    if trigger == 'pr-btn-all':
        value = names
    elif trigger == 'pr-btn-typical' or trigger in (
            'pr-quantity', 'grid-loaded', 'simline-state', 'pr-idef', ''):
        value = _probe_typical_tracers(names, quantity)
    else:
        value = kept or _probe_typical_tracers(names, quantity)
    idef_style = dict(_CTRL_BOX)
    idef_style['minWidth'] = '160px'
    if quantity != 'intensity':
        idef_style['display'] = 'none'
    return opts, value, idef_style


@app.callback(
    Output('pr-status', 'children', allow_duplicate=True),
    Output('pr-progress-interval', 'disabled', allow_duplicate=True),
    Output('pr-progress-wrap', 'style', allow_duplicate=True),
    Output('pr-progress-fill', 'style', allow_duplicate=True),
    Output('pr-progress-label', 'children', allow_duplicate=True),
    Output('pr-btn-compute', 'disabled', allow_duplicate=True),
    Input('pr-btn-compute', 'n_clicks'),
    State('pr-quantity', 'value'),
    State('pr-tracers', 'value'),
    State('pr-include-ratios', 'value'),
    State('pr-idef', 'value'),
    State('pr-plateau-factor', 'value'),
    State('pr-min-abund', 'value'),
    State('pr-min-points', 'value'),
    State('pr-min-span', 'value'),
    State('pr-var-cap', 'value'),
    State('pr-good-score', 'value'),
    State('pr-regime-edges', 'value'),
    State('pr-interp-enable', 'value'),
    State('pr-interp-n', 'value'),
    *[State(f'slider-{d}', 'value') for d in range(N_PARAMS)],
    prevent_initial_call=True,
)
def handle_probe_ranking(n_clicks, quantity, tracers, include_ratios, idef,
                         plateau_factor, min_abund, min_points, min_span,
                         var_cap, good_score, regime_edges,
                         interp_enable, interp_n, *slider_values):
    if not n_clicks:
        raise PreventUpdate
    with state._probe_job_lock:
        if state._probe_progress['running']:
            return (
                html.Span('Ranking already running…', className='kosma-muted'),
                False,
                {'display': 'block'},
                {'width': f'{int(100 * state._probe_progress["frac"])}%'},
                state._probe_progress['message'] or 'Working…',
                True,
            )
        state._probe_progress['running'] = True
        state._probe_progress['frac'] = 0.0
        state._probe_progress['message'] = 'Starting…'
        state._probe_progress['error'] = None
    kwargs = dict(
        quantity=quantity,
        tracers=tracers,
        include_ratios='on' in (include_ratios or []),
        slider_values=list(slider_values),
        idef=idef,
        plateau_factor=plateau_factor,
        min_abundance=min_abund,
        min_points=min_points,
        min_span=min_span,
        var_cap=var_cap,
        good_score=good_score,
        regime_edges_text=regime_edges,
    )
    interp_target_shape = None
    if 'on' in (interp_enable or []):
        try:
            n = int(interp_n)
        except (TypeError, ValueError):
            n = 60
        interp_target_shape = (n, n, n)
    kwargs['interp_target_shape'] = interp_target_shape
    threading.Thread(
        target=_run_probe_ranking_worker, args=(kwargs,), daemon=True,
    ).start()
    return (
        html.Span([
            html.Span('Computing', className='status-chip'),
            html.Span('  Reading the grid and scoring tracers…',
                      className='kosma-muted', style={'marginLeft': '10px'}),
        ]),
        False,
        {'display': 'block'},
        {'width': '0%'},
        'Starting…',
        True,
    )


@app.callback(
    Output('pr-progress-fill', 'style', allow_duplicate=True),
    Output('pr-progress-label', 'children', allow_duplicate=True),
    Output('pr-progress-wrap', 'style', allow_duplicate=True),
    Output('pr-progress-interval', 'disabled', allow_duplicate=True),
    Output('pr-status', 'children', allow_duplicate=True),
    Output('pr-state', 'data'),
    Output('pr-btn-compute', 'disabled', allow_duplicate=True),
    Input('pr-progress-interval', 'n_intervals'),
    State('pr-state', 'data'),
    prevent_initial_call=True,
)
def poll_probe_ranking_progress(_n, state):
    snap = _probe_snapshot()
    pct = int(round(100.0 * float(snap.get('frac') or 0.0)))
    fill = {'width': f'{pct}%'}
    label = snap.get('message') or ''
    if label:
        label = f'{pct}%  ·  {label}'
    else:
        label = f'{pct}%'
    wrap = {'display': 'block'}
    if snap.get('running'):
        return fill, label, wrap, False, dash.no_update, dash.no_update, True

    if snap.get('token') == snap.get('seen_token'):
        raise PreventUpdate

    with state._probe_job_lock:
        state._probe_progress['seen_token'] = snap['token']

    if snap.get('error'):
        err = html.Span(f'\u2717  {snap["error"]}',
                        style={'color': '#d62728', 'fontWeight': '600'})
        return fill, label, wrap, True, err, (state or 0) + 1, False

    ranking = (state._probe_results or {}).get('ranking') or {}
    status = _probe_ranked_status(ranking) if ranking else html.Span(
        'Ranking finished.', className='kosma-muted')
    return {'width': '100%'}, '100%  ·  Done', wrap, True, status, (state or 0) + 1, False


# --- Attenuation impact --------------------------------------------------------

@app.callback(
    Output('ai-tracers', 'options'),
    Output('ai-tracers', 'value'),
    Output('ai-idef-wrap', 'style'),
    Output('ai-density', 'options'),
    Output('ai-density', 'value'),
    Input('grid-loaded', 'data'),
    Input('simline-state', 'data'),
    Input('ai-quantity', 'value'),
    Input('ai-idef', 'value'),
    Input('ai-btn-typical', 'n_clicks'),
    Input('ai-btn-all', 'n_clicks'),
    State('ai-tracers', 'value'),
    State('ai-density', 'value'),
)
def sync_atten_tracers(_loaded, _sim_state, quantity, idef, _n_typ, _n_all, current, dens_now):
    quantity = quantity or 'rel_abund'
    names = _probe_available_tracers(quantity, idef)
    trigger = (dash.callback_context.triggered[0]['prop_id'].split('.')[0]
               if dash.callback_context.triggered else '')
    kept = [v for v in _as_str_list(current) if v in set(names)]
    if trigger == 'ai-btn-all':
        value = names
    elif trigger in ('ai-btn-typical', 'ai-quantity', 'grid-loaded', 'simline-state',
                     'ai-idef', ''):
        value = _probe_typical_tracers(names, quantity)
    else:
        value = kept or _probe_typical_tracers(names, quantity)
    idef_style = {'display': 'block' if quantity == 'intensity' else 'none'}
    dens = []
    if state._grid:
        for tok in _probe_axis_tokens('density'):
            v = _physical_param_value('density', tok)
            if v is not None and np.isfinite(v) and v > 0:
                dens.append(float(v))
    dens = sorted(set(dens))
    opts = [{'label': f'{pr.format_phys(v)} cm⁻³', 'value': v} for v in dens]
    dval = dens_now if dens_now in dens else (dens[len(dens) // 2] if dens else None)
    return [{'label': n, 'value': n} for n in names], value, idef_style, opts, dval


@app.callback(
    Output('ai-density-wrap', 'style'),
    Output('ai-env-wrap', 'style'),
    Output('ai-interp-n', 'value'),
    Input('ai-mode', 'value'),
)
def toggle_atten_mode(mode):
    # KoSens target_shape defaults: (24, 24, 24) in 3-D, (60, 60) for one slice.
    if mode == '3d':
        return {'display': 'none'}, {'display': 'block'}, 24
    return {'display': 'block'}, {'display': 'none'}, 60


@app.callback(
    Output('ai-status', 'children', allow_duplicate=True),
    Output('ai-progress-interval', 'disabled', allow_duplicate=True),
    Output('ai-progress-wrap', 'style', allow_duplicate=True),
    Output('ai-progress-fill', 'style', allow_duplicate=True),
    Output('ai-progress-label', 'children', allow_duplicate=True),
    Output('ai-btn-compute', 'disabled', allow_duplicate=True),
    Input('ai-btn-compute', 'n_clicks'),
    State('ai-quantity', 'value'),
    State('ai-tracers', 'value'),
    State('ai-include-ratios', 'value'),
    State('ai-idef', 'value'),
    State('ai-mode', 'value'),
    State('ai-density', 'value'),
    State('ai-interp-enable', 'value'),
    State('ai-interp-n', 'value'),
    State('ai-scan-dir', 'value'),
    State('ai-rtol', 'value'),
    State('ai-obs-limit', 'value'),
    *[State(f'slider-{d}', 'value') for d in range(N_PARAMS)],
    prevent_initial_call=True,
)
def handle_atten_impact(n_clicks, quantity, tracers, include_ratios, idef, mode, density,
                        interp_enable, interp_n, scan_dir, rtol, obs_limit, *slider_values):
    if not n_clicks:
        raise PreventUpdate
    with state._probe_job_lock:
        if state._atten_progress['running']:
            return (html.Span('Already running…', className='kosma-muted'), False,
                    {'display': 'block'},
                    {'width': f'{int(100 * state._atten_progress["frac"])}%'},
                    state._atten_progress['message'] or 'Working…', True)
        state._atten_progress.update(running=True, frac=0.0, message='Starting…', error=None)
    kwargs = dict(
        quantity=quantity, tracers=tracers, include_ratios='on' in (include_ratios or []),
        slider_values=list(slider_values), idef=idef, mode=mode or 'single', density=density,
        interp_n=_ai_val(interp_n, 60, int) if 'on' in (interp_enable or []) else None,
        scan_direction=_parse_shift_scan_direction(scan_dir),
        match_rtol=_parse_shift_rtol(rtol), obs_limit=_parse_optional_float(obs_limit),
    )
    threading.Thread(target=_run_atten_impact_worker, args=(kwargs,), daemon=True).start()
    return (html.Span([html.Span('Computing', className='status-chip'),
                       html.Span('  Reading both grids and running the shift search…',
                                 className='kosma-muted', style={'marginLeft': '10px'})]),
            False, {'display': 'block'}, {'width': '0%'}, 'Starting…', True)


@app.callback(
    Output('ai-progress-fill', 'style', allow_duplicate=True),
    Output('ai-progress-label', 'children', allow_duplicate=True),
    Output('ai-progress-wrap', 'style', allow_duplicate=True),
    Output('ai-progress-interval', 'disabled', allow_duplicate=True),
    Output('ai-status', 'children', allow_duplicate=True),
    Output('ai-state', 'data'),
    Output('ai-btn-compute', 'disabled', allow_duplicate=True),
    Input('ai-progress-interval', 'n_intervals'),
    State('ai-state', 'data'),
    prevent_initial_call=True,
)
def poll_atten_impact_progress(_n, state):
    snap = _probe_snapshot(state._atten_progress)
    pct = int(round(100.0 * float(snap.get('frac') or 0.0)))
    label = f'{pct}%  ·  {snap["message"]}' if snap.get('message') else f'{pct}%'
    wrap = {'display': 'block'}
    if snap.get('running'):
        return {'width': f'{pct}%'}, label, wrap, False, dash.no_update, dash.no_update, True
    if snap.get('token') == snap.get('seen_token'):
        raise PreventUpdate
    with state._probe_job_lock:
        state._atten_progress['seen_token'] = snap['token']
    if snap.get('error'):
        err = html.Span(f'✗  {snap["error"]}', style={'color': '#d62728', 'fontWeight': '600'})
        return {'width': f'{pct}%'}, label, wrap, True, err, (state or 0) + 1, False
    pixels = state._atten_results.get('pixels')
    n_sp = pixels['species'].nunique() if pixels is not None else 0
    status = html.Span(f'Done — {n_sp} tracers, {len(pixels) if pixels is not None else 0} '
                       'cells. Thresholds below now apply instantly.', className='kosma-muted')
    return {'width': '100%'}, '100%  ·  Done', wrap, True, status, (state or 0) + 1, False


def _ai_val(value, default, cast=float):
    try:
        v = cast(value)
    except (TypeError, ValueError):
        return default
    return v if np.isfinite(v) else default


def _ai_shift_edges(text):
    try:
        vals = sorted(float(p) for p in str(text or '').replace(';', ',').split(',') if p.strip())
    except ValueError:
        vals = []
    return [v for v in vals if v > 0] or [0.1, 0.3, 0.5, 1.0]


def _ai_table(df, columns, *, drop=(), max_rows=40, empty='Nothing to show.'):
    rows = df.to_dict('records') if df is not None and len(df) else []
    cols = [c for c in columns if c[0] not in drop and (not rows or c[0] in rows[0])]
    return _probe_table(rows, cols, max_rows=max_rows, empty=empty)


_AI_SUMMARY_COLS = [
    ('species', 'Species', ''), ('n_cells', 'Cells', 'int'), ('n_valid', 'With a model', 'int'),
    ('median_abs_shift_dex', 'median |Δ|', 'score'), ('mean_abs_shift_dex', 'mean |Δ|', 'score'),
    ('std_abs_shift_dex', 'std |Δ|', 'score'),
    ('max_abs_shift_dex', 'max |Δ|', 'score'), ('frac_observable', 'Observable', 'pct'),
]
_AI_WINNER_COLS = [
    ('n', 'n_H', 'phys'), ('n_bin', 'n_H bin', ''), ('x_bin', 'ζ bin', ''), ('y_bin', 'χ bin', ''),
    ('species', 'Winner', ''), ('median_abs_shift_dex', 'median |Δ|', 'score'),
    ('n_models', 'Cells', 'int'),
]
_AI_TOP_COLS = [
    ('species', 'Species', ''), ('n', 'n_H', 'phys'), ('x', 'ζ', 'phys'), ('y', 'χ', 'phys'),
    ('shift_dex', 'Δ [dex]', 'score'), ('slope_dex', 'S', 'score'),
    ('value_ref', 'Reference', 'phys'), ('value_atten', 'Attenuated', 'phys'),
]
_AI_RESPONSE_COLS = [
    ('species', 'Species', ''), ('error_dex', 'ζ error', 'err'), ('error_p10', 'p10', 'score'),
    ('error_p90', 'p90', 'score'), ('frac_observable', 'Observable', 'pct'),
    ('response_dex', 'R', 'score'), ('abs_response_dex', '|R|', 'score'),
    ('fuv_swing_dex', 'Swing', 'score'),
    ('g0_swing_dex', 'χ swing', 'score'), ('n_swing_dex', 'n_H swing', 'score'),
    ('fuv_trend', 'Trend', 'score'), ('cr_dominated', 'CR-dom.', 'bool'),
    ('den_contrib', 'den_contrib', 'score'),
    ('ranked', 'Left panel', 'bool'), ('probe_ranked', 'Right panel', 'bool'),
]
_AI_VERDICT_COLS = [
    ('species', 'Species', ''), ('verdict', 'Verdict', 'verdict'), ('answer', 'Answer', ''),
    ('cr_led', 'c', 'bool'), ('matters', 'm', 'bool'),
    ('frac_observable', 'Observable', 'pct'),
    ('error_dex', 'ζ error', 'err'), ('error_p90', 'p90', 'score'),
    ('response_dex', 'R', 'score'), ('abs_response_dex', '|R|', 'score'),
    ('fuv_swing_dex', 'Swing', 'score'),
    ('g0_swing_dex', 'χ swing', 'score'), ('n_swing_dex', 'n_H swing', 'score'),
    ('fuv_trend', 'Trend', 'score'),
    ('f_att', 'f_att', 'score'), ('n_cells', 'Cells', 'int'),
]
_AI_ZETA_COLS = [
    ('label', 'Species', ''), ('best_regime', 'Best regime', ''), ('zeta_range', 'ζ range', ''),
    ('zeta_observable', 'ζ observable', ''), ('chi_observable', 'χ observable', ''),
    ('verdict', 'Verdict', 'verdict'), ('abs_response_dex', '|R|', 'score'),
    ('fuv_swing_dex', 'Swing', 'score'), ('error_dex', 'ζ error', 'err'),
    ('frac_observable', 'Observable', 'pct'), ('whole_grid_verdict', 'Whole grid', 'verdict'),
    ('cr_led_regimes', 'CR-led in', ''),
]
_AI_IMPACT_COLS = [
    ('rank', 'Rank', 'int'), ('species', 'Species', ''),
    ('median_box_error_dex', 'median |Δ| over boxes', 'score'),
    ('median_box_abs_response_dex', 'median |R| over boxes', 'score'),
    ('mean_box_error_dex', 'mean |Δ| over boxes', 'score'),
    ('mean_box_abs_response_dex', 'mean |R| over boxes', 'score'),
    ('n_boxes', 'Boxes', 'int'), ('shown', 'Drawn', 'bool'),
]
_AI_BEST_REGIME_COLS = [
    ('species', 'Species', ''), ('cube_verdict', 'Whole cube', 'verdict'),
    ('n_crir_probe', 'Robust-probe boxes', 'int'), ('n_cr_led', 'CR-led boxes', 'int'),
    ('crir_probe_regimes', 'Robust probe in', ''), ('cr_led_regimes', 'CR-led in', ''),
]
_AI_SCOPE_COLS = [
    ('species', 'Species', ''), ('scope', 'Scope', ''), ('conditional_on', 'Depends on', ''),
    ('n_boxes_responding', 'Responding', 'int'), ('n_boxes', 'Boxes', 'int'),
    ('boxes_probe', 'Probe in', 'int'), ('median_abs_response_dex', 'median |R|', 'score'),
    ('within_ratio', 'χ swing / |R|', 'score'), ('within_n_ratio', 'n_H swing / |R|', 'score'),
    ('between_ratio', 'between / |R|', 'score'), ('between_n_dex', 'Δ over n_H', 'score'),
    ('between_chi_dex', 'Δ over χ', 'score'), ('between_zeta_dex', 'Δ over ζ', 'score'),
    ('r_fatt_corr', 'corr(R, f_att)', 'score'), ('r_per_fatt_dex', 'R / f_att', 'score'),
]
_AI_ENV_TALLY_COLS = [
    ('species', 'Species', ''), ('best_box_answer', 'Answer', ''),
    ('boxes_probe', 'Probe in', 'score'), ('boxes_cr_led', 'CR-led in', 'score'),
    ('boxes_fuv', 'FUV in', 'score'), ('boxes_graded', 'Graded boxes', 'score'),
    ('best_box', 'Best environment', ''), ('verdict', 'Verdict there', 'verdict'),
    ('abs_response_dex', '|R|', 'score'), ('g0_swing_dex', 'χ swing', 'score'),
    ('n_swing_dex', 'n_H swing', 'score'), ('error_dex', 'ζ error', 'err'),
]
_AI_OBSERVER_COLS = [
    ('species', 'Species', ''), ('environment', 'Box', ''),
    ('Delta_med', 'Δ', 'err'), ('Delta_lin_med', 'Δ_lin', 'err'),
    ('lin_ratio_med', 'lin_ratio', 'err'), ('S_zeta_med', 'S_ζ', 'err'),
    ('S_chi_med', 'S_χ', 'err'), ('r_med', 'r', 'err'), ('D_med', 'D', 'err'),
    ('frac_zero', 'unmatched', 'pct'), ('f_att', 'f_att', 'err'),
    ('log_N_H', 'log N_H', 'err'), ('reliable', 'Reliable', 'bool'),
]
_AI_RENDER_OUTPUTS = [
    ('ai-notes', 'children'), ('ai-step1-figs', 'children'),
    ('ai-fig-winner', 'figure'), ('ai-tbl-summary', 'children'), ('ai-tbl-winners', 'children'),
    ('ai-tbl-top', 'children'), ('ai-step2-figs', 'children'),
    ('ai-tbl-response', 'children'), ('ai-tally', 'children'), ('ai-tbl-tracers', 'children'),
    ('ai-tbl-problematic', 'children'), ('ai-tbl-verdicts', 'children'),
    ('ai-tbl-followup', 'children'),
    ('ai-fig-zeta', 'figure'), ('ai-tbl-zeta', 'children'),
    ('ai-render', 'data'),
]
# Filled only while the "3-D environments" sub-tab is open (the slow part).
_AI_RENDER_3D_OUTPUTS = [
    ('ai-3d-wrap', 'style'), ('ai-3d-hint', 'style'),
    ('ai-fig-env-matrix', 'figure'), ('ai-tbl-best-regimes', 'children'),
    ('ai-tbl-env-tally', 'children'),
    ('ai-fig-impact-d', 'figure'),
    ('ai-fig-impact', 'figure'), ('ai-tbl-impact', 'children'),
    ('ai-fig-scope', 'figure'), ('ai-tbl-scope', 'children'),
    ('ai-tbl-observer', 'children'),
    ('ai-box-species', 'options'), ('ai-box-species', 'value'),
    ('ai-render-3d', 'data'),
]


@app.callback(
    *[Output(cid, prop) for cid, prop in _AI_RENDER_OUTPUTS],
    Input('ai-state', 'data'),
    Input('ai-shift-edges', 'value'),
    Input('ai-response-floor', 'value'),
    Input('ai-min-error', 'value'),
    Input('ai-max-species', 'value'),
    Input('ai-nx-bins', 'value'),
    Input('ai-ny-bins', 'value'),
    Input('ai-top-models', 'value'),
    Input('ai-probe-scale', 'value'),
    Input('ai-probe-min', 'value'),
    Input('ai-probe-max', 'value'),
    Input('ai-profile-scale', 'value'),
    Input('ai-zeta-bins', 'value'),
    Input('ai-filters', 'value'),
    Input('ai-env-n', 'value'),
    Input('ai-env-chi', 'value'),
    Input('ai-env-zeta', 'value'),
    Input('plot-theme', 'value'),
    State('ai-render', 'data'),
)
def render_atten_impact(_state, shift_edges, response_floor, min_error,
                        max_species, nx_bins, ny_bins, top_models,
                        probe_scale, probe_min, probe_max, profile_scale, zeta_bins, filters,
                        env_n, env_chi, env_zeta, plot_theme, render_n):
    theme = _parse_plot_theme(plot_theme)
    t = _theme_colors(theme)
    blank = placeholder_fig('Compute to fill this figure', theme=theme)
    blank_tbl = _probe_table([], [], empty='Compute to fill this table.')
    out = {
        'ai-notes': [], 'ai-tally': [], 'ai-render': (render_n or 0) + 1,
    }
    for cid, prop in _AI_RENDER_OUTPUTS:
        out.setdefault(cid, blank if prop == 'figure' else blank_tbl)

    def _result():
        return tuple(out[cid] for cid, _prop in _AI_RENDER_OUTPUTS)

    pixels = (state._atten_results or {}).get('pixels')
    if pixels is None:
        return _result()

    flags = filters or []
    three_d = state._atten_results.get('mode') == '3d'
    summary_kw = dict(
        shift_abs_edges=_ai_shift_edges(shift_edges),
        exclude_ice='ice' in flags, exclude_isotopologues='iso' in flags,
        n_x_bins=_ai_val(nx_bins, 4, int), n_y_bins=_ai_val(ny_bins, 4, int),
        n_top_models=_ai_val(top_models, 8, int),
        n_top_summary_species=None,  # step 1 draws them all, split over figures
    )
    response_kw = dict(max_species=None)  # step 2 draws them all, split over figures
    reconcile_kw = dict(response_floor_dex=_ai_val(response_floor, 0.1),
                        min_error_dex=_ai_val(min_error, 0.3))
    try:
        if three_d:  # one bin setting for step 1 and the environments
            summary_kw['regime_edges'] = {'n': ac.parse_axis_edges(env_n, pixels['n']),
                                          'y': ac.parse_axis_edges(env_chi, pixels['y']),
                                          'x': ac.parse_axis_edges(env_zeta, pixels['x'])}
        # Per-box grading is left to the 3-D sub-tab (render_atten_3d).
        wf = ac.run_workflow(pixels, summary_kw=summary_kw, response_kw=response_kw,
                             reconcile_kw=reconcile_kw,
                             require_catalog=three_d and 'catalog' in flags)
    except ValueError as exc:
        out['ai-notes'] = html.P(f'✗  {exc}', style={'color': '#d62728'})
        return _result()
    state._atten_results['workflow'] = wf
    state._atten_results['kw'] = (summary_kw, wf['response_kw'], reconcile_kw)

    fmt = format_species_html
    summary, table = wf['summary'], wf['response']['table']
    verdicts = wf['verdicts']
    where =(f'3-D: {pixels["i_n"].nunique()} density slices' if three_d
             else f'n_H = {pr.format_phys(float(pixels["n"].iloc[0]))} cm⁻³')
    notes = [f'{pixels["species"].nunique()} tracers · {len(pixels)} cells · {where} · scan '
             f'{state._atten_results.get("scan_direction")} · '
             f'{"isotopologues excluded" if "iso" in flags else "isotopologues included"}'
             + ('' if state._atten_results.get('interp') else ' · native models (no resampling)')]
    if state._atten_results.get('missing_overlay'):
        notes.append('No attenuated models for: '
                     + ', '.join(map(str, state._atten_results['missing_overlay'][:12])) + '.')
    if three_d and 'f_att' not in pixels.columns:
        notes.append('No CR-attenuated mass fraction f_att: load the attenuated grid as HDF5 '
                     'overlay to mark environments where attenuation never switched on.')
    notes += wf['notes'] + summary['notes'] + wf['response']['notes']
    out['ai-notes'] = html.Ul([html.Li(n) for n in notes], className='kosma-muted',
                              style={'fontSize': '12px', 'margin': '0 0 10px 18px'})

    per_figure = _ai_val(max_species, 10, int)

    def _tag(i, pages):
        return f'  ·  {i + 1}/{len(pages)}' if len(pages) > 1 else ''

    species_all = summary['species_summary']
    step1_pages = ac.species_pages(species_all, None, per_figure)
    scale_species = list(species_all.get('species', []))
    step1 = []
    for i, page in enumerate(step1_pages):
        kw = dict(species=list(page.get('species', [])), theme=t, fmt=fmt,
                  scale_species=scale_species, page=_tag(i, step1_pages))
        step1 += [dcc.Graph(figure=ac.fig_shift_bars(summary, **kw), config=_GRAPH_CFG),
                  dcc.Graph(figure=ac.fig_regime_heatmaps(summary, **kw), config=_GRAPH_CFG)]
    out['ai-step1-figs'] = step1
    out['ai-fig-winner'] = ac.fig_winner_map(summary, theme=t, fmt=fmt)
    out['ai-tbl-summary'] = _ai_table(summary['species_summary'], _AI_SUMMARY_COLS, max_rows=60)
    drop_n = () if three_d else ('n',)
    out['ai-tbl-winners'] = _ai_table(summary['regime_winners'], _AI_WINNER_COLS, drop=drop_n,
                                      max_rows=60)
    out['ai-tbl-top'] = _ai_table(summary['top_models'], _AI_TOP_COLS, drop=drop_n,
                                  max_rows=80)
    err_pages = ac.species_pages(table, 'ranked', per_figure)
    probe_pages = ac.species_pages(table, 'probe_ranked', per_figure, by='abs_response_dex')
    err_all, probe_all = pd.concat(err_pages), pd.concat(probe_pages)

    step2 = []
    for i in range(max(len(err_pages), len(probe_pages))):
        # Square figures (height fixed in atten_compare, width capped here) side by side.
        # Probe panel is wider: its legend sits to the right of the square plot.
        row = []
        if i < len(err_pages):
            row.append((ac.fig_error_bars(err_pages[i], theme=t, fmt=fmt, scale_table=err_all,
                                          page=_tag(i, err_pages)), 560, 680))
        if i < len(probe_pages):
            row.append((ac.fig_probe_plane(
                probe_pages[i], response_floor_dex=reconcile_kw['response_floor_dex'],
                axis_scale=probe_scale or 'log', axis_min=_ai_val(probe_min, None),
                axis_max=_ai_val(probe_max, None), theme=t, fmt=fmt,
                swing_label='χ swing of R (at fixed n_H)' if three_d else 'χ swing of R',
                scale_table=probe_all, page=_tag(i, probe_pages)), 760, 920))
        step2.append(html.Div(
            [html.Div(dcc.Graph(figure=f, config=_GRAPH_CFG),
                      style={'flex': f'1 1 {w}px', 'maxWidth': f'{mw}px'}) for f, w, mw in row],
            style={**_AI_ROW, 'gap': '16px'}))
        if i < len(probe_pages):
            step2.append(dcc.Graph(config=_GRAPH_CFG, figure=ac.fig_profiles(
                probe_pages[i], wf['response']['profiles'], x_scale=profile_scale or 'log',
                theme=t, fmt=fmt, page=_tag(i, probe_pages))))
    out['ai-step2-figs'] = step2
    out['ai-tbl-response'] = _ai_table(
        table, _AI_RESPONSE_COLS, max_rows=60,
        drop=() if three_d else ('g0_swing_dex', 'n_swing_dex'))

    counts = verdicts['table']['verdict'].value_counts()
    out['ai-tally'] = [
        html.Span(f'{v}: {int(counts[v])}', style={
            'background': ac.VERDICT_COLORS[v], 'color': '#0f172a', 'padding': '3px 10px',
            'borderRadius': '12px', 'fontSize': '12px', 'fontWeight': '600'})
        for v in ac.VERDICT_ORDER if v in counts]
    drop_3d = () if three_d else ('g0_swing_dex', 'n_swing_dex')
    out['ai-tbl-tracers'] = _ai_table(verdicts['tracers'], _AI_VERDICT_COLS, drop=drop_3d,
                                      empty='No CR-led species with these thresholds.')
    out['ai-tbl-problematic'] = _ai_table(verdicts['problematic'], _AI_VERDICT_COLS,
                                          drop=drop_3d, empty='No species with a ζ error.')
    out['ai-tbl-verdicts'] = _ai_table(verdicts['table'], _AI_VERDICT_COLS, drop=drop_3d,
                                       max_rows=80)
    probes = set(verdicts['table'].loc[verdicts['table']['verdict'] == 'robust attenuation probe', 'species'])
    winners = summary['regime_winners']
    follow = winners[winners['species'].isin(probes)] if len(winners) else winners
    out['ai-tbl-followup'] = _ai_table(
        follow, _AI_WINNER_COLS, drop=drop_n,
        empty='No robust attenuation probe wins a step-1 regime — the winner map ranks |Δ| alone, so the '
              'regime leaders may be G0-modulated species.')

    try:
        zr = ac.zeta_regime_verdicts(wf['pixels'], _ai_val(zeta_bins, 3, int), summary_kw,
                                     wf['response_kw'],
                                     reconcile_kw, whole=verdicts['table'])
    except ValueError as exc:
        zr = None
        out['ai-tbl-zeta'] = _probe_table([], [], empty=str(exc))
    if zr is not None and len(zr['regimes']):
        best = zr['best']
        out['ai-fig-zeta'] = ac.fig_verdict_matrix(
            zr['regimes'], col_key='regime', col_order=zr['levels'],
            col_labels=[f'{lv}<br>{zr["edges"][k]:.0e}–{zr["edges"][k + 1]:.0e}'
                        for k, lv in enumerate(zr['levels'])],
            species=(best['species'].tolist()[:40] if len(best)
                     else verdicts['table']['species'].tolist()[:40]),
            theme=t, fmt=fmt, title='Verdict per ζ regime', annot_col='abs_response_dex')
        out['ai-tbl-zeta'] = _ai_table(best, _AI_ZETA_COLS, max_rows=60,
                                       empty='No species is CR-led in any ζ regime.')

    return _result()


@app.callback(
    Output('int-co-alpha-fig', 'figure'),
    Output('int-co-alpha-table', 'children'),
    Input('int-co-alpha-btn', 'n_clicks'),
    State('int-idef', 'value'),
    State('plot-theme', 'value'),
    prevent_initial_call=True,
)
def render_co_alpha(_n, idef, theme):
    idef = idef if idef in ('jtemp', 'jerg') else 'jtemp'
    lines = {j: [] for j in ac.CO_FREQ_GHZ}
    models = []
    for (key, species, i), path in ((state._simline or {}).get('files') or {}).items():
        if species != 'CO' or i != idef:
            continue
        rows = read_smli_file(path)
        for j, f in ac.CO_FREQ_GHZ.items():
            hit = [r['intensity'] for r in rows if abs(r['frequency'] - f) < 0.5]
            lines[j].append(hit[0] if hit else np.nan)
        models.append({p['key']: _physical_param_value(p['key'], key[k], filepath=path)
                       for k, p in enumerate(PARAM_DEFS) if k < len(key)})
    if not models:
        return ac.empty_fig('Load a grid with CO line intensities first.', theme), html.P('—', className='kosma-muted')
    alpha = ac.co_alpha(lines, idef)
    counts = ac.co_alpha_classes(alpha)
    if not sum(counts.values()):
        return (ac.empty_fig('No model has all six CO lines (5-4, 6-5, 7-6, 11-10, 12-11, 13-12).',
                             theme), html.P('—', className='kosma-muted'))
    df = pd.DataFrame(models).assign(alpha=alpha, cls=ac.co_alpha_class(alpha))
    df = df[df['cls'] != ''].sort_values('alpha')  # class is monotonic in alpha
    cols = [('cls', 'Class', ''), ('alpha', 'α', 'score')] + [
        (p['key'], f"{p['name']} [{p['unit']}]" if p['unit'] else p['name'], 'phys')
        for p in PARAM_DEFS if p['key'] in df.columns]
    return ac.fig_co_alpha_classes(counts, theme=theme), _probe_table(
        df.to_dict('records'), cols, max_rows=5000)


@app.callback(
    *[Output(cid, prop) for cid, prop in _AI_RENDER_3D_OUTPUTS],
    Input('ai-render', 'data'),
    Input('ai-subtabs', 'value'),
    Input('ai-min-f-att', 'value'),
    Input('ai-impact-metric', 'value'),
    Input('ai-impact-top', 'value'),
    Input('ai-impact-exclude', 'value'),
    Input('ai-impact-pair', 'value'),
    Input('ai-d-grid', 'value'),
    Input('plot-theme', 'value'),
    # Bins are State: changing them re-renders step 1, whose ai-render fires this callback.
    State('ai-env-n', 'value'),
    State('ai-env-chi', 'value'),
    State('ai-env-zeta', 'value'),
    State('ai-box-species', 'value'),
    State('ai-render-3d', 'data'),
)
def render_atten_3d(render_n, subtab, min_f_att, impact_metric, impact_top, impact_exclude,
                    impact_pair, d_grid, plot_theme, env_n, env_chi, env_zeta, box_current,
                    render3d_n):
    """The 3-D sub-tab: per-box grading, only while that sub-tab is open."""
    if subtab != 'ai-3d':
        raise PreventUpdate
    theme = _parse_plot_theme(plot_theme)
    t = _theme_colors(theme)
    blank = placeholder_fig('Compute in 3-D mode to fill this figure', theme=theme)
    blank_tbl = _probe_table([], [], empty='Compute in 3-D mode to fill this table.')
    out = {'ai-3d-wrap': {'display': 'none'}, 'ai-3d-hint': {'display': 'block'},
           'ai-box-species.options': [], 'ai-box-species.value': [],
           'ai-render-3d': (render3d_n or 0) + 1}

    def _key(cid, prop):
        return f'{cid}.{prop}' if cid == 'ai-box-species' else cid
    for cid, prop in _AI_RENDER_3D_OUTPUTS:
        out.setdefault(_key(cid, prop), blank if prop == 'figure' else blank_tbl)

    def _result():
        return tuple(out[_key(cid, prop)] for cid, prop in _AI_RENDER_3D_OUTPUTS)

    wf = (state._atten_results or {}).get('workflow')
    if not wf or state._atten_results.get('mode') != '3d' or 'kw' not in state._atten_results:
        return _result()
    pixels, verdicts = wf['pixels'], wf['verdicts']
    summary_kw, response_kw, reconcile_kw = state._atten_results['kw']
    fmt = format_species_html
    f_att_min = _ai_val(min_f_att, 0.0)
    # Grading is the slow part: redo it only when the cells, thresholds or bins changed.
    key = (render_n, str(env_n), str(env_chi), str(env_zeta))
    if (state._atten_results.get('cache_3d') or (None,))[0] != key:
        try:
            edges = {'n': ac.parse_axis_edges(env_n, pixels['n']),
                     'y': ac.parse_axis_edges(env_chi, pixels['y']),
                     'x': ac.parse_axis_edges(env_zeta, pixels['x'])}
        except ValueError as exc:
            out['ai-3d-hint'] = {'display': 'block', 'color': '#d62728'}
            out['ai-tbl-best-regimes'] = _probe_table([], [], empty=f'Bad bin edges: {exc}')
            return _result()
        wf['environments'] = ac.environment_verdicts(pixels, edges, summary_kw, response_kw,
                                                     reconcile_kw)
        wf['env_edges'] = edges
        wf.pop('observer', None)
        state._atten_results['cache_3d'] = (key,)
    out['ai-3d-wrap'], out['ai-3d-hint'] = {'display': 'block'}, {'display': 'none'}

    env = wf.get('environments') or {}
    if env.get('table') is not None and len(env['table']):
        env_labels = [e['label'] for e in env['environments'] if e['label'] in env['views']]
        best_boxes = ac.best_regimes(env['table'], verdicts['table'])
        n_levels = max(len({e['levels'].get('n_level') for e in env['environments']}), 1)
        out['ai-fig-env-matrix'] = ac.fig_verdict_matrix(
            env['table'], col_key='environment', col_order=env_labels,
            col_labels=ac.env_col_labels(env['environments'], env_labels),
            # KoSens: species CR-led somewhere, most CRIR-probe boxes first.
            species=(best_boxes['species'].tolist()
                     or verdicts['table']['species'].tolist())[:40], theme=t, fmt=fmt,
            title='Verdict per environment (n_H · χ · ζ)', env_info=env['environments'],
            group=len(env_labels) // n_levels if n_levels > 1 else None)
        out['ai-tbl-best-regimes'] = _ai_table(
            best_boxes, _AI_BEST_REGIME_COLS, max_rows=60,
            empty='No species is CR-led in any box.')
        out['ai-tbl-env-tally'] = _ai_table(
            ac.regime_tally(env['table']), _AI_ENV_TALLY_COLS, max_rows=60,
            empty='No environment could be graded with these thresholds.')
        impact_kw = dict(
            metric=impact_metric or 'error_dex', min_f_att=f_att_min,
            top_n=_ai_val(impact_top, 15, int),
            exclude_species=[p.strip() for p in str(impact_exclude or '').split(',')
                             if p.strip()])
        d_grid = d_grid or 'native'
        obs_by_grid = wf.setdefault('observer', {})
        if d_grid not in obs_by_grid and state._atten_results.get('ref_cubes'):
            # Without a separate native grid (resampling off) both choices are this one.
            src = (d_grid == 'native' and state._atten_results.get('native')) or {
                'pixels': pixels, 'ref_cubes': state._atten_results['ref_cubes']}
            graded = src['pixels'][src['pixels']['species'].isin(set(pixels['species']))]
            obs_by_grid[d_grid] = ac.observer_error_table(graded, src['ref_cubes'],
                                                          wf['env_edges'])
        obs_tab = obs_by_grid.get(d_grid)
        if obs_tab is not None and len(obs_tab):
            # KoSens notebook: D matrix first; its rows fix the |Δ| matrix's rows.
            d_kw = {**impact_kw, 'metric': 'D_med'}
            out['ai-fig-impact-d'] = ac.fig_impact_matrix(obs_tab, env['environments'],
                                                          theme=t, fmt=fmt, **d_kw)
            if impact_pair and 'on' in impact_pair:
                d_rank = ac.impact_ranking(obs_tab, env['environments'], **d_kw)[1]
                impact_kw['species_order'] = d_rank.loc[d_rank['shown'], 'species'].tolist()
        out['ai-fig-impact'] = ac.fig_impact_matrix(env['table'], env['environments'],
                                                    theme=t, fmt=fmt, **impact_kw)
        out['ai-tbl-impact'] = _ai_table(
            ac.impact_ranking(env['table'], env['environments'], **impact_kw)[1],
            _AI_IMPACT_COLS, max_rows=60)
        floor = reconcile_kw['response_floor_dex']
        scope = ac.probe_scope(env['table'], min_f_att=f_att_min, response_floor_dex=floor)
        out['ai-fig-scope'] = ac.fig_probe_scope(scope, response_floor_dex=floor, theme=t,
                                                 fmt=fmt)
        out['ai-tbl-scope'] = _ai_table(scope, _AI_SCOPE_COLS, max_rows=80,
                                        empty='No graded box.')
        out['ai-tbl-observer'] = _ai_table(
            obs_tab if obs_tab is not None else pd.DataFrame(), _AI_OBSERVER_COLS,
            max_rows=120, empty='No cells to tabulate.')
        box_species = scope['species'].tolist() if len(scope) else []
        out['ai-box-species.options'] = [{'label': sp, 'value': sp} for sp in box_species]
        kept = [sp for sp in _as_str_list(box_current) if sp in box_species]
        cond = scope.loc[scope['scope'] == 'conditional probe', 'species'].tolist() \
            if len(scope) else []
        out['ai-box-species.value'] = kept or (cond or box_species)[:3]
        state._atten_results['box_kw'] = dict(min_f_att=f_att_min, response_floor_dex=floor)
    return _result()


@app.callback(
    Output('ai-env-pick', 'data'),
    Output('ai-env-legend', 'figure'),
    Output('ai-env-name', 'children'),
    Input('ai-env-legend', 'clickData'),
    Input('ai-render-3d', 'data'),
    Input('plot-theme', 'value'),
    State('ai-env-pick', 'data'),
)
def pick_atten_environment(click, _render, plot_theme, current):
    t = _theme_colors(_parse_plot_theme(plot_theme))
    env = ((state._atten_results or {}).get('workflow') or {}).get('environments') or {}
    info, views = env.get('environments') or [], env.get('views') or {}
    labels = [e['label'] for e in info if e['label'] in views]
    if not labels:
        return None, ac.empty_fig('Compute in 3-D mode to fill this legend.', t), ''
    trigger = (dash.callback_context.triggered[0]['prop_id']
               if dash.callback_context.triggered else '')
    hit = click['points'][0].get('x') if click and trigger.startswith('ai-env-legend') else None
    selected = next((e for e in (hit, current) if e in labels), labels[0])
    return (selected, ac.fig_env_picker(info, labels, selected, theme=t),
            ac.env_col_labels(info, [selected])[0].replace('<br>', '  ·  '))


@app.callback(
    Output('ai-env-tracers', 'children'),
    Output('ai-env-problematic', 'children'),
    Input('ai-env-pick', 'data'),
    Input('ai-render-3d', 'data'),
)
def render_atten_environment(env, _render):
    wf = (state._atten_results or {}).get('workflow') or {}
    views = ((wf.get('environments') or {}).get('views') or {}).get(env)
    if not views:
        blank = _probe_table([], [], empty='Compute in 3-D mode, then pick an environment.')
        return blank, blank
    return (_ai_table(views['tracers'], _AI_VERDICT_COLS,
                      empty='No CR-led species in this environment.'),
            _ai_table(views['problematic'], _AI_VERDICT_COLS,
                      empty='No species with a ζ error here.'))


@app.callback(
    Output('ai-box-figs', 'children'),
    Input('ai-box-species', 'value'),
    Input('ai-slice-metric', 'value'),
    Input('ai-render-3d', 'data'),
    Input('plot-theme', 'value'),
)
def render_atten_boxes(species, metric, _render, plot_theme):
    t = _theme_colors(_parse_plot_theme(plot_theme))
    wf = (state._atten_results or {}).get('workflow') or {}
    env = (wf.get('environments') or {}).get('table')
    kw = (state._atten_results or {}).get('box_kw') or {}
    species = _as_str_list(species)
    if env is None or not len(env) or not species:
        return html.P('Compute in 3-D mode, then pick species.', className='kosma-muted')
    cube = (wf.get('verdicts') or {}).get('table')
    rows = []
    for sp in species:
        figs = (ac.fig_probe_boxes(env, cube, sp, theme=t, fmt=format_species_html, **kw),
                ac.fig_response_slices(env, sp, metric=metric or 'response_dex',
                                       min_f_att=kw.get('min_f_att', 0.0), theme=t,
                                       fmt=format_species_html))
        rows.append(html.Div(
            [html.Div(dcc.Graph(figure=f, config=_GRAPH_CFG),
                      style={'flex': f'1 1 {w}px', 'maxWidth': f'{mw}px'})
             for f, (w, mw) in zip(figs, ((620, 760), (700, 1100)))],
            style={**_AI_ROW, 'gap': '16px'}))
    return rows


@app.callback(
    Output('pr-n-values', 'options'),
    Output('pr-n-values', 'value'),
    Output('pr-fuv-values', 'options'),
    Output('pr-fuv-values', 'value'),
    Output('pr-regime', 'options'),
    Output('pr-regime', 'value'),
    Output('pr-hm-species', 'options'),
    Output('pr-hm-species', 'value', allow_duplicate=True),
    Output('pr-hm-regime', 'options'),
    Output('pr-hm-regime', 'value'),
    Output('pr-tr-species', 'options'),
    Output('pr-tr-species', 'value'),
    Output('pr-tr-n', 'options'),
    Output('pr-tr-n', 'value'),
    Output('pr-tr-fuv', 'options'),
    Output('pr-tr-fuv', 'value'),
    Output('pr-n-label', 'children'),
    Output('pr-fuv-label', 'children'),
    Output('pr-tr-n-label', 'children'),
    Output('pr-tr-fuv-label', 'children'),
    Input('pr-state', 'data'),
    State('pr-n-values', 'value'),
    State('pr-fuv-values', 'value'),
    State('pr-hm-species', 'value'),
    State('pr-tr-species', 'value'),
    prevent_initial_call=True,
)
def sync_probe_display_options(_state, cur_n, cur_fuv, cur_hm, cur_tr):
    ranking = (state._probe_results or {}).get('ranking') or {}
    n_levels = ranking.get('n_levels') or []
    fuv_levels = ranking.get('fuv_levels') or []
    n_opts = pr.level_options(n_levels)
    fuv_opts = pr.level_options(fuv_levels)
    n_default = pr.default_kosens_env_values(n_levels, pr.KOSENS_DEFAULT_N_ENV)
    fuv_default = pr.default_kosens_env_values(fuv_levels, pr.KOSENS_DEFAULT_FUV_ENV)
    n_valid = {o['value'] for o in n_opts}
    fuv_valid = {o['value'] for o in fuv_opts}
    n_val = [v for v in (cur_n or []) if v in n_valid] or n_default
    fuv_val = [v for v in (cur_fuv or []) if v in fuv_valid] or fuv_default

    reg_opts, reg_val = _probe_regime_options(ranking)
    hm_reg_opts = [{'label': 'All regimes', 'value': 'all'}] + reg_opts

    species = ranking.get('species_list') or []
    sp_opts = [{'label': s, 'value': s} for s in species]
    sp_valid = set(species)
    hm_kept = [s for s in _as_str_list(cur_hm) if s in sp_valid]
    hm_val = hm_kept or _probe_heatmap_default_species(ranking)

    summary = ranking.get('summary') or []
    top = []
    seen = set()
    for row in sorted(summary, key=lambda r: -(r.get('Median_Probe_Score') or -1)):
        if row['Species'] in seen:
            continue
        seen.add(row['Species'])
        top.append(row['Species'])
        if len(top) >= 6:
            break
    tr_kept = [s for s in _as_str_list(cur_tr) if s in sp_valid]
    tr_val = tr_kept or top or species[:6]
    n_mid = n_default[len(n_default) // 2] if n_default else None

    n_lab = _math_label(pr.axis_display_label(
        ranking.get('density_key', 'densities'), log=False, html=False))
    fuv_lab = _math_label(pr.axis_display_label(
        ranking.get('fuv_key', 'fuv_values'), log=False, html=False))
    return (
        n_opts, n_val, fuv_opts, fuv_val,
        reg_opts, reg_val,
        sp_opts, hm_val,
        hm_reg_opts, 'all',
        sp_opts, tr_val,
        n_opts, n_mid,
        fuv_opts, fuv_val,
        n_lab, fuv_lab, n_lab, fuv_lab,
    )


@app.callback(
    Output('pr-hm-species', 'value', allow_duplicate=True),
    Input('pr-hm-btn-all', 'n_clicks'),
    Input('pr-hm-btn-typical', 'n_clicks'),
    prevent_initial_call=True,
)
def pick_heatmap_species(_n_all, _n_typ):
    ranking = (state._probe_results or {}).get('ranking') or {}
    species = ranking.get('species_list') or []
    if not species:
        raise PreventUpdate
    trigger = (dash.callback_context.triggered[0]['prop_id'].split('.')[0]
               if dash.callback_context.triggered else '')
    if trigger == 'pr-hm-btn-all':
        return species
    return _probe_heatmap_default_species(ranking)


@app.callback(
    Output('pr-plot-env', 'children'),
    Output('pr-env-note', 'children'),
    Output('pr-table-env', 'children'),
    Output('pr-table-summary', 'children'),
    Output('pr-table-robust', 'children'),
    Output('pr-table-regime-top', 'children'),
    Output('pr-table-slice', 'children'),
    Output('pr-plot-heatmap', 'children'),
    Output('pr-hm-note', 'children'),
    Output('pr-plot-trends', 'figure'),
    Output('pr-plot-trends', 'style'),
    Input('pr-state', 'data'),
    Input('pr-n-values', 'value'),
    Input('pr-fuv-values', 'value'),
    Input('pr-regime', 'value'),
    Input('pr-top-n', 'value'),
    Input('pr-tracer-filter', 'value'),
    Input('pr-color-mode', 'value'),
    Input('pr-hm-species', 'value'),
    Input('pr-hm-metric', 'value'),
    Input('pr-hm-colorscale', 'value'),
    Input('pr-hm-regime', 'value'),
    Input('pr-hm-log', 'value'),
    Input('pr-tr-species', 'value'),
    Input('pr-tr-n', 'value'),
    Input('pr-tr-fuv', 'value'),
    Input('pr-tr-yscale', 'value'),
    Input('pr-tr-ncol', 'value'),
    Input('pr-tr-plateau', 'value'),
    Input('plot-theme', 'value'),
    Input('grid-colorscale', 'value'),
)
def render_probe_ranking(
        _state, n_values, fuv_values, regime, top_n, tracer_filter, color_mode,
        hm_species, hm_metric, hm_cscale, hm_regime, hm_log,
        tr_species, tr_n, tr_fuv, tr_yscale, tr_ncol, tr_plateau,
        plot_theme, grid_colorscale):
    theme = _parse_plot_theme(plot_theme)
    t = _theme_colors(theme)
    empty_env = placeholder_fig('Compute a ranking', theme=theme)
    empty_hm = placeholder_fig('Compute a ranking, then pick tracers', theme=theme)
    empty_tr = placeholder_fig('Compute a ranking, then pick tracers', theme=theme)
    empty_tbl = _probe_table([], [])
    empty_tr_style = _probe_graph_style(empty_tr, 480)
    empty_env_children = [_probe_env_figure_block(empty_env)]
    empty_hm_children = html.Div(
        [_probe_env_figure_block(empty_hm)], className='probe-heatmap-empty',
    )
    cached = state._probe_results or {}
    ranking = cached.get('ranking')
    grids = cached.get('grids') or {}
    grids_native = cached.get('grids_native') or grids
    if not ranking:
        return (empty_env_children, '', empty_tbl, empty_tbl, empty_tbl,
                empty_tbl, empty_tbl, empty_hm_children, '', empty_tr,
                empty_tr_style)

    species_only, ratios_only = _probe_filter_flags(tracer_filter)
    try:
        top_n = int(top_n or 8)
    except (TypeError, ValueError):
        top_n = 8
    regime_names = _as_str_list(regime)
    n_sel = _probe_float_list(n_values)
    fuv_sel = _probe_float_list(fuv_values)
    env_blocks = []
    for spec in pr._ordered_regimes(ranking, regime_names or None):
        env_fig = pr.fig_environment_ranking(
            ranking,
            regime=spec['name'],
            n_values=n_sel,
            fuv_values=fuv_sel,
            species_only=species_only,
            ratios_only=ratios_only,
            top_n=max(3, top_n),
            color_mode=color_mode or 'quartile',
            theme=t,
        ) or empty_env
        env_blocks.append(_probe_env_figure_block(
            env_fig, pr.explain_regime_plot(ranking, spec['name']),
        ))
    if not env_blocks:
        env_blocks = empty_env_children

    env_rows = pr.ranking_at_environments(
        ranking,
        n_values=n_sel,
        fuv_values=fuv_sel,
        all_environments=True,
        species_only=species_only,
        ratios_only=ratios_only,
    )
    if regime_names:
        env_rows = [r for r in env_rows if r.get('Regime') in regime_names]
    env_table = _probe_table(
        env_rows, _PR_ENV_COLUMNS, max_rows=200,
        empty='No environment ranking rows for this selection.')

    regime_top_rows = pr.top_tracers_per_regime(
        env_rows, top_n=5, species_only=species_only, ratios_only=ratios_only,
    )
    regime_top_table = _probe_table(
        regime_top_rows, _PR_ENV_COLUMNS, max_rows=200,
        empty='No regime leader rows.')

    slice_rows = list(ranking.get('slice_scores') or [])
    if regime_names:
        slice_rows = [r for r in slice_rows if r.get('Regime') in regime_names]
    if species_only:
        slice_rows = [r for r in slice_rows if '/' not in r.get('Species', '')]
    elif ratios_only:
        slice_rows = [r for r in slice_rows if '/' in r.get('Species', '')]
    slice_table = _probe_table(
        slice_rows, _PR_SLICE_COLUMNS, max_rows=200,
        empty='No per-environment slice scores.')

    hm_list = _as_str_list(hm_species)
    hm_regime_arg = None if hm_regime in (None, 'all') else hm_regime
    hm_notes = []
    hm_blocks = empty_hm_children
    if hm_list:
        pairs = pr.score_heatmap_figures(
            ranking, hm_list,
            regime=hm_regime_arg,
            value_col=hm_metric or 'probe_score',
            theme=t,
            colorscale=_parse_grid_colorscale(hm_cscale or grid_colorscale),
            use_log_colorbar='on' in (hm_log or []),
        )
        cards = []
        for sp, fig in pairs:
            msgs = []
            for spec in pr._ordered_regimes(ranking, hm_regime_arg):
                msg = pr.explain_regime_plot(ranking, spec['name'], species=[sp])
                if msg:
                    msgs.append(f'{sp}: {msg}')
            cards.append(_probe_heatmap_card(
                sp, fig, ' '.join(msgs) if msgs else None,
            ))
        if cards:
            hm_blocks = _probe_heatmap_grid(cards)
        else:
            hm_notes.append(
                'No heatmap to draw. Typical / Q1 (green) only includes tracers '
                'that reach the top quartile of median score in a CRIR regime.'
            )
    robust_rows = ranking.get('robustness') or []
    if regime_names:
        robust_show = [r for r in robust_rows if r.get('Regime') in regime_names]
    else:
        robust_show = robust_rows
    if species_only:
        robust_show = [r for r in robust_show if not r.get('Is_Ratio')]
    elif ratios_only:
        robust_show = [r for r in robust_show if r.get('Is_Ratio')]
    robust_table = _probe_table(
        robust_show, _PR_ROBUST_COLUMNS, max_rows=200,
        empty='No robustness rows.')

    try:
        ncol = int(tr_ncol or 3)
    except (TypeError, ValueError):
        ncol = 3
    tr_fig = pr.fig_response_curves(
        grids_native, ranking,
        species_list=_as_str_list(tr_species),
        n_level=float(tr_n) if tr_n not in (None, '') else None,
        fuv_values=_probe_float_list(tr_fuv),
        grid_type=ranking.get('quantity', 'rel_abund'),
        y_scale=tr_yscale or 'log',
        shade_plateaus='on' in (tr_plateau or []),
        ncol=max(1, min(4, ncol)),
        theme=t,
    ) or empty_tr
    summary_rows = ranking.get('summary') or []
    if regime_names:
        summary_show = [r for r in summary_rows if r.get('Regime') in regime_names]
    else:
        summary_show = summary_rows
    if species_only:
        summary_show = [r for r in summary_show if not r.get('Is_Ratio')]
    elif ratios_only:
        summary_show = [r for r in summary_show if r.get('Is_Ratio')]
    summary_table = _probe_table(
        summary_show, _PR_SUMMARY_COLUMNS, max_rows=200,
        empty='No summary rows.')

    return (
        env_blocks, '', env_table, summary_table, robust_table,
        regime_top_table, slice_table,
        hm_blocks, _probe_note_children(hm_notes),
        tr_fig, _probe_graph_style(tr_fig, 480),
    )


# --- Entry point --------------------------------------------------------------

if __name__ == '__main__':
    _start_load_pool(args.load_workers)  # first: fork before any thread or open file
    if args.dir:
        try:
            g = scan_directory(args.dir, recursive=args.recursive)
            print(f'Pre-loaded {g["n_files"]} models from {g["directory"]}')
        except Exception as exc:
            print(f'Could not pre-load --dir: {exc}')
    run = getattr(app, 'run', None) or app.run_server
    url = f'http://{args.host}:{args.port}'

    def _quit():
        """Exit PRISMA completely, closing a Browse dialog left open."""
        for proc in list(_DIALOG_PROCS):
            proc.kill()
        os._exit(0)

    def _app_window():
        """Show PRISMA in its own window; fall back to the browser if that fails.

        The window runs in a child process: a broken Qt/GTK install can segfault,
        which would otherwise take the server down with it.
        """
        here = os.path.dirname(os.path.abspath(__file__))
        rc = subprocess.call(
            [sys.executable, os.path.join(here, 'prisma', 'shell', 'desktop_window.py'), url])
        if rc == 0:  # window closed by the user -> quit PRISMA completely
            _quit()
        print(f'App window unavailable (exit code {rc}); open PRISMA at {url}')
        import webbrowser
        webbrowser.open(url)
        if sys.stdin is None or not sys.stdin.isatty():
            # Started from the menu icon: no terminal to Ctrl+C, so quit once the
            # browser tab has stopped pinging (assets/heartbeat.js, every 20 s).
            # Browsers slow timers in background tabs to ~1/min, hence 3 min.
            _last_ping[0] = time.time()
            while time.time() - _last_ping[0] < 180:
                time.sleep(15)
            _quit()

    # Debug hot-reload restarts the process, so it always serves to the browser.
    if not (args.browser or args.debug):
        threading.Thread(target=_app_window, daemon=True).start()
    run(debug=args.debug, host=args.host, port=args.port)
