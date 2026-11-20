"""Grid-integrated figures: heating/cooling vs ζ, regime boundaries,
reaction shares, model-family profiles, grid trends.
"""
import numpy as np
from plotly.colors import qualitative as pcq, sample_colorscale
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from prisma import plot_style as ps
from prisma.core.axes import _parse_plot_theme, _theme_colors
from prisma.core.labels import format_species_html
from prisma.core.grid_stats import (
    _cell_edge_range, _cool_color, _COOL_NAME_DICT, _DISTINCT_PALETTE, _empty_panel_note,
    _FAMILY_DASHES, _hc_panel_titles, _hc_sym, _heat_color, _HEAT_NAME_DICT, _REGIME_COLORS,
    _regime_diff_grid, _select_panel, _top_n_rate_channels
)
from prisma.core.slice_grids import _axis_label_contour, _hc_x_title, _param_def, _quantity_label
from prisma.ui.figures.base import _apply_title_box, _base_layout, placeholder_fig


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
