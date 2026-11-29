"""Depth-profile figures: abundances, temperature, heating/cooling, reactions."""
import numpy as np
from dash import html
import plotly.graph_objects as go

from prisma.core import chem_network
from prisma.core.carbon_budget import carbon_budget
from prisma.core import ice_composition as ic
from prisma import plot_style as ps
from prisma import state
from prisma.constants import COLORS, DEFAULT_REACT_RANKING
from prisma.core.axes import (
    _DASH_CYCLE, _parse_plot_theme, _parse_x_min, _RATE_YLABEL, _RATE_YLABEL_cooling,
    _RATE_YLABEL_heating, _REACT_YLABEL, _reaction_y_range, _temperature, _theme_colors, _x_array,
    _x_raw, _XLABELS, _xvals, add_h_h2_vline, find_h_h2_transition
)
from prisma.core.grid_access import _grid_has_hdf5, chem_file, current_file
from prisma.core.profiles import get_model
from prisma.core.labels import (
    _same_data_path, chem_overlay_file, format_species_html, get_chem_model
)
from prisma.core.grid_stats import _rate_column, _rate_total, species_abundance
from prisma.core.reactions import (
    _parse_react_ranking, _reaction_legend_label, compute_reaction_contributions,
    get_reaction_data, select_top_reactions, sort_reactions_by_ranking
)
from prisma.core.slice_grids import _load_model_pair
from prisma.ui.figures.base import _apply_layout, _line, placeholder_fig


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


def fig_carbon_budget(model, xvar, xscale, theme='light', x_min=None):
    """Stacked share of the carbon per carrier vs depth (``core.carbon_budget``).

    The overlay model is not drawn: two stacked budgets on one axis are unreadable.
    """
    xv, xl, xt, xr = _xvals(model, xvar, xscale, x_min=x_min)
    labels, frac = carbon_budget(model.get('dens'), state._grid['species_idx'])
    if not labels:
        return placeholder_fig('No carbon-bearing species in this model', theme=theme)
    fig = go.Figure()
    for k, (lab, f) in enumerate(zip(labels, frac)):
        name = lab if lab.startswith('other') else format_species_html(lab)
        fig.add_trace(go.Scatter(
            x=xv, y=f, mode='lines', stackgroup='carbon', name=name,
            line=dict(width=0.5, color=COLORS[k % len(COLORS)]),
            hovertemplate='%{y:.3f}'))
    _apply_layout(fig, 'Carbon budget', xl, xt, xr, 'fraction of carbon', 'linear',
                  theme=theme, uirevision_extra=f'{xvar}|{_parse_x_min(x_min)}|cbudget')
    fig.update_yaxes(range=[0, 1], autorange=False)
    return fig


def fig_ice_composition_profile(model, xvar, xscale, theme='light', x_min=None):
    """Stacked number share of every ice (``J``) species vs depth.

    f_i(z) = n_i(z) / Σ_J n_J(z) (``core.ice_composition.ice_fractions`` per depth point);
    all ice species are drawn, legend ordered by peak share. Overlay not drawn.
    """
    xv, xl, xt, xr = _xvals(model, xvar, xscale, x_min=x_min)
    dens = np.asarray(model.get('dens'), dtype=float)
    idx = state._grid['species_idx']
    ices = [s for s in ic.ice_species(list(idx))
            if dens.ndim == 2 and idx[s] < dens.shape[1]]
    names, frac, _total = ic.ice_fractions({s: dens[:, idx[s]] for s in ices})
    if not names or not np.any(np.isfinite(frac)):
        return placeholder_fig('No ice species in this model', theme=theme)
    peak = np.nanmax(np.where(np.isfinite(frac), frac, -1.0), axis=1)
    fig = go.Figure()
    for k, i in enumerate(np.argsort(-peak, kind='stable')):
        fig.add_trace(go.Scatter(
            x=xv, y=frac[i], mode='lines', stackgroup='ice',
            name=format_species_html(names[i]),
            line=dict(width=0.5, color=COLORS[k % len(COLORS)]),
            hovertemplate='%{y:.3g}'))
    _apply_layout(fig, 'Ice composition', xl, xt, xr, 'fraction of ice (by number)',
                  'linear', theme=theme,
                  uirevision_extra=f'{xvar}|{_parse_x_min(x_min)}|icecomp')
    fig.update_yaxes(range=[0, 1], autorange=False)
    return fig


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
        return (bad,) * 6
    x_cross = find_h_h2_transition(model, xvar)
    figs = [
        fig_tgas(model, overlay, xvar, xscale, yscale, theme=theme, x_min=x_min),
        fig_h_h2(model, overlay, xvar, xscale, yscale, theme=theme, x_min=x_min),
        fig_cplus_c_co(model, overlay, xvar, xscale, yscale, theme=theme, x_min=x_min),
        fig_custom(model, overlay, xvar, xscale, yscale, custom_species, theme=theme,
                   x_min=x_min),
        fig_carbon_budget(model, xvar, xscale, theme=theme, x_min=x_min),
        fig_ice_composition_profile(model, xvar, xscale, theme=theme, x_min=x_min),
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
