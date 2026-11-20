"""Probe-ranking figure blocks and status."""
from dash import dcc, html

from prisma.ui.styles import _GRAPH_CFG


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
