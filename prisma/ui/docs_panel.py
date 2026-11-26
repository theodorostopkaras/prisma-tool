"""In-app documentation sections and AI-assistant panel helpers."""
import os

from dash import dcc, html

from prisma.ui.styles import _GRAPH_CFG, _PANEL_ROW
from prisma.ui.figures.base import placeholder_fig


# Fields in a row start at the top, and every label reserves two lines with its text
# on the bottom line, so input boxes line up whatever the label or hint length.
_AI_ROW = {**_PANEL_ROW, 'alignItems': 'flex-start'}

_DOCS_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'docs')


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


def _details_row(*details):
    """Collapsed panels side by side; an opened one takes the full row (CSS)."""
    return html.Div(list(details), className='kosma-details-row')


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
