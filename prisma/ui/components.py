"""Layout building blocks: control styles, rows, panels, tab pages."""
import numpy as np
import dash
from dash import dash_table, dcc, html

from prisma.core import probe_ranking as pr
from prisma.core import atten_compare as ac
from prisma.core import transition_fronts as tf
from prisma.constants import (
    COMPACT_FIG_WIDTH, DEFAULT_ERROR_DECIMATION, DEFAULT_ERROR_REL_THRESHOLD,
    DEFAULT_GRID_COLORMAP, DEFAULT_INTERP_METHOD, DEFAULT_INTERP_NX, DEFAULT_INTERP_NY,
    GRID_COLORMAP_OPTIONS, INT_OBS_BOUNDARY_JTEMP, INTERP_METHOD_OPTIONS, NUM_INPUT_MAX,
    PARAM_DEFS, PROBE_COLOR_OPTIONS, PROBE_METRIC_OPTIONS, PROBE_QUANTITY_OPTIONS,
    RGB_CHANNEL_COLORS, RGB_GRID_TRANSITION_OPTIONS, RGB_INT_TRANSITION_OPTIONS,
    SIMLINE_DEFAULT_IDEF, SIMLINE_MAPFIT_IDEF_OPTIONS, SLICE_PLANES, X_SHIFT_DIRECTION_OPTIONS,
    X_SHIFT_MATCH_RTOL, X_SHIFT_SCAN_DIRECTION
)
from prisma.core.slice_grids import _param_def
from prisma.ui.options import ERROR_METRIC_OPTIONS, PROBE_FILTER_OPTIONS
from prisma.ui.styles import (
    _ALL_BTN_STYLE, _CTRL_BOX, _CTRL_LABEL, _GRAPH_CFG, _INPUT_STYLE, _NESTED_TAB_SEL,
    _NESTED_TAB_STYLE, _PAGE_INTRO, _PANEL_ROW, _RADIO, _SCALE_OPTIONS, _SEG, _SLICE_GRAPH_CFG,
    _SLICE_GRAPH_STYLE, _SLICE_PANEL_ROW, _SLICE_PANELS_ROW_STYLE
)
from prisma.ui.figures.base import _G3D_AXES, placeholder_fig
from prisma.ui.docs_panel import (
    _ai_card, _ai_field, _ai_graph, _ai_number, _ai_options, _AI_ROW, _ai_text, _details_row,
    _doc_details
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


def _math_label(tex):
    """Inline MathJax for control labels (Dash html.Label cannot typeset TeX)."""
    return dcc.Markdown(tex, mathjax=True, className='probe-math-label')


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


def _section(title, *children, span=6, cols=None, step=None):
    """Always-visible titled control card; several sit side by side in ``_section_row``.

    Rows share one 12-column grid so card edges line up from row to row: ``span`` is the
    card's width in those columns, ``cols`` the number of field columns inside it
    (default ``span // 2``, so fields line up across cards too). ``step`` numbers the
    card when the cards form a workflow (load → set up → run).
    """
    head = [html.Span(step, className='ai-step-num'), title] if step else title
    return html.Section(
        [html.Div(head, className='kosma-section-title'),
         html.Div(list(children), className='kosma-section-body')],
        className='kosma-section',
        style={'gridColumn': f'span {span}', '--cols': str(cols or max(1, span // 2))},
    )


def _section_row(*sections, style=None):
    """Wrapping row of ``_section`` cards."""
    return html.Div(list(sections), className='kosma-section-row', style=style)


def _field(label, control, span=1, title=None):
    """Label above one control inside ``_fields``; ``span`` = 2 or 'full' widens it."""
    cls = {1: 'kosma-field', 2: 'kosma-field span-2'}.get(span, 'kosma-field span-full')
    return html.Div([html.Label(label, style=_CTRL_LABEL), control], className=cls,
                    title=title)


def _fields(*fields):
    """Dense grid of ``_field`` cells for a ``_section`` body."""
    return html.Div(list(fields), className='kosma-fields')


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

    thresholds = html.Div([
        _section_row(
            _section('Shift search — needs a new Compute', html.Div([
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
                          'grids — ratios are judged on their two lines. Blank = no limit.')
            ], className='ai-grid'), span=6),
            _section('Verdict cascade', html.Div([
                _ai_field('Response floor [dex]',
                          _ai_number('ai-response-floor', 0.1, min=0, step=0.05),
                          '|R| below this (0.1 ≈ 26 %) = the line barely responds → “no response”; '
                          'also the dotted line of the probe plane.'),
                _ai_field('ζ error that matters [dex]',
                          _ai_number('ai-min-error', 0.3, min=0, step=0.05),
                          'Is the ζ error worth correcting? 0.3 dex = factor 2. Below → “CR-led, '
                          'small bias”. Not applied to the Best-CR-probes list.')
            ], className='ai-grid'), span=6),
        ),
        html.P('Every cell with a model counts, for every species: unmatched cells and cells '
               'below the detection limit enter at Δ = 0 (and R = 0). No species is excluded; '
               'the thresholds are labels on numbers, not cuts, and apply instantly.',
               className='kosma-muted', style={'margin': '-4px 0 12px', 'fontSize': '12px'}),
    ])

    def step_intro(text):
        return html.P(text, style=_PAGE_INTRO)

    breadth = [
        step_intro('Which species move, and where? Species are ranked by their median |Δ| over '
                   'every cell with a model — unmatched and unobservable cells count as 0.'),
        _details_row(
            _doc_details('How to read step 1', 'attenuation_workflow.md', '5. Stage 4'),
            _doc_details('Good values for step 1', 'attenuation_good_values.md', 'Step 1')),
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
        _details_row(
            _doc_details('How to read step 2', 'attenuation_workflow.md', '6. Stage 5'),
            _doc_details('Reading the error panel, bar by bar', 'probe_margin_explained.md',
                         '9. The left panel'),
            _doc_details('Reading the probe plane', 'probe_margin_explained.md',
                         '13. The right panel'),
            _doc_details('Good values for step 2', 'attenuation_good_values.md', 'Step 2')),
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
        _details_row(
            _doc_details('How to read step 3', 'attenuation_workflow.md', '7. Stage 6'),
            _doc_details('Good values and verdicts', 'attenuation_good_values.md', 'Step 3')),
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
                   'the box, 1-dex windowed slopes): 1 = the line follows ζ only, 0 = χ only; '
                   'D = 0 where |S_ζ| < 0.1 (a flat ζ response is no CR tracer). Pink: '
                   'most cells flat in both ζ and χ (insensitive, not an FUV tracer). '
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
                   'r = S_χ/S_ζ and D = |S_ζ|/(|S_ζ|+|S_χ|) (0 where |S_ζ| < 0.1); flat = share '
                   'of cells with both |S| < 0.1; medians with 16–84 % ranges in the '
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
        html.Div([selection, setup], className='ai-step-row'),
        thresholds,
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
        html.Label(f'{p["name"]}{unit}', style={**_CTRL_LABEL, 'fontSize': '14px'}),
        dcc.Slider(id=f'slider-{d}', min=0, max=1, step=1, value=0, marks={},
                   tooltip={'placement': 'top', 'always_visible': False}),
        html.Div(id=f'slabel-{d}',
                 style={'textAlign': 'center', 'color': p['color'],
                        'fontSize': '16px', 'marginTop': '2px', 'fontWeight': '600'}),
    ])


def _net_slider_block(d):
    """Copy of grid slider ``d`` next to the reaction network (kept in sync)."""
    p = PARAM_DEFS[d]
    unit = f'  ({p["unit"]})' if p['unit'] else ''
    return html.Div(id=f'net-slider-wrap-{d}', style={'display': 'none'}, children=[
        html.Label(f'{p["name"]}{unit}', style={**_CTRL_LABEL, 'fontSize': '14px'}),
        dcc.Slider(id=f'net-slider-{d}', min=0, max=1, step=1, value=0, marks={},
                   tooltip={'placement': 'top', 'always_visible': False}),
        html.Div(id=f'net-slabel-{d}',
                 style={'textAlign': 'center', 'color': p['color'],
                        'fontSize': '16px', 'marginTop': '2px', 'fontWeight': '600'}),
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
