"""Layout of the Report a bug tab."""
from dash import dcc, html

from prisma.ui.styles import _PAGE_INTRO, _TAB_SEL, _TAB_STYLE
from prisma.ui.components import _bug_issue_url


def tab_bug_report():
    """``Report a bug`` tab (``value='bugreport'``)."""
    return dcc.Tab(label='Report a bug', value='bugreport', className='grp-help',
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
    ])
