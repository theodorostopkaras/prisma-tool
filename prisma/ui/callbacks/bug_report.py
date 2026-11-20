"""Callbacks of the Report a bug tab."""
from dash import Input, Output

from prisma.ui.app_instance import app
from prisma.ui.components import _bug_issue_url


@app.callback(
    Output('bug-submit', 'href'),
    Input('bug-title', 'value'),
    Input('bug-body', 'value'),
    Input('bug-steps', 'value'),
)
def update_bug_link(title, body, steps):
    return _bug_issue_url(title, body, steps)
