"""Dash UI: figures, layout, callbacks.

Importing the package makes every ``dcc.Dropdown`` open a taller menu (see
``_TallDropdown``) before any layout is built.
"""
from dash import dcc

from prisma.constants import _DROPDOWN_MENU_MAX_HEIGHT


_OrigDropdown = dcc.Dropdown


def _TallDropdown(*args, **kwargs):
    kwargs.setdefault('maxHeight', _DROPDOWN_MENU_MAX_HEIGHT)
    return _OrigDropdown(*args, **kwargs)


dcc.Dropdown = _TallDropdown
