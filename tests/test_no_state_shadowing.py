"""Guard: no function in ``prisma/`` may shadow the ``prisma.state`` module.

A parameter or local named ``state`` in a module that does ``from prisma import state``
turns every ``state._grid`` / ``state._overlay`` in that function into an attribute
lookup on a Dash store value (int) -> AttributeError, which Dash swallows: the button
silently does nothing (e.g. "Load overlay").
"""
import ast
from pathlib import Path

PKG = Path(__file__).resolve().parents[1] / 'prisma'


def _imports_state(tree):
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == 'prisma':
            if any(a.name == 'state' and a.asname in (None, 'state') for a in node.names):
                return True
    return False


def test_no_function_shadows_state_module():
    offenders = []
    for path in PKG.rglob('*.py'):
        tree = ast.parse(path.read_text())
        if not _imports_state(tree):
            continue
        for fn in ast.walk(tree):
            if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            a = fn.args
            params = [p.arg for p in a.posonlyargs + a.args + a.kwonlyargs]
            assigned = [n.id for n in ast.walk(fn)
                        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)]
            if 'state' in params or 'state' in assigned:
                offenders.append(f'{path.relative_to(PKG.parent)}:{fn.lineno} {fn.name}')
    assert not offenders, 'shadows prisma.state: ' + ', '.join(offenders)
