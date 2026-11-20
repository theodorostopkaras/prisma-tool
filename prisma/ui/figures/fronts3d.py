"""Grids → 3D fronts figure helpers."""
import numpy as np

from prisma.core import transition_fronts as tf
from prisma import state
from prisma.constants import _PARAM_IDX
from prisma.core.profiles import get_model
from prisma.core.parallel_load import preload_models
from prisma.core.labels import _param_token_disp
from prisma.core.slice_grids import _param_def, _token_list_from_sliders, get_grid_scalar
from prisma.ui.figures.base import _g3d_axes, _g3d_axis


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
