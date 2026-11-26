"""Map fit column-density (N_H) correction and the Map-fit row inputs."""
import os
import sys

import numpy as np
import pytest
from astropy.io import fits

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from prisma.core import grid_fit as gf
from prisma.core import map_fit as mf


def test_native_grid_divided_by_model_nh():
    tokens = {k: [0] for k in gf.gn.PARAM_KEYS}
    ax = list(gf.gn.PARAM_KEYS[:3])
    for k in ax:
        tokens[k] = [1, 2]
    kw = dict(axis_x=ax[0], axis_y=ax[1], axis_z=ax[2])
    args = (tokens, lambda k, t: float(t), lambda k: True, lambda *a: 6.0, 'jtemp', 'CO', 0)
    raw, *_ = gf.build_native_grid_3d(*args, **kw)
    per_nh, *_ = gf.build_native_grid_3d(*args, column_nh=lambda t: 2.0 * t[0], **kw)
    assert np.allclose(raw, 6.0)
    # x token 1 -> N_H 2, token 2 -> N_H 4
    assert np.allclose(per_nh[..., 0], 3.0) and np.allclose(per_nh[..., 1], 1.5)


def test_divide_by_column_density_shape_guard():
    assert np.allclose(mf._divide_by_column_density(np.ones((2, 2)), 4.0), 0.25)
    with pytest.raises(ValueError):
        mf._divide_by_column_density(np.ones((2, 2)), np.ones((3, 3)))


def _write(path, data, unit='K km/s'):
    hdr = fits.Header()
    hdr['BUNIT'] = unit
    fits.PrimaryHDU(np.asarray(data, float), header=hdr).writeto(path)
    return str(path)


def test_fit_recovers_cell_only_when_both_sides_corrected(tmp_path):
    """Observed I = model(I/N_H)*N_map: the paired correction recovers the true cell."""
    n = 4
    z, y, x = np.meshgrid(*(np.logspace(0, 3, n),) * 3, indexing='ij')
    grids = {}
    for i, name in enumerate(['A(1-0)', 'B(1-0)', 'C(1-0)', 'D(1-0)']):
        cube = x ** (0.3 + 0.2 * i) * y ** (0.5 - 0.1 * i) * z ** (0.1 * i + 0.05)
        grids[name] = {'grid': cube, 'x': x, 'y': y, 'z': z}
    true = (1, 2, 3)  # (iz, iy, ix)
    nh_map = np.array([[1e21, 3e21], [5e21, 2e22]])
    maps, errs = {}, {}
    for name, g in grids.items():
        obs = g['grid'][true] * nh_map
        maps[name] = _write(tmp_path / f'{name[0]}.fits', obs)
        errs[name] = _write(tmp_path / f'{name[0]}_err.fits', 0.05 * obs)
    nh_path = _write(tmp_path / 'nh.fits', nh_map, unit='cm-2')

    res = mf.fit_fits_maps_to_grids_3d(
        maps, grids, 'x', 'y', 'z', obs_errors=errs, output_dir=str(tmp_path / 'out'),
        create_plots=False, create_uncertainty_maps=False, create_chi2_analysis=False,
        create_chi2_dominant_map=False, column_density_map=nh_path)
    assert np.allclose(res['x_param_map'], x[true], rtol=1e-6)
    assert np.allclose(res['y_param_map'], y[true], rtol=1e-6)
    assert np.allclose(res['z_param_map'], z[true], rtol=1e-6)
    # FITS go to output_dir, not to the working directory
    assert os.path.isfile(tmp_path / 'out' / 'fitted_x.fits')
    assert res['x_fits_path'] == str(tmp_path / 'out' / 'fitted_x.fits')


def test_collect_fit_inputs(tmp_path):
    m = _write(tmp_path / 'co.fits', np.ones((2, 2)))
    e = _write(tmp_path / 'co_err.fits', np.ones((2, 2)))
    maps, errs, nh = gf.collect_fit_inputs(
        ['CO(3-2)', 'HCO+(1-0)', ''], [m, m, ''], [e, '0.05', ''], '1e22')
    assert maps == {'CO(3-2)': m, 'HCO+(1-0)': m}
    assert errs == {'CO(3-2)': e, 'HCO+(1-0)': 0.05}
    assert nh == 1e22
    assert gf.collect_fit_inputs(['CO(3-2)'], [m], [''])[1] == {}
    for lines, paths, errors in ((['CO(3-2)', 'CO(3-2)'], [m, m], ['', '']),
                                 (['CO(3-2)'], [''], ['']),
                                 ([''], [m], ['']),
                                 (['CO(3-2)'], [m], ['-1'])):
        with pytest.raises(ValueError):
            gf.collect_fit_inputs(lines, paths, errors)
    with pytest.raises(FileNotFoundError):
        gf.collect_fit_inputs(['CO(3-2)'], [str(tmp_path / 'missing.fits')], [''])


def test_line_keys_in_natural_order():
    keys = ['CO(23-22)', 'CO(2-1)', 'CO(10-9)', 'CO(3-2)', 'CO+(1-0)', 'C+(5/2-3/2)',
            'C+(3/2-1/2)', 'HCO+(1-0)']
    assert sorted(keys, key=gf.natural_line_order) == [
        'C+(3/2-1/2)', 'C+(5/2-3/2)', 'CO(2-1)', 'CO(3-2)', 'CO(10-9)', 'CO(23-22)',
        'CO+(1-0)', 'HCO+(1-0)']


def test_fraction_labels_are_lines_not_ratios():
    assert not gf.is_ratio_name('C+(3/2-1/2)')
    assert not gf.is_ratio_name('C+(3/2-1/2) 1900.537 GHz')
    assert gf.is_ratio_name('CO(3-2)/CO(1-0)')
    assert gf.is_ratio_name('C+(3/2-1/2) 1900.537 GHz/CO(1-0) 115.2712 GHz')
    assert gf.split_ratio_name('C+(3/2-1/2)/CO(1-0)') == ('C+(3/2-1/2)', 'CO(1-0)')


def test_fit_line_keys_carry_frequency_and_never_merge():
    simline = {'transitions': {('CO', 'jtemp'): [
        {'idx': 0, 'transition': '1--0', 'frequency': 115.2712018},
        {'idx': 1, 'transition': '23--22', 'frequency': 2645.5},
        {'idx': 2, 'transition': '2--1', 'frequency': 230.538},
        {'idx': 3, 'transition': '2--1', 'frequency': 230.538},  # same label + frequency
    ], ('C+', 'jtemp'): [{'idx': 0, 'transition': '1.5--0.5', 'frequency': 1900.5369}]}}
    keys = gf.list_fit_line_keys(simline, 'jtemp')
    assert keys == ['C+(3/2-1/2) 1900.537 GHz', 'CO(1-0) 115.2712 GHz',
                    'CO(2-1) 230.538 GHz', 'CO(2-1) 230.538 GHz #3', 'CO(23-22) 2645.5 GHz']
    assert gf._line_lookup(simline, 'jtemp')['CO(2-1) 230.538 GHz #3'] == ('CO', 3)


def test_attenuated_fit_maps_share_constant_colour_range():
    const = {f'{a}_param_map': np.full((3, 3), 10.0) for a in 'xyz'}
    att = {f'{a}_param_map': np.full((3, 3), 100.0) for a in 'xyz'}
    figs = gf.fit_result_figures({**const, 'atten_fit': att, 'fit_axis_config': {}})
    for a in 'xyz':
        c, t = figs[a].data[0], figs[f'atten_{a}'].data[0]
        assert (c.zmin, c.zmax) == (t.zmin, t.zmax) == (1.0, 2.0)
    assert 'atten_x' not in gf.fit_result_figures({**const, 'fit_axis_config': {}})


def test_every_listed_line_key_resolves():
    # RGB / spaghetti / probe selectors offer list_simline_line_keys; each must resolve
    # (regression: they were looked up in the frequency-tagged map-fit lookup).
    from prisma.core import slice_grids
    from prisma import state
    simline = {'transitions': {
        ('C+', 'jtemp'): [{'idx': 0, 'transition': '1.5--0.5', 'frequency': 1900.5369}],
        ('CO', 'jtemp'): [{'idx': 0, 'transition': '1--0', 'frequency': 115.2712018}],
    }}
    lookup = gf.simline_line_lookup(simline, 'jtemp')
    keys = gf.list_simline_line_keys(simline, 'jtemp')
    assert keys and all(k in lookup for k in keys)
    assert lookup['C+(3/2-1/2)'] == ('C+', 0)
    old = state._simline
    state._simline = simline
    try:
        assert slice_grids._resolve_simline_line('C+(3/2-1/2)', 'jtemp') == ('C+', 0)
    finally:
        state._simline = old
