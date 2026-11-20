"""Bayesian grid-posterior map fit (``fit_method='bayes'``)."""
import os
import sys

import numpy as np
from astropy.io import fits

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from prisma.core import map_fit as mf


def _write(path, data, unit='K km/s'):
    hdr = fits.Header()
    hdr['BUNIT'] = unit
    fits.PrimaryHDU(np.asarray(data, float), header=hdr).writeto(path)
    return str(path)


def _axes(n=21, lo=0.0, hi=4.0):
    v = np.logspace(lo, hi, n)
    return v, v, v


def _gauss_chi2(axes, mu_log, sig_log):
    """chi^2 of independent Gaussians in log10 of each axis (cube order z, y, x)."""
    x, y, z = (np.log10(a) for a in axes)
    zz, yy, xx = np.meshgrid(z, y, x, indexing='ij')
    return (((xx - mu_log[0]) / sig_log[0]) ** 2 + ((yy - mu_log[1]) / sig_log[1]) ** 2
            + ((zz - mu_log[2]) / sig_log[2]) ** 2)


def test_posterior_normalised_and_quantiles_match_gaussian():
    axes = _axes(n=81)
    chi2 = _gauss_chi2(axes, (2.0, 1.5, 2.5), (0.3, 0.2, 0.4))
    post = mf._grid_posterior(chi2, *axes)
    assert np.isclose(post.sum(), 1.0)
    for keep, vals, mu, sig in ((2, axes[0], 2.0, 0.3), (1, axes[1], 1.5, 0.2),
                                (0, axes[2], 2.5, 0.4)):
        q16, q50, q84 = mf._marginal_quantiles(post, vals, keep)
        assert abs(np.log10(q50) - mu) < 0.03
        assert abs(0.5 * (np.log10(q84) - np.log10(q16)) - sig) < 0.03


def test_non_finite_chi2_gets_zero_weight():
    axes = _axes(n=5)
    chi2 = _gauss_chi2(axes, (2.0, 2.0, 2.0), (0.5, 0.5, 0.5))
    chi2[0, 0, 0] = np.nan
    chi2[1, 1, 1] = np.inf
    post = mf._grid_posterior(chi2, *axes)
    assert post[0, 0, 0] == 0 and post[1, 1, 1] == 0 and np.isclose(post.sum(), 1.0)


def test_edge_probability_high_at_boundary_low_inside():
    axes = _axes(n=21)
    inside = mf._grid_posterior(_gauss_chi2(axes, (2, 2, 2), (0.2, 0.2, 0.2)), *axes)
    edge = mf._grid_posterior(_gauss_chi2(axes, (4.0, 2, 2), (0.2, 0.2, 0.2)), *axes)
    assert mf._edge_probability(inside) < 0.01
    assert mf._edge_probability(edge) > 0.4


def _synthetic_fit(tmp_path, method, true=(1, 2, 3)):
    n = 4
    z, y, x = np.meshgrid(*(np.logspace(0, 3, n),) * 3, indexing='ij')
    grids = {}
    for i, name in enumerate(['A(1-0)', 'B(1-0)', 'C(1-0)', 'D(1-0)', 'E(1-0)']):
        cube = x ** (0.3 + 0.2 * i) * y ** (0.5 - 0.1 * i) * z ** (0.1 * i + 0.05)
        grids[name] = {'grid': cube, 'x': x, 'y': y, 'z': z}
    maps, errs = {}, {}
    for name, g in grids.items():
        obs = np.full((2, 2), g['grid'][true])
        maps[name] = _write(tmp_path / f'{method}_{name[0]}.fits', obs)
        errs[name] = _write(tmp_path / f'{method}_{name[0]}_err.fits', 0.01 * obs)
    res = mf.fit_fits_maps_to_grids_3d(
        maps, grids, 'x', 'y', 'z', obs_errors=errs, output_dir=str(tmp_path / method),
        create_plots=False, create_uncertainty_maps=False, create_chi2_analysis=False,
        create_chi2_dominant_map=False, fit_method=method)
    return res, (x[true], y[true], z[true])


def test_bayes_fit_recovers_true_cell_and_writes_maps(tmp_path):
    res, truth = _synthetic_fit(tmp_path, 'bayes')
    for key, val in zip(('x_param_map', 'y_param_map', 'z_param_map'), truth):
        assert np.allclose(res[key], val, rtol=1e-3)
    assert res['fit_method'] == 'bayes'
    assert np.all(np.isfinite(res['x_sigma_map']))
    assert np.all((res['edge_prob_map'] >= 0) & (res['edge_prob_map'] <= 1))
    assert os.path.isfile(res['uncertainty_fits_paths']['edge_prob'])
    assert fits.getheader(res['x_fits_path'])['FITMETH'] == 'bayes'


def test_chi2_fit_unchanged_by_default(tmp_path):
    res, truth = _synthetic_fit(tmp_path, 'chi2')
    for key, val in zip(('x_param_map', 'y_param_map', 'z_param_map'), truth):
        assert np.allclose(res[key], val, rtol=1e-6)
    assert res['fit_method'] == 'chi2'
    assert 'edge_prob_map' not in res


def test_posterior_marginals_at_pixel_peak_at_truth(tmp_path):
    from prisma.core import grid_fit as gf
    n = 4
    z, y, x = np.meshgrid(*(np.logspace(0, 3, n),) * 3, indexing='ij')
    true = (1, 2, 1)
    maps, errs, grids = {}, {}, {}
    for i, name in enumerate(['A(1-0)', 'B(1-0)', 'C(1-0)', 'D(1-0)']):
        cube = x ** (0.3 + 0.2 * i) * y ** (0.5 - 0.1 * i) * z ** (0.1 * i + 0.05)
        grids[name] = {'grid': cube, 'x': x, 'y': y, 'z': z}
        obs = np.full((2, 2), cube[true])
        maps[name] = _write(tmp_path / f'{name[0]}.fits', obs)
        errs[name] = _write(tmp_path / f'{name[0]}_e.fits', 0.01 * obs)
    res = mf.fit_fits_maps_to_grids_3d(
        maps, grids, 'x', 'y', 'z', obs_errors=errs, output_dir=str(tmp_path / 'o'),
        create_plots=False, create_chi2_analysis=True, chi2_analysis_pixel=(0, 1),
        chi2_plot_results=False, chi2_plot_projections=False, chi2_plot_volume=False,
        chi2_plot_species_slices=False, create_chi2_dominant_map=False, fit_method='bayes')
    marg = gf.posterior_marginals_at_pixel(res, (0, 1))
    for key, idx in (('x', true[2]), ('y', true[1]), ('z', true[0])):
        assert np.isclose(marg[key]['prob'].sum(), 1.0)
        assert int(np.argmax(marg[key]['prob'])) == idx
    assert gf.fig_posterior_marginals(marg, res) is not None


def test_cell_edges_log_linear_and_validation():
    import pytest
    edges, is_log = mf._axis_cell_edges([1, 10, 100, 1000, 1e4])
    assert is_log and np.allclose(edges, [-0.5, 0.5, 1.5, 2.5, 3.5, 4.5])
    edges, is_log = mf._axis_cell_edges([0, 1, 3])
    assert not is_log and np.allclose(edges, [-0.5, 0.5, 2, 4])
    with pytest.raises(ValueError):
        mf._axis_cell_edges([10, 1, 100])


def test_flat_chi2_gives_log_uniform_prior_on_uneven_axis():
    """Flat χ²: probability per node ∝ its log10 cell width, not uniform per node."""
    x = np.array([1.0, 2.0, 10.0, 100.0])
    post = mf._grid_posterior(np.zeros((3, 3, 4)), x, *(np.logspace(0, 2, 3),) * 2)
    marg = post.sum(axis=(0, 1))
    widths = np.diff(mf._axis_cell_edges(x)[0])
    assert np.allclose(marg, widths / widths.sum())
    # linear axis (contains 0): flat posterior median is the centre, in linear units
    lin = np.array([0.0, 1.0, 2.0, 3.0])
    post = mf._grid_posterior(np.zeros((3, 3, 4)), lin, *(np.logspace(0, 2, 3),) * 2)
    assert np.isclose(mf._marginal_quantiles(post, lin, 2)[1], 1.5)


def test_bimodal_median_lies_between_the_peaks():
    axes = _axes(n=21)
    lo = _gauss_chi2(axes, (0.4, 2, 2), (0.1, 0.5, 0.5))
    hi = _gauss_chi2(axes, (3.4, 2, 2), (0.1, 0.5, 0.5))
    chi2 = -2 * np.log(np.exp(-0.5 * lo) + np.exp(-0.5 * hi))
    q16, q50, q84 = mf._marginal_quantiles(mf._grid_posterior(chi2, *axes), axes[0], 2)
    assert 0.8 < np.log10(q50) < 3.0
    assert abs(np.log10(q16) - 0.4) < 0.3 and abs(np.log10(q84) - 3.4) < 0.3


def test_edge_probability_ignores_axes_without_interior():
    post = np.full((2, 5, 5), 1 / 50)
    assert np.isclose(mf._edge_probability(post), 1 - 9 / 25)
    assert np.isnan(mf._edge_probability(np.full((2, 1, 2), 0.25)))


def test_invalid_fit_method_raises(tmp_path):
    import pytest
    with pytest.raises(ValueError, match='fit_method'):
        _synthetic_fit(tmp_path, 'bayesian')


def test_fit_result_figures_show_sigma_and_edge_only_for_bayes(tmp_path):
    from prisma.core import grid_fit as gf
    res, _ = _synthetic_fit(tmp_path, 'bayes')
    figs = gf.fit_result_figures(res)
    assert {'sigma_x', 'sigma_y', 'sigma_z', 'edge'} <= set(figs)
    res_chi2, _ = _synthetic_fit(tmp_path, 'chi2')
    assert not {'sigma_x', 'edge'} & set(gf.fit_result_figures(res_chi2))


def test_fit_reports_progress_per_row(tmp_path):
    calls = []
    n = 4
    z, y, x = np.meshgrid(*(np.logspace(0, 3, n),) * 3, indexing='ij')
    grids, maps = {}, {}
    for i, name in enumerate(['A(1-0)', 'B(1-0)', 'C(1-0)']):
        cube = x ** (0.3 + 0.2 * i) * y ** (0.5 - 0.1 * i) * z ** 0.1
        grids[name] = {'grid': cube, 'x': x, 'y': y, 'z': z}
        maps[name] = _write(tmp_path / f'{name[0]}.fits', np.full((3, 2), cube[1, 1, 1]))
    mf.fit_fits_maps_to_grids_3d(
        maps, grids, 'x', 'y', 'z', output_dir=str(tmp_path / 'o'), create_plots=False,
        create_chi2_analysis=False, create_chi2_dominant_map=False,
        progress=lambda f, m: calls.append(f))
    assert calls == [0.0, 1 / 3, 2 / 3]


def test_figures_work_with_app_mesh_key_names(tmp_path):
    """App grids are keyed by mesh names (n, FUV, …), not x/y/z: posterior plot must still draw."""
    from prisma.core import grid_fit as gf
    from prisma.core import grid_naming as gn
    kx, ky, kz = list(gn.PARAM_MESH_KEYS.values())[:3]
    n = 4
    z, y, x = np.meshgrid(*(np.logspace(0, 3, n),) * 3, indexing='ij')
    grids, maps = {}, {}
    for i, name in enumerate(['A(1-0)', 'B(1-0)', 'C(1-0)', 'D(1-0)']):
        cube = x ** (0.3 + 0.2 * i) * y ** (0.5 - 0.1 * i) * z ** (0.1 * i + 0.05)
        grids[name] = {'grid': cube, kx: x, ky: y, kz: z}
        maps[name] = _write(tmp_path / f'{name[0]}.fits', np.full((3, 3), cube[1, 2, 1]))
    for method in ('bayes', 'chi2'):
        res = mf.fit_fits_maps_to_grids_3d(
            maps, grids, kx, ky, kz, output_dir=str(tmp_path / method), create_plots=False,
            create_chi2_analysis=True, chi2_analysis_pixel=(1, 1), chi2_plot_results=False,
            chi2_plot_projections=False, chi2_plot_volume=False,
            chi2_plot_species_slices=False, fit_method=method)
        figs = gf.fit_result_figures(res)
        assert {'x', 'y', 'z', 'posterior'} <= set(figs)


def test_credible_density_levels_enclose_the_requested_mass():
    v = np.linspace(-4, 4, 161)
    xx, yy = np.meshgrid(v, v)
    prob = np.exp(-0.5 * (xx ** 2 + yy ** 2))
    prob /= prob.sum()
    area = np.full(prob.shape, (v[1] - v[0]) ** 2)
    l68, l95 = mf._credible_density_levels(prob, area)
    dens = prob / area
    assert l95 < l68
    assert abs(prob[dens >= l68].sum() - 0.68) < 0.01
    assert abs(prob[dens >= l95].sum() - 0.95) < 0.01
    # 2-D Gaussian: the 68 % region is the circle r² <= -2 ln(0.32)
    r2 = (xx ** 2 + yy ** 2)[dens >= l68].max()
    assert abs(r2 - (-2 * np.log(0.32))) < 0.1


def test_corner_plot_has_three_diagonals_and_three_pair_panels(tmp_path):
    from prisma.core import grid_fit as gf
    res, _ = _synthetic_fit(tmp_path, 'bayes')
    marg = {'pixel': (0, 0)}
    axes = res['axis_values']
    post = mf._grid_posterior(_gauss_chi2((axes['x'], axes['y'], axes['z']),
                                          (1.5, 1.5, 1.5), (0.6, 0.6, 0.6)),
                              axes['x'], axes['y'], axes['z'])
    marg['post'] = post
    for key, ax in (('x', 2), ('y', 1), ('z', 0)):
        edges, is_log = mf._axis_cell_edges(axes[key])
        q = mf._marginal_quantiles(post, axes[key], ax)
        other = tuple(a for a in range(3) if a != ax)
        marg[key] = {'values': axes[key], 'edges': edges, 'is_log': is_log,
                     'prob': post.sum(axis=other), 'q16': q[0], 'q50': q[1], 'q84': q[2]}
    fig = gf.fig_posterior_marginals(marg, res, theme='dark')
    types = [tr.type for tr in fig.data]
    assert types.count('heatmap') == 3 and types.count('contour') == 3
