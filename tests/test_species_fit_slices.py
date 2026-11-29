"""Per-species fit slices (twin of KoSens ``_plot_species_fit_slices``)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from prisma.core import grid_fit as gf

X = np.logspace(2, 6, 6)      # n
Y = np.logspace(0, 4, 5)      # χ
Z = np.logspace(-17, -15, 4)  # ζ


def _cube(a, b, c):
    """Smooth power law I = n^a χ^b ζ^c with shape (n_z, n_y, n_x)."""
    zz, yy, xx = np.meshgrid(Z, Y, X, indexing='ij')
    return xx**a * yy**b * (zz / 1e-16)**c


def test_one_row_per_species_and_failing_species_flagged():
    ix, iy, iz = 3, 2, 1
    grids = {'good': {'grid': _cube(0.3, 0.5, 0.2)},
             'bad': {'grid': _cube(0.1, 0.1, 0.1)}}
    obs = {'good': float(grids['good']['grid'][iz, iy, ix]),
           'bad': 100.0 * float(np.max(grids['bad']['grid']))}
    err = {k: 0.2 * v for k, v in obs.items()}
    chi2 = {'valid_species': ['good', 'bad'], 'x_values': X, 'y_values': Y,
            'mass_values': Z, 'best_x_idx': ix, 'best_y_idx': iy, 'best_mass_idx': iz}

    fig = gf.fig_species_fit_slices(chi2, grids, obs, err, axis_cfg={}, theme='dark')

    heatmaps = [tr for tr in fig.data if tr.type == 'heatmap']
    assert len(heatmaps) == 3 * 2
    # Panel (row 1, col 1) is the x–y plane at best z, coloured by log10(model).
    assert np.allclose(heatmaps[0].z, np.log10(grids['good']['grid'][iz]))
    titles = [a.text for a in fig.layout.annotations]
    assert any('bad' in t and 'outside model range' in t for t in titles)
    assert not any('good' in t and 'outside model range' in t for t in titles)
    # The good species gets a model = obs contour line; the bad one cannot.
    assert any(tr.type == 'scatter' and tr.mode == 'lines' for tr in fig.data)


def test_returns_none_without_errors():
    chi2 = {'valid_species': ['a'], 'x_values': X, 'y_values': Y, 'mass_values': Z,
            'best_x_idx': 0, 'best_y_idx': 0, 'best_mass_idx': 0}
    assert gf.fig_species_fit_slices(chi2, {'a': {'grid': _cube(1, 1, 1)}},
                                     {'a': 1.0}, {}, axis_cfg={}) is None
