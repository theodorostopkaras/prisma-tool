"""Chemistry tab: reaction shares across the grid (formation +, destruction −)."""
import os
import sys

import h5py
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from prisma.core import chem_network
from prisma.core import grid_naming as gn
from prisma.ui.figures import grid_trends
from prisma import constants
from prisma.core import grid_access
from prisma.core import grid_scan
from prisma.core import grid_stats
from prisma.core import labels
from prisma.core import reactions
from prisma.core import slice_grids
from prisma import state

LABELS = {'CO': {'formation': ['A → CO', 'B → CO'], 'destruction': ['CO → C']}}


def _write(path, a, b):
    av = np.linspace(0.0, 5.0, 11)
    with h5py.File(path, 'w') as hf:
        hf[constants.CHEM_POS] = av[:, None]
        hf[f'{constants.CHEM_GROUP}/CO/Formation rates CO'] = np.column_stack(
            [a * np.ones_like(av), b * np.ones_like(av)])
        hf[f'{constants.CHEM_GROUP}/CO/Destruction rates CO'] = np.ones_like(av)[:, None]
        hf[f'{constants.CHEM_GROUP}/CO/Densities CO'] = (a * 1e-4 * np.ones_like(av))[:, None]
        hf[f'{constants.CHEM_GROUP}/H2/Densities H2'] = (0.25 * av)[:, None]


def _boot(tmp_path):
    """2 densities x 2 ζ; reaction A dominates formation at low n, B at high n."""
    files = {}
    for dens, (a, b) in ((30, (3.0, 1.0)), (40, (1.0, 3.0))):
        for crir in (16, 17):
            p = str(tmp_path / f'chem_{dens}_{crir}.hdf5')
            _write(p, a, b)
            files[(dens, 0, 0, 10, crir, 0)] = p
    state._grid = {}
    state._chem = {
        'directory': str(tmp_path), 'files': files,
        'by_non_atten': {k[:constants.N_PARAMS - 1]: v for k, v in files.items()},
        'axis_tokens': grid_access.order_axis_tokens_physically(
            gn.axis_tokens_from_tuples(files.keys())),
        'species': ['CO'], 'labels': LABELS, 'phys_by_path': {},
    }
    state._chem_overlay = {}
    state._reaction_cache = {}
    assert grid_scan.bootstrap_grid_from_chem()


def test_shares_follow_density_and_stacks_close(tmp_path):
    _boot(tmp_path)
    vals = [0] * constants.N_PARAMS
    form = reactions._grid_reaction_shares(vals, 'CO', 'formation', y_param='crir',
                                    x_param='density')
    destr = reactions._grid_reaction_shares(vals, 'CO', 'destruction', y_param='crir',
                                     x_param='density')
    assert form['x'].size == 4  # 2 n (x axis) x 2 ζ (panels)
    order, _x = grid_stats._select_panel(form, float(form['y'][0]))
    assert np.allclose(form['shares']['A → CO'][order], [0.75, 0.25])
    assert np.allclose(form['shares']['B → CO'][order], [0.25, 0.75])
    assert np.allclose(destr['shares']['CO → C'], 1.0)

    panel = float(form['y'][0])
    fig = grid_trends.fig_reaction_shares_vs_param(form, destr, [panel], 'CO', top_n=1)
    names = {tr.name for tr in fig.data}
    assert {'A → CO', 'B → CO'} <= names  # each is the top-1 reaction in one model
    tops = [tr for tr in fig.data if tr.name == 'Other' and tr.fill]
    assert np.allclose(tops[0].y, 1.0) and np.allclose(tops[1].y, -1.0)


def test_every_area_has_a_legend_box_and_legends_fit():
    shares = {f'R{i}': np.full(2, 1.0 / 30) for i in range(30)}
    data = dict(x=np.array([3.0, 4.0]), y=np.zeros(2), x_key='density', y_key='crir',
                shares=shares)
    fig = grid_trends.fig_reaction_shares_vs_param(data, data, [0.0], 'CO', top_n=30)
    boxes = [tr for tr in fig.data if tr.mode == 'markers']
    assert {tr.fillcolor for tr in fig.data if tr.fill} <= {b.marker.color for b in boxes}
    named = [b.marker.color for b in boxes if b.name != 'Other']
    assert len(set(named)) == 30  # > 20 reactions: no repeated colour
    assert fig.layout.height >= 29 * len(boxes) + 250  # both legends fit, no overlap


def test_chem_pairing_without_mass():
    """Chemistry HDF5 has no clump mass: match the other axes, unique hits only."""
    base = dict(fuv=10.1, metal=1.0, crir=3e-17)
    store = {'files': {(1,): '/c/a', (2,): '/c/b'},
             'phys_by_path': {'/c/a': dict(base, density=1e3),
                              '/c/b': dict(base, density=1e3, crir=1e-16)}}
    assert grid_access._chem_path_for_phys(store, dict(base, density=1e3, mass=10.0)) == '/c/a'
    assert grid_access._chem_path_for_phys(store, dict(base, density=1e3, crir=1e-16)) == '/c/b'
    store['phys_by_path']['/c/b']['crir'] = 3e-17  # now a and b differ only in (missing) mass
    assert grid_access._chem_path_for_phys(store, dict(base, density=1e3, mass=10.0)) is None


def test_partner_grouping_sums_reactions_with_the_same_partner():
    shares = {'H3+ + e- → H2 + H': np.array([0.5, 0.2]),
              'H3+ + e- → H + H + H': np.array([0.3, 0.1]),
              'H3+ + CO → HCO+ + H2': np.array([0.2, 0.7])}
    data = dict(x=np.array([2.0, 3.0]), y=np.zeros(2), x_key='density', y_key='crir',
                shares=shares)
    out = grid_stats._group_shares(data, 'H3+', 'destruction')
    assert set(out['shares']) == {'e⁻', 'CO'}
    assert np.allclose(out['shares']['e⁻'], [0.8, 0.3])
    assert np.allclose(sum(out['shares'].values()), 1.0)  # still sums to 1 per model
    form = grid_stats._group_shares(data, 'H3+', 'formation')
    assert 'H3+ + e-' in form['shares']  # formation groups by the reactant set


def test_lines_style_draws_no_fills_and_one_legend_entry_per_label():
    data = dict(x=np.array([2.0, 3.0]), y=np.zeros(2), x_key='density', y_key='crir',
                shares={'A': np.array([0.6, 0.2]), 'B': np.array([0.4, 0.8])})
    fig = grid_trends.fig_reaction_shares_vs_param(data, data, [0.0], 'CO', top_n=2, style='lines')
    assert not any(tr.fill for tr in fig.data)
    shown = [(tr.legend, tr.name) for tr in fig.data if tr.showlegend]
    assert len(shown) == len(set(shown)) == 6  # A, B, Other in each of the two legends
    a_destr = [tr for tr in fig.data if tr.name == 'A' and tr.legend == 'legend2'][0]
    assert np.allclose(a_destr.y, [-0.6, -0.2])


def test_family_profiles_local_shares_and_abundance(tmp_path, monkeypatch):
    _boot(tmp_path)
    av = np.linspace(0.0, 5.0, 11)
    monkeypatch.setattr(slice_grids, 'get_chem_model',
                        lambda p: dict(av=av, nH=np.full(11, 2.0)))
    vals = [0] * constants.N_PARAMS
    fam = slice_grids._family_profiles(vals, 'density', 'CO', 'formation', top_k=2)
    assert len(fam['models']) == 2  # two densities at the slider ζ
    assert fam['models'][0]['value'] < fam['models'][1]['value']
    lo = fam['models'][0]
    assert np.allclose(lo['local']['A → CO'] + lo['local']['B → CO'], 1.0)
    assert np.allclose(lo['local']['A → CO'], 0.75)  # A:B = 3:1 at low n
    assert np.allclose(lo['x'], 3e-4 / 2.0)  # x = n/n_H
    assert np.allclose(lo['ctx'], 2 * 0.25 * av / 2.0)  # f_H2 = 2 n(H2)/n_H
    fig = grid_trends.fig_family_profiles(fam, 'CO', 'formation')
    assert {tr.name for tr in fig.data if tr.legend == 'legend2'} == {'A → CO', 'B → CO'}


def test_colavg_is_column_over_clump_column(monkeypatch):
    state._scalar_cache.clear()
    monkeypatch.setattr(slice_grids, 'total_column_density', lambda p, sp: 4e14)
    monkeypatch.setattr(slice_grids, 'clump_column_nh', lambda p: 2e21)
    assert np.isclose(slice_grids.get_grid_scalar('/x.hdf5', 'colavg:CO'), 2e-7)
    state._scalar_cache.clear()
    monkeypatch.setattr(slice_grids, 'clump_column_nh', lambda p: 0.0)  # no ZeroDivisionError
    assert np.isnan(slice_grids.get_grid_scalar('/x.hdf5', 'colavg:CO'))
    state._scalar_cache.clear()


def test_grid_trend_one_sorted_line_per_value():
    data = dict(x=np.array([2.0, 1.0, 1.0, 2.0]), line=np.array([3.0, 3.0, 4.0, 4.0]),
                val=np.array([2e-5, 1e-5, 3e-5, 4e-5]))
    fig = grid_trends.fig_grid_trend(data, 'colavg:CO', 'fuv', 'density')
    assert len(fig.data) == 2
    assert list(fig.data[0].x) == [1.0, 2.0] and np.allclose(fig.data[0].y, [1e-5, 2e-5])


def test_process_type_grouping():
    cn = chem_network
    cases = {'H2 + CRP → H2+ + e-': 'Cosmic rays', 'CO + CRPHOT → C + O': 'Cosmic rays',
             'CO + PHOTON → C + O': 'Photo (hν)',
             'JCO + TH-DES → CO': 'Grain surface / desorption',
             'C+ + GRAIN(e-) → C': 'Grain surface / desorption', 'JO + JH → OH':
             'Grain surface / desorption', 'H3+ + e- → H2 + H': 'e⁻ recombination',
             'H3+ + CO → HCO+ + H2': 'Ion–neutral', 'O + OH → O2 + H': 'Neutral–neutral'}
    for lab, want in cases.items():
        assert cn.reaction_process(lab) == want, lab
    shares = {lab: np.array([1.0 / len(cases)]) for lab in cases}
    data = dict(x=np.array([2.0]), y=np.zeros(1), x_key='density', y_key='crir', shares=shares)
    out = grid_stats._group_shares(data, 'CO', 'formation', by='process')
    assert len(out['shares']) == 6 and np.isclose(sum(out['shares'].values())[0], 1.0)
