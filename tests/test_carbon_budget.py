import numpy as np

from prisma.core.carbon_budget import carbon_atoms, carbon_budget


def test_carbon_atoms():
    cases = {'C+': 1, 'CO': 1, 'C2H2': 2, 'JC2H2': 2, 'C18O': 1, 'CO2': 1, '13CO': 0,
             'C13CH': 1, 'H213CO': 0, 'HCL': 0, 'ELECTR': 0, 'H2O': 0, 'CH318OH': 1,
             'C3H2': 3, 'JCH4': 1}
    assert {s: carbon_atoms(s) for s in cases} == cases


def test_budget_closes_and_groups_minor_carriers():
    species = ['ELECTR', 'C+', 'C', 'CO', 'C2H2', 'JC2H2', 'JCO', 'HCN', 'H2']
    idx = {s: i for i, s in enumerate(species)}
    dens = np.random.default_rng(1).uniform(0, 1, (5, len(species)))
    dens[2, 1:8] = 0                                  # a depth without carbon -> NaN
    labels, frac = carbon_budget(dens, idx, top=3)
    assert len(labels) == 5 and labels[-2:] == ['other gas', 'other ices']
    ok = [0, 1, 3, 4]
    assert np.allclose(frac[:, ok].sum(axis=0), 1.0)
    assert np.isnan(frac[:, 2]).all()
    # C2H2 carries 2 atoms per molecule; electrons and H2 carry none
    labels_all, f_all = carbon_budget(dens, idx, top=99)
    assert 'ELECTR' not in labels_all and 'H2' not in labels_all
    c = {s: dens[0, idx[s]] * carbon_atoms(s) for s in labels_all}
    assert np.isclose(f_all[labels_all.index('C2H2'), 0], c['C2H2'] / sum(c.values()))
