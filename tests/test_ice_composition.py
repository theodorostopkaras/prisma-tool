import numpy as np

from prisma.core import ice_composition as ic


def test_fractions_dominant_and_mean():
    assert ic.ice_species(['H2O', 'JH2O', 'J', 'JCO', 'CO']) == ['JH2O', 'JCO']
    x = {'JH2O': np.array([[3.0, 1.0], [np.nan, 0.0]]),
         'JCO': np.array([[1.0, 3.0], [1.0, 0.0]])}
    names, frac, total = ic.ice_fractions(x)
    assert names == ['JH2O', 'JCO']
    np.testing.assert_allclose(frac[:, 0, 0], [0.75, 0.25])
    np.testing.assert_allclose(np.nansum(frac, axis=0)[0], [1.0, 1.0])
    # missing model and zero total ice stay undefined (no partial sums)
    assert np.isnan(frac[:, 1, :]).all() and np.isnan(total[1]).all()
    np.testing.assert_array_equal(ic.dominant_ice(frac), [[0, 1], [-1, -1]])
    np.testing.assert_allclose(ic.slice_mean_fractions(frac), [0.5, 0.5])
