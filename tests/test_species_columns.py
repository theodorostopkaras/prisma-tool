"""Species columns are mapped by name per file, not by the first file's index.

An XDR model inserts C++ O++ S++ SI++ after H2, shifting every later column;
reading it with the grid-wide index of a non-XDR file showed CH2+ as "C".
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from prisma.core.profiles import _to_grid_columns


def test_columns_follow_names_not_positions():
    grid = ['ELECTR', 'H', 'H2', 'HE', 'C']                       # first file (no X2+)
    own = ['ELECTR', 'H', 'H2', 'C++', 'O++', 'HE', 'C']          # XDR file
    arr = np.array([[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]])
    out = _to_grid_columns(arr, own, grid)
    assert out.shape == (1, 5)
    assert out[0, grid.index('C')] == 7.0 and out[0, grid.index('HE')] == 6.0


def test_missing_species_is_nan_and_identity_untouched():
    out = _to_grid_columns(np.array([[1.0, 2.0]]), ['H', 'H2'], ['H', 'C++', 'H2'])
    assert out[0, 0] == 1.0 and np.isnan(out[0, 1]) and out[0, 2] == 2.0
    same = np.array([[1.0, 2.0]])
    assert _to_grid_columns(same, ['H', 'H2'], ['H', 'H2']) is same
