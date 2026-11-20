"""Parallel model reading (preload_models) must equal sequential get_model."""
import os
import sys

import h5py
import numpy as np
import pytest

from prisma.core import parallel_load
from prisma.core import profiles
from prisma import state
pytestmark = [
    pytest.mark.skipif(not sys.platform.startswith('linux') or (os.cpu_count() or 1) < 2,
                       reason='reader pool needs Linux and at least 2 CPUs'),
    # pytest runs threads of its own; the app forks before starting any.
    pytest.mark.filterwarnings('ignore:This process .* is multi-threaded'),
]


def _write_models(tmp_path, n):
    paths = []
    for i in range(n):
        path = tmp_path / f'model_{i}.hdf5'
        with h5py.File(path, 'w') as hf:
            hf['Local quantities/Densities/Densities'] = np.arange(6.0).reshape(3, 2) * i
        paths.append(str(path))
    return paths


def test_preload_matches_get_model(tmp_path, monkeypatch):
    paths = _write_models(tmp_path, parallel_load._PARALLEL_MIN)
    bad = str(tmp_path / 'not_hdf5.hdf5')
    with open(bad, 'w') as fh:
        fh.write('broken')
    monkeypatch.setattr(state, '_profile_cache', {})
    parallel_load._start_load_pool(2)
    assert state._LOAD_POOL is not None
    try:
        parallel_load.preload_models(paths + [bad])
        parallel = {p: state._profile_cache[p] for p in paths}
        assert bad not in state._profile_cache  # left for get_model to raise
        state._profile_cache.clear()
        for p in paths:
            seq = profiles.get_model(p)
            for key, val in seq.items():
                np.testing.assert_array_equal(parallel[p][key], val)
        with pytest.raises(OSError):
            profiles.get_model(bad)
    finally:
        state._LOAD_POOL.shutdown()
        state._LOAD_POOL = None
