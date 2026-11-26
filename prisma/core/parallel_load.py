"""Parallel model reading (fork process pool, Linux)."""
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
import multiprocessing as mp
import os
import signal
import sys
import threading
import time

from prisma import state
from prisma.core.profiles import _read_profiles


_PARALLEL_MIN = 8  # ponytail: fixed cut-off; below it pool overhead beats the gain


def _load_worker_init():
    """Reader-pool worker setup: ignore Ctrl+C, exit when PRISMA itself exits."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    parent = os.getppid()

    def _watch_parent():
        # PRISMA quits with os._exit(), which never shuts the pool down.
        while os.getppid() == parent:
            time.sleep(2)
        os._exit(0)

    threading.Thread(target=_watch_parent, daemon=True).start()


def _start_load_pool(n_workers):
    """Fork ``n_workers`` reader processes (Linux; no-op elsewhere or for n < 2)."""
    n_workers = min(int(n_workers), os.cpu_count() or 1)
    if n_workers < 2 or not sys.platform.startswith('linux'):
        return
    try:
        pool = ProcessPoolExecutor(
            n_workers, mp_context=mp.get_context('fork'), initializer=_load_worker_init)
        pool.submit(int).result()  # with fork, the first task starts every worker
    except (OSError, BrokenProcessPool) as exc:
        print(f'Parallel model loading unavailable, reading sequentially: {exc}')
        return
    state._LOAD_POOL = pool


def preload_models(paths):
    """Fill ``_profile_cache`` for ``paths`` in parallel; results equal ``get_model``.

    Only a cache warm-up: a file that fails here is left uncached, so the caller's
    own ``get_model`` re-reads it and raises exactly as before.
    """
    # Snapshot the globals: other callbacks may reset the pool or, via
    # scan_directory, swap in a new cache while this one is running.
    pool, fmap, cache = state._LOAD_POOL, state._field_map, state._profile_cache
    grid_species = (state._grid or {}).get('species')
    todo = list(dict.fromkeys(p for p in paths if p and p not in cache))
    if pool is None or len(todo) < _PARALLEL_MIN:
        return
    n_failed = 0
    try:
        futures = [(p, pool.submit(_read_profiles, p, fmap, grid_species)) for p in todo]
        for i, (path, fut) in enumerate(futures):
            futures[i] = None  # drop the reference so results are not held twice
            try:
                cache[path] = fut.result()
            except BrokenProcessPool:
                raise
            except Exception:  # noqa: BLE001 — get_model re-reads and raises it
                n_failed += 1
        if n_failed:
            print(f'Parallel load: {n_failed}/{len(todo)} files failed; '
                  'reading them sequentially')
    except BrokenProcessPool as exc:
        print(f'Parallel model loading stopped, reading sequentially: {exc}')
        state._LOAD_POOL = None
