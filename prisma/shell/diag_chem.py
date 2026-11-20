#!/usr/bin/env python3
"""Diagnose chemistry-only + overlay pairing against real directories.

Usage:
    python -m prisma.shell.diag_chem /path/to/primary_chem_dir \
        /path/to/overlay_chem_dir [--recursive]

Prints exactly what the app computes when NO HDF5 grid is loaded:
  * whether the chemistry-only grid bootstraps,
  * whether the axis / colormap controls would be shown,
  * whether primary and overlay resolve to DIFFERENT files at every grid point.
"""
import os
import sys

import app as ap
from prisma.ui.callbacks import load


from prisma import constants
from prisma.core import grid_access
from prisma.core import grid_scan
from prisma.core import labels
from prisma import state
def main():
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    recursive = '--recursive' in sys.argv
    if len(args) < 1:
        print(__doc__)
        return 1
    primary_dir = args[0]
    overlay_dir = args[1] if len(args) > 1 else None

    print('=' * 70)
    print('Running app module from :', os.path.abspath(ap.__file__))
    print('=' * 70)

    grid_scan.clear_main_grid()
    grid_scan.clear_chem()

    print(f'\n[1] scan_chem({primary_dir!r}, recursive={recursive})')
    ch = grid_scan.scan_chem(primary_dir, recursive=recursive)
    print('    files scanned      :', len(ch['files']))
    print('    species            :', ch['species'][:10], '...' if len(ch['species']) > 10 else '')
    print('    from HDF5 metadata :', ch.get('n_from_hdf5'), ' skipped:', ch.get('n_skipped'))

    print('\n[2] bootstrap_grid_from_chem()')
    boot = grid_scan.bootstrap_grid_from_chem()
    print('    bootstrapped       :', boot)
    print('    _grid.chem_only    :', state._grid.get('chem_only'))
    print('    _grid.has_hdf5     :', state._grid.get('has_hdf5'))
    if not boot:
        print('    !! Bootstrap FAILED -> no sliders/controls will show.')
        print('       (Is a line-intensity or HDF5 grid still loaded? Clear it first.)')
        return 2
    varying = {k: v for k, v in state._grid['axis_tokens'].items() if len(v) > 1}
    print('    varying axes       :', varying or '(single model point)')

    print('\n[3] apply_plot_theme -> axis/colormap controls visibility')
    out = load.apply_plot_theme('light', True, 0)
    axis_style = out[4]
    visible = axis_style.get('display') != 'none'
    print('    controls visible   :', visible, f'(display={axis_style.get("display")!r})')

    if overlay_dir:
        print(f'\n[4] scan_chem_overlay({overlay_dir!r}, recursive={recursive})')
        ov = grid_scan.scan_chem_overlay(overlay_dir, recursive=recursive)
        print('    overlay files      :', len(ov['files']))
        print('    for_primary pairs  :', len(state._chem_overlay.get('for_primary') or {}))

        print('\n[5] primary vs overlay resolution at every grid point')
        axes = state._grid['axis_tokens']
        n_bad = n_same = n_ok = 0
        for tok in state._chem['files']:
            vals = []
            for d, p in enumerate(constants.PARAM_DEFS):
                try:
                    vals.append(axes[p['key']].index(tok[d]))
                except ValueError:
                    vals.append(0)
            cf = grid_access.chem_file(vals)
            cof = labels.chem_overlay_file(vals)
            if cof is None:
                n_bad += 1
                print(f'    NO OVERLAY  tok={tok}  primary={os.path.basename(cf or "?")}')
            elif labels._same_data_path(cf, cof):
                n_same += 1
                print(f'    SAME FILE   tok={tok}  -> {os.path.basename(cf)}')
            else:
                n_ok += 1
        print(f'\n    OK (different files): {n_ok}   '
              f'no-overlay: {n_bad}   same-file: {n_same}')
        if n_ok and not n_same and not n_bad:
            print('    => Overlay pairing is CORRECT for all points.')
    else:
        print('\n[4] (no overlay directory given; skipping overlay checks)')

    print('\nDone.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
