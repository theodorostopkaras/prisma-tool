#!/usr/bin/env python3
"""
PRISMA - PDR Results Interactive Simulation Mapping & Analysis
==============================================================

Interactive browser for KOSMA-tau / KoSens3D photodissociation-region (PDR)
model grids.

Unlike the original 3D-PDR explorer (which reads a single combined HDF5 file),
KoSens3D stores **one HDF5 file per model point**.  Each filename encodes the
model parameters:

    Model<tag>_DD_MM_FF_ZZ_CC_AA.hdf5
                |  |  |  |  |  |
                |  |  |  |  |  +-- AA : attenuation tag
                |  |  |  |  +----- CC : cosmic-ray ionisation rate  -> 10^(-CC) s^-1
                |  |  |  +-------- ZZ : metallicity                 -> 10^((ZZ-10)/10) Zsun
                |  |  +----------- FF : FUV field (Draine chi)      -> 10^(FF/10)
                |  +-------------- MM : clump mass                  -> 10^(MM/10) Msun
                +----------------- DD : gas density n_H             -> 10^(DD/10) cm^-3

When a filename does not follow that convention, grid values are read from the
HDF5 itself (``protdens``, ``cmass``, ``radm_ini``, ``metal``, ``cosray`` /
``zeta``).  A single imported model still loads; a set of such files still
builds a grid from whichever parameters vary.

The tool scans a directory of such files, works out which parameters vary,
and exposes one slider per varying parameter.  The current grid varies
density x FUV x CRIR (a 3-D cube) at fixed mass/metallicity, but the code is
written generically so that mass (or any other axis) can become a free
parameter without changes -- its slider simply appears once more than one
value is present on disk.

For each selected model the depth profiles (vs Av or n_H) of gas temperature,
H/H2, C+/C/CO and a set of custom species are plotted, mirroring the layout of
the original 3D-PDR explorer.

Usage:
    python app.py [--dir /path/to/pdrgrid_hdf5] [--recursive]
                  [--port 8050] [--host 127.0.0.1] [--debug]
"""

import argparse
import os
import subprocess
import sys
import threading
import time

from prisma.constants import DEFAULT_DIR
from prisma.core.parallel_load import _start_load_pool
from prisma.core.grid_scan import scan_directory
from prisma.ui.app_instance import app
from prisma.ui.file_dialogs import _DIALOG_PROCS, _last_ping
from prisma.ui.layout import build_layout
import prisma.ui.callbacks  # noqa: F401  (registers the callbacks)


# --- CLI ----------------------------------------------------------------------

parser = argparse.ArgumentParser(description="PRISMA - PDR Results Interactive Simulation Mapping & Analysis")
parser.add_argument('--dir', default=DEFAULT_DIR, type=str,
                    help='Directory of per-model .hdf5 files, or a single .hdf5 model.')
parser.add_argument('--recursive', action='store_true',
                    help='Search the directory tree recursively for .hdf5 files.')
parser.add_argument('--port',  default=8050, type=int)
parser.add_argument('--host',  default='127.0.0.1')
parser.add_argument('--debug', action='store_true')
parser.add_argument('--browser', action='store_true',
                    help='serve to a browser tab instead of the PRISMA app window')
parser.add_argument('--install', action='store_true',
                    help='add PRISMA (with its icon) to the Linux applications menu and exit')
parser.add_argument('--load-workers', default=4, type=int,
                    help='processes reading model HDF5 files in parallel (1 = sequential; '
                         'Linux only)')
args, _ = parser.parse_known_args()

if args.install and __name__ == '__main__':
    from prisma.shell import desktop_window
    print('PRISMA added to the applications menu: '
          + desktop_window.install_desktop_entry())
    sys.exit(0)

app.layout = build_layout(args.dir, args.recursive)


# --- Entry point --------------------------------------------------------------

if __name__ == '__main__':
    _start_load_pool(args.load_workers)  # first: fork before any thread or open file
    if args.dir:
        try:
            g = scan_directory(args.dir, recursive=args.recursive)
            print(f'Pre-loaded {g["n_files"]} models from {g["directory"]}')
        except Exception as exc:
            print(f'Could not pre-load --dir: {exc}')
    run = getattr(app, 'run', None) or app.run_server
    url = f'http://{args.host}:{args.port}'

    def _quit():
        """Exit PRISMA completely, closing a Browse dialog left open."""
        for proc in list(_DIALOG_PROCS):
            proc.kill()
        os._exit(0)

    def _app_window():
        """Show PRISMA in its own window; fall back to the browser if that fails.

        The window runs in a child process: a broken Qt/GTK install can segfault,
        which would otherwise take the server down with it.
        """
        here = os.path.dirname(os.path.abspath(__file__))
        rc = subprocess.call(
            [sys.executable, os.path.join(here, 'prisma', 'shell', 'desktop_window.py'), url])
        if rc == 0:  # window closed by the user -> quit PRISMA completely
            _quit()
        print(f'App window unavailable (exit code {rc}); open PRISMA at {url}')
        import webbrowser
        webbrowser.open(url)
        if sys.stdin is None or not sys.stdin.isatty():
            # Started from the menu icon: no terminal to Ctrl+C, so quit once the
            # browser tab has stopped pinging (assets/heartbeat.js, every 20 s).
            # Browsers slow timers in background tabs to ~1/min, hence 3 min.
            _last_ping[0] = time.time()
            while time.time() - _last_ping[0] < 180:
                time.sleep(15)
            _quit()

    # Debug hot-reload restarts the process, so it always serves to the browser.
    if not (args.browser or args.debug):
        threading.Thread(target=_app_window, daemon=True).start()
    run(debug=args.debug, host=args.host, port=args.port)
