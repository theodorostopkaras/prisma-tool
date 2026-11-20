"""Server-side data store: loaded grids, job results and caches.

Single process-wide state (last loaded directory wins). Callers read and
rebind these as ``state.<name>``. For multi-user deployments move this
into flask_caching keyed by session.
"""
import threading


_SLICE_PLANES_ACTIVE = None


_grid = {}            # main grid (populated on load)
_overlay = {}         # optional second grid (e.g. attenuated), overplotted
_chem = {}            # optional chemistry (reaction-rate) grid
_chem_overlay = {}    # optional overlay chemistry grid (comparison)
_simline = {}         # optional SIMLINE (.smli) intensity grid
_simline_overlay = {} # optional attenuated SIMLINE grid (intensity comparison)
_hdf5_line_angle = None  # Meudon viewing angle token ('00'..'60') for HDF5 intensities
_fit_results = {}     # last map-fit output (parameter maps + paths)
_probe_results = {}   # last CRIR probe-ranking output (tables + 3-D cubes)
_probe_job_lock = threading.Lock()
_probe_progress = {
    'running': False,
    'frac': 0.0,
    'message': '',
    'error': None,
    'token': 0,
    'seen_token': 0,
}
_atten_results = {}   # last attenuation-impact run (pixel table, settings, workflow)
_atten_progress = dict(_probe_progress)   # same job protocol, guarded by _probe_job_lock
_fit_progress = dict(_probe_progress)     # Map fit progress bar, guarded by _probe_job_lock
_model_config_summary = None  # scan of Models/**/config_files/*.json
_field_map = {}       # field_key -> (hdf5_path, column_index)
_profile_cache = {}   # filepath -> dict of profile arrays
_reaction_cache = {}  # (filepath, species, mode) -> dict of reaction data
_smli_cache = {}      # smli filepath -> list of transition rows
_scalar_cache = {}    # (filepath, quantity) -> float
_heat_components = []  # list of (label, column_index) for heating rates
_cool_components = []  # list of (label, column_index) for cooling rates
_cr_heat_idx = None    # column index of cosmic-ray heating in Heating rates


# h5py serialises all reads in one process behind a global lock, so threads cannot
# speed up a pass over many files; separate processes can.  The pool is forked once
# at startup (``_start_load_pool``), before Dash threads or open HDF5 files exist,
# which is what makes fork safe here.  Spawn would re-import app.py (~7 s) in every
# worker, so other platforms keep sequential reading.
_LOAD_POOL = None


_heatcool_crir_cache = {}   # signature -> aggregated heat/cool dict
_col_dens_profile_cache = {}  # (filepath, species) -> per-depth profile
