"""Grid scanning: build the main / overlay / chemistry / SIMLINE grids from
directories, bootstrap virtual grids, clear them, run the map-fit job.
"""
import os
import glob

import numpy as np
import h5py

from prisma.core import grid_fit as gf
from prisma.core import model_config as mc
from prisma.core import simline_spectra as ss
from prisma.core import grid_naming as gn
from prisma import state
from prisma.constants import DEFAULT_INTERP_METHOD, N_PARAMS, PARAM_DEFS, SIMLINE_DEFAULT_IDEF
from prisma.core.grid_access import (
    _chem_path_for_store, _chem_phys_signature, _dec, _grid_has_hdf5, _grid_param_logscale,
    _HDF5_SIMLINE_COLUMNS, _HDF5_SIMLINE_GROUP, _meudon_line_columns, _sorted_axis_tokens,
    _transition_option_rows, build_chem_structure, build_structure, configure_slice_planes,
    get_smli_intensity, order_axis_tokens_physically, parse_filename, parse_smli_filename,
    parse_tokens_from_hdf5, read_smli_file
)
from prisma.core.labels import _grid_decode_param, _same_data_path
from prisma.core.grid_stats import clump_column_nh
from prisma.core.slice_grids import _parse_interp_resolution
from prisma.core.probe_jobs import _probe_report


def _scan_status_note(n_from_hdf5=0, n_skipped=0):
    """Short parenthetical for load-status lines."""
    bits = []
    if n_from_hdf5:
        bits.append(f'{n_from_hdf5} from HDF5 metadata')
    if n_skipped:
        bits.append(f'{n_skipped} file(s) skipped')
    return f'  ({"; ".join(bits)})' if bits else ''


def _collect_hdf5_paths(source, recursive=False):
    """Return ``(source, hdf5_paths)`` for a directory or a single HDF5 file."""
    source = os.path.expanduser((source or '').strip())
    if not source:
        raise FileNotFoundError('No grid directory or HDF5 file specified.')
    source = os.path.abspath(source)
    if os.path.isfile(source):
        if not source.lower().endswith(('.hdf5', '.h5')):
            raise FileNotFoundError(f'Not an HDF5 file: {source!r}')
        return source, [source]
    if os.path.isdir(source):
        paths = []
        for ext in ('*.hdf5', '*.h5'):
            pattern = os.path.join(source, '**', ext) if recursive \
                else os.path.join(source, ext)
            paths.extend(glob.glob(pattern, recursive=recursive))
        paths = sorted(set(paths))
        if not paths:
            raise FileNotFoundError(f'No .hdf5 files found in {source!r}')
        return source, paths
    raise FileNotFoundError(f'Directory or HDF5 file not found: {source!r}')


def _config_scan_root(source):
    """Directory used to look up ``Models/**/config_files`` next to a grid."""
    if os.path.isdir(source):
        return source
    return os.path.dirname(source) or source


def _scan_files(directory, recursive):
    """Return (source, files, axis_tokens, n_skipped, n_from_hdf5, phys_by_path).

    ``directory`` may be a folder of models or a single ``.hdf5`` file.
    Filenames that follow the encoded-token convention are used as-is (fast
    path).  Anything else is opened and tagged from HDF5 metadata.
    """
    source, paths = _collect_hdf5_paths(directory, recursive)

    files = {}
    phys_by_path = {}
    skipped = 0
    n_from_hdf5 = 0
    for path in paths:
        tokens = parse_filename(path)
        if tokens is None:
            parsed = parse_tokens_from_hdf5(path)
            if parsed is None:
                skipped += 1
                continue
            tokens, phys = parsed
            n_from_hdf5 += 1
            if phys:
                phys_by_path[path] = phys
        files[tokens] = path
    if not files:
        raise ValueError(
            'Found .hdf5 files but none had encoded <tag>_DD_MM_FF_ZZ_CC[_AA] '
            'names or readable grid parameters (protdens / cmass / '
            'radm_ini / metal / cosray).'
        )

    axis_tokens = {}
    for d, p in enumerate(PARAM_DEFS):
        axis_tokens[p['key']] = _sorted_axis_tokens(p['key'], {tok[d] for tok in files})
    return source, files, axis_tokens, skipped, n_from_hdf5, phys_by_path


def scan_directory(directory, recursive=False):
    """Scan ``directory`` for per-model HDF5 files and build the main grid."""

    source, files, axis_tokens, skipped, n_from_hdf5, phys_by_path = _scan_files(
        directory, recursive)
    field_map, species, heat_comp, cool_comp, cr_idx = \
        build_structure(next(iter(files.values())))

    state._profile_cache = {}
    _scalar_cache = {}
    state._heatcool_crir_cache.clear()
    state._col_dens_profile_cache.clear()
    state._probe_results = {}
    state._field_map = field_map
    state._heat_components = heat_comp
    state._cool_components = cool_comp
    state._cr_heat_idx = cr_idx
    state._model_config_summary = mc.scan_model_configs(_config_scan_root(source))
    state._grid = dict(
        directory=source,
        files=files,
        axis_tokens=axis_tokens,
        species=species,
        species_idx={s: i for i, s in enumerate(species)},
        n_files=len(files),
        n_skipped=skipped,
        n_from_hdf5=n_from_hdf5,
        phys_by_path=phys_by_path,
        simline_only=False,
        chem_only=False,
        has_hdf5=True,
    )
    configure_slice_planes(axis_tokens)
    _load_hdf5_simline()
    return state._grid


def _load_hdf5_simline():
    """Use intensities embedded in the main grid unless a .smli directory is loaded."""
    if state._simline and not state._simline.get('from_hdf5'):
        return
    state._smli_cache = {}
    state._simline = scan_simline_hdf5(state._grid.get('files'), state._grid.get('directory', ''))


def scan_overlay(directory, recursive=False):
    """Scan a second (e.g. attenuated) grid to be overplotted on the figures.

    Matching to the main grid is done on every axis *except* attenuation, so an
    attenuated counterpart (different AA tag) lines up with each main model.
    """
    source, files, axis_tokens, skipped, n_from_hdf5, phys_by_path = _scan_files(
        directory, recursive)
    # Index ignoring the attenuation token (last entry in PARAM order).
    by_non_atten = {}
    for tokens, path in files.items():
        by_non_atten.setdefault(tokens[:N_PARAMS - 1], path)
    state._overlay = dict(
        directory=source,
        files=files,
        by_non_atten=by_non_atten,
        axis_tokens=axis_tokens,
        n_files=len(files),
        n_skipped=skipped,
        n_from_hdf5=n_from_hdf5,
        phys_by_path=phys_by_path,
    )
    if not state._simline_overlay or state._simline_overlay.get('from_hdf5'):
        state._simline_overlay = scan_simline_hdf5(files, source, build_by_non_atten=True)
    return state._overlay


def clear_overlay():
    state._overlay = {}
    if state._simline_overlay.get('from_hdf5'):
        state._simline_overlay = {}


def scan_chem(directory, recursive=False):
    """Scan a chemistry (reaction-rate) grid directory."""
    source, files, axis_tokens, skipped, n_from_hdf5, phys_by_path = _scan_files(
        directory, recursive)
    species, labels = build_chem_structure(next(iter(files.values())))
    by_non_atten = {}
    for tokens, path in files.items():
        by_non_atten.setdefault(tokens[:N_PARAMS - 1], path)
    state._reaction_cache = {}
    clear_chem_overlay()
    state._chem = dict(
        directory=source,
        files=files,
        by_non_atten=by_non_atten,
        axis_tokens=axis_tokens,
        species=species,
        labels=labels,
        n_files=len(files),
        n_skipped=skipped,
        n_from_hdf5=n_from_hdf5,
        phys_by_path=phys_by_path,
    )
    return state._chem


def _build_chem_overlay_map(primary, overlay):
    """Map each primary chemistry token tuple to the best overlay HDF5 path."""
    if not primary or not overlay:
        return {}
    by_phys = {}
    for opath in set((overlay.get('files') or {}).values()):
        sig = _chem_phys_signature((overlay.get('phys_by_path') or {}).get(opath))
        if sig is not None:
            by_phys.setdefault(sig, []).append(opath)
    mapping = {}
    for ptok, ppath in (primary.get('files') or {}).items():
        path = _chem_path_for_store(overlay, ptok, allow_by_non_atten=True)
        psig = _chem_phys_signature((primary.get('phys_by_path') or {}).get(ppath))
        if psig is not None and psig in by_phys:
            candidates = [p for p in by_phys[psig] if not _same_data_path(p, ppath)]
            path = candidates[0] if candidates else by_phys[psig][0]
        mapping[tuple(ptok)] = path
    return mapping


def _refresh_chem_overlay_map():
    """Rebuild primary-token -> overlay-path map after chemistry loads."""
    if not state._chem or not state._chem_overlay:
        return
    state._chem_overlay['for_primary'] = _build_chem_overlay_map(state._chem, state._chem_overlay)


def clear_chem():
    state._chem = {}
    state._reaction_cache = {}
    clear_chem_overlay()


def scan_chem_overlay(directory, recursive=False):
    """Scan a second chemistry grid to be overplotted (e.g. attenuated models)."""
    source, files, axis_tokens, skipped, n_from_hdf5, phys_by_path = _scan_files(
        directory, recursive)
    species, labels = build_chem_structure(next(iter(files.values())))
    by_non_atten = {}
    for tokens, path in files.items():
        by_non_atten.setdefault(tokens[:N_PARAMS - 1], path)
    state._reaction_cache = {}
    state._chem_overlay = dict(
        directory=source,
        files=files,
        by_non_atten=by_non_atten,
        axis_tokens=axis_tokens,
        species=species,
        labels=labels,
        n_files=len(files),
        n_skipped=skipped,
        n_from_hdf5=n_from_hdf5,
        phys_by_path=phys_by_path,
        for_primary={},
    )
    _refresh_chem_overlay_map()
    return state._chem_overlay


def clear_chem_overlay():
    state._chem_overlay = {}
    state._reaction_cache = {}


def scan_simline(directory, recursive=False):
    """Scan a SIMLINE output directory for per-model ``.smli`` intensity files."""
    state._smli_cache = {}
    state._simline = _scan_simline_directory(directory, recursive, build_by_non_atten=True)
    return state._simline


def scan_simline_overlay(directory, recursive=False):
    """Scan an attenuated SIMLINE directory (matched to the main grid on non-atten axes)."""
    state._smli_cache = {}
    state._simline_overlay = _scan_simline_directory(directory, recursive, build_by_non_atten=True)
    return state._simline_overlay


def _prefer_smli_path(existing, candidate):
    """Prefer ``.smli`` over ``.smlc`` for the same model / species / idef key.

    ``jtemp`` / ``jerg`` / ``tau`` select intensity units via the filename prefix;
    when both extensions exist for one model, always keep the ``.smli`` table.
    """
    if not existing:
        return candidate
    cand_smli = candidate.lower().endswith('.smli')
    exist_smli = existing.lower().endswith('.smli')
    if cand_smli and not exist_smli:
        return candidate
    if exist_smli and not cand_smli:
        return existing
    return candidate


def _scan_simline_directory(directory, recursive, build_by_non_atten=False):
    directory = os.path.expanduser((directory or '').strip())
    if not directory or not os.path.isdir(directory):
        raise FileNotFoundError(f'Directory not found: {directory!r}')

    pattern_smli = os.path.join(directory, '**', '*.smli') if recursive \
        else os.path.join(directory, '*.smli')
    pattern_smlc = os.path.join(directory, '**', '*.smlc') if recursive \
        else os.path.join(directory, '*.smlc')
    paths = sorted(set(glob.glob(pattern_smli, recursive=recursive))
                 | set(glob.glob(pattern_smlc, recursive=recursive)))
    if not paths:
        raise FileNotFoundError(f'No .smli / .smlc files found in {directory!r}')

    files = {}
    by_non_atten = {}
    skipped = 0
    species_set = set()
    transitions = {}
    transition_paths = {}
    filename_token_count = None
    for path in paths:
        parsed = parse_smli_filename(path)
        if parsed is None:
            skipped += 1
            continue
        idef, _full, file_key, species = parsed
        if filename_token_count is None:
            filename_token_count = len(file_key)
        key = (file_key, species, idef)
        chosen = _prefer_smli_path(files.get(key), path)
        files[key] = chosen
        if build_by_non_atten:
            bn_key = (file_key[:N_PARAMS - 1], species, idef)
            by_non_atten[bn_key] = _prefer_smli_path(by_non_atten.get(bn_key), path)
        species_set.add(species)
        tkey = (species, idef)
        prev_tpath = transition_paths.get(tkey)
        chosen_tpath = _prefer_smli_path(prev_tpath, path)
        if chosen_tpath != prev_tpath:
            transition_paths[tkey] = chosen_tpath
            transitions[tkey] = _transition_option_rows(read_smli_file(chosen_tpath))

    if not files:
        raise ValueError('Found .smli / .smlc files but none matched the expected '
                         'jtemp_/jerg_/tau_<tag>_DD_MM_FF_[ZZ]_<species> naming convention.')

    out = dict(
        directory=directory,
        files=files,
        filename_token_count=filename_token_count or gn.N_GRID_PARAMS,
        species=sorted(species_set),
        transitions=transitions,
        n_files=len(files),
        n_skipped=skipped,
    )
    pv_index, pv_transitions, pv_tau_index, pv_tau_transitions = ss.scan_pv_index(
        directory, recursive=recursive)
    out['pv_index'] = pv_index
    out['pv_transitions'] = pv_transitions
    out['pv_tau_index'] = pv_tau_index
    out['pv_tau_transitions'] = pv_tau_transitions
    out['n_pv_files'] = len(pv_index) + len(pv_tau_index)
    if build_by_non_atten:
        out['by_non_atten'] = by_non_atten
    return out


def scan_simline_hdf5(files, directory='', build_by_non_atten=False):
    """SIMLINE store backed by the ``SIMLINE output`` group of grid HDF5 files.

    Same shape as ``_scan_simline_directory``, so every intensity view works
    unchanged.  Species / transitions come from one sample file (like
    ``build_structure``); per-model rows are read lazily by ``read_smli_file``.
    Returns ``{}`` when the files carry no intensities.
    """
    if not files:
        return {}
    sample = next(iter(files.values()))
    groups, idefs, angles, angle = {}, tuple(_HDF5_SIMLINE_COLUMNS), (), None
    try:
        with h5py.File(sample, 'r') as hf:
            if _HDF5_SIMLINE_GROUP in hf:
                for grp, g in hf[_HDF5_SIMLINE_GROUP].items():
                    if 'Integrated intensities' in g:
                        groups[grp] = _dec(g.attrs.get('species', grp))
    except OSError:
        return {}
    if not groups:
        angles, lines = _meudon_line_columns(sample)
        if lines:
            angle = state._hdf5_line_angle if state._hdf5_line_angle in angles else angles[0]
            groups = {f'A{angle}/{sp}': sp for sp in lines}
            idefs = ('jtemp', 'jerg')  # no optical depths in Meudon output
    if not groups:
        return {}

    out_files, by_non_atten, transitions = {}, {}, {}
    for grp, species in groups.items():
        for idef in idefs:
            transitions[(species, idef)] = _transition_option_rows(
                read_smli_file(f'{sample}::{grp}::{idef}'))
            for tokens, path in files.items():
                key = f'{path}::{grp}::{idef}'
                out_files[(tuple(tokens), species, idef)] = key
                if build_by_non_atten:
                    by_non_atten.setdefault((tuple(tokens)[:N_PARAMS - 1], species, idef), key)

    out = dict(
        directory=directory or os.path.dirname(sample),
        files=out_files,
        filename_token_count=gn.N_GRID_PARAMS,
        species=sorted(set(groups.values())),
        transitions=transitions,
        n_files=len(files),
        n_skipped=0,
        pv_index={}, pv_transitions={}, pv_tau_index={}, pv_tau_transitions={},
        n_pv_files=0,
        from_hdf5=True,
        idefs=idefs,
        angles=angles,
        angle=angle,
    )
    if build_by_non_atten:
        out['by_non_atten'] = by_non_atten
    return out


def clear_simline():
    state._simline = {}
    state._smli_cache = {}


def clear_simline_overlay():
    state._simline_overlay = {}
    state._smli_cache = {}


def bootstrap_grid_from_chem():
    """When no HDF5 grid is loaded, build a virtual parameter index from chemistry.

    Same pattern as ``bootstrap_grid_from_simline``: ``_grid`` holds only
    ``axis_tokens`` for the sliders; chemistry HDF5 paths live in ``_chem``.
    Overlay chemistry stays in ``_chem_overlay`` (matched like HDF5 overlays).
    """
    if not state._chem or not state._chem.get('files'):
        return False
    if _grid_has_hdf5():
        return False
    if state._grid and not state._grid.get('chem_only'):
        return False

    axis_tokens = order_axis_tokens_physically(dict(state._chem['axis_tokens']))
    species = list(state._chem.get('species', []))
    state._grid = dict(
        directory=state._chem['directory'],
        files={},
        axis_tokens=axis_tokens,
        species=species,
        species_idx={s: i for i, s in enumerate(species)},
        n_files=len(state._chem['files']),
        n_skipped=state._chem.get('n_skipped', 0),
        n_from_hdf5=state._chem.get('n_from_hdf5', 0),
        phys_by_path=dict(state._chem.get('phys_by_path') or {}),
        chem_only=True,
        simline_only=False,
        has_hdf5=False,
    )
    configure_slice_planes(axis_tokens)
    return True


def clear_chem_only_grid():
    """Drop the virtual parameter index bootstrapped from chemistry only."""
    if state._grid and state._grid.get('chem_only') and not _grid_has_hdf5():
        state._grid = {}
        state._SLICE_PLANES_ACTIVE = None


def bootstrap_grid_from_simline():
    """When no HDF5 grid is loaded, build parameter axes from SIMLINE filenames."""
    if not state._simline or not state._simline.get('files'):
        return False
    if _grid_has_hdf5() or state._grid:
        return False

    token_tuples = sorted({
        gn.expand_partial_tokens(key[0])
        for key in state._simline['files']
        if gn.expand_partial_tokens(key[0]) is not None
    })
    axis_tokens = order_axis_tokens_physically(gn.axis_tokens_from_tuples(token_tuples))
    token_cores = {}
    for key, path in state._simline['files'].items():
        full = gn.expand_partial_tokens(key[0])
        if full and full not in token_cores:
            core = gn.model_core_from_simline_path(path)
            if core:
                token_cores[full] = core

    species = list(state._simline.get('species', []))
    state._grid = dict(
        directory=state._simline['directory'],
        files={},
        axis_tokens=axis_tokens,
        species=species,
        species_idx={s: i for i, s in enumerate(species)},
        n_files=len(token_tuples),
        n_skipped=state._simline.get('n_skipped', 0),
        n_from_hdf5=0,
        phys_by_path={},
        simline_only=True,
        chem_only=False,
        has_hdf5=False,
        token_cores=token_cores,
        filename_token_count=state._simline.get('filename_token_count', gn.N_GRID_PARAMS),
    )
    configure_slice_planes(axis_tokens)
    return True


def clear_simline_only_grid():
    """Drop the virtual parameter index bootstrapped from SIMLINE only."""
    if state._grid and state._grid.get('simline_only') and not _grid_has_hdf5():
        state._grid = {}
        state._SLICE_PLANES_ACTIVE = None


def clear_main_grid():
    """Clear the main HDF5 / virtual grid and related caches."""
    state._grid = {}
    state._field_map = {}
    state._profile_cache = {}
    state._scalar_cache = {}
    state._heat_components = []
    state._cool_components = []
    state._cr_heat_idx = None
    state._model_config_summary = None
    state._SLICE_PLANES_ACTIVE = None
    state._probe_results = {}


def run_map_fit_job(fit_lines, fit_maps, fit_errors, nh_map, output_dir, idef,
                    target_nz, target_ny, target_nx, method,
                    chi2_i, chi2_j, create_ratios, create_model_ratios,
                    chi2_analysis, uncertainty_maps, atten_refit=False,
                    fit_method='chi2'):
    """Build 3-D intensity cubes and run KoSens3D map fit.

    Progress goes to ``_fit_progress`` (Map fit progress bar): model cubes, then the
    pixel fit, and the same again for the attenuated refit.

    ``fit_method``: ``'chi2'`` (minimum cell) or ``'bayes'`` (grid posterior,
    docs/map_fit_method.md); Bayesian FITS get a ``_bayes`` prefix so both coexist.

    ``fit_lines`` / ``fit_maps`` / ``fit_errors`` are the Map-fit rows. With an
    ``nh_map`` the observed maps are divided by N_H and every model intensity by
    its own clump N_H (KoSens ``column_density_map`` + ``correction_col_dens``).
    """
    if not state._grid:
        raise RuntimeError('Load a main grid directory on the Load tab first.')
    if not state._simline:
        raise RuntimeError('Load line intensities on the Load tab first.')

    maps, errors, nh = gf.collect_fit_inputs(fit_lines, fit_maps, fit_errors, nh_map)
    if not maps:
        raise ValueError('Add at least one line with its observed FITS map.')
    idef = idef or SIMLINE_DEFAULT_IDEF
    line_names = [k for k in maps if not gf.is_ratio_name(k)]
    if not line_names:
        raise ValueError('Need at least one individual line (not a ratio).')

    column_nh = None
    if nh is not None:
        if not _grid_has_hdf5():
            raise ValueError('The N_H correction reads each model\'s cd_h, cd_h2, cd_hp from the '
                             'model HDF5 files: load the pdrgrid_hdf5 directory as the main '
                             'grid on the Load tab (line intensities alone carry no columns).')
        missing = [k for k in ('cd_h', 'cd_h2') if k not in state._field_map]
        if missing:
            raise ValueError(f'Main-grid HDF5 has no {", ".join(missing)} in '
                             '"Integrated quantities/Column densities".')
        # N_H counts all H nuclei, so it depends only on the density structure and is
        # the same in the attenuated overlay grid: the main-grid value serves both fits.
        nh_cache = {}

        def column_nh(tokens):
            path = state._grid['files'].get(tuple(tokens))
            if path not in nh_cache:
                nh_cache[path] = clump_column_nh(path) if path else np.nan
            return nh_cache[path]

    ref_path = maps[line_names[0]]
    fits_header = gf.read_fits_header(ref_path)

    shape = (
        _parse_interp_resolution(target_nz, gf.DEFAULT_TARGET_SHAPE_3D[0]),
        _parse_interp_resolution(target_ny, gf.DEFAULT_TARGET_SHAPE_3D[1]),
        _parse_interp_resolution(target_nx, gf.DEFAULT_TARGET_SHAPE_3D[2]),
    )
    two_fits = bool(atten_refit and state._simline_overlay)
    # Share of the bar per stage: model cubes 30 %, pixel fit 70 % of each fit.
    span = 0.475 if two_fits else 0.95

    def _stage(lo, hi, label):
        return lambda f, m: _probe_report(lo + (hi - lo) * f, f'{label}{m}',
                                          state=state._fit_progress)

    grids_3d = gf.build_grids_3d_dict(
        state._grid['axis_tokens'],
        _grid_decode_param,
        _grid_param_logscale,
        get_smli_intensity,
        state._simline,
        idef,
        line_names=line_names,
        target_shape=shape,
        method=method or DEFAULT_INTERP_METHOD,
        column_nh=column_nh,
        progress=_stage(0.0, 0.3 * span, ''),
    )

    out_dir = os.path.expanduser((output_dir or '').strip()) or os.path.join(
        os.getcwd(), 'map_fit_output')
    chi2_pixel = None
    if chi2_i is not None and chi2_j is not None:
        try:
            chi2_pixel = (int(chi2_i), int(chi2_j))
        except (TypeError, ValueError):
            chi2_pixel = None

    axis_cfg = grids_3d.get('_fit_axis_config') or gf.fit_axis_config(state._grid['axis_tokens'])

    state._fit_results = gf.run_map_fit(
        observed_fits_files=maps,
        obs_errors=errors,
        grid_dicts_3d=grids_3d,
        output_dir=out_dir,
        target_units=gf.target_units_for_idef(idef),
        chi2_pixel=chi2_pixel,
        create_ratios=bool(create_ratios and 'ratios' in create_ratios),
        create_model_ratios=bool(create_model_ratios and 'model_ratios' in create_model_ratios),
        create_chi2_analysis=bool(chi2_analysis and 'chi2' in chi2_analysis),
        create_uncertainty_maps=bool(uncertainty_maps and 'unc' in uncertainty_maps),
        axis_config=axis_cfg,
        column_density_map=nh,
        output_prefix='fitted_bayes' if fit_method == 'bayes' else 'fitted',
        fit_method=fit_method,
        progress=_stage(0.3 * span, span, ''),
    )
    if atten_refit and state._simline_overlay:
        # KoSens ``fit_fits_maps_to_grids_3d(grid_dicts_3d_atten=…)``: refit with the
        # attenuated grids; Δ = log10(z_atten / z_const) per pixel.
        grids_att = gf.build_grids_3d_dict(
            state._grid['axis_tokens'], _grid_decode_param, _grid_param_logscale,
            lambda tokens, sp, idf, ti: get_smli_intensity(tokens, sp, idf, ti, overlay=True),
            state._simline, idef, line_names=line_names, target_shape=shape,
            method=method or DEFAULT_INTERP_METHOD, column_nh=column_nh,
            progress=_stage(span, 1.3 * span, 'Attenuated grid: '))
        att = gf.run_map_fit(
            observed_fits_files=maps, obs_errors=errors, grid_dicts_3d=grids_att,
            output_dir=out_dir, target_units=gf.target_units_for_idef(idef),
            create_ratios=bool(create_ratios and 'ratios' in create_ratios),
            create_model_ratios=bool(create_model_ratios and 'model_ratios' in create_model_ratios),
            create_chi2_analysis=False, axis_config=axis_cfg,
            output_prefix='fitted_atten_bayes' if fit_method == 'bayes' else 'fitted_atten',
            column_density_map=nh, fit_method=fit_method,
            progress=_stage(1.3 * span, 2 * span, 'Attenuated grid: '))
        shift = gf.attenuation_shift_map(state._fit_results['z_param_map'], att['z_param_map'])
        state._fit_results['atten_fit'] = att
        state._fit_results['atten_shift_map'] = shift
        state._fit_results['atten_shift_fits_path'] = gf.write_map_fits(
            os.path.join(out_dir, f"fitted_{axis_cfg['axis_z']}_atten_shift_dex.fits"),
            shift, fits_header)
    state._fit_results['output_dir'] = out_dir
    state._fit_results['grid_shape'] = shape
    state._fit_results['lines_fitted'] = line_names
    state._fit_results['column_density_corrected'] = nh is not None
    state._fit_results['fits_header'] = fits_header
    state._fit_results['reference_fits_path'] = ref_path
    state._fit_results['fit_axes_label'] = (
        f"{axis_cfg['axis_x']} × {axis_cfg['axis_y']} × {axis_cfg['axis_z']}"
    )
    return state._fit_results
