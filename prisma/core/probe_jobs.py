"""CRIR probe-ranking and attenuation-impact background jobs."""
import numpy as np
import h5py

from prisma.core import grid_fit as gf
from prisma.core import grid_interp as gi
from prisma.core import grid_naming as gn
from prisma.core import map_fit_extras as mfe
from prisma.core import probe_ranking as pr
from prisma.core import atten_compare as ac
from prisma import state
from prisma.constants import _PARAM_IDX, SIMLINE_DEFAULT_IDEF
from prisma.core.grid_access import _grid_has_hdf5, get_smli_intensity
from prisma.core.profiles import get_model
from prisma.core.parallel_load import preload_models
from prisma.core.labels import _physical_param_value
from prisma.core.grid_stats import _integrated_x_for_species, _total_column_density_from_hf
from prisma.core.slice_grids import (
    _as_str_list, _LINEAR_INTERP_QUANTITIES, _middle_token, _overlay_path_for_tokens,
    _parse_optional_float, _sort_probe_axis, _token_list_from_sliders, get_grid_scalar
)


def _probe_axis_tokens(key):
    toks = list((state._grid.get('axis_tokens') or {}).get(key) or [])
    if toks:
        return toks
    return [_middle_token(key)] if state._grid else []


def _probe_full_tokens(base_tokens, *, density=None, fuv=None, crir=None):
    tokens = list(base_tokens)
    if density is not None:
        tokens[_PARAM_IDX['density']] = density
    if fuv is not None:
        tokens[_PARAM_IDX['fuv']] = fuv
    if crir is not None:
        tokens[_PARAM_IDX['crir']] = crir
    return tuple(tokens)


def _build_probe_index(slider_values):
    """Native (nz, ny, nx) index over density × FUV × CRIR at fixed other axes."""
    if not state._grid:
        raise RuntimeError('Load a grid on the Load tab first.')
    crir_toks = _probe_axis_tokens('crir')
    if len(crir_toks) < 2:
        raise ValueError(
            'Probe ranking needs a varying CRIR axis (ζ must take more than '
            'one value in the loaded grid).'
        )
    dens_toks = _probe_axis_tokens('density')
    fuv_toks = _probe_axis_tokens('fuv')
    base = _token_list_from_sliders(slider_values)

    nx, ny, nz = len(dens_toks), len(fuv_toks), len(crir_toks)
    tok_to_ijk = {}
    for iz, zt in enumerate(crir_toks):
        for iy, yt in enumerate(fuv_toks):
            for ix, xt in enumerate(dens_toks):
                tokens = _probe_full_tokens(base, density=xt, fuv=yt, crir=zt)
                tok_to_ijk[tokens] = (iz, iy, ix)

    x_phys = np.array([_physical_param_value('density', t) for t in dens_toks], dtype=float)
    y_phys = np.array([_physical_param_value('fuv', t) for t in fuv_toks], dtype=float)
    z_phys = np.array([_physical_param_value('crir', t) for t in crir_toks], dtype=float)
    x_phys, x_ord = _sort_probe_axis(x_phys, True)
    y_phys, y_ord = _sort_probe_axis(y_phys, True)
    z_phys, z_ord = _sort_probe_axis(z_phys, True)
    return tok_to_ijk, (nz, ny, nx), (x_phys, y_phys, z_phys), (x_ord, y_ord, z_ord)


def _probe_pack_cubes(cubes, shape_xyz, phys, orders):
    """Sort cubes onto increasing physical axes and attach meshgrids."""
    nz, ny, nx = shape_xyz
    x_phys, y_phys, z_phys = phys
    x_ord, y_ord, z_ord = orders
    z_mesh, y_mesh, x_mesh = np.meshgrid(z_phys, y_phys, x_phys, indexing='ij')
    out = {}
    for name, cube in cubes.items():
        grid = np.asarray(cube, dtype=float)
        if grid.shape == (nz, ny, nx):
            grid = grid[np.ix_(z_ord, y_ord, x_ord)]
        out[name] = {
            'grid': grid,
            gn.PARAM_MESH_KEYS['density']: x_mesh,
            gn.PARAM_MESH_KEYS['fuv']: y_mesh,
            gn.PARAM_MESH_KEYS['crir']: z_mesh,
        }
    return out


def _probe_report(frac, message, *, error=None, store=None):
    store = state._probe_progress if store is None else store
    with state._probe_job_lock:
        store['frac'] = float(min(1.0, max(0.0, frac)))
        store['message'] = str(message or '')
        if error is not None:
            store['error'] = str(error)


def _probe_snapshot(store=None):
    store = state._probe_progress if store is None else store
    with state._probe_job_lock:
        return dict(store)


def _copy_probe_grids(grids):
    """Deep-copy species cubes so interpolation does not overwrite the native grid."""
    out = {}
    for name, gdata in grids.items():
        if not isinstance(gdata, dict) or 'grid' not in gdata:
            continue
        out[name] = {
            k: (np.array(v, copy=True) if isinstance(v, np.ndarray) else v)
            for k, v in gdata.items()
        }
    return out


def _build_probe_grids_3d(
    quantity, tracers, slider_values, idef, progress=None, interp_target_shape=None,
    return_native=False, overlay=False,
):
    """Native (optionally KoSens-resampled) 3-D cubes for probe ranking.

    ``overlay=True`` reads the same models from the overlay (attenuated) grid.
    """
    def _p(frac, msg):
        if callable(progress):
            progress(frac, msg)

    def _hdf5_path(tokens):
        return _overlay_path_for_tokens(tokens) if overlay else state._grid['files'].get(tokens)

    if overlay and quantity != 'intensity' and not state._overlay:
        raise RuntimeError('Load the attenuated grid as the overlay grid on the Load tab.')

    tok_to_ijk, shape, phys, orders = _build_probe_index(slider_values)
    nz, ny, nx = shape
    tracers = [t for t in tracers if t and '/' not in t]
    if not tracers:
        raise ValueError('Select at least one tracer (not a ratio).')

    cubes = {sp: np.full((nz, ny, nx), np.nan, dtype=float) for sp in tracers}
    n_models = max(1, len(tok_to_ijk))
    step = max(1, n_models // 40)

    if quantity == 'intensity':
        if not state._simline:
            raise RuntimeError('Load line intensities to rank line intensities.')
        if overlay and not state._simline_overlay:
            raise RuntimeError('Load the attenuated line-intensity directory as the line-intensity overlay '
                               'on the Load tab.')
        lookup = gf.simline_line_lookup(state._simline, idef or SIMLINE_DEFAULT_IDEF)
        missing = [n for n in tracers if n not in lookup]
        if missing:
            raise ValueError(
                f'No line transition for: {missing}. '
                'Pick spectroscopic line keys such as CO(1-0).'
            )
        n_work = max(1, len(tracers) * n_models)
        done = 0
        for name in tracers:
            species, tidx = lookup[name]
            for tokens, (iz, iy, ix) in tok_to_ijk.items():
                cubes[name][iz, iy, ix] = get_smli_intensity(
                    tokens, species, idef, tidx, overlay=overlay)
                done += 1
                if done % step == 0 or done == n_work:
                    _p(0.06 + 0.70 * done / n_work,
                       f'Reading intensities ({done}/{n_work})…')
    elif quantity == 'column_density':
        if not _grid_has_hdf5():
            raise RuntimeError('Load an HDF5 model grid to rank column densities.')
        for k, (tokens, (iz, iy, ix)) in enumerate(tok_to_ijk.items(), 1):
            path = _hdf5_path(tokens)
            if path:
                try:
                    with h5py.File(path, 'r') as hf:
                        for sp in tracers:
                            cubes[sp][iz, iy, ix] = _total_column_density_from_hf(hf, sp)
                except OSError:
                    pass
            if k % step == 0 or k == n_models:
                _p(0.06 + 0.70 * k / n_models,
                   f'Reading column densities ({k}/{n_models})…')
    elif quantity in ('atten_mass_frac', 'clump_column_N_H'):
        for k, (tokens, (iz, iy, ix)) in enumerate(tok_to_ijk.items(), 1):
            path = _hdf5_path(tokens)
            if path:
                value = get_grid_scalar(path, quantity)
                for sp in tracers:
                    cubes[sp][iz, iy, ix] = value
            if k % step == 0 or k == n_models:
                _p(0.06 + 0.70 * k / n_models, f'Reading {quantity} ({k}/{n_models})…')
    else:
        if not _grid_has_hdf5():
            raise RuntimeError(
                'Load an HDF5 model grid to rank clump-integrated abundances.')
        preload_models(_hdf5_path(t) for t in tok_to_ijk)
        for k, (tokens, (iz, iy, ix)) in enumerate(tok_to_ijk.items(), 1):
            path = _hdf5_path(tokens)
            if path:
                model = get_model(path)
                xs = _integrated_x_for_species(model, tracers)
                for sp in tracers:
                    cubes[sp][iz, iy, ix] = xs.get(sp, np.nan)
            if k % step == 0 or k == n_models:
                _p(0.06 + 0.70 * k / n_models,
                   f'Reading models ({k}/{n_models})…')

    _p(0.78, 'Packing 3-D cubes…')
    grids = _probe_pack_cubes(cubes, shape, phys, orders)
    grids_native = _copy_probe_grids(grids)

    # Optional: KoSens-style resampling so probe results match KoSens notebook
    # heatmaps when users pick the same interpolation size.
    if interp_target_shape is not None:
        if (not isinstance(interp_target_shape, (tuple, list))
                or len(interp_target_shape) != 3):
            raise ValueError(
                f'interp_target_shape must be (z,y,x), got {interp_target_shape!r}',
            )
        tz, ty, tx = (
            int(interp_target_shape[0]),
            int(interp_target_shape[1]),
            int(interp_target_shape[2]),
        )
        if tz < 2 or ty < 2 or tx < 2:
            raise ValueError(
                f'interp_target_shape values must be >= 2, got {interp_target_shape!r}',
            )

        if (tz, ty, tx) != (nz, ny, nx):
            x_phys, y_phys, z_phys = phys
            _p(0.82, 'Resampling 3-D cubes…')
            tracers_len = max(1, len(tracers))
            for i_sp, sp in enumerate(tracers, 1):
                if callable(progress):
                    _p(0.82 + 0.16 * i_sp / tracers_len,
                       f'Resampling {sp} ({i_sp}/{tracers_len})…')

                native = np.asarray(grids[sp]['grid'], dtype=float)
                grid_out, final_x, final_y, final_z = gi.resample_grid_3d_kosens(
                    native,
                    x_phys=x_phys,
                    y_phys=y_phys,
                    z_phys=z_phys,
                    target_shape=(tz, ty, tx),
                    interpolation_method='linear',
                    smoothing_order=2,
                    clip_to_bounds=False,
                    log_values=quantity not in _LINEAR_INTERP_QUANTITIES,
                )

                z_mesh, y_mesh, x_mesh = np.meshgrid(
                    final_z, final_y, final_x, indexing='ij',
                )
                grids[sp]['grid'] = grid_out
                grids[sp][gn.PARAM_MESH_KEYS['density']] = x_mesh
                grids[sp][gn.PARAM_MESH_KEYS['fuv']] = y_mesh
                grids[sp][gn.PARAM_MESH_KEYS['crir']] = z_mesh

    if return_native:
        return grids, grids_native
    return grids


def _probe_ratio_pairs(quantity, tracers):
    names = [t for t in tracers if t and '/' not in str(t)]
    if len(names) < 2:
        return []
    if quantity == 'intensity':
        return mfe.transition_ratio_pairs(names)
    return mfe.abundance_ratio_pairs(names)


def run_probe_ranking_job(
    quantity, tracers, include_ratios, slider_values, idef,
    plateau_factor, min_abundance, min_points, min_span, var_cap,
    good_score, regime_edges_text, progress=None, interp_target_shape=None,
):
    """Build 3-D cubes (optionally KoSens-resampled) and compute probe ranking."""
    quantity = quantity or 'rel_abund'
    tracers = _as_str_list(tracers)
    idef = idef or SIMLINE_DEFAULT_IDEF
    if callable(progress):
        progress(0.02, 'Indexing the n × G₀ × ζ cube…')
    grids, grids_native = _build_probe_grids_3d(
        quantity,
        tracers,
        slider_values,
        idef,
        progress=progress,
        interp_target_shape=interp_target_shape,
        return_native=True,
    )
    if include_ratios:
        if callable(progress):
            progress(0.79, 'Adding ratio grids…')
        pairs = _probe_ratio_pairs(quantity, tracers)
        pr.add_ratio_grids(grids, pairs)
        pr.add_ratio_grids(grids_native, pairs)

    try:
        plateau_slope = float(np.log10(float(plateau_factor)))
    except (TypeError, ValueError):
        plateau_slope = pr.DEFAULT_PLATEAU_SLOPE
    try:
        r_cap = float(np.log10(float(var_cap))) if var_cap not in (None, '') else pr.DEFAULT_VARIATION_R_CAP
    except (TypeError, ValueError):
        r_cap = pr.DEFAULT_VARIATION_R_CAP
    try:
        min_ab = float(min_abundance)
    except (TypeError, ValueError):
        min_ab = pr.DEFAULT_MIN_ABUNDANCE
    try:
        n_pts = int(min_points)
    except (TypeError, ValueError):
        n_pts = pr.DEFAULT_MIN_POINTS
    try:
        min_log_span = float(min_span)
    except (TypeError, ValueError):
        min_log_span = pr.DEFAULT_MIN_LOG_CRIR_SPAN
    try:
        good = float(good_score)
    except (TypeError, ValueError):
        good = pr.DEFAULT_GOOD_SCORE_THRESHOLD

    def _score_progress(frac, msg):
        if callable(progress):
            progress(0.80 + 0.18 * float(frac or 0.0), msg)

    ranking = pr.compute_probe_ranking(
        grids,
        species_list=None,
        include_ratios=bool(include_ratios),
        crir_regimes=pr.parse_regime_edges(regime_edges_text),
        min_abundance=min_ab,
        min_points=max(2, n_pts),
        min_log_crir_span=min_log_span,
        plateau_slope=plateau_slope,
        variation_r_cap=r_cap,
        good_score_threshold=good,
        progress=_score_progress,
    )
    ranking['quantity'] = quantity
    ranking['idef'] = idef
    state._probe_results = {
        'ranking': ranking,
        'grids': grids,
        'grids_native': grids_native,
    }
    if callable(progress):
        progress(1.0, 'Done')
    return ranking


def _run_probe_ranking_worker(kwargs):
    try:
        _probe_report(0.01, 'Starting…')
        run_probe_ranking_job(progress=_probe_report, **kwargs)
        with state._probe_job_lock:
            state._probe_progress['running'] = False
            state._probe_progress['error'] = None
            state._probe_progress['frac'] = 1.0
            state._probe_progress['message'] = 'Done'
            state._probe_progress['token'] += 1
    except Exception as exc:
        _probe_report(_probe_snapshot().get('frac', 0.0), f'Failed: {exc}', error=exc)
        with state._probe_job_lock:
            state._probe_progress['running'] = False
            state._probe_progress['token'] += 1


def _atten_report(frac, message, *, error=None):
    _probe_report(frac, message, error=error, store=state._atten_progress)


def run_atten_impact_job(quantity, tracers, include_ratios, slider_values, idef, mode,
                         density, interp_n, scan_direction, match_rtol, obs_limit,
                         progress=None):
    """Reference + attenuated cubes and the per-cell shift table (the slow part).

    Thresholds are *not* applied here: they act on the cached pixel table in
    ``render_atten_impact``, so changing a gate never re-runs the shift search.
    """
    quantity = quantity or 'rel_abund'
    tracers = _as_str_list(tracers)
    idef = idef or SIMLINE_DEFAULT_IDEF
    p = progress if callable(progress) else (lambda f, m: None)
    n_dens = len(_probe_axis_tokens('density'))
    # KoSens resampling, (ζ, χ, n_H): the 3-D workflow resamples all three axes to one
    # cube (target_shape = (n, n, n)); a single slice keeps the native densities.
    n_res = max(int(interp_n), 2) if interp_n else None
    shape = ((n_res, n_res, n_res if mode == '3d' else n_dens)
             if n_res and n_dens >= 2 else None)
    # KoSens native_slopes: D reads the slopes of the models themselves, Δ the resampled cube.
    want_native = mode == '3d' and shape is not None

    def _cubes(qty, names, **kw):
        """(resampled, native) grids; native is None unless it is a separate grid."""
        out = _build_probe_grids_3d(qty, names, slider_values, idef, interp_target_shape=shape,
                                    return_native=want_native, **kw)
        return out if want_native else (out, None)

    cubes = []
    for k, (overlay, name) in enumerate(((False, 'reference'), (True, 'attenuated'))):
        lo = 0.02 + 0.24 * k
        cubes.append(_cubes(
            quantity, tracers, overlay=overlay,
            progress=lambda f, m, lo=lo, name=name: p(lo + 0.24 * f, f'{name} grid: {m}')))
    (ref, ref_native), (att, att_native) = cubes
    if include_ratios:
        pairs = _probe_ratio_pairs(quantity, tracers)
        for grids in (ref, att, ref_native, att_native):
            if grids is not None:
                pr.add_ratio_grids(grids, pairs)
    missing = [s for s in ref if not np.isfinite(np.asarray(att[s]['grid'], float)).any()]
    if len(missing) == len(ref):
        raise RuntimeError('No attenuated model matched the reference grid — check that the '
                           'overlay directory is the attenuated twin of the main grid.')
    densities = ac.cube_densities(next(iter(ref.values())))
    # CR-attenuated mass fraction of the attenuated models (needs their HDF5 grid).
    f_att = nh_cube = f_att_native = nh_native = None
    if state._overlay:
        f_att, f_att_native = (None if g is None else g['f_att'] for g in _cubes(
            'atten_mass_frac', ['f_att'], overlay=True,
            progress=lambda f, m: p(0.48 + 0.01 * f, m)))
        # Clump column N_H per cell (KoSens ``log_N_H``): shown with the box medians.
        try:
            nh_cube, nh_native = (None if g is None else g['N_H'] for g in _cubes(
                'clump_column_N_H', ['N_H'], overlay=True,
                progress=lambda f, m: p(0.49 + 0.01 * f, m)))
        except Exception:
            nh_cube = nh_native = None
    idx = None
    if mode == 'single':
        target = _parse_optional_float(density) or float(np.median(densities))
        idx = [int(np.argmin(np.abs(np.log10(densities) - np.log10(target))))]
    pixels = ac.collect_pixels(
        ref, att, density_indices=idx, match_rtol=match_rtol, scan_direction=scan_direction,
        obs_limit=obs_limit if quantity == 'intensity' else None, f_att_cube=f_att,
        nh_cube=nh_cube, progress=lambda f, m: p(0.5 + (0.39 if want_native else 0.49) * f, m))
    if pixels is None or not len(pixels):
        raise RuntimeError('The shift search produced no cells.')
    native = None
    if want_native:
        native = {'ref_cubes': ref_native, 'pixels': ac.collect_pixels(
            ref_native, att_native, match_rtol=match_rtol, scan_direction=scan_direction,
            obs_limit=obs_limit if quantity == 'intensity' else None, f_att_cube=f_att_native,
            nh_cube=nh_native, progress=lambda f, m: p(0.89 + 0.1 * f, f'Native grid: {m}'))}
    state._atten_results = {
        'pixels': pixels, 'quantity': quantity, 'idef': idef, 'mode': mode,
        'ref_cubes': ref, 'native': native,
        'densities': densities, 'missing_overlay': missing, 'workflow': None,
        'scan_direction': scan_direction, 'interp': shape,
    }
    p(1.0, 'Done')


def _run_atten_impact_worker(kwargs):
    try:
        _atten_report(0.01, 'Starting…')
        run_atten_impact_job(progress=_atten_report, **kwargs)
        with state._probe_job_lock:
            state._atten_progress.update(running=False, error=None, frac=1.0, message='Done')
            state._atten_progress['token'] += 1
    except Exception as exc:
        _atten_report(_probe_snapshot(state._atten_progress).get('frac', 0.0), f'Failed: {exc}',
                      error=exc)
        with state._probe_job_lock:
            state._atten_progress['running'] = False
            state._atten_progress['token'] += 1


def _probe_float_list(value):
    """Dropdown values as floats; empty / unset → None (use ranking defaults)."""
    out = []
    for v in _as_str_list(value):
        try:
            out.append(float(v))
        except (TypeError, ValueError):
            continue
    return out or None


def _probe_heatmap_default_species(ranking, n=None, *, regime=None):
    """KoSens3D default: tracers in Q1 (green) of the median-score ranking."""
    green = pr.species_in_quartile(ranking, 'green', regime=regime)
    if n is not None:
        green = green[:n]
    if green:
        return green
    species = ranking.get('species_list') or []
    summary = ranking.get('summary') or []
    ranked = []
    seen = set()
    for row in sorted(summary, key=lambda r: -(r.get('Median_Probe_Score') or -1)):
        sp = row.get('Species')
        if sp in seen or sp not in species:
            continue
        seen.add(sp)
        ranked.append(sp)
        if n is not None and len(ranked) >= n:
            break
    return ranked or list(species[: (n or 6)])
