"""Reaction-rate data: contributions, ranking and grid shares."""
import numpy as np
import h5py

from prisma import state
from prisma.constants import (
    _PARAM_IDX, CHEM_GROUP, CHEM_POS, DEFAULT_REACT_RANKING, N_PARAMS, PARAM_DEFS,
    REACT_RANKING_OPTIONS
)
from prisma.core.grid_access import _chem_labels_for_file, _grid_has_hdf5, _tokens_from_values
from prisma.core.profiles import get_model
from prisma.core.labels import get_chem_model
from prisma.core.grid_stats import (
    _align_depth_profiles, _grid_model_triples, _integrate_sphere, _species_density_profile
)


def compute_reaction_contributions(matrix, model, species):
    """KoSens ``fractional_contribution`` stats for each reaction column.

    Returns dict column_index -> {weighted_rate, fraction_pct}.
    Rates R_j are volumetric (cm^-3 s^-1), so they are volume-integrated without
    an extra n(X) weight (drate_X already contains n(X)). When radius and species
    density n(X) are available (same as KoSens):
        weighted_rate = int 4 pi r^2 R_j dr / int 4 pi r^2 n(X) dr = (dN_j/dt) / N_X
                        [s^-1], rate per X particle; summed over j it gives 1/tau
        fraction_pct  = int 4 pi r^2 R_j dr / int 4 pi r^2 R_tot dr
    Otherwise falls back to |rate| integrated over A_V.
    """
    matrix = np.asarray(matrix, dtype=float)
    if matrix.size == 0:
        return {}

    radius = model.get('radius') if model else None
    density = _species_density_profile(model, species) if model else None
    av = model.get('av') if model else None

    stats = {}
    n_reac = matrix.shape[1]

    if radius is not None and density is not None:
        radius, density = _align_depth_profiles(radius, density)[:2]
        total_rate = np.sum(matrix[:radius.size], axis=1)
        total_int = _integrate_sphere(radius, total_rate)
        mass_int = _integrate_sphere(radius, density)
        for j in range(n_reac):
            col = matrix[:radius.size, j]
            if not np.any(col != 0):
                continue
            num_int = _integrate_sphere(radius, col)
            stats[j] = dict(
                weighted_rate=(num_int / mass_int if mass_int > 0 else np.nan),
                fraction_pct=(100.0 * num_int / total_int if total_int != 0 else 0.0),
                method='volume',
            )
        return stats

    if av is not None:
        av = np.asarray(av, dtype=float)
        n = min(av.size, matrix.shape[0])
        av, matrix = av[:n], matrix[:n]
        # ponytail: not a KoSens metric. Without radius/n(X) the volume
        # integrals are impossible, so rank by |rate| integrated over A_V
        # (keeps the network picker working for chem-only models).
        abs_m = np.abs(matrix)
        total_int = float(np.trapezoid(np.sum(abs_m, axis=1), av))
        for j in range(n_reac):
            if not np.any(matrix[:, j] != 0):
                continue
            num_int = float(np.trapezoid(abs_m[:, j], av))
            stats[j] = dict(
                weighted_rate=num_int,
                fraction_pct=(100.0 * num_int / total_int if total_int != 0 else 0.0),
                method='av',
            )
    return stats


def _grid_reaction_shares(values, species, mode, y_param='density', x_param='crir'):
    """Integrated share of every ``mode`` reaction of ``species`` per chemistry model.

    The (``y_param``, ``x_param``) subgrid varies (of the HDF5 structure grid when
    loaded, each model paired with its chemistry file as ``chem_file`` does; else of
    the chemistry grid); every other parameter is held at the current slider
    tokens.  Per model the share is the KoSens ``fractional_contribution``
    of ``compute_reaction_contributions``:
        f_j = ∫ 4π r² R_j dr / ∫ 4π r² R_tot dr      (R in cm⁻³ s⁻¹; Σ_j f_j = 1)
    with the structure model when the HDF5 grid has it, else |R| integrated over A_V.
    A reaction with zero rate in a model has f_j = 0 there.

    Returns ``dict(x, y, x_key, y_key, shares={label: f_j per model})`` (``x`` /
    ``y`` log10 of the physical values, like ``_grid_heat_cool_dataframes``), or None.
    """
    if not state._chem or not species:
        return None
    base = _tokens_from_values(values)
    if base is None:
        return None
    idx_y, idx_x = _PARAM_IDX[y_param], _PARAM_IDX[x_param]
    fixed = tuple((i, base[i]) for i in range(N_PARAMS) if i not in (idx_y, idx_x))
    key = ('grid-share', species, mode, y_param, x_param, fixed,
           state._grid.get('directory') if _grid_has_hdf5() else None)
    if key in state._reaction_cache:  # reset with the chemistry grid on every reload
        return state._reaction_cache[key]
    y_def, x_def = PARAM_DEFS[idx_y], PARAM_DEFS[idx_x]
    xs, ys, per_model = [], [], []
    for tokens, path, struct in _grid_model_triples(base, (y_param, x_param)):
        data = get_reaction_data(path, species, mode, cache=False)
        if data is None:
            continue
        model = (get_model(struct) if struct else None) or get_chem_model(path) or {}
        model = {**model, 'av': model.get('av', data['av'])}
        stats = compute_reaction_contributions(data['matrix'], model, species)
        labels = data['labels']
        per_model.append({labels[j]: st['fraction_pct'] / 100.0 for j, st in stats.items()
                          if np.isfinite(st.get('fraction_pct', np.nan))})
        ys.append(float(np.log10(y_def['decode'](tokens[idx_y]))))
        xs.append(float(np.log10(x_def['decode'](tokens[idx_x]))))
    if not per_model:
        return None
    names = sorted({lab for d in per_model for lab in d})
    result = dict(x=np.asarray(xs), y=np.asarray(ys), x_key=x_param, y_key=y_param,
                  shares={lab: np.array([d.get(lab, 0.0) for d in per_model]) for lab in names})
    state._reaction_cache[key] = result
    return result


def get_reaction_data(filepath, species, mode, cache=True):
    """Load (and cache) the reaction-rate matrix + av for one species/mode.

    Returns dict with keys 'av' (n_depth,), 'matrix' (n_depth, n_reac),
    'labels' (list[str]); or None if unavailable.  ``cache=False`` (grid-wide
    loops) reads without keeping the matrix in memory.
    """
    cache_key = (filepath, species, mode)
    if cache_key in state._reaction_cache:
        return state._reaction_cache[cache_key]
    dset_kind = 'Formation' if mode == 'formation' else 'Destruction'
    dpath = f'{CHEM_GROUP}/{species}/{dset_kind} rates {species}'
    try:
        with h5py.File(filepath, 'r') as hf:
            if dpath not in hf:
                return None
            matrix = np.asarray(hf[dpath][:], dtype=float)
            av = np.asarray(hf[CHEM_POS][:], dtype=float)[:, 0]
    except (KeyError, OSError, IndexError):
        return None
    labels = _chem_labels_for_file(filepath, species, mode)
    # Pad/truncate labels to match matrix columns.
    if len(labels) < matrix.shape[1]:
        labels = list(labels) + [f'reaction {i}' for i in range(len(labels), matrix.shape[1])]
    data = dict(av=av, matrix=matrix, labels=labels[:matrix.shape[1]])
    if cache:
        state._reaction_cache[cache_key] = data
    return data


def select_top_reactions(matrix, av, top_n):
    """Reproduce the top_reactions_plot selection: a reaction is kept if it is in
    the top-N (by |rate|) at *any* depth point.  Returned indices are ordered by
    integrated |rate| over the depth axis (most important first).
    """
    if matrix is None or matrix.size == 0:
        return []
    absM = np.abs(matrix)
    active = np.where(np.any(matrix != 0, axis=0))[0]
    if active.size == 0:
        return []
    top_n = max(1, int(top_n))
    selected = set()
    for i in range(matrix.shape[0]):
        row = absM[i, active]
        order = active[np.argsort(row)[::-1][:top_n]]
        selected.update(int(j) for j in order)
    importance = {j: float(np.trapezoid(absM[:, j], av)) for j in selected}
    return sorted(selected, key=lambda j: importance[j], reverse=True)


def _parse_react_ranking(value):
    allowed = {o['value'] for o in REACT_RANKING_OPTIONS}
    return value if value in allowed else DEFAULT_REACT_RANKING


def sort_reactions_by_ranking(order, stats, ranking_metric):
    """Order selected reactions by KoSens ``ranking_metric``."""

    def _key(j):
        st = stats.get(j, {})
        if ranking_metric == 'mass_weighted_rate':
            v = st.get('weighted_rate', np.nan)
        else:
            v = st.get('fraction_pct', np.nan)
        return v if np.isfinite(v) else -np.inf

    return sorted(order, key=_key, reverse=True)


def _reaction_legend_label(lab, stats_j, ranking_metric):
    """Legend / hover primary metric label."""
    wrate = stats_j.get('weighted_rate', np.nan)
    pct = stats_j.get('fraction_pct', np.nan)
    if ranking_metric == 'mass_weighted_rate' and np.isfinite(wrate):
        return f'{lab} ({wrate:.2e})'
    if np.isfinite(pct):
        return f'{lab} ({pct:.1f}%)'
    return lab
