"""Per-model integrated quantities (column densities, abundances, T_gas)
and heating/cooling helpers.
"""
import numpy as np
import h5py

from prisma.core import cr_attenuation as cra
from prisma.core import chem_network
from prisma import state
from prisma.constants import (
    _PARAM_IDX, _PLANE_AXIS_SHORT, CHEM_GROUP, MIN_AB, MIN_RATE, N_PARAMS, PC_TO_CM
)
from prisma.core.grid_access import (
    _chem_path_for_phys, _chem_path_for_store, _grid_has_hdf5, tot_col_dens_hdf5_key
)


def species_abundance(model, name, yscale):
    """Relative abundance profile for a species, clipped for log scale."""
    idx = state._grid['species_idx'].get(name)
    rel = model.get('rel')
    if idx is None or rel is None or rel.ndim != 2 or idx >= rel.shape[1]:
        return None
    ab = rel[:, idx].astype(float)
    if yscale == 'log':
        ab = np.where(ab > 0, ab, MIN_AB)
    return ab


def _los_profiles(radius_pc, profile):
    """Flip + pad radius/profile for KoSens line-of-sight integrals.

    Matches ``column_density_func``: reverse the depth grid, insert r=0, convert
    pc → cm, and repeat the first flipped profile sample at the centre.
    """
    radius = np.asarray(radius_pc, dtype=float)
    profile = np.asarray(profile, dtype=float)
    n = min(radius.size, profile.size)
    if n == 0:
        return None, None
    radius, profile = radius[:n], profile[:n]
    flipped_radius = radius[::-1]
    radius_cm = np.insert(flipped_radius, 0, 0.0) * PC_TO_CM
    flipped_prof = profile[::-1]
    prof_cm = np.insert(flipped_prof, 0, flipped_prof[0])
    return radius_cm, prof_cm


def _integrate_sphere(radius_pc, profile):
    """Volume integral 4 pi r^2 n(r) dr (KoSens Abundance_Calculator convention)."""
    radius_cm, prof_cm = _los_profiles(radius_pc, profile)
    if radius_cm is None:
        return np.nan
    return float(np.trapezoid(4.0 * np.pi * radius_cm ** 2 * prof_cm, radius_cm))


def _integrate_sphere_columns(radius_pc, dens):
    """Volume integrals for every species column of ``dens[n_r, n_sp]``."""
    radius = np.asarray(radius_pc, dtype=float)
    dens = np.asarray(dens, dtype=float)
    if dens.ndim == 1:
        dens = dens[:, None]
    n = min(radius.size, dens.shape[0])
    n_sp = dens.shape[1]
    if n == 0 or n_sp == 0:
        return np.full(n_sp, np.nan)
    radius = radius[:n]
    dens = dens[:n]
    radius_cm = np.empty(n + 1, dtype=float)
    radius_cm[0] = 0.0
    radius_cm[1:] = radius[::-1] * PC_TO_CM
    dens_cm = np.empty((n + 1, n_sp), dtype=float)
    flipped = dens[::-1]
    dens_cm[0] = flipped[0]
    dens_cm[1:] = flipped
    integrand = (4.0 * np.pi * radius_cm[:, None] ** 2) * dens_cm
    return np.trapezoid(integrand, radius_cm, axis=0)


def _total_h_nuclei(model):
    """∫4πr² n_H dr with n_H = protdens = n(H)+2n(H₂)+n(H⁺) (KoSens Abundance_Calculator)."""
    nh = model.get('nH') if model else None
    if nh is None or model.get('radius') is None:
        return np.nan
    tot = _integrate_sphere(model['radius'], np.asarray(nh, dtype=float))
    return tot if np.isfinite(tot) and tot > 0 else np.nan


def _integrated_x_for_species(model, species_names):
    """Clump-integrated X for many species from one dens array."""
    out = {sp: np.nan for sp in species_names}
    if not species_names or not state._grid or model.get('radius') is None:
        return out
    dens = np.asarray(model.get('dens'), dtype=float)
    if dens.ndim != 2 or dens.size == 0:
        return out
    idx_map = state._grid['species_idx']
    idx_h = idx_map.get('H')
    idx_h2 = idx_map.get('H2')
    if idx_h is None or idx_h2 is None:
        return out
    wanted = []
    for sp in species_names:
        idx = idx_map.get(sp)
        if idx is not None and 0 <= idx < dens.shape[1]:
            wanted.append(idx)
    cols = sorted(set([idx_h, idx_h2] + wanted))
    cols = [c for c in cols if 0 <= c < dens.shape[1]]
    if not cols:
        return out
    masses = _integrate_sphere_columns(model['radius'], dens[:, cols])
    mass_of = {c: masses[i] for i, c in enumerate(cols)}
    m_total = _total_h_nuclei(model)
    if not np.isfinite(m_total):
        m_total = mass_of.get(idx_h, np.nan) + 2.0 * mass_of.get(idx_h2, np.nan)
    if not np.isfinite(m_total) or m_total <= 0:
        return out
    for sp in species_names:
        idx = idx_map.get(sp)
        if idx in mass_of:
            out[sp] = mass_of[idx] / m_total
    return out


def _species_density_profile(model, species):
    """Number density profile n_spec(r) from the structure grid."""
    if not state._grid or model.get('dens') is None:
        return None
    idx = state._grid['species_idx'].get(species)
    dens = np.asarray(model['dens'], dtype=float)
    if idx is None or idx >= dens.shape[1]:
        return None
    return dens[:, idx]


def _align_depth_profiles(*profiles):
    """Trim profiles to a common depth length."""
    lengths = [p.size for p in profiles if p is not None and np.asarray(p).size]
    if not lengths:
        return profiles
    n = min(lengths)
    return tuple(
        (np.asarray(p, dtype=float)[:n] if p is not None else None)
        for p in profiles
    )


def integrated_rel_abundance(model, species):
    """Clump-integrated relative abundance X(species) = M_spec / M_H_total."""
    idx = state._grid['species_idx'].get(species)
    if idx is None or model.get('radius') is None:
        return np.nan
    dens = np.asarray(model['dens'], dtype=float)
    idx_h = state._grid['species_idx'].get('H')
    idx_h2 = state._grid['species_idx'].get('H2')
    if idx_h is None or idx_h2 is None:
        return np.nan
    radius = model['radius']
    m_h = _integrate_sphere(radius, dens[:, idx_h])
    m_h2 = _integrate_sphere(radius, dens[:, idx_h2])
    m_sp = _integrate_sphere(radius, dens[:, idx])
    m_total = _total_h_nuclei(model)
    if not np.isfinite(m_total):
        m_total = m_h + 2.0 * m_h2
    if not np.isfinite(m_total) or m_total <= 0:
        return np.nan
    return m_sp / m_total


def _total_column_density_from_hf(hf, species):
    """Scalar N(species) [cm⁻²] from KoSens ``cd_*`` integrated column densities."""
    key = tot_col_dens_hdf5_key(species)
    if key not in state._field_map:
        return np.nan
    path, idx = state._field_map[key]
    try:
        arr = np.asarray(hf[path][:], dtype=float)
    except (KeyError, TypeError, OSError, ValueError):
        return np.nan
    arr = np.squeeze(arr)
    try:
        idx = int(idx)
    except (TypeError, ValueError):
        return np.nan
    if arr.ndim == 0:
        return float(arr)
    if arr.ndim == 1:
        if 0 <= idx < arr.size:
            val = float(arr[idx])
            return val if np.isfinite(val) else np.nan
        return np.nan
    if arr.ndim >= 2 and 0 <= idx < arr.shape[-1]:
        val = float(np.ravel(arr[..., idx])[0])
        return val if np.isfinite(val) else np.nan
    return np.nan


def total_column_density(filepath, species):
    """Total column density N(species) from one model HDF5 file."""
    try:
        with h5py.File(filepath, 'r') as hf:
            return _total_column_density_from_hf(hf, species)
    except OSError:
        return np.nan


def clump_column_nh(filepath):
    """Clump column N_H = cd_h + 2 cd_h2 + cd_hp [cm⁻²] (KoSens ``clump_column_N_H``)."""
    n_h, n_h2, n_hp = (total_column_density(filepath, sp) for sp in ('H', 'H2', 'H+'))
    if not (np.isfinite(n_h) and np.isfinite(n_h2)):
        return np.nan
    return float(n_h + 2.0 * n_h2 + (n_hp if np.isfinite(n_hp) else 0.0))


def column_averaged_tgas(model):
    """n_H-weighted column-averaged gas temperature (KoSens LOS convention).

    ⟨T_gas⟩ = ∫ T_gas(r) n_H(r) ds / ∫ n_H(r) ds, with the same radius flip/pad
    as ``column_density_func`` / ``pdr_grid`` column integrals.
    """
    radius = model.get('radius')
    tgas = model.get('tgas')
    nH = model.get('nH')
    if radius is None or tgas is None or nH is None:
        return np.nan
    radius_cm, nH_cm = _los_profiles(radius, nH)
    _, tgas_cm = _los_profiles(radius, tgas)
    if radius_cm is None or tgas_cm is None:
        return np.nan
    # Profiles may differ in raw length; _los_profiles already truncates each
    # pair, so re-align to the common LOS length.
    n = min(radius_cm.size, nH_cm.size, tgas_cm.size)
    if n < 2:
        return np.nan
    radius_cm, nH_cm, tgas_cm = radius_cm[:n], nH_cm[:n], tgas_cm[:n]
    denom = float(np.trapezoid(nH_cm, radius_cm))
    if not np.isfinite(denom) or denom <= 0:
        return np.nan
    return float(np.trapezoid(tgas_cm * nH_cm, radius_cm) / denom)


def atten_mass_fraction(model):
    """CR-attenuated mass fraction f_att of one model (KoSens ``atten_mass_frac``).

    Shells past N_eff = N(H2) + N(H)/2 = 1e20 cm⁻², weighted by 4πr² n_H on the same
    LOS grid as ``column_averaged_tgas``.  NaN for outputs without ``cd_prof_h``.
    """
    radius, nH = model.get('radius'), model.get('nH')
    nh2, nh = model.get('nh2_profile'), model.get('nh_profile')
    if any(v is None for v in (radius, nH, nh2, nh)):
        return np.nan
    n = min(len(radius), len(nH), len(nh2), len(nh))
    if n < 2:
        return np.nan
    radius_cm, nH_cm = _los_profiles(radius[:n], nH[:n])
    _, n_eff = _los_profiles(radius[:n], cra.effective_column(nh2[:n], nh[:n]))
    return cra.attenuated_mass_fraction(radius_cm, 4.0 * np.pi * radius_cm ** 2 * nH_cm, n_eff)


def electron_fraction_edge(model):
    """Cloud-edge electron fraction x_e = n(e-) / n_H (protdens)."""
    ne = model.get('nelectr')
    nH = model.get('nH')
    if ne is None or nH is None:
        return np.nan
    ne0 = float(np.asarray(ne, dtype=float)[0])
    nH0 = float(np.asarray(nH, dtype=float)[0])
    if not np.isfinite(ne0) or not np.isfinite(nH0) or nH0 <= 0:
        return np.nan
    return ne0 / nH0


def _rate_total(matrix, yscale):
    """Sum of all rate components per depth point, clipped for log scale."""
    if matrix is None or matrix.size == 0:
        return None
    tot = np.nansum(matrix, axis=1).astype(float)
    if yscale == 'log':
        tot = np.where(tot > 0, tot, MIN_RATE)
    return tot


def _rate_column(matrix, idx, yscale):
    """One rate component column, clipped for log scale."""
    if matrix is None or idx is None or idx >= matrix.shape[1]:
        return None
    col = matrix[:, idx].astype(float)
    if yscale == 'log':
        col = np.where(col > 0, col, MIN_RATE)
    return col


_GAS_GRAIN_HEAT_LABEL = 'gas-grain (heating)'
# Grid parameters offered as x / panel axes (all log-spaced; attenuation is not).
_HC_AXES = ('density', 'mass', 'fuv', 'metal', 'crir')


def _hc_sym(key):
    """Short HTML symbol of a grid parameter (n<sub>H</sub>, ζ, …)."""
    return _PLANE_AXIS_SHORT.get(key, (key, key))[0]


def _hc_panel_titles(data, vals):
    return [f'log\u2081\u2080({_hc_sym(data.get("y_key", "density"))}) = {v:.1f}'
            for v in vals]


def _hc_default_axes(varying):
    """(x, y) defaults: ζ on x and n_H in panels when they vary, else the varying axes."""
    pool = [k for k in _HC_AXES if k in varying]
    x = 'crir' if 'crir' in pool else (pool[0] if pool else 'crir')
    rest = [k for k in pool if k != x]
    y = 'density' if 'density' in rest else (rest[0] if rest else
                                              ('density' if x != 'density' else 'fuv'))
    return x, y

# KoSens display names (grid_functions.py heating_names_dict / cooling_names_dict)
_HEAT_NAME_DICT = {
    'H2 vib. deexcitation': '\u0393(H\u2082 vib)',
    'H2 photodissociation': '\u0393(H\u2082 ph)',
    'H2 formation on grains': '\u0393(H\u2082 grain)',
    'Cosmic rays': '\u0393(CR)',
    'Photo-electric effect': '\u0393(PE)',
    'C ionization': '\u0393(C\u207A)',
    'Chemical reactions': '\u0393(chem)',
    'gas-grain': '\u0393(gas-grain)',
    'coolrate_gas_grain': '\u0393(gas-grain)',
    _GAS_GRAIN_HEAT_LABEL: '\u0393(gas-grain)',
}
_COOL_NAME_DICT = {
    'O 63mu': '\u039B(O 63)', 'O 44mu': '\u039B(O 44)', 'O 146mu': '\u039B(O 146)',
    'CO': '\u039B(CO)', 'C+': '\u039B(C\u207A)', 'C 610mu': '\u039B(C 610)',
    'C 230mu': '\u039B(C 230)', 'C 370mu': '\u039B(C 370)', 'Si+': '\u039B(Si\u207A)',
    '13CO': '\u039B(\u00B9\u00B3CO)', 'Lyman alpha': '\u039B(Ly\u03B1)', 'H2O': '\u039B(H\u2082O)',
    'gas-grain': '\u039B(gas-grain)', 'OH': '\u039B(OH)', 'O 6300 Angstrom': '\u039B(O 6300)',
    'H2 kinetic dissociation': '\u039B(H\u2082 kin)',
}
# KoSens explicit colours
_HEAT_COLORS = {
    'H2 vib. deexcitation': '#e66101',
    'H2 photodissociation': '#fdb863',
    'H2 formation on grains': '#fdd0a2',
    'Cosmic rays': '#4daf4a',
    'Photo-electric effect': '#8073ac',
    'C ionization': '#b2182b',
    'Chemical reactions': '#ef8a62',
    'coolrate_gas_grain': 'deeppink',
    _GAS_GRAIN_HEAT_LABEL: 'deeppink',
}
_COOL_COLORS = {
    'O 63mu': '#008080', 'O 44mu': '#7b68ee', 'O 146mu': '#9a6324',
    'CO': '#00ced1', 'C+': '#800000', 'C 610mu': '#228b22',
    'C 230mu': '#808000', 'C 370mu': '#cd853f', 'Si+': '#000075',
    '13CO': '#696969', 'Lyman alpha': '#ff6347', 'H2O': '#4682b4',
    'gas-grain': '#bcf60c', 'OH': '#daa520', 'O 6300 Angstrom': '#2e8b57',
    'H2 kinetic dissociation': '#dc143c',
}
_DISTINCT_PALETTE = [
    '#e6194B', '#3cb44b', '#4363d8', '#f58231', '#911eb4',
    '#42d4f4', '#f032e6', '#bfef45', '#469990', '#9A6324',
    '#800000', '#808000', '#000075', '#ffe119', '#ff1493',
    '#00ced1', '#dcbeff', '#fabed4', '#aaffc3', '#ff8ba7',
]


def _heat_color(label, i=0):
    return _HEAT_COLORS.get(label) or _DISTINCT_PALETTE[i % len(_DISTINCT_PALETTE)]


def _cool_color(label, i=0):
    return _COOL_COLORS.get(label) or _DISTINCT_PALETTE[i % len(_DISTINCT_PALETTE)]


def _is_gas_grain_cooling_label(label):
    """KoSens ``_is_gas_grain_cooling_label``."""
    norm = str(label).lower().replace(' ', '').replace('_', '')
    return 'gasgrain' in norm or norm == 'gas-grain'


def _gas_grain_shell_split(rate_combined, tgas, tdust):
    """Split a (flipped/prepended) gas-grain rate into cooling vs dust->gas heating.

    Port of KoSens ``_gas_grain_shell_split``: T_gas/T_dust < 1 -> dust heats gas.
    ``tgas`` / ``tdust`` are the raw per-depth profiles (flipped/prepended here).
    """
    rate = np.asarray(rate_combined, dtype=float)
    mag = np.abs(rate)
    tg = np.asarray(tgas, dtype=float) if tgas is not None else np.zeros(0)
    td = np.asarray(tdust, dtype=float) if tdust is not None else np.zeros(0)
    if tg.size and td.size:
        tg_c = np.insert(tg[::-1], 0, tg[::-1][0])
        td_c = np.insert(td[::-1], 0, td[::-1][0])
        n = min(tg_c.size, td_c.size, rate.size)
        tg_c, td_c = tg_c[:n], td_c[:n]
        mag_n, rate_n = mag[:n], rate[:n]
        td_safe = np.where(td_c > 0.0, td_c, np.nan)
        ratio = tg_c / td_safe
        dust_heats_gas = np.isfinite(ratio) & (ratio < 1.0)
        invalid = ~np.isfinite(ratio)
        cooling = np.where(dust_heats_gas, 0.0, mag_n)
        heating = np.where(dust_heats_gas, mag_n, 0.0)
        cooling = np.where(invalid, np.maximum(rate_n, 0.0), cooling)
        heating = np.where(invalid, np.maximum(-rate_n, 0.0), heating)
        return cooling, heating
    return np.maximum(rate, 0.0), np.maximum(-rate, 0.0)


def _select_panel(data, y_val):
    """Row indices for models at ``log10(y) = y_val``, ordered by ascending x.

    ``atol`` absorbs the rounding of the panel-value options (ζ = 2e-17 is
    log10 = -16.699, offered as -16.699).
    """
    idx = np.where(np.isclose(data['y'], y_val, atol=1e-3))[0]
    if idx.size == 0:
        return None, None
    order = idx[np.argsort(data['x'][idx])]
    return order, data['x'][order]


_REGIME_COLORS = ('#1f77b4', '#d62728', '#ff7f0e', '#e377c2')


def _regime_diff_grid(data, kind, label_1, label_2, xs, ys):
    """``rate_1 − rate_2`` on the (y, x) model grid (NaN where no model)."""
    block = data[kind]
    grid = np.full((len(ys), len(xs)), np.nan)
    if label_1 not in block or label_2 not in block:
        return grid
    ix = {round(v, 6): j for j, v in enumerate(xs)}
    iy = {round(v, 6): i for i, v in enumerate(ys)}
    for k, (yv, xv) in enumerate(zip(data['y'], data['x'])):
        i, j = iy.get(round(float(yv), 6)), ix.get(round(float(xv), 6))
        if i is not None and j is not None:
            grid[i, j] = block[label_1][k] - block[label_2][k]
    return grid


def _cell_edge_range(vals, lim):
    """Axis range covering whole cells of the grid values inside ``lim`` (log10)."""
    v = np.asarray(vals, float)
    if v.size < 2:
        return None
    mid = 0.5 * (v[1:] + v[:-1])
    edges = np.concatenate(([2 * v[0] - mid[0]], mid, [2 * v[-1] - mid[-1]]))
    inside = np.nonzero((v >= lim[0] - 1e-9) & (v <= lim[1] + 1e-9))[0] if lim else np.arange(v.size)
    if not inside.size:
        return None
    return [float(edges[inside[0]]), float(edges[inside[-1] + 1])]


def _empty_panel_note(fig, row, col, text='No models'):
    fig.add_annotation(text=text, showarrow=False, xref='x domain', yref='y domain',
                       x=0.5, y=0.5, row=row, col=col)


def _grid_model_triples(base, free):
    """``(tokens, chem_path, struct_path)`` of every chemistry model whose tokens match
    ``base`` outside the ``free`` parameter keys.

    With an HDF5 structure grid each model's chemistry file is found like ``chem_file``
    (exact tokens, else embedded physical parameters: chem filenames can drop axes);
    ``struct_path`` is None on a chemistry-only grid.  Models without chemistry are skipped.
    """
    free_idx = {_PARAM_IDX[k] for k in free}
    fixed = [(i, base[i]) for i in range(N_PARAMS) if i not in free_idx]
    if _grid_has_hdf5():
        phys = state._grid.get('phys_by_path') or {}
        triples = [(t, _chem_path_for_store(state._chem, t)
                    or _chem_path_for_phys(state._chem, phys.get(s)), s)
                   for t, s in (state._grid.get('files') or {}).items()]
    else:
        triples = [(t, p, None) for t, p in (state._chem.get('files') or {}).items()]
    return [(t, p, s) for t, p, s in triples
            if p and not any(t[i] != tok for i, tok in fixed)]


def _chem_abundance(path, species, n_h):
    """x(species) = n(species)/n_H per depth from the chemistry file's ``Densities`` set."""
    try:
        with h5py.File(path, 'r') as hf:
            dpath = f'{CHEM_GROUP}/{species}/Densities {species}'
            if dpath not in hf:
                return None
            n = np.asarray(hf[dpath][:], dtype=float).ravel()
    except OSError:
        return None
    if n_h is None or np.size(n_h) != n.size:
        return None
    return n / np.asarray(n_h, dtype=float)


_FAMILY_DASHES = ('solid', 'dash', 'dot', 'dashdot', 'longdash', 'longdashdot')


def _group_shares(data, species, mode, by='partner'):
    """``_grid_reaction_shares`` data with shares summed per group.

    ``by='partner'``: ``chem_network.reaction_partner`` (H3+ report Fig. 7);
    ``by='process'``: ``chem_network.reaction_process`` (photo, CR, grain, e⁻
    recombination, ion–neutral, neutral–neutral).  Shares add, so every model
    still sums to 1.
    """
    if not data:
        return data
    grouped = {}
    for lab, arr in data['shares'].items():
        key = (chem_network.reaction_process(lab) if by == 'process'
               else chem_network.reaction_partner(lab, species, mode))
        grouped[key] = grouped.get(key, 0.0) + np.asarray(arr, dtype=float)
    return {**data, 'shares': grouped}


def _top_n_rate_channels(block, cols, rows, top_n, min_rate):
    """Channels in the top ``top_n`` by |rate| in at least one model of ``rows``.

    KoSens ``plot_absolute_heating_cooling_vs_crir(top_n=…)``: entries below
    ``min_rate`` are ignored for the ranking; totals still sum every channel.
    """
    if not top_n or top_n <= 0 or not cols or rows.size == 0:
        return list(cols)
    mat = np.abs(np.array([block[c][rows] for c in cols], dtype=float))
    mat = np.where(np.isfinite(mat) & (mat >= min_rate) & (mat > 0), mat, -np.inf)
    keep = set()
    for j in range(mat.shape[1]):
        top = np.argsort(mat[:, j])[::-1][:int(top_n)]
        keep.update(int(i) for i in top if np.isfinite(mat[i, j]))
    return [c for i, c in enumerate(cols) if i in keep]
