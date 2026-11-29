# PRISMA

**PDR Results Interactive Simulation Mapping & Analysis** — an interactive
toolkit for photodissociation-region (PDR) model grids.

- **Input:** a directory of one HDF5 file per model
- **Free axes:** density × FUV × ζ (3-D), plus mass / metallicity / attenuation if they vary
- **Data access:** the HDF5 `Metadata/Metadata` table + `species involved`

## Application tabs

After loading a main grid on **Load grids**, the other tabs become active:

| Tab | Purpose |
|---|---|
| **Load grids** | Main PDR grid, optional overlay / chemistry / line-intensity directories |
| **Model setup** | PDR config JSON summary (shared vs varying parameters, species network) |
| **Abundance profiles** | Depth profiles vs A_V or n_H |
| **Heating & cooling** | Thermal balance and rate-component breakdowns |
| **Grid slices** | 2-D contour maps over n_H, FUV, and ζ |
| **Chemistry** | Top formation / destruction reactions with contribution metrics |
| **Intensities** | Line-intensity slice maps and spectrum |
| **Spectra** | Model PV FITS velocity spectra / PV diagrams, plus an observational cube viewer |
| **Interpolation error** | Native vs resampled grids with decimation error maps (abundance + line intensities) |
| **CR attenuation** | ζ<sub>H₂</sub> vs N<sub>H</sub> profiles with 𝓛/𝓗/𝓤 reference bands |
| **Probe ranking** | Regime-aware CRIR probe scores; **CR vs FUV dominance** maps D = \|S_ζ\|/(\|S_ζ\|+\|S_χ\|) over (χ₀, ζ) per density. Method after Albertsson, Kauffmann & Menten (2018, ApJ, 868, 40; [doi:10.3847/1538-4357/aae775](https://doi.org/10.3847/1538-4357/aae775)) |
| **Attenuation impact** | Attenuation workflow: ζ error from ignoring attenuation, CR-probe quality, one verdict per tracer (single n_H or full 3-D, per environment) |
| **Map fit** | Fit observed FITS maps to the 3-D model line-intensity grid |

## How the grid is discovered

Each model file is named:

```
Model<tag>_DD_MM_FF_ZZ_CC_AA.hdf5
            |  |  |  |  |  |
            |  |  |  |  |  +-- AA  attenuation tag (optional; omitted => no attenuation, AA=0)
            |  |  |  |  +----- CC  cosmic-ray ionisation rate   ζ   = 10^(-CC)        s^-1
            |  |  |  +-------- ZZ  metallicity                  Z   = 10^((ZZ-10)/10) Z_sun
            |  |  +----------- FF  FUV field (Draine)           χ   = 10^(FF/10)
            |  +-------------- MM  clump mass                   M   = 10^(MM/10)      M_sun
            +----------------- DD  gas density                  n_H = 10^(DD/10)      cm^-3
```

The tool scans the chosen directory, decodes every filename, and creates **one
slider per parameter that actually varies** on disk. If you later add models at
different masses (or metallicities, attenuations), the corresponding slider
simply shows up — no code changes needed.

Non-attenuated model sets may omit the final ``_AA`` token entirely
(e.g. ``Model100_50_20_00_10_15.hdf5`` instead of ``…_15_00.hdf5``). Those
files are indexed with ``atten = 0``.

## Abundance profiles & heating / cooling

For the selected model, depth profiles are read from the HDF5 file (via the
metadata table and the `Relative densities` matrix) and shown against
either **A_V** or **n_H** (log/linear):

**Abundance profiles** tab:

1. Gas & dust temperature
2. H / H₂ relative abundance (with the H→H₂ transition marked)
3. C⁺ / C / CO relative abundance
4. A custom set of species chosen from the dropdown
5. **Carbon budget** — stacked share of the carbon in each carrier vs depth,
   f_i = N_C(i) n_i / Σ_j N_C(j) n_j over every carbon-bearing gas and ice (`J`) species
   (`carbon_budget.py`; N_C = number of ¹²C atoms parsed from the KOSMA-τ name, so
   ¹³C isotopologues count only their ¹²C). The 8 carriers with the largest peak share
   are named, the rest summed into *other gas* / *other ices*; Σ f = 1 at every depth.
   The overlay model is not drawn in this panel.
6. **Ice composition** — stacked number share of **every** ice (`J`) species vs depth,
   f_i = n_i / Σ_J n_J (`ice_composition.ice_fractions` at each depth point; same
   definition as the Grids → Ices maps, but local instead of clump-integrated). Legend
   ordered by peak share; Σ f = 1 wherever ice exists. Overlay not drawn.

**Heating & cooling** tab:

7. **Heating / cooling balance** — total heating Γ, total cooling Λ, and the
   **cosmic-ray heating** Γ_CR (dashed, highlighted).
8. **Heating-rate components (all 7)** — H₂ de-excitation, H₂ photodissociation,
   H₂ formation, cosmic rays (drawn thicker), photo-electric, C ionization,
   chemical reactions.
9. **Cooling-rate components (all 16)** — [OI] 63/44/146 µm, CO, [CII], [CI]
   610/230/370 µm, [SiII], ¹³CO, Lyα, H₂O, gas-grain, OH, [OI] 6300 Å, H₂
   kinetic dissociation.

The heating/cooling rates come from
`Local quantities/Auxiliary/Thermal balance/{Heating,Cooling} rates`
(`erg cm⁻³ s⁻¹`); labels are taken from the metadata table. In the breakdown
panels the line dash pattern is cycled alongside the colour so all components
stay distinguishable.

**Grid-integrated rates** integrates every rate as ∫4πr² Γ dr (the rates are
already per volume) and plots it against the **x axis** parameter, one panel per
selected value of the **panel** parameter (the rate-regime map uses the panel
parameter as its y axis). Both lists hold only the parameters the loaded grid
varies (single-valued ones are listed last); the defaults are ζ on x and n_H in
the panels, falling back to the grid's varying axes when ζ or n_H is fixed. The
same rule sets the three axes of **Grids → 3D fronts** and the axes pooled by
**Grids → Abundance PDF**, which also has an **x axis** choice (local ζ_H/n_H by
default, or A_V, n_H, N_H, N(H₂)) and a **Split by** choice (one panel per value
of a varying grid parameter, ζ by default, or none). The absolute
figure takes a rate floor (default 0) and **Top N channels** (a channel is drawn
if it is among the N largest in at least one plotted model). The **share bars**
below give each channel's % of the total heating / cooling, with the attenuated
overlay grid hatched next to the main grid at every x value.

**Grids → Maps → Export FITS** writes every slice map on screen (the three main
panels and each extra-quantity row, at their current slider positions and with
the current interpolation) to one FITS file per panel in the chosen folder
(default `./grid_slices_fits`). The image holds the physical values (linear, not
the log colour scale) as float64 with NaN where no model exists; FITS axis 1/2
are the panel's x/y. The header uses the KoSens `FITS_HEADER` card set and order
(AUTHOR, DATE, DATAMIN/MAX, ABUND*, TAUUV, AVMAX, TITLE, BUNIT, DUST, HEAT, MASS,
DVDOP, …, axis cards), followed by the slice details (`QUANTITY`, `PLANE`,
`SLICEPAR`, `SLICEVAL`, `SLICEUNT`, `INTERP`, `GRIDDIR`); DATASUM/CHECKSUM are
real checksums. Cards are filled in this order: a value typed in the
**FITS header cards** table (every card is editable, rows can be deleted or
added) → a value computed per slice (date, data range, title/unit, clump mass,
axes) → the grid's `pdr_config` (abundances, metallicity, dust model,
photo-electric heating, DVDOP = Doppler width BETA in km/s), only when every
model shares it → otherwise the card is written empty. KoSens' fixed constants
are not copied. Axes follow KoSens: `CTYPEi = log(<parameter>)` on log axes,
`CUNITi` the unit, and CRPIX/CRVAL/CDELT on log10(parameter) when the axis is
evenly spaced; the exact axis values are always in the `XAXIS` / `YAXIS` table
extensions. With an overlay grid loaded its slice is in the `OVERLAY` extension.

**Grids → Ices** (grids with grain-surface `J…` species) shows the ice composition
of every slice plane at the current Maps slider position. Each ice's share of the
total ice is the number fraction f_i = X_i / Σ_J X_J of clump-integrated
abundances (`ice_composition.py`; all J species, isotopologues included, so
Σ f = 1). Left: the dominant ice of each model on the native grid (no
interpolation; hover lists the top three). Right: the mean f_i of every ice over
the slice's models (each model weighted equally), largest first, log x axis. Each
plane has its own slice slider, initialised from the Maps slider when a grid loads.

## Model setup (JSON configs)

The **Model setup** tab scans PDR configuration files next to the grid:

```
<grid_dir>/Models/Model…/config_files/pdr_config_*.json
```

(alternate layouts such as `<grid_dir>/Models/` or a sibling `Models/` folder are
also tried automatically).

For the loaded grid it shows:

- **Current model** — grid parameters for the slider selection
- **Chemical species network** — full species list from the configs
- **Grid parameters (vary)** / **Other varying** — parameters that differ between model folders
- **Shared simulation setup** — collapsible sections for settings identical in every config

Each parameter table has columns **Parameter | Value | Comment**. Comments come
from the JSON `*_comment` fields (PDRNEW.INP names); a few fields without JSON
comments use descriptive fallbacks (element abundances, file paths, etc.).

## 2-D parameter-slice contour grids

The **Grid slices** tab shows three contour panels side by side (identical square
figsize when no overlay is loaded):

| Panel | X axis | Y axis | Fixed by slider |
|-------|--------|--------|-----------------|
| n_H vs FUV | density | FUV | cosmic-ray rate ζ |
| ζ vs n_H | ζ | density | FUV field |
| ζ vs FUV | ζ | FUV | density |

Each panel has its **own slider** for the third parameter (independent of the
profile sliders). Cosmic-ray rate ζ is always plotted on the horizontal axis.

Pick the **contoured quantity** from the dropdown (T_gas, T_dust, n_H at the
cloud edge, or **X(species)** — clump-integrated relative abundance). Axes use log₁₀ values on linear scales. Use **Contour Z
scale** for log or linear coloring. Mass, metallicity, and attenuation are held
at their grid mid-points when building each slice.

### Interpolation

Before plotting, native grid points are resampled to a finer mesh (default
60 × 60):

- **Values** interpolated in log₁₀ space (intensities, abundances, etc.)
- **Axes** resampled in log₁₀ parameter space (n_H, χ, ζ)
- **Missing / zero** cells imputed along rows and columns
  so sparse line-intensity or incomplete grids do not produce blocky holes

Controls on **Grid slices** and **Intensities**:

| Control | Meaning |
|---|---|
| Interpolated grid size (ny × nx) | Output mesh resolution |
| X / Y log₁₀ limit (upper) | Optional axis cutoffs |
| Interpolation method | linear, cubic, nearest, or spline |
| Clip to original bounds | Prevent overshoot outside native min/max |

Implementation: `grid_interp.py`.

### Overlay triple panels (x-shift)

When an **overlay grid** is loaded (attenuated models), each slice plane expands
to **three** sub-plots in a row:

1. Main grid (reference)
2. Overlay grid (attenuated)
3. **Horizontal x-shift** — log₁₀(x_match / x_nom) in dex, from intensity matching
   along the x-axis

Use **X-shift scan direction** and **Intensity match tolerance (rtol)** to
control the matching. On the shift panel, **positive** offsets are **red** and
**negative** offsets are **blue** (`RdBu_r`).

## Line intensities

Line intensities are read directly from the model HDF5 files when present.
Alternatively, load a **line-intensity directory** on the Load tab (files named
`jtemp_Model…_<species>.smli`, `jerg_…`, or `tau_…` optical-depth tables; ``.smlc``
is accepted for ``tau`` as well).

The **Intensities** tab provides:

- Three **2-D slice maps** (same planes as Grid slices) for one chosen transition
- **Line spectrum** — all transitions for the current slider selection
- Quantities: **K km/s** (`jtemp`), **erg s⁻¹ cm⁻² Hz⁻¹** (`jerg`), or **τ** (`tau`)
- Same interpolation and x-shift controls as Grid slices, shown with the contour
  overlays as always-visible cards in one row above the sub-tabs
- Sub-tabs **Maps**, **Ratios** and **CO SLED** (class I–III counts from
  α = (L11-10 + L12-11 + L13-12) / (L5-4 + L6-5 + L7-6))

An optional **overlay line-intensity** directory (attenuated `.smli` files) enables the
same triple-panel x-shift layout as for HDF5 grid slices.

## Model spectra (PV FITS)

Position–velocity cubes written as
``Model<tag>_DD_MM_FF_ZZ_CC_AA_<species>.<transition>.fits`` (brightness
temperature) and ``…<transition>-tau.fits`` (optical depth) in the same
directory as the ``.smli`` files. The **Spectra** tab reads these cubes
via ``simline_spectra.py``:

- **Quantity** — **T<sub>mb</sub> [K]** (default PV cubes) or **τ** optical depth
  (``*-tau.fits`` cubes, matching ``tau_Model…`` ``.smli`` tables)
- **1-D spectrum** — spatial mean over all position columns (default), or
  comma-separated position offsets in arcsec to overplot individual columns.
  Select **multiple transitions** to compare lines on the same velocity axis.
- **PV diagram** — 2-D heatmap for the **first** selected transition only
  and linear / log brightness scale

Species and transition lists come from the indexed PV FITS files at the current
grid slider selection.

### Observational overlay and Gaussian fitting

Point **FITS file path** at a CLASS/GILDAS MATRIX table (``hdu_index=1``,
``SPECTRUM`` column, velocity from ``VELO-LSR`` / ``DELTAV``) or a spectral
image cube (``hdu_index=0``). Click **Browse** to pick the file in a system
window, or paste a path. Controls:

- **Spectrum selection** — spatial mean, peak-region average (bright half of
  moment-0), or a single row/pixel index
- **Line core limits** — velocities *outside* this range define the continuum
  (polynomial degree 1); inside is the line core for the Gaussian fit
- **N Gaussians** — multi-component line model (Astropy LevMar)
- **Optional Peak / v₀ / FWHM** per component — starting values (blank = auto).
  **Lock filled values** holds those parameters instead of fitting them.
  Width is FWHM, not σ.
- **Overlay** — plot the observed spectrum on the model 1-D panel
- **Fit Gaussians** — continuum + sum of Gaussians; shows per-component
  amplitudes, centres, widths, integrated intensities, and total
  ``∫I dv`` with propagated uncertainty

Implementation: ``obs_spectrum_fits.py``.

### Cube viewer

The **Cube viewer** sub-tab under **Spectra** is a custom reader for the IRAM
30 m CLASS/GILDAS ``MATRIX`` tables (and ordinary NAXIS=3 image cubes). Those
CLASS files are *not* 3-D FITS images — each row is one 15″ OTF cell with a
full spectrum — so a standard cube viewer has nothing to slice until they are
gridded here:

- **Map** (left) — moment-0 (``∫T dv``) or peak temperature, collapsed over the
  line-core velocity window. Missing OTF cells stay blank (no interpolation).
  RA offset increases to the left (sky convention).
- **Spectrum** (right) — **Pixel / region** uses a map click or a box/lasso
  average; **Mean (whole map)** is the nan-mean of every filled OTF cell
  (same spatial-mean option as the model observational overlay).
  **Spectrum X axis** switches between LSR velocity and observed frequency
  (GHz; radio definition).
- **Possible lines** — a separate panel under the map/spectrum lists catalog
  rest frequencies that fall in the cube’s frequency coverage (typically
  ~50 MHz for a CLASS OTF cube, so you see the target line plus hyperfine
  structure such as N₂H⁺ 1–0). The list is filled as soon as a cube is
  loaded (it does not depend on the selected pixel). Default is a local
  3 mm list; **CDMS**, **JPL** or **CDMS + JPL** query those catalogues
  directly (``astroquery.linelists``) for rest frequencies that fall in the
  cube’s frequency window (the same window whether the spectrum is plotted in
  velocity or frequency). E_u is computed from the catalogue’s lower-state
  energy, and up to 80 lines below the E_u limit are listed, lowest E_u first.
  If one service is down, its error is shown above the rows of the other. **Source VLSR** Doppler-shifts catalog
  lines onto the observed frame. Optional purple markers overlay the spectrum.
- **Measurements** — peak T, v(peak), ν(peak), centroid, half-max FWHM, integrated
  intensity, RMS, S/N, and sky position. Optional multi-Gaussian fit adds
  per-component peak, v₀, FWHM, σ, and ``∫I dv``. You can type Peak / v₀ /
  FWHM starting values for each component (or lock filled values).
- Species labels come from the **filename + RESTFREQ**, not the CLASS ``LINE``
  keyword (often a leftover backend name such as ``HCN_LSB``).
- **Regions (masks)** — the map tool bar has box, circle/ellipse and
  polygon drawing tools plus an eraser. Shapes stay editable (drag / resize); the
  spectrum, measurements and Gaussian fit use the mean over every pixel whose
  centre lies inside any region. **Add circle** places a circle by numbers:
  centre ΔRA/ΔDec in arcsec (empty = map centre), radius in arcsec or in pc with
  a distance (empty = half the beam BMAJ). **Clear regions** goes back to the
  brightest pixel.
- **Several cubes** — **Cubes** in **Load cube** is a multi-select: the first
  cube picked is the main one, the others are overlays. Browse another folder to
  add cubes from it (picked cubes stay picked). Each overlay gets its own panel
  in the map box (panels shrink to fit, one colour scale each, all in the main cube’s sky frame; in **Channel** mode an overlay
  shows its channel nearest the main channel’s velocity). As CARTA’s matched
  profiles, each overlay’s spectrum over the *same sky* as the current pixel /
  region / whole-map selection is overplotted on its own velocity (or frequency)
  axis, in the colour it has in the PPV volume. Spectra are labelled by species.
  Clicking or lassoing any panel selects that sky position; region outlines are
  repeated on every panel. Maps are aligned by their centres (CRVAL2/3), with no
  reprojection: drawn regions take every overlay pixel whose centre is inside them,
  and clicked / lasso pixels take the overlay pixel they fall in. A cube with no
  overlap is named in the spectrum title. Measurements and the fit are of the
  main cube only.

Point **FITS file or directory** at a single cube or a folder of CLASS exports
(e.g. the DR21 IRAM ``grid15`` set), or a CASA image cube
(``*.image.fits`` / ``*.pbcor.fits``, including 4-D cubes with a dummy Stokes
axis). Click **Browse** and pick any FITS file in that folder (the folder path
is filled in). Implementation: ``cube_viewer.py``.

## Interpolation error check

The **Interpolation error** tab compares native and resampled grids:

1. **Original** — native model grid (one point per grid folder)
2. **Interpolated** — log-space resample to the chosen ny × nx mesh
3. **Error** — checkerboard decimation → re-interpolation on the native mesh;
   relative (%) or absolute error in linear flux / abundance units

When both data sources are loaded, each slice plane shows:

- **Abundance / diagnostic** row (from the main HDF5 grid quantity dropdown)
- **Line intensity** row (species + transition)

## CR attenuation profiles

The **CR attenuation** tab shows:

- **ζ<sub>H₂</sub> vs N<sub>H</sub> = N(H) + 2N(H₂)** (or A<sub>V</sub>) from the model
  structure output (`cosray` × 20/13, `cd_prof_h`, `cd_prof_h2`)
- Reference bands 𝓛, 𝓗, 𝓤 with ± factor-of-2
  uncertainty shading, placed at N<sub>H</sub> = 2 N(H₂)
- **Add current model** — snapshot the slider selection; **Add all overlay matches**
  — add every attenuated model at the current density / mass / FUV / metallicity
- Optional log-log extrapolation to 10²⁵ cm⁻² and attenuation-threshold vertical
  line (stopping rate, default 10²⁰ cm⁻²)

No observational data points are plotted. Implementation: ``cr_attenuation.py``.

Controls match the slice tabs (interpolation method, grid size, axis limits) plus
**error decimation factor**, **error metric**, **relative threshold**,
**flux scale**, and **colormap** (default Magma). Error panel uses `RdYlGn_r`
(green = low error, red = high).

## Grid trends

**Grids → Trends** plots one grid quantity against a varying parameter (**x axis**,
χ by default), one line per value of a second one (**One line per**, n_H by
default); other parameters stay at the slider values. Quantities are the contour
diagnostics, X(species), N(species) and the column-averaged abundance

⟨x(X)⟩ = N(X) / N_H,  N_H = N(H) + 2 N(H₂) + N(H⁺)

from the KoSens integrated columns (`cd_*`) of each model. The y axis is
logarithmic, so values ≤ 0 are not drawn.

## Formation / destruction reactions (chemistry grid)

The per-model `pdrgrid` HDF5 files do **not** contain reaction rates — those live
in a separate **chemistry grid** (files named `chem_Model<tag>_DD_MM_FF_ZZ_CC_AA.hdf5`,
e.g. in `chemistrygrid/`). Load that directory on the **Load grids** tab to
enable the **Chemistry** tab:

- **`<species>`: formation reactions**
- **`<species>`: destruction reactions**

Pick the species, set **Top reactions / depth point** (N), and choose a
**Ranking metric**:

| Metric | Description |
|---|---|
| **Fractional contribution** (default) | ∫ 4π r² R dr / ∫ 4π r² R_tot dr: share of the clump-integrated total rate |
| **Rate per X particle** | ∫ 4π r² R dr / ∫ 4π r² n(X) dr = (dN/dt) / N_X (s⁻¹); summed over all reactions it gives 1/τ |

R is the volumetric reaction rate (cm⁻³ s⁻¹) from the `frate_*`/`drate_*` columns. It is
integrated without an extra n(X) weight, because `drate_X` already contains n(X).

The **reaction pathway network** follows the selected model (its top formation /
destruction reactions). A copy of the grid sliders sits above the network, synced
with the main ones, so the model can be changed without scrolling up;
**Upstream / Downstream depth**, **Max nodes** and **Branches / species** set the
extent of the graph.

### Reaction shares across the grid

Below the tables, **Reaction shares across the grid** shows which reactions dominate
in which regime, built like the normalized heating / cooling figure of the Thermal
tab. For every chemistry model along the **x axis** parameter (ζ by default), one
panel per selected **Panel value** (n_H by default), all other parameters at the
slider values, each reaction's fractional contribution

f_j = ∫ 4π r² R_j dr / ∫ 4π r² R_tot dr  (Σ_j f_j = 1; |R| over A_V without a structure grid)

is stacked: formation 0 → +1, destruction 0 → −1. A reaction is drawn when it is
among the top N (**Top reactions / depth point**) of at least one shown model; grey
**Other** is the rest of each model's total, so every stack closes at ±1. Only
chemistry models whose tokens match the sliders exactly are used.

**Group by → Partner** sums the shares of the reactions with the same partner: for
destruction the other reactant (e⁻, hν, CR, CO, O, T-des, …, so all H₃⁺ + e⁻
branches count as e⁻), for formation the reactant set (H₂⁺ + H₂). Top N and
**Other** then apply to the partners. Most top channels are single reactions
already, so Partner mainly merges branches (e.g. H₃⁺ + e⁻ → H₂ + H and → 3H).
**Group by → Process type** sums by process instead, decided on the reactants in
this order: cosmic rays (CRP, CR, CR-induced photons), photo (hν), grain surface /
desorption / freeze-out (GRAIN, `*-DES`, J-species), e⁻ recombination, ion–neutral
(any charged reactant), neutral–neutral; this collapses hundreds of reactions into
≤ 7 layers. **Style → Lines** draws each share (and
Other) as its own line with markers, formation up and destruction down, instead of
stacking them; a panel with a single model then still shows its point.

### Model family profiles

**Model family profiles** follows every chemistry model along one parameter
(**Models along**, χ by default; other parameters at the slider values; one colour
per model on a Plasma scale) in depth, A_V from the surface:

1. **Context panel**: f_H₂ = 2 n(H₂)/n_H, or x(any chemistry species).
2. **Local share** of the formation or destruction rate of the selected species in
   each depth cell, s_j(A_V) = |R_j(A_V)| / Σ_i |R_i(A_V)|, for the top N reactions
   (largest integrated share f_j above in any model of the family); line style =
   reaction.
3. **x(species)** = n(species)/n_H (log axis).

n and n_H come from the chemistry file (`Densities <species>`, `protdens`), so the
figure also works on a chemistry-only grid.

### Reaction selection (same union as `top_reactions_plot`)

1. At **every depth point**, the N reactions with the largest metric are found.
2. A reaction is plotted if it was in the top-N at **any** depth point.
3. Legend / table ordering follows the selected ranking metric.

Reaction rates are read from
`Local quantities/Chemistry/<species>/{Formation,Destruction} rates <species>`
with labels from the chem-grid metadata table, plotted against A_V
(`Local quantities/Positions`).

## Observational map fit

The **Map fit** tab builds 3-D line-intensity cubes (density × FUV × ζ) and
runs ``fit_fits_maps_to_grids_3d`` against user-supplied observed FITS
maps. Requires:

- Main grid + line intensities loaded

The controls follow the workflow as numbered cards: **1 Observed maps** (line rows and
optional N_H map), **2 Model grid**, **3 Fit**, **4 Output and map annotations**, then
**Run map fit**.

Add one row per observed line (**Add line** / **Remove**). **Add maps…** opens a
file window that accepts several FITS maps at once; each file becomes its own row
(blank rows are replaced), and you then pick the **Line** for each:

- **Line**: picked from the loaded line intensities, named by transition and rest
  frequency, e.g. `CO(3-2) 345.796 GHz` (the frequency identifies the line, as the KoSens
  `SPECIES-<freq>ghz` tokens do, so lines with the same printed label are never merged).
  Lines are listed per species in transition order; typing filters. An observed ratio map
  is named `A/B`; only a `/` outside brackets marks a ratio, so `C+(3/2-1/2)` is a line.
- **Observed map**: 2-D FITS path (**Browse**).
- **Error**: a number (absolute, in map units) or an error FITS map (**Browse**); blank
  uses 20 % of the map.

**Column density N_H map** (optional, FITS with **Browse**, or a number in cm⁻²): every
observed line map and its error are divided by it, and every model intensity by that
model's clump N_H = N(H) + 2 N(H₂) + N(H⁺), so lines are fitted as intensity per H column
(KoSens `column_density_map` + `correction_col_dens`). Pass N_H (≈ 2 N(H₂) in molecular
gas), not N(H₂). Ratios are unaffected (N cancels). Left blank, raw intensities are fitted,
which is only meaningful for line ratios. N_H depends only on the density structure, so
the main-grid N_H is used for the attenuated refit too.

While a fit runs, a progress bar under **Run map fit** shows the stage (model cubes
per line, then the map rows; the attenuated refit gets the second half of the bar).

Output includes fitted n_H, χ, and ζ maps and reduced χ² maps
(written to the chosen output directory). The derived maps (n_H, χ, ζ, reduced χ²,
dominant line, Δ) and the single χ² plots are shown three per row (two on narrower
windows); the multi-panel KDE, corner and contour figures keep a full row.
The **per-species fit slices** figure (under the species-contour overlay) gives each fitted
line its own row of three best-fit planes: log₁₀(model) colour, model = obs (solid) and
obs ± σ (dashed) contours, an open circle at the χ² solution, the line's χ² term and an
*obs outside model range* flag — a line whose contour misses the circle is the one that
fails to fit.

**Fit method**: **χ² minimum** (default) reports the lowest-χ² grid cell.
**Bayesian grid posterior** weights every grid cell by exp(−χ²/2) × a log-uniform prior
and reports, per pixel, the marginal median of each parameter, a σ map
(½(q₈₄ − q₁₆) in dex) and an **edge probability** map (posterior mass in the outermost
grid cells). Both use the same χ² and errors. Bayesian FITS are written as
``fitted_bayes_*`` (header ``FITMETH``) next to the χ² ones. The **Uncertainties** row
shows the σ maps (χ² method: only with *uncertainty maps*) and the edge map, each titled
with its prior-only value, and a **posterior corner plot** at the χ² analysis pixel (1-D
marginals on the diagonal, 2-D marginals with 68 % / 95 % credible contours below it) is
shown under the χ² plots. The collapsible **How the fit works** panel at the top of the tab
(`docs/map_fit_method.md`) explains both methods, how to read the outputs and what the
uncertainties leave out.

With an attenuated line-intensity overlay loaded and **Δ** ticked, the maps are
refitted with the attenuated grids (``fitted_atten_*``). The attenuated-CR n_H, χ and ζ
maps are shown in a row under the constant-CR ones, each pair on one shared colour range
so the shift is visible, and
the attenuation shift Δ = log₁₀(ζ_atten / ζ_const) (the paper's ζ_match/ζ_const) is shown and written to
``fitted_<z>_atten_shift_dex.fits``. **Distance / circle radii / scale bar** draw
circles of physical radius (pc) at the map centre and a scale bar on every
fitted map.

Implementation: `grid_fit.py`, `map_fit.py`, `map_fit_extras.py`.

## Overlaying a second (attenuated) grid

An optional **overlay grid** can be loaded from a second directory (e.g. your
attenuated grid). On profile plots it appears as **dashed, translucent lines**
(legend entries suffixed with `· att`). The overlay model is matched to the
current slider selection on **every axis except attenuation**, so the
attenuated counterpart of each model (different `AA` tag) lines up automatically.

The same matching applies to chemistry grids and line-intensity directories. On slice
tabs, overlays additionally enable the triple-panel x-shift view described above.

A chemistry file whose filename tokens do not match a model of the HDF5 grid is paired
by its embedded physical parameters (n_H, χ, Z, ζ, compared to 1 part in 10⁵).
Chemistry HDF5 files carry no clump mass, so mass is left out of that comparison and
only a unique match is used: a grid with one mass always pairs; models that differ
only in mass get no chemistry file rather than a wrong one.

> The overlay assumes the same chemical network / species ordering as
> the main grid (true for an attenuated version of the same grid).

## Attenuation impact

With the attenuated grid loaded as the overlay (line-intensity overlay for line
intensities), this tab runs the procedure
`plot_attenuation_shift_summary` → `plot_attenuation_fuv_response` →
`reconcile_attenuation_species` and keeps its two questions apart: *which lines
mislead most if attenuation is ignored* (correction priority) and *which lines
are the cleanest CR probes* (line selection).

1. **Breadth** — how many models move per |Δ| bin, median |Δ| per ζ / χ
   (/ n_H) bin, and the winner map (who moves most where).
2. **Magnitude & probe** — ζ error bars (median, p10–p90 spread, observable
   fraction) and the probe plane |R| vs its χ swing.
3. **Verdicts** — responds → CR-led → matters; *Best CR probes* and
   *Lines that mislead most*, verdicts per ζ regime, plus, in 3-D mode, verdicts
   per (n_H, χ, ζ) box, the attenuation impact matrix (with f_att and the clump
   column log N_H per box), the scope of each probe (universal / conditional) and
   the **observer error table** (Δ, Δ_lin, S_ζ, S_χ, r, D per box, CSV / LaTeX
   download; D = 0 where |S_ζ| < 0.1, as a flat ζ response is no CR tracer;
   `frac_flat` = share of cells with both |S| < 0.1, pink in the D matrix when > 0.5). Verdicts: *robust attenuation probe*, *robust, small bias*,
   *G0-modulated*, *no response*.

Every cell with a model counts for every species: unmatched cells and cells
below the detection limit enter at Δ = 0 and R = 0, and no species is excluded.

**Compute** builds both cubes and runs the per-cell shift search (the slow
part); every threshold then applies instantly to the cached cells. Each step
has "How to read" panels, and the **Guide** sub-tab renders
`docs/attenuation_workflow.md`, `docs/probe_margin_explained.md`, `docs/map_fit_method.md` and `docs/attenuation_good_values.md` (name mapping, 3-D mode, and
the good value of every quantity).

Implementation: `atten_compare.py` (numerics checked by
`tests/test_atten_compare.py`, plus Plotly figures).

## Install & run

```bash
git clone https://github.com/theodorostopkaras/prisma-tool.git
cd prisma-tool
python -m pip install --upgrade -r requirements.txt
python app.py --install      # Linux: add PRISMA, with its icon, to the applications menu
```

Then start PRISMA from the applications menu (search "PRISMA"; right-click the
running app -> *Add to Favorites* to pin it to the dock), or from the terminal:

```bash
python app.py                          # or: python app.py --dir /path/to/pdrgrid_hdf5
```

PRISMA opens in its own app window (via `pywebview`); closing the window quits
PRISMA completely. `--install` points the menu entry at this folder and this
Python, so re-run it if you move the folder or switch Python environments. To
remove it: `rm ~/.local/share/applications/prisma.desktop`.

Use `--browser` to serve PRISMA to a browser tab at <http://127.0.0.1:8050>
instead. That is also the fallback if `pywebview` is missing or the window
crashes, and always the case with `--debug`. Started from the menu (no
terminal to press Ctrl+C in), a fallback PRISMA quits by itself about 3 minutes
after its browser tab is closed.

On the **Load** tab, click **Browse** to
open a system folder window: click the grid folder once and press *Select*
(no need to open it, so folders with thousands of models do not have to be
listed), or paste a path (a folder or a single `.hdf5` model) and click
**Load grid** (tick *recursive* to walk sub-folders).

To update, run `git pull` and re-run the `pip install --upgrade` line, so new
or newer packages are picked up (see [Updates](#updates)).

**Required packages** (from `requirements.txt`):

| Package | Used for |
|---|---|
| `dash`, `plotly` | Interactive UI and figures |
| `numpy`, `scipy` | Arrays, interpolation, numerics |
| `pandas` | Per-cell tables of the **Attenuation impact** workflow |
| `h5py` | Model / chemistry HDF5 grids |
| `matplotlib` | Contour paths for map-fit / cube overlays (headless) |
| `astropy` | FITS cubes, WCS, Gaussian line fitting |
| `astroquery` | CDMS / JPL line ID on **Spectra → Cube viewer** |
| `tqdm` | Progress bar during map fitting |
| `Pillow` | Image export |
| `pywebview` | Native app window (Qt backend on Linux) |

The cube viewer’s **local 3 mm catalog** works with the core stack only.
**CDMS / JPL** need `astroquery` and a network connection. To install that
piece on its own:

```bash
python -m pip install 'astroquery>=0.4.8'
```

**Optional: Graphviz** (a system program, not a pip package) lays out the
**Chemistry** reaction pathway network with curved, non-overlapping arrows.
Without it, or for very large networks (≈ > 40 species), the built-in layout
is used.

```bash
conda install graphviz        # or: sudo apt install graphviz / brew install graphviz
```

### Updates

When a newer PRISMA release is published on GitHub, an **Update** badge appears
in the header with the commands to update (`git pull`, then the `pip install`
line above) and a link to the release notes. PRISMA asks GitHub once at start-up;
offline or without a newer release, nothing is shown. Only published releases
count, not individual commits.

**Publishing a release (maintainer):** set `__version__` in `prisma/shell/update_check.py`
(e.g. `'1.1.0'`), commit, then `git tag v1.1.0 && git push origin v1.1.0`, and on
GitHub open *Releases -> Draft a new release*, pick the tag, write what changed
and publish. Drafts and pre-releases do not trigger the badge.

### CLI options

| flag | default | meaning |
|---|---|---|
| `--dir` | bundled path | directory of per-model `.hdf5` files |
| `--recursive` | off | search sub-directories too |
| `--host` | `127.0.0.1` | bind address |
| `--port` | `8050` | port |
| `--debug` | off | Dash debug / hot-reload |
| `--browser` | off | browser tab instead of the app window |
| `--install` | off | add PRISMA to the Linux applications menu, then exit |
| `--load-workers` | `4` | processes reading model HDF5 files in parallel on a tab's first pass over the grid (`1` = sequential; Linux only, capped at the CPU count) |

## Code layout

The repo root holds only the launcher (`app.py`), config and metadata; the code
lives in the `prisma/` package. Computation never imports the UI.

```
app.py                  launcher: CLI, --install, fork pool, run the server
prisma/
  state.py              server-side store (loaded grids, job results, caches)
  constants.py          HDF5 paths, PARAM_DEFS, defaults, option lists
  plot_style.py         figure fonts (shared by core and UI figures)
  core/                 science and I/O, no Dash/Plotly UI code
  ui/                   Dash UI
    app_instance.py     the Dash app (serves ui/assets/)
    layout/             build_layout() + one module per tab (tab_<name>())
    callbacks/          one module per tab + common.py; importing registers them
    figures/            Plotly figure builders, grouped by tab
    components.py       layout building blocks (rows, panels, tab pages)
    styles.py, options.py, file_dialogs.py, docs_panel.py
    assets/             theme.css, JS, fonts, logo
  shell/                native window, menu entry, update check, diag_chem
```

Science modules (`prisma/core/`):

| Module | Role |
|---|---|
| `grid_access.py` | Filename / HDF5 parameter decoding, slice planes, model lookup for slider tokens, chemistry / SIMLINE pairing |
| `grid_scan.py` | Build the main / overlay / chemistry / SIMLINE grids from directories |
| `profiles.py`, `parallel_load.py` | Depth-profile reading; parallel (fork) model reading |
| `grid_stats.py` | Per-model integrated quantities (columns, abundances, T_gas), heating/cooling helpers |
| `reactions.py` | Reaction contributions, ranking, grid shares |
| `slice_grids.py` | 2-D slice grids: grid scalars, contour data, resampling, RGB channels |
| `abundance_pdf.py`, `axes.py`, `labels.py` | Abundance PDF data, depth-profile x axes, parameter/species labels |
| `probe_jobs.py`, `cube_helpers.py`, `cr_profiles.py`, `spectra.py` | Probe / attenuation background jobs, cube-viewer helpers, CR profile data, spectrum helpers |
| `grid_interp.py` | 2-D / 3-D grid resampling |
| `grid_fit.py` | 3-D intensity cubes and FITS map fit |
| `map_fit.py` | Core FITS-to-grid fitting (`fit_fits_maps_to_grids_3d`) |
| `map_fit_extras.py` | Ratio grids, chi² analysis helpers for map fitting |
| `simline_spectra.py` | Model PV FITS spectra and PV diagrams |
| `cr_attenuation.py` | CR attenuation profiles and reference bands |
| `atten_compare.py` | Reference vs attenuated grid comparison (attenuation workflow, x-shift match, Plotly figures) |
| `obs_spectrum_fits.py` | Observational FITS spectra extraction and Gaussian fitting |
| `cube_viewer.py` | CLASS MATRIX / spectral-cube map + spectrum |
| `line_catalog.py` | Local 3 mm line list and optional CDMS / JPL queries |
| `smli_labels.py` | Line transition label formatting |
| `model_config.py` | JSON config scan and Model setup panel |

App shell (`prisma/shell/`): `desktop_window.py` (native window, `--install` menu
entry), `update_check.py` (version number, GitHub release check), `diag_chem.py`
(`python -m prisma.shell.diag_chem <chem_dir> [<overlay_dir>]`).

## Export

- **Download model (ASCII)** dumps the selected model's depth profiles
  (A_V, n_H, T_gas, T_dust and the relative abundance of every species).
- The camera icon on each plot saves a high-resolution PNG.

## Notes

- Profiles are read using fixed HDF5 dataset paths
  (`Local quantities/Positions`, `Local quantities/Gas state`,
  `Local quantities/Densities/Relative densities`) and the
  `Additional output/species involved` list, which aligns 1:1 with the density
  columns. Field column indices are resolved from `Metadata/Metadata` for
  robustness.
- State is held in a single server-side global (last loaded directory wins),
  matching the single-user, local-use design of the original tool. For a
  multi-user deployment, move `prisma/state.py` (`_grid`, caches) into
  `flask_caching` keyed by session.
