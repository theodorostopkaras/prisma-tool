# How the map fit works

The Map fit compares, pixel by pixel, your observed line maps with the model line
intensities of the loaded grid. The three fit axes (usually density $n$, FUV field
$\chi$ and cosmic-ray ionisation rate $\zeta$) are interpolated onto a regular mesh
(the *Grid size* $n_z \times n_y \times n_x$ and the *Interpolation method* above).
Each mesh point $\theta_k = (n, \chi, \zeta)_k$ predicts an intensity $I_\ell^{\rm mod}(\theta_k)$
for every fitted line or ratio $\ell$.

You can choose between two ways of turning that comparison into a result, with the
**Fit method** selector. Both use exactly the same data, errors and model mesh.

## 1. The common ingredient: χ²

For one pixel with observed intensities $I_\ell^{\rm obs}$ and errors $\sigma_\ell$:

$$
\chi^2(\theta_k) = \sum_\ell \left( \frac{I_\ell^{\rm mod}(\theta_k) - I_\ell^{\rm obs}}{\sigma_\ell} \right)^2
$$

- $\sigma_\ell$ is your error map or number for that line. If you leave the error blank,
  $\sigma_\ell = 0.2\,|I_\ell^{\rm obs}|$ (20 %).
- Observed ratios built from the lines get errors from the line errors added in
  quadrature: $\sigma_R = |R|\sqrt{(\sigma_a/a)^2 + (\sigma_b/b)^2}$.
- With an $N_{\rm H}$ map, observed maps and errors and every model intensity are
  divided by their column density first; ratios are unaffected.

This gives a χ² value at every mesh point: a 3-D χ² cube per pixel.

## 2. Method A: χ² minimum (default)

The best fit is the mesh point with the smallest χ²:

$$
\hat\theta = \arg\min_k \chi^2(\theta_k)
$$

If several mesh points tie, their χ²-weighted average is used.

**Uncertainties** (only with *uncertainty maps* ticked) come from the profiled χ²:
for one parameter, take the lowest χ² over the other two axes at each of its values,
and keep the values with $\chi^2 \le \chi^2_{\min} + 1$ (the 68 % interval for one
parameter). The σ map shows half of that range in dex.

This is fast and familiar, but it reports a single mesh point. When the data allow a
long valley or two separate solutions, that one point hides it.

## 3. Method B: Bayesian grid posterior

Instead of keeping only the best point, every mesh point is weighted by how probable
it is given the data. With Gaussian errors, the likelihood is

$$
\mathcal{L}(\theta_k) \propto \exp\!\left(-\tfrac{1}{2}\chi^2(\theta_k)\right)
$$

which is the same χ² as in Method A. Bayes' theorem combines it with a prior $\pi$:

$$
P(\theta_k \mid {\rm data}) = \frac{\mathcal{L}(\theta_k)\,\pi(\theta_k)}{\sum_j \mathcal{L}(\theta_j)\,\pi(\theta_j)}
$$

**Prior.** Uniform in $\log_{10}$ of each axis over the grid range ("every decade is
equally likely a priori"). On the mesh, each point is the centre of a cell whose
edges are the mid-points to its neighbours (the outermost cells extend half a step past
the first and last grid value). The prior weight of a point is its cell volume
$\Delta\log n\,\Delta\log\chi\,\Delta\log\zeta$, so uneven spacing is handled
correctly. An axis with zero or negative values uses a linear-uniform prior instead.

**Marginal posteriors.** To learn about one parameter whatever the other two are,
the posterior is summed over the other two axes, e.g. for density

$$
P(n_i \mid {\rm data}) = \sum_{j,\,k} P(n_i, \chi_j, \zeta_k \mid {\rm data})
$$

Each point's probability is spread evenly across its cell, so the cumulative
distribution is continuous and is read off at 16 %, 50 % and 84 %:

- **Value shown on the map:** the median (50 %).
- **σ map:** $\sigma = \tfrac{1}{2}(\log_{10} q_{84} - \log_{10} q_{16})$ in dex. For a
  Gaussian in $\log_{10}$ this equals its standard deviation.

**Edge probability.** The posterior probability in the outermost layer of mesh
cells (on any axis), between 0 and 1. High values mean the data push the solution to
the grid boundary: the true value may lie outside the grid, and the median and σ are
cut off by the grid range.

Because the grid is small (three axes), the posterior is evaluated **exactly** at every
mesh point. MCMC samples the same distribution approximately, so it is not needed here.

## 4. Reading the outputs

| Output | χ² minimum | Bayesian posterior |
|---|---|---|
| Parameter maps | best mesh point | marginal median |
| σ maps (dex) | Δχ² ≤ 1 profile, only with *uncertainty maps* | ½(q₈₄ − q₁₆), always |
| Edge probability | — | posterior mass at the grid edge |
| Reduced χ² map | χ²_min / dof | same (goodness of fit) |
| Corner plot at pixel | shown for the χ² analysis pixel | shown for the χ² analysis pixel |
| FITS prefix | `fitted_` | `fitted_bayes_` (header `FITMETH`) |

- **Compare each σ and edge map with its "prior alone" value** in the figure title.
  A σ close to the prior's means the data do not constrain that parameter; the median
  then mostly reflects the grid range. Expect this for ζ unless the line set includes
  CR-sensitive tracers (e.g. OH⁺, H₂O⁺, ArH⁺, HCO⁺/DCO⁺); [C II], [O I] and low-J CO
  depend only weakly on ζ.
- **Look at the corner plot at the pixel.** The diagonal shows each 1-D marginal (dotted:
  the prior; shaded: 16–84 %; dashed: the median). Each lower panel is the 2-D marginal
  of one pair of parameters, the third summed out, with contours around the smallest
  regions holding 68 % and 95 % of the probability (highest-posterior-density regions)
  and × at the pair of medians. A tilted or curved 2-D region shows a degeneracy, e.g.
  the $n$–$\chi$ valley; two separate islands show two solutions. The median of a
  two-peaked marginal may sit between the peaks, at a value neither solution supports
  (e.g. a low-$n$/high-$\chi$ and a high-$n$/low-$\chi$ branch): the × then lies outside
  the contours.
- **Find the line that fails with the per-species fit slices.** Under the species-contour
  overlay, one row per fitted line shows three planes through the χ² best fit (n–χ at the
  best ζ, ζ–χ at the best n, ζ–n at the best χ). Colour is the model grid, log₁₀(model);
  the solid line is model = obs, the dashed lines obs ± σ, and the open circle the
  best fit. A line whose solid contour (or ±σ band) passes through the circle agrees with
  the solution. One whose contour misses the circle, or that is flagged red *obs outside
  model range* (the whole grid never reaches the observed value), is the line pulling the
  fit; its χ² term at the best fit, ((model − obs)/σ)², is in the row title.
- **The reduced χ² still matters.** The posterior tells you which models fit *best*,
  not whether any of them fits *well*. If χ²_ν ≫ 1, the errors are too small for how
  well the model can match the data, and every σ is underestimated.
- **σ near or below about 0.3 of the grid step is a resolution limit,** not real
  precision: when nearly all probability sits in one cell, σ is set by that cell's
  width. Use a finer *Grid size* to check.
- **Pixels left blank** in the Bayesian maps are those where every mesh point is far
  off for at least one line (each χ² term is capped at $10^8$, about $10^4\sigma$): the
  posterior there would only repeat the prior, so no value is reported.
- **Edge probability depends on the grid spacing:** the outer layer is a larger share of
  a coarse grid. Compare with the prior-only value in the title.

## 5. What the uncertainties do and do not include

1. **Only the errors you give are used.** Absolute calibration (typically 10–20 %) is
   not added. It is shared by all lines from the same instrument, so it does not
   average down over lines; ratios of lines from the same instrument partly cancel it.
   PRISMA treats all errors as independent.
2. **20 % is an assumption,** not a measurement. Without error maps every pixel gets the
   same relative error and thermal noise is ignored; the posterior width reflects that
   choice.
3. **Lines and ratios built from the same lines are both fitted** when *create observed
   ratios* and *create model ratios* are ticked (the default). A ratio of two lines
   already in χ² adds terms but no new information, so both methods' intervals come out
   too narrow. For uncertainties, fit either the lines or the ratios.
4. **Model uncertainties are not included:** uncertain rates, the 1-D/clump geometry and
   a single PDR component along the line of sight. PDR models typically agree with
   each other only to within a factor of ~2.
5. **Beam and filling are not modelled.** Convolve maps to a common beam first. Beam
   dilution and filling factors below 1 bias the fit and are not part of the errors.
6. **Pixels are not independent.** Neighbouring pixels within a beam share information;
   do not combine per-pixel posteriors as if they were independent samples.
7. **Degrees of freedom.** With 3 lines and 3 parameters there are no degrees of freedom:
   χ²_min ≈ 0 says nothing about the goodness of fit and the posterior can be broad
   or degenerate. (PRISMA uses dof = max(N − 3, 1) for χ²_ν.)

## 6. Which method should I use?

- **χ² minimum:** a quick look and a direct comparison with earlier PRISMA or KoSens
  results.
- **Bayesian posterior:** whenever you quote a value with an uncertainty, when lines
  are few, or when you suspect degeneracies. It costs about the same as the χ² fit with
  uncertainty maps.
- **MCMC** would only pay off with more free parameters (e.g. a filling factor per line,
  $A_V$, viewing angle) or with a continuous model emulator instead of a grid.

## References

- Hogg, D. W., Bovy, J. & Lang, D. 2010, *Data analysis recipes: Fitting a model to
  data*, [arXiv:1008.4686](https://arxiv.org/abs/1008.4686): likelihood, posterior and
  marginalising over parameters you are not interested in.
- Sharma, S. 2017, ARA&A, *Markov Chain Monte Carlo Methods for Bayesian Data Analysis
  in Astronomy*, [arXiv:1706.01629](https://arxiv.org/abs/1706.01629): Bayesian
  inference and when sampling (MCMC) is needed.
- Pound, M. W. & Wolfire, M. G. 2023, AJ 165, 25,
  [arXiv:2210.08062](https://arxiv.org/abs/2210.08062): the PDR Toolbox (`pdrtpy`)
  fits $n$ and $G_0$ to line ratios either by least squares or by MCMC (`emcee`),
  giving the posterior of the parameters.
- Palud, P. et al. 2023, A&A 678, A198,
  [arXiv:2309.01724](https://arxiv.org/abs/2309.01724): a neural-network emulator of
  the Meudon PDR code, built so that the code can be used inside inference (e.g.
  Bayesian) procedures.
