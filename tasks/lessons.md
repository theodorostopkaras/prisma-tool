# Lessons learned (agent + human)

Append short, actionable patterns after corrections.
Format: date — mistake — rule that prevents it.

## Entries

- 2026-11 — Tab CSS targeted `#main-tabs > div:first-child`, which in Dash 4 is the first
  tab, not the tab bar, so the tab groups fell back to Dash defaults. Check the rendered
  DOM before writing Dash CSS selectors.
- 2026-11 — Dash 4.2 `dcc.Input(type='number')` with `min` but no `max` blanks the box.
  Always give both (`NUM_INPUT_MAX`); `tests/test_number_inputs.py` guards it.

- 2026-11-11 — Added the H2 + CR → H2+ edge to the H3+ network but only checked the edge list, not node placement; H2 stayed in the downstream column so the arrow ran backwards and the user still could not see the path. — For network-graph fixes, verify the rendered layout (node rank / x position), not just that the edge exists.
- 2026-11-13 — Explained the 3D-fronts C⁺/C 1/e threshold (Gaches et al., arXiv:2608.04116) by guessing at the paper's reasoning without reading it. — Before basing an idea, definition or threshold on a published work, or explaining one already cited in the code, read the relevant sections of the paper and point to section/equation; if it can't be accessed, say so instead of guessing.
- 2026-11-15 — Used a native `<datalist>` for the Map-fit line names; in the PRISMA Qt WebEngine window its popup does not scroll, so long key lists were unusable. — For pick-from-list controls use `dcc.Dropdown` (in-page, scrolls, themed), never native `<datalist>` / `<select>` popups.

- 2026-11-16 — Bayesian map-fit plots never appeared: `posterior_marginals_at_pixel` read axes from grid keys `x/y/z`, which only my synthetic test grids used (the app keys meshes by `grid_naming.PARAM_MESH_KEYS`), and the KeyError in the figure step blanked the whole callback. — Rule: synthetic test grids for map fit use `PARAM_MESH_KEYS` names, and code takes fit axes from the fit result (`axis_values`), never from guessed dict keys.
- 2026-11-19 — Asked for "% of the total per reaction … plot the number of reactions", I built a single-model bar chart; the user wanted those shares across the grid (n / χ / ζ slices, like the normalized heating/cooling figure) to see which reaction dominates in which regime. — Rule: for a new Chemistry/Thermal diagnostic, ask or check first whether it is per model or across the grid; "regimes", "slices" or a reference to a grid figure means the grid-integrated, panel-by-parameter form.
- 2026-11-19 — User reported fill areas with no legend entry; I checked on a 9-channel grid, found every colour listed and blamed faint swatches. Real cause: the two stacked legends (heating/formation top, cooling/destruction bottom) overlap once there are many entries, hiding rows; colours also repeated past 20 reactions. — Rule: reproduce legend/colour reports at realistic entry counts (≥ 25 entries, top-N large), and check legend boxes for overlap, not just that each trace has a legend entry.
- 2026-11-19 — Added "Group by partner" for reaction shares without checking that it changes the plot; formation grouped by reactant pair was ~identity (135 → 135 reactions) and the top destruction channels were single reactions already, so only colours moved. — Before shipping a grouping/aggregation option, print reactions → groups counts and the top-N before/after on a real grid; if the top layers do not change, the grouping is too fine.
- 2026-11-27 — Asked to stop the Load-page boxes growing with long paths and make them "a bit smaller", I capped the width (max-width 1100px); the user wanted full page width kept and only the height reduced. — Rule: when "smaller" is ambiguous, keep the existing width/fill behaviour and change only the dimension the complaint is about, or ask which dimension.
