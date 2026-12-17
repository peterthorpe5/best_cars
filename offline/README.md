# Best Cars · offline edition

**[Best_Cars.html](Best_Cars.html) is the only file readers need.** On GitHub,
choose **Download raw file** (the down arrow) and open the saved file in a
modern browser with JavaScript enabled. If an attachment opens as a preview
or as text, save the original HTML and use **Open with** a browser.

Data, graphics, calculations and the Inter font are embedded. There is no
server, account, CDN or installation. Source links need internet access only
if you choose to visit them. Settings are held in the current tab; reloading
restores the defaults. Use **Save settings TSV** in the footer to record a run.

## Try it

1. Open **Find a car** (or press `/`), type *Corolla* and choose Toyota Corolla.
   Select **Why this score?**. Move ADAC to zero to see how the two inspections
   compare with the original score. **Reset** restores the weights.
2. Choose **Compare** for the T-Roc, Corolla and Audi Q2. Add or remove cars
   (up to six), switch to **Shared cohorts only**, or follow a registration year
   in **Across reports**. **Age profile** isolates a single car; **Restore
   comparison** brings back the previous list.
3. In **Failure rates**, select a source, report and age. The lowest rates
   appear first. Hover over a point, tap it or use Tab and Enter for the
   underlying observation. The **?** beside Wilson intervals works through
   actual counts. Press Escape to close help.
4. In **Explore**, try the age heatmap, mileage plot or source agreement plot.
   **Plot size** enlarges a chart or fits it to a small screen. **Save plot**
   downloads a vector image (SVG). **Data** searches the original observations
   and exports matching records across all pages as UTF-8 TSV.
5. **Guide** includes the definitions, assumptions, reviewed electric and hybrid
   labels, a repair budget calculator and links to the original sources.

## What the numbers mean

The starting snapshot is dated 12 October 2026. It contains 8,924 evidence
rows (6,731 Traficom, 1,224 TÜV and 969 ADAC) and 424 individual model
series. Some source labels cover multiple models; these are visible in Data,
but do not receive individual rankings. A model name can cover different
generations, engines and trim levels.

- Traficom gives Finnish inspection failures. The plot uses failures divided by
  tests and a two-sided 95% Wilson interval. The percentile calculation uses
  the published rounded percentage to match the Python pipeline.
- TÜV uses significant defects from German inspection tables reproduced by
  car-recalls.eu. ADAC uses German roadside breakdowns per 1,000 vehicles.
  Neither set provides the sample counts needed here for Wilson intervals.
  Average mileage is an odometer reading, not a distance-based failure rate.
- Only the latest embedded report per source feeds the ranking. Within a
  source, report, observation year and age or registration cohort, lower
  published rates earn higher percentiles. Ties use average rank. Groups with
  fewer than five entries have no percentile. Display filters do not redefine
  the original peers. For consistency with the published ranking the Finnish
  Cupra subtotal is in the baseline benchmark; use **Exclude Cupra subtotal**
  to remove it. The subtotal is never ranked as a car.
- Each source score averages the available cohort percentiles equally. The
  default shares are ADAC 50%, Traficom 25%, TÜV 25%. Sliders change relative
  weights, normalised to 100%. Zero removes a source. The initial filters are
  ages 2–15 (overlapping bands), 100 tests where known, two active sources
  and three observations. These are preferences, not estimates of precision.
- **Broad** ranks across differing coverage. It assumes a missing active
  source scores 50. The range uses 0 and 100 instead, including how rivals'
  missing results could change the rank. This is sensitivity to assumptions,
  not a confidence interval. **Matched** compares only cars with all active
  sources and identical cohorts. Singletons have no rank. Ranks from different
  groups are not comparable.

A score is not a probability or an estimate of vehicle lifetime. These are
cohort summaries, not individual vehicles tracked to disposal. This edition
has no national UK MOT dataset or live lookups. Example US safety record
counts, model family labels and editable repair assumptions do not enter the score.

## Maintaining this file

The HTML is the source as well as the release: styles, SVG symbols, JSON
snapshot, numerical engine and interface are inline. The embedded Inter font
includes its SIL Open Font Licence. No front-end build tool is required.
Keep the snapshot marker intact when editing.

From the repository root, use Python 3.11+ (standard library only) to rebuild
from the repository's `verified_data/current.json` and catalogues:

```sh
python offline/refresh.py
```

To prepare a candidate from a newer verified snapshot without replacing the
current edition:

```sh
python offline/refresh.py --data-dir "$HOME/best_cars_data" --output Best_Cars_candidate.html
```

The script does not download data. It checks the manifest, table checksums,
counts, units, cohort definitions and rate consistency before replacing the
JSON atomically. It expects the same three evidence sources and schema.
The safety section contains counts only. When releasing new data, update the
repository snapshot, regenerate the ranking references with the Python
pipeline, review definitions and update the dated regression fixture together.

### Maintainer checks

Run from the repository root. The JavaScript numerical tests use Node's
built-in test runner and the actual engine in the shipped file.

```sh
python -m unittest discover -s offline -p 'test_*.py'
node --test offline/test_engine.cjs
```

For an optional end-to-end test, use a development environment with Playwright
and Chromium available. Set `BEST_CARS_CHROMIUM` to use an existing executable.
The browser is put offline before opening the local file.

```sh
node --test offline/test_browser.cjs
```

The October regression tests compare the browser's scores, ranks and
missing-source bounds against [the broad table](../exploratory_ranking_with_gaps.tsv)
and the group membership, ranks and unranked cases against
[the matched table](../coverage_matched_preferences.tsv). Those two tests
are keyed to the evidence checksum; a different snapshot requires new references.
