# How to reproduce the programme composition analysis

Run `python scripts/reproduce_composition.py --workers 3` after installing the
pinned requirements with Python 3.12. This workflow does not download data.
Worker count changes parallelism across jobs, not seeds. The earlier workflow
`scripts/reproduce_all.py` reproduces the version 3 models; it is not needed here.

## Data

Use the frozen `data/raw/techport_projects_batch1.csv` (SHA-256
`904795730b4dd9df8a5d7e804729835ef852c646dae85fe85e66aab79e983d90`).
299 records, 286 completed, 201 complete/eligible completed, 196 with positive
estimated TRL gain. The 196 projects and 22 programme titles are common to all
three outcomes. Field names inherited from v3 include "planned"; these are
snapshot estimates, not verified initiation-time measurements.

- progress: current TRL minus initial TRL.
- attainment: progress divided by estimated gain (estimated end minus initial);
  the existing [0,1] clip is inactive for these observations.
- reached: current TRL at least the estimated end level.

## Allocation

At k = ceil(q times cohort size), split exact boundary ties evenly. The mean
outcome among selected projects minus the cohort mean is pooled lift. In each
cohort replace every outcome with its candidate programme mean and recompute
this difference to obtain mix. The selected mean of the residuals is within.
This is an exact accounting identity. Neither programme outcome means nor
test labels inform the scores. The programme-only comparator uses training
means with the training grand mean for unknown programmes.

Proportional allocation instead assigns each programme k times its candidate
share, ranking within it and splitting the final fractional slot. The result is
an expected allocation, not an actual fractional project. Its mix term is zero.
An outcome-sorted allocation with the same quotas is an ex post ceiling, not
a rule. A separate bound in strata.csv holds the original selected masses fixed.

## Files

Under `outputs/composition/`, raw units are TRL differences for progress and
fractions for the other outcomes. Multiply by 100 for percentage points.

- `summary.csv`: equal-cohort means of lift, mix, within, proportional lift,
  proportional ceiling and unconstrained ceiling. Designs: random (25), grouped
  without shared programmes (5), rolling with end before origin (4).
- `strata.csv`: random 20% split by programme, estimated gain and joint strata.
- `blocked_summary.csv`: 999 within-programme-by-gain shuffles for the first
  five random folds of the direct forest with refitting, upper-tail comparison.
  Only 81 observations in 9 cells have variable attainment. Exchangeability is
  a sensitivity assumption; upper tails are exploratory.
- `deletion.csv`: omit one programme from both sides of the first five fixed
  random splits, refit both rules, recalculate capacity, average across folds.
- `checksums.json`: hashes of raw input and all generated CSVs in this workflow.
  Floating-point differences are possible across platforms.
- Regenerated details: `folds.csv` (4,284 rows), `weights.csv`,
  `allocations.csv` (scores and masses at 20%), `deletion_folds.csv` and
  `blocked_draws.csv`. Graphics: `figures/composition/Fig1` through `Fig3`,
  drawn independently in EPS, PDF and 600 dpi JPEG from the calculated data.

## Read the results

The random test folds overlap across repetitions. No inference treats them as
independent studies. The cohort composition component depends on the grouping
and can be nonzero even when programme is excluded from a model. A singleton
cannot support a within-group comparison. Balancing evaluation groups is a
diagnostic, not a normative claim about any programme. Historical field versions,
unselected proposals and budget or causal outcomes are unavailable.

Version 3.0.1 on Zenodo is the upstream archive. For the new computation use
the exact commit containing this file, not the older DOI alone.
