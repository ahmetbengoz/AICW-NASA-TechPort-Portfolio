# Three-city audit: replication guide

This experiment asks whether a **partial count** can support a review list
relative to the **full count** of the same fixed ballots. Actual project funding
is not modelled. This is separate from AUDIT.md, which uses a test complement
in Warsaw and a different outcome in TechPort. Do not mix the denominators.
There is no preregistration. The cities and specifications were chosen retrospectively.

## Sources and run order

Python 3.12; install the pinned packages. Obtain the original .pb files from
[COMSOC-Community/pabutools](https://github.com/COMSOC-Community/pabutools/tree/654111ee2adc370573edb772f718e1c5ac87cfe1/tests/pabulib/All).
These files are part of Pabulib (Faliszewski et al., IJCAI 2023,
doi:10.24963/ijcai.2023/297). Their terms apply. We do not include raw files.
From the repository root:

```bash
python -m pip install -r requirements.txt
git clone --filter=blob:none --no-checkout https://github.com/COMSOC-Community/pabutools.git ../pabutools
git -C ../pabutools -c core.autocrlf=false checkout 654111ee2adc370573edb772f718e1c5ac87cfe1 -- tests/pabulib/All
python scripts/panel_audit.py ../pabutools/tests/pabulib/All --workers 3
python scripts/panel_ledger.py ../pabutools/tests/pabulib/All
python scripts/panel_controls.py ../pabutools/tests/pabulib/All
python scripts/panel_recheck.py ../pabutools/tests/pabulib/All
python scripts/panel_timing.py ../pabutools/tests/pabulib/All
python scripts/plot_panel.py
python -m unittest discover -s tests
```

The previous composition workflow's folds check is conditional on its output
being present. To include it, run `python scripts/audit_shortlists.py --workers 3`
before the tests. The new source files use helpers from ballot_audit.py but
do not run its separate analysis. To use split source directories, pass
--other OTHER to panel_audit.py and a second positional path to panel_controls.py, panel_recheck.py and panel_timing.py.
The Warsaw files remain in the first directory. Keep local_mobility private.

For each selected edition take every nonempty area suffix (excluding
citywide files). Sort filenames and use Warsaw 2020/21/22/23, Lodz 2020/22,
Zabrze 2020/21, in that order. The SHA-256 of concatenated UTF-8 filenames,
a NUL after each name, and its binary SHA-256 digest is
52a30bf90275b0273dcc853db86e8d7b56c367002f66ef640d347505c2ffaa1b.
We verify counts and mark totals before counting one duplicated mark once
in Warsaw Wola 2022. No voter identifier, age or demographic field is used.
Ballot rows are the units, not unique people.

## Decisions and estimand

Quota q uses largest remainders proportional to project numbers. Order ties by
file order for quotas and increasing project ID for rankings (numeric in Warsaw;
text elsewhere). Sampling uses NumPy default_rng([20261220, edition, draw])
in each city, permutation within area, sizes rounded down independently.
Scores are local approval shares, averaged across k selected projects.
k is rounded up; B is the transfer cap, rounded up separately. A net change
of one seat between two groups counts once. Moving within a group costs zero.

H is the least feasible movement with full outcomes, P the first full-count
success along the original pilot path, D the number of transfers to the pooled
pilot reference. Neither H nor P is available at the time of the decision.
The reference is never refitted with validation. The main rule uses
**ordered_J and ordered_C**: a lower and upper limit on P at one fixed tolerance.
The columns J and C without prefix are a separate simultaneous-band comparator.
Zero tolerance is not the main setting. The first reason to transfer is that
the existing list loses more than the very same acceptable shortfall.

For a signed difference X on a ballot (reference-only minus proposal-only
approvals), let T be all ballots, u pilot, N=T-u, m validation, and c the
area pilot mean. Replace the unobserved post-pilot mean by the validation
mean. The area's contribution to estimated loss is
(u*c + N*validation_mean)/(k*T). Define a=N/(k*m*T), W as the sum of
the unmatched project counts on each side separately capped at the ballot
limit, M=max(aW), Q=sum a² sum_validation (X-c)² and P0=sum a² m var_pilot(X)
(population denominator). For tail level delta put s=log(1/delta),
t=max(1.25M,M+sqrt(P0/(2s))). The radius is s*t+Q/(2*(t-M)), zero for
identical lists. All totals and maxima here run over areas.

The ordered lower check starts at zero and stops at the first lower limit
not strictly above tolerance. The upper check starts at D-1 and works
backwards, stopping at the first upper limit above tolerance. The reference
passes exactly. Use delta=.025 in each direction. The first true null in
each fixed order is determined by the full finite population and pilot.
Wrongly crossing that null costs at most delta; union over both directions.
No pointwise band for all losses is implied. Never choose the tolerance or
test order after seeing validation. For the entire-band alternative, use
delta=.025/D on each side before D. For D=0 keep the list.

If ordered_J=0 retain; else if ordered_C<=B support the specified list;
if ordered_J>B exclude this ranking at this cap; otherwise open. Exclusion
is not a statement about all possible lists. The two-look protocol uses
a separate 2.5% allocation per look and half of it per direction. It obtains
more ballots only for open cases and uses the same pilot and a nested prefix
of the post-pilot permutation. No adaptive repeated testing is implied.

## Output map: analysis/panel

Fractions, not percentage points, unless a column name indicates otherwise.
Each main edition has 100 replays. The replays share the ballots.

- inputs: totals by edition. first, paths: draw 0 at main settings. In paths,
  fixed_upper and fixed_lower are pointwise statistics in fixed-order tests,
  not a simultaneous band. upper/lower are the simultaneous alternative.
  example_ledger gives district counts for Warsaw 2023 draw 0; no project
  or voter attributes are exported.
- editions: means by edition; ordered_ fields are primary. Suffix numbers
  5 to 30 are percentage caps; ord_ marks ordered decisions. Unprefixed
  support, exclude, open, retain and band fields refer to simultaneous
  bounds. single is a prespecified cap-only check. naive uses pilot, plain
  uses extrapolated shares without a margin. never is H>B, miss is a
  feasible failure at the cap, path_miss means H<=B<P. ordered_copy
  indicates equality to D. ordered_gate suffixes are thresholds in
  thousandths. Counts C are computed before imposing the cap or gate.
- decisions: joint counts of partial-count verdicts and full-count truth.
  Omitted cells are zeros. truth is defined by H, P, B; a later cap need
  not improve the score of the list at that cap.
- repair, repair_draws: all 133 cases with H<=B<P at the 10% cap. local_loss
  uses the exact count vector at B; local_swaps is -1 if infeasible. along_loss
  tries all pilot-induced count vectors through B, reranking with full scores.
  controls, rescues: only observed ballots are used to choose alternative
  lists. These alternatives are evaluated against the same fixed reference.
  They do not inherit guarantees from the original ranking.
- recheck: totals per 100 draws per edition and cap, using the same orders
  for all six caps. All three lists are fixed before the new check. The
  original list at the cap (pilot), local update (local) and full update
  subject to the cap (both) are formed as in controls. Keep the pilot
  reference. For this alternative protocol only, treat the first 10% + 30%
  as known; use the next floor(.7T)-floor(.3T) for fresh evidence. Apply
  the one-sided upper formula above with u reset to the known sample size,
  M, Q and pilot variance recomputed with that split and tail .05/3 for
  each list. This covers the three comparisons at ONE fixed cap, not
  adaptive cap choice, all cities or a joint test with the ordered search.
  It checks only the relative loss, not the need to transfer.
  miss counts H<=B<P. same, earlier and other partition miss by whether
  perfect rearrangement can work at B, only at earlier path counts, or
  requires off-path counts. Suffixes: ok passes at final tally, new counts
  incoming projects relative to the pilot list at the cap (sum over 100
  replays), loss is a newly failed list, rescue an actual success among
  misses, support is fresh upper limit <=.01, wrong is false support,
  confirmed is a supported rescue. either_confirmed is the union for both
  updates, counting each replay once. Repeating across caps is descriptive.
- history: previous editions in the same city only. For each draw use the
  start of the passing suffix minus naive, divided by k. Take the positive
  maximum over previous draws, multiply by current k, round up and add to
  the current naive count (clip at D). fixed uses the maximum previous
  suffix fraction directly. controls.matched_buffer uses just one draw
  per previous edition, matching the current draw index. First editions
  have no history; blanks are intentional.
- staged, staged_first: error split across two planned looks, plus late_only
  (one look at 80% with the whole error budget). Read counts include the pilot.
- grid: 3 capacities by 3 pilot/validation fractions by 3 tolerances, first
  20 draws per edition. tolerances and floor: all 100, floor locks ceil(q/2)
  and changes both reference and alternatives. error_budget: direction
  splits and risk levels, plus a bounded-range alternative. ordered_bad is
  a false lower prefix or upper suffix claim, not just a failed issuance.
  exceptions identifies the recorded error in a tighter-tolerance run.
  No experiment-wide guarantee is claimed.

The figure script draws vector PDF and native EPS directly plus 600 dpi
JPEGs. The repository name reflects the earlier TechPort study. The
original Zenodo DOI does not identify this three-city analysis.

## Timing and workload sensitivity

Run panel_timing after the primary audit and recheck. Each setting uses
all 800 draws at the 10% cap. The local list is frozen at ~40% in every
case. With read_pct r and known_pct p, use the prefix through p as known
and the increment from p to r as validation for the remainder. The exact
prefix through x is floor(.1T)+floor((x-10)T/100) in each area. The pilot
reference and all list memberships stay fixed. lists=1 tests this local
list alone at .05. lists=3 uses .05/3 for its test as in recheck; only
the local arm is evaluated in timing. Each plan is a separate one-look
alternative. Do not select among them after seeing the results.
The split with just five fresh percentage points is exploratory, chosen
after observing the original results, not a recommended stopping rule.

timing.csv gives sums per 100 draws: ok = local list passes on full tally;
passes = supported by the upper check; wrong = supported but fails on
full tally; rescue = ok among pilot-path misses with a feasible alternative;
confirmed = rescue and passes; open = not supported. extra_read sums the
nominal remaining percentage points for open cases under a hypothetical
full-count fallback. Divide by the number of draws, then add read_pct
for mean nominal read percentage, ignoring area rounding.
workload.csv contains the 84 recovered cases for the original check;
changes = incoming projects, local_swaps = minimum with full information,
margin_pp = tolerance minus realised local loss in percentage points.
To reproduce the rounding check, subset repair_draws.csv to local_swaps
below zero and compare 100*local_loss to 1 after rounding to two decimals.
