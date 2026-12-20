# Quota audit: replication guide

A slot means one place on a review list. Neither illustration models a funding
decision. The two applications use different sources of uncertainty. Their
outcomes and success rates must not be pooled.

## Reproduce from the repository root

Use Python 3.12 and requirements.txt. Place the [NPEX ZIP](MOBILITY.md) in
the parent directory as described there (SHA-256 verified by the reader).
The Warsaw inputs are part of the Pabulib test data archived in
[COMSOC-Community/pabutools](https://github.com/COMSOC-Community/pabutools/tree/654111ee2adc370573edb772f718e1c5ac87cfe1/tests/pabulib/All).
Use byte-preserving checkout; the ballot reader verifies a combined checksum
of filenames and SHA-256 digests for exactly 72 files. Check each source's
own terms. We do not redistribute these inputs or individual ballot records.

```bash
python -m pip install -r requirements.txt
git clone --filter=blob:none --no-checkout https://github.com/COMSOC-Community/pabutools.git ../pabutools
git -C ../pabutools -c core.autocrlf=false checkout 654111ee2adc370573edb772f718e1c5ac87cfe1 -- tests/pabulib/All
python scripts/ballot_audit.py ../pabutools/tests/pabulib/All
python scripts/archive_cohorts.py ../output_techport_scraped.json.zip --workers 3
python scripts/techport_audit.py
python scripts/plot_quota_audit.py
python -m unittest discover -s tests
```

The previous transfer tables are included in analysis/mobility. To rebuild
those as well (including tie envelopes and independent HiGHS comparisons)
follow MOBILITY.md. A legacy composition check additionally uses
`python scripts/audit_shortlists.py --workers 3` if folds.csv is absent.
Keep local_mobility private; outputs there include project-level scores.
Figures are written directly as EPS, PDF and white-background JPEG in
figures/audit. Parallel numerical libraries may be limited to a single thread.

## Warsaw: a controlled replay on fixed ballots

A district ballot is sampled as one unit. No voter attributes are used. The
parser matches raw project totals and counts one repeated mark only once in
Wola 2022. Different editions are separate decisions. For each edition and
draw 0–99, NumPy default_rng receives [20261220, edition, draw]. Within each
district, floor(10%) is pilot, floor(30%) validation, the rest test. Replay
summaries are descriptive, not independent samples of cities or years.

k = ceil(20% of projects); proportional district places use largest remainders.
Pilot shares rank projects, then numeric ID ascending. Moving the strongest
remaining outsider in and weakest unlocked incumbent out traces a path from
the local top lists to the pooled pilot reference. Stop at that reference.
The score is mean district approval share over selected projects. A loss is
reference minus proposal; fractions, not percentage points. For a test-only
optimum use test shares but keep the same reference. A cap applies to net
group movements, not to the identities changed within groups.

- warsaw_inputs: counts and variation. warsaw_paths: draw zero, loss by
  transfer count; bound is test hindsight, radius is added to validation.
- warsaw_means: mean over draws, with nearest order-statistic percentiles
  (suffixes 5 and 95); warsaw_first: draw zero. D copies the reference;
  needed is the minimum in hindsight; first_rule is the first actual path
  success on test; naive uses pilot only; empirical uses validation only;
  certified uses the one-sided upper bound. These are counts **before**
  applying the materiality gate or the cap. eligible indicates the gate;
  issued_sum divided by eligible gives mean count among qualifying draws.
  *_fail refers to the test loss at the chosen index; false_gate checks
  whether the starting list already passed. headroom is best pooled test
  value minus reference. zero counts unrepresented districts; tie is the
  pooled pilot boundary multiplicity (interpret for the main case).
- warsaw_caps and warsaw_caps_first: cap is percent of k, b rounded up.
  infeasible/misses/meets evaluate the list at min(b,D); certified instead
  counts qualifying proposals at or below b, not necessarily at b.
- warsaw_forward: all earlier editions only. For each past draw find the
  first index of an entirely passing test suffix. fixed uses the largest
  such fraction of k; buffer adds the largest nonnegative historical
  shortfall of the pilot count as a fraction of k. Round up and truncate
  at D. These are descriptive benchmarks, not confidence bounds.
- Variants: floor keeps ceil(q/2) places in every district for both paths;
  volume multiplies project shares by district ballots / largest district
  ballot count. small/large use 10/30% of projects. Pilot sizes 1/30% and
  tolerances 0.005/0.02 are separate one-at-a-time changes.

### One fixed specification and one split

Only unmatched projects matter. In district h, X is the number of approvals
of reference-only projects minus approvals of list-only projects on a ballot.
Let w be the district multiplier (normally 1), N post-pilot ballots, m
validation ballots, c the pilot mean of X, W the sum of unmatched counts on
each side separately capped at 15. Set a=wN/[km(N-m)], M=max(aW),
Q=sum a² sum_validation (X-c)² and P=sum a² m var_pilot(X) with population
denominator. For tail probability delta let L=log(1/delta), t=max(1.25M,
M+sqrt(P/(2L))). Use radius L*t+Q/[2(t-M)] or zero for identical lists.
For a lower bound at zero use delta=.025. For each upper bound b<D use
delta=.025/D. Select the first passing upper bound only if the lower bound
at zero exceeds tolerance and the cap permits the proposed list. Otherwise
abstain. D=0 needs no change. No monotonicity of realised losses is assumed.

For validation draw i (one-based), let mu_i be its conditional mean.
The test minus validation contrast is the sum of wN/[km(N-i)] times
(mu_i-X_i). A product of factors 1 + wN(c-X_i)/[tkm(N-i)] divided by
the exponential of the corresponding conditional mean increment has
expectation at most one. Apply log(1+z) >= z-z²/[2(1-|z|)], then Markov,
and reverse signs for the lower bound. Union across the two tails as above.
The 5% bound concerns any erroneous assertion in this experiment conditional
on the pilot, not errors conditional on issuance and not future voter pools.
bonf uses paired Hoeffding ranges instead; unpaired uses width 30 everywhere.

## TechPort: retrospective stress only

See MOBILITY.md for eligibility, historical features and earlier comparisons.
The anchor is the additive shortlist. For each reference fix group counts
from the anchor and re-rank internally by that reference score. An outcome
correction applies to both lists. A guard greater than .02 means the reference
beats the original anchor even under the specified stress. This screen uses
outcomes and is not a forecast. NASA files use **advantage** for gap fields
(proposal minus reference), the negative of shortfall.

- nasa_references: annual scenario, materiality, exact and tolerant minima,
  first success of the score path, and alternative comparators.
- nasa_caps: forest results with one possible current-level correction.
- nasa_example: 2016 optimum and score paths. nasa_stress: also vary the
  number and magnitude of corrections, revise planned end levels, or move
  one whole programme's current levels coherently up or down with clipping.
  The last scenario evaluates the fixed list; it is not an independent-item
  worst-case optimiser. No correction scenario refits scores.

Pabulib: Faliszewski et al. (2023), doi:10.24963/ijcai.2023/297.
NPEX: [source revision](https://github.com/YZ1GO/M.EIC003_PRI_PRJ/tree/293b50254113fec921fae200442c3d8783ef92f6).
The earlier Zenodo DOI 10.5281/zenodo.23668280 does not archive this audit.
