# Transfer limits: inputs and reproduction

This is a retrospective, post hoc screening study. It does not reconstruct grant
decisions. Use Python 3.12 and the packages pinned in requirements.txt.

## Inputs

1. The repository's frozen 299-row input (earlier archive
   https://doi.org/10.5281/zenodo.23668280). Of these, 196 completed projects
   are eligible. Original workflow details: [COMPOSITION.md](COMPOSITION.md).
2. A public, separately collected extract from the same TechPort system:
   [NPEX](https://github.com/YZ1GO/M.EIC003_PRI_PRJ/tree/293b50254113fec921fae200442c3d8783ef92f6).
   Download [output_techport_scraped.json.zip](https://raw.githubusercontent.com/YZ1GO/M.EIC003_PRI_PRJ/293b50254113fec921fae200442c3d8783ef92f6/data/output_techport_scraped.json.zip)
   and keep the ZIP outside this repository. SHA-256:
   2b67734190aed268bd5dddf56e53d5f1deba6950c20466ede80933954134310c.
   The script reads only project-level fields and organisation counts. The
   third-party archive and individual records are not redistributed here.

From the repository root, with the ZIP in the parent directory:

```bash
python -m pip install -r requirements.txt
python scripts/reproduce_mobility.py ../output_techport_scraped.json.zip --workers 3
```

This regenerates the first sample's policy scores, prepares and fits both archive
panels, computes every transfer profile and check, plots figures and runs the tests.
The separate 999 outcome shuffles cited as historical diagnostics are saved in
outputs/composition/blocked_summary.csv. Regenerate those, if desired, with
`python scripts/blocked_check.py --workers 3`. The current **partition** placebo
is a different exercise; it is run by reproduce_mobility.py.

## Reading the files in analysis/mobility

All values are fractions, not percentages, unless they are counts. A is the
importance sum; R is the direct forest. All integer lists use descending score
then ascending project ID. The list size rounds up. Group labels are the exact
programme strings in each input. A place moving between two programmes counts
once. An unlimited change of projects within the same counts costs zero.

- archive_flow.csv: cumulative filters, 16,619 to 9,378. In the retained snapshot
  6,131 distinct records start in 2015–23. No claim that end date means completed.
  No original ID or normalised project title is retained. The pin identifies the
  source revision, not the date when every field first became observable.
- archive_weights.csv: signed loss increases are averaged, then clipped below
  zero and normalised. These weights are not preferences.
- cohorts.csv: random, grouped, rolling (original), archive, noSB (omit the
  combined SBIR/STTR programme and refit). q is the nominal review percentage.
  The A, R, forest_at_A, sum_at_R columns give the crossed outcomes. mix_shapley
  means the effect of replacing counts averaged over two orders. This is not the
  reference decomposition in policies.csv. distance counts necessary transfers
  to copy R; different counts changed identities. zero, one, two, fivepct and
  box are first feasible budgets for no, one, two, ceil(k/20) or all relevant
  corrections. Suffixes: _fixed = best signed gap at zero transfers, _slack =
  first feasible budget allowing a .02 shortfall in means, _nonconcave =
  an increase in successive gains. forest_need is the first nominal crossing
  on the fixed forest priority path, not an ex ante budget recommendation.
- policies.csv: candidate-reference decomposition and proportional evaluation,
  sharing exact cutoff ties equally. boundary is the fraction of tied cutoffs.
- bounds.csv: bracketing the required budget via the surplus-group deficit.
- envelopes.csv: worst/best nominal metric difference and programme distance
  over independently resolved boundary ties (not central quantiles).
- ties.csv: 250 common-priority lotteries per year, nearest empirical quantiles.
- score_policy.csv and policy_ties.csv: performance without observing test
  outcomes when choosing projects. Percentages apply to review places; protected
  = worst signed gap with one correction. hit counts years meeting a .02 tolerance.
- partition_check.csv: size-preserving random programme labels; scores and lists
  stay fixed. heterogeneity.csv: refit on the seven varying original programmes,
  selected post hoc. milp.csv: independent HiGHS formulation at the first
  feasible budget and its predecessor if positive; compare against saved profiles.

## Verification and scope

Tests compare all budgets against explicit scenario/list enumeration on small
instances, test cancellation on common projects, and check exact tie-distance
limits by enumeration. Local intermediates (including the filtered archive,
predictions and 250 draws per year) go to local_mobility/; plots go to
figures/mobility/ in PDF, EPS and JPEG. Small platform-dependent rounding
differences can change marginal ties. All scenarios keep training data, scores,
the anchor counts and the reference identities fixed.

The two panels share a reporting system. The reduced archive is nested in the
larger one; it is a sensitivity analysis, not a third independent data set.
The 2026-10 Zenodo archive predates this analysis. Cite the exact Git revision
of this code separately. No release DOI is assigned here.
