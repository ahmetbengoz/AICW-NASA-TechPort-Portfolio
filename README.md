# Joint portfolio revision and statistical verification under group quotas and heterogeneous acquisition costs

**Version 4.0.0 — published 31 December 2026.** [Version DOI](https://doi.org/10.5281/zenodo.25838899) · [GitHub release](https://github.com/ahmetbengoz/AICW-NASA-TechPort-Portfolio/releases/tag/v4.0.0). See [final replication instructions](joint/global/FINAL_REPLICATION.md) and [release manifest](joint/global/RELEASE_V4.md). The final scientific source snapshot is commit `268b4bdb7854477fe7d078f6a4be523eebe8ea99`.

The study couples quota transfers, substitutions and stratified information acquisition with completion fallback under heterogeneous retrieval, setup and cancellation costs. Exact recursions and independent checks support the mathematical model; archive-scale incumbents are certified only where the full-space bounds close. The final matched ledger contains 23,520 policy replays and 1,680 planning certificates, of which 538 close. These are repeated retrospective experiments, not independent field deployments. The public audit data anchor cost scenarios, not observed municipal fees.

The tagged source tree contains the [public replication companion](https://github.com/ahmetbengoz/AICW-NASA-TechPort-Portfolio/blob/v4.0.0/ORD_Replication_v4.0.0.zip) at the repository root. Its Git blob hash and size match the locally verified archive. Cite the version-specific DOI [10.5281/zenodo.25838899](https://doi.org/10.5281/zenodo.25838899).

## Earlier common-price experiments

[Joint design: code, data instructions and checks](joint/README.md) · [Policy comparison](joint/policies.csv) · [Transfer limits](joint/limits.csv) · [Edition results](joint/editions.csv)

A retrospective replay of 180 local ballot files. The model selects a shortlist and district sample sizes together, with full completion if verification fails. Costs are illustrative. This is a simulated secondary review, not an official vote count. The joint experiment is **not** included in v3.1.0.

[Archived starts and refined allocation](joint/Extension.md) · [Matched controls, screening and boundary checks](joint/Audit.md) · [Matched results](joint/contrasts.csv)

Report the version of the experiment: the margin comparison is not an estimate of the advantage over a cost-aware approximation. See the matched experiment for that comparison.

[Expanded search, global completion and calibration](joint/global/README.md) · [Policy results](joint/global/main.csv) · [Optimality gaps](joint/global/bounds.csv) · [Cancellable work](joint/global/avoidable.csv)

## Earlier panel study

### When a project shortlist misses its target: Should a panel move more review slots?

[Reproduce the panel audit](PANEL.md) | [Tables and figure data](analysis/panel)

Eight participatory budgeting editions from Warsaw, Łódź and Zabrze form a
retrospective experiment with hypothetical review quotas. We evaluate a
frozen ranking against full ballot totals using only a partial count to
decide. We compare a fixed-tolerance check, simultaneous intervals,
historical allowances and a second planned count. The outcome is mean
local approval share, not actual funding or municipal welfare.

At a cap of 10% of review places, falling short on the pilot ranking was
not always a reason to increase the cap. Among 133 feasible misses, 107
could be repaired at the same group counts in hindsight. The other 26
required a different allocation. Updating the order from the partial count
recovered 84 of the 107. All 133 occurred in Warsaw. In a separate check
of three lists using a fresh count to about 80%, only two of those 84
local recoveries had sufficient evidence for the target before the final
tally. The broader update recovered 98 of 133, with eight confirmed.
These are replay counts, not independent elections. The other cities
exhibit feasible misses at different caps; see analysis/panel/recheck.csv.

The new three-city experiment is in scripts/panel_*.py and
scripts/plot_panel.py. The project keeps its original repository name to
preserve existing references. Prior TechPort analyses below are separate;
the previous Zenodo records do not cover the new analysis.

## Previous comparison: Warsaw test complement and TechPort

How much flexibility is needed, and how much can be justified without looking
at the evaluation sample? We study hypothetical review places, not funding
decisions. An allocation limit, a poor ranking and insufficient evidence call
for different responses.

**[Reproduce the two-case audit](AUDIT.md)** | [Results](analysis/audit)

- Warsaw: 72 district files, four editions, 5,210 proposed projects and
  391,381 approval ballots. The rules use a pilot sample and a validation
  sample. The remaining ballots evaluate the lists. Draws reuse ballots.
- TechPort: nine start cohorts, 6,131 records. A retrospective stress test
  asks whether the reference was meaningfully better in the first place.
  The original 299-row input DOI is not the DOI of this expanded analysis.

## Earlier study: transfer limits and disputed outcomes

This repository audits the minimum number of review places that must move
between programmes for a shortlist to match a reference. It separates
hindsight feasibility from the performance of a score-only selection rule.

**[Reproduce the transfer audit](MOBILITY.md)** — Python 3.12, pinned inputs,
executable instructions, exact tie ranges, independent optimisation checks
and [results](analysis/mobility). The public NPEX snapshot is linked at its
exact source revision and is not included in this repository.

The case uses 196 completed projects and a separate, non-overlapping set
of 6,131 TechPort records tested by start year. Both are retrospective.
Under a one-record stress test, a two-percentage-point tolerance and a
transfer cap of ceil(5% of review slots), the score-only rule meets the
target in nine of nine years with all programmes but only two after
omitting SBIR/STTR and refitting. This is not a forecast of NASA decisions.

## Earlier study: Programme mix and project selection in learned multicriteria shortlists

This repository supports a retrospective study of technology project screening
with a **fixed NASA TechPort extract**, not a prospective NASA funding model.
The composition audit uses the same 196 eligible projects for three endpoints.

## Run the composition audit

Use Python 3.12 and the packages pinned in `requirements.txt`, from the project root:

```bash
python -m pip install -r requirements.txt
python scripts/reproduce_composition.py --workers 3
```

This command fits the models, calculates and decomposes shortlist lift, performs
999 restricted permutations with refitting, drops each programme with refitting,
creates three figures and runs the scientific tests. It takes several minutes.
For methods, file definitions and interpretation see [COMPOSITION.md](COMPOSITION.md).
A separate replication of the **earlier** v3 analysis is described below.

**Key result.** At nominal 20% capacity, random test cohorts show mean attainment
lift 0.1176 for direct forest prediction. Under a candidate-reference decomposition,
0.1037 comes from programme composition and 0.0139 from within-programme selection.
Under proportional slots, a different allocation, lift is 0.0258. On unseen programmes
the pooled lift is −0.0574. These are associations in the extract, not causal effects.

**Citation.** Cite this analysis by its exact Git commit in addition to the v3.0.1
archive for the frozen input. DOI [10.5281/zenodo.23668280](https://doi.org/10.5281/zenodo.23668280)
identifies that earlier archive only. The older article, captions and seven figures
are retained for provenance. They do not describe the new results.

---

## Previous study: auditing learned criterion weights in technology portfolio screening

Reproducibility materials for an empirical audit of the conversion from
predictive feature importance to multi-criteria project scores. Version 3.0.0
separates predictive signal, importance stability and independent shortlist
outcomes. It does not propose a new AI or MCDM algorithm.

## Earlier v3 findings

The frozen NASA TechPort batch contains 299 released records, 201 completed
complete-case projects and 196 projects with positive planned gain for the
attainment outcome. It is not a representative census of the TechPort inventory.

Under training-only preprocessing, a planned-gain-only linear baseline obtains
random-CV raw-progress R² **0.576**, compared with **0.543** for the six-feature
Random Forest and **−0.050** when gain is removed. The forest has lower MAE than
the linear baseline, so no model is best under every loss.

In independently evaluated random candidate cohorts, selecting the top 20% by
planned gain gives mean raw-progress lift **1.259** TRL levels. Nested learned
WASPAS and MARCOS scores give **1.234** and **1.254**. Under attainment, learned
scores give lift **−0.032** and **−0.029**, while direct forest prediction gives
**0.118**. Programme and chronological results differ; no universally superior
screening policy is established.

Predictive importance, a reproducible coefficient vector and high local rank
stability therefore do not by themselves establish useful project selection.

## Reproduce version 3

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
python scripts/reproduce_all.py
```

The command runs the descriptive analysis, nested extension, 100 label
permutations per outcome, invariant tests and image-integrity checks. Expect
several minutes, depending on hardware. The numerical environment is pinned.
Reference metadata can be independently refreshed with
`python scripts/audit_references.py`; that optional command needs internet.

The legacy descriptive component alone is `python scripts/run_analysis.py`.
It does **not** reproduce the independent shortlist results by itself.

## Two evidential layers in v3

1. **Descriptive comparison:** Elastic Net, Random Forest, Extra Trees and
   histogram gradient boosting share five repeats of five-fold CV. Held-out
   permutation importance is propagated through WASPAS and MARCOS; outcome
   sensitivity and 5,000 local weight perturbations are reported.
2. **Independent shortlist evaluation:** each outer training pool contains a
   three-fold inner importance experiment. Candidate outcomes enter only after
   weights, category counts, scales and policies have been frozen. Random,
   programme-separated and strictly start-date-separated cohorts are evaluated.

Both layers are retrospective. The descriptive fixed-batch rarity feature and
the nested training-only rarity feature are deliberately distinguished. The
strict date split does not establish that training projects were completed or
their fields frozen at a historical decision date.

## Earlier v3 outputs

| Location | Contents |
| --- | --- |
| `data/raw/` | Frozen released records and API index |
| `scripts/reproduce_all.py` | Complete v3 entry point |
| `scripts/run_analysis.py` | Descriptive analysis with inner-pipeline Elastic Net tuning |
| `scripts/run_validation_extension.py` | Independent shortlists, ablations and label randomisation |
| `outputs/validation_extension/` | Nested profiles, cohort results, ablations and falsification tables |
| `outputs/revision_manifest.json` | SHA-256 hashes of all v3 analytical outputs and figures |
| `outputs/complete_results.zip` | Generated archive of every CSV, including unversioned detailed predictions |
| `figures/` | Seven SVG figure sources and regenerated opaque 600-DPI PNGs |
| `tests/` | Scientific and software invariants |
| `manuscript/final_blinded_manuscript.md` | Earlier v3 article source; filename retained for compatibility |
| `manuscript/reference_audit.json` | Verified DOI metadata, including corrected author lists |

Large detailed predictions, split memberships and raster figures are generated
by the entry point rather than all stored as loose Git objects. Compact
scientific results and SVG sources are versioned. Private submission letters
and author-contact files are excluded from the separate manuscript replication
package.

## Interpretation boundaries for v3

- Importance is predictive reliance, not preference, signed effect or causal importance.
- Shortlist lift is an observed proxy-outcome diagnostic, not welfare, financial return or the effect of funding a project.
- Directions for taxonomy, maturity and organisation counts are illustrative assumptions, not NASA judgements.
- Repeated folds overlap. Reported partition variability is not independent-replication confidence.
- Fixed-universe MARCOS ordering is weighted-additive ordering; agreement with another partly additive rule is not independent validation.
- The code strictly rejects truncated PNGs and writes complete opaque images atomically; it never silently pads missing rows.

## Archival versions of earlier work

Patch version **3.0.1** is archived on Zenodo:
[10.5281/zenodo.23668280](https://doi.org/10.5281/zenodo.23668280).
Use this version-specific DOI when citing the cleaned source archive. The
[GitHub release v3.0.1](https://github.com/ahmetbengoz/AICW-NASA-TechPort-Portfolio/releases/tag/v3.0.1)
freezes commit `4e8bd4684990aae5a150f6076a4c68fd22919e2c`.
It removes an internal working document and updates citation metadata. The
dataset, analytical code, numerical results and figures are unchanged from
v3.0.0. DOI registration updates on `main` do not alter the frozen release.

Version **3.0.0** is archived on Zenodo:
[10.5281/zenodo.23667988](https://doi.org/10.5281/zenodo.23667988).
Use this DOI when citing the v3.0.0 archive. The
[GitHub release v3.0.0](https://github.com/ahmetbengoz/AICW-NASA-TechPort-Portfolio/releases/tag/v3.0.0)
freezes the scientific revision at commit
`0bfe2a5383390add5f3ed58286bec4a8dae8812a`.

The original version
[10.5281/zenodo.18913422](https://doi.org/10.5281/zenodo.18913422)
and version 2
[10.5281/zenodo.21894218](https://doi.org/10.5281/zenodo.21894218)
preserve earlier analyses and do not contain the nested audit. Later documentation
updates on `main` do not change the frozen v3.0.0 archive. See
[ZENODO_RELEASE.md](ZENODO_RELEASE.md).

Code is MIT-licensed. NASA source records retain their source terms. NASA did not
participate in the study and the rankings are not NASA recommendations.
