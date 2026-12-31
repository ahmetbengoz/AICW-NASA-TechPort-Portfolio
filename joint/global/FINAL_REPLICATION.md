# Final ORD replication (31 December 2026)
This directory implements the joint portfolio revision and finite-population verification paper.
The exact Pareto DP is a small-instance solver; the archive incumbents are feasible candidate-path
heuristics, not globally optimal unless certified. The full-space bound optimises a relaxation over
all portfolios, independently of the candidate set. The adaptive bound further partitions
forecast slack and verification success probability. The risk guarantee is the one-shot
independent validation rule, not an empirical count of observed errors.

## Runs and entry points
- Original common-price full reproduction: run 52954642380 (commit 24318eb466e9ba3eef59ab299fabeaa26a143fb4).
- Heterogeneous replan: run 52967481444 (commit 250648d9df7467aedd2d49202dd81f4ca99cfd41).
- Factorial benchmark and first direct full-space bound: run 52973892681 (commit 2a1dc1906eef98ff615d883fa6e2deb82dd681e4).
- Adaptive full-space refinement uses the preceding run's verified artifact, pinned ballots, and
  refine_archive.py; see ord-refine.yml. It does not reselect plans using realised verification.
- The independent checks workflow runs supplied/heterogeneous.py, supplied/joint_dp.py,
  supplied/test_refine.py (which imports and runs supplied/test_dual.py), and preserves the
  source snapshot. For local execution set PYTHONPATH to joint/global (or use PYTHONPATH=..
  from supplied/). Earlier direct MILP and conic formulations are in supplied/.
- Run supplied/reconcile_ri.py INPUT_DIR OUTPUT_DIR [BASELINE_CI_DIR] on the four public Rhode
  Island 2024 files. The file names and public source are in the paper and offline supplement.
  The source files document selected records, not actual retrieval time or the quota-revision policy.
- supplied/archive_reselect.py BASELINE_CI_DIR reselects frozen plans; it is not raw-data
  reoptimisation. supplied/operational_evidence.py transcribes the older report-level counts;
  the original-file RI reconciliation supersedes the two 2024 proxy denominators.
- All prior and current archived results are preserved in the evidence bundle supplied with the paper.
  GitHub Actions artifacts are time-limited and should not be the only long-term archive.

Factorial flags aTSO: T permits net quota transfers, S permits extra local replacement pairs
(s=r-t), O permits the two non-proportional paths in addition to the predeclared proportional grid.
All use one common finite candidate pool, same costs and verification records. The margin policy
selects by forecast slack, the shortcut by the candidate-specific weighted economic upper bound,
the fee policy by action cost. These policies are selected without validation information.
