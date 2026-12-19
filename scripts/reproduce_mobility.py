"""Reproduce the shortlist transfer audit; see MOBILITY.md for the pinned ZIP."""
from pathlib import Path
import argparse,subprocess,sys
import audit_shortlists as core
import archive_cohorts, mobility_audit, mobility_checks, mobility_placebo, mobility_verify
import mobility_policy, mobility_figures, mobility_ties
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('archive',type=Path)
    parser.add_argument('--workers',type=int,default=3)
    args=parser.parse_args()
    core.run(args.workers)
    archive_cohorts.run(args.archive,args.workers)
    for step in (mobility_audit,mobility_checks,mobility_placebo,mobility_policy,
                 mobility_verify,mobility_ties,mobility_figures):
        step.run()
    subprocess.run([sys.executable,'-m','unittest','discover','-s','tests','-v'],
                   cwd=core.ROOT,check=True)
    print('Audit complete; see analysis/mobility and figures/mobility.')

