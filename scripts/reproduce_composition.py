"""Run the composition audit independently of the earlier descriptive analysis."""
import argparse
import hashlib
import json
import subprocess
import sys
import audit_shortlists
import blocked_check
import programme_checks
import plot_composition
from audit_shortlists import ROOT, OUT, RAW

def manifest():
    files = [RAW, *sorted(OUT.glob('*.csv'))]
    entries = {str(f.relative_to(ROOT)): hashlib.sha256(f.read_bytes()).hexdigest()
               for f in files}
    (OUT/'checksums.json').write_text(json.dumps(entries,indent=2)+'\n')

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=3)
    args = ap.parse_args()
    audit_shortlists.run(args.workers)
    blocked_check.run(args.workers)
    programme_checks.run(args.workers)
    plot_composition.run()
    subprocess.run([sys.executable,'-m','unittest','discover','-s','tests','-v'],
                   cwd=ROOT,check=True)
    manifest()
