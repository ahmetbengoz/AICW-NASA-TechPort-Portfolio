"""Reconcile public 2024 Rhode Island retrieval manifests and selections.
No vote selections, audit sequence, actual time or costs inferred from retrieval files.
Run: python reconcile_ri.py INPUT_DIR OUTPUT_DIR [BASELINE_CI_DIR]
Standard library only (optional frozen plan analysis also standard library).
"""
from pathlib import Path
import csv, collections as C, statistics as st, json, hashlib, zipfile, xml.etree.ElementTree as ET, sys, math
src=Path(sys.argv[1]);out=Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=True)
files={'district_manifest':'B RI2024-Rep 28-manifest.csv','district_retrieval':'ballot-retrieval-State-of-Rhode-Island-11-5-24-Representative-28-Ballot-Polling-Audit-2024-11-19T00_05+00_00.csv','state_manifest':'B RI2024-General-manifest-11-14-24.xlsx','state_retrieval':'batch-retrieval-State-of-Rhode-Island-November-5-2024-General-Election-Presidential-Audit-2024-11-19T00_04+00_00.csv'}
def csv_read(p):
 with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f,delimiter=';'))
def excel_read(p):
 # Read scalar values from the single source sheet, preserving string identifiers.
 ns={'s':'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
 with zipfile.ZipFile(p) as z:
  ss=[''.join(t.itertext()) for t in ET.fromstring(z.read('xl/sharedStrings.xml'))];rows=[]
  for r in ET.fromstring(z.read('xl/worksheets/sheet1.xml')).findall('.//s:row',ns):
   a={}
   for c in r:
    v=c.find('s:v',ns)
    if v is not None:a[c.attrib['r'].rstrip('0123456789')]=ss[int(v.text)] if c.get('t')=='s' else v.text
   if a:rows.append(a)
  assert [rows[0][c] for c in 'ABCD']==['Batch Name','Total Ballots','Container','Tabulator']
  return [dict(zip(['Batch Name','Number of Ballots','Container','Tabulator'],[r[c] for c in 'ABCD'])) for r in rows[1:]]
def norm(x):
 s=x.strip();return str(int(s)) if s.isdigit() else s
# The retrieval software omits numeric leading zeroes; retain nonnumeric container strings.
def key(r):return (r['Batch Name'].strip(),norm(r['Container']),norm(r['Tabulator']))
def typ(r):return 'early voting' if r['Batch Name'].startswith('EV ') else 'mail' if r['Batch Name'].startswith('MB ') else 'other / election day'
def write(name,rows):
 with (out/name).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def index(rows):
 d={key(r):int(r['Number of Ballots']) for r in rows};assert len(d)==len(rows);assert all(n>0 for n in d.values());return d
rm=csv_read(src/files['district_manifest']); rr=csv_read(src/files['district_retrieval']); sm=excel_read(src/files['state_manifest']);sr=csv_read(src/files['state_retrieval']);di=index(rm);si=index(sm)
assert len({(key(r),int(r['Ballot Number'])) for r in rr})==len(rr)
assert all(key(r) in di and 1<=int(r['Ballot Number'])<=di[key(r)] for r in rr)
assert len({key(r) for r in sr})==len(sr) and all(key(r) in si for r in sr)
tickets=[t.strip() for r in rr for t in r['Ticket Numbers'].split(',')];assert len(set(tickets))==len(tickets)
c=C.Counter(key(r) for r in rr);t=C.Counter()
for r in rr:t[key(r)]+=len(r['Ticket Numbers'].split(','))
rep=[dict(batch=k[0],manifest=n,unique_selected=c[k],draws=t[k],selected_pct=100*c[k]/n) for k,n in di.items()]
# Published report Table 1, in retrieval-file row order, independently transcribed.
reported=[928,1088,4501,4052,3811,81,81,428,650,614,403,823,756,277,328,746,934,221,681,681,1250]
assert len(reported)==len(sr)
state=[dict(batch=r['Batch Name'],category=typ(r),manifest_count=si[key(r)],printed_table_count=v,difference=si[key(r)]-v) for r,v in zip(sr,reported)]
write('district_batch_counts.csv',rep);write('state_batch_reconciliation.csv',state)
N=sum(di.values());Ns=sum(si.values());M=len(rr);T=len(tickets);H=sum(v>0 for v in c.values());K=sum(si[key(r)] for r in sr)
assert (N,Ns,M,T,len(sr),K)==(13136,527999,589,600,21,23360), (N,Ns,M,T,len(sr),K)
# Scenario: every new run of a batch costs 30 additional seconds versus same-box retrieval.
# Batch identity is ONLY a proxy for storage transitions; retrieval order not observed.
random_runs=1+(M*M-sum(v*v for v in c.values()))/M
sc=[]
for base,premium,label in [(31,30,'retrieval only; medians'),(56,30,'retrieval median + interpretation mean'),(35,32,'retrieval only; means'),(60,32,'retrieval + interpretation means')]:
 for method,runs in [('grouped proxy',H),('uniform random order expectation',random_runs),('per-record premium',M)]:
  seconds=base*M+premium*runs
  sc.append(dict(timing_anchor=label,ordering_scenario=method,baseline_seconds=base,incremental_seconds=premium,batch_runs=runs,total_seconds=seconds,relative_price=seconds/(base*M)))
write('batch_access_scenarios.csv',sc)
summary=dict(source_sha256={n:hashlib.sha256((src/f).read_bytes()).hexdigest() for n,f in files.items()},district_manifest=N,district_batches=len(di),district_selected=M,district_draws=T,district_multiplicities=dict(C.Counter(len(r['Ticket Numbers'].split(',')) for r in rr)),district_selected_batches=H,district_unique_pct=100*M/N,district_draw_pct=100*T/N,district_report_unavailable_outside_manifest=30,district_unique_pct_if_including_30=100*M/(N+30),district_largest_batch_share=max(c.values())/M,district_expected_unique_uniform_WR=-N*math.expm1(T*math.log1p(-1/N)),district_random_batch_runs=random_runs,all_retrieval_rows_marked_already_audited=dict(C.Counter(r['Already Audited'] for r in rr)),state_manifest=Ns,state_manifest_batches=len(si),state_selected_batches=len(sr),state_selected_manifest_records=K,state_selected_record_pct=100*K/Ns,state_selected_batch_pct=100*len(sr)/len(si),state_selected_size_median=st.median(r['manifest_count'] for r in state),state_selected_size_range=[min(r['manifest_count'] for r in state),max(r['manifest_count'] for r in state)],state_largest_three_share=sum(sorted((r['manifest_count'] for r in state),reverse=True)[:3])/K,state_category_batches=dict(C.Counter(r['category'] for r in state)),state_category_counts={k:sum(r['manifest_count'] for r in state if r['category']==k) for k in set(r['category'] for r in state)},state_printed_table_sum=sum(reported),state_printed_report_total=23360,state_report_selected_before_exclusion=23924,state_report_turnout=528012,state_count_discrepancies=[r for r in state if r['difference']],unmatched_rows=0,out_of_range=0)
(out/'reconciliation_summary.json').write_text(json.dumps(summary,indent=2,sort_keys=True)+'\n')
print(json.dumps(summary,indent=2,sort_keys=True))
# Optional fixed-plan repricing of the 600 recorded-start calibrated plans from the verified CI ledger.
if len(sys.argv)>3:
 with (Path(sys.argv[3])/'archive.csv').open(newline='') as f:plans=[r for r in csv.DictReader(f) if r['design']=='0' and r['start']=='recorded' and r['policy']=='open_calibrated']
 assert len(plans)==600
 rows=[]
 for a in sc:
  price=a['relative_price']
  for q in [.1,.25,.5,1.]:
   gains=[];breaks=[]
   for p in plans:
    N,M,F,A=map(float,(p['N'],p['M'],p['F'],p['action']));early=p['early']=='True';P=(price-1)*M
    gains.append(100*((q*(N-M)-A+(F-N) if early else 0)-P)/F)
   b0=st.mean(100*((-float(p['action'])+float(p['F'])-float(p['N']) if p['early']=='True' else 0)-(price-1)*float(p['M']))/float(p['F']) for p in plans)
   slope=st.mean(100*(float(p['N'])-float(p['M']))/float(p['F']) if p['early']=='True' else 0 for p in plans)
   rows.append(dict(timing_anchor=a['timing_anchor'],ordering_scenario=a['ordering_scenario'],price=price,q=q,mean_saving_pct=st.mean(gains),worst_pct=min(gains),negative_cases=sum(g<0 for g in gains),mean_break_even_q=-b0/slope))
 write('frozen_plan_access_sensitivity.csv',rows)
