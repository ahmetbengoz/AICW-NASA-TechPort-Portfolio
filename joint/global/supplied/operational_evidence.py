"""Manual transcription of public report aggregates; derived ratios reproducible.
Sources, page locators, population/sample units and exclusions are explicit.
"""
import csv,statistics as st
from pathlib import Path
p=Path(__file__).parent
co='https://assets.bouldercounty.gov/wp-content/uploads/'
ri22='https://elections.ri.gov/sites/g/files/xkgbur756/files/2026-04/Rhode%20Island%20Nov2022%20RLA%20report%200525%20%28002%29.pdf'
ri24='https://elections.ri.gov/sites/g/files/xkgbur756/files/2026-03/20260320140535746.pdf'
ri20='https://elections.ri.gov/sites/g/files/xkgbur756/files/publications/Election_Publications/RLA/Rhode-Island-presidential-RLA-brief-report.pdf'
ri19='https://www.brennancenter.org/media/4418/download/Report-RI-Design-FINAL-WEB4.pdf?inline=1'
rows=[('Boulder','2020-11-03','general comparison',208445,824,'ballot cards',4,2,1,co+'2020/11/20202-General-Election-Combined-Canvass-Documents.pdf',54,'county manifest'),('Boulder','2022-11-08','general comparison',328145,186,'ballot cards',3,1,0,co+'2022/12/2022G-Canvass-Documents.pdf',12,'county manifest; text verified; page image unavailable'),('Boulder','2023-11-07','coordinated comparison',119772,123,'ballot cards',3,1,0,co+'2023/11/2023C-Canvass-Documents.pdf',37,'separate from RCV; not added'),('Boulder','2023-11-07','ranked choice separate audit',119772,232,'ballot cards',3,1,0,co+'2023/11/2023C-Canvass-Documents.pdf',37,'same manifest; possible overlap; not independent'),('Boulder','2024-03-05','primary comparison',94038,20,'ballot cards',3,1,0,co+'2024/03/2024PP-Boulder-County-Canvass-Documents.pdf',14,'county manifest'),('Boulder','2024-11-05','general comparison',396121,135,'ballot cards',3,1,0,co+'2024/11/2024-Boulder-County-General-Canvass.pdf',20,'county manifest'),('Boulder','2025-11-04','coordinated comparison',121584,93,'ballot cards',3,1,0,co+'2025/11/2025-Boulder-County-Coordinated-Canvass.pdf',8,'county manifest'),('Rhode Island','2022-11-08','governor batch comparison',361274,10781,'ballots',9,1,None,ri22,'1,3–4','RLA file population, audited 15 batches; different design from card comparison'),('Rhode Island','2024-11-05','president batch comparison',528012,23360,'ballots',9,1,25,ri24,'1–5','election ballots cast, not verified manifest total; 23924 selected before excluding extra cards; full report discrepancy count 25 (brief reports 24)'),('Rhode Island','2024-11-05','district 28 polling',None,589,'unique ballots selected',9,None,None,ri24,'1,3,5','600 draws with replacement; 589 unique; manifest denominator not retrieved'),('Rhode Island','2020-11-03','president mixed batch/polling',None,19834,'batch-stratum ballots counted',9,None,None,ri20,1,'13 unique batches; additional polling stratum 200 draws/197 unique cards; denominator not comparable')]
cols='jurisdiction date method population inspected unit risk_pct rounds audited_contest_discrepancies source_url pdf_pages qualification'.split()
with (p/'operational_audits.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow(cols+['inspection_pct']);w.writerows([list(r)+[100*r[4]/r[3] if r[3] else ''] for r in rows])
with (p/'retrieval_timings.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['category','observations','mean_seconds','median_seconds','min_seconds','max_seconds','source_url','page']);w.writerows([['all',79,51,45,10,255,ri19,84],['new box',10,67,61,'','',ri19,84],['new folder',39,57,48,'','',ri19,84],['same folder and box',22,35,31,'','',ri19,84],['one contest interpretation','',25,'','','',ri19,33]])
# Published sample-batch counts, not raw individual retrieval logs. The two years use different election scopes.
b22=[2570,1110,459,579,679,507,72,361,504,806,767,1207,540,344,276]
b24=[928,1088,4501,4052,3811,81,81,428,650,614,403,823,756,277,328,746,934,221,681,681,1250]
assert sum(b22)==10781 and sum(b24)==23334  # printed 2024 total is 23360; 26-card inconsistency retained
with (p/'ri_batch_sizes.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['year','table_row','ballots','source_url','pdf_page']);w.writerows([[y,i+1,n,uri,4] for y,bs,uri in [(2022,b22,ri22),(2024,b24,ri24)] for i,n in enumerate(bs)])
for y,b in [(2022,b22),(2024,b24)]:print(y,'n',len(b),'total',sum(b),'median',st.median(b),'range',min(b),max(b),'three largest share',sum(sorted(b)[-3:])/sum(b))
print([(r[1],r[2],round(100*r[4]/r[3],4)) for r in rows if r[3]])
