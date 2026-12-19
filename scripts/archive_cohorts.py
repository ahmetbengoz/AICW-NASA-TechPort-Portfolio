"""Construct additional TechPort cohorts from the pinned NPEX snapshot (no text export)."""
from audit_shortlists import (np, pd, ROOT, RAW, SEED, RF_KWARGS, FEATURES, RandomForestRegressor,
                              rarity_transform, training_normalize, learned_profile, Ridge,
                              make_pipeline, StandardScaler, ProcessPoolExecutor)
from pathlib import Path
import re, json, zipfile, hashlib, argparse
E = ROOT / 'analysis' / 'mobility'
CACHE = ROOT / 'local_mobility'
ARCHIVE_SHA = '2b67734190aed268bd5dddf56e53d5f1deba6950c20466ede80933954134310c'
YEARS = range(2015, 2024)
SHORT = ['initial_trl','taxonomy_level','taxonomy_rarity']


def prepare(file):
    assert hashlib.sha256(Path(file).read_bytes()).hexdigest() == ARCHIVE_SHA
    with zipfile.ZipFile(file) as z:
        rows = json.load(z.open('output_techport_scraped.json'))
    def parse(r):
        areas = r['primary_technology_areas']
        tokens = [re.match(r'^(\d+\.\w+(?:\.\w+)?)\b',s) for s in areas]
        codes = [t.group(1) for t in tokens if t]
        key = max(codes,key=lambda x:x.count('.')) if codes else (areas[0] if areas else '')
        return dict(projectId=r['techport_id'], title=r['title'], programTitle=r['responsible_program'],
                    startDate=r['start_date'], endDate=r['end_date'], primaryTxCode=key,
                    taxonomy_level=key.count('.')+1 if codes else 1,
                    other_organization_count=len(r['partner_organizations']),
                    **(r['technology_maturity'] or {}))
    a = pd.DataFrame(map(parse, rows))
    del rows
    a['nt'] = a.title.str.lower().str.replace('[^a-z0-9]','',regex=True)
    for col in ['startDate','endDate']:
        a[col] = pd.to_datetime(a[col],errors='coerce')
    orig = pd.read_csv(RAW)
    matched = a.merge(orig,on='projectId')
    pairs = matched[['start','current','end','trlBegin','trlCurrent','trlEnd']].dropna().to_numpy()
    print('Matched IDs, complete triples, identical:',len(matched),len(pairs),
          (pairs[:,:3]==pairs[:,3:]).all(axis=1).sum(),flush=True)
    flow = [('source rows',len(a))]
    def keep(mask,key):
        nonlocal a
        a = a.loc[mask].copy()
        flow.append((key,len(a)))
    keep(~a.projectId.duplicated(keep=False),'unique IDs only')
    keep(~a.projectId.isin(orig.projectId)&~a.nt.isin(orig.title.str.lower().str.replace(
        '[^a-z0-9]','',regex=True)),'no ID or normalised title in original')
    keep((a.endDate>a.startDate)&(a.endDate<'2025-01-01'),'positive duration, end by 2024')
    keep(a[['start','end','current']].notna().all(axis=1),'complete TRLs')
    keep(a.end>a.start,'positive estimated gain')
    keep(a.current.between(a.start,a.end),'current within [start,end]')
    keep((a.primaryTxCode!='')&(a.other_organization_count>0)&(a.programTitle!='')&(a.nt!=''),
         'complete metadata')
    a = a.sort_values(['startDate','projectId'])
    keep(~a.nt.duplicated(),'earliest eligible record for each title')
    a['initial_trl'] = a.start
    a['planned_trl_gain'] = a.end-a.start
    a['planned_duration_months'] = (a.endDate-a.startDate).dt.days/30.4375
    a['taxonomy_rarity'] = 1.
    a['y'] = (a.current-a.start)/a.planned_trl_gain
    a['sb'] = a.programTitle.str.startswith('Small Business')
    assert (a[FEATURES] > 0).all().all() and a.nt.is_unique and a.projectId.is_unique
    pd.DataFrame(flow,columns=['filter','n']).to_csv(E/'archive_flow.csv', index=False)
    print(flow,flush=True)
    a.drop(columns=['title','nt']).to_csv(CACHE/'archive.csv',index=False)


def fit(spec):
    subset, year = spec
    a = pd.read_csv(CACHE/'archive.csv',parse_dates=['startDate','endDate'])
    if subset == 'noSB':
        a = a[~a.sb]
    tr = a[a.endDate < pd.Timestamp(year,1,1)].reset_index(drop=True)
    te = a[a.startDate.dt.year==year].reset_index(drop=True)
    assert tr.endDate.max()<te.startDate.min() and set(tr.projectId).isdisjoint(te.projectId)
    x,z = rarity_transform(tr,tr),rarity_transform(tr,te)
    seed = SEED+40000+year
    raw,w,fallback = learned_profile(tr,'y','rolling',seed)
    assert not fallback
    normal = training_normalize(x,z)
    scores = {'additive':normal@w, 'equal':normal.mean(axis=1),
              'history':te.programTitle.map(tr.groupby('programTitle').y.mean()).fillna(
                  tr.y.mean()).to_numpy()}
    for label,cols in [('forest',FEATURES),('minimal',SHORT)]:
        scores[label] = RandomForestRegressor(**RF_KWARGS,random_state=seed).fit(
            x[cols],tr.y).predict(z[cols])
    scores['ridge'] = make_pipeline(StandardScaler(), Ridge(alpha=1.)).fit(x,tr.y).predict(z)
    # Matched additive surrogate with freely signed slopes: approximation to the teacher.
    teacher = RandomForestRegressor(**RF_KWARGS,random_state=seed).fit(x,tr.y)
    scores['projection'] = make_pipeline(StandardScaler(), Ridge(alpha=1.)).fit(
        training_normalize(x,x),teacher.predict(x)).predict(normal)
    tab = te[['projectId','programTitle','planned_trl_gain','y','sb']].copy()
    tab = tab.assign(design=subset,fold=year,ntrain=len(tr),**scores)
    print(subset,year,len(tr),len(te),te.programTitle.nunique(),flush=True)
    return tab,dict(design=subset,fold=year,**dict(zip(FEATURES,w)))


def run(file, workers=3):
    E.mkdir(parents=True,exist_ok=True)
    CACHE.mkdir(exist_ok=True)
    prepare(file)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        r = list(pool.map(fit,[(tag,t) for t in YEARS for tag in ('archive','noSB')]))
    pd.concat([v[0] for v in r]).to_csv(CACHE/'predictions.csv',index=False)
    pd.DataFrame([v[1] for v in r]).to_csv(E/'archive_weights.csv',index=False,float_format='%.10g')


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('file',type=Path)
    parser.add_argument('--workers',type=int,default=3)
    args = parser.parse_args()
    run(args.file,args.workers)
