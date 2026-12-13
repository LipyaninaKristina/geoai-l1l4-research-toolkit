#!/usr/bin/env python3
"""Analyze completed anonymized rating CSVs; only a template is distributed. No imputation."""
import argparse,csv,json,itertools,collections,statistics
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('files',nargs='+',type=Path);a=p.parse_args()
root=Path(__file__).resolve().parents[2]
with (root/'expert_review/case_register_EN_UA.csv').open(encoding='utf-8-sig') as f:cases={x['case_id'] for x in csv.DictReader(f)}
mapv={'Т':'Y','Н':'N','НЗ':'NA','Y':'Y','N':'N','?':'?','NA':'NA'};records={}
for f in a.files:
 with f.open(encoding='utf-8-sig',newline='') as h:
  for x in csv.DictReader(h):
   key=(x['expert_code'].strip(),x['case_id']);assert key[0] and key[1] in cases and key not in records,key
   for k in 'ABCD':
    raw=x[k].strip().upper();assert not raw or raw in mapv,(key,k,raw);x[k]=mapv.get(raw,'');assert k=='D' or x[k]!='NA'
   if x['E'].strip():assert x['E'].strip() in ['1','2','3','4','5']
   records[key]=x
experts=sorted({k[0] for k in records});out={'n_experts':len(experts),'n_cases_expected':len(cases),'n_submitted_rows':len(records),'criteria':{}}
for k in 'ABCD':
 vals=[x[k] for x in records.values()];agree=total=0
 for case in cases:
  v=[records.get((e,case),{}).get(k,'') for e in experts];v=[x for x in v if x and x!='NA']
  for a,b in itertools.combinations(v,2):total+=1;agree+=a==b
 out['criteria'][k]={'counts':dict(collections.Counter(vals)),'missing_rows':len(experts)*len(cases)-len(records),'pairwise_agreement':agree/total if total else None,'valid_pairs':total}
# Krippendorff nominal alpha on A-D, excluding blank/NA; ? is a distinct uncertainty category.
for k in 'ABCD':
 obs=collections.Counter();dis=tot=0.0
 for case in cases:
  v=[records.get((e,case),{}).get(k,'') for e in experts];v=[x for x in v if x and x!='NA'];n=len(v)
  if n<2:continue
  obs.update(v);tot+=n;dis+=sum(x!=y for i,x in enumerate(v) for j,y in enumerate(v) if i!=j)/(n-1)
 expected=(sum(obs.values())**2-sum(v*v for v in obs.values()))/(sum(obs.values())*(sum(obs.values())-1)) if sum(obs.values())>1 else 0
 out['criteria'][k]['nominal_alpha']=1-(dis/tot)/expected if tot and expected else None
v=[int(x['E']) for x in records.values() if x['E'].strip()];out['criteria']['E']={'n':len(v),'median':statistics.median(v) if v else None,'mean':statistics.mean(v) if v else None,'distribution':dict(collections.Counter(v))}
print(json.dumps(out,ensure_ascii=False,indent=2))
