#!/usr/bin/env python3
"""Reproduce the documentary expert assessment. No model calls or imputation."""
import csv, json, itertools, statistics, collections
from pathlib import Path
P=Path(__file__).resolve().parent

def analyze():
    with (P/'ratings_EN_UA.csv').open(encoding='utf-8-sig') as f: rows=list(csv.DictReader(f))
    cases=sorted({r['case_id'] for r in rows}); experts=sorted({r['expert_code'] for r in rows})
    assert len(cases)==36 and len(experts)==3 and len(rows)==108
    assert len({(r['expert_code'],r['case_id']) for r in rows})==108
    for r in rows:
        assert all(r[k] in ('Y','N','?') for k in 'ABC') and r['D'] in ('Y','N','?','NA') and r['E'] in '12345'
    out={'experts':len(experts),'cases':len(cases),'records':len(rows),'raw_fields':len(rows)*5,'criteria':{}}
    for k in 'ABCDE':
        selected=[r for r in rows if k!='D' or '-dynamic-' in r['case_id']]
        groups=[[r[k] for r in selected if r['case_id']==c and r[k] not in ('','NA')] for c in cases]
        vals=[v for g in groups for v in g];counts=collections.Counter(vals);pairs=[(x,y) for g in groups for x,y in itertools.combinations(g,2)]
        # Ordinal alpha for E uses cumulative marginal frequencies; the observed two-category scale reduces to nominal alpha.
        marginal=collections.Counter(v for g in groups if len(g)>1 for v in g);n=sum(marginal.values())
        def dist(x,y):
            if x==y:return 0
            if k!='E':return 1
            a,b=sorted((x,y));return (sum(marginal[v] for v in marginal if a<=v<=b)-(marginal[a]+marginal[b])/2)**2
        do=sum(sum(dist(x,y) for i,x in enumerate(g) for j,y in enumerate(g) if i!=j)/(len(g)-1) for g in groups if len(g)>1)/n if n else None
        de=sum(marginal[x]*marginal[y]*dist(x,y) for x in marginal for y in marginal)/(n*(n-1)) if n>1 else None
        d={'n':len(vals),'counts':dict(counts),'raw_counts':dict(collections.Counter(r[k] for r in rows)),'excluded_by_design':len(rows)-len(selected),'pairwise_agreement':sum(x==y for x,y in pairs)/len(pairs) if pairs else None,'pairs':len(pairs),'alpha':1-do/de if de else None,'alpha_type':'ordinal' if k=='E' else 'nominal'}
        if k=='E':
            v=sorted(map(int,vals));q=statistics.quantiles(v,n=4,method='inclusive');d.update(mean=statistics.mean(v),median=statistics.median(v),q1=q[0],q3=q[2],per_expert={e:statistics.mean(int(r[k]) for r in rows if r['expert_code']==e) for e in experts})
        out['criteria'][k]=d
    return out
if __name__=='__main__':
    print(json.dumps(analyze(),ensure_ascii=False,indent=2))
