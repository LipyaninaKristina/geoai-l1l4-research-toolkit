#!/usr/bin/env python3
"""Recheck archived TEST references on the frozen benchmark; requires networkx, no LLM."""
import json, math, zipfile, sys
from pathlib import Path
import networkx as nx
p=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parents[2]/'data/02_benchmark.zip'
with zipfile.ZipFile(p) as z:
    d={c:json.loads(z.read(c+'.json')) for c in ['Helsinki','Ternopil']}; tasks=json.loads(z.read('tasks.json')); refs=json.loads(z.read('private_reference.json'))
    import hashlib
    for n,h in json.loads(z.read('checksums.json')).items(): assert hashlib.sha256(z.read(n)).hexdigest()==h,n
out=[]
for t in tasks:
    if t['split']!='test':continue
    c=d[t['city']]; f=t['family']; a=t['intent']; r=refs[t['task_id']]['value']; bs=c['buildings']; stops={s['id']:s['xy'] for s in c['stops']};row={'case_id':t['task_id'],'family':f}
    if f in ('buffer','multi_step'):
        pairs=[(a['stop_id'],a['radius_m'])] if f=='buffer' else [(a['stop_1'],a['radius_1']),(a['stop_2'],a['radius_2'])]
        chosen=[b for b in bs if all(math.dist(b['xy'],stops[s])<=rad for s,rad in pairs)];row.update(match={b['id'] for b in chosen}==set(r),count=len(chosen))
        if f=='buffer':row['maximum_selected_distance_m']=max((math.dist(b['xy'],stops[pairs[0][0]]) for b in chosen),default=None)
    elif f in ('overlay','aggregation'):
        x,y,X,Y=a['bounds'];chosen=[b for b in bs if x<=b['xy'][0]<=X and y<=b['xy'][1]<=Y];row.update(width_m=X-x,height_m=Y-y,count=len(chosen));row['match']=({b['id'] for b in chosen}==set(r)) if f=='overlay' else math.isclose(sum(b['area_m2'] for b in chosen),r,abs_tol=.01,rel_tol=1e-8)
    else:
        g=nx.Graph();g.add_nodes_from(c['nodes']);closed=set(t['closed_edges']);g.add_weighted_edges_from((e['u'],e['v'],e['length_m']) for e in c['edges'] if e['id'] not in closed)
        s,b=a['start'],a['end'];reach=nx.has_path(g,s,b);row['match']=reach==r['reachable'];row['reachable']=reach
        if reach:
            path=r['path'];valid=path[0]==s and path[-1]==b and all(g.has_edge(u,v) for u,v in zip(path,path[1:]));length=nx.shortest_path_length(g,s,b,weight='weight');row.update(path_valid=valid,length_m=length,match=row['match'] and valid and math.isclose(length,r['length_m'],abs_tol=.01,rel_tol=1e-8) and math.isclose(sum(g[u][v]['weight'] for u,v in zip(path,path[1:])) if valid else -1,length,abs_tol=.01,rel_tol=1e-8))
            if closed:
                row['closed_edge_in_reference']=any('|'.join(sorted((u,v))) in closed for u,v in zip(path,path[1:]))
                g.add_weighted_edges_from((e['u'],e['v'],e['length_m']) for e in c['edges'] if e['id'] in closed);row['unrestricted_length_m']=nx.shortest_path_length(g,s,b,weight='weight')
    out.append(row)
assert len(out)==120 and all(x['match'] for x in out)
print(json.dumps({'matched':sum(x['match'] for x in out),'total':len(out),'results':out},indent=2))
