#!/usr/bin/env python3
"""Stages 09/10: retrospective CPU-only analysis. No LLM downloads or inference.
Reference scoring and data-provenance helpers are copied from the final notebook. L4 analysis uses archived diagnostic records.
Dependencies: numpy, networkx, matplotlib.
"""
from pathlib import Path
import argparse, os, sys, json, math, time, csv, hashlib, zipfile, copy, heapq, tempfile, shutil, itertools
from collections import Counter, defaultdict
import importlib.metadata as im
import numpy as np
import networkx as nx
LEVELS=("L1","L2","L3","L4")

def canonical(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(",",":"),allow_nan=False)

def digest(x):return hashlib.sha256(canonical(x).encode()).hexdigest()


def edgeid(u,v):return "|".join(sorted([str(u),str(v)]))

def state_id(closed):return "s-"+digest(sorted(closed))[:12]

def city_check(c):
    assert c["source_mode"]=="real_public_snapshot"
    assert c["version"]==digest({k:v for k,v in c.items() if k!="version"})[:20]
    assert len(c["nodes"])>=20 and len(c["buildings"])>=20 and len(c["stops"])>=5
    assert all(e["u"] in c["nodes"] and e["v"] in c["nodes"] and e["length_m"]>0 for e in c["edges"])
    for k in ["edges","stops","buildings"]:assert len({x["id"] for x in c[k]})==len(c[k])











def score(run,t,c,refs):
    """Independent held-out scoring: IDs, areas, Dijkstra-optimal route."""
    if not run["executed"] or not run["result"]:return False
    x=run["result"];o=refs[t["task_id"]]
    if x["kind"]!=o["kind"]:return False
    v=x["value"];g=o["value"]
    try:
        if o["kind"]=="ids":return isinstance(v,list) and len(v)==len(set(v)) and set(v)==set(g)
        if o["kind"]=="area":return type(v) in (int,float) and math.isclose(v,g,rel_tol=1e-8,abs_tol=.01)
        if v["reachable"]!=g["reachable"]:return False
        if not g["reachable"]:return v["path"]==[] and v["length_m"] is None
        em={e["id"]:e["length_m"] for e in c["edges"] if e["id"] not in t["closed_edges"]}
        p=v["path"];e=[edgeid(a,b) for a,b in zip(p,p[1:])]
        return bool(p and p[0]==t["intent"]["start"] and p[-1]==t["intent"]["end"] and all(k in em for k in e)
                    and math.isclose(v["length_m"],math.fsum(em[k] for k in e),rel_tol=1e-8,abs_tol=.01)
                    and math.isclose(v["length_m"],g["length_m"],rel_tol=1e-8,abs_tol=.01))
    except (TypeError,ValueError,KeyError,IndexError,OverflowError):return False

# --- new retrospective analysis ---
PROTOCOL='017ae5bdd2adfc35bae1918b6ee32b755e8fc046d9818d09f166bf9e44e32d8a'
HASHES={'01_data.zip':'fa8a047f728009485b3548cb7c513e70d41b81449fdf8c6620d68326735d1600','02_benchmark.zip':'212df96efb5f7ecf710a91272205b5eca5d11f1c07f42de0b8c776bd53e24949','03_baselines.zip':'6adb8865a633546ccdc2d75d03254d2522d59408e313be85fd494947e07a6b97','04_verification.zip':'3ce4057d4039a8d63aed9e30d956a82bbcd2383ebf2ac8c79e37b286bc294ba2','05_evaluation.zip':'fcdc6d36c3a7a2a783d6741acde78910b42c8e2852f67e701790b1e1e62d3698'}
CODES={'version':'L4_DATA_VERSION','state':'L4_STALE_STATE','closure':'L4_CLOSED_EDGE','replay':'L4_NONREPEATABLE'}
def require(ok,msg):
    if not ok:raise RuntimeError(msg)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def audit(p,expected=None):
    require(p.is_file(),f'Missing {p}');h=sha(p);require(expected is None or h==expected,f'Frozen input mismatch: {p}')
    with zipfile.ZipFile(p) as z:
        names=z.namelist();c=json.loads(z.read('checksums.json'));require(len(names)==len(set(names)) and set(names)-{'checksums.json'}==set(c),'Archive inventory mismatch')
        for n,v in c.items():require(hashlib.sha256(z.read(n)).hexdigest()==v,f'Bad hash {p}:{n}')
    return h
def read(p,n):
    with zipfile.ZipFile(p) as z:return z.read(n)
def j(p,n):return json.loads(read(p,n))
def jl(p,n):return [json.loads(s) for s in read(p,n).splitlines()]
def table(p,n):return list(csv.DictReader(read(p,n).decode('utf-8-sig').splitlines()))
def b(x):
    require(x in (True,False,'True','False'),f'Invalid bool {x}');return x is True or x=='True'
def key(r):return r['task_id'],r['model'],int(r['rep'])
def index(rows,fn):
    d={fn(r):r for r in rows};require(len(d)==len(rows),'Duplicate records');return d
def writej(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def writecsv(p,rows):
    rows=list(rows);require(bool(rows),f'Empty table {p}');fields=list(dict.fromkeys(k for r in rows for k in r))
    with p.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
def group(rows,fields):
    d=defaultdict(list)
    for r in rows:d[tuple(r[f] for f in fields)].append(r)
    return [(dict(zip(fields,k)),g) for k,g in sorted(d.items())]
def stats(g):
    n=len(g);a=sum(r['accepted'] for r in g);s=sum(r['accepted'] and r['good'] for r in g);u=a-s;good=sum(r['good'] for r in g)
    return dict(n=n,n_tasks=len({r['task_id'] for r in g}),good=good,accepted=a,safe_accept=s,unsafe_accept=u,false_reject=good-s,coverage=a/n,safe_accept_rate=s/n,unsafe_accept_rate=u/n,accepted_risk=u/a if a else None)
def delta(rows,baseline,compare,metric):
    # Equal weight per task; pair within city/family; no independence assumption for repeats.
    vals=defaultdict(lambda:defaultdict(list))
    for r in rows:
        if r['configuration'] not in (baseline,compare):continue
        y=r['accepted'] and r['good'] if metric=='safe_accept' else r['accepted'] and not r['good'] if metric=='unsafe_accept' else r['accepted']
        vals[(r['city'],r['family'],r['task_id'])][r['configuration']].append(int(y))
    strata=defaultdict(list)
    for (c,f,t),v in vals.items():
        require(set(v)=={baseline,compare},'Missing paired task');strata[c,f].append(float(np.mean(v[compare])-np.mean(v[baseline])))
    rng=np.random.default_rng(20261213);n=sum(map(len,strata.values()));draws=np.zeros(3000)
    for v in strata.values():
        ar=np.array(v);draws+=ar[rng.integers(0,len(ar),(len(draws),len(ar)))].sum(axis=1)/n
    return dict(comparison=compare+' - '+baseline,metric=metric,delta=sum(map(sum,strata.values()))/n,ci95_low=float(np.quantile(draws,.025)),ci95_high=float(np.quantile(draws,.975)),n_tasks=n,draws=3000)
class DirectSolver:
    # Receives only pre-authored intent, frozen data and scenario closures, never references.
    def __init__(self,c):
        self.ids=np.array([q['id'] for q in c['buildings']],dtype=object);self.xy=np.asarray([q['xy'] for q in c['buildings']]);self.areas=np.asarray([q['area_m2'] for q in c['buildings']]);self.stops={q['id']:np.asarray(q['xy']) for q in c['stops']};self.graph=nx.Graph();self.graph.add_nodes_from(c['nodes'])
        for e in c['edges']:
            require(not self.graph.has_edge(e['u'],e['v']),'Duplicate graph edge');self.graph.add_edge(e['u'],e['v'],weight=e['length_m'],eid=e['id'])
    def solve(self,t):
        f=t['family'];p=t['intent'];q=self.xy
        def near(s,r):return np.hypot(*(q-self.stops[s]).T)<=r+1e-10
        if f in ('overlay','aggregation'):
            x,y,X,Y=p['bounds'];mask=(q[:,0]>=x)&(q[:,0]<=X)&(q[:,1]>=y)&(q[:,1]<=Y)
        elif f=='buffer':mask=near(p['stop_id'],p['radius_m'])
        elif f=='multi_step':mask=near(p['stop_1'],p['radius_1'])&near(p['stop_2'],p['radius_2'])
        elif f in ('routing','dynamic'):
            closed=set(t['closed_edges']);g=nx.subgraph_view(self.graph,filter_edge=lambda u,v:self.graph[u][v]['eid'] not in closed)
            try:
                length,path=nx.single_source_dijkstra(g,p['start'],p['end'],weight='weight');return {'kind':'route','value':{'reachable':True,'length_m':float(length),'path':path}}
            except nx.NetworkXNoPath:return {'kind':'route','value':{'reachable':False,'length_m':None,'path':[]}}
        else:raise ValueError(f)
        return {'kind':'area','value':float(np.sum(self.areas[mask],dtype=np.float64))} if f=='aggregation' else {'kind':'ids','value':sorted(self.ids[mask].tolist())}
def stage09(folder,cs,ts,refs,rl):
    solvers={c:DirectSolver(v) for c,v in cs.items()};direct=[];outputs={}
    for tid,t in sorted(ts.items()):
        start=time.perf_counter();r=solvers[t['city']].solve(t);elapsed=time.perf_counter()-start;outputs[tid]=r
        correct=score({'executed':True,'result':r},t,cs[t['city']],refs)
        direct.append(dict(task_id=tid,city=t['city'],family=t['family'],configuration='D0_structured_intent',executed=True,spatial_correct=correct,current=True,good=correct,accepted=True,solve_s=elapsed,result_kind=r['kind'],result_digest=digest(r)))
    writej(folder/'direct_outputs.json',outputs);writecsv(folder/'direct_task_results.csv',direct)
    rows=direct+[dict(task_id=r['task_id'],city=r['city'],family=r['family'],configuration=r['method'],model=r['model'],rep=r['rep'],**{k:b(r[k]) for k in ('executed','spatial_correct','current','good','accepted')}) for r in rl]
    def summ(g):return dict(**stats(g),spatial_accuracy=sum(r['spatial_correct'] for r in g)/len(g),execution_rate=sum(r['executed'] for r in g)/len(g))
    for suffix,fields in [('overall',['configuration']),('by_city_family',['city','family','configuration']),('by_family',['family','configuration'])]:writecsv(folder/f'comparison_{suffix}.csv',[dict(k,**summ(g)) for k,g in group(rows,fields)])
    writecsv(folder/'paired_task_differences.csv',[delta(rows,'D0_structured_intent',m,k) for m in ('B1','B2','B3','B4','L1234') for k in ('safe_accept','unsafe_accept','coverage')])
    (folder/'README.md').write_text('D0 receives the pre-authored structured intent, not natural language. It uses NumPy masks and NetworkX Dijkstra; references are used only to score outputs. It unconditionally returns its result; good/unsafe classifications are retrospective, current=True by construction. D0 has 120 task outcomes, agent strategies 1080 each. Paired differences are equal-task weighted, city-family stratified, exploratory unadjusted 95% bootstrap intervals. Timing excludes setup and is not comparable to GPU timing. This is not new geographic evidence or an independent test of intent extraction.\n')
    print('09:',stats(direct),flush=True);return {'direct_tasks':len(direct),'direct_correct':sum(r['good'] for r in direct)}
def detail(full,run,t,good,extra):
    errors={x.split(':')[0] for x in full['checks']['L4']};require(errors<=set(CODES.values()),'Unknown L4 code')
    return dict(task_id=t['task_id'],city=t['city'],family=t['family'],good=good,executed=run['executed'],base_pass=bool(run['executed'] and not any(full['checks'][l] for l in LEVELS[:3])),**{k:v in errors for k,v in CODES.items()},codes=';'.join(sorted(errors)),**extra)
def stage10(folder,cs,ts,refs,base,methods,rl,natural,fault,fault_ablation):
    # All four L4 checks were already logged, including initial decisions before repair.
    # Reconstruct decisions from those logs, not from new model or GIS executions.
    labels=index(rl,lambda r:(*key(r),r['method']));nat=index(natural,lambda r:(*key(r),r['omit']));ft=index([r for r in fault if r['method']=='L1234'],lambda r:r['case_id']);fab=index(fault_ablation,lambda r:(r['case_id'],r['omit']));ini=[];final=[];fa=[]
    fullmethods=index([r for r in methods if r['method']=='L1234'],key)
    for row in base:
        tid,model,rep=key(row);t=ts[tid];run=row['initial_run'];full=fullmethods[(tid,model,rep)]['checks'][0];good=b(labels[(tid,model,rep,'B1')]['good'])
        require(set(full['checks'])==set(LEVELS),'Missing original level checks')
        for omit in ('none',*LEVELS):
            a=bool(run['executed'] and not any(full['checks'][l] for l in LEVELS if l!=omit));old=nat[(tid,model,rep,omit)];require(a==b(old['accepted']) and (a and good)==b(old['safe_accept']) and (a and not good)==b(old['unsafe_accept']),f'Initial projection mismatch {tid,model,rep,omit}')
        require(full['accept']==b(nat[(tid,model,rep,'none')]['accepted']),'Initial decision mismatch')
        ini.append(detail(full,run,t,good,dict(model=model,rep=rep)))
    for row in fullmethods.values():
        tid,model,rep=key(row);t=ts[tid];run=row['run'];full=row['decision'];old=labels[(tid,model,rep,'L1234')];good=b(old['good'])
        require(full==row['checks'][-1] and set(full['checks'])==set(LEVELS) and full['accept']==b(old['accepted']) and bool(run['executed'] and not full['errors'])==full['accept'],'Final decision mismatch')
        require(';'.join(x.split(':')[0] for x in full['errors'])==old['failure_codes'],'Final error mismatch')
        final.append(detail(full,run,t,good,dict(model=model,rep=rep)))
    for cid,old in sorted(ft.items()):
        t=ts[old['task_id']];errors=[x for x in old['errors'].split(';') if x];checks={l:[x for x in errors if x.startswith(l+'_')] for l in LEVELS};require(sum(map(len,checks.values()))==len(errors),'Unknown archived code')
        full={'checks':checks,'errors':errors,'accept':not b(old['rejected'])};run={'executed':b(old['executed'])};good=b(old['oracle_good'])
        for omit in ('none',*LEVELS):
            a=bool(run['executed'] and not any(checks[l] for l in LEVELS if l!=omit));require(a== (not b(fab[(cid,omit)]['rejected'])),f'Fault projection mismatch {cid,omit}')
        fa.append(detail(full,run,t,good,dict(case_id=cid,fault=old['fault'],injected_defect=b(old['injected_defect']))))
    require(len(ini)==len(final)==1080 and len(fa)==860,'Unexpected cohort size');checks=list(CODES);summ=[];overlap=[];contrasts=[];contrib=[];breakdown=[]
    for name,rows in [('initial_no_repair',ini),('final_fixed_plan',final),('controlled',fa)]:
        writecsv(folder/f'{name}_check_details.csv',rows);variants=[]
        for n in range(5):
            for active in itertools.combinations(checks,n):
                config='full' if n==4 else 'no_L4' if n==0 else 'omit_'+next(k for k in checks if k not in active) if n==3 else 'only_'+'+'.join(active)
                rr=[dict(r,configuration=config,accepted=r['base_pass'] and not any(r[k] for k in active)) for r in rows];variants.extend(rr);x=dict(cohort=name,configuration=config,active_checks='+'.join(active),**stats(rr))
                if name=='controlled':
                    inj=[r for r in rr if r['injected_defect']];clean=[r for r in rr if not r['injected_defect']];x.update(injected_n=len(inj),injected_rejected=sum(not r['accepted'] for r in inj),clean_n=len(clean),clean_accepted=sum(r['accepted'] for r in clean));breakdown.extend(dict(k,configuration=config,**stats(g)) for k,g in group(rr,['fault']))
                summ.append(x)
        writecsv(folder/f'{name}_all_subsets.csv',variants)
        for k in checks:contrib.append(dict(cohort=name,check=k,n=len(rows),triggered=sum(r[k] for r in rows),triggered_after_L123=sum(r['base_pass'] and r[k] for r in rows),exclusive_after_L123=sum(r['base_pass'] and r[k] and sum(r[q] for q in checks)==1 for r in rows)))
        overlap.extend(dict(k,cohort=name,n=len(g),good=sum(r['good'] for r in g)) for k,g in group(rows,['base_pass',*checks]))
        for config in ['no_L4']+['omit_'+x for x in checks]:
            contrasts.extend(dict(cohort=name,**delta(variants,'full',config,m)) for m in ('safe_accept','unsafe_accept','coverage'))
        for field in (['city','family','model'] if name!='controlled' else ['city','family']):writecsv(folder/f'{name}_by_{field}.csv',[dict(k,**stats(g)) for k,g in group(variants,[field,'configuration'])])
    for n,r in [('subset_summary',summ),('check_overlap',overlap),('individual_check_contributions',contrib),('controlled_by_fault',breakdown),('paired_task_differences',contrasts)]:writecsv(folder/(n+'.csv'),r)
    (folder/'README.md').write_text('Retrospective fixed-plan ablation of four L4 checks: all 16 subsets; L1-L3 and execution mandatory. Uses archived per-level initial/final decisions and controlled fault codes, with exact cross-check of initial and fault level-ablation decisions; mismatch aborts. No GIS replay is performed in this stage; archived replay-check outcomes are reused. No LLM calls. Final plans are conditioned on original repair policy; this is not an alternate end-to-end repair experiment. Trigger counts overlap; exclusive counts condition on passing L1-L3. Initial fixed-plan cohort is primary; final and controlled complementary. Controlled mutations are not real-world events. Cluster intervals are exploratory, unadjusted, equal-task weighted; controlled case rates may differ from task-weighted estimates. Zero observed events does not establish zero population risk. Replay is exact digest equality, not general robustness.\n')
    print('10: verified stored checks: 1080 initial, 1080 final and 860 controlled cases',flush=True);return dict(initial=len(ini),final=len(final),controlled=len(fa),subsets=16,archived_decision_projection_matches=True,new_gis_replay=False)
def figures(folder,stage):
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    if stage=='09':
        rs=list(csv.DictReader((folder/'comparison_overall.csv').open()));order=['B1','B2','B3','B4','L1234','D0_structured_intent'];d={r['configuration']:r for r in rs};rs=[d[k] for k in order];fig,ax=plt.subplots(figsize=(8,4.5));x=np.arange(len(rs));s=np.array([float(r['safe_accept_rate']) for r in rs]);u=np.array([float(r['unsafe_accept_rate']) for r in rs]);ax.bar(x,s,label='Correct and current');ax.bar(x,u,bottom=s,label='Incorrect or stale');ax.bar(x,1-s-u,bottom=s+u,label='Not accepted');ax.set_xticks(x,['B1','B2','B3','B4','L1–L4','D0*']);ax.set_ylabel('Fraction of outcomes');ax.set_title('D0*: structured intent, 120 tasks; agents: 1080 runs each');ax.legend(fontsize=8,loc='upper center',bbox_to_anchor=(.5,-.12),ncol=3)
    else:
        rs=list(csv.DictReader((folder/'subset_summary.csv').open()));cfg=['full','omit_version','omit_state','omit_closure','omit_replay','no_L4'];coh=['initial_no_repair','final_fixed_plan','controlled'];d={(r['cohort'],r['configuration']):r for r in rs};fig,ax=plt.subplots(figsize=(9,4.5));x=np.arange(len(cfg));w=.25
        for i,c in enumerate(coh):ax.bar(x+(i-1)*w,[100*float(d[c,k]['unsafe_accept_rate']) for k in cfg],w,label=c.replace('_',' '))
        ax.set_xticks(x,['Full','−version','−state','−closure','−replay','No L4']);ax.set_ylabel('Unsafe acceptances (% of cases)');ax.legend(fontsize=8);ax.set_title('Fixed-plan L4 component ablation')
    fig.tight_layout()
    for ext in ('png','svg'):fig.savefig(folder/f'figure_{stage}.{ext}',dpi=300,bbox_inches='tight')
    plt.close(fig)
def main(argv=None):
    root=Path(os.environ.get('GEOAI_DRIVE_PROJECT','/content/drive/MyDrive/GeoAI_L1L4'));p=argparse.ArgumentParser();p.add_argument('--input',type=Path,default=root/'geoai_real_dev');p.add_argument('--results',type=Path,default=root/'geoai_article_v1_test');p.add_argument('--output',type=Path);p.add_argument('--stage',choices=['09','10','both'],default='both');a=p.parse_args(argv);out=a.output or a.results
    require(not out.resolve().is_relative_to(a.input.resolve()),'Never write into DEV source directory');out.mkdir(parents=True,exist_ok=True)
    files={n:(a.input if n.startswith(('01','02')) else a.results)/n for n in HASHES};hashes={n:audit(path,HASHES[n]) for n,path in files.items()}
    for n in ('03_baselines.zip','04_verification.zip','05_evaluation.zip'):
        m=j(files[n],'manifest.json');require(m['protocol_id']==PROTOCOL and not m['smoke'] and m['split']=='test',f'Protocol mismatch {n}')
    z=files['02_benchmark.zip'];cs={c:j(z,c+'.json') for c in ('Helsinki','Ternopil')};ts=index([t for t in j(z,'tasks.json') if t['split']=='test'],lambda t:t['task_id']);refs=j(z,'private_reference.json')
    for c in cs.values():city_check(c)
    require(len(ts)==120 and Counter((t['city'],t['family']) for t in ts.values())=={(c,f):10 for c in cs for f in ('buffer','overlay','aggregation','multi_step','routing','dynamic')},'Task distribution mismatch')
    for t in ts.values():require(t['task_id'] in refs and t['dataset_version']==cs[t['city']]['version'] and t['state_id']==state_id(t['closed_edges']),'Task provenance mismatch')
    ev=files['05_evaluation.zip'];rl=table(ev,'run_level.csv');base=jl(files['03_baselines.zip'],'runs.jsonl');methods=jl(files['04_verification.zip'],'methods.jsonl');require(len(index(base,key))==1080 and len(index(methods,lambda r:(*key(r),r['method'])))==len(index(rl,lambda r:(*key(r),r['method'])))==5400,'Record count mismatch');require(all(r['protocol_id']==PROTOCOL for r in base+methods),'Record protocol mismatch')
    common=dict(analysis='retrospective_CPU_only',protocol_id=PROTOCOL,source_sha256=hashes,script_sha256=sha(Path(__file__)),python=sys.version,packages={k:im.version(k) for k in ('numpy','networkx','matplotlib')},created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),llm_calls=0)
    with tempfile.TemporaryDirectory(prefix='geoai0910_') as work:
        for stage,name in [('09','09_deterministic_baseline'),('10','10_L4_ablation')]:
            if a.stage not in ('both',stage):continue
            target=out/(name+'.zip')
            if target.exists():
                audit(target);m=j(target,'manifest.json');require(m['source_sha256']==hashes and m['script_sha256']==common['script_sha256'],'Existing result differs; choose new output folder');print('Verified existing',target,flush=True);continue
            folder=Path(work)/name;folder.mkdir();extra=stage09(folder,cs,ts,refs,rl) if stage=='09' else stage10(folder,cs,ts,refs,base,methods,rl,table(ev,'natural_ablation_trials.csv'),table(ev,'fault_trials.csv'),table(ev,'fault_ablation_trials.csv'));figures(folder,stage);writej(folder/'manifest.json',dict(common,stage=stage,**extra));writej(folder/'checksums.json',{p.name:sha(p) for p in sorted(folder.iterdir()) if p.is_file()});tmp=Path(work)/target.name
            with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=5) as z:
                for f in sorted(folder.iterdir()):z.write(f,f.name)
            audit(tmp);temp=target.with_name(target.name+'.tmp');require(not target.exists() and not temp.exists(),'Output already exists; no overwrite');shutil.copyfile(tmp,temp);require(sha(temp)==sha(tmp),'Copy checksum mismatch');os.replace(temp,target);print('Saved',target,sha(target),flush=True)
    print('Done. No changes to original archives; zero LLM calls.',flush=True)
if __name__=='__main__':main()
