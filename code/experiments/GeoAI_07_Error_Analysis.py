"""Stage 07: read-only retrospective diagnostics of the frozen GeoAI TEST run.
Python 3; dependencies: pandas, numpy, matplotlib. No GPU, model calls or network.
Optional GEOAI_STAGE07_INPUT and GEOAI_STAGE07_OUTPUT directory overrides.
"""
from pathlib import Path
import os, json, hashlib, zipfile, tempfile, shutil, re, ast
from collections import Counter
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

VERSION = '1.0.0-diagnostic'
KEY = ['task_id','model','rep']
METHODS = ['B1','B2','B3','B4','L1234']
FAMILIES = ['buffer','overlay','aggregation','multi_step','routing','dynamic']
MODEL_SHORT = {'Qwen/Qwen2.5-3B-Instruct':'Qwen 3B','Qwen/Qwen2.5-7B-Instruct':'Qwen 7B','mistralai/Mistral-7B-Instruct-v0.3':'Mistral 7B'}
DEFAULT = '/content/drive/MyDrive/GeoAI_L1L4/geoai_article_v1_test'

def require(condition, msg):
    if not condition: raise ValueError(msg)

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1048576),b''): h.update(b)
    return h.hexdigest()

def load_archive(path):
    require(path.is_file(),f'Missing required archive: {path}')
    with zipfile.ZipFile(path) as z:
        names=z.namelist(); require(len(set(names))==len(names),f'Duplicate ZIP members: {path}')
        checks=json.loads(z.read('checksums.json'))
        require(set(checks)==set(names)-{'checksums.json'},f'Unexpected ZIP entries: {path}')
        data={n:z.read(n) for n in checks}
        for n,b in data.items(): require(hashlib.sha256(b).hexdigest()==checks[n],f'Checksum mismatch: {path.name}/{n}')
    m=json.loads(data['manifest.json'])
    require(m['split']=='test' and m['smoke'] is False,f'Not a real TEST archive: {path}')
    return data,m

def csvread(d,n):
    import io
    return pd.read_csv(io.BytesIO(d[n]),keep_default_na=False)

def jsonl(d,n):return [json.loads(x) for x in d[n].splitlines() if x.strip()]
def key(x):return tuple(x[k] for k in KEY)
def index(rows,fields):
    result={tuple(x[k] for k in fields):x for x in rows}; require(len(result)==len(rows),'Duplicate natural keys');return result

def codes(x):return sorted(set(str(e).split(':',1)[0] for e in x or []))
def compact(x):return json.dumps(x,ensure_ascii=False,sort_keys=True)
def boolcols(df,cols):
    for c in cols:
        require(set(df[c].unique()) <= {True,False,'True','False'},f'Invalid boolean: {c}')
        df[c]=df[c].map(lambda x:x is True or x=='True' or x==True).astype(bool)
    return df

def plan_info(plan,intent):
    """Non-exclusive descriptive tags; not causal attribution or corrected predictions."""
    steps=plan.get('steps',[]) if isinstance(plan,dict) else []
    steps=steps if isinstance(steps,list) else []
    ops=[s.get('op') for s in steps if isinstance(s,dict)]
    near=[s.get('args',{}) for s in steps if isinstance(s,dict) and s.get('op')=='near_stop']
    near=[a for a in near if isinstance(a,dict)]
    tags=[]
    if not isinstance(plan,dict):tags.append('no_parsed_plan')
    if not near:tags.append('no_near_stop_step')
    if len(steps)>1:tags.append('multiple_steps')
    if ops and ops[-1] not in ('near_stop','intersection','in_window'):tags.append('last_operation_not_id_selection')
    if near and not any(a.get('stop_id')==intent.get('stop_id') for a in near):tags.append('no_matching_stop_id')
    if near and not any(type(a.get('radius_m')) in (int,float) and a['radius_m']==intent.get('radius_m') for a in near):tags.append('no_matching_numeric_radius')
    if near and not any(a.get('stop_id')==intent.get('stop_id') and type(a.get('radius_m')) in (int,float) and a['radius_m']==intent.get('radius_m') for a in near):tags.append('no_joint_matching_stop_radius')
    return ops,near,tags

def metric_table(r,groups):
    g=r.groupby(groups,sort=True,dropna=False)
    t=g.agg(n=('accepted','size'),unique_tasks=('task_id','nunique'),executed=('executed','sum'),spatial_correct=('spatial_correct','sum'),good=('good','sum'),accepted=('accepted','sum'),safe_accept=('safe_accept','sum'),unsafe_accept=('unsafe_accept','sum'),false_reject=('false_reject','sum'),recovered=('recovered','sum')).reset_index()
    for c in ['executed','spatial_correct','good','accepted','safe_accept','unsafe_accept','false_reject','recovered']:t[c+'_rate_all']=t[c]/t.n
    t['accepted_risk']=t.unsafe_accept/t.accepted.replace(0,np.nan)
    t['false_reject_given_good']=t.false_reject/t.good.replace(0,np.nan)
    return t

def savefig(fig,out,name):
    fig.savefig(out/(name+'.png'),dpi=300,bbox_inches='tight',facecolor='white')
    fig.savefig(out/(name+'.svg'),bbox_inches='tight',facecolor='white');plt.close(fig)

def main():
    src=Path(os.getenv('GEOAI_STAGE07_INPUT',DEFAULT)); dest=Path(os.getenv('GEOAI_STAGE07_OUTPUT',str(src)))
    archives=['02_benchmark_audit.zip','03_baselines.zip','04_verification.zip','05_evaluation.zip']
    payload={}; manifests={}; hashes={}
    for name in archives:
        path=src/name; payload[name],manifests[name]=load_archive(path);hashes[name]=sha(path)
    protocol=manifests[archives[0]]['protocol_id']
    for name,m in manifests.items():
        require(m['protocol_id']==protocol,f'Protocol mismatch: {name}')
        for dep,h in m.get('dependencies',{}).items():
            if dep in hashes:require(hashes[dep]==h,f'Dependency hash mismatch: {name}/{dep}')
    b=payload[archives[0]];d=payload[archives[1]];v=payload[archives[2]];e=payload[archives[3]]
    tasks=csvread(b,'expert_review_template.csv');tasks=tasks[tasks.split=='test'].copy();require(len(tasks)==120 and tasks.task_id.is_unique,'TEST task mismatch')
    intents={x.task_id:json.loads(x.intent) for x in tasks.itertuples()}; meta=tasks.set_index('task_id').to_dict('index')
    base=index(jsonl(d,'runs.jsonl'),KEY); ver=index(jsonl(v,'methods.jsonl'),KEY+['method'])
    r=boolcols(csvread(e,'run_level.csv'),['executed','spatial_correct','current','good','accepted','safe_accept','unsafe_accept','false_reject','initial_good','recovered'])
    require(len(base)==1080 and len(ver)==len(r)==5400,'Unexpected trajectory count')
    require(not r.duplicated(KEY+['method']).any(),'Duplicate evaluation rows')
    expected={(t,m,i) for t in intents for m in MODEL_SHORT for i in range(3)}
    require(set(base)==expected and set(ver)=={k+(m,) for k in expected for m in METHODS} and set(r[KEY+['method']].itertuples(index=False,name=None))==set(ver),'Incomplete trajectory grid')
    require((r.good==(r.spatial_correct & r.current)).all() and (r.safe_accept==(r.good & r.accepted)).all() and (r.unsafe_accept==(~r.good & r.accepted)).all() and (r.false_reject==(r.good & ~r.accepted)).all(),'Outcome invariant failed')
    for x in r.itertuples(index=False):
        q=ver[(x.task_id,x.model,x.rep,x.method)]
        require(q['decision']['accept']==x.accepted and q['run']['executed']==x.executed,'Stage 04/05 decision disagreement')
    f=boolcols(csvread(e,'fault_trials.csv'),['injected_defect','executed','spatial_correct','current','oracle_good','rejected'])
    f=f[f.method=='L1234'].copy();require(len(f)==860 and f.case_id.is_unique,'Controlled-case mismatch')
    f['accepted']=~f.rejected
    f['unsafe_accepted']=f.accepted & ~f.oracle_good
    f['benign_mutation']=f.injected_defect & f.oracle_good
    a=r[r.method=='L1234'].copy()
    dest.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='geoai07_') as temp:
        out=Path(temp)/'stage07';out.mkdir()
        def write(df,n):df.to_csv(out/(n+'.csv'),index=False,encoding='utf-8-sig')
        # 07.1: trace-level buffer diagnostics, raw and final plan details
        detail=[]; tagrows=[]
        for x in r[r.family=='buffer'].itertuples(index=False):
            k=(x.task_id,x.model,x.rep); initial=base[k]['initial']; q=ver[k+(x.method,)]; intent=intents[x.task_id]
            for phase,plan,run,errs in [('initial',initial.get('plan'),base[k]['initial_run'],[]),('final',q.get('plan'),q['run'],q['decision'].get('errors',[]))]:
                # Each initial trajectory appears only once, under B1.
                if phase=='initial' and x.method!='B1':continue
                ops,near,tags=plan_info(plan,intent)
                result=run.get('result') or {};actual=result.get('value');kind=result.get('kind')
                detail.append(dict(task_id=x.task_id,city=x.city,model=x.model,rep=x.rep,method=x.method,phase=phase,expected_stop=intent.get('stop_id'),expected_radius_m=intent.get('radius_m'),reference_summary=meta[x.task_id]['reference_summary'],operations=compact(ops),near_stop_arguments=compact(near),plan=compact(plan),executed=run['executed'],result_kind=kind,result_count=len(actual) if kind=='ids' and isinstance(actual,list) else None,error=run.get('error'),parse_error=initial.get('parse_error') if phase=='initial' else None,verification_errors=compact(errs),tags=';'.join(tags),spatial_correct=x.spatial_correct,good=x.good,accepted=x.accepted))
                for tag in tags:tagrows.append(dict(task_id=x.task_id,model=x.model,rep=x.rep,method=x.method,phase=phase,tag=tag))
        bd=pd.DataFrame(detail);write(bd,'07_1_buffer_trajectory_details');tags=pd.DataFrame(tagrows)
        write(tags.groupby(['phase','method','model','tag']).size().rename('n_trajectories').reset_index(),'07_1_buffer_plan_tags')
        write(metric_table(r[r.family=='buffer'],['model','method']),'07_1_buffer_metrics')
        write(bd.groupby(['phase','method','model','executed','result_kind'],dropna=False).size().rename('n').reset_index(),'07_1_buffer_result_kinds')
        # 07.2: false rejections and all recorded verification errors.
        fr=[];errors=[]
        for x in r.itertuples(index=False):
            q=ver[(x.task_id,x.model,x.rep,x.method)]; errs=q['decision'].get('errors',[])
            for c in codes(errs):errors.append(dict(task_id=x.task_id,city=x.city,family=x.family,model=x.model,rep=x.rep,method=x.method,code=c,level=c.split('_')[0],good=x.good,accepted=x.accepted,false_reject=x.false_reject))
            if x.method=='L1234' and x.false_reject:
                unexpected=[]
                for err in errs:
                    m=re.search(r"expected keys (\[.*?\]); got (\[.*?\])",err)
                    if m:
                        unexpected.extend(sorted(set(ast.literal_eval(m[2]))-set(ast.literal_eval(m[1]))))
                fr.append(dict(task_id=x.task_id,city=x.city,family=x.family,model=x.model,rep=x.rep,unexpected_keys=';'.join(sorted(set(unexpected))),codes=';'.join(codes(errs)),errors=compact(errs),plan=compact(q.get('plan')),repair_count=x.repair_count))
        fr=pd.DataFrame(fr);write(fr,'07_2_false_rejection_cases');write(fr.groupby(['family','model','unexpected_keys','codes'],dropna=False).size().rename('n').reset_index(),'07_2_false_rejection_summary')
        err=pd.DataFrame(errors);write(err,'07_2_error_events');write(err.groupby(['method','family','model','level','code']).size().rename('n_trajectories_with_code').reset_index(),'07_4_error_matrix')
        # 07.3: separate detection of injected mutations from unsafe-result blocking.
        missed=f[f.injected_defect & f.accepted].merge(tasks[['task_id','intent','reference_summary']],on='task_id',validate='many_to_one')
        write(missed,'07_3_undetected_injections');write(f,'07_3_controlled_case_classification')
        fault_summary=f.groupby(['fault','injected_defect']).agg(n=('case_id','size'),rejected=('rejected','sum'),oracle_good=('oracle_good','sum'),benign_mutations=('benign_mutation','sum'),unsafe_accepted=('unsafe_accepted','sum')).reset_index();fault_summary['rejection_rate']=fault_summary.rejected/fault_summary.n;write(fault_summary,'07_3_fault_summary')
        # 07.4: rates on full denominator, not just cases with errors.
        matrix=metric_table(r,['city','family','model','method']);write(matrix,'07_4_full_metrics_matrix')
        bylevel=err.assign(present=1).drop_duplicates(KEY+['method','level']).groupby(['family','model','method','level']).present.sum().reset_index()
        denom=r.groupby(['family','model','method']).size().rename('n').reset_index();levels=pd.DataFrame({'level':['L1','L2','L3','L4']});full=denom.merge(levels,how='cross').merge(bylevel,on=['family','model','method','level'],how='left');full['present']=full.present.fillna(0).astype(int);full['rate']=full.present/full.n;write(full,'07_4_level_matrix')
        # 07.5: discrete strategy operating points, not a calibrated threshold curve.
        overall=metric_table(r,['method']);write(overall,'07_5_risk_coverage');write(metric_table(r,['model','method']),'07_5_risk_coverage_by_model')
        write(csvread(e,'paired_cluster_bootstrap.csv'),'07_5_paired_cluster_bootstrap_original')
        # Paired task-cluster resampling, same clusters for all strategies; post-hoc.
        rng=np.random.default_rng(20261210); tids=sorted(intents); draws=rng.integers(0,len(tids),size=(3000,len(tids)))
        ci=[]
        for method in METHODS:
            z=r[r.method==method].groupby('task_id')[['accepted','unsafe_accept','safe_accept']].sum().reindex(tids).to_numpy(); totals=z[draws].sum(axis=1); risk=np.divide(totals[:,1],totals[:,0],out=np.full(len(draws),np.nan),where=totals[:,0]>0)
            for metric,values in [('coverage',totals[:,0]/1080),('safe_accept_rate',totals[:,2]/1080),('unsafe_accept_rate',totals[:,1]/1080),('accepted_risk',risk)]:
                ci.append(dict(method=method,metric=metric,ci95_low=np.nanquantile(values,.025),ci95_high=np.nanquantile(values,.975),draws=3000,n_tasks=120,note='Empirical task-cluster bootstrap; zero events give degenerate empirical interval, not a bound on future risk.'))
        write(pd.DataFrame(ci),'07_5_cluster_intervals_diagnostic')
        # 07.6: publication-ready figures in English, with explicit denominators.
        plt.rcParams.update({'font.size':10,'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False})
        bm=metric_table(r[(r.family=='buffer') & r.method.isin(['B1','L1234'])],['model','method'])
        fig,ax=plt.subplots(figsize=(8,4.2));xx=np.arange(3);w=.19
        for j,(method,metric,label,color) in enumerate([('B1','executed_rate_all','B1 executed','#a6bddb'),('B1','spatial_correct_rate_all','B1 spatially correct','#617c9c'),('L1234','executed_rate_all','L1–L4 executed','#a1c9a5'),('L1234','spatial_correct_rate_all','L1–L4 spatially correct','#39845d')]):
            z=bm[bm.method==method].set_index('model').reindex(MODEL_SHORT);ax.bar(xx+(j-1.5)*w,100*z[metric],w,label=label,color=color)
        ax.set(xticks=xx,xticklabels=list(MODEL_SHORT.values()),ylabel='Trajectories (%)',ylim=(0,110),title='Buffer tasks: execution versus spatial correctness');ax.legend(fontsize=8,ncol=2,loc='upper center');ax.text(.01,-.17,'60 trajectories per model and strategy; same initial trajectories.',transform=ax.transAxes,fontsize=8);savefig(fig,out,'fig07a_buffer_diagnostics')
        fig,ax=plt.subplots(figsize=(8,4.4));counts=fr.groupby('family').size().reindex(FAMILIES,fill_value=0); bars=ax.barh(counts.index,counts.values,color='#d9a66f');ax.bar_label(bars,padding=3);ax.set(xlabel='Correct/current trajectories rejected',title='False rejection by task family (L1–L4)');savefig(fig,out,'fig07b_false_rejections')
        fig,ax=plt.subplots(figsize=(8,4.2)); inj=f[f.injected_defect]; vals=[int((inj.rejected).sum()),int((inj.accepted & inj.oracle_good).sum()),int((inj.accepted & ~inj.oracle_good).sum())];bars=ax.bar(['Rejected mutation','Accepted, oracle-good','Accepted, oracle-bad'],vals,color=['#527a99','#9ec3a5','#c96a6a']);ax.bar_label(bars,padding=4);ax.set(ylabel='Injected cases',ylim=(0,max(vals)*1.12),title=f'Injected mutations: outcome classification (n={len(inj)})');savefig(fig,out,'fig07c_injection_outcomes')
        p=full[full.method=='L1234'].pivot(index=['family','model'],columns='level',values='rate').reindex(pd.MultiIndex.from_product([FAMILIES,list(MODEL_SHORT)],names=['family','model'])).reindex(columns=['L1','L2','L3','L4']); fig,ax=plt.subplots(figsize=(7,9));im=ax.imshow(100*p.to_numpy(),vmin=0,vmax=100,cmap='Blues',aspect='auto');ax.set(xticks=range(4),xticklabels=p.columns,yticks=range(len(p)),yticklabels=[f'{f} / {MODEL_SHORT[m]}' for f,m in p.index],title='Final verification flags by task and model');
        for i in range(len(p)):
            for j in range(4):
                val=100*p.iloc[i,j];ax.text(j,i,f'{val:.0f}',ha='center',va='center',fontsize=8,color='white' if val>55 else '#222222')
        fig.colorbar(im,ax=ax,label='Trajectories flagged (%)');savefig(fig,out,'fig07d_verification_heatmap')
        fig,ax=plt.subplots(figsize=(7,5));offsets={'B1':(7,8),'B2':(8,-11),'B3':(8,5),'B4':(7,7),'L1234':(7,8)}
        for x in overall.itertuples():
            xx=100*x.accepted_rate_all; yy=100*x.accepted_risk;ax.scatter(xx,yy,s=65,color='#3a8862' if x.method=='L1234' else '#587d9a');ax.annotate('L1–L4' if x.method=='L1234' else x.method,(xx,yy),xytext=offsets[x.method],textcoords='offset points')
        ax.set(xlabel='Coverage (% of 1,080 trajectories)',ylabel='Risk (% of accepted trajectories)',title='Discrete strategy operating points',xlim=(0,100),ylim=(-1,max(20,100*overall.accepted_risk.max()+3)));ax.grid(alpha=.2);savefig(fig,out,'fig07e_risk_coverage')
        # Hardware provenance; no pooled speed ranking.
        hw=[]
        for k,x in base.items():hw.append(dict(task_id=k[0],model=k[1],rep=k[2],method='initial',gpu=x['initial'].get('hardware',{}).get('gpu','unknown')))
        for k,x in ver.items():
            for repair in x.get('repairs',[]):hw.append(dict(task_id=k[0],model=k[1],rep=k[2],method=k[3],gpu=repair.get('hardware',{}).get('gpu','unknown')))
        write(pd.DataFrame(hw).groupby(['model','method','gpu']).size().rename('generation_calls').reset_index(),'07_6_hardware_provenance')
        summary={'protocol_id':protocol,'stage':'07','version':VERSION,'analysis_type':'post-hoc diagnostic; frozen TEST results; no new model calls or verifier changes','baseline_trajectories':len(base),'strategy_evaluations':len(r),'test_tasks':len(tasks),'false_rejections':int(a.false_reject.sum()),'safe_accept':int(a.safe_accept.sum()),'unsafe_accept':int(a.unsafe_accept.sum()),'injected_cases':len(inj),'injections_rejected':int(inj.rejected.sum()),'undetected_injections':len(missed),'undetected_oracle_good':int(missed.oracle_good.sum()),'undetected_oracle_bad':int((~missed.oracle_good).sum()),'clean_cases':int((~f.injected_defect).sum()),'input_sha256':hashes,'script_sha256':sha(Path(__file__))}
        (out/'manifest.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
        (out/'README.md').write_text(f'''# Stage 07 — retrospective diagnostics\n\nProtocol: `{protocol}`\n\n- {len(base)} initial trajectories, {len(r)} strategy evaluations; {len(tasks)} task clusters.\n- Full verifier: {summary['safe_accept']} safe accepts, {summary['unsafe_accept']} unsafe accepts, {summary['false_rejections']} false rejections.\n- Injected cases: {len(inj)}; rejected: {summary['injections_rejected']}; accepted oracle-good mutations: {summary['undetected_oracle_good']}; accepted oracle-bad: {summary['undetected_oracle_bad']}.\n\nAll analyses are post-hoc on frozen TEST results. Descriptive tags overlap and do not establish causal mechanisms. `oracle_good` is inherited from Stage 05, not an independent expert judgment. Mutation rejection and unsafe-result rejection are different endpoints. No new LLM generation, repair or verifier modification. Error flags are non-exclusive and reflect final recorded decisions; an absent flag is not evidence of an independently passed test. Risk–coverage plots contain discrete operating points, not a calibrated threshold curve. Cluster intervals are empirical, and zero observed unsafe accepts do not guarantee zero future risk. Timing comparisons are confounded by GPU differences; hardware provenance is reported separately. Expert review remains outside this script. Any method revision requires a fresh held-out test.\n\nTables 07_1–07_6 and figures fig07a–e are publication support, not additional independent experiments.\n''',encoding='utf-8')
        checks={p.name:sha(p) for p in sorted(out.iterdir()) if p.is_file()};(out/'checksums.json').write_text(json.dumps(checks,indent=2),encoding='utf-8')
        archive=Path(temp)/'07_error_analysis.zip'
        with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
            for p in sorted(out.iterdir()):z.write(p,p.name)
        target=dest/archive.name;tmp=dest/(archive.name+'.tmp');shutil.copyfile(archive,tmp);require(sha(tmp)==sha(archive),'Copy checksum mismatch');os.replace(tmp,target)
        print(json.dumps(summary,indent=2));print('STAGE 07 SAVED:',target,'SHA256:',sha(target))

if __name__=='__main__':main()
