"""Original stage definition; loaded by run_stage.py into the shared namespace."""
def stage_05():
    import numpy as np, pandas as pd, matplotlib.pyplot as plt
    cs,ts=selected_tasks();tasks={t["task_id"]:t for t in ts}
    # This is the only model-outcome scoring stage that loads the frozen reference labels.
    refs=read_zip_json(require_source("02_benchmark.zip"),"private_reference.json")
    base=load_stage_rows(3,"runs.jsonl",("task_id","model","rep"))
    methods=load_stage_rows(4,"methods.jsonl",("task_id","model","rep","method"))
    assert len(base)==len(ts)*len(MODELS)*REPS and len(methods)==len(base)*len(METHODS)
    folder=ROOT/STAGES[5];folder.mkdir(exist_ok=True)
    baserows=[];good_initial={};raw_errors=[];hardware=set()
    for key,b in base.items():
        t=tasks[b["task_id"]];c=cs[t["city"]];x=b["initial"];raw=b["raw_run"];norm=b["initial_run"]
        raw_correct=score(raw,t,c,refs);norm_correct=score(norm,t,c,refs)
        good_initial[key]=norm_correct and version_consistent(x["plan"],norm,t)
        baserows.append({"task_id":t["task_id"],"city":t["city"],"family":t["family"],"model":b["model"],"rep":b["rep"],
            "raw_schema_valid":x["raw_schema_valid"],"normalized_schema_valid":x["normalized_schema_valid"],
            "parsed_json":x["parse_error"] is None,"type_normalized":bool(x["normalizations"]),
            "normalization_count":len(x["normalizations"]),"raw_executed":raw["executed"],"normalized_executed":norm["executed"],
            "raw_spatial_correct":raw_correct,"normalized_spatial_correct":norm_correct,"raw_executed_incorrect":raw["executed"] and not raw_correct,
            "normalized_executed_incorrect":norm["executed"] and not norm_correct,"normalized_good":good_initial[key],
            "generation_s":x["seconds"],"execution_s":norm["elapsed_s"],"input_tokens":x["input_tokens"],"output_tokens":x["output_tokens"],"possibly_truncated":x["possibly_truncated"],
            "raw_error":raw["error"],"normalized_error":norm["error"],"parse_error":x["parse_error"]})
        hardware.add(canonical(x["hardware"]))
        if x["parse_error"]:raw_errors.append({"task_id":t["task_id"],"model":b["model"],"rep":b["rep"],"phase":"parse","error":x["parse_error"]})
        for phase,run in [("raw",raw),("normalized",norm)]:
            if run["error"]:raw_errors.append({"task_id":t["task_id"],"model":b["model"],"rep":b["rep"],"phase":phase,"error":run["error"]})
    bdf=pd.DataFrame(baserows);bdf.to_csv(folder/"baseline_raw_vs_normalized.csv",index=False)
    nmetrics=["parsed_json","raw_schema_valid","normalized_schema_valid","type_normalized","raw_executed","normalized_executed","raw_spatial_correct","normalized_spatial_correct","raw_executed_incorrect","normalized_executed_incorrect","normalized_good","possibly_truncated"]
    bdf.groupby("model")[nmetrics].mean().to_csv(folder/"normalization_summary_by_model.csv")
    bdf[nmetrics].mean().rename("fraction").to_csv(folder/"normalization_summary_overall.csv")
    pd.DataFrame(raw_errors,columns=["task_id","model","rep","phase","error"]).to_csv(folder/"generation_execution_errors.csv",index=False)
    rows=[]
    for key,m in methods.items():
        tid,model,rep,method=key;t=tasks[tid];c=cs[t["city"]];b=base[(tid,model,rep)]
        run=m["run"];correct=score(run,t,c,refs);current=version_consistent(m["plan"],run,t);good=correct and current
        accept=m["decision"]["accept"];initial_good=good_initial[(tid,model,rep)]
        for repair in m["repairs"]:hardware.add(canonical(repair["hardware"]))
        rows.append({"task_id":tid,"city":t["city"],"family":t["family"],"model":model,"rep":rep,"method":method,
            "executed":run["executed"],"spatial_correct":correct,"current":current,"good":good,"accepted":accept,
            "safe_accept":accept and good,"unsafe_accept":accept and not good,"false_reject":not accept and good,
            "silent_spatial_error":run["executed"] and not correct,"initial_good":initial_good,
            "recovered":not initial_good and good and accept,"repair_count":len(m["repairs"]),
            "extra_s":m["extra_s"],"initial_s":b["initial"]["seconds"]+b["initial_run"]["elapsed_s"],
            "total_s":m["extra_s"]+b["initial"]["seconds"]+b["initial_run"]["elapsed_s"],
            "failure_codes":";".join(x.split(":")[0] for x in m["decision"]["errors"]),
            "failure_details":";".join(m["decision"]["errors"])})
    df=pd.DataFrame(rows);df.to_csv(folder/"run_level.csv",index=False)
    assert not df.duplicated(["task_id","model","rep","method"]).any()
    def ratio(a,b):return a/b if b else np.nan
    def agg(g):
        return {"n":len(g),"unique_tasks":g.task_id.nunique(),"execution_rate":g.executed.mean(),"spatial_accuracy":g.spatial_correct.mean(),
                "state_and_spatial_accuracy":g.good.mean(),"coverage":g.accepted.mean(),"safe_accept_rate":g.safe_accept.mean(),
                "unsafe_accept_rate_all":g.unsafe_accept.mean(),"accepted_risk":ratio(g.unsafe_accept.sum(),g.accepted.sum()),
                "false_accept_rate_given_bad":ratio(g.unsafe_accept.sum(),(~g.good).sum()),
                "false_reject_rate_given_good":ratio(g.false_reject.sum(),g.good.sum()),
                "silent_spatial_error_rate_given_executed":ratio(g.silent_spatial_error.sum(),g.executed.sum()),
                "recovery_rate_given_initial_bad":ratio(g.recovered.sum(),(~g.initial_good).sum()),
                "mean_extra_seconds":g.extra_s.mean(),"median_extra_seconds":g.extra_s.median(),
                "mean_total_seconds":g.total_s.mean(),"mean_repairs":g.repair_count.mean()}
    def grouped(cols):
        return pd.DataFrame([dict(zip(cols,k if isinstance(k,tuple) else (k,)),**agg(g)) for k,g in df.groupby(cols,sort=False)])
    summary=grouped(["method"])
    for name,table in [("metrics_overall",summary),("metrics_by_model",grouped(["model","method"])),
                       ("metrics_by_city",grouped(["city","method"])),("metrics_by_family",grouped(["family","method"])),
                       ("metrics_by_model_city",grouped(["model","city","method"]))]:
        table.to_csv(folder/(name+".csv"),index=False)

    # Paired task-cluster bootstrap; resample unique tasks within city×family,
    # retaining all model/repeat/method observations jointly. Never count repeats as independent tasks.
    rng=np.random.default_rng(SEED);draws=3000
    def boot_mean(series):
        groups=[g.to_numpy(dtype=float) for _,g in series.groupby(level=["city","family"])]
        n=sum(len(g) for g in groups);boot=np.zeros(draws)
        for g in groups:
            ind=rng.integers(0,len(g),size=(draws,len(g)));boot+=g[ind].sum(axis=1)/n
        return float(series.mean()),float(np.quantile(boot,.025)),float(np.quantile(boot,.975)),n
    delta=[];interval=[]
    for model,subset in [("ALL",df)]+[(m,df[df.model==m]) for m in MODELS]:
        for metric in ("safe_accept","unsafe_accept","spatial_correct","accepted"):
            pivot=subset.groupby(["task_id","city","family","method"])[metric].mean().unstack("method")
            for method in METHODS:
                value,low,high,n=boot_mean(pivot[method])
                interval.append({"model":model,"metric":metric,"method":method,"estimate":value,"ci95_low":low,"ci95_high":high,"n_tasks":n,"draws":draws})
                if method=="L1234":continue
                d=pivot["L1234"]-pivot[method];v,lo,hi,n=boot_mean(d)
                delta.append({"model":model,"metric":metric,"comparison":"L1234 - "+method,"delta":v,"ci95_low":lo,"ci95_high":hi,"n_tasks":n,"draws":draws})
    pd.DataFrame(interval).to_csv(folder/"task_cluster_confidence_intervals.csv",index=False)
    pd.DataFrame(delta).to_csv(folder/"paired_cluster_bootstrap.csv",index=False)

    # Natural trajectory ablation, fixed initial plan, no repair/no oracle feedback.
    ab=[]
    for key,b in base.items():
        t=tasks[b["task_id"]];c=cs[t["city"]];run=b["initial_run"];full=validate_result(b["initial"]["plan"],c,t,run)
        for omit in ("none",*LEVELS):
            a=projected_accept(full,[l for l in LEVELS if l!=omit],run["executed"]);good=good_initial[key]
            ab.append({"task_id":t["task_id"],"city":t["city"],"family":t["family"],"model":b["model"],"rep":b["rep"],"omit":omit,
                       "accepted":a,"safe_accept":a and good,"unsafe_accept":a and not good,"false_reject":not a and good})
    ab=pd.DataFrame(ab);ab.to_csv(folder/"natural_ablation_trials.csv",index=False)
    ab.groupby("omit")[["accepted","safe_accept","unsafe_accept","false_reject"]].agg(["mean","sum"]).to_csv(folder/"natural_ablation_summary.csv")

    # Controlled fault cases are per task, not per replica/model. B3 requires
    # generation, so omitted from this separate static screening study.
    fault=[];fa=[]
    for t in ts:
        c=cs[t["city"]]
        for kind,is_fault,p,run in fault_cases(c,t):
            full=validate_result(p,c,t,run);spatial=score(run,t,c,refs);current=version_consistent(p,run,t)
            common={"case_id":t["task_id"]+"|"+kind,"task_id":t["task_id"],"city":t["city"],"family":t["family"],
                   "fault":kind,"injected_defect":is_fault,"executed":run["executed"],"spatial_correct":spatial,
                   "current":current,"oracle_good":spatial and current}
            for method in ("B1","B2","B4","L1234"):
                levels=METHODS[method];accept=projected_accept(full,levels,run["executed"])
                fault.append({**common,"method":method,"rejected":not accept,"errors":";".join(e.split(":")[0] for l in levels for e in full["checks"].get(l,[]))})
            for omit in ("none",*LEVELS):
                levels=[l for l in LEVELS if l!=omit];accept=projected_accept(full,levels,run["executed"])
                fa.append({**common,"omit":omit,"rejected":not accept})
    ft=pd.DataFrame(fault);fat=pd.DataFrame(fa)
    ft.to_csv(folder/"fault_trials.csv",index=False);fat.to_csv(folder/"fault_ablation_trials.csv",index=False)
    fs=ft.groupby(["fault","injected_defect","method"]).rejected.agg(rejection_rate="mean",rejected_n="sum",n="count").reset_index()
    fs.to_csv(folder/"fault_detection_by_type.csv",index=False)
    fa_summary=fat.groupby(["fault","injected_defect","omit"]).rejected.agg(rejection_rate="mean",rejected_n="sum",n="count").reset_index()
    fa_summary.to_csv(folder/"fault_ablation_by_type.csv",index=False)
    controlled=[]
    for m,g in ft.groupby("method",sort=False):
        bad=g[g.injected_defect];clean=g[~g.injected_defect]
        controlled.append({"method":m,"injected_cases":len(bad),"detected_defects":int(bad.rejected.sum()),"detection_rate":bad.rejected.mean(),
                           "clean_cases":len(clean),"false_rejections":int(clean.rejected.sum()),"clean_false_rejection_rate":clean.rejected.mean(),
                           "note":"injection detection, not natural model accuracy; B2 no repair in static screening"})
    pd.DataFrame(controlled).to_csv(folder/"controlled_fault_summary.csv",index=False)
    fac=[]
    for omit,g in fat.groupby("omit",sort=False):
        bad=g[g.injected_defect];clean=g[~g.injected_defect]
        fac.append({"omit":omit,"detection_rate":bad.rejected.mean(),"detected":int(bad.rejected.sum()),"fault_n":len(bad),
                    "clean_false_rejection_rate":clean.rejected.mean(),"clean_n":len(clean)})
    pd.DataFrame(fac).to_csv(folder/"controlled_fault_ablation_summary.csv",index=False)
    # Task-cluster bootstrap for controlled detection difference (per task
    # mean across that task's injected faults; different denominator from micro rate).
    bad=ft[ft.injected_defect]
    f_pivot=bad.groupby(["task_id","city","family","method"]).rejected.mean().unstack("method")
    fci=[]
    for m in ("B1","B2","B4","L1234"):
        v,lo,hi,n=boot_mean(f_pivot[m])
        fci.append({"comparison":m,"metric":"task_macro_detection","estimate":v,"ci95_low":lo,"ci95_high":hi,"n_tasks":n})
        if m!="L1234":
            v,lo,hi,n=boot_mean(f_pivot.L1234-f_pivot[m])
            fci.append({"comparison":"L1234 - "+m,"metric":"task_macro_detection_delta","estimate":v,"ci95_low":lo,"ci95_high":hi,"n_tasks":n})
    pd.DataFrame(fci).to_csv(folder/"controlled_fault_cluster_intervals.csv",index=False)

    # Publication-ready vector figures (300 dpi raster + SVG). Explicit denominators.
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"axes.spines.top":False,
                         "axes.spines.right":False,"savefig.dpi":300})
    tag=("SMOKE — NOT SCIENTIFIC RESULTS" if SMOKE else f"{SPLIT.upper()} | {len(ts)} tasks, {len(MODELS)} models, {REPS} repetitions")
    names=list(METHODS);s=summary.set_index("method").reindex(names);xx=np.arange(len(names))
    def savefig(fig,name):
        for ext in ("png","svg"):fig.savefig(folder/(name+"."+ext),bbox_inches="tight")
        plt.close(fig)
    fig,ax=plt.subplots(figsize=(9.2,5.4),layout="constrained")
    ax.bar(xx-.2,s.safe_accept_rate,width=.4,label="Correct and accepted / all",color="#4477AA")
    ax.bar(xx+.2,s.unsafe_accept_rate_all,width=.4,label="Incorrect or stale and accepted / all",color="#CC6677")
    ax.set_xticks(xx,names);ax.set_ylim(0,1.06);ax.set_ylabel("Proportion of trajectories");ax.set_title("Acceptance and safety by verification strategy\n"+tag)
    ax.legend(frameon=False);ax.grid(axis="y",alpha=.2);savefig(fig,"fig1_decision_outcomes")
    f=fs.pivot(index="fault",columns="method",values="rejection_rate").reindex(columns=["B1","B2","B4","L1234"])
    fig,ax=plt.subplots(figsize=(8.8,7.3),layout="constrained");im=ax.imshow(f,vmin=0,vmax=1,cmap="YlGnBu",aspect="auto")
    ax.set_xticks(range(len(f.columns)),f.columns);ax.set_yticks(range(len(f.index)),[x.replace("_"," ") for x in f.index]);ax.set_title("Controlled fault rejection\n"+tag)
    for i in range(len(f)):
        for j in range(len(f.columns)):
            v=f.iloc[i,j]
            if pd.notna(v):ax.text(j,i,f"{100*v:.0f}%",ha="center",va="center",color="white" if v>.65 else "black")
    fig.colorbar(im,ax=ax,label="Rejected / applicable cases");savefig(fig,"fig2_controlled_faults")
    fig,ax=plt.subplots(figsize=(8.6,5.4),layout="constrained")
    for m in names:
        a=s.loc[m];risk=a.accepted_risk
        if pd.notna(risk):ax.scatter(a.coverage,risk,s=85,label=m);ax.annotate(m,(a.coverage,risk),xytext=(5,6),textcoords="offset points")
    ax.set(xlim=(-.02,1.05),ylim=(-.02,1.05),xlabel="Coverage: accepted / all",ylabel="Risk: incorrect / accepted",title="Risk–coverage trade-off\n"+tag)
    ax.grid(alpha=.2);savefig(fig,"fig3_risk_coverage")
    fig,axs=plt.subplots(1,2,figsize=(11,5),layout="constrained")
    x=np.arange(len(MODELS));norm=bdf.groupby("model")[["raw_executed","normalized_executed","raw_spatial_correct","normalized_spatial_correct"]].mean().reindex(MODELS)
    for ax,ls,rs,title in [(axs[0],"raw_executed","normalized_executed","Execution"),(axs[1],"raw_spatial_correct","normalized_spatial_correct","Spatial correctness")]:
        ax.bar(x-.19,norm[ls],.38,label="Raw",color="#999999");ax.bar(x+.19,norm[rs],.38,label="Type-normalized",color="#228833")
        ax.set_xticks(x,[m.split("/")[-1] for m in MODELS],rotation=18,ha="right");ax.set_ylim(0,1.05);ax.set_ylabel("Proportion");ax.set_title(title);ax.legend(frameon=False)
    fig.suptitle("Shared type-normalization diagnostic\n"+tag);savefig(fig,"fig4_normalization")

    # An evidence summary, not a fabricated manuscript. Actual measured values
    # only, denominators and limitations explicitly shown.
    def pct(x):return "NA" if pd.isna(x) else f"{100*x:.2f}%"
    lines=["# GeoAI L1–L4: experimental results",tag,"",f"Protocol: {PROTOCOL_ID}",
           f"Unique tasks: {len(ts)}; baseline trajectories: {len(base)}; strategy evaluations: {len(methods)}.",
           "", "## Natural model trajectories","",
           "| Method | Executed | Spatial accuracy | Coverage | Correct & accepted | Unsafe & accepted | Accepted risk |",
           "|---|---:|---:|---:|---:|---:|---:|"]
    for _,a in summary.iterrows():
        lines.append("| "+" | ".join([a.method,*[pct(a[k]) for k in ("execution_rate","spatial_accuracy","coverage","safe_accept_rate","unsafe_accept_rate_all","accepted_risk")]])+" |")
    lines+=["","## Controlled defects (not naturally occurring errors)","","| Method | Detected/injected | Detection | Clean falsely rejected |","|---|---:|---:|---:|"]
    for a in controlled:lines.append(f"| {a['method']} | {a['detected_defects']}/{a['injected_cases']} | {pct(a['detection_rate'])} | {a['false_rejections']}/{a['clean_cases']} |")
    lines+=["","## Limitations",
        "- Two bounded real urban AOIs; not a calibrated live urban digital twin.",
        "- OSM layers may have different source timestamps; version/provenance fault injection is simulated.",
        "- Structured intents and reference solvers are predefined; independent human validation is not completed by this notebook.",
        "- L3 uses semantic postconditions; shortest-route optimality is scored independently with Dijkstra.",
        "- Verification is retrospective on the same initial trajectory; no claim of prevention before execution.",
        "- L2 omission is not independent of the mandatory successful-execution acceptance gate.",
        "- Model results apply to recorded revisions and common 4-bit NF4/FP16 configuration; no claim about other deployments.",
        "- TEST results must not be used for further tuning while retaining the same independence claim.",
        "- Zero observed unsafe accepts is not a proof of zero population risk.",
        "- Do not publish raw data until licensing and attribution have been checked."]
    (folder/"article_results_summary.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    jwrite(folder/"model_hardware.json",[json.loads(x) for x in sorted(hardware)])
    jwrite(folder/"protocol.json",PROTOCOL)
    stage_manifest(5,folder,{"n_unique_tasks":len(ts),"n_baselines":len(base),"n_strategy_evaluations":len(df),
        "n_natural_ablation_evaluations":len(ab),"n_unique_fault_cases":int(ft.case_id.nunique()),
        "n_fault_strategy_evaluations":len(ft),"n_fault_ablation_evaluations":len(fat),
        "primary":"safe_accept and unsafe_accept rates with paired task-cluster CIs",
        "manual_review_status":"NOT_PERFORMED; expert review template in stage 02",
        "warning":"SMOKE NOT SCIENTIFIC" if SMOKE else "TEST held-out" if SPLIT=="test" else "DEV only"})
    print(summary.to_string(index=False),flush=True)
    print("Controlled fault summary:",pd.DataFrame(controlled).to_string(index=False))

