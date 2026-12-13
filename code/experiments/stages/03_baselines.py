"""Original stage definition; loaded by run_stage.py into the shared namespace."""
def stage_03():
    cs,ts=selected_tasks();folder=checkpoint_folder(3);log=folder/"runs.jsonl"
    expected={(t["task_id"],m,r) for t in ts for m in MODELS for r in range(REPS)}
    done=read_jsonl(log,("task_id","model","rep"))
    assert set(done)<=expected and all(x["protocol_id"]==PROTOCOL_ID and x["initial"]["revision"]==PROTOCOL["model_revisions"][x["model"]] for x in done.values())
    last=time.monotonic();since=0
    for model in MODELS:
        pending=[(t,r) for t in ts for r in range(REPS) if (t["task_id"],model,r) not in done]
        if not pending:continue
        agent=Agent(model)
        try:
            for t,rep in pending:
                c=cs[t["city"]];x=agent.call(c,t,seed_for(model,t["task_id"],rep))
                row={"protocol_id":PROTOCOL_ID,"task_id":t["task_id"],"model":model,"rep":rep,
                     "initial":x,"raw_run":execute(x["raw_plan"],c,t),"initial_run":execute(x["plan"],c,t)}
                append_jsonl(log,row);done[(t["task_id"],model,rep)]=row;since+=1
                if since>=CHECKPOINT_EVERY or time.monotonic()-last>=CHECKPOINT_SECONDS:
                    save_checkpoint(3,folder);since=0;last=time.monotonic()
                    print("BASELINES",len(done),"/",len(expected),flush=True)
        finally:agent.close()
        save_checkpoint(3,folder);since=0;last=time.monotonic()
    assert set(done)==expected
    stage_manifest(3,folder,{"n_tasks":len(ts),"models":MODELS,"reps":REPS,"n_runs":len(done),
            "model_revisions":PROTOCOL["model_revisions"],"raw_json_valid":sum(x["initial"]["raw_schema_valid"] for x in done.values()),
            "normalized_json_valid":sum(x["initial"]["normalized_schema_valid"] for x in done.values()),
            "normalization_applied":sum(bool(x["initial"]["normalizations"]) for x in done.values())})
    print("BASELINES COMPLETE:",len(done))

