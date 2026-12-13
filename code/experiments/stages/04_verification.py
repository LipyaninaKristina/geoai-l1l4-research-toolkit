"""Original stage definition; loaded by run_stage.py into the shared namespace."""
def stage_04():
    cs,ts=selected_tasks();tasks={t["task_id"]:t for t in ts}
    baselines=load_stage_rows(3,"runs.jsonl",("task_id","model","rep"))
    folder=checkpoint_folder(4);log=folder/"methods.jsonl"
    required={(tid,model,rep,m) for tid,model,rep in baselines for m in METHODS}
    done=read_jsonl(log,("task_id","model","rep","method"))
    assert set(done)<=required and all(x["protocol_id"]==PROTOCOL_ID for x in done.values())
    last=time.monotonic();since=0
    for model in MODELS:
        pending=[(key,m) for key in baselines if key[1]==model for m in METHODS if (*key,m) not in done]
        if not pending:continue
        agent=Agent(model) if any(m!="B1" for _,m in pending) else None
        try:
            for (tid,mname,rep),method in pending:
                row=baselines[(tid,mname,rep)];t=tasks[tid]
                x=evaluate_method(cs[t["city"]],t,row,method,agent)
                entry={"protocol_id":PROTOCOL_ID,"task_id":tid,"model":mname,"rep":rep,"method":method,**x}
                append_jsonl(log,entry);done[(tid,mname,rep,method)]=entry;since+=1
                if since>=CHECKPOINT_EVERY or time.monotonic()-last>=CHECKPOINT_SECONDS:
                    save_checkpoint(4,folder);since=0;last=time.monotonic()
                    print("METHODS",len(done),"/",len(required),flush=True)
        finally:
            if agent is not None:agent.close()
        save_checkpoint(4,folder);since=0;last=time.monotonic()
    assert set(done)==required
    stage_manifest(4,folder,{"n_methods":len(done),"n_baselines":len(baselines),
        "comparison":"identical initial trajectory; B3 self-review always, others repair flagged outcomes at most once",
        "note":"Retrospective verification after initial execution. Controlled faults and ablations evaluated separately in CPU stage 05."})
    print("VERIFICATION COMPLETE:",len(done))

