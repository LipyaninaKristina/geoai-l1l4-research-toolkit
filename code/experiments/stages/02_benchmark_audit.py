"""Original stage definition; loaded by run_stage.py into the shared namespace."""
def stage_02():
    p=require_source("02_benchmark.zip");m=read_zip_json(p,"manifest.json")
    assert m["stage"]=="02" and m["mode"]=="real" and m["parent_sha"]==EXPECTED_SOURCE_SHA["01_data.zip"]
    cities,ts=benchmark();refs=read_zip_json(p,"private_reference.json")
    assert len(ts)==144 and len(refs)==144 and len({t["task_id"] for t in ts})==144
    sigs={digest([t["city"],t["family"],t["intent"],t["closed_edges"]]) for t in ts}
    assert len(sigs)==144
    groups=Counter((t["split"],t["city"],t["family"]) for t in ts)
    assert len(groups)==24 and all(v==(2 if k[0]=="dev" else 10) for k,v in groups.items())
    folder=ROOT/STAGES[2];folder.mkdir(exist_ok=True)
    reports=[]
    for t in ts:
        c=cities[t["city"]]
        assert c["version"]==t["dataset_version"] and t["state_id"]==state_id(t["closed_edges"])
        assert all(e in {x["id"] for x in c["edges"]} for e in t["closed_edges"])
        oracle=refs[t["task_id"]];assert oracle["kind"] in ("ids","area","route")
        reports.append({"task_id":t["task_id"],"split":t["split"],"city":t["city"],"family":t["family"],"prompt":t["prompt"],"intent":canonical(t["intent"]),"scenario_state":t["state_id"],"closed_edges":canonical(t["closed_edges"]),"reference_kind":oracle["kind"],"reference_summary":canonical({"count":len(oracle["value"])} if oracle["kind"]=="ids" else oracle["value"] if oracle["kind"]=="area" else {"reachable":oracle["value"]["reachable"],"length_m":oracle["value"]["length_m"]}),"reviewer_1":"","reviewer_1_status":"","reviewer_1_notes":"","reviewer_2":"","reviewer_2_status":"","reviewer_2_notes":"","adjudication":""})
    write_csv(folder/"expert_review_template.csv",reports)
    write_csv(folder/"task_distribution.csv",({"split":k[0],"city":k[1],"family":k[2],"n":v} for k,v in sorted(groups.items())))
    jwrite(folder/"benchmark_manifest.json",m)
    stage_manifest(2,folder,{"source_archive":str(p),"source_sha256":sha(p),"tasks":144,"dev":24,"test":120,"manual_review_status":"NOT_PERFORMED; template supplied, do not claim independent human review"})
    print("Verified 144 unique tasks, 120 held out; independent reference remains private from agents.")

