"""Original stage definition; loaded by run_stage.py into the shared namespace."""
def stage_01():
    p=require_source("01_data.zip");m=read_zip_json(p,"manifest.json")
    assert m["stage"]=="01" and m["mode"]=="real"
    folder=ROOT/STAGES[1];folder.mkdir(exist_ok=True)
    summary=[];sources=[]
    with zipfile.ZipFile(p) as z:
        checks=json.loads(z.read("checksums.json"))
        for name in ("Helsinki","Ternopil"):
            c=json.loads(z.read(name+".json"));city_check(c)
            assert c["name"]==name and c["version"]==m["cities"][name]
            summary.append({"city":name,"version":c["version"],"crs":c["crs"],"aoi":canonical(c["aoi"]),"buildings":len(c["buildings"]),"stops":len(c["stops"]),"nodes":len(c["nodes"]),"edges":len(c["edges"])})
            for s in c["sources"]:
                assert checks[s["raw"]]==s["sha256"],s["raw"]
                sources.append({"city":name,"layer":s.get("layer","official source"),"url":s["url"],"raw_path":s["raw"],"sha256":s["sha256"],"osm_base":s.get("osm_base",""),"retrieved_utc":s.get("snapshot_file_mtime_utc",""),"license":s.get("license","source-specific; verify before redistribution"),"attribution":s.get("attribution","")})
    write_csv(folder/"cities.csv",summary);write_csv(folder/"sources.csv",sources)
    jwrite(folder/"source_manifest.json",m)
    stage_manifest(1,folder,{"source_archive":str(p),"source_sha256":sha(p),"cities":len(summary),"source_count":len(sources)})
    print("Validated existing dataset:",summary)

