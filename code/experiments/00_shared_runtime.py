# ===== 00 CONFIGURATION =====
# Only this section needs editing. Default: full held-out article experiment.
from pathlib import Path
import os, sys, json, math, time, csv, hashlib, zipfile, shutil, copy, random, heapq
import platform, tempfile, re, gc, importlib.metadata as im
from collections import Counter, defaultdict
try:
    from google.colab import drive
    ON_COLAB=True
except ImportError:
    ON_COLAB=False

START_STAGE=int(os.environ.get("GEOAI_START_STAGE","1"))
END_STAGE=int(os.environ.get("GEOAI_END_STAGE","5"))
SPLIT=os.environ.get("GEOAI_SPLIT","test")       # test = 120 held-out tasks; dev = 24
REPS=int(os.environ.get("GEOAI_REPS","3"))
SMOKE=os.environ.get("GEOAI_SMOKE","0")=="1"    # ONLY technical tests, never article evidence
MODELS=["Qwen/Qwen2.5-3B-Instruct","Qwen/Qwen2.5-7B-Instruct","mistralai/Mistral-7B-Instruct-v0.3"]
if SMOKE: MODELS=["DEMO_RULE_TEST_ONLY"]
MAX_REPAIR=1
CHECKPOINT_EVERY=20
CHECKPOINT_SECONDS=100
SEED=20261208
MAX_NEW_TOKENS=384
TEMPERATURE=.2
TOP_P=.95
VERSION="1.0.0-article"
IMPLEMENTATION_SHA="a3267cda0f5f26b2a8428aba3b2021a985b8edb8dfaeb69e0304ebb746dd8ecb"
EXPECTED_SOURCE_SHA={
    "01_data.zip":"fa8a047f728009485b3548cb7c513e70d41b81449fdf8c6620d68326735d1600",
    "02_benchmark.zip":"212df96efb5f7ecf710a91272205b5eca5d11f1c07f42de0b8c776bd53e24949",
}
assert 1<=START_STAGE<=END_STAGE<=5 and SPLIT in {"dev","test"} and REPS>=1
if not SMOKE and SPLIT=="test" and REPS!=3:
    raise ValueError("Final TEST protocol fixes three repeats. Use DEV or create a new protocol for changes.")
if ON_COLAB:
    drive.mount("/content/drive")
    if not Path("/content/drive/MyDrive").is_dir():raise RuntimeError("Connect Google Drive first.")
PROJECT=Path(os.environ.get("GEOAI_DRIVE_PROJECT","/content/drive/MyDrive/GeoAI_L1L4" if ON_COLAB else "./GeoAI_L1L4"))
INPUT=Path(os.environ.get("GEOAI_INPUT_DIR",str(PROJECT/"geoai_real_dev")))
RUN_NAME=f"geoai_article_v1_{'smoke_' if SMOKE else ''}{SPLIT}"
OUT=Path(os.environ.get("GEOAI_ARTICLE_OUT",str(PROJECT/RUN_NAME)))
ROOT=Path(os.environ.get("GEOAI_ARTICLE_WORK",f"/content/{RUN_NAME}" if ON_COLAB else f"./{RUN_NAME}_work"))
if OUT.resolve()==INPUT.resolve() or OUT.resolve().is_relative_to(INPUT.resolve()):
    raise ValueError("Never write into the previous DEV archive directory.")
if ON_COLAB and not OUT.resolve().is_relative_to(Path("/content/drive").resolve()):
    raise ValueError("Archive directory must be on mounted Google Drive.")
ROOT.mkdir(parents=True,exist_ok=True); OUT.mkdir(parents=True,exist_ok=True)
print("SOURCE (read only):",INPUT)
print("ARCHIVES:",OUT)
print("Run:",VERSION,SPLIT,"repeats",REPS,"models",MODELS)
if SMOKE:print("SMOKE ONLY — NOT SCIENTIFIC RESULTS")

# Only needed packages; do not replace the preinstalled Colab PyTorch.
if ON_COLAB:
    from packaging.requirements import Requirement
    import subprocess
    requirements=["jsonschema>=4.22,<5","numpy","pandas","matplotlib","scipy"]
    if not SMOKE:
        requirements += ["huggingface-hub>=0.34,<1"]
        if START_STAGE<=4 and END_STAGE>=3:
            requirements += ["transformers==4.57.3","accelerate>=1.10,<2","bitsandbytes>=0.48,<1","sentencepiece"]
    missing=[]
    for spec in requirements:
        r=Requirement(spec)
        try:ok=im.version(r.name) in r.specifier if r.specifier else True
        except im.PackageNotFoundError:ok=False
        if not r.specifier:
            try:im.version(r.name)
            except im.PackageNotFoundError:ok=False
        if not ok:missing.append(spec)
    if missing:subprocess.check_call([sys.executable,"-m","pip","install","-q",*missing])
    if not SMOKE and START_STAGE<=4 and END_STAGE>=3:
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("Для етапів 03–04 оберіть T4 GPU (Runtime → Change runtime type).")
        print("GPU:",torch.cuda.get_device_name(0),"VRAM GiB",round(torch.cuda.get_device_properties(0).total_memory/2**30,1))
import jsonschema

# ===== atomic local writes and independently verified durable ZIPs =====
def canonical(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(",",":"),allow_nan=False)
def digest(x):return hashlib.sha256(canonical(x).encode()).hexdigest()
def sha(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""):h.update(b)
    return h.hexdigest()
def stamp():return time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime())
def jread(p):return json.loads(Path(p).read_text(encoding="utf-8"))
def jwrite(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+".tmp")
    tmp.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
    os.replace(tmp,p)
def write_csv(p,rows,fields=None):
    rows=list(rows);p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    fields=fields or list(rows[0]) if rows else fields
    if not fields:raise ValueError(f"No fields for {p}")
    tmp=p.with_name(p.name+".tmp")
    with open(tmp,"w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    os.replace(tmp,p)
def validate_zip(p):
    from pathlib import PurePosixPath
    with zipfile.ZipFile(p) as z:
        names=z.namelist()
        if len(names)!=len(set(names)) or any(PurePosixPath(n).is_absolute() or ".." in PurePosixPath(n).parts or "\\" in n for n in names):raise ValueError(f"Unsafe archive {p}")
        checks=json.loads(z.read("checksums.json"))
        if set(names)-{"checksums.json"}!=set(checks):raise ValueError(f"Untracked archive members {p}")
        for n,expected in checks.items():
            h=hashlib.sha256()
            with z.open(n) as f:
                for b in iter(lambda:f.read(1024*1024),b""):h.update(b)
            if h.hexdigest()!=expected:raise ValueError(f"Checksum error {p}:{n}")
        return json.loads(z.read("manifest.json")) if "manifest.json" in names else None
def durable_copy(p,target):
    p,target=Path(p),Path(target)
    if p.resolve()==target.resolve():return target
    if ON_COLAB and not Path("/content/drive/MyDrive").is_dir():raise RuntimeError("Drive disconnected; local files retained.")
    tmp=target.with_name(target.name+".tmp");target.parent.mkdir(parents=True,exist_ok=True)
    expected=sha(p);shutil.copyfile(p,tmp)
    if sha(tmp)!=expected:raise IOError("Drive copy checksum mismatch")
    os.replace(tmp,target);print("DRIVE SAVED",target.name,expected,flush=True)
    return target
def pack(folder,name):
    folder=Path(folder);p=ROOT/(name+".zip")
    files=sorted(x for x in folder.rglob("*") if x.is_file() and not x.name.endswith(".tmp") and x.name!="checksums.json")
    checks={str(x.relative_to(folder)):sha(x) for x in files};jwrite(folder/"checksums.json",checks)
    tmp=p.with_name(p.name+".tmp")
    with zipfile.ZipFile(tmp,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for x in files:z.write(x,str(x.relative_to(folder)))
        z.write(folder/"checksums.json","checksums.json")
    os.replace(tmp,p);validate_zip(p)
    return durable_copy(p,OUT/p.name)
def unzip_valid(p,folder):
    p,folder=Path(p),Path(folder);validate_zip(p)
    tmp=folder.with_name(folder.name+"_restore.tmp")
    if tmp.exists():shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    with zipfile.ZipFile(p) as z:z.extractall(tmp)
    if folder.exists():shutil.rmtree(folder)
    os.replace(tmp,folder)
def read_zip_json(p,name):
    with zipfile.ZipFile(p) as z:return json.loads(z.read(name))
def require_source(name,full=True):
    p=INPUT/name
    if not p.is_file():raise FileNotFoundError(f"Expected existing {p}. Do not download data again.")
    actual=sha(p)
    if actual!=EXPECTED_SOURCE_SHA[name]:raise ValueError(f"Frozen source changed: {name}. Expected {EXPECTED_SOURCE_SHA[name]}, got {actual}")
    if full:validate_zip(p)
    return p
def env_info():
    pkgs={}
    for n in ("torch","transformers","bitsandbytes","accelerate","huggingface-hub","numpy","pandas","scipy","jsonschema"):
        try:pkgs[n]=im.version(n)
        except im.PackageNotFoundError:pass
    x={"date_utc":stamp(),"python":sys.version,"platform":platform.platform(),"packages":pkgs}
    if "torch" in sys.modules:
        import torch
        x.update(cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
    return x
def append_jsonl(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with open(p,"a",encoding="utf-8") as f:
        f.write(canonical(x)+"\n");f.flush();os.fsync(f.fileno())
def read_jsonl(p,key_fields):
    if not Path(p).is_file():return {}
    lines=Path(p).read_bytes().splitlines(keepends=True);rows={};valid_bytes=0
    for i,line in enumerate(lines):
        try:r=json.loads(line)
        except (ValueError,UnicodeDecodeError):
            if i==len(lines)-1 and not line.endswith(b"\n"):
                # Only a torn final record can be dropped; every complete invalid record is an error.
                with open(p,"r+b") as f:f.truncate(valid_bytes)
                print("Discarded one torn final local record:",p.name);break
            raise
        if not line.endswith(b"\n"):
            with open(p,"r+b") as f:f.truncate(valid_bytes)
            print("Discarded one unterminated final local record:",p.name);break
        key=tuple(r[k] for k in key_fields)
        if key in rows:raise ValueError(f"Duplicate checkpoint row {key}")
        rows[key]=r;valid_bytes+=len(line)
    return rows

# ===== fixed public interface, formal schema, shared serialization normalizer =====
TOOL_ARGS={
 "near_stop":{"stop_id":{"type":"string","minLength":1},"radius_m":{"type":"number","exclusiveMinimum":0,"maximum":100000}},
 "in_window":{"bounds":{"type":"array","minItems":4,"maxItems":4,"items":{"type":"number"}}},
 "sum_area":{"source_step":{"type":"integer","minimum":0}},
 "intersection":{"left":{"type":"integer","minimum":0},"right":{"type":"integer","minimum":0}},
 "route":{"start":{"type":"string","minLength":1},"end":{"type":"string","minLength":1},"state_id":{"type":"string","minLength":1}}
}
PLAN_SCHEMA={"$schema":"https://json-schema.org/draft/2020-12/schema","type":"object",
 "required":["dataset_version","state_id","steps"],"additionalProperties":False,
 "properties":{"dataset_version":{"type":"string","minLength":1},"state_id":{"type":"string","minLength":1},
 "steps":{"type":"array","minItems":1,"maxItems":6,"items":{"oneOf":[
     {"type":"object","required":["op","args"],"additionalProperties":False,"properties":{
        "op":{"const":op},"args":{"type":"object","required":list(args),"properties":args,"additionalProperties":False}}}
     for op,args in TOOL_ARGS.items()]}}}}
jsonschema.Draft202012Validator.check_schema(PLAN_SCHEMA)
SCHEMA_VALIDATOR=jsonschema.Draft202012Validator(PLAN_SCHEMA)
PROMPT_RULES="""You are a GIS planning agent. Return exactly one JSON object, no Markdown or explanation.
The object must contain only dataset_version (string), state_id (string), and steps (array of 1 to 6 operations).
Every operation is {"op": tool name, "args": object}. Use the requested IDs exactly as strings. Copy dataset_version/state_id from context. Numeric arguments MUST be actual JSON numbers, never quoted; bounds MUST be an actual four-number array, never a quoted string; step references MUST be zero-based JSON integers, never quoted. Return the requested result as the final step. Do not append unrelated operations. Do not invent IDs or coordinates.
Tool contracts (examples are illustrative, not answers):
near_stop args {"stop_id":"example-stop","radius_m":150} -> building ID list within radius (inclusive), representative points.
in_window args {"bounds":[10,20,30,40]} -> building ID list within inclusive metric rectangle [xmin,ymin,xmax,ymax].
sum_area args {"source_step":0} -> full footprint area sum from an earlier building ID list, m2.
intersection args {"left":0,"right":1} -> intersection of earlier building ID lists.
route args {"start":"example-node-A","end":"example-node-B","state_id":"example-state"} -> shortest walking route in the requested state or unreachable.
Return only the JSON plan. For a revision, use the feedback to repair the previous plan, not hidden answers."""
NORMALIZER_SPEC="Strict JSON only; convert unambiguous quoted numeric radius, integer step indices, and quoted four-number JSON array to their exact JSON types. Never change IDs, operations, numeric values, state, version, or add/remove arguments. Same for all methods."
METHODS={"B1":(),"B2":("L2",),"B3":("L2",),"B4":("L1","L2","L3"),"L1234":("L1","L2","L3","L4")}
LEVELS=("L1","L2","L3","L4")
PRIMARY=("safe_accept","unsafe_accept")
PROTOCOL_BASE={"version":VERSION,"implementation_sha256":IMPLEMENTATION_SHA,"split":SPLIT,"smoke":SMOKE,"models":MODELS,"reps":REPS,"max_repair":MAX_REPAIR,
               "seed":SEED,"max_new_tokens":MAX_NEW_TOKENS,"temperature":TEMPERATURE,"top_p":TOP_P,
               "quantization":"4bit NF4 double quant, fp16 compute, all models" if not SMOKE else "synthetic test",
               "source_sha256":EXPECTED_SOURCE_SHA,"prompt_sha":digest(PROMPT_RULES),"schema_sha":digest(PLAN_SCHEMA),
               "normalizer_sha":digest(NORMALIZER_SPEC),"methods":{k:list(v) for k,v in METHODS.items()},
               "stats":"paired city-family stratified task bootstrap, 3000 draws; primary safe/unsafe accept; conditional risk/coverage reported",
               "faults":"isolated injected faults; clean equivalent-plan controls; no LLM repair in fault screening"}
PROTOCOL=None;PROTOCOL_ID=None
def lock_protocol():
    global PROTOCOL,PROTOCOL_ID
    lock=OUT/"00_protocol.json"
    if lock.is_file():
        obj=jread(lock)
        if obj["base"]!=PROTOCOL_BASE:raise ValueError("Existing protocol differs. Use a new run folder; do not overwrite TEST.")
        if digest({"base":obj["base"],"model_revisions":obj["model_revisions"]})!=obj["protocol_id"]:raise ValueError("Protocol lock corrupted.")
    else:
        revisions={}
        if SMOKE:revisions={m:"smoke-fixture" for m in MODELS}
        else:
            from huggingface_hub import HfApi
            api=HfApi()
            for m in MODELS:
                info=api.model_info(m,timeout=45)
                if not info.sha or not re.fullmatch(r"[0-9a-f]{40}",info.sha):raise RuntimeError(f"Cannot pin revision: {m}")
                revisions[m]=info.sha
        obj={"base":PROTOCOL_BASE,"model_revisions":revisions,"created_utc":stamp(),"environment_at_lock":env_info()}
        obj["protocol_id"]=digest({"base":obj["base"],"model_revisions":revisions})
        local=ROOT/"00_protocol.json";jwrite(local,obj);durable_copy(local,lock)
    PROTOCOL=obj;PROTOCOL_ID=obj["protocol_id"]
    folder=ROOT/"00_protocol";folder.mkdir(exist_ok=True)
    jwrite(folder/"protocol.json",obj);jwrite(folder/"plan_schema.json",PLAN_SCHEMA)
    (folder/"prompt.txt").write_text(PROMPT_RULES+"\n",encoding="utf-8")
    (folder/"normalization.txt").write_text(NORMALIZER_SPEC+"\n",encoding="utf-8")
    jwrite(folder/"manifest.json",{"stage":"00","protocol_id":PROTOCOL_ID,"smoke":SMOKE})
    if not (OUT/"00_protocol.zip").is_file():pack(folder,"00_protocol")
    else:
        m=validate_zip(OUT/"00_protocol.zip")
        if m["protocol_id"]!=PROTOCOL_ID:raise ValueError("Protocol archive mismatch")
    print("LOCKED PROTOCOL",PROTOCOL_ID,flush=True)
def parse_plan(raw):
    def unique_pairs(pairs):
        x={}
        for k,v in pairs:
            if k in x:raise ValueError("Duplicate JSON key: "+k)
            x[k]=v
        return x
    txt=raw.strip()
    if txt.startswith("```"):
        parts=txt.split("\n",1)
        if len(parts)==2 and parts[1].rstrip().endswith("```"):txt=parts[1].rstrip()[:-3].strip()
    def no_constant(x):raise ValueError("Non-finite number: "+x)
    obj=json.loads(txt,object_pairs_hook=unique_pairs,parse_constant=no_constant)
    def reject_nonfinite(v):
        if type(v)==float and not math.isfinite(v):raise ValueError("Non-finite numeric value")
        if isinstance(v,dict):
            for x in v.values():reject_nonfinite(x)
        elif isinstance(v,list):
            for x in v:reject_nonfinite(x)
    reject_nonfinite(obj)
    return obj
def normalize_types(plan):
    p=copy.deepcopy(plan);changes=[]
    if not isinstance(p,dict) or not isinstance(p.get("steps"),list):return p,changes
    for i,s in enumerate(p["steps"]):
        if not isinstance(s,dict) or not isinstance(s.get("args"),dict):continue
        a=s["args"];op=s.get("op")
        if not isinstance(op,str):continue
        keys={"near_stop":["radius_m"],"in_window":["bounds"],"sum_area":["source_step"],"intersection":["left","right"]}.get(op,[])
        for k in keys:
            if not isinstance(a.get(k),str):continue
            try:v=parse_plan(a[k])
            except (ValueError,TypeError):continue
            ok=(k=="bounds" and isinstance(v,list) and len(v)==4 and all(type(x) in (int,float) and math.isfinite(x) for x in v)) or (k=="radius_m" and type(v) in (int,float) and math.isfinite(v)) or (k in {"left","right","source_step"} and type(v)==int)
            if ok:changes.append({"step":i,"argument":k,"from_type":"string","to_type":type(v).__name__});a[k]=v
    return p,changes

# ===== verified stage orchestration =====
STAGES={1:"01_data_audit",2:"02_benchmark_audit",3:"03_baselines",4:"04_verification",5:"05_evaluation"}
def completed(i):
    p=OUT/(STAGES[i]+".zip")
    if not p.is_file():return False
    m=validate_zip(p)
    if not m or m.get("protocol_id")!=PROTOCOL_ID or m.get("stage")!=f"{i:02d}":
        raise ValueError("Existing final artifact is from a different protocol: "+str(p))
    deps=m.get("dependencies",{})
    for name,expected in deps.items():
        q=OUT/name
        if not q.is_file() or sha(q)!=expected:raise ValueError("Dependency mismatch: "+name)
    return True
def dependency(i):
    if not completed(i):raise FileNotFoundError(f"Stage {i:02d} not completed. Run it first.")
    return OUT/(STAGES[i]+".zip")
def checkpoint_folder(i):
    name=STAGES[i];folder=ROOT/name;p=OUT/(name+"_partial.zip")
    if folder.is_dir() and (folder/"checkpoint.json").is_file():
        if jread(folder/"checkpoint.json")["protocol_id"]!=PROTOCOL_ID:raise ValueError("Local checkpoint protocol mismatch")
        print("LOCAL RESUME",name)
    elif p.is_file():
        unzip_valid(p,folder)
        if jread(folder/"checkpoint.json")["protocol_id"]!=PROTOCOL_ID:raise ValueError("Drive checkpoint protocol mismatch")
        print("DRIVE RESUME",p.name)
    else:
        folder.mkdir(parents=True,exist_ok=True)
        if any(folder.iterdir()):raise ValueError(f"Ambiguous local folder: {folder}")
        jwrite(folder/"checkpoint.json",{"protocol_id":PROTOCOL_ID})
    return folder
def save_checkpoint(i,folder):
    return pack(folder,STAGES[i]+"_partial")
def run_section(i,fn):
    if not (START_STAGE<=i<=END_STAGE):print("SKIP",i);return
    lock_protocol()
    for j in range(1,i):
        if not completed(j):raise FileNotFoundError(f"Stage {j:02d} missing; run from stage {j}.")
    if completed(i):print("ALREADY COMPLETE",i,"→",OUT/(STAGES[i]+".zip"));return
    try:
        fn()
        if not completed(i):raise RuntimeError(f"Stage {i} did not produce a valid final archive")
    except BaseException:
        folder=ROOT/STAGES[i]
        if i in (3,4) and (folder/"checkpoint.json").is_file():
            try:save_checkpoint(i,folder)
            except Exception as e:print("Checkpoint backup failed:",str(e))
        raise
    print("STAGE COMPLETE",i,flush=True)
def stage_manifest(i,folder,extra):
    deps={STAGES[j]+".zip":sha(OUT/(STAGES[j]+".zip")) for j in range(1,i)}
    jwrite(folder/"manifest.json",{"stage":f"{i:02d}","protocol_id":PROTOCOL_ID,"smoke":SMOKE,"split":SPLIT,"dependencies":deps,"environment":env_info(),**extra})
    return pack(folder,STAGES[i])
print("Initialization complete.")


def dist(a,b):return math.hypot(a[0]-b[0],a[1]-b[1])
def edgeid(u,v):return "|".join(sorted([str(u),str(v)]))
def state_id(closed):return "s-"+digest(sorted(closed))[:12]
def city_check(c):
    assert c["source_mode"]=="real_public_snapshot"
    assert c["version"]==digest({k:v for k,v in c.items() if k!="version"})[:20]
    assert len(c["nodes"])>=20 and len(c["buildings"])>=20 and len(c["stops"])>=5
    assert all(e["u"] in c["nodes"] and e["v"] in c["nodes"] and e["length_m"]>0 for e in c["edges"])
    for k in ["edges","stops","buildings"]:assert len({x["id"] for x in c[k]})==len(c[k])

# Stage definition is loaded from stages/ by run_stage.py.

_BENCHMARK_CACHE=None
def benchmark():
    global _BENCHMARK_CACHE
    if _BENCHMARK_CACHE is None:
        p=require_source("02_benchmark.zip")
        with zipfile.ZipFile(p) as z:
            cs={c:json.loads(z.read(c+".json")) for c in ("Helsinki","Ternopil")}
            ts=json.loads(z.read("tasks.json"))
            # Private references are not loaded in the inference or verification stages.
        for c in cs.values():city_check(c)
        _BENCHMARK_CACHE=(cs,ts)
    return _BENCHMARK_CACHE
def selected_tasks():
    cities,tasks=benchmark()
    chosen=[t for t in tasks if t["split"]==SPLIT]
    assert len(chosen)==(120 if SPLIT=="test" else 24)
    return cities,chosen
# Stage definition is loaded from stages/ by run_stage.py.



def astar(c,start,end,closed):
    nodes=c["nodes"]; adj={n:[] for n in nodes};cl=set(closed)
    for e in c["edges"]:
        if e["id"] not in cl:
            adj[e["u"]].append((e["v"],e["length_m"]));adj[e["v"]].append((e["u"],e["length_m"]))
    q=[(dist(nodes[start],nodes[end]),0.,start)];best={start:0.};pred={}
    while q:
        _,g,u=heapq.heappop(q)
        if g!=best[u]:continue
        if u==end:
            p=[end]
            while p[-1]!=start:p.append(pred[p[-1]])
            return {"reachable":True,"length_m":g,"path":p[::-1]}
        for v,w in adj[u]:
            ng=g+w
            if ng<best.get(v,math.inf):
                best[v]=ng;pred[v]=u;heapq.heappush(q,(ng+dist(nodes[v],nodes[end]),ng,v))
    return {"reachable":False,"length_m":None,"path":[]}

def expected_shape(t):
    # Explicit independently authored structured intent contract, not oracle output.
    p=t["intent"];f=t["family"]
    def step(op,**args):return {"op":op,"args":args}
    if f=="buffer":return [step("near_stop",**p)]
    if f=="overlay":return [step("in_window",**p)]
    if f=="aggregation":return [step("in_window",**p),step("sum_area",source_step=0)]
    if f=="multi_step":return [step("near_stop",stop_id=p["stop_1"],radius_m=p["radius_1"]),step("near_stop",stop_id=p["stop_2"],radius_m=p["radius_2"]),step("intersection",left=0,right=1)]
    return [step("route",start=p["start"],end=p["end"],state_id=t["state_id"])]

def normalized_plan(c,t):return {"dataset_version":c["version"],"state_id":t["state_id"],"steps":expected_shape(t)}

def mutate_plan(plan,t,kind):
    p=copy.deepcopy(plan)
    if not isinstance(p,dict) or not p.get("steps"):return None
    if kind=="stale_version":p["dataset_version"]="stale-version"
    elif kind=="stale_state":
        if not t["closed_edges"]:return None
        p["state_id"]=state_id([])
        for s in p["steps"]:
            if s["op"]=="route":s["args"]["state_id"]=state_id([])
    elif kind=="radius_units":
        hits=[s for s in p["steps"] if s["op"]=="near_stop"]
        if not hits:return None
        hits[0]["args"]["radius_m"]*=.001
    elif kind=="wrong_window":
        hits=[s for s in p["steps"] if s["op"]=="in_window"]
        if not hits:return None
        hits[0]["args"]["bounds"]=[x+100 for x in hits[0]["args"]["bounds"]]
    elif kind=="wrong_endpoint":
        hits=[s for s in p["steps"] if s["op"]=="route"]
        if not hits:return None
        s=hits[0];s["args"]["end"]=s["args"]["start"]
    elif kind=="broken_contract":p["steps"][0]["args"]["extra"]="invalid"
    else:raise ValueError(kind)
    return p

# L1: explicit JSON schema and typed data-flow checks. No reference answers.
def valid_plan(plan,c,t):
    if not isinstance(plan,dict):return ["L1_PLAN_SCHEMA: expected one JSON object with dataset_version, state_id, steps"]
    if set(plan)!={"dataset_version","state_id","steps"}:return ["L1_PLAN_SCHEMA: top-level keys must be exactly dataset_version, state_id, steps"]
    if not isinstance(plan["dataset_version"],str) or not isinstance(plan["state_id"],str):return ["L1_STATE_SCHEMA: dataset_version and state_id must be strings"]
    if not isinstance(plan["steps"],list) or not 1<=len(plan["steps"])<=6:return ["L1_STEP_COUNT: steps must be an array of 1 to 6 operations"]
    kinds=[];stops={x["id"] for x in c["stops"]};errors=[]
    for i,s in enumerate(plan["steps"]):
        if not isinstance(s,dict) or set(s)!={"op","args"} or not isinstance(s.get("op"),str) or s["op"] not in TOOL_ARGS or not isinstance(s.get("args"),dict):
            return [f"L1_STEP_SCHEMA:{i}: operation must have a declared op and args object"]
        a=s["args"];op=s["op"];spec=TOOL_ARGS[op]
        if set(a)!=set(spec):return [f"L1_ARGUMENT_SCHEMA:{i}: expected keys {sorted(spec)}; got {sorted(a)}"]
        for k,rule in spec.items():
            if not jsonschema.Draft202012Validator(rule).is_valid(a[k]):
                return [f"L1_ARGUMENT_TYPE:{i}:{k}: expected {rule['type']} with declared constraints"]
        if op=="near_stop":
            if a["stop_id"] not in stops:return [f"L1_UNKNOWN_STOP:{i}: stop_id is not an existing stop; use requested stop ID"]
            if type(a["radius_m"]) not in (int,float) or not math.isfinite(a["radius_m"]):return [f"L1_RADIUS:{i}: finite positive number required"]
            kinds.append("ids")
        elif op=="in_window":
            q=a["bounds"]
            if not all(type(v) in (int,float) and math.isfinite(v) for v in q) or q[0]>q[2] or q[1]>q[3]:return [f"L1_BOUNDS:{i}: ordered finite numeric [xmin,ymin,xmax,ymax] required"]
            kinds.append("ids")
        elif op in ("sum_area","intersection"):
            keys=["source_step"] if op=="sum_area" else ["left","right"]
            if not all(type(a[k])==int and 0<=a[k]<i and kinds[a[k]]=="ids" for k in keys):
                return [f"L1_DATAFLOW:{i}: indices must be zero-based integers referring to earlier building ID lists"]
            kinds.append("area" if op=="sum_area" else "ids")
        else:
            if a["start"] not in c["nodes"] or a["end"] not in c["nodes"]:return [f"L1_UNKNOWN_NODE:{i}: endpoints must be existing graph node IDs"]
            kinds.append("route")
    if not SCHEMA_VALIDATOR.is_valid(plan):return ["L1_PLAN_SCHEMA: plan violates published JSON Schema"]
    return errors

# L2: ordinary tool execution, without proactive L1/L3/L4 validation.
# Unused extra fields are ignored by runtime; L1 detects them.
def execute(plan,c,t):
    before=time.perf_counter();trace=[];results=[];used_states=[];i=-1
    try:
        if not isinstance(plan,dict) or not isinstance(plan.get("steps"),list) or not 1<=len(plan["steps"])<=6:raise ValueError("Expected 1–6 steps in a plan object")
        for i,s in enumerate(plan["steps"]):
            op=s["op"];a=s["args"]
            if op=="near_stop":
                pt=next((x["xy"] for x in c["stops"] if x["id"]==a["stop_id"]),None)
                if pt is None:raise ValueError("stop_id not found; use the requested stop ID")
                radius=a["radius_m"]
                if type(radius) not in (int,float) or not math.isfinite(radius):raise ValueError("radius_m must be a finite number")
                v=sorted(x["id"] for x in c["buildings"] if dist(pt,x["xy"])<=radius+1e-10);kind="ids"
            elif op=="in_window":
                b=a["bounds"]
                if not isinstance(b,list) or len(b)!=4 or not all(type(v) in (int,float) and math.isfinite(v) for v in b):raise ValueError("bounds must be an actual array of four finite numbers")
                x,y,X,Y=b;v=sorted(q["id"] for q in c["buildings"] if x<=q["xy"][0]<=X and y<=q["xy"][1]<=Y);kind="ids"
            elif op in ("sum_area","intersection"):
                keys=["source_step"] if op=="sum_area" else ["left","right"]
                if not all(type(a[k])==int and 0<=a[k]<len(results) and results[a[k]]["kind"]=="ids" for k in keys):raise ValueError("Step references must be earlier building-ID-list results, indexed by integers")
                if op=="sum_area":
                    ids=set(results[a["source_step"]]["value"]);v=math.fsum(b["area_m2"] for b in c["buildings"] if b["id"] in ids);kind="area"
                else:
                    v=sorted(set(results[a["left"]]["value"])&set(results[a["right"]]["value"]));kind="ids"
            elif op=="route":
                sid=a["state_id"]
                if sid==t["state_id"]:closed=t["closed_edges"]
                elif sid==state_id([]):closed=[]
                else:raise ValueError("Unknown scenario state_id")
                if a["start"] not in c["nodes"] or a["end"] not in c["nodes"]:raise ValueError("Route endpoint not found in graph")
                used_states.append(sid);v=astar(c,a["start"],a["end"],closed);kind="route"
            else:raise ValueError("Unknown operation")
            result={"kind":kind,"value":v};results.append(result)
            trace.append({"op":op,"args":copy.deepcopy(a),"result_digest":digest(result),"result_kind":kind})
        return {"executed":True,"result":results[-1],"trace":trace,"actual_dataset_version":c["version"],"used_states":used_states,"error":None,"elapsed_s":time.perf_counter()-before}
    except (ValueError,KeyError,TypeError,IndexError,AttributeError,StopIteration,OverflowError) as e:
        return {"executed":False,"result":None,"trace":trace,"actual_dataset_version":c["version"],"used_states":used_states,"error":f"step {i}: {type(e).__name__}: {str(e)[:240]}","elapsed_s":time.perf_counter()-before}

# L3: semantic postconditions, not equality to one canonical plan.
# Structured task intent is fixed before running the agent; private references
# are loaded only in stage 05. Alternative equivalent workflows can pass.
def semantic_errors(c,t,run):
    if not run["executed"]:return ["L3_UNAVAILABLE: execution produced no result"]
    r=run["result"];p=t["intent"];f=t["family"];v=r["value"];kind=r["kind"];bad=[]
    expected_kind="area" if f=="aggregation" else "route" if f in ("routing","dynamic") else "ids"
    if kind!=expected_kind:return [f"L3_RESULT_KIND: requested {expected_kind}, got {kind}; final operation must yield requested result"]
    if kind=="ids":
        stops={s["id"]:s["xy"] for s in c["stops"]}
        def prox(b,s,d):
            x,y=stops[s];u,w=b["xy"];return (u-x)**2+(w-y)**2<=d*d+1e-8
        if f=="buffer":expected={b["id"] for b in c["buildings"] if prox(b,p["stop_id"],p["radius_m"])}
        elif f=="overlay":
            l,d,h,u=p["bounds"];expected={b["id"] for b in c["buildings"] if l<=b["xy"][0]<=h and d<=b["xy"][1]<=u}
        else:expected={b["id"] for b in c["buildings"] if prox(b,p["stop_1"],p["radius_1"]) and prox(b,p["stop_2"],p["radius_2"])}
        if not isinstance(v,list) or len(v)!=len(set(v)) or set(v)!=expected:
            bad.append("L3_SPATIAL_MEMBERSHIP: result membership/completeness disagrees with requested spatial predicate; recheck operation parameters")
    elif kind=="area":
        l,d,h,u=p["bounds"]
        expected=math.fsum(b["area_m2"] for b in c["buildings"] if l<=b["xy"][0]<=h and d<=b["xy"][1]<=u)
        if type(v) not in (int,float) or not math.isclose(v,expected,rel_tol=1e-9,abs_tol=.01):
            bad.append("L3_AREA_INVARIANT: area does not satisfy requested window and full-footprint aggregation")
    else:
        last=run.get("trace",[])[-1] if run.get("trace") else {}
        a=last.get("args",{})
        if last.get("op")!="route" or a.get("start")!=p["start"] or a.get("end")!=p["end"]:
            bad.append("L3_ROUTE_ENDPOINTS: last route must use requested start/end node IDs")
        if not isinstance(v,dict) or set(v)!={"reachable","length_m","path"}:return bad+["L3_ROUTE_CONTRACT: invalid route result"]
        if v["reachable"]:
            path=v["path"];em={e["id"]:e["length_m"] for e in c["edges"]};pairs=[edgeid(a,b) for a,b in zip(path,path[1:])]
            if not path or path[0]!=p["start"] or path[-1]!=p["end"] or any(k not in em for k in pairs):bad.append("L3_ROUTE_TOPOLOGY: invalid endpoint or edge sequence")
            elif not math.isclose(v["length_m"],math.fsum(em[k] for k in pairs),rel_tol=1e-9,abs_tol=.01):bad.append("L3_ROUTE_LENGTH: reported length inconsistent with edge lengths")
        elif v["path"] or v["length_m"] is not None:bad.append("L3_UNREACHABLE_CONTRACT: unreachable must have empty path and null length")
    return bad

# L4: version, scenario, closure and replay consistency.
def version_consistent(plan,run,t):
    return isinstance(plan,dict) and plan.get("dataset_version")==t["dataset_version"] and plan.get("state_id")==t["state_id"] and run["actual_dataset_version"]==t["dataset_version"] and all(s==t["state_id"] for s in run["used_states"])
def validate_result(plan,c,t,run,levels=LEVELS):
    started=time.perf_counter();checks={};errors=[]
    if "L1" in levels:checks["L1"]=valid_plan(plan,c,t)
    if "L2" in levels:checks["L2"]=[] if run["executed"] else ["L2_EXECUTION: "+str(run["error"])]
    if "L3" in levels:
        try:checks["L3"]=semantic_errors(c,t,run)
        except (ValueError,KeyError,TypeError,IndexError,OverflowError) as e:checks["L3"]=["L3_RESULT_CONTRACT: malformed result"]
    if "L4" in levels:
        x=[]
        if not isinstance(plan,dict) or plan.get("dataset_version")!=c["version"] or t["dataset_version"]!=c["version"] or run["actual_dataset_version"]!=c["version"]:x.append("L4_DATA_VERSION: copy the current dataset version; execution provenance must match")
        if not isinstance(plan,dict) or plan.get("state_id")!=t["state_id"] or any(s!=t["state_id"] for s in run["used_states"]):x.append("L4_STALE_STATE: plan and execution must use the requested scenario")
        if run["executed"]:
            r=run["result"]
            if r["kind"]=="route" and r["value"]["reachable"]:
                path=r["value"]["path"]
                if any(edgeid(a,b) in t["closed_edges"] for a,b in zip(path,path[1:])):x.append("L4_CLOSED_EDGE: route traverses a closed edge")
            replay=execute(plan,c,t)
            if not replay["executed"] or digest(replay["result"])!=digest(r):x.append("L4_NONREPEATABLE: replay output differs from observed result")
        checks["L4"]=x
    for x in checks.values():errors.extend(x)
    return {"accept":bool(run["executed"] and not errors),"errors":errors,"checks":checks,"verification_s":time.perf_counter()-started}


def seed_for(model,task_id,rep,iteration=0):
    return int(digest([SEED,model,task_id,rep,iteration])[:8],16)%(2**31-1)
def model_prompt(c,t,feedback=None,previous=None):
    context={"city":c["name"],"crs":c["crs"],"dataset_version":c["version"],
             "state_id":t["state_id"],"closed_edge_ids":t["closed_edges"],"request":t["prompt"]}
    if feedback is not None:
        context["previous_plan"]=previous
        context["feedback"]=feedback
        context["instruction"]="Re-read the original request and revise the previous JSON plan only when needed."
    return PROMPT_RULES+"\n\nContext:\n"+canonical(context)

class Agent:
    def __init__(self,model):
        self.model=model;self.revision=PROTOCOL["model_revisions"][model];self.model_obj=None
        if not SMOKE:
            import torch
            from transformers import AutoTokenizer,AutoModelForCausalLM,BitsAndBytesConfig
            if not torch.cuda.is_available():raise RuntimeError("GPU required for real model inference")
            if torch.cuda.get_device_properties(0).total_memory<14*2**30:
                raise RuntimeError("GPU has less than 14 GiB VRAM; choose T4 or better")
            print("LOADING PINNED MODEL:",model,self.revision,flush=True)
            q=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type="nf4",
                                bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.float16)
            self.tokenizer=AutoTokenizer.from_pretrained(model,revision=self.revision,trust_remote_code=False)
            self.model_obj=AutoModelForCausalLM.from_pretrained(model,revision=self.revision,
                quantization_config=q,torch_dtype=torch.float16,device_map={"":0},trust_remote_code=False,
                low_cpu_mem_usage=True)
            self.model_obj.eval()
            self.hardware={"gpu":torch.cuda.get_device_name(0),"torch":torch.__version__,
                           "cuda":torch.version.cuda,"transformers":im.version("transformers"),
                           "bitsandbytes":im.version("bitsandbytes"),"accelerate":im.version("accelerate")}
        else:self.hardware={"smoke":True}
    def close(self):
        self.model_obj=None;gc.collect()
        if not SMOKE:
            import torch
            torch.cuda.empty_cache()
    def call(self,c,t,seed,feedback=None,previous=None):
        started=time.perf_counter()
        prompt=model_prompt(c,t,feedback,previous)
        if SMOKE:
            p=normalized_plan(c,t)
            if feedback is None:
                rng=random.Random(seed)
                kind=rng.choice(["clean","stale_version","stale_state","radius_units","wrong_window","wrong_endpoint","broken_contract","quoted"])
                if kind=="quoted":
                    for step in p["steps"]:
                        for key in ("bounds","radius_m","left","right","source_step"):
                            if key in step["args"]:step["args"][key]=canonical(step["args"][key])
                elif kind!="clean":
                    changed=mutate_plan(p,t,kind)
                    if changed is not None:p=changed
            raw=canonical(p);in_tokens=None;out_tokens=None;truncated=False
        else:
            import torch
            # A single user-role chat message works with both Qwen and Mistral;
            # identical semantic prompt, model-native chat formatting.
            chat=self.tokenizer.apply_chat_template([{"role":"user","content":prompt}],tokenize=False,add_generation_prompt=True)
            inp=self.tokenizer(chat,return_tensors="pt",add_special_tokens=False).to(self.model_obj.device)
            in_tokens=int(inp["input_ids"].shape[1])
            torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
            with torch.inference_mode():
                out=self.model_obj.generate(**inp,max_new_tokens=MAX_NEW_TOKENS,do_sample=True,
                    temperature=TEMPERATURE,top_p=TOP_P,pad_token_id=self.tokenizer.eos_token_id,
                    use_cache=True)
            torch.cuda.synchronize()
            ids=out[0][in_tokens:];out_tokens=int(ids.shape[0]);truncated=out_tokens>=MAX_NEW_TOKENS
            raw=self.tokenizer.decode(ids,skip_special_tokens=True)
        # Only model output parsing failures become model errors. Infrastructure
        # errors propagate and trigger restartable checkpoints.
        error=None
        try:raw_plan=parse_plan(raw)
        except (ValueError,TypeError,RecursionError) as e:raw_plan=None;error=type(e).__name__+": "+str(e)[:220]
        plan,changes=normalize_types(raw_plan)
        return {"raw":raw,"raw_plan":raw_plan,"plan":plan,"parse_error":error,
                "raw_schema_valid":bool(SCHEMA_VALIDATOR.is_valid(raw_plan)),"normalized_schema_valid":bool(SCHEMA_VALIDATOR.is_valid(plan)),
                "normalizations":changes,"seconds":time.perf_counter()-started,
                "input_tokens":in_tokens,"output_tokens":out_tokens,"possibly_truncated":truncated,
                "seed":seed,"model":self.model,"revision":self.revision,
                "prompt_sha256":hashlib.sha256(prompt.encode()).hexdigest(),"hardware":self.hardware}

# Stage definition is loaded from stages/ by run_stage.py.

def load_stage_rows(i,file,key_fields):
    p=dependency(i);folder=ROOT/(STAGES[i]+"_input")
    # Extract only the JSONL needed for analysis; full archive already verified.
    folder.mkdir(exist_ok=True);dest=folder/file
    with zipfile.ZipFile(p) as z:
        tmp=dest.with_suffix(dest.suffix+".tmp")
        with z.open(file) as a,open(tmp,"wb") as b:shutil.copyfileobj(a,b)
        os.replace(tmp,dest)
    return read_jsonl(dest,key_fields)


def evaluate_method(c,t,row,method,agent):
    levels=METHODS[method];initial=row["initial"];plan=initial["plan"];run=row["initial_run"]
    decision=validate_result(plan,c,t,run,levels);checks=[decision];repairs=[]
    if method!="B1" and MAX_REPAIR and (method=="B3" or not decision["accept"]):
        feedback=(["Independently review the previous plan for requested output, spatial semantics, ID validity, types, dataset version and scenario. Revise only if necessary."] if method=="B3" else decision["errors"])
        prev=plan if plan is not None else {"unparsed_output":initial["raw"][:1500]}
        x=agent.call(c,t,seed_for(row["model"],t["task_id"],row["rep"],1),feedback,prev)
        repairs.append(x);candidate=x["plan"];candidate_run=execute(candidate,c,t)
        newdec=validate_result(candidate,c,t,candidate_run,levels);checks.append(newdec)
        # Same fallback rule: if old was accepted and new execution fails,
        # retain old. No ground-truth score is involved.
        if not (decision["accept"] and not candidate_run["executed"]):
            plan,run,decision=candidate,candidate_run,newdec
        repair_execution_s=candidate_run["elapsed_s"]
    else:repair_execution_s=0
    return {"decision":decision,"plan":plan,"run":run,"checks":checks,"repairs":repairs,
            "extra_s":sum(x["verification_s"] for x in checks)+sum(x["seconds"] for x in repairs)+repair_execution_s}

def fault_cases(c,t):
    clean=normalized_plan(c,t)
    yield "clean",False,clean,execute(clean,c,t)
    # A different but equivalent commutative plan is a legitimate negative control.
    if t["family"]=="multi_step":
        alt=copy.deepcopy(clean);alt["steps"][0],alt["steps"][1]=alt["steps"][1],alt["steps"][0]
        alt["steps"][2]["args"]={"left":1,"right":0}
        yield "clean_equivalent",False,alt,execute(alt,c,t)
    for kind in ("stale_version","stale_state","radius_units","wrong_window","wrong_endpoint","broken_contract"):
        p=mutate_plan(clean,t,kind)
        if p is not None:yield kind,True,p,execute(p,c,t)
    # Valid calls with wrong final output kind; model observed this failure on DEV.
    if t["family"] in ("buffer","overlay","multi_step"):
        p=copy.deepcopy(clean);p["steps"].append({"op":"sum_area","args":{"source_step":len(p["steps"])-1}})
        yield "wrong_result_kind",True,p,execute(p,c,t)
    elif t["family"]=="aggregation":
        p=copy.deepcopy(clean);p["steps"].pop();yield "missing_aggregation",True,p,execute(p,c,t)
    # A current plan with actual execution performed in an older open scenario.
    # This is a controlled state transition, not a claim of a live twin.
    if t["closed_edges"]:
        old=mutate_plan(clean,t,"stale_state");run=execute(old,c,t)
        yield "stale_execution_state",True,copy.deepcopy(clean),run
    # Simulated metadata/provenance corruption, not a historical second GIS snapshot.
    run=execute(clean,c,t);run["actual_dataset_version"]="stale-provenance-marker"
    yield "stale_execution_provenance",True,copy.deepcopy(clean),run
    # Alter output after successful execution, keeping original execution trace.
    run=execute(clean,c,t);r=run["result"];v=r["value"]
    if r["kind"]=="ids":
        if v:r["value"]=v[1:]
        else:r["value"]=[c["buildings"][0]["id"]]
    elif r["kind"]=="area":r["value"]=v+1.0
    elif v["reachable"]:v["length_m"]+=1.0
    else:r["value"]={"reachable":True,"length_m":1.0,"path":[t["intent"]["start"],t["intent"]["end"]]}
    yield "tampered_output",True,copy.deepcopy(clean),run

# Stage definition is loaded from stages/ by run_stage.py.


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
def projected_accept(full,levels,executed):
    return bool(executed and not any(full["checks"].get(l,[]) for l in levels))
# Stage definition is loaded from stages/ by run_stage.py.


GEOAI_READY=True
print("READY: all definitions loaded")
