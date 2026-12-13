# ===== 06. GIS VISUALIZATIONS — standalone CPU post-processing =====
# Paste this entire block at the end of the Colab notebook, after stage 05.
# It reads completed archives only, does not alter stages 01–05 or call an LLM.
from pathlib import Path
import os, json, zipfile, hashlib, shutil, tempfile, math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.patches import Circle, Rectangle
from matplotlib.lines import Line2D

PROJECT = Path(os.environ.get("GEOAI_DRIVE_PROJECT", "/content/drive/MyDrive/GeoAI_L1L4"))
SOURCE = Path(os.environ.get("GEOAI_INPUT_DIR", str(PROJECT / "geoai_real_dev")))
RESULTS = Path(os.environ.get("GEOAI_ARTICLE_OUT", str(PROJECT / "geoai_article_v1_test")))
EXAMPLES = int(os.environ.get("GEOAI_MAP_EXAMPLES", "3"))   # distinct tasks per city and family
ALLOW_SMOKE = os.environ.get("GEOAI_MAP_ALLOW_SMOKE", "0") == "1"  # technical tests ONLY
if str(PROJECT).startswith("/content/drive/") and not Path("/content/drive/MyDrive").is_dir():
    from google.colab import drive
    drive.mount("/content/drive")

def file_sha(p):
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def archive_json(z, name):
    return json.loads(z.read(name))

def verified_manifest(p):
    if not p.is_file():
        raise FileNotFoundError(f"Спочатку завершіть відповідний етап: {p}")
    with zipfile.ZipFile(p) as z:
        checks = archive_json(z, "checksums.json")
        if set(z.namelist()) - {"checksums.json"} != set(checks):
            raise ValueError(f"Unexpected archive members: {p}")
        for name, digest in checks.items():
            with z.open(name) as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                    raise ValueError(f"Corrupted archive member: {p.name}/{name}")
        return archive_json(z, "manifest.json")

benchmark = SOURCE / "02_benchmark.zip"
verif = RESULTS / "04_verification.zip"
evaluation = RESULTS / "05_evaluation.zip"
for p in (benchmark, verif, evaluation):
    if not p.is_file():
        raise FileNotFoundError(f"Потрібний завершений архів: {p}")
if file_sha(benchmark) != "212df96efb5f7ecf710a91272205b5eca5d11f1c07f42de0b8c776bd53e24949":
    raise ValueError("Frozen benchmark SHA-256 mismatch")
m4, m5 = verified_manifest(verif), verified_manifest(evaluation)
if m4["protocol_id"] != m5["protocol_id"] or m5["dependencies"].get(verif.name) != file_sha(verif):
    raise ValueError("Stages 04 and 05 belong to different experiments")
if m5.get("smoke") or m5.get("split") != "test":
    if not ALLOW_SMOKE:
        raise ValueError("Для статті потрібні завершені реальні TEST-результати, не SMOKE/DEV.")
tag = "SMOKE — NOT SCIENTIFIC RESULTS" if m5.get("smoke") else f"{m5['split'].upper()} — archived LLM runs"

with zipfile.ZipFile(benchmark) as z:
    cities = {n: archive_json(z, n + ".json") for n in ("Helsinki", "Ternopil")}
    tasks = {t["task_id"]: t for t in archive_json(z, "tasks.json") if t["split"] == m5["split"]}
    refs = archive_json(z, "private_reference.json")
with zipfile.ZipFile(verif) as z:
    methods = {}
    for line in z.read("methods.jsonl").splitlines():
        r = json.loads(line)
        if r["method"] in ("B1", "L1234"):
            methods[(r["task_id"], r["model"], r["rep"], r["method"])] = r
with zipfile.ZipFile(evaluation) as z:
    metrics = pd.read_csv(z.open("run_level.csv"))
metrics = metrics[metrics.method.isin(["B1", "L1234"])].copy()
assert len(metrics) == len(methods)
assert not metrics.duplicated(["task_id", "model", "rep", "method"]).any()
assert set(metrics.task_id) == set(tasks)
for col in ["good", "accepted", "executed", "spatial_correct", "current"]:
    metrics[col] = metrics[col].map(lambda x: str(x).lower() == "true")
rows = {(r.task_id, r.model, r.rep, r.method): r for r in metrics.itertuples(index=False)}

# Deterministic post-hoc illustration rule. Not a random/representative sample.
# First show a successful repair, a rejected incorrect result, and a correct
# initial result if each exists; then fill with other distinct tasks.
families = ("buffer", "overlay", "multi_step", "routing", "dynamic")
groups = {}
for k, b in rows.items():
    if k[-1] != "B1":
        continue
    l = rows[(*k[:3], "L1234")]
    if b.executed and not b.good and l.good and l.accepted:
        category = "repair_success"
    elif b.executed and not b.good and not l.accepted:
        category = "rejected_after_error"
    elif b.good and l.good and l.accepted:
        category = "correct_and_verified"
    elif not b.executed:
        category = "initial_execution_failed"
    else:
        category = "other"
    groups.setdefault((b.city, b.family), []).append((k[:3], category))
order = ["repair_success", "rejected_after_error", "correct_and_verified",
         "initial_execution_failed", "other"]
selected = []
inventory = []
for (city, family), candidates in sorted(groups.items()):
    if family not in families:
        continue
    candidates.sort(key=lambda x: (order.index(x[1]), x[0]))
    picked = []
    used = set()
    for category in order:
        options = [x for x in candidates if x[1] == category and x[0][0] not in used]
        if options and len(picked) < EXAMPLES:
            picked.append(options[0]); used.add(options[0][0][0])
    for x in candidates:
        if len(picked) >= EXAMPLES:
            break
        if x[0][0] not in used:
            picked.append(x); used.add(x[0][0])
    selected += [(city, family, k, category) for k, category in picked]
    for category in order:
        inventory.append({"city": city, "family": family, "category": category,
                          "available_trajectories": sum(x[1] == category for x in candidates),
                          "selected_distinct_tasks": sum(x[1] == category for x in picked)})

# Layers use the actual metric benchmark geometry: representative building
# POINTS (not fabricated building footprints), stop points, graph edges.
BLUE, GREEN, RED, GOLD, GREY = "#34699A", "#168B82", "#C94C38", "#D39722", "#B7BEC7"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "svg.fonttype": "none"})
layers = {}
for city, c in cities.items():
    nodes = {k: np.asarray(v, dtype=float) for k, v in c["nodes"].items()}
    edges = {e["id"]: (nodes[e["u"]], nodes[e["v"]]) for e in c["edges"]}
    buildings = {b["id"]: np.asarray(b["xy"], dtype=float) for b in c["buildings"]}
    stops = {s["id"]: np.asarray(s["xy"], dtype=float) for s in c["stops"]}
    layers[city] = (nodes, edges, buildings, stops, np.asarray(list(edges.values())),
                    np.asarray(list(buildings.values())), np.asarray(list(stops.values())))

def limits(points, margin=0.10):
    p = np.asarray(points, dtype=float).reshape(-1, 2)
    lo, hi = p.min(axis=0), p.max(axis=0)
    pad = max(25., margin * float(max(hi-lo)))
    lo -= pad; hi += pad
    return (lo[0], hi[0], lo[1], hi[1])

def decorate(ax, bounds):
    x0, x1, y0, y1 = bounds
    ax.set(xlim=(x0, x1), ylim=(y0, y1), aspect="equal")
    ax.set_xticks([]); ax.set_yticks([])
    w, h = x1-x0, y1-y0
    target = w/5
    scale = max(x for x in (1, 2, 5, 10, 20, 25, 50, 100, 200, 250, 500, 1000, 2000, 5000) if x <= target)
    x, y = x0+.05*w, y0+.06*h
    ax.plot([x, x+scale], [y, y], color="#263543", lw=2.6, zorder=15)
    ax.text(x+scale/2, y+.018*h, f"{scale:g} m", ha="center", va="bottom", fontsize=8, zorder=15,
            bbox={"facecolor":"white","alpha":.8,"edgecolor":"none","pad":1})
    ax.annotate("Grid N", xy=(.93,.94), xytext=(.93,.79), xycoords="axes fraction",
                ha="center", va="center", fontsize=8, arrowprops={"arrowstyle":"-|>","color":"#263543"}, zorder=15)
    for s in ax.spines.values(): s.set_color("#D3D9DF")

def base_map(ax, city, bounds, show_stops=False):
    _, _, _, _, seg, bxy, sxy = layers[city]
    x0,x1,y0,y1 = bounds
    visible = ((seg[:,:,0].max(axis=1)>=x0)&(seg[:,:,0].min(axis=1)<=x1)&
               (seg[:,:,1].max(axis=1)>=y0)&(seg[:,:,1].min(axis=1)<=y1))
    ax.add_collection(LineCollection(seg[visible], colors="#C9D0D7", linewidths=.48, alpha=.9, zorder=1))
    def inside(p): return (p[:,0]>=x0)&(p[:,0]<=x1)&(p[:,1]>=y0)&(p[:,1]<=y1)
    p=bxy[inside(bxy)]
    ax.scatter(p[:,0],p[:,1],s=5,c="#738394",alpha=.55,linewidths=0,zorder=2)
    if show_stops:
        p=sxy[inside(sxy)]
        ax.scatter(p[:,0],p[:,1],s=12,c=BLUE,marker="^",edgecolors="white",linewidths=.3,zorder=3)
    decorate(ax,bounds)

def attribution(city):
    return "; ".join(dict.fromkeys(s.get("attribution","") for s in cities[city]["sources"] if s.get("attribution")))

def zones(t, city):
    p=t["intent"]; stops=layers[city][3]
    if t["family"]=="buffer":
        return [("circle", stops[p["stop_id"]], p["radius_m"])]
    if t["family"]=="multi_step":
        return [("circle", stops[p["stop_1"]], p["radius_1"]), ("circle", stops[p["stop_2"]], p["radius_2"])]
    if t["family"]=="overlay":
        return [("rectangle", p["bounds"], None)]
    return []

def draw_zones(ax, zz, color=BLUE, linestyle="-"):
    xlo,xhi=ax.get_xlim(); ylo,yhi=ax.get_ylim()
    span=max(xhi-xlo,yhi-ylo)
    for kind, pos, radius in zz:
        # Malformed model parameters can be astronomically large. Preserve them
        # in case_index.csv, but do not send such shapes to the renderer.
        if kind=="circle" and (radius>10*span or pos[0]+radius<xlo or pos[0]-radius>xhi or pos[1]+radius<ylo or pos[1]-radius>yhi):
            continue
        if kind=="rectangle" and (max(pos[2]-pos[0],pos[3]-pos[1])>10*span or pos[2]<xlo or pos[0]>xhi or pos[3]<ylo or pos[1]>yhi):
            continue
        if kind=="circle":
            ax.add_patch(Circle(pos,radius,facecolor="none",edgecolor=color,lw=1.7,ls=linestyle,zorder=4))
            ax.scatter(*pos,marker="^",s=48,c=color,edgecolors="white",zorder=6)
        else:
            x0,y0,x1,y1=pos
            ax.add_patch(Rectangle((x0,y0),x1-x0,y1-y0,facecolor="none",edgecolor=color,lw=1.7,ls=linestyle,zorder=4))

def plan_zones(record, city):
    # Show the spatial parameters actually submitted by the model, not an inferred buffer.
    stops=layers[city][3]; out=[]
    if not isinstance(record.get("plan"),dict): return out
    steps=record["plan"].get("steps",[])
    if not isinstance(steps,list): return out
    for step in steps:
        if not isinstance(step,dict): continue
        a=step.get("args",{})
        if not isinstance(a,dict): continue
        if step.get("op")=="near_stop" and isinstance(a.get("stop_id"),str) and a["stop_id"] in stops:
            r=a.get("radius_m")
            if type(r) in (float,int) and math.isfinite(r) and r>=0:
                out.append(("circle",stops[a["stop_id"]],r))
        if step.get("op")=="in_window":
            b=a.get("bounds")
            if isinstance(b,list) and len(b)==4 and all(type(x) in (float,int) and math.isfinite(x) for x in b):
                if b[0]<=b[2] and b[1]<=b[3]: out.append(("rectangle",b,None))
    return out

def result_of(record, kind):
    run=record.get("run",{})
    r=run.get("result") or {}
    return r.get("value") if run.get("executed") and r.get("kind")==kind else None

def ids_plot(ax, city, value, expected):
    b=layers[city][2]
    if not isinstance(value,list):
        ax.text(.5,.5,"No valid ID result",ha="center",va="center",transform=ax.transAxes,
                bbox={"facecolor":"white","edgecolor":"none","alpha":.95},zorder=20)
        return "No ID output"
    actual=set(value); correct=actual & expected; extra=actual-expected; missing=expected-actual
    for group,color,marker,label in [(correct,GREEN,"o","Correct"),(extra,RED,"x","Extra"),(missing,GOLD,"o","Omitted")]:
        pts=np.array([b[i] for i in sorted(group) if i in b])
        if len(pts):
            if label=="Omitted":
                ax.scatter(pts[:,0],pts[:,1],s=27,facecolors="none",edgecolors=color,lw=1.2,zorder=8)
            else:
                ax.scatter(pts[:,0],pts[:,1],s=20,c=color,marker=marker,lw=.8,zorder=8)
    return f"TP {len(correct)} | extra {len(extra)} | omitted {len(missing)}"

def route_plot(ax, city, value, t):
    nodes,edges,*_=layers[city]
    def edge_key(a,b): return "|".join(sorted([str(a),str(b)]))
    closure=[edges[e] for e in t["closed_edges"] if e in edges]
    if closure: ax.add_collection(LineCollection(closure,colors=RED,linewidths=4.4,alpha=.85,zorder=5))
    for name,marker,color in [("start","o",GREEN),("end","s",BLUE)]:
        ax.scatter(*nodes[t["intent"][name]],marker=marker,s=60,c=color,edgecolors="white",lw=.8,zorder=9)
    if not isinstance(value,dict):
        return "No route output"
    if not value.get("reachable"):
        return "Reported unreachable"
    path=value.get("path",[]); valid=[]; blocked=[]; absent=0
    for u,v in zip(path,path[1:]):
        key=edge_key(u,v)
        if key not in edges: absent+=1; continue
        (blocked if key in t["closed_edges"] else valid).append(edges[key])
    if valid: ax.add_collection(LineCollection(valid,colors=GREEN,linewidths=2.5,zorder=6))
    if blocked: ax.add_collection(LineCollection(blocked,colors=RED,linewidths=3.5,linestyles="dashed",zorder=7))
    length=value.get("length_m")
    label=f"Reported {length:,.1f} m" if type(length) in (float,int) else "No reported distance"
    return label+f" | closed edges {len(blocked)} | missing links {absent}"

def status(row):
    if not row.executed: return "Execution failed"
    return ("Accepted" if row.accepted else "Rejected")+" • "+("correct" if row.spatial_correct else "spatial error")+("" if row.current else " • stale state/version")

def save_figure(fig, folder, name):
    for ext in ("png","svg"):
        fig.savefig(folder/f"{name}.{ext}",dpi=300,bbox_inches="tight",facecolor="white")
    plt.close(fig)

with tempfile.TemporaryDirectory(prefix="geoai_maps_") as tmp:
    folder=Path(tmp)

    # Figure 2: two actual urban AOIs (not entire cities).
    fig,axs=plt.subplots(1,2,figsize=(12,6),layout="constrained")
    for ax,(city,c) in zip(axs,cities.items()):
        nodes,edges,b,stops,*_=layers[city]
        bounds=limits(np.vstack([list(nodes.values()), list(b.values()), list(stops.values())]),.04)
        base_map(ax,city,bounds,True)
        ax.set_title(f"{city} | {c['crs']}\n{len(b):,} building points • {len(stops)} stops • {len(edges):,} graph edges")
    fig.suptitle("Real urban study areas | fixed public-data snapshots",fontsize=15,fontweight="bold")
    fig.legend(handles=[Line2D([0],[0],color="#C9D0D7",label="Street graph"),
                        Line2D([0],[0],marker="o",color="#738394",linestyle="none",label="Building representative point"),
                        Line2D([0],[0],marker="^",color=BLUE,linestyle="none",label="Transit stop")],
               loc="lower center",bbox_to_anchor=(.5,-.06),ncol=3,frameon=False)
    fig.text(.5,-.10,"Sources: © OpenStreetMap contributors; City of Helsinki, City Survey Services; Helsinki Region Transport (HSL).",ha="center",fontsize=8)
    save_figure(fig,folder,"fig02_study_areas")

    # Figures 3–5: multiple distinct real task examples; reference vs B1 vs L1–L4.
    index=[]
    for city,family,k,category in selected:
        tid,model,rep=k; t=tasks[tid]; ref=refs[tid]; kind=ref["kind"]
        b,l=methods[(*k,"B1")],methods[(*k,"L1234")]
        rb,rl=rows[(*k,"B1")],rows[(*k,"L1234")]
        values=[ref["value"],result_of(b,kind),result_of(l,kind)]
        zz=zones(t,city)
        nodes,edges,buildings,stops,*_=layers[city]
        points=[]
        if kind=="ids":
            for typ,p,radius in zz:
                if typ=="circle": points.extend([p-radius,p+radius])
                else: points.extend([p[:2],p[2:]])
            for v in values:
                if isinstance(v,list): points.extend(buildings[i] for i in v if i in buildings)
        else:
            points.extend(nodes[t["intent"][x]] for x in ("start","end"))
            for e in t["closed_edges"]: points.extend(edges[e])
            for v in values:
                if isinstance(v,dict): points.extend(nodes[i] for i in v.get("path",[]) if i in nodes)
        bounds=limits(points)
        fig,axs=plt.subplots(1,3,figsize=(15,5.5),layout="constrained")
        for j,(ax,v,title) in enumerate(zip(axs,values,["(a) Independent reference","(b) Initial agent result — B1","(c) Final L1–L4 result"])):
            base_map(ax,city,bounds)
            if kind=="ids":
                draw_zones(ax,zz)
                if j: draw_zones(ax,plan_zones((b,l)[j-1],city),GOLD,"--")
                detail=ids_plot(ax,city,v,set(values[0]))
            else:
                detail=route_plot(ax,city,v,t)
            s="Ground truth" if j==0 else status((rb,rl)[j-1])
            ax.set_title(f"{title}\n{s}\n{detail}",fontsize=10)
        fig.suptitle(f"{city} • {family.replace('_',' ').title()} • {tid}\n{model.split('/')[-1]} | repeat {rep} | {tag}",fontsize=13,fontweight="bold")
        if kind=="ids":
            handles=[Line2D([0],[0],color=BLUE,label="Requested zone"),
                     Line2D([0],[0],color=GOLD,ls="--",label="Agent plan zone"),
                     Line2D([0],[0],color=GREEN,marker="o",ls="none",label="Correct ID"),
                     Line2D([0],[0],color=RED,marker="x",ls="none",label="Extra ID"),
                     Line2D([0],[0],color=GOLD,marker="o",markerfacecolor="none",ls="none",label="Omitted ID")]
        else:
            handles=[Line2D([0],[0],color=GREEN,lw=2.5,label="Returned open graph path"),
                     Line2D([0],[0],color=RED,lw=3,label="Scenario closure"),
                     Line2D([0],[0],color=RED,lw=3,ls="--",label="Returned path uses closure"),
                     Line2D([0],[0],color=GREEN,marker="o",ls="none",label="Start"),
                     Line2D([0],[0],color=BLUE,marker="s",ls="none",label="End")]
        fig.legend(handles=handles,loc="lower center",bbox_to_anchor=(.5,-.06),ncol=len(handles),frameon=False,fontsize=9)
        fig.text(.5,-.10,f"{cities[city]['crs']} | {attribution(city)} | Illustrative post-hoc case; not a representative sample.",ha="center",fontsize=7.5)
        prefix="fig04_route" if family in ("routing","dynamic") else "fig05_buffer" if family in ("buffer","multi_step") else "fig03_spatial"
        name=f"{prefix}_{tid}_{model.split('/')[-1]}_r{rep}"
        save_figure(fig,folder,name)
        index.append({"figure":name,"city":city,"family":family,"task_id":tid,
                      "model":model,"rep":rep,"selection_category":category,
                      "initial_status":status(rb),"final_status":status(rl),
                      "initial_spatial_correct":rb.spatial_correct,"final_spatial_correct":rl.spatial_correct,
                      "final_accepted":rl.accepted,"initial_plan":json.dumps(b.get("plan"),ensure_ascii=False),
                      "final_plan":json.dumps(l.get("plan"),ensure_ascii=False),
                      "verification_errors":json.dumps(l.get("decision",{}).get("errors",[]),ensure_ascii=False),
                      "initial_verification_errors":json.dumps((l.get("checks") or [{}])[0].get("errors",[]),ensure_ascii=False)})
        print("MAP SAVED:",name,flush=True)

    pd.DataFrame(index).to_csv(folder/"case_index.csv",index=False)
    pd.DataFrame(inventory).to_csv(folder/"case_selection_inventory.csv",index=False)
    meta={"stage":"06","protocol_id":m5["protocol_id"],"split":m5["split"],"smoke":m5["smoke"],
          "map_cases":len(index),"examples_per_city_family":EXAMPLES,
          "selection":"Deterministic illustrative post-hoc cases; distinct tasks per city/family; not representative sampling",
          "geometry":"Building representative points, street graph, stops; projected metric CRS",
          "source_sha256":{p.name:file_sha(p) for p in (benchmark,verif,evaluation)},
          "sources":{city:c["sources"] for city,c in cities.items()}}
    (folder/"manifest.json").write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding="utf-8")
    (folder/"README.txt").write_text(
        "GIS figure pack. Only real archived TEST trajectories should be used in the article. "
        "Cases are illustrations, not statistical estimates; use stage 05 metrics for conclusions. "
        "Rejected candidates are displayed for diagnostics, NOT as accepted outputs. "
        "No valid output is never replaced with a fabricated result. "
        "Dashed zones depict actual plottable model plan arguments; requested zones are solid. Off-map or excessively large model zones are recorded in case_index.csv but not drawn. "
        "Route maps draw only graph edges; unknown links are counted, not fabricated. "
        "North arrows indicate grid north. Check source-specific data attribution and reuse terms before publication.\n",
        encoding="utf-8")
    files=sorted(folder.iterdir())
    (folder/"checksums.json").write_text(json.dumps({p.name:file_sha(p) for p in files},indent=2),encoding="utf-8")
    local_zip=folder.parent/(folder.name+".zip")
    with zipfile.ZipFile(local_zip,"w",zipfile.ZIP_DEFLATED,compresslevel=4) as z:
        for p in sorted(folder.iterdir()): z.write(p,p.name)
    verified_manifest(local_zip)
    target=RESULTS/"06_gis_figures.zip"
    pending=target.with_suffix(".zip.tmp")
    shutil.copyfile(local_zip,pending)
    if file_sha(local_zip)!=file_sha(pending): raise IOError("Drive archive checksum mismatch")
    os.replace(pending,target)
    local_zip.unlink()
    print(f"\nDONE: {len(index)} GIS case maps + study-area overview")
    print("ZIP:",target)
    print("SHA-256:",file_sha(target))
