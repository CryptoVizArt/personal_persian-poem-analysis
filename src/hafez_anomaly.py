"""Separate Hafez four-line records, ghazals, and within-ghazal units."""
import json,argparse
from collections import defaultdict
from pathlib import Path
from src.fingerprint import candidates
from src.robust import families
from src.anomaly import rank_collection

def load(root):
    by=defaultdict(list)
    for p in root.glob("*.jsonl"):
        for line in p.read_text(encoding="utf-8").splitlines():
            r=json.loads(line);by[r["poem_id"]].append(r)
    for v in by.values():v.sort(key=lambda r:r["verse_order"])
    return by

def enrich(r,by):
    v=by[r["poem_id"]]
    return dict(r,text=[x["text_original"] for x in v],title=v[0].get("title"),metre=v[0].get("metre"))

def run(root,old,out):
    by=load(root)
    previous=json.loads(old.read_text(encoding="utf-8"))
    report=dict(previous)
    for label,c in report["collections"].items():
        c["top20"]=[enrich(r,by) for r in c["top20"]]
    rows,_=candidates(root)
    g=families(rows)
    idx=[i for i,r in enumerate(rows) if r["label"]=="hafez"]
    ranked=rank_collection([rows[i] for i in idx],[g[i] for i in idx])
    report["collections"]["hafez_four"]={"count":len(ranked),"top20":[enrich(r,by) for r in ranked[:20]]}
    gh=[];seen=set()
    for pid,v in by.items():
        if not v[0]["source_url"].startswith("https://ganjoor.net/hafez/ghazal/"):continue
        if len(v)<6 or len(v)%2 or any(x["position"]!=("Right" if i%2==0 else "Left") for i,x in enumerate(v)):continue
        lines=[x["text_normalized"] for x in v]
        sig=tuple(sorted(lines))
        if sig in seen or not all(lines):continue
        seen.add(sig);gh.append(dict(pid=pid,label="hafez_ghazal",lines=lines,url=v[0]["source_url"]))
    groups=families(gh)
    ranked=rank_collection(gh,groups)
    report["collections"]["hafez_ghazal"]={"count":len(ranked),"top20":[enrich(r,by) for r in ranked[:20]]}
    out.mkdir(parents=True,exist_ok=True)
    for key,width in (("hafez_beyt",2),("hafez_hemistich",1)):
        units=[];ug=[];meta={}
        for row,gid in zip(gh,groups):
            for j in range(0,len(row["lines"]),width):
                pid=row["pid"]+":"+str(j+1)
                units.append(dict(pid=pid,label=key,lines=row["lines"][j:j+width],url=row["url"]))
                ug.append(gid);meta[pid]=(row["pid"],j)
        ranked_units=rank_collection(units,ug)
        for r in ranked_units:
            parent,j=meta[r["poem_id"]];v=by[parent]
            r.update(parent_id=parent,text=[x["text_original"] for x in v[j:j+width]],title=v[0].get("title"),metre=v[0].get("metre"))
        report["collections"][key]={"count":len(ranked_units),"top20":ranked_units[:20]}
        (out/(key+".json")).write_text(json.dumps(ranked_units,ensure_ascii=False),encoding="utf-8")
    report["limitations"]+=["Hafez genres and units ranked separately; shorter units are compared across ghazals, not within a single poem. Length and topic remain confounds. Scores across unit types are not directly comparable."]
    (out/"dashboard-data.json").write_text(json.dumps(report,ensure_ascii=False),encoding="utf-8")
    print(json.dumps({k:v["count"] for k,v in report["collections"].items()},ensure_ascii=False))

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);p.add_argument("old",type=Path);p.add_argument("out",type=Path);a=p.parse_args();run(a.root,a.old,a.out)
