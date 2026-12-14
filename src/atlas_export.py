"""Phase 13: consolidate published measurements without inventing missing scores."""
import argparse,json
from pathlib import Path
from collections import defaultdict

def load(path):
    return json.loads(path.read_text(encoding="utf-8"))

def dump(path,obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,separators=(",",":"),allow_nan=False),encoding="utf-8")

def source_rows(root):
    grouped=defaultdict(list)
    for path in sorted(root.glob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            r=json.loads(line)
            grouped[(path.stem,r["poem_id"])].append(r)
    out={}
    for key,rr in grouped.items():
        rr.sort(key=lambda r:r["verse_order"])
        if [r["position"] for r in rr]!=["Right","Left","Right","Left"]:continue
        lines=[r["text_normalized"] for r in rr]
        if not all(lines):continue
        out[key]={"text":[r["text_original"] for r in rr],"signature":tuple(sorted(lines)),"url":rr[0]["source_url"],"title":rr[0].get("title"),"metre":rr[0].get("metre")}
    return out

def historical(url):
    for k in ("asil","mohtamal","mashkuk"):
        if "/mirafzali/"+k+"/" in url:return k
    return None

def run(old,new,phase12,phase9,links,explanations,docs):
    raw=source_rows(old);raw.update(source_rows(new))
    aliases=defaultdict(list)
    for (source,pid),r in raw.items():aliases[(source,r["signature"])].append({"id":pid,"url":r["url"],"historical":historical(r["url"])})
    predictions=load(phase12)
    modes=sorted(predictions)
    modelmaps={m:{(r["source"],r["id"]):r for r in predictions[m]} for m in modes}
    first=modelmaps[modes[0]]
    assert len(first)==4000 and all(set(a)==set(first) for a in modelmaps.values())
    assert all(k in raw for k in first)
    olddash=load(docs/"dashboard-data.json")
    anomaly={p["id"]:p for p in olddash.get("map",{}).get("points",[])}
    ex=load(explanations)
    explain={r["poem_id"]:r for k,v in ex["collections"].items() if k!="hafez_ghazal" for r in v}
    scores=defaultdict(dict)
    for name,rr in load(phase9).items():
        for p in rr:scores[p["id"]][name]=p["scores"]["khayyam"]
    links_by_id=defaultdict(list)
    for r in load(links):
        for pid in r["khayyam_ids"]+r["other_ids"]:links_by_id[pid].append(r)
    family=defaultdict(list)
    for (source,pid),p in first.items():family[p["family"]].append({"source":source,"id":pid,"url":p["url"]})
    poems=[]
    for (source,pid),p in first.items():
        r=raw[(source,pid)];aa=aliases[(source,r["signature"])];ids=[pid]+[q["id"] for q in aa if q["id"]!=pid]
        # Use exact same record for anomaly/deletion scores, not a different variant.
        ap=anomaly.get(pid)
        an=None if ap is None else {"score":ap.get("score"),"rank":ap.get("rank"),"metrics":ap.get("metrics",{})}
        ll=[];seen=set()
        for aid in ids:
            for q in links_by_id[aid]:
                sig=(tuple(q["khayyam_ids"]),tuple(q["other_ids"]))
                if sig not in seen:seen.add(sig);ll.append(q)
        poems.append({"key":source+"|"+pid,"id":pid,"source":source,"url":r["url"],"title":r["title"],"text":r["text"],"metre":r["metre"],"family":p["family"],"historical":p["historical"],"competing_source_family":p["competing_source_family"],"aliases":aa,"alias_ids":ids,"related":[q for q in family[p["family"]] if (q["source"],q["id"])!=(source,pid)],"candidate_links":ll,"models":{m:{k:modelmaps[m][(source,pid)][k] for k in ("logits","cosine","closest_source")} for m in modes},"anomaly":an,"explanation":explain.get(pid),"feature_scores":scores.get(pid)})
    coverage={"poems":len(poems),"families":len(family),"cross_source_families":sum(len({q["source"] for q in v})>1 for v in family.values()),"anomaly_scored":sum(p["anomaly"] is not None and p["anomaly"]["score"] is not None for p in poems),"explanations":sum(p["explanation"] is not None for p in poems),"phase9_scores":sum(bool(p["feature_scores"]) for p in poems),"candidate_link_records":sum(bool(p["candidate_links"]) for p in poems),"historically_labelled_records":sum(bool(p["historical"]) for p in poems)}
    assert coverage["families"]==3835 and coverage["cross_source_families"]==29
    report={"schema":1,"source_revision":"0a5a4da0d1b57e635750e869a347506bf093a602","coverage":coverage,"models":modes,"poems":poems,"limitations":["Phase 12 affinities are not authorship probabilities.","Historical categories are not gold truth; no new verified independent labels.","Anomaly and deletion scores joined by exact record ID only; missing values retained.","Phase 9 feature scores are Khayyam logits, not causal attribution.","Four-line records are not necessarily verified rubaiyat."]}
    dump(docs/"atlas-data.json",report)
    dump(docs/"explanations.json",ex)
    print(json.dumps(coverage,ensure_ascii=False,indent=2))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for name in ("old","new","phase12","phase9","links","explanations","docs"):p.add_argument(name,type=Path)
    a=p.parse_args();run(a.old,a.new,a.phase12,a.phase9,a.links,a.explanations,a.docs)
