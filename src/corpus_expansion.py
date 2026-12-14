"""Phase 11: inventory competing attributions without treating them as rejections."""
import argparse,json
from pathlib import Path
from collections import defaultdict,Counter
from src.historical_validation import label

def read(root):
    grouped=defaultdict(list)
    for p in sorted(root.glob("*.jsonl")):
        for line in p.open(encoding="utf-8"):
            r=json.loads(line)
            grouped[(p.stem,r["poem_id"])].append(r)
    out=[]
    for (source,pid),rr in grouped.items():
        rr.sort(key=lambda r:r["verse_order"])
        if [r["position"] for r in rr]!=["Right","Left","Right","Left"]:continue
        lines=[r["text_normalized"] for r in rr]
        if not all(lines):continue
        out.append(dict(source=source,id=pid,url=rr[0]["source_url"],lines=lines,metre=rr[0].get("metre"),historical=label(rr[0]["source_url"])))
    return out

def signature(r):return tuple(sorted(r["lines"]))
def grams(r):
    s=" ".join(sorted(r["lines"]))
    return {s[i:i+3] for i in range(len(s)-2)}

def compare(old,new):
    kh=[r for r in old if r["source"]=="khayyam"]
    # Retain all exact variants rather than discarding competing author labels.
    kh_by=defaultdict(list)
    for r in kh:kh_by[signature(r)].append(r)
    new_by=defaultdict(list)
    for r in new:new_by[(r["source"],signature(r))].append(r)
    comparisons=[];idx=defaultdict(list);new_unique=list(new_by.values())
    ng=[grams(rr[0]) for rr in new_unique]
    for j,gg in enumerate(ng):
        for t in gg:idx[t].append(j)
    for sig,rr in kh_by.items():
        g=grams(rr[0]);counts=Counter()
        for t in g:counts.update(idx[t])
        for j,c in counts.items():
            other=new_unique[j];same=sig==signature(other[0])
            shared=len(set(sig)&set(signature(other[0])))
            score=c/(len(g)+len(ng[j])-c)
            if not same and score<.65 and shared<2:continue
            comparisons.append(dict(khayyam_ids=[x["id"] for x in rr],khayyam_urls=[x["url"] for x in rr],historical_labels=sorted({x["historical"] for x in rr if x["historical"]}),other_source=other[0]["source"],other_ids=[x["id"] for x in other],other_urls=[x["url"] for x in other],exact=same,shared_hemistichs=shared,trigram_jaccard=score,review_status="unreviewed_competing_attribution"))
    comparisons.sort(key=lambda r:(not r["exact"],-r["trigram_jaccard"],r["khayyam_ids"][0]))
    return comparisons

def run(oldroot,newroot,out):
    old=read(oldroot);new=read(newroot);matches=compare(old,new)
    counts=Counter(r["source"] for r in new)
    exact=Counter(r["other_source"] for r in matches if r["exact"])
    candidates=Counter(r["other_source"] for r in matches)
    ids={p for r in matches for p in r["khayyam_ids"]}
    report={"expanded_four_line_counts":dict(counts),"new_four_line_total":len(new),"candidate_links":dict(candidates),"exact_links":dict(exact),"khayyam_records_with_links":len(ids),"new_verified_rejections":0,"new_independent_gold_labels":0,"limitations":["Matched source records are not verified authorship; near matches require review.","Exact matches are order-insensitive; may include transmission variants.","Comparison sources are era-adjacent, not all contemporaries.","Only classical four-line paired records retained; no independent metre scanning.","No automatic conversion of competing attributions into negative labels."]}
    out.mkdir(parents=True,exist_ok=True)
    (out/"inventory.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    (out/"candidate-links.json").write_text(json.dumps(matches,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(report,ensure_ascii=False,indent=2))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("old",type=Path);p.add_argument("new",type=Path);p.add_argument("out",type=Path);a=p.parse_args();run(a.old,a.new,a.out)
