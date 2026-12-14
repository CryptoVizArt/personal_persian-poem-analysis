"""Phase 7 pilot: compare frozen anomaly scores to source-category labels.
Labels are scholarly classifications, not authenticated authorship.
"""
import argparse,json,re
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy.stats import mannwhitneyu
from sklearn.metrics import roc_auc_score

def label(url):
    m=re.search(r"/khayyam/mirafzali/(asil|mohtamal|mashkuk)/",url or "")
    return m.group(1) if m else None

def run(data):
    points=data["map"]["points"]
    fam=defaultdict(list)
    for p in points:
        if p["poet"]=="khayyam":fam[p["family"]].append(p)
    groups=defaultdict(list); conflicts=[]; evidence={}; missing=0
    for fid,rows in fam.items():
        labels={label(p.get("url")) for p in rows}-{None}
        scored=[p["score"] for p in rows if p.get("score") is not None]
        if len(labels)>1:
            conflicts.append(fid);continue
        if not labels:continue
        if not scored:missing+=1;continue
        k=next(iter(labels));score=float(np.median(scored))
        groups[k].append(score)
        for p in rows:
            evidence[p["id"]]={"family":fid,"label":k,"family_score":score,"source":"Mirafzali category, Ganjoor snapshot","source_urls":[r["url"] for r in rows if label(r.get("url"))==k]}
    summary={k:{"n":len(v),"mean":float(np.mean(v)),"median":float(np.median(v))} for k,v in groups.items()}
    tests={}
    for a,b in [("asil","mohtamal"),("asil","mashkuk")]:
        x,y=groups[a],groups[b]
        if not x or not y:continue
        u,p=mannwhitneyu(y,x,alternative="two-sided")
        auc=roc_auc_score([0]*len(x)+[1]*len(y),x+y)
        rng=np.random.default_rng(42)
        boot=[roc_auc_score([0]*len(x)+[1]*len(y),list(rng.choice(x,len(x)))+list(rng.choice(y,len(y)))) for _ in range(1000)]
        tests[a+"_vs_"+b]={"u":float(u),"p_exploratory":float(p),"auc_higher_anomaly_for_second":float(auc),"bootstrap_95":np.quantile(boot,[.025,.975]).tolist()}
    return {"family_count":len(fam),"labelled_scored_families":sum(v["n"] for v in summary.values()),"conflicting_families":conflicts,"labelled_unscored_families":missing,"groups":summary,"tests":tests,"evidence":evidence,"limitations":["Only explicit URL labels on retained records; labels lost during deduplication may be missing.","Shared-text families may merge distinct poems; median is descriptive.","Prior model trained on source collections containing these texts; not an external authorship test.","Possible is not rejected. AUC against possible measures ranking, not authenticity. Unlabelled records excluded.","Bootstrap assumes families independent; exploratory p-values unadjusted."]}

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("input",type=Path);p.add_argument("output",type=Path);a=p.parse_args()
    r=run(json.loads(a.input.read_text(encoding="utf-8")))
    a.output.write_text(json.dumps(r,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({k:v for k,v in r.items() if k!="evidence"},ensure_ascii=False,indent=2))
