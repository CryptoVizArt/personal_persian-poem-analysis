"""Repeated pairwise source-label discrimination with shared-text grouping."""
import argparse, itertools, json, random
from collections import defaultdict
from pathlib import Path
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.feature_extraction import DictVectorizer
from sklearn.preprocessing import StandardScaler
from src.fingerprint import candidates, features

SEEDS=(11,23,42,71,101)

def families(rows):
    parent=list(range(len(rows)))
    def find(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]]
            i=parent[i]
        return i
    def union(i,j):
        parent[find(i)]=find(j)
    # Link exact shared hemistichs and near-duplicate whole poems using
    # character trigram Jaccard. Exact all-pair comparison, no approximate index.
    seen={}
    grams=[]
    for i,r in enumerate(rows):
        for line in r["lines"]:
            if line in seen: union(i,seen[line])
            else: seen[line]=i
        s=" ".join(r["lines"])
        grams.append(set(s[k:k+3] for k in range(len(s)-2)))
    index=defaultdict(list)
    for i,g in enumerate(grams):
        overlap=defaultdict(int)
        for t in g:
            for j in index[t]: overlap[j]+=1
        for j,c in overlap.items():
            if c/(len(g)+len(grams[j])-c)>=.75: union(i,j)
        for t in g: index[t].append(i)
    return [find(i) for i in range(len(rows))]

def feature_map(r,mode):
    lines=r["lines"]
    if mode=="function": return features(lines,"function")
    if mode=="prosody_proxy":
        # Orthographic endings are NOT scanned metre or verified rhyme.
        d={}
        for n in (1,2,3):
            for i,line in enumerate(lines):
                d[f"ending:{i}:{n}:{line[-n:]}"]=1
        d["metre:"+str(r.get("metre") or "missing")]=1
        return d
    if mode=="combined": return features(lines,"combined")
    # Mask last word to probe sensitivity to rhyme/radif vocabulary.
    return features([" ".join(l.split()[:-1]) for l in lines],"combined")

def evaluate(rows,groups,mode,seed):
    y=np.array([r["label"] for r in rows]); pred=np.empty(len(y),dtype=object)
    for tr,te in StratifiedGroupKFold(5,shuffle=True,random_state=seed).split(rows,y,groups):
        if len(set(y[tr]))!=2 or len(set(y[te]))!=2:
            return None
        v=DictVectorizer()
        x=v.fit_transform([feature_map(rows[i],mode) for i in tr])
        z=v.transform([feature_map(rows[i],mode) for i in te])
        keep=np.asarray((x!=0).sum(axis=0)).ravel()>=3
        if not keep.any(): return None
        x=x[:,keep]; z=z[:,keep]
        s=StandardScaler(with_mean=False).fit(x)
        model=LogisticRegression(solver="liblinear",max_iter=2000,random_state=seed).fit(s.transform(x),y[tr])
        pred[te]=model.predict(s.transform(z))
    return float(balanced_accuracy_score(y,pred))

def run(root,out):
    rows,exclusions=candidates(root)
    g=families(rows)
    labels=sorted({r["label"] for r in rows})
    by=defaultdict(list)
    for i,r in enumerate(rows): by[r["label"]].append(i)
    report={"seeds":SEEDS,"candidate_counts":{k:len(v) for k,v in by.items()},"family_count":len(set(g)),"exclusions":exclusions,"pairs":{},"limitations":["Source labels, not verified authorship.","Four-line candidates not verified rubaiyat.","Ending features are orthographic proxies, not rhyme scansion.","Repeated samples overlap; ranges are descriptive, not confidence intervals.","Meter metadata may be missing or edition-dependent."]}
    for a,b in itertools.combinations(labels,2):
        size=min(len(by[a]),len(by[b]))
        result={"per_label":size,"models":{}}
        for mode in ("function","combined","masked_endings","prosody_proxy"):
            scores=[]
            for seed in SEEDS:
                rng=random.Random(seed)
                idx=rng.sample(by[a],size)+rng.sample(by[b],size)
                score=evaluate([rows[i] for i in idx],[g[i] for i in idx],mode,seed)
                if score is not None: scores.append(score)
            result["models"][mode]={"scores":scores,"mean":float(np.mean(scores)) if scores else None,"min":min(scores) if scores else None,"max":max(scores) if scores else None}
        report["pairs"][a+"__"+b]=result
    out.mkdir(parents=True,exist_ok=True)
    (out/"robust.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(report,ensure_ascii=False,indent=2))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args();run(a.root,a.out)
