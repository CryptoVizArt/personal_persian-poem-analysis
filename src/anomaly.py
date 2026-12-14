"""Exploratory within-collection anomaly ranks, not authenticity probabilities."""
import argparse,csv,json
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy.stats import rankdata
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.feature_extraction import DictVectorizer
from sklearn.preprocessing import normalize
from sklearn.decomposition import TruncatedSVD
from sklearn.covariance import LedoitWolf
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.metrics.pairwise import cosine_distances
from src.fingerprint import candidates
from src.robust import families,feature_map

METHODS=("cosine","mahalanobis","isolation","lof")
MODES=("combined","masked_endings")
SEEDS=(11,42,71)

def percentile(cal,test):
    cal=np.sort(np.asarray(cal))
    return (np.searchsorted(cal,test,side="left")+0.5*(np.searchsorted(cal,test,side="right")-np.searchsorted(cal,test,side="left")))/len(cal)

def score_fold(train,cal,test,mode,seed):
    v=DictVectorizer()
    x=v.fit_transform([feature_map(r,mode) for r in train])
    c=v.transform([feature_map(r,mode) for r in cal])
    t=v.transform([feature_map(r,mode) for r in test])
    keep=np.asarray((x!=0).sum(axis=0)).ravel()>=3
    x,c,t=(normalize(z[:,keep]) for z in (x,c,t))
    centroid=np.asarray(x.mean(axis=0))
    raw_c=[cosine_distances(c,centroid).ravel()]
    raw_t=[cosine_distances(t,centroid).ravel()]
    k=min(30,x.shape[0]-1,x.shape[1]-1)
    if k<2: raise ValueError("Insufficient feature dimensions")
    svd=TruncatedSVD(n_components=k,random_state=seed)
    a=svd.fit_transform(x); b=svd.transform(c); d=svd.transform(t)
    cov=LedoitWolf().fit(a)
    iso=IsolationForest(n_estimators=100,random_state=seed,n_jobs=1).fit(a)
    lof=LocalOutlierFactor(n_neighbors=min(20,len(a)-1),novelty=True).fit(a)
    for fn in (cov.mahalanobis,lambda z:-iso.score_samples(z),lambda z:-lof.score_samples(z)):
        raw_c.append(fn(b));raw_t.append(fn(d))
    return np.column_stack([percentile(u,w) for u,w in zip(raw_c,raw_t)])

def rank_collection(rows,groups):
    groups=np.array(groups)
    scores=defaultdict(list)
    for seed in SEEDS:
        # Randomly relabel groups to vary equal-size group ordering.
        rng=np.random.default_rng(seed)
        unique=np.unique(groups)
        mapping=dict(zip(unique,rng.permutation(len(unique))))
        shuffled=np.array([mapping[g] for g in groups])
        for tr,te in GroupKFold(5).split(rows,groups=shuffled):
            fit,cal=next(GroupShuffleSplit(n_splits=1,test_size=.25,random_state=seed).split(tr,groups=groups[tr]))
            fi,ci=tr[fit],tr[cal]
            assert not (set(groups[fi])&set(groups[ci]) or set(groups[fi])&set(groups[te]) or set(groups[ci])&set(groups[te]))
            for mode in MODES:
                a=score_fold([rows[i] for i in fi],[rows[i] for i in ci],[rows[i] for i in te],mode,seed)
                for i,s in zip(te,a): scores[(i,mode)].append(s)
    output=[]
    for i,r in enumerate(rows):
        record={"poem_id":r["pid"],"source_label":r["label"],"family":int(groups[i]),"url":r.get("url") or "https://ganjoor.net/?p="+str(r["pid"])}
        values=[]
        for mode in MODES:
            a=np.array(scores[(i,mode)])
            assert a.shape==(len(SEEDS),len(METHODS))
            for j,m in enumerate(METHODS):
                record[mode+"_"+m]=float(a[:,j].mean())
            record[mode+"_median"]=float(np.median(a.mean(axis=0)))
            values.extend(a.ravel())
        record["consensus"]=float(np.median(values))
        record["stability_min"]=float(min(np.median(scores[(i,m)],axis=1).min() for m in MODES))
        record["stability_max"]=float(max(np.median(scores[(i,m)],axis=1).max() for m in MODES))
        output.append(record)
    output.sort(key=lambda r:(-r["consensus"],str(r["poem_id"])))
    for i,r in enumerate(output,1):r["rank"]=i
    return output

def run(root,out):
    rows,exclusions=candidates(root)
    # Include all collections in family discovery before selecting focal labels.
    g=families(rows)
    out.mkdir(parents=True,exist_ok=True)
    report={"methods":METHODS,"modes":MODES,"seeds":SEEDS,"exclusions":exclusions,"collections":{},"limitations":["Reference collections contain unverified attributions; scores measure atypicality only.","Fold-specific empirical percentiles are not calibrated authorship probabilities or p-values.","Topic, metre, edition and short-text variability remain confounds.","Group splitting controls known textual families, not all possible variants.","Repeated fold assignments may overlap."]}
    for label in ("attar_mokhtarname","khayyam"):
        ids=[i for i,r in enumerate(rows) if r["label"]==label]
        ranked=rank_collection([rows[i] for i in ids],[g[i] for i in ids])
        with (out/(label+"_ranks.csv")).open("w",encoding="utf-8",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(ranked[0]));w.writeheader();w.writerows(ranked)
        report["collections"][label]={"count":len(ranked),"top20":ranked[:20]}
    (out/"anomaly.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(report,ensure_ascii=False,indent=2))

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args();run(a.root,a.out)
