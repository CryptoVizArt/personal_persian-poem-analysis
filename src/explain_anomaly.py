"""Cross-fitted perturbation analysis: sensitivity, not causal authorship evidence."""
import argparse,json
from pathlib import Path
from collections import defaultdict
import numpy as np
from sklearn.model_selection import GroupKFold,GroupShuffleSplit
from sklearn.feature_extraction import DictVectorizer
from sklearn.preprocessing import normalize
from sklearn.decomposition import TruncatedSVD
from sklearn.covariance import LedoitWolf
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.metrics.pairwise import cosine_distances
from src.fingerprint import candidates
from src.robust import families,feature_map
from src.anomaly import METHODS,MODES,SEEDS,percentile
from src.hafez_anomaly import load

def variants(lines):
    yield ("baseline",None,None,lines)
    for i,line in enumerate(lines):
        # Preserve other hemistich boundaries; deletion is a sensitivity test.
        yield ("hemistich",i,None,lines[:i]+lines[i+1:])
        words=line.split()
        for j,w in enumerate(words):
            copy=list(lines);copy[i]=" ".join(words[:j]+words[j+1:])
            yield ("word",i,j,copy)

def fit_model(train,cal,mode,seed):
    v=DictVectorizer()
    x=v.fit_transform([feature_map(r,mode) for r in train])
    keep=np.asarray((x!=0).sum(axis=0)).ravel()>=3
    def transform(rows):
        return normalize(v.transform([feature_map(r,mode) for r in rows])[:,keep])
    x=normalize(x[:,keep]);c=transform(cal)
    centroid=np.asarray(x.mean(axis=0))
    k=min(30,x.shape[0]-1,x.shape[1]-1)
    svd=TruncatedSVD(n_components=k,random_state=seed)
    a=svd.fit_transform(x)
    cov=LedoitWolf().fit(a)
    iso=IsolationForest(n_estimators=100,random_state=seed,n_jobs=1).fit(a)
    lof=LocalOutlierFactor(n_neighbors=min(20,len(a)-1),novelty=True).fit(a)
    def raw(z):
        b=svd.transform(z)
        return np.column_stack([cosine_distances(z,centroid).ravel(),cov.mahalanobis(b),-iso.score_samples(b),-lof.score_samples(b)])
    calibration=raw(c)
    # Raw scores standardized against held-out calibration spread to avoid
    # saturation when baseline and perturbed scores both exceed the maximum.
    med=np.median(calibration,axis=0)
    spread=np.quantile(calibration,.75,axis=0)-np.quantile(calibration,.25,axis=0)
    spread=np.where(spread>1e-10,spread,np.maximum(np.std(calibration,axis=0),1e-10))
    def score(rows):
        values=raw(transform(rows))
        return (values-med)/spread,np.column_stack([percentile(calibration[:,j],values[:,j]) for j in range(4)])
    return score

def explain(rows,groups,targets):
    groups=np.asarray(groups);out=defaultdict(list);base=defaultdict(list)
    for seed in SEEDS:
        rng=np.random.default_rng(seed)
        mapping=dict(zip(np.unique(groups),rng.permutation(len(np.unique(groups)))))
        shuffled=np.array([mapping[g] for g in groups])
        for tr,te in GroupKFold(5).split(rows,groups=shuffled):
            chosen=[i for i in te if rows[i]["pid"] in targets]
            if not chosen:continue
            fit,cal=next(GroupShuffleSplit(n_splits=1,test_size=.25,random_state=seed).split(tr,groups=groups[tr]))
            fi,ci=tr[fit],tr[cal]
            assert not(set(groups[fi])&set(groups[ci]) or set(groups[fi])&set(groups[te]) or set(groups[ci])&set(groups[te]))
            for mode in MODES:
                score=fit_model([rows[i] for i in fi],[rows[i] for i in ci],mode,seed)
                for i in chosen:
                    r=rows[i];pid=r["pid"];vs=list(variants(r["lines"]))
                    z,p=score([dict(r,lines=x[3]) for x in vs])
                    base[pid].extend(p[0].tolist())
                    for j,(kind,line,word,_) in enumerate(vs[1:],1):
                        out[(pid,kind,line,word)].append((z[0]-z[j],p[0]-p[j]))
    result=[]
    for r in rows:
        pid=r["pid"]
        if pid not in targets:continue
        effects=[]
        for (p,kind,i,j),vals in out.items():
            if p!=pid:continue
            z=np.asarray([v[0] for v in vals]);d=np.asarray([v[1] for v in vals])
            effects.append(dict(kind=kind,line=i+1,word=None if j is None else j+1,text=r["lines"][i] if j is None else r["lines"][i].split()[j],effect=float(np.median(z)),percentile_change=float(np.median(d)),positive_fraction=float(np.mean(z>0)),detector_effects=dict(zip(METHODS,np.median(z,axis=0).tolist()))))
        effects.sort(key=lambda x:-x["effect"])
        result.append(dict(poem_id=pid,url=r["url"],lines=r["lines"],baseline=float(np.median(base[pid])),effects=effects))
    return result

def run(root,baseline,out):
    data=json.loads(baseline.read_text(encoding="utf-8"))
    rows,_=candidates(root);g=families(rows)
    report={"collections":{},"limitations":["Deletion changes length and linguistic context; effects are model sensitivities, not causal contributions or evidence of inauthenticity.","Positive effect means deletion reduces anomaly in standardized calibration units; negative means it increases anomaly.","Effects are not additive. Word units are whitespace tokens, not morphological units.","Grouped reference split excludes the target and known shared-text family.","Full and masked modes are both included; masked mode can shift the ending after deletion.","Topic, metre and editions remain uncontrolled."]}
    for label in ("attar_mokhtarname","khayyam"):
        ids=[i for i,r in enumerate(rows) if r["label"]==label]
        targets={r["poem_id"] for r in data["collections"][label]["top20"]}
        report["collections"][label]=explain([rows[i] for i in ids],[g[i] for i in ids],targets)
    # Hafez ghazals and four-line candidates have separate reference populations.
    if "hafez_ghazal" in data["collections"]:
        ids=[i for i,r in enumerate(rows) if r["label"]=="hafez"]
        report["collections"]["hafez_four"]=explain([rows[i] for i in ids],[g[i] for i in ids],{r["poem_id"] for r in data["collections"]["hafez_four"]["top20"]})
        gh=[];seen=set()
        for pid,v in load(root).items():
            if not v[0]["source_url"].startswith("https://ganjoor.net/hafez/ghazal/"):continue
            if len(v)<6 or len(v)%2 or any(x["position"]!=("Right" if i%2==0 else "Left") for i,x in enumerate(v)):continue
            lines=[x["text_normalized"] for x in v];sig=tuple(sorted(lines))
            if sig in seen or not all(lines):continue
            seen.add(sig);gh.append(dict(pid=pid,label="hafez_ghazal",lines=lines,url=v[0]["source_url"]))
        report["collections"]["hafez_ghazal"]=explain(gh,families(gh),{r["poem_id"] for r in data["collections"]["hafez_ghazal"]["top20"]})
    out.mkdir(parents=True,exist_ok=True)
    (out/"explanations.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({k:len(v) for k,v in report["collections"].items()}))
    for k,v in report["collections"].items():
        for r in v:
            print(json.dumps({"collection":k,"id":r["poem_id"],"baseline":r["baseline"],"top_effects":r["effects"][:3]},ensure_ascii=False))

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);p.add_argument("baseline",type=Path);p.add_argument("out",type=Path);a=p.parse_args();run(a.root,a.baseline,a.out)
