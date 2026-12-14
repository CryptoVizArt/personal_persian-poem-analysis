"""Phase 14: length-aware, family-held-out anomaly screening across seven sources."""
import argparse,json,math
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
from scipy.sparse import hstack
from scipy.stats import spearmanr
from sklearn.feature_extraction import DictVectorizer
from sklearn.preprocessing import normalize
from sklearn.decomposition import TruncatedSVD,PCA
from sklearn.covariance import LedoitWolf
from sklearn.ensemble import IsolationForest
from sklearn.metrics.pairwise import cosine_distances
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score,adjusted_rand_score,roc_auc_score
from src.acquire import normalize as normtext
from src.multidimensional import blocks

SEEDS=(11,42,71)
MODES=("full","masked_endings")
METHODS=("centroid","knn","mahalanobis","isolation")
BLOCKS=("grammar_proxy","semantic_proxy","character")
def prepare(lines,mode):
    if mode=="masked_endings":
        lines=[" ".join(l.split()[:-1]) for l in lines]
    b=blocks({"lines":lines,"metre":None})
    return {k:b[k] for k in BLOCKS}

def fit_vectors(train):
    transforms=[]
    for k in BLOCKS:
        v=DictVectorizer()
        x=v.fit_transform([r[k] for r in train])
        keep=np.asarray((x!=0).sum(axis=0)).ravel()>=2
        if keep.any():transforms.append((k,v,keep))
    if not transforms:raise ValueError("No supported features")
    def transform(data):
        return normalize(hstack([normalize(v.transform([r[k] for r in data])[:,keep]) for k,v,keep in transforms]).tocsr())
    return transform

def percentile(cal,x):
    cal=np.sort(np.asarray(cal),axis=0)
    return np.column_stack([(np.searchsorted(cal[:,j],x[:,j],side="right")+np.searchsorted(cal[:,j],x[:,j],side="left")+1)/(2*(len(cal)+1)) for j in range(x.shape[1])])

def adjust(cal,y,xt,x):
    """Shrink a linear length trend fitted on calibration, not test data."""
    z=np.log1p(np.asarray(xt,float));q=np.log1p(np.asarray(x,float))
    center=z.mean();z=z-center;q=q-center
    slope=z@cal/(z@z+0.1)
    return cal-z[:,None]*slope,y-q[:,None]*slope

def fit_detector(train,cal,lengths,seed):
    transform=fit_vectors(train);x=transform(train);c=transform(cal)
    centroid=np.asarray(x.mean(axis=0))
    svd=TruncatedSVD(n_components=min(24,x.shape[0]-1,x.shape[1]-1),random_state=seed)
    a=svd.fit_transform(x);cov=LedoitWolf().fit(a)
    iso=IsolationForest(n_estimators=80,random_state=seed,n_jobs=1).fit(a)
    k=min(10,len(train))
    def raw(z):
        d=cosine_distances(z,x)
        near=np.partition(d,k-1,axis=1)[:,:k].mean(axis=1)
        a=svd.transform(z)
        return np.column_stack((cosine_distances(z,centroid).ravel(),near,cov.mahalanobis(a),-iso.score_samples(a)))
    baseline=raw(c)
    def score(data,testlength):
        values=raw(transform(data))
        cr,vr=adjust(baseline,values,lengths,testlength)
        spread=np.quantile(cr,.75,axis=0)-np.quantile(cr,.25,axis=0)
        spread=np.where(spread>1e-8,spread,np.maximum(np.std(cr,axis=0),1e-8))
        return percentile(baseline,values),percentile(cr,vr),vr/spread
    return score

def split(rows,seed):
    rng=np.random.default_rng(seed)
    groups=sorted({r["family"] for r in rows});rng.shuffle(groups)
    fm={f:i%5 for i,f in enumerate(groups)}
    for fold in range(5):
        te=[i for i,r in enumerate(rows) if fm[r["family"]]==fold]
        ref={}
        for i,r in enumerate(rows):
            if fm[r["family"]]!=fold and not r["competing_source_family"]:ref.setdefault(r["family"],i)
        ix=np.array(list(ref.values()));rng.shuffle(ix)
        nc=max(8,int(.3*len(ix)));ci=ix[:nc].tolist();tr=ix[nc:].tolist()
        assert len(tr)>=10 and not ({rows[i]["family"] for i in tr+ci}&{rows[i]["family"] for i in te})
        yield tr,ci,te

def variants(lines):
    yield "baseline",0,None,"",lines
    for i,l in enumerate(lines):
        yield "hemistich",i+1,None,l,lines[:i]+lines[i+1:]
        for j,w in enumerate(l.split()):
            a=list(lines);words=l.split();a[i]=" ".join(words[:j]+words[j+1:])
            yield "word",i+1,j+1,w,a

def evaluate(rows):
    lines=[[normtext(l) for l in r["text"]] for r in rows]
    lengths=[sum(len(l.split()) for l in a) for a in lines]
    data={m:[prepare(a,m) for a in lines] for m in MODES}
    records=defaultdict(list);splits=[]
    for seed in SEEDS:
        for tr,ci,te in split(rows,seed):
            splits.append((seed,tr,ci,te))
            for m in MODES:
                score=fit_detector([data[m][i] for i in tr],[data[m][i] for i in ci],[lengths[i] for i in ci],seed)
                raw,adj,_=score([data[m][i] for i in te],[lengths[i] for i in te])
                for j,i in enumerate(te):records[i].append((m,raw[j],adj[j]))
    out=[]
    for i,r in enumerate(rows):
        rr=records[i];assert len(rr)==6
        a=np.vstack([x[2] for x in rr]);b=np.vstack([x[1] for x in rr])
        out.append(dict(key=r["key"],id=r["id"],source=r["source"],family=r["family"],tokens=lengths[i],score=float(np.median(a)),raw=float(np.median(b)),stability_min=float(a.min()),stability_max=float(a.max()),high_fraction=float(np.mean(a>=.9)),detectors=dict(zip(METHODS,a.mean(axis=0).tolist())),modes={m:float(np.median([x[2] for x in rr if x[0]==m])) for m in MODES},old_score=(r.get("anomaly") or {}).get("score")))
    # Explain five top-ranked distinct families per source. Original length
    # remains fixed in the nuisance correction to isolate the feature perturbation.
    selected=[];seen=set()
    for i in sorted(range(len(rows)),key=lambda i:(-out[i]["score"],rows[i]["key"])):
        f=rows[i]["family"]
        if f not in seen:selected.append(i);seen.add(f)
        if len(selected)==5:break
    effects=defaultdict(list)
    vv={i:list(variants(lines[i])) for i in selected}
    for seed,tr,ci,te in splits:
        chosen=[i for i in selected if i in te]
        if not chosen:continue
        for m in MODES:
            score=fit_detector([data[m][i] for i in tr],[data[m][i] for i in ci],[lengths[i] for i in ci],seed)
            for i in chosen:
                vs=vv[i];_,p,z=score([prepare(v[-1],m) for v in vs],[lengths[i]]*len(vs))
                effects[i].append((z[0]-z[1:],p[0]-p[1:]))
    for i in selected:
        z=np.array([e[0] for e in effects[i]]);p=np.array([e[1] for e in effects[i]])
        out[i]["effects"]=sorted([dict(kind=v[0],line=v[1],word=v[2],text=v[3],effect=float(np.median(z[:,j,:])),percentile_change=float(np.median(p[:,j,:])),positive_fraction=float(np.mean(z[:,j,:]>0))) for j,v in enumerate(vv[i][1:])],key=lambda r:-r["effect"])
    return out

def rho(x,y):
    if len(x)<3 or len(set(x))<2 or len(set(y))<2:return None
    r=spearmanr(x,y).statistic
    return float(r) if np.isfinite(r) else None

def diagnostics(rr):
    pair=[r for r in rr if r["old_score"] is not None]
    k=max(1,math.ceil(.1*len(pair)))
    old={r["key"] for r in sorted(pair,key=lambda r:(-r["old_score"],r["key"]))[:k]}
    new={r["key"] for r in sorted(pair,key=lambda r:(-r["score"],r["key"]))[:k]}
    return dict(n=len(rr),old_coverage=len(pair),old_new_spearman=rho([r["old_score"] for r in pair],[r["score"] for r in pair]),top_decile_overlap=len(old&new)/k if pair else None,old_length_rho=rho([r["tokens"] for r in pair],[r["old_score"] for r in pair]),raw_length_rho=rho([r["tokens"] for r in rr],[r["raw"] for r in rr]),adjusted_length_rho=rho([r["tokens"] for r in rr],[r["score"] for r in rr]),explanations=sum("effects" in r for r in rr))

def run(path,out):
    data=json.loads(path.read_text(encoding="utf-8"));rows=data["poems"]
    assert len(rows)==4000 and len({r["key"] for r in rows})==4000
    by=defaultdict(list)
    for r in rows:by[r["source"]].append(r)
    assert len(by)==7
    result=[];metrics={}
    for c,rr in sorted(by.items()):
        a=evaluate(rr);metrics[c]=diagnostics(a);result+=a
        print(json.dumps({"source":c,**metrics[c]},ensure_ascii=False),flush=True)
    # Descriptive global map, not a held-out classifier or natural cluster proof.
    prepared=[prepare([normtext(l) for l in r["text"]],"full") for r in rows]
    x=fit_vectors(prepared)(prepared)
    svd=TruncatedSVD(n_components=30,random_state=42);a=svd.fit_transform(x)
    a=a-a.mean(axis=0)
    km=KMeans(n_clusters=7,n_init=20,random_state=42).fit(a)
    pca=PCA(n_components=2).fit(a);xy=pca.transform(a)
    ix={r["key"]:r for r in result}
    for r,z,k in zip(rows,xy,km.labels_):ix[r["key"]]["map"]=[float(z[0]),float(z[1]),int(k)]
    h=defaultdict(list);labels=defaultdict(set)
    for r in rows:
        if r["source"]=="khayyam":
            labels[r["family"]].update(r["historical"]);h[r["family"]].append(ix[r["key"]]["score"])
    pos=[float(np.median(v)) for f,v in h.items() if labels[f]=={"mohtamal"}]
    neg=[float(np.median(v)) for f,v in h.items() if labels[f]=={"asil"}]
    historical=dict(asil_n=len(neg),mohtamal_n=len(pos),auc_higher_anomaly_for_possible=float(roc_auc_score([1]*len(pos)+[0]*len(neg),pos+neg)) if pos and neg else None)
    report=dict(coverage=len(result),collections=metrics,map=dict(k=7,svd_variance=float(svd.explained_variance_ratio_.sum()),pca_variance_2d=float(pca.explained_variance_ratio_.sum()),silhouette=float(silhouette_score(a,km.labels_,sample_size=min(2000,len(a)),random_state=42)),source_ari=float(adjusted_rand_score([r["source"] for r in rows],km.labels_))),historical=historical,limitations=["Within-source anomaly percentiles are not probabilities or p-values. Calibration residuals are fitted and ranked on the same calibration subset; finite-sample calibration is approximate.","Length adjustment controls a shrunk linear association with log token count, not all topic, metre or edition effects.","Equal L2 block norms for nonempty blocks; sparse support and block overlap still matter.","Family representatives exclude known competing-source families from reference pools; all poems scored.","Global fixed-k map is exploratory; PCA variance refers to centered SVD space.","Deletion sensitivity uses original length in correction but changes linguistic context; effects are not additive.","Historical possible is not rejected; benchmark reused."])
    out.mkdir(parents=True,exist_ok=True)
    (out/"phase14-data.json").write_text(json.dumps(dict(metrics=report,poems=result),ensure_ascii=False,allow_nan=False,separators=(",",":")),encoding="utf-8")
    print(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("atlas",type=Path);p.add_argument("out",type=Path);a=p.parse_args();run(a.atlas,a.out)
