"""Exploratory four-line stylometry; source labels are not authenticated authors."""
import argparse, csv, hashlib, json, random, re
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.feature_extraction import DictVectorizer
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FUNCTION_WORDS = "از به در که و را تا بر با اگر چون گر این آن نه هم هر چه یا من تو او ما شما ایشان اندر است بود باشد نیست".split()
SEED=42

def candidates(root):
    groups=defaultdict(list)
    for path in sorted(root.glob("*.jsonl")):
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                r=json.loads(line)
                groups[(path.stem,r["poem_id"])].append(r)
    families=defaultdict(list)
    for (label,pid),rows in groups.items():
        rows.sort(key=lambda r:r["verse_order"])
        if len(rows)!=4 or [r["position"] for r in rows]!=["Right","Left","Right","Left"]: continue
        lines=[r["text_normalized"] for r in rows]
        if not all(lines): continue
        # Order-insensitive exact hemistich family; near variants not resolved.
        sig=hashlib.sha256(json.dumps(sorted(lines),ensure_ascii=False).encode()).hexdigest()
        families[sig].append(dict(label=label,pid=pid,lines=lines,family=sig,metre=rows[0].get("metre"),url=rows[0].get("source_url")))
    clean=[]; ambiguous=0; duplicates=0
    for family,items in sorted(families.items()):
        if len({i["label"] for i in items})>1:
            ambiguous+=len(items); continue
        clean.append(sorted(items,key=lambda i:i["pid"])[0])
        duplicates+=len(items)-1
    return clean,dict(cross_label_records_excluded=ambiguous,within_label_duplicates_removed=duplicates)

def features(lines,mode):
    words=[w for l in lines for w in l.split()]
    n=max(len(words),1); c=Counter(words)
    d={f"fw:{w}":c[w]/n for w in FUNCTION_WORDS}
    if mode=="function": return d
    d.update({"shape:mean_word_chars":sum(map(len,words))/n,"shape:tokens":len(words),"shape:types_ratio":len(c)/n})
    grams=Counter()
    for line in lines:
        for k in (2,3):
            s="^"+line+"$"
            grams.update(f"char{k}:{s[i:i+k]}" for i in range(len(s)-k+1))
    total=sum(grams.values()) or 1
    d.update({k:v/total for k,v in grams.items()})
    return d

def transform(train,test,mode):
    v=DictVectorizer(sparse=True)
    x=v.fit_transform([features(i["lines"],mode) for i in train])
    t=v.transform([features(i["lines"],mode) for i in test])
    keep=np.asarray((x!=0).sum(axis=0)).ravel()>=3
    if not keep.any(): raise ValueError("No supported features")
    # Dense conversion only after frequency filter; modest pilot size.
    x=x[:,keep].toarray(); t=t[:,keep].toarray()
    s=StandardScaler().fit(x)
    return s.transform(x),s.transform(t),np.asarray(v.get_feature_names_out())[keep]

def run(root,out):
    out.mkdir(parents=True,exist_ok=True)
    rows,exclusions=candidates(root)
    by=defaultdict(list)
    for r in rows: by[r["label"]].append(r)
    counts={k:len(v) for k,v in by.items()}
    if len(by)!=3 or min(counts.values())<10: raise ValueError("Insufficient samples")
    size=min(counts.values()); rng=random.Random(SEED)
    balanced=[r for k,v in sorted(by.items()) for r in rng.sample(v,size)]
    labels=np.array([r["label"] for r in balanced]); classes=sorted(by)
    result={"candidate_counts_after_dedup":counts,"exclusions":exclusions,"balanced_per_label":size,"seed":SEED,"models":{},"limitations":["Four-line paired records are not verified rubaiyat.","Source labels are not historical truth.","Exact family dedup does not resolve near variants or shared hemistichs.","Single balanced sample; no external validation.","Character features may reflect vocabulary, topic or editorial differences."]}
    for mode in ("function","combined"):
        predictions=np.empty(len(labels),dtype=object)
        fold_scores=[]
        for tr,te in StratifiedKFold(5,shuffle=True,random_state=SEED).split(balanced,labels):
            x,t,_=transform([balanced[i] for i in tr],[balanced[i] for i in te],mode)
            model=LogisticRegression(max_iter=2000,random_state=SEED).fit(x,labels[tr])
            pred=model.predict(t); predictions[te]=pred
            fold_scores.append(float(balanced_accuracy_score(labels[te],pred)))
        x,_,names=transform(balanced,balanced,mode)
        pca=PCA(n_components=2,random_state=SEED).fit(x); coords=pca.transform(x)
        # Descriptive clustering only; not an independent validation.
        clusters=KMeans(n_clusters=3,n_init=20,random_state=SEED).fit_predict(x)
        result["models"][mode]={"feature_count":len(names),"fold_balanced_accuracy":fold_scores,"balanced_accuracy":float(balanced_accuracy_score(labels,predictions)),"confusion_matrix":confusion_matrix(labels,predictions,labels=classes).tolist(),"class_order":classes,"pca_explained_variance_ratio":pca.explained_variance_ratio_.tolist(),"kmeans_adjusted_rand_index":float(adjusted_rand_score(labels,clusters))}
        with (out/f"pca_{mode}.csv").open("w",encoding="utf-8",newline="") as fh:
            w=csv.writer(fh); w.writerow(["poem_id","source_label","pc1","pc2","cluster"])
            for r,xy,k in zip(balanced,coords,clusters): w.writerow([r["pid"],r["label"],*xy,int(k)])
        fig,ax=plt.subplots(figsize=(8,6))
        for label in classes:
            mask=labels==label; ax.scatter(coords[mask,0],coords[mask,1],s=15,alpha=.65,label=label)
        ax.set(xlabel=f"PC1 ({pca.explained_variance_ratio_[0]:.1%})",ylabel=f"PC2 ({pca.explained_variance_ratio_[1]:.1%})",title=f"Exploratory source-label PCA: {mode}")
        ax.legend(); fig.tight_layout(); fig.savefig(out/f"pca_{mode}.png",dpi=160); plt.close(fig)
    (out/"fingerprint.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("root",type=Path); p.add_argument("out",type=Path)
    a=p.parse_args(); run(a.root,a.out)
