"""Phase 8: group-held-out reference similarity; not authorship probabilities."""
import argparse,json
from pathlib import Path
from collections import defaultdict
import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.preprocessing import normalize,StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score,roc_auc_score
from sklearn.metrics.pairwise import cosine_similarity
from src.fingerprint import candidates,features
from src.robust import families
from src.hafez_anomaly import load
from src.historical_validation import label

def vector(r,mode):
    lines=r["lines"]
    if mode=="masked":lines=[" ".join(x.split()[:-1]) for x in lines]
    d=features(lines,"function" if mode=="function" else "combined")
    # Absolute token count is a confound, not a stylistic fingerprint.
    d.pop("shape:tokens",None)
    return d

def run(root,out):
    rows,_=candidates(root);g=families(rows);by=load(root)
    historical=defaultdict(set)
    for pid,v in by.items():
        k=label(v[0]["source_url"])
        if k:
            # recover labels discarded by exact deduplication
            sig=tuple(sorted(x["text_normalized"] for x in v))
            historical[sig].add(k)
    hist=defaultdict(set)
    for r,f in zip(rows,g):
        if r["label"]=="khayyam":
            hist[f].update(historical[tuple(sorted(r["lines"]))])
    classes=["attar_mokhtarname","hafez","khayyam"]
    # One representative per family and source; exclude cross-label families.
    famlabels=defaultdict(set)
    for r,f in zip(rows,g):famlabels[f].add(r["label"])
    refs=defaultdict(list);seen=set()
    for i,(r,f) in enumerate(zip(rows,g)):
        if len(famlabels[f])>1 or (f,r["label"]) in seen:continue
        if r["label"]=="khayyam" and hist[f]!={"asil"}:continue
        refs[r["label"]].append(i);seen.add((f,r["label"]))
    if min(map(len,[refs[c] for c in classes]))<8:raise ValueError("Insufficient reference families")
    # All candidates predicted by fold models that exclude their family.
    # Balanced references sampled separately per fold and repetition.
    unique=sorted(set(g));results={};rng_seeds=[11,42,71]
    for mode in ["function","combined","masked"]:
        predictions=defaultdict(list)
        for seed in rng_seeds:
            rng=np.random.default_rng(seed);folds={}
            # Spread reference families for each label across folds.
            for c in classes:
                ids=rng.permutation([g[i] for i in refs[c]])
                for j,f in enumerate(ids):folds[int(f)]=j%5
            for f in unique:
                if f not in folds:folds[f]=int(rng.integers(5))
            for fold in range(5):
                pools=[[i for i in refs[c] if folds[g[i]]!=fold] for c in classes]
                size=min(map(len,pools))
                train=[int(i) for p in pools for i in rng.choice(p,size,replace=False)]
                test=[i for i,f in enumerate(g) if folds[f]==fold]
                assert not set(g[i] for i in train)&set(g[i] for i in test)
                v=DictVectorizer();x=v.fit_transform([vector(rows[i],mode) for i in train]);z=v.transform([vector(rows[i],mode) for i in test])
                keep=np.asarray((x!=0).sum(axis=0)).ravel()>=2
                x=x[:,keep];z=z[:,keep]
                y=np.array([rows[i]["label"] for i in train])
                scale=StandardScaler(with_mean=False).fit(x)
                model=LogisticRegression(C=.1,max_iter=2000).fit(scale.transform(x),y)
                logits=model.decision_function(scale.transform(z))
                xn=normalize(x);zn=normalize(z)
                cent=np.vstack([np.asarray(xn[y==c].mean(axis=0)).ravel() for c in classes])
                cos=cosine_similarity(zn,cent)
                # Burrows-style standardized mean absolute distance on function words.
                fw=np.array([s.startswith("fw:") for s in v.get_feature_names_out()[keep]])
                xf=x[:,fw].toarray();zf=z[:,fw].toarray()
                sd=xf.std(axis=0);sd=np.where(sd>1e-9,sd,1)
                delta=np.column_stack([np.mean(np.abs((zf-xf[y==c].mean(axis=0))/sd),axis=1) for c in classes]) if fw.any() else np.zeros_like(cos)
                for j,i in enumerate(test):predictions[i].append([cos[j].tolist(),logits[j].tolist(),delta[j].tolist()])
        entries=[]
        for i,r in enumerate(rows):
            a=np.mean(predictions[i],axis=0)
            entries.append(dict(id=r["pid"],family=g[i],source=r["label"],historical=sorted(hist[g[i]]) if r["label"]=="khayyam" else [],cosine=dict(zip(classes,a[0].tolist())),logit=dict(zip(classes,a[1].tolist())),delta=dict(zip(classes,a[2].tolist()))))
        refidx=[i for c in classes for i in refs[c]]
        metrics={}
        for method in ["cosine","logit","delta"]:
            pred=[(min if method=="delta" else max)(classes,key=lambda c:entries[i][method][c]) for i in refidx]
            metrics[method]={"reference_balanced_accuracy":float(balanced_accuracy_score([rows[i]["label"] for i in refidx],pred))}
            # compare Khayyam family affinities against scholarly categories
            vals=defaultdict(list)
            for e in entries:
                if e["source"]=="khayyam" and e["historical"] in [["asil"],["mohtamal"]]:
                    vals[e["family"]].append(e[method]["khayyam"]*(-1 if method=="delta" else 1))
            a=[];b=[]
            for f,s in vals.items():
                (a if hist[f]=={"asil"} else b).append(float(np.median(s)))
            if a and b:metrics[method].update(asil_n=len(a),mohtamal_n=len(b),historical_auc_higher_affinity_for_asil=float(roc_auc_score([1]*len(a)+[0]*len(b),a+b)))
        results[mode]={"metrics":metrics,"predictions":entries}
    report={"reference_counts":{c:len(refs[c]) for c in classes},"classes":classes,"results":results,"limitations":["Only Khayyam references have historical high-confidence labels; Attar and Hafez are provisional source labels.","Possible is not rejected. Historical AUC is exploratory, not an independent negative-class test.","Reference families are held out across all candidate predictions. Balanced training, unequal evaluation counts.","Cosine, logits and Delta are not authorship probabilities. No topic or metre matching yet; ending masking and removal of absolute token count are partial controls.","Different modes are not selected using historical test results."] }
    out.mkdir(parents=True,exist_ok=True);(out/"reference-attribution.json").write_text(json.dumps(report,ensure_ascii=False),encoding="utf-8")
    print(json.dumps({"reference_counts":report["reference_counts"],"metrics":{k:v["metrics"] for k,v in results.items()}},indent=2))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);p.add_argument("out",type=Path);a=p.parse_args();run(a.root,a.out)
