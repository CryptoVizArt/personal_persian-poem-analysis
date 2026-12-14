"""Phase 12: seven-source comparison, with a historically anchored Khayyam arm."""
import argparse,json
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction import DictVectorizer
from sklearn.preprocessing import normalize
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score,confusion_matrix,roc_auc_score
from sklearn.metrics.pairwise import cosine_similarity
from src.corpus_expansion import read,signature
from src.robust import families
from src.multidimensional import blocks

SEEDS=(11,42,71)
MODES={"content_words":("semantic_proxy",),"text_blocks":("lexical","grammar_proxy","character")}
def prepare(old,new):
    raw=read(old)+read(new)
    by=defaultdict(list)
    for r in raw:by[signature(r)].append(r)
    rows=[];hist_by_pid={}
    for sig,rr in sorted(by.items()):
        # Preserve one representative per source, including competing attributions.
        for c in sorted({r["source"] for r in rr}):
            group=[r for r in rr if r["source"]==c]
            r=min(group,key=lambda q:q["id"])
            rows.append(dict(label=c,pid=r["id"],lines=r["lines"],metre=r["metre"],url=r["url"]))
            hist_by_pid[(c,r["id"])]=set(x["historical"] for x in group if x["historical"])
    g=np.asarray(families(rows));labs=defaultdict(set);hist=defaultdict(set)
    for i,r in enumerate(rows):
        f=int(g[i]);labs[f].add(r["label"])
        if r["label"]=="khayyam":hist[f].update(hist_by_pid[(r["label"],r["pid"])])
    return rows,g,labs,hist

def matrices(prepared,tr,te,chosen):
    x=[];z=[]
    for block in chosen:
        v=DictVectorizer();a=v.fit_transform([prepared[i][block] for i in tr]);b=v.transform([prepared[i][block] for i in te])
        keep=np.asarray((a!=0).sum(axis=0)).ravel()>=2
        if keep.any():
            x.append(normalize(a[:,keep]));z.append(normalize(b[:,keep]))
    if not x:raise ValueError("No supported feature blocks")
    return normalize(hstack(x).tocsr()),normalize(hstack(z).tocsr())

def run(old,new,out):
    rows,g,labs,hist=prepare(old,new)
    y=np.asarray([r["label"] for r in rows]);classes=sorted(set(y));assert len(classes)==7
    prepared=[blocks(r) for r in rows]
    refs=defaultdict(list);seen=set()
    for i,c in enumerate(y):
        f=int(g[i])
        if len(labs[f])!=1 or f in seen:continue
        seen.add(f);refs[c].append(i)
    anchored={c:[i for i in refs[c] if c!="khayyam" or hist[int(g[i])]=={"asil"}] for c in classes}
    assert min(len(anchored[c]) for c in classes)>=8
    # Fixed evaluation reference subset for both arms; all family predictions retained.
    common=[i for c in classes for i in anchored[c]]
    # Reference folds fixed across arms/modes. Authentic Khayyam families stratified separately.
    splits=[]
    for seed in SEEDS:
        rng=np.random.default_rng(seed);fmap={}
        for c in classes:
            groups=[g[i] for i in anchored[c]]
            for j,f in enumerate(rng.permutation(groups)):fmap[int(f)]=j%5
        for f in sorted(set(g)):
            if int(f) not in fmap:fmap[int(f)]=int(rng.integers(5))
        for fold in range(5):
            te=[i for i,f in enumerate(g) if fmap[int(f)]==fold]
            splits.append((seed,fold,fmap,te))
    report={"classes":classes,"raw_four_line_records":len(read(old))+len(read(new)),"deduplicated_source_records":len(rows),"families":len(labs),"cross_source_families":sum(len(s)>1 for s in labs.values()),"reference_counts":{c:len(refs[c]) for c in classes},"anchored_reference_counts":{c:len(anchored[c]) for c in classes},"models":{}}
    outputs={}
    for arm,pool in (("source_labels",refs),("khayyam_anchored",anchored)):
        for mode,chosen in MODES.items():
            scores=defaultdict(list);cosines=defaultdict(list);similarities=[];sizes=[]
            for seed,fold,fmap,te in splits:
                rng=np.random.default_rng(seed*100+fold)
                eligible=[[i for i in pool[c] if fmap[int(g[i])]!=fold] for c in classes]
                n=min(map(len,eligible));sizes.append(n)
                tr=[int(i) for p in eligible for i in rng.choice(p,n,replace=False)]
                assert not set(g[tr])&set(g[te])
                x,z=matrices(prepared,tr,te,chosen)
                m=LogisticRegression(C=10,max_iter=2000).fit(x,y[tr])
                a=m.decision_function(z)[:,[list(m.classes_).index(c) for c in classes]]
                cent=np.vstack([np.asarray(x[y[tr]==c].mean(axis=0)).ravel() for c in classes])
                cs=cosine_similarity(z,cent);similarities.append(cosine_similarity(cent))
                for j,i in enumerate(te):scores[i].append(a[j]);cosines[i].append(cs[j])
            a=np.vstack([np.mean(scores[i],axis=0) for i in range(len(rows))]);cs=np.vstack([np.mean(cosines[i],axis=0) for i in range(len(rows))])
            pred=np.asarray(classes)[np.argmax(a,axis=1)]
            pair=np.eye(len(classes))
            for j,c in enumerate(classes):
                for k,d in enumerate(classes):
                    if k<=j:continue
                    ii=[i for i in common if y[i] in (c,d)]
                    p=np.where(a[ii,j]>=a[ii,k],c,d)
                    pair[j,k]=pair[k,j]=balanced_accuracy_score(y[ii],p)
            ki=classes.index("khayyam");hs=defaultdict(list)
            for i,r in enumerate(rows):
                f=int(g[i])
                if r["label"]=="khayyam" and hist[f] in ({"asil"},{"mohtamal"}):
                    hs[f].append(float(a[i,ki]))
            pos=[np.median(s) for f,s in hs.items() if hist[f]=={"asil"}];neg=[np.median(s) for f,s in hs.items() if hist[f]=={"mohtamal"}]
            key=arm+"__"+mode
            report["models"][key]={"train_per_class_min":min(sizes),"train_per_class_max":max(sizes),"common_reference_balanced_accuracy":float(balanced_accuracy_score(y[common],pred[common])),"common_reference_confusion":confusion_matrix(y[common],pred[common],labels=classes,normalize="true").tolist(),"pairwise_preference_accuracy":pair.tolist(),"mean_training_centroid_cosine":np.mean(similarities,axis=0).tolist(),"historical_auc":float(roc_auc_score([1]*len(pos)+[0]*len(neg),pos+neg)) if pos and neg else None,"asil_n":len(pos),"mohtamal_n":len(neg)}
            outputs[key]=[dict(id=r["pid"],source=r["label"],url=r["url"],family=int(g[i]),competing_source_family=len(labs[int(g[i])])>1,historical=sorted(hist[int(g[i])]) if r["label"]=="khayyam" else [],logits=dict(zip(classes,a[i].tolist())),cosine=dict(zip(classes,cs[i].tolist())),closest_source=str(pred[i])) for i,r in enumerate(rows)]
    report["limitations"]=["Provisional source labels are not authenticated authorship; only Khayyam anchor uses historical classifications.","Common evaluation families are held out from training, but historical benchmark reused from phases 8–10; not independent external validation.","Possible is not rejected; no new gold negatives.","Pairwise matrix measures preference between two logits of a seven-class model, not separately trained binary classifiers.","Centroid similarities are averages of training-fold matrices, descriptive not inferential.","Balanced training sizes differ between arms; differences are not isolated causal effects of historical anchoring.","Text blocks L2 normalized individually and jointly; no metre metadata or absolute length, but topic and genre remain confounds.","Cosines and logits are not calibrated authorship probabilities. Cross-source families excluded from training but scored for review."]
    out.mkdir(parents=True,exist_ok=True)
    (out/"metrics.json").write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding="utf-8")
    (out/"predictions.json").write_text(json.dumps(outputs,ensure_ascii=False),encoding="utf-8")
    print(json.dumps(report,indent=2,ensure_ascii=False))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("old",type=Path);p.add_argument("new",type=Path);p.add_argument("out",type=Path);a=p.parse_args();run(a.old,a.new,a.out)
