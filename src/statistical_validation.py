"""Phase 10: nested family-held-out selection and descriptive sensitivity.
No independent historical dataset is available. Conditional bootstrap is not a refit CI.
"""
import argparse,json
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy.stats import rankdata
from sklearn.feature_extraction import DictVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from src.multidimensional import blocks,vector,BLOCKS,CLASSES
from src.fingerprint import candidates
from src.robust import families
from src.hafez_anomaly import load
from src.historical_validation import label

CONFIGS={b:(b,) for b in BLOCKS}
CONFIGS["all"]=BLOCKS
CONFIGS.update({"without_"+b:tuple(k for k in BLOCKS if k!=b) for b in BLOCKS})
CONFIGS["lexical_character"]=("lexical","character")
CONFIGS["text_only"]=("lexical","grammar_proxy","semantic_proxy","character")

def auc(y,s):
    return float(roc_auc_score(y,s))

def evaluate(y,s,seed=42):
    rng=np.random.default_rng(seed);y=np.asarray(y);s=np.asarray(s)
    pos=s[y==1];neg=s[y==0]
    boot=[auc(np.r_[np.ones(len(pos)),np.zeros(len(neg))],np.r_[rng.choice(pos,len(pos)),rng.choice(neg,len(neg))]) for _ in range(2000)]
    return {"auc":auc(y,s),"conditional_bootstrap_95":np.quantile(boot,[.025,.975]).tolist()}

def run(root,prior,out):
    rows,_=candidates(root);g=np.asarray(families(rows));by=load(root)
    historical=defaultdict(set)
    for pid,v in by.items():
        k=label(v[0]["source_url"])
        if k:historical[tuple(sorted(x["text_normalized"] for x in v))].add(k)
    hist=defaultdict(set);famlabels=defaultdict(set);members=defaultdict(list)
    for i,(r,f) in enumerate(zip(rows,g)):
        f=int(f);famlabels[f].add(r["label"]);members[f].append(i)
        if r["label"]=="khayyam":hist[f].update(historical[tuple(sorted(r["lines"]))])
    ids=sorted(f for f in members if hist[f] in ({"asil"},{"mohtamal"}))
    y=np.array([int(hist[f]=={"asil"}) for f in ids])
    # Reproduce phase 9 scores from frozen output, no retraining.
    predictions=json.loads(prior.read_text(encoding="utf-8"))
    names=list(predictions);matrix=[]
    khids={r["pid"] for r in rows if r["label"]=="khayyam"}
    for name in names:
        d=defaultdict(list)
        for p in predictions[name]:
            if p["id"] in khids:d[int(p["family"])].append(p["scores"]["khayyam"])
        matrix.append([np.median(d[f]) for f in ids])
    matrix=np.asarray(matrix).T
    assert np.isfinite(matrix).all()
    fixed={name:evaluate(y,matrix[:,j]) for j,name in enumerate(names)}
    # Descriptive covariate checks; no claim that metadata is independently verified.
    length=[];metre=[]
    for f in ids:
        rr=[rows[i] for i in members[f] if rows[i]["label"]=="khayyam"]
        length.append(float(np.median([sum(len(s.split()) for s in r["lines"]) for r in rr])))
        metre.append(str(rr[0].get("metre") or "unknown"))
    from scipy.stats import spearmanr
    for j,name in enumerate(names):
        rho=spearmanr(length,matrix[:,j]).statistic
        fixed[name]["length_spearman"]=float(rho) if np.isfinite(rho) else None
    # Full nested selection: each outer test family excluded from all inner fits and selection.
    refs=defaultdict(list);seen=set()
    for i,(r,f) in enumerate(zip(rows,g)):
        f=int(f);c=r["label"]
        if len(famlabels[f])!=1 or (f,c) in seen or (c=="khayyam" and hist[f]!={"asil"}):continue
        refs[c].append(i);seen.add((f,c))
    prepared=[blocks(r) for r in rows]; source=np.array([r["label"] for r in rows])
    def fit_scores(chosen,train_f,test_f,seed):
        rng=np.random.default_rng(seed)
        pools=[[i for i in refs[c] if int(g[i]) not in test_f and (c!="khayyam" or int(g[i]) in train_f)] for c in CLASSES]
        n=min(map(len,pools))
        if n<3:raise ValueError("Insufficient reference training families")
        tr=[int(i) for p in pools for i in rng.choice(p,n,replace=False)]
        te=[i for f in sorted(test_f) for i in members[f] if rows[i]["label"]=="khayyam"]
        assert not set(g[tr])&set(g[te])
        v=DictVectorizer();x=v.fit_transform([vector(prepared[i],chosen) for i in tr]);z=v.transform([vector(prepared[i],chosen) for i in te])
        keep=np.asarray((x!=0).sum(axis=0)).ravel()>=2
        if not keep.any():return {f:0. for f in test_f}
        x=x[:,keep];z=z[:,keep];scale=StandardScaler(with_mean=False).fit(x)
        m=LogisticRegression(C=.1,max_iter=2000).fit(scale.transform(x),source[tr])
        s=m.decision_function(scale.transform(z))[:,list(m.classes_).index("khayyam")]
        d=defaultdict(list)
        for i,t in zip(te,s):d[int(g[i])].append(float(t))
        return {f:float(np.median(d[f])) for f in test_f}
    nested=[];selections=[]
    for seed in (11,42,71):
        scores={}
        for fold,(tr,te) in enumerate(StratifiedKFold(5,shuffle=True,random_state=seed).split(ids,y)):
            outer_train={ids[i] for i in tr};outer_test={ids[i] for i in te}
            inner_ids=[ids[i] for i in tr];inner_y=y[tr];inner_scores=defaultdict(dict)
            for j,(it,iv) in enumerate(StratifiedKFold(4,shuffle=True,random_state=seed+fold).split(inner_ids,inner_y)):
                a={inner_ids[i] for i in it};b={inner_ids[i] for i in iv}
                # Outer test must be excluded even from provisional non-Khayyam reference pools.
                for name,chosen in CONFIGS.items():
                    # Cross-source historical families cannot be reference families by construction.
                    inner_scores[name].update(fit_scores(chosen,a,b,seed*100+fold*10+j))
            ranking={name:auc(inner_y,[s[f] for f in inner_ids]) for name,s in inner_scores.items()}
            best=max(sorted(ranking),key=ranking.get)
            scores.update(fit_scores(CONFIGS[best],outer_train,outer_test,seed*100+fold))
            selections.append({"seed":seed,"fold":fold,"selected":best,"inner_auc":ranking[best]})
        nested.append([scores[f] for f in ids])
    nested=np.asarray(nested)
    result={"family_counts":{"asil":int(y.sum()),"mohtamal":int(len(y)-y.sum())},"fixed_phase9":fixed,
            "nested_selection":{"repeat_auc":[auc(y,s) for s in nested],"mean_score":evaluate(y,nested.mean(axis=0)),"selections":selections},
            "metre_by_label":{str(k):{m:sum(1 for i,t in enumerate(metre) if y[i]==k and t==m) for m in sorted(set(metre))} for k in (0,1)},
            "limitations":["Phase 9 scores depend on historical labels through reference training. Shuffling frozen scores would not be a valid null test. Full pipeline permutation is deferred.","Bootstrap intervals condition on fitted predictions and ignore retraining dependence; exploratory only.","Nested folds exclude historical test families from Khayyam reference training and feature selection; not a new external corpus.","Outer and inner score scales may differ; pooled AUC is descriptive.","The content-word proxy overlaps topic and style; no independent topic annotation.","Possible is not rejected. No calibrated authorship probability."]}
    out.mkdir(parents=True,exist_ok=True)
    (out/"metrics.json").write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding="utf-8")
    (out/"scores.json").write_text(json.dumps([{"family":f,"historical":int(y[i]),"nested_scores":nested[:,i].tolist(),"length":length[i],"metre":metre[i]} for i,f in enumerate(ids)],ensure_ascii=False),encoding="utf-8")
    print(json.dumps(result,ensure_ascii=False,indent=2))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);p.add_argument("prior",type=Path);p.add_argument("out",type=Path);a=p.parse_args();run(a.root,a.prior,a.out)
