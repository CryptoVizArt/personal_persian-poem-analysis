"""Phase 9: feature-block ablation with grouped held-out references.
Semantic and grammar blocks are lexical proxies, not parsed syntax or embeddings.
"""
import argparse,json
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score,roc_auc_score
from src.fingerprint import candidates,FUNCTION_WORDS
from src.robust import families
from src.hafez_anomaly import load
from src.historical_validation import label

BLOCKS=("lexical","grammar_proxy","metre_metadata","rhyme_proxy","semantic_proxy","character")
CLASSES=("attar_mokhtarname","hafez","khayyam")
SEEDS=(11,42,71)
def relative(c):
    s=sum(c.values())
    return {k:v/s for k,v in c.items()} if s else {}
def blocks(r):
    lines=r["lines"];words=[w for line in lines for w in line.split()]
    fw=set(FUNCTION_WORDS);n=max(1,len(words))
    lex={"mean_word_length":sum(map(len,words))/n,"types_ratio":len(set(words))/n}
    lex.update({"length:"+str(k):v for k,v in relative(Counter(map(len,words))).items()})
    lex.update({"word:"+k:v for k,v in relative(Counter(words)).items()})
    gr={"fw:"+k:words.count(k)/n for k in fw}
    for line in lines:
        seq=[w if w in fw else "_" for w in line.split()]
        for a,b in zip(seq,seq[1:]):
            k="pair:"+a+"|"+b;gr[k]=gr.get(k,0)+1/n
    met={"metre:"+str(r.get("metre") or "unknown"):1.0}
    rhy=Counter()
    for line in lines:
        w=line.split()
        if w:
            for k in (1,2,3):rhy["suffix:"+w[-1][-k:]]+=1
            rhy["end:"+w[-1]]+=1
    semantic=relative(Counter("content:"+w for w in words if w not in fw))
    ch=Counter()
    for line in lines:
        t="^"+line+"$"
        for k in (2,3,4):
            for i in range(len(t)-k+1):ch[str(k)+":"+t[i:i+k]]+=1
    return dict(zip(BLOCKS,(lex,gr,met,relative(rhy),semantic,relative(ch))))
def vector(b,chosen):
    return {name+":"+k:v for name in chosen for k,v in b[name].items()}
def run(root,out):
    rows,_=candidates(root);g=families(rows);by=load(root)
    historical=defaultdict(set)
    for pid,v in by.items():
        k=label(v[0]["source_url"])
        if k:historical[tuple(sorted(x["text_normalized"] for x in v))].add(k)
    hist=defaultdict(set);famlabels=defaultdict(set)
    for r,f in zip(rows,g):
        famlabels[f].add(r["label"])
        if r["label"]=="khayyam":hist[f].update(historical[tuple(sorted(r["lines"]))])
    refs=defaultdict(list);seen=set()
    for i,(r,f) in enumerate(zip(rows,g)):
        c=r["label"]
        if len(famlabels[f])!=1 or (f,c) in seen or (c=="khayyam" and hist[f]!={"asil"}):continue
        refs[c].append(i);seen.add((f,c))
    assert min(len(refs[c]) for c in CLASSES)>=8
    refidx=[i for c in CLASSES for i in refs[c]]
    y=np.array([r["label"] for r in rows])
    # Freeze identical folds and balanced reference subsets for all ablations.
    splits=[]
    for seed in SEEDS:
        rng=np.random.default_rng(seed);folds={}
        for c in CLASSES:
            for j,f in enumerate(rng.permutation([g[i] for i in refs[c]])):folds[int(f)]=j%5
        for f in sorted(set(g)):
            if f not in folds:folds[f]=int(rng.integers(5))
        for fold in range(5):
            pools=[[i for i in refs[c] if folds[g[i]]!=fold] for c in CLASSES]
            n=min(map(len,pools))
            tr=[int(i) for pool in pools for i in rng.choice(pool,n,replace=False)]
            te=[i for i,f in enumerate(g) if folds[f]==fold]
            assert not(set(g[i] for i in tr)&set(g[i] for i in te))
            splits.append((tr,te))
    prepared=[blocks(r) for r in rows]
    configs={b:(b,) for b in BLOCKS}
    configs["all"]=BLOCKS
    for b in BLOCKS:configs["without_"+b]=tuple(k for k in BLOCKS if k!=b)
    results={};predictions={}
    for name,chosen in configs.items():
        d=[vector(b,chosen) for b in prepared];scores=defaultdict(list)
        for tr,te in splits:
            v=DictVectorizer();x=v.fit_transform([d[i] for i in tr]);z=v.transform([d[i] for i in te])
            keep=np.asarray((x!=0).sum(axis=0)).ravel()>=2
            if not keep.any():
                a=np.zeros((len(te),len(CLASSES)))
            else:
                x=x[:,keep];z=z[:,keep];s=StandardScaler(with_mean=False).fit(x)
                m=LogisticRegression(C=.1,max_iter=2000,solver="lbfgs").fit(s.transform(x),y[tr])
                a=m.decision_function(s.transform(z))[:,[list(m.classes_).index(c) for c in CLASSES]]
            for j,i in enumerate(te):scores[i].append(a[j])
        a=np.vstack([np.mean(scores[i],axis=0) for i in range(len(rows))])
        pred=np.array(CLASSES)[np.argmax(a,axis=1)]
        famscore=defaultdict(list)
        for i,r in enumerate(rows):
            if r["label"]=="khayyam" and hist[g[i]] in ({"asil"},{"mohtamal"}):
                famscore[g[i]].append(a[i,2])
        pos=[float(np.median(s)) for f,s in famscore.items() if hist[f]=={"asil"}]
        neg=[float(np.median(s)) for f,s in famscore.items() if hist[f]=={"mohtamal"}]
        auc=float(roc_auc_score([1]*len(pos)+[0]*len(neg),pos+neg)) if pos and neg else None
        results[name]={"reference_balanced_accuracy":float(balanced_accuracy_score(y[refidx],pred[refidx])),"historical_auc":auc,"asil_n":len(pos),"mohtamal_n":len(neg)}
        predictions[name]=[dict(id=r["pid"],family=int(g[i]),scores=dict(zip(CLASSES,a[i].tolist()))) for i,r in enumerate(rows)]
    report={"reference_counts":{c:len(refs[c]) for c in CLASSES},"metrics":results,"limitations":["Lexical semantic proxy is content-word frequency, not contextual meaning; overlaps lexical features.","Grammar proxy is function-word sequence, not syntactic parsing.","Metre uses source metadata, not independent scansion; check missingness and edition bias.","Rhyme proxy is orthographic endings, not verified rhyme or radif.","Historical possible labels are not rejected authorship. Same development benchmark as phase 8; no independent test.","Ablation effects are conditional, not causal or additive. Training remains balanced by small Khayyam reference set."]}
    out.mkdir(parents=True,exist_ok=True)
    (out/"metrics.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    (out/"predictions.json").write_text(json.dumps(predictions,ensure_ascii=False),encoding="utf-8")
    print(json.dumps(report,ensure_ascii=False,indent=2))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);p.add_argument("out",type=Path);a=p.parse_args();run(a.root,a.out)
