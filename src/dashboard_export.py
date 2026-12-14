"""Build a descriptive map of feature similarity, not an authorship classifier."""
import argparse,json,csv
from pathlib import Path
from collections import defaultdict
import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.preprocessing import normalize
from sklearn.decomposition import TruncatedSVD
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from src.fingerprint import candidates
from src.robust import feature_map,families
from src.hafez_anomaly import load,enrich

def project(rows,mode):
    v=DictVectorizer()
    x=v.fit_transform([feature_map(r,mode) for r in rows])
    keep=np.asarray((x!=0).sum(axis=0)).ravel()>=3
    x=normalize(x[:,keep])
    svd=TruncatedSVD(n_components=min(30,x.shape[0]-1,x.shape[1]-1),random_state=42)
    z=svd.fit_transform(x)
    # Descriptive fixed-k exploratory clusters, not established natural groups.
    model=KMeans(n_clusters=6,n_init=20,random_state=42).fit(z)
    return z[:,:2],model.labels_,dict(variance_2d=float(sum(svd.explained_variance_ratio_[:2])),silhouette=float(silhouette_score(z,model.labels_)),k=6)

def run(root,old,hafez,out):
    by=load(root); rows,_=candidates(root); groups=families(rows)
    report=json.loads((hafez/"dashboard-data.json").read_text(encoding="utf-8"))
    ranks={}
    for label in ("attar_mokhtarname","khayyam"):
        with (old/"results/anomaly"/(label+"_ranks.csv")).open(encoding="utf-8") as f:
            for r in csv.DictReader(f):
                ranks[r["poem_id"]]={k:float(v) if k.startswith(("combined_","masked_endings_","stability_")) or k=="consensus" else int(v) if k=="rank" else v for k,v in r.items()}
    for c in report["collections"].values():
        for r in c["top20"]:ranks.setdefault(r["poem_id"],r)
    points=[]
    for r,g in zip(rows,groups):
        s=ranks.get(r["pid"],{})
        points.append(dict(id=r["pid"],poet=r["label"],family=int(g),url=r["url"],title=by[r["pid"]][0].get("title"),text=[v["text_original"] for v in by[r["pid"]]],score=s.get("consensus"),rank=s.get("rank"),metrics={k:v for k,v in s.items() if k.startswith(("combined_","masked_endings_","stability_"))}))
    maps={}
    for mode in ("combined","masked_endings","function"):
        xy,labels,info=project(rows,mode)
        maps[mode]=info
        for p,(x,y),c in zip(points,xy,labels):p[mode]=[float(x),float(y),int(c)]
    report["map"]={"points":points,"modes":maps,"note":"All four-line candidates; Hafez scores available for top 20 only. Clusters are exploratory KMeans in 30-dimensional SVD space, displayed in first two dimensions. Not authorship groups."}
    out.write_text(json.dumps(report,ensure_ascii=False,separators=(",",":")),encoding="utf-8")
    print(json.dumps({"points":len(points),"maps":maps,"collections":{k:v["count"] for k,v in report["collections"].items()}}))

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);p.add_argument("old",type=Path);p.add_argument("hafez",type=Path);p.add_argument("out",type=Path);a=p.parse_args();run(a.root,a.old,a.hafez,a.out)
