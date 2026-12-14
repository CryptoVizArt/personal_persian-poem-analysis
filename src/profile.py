"""Descriptive statistics; do not infer authorship from raw counts."""
import argparse
from collections import Counter, defaultdict
from itertools import combinations
import hashlib
import json
from pathlib import Path
import statistics

def load_records(path):
    groups = defaultdict(list)
    for line in path.open(encoding="utf-8"):
        r=json.loads(line)
        groups[r["poem_id"]].append(r)
    return {k:sorted(v,key=lambda r:r["verse_order"]) for k,v in groups.items()}

def profile(root, output):
    corpora={}
    fingerprints=defaultdict(list)
    verse_fingerprints=defaultdict(set)
    vocabulary={}
    for path in sorted(root.glob("*.jsonl")):
        name=path.stem
        groups=load_records(path)
        words=Counter()
        ngrams={2:Counter(),3:Counter()}
        lengths=Counter()
        sizes=[]
        complete_quatrains=0
        for pid,rows in groups.items():
            lengths[len(rows)]+=1
            if len(rows)==4 and [r["position"] for r in rows]==["Right","Left","Right","Left"]:
                complete_quatrains+=1
            normalized=[r["text_normalized"] for r in rows]
            signature=hashlib.sha256(json.dumps(normalized,ensure_ascii=False).encode()).hexdigest()
            fingerprints[signature].append((name,pid))
            count=0
            for r in rows:
                tokens=[t["text"] for t in r["tokens"]]
                words.update(tokens)
                count+=len(tokens)
                if r["text_normalized"]:
                    verse_fingerprints[hashlib.sha256(r["text_normalized"].encode()).hexdigest()].add((name,pid))
                for k,c in ngrams.items():
                    c.update(" ".join(tokens[i:i+k]) for i in range(len(tokens)-k+1))
            sizes.append(count)
        vocabulary[name]=set(words)
        corpora[name]={"source_records":len(groups),"hemistichs":sum(k*v for k,v in lengths.items()),
          "tokens":sum(words.values()),"distinct_tokens":len(words),
          "median_tokens_per_record":statistics.median(sizes) if sizes else None,
          "hemistich_count_distribution":dict(sorted(lengths.items())),
          "four_line_paired_candidates":complete_quatrains,
          "top_words":words.most_common(50),
          "top_bigrams":ngrams[2].most_common(50),"top_trigrams":ngrams[3].most_common(50)}
    shared={}
    for a,b in combinations(vocabulary,2):
        x,y=vocabulary[a],vocabulary[b]
        shared[f"{a}__{b}"]={"shared_distinct_tokens":len(x&y),"jaccard":len(x&y)/len(x|y) if x|y else None}
    def cross(groups):
        return [sorted(v) for v in groups.values() if len({x[0] for x in v})>1]
    output.mkdir(parents=True,exist_ok=True)
    result={"corpora":corpora,"pairwise_vocabulary":shared,
            "cross_collection_exact_record_matches":cross(fingerprints),
            "cross_collection_exact_hemistich_matches":cross(verse_fingerprints),
            "limitations":["Source records are not necessarily independent poems.","Ngrams never cross hemistich boundaries.","Four-line candidates require form and source verification.","Exact normalization matches are not evidence of authorship.","Vocabulary overlap is sensitive to sample size and genre."]}
    (output/"profile.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({"corpora":{k:{a:b for a,b in v.items() if not a.startswith("top_")} for k,v in corpora.items()},"pairwise_vocabulary":shared,"cross_record_groups":len(result["cross_collection_exact_record_matches"]),"cross_hemistich_groups":len(result["cross_collection_exact_hemistich_matches"])},ensure_ascii=False,indent=2))
    if not corpora: raise ValueError("No corpus files")
    return result

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    profile(args.root,args.output)
