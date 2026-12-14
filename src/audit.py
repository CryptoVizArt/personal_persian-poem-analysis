"""Validate corpus integrity; emit counts without reproducing text."""
import argparse, collections, hashlib, json
from pathlib import Path

def audit(root):
    manifest=json.loads((root/"manifest.json").read_text(encoding="utf-8"))
    report={"files":{}, "errors":list(manifest["errors"])}
    global_ids=set()
    for name, digest in manifest["sha256"].items():
        path=root/name
        if hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
            report["errors"].append(f"Hash mismatch: {name}")
        poems=collections.Counter()
        words=0
        for line in path.read_text(encoding="utf-8").splitlines():
            r=json.loads(line)
            vid=r["verse_id"]
            if vid in global_ids: report["errors"].append(f"Duplicate ID: {vid}")
            global_ids.add(vid)
            if r["source_revision"]!=manifest["revision"]: report["errors"].append(f"Revision mismatch: {vid}")
            if not r["text_normalized"].strip(): report["errors"].append(f"Empty normalized verse: {vid}")
            if r["attribution_status"]!="unreviewed": report["errors"].append(f"Unexpected label: {vid}")
            poems[r["poem_id"]]+=1
            words+=len(r["tokens"])
        report["files"][name]={"poems_with_verses":len(poems),"hemistichs":sum(poems.values()),"tokens":words,"four_hemistich_poems":sum(v==4 for v in poems.values())}
        if not poems: report["errors"].append(f"No paired verse records: {name}")
        key="/"+name.removesuffix(".jsonl").replace("_","/")
        expected=manifest["counts"].get(key)
        if expected and sum(poems.values())!=expected["verse_records"]: report["errors"].append(f"Count mismatch: {name}")
    (root/"audit.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    return report

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    r=audit(p.parse_args().root)
    print(json.dumps(r,ensure_ascii=False,indent=2))
    raise SystemExit(bool(r["errors"]))
