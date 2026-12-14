"""Download classical verse records from a pinned Ganjoor export."""
import argparse, datetime, hashlib, json, re, time, unicodedata
from pathlib import Path
from urllib.request import urlopen

def normalize(text):
    text = unicodedata.normalize("NFC", text).translate(str.maketrans({"ي":"ی","ك":"ک","ى":"ی","ـ":""}))
    text = "".join(c for c in text if not unicodedata.category(c).startswith("M"))
    return " ".join("".join(" " if unicodedata.category(c).startswith("P") else c for c in text).split())

def fetch(url):
    for attempt in range(4):
        try:
            with urlopen(url, timeout=45) as response:
                return json.load(response)
        except (OSError, ValueError):
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)

def records(poem, poet, revision):
    pid = f"ganjoor:{poem['Id']}"
    for v in poem["Verses"]:
        if v["Position"] not in ("Right", "Left"):
            continue
        raw = v["Text"]
        norm = normalize(raw)
        vid = f"{pid}:{v['VOrder']}"
        yield dict(poem_id=pid, verse_id=vid, poet_attributed=poet,
                   source_url="https://ganjoor.net"+poem["FullUrl"],
                   source_revision=revision, category_id=poem["CatId"],
                   source_name=poem.get("SourceName"), title=poem.get("Title"),
                   metre=(poem.get("Metre") or {}).get("Rhythm"),
                   rhyme=poem.get("RhymeLetters"),
                   couplet_index=v.get("CoupletIndex"), section_index=v.get("SectionIndex1"),
                   position=v["Position"], verse_order=v["VOrder"],
                   text_original=raw, text_normalized=norm,
                   tokens=[{"id":f"{vid}:{i}","text":w} for i,w in enumerate(norm.split(),1)],
                   attribution_status="unreviewed")

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--revision", required=True)
    p.add_argument("--roots", nargs="+", default=["/attar/mokhtarname","/hafez","/khayyam"])
    p.add_argument("--output", type=Path, default=Path("data/local"))
    p.add_argument("--limit", type=int)
    a=p.parse_args()
    if not re.fullmatch(r"[0-9a-f]{40}",a.revision):
        p.error("Supply a full upstream commit SHA.")
    base=f"https://raw.githubusercontent.com/ganjoor/ganjoor-data/{a.revision}/poets"
    a.output.mkdir(parents=True,exist_ok=True)
    counts={}; seen=set(); errors=[]
    def visit(path):
        cat=fetch(base+path+"/_cat.json")
        for entry in cat.get("Poems",[]):
            yield entry
        for child in cat.get("ChildCats",[]):
            yield from visit(child["FullUrl"])
    for root in a.roots:
        poet=root.strip("/").split("/")[0]
        count={"listed":0,"downloaded":0,"verse_records":0,"without_paired_verse":0}
        counts[root]=count
        name=root.strip("/").replace("/","_")
        with (a.output/(name+".jsonl")).open("w",encoding="utf-8") as out:
            for entry in visit(root):
                if a.limit is not None and count["listed"]>=a.limit: break
                count["listed"]+=1
                path=entry["FullUrl"]
                if path in seen: continue
                seen.add(path)
                try:
                    poem=fetch(base+path+".json")
                    rows=list(records(poem,poet,a.revision))
                    for row in rows:
                        out.write(json.dumps(row,ensure_ascii=False)+"\n")
                    count["downloaded"]+=1
                    count["verse_records"]+=len(rows)
                    if not rows: count["without_paired_verse"]+=1
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    errors.append({"path":path,"error":str(exc)})
                time.sleep(.15)
    manifest={"revision":a.revision,"retrieved_utc":datetime.datetime.now(datetime.timezone.utc).isoformat(),
              "counts":counts,"errors":errors,"limit":a.limit,
              "sha256":{f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in a.output.glob("*.jsonl")}}
    (a.output/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(manifest,ensure_ascii=False,indent=2))
    if errors: raise SystemExit(1)

if __name__=="__main__":
    main()
