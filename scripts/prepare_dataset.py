"""Download NEREL and build deterministic raw/flat dataset snapshots with SHA-256."""
from pathlib import Path
import hashlib, json, urllib.request, zipfile, shutil
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
URL = "https://github.com/nerel-ds/NEREL/archive/8f07d3e410f322d5dbf6b68b13fbf4a4aa077fe9.zip"
TARGET_TYPES = {"PERSON":"PER", "ORGANIZATION":"ORG", "DATE":"DATE", "CITY":"LOC", "COUNTRY":"LOC", "LOCATION":"LOC", "STATE_OR_PROV":"LOC", "DISTRICT":"LOC", "FACILITY":"LOC"}

def sha256(path: Path) -> str:
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024), b""): h.update(chunk)
    return h.hexdigest()

def read_split(folder: Path) -> list[dict]:
    records=[]
    for txt in sorted(folder.rglob("*.txt")):
        ann=txt.with_suffix(".ann")
        if not ann.exists(): continue
        text=txt.read_text(encoding="utf-8"); entities=[]
        for line in ann.read_text(encoding="utf-8").splitlines():
            if not line.startswith("T"): continue
            try:
                _, meta, _surface=line.split("\t",2); parts=meta.split(); raw=parts[0]
                if raw not in TARGET_TYPES or ";" in " ".join(parts[1:]): continue
                start,end=int(parts[1]),int(parts[2])
                if 0 <= start < end <= len(text): entities.append({"start":start,"end":end,"label":TARGET_TYPES[raw],"text":text[start:end]})
            except (ValueError,IndexError): continue
        if text.strip(): records.append({"doc_id":txt.stem,"text":text,"entities":entities})
    return records

def flatten(entities):
    ordered=sorted(entities,key=lambda x:(-(x["end"]-x["start"]),x["start"])); selected=[]
    for ent in ordered:
        if not any(not (ent["end"]<=old["start"] or ent["start"]>=old["end"]) for old in selected): selected.append(ent)
    return sorted(selected,key=lambda x:x["start"])

def write_jsonl(path, records):
    with path.open("w",encoding="utf-8",newline="\n") as f:
        for row in records: f.write(json.dumps(row,ensure_ascii=False,sort_keys=True)+"\n")

def main():
    DATA.mkdir(exist_ok=True); archive=DATA/"nerel-pinned.zip"
    if not archive.exists(): urllib.request.urlretrieve(URL,archive)
    extract=DATA/"source"; shutil.rmtree(extract, ignore_errors=True); extract.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as zf: zf.extractall(extract)
    roots=list(extract.rglob("NEREL-v1.0"))
    if not roots: raise FileNotFoundError("NEREL-v1.0 не найден в архиве")
    root=roots[0]; raw_files=sorted(p for p in root.rglob("*") if p.is_file())
    train=read_split(root/"train"); test=read_split(root/"test")
    raw=[{"split":"train",**r} for r in train]+[{"split":"test",**r} for r in test]
    flat=[{"split":r["split"],"doc_id":r["doc_id"],"text":r["text"],"entities":flatten(r["entities"])} for r in raw]
    raw_path=DATA/"raw_v1.jsonl"; flat_path=DATA/"flat_v1.jsonl"
    write_jsonl(raw_path,raw); write_jsonl(flat_path,flat)
    manifest={"dataset":"NEREL","release":"NEREL-v1.0","archive_url":URL,"archive_sha256":sha256(archive),
      "raw_source_files_sha256":{str(p.relative_to(root)):sha256(p) for p in raw_files},
      "raw_v1":{"path":raw_path.name,"sha256":sha256(raw_path),"documents":len(raw)},
      "flat_v1":{"path":flat_path.name,"sha256":sha256(flat_path),"documents":len(flat),"preprocessing":"target class mapping; discard discontinuous spans; keep longest non-overlapping spans"},
      "train_documents":len(train),"test_documents":len(test),
      "note":"Dataset downloaded from pinned upstream commit 8f07d3e410f322d5dbf6b68b13fbf4a4aa077fe9. Original notebook results were not rerun from this snapshot."}
    (DATA/"dataset_manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(manifest,ensure_ascii=False,indent=2))
if __name__=="__main__": main()
