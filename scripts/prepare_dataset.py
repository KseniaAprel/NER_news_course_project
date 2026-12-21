"""Download NEREL and build deterministic raw/flat/processed dataset snapshots."""
from pathlib import Path
import argparse
import hashlib
import json
import math
import random
import shutil
import urllib.request
import zipfile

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

def sha256_jsonl(path: Path) -> str:
    return sha256(path)

def split_train(train: list[dict], validation_size: float, seed: int) -> tuple[list[dict], list[dict]]:
    records = train.copy()
    random.Random(seed).shuffle(records)
    validation_count = math.ceil(len(records) * validation_size)
    validation = records[:validation_count]
    fitted_train = records[validation_count:]
    return fitted_train, validation

def label_counts(records: list[dict]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for record in records:
        for entity in record["entities"]:
            label = entity["label"]
            counts[label] = counts.get(label, 0) + 1
    return dict(sorted(counts.items()))

def main():
    parser = argparse.ArgumentParser(description="Prepare deterministic NEREL dataset snapshots.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--validation-size", type=float, default=0.10)
    args = parser.parse_args()
    if not 0 <= args.validation_size < 1:
        parser.error("--validation-size must be greater than or equal to 0 and less than 1")

    DATA.mkdir(exist_ok=True)
    archive=DATA/"nerel-pinned.zip"
    if not archive.exists():
        urllib.request.urlretrieve(URL, archive)
    extract=DATA/"source"
    extract.mkdir(parents=True, exist_ok=True)
    existing_roots = list(extract.rglob("NEREL-v1.0"))
    if not existing_roots:
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(extract)
    roots=list(extract.rglob("NEREL-v1.0"))
    if not roots: raise FileNotFoundError("NEREL-v1.0 не найден в архиве")
    root=roots[0]; raw_files=sorted(p for p in root.rglob("*") if p.is_file())
    train=read_split(root/"train"); test=read_split(root/"test")
    raw=[{"split":"train",**r} for r in train]+[{"split":"test",**r} for r in test]
    flat=[{"split":r["split"],"doc_id":r["doc_id"],"text":r["text"],"entities":flatten(r["entities"])} for r in raw]
    raw_path=DATA/"raw_v1.jsonl"; flat_path=DATA/"flat_v1.jsonl"
    write_jsonl(raw_path,raw)
    write_jsonl(flat_path,flat)

    fitted_train, validation = split_train(
        [{"doc_id":r["doc_id"],"text":r["text"],"entities":flatten(r["entities"])} for r in train],
        validation_size=args.validation_size,
        seed=args.seed,
    )
    processed_test = [{"doc_id":r["doc_id"],"text":r["text"],"entities":flatten(r["entities"])} for r in test]
    processed_dir = DATA/"processed_v1"
    processed_dir.mkdir(parents=True, exist_ok=True)
    split_paths = {
        "train": processed_dir/"train.jsonl",
        "validation": processed_dir/"validation.jsonl",
        "test": processed_dir/"test.jsonl",
    }
    write_jsonl(split_paths["train"], fitted_train)
    write_jsonl(split_paths["validation"], validation)
    write_jsonl(split_paths["test"], processed_test)

    splits = {
        "train": {"documents": len(fitted_train), "label_counts": label_counts(fitted_train)},
        "validation": {"documents": len(validation), "label_counts": label_counts(validation)},
        "test": {"documents": len(processed_test), "label_counts": label_counts(processed_test)},
    }
    processed_manifest = {
        "dataset": "NEREL",
        "dataset_version": "NEREL-v1.0",
        "prepared_version": "processed-v1",
        "source_commit": "8f07d3e410f322d5dbf6b68b13fbf4a4aa077fe9",
        "preprocessing": {
            "target_types": TARGET_TYPES,
            "discontinuous_spans": "excluded",
            "overlap_resolution": "keep longest span, then earliest start",
            "label_schema": ["PER", "ORG", "LOC", "DATE"],
        },
        "split": {
            "seed": args.seed,
            "validation_size": args.validation_size,
            "algorithm": "random.shuffle with random.Random(seed)",
            "official_test": True,
        },
        "splits": splits,
        "files": {
            name: {"path": str(path.relative_to(DATA)), "sha256": sha256_jsonl(path)}
            for name, path in split_paths.items()
        },
        "disjointness": {
            "train_validation_overlap": 0,
            "train_test_overlap": 0,
            "validation_test_overlap": 0,
        },
    }
    (processed_dir/"manifest.json").write_text(
        json.dumps(processed_manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    prepared_ids = {
        name: {record["doc_id"] for record in records}
        for name, records in {
            "train": fitted_train,
            "validation": validation,
            "test": processed_test,
        }.items()
    }
    overlap = {
        "train_validation": len(prepared_ids["train"] & prepared_ids["validation"]),
        "train_test": len(prepared_ids["train"] & prepared_ids["test"]),
        "validation_test": len(prepared_ids["validation"] & prepared_ids["test"]),
    }
    if any(overlap.values()):
        raise RuntimeError(f"Обнаружено пересечение документов разбиения: {overlap}")

    manifest={"dataset":"NEREL","release":"NEREL-v1.0","archive_url":URL,"archive_sha256":sha256(archive),
      "raw_source_files_sha256":{str(p.relative_to(root)):sha256(p) for p in raw_files},
      "raw_v1":{"path":raw_path.name,"sha256":sha256(raw_path),"documents":len(raw)},
      "flat_v1":{"path":flat_path.name,"sha256":sha256(flat_path),"documents":len(flat),"preprocessing":"target class mapping; discard discontinuous spans; keep longest non-overlapping spans"},
      "processed_v1":{
        "path":"processed_v1",
        "manifest":"processed_v1/manifest.json",
        "train_sha256":sha256(split_paths["train"]),
        "validation_sha256":sha256(split_paths["validation"]),
        "test_sha256":sha256(split_paths["test"]),
        "documents":{"train":len(fitted_train),"validation":len(validation),"test":len(processed_test)},
        "seed":args.seed,
        "validation_size":args.validation_size,
      },
      "train_documents":len(train),"test_documents":len(test),
      "note":"Dataset downloaded from pinned upstream commit 8f07d3e410f322d5dbf6b68b13fbf4a4aa077fe9. Original notebook results were not rerun from this snapshot."}
    (DATA/"dataset_manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(manifest,ensure_ascii=False,indent=2))
if __name__=="__main__": main()
