"""Run real NER experiments on the prepared NEREL train/validation/test splits."""
from __future__ import annotations

import json
import platform
import random
import sys
import time
from importlib.metadata import version
from pathlib import Path

import mlflow
import torch
from natasha import Doc, NewsEmbedding, NewsNERTagger, Segmenter
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
    pipeline,
)

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed_v1"
ARTIFACT_DIR = ROOT / "artifacts" / "rubert-tiny2-nerel-v2"
EXPERIMENT_NAME = "NEREL-news-entity-recognition-v2"
SEED = 42
MAX_LENGTH = 256
BATCH_SIZE = 8
EPOCHS = 3
LEARNING_RATE = 2e-5
LABELS = ["O", "B-PER", "I-PER", "B-ORG", "I-ORG", "B-LOC", "I-LOC", "B-DATE", "I-DATE"]
ALLOWED_LABELS = {"PER", "ORG", "LOC", "DATE"}


def read_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def entity_set(entities: list[dict]) -> set[tuple[int, int, str]]:
    return {(int(e["start"]), int(e["end"]), str(e["label"])) for e in entities}


def metrics(gold_records: list[dict], predicted: dict[str, list[dict]]) -> dict:
    tp = fp = fn = 0
    for record in gold_records:
        gold = entity_set(record["entities"])
        pred = entity_set(predicted[record["doc_id"]])
        tp += len(gold & pred)
        fp += len(pred - gold)
        fn += len(gold - pred)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "tp": tp, "fp": fp, "fn": fn}


def error_examples(gold_records: list[dict], predicted: dict[str, list[dict]], limit: int = 20) -> list[dict]:
    errors = []
    for record in gold_records:
        gold = entity_set(record["entities"])
        pred = entity_set(predicted[record["doc_id"]])
        false_pos = sorted(pred - gold)
        false_neg = sorted(gold - pred)
        if false_pos or false_neg:
            errors.append({
                "doc_id": record["doc_id"],
                "text": record["text"],
                "false_positive": [{"start": x[0], "end": x[1], "label": x[2], "text": record["text"][x[0]:x[1]]} for x in false_pos],
                "false_negative": [{"start": x[0], "end": x[1], "label": x[2], "text": record["text"][x[0]:x[1]]} for x in false_neg],
            })
        if len(errors) >= limit:
            break
    return errors


def predict_natasha(records: list[dict]) -> dict[str, list[dict]]:
    segmenter = Segmenter()
    embedding = NewsEmbedding()
    tagger = NewsNERTagger(embedding)
    output = {}
    for record in records:
        doc = Doc(record["text"])
        doc.segment(segmenter)
        doc.tag_ner(tagger)
        entities = []
        for span in doc.spans:
            if span.type not in ALLOWED_LABELS:
                continue
            if span.start is None or span.stop is None:
                continue
            entities.append({
                "start": int(span.start),
                "end": int(span.stop),
                "label": span.type,
                "text": record["text"][span.start:span.stop],
            })
        output[record["doc_id"]] = entities
    return output


def predict_rubert_news(records: list[dict]) -> dict[str, list[dict]]:
    model_name = "r1char9/ner-rubert-tiny-news"
    tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
    model = AutoModelForTokenClassification.from_pretrained(model_name, local_files_only=True)
    ner = pipeline(
        "token-classification",
        model=model,
        tokenizer=tokenizer,
        aggregation_strategy="simple",
        device=-1,
    )
    output = {}
    for record in records:
        entities = []
        for item in ner(record["text"]):
            label = str(item["entity_group"]).replace("B-", "").replace("I-", "")
            if label not in ALLOWED_LABELS:
                continue
            start = int(item["start"])
            end = int(item["end"])
            entities.append({
                "start": start,
                "end": end,
                "label": label,
                "text": record["text"][start:end],
            })
        output[record["doc_id"]] = entities
    return output


class NerChunks(Dataset):
    def __init__(self, chunks: list[dict]):
        self.chunks = chunks

    def __len__(self) -> int:
        return len(self.chunks)

    def __getitem__(self, index: int) -> dict:
        return {key: torch.tensor(value) for key, value in self.chunks[index].items()}


def tokenize_record(tokenizer, record: dict, for_training: bool) -> list[dict]:
    encoded = tokenizer(
        record["text"],
        truncation=True,
        max_length=MAX_LENGTH,
        stride=128,
        return_overflowing_tokens=True,
        return_offsets_mapping=True,
        padding="max_length",
    )
    chunks = []
    gold = entity_set(record["entities"])
    label2id = {label: i for i, label in enumerate(LABELS)}

    for offsets, input_ids, attention_mask in zip(
        encoded["offset_mapping"],
        encoded["input_ids"],
        encoded["attention_mask"],
    ):
        labels = [-100] * len(input_ids)
        for token_index, (start, end) in enumerate(offsets):
            if start == end:
                continue
            matched = [e for e in gold if e[0] < end and e[1] > start]
            if not matched:
                labels[token_index] = label2id["O"]
                continue
            entity = min(matched, key=lambda e: (-(e[1] - e[0]), e[0]))
            label = entity[2]
            labels[token_index] = label2id[f"B-{label}" if start == entity[0] else f"I-{label}"]

        chunk = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "offset_mapping": offsets,
        }
        if for_training:
            chunk["labels"] = labels
        chunks.append(chunk)
    return chunks


def decode_chunks(tokenizer, model, record: dict, device: torch.device) -> list[dict]:
    chunks = tokenize_record(tokenizer, record, for_training=False)
    dataset = NerChunks(chunks)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE)
    id2label = {i: label for i, label in enumerate(LABELS)}
    predicted = []

    model.eval()
    with torch.no_grad():
        for batch in loader:
            offsets = batch.pop("offset_mapping")
            batch = {key: value.to(device) for key, value in batch.items()}
            logits = model(**batch).logits
            for row_index, row in enumerate(logits.argmax(dim=-1).cpu().tolist()):
                active = None
                for token_index, label_id in enumerate(row):
                    start, end = offsets[row_index][token_index].tolist()
                    if start == end:
                        continue
                    tag = id2label[label_id]
                    if tag == "O":
                        if active is not None:
                            predicted.append(active)
                            active = None
                        continue
                    prefix, label = tag.split("-", 1)
                    if prefix == "B" or active is None or active["label"] != label:
                        if active is not None:
                            predicted.append(active)
                        active = {"start": int(start), "end": int(end), "label": label}
                    else:
                        active["end"] = int(end)
                if active is not None:
                    predicted.append(active)

    deduplicated = {}
    for entity in predicted:
        key = (entity["start"], entity["end"], entity["label"])
        deduplicated[key] = entity
    entities = []
    for (start, end, label), entity in sorted(deduplicated.items()):
        entities.append({
            "start": start,
            "end": end,
            "label": label,
            "text": record["text"][start:end],
        })
    return entities


def train_rubert_tiny2(train_records: list[dict]) -> tuple[AutoTokenizer, AutoModelForTokenClassification]:
    model_name = "cointegrated/rubert-tiny2"
    tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
    model = AutoModelForTokenClassification.from_pretrained(
        model_name,
        num_labels=len(LABELS),
        id2label={i: label for i, label in enumerate(LABELS)},
        label2id={label: i for i, label in enumerate(LABELS)},
        local_files_only=True,
    )
    all_chunks = []
    for record in train_records:
        all_chunks.extend(tokenize_record(tokenizer, record, for_training=True))
    dataset = NerChunks(all_chunks)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

    model.train()
    for epoch in range(EPOCHS):
        for batch in loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            batch.pop("offset_mapping", None)
            optimizer.zero_grad()
            loss = model(**batch).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
        print(f"Finished epoch {epoch + 1}/{EPOCHS}")
    return tokenizer, model


def predict_rubert_tiny2(records: list[dict], tokenizer, model) -> dict[str, list[dict]]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    return {record["doc_id"]: decode_chunks(tokenizer, model, record, device) for record in records}


def write_error_artifact(run_dir: Path, model_name: str, errors: list[dict]) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / f"{model_name}-errors.json").write_text(
        json.dumps(errors, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def main() -> int:
    random.seed(SEED)
    torch.manual_seed(SEED)

    train_records = read_jsonl(DATA_DIR / "train.jsonl")
    validation_records = read_jsonl(DATA_DIR / "validation.jsonl")
    test_records = read_jsonl(DATA_DIR / "test.jsonl")
    manifest = json.loads((DATA_DIR / "manifest.json").read_text(encoding="utf-8"))

    mlflow.set_experiment(EXPERIMENT_NAME)

    validation_predictions: dict[str, dict[str, list[dict]]] = {}

    print("Running Natasha validation")
    start = time.time()
    validation_predictions["Natasha"] = predict_natasha(validation_records)
    natasha_validation_ms = (time.time() - start) * 1000

    print("Running RuBERT-tiny-news validation")
    start = time.time()
    validation_predictions["RuBERT-tiny-news"] = predict_rubert_news(validation_records)
    rubert_news_validation_ms = (time.time() - start) * 1000

    print("Training RuBERT-tiny2 on train only")
    training_start = time.time()
    tokenizer, fine_tuned_model = train_rubert_tiny2(train_records)
    training_seconds = time.time() - training_start

    print("Running fine-tuned RuBERT-tiny2 validation")
    start = time.time()
    validation_predictions["RuBERT-tiny2-finetuned"] = predict_rubert_tiny2(
        validation_records, tokenizer, fine_tuned_model
    )
    rubert_tiny2_validation_ms = (time.time() - start) * 1000

    validation_metrics = {
        name: metrics(validation_records, predictions)
        for name, predictions in validation_predictions.items()
    }
    selected_name = max(validation_metrics, key=lambda name: validation_metrics[name]["f1"])

    print("Validation metrics:")
    print(json.dumps(validation_metrics, ensure_ascii=False, indent=2))
    print(f"Selected on validation: {selected_name}")

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    if selected_name == "RuBERT-tiny2-finetuned":
        fine_tuned_model.save_pretrained(ARTIFACT_DIR)
        tokenizer.save_pretrained(ARTIFACT_DIR)


    test_predictions = {}
    test_inference_ms = {}

    if selected_name == "Natasha":
        test_inference_ms["Natasha"] = time.time()
        test_predictions["Natasha"] = predict_natasha(test_records)
        test_inference_ms["Natasha"] = (time.time() - test_inference_ms["Natasha"]) * 1000
        test_predictions["RuBERT-tiny-news"] = predict_rubert_news(test_records)
        test_predictions["RuBERT-tiny2-finetuned"] = predict_rubert_tiny2(test_records, tokenizer, fine_tuned_model)
    elif selected_name == "RuBERT-tiny-news":
        test_predictions["Natasha"] = predict_natasha(test_records)
        test_predictions["RuBERT-tiny-news"] = predict_rubert_news(test_records)
        test_predictions["RuBERT-tiny2-finetuned"] = predict_rubert_tiny2(test_records, tokenizer, fine_tuned_model)
    else:
        test_predictions["Natasha"] = predict_natasha(test_records)
        test_predictions["RuBERT-tiny-news"] = predict_rubert_news(test_records)
        test_predictions["RuBERT-tiny2-finetuned"] = predict_rubert_tiny2(test_records, tokenizer, fine_tuned_model)

    test_metrics = {
        name: metrics(test_records, predictions)
        for name, predictions in test_predictions.items()
    }

    selected_model_json = {
        "selected_model": selected_name,
        "selection_source": "validation exact-span micro F1",
        "test_used_for_selection": False,
        "dataset_version": "processed-v1",
        "validation_metrics": validation_metrics[selected_name],
        "test_metrics": test_metrics[selected_name],
    }
    if selected_name == "Natasha":
        selected_model_json.update({
            "artifact_type": "runtime-library-specification",
            "model_package": "natasha",
            "model_package_version": version("natasha"),
            "components": ["Segmenter", "NewsEmbedding", "NewsNERTagger"],
            "weights_note": "Natasha package runtime; no separate project weight file was trained or saved",
        })
    else:
        selected_model_json["artifact_type"] = "fine-tuned-transformer"
        selected_model_json["artifact_path"] = str(ARTIFACT_DIR)

    reports_dir = ROOT / "reports" / "real_experiments_v2"
    reports_dir.mkdir(parents=True, exist_ok=True)
    selected_model_path = reports_dir / "selected_model.json"
    selected_model_path.write_text(
        json.dumps(selected_model_json, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    results = {
        "experiment": EXPERIMENT_NAME,
        "seed": SEED,
        "dataset_manifest": manifest,
        "selection": {
            "criterion": "highest exact-span micro F1 on validation",
            "selected_model": selected_name,
            "test_used_for_selection": False,
        },
        "validation": validation_metrics,
        "test": test_metrics,
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": __import__("transformers").__version__,
            "natasha": version("natasha"),
        },
        "model_versions": {
            "Natasha": "natasha library",
            "RuBERT-tiny-news": "r1char9/ner-rubert-tiny-news",
            "RuBERT-tiny2-finetuned": "cointegrated/rubert-tiny2",
        },
    }
    (reports_dir / "results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    timing = {
        "Natasha": natasha_validation_ms,
        "RuBERT-tiny-news": rubert_news_validation_ms,
        "RuBERT-tiny2-finetuned": rubert_tiny2_validation_ms,
    }

    for name in ["Natasha", "RuBERT-tiny-news", "RuBERT-tiny2-finetuned"]:
        with mlflow.start_run(run_name=name):
            mlflow.log_params({
                "model": name,
                "dataset_version": "processed-v1",
                "seed": SEED,
                "python_version": platform.python_version(),
                "torch_version": torch.__version__,
                "transformers_version": __import__("transformers").__version__,
                "train_documents": len(train_records),
                "validation_documents": len(validation_records),
                "test_documents": len(test_records),
                "preprocessing": "NEREL target mapping; longest span flattening",
                "evaluation": "micro exact-span",
                "test_used_for_selection": False,
                "selected_model": name == selected_name,
            })
            mlflow.log_metrics({
                f"validation_{key}": value
                for key, value in validation_metrics[name].items()
            })
            mlflow.log_metrics({
                f"test_{key}": value
                for key, value in test_metrics[name].items()
            })
            mlflow.log_metric("validation_inference_ms", timing[name])
            if name == "RuBERT-tiny2-finetuned":
                mlflow.log_metric("training_seconds", training_seconds)
                mlflow.log_params({
                    "base_model": "cointegrated/rubert-tiny2",
                    "epochs": EPOCHS,
                    "batch_size": BATCH_SIZE,
                    "learning_rate": LEARNING_RATE,
                    "max_length": MAX_LENGTH,
                })
                if ARTIFACT_DIR.exists():
                    mlflow.log_artifacts(str(ARTIFACT_DIR), artifact_path="model")
            mlflow.log_artifact(str(DATA_DIR / "manifest.json"), artifact_path="dataset")
            mlflow.log_artifact(str(reports_dir / "results.json"), artifact_path="reports")
            if name == selected_name:
                mlflow.log_artifact(str(selected_model_path), artifact_path="selection")

            errors = error_examples(test_records, test_predictions[name])
            error_path = reports_dir / f"{name}-test-errors.json"
            error_path.write_text(json.dumps(errors, ensure_ascii=False, indent=2), encoding="utf-8")
            mlflow.log_artifact(str(error_path), artifact_path="errors")

    print(json.dumps(results, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
