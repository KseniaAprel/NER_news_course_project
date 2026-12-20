"""Register the four already-completed notebook experiments in local MLflow.

The values below are copied from the uploaded notebook's executed evaluation table.
This script logs reported results; it does not rerun inference.
"""
import mlflow

EXPERIMENTS = [
    {"name": "Natasha", "precision": 0.7554, "recall": 0.5933, "f1": 0.6646,
     "tp": 1600, "fp": 518, "fn": 1097, "data_version": "NEREL-v1.0-flat-v1"},
    {"name": "spaCy", "precision": 0.7339, "recall": 0.5921, "f1": 0.6554,
     "tp": 1597, "fp": 579, "fn": 1100, "data_version": "NEREL-v1.0-flat-v1"},
    {"name": "RuBERT-tiny2-finetuned", "precision": 0.5706, "recall": 0.6934, "f1": 0.6260,
     "tp": 1870, "fp": 1407, "fn": 827, "data_version": "NEREL-v1.0-flat-v1"},
    {"name": "RuBERT-tiny-news", "precision": 0.4747, "recall": 0.5395, "f1": 0.5050,
     "tp": 1455, "fp": 1610, "fn": 1242, "data_version": "NEREL-v1.0-flat-v1"},
]

def main():
    mlflow.set_experiment("NEREL-news-entity-recognition")
    for item in EXPERIMENTS:
        with mlflow.start_run(run_name=item["name"]):
            mlflow.log_param("model", item["name"])
            mlflow.log_param("dataset_version", item["data_version"])
            mlflow.log_param("evaluation", "micro exact-span; 93 test documents")
            mlflow.log_param("source", "uploaded notebook: Курсовая_NER_новости.ipynb")
            mlflow.log_metrics({k: item[k] for k in ("precision", "recall", "f1", "tp", "fp", "fn")})
    print("Logged four notebook-reported runs to local MLflow store.")

if __name__ == "__main__":
    main()
