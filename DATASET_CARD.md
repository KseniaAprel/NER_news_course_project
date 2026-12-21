# Dataset Card — NEREL-v1.0

## Source and version

Dataset: NEREL-v1.0, public repository nerel-ds/NEREL.

Pinned upstream commit used by the dataset preparation script:
8f07d3e410f322d5dbf6b68b13fbf4a4aa077fe9

Archive URL:
https://github.com/nerel-ds/NEREL/archive/8f07d3e410f322d5dbf6b68b13fbf4a4aa077fe9.zip

Archive SHA-256:
695fd6fdc443fa9ed7a910138a7fa9fcbd886cff011e6b2d64f67c56b3c873ea

The original notebook used a download from the moving master branch. Its upstream commit SHA was not recorded. Therefore, the notebook experiment results cannot yet be claimed as fully reproduced from the pinned snapshot.

The dataset license must be checked against the upstream repository license before redistribution.

## Contents and entity mapping

The dataset contains Russian-language news documents with BRAT annotations.

Entity mapping:
- PERSON -> PER
- ORGANIZATION -> ORG
- DATE -> DATE
- CITY, COUNTRY, LOCATION, STATE_OR_PROV, DISTRICT, FACILITY -> LOC

Other entity types are excluded from this experiment.

## Dataset split

The pinned source contains 746 training documents and 93 test documents.

The new `processed-v1` split uses a deterministic shuffle with `random.Random(42)`. It assigns 75 documents to validation (ceil(746 * 0.10)) and 671 to training; the official 93-document test split is preserved. The manifest records zero document overlap between all split pairs.

The original notebook used `sklearn.train_test_split(test_size=0.1, random_state=42)`, so its validation membership is not necessarily the same as the new processed-v1 split. The original notebook also used test results for model selection; the new experiment selects on validation and evaluates test only after selection.

## Preprocessing versions

### raw-v1

A JSONL representation created from the original TXT and BRAT ANN files.

Target entity types are mapped to PER, ORG, DATE and LOC.

Discontinuous entity spans are excluded during parsing.

Overlapping and nested entities are retained at this stage.

This is a parsed intermediate representation, not a byte-for-byte copy of the original BRAT files.

SHA-256:
087abf5a334d400dcc263b41f55d004b1819be5df986c0a3fa355cdc84fa5b73

Documents: 839

### flat-v1

Derived from raw-v1.

Overlapping and nested spans are flattened by selecting longer spans first; ties are resolved by start offset.

The resulting entities are sorted by start offset.

Discontinuous spans have already been excluded in raw-v1.

SHA-256:
7818e95483d2a9170135699f2dee18e0c79dde3062e899ec045865833ce77819

Documents: 839

## Integrity and reproducibility

The script scripts/prepare_dataset.py downloads the pinned archive and generates:
- data/raw_v1.jsonl
- data/flat_v1.jsonl
- data/dataset_manifest.json

The manifest records the archive checksum, checksums of source TXT and ANN files, and checksums of both processed JSONL versions.

The generated `data/processed_v1/manifest.json` records split sizes, label counts, preprocessing rules, seed, split algorithm, disjointness and SHA-256 for each split JSONL.

A copy of the manifest is stored at reports/dataset_manifest.json.

## Версии DVC

- `data/source.dvc`
  - MD5 directory hash: `780d21dab5228392a38eccb556632d16.dir`
  - Размер: 15 896 645 байт
  - Файлов: 3736

- `data/raw_v1.jsonl.dvc`
  - MD5: `13e86ffa4709c77cd20dc452365eb67a`
  - Размер: 4 693 699 байт

- `data/flat_v1.jsonl.dvc`
  - MD5: `39aedb3e2a416d0ac947f2091e70dc6e`
  - Размер: 4 471 067 байт

- `data/processed_v1.dvc`
  - MD5 directory hash: `21d31404f595f06c98aac3294f023896.dir`
  - Размер: 4 458 000 байт
  - Файлов: 4 (`train.jsonl`, `validation.jsonl`, `test.jsonl`, `manifest.json`)

SHA256 контрольные суммы файлов processed-v1 зафиксированы в `data/processed_v1/manifest.json`.

Split sizes: train 671, validation 75, test 93.

SHA-256:
- train: `ea96db6546e60a9d0ecd6c3265d1bc2543df6d4736079138f51fc9aee2d92464`
- validation: `e749aab13f0c735e666789de8305e004da5c360e75a96eab77ead5ff8571f45e`
- test: `20c41f3f1d659252660d22f2cfff132e5bdb2a73071cd7cc74649040ee57a308`

Сами исходные и подготовленные данные не добавляются в Git.
Внешний DVC remote отсутствует, поэтому удалённая публикация данных не выполнялась.

## Limitations

- Nested and overlapping annotations are removed in flat-v1.
- Discontinuous spans are excluded during parsing.
- The corpus is domain-specific and may contain class imbalance.
- Entity mapping merges several geographic entity types into LOC.
- The original notebook's source commit was not recorded, so its experiment provenance is not fully pinned.
- Dataset preparation alone does not reproduce model training.
