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

The notebook splits the 746 training documents into 671 training and 75 validation documents using a 10 percent validation split and random_state=42.

The test split is reserved for final evaluation and must not be used for model selection.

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

A copy of the manifest is stored at reports/dataset_manifest.json.

## Limitations

- Nested and overlapping annotations are removed in flat-v1.
- Discontinuous spans are excluded during parsing.
- The corpus is domain-specific and may contain class imbalance.
- Entity mapping merges several geographic entity types into LOC.
- The original notebook's source commit was not recorded, so its experiment provenance is not fully pinned.
- Dataset preparation alone does not reproduce model training.
