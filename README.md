# Rank Fusion and Learning to Rank

COL764 Assignment 3 compares three ways to improve document ranking: combining
existing retrieval scores, learning a neural relevance scorer, and training a
LambdaMART tree ranker. It also includes a reusable training recipe for new
ranking datasets whose feature count is unknown in advance.

This repository contains the implemented algorithms, training and evaluation
tools, tests, and assignment requirements. The full problem statement is in
[a3-rankfusion-LTR.pdf](a3-rankfusion-LTR.pdf).

## What was implemented

- **Rank fusion:** reciprocal rank fusion, min-max CombSUM, CombMNZ and
  nonnegative weighted fusion.
- **Pointwise learning:** a plain ReLU MLP trained on relevance grades with
  squared-error loss.
- **Pairwise learning:** RankNet with numerically stable pair loss and sampled
  preferred-document pairs from the same query. Optional trainers add
  relevance-gap or nDCG-based weighting and query-balanced updates.
- **Tree ranking:** LightGBM LambdaMART training, query-grouped cross-validation,
  feature transforms and native-text model loading.
- **Transfer training:** a deterministic, resource-bounded recipe that handles
  varying feature widths and writes a model the same inference code can load.

## How the pieces fit together

```text
Supplied candidate documents
  |-- base retrieval scores --> normalized weighted fusion --> ranked documents
  |-- numeric features -----> pointwise / RankNet MLP -------> ranked documents
  `-- numeric features -----> query feature views + trees ---> ranked documents
```

These are separate ranking approaches used for comparison. Neural scores are
not automatically fed into the tree ranker or mixed into the fusion scores.

The fusion entry point currently uses min-max CombSUM with weights `0.375`
for whole-document BM25, `0.25` for title BM25 and `0.375` for Dirichlet LMIR.
The JM LMIR channel has weight zero. The policy was selected using TRAIN
queries; its configuration is retained in
[`configs/fusion_selected.json`](configs/fusion_selected.json).

For learned ranking, preprocessing can add each feature's **within-query rank
and min-max position** alongside its raw value. These statistics use only the
current candidate query. Native model feature names record the schema, so
training and inference apply the same transform. The plain neural trainers
instead use training-fitted standardization.

## Start reading here

- [`submission/ranking.py`](submission/ranking.py): model loading, fusion and
  tree-reranking entry points.
- [`submission/fusion.py`](submission/fusion.py): score-combination formulas.
- [`submission/pointwise_pairwise.py`](submission/pointwise_pairwise.py): neural
  losses, pair sampling, updates and training loops.
- [`submission/query_features.py`](submission/query_features.py): query-local transforms.
- [`submission/recipe.py`](submission/recipe.py): training on an unfamiliar feature layout.
- [`docs/IMPLEMENTATION.md`](docs/IMPLEMENTATION.md): training workflow,
  experimental extensions, validation choices and important limitations.

## Setup and a runnable example

Use Python 3.12 for the pinned development dependencies:

```sh
python -m venv .venv
# Windows (PowerShell): .\.venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements-dev.txt

python scripts/make_toy_data.py --out data/toy
python scripts/make_toy_data.py --out data/toy_transfer --transfer-sets --n-vali 50
python scripts/train_model.py --train data/toy --out submission/model.txt --trees 30
python scripts/train_neural.py --kind both --train data/toy --dev data/toy --out-dir submission
python -m pytest -q
python -m harness.run_harness --features data/toy/vali.txt --model submission/model.txt
```

The example generates local test data and weights, then runs the tests and
harness. It demonstrates the code path; it does not recreate a leaderboard
model or establish real-data accuracy. `requirements.txt` preserves the
original runtime/grading dependency contract.

For released MSLR TRAIN/DEV data, follow [data/README.md](data/README.md) and
[docs/DATA.md](docs/DATA.md). Training scripts accept data paths and parameters
through their CLI options. The withheld test split is not part of the project.

## Repository map

- `submission/`: algorithms and inference interfaces.
- `scripts/`: data preparation, training, cross-validation and model export.
- `harness/`, `tests/`: evaluator and implementation checks.
- `configs/`: parameter protocols for the experiment tooling.
- `docs/`: implementation guide, formulas, interfaces and requirements.

The [interface contract](docs/SUBMISSION_INTERFACE.md),
[RankNet primer](docs/RANKNET_PRIMER.md),
[transfer requirements](docs/TRANSFER_TRACK.md) and
[original starter guide](docs/STARTER_README.md) give additional context.
Reports, trained weights, generated datasets, old score histories and local
environments are excluded from Git. All training and inference source remains.
