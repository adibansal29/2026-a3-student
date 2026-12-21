# Implementation guide

## Problem and interfaces

Input is a set of candidate documents for one query. Each document has
precomputed numeric features; selected columns also serve as base retrieval
scores. The system must return a ranked subset of those same document IDs.
It does not retrieve new documents or require their raw text.

`submission/ranking.py` exposes three entry points:

- `prepare(model_path)` loads a previously trained native LightGBM model.
- `fuse_candidates(...)` combines the base score channels.
- `rerank_with_ltr(...)` computes the model-selected feature representation
  and applies the loaded tree ranker.

The pointwise and pairwise networks have their own staff-compatible scorer
format in `harness/neural.py`; they are evaluated separately from these tree
entry points. Failed or missing model loading raises an error rather than
silently fitting a replacement or returning an untrained score.

## Fusion and neural learning

`submission/fusion.py` implements the combination rules directly. Weighted
fusion uses nonnegative normalized weights, with stable ordering for ties.
The current policy is recorded in `configs/fusion_selected.json`.

`submission/pointwise_pairwise.py` implements squared-error pointwise loss,
the stable RankNet logistic loss, training updates and within-query preference
sampling. Tied relevance grades are not preference pairs. Sampling limits
avoid constructing every possible pair over the full dataset. Standardization
is fitted on training features and reused at validation/inference.

`scripts/train_neural.py` provides the basic CLI. Optional trainers in
`scripts/train_query_pairwise.py` and `scripts/train_bounded_pairwise.py`
explore query-balanced objectives and bounded-input networks. They export
ordinary staff-loadable MLPs. Their additional controls are experimental,
not all enabled in the basic trainer.

## LambdaMART and query-local features

`scripts/train_model.py` trains a LightGBM ranking model.
`scripts/cv_lambdamart.py` provides grouped cross-validation: documents from
one query remain together when splitting folds. `scripts/lambdamart_utils.py`
shares ranking parameters and group-size handling.

`submission/query_features.py` supports raw features and combinations of raw,
within-query rank and min-max features. It also contains an optional robust
distance view. Average-tie ranks and explicit constant-column handling avoid
arbitrary distinctions between identical observations. The selected schema
is encoded in native model feature names and recovered when loading it.

`scripts/merge_lambdamart.py` can form a fixed arithmetic mean of compatible
native rankers by combining their trees. Native exporters for symmetric-tree
and XGBoost research models are separate offline tools. Those alternative
training libraries are optional research dependencies, not dependencies of
the normal LightGBM inference path.

## Transfer recipe

`submission/recipe.py` reads the supplied train/validation files, infers the
feature width, constructs contiguous query groups and fits a size-adaptive,
regularized LambdaMART model. Shape-based work caps support repeatable resource
use. The supplied validation queries select the boosting iteration; they do
not enter the recipe's gradient fit. The recipe does not depend on MSLR
feature identities, external datasets or network access.

Synthetic sets of different widths can be generated with
`scripts/make_toy_data.py --transfer-sets`, then exercised with
`scripts/run_recipe.py`. These are interface and functional checks rather
than evidence about unseen benchmarks.

## Experiments and reproducibility

`scripts/experiment_runner.py` executes bounded, resumable offline jobs with
isolated attempts and provenance checks. `configs/` retains parameter
protocols, while `scripts/run_baselines.py` exposes baseline stages.
Fusion search, feature-group constraints, alternative tree exporters and
robustness experiments are retained as research code. Their presence does
not mean every method improved the deployed model. Some historical research
commands also require a user-supplied data/configuration or prior artifacts;
the README's basic example is the self-contained starting point.

Query-grouped validation, training-only preprocessing statistics, fixed seeds
and native reload/export tests help detect leakage and implementation errors.
Public DEV used for checkpoint/configuration selection is development data;
scores on it are not independent test estimates. A final fit that includes
DEV makes its DEV evaluation in-sample. No toy score, training fit or optional
experiment is presented here as a new hidden-test improvement.

## What is kept out of Git

The repository includes source, tests, protocols, dependency files and
assignment documentation. Generated fixtures, learned weights, downloaded
datasets, reports, score logs and submission ZIPs stay local. The README
contains commands to create the small fixtures and train models from source.
Original method attributions remain in source comments and `docs/AI_USE.md`.
