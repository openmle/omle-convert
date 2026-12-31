# LightGBM — Full Support Reference

## Supported inputs

| Input | Task | OMLE Op | Notes |
|---|---|---|---|
| `LGBMClassifier` | Binary, Multiclass | `TreeEnsemble` | Task inferred from `num_tree_per_iteration` and objective |
| `LGBMRegressor` | Regression | `TreeEnsemble` | |
| `LGBMRanker` | Regression | `TreeEnsemble` | Learning-to-rank; emits raw ranking scores |
| `lgb.Booster` | Binary, Multiclass, Regression | `TreeEnsemble` | Task inferred from dump `objective` field |
| Text file (`.txt`) | Same as above | `TreeEnsemble` | Loaded via `lgb.Booster(model_file=...)` |

## sklearn-compatible wrappers

`from_lightgbm` and `to_omle` are **not** equivalent for these wrappers, and the `ModelMetadata` records which path ran:

| Call | Path | `source_frameworks` |
|---|---|---|
| `from_lightgbm(clf)` | lightgbm-native | `["lightgbm"]` |
| `to_omle(clf)` | via `from_sklearn`, because the wrappers are sklearn `BaseEstimator`s | `["sklearn", "lightgbm" (role `"model"`)]` |

Both produce an equivalent `TreeEnsemble`, but the serialized bytes differ. Call `from_lightgbm` directly when you want the lightgbm-native path.

`to_omle` uses the LightGBM-native path instead of the sklearn path when any of the following apply:
- The model is a `Pipeline`
- The training data (`X`) is a DataFrame with `pandas.CategoricalDtype` or `object`-dtype string columns
- The underlying `Booster` dump contains `pandas_categorical` (trained with categorical features)

Decision operators (`<=`, `<`, `>=`, `>`, `==`, `!=`) are preserved from the `decision_type` field. Missing values follow `default_left`.

## Input dtypes

An `InputSpec`'s dtype is the data the model takes: the training data's dtype, from the sample `X` (a consumer converts supplied data to it). Without `X`, a float input is declared `FLOAT64`, LightGBM's own precision. Integer, boolean and string columns keep their types. A feature has its input's type.

| Scenario | `InputSpec.type.dtype` |
|---|---|
| numpy `float32` array | `FLOAT32` |
| numpy `float64` array | `FLOAT64` |
| DataFrame with mixed column dtypes | each column its own dtype |
| no `X` — model has pandas categoricals | per-column specs; categorical → `STRING` |
| no `X` — pure-numeric model | single `X` matrix at `FLOAT64` |

LightGBM computes in float64, and the ensemble's `FLOAT64` thresholds say so: a `FLOAT32` input is widened by them (exact, format 0.6.2), so the model computes as LightGBM does, with no `Cast`.

**Without X (CLI / model-file-only path):**
- *Model was trained with pandas `CategoricalDtype` columns*: LightGBM stores the full category labels in `pandas_categorical` and the feature indices in `[categorical_feature: …]` within the model text. The converter recovers this automatically — emitting per-column `InputSpec`s with `STRING` type for the categorical columns, and `LabelEncoder` nodes with the **exact category labels**. Non-categorical columns fall back to `FLOAT64` for the `InputSpec` (actual input dtype not stored in the model).
- *Pure-numeric model*: a single matrix `InputSpec` named `X` at `FLOAT64` is emitted. Per-column `InputSpec`s and actual column dtypes are only available when `X` is a DataFrame.

## DataFrame input

LightGBM accepts DataFrames directly (no `Pipeline` needed) when all columns are numeric or `pandas.CategoricalDtype`:

| Column dtype | Handling |
|---|---|
| `int`, `float32`, `float64`, `bool` | Passed directly; float columns are declared `FLOAT64` in `InputSpec` (the framework's precision), `int` and `bool` columns keep their dtype |
| `pandas.CategoricalDtype` (string) | A `LabelEncoder` node is prepended per column; categories stored as tensor entries and mapped to integer codes |
| raw `object` (string) | Raises `ValueError` — convert to `CategoricalDtype` first |

## Inside a ColumnTransformer

Pandas categorical columns produce a `LabelEncoder` node; the category labels are recovered from `pandas_categorical` in the model text. Per-column `InputSpec`s are inferred from the fitted `ColumnTransformer` even when `X` is not passed.

## Where each node came from

Each node records its source step in `Node.metadata` (format 0.7): `omle.source.framework` = `lightgbm`, `omle.source.class` = the estimator's or booster's class (`lightgbm.sklearn.LGBMClassifier`), and `omle.source.step` = its name when it is a `Pipeline` step. The label encoders of a categorical column are the estimator's; after a `ColumnTransformer` they are the transformer's (`sklearn.compose.ColumnTransformer`, its step name), and `sklearn` is listed in `metadata.source_frameworks`. The label lookup of a classifier with non-index classes is the classifier's.

## Auxiliary data (verification, warmup, sample inputs)

Pass `X` to `from_lightgbm` to populate verification, warmup, and sample-input sections (same parameters as XGBoost).

When `n_verify == n_warmup`, both sections share the same batch tensor entries (no duplication in the stored artifact).

See [Common parameters](../README.md#common-parameters) for the full auxiliary-data parameter reference.
