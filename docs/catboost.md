# CatBoost — Full Support Reference

## Supported inputs

| Input | Task | OMLE Op | Notes |
|---|---|---|---|
| `CatBoostClassifier` | Binary, Multiclass | `TreeEnsemble` | Task inferred from `classes_`; binary uses SIGMOID_BINARY (single score expanded to `[1-p, p]`), multiclass uses SOFTMAX |
| `CatBoostRegressor` | Regression | `TreeEnsemble` | |
| `CatBoostRegressor` with `MultiRMSE` or `MultiRMSEWithMissingValues` | Multi-target regression | `TreeEnsemble` | One tree per target (grouped by `tree_group`), no post-transform; `y_pred` has shape `[-1, n_targets]`. Not with CTR splits (see below) |
| `CatBoostClassifier` with `MultiLogloss` or `MultiCrossEntropy` | Multi-label classification | `TreeEnsemble` + `Binarizer` | An independent sigmoid per label (`SIGMOID`, not softmax); `y_prob` and `y_pred` have shape `[-1, n_labels]`, `y_pred` being 1 where the probability exceeds 0.5. The schema has one binary target per label (`y_0`, `y_1`, …). Not with CTR splits (see below) |
| `CatBoostRanker` (`YetiRank`, `YetiRankPairwise`, `PairLogit`, `QueryRMSE`, `QuerySoftMax`) | Ranking | `TreeEnsemble` | One raw score per row, converted like regression; groups matter only in training |
| `CatBoost` | Binary, Multiclass, Regression | `TreeEnsemble` | Task inferred from `loss_function` parameter |
| `.cbm` file | Same as above | `TreeEnsemble` | Loaded via `CatBoost().load_model()`; task from the loss function, classes from `classes_`. A file holds no category values: pass `X` or `categories=` for a `cat_features` model |
| `.json` file | Same as above | `TreeEnsemble` | Loaded via `CatBoost().load_model(format="json")`; as `.cbm` |

## Oblivious trees

CatBoost uses *oblivious* (symmetric) trees where all nodes at the same depth share the same split condition. Each oblivious tree is expanded into a full balanced binary tree in the OMLE representation (depth D → 2^{D+1} − 1 nodes).

For multiclass models, each oblivious tree has `n_classes` leaf values per leaf and is split into `n_classes` separate single-output trees assigned via `tree_group`.

The `scale_and_bias` field from the CatBoost JSON export is applied: leaf values are multiplied by `scale`, and non-zero `bias` values are stored as single-leaf constant trees prepended to the ensemble.

Split direction: CatBoost uses `≤ border` → left child, `> border` → right child. Missing values follow the float feature's `nan_value_treatment`: right under `AsTrue` (`nan_mode="Max"`), left under `AsFalse` (`nan_mode="Min"`, the default) and `AsIs` (no missing values in training). Batch predictions route missing values to the left correctly only with omle-runtime 0.5.4 or later; earlier releases send them right in their batch kernels.

Float features are rounded to float32 by a `Cast` node before the ensemble, as CatBoost rounds them before comparing with its float32 borders. Without it, a float64 value just above a border that rounds onto it in float32 took the other branch. omle-runtime 0.5.4 and later also round the inputs of any tree ensemble whose thresholds are float32, so models converted before this `Cast` existed are correct there too.

## Categorical features (`cat_features`)

CatBoost never stores category values in a model. It hashes each value —
CityHash64 of its string form, low 32 bits — and evaluates two kinds of split on
the hash:

| Split | CatBoost evaluates | Converted to |
|---|---|---|
| `OneHotFeature` (features with at most `one_hot_max_size` values) | `hash == value` | An indicator column: 1.0 for the matching category, 0.0 otherwise; split at 0.5 |
| `OnlineCtr` (the rest) | `ctr(hash) > border`, where `ctr` looks up the category's training counts in the model's `ctr_data` and applies `(good + prior) / (total + prior_denom)`, shifted and scaled | A column holding the CTR value per category; split at CatBoost's border |

Each categorical column feeds one `OrdinalEncoder` node with one value table per
derived column, and the `TreeEnsemble` reads the float columns followed by those.

### Combination CTRs

A CTR can also be computed over a combination of components, which CatBoost
builds by default once a model has two or more categorical features. Its key
folds, in order, the hashes of its categorical components, then numeric-condition
bits (`x > border`), then one-hot-condition bits (`category == value`). The
converter gives each component a digit:

| Component | Digit |
|---|---|
| categorical value | The category's position among the known values (unseen: one past the end) |
| numeric condition | A `Binarizer` bit on the float32-rounded feature; under `nan_mode="Max"` NaN is imputed to +inf first so it compares above every border |
| one-hot condition | The category's 0/1 indicator |

A `WeightedSum` combines the digits into one mixed-radix code per row, and an
`OrdinalEncoder` maps each code CatBoost stored to its CTR value; every other
code gets the prior-only value, as in CatBoost. To find the stored codes the
converter enumerates every combination of known values and hashes each the way
CatBoost does; more than 5,000,000 combinations for one CTR is refused. The same
coverage check applies: a stored combination no known category reproduces is a
`ValueError`.
A category the model never saw gets the value CatBoost gives it: 0.0 for a one-hot
indicator, the prior-only CTR `ctr(0, 0)` for a CTR.

**The training categories are required.** Since the model holds only hashes, the
converter hashes the category values it is given and matches them against the
model. They come from the categorical columns of `X` and from the `categories`
argument (`{column: values}`), merged. If any category seen in training is missing
— a one-hot value nothing hashes to, or a CTR table entry with no known category —
the conversion raises `ValueError` naming the feature, rather than produce a model
that treats those categories as unseen. `X` can be a sample as long as
`categories` completes it; without `X`, `categories` alone is enough.

Integer-coded categories work as integers: CatBoost hashes the string form, so `5`
and `"5"` are the same category, and the converted model accepts either.

The hash is implemented in `_cityhash.py`. CatBoost bundles CityHash 1.0.0, which
for strings over 64 bytes differs from later CityHash releases; the tests check it
against hashes CatBoost itself reports for every length class.

| CTR type | Supported |
|---|---|
| `Borders`, `Buckets`, `Counter` | Yes — the CTR types CatBoost implements on CPU |
| `FeatureFreq`, `FloatTargetMeanValue`, other GPU-only types | No: `NotImplementedError` |

## Where each node came from

Every node, the categorical encoders included, records the model in `Node.metadata` (format 0.7): `omle.source.framework` = `catboost`, `omle.source.class` = its class (`catboost.core.CatBoostClassifier`).

## Not supported

| Feature | Reason |
|---|---|
| Multi-target regression or multi-label classification with CTR splits | Such a model keeps one CTR table per target or label, but CatBoost's JSON export keys tables by feature only and keeps one. Raises `NotImplementedError`; numeric and one-hot splits convert, so retrain with `one_hot_max_size` above the categorical features' cardinality, or encode the categories in an sklearn or `category_encoders` stage. |
| Text features (`text_features`) and embedding features (`embedding_features`) | CatBoost cannot export a text-feature model to JSON, and neither kind's tokenizers, dictionaries or estimators have an OMLE equivalent. Raises `NotImplementedError` naming the columns. |
| A combination CTR over more than 5,000,000 combinations of known values | Enumerating its keys would take minutes. Raises `NotImplementedError`; retrain with a lower `max_ctr_complexity`. |
| `cat_features` models inside an sklearn `Pipeline` | `from_sklearn` delegates `CatBoostClassifier` and `CatBoostRegressor` to this converter for numeric inputs only. Convert a `cat_features` model with `from_catboost` directly, or encode the categories in an earlier sklearn or `category_encoders` stage instead. |
