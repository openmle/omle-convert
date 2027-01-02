# OMLE Convert

[![PyPI](https://img.shields.io/pypi/v/omle-convert.svg)](https://pypi.org/project/omle-convert/)
[![Tests](https://github.com/openmle/omle-convert/actions/workflows/test.yml/badge.svg)](https://github.com/openmle/omle-convert/actions/workflows/test.yml)

Convert trained ML models and pipelines from scikit-learn, Spark ML, statsmodels, XGBoost, LightGBM and CatBoost into the OMLE interchange format (`.omle`).

```text
scikit-learn ─┐
Spark ML ─────┤
statsmodels ──┤
XGBoost ──────┤
LightGBM ─────┼──► omle-convert ──► OMLE (.omle)
CatBoost ─────┤
... ──────────┘
```

## Installation

```bash
pip install omle-convert
```

That is the whole installation. The ML frameworks are **not** dependencies:
converters load them dynamically at call time, so you bring the framework that
produced your model. Converting an XGBoost model means `xgboost` is already in
your environment by definition; pinning it here would only invite version
conflicts.

What does get installed is omle-convert's own machinery — `numpy` and
`pandas`, plus `pyarrow` and `sqlglot` for reading saved Spark ML directories
without a SparkSession or JVM.

## Versions

omle-convert states no OMLE versions of its own.
- **Format version:** a converted model declares the format of the installed
  `omle` package (`omle.FORMAT_VERSION`, which matches the header of
  `omle.proto`).
- **Namespace versions:** its namespace imports carry the versions in `omle`'s
  registries.
- **Producer version:** `ModelMetadata.producer_version` and
  `omle_convert.__version__` are this package's installed version.

Score with an omle-runtime that reads the same format
(`omle_runtime.FORMAT_VERSION`). An older one still loads the model; without
verification cases it warns that results may differ.

---

## Unified API (`to_omle`, `export_omle`)

A single entry point that auto-detects the framework from the object or file path.

**Pipelines convert whole, not just the estimator.** The preprocessing fitted
alongside a model is part of the prediction, so every stage becomes a node in one
graph and the `.omle` file reproduces the same end-to-end computation:

```python
from omle_convert import to_omle, export_omle

# A fitted sklearn Pipeline — one node per stage
model = to_omle(pipeline, X=X_test)

# A bare estimator works too — it just produces a single-node graph
model = to_omle(estimator, X=X_test)

# A live PySpark PipelineModel
model = to_omle(pipeline_model, dataset=train_df)

# Fitted statsmodels results, the formula included
model = to_omle(smf.glm("claims ~ C(region) + np.log(age)", df,
                        family=sm.families.Poisson()).fit(), X=df)

# Pass a file path — extension determines the converter
model = to_omle("model.json")       # XGBoost (or CatBoost JSON — auto-detected by content)
model = to_omle("model.cbm")        # CatBoost native binary
model = to_omle("model.txt")        # LightGBM
model = to_omle("pipeline.joblib")  # sklearn — any estimator or Pipeline
model = to_omle("pipeline.pkl")     # sklearn pickle
model = to_omle("saved_pipeline/")  # Spark ML PipelineModel directory

# Convert and save in one step
export_omle(pipeline, "output.omle", X=X_test)
```

**Checked against the source model.** Given a sample (`X` or `dataset`), the
converted model carries verification cases: the source model's outputs on it.
When omle-runtime is installed, `to_omle` and `export_omle` load the model into
it, which runs them, and raise `ConversionError` if an output differs, so a
conversion that would predict differently fails here rather than in
production. Pass `check=False` to skip it.

**Strict conversion.** A part of the model the converter leaves out (a
pipeline stage after the estimator, an output column) or a setting the
runtimes evaluate differently is a `ConversionWarning`. With `strict=True` it
is an error instead:

```python
model = to_omle(pipeline_model, dataset=train_df, strict=True)
```

**A report of the conversion.** `convert_with_report` returns the model and a
machine-readable report: each part of the source model (its framework, class
and step) and the nodes it became, the `ConversionWarning`s raised, and the
number of verification cases. The check after export also compares each
verification output with the declared output (its name, type and columns).

```python
model, report = convert_with_report(pipeline, X=X_test)
```

Sample data is named for its framework — `X` for the array-based converters
(scikit-learn's convention) and `dataset` for PySpark (matching `fit(dataset)`).
`to_omle` and `export_omle` accept **either**, so the unified entry points
stay uniform even though the framework-specific functions keep their native
spelling:

```python
to_omle(spark_model, X=train_df)   # same as dataset=train_df
to_omle(sklearn_model, dataset=X)     # same as X=X
```

**CLI** — framework is always auto-detected; no subcommand needed:

```bash
omle-convert model.json     output.omle   # XGBoost or CatBoost JSON
omle-convert model.ubj      output.omle   # XGBoost UBJSON
omle-convert model.txt      output.omle   # LightGBM text (.bin too)
omle-convert model.cbm      output.omle   # CatBoost binary
omle-convert model.joblib   output.omle   # any pickled estimator (joblib)
omle-convert model.pkl      output.omle   # any pickled estimator (pickle)
omle-convert saved_model/   output.omle   # Spark ML directory
omle-convert model.zip      output.omle   # Spark ML archive (.tar.gz, .tgz)
```

Both XGBoost and CatBoost write `.json`, so that extension is disambiguated by
content rather than by name. A pickle carries whatever estimator was saved —
sklearn, xgboost, lightgbm or catboost — and dispatches on the unpickled object.

---

## Supported frameworks

Each converter handles a **pipeline** as readily as a bare estimator. Preprocessing
stages become graph nodes alongside the model, so the artifact reproduces the whole
fit-time transform chain rather than just the final predictor.

Counts are source classes with a converter. Follow the reference for the per-class
table — what each maps to, the attribute-level notes, and what is explicitly not
supported.

| Framework | Entry points | Estimators | Preprocessing | Reference |
|---|---|---|---|---|
| scikit-learn | `from_sklearn` | **122** — 91 direct, 21 meta (voting, stacking, bagging, boosting, multi-output, chains, OVR, OVO, output codes, calibration, thresholds, RFE, target transforms), 10 delegated to the xgboost/lightgbm/catboost converters; plus the search CVs, RANSAC, self-training and `FrozenEstimator`, converted as the estimator they wrap; a transformer alone converts too | **79** — 55 transformers, 11 selectors, 9 `category_encoders` (last row), 4 text vectorizers | [docs/sklearn.md](https://github.com/openmle/omle-convert/blob/main/docs/sklearn.md) |
| Spark ML | `from_spark`, `from_spark_live` | **33** — 29 direct (every saved Spark ML model class, LDA, ALS, FPGrowth, FM and AFT among them; 6 third-party: `xgboost.spark`, XGBoost4J, SynapseML LightGBM), 4 meta (`PipelineModel`, `CrossValidatorModel`, `TrainValidationSplitModel`, `OneVsRestModel`) | **37** — 29 feature transformers (`RFormula`, `FeatureHasher`, `Interaction`, LSH, `VectorIndexer`, `DCT` among them), 8 text; `SQLTransformer` compiles to `Derive` nodes via `sqlglot` | [docs/spark.md](https://github.com/openmle/omle-convert/blob/main/docs/spark.md) |
| statsmodels | `from_statsmodels` | **23** — `OLS`, `WLS`, `GLS`, `GLSAR`, `RLM`, `QuantReg`; `GLM`, `GEE` and `GLMGam` with every family and link; `Logit`, `Probit`, `MNLogit`, `OrderedModel`; `Poisson`, `NegativeBinomial`, `NegativeBinomialP`, `GeneralizedPoisson`, the 3 zero-inflated models, `HurdleCountModel`; `MixedLM` (random effects optional); `PHReg`; offset and exposure as inputs; prediction intervals | formulas (patsy and formulaic): numeric and categorical terms, any contrast, interactions, `I()` and numpy functions, `center`/`scale`/`standardize`, `bs`, `cr`/`cc`/`cs` splines, `poly`, column by column as `Derive` nodes | [docs/statsmodels.md](https://github.com/openmle/omle-convert/blob/main/docs/statsmodels.md) |
| XGBoost | `from_xgboost`, `from_xgboost_json` | **5** sklearn wrappers (incl. `XGBRF*`, `XGBRanker`), plus `xgb.Booster` and `.json` | categorical columns only — a `LabelEncoder` or `OrdinalEncoder` node per column | [docs/xgboost.md](https://github.com/openmle/omle-convert/blob/main/docs/xgboost.md) |
| LightGBM | `from_lightgbm`, `from_lightgbm_text` | **3** sklearn wrappers (incl. `LGBMRanker`), plus `lgb.Booster` and `.txt` | categorical columns only — a `LabelEncoder` node per column | [docs/lightgbm.md](https://github.com/openmle/omle-convert/blob/main/docs/lightgbm.md) |
| CatBoost | `from_catboost`, `from_catboost_file` | **3** — `CatBoostClassifier`, `CatBoostRegressor`, bare `CatBoost`, plus `.cbm` and `.json` | `cat_features`: one-hot splits and CTRs, single-feature and over combinations of categorical, numeric and one-hot conditions, as `OrdinalEncoder` value tables; needs the training categories (`X` or `categories=`) | [docs/catboost.md](https://github.com/openmle/omle-convert/blob/main/docs/catboost.md) |
| category_encoders | via `from_sklearn` | not applicable — encoders only | **9** target-statistic and lookup encoders; 8 lower to `OrdinalEncoder` with an explicit value table, `TargetEncoder` to its own op | [docs/category_encoders.md](https://github.com/openmle/omle-convert/blob/main/docs/category_encoders.md) |

XGBoost, LightGBM and CatBoost have no general preprocessing of their own (beyond
their native categorical handling above) — put them inside an sklearn `Pipeline` or
a Spark `PipelineModel` and the surrounding stages convert through those converters. `category_encoders` is the mirror image: not an entry
point at all, its transformers convert as pipeline stages via `from_sklearn`.

## Common parameters

Most converter entry points accept these keyword arguments:

| Parameter | Type | Default | Converters | Description |
|---|---|---|---|---|
| `feature_names` | `list[str] \| None` | `None` | sklearn, XGBoost, LightGBM, CatBoost, Spark | Input column names. Inferred from the model when possible. |
| `target_name` | `str` | `"y"` | sklearn, XGBoost, LightGBM, CatBoost, Spark | Target variable name in `ModelSchema`. |
| `class_labels` | `list \| None` | `None` | sklearn, XGBoost, LightGBM, CatBoost, Spark | Class label strings. Inferred from `classes_` when available. |
| `model_name` | `str` | `""` | all | Human-readable name stored in `ModelMetadata.name`. |
| `model_version` | `str` | `""` | all | Version string for the model artifact (e.g. `"1.0.0"`). |
| `copyright` | `str` | `""` | all | Copyright notice stored in `ModelMetadata.copyright`. |

### Auxiliary-data parameters

Accepted by every live-object converter — sklearn, XGBoost, LightGBM, CatBoost
and `from_spark_live`. `from_spark` reads an artifact off disk with no model to
score, so it takes none of them.

| Parameter | Type | Default | Description |
|---|---|---|---|
| `X` | array-like \| `None` | `None` | Sample data for schema inference, verification, warmup, and sample inputs. When a DataFrame is provided, per-column `InputSpec`s are generated. Omitting infers inputs from the fitted transformer when possible. Its dtype does not set the model's precision: float inputs are declared at the framework's precision. |
| `dataset` | Spark `DataFrame` \| `None` | `None` | The `from_spark_live` equivalent of `X`. `model.transform(dataset)` is called to obtain expected outputs. `to_omle` and `export_omle` accept either name and forward the one the converter expects. |
| `n_verify` | `int \| float` | `10` | Rows for verification (int = absolute, float = fraction of `len(X)`). `0` skips. |
| `n_warmup` | `int \| float` | `10` | Rows for warmup. Same int-or-float semantics. `0` skips. |
| `n_warmup_repeat` | `int` | `3` | Repeat count stored in the warmup case. |
| `n_sample` | `int` | `3` | Single-row sample inputs to store. `0` skips. |
| `verify_atol` | `float` | `1e-4` | Absolute tolerance for verification output comparison. |
| `verify_rtol` | `float` | `1e-4` | Relative tolerance for verification output comparison. |
| `random_state` | `int \| None` | `None` | Seed for random row selection. `None` uses the first N rows. |

---

## Model operator bodies

**Model operators** (carry a `task_type` field)

| Operator | Used for |
|---|---|
| `TreeEnsemble` | Random forests, gradient boosting, XGBoost, LightGBM, CatBoost, Spark RF/GBT/XGBoost/LightGBM |
| `Tree` | Single decision tree — sklearn `DecisionTreeClassifier/Regressor` |
| `Linear` | Linear/logistic regression, Ridge, Lasso, ElasticNet, SGD, Spark linear models |
| `NaiveBayes` | GaussianNB, MultinomialNB, BernoulliNB, ComplementNB, CategoricalNB, Spark NaiveBayes |
| `Clustering` | KMeans, MiniBatchKMeans, BisectingKMeans, MeanShift, AffinityPropagation, Birch, GaussianMixture, BayesianGaussianMixture, QuadraticDiscriminantAnalysis, NearestCentroid (sklearn), Spark KMeans, Spark GaussianMixture |
| `SVM` | SVC, SVR, LinearSVC, LinearSVR, NuSVC, NuSVR, Spark LinearSVC |
| `NeuralNetwork` | MLPClassifier/Regressor, Spark MultilayerPerceptronClassifier |
| `KNN` | KNeighborsClassifier/Regressor, RadiusNeighborsClassifier/Regressor |
| `AnomalyDetection` | IsolationForest, LocalOutlierFactor (novelty=True), EllipticEnvelope, OneClassSVM, SGDOneClassSVM |

**Preprocessing operators**

| Category | Operators |
|---|---|
| Scaling | `StandardScaler`, `MinMaxScaler`, `RobustScaler`, `MaxAbsScaler`, `Normalizer` |
| Encoding | `OrdinalEncoder` (also used for category_encoders lookup-table encoders), `LabelEncoder`, `LabelBinarizer`, `OneHotEncoder` |
| Imputation | `Imputer`, `KNNImputer`, `MissingIndicator` |
| Binarization / binning | `Binarizer`, `Bucketizer`, `Discretizer`, `NormContinuous` |
| Decomposition | `PCA`, `TruncatedSVD`, `KernelPCA`, `SparsePCA`, `NMF`, `FastICA`, `FactorAnalysis`, `LatentDirichletAllocation` |
| Feature engineering | `PolynomialFeatures`, `SplineTransformer`, `PowerTransformer`, `QuantileTransformer`, `TargetEncoder` |
| Graph utilities | `Concat`, `Cast`, `Identity`, `Derive`, `TakeSlots`, `Composite`, `SoftVote`, `WeightedSum` |

**`Derive` node functions**

`Derive` is the expression node emitted by sklearn `FunctionTransformer` and Spark `SQLTransformer`. When the input is a matrix, the expression is evaluated column-by-column and the results are assembled back into a matrix of the same shape — no intermediate `TakeSlots`/`Concat` nodes are needed. Supported functions:

| Category | Functions |
|---|---|
| Arithmetic | `add`, `sub`, `mul`, `div`, `floordiv`, `mod`, `neg`, `abs`, `pow`, `sum`, `avg`, `product` |
| Math | `sqrt`, `exp`, `expm1`, `log`, `log2`, `log10`, `ln1p`, `floor`, `ceil`, `round`, `rint`, `sign`, `hypot`, `min`, `max`, `clip`, `threshold` |
| Trigonometric | `sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `sinh`, `cosh`, `tanh` |
| Statistical | `erf`, `normalCDF`, `normalPDF`, `normalIDF`, `stdNormalCDF`, `stdNormalPDF`, `stdNormalIDF` |
| Date / time | `dateDaysSinceYear`, `dateSecondsSinceYear`, `dateSecondsSinceMidnight` |
| Comparison | `equal`, `not_equal`, `less_than`, `less_or_equal`, `greater_than`, `greater_or_equal` |
| Null / missing | `is_missing` / `isnull`, `is_not_missing`, `coalesce` |
| Boolean | `and`, `or` (three-valued), `not`, `xor` |
| Conditional / mapping | `if`, `map_values` |
| Membership | `in`, `not_in` |
| String | `concat`, `substring` (0-based), `replace`, `length`, `lower`, `upper`, `trim` |
| Cast | `cast(x, 'INT64' \| 'FLOAT32' \| 'FLOAT64' \| 'BOOL' \| 'STRING' \| …)` |

The registry, [omle.functions](https://github.com/openmle/omle/blob/main/docs/reference/functions/omle.functions.md), defines each one, nulls included.

### Output types

Model-level `OutputSpec`s follow the task, not the source framework:

| Task | Output | Role | dtype | Shape |
|---|---|---|---|---|
| Binary classification | `y_pred` | `PREDICTION` | `INT64` | `[-1]` |
| | `y_prob` | `PROBABILITY` | `FLOAT64` | `[-1, 2]` |
| Multiclass classification | `y_pred` | `PREDICTION` | `INT64` | `[-1]` |
| | `y_prob` | `PROBABILITY` | `FLOAT64` | `[-1, n_classes]` |
| Regression | `y_pred` | `PREDICTION` | `FLOAT64` | `[-1]` |
| Clustering | `cluster_id` | `ENTITY_ID` | `INT32` | `[-1]` |
| Anomaly detection | `anomaly_score` | `SCORE` | `FLOAT64` | `[-1]` |

`y_pred` is an `INT64` array of class labels for every classifier, binary and
multiclass alike. Cases worth knowing:

| Case | Behaviour |
|---|---|
| `y_prob` on binary classifiers | Always `(n, 2)` — column 0 is P(class=0), column 1 is P(class=1) — matching sklearn's native `predict_proba` exactly. Holds for trees, forests, linear models, SVMs, MLP, KNN and meta-estimators (OVR, `VotingClassifier`, `StackingClassifier`). |
| Input dtype and precision | An `InputSpec`'s dtype is the data the model takes, the dtype of the training data `X` (without `X`, the framework's own precision). The precision the model computes in is the source framework's, step by step, carried by each step's constants (format 0.6.2): `FLOAT64` ones widen float32 data (LightGBM, liblinear), `FLOAT32` ones make a step compute in float32 (scikit-learn's scalers and linear models on float32 data) or round its inputs (the thresholds of scikit-learn's trees, XGBoost, CatBoost). No `Cast` is needed for it. See [docs/precision.md](docs/precision.md). |
| Clustering | Emits `cluster_id` instead of `y_pred`, in both the sklearn and Spark converters. The C++ runtime returns an `int32` numpy array directly. A Gaussian mixture also emits `probability` (`predict_proba`, Spark's `probability` column), the Clustering scores output. |
| `LinearSVC` | No probability calibration: `y_prob` carries raw decision-function values, and `y_pred` is the sign of the decision function (threshold 0). |

Individual nodes carry their own `TensorType` annotations — see
[output type annotations](https://github.com/openmle/omle-convert/blob/main/docs/sklearn.md#output-type-annotations).

---

### Node naming

| Framework | Context | Node name |
|---|---|---|
| sklearn / XGBoost / LightGBM / CatBoost | Standalone model | `{estimator_snake}` — e.g. `random_forest_classifier`, `xgb_classifier` |
| sklearn / XGBoost / LightGBM / CatBoost | Inside a `Pipeline` step named `clf` | `clf_{estimator_snake}` — e.g. `clf_random_forest_classifier` |
| sklearn / XGBoost / LightGBM / CatBoost | Preprocessing step | `{step_name}_{transformer_snake}` — e.g. `step0_scaler_standard_scaler` |
| XGBoost | Native booster | `xgb_booster` |
| LightGBM | Native booster | `lgb_booster` |
| Spark ML | Any model | snake-cased estimator class — e.g. `random_forest_classification_model`, `k_means_model` |

### Tensor storage (inline vs. tensor entries)

Model-body parameters (coefficients, split thresholds, leaf values, etc.) are stored inline in the `TensorValue` when the tensor has at most `OMLE_INLINE_TENSOR_LIMIT` elements (default 100). Larger tensors are promoted to named `TensorEntry` records and referenced via `TensorRef`. Set the environment variable to tune the cutoff:

```bash
OMLE_INLINE_TENSOR_LIMIT=0   # always use tensor entries (never inline)
OMLE_INLINE_TENSOR_LIMIT=-1  # always inline (no tensor entries)
OMLE_INLINE_TENSOR_LIMIT=500 # inline up to 500 elements
```

This applies to all converters: sklearn, XGBoost, LightGBM, and Spark ML.

## Contributing

See [CONTRIBUTING.md](https://github.com/openmle/omle-convert/blob/main/CONTRIBUTING.md) for development setup and the checks a
change needs to pass, and [CODE_OF_CONDUCT.md](https://github.com/openmle/omle-convert/blob/main/CODE_OF_CONDUCT.md) for community
expectations.

## License

[Apache License 2.0](https://github.com/openmle/omle-convert/blob/main/LICENSE)
