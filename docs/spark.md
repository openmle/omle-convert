# Spark ML — Full Support Reference

## Conversion modes

### No-JVM mode (`from_spark`)

Reads a saved `PipelineModel` or single model from disk using **pyarrow only** — no SparkSession or JVM required.  Pipeline vs single model is detected automatically from the saved metadata.

```python
from omle_convert.spark import from_spark

# PipelineModel saved to disk — auto-detected
model = from_spark("path/to/saved_pipeline", feature_names=["age", "income"])

# Single model saved to disk — also auto-detected
model = from_spark("path/to/saved_model", n_features=20)
```

### Live PySpark mode (`from_spark_live`)

Converts an **in-memory** fitted PySpark ML object. Dispatches automatically between `PipelineModel`, single models, and transformers.

omle-convert never imports `pyspark` itself — it calls `save()` on the object you hand it, so PySpark is necessarily already present if you have a model object to pass.

```python
from omle_convert.spark import from_spark_live

# Fitted PipelineModel in memory
pipeline_model = pipeline.fit(train_df)
model = from_spark_live(pipeline_model, feature_names=["age", "income"])

# Single fitted estimator already loaded via PySpark
from pyspark.ml.classification import RandomForestClassificationModel
rf = RandomForestClassificationModel.load("path/to/rf")
model = from_spark_live(rf, n_features=20)
```

The live mode saves the object to a temporary directory then delegates to the same no-JVM disk reader.  No Py4J access or active SparkSession is needed beyond the initial `save()` call.

### CLI

```bash
# PipelineModel vs single model is auto-detected from the saved metadata
omle-convert path/to/saved_model output.json

# Naming the raw feature columns
omle-convert model.zip output.omle --feature-names age,income,score

# Archive inputs (.zip or .tar.gz) are extracted automatically
omle-convert model.tar.gz output.omle
```

## Model inputs

A pipeline's raw columns are the model's inputs, named as in the DataFrame.
Numeric columns that all have one Spark SQL type (all `float`, all `double`,
all `int`, all `bigint`, …) are one input instead, as scikit-learn's `X` is:
`X`, `[-1, n]` and FLOAT64, whose features name the columns in the order the
pipeline first reads them. A `VectorAssembler` of all of them in that order is
`X` itself, with no `Concat`; a stage that reads one column alone reads it by
field (`NameRef { value: "X", field: <column> }`).

| Raw columns | Inputs |
|---|---|
| `a`, `b`, `c`, all `double` | `X` `[-1, 3]`, features `a`, `b`, `c` |
| `a`, `b` `double`, `c` `int` | `a`, `b`, `c`, each `[-1]` |
| `a` `double`, `s` `string` | `a`, `s`, each `[-1]` |

Every column stays an input of its own when:

- the columns differ in type, or one is not numeric (a string, a boolean, a vector);
- the types are unknown: a saved pipeline does not record them, so `from_spark`
  on a saved folder keeps every column, and `from_spark_live` with a `dataset`
  (which `convert()` passes) reads them from the DataFrame's schema;
- a column is read by a `FeatureHasher` (which takes strings and booleans too)
  or is an `ALSModel`'s user or item column (ids, not features);
- a stage needs a model input besides the columns, such as a GLM's `offsetCol`;
- there is only one column.

`X` is FLOAT64 whatever the columns' type, because Spark's `VectorAssembler`
reads every numeric column as a double. omle-spark (with omle-runtime 0.7.0 or
later) reads the columns `X`'s features name straight from the DataFrame, in
`X`'s order whatever their order in the DataFrame. In Python,
`omle_runtime`'s `predict` reorders a pandas DataFrame holding those columns
the same way.

## Supported stages

### Feature transformers

| Spark ML class | OMLE op | Notes |
|---|---|---|
| `StandardScalerModel` | `StandardScaler` | `withMean` / `withStd` preserved |
| `RobustScalerModel` | `RobustScaler` | `(x − median) / range`, each part per `withCentering` / `withScaling`; a zero range scales to 0, as in Spark |
| `MinMaxScalerModel` | `MinMaxScaler` | `data_max` stores `originalMax − originalMin`; feature range attrs |
| `MaxAbsScalerModel` | `MaxAbsScaler` | |
| `Normalizer` | `Normalizer` | `p` = 1, 2, ∞ as `norm` = `l1`, `l2`, `max`, any other `p` as the operator's general `p`; `zero_threshold` 0, since Spark divides any non-zero norm. Before, every Spark Normalizer ran as l2 |
| `Binarizer` | `Binarizer` | `thresholds`: shape [1] for `threshold`, one per column for `thresholds` with several `inputCols` (which need omle-runtime 0.6.0) |
| `StringIndexerModel` | `LabelEncoder` / `OrdinalEncoder` | per-column label arrays. `handleInvalid="keep"` maps an unseen label to `numLabels`; under `error` and `skip` an unseen label gives NaN (Spark raises or drops the row, which a model cannot) |
| `OneHotEncoderModel` | `OneHotEncoder` | `dropLast` attr. `handleInvalid="keep"` adds the extra category Spark adds, and maps invalid indices onto it |
| `Bucketizer` | `Bucketizer` | finite split boundaries; `QuantileDiscretizer.fit()` produces a `Bucketizer` and is therefore supported transparently. Several `inputCols` need omle-runtime 0.6.0 |
| `ImputerModel` | `Imputer` / `Derive` | strategy + surrogate values. One `Imputer` node whose output's `field_names` are the `outputCols`; a stage reading one of them on its own reads it by field (`NameRef.field`), with no `TakeSlots`. The inputs keep no missing policy: the imputed columns are values of their own, as in Spark. A non-NaN `missingValue` imputes the cells equal to it and leaves NaN alone, as Spark does (a `Derive` expression per column) |
| `TargetEncoderModel` | `OrdinalEncoder` | Spark 4.0+. Smoothed target mean per category, binary or continuous target; an unseen category gets the global mean under `handleInvalid="keep"`, NaN otherwise |
| `PolynomialExpansion` | `PolynomialFeatures` | explicit term exponents in Spark's order (grouped by the last variable's power), which differs from scikit-learn's; needs the input vector's width from an earlier stage |
| `IndexToString` | `MapValues` | index → label string, including after the estimator (`prediction` → label). An index with no label, or a missing one, gives null (Spark raises); needs omle-runtime 0.6.0 |
| `VectorSizeHint` | — | pass-through: it declares a vector's size and changes no values |
| `VectorIndexerModel` | `TakeSlots` + `OrdinalEncoder` + `Concat` | categorical features of the vector → category index, the rest unchanged; an unseen value → the number of categories under `handleInvalid="keep"`, NaN otherwise (Spark raises or drops the row) |
| `RFormulaModel` | its own stages | converts as the pipeline it saves (`StringIndexer`, `OneHotEncoder`, `Interaction`, `VectorAssembler`, …), standalone or inside a `PipelineModel`; its metadata-only stages are skipped, and so is the indexer of a string label, which is not an inference input |
| `BucketedRandomProjectionLSHModel` | `Linear` + `Derive` (floor) | hash i = floor(x·rᵢ / bucketLength). Spark's array of 1-element vectors is one row of `numHashTables` values. Only `transform` converts; the nearest-neighbour search and similarity join are dataset operations |
| `MinHashLSHModel` | `TreeEnsemble` per table + `Concat` | hash i = the smallest ((1+j)·aᵢ + bᵢ) mod p over the non-zero features j, run as a chain of `xⱼ ≠ 0` tests in order of increasing constant. Output as above; a row with no non-zero feature, which Spark rejects, gives NaN |
| `DCT` | `Linear` | orthonormal DCT-II as a fixed matrix (its transpose when `inverse`); needs the input vector's width from an earlier stage |
| `LocalLDAModel` / `DistributedLDAModel` | `LatentDirichletAllocation` | `topicDistribution`, by Spark's variational inference: per-topic prior, no iteration cap, zeros for an empty document. An online (`LocalLDAModel`) model matches Spark to float precision: the converter reproduces Spark's starting point, Breeze `Gamma(gammaShape, 1/gammaShape)` draws from a Mersenne Twister seeded with `"org.apache.spark.ml.clustering.LocalLDAModel".hashCode`, which Spark uses whatever `seed` the model was trained with; and the model names Spark's digamma (Commons Math's `Gamma.digamma`, `digamma='commons-math'`), so online models match Spark to float precision. An EM (`DistributedLDAModel`) model starts from all ones, the mean of that draw: Spark seeds an EM model's inference at random on every load, so Spark's own output moves by about 1e-5 between loads, and the conversion is that close. Needs omle-runtime 0.5.4 |
| `FPGrowthModel` | `AssociationRules` | the `prediction` column: the consequents of every rule whose antecedent the row's items contain, minus items already in the row. The model saves only its frequent itemsets; the converter rebuilds the rules as Spark does on load (`minConfidence`). The items match Spark's; their order within a row follows Spark's rule order, which comes out of a distributed join and so depends on partitioning. Verification cases built from a `dataset` hold Spark's items in the model's rule order, each item once, and the export fails if any row's items differ from Spark's. The output is padded with `""` to the number of distinct consequent items. Input: one row's items as a `str` array padded with `""` (`model.predict(np.array(rows, dtype=object))`); on Spark, omle-spark reads the `array<string>` items column and writes `array<string>` predictions, as Spark does. String items only. Needs omle-runtime 0.5.4 |
| `FeatureHasher` | `FeatureHasher` | needs omle-runtime 0.5.4. Spark's buckets exactly (MurmurHash3 of the column name, or of `name=value` for strings, booleans and `categoricalCols`; collisions add). The output is dense, `numFeatures` wide (2^18 by default: 2 MB per row). A saved model does not record which inputs are strings, so they are declared float64 and recognised at run time. A missing value is skipped, as Spark skips a null; Spark adds a NaN value instead. Categorical numeric values are keyed by Java's `Double.toString`, which Java before 19 occasionally prints with more digits |
| `Interaction` | `Concat` + `PolynomialFeatures` | every product of one element per input, Spark's order. A `StringIndexer` output is one-hot encoded over all its categories first (plus `__unknown` under `keep`), as Spark does from the column's nominal metadata |
| `PCAModel` | `Linear` | the component matrix as coefficients (no intercept: Spark's PCA does not centre) |
| `ElementwiseProduct` | `WeightedSum` | per-feature scaling vector |
| `VectorAssembler` | `Concat` | input cols → single tensor; none when its inputs are all of the matrix input `X`, in order (see [Model inputs](#model-inputs)) |
| `VectorSlicer` | `TakeSlots` | sub-vector by index list |
| `ChiSqSelectorModel` | `TakeSlots` | selected feature indices |
| `UnivariateFeatureSelectorModel` | `TakeSlots` | selected feature indices |
| `VarianceThresholdSelectorModel` | `TakeSlots` | selected feature indices |
| `SQLTransformer` | `Derive` | row-level SQL expressions compiled to expression trees; requires `sqlglot` |

### Where each node came from

Every node a stage converts to records the stage in `Node.metadata` (format 0.7): `omle.source.framework` = `spark`, `omle.source.class` = the stage's JVM class from its saved metadata (`org.apache.spark.ml.feature.PCAModel`), and `omle.source.step` = its uid. A stage that is a transform but converts to `Linear` (`PCAModel`, `DCT`, the random projections) has `task_type = TRANSFORM`.

### Stages with several columns

A stage given several `inputCols` (`Imputer`, `StringIndexer`, `OneHotEncoder`,
`Binarizer`, `Bucketizer`, `TargetEncoder`) converts to one node with one output:
an `[n, width]` tensor whose `field_names` name each column after the stage's
`outputCols`. A one-hot vector takes as many columns as it has, each named
`<outputCol>_<label>` as Spark names them, with the label a `StringIndexer` gave
its index (`__unknown` for the `handleInvalid="keep"` index), or the index itself:

| Stage | Inputs | Output | `field_names` |
|---|---|---|---|
| `Imputer(inputCols=["age", "fare"], outputCols=[…_imputed])` | `age`, `fare` | `[n, 2]` | `age_imputed`, `fare_imputed` |
| `StringIndexer(inputCols=["sex", "embarked"], outputCols=[…_indexed])` | `sex`, `embarked` | `[n, 2]` | `sex_indexed`, `embarked_indexed` |
| `OneHotEncoder(inputCols=[…_indexed], outputCols=[…_encoded])` | the indexer's `[n, 2]` | `[n, 5]` | `sex_encoded_female`, `sex_encoded_male`, `embarked_encoded_C`, … |

A later stage that reads all of a stage's output columns in order reads the
tensor itself; a `VectorAssembler` does so for each such run of its inputs, and
names every column of its own output from theirs. A stage that reads one of the
columns alone reads it by field, `NameRef { value: <tensor>, field: <column> }`
(a vector column, several slots, through a `TakeSlots` named after it). Converted on
its own, such a stage is a model with that one output. An `Imputer` with a
non-NaN `missingValue` is the exception: an expression per column, each its own
output.

### Estimators

| Spark ML class | OMLE op | Notes |
|---|---|---|
| `LogisticRegressionModel` | `Linear` | SIGMOID (binary) / SOFTMAX (multiclass); `numClasses` read from parquet data |
| `LinearRegressionModel` | `Linear` | |
| `LinearSVCModel` | `SVM` | linear kernel. No probabilities: `prediction` and `rawPrediction`, role `SCORE`, the margin `d` in one column (Spark's own `rawPrediction` column is `[-d, d]`); verified against Spark's |
| `GeneralizedLinearRegressionModel` | `Linear` + `Derive` | Every family and link. Spark's family default link is used when `link` is unset (log for poisson, logit for binomial, inverse for gamma), and tweedie's `linkPower` (default 1 − `variancePower`). Identity, log, logit, probit and cloglog are the Linear node's post_transform; inverse, sqrt and power links are in the Derive, which also clamps the mean to the family's range as Spark does. `offsetCol` becomes a model input added to the linear predictor. `linkPredictionCol` is not output. Probit is the normal CDF to full precision, where Spark's has none left below about 1e-8 (the absolute difference stays under 1e-16) |
| `DecisionTreeClassificationModel` | `TreeEnsemble` | binary: single tree; multiclass: one tree whose leaves hold the class distribution (vector leaves; no post-transform, the fractions already sum to 1) |
| `DecisionTreeRegressionModel` | `TreeEnsemble` | |
| `RandomForestClassificationModel` | `TreeEnsemble` | AVERAGE over trees; multiclass leaves hold the class distribution (vector leaves) |
| `RandomForestRegressionModel` | `TreeEnsemble` | AVERAGE aggregation |
| `GBTClassificationModel` | `TreeEnsemble` | SUM + SIGMOID; leaf values pre-multiplied by 2× tree weights to match Spark's `sigmoid(2*F)` convention |
| `GBTRegressionModel` | `TreeEnsemble` | SUM aggregation |
| `NaiveBayesModel` | `NaiveBayes` | gaussian / multinomial / bernoulli |
| `MultilayerPerceptronClassificationModel` | `NeuralNetwork` | dense layers; SOFTMAX output |
| `IsotonicRegressionModel` | `NormContinuous` | piecewise-linear interpolation between breakpoints; values outside the boundary range are clamped (`as_extreme_values`) |
| `KMeansModel` | `Clustering` | Euclidean prototype clustering |
| `BisectingKMeansModel` | `Linear` + `TreeEnsemble` | Spark's descent of the cluster tree (nearer child at each node, which is not always the nearest leaf): each choice is a half-space test on one projection of the input; euclidean and cosine |
| `FMClassificationModel` / `FMRegressionModel` | `Linear` + `PolynomialFeatures` + `Concat` + `Linear` | the pairwise term as ½·[(xV)² − x²·(V²)], so size grows linearly in the features; classifier probabilities through the sigmoid |
| `ALSModel` | `TakeSlots` + `OrdinalEncoder` (factor lookups) + `Cast` (FLOAT32) + `PolynomialFeatures` + a chain of `Sum` | prediction = userFactors[user]·itemFactors[item], standalone or in a pipeline; inputs are the user and item columns. Computed in float32 in Spark's order (`dot += u(i) * v(i)`), so predictions are bit-identical to Spark's. An unknown id gives NaN (Spark's `coldStartStrategy="nan"`; under `"drop"` Spark drops the row). `recommendFor*` is not converted |
| `AFTSurvivalRegressionModel` | `Linear` (exp) | prediction = exp(β·x + b); `quantilesCol` is not converted (warning) |
| `GaussianMixtureModel` | `Clustering` | full-covariance mixture; `prediction` and the `probability` column (the Clustering scores output), by Spark's own method: eigendecomposition with a pseudo-inverse (`factorization=EIGEN_PSEUDO_INVERSE`, so a singular covariance such as a constant feature works) and (eps + w·pdf)/Σ (`probability_epsilon`). Matches to about 1e-14; with covariances spanning many orders of magnitude to about 1e-12, LAPACK's own error on the small eigenvalues |
| `PipelineModel` | sequence of supported stages | auto-detected by `from_spark`; stages are chained in order. Stages after the estimator: `IndexToString` converts; any other is skipped with a warning, its column missing (the estimator's outputs are unaffected) |
| `SparkXGBClassifierModel` | `TreeEnsemble` | Python `xgboost.spark` API; model chunks read from `model/part-*` |
| `SparkXGBRegressorModel` | `TreeEnsemble` | Python `xgboost.spark` API; model chunks read from `model/part-*` |
| `XGBoostClassificationModel` | `TreeEnsemble` | Scala XGBoost4J API; native binary read from `data/part-*` |
| `XGBoostRegressionModel` | `TreeEnsemble` | Scala XGBoost4J API; native binary read from `data/part-*` |
| `LightGBMClassificationModel` | `TreeEnsemble` | SynapseML API. The booster is the `lightGBMBooster` ComplexParam, which SynapseML writes outside the metadata (`complexParamLocs`, normally `complexParams/lightGBMBooster`) as a Java-serialized `LightGBMBooster`; its model text is read from that file without a JVM (older saves: metadata `paramMap.modelStr`). `startIteration` / `numIterations` trim the booster to the iterations the model predicts with. Tested with SynapseML 1.1.3 |
| `LightGBMRegressionModel` | `TreeEnsemble` | As `LightGBMClassificationModel` |
| `CrossValidatorModel` | delegates to `bestModel` | extracts best inner model |
| `TrainValidationSplitModel` | delegates to `bestModel` | extracts best inner model |
| `OneVsRestModel` | `K` binary classifiers + `TakeSlots` + `Concat` + `ArgMax` | Each binary sub-model (any supported estimator) is loaded from `models/{k}/` on Spark 3 or `model_{k}/` on Spark 4; the positive-class scores are concatenated and `ArgMax` picks the winner. Spark's `OneVsRest` has no `probabilityCol`, so only a prediction is exported — unlike sklearn's OVR, there is no normalised `y_prob` |

### Text transformers

| Spark ML class | OMLE op | Notes |
|---|---|---|
| `Tokenizer` | `Tokenizer` (`lowercase=true`) | full Unicode lowercase (Java's mapping, Greek final sigma included), then split on ASCII whitespace. The empty tokens Spark keeps between consecutive spaces are dropped. Earlier runtimes lowercased ASCII only and mangled non-ASCII text in a single-byte locale |
| `RegexTokenizer` | `RegexTokenizer` | `pattern`, `gaps`, `minTokenLength`, and `lowercase` from `toLowercase`. Java's `\w` is ASCII, as the runtime's is without `(?u)`. Earlier runtimes ignored `toLowercase=false` |
| `StopWordsRemover` | `StopWordsRemover` | stop word list stored as string tensor |
| `NGram` | `NGram` | `n_min = n_max = n` |
| `CountVectorizerModel` | `CountVectorizer` | vocabulary stored as string tensor |
| `HashingTF` | `HashingVectorizer` | MurmurHash3 x86_32, `seed=42` recorded in the model, non-negative remainder; `binary` attr. Exact |
| `IDFModel` | `TfIdfTransformer` | IDF weights stored as float tensor |
| `Word2VecModel` | `Word2Vec` | vocabulary + embedding matrix; `pooling=average` |

## SQLTransformer — supported SQL

`SQLTransformer` compiles a `SELECT ... FROM __THIS__` statement to one `Derive` node per computed column. Uses `sqlglot`, which ships with omle-convert. It converts as a stage of a `PipelineModel`; a standalone `SQLTransformer` save is not converted.

For `SQLTransformer`-only pipelines, the input column names are inferred from the column references in the SQL expression — `feature_names` does not need to be passed explicitly.

**Supported:**

| Category | SQL syntax |
|---|---|
| Arithmetic | `+` `-` `*` `/` `%` unary `-` |
| Comparison | `=` `!=` `<>` `<` `<=` `>` `>=` (strings compare as strings) |
| Boolean | `AND` `OR` `NOT` · `x IN (a, b, …)` |
| Math | `ABS` `SQRT` `EXP` `EXPM1` `LN` `LOG` `LOG2` `LOG10` `LOG1P` `FLOOR` `CEIL` `CEILING` `ROUND` `BROUND` `RINT` `SIGN` `POW` `POWER` `HYPOT` `GREATEST` `LEAST` `NEGATIVE` `POSITIVE` |
| Trigonometric | `SIN` `COS` `TAN` `ASIN` `ACOS` `ATAN` `SINH` `COSH` `TANH` |
| String | `CONCAT` `LOWER` / `LCASE` `UPPER` / `UCASE` `TRIM` `SUBSTRING` `SUBSTR` `REPLACE` `LENGTH` / `CHAR_LENGTH` |
| Conditional | `IF(cond, t, f)` · `CASE WHEN … THEN … [ELSE …] END` · `COALESCE(…)` |
| Null | `IS NULL` · `IS NOT NULL` · `ISNAN` |
| Type cast | `CAST(x AS type)` and the function forms (`INT(x)`, `DOUBLE(x)`, …): integer types truncate toward zero, `BOOLEAN` is `x != 0`, others pass the value through |
| Star | `SELECT *` — all input columns pass through |

String expressions, and `SINH` `COSH` `EXPM1` `RINT` `HYPOT` `LOG1P`, need omle-runtime 0.5.4; earlier runtimes return NaN for string functions. `LENGTH` and `SUBSTRING` count characters (code points); `LOWER` / `UPPER` map all of Unicode, as Spark does, Greek final sigma included.

Spark's semantics are kept where the spec's functions differ:

- `SUBSTRING(s, pos[, len])` is 1-based in Spark, 0 meaning 1, with a negative `pos` counting from the end; it is rewritten to the spec's 0-based `substring`, with the position computed from `length(s)` when it is negative or not a literal.
- `IF` and `CASE WHEN` take the else branch when the condition is null, where the spec's `if` gives null: the condition is wrapped in `coalesce(condition, false)`.
- `%` and `MOD` keep the sign of the dividend, as the spec's `mod` does.

`ROUND(x, d)` rounds half away from zero and `BROUND(x, d)` half to even, at `d` decimal places (negative `d` rounds to tens, hundreds, …). They are computed as `round(x·10^d) / 10^d`; Spark rounds the decimal form of `x`, so a value whose double lies just below a tie (`ROUND(1.005, 2)`: Spark 1.01, the conversion 1.0) can round the other way. The scale must be a literal.

**Not supported (out of scope):** aggregations (`SUM`/`COUNT` with `GROUP BY`), `WHERE` filters, window functions, `JOIN`s, subqueries, `REGEXP_REPLACE`, `RLIKE`, `LOG(base, x)` with a non-literal base, `CAST` of a string to a number.

## Not yet supported

### Other

| Spark ML class | Reason / notes |
|---|---|
| `PowerIterationClustering` | Not a model: it clusters a graph it is given and saves nothing that predicts |
