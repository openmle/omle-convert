# Numeric precision by framework

The precision a framework computes in depends on the data it is given: the
dtype of the training data, the dtypes of a DataFrame's columns together, and
sometimes the dtype of the data given at predict time. An OMLE model fixes it
once: an `InputSpec` declares the training data's dtype, a consumer converts
whatever it is given to that dtype, and from format 0.6.2 each step's
floating-point constants set the precision it computes in, widening or
narrowing the data they meet (see omle's `docs/README.md`, "Numeric
Precision"). To reproduce a framework, the converter writes each step's
constants at the precision the framework used for it, with no `Cast`.

This page records what each framework does, measured, not read from its
documentation. Every row was fitted on the same data in each input dtype,
converted with `to_omle`, run by omle-runtime and compared with the
framework's own output, value by value. "OMLE" gives the result with the
converter for format 0.6.2, and before it (0.6.1, which widened float32 data
with a `Cast`) where that differed.

Measured with scikit-learn 1.9.1, XGBoost 3.2.0, LightGBM 4.7.0, CatBoost
1.2.10, statsmodels 0.15.0, PySpark 4.3.0, NumPy 2.4.6 and pandas 3.1.2.

## Scenarios

| # | Data | Why it matters |
|---|---|---|
| 1 | float32 | Some frameworks keep float32 and compute in it, some widen it to float64, some narrow everything to float32 regardless |
| 2 | float64 | Most compute in float64; tree libraries that work in float32 narrow it |
| 3 | integers that float32 holds exactly (up to 2^24 = 16 777 216) | Converted to float64 (scikit-learn, statsmodels, Spark, LightGBM) or float32 (trees, XGBoost, CatBoost); either is exact |
| 4 | integers above 2^24 (IDs, large counts, census weights) | A framework that narrows to float32 rounds them; the model must round them the same way, before the comparison |
| 5 | a DataFrame mixing column dtypes | scikit-learn computes in the NumPy result type of the columns a step receives: float32 with int64 gives float64, float32 with bool stays float32. Each `ColumnTransformer` branch has its own |
| 6 | fitted on one dtype, given another at predict time | scikit-learn's transformers and linear models compute at the caller's dtype: a scaler fitted on float64 and given float32 data casts its parameters to float32. OMLE computes at the `InputSpec` dtype whatever the caller gives, by design, so it reproduces the framework on data of the training dtype only |
| 7 | pandas nullable (`Float32`, `Int64`) and bool columns | Nullable columns reach scikit-learn as float64; bool joins float32 without widening it |

## What each framework computes in

"Params" is the dtype of the stored fitted values. "Computes in" is measured:
whether the output on the data equals, bit for bit, the output on the same
data widened to float64.

### scikit-learn

| Estimators | float32 data | float64 data | Integer data | Params | OMLE |
|---|---|---|---|---|---|
| `StandardScaler`, `MinMaxScaler`, `MaxAbsScaler`, `RobustScaler`, `Normalizer`, `PowerTransformer`, `QuantileTransformer`, `PolynomialFeatures`, `SplineTransformer`, `PCA`, `TruncatedSVD` | float32: parameters are cast to the data's dtype at transform time | float64 | float64 | float32 when fitted on float32, except `StandardScaler` (`mean_`, `scale_`), `QuantileTransformer` (`quantiles_`) and `RobustScaler` (`scale_`), stored float64 and cast to float32 at transform time | float32 data: within an ulp or two of float32 (PCA, PolynomialFeatures, MaxAbsScaler exact; StandardScaler 95% of values exact), where 0.6.1 was widened to float64, 1e-7 off and no value exact. The rest is the order of float32 operations: scikit-learn's `X * scale_ + min_` for MinMaxScaler, its row norms for Normalizer. Exact on float64 and integers |
| `KBinsDiscretizer`, `Binarizer`, `SimpleImputer` | exact: they compare or copy | exact | exact | float64 | Exact |
| `LinearRegression`, `Ridge`, `Lasso`, `LogisticRegression`, `RidgeClassifier` | float32: `coef_` is float32 | float64 | float64 | the training data's dtype | float32 data: computed in float32, within an ulp or two of scikit-learn's float32 BLAS sums (about 30% of values exact; 0.6.1: 0%) |
| `LinearSVC`, `SVC`, `SVR` (liblinear, libsvm) | float64: converted internally | float64 | float64 | float64 | Exact to rounding (SVC's kernel about 1e-12 relative) |
| `DecisionTree*`, `RandomForest*`, `ExtraTrees*`, `GradientBoosting*`, `IsolationForest` | the features are rounded to float32 before each comparison; leaves summed in float64 | same: narrowed to float32 | same: integers above 2^24 are rounded | thresholds and leaves float64 | Exact, including integers above 2^24 |
| `HistGradientBoosting*` | float64: X is converted | float64 | float64 | float64 bin thresholds | Exact |
| `KNeighbors*` | distances in the data's dtype | float64 | float64 | the training data | Converted at FLOAT64 (its targets are float64): matched to 1e-16 in these runs; neighbours at nearly equal distances could be ordered differently |
| `GaussianNB`, `MLPClassifier`, `MLPRegressor`, `KMeans`, `GaussianMixture` | float32 | float64 | float64, but see `GaussianMixture` below | the training data's dtype | float32 data: computed in float32. GaussianNB and GaussianMixture stay about 3e-6 off (their log-likelihood sums), MLPClassifier 2e-4 on this unscaled data; an MLPRegressor on inputs of magnitude 1e5 still fails its own verification, its float32 sums differing in order |

### Boosting libraries

| Framework | float32 data | float64 data | Integer data | Params | OMLE |
|---|---|---|---|---|---|
| XGBoost | float32: every feature is narrowed | narrowed to float32 | narrowed to float32; above 2^24 rounded | thresholds and leaves float32; output float32 | Exact |
| LightGBM | read as float64 | float64 | float64 | thresholds and leaves float64 | Exact. Its FLOAT64 thresholds widen float32 data, so 0.6.2 has no `Cast` |
| CatBoost | features float32 | narrowed to float32 | narrowed to float32 | borders float32, leaf values float64 | Exact (regressor 6e-16, summation order). Its FLOAT32 borders round the data, so 0.6.2 has no `Cast` |

### statsmodels and Spark

| Framework | Any data | Params | OMLE |
|---|---|---|---|
| statsmodels (OLS, Logit, GLM) | float64: the design matrix is float64 | float64 | Exact to rounding (about 1e-16) |
| Spark ML | float64: `VectorAssembler` makes double vectors from float, double and integer columns | float64 | Exact to rounding; the `InputSpec` is FLOAT64 even for a float or integer column |

## Findings

1. **Widening float32 was wrong for most of scikit-learn.** Before 0.6.2 the
   converter widened float32 data to float64 for every scikit-learn model
   with preprocessing or a linear model, assuming scikit-learn computes them
   in float64. On float32 data it computes in float32. Every such model,
   trained on float32 data, was about 1e-7 off (up to 2.6e-4 for an MLP), and
   where the error reached a tree's thresholds it changed predictions: the
   adult benchmark pipeline (`StandardScaler` on float32 columns, then a
   random forest) differed from scikit-learn on 684 of 45 222 rows by more
   than 1e-6, up to 0.02 in probability, and one label flipped. Converted for
   0.6.2 it matches to 1e-16 on every row, with no `Cast`.
2. **The precision is the step's, not the model's.** Each step computes in
   the result type of the data reaching it. A float32-only branch of a
   `ColumnTransformer` stays float32; a branch mixing float32 and int64
   columns is float64; a liblinear or libsvm model, or HistGradientBoosting,
   widens to float64 itself. Trees round to float32 whatever they are given.
3. **A float32 step takes float32 constants.** A scaler that scikit-learn
   runs in float32 casts its float64 `mean_` and `scale_` to float32 first;
   the converter writes them FLOAT32, rounded the same way.
4. **Boosting libraries, statsmodels and Spark are exact** in all four data
   scenarios, and from 0.6.2 without a `Cast`: their constants' precision
   (XGBoost's and CatBoost's FLOAT32 thresholds, LightGBM's FLOAT64 ones)
   widens or narrows the data.
5. **A scikit-learn bug: `GaussianMixture` on integer data.**
   `_estimate_log_gaussian_prob` allocates its log-probabilities with
   `X.dtype`, so integer data truncates them: the probabilities on int64 data
   differ from those on the same values as float64 by up to 0.11. The OMLE
   model computes the correct values, so its verification against
   scikit-learn's output fails (0.012 off in the first case).
6. **`KMeans` refuses the other float dtype.** Fitted on float32, its
   `predict` raises on float64 data, and the other way round.

## What the converter does

- **scikit-learn:** `sklearn/_precision.py` runs the fitted model on the
  sample the caller gives (`X`) and reads the dtype of what each step
  returns: that is the precision scikit-learn computed it in, branch by
  branch and step by step. The step's constants are written at it (FLOAT32
  rounded as scikit-learn rounds them), and its floating-point outputs are
  declared at it. Without a sample, a step whose fitted arrays are all
  float32 is FLOAT32, and anything else FLOAT64, the precision of the FLOAT64
  input the converter then declares. KNN stays FLOAT64: its targets are.
- **No `Cast` for precision.** A `Cast` remains only for a change of type no
  constant expresses: GradientBoosting rounds X to float32 before its `init`
  model computes on it in float64 (a FLOAT32 then a FLOAT64 `Cast`), and
  Spark's ALS narrows the factors its FLOAT64-keyed lookup returns before
  multiplying them in float32.
- **Not exact everywhere.** Within float32, the order of operations still
  shows in the last bit or two: scikit-learn's float32 BLAS sums, how a
  formula is factored. Converter verification tolerances allow for that.
