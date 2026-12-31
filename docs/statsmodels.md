# statsmodels

`from_statsmodels` converts fitted statsmodels results, what `model.fit()` returns, into an OMLE model that computes `results.predict(new_data)`. `to_omle` recognises results objects too.

```python
import statsmodels.api as sm
import statsmodels.formula.api as smf
from omle_convert import from_statsmodels

results = smf.glm("claims ~ C(region) + np.log(age) + C(region):vehicle_group",
                  data=df, family=sm.families.Poisson(), exposure=df.years).fit()
model = from_statsmodels(results, X=df.head(100))   # X: optional verification data

import omle_runtime as omr
from omle.proto.convert import ir_to_proto
m = omr.load_bytes(ir_to_proto(model).SerializeToString())
m.predict(new_df[["region", "age", "vehicle_group", "exposure"]])
```

## Models

| statsmodels | OMLE | Notes |
|---|---|---|
| `OLS`, `WLS`, `GLS`, `GLSAR`, `RLM`, `QuantReg` | `Linear` | the weights, error covariance, robust norm and quantile shape the fit, not the prediction |
| `GLM`, `GEE`, `GLMGam` | `Linear` (+ `Derive`) | every family and link: identity, log, logit, probit, cloglog, loglog and cauchy as the Linear node's post_transform; power links (inverse, inverse squared, sqrt, `Power(p)`), log-complement and the negative binomial link in a `Derive` |
| `Logit`, `Probit` | `Linear` | `prediction` is P(y = 1), as `results.predict` gives it |
| `MNLogit` | `Linear`, `SOFTMAX` | `probability` is `results.predict`'s table, a column per class, the first class the baseline; `prediction` is the most probable class's index; the classes, endog's sorted distinct values, are the schema target's `class_labels` |
| `Poisson`, `NegativeBinomial` (nb2, nb1, geometric), `NegativeBinomialP`, `GeneralizedPoisson` | `Linear`, `EXP` | the dispersion parameter (`alpha`) shapes the distribution, not the mean |
| `OrderedModel` (logit, probit) | `Linear`, a `Derive` per class, `Concat`, `ArgMax` | P(class k) = F(t_k+1 − xb) − F(t_k − xb), the thresholds from statsmodels' own `transform_threshold_params`; outputs as for `MNLogit`, the classes `model.labels` |
| `ZeroInflatedPoisson`, `ZeroInflatedNegativeBinomialP`, `ZeroInflatedGeneralizedPoisson` (logit or probit inflation) | two `Linear`, a `Derive` | (1 − F(inflation predictor)) · exp(count predictor + offset); the inflation part's columns (`exog_infl`) are inputs, named as in `exog_infl` (a constant column is its intercept) |
| `HurdleCountModel` (Poisson and negative binomial parts) | two `Linear`, a `Derive` | the zero part's P(y > 0), times the count part's mean, divided by its own P(y > 0), as statsmodels computes them |
| `MixedLM` | `Linear` | the fixed effects, `fe_params`, which is what `results.predict` uses; with `random_effects=True` also each group's predicted random effects (the fitted values' computation), a group the model was not fitted with getting none |
| `PHReg` | `Linear` | `prediction` is the log hazard ratio, `results.predict`'s default; `hazard_ratio` its exp. The baseline hazard is not converted |
| `GLMGam` smoothers: `BSplines`, `CyclicCubicSplines` | a `Derive` per basis function | each basis function as for `bs` and `cc` below; the constraint transform (`ctransf`) is folded into the Linear coefficients. Outside a B-spline smoother's knots, where statsmodels raises, the prediction is null |

`results.params` are the Linear coefficients unchanged, one per design column, with the constant column as `Linear.intercept`. A regularised fit (`fit_regularized`) converts the same way.

**Prediction intervals.** `intervals=alpha` adds the columns of `results.get_prediction(data).summary_frame(alpha)` as outputs, for `OLS`, `WLS`, `GLS`, `GLM`, `Logit`, `Probit` and `Poisson`: `mean_se`, `mean_ci_lower`, `mean_ci_upper`, and for the linear models `obs_ci_lower`, `obs_ci_upper`. The linear predictor's variance x′Vx (V = `cov_params()`, robust covariances included) is computed from V's eigendecomposition, a `Linear` node per eigenvector; the limits are the inverse link of the linear predictor's, with statsmodels' t or normal quantile. As in statsmodels, a decreasing link (Gamma's inverse) makes the "lower" limit the larger one.

## Inputs

**Formula models** (patsy, or formulaic with statsmodels 0.15) take one input per data column the formula reads, named after it: `STRING` for a categorical with string levels, `FLOAT64` otherwise. A boolean categorical takes 0 and 1. The model reproduces the formula's design matrix column by column, a `Derive` per column that is not simply an input. At conversion the columns are checked against the formula engine's own design matrix on the model's data.

| Formula term | Supported |
|---|---|
| numeric column `x`, the intercept, `0 +` / `- 1` | yes |
| `C(g)`, string, boolean and pandas categorical columns, any contrast (`Treatment(reference=…)`, `Sum`, `Helmert`, …) | yes; the contrast matrix comes from the engine's fitted state |
| interactions `a:b`, `a*b`, `(a + b)**2`, numeric or categorical | yes |
| `I(…)`, `+ - * / **`, numpy `log log2 log10 log1p exp expm1 sqrt abs sin cos tan arcsin arccos arctan sinh cosh tanh floor ceil` | yes |
| `center`, `scale`, `standardize` (with their `ddof`, `center`/`rescale`/`scale` arguments), also inside an expression | yes; the mean and scale are the fitted ones |
| `bs` (`df`, `knots`, `degree`, `include_intercept`, bounds; formulaic's `extrapolation`) | yes; each basis column is a `Derive` computing the Cox–de Boor recursion on the fitted knots. Outside the knots patsy raises, as formulaic does by default: the prediction is null. formulaic's `clip`, `extend`, `zero` and `na` are reproduced |
| `cr`, `cc` and formulaic's `cs` (`df`, `knots`, `constraints`, bounds; formulaic's `extrapolation`) | yes; on each knot interval each basis column is the cubic both engines compute, from the spline's F matrix and the constraints' null space; beyond the end knots `cr` continues linearly and `cc` wraps around its period |
| formulaic's `poly` (orthogonal, or `raw=True`) | yes; the fitted three-term recurrence |
| `te`, `lag`, `hashed` | no |
| other functions, a variable from the calling scope, `C()` of an expression | no; conversion raises `UnsupportedFormulaError` naming the factor |

**Array models** take one input per column, named after the DataFrame's columns, or a single matrix input `X` for a numpy array (`feature_names=` names its columns instead). The constant column, which `sm.add_constant` adds, is the intercept and is not an input: pass the data without it.

**Offset and exposure.** A GLM, Poisson or Logit fitted with an `offset` or `exposure` takes it as an input named `offset` or `exposure`, and the linear predictor adds `offset + log(exposure)`. statsmodels' own `predict` on new data uses offset 0 and exposure 1 unless they are passed; `offset_inputs=False` converts that behaviour, with no such inputs.

## Where each node came from

Every node, the formula's terms included, records the fitted model in `Node.metadata` (format 0.7): `omle.source.framework` = `statsmodels`, `omle.source.class` = the model's class, not its results wrapper's (`statsmodels.regression.linear_model.OLS`).

## Where the converted model differs

| Case | statsmodels | OMLE |
|---|---|---|
| a missing value in a column the formula reads | the formula engine drops the row | the row's prediction is null |
| a category the model was not fitted with | the formula engine raises | the row's prediction is null |
| `np.log` of 0 or less, `np.sqrt` of a negative number, division by 0 | `-inf` or NaN, and a warning | null |
| a value outside a `bs` spline's knots | patsy raises, as formulaic's default `extrapolation="raise"` does | null |
| an overflow or a division by zero in the mean (a degenerate fit's) | `inf` | null |

## Not supported

Other statsmodels models (`NominalGEE`, `OrdinalGEE`, `ConditionalLogit`, the time-series models: ARIMA, SARIMAX, exponential smoothing, VAR, unobserved components) raise `NotImplementedError`: a time-series prediction depends on the series' history, not on one row. So do `GLM` and `GEE` with a CDF link other than probit or cauchy, `OrderedModel` with another distribution, `MNLogit` and `HurdleCountModel` with an offset or exposure, `MixedLM` variance components and random-effects columns that are not plain data columns, GLMGam's other smoothers, and intervals for other models. Not converted either: PHReg's baseline hazard and survival, and the `which=` variants of `predict`.

Parameters: `X`, `feature_names`, `offset_inputs` (default `True`), `random_effects` (default `False`), `intervals` (default `None`), `model_name`, `model_version`, `copyright`, and the auxiliary-data parameters `n_verify`, `n_warmup`, `n_warmup_repeat`, `n_sample`, `verify_atol`, `verify_rtol`, `random_state`.
