"""statsmodels results → OMLE.

A fitted model's prediction, ``results.predict(new_data)``, is
``link^-1(X @ params + offset)``. X is the design matrix: the data's columns
when the model was fitted from arrays, or what its formula makes of the data
(patsy or formulaic) when it was fitted from one.

The converted model reproduces X column by column, a Derive per column that
is not simply an input: the product of its numeric factors (``x``,
``np.log(z)``, ``I(x ** 2)``) and, for each categorical factor, its contrast
value for the row's level. A Linear node then applies ``params`` unchanged,
one coefficient per column of ``model.exog_names``, the intercept to
``Linear.intercept``, and the inverse link.

Supported models: OLS, WLS, GLS, GLSAR, RLM and QuantReg; GLM and GEE with
any family and link; Logit, Probit, MNLogit; Poisson, NegativeBinomial,
NegativeBinomialP and GeneralizedPoisson; the fixed effects of MixedLM.
Where the model was fitted with an offset or an exposure, the converted
model takes it as an input (``offset_inputs``).
"""
from __future__ import annotations

import re
from typing import Optional, Union

import numpy as np

import omle
from omle.ir.expression import Expression
from omle.ir.types import Scalar

from .._common import (
    ConverterSchema,
    _namespace_version,
    _scalar_for_value,
    attach_schema,
    make_auxiliary_data,
    make_body_tensor_value,
    make_metadata,
    make_operator_imports,
    propagate_field_names,
)
from ._design import DesignColumn, design_columns
from ._expr import UnsupportedFormulaError

__all__ = ["from_statsmodels"]

_F64 = omle.DataType.FLOAT64
_LINEAR_MODELS = ("OLS", "WLS", "GLS", "GLSAR", "RLM", "QuantReg", "MixedLM")
_DISCRETE_LINKS = {"Logit": ("logit",), "Probit": ("probit",), "Poisson": ("log",),
                   "NegativeBinomial": ("log",), "NegativeBinomialP": ("log",),
                   "GeneralizedPoisson": ("log",)}
_ZERO_INFLATED = ("ZeroInflatedPoisson", "ZeroInflatedNegativeBinomialP",
                  "ZeroInflatedGeneralizedPoisson")
_OTHER = ("GLM", "GEE", "GLMGam", "MNLogit", "OrderedModel", "HurdleCountModel", "PHReg") + _ZERO_INFLATED
_POST = {
    "identity": omle.PostTransform.IDENTITY,
    "log": omle.PostTransform.EXP,
    "logit": omle.PostTransform.LOGIT,
    "probit": omle.PostTransform.PROBIT,
    "cloglog": omle.PostTransform.CLOGLOG,
    "loglog": omle.PostTransform.LOGLOG,
    "cauchy": omle.PostTransform.CAUCHIT,
}


def _fn(name, *args):
    return Expression.from_apply(f"omle.functions.{name}", *args)


def _num(v: float):
    return Expression.from_literal(Scalar.float(float(v)))


def _ref(name: str):
    return Expression.from_ref(name)


def _glm_link(link) -> tuple:
    """A statsmodels GLM link as ("name",) or a parameterised tuple. Order
    matters: Probit, Cauchy, CLogLog and LogLog subclass Logit."""
    from statsmodels.genmod.families import links as L

    if isinstance(link, L.Probit):
        return ("probit",)
    if isinstance(link, L.Cauchy):
        return ("cauchy",)
    if isinstance(link, L.CDFLink):
        raise NotImplementedError(
            f"GLM link CDFLink({getattr(link.dbn, 'name', link.dbn)}): only the probit "
            "and cauchy CDF links are supported")
    for cls, name in ((L.CLogLog, "cloglog"), (L.LogLog, "loglog"), (L.Logit, "logit"),
                      (L.LogC, "logc"), (L.Log, "log")):
        if isinstance(link, cls):
            return (name,)
    if isinstance(link, L.NegativeBinomial):
        return ("nbinom", float(link.alpha))
    if isinstance(link, L.Power):
        p = float(link.power)
        return ("identity",) if p == 1.0 else ("power", p)
    raise NotImplementedError(f"GLM link {type(link).__name__} is not supported")


def _model_kind(model) -> tuple:
    """(kind, link): how the model's prediction is computed."""
    cls = type(model).__name__
    if cls in _LINEAR_MODELS:
        return "mean", ("identity",)
    if cls in ("GLM", "GEE", "GLMGam"):
        return "mean", _glm_link(model.family.link)
    if cls in _DISCRETE_LINKS:
        return "mean", _DISCRETE_LINKS[cls]
    if cls == "MNLogit":
        return "multinomial", ("softmax",)
    if cls == "OrderedModel":
        return "ordered", (_ordered_distribution(model),)
    if cls in _ZERO_INFLATED:
        return "zero_inflated", ("log",)
    if cls == "HurdleCountModel":
        return "hurdle", ("log",)
    if cls == "PHReg":
        return "phreg", ("identity",)
    raise NotImplementedError(
        f"statsmodels {cls} is not supported. Supported: "
        f"{', '.join(_LINEAR_MODELS + tuple(_DISCRETE_LINKS) + _OTHER)}.")


def _ordered_distribution(model) -> str:
    name = getattr(getattr(model, "distr", None), "name", None)
    if name == "logistic":
        return "logit"
    if name == "norm":
        return "probit"
    raise NotImplementedError(
        f"OrderedModel with distribution {name!r}: only logit and probit are supported")


def _design_names(model) -> list:
    """The names of the design matrix's columns. The zero-inflated models
    list the inflation columns first in exog_names; the count models with a
    dispersion parameter list it (alpha) last."""
    width = int(getattr(model, "k_exog_linear", 0) or np.shape(model.exog)[1])
    start = int(getattr(model, "k_inflate", 0) or 0)
    return list(model.exog_names)[start:start + width]


def _cdf(name: str, x):
    """A binary model's or ordered model's CDF, as statsmodels computes it."""
    if name == "logit":
        return _fn("div", _num(1), _fn("add", _num(1), _fn("exp", _fn("neg", x))))
    if name == "probit":
        return _fn("stdNormalCDF", x)
    raise AssertionError(name)


def _mnlogit_labels(model) -> list:
    """MNLogit's classes in its column order: the sorted distinct values of
    endog (np.unique), or the names of a dummy-coded endog's columns."""
    frame = getattr(model.data, "frame", None)
    name = model.endog_names
    if frame is not None and isinstance(name, str) and name in frame.columns:
        endog = np.asarray(frame[name].dropna())          # its own dtype, not patsy's float
    else:
        endog = np.asarray(model.data.orig_endog)
    if endog.ndim == 1 or endog.shape[1] == 1:
        return np.unique(endog.ravel()).tolist()
    return [model._ynames_map[j] for j in sorted(model._ynames_map)]


def _unlink(link: tuple, eta):
    """The inverse link of statsmodels' Link.inverse, applied to eta."""
    name = link[0]
    if name == "identity":
        return eta
    if name == "log":
        return _fn("exp", eta)
    if name == "logit":
        return _fn("div", _num(1), _fn("add", _num(1), _fn("exp", _fn("neg", eta))))
    if name == "probit":
        return _fn("stdNormalCDF", eta)
    if name == "cloglog":
        return _fn("sub", _num(1), _fn("exp", _fn("neg", _fn("exp", eta))))
    if name == "loglog":
        return _fn("exp", _fn("neg", _fn("exp", _fn("neg", eta))))
    if name == "cauchy":
        return _fn("add", _num(0.5), _fn("mul", _num(1 / np.pi), _fn("atan", eta)))
    if name == "logc":
        return _fn("sub", _num(1), _fn("exp", eta))
    if name == "power":
        return _fn("pow", eta, _num(1.0 / link[1]))
    if name == "nbinom":   # -1 / (alpha * (1 - exp(-eta)))
        return _fn("div", _num(-1), _fn("mul", _num(link[1]),
                                         _fn("sub", _num(1), _fn("exp", _fn("neg", eta)))))
    raise AssertionError(name)


def _offsets(model) -> list:
    """("offset" | "exposure") the model was fitted with."""
    return [k for k in ("offset", "exposure") if getattr(model, k, None) is not None]


def _tensor_name(base: str, used: set) -> str:
    name = re.sub(r"\W+", "_", base).strip("_") or "column"
    candidate, i = name, 1
    while candidate in used:
        i += 1
        candidate = f"{name}_{i}"
    used.add(candidate)
    return candidate


def _key(level):
    if isinstance(level, str):
        return Scalar.string(level)
    if isinstance(level, (bool, np.bool_)):
        return Scalar.float(1.0 if level else 0.0)
    return Scalar.float(float(level))


def _column_expression(col: DesignColumn):
    parts = [f.to_expression() for f in col.numeric]
    for c in col.categorical:
        args = [Expression.from_ref(c.variable)]
        for level, value in zip(c.levels, c.coding.tolist(), strict=True):
            args += [Expression.from_literal(_key(level)), _num(value)]
        # No default: a level the model never saw gives null, where the
        # formula engine would raise.
        parts.append(_fn("map_values", *args))
    if col.scale != 1.0:
        parts.append(_num(col.scale))
    expr = parts[0]
    for p in parts[1:]:
        expr = _fn("mul", expr, p)
    return expr


def _formula_inputs(cols: list, frame) -> list:
    """The data columns the formula reads, in order of first use, typed by
    how they are used: STRING for a categorical with string levels."""
    kinds: dict = {}
    for col in cols:
        for f in col.numeric:
            for v in f.variables:
                kinds.setdefault(v, set()).add(_F64)
        for c in col.categorical:
            string = all(isinstance(lv, str) for lv in c.levels)
            kinds.setdefault(c.variable, set()).add(omle.DataType.STRING if string else _F64)
    specs = []
    for var, dtypes in kinds.items():
        if var not in frame.columns:
            raise UnsupportedFormulaError(
                f"the formula reads {var!r}, which is not a column of the model's data "
                "(a variable from the calling scope is not supported)")
        if len(dtypes) > 1:
            raise UnsupportedFormulaError(f"column {var!r} is used both as numbers and as strings")
        specs.append(omle.InputSpec(name=var, type=omle.TensorType(dtype=dtypes.pop(), shape=[-1])))
    return specs


def _check_design(model, cols: list, frame, names: list) -> None:
    """The columns, evaluated here, against the formula engine's own design
    matrix of the model's data, so a column taken in the wrong order or with
    the wrong coding cannot pass unnoticed."""
    from ._design import design_spec, engine_matrix

    variables = list(dict.fromkeys(
        [v for c in cols for f in c.numeric for v in f.variables] +
        [c.variable for col in cols for c in col.categorical]))
    sample = frame[variables].dropna().head(500) if variables else frame.head(50)
    if len(sample) == 0:
        return
    engine = engine_matrix(design_spec(model), sample)
    for j, col in enumerate(cols):
        ours = col.evaluate(sample)
        if not np.allclose(ours, engine[:, j], rtol=1e-12, atol=1e-12, equal_nan=True):
            raise UnsupportedFormulaError(
                f"design column {names[j]!r} does not reproduce the formula engine's; "
                "this formula is not supported")


class _Graph:
    """The converted model's inputs, nodes and tensors under construction."""

    def __init__(self):
        self.inputs: list = []
        self.nodes: list = []
        self.tensor_entries: list = []
        self.used: set = set()

    def name(self, base: str) -> str:
        return _tensor_name(base, self.used)

    def add_input(self, name: str, dtype=_F64):
        if all(i.name != name for i in self.inputs):
            self.inputs.append(omle.InputSpec(name=name, type=omle.TensorType(dtype=dtype,
                                                                              shape=[-1])))
            self.used.add(name)

    def tensor(self, arr, base: str):
        return make_body_tensor_value(np.asarray(arr, dtype=np.float64), base,
                                      self.tensor_entries, _F64)

    def derive(self, base: str, expr, inputs: list, role=omle.OutputRole.INTERMEDIATE,
               shape=(-1,)) -> str:
        out = self.name(base)
        self.nodes.append(omle.Node(
            name=out, domain="omle.core", op="Derive",
            inputs=[omle.NodeInput(name=n) for n in dict.fromkeys(inputs)],
            outputs=[omle.NodeOutput(name=out, role=role,
                                     type=omle.TensorType(dtype=_F64, shape=list(shape)))],
            attributes=[omle.Attribute(name="expr", expr=expr)]))
        return out

    def linear(self, base: str, slots: list, coef, intercept: float, post=None,
               role=omle.OutputRole.INTERMEDIATE) -> str:
        out = self.name(base)
        self.nodes.append(omle.Node(
            name=self.name(f"{base}_model"), domain="omle.ml", op="Linear",
            inputs=[omle.NodeInput(name=s) for s in slots],
            outputs=[omle.NodeOutput(name=out, role=role,
                                     type=omle.TensorType(dtype=_F64, shape=[-1]))],
            linear=omle.Linear(
                task_type=omle.TaskType.REGRESSION,
                coefficients=self.tensor(coef, f"{base}_coefficients"),
                intercept=self.tensor([intercept], f"{base}_intercept"),
                post_transform=post or omle.PostTransform.IDENTITY)))
        return out

    def core(self, op: str, base: str, inputs: list, dtype=_F64, shape=(-1,),
             role=omle.OutputRole.INTERMEDIATE) -> str:
        out = self.name(base)
        self.nodes.append(omle.Node(
            name=out, domain="omle.core", op=op,
            inputs=[omle.NodeInput(name=n) for n in inputs],
            outputs=[omle.NodeOutput(name=out, role=role,
                                     type=omle.TensorType(dtype=dtype, shape=list(shape)))]))
        return out


class _Design:
    """The design matrix as slots of the converted model: ``slots`` are the
    tensors of its non-constant columns, in order (``keep`` their indices),
    ``intercepts`` the constant column's index, if any."""

    def __init__(self, results, model, graph: _Graph, feature_names):
        names = _design_names(model)
        self.names = names
        self.cols = design_columns(model)
        if self.cols is not None:
            frame = model.data.frame
            for spec in _formula_inputs(self.cols, frame):
                graph.add_input(spec.name, spec.type.dtype)
            _check_design(model, self.cols, frame, names)
            self.intercepts = [j for j, c in enumerate(self.cols) if c.is_intercept]
            self.slots = []
            for j, col in enumerate(self.cols):
                if col.is_intercept:
                    continue
                f = col.numeric[0] if len(col.numeric) == 1 and not col.categorical else None
                if f is not None and col.scale == 1.0 and f.is_column:
                    self.slots.append(f.code)          # the column is an input as it is
                    continue
                self.slots.append(graph.derive(
                    f"x_{names[j]}", _column_expression(col),
                    [v for f in col.numeric for v in f.variables] +
                    [c.variable for c in col.categorical]))
        else:
            const = getattr(model.data, "const_idx", None)
            self.intercepts = [] if const is None else [int(const)]
            columns = [n for j, n in enumerate(names) if j not in self.intercepts]
            orig = getattr(model.data, "orig_exog", None)
            if feature_names is not None:
                if len(feature_names) != len(columns):
                    raise ValueError(f"feature_names: {len(columns)} names needed, "
                                     f"{len(feature_names)} given")
                columns = list(feature_names)
            if feature_names is not None or hasattr(orig, "columns"):
                for c in columns:
                    graph.add_input(c)
                self.slots = list(columns)
            else:
                graph.inputs.append(omle.InputSpec(
                    name="X", type=omle.TensorType(dtype=_F64, shape=[-1, len(columns)])))
                graph.used.add("X")
                self.slots = ["X"]
        if len(self.intercepts) > 1:
            raise NotImplementedError("from_statsmodels: more than one constant column")
        self.keep = [j for j in range(len(names)) if j not in self.intercepts]
        self.smooth = _smoother_slots(model, graph, self.slots) \
            if type(model).__name__ == "GLMGam" else []

    def split(self, params):
        """params over the design columns -> (coefficients of the slots,
        intercept). A GLMGam smoother's coefficients are those of its
        basis after the constraint transform (ctransf): folded back onto
        the basis itself, which the slots compute."""
        params = np.asarray(params, dtype=np.float64)
        intercept = params[self.intercepts[0]] if self.intercepts else 0.0 * params[0]
        coef = [params[self.keep]]
        for start, stop, transform in self.smooth:
            coef.append(transform @ params[start:stop])
        return np.concatenate(coef), intercept

    def linear(self, graph: _Graph, base: str, params, post=None,
               role=omle.OutputRole.INTERMEDIATE) -> str:
        coef, intercept = self.split(params)
        return graph.linear(base, self.slots, coef, float(intercept), post, role)


def _smoother_slots(model, graph: _Graph, slots: list) -> list:
    """GLMGam's smoothers: a slot per basis function of each, appended to
    ``slots``, and (start, stop, transform) for each smoother's parameters,
    transform the basis-to-design map (ctransf, or the identity)."""
    from ._design import spec_columns
    from ._expr import BSpline, NumericFactor

    out = []
    start = int(model.k_exog_linear)
    for smoother in model.smoother.smoothers:
        name = str(smoother.variable_name)
        graph.add_input(name)
        kind = type(smoother).__name__
        if kind == "UnivariateBSplines":
            knots = [float(v) for v in smoother.knots]
            k_const = 1 - int(bool(smoother.include_intercept))
            fields = list(range(k_const, len(knots) - int(smoother.degree) - 1))
            spline = BSpline(sorted(knots), int(smoother.degree), fields, min(knots), max(knots))
            columns = [(spline, c) for c in range(len(fields))]
        elif kind in ("UnivariateCubicCyclicSplines", "UnivariateCubicSplines") and (
                getattr(smoother, "model_spec", None) or getattr(smoother, "design_info", None)):
            spec = getattr(smoother, "model_spec", None) or smoother.design_info   # 0.14: design_info
            cols = [c for c in spec_columns(spec) if not c.is_intercept]
            columns = []
            for col in cols:
                if len(col.numeric) != 1 or col.categorical or col.scale != 1.0:
                    raise NotImplementedError(f"GLMGam smoother {kind}: unexpected basis")
                f = col.numeric[0]
                columns.append(NumericFactor(f.code, f.tree, f.transforms, f.column,
                                             rename={"x": name}))
        else:
            raise NotImplementedError(f"GLMGam smoother {kind} is not supported")
        for c, column in enumerate(columns):
            if isinstance(column, tuple):
                spline, k = column
                expr = spline.expression(Expression.from_ref(name), k)
            else:
                expr = column.to_expression()
            slots.append(graph.derive(f"{name}_basis_{c}", expr, [name]))
        dim = int(smoother.dim_basis)
        ctransf = getattr(smoother, "ctransf", None)
        transform = (np.eye(len(columns)) if ctransf is None
                     else np.asarray(ctransf, dtype=np.float64))
        if transform.shape != (len(columns), dim):
            raise NotImplementedError(f"GLMGam smoother {kind}: basis of {len(columns)} "
                                      f"columns, {dim} parameters")
        out.append((start, start + dim, transform))
        start += dim
    return out


def from_statsmodels(
    results,
    *,
    X=None,
    feature_names: Optional[list[str]] = None,
    offset_inputs: bool = True,
    random_effects: bool = False,
    intervals: Optional[float] = None,
    model_name: str = "",
    model_version: str = "",
    copyright: str = "",
    n_verify: Union[int, float] = 10,
    n_warmup: Union[int, float] = 10,
    n_warmup_repeat: int = 3,
    n_sample: int = 3,
    verify_atol: float = 1e-4,
    verify_rtol: float = 1e-4,
    random_state: Optional[int] = None,
) -> omle.OMLEModel:
    """Convert fitted statsmodels results to an OMLE model.

    Parameters
    ----------
    results:
        What ``model.fit()`` returns (not the model: it has no parameters).
        Fitted from a formula (patsy or formulaic) or from arrays. Supported
        models: OLS, WLS, GLS, GLSAR, RLM, QuantReg; GLM and GEE, any family
        and link; Logit, Probit, MNLogit, OrderedModel; Poisson,
        NegativeBinomial, NegativeBinomialP, GeneralizedPoisson, their
        zero-inflated forms and HurdleCountModel; MixedLM; PHReg.
    X:
        Optional sample data, for the model's verification and warmup cases:
        a DataFrame like the one the formula was fitted on, or for a model
        fitted from arrays the exog columns without the constant. With
        offset, exposure or inflation inputs, a DataFrame with those columns
        too.
    feature_names:
        For a model fitted from a numpy array: names for its non-constant
        columns, which become one input each. Without them the model takes
        one matrix input, ``X``. A model fitted from a DataFrame takes its
        column names.
    offset_inputs:
        When the model was fitted with an offset or an exposure, take it as an
        input named ``offset`` or ``exposure``: eta += offset + log(exposure).
        With False, there are no such inputs, which is what statsmodels'
        ``predict`` does for new data when they are not passed.
    random_effects:
        MixedLM only: add each group's predicted random effects (BLUPs) to the
        fixed-effects prediction, the group read from its column; a group
        the model was not fitted with gets none. This is the fitted values'
        computation; statsmodels' ``predict`` uses the fixed effects alone.
    intervals:
        A significance level alpha: add the outputs of
        ``get_prediction().summary_frame(alpha)`` (a standard error and
        confidence limits; prediction limits for the linear models). For
        OLS, WLS, GLS, GLM, Logit, Probit and Poisson.

    The model's output, ``prediction``, is ``results.predict(data)``: the
    mean, a probability for Logit and Probit, the log hazard ratio for PHReg.
    MNLogit and OrderedModel have two: ``probability``, what
    ``results.predict`` gives, a column per class, and ``prediction``, the
    most probable class's index into the schema's class labels. Rows the
    formula engine would drop for a missing value give null, as do a
    category the model was not fitted with and a value outside a spline's
    range, which the engine would raise on.
    """
    model = getattr(results, "model", None)
    if model is None or not hasattr(results, "params"):
        raise TypeError("from_statsmodels: pass the fitted results (model.fit()), not the model")
    kind, link = _model_kind(model)
    if random_effects and type(model).__name__ != "MixedLM":
        raise ValueError("from_statsmodels: random_effects is for MixedLM")

    graph = _Graph()
    design = _Design(results, model, graph, feature_names)
    offsets = _offsets(model) if offset_inputs else []
    if kind in ("multinomial", "hurdle") and _offsets(model):
        raise NotImplementedError(f"from_statsmodels: {type(model).__name__} with an offset "
                                  "or exposure")
    for k in offsets:
        if k in graph.used:
            raise ValueError(f"from_statsmodels: the {k} input's name is a data column's too")
        graph.add_input(k)
    if intervals is not None and kind != "mean":
        raise NotImplementedError(f"from_statsmodels: intervals for {type(model).__name__}")

    schema = None
    if kind == "mean":
        outputs = _mean_outputs(graph, design, results, model, link, offsets, random_effects,
                                intervals)
    elif kind == "multinomial":
        outputs = _mnlogit_outputs(graph, design, results)
        schema = _class_schema(model, _mnlogit_labels(model))
    elif kind == "ordered":
        outputs = _ordered_outputs(graph, design, results, link[0], offsets)
        schema = _class_schema(model, list(model.labels))
    elif kind == "zero_inflated":
        outputs = _zero_inflated_outputs(graph, design, results, offsets)
    elif kind == "hurdle":
        outputs = _hurdle_outputs(graph, design, results)
    else:
        outputs = _phreg_outputs(graph, design, results, offsets)
    if schema is None:
        schema = _target_schema(model, kind)

    import statsmodels
    omle_model = omle.OMLEModel(
        metadata=make_metadata("statsmodels", statsmodels.__version__,
                               model_name or f"statsmodels_{type(model).__name__.lower()}",
                               version=model_version, copyright=copyright),
        operator_imports=make_operator_imports(graph.nodes),
        function_imports=[omle.NamespaceImport(
            namespace="omle.functions", version=_namespace_version("omle.functions"))]
        if any(n.op == "Derive" for n in graph.nodes) else [],
        inputs=graph.inputs,
        outputs=outputs,
        nodes=graph.nodes,
        tensor_entries=graph.tensor_entries,
    )
    attach_schema(omle_model, schema)
    propagate_field_names(omle_model)
    if X is not None:
        output_map = None
        if n_verify:
            output_map = _expected_outputs(results, model, X, kind, design, offsets, outputs,
                                           random_effects, intervals)
        make_auxiliary_data(
            omle_model, X, output_map,
            n_verify=n_verify, n_warmup=n_warmup, n_warmup_repeat=n_warmup_repeat,
            n_sample=n_sample, verify_atol=verify_atol, verify_rtol=verify_rtol,
            random_state=random_state)
    return omle_model


def _output(name: str, role=omle.OutputRole.PREDICTION, dtype=_F64, shape=(-1,)):
    return omle.OutputSpec(name=name, role=role,
                           type=omle.TensorType(dtype=dtype, shape=list(shape)))


def _with_offsets(eta, offsets: list):
    for k in offsets:
        eta = _fn("add", eta, _ref(k) if k == "offset" else _fn("log", _ref(k)))
    return eta


def _target_name(model) -> str:
    """The model's endog name: the formula's response, or the name of the
    pandas Series it was fitted on; "y" for a bare array."""
    endog = getattr(model, "endog_names", None)
    return endog if isinstance(endog, str) and endog else "y"


def _class_schema(model, labels: list):
    return ConverterSchema(targets=[omle.Target(
        name=_target_name(model), kind=omle.TargetKind.MULTICLASS,
        class_labels=[_scalar_for_value(v) for v in labels])])


# Binary-choice models: their endog is 0/1, and their mean P(endog = 1).
_BINARY_CHOICE = ("Logit", "Probit")


def _target_schema(model, kind: str) -> Optional[ConverterSchema]:
    """The target of a model with one response, named after its endog: binary
    (classes 0 and 1) for Logit and Probit, a regression target for the mean,
    zero-inflated and hurdle models (a GLM's response included, whatever its
    family). PHReg predicts a hazard ratio, not its endog (the survival
    time), and gets none."""
    if kind == "phreg":
        return None
    if type(model).__name__ in _BINARY_CHOICE:
        return ConverterSchema(targets=[omle.Target(
            name=_target_name(model), kind=omle.TargetKind.BINARY,
            type=omle.TensorType(dtype=omle.DataType.INT64, shape=[-1]),
            class_labels=[_scalar_for_value(0), _scalar_for_value(1)])])
    return ConverterSchema(targets=[omle.Target(
        name=_target_name(model), kind=omle.TargetKind.REGRESSION,
        type=omle.TensorType(dtype=omle.DataType.FLOAT64, shape=[-1]))])


# ── The mean of a single-index model ────────────────────────────────────────


def _mean_params(results, model, design: _Design) -> np.ndarray:
    """The coefficients of the design columns. MixedLM's params go on with
    its variance parameters, the count models' with their dispersion
    (alpha); neither enters the mean."""
    if type(model).__name__ == "MixedLM":
        return np.asarray(results.fe_params, dtype=np.float64)
    params = np.asarray(results.params, dtype=np.float64)
    width = np.shape(model.exog)[1]
    if params.ndim != 1 or len(params) < width:
        raise NotImplementedError(f"from_statsmodels: parameters of shape {params.shape} for "
                                  f"{width} design columns")
    return params[:width]


def _mean_outputs(graph, design, results, model, link, offsets, random_effects, intervals):
    """link^-1(X @ params + offset [+ random effects]): the Linear node
    applies the inverse link when it has a post_transform and nothing is
    added to its score; otherwise a Derive after it does."""
    params = _mean_params(results, model, design)
    extra = list(offsets)
    terms = []
    if random_effects:
        terms, groups = _random_effect_terms(model, results)
        graph.add_input(groups, omle.DataType.STRING
                        if all(isinstance(g, str) for g in results.random_effects) else _F64)
        extra.append(groups)
    post = _POST.get(link[0]) if not extra and intervals is None else None
    if post is not None:
        score = design.linear(graph, "prediction", params, post, omle.OutputRole.PREDICTION)
        return [_output(score)]
    eta_name = design.linear(graph, "linear_predictor", params)
    eta = _with_offsets(_ref(eta_name), offsets)
    re_inputs = []
    for expr, names in terms:
        eta = _fn("add", eta, expr)
        re_inputs += names
        for n in names:
            graph.add_input(n)
    mean = graph.derive("prediction", _unlink(link, eta), [eta_name] + offsets + re_inputs,
                        omle.OutputRole.PREDICTION)
    outputs = [_output(mean)]
    if intervals is not None:
        outputs += _interval_outputs(graph, design, results, model, link, eta_name,
                                     _with_offsets(_ref(eta_name), offsets), offsets, intervals)
    return outputs


def _random_effect_terms(model, results):
    """MixedLM's random effects as Expressions: for each random-effects
    column z_j, z_j * (the row's group's effect j, 0 for an unknown group).
    The columns must be the intercept or data columns as they are."""
    frame = getattr(model.data, "frame", None)
    if frame is None:
        raise NotImplementedError("random_effects: only for a MixedLM fitted from a formula")
    if int(getattr(model, "k_vc", 0) or 0):
        raise NotImplementedError("random_effects: variance components (vc_formula) are not "
                                  "supported")
    groups = np.asarray(model.groups)
    names = [c for c in frame.columns
             if len(frame[c]) == len(groups) and np.array_equal(np.asarray(frame[c]), groups)]
    if not names:
        raise NotImplementedError("random_effects: the group column is not in the model's data")
    re_names = list(model.data.exog_re_names)
    exog_re = np.asarray(model.exog_re)
    columns = []
    for j, name in enumerate(re_names):
        if np.all(exog_re[:, j] == 1.0):
            columns.append(None)                     # the random intercept
        elif name in frame.columns and np.array_equal(np.asarray(frame[name], dtype=float),
                                                      exog_re[:, j]):
            columns.append(name)
        else:
            raise NotImplementedError(f"random_effects: the random-effects column {name!r} is "
                                      "not a data column; only those and an intercept are "
                                      "supported")
    effects = results.random_effects
    terms = []
    for j, column in enumerate(columns):
        args = [_ref(names[0])]
        for g, values in effects.items():
            args += [Expression.from_literal(_key(g)), _num(np.asarray(values)[j])]
        args.append(_num(0.0))                       # an unknown group: no random effect
        effect = _fn("map_values", *args)
        terms.append((effect if column is None else _fn("mul", _ref(column), effect),
                       [names[0]] + ([] if column is None else [column])))
    return terms, names[0]


# ── Prediction intervals ────────────────────────────────────────────────────


def _inverse_link_derivative(link: tuple, eta):
    """d link^-1 / d eta, for the delta-method standard error of the mean."""
    name = link[0]
    if name == "identity":
        return _num(1.0)
    if name == "log":
        return _fn("exp", eta)
    if name == "logit":
        mu = _unlink(link, eta)
        return _fn("mul", mu, _fn("sub", _num(1), mu))
    if name == "probit":
        return _fn("stdNormalPDF", eta)
    if name == "cloglog":
        return _fn("mul", _fn("exp", eta), _fn("exp", _fn("neg", _fn("exp", eta))))
    if name == "loglog":
        return _fn("mul", _fn("exp", _fn("neg", eta)), _fn("exp", _fn("neg", _fn("exp",
                                                                              _fn("neg", eta)))))
    if name == "cauchy":
        return _fn("div", _num(1 / np.pi), _fn("add", _num(1), _fn("mul", eta, eta)))
    if name == "power":
        p = link[1]
        return _fn("mul", _num(1 / p), _fn("pow", eta, _num(1 / p - 1)))
    raise NotImplementedError(f"intervals for the {name} link")


def _interval_outputs(graph, design, results, model, link, eta_name, eta, offsets, alpha):
    """se(eta) = sqrt(x' V x), V = cov_params over the design columns, as
    sum_k lambda_k (u_k . x)^2 from V's eigendecomposition: a Linear node
    per eigenvector and a Derive adding the weighted squares, each term
    non-negative for a semi-definite V. The limits are link^-1(eta -+ q se), q the t (df_resid)
    or normal quantile statsmodels uses; for a linear model also the
    prediction limits, with the residual variance (scale) added."""
    from scipy import stats

    cls = type(model).__name__
    if cls not in ("OLS", "WLS", "GLS", "GLM", "Logit", "Probit", "Poisson"):
        raise NotImplementedError(f"from_statsmodels: intervals for {cls}")
    k = len(design.names)
    cov = np.asarray(results.cov_params(), dtype=np.float64)[:k, :k]
    lam, vectors = np.linalg.eigh((cov + cov.T) / 2)
    terms, inputs = [], []
    # Every non-zero eigenvalue, negative ones too: V of a rank-deficient fit
    # need not be semi-definite, and x' V x is then what statsmodels takes
    # the square root of (a negative variance gives null, as its NaN).
    for j in np.argsort(-np.abs(lam)):
        if lam[j] == 0:
            continue
        z = design.linear(graph, "variance_component", vectors[:, j])
        inputs.append(z)
        terms.append(_fn("mul", _num(lam[j]), _fn("mul", _ref(z), _ref(z))))
    total = terms[0] if terms else _num(0.0)
    for t in terms[1:]:
        total = _fn("add", total, t)
    var = graph.derive("linear_predictor_variance", total, inputs)
    use_t = bool(getattr(results, "use_t", False))
    q = float(stats.t.ppf(1 - alpha / 2, results.df_resid) if use_t else
              stats.norm.ppf(1 - alpha / 2))
    se_eta = _fn("sqrt", _ref(var))
    inputs = [eta_name, var] + offsets
    outs = []
    if cls in ("OLS", "WLS", "GLS"):
        se = graph.derive("mean_se", se_eta, [var], omle.OutputRole.STANDARD_ERROR)
        outs.append(_output(se, omle.OutputRole.STANDARD_ERROR))
        for nm, sign in (("mean_ci_lower", "sub"), ("mean_ci_upper", "add")):
            outs.append(_output(graph.derive(nm, _fn(sign, eta, _fn("mul", _num(q), se_eta)),
                                             inputs), omle.OutputRole.TRANSFORMED_VALUE))
        se_obs = _fn("sqrt", _fn("add", _ref(var), _num(float(results.scale))))
        for nm, sign in (("obs_ci_lower", "sub"), ("obs_ci_upper", "add")):
            outs.append(_output(graph.derive(nm, _fn(sign, eta, _fn("mul", _num(q), se_obs)),
                                             inputs), omle.OutputRole.TRANSFORMED_VALUE))
        return outs
    se = graph.derive("mean_se", _fn("mul", _fn("abs", _inverse_link_derivative(link, eta)),
                                     se_eta), inputs, omle.OutputRole.STANDARD_ERROR)
    outs.append(_output(se, omle.OutputRole.STANDARD_ERROR))
    lo = _unlink(link, _fn("sub", eta, _fn("mul", _num(q), se_eta)))
    hi = _unlink(link, _fn("add", eta, _fn("mul", _num(q), se_eta)))
    # link^-1 of the linear predictor's limits, in that order, as statsmodels
    # gives them: for a decreasing link (inverse power) the "lower" is larger.
    for nm, expr in (("mean_ci_lower", lo), ("mean_ci_upper", hi)):
        outs.append(_output(graph.derive(nm, expr, inputs), omle.OutputRole.TRANSFORMED_VALUE))
    return outs


# ── Class probabilities ─────────────────────────────────────────────────────


def _class_outputs(graph, columns: list) -> list:
    """The per-class probability columns as one [N, K] output, and the most
    probable class's index."""
    k = len(columns)
    prob = graph.core("Concat", "probability", columns, shape=(-1, k),
                      role=omle.OutputRole.PROBABILITY)
    label = graph.core("ArgMax", "prediction", [prob], dtype=omle.DataType.INT64,
                       role=omle.OutputRole.PREDICTION)
    return [_output(label, omle.OutputRole.PREDICTION, omle.DataType.INT64),
            _output(prob, omle.OutputRole.PROBABILITY, shape=(-1, k))]


def _mnlogit_outputs(graph, design, results) -> list:
    """MNLogit: a softmax over [0, X @ params[:, 0], ...], the first class
    the baseline with no coefficients."""
    params = np.asarray(results.params, dtype=np.float64)
    k = params.shape[1] + 1
    coef = np.zeros((k, len(design.keep)))
    coef[1:] = params[design.keep].T
    intercept = np.zeros(k)
    if design.intercepts:
        intercept[1:] = params[design.intercepts[0]]
    label, prob = graph.name("prediction"), graph.name("probability")
    graph.nodes.append(omle.Node(
        name=graph.name("mnlogit_model"), domain="omle.ml", op="Linear",
        inputs=[omle.NodeInput(name=s) for s in design.slots],
        outputs=[omle.NodeOutput(name=label, role=omle.OutputRole.PREDICTION,
                                 type=omle.TensorType(dtype=omle.DataType.INT64, shape=[-1])),
                 omle.NodeOutput(name=prob, role=omle.OutputRole.PROBABILITY,
                                 type=omle.TensorType(dtype=_F64, shape=[-1, k]))],
        linear=omle.Linear(
            task_type=omle.TaskType.MULTICLASS,
            coefficients=graph.tensor(coef, "mnlogit_coefficients"),
            intercept=graph.tensor(intercept, "mnlogit_intercept"),
            post_transform=omle.PostTransform.SOFTMAX)))
    return [_output(label, omle.OutputRole.PREDICTION, omle.DataType.INT64),
            _output(prob, omle.OutputRole.PROBABILITY, shape=(-1, k))]


def _ordered_outputs(graph, design, results, distr: str, offsets) -> list:
    """OrderedModel: P(class k) = F(t_k+1 - xb) - F(t_k - xb), the
    thresholds t from statsmodels' own transform (the first, then
    exponentiated increments), F(-inf) = 0 and F(inf) = 1."""
    model = results.model
    params = np.asarray(results.params, dtype=np.float64)
    k = len(design.names)
    thresholds = np.asarray(model.transform_threshold_params(params), dtype=np.float64)
    xb_name = design.linear(graph, "linear_predictor", params[:k])
    xb = _with_offsets(_ref(xb_name), offsets)
    columns = []
    inner = thresholds[1:-1]
    for c in range(len(thresholds) - 1):
        upper = _cdf(distr, _fn("sub", _num(inner[c]), xb)) if c < len(inner) else _num(1.0)
        lower = _cdf(distr, _fn("sub", _num(inner[c - 1]), xb)) if c > 0 else None
        p = upper if lower is None else _fn("sub", upper, lower)
        columns.append(graph.derive(f"probability_{c}", p, [xb_name] + offsets))
    return _class_outputs(graph, columns)


# ── Count models in two parts ───────────────────────────────────────────────


def _zero_inflated_outputs(graph, design, results, offsets) -> list:
    """(1 - F(exog_infl @ params_infl)) * exp(exog @ params_main + offset),
    F the inflation model's (logit or probit) CDF."""
    model = results.model
    params = np.asarray(results.params, dtype=np.float64)
    k_infl = int(model.k_inflate)
    k = len(design.names)
    main = design.linear(graph, "linear_predictor", params[k_infl:k_infl + k])
    infl_names = list(model.exog_names)[:k_infl]
    exog_infl = np.asarray(model.exog_infl, dtype=np.float64)
    infl_link = {"Logit": "logit", "Probit": "probit"}.get(type(model.model_infl).__name__)
    if infl_link is None:
        raise NotImplementedError(f"zero inflation by {type(model.model_infl).__name__}")
    slots, coef, intercept = [], [], 0.0
    for j, name in enumerate(infl_names):
        value = params[j]
        if np.all(exog_infl[:, j] == 1.0):
            intercept += value
            continue
        column = name[len("inflate_"):] if name.startswith("inflate_") else name
        frame = getattr(model.data, "frame", None)
        if frame is not None and column in frame.columns and not np.array_equal(
                np.asarray(frame[column], dtype=float), exog_infl[:, j]):
            raise NotImplementedError(f"the inflation column {column!r} is not the data "
                                      "column of that name")
        graph.add_input(column)
        slots.append(column)
        coef.append(value)
    infl = (graph.linear("inflation_predictor", slots, coef, intercept) if slots
            else None)
    infl_eta = _ref(infl) if infl else _num(intercept)
    mean = _fn("mul", _fn("sub", _num(1), _cdf(infl_link, infl_eta)),
               _fn("exp", _with_offsets(_ref(main), offsets)))
    out = graph.derive("prediction", mean, [main] + ([infl] if infl else []) + offsets,
                       omle.OutputRole.PREDICTION)
    return [_output(out)]


def _prob_nonzero(count_model, mu, params):
    """statsmodels' _prob_nonzero of a Poisson or NegativeBinomialP part."""
    name = type(count_model).__name__
    if name == "Poisson":
        return _fn("neg", _fn("expm1", _fn("neg", mu)))
    if name == "NegativeBinomialP":
        alpha, p = float(params[-1]), float(count_model.parameterization)
        return _fn("sub", _num(1), _fn("pow", _fn("add", _num(1), _fn(
            "mul", _num(alpha), _fn("pow", mu, _num(p - 1)))), _num(-1 / alpha)))
    raise NotImplementedError(f"a hurdle part of {name}")


def _hurdle_outputs(graph, design, results) -> list:
    """P(y > 0) from the zero part, times the count part's mean, divided by
    its own P(y > 0): statsmodels' prob_main * mu2 / prob_ntrunc."""
    model = results.model
    params = np.asarray(results.params, dtype=np.float64)
    k = len(design.names)
    k_zero = int((len(params) - model.k_extra1 - model.k_extra2) / 2) + model.k_extra1
    p_zero, p_main = params[:k_zero], params[k_zero:]
    eta1 = design.linear(graph, "zero_predictor", p_zero[:k])
    eta2 = design.linear(graph, "linear_predictor", p_main[:k])
    mu1, mu2 = _fn("exp", _ref(eta1)), _fn("exp", _ref(eta2))
    mean = _fn("div", _fn("mul", _prob_nonzero(model.model1.model_main, mu1, p_zero), mu2),
               _prob_nonzero(model.model2.model_main, mu2, p_main))
    out = graph.derive("prediction", mean, [eta1, eta2], omle.OutputRole.PREDICTION)
    return [_output(out)]


def _phreg_outputs(graph, design, results, offsets) -> list:
    """PHReg: the log hazard ratio X @ params + offset, which is what
    results.predict gives by default, and the hazard ratio, its exp."""
    params = np.asarray(results.params, dtype=np.float64)
    if offsets:
        eta = design.linear(graph, "linear_predictor", params)
        lhr = graph.derive("prediction", _with_offsets(_ref(eta), offsets), [eta] + offsets,
                           omle.OutputRole.PREDICTION)
    else:
        lhr = design.linear(graph, "prediction", params, role=omle.OutputRole.PREDICTION)
    hr = graph.derive("hazard_ratio", _fn("exp", _ref(lhr)), [lhr],
                      omle.OutputRole.TRANSFORMED_VALUE)
    return [_output(lhr), _output(hr, omle.OutputRole.TRANSFORMED_VALUE)]


# ── The expected outputs, for the verification cases ───────────────────────


def _expected_outputs(results, model, X, kind, design, offsets, outputs, random_effects,
                      intervals) -> dict:
    """What statsmodels predicts for the sample data, by output name."""
    kwargs = {k: np.asarray(X[k], dtype=np.float64) for k in offsets}
    data = X
    if design.cols is None:
        extra = set(offsets)
        arr = np.asarray(X[[c for c in X.columns if c not in extra]]
                         if hasattr(X, "columns") else X, dtype=np.float64)
        if design.intercepts:
            arr = np.insert(arr, design.intercepts[0], 1.0, axis=1)
        data = arr
    names = [o.name for o in outputs]
    if kind == "phreg":
        lhr = np.asarray(results.predict(exog=data, **kwargs).predicted_values, dtype=np.float64)
        return {names[0]: lhr, names[1]: np.exp(lhr)}
    if kind == "zero_inflated":
        infl = [n[len("inflate_"):] for n in list(model.exog_names)[:model.k_inflate]]
        columns = [c for c in infl if hasattr(X, "columns") and c in X.columns]
        if columns or not model._no_exog_infl:
            exog_infl = np.column_stack([np.asarray(X[c], dtype=float) if c in X.columns
                                         else np.ones(len(X)) for c in infl])
            kwargs["exog_infl"] = exog_infl
    if type(model).__name__ == "GLMGam":
        kwargs["exog_smooth"] = np.column_stack(
            [np.asarray(X[str(s.variable_name)], dtype=np.float64)
             for s in model.smoother.smoothers])
    predicted = np.asarray(results.predict(data, **kwargs), dtype=np.float64)
    if kind in ("multinomial", "ordered"):
        return {names[0]: np.argmax(predicted, axis=1).astype(np.int64), names[1]: predicted}
    if random_effects:
        return {}             # statsmodels does not predict random effects for new data
    out = {names[0]: predicted}
    if intervals is not None:
        frame = results.get_prediction(data, **kwargs).summary_frame(alpha=intervals)
        cols = [c for c in frame.columns if c not in ("mean", "predicted")]
        for name, col in zip(names[1:], cols, strict=True):
            out[name] = np.asarray(frame[col], dtype=np.float64)
    return out
