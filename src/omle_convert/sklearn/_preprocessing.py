"""sklearn.preprocessing → OMLE: StandardScaler, MinMaxScaler, RobustScaler, MaxAbsScaler,
Normalizer, Binarizer, OneHotEncoder, OrdinalEncoder, FunctionTransformer (→ Derive nodes)."""
from __future__ import annotations

from typing import Optional

import numpy as np

import omle
from omle.ir.expression import Expression
from omle.ir.types import Scalar

from .._common import str_or_null
from ._builder import Builder, out_type

# ── FunctionTransformer: numpy func → omle.functions expression ────────────


def _apply(name: str, *args) -> Expression:
    return Expression.from_apply(f"omle.functions.{name}", *args)


def _lit(v: float) -> Expression:
    return Expression.from_literal(Scalar.float(float(v)))


# numpy ufuncs that are one omle.functions function of x.
_UNARY = {
    "log": "log", "log1p": "ln1p", "log2": "log2", "log10": "log10",
    "exp": "exp", "expm1": "expm1", "sqrt": "sqrt",
    "abs": "abs", "absolute": "abs", "fabs": "abs", "negative": "neg",
    "floor": "floor", "ceil": "ceil", "sign": "sign", "rint": "rint",
    "sin": "sin", "cos": "cos", "tan": "tan",
    "arcsin": "asin", "arccos": "acos", "arctan": "atan",
    "sinh": "sinh", "cosh": "cosh", "tanh": "tanh",
    "arcsinh": "asinh", "arccosh": "acosh", "arctanh": "atanh",          # omle.functions 0.3
}


# numpy binary ufuncs, as functools.partial(f, c) gives them: f(c, x).
_BINARY = {"add": "add", "subtract": "sub", "multiply": "mul", "divide": "div",
           "true_divide": "div", "power": "pow", "minimum": "min", "maximum": "max",
           "arctan2": "atan2"}


def _numpy_function(func):
    """(numpy function name, positional scalars, keyword arguments) of func or
    of a functools.partial of one; a name of None for anything else."""
    import functools
    args, kw = (), {}
    if isinstance(func, functools.partial):
        args, kw, func = tuple(func.args), dict(func.keywords or {}), func.func
    name = getattr(func, "__name__", None)
    if getattr(np, name or "", None) is not func:
        name = None
    return name, args, kw


# scipy.special functions a FunctionTransformer may give, each written in the
# format's functions as scipy computes it.
# (boxcox and its kin take lmbda by position only, which a FunctionTransformer
# cannot pass: scikit-learn's PowerTransformer gives Box-Cox, and converts.)
_SCIPY_SPECIAL = ("expit", "logit", "log_expit", "erf", "erfc", "ndtr", "ndtri")


def _scipy_special_function(func):
    """(scipy.special function name, keyword arguments) of func or of a
    functools.partial of one with keywords; a name of None for anything else."""
    import functools
    kw = {}
    if isinstance(func, functools.partial):
        if func.args:
            return None, {}
        kw, func = dict(func.keywords or {}), func.func
    try:
        import scipy.special as sps
    except ImportError:                       # pragma: no cover - scipy comes with sklearn
        return None, {}
    name = getattr(func, "__name__", None)
    if name not in _SCIPY_SPECIAL or getattr(sps, name, None) is not func:
        return None, {}
    return name, kw


def scipy_special_expr(func, x: Expression, kw_args, owner: str) -> "Expression | None":
    """The omle.functions expression of the scipy.special function func applied
    to x, or None when func is none of _SCIPY_SPECIAL."""
    name, kw = _scipy_special_function(func)
    if name is None:
        return None
    kw.update(kw_args or {})
    inf = _lit(np.inf)
    if kw:
        raise NotImplementedError(f"{owner}: scipy.special.{name} with kw_args {sorted(kw)}")
    if name == "expit":
        return _apply("div", _lit(1.0), _apply("add", _lit(1.0), _apply("exp", _apply("neg", x))))
    if name == "logit":
        # log(p / (1 - p)); the ends are -inf and +inf (log of 0 is null here).
        return _apply("case_when", _apply("equal", x, _lit(0.0)), _apply("neg", inf),
                      _apply("equal", x, _lit(1.0)), inf,
                      _apply("log", _apply("div", x, _apply("sub", _lit(1.0), x))))
    if name == "log_expit":
        # scipy's stable form: x - log1p(exp(x)) below 0, -log1p(exp(-x)) above.
        return _apply("case_when", _apply("less_than", x, _lit(0.0)),
                      _apply("sub", x, _apply("ln1p", _apply("exp", x))),
                      _apply("neg", _apply("ln1p", _apply("exp", _apply("neg", x)))))
    if name == "erf":
        return _apply("erf", x)
    if name == "erfc":
        # erfc(x) = 2 Φ(-x √2), which keeps the tail's digits (1 - erf(x) loses them).
        return _apply("mul", _lit(2.0), _apply("stdNormalCDF",
                                               _apply("mul", _apply("neg", x), _lit(np.sqrt(2.0)))))
    if name == "ndtr":
        return _apply("stdNormalCDF", x)
    return _apply("stdNormalIDF", x)                    # ndtri


def numpy_expr(func, x: Expression, kw_args, owner: str) -> Expression:
    """The omle.functions expression of the numpy function func applied to x,
    with FunctionTransformer's kw_args (and a functools.partial's arguments:
    a binary ufunc's first operand, or keywords). Refuses any other function,
    and keyword arguments other than those it names."""
    special = scipy_special_expr(func, x, kw_args, owner)
    if special is not None:
        return special
    name, args, kw = _numpy_function(func)
    kw.update(kw_args or {})

    def refuse(why: str = ""):
        raise NotImplementedError(
            f"{owner}: unsupported func {func!r}{why}. Supported numpy functions: "
            f"{', '.join(sorted(_UNARY))}, positive, square, cbrt, reciprocal, exp2, "
            "trunc, round/around, clip, isnan, isinf, isfinite, nan_to_num, and "
            f"functools.partial({'/'.join(sorted(_BINARY))}, scalar); scipy.special "
            f"{', '.join(_SCIPY_SPECIAL)}.")

    if args:
        if name not in _BINARY or len(args) != 1 or np.ndim(args[0]) or kw:
            refuse(" (a partial of a binary ufunc and one scalar)")
        return _apply(_BINARY[name], _lit(args[0]), x)
    if name in ("isnan", "isinf", "isfinite"):
        if kw:
            refuse(f" with kw_args {sorted(kw)}")
        nan = _apply("is_missing", x)
        # A comparison with NaN is null, where numpy's is False.
        inf = _apply("coalesce", _apply("or", _apply("equal", x, _lit(np.inf)),
                                        _apply("equal", x, _lit(-np.inf))),
                     Expression.from_literal(Scalar.bool(False)))
        return {"isnan": nan, "isinf": inf,
                "isfinite": _apply("not", _apply("or", nan, inf))}[name]
    if name == "nan_to_num":
        big = float(np.finfo(np.float64).max)
        kw.pop("copy", None)
        nan_v = kw.pop("nan", 0.0)
        pos_v = kw.pop("posinf", None)
        neg_v = kw.pop("neginf", None)
        if kw:
            refuse(f" with kw_args {sorted(kw)}")
        pos_v = big if pos_v is None else pos_v
        neg_v = -big if neg_v is None else neg_v
        return _apply("if", _apply("is_missing", x), _lit(nan_v),
                      _apply("if", _apply("equal", x, _lit(np.inf)), _lit(pos_v),
                             _apply("if", _apply("equal", x, _lit(-np.inf)), _lit(neg_v), x)))

    if name == "clip":
        lo = kw.pop("a_min", kw.pop("min", None))
        hi = kw.pop("a_max", kw.pop("max", None))
        if kw or (lo is None and hi is None) or np.ndim(lo) or np.ndim(hi):
            refuse(" (clip needs scalar bounds a_min / a_max and no other argument)")
        return _apply("clip", x, _lit(-np.inf if lo is None else lo),
                      _lit(np.inf if hi is None else hi))
    if name in ("round", "around"):
        decimals = int(kw.pop("decimals", 0))
        if kw:
            refuse(f" with kw_args {sorted(kw)}")
        if decimals == 0:
            return _apply("rint", x)
        # numpy's own steps: scale, round half to even, scale back.
        scale = 10.0 ** abs(decimals)
        if decimals > 0:
            return _apply("div", _apply("rint", _apply("mul", x, _lit(scale))), _lit(scale))
        return _apply("mul", _apply("rint", _apply("div", x, _lit(scale))), _lit(scale))
    if kw:
        refuse(f" with kw_args {sorted(kw)}")
    if name in _UNARY:
        return _apply(_UNARY[name], x)
    if name == "positive":
        return x
    if name == "square":
        return _apply("mul", x, x)
    if name == "cbrt":                       # the real cube root (omle.functions 0.3)
        return _apply("cbrt", x)
    if name == "reciprocal":
        return _apply("div", _lit(1.0), x)
    if name == "exp2":
        return _apply("pow", _lit(2.0), x)
    if name == "trunc" or name == "fix":
        return _apply("mul", _apply("sign", x), _apply("floor", _apply("abs", x)))
    refuse()


# scikit-learn treats a norm or scale below 10 * float64 epsilon as zero.
SKLEARN_ZERO_NORM = float(10 * np.finfo(np.float64).eps)

# ── Node helpers ──────────────────────────────────────────────────────────────

def _attr(name: str, **kw) -> omle.Attribute:
    return omle.Attribute(name=name, **kw)


def _feature_node(op: str, input_name, output_name: str,
                  attributes: list[omle.Attribute], builder: Builder,
                  node_name: str = "",
                  output_type: Optional[omle.TensorType] = None) -> str:
    inputs = ([omle.NodeInput(name=n) for n in input_name]
              if isinstance(input_name, list) else [omle.NodeInput(name=input_name)])
    builder.add_node(omle.Node(
        name=node_name or output_name,
        domain="omle.feature",
        op=op,
        inputs=inputs,
        outputs=[omle.NodeOutput(name=output_name, type=output_type)],
        attributes=attributes,
    ))
    return output_name


def _core_node(op: str, input_names: list[str], output_name: str,
               attributes: list[omle.Attribute], builder: Builder,
               node_name: str = "",
               output_type: Optional[omle.TensorType] = None) -> str:
    builder.add_node(omle.Node(
        name=node_name or output_name,
        domain="omle.core",
        op=op,
        inputs=[omle.NodeInput(name=n) for n in input_names],
        outputs=[omle.NodeOutput(name=output_name, type=output_type)],
        attributes=attributes,
    ))
    return output_name


# ── FunctionTransformer ───────────────────────────────────────────────────────

def _function_transformer(t, input_name: str, prefix: str, builder: Builder) -> str:
    """Convert a ``FunctionTransformer`` to a single ``Derive`` node.

    ``None`` func is treated as passthrough.  Recognised numpy functions are
    mapped to the corresponding ``omle.functions.*`` expression.  A single
    Derive node handles any number of input columns; the runtime evaluates the
    expression column-by-column and assembles a matrix output.
    """
    func = getattr(t, "func", None)
    if func is None:
        return input_name  # passthrough
    reduced = _row_reduction(t, input_name, prefix, builder)
    if reduced is not None:
        return reduced

    expr = numpy_expr(func, Expression.from_ref(input_name), getattr(t, "kw_args", None),
                      "FunctionTransformer")
    out = builder.unique_name(f"{prefix}_derive")
    n_cols = getattr(t, "n_features_in_", None)
    builder.add_node(omle.Node(
        name=out, domain="omle.core", op="Derive",
        inputs=[omle.NodeInput(name=input_name)],
        outputs=[omle.NodeOutput(name=out, type=out_type(n_cols) if n_cols is not None else None)],
        attributes=[omle.Attribute(name="expr", expr=expr)],
    ))
    return out


# np.sum and its kind over axis=1: arithmetic across a row's columns.
_REDUCTIONS = {"sum": "add", "nansum": "add", "prod": "mul", "mean": "add",
               "max": "max", "amax": "max", "min": "min", "amin": "min"}


def _row_reduction(t, input_name, prefix, builder):
    """FunctionTransformer(np.sum, kw_args={"axis": 1, ...}) and the like: one
    column, the row's columns folded left to right as numpy does for a few of
    them (its pairwise sum groups them differently beyond eight, so a sum can
    differ in the last bits there). None for any other function."""
    name, args, kw = _numpy_function(t.func)
    kw.update(getattr(t, "kw_args", None) or {})
    if name not in _REDUCTIONS or args or kw.get("axis") not in (1, -1):
        return None
    kw.pop("axis")
    kw.pop("keepdims", None)
    if kw:
        raise NotImplementedError(f"FunctionTransformer: np.{name} with kw_args {sorted(kw)}")
    n = int(t.n_features_in_)
    cols = [_core_node("TakeSlots", [input_name], builder.unique_name(f"{prefix}_col{j}"),
                       [omle.Attribute(name="indices", ints=[j])], builder,
                       output_type=out_type(1)) for j in range(n)]
    if name == "nansum":        # NaN counts as 0
        terms = [_apply("coalesce", Expression.from_ref(c), _lit(0.0)) for c in cols]
    else:
        terms = [Expression.from_ref(c) for c in cols]
    expr = terms[0]
    for term in terms[1:]:
        expr = _apply(_REDUCTIONS[name], expr, term)
    if name == "mean":
        expr = _apply("div", expr, _lit(n))
    out = builder.unique_name(f"{prefix}_{name}")
    builder.add_node(omle.Node(
        name=out, domain="omle.core", op="Derive", inputs=[omle.NodeInput(name=c) for c in cols],
        outputs=[omle.NodeOutput(name=out, type=out_type(1))],
        attributes=[omle.Attribute(name="expr", expr=expr)]))
    return out


# ── Scalers ───────────────────────────────────────────────────────────────────

def _standard_scaler(t, input_name, prefix, builder):
    out = builder.unique_name(f"{prefix}_standard_scaler")
    # with_mean=False still fits mean_ (it is reported, not subtracted) and
    # with_std=False leaves scale_ None: the operator omits what is skipped.
    attrs = []
    if t.with_mean and t.mean_ is not None:
        attrs.append(builder.tensor_attr("mean", f"{prefix}_mean", np.asarray(t.mean_)))
    if t.with_std and t.scale_ is not None:
        attrs.append(builder.tensor_attr("scale", f"{prefix}_scale", np.asarray(t.scale_)))
    return _feature_node("StandardScaler", input_name, out, attrs, builder,
                         output_type=out_type(t.n_features_in_))


def _minmax_scaler(t, input_name, prefix, builder):
    out = builder.unique_name(f"{prefix}_minmax_scaler")
    fr_min, fr_max = t.feature_range
    return _feature_node("MinMaxScaler", input_name, out, [
        builder.tensor_attr("data_min", f"{prefix}_data_min", np.asarray(t.data_min_)),
        # Runtime interprets data_max as the per-feature scale (max - min), not the absolute maximum.
        builder.tensor_attr("data_max", f"{prefix}_data_max", np.asarray(t.data_range_)),
        builder.attr_float("feature_range_min", fr_min),
        builder.attr_float("feature_range_max", fr_max),
    ], builder, output_type=out_type(t.n_features_in_))


def _robust_scaler(t, input_name, prefix, builder):
    out    = builder.unique_name(f"{prefix}_robust_scaler")
    n_feat = t.n_features_in_
    center = np.asarray(t.center_) if t.center_ is not None else np.zeros(n_feat)
    scale  = np.asarray(t.scale_)  if t.scale_  is not None else np.ones(n_feat)
    return _feature_node("RobustScaler", input_name, out, [
        builder.tensor_attr("center", f"{prefix}_center", center),
        builder.tensor_attr("scale",  f"{prefix}_scale",  scale),
    ], builder, output_type=out_type(n_feat))


def _maxabs_scaler(t, input_name, prefix, builder):
    out = builder.unique_name(f"{prefix}_maxabs_scaler")
    return _feature_node("MaxAbsScaler", input_name, out, [
        builder.tensor_attr("scale", f"{prefix}_scale", np.asarray(t.scale_)),
    ], builder, output_type=out_type(t.n_features_in_))


# ── Other feature transformers ────────────────────────────────────────────────

def _normalizer(t, input_name, prefix, builder):
    out = builder.unique_name(f"{prefix}_normalizer")
    # scikit-learn leaves a row whose norm is below 10 * eps unchanged
    # (_handle_zeros_in_scale).
    return _feature_node("Normalizer", input_name, out, [
        _attr("norm", s=str(t.norm)),
        # scikit-learn's threshold is 10 eps of the norms' own dtype.
        builder.attr_float("zero_threshold", 10 * np.finfo(
            np.float32 if builder.precision == omle.DataType.FLOAT32 else np.float64).eps),
    ], builder, output_type=out_type(t.n_features_in_))


def _binarizer(t, input_name, prefix, builder):
    out = builder.unique_name(f"{prefix}_binarizer")
    # One threshold for every column: `thresholds` of shape [1], as the
    # registry defines it (a scalar `threshold` is not an attribute of it).
    return _feature_node("Binarizer", input_name, out, [
        builder.tensor_attr("thresholds", f"{prefix}_thresholds",
                            np.array([float(t.threshold)], dtype=np.float64)),
    ], builder, output_type=out_type(t.n_features_in_))


# ── Encoders ──────────────────────────────────────────────────────────────────

def _cats_are_strings(cats) -> bool:
    """True when a feature's fitted categories are strings rather than numbers."""
    return getattr(cats, "dtype", None) is None or cats.dtype.kind in "OUSa"


def _row_policies(t) -> list:
    """An encoder's handle_unknown="error" (scikit-learn's default) as the
    spec's row errors: a value it did not see at fit raises, a missing one too
    unless it saw one (omle.feature 0.5 on_unknown / on_missing)."""
    if getattr(t, "handle_unknown", "error") != "error":
        return []
    return [omle.Attribute(name="on_unknown", s="error"), omle.Attribute(name="on_missing", s="error")]


def _ohe_group(t_cats, input_names, prefix, builder, suffix, policies=()):
    """Emit one OneHotEncoder node over features that share a category dtype."""
    offsets = [0]
    for cats in t_cats:
        offsets.append(offsets[-1] + len(cats))
    n_out = offsets[-1]
    out = builder.unique_name(f"{prefix}_ohe{suffix}")

    if _cats_are_strings(t_cats[0]):
        cats_attr = builder.string_tensor_attr(
            "categories", f"{prefix}_cats{suffix}",
            [str_or_null(c) for cats in t_cats for c in cats])
    else:
        flat = np.concatenate([np.asarray(c) for c in t_cats])
        # Keep the fitted dtype: the runtime matches a numeric input against
        # numeric categories by value, and stringifying would force it down the
        # string path with an input it cannot compare.
        cats_attr = (builder.int_tensor_attr if flat.dtype.kind in "iu"
                     else builder.tensor_attr)(
            "categories", f"{prefix}_cats{suffix}", flat)

    return _feature_node("OneHotEncoder", input_names, out, [
        cats_attr,
        builder.int_tensor_attr("category_offsets", f"{prefix}_cat_offsets{suffix}",
                                np.array(offsets, dtype=np.int64)),
        *policies,
    ], builder, output_type=out_type(n_out)), n_out


def _ohe(t, input_name, prefix, builder):
    """OneHotEncoder → one node per run of features sharing a category dtype.

    The operator spec gives ``categories`` as a single rank-1 tensor holding the
    concatenated vocabulary for every input, so one node can carry only one
    category dtype. sklearn keeps ``categories_`` per feature and they need not
    agree — ``['f','m']`` beside ``[1, 2, 3]``. Emitting one stringified tensor
    for all of them left integer columns declared against string categories,
    which the runtime cannot match.

    Features are split into *contiguous* runs rather than grouped globally:
    output column order follows feature order, and grouping would reorder the
    columns whenever dtypes interleave.
    """
    names = input_name if isinstance(input_name, list) else None
    if names is None or len(t.categories_) < 2:
        # One tensor for every column, or a single feature: nothing to split.
        return _ohe_group(list(t.categories_), input_name, prefix, builder, "",
                          _row_policies(t))[0]

    runs: list[tuple[list, list[str]]] = []
    for cats, name in zip(t.categories_, names, strict=True):
        is_str = _cats_are_strings(cats)
        if runs and _cats_are_strings(runs[-1][0][0]) == is_str:
            runs[-1][0].append(cats)
            runs[-1][1].append(name)
        else:
            runs.append(([cats], [name]))

    if len(runs) == 1:
        return _ohe_group(runs[0][0], runs[0][1], prefix, builder, "", _row_policies(t))[0]

    outs, widths = [], 0
    for i, (cats_run, names_run) in enumerate(runs):
        out_i, n_i = _ohe_group(cats_run, names_run, prefix, builder, f"_{i}",
                                _row_policies(t))
        outs.append(out_i)
        widths += n_i
    concat = builder.unique_name(f"{prefix}_ohe")
    _core_node("Concat", outs, concat, [], builder, output_type=out_type(widths))
    return concat


def _ordinal_encoder(t, input_name, prefix, builder):
    """OrdinalEncoder: single node with concatenated category vocab and offset index.

    A category learned from missing values (NaN, last in categories_) is a null
    category, encoded as encoded_missing_value with the others numbered without
    it; an unseen value is unknown_value under handle_unknown="use_encoded_value".
    Without either, the encoded value is the category's position, and NaN for
    an unseen one.
    """
    all_cats = [str_or_null(c) for cats in t.categories_ for c in cats]
    offsets = [0]
    for cats in t.categories_:
        offsets.append(offsets[-1] + len(cats))
    out = builder.unique_name(f"{prefix}_ordinal")
    attrs = [
        builder.string_tensor_attr("categories",       f"{prefix}_cats",        all_cats),
        builder.int_tensor_attr(   "category_offsets", f"{prefix}_cat_offsets", np.array(offsets, dtype=np.int64)),
    ]
    has_missing = any(c is None for c in all_cats)
    known = getattr(t, "handle_unknown", "error") == "use_encoded_value"
    if has_missing or known:
        missing_code = float(getattr(t, "encoded_missing_value", np.nan))
        values = []
        for cats in t.categories_:
            k = 0
            for c in cats:
                if str_or_null(c) is None:
                    values.append(missing_code)
                else:
                    values.append(float(k))
                    k += 1
        unknown = float(t.unknown_value) if known else np.nan
        attrs += [
            builder.tensor_attr("encoded_values", f"{prefix}_values",
                                np.array(values, dtype=np.float64)),
            builder.tensor_attr("default_values", f"{prefix}_unk",
                                np.full(len(t.categories_), unknown, dtype=np.float64)),
        ]
    attrs += _row_policies(t)
    return _feature_node("OrdinalEncoder", input_name, out, attrs, builder,
                         output_type=out_type(len(t.categories_)))


def _ordinal_encoder_with_values(
    categories_per_feat: list[list],
    values_per_feat: list[list[float]],
    unknown_values: list[float],
    input_name,
    prefix: str,
    builder: "Builder",
) -> str:
    """OrdinalEncoder variant that returns float lookup values instead of ordinal indices.

    Used by category_encoders: each category maps to a precomputed float (e.g. target mean).
    unknown_values[f] is the fallback for unseen categories in feature f.
    """
    all_cats = [str_or_null(c) for cats in categories_per_feat for c in cats]
    all_vals = [float(v) for vals in values_per_feat for v in vals]
    offsets = [0]
    for cats in categories_per_feat:
        offsets.append(offsets[-1] + len(cats))
    out = builder.unique_name(f"{prefix}_ordinal")
    attrs = [
        builder.string_tensor_attr("categories",       f"{prefix}_cats",        all_cats),
        builder.int_tensor_attr(   "category_offsets", f"{prefix}_cat_offsets", np.array(offsets, dtype=np.int64)),
        builder.tensor_attr(       "encoded_values",   f"{prefix}_values",      np.array(all_vals,      dtype=np.float64)),
        builder.tensor_attr(       "default_values",   f"{prefix}_unk",         np.array(unknown_values, dtype=np.float64)),
    ]
    return _feature_node("OrdinalEncoder", input_name, out, attrs, builder,
                         output_type=out_type(len(categories_per_feat)))


# ── Label / binning encoders ──────────────────────────────────────────────────

def _label_encoder(t, input_name, prefix, builder):
    """LabelEncoder: single node with label vocab and offset index."""
    labels = [str_or_null(c) for c in t.classes_]
    out = builder.unique_name(f"{prefix}_label_encoder")
    return _feature_node("LabelEncoder", input_name, out, [
        builder.string_tensor_attr("labels",        f"{prefix}_labels",        labels),
        builder.int_tensor_attr(   "label_offsets", f"{prefix}_label_offsets", np.array([0, len(labels)], dtype=np.int64)),
    ], builder, output_type=out_type(1))


def _label_binarizer(t, input_name, prefix, builder):
    """LabelBinarizer → LabelBinarize operator."""
    n_out = 1 if len(t.classes_) == 2 else len(t.classes_)
    out = builder.unique_name(f"{prefix}_label_binarizer")
    return _feature_node("LabelBinarizer", input_name, out, [
        builder.string_tensor_attr("classes", f"{prefix}_classes", [str(c) for c in t.classes_]),
        _attr("neg_label", i=int(t.neg_label)),
        _attr("pos_label", i=int(t.pos_label)),
    ], builder, output_type=out_type(n_out))


def _target_encoder(t, input_name, prefix, builder):
    """TargetEncoder (sklearn 1.3+) → single TargetEncoder node over full input matrix."""
    target_type = getattr(t, "target_type_", "continuous")
    if target_type == "binary":
        target_kind = "binary"
    elif target_type == "multiclass":
        target_kind = "multiclass"
    else:
        target_kind = "regression"

    # Concatenate categories across all features; build cumulative offsets.
    all_cats = []
    offsets = [0]
    for cats in t.categories_:
        all_cats.extend(str_or_null(c) for c in cats)
        offsets.append(len(all_cats))

    # Encoded values: shape [C_total], or [C_total, K] for a multiclass
    # target, whose encodings_ hold feature i's class j at [j + i * K].
    if target_kind == "multiclass":
        k = len(t.classes_)
        enc = np.concatenate([
            np.column_stack([np.asarray(t.encodings_[j + i * k]) for j in range(k)])
            for i in range(len(t.categories_))], axis=0)
    else:
        enc = np.concatenate([np.asarray(e) for e in t.encodings_], axis=0)

    # Default values: shape [F] or [F, K].
    if target_kind == "multiclass":
        target_mean = np.asarray(t.target_mean_).ravel()
        default_val = np.tile(target_mean, (len(t.categories_), 1))
    else:
        default_val = np.array([float(t.target_mean_)] * len(t.categories_))

    n_out = t.n_features_in_ * (len(t.target_mean_) if target_kind == "multiclass" else 1)
    out = builder.unique_name(f"{prefix}_target_encoder")
    return _feature_node("TargetEncoder", input_name, out, [
        builder.string_tensor_attr("categories",       f"{prefix}_cats",    all_cats),
        builder.int_tensor_attr(   "category_offsets", f"{prefix}_offsets", np.array(offsets, dtype=np.int64)),
        builder.tensor_attr(       "encoded_values",   f"{prefix}_enc",     enc),
        builder.tensor_attr(       "default_values",   f"{prefix}_def",     default_val),
        _attr("target_kind",  s=target_kind),
    ], builder, output_type=out_type(n_out))


def _multi_label_binarizer(t, input_name, prefix, builder):
    out = builder.unique_name(f"{prefix}_multilabel_binarizer")
    return _feature_node("MultiLabelBinarizer", input_name, out, [
        builder.string_tensor_attr("classes", f"{prefix}_classes", [str(c) for c in t.classes_]),
    ], builder, output_type=out_type(len(t.classes_)))


def _power_transformer(t, input_name, prefix, builder):
    method = t.method.replace("-", "_")  # "box-cox" → "box_cox", "yeo-johnson" → "yeo_johnson"
    attrs = [
        _attr("method", s=method),
        builder.tensor_attr("lambdas", f"{prefix}_lambdas", np.asarray(t.lambdas_)),
        _attr("standardize", b=bool(t.standardize)),
    ]
    if t.standardize:
        attrs.append(builder.tensor_attr("mean",  f"{prefix}_mean",  np.asarray(t._scaler.mean_)))
        attrs.append(builder.tensor_attr("scale", f"{prefix}_scale", np.asarray(t._scaler.scale_)))
    out = builder.unique_name(f"{prefix}_power_transformer")
    return _feature_node("PowerTransformer", input_name, out, attrs, builder,
                         output_type=out_type(t.n_features_in_))


def _quantile_transformer(t, input_name, prefix, builder):
    # Runtime op_quantile_transformer expects:
    #   "quantiles"  : [n_quantiles] — the quantile levels (0..1) = t.references_
    #   "references" : [n_features, n_quantiles] — feature values per level = t.quantiles_.T
    out = builder.unique_name(f"{prefix}_quantile_transformer")
    return _feature_node("QuantileTransformer", input_name, out, [
        builder.tensor_attr("quantiles",  f"{prefix}_quantiles",  np.asarray(t.references_)),
        builder.tensor_attr("references", f"{prefix}_references", np.asarray(t.quantiles_).T.copy()),
        _attr("output_distribution", s=t.output_distribution),
    ], builder, output_type=out_type(t.n_features_in_))


def _spline_transformer(t, input_name, prefix, builder):
    if t.extrapolation == "linear" and t.degree <= 1 and len(t.bsplines_) > 1:
        # transform raises its loop's degree to degree + 1 for the first
        # feature and keeps it, so it extrapolates every later feature with
        # other boundary knots than it would that feature alone.
        raise NotImplementedError(
            "SplineTransformer(extrapolation='linear', degree<=1) on more than one "
            "feature: scikit-learn extrapolates the second and later features "
            "inconsistently. Use one SplineTransformer per column (a "
            "ColumnTransformer), or degree >= 2.")
    # Store augmented knot vectors as [n_aug, n_features] so the runtime can read
    # per-feature knots as knots[k * n_features + f] (row k, col f).
    knot_matrix = np.array([bs.t for bs in t.bsplines_], dtype=np.float64).T  # [n_aug, n_features]
    out = builder.unique_name(f"{prefix}_spline_transformer")
    return _feature_node("SplineTransformer", input_name, out, [
        builder.tensor_attr("knots", f"{prefix}_knots", knot_matrix),
        _attr("degree", i=int(t.degree)),
        _attr("include_bias", b=bool(t.include_bias)),
        _attr("extrapolation", s=str(t.extrapolation)),
        # scikit-learn 1.8+: "zeros" makes a missing value's splines 0.
        _attr("handle_missing", s=str(getattr(t, "handle_missing", "error"))),
    ], builder, output_type=out_type(t.n_features_out_))


def _polynomial_features(t, input_name, prefix, builder):
    degree = t.degree
    if isinstance(degree, (tuple, list)):
        min_degree, max_degree = int(degree[0]), int(degree[1])
    else:
        min_degree = int(getattr(t, "min_degree", 0))
        max_degree = int(degree)
    out = builder.unique_name(f"{prefix}_poly_features")
    return _feature_node("PolynomialFeatures", input_name, out, [
        _attr("min_degree", i=min_degree),
        _attr("max_degree", i=max_degree),
        _attr("interaction_only", b=bool(t.interaction_only)),
        _attr("include_bias",     b=bool(t.include_bias)),
        builder.int_tensor_attr("powers", f"{prefix}_poly_powers",
                                np.asarray(t.powers_, dtype=np.int64)),
    ], builder, output_type=out_type(t.n_output_features_))


def _kbins_discretizer(t, input_name, prefix, builder):
    encode = t.encode  # 'ordinal', 'onehot', 'onehot-dense'
    n_features = len(t.bin_edges_)

    # Build concatenated boundaries and per-feature offsets.
    all_boundaries: list[float] = []
    boundary_offsets: list[int] = [0]
    for edges in t.bin_edges_:
        interior = edges[1:-1].tolist()
        all_boundaries.extend(interior)
        boundary_offsets.append(len(all_boundaries))

    bkt_attrs = [
        builder.tensor_attr("boundaries", f"{prefix}_boundaries",
                            np.array(all_boundaries, dtype=np.float64)),
        builder.int_tensor_attr("boundary_offsets", f"{prefix}_boundary_offsets",
                                np.array(boundary_offsets, dtype=np.int64)),
    ]

    bkt = builder.unique_name(f"{input_name}_btk")
    _feature_node("Bucketizer", input_name, bkt, bkt_attrs, builder,
                  node_name=builder.unique_node_name(f"{prefix}_bucketizer"),
                  output_type=out_type(n_features))

    if encode == "ordinal":
        return bkt

    # OneHotEncoder over all features: concatenated bin-index categories + offsets.
    all_cats = [str(j) for i in range(n_features) for j in range(int(t.n_bins_[i]))]
    cat_offsets = [0]
    total_bins = 0
    for i in range(n_features):
        total_bins += int(t.n_bins_[i])
        cat_offsets.append(total_bins)
    ohe = builder.unique_name(f"{bkt}_ohe")
    _feature_node("OneHotEncoder", bkt, ohe, [
        builder.string_tensor_attr("categories",       f"{prefix}_cats",        all_cats),
        builder.int_tensor_attr(   "category_offsets", f"{prefix}_cat_offsets", np.array(cat_offsets, dtype=np.int64)),
    ], builder, node_name=builder.unique_node_name(f"{prefix}_one_hot_encoder"),
       output_type=out_type(total_bins))

    if encode == "onehot":
        out = builder.unique_name(f"{ohe}_sparse")
        return _core_node("DenseToSparse", [ohe], out, [], builder,
                          node_name=builder.unique_node_name(f"{prefix}_dense_to_sparse"))
    return ohe
