"""feature-engine transformers: each works on its ``variables`` columns of a
DataFrame and leaves the others as they are. Each changed or new column is one
``Derive`` of the columns it reads, written from the fitted dictionaries
(``imputer_dict_``, ``encoder_dict_``, the caps, the lambdas,
``binner_dict_``) as feature-engine's ``transform`` computes it.

The step's output is its columns in ``get_feature_names_out()`` order: a list
of per-column tensors when the input was one (strings pass through), else one
matrix.
"""

from __future__ import annotations

import math
from typing import Callable

import numpy as np

import omle
from omle.ir.expression import Expression
from omle.ir.types import Scalar

from ._builder import Builder

_F64 = omle.DataType.FLOAT64
_STR = omle.DataType.STRING


def _fn(name: str, *args: Expression) -> Expression:
    return Expression.from_apply(f"omle.functions.{name}", *args)


def _lit(v) -> Expression:
    if isinstance(v, str):
        return Expression.from_literal(Scalar.string(v))
    if isinstance(v, (bool, np.bool_)):
        return Expression.from_literal(Scalar.bool(bool(v)))
    if isinstance(v, (int, np.integer)):
        return Expression.from_literal(Scalar.int(int(v)))
    return Expression.from_literal(Scalar.float(float(v)))


_NAN = Expression.from_literal(Scalar.float(float("nan")))


def _is_nan(v) -> bool:
    return isinstance(v, float) and math.isnan(v)


class _Columns:
    """The step's input columns by name: per-column tensors, or the slots of
    one matrix taken out as they are asked for."""

    def __init__(self, input_name, names_in: list, prefix: str, builder: Builder):
        self.builder, self.prefix, self.names_in = builder, prefix, names_in
        self.matrix = None if isinstance(input_name, list) else input_name
        self.by_name = dict(zip(names_in, input_name, strict=True)) if self.matrix is None else {}

    def __getitem__(self, name: str) -> str:
        if name not in self.by_name:
            out = self.builder.unique_name(f"{self.prefix}_{name}")
            self.builder.add_node(omle.Node(
                name=out, domain="omle.core", op="TakeSlots",
                inputs=[omle.NodeInput(name=self.matrix)],
                outputs=[omle.NodeOutput(name=out, type=omle.TensorType(dtype=_F64, shape=[-1]))],
                attributes=[omle.Attribute(name="indices", ints=[self.names_in.index(name)])]))
            self.by_name[name] = out
        return self.by_name[name]


def _derive(builder: Builder, prefix: str, name: str, expr: Expression, reads: list[str],
            dtype=_F64) -> str:
    out = builder.unique_name(f"{prefix}_{name}")
    builder.add_node(omle.Node(
        name=out, domain="omle.core", op="Derive",
        inputs=[omle.NodeInput(name=r) for r in dict.fromkeys(reads)],
        outputs=[omle.NodeOutput(name=out, type=omle.TensorType(dtype=dtype, shape=[-1]))],
        attributes=[omle.Attribute(name="expr", expr=expr)]))
    return out


def _each(t, cols: _Columns, prefix, builder, make: Callable[[str, Expression], Expression],
          dtype=_F64) -> dict:
    """One Derive per variable, make(variable, x) its value."""
    return {v: _derive(builder, prefix, str(v), make(v, Expression.from_ref(cols[str(v)])),
                       [cols[str(v)]], dtype)
            for v in t.variables_}


# ── Imputation ────────────────────────────────────────────────────────────────

def _imputer(t, cols, prefix, builder):
    values = t.imputer_dict_
    string = any(isinstance(values[v], str) for v in t.variables_)
    return _each(t, cols, prefix, builder, lambda v, x: _fn("coalesce", x, _lit(values[v])),
                 _STR if string else _F64)


def _add_missing_indicator(t, cols, prefix, builder):
    return {f"{v}_na": _derive(builder, prefix, f"{v}_na",
                               _fn("cast", _fn("is_missing", Expression.from_ref(cols[str(v)])),
                                   _lit("INT64")), [cols[str(v)]])
            for v in t.variables_}


# ── Encoding ──────────────────────────────────────────────────────────────────

def _unseen(t, mapped: Expression, x: Expression) -> Expression:
    """What an encoder gives where its map has no value: null ('ignore'), its
    unseen value ('encode'), or a row error ('raise': feature-engine raises
    where a null is left after mapping)."""
    unseen = getattr(t, "unseen", "ignore")
    if unseen == "encode":
        return _fn("coalesce", mapped, _lit(t._unseen))
    if unseen == "raise":
        return _fn("error_if", _fn("is_missing", mapped),
                   _lit(f"{type(t).__name__}: a category not seen in fit, or a missing value"),
                   mapped)
    return mapped


def _mapping_encoder(t, cols, prefix, builder):
    """OrdinalEncoder, CountFrequencyEncoder, MeanEncoder, WoEEncoder: each
    category its learned number."""
    def make(v, x):
        pairs = []
        for cat, value in t.encoder_dict_[v].items():
            if _is_nan(cat) or cat is None:
                continue
            pairs += [_lit(cat), _lit(float(value))]
        mapped = _fn("map_values", x, *pairs, _NAN) if pairs else _NAN
        return _unseen(t, mapped, x)
    return _each(t, cols, prefix, builder, make)


def _one_hot(t, cols, prefix, builder):
    """A column of 1 / 0 per category kept, named <variable>_<category>."""
    out = {}
    for v in t.variables_:
        x = cols[str(v)]
        for cat in t.encoder_dict_[v]:
            name = f"{v}_{cat}"
            out[name] = _derive(builder, prefix, name, _fn("cast", _fn(
                "coalesce", _fn("equal", Expression.from_ref(x), _lit(cat)), _lit(False)),
                _lit("INT64")), [x])
    return out


def _rare_label(t, cols, prefix, builder):
    """A category outside the frequent ones is replace_with."""
    def make(v, x):
        frequent = [c for c in t.encoder_dict_[v] if not _is_nan(c)]
        keep = _fn("in", x, *map(_lit, frequent)) if frequent else _lit(False)
        return _fn("case_when", keep, x, _lit(t.replace_with))
    string = isinstance(t.replace_with, str)
    return _each(t, cols, prefix, builder, make, _STR if string else _F64)


# ── Outliers ──────────────────────────────────────────────────────────────────

def _capper(t, cols, prefix, builder):
    """Winsorizer, ArbitraryOutlierCapper: a value past a cap is the cap (a
    null stays null)."""
    right = getattr(t, "right_tail_caps_", {}) or {}
    left = getattr(t, "left_tail_caps_", {}) or {}

    def make(v, x):
        args = []
        if v in right:
            args += [_fn("greater_than", x, _lit(float(right[v]))), _lit(float(right[v]))]
        if v in left:
            args += [_fn("less_than", x, _lit(float(left[v]))), _lit(float(left[v]))]
        return _fn("case_when", *args, x) if args else x
    return _each(t, cols, prefix, builder, make)


# ── Transformation ────────────────────────────────────────────────────────────

def _refuse_where(cond: Expression, what: str, value: Expression) -> Expression:
    """feature-engine raises for the values its function is not defined at: a
    row error here."""
    return _fn("error_if", cond, _lit(what), value)


def _log(t, cols, prefix, builder):
    base = "log10" if str(getattr(t, "base", "e")) == "10" else "log"
    c = getattr(t, "C_", None)
    offset = (lambda v: float(c[v] if isinstance(c, dict) else c)) if c is not None else (lambda v: 0.0)

    def make(v, x):
        shifted = _fn("add", x, _lit(offset(v))) if offset(v) else x
        return _refuse_where(_fn("less_or_equal", shifted, _lit(0.0)),
                             f"{type(t).__name__}: a value its log is not defined at",
                             _fn(base, shifted))
    return _each(t, cols, prefix, builder, make)


def _reciprocal(t, cols, prefix, builder):
    return _each(t, cols, prefix, builder, lambda v, x: _refuse_where(
        _fn("equal", x, _lit(0.0)), "ReciprocalTransformer: a zero", _fn("div", _lit(1.0), x)))


def _power(t, cols, prefix, builder):
    return _each(t, cols, prefix, builder, lambda v, x: _fn("pow", x, _lit(float(t.exp))))


def _arcsin(t, cols, prefix, builder):
    return _each(t, cols, prefix, builder, lambda v, x: _refuse_where(
        _fn("or", _fn("less_than", x, _lit(0.0)), _fn("greater_than", x, _lit(1.0))),
        "ArcsinTransformer: a value outside [0, 1]", _fn("asin", _fn("sqrt", x))))


def _box_cox(t, cols, prefix, builder):
    """scipy's boxcox at the fitted lambda: log(x) at 0, else
    expm1(lambda * log(x)) / lambda."""
    def make(v, x):
        lam = float(t.lambda_dict_[v])
        value = _fn("log", x) if lam == 0 else _fn(
            "div", _fn("expm1", _fn("mul", _lit(lam), _fn("log", x))), _lit(lam))
        return _refuse_where(_fn("less_or_equal", x, _lit(0.0)),
                             "BoxCoxTransformer: a value <= 0", value)
    return _each(t, cols, prefix, builder, make)


def _yeo_johnson(t, cols, prefix, builder):
    """scipy's yeojohnson at the fitted lambda, in its expm1 / log1p forms."""
    def make(v, x):
        lam = float(t.lambda_dict_[v])
        pos = _fn("ln1p", x) if abs(lam) < np.spacing(1.0) else _fn(
            "div", _fn("expm1", _fn("mul", _lit(lam), _fn("ln1p", x))), _lit(lam))
        neg = (_fn("neg", _fn("ln1p", _fn("neg", x))) if abs(lam - 2) < np.spacing(1.0) else
               _fn("neg", _fn("div", _fn("expm1", _fn("mul", _lit(2 - lam),
                                                        _fn("ln1p", _fn("neg", x)))),
                              _lit(2 - lam))))
        return _fn("if", _fn("greater_or_equal", x, _lit(0.0)), pos, neg)
    return _each(t, cols, prefix, builder, make)


# ── Discretisation ────────────────────────────────────────────────────────────

def _discretiser(t, cols, prefix, builder):
    """pd.cut(x, bins, labels=False, include_lowest=True): the number of bins
    below x's, (e_i, e_i+1] with the first closed; null outside the bins."""
    if getattr(t, "return_boundaries", False):
        raise NotImplementedError(f"{type(t).__name__}(return_boundaries=True): the intervals' "
                                  "text is pandas' formatting")

    def make(v, x):
        edges = [float(e) for e in t.binner_dict_[v]]
        index = _lit(0)
        for e in edges[1:-1]:
            index = _fn("add", index, _fn("cast", _fn("greater_than", x, _lit(e)), _lit("INT64")))
        outside = _fn("or", _fn("less_than", x, _lit(edges[0])), _fn("greater_than", x, _lit(edges[-1])))
        return _fn("case_when", outside, _NAN, index)
    return _each(t, cols, prefix, builder, make)


# ── Creation ──────────────────────────────────────────────────────────────────

def _cyclical(t, cols, prefix, builder):
    out = {}
    for v in t.variables_:
        x = cols[str(v)]
        k = 2.0 * np.pi / float(t.max_values_[v])
        for fn in ("sin", "cos"):
            out[f"{v}_{fn}"] = _derive(builder, prefix, f"{v}_{fn}", _fn(
                fn, _fn("mul", Expression.from_ref(x), _lit(k))), [x])
    return out


# ── Selection: only columns leave ────────────────────────────────────────────

def _selection(t, cols, prefix, builder):
    return {}


_CONVERTERS: dict[str, Callable] = {
    "MeanMedianImputer": _imputer, "ArbitraryNumberImputer": _imputer,
    "EndTailImputer": _imputer, "CategoricalImputer": _imputer,
    "AddMissingIndicator": _add_missing_indicator,
    "OrdinalEncoder": _mapping_encoder, "CountFrequencyEncoder": _mapping_encoder,
    "MeanEncoder": _mapping_encoder, "WoEEncoder": _mapping_encoder,
    "OneHotEncoder": _one_hot, "RareLabelEncoder": _rare_label,
    "Winsorizer": _capper, "ArbitraryOutlierCapper": _capper,
    "LogTransformer": _log, "LogCpTransformer": _log, "ReciprocalTransformer": _reciprocal,
    "PowerTransformer": _power, "ArcsinTransformer": _arcsin,
    "BoxCoxTransformer": _box_cox, "YeoJohnsonTransformer": _yeo_johnson,
    "EqualFrequencyDiscretiser": _discretiser, "EqualWidthDiscretiser": _discretiser,
    "ArbitraryDiscretiser": _discretiser,
    "CyclicalFeatures": _cyclical,
    "DropFeatures": _selection, "DropConstantFeatures": _selection,
    "DropDuplicateFeatures": _selection, "DropCorrelatedFeatures": _selection,
    "SmartCorrelatedSelection": _selection, "DropMissingData": None,
}


def feature_engine_transformer(t, input_name, prefix: str, builder: Builder):
    """Convert a fitted feature-engine transformer. Returns its output columns:
    a list of per-column tensors for a per-column input, else one matrix."""
    cls = type(t).__name__
    fn = _CONVERTERS.get(cls)
    if fn is None:
        why = ("it drops rows, and a model gives one output row per input row"
               if cls in ("DropMissingData", "OutlierTrimmer") else "not supported")
        raise NotImplementedError(
            f"feature-engine {cls}: {why}. Supported: "
            f"{', '.join(sorted(k for k, v in _CONVERTERS.items() if v is not None))}.")
    names_in = [str(c) for c in t.feature_names_in_]
    cols = _Columns(input_name, names_in, prefix, builder)
    made = {str(k): v for k, v in fn(t, cols, prefix, builder).items()}
    names_out = [str(c) for c in t.get_feature_names_out()]
    result = [made[n] if n in made else cols[n] for n in names_out]
    if isinstance(input_name, list):
        return result
    if len(result) == 1:
        return result[0]
    out = builder.unique_name(f"{prefix}_out")
    builder.add_node(omle.Node(
        name=out, domain="omle.core", op="Concat",
        inputs=[omle.NodeInput(name=r) for r in result],
        outputs=[omle.NodeOutput(name=out, type=omle.TensorType(dtype=_F64, shape=[-1, len(result)]))]))
    return out
