"""sklearn.impute → OMLE: SimpleImputer, MissingIndicator, KNNImputer."""
from __future__ import annotations

import contextlib

import numpy as np

import omle

from ._builder import Builder, out_type


def _attr(name, **kw):
    return omle.Attribute(name=name, **kw)


def _feature_node(op, input_name, output_name, attributes, builder, output_type=None):
    inputs = ([omle.NodeInput(name=n) for n in input_name]
              if isinstance(input_name, list) else [omle.NodeInput(name=input_name)])
    builder.add_node(omle.Node(
        name=output_name, domain="omle.feature", op=op,
        inputs=inputs,
        outputs=[omle.NodeOutput(name=output_name, type=output_type)],
        attributes=attributes,
    ))
    return output_name


def _take(name: str, keep: list, prefix: str, builder: Builder,
          dtype: omle.DataType = omle.DataType.FLOAT64) -> tuple:
    """The columns *keep* of *name*: (output name, width)."""
    kept = builder.unique_name(f"{prefix}_kept")
    builder.add_node(omle.Node(
        name=kept, domain="omle.core", op="TakeSlots",
        inputs=[omle.NodeInput(name=name)],
        outputs=[omle.NodeOutput(name=kept, type=out_type(len(keep), dtype))],
        attributes=[omle.Attribute(name="indices", ints=keep)],
    ))
    return kept, len(keep)


def _marker(t):
    """The fitted imputer's missing_values when it is a number other than
    NaN (None for NaN / None, which the operators already read as missing).
    A string marker is refused."""
    mv = getattr(t, "missing_values", np.nan)
    if mv is None or type(mv).__name__ == "NAType" or (isinstance(mv, float) and np.isnan(mv)):
        return None                                  # None, pandas.NA, NaN
    if isinstance(mv, (int, float, np.integer, np.floating)) and not isinstance(mv, bool):
        return float(mv)
    raise NotImplementedError(f"{type(t).__name__}(missing_values={mv!r}): only a number "
                              "or NaN converts")


def mark_missing(t, input_name, prefix: str, builder: Builder):
    """input_name with t's numeric missing_values marker read as missing
    (NaN), as each imputer's operator expects; unchanged for a NaN marker."""
    from ._more import _derive, _fn, _num, _ref
    mv = _marker(t)
    if mv is None:
        return input_name

    def mark(name, width):
        return _derive(builder, f"{prefix}_marked", _fn(
            "if", _fn("equal", _ref(name), _num(mv)), _num(np.nan), _ref(name)), [name],
            shape=(-1,) if width is None else (-1, width))

    if isinstance(input_name, list):
        return [mark(n, None) for n in input_name]
    return mark(input_name, int(t.n_features_in_))


def _with_indicator(t, input_name, imputed: str, width: int, prefix: str,
                    builder: Builder) -> str:
    """add_indicator=True: scikit-learn appends its MissingIndicator's columns
    (indicator_, fitted on the imputer's input) after the imputed ones."""
    ind = getattr(t, "indicator_", None)
    if not getattr(t, "add_indicator", False) or ind is None:
        return imputed
    flags = _missing_indicator(ind, mark_missing(ind, input_name, f"{prefix}_ind", builder),
                               f"{prefix}_indicator", builder, marked=True)
    n_ind = ind.n_features_in_ if ind.features == "all" else len(ind.features_)
    out = builder.unique_name(f"{prefix}_with_indicator")
    builder.add_node(omle.Node(
        name=out, domain="omle.core", op="Concat",
        inputs=[omle.NodeInput(name=imputed), omle.NodeInput(name=flags)],
        outputs=[omle.NodeOutput(name=out, type=out_type(width + n_ind))],
    ))
    return out


def _imputer(t, input_name: str, prefix: str, builder: Builder, *,
             marked: bool = False) -> str:
    raw = input_name
    if not marked:
        input_name = mark_missing(t, input_name, prefix, builder)
    out = builder.unique_name(f"{prefix}_imputer")
    stats = np.asarray(t.statistics_)
    if stats.dtype.kind in "OUS":
        # String columns (most_frequent or constant): the fills as strings, a
        # missing input being a null string; a missing statistic stays null.
        from .._common import str_or_null
        fills = [str_or_null(v) for v in stats]
        empty = np.array([f is None for f in fills])
        _feature_node("Imputer", input_name, out, [
            builder.string_tensor_attr("fill_tensor", f"{prefix}_fill", fills),
        ], builder, output_type=out_type(t.n_features_in_, omle.DataType.STRING))
    else:
        empty = np.isnan(stats) if stats.dtype.kind == "f" else np.zeros(len(stats), bool)
        _feature_node("Imputer", input_name, out, [
            builder.tensor_attr("fill_tensor", f"{prefix}_fill", stats),
        ], builder, output_type=out_type(t.n_features_in_))
    width = t.n_features_in_
    # A column with no value at fit time has a missing statistic, and
    # scikit-learn drops it from the output unless keep_empty_features (or the
    # constant strategy, which fills it).
    if (t.strategy != "constant" and not getattr(t, "keep_empty_features", False)
            and empty.any()):
        out, width = _take(out, np.flatnonzero(~empty).tolist(), prefix, builder,
                           omle.DataType.STRING if stats.dtype.kind in "OUS"
                           else omle.DataType.FLOAT64)
    return _with_indicator(t, raw, out, width, prefix, builder)


def _missing_indicator(t, input_name: str, prefix: str, builder: Builder, *,
                       marked: bool = False) -> str:
    if not marked:
        input_name = mark_missing(t, input_name, prefix, builder)
    features_mode = "all" if getattr(t, "features", "missing-only") == "all" else "missing_only"
    attrs = [_attr("features_mode", s=features_mode)]
    if features_mode == "missing_only":
        attrs.append(builder.int_tensor_attr(
            "feature_indices", f"{prefix}_feature_indices",
            np.asarray(t.features_, dtype=np.int64),
        ))
    attrs.append(_attr("error_on_new", b=bool(t.error_on_new)))
    out = builder.unique_name(f"{prefix}_missing_indicator")
    n_out = t.n_features_in_ if features_mode == "all" else len(t.features_)
    return _feature_node("MissingIndicator", input_name, out, attrs, builder,
                         output_type=out_type(n_out, dtype=omle.DataType.BOOL))


def _knn_imputer(t, input_name: str, prefix: str, builder: Builder) -> str:
    raw = input_name
    input_name = mark_missing(t, input_name, prefix, builder)
    fit_x = np.asarray(t._fit_X, dtype=np.float64)
    if _marker(t) is not None:                       # the training rows hold the marker too
        fit_x = np.where(fit_x == _marker(t), np.nan, fit_x)
    out = builder.unique_name(f"{prefix}_knn_imputer")
    _feature_node("KNNImputer", input_name, out, [
        builder.tensor_attr("train_features", f"{prefix}_train_features", fit_x),
        _attr("n_neighbors", i=int(t.n_neighbors)),
        _attr("weights", s=str(t.weights)),
        _attr("metric", s="nan_euclidean"),
        _attr("keep_empty_features", b=bool(getattr(t, "keep_empty_features", False))),
        # scikit-learn's nan_euclidean_distances formula, cancellation included.
        _attr("distance_formula", s="expanded"),
    ], builder, output_type=out_type(t._fit_X.shape[1]))
    width = t._fit_X.shape[1]
    # scikit-learn drops a column with no value at fit time unless
    # keep_empty_features; the operator imputes it as null there.
    empty = np.all(np.isnan(fit_x), axis=0)
    if empty.any() and not getattr(t, "keep_empty_features", False):
        out, width = _take(out, np.flatnonzero(~empty).tolist(), prefix, builder)
    return _with_indicator(t, raw, out, width, prefix, builder)


def _knn_calc_impute(self, dist_pot_donors, n_neighbors, fit_X_col, mask_fit_X_col):
    """scikit-learn's KNNImputer._calc_impute with the operator's donor order:
    nearest first, ties by training-row index, NaN distances last, and the
    weighted mean summed in that order, in the distances' dtype. (scikit-learn
    selects with np.argpartition, whose choice among ties is numpy's.)"""
    d = np.asarray(dist_pot_donors)
    order = np.argsort(np.where(np.isnan(d), np.inf, d), axis=1, kind="stable")[:, :n_neighbors]
    dd = np.take_along_axis(d, order, axis=1)
    if self.weights == "distance":
        with np.errstate(divide="ignore"):
            w = (1.0 / dd).astype(d.dtype)
        inf = np.isinf(w)
        rows = inf.any(axis=1)
        w[rows] = inf[rows]
        w[np.isnan(w)] = 0
    else:
        w = np.ones_like(dd)
        w[np.isnan(dd)] = 0
    v = np.asarray(fit_X_col)[order]
    num = np.zeros(len(d), dtype=d.dtype)
    den = np.zeros(len(d), dtype=d.dtype)
    for j in range(order.shape[1]):
        num = num + w[:, j] * v[:, j]
        den = den + w[:, j]
    return num / den


@contextlib.contextmanager
def knn_imputer_references():
    """Within this block KNNImputer picks its donors as the operator does
    (see _knn_calc_impute), on scikit-learn's own distances. Where ties
    straddle the n-th donor, as float32 cancellation makes common on large
    values, scikit-learn's own choice is numpy's and no consumer reproduces
    it: the verification case failed at load. Callable weights keep
    scikit-learn's code. (A class-level patch, so not for concurrent
    conversions.)"""
    from sklearn.impute import KNNImputer
    original = KNNImputer._calc_impute

    def _calc_impute(self, dist_pot_donors, n_neighbors, fit_X_col, mask_fit_X_col):
        if self.weights not in ("uniform", "distance"):
            return original(self, dist_pot_donors, n_neighbors, fit_X_col, mask_fit_X_col)
        return _knn_calc_impute(self, dist_pot_donors, n_neighbors, fit_X_col, mask_fit_X_col)

    KNNImputer._calc_impute = _calc_impute
    try:
        yield
    finally:
        KNNImputer._calc_impute = original
