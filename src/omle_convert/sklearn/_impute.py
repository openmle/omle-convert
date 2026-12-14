"""sklearn.impute → OMLE: SimpleImputer, MissingIndicator, KNNImputer."""
from __future__ import annotations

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


def _take(name: str, keep: list, prefix: str, builder: Builder) -> tuple:
    """The columns *keep* of *name*: (output name, width)."""
    kept = builder.unique_name(f"{prefix}_kept")
    builder.add_node(omle.Node(
        name=kept, domain="omle.core", op="TakeSlots",
        inputs=[omle.NodeInput(name=name)],
        outputs=[omle.NodeOutput(name=kept, type=out_type(len(keep)))],
        attributes=[omle.Attribute(name="indices", ints=keep)],
    ))
    return kept, len(keep)


def _with_indicator(t, input_name, imputed: str, width: int, prefix: str,
                    builder: Builder) -> str:
    """add_indicator=True: scikit-learn appends its MissingIndicator's columns
    (indicator_, fitted on the imputer's input) after the imputed ones."""
    ind = getattr(t, "indicator_", None)
    if not getattr(t, "add_indicator", False) or ind is None:
        return imputed
    flags = _missing_indicator(ind, input_name, f"{prefix}_indicator", builder)
    n_ind = ind.n_features_in_ if ind.features == "all" else len(ind.features_)
    out = builder.unique_name(f"{prefix}_with_indicator")
    builder.add_node(omle.Node(
        name=out, domain="omle.core", op="Concat",
        inputs=[omle.NodeInput(name=imputed), omle.NodeInput(name=flags)],
        outputs=[omle.NodeOutput(name=out, type=out_type(width + n_ind))],
    ))
    return out


def _imputer(t, input_name: str, prefix: str, builder: Builder) -> str:
    out = builder.unique_name(f"{prefix}_imputer")
    stats = np.asarray(t.statistics_)
    _feature_node("Imputer", input_name, out, [
        builder.tensor_attr("fill_tensor", f"{prefix}_fill", stats),
    ], builder, output_type=out_type(t.n_features_in_))
    width = t.n_features_in_
    # A column with no value at fit time has a NaN statistic, and scikit-learn
    # drops it from the output unless keep_empty_features (or the constant
    # strategy, which fills it).
    if (t.strategy != "constant" and not getattr(t, "keep_empty_features", False)
            and stats.dtype.kind == "f" and np.isnan(stats).any()):
        out, width = _take(out, np.flatnonzero(~np.isnan(stats)).tolist(), prefix, builder)
    return _with_indicator(t, input_name, out, width, prefix, builder)


def _missing_indicator(t, input_name: str, prefix: str, builder: Builder) -> str:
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
    out = builder.unique_name(f"{prefix}_knn_imputer")
    _feature_node("KNNImputer", input_name, out, [
        builder.tensor_attr("train_features", f"{prefix}_train_features", np.asarray(t._fit_X)),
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
    empty = np.all(np.isnan(np.asarray(t._fit_X, dtype=float)), axis=0)
    if empty.any() and not getattr(t, "keep_empty_features", False):
        out, width = _take(out, np.flatnonzero(~empty).tolist(), prefix, builder)
    return _with_indicator(t, input_name, out, width, prefix, builder)
