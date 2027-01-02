"""More scikit-learn classes, lowered onto the operators the others use.

Estimators here end, as every estimator converter does, in a node whose
outputs are ``y_pred`` (and ``y_prob`` for a classifier with probabilities)
or ``cluster_id``; transformers return the name of their output tensor.
Each lowering reproduces the class's own arithmetic (its ``predict``,
``predict_proba`` or ``transform``), and anything it cannot is refused with
NotImplementedError rather than approximated.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

import omle
from omle.ir.bodies import (
    SVM,
    Clustering,
    GaussianMixtureClustering,
    KernelSVM,
    Linear,
    PrototypeClustering,
)
from omle.ir.enums import (
    CovarianceType,
    DistanceMeasure,
    PostTransform,
    SVMKernelType,
)
from omle.ir.expression import Expression
from omle.ir.types import Scalar

from .._common import TaskType
from ._builder import Builder, _node_inputs, out_type, sklearn_at_least

_F64 = omle.DataType.FLOAT64


# ── Small builders ──────────────────────────────────────────────────────────


def _fn(name, *args):
    return Expression.from_apply(f"omle.functions.{name}", *args)


def _num(v: float):
    return Expression.from_literal(Scalar.float(float(v)))


def _ref(name: str):
    return Expression.from_ref(name)


def _derive(builder: Builder, base: str, expr, inputs: list, *, name: str = "",
            role=None, shape=(-1,)) -> str:
    out = name or builder.unique_name(base)
    builder.add_node(omle.Node(
        name=builder.unique_name(f"{base}_node") if name else out, domain="omle.core",
        op="Derive", inputs=[omle.NodeInput(name=n) for n in dict.fromkeys(inputs)],
        outputs=[omle.NodeOutput(name=out, role=role or omle.OutputRole.INTERMEDIATE,
                                 type=omle.TensorType(dtype=_F64, shape=list(shape)))],
        attributes=[omle.Attribute(name="expr", expr=expr)]))
    return out


def _core(builder: Builder, op: str, base: str, inputs: list, attributes=(), *, name: str = "",
          role=None, dtype=_F64, shape=(-1,)) -> str:
    out = name or builder.unique_name(base)
    builder.add_node(omle.Node(
        name=builder.unique_name(f"{base}_node") if name else out, domain="omle.core", op=op,
        inputs=[omle.NodeInput(name=n) for n in inputs],
        outputs=[omle.NodeOutput(name=out, role=role or omle.OutputRole.INTERMEDIATE,
                                 type=omle.TensorType(dtype=dtype, shape=list(shape)))],
        attributes=list(attributes)))
    return out


def _columns(builder: Builder, tensor: str, k: int, base: str) -> list:
    """Each column of a [N, k] tensor as its own [N] tensor."""
    return [_core(builder, "TakeSlots", f"{base}_{j}", [tensor],
                  [omle.Attribute(name="indices", ints=[j])]) for j in range(k)]


def _linear(builder: Builder, base: str, input_name, coef, intercept=None, *,
            post=PostTransform.IDENTITY, task=TaskType.TRANSFORM,
            outputs: Optional[list] = None) -> str:
    """A Linear node: X @ coef.T + intercept (coef [k, F] or [F])."""
    coef = np.asarray(coef, dtype=np.float64)
    k = coef.shape[0] if coef.ndim == 2 else 1
    out = builder.unique_name(base)
    builder.add_node(omle.Node(
        name=out, domain="omle.ml", op="Linear", inputs=_node_inputs(input_name),
        outputs=outputs or [omle.NodeOutput(name=out, type=out_type(k) if coef.ndim == 2
                                            else omle.TensorType(dtype=_F64, shape=[-1]))],
        linear=Linear(
            task_type=task,
            coefficients=builder.body_tensor_value(f"{base}_coef", coef),
            intercept=(builder.body_tensor_value(f"{base}_intercept",
                                                 np.atleast_1d(np.asarray(intercept, dtype=np.float64)))
                       if intercept is not None else None),
            post_transform=post)))
    return outputs[0].name if outputs else out


def _project(builder: Builder, base: str, input_name, components) -> str:
    """X @ components.T, as a TruncatedSVD node."""
    components = np.asarray(components.toarray() if hasattr(components, "toarray") else components,
                            dtype=np.float64)
    out = builder.unique_name(base)
    builder.add_node(omle.Node(
        name=out, domain="omle.feature", op="TruncatedSVD", inputs=_node_inputs(input_name),
        outputs=[omle.NodeOutput(name=out, type=out_type(components.shape[0]))],
        attributes=[builder.tensor_attr("components", f"{base}_components", components)]))
    return out


def _scale(builder: Builder, base: str, input_name, mean, scale) -> str:
    """(X - mean) / scale, as a StandardScaler node."""
    mean = np.asarray(mean, dtype=np.float64)
    out = builder.unique_name(base)
    builder.add_node(omle.Node(
        name=out, domain="omle.feature", op="StandardScaler", inputs=_node_inputs(input_name),
        outputs=[omle.NodeOutput(name=out, type=out_type(len(mean)))],
        attributes=[builder.tensor_attr("mean", f"{base}_mean", mean),
                    builder.tensor_attr("scale", f"{base}_scale",
                                        np.asarray(scale, dtype=np.float64))]))
    return out


def _class_outputs(builder: Builder, columns: list, *, prob: bool = True) -> None:
    """Per-class columns as y_prob [N, K] (or a decision matrix) and y_pred,
    the column of the largest value."""
    k = len(columns)
    matrix = _core(builder, "Concat", "y_prob" if prob else "decision", columns,
                   name="y_prob" if prob else "", shape=(-1, k),
                   role=omle.OutputRole.PROBABILITY if prob else None)
    _core(builder, "ArgMax", "y_pred", [matrix], name="y_pred", dtype=omle.DataType.INT64,
          role=omle.OutputRole.PREDICTION)


# ── Wrappers: predict through an inner fitted estimator ─────────────────────

_UNWRAP = {
    "GridSearchCV": "best_estimator_", "RandomizedSearchCV": "best_estimator_",
    "HalvingGridSearchCV": "best_estimator_", "HalvingRandomSearchCV": "best_estimator_",
    "RANSACRegressor": "estimator_", "SelfTrainingClassifier": "estimator_",
    "FrozenEstimator": "estimator",
}


def unwrap(est):
    """The fitted estimator a wrapper predicts with (a search's best
    estimator, RANSAC's inlier fit, ...); others as they are."""
    while type(est).__name__ in _UNWRAP:
        inner = getattr(est, _UNWRAP[type(est).__name__], None)
        if inner is None:
            raise NotImplementedError(f"{type(est).__name__}: no fitted estimator to convert "
                                      "(a search fitted with refit=False?)")
        est = inner
    return est


def _convert(est, input_name, task, n_classes, builder, prefix):
    from ._estimators import (
        convert_estimator_to_node,  # circular at import time
    )
    return convert_estimator_to_node(est, input_name, task, n_classes, builder,
                                     name_prefix=prefix)


def _rfe(est, input_name, task, n_classes, builder) -> None:
    """RFE / RFECV: the selected columns, then the estimator fitted on them."""
    cols = np.flatnonzero(est.support_).tolist()
    sliced = _core(builder, "TakeSlots", "rfe_selected", [input_name] if isinstance(
        input_name, str) else input_name, [omle.Attribute(name="indices", ints=cols)],
        shape=(-1, len(cols)))
    _convert(est.estimator_, sliced, task, n_classes, builder, "")


def _inverse_target(transformer, y, j: int = 0):
    """TransformedTargetRegressor's transformer_.inverse_transform of y,
    target j's column."""
    name = type(transformer).__name__
    if name == "FunctionTransformer":
        from ._preprocessing import numpy_expr
        f = transformer.inverse_func
        if f is None:
            return y
        return numpy_expr(f, y, transformer.inv_kw_args, "TransformedTargetRegressor inverse_func")
    if name == "StandardScaler":
        if transformer.scale_ is not None:
            y = _fn("mul", y, _num(transformer.scale_[j]))
        if transformer.mean_ is not None and transformer.with_mean:
            y = _fn("add", y, _num(transformer.mean_[j]))
        return y
    if name == "MinMaxScaler":
        return _fn("div", _fn("sub", y, _num(transformer.min_[j])), _num(transformer.scale_[j]))
    if name == "MaxAbsScaler":
        return _fn("mul", y, _num(transformer.scale_[j]))
    if name == "RobustScaler":
        if transformer.scale_ is not None:
            y = _fn("mul", y, _num(transformer.scale_[j]))
        if transformer.center_ is not None:
            y = _fn("add", y, _num(transformer.center_[j]))
        return y
    raise NotImplementedError(f"TransformedTargetRegressor with a {name} transformer")


def _quantile_inverse(builder, y: str, qt, j: int, base: str) -> str:
    """QuantileTransformer.inverse_transform of column j, as scikit-learn's
    _transform_col: the normal CDF first for output_distribution='normal';
    interpolation from references_ to quantiles_[:, j]; values within 1e-7
    of 0 or 1 the end quantiles."""
    refs = np.asarray(qt.references_, dtype=np.float64)
    quant = np.asarray(qt.quantiles_, dtype=np.float64)[:, j]
    u = y
    if qt.output_distribution == "normal":
        u = _derive(builder, f"{base}_cdf", _fn("stdNormalCDF", _ref(y)), [y])
    interp = builder.unique_name(f"{base}_interp")
    builder.add_node(omle.Node(
        name=interp, domain="omle.feature", op="NormContinuous", inputs=[omle.NodeInput(name=u)],
        outputs=[omle.NodeOutput(name=interp, type=omle.TensorType(dtype=_F64, shape=[-1]))],
        attributes=[builder.tensor_attr("orig_points", f"{base}_refs", refs),
                    builder.tensor_attr("norm_points", f"{base}_quantiles", quant),
                    builder.int_tensor_attr("point_offsets", f"{base}_offsets",
                                            np.array([0, len(refs)], dtype=np.int64)),
                    omle.Attribute(name="outlier_treatment", s="as_extreme_values")]))
    bound = 1e-7                                   # scikit-learn's BOUNDS_THRESHOLD
    return _derive(builder, f"{base}_inverse", _fn(
        "if", _fn("less_than", _ref(u), _num(bound)), _num(quant[0]), _fn(
            "if", _fn("greater_than", _ref(u), _num(1 - bound)), _num(quant[-1]), _ref(interp))),
        [u, interp])


def _inverse_column(builder, transformer, y: str, j: int, base: str) -> str:
    """transformer.inverse_transform of target column j, whose values are the
    tensor y: the name of the tensor it gives. A Pipeline is its steps'
    inverses, last step first; each other transformer is one of the
    expression inverses (_inverse_target), QuantileTransformer's
    interpolation, PowerTransformer's or KBinsDiscretizer's."""
    name = type(transformer).__name__
    if name == "Pipeline":
        for k, (_, step) in reversed(list(enumerate(transformer.steps))):
            if step is not None and step != "passthrough":
                y = _inverse_column(builder, step, y, j, f"{base}_s{k}")
        return y
    if name == "QuantileTransformer":
        return _quantile_inverse(builder, y, transformer, j, base)
    if name == "PowerTransformer":
        return _derive(builder, f"{base}_inverse", _power_inverse(transformer, _ref(y), j), [y])
    if name == "KBinsDiscretizer":
        if transformer.encode != "ordinal":
            raise NotImplementedError("TransformedTargetRegressor with a one-hot KBinsDiscretizer")
        # bin_centers[y.astype(int64)]: truncated toward zero, a negative
        # index counting from the end, as NumPy indexes.
        edges = np.asarray(transformer.bin_edges_[j], dtype=np.float64)
        centers = (edges[1:] + edges[:-1]) * 0.5
        n = len(centers)
        index = _fn("mul", _fn("sign", _ref(y)), _fn("floor", _fn("abs", _ref(y))))
        expr = _num(float(centers[-1]))
        for k in reversed(range(n - 1)):
            expr = _fn("if", _fn("or", _fn("equal", index, _num(k)), _fn("equal", index, _num(k - n))),
                       _num(float(centers[k])), expr)
        return _derive(builder, f"{base}_inverse", expr, [y])
    return _derive(builder, f"{base}_inverse", _inverse_target(transformer, _ref(y), j), [y])


def _power_inverse(pt, y, j: int):
    """PowerTransformer.inverse_transform of column j: its standardization
    undone, then scipy's inv_boxcox, exp(log1p(l x) / l), or scikit-learn's
    _yeo_johnson_inverse_transform, with their tests for l at 0 (and 2)."""
    if pt.standardize:
        scaler = pt._scaler
        y = _fn("add", _fn("mul", y, _num(float(scaler.scale_[j]))), _num(float(scaler.mean_[j])))
    lam = float(pt.lambdas_[j])
    eps = float(np.spacing(1.0))
    if pt.method == "box-cox":
        if lam == 0:
            return _fn("exp", y)
        return _fn("exp", _fn("div", _fn("ln1p", _fn("mul", _num(lam), y)), _num(lam)))
    if abs(lam) < eps:
        pos = _fn("sub", _fn("exp", y), _num(1))
    else:
        pos = _fn("sub", _fn("pow", _fn("add", _fn("mul", y, _num(lam)), _num(1)), _num(1 / lam)),
                  _num(1))
    if abs(lam - 2) > eps:
        neg = _fn("sub", _num(1), _fn("pow", _fn("add", _fn("mul", _num(-(2 - lam)), y), _num(1)),
                                      _num(1 / (2 - lam))))
    else:
        neg = _fn("sub", _num(1), _fn("exp", _fn("neg", y)))
    return _fn("if", _fn("greater_or_equal", y, _num(0)), pos, neg)


def _transformed_target(est, input_name, task, n_classes, builder) -> None:
    """TransformedTargetRegressor: the regressor's prediction, each target's
    column through the transformer's inverse (_inverse_column)."""
    from . import _n_targets
    t = _n_targets(est.regressor_)
    inner = _convert(est.regressor_, input_name, TaskType.REGRESSION, 1, builder, "ttr_")[0]
    columns = _columns(builder, inner, t, "ttr_y") if t > 1 else [inner]
    cols = [_inverse_column(builder, est.transformer_, c, j, f"ttr{j}")
            for j, c in enumerate(columns)]
    if t == 1:
        _core(builder, "Identity", "y_pred", cols, name="y_pred", role=omle.OutputRole.PREDICTION)
    else:
        _core(builder, "Concat", "y_pred", cols, name="y_pred", role=omle.OutputRole.PREDICTION,
              shape=(-1, t))


def _threshold_classifier(est, input_name, task, n_classes, builder) -> None:
    """FixedThresholdClassifier / TunedThresholdClassifierCV: the positive
    class's score against the threshold, as scikit-learn's
    _threshold_scores_to_class_labels. The score is the positive class's
    probability (predict_proba) or the decision value (decision_function,
    negated when the positive class is the first); "auto" is predict_proba
    when the estimator has it. predict_proba is the estimator's."""
    from ._ensemble import _decision_columns
    inner = est.estimator_
    method = getattr(est, "response_method", "auto")
    if method == "auto":
        method = "predict_proba" if hasattr(inner, "predict_proba") else "decision_function"
    if method not in ("predict_proba", "decision_function"):
        raise NotImplementedError(f"{type(est).__name__}: response_method {method!r}")
    threshold = getattr(est, "best_threshold_", None)
    if threshold is None:
        threshold = est.threshold
        if threshold == "auto":
            threshold = 0.5 if method == "predict_proba" else 0.0
    classes = list(est.classes_)
    pos = getattr(est, "pos_label", None)
    pos_idx = 1 if pos is None else classes.index(pos)
    prob = None
    if hasattr(inner, "predict_proba"):
        prob = _convert(inner, input_name, task, n_classes, builder, "thr_")[1]
    if method == "predict_proba":
        score = _core(builder, "TakeSlots", "thr_score", [prob],
                      [omle.Attribute(name="indices", ints=[pos_idx])])
    else:
        decision = _decision_columns(inner, input_name, builder, "thr_dec_")[0]
        score = decision if pos_idx == 1 else _derive(
            builder, "thr_score", _fn("neg", _ref(decision)), [decision])
    above, below = (1, 0) if pos_idx == 1 else (0, 1)
    _derive(builder, "thr_label", _fn("if", _fn("greater_or_equal", _ref(score), _num(threshold)),
                                      _num(above), _num(below)), [score],
            name="y_pred", role=omle.OutputRole.PREDICTION)
    if prob is not None:
        _core(builder, "Identity", "y_prob", [prob], name="y_prob",
              role=omle.OutputRole.PROBABILITY, shape=(-1, len(classes)))


def _first_column(builder: Builder, input_name) -> str:
    """One [N] column of the input, for a constant to take N from."""
    names = [input_name] if isinstance(input_name, str) else list(input_name)
    return _core(builder, "TakeSlots", "row", names, [omle.Attribute(name="indices", ints=[0])])


def _dummy_regressor(est, input_name, task, n_classes, builder) -> None:
    constant = np.ravel(est.constant_)
    row = _first_column(builder, input_name)
    # A literal, whatever the row holds: scikit-learn ignores X.
    if len(constant) == 1:
        _derive(builder, "dummy", _num(constant[0]), [row], name="y_pred",
                role=omle.OutputRole.PREDICTION)
        return
    cols = [_derive(builder, f"dummy_y{j}", _num(c), [row]) for j, c in enumerate(constant)]
    _core(builder, "Concat", "y_pred", cols, name="y_pred", role=omle.OutputRole.PREDICTION,
          shape=(-1, len(constant)))


def _dummy_output(est, classes, prior, constant):
    """(label index, class probabilities) of one output of a DummyClassifier."""
    classes = list(classes)
    prior = np.asarray(prior, dtype=np.float64)
    strategy = est.strategy
    if strategy in ("most_frequent", "prior"):
        label = int(np.argmax(prior))
        return label, prior if strategy == "prior" else np.eye(len(classes))[label]
    if strategy == "constant":
        label = classes.index(constant)
        return label, np.eye(len(classes))[label]
    raise NotImplementedError(f"DummyClassifier(strategy={strategy!r}) is random")


def _dummy_classifier(est, input_name, task, n_classes, builder) -> None:
    row = _first_column(builder, input_name)
    n_outputs = int(getattr(est, "n_outputs_", 1))
    if n_outputs == 1:
        label, proba = _dummy_output(est, est.classes_, est.class_prior_,
                                     np.ravel(est.constant)[0] if est.constant is not None
                                     else None)
        cols = [_derive(builder, f"dummy_p{j}", _num(p), [row]) for j, p in enumerate(proba)]
        _core(builder, "Concat", "y_prob", cols, name="y_prob", role=omle.OutputRole.PROBABILITY,
              shape=(-1, len(proba)))
        _derive(builder, "dummy_label", _num(label), [row], name="y_pred",
                role=omle.OutputRole.PREDICTION)
        return
    # Several outputs, laid out as MultiOutputClassifier's: y_pred [N, T] of
    # class indices; y_prob [N, T] of each positive class when all are binary.
    constants = np.ravel(est.constant) if est.constant is not None else [None] * n_outputs
    outs = [_dummy_output(est, c, p, k)
            for c, p, k in zip(est.classes_, est.class_prior_, constants, strict=True)]
    labels = [_derive(builder, f"dummy_label{j}", _num(lab), [row])
              for j, (lab, _) in enumerate(outs)]
    _core(builder, "Concat", "y_pred", labels, name="y_pred", role=omle.OutputRole.PREDICTION,
          dtype=omle.DataType.INT64, shape=(-1, n_outputs))
    if all(len(proba) == 2 for _, proba in outs):
        pos = [_derive(builder, f"dummy_pos{j}", _num(proba[1]), [row])
               for j, (_, proba) in enumerate(outs)]
        _core(builder, "Concat", "y_prob", pos, name="y_prob", role=omle.OutputRole.PROBABILITY,
              shape=(-1, n_outputs))


# ── Clustering by the nearest centre ───────────────────────────────────────


def _prototype(builder: Builder, input_name, centers, labels=None, *, name="cluster_id",
               measure=DistanceMeasure.EUCLIDEAN, scores: str = "", role=None) -> str:
    centers = np.asarray(centers, dtype=np.float64)
    k = centers.shape[0]
    outputs = [omle.NodeOutput(name=name, role=role or omle.OutputRole.ENTITY_ID,
                               type=omle.TensorType(dtype=omle.DataType.INT32, shape=[-1]))]
    if scores:
        outputs.append(omle.NodeOutput(name=scores, role=omle.OutputRole.SCORE,
                                       type=omle.TensorType(dtype=_F64, shape=[-1, k])))
    builder.add_node(omle.Node(
        name=builder.unique_name("clustering"), domain="omle.ml", op="Clustering",
        inputs=_node_inputs(input_name), outputs=outputs,
        clustering=Clustering(
            task_type=TaskType.CLUSTERING,
            prototype=PrototypeClustering(
                centers=builder.body_tensor_value("cluster_centers", centers),
                distance_measure=measure,
                cluster_labels=[Scalar.int(int(v)) for v in
                                (labels if labels is not None else range(k))]))))
    return name


def _nearest_center(est, input_name, task, n_classes, builder) -> None:
    """MeanShift, AffinityPropagation: the nearest cluster centre."""
    centers = getattr(est, "cluster_centers_", None)
    if centers is None or len(centers) == 0:
        raise NotImplementedError(f"{type(est).__name__} found no clusters")
    _prototype(builder, input_name, centers)


def _birch(est, input_name, task, n_classes, builder) -> None:
    """The nearest subcluster's label: its index, mapped to its label."""
    labels = np.asarray(est.subcluster_labels_)
    if np.array_equal(labels, np.arange(len(labels))):
        _prototype(builder, input_name, est.subcluster_centers_)
        return
    nearest = _prototype(builder, input_name, est.subcluster_centers_, name="birch_subcluster",
                         role=omle.OutputRole.INTERMEDIATE)
    args = [_ref(nearest)]
    for i, label in enumerate(labels):
        args += [_num(i), _num(label)]
    _derive(builder, "birch_label", _fn("map_values", *args), [nearest], name="cluster_id",
            role=omle.OutputRole.ENTITY_ID)


def _bisecting_kmeans(est, input_name, task, n_classes, builder) -> None:
    """BisectingKMeans predicts down its bisection tree: at each split the
    nearer of the two children's centres (the left on a tie), as
    _predict_recursive does. Distances to every centre come from one
    Clustering node's scores; the walk is a Derive."""
    nodes, centers = [], []

    shift = getattr(est, "_X_mean", None)       # the tree's centres are centred on it

    def collect(node):
        nodes.append(node)
        centers.append(node.center + shift if shift is not None else node.center)
        if node.left is not None:
            collect(node.left)
            collect(node.right)
    collect(est._bisecting_tree)
    index = {id(n): i for i, n in enumerate(nodes)}
    _prototype(builder, input_name, np.array(centers), name="bkm_nearest", scores="bkm_distances")
    dist = _columns(builder, "bkm_distances", len(centers), "bkm_d")

    def walk(node):
        if node.left is None:
            return _num(node.label)
        return _fn("if", _fn("less_or_equal", _ref(dist[index[id(node.left)]]),
                             _ref(dist[index[id(node.right)]])), walk(node.left), walk(node.right))
    _derive(builder, "bkm_label", walk(est._bisecting_tree), dist, name="cluster_id",
            role=omle.OutputRole.ENTITY_ID)


def _gmm_node(builder, input_name, weights, means, covariances, prec_chol, *, label_name,
              prob_name, label_role, prob_role=omle.OutputRole.PROBABILITY,
              cov_type=CovarianceType.FULL) -> None:
    k = len(weights)
    builder.add_node(omle.Node(
        name=builder.unique_name("gaussian_mixture"), domain="omle.ml", op="Clustering",
        inputs=_node_inputs(input_name),
        outputs=[omle.NodeOutput(name=label_name, role=label_role,
                                 type=omle.TensorType(dtype=omle.DataType.INT32, shape=[-1])),
                 omle.NodeOutput(name=prob_name, role=prob_role,
                                 type=omle.TensorType(dtype=_F64, shape=[-1, k]))],
        clustering=Clustering(
            task_type=TaskType.CLUSTERING,
            gaussian_mixture=GaussianMixtureClustering(
                weights=builder.body_tensor_value("gmm_weights", np.asarray(weights)),
                means=builder.body_tensor_value("gmm_means", np.asarray(means)),
                covariances=builder.body_tensor_value("gmm_covariances", np.asarray(covariances)),
                covariance_type=cov_type,
                component_labels=[Scalar.int(i) for i in range(k)],
                precisions_cholesky=(builder.body_tensor_value("gmm_precisions_cholesky",
                                                               np.asarray(prec_chol))
                                     if prec_chol is not None else None)))))


def _bayesian_gaussian_mixture(est, input_name, task, n_classes, builder) -> None:
    """A Gaussian mixture whose weights carry BayesianGaussianMixture's
    per-component terms: its weighted log probability is log N(x) (from
    precisions_cholesky_) plus a constant per component, which the mixture's
    log weight can hold."""
    from scipy.special import digamma
    d = est.means_.shape[1]
    k = len(est.weights_)
    log_w = est._estimate_log_weights()
    log_lambda = d * np.log(2.0) + np.sum(
        digamma(0.5 * (est.degrees_of_freedom_ - np.arange(0, d)[:, np.newaxis])), 0)
    extra = (-0.5 * d * np.log(est.degrees_of_freedom_)
             + 0.5 * (log_lambda - d / est.mean_precision_))
    logits = log_w + extra
    weights = np.exp(logits - logits.max())
    weights /= weights.sum()
    # scikit-learn scores with precisions_cholesky_; the diagonal and
    # spherical layouts carry no Cholesky factor, so their covariances are
    # the ones it implies, 1 / precision_cholesky^2.
    prec = np.asarray(est.precisions_cholesky_, dtype=np.float64)
    cov_type = est.covariance_type
    if cov_type == "full":
        covs, chol, kind = est.covariances_, prec, CovarianceType.FULL
    elif cov_type == "tied":
        covs = np.tile(np.asarray(est.covariances_)[np.newaxis], (k, 1, 1))
        chol, kind = np.tile(prec[np.newaxis], (k, 1, 1)), CovarianceType.FULL
    elif cov_type == "diag":
        covs, chol, kind = 1.0 / prec ** 2, None, CovarianceType.DIAGONAL
    else:
        covs, chol, kind = 1.0 / prec ** 2, None, CovarianceType.SPHERICAL
    _gmm_node(builder, input_name, weights, est.means_, covs, chol, label_name="cluster_id",
              prob_name="probability", label_role=omle.OutputRole.ENTITY_ID, cov_type=kind)


# ── Discriminant analysis and centroids ─────────────────────────────────────


def _qda(est, input_name, task, n_classes, builder) -> None:
    """QuadraticDiscriminantAnalysis is a Gaussian mixture: the class priors
    as weights, each class's covariance R diag(S) R' from its rotations and
    scalings; its posterior is predict_proba, its argmax predict."""
    covs, prec_chols = [], []
    for R, S in zip(est.rotations_, est.scalings_, strict=True):
        cov = (R * S) @ R.T
        chol = np.linalg.cholesky(cov)
        prec_chols.append(np.linalg.solve(chol, np.eye(len(S))).T)
        covs.append(cov)
    _gmm_node(builder, input_name, est.priors_, est.means_, np.array(covs), np.array(prec_chols),
              label_name="y_pred", prob_name="y_prob", label_role=omle.OutputRole.PREDICTION)


def _nearest_centroid(est, input_name, task, n_classes, builder) -> None:
    """NearestCentroid: with uniform priors, predict is the nearest centroid;
    predict_proba (euclidean) is a softmax of -d^2 + 2 log prior in the
    within-class standard deviation's units, which is a Gaussian mixture of
    spherical variance 1/2 with weights prior^2."""
    k = len(est.classes_)
    metric = est.metric
    measure = {"euclidean": DistanceMeasure.EUCLIDEAN,
               "manhattan": DistanceMeasure.MANHATTAN}.get(metric)
    if measure is None:
        raise NotImplementedError(f"NearestCentroid(metric={metric!r})")
    uniform = np.isclose(est.class_prior_, 1 / k).all()
    if metric == "euclidean":
        std = np.asarray(est.within_class_std_dev_, dtype=np.float64)
        scale = np.where(std != 0, std, 1.0)
        scaled = _scale(builder, "nc_scaled", input_name, np.zeros(len(std)), scale)
        weights = np.asarray(est.class_prior_, dtype=np.float64) ** 2
        _gmm_node(builder, scaled, weights / weights.sum(), est.centroids_ / scale,
                  np.full(k, 0.5), None, label_name="nc_discriminant", prob_name="y_prob",
                  label_role=omle.OutputRole.INTERMEDIATE, cov_type=CovarianceType.SPHERICAL)
        if not uniform:
            _core(builder, "ArgMax", "y_pred", ["y_prob"], name="y_pred",
                  dtype=omle.DataType.INT64, role=omle.OutputRole.PREDICTION)
            return
    elif not uniform:
        # predict's discriminant (_decision_function), for any metric:
        # -d^2 + 2 log prior, d the distance in the within-class standard
        # deviation's units; its argmax.
        std = np.asarray(est.within_class_std_dev_, dtype=np.float64)
        scale = np.where(std != 0, std, 1.0)
        scaled = _scale(builder, "nc_scaled", input_name, np.zeros(len(std)), scale)
        _prototype(builder, scaled, est.centroids_ / scale, name="nc_nearest", measure=measure,
                   scores="nc_distances", role=omle.OutputRole.INTERMEDIATE)
        dists = _columns(builder, "nc_distances", k, "nc_d")
        scores = [_derive(builder, f"nc_score{c}", _fn("add", _fn("neg", _fn(
            "mul", _ref(d), _ref(d))), _num(2.0 * float(np.log(est.class_prior_[c])))), [d])
            for c, d in enumerate(dists)]
        _class_outputs(builder, scores, prob=False)
        return
    _prototype(builder, input_name, est.centroids_, name="y_pred", measure=measure,
               role=omle.OutputRole.PREDICTION)


# ── Kernel sums: KernelRidge, a GP's mean, label propagation ────────────────

_KERNELS = {"linear": SVMKernelType.LINEAR, "rbf": SVMKernelType.RBF,
            "poly": SVMKernelType.POLY, "polynomial": SVMKernelType.POLY,
            "sigmoid": SVMKernelType.SIGMOID}


def _kernel_sum(builder, base, input_name, points, coef, kernel, gamma, degree=3.0, coef0=1.0,
                *, name: str = "", role=None, intercept=None) -> str:
    """sum_i coef[j, i] K(x, points[i]) for each row j of coef: an SVM node
    (regression body) with the points as its support vectors."""
    coef = np.atleast_2d(np.asarray(coef, dtype=np.float64))
    k = coef.shape[0]
    out = name or builder.unique_name(base)
    builder.add_node(omle.Node(
        name=builder.unique_name(f"{base}_svm"), domain="omle.ml", op="SVM",
        inputs=_node_inputs(input_name),
        outputs=[omle.NodeOutput(name=out, role=role or omle.OutputRole.INTERMEDIATE,
                                 type=omle.TensorType(dtype=_F64,
                                                      shape=[-1] if k == 1 else [-1, k]))],
        svm=SVM(task_type=TaskType.REGRESSION, kernel=KernelSVM(
            kernel_type=_KERNELS[kernel],
            support_vectors=builder.body_tensor_value(f"{base}_points",
                                                      np.asarray(points, dtype=np.float64)),
            dual_coefficients=builder.body_tensor_value(f"{base}_coef", coef),
            intercept=builder.body_tensor_value(
                f"{base}_intercept", np.zeros(k) if intercept is None
                else np.atleast_1d(np.asarray(intercept, dtype=np.float64))),
            gamma=Scalar(double_value=float(gamma)), degree=int(degree),
            coef0=Scalar(double_value=float(coef0))))))
    return out


def _kernel_params(kernel, params: dict, n_features: int):
    if callable(kernel) or kernel not in _KERNELS:
        raise NotImplementedError(f"kernel={kernel!r}: the SVM operator computes "
                                  f"{', '.join(sorted(_KERNELS))}")
    gamma = params.get("gamma")
    return (gamma if gamma is not None else 1.0 / n_features,
            params.get("degree", 3) if params.get("degree") is not None else 3,
            params.get("coef0", 1) if params.get("coef0") is not None else 1)


# Kernels the SVM node does not compute, built from per-feature differences.
_PAIRWISE_KERNELS = ("laplacian", "chi2", "additive_chi2", "cosine")


def _pairwise_kernel(builder, base, input_name, x_fit, kernel, gamma) -> str:
    """K(x, X_fit) [N, n] for scikit-learn's laplacian (exp(-gamma |x - y|_1)),
    chi2 (exp(-gamma sum (x - y)^2 / (x + y))), additive_chi2 (-sum ...) and
    cosine (x.y / |x||y|) kernels. A chi2 term with x + y = 0 adds nothing, as
    scikit-learn skips it."""
    x_fit = np.asarray(x_fit, dtype=np.float64)
    n, d = x_fit.shape
    if kernel == "cosine":
        normed = builder.unique_name(f"{base}_normed")
        builder.add_node(omle.Node(
            name=normed, domain="omle.feature", op="Normalizer", inputs=_node_inputs(input_name),
            outputs=[omle.NodeOutput(name=normed, type=out_type(d))],
            attributes=[omle.Attribute(name="norm", s="l2"),
                        omle.Attribute(name="zero_threshold", f64=float(10 * np.finfo(float).eps))]))
        norms = np.linalg.norm(x_fit, axis=1, keepdims=True)
        fit_n = x_fit / np.where(norms < 10 * np.finfo(float).eps, 1.0, norms)
        return _linear(builder, f"{base}_cosine", normed, fit_n)
    cols = _columns(builder, input_name, d, f"{base}_x") if d > 1 else [input_name]
    terms = []
    for f in range(d):
        coef = np.zeros((n, d))
        coef[:, f] = 1.0
        if kernel == "laplacian":
            diff = _linear(builder, f"{base}_diff{f}", input_name, coef, -x_fit[:, f])
            terms.append(_derive(builder, f"{base}_abs{f}", _fn("abs", _ref(diff)), [diff],
                                 shape=(-1, n)))
        else:
            # x_f + y_f as a matrix; x_f - y_f = 2 x_f - (x_f + y_f).
            tot = _linear(builder, f"{base}_sum{f}", input_name, coef, x_fit[:, f])
            dif = _fn("sub", _fn("mul", _num(2), _ref(cols[f])), _ref(tot))
            terms.append(_derive(builder, f"{base}_chi{f}", _fn(
                "if", _fn("equal", _ref(tot), _num(0)), _num(0),
                _fn("div", _fn("mul", dif, dif), _ref(tot))), [tot, cols[f]], shape=(-1, n)))
    total = terms[0] if d == 1 else _core(builder, "Sum", f"{base}_total", terms, shape=(-1, n))
    expr = _fn("neg", _ref(total)) if kernel == "additive_chi2" else \
        _fn("exp", _fn("mul", _num(-gamma), _ref(total)))
    return _derive(builder, f"{base}_kernel", expr, [total], shape=(-1, n))


def _kernel_ridge(est, input_name, task, n_classes, builder) -> None:
    if est.kernel in _PAIRWISE_KERNELS:
        params = {"gamma": est.gamma, **(est.kernel_params or {})}
        gamma = params.get("gamma")
        if gamma is None:      # scikit-learn's defaults: 1 / n_features, chi2 1.0
            gamma = 1.0 if est.kernel == "chi2" else 1.0 / est.X_fit_.shape[1]
        kmat = _pairwise_kernel(builder, "kernel_ridge", input_name, est.X_fit_, est.kernel,
                                float(gamma))
        coef = np.asarray(est.dual_coef_, dtype=np.float64)
        t = coef.shape[1] if coef.ndim == 2 else 1
        out = omle.NodeOutput(name="y_pred", role=omle.OutputRole.PREDICTION,
                              type=omle.TensorType(dtype=_F64, shape=[-1] if t == 1 else [-1, t]))
        _linear(builder, "kernel_ridge", kmat, coef.T if t > 1 else np.ravel(coef),
                task=TaskType.REGRESSION, outputs=[out])
        return
    gamma, degree, coef0 = _kernel_params(
        est.kernel, {"gamma": est.gamma, "degree": est.degree, "coef0": est.coef0,
                     **(est.kernel_params or {})}, est.X_fit_.shape[1])
    coef = np.asarray(est.dual_coef_, dtype=np.float64)
    coef = coef.T if coef.ndim == 2 else coef[np.newaxis]
    _kernel_sum(builder, "kernel_ridge", input_name, est.X_fit_, coef, est.kernel, gamma,
                degree, coef0, name="y_pred", role=omle.OutputRole.PREDICTION)


class _GPKernel:
    """A GP kernel compiled for new rows: cross, k(x, X_train) as a [N, n]
    tensor name, a number (a constant kernel) or None (white noise, zero off
    the training points); diag, k(x, x) = c + a |x|^2 as (c, a); signed when
    the kernel can be negative (a DotProduct)."""

    def __init__(self, cross, diag, signed=False):
        self.cross, self.diag, self.signed = cross, diag, signed


def _single_rbf(kernel):
    """(constant, length_scale) when the kernel is RBF, times a constant,
    plus white noise: the SVM node's RBF computes its kernel sum directly."""
    from sklearn.gaussian_process import kernels as K
    if isinstance(kernel, K.Sum):
        for k1, k2 in ((kernel.k1, kernel.k2), (kernel.k2, kernel.k1)):
            if isinstance(k2, K.WhiteKernel):
                return _single_rbf(k1)
        return None
    if isinstance(kernel, K.Product):
        for c, r in ((kernel.k1, kernel.k2), (kernel.k2, kernel.k1)):
            if isinstance(c, K.ConstantKernel) and type(r) is K.RBF:
                return float(c.constant_value), np.atleast_1d(r.length_scale)
        return None
    if type(kernel) is K.RBF:                    # not Matern, which subclasses it
        return 1.0, np.atleast_1d(kernel.length_scale)
    return None


def _gp_compile(builder, base, input_name, x_train, kernel) -> _GPKernel:
    """Compile a fitted GP kernel: RBF, Matern (nu 0.5, 1.5, 2.5, inf),
    RationalQuadratic, ExpSineSquared, DotProduct, ConstantKernel and
    WhiteKernel, combined by sums, products and powers. Squared distances are
    summed a feature at a time from exact differences, as scikit-learn's
    cdist. The Derive operator cannot multiply two matrices, so a product of
    kernel matrices is exp(log k1 + log k2) (a WeightedSum of their logs):
    a DotProduct, which can be negative, is refused there."""
    from sklearn.gaussian_process import kernels as K
    n, d = x_train.shape
    sq_cache: dict = {}

    def sq_dists(length) -> str:
        length = np.broadcast_to(np.atleast_1d(np.asarray(length, dtype=np.float64)), (d,))
        key = tuple(length)
        if key not in sq_cache:
            b = builder.unique_name(f"{base}_sq")
            squares = []
            for f in range(d):
                coef = np.zeros((n, d))
                coef[:, f] = 1.0 / length[f]
                diff = _linear(builder, f"{b}_diff{f}", input_name, coef, -x_train[:, f] / length[f])
                squares.append(_derive(builder, f"{b}_sq{f}", _fn("mul", _ref(diff), _ref(diff)),
                                       [diff], shape=(-1, n)))
            sq_cache[key] = squares[0] if d == 1 else _core(builder, "Sum", b, squares,
                                                            shape=(-1, n))
        return sq_cache[key]

    def matrix(expr, src) -> str:
        return _derive(builder, f"{base}_k", expr, [src], shape=(-1, n))

    def stationary(kern) -> str:
        if isinstance(kern, K.ExpSineSquared):
            # exp(-2 sin(pi d / periodicity)^2 / length_scale^2), d unscaled
            part = sq_dists(1.0)
            s_ = _fn("sin", _fn("mul", _num(np.pi / kern.periodicity), _fn("sqrt", _ref(part))))
            return matrix(_fn("exp", _fn("mul", _num(-2.0 / kern.length_scale ** 2),
                                         _fn("mul", s_, s_))), part)
        part = sq_dists(kern.length_scale)
        sq = _ref(part)
        if isinstance(kern, K.RationalQuadratic):
            a = float(kern.alpha)
            return matrix(_fn("pow", _fn("add", _num(1), _fn("div", sq, _num(2 * a))), _num(-a)),
                          part)
        nu = getattr(kern, "nu", np.inf)              # RBF, Matern
        if nu == np.inf:
            return matrix(_fn("exp", _fn("mul", _num(-0.5), sq)), part)
        r = _fn("sqrt", sq)
        if nu == 0.5:
            return matrix(_fn("exp", _fn("neg", r)), part)
        t = _fn("mul", _num(np.sqrt(3 if nu == 1.5 else 5)), r)
        poly = _fn("add", _num(1), t) if nu == 1.5 else \
            _fn("add", _fn("add", _num(1), t), _fn("div", _fn("mul", t, t), _num(3)))
        return matrix(_fn("mul", poly, _fn("exp", _fn("neg", t))), part)

    def scaled(cross, c: float):
        if cross is None or c == 1.0:
            return cross
        if isinstance(cross, float):
            return cross * c
        return matrix(_fn("mul", _num(c), _ref(cross)), cross)

    def compile_(kern) -> _GPKernel:
        if isinstance(kern, K.Sum):
            k1, k2 = compile_(kern.k1), compile_(kern.k2)
            diag = (k1.diag[0] + k2.diag[0], k1.diag[1] + k2.diag[1])
            c1, c2 = k1.cross, k2.cross
            if c1 is None or c2 is None:
                cross = c2 if c1 is None else c1
            elif isinstance(c1, float) and isinstance(c2, float):
                cross = c1 + c2
            elif isinstance(c1, float) or isinstance(c2, float):
                num, mat = (c1, c2) if isinstance(c1, float) else (c2, c1)
                cross = matrix(_fn("add", _ref(mat), _num(num)), mat)
            else:
                cross = _core(builder, "Sum", f"{base}_sum", [c1, c2], shape=(-1, n))
            return _GPKernel(cross, diag, k1.signed or k2.signed)
        if isinstance(kern, K.Product):
            k1, k2 = compile_(kern.k1), compile_(kern.k2)
            if k1.diag[1] and k2.diag[1]:
                raise NotImplementedError(f"Gaussian process kernel {kern}: a product of two "
                                          "DotProduct kernels")
            diag = (k1.diag[0] * k2.diag[0], k1.diag[0] * k2.diag[1] + k2.diag[0] * k1.diag[1])
            c1, c2 = k1.cross, k2.cross
            if c1 is None or c2 is None:
                # White noise is 0 between a new row and the training rows
                # (WhiteKernel(X, Y) with Y given), and so is its product.
                return _GPKernel(0.0, diag)
            if isinstance(c1, float) or isinstance(c2, float):
                num, mat = (c1, c2) if isinstance(c1, float) else (c2, c1)
                other = k2 if isinstance(c1, float) else k1
                return _GPKernel(scaled(mat, num), diag, other.signed)
            if k1.signed or k2.signed:
                raise NotImplementedError(f"Gaussian process kernel {kern}: a product with a "
                                          "DotProduct, which can be negative")
            logs = [matrix(_fn("log", _ref(c)), c) for c in (c1, c2)]
            total = _core(builder, "WeightedSum", f"{base}_logsum", logs,
                          [omle.Attribute(name="weights", float64s=[1.0, 1.0])], shape=(-1, n))
            return _GPKernel(matrix(_fn("exp", _ref(total)), total), diag)
        if isinstance(kern, K.Exponentiation):
            k1 = compile_(kern.kernel)
            e = float(kern.exponent)
            if k1.cross is None:                  # white noise: 0 off the training rows
                return _GPKernel(0.0 if e > 0 else 1.0, (k1.diag[0] ** e, 0.0))
            if k1.diag[1]:
                raise NotImplementedError(f"Gaussian process kernel {kern}: a power of a "
                                          "DotProduct")
            cross = k1.cross ** e if isinstance(k1.cross, float) else \
                matrix(_fn("pow", _ref(k1.cross), _num(e)), k1.cross)
            return _GPKernel(cross, (k1.diag[0] ** e, 0.0), k1.signed)
        if isinstance(kern, K.ConstantKernel):
            c = float(kern.constant_value)
            return _GPKernel(c, (c, 0.0))
        if isinstance(kern, K.WhiteKernel):
            return _GPKernel(None, (float(kern.noise_level), 0.0))
        if isinstance(kern, K.DotProduct):
            s0 = float(kern.sigma_0) ** 2
            return _GPKernel(_linear(builder, f"{base}_dot", input_name, x_train, np.full(n, s0)),
                             (s0, 1.0), signed=True)
        if isinstance(kern, K.Matern) and kern.nu not in (0.5, 1.5, 2.5, np.inf):
            raise NotImplementedError(f"Gaussian process kernel {kern}: Matern converts for "
                                      "nu 0.5, 1.5, 2.5 and inf (the others need a Bessel "
                                      "function)")
        if isinstance(kern, (K.RBF, K.RationalQuadratic, K.ExpSineSquared)):
            return _GPKernel(stationary(kern), (1.0, 0.0))
        raise NotImplementedError(f"Gaussian process kernel {kern}: RBF, Matern, "
                                  "RationalQuadratic, ExpSineSquared, DotProduct, constant and "
                                  "white-noise kernels, in sums, products and powers, convert")

    out = compile_(kernel)
    if not isinstance(out.cross, str):
        raise NotImplementedError("Gaussian process kernel with no term varying with x")
    return out


def _gp_compile_diag(kernel):
    """k(x, x) = c + a |x|^2 of a kernel as (c, a), without building nodes."""
    from sklearn.gaussian_process import kernels as K
    if isinstance(kernel, K.Sum):
        a, b = _gp_compile_diag(kernel.k1), _gp_compile_diag(kernel.k2)
        return (a[0] + b[0], a[1] + b[1])
    if isinstance(kernel, K.Product):
        a, b = _gp_compile_diag(kernel.k1), _gp_compile_diag(kernel.k2)
        return (a[0] * b[0], a[0] * b[1] + b[0] * a[1])
    if isinstance(kernel, K.Exponentiation):
        a = _gp_compile_diag(kernel.kernel)
        return (a[0] ** kernel.exponent, 0.0)
    if isinstance(kernel, K.ConstantKernel):
        return (float(kernel.constant_value), 0.0)
    if isinstance(kernel, K.WhiteKernel):
        return (float(kernel.noise_level), 0.0)
    if isinstance(kernel, K.DotProduct):
        return (float(kernel.sigma_0) ** 2, 1.0)
    return (1.0, 0.0)


def _gp_prior_variance(builder, base, input_name, diag, d: int):
    """k(x, x) = c + a |x|^2: a number, or a tensor when a DotProduct term
    makes it depend on x."""
    c, a = diag
    if not a:
        return c
    return _linear(builder, f"{base}_xx", _derive(
        builder, f"{base}_x2", _fn("mul", _ref(input_name), _ref(input_name)), [input_name],
        shape=(-1, d)), np.full(d, float(a)), [c])


def _gaussian_process(est, input_name, task, n_classes, builder) -> None:
    """The predictive mean: K(x, X_train) @ alpha, de-normalised. A single
    RBF of length scales l is exp(-|x/l - y/l|^2 / 2): the inputs are divided
    by l and the SVM node's gamma is 1/2. Other kernels: _gp_compile."""
    x_train = np.asarray(est.X_train_, dtype=np.float64)
    d = x_train.shape[1]
    alpha = np.asarray(est.alpha_, dtype=np.float64)
    coef = alpha.T if alpha.ndim == 2 else alpha[np.newaxis]
    std = np.atleast_1d(getattr(est, "_y_train_std", 1.0))
    mean = np.atleast_1d(getattr(est, "_y_train_mean", 0.0))
    t = coef.shape[0]
    rbf = _single_rbf(est.kernel_)
    if rbf is not None:
        constant, length = rbf
        length = np.broadcast_to(length, (d,)).astype(np.float64)
        scaled = _scale(builder, "gp_scaled", input_name, np.zeros(d), length)
        k = _kernel_sum(builder, "gp_mean", scaled, x_train / length, constant * coef, "rbf", 0.5)
    else:
        kmat = _gp_compile(builder, "gp", input_name, x_train, est.kernel_).cross
        k = _linear(builder, "gp_mean", kmat, coef if t > 1 else coef[0])
    if t == 1:
        _derive(builder, "gp_denormalised", _fn("add", _fn("mul", _num(std[0]), _ref(k)),
                                                _num(mean[0])),
                [k], name="y_pred", role=omle.OutputRole.PREDICTION)
        return
    # Several targets, each de-normalised by its own mean and std: a diagonal
    # Linear node, k_t * std_t + mean_t exactly.
    std = np.broadcast_to(std, (t,)).astype(np.float64)
    mean = np.broadcast_to(mean, (t,)).astype(np.float64)
    out = omle.NodeOutput(name="y_pred", role=omle.OutputRole.PREDICTION,
                          type=omle.TensorType(dtype=_F64, shape=[-1, t]))
    _linear(builder, "gp_denormalised", k, np.diag(std), mean, task=TaskType.REGRESSION,
            outputs=[out])


def _binary_gpc(est, input_name, task, n_classes, builder) -> None:
    """A binary Laplace GP classifier (_BinaryGaussianProcessClassifierLaplace): the latent mean
    f = K* (y - pi), the variance k(x, x) - |v|^2 with v = L^-1 (W_sr K*),
    and scikit-learn's approximation of the sigmoid's expectation under
    N(f, var) as five erf terms. predict is f > 0."""
    from sklearn.gaussian_process._gpc import COEFS, LAMBDAS
    x_train = np.asarray(est.X_train_, dtype=np.float64)
    n, d = x_train.shape
    l_inv = np.linalg.solve(est.L_, np.eye(n))
    resid = (est.y_train_ - est.pi_)[np.newaxis]
    v_coef = l_inv * est.W_sr_[np.newaxis]
    rbf = _single_rbf(est.kernel_)
    if rbf is not None:
        constant, length = rbf
        length = np.broadcast_to(length, (d,)).astype(np.float64)
        scaled = _scale(builder, "gpc_scaled", input_name, np.zeros(d), length)
        points = x_train / length
        mean = _kernel_sum(builder, "gpc_mean", scaled, points, constant * resid, "rbf", 0.5)
        v = _kernel_sum(builder, "gpc_v", scaled, points, constant * v_coef, "rbf", 0.5)
    else:
        kmat = _gp_compile(builder, "gpc", input_name, x_train, est.kernel_).cross
        mean = _linear(builder, "gpc_mean", kmat, resid[0])
        v = _linear(builder, "gpc_v", kmat, v_coef)
    v2 = _derive(builder, "gpc_v2", _fn("mul", _ref(v), _ref(v)), [v], shape=(-1, n))
    vv = _linear(builder, "gpc_vv", v2, np.ones(n))
    prior = _gp_prior_variance(builder, "gpc_prior", input_name,
                               _gp_compile_diag(est.kernel_), d)
    if isinstance(prior, str):
        var = _derive(builder, "gpc_var", _fn("sub", _ref(prior), _ref(vv)), [prior, vv])
    else:
        var = _derive(builder, "gpc_var", _fn("sub", _num(prior), _ref(vv)), [vv])
    f, va = _ref(mean), _ref(var)
    alpha = _fn("div", _num(1), _fn("mul", _num(2), va))
    terms_ = []
    for lam, coef in zip(np.ravel(LAMBDAS), np.ravel(COEFS), strict=True):
        integral = _fn("div", _fn("mul", _fn("sqrt", _fn("div", _num(np.pi), alpha)), _fn(
            "erf", _fn("mul", _fn("mul", _num(lam), f), _fn(
                "sqrt", _fn("div", alpha, _fn("add", alpha, _num(lam ** 2))))))),
            _fn("mul", _num(2), _fn("sqrt", _fn("mul", va, _num(2 * np.pi)))))
        terms_.append(_fn("mul", _num(coef), integral))
    total = terms_[0]
    for t_ in terms_[1:]:
        total = _fn("add", total, t_)
    p1 = _derive(builder, "gpc_p1", _fn("add", total, _num(0.5 * np.sum(COEFS))), [mean, var])
    p0 = _derive(builder, "gpc_p0", _fn("sub", _num(1), _ref(p1)), [p1])
    _core(builder, "Concat", "y_prob", [p0, p1], name="y_prob", shape=(-1, 2),
          role=omle.OutputRole.PROBABILITY)
    _derive(builder, "gpc_label", _fn("if", _fn("greater_than", f, _num(0)), _num(1), _num(0)),
            [mean], name="y_pred", role=omle.OutputRole.PREDICTION)


def _gp_classifier(est, input_name, task, n_classes, builder) -> None:
    """GaussianProcessClassifier: its binary GP, or the one-vs-rest or
    one-vs-one wrapper of them it fitted (base_estimator_)."""
    _convert(est.base_estimator_, input_name, task, n_classes, builder, "")


def _label_propagation(est, input_name, task, n_classes, builder) -> None:
    """LabelPropagation / LabelSpreading: the kernel-weighted label
    distributions of the training points (rbf), or the sum of the
    n_neighbors nearest points' distributions (knn: their KNN mean, the same
    after normalising), each row normalised."""
    dist = np.asarray(est.label_distributions_, dtype=np.float64)
    k = dist.shape[1]
    if est.kernel == "knn":
        import scipy.sparse as sp

        from ._neighbor_graphs import _knn_mean
        fit_x = est.X_.toarray() if sp.issparse(est.X_) else np.asarray(est.X_, dtype=np.float64)
        raw = _knn_mean(builder, "lp_knn", input_name, fit_x, dist, int(est.n_neighbors),
                        "euclidean", 2.0)
    elif est.kernel == "rbf":
        raw = _kernel_sum(builder, "lp_weighted", input_name, est.X_, dist.T, "rbf", est.gamma)
    else:
        raise NotImplementedError(f"{type(est).__name__} with a callable kernel")
    cols = _columns(builder, raw, k, "lp_w")
    total = _ref(cols[0])
    for c in cols[1:]:
        total = _fn("add", total, _ref(c))
    probs = [_derive(builder, f"lp_p{j}", _fn("div", _ref(c), total), cols)
             for j, c in enumerate(cols)]
    _class_outputs(builder, probs)


# ── Binary scores, for calibration and the code-based multiclass wrappers ───


def _binary_scores(est, input_name, builder, prefix) -> list:
    """est's scores as scikit-learn's _get_response_values takes them
    (decision_function first, then predict_proba), one [N] tensor per
    column; a binary estimator has one."""
    name = type(est).__name__
    coef, intercept = getattr(est, "coef_", None), getattr(est, "intercept_", None)
    has_decision = hasattr(est, "decision_function")
    if has_decision and coef is not None and intercept is not None and \
            name not in ("SVC", "NuSVC"):
        coef = np.atleast_2d(np.asarray(coef, dtype=np.float64))
        lin = _linear(builder, f"{prefix}decision", input_name, coef, np.ravel(intercept))
        return [lin] if coef.shape[0] == 1 else _columns(builder, lin, coef.shape[0], f"{prefix}d")
    if name in ("SVC", "NuSVC") and len(est.classes_) == 2:
        # The binary decision function is a kernel sum with scikit-learn's
        # (sign-flipped) dual coefficients and intercept.
        kernel = est.kernel
        if kernel not in _KERNELS:
            raise NotImplementedError(f"{name}(kernel={kernel!r})")
        return [_kernel_sum(builder, f"{prefix}decision", input_name, est.support_vectors_,
                            np.asarray(est.dual_coef_), kernel, float(est._gamma), est.degree,
                            est.coef0, intercept=est.intercept_)]
    if has_decision and name in ("GradientBoostingClassifier", "HistGradientBoostingClassifier"):
        from ._ensemble import boosting_raw_scores
        return boosting_raw_scores(est, input_name, len(est.classes_), builder, prefix)
    task = TaskType.BINARY if len(est.classes_) == 2 else TaskType.MULTICLASS
    outs = _convert(est, input_name, task, len(est.classes_), builder, prefix)
    if has_decision and name in ("SVC", "NuSVC"):
        if len(getattr(est, "probA_", [])):
            raise NotImplementedError(f"{name}(probability=True) inside a calibration or "
                                      "code-based wrapper")
        # Without Platt parameters the converted SVM's second output is the
        # decision function (one-vs-rest for several classes).
        return [outs[1]] if len(est.classes_) == 2 else _columns(
            builder, outs[1], len(est.classes_), f"{prefix}d")
    if has_decision:
        raise NotImplementedError(f"{name}: its decision_function does not convert")
    if not hasattr(est, "predict_proba"):
        raise NotImplementedError(f"{name} has neither decision_function nor predict_proba")
    return _proba_scores(est, outs, builder, prefix)


def _proba_scores(est, outs, builder, prefix) -> list:
    """est's predict_proba from its converted outputs, one [N] tensor per
    class; a binary estimator's is its positive class alone."""
    k = len(est.classes_)
    cols = _columns(builder, outs[1], k, f"{prefix}p")
    return [cols[1]] if k == 2 else cols


def _calibration_scores(cc, method, input_name, builder, prefix) -> list:
    """What a fold's calibrators read. Before scikit-learn 1.10, the
    estimator's _binary_scores (decision_function first). From 1.10,
    predict_proba first: isotonic reads the probabilities, sigmoid their
    logits, logit(clip(p, eps, 1 - eps)) per class."""
    est = cc.estimator
    if not (sklearn_at_least(1, 10) and hasattr(est, "predict_proba")):
        return _binary_scores(est, input_name, builder, prefix)
    k = len(est.classes_)
    task = TaskType.BINARY if k == 2 else TaskType.MULTICLASS
    outs = _convert(est, input_name, task, k, builder, prefix)
    probs = _proba_scores(est, outs, builder, prefix)
    if method == "isotonic":
        return probs
    eps = float(np.finfo(np.float64).eps)
    logits = []
    for c, p in enumerate(probs):
        q = _fn("clip", _ref(p), _num(eps), _num(1 - eps))
        logits.append(_derive(builder, f"{prefix}logit{c}", _fn(
            "log", _fn("div", q, _fn("sub", _num(1), q))), [p]))
    return logits


def _isotonic(builder, base, x, iso) -> str:
    """An IsotonicRegression calibrator: interpolation, clipped at the ends."""
    from ._estimators import _convert_isotonic_regression
    n0 = len(builder.nodes)
    _convert_isotonic_regression(iso, x, builder)
    node = builder.nodes[n0]
    out = builder.unique_name(base)
    node.name = out
    node.outputs = [omle.NodeOutput(name=out, type=omle.TensorType(dtype=_F64, shape=[-1]))]
    return out


def _calibrated(est, input_name, task, n_classes, builder) -> None:
    """CalibratedClassifierCV: each fold's calibrated probabilities (a
    sigmoid or isotonic map of the estimator's scores per class, normalised,
    binary as [1 - p, p]), averaged over the folds; predict their argmax."""
    k = len(est.classes_)
    fold_cols = []
    if est.method not in ("sigmoid", "isotonic", "temperature"):
        raise NotImplementedError(f"CalibratedClassifierCV(method={est.method!r})")
    for f, cc in enumerate(est.calibrated_classifiers_):
        if est.method == "temperature":
            fold_cols.append(_temperature_fold(cc, input_name, builder, f"cal{f}_"))
            continue
        scores = _calibration_scores(cc, est.method, input_name, builder, f"cal{f}_")
        pos = np.searchsorted(cc.classes, cc.estimator.classes_)
        cols: list = [None] * k
        for c, (score, cal) in enumerate(zip(scores, cc.calibrators, strict=True)):
            idx = pos[c] + (1 if k == 2 else 0)
            if type(cal).__name__ == "_SigmoidCalibration":
                cols[idx] = _derive(builder, f"cal{f}_p{idx}", _fn("div", _num(1), _fn(
                    "add", _num(1), _fn("exp", _fn("add", _fn("mul", _num(cal.a_), _ref(score)),
                                                     _num(cal.b_))))), [score])
            else:
                cols[idx] = _isotonic(builder, f"cal{f}_p{idx}", score, cal)
        if k == 2:
            cols[0] = _derive(builder, f"cal{f}_p0", _fn("sub", _num(1), _ref(cols[1])), [cols[1]])
        else:
            total = _ref(cols[0])
            for c in cols[1:]:
                total = _fn("add", total, _ref(c))
            cols = [_derive(builder, f"cal{f}_n{j}", _fn(
                "if", _fn("not_equal", total, _num(0)), _fn("div", _ref(c), total), _num(1 / k)),
                cols) for j, c in enumerate(cols)]
        # proba[(1 < p) & (p <= 1 + 1e-5)] = 1
        fold_cols.append([_derive(builder, f"cal{f}_c{j}", _fn(
            "if", _fn("and", _fn("greater_than", _ref(c), _num(1)),
                      _fn("less_or_equal", _ref(c), _num(1 + 1e-5))), _num(1), _ref(c)), [c])
            for j, c in enumerate(cols)])
    probs = []
    for j in range(k):
        total = _ref(fold_cols[0][j])
        for fc in fold_cols[1:]:
            total = _fn("add", total, _ref(fc[j]))
        probs.append(_derive(builder, f"cal_mean{j}", _fn("div", total, _num(len(fold_cols))),
                             [fc[j] for fc in fold_cols]))
    _class_outputs(builder, probs)


def _temperature_fold(cc, input_name, builder, prefix) -> list:
    """One fold of temperature scaling: softmax(beta * logits), the logits the
    estimator's scores as scikit-learn takes them. From 1.10 its probabilities
    first, log(clip(p, eps, 1 - eps)) (the multinomial logit's mean, the same
    for every class, leaves the softmax unchanged); before, decision_function
    first, else log(p + 1e-12). A binary decision value d is (-d, d). The
    softmax subtracts the row's maximum, as scipy's does."""
    est = cc.estimator
    beta = float(cc.calibrators[0].beta_)
    k = len(est.classes_)
    by_proba = hasattr(est, "predict_proba") and (
        sklearn_at_least(1, 10) or not hasattr(est, "decision_function"))
    if by_proba:
        task = TaskType.BINARY if k == 2 else TaskType.MULTICLASS
        outs = _convert(est, input_name, task, k, builder, prefix)
        probs = _columns(builder, outs[1], k, f"{prefix}p")
        if sklearn_at_least(1, 10):
            eps = float(np.finfo(np.float64).eps)
            logit = lambda p: _fn("log", _fn("clip", _ref(p), _num(eps), _num(1 - eps)))  # noqa: E731
        else:
            logit = lambda p: _fn("log", _fn("add", _ref(p), _num(1e-12)))  # noqa: E731
        logits = [_derive(builder, f"{prefix}logit{c}", logit(p), [p]) for c, p in enumerate(probs)]
    else:
        scores = _binary_scores(est, input_name, builder, prefix)
        if len(scores) == 1:
            neg = _derive(builder, f"{prefix}neg_score", _fn("neg", _ref(scores[0])), scores)
            logits = [neg, scores[0]]
        else:
            logits = scores
    peak = _ref(logits[0])
    for z in logits[1:]:
        peak = _fn("max", peak, _ref(z))
    exps = [_derive(builder, f"{prefix}t_exp{c}", _fn("exp", _fn(
        "mul", _num(beta), _fn("sub", _ref(z), peak))), logits) for c, z in enumerate(logits)]
    total = _ref(exps[0])
    for e in exps[1:]:
        total = _fn("add", total, _ref(e))
    cols = [_derive(builder, f"{prefix}t_p{c}", _fn("div", _ref(e), total), exps)
            for c, e in enumerate(exps)]
    # proba[(1 < p) & (p <= 1 + 1e-5)] = 1
    return [_derive(builder, f"{prefix}c{j}", _fn(
        "if", _fn("and", _fn("greater_than", _ref(c), _num(1)),
                  _fn("less_or_equal", _ref(c), _num(1 + 1e-5))), _num(1), _ref(c)), [c])
        for j, c in enumerate(cols)]


def _one_vs_one(est, input_name, task, n_classes, builder) -> None:
    """OneVsOneClassifier: the votes of the pairwise classifiers plus their
    summed confidences s / (3 (|s| + 1)), as _ovr_decision_function; predict
    its argmax."""
    k = len(est.classes_)
    votes = [_num(0)] * k
    conf = [_num(0)] * k
    inputs = []
    p = 0
    for i in range(k):
        for j in range(i + 1, k):
            e = est.estimators_[p]
            score = _binary_scores(e, input_name, builder, f"ovo{p}_")[0]
            label = _convert(e, input_name, TaskType.BINARY, 2, builder, f"ovo{p}l_")[0]
            inputs += [score, label]
            conf[i] = _fn("sub", conf[i], _ref(score))
            conf[j] = _fn("add", conf[j], _ref(score))
            votes[i] = _fn("add", votes[i], _fn("if", _fn("equal", _ref(label), _num(0)),
                                                _num(1), _num(0)))
            votes[j] = _fn("add", votes[j], _fn("if", _fn("equal", _ref(label), _num(1)),
                                                _num(1), _num(0)))
            p += 1
    cols = [_derive(builder, f"ovo_c{c}", _fn("add", votes[c], _fn(
        "div", conf[c], _fn("mul", _num(3), _fn("add", _fn("abs", conf[c]), _num(1))))), inputs)
        for c in range(k)]
    _class_outputs(builder, cols, prob=False)


def _output_code(est, input_name, task, n_classes, builder) -> None:
    """OutputCodeClassifier: the code word nearest the estimators' scores."""
    scores = []
    for e_i, e in enumerate(est.estimators_):
        if type(e).__name__ == "_ConstantPredictor":
            # A code column one class fills: its score is that label.
            row = _first_column(builder, input_name)
            scores.append(_derive(builder, f"ecoc{e_i}_constant", _num(np.ravel(e.y_)[0]), [row]))
            continue
        scores += _binary_scores(e, input_name, builder, f"ecoc{e_i}_")
    code = _core(builder, "Concat", "ecoc_scores", scores, shape=(-1, len(scores)))
    _prototype(builder, code, est.code_book_, name="y_pred", role=omle.OutputRole.PREDICTION)


# ── Transformers ────────────────────────────────────────────────────────────


def _random_projection(t, input_name, prefix, builder) -> str:
    return _project(builder, f"{prefix}_projection", input_name, t.components_)


def _nca(t, input_name, prefix, builder) -> str:
    """NeighborhoodComponentsAnalysis: X @ components_.T, no centring."""
    return _project(builder, f"{prefix}_embedding", input_name, t.components_)


def _feature_agglomeration(t, input_name, prefix, builder) -> str:
    if t.pooling_func is not np.mean:
        raise NotImplementedError(f"FeatureAgglomeration(pooling_func={t.pooling_func!r})")
    labels = np.asarray(t.labels_)
    k = int(labels.max()) + 1
    pool = np.zeros((k, len(labels)))
    for c in range(k):
        members = labels == c
        pool[c, members] = 1.0 / members.sum()
    return _project(builder, f"{prefix}_pooled", input_name, pool)


def _pls_transform(t, input_name, prefix, builder) -> str:
    """(X - mean) / std @ x_rotations_ (PLSSVD: x_weights_)."""
    scaled = _scale(builder, f"{prefix}_scaled", input_name, t._x_mean, t._x_std)
    rot = getattr(t, "x_rotations_", None)
    rot = t.x_weights_ if rot is None else rot
    return _project(builder, f"{prefix}_scores", scaled, np.asarray(rot).T)


def _lda_transform(t, input_name, prefix, builder) -> str:
    if t.solver == "lsqr":
        raise NotImplementedError("LinearDiscriminantAnalysis(solver='lsqr') has no transform")
    n = t._max_components
    x = _scale(builder, f"{prefix}_centered", input_name, t.xbar_,
               np.ones(len(t.xbar_))) if t.solver == "svd" else input_name
    return _project(builder, f"{prefix}_lda", x, np.asarray(t.scalings_)[:, :n].T)


def _rbf_sampler(t, input_name, prefix, builder) -> str:
    """cos(X @ W + offset) * sqrt(2) / sqrt(n_components)."""
    z = _linear(builder, f"{prefix}_projection", input_name, np.asarray(t.random_weights_).T,
                t.random_offset_)
    n = t.random_weights_.shape[1]
    return _derive(builder, f"{prefix}_rbf_features", _fn("mul", _fn("cos", _ref(z)),
                                                          _num(np.sqrt(2.0) / np.sqrt(n))),
                   [z], shape=(-1, n))


def _skewed_chi2_sampler(t, input_name, prefix, builder) -> str:
    """cos(log(X + c) @ W + offset) * sqrt(2) / sqrt(n_components)."""
    n_in = t.random_weights_.shape[0]
    logged = _derive(builder, f"{prefix}_log", _fn("log", _fn("add", _ref(input_name),
                                                              _num(t.skewedness))),
                     [input_name], shape=(-1, n_in))
    z = _linear(builder, f"{prefix}_projection", logged, np.asarray(t.random_weights_).T,
                t.random_offset_)
    n = t.random_weights_.shape[1]
    return _derive(builder, f"{prefix}_features", _fn("mul", _fn("cos", _ref(z)),
                                                      _num(np.sqrt(2.0) / np.sqrt(n))),
                   [z], shape=(-1, n))


def _additive_chi2_sampler(t, input_name, prefix, builder) -> str:
    """scikit-learn's _transform_dense, block by block: sqrt(x s), then for
    each step j sqrt(2 x s / cosh(pi j s)) times cos and sin of j s log x;
    0 where x is 0."""
    steps = int(t.sample_steps)
    # scikit-learn's default interval for 1, 2 or 3 steps.
    s = float(t.sample_interval if t.sample_interval is not None
              else {1: 0.8, 2: 0.5, 3: 0.4}[steps])
    x = _ref(input_name)
    nonzero = _fn("not_equal", x, _num(0))
    blocks = [_derive(builder, f"{prefix}_step0", _fn("if", nonzero, _fn(
        "sqrt", _fn("mul", x, _num(s))), _num(0)), [input_name], shape=(-1, t.n_features_in_))]
    for j in range(1, steps):
        factor = _fn("sqrt", _fn("div", _fn("mul", _fn("mul", _num(2), x), _num(s)),
                                 _num(np.cosh(np.pi * j * s))))
        angle = _fn("mul", _num(j), _fn("mul", _num(s), _fn("log", x)))
        for trig in ("cos", "sin"):
            blocks.append(_derive(builder, f"{prefix}_{trig}{j}", _fn(
                "if", nonzero, _fn("mul", factor, _fn(trig, angle)), _num(0)),
                [input_name], shape=(-1, t.n_features_in_)))
    return _core(builder, "Concat", f"{prefix}_features", blocks,
                 shape=(-1, len(blocks) * t.n_features_in_))


def _nystroem(t, input_name, prefix, builder) -> str:
    """K(X, components_) @ normalization_.T: a kernel sum per output."""
    params = dict(t.kernel_params or {})
    params.update({k: v for k, v in (("gamma", t.gamma), ("degree", t.degree),
                                     ("coef0", t.coef0)) if v is not None})
    gamma, degree, coef0 = _kernel_params(t.kernel, params, t.components_.shape[1])
    return _kernel_sum(builder, f"{prefix}_nystroem", input_name, t.components_,
                       t.normalization_, t.kernel, gamma, degree, coef0)


def _bernoulli_rbm(t, input_name, prefix, builder) -> str:
    """expit(X @ components_.T + intercept_hidden_)."""
    z = _linear(builder, f"{prefix}_hidden_input", input_name, t.components_,
                t.intercept_hidden_)
    k = t.components_.shape[0]
    return _derive(builder, f"{prefix}_hidden", _fn("div", _num(1), _fn(
        "add", _num(1), _fn("exp", _fn("neg", _ref(z))))), [z], shape=(-1, k))


def _random_trees_embedding(t, input_name, prefix, builder) -> str:
    """Each tree's leaf (its node id, as apply gives it), one-hot encoded
    against the fitted encoder's categories, all trees side by side."""
    from omle.ir.bodies import Tree

    from ._trees import parse_dt_tree
    leaves = []
    for i, e in enumerate(t.estimators_):
        tree: Tree = parse_dt_tree(e.tree_, None, builder, leaf_ids=True)
        tree.task_type = TaskType.REGRESSION
        out = builder.unique_name(f"{prefix}_leaf{i}")
        builder.add_node(omle.Node(
            name=out, domain="omle.ml", op="Tree", inputs=_node_inputs(input_name),
            outputs=[omle.NodeOutput(name=out, role=omle.OutputRole.PREDICTION,
                                     type=omle.TensorType(dtype=_F64, shape=[-1]))],
            tree=tree))
        leaves.append(out)
    cats = [np.asarray(c, dtype=np.float64) for c in t.one_hot_encoder_.categories_]
    offsets = np.cumsum([0] + [len(c) for c in cats])
    out = builder.unique_name(f"{prefix}_embedding")
    builder.add_node(omle.Node(
        name=out, domain="omle.feature", op="OneHotEncoder",
        inputs=[omle.NodeInput(name=n) for n in leaves],
        outputs=[omle.NodeOutput(name=out, type=out_type(int(offsets[-1])))],
        attributes=[builder.tensor_attr("categories", f"{prefix}_leaf_ids", np.concatenate(cats)),
                    builder.int_tensor_attr("category_offsets", f"{prefix}_leaf_offsets",
                                            offsets.astype(np.int64)),
                    omle.Attribute(name="output_dtype", s="FLOAT64")]))
    return out


def _polynomial_count_sketch(t, input_name, prefix, builder) -> str:
    """The sketch is a fixed homogeneous polynomial of degree `degree` in
    [sqrt(gamma) x, sqrt(coef0)]: the circular convolution of the degree
    count sketches, which scikit-learn takes by FFT, is a sum over feature
    tuples (j_1 .. j_d) of prod bitHash[i, j_i] x_j_i into output
    sum indexHash[i, j_i] mod n_components. Its coefficients on each
    monomial of x (PolynomialFeatures up to `degree`) are summed here, and
    the transform is that Linear map."""
    import itertools

    from sklearn.preprocessing import PolynomialFeatures

    from ._preprocessing import _polynomial_features
    deg, n_out = int(t.degree), int(t.n_components)
    index, bits = np.asarray(t.indexHash_), np.asarray(t.bitHash_, dtype=np.float64)
    n_in = t.n_features_in_
    width = index.shape[1]                       # n_in, plus the constant when coef0 != 0
    if width ** deg > 4_000_000:
        raise NotImplementedError(f"PolynomialCountSketch: {width}^{deg} feature tuples")
    poly = PolynomialFeatures(degree=deg, include_bias=True).fit(np.zeros((1, n_in)))
    column = {tuple(r): i for i, r in enumerate(poly.powers_)}
    scale = np.full(width, np.sqrt(t.gamma))
    if width > n_in:
        scale[n_in:] = np.sqrt(t.coef0)
    coef = np.zeros((n_out, len(column)))
    for tup in itertools.product(range(width), repeat=deg):
        out = int(sum(index[i, j] for i, j in enumerate(tup)) % n_out)
        val = float(np.prod([bits[i, j] * scale[j] for i, j in enumerate(tup)]))
        power = [0] * n_in
        for j in tup:
            if j < n_in:
                power[j] += 1
        coef[out, column[tuple(power)]] += val
    monomials = _polynomial_features(poly, input_name, f"{prefix}_sketch", builder)
    return _linear(builder, f"{prefix}_sketch", monomials, coef)


def _sparse_coding(t, input_name, prefix, builder) -> str:
    """DictionaryLearning / MiniBatchDictionaryLearning / SparseCoder with
    transform_algorithm='threshold': soft thresholding of X @ dictionary.T
    (positive_code clips at 0; split_sign puts the positive and negative
    parts side by side). The other algorithms pick each row's atoms by an
    iterative solver."""
    name = type(t).__name__
    if t.transform_algorithm != "threshold":
        raise NotImplementedError(
            f"{name}(transform_algorithm={t.transform_algorithm!r}): its transform solves a "
            "sparse coding problem per row; only 'threshold' converts")
    dictionary = np.asarray(t.dictionary if name == "SparseCoder" else t.components_,
                            dtype=np.float64)
    alpha = t.transform_alpha
    if alpha is None:
        alpha = getattr(t, "alpha", None)
    alpha = 1.0 if alpha is None else float(alpha)
    k = dictionary.shape[0]
    cov = _linear(builder, f"{prefix}_cov", input_name, dictionary)
    c = _ref(cov)
    code = _fn("mul", _fn("sign", c), _fn("max", _fn("sub", _fn("abs", c), _num(alpha)), _num(0)))
    if t.positive_code:
        code = _fn("max", code, _num(0))
    if not t.split_sign:
        return _derive(builder, f"{prefix}_code", code, [cov], shape=(-1, k))
    pos = _derive(builder, f"{prefix}_code_pos", _fn("max", code, _num(0)), [cov], shape=(-1, k))
    neg = _derive(builder, f"{prefix}_code_neg", _fn("neg", _fn("min", code, _num(0))), [cov],
                  shape=(-1, k))
    return _core(builder, "Concat", f"{prefix}_code", [pos, neg], shape=(-1, 2 * k))


def _iterative_imputer(t, input_name, prefix, builder) -> str:
    """IterativeImputer: the initial SimpleImputer, then each fitted
    estimator of imputation_sequence_ in turn predicts its feature from the
    current values of its neighbour features, clipped to the feature's
    bounds, where the input is missing; add_indicator appends the indicator."""
    from ._impute import _imputer, _with_indicator
    if t.sample_posterior:
        raise NotImplementedError("IterativeImputer(sample_posterior=True) draws its "
                                  "imputations at random")
    from ._impute import mark_missing
    raw = input_name
    input_name = mark_missing(t, input_name, prefix, builder)
    # Marked already: the initial imputer's marker is then NaN, not t's.
    filled = _imputer(t.initial_imputer_, input_name, f"{prefix}_initial", builder,
                      marked=True)
    empty = np.asarray(t._is_empty_feature)
    kept = np.flatnonzero(~empty) if not t.keep_empty_features else np.arange(len(empty))
    width = len(kept)
    cols = _columns(builder, filled, width, f"{prefix}_col") if width > 1 else [filled]
    original = _columns(builder, input_name, t.n_features_in_, f"{prefix}_in") \
        if t.n_features_in_ > 1 else [input_name]
    lo = np.broadcast_to(np.asarray(t._min_value, dtype=np.float64), (width,))
    hi = np.broadcast_to(np.asarray(t._max_value, dtype=np.float64), (width,))
    for it, triplet in enumerate(t.imputation_sequence_ if t.n_iter_ else []):
        j = int(triplet.feat_idx)
        if t.keep_empty_features and empty[kept[j]]:
            continue                        # never missing, as scikit-learn marks it
        nbr = [cols[i] for i in np.atleast_1d(triplet.neighbor_feat_idx)]
        x = nbr[0] if len(nbr) == 1 else _core(builder, "Concat", f"{prefix}_x{it}", nbr,
                                                shape=(-1, len(nbr)))
        pred = _convert(triplet.estimator, x, TaskType.REGRESSION, 0, builder,
                        f"{prefix}_step{it}_")[0]
        value = _ref(pred)
        if np.isfinite(lo[j]):
            value = _fn("max", value, _num(lo[j]))
        if np.isfinite(hi[j]):
            value = _fn("min", value, _num(hi[j]))
        src = original[kept[j]]
        cols[j] = _derive(builder, f"{prefix}_imputed{it}", _fn(
            "if", _fn("is_missing", _ref(src)), value, _ref(cols[j])), [src, pred, cols[j]])
    out = cols[0] if width == 1 else _core(builder, "Concat", f"{prefix}_iterative", cols,
                                            shape=(-1, width))
    return _with_indicator(t, raw, out, width, prefix, builder)


def _pls_regression(est, input_name, task, n_classes, builder) -> None:
    """PLSRegression.predict: (X - mean) @ coef_.T + intercept_."""
    centered = _scale(builder, "pls_centered", input_name, est._x_mean, np.ones(len(est._x_mean)))
    coef = np.asarray(est.coef_, dtype=np.float64)
    out = omle.NodeOutput(name="y_pred", role=omle.OutputRole.PREDICTION,
                          type=omle.TensorType(dtype=_F64, shape=[-1] if coef.shape[0] == 1
                                               else [-1, coef.shape[0]]))
    _linear(builder, "pls", centered, coef if coef.shape[0] > 1 else coef[0],
            np.ravel(est.intercept_), task=TaskType.REGRESSION, outputs=[out])


MORE_ESTIMATORS = {
    "RFE": _rfe, "RFECV": _rfe,
    "TransformedTargetRegressor": _transformed_target,
    "FixedThresholdClassifier": _threshold_classifier,
    "TunedThresholdClassifierCV": _threshold_classifier,
    "DummyRegressor": _dummy_regressor, "DummyClassifier": _dummy_classifier,
    "MeanShift": _nearest_center, "AffinityPropagation": _nearest_center,
    "Birch": _birch, "BisectingKMeans": _bisecting_kmeans,
    "BayesianGaussianMixture": _bayesian_gaussian_mixture,
    "QuadraticDiscriminantAnalysis": _qda, "NearestCentroid": _nearest_centroid,
    "KernelRidge": _kernel_ridge, "GaussianProcessRegressor": _gaussian_process,
    "LabelPropagation": _label_propagation, "LabelSpreading": _label_propagation,
    "CalibratedClassifierCV": _calibrated, "OneVsOneClassifier": _one_vs_one,
    "OutputCodeClassifier": _output_code, "PLSRegression": _pls_regression,
    "GaussianProcessClassifier": _gp_classifier, "_BinaryGaussianProcessClassifierLaplace": _binary_gpc,
    "PLSCanonical": _pls_regression, "CCA": _pls_regression,
}

MORE_CLUSTERING = {"MeanShift", "AffinityPropagation", "Birch", "BisectingKMeans",
                   "BayesianGaussianMixture"}

MORE_TRANSFORMERS = {
    "GaussianRandomProjection": _random_projection, "SparseRandomProjection": _random_projection,
    "FeatureAgglomeration": _feature_agglomeration,
    "PLSRegression": _pls_transform, "PLSCanonical": _pls_transform, "CCA": _pls_transform,
    "PLSSVD": _pls_transform, "LinearDiscriminantAnalysis": _lda_transform,
    "RBFSampler": _rbf_sampler, "SkewedChi2Sampler": _skewed_chi2_sampler,
    "AdditiveChi2Sampler": _additive_chi2_sampler, "Nystroem": _nystroem,
    "BernoulliRBM": _bernoulli_rbm, "RandomTreesEmbedding": _random_trees_embedding,
    "PolynomialCountSketch": _polynomial_count_sketch,
    "DictionaryLearning": _sparse_coding, "MiniBatchDictionaryLearning": _sparse_coding,
    "SparseCoder": _sparse_coding, "IterativeImputer": _iterative_imputer,
    "NeighborhoodComponentsAnalysis": _nca,
}
