"""sklearn.neighbors → OMLE: KNeighbors and RadiusNeighbors classifiers/regressors."""
from __future__ import annotations

import numpy as np

import omle

from .._common import TaskType, make_node_outputs
from ._builder import Builder, _node_inputs

_NEIGHBORS_CLASSES: frozenset[str] = frozenset({
    "KNeighborsClassifier", "KNeighborsRegressor",
    "RadiusNeighborsClassifier", "RadiusNeighborsRegressor",
})

_RADIUS_CLASSES: frozenset[str] = frozenset({
    "RadiusNeighborsClassifier", "RadiusNeighborsRegressor",
})

# scikit-learn's metric names (effective_metric_) -> the KNN operator's.
_METRIC_MAP: dict[str, str] = {
    "euclidean": "euclidean", "l2": "euclidean",
    "manhattan": "manhattan", "l1": "manhattan", "cityblock": "manhattan",
    "minkowski": "minkowski",
    "chebyshev": "chebyshev", "infinity": "chebyshev",
    "cosine": "cosine",
}


# Metrics that are a fixed linear map of the features followed by one the
# operator computes: d(x, y) = d'(A x, A y).
_LINEAR_METRICS = ("seuclidean", "mahalanobis")


def metric_space(estimator, owner: str, extra: tuple = ()):
    """(metric, p, A) for a fitted estimator: the KNN operator's metric and
    minkowski p, and A [D', D] for a metric computed on A x (None when the
    features are used as they are).

    seuclidean is euclidean on x / sqrt(V), mahalanobis euclidean on L^T x
    for VI = L L^T, a weighted minkowski minkowski on w^(1/p) x. Without V or
    VI in metric_params, scikit-learn's brute search estimates them from the
    query rows and the training rows together, so the distance depends on
    the batch: that is refused.
    """
    raw = getattr(estimator, "effective_metric_", None) or getattr(estimator, "metric", "euclidean")
    params = {k: v for k, v in (getattr(estimator, "effective_metric_params_", None) or {}).items()
              if v is not None}                           # w: None is the unweighted metric
    supported = ", ".join(sorted(set(_METRIC_MAP.values()) | set(_LINEAR_METRICS) | set(extra)))
    if not callable(raw) and raw in extra:
        if params:
            raise NotImplementedError(f"{owner} with metric={raw!r} and metric_params")
        return raw, 2.0, None                # a metric of the operator's own, as it is
    if callable(raw) or (raw not in _METRIC_MAP and raw not in _LINEAR_METRICS):
        raise NotImplementedError(f"{owner} with metric={raw!r}: the converter supports "
                                  f"{supported}")
    a = None
    if raw == "seuclidean":
        if "V" not in params:
            raise NotImplementedError(f"{owner} with metric='seuclidean' and no V in "
                                      "metric_params: scikit-learn estimates V from each "
                                      "query batch")
        a = np.diag(1.0 / np.sqrt(np.asarray(params.pop("V"), dtype=np.float64)))
        raw = "euclidean"
    elif raw == "mahalanobis":
        if "VI" in params:
            vi = np.asarray(params.pop("VI"), dtype=np.float64)
            params.pop("V", None)
        elif "V" in params:
            vi = np.linalg.inv(np.asarray(params.pop("V"), dtype=np.float64))
        else:
            raise NotImplementedError(f"{owner} with metric='mahalanobis' and neither V nor VI "
                                      "in metric_params: scikit-learn estimates them from "
                                      "each query batch")
        try:
            a = np.linalg.cholesky((vi + vi.T) / 2).T
        except np.linalg.LinAlgError:
            raise NotImplementedError(f"{owner}: the mahalanobis VI is not positive "
                                      "definite") from None
        raw = "euclidean"
    p = float(params.pop("p", getattr(estimator, "p", 2.0) or 2.0))
    w = params.pop("w", None)
    if params:
        raise NotImplementedError(f"{owner} with metric_params {sorted(params)}: not supported")
    metric = _METRIC_MAP[raw]
    if w is not None:
        if metric != "minkowski":
            raise NotImplementedError(f"{owner} with weights w for metric={raw!r}")
        a = np.diag(np.asarray(w, dtype=np.float64) ** (1.0 / p))
    if metric == "minkowski" and p in (1.0, 2.0):
        metric = "manhattan" if p == 1.0 else "euclidean"
    return metric, p, a


def in_metric_space(builder: Builder, base: str, input_name, fit_x, a):
    """The query rows and the training rows mapped by A (unchanged when A is None)."""
    if a is None:
        return input_name, fit_x
    from ._more import _project
    return _project(builder, f"{base}_metric_space", input_name, a), np.asarray(fit_x) @ a.T


def _convert_knn(estimator, input_name, task: TaskType, n_classes: int, builder: Builder) -> None:
    """Convert a KNeighbors/RadiusNeighbors classifier or regressor to a KNN node.

    The metric is scikit-learn's effective one (minkowski with p = 1 or 2 is
    manhattan or euclidean; seuclidean, mahalanobis and a weighted minkowski
    through metric_space; haversine, the KNN operator's own from omle.ml 0.5).
    Any other metric (a callable, ...) and callable weights are refused
    rather than replaced by euclidean and uniform weights.
    """
    try:
        import scipy.sparse as sp
        fit_is_sparse = sp.issparse(estimator._fit_X)
    except ImportError:
        fit_is_sparse = False

    cls = type(estimator).__name__
    metric, p, a = metric_space(estimator, cls, extra=("haversine",))
    if a is not None and fit_is_sparse:
        raise NotImplementedError(f"{cls} fitted on sparse data with a scaled metric")
    weights = getattr(estimator, "weights", "uniform")
    if weights not in ("uniform", "distance") and weights is not None:
        raise NotImplementedError(f"{cls} with weights={weights!r}: only 'uniform' and "
                                  "'distance' are supported")
    weights = weights or "uniform"

    if fit_is_sparse:
        feat_name = builder.add_sparse_tensor("knn_X", estimator._fit_X)
    else:
        input_name, fit_x = in_metric_space(builder, "knn", input_name,
                                            np.asarray(estimator._fit_X, dtype=np.float64), a)
        feat_name = builder.add_tensor("knn_X", fit_x)

    targets = np.asarray(estimator._y, dtype=np.float64)
    targets = targets.reshape(len(targets), -1)          # [M, targets]
    tgt_name = builder.add_tensor("knn_y", targets)

    regression = task == TaskType.REGRESSION
    is_radius = cls in _RADIUS_CLASSES
    attrs = [
        omle.Attribute(name="train_features", tensor_ref=omle.TensorRef(id=feat_name)),
        omle.Attribute(name="train_targets",  tensor_ref=omle.TensorRef(id=tgt_name)),
        omle.Attribute(name="task_type", s="regression" if regression else
                       "binary_classification" if task == TaskType.BINARY
                       else "multiclass_classification"),
        # The attribute runtimes before OMLE 0.2 read.
        omle.Attribute(name="task", s="regression" if regression else "classification"),
        omle.Attribute(name="metric",  s=metric),
        omle.Attribute(name="weights", s=weights),
        omle.Attribute(name="neighbor_mode", s="radius" if is_radius else "k_neighbors"),
    ]
    if metric == "minkowski":
        attrs.append(omle.Attribute(name="metric_param_names", strings=["p"]))
        attrs.append(builder.tensor_attr("metric_param_values", "knn_metric_p",
                                         np.asarray([p], dtype=np.float64)))
        attrs.append(omle.Attribute(name="p", f64=p))      # runtimes before OMLE 0.2

    if not regression:
        attrs.append(omle.Attribute(name="n_classes", i=len(estimator.classes_)))

    if is_radius:
        attrs.append(omle.Attribute(name="radius", f64=float(estimator.radius)))
        outlier_label = getattr(estimator, "outlier_label_", None)
        if not regression and outlier_label is not None:
            # outlier_label_ is a class label; the operator's is its index.
            label = np.ravel(outlier_label)[0]
            classes = list(estimator.classes_)
            if label in classes:
                attrs.append(builder.tensor_attr("outlier_label", "knn_outlier_label",
                                                 np.asarray([classes.index(label)], dtype=np.float64)))
        elif regression:
            # scikit-learn predicts NaN for a row with no neighbour in the radius.
            attrs.append(omle.Attribute(name="empty_neighbor_policy", s="default_value"))
            attrs.append(builder.tensor_attr("default_target", "knn_default_target",
                                             np.full(targets.shape[1], np.nan)))
    else:
        attrs.append(omle.Attribute(name="n_neighbors", i=int(estimator.n_neighbors)))

    builder.add_node(omle.Node(
        name="knn",
        domain="omle.ml",
        op="KNN",
        inputs=_node_inputs(input_name),
        outputs=make_node_outputs(task, n_classes),
        attributes=attrs,
    ))
