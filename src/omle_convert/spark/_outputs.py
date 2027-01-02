"""Columns a Spark estimator gives besides its prediction and probability.

One table per kind, keyed by the estimator's class, so a new one is an entry:

- _PARAM_OUTPUTS: columns Spark adds when a parameter names them
  (AFTSurvivalRegression's quantilesCol, GeneralizedLinearRegression's
  linkPredictionCol, DecisionTreeRegressor's varianceCol). Built with the
  estimator, as Spark gives them.
- _RAW_PREDICTION: a classifier's rawPrediction column, in Spark's form. Spark
  always gives it, but for a tree model it is a second copy of the trees, so
  it is built only when the caller names it (from_spark(..., outputs=[...]),
  through builder.lazy_columns).

Each builder reuses the estimator's node or the saved model data, and reads
the estimator's input, so nothing of a loader is repeated.
"""
from __future__ import annotations

import dataclasses
import math

import numpy as np

import omle
from omle.ir.bodies import Linear, NeuralNetwork, TreeEnsemble
from omle.ir.enums import (
    NeuralNetworkActivation,
    PostTransform,
    TaskType,
    TreeAggregation,
)
from omle.ir.expression import Expression
from omle.ir.types import Scalar

SCORE = omle.OutputRole.SCORE
F64 = omle.DataType.FLOAT64


def register(builder, path: str, meta: dict) -> None:
    """The estimator just loaded (builder.estimator_node) gives its other
    columns: the parameter-named ones now, rawPrediction on request."""
    from ._reader import _short_class, _spark_param
    cls = _short_class(meta.get("class", ""))
    node = builder.estimator_node
    build = _PARAM_OUTPUTS.get(cls)
    if build is not None:
        build(builder, path, meta, node)
    raw = _RAW_PREDICTION.get(cls)
    col = _spark_param(meta, "rawPredictionCol", "rawPrediction")
    if raw is not None and col:
        builder.lazy_columns[col] = lambda: raw(builder, path, meta, node, col)


# ── Nodes ─────────────────────────────────────────────────────────────────────

def _out(name, role=omle.OutputRole.TRANSFORMED_VALUE, shape=(-1,)):
    return omle.NodeOutput(name=name, role=role,
                           type=omle.TensorType(dtype=F64, shape=list(shape)))


def _derive(builder, inputs, name, expr, role=omle.OutputRole.TRANSFORMED_VALUE, shape=(-1,)):
    builder.require_namespace("omle.core")
    builder.add_node(omle.Node(
        name=builder.unique_name(f"{name}_node"), domain="omle.core", op="Derive",
        inputs=[omle.NodeInput(name=i) for i in inputs], outputs=[_out(name, role, shape)],
        attributes=[omle.Attribute(name="expr", expr=expr)]))
    return name


def _concat(builder, inputs, name, width, role=omle.OutputRole.TRANSFORMED_VALUE):
    builder.require_namespace("omle.core")
    builder.add_node(omle.Node(
        name=builder.unique_name(f"{name}_node"), domain="omle.core", op="Concat",
        inputs=[omle.NodeInput(name=i) for i in inputs], outputs=[_out(name, role, (-1, width))]))
    return name


def _as_score(builder, tensor, col, width):
    """*tensor* as the column *col*, role SCORE."""
    builder.require_namespace("omle.core")
    builder.add_node(omle.Node(
        name=builder.unique_name(f"{col}_node"), domain="omle.core", op="Identity",
        inputs=[omle.NodeInput(name=tensor)], outputs=[_out(col, SCORE, (-1, width))]))
    return col


def _signed_pair(builder, margin, col):
    """Spark's rawPrediction of a binary margin classifier: [-d, d]."""
    neg = _derive(builder, [margin], builder.unique_name(f"{col}_negative"),
                  Expression.from_apply("omle.functions.neg", Expression.from_ref(margin)))
    return _concat(builder, [neg, margin], col, 2, SCORE)


def _margin(builder, node, name=None, input_name=None):
    """The linear predictor of a Linear node: its coefficients, no link."""
    body = node.linear
    width = _rows(body.coefficients)
    name = name or builder.unique_name(f"{node.name}_margin")
    builder.require_namespace("omle.ml")
    builder.add_node(omle.Node(
        name=builder.unique_name(f"{node.name}_linear_predictor"), domain="omle.ml", op="Linear",
        inputs=[omle.NodeInput(name=input_name or node.inputs[0].name)],
        outputs=[omle.NodeOutput(name=name, role=omle.OutputRole.PREDICTION)],
        linear=Linear(task_type=TaskType.REGRESSION, coefficients=body.coefficients,
                      intercept=body.intercept, post_transform=PostTransform.IDENTITY)))
    builder.hidden_outputs.add(name)
    return name, width


def _rows(tv) -> int:
    """Rows of a coefficient tensor: 1 for a vector."""
    t = tv.tensor if tv.tensor is not None else None
    shape = list(t.type.shape) if t is not None and t.type is not None else []
    return int(shape[0]) if len(shape) == 2 else 1


def _linear(builder, input_name, coef, intercept, name):
    """A Linear regression node of coef (K × F) and intercept (K)."""
    builder.require_namespace("omle.ml")
    builder.add_node(omle.Node(
        name=builder.unique_name(f"{name}_linear"), domain="omle.ml", op="Linear",
        inputs=[omle.NodeInput(name=input_name)],
        outputs=[omle.NodeOutput(name=name, role=omle.OutputRole.PREDICTION)],
        linear=Linear(task_type=TaskType.REGRESSION,
                      coefficients=builder.body_tensor_value(f"{name}_coef", np.asarray(coef)),
                      intercept=builder.body_tensor_value(f"{name}_intercept",
                                                          np.asarray(intercept)),
                      post_transform=PostTransform.IDENTITY)))
    builder.hidden_outputs.add(name)
    return name


def _trees(builder, input_name, tree_rows, leaf, width, name):
    """A tree ensemble whose leaves *leaf* gives, summed over the trees."""
    from ._reader import _build_tree
    trees = [_build_tree(rows, leaf, builder, width) for rows in tree_rows]
    builder.require_namespace("omle.ml")
    builder.add_node(omle.Node(
        name=builder.unique_name(f"{name}_trees"), domain="omle.ml", op="TreeEnsemble",
        inputs=[omle.NodeInput(name=input_name)],
        outputs=[omle.NodeOutput(name=name, role=omle.OutputRole.PREDICTION)],
        tree_ensemble=TreeEnsemble(task_type=TaskType.REGRESSION, trees=trees,
                                   aggregation=TreeAggregation.SUM)))
    builder.hidden_outputs.add(name)
    return name


def _tree_rows(path, single):
    from ._reader import _dt_node_rows, _group_by_tree, _read_parquet_dict
    data = _read_parquet_dict(path)
    if single:
        return [_dt_node_rows(data)]
    by_tree = _group_by_tree(data)
    return [by_tree[i] for i in sorted(by_tree)]


def _stats(row):
    return [float(s) for s in (row.get("impurityStats") or [])]


# ── rawPrediction ─────────────────────────────────────────────────────────────

def _raw_linear(builder, path, meta, node, col):
    """LogisticRegression, FMClassifier: the margins; binary, [-d, d]."""
    margin, width = _margin(builder, node)
    if builder.est_classes.get(node.name, 2) == 2:
        return _signed_pair(builder, margin, col)
    return _as_score(builder, margin, col, width)


def _raw_linear_svc(builder, path, meta, node, col):
    """The margin d, the node's score: [-d, d]. The node's own score output,
    d alone, is renamed so the column is Spark's."""
    score = next(o for o in node.outputs if o.role == SCORE)
    if score.name == col:
        score.name = builder.unique_name(f"{col}_margin")
    builder.hidden_outputs.add(score.name)
    return _signed_pair(builder, score.name, col)


def _raw_decision_tree(builder, path, meta, node, col):
    """The leaf's class counts (impurityStats)."""
    k = builder.est_classes[node.name]
    raw = _trees(builder, node.inputs[0].name, _tree_rows(path, single=True),
                 lambda r: (_stats(r) + [0.0] * k)[:k], k, builder.unique_name(f"{col}_counts"))
    return _as_score(builder, raw, col, k)


def _raw_random_forest(builder, path, meta, node, col):
    """The sum over the trees of each leaf's class distribution."""
    from ._reader import _class_probs_leaf
    k = builder.est_classes[node.name]
    raw = _trees(builder, node.inputs[0].name, _tree_rows(path, single=False),
                 _class_probs_leaf(k), k, builder.unique_name(f"{col}_sum"))
    return _as_score(builder, raw, col, k)


def _raw_gbt(builder, path, meta, node, col):
    """[-F, F], F the weighted sum of the trees (the probability is
    sigmoid(2F))."""
    from ._reader import _gbt_leaf, _gbt_weights_or_fail
    rows = _tree_rows(path, single=False)
    weights = _gbt_weights_or_fail(path, meta, len(rows), "GBTClassifier")
    trees = [(rows[i], _gbt_leaf(weights[i])) for i in range(len(rows))]
    from ._reader import _build_tree
    f_name = builder.unique_name(f"{col}_margin")
    builder.require_namespace("omle.ml")
    builder.add_node(omle.Node(
        name=builder.unique_name(f"{col}_trees"), domain="omle.ml", op="TreeEnsemble",
        inputs=[omle.NodeInput(name=node.inputs[0].name)],
        outputs=[omle.NodeOutput(name=f_name, role=omle.OutputRole.PREDICTION)],
        tree_ensemble=TreeEnsemble(task_type=TaskType.REGRESSION,
                                   trees=[_build_tree(r, leaf, builder) for r, leaf in trees],
                                   aggregation=TreeAggregation.SUM)))
    builder.hidden_outputs.add(f_name)
    return _signed_pair(builder, f_name, col)


def _raw_naive_bayes(builder, path, meta, node, col):
    """Spark's log joint per class: pi + theta . x (multinomial), with the
    bernoulli complement terms, the gaussian quadratic, or, for complement,
    its normalized logs (log of the probability)."""
    from ._reader import _read_parquet_dict, _spark_param, _to_array, _to_matrix
    model_type = str(_spark_param(meta, "modelType", "multinomial")).lower()
    data = _read_parquet_dict(path)
    pi = _to_array(data["pi"][0])
    theta = _to_matrix(data["theta"][0])
    k, f = theta.shape
    x = node.inputs[0].name
    if model_type == "multinomial":
        raw = _linear(builder, x, theta, pi, builder.unique_name(f"{col}_joint"))
    elif model_type == "bernoulli":
        neg = np.log1p(-np.exp(theta))
        raw = _linear(builder, x, theta - neg, pi + neg.sum(axis=1),
                      builder.unique_name(f"{col}_joint"))
    elif model_type == "complement":
        prob = next(o.name for o in node.outputs if o.role == omle.OutputRole.PROBABILITY)
        raw = _derive(builder, [prob], builder.unique_name(f"{col}_log"),
                      Expression.from_apply("omle.functions.log", Expression.from_ref(prob)),
                      shape=(-1, k))
    else:                                      # gaussian: quadratic in x
        sigma = _to_matrix(data["sigma"][0])
        squares = _derive(builder, [x], builder.unique_name(f"{col}_x_squared"),
                          Expression.from_apply("omle.functions.mul", Expression.from_ref(x),
                                                Expression.from_ref(x)), shape=(-1, f))
        both = _concat(builder, [x, squares], builder.unique_name(f"{col}_x_and_squares"), 2 * f)
        coef = np.hstack([theta / sigma, -0.5 / sigma])
        intercept = pi - 0.5 * (np.log(sigma).sum(axis=1) + (theta * theta / sigma).sum(axis=1))
        raw = _linear(builder, both, coef, intercept, builder.unique_name(f"{col}_joint"))
    return _as_score(builder, raw, col, k)


def _raw_mlp(builder, path, meta, node, col):
    """The last layer before its softmax."""
    body = node.neural_network
    layers = [*body.layers[:-1],
              dataclasses.replace(body.layers[-1], activation=NeuralNetworkActivation.IDENTITY)]
    name = builder.unique_name(f"{col}_last_layer")
    builder.require_namespace("omle.ml")
    builder.add_node(omle.Node(
        name=builder.unique_name(f"{col}_network"), domain="omle.ml", op="NeuralNetwork",
        inputs=[omle.NodeInput(name=node.inputs[0].name)],
        outputs=[omle.NodeOutput(name=name, role=omle.OutputRole.PREDICTION)],
        neural_network=NeuralNetwork(task_type=TaskType.REGRESSION, layers=layers)))
    builder.hidden_outputs.add(name)
    return _as_score(builder, name, col, builder.est_classes[node.name])


_RAW_PREDICTION = {
    "LogisticRegressionModel": _raw_linear,
    "FMClassificationModel": _raw_linear,
    "LinearSVCModel": _raw_linear_svc,
    "DecisionTreeClassificationModel": _raw_decision_tree,
    "RandomForestClassificationModel": _raw_random_forest,
    "GBTClassificationModel": _raw_gbt,
    "NaiveBayesModel": _raw_naive_bayes,
    "MultilayerPerceptronClassificationModel": _raw_mlp,
}


# ── Columns a parameter names ─────────────────────────────────────────────────

def _aft_quantiles(builder, path, meta, node):
    """quantile(p) = prediction * (-log(1 - p))^scale, as Spark computes it."""
    from ._reader import _read_parquet_dict, _spark_param
    col = _spark_param(meta, "quantilesCol")
    if not col:
        return
    scale = float(_read_parquet_dict(path)["scale"][0])
    probs = [float(p) for p in _spark_param(meta, "quantileProbabilities",
                                            [0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99])]
    pred = next(o.name for o in node.outputs if o.role == omle.OutputRole.PREDICTION)
    parts = [_derive(builder, [pred], builder.unique_name(f"{col}_{i}"), Expression.from_apply(
        "omle.functions.mul", Expression.from_ref(pred),
        Expression.from_literal(Scalar.float(math.exp(math.log(-math.log1p(-p)) * scale)))))
        for i, p in enumerate(probs)]
    _concat(builder, parts, col, len(parts))


def _glm_link_prediction(builder, path, meta, node):
    """The linear predictor, offset included."""
    from ._reader import _spark_param
    col = _spark_param(meta, "linkPredictionCol")
    if not col:
        return
    source = node.inputs[0].name
    linear = next(nd for nd in builder.nodes if any(o.name == source for o in nd.outputs))
    offset = _spark_param(meta, "offsetCol") or ""
    eta, _ = _margin(builder, linear, name=builder.unique_name(f"{col}_linear"))
    if offset:
        _derive(builder, [eta, offset], col, Expression.from_apply(
            "omle.functions.add", Expression.from_ref(eta), Expression.from_ref(offset)))
    else:
        builder.require_namespace("omle.core")
        builder.add_node(omle.Node(
            name=builder.unique_name(f"{col}_node"), domain="omle.core", op="Identity",
            inputs=[omle.NodeInput(name=eta)], outputs=[_out(col)]))


def _tree_variance(builder, path, meta, node):
    """The training targets' variance in the leaf a row reaches (impurityStats:
    count, sum, sum of squares)."""
    from ._reader import _spark_param
    col = _spark_param(meta, "varianceCol")
    if not col:
        return

    def variance(row):
        n, s, ss = (_stats(row) + [0.0, 0.0, 0.0])[:3]
        return (ss - s * s / n) / n if n > 0 else 0.0
    raw = _trees(builder, node.inputs[0].name, _tree_rows(path, single=True), variance, 1,
                 builder.unique_name(f"{col}_trees"))
    builder.require_namespace("omle.core")
    builder.add_node(omle.Node(
        name=builder.unique_name(f"{col}_node"), domain="omle.core", op="Identity",
        inputs=[omle.NodeInput(name=raw)], outputs=[_out(col)]))


def _leaf_column(builder, path, meta, node):
    """leafCol: the leaf each row reaches, numbered among its tree's leaves in
    preorder, left child first (Spark's LeafIndex). The tree node's leaf
    output (omle.ml 0.5) is [N, T]; a single tree's column is a double, [N]."""
    from ._reader import _short_class, _spark_param
    col = _spark_param(meta, "leafCol")
    if not col:
        return
    n_trees = len(node.tree_ensemble.trees) if node.tree_ensemble is not None else 1
    single = _short_class(meta.get("class", "")).startswith("DecisionTree")
    leaves = builder.unique_name(f"{col}_leaves") if single else col
    node.outputs.append(omle.NodeOutput(
        name=leaves, role=omle.OutputRole.TRANSFORMED_VALUE,
        type=omle.TensorType(dtype=F64, shape=[-1, n_trees]),
        measure_level=omle.MeasureLevel.NOMINAL))
    if single:
        builder.hidden_outputs.add(leaves)
        builder.require_namespace("omle.core")
        builder.add_node(omle.Node(
            name=builder.unique_name(f"{col}_node"), domain="omle.core", op="Reshape",
            inputs=[omle.NodeInput(name=leaves)], outputs=[_out(col)],
            attributes=[omle.Attribute(name="new_shape", ints=[-1])]))


def _tree_variance_and_leaves(builder, path, meta, node):
    _tree_variance(builder, path, meta, node)
    _leaf_column(builder, path, meta, node)


_PARAM_OUTPUTS = {
    "AFTSurvivalRegressionModel": _aft_quantiles,
    "GeneralizedLinearRegressionModel": _glm_link_prediction,
    "DecisionTreeRegressionModel": _tree_variance_and_leaves,
    "DecisionTreeClassificationModel": _leaf_column,
    "RandomForestClassificationModel": _leaf_column,
    "RandomForestRegressionModel": _leaf_column,
    "GBTClassificationModel": _leaf_column,
    "GBTRegressionModel": _leaf_column,
}
