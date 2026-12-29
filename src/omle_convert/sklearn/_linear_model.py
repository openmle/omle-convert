"""sklearn.linear_model → OMLE: LinearRegression, Ridge, Lasso, ElasticNet, etc."""
from __future__ import annotations

from typing import Optional

import numpy as np

import omle
from omle.ir.bodies import Linear
from omle.ir.enums import PostTransform

from .._common import TaskType, make_node_outputs
from ._builder import Builder, _node_inputs

_LINEAR_ESTIMATOR_CLASSES: frozenset[str] = frozenset({
    # Regressors
    "LinearRegression", "Ridge", "Lasso", "ElasticNet", "Lars", "LassoLars",
    "MultiTaskLasso", "MultiTaskElasticNet",
    "BayesianRidge", "ARDRegression", "HuberRegressor", "TheilSenRegressor",
    "QuantileRegressor", "OrthogonalMatchingPursuit",
    "SGDRegressor", "PassiveAggressiveRegressor",
    # Cross-validated fits predict as the estimator they choose.
    "RidgeCV", "LassoCV", "ElasticNetCV", "LarsCV", "LassoLarsCV", "LassoLarsIC",
    "OrthogonalMatchingPursuitCV", "MultiTaskLassoCV", "MultiTaskElasticNetCV",
    # Generalized linear models: the inverse link as post_transform.
    "PoissonRegressor", "GammaRegressor", "TweedieRegressor",
    "LinearDiscriminantAnalysis",
    # Classifiers
    "LogisticRegression", "LogisticRegressionCV",
    "RidgeClassifier", "RidgeClassifierCV",
    "SGDClassifier", "PassiveAggressiveClassifier", "Perceptron",
})

_BAYESIAN_LINEAR_CLASSES: frozenset[str] = frozenset({"BayesianRidge", "ARDRegression"})


def _glm_log_link(estimator) -> bool:
    """Poisson and Gamma regressors predict exp(X @ coef + b); a Tweedie
    regressor too unless its link is identity ('auto': power <= 0)."""
    name = type(estimator).__name__
    if name in ("PoissonRegressor", "GammaRegressor"):
        return True
    if name == "TweedieRegressor":
        link = estimator.link
        return link == "log" or (link == "auto" and estimator.power > 0)
    return False


def _convert_linear(estimator, input_name, task: TaskType, n_classes: int, builder: Builder) -> None:
    """Convert a sklearn linear estimator to a Linear node.

    Handles both regression (1-D ``coef_``) and classification (2-D ``coef_``
    with shape ``(n_classes, n_features)``).
    """
    coef = np.asarray(estimator.coef_, dtype=np.float64)
    # Keep sklearn's native layout:
    # - regression/binary: 1-D (n_features,) → shape [n_features] → runtime n_outputs=1
    # - multiclass: 2-D (n_classes, n_features) → shape [n_classes, n_features] → runtime n_outputs=n_classes

    intercept_tensor: Optional[omle.TensorValue] = None
    intercept_raw = getattr(estimator, "intercept_", None)
    if intercept_raw is not None:
        intercept = np.asarray(intercept_raw, dtype=np.float64).ravel()
        intercept_tensor = builder.body_tensor_value("linear_intercept", intercept)

    weight_covariances_ref: Optional[omle.TensorValue] = None
    noise_precision_tensor: Optional[omle.TensorValue] = None
    cls_name = type(estimator).__name__
    if cls_name in _BAYESIAN_LINEAR_CLASSES:
        sigma = getattr(estimator, "sigma_", None)
        if sigma is not None:
            arr = np.asarray(sigma, dtype=np.float64)
            weight_covariances_ref = builder.body_tensor_value("linear_weight_covariances", arr)
        alpha = getattr(estimator, "alpha_", None)
        if alpha is not None:
            noise_precision_tensor = builder.body_tensor_value("linear_noise_precision",
                                                                np.array([float(alpha)]))

    # A classifier without predict_proba (RidgeClassifier, Perceptron,
    # PassiveAggressiveClassifier, SGDClassifier with a hinge-type loss) gives
    # its decision function, a SCORE, and no probabilities. A sigmoid or
    # softmax of its decision values used to be declared as probabilities
    # that scikit-learn does not define.
    probabilities = task == TaskType.REGRESSION or hasattr(estimator, "predict_proba")
    if task == TaskType.REGRESSION and _glm_log_link(estimator):
        post_transform = PostTransform.EXP
    elif task == TaskType.REGRESSION or not probabilities:
        post_transform = PostTransform.POST_TRANSFORM_UNSPECIFIED
    elif cls_name == "SGDClassifier" and estimator.loss == "modified_huber":
        # (clip(d, -1, 1) + 1) / 2, normalized over classes: neither a sigmoid
        # nor a softmax, which the probabilities used to be computed with.
        post_transform = PostTransform.MODIFIED_HUBER
    elif task == TaskType.BINARY:
        post_transform = PostTransform.SIGMOID
    elif cls_name == "SGDClassifier":
        # log_loss over K > 2 classes is one-vs-rest: a sigmoid per class,
        # normalized (scikit-learn's _predict_proba_lr), not a softmax.
        post_transform = PostTransform.SIGMOID_NORMALIZED
    else:
        post_transform = PostTransform.SOFTMAX

    builder.add_node(omle.Node(
        name="linear",
        domain="omle.ml",
        op="Linear",
        inputs=_node_inputs(input_name),
        outputs=make_node_outputs(task, n_classes, probabilities=probabilities),
        linear=Linear(
            task_type=task,
            coefficients=builder.body_tensor_value("linear_coef", coef),
            intercept=intercept_tensor,
            weight_covariances=weight_covariances_ref,
            noise_precision=noise_precision_tensor,
            post_transform=post_transform,
        ),
    ))
