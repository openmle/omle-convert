"""sklearn.cluster + sklearn.mixture → OMLE: KMeans, MiniBatchKMeans, GaussianMixture."""
from __future__ import annotations

import numpy as np

import omle
from omle.ir.bodies import (
    Clustering,
    GaussianMixtureClustering,
    PrototypeClustering,
)
from omle.ir.enums import CovarianceType, DistanceMeasure
from omle.ir.types import Scalar

from .._common import TaskType
from ._builder import Builder, _node_inputs

_CLUSTERING_CLASSES: frozenset[str] = frozenset({
    "KMeans", "MiniBatchKMeans", "GaussianMixture",
})


def _convert_clustering(estimator, input_name, builder: Builder) -> None:
    """Convert a sklearn clustering estimator to a Clustering node."""
    cls_name = type(estimator).__name__

    if cls_name == "GaussianMixture":
        _convert_gaussian_mixture(estimator, input_name, builder)
        return

    # KMeans / MiniBatchKMeans
    centers = np.asarray(estimator.cluster_centers_, dtype=np.float64)
    n_clusters = centers.shape[0]
    cluster_labels = [Scalar.int(i) for i in range(n_clusters)]

    builder.add_node(omle.Node(
        name="clustering",
        domain="omle.ml",
        op="Clustering",
        inputs=_node_inputs(input_name),
        outputs=[omle.NodeOutput(name="cluster_id", role=omle.OutputRole.ENTITY_ID,
                                    type=omle.TensorType(dtype=omle.DataType.INT32, shape=[-1]))],
        clustering=Clustering(
            task_type=TaskType.CLUSTERING,
            prototype=PrototypeClustering(
                centers=builder.body_tensor_value("cluster_centers", centers),
                distance_measure=DistanceMeasure.EUCLIDEAN,
                cluster_labels=cluster_labels,
            )
        ),
    ))


def _convert_gaussian_mixture(estimator, input_name, builder: Builder) -> None:
    """Convert a GaussianMixture to a Clustering node with GaussianMixtureClustering."""
    weights = np.asarray(estimator.weights_, dtype=np.float64)
    means   = np.asarray(estimator.means_,   dtype=np.float64)
    cov_type_str = getattr(estimator, "covariance_type", "full")
    cov_raw = np.asarray(estimator.covariances_, dtype=np.float64)

    n_components, n_features = means.shape

    # covariances holds the covariances themselves, in the spec's layout:
    # [K, F, F] full (tied repeated per component), [K, F] diag, [K]
    # spherical. For full and tied the precision Cholesky factors scikit-learn
    # scores with ride along, so the runtime uses them rather than refactoring.
    prec_chol_raw = np.asarray(estimator.precisions_cholesky_, dtype=np.float64)
    prec_chol = None
    if cov_type_str == "tied":
        covariances = np.tile(cov_raw[np.newaxis], (n_components, 1, 1))
        prec_chol = np.tile(prec_chol_raw[np.newaxis], (n_components, 1, 1))
        cov_enum = CovarianceType.FULL
    elif cov_type_str == "diag":
        covariances = cov_raw                          # (n_components, n_features)
        cov_enum = CovarianceType.DIAGONAL
    elif cov_type_str == "spherical":
        covariances = cov_raw                          # (n_components,)
        cov_enum = CovarianceType.SPHERICAL
    else:  # full
        covariances = cov_raw                          # (n_components, n_features, n_features)
        prec_chol = prec_chol_raw
        cov_enum = CovarianceType.FULL

    component_labels = [Scalar.int(i) for i in range(n_components)]

    builder.add_node(omle.Node(
        name="clustering",
        domain="omle.ml",
        op="Clustering",
        inputs=_node_inputs(input_name),
        outputs=[omle.NodeOutput(name="cluster_id", role=omle.OutputRole.ENTITY_ID,
                                    type=omle.TensorType(dtype=omle.DataType.INT32, shape=[-1])),
                 # predict_proba: the Clustering scores output of a mixture.
                 omle.NodeOutput(name="probability", role=omle.OutputRole.PROBABILITY,
                                 type=omle.TensorType(dtype=omle.DataType.FLOAT64,
                                                      shape=[-1, n_components]))],
        clustering=Clustering(
            task_type=TaskType.CLUSTERING,
            gaussian_mixture=GaussianMixtureClustering(
                weights=builder.body_tensor_value("gmm_weights", weights),
                means=builder.body_tensor_value("gmm_means", means),
                covariances=builder.body_tensor_value("gmm_covariances", covariances),
                covariance_type=cov_enum,
                component_labels=component_labels,
                precisions_cholesky=(builder.body_tensor_value("gmm_precisions_cholesky", prec_chol)
                                     if prec_chol is not None else None),
            )
        ),
    ))
