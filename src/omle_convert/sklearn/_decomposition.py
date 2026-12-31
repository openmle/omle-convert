"""sklearn.decomposition → OMLE feature operators."""
from __future__ import annotations

import contextlib

import numpy as np

import omle
from omle.ir.bodies import Linear
from omle.ir.enums import DataType as IRDataType
from omle.ir.enums import TaskType
from omle.ir.tensor import Tensor as IRTensor
from omle.ir.types import TensorRef, TensorValue
from omle.ir.types import TensorType as IRTensorType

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


def _pca(t, input_name: str, prefix: str, builder: Builder) -> str:
    """PCA as a Linear node: y = (X - mean_) @ components_.T, divided by
    sqrt(explained_variance_) when whiten=True (the whitening was ignored)."""
    out = builder.unique_name(f"{prefix}_pca")
    components = np.asarray(t.components_, dtype=np.float64)
    if getattr(t, "whiten", False):
        components = components / np.sqrt(np.asarray(t.explained_variance_))[:, None]
    coef_name = builder.add_tensor(f"{prefix}_components", components)
    intercept_tensor = None
    if t.mean_ is not None:
        intercept_arr = np.asarray(-(t.mean_ @ components.T), dtype=np.float64).ravel()
        intercept_tensor = TensorValue.of_tensor(IRTensor(
            float64_data=list(intercept_arr),
            type=IRTensorType(dtype=IRDataType.FLOAT64, shape=[len(intercept_arr)]),
        ))
    builder.add_node(omle.Node(
        name=out,
        domain="omle.ml",
        op="Linear",
        inputs=[omle.NodeInput(name=input_name)],
        outputs=[omle.NodeOutput(name=out, type=out_type(t.n_components_),
                                 role=omle.OutputRole.TRANSFORMED_VALUE)],
        linear=Linear(
            task_type=TaskType.TRANSFORM,
            coefficients=TensorValue.of_ref(TensorRef(id=coef_name)),
            intercept=intercept_tensor,
        ),
    ))
    return out


def _truncated_svd(t, input_name: str, prefix: str, builder: Builder) -> str:
    out = builder.unique_name(f"{prefix}_truncated_svd")
    return _feature_node("TruncatedSVD", input_name, out, [
        builder.tensor_attr("components", f"{prefix}_components", np.asarray(t.components_)),
    ], builder, output_type=out_type(t.components_.shape[0]))


def _fast_ica(t, input_name: str, prefix: str, builder: Builder) -> str:
    attrs = []
    if getattr(t, "whiten", False):
        mean = getattr(t, "mean_", None)
        if mean is not None:
            attrs.append(builder.tensor_attr("mean", f"{prefix}_mean", np.asarray(mean)))
    # No "whitening" attribute: sklearn's transform is (X - mean_) @ components_.T,
    # and components_ is already unmixing_ @ whitening_. Emitting whitening_ as well
    # made the runtime apply it a second time, on top of components that contained
    # it -- the FastICA node then produced a different projection than sklearn for
    # every whitened model. The runtime still honours a "whitening" attribute for
    # producers that store raw unmixing components instead.
    attrs.append(builder.tensor_attr("components", f"{prefix}_components", np.asarray(t.components_)))
    out = builder.unique_name(f"{prefix}_fast_ica")
    return _feature_node("FastICA", input_name, out, attrs, builder,
                         output_type=out_type(t.components_.shape[0]))


def _factor_analysis(t, input_name: str, prefix: str, builder: Builder) -> str:
    attrs = [
        builder.tensor_attr("mean",       f"{prefix}_mean",       np.asarray(t.mean_)),
        builder.tensor_attr("components", f"{prefix}_components", np.asarray(t.components_)),
    ]
    noise_var = getattr(t, "noise_variance_", None)
    if noise_var is not None:
        attrs.append(builder.tensor_attr("noise_variance", f"{prefix}_noise_variance", np.asarray(noise_var)))
    out = builder.unique_name(f"{prefix}_factor_analysis")
    return _feature_node("FactorAnalysis", input_name, out, attrs, builder,
                         output_type=out_type(t.components_.shape[0]))


def _kernel_pca(t, input_name: str, prefix: str, builder: Builder) -> str:
    _ev = getattr(t, "eigenvectors_", None)
    eigenvectors = np.asarray(_ev if _ev is not None else t.alphas_)
    _el = getattr(t, "eigenvalues_", None)
    eigenvalues  = np.asarray(_el if _el is not None else t.lambdas_)
    # scikit-learn: eigenvectors / sqrt(eigenvalues) for the non-zero
    # eigenvalues, zero columns for the rest. The operator wants it as
    # [n_components, n_train]; it used to get [n_train, n_components], and the
    # transposed product came out as garbage.
    dual_coef = np.zeros_like(eigenvectors, dtype=np.float64)
    nz = np.flatnonzero(eigenvalues)
    dual_coef[:, nz] = eigenvectors[:, nz] / np.sqrt(eigenvalues[nz])
    dual_coef = dual_coef.T
    kernel = str(t.kernel)
    attrs = [
        builder.tensor_attr("fit_samples",      f"{prefix}_fit_samples",      np.asarray(t.X_fit_)),
        builder.tensor_attr("dual_components",   f"{prefix}_dual_components",  dual_coef),
        _attr("kernel", s=kernel),
    ]
    gamma = getattr(t, "gamma_", None)
    if gamma is None:
        gamma = t.gamma
    if isinstance(gamma, float):
        attrs.append(builder.attr_float("gamma", gamma))
    if kernel in ("poly", "sigmoid"):
        attrs.append(builder.attr_float("coef0", t.coef0))
    if kernel == "poly":
        attrs.append(_attr("degree", i=int(t.degree)))
    centerer = getattr(t, "_centerer", None)
    if centerer is not None:
        row_mean = getattr(centerer, "K_fit_rows_", None)
        all_mean = getattr(centerer, "K_fit_all_", None)
        if row_mean is not None:
            attrs.append(builder.tensor_attr("kernel_center_row_mean", f"{prefix}_row_mean", np.asarray(row_mean)))
        if all_mean is not None:
            attrs.append(builder.tensor_attr("kernel_center_all_mean", f"{prefix}_all_mean", np.asarray([all_mean])))
    out = builder.unique_name(f"{prefix}_kernel_pca")
    return _feature_node("KernelPCA", input_name, out, attrs, builder,
                         output_type=out_type(dual_coef.shape[0]))


def _sparse_pca(t, input_name: str, prefix: str, builder: Builder) -> str:
    """SparsePCA / MiniBatchSparsePCA as a Linear node.

    scikit-learn's transform is a ridge regression on the fixed components C:
    U = (X - mean_) Cᵀ (C Cᵀ + ridge_alpha I)⁻¹. That is a fixed linear map,
    stored here exactly. (The SparsePCA operator projected onto C instead,
    which is right only for orthonormal components; sparse ones are not.)
    """
    C = np.asarray(t.components_, dtype=np.float64)
    k = C.shape[0]
    coef = np.linalg.solve(C @ C.T + float(t.ridge_alpha) * np.eye(k), C)   # [k, F]
    mean = getattr(t, "mean_", None)
    intercept = -(np.asarray(mean, dtype=np.float64) @ coef.T) if mean is not None else np.zeros(k)
    out = builder.unique_name(f"{prefix}_sparse_pca")
    coef_name = builder.add_tensor(f"{prefix}_components", coef)
    builder.add_node(omle.Node(
        name=out, domain="omle.ml", op="Linear",
        inputs=[omle.NodeInput(name=input_name)],
        outputs=[omle.NodeOutput(name=out, type=out_type(k), role=omle.OutputRole.TRANSFORMED_VALUE)],
        linear=Linear(
            task_type=TaskType.TRANSFORM,
            coefficients=TensorValue.of_ref(TensorRef(id=coef_name)),
            intercept=TensorValue.of_tensor(IRTensor(
                float64_data=list(np.ravel(intercept)),
                type=IRTensorType(dtype=IRDataType.FLOAT64, shape=[k]))),
        ),
    ))
    return out

def _nmf(t, input_name: str, prefix: str, builder: Builder) -> str:
    """NMF / MiniBatchNMF transform: each row's non-negative least-squares code
    against components_, with scikit-learn's scaled penalties."""
    if type(t).__name__ == "MiniBatchNMF":
        raise NotImplementedError(
            "MiniBatchNMF: its transform stops after a fixed number of multiplicative "
            "updates, while the NMF operator solves the problem exactly; their results "
            "differ by more than the verification tolerance. Use NMF.")
    beta = getattr(t, "_beta_loss", None)
    if beta is None:
        beta = {"frobenius": 2, "kullback-leibler": 1, "itakura-saito": 0}.get(
            getattr(t, "beta_loss", "frobenius"), getattr(t, "beta_loss", 2))
    if float(beta) != 2.0:
        raise NotImplementedError(
            f"{type(t).__name__}: beta_loss={t.beta_loss!r} does not convert; the OMLE NMF "
            "operator solves the Frobenius (beta_loss=2) problem")
    n_features = t.components_.shape[1]
    alpha_w = float(getattr(t, "alpha_W", 0.0))
    l1_ratio = float(getattr(t, "l1_ratio", 0.0))
    out = builder.unique_name(f"{prefix}_nmf")
    return _feature_node("NMF", input_name, out, [
        builder.tensor_attr("components", f"{prefix}_components", np.asarray(t.components_)),
        builder.attr_float("l1_reg", n_features * alpha_w * l1_ratio),
        builder.attr_float("l2_reg", n_features * alpha_w * (1.0 - l1_ratio)),
    ], builder, output_type=out_type(t.components_.shape[0]))


def _nmf_exact_codes(t, X):
    """What the NMF operator computes: each row's exact minimizer over w >= 0
    of 0.5 ||x - w H||^2 + l1 sum(w) + 0.5 l2 ||w||^2, in X's dtype. With
    A = H H^T + l2 I = L L^T that is NNLS on (L^T, L^-1 (H x - l1)). None
    when A is not positive definite (the minimizer is not unique)."""
    import scipy.sparse as sp
    from scipy.linalg import solve_triangular
    from scipy.optimize import nnls
    H = np.asarray(t.components_, dtype=np.float64)
    n_components, n_features = H.shape
    alpha_w = float(getattr(t, "alpha_W", 0.0))
    l1_ratio = float(getattr(t, "l1_ratio", 0.0))
    l1 = n_features * alpha_w * l1_ratio
    l2 = n_features * alpha_w * (1.0 - l1_ratio)
    try:
        L = np.linalg.cholesky(H @ H.T + l2 * np.eye(n_components))
    except np.linalg.LinAlgError:
        return None
    dtype = X.dtype
    Xd = X.toarray() if sp.issparse(X) else np.asarray(X)
    B = solve_triangular(L, (Xd.astype(np.float64) @ H.T - l1).T, lower=True)
    return np.array([nnls(L.T, B[:, i])[0] for i in range(B.shape[1])],
                    dtype=dtype).reshape(-1, n_components)


@contextlib.contextmanager
def nmf_exact_references():
    """Within this block NMF.transform returns the NMF operator's exact
    solution. scikit-learn's transform stops its coordinate descent at a
    tolerance measured over the whole batch, and on badly scaled columns
    that left it far from the minimum: the verification case then held
    values no correct consumer computes, and the model failed to load.
    (A class-level patch, so not for concurrent conversions.)"""
    from sklearn.decomposition import NMF
    original = NMF._fit_transform

    def _fit_transform(self, X, y=None, W=None, H=None, update_H=True):
        # The converter refuses every other beta_loss.
        if not update_H and self.beta_loss in ("frobenius", 2, 2.0):
            codes = _nmf_exact_codes(self, X)
            if codes is not None:
                return codes, self.components_, 0
        return original(self, X, y=y, W=W, H=H, update_H=update_H)

    NMF._fit_transform = _fit_transform
    try:
        yield
    finally:
        NMF._fit_transform = original


@contextlib.contextmanager
def operator_references():
    """Reference outputs as the operators define them, where scikit-learn's
    own are not reproducible: NMF solved exactly, KNNImputer's donors in
    the operator's order."""
    from ._impute import knn_imputer_references
    with nmf_exact_references(), knn_imputer_references():
        yield


def _lda(t, input_name: str, prefix: str, builder: Builder) -> str:
    attrs = [builder.tensor_attr("components", f"{prefix}_components", np.asarray(t.components_))]
    doc_prior = getattr(t, "doc_topic_prior_", None) or getattr(t, "doc_topic_prior", None)
    if doc_prior is not None:
        attrs.append(builder.attr_float("doc_topic_prior", doc_prior))
    word_prior = getattr(t, "topic_word_prior_", None) or getattr(t, "topic_word_prior", None)
    if word_prior is not None:
        attrs.append(builder.attr_float("topic_word_prior", word_prior))
    # transform() iterates with the estimator's own settings, not fixed ones.
    attrs.append(_attr("max_doc_update_iter", i=int(t.max_doc_update_iter)))
    attrs.append(builder.attr_float("mean_change_tol", t.mean_change_tol))
    attrs.append(_attr("digamma", s="scikit-learn"))     # its Cython psi
    out = builder.unique_name(f"{prefix}_lda")
    return _feature_node("LatentDirichletAllocation", input_name, out, attrs, builder,
                         output_type=out_type(t.components_.shape[0]))
