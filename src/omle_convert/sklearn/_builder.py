"""Builder: accumulates nodes, constants, and namespace imports."""

from __future__ import annotations

from contextlib import contextmanager

import numpy as np

import omle

from .._common import SourceStamps, _inline_threshold, public_class


def step_paths(model, prefix: str = "", into: "dict | None" = None) -> dict:
    """{id(step): its path} for every step of a fitted Pipeline,
    ColumnTransformer or FeatureUnion, nested ones too, as scikit-learn joins
    them ("preprocessor__num__imputer")."""
    into = {} if into is None else into
    name = type(model).__name__
    members = (getattr(model, "steps", None) if name == "Pipeline"
               else [(n, t) for n, t, _ in getattr(model, "transformers_", [])] if name == "ColumnTransformer"
               else getattr(model, "transformer_list", None) if name == "FeatureUnion" else None)
    for step_name, step in members or []:
        if step is None or isinstance(step, str):
            continue
        path = f"{prefix}__{step_name}" if prefix else step_name
        from ._more import unwrap
        # The converter is handed a search's best estimator, not the search.
        for est in (step, unwrap(step)):
            into.setdefault(id(est), path)
        step_paths(unwrap(step), path, into)
    return into


class Builder(SourceStamps):
    """Accumulates nodes, constants, and namespace imports for an OMLE model."""

    def __init__(self) -> None:
        self.nodes: list[omle.Node] = []
        self.tensor_entries: list[omle.TensorEntry] = []
        self._used_names: set[str] = set()
        self._used_node_names: set[str] = set()
        # Every node's name as added, however it was chosen. A node named from
        # the tensor-name pool (unique_name) was not in _used_node_names, so
        # unique_node_name could hand a later node the same name: a
        # TargetEncoder beside other columns ended with two nodes called
        # enc_target_encoder, and the model failed validation.
        self._added_node_names: set[str] = set()
        self._namespaces: set[str] = set()
        self.str_columns: set[str] = set()
        # The precision of the step being converted (format 0.6.2: a step's
        # constants carry it). FLOAT32 where scikit-learn computes the step in
        # float32 (it was given float32 data and keeps it), FLOAT64 otherwise.
        # The helpers below write floating-point constants at it unless told
        # a dtype; step_precision holds what _precision.record found, by the
        # id() of each fitted step.
        self.precision: omle.DataType = omle.DataType.FLOAT64
        self.step_precision: dict[int, omle.DataType] = {}
        # Each fitted step's name in its pipeline, by id(): scikit-learn's
        # step path, as in get_params ("preprocessor__num__imputer").
        self.step_paths: dict[int, str] = {}

    @contextmanager
    def source_step(self, estimator, converted=None):
        """Convert *estimator*, stamping its nodes with where they came from:
        the class of *converted* (what the nodes compute: a search's best
        estimator), *estimator*'s step path."""
        if estimator is None or isinstance(estimator, str):
            yield
            return
        cls = public_class(converted if converted is not None else estimator)
        # The step's package, as metadata.source_frameworks names it:
        # "sklearn", "xgboost", "lightgbm", "category_encoders".
        with self.source(cls.split(".", 1)[0], cls, self.step_paths.get(id(estimator), "")):
            yield

    @contextmanager
    def at_precision_of(self, estimator):
        """Convert *estimator* at the precision scikit-learn computes it in."""
        from ._precision import precision_of
        saved = self.precision
        self.precision = precision_of(estimator, self.step_precision)
        try:
            yield self.precision
        finally:
            self.precision = saved

    def attr_float(self, name: str, value: float) -> omle.Attribute:
        """A floating-point scalar attribute at the current precision."""
        if self.precision == omle.DataType.FLOAT32:
            return omle.Attribute(name=name, f32=float(np.float32(value)))
        return omle.Attribute(name=name, f64=float(value))

    def float_literal(self, value: float):
        """A floating-point expression literal at the current precision."""
        from omle import Expression, Scalar
        if self.precision == omle.DataType.FLOAT32:
            return Expression.from_literal(Scalar(float_value=float(np.float32(value))))
        return Expression.from_literal(Scalar(double_value=float(value)))

    def unique_name(self, base: str) -> str:
        """Return a tensor/data-flow name derived from *base* that has not been used yet."""
        name, i = base, 0
        while name in self._used_names:
            i += 1
            name = f"{base}_{i}"
        self._used_names.add(name)
        return name

    def unique_node_name(self, base: str) -> str:
        """Return a node label derived from *base* that has not been used yet."""
        name, i = base, 0
        while name in self._used_node_names or name in self._added_node_names:
            i += 1
            name = f"{base}_{i}"
        self._used_node_names.add(name)
        return name

    def rename_node(self, node: omle.Node, base: str) -> str:
        """Give an added node a unique name derived from *base*. Its old name is
        freed first, so a node may keep the name it already has."""
        self._added_node_names.discard(node.name)
        node.name = self.unique_node_name(base)
        self._added_node_names.add(node.name)
        return node.name

    def add_tensor(self, base_name: str, data: np.ndarray,
                   dtype: "omle.DataType | None" = None) -> str:
        """Store a floating-point constant tensor, at *dtype* or the current
        precision, and return its unique name."""
        dtype = self.precision if dtype is None else dtype
        name = self.unique_name(base_name)
        flat = data.ravel()
        shape = list(data.shape) if data.ndim > 1 else [len(flat)]
        f32 = dtype == omle.DataType.FLOAT32
        self.tensor_entries.append(omle.TensorEntry(
            id=name,
            dense=omle.Tensor(
                name=name,
                type=omle.TensorType(dtype=dtype, shape=shape),
                **({"float32_data": flat.astype(np.float32).tolist()} if f32
                   else {"float64_data": flat.astype(np.float64).tolist()}),
            )
        ))
        return name

    def add_int_tensor(self, base_name: str, data: np.ndarray) -> str:
        """Store an int64 constant tensor and return its unique name."""
        name = self.unique_name(base_name)
        self.tensor_entries.append(omle.TensorEntry(
            id=name,
            dense=omle.Tensor(
                name=name,
                type=omle.TensorType(
                    dtype=omle.DataType.INT64,
                    shape=list(data.shape) if data.ndim > 1 else [len(data)],
                ),
                int64_data=data.ravel().astype(np.int64).tolist(),
            )
        ))
        return name

    def add_string_tensor(self, base_name: str, strings: list[str]) -> str:
        """Store a STRING constant tensor and return its unique name."""
        name = self.unique_name(base_name)
        self.tensor_entries.append(omle.TensorEntry(
            id=name,
            dense=omle.Tensor(
                name=name,
                type=omle.TensorType(
                    dtype=omle.DataType.STRING,
                    shape=[len(strings)],
                ),
                string_data=list(strings),
            )
        ))
        return name

    def add_sparse_tensor(self, base_name: str, X) -> str:
        """Store a float64 sparse CSR constant and return its unique name.

        Falls back to ``add_tensor`` when scipy is not available.
        """
        try:
            import scipy.sparse as sp
        except ImportError:
            return self.add_tensor(base_name, np.asarray(X, dtype=np.float64))
        csr = sp.csr_matrix(X, dtype=np.float64)
        name = self.unique_name(base_name)
        self.tensor_entries.append(omle.TensorEntry(
            id=name,
            sparse=omle.SparseTensor(
                name=name,
                # The spec requires the [N, D] shape: D is not in the CSR arrays.
                type=omle.TensorType(dtype=omle.DataType.FLOAT64, shape=list(csr.shape)),
                csr=omle.CSRMatrix(
                    indices=csr.indices.tolist(),
                    indptr=csr.indptr.tolist(),
                    float64_data=csr.data.tolist(),
                ),
            )
        ))
        return name

    def body_tensor_value(
        self,
        base_name: str,
        data: np.ndarray,
        dtype: "omle.DataType | None" = None,
    ) -> omle.TensorValue:
        """TensorValue for model-body parameter, following OMLE_INLINE_TENSOR_LIMIT,
        at *dtype* or the current precision.

        Small tensors (≤ threshold) are stored inline; large ones go to
        tensor_entries and are referenced via TensorRef.
        """
        dtype = self.precision if dtype is None else dtype
        flat  = data.ravel()
        n     = len(flat)
        shape = list(data.shape) if data.ndim > 1 else [n]
        ttype = omle.TensorType(dtype=dtype, shape=shape)
        if n <= _inline_threshold():
            if dtype == omle.DataType.FLOAT32:
                t = omle.Tensor(type=ttype, float32_data=flat.astype(np.float32).tolist())
            else:
                t = omle.Tensor(type=ttype, float64_data=flat.astype(np.float64).tolist())
            return omle.TensorValue(tensor=t)
        # A FLOAT32 tensor stays FLOAT32: its width is part of the model (a
        # tree's float32 thresholds tell the runtime to compare in float32).
        name = self.add_tensor(base_name, data, dtype=dtype)
        return omle.TensorValue(tensor_ref=omle.TensorRef(id=name))

    def tensor_attr(self, attr_name: str, base_name: str, data: np.ndarray) -> omle.Attribute:
        """Floating-point Attribute at the current precision: inline if ≤
        threshold elements, tensor_ref otherwise."""
        flat = data.ravel()
        shape = list(data.shape) if data.ndim > 1 else [len(flat)]
        if flat.size <= _inline_threshold():
            f32 = self.precision == omle.DataType.FLOAT32
            return omle.Attribute(name=attr_name, tensor=omle.Tensor(
                name=attr_name,
                type=omle.TensorType(dtype=self.precision, shape=shape),
                **({"float32_data": flat.astype(np.float32).tolist()} if f32
                   else {"float64_data": flat.astype(np.float64).tolist()}),
            ))
        name = self.add_tensor(base_name, data)
        return omle.Attribute(name=attr_name, tensor_ref=omle.TensorRef(id=name))

    def int_tensor_attr(self, attr_name: str, base_name: str, data: np.ndarray) -> omle.Attribute:
        """INT64 Attribute: inline if ≤ threshold elements, tensor_ref otherwise."""
        arr = data.ravel().astype(np.int64)
        shape = list(data.shape) if data.ndim > 1 else [len(arr)]
        if arr.size <= _inline_threshold():
            return omle.Attribute(name=attr_name, tensor=omle.Tensor(
                name=attr_name,
                type=omle.TensorType(dtype=omle.DataType.INT64, shape=shape),
                int64_data=arr.tolist(),
            ))
        name = self.add_int_tensor(base_name, data)
        return omle.Attribute(name=attr_name, tensor_ref=omle.TensorRef(id=name))

    def string_tensor_attr(self, attr_name: str, base_name: str, strings: list[str]) -> omle.Attribute:
        """STRING Attribute: inline if ≤ threshold elements, tensor_ref otherwise."""
        if len(strings) <= _inline_threshold():
            return omle.Attribute(name=attr_name, tensor=omle.Tensor(
                name=attr_name,
                type=omle.TensorType(dtype=omle.DataType.STRING, shape=[len(strings)]),
                string_data=list(strings),
            ))
        name = self.add_string_tensor(base_name, strings)
        return omle.Attribute(name=attr_name, tensor_ref=omle.TensorRef(id=name))

    def add_node(self, node: omle.Node) -> None:
        self.stamp(node)
        self._namespaces.add(node.domain)
        self._added_node_names.add(node.name)
        self.nodes.append(node)

    def namespace_imports(self) -> list[omle.NamespaceImport]:
        from .._common import _namespace_version
        return [omle.NamespaceImport(namespace=ns, version=_namespace_version(ns))
                for ns in sorted(self._namespaces) if ns]


def _node_inputs(input_name) -> list[omle.NodeInput]:
    """Return NodeInput list for *input_name* (str or list[str])."""
    if isinstance(input_name, list):
        return [omle.NodeInput(name=n) for n in input_name]
    return [omle.NodeInput(name=input_name)]


def out_type(n_cols: int,
             dtype: omle.DataType = omle.DataType.FLOAT64) -> omle.TensorType:
    """Return a TensorType for a 2-D output with dynamic batch dimension."""
    return omle.TensorType(dtype=dtype, shape=[-1, n_cols])


def sklearn_at_least(major: int, minor: int) -> bool:
    """Whether the installed scikit-learn, the one that fitted the model being
    converted, is major.minor or later: for behaviour a release changed."""
    import sklearn

    have = tuple(int(v) for v in sklearn.__version__.split(".")[:2])
    return have >= (major, minor)
