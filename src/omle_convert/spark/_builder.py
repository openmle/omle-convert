"""Builder: accumulates nodes, tensors, and namespace imports for OMLE models."""
from __future__ import annotations

from typing import TYPE_CHECKING, List, Optional

import numpy as np

import omle

from .._common import (
    SourceStamps,
    _inline_threshold,
    make_function_imports,
    propagate_field_names,
)

if TYPE_CHECKING:
    from .._common import ConverterSchema


class Builder(SourceStamps):
    """Accumulates graph nodes and tensor entries, then assembles an OMLEModel."""

    def __init__(self) -> None:
        self.nodes: List[omle.Node] = []
        self.tensor_entries: List[omle.TensorEntry] = []
        self._used_names: set = set()
        self._namespaces: set = set()
        self.n_classes: int = 0   # set by multiclass loaders; 0 = unknown/binary
        self.n_features: int = -1  # set by estimator loaders; -1 = unknown
        # Tensors known to hold strings: string model inputs, and the string
        # columns SQLTransformer statements make (CAST parses these).
        self.string_tensors: set = set()
        # Tensors holding dates ('D') or timestamps ('T'), and the time zone
        # Spark reads timestamps in: "UTC" or "+HH:MM", None when not known
        # (session_zone names a zone the spec cannot read).
        self.temporal_tensors: dict = {}
        self.time_zone: Optional[str] = None
        self.session_zone: Optional[str] = None
        # Spark's ANSI mode: a malformed cast or a division by zero raises (a
        # row error) where it is otherwise null.
        self.ansi: bool = False
        # Input columns' Spark SQL types (simpleString), where known.
        self.column_types: dict = {}
        # The pipeline's estimator node, once loaded. Stages after it (such as
        # IndexToString) add nodes, so the estimator is no longer nodes[-1].
        self.estimator_node: Optional[omle.Node] = None
        # Every estimator node of the pipeline, in order; estimator_node is the
        # last. Their outputs are model outputs even when a later stage reads
        # them, and each has its own number of classes (est_classes, by name).
        self.estimator_nodes: List[omle.Node] = []
        self.est_classes: dict = {}
        # Nodes after an estimator that give its prediction instead of it: a
        # classifier's thresholds (_apply_thresholds). Estimator node name ->
        # those nodes, renamed with it.
        self.prediction_nodes: dict = {}
        # Outputs a node must give but the model does not: the estimator's own
        # prediction, when its thresholds replace it. Neither renamed nor a
        # model output.
        self.hidden_outputs: set = set()
        # Nodes to drop at the end when nothing reads their outputs.
        self.optional_nodes: List[omle.Node] = []
        # The pipeline's columns -> tensors, once loaded; and the columns the
        # caller asked for as the model's outputs (_select_outputs), if any.
        self.column_map = None
        self.selected: List[str] = []
        self.selected_inputs: dict = {}   # a selected model input -> its type
        # Columns built only when selected: name -> a function that builds it
        # and returns its output's name (spark/_outputs.py).
        self.lazy_columns: dict = {}
        # SQLTransformer: a computed expression without an alias -> the name
        # Spark gives its column (from_spark_live asks Spark).
        self.sql_names: dict = {}
        # Tensors Spark would tag as nominal (StringIndexer outputs): tensor name
        # → number of categories. Interaction one-hot encodes those inputs.
        self.nominal_sizes: dict = {}
        # Model inputs a loader needs besides its own input, such as a GLM's
        # offsetCol: appended to the model's inputs unless already there.
        self.extra_inputs: List[omle.InputSpec] = []
        # Spark column → the labels its values index (a StringIndexer's), so
        # a one-hot encoding of it can name its columns <outputCol>_<label>.
        self.column_labels: dict = {}
        # A classifier's prediction column -> the labels its indices stand for,
        # when a StringIndexer of the pipeline indexed its label column.
        self.prediction_labels: dict = {}
        # A matrix input the raw columns form (see _matrix_input_name): its
        # name → the columns it holds, in order, for the stages that need a
        # width or a name for each column.
        self.matrix_inputs: dict = {}

    def unique_name(self, base: str) -> str:
        name, i = base, 0
        while name in self._used_names:
            i += 1
            name = f"{base}_{i}"
        self._used_names.add(name)
        return name

    def add_input(self, spec: omle.InputSpec) -> None:
        if all(i.name != spec.name for i in self.extra_inputs):
            self.extra_inputs.append(spec)

    def require_namespace(self, ns: str) -> None:
        self._namespaces.add(ns)

    def add_tensor(self, base_name: str, data: np.ndarray) -> str:
        name = self.unique_name(base_name)
        self.tensor_entries.append(omle.TensorEntry(
            id=name,
            dense=omle.Tensor(
                name=name,
                type=omle.TensorType(dtype=omle.DataType.FLOAT64, shape=list(data.shape)),
                float64_data=data.ravel().tolist(),
            ),
        ))
        return name

    def add_tensor_2d(self, base_name: str, rows: int, cols: int, data: np.ndarray) -> str:
        name = self.unique_name(base_name)
        self.tensor_entries.append(omle.TensorEntry(
            id=name,
            dense=omle.Tensor(
                name=name,
                type=omle.TensorType(dtype=omle.DataType.FLOAT64, shape=[rows, cols]),
                float64_data=data.ravel().tolist(),
            ),
        ))
        return name

    def add_string_tensor(self, base_name: str, strings: List[str]) -> str:
        name = self.unique_name(base_name)
        self.tensor_entries.append(omle.TensorEntry(
            id=name,
            dense=omle.Tensor(
                name=name,
                type=omle.TensorType(dtype=omle.DataType.STRING),
                string_data=strings,
            ),
        ))
        return name

    def add_int_tensor(self, base_name: str, data: np.ndarray) -> str:
        name = self.unique_name(base_name)
        self.tensor_entries.append(omle.TensorEntry(
            id=name,
            dense=omle.Tensor(
                name=name,
                # The array's own shape: [len(data)] gave a matrix its row
                # count alone, so the runtime read the wrong number of values.
                type=omle.TensorType(dtype=omle.DataType.INT64,
                                     shape=list(data.shape) if data.ndim > 1 else [data.size]),
                int64_data=data.ravel().astype(np.int64).tolist(),
            ),
        ))
        return name

    def add_node(self, node: omle.Node) -> None:
        self.stamp(node)
        self.nodes.append(node)

    @staticmethod
    def attr_f(name: str, v: float) -> omle.Attribute:
        return omle.Attribute(name=name, f64=float(v))

    @staticmethod
    def attr_i(name: str, v: int) -> omle.Attribute:
        return omle.Attribute(name=name, i=int(v))

    @staticmethod
    def attr_s(name: str, v: str) -> omle.Attribute:
        return omle.Attribute(name=name, s=str(v))

    @staticmethod
    def attr_b(name: str, v: bool) -> omle.Attribute:
        return omle.Attribute(name=name, b=bool(v))

    @staticmethod
    def attr_fs(name: str, vs: List[float]) -> omle.Attribute:
        return omle.Attribute(name=name, float64s=[float(v) for v in vs])

    @staticmethod
    def attr_is(name: str, vs: List[int]) -> omle.Attribute:
        return omle.Attribute(name=name, ints=[int(v) for v in vs])

    @staticmethod
    def attr_ss(name: str, vs: List[str]) -> omle.Attribute:
        return omle.Attribute(name=name, strings=list(vs))

    @staticmethod
    def attr_tensor(name: str, tensor_id: str) -> omle.Attribute:
        return omle.Attribute(name=name, tensor_ref=omle.TensorRef(id=tensor_id))

    def body_tensor_value(
        self,
        base_name: str,
        data: np.ndarray,
        dtype: omle.DataType = omle.DataType.FLOAT64,
    ) -> omle.TensorValue:
        """TensorValue for model-body parameter, following OMLE_INLINE_TENSOR_LIMIT."""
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
        name = self.add_tensor(base_name, data.astype(np.float64))
        return omle.TensorValue(tensor_ref=omle.TensorRef(id=name))

    def tensor_attr(self, attr_name: str, base_name: str, data: np.ndarray) -> omle.Attribute:
        """FLOAT64 Attribute: inline tensor if ≤ threshold elements, tensor_ref otherwise."""
        flat = data.ravel()
        shape = list(data.shape) if data.ndim > 1 else [len(flat)]
        if flat.size <= _inline_threshold():
            return omle.Attribute(name=attr_name, tensor=omle.Tensor(
                name=attr_name,
                type=omle.TensorType(dtype=omle.DataType.FLOAT64, shape=shape),
                float64_data=flat.tolist(),
            ))
        name = self.add_tensor(base_name, data)
        return omle.Attribute(name=attr_name, tensor_ref=omle.TensorRef(id=name))

    def int_tensor_attr(self, attr_name: str, base_name: str, data: np.ndarray) -> omle.Attribute:
        """INT64 Attribute: inline tensor if ≤ threshold elements, tensor_ref otherwise."""
        arr = data.ravel().astype(np.int64)
        # Keep a matrix's shape (PolynomialFeatures' powers are [n_terms,
        # n_features]); flattening it made the runtime read one long row.
        shape = list(data.shape) if data.ndim > 1 else [len(arr)]
        if arr.size <= _inline_threshold():
            return omle.Attribute(name=attr_name, tensor=omle.Tensor(
                name=attr_name,
                type=omle.TensorType(dtype=omle.DataType.INT64, shape=shape),
                int64_data=arr.tolist(),
            ))
        name = self.add_int_tensor(base_name, data)
        return omle.Attribute(name=attr_name, tensor_ref=omle.TensorRef(id=name))

    def string_tensor_attr(self, attr_name: str, base_name: str, strings: List[str]) -> omle.Attribute:
        """STRING Attribute: inline tensor if ≤ threshold elements, tensor_ref otherwise."""
        if len(strings) <= _inline_threshold():
            return omle.Attribute(name=attr_name, tensor=omle.Tensor(
                name=attr_name,
                type=omle.TensorType(dtype=omle.DataType.STRING, shape=[len(strings)]),
                string_data=list(strings),
            ))
        name = self.add_string_tensor(base_name, strings)
        return omle.Attribute(name=attr_name, tensor_ref=omle.TensorRef(id=name))

    def build_model(
        self,
        inputs: List[omle.InputSpec] | None = None,
        outputs: List[omle.OutputSpec] | None = None,
        model_name: str = "",
        version: str = "",
        timestamp: str = "",
        copyright: str = "",
        schema: "ConverterSchema | None" = None,
        framework_version: str = "",
    ) -> omle.OMLEModel:
        from .._common import (
            _namespace_version,
            attach_schema,
            make_metadata,
            read_columns_by_field,
        )
        operator_imports = [
            omle.NamespaceImport(namespace=ns, version=_namespace_version(ns))
            for ns in sorted(self._namespaces)
        ]
        inputs = list(inputs or [])
        inputs += [i for i in self.extra_inputs if all(j.name != i.name for j in inputs)]
        for node in self.nodes:
            _unrole_variadic_outputs(node)
        # A Spark Imputer stays a node: its outputCols are columns of its own,
        # read by field.
        return read_columns_by_field(propagate_field_names(attach_schema(omle.OMLEModel(
            metadata=make_metadata("spark", framework_version, model_name, version=version, timestamp=timestamp, copyright=copyright),
            operator_imports=operator_imports,
            function_imports=make_function_imports(self.nodes),
            inputs=inputs,
            outputs=outputs or [],
            nodes=list(self.nodes),
            tensor_entries=list(self.tensor_entries),
        ), schema)))


def _unrole_variadic_outputs(node: omle.Node) -> None:
    """Clear TRANSFORMED_VALUE on a node's outputs when more than one carries it.

    A multi-column stage (Imputer, StringIndexer or OneHotEncoder with
    inputCols, Binarizer, Bucketizer...) becomes one node with an output per
    column, and the loaders tag each TRANSFORMED_VALUE. Validation rule 9.5
    allows one output per role without a binding, so such a node would not
    validate. Nothing tells the columns apart but their names, which is what an
    unspecified role means, so the role is dropped here, at assembly.

    Not earlier: while the graph is built, the role is how the reader decides a
    model is transformer-only and which outputs to declare. Those are computed
    before build_model runs, so the model's OutputSpecs keep TRANSFORMED_VALUE
    (rule 9.5 is node-level; nothing limits roles among a model's outputs).
    """
    tagged = [o for o in node.outputs
              if o.role == omle.OutputRole.TRANSFORMED_VALUE and o.binding is None]
    if len(tagged) > 1:
        for o in tagged:
            o.role = omle.OutputRole.OUTPUT_ROLE_UNSPECIFIED


def feature_node(
    op: str,
    input_name: str,
    output_name: str,
    attrs: List[omle.Attribute],
    builder: Builder,
    field_names: List[str] = None,
    output_type: "omle.TensorType | None" = None,
    node_name: str = "",
) -> str:
    builder.require_namespace("omle.feature")
    builder.add_node(omle.Node(
        name=node_name or output_name,
        domain="omle.feature",
        op=op,
        inputs=[omle.NodeInput(name=input_name)],
        outputs=[omle.NodeOutput(
            name=output_name,
            role=omle.OutputRole.TRANSFORMED_VALUE,
            field_names=field_names or [],
            type=output_type,
        )],
        attributes=attrs,
    ))
    return output_name


def core_node(
    op: str,
    input_names: List[str],
    output_name: str,
    attrs: List[omle.Attribute],
    builder: Builder,
    field_names: List[str] = None,
    output_type: "omle.TensorType | None" = None,
    node_name: str = "",
) -> str:
    builder.require_namespace("omle.core")
    builder.add_node(omle.Node(
        name=node_name or output_name,
        domain="omle.core",
        op=op,
        inputs=[omle.NodeInput(name=n) for n in input_names],
        outputs=[omle.NodeOutput(
            name=output_name,
            role=omle.OutputRole.TRANSFORMED_VALUE,
            field_names=field_names or [],
            type=output_type,
        )],
        attributes=attrs,
    ))
    return output_name


class ColumnMap(dict):
    """Spark column → the tensor holding it, for a pipeline being loaded.

    A stage with several inputCols becomes one node with one output, a
    [n, width] tensor whose field_names name its columns; each of its Spark
    output columns is then a slot of that tensor (several, for a vector such
    as a one-hot encoding). A stage reading all of them in order reads the
    tensor itself (tensors, runs). One reading a column on its own gets it
    through a TakeSlots made the first time it is asked for (get, []), named
    after the column.
    """

    def __init__(self, builder: Builder, items=()) -> None:
        super().__init__(items)
        self._builder = builder
        # column → (tensor, slot indices, columns of that tensor in order, vector?)
        self.slots: dict = {}
        self._nominal: dict = {}     # column → category count (StringIndexer)

    def add_columns(self, cols: List[str], tensor: str, widths: List[int] | None = None,
                    nominal: List[int] | None = None) -> None:
        """Record cols as the slots of tensor, in order; widths for vector columns."""
        group = tuple(cols)
        start = 0
        for i, col in enumerate(cols):
            w = widths[i] if widths else 1
            super().pop(col, None)
            self.slots[col] = (tensor, list(range(start, start + w)), group, widths is not None)
            if nominal is not None:
                self._nominal[col] = nominal[i]
            start += w

    def __setitem__(self, col, tensor) -> None:
        self.slots.pop(col, None)
        super().__setitem__(col, tensor)

    def __contains__(self, col) -> bool:
        return super().__contains__(col) or col in self.slots

    def __getitem__(self, col):
        if not super().__contains__(col) and col in self.slots:
            return self._take(col)
        return super().__getitem__(col)

    def get(self, col, default=None):
        return self[col] if col in self else default

    def tensors(self, cols: List[str]) -> List[str]:
        """What a multi-column encoder reads for cols: the tensor itself when
        cols are all its columns in order, else one tensor per column.

        All or nothing, because the runtimes read each input of a per-column
        encoder as a single column."""
        slots = [self.slots.get(c) for c in cols]
        if slots and all(s is not None for s in slots) and slots[0][2] == tuple(cols):
            return [slots[0][0]]
        return [self.get(c, c) for c in cols]

    def runs(self, cols: List[str]) -> List[tuple]:
        """(columns, tensor) in order: every complete run of one tensor's columns
        as that tensor, each other column on its own. For a Concat."""
        out, i = [], 0
        while i < len(cols):
            slot = self.slots.get(cols[i])
            if slot is not None and tuple(cols[i:i + len(slot[2])]) == slot[2]:
                out.append((list(slot[2]), slot[0]))
                i += len(slot[2])
            else:
                out.append(([cols[i]], self.get(cols[i], cols[i])))
                i += 1
        return out

    def carry_slots(self, other: "ColumnMap") -> None:
        """Keep other's slot columns that this mapping has not redefined."""
        for col, slot in other.slots.items():
            if not super().__contains__(col):
                self.slots.setdefault(col, slot)
                if col in other._nominal:
                    self._nominal.setdefault(col, other._nominal[col])

    def _take(self, col):
        tensor, indices, _, vector = self.slots[col]
        b = self._builder
        src = next((o for nd in b.nodes for o in nd.outputs if o.name == tensor), None)
        names = (src.field_names or []) if src is not None else []
        name = b.unique_name(col)
        core_node("TakeSlots", [tensor], name, [b.attr_is("indices", indices)], b,
                  field_names=[names[i] for i in indices] if vector and names else None,
                  output_type=omle.TensorType(dtype=omle.DataType.FLOAT64,
                                              shape=[-1, len(indices)] if vector else [-1]))
        if col in self._nominal:
            b.nominal_sizes[name] = self._nominal[col]
        super().__setitem__(col, name)
        return name
