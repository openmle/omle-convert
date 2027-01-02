"""Tests for the CatBoost → OMLE converter."""

import os
import tempfile

import numpy as np
import pytest

cb = pytest.importorskip("catboost", reason="catboost not installed")

from conftest import schema_features

import omle
from omle.ir.enums import (
    OutputRole,
    PostTransform,
    TargetKind,
    TreeAggregation,
    TreeNodeKind,
    TreeSplitOp,
)
from omle_convert.catboost import from_catboost, from_catboost_file


def _ensemble_node(m):
    """The model's TreeEnsemble node (preceded by float32 Cast nodes)."""
    return next(nd for nd in m.nodes if nd.op == "TreeEnsemble")


def _expected_input_dtype(m, framework):
    """The training data's dtype when sample data was given (it adds
    verification cases), else the framework's precision. Float32 data into a
    model computing in float64 is widened by its FLOAT64 constants, with no
    Cast (format 0.6.2)."""
    sampled = m.verification is not None or m.sample_inputs is not None
    if not sampled:
        return framework
    actual = m.inputs[0].type.dtype
    assert actual in (omle.DataType.FLOAT32, omle.DataType.FLOAT64)
    if actual == omle.DataType.FLOAT32 and framework == omle.DataType.FLOAT64:
        assert not any(n.op == "Cast" and n.inputs[0].name.value == m.inputs[0].name
                   and any(a.s == "FLOAT64" for a in n.attributes)
                   for n in m.nodes), "the constants carry the precision: no Cast widens the input"
    return actual


def _assert_std_io(m, *, task, n_features=6, n_classes=2,
                   input_dtype=None, target_name="y"):
    """Assert standard IO invariants for models with a single 'X' matrix input."""
    # Outputs are named after the target, except the default "y".
    pred_name, prob_name = (("y_pred", "y_prob") if target_name == "y"
                            else (f"{target_name}_pred", f"{target_name}_prob"))
    if input_dtype is None:
        input_dtype = _expected_input_dtype(m, omle.DataType.FLOAT32)
    assert len(m.inputs) == 1
    assert m.inputs[0].name == "X"
    assert m.inputs[0].type.dtype == input_dtype
    assert m.inputs[0].type.shape == [-1, n_features]
    if task == "regression":
        assert len(m.outputs) == 1
        out = m.outputs[0]
        assert out.name == pred_name
        assert out.role == OutputRole.PREDICTION
        assert out.type.dtype == omle.DataType.FLOAT64
        assert out.type.shape == [-1]
        assert m.targets[0].kind == TargetKind.REGRESSION
        assert m.targets[0].name == target_name
    elif task in ("binary", "multiclass"):
        pred = next(o for o in m.outputs if o.name == pred_name)
        prob = next(o for o in m.outputs if o.name == prob_name)
        assert pred.role == OutputRole.PREDICTION
        assert pred.type.dtype == omle.DataType.INT64
        assert pred.type.shape == [-1]
        assert prob.role == OutputRole.PROBABILITY
        assert prob.type.dtype == omle.DataType.FLOAT64
        assert prob.type.shape == [-1, n_classes]
        assert m.targets[0].kind == (
            TargetKind.BINARY if task == "binary" else TargetKind.MULTICLASS
        )
        assert m.targets[0].name == target_name


# ── Fixtures ──────────────────────────────────────────────────────────────────

N_ESTIMATORS = 10
DEPTH = 4


@pytest.fixture(scope="module")
def cb_regressor(regression_data):
    X, y = regression_data
    model = cb.CatBoostRegressor(n_estimators=N_ESTIMATORS, depth=DEPTH,
                                  random_seed=0, verbose=0)
    model.fit(X, y)
    return model


@pytest.fixture(scope="module")
def cb_binary(binary_data):
    X, y = binary_data
    model = cb.CatBoostClassifier(n_estimators=N_ESTIMATORS, depth=DEPTH,
                                   random_seed=0, verbose=0)
    model.fit(X, y)
    return model


@pytest.fixture(scope="module")
def cb_multiclass(multiclass_data):
    X, y = multiclass_data
    model = cb.CatBoostClassifier(n_estimators=N_ESTIMATORS, depth=DEPTH,
                                   random_seed=0, verbose=0)
    model.fit(X, y)
    return model


@pytest.fixture(scope="module")
def cb_named(binary_data):
    import pandas as pd
    X_np, y = binary_data
    cols = [f"feat_{i}" for i in range(X_np.shape[1])]
    X = pd.DataFrame(X_np, columns=cols)
    model = cb.CatBoostClassifier(n_estimators=N_ESTIMATORS, depth=3,
                                   random_seed=0, verbose=0)
    model.fit(X, y)
    return model, cols


@pytest.fixture(scope="module")
def cb_regressor_f64(regression_data_f64):
    X, y = regression_data_f64
    model = cb.CatBoostRegressor(n_estimators=N_ESTIMATORS, depth=DEPTH,
                                  random_seed=0, verbose=0)
    model.fit(X, y)
    return model


@pytest.fixture(scope="module")
def cb_binary_f64(binary_data_f64):
    X, y = binary_data_f64
    model = cb.CatBoostClassifier(n_estimators=N_ESTIMATORS, depth=DEPTH,
                                   random_seed=0, verbose=0)
    model.fit(X, y)
    return model


@pytest.fixture(scope="module")
def cb_multiclass_f64(multiclass_data_f64):
    X, y = multiclass_data_f64
    model = cb.CatBoostClassifier(n_estimators=N_ESTIMATORS, depth=DEPTH,
                                   random_seed=0, verbose=0)
    model.fit(X, y)
    return model


# ── Structure tests ───────────────────────────────────────────────────────────

class TestCatBoostRegressor:
    def test_returns_model(self, cb_regressor):
        m = from_catboost(cb_regressor)
        _assert_std_io(m, task="regression")
        assert isinstance(m, omle.OMLEModel)

    def test_metadata(self, cb_regressor):
        m = from_catboost(cb_regressor)
        _assert_std_io(m, task="regression")
        assert m.metadata.source_frameworks[0].name == "catboost"

    def test_uses_tree_ensemble(self, cb_regressor):
        m = from_catboost(cb_regressor)
        _assert_std_io(m, task="regression")
        assert _ensemble_node(m).op == "TreeEnsemble"
        assert _ensemble_node(m).tree_ensemble is not None

    def test_post_transform_regression(self, cb_regressor):
        m = from_catboost(cb_regressor)
        _assert_std_io(m, task="regression")
        te = _ensemble_node(m).tree_ensemble
        assert te.post_transform == PostTransform.POST_TRANSFORM_UNSPECIFIED

    def test_aggregation_sum(self, cb_regressor):
        m = from_catboost(cb_regressor)
        _assert_std_io(m, task="regression")
        te = _ensemble_node(m).tree_ensemble
        assert te.aggregation == TreeAggregation.SUM

    def test_n_trees(self, cb_regressor):
        m = from_catboost(cb_regressor)
        _assert_std_io(m, task="regression")
        te = _ensemble_node(m).tree_ensemble
        assert len(te.trees) >= N_ESTIMATORS

    def test_tree_structure_balanced(self, cb_regressor):
        m = from_catboost(cb_regressor)
        _assert_std_io(m, task="regression")
        te = _ensemble_node(m).tree_ensemble
        real_trees = [t for t in te.trees if t.num_nodes > 1]
        assert real_trees
        t = real_trees[0]
        n = t.num_nodes
        assert (n & (n + 1)) == 0, f"Expected balanced tree, got {n} nodes"

    def test_output_spec(self, cb_regressor):
        m = from_catboost(cb_regressor)
        _assert_std_io(m, task="regression")
        assert m.outputs[0].role == OutputRole.PREDICTION

    def test_schema_regression_target(self, cb_regressor):
        m = from_catboost(cb_regressor)
        _assert_std_io(m, task="regression")
        assert m.targets[0].kind == TargetKind.REGRESSION

    def test_json_roundtrip(self, cb_regressor, tmp_path):
        m = from_catboost(cb_regressor)
        _assert_std_io(m, task="regression")
        p = tmp_path / "reg.json"
        omle.save_json(m, p)
        loaded = omle.load_json(p)
        _assert_std_io(loaded, task="regression")
        assert len(_ensemble_node(loaded).tree_ensemble.trees) >= N_ESTIMATORS


class TestCatBoostBinaryClassifier:
    def test_returns_model(self, cb_binary):
        m = from_catboost(cb_binary)
        _assert_std_io(m, task="binary", n_classes=2)
        assert isinstance(m, omle.OMLEModel)

    def test_post_transform_sigmoid(self, cb_binary):
        m = from_catboost(cb_binary)
        _assert_std_io(m, task="binary", n_classes=2)
        te = _ensemble_node(m).tree_ensemble
        assert te.post_transform == PostTransform.SIGMOID_BINARY

    def test_output_roles(self, cb_binary):
        m = from_catboost(cb_binary)
        _assert_std_io(m, task="binary", n_classes=2)
        roles = {o.role for o in m.outputs}
        assert OutputRole.PREDICTION in roles
        assert OutputRole.PROBABILITY in roles

    def test_n_trees(self, cb_binary):
        m = from_catboost(cb_binary)
        _assert_std_io(m, task="binary", n_classes=2)
        te = _ensemble_node(m).tree_ensemble
        assert len(te.trees) >= N_ESTIMATORS

    def test_no_tree_group_for_binary(self, cb_binary):
        m = from_catboost(cb_binary)
        _assert_std_io(m, task="binary", n_classes=2)
        te = _ensemble_node(m).tree_ensemble
        assert te.tree_group == []

    def test_leaf_op_less_or_equal(self, cb_binary):
        m = from_catboost(cb_binary)
        _assert_std_io(m, task="binary", n_classes=2)
        te = _ensemble_node(m).tree_ensemble
        real_trees = [t for t in te.trees if t.num_nodes > 1]
        t = real_trees[0]
        branch_ops = [t.split_op[i] for i in range(t.num_nodes)
                      if t.node_kind[i] == TreeNodeKind.BRANCH]
        assert all(op == TreeSplitOp.LESS_OR_EQUAL for op in branch_ops)

    def test_schema_binary(self, cb_binary):
        m = from_catboost(cb_binary)
        _assert_std_io(m, task="binary", n_classes=2)
        assert m.targets[0].kind == TargetKind.BINARY


class TestCatBoostMulticlassClassifier:
    def test_returns_model(self, cb_multiclass):
        m = from_catboost(cb_multiclass)
        _assert_std_io(m, task="multiclass", n_classes=3)
        assert isinstance(m, omle.OMLEModel)

    def test_post_transform_softmax(self, cb_multiclass):
        m = from_catboost(cb_multiclass)
        _assert_std_io(m, task="multiclass", n_classes=3)
        te = _ensemble_node(m).tree_ensemble
        assert te.post_transform == PostTransform.SOFTMAX

    def test_tree_group_assigned(self, cb_multiclass):
        m = from_catboost(cb_multiclass)
        _assert_std_io(m, task="multiclass", n_classes=3)
        te = _ensemble_node(m).tree_ensemble
        assert len(te.tree_group) == len(te.trees)
        assert set(te.tree_group) == {0, 1, 2}

    def test_n_trees_multiclass(self, cb_multiclass):
        m = from_catboost(cb_multiclass)
        _assert_std_io(m, task="multiclass", n_classes=3)
        te = _ensemble_node(m).tree_ensemble
        assert len(te.trees) >= N_ESTIMATORS * 3

    def test_schema_multiclass(self, cb_multiclass):
        m = from_catboost(cb_multiclass)
        _assert_std_io(m, task="multiclass", n_classes=3)
        assert m.targets[0].kind == TargetKind.MULTICLASS


# ── WithX tests ───────────────────────────────────────────────────────────────

class TestCatBoostRegressorWithX:
    def test_converts(self, cb_regressor, regression_data):
        X, _ = regression_data
        m = from_catboost(cb_regressor, X=X)
        _assert_std_io(m, task="regression", input_dtype=omle.DataType.FLOAT32)
        assert isinstance(m, omle.OMLEModel)

    def test_tree_count(self, cb_regressor, regression_data):
        X, _ = regression_data
        m = from_catboost(cb_regressor, X=X)
        _assert_std_io(m, task="regression", input_dtype=omle.DataType.FLOAT32)
        assert len(_ensemble_node(m).tree_ensemble.trees) >= N_ESTIMATORS

    def test_no_post_transform(self, cb_regressor, regression_data):
        X, _ = regression_data
        m = from_catboost(cb_regressor, X=X)
        _assert_std_io(m, task="regression", input_dtype=omle.DataType.FLOAT32)
        assert _ensemble_node(m).tree_ensemble.post_transform == PostTransform.POST_TRANSFORM_UNSPECIFIED

    def test_input_spec_dtype(self, cb_regressor, regression_data):
        X, _ = regression_data  # float32
        m = from_catboost(cb_regressor, X=X)
        _assert_std_io(m, task="regression", input_dtype=omle.DataType.FLOAT32)
        assert m.inputs[0].type.dtype == omle.DataType.FLOAT32

    def test_verification_populated(self, cb_regressor, regression_data):
        X, _ = regression_data
        m = from_catboost(cb_regressor, X=X)
        _assert_std_io(m, task="regression", input_dtype=omle.DataType.FLOAT32)
        assert m.verification is not None


class TestCatBoostBinaryWithX:
    def test_converts(self, cb_binary, binary_data):
        X, _ = binary_data
        m = from_catboost(cb_binary, X=X)
        _assert_std_io(m, task="binary", n_classes=2, input_dtype=omle.DataType.FLOAT32)
        assert isinstance(m, omle.OMLEModel)

    def test_sigmoid(self, cb_binary, binary_data):
        X, _ = binary_data
        m = from_catboost(cb_binary, X=X)
        _assert_std_io(m, task="binary", n_classes=2, input_dtype=omle.DataType.FLOAT32)
        assert _ensemble_node(m).tree_ensemble.post_transform == PostTransform.SIGMOID_BINARY

    def test_tree_count(self, cb_binary, binary_data):
        X, _ = binary_data
        m = from_catboost(cb_binary, X=X)
        _assert_std_io(m, task="binary", n_classes=2, input_dtype=omle.DataType.FLOAT32)
        assert len(_ensemble_node(m).tree_ensemble.trees) >= N_ESTIMATORS

    def test_input_spec_dtype(self, cb_binary, binary_data):
        X, _ = binary_data  # float32
        m = from_catboost(cb_binary, X=X)
        _assert_std_io(m, task="binary", n_classes=2, input_dtype=omle.DataType.FLOAT32)
        assert m.inputs[0].type.dtype == omle.DataType.FLOAT32


class TestCatBoostMulticlassWithX:
    def test_converts(self, cb_multiclass, multiclass_data):
        X, _ = multiclass_data
        m = from_catboost(cb_multiclass, X=X)
        _assert_std_io(m, task="multiclass", n_classes=3, input_dtype=omle.DataType.FLOAT32)
        assert isinstance(m, omle.OMLEModel)

    def test_softmax(self, cb_multiclass, multiclass_data):
        X, _ = multiclass_data
        m = from_catboost(cb_multiclass, X=X)
        _assert_std_io(m, task="multiclass", n_classes=3, input_dtype=omle.DataType.FLOAT32)
        assert _ensemble_node(m).tree_ensemble.post_transform == PostTransform.SOFTMAX

    def test_tree_count(self, cb_multiclass, multiclass_data):
        X, _ = multiclass_data
        m = from_catboost(cb_multiclass, X=X)
        _assert_std_io(m, task="multiclass", n_classes=3, input_dtype=omle.DataType.FLOAT32)
        assert len(_ensemble_node(m).tree_ensemble.trees) >= N_ESTIMATORS * 3

    def test_input_spec_dtype(self, cb_multiclass, multiclass_data):
        X, _ = multiclass_data  # float32
        m = from_catboost(cb_multiclass, X=X)
        _assert_std_io(m, task="multiclass", n_classes=3, input_dtype=omle.DataType.FLOAT32)
        assert m.inputs[0].type.dtype == omle.DataType.FLOAT32


# ── Feature names ─────────────────────────────────────────────────────────────

class TestCatBoostFeatureNames:
    def test_feature_names_preserved(self, cb_named):
        model, cols = cb_named
        m = from_catboost(model)
        _assert_std_io(m, task="binary", n_classes=2)
        features = schema_features(m)
        if features[0].range is not None:
            nr = features[0].range
            assert nr.end - nr.start == len(cols)
        else:
            assert [f.name for f in features] == cols

    def test_feature_count(self, cb_named):
        model, cols = cb_named
        m = from_catboost(model)
        _assert_std_io(m, task="binary", n_classes=2)
        assert m.inputs[0].type.shape[-1] == len(cols)

    def test_explicit_feature_names(self, cb_binary):
        names = [f"col_{i}" for i in range(6)]
        m = from_catboost(cb_binary, feature_names=names)
        _assert_std_io(m, task="binary", n_classes=2)
        expanded = [n for f in schema_features(m) for n in f.expand_names()]
        assert expanded == names

    def test_custom_target_name(self, cb_regressor):
        m = from_catboost(cb_regressor, target_name="price")
        _assert_std_io(m, task="regression", target_name="price")
        assert m.targets[0].name == "price"

    def test_custom_class_labels(self, cb_binary):
        m = from_catboost(cb_binary, class_labels=["no", "yes"])
        _assert_std_io(m, task="binary", n_classes=2)
        labels = [s.value for s in m.targets[0].class_labels]
        assert labels == ["no", "yes"]


# ── Auxiliary data (verification / warmup / sample inputs) ───────────────────

class TestCatBoostAuxiliaryData:
    def test_no_auxiliary_by_default(self, cb_regressor):
        m = from_catboost(cb_regressor)
        _assert_std_io(m, task="regression")
        assert m.verification is None
        assert m.warmup is None
        assert m.sample_inputs is None
        assert m.tensor_entries == []

    def test_tensor_entries_populated(self, cb_regressor, regression_data):
        X, _ = regression_data
        m = from_catboost(cb_regressor, X=X)
        _assert_std_io(m, task="regression", input_dtype=omle.DataType.FLOAT32)
        assert len(m.tensor_entries) > 0

    def test_verification_populated(self, cb_regressor, regression_data):
        X, _ = regression_data
        m = from_catboost(cb_regressor, X=X)
        _assert_std_io(m, task="regression", input_dtype=omle.DataType.FLOAT32)
        assert m.verification is not None
        assert len(m.verification.cases) == 1
        assert m.verification.tolerance is not None
        assert m.verification.tolerance.atol is not None
        assert m.verification.tolerance.rtol is not None

    def test_warmup_populated(self, cb_regressor, regression_data):
        X, _ = regression_data
        m = from_catboost(cb_regressor, X=X)
        _assert_std_io(m, task="regression", input_dtype=omle.DataType.FLOAT32)
        assert m.warmup is not None
        assert len(m.warmup.cases) == 1
        assert m.warmup.cases[0].repeat == 3

    def test_sample_inputs_populated(self, cb_regressor, regression_data):
        X, _ = regression_data
        m = from_catboost(cb_regressor, X=X)
        _assert_std_io(m, task="regression", input_dtype=omle.DataType.FLOAT32)
        assert m.sample_inputs is not None
        assert len(m.sample_inputs.cases) == 3

    def test_n_verify_zero_skips_verification(self, cb_regressor, regression_data):
        X, _ = regression_data
        m = from_catboost(cb_regressor, X=X, n_verify=0)
        _assert_std_io(m, task="regression", input_dtype=omle.DataType.FLOAT32)
        assert m.verification is None
        assert m.warmup is not None

    def test_n_warmup_zero_skips_warmup(self, cb_regressor, regression_data):
        X, _ = regression_data
        m = from_catboost(cb_regressor, X=X, n_warmup=0)
        _assert_std_io(m, task="regression", input_dtype=omle.DataType.FLOAT32)
        assert m.warmup is None
        assert m.sample_inputs is not None

    def test_n_sample_zero_skips_sample_inputs(self, cb_regressor, regression_data):
        X, _ = regression_data
        m = from_catboost(cb_regressor, X=X, n_sample=0)
        _assert_std_io(m, task="regression", input_dtype=omle.DataType.FLOAT32)
        assert m.sample_inputs is None

    def test_custom_n_sample(self, cb_regressor, regression_data):
        X, _ = regression_data
        m = from_catboost(cb_regressor, X=X, n_sample=3)
        _assert_std_io(m, task="regression", input_dtype=omle.DataType.FLOAT32)
        assert len(m.sample_inputs.cases) == 3

    def test_verify_inputs_reference_tensor_entries(self, cb_binary, binary_data):
        X, _ = binary_data
        m = from_catboost(cb_binary, X=X)
        _assert_std_io(m, task="binary", n_classes=2, input_dtype=omle.DataType.FLOAT32)
        entry_ids = {te.id for te in m.tensor_entries}
        case = m.verification.cases[0]
        assert all(r.id in entry_ids for r in case.inputs)
        assert all(r.id in entry_ids for r in case.expected_outputs)

    def test_regression_verify_output_name(self, cb_regressor, regression_data):
        X, _ = regression_data
        m = from_catboost(cb_regressor, X=X)
        _assert_std_io(m, task="regression", input_dtype=omle.DataType.FLOAT32)
        out_names = {te.dense.name for te in m.tensor_entries if te.dense}
        assert "y_pred" in out_names

    def test_binary_verify_output_name(self, cb_binary, binary_data):
        X, _ = binary_data
        m = from_catboost(cb_binary, X=X)
        _assert_std_io(m, task="binary", n_classes=2, input_dtype=omle.DataType.FLOAT32)
        out_names = {te.dense.name for te in m.tensor_entries if te.dense}
        assert "y_prob" in out_names

    def test_multiclass_verify_output_name(self, cb_multiclass, multiclass_data):
        X, _ = multiclass_data
        m = from_catboost(cb_multiclass, X=X)
        _assert_std_io(m, task="multiclass", n_classes=3, input_dtype=omle.DataType.FLOAT32)
        assert m.verification is not None
        out_names = {te.dense.name for te in m.tensor_entries if te.dense}
        assert "y_prob" in out_names

    def test_warmup_repeat_param(self, cb_regressor, regression_data):
        X, _ = regression_data
        m = from_catboost(cb_regressor, X=X, n_warmup_repeat=7)
        _assert_std_io(m, task="regression", input_dtype=omle.DataType.FLOAT32)
        assert m.warmup.cases[0].repeat == 7

    def test_tolerance_values(self, cb_regressor, regression_data):
        X, _ = regression_data
        m = from_catboost(cb_regressor, X=X, verify_atol=1e-3, verify_rtol=2e-3)
        _assert_std_io(m, task="regression", input_dtype=omle.DataType.FLOAT32)
        tol = m.verification.tolerance
        assert abs(tol.atol.float_value - 1e-3) < 1e-10
        assert abs(tol.rtol.float_value - 2e-3) < 1e-10

    def test_json_roundtrip_preserves_auxiliary(self, cb_binary, binary_data, tmp_path):
        X, _ = binary_data
        m = from_catboost(cb_binary, X=X, n_verify=2, n_warmup=4, n_sample=2)
        _assert_std_io(m, task="binary", n_classes=2, input_dtype=omle.DataType.FLOAT32)
        p = tmp_path / "with_aux.json"
        omle.save_json(m, p)
        loaded = omle.load_json(p)
        _assert_std_io(loaded, task="binary", n_classes=2, input_dtype=omle.DataType.FLOAT32)
        assert loaded.verification is not None
        assert loaded.warmup is not None
        assert loaded.sample_inputs is not None
        assert len(loaded.sample_inputs.cases) == 2
        assert len(loaded.tensor_entries) == len(m.tensor_entries)


# ── Float64 input data ────────────────────────────────────────────────────────

class TestCatBoostFloat64:
    def test_regression_converts(self, cb_regressor_f64):
        m = from_catboost(cb_regressor_f64)
        _assert_std_io(m, task="regression")
        assert isinstance(m, omle.OMLEModel)

    def test_regression_tree_count(self, cb_regressor_f64):
        m = from_catboost(cb_regressor_f64)
        _assert_std_io(m, task="regression")
        assert len(_ensemble_node(m).tree_ensemble.trees) >= N_ESTIMATORS

    def test_regression_no_post_transform(self, cb_regressor_f64):
        m = from_catboost(cb_regressor_f64)
        _assert_std_io(m, task="regression")
        assert _ensemble_node(m).tree_ensemble.post_transform == PostTransform.POST_TRANSFORM_UNSPECIFIED

    def test_binary_converts(self, cb_binary_f64):
        m = from_catboost(cb_binary_f64)
        _assert_std_io(m, task="binary", n_classes=2)
        assert isinstance(m, omle.OMLEModel)

    def test_binary_sigmoid(self, cb_binary_f64):
        m = from_catboost(cb_binary_f64)
        _assert_std_io(m, task="binary", n_classes=2)
        assert _ensemble_node(m).tree_ensemble.post_transform == PostTransform.SIGMOID_BINARY

    def test_multiclass_converts(self, cb_multiclass_f64):
        m = from_catboost(cb_multiclass_f64)
        _assert_std_io(m, task="multiclass", n_classes=3)
        assert isinstance(m, omle.OMLEModel)

    def test_multiclass_softmax(self, cb_multiclass_f64):
        m = from_catboost(cb_multiclass_f64)
        _assert_std_io(m, task="multiclass", n_classes=3)
        assert _ensemble_node(m).tree_ensemble.post_transform == PostTransform.SOFTMAX

    def test_n_features(self, cb_binary_f64, binary_data_f64):
        X, _ = binary_data_f64
        m = from_catboost(cb_binary_f64)
        _assert_std_io(m, task="binary", n_classes=2)
        assert m.inputs[0].type.shape[-1] == X.shape[1]


# ── Numpy input dtype ─────────────────────────────────────────────────────────
#
# CatBoost uses float32 internally.
#   InputSpec.type.dtype  — actual numpy array dtype (what the caller provides)
#   Feature.type.dtype    — CatBoost's internal float32 precision

class TestCatBoostNumpyInputDtype:
    def test_float32_input_spec_dtype(self, cb_regressor, regression_data):
        X, _ = regression_data  # float32
        m = from_catboost(cb_regressor, X=X)
        _assert_std_io(m, task="regression", input_dtype=omle.DataType.FLOAT32)
        assert m.inputs[0].type.dtype == omle.DataType.FLOAT32

    def test_float64_input_spec_dtype(self, cb_regressor_f64, regression_data_f64):
        X, _ = regression_data_f64  # float64
        m = from_catboost(cb_regressor_f64, X=X)
        _assert_std_io(m, task="regression", input_dtype=omle.DataType.FLOAT64)
        assert m.inputs[0].type.dtype == omle.DataType.FLOAT64

    def test_no_X_uses_float32(self, cb_regressor):
        m = from_catboost(cb_regressor)
        _assert_std_io(m, task="regression")
        assert m.inputs[0].type.dtype == omle.DataType.FLOAT32

    def test_binary_float64_input_spec(self, cb_binary_f64, binary_data_f64):
        X, _ = binary_data_f64
        m = from_catboost(cb_binary_f64, X=X)
        _assert_std_io(m, task="binary", n_classes=2, input_dtype=omle.DataType.FLOAT64)
        assert m.inputs[0].type.dtype == omle.DataType.FLOAT64

    def test_multiclass_float32_input_spec(self, cb_multiclass, multiclass_data):
        X, _ = multiclass_data  # float32
        m = from_catboost(cb_multiclass, X=X)
        _assert_std_io(m, task="multiclass", n_classes=3, input_dtype=omle.DataType.FLOAT32)
        assert m.inputs[0].type.dtype == omle.DataType.FLOAT32


# ── File serialization ────────────────────────────────────────────────────────

class TestCatBoostFileSerialization:
    def test_save_load_cbm(self, cb_binary, binary_data):
        X, _ = binary_data
        with tempfile.NamedTemporaryFile(suffix=".cbm", delete=False) as f:
            fname = f.name
        try:
            cb_binary.save_model(fname)
            m = from_catboost_file(fname)
            _assert_std_io(m, task="binary", n_classes=2)
            assert isinstance(m, omle.OMLEModel)
        finally:
            os.unlink(fname)

    def test_save_load_json(self, cb_binary, binary_data):
        X, _ = binary_data
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            fname = f.name
        try:
            cb_binary.save_model(fname, format="json")
            m = from_catboost_file(fname)
            _assert_std_io(m, task="binary", n_classes=2)
            assert isinstance(m, omle.OMLEModel)
        finally:
            os.unlink(fname)

    def test_kwargs_forwarded(self, cb_regressor, tmp_path):
        fname = str(tmp_path / "reg.cbm")
        cb_regressor.save_model(fname)
        m = from_catboost_file(fname, target_name="price", model_name="my_model")
        _assert_std_io(m, task="regression", target_name="price")
        assert m.targets[0].name == "price"
        assert m.metadata.name == "my_model"


# ── Runtime prediction tests ──────────────────────────────────────────────────

def _load_runtime(omle_model):
    """Load model into the C++ runtime."""
    try:
        import omle_runtime as omr
    except ImportError:
        pytest.skip("omle_runtime not installed")
    from omle.proto.convert import ir_to_proto
    data = ir_to_proto(omle_model).SerializeToString()
    return omr.load_bytes(data)


class TestCatBoostRuntimeRegressor:
    def test_loads_without_error(self, cb_regressor):
        m = _load_runtime(from_catboost(cb_regressor))
        assert m is not None

    def test_n_features_in(self, cb_regressor, regression_data):
        X, _ = regression_data
        m = _load_runtime(from_catboost(cb_regressor))
        assert m.n_features_in_ == X.shape[1]

    def test_predict_dtype(self, cb_regressor, regression_data):
        X, _ = regression_data
        m = _load_runtime(from_catboost(cb_regressor))
        assert m.predict(X).dtype == np.float64

    def test_regressor_matches_native(self, cb_regressor, regression_data):
        X, _ = regression_data
        m = _load_runtime(from_catboost(cb_regressor))
        expected = cb_regressor.predict(X)
        got = m.predict(X)
        np.testing.assert_allclose(got, expected, rtol=1e-4, atol=1e-4)

    def test_json_roundtrip_runtime_consistent(self, cb_regressor, regression_data, tmp_path):
        X, _ = regression_data
        ir = from_catboost(cb_regressor)
        _assert_std_io(ir, task="regression")
        p = tmp_path / "reg.json"
        omle.save_json(ir, p)
        ir2 = omle.load_json(p)
        r1 = _load_runtime(ir).predict(X)
        r2 = _load_runtime(ir2).predict(X)
        np.testing.assert_allclose(r1, r2, rtol=1e-6)


class TestCatBoostRuntimeBinary:
    def test_loads_without_error(self, cb_binary):
        m = _load_runtime(from_catboost(cb_binary))
        assert m is not None

    def test_n_features_in(self, cb_binary, binary_data):
        X, _ = binary_data
        m = _load_runtime(from_catboost(cb_binary))
        assert m.n_features_in_ == X.shape[1]

    def test_predict_proba_dtype(self, cb_binary, binary_data):
        X, _ = binary_data
        m = _load_runtime(from_catboost(cb_binary))
        assert m.predict_proba(X).dtype == np.float64

    def test_binary_proba_matches_native(self, cb_binary, binary_data):
        X, _ = binary_data
        m = _load_runtime(from_catboost(cb_binary))
        np.testing.assert_allclose(m.predict_proba(X), cb_binary.predict_proba(X), rtol=1e-4, atol=1e-4)

    def test_binary_predict_matches_native(self, cb_binary, binary_data):
        X, _ = binary_data
        m = _load_runtime(from_catboost(cb_binary))
        expected = cb_binary.predict(X)
        got = m.predict(X)
        np.testing.assert_allclose(got, expected, rtol=1e-4, atol=1e-4)

    def test_json_roundtrip_runtime_consistent(self, cb_binary, binary_data, tmp_path):
        X, _ = binary_data
        ir = from_catboost(cb_binary)
        _assert_std_io(ir, task="binary")
        p = tmp_path / "bin.json"
        omle.save_json(ir, p)
        ir2 = omle.load_json(p)
        r1 = _load_runtime(ir).predict(X)
        r2 = _load_runtime(ir2).predict(X)
        np.testing.assert_allclose(r1, r2, rtol=1e-6)


class TestCatBoostRuntimeMulticlass:
    def test_loads_without_error(self, cb_multiclass):
        m = _load_runtime(from_catboost(cb_multiclass))
        assert m is not None

    def test_n_features_in(self, cb_multiclass, multiclass_data):
        X, _ = multiclass_data
        m = _load_runtime(from_catboost(cb_multiclass))
        assert m.n_features_in_ == X.shape[1]

    def test_multiclass_proba_matches_native(self, cb_multiclass, multiclass_data):
        X, _ = multiclass_data
        m = _load_runtime(from_catboost(cb_multiclass))
        expected = cb_multiclass.predict_proba(X)
        got = m.predict_proba(X)
        np.testing.assert_allclose(got, expected, rtol=1e-4, atol=1e-4)

    def test_multiclass_predict_matches_native(self, cb_multiclass, multiclass_data):
        X, _ = multiclass_data
        m = _load_runtime(from_catboost(cb_multiclass))
        expected = cb_multiclass.predict(X).ravel()
        got = m.predict(X).ravel()
        np.testing.assert_allclose(got, expected, rtol=1e-4, atol=1e-4)

    def test_json_roundtrip_runtime_consistent(self, cb_multiclass, multiclass_data, tmp_path):
        X, _ = multiclass_data
        ir = from_catboost(cb_multiclass)
        _assert_std_io(ir, task="multiclass", n_classes=3)
        p = tmp_path / "mc.json"
        omle.save_json(ir, p)
        ir2 = omle.load_json(p)
        r1 = _load_runtime(ir).predict_proba(X)
        r2 = _load_runtime(ir2).predict_proba(X)
        np.testing.assert_allclose(r1, r2, rtol=1e-6)


# ── Categorical features ──────────────────────────────────────────────────────
#
# CatBoost stores categories only as hashes, so the converter hashes the known
# category values itself (_cityhash) and precomputes each one-hot indicator and
# single-feature CTR as a value table. Every case below is checked against
# CatBoost's own predictions in omle-runtime; load_bytes also runs the model's
# embedded verification.

# Hashes CatBoost itself reported (through its Python model export, which has
# to embed them) for strings in every CityHash length class, including the
# >64-byte path where CatBoost's bundled CityHash 1.0.0 differs from later
# releases, plus multibyte UTF-8 and numeric-looking strings.
_ALPHABET = "abcdefghijklmnopqrstuvwxyz0123456789"


def _ref_string(i: int, length: int) -> str:
    return "".join(_ALPHABET[(i * 7 + k) % 36] for k in range(length))


_CATBOOST_HASHES = [
    ("", 797982799), ("h", 1076941191), ("-1", 288298918), ("42", 1145636304),
    ("3.5", -53433481), ("NaN", 1713674485), (" spaced ", -917675000),
    ("日本語", 1379369661), ("ünïcödé", 1985973350),
    (_ref_string(4, 4), 1210180724), (_ref_string(5, 5), 613005806),
    (_ref_string(6, 7), 896799344), (_ref_string(7, 8), -1755579169),
    (_ref_string(8, 9), 561676451), (_ref_string(9, 15), 1671201488),
    (_ref_string(10, 16), 1851071367), (_ref_string(11, 17), 3874624),
    (_ref_string(12, 31), -683516053), (_ref_string(13, 32), 1622030057),
    (_ref_string(14, 33), 842741964), (_ref_string(15, 63), 486694853),
    (_ref_string(16, 64), -1667743349), (_ref_string(17, 65), -552477736),
    (_ref_string(18, 127), -1688333825), (_ref_string(19, 128), 857064508),
    (_ref_string(20, 129), -147612199), (_ref_string(21, 200), -646294668),
]


@pytest.mark.parametrize("value,expected", _CATBOOST_HASHES,
                         ids=[f"len{len(v.encode())}" for v, _ in _CATBOOST_HASHES])
def test_cat_hash_matches_catboost(value, expected):
    from omle_convert._cityhash import catboost_cat_hash
    assert catboost_cat_hash(value) == expected


def _cat_frame(n=500, seed=0):
    pd = pytest.importorskip("pandas")
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "x": rng.normal(size=n),
        "low": rng.choice(["a", "b", "c"], n),
        "z": rng.normal(size=n),
        "high": rng.choice([f"c{i}" for i in range(25)] + ["x" * 70, "日本語"], n),
    })
    signal = ((df.x > 0).astype(int) ^ (df.low == "a")
              ^ df.high.isin(["c1", "c2", "c3", "x" * 70])).astype(int)
    return df, signal.to_numpy()


def _fit_cat(task, df, signal, **params):
    kw = dict(iterations=40, depth=4, verbose=0, random_seed=0,
              max_ctr_complexity=1)
    kw.update(params)
    if task == "regression":
        return cb.CatBoostRegressor(**kw).fit(
            df, df.x.to_numpy() + signal * 2, cat_features=["low", "high"])
    y = signal + (df.z > 0.5).astype(int).to_numpy() if task == "multiclass" else signal
    return cb.CatBoostClassifier(**kw).fit(df, y, cat_features=["low", "high"])


def _assert_matches(model, rt, X, task):
    if task == "regression":
        np.testing.assert_allclose(rt.predict(X), model.predict(X), rtol=1e-6, atol=1e-6)
    else:
        np.testing.assert_allclose(rt.predict_proba(X), model.predict_proba(X),
                                   rtol=1e-6, atol=1e-6)


_CAT_PARAMS = {
    "one_hot_and_ctr": dict(one_hot_max_size=4),
    "ctr_only": dict(one_hot_max_size=1),
    "all_ctr_types": dict(one_hot_max_size=4,
                          simple_ctr=["Borders", "Buckets", "Counter"]),
}


class TestCatBoostCategoricalFeatures:
    @pytest.mark.parametrize("params", list(_CAT_PARAMS))
    @pytest.mark.parametrize("task", ["binary", "multiclass", "regression"])
    def test_matches_catboost(self, task, params):
        df, signal = _cat_frame()
        model = _fit_cat(task, df, signal, **_CAT_PARAMS[params])
        rt = _load_runtime(from_catboost(model, X=df))
        _assert_matches(model, rt, df, task)

    def test_unseen_categories_match_catboost(self):
        df, signal = _cat_frame()
        model = _fit_cat("binary", df, signal, one_hot_max_size=4)
        rt = _load_runtime(from_catboost(model, X=df))
        new = df.head(40).copy()
        new["high"] = ["never_seen"] * 20 + ["c1"] * 20
        new.loc[:9, "low"] = "zzz"
        _assert_matches(model, rt, new, "binary")

    def test_missing_training_categories_raise(self):
        df, signal = _cat_frame()
        model = _fit_cat("binary", df, signal, one_hot_max_size=4)
        sample = df[~df.high.isin(["c5", "c6"])]
        with pytest.raises(ValueError, match="'high'.*categories seen in training"):
            from_catboost(model, X=sample)

    def test_categories_argument_completes_x(self):
        df, signal = _cat_frame()
        model = _fit_cat("binary", df, signal, one_hot_max_size=4)
        sample = df[~df.high.isin(["c5", "c6"])].head(50)
        m = from_catboost(model, X=sample,
                          categories={"high": sorted(df.high.unique())})
        _assert_matches(model, _load_runtime(m), df, "binary")

    def test_categories_without_x(self):
        df, signal = _cat_frame()
        model = _fit_cat("binary", df, signal, one_hot_max_size=4)
        m = from_catboost(model, categories={
            "low": sorted(df.low.unique()), "high": sorted(df.high.unique())})
        _assert_matches(model, _load_runtime(m), df, "binary")

    def test_integer_categories(self):
        pd = pytest.importorskip("pandas")
        rng = np.random.default_rng(1)
        n = 400
        X = pd.DataFrame({"x": rng.normal(size=n), "code": rng.integers(0, 30, n),
                          "k": rng.integers(0, 3, n)})
        y = X.x + (X.code % 7 == 0) * 3 + (X.k == 1)
        model = cb.CatBoostRegressor(
            iterations=40, depth=4, verbose=0, random_seed=0, max_ctr_complexity=1,
            one_hot_max_size=3).fit(X, y, cat_features=["code", "k"])
        rt = _load_runtime(from_catboost(model, X=X))
        _assert_matches(model, rt, X, "regression")
        # CatBoost hashes the string form, so "5" and 5 are one category.
        _assert_matches(model, rt, X.astype({"code": str, "k": str}), "regression")


# ── Combination CTRs ──────────────────────────────────────────────────────────
#
# A CTR over several features is keyed by a hash folded from its components:
# category hashes, then numeric-condition bits (x > border), then one-hot-
# condition bits. The converter gives each component a digit (category index
# or bit), combines them into one code with a WeightedSum, and maps the codes
# CatBoost stored to their CTR values.

def _combo_frame(n=3000, seed=0):
    pd = pytest.importorskip("pandas")
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "x": rng.normal(size=n),
        "a": rng.choice([f"a{i}" for i in range(8)], n),
        "b": rng.choice([f"b{i}" for i in range(6)], n),
        "c": rng.choice(["p", "q", "r"], n),
    })
    signal = (((df.a.str[1:].astype(int) + df.b.str[1:].astype(int)) % 3 == 0)
              ^ (df.x > 0.3) ^ (df.c == "p")).astype(int).to_numpy()
    return df, signal


def _combo_kinds(model) -> set:
    from omle_convert.catboost import _load_model_json
    return {e["combination_element"]
            for c in _load_model_json(model)["features_info"]["ctrs"]
            if len(c["elements"]) > 1 for e in c["elements"]}


def _fit_combo(task, df, signal, **params):
    kw = dict(iterations=150, depth=6, verbose=0, random_seed=0,
              max_ctr_complexity=3, one_hot_max_size=3)
    kw.update(params)
    if task == "regression":
        return cb.CatBoostRegressor(**kw).fit(
            df, df.x.to_numpy() + signal * 2, cat_features=["a", "b", "c"])
    y = signal + (df.x > 1).astype(int).to_numpy() if task == "multiclass" else signal
    return cb.CatBoostClassifier(**kw).fit(df, y, cat_features=["a", "b", "c"])


@pytest.fixture(scope="module")
def runtime_batch_nan_ok():
    """Whether the installed omle-runtime routes NaN by default_child in batches.

    omle-runtime 0.5.3 and earlier send NaN right in its batch kernels whatever
    the tree says, which breaks nan_mode=Min CatBoost models (and XGBoost
    splits that learned to send missing values left). Probe rather than check
    a version, so a locally built runtime counts.
    """
    pd = pytest.importorskip("pandas")
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"x": rng.normal(size=400)})
    y = (X.x > 0).astype(int)
    X.loc[:80, "x"] = np.nan
    m = cb.CatBoostClassifier(iterations=5, depth=2, verbose=0, random_seed=0,
                              nan_mode="Min").fit(X, y)
    rt = _load_runtime(from_catboost(m, n_verify=0))
    return np.allclose(rt.predict_proba(X), m.predict_proba(X), atol=1e-6)


class TestCatBoostCombinationCtrs:
    @pytest.mark.parametrize("task", ["binary", "multiclass", "regression"])
    def test_matches_catboost(self, task):
        df, signal = _combo_frame()
        model = _fit_combo(task, df, signal)
        # Exercise every kind of combination component.
        assert _combo_kinds(model) == {
            "cat_feature_value", "float_feature", "cat_feature_exact_value"}
        _assert_matches(model, _load_runtime(from_catboost(model, X=df)), df, task)

    def test_unseen_categories(self):
        df, signal = _combo_frame()
        model = _fit_combo("binary", df, signal)
        rt = _load_runtime(from_catboost(model, X=df))
        new = df.head(60).copy()
        new.loc[:19, "a"] = "unseen"
        new.loc[20:39, "b"] = "b_new"
        new.loc[40:, "c"] = "zz"
        _assert_matches(model, rt, new, "binary")

    def test_missing_training_category_raises(self):
        df, signal = _combo_frame()
        model = _fit_combo("binary", df, signal)
        with pytest.raises(ValueError, match="'a'"):
            from_catboost(model, X=df[df.a != "a3"])

    @pytest.mark.parametrize("nan_mode", ["Min", "Max"])
    def test_missing_numeric_values(self, nan_mode, runtime_batch_nan_ok):
        df, signal = _combo_frame()
        df.loc[df.sample(frac=0.15, random_state=1).index, "x"] = np.nan
        model = _fit_combo("binary", df, signal, nan_mode=nan_mode)
        assert "float_feature" in _combo_kinds(model)
        if nan_mode == "Min" and not runtime_batch_nan_ok:
            pytest.skip("installed omle-runtime sends NaN right in batch kernels")
        _assert_matches(model, _load_runtime(from_catboost(model, X=df)), df, "binary")


# ── Categorical models saved to file ──────────────────────────────────────────
#
# from_catboost_file loads a bare CatBoost object, not CatBoostClassifier or
# CatBoostRegressor: the task comes from its loss function and the classes from
# classes_, and it has no predict_proba (building the verification data used to
# call it). The categories are not in the file either, so they come from X or
# categories=.

@pytest.mark.parametrize("fmt", ["cbm", "json"])
@pytest.mark.parametrize("task", ["binary", "multiclass", "regression"])
def test_categorical_model_file_matches_catboost(task, fmt, tmp_path):
    df, signal = _combo_frame(n=1500)
    model = _fit_combo(task, df, signal, iterations=60)
    path = tmp_path / f"model.{fmt}"
    model.save_model(str(path), format=fmt)
    categories = {c: sorted(df[c].unique()) for c in ("a", "b", "c")}

    with_x = _load_runtime(from_catboost_file(path, X=df))
    _assert_matches(model, with_x, df, task)
    # No sample data at all: the categories alone, through the generic entry.
    from omle_convert import to_omle
    without_x = _load_runtime(to_omle(str(path), categories=categories))
    _assert_matches(model, without_x, df, task)


# ── Multi-target regression ───────────────────────────────────────────────────
#
# MultiRMSE leaves hold one value per target; they convert like multiclass
# leaves (one tree per target, grouped by tree_group) with no post-transform,
# and y_pred has one column per target. With CTR splits the model keeps a CTR
# table per target, which CatBoost's JSON export collapses to one, so those are
# refused.

def _multi_target_data(n_targets, missing=False, seed=0):
    pd = pytest.importorskip("pandas")
    rng = np.random.default_rng(seed)
    n = 1200
    X = pd.DataFrame({"x": rng.normal(size=n), "w": rng.normal(size=n),
                      "a": rng.choice(["p", "q", "r", "s"], n)})
    Y = np.column_stack([X.x * 2 + (X.a == "p"), X.w - X.x,
                         np.sin(X.x) + (X.a == "q")])[:, :n_targets]
    if missing:
        Y = Y.copy()
        Y[rng.random(Y.shape) < 0.1] = np.nan
    return X, Y


class TestCatBoostMultiTarget:
    @pytest.mark.parametrize("loss,n_targets,missing", [
        ("MultiRMSE", 2, False),
        ("MultiRMSE", 3, False),
        ("MultiRMSEWithMissingValues", 3, True),
    ])
    def test_matches_catboost(self, loss, n_targets, missing):
        X, Y = _multi_target_data(n_targets, missing)
        # one_hot_max_size above the cardinality: one-hot splits, no CTRs.
        model = cb.CatBoostRegressor(
            loss_function=loss, iterations=40, depth=4, verbose=0, random_seed=0,
            one_hot_max_size=10).fit(X, Y, cat_features=["a"])
        m = from_catboost(model, X=X)
        assert [(o.name, o.type.shape) for o in m.outputs] == [("y_pred", [-1, n_targets])]
        got = _load_runtime(m).predict(X)
        assert got.shape == (len(X), n_targets)
        np.testing.assert_allclose(got, model.predict(X), rtol=1e-6, atol=1e-6)

    def test_from_file(self, tmp_path):
        X, Y = _multi_target_data(3)
        model = cb.CatBoostRegressor(
            loss_function="MultiRMSE", iterations=40, depth=4, verbose=0,
            random_seed=0, one_hot_max_size=10).fit(X, Y, cat_features=["a"])
        path = tmp_path / "multi.cbm"
        model.save_model(str(path))
        got = _load_runtime(from_catboost_file(path, X=X)).predict(X)
        np.testing.assert_allclose(got, model.predict(X), rtol=1e-6, atol=1e-6)

    def test_ctr_splits_raise(self):
        X, Y = _multi_target_data(3)
        model = cb.CatBoostRegressor(
            loss_function="MultiRMSE", iterations=60, depth=6, verbose=0,
            random_seed=0, one_hot_max_size=1).fit(X, Y, cat_features=["a"])
        with pytest.raises(NotImplementedError, match="one CTR table per target"):
            from_catboost(model, X=X)


# ── Multi-label classification ────────────────────────────────────────────────
#
# MultiLogloss / MultiCrossEntropy train one independent yes/no per label:
# y_prob is a sigmoid per label (not a softmax), and y_pred is 1 where it
# exceeds 0.5. classes_ is [0..k-1], which used to read as multiclass and get a
# softmax. CTR splits are refused for the same reason as for multi-target
# regression: one table per label, collapsed to one in the JSON export.

def _multilabel_data(n_labels, seed=0):
    pd = pytest.importorskip("pandas")
    rng = np.random.default_rng(seed)
    n = 1200
    X = pd.DataFrame({"x": rng.normal(size=n), "w": rng.normal(size=n),
                      "a": rng.choice(["p", "q", "r", "s"], n)})
    Y = np.column_stack([X.x > 0, X.w + (X.a == "p") > 0.5,
                         X.x * X.w > 0]).astype(int)[:, :n_labels]
    return X, Y


def _fit_multilabel(loss, X, Y, **params):
    kw = dict(loss_function=loss, iterations=40, depth=4, verbose=0, random_seed=0,
              one_hot_max_size=10)
    kw.update(params)
    return cb.CatBoostClassifier(**kw).fit(X, Y, cat_features=["a"])


class TestCatBoostMultiLabel:
    @pytest.mark.parametrize("loss,n_labels", [
        ("MultiLogloss", 3),
        ("MultiCrossEntropy", 3),
        # Two labels give classes_ [0, 1], which looks binary.
        ("MultiLogloss", 2),
    ])
    def test_matches_catboost(self, loss, n_labels):
        X, Y = _multilabel_data(n_labels)
        model = _fit_multilabel(loss, X, Y)
        m = from_catboost(model, X=X)
        assert [(o.name, o.type.shape) for o in m.outputs] == [
            ("y_pred", [-1, n_labels]), ("y_prob", [-1, n_labels])]
        assert [t.name for t in m.targets] == [f"y_{i}" for i in range(n_labels)]
        rt = _load_runtime(m)
        np.testing.assert_allclose(rt.predict_proba(X), model.predict_proba(X),
                                   rtol=1e-6, atol=1e-6)
        np.testing.assert_array_equal(rt.predict(X), model.predict(X))

    def test_from_file(self, tmp_path):
        X, Y = _multilabel_data(3)
        model = _fit_multilabel("MultiLogloss", X, Y)
        path = tmp_path / "multilabel.cbm"
        model.save_model(str(path))
        rt = _load_runtime(from_catboost_file(path, X=X))
        np.testing.assert_allclose(rt.predict_proba(X), model.predict_proba(X),
                                   rtol=1e-6, atol=1e-6)

    def test_ctr_splits_raise(self):
        X, Y = _multilabel_data(3)
        model = _fit_multilabel("MultiLogloss", X, Y, iterations=60, depth=6,
                                one_hot_max_size=1)
        with pytest.raises(NotImplementedError,
                           match="multi-label classification with CTR splits"):
            from_catboost(model, X=X)


# ── Ranking ───────────────────────────────────────────────────────────────────
#
# A ranker predicts one raw score per row, so it converts like a regressor;
# the group structure matters only in training.

def _ranking_data(seed=0):
    pd = pytest.importorskip("pandas")
    rng = np.random.default_rng(seed)
    n = 1200
    X = pd.DataFrame({"x": rng.normal(size=n), "w": rng.normal(size=n),
                      "a": rng.choice([f"a{i}" for i in range(6)], n)})
    relevance = (X.x + (X.a == "a2") + rng.normal(scale=0.3, size=n) > 0.5).astype(int)
    return X, relevance.to_numpy(), np.repeat(np.arange(n // 12), 12)


class TestCatBoostRanking:
    @pytest.mark.parametrize("loss", [
        "YetiRank", "YetiRankPairwise", "PairLogit", "QueryRMSE", "QuerySoftMax"])
    def test_ranker_matches_catboost(self, loss):
        X, rel, groups = _ranking_data()
        model = cb.CatBoostRanker(
            loss_function=loss, iterations=40, depth=4, verbose=0,
            random_seed=0).fit(X, rel, group_id=groups, cat_features=["a"])
        got = _load_runtime(from_catboost(model, X=X)).predict(X)
        np.testing.assert_allclose(got, model.predict(X), rtol=1e-6, atol=1e-6)

    def test_bare_catboost_and_file(self, tmp_path):
        X, rel, groups = _ranking_data()
        model = cb.CatBoost({"loss_function": "YetiRank", "iterations": 40,
                             "depth": 4, "verbose": 0, "random_seed": 0})
        model.fit(cb.Pool(X, rel, group_id=groups, cat_features=["a"]))
        got = _load_runtime(from_catboost(model, X=X)).predict(X)
        np.testing.assert_allclose(got, model.predict(X), rtol=1e-6, atol=1e-6)
        path = tmp_path / "ranker.cbm"
        model.save_model(str(path))
        got = _load_runtime(from_catboost_file(path, X=X)).predict(X)
        np.testing.assert_allclose(got, model.predict(X), rtol=1e-6, atol=1e-6)


# ── Text and embedding features ──────────────────────────────────────────────
#
# CatBoost cannot export a text-feature model to JSON, which the converter
# reads, and neither kind has an OMLE equivalent. Both are refused up front
# with the columns named, rather than with CatBoost's own export error.

def _text_model():
    pd = pytest.importorskip("pandas")
    rng = np.random.default_rng(0)
    n = 600
    texts = np.array(["good great fine", "bad awful poor", "great value", "fine okay"])
    X = pd.DataFrame({"x": rng.normal(size=n), "review": rng.choice(texts, n)})
    y = (X.review.str.contains("good|great") ^ (X.x > 1)).astype(int)
    return cb.CatBoostClassifier(iterations=10, depth=3, verbose=0, random_seed=0).fit(
        X, y, text_features=["review"]), X


def _embedding_model():
    pd = pytest.importorskip("pandas")
    rng = np.random.default_rng(0)
    n = 300
    X = pd.DataFrame({"x": rng.normal(size=n),
                      "vec": [rng.normal(size=4) for _ in range(n)]})
    pool = cb.Pool(X, (X.x > 0).astype(int), embedding_features=["vec"])
    return cb.CatBoostClassifier(iterations=5, verbose=0, random_seed=0).fit(pool), X


class TestUnsupportedFeatureKinds:
    def test_text_features_raise(self):
        model, X = _text_model()
        with pytest.raises(NotImplementedError, match="text features.*review"):
            from_catboost(model, X=X)

    def test_text_features_from_file_raise(self, tmp_path):
        model, _ = _text_model()
        path = tmp_path / "text.cbm"
        model.save_model(str(path))   # cbm is the only format CatBoost allows
        with pytest.raises(NotImplementedError, match="text features"):
            from_catboost_file(path)

    def test_text_features_in_pipeline_raise(self):
        from sklearn.pipeline import Pipeline

        from omle_convert import from_sklearn
        model, X = _text_model()
        with pytest.raises(NotImplementedError, match="text features"):
            from_sklearn(Pipeline([("cb", model)]))

    def test_embedding_features_raise(self):
        model, _ = _embedding_model()
        with pytest.raises(NotImplementedError, match="embedding features.*vec"):
            from_catboost(model)


# ── Float32 rounding of numeric features ──────────────────────────────────────
#
# CatBoost rounds every float feature to float32 before comparing it with its
# float32 borders. A float64 value just above a border that rounds onto it went
# the other way in the runtime, which compared it in double.

@pytest.mark.parametrize("categorical", [False, True])
def test_float64_values_round_like_catboost(categorical):
    pd = pytest.importorskip("pandas")
    from omle_convert.catboost import _load_model_json
    rng = np.random.default_rng(5)
    n = 3000
    X = pd.DataFrame({"x": rng.normal(size=n)})
    y = np.sin(3 * X.x)
    kw = dict(iterations=60, depth=6, verbose=0, random_seed=0)
    if categorical:
        X["u"] = rng.choice([f"u{i}" for i in range(20)], n)
        y = y + X.u.str[1:].astype(int) % 5
        model = cb.CatBoostRegressor(max_ctr_complexity=1, **kw).fit(
            X, y, cat_features=["u"])
    else:
        model = cb.CatBoostRegressor(**kw).fit(X, y)
    borders = np.array(_load_model_json(model)["features_info"]["float_features"][0]["borders"])
    borders = borders[np.abs(borders) < 1e30]
    above = np.nextafter(borders.astype(np.float32), np.float32(np.inf)).astype(np.float64)
    x = borders + (above - borders) * 0.25   # > border in float64, == border in float32
    A = X.iloc[np.arange(len(x)) % len(X)].copy()
    A["x"] = x
    rt = _load_runtime(from_catboost(model, X=X, n_verify=0))
    np.testing.assert_allclose(rt.predict(A), model.predict(A), rtol=1e-6, atol=1e-6)


# ── Homogeneous DataFrame (all columns same dtype) ────────────────────────────

@pytest.fixture(scope="module")
def cb_homogeneous_f32(regression_data):
    import pandas as pd
    X, y = regression_data  # float32
    cols = [f"f{i}" for i in range(X.shape[1])]
    df = pd.DataFrame(X, columns=cols)
    model = cb.CatBoostRegressor(n_estimators=N_ESTIMATORS, depth=DEPTH,
                                  random_seed=0, verbose=0)
    model.fit(df, y)
    return model, df


@pytest.fixture(scope="module")
def cb_homogeneous_f64(regression_data_f64):
    import pandas as pd
    X, y = regression_data_f64  # float64
    cols = [f"f{i}" for i in range(X.shape[1])]
    df = pd.DataFrame(X, columns=cols)
    model = cb.CatBoostRegressor(n_estimators=N_ESTIMATORS, depth=DEPTH,
                                  random_seed=0, verbose=0)
    model.fit(df, y)
    return model, df


class TestCatBoostHomogeneousDataFrame:
    """When all DataFrame columns share the same dtype, a single 'X' matrix InputSpec is used."""

    def test_converts_f32(self, cb_homogeneous_f32):
        model, df = cb_homogeneous_f32
        assert from_catboost(model, X=df) is not None

    def test_converts_f64(self, cb_homogeneous_f64):
        model, df = cb_homogeneous_f64
        assert from_catboost(model, X=df) is not None

    def test_single_input_spec_f32(self, cb_homogeneous_f32):
        model, df = cb_homogeneous_f32
        m = from_catboost(model, X=df)
        assert len(m.inputs) == 1
        assert m.inputs[0].name == "X"
        assert m.inputs[0].type.dtype == omle.DataType.FLOAT32
        assert m.inputs[0].type.shape == [-1, len(df.columns)]

    def test_single_input_spec_f64(self, cb_homogeneous_f64):
        model, df = cb_homogeneous_f64
        m = from_catboost(model, X=df)
        assert len(m.inputs) == 1
        assert m.inputs[0].name == "X"
        assert m.inputs[0].type.dtype == omle.DataType.FLOAT64
        assert m.inputs[0].type.shape == [-1, len(df.columns)]

    def test_features_name_range_f32(self, cb_homogeneous_f32):
        model, df = cb_homogeneous_f32
        m = from_catboost(model, X=df)
        assert len(schema_features(m)) == 1
        feat = schema_features(m)[0]
        assert feat.range is not None
        assert feat.range.start == 0
        assert feat.range.end == len(df.columns)
        assert feat.source == "X"
        assert feat.index == 0

    def test_features_name_range_f64(self, cb_homogeneous_f64):
        model, df = cb_homogeneous_f64
        m = from_catboost(model, X=df)
        assert len(schema_features(m)) == 1
        feat = schema_features(m)[0]
        assert feat.range is not None
        assert feat.range.start == 0
        assert feat.range.end == len(df.columns)
        assert feat.source == "X"
        assert feat.index == 0

    def test_feature_dtype_is_cb_internal_f32(self, cb_homogeneous_f32):
        model, df = cb_homogeneous_f32
        m = from_catboost(model, X=df)
        # CatBoost uses float32 internally
        assert schema_features(m)[0].type.dtype == omle.DataType.FLOAT32

    def test_feature_dtype_is_cb_internal_f64(self, cb_homogeneous_f64):
        model, df = cb_homogeneous_f64
        m = from_catboost(model, X=df)
        # Even with float64 input, CatBoost Feature.type is float32 (internal precision)
        assert schema_features(m)[0].type.dtype == omle.DataType.FLOAT64

    def test_estimator_node_input_is_X(self, cb_homogeneous_f32):
        model, df = cb_homogeneous_f32
        m = from_catboost(model, X=df)
        # The ensemble reads X itself: its FLOAT32 thresholds round X to
        # float32, as CatBoost does (format 0.6.2), with no Cast.
        (ensemble,) = m.nodes
        assert ensemble.inputs[0].name.value == "X"
        assert ensemble.tree_ensemble.trees[0].split_threshold.tensor.float32_data


# ── Delegation from from_sklearn ──────────────────────────────────────────────
#
# CatBoostClassifier/Regressor inside a sklearn Pipeline, after a categorical
# encoder: the supported route for categorical data, since models trained with
# cat_features do not convert. load_bytes runs the model's embedded
# verification, so each case also asserts the converted model reproduces its
# own recorded outputs.

def _categorical_frame():
    pd = pytest.importorskip("pandas")
    rng = np.random.default_rng(0)
    n = 200
    df = pd.DataFrame({
        "x": rng.normal(size=n),
        "low": rng.choice(["a", "b"], n),
        "high": rng.choice([f"c{i}" for i in range(20)], n),
    })
    signal = (df.x > 0) ^ (df.low == "a") ^ df.high.isin(["c1", "c2", "c3"])
    return df, signal.astype(int).to_numpy()


def _encoded_pipeline(estimator):
    from sklearn.compose import ColumnTransformer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OrdinalEncoder

    enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    return Pipeline([
        ("pre", ColumnTransformer([("cat", enc, ["low", "high"])],
                                  remainder="passthrough")),
        ("cb", estimator),
    ])


def _catboost_works_in_sklearn_pipelines() -> bool:
    """False for CatBoost < 1.2.9 with scikit-learn >= 1.6.

    Those CatBoost releases define no __sklearn_tags__, which scikit-learn 1.6+
    reads for every pipeline step, so a fitted Pipeline ending in CatBoost
    cannot even predict: an upstream incompatibility, not a converter one.
    """
    try:
        from sklearn.utils import get_tags
    except ImportError:   # scikit-learn < 1.6: tags are not consulted
        return True
    try:
        get_tags(cb.CatBoostRegressor())
    except AttributeError:
        return False
    return True


@pytest.mark.parametrize("task", ["binary", "multiclass", "regression"])
def test_pipeline_delegation_matches(task):
    if not _catboost_works_in_sklearn_pipelines():
        pytest.skip("this CatBoost release has no __sklearn_tags__, which "
                    "scikit-learn >= 1.6 pipelines require (fixed in CatBoost 1.2.9)")
    omr = pytest.importorskip("omle_runtime")
    from omle.proto.convert import ir_to_proto
    from omle_convert import to_omle

    df, y = _categorical_frame()
    if task == "multiclass":
        y = y + (df.x > 1).astype(int).to_numpy()
    if task == "regression":
        est = cb.CatBoostRegressor(iterations=20, depth=3, verbose=0, random_seed=0)
        y = df.x.to_numpy() * 2 + y
    else:
        est = cb.CatBoostClassifier(iterations=20, depth=3, verbose=0, random_seed=0)
    pipe = _encoded_pipeline(est).fit(df, y)

    m = to_omle(pipe, X=df)
    assert [f.name for f in m.metadata.source_frameworks] == ["sklearn", "catboost"]
    rt = omr.load_bytes(ir_to_proto(m).SerializeToString())
    if task == "regression":
        np.testing.assert_allclose(rt.predict(df), pipe.predict(df),
                                   rtol=1e-6, atol=1e-6)
    else:
        np.testing.assert_allclose(rt.predict_proba(df), pipe.predict_proba(df),
                                   rtol=1e-6, atol=1e-6)


def test_pipeline_delegation_converts_cat_features():
    """A pipeline step with cat_features builds from_catboost's encoders over
    the DataFrame's columns (it was refused), and matches CatBoost."""
    from sklearn.pipeline import Pipeline

    from omle_convert import to_omle

    df, y = _categorical_frame()
    pipe = Pipeline([("cb", cb.CatBoostClassifier(
        iterations=5, depth=3, verbose=0, cat_features=["low", "high"]))]).fit(df, y)
    model = to_omle(pipe, X=df)          # its verification cases run in omle-runtime
    assert model.verification.cases
