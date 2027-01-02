"""omle-convert: converters from popular ML frameworks to the OMLE format."""
from __future__ import annotations

import warnings
from pathlib import Path

from omle_convert._warnings import ConversionError, ConversionWarning
from omle_convert.catboost import from_catboost, from_catboost_file
from omle_convert.lightgbm import from_lightgbm, from_lightgbm_text
from omle_convert.sklearn import from_sklearn
from omle_convert.spark import from_spark, from_spark_live
from omle_convert.statsmodels import from_statsmodels
from omle_convert.xgboost import from_xgboost, from_xgboost_json

__all__ = [
    "to_omle",
    "export_omle",
    "convert_with_report",
    "conversion_report",
    "ConversionWarning",
    "ConversionError",
    "from_xgboost", "from_xgboost_json",
    "from_lightgbm", "from_lightgbm_text",
    "from_sklearn",
    "from_catboost", "from_catboost_file",
    "from_spark", "from_spark_live",
    "from_statsmodels",
]
# The installed distribution's version, the same value written into every
# model's ModelMetadata.producer_version; never a literal.
from ._common import _producer_version as _pv  # noqa: E402

__version__ = _pv()
del _pv


def to_omle(model, *, strict: bool = False, check: bool = True, **kwargs):
    """Convert a model to OMLE format, auto-detecting the framework.

    Accepts either a live model object or a file path (str/Path).

    Supported objects:
    - any sklearn BaseEstimator or Pipeline, including XGBClassifier and LGBMClassifier
    - xgboost.Booster (raw booster, not wrapped in sklearn API)
    - lightgbm.Booster (raw booster, not wrapped in sklearn API)
    - fitted statsmodels results (see ``from_statsmodels``)

    Supported file paths (by extension):
    - ``.json``  → XGBoost JSON model
    - ``.ubj``   → XGBoost binary (ubj)
    - ``.bin`` / ``.txt`` → LightGBM text model
    - directory  → Spark saved model / saved pipeline (auto-detected)

    Extra keyword arguments are forwarded to the underlying converter.

    strict:
        Raise each ``ConversionWarning`` as an error: a stage or output the
        converted model leaves out, or a setting the runtimes evaluate another
        way. Off by default, when they are warnings.
    check:
        When omle-runtime is installed and the model carries verification
        cases (the source model's outputs on the sample given as ``X`` or
        ``dataset``), load it into omle-runtime, which runs them, and raise
        ``ConversionError`` if an output differs. On by default; without
        omle-runtime or a sample there is nothing to check against.
    """
    with warnings.catch_warnings():
        if strict:
            warnings.simplefilter("error", ConversionWarning)
        if isinstance(model, (str, Path)):
            result = _convert_from_path(model, **kwargs)
        else:
            result = _convert_object(model, **kwargs)
    if check:
        _check_with_runtime(result)
    return result


def export_omle(model, path, *, strict: bool = False, check: bool = True, **kwargs) -> None:
    """Export *model* to an OMLE file at *path*.

    If *model* is already an ``OMLEModel`` it is saved directly.
    Otherwise it is converted via ``to_omle`` first, with *strict* and *check*.
    """
    import omle
    if not isinstance(model, omle.OMLEModel):
        model = to_omle(model, strict=strict, check=check, **kwargs)
    omle.save(model, path)


def _check_with_runtime(model) -> None:
    """Run *model*'s verification cases in omle-runtime, if both are there.

    omle-runtime runs them when it loads a model, and refuses it when an
    output differs: that is a converter bug, raised as ConversionError. A load
    that fails for another reason (an omle-runtime too old for the model's
    format, say) is not the converter's to judge; it is a warning."""
    verification = getattr(model, "verification", None)
    if verification is None or not getattr(verification, "cases", None):
        return
    _check_declared_outputs(model)
    try:
        import omle_runtime
    except ImportError:
        return
    from omle.proto.convert import ir_to_proto
    try:
        omle_runtime.load_bytes(ir_to_proto(model).SerializeToString())
    except RuntimeError as e:
        if "verification case" in str(e):
            raise ConversionError(
                "the converted model does not reproduce the source model's outputs "
                f"on its verification cases: {e}") from e
        warnings.warn(f"could not check the converted model with omle-runtime: {e}",
                      RuntimeWarning, stacklevel=3)



# Sample-data argument names differ by framework: the array-based converters take
# ``X`` (scikit-learn's convention), the PySpark ones take ``dataset``
# (``fit(dataset)`` / ``transform(dataset)``). Each is idiomatic where it is used,
# but the unified entry points auto-detect the framework, so requiring the caller
# to already know which spelling applies would defeat the point. Accept either
# here and forward whichever the resolved converter declares.
_SAMPLE_ALIASES = ("X", "dataset")


def _sample_kwarg(kwargs: dict, wanted: str) -> dict:
    """Rename the sample-data kwarg to *wanted*.

    The destination is named explicitly rather than discovered by inspecting the
    target's signature: converters get monkey-patched in places (the test suite
    wraps them for instrumentation), and a wrapper's ``(*args, **kwargs)``
    signature would make introspection silently find nothing.
    """
    given = [k for k in _SAMPLE_ALIASES if k in kwargs]
    if not given:
        return kwargs
    if len(given) > 1:
        raise TypeError(
            "Pass either 'X' or 'dataset' for sample data, not both."
        )
    if given[0] == wanted:
        return kwargs
    kwargs = dict(kwargs)
    kwargs[wanted] = kwargs.pop(given[0])
    return kwargs


def _convert_object(model, **kwargs):
    """Dispatch a live model object to the right converter."""
    module = type(model).__module__ or ""
    cls_name = type(model).__name__

    # sklearn (includes XGBClassifier, LGBMClassifier which are BaseEstimators)
    try:
        from sklearn.base import BaseEstimator
        if isinstance(model, BaseEstimator):
            return from_sklearn(model, **_sample_kwarg(kwargs, "X"))
    except ImportError:
        pass

    # CatBoost (CatBoostClassifier/Regressor/CatBoost are not sklearn BaseEstimators
    # when catboost is not installed alongside sklearn, but handle both cases)
    if module.startswith("catboost"):
        return from_catboost(model, **_sample_kwarg(kwargs, "X"))

    # xgboost Booster (not a BaseEstimator)
    if module.startswith("xgboost"):
        return from_xgboost(model, **_sample_kwarg(kwargs, "X"))

    # lightgbm Booster (not a BaseEstimator)
    if module.startswith("lightgbm"):
        return from_lightgbm(model, **_sample_kwarg(kwargs, "X"))

    # statsmodels results (what model.fit() returns)
    if module.startswith("statsmodels") and hasattr(model, "params") and hasattr(model, "model"):
        return from_statsmodels(model, **_sample_kwarg(kwargs, "X"))

    # live PySpark PipelineModel or single estimator
    if module.startswith("pyspark"):
        return from_spark_live(model, **_sample_kwarg(kwargs, "dataset"))

    raise TypeError(
        f"Cannot auto-detect converter for {cls_name} (module={module!r}). "
        "Use a specific from_* function instead."
    )


def _convert_from_path(path, **kwargs):
    """Dispatch a file path to the right converter by extension / content."""
    p = Path(path)

    if p.is_dir():
        return from_spark(str(p), **kwargs)

    suffix = p.suffix.lower()

    if suffix in {".bin", ".txt"}:
        return from_lightgbm_text(str(p), **_sample_kwarg(kwargs, "X"))

    if suffix in {".pkl", ".pickle", ".joblib"}:
        try:
            import joblib
            obj = joblib.load(p)
        except ImportError:
            import pickle
            with open(p, "rb") as f:
                obj = pickle.load(f)
        return _convert_object(obj, **kwargs)

    if suffix == ".cbm":
        return from_catboost_file(str(p), **_sample_kwarg(kwargs, "X"))

    if suffix in {".json", ".ubj"}:
        # Both frameworks use `.json`, so dispatch on a top-level key: CatBoost
        # writes "oblivious_trees", XGBoost writes "learner".
        #
        # The whole file is scanned, not a fixed prefix: CatBoost emits
        # "features_info" first and "oblivious_trees" only tens of kilobytes in,
        # so a prefix peek misses it and silently routes to the wrong loader.
        if suffix == ".json":
            try:
                raw = p.read_bytes()
                if b'"oblivious_trees"' in raw:
                    return from_catboost_file(str(p), **_sample_kwarg(kwargs, "X"))
                if b'"learner"' in raw or b'"objective"' in raw:
                    return from_xgboost_json(str(p), **_sample_kwarg(kwargs, "X"))
            except Exception:
                pass
        return from_xgboost_json(str(p), **_sample_kwarg(kwargs, "X"))

    raise ValueError(
        f"Cannot auto-detect converter for path {str(p)!r} (suffix={suffix!r}). "
        "Use a specific from_* function instead."
    )


def _check_declared_outputs(model) -> None:
    """Each verification case's expected outputs against the outputs the model
    declares: every one a declared output, of its kind (string or number), its
    columns as many as the declaration says where it says. A mismatch means
    the model declares what it does not give; ConversionError."""
    import omle
    declared = {o.name: o for o in model.outputs}
    for n, case in enumerate(model.verification.cases):
        for ref in case.expected_outputs:
            entry = model.get_tensor_entry(ref.id)
            tensor = entry.dense if entry is not None else None
            if tensor is None:
                continue
            spec = declared.get(tensor.name)
            if spec is None:
                raise ConversionError(f"verification case {n}: output {tensor.name!r} is not an "
                                      f"output of the model ({sorted(declared)})")
            if spec.type is None or tensor.type is None:
                continue
            is_str = {tensor.type.dtype == omle.DataType.STRING,
                      spec.type.dtype == omle.DataType.STRING}
            if len(is_str) > 1:
                raise ConversionError(f"verification case {n}: output {tensor.name!r} holds "
                                      f"{tensor.type.dtype.name}, declared {spec.type.dtype.name}")
            want, got = list(spec.type.shape or []), list(tensor.type.shape or [])
            width = lambda shape: 1 if len(shape) < 2 else shape[-1]  # noqa: E731
            if want and got and width(want) > 0 and width(got) > 0 and width(want) != width(got):
                raise ConversionError(f"verification case {n}: output {tensor.name!r} has "
                                      f"{width(got)} columns, declared {width(want)}")


def conversion_report(model, conversion_warnings=()) -> dict:
    """A machine-readable account of a conversion: what the model was converted
    from, part by part, and what the conversion left out or may compute
    differently.

    - ``converted``: one entry per source part (a pipeline step or stage),
      from each node's ``omle.source.*`` metadata: its framework, class, step
      or uid, and the nodes it became.
    - ``warnings``: the ConversionWarnings raised (a stage or output left out,
      a setting the runtimes evaluate another way), each with its message.
    - ``verification_cases``: how many cases the model carries, which
      ``to_omle`` checks in omle-runtime.
    """
    parts: dict = {}
    for node in model.nodes:
        md = dict(getattr(node, "metadata", None) or {})
        key = (md.get("omle.source.framework", ""), md.get("omle.source.class", ""),
               md.get("omle.source.step") or md.get("omle.source.uid", ""))
        part = parts.setdefault(key, {"framework": key[0], "class": key[1], "step": key[2],
                                      "nodes": []})
        part["nodes"].append(node.name)
    verification = getattr(model, "verification", None)
    return {
        "converted": list(parts.values()),
        "warnings": [{"category": type(w.message).__name__, "message": str(w.message)}
                     for w in conversion_warnings],
        "verification_cases": len(getattr(verification, "cases", None) or []),
    }


def convert_with_report(model, **kwargs):
    """to_omle(model, **kwargs), and its conversion_report: (model, report).
    The ConversionWarnings are collected into the report, and still raised as
    warnings (or, with strict=True, as the error)."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConversionWarning)
        result = to_omle(model, **kwargs)
    for w in caught:
        warnings.warn_explicit(w.message, w.category, w.filename, w.lineno)
    return result, conversion_report(
        result, [w for w in caught if issubclass(w.category, ConversionWarning)])
