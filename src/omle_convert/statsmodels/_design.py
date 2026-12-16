"""A statsmodels formula's design matrix, column by column.

Each column of the design matrix is a product of factors: numeric factors
(``x``, ``np.log(z)``) and, for each categorical factor, one column of its
contrast matrix, a value per level. That holds for patsy and formulaic alike;
only where they keep the terms, factors and contrasts differs. Columns come
out in the design matrix's order, which the converter then checks by
evaluating them against the engine's own design matrix.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np

from ._expr import (
    NumericFactor,
    UnsupportedFormulaError,
    categorical_variable,
    formulaic_numeric,
    patsy_numeric,
)


@dataclass
class Categorical:
    """One contrast column of a categorical factor: ``coding[i]`` is the
    column's value for ``levels[i]``."""
    variable: str
    levels: list
    coding: np.ndarray

    def evaluate(self, frame) -> np.ndarray:
        table = dict(zip(self.levels, self.coding.tolist(), strict=True))
        return np.array([table.get(v, np.nan) for v in frame[self.variable]], dtype=np.float64)


@dataclass
class DesignColumn:
    numeric: list = field(default_factory=list)       # NumericFactor, one column each
    categorical: list = field(default_factory=list)   # Categorical
    scale: float = 1.0

    @property
    def is_intercept(self) -> bool:
        return not self.numeric and not self.categorical and self.scale == 1.0

    def evaluate(self, frame) -> np.ndarray:
        out = np.full(len(frame), self.scale, dtype=np.float64)
        for f in self.numeric + self.categorical:
            out = out * f.evaluate(frame)
        return out


def _columns(choices: list, scale: float = 1.0) -> list:
    """The columns of one term: the product of its factors' columns, the
    left-most factor varying fastest, as both engines order them."""
    cols = []
    for reversed_combo in itertools.product(*reversed(choices)):
        combo = reversed_combo[::-1]
        cols.append(DesignColumn(
            numeric=[c for c in combo if isinstance(c, NumericFactor)],
            categorical=[c for c in combo if isinstance(c, Categorical)],
            scale=scale))
    return cols


def _patsy(design_info) -> list:
    cols = []
    for subterms in design_info.term_codings.values():
        for subterm in subterms:
            choices = []
            for factor in subterm.factors:
                info = design_info.factor_infos[factor]
                code = factor.name()
                if info.type == "categorical":
                    var = categorical_variable(code)
                    matrix = np.asarray(subterm.contrast_matrices[factor].matrix, dtype=np.float64)
                    levels = list(info.categories)
                    choices.append([Categorical(var, levels, matrix[:, k])
                                    for k in range(matrix.shape[1])])
                else:
                    choices.append(patsy_numeric(code, info.state.get("eval_code", code),
                                                 info.state.get("transforms") or {},
                                                 info.num_columns))
            cols += _columns(choices)
    return cols


def _formulaic(spec) -> list:
    transform_state = dict(getattr(spec, "transform_state", None) or {})
    cols = []
    for structure in spec.structure:
        start = len(cols)
        for scoped in structure.scoped_terms:
            choices = []
            for scoped_factor in scoped.factors:
                code = str(scoped_factor.factor.expr)
                kind, state = spec.encoder_state[code]
                kind = str(getattr(kind, "value", kind)).lower()
                if kind == "categorical":
                    var = categorical_variable(code)
                    cm = state["contrasts"].get_coding_matrix(reduced_rank=scoped_factor.reduced)
                    matrix = np.asarray(cm, dtype=np.float64)
                    choices.append([Categorical(var, list(cm.index), matrix[:, k])
                                    for k in range(matrix.shape[1])])
                elif kind == "numerical":
                    choices.append(formulaic_numeric(code, transform_state,
                                                     scoped_factor.reduced))
                else:
                    raise UnsupportedFormulaError(f"formula factor {code!r} of kind {kind!r}")
            cols += _columns(choices, float(scoped.scale))
        if len(cols) - start != len(structure.columns):
            raise UnsupportedFormulaError(
                f"formula term {structure.term}: {len(structure.columns)} columns, "
                f"{len(cols) - start} expected from its factors")
    return cols


def spec_columns(spec) -> list:
    """The design columns of a patsy DesignInfo or formulaic ModelSpec."""
    module = type(spec).__module__
    if module.startswith("patsy"):
        return _patsy(spec)
    if module.startswith("formulaic"):
        return _formulaic(spec)
    raise TypeError(f"unknown formula engine {type(spec).__qualname__} ({module})")


def design_spec(model):
    """The formula engine's spec of a formula model's design matrix (patsy's
    DesignInfo or formulaic's ModelSpec), or None for one fitted from arrays.
    GLMGam keeps its linear part's apart from the smoothers."""
    data = model.data
    spec = (getattr(model, "model_spec_linear", None) or getattr(model, "design_info_linear", None)
            or getattr(data, "model_spec", None) or getattr(data, "design_info", None))
    if spec is None or getattr(data, "frame", None) is None:
        return None
    return spec


def engine_matrix(spec, frame) -> np.ndarray:
    """The design matrix the formula engine itself makes of ``frame``."""
    if type(spec).__module__.startswith("patsy"):
        from patsy import dmatrix
        return np.asarray(dmatrix(spec, frame, return_type="matrix"), dtype=np.float64)
    return np.asarray(spec.get_model_matrix(frame), dtype=np.float64)


def design_columns(model):
    """The design columns of a formula model, or None for one fitted from arrays."""
    spec = design_spec(model)
    if spec is None:
        return None
    module = type(spec).__module__
    if module.startswith("patsy"):
        cols = _patsy(spec)
    elif module.startswith("formulaic"):
        cols = _formulaic(spec)
    else:
        raise TypeError(f"unknown formula engine {type(spec).__qualname__} ({module})")
    # GLMGam's exog goes on with the smoothers' bases after the formula's columns.
    width = int(getattr(model, "k_exog_linear", 0) or np.shape(model.exog)[1])
    if len(cols) != width:
        raise UnsupportedFormulaError(
            f"the formula gives {len(cols)} columns, the model has {width}")
    return cols
