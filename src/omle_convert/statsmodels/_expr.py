"""A formula factor's Python code as an omle.functions Expression.

patsy and formulaic both evaluate a numeric factor (``np.log(z)``,
``I(x ** 2)``, ``center(x)``, ``bs(x, df=4)``) as Python code over the data's
columns. The code is parsed, never evaluated: only names, numbers,
arithmetic, an allow-list of numpy functions, each with an exact
omle.functions counterpart, and the stateful transforms below are accepted.
A stateful transform's fitted state (a mean, a scale, spline knots) comes
from the formula engine. The same tree is also evaluated with numpy, which
the converter checks the lowered design matrix against.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass
from typing import Optional

import numpy as np

from omle.ir.expression import Expression
from omle.ir.types import Scalar

# numpy (or builtin) name -> omle.functions name.
_FUNCTIONS = {
    "log": "log", "log2": "log2", "log10": "log10", "log1p": "ln1p",
    "exp": "exp", "expm1": "expm1", "sqrt": "sqrt",
    "abs": "abs", "absolute": "abs", "fabs": "abs",
    "sin": "sin", "cos": "cos", "tan": "tan",
    "arcsin": "asin", "arccos": "acos", "arctan": "atan",
    "sinh": "sinh", "cosh": "cosh", "tanh": "tanh",
    "floor": "floor", "ceil": "ceil",
}
_BINARY = {ast.Add: ("add", np.add), ast.Sub: ("sub", np.subtract),
           ast.Mult: ("mul", np.multiply), ast.Div: ("div", np.divide),
           ast.Pow: ("pow", np.power)}
_MODULES = ("np", "numpy")
STATEFUL = ("center", "scale", "standardize", "bs", "cr", "cc", "cs", "poly")


class UnsupportedFormulaError(ValueError):
    pass


def _fail(code: str, why: str):
    raise UnsupportedFormulaError(
        f"formula factor {code!r}: {why}. Supported are column names, numbers, "
        f"+ - * / **, I(...), center, scale, standardize, bs, and numpy's "
        f"{', '.join(sorted(_FUNCTIONS))}.")


def _fn(name, *args):
    return Expression.from_apply(f"omle.functions.{name}", *args)


def _num(v: float):
    return Expression.from_literal(Scalar.float(float(v)))


def _function_name(node: ast.AST):
    """'log' for np.log / numpy.log, 'abs' for the builtin, 'I', or None."""
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) \
            and node.value.id in _MODULES:
        return node.attr
    if isinstance(node, ast.Name) and node.id in ("I", "abs"):
        return node.id
    return None


# ── Stateful transforms ─────────────────────────────────────────────────────


@dataclass
class Affine:
    """(x - center) / scale, either part optional: center, scale, standardize."""
    center: Optional[float]
    scale: Optional[float]
    columns: int = 1

    def expression(self, x, column):
        if self.center is not None:
            x = _fn("sub", x, _num(self.center))
        if self.scale is not None:
            x = _fn("div", x, _num(self.scale))
        return x

    def evaluate(self, x, column):
        if self.center is not None:
            x = x - self.center
        if self.scale is not None:
            x = x / self.scale
        return x


@dataclass
class BSpline:
    """The B-spline basis on ``knots`` (boundary knots repeated degree + 1
    times), computed by the Cox-de Boor recursion as formulaic computes it;
    patsy's splev agrees to rounding. ``fields`` are the basis functions the
    design matrix keeps, in order. ``extrapolation`` is formulaic's: outside
    [lower, upper], "raise" and "na" give null (patsy raises too), "clip"
    clips x, "zero" gives 0 and "extend" continues the end polynomials."""
    knots: list
    degree: int
    fields: list
    lower: float
    upper: float
    extrapolation: str = "raise"

    @property
    def columns(self):
        return len(self.fields)

    def _indicator(self, i):
        """B(i, 0) as (lo, hi, closed_hi), or None where it is always 0."""
        k, d = self.knots, self.degree
        last = len(k) - d - 2               # the last interval with a basis function
        lo, hi = k[i], k[i + 1]
        if self.extrapolation == "extend":
            lo = -np.inf if i == d else lo
            hi = np.inf if i == last else hi
        if not lo < hi and not (i == last and lo == hi):
            return None
        return lo, hi, i == last and self.extrapolation != "extend"

    def _recurse(self, i, d, x, ind, mul, add, sub, lit, alpha):
        if d == 0:
            return ind(i)
        k = self.knots
        left = self._recurse(i, d - 1, x, ind, mul, add, sub, lit, alpha)
        right = self._recurse(i + 1, d - 1, x, ind, mul, add, sub, lit, alpha)
        terms = []
        if left is not None and k[i + d] != k[i]:
            terms.append(mul(alpha(i, d), left))
        if right is not None:
            # (1 - alpha(i + 1, d)), alpha being 0 for coincident knots.
            factor = sub(lit(1.0), alpha(i + 1, d)) if k[i + d + 1] != k[i + 1] else None
            terms.append(right if factor is None else mul(factor, right))
        if not terms:
            return None
        return terms[0] if len(terms) == 1 else add(terms[0], terms[1])

    def expression(self, x, column):
        k = self.knots
        if self.extrapolation == "clip":
            x = _fn("clip", x, _num(self.lower), _num(self.upper))

        def ind(i):
            bounds = self._indicator(i)
            if bounds is None:
                return None
            lo, hi, closed = bounds
            conds = []
            if lo != -np.inf:
                conds.append(_fn("greater_or_equal", x, _num(lo)))
            if hi != np.inf:
                conds.append(_fn("less_or_equal" if closed else "less_than", x, _num(hi)))
            cond = conds[0] if len(conds) == 1 else _fn("and", *conds)
            return _fn("if", cond, _num(1.0), _num(0.0))

        def alpha(i, j):
            return _fn("div", _fn("sub", x, _num(k[i])), _num(k[i + j] - k[i]))

        b = self._recurse(self.fields[column], self.degree, x, ind,
                          lambda a, c: _fn("mul", a, c), lambda a, c: _fn("add", a, c),
                          lambda a, c: _fn("sub", a, c), _num, alpha)
        if b is None:
            b = _fn("mul", _num(0.0), x)    # identically 0, null where x is
        if self.extrapolation in ("raise", "na"):
            inside = _fn("and", _fn("greater_or_equal", x, _num(self.lower)),
                         _fn("less_or_equal", x, _num(self.upper)))
            b = _fn("if", inside, b, _num(float("nan")))
        return b

    def evaluate(self, x, column):
        k = self.knots
        x = np.asarray(x, dtype=np.float64)
        if self.extrapolation == "clip":
            x = np.clip(x, self.lower, self.upper)
        nan = np.isnan(x)

        def ind(i):
            bounds = self._indicator(i)
            if bounds is None:
                return None
            lo, hi, closed = bounds
            return ((x >= lo) & ((x <= hi) if closed else (x < hi))).astype(np.float64)

        def alpha(i, j):
            return (x - k[i]) / (k[i + j] - k[i])

        with np.errstate(all="ignore"):
            b = self._recurse(self.fields[column], self.degree, x, ind,
                              np.multiply, np.add, np.subtract, np.float64, alpha)
        b = np.zeros_like(x) if b is None else np.broadcast_to(b, x.shape).copy()
        if self.extrapolation in ("raise", "na"):
            b[(x < self.lower) | (x > self.upper)] = np.nan
        b[nan] = np.nan
        return b


@dataclass
class CubicRegression:
    """mgcv's cubic regression spline basis, natural (cr, cs) or cyclic (cc),
    as patsy and formulaic compute it: on knot interval j, column c is
    ajm Z[j,c] + ajp Z[j+1,c] + cjm (FZ)[j,c] + cjp (FZ)[j+1,c], the base
    functions of x as in their _compute_base_functions (the cubic parts
    dropped beyond the end knots, so the basis continues linearly there), F
    the spline's second-derivative map and Z the constraints' null space.
    A cyclic spline first maps x into the knots' period. ``extrapolation``
    is formulaic's; patsy extends."""
    knots: list
    cyclic: bool
    z: np.ndarray
    fz: np.ndarray
    extrapolation: str = "extend"
    lower: float = 0.0
    upper: float = 0.0

    @property
    def columns(self):
        return self.z.shape[1]

    def _pieces(self, column, x, ops):
        """(upper bound of the interval or None for the last, piece) per interval."""
        add, sub, mul, div, num, zero_if = ops
        k = self.knots
        n_free = len(k) - 1 if self.cyclic else len(k)
        last = len(k) - 2
        out = []
        for j in range(len(k) - 1):
            j1 = 0 if self.cyclic and j + 1 == n_free else j + 1
            h = k[j + 1] - k[j]
            xj1_x = sub(num(k[j + 1]), x)
            x_xj = sub(x, num(k[j]))
            ajm, ajp = div(xj1_x, num(h)), div(x_xj, num(h))
            cjm3 = div(mul(mul(xj1_x, xj1_x), xj1_x), num(6.0 * h))
            cjp3 = div(mul(mul(x_xj, x_xj), x_xj), num(6.0 * h))
            if j == last:
                cjm3 = zero_if(x, ">", k[-1], cjm3)
            if j == 0:
                cjp3 = zero_if(x, "<", k[0], cjp3)
            cjm = sub(cjm3, div(mul(num(h), xj1_x), num(6.0)))
            cjp = sub(cjp3, div(mul(num(h), x_xj), num(6.0)))
            terms = [(self.z[j, column], ajm), (self.z[j1, column], ajp),
                     (self.fz[j, column], cjm), (self.fz[j1, column], cjp)]
            piece = None
            for coef, base in terms:
                if coef == 0.0:
                    continue
                t = mul(num(coef), base)
                piece = t if piece is None else add(piece, t)
            out.append((None if j == last else k[j + 1], piece if piece is not None
                        else mul(num(0.0), x)))
        return out

    def expression(self, x, column):
        lb, ub = self.knots[0], self.knots[-1]
        if self.extrapolation == "clip":
            x = _fn("clip", x, _num(self.lower), _num(self.upper))
        raw = x
        if self.cyclic:
            period = _num(ub - lb)
            x = _fn("if", _fn("greater_than", x, _num(ub)),
                    _fn("add", _num(lb), _fn("mod", _fn("sub", x, _num(ub)), period)),
                    _fn("if", _fn("less_than", x, _num(lb)),
                        _fn("sub", _num(ub), _fn("mod", _fn("sub", _num(lb), x), period)), x))

        def zero_if(v, op, bound, e):
            cond = _fn("greater_than" if op == ">" else "less_than", v, _num(bound))
            return _fn("if", cond, _num(0.0), e)
        ops = (lambda a, b: _fn("add", a, b), lambda a, b: _fn("sub", a, b),
               lambda a, b: _fn("mul", a, b), lambda a, b: _fn("div", a, b), _num, zero_if)
        pieces = self._pieces(column, x, ops)
        expr = pieces[-1][1]
        for bound, piece in reversed(pieces[:-1]):
            expr = _fn("if", _fn("less_or_equal", x, _num(bound)), piece, expr)
        outside = _fn("or", _fn("less_than", raw, _num(self.lower)),
                      _fn("greater_than", raw, _num(self.upper)))
        if self.extrapolation in ("raise", "na"):
            expr = _fn("if", outside, _num(float("nan")), expr)
        elif self.extrapolation == "zero":
            expr = _fn("if", outside, _num(0.0), expr)
        return expr

    def evaluate(self, x, column):
        k = np.asarray(self.knots)
        x = np.asarray(x, dtype=np.float64)
        if self.extrapolation == "clip":
            x = np.clip(x, self.lower, self.upper)
        raw = x
        if self.cyclic:
            lb, ub = k[0], k[-1]
            x = np.where(x > ub, lb + np.mod(x - ub, ub - lb),
                         np.where(x < lb, ub - np.mod(lb - x, ub - lb), x))

        def zero_if(v, op, bound, e):
            return np.where((v > bound) if op == ">" else (v < bound), 0.0, e)
        ops = (np.add, np.subtract, np.multiply, np.divide, np.float64, zero_if)
        with np.errstate(all="ignore"):
            pieces = self._pieces(column, x, ops)
            j = np.clip(np.searchsorted(k, x) - 1, 0, len(k) - 2)
            out = np.full(x.shape, np.nan)
            for i, (_, piece) in enumerate(pieces):
                out = np.where(j == i, np.broadcast_to(piece, x.shape), out)
        out[np.isnan(x)] = np.nan
        outside = (raw < self.lower) | (raw > self.upper)
        if self.extrapolation in ("raise", "na"):
            out[outside] = np.nan
        elif self.extrapolation == "zero":
            out[outside] = 0.0
        return out


def _cubic_regression(module, knots, constraints, cyclic, **kw) -> CubicRegression:
    """F and Z from the engine's own functions (patsy's or formulaic's)."""
    knots = np.asarray(knots, dtype=np.float64)
    f = (module._get_cyclic_f if cyclic else module._get_natural_f)(knots)
    n = f.shape[0]
    z = (np.eye(n) if constraints is None else
         module._absorb_constraints(np.eye(n), np.atleast_2d(np.asarray(constraints, dtype=float))))
    return CubicRegression(knots.tolist(), cyclic, z, f @ z, **kw)


@dataclass
class OrthogonalPolynomial:
    """formulaic's poly: P0 = 1, P_i = (x - alpha_{i-1}) P_{i-1} -
    beta_{i-1} P_{i-2}, beta_k = norm_k / norm_{k-1}, each P_i divided by
    sqrt(norm_i); columns P_1..P_degree. ``raw``: x, x^2, ..."""
    degree: int
    alpha: dict
    norms2: dict
    raw: bool = False

    @property
    def columns(self):
        return self.degree

    def _p(self, i, x, ops):
        sub, mul, num = ops
        if self.raw:
            return None
        polys = [num(1.0)]
        for d in range(1, i + 1):
            p = mul(sub(x, num(self.alpha[d - 1])), polys[d - 1])
            if d >= 2:
                p = sub(p, mul(num(self.norms2[d - 1] / self.norms2[d - 2]), polys[d - 2]))
            polys.append(p)
        return polys[i]

    def expression(self, x, column):
        i = column + 1
        if self.raw:
            return _fn("pow", x, _num(i))
        p = self._p(i, x, (lambda a, b: _fn("sub", a, b), lambda a, b: _fn("mul", a, b), _num))
        return _fn("div", p, _num(np.sqrt(self.norms2[i])))

    def evaluate(self, x, column):
        i = column + 1
        if self.raw:
            return np.power(x, i)
        return self._p(i, x, (np.subtract, np.multiply, np.float64)) / np.sqrt(self.norms2[i])


def _literal_kwargs(call: ast.Call, code: str) -> dict:
    try:
        return {kw.arg: ast.literal_eval(kw.value) for kw in call.keywords}
    except ValueError:
        _fail(code, "a transform argument is not a literal")


def patsy_transform(obj, call: ast.Call, code: str):
    """A patsy stateful-transform object, called as in ``call``."""
    kw = _literal_kwargs(call, code)
    name = type(obj).__name__
    if name == "Center":
        return Affine(float(np.asarray(obj._sum / obj._count).ravel()[0]), None)
    if name == "Standardize":
        center = float(np.asarray(obj.current_mean).ravel()[0]) if kw.get("center", True) else None
        scale = (float(np.sqrt(np.asarray(obj.current_M2) / (obj.current_n - kw.get("ddof", 0)))
                       .ravel()[0]) if kw.get("rescale", True) else None)
        return Affine(center, scale)
    if name == "BS":
        knots = sorted(float(v) for v in obj._all_knots)
        n = len(knots) - obj._degree - 1
        fields = [i for i in range(n) if i > 0 or kw.get("include_intercept", False)]
        return BSpline(knots, int(obj._degree), fields, knots[0], knots[-1])
    if name in ("CR", "CC"):
        from patsy import mgcv_cubic_splines as module
        knots = np.asarray(obj._all_knots, dtype=np.float64)
        return _cubic_regression(module, knots, getattr(obj, "_constraints", None),
                                 bool(obj._cyclic), lower=float(knots[0]),
                                 upper=float(knots[-1]))
    _fail(code, f"the stateful transform {name} is not supported yet")


def formulaic_transform(name: str, state: dict, call: ast.Call, code: str, reduced: bool):
    """A formulaic stateful transform from its fitted state."""
    kw = _literal_kwargs(call, code)
    if name in ("center", "scale", "standardize"):
        def value(v):
            return None if v is None else float(np.asarray(v).ravel()[0])
        return Affine(value(state.get("center")), value(state.get("scale")))
    if name == "bs":
        knots = [float(v) for v in state["knots"]]
        degree = int(kw.get("degree", 3))
        intercept = bool(kw.get("include_intercept", False))
        n = len(knots) - degree - 1
        fields = [i for i in range(n) if i > 0 or intercept]
        if reduced and intercept:
            fields = [i for i in fields if i != 0]          # formulaic's drop_field=0
        extrapolation = str(getattr(kw.get("extrapolation", "raise"), "value",
                                    kw.get("extrapolation", "raise"))).lower()
        return BSpline(knots, degree, fields, float(state["lower_bound"]),
                       float(state["upper_bound"]), extrapolation)
    if name in ("cr", "cc", "cs"):
        from formulaic.transforms import cubic_spline as module
        knots = np.asarray(state["knots"], dtype=np.float64)
        extrapolation = str(getattr(kw.get("extrapolation", "extend"), "value",
                                    kw.get("extrapolation", "extend"))).lower()
        return _cubic_regression(module, knots, state.get("constraints"),
                                 bool(state.get("cyclic", name == "cc")),
                                 extrapolation=extrapolation,
                                 lower=float(state.get("lower_bound", knots[0])),
                                 upper=float(state.get("upper_bound", knots[-1])))
    if name == "poly":
        degree = int(kw.get("degree", 1))
        if kw.get("raw", False):
            return OrthogonalPolynomial(degree, {}, {}, raw=True)
        return OrthogonalPolynomial(degree, {int(k): float(v) for k, v in state["alpha"].items()},
                                    {int(k): float(v) for k, v in state["norms2"].items()})
    _fail(code, f"the stateful transform {name} is not supported yet")


# ── Numeric factors ─────────────────────────────────────────────────────────


class NumericFactor:
    """One column of a numeric factor: its parsed code, the columns it reads,
    and the stateful transforms its calls stand for (keyed by call node)."""

    def __init__(self, code: str, tree=None, transforms: Optional[dict] = None, column: int = 0,
                 rename: Optional[dict] = None):
        self.code = code
        self.rename = rename or {}
        if tree is None:
            try:
                tree = ast.parse(code, mode="eval").body
            except SyntaxError:
                _fail(code, "not a Python expression")
        self.tree = tree
        self.transforms = transforms or {}
        self.column = column
        self.variables: list[str] = []
        self._check(self.tree)

    def _check(self, node):
        code = self.code
        if isinstance(node, ast.Call) and id(node) in self.transforms:
            if len(node.args) != 1:
                _fail(code, "a stateful transform must take one data argument")
            self._check(node.args[0])
        elif isinstance(node, ast.Name):
            name = self.rename.get(node.id, node.id)
            if name not in self.variables:
                self.variables.append(name)
        elif isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                _fail(code, f"the constant {node.value!r} is not a number")
        elif isinstance(node, ast.BinOp):
            if type(node.op) not in _BINARY:
                _fail(code, f"the operator {type(node.op).__name__} is not supported")
            self._check(node.left)
            self._check(node.right)
        elif isinstance(node, ast.UnaryOp):
            if not isinstance(node.op, (ast.USub, ast.UAdd)):
                _fail(code, f"the operator {type(node.op).__name__} is not supported")
            self._check(node.operand)
        elif isinstance(node, ast.Call):
            name = _function_name(node.func)
            if name is None or (name not in _FUNCTIONS and name != "I"):
                _fail(code, f"{ast.unparse(node.func)}() is not supported")
            if len(node.args) != 1 or node.keywords:
                _fail(code, f"{ast.unparse(node.func)}() must take one argument")
            self._check(node.args[0])
        else:
            _fail(code, f"{type(node).__name__} is not supported")

    @property
    def is_column(self) -> bool:
        """Whether the factor is just one of the data's columns."""
        return isinstance(self.tree, ast.Name) and not self.rename

    def to_expression(self) -> Expression:
        def build(node):
            if isinstance(node, ast.Call) and id(node) in self.transforms:
                return self.transforms[id(node)].expression(build(node.args[0]), self.column)
            if isinstance(node, ast.Name):
                return Expression.from_ref(self.rename.get(node.id, node.id))
            if isinstance(node, ast.Constant):
                return _num(node.value)
            if isinstance(node, ast.BinOp):
                return _fn(_BINARY[type(node.op)][0], build(node.left), build(node.right))
            if isinstance(node, ast.UnaryOp):
                inner = build(node.operand)
                return _fn("neg", inner) if isinstance(node.op, ast.USub) else inner
            name = _function_name(node.func)
            inner = build(node.args[0])
            return inner if name == "I" else _fn(_FUNCTIONS[name], inner)
        return build(self.tree)

    def evaluate(self, frame) -> np.ndarray:
        def ev(node):
            if isinstance(node, ast.Call) and id(node) in self.transforms:
                inner = np.broadcast_to(ev(node.args[0]), (len(frame),)).astype(np.float64)
                return self.transforms[id(node)].evaluate(inner, self.column)
            if isinstance(node, ast.Name):
                return np.asarray(frame[self.rename.get(node.id, node.id)], dtype=np.float64)
            if isinstance(node, ast.Constant):
                return np.float64(node.value)
            if isinstance(node, ast.BinOp):
                return _BINARY[type(node.op)][1](ev(node.left), ev(node.right))
            if isinstance(node, ast.UnaryOp):
                v = ev(node.operand)
                return -v if isinstance(node.op, ast.USub) else v
            name = _function_name(node.func)
            v = ev(node.args[0])
            if name == "I":
                return v
            return np.abs(v) if name in ("abs", "absolute", "fabs") else getattr(np, name)(v)
        with np.errstate(all="ignore"):
            return np.broadcast_to(ev(self.tree), (len(frame),)).astype(np.float64)


def patsy_numeric(code: str, eval_code: str, objects: dict, num_columns: int) -> list:
    """The columns of a patsy numeric factor. patsy rewrites each stateful
    call ``f(x)`` to ``_patsy_stobjN__f__.transform(x)``; ``objects`` are
    those transform objects by name."""
    try:
        tree = ast.parse(eval_code if objects else code, mode="eval").body
    except SyntaxError:
        _fail(code, "not a Python expression")
    transforms, columns = {}, 1
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) \
                and node.func.attr == "transform" and isinstance(node.func.value, ast.Name) \
                and node.func.value.id in objects:
            t = patsy_transform(objects[node.func.value.id], node, code)
            transforms[id(node)] = t
            columns = max(columns, t.columns)
    if columns != num_columns:
        _fail(code, f"{num_columns} columns, of which {columns} are understood")
    return [NumericFactor(code, tree, transforms, k) for k in range(columns)]


def formulaic_numeric(code: str, transform_state: dict, reduced: bool) -> list:
    """The columns of a formulaic numeric factor. formulaic keeps a state per
    stateful call, keyed by the call's code: the whole factor's, or a part's
    (``center(x)`` in ``I(center(x) * 2)``)."""
    try:
        tree = ast.parse(code, mode="eval").body
    except SyntaxError:
        _fail(code, "not a Python expression")
    transforms, columns = {}, 1
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
                and node.func.id in STATEFUL:
            key = code if node is tree and code in transform_state else ast.unparse(node)
            if key not in transform_state:
                _fail(code, f"no fitted state for {ast.unparse(node)}")
            t = formulaic_transform(node.func.id, transform_state[key], node, code,
                                    reduced and node is tree)
            if t.columns > 1 and node is not tree:
                _fail(code, f"{ast.unparse(node)} has several columns and must be the whole factor")
            transforms[id(node)] = t
            columns = max(columns, t.columns)
    return [NumericFactor(code, tree, transforms, k) for k in range(columns)]


def categorical_variable(code: str) -> str:
    """The column a categorical factor reads: ``g`` for ``g``, ``C(g)`` or
    ``C(g, Treatment('b'))``. The levels and contrasts come from the formula
    engine's fitted state, not from the code."""
    try:
        node = ast.parse(code, mode="eval").body
    except SyntaxError:
        node = None
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "C" \
            and node.args:
        node = node.args[0]
    if isinstance(node, ast.Name):
        return node.id
    raise UnsupportedFormulaError(
        f"categorical factor {code!r}: only a column name, or C() of one, is supported")
