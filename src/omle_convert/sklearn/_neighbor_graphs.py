"""Transformers that read a row's nearest training points: Isomap,
LocallyLinearEmbedding, KNeighborsTransformer, RadiusNeighborsTransformer.

The KNN operator averages its neighbours' targets; the m-th nearest
neighbour's targets are m times the mean of the m nearest less m - 1 times
the mean of the m - 1 nearest. With the training coordinates among the
targets that gives each neighbour's point (and so its distance to the row),
and with other per-training-row values (Isomap's geodesic distances, LLE's
embedding, one-hot row indicators) whatever the transform reads from it.
Only the set of the k nearest matters to each of these transforms, not their
order, so ties among them change nothing; a tie at the k-th place may pick a
different point than scikit-learn's tree does.
"""
from __future__ import annotations

import numpy as np

import omle

from ._builder import Builder, _node_inputs
from ._more import _core, _derive, _fn, _linear, _num, _ref
from ._neighbors import in_metric_space, metric_space

_F64 = omle.DataType.FLOAT64


_ZERO_NORM = float(10 * np.finfo(np.float64).eps)


def _cosine_space(builder: Builder, b: str, x, fit_x: np.ndarray, owner: str):
    """For the cosine metric: the rows and training rows normalised (where
    euclidean distance orders neighbours as cosine distance does), and
    |x_hat|^2 per row, 1 or 0 for an all-zero row."""
    norms = np.linalg.norm(fit_x, axis=1)
    if (norms < _ZERO_NORM).any():
        raise NotImplementedError(f"{owner} with metric='cosine' and an all-zero training row")
    d = fit_x.shape[1]
    normed = builder.unique_name(f"{b}_normed")
    builder.add_node(omle.Node(
        name=normed, domain="omle.feature", op="Normalizer", inputs=_node_inputs(x),
        outputs=[omle.NodeOutput(name=normed, type=omle.TensorType(dtype=_F64, shape=[-1, d]))],
        attributes=[omle.Attribute(name="norm", s="l2"),
                    omle.Attribute(name="zero_threshold", f64=_ZERO_NORM)]))
    sq = _derive(builder, f"{b}_normed_sq", _fn("mul", _ref(normed), _ref(normed)), [normed],
                 shape=(-1, d))
    return normed, fit_x / norms[:, np.newaxis], _linear(builder, f"{b}_normed_n2", sq, np.ones(d))


def _cosine_distance(builder: Builder, b: str, euclid: str, n2: str, shape) -> str:
    """1 - x_hat . y_hat = (|x_hat - y_hat|^2 + 1 - |x_hat|^2) / 2 for a unit
    y_hat, clipped to [0, 2] as scikit-learn's cosine_distances."""
    return _derive(builder, f"{b}_cosine", _fn("clip", _fn("mul", _num(0.5), _fn(
        "sub", _fn("add", _fn("mul", _ref(euclid), _ref(euclid)), _num(1)), _ref(n2))),
        _num(0), _num(2)), [euclid, n2], shape=shape)


# Sparse training points are stored dense: at most this many values.
_MAX_DENSE = 10_000_000


def _fit_points(nbrs, owner: str) -> np.ndarray:
    """The training points, dense. scikit-learn searches sparse ones by brute
    force with the expanded |x|^2 - 2 x.y + |y|^2 euclidean form, so its
    distances there differ from the exact ones by about 1e-8."""
    import scipy.sparse as sp
    fit_x = nbrs._fit_X
    if sp.issparse(fit_x):
        if fit_x.shape[0] * fit_x.shape[1] > _MAX_DENSE:
            raise NotImplementedError(
                f"{owner} fitted on sparse data of shape {fit_x.shape}: its training points "
                f"are stored dense, and that is more than {_MAX_DENSE:,} values")
        fit_x = fit_x.toarray()
    return np.asarray(fit_x, dtype=np.float64)


def _knn_mean(builder: Builder, base: str, x, fit_x, targets, k: int, metric: str, p: float):
    """The mean of the k nearest training rows' targets, [N, T]."""
    targets = np.asarray(targets, dtype=np.float64)
    out = builder.unique_name(base)
    attrs = [
        builder.tensor_attr("train_features", f"{base}_X", fit_x),
        builder.tensor_attr("train_targets", f"{base}_y", targets),
        omle.Attribute(name="task_type", s="regression"),
        omle.Attribute(name="task", s="regression"),
        omle.Attribute(name="metric", s=metric),
        omle.Attribute(name="weights", s="uniform"),
        omle.Attribute(name="neighbor_mode", s="k_neighbors"),
        omle.Attribute(name="n_neighbors", i=int(k)),
    ]
    if metric == "minkowski":
        attrs += [omle.Attribute(name="metric_param_names", strings=["p"]),
                  builder.tensor_attr("metric_param_values", f"{base}_p", np.asarray([p])),
                  omle.Attribute(name="p", f64=p)]
    builder.add_node(omle.Node(
        name=out, domain="omle.ml", op="KNN", inputs=_node_inputs(x),
        outputs=[omle.NodeOutput(name=out, role=omle.OutputRole.INTERMEDIATE,
                                 type=omle.TensorType(dtype=_F64, shape=[-1, targets.shape[1]]))],
        attributes=attrs))
    return out


def _distance(builder: Builder, base: str, x, point, d: int, metric: str, p: float) -> str:
    """The distance, [N], between each row of x and of point (both [N, d])."""
    if metric == "haversine":
        # The great-circle distance on the unit sphere of [latitude, longitude]
        # in radians, in scikit-learn's order of operations.
        col = lambda t, j, n: _core(builder, "TakeSlots", f"{base}_{n}", [t],  # noqa: E731
                                    [omle.Attribute(name="indices", ints=[j])])
        la, lo = col(x, 0, "lat"), col(x, 1, "lon")
        pla, plo = col(point, 0, "plat"), col(point, 1, "plon")
        s_lat = _fn("sin", _fn("mul", _num(0.5), _fn("sub", _ref(la), _ref(pla))))
        s_lon = _fn("sin", _fn("mul", _num(0.5), _fn("sub", _ref(lo), _ref(plo))))
        inner = _fn("add", _fn("mul", s_lat, s_lat),
                    _fn("mul", _fn("mul", _fn("cos", _ref(la)), _fn("cos", _ref(pla))),
                        _fn("mul", s_lon, s_lon)))
        return _derive(builder, f"{base}_dist", _fn("mul", _num(2.0), _fn("asin", _fn("sqrt", inner))),
                       [la, lo, pla, plo])
    diff = _core(builder, "WeightedSum", f"{base}_diff", [x, point],
                 [omle.Attribute(name="weights", float64s=[1.0, -1.0])], shape=(-1, d))
    if metric == "chebyshev":
        absd = _derive(builder, f"{base}_abs", _fn("abs", _ref(diff)), [diff], shape=(-1, d))
        if d == 1:
            return absd
        cols = [_core(builder, "TakeSlots", f"{base}_abs{j}", [absd],
                      [omle.Attribute(name="indices", ints=[j])]) for j in range(d)]
        return _core(builder, "Max", f"{base}_dist", cols)
    if metric == "cosine":
        raise NotImplementedError("cosine distance to the neighbours")
    if metric == "euclidean":
        term = _fn("mul", _ref(diff), _ref(diff))
    elif metric == "manhattan":
        term = _fn("abs", _ref(diff))
    else:
        term = _fn("pow", _fn("abs", _ref(diff)), _num(p))
    terms = _derive(builder, f"{base}_terms", term, [diff], shape=(-1, d))
    total = _linear(builder, f"{base}_sum", terms, np.ones(d))
    if metric == "manhattan":
        return total
    root = _fn("sqrt", _ref(total)) if metric == "euclidean" else \
        _fn("pow", _ref(total), _num(1.0 / p))
    return _derive(builder, f"{base}_dist", root, [total])


def _neighbors(builder: Builder, base: str, x, nbrs, extra, k: int, owner: str):
    """For m = 1 .. k, the m-th nearest training point of each row:
    (its coordinates [N, D], its row of extra [N, E], its distance [N])."""
    fit_x = _fit_points(nbrs, owner)
    metric, p, a = metric_space(nbrs, owner, extra=("haversine",))
    # With a scaled metric the neighbours' coordinates, and so the distances
    # to them, are those of the mapped space.
    x, fit_x = in_metric_space(builder, base, x, fit_x, a)
    n2 = None
    if metric == "cosine":
        x, fit_x, n2 = _cosine_space(builder, base, x, fit_x, owner)
        metric = "euclidean"
    if k > len(fit_x):
        raise ValueError(f"{owner}: {k} neighbours of {len(fit_x)} training points")
    d = fit_x.shape[1]
    extra = np.asarray(extra, dtype=np.float64).reshape(len(fit_x), -1)
    targets = np.hstack([fit_x, extra])
    t = targets.shape[1]
    means = [_knn_mean(builder, f"{base}_mean{m}", x, fit_x, targets, m, metric, p)
             for m in range(1, k + 1)]
    out = []
    for m in range(1, k + 1):
        row = means[0] if m == 1 else _core(
            builder, "WeightedSum", f"{base}_nb{m}", [means[m - 1], means[m - 2]],
            [omle.Attribute(name="weights", float64s=[float(m), float(1 - m)])], shape=(-1, t))
        coords = _core(builder, "TakeSlots", f"{base}_nb{m}_x", [row],
                       [omle.Attribute(name="indices", ints=list(range(d)))], shape=(-1, d))
        ext = _core(builder, "TakeSlots", f"{base}_nb{m}_e", [row],
                    [omle.Attribute(name="indices", ints=list(range(d, t)))], shape=(-1, t - d))
        dist = _distance(builder, f"{base}_nb{m}", x, coords, d, metric, p)
        if n2 is not None:
            dist = _cosine_distance(builder, f"{base}_nb{m}", dist, n2, (-1,))
        out.append((coords, ext, dist))
    return out


# ── Isomap ──────────────────────────────────────────────────────────────────


def _isomap_radius_paths(t, input_name, prefix, builder) -> list:
    """For each training row i, d(x, x_i) + dist_matrix_[i] where x_i is
    within the radius, +inf elsewhere: their minimum is the geodesic
    distance. A row with no training point in the radius comes out infinite
    (scikit-learn raises)."""
    owner = "Isomap"
    b = f"{prefix}_iso"
    metric, p, a = metric_space(t.nbrs_, owner, extra=("haversine",))
    x, fit_x = in_metric_space(builder, b, input_name, _fit_points(t.nbrs_, owner), a)
    dist = _all_distances(builder, b, x, fit_x, metric, p, owner)
    geo = np.asarray(t.dist_matrix_, dtype=np.float64)
    n = len(geo)
    radius = float(t.radius)
    cands = []
    for i in range(n):
        di = _core(builder, "TakeSlots", f"{b}_d{i}", [dist],
                   [omle.Attribute(name="indices", ints=[i])])
        path = _linear(builder, f"{b}_via{i}", di, np.ones((n, 1)), geo[i])
        cands.append(_derive(builder, f"{b}_path{i}", _fn(
            "if", _fn("less_or_equal", _ref(di), _num(radius)), _ref(path), _num(np.inf)),
            [path, di], shape=(-1, n)))
    return cands


def _isomap(t, input_name, prefix, builder) -> str:
    """G[j] = min over the row's neighbours i of d(x, x_i) + dist_matrix_[i, j];
    then kernel_pca_ (precomputed) of -G^2 / 2."""
    from ._decomposition import _kernel_pca
    n = t.dist_matrix_.shape[0]
    if t.n_neighbors is None:
        cands = _isomap_radius_paths(t, input_name, prefix, builder)
    else:
        cands = []
        for m, (_, geo, dist) in enumerate(_neighbors(
                builder, f"{prefix}_iso", input_name, t.nbrs_, t.dist_matrix_,
                int(t.n_neighbors), "Isomap")):
            cands.append(_derive(builder, f"{prefix}_iso_path{m + 1}",
                                 _fn("add", _ref(geo), _ref(dist)), [geo, dist], shape=(-1, n)))
    g = cands[0] if len(cands) == 1 else _core(builder, "Min", f"{prefix}_iso_geodesic",
                                                cands, shape=(-1, n))
    kernel = _derive(builder, f"{prefix}_iso_kernel",
                     _fn("mul", _num(-0.5), _fn("mul", _ref(g), _ref(g))), [g], shape=(-1, n))
    return _kernel_pca(t.kernel_pca_, kernel, f"{prefix}_iso", builder)


# ── LocallyLinearEmbedding ──────────────────────────────────────────────────


def _cols(builder, tensor, k, base) -> list:
    return [_core(builder, "TakeSlots", f"{base}{j}", [tensor],
                  [omle.Attribute(name="indices", ints=[j])]) for j in range(k)]


def _sum(exprs):
    total = exprs[0]
    for e in exprs[1:]:
        total = _fn("add", total, e)
    return total


def _lle(t, input_name, prefix, builder) -> str:
    """The barycenter weights of the row's neighbours (G = C C^T, C the
    neighbours less the row, regularised by reg * trace(G), solved against
    ones by Cholesky and normalised), applied to their embedding_ rows."""
    k = int(t.n_neighbors)
    emb = np.asarray(t.embedding_, dtype=np.float64)
    c_out = emb.shape[1]
    nb = _neighbors(builder, f"{prefix}_lle", input_name, t.nbrs_, emb, k,
                    "LocallyLinearEmbedding")
    d = t.nbrs_._fit_X.shape[1]
    b = f"{prefix}_lle"
    # C_a = neighbour a - x, column by column.
    cs = []
    for a, (coords, _, _) in enumerate(nb):
        diff = _core(builder, "WeightedSum", f"{b}_c{a}", [coords, input_name],
                     [omle.Attribute(name="weights", float64s=[1.0, -1.0])], shape=(-1, d))
        cs.append(_cols(builder, diff, d, f"{b}_c{a}_") if d > 1 else [diff])
    g = {}
    for a in range(k):
        for c in range(a + 1):
            g[a, c] = _derive(builder, f"{b}_g{a}{c}", _sum(
                [_fn("mul", _ref(cs[a][j]), _ref(cs[c][j])) for j in range(d)]),
                cs[a] + cs[c])
    trace = _sum([_ref(g[a, a]) for a in range(k)])
    reg = _derive(builder, f"{b}_reg", _fn("if", _fn("greater_than", trace, _num(0)),
                                           _fn("mul", _num(t.reg), trace), _num(t.reg)),
                  [g[a, a] for a in range(k)])
    gd = {(a, c): g[a, c] for a in range(k) for c in range(a)}
    for a in range(k):
        gd[a, a] = _derive(builder, f"{b}_gr{a}", _fn("add", _ref(g[a, a]), _ref(reg)),
                           [g[a, a], reg])
    # Cholesky, G = L L^T.
    lo = {}
    for a in range(k):
        for c in range(a + 1):
            s = _ref(gd[a, c])
            ins = [gd[a, c]]
            for e in range(c):
                s = _fn("sub", s, _fn("mul", _ref(lo[a, e]), _ref(lo[c, e])))
                ins += [lo[a, e], lo[c, e]]
            if a == c:
                lo[a, a] = _derive(builder, f"{b}_l{a}{a}", _fn("sqrt", s), ins)
            else:
                lo[a, c] = _derive(builder, f"{b}_l{a}{c}", _fn("div", s, _ref(lo[c, c])),
                                   ins + [lo[c, c]])
    y = []
    for a in range(k):
        s, ins = _num(1), [lo[a, a]]
        for c in range(a):
            s = _fn("sub", s, _fn("mul", _ref(lo[a, c]), _ref(y[c])))
            ins += [lo[a, c], y[c]]
        y.append(_derive(builder, f"{b}_y{a}", _fn("div", s, _ref(lo[a, a])), ins))
    w: list = [None] * k
    for a in reversed(range(k)):
        s, ins = _ref(y[a]), [y[a], lo[a, a]]
        for c in range(a + 1, k):
            s = _fn("sub", s, _fn("mul", _ref(lo[c, a]), _ref(w[c])))
            ins += [lo[c, a], w[c]]
        w[a] = _derive(builder, f"{b}_w{a}", _fn("div", s, _ref(lo[a, a])), ins)
    total = _sum([_ref(v) for v in w])
    embs = [_cols(builder, e, c_out, f"{b}_e{a}_") if c_out > 1 else [e]
            for a, (_, e, _) in enumerate(nb)]
    outs = [_derive(builder, f"{b}_out{c}", _fn("div", _sum(
        [_fn("mul", _ref(w[a]), _ref(embs[a][c])) for a in range(k)]), total),
        w + [embs[a][c] for a in range(k)]) for c in range(c_out)]
    return outs[0] if c_out == 1 else _core(builder, "Concat", f"{b}_embedding", outs,
                                             shape=(-1, c_out))


# ── KNeighborsTransformer, RadiusNeighborsTransformer ───────────────────────


def _kneighbors_transformer(t, input_name, prefix, builder) -> str:
    """kneighbors_graph, dense: for the n_neighbors nearest training rows
    (one more in distance mode, the row itself when it is one) 1 or the
    distance, 0 elsewhere."""
    owner = "KNeighborsTransformer"
    fit_x = _fit_points(t, owner)
    n = len(fit_x)
    b = f"{prefix}_kng"
    if t.mode == "connectivity":
        k = int(t.n_neighbors)
        metric, p, a = metric_space(t, owner, extra=("haversine",))
        xq, fit_q = in_metric_space(builder, b, input_name, fit_x, a)
        if metric == "cosine":
            xq, fit_q, _ = _cosine_space(builder, b, xq, fit_q, owner)
            metric = "euclidean"
        mean = _knn_mean(builder, f"{b}_mean", xq, fit_q, np.eye(n), k, metric, p)
        return _derive(builder, f"{b}_graph", _fn("rint", _fn("mul", _num(k), _ref(mean))),
                       [mean], shape=(-1, n))
    k = int(t.n_neighbors) + 1
    parts = [_derive(builder, f"{b}_d{m}", _fn("mul", _fn("rint", _ref(onehot)), _ref(dist)),
                     [onehot, dist], shape=(-1, n))
             for m, (_, onehot, dist) in enumerate(_neighbors(builder, b, input_name, t,
                                                              np.eye(n), k, owner))]
    return parts[0] if k == 1 else _core(builder, "Sum", f"{b}_graph", parts, shape=(-1, n))


def _all_distances(builder: Builder, b: str, x, fit_x: np.ndarray, metric: str, p: float,
                   owner: str) -> str:
    """The distance [N, n] from each row to every training row, a feature at
    a time: x_f - X_fit[:, f] is a Linear node of n outputs."""
    if metric == "haversine":
        # [N, n]: each row's great-circle distance to every training row, in
        # scikit-learn's order of operations. One Derive per training row, of
        # the row's two columns: a Derive pairs only its first input column by
        # column, and the format has no element-wise product of two matrices.
        n = fit_x.shape[0]
        lat = _core(builder, "TakeSlots", f"{b}_lat", [x], [omle.Attribute(name="indices", ints=[0])])
        lon = _core(builder, "TakeSlots", f"{b}_lon", [x], [omle.Attribute(name="indices", ints=[1])])
        cols = []
        for i in range(n):
            la_i, lo_i = float(fit_x[i, 0]), float(fit_x[i, 1])
            s_lat = _fn("sin", _fn("mul", _num(0.5), _fn("sub", _ref(lat), _num(la_i))))
            s_lon = _fn("sin", _fn("mul", _num(0.5), _fn("sub", _ref(lon), _num(lo_i))))
            inner = _fn("add", _fn("mul", s_lat, s_lat),
                        _fn("mul", _fn("mul", _fn("cos", _ref(lat)), _num(float(np.cos(la_i)))),
                            _fn("mul", s_lon, s_lon)))
            cols.append(_derive(builder, f"{b}_dist{i}",
                                _fn("mul", _num(2.0), _fn("asin", _fn("sqrt", inner))), [lat, lon]))
        return cols[0] if n == 1 else _core(builder, "Concat", f"{b}_dist", cols, shape=(-1, n))
    n2 = None
    if metric == "cosine":
        x, fit_x, n2 = _cosine_space(builder, b, x, fit_x, owner)
        metric = "euclidean"
    n, d = fit_x.shape
    terms = []
    for f in range(d):
        coef = np.zeros((n, d))
        coef[:, f] = 1.0
        diff = _linear(builder, f"{b}_diff{f}", x, coef, -fit_x[:, f])
        term = {"euclidean": _fn("mul", _ref(diff), _ref(diff)),
                "manhattan": _fn("abs", _ref(diff)), "chebyshev": _fn("abs", _ref(diff)),
                "minkowski": _fn("pow", _fn("abs", _ref(diff)), _num(p))}.get(metric)
        if term is None:
            raise NotImplementedError(f"{owner} with metric={metric!r}")
        terms.append(_derive(builder, f"{b}_term{f}", term, [diff], shape=(-1, n)))
    if d == 1:
        total = terms[0]
    else:
        total = _core(builder, "Max" if metric == "chebyshev" else "Sum", f"{b}_total", terms,
                      shape=(-1, n))
    if metric in ("manhattan", "chebyshev"):
        return total
    root = _fn("sqrt", _ref(total)) if metric == "euclidean" else \
        _fn("pow", _ref(total), _num(1.0 / p))
    dist = _derive(builder, f"{b}_dist", root, [total], shape=(-1, n))
    return dist if n2 is None else _cosine_distance(builder, b, dist, n2, (-1, n))


def _radius_neighbors_transformer(t, input_name, prefix, builder) -> str:
    """radius_neighbors_graph, dense: the distance (or 1) to every training
    row within radius, 0 elsewhere."""
    owner = "RadiusNeighborsTransformer"
    b = f"{prefix}_rng"
    metric, p, a = metric_space(t, owner, extra=("haversine",))
    input_name, fit_x = in_metric_space(builder, b, input_name, _fit_points(t, owner), a)
    dist = _all_distances(builder, b, input_name, fit_x, metric, p, owner)
    value = _ref(dist) if t.mode == "distance" else _num(1)
    return _derive(builder, f"{b}_graph", _fn("if", _fn("less_or_equal", _ref(dist),
                                                        _num(t.radius)), value, _num(0)),
                   [dist], shape=(-1, fit_x.shape[0]))


def _center_distances(t, input_name, prefix, builder) -> str:
    """KMeans / MiniBatchKMeans / BisectingKMeans / Birch transform: the
    euclidean distance to each centre (Birch: each subcluster's), a feature
    at a time as RadiusNeighborsTransformer computes them. scikit-learn's
    euclidean_distances expands |x|^2 - 2 x.c + |c|^2, whose rounding
    differs by about 1e-8 when a row is near a centre."""
    centers = np.asarray(getattr(t, "subcluster_centers_", None) if type(t).__name__ == "Birch"
                         else t.cluster_centers_, dtype=np.float64)
    k, d = centers.shape
    b = f"{prefix}_dist"
    squares = []
    for f in range(d):
        coef = np.zeros((k, d))
        coef[:, f] = 1.0
        diff = _linear(builder, f"{b}_diff{f}", input_name, coef, -centers[:, f])
        squares.append(_derive(builder, f"{b}_sq{f}", _fn("mul", _ref(diff), _ref(diff)), [diff],
                               shape=(-1, k)))
    total = squares[0] if d == 1 else _core(builder, "Sum", f"{b}_total", squares, shape=(-1, k))
    return _derive(builder, b, _fn("sqrt", _ref(total)), [total], shape=(-1, k))


NEIGHBOR_TRANSFORMERS = {
    "KMeans": _center_distances, "MiniBatchKMeans": _center_distances,
    "BisectingKMeans": _center_distances, "Birch": _center_distances,
    "Isomap": _isomap,
    "LocallyLinearEmbedding": _lle,
    "KNeighborsTransformer": _kneighbors_transformer,
    "RadiusNeighborsTransformer": _radius_neighbors_transformer,
}
