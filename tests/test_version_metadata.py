"""Converted models record the right version on each of the three axes.

omle-convert writes three versions into every model it produces, and they answer
different questions:

  * ``format_version``   which schema the document targets → omle.FORMAT_VERSION
  * ``producer_version`` which release of this package wrote it → its own version
  * ``operator_imports`` which operator-set versions it needs → omle's registry

All three were literals here. Each was right when typed and wrong from the next
release onward, which is exactly the kind of error nothing downstream can catch:
a stale version in metadata is still a perfectly valid model.
"""

from __future__ import annotations

import re

import pytest

import omle
from omle_convert._common import (
    _namespace_version,
    _producer_version,
    make_operator_imports,
)


def test_format_version_comes_from_omle():
    """Not a literal: the value omle currently declares."""
    pytest.importorskip("sklearn")
    import numpy as np
    from sklearn.linear_model import LogisticRegression

    from omle_convert import to_omle

    X = np.array([[0.0], [1.0], [2.0], [3.0]])
    y = np.array([0, 0, 1, 1])
    m = to_omle(LogisticRegression(max_iter=200).fit(X, y), X=X)
    assert m.metadata.format_version == omle.FORMAT_VERSION


def test_no_hardcoded_schema_version_in_the_package():
    from pathlib import Path

    src = Path(__file__).resolve().parent.parent / "src" / "omle_convert"
    pattern = re.compile(r"""format_version\s*[=:]\s*["']\d+\.\d+""")
    offenders = []
    for path in sorted(src.rglob("*.py")):
        for lineno, line in enumerate(path.read_text().splitlines(), 1):
            if pattern.search(line):
                offenders.append(f"{path.name}:{lineno}: {line.strip()}")
    assert not offenders, (
        "use omle.FORMAT_VERSION rather than a literal:\n  " + "\n  ".join(offenders)
    )


def test_no_hardcoded_namespace_or_package_version_in_the_package():
    """Namespace versions come from omle's registry and the package version from
    its installed metadata; a literal for either goes stale at the next bump."""
    from pathlib import Path

    src = Path(__file__).resolve().parent.parent / "src" / "omle_convert"
    patterns = [
        re.compile(r"""NamespaceImport\([^)]*version\s*=\s*["']\d"""),
        re.compile(r"""^__version__\s*=\s*["']"""),
    ]
    offenders = [f"{path.name}:{lineno}: {line.strip()}"
                 for path in sorted(src.rglob("*.py")) if path.name != "_version.py"
                 for lineno, line in enumerate(path.read_text().splitlines(), 1)
                 if any(p.search(line) for p in patterns)]
    assert not offenders, "\n  ".join(["version literals:", *offenders])


def test_package_version_is_the_producer_version():
    import omle_convert
    assert omle_convert.__version__ == _producer_version()


def test_producer_version_is_the_installed_package_version():
    v = _producer_version()
    # Empty is the documented fallback when metadata is unavailable, but in a
    # test environment the package is importable, so it must resolve.
    assert v, "producer_version resolved to empty"
    assert not v.startswith("0.1.0-hardcoded")
    # Whatever it is, it must look like a version rather than a placeholder.
    assert re.match(r"^\d+\.\d+", v), v


def test_producer_version_is_not_the_schema_version_by_construction():
    """These may coincide numerically; they must not share a source.

    Asserting inequality would be wrong — one day the package may genuinely be
    at 0.1.0 while the schema is too. What matters is that producer_version
    tracks the distribution, so it changes when the distribution does.
    """
    from importlib.metadata import PackageNotFoundError, version

    try:
        dist = version("omle-convert")
    except PackageNotFoundError:
        pytest.skip("omle-convert not installed as a distribution")
    assert _producer_version() == dist


def test_namespace_versions_come_from_the_registry():
    from omle.registry import namespace_versions

    registry = namespace_versions()
    assert registry, "omle's registry reported no namespace versions"
    for ns, ver in registry.items():
        assert _namespace_version(ns) == ver, ns


def test_operator_imports_record_the_registry_version():
    from omle.registry import namespace_versions

    expected = namespace_versions()
    nodes = [omle.Node(op="StandardScaler", domain="omle.feature"),
             omle.Node(op="TreeEnsemble", domain="omle.ml")]
    imports = {i.namespace: i.version for i in make_operator_imports(nodes)}
    assert imports == {
        "omle.feature": expected["omle.feature"],
        "omle.ml": expected["omle.ml"],
    }


def test_unknown_namespace_falls_back_rather_than_raising():
    # A vendor namespace is legal per omle.proto and has no registry entry; a
    # converter emitting one should not crash on the version lookup.
    assert _namespace_version("vendor.example") == ".".join(
        omle.FORMAT_VERSION.split(".")[:2])
