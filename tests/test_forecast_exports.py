# SPDX-License-Identifier: SUL-1.0
"""Keep public names available, although modules load on their first use."""

import ast
from collections import abc
import graphlib
import importlib
import pathlib
import subprocess
import sys
import types

import pytest

import falak_ml
from falak_ml import _lazy_names
from falak_ml import forecast
from falak_ml.forecast import _sources

_PACKAGE = pathlib.Path(falak_ml.__file__).parent
_FORECAST = "falak_ml.forecast"


def _lines(name: str) -> list[ast.stmt]:
    """Reads the statements of a file of the library."""
    return ast.parse((_PACKAGE / name).read_text(encoding="utf-8")).body


def _imports(
    lines: list[ast.stmt],
) -> abc.Iterator[tuple[str, str, str | None]]:
    """Yields source, name and new name of the imports that always run."""
    for line in lines:
        if isinstance(line, ast.ImportFrom):
            for item in line.names:
                yield line.module or "", item.name, item.asname
        elif isinstance(line, ast.Import):
            for item in line.names:
                yield item.name, "", item.asname


def _modules() -> dict[str, str]:
    """Finds the files of the library by the names of their modules."""
    result = {}
    for file in _PACKAGE.rglob("*.py"):
        parts = file.relative_to(_PACKAGE.parent).with_suffix("").parts
        if parts[-1] == "__init__":
            parts = parts[:-1]
        result[".".join(parts)] = str(file.relative_to(_PACKAGE))
    return result


def _python(code: str) -> str:
    """Runs code in a new process, where nothing is loaded yet."""
    path = f"import sys; sys.path.insert(0, {str(_PACKAGE.parent)!r}); "
    result = subprocess.run(
        [sys.executable, "-c", path + code],
        capture_output=True,
        check=False,
        encoding="utf-8",
    )
    assert not result.returncode, result.stderr
    return result.stdout.strip()


def test_public_names_match_exports():
    """Every documented name has one source and is no module."""
    names = " ".join(_sources.MODULES.values()).split()
    assert sorted(names) == sorted(set(names)) == forecast.__all__
    assert list(_sources.MODULES) == sorted(_sources.MODULES)
    for module, listed in _sources.MODULES.items():
        source = importlib.import_module(f"{_FORECAST}.{module}")
        for name in listed.split():
            value = getattr(forecast, name)
            assert value is getattr(source, name)
            assert not isinstance(value, types.ModuleType), name


def _declared(lines: list[ast.stmt]) -> dict[str, object]:
    """Finds what the imports of a file offer to its readers."""
    result = {}
    for module, name, new in _imports(lines):
        source = vars(importlib.import_module(module))
        if name == "*":
            result |= {key: source[key] for key in source if key[0] != "_"}
        else:
            result[new or name] = source[name]
    return result


def test_editors_see_the_same_names():
    """Tools that never run the package find all names in two files."""
    block = next(
        line
        for line in _lines("forecast/__init__.py")
        if isinstance(line, ast.If)
    )
    assert ast.unparse(block.test) == "typing.TYPE_CHECKING"
    names = _declared(block.body)
    missing = names.keys() ^ set(forecast.__all__)
    assert not missing, "A new name also needs a line in forecast/_sources.py."
    assert names == {name: getattr(forecast, name) for name in names}
    stub = [
        line
        for line in _lines("forecast/__init__.pyi")
        # The stub exports a single name only if it is imported as itself.
        if not isinstance(line, ast.ImportFrom)
        or line.names[0].name == "*"
        or line.names[0].asname
    ]
    # Functions whose result depends on a setting are declared in the stub.
    typed = {line.name for line in stub if isinstance(line, ast.FunctionDef)}
    assert names.keys() == _declared(stub).keys() | typed


def test_modules_can_load_in_any_order():
    """No module needs itself, so a user can start with any public name."""
    modules = _modules()
    needs = {}
    for name, file in modules.items():
        needs[name] = found = set()
        for source, item, _ in _imports(_lines(file)):
            module = f"{source}.{item}"
            if module not in modules:
                found |= {source} & modules.keys()
                continue
            # The package would return the public function, not the module.
            if source == _FORECAST and name.startswith(_FORECAST):
                assert item not in forecast.__all__, (name, module)
            found.add(module)
    assert len(list(graphlib.TopologicalSorter(needs).static_order())) > 500


def test_import_loads_no_other_library():
    """The import of the package is quick, and names appear when needed."""
    shown = _python(
        "from falak_ml import forecast; "
        "heavy = {'numpy', 'pandas', 'polars', 'scipy', 'sklearn'}; "
        "print(sorted(heavy & sys.modules.keys()), "
        "len(set(forecast.__all__) - set(dir(forecast))))"
    )
    assert shown == "[] 0"


def test_a_regression_loads_only_what_it_uses():
    """Forests, signal filters and other models wait for their first use."""
    pytest.importorskip("lightgbm")
    shown = _python(
        "import lightgbm, sklearn.linear_model; before = set(sys.modules); "
        "from falak_ml import forecast; "
        "forecast.regression, forecast.fit_regression; "
        "new = sys.modules.keys() - before; "
        "print([name for name in ('sklearn.ensemble', 'scipy.signal', "
        "'falak_ml.forecast.catalog', 'falak_ml.forecast.neural') "
        "if name in new])"
    )
    assert shown == "[]"


@pytest.fixture(name="package")
def _package(monkeypatch, tmp_path):
    """Offers a small package with a function named like its module."""
    folder = tmp_path / "lazy_example"
    folder.mkdir()
    (folder / "__init__.py").write_text(
        "from falak_ml import _lazy_names\n"
        "__all__ = _lazy_names.attach("
        "__name__, {'price': 'price Price', 'other': 'cost'})\n",
        encoding="utf-8",
    )
    (folder / "price.py").write_text(
        "class Price: pass\ndef price(): return 1\n", encoding="utf-8"
    )
    (folder / "other.py").write_text(
        "from lazy_example.price import price\ndef cost(): return price()\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(tmp_path)
    yield importlib.import_module("lazy_example")
    for name in [name for name in sys.modules if "lazy_example" in name]:
        del sys.modules[name]


def test_a_module_never_hides_its_function(package):
    """Python stores a loaded module in its package under the same name."""
    assert package.cost() == 1
    assert "lazy_example.price" in sys.modules
    assert package.price() == 1
    importlib.reload(sys.modules["lazy_example.price"])
    assert package.price() == 1
    assert isinstance(package.other, types.ModuleType)


def test_names_load_once_and_can_be_replaced(package, monkeypatch):
    """A test or a user can replace a public name like in other packages."""
    assert package.__all__ == ["Price", "cost", "price"]
    assert set(package.__all__) < set(dir(package))
    assert "lazy_example.price" not in sys.modules
    assert package.Price is package.Price
    with monkeypatch.context() as patch:
        patch.setattr(package, "price", lambda: 2)
        assert package.price() == 2
    assert package.price() == 1


def test_unknown_names_are_errors(package):
    """An error names the package and lets Python suggest a similar name."""
    with pytest.raises(AttributeError, match="lazy_example.*'prices'") as error:
        _ = package.prices
    assert (error.value.name, error.value.obj) == ("prices", package)
    assert not hasattr(forecast, "no_such_name")
    with pytest.raises(ImportError, match="no_such_name"):
        importlib.import_module("falak_ml.forecast.no_such_name")


def test_attach_returns_sorted_names(monkeypatch):
    module = types.ModuleType("lazy_module")
    monkeypatch.setitem(sys.modules, "lazy_module", module)
    names = _lazy_names.attach("lazy_module", {"b": "z y", "a": "x"})
    assert names == ["x", "y", "z"]
