# SPDX-License-Identifier: SUL-1.0
"""Loads the modules of a package when their public names are first used."""

from collections import abc
import importlib
import sys
import types
from typing import Any


class _Package(types.ModuleType):
    """A package that finds its public names in modules not yet loaded."""

    _modules: dict[str, str]

    def __getattr__(self, name: str) -> Any:
        """Loads a public name once. Later uses find it in the package."""
        module = self.__dict__["_modules"].get(name)
        if module is None:
            raise AttributeError(
                f"module {self.__name__!r} has no attribute {name!r}"
            )
        source = importlib.import_module(f"{self.__name__}.{module}")
        value = getattr(source, name)
        setattr(self, name, value)
        return value

    def __setattr__(self, name: str, value: Any) -> None:
        """Keeps a module from hiding the public function of the same name.

        Python stores every imported module in its package.
        """
        if name in self._modules and isinstance(value, types.ModuleType):
            return
        super().__setattr__(name, value)

    def __dir__(self) -> list[str]:
        """Lists public names before their first use too."""
        return sorted({*super().__dir__(), *self._modules})


def attach(package: str, sources: abc.Mapping[str, str]) -> list[str]:
    """Offers names, listed by module, in a package. Returns all of them."""
    names = {
        name: module
        for module, listed in sources.items()
        for name in listed.split()
    }
    module = sys.modules[package]
    module.__dict__["_modules"] = names
    module.__class__ = _Package
    return sorted(names)
