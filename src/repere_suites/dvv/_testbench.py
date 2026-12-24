"""Where the dv/v benchmark's answer-bearing code lives.

codameter's golden cases, the FrugalMind scorer and the private golden set moved
out of the public ``codameter`` package (which agents use inside the sandbox)
into the private ``codameter-testbench`` package (harness side only), so an
agent cannot regenerate the true answers. Module and function names are
unchanged; only the package differs.

These helpers import from ``codameter_testbench`` and fall back to the old
``codameter`` modules for environments pinned before the split.
"""
from __future__ import annotations

from types import ModuleType


def _load(name: str) -> ModuleType:
    import importlib

    try:
        return importlib.import_module(f"codameter_testbench.{name}")
    except ModuleNotFoundError as e:
        if e.name not in ("codameter_testbench", f"codameter_testbench.{name}"):
            raise
    try:
        return importlib.import_module(f"codameter.{name}")  # codameter before the split
    except ModuleNotFoundError as exc:
        raise ImportError(
            f"the dv/v benchmark needs `{name}` from the private codameter-testbench package "
            "(harness environment only; see pixi.toml feature.rca)") from exc


def golden() -> ModuleType:
    return _load("golden")


def frugalmind() -> ModuleType:
    return _load("frugalmind")


def private_golden() -> ModuleType:
    return _load("private_golden")
