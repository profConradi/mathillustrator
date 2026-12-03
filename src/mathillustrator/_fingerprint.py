"""Stable content hashes for cache keys: functions by code, arrays by bytes."""

from __future__ import annotations

import dataclasses
import hashlib
import os
import time
import types
from pathlib import Path
from collections import OrderedDict
from typing import Any, Callable

import numpy as np

_SIMPLE = (type(None), bool, int, float, complex, str, bytes)


def fingerprint(*objs: Any) -> str:
    h = hashlib.sha1()
    for o in objs:
        _feed(h, o, 0, set())
    return h.hexdigest()


def _feed(h, x: Any, depth: int, seen: set) -> None:
    if depth > 8:
        h.update(b"<deep>")
        return
    fp = getattr(type(x), "__fingerprint__", None)
    if fp is not None and not isinstance(x, type):
        h.update(type(x).__qualname__.encode())
        _feed(h, x.__fingerprint__(), depth + 1, seen)
        return
    if isinstance(x, _SIMPLE):
        h.update(f"{type(x).__name__}:{x!r};".encode())
    elif isinstance(x, np.generic):
        _feed(h, x.item(), depth, seen)
    elif isinstance(x, np.ndarray):
        h.update(f"nd:{x.dtype}:{x.shape};".encode())
        h.update(np.ascontiguousarray(x).tobytes())
    elif isinstance(x, (list, tuple)):
        h.update(b"(")
        for v in x:
            _feed(h, v, depth + 1, seen)
        h.update(b")")
    elif isinstance(x, (set, frozenset)):
        h.update(repr(sorted(map(repr, x))).encode())
    elif isinstance(x, dict):
        h.update(b"{")
        for k in sorted(x, key=repr):
            _feed(h, k, depth + 1, seen)
            _feed(h, x[k], depth + 1, seen)
        h.update(b"}")
    elif dataclasses.is_dataclass(x) and not isinstance(x, type):
        h.update(type(x).__qualname__.encode())
        _feed(h, [getattr(x, f.name) for f in dataclasses.fields(x)], depth + 1, seen)
    elif isinstance(x, types.FunctionType):
        _feed_function(h, x, depth, seen)
    elif isinstance(x, types.CodeType):
        _feed_code(h, x)
    elif isinstance(x, types.ModuleType):
        h.update(f"mod:{x.__name__};".encode())
    elif isinstance(x, (types.BuiltinFunctionType, np.ufunc)) or callable(x) and hasattr(x, "__qualname__"):
        h.update(f"callable:{getattr(x, '__module__', '')}.{getattr(x, '__qualname__', repr(x))};".encode())
    else:  # unknown object: identity (safe: at worst a cache miss)
        h.update(f"obj:{type(x).__qualname__}:{id(x)};".encode())


def _feed_code(h, co: types.CodeType) -> None:
    h.update(co.co_code)
    h.update(repr(co.co_names).encode())
    for c in co.co_consts:
        if isinstance(c, types.CodeType):
            _feed_code(h, c)
        else:
            h.update(repr(c).encode())


def _global_names(co: types.CodeType) -> set[str]:
    names = set(co.co_names)
    for c in co.co_consts:
        if isinstance(c, types.CodeType):
            names |= _global_names(c)
    return names


def _feed_function(h, f: types.FunctionType, depth: int, seen: set) -> None:
    if id(f) in seen:
        h.update(b"<rec>")
        return
    seen = seen | {id(f)}
    _feed_code(h, f.__code__)
    _feed(h, f.__defaults__, depth + 1, seen)
    _feed(h, f.__kwdefaults__, depth + 1, seen)
    for cell in f.__closure__ or ():
        try:
            _feed(h, cell.cell_contents, depth + 1, seen)
        except ValueError:  # empty cell
            h.update(b"<empty>")
    g = f.__globals__
    for name in sorted(_global_names(f.__code__)):
        if name in g:
            v = g[name]
            if isinstance(v, (*_SIMPLE, np.ndarray, types.FunctionType, types.ModuleType)) or hasattr(
                type(v), "__fingerprint__"
            ):
                h.update(name.encode())
                _feed(h, v, depth + 1, seen)


class LRU:
    """Small in-process cache keyed by fingerprints."""

    def __init__(self, maxsize: int = 96):
        self.maxsize = maxsize
        self._d: OrderedDict[str, Any] = OrderedDict()
        self.hits = self.misses = 0

    def get(self, key: str, compute: Callable[[], Any]) -> Any:
        if key in self._d:
            self._d.move_to_end(key)
            self.hits += 1
            return self._d[key]
        self.misses += 1
        v = compute()
        self._d[key] = v
        if len(self._d) > self.maxsize:
            self._d.popitem(last=False)
        return v

    def __contains__(self, key: str) -> bool:
        return key in self._d

    def clear(self) -> None:
        self._d.clear()


CACHE = LRU()


def _library_hash() -> str:
    """Hash of the library's own source: results computed by older code are never reused."""
    h = hashlib.sha1()
    for f in sorted(Path(__file__).parent.glob("*.py")):
        h.update(f.read_bytes())
    return h.hexdigest()[:12]


LIBRARY = _library_hash()


class DiskCache:
    """Expensive arrays (atlases) saved next to the notebook, in ``__marimo__/mathillustrator``.

    Only results that took at least ``min_seconds`` are written; keys are content
    fingerprints plus the library hash, so a stale entry is never read. Set
    ``MATHILLUSTRATOR_DISK_CACHE=0`` to turn it off.
    """

    def __init__(self, min_seconds: float = 1.0):
        self.min_seconds = min_seconds

    def directory(self) -> Path | None:
        if os.environ.get("MATHILLUSTRATOR_DISK_CACHE", "1") == "0":
            return None
        try:
            import marimo as mo

            d = mo.notebook_dir()
        except Exception:
            return None
        return None if d is None else Path(d) / "__marimo__" / "mathillustrator"

    def _file(self, key: str) -> Path | None:
        d = self.directory()
        return None if d is None else d / f"{LIBRARY}-{key}.npy"

    def __contains__(self, key: str) -> bool:
        f = self._file(key)
        return f is not None and f.exists()

    def get(self, key: str, compute: Callable[[], Any]) -> Any:
        f = self._file(key)
        if f is not None and f.exists():
            try:
                return np.load(f, allow_pickle=False)
            except Exception:
                pass
        t0 = time.perf_counter()
        v = compute()
        if (f is not None and time.perf_counter() - t0 >= self.min_seconds and isinstance(v, np.ndarray)
                and v.dtype != object):
            try:
                f.parent.mkdir(parents=True, exist_ok=True)
                tmp = f.with_name(f.name + ".tmp.npy")
                np.save(tmp, v, allow_pickle=False)
                os.replace(tmp, f)
            except OSError:
                pass
        return v


DISK = DiskCache()
