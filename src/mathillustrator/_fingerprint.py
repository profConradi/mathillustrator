"""Stable content hashes for cache keys: functions by code, arrays by bytes."""

from __future__ import annotations

import builtins
import functools
import hashlib
import itertools
import os
import sys
import sysconfig
import threading
import time
import types
import weakref
from collections import OrderedDict
from pathlib import Path
from typing import Any, Callable

import numpy as np

_SIMPLE = (type(None), bool, int, float, complex, str, bytes)
_BUDGET = 20_000  # parts of one object: a larger one is known by identity


def fingerprint(*objs: Any) -> str:
    h = hashlib.sha1()
    seen: dict = {}
    for o in objs:
        _feed(h, o, seen)
    return h.hexdigest()


def _feed(h, x: Any, seen: dict) -> None:
    """Add the content of ``x`` to the hash. ``seen`` numbers the parts already met (and keeps them
    alive, so that an id is not used twice): cycles end, and shared parts are read once."""
    if isinstance(x, _SIMPLE):
        h.update(f"{type(x).__name__}:{x!r};".encode())
        return
    if isinstance(x, np.generic):
        h.update(f"np:{x.dtype}:".encode() + x.tobytes())
        return
    if isinstance(x, np.ndarray) and not x.dtype.hasobject:
        h.update(f"nd:{x.dtype}:{x.shape};".encode())
        h.update(np.ascontiguousarray(x).tobytes())
        return
    if id(x) in seen:
        h.update(f"<seen {seen[id(x)][0]}>".encode())
        return
    seen[id(x)] = (len(seen), x)
    if getattr(type(x), "__fingerprint__", None) is not None and not isinstance(x, type):
        h.update(type(x).__qualname__.encode())
        _feed(h, x.__fingerprint__(), seen)
    elif isinstance(x, np.ndarray):  # Python objects: their values, not their addresses
        h.update(f"nd:object:{x.shape};".encode())
        _feed(h, x.ravel().tolist(), seen)
    elif isinstance(x, (list, tuple)):
        h.update(f"{type(x).__name__}(".encode())
        for v in x:
            _feed(h, v, seen)
        h.update(b")")
    elif isinstance(x, (set, frozenset)):
        h.update(f"set:{sorted(_digest(v, _Inner(seen, getattr(seen, 'budget', float('inf')))) for v in x)};".encode())
    elif isinstance(x, dict):
        h.update(f"{type(x).__name__}{{".encode())
        for k, v in x.items():
            _feed(h, k, seen)
            _feed(h, v, seen)
        h.update(b"}")
    elif isinstance(x, types.FunctionType):
        _feed_function(h, x, seen)
    elif isinstance(x, types.CodeType):
        _feed_code(h, x)
    elif isinstance(x, types.ModuleType):
        h.update(f"mod:{x.__name__};".encode())
    elif isinstance(x, type):
        _feed_class(h, x, seen)
    else:
        _feed_object(h, x, seen)


def _digest(x: Any, seen: dict) -> str:
    h = hashlib.sha1()
    _feed(h, x, seen)
    return h.hexdigest()


# -- functions and classes ---------------------------------------------------------------


def _feed_code(h, co: types.CodeType) -> None:
    h.update(co.co_code)
    h.update(repr(co.co_names).encode())
    # parameters arrive by name: a*z + b with (a, b) or (b, a) swapped has the same bytecode
    h.update(repr(co.co_varnames[: co.co_argcount + co.co_kwonlyargcount]).encode())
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


_INSTALLED = tuple({os.path.join(sysconfig.get_paths()[k], "") for k in ("stdlib", "platstdlib", "purelib", "platlib")}
                   | {os.path.join(os.path.dirname(os.path.abspath(__file__)), "")})


def _installed(filename: str | None) -> bool:
    """Code of an installed package: it does not change in a session, so its name is enough."""
    return bool(filename) and (filename.startswith(_INSTALLED) or "site-packages" in filename or filename.startswith("<frozen"))


def _feed_function(h, f: types.FunctionType, seen: dict) -> None:
    own = not _installed(f.__code__.co_filename)
    if own:
        _feed_code(h, f.__code__)
    else:
        h.update(f"function:{f.__module__}.{f.__qualname__}:{f.__code__.co_firstlineno};".encode())
    _feed(h, f.__defaults__, seen)
    _feed(h, f.__kwdefaults__, seen)
    for cell in f.__closure__ or ():
        try:
            _feed(h, cell.cell_contents, seen)
        except ValueError:  # empty cell
            h.update(b"<empty>")
    if own:
        g = f.__globals__
        for name in sorted(_global_names(f.__code__)):
            if name in g:
                h.update(name.encode())
                _feed(h, g[name], seen)


_CLASS_NOISE = {"__dict__", "__weakref__", "__module__", "__doc__", "__firstlineno__", "__static_attributes__",
                "__annotations__", "__annotate__", "__annotate_func__", "_abc_impl"}


def _feed_class(h, c: type, seen: dict) -> None:
    h.update(f"class:{c.__module__}.{c.__qualname__};".encode())
    if c.__module__ == "builtins" and getattr(builtins, c.__name__, None) is c:
        return
    # the notebook is __main__, whose file may be marimo's own
    if c.__module__ != "__main__" and _installed(getattr(sys.modules.get(c.__module__), "__file__", None)):
        return
    if not c.__flags__ & (1 << 9):  # not a class written in Python
        return
    _feed(h, c.__bases__, seen)
    for k, v in vars(c).items():
        if k not in _CLASS_NOISE:
            h.update(k.encode())
            _feed(h, v, seen)


# -- other objects -------------------------------------------------------------------------


def _feed_object(h, x: Any, seen: dict) -> None:
    t = type(x)
    h.update(f"obj:{t.__module__}.{t.__qualname__};".encode())
    if isinstance(x, functools.partial):
        _feed(h, (x.func, x.args, x.keywords), seen)
    elif isinstance(x, types.MethodType):
        _feed(h, x.__func__, seen)
        _feed(h, x.__self__, seen)
    elif isinstance(x, property):
        _feed(h, (x.fget, x.fset, x.fdel), seen)
    elif isinstance(x, (staticmethod, classmethod)):
        _feed(h, x.__func__, seen)
    elif isinstance(x, np.ufunc):
        h.update(x.__name__.encode())
        if x.__name__.endswith("(vectorized)"):  # np.frompyfunc: the Python function is out of reach
            h.update(_token(x))
    elif isinstance(x, (types.BuiltinFunctionType, types.MethodDescriptorType, types.WrapperDescriptorType,
                        types.MemberDescriptorType, types.GetSetDescriptorType)):
        h.update(f"{getattr(x, '__module__', '')}.{x.__qualname__};".encode())
        of = getattr(x, "__self__", None)
        if of is not None and not isinstance(of, types.ModuleType):  # a method of a built-in object
            _feed(h, of, seen)
    elif callable(x) and isinstance(getattr(x, "py_func", None), types.FunctionType):  # compiled by numba
        _feed(h, x.py_func, seen)
    elif callable(x) and isinstance(getattr(x, "__wrapped__", None), types.FunctionType):  # functools.cache, ...
        _feed(h, x.__wrapped__, seen)
    elif isinstance(x, (np.random.Generator, np.random.RandomState)):  # its state moves while it is used
        h.update(_token(x))
    elif t.__module__.startswith("marimo.") and hasattr(x, "_value"):  # mo.ui elements, mo.state
        _feed(h, x._value, seen)
    else:
        h.update(_state(x, seen))


def _state(x: Any, seen: dict) -> bytes:
    """What pickle would save of the object, read here; its identity if it cannot be read."""
    nested = getattr(seen, "budget", float("inf")) < float("inf")
    try:
        r = x.__reduce_ex__(2)
        if isinstance(r, str):
            return r.encode()
        # list and dict items come as iterators
        parts = [list(p) if i >= 3 and p is not None else p for i, p in enumerate(r[:5])]
        return _digest(parts, seen if nested else _Inner(seen, _BUDGET)).encode()
    except Exception:  # RecursionError included
        if nested:  # part of a larger object: that one is known by identity
            raise
        return _token(x)


class _Inner:
    """``seen`` for a part read on its own: what it meets is forgotten afterwards. At most ``budget`` parts."""

    def __init__(self, outer, budget: float = float("inf")):
        self.outer, self.budget, self.own = outer, budget, {}

    def __contains__(self, k) -> bool:
        return k in self.own or k in self.outer

    def __getitem__(self, k):
        return self.own[k] if k in self.own else self.outer[k]

    def __setitem__(self, k, v) -> None:
        if len(self.own) >= self.budget:
            raise OverflowError("object too large to read")
        self.own[k] = v

    def __len__(self) -> int:
        return len(self.outer) + len(self.own)


_TOKENS: OrderedDict[int, tuple[Any, int]] = OrderedDict()
_COUNT = itertools.count()
_PROCESS = os.urandom(8).hex()  # keys also name files on disk: a token means nothing in another session
_TOKEN_LOCK = threading.Lock()


def _token(x: Any) -> bytes:
    """A number for this very object, never given to another one (an ``id`` is, once the object is gone)."""
    with _TOKEN_LOCK:
        known = _TOKENS.get(id(x))
        if known is not None:
            ref = known[0]
            if (ref() if isinstance(ref, weakref.ref) else ref) is x:
                _TOKENS.move_to_end(id(x))
                return f"<token {_PROCESS} {known[1]}>".encode()
        try:
            ref = weakref.ref(x)
        except TypeError:
            ref = x  # kept alive as long as it is listed
        n = next(_COUNT)
        _TOKENS[id(x)] = (ref, n)
        _TOKENS.move_to_end(id(x))
        if len(_TOKENS) > 256:
            _TOKENS.popitem(last=False)
        return f"<token {_PROCESS} {n}>".encode()


class LRU:
    """Small in-process cache keyed by fingerprints, shared by the kernel and its threads."""

    def __init__(self, maxsize: int = 96):
        self.maxsize = maxsize
        self._d: OrderedDict[str, Any] = OrderedDict()
        self._lock = threading.Lock()
        self.hits = self.misses = 0

    def get(self, key: str, compute: Callable[[], Any]) -> Any:
        with self._lock:
            if key in self._d:
                self._d.move_to_end(key)
                self.hits += 1
                return self._d[key]
            self.misses += 1
        v = compute()  # without the lock: it may be long, and may use the cache
        with self._lock:
            v = self._d.setdefault(key, v)  # another thread may have been faster: one value for everyone
            self._d.move_to_end(key)
            while len(self._d) > self.maxsize:
                self._d.popitem(last=False)
        return v

    def __contains__(self, key: str) -> bool:
        return key in self._d

    def clear(self) -> None:
        with self._lock:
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
