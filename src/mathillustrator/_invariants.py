"""Generic invariants of iterative objects, vectorised over swept parameters.

An invariant takes an object (possibly with swept parameters, see
``MathObject.sweep``) and returns an array of shape (M,) -- one number per
parameter value -- or (M, S) for a set of values (e.g. points of an attractor).
Any user function with that contract works with ``mi.atlas`` too.

Each invariant can be configured by calling it with options:
``mi.period(transient=5000)``.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

from ._objects import Iterate, MathObject, escape_and_convergence


class Invariant:
    """A named invariant: ``inv(obj)`` evaluates it, ``inv(**options)`` configures it."""

    def __init__(self, name: str, fn: Callable, **opts):
        self.name, self.fn, self.opts = name, fn, opts
        self.__doc__ = fn.__doc__

    def __call__(self, obj: Any = None, **opts):
        if isinstance(obj, MathObject):
            return self.fn(obj, **{**self.opts, **opts})
        if obj is not None:
            raise TypeError(f"{self.name} expects an object; to configure it pass keyword options only")
        return Invariant(self.name, self.fn, **{**self.opts, **opts})

    def __fingerprint__(self):
        return (self.name, self.opts)

    def __repr__(self) -> str:
        o = ", ".join(f"{k}={v!r}" for k, v in self.opts.items())
        return f"mi.{self.name}({o})"


def _need_iterate(obj, name):
    if not isinstance(obj, Iterate):
        raise TypeError(f"mi.{name} applies to iterative objects (mi.iterate), not {obj.mode}")


def _squeeze(x: np.ndarray) -> np.ndarray:
    """(M, K) -> (M,) when there is one seed."""
    return x[:, 0] if x.ndim == 2 and x.shape[1] == 1 else x


# -- period --------------------------------------------------------------------------


def _period(obj: Iterate, transient=None, window=None, tol=1e-6, pmax=64, seeds=None):
    """Period of the attractor reached from each seed (NaN if none is found).

    Discrete maps: smallest p <= pmax with x[n+p] = x[n]. Flows: median time
    between upward crossings of the mean of the first coordinate.
    """
    _need_iterate(obj, "period")
    state, vals, M, K = obj.batch(obj.seed_state(seeds))
    if not obj.flow:
        n0 = 2000 if transient is None else int(transient)
        state, _ = obj.run(state, vals, n0)
        _, rec = obj.run(state, vals, 2 * pmax + 1, record=2 * pmax + 1, start=n0)
        last = rec[-1]
        scale = 1 + np.max(np.abs(last), axis=0)
        out = np.full(last.shape[-1], np.nan)
        for p in range(pmax, 0, -1):  # keep the smallest p
            d1 = np.max(np.abs(rec[-1] - rec[-1 - p]), axis=0)
            d2 = np.max(np.abs(rec[-2] - rec[-2 - p]), axis=0)
            ok = (d1 < tol * scale) & (d2 < tol * scale)
            out[ok] = p
        return _squeeze(out.reshape(M, K))
    dt = obj.dt
    n0 = int((60.0 if transient is None else transient) / dt)
    n1 = int((60.0 if window is None else window) / dt)
    state, _ = obj.run(state, vals, n0)
    _, rec = obj.run(state, vals, n1, record=n1, start=n0)
    x = np.real(rec[:, 0, :])  # (n1, N)
    s = x - x.mean(axis=0)
    amp = x.max(axis=0) - x.min(axis=0)
    up = (s[:-1] < 0) & (s[1:] >= 0)
    out = np.full(x.shape[1], np.nan)
    for j in np.nonzero(amp > 1e-6)[0]:
        i = np.nonzero(up[:, j])[0]
        if i.size >= 3:
            t = (i + s[i, j] / (s[i, j] - s[i + 1, j])) * dt
            out[j] = float(np.median(np.diff(t)))
    return _squeeze(out.reshape(M, K))


# -- Lyapunov exponent ---------------------------------------------------------------


def _lyapunov(obj: Iterate, transient=200, steps=600, eps=1e-7, seeds=None):
    """Largest Lyapunov exponent, by tangent-vector renormalisation with finite differences.

    Per step for maps, per unit time for flows.
    """
    _need_iterate(obj, "lyapunov")
    state, vals, M, K = obj.batch(obj.seed_state(seeds))
    state, _ = obj.run(state, vals, transient)
    rng = np.random.default_rng(1)
    v = [rng.standard_normal(state[0].shape) for _ in state]
    if obj.complex_state:
        v = [v[0] + 0j]
    nv = np.sqrt(sum(np.abs(a) ** 2 for a in v))
    v = [a / nv for a in v]
    acc = np.zeros(state[0].shape)
    with np.errstate(all="ignore"):
        for n in range(transient, transient + steps):
            h = eps * (1 + np.sqrt(sum(np.abs(s) ** 2 for s in state)))
            nxt = obj.advance(state, vals, n)
            pert = obj.advance(tuple(s + h * a for s, a in zip(state, v)), vals, n)
            dv = [(p - q) / h for p, q in zip(pert, nxt)]
            g = np.sqrt(sum(np.abs(a) ** 2 for a in dv))
            acc += np.log(np.maximum(g, 1e-300))
            g = np.where(g > 0, g, 1.0)
            v = [a / g for a in dv]
            state = nxt
    lam = acc / steps
    if obj.flow:
        lam = lam / obj.dt
    lam[~np.isfinite(lam)] = np.nan
    return _squeeze(lam.reshape(M, K))


# -- attractor (set-valued) ----------------------------------------------------------


def _attractor(obj: Iterate, transient=600, samples=150, seeds=None, n_seeds=6):
    """Points visited after a transient, from several seeds: a set per parameter value.

    Returns (M, n_seeds * samples) values of the first coordinate.
    """
    _need_iterate(obj, "attractor")
    st = obj.seed_state(seeds) if (seeds is not None or obj.seeds is not None) else obj.seed_state(n_random=n_seeds)
    state, vals, M, K = obj.batch(st)
    state, _ = obj.run(state, vals, transient)
    _, rec = obj.run(state, vals, samples, record=samples, start=transient)
    x = np.real(rec[:, 0, :]) if not obj.complex_state else rec[:, 0, :]  # (samples, M*K)
    x = x.T.reshape(M, K * samples)
    return x.astype(float) if not np.iscomplexobj(x) else x


# -- escape time -------------------------------------------------------------------


def _escape_time(obj: Iterate, steps=200, R=1e6, seed=None, seeds=None):
    """Smooth escape time of the orbit of a seed (NaN if it stays bounded)."""
    _need_iterate(obj, "escape_time")
    st = obj.seed_state([seed] if seed is not None else seeds)
    state, vals, M, K = obj.batch(st)
    res = escape_and_convergence(obj, state, vals, steps, R, tol=0.0)
    return _squeeze(res["escape"].reshape(M, K))


period = Invariant("period", _period)
lyapunov = Invariant("lyapunov", _lyapunov)
attractor = Invariant("attractor", _attractor)
escape_time = Invariant("escape_time", _escape_time)
