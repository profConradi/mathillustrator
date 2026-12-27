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
        if obj.integer_state or obj.uses_index:  # no derivatives: the orbit must close exactly
            return _squeeze(_closing(rec, pmax, tol * scale).reshape(M, K))
        return _squeeze(_attracting_period(obj, vals, last, rec, pmax, tol, scale, n0 + 2 * pmax + 1).reshape(M, K))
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


def _closing(rec, pmax, tol, upto=None):
    """Smallest p <= pmax with x[n+p] = x[n] (within tol) on the last two steps; NaN if none."""
    out = np.full(rec.shape[-1], np.nan)
    for p in range(pmax, 0, -1):
        d1 = np.max(np.abs(rec[-1] - rec[-1 - p]), axis=0)
        d2 = np.max(np.abs(rec[-2] - rec[-2 - p]), axis=0)
        out[(d1 < tol) & (d2 < tol)] = p
    return out


def _real(x: np.ndarray, complex_state: bool) -> np.ndarray:
    """State (dim, N) as real coordinates (D, N): a complex number counts as two."""
    return np.concatenate([x.real, x.imag]) if complex_state else np.asarray(x, float)


def _unreal(v: np.ndarray, complex_state: bool, dim: int) -> tuple:
    return tuple(v[:dim] + 1j * v[dim:]) if complex_state else tuple(v)


def _attracting_period(obj, vals, last, rec, pmax, tol, scale, n, tries=3, newton=12):
    """Period of the attracting cycle the orbit has reached.

    Close to the border of a periodic window the orbit converges slowly and turns
    round the cycle, so it nearly closes after a multiple of the period, or after
    none within the tolerance. Instead: candidate periods from a loose closing test,
    then for each candidate p and its divisors, Newton's method on T^p(x) = x from the
    last point, accepted when it converges to a cycle whose multipliers are inside
    the unit circle. The smallest accepted p wins.
    """
    cplx, dim = obj.complex_state, obj.dim
    N = last.shape[-1]
    out = np.full(N, np.nan)
    with np.errstate(all="ignore"):
        dist = np.stack([np.max(np.abs(rec[-1] - rec[-1 - p]), axis=0) for p in range(1, pmax + 1)])  # (pmax, N)
    finite = np.isfinite(last).all(axis=0)
    loose = (dist < 1e-2 * scale) & finite
    cands = [np.nonzero(loose[:, j])[0][:tries] + 1 for j in range(N)]
    tests = {}                                                   # p -> pixels to test with that p, in order of trial
    for j, cs in enumerate(cands):
        seen = []
        for c in cs:
            for d in [d for d in range(1, c + 1) if c % d == 0]:
                if d not in seen:
                    seen.append(d)
        for d in seen:
            tests.setdefault(d, []).append(j)
    x0 = _real(last, cplx)
    for p in sorted(tests):
        js = np.array([j for j in tests[p] if np.isnan(out[j])], int)
        if js.size == 0:
            continue
        ok = _newton_cycle(obj, _subset(vals, js, N), x0[:, js], p, tol * scale[js], n, cplx, dim, newton)
        out[js[ok]] = p
    return out


def _subset(vals: dict, js: np.ndarray, N: int) -> dict:
    return {k: (v[js] if isinstance(v, np.ndarray) and v.shape[:1] == (N,) else v) for k, v in vals.items()}


def _newton_cycle(obj, vals, x, p, tol, n, cplx, dim, steps):
    """Newton on T^p(x) = x (finite-difference Jacobians, real coordinates); True where it finds an attracting cycle."""
    D = x.shape[0]

    def orbit_jac(x, vals):
        J = np.broadcast_to(np.eye(D)[:, :, None], (D, D, x.shape[1])).copy()
        y = x
        for k in range(p):
            h = 1e-7 * (1 + np.abs(y))
            fy = _real(np.stack(obj.advance(_unreal(y, cplx, dim), vals, n + k)), cplx)
            Jk = np.empty((D, D, y.shape[1]))
            for i in range(D):
                e = y.copy(); e[i] += h[i]
                Jk[:, i] = (_real(np.stack(obj.advance(_unreal(e, cplx, dim), vals, n + k)), cplx) - fy) / h[i]
            J = np.einsum("ijn,jkn->ikn", Jk, J)
            y = fy
        return y, J

    N = x.shape[1]
    found = np.zeros(N, bool)
    act = np.arange(N)
    with np.errstate(all="ignore"):
        for it in range(steps + 1):
            if act.size == 0:
                break
            va = _subset(vals, act, N)
            y, J = orbit_jac(x[:, act], va)
            res = np.max(np.abs(y - x[:, act]), axis=0)
            done = np.isfinite(res) & (res < tol[act])
            if done.any():  # converged: attracting if every multiplier is inside the unit circle
                found[act[done]] = _spectral_radius(J[..., done]) < 1
            keep = ~done & np.isfinite(res) & np.isfinite(J).all(axis=(0, 1))
            if it == steps:
                break
            act, J, r = act[keep], J[..., keep], (y - x[:, act])[:, keep]
            x[:, act] -= _solve(J - np.eye(D)[:, :, None], r)
    return found


def _solve(A, r):
    """Solve A s = r for each column (A: (D, D, N), r: (D, N)); a singular A gives a zero step."""
    D = A.shape[0]
    with np.errstate(all="ignore"):
        if D == 1:
            s = r / A[0]
        elif D == 2:
            det = A[0, 0] * A[1, 1] - A[0, 1] * A[1, 0]
            s = np.stack([A[1, 1] * r[0] - A[0, 1] * r[1], A[0, 0] * r[1] - A[1, 0] * r[0]]) / det
        else:
            s = np.moveaxis(np.linalg.pinv(np.moveaxis(A, -1, 0)) @ np.moveaxis(r, -1, 0)[..., None], 0, -1)[:, 0]
    return np.where(np.isfinite(s), s, 0.0)


def _spectral_radius(J):
    D = J.shape[0]
    if D == 1:
        return np.abs(J[0, 0])
    if D == 2:
        tr, det = J[0, 0] + J[1, 1], J[0, 0] * J[1, 1] - J[0, 1] * J[1, 0]
        disc = np.sqrt((tr * tr / 4 - det).astype(complex))
        return np.maximum(np.abs(tr / 2 + disc), np.abs(tr / 2 - disc))
    return np.max(np.abs(np.linalg.eigvals(np.moveaxis(J, -1, 0))), axis=1)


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
