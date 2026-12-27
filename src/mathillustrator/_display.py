"""Display: persistent viewers per cell, layouts, progressive refinement.

A cell that re-runs (because a parameter moved) gets back the *same* viewer
widget, so marimo does not remount it and a drag in progress survives
(design/PHASE0.md: reused instances are not remounted).
"""

from __future__ import annotations

import contextvars
import functools
import sys
import threading
from typing import Any, Callable

import marimo as mo
import numpy as np

from ._fingerprint import fingerprint
from ._theme import _session, current, using
from ._viewer import Viewer

_LOCK = threading.Lock()
_RECORD: contextvars.ContextVar[list | None] = contextvars.ContextVar("mi_record", default=None)
_REPLAY: contextvars.ContextVar[list | None] = contextvars.ContextVar("mi_replay", default=None)


def _exec_context():
    try:
        from marimo._runtime.context import get_context

        return get_context().execution_context
    except Exception:
        return None


WASM = sys.platform == "emscripten"  # Pyodide (marimo html-wasm): no threads


def _thread():
    """The marimo thread running this code, or None (main thread, headless, WebAssembly)."""
    if WASM or not in_marimo():
        return None
    try:
        return mo.current_thread()
    except Exception:
        return None


def _ack(viewer, gen: int):
    """Work step: wait until the browser has drawn generation ``gen`` (polling in WebAssembly,
    blocking in a thread; nothing to wait for headless)."""
    if WASM:
        for _ in range(200):  # about 10 s
            if viewer._acked >= gen:
                return
            yield 0.05
    elif _thread() is not None:
        viewer.wait_ack(gen)


def _spawn(steps) -> None:
    """Run a generator of work steps after the cell: in a marimo thread, as an asyncio task
    in WebAssembly (each step yields to the browser), or at once when headless."""
    if WASM and in_marimo():
        import asyncio

        async def drive():
            try:
                for pause in steps:
                    await asyncio.sleep(pause or 0)
            except Exception as e:  # pragma: no cover - shown in the browser console
                print(f"mathillustrator: {type(e).__name__}: {e}", file=sys.stderr)

        asyncio.ensure_future(drive())
    elif in_marimo() and _exec_context() is not None:
        mo.Thread(target=lambda: [None for _ in steps], daemon=True).start()
    else:
        for _ in steps:
            pass


def in_marimo() -> bool:
    try:
        from marimo._runtime.context import get_context

        get_context()
        return True
    except Exception:
        return False


def _keep_across_reruns(widget) -> bool:
    """Let a widget's comm survive re-runs of the cell that created it.

    marimo closes every comm opened by a cell when the cell re-runs. A lifecycle
    item whose ``dispose`` returns False is kept instead, so we swap marimo's item
    for one that closes the comm only when the cell is deleted. If marimo's
    internals differ, nothing is changed and the viewer is recreated each run.
    """
    try:
        from marimo._plugins.ui._impl.anywidget.init import CommLifecycleItem
        from marimo._runtime.cell_lifecycle_item import CellLifecycleItem
        from marimo._runtime.context import get_context

        class KeepOnRerun(CellLifecycleItem):
            def __init__(self, comm):
                self._comm = comm

            def create(self, context) -> None:
                del context

            def dispose(self, context, deletion: bool) -> bool:
                del context
                if deletion:
                    self._comm.close()
                    return True
                return False

        for items in get_context().cell_lifecycle_registry.registry.values():
            for item in list(items):
                if isinstance(item, CommLifecycleItem) and getattr(item, "_comm", None) is widget.comm:
                    items.discard(item)
                    items.add(KeepOnRerun(widget.comm))
                    return True
    except Exception:
        pass
    return False


def _closed(widget) -> bool:
    return bool(getattr(getattr(widget, "comm", None), "_closed", False))


def viewer_slot(tag: str) -> Viewer:
    """The viewer for the n-th display of kind ``tag`` in the running cell (new outside marimo)."""
    replay = _REPLAY.get()
    if replay is not None:  # redrawing after a parameter change: the same viewers, in the same order
        return replay.pop(0)
    v = _slot(tag)
    record = _RECORD.get()
    if record is not None:
        record.append(v)
    return v


_VIEWERS = "_mathillustrator_viewers"  # kept on the session, like the theme


def _slot(tag: str) -> Viewer:
    ec, session = _exec_context(), _session()
    cell = getattr(ec, "cell_id", None)
    if cell is None or session is None:
        return Viewer()
    with _LOCK:
        # with `marimo run` every reader has a session in this process, and the cells have the same ids in all
        if not hasattr(session, _VIEWERS):
            setattr(session, _VIEWERS, ({}, {}))
        slots, runs = getattr(session, _VIEWERS)
        run = runs.get(cell)
        if run is None or run[0] is not ec:  # keep a reference so identity is a reliable run token
            run = [ec, {}]
            runs[cell] = run
        k = run[1].get(tag, 0)
        run[1][tag] = k + 1
        key = (cell, tag, k)
        v = slots.get(key)
        if v is None or _closed(v):
            v = slots[key] = Viewer()
            _keep_across_reruns(v)
        return v


def _follows(show):
    """Redraw a display when a parameter created in the same cell changes.

    marimo re-runs the cells that *use* a control, never the cell that defines it, so
    ``p = mi.param(...); mi.map(f, p=p)`` in one cell would not update. For such parameters
    the display listens to the parameter itself and redraws into the same viewers.
    Parameters defined in other cells are left to marimo's reactivity (no double work).
    """

    @functools.wraps(show)
    def wrapper(x):
        if _RECORD.get() is not None or _REPLAY.get() is not None:
            return show(x)  # nested in another display
        record: list = []
        token = _RECORD.set(record)
        try:
            out = show(x)
        finally:
            _RECORD.reset(token)
        cell = getattr(_exec_context(), "cell_id", None)
        own = [p for p in x.controls() if cell is not None and getattr(p, "_mi_cell", None) == cell]
        if own and record:

            def changed(_change):
                token = _REPLAY.set(list(record))
                try:
                    show(x)
                except Exception as e:  # no cell to raise into: shown on the picture
                    record[0].show_error(e)
                finally:
                    _REPLAY.reset(token)

            for p in own:
                p.widget.observe(changed, names="value")
        return out

    return wrapper


def fit_size(extent, base: int = 440, lo: int = 180, hi: int = 620) -> tuple[int, int]:
    """Plot size with the aspect ratio of a planar extent."""
    if extent is None:
        return (520, 300)
    r = (extent[3] - extent[2]) / (extent[1] - extent[0])
    w, h = base, base * r
    if h > hi:
        w, h = base * hi / h, hi
    if h < lo:
        h = lo
        w = min(620, lo / r)
    return (int(round(w)), int(round(h)))


def _layout(main, controls: list) -> Any:
    if not controls:
        return main
    return mo.hstack([main, mo.vstack(controls, gap=0.5)], justify="start", align="start", gap=1.0)


def refine(viewer: Viewer, levels=(0.25, 0.5, 1.0)) -> None:
    """Show a coarse rendering now, then refine in a background thread (marimo) or at once."""
    gen = viewer.gen
    has = getattr(viewer._source, "has_cached", None)
    if has is not None and has(viewer.view, viewer.size):
        levels = (1.0,)  # nothing to wait for: skip the coarse pass (no flicker on re-runs)
    viewer.push(viewer.render_source(levels[0]))
    if len(levels) == 1:
        return

    def work():
        th = _thread()
        yield from _ack(viewer, gen)  # headless: no browser will acknowledge
        for q in levels[1:]:
            if viewer.gen != gen or (th is not None and th.should_exit):
                return
            try:
                layers = viewer.render_source(q)
            except Exception as e:
                viewer.show_error(e)
                return
            if viewer.gen != gen:
                return
            viewer.push(layers)
            yield 0

    _spawn(work())


def _view_key(src) -> str:
    obj = getattr(src, "obj", src)
    return fingerprint(type(src).__name__, getattr(obj, "fn", None), getattr(obj, "on", None),
                       getattr(src, "axes", None))


# -- objects --------------------------------------------------------------------------


SLOW = 0.25  # seconds: above this, show a half-resolution picture first and refine it in the background


def bind_object(v: Viewer, obj, base: int = 440, links=()) -> None:
    """Bind and draw; errors raise in the cell, with a traceback."""
    home = obj.home()
    size = fit_size(home, base=base) if home is not None else obj.default_size()
    if base != 440 and home is None:
        size = (int(size[0] * base / 440), int(size[1] * base / 440))
    handles = obj.handles() if hasattr(obj, "handles") else []
    v.bind(obj, key=_view_key(obj), size=size, handles=handles, links=links)
    if v.cost > SLOW:
        refine(v, levels=(0.5, 1.0))
    else:
        v.push(v.render_source(1.0))


@_follows
def show_object(obj, tag: str = "object") -> Any:
    v = viewer_slot(tag)
    bind_object(v, obj)
    out = _layout(v, obj.controls())
    cap = caption(obj)
    return out if cap is None else mo.vstack([mo.md(f"${cap}$"), out], gap=0.25)


def caption(obj) -> str | None:
    """The formula of an object defined by a SymPy expression, in LaTeX; None otherwise."""
    fn = getattr(obj, "fn", None)
    if type(fn).__name__ != "SymbolicFunction":
        return None
    try:
        return fn.caption(obj.mode, bool(getattr(obj, "flow", False)))
    except Exception:  # a caption never stops a picture
        return None


# -- atlas ----------------------------------------------------------------------------


@_follows
def show_atlas(atlas) -> Any:
    m = viewer_slot("atlas-map")
    o = viewer_slot("atlas-object")
    bind_atlas(m, atlas, lambda target_obj: bind_object(o, target_obj, base=340))
    return _layout(mo.hstack([m, o], justify="start", align="start", gap=1.0), atlas.controls())


def bind_atlas(m: Viewer, atlas, show_selected=None, base: int = 440) -> None:
    """The map of an atlas: clicks write the parameters and (optionally) show the object there."""
    from ._params import Param

    obj = atlas.obj

    targets = []
    if atlas.complex_name and isinstance(obj.params.get(atlas.complex_name), Param):
        targets.append({"ref": obj.params[atlas.complex_name].ref, "map": "complex", "kind": "complex"})
    elif not atlas.complex_name:
        for axis, which in zip(atlas.axes, ("x", "y")):
            p = obj.params.get(axis.name)
            if isinstance(p, Param):
                targets.append({"ref": p.ref, "map": which, "kind": p.kind})

    def marker_for(sel):
        if atlas.complex_name:
            return [sel.real, sel.imag]
        return list(sel) if atlas.dim == 2 else [sel[0]]

    def on_click(x, y):
        point = (x, y) if atlas.dim == 2 else (x,)
        m.set_marker([x, y] if atlas.dim == 2 else [x])
        if show_selected is not None:
            show_selected(atlas.object_at(point))

    msize = fit_size(atlas.home(), base=base) if atlas.dim == 2 else (int(520 * base / 440), int(320 * base / 440))
    m.bind(atlas, key=_view_key(atlas), size=msize, targets=targets, on_click=on_click,
           marker=marker_for(atlas.selected()))
    refine(m)
    if show_selected is not None:
        show_selected(obj)


# -- animation ------------------------------------------------------------------------


@_follows
def show_animation(anim) -> Any:
    v = viewer_slot("animation")
    first_obj = anim.frame(0)
    extent = anim.extent()
    size = fit_size(extent) if extent is not None else first_obj.default_size()
    v.bind(anim, key=_view_key(anim) + str(anim.frames), size=size)
    gen = v.gen
    frames: list = []
    first = anim.render_frame(0, extent, size, 1.0)

    def push_all():
        for i, layers in enumerate(list(frames)):
            v.send_frame(i, layers)

    def export():
        theme = current()

        def work():
            yield 0
            try:
                from ._video import has_ffmpeg

                fmt = "mp4" if has_ffmpeg() else "gif"  # no ffmpeg (e.g. WebAssembly): an animated GIF
                with using(theme):
                    data = anim.video(fmt=fmt, progress=lambda i, n: v.send({"kind": "export", "done": i, "n": n}))
                v.send({"kind": "video", "name": f"animation.{fmt}", "mime": f"video/{fmt}" if fmt != "gif"
                        else "image/gif"}, buffers=[data])
            except Exception as e:
                v.send({"kind": "export", "error": str(e)})

        if WASM:
            _spawn(work())
        else:
            threading.Thread(target=lambda: [None for _ in work()], daemon=True).start()

    v._on_ready = push_all
    v._on_export = export
    v.push(first, extra={"anim": {"n": anim.frames, "fps": anim.fps, "export": True}})

    def work():
        th = _thread()
        yield from _ack(v, gen)
        live = th is not None or (WASM and in_marimo())
        n = anim.frames if live else min(anim.frames, 3)  # headless: nobody watches the stream
        for i in range(n):
            if v.gen != gen or (th is not None and th.should_exit):
                return
            try:
                layers = first if i == 0 else anim.render_frame(i, extent, size, like=first)
            except Exception as e:
                v.show_error(e)
                return
            if v.gen != gen:
                return
            frames.append(layers)
            v.send_frame(i, layers)
            yield 0

    _spawn(work())
    anim._frames_cache = frames
    return _layout(v, anim.controls())


# -- contact sheet ----------------------------------------------------------------------


def _sheet_targets(sheet) -> list[dict]:
    from ._objects import split_key
    from ._operators import _params_of
    from ._params import Param

    params = _params_of(sheet.obj)
    out = []
    for name in sheet.names:
        base, idx = split_key(name)
        p = params.get(base)
        if not isinstance(p, Param):
            continue
        vals = []
        for c in sheet.cells:
            v = c[name]
            if idx is not None:
                arr = np.array(p.value, copy=True)
                arr[idx] = v
                v = arr
            vals.append(p.encode(v))
        out.append({"ref": p.ref, "values": vals})
    return out


def _sheet_selected(sheet) -> int:
    from ._objects import resolve, split_key
    from ._operators import _params_of

    params = _params_of(sheet.obj)
    for i, c in enumerate(sheet.cells):
        ok = True
        for name, v in c.items():
            base, idx = split_key(name)
            cur = resolve(params.get(base))
            cur = np.asarray(cur)[idx] if idx is not None else cur
            try:
                ok &= bool(np.all(np.asarray(cur) == np.asarray(v)))
            except Exception:
                ok = False
        if ok:
            return i
    return -1


@_follows
def show_sheet(sheet) -> Any:
    from ._fingerprint import CACHE
    from ._layers import Layers

    m = viewer_slot("sheet")
    o = viewer_slot("sheet-object")
    key = fingerprint(sheet, current())
    tw, th = sheet.thumb
    size = (sheet.cols * (tw + 6) - 6, sheet.rows * (th + 14 + 6))
    labels = [sheet.label(i) for i in range(len(sheet.cells))]
    sel = _sheet_selected(sheet)
    m.bind(sheet, key=key, size=size, targets=_sheet_targets(sheet))
    gen = m.gen
    done: dict[int, Any] = {}

    def cell(i):
        return CACHE.get(fingerprint("sheet-cell", key, i), lambda: sheet.render_cell(i))

    def resend():
        for i, layers in list(done.items()):
            m.send_cell(key, i, layers)

    def on_cell(i):
        bind_object(o, sheet.cell(i), base=340)

    m.push(Layers((0.0, 1.0, 0.0, 1.0), []), extra={"sheet": {
        "key": key, "n": len(sheet.cells), "cols": sheet.cols, "rows": sheet.rows, "tw": tw, "th": th,
        "labels": labels, "selected": sel}})
    m._on_ready = resend
    m._on_cell = on_cell

    def work():
        th_ = _thread()
        yield from _ack(m, gen)
        for i in range(len(sheet.cells)):
            if m.gen != gen or (th_ is not None and th_.should_exit):
                return
            try:
                layers = cell(i)
            except Exception as e:
                m.show_error(e)
                return
            if m.gen != gen:
                return
            done[i] = layers
            m.send_cell(key, i, layers)
            yield 0

    _spawn(work())
    bind_object(o, sheet.cell(sel) if sel >= 0 else sheet.obj, base=340)
    return _layout(mo.hstack([m, o], justify="start", align="start", gap=1.0), sheet.controls())


# -- compare ----------------------------------------------------------------------------


@_follows
def show_compare(cmp) -> Any:
    views = [viewer_slot("compare") for _ in cmp.objs]
    from ._atlas import Atlas

    def linkable(o):
        return not isinstance(o, Atlas) and hasattr(o, "home") and not getattr(o, "is_space", lambda: False)()

    homes = [o.home() if linkable(o) else None for o in cmp.objs]
    linked = [i for i, h in enumerate(homes) if h is not None and homes.count(h) > 1]
    base = 440 if len(cmp.objs) <= 2 else 320

    for i, (v, o) in enumerate(zip(views, cmp.objs)):
        if isinstance(o, Atlas):  # the map only: the object is already among the compared views
            bind_atlas(v, o, base=base if len(cmp.objs) <= 2 else 280)
            continue
        links = [views[j].ref for j in linked if j != i and homes[j] == homes[i]] if i in linked else []
        bind_object(v, o, base=base, links=links)
    return _layout(mo.hstack(views, justify="start", align="start", gap=1.0), cmp.controls())


# -- controls ---------------------------------------------------------------------------


def controls(*objs) -> Any:
    """All parameters of the given objects in the sidebar (layout only)."""
    seen, params = set(), []
    for o in objs:
        for p in o.controls():
            if id(p) not in seen:
                seen.add(id(p))
                params.append(p)
    return mo.sidebar([mo.vstack(params, gap=0.5)])


def static(obj, size=None) -> Any:
    """A static picture of an object (``mo.image``), for PDF exports and slides."""
    home = obj.home()
    size = size or (fit_size(home) if home is not None else obj.default_size())
    return mo.image(obj.render(None, size).to_png(size), width=size[0])


__all__ = ["controls", "show_animation", "show_atlas", "show_compare", "show_object", "show_sheet", "static"]
