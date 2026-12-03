"""The interactive viewer: an anywidget canvas fed with intermediate forms (``Layers``).

It handles pan, zoom, clicks and draggable handles in JavaScript; Python only
re-renders when the visible window changes. Handles and atlas targets write
straight into parameter models (``host.getModel``), which re-runs the cells that
depend on the parameter.
"""

from __future__ import annotations

import threading
import time
import traceback
from pathlib import Path
from typing import Any, Callable

import anywidget
import traitlets as t

from ._layers import Layers

STATIC = Path(__file__).parent / "static"


class Viewer(anywidget.AnyWidget):
    _esm = STATIC / "viewer.js"
    _css = STATIC / "viewer.css"
    spec = t.Dict({}).tag(sync=True)
    blobs = t.List(t.Bytes()).tag(sync=True)
    handles = t.List([]).tag(sync=True)
    targets = t.List([]).tag(sync=True)
    links = t.List([]).tag(sync=True)  # refs of viewers that follow this one's pan and zoom
    follow = t.Dict({}).tag(sync=True)  # written by a linked viewer in JavaScript
    width = t.Int(440).tag(sync=True)
    height = t.Int(440).tag(sync=True)

    def __init__(self, **kw):
        super().__init__(**kw)
        self.on_msg(self._on_msg)
        self._source: Any = None
        self._view: tuple | None = None
        self._home: tuple | None = None
        self._key: str | None = None
        self._marker: Any = None
        self._on_click: Callable | None = None
        self._on_ready: Callable | None = None
        self._on_cell: Callable | None = None
        self._on_export: Callable | None = None
        self.cost = 0.0  # seconds taken by the last full-quality render
        self.gen = 0  # bumped whenever what is shown changes; background work checks it
        self.last_layers: Layers | None = None
        self._acked = -1
        self._seq = 0
        self._ack_cv = threading.Condition()

    # -- binding ------------------------------------------------------------------
    def bind(self, source, *, key: str, size, handles=(), targets=(), on_click=None, marker=None, links=()) -> None:
        """Show ``source`` (anything with ``render(extent, size, quality)``)."""
        if key != self._key:
            self._view = None
            self._key = key
        self._source = source
        self._on_click = on_click
        self._on_cell = None
        self._on_ready = None
        self._on_export = None
        self._marker = marker
        self.gen += 1
        with self.hold_sync():
            self.width, self.height = int(size[0]), int(size[1])
            self.handles = list(handles)
            self.targets = list(targets)
            self.links = list(links)

    @property
    def size(self) -> tuple[int, int]:
        return (self.width, self.height)

    @property
    def view(self) -> tuple | None:
        return self._view

    def render_source(self, quality: float = 1.0) -> Layers:
        t0 = time.perf_counter()
        out = self._source.render(self._view, self.size, quality)
        if quality >= 1.0:
            self.cost = time.perf_counter() - t0
        return out

    @property
    def ref(self) -> str:
        return "anywidget:" + self.model_id

    def push(self, layers: Layers, req: int | None = None, fmt: str = "png", extra: dict | None = None) -> None:
        spec, blobs = layers.to_wire(fmt)
        if self._view is None:
            self._home = tuple(layers.extent)
        spec.update(req=req, marker=self._marker, home=list(self._home or layers.extent), gen=self.gen, seq=self._seq, **(extra or {}))
        self._seq += 1  # every push differs, so traitlets always syncs it
        self.last_layers = layers
        with self.hold_sync():
            self.blobs = blobs
            self.spec = spec

    def wait_ack(self, gen: int, timeout: float = 10.0) -> bool:
        """Block until the browser has drawn a frame of generation >= gen.

        Background threads must wait for this before pushing: their messages travel
        on a separate stream and could otherwise reach the browser before the
        widget itself exists, and be dropped.
        """
        with self._ack_cv:
            return self._ack_cv.wait_for(lambda: self._acked >= gen, timeout)

    def set_marker(self, marker) -> None:
        self._marker = marker
        if self.spec:
            self.spec = {**self.spec, "marker": marker, "req": -1}

    def show_error(self, err: BaseException) -> None:
        msg = "".join(traceback.format_exception_only(type(err), err)).strip()
        self.spec = {**(self.spec or {"layers": [], "extent": [0, 1, 0, 1]}), "error": msg, "req": -1}

    # -- messages from JS ----------------------------------------------------------
    def _on_msg(self, _w, content: dict, _buffers) -> None:
        kind = content.get("kind")
        try:
            if kind == "view" and self._source is not None:
                self.gen += 1
                self._view = None if content.get("home") else tuple(map(float, content["extent"]))
                final = bool(content.get("final", True))
                layers = self.render_source(1.0 if final else 0.5)
                self.push(layers, req=content.get("req"), fmt="png" if final else "jpeg")
            elif kind == "click" and self._on_click is not None:
                self._on_click(float(content["x"]), float(content["y"]))
            elif kind == "ack":
                with self._ack_cv:
                    self._acked = max(self._acked, int(content.get("gen", -1)))
                    self._ack_cv.notify_all()
            elif kind == "ready" and self._on_ready is not None:
                self._on_ready()
            elif kind == "cell" and self._on_cell is not None:
                self._on_cell(int(content["i"]))
            elif kind == "export" and self._on_export is not None:
                self._on_export()
        except Exception as e:  # shown on the canvas: a callback has no cell to raise into
            self.show_error(e)

    # -- animation -------------------------------------------------------------------
    def send_frame(self, i: int, layers: Layers, fmt: str = "jpeg") -> None:
        spec, blobs = layers.to_wire(fmt)
        self.send({"kind": "frame", "i": i, "spec": spec}, buffers=blobs)

    def send_cell(self, key: str, i: int, layers: Layers, fmt: str = "png") -> None:
        spec, blobs = layers.to_wire(fmt)
        self.send({"kind": "cell", "key": key, "i": i, "spec": spec}, buffers=blobs)
