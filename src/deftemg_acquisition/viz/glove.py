"""The live viewer's glove panels, for a Wuji Glove's LSL streams.

They read the streams published by ``WujiGloveRecorder(live=True)`` (``acquire`` / ``prompter``
with ``--wuji``), type ``Glove_<stream>``. Each panel
stays hidden until its stream appears, so armband-only sessions look as before. Under the band
RMS:

- **Glove contact** (``tactile_residual``, ``tactile_binary``): the glove's 24 x 31 taxel grid,
  each taxel's reading minus the no-contact baseline of the session's tactile calibration
  (zero the neutral colour, the scale the largest seen so far), taxels in contact outlined,
  masked ones grey.
- **Tactile zones** (``tactile_zones``): each zone's taxels as a grid, little finger to thumb
  with the palm below, coloured by their latest pressure (dark: no reading); **colour max** sets
  the pressure shown as full colour.
"""

from __future__ import annotations

import threading
from collections.abc import Callable

import numpy as np
import pylsl
import pyqtgraph as pg
from pyqtgraph.Qt import QtWidgets

from deftemg_acquisition.acquisition.lsl import STREAM_PREFIX
from deftemg_acquisition.acquisition.wuji.wuji_recorder import live_stream_type
from deftemg_acquisition.viz.viewer import Ring, ViewerPanel

NO_READING = (0.45, 0.45, 0.45, 0.35)  # RGBA of a taxel with no reading


def _labels(info: pylsl.StreamInfo) -> list[str]:
    ch = info.desc().child("channels").child("channel")
    out = []
    while not ch.empty():
        out.append(ch.child_value("label"))
        ch = ch.next_sibling()
    return out


def field_columns(labels: list[str], field: str) -> np.ndarray:
    """Columns of a frame field in a glove stream's flattened row (``wuji_recorder``'s
    ``flatten_fields``: ``field`` alone, or ``field_0``, ``field_1`` ...)."""
    return np.array([i for i, lab in enumerate(labels)
                     if lab == field or lab.rpartition("_")[0] == field], int)  # fmt: skip


class _StreamFinder:
    """One background thread listing the LSL streams every second, for every ``GloveInlet``.

    Used instead of a ``ContinuousResolver`` per stream: several of those in one process were
    seen to miss streams that appeared after they started, for a minute or more. A full
    listing found them every time.
    """

    def __init__(self):
        self._wanted: set[str] = set()
        self._found: dict[str, pylsl.StreamInfo] = {}
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None

    def want(self, stype: str) -> None:
        with self._lock:
            self._wanted.add(stype)
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(target=self._run, daemon=True, name="glove-find")
                self._thread.start()

    def take(self, stype: str) -> pylsl.StreamInfo | None:
        """The stream of type ``stype`` once found (then no longer searched for)."""
        with self._lock:
            info = self._found.pop(stype, None)
            if info is not None:
                self._wanted.discard(stype)
            return info

    def _run(self) -> None:
        while True:
            with self._lock:
                if not self._wanted:
                    self._thread = None
                    return
            for info in pylsl.resolve_streams(1.0):
                with self._lock:
                    if info.type() in self._wanted and info.name().startswith(STREAM_PREFIX):
                        self._found.setdefault(info.type(), info)


_finder = _StreamFinder()


class GloveInlet:
    """One glove stream, found in the background. Each new frame goes through ``select``
    (made from the stream's channel labels once found: (n, channels) -> (n, k)) into
    ``ring``, which keeps ``capacity`` rows."""

    def __init__(
        self, stream: str, select: Callable[[list[str]], Callable[[np.ndarray], np.ndarray]],
        capacity: int,
    ):  # fmt: skip
        self.stype = live_stream_type(stream)
        self._make_select = select
        self._capacity = capacity
        self.inlet: pylsl.StreamInlet | None = None
        self.labels: list[str] = []
        self.ring: Ring | None = None
        self.n = 0  # frames received
        _finder.want(self.stype)

    def poll(self) -> bool:
        """Pull new frames; True when the stream was found just now."""
        found = False
        if self.inlet is None:
            info = _finder.take(self.stype)
            if info is None:
                return False
            self.inlet = pylsl.StreamInlet(
                info, max_buflen=5, processing_flags=pylsl.proc_clocksync
            )
            self.labels = _labels(self.inlet.info())
            self._select = self._make_select(self.labels)
            k = self._select(np.zeros((1, len(self.labels)), np.float32)).shape[1]
            self.ring = Ring(self._capacity, k)
            found = True
        x, t = self.inlet.pull_chunk(timeout=0.0)
        if t:
            self.ring.extend(np.asarray(t), self._select(np.asarray(x, np.float32)))
            self.n += len(t)
        return found


def _header(title: str) -> tuple[QtWidgets.QWidget, QtWidgets.QVBoxLayout, QtWidgets.QHBoxLayout]:
    widget = QtWidgets.QWidget()
    lay = QtWidgets.QVBoxLayout(widget)
    lay.setContentsMargins(0, 0, 0, 0)
    head = QtWidgets.QHBoxLayout()
    lay.addLayout(head)
    widget.setVisible(False)  # until its stream appears
    return widget, lay, head


def _latest_fields(*fields: str) -> Callable[[list[str]], Callable[[np.ndarray], np.ndarray]]:
    """Keep only the columns of ``fields``, in that order."""

    def make(labels: list[str]) -> Callable[[np.ndarray], np.ndarray]:
        cols = np.concatenate([field_columns(labels, f) for f in fields])
        return lambda x: x[:, cols]

    return make


GRID = (24, 31)  # tactile_residual / tactile_binary: rows x columns, row-major


def residual_colors(
    residual: np.ndarray, binary: np.ndarray | None, vmax: float, cmap: pg.ColorMap
) -> np.ndarray:
    """RGBA (float, ``GRID`` x 4) of a ``tactile_residual`` frame: ``cmap`` over -``vmax`` ..
    ``vmax``, zero in the middle; grey where masked. ``tactile_binary`` marks masked taxels
    (-1); a residual of -1 is a valid value, so it marks one only without a binary frame."""
    r = residual.reshape(GRID)
    masked = binary.reshape(GRID) < 0 if binary is not None else r == -1.0
    colors = cmap.map(np.clip((r.ravel() / vmax + 1) / 2, 0, 1), "float")
    colors = np.asarray(colors, np.float32).reshape(*GRID, 4)
    colors[masked] = NO_READING
    return colors


def contact_cells(binary: np.ndarray) -> np.ndarray:
    """(row, column) of each taxel in contact in a ``tactile_binary`` frame."""
    return np.argwhere(binary.reshape(GRID) >= 0.5)


class ContactGrid(ViewerPanel):
    """The glove's taxel grid: the latest residual over the tactile calibration's baseline,
    taxels in contact outlined."""

    def __init__(self, height: int = 260):
        self.height = height
        self.residual = GloveInlet("tactile_residual", _latest_fields("data"), 2)
        self.binary = GloveInlet("tactile_binary", _latest_fields("data"), 2)
        self.cmap = pg.colormap.get("CET-D1")  # diverging: zero is the neutral colour
        self.vmax = 1.0
        self.widget, lay, head = _header("Glove contact")
        self.label = QtWidgets.QLabel("<b>Glove contact</b>")
        head.addWidget(self.label)
        head.addStretch()
        self.plot = pg.PlotWidget()
        self.plot.setAspectLocked(True)
        self.plot.invertY(True)  # row 0 at the top
        self.plot.hideAxis("left")
        self.plot.hideAxis("bottom")
        self.plot.setMouseEnabled(x=False, y=False)
        self.plot.setMinimumHeight(160)  # the side column's splitter would squeeze it away
        self.image = pg.ImageItem(axisOrder="row-major")
        self.plot.addItem(self.image)
        self.outline = pg.ScatterPlotItem(symbol="s", size=0.9, pxMode=False, brush=None,
                                          pen=pg.mkPen("w", width=1.5))  # fmt: skip
        self.plot.addItem(self.outline)
        lay.addWidget(self.plot)

    def poll(self) -> None:
        if self.residual.poll():
            self.widget.setVisible(True)
        self.binary.poll()

    @staticmethod
    def _latest(inlet: GloveInlet) -> np.ndarray | None:
        if inlet.ring is None or inlet.ring.n == 0:
            return None
        row = inlet.ring.latest(1)[1][0]
        return row if row.size == GRID[0] * GRID[1] else None

    def draw(self, now: float, window_s: float) -> None:
        residual = self._latest(self.residual)
        if residual is None:
            return
        binary = self._latest(self.binary)
        valid = binary >= 0 if binary is not None else residual != -1.0
        self.vmax = max(self.vmax, float(np.abs(residual[valid]).max(initial=0)))
        rgba = residual_colors(residual, binary, self.vmax, self.cmap)
        self.image.setImage((rgba * 255).astype(np.uint8), levels=(0, 255))
        cells = contact_cells(binary) if binary is not None else np.zeros((0, 2), int)
        self.outline.setData(pos=cells[:, ::-1] + 0.5)
        self.label.setText(f"<b>Glove contact</b> &nbsp; <i>live · {len(cells)} in contact · "
                           f"scale ±{self.vmax:.2f}</i>")  # fmt: skip


# tactile_zones: each zone's taxels as (rows, columns), row-major, in the panel's order
ZONE_GRIDS = {
    "pinky": (11, 5),
    "ring": (9, 6),
    "middle": (10, 6),
    "index": (9, 5),
    "thumb": (10, 5),
    "palm": (14, 22),
}
NO_CELL_READING = (0.1, 0.1, 0.12, 1.0)  # RGBA of a zone cell with no reading


def zone_colors(
    values: np.ndarray, grid: tuple[int, int], vmax: float, cmap: pg.ColorMap
) -> np.ndarray:
    """RGBA (float, rows x columns x 4) of one zone's pressures: ``cmap`` over 0..``vmax``,
    dark where there's no reading (-1). A zone not of the ``grid``'s size is one row."""
    shape = grid if values.size == grid[0] * grid[1] else (1, values.size)
    colors = np.asarray(cmap.map(np.clip(values / vmax, 0, 1), "float"), np.float32)
    colors[values < 0] = NO_CELL_READING
    return colors.reshape(*shape, 4)


class ZoneGrids(ViewerPanel):
    """Each tactile zone's taxels as a grid, coloured by their latest pressure."""

    def __init__(self, height: int = 300):
        self.height = height
        self.inlet = GloveInlet("tactile_zones", lambda labels: lambda x: x, 2)
        self.cmap = pg.colormap.get("plasma")
        self._cols: dict[str, np.ndarray] = {}
        self.widget, lay, head = _header("Tactile zones")
        self.label = QtWidgets.QLabel("<b>Glove tactile zones</b>")
        head.addWidget(self.label)
        head.addStretch()
        head.addWidget(QtWidgets.QLabel("colour max"))
        self.vmax = QtWidgets.QDoubleSpinBox()
        self.vmax.setRange(0.01, 10.0)
        self.vmax.setSingleStep(0.05)
        self.vmax.setValue(0.3)
        head.addWidget(self.vmax)

        self.grids = pg.GraphicsLayoutWidget()
        self.grids.setMinimumHeight(220)  # the side column's splitter would squeeze it away
        self.images: dict[str, pg.ImageItem] = {}
        fingers = [z for z in ZONE_GRIDS if z != "palm"]
        for z in ZONE_GRIDS:
            if z == "palm":
                plot = self.grids.addPlot(row=1, col=0, colspan=len(fingers), title=z)
            else:
                plot = self.grids.addPlot(row=0, col=fingers.index(z), title=z)
            plot.setAspectLocked(True)
            plot.invertY(True)  # row 0 at the top
            plot.hideAxis("left")
            plot.hideAxis("bottom")
            plot.setMouseEnabled(x=False, y=False)
            plot.hideButtons()
            self.images[z] = pg.ImageItem(axisOrder="row-major")
            plot.addItem(self.images[z])
        lay.addWidget(self.grids)

    def poll(self) -> None:
        if self.inlet.poll():
            self.widget.setVisible(True)

    def draw(self, now: float, window_s: float) -> None:
        if self.inlet.ring is None or self.inlet.ring.n == 0:
            return
        row = self.inlet.ring.latest(1)[1][0]
        if not self._cols:
            self._cols = {z: field_columns(self.inlet.labels, z) for z in ZONE_GRIDS}
        vmax, taxels, peak, where = self.vmax.value(), 0, 0.0, ""
        for z, grid in ZONE_GRIDS.items():
            values = row[self._cols[z]]
            rgba = zone_colors(values, grid, vmax, self.cmap)
            self.images[z].setImage((rgba * 255).astype(np.uint8), levels=(0, 255))
            valid = values[values >= 0]
            taxels += valid.size
            if valid.size and valid.max() > peak:
                peak, where = float(valid.max()), z
        where = f" ({where})" if where else ""
        self.label.setText(f"<b>Glove tactile zones</b> &nbsp; <i>live · {taxels} taxels · "
                           f"peak {peak:.3f}{where}</i>")  # fmt: skip


def glove_panels() -> list[ViewerPanel]:
    """The glove panels for the viewer's side column (needs a QApplication)."""
    return [ZoneGrids(), ContactGrid()]
