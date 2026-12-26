"""Wuji Glove tactile (per-taxel) calibration, run every session after the hand model's
(``WujiGloveRecorder.open``).

The glove's fabric stretches with the hand, which changes what its taxels read with nothing
touched. The SDK's ``calibrate_tactile`` guides the wearer through motions with every sensor
surface unloaded, fits a no-contact baseline per taxel that follows the hand pose, and
installs it on the glove; its ``tactile_residual`` and ``tactile_binary`` streams are measured
against that baseline. A failed or skipped calibration doesn't stop the session: those streams
then use the baseline the glove had before.
"""

import asyncio
import logging
from typing import Any

import pyqtgraph as pg
from pyqtgraph.Qt import QtCore, QtWidgets

from .calibration import SdkCalibrationWindow, run_window

log = logging.getLogger(__name__)

INSTRUCTION = "Move your hand through the motion. Don't touch anything with the glove."


def tactile_progress(fb: dict[str, Any]) -> tuple[str, str, float]:
    """A ``calibrate_tactile`` feedback dict as the step (e.g. ``2/5 · Claw curl``, or ""),
    the state and the state's progress (0..1)."""
    step = ""
    try:
        total = int(fb.get("step_total", 0) or 0)
        if total:
            name = str(fb.get("step_name", "")).replace("_", " ").capitalize()
            step = f"{int(fb.get('step_index', 0) or 0) + 1}/{total} · {name}"
        epochs = int(fb.get("epoch_total", 0) or 0)
        if epochs:
            epoch = int(fb.get("epoch", 0) or 0)
            return step, f"Fitting the baseline: epoch {epoch}/{epochs}", min(1.0, epoch / epochs)
        target = float(fb.get("collect_target", 0) or 0)
        if target > 0:
            done = float(fb.get("collect_elapsed", 0) or 0) / target
            return step, "Collecting: keep moving, touch nothing", max(0.0, min(1.0, done))
    except (TypeError, ValueError):
        pass
    what = str(fb.get("operation") or fb.get("state") or "working").replace("_", " ")
    return step, f"{what.capitalize()}…", 0.0


class TactileCalibrationWindow(SdkCalibrationWindow):
    """The tactile calibration of one glove: the motion, what to do, the state and the SDK's
    warnings after each motion. It runs hands-off: every motion is kept."""

    thread_name = "wuji-calibrate-tactile"
    warnings = QtCore.Signal(object)

    def __init__(self, glove: Any, side: str, seconds_per_pose: float, timeout_s: float):
        super().__init__()
        self.glove = glove
        self.seconds_per_pose, self.timeout_s = seconds_per_pose, timeout_s
        self.setWindowTitle(f"Wuji Glove tactile calibration: {side} hand")
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(40, 30, 40, 30)
        lay.setSpacing(14)
        lay.addWidget(self._label(f"{side.capitalize()} hand ({glove.serial_number}): tactile "
                                  "calibration", 13, "#9A9A9A"))  # fmt: skip
        self.step = self._label("Starting…", 30, bold=True)
        self.state = self._label("", 16, "#E69F00")
        self.current = QtWidgets.QProgressBar(maximum=1000, textVisible=False)
        self.hints = self._label("", 13, "#D55E00")
        self.hints.setAlignment(QtCore.Qt.AlignLeft | QtCore.Qt.AlignTop)
        lay.addWidget(self.step)
        lay.addWidget(self._label(INSTRUCTION, 18))
        lay.addWidget(self.state)
        lay.addWidget(self.current)
        lay.addWidget(self.hints, 1)
        skip = QtWidgets.QPushButton("Skip (Esc)")
        skip.clicked.connect(self.close)
        lay.addWidget(skip, 0, QtCore.Qt.AlignRight)
        self.resize(820, 520)
        self.warnings.connect(self._show_warnings)

    async def sdk_call(self) -> Any:
        return await self.glove.calibrate_tactile(
            seconds_per_pose=self.seconds_per_pose, timeout_s=self.timeout_s,
            on_feedback=self.feedback.emit, on_pose_prompt=self._pose_prompt,
        )  # fmt: skip

    def _pose_prompt(self, prompt: dict[str, Any]) -> str:
        """Called by the SDK before and after each motion (its thread): always go on."""
        if prompt.get("kind") == "pose_review":
            self.warnings.emit([str(w) for w in prompt.get("warnings") or []])
        return "proceed"

    def _show(self, fb: dict[str, Any]) -> None:
        step, state, progress = tactile_progress(fb)
        if step:
            self.step.setText(step)
        self.state.setText(state)
        self.current.setValue(int(progress * 1000))

    def _show_warnings(self, warnings: list[str]) -> None:
        self.hints.setText("\n".join(warnings[:8]))


def calibrate_tactile(glove: Any, side: str, *, seconds_per_pose: float = 30.0,
                      timeout_s: float = 1800.0) -> dict[str, Any]:  # fmt: skip
    """Run the SDK's tactile calibration on one connected glove in a
    ``TactileCalibrationWindow`` (blocks until it is done).

    Returns the SDK's summary with ``ok: True`` and ``seconds_per_pose``. A failure or a skip
    (Esc / Skip) is logged and returned as ``ok: False`` with ``skipped`` and ``error``, not
    raised. Ctrl+C in the terminal raises ``KeyboardInterrupt``.
    """
    pg.mkQApp("Wuji Glove calibration")
    result = run_window(TactileCalibrationWindow(glove, side, seconds_per_pose, timeout_s))
    if isinstance(result, asyncio.CancelledError):
        log.warning("wuji %s: tactile calibration skipped; the glove's previous baseline is "
                    "used", side)  # fmt: skip
        return {"ok": False, "skipped": True, "error": "skipped"}
    if isinstance(result, BaseException):
        error = f"{type(result).__name__}: {result}"
        log.warning("wuji %s: tactile calibration failed (%s); the glove's previous baseline "
                    "is used", side, error)  # fmt: skip
        return {"ok": False, "skipped": False, "error": error}
    log.info("wuji %s tactile calibration: %s taxels alive, %s %% dead", side,
             result.get("alive_taxels"), result.get("dead_pct"))  # fmt: skip
    return {**result, "ok": True, "seconds_per_pose": seconds_per_pose}
