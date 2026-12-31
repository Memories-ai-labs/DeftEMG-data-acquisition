"""Trial-level control of an armband recording session.

This is the piece a cueing / prompt UI should drive: it knows nothing about keyboards.

    with AcquisitionSession(SessionConfig(port="/dev/cu.usbmodem1101")) as session:
        for task in ["rest", "pinch", "grip"]:
            show_cue(task)
            session.start_trial(label=task)
            wait_for_end()
            result = session.end_trial()
"""

from __future__ import annotations

import json
import logging
import re
import shutil
import subprocess
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from deftemg_acquisition.acquisition.armband.device import Armband, DeviceError
from deftemg_acquisition.acquisition.armband.protocol import STALL_GAP_S, FilterStatus
from deftemg_acquisition.acquisition.armband.recorder import TrialRecorder
from deftemg_acquisition.acquisition.peripherals.peripherals import Peripheral
from deftemg_acquisition.analysis.filtering import EmgFilter
from deftemg_acquisition.clock import HOST_CLOCK, anchor, host_ns
from deftemg_acquisition.system import keep_awake

log = logging.getLogger(__name__)


@dataclass
class SessionConfig:
    port: str | None = None  # None: auto-detect the single USB serial port
    powerline_hz: int = 60
    highpass_hz: int = 60
    # False: the armband's built-in filters (notch and high-pass together) off, raw 24-bit EMG
    filter_enabled: bool = True
    # With filter_enabled False, causal filters on the live EMG stream only (recordings stay
    # raw): high-pass in Hz (None: off) and a notch from live.LIVE_NOTCHES ("none", "50", "60",
    # "comb50", "comb60", "comb50all", "comb60all"); None: powerline_hz and every harmonic
    # ("comb60all" / "comb50all"), as filter-emg filters recordings by default.
    live_highpass_hz: float | None = 20.0
    live_notch: str | None = None
    data_dir: Path = Path("data/raw")
    # True: stream from session open to close and save only inside trials, so the live view
    # works between trials. False: StartDataAcq/StopDataAcq around every trial.
    continuous: bool = True
    live_stream: bool = True  # publish over LSL for the viewer (see live.py)
    # With live_stream, also publish the armband's serial bytes unchanged, for a session on
    # another computer (remote.RemoteArmband); never for a session that is itself remote
    raw_stream: bool = True
    session_name: str | None = None  # default: the start time, YYYYMMDD-HHMMSS
    metadata: dict[str, Any] = field(default_factory=dict)  # subject id, arm, notes, ...


@dataclass
class TrialResult:
    index: int
    label: str | None
    device_timestamp_ms: int  # value sent with TIME... (wall-clock Unix ms) at trial start
    host_start_ns: int  # host clock (see clock.py) when recording of this trial began
    host_end_ns: int  # host clock when recording of this trial ended
    n_emg: int
    n_imu: int
    n_dropped: int
    raw_path: str
    npz_path: str
    metadata: dict[str, Any] = field(default_factory=dict)
    n_stalls: int = 0  # times no data arrived for more than STALL_GAP_S
    stalled_s: float = 0.0  # total time without data
    host_clock: str = HOST_CLOCK
    # (wall_ns, host_ns) pairs at trial start (when TIME was set) and end; see clock.py
    anchor_start: dict[str, int] = field(default_factory=dict)
    anchor_end: dict[str, int] = field(default_factory=dict)
    sources: dict[str, Any] = field(default_factory=dict)  # per extra device (sources.py)

    @property
    def duration_s(self) -> float:
        return (self.host_end_ns - self.host_start_ns) / 1e9


class AcquisitionSession:
    """Owns one armband connection and records numbered trials into a session folder.

    Opening the session stops any ongoing acquisition and configures the built-in filters.
    Each trial sets the device clock to host Unix ms, records, then saves
    ``trial_NNN[_label].bin/.npz`` and appends a line to ``trials.jsonl``.

    In continuous mode (default) the device streams from :meth:`open` to :meth:`close` and a
    trial only selects which bytes are saved. Otherwise each trial sends StartDataAcq and
    StopDataAcq. If ``live_stream`` is set, all data and trial markers also go out over LSL.

    ``sources``: extra devices recorded with every trial (:class:`Peripheral`),
    e.g. a data glove; their arrays go into the same ``.npz``, prefixed with their name. A
    source with ``save_files(session_dir)`` writes its own files into the session folder.
    """

    def __init__(
        self,
        config: SessionConfig,
        device: Armband | None = None,
        sources: list[Peripheral] | tuple[Peripheral, ...] = (),
    ):
        self.config = config
        self.device = device or Armband(config.port)
        self.sources: list[Peripheral] = list(sources)
        names = [src.name for src in self.sources]
        if len(set(names)) != len(names):
            raise ValueError(f"source names must be unique: {names}")
        self._opened_sources: list[Peripheral] = []
        name = config.session_name or datetime.now().strftime("%Y%m%d-%H%M%S")
        self.session_dir = Path(config.data_dir) / name
        self.filter_status: FilterStatus | None = None
        self.trials: list[TrialResult] = []
        self._recorder: TrialRecorder | None = None
        self._pending: dict[str, Any] = {}
        self.live = None
        self.raw = None  # the serial bytes for other computers (remote.RawStreamer)
        self._caffeinate: subprocess.Popen | None = None

    # --- lifecycle ---------------------------------------------------------------------------

    def open(self) -> None:
        # USB is suspended while the computer sleeps, and the armband then stops sending.
        self._caffeinate = keep_awake()
        self.device.open()
        try:
            self.device.ensure_stopped()
            self.filter_status = self.device.configure_filters(
                self.config.powerline_hz, self.config.highpass_hz, self.config.filter_enabled
            )
            if self.config.live_stream:
                # imported lazily: pulls in liblsl
                from .armband.live import LiveStreamer, describe_filter, live_filter_config

                live = self.live_emg_filter()  # None: the armband has filtered already
                emg_filter = None
                if live is not None:
                    emg_filter = live_filter_config(live.highpass_hz, live.notch)
                    log.info("live EMG stream filters: %s", describe_filter(emg_filter))
                    if emg_filter.notch_hz not in (None, self.config.powerline_hz):
                        log.warning(
                            "live notch at %g Hz, but powerline_hz is %s: check the mains "
                            "frequency",
                            emg_filter.notch_hz,
                            self.config.powerline_hz,
                        )
                self.live = LiveStreamer(
                    self.source_id, self.filter_status.enabled, emg_filter=emg_filter
                )
                self.live.start()
                self.device.attach_sink("live", self.live)
                from .remote import RawStreamer, RemoteArmband

                if self.config.raw_stream and not isinstance(self.device, RemoteArmband):
                    self.raw = RawStreamer(self.source_id, self.filter_status, self.device.port)
                    self.device.attach_sink("raw", self.raw)
            if self.config.continuous:
                self.device.set_timestamp(anchor()["wall_ns"] // 1_000_000)
                self.device.start_acquisition()
            source_info = {}
            for src in self.sources:
                source_info[src.name] = src.open()
                self._opened_sources.append(src)
                log.info("source %s ready: %s", src.name, source_info[src.name])
        except BaseException:  # KeyboardInterrupt too: Ctrl+C while a source is opening
            self._shutdown()
            raise
        log.info("armband ready on %s: %s", self.device.port, self.filter_status)
        self.session_dir.mkdir(parents=True, exist_ok=True)
        try:
            for src in self._opened_sources:
                save_files = getattr(src, "save_files", None)
                if save_files is not None:
                    save_files(self.session_dir)
        except BaseException:
            self._shutdown()
            raise
        info = {
            "port": self.device.port,
            **self.device.describe(),
            "opened_at": datetime.now().isoformat(),
            "filter_status": asdict(self.filter_status),
            "continuous": self.config.continuous,
            "host_clock": HOST_CLOCK,
            "clock_anchor": anchor(),
            "metadata": self.config.metadata,
        }
        if self.sources:
            info["sources"] = source_info
        (self.session_dir / "session.json").write_text(json.dumps(info, indent=2))

    def source_status(self) -> dict[str, str]:
        """Each open source's current problem (its optional ``status()``), by name; empty when
        all is well. A status check that raises is reported as the problem."""
        problems = {}
        for src in self._opened_sources:
            status = getattr(src, "status", None)
            if status is None:
                continue
            try:
                problem = status()
            except Exception as e:
                problem = f"status check failed: {type(e).__name__}: {e}"
            if problem:
                problems[src.name] = problem
        return problems

    @property
    def source_id(self) -> str:
        """The ``source_id`` of the session's LSL streams (the viewer's ``--source``)."""
        return source_id_for(self.device.port)

    def live_emg_filter(self) -> EmgFilter | None:
        """The causal filter on live EMG (stream, viewer, effort meter), or None when the
        armband filters already (``filter_enabled``) or before :meth:`open`."""
        if self.filter_status is None or self.filter_status.enabled:
            return None
        notch = self.config.live_notch or f"comb{self.config.powerline_hz}all"
        return EmgFilter(self.config.live_highpass_hz, notch, zero_phase=False)

    def close(self) -> None:
        try:
            if self.in_trial:
                self.end_trial()
        finally:
            self._shutdown()

    def _shutdown(self) -> None:
        try:
            self.device.close()  # stops acquisition if running
        finally:
            if self.live is not None:
                self.live.stop()
                self.live = None
            for src in reversed(self._opened_sources):
                try:
                    src.close()
                except Exception:
                    log.exception("source %s: close failed", src.name)
            self._opened_sources = []
            self.raw = None
            if self._caffeinate is not None:
                self._caffeinate.terminate()
                self._caffeinate = None

    def __enter__(self) -> AcquisitionSession:
        self.open()
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # --- trials ------------------------------------------------------------------------------

    @property
    def in_trial(self) -> bool:
        return self._recorder is not None

    @property
    def next_index(self) -> int:
        return len(self.trials) + 1

    def start_trial(self, label: str | None = None, **metadata: Any) -> int:
        """Sync the device clock to the host, start streaming, and begin recording.

        Returns the trial index. ``metadata`` is stored with the trial (e.g. cue onset time).
        """
        if self.in_trial:
            raise DeviceError("a trial is already running")
        recorder = TrialRecorder()
        clock_anchor = anchor()  # the device clock is set from this wall-clock reading
        device_ts_ms = clock_anchor["wall_ns"] // 1_000_000
        self.device.set_timestamp(device_ts_ms)  # accepted while streaming, too
        self.device.attach_sink("trial", recorder)
        host_start_ns = host_ns()
        if not self.config.continuous:
            try:
                self.device.start_acquisition()
            except Exception:
                self.device.detach_sink("trial")
                raise
        for src in self.sources:
            try:
                src.start_acquisition(self.next_index, host_start_ns)
            except Exception:
                log.exception("source %s: start_trial failed", src.name)
        self._recorder = recorder
        self._pending = {
            "index": self.next_index,
            "label": label,
            "device_timestamp_ms": device_ts_ms,
            "host_start_ns": host_start_ns,
            "anchor_start": clock_anchor,
            "metadata": metadata,
        }
        if self.live is not None:
            self.live.push_marker(f"trial_start|{self.next_index}|{label or ''}")
        log.info("trial %d started (%s)", self.next_index, label or "unlabelled")
        return self.next_index

    def move_to(self, data_dir: Path) -> Path:
        """Move the session folder, with the trials saved so far, into ``data_dir``; later
        trials are saved there. Not during a trial, nor onto an existing folder of the same
        name. Returns the new session folder."""
        if self.in_trial:
            raise DeviceError("the session can't move during a trial")
        new = Path(data_dir).expanduser().resolve() / self.session_dir.name
        if new == self.session_dir.resolve():
            return self.session_dir
        if new.exists():
            raise FileExistsError(f"{new} already exists")
        new.parent.mkdir(parents=True, exist_ok=True)
        if self.session_dir.exists():
            shutil.move(self.session_dir, new)
        self.session_dir = new
        self.config.data_dir = new.parent

        def moved(path: str) -> str:
            return str(new / Path(path).name)

        self.trials = [replace(t, raw_path=moved(t.raw_path), npz_path=moved(t.npz_path))
                       for t in self.trials]  # fmt: skip
        log_file = new / "trials.jsonl"
        if log_file.exists():
            records = [json.loads(line) for line in log_file.read_text().splitlines() if line]
            for rec in records:
                rec["raw_path"], rec["npz_path"] = moved(rec["raw_path"]), moved(rec["npz_path"])
            log_file.write_text("".join(json.dumps(rec) + "\n" for rec in records))
        log.info("session moved to %s", new)
        return new

    def push_marker(self, marker: str) -> None:
        """Send an event marker over LSL (no-op without live streaming)."""
        if self.live is not None:
            self.live.push_marker(marker)

    def end_trial(self, arrays: dict[str, Any] | None = None, **metadata: Any) -> TrialResult:
        """Stop recording, save the trial, and return its summary.

        ``arrays`` are saved into the trial's ``.npz`` (e.g. prompt timings); ``metadata`` is
        stored in ``trials.jsonl`` alongside what was given to :meth:`start_trial`.
        """
        if self._recorder is None:
            raise DeviceError("no trial is running")
        recorder, pending = self._recorder, self._pending
        try:
            if not self.config.continuous:
                self.device.stop_acquisition()
        finally:
            host_end_ns = host_ns()
            anchor_end = anchor()
            self.device.detach_sink("trial")
            self._recorder = None
            self._pending = {}
            if self.live is not None:
                self.live.push_marker(f"trial_end|{pending['index']}")

        pending["metadata"] = {**pending["metadata"], **metadata}
        source_arrays, source_meta = self._end_sources(host_end_ns)
        stem = self.session_dir / f"trial_{pending['index']:03d}"
        if pending["label"]:
            stem = stem.with_name(f"{stem.name}_{_slug(pending['label'])}")
        enabled = self.filter_status.enabled if self.filter_status else True
        files = recorder.save(
            stem,
            filter_enabled=enabled,
            extra={
                "device_timestamp_ms": pending["device_timestamp_ms"],
                "host_start_ns": pending["host_start_ns"],
                "host_end_ns": host_end_ns,
                "host_clock": HOST_CLOCK,
                "anchor_wall_ns": pending["anchor_start"]["wall_ns"],
                "anchor_host_ns": pending["anchor_start"]["host_ns"],
                "anchor_end_wall_ns": anchor_end["wall_ns"],
                "anchor_end_host_ns": anchor_end["host_ns"],
                **source_arrays,
                **(arrays or {}),
            },
        )
        decoded = files.data
        gaps_s = np.diff(decoded["emg_host_time_ns"]) / 1e9
        stalls = gaps_s[gaps_s > STALL_GAP_S]
        result = TrialResult(
            anchor_end=anchor_end,
            n_stalls=len(stalls),
            stalled_s=round(float(stalls.sum()), 3),
            host_end_ns=host_end_ns,
            n_emg=len(decoded["emg_seq"]),
            n_imu=len(decoded["imu_seq"]),
            n_dropped=int(decoded["n_dropped"]),
            raw_path=str(files.raw),
            npz_path=str(files.npz),
            sources=source_meta,
            **pending,
        )
        self.trials.append(result)
        with open(self.session_dir / "trials.jsonl", "a") as f:
            f.write(json.dumps(asdict(result)) + "\n")
        log.info(
            "trial %d saved: %d EMG / %d IMU packets, %d dropped, %.2fs",
            result.index,
            result.n_emg,
            result.n_imu,
            result.n_dropped,
            result.duration_s,
        )
        if result.n_stalls:
            log.warning(
                "trial %d: data stalled %d times (%.1f s in total); see check-timing",
                result.index,
                result.n_stalls,
                result.stalled_s,
            )
        return result

    def _end_sources(self, host_end_ns: int) -> tuple[dict[str, Any], dict[str, Any]]:
        """Each source's arrays (prefixed with its name) and metadata for the ending trial; a
        source that fails is recorded as such and never stops the armband data being saved."""
        arrays: dict[str, Any] = {}
        meta: dict[str, Any] = {}
        for src in self.sources:
            try:
                src_arrays, src_meta = src.stop_acquisition(host_end_ns)
            except Exception as e:
                log.exception("source %s: end_trial failed", src.name)
                meta[src.name] = {"ok": False, "error": f"{type(e).__name__}: {e}"}
                continue
            arrays.update({f"{src.name}_{k}": v for k, v in src_arrays.items()})
            meta[src.name] = {"ok": True, **src_meta}
        return arrays, meta


def source_id_for(port: str | None) -> str:
    """The LSL ``source_id`` of a session on the armband at ``port`` (an ``Armband``'s port:
    the serial port, "simulated", "replay", "remote:<source>")."""
    return f"waveletech:{port}"


def _slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "-", s).strip("-")
