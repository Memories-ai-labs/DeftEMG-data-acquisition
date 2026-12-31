"""Wuji Glove as a session source: buffering, converters, failure isolation (no glove needed)."""

import os
import sys
import time
from types import SimpleNamespace as NS

import numpy as np
import pytest

from deftemg_acquisition.acquisition import AcquisitionSession, Armband, SessionConfig
from deftemg_acquisition.acquisition.armband.sim import SimulatedArmband
from deftemg_acquisition.acquisition.wuji import StreamBuffer, WujiGloveRecorder, wuji_recorder
from deftemg_acquisition.acquisition.wuji.wuji_recorder import STREAMS
from deftemg_acquisition.clock import host_ns


def _frame(seq, data):
    return NS(header=NS(seq=seq, timestamp_us=1000 * seq, frame_id=""), data=data)


def test_stream_buffer_keeps_only_the_trial_window():
    buf = StreamBuffer("tactile", STREAMS["tactile"])
    buf.add(_frame(0, [0.0, 0.0]), t_ns=50)  # before any trial: not kept
    buf.start(100)
    buf.add(_frame(1, [1.0, 2.0]), t_ns=90)  # arrived before the trial's start time
    buf.add(_frame(2, [3.0, 4.0]), t_ns=150)
    buf.add(_frame(4, [5.0, 6.0]), t_ns=200)
    buf.add(NS(header=NS(seq=5, timestamp_us=0)), t_ns=210)  # no data: counted as an error
    buf.add(_frame(6, [7.0, 8.0]), t_ns=400)  # after the end time
    arrays, summary = buf.stop(300)
    assert arrays["tactile_host_ns"].tolist() == [150, 200]
    assert arrays["tactile_seq"].tolist() == [2, 4]
    assert arrays["tactile_dev_us"].tolist() == [2000, 4000]
    assert arrays["tactile_data"].shape == (2, 2)
    assert summary["n_frames"] == 2 and summary["n_seq_skipped"] == 1
    assert summary["n_errors"] == 1 and buf.n_received == 6
    buf.add(_frame(7, [0.0, 0.0]), t_ns=500)  # between trials: not kept
    assert buf.stop(600)[1]["n_frames"] == 0


def test_a_non_numeric_frame_is_an_error_and_the_columns_stay_aligned():
    buf = StreamBuffer("tactile", STREAMS["tactile"])
    buf.start(0)
    buf.add(_frame(1, [1.0, 2.0]), t_ns=10)
    buf.add(_frame(2, ["nope", "nope"]), t_ns=20)
    buf.add(_frame(3, [3.0, 4.0]), t_ns=30)
    arrays, summary = buf.stop(100)
    assert arrays["tactile_data"].tolist() == [[1.0, 2.0], [3.0, 4.0]]
    assert arrays["tactile_host_ns"].tolist() == [10, 30]
    assert summary["n_errors"] == 1


def test_a_ragged_stream_fails_its_trial_and_the_others_are_kept():
    rec = WujiGloveRecorder()
    ragged = StreamBuffer("A_ragged", STREAMS["tactile"])
    good = StreamBuffer("A_tactile", STREAMS["tactile"])
    rec.buffers = {("A", "ragged"): ragged, ("A", "tactile"): good}  # the failing one first
    rec.start_acquisition(0, 0)
    ragged.add(_frame(1, [1.0, 2.0]), t_ns=10)
    ragged.add(_frame(2, [3.0]), t_ns=20)
    assert ragged._host == [] and ragged._fields == {}  # freed as soon as it fails
    ragged.add(_frame(3, [6.0, 7.0]), t_ns=25)  # not kept once failed
    assert ragged._host == []
    good.add(_frame(1, [4.0, 5.0]), t_ns=10)
    arrays, meta = rec.stop_acquisition(30)
    assert arrays["A_tactile_data"].tolist() == [[4.0, 5.0]]
    assert not any(key.startswith("A_ragged") for key in arrays)
    assert meta["streams"]["A_tactile"]["n_frames"] == 1
    assert meta["streams"]["A_ragged"]["ok"] is False
    assert meta["streams"]["A_ragged"]["error"].startswith("ValueError")
    assert not ragged._recording and not good._recording  # neither keeps recording

    rec.start_acquisition(1, 100)  # the next trial starts afresh
    ragged.add(_frame(4, [8.0]), t_ns=110)
    arrays, meta = rec.stop_acquisition(200)
    assert arrays["A_ragged_data"].tolist() == [[8.0]]


class _Value:
    def __init__(self, value):
        self.value = value

    def get(self):
        return self.value


class _Resource:
    def __init__(self, glove, topic):
        self.glove, self.topic = glove, topic

    def subscribe_with_callback(self, callback, on_error):
        self.glove.callbacks[self.topic] = callback
        return NS(close=lambda: None)


class _NotOffered(Exception):
    pass


class _FakeGlove:
    def __init__(self, sn, side, offers):
        self.serial_number, self.side, self.offers, self.callbacks = sn, side, offers, {}

    def hand_side(self):
        return _Value(self.side)

    def version(self):
        return _Value("1.0")

    def __getattr__(self, topic):
        if topic not in STREAMS:
            raise AttributeError(topic)
        if topic not in self.offers:
            raise _NotOffered(topic)
        return lambda: _Resource(self, topic)


@pytest.fixture
def fake_sdk(monkeypatch):
    """A stand-in for ``wuji_sdk``: ``scan`` finds the gloves of ``found`` ({sn: side}), each
    offering the streams of ``offers``."""
    found: dict[str, str] = {}
    offers = set(STREAMS)
    connected: dict[str, _FakeGlove] = {}
    users = [{"user_id": "", "display_name": "Default"}]
    current = [""]

    class SdkManager:
        @staticmethod
        def instance():
            return SdkManager

        @staticmethod
        def scan():
            return [NS(sn=sn, device_type="glove") for sn in found]

        @staticmethod
        def connect(sn, device_name):
            connected[device_name] = _FakeGlove(sn, found[sn], offers)
            return connected[device_name]

        @staticmethod
        def disconnect(device_name):
            del connected[device_name]

        @staticmethod
        def list_users():
            return users

        @staticmethod
        def create_user(display_name):
            users.append({"user_id": f"u{len(users)}", "display_name": display_name})
            return users[-1]

        @staticmethod
        def switch_user(user_id):
            current[0] = user_id

    sdk = NS(SdkManager=SdkManager, DeviceType=NS(WujiGlove="glove"), WujiException=_NotOffered)
    monkeypatch.setitem(sys.modules, "wuji_sdk", sdk)
    monkeypatch.setattr(wuji_recorder, "calibrate", lambda glove, side: {"urdf": f"{side}.urdf"})
    monkeypatch.setattr(wuji_recorder, "calibrate_tactile",
                        lambda glove, side, seconds_per_pose: {
                            "ok": True, "seconds_per_pose": seconds_per_pose})  # fmt: skip
    return NS(found=found, offers=offers, connected=connected, users=users, current=current)


def test_glove_sn_selects_among_the_gloves_found(fake_sdk):
    fake_sdk.found.update({"A": "left", "B": "left"})
    fake_sdk.offers.intersection_update({"tactile", "tactile_zones"})
    rec = WujiGloveRecorder(sn="A")
    assert rec.open() == {"A": {"hand_side": "left", "firmware": "1.0",
                                "streams": ["tactile", "tactile_zones"],  # those offered
                                "calibration": {"urdf": "left.urdf"},
                                "tactile_calibration": {"ok": True,
                                                        "seconds_per_pose": 30.0}}}  # fmt: skip
    assert [g.serial_number for g in fake_sdk.connected.values()] == ["A"]
    rec.close()
    assert not fake_sdk.connected


def test_sdk_telemetry_is_disabled_before_the_sdk_is_imported(fake_sdk, monkeypatch):
    for name in (
        "WUJI_TELEMETRY_DISABLE",
        "WUJI_TELEMETRY_NO_UPLOAD",
        "WUJI_DEVICE_TELEMETRY_DISABLE",
    ):
        monkeypatch.delenv(name, raising=False)
    fake_sdk.found.update({"A": "left"})
    rec = WujiGloveRecorder()
    rec.open()
    rec.close()
    for name in (
        "WUJI_TELEMETRY_DISABLE",
        "WUJI_TELEMETRY_NO_UPLOAD",
        "WUJI_DEVICE_TELEMETRY_DISABLE",
    ):
        assert os.environ[name] == "1"


def test_every_session_calibrates_under_one_sdk_user(fake_sdk):
    fake_sdk.found.update({"A": "left"})
    for _ in range(2):
        rec = WujiGloveRecorder()
        rec.open()
        rec.close()
    assert [u["display_name"] for u in fake_sdk.users] == ["Default", "deftemg"]
    assert fake_sdk.current == ["u1"]


def test_the_calibrated_hand_model_is_kept_as_it_was(fake_sdk, monkeypatch, tmp_path):
    urdf = tmp_path / "sdk" / "left_hand.urdf"
    urdf.parent.mkdir()
    urdf.write_text("<robot name='A'/>")
    monkeypatch.setattr(wuji_recorder, "calibrate",
                        lambda glove, side: {"calibrated_urdf": str(urdf)})  # fmt: skip
    fake_sdk.found.update({"A": "left"})
    rec = WujiGloveRecorder()
    info = rec.open()
    assert info["A"]["hand_model_file"] == "wuji_glove_A_left_hand.urdf"
    urdf.write_text("<robot name='next calibration'/>")  # the SDK replaces its file
    session_dir = tmp_path / "session"
    session_dir.mkdir()
    rec.save_files(session_dir)
    assert (session_dir / "wuji_glove_A_left_hand.urdf").read_text() == "<robot name='A'/>"
    rec.close()


def test_a_failed_connection_disconnects_the_glove_already_open(fake_sdk, monkeypatch):
    import wuji_sdk

    fake_sdk.found.update({"A": "left", "B": "left"})
    connect = wuji_sdk.SdkManager.connect

    def fail_the_second(sn, device_name):
        if sn == "B":
            raise RuntimeError("usb")
        return connect(sn, device_name)

    monkeypatch.setattr(wuji_sdk.SdkManager, "connect", fail_the_second)
    with pytest.raises(RuntimeError, match="usb"):
        WujiGloveRecorder().open()
    assert not fake_sdk.connected  # glove A was connected, then disconnected


def test_a_failure_while_reading_the_glove_closes_it(fake_sdk, monkeypatch):
    fake_sdk.found.update({"A": "left"})
    fake_sdk.offers.intersection_update({"tactile"})

    def fail(self):
        raise RuntimeError("firmware")

    monkeypatch.setattr(_FakeGlove, "version", fail)
    with pytest.raises(RuntimeError, match="firmware"):
        WujiGloveRecorder().open()
    assert not fake_sdk.connected


def test_glove_sn_not_found_is_an_error(fake_sdk):
    fake_sdk.found.update({"A": "left"})
    with pytest.raises(RuntimeError, match="glove C not found; found: A"):
        WujiGloveRecorder(sn=["A", "C"]).open()
    assert not fake_sdk.connected


def test_gloves_are_recorded_by_serial_number(fake_sdk):
    fake_sdk.found.update({"A": "left", "B": "left"})  # the same side: kept apart all the same
    fake_sdk.offers.intersection_update({"tactile"})
    rec = WujiGloveRecorder()
    info = rec.open()
    assert [info[sn]["streams"] for sn in "AB"] == [["tactile"], ["tactile"]]
    rec.start_acquisition(0, host_ns())
    for i, glove in enumerate(fake_sdk.connected.values()):
        glove.callbacks["tactile"](_frame(1, [float(i)]))
    arrays, meta = rec.stop_acquisition(host_ns())
    assert arrays["A_tactile_data"].tolist() == [[0.0]]
    assert arrays["B_tactile_data"].tolist() == [[1.0]]
    assert sorted(meta["streams"]) == ["A_tactile", "B_tactile"]
    rec.close()
    assert not fake_sdk.connected


def _session(tmp_path, sources):
    config = SessionConfig(data_dir=tmp_path, session_name="s", live_stream=False)
    return AcquisitionSession(config, device=Armband("sim", ser=SimulatedArmband()),
                              sources=sources)  # fmt: skip


class _Failing:
    name = "glove"
    closed = False

    def open(self):
        return {}

    def start_acquisition(self, index, host_start_ns):
        raise RuntimeError("start bug")

    def stop_acquisition(self, host_end_ns):
        raise RuntimeError("glove unplugged")

    def close(self):
        self.closed = True


def test_failing_source_never_loses_the_emg(tmp_path):
    src = _Failing()
    with _session(tmp_path, [src]) as session:
        session.start_trial()
        time.sleep(0.2)
        result = session.end_trial()
    assert len(np.load(result.npz_path)["emg_uv"]) > 0
    assert result.sources["glove"] == {"ok": False, "error": "RuntimeError: glove unplugged"}
    assert src.closed


def test_a_stream_with_no_frames_is_not_ok():
    rec = WujiGloveRecorder()
    silent = StreamBuffer("A_silent", STREAMS["tactile"])
    good = StreamBuffer("A_tactile", STREAMS["tactile"])
    rec.buffers = {("A", "silent"): silent, ("A", "tactile"): good}
    rec.start_acquisition(0, 0)
    good.add(_frame(1, [1.0, 2.0]), t_ns=10)
    arrays, meta = rec.stop_acquisition(20)
    assert meta["ok"] is False and meta["error"] == "streams failed: A_silent"
    assert meta["streams"]["A_silent"]["ok"] is False
    assert meta["streams"]["A_silent"]["n_frames"] == 0
    assert "ok" not in meta["streams"]["A_tactile"]
    assert arrays["A_tactile_data"].tolist() == [[1.0, 2.0]]  # still saved
    assert arrays["A_silent_host_ns"].tolist() == []


def test_the_prompter_names_a_source_that_failed(tmp_path):
    import pyqtgraph as pg

    from deftemg_acquisition.tasks.app import TaskWindow
    from deftemg_acquisition.tasks.sequence import Prompt, Sequence

    seq = Sequence("a", "single", [Prompt(0.1, 0.1, ("thumb",), ("low",))])
    pg.mkQApp()
    with _session(tmp_path, [_Failing()]) as session:
        win = TaskWindow(session, [(tmp_path / "a.json", seq)], tail_s=0.1)
        assert "saved without" not in win.prompter.message
        win.start_block()
        win.end_block(completed=False)
        assert "Last block saved without:\nglove: RuntimeError: glove unplugged" in (
            win.prompter.message
        )
        win.close()


def test_the_glove_status_names_silent_streams():
    rec = WujiGloveRecorder()
    tactile = StreamBuffer("A_tactile", STREAMS["tactile"], "tactile")
    poses = StreamBuffer("A_tip_poses", STREAMS["tactile"], "tip_poses")
    rec.buffers = {("A", "tactile"): tactile, ("A", "tip_poses"): poses}
    assert rec.status() == "A: no data"  # nothing since subscribing
    tactile.add(_frame(1, [1.0]), t_ns=host_ns())  # between trials: still counts
    assert rec.status() == "A: no tip_poses"
    poses.add(_frame(1, [1.0]), t_ns=host_ns())
    assert rec.status() is None
    tactile.last_ns -= int(2e9)  # silent for 2 s
    assert rec.status() == "A: no tactile"
    tactile.add(_frame(2, [1.0]), t_ns=host_ns())
    rec.subscriptions = [NS(is_active=True), NS(is_active=False)]  # the SDK stopped one
    assert rec.status() == "A: no tip_poses"


class _Unwell(_Failing):
    problem: str | None = "no data"

    def start_acquisition(self, index, host_start_ns):
        pass

    def stop_acquisition(self, host_end_ns):
        return {}, {}

    def status(self):
        return self.problem


def test_the_session_collects_the_sources_status(tmp_path):
    class Broken(_Unwell):
        name = "other"

        def status(self):
            raise RuntimeError("bug")

    src = _Unwell()
    with _session(tmp_path, [src, Broken()]) as session:
        assert session.source_status() == {
            "glove": "no data",
            "other": "status check failed: RuntimeError: bug",
        }
        src.problem = None
        assert session.source_status() == {"other": "status check failed: RuntimeError: bug"}


def test_the_prompter_shows_a_source_problem_during_a_block(tmp_path):
    import pyqtgraph as pg

    from deftemg_acquisition.tasks.app import TaskWindow
    from deftemg_acquisition.tasks.sequence import Prompt, Sequence

    seq = Sequence("a", "single", [Prompt(0.1, 0.1, ("thumb",), ("low",))])
    pg.mkQApp()
    src = _Unwell()
    src.problem = None
    with _session(tmp_path, [src]) as session:
        win = TaskWindow(session, [(tmp_path / "a.json", seq)], tail_s=0.1)
        win.check_sources()
        assert win.prompter.warning == ""
        win.start_block()
        src.problem = "A: no data"  # the glove is unplugged during the block
        win.check_sources()
        assert win.running and win.prompter.warning == "glove: A: no data"
        win.prompter.grab()  # the band is drawn
        src.problem = None
        win.check_sources()
        assert win.prompter.warning == ""
        win.close()


def test_a_source_saves_its_files_with_the_session(tmp_path):
    class Saving(_Failing):
        def save_files(self, session_dir):
            (session_dir / "glove_model.urdf").write_text("<robot/>")

    with _session(tmp_path, [Saving()]) as session:
        path = session.session_dir / "glove_model.urdf"
        assert path.read_text() == "<robot/>"


def test_source_open_failure_aborts_the_session(tmp_path):
    class NoGlove(_Failing):
        def open(self):
            raise RuntimeError("no glove found")

    src = NoGlove()
    with pytest.raises(RuntimeError, match="no glove found"):
        with _session(tmp_path, [src]):
            pass


def test_ctrl_c_while_opening_shuts_the_armband_down(tmp_path):
    class Stopping(_Failing):
        def open(self):
            raise KeyboardInterrupt

    session = _session(tmp_path, [Stopping()])
    with pytest.raises(KeyboardInterrupt):
        session.open()  # __enter__ would not run __exit__ if this escaped open()
    assert session.device._ser is None


def test_ctrl_c_quits_calibration():
    import asyncio
    import signal
    import threading

    import pyqtgraph as pg
    from pyqtgraph.Qt import QtCore

    from deftemg_acquisition.acquisition.wuji.calibration import calibrate

    class Glove:
        serial_number = "A"

        async def calibrate(self, **_kwargs):
            await asyncio.sleep(30)
            return {"calibrated_urdf": "unused"}

    pg.mkQApp()
    QtCore.QTimer.singleShot(50, lambda: signal.raise_signal(signal.SIGINT))
    with pytest.raises(KeyboardInterrupt):
        calibrate(Glove(), "left", timeout_s=1)
    for thread in threading.enumerate():
        if thread.name == "wuji-calibrate":
            thread.join(timeout=2)
            assert not thread.is_alive()


def test_point_cloud_converter():
    from deftemg_acquisition.acquisition.wuji.wuji_recorder import CLOUD_POINTS

    pts = np.arange(10 * 5, dtype=np.float32).reshape(10, 5)  # x, y, z, pressure, extra
    frame = NS(point_stride=20, data=list(pts.tobytes()))  # the SDK gives a list of bytes
    out = STREAMS["tactile_point_cloud"](frame)
    assert out["position"].shape == (CLOUD_POINTS, 3)
    assert out["position"][:10].tolist() == pts[:, :3].tolist()
    assert out["pressure"][:10].tolist() == pts[:, 3].tolist()
    assert np.isnan(out["position"][10:]).all()  # a shorter cloud is padded
    big = np.zeros((CLOUD_POINTS + 7, 4), np.float32)
    assert STREAMS["tactile_point_cloud"](NS(point_stride=16, data=big.tobytes()))[
        "pressure"].shape == (CLOUD_POINTS,)  # fmt: skip


def test_glove_panel_selectors():
    from deftemg_acquisition.acquisition.wuji.wuji_recorder import flatten_fields
    from deftemg_acquisition.viz.glove import field_columns

    labels, row = flatten_fields({"thumb": [0.2, -1.0, 0.4], "palm": [-1.0, -1.0],
                                  "index": [1.0]})  # fmt: skip
    assert field_columns(labels, "thumb").tolist() == [0, 1, 2]


def test_a_calibration_window_hands_back_the_sdk_result_or_its_error():
    import pyqtgraph as pg
    from pyqtgraph.Qt import QtWidgets

    from deftemg_acquisition.acquisition.wuji.calibration import SdkCalibrationWindow, run_window

    class Window(SdkCalibrationWindow):
        def __init__(self, outcome):
            super().__init__()
            self.state = QtWidgets.QLabel()
            self.outcome = outcome

        async def sdk_call(self):
            if isinstance(self.outcome, Exception):
                raise self.outcome
            return self.outcome

    pg.mkQApp()
    assert run_window(Window({"done": 1})) == {"done": 1}
    error = run_window(Window(ValueError("no pose")))
    assert isinstance(error, ValueError) and str(error) == "no pose"


def test_tactile_calibration_progress_text():
    from deftemg_acquisition.acquisition.wuji.tactile_calibration import tactile_progress

    collecting = {"step_index": 1, "step_total": 5, "step_name": "claw_curl",
                  "collect_elapsed": 15.0, "collect_target": 30.0}  # fmt: skip
    assert tactile_progress(collecting) == (
        "2/5 · Claw curl",
        "Collecting: keep moving, touch nothing",
        0.5,
    )
    step, state, p = tactile_progress({"operation": "train", "epoch": 12, "epoch_total": 60})
    assert (step, state, p) == ("", "Fitting the baseline: epoch 12/60", pytest.approx(0.2))
    assert tactile_progress({"operation": "install"}) == ("", "Install…", 0.0)
    assert tactile_progress({"collect_target": "?"})[2] == 0.0  # odd values: no progress


class _TactileGlove:
    serial_number = "A"

    def __init__(self, outcome=None, wait_s=0.0):
        self.outcome, self.wait_s, self.answers, self.kwargs = outcome, wait_s, [], {}

    async def calibrate_tactile(self, **kwargs):
        import asyncio

        self.kwargs = kwargs
        kwargs["on_feedback"]({"step_index": 0, "step_total": 1, "step_name": "abduction",
                               "collect_elapsed": 1.0, "collect_target": 2.0})  # fmt: skip
        self.answers.append(kwargs["on_pose_prompt"]({"kind": "pose_review",
                                                      "warnings": ["too still"]}))  # fmt: skip
        await asyncio.sleep(self.wait_s)
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return self.outcome


def test_tactile_calibration_returns_the_sdk_summary():
    import pyqtgraph as pg

    from deftemg_acquisition.acquisition.wuji.tactile_calibration import calibrate_tactile

    pg.mkQApp()
    glove = _TactileGlove({"alive_taxels": 540, "dead_pct": 1.6, "installed": True})
    result = calibrate_tactile(glove, "left", seconds_per_pose=10.0)
    assert result == {"alive_taxels": 540, "dead_pct": 1.6, "installed": True, "ok": True,
                      "seconds_per_pose": 10.0}  # fmt: skip
    assert glove.kwargs["seconds_per_pose"] == 10.0
    assert glove.answers == ["proceed"]  # hands-off: every motion is kept


def test_a_failed_tactile_calibration_is_reported_not_raised():
    import pyqtgraph as pg

    from deftemg_acquisition.acquisition.wuji.tactile_calibration import calibrate_tactile

    pg.mkQApp()
    result = calibrate_tactile(_TactileGlove(RuntimeError("dataset invalid")), "left")
    assert result == {"ok": False, "skipped": False, "error": "RuntimeError: dataset invalid"}


def test_esc_skips_the_tactile_calibration():
    import pyqtgraph as pg
    from pyqtgraph.Qt import QtCore, QtWidgets

    from deftemg_acquisition.acquisition.wuji.tactile_calibration import (
        TactileCalibrationWindow,
        calibrate_tactile,
    )

    def close_it():
        for w in QtWidgets.QApplication.topLevelWidgets():
            if isinstance(w, TactileCalibrationWindow) and w.isVisible():
                w.close()

    pg.mkQApp()
    QtCore.QTimer.singleShot(100, close_it)
    result = calibrate_tactile(_TactileGlove({}, wait_s=30), "left")
    assert result == {"ok": False, "skipped": True, "error": "skipped"}


def test_ctrl_c_quits_the_tactile_calibration():
    import signal
    import threading

    import pyqtgraph as pg
    from pyqtgraph.Qt import QtCore

    from deftemg_acquisition.acquisition.wuji.tactile_calibration import calibrate_tactile

    pg.mkQApp()
    QtCore.QTimer.singleShot(50, lambda: signal.raise_signal(signal.SIGINT))
    with pytest.raises(KeyboardInterrupt):
        calibrate_tactile(_TactileGlove({}, wait_s=30), "left")
    for thread in threading.enumerate():
        if thread.name == "wuji-calibrate-tactile":
            thread.join(timeout=2)
            assert not thread.is_alive()


def test_each_glove_calibrates_hand_then_taxels_then_streams(fake_sdk, monkeypatch):
    fake_sdk.found.update({"A": "left", "B": "right"})
    steps = []

    def hand(glove, side):
        steps.append(("hand", glove.serial_number, bool(glove.callbacks)))
        return {}

    def taxels(glove, side, seconds_per_pose):
        steps.append(("taxels", glove.serial_number, seconds_per_pose, bool(glove.callbacks)))
        return {"ok": True}

    monkeypatch.setattr(wuji_recorder, "calibrate", hand)
    monkeypatch.setattr(wuji_recorder, "calibrate_tactile", taxels)
    rec = WujiGloveRecorder(tactile_seconds=12.0)
    info = rec.open()
    assert steps == [("hand", "A", False), ("taxels", "A", 12.0, False),
                     ("hand", "B", False), ("taxels", "B", 12.0, False)]  # fmt: skip
    assert all(g.callbacks for g in fake_sdk.connected.values())  # then subscribed
    assert info["B"]["tactile_calibration"] == {"ok": True}
    rec.close()


def test_a_failed_tactile_calibration_still_records(fake_sdk, monkeypatch):
    fake_sdk.found.update({"A": "left"})
    failed = {"ok": False, "skipped": False, "error": "RuntimeError: dataset invalid"}
    monkeypatch.setattr(wuji_recorder, "calibrate_tactile", lambda *a, **k: failed)
    rec = WujiGloveRecorder()
    info = rec.open()
    assert info["A"]["tactile_calibration"] == failed
    assert "tactile_residual" in info["A"]["streams"]
    rec.close()


def test_the_residual_and_contact_grids_are_recorded(fake_sdk):
    fake_sdk.found.update({"A": "left"})
    rec = WujiGloveRecorder()
    rec.open()
    glove = next(iter(fake_sdk.connected.values()))
    rec.start_acquisition(0, host_ns())
    glove.callbacks["tactile_residual"](_frame(1, [0.5] * 744))
    glove.callbacks["tactile_binary"](_frame(1, [0.0] * 743 + [1.0]))
    arrays, _ = rec.stop_acquisition(host_ns())
    assert arrays["A_tactile_residual_data"].shape == (1, 744)
    assert arrays["A_tactile_binary_data"][0, -1] == 1.0
    rec.close()


def test_tactile_seconds_option_reaches_the_recorder():
    import argparse

    from deftemg_acquisition.acquisition import wuji

    ap = argparse.ArgumentParser()
    wuji.add_arguments(ap)
    assert ap.parse_args([]).wuji_tactile_seconds == 30.0
    args = ap.parse_args(["--wuji", "--wuji-tactile-seconds", "10"])
    assert wuji.sources_from_args(args)[0].tactile_seconds == 10.0


def test_contact_grid_colours_and_cells():
    import pyqtgraph as pg

    from deftemg_acquisition.viz.glove import GRID, NO_READING, contact_cells, residual_colors

    cmap = pg.colormap.get("CET-D1")

    def color(x):
        return np.asarray(cmap.map(np.array([x]), "float"), float)[0].tolist()

    residual = np.zeros(744, np.float32)
    residual[0], residual[1] = 2.0, -2.0
    binary = np.zeros(744, np.float32)
    binary[0], binary[743] = 1.0, -1.0
    colors = residual_colors(residual, binary, 2.0, cmap)
    assert colors.shape == (*GRID, 4)
    assert colors[0, 0].tolist() == pytest.approx(color(1.0))
    assert colors[0, 1].tolist() == pytest.approx(color(0.0))
    assert colors[0, 2].tolist() == pytest.approx(color(0.5))  # zero: the neutral middle
    assert colors[23, 30].tolist() == pytest.approx(list(NO_READING))  # masked by the binary
    residual[5] = -1.0  # a valid residual once a binary frame says the taxel is fine
    assert colors[0, 5].tolist() != pytest.approx(list(NO_READING))
    assert residual_colors(residual, binary, 2.0, cmap)[0, 5].tolist() == pytest.approx(
        color(0.25))  # fmt: skip
    assert residual_colors(residual, None, 2.0, cmap)[0, 5].tolist() == pytest.approx(
        list(NO_READING))  # fmt: skip
    assert contact_cells(binary).tolist() == [[0, 0]]


def test_zone_cells_are_coloured_by_pressure():
    import pyqtgraph as pg

    from deftemg_acquisition.viz.glove import NO_CELL_READING, ZONE_GRIDS, zone_colors

    assert {z: r * c for z, (r, c) in ZONE_GRIDS.items()} == {
        "pinky": 55, "ring": 54, "middle": 60, "index": 45, "thumb": 50, "palm": 308}  # fmt: skip
    cmap = pg.colormap.get("plasma")
    values = np.zeros(50, np.float32)
    values[0], values[1], values[2] = -1.0, 0.6, 0.15
    rgba = zone_colors(values, ZONE_GRIDS["thumb"], 0.3, cmap)
    assert rgba.shape == (10, 5, 4)
    assert tuple(rgba[0, 0]) == pytest.approx(NO_CELL_READING)
    assert rgba[0, 1] == pytest.approx(np.asarray(cmap.map(1.0, "float")))  # clipped at max
    assert rgba[0, 2] == pytest.approx(np.asarray(cmap.map(0.5, "float")))
    assert zone_colors(values[:7], ZONE_GRIDS["thumb"], 0.3, cmap).shape == (1, 7, 4)  # odd size


def test_the_zone_panel_shows_the_latest_frame():
    import pyqtgraph as pg

    from deftemg_acquisition.acquisition.wuji.wuji_recorder import flatten_fields
    from deftemg_acquisition.viz.glove import ZONE_GRIDS, ZoneGrids
    from deftemg_acquisition.viz.viewer import Ring

    pg.mkQApp()
    panel = ZoneGrids()
    frame = {z: np.zeros(r * c, np.float32) for z, (r, c) in ZONE_GRIDS.items()}
    frame["index"][3] = 0.9
    frame["palm"][:4] = -1.0
    labels, row = flatten_fields(frame)
    panel.inlet.labels, panel.inlet.ring = labels, Ring(2, len(row))
    panel.inlet.ring.extend(np.array([0.0]), row[None, :])
    panel.draw(0.0, 10.0)
    for z, (r, c) in ZONE_GRIDS.items():
        assert panel.images[z].image.shape == (r, c, 4), z
    assert "peak 0.900 (index)" in panel.label.text()
    assert "568 taxels" in panel.label.text()  # 572 cells, 4 without a reading


def test_the_contact_panel_shows_the_latest_frame():
    import pyqtgraph as pg

    from deftemg_acquisition.viz.glove import ContactGrid
    from deftemg_acquisition.viz.viewer import Ring

    pg.mkQApp()
    panel = ContactGrid()
    residual = np.zeros(744, np.float32)
    residual[10] = 3.0
    binary = np.zeros(744, np.float32)
    binary[[10, 11]] = 1.0
    for inlet, row in ((panel.residual, residual), (panel.binary, binary)):
        inlet.ring = Ring(2, 744)
        inlet.ring.extend(np.array([0.0]), row[None, :])
    panel.draw(0.0, 10.0)
    assert panel.vmax == 3.0  # the largest |residual| so far, at least 1
    assert panel.image.image.shape == (24, 31, 4)
    assert "2 in contact" in panel.label.text()
