import json
import time
import uuid

import numpy as np
import pytest

from deftemg_acquisition.acquisition import AcquisitionSession, Armband, SessionConfig, decode
from deftemg_acquisition.acquisition.armband import protocol as P
from deftemg_acquisition.acquisition.armband.device import (
    _ARMBAND_USB_PID,
    _ARMBAND_USB_VID,
    DeviceError,
    _pick_port,
)
from deftemg_acquisition.acquisition.armband.sim import SimulatedArmband


def emg_packet(seq: int, counts: list[int]) -> bytes:
    body = b"".join(int(c).to_bytes(2, "big", signed=True) for c in counts)
    return P.SYNC + bytes([P.TYPE_EMG, seq & 0xFF]) + body


def imu_packet(seq: int, device_ms: int) -> bytes:
    words = [366, 0, -4, -3, 1433, 12212, 10620, 4100]
    body = b"".join(w.to_bytes(2, "big", signed=True) for w in words)
    body += bytes([87]) + device_ms.to_bytes(8, "big") + bytes(11)
    return P.SYNC + bytes([P.TYPE_IMU, seq & 0xFF]) + body


def test_command_formats():
    assert P.set_timestamp_cmd(0x000001A056048660) == "TIME000001A056048660"
    assert P.set_powerline_freq_cmd(60) == "SetPFFilterFreq-60"
    assert P.set_highpass_freq_cmd(60) == "SetHPFilterFreq-60"
    assert P.set_filter_enabled_cmd(False) == "SetFilterEN-0"
    assert P.FilterStatus.parse(b"junk1-60-20\r\n") == P.FilterStatus(True, 60, 20)


def test_decode_filter_on_with_garbage_and_drop():
    counts = list(range(-9, 9))
    stream = b"StartDataAcq\r\n" + emg_packet(254, counts) + imu_packet(255, 1234)
    stream += emg_packet(1, counts)  # seq 0 dropped across the wrap
    stream += emg_packet(2, counts)[:20]  # truncated tail
    d = decode(stream)
    assert len(d.emg_seq) == 2 and len(d.imu_seq) == 1
    np.testing.assert_array_equal(d.emg_seq, [254, 257])
    assert d.n_dropped == 1
    np.testing.assert_allclose(d.emg_uv[0], np.array(counts) / 7.5)
    assert d.device_time_ms[0] == 1234
    assert d.temperature_c[0] == pytest.approx(36.6)
    assert d.gyro_rad_s[0, 1] == pytest.approx(-4 * 0.001225)
    assert d.battery_mv[0] == 4100 and d.battery_pct[0] == 87


def test_decode_filter_off_24bit():
    counts = [-(2**23), 2**23 - 1] + [0] * 16
    body = b"".join(c.to_bytes(3, "big", signed=True) for c in counts)
    pkt = P.SYNC + bytes([P.TYPE_EMG, 7]) + body
    assert len(pkt) == P.PACKET_LEN_FILTER_OFF
    d = decode(pkt * 3, filter_enabled=False)
    assert d.emg_counts.shape == (3, 18)
    assert d.emg_counts[0, 0] == -(2**23) and d.emg_counts[0, 1] == 2**23 - 1


def test_stream_decoder_matches_batch_decode():
    rng = np.random.default_rng(1)
    stream = b"junk" + b"".join(
        imu_packet(i, i) if i % 10 == 9 else emg_packet(i, rng.integers(-500, 500, 18))
        for i in range(600)
    )
    stream = stream[:5000] + stream[5000 + 41 :]  # lose one packet mid-stream
    stream += P.SYNC + bytes(
        [P.TYPE_EMG]
    )  # the live decoder holds the last packet until a header follows
    whole = decode(stream)
    dec = P.StreamDecoder()
    cuts = np.sort(rng.integers(0, len(stream), 80))
    chunks = np.split(np.frombuffer(stream, np.uint8), cuts)
    parts = [dec.feed(c.tobytes()) for c in chunks]
    for field in ("emg_uv", "emg_seq", "imu_seq", "device_time_ms"):
        got = np.concatenate([getattr(d, field) for d in parts])
        np.testing.assert_array_equal(got, getattr(whole, field))
    assert dec.n_dropped_total == whole.n_dropped == 1
    dec = P.StreamDecoder()
    dec.feed(stream[:100])
    tail = 100 - (4 + 2 * 41)  # after the junk and two whole packets: a packet's start
    assert dec.n_carried == tail and dec.feed(b"").n_dropped == 0
    dec.reset()
    assert dec.n_carried == 0


def run_trial(tmp_path, continuous, live_stream=False):
    sim = SimulatedArmband()
    config = SessionConfig(
        data_dir=tmp_path, session_name="s1", continuous=continuous, live_stream=live_stream
    )
    session = AcquisitionSession(config, device=Armband("sim", ser=sim))
    session.open()
    assert session.filter_status == P.FilterStatus(True, 60, 60)
    time.sleep(0.2)
    session.start_trial(label="pinch index")
    time.sleep(0.3)
    result = session.end_trial()
    return sim, session, result


@pytest.mark.parametrize("continuous", [True, False])
def test_session_trial_flow(tmp_path, continuous):
    sim, session, result = run_trial(tmp_path, continuous)
    session.close()

    sent = sim.commands
    assert sent[:4] == ["StopDataAcq", "SetPFFilterFreq-60", "SetHPFilterFreq-60",
                        "GetFilterStatus"]  # fmt: skip
    if continuous:  # stream from open; TIME at trial start while streaming; stop at close
        assert sent[4].startswith("TIME") and sent[5] == "StartDataAcq"
        assert sent[6].startswith("TIME") and sent[7:] == ["StopDataAcq"]
    else:
        assert sent[4].startswith("TIME") and sent[5:] == ["StartDataAcq", "StopDataAcq"]
    trial_ts = int(sent[6 if continuous else 4][4:], 16)
    assert trial_ts == result.device_timestamp_ms

    assert result.label == "pinch index" and result.n_dropped == 0
    assert 450 < result.n_emg < 800 and result.n_imu > 40  # ~0.3 s, not the 0.2 s before it
    data = np.load(result.npz_path)
    assert data["emg_uv"].shape == (result.n_emg, 18)
    # In continuous mode the first packets may predate TIME taking effect (no echo to wait
    # for), but the clock was already synced at open, so it is within a few ms either way.
    assert abs(int(data["device_time_ms"][0]) - trial_ts) < 50
    assert np.all(np.diff(data["emg_host_time_ns"]) >= 0)
    log = [json.loads(line) for line in (tmp_path / "s1" / "trials.jsonl").read_text().splitlines()]
    assert log[0]["npz_path"].endswith("trial_001_pinch-index.npz")


def test_moving_the_session_takes_its_trials_and_later_ones_follow(tmp_path):
    from deftemg_acquisition.data.trials import load_trial

    sim, session, first = run_trial(tmp_path / "here", continuous=True)
    try:
        old = session.session_dir
        (tmp_path / "taken" / "s1").mkdir(parents=True)
        with pytest.raises(FileExistsError):  # a session of that name there already
            session.move_to(tmp_path / "taken")
        assert (old / "trials.jsonl").exists()

        new = session.move_to(tmp_path / "there")
        assert new == (tmp_path / "there" / "s1").resolve() == session.session_dir
        assert not old.exists() and (new / "session.json").exists()
        assert session.trials[0].npz_path == str(new / "trial_001_pinch-index.npz")
        records = [json.loads(line) for line in (new / "trials.jsonl").read_text().splitlines()]
        assert records[0]["npz_path"] == str(new / "trial_001_pinch-index.npz")
        assert records[0]["raw_path"] == str(new / "trial_001_pinch-index.bin")
        assert load_trial(new / "trial_001_pinch-index.npz").emg_uv.shape == (first.n_emg, 18)

        session.start_trial()
        with pytest.raises(DeviceError):  # not during a trial
            session.move_to(tmp_path / "elsewhere")
        time.sleep(0.1)
        second = session.end_trial()
        assert second.npz_path == str(new / "trial_002.npz")
        assert len((new / "trials.jsonl").read_text().splitlines()) == 2
    finally:
        session.close()


def test_live_stream_over_lsl(tmp_path):
    """The session streams its EMG and its trial markers over LSL. Its own streams, picked by
    their source_id (unique to this test): another acquisition running on the machine or the
    network (a recording, a simulated session) publishes streams of the same types and names.
    Waits for what it expects, up to a timeout, rather than for fixed times."""
    pylsl = pytest.importorskip("pylsl")
    sim = SimulatedArmband()
    port = f"test-{uuid.uuid4().hex[:8]}"  # the source_id is the device's: unique to this test
    config = SessionConfig(data_dir=tmp_path, session_name="s1", live_stream=True)
    with AcquisitionSession(config, device=Armband(port, ser=sim)) as session:
        source = session.live.source_id
        assert port in source

        def inlet(stype: str):
            found = pylsl.resolve_bypred(f"type='{stype}' and source_id='{source}'", 1, 5.0)
            assert found, f"no {stype} stream from {source}"
            stream = pylsl.StreamInlet(found[0])
            stream.open_stream(timeout=5)
            return stream

        emg, markers = inlet("EMG"), inlet("Markers")
        samples: list = []
        deadline = time.monotonic() + 5.0
        while len(samples) < 200 and time.monotonic() < deadline:  # the EMG is flowing
            samples += emg.pull_chunk(timeout=0.2, max_samples=100_000)[0]
        session.start_trial(label="grip")
        while len(samples) < 1000 and time.monotonic() < deadline + 5.0:
            samples += emg.pull_chunk(timeout=0.2, max_samples=100_000)[0]
        session.end_trial()
        got: list = []
        deadline = time.monotonic() + 5.0
        while len(got) < 2 and time.monotonic() < deadline:
            got += markers.pull_chunk(timeout=0.2)[0]
    assert len(samples) >= 1000 and len(samples[0]) == 18
    assert [m[0] for m in got] == ["trial_start|1|grip", "trial_end|1"]


def test_open_when_device_already_stopped(tmp_path):
    # Regression: the stopped device answers StopDataAcq slowly with "Unknown Command" and drops
    # commands sent before that reply, which left the power-line filter at its 50 Hz default.
    sim = SimulatedArmband(streaming=False)
    sim.filters = [1, 50, 60]
    config = SessionConfig(data_dir=tmp_path, session_name="s1", live_stream=False)
    with AcquisitionSession(config, device=Armband("sim", ser=sim)) as session:
        assert session.filter_status == P.FilterStatus(True, 60, 60)
    assert sim.dropped_commands == []


def test_session_with_device_filter_off(tmp_path):
    sim = SimulatedArmband()
    config = SessionConfig(
        data_dir=tmp_path, session_name="raw", filter_enabled=False, live_stream=False
    )
    with AcquisitionSession(config, device=Armband("sim", ser=sim)) as session:
        assert session.filter_status == P.FilterStatus(False, 60, 60)
        time.sleep(0.2)
        session.start_trial()
        time.sleep(0.3)
        result = session.end_trial()
    assert sim.commands[3:6] == ["GetFilterStatus", "SetFilterEN-0", "GetFilterStatus"]
    assert result.n_dropped == 0 and 450 < result.n_emg < 800 and result.n_imu > 40
    data = np.load(result.npz_path)
    assert abs(int(data["device_time_ms"][0]) - result.device_timestamp_ms) < 50
    # Raw 24-bit EMG at 1/60 uV per count, still carrying the hum the notch would remove.
    emg = data["emg_uv"]
    t = np.arange(len(emg)) / P.EMG_RATE_HZ
    basis = np.stack([np.sin(2 * np.pi * 60 * t), np.cos(2 * np.pi * 60 * t), t**0], axis=1)
    coef = np.linalg.lstsq(basis, emg, rcond=None)[0]
    assert np.median(np.hypot(coef[0], coef[1])) == pytest.approx(sim.HUM_UV, rel=0.2)
    info = json.loads((tmp_path / "raw" / "session.json").read_text())
    assert info["filter_status"]["enabled"] is False

    # The next session with default settings turns the filter back on.
    config = SessionConfig(data_dir=tmp_path, session_name="filtered", live_stream=False)
    with AcquisitionSession(config, device=Armband("sim", ser=sim)) as session:
        assert session.filter_status == P.FilterStatus(True, 60, 60)
    assert "SetFilterEN-1" in sim.commands


def test_donning_ids_follow_the_answers(tmp_path):
    from deftemg_acquisition.acquisition.subjects import ask_donning

    def session(name, wall, trials=1, simulated=False, **meta):
        (tmp_path / name).mkdir()
        info = {"opened_at": "2026-10-16T09:00:00", "clock_anchor": {"wall_ns": wall},
                "metadata": {**meta, **({"simulated": True} if simulated else {})}}  # fmt: skip
        (tmp_path / name / "session.json").write_text(json.dumps(info))
        (tmp_path / name / "trials.jsonl").write_text("{}\n" * trials)

    quiet = {"say": lambda _: None}
    answers = iter(["", "S01"])  # an empty ID is asked again
    first = ask_donning(tmp_path, ask=lambda _: next(answers), **quiet)
    assert (first.subject, first.donning, first.session_in_donning) == ("S01", 1, 1)
    session("a", 1, **first.metadata())
    same = ask_donning(tmp_path, "S01", ask=lambda _: "n", **quiet)
    assert (same.donning, same.session_in_donning, same.previous_session) == (1, 2, "a")
    assert same.donning_started == first.donning_started
    session("b", 2, **same.metadata())
    session("c", 3, trials=0, subject="S01", donning=9)  # opened and quit: ignored
    session("d", 4, simulated=True, subject="S01", donning=7)  # simulated: its own history
    answers = iter(["maybe", "y"])  # until a yes / no
    redon = ask_donning(tmp_path, "S01", ask=lambda _: next(answers), **quiet)
    assert (redon.donning, redon.session_in_donning, redon.previous_session) == (2, 1, "b")
    assert ask_donning(tmp_path, "S01", redonned=True, simulated=True, **quiet).donning == 8
    assert ask_donning(tmp_path, "S02", ask=lambda _: "y", **quiet).donning == 1  # per subject
    # Sessions from before donning ids: no question, a new donning.
    session("old", 5, subject="S03")
    assert ask_donning(tmp_path, "S03", ask=lambda _: 1 / 0, **quiet).donning == 1
    # Unreadable or odd session.json files are skipped.
    for name, text in (("x", "[1, 2]"), ("y", '{"metadata": null}'), ("z", "\xff")):
        (tmp_path / name).mkdir()
        (tmp_path / name / "session.json").write_text(text)
    assert ask_donning(tmp_path, "S01", redonned=False, **quiet).session_in_donning == 3
    said = []
    ask_donning(tmp_path, "s01", redonned=True, say=said.append)
    assert any("S01" in m for m in said)  # a near-duplicate ID is pointed out


def test_packet_cut_short_is_dropped_not_decoded_as_garbage():
    counts = list(range(-9, 9))
    a, b, c = emg_packet(1, counts), emg_packet(2, counts), emg_packet(3, counts)
    # 20 bytes lost mid-packet: a's head runs straight into b's header
    stream = a + b[:25] + c + emg_packet(4, counts)
    d = decode(stream)
    np.testing.assert_array_equal(d.emg_seq, [1, 3, 4])  # not a spliced "2"
    np.testing.assert_allclose(d.emg_uv, np.tile(np.array(counts) / 7.5, (3, 1)))
    assert d.n_dropped == 1


def test_timing_packet_between_data_is_framed_over_and_a_cut_one_is_dropped():
    counts = [5] * 18
    marker = P.SYNC + bytes([P.TYPE_MARK, 2]) + bytes(P.PACKET_LEN_FILTER_ON - P.HEADER_LEN)
    ok = emg_packet(1, counts) + marker + emg_packet(2, counts)
    assert list(decode(ok).emg_seq) == [1, 2]
    cut = emg_packet(1, counts)[:30] + marker + emg_packet(2, counts)
    assert list(decode(cut).emg_seq) == [2]


def test_packet_followed_by_lost_bytes_is_dropped():
    counts = list(range(-9, 9))
    # b's tail is lost and c's head with it: b's head is padded out with c's tail
    stream = emg_packet(1, counts) + emg_packet(2, counts)[:20] + emg_packet(3, counts)[30:]
    stream += emg_packet(4, counts) + emg_packet(5, counts)
    assert list(decode(stream).emg_seq) == [1, 4, 5]


def timing_packet(
    seq, *, length, version=3, no=7, bridge_us=1_000_000, count=500, dongle_us=2_000_000
):
    body = bytearray(length - P.HEADER_LEN)
    body[0:2] = P.MARKER_MAGIC
    body[2] = version
    body[3] = 2  # pair
    body[5:13] = bridge_us.to_bytes(8, "little", signed=True)
    body[13:17] = count.to_bytes(4, "little")
    body[17] = P.TYPE_EMG
    body[18:26] = dongle_us.to_bytes(8, "little", signed=True)
    body[26:30] = no.to_bytes(4, "little")
    if version >= 2 and length >= 41:
        body[30:32], body[32:34], body[34], body[35] = (
            (11).to_bytes(2, "little"), (10).to_bytes(2, "little"), 1, 2)  # fmt: skip
    if version >= 3 and length >= 59:
        body[36:38], body[38:40] = (5).to_bytes(2, "little"), (9).to_bytes(2, "little")
        body[40:44] = (123456).to_bytes(4, "little")
    return P.SYNC + bytes([P.TYPE_MARK, seq]) + bytes(body)


def raw_emg_packet(seq, value=0):
    body = b"".join(int(value).to_bytes(3, "big", signed=True) for _ in range(18))
    return P.SYNC + bytes([P.TYPE_EMG, seq & 0xFF]) + body + bytes(59 - 5 - 54)


def test_decode_markers_raw_and_filtered_streams():
    raw = (
        raw_emg_packet(1)
        + timing_packet(1, length=59, no=7, bridge_us=-5, count=500)
        + raw_emg_packet(2)
        + timing_packet(2, length=59, no=8, count=501)
    )
    d = decode(raw, filter_enabled=False)
    m = d.markers
    np.testing.assert_array_equal(m["offset"], [59, 177])
    np.testing.assert_array_equal(m["no"], [7, 8])
    np.testing.assert_array_equal(m["bridge_tsf_us"], [-5, 1_000_000])
    np.testing.assert_array_equal(m["dongle_tsf_us"], [2_000_000] * 2)
    np.testing.assert_array_equal(m["band_count"], [500, 501])
    np.testing.assert_array_equal(m["n_band_packets"], [1, 2])  # band packets before each
    np.testing.assert_array_equal(m["prev_seq"], [1, 2])
    assert (m["pair"] == 2).all() and (m["prev_type"] == P.TYPE_EMG).all()
    assert (m["bridge_cmd_rx"] == 11).all() and (m["bridge_cmd_drop"] == 2).all()
    assert (m["bridge_gaps"] == 5).all() and (m["bridge_dropped_bytes"] == 123456).all()
    assert list(d.emg_seq) == [1, 2] and d.n_dropped == 0  # markers don't touch the band's seq
    flat = d.as_dict()
    assert "marker_no" in flat and "markers" not in flat

    # filter on: 41-byte packets have no loss counters; a version 1 marker has no counters
    on = (
        emg_packet(1, [0] * 18)
        + timing_packet(1, length=41, version=2)
        + timing_packet(1, length=41, version=1)
        + emg_packet(2, [0] * 18)
    )
    m = decode(on, filter_enabled=True).markers
    np.testing.assert_array_equal(m["bridge_cmd_rx"], [11, 0])
    assert (m["bridge_gaps"] == 0).all() and len(m["offset"]) == 2


def test_markers_ignore_other_timing_packets_and_empty_streams():
    other = bytearray(timing_packet(1, length=41))
    other[5:7] = b"XX"  # not a marker we know: framed over, not decoded
    d = decode(emg_packet(1, [0] * 18) + bytes(other) + emg_packet(2, [0] * 18))
    assert len(d.markers["offset"]) == 0 and list(d.emg_seq) == [1, 2]
    empty = decode(b"").markers
    assert set(empty) == set(P.MARKER_FIELDS) and all(len(v) == 0 for v in empty.values())


def test_trial_recorder_saves_markers_with_host_time(tmp_path):
    from deftemg_acquisition.acquisition.armband.recorder import TrialRecorder

    rec = TrialRecorder()
    rec(100, raw_emg_packet(1) + timing_packet(1, length=59, no=3)[:30])
    rec(200, timing_packet(1, length=59, no=3)[30:] + raw_emg_packet(2))
    files = rec.save(tmp_path / "t", filter_enabled=False)
    z = np.load(files.npz)
    np.testing.assert_array_equal(z["marker_no"], [3])
    np.testing.assert_array_equal(z["marker_host_time_ns"], [200])  # complete in the second read
    assert z["marker_n_band_packets"].tolist() == [1]


class _FakePort:
    def __init__(self, device, vid=None, pid=None):
        self.device = device
        self.vid = vid
        self.pid = pid


ARMBAND_IDS = dict(vid=_ARMBAND_USB_VID, pid=_ARMBAND_USB_PID)


def test_find_port_picks_the_armband_by_its_usb_id():
    ports = [
        _FakePort("/dev/ttyACM0", vid=0x27C6, pid=0x5381),  # a fingerprint reader, also ttyACM
        _FakePort("/dev/ttyACM1", vid=_ARMBAND_USB_VID, pid=0x7523),  # same chip vendor
        _FakePort("/dev/ttyACM2", **ARMBAND_IDS),
        _FakePort("/dev/ttyS0"),
    ]
    assert _pick_port(ports) == "/dev/ttyACM2"


def test_find_port_opens_the_cu_device_on_macos():
    mac = [
        _FakePort("/dev/tty.usbmodem1101", **ARMBAND_IDS),
        _FakePort("/dev/cu.usbmodem1101", **ARMBAND_IDS),
    ]
    assert _pick_port(mac) == "/dev/cu.usbmodem1101"


def test_find_port_without_the_armband_says_so():
    others = [_FakePort("/dev/ttyACM0", vid=0x27C6, pid=0x5381), _FakePort("/dev/ttyACM1")]
    with pytest.raises(DeviceError, match="armband not found"):
        _pick_port(others)
    with pytest.raises(DeviceError, match="armband not found"):  # not the lone other device
        _pick_port(others[:1])


def test_find_port_with_two_armbands_asks_for_one():
    two = [_FakePort("/dev/ttyACM0", **ARMBAND_IDS), _FakePort("/dev/ttyACM1", **ARMBAND_IDS)]
    with pytest.raises(DeviceError, match="--port"):
        _pick_port(two)
