"""Trial commands from the terminal's keys and from the viewer's buttons, read together."""

import os

from deftemg_acquisition.cli.keyboard import read_inputs


def _pipe(text: bytes) -> int:
    r, w = os.pipe()
    os.write(w, text)
    os.close(w)
    return r


def test_keys_one_at_a_time_and_commands_one_per_line():
    keys = _pipe(b"se")
    commands = _pipe(b"start\nen")  # a line in two writes is one command
    got = []
    for item in read_inputs(keys, commands, poll_s=0.01):
        if item is None:
            if len(got) >= 2 and "start" in got:
                break
            continue
        got.append(item)
    assert sorted(got) == ["e", "s", "start"]  # "en" without its newline is not yet a command


def test_a_closed_command_pipe_leaves_the_keys_working():
    keys_r, keys_w = os.pipe()
    commands = _pipe(b"end\n")
    stream = read_inputs(keys_r, commands, poll_s=0.01)
    got = [x for x in (next(stream) for _ in range(5)) if x is not None]
    assert got == ["end"]
    os.write(keys_w, b"q")
    got = [x for x in (next(stream) for _ in range(5)) if x is not None]
    assert got == ["q"]
    os.close(keys_w)


def test_without_a_command_pipe_only_keys():
    stream = read_inputs(_pipe(b"q"), None, poll_s=0.01)
    assert next(x for x in stream if x is not None) == "q"


def test_closed_inputs_still_yield_none_instead_of_spinning():
    stream = read_inputs(_pipe(b""), _pipe(b""), poll_s=0.01)
    assert [next(stream) for _ in range(3)] == [None, None, None]


def test_acquire_acts_on_keys_and_viewer_commands(tmp_path, caplog):
    from pathlib import Path

    from deftemg_acquisition.cli.acquire import handle_input

    class Session:
        in_trial = False
        session_dir = Path("/data/raw/s1")

        def __init__(self):
            self.calls = []

        def start_trial(self, label=None):
            self.calls.append(("start", label))
            self.in_trial = True

        def end_trial(self):
            self.calls.append(("end",))
            self.in_trial = False

        def move_to(self, data_dir):
            if data_dir.name == "readonly":
                raise PermissionError(13, "Permission denied")
            self.calls.append(("move", data_dir))
            self.session_dir = data_dir / "s1"
            return self.session_dir

        def push_marker(self, marker):
            self.calls.append(("marker", marker))

    s = Session()
    assert handle_input(s, "start", "grip") is False
    assert handle_input(s, "saveto /elsewhere", None) is False  # not during a trial
    assert handle_input(s, "e", None) is False
    assert s.calls == [("start", "grip"), ("end",)]

    assert handle_input(s, f"saveto {tmp_path}/my data", None) is False  # spaces kept
    assert s.calls[-2:] == [("move", tmp_path / "my data"),
                            ("marker", f"save_dir|{tmp_path / 'my data' / 's1'}")]  # fmt: skip
    n = len(s.calls)
    assert handle_input(s, "saveto /readonly", None) is False  # refused: logged, no marker
    assert len(s.calls) == n and "Permission denied" in caplog.text
    assert handle_input(s, "quit", None) is True
    assert handle_input(s, "q", None) is True


def test_commands_sent_before_the_loop_starts_are_discarded():
    from deftemg_acquisition.cli.keyboard import discard_pending

    r, w = os.pipe()
    os.write(w, b"start\nend\nquit\n")  # pressed while the session was still starting
    discard_pending(r)
    os.write(w, b"start\n")
    stream = read_inputs(None, r, poll_s=0.01)
    assert next(x for x in stream if x is not None) == "start"
    os.close(w)
