"""Single-keypress input from the terminal (no Enter needed), for the CLI trial runner, and
commands from the viewer's trial buttons (``viewer --controls``) read alongside."""

from __future__ import annotations

import os
import select
import sys
import termios
import time
import tty
from collections.abc import Iterator
from contextlib import contextmanager


def read_inputs(
    keys_fd: int | None, commands_fd: int | None, poll_s: float = 0.1
) -> Iterator[str | None]:
    """Keys from ``keys_fd`` one character at a time and commands from ``commands_fd`` one line
    at a time (without the newline), as they come; ``None`` every ``poll_s`` with neither.

    Either closing (the viewer closed, or the terminal) leaves the other working."""
    pending = b""
    while True:
        fds = [fd for fd in (keys_fd, commands_fd) if fd is not None]
        if fds:
            ready, _, _ = select.select(fds, [], [], poll_s)
        else:
            time.sleep(poll_s)
            ready = []
        if not ready:
            yield None
            continue
        if keys_fd is not None and keys_fd in ready:
            key = os.read(keys_fd, 1).decode(errors="replace")
            if key:
                yield key
            else:
                keys_fd = None
        if commands_fd is not None and commands_fd in ready:
            chunk = os.read(commands_fd, 4096)
            if not chunk:
                commands_fd = None
                continue
            *lines, pending = (pending + chunk).split(b"\n")
            for line in lines:
                if line.strip():
                    yield line.strip().decode(errors="replace")


def discard_pending(fd: int) -> None:
    """Throw away whatever is waiting to be read from ``fd`` now, without waiting for more."""
    while select.select([fd], [], [], 0)[0]:
        if not os.read(fd, 4096):
            return


@contextmanager
def cbreak_keys(
    poll_s: float = 0.1, commands_fd: int | None = None
) -> Iterator[Iterator[str | None]]:
    """Put the terminal in cbreak mode and yield an iterator of keypresses, and of the lines
    read from ``commands_fd`` (``read_inputs``). Commands sent before this (e.g. buttons pressed
    during start-up) are discarded, as cbreak mode discards keys typed before it.

    The iterator yields ``None`` every ``poll_s`` with no key, so callers can do other work
    (e.g. show trial duration) between keys. Terminal settings are restored on exit.
    """
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)
        if commands_fd is not None:
            discard_pending(commands_fd)
        yield read_inputs(fd, commands_fd, poll_s)
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)
