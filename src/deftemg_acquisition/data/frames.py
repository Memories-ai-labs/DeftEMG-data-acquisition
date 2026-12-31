"""Device-timestamped streams of a trial (e.g. the glove's), each frame on the host clock.

A source that saves its frames' own timestamps stores, per stream, ``<prefix>_host_ns`` (arrival
on the host clock), ``<prefix>_dev_us`` (the device's timestamp), ``<prefix>_seq`` and its fields
as ``<prefix>_<field>``. :func:`frame_streams` finds every such stream in a trial's arrays and
fits its frame times with :func:`~deftemg_acquisition.analysis.timing.fit_frame_times`, so
arrival jitter and the device clock's drift are gone and the times share the EMG's clock.
Nothing is resampled; the recording is unchanged.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from deftemg_acquisition.analysis.timing import FrameClock, fit_frame_times

TIMING = ("host_ns", "dev_us", "seq")


@dataclass
class FrameStream:
    t_ns: np.ndarray  # (n,) int64, fitted frame times on the host clock
    host_ns: np.ndarray  # (n,) arrival times as recorded
    seq: np.ndarray | None  # (n,) the device's frame numbers, where saved
    clock: FrameClock
    data: dict[str, np.ndarray]  # field name -> (n, ...) values


def frame_streams(arrays: Mapping[str, np.ndarray]) -> dict[str, FrameStream]:
    """Every stream with both ``<prefix>_dev_us`` and ``<prefix>_host_ns``, keyed by prefix.

    Streams with fewer than two frames are left out. A field goes to the longest matching prefix,
    so ``x_tactile`` does not take ``x_tactile_residual``'s arrays.
    """
    prefixes = [
        k.removesuffix("_dev_us")
        for k in arrays
        if k.endswith("_dev_us") and k.removesuffix("_dev_us") + "_host_ns" in arrays
    ]
    by_length = sorted(prefixes, key=len, reverse=True)
    fields: dict[str, dict[str, np.ndarray]] = {p: {} for p in prefixes}
    for key, value in arrays.items():
        owner = next((p for p in by_length if key.startswith(p + "_")), None)
        name = key.removeprefix(f"{owner}_")
        if owner is not None and name not in TIMING:
            fields[owner][name] = value
    streams = {}
    for p in prefixes:
        host_ns = np.asarray(arrays[f"{p}_host_ns"], dtype=np.int64)
        if len(host_ns) < 2:
            continue
        t_ns, clock = fit_frame_times(host_ns, np.asarray(arrays[f"{p}_dev_us"]))
        seq = arrays.get(f"{p}_seq")
        streams[p] = FrameStream(t_ns, host_ns, seq, clock, fields[p])
    return streams
