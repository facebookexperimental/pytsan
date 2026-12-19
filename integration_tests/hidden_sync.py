"""Cross-thread ordering that PyTSAN cannot observe.

Cases use these pipes to force an interleaving without adding a
happens-before edge that would hide the behavior under test.
"""

import os


def make_signal() -> tuple[int, int]:
    return os.pipe()


def notify(signal: tuple[int, int]) -> None:
    os.write(signal[1], b"x")


def wait(signal: tuple[int, int]) -> None:
    os.read(signal[0], 1)
