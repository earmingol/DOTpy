"""Internal warning/exception utilities."""

import inspect
from pathlib import Path

_PKG_DIR = Path(__file__).resolve().parent


def find_stack_level() -> int:
    """
    Find the ``stacklevel`` that attributes a warning to the first caller
    outside of dotpy, regardless of how many internal helpers it passed
    through.

    Usage
    -----
    ``warnings.warn(msg, UserWarning, stacklevel=find_stack_level())``
    """
    frame = inspect.currentframe()
    n = 0
    while frame is not None:
        frame = frame.f_back
        n += 1
        if frame is None or not _is_in_package(frame):
            break
    return n


def _is_in_package(frame) -> bool:
    try:
        return Path(frame.f_code.co_filename).resolve().is_relative_to(_PKG_DIR)
    except (OSError, ValueError):
        return False
