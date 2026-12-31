# -*- coding: utf-8 -*-
"""Detect where DSEPy is running.

Inside CloudCompare, ``pycc`` is the module of its Python runtime. In any other
case ``pycc`` is replaced by :mod:`standalone_cloud`, which offers the same
operations in memory, so the rest of DSEPy does not need to know the difference.
"""

import os
import sys


def _load_host():
    frozen = bool(getattr(sys, "frozen", False))
    if not frozen and os.environ.get("DSEPY_STANDALONE") != "1":
        try:
            import pycc as module  # type: ignore
            # The pip version of pycc has no running CloudCompare behind it.
            if module.GetInstance() is not None:
                return module, False
        except (ImportError, AttributeError):
            pass
    import standalone_cloud
    return standalone_cloud, True


pycc, STANDALONE = _load_host()
FROZEN = bool(getattr(sys, "frozen", False))


def resource_folder():
    """Return the folder that contains the icons and the translations."""
    if FROZEN:
        return sys._MEIPASS  # type: ignore[attr-defined]
    return os.path.dirname(os.path.abspath(__file__))


def user_data_folder():
    """Return a writable folder for the log of the standalone program."""
    base = os.environ.get("LOCALAPPDATA") or os.path.join(
        os.path.expanduser("~"), ".local", "share")
    folder = os.path.join(base, "DSEPy")
    os.makedirs(folder, exist_ok=True)
    return folder
