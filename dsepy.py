# -*- coding: utf-8 -*-
"""Start DSEPy without CloudCompare: ``python dsepy.py [cloud.ply]``."""

import multiprocessing
import os
import sys


def main():
    os.environ["DSEPY_STANDALONE"] = "1"
    if "--self-test" in sys.argv:
        import self_test
        return self_test.run()
    import main_gui  # noqa: F401  (opens the window and runs until it is closed)
    return 0


if __name__ == "__main__":
    multiprocessing.freeze_support()
    sys.exit(main())
