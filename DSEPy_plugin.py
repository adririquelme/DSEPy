import os
import runpy

import pycc

# main_gui.py is next to this file, wherever DSEPy has been installed. The
# default folder is only used if the Python runtime does not define __file__.
_THIS_FILE = globals().get("__file__")
_FOLDER = (os.path.dirname(os.path.abspath(_THIS_FILE)) if _THIS_FILE
           else r"C:\CCPlugins\DSEPy")
MAIN_SCRIPT = os.path.join(_FOLDER, "main_gui.py")


class DSEPy(pycc.PythonPluginInterface):
    def __init__(self):
        super().__init__()

    def getActions(self):
        return [pycc.Action("Abrir DSEPy", self.abrir)]

    def abrir(self):
        runpy.run_path(
            MAIN_SCRIPT,
            run_name="__main__",
        )