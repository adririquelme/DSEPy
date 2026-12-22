import runpy
import pycc


class DSEPy(pycc.PythonPluginInterface):
    def __init__(self):
        super().__init__()

    def getActions(self):
        return [pycc.Action("Abrir DSEPy", self.abrir)]

    def abrir(self):
        runpy.run_path(
            r"C:\CCPlugins\DSEPy\main_gui.py",
            run_name="__main__",
        )