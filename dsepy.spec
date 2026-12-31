# -*- mode: python ; coding: utf-8 -*-
# Build the standalone program:  pyinstaller --noconfirm dsepy.spec
import os

from PyInstaller.utils.hooks import collect_data_files

a = Analysis(
    ["dsepy.py"],
    pathex=[os.path.abspath(".")],
    datas=[("icons", "icons"), ("locales", "locales"), ("LICENSE", "."),
           ("CITATION.cff", ".")] + collect_data_files("colorcet"),
    hiddenimports=[
        "main_gui", "self_test", "PIL.ImageTk", "PIL._tkinter_finder",
        # Needed by PyVista, which imports them when they are used.
        "vtkmodules.all", "vtkmodules.util.numpy_support",
        "vtkmodules.numpy_interface.dataset_adapter",
        "vtkmodules.util.data_model", "vtkmodules.util.execution_model",
    ],
    # Without this, only the backends named in matplotlib.use() are included and
    # the plot windows do not open.
    hooksconfig={"matplotlib": {"backends": ["TkAgg", "Agg", "svg", "pdf", "ps"]}},
    excludes=["pycc", "PyQt5", "PyQt6", "PySide2", "PySide6", "IPython",
              "jupyter", "pytest", "trame", "imageio"],
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz, a.scripts, [],
    exclude_binaries=True,
    name="DSEPy",
    console=False,
    icon="icons/dsepy.ico" if os.path.isfile("icons/dsepy.ico") else None,
)
coll = COLLECT(exe, a.binaries, a.datas, name="DSEPy")
