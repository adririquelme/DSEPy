# -*- coding: utf-8 -*-
"""3D view of the cloud, its sets and its clusters in the standalone program."""

import ctypes
import sys
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import matplotlib.pyplot as plt
import numpy as np

UNCLASSIFIED = (150, 150, 150)
# Clouds with more points are drawn with a random sample of this size.
MAX_DRAWN_POINTS = 6_000_000


def base_colours(cloud):
    """Return the colours of the file: RGB, intensity or a light grey."""
    if cloud.rgb is not None:
        return cloud.rgb
    for name in cloud.scalar_names():
        if "intensity" in name.lower() or name.lower() in ("i", "reflectance"):
            values = np.nan_to_num(np.asarray(cloud.scalar(name), dtype=np.float64))
            low, high = np.percentile(values, (2, 98))
            grey = 40.0 + 200.0 * np.clip(
                (values - low) / max(high - low, 1.0e-12), 0.0, 1.0)
            return np.repeat(grey.astype(np.uint8)[:, None], 3, axis=1)
    return np.full((cloud.size(), 3), 200, dtype=np.uint8)


def family_colour(family, count):
    """Return the colour of a set, as in the poles-by-family stereonet."""
    position = 0.0 if count <= 1 else (family - 1) / (count - 1)
    return tuple(int(round(255 * v)) for v in plt.get_cmap("jet")(position)[:3])


def cluster_palette(count):
    """Return distinct colours; consecutive clusters are clearly different."""
    golden = (np.arange(count) * 0.618033988749895) % 1.0
    shade = np.array([1.0, 0.75, 0.9])[np.arange(count) % 3]
    hue = plt.get_cmap("hsv")(golden)[:, :3]
    return (255 * hue * shade[:, None]).astype(np.uint8)


def point_colours(mode, base, ds=None, cl=None, family=0, rest="cloud",
                  orientation=None):
    """Return the colour of every point and which points are visible.

    Args:
        mode: "original", "orientation", "sets" or "clusters".
        base: Colours of the file.
        ds, cl: Set and cluster of each point.
        family: Selected set; 0 means all of them (only in "sets").
        rest: "cloud", "grey" or "hidden", for the points not highlighted.
        orientation: Colours by orientation, when available.
    """
    everything = np.ones(len(base), dtype=bool)
    if mode == "orientation" and orientation is not None:
        return orientation, everything
    if mode not in ("sets", "clusters") or ds is None:
        return base, everything
    if mode == "sets":
        highlighted = ds == family if family else ds > 0
        count = int(ds.max()) if len(ds) else 0
        table = np.array([UNCLASSIFIED] + [
            family_colour(i, count) for i in range(1, count + 1)], dtype=np.uint8)
        colours = table[np.maximum(ds.astype(np.int64), 0)]
    else:
        if cl is None:
            return base, everything
        highlighted = (ds == family) & (cl > 0)
        ids = np.where(highlighted, cl, 1).astype(np.int64) - 1
        colours = cluster_palette(int(ids.max()) + 1)[ids]
    others = base if rest == "cloud" else np.full_like(base, UNCLASSIFIED[0])
    result = np.where(highlighted[:, None], colours, others).astype(np.uint8)
    return result, highlighted if rest == "hidden" else everything


class CloudViewer:
    """A small control window and the interactive 3D window next to it."""

    MODES = ("original", "orientation", "sets", "clusters")
    RESTS = ("cloud", "grey", "hidden")

    def __init__(self, app):
        self.app = app
        self.tr = app.tr
        self.plotter = None
        self.window = None
        self.cloud = None
        self.orientation = None
        self.facets = None
        self._sample = None
        self._closed = True

    # ------------------------------------------------------------- content
    def set_cloud(self, cloud):
        self.cloud = cloud
        self.orientation = None
        self.facets = None
        self._sample = None
        if cloud.size() > MAX_DRAWN_POINTS:
            self._sample = np.sort(np.random.default_rng(0).choice(
                cloud.size(), MAX_DRAWN_POINTS, replace=False))
        if self.is_open():
            self.mode.set("original")
            self.refresh(reset_camera=True)

    def _families(self):
        ds = self.cloud.scalar("Discontinuity Set (DS)")
        return [] if ds is None else [int(v) for v in np.unique(ds) if v > 0]

    def available_modes(self):
        modes = ["original"]
        if self.orientation is not None:
            modes.append("orientation")
        if self._families():
            modes.append("sets")
            if self.app.cluster_planes_results:
                modes.append("clusters")
        return modes

    # ------------------------------------------------------------- windows
    def is_open(self):
        return self.window is not None and not self._closed

    def show(self, mode=None, family=None):
        """Open the view, or update it, in the requested mode."""
        if self.cloud is None:
            return
        first = not self.is_open()
        if first:
            try:
                import pyvista
            except Exception as exc:
                messagebox.showerror(
                    self.tr("view.title"),
                    self.tr("view.error.pyvista", exc=exc), parent=self.app.root)
                return
            self._build_controls()
            self.plotter = pyvista.Plotter(
                title="DSEPy - " + self.tr("view.title"), window_size=(1000, 750))
            self.plotter.set_background("white")
            self.plotter.add_axes()
            self._closed = False
        if mode in self.available_modes():
            self.mode.set(mode)
        if family is not None:
            self.family.set(str(family))
        self.refresh(reset_camera=first)
        if first:
            self.plotter.show(interactive_update=True, auto_close=False)
            # Leave the control window visible at the left of the 3D window.
            self.window.geometry("+20+60")
            self.window.update_idletasks()
            self.plotter.render_window.SetPosition(
                self.window.winfo_reqwidth() + 50, 60)
            self.plotter.iren.add_observer("ExitEvent", self._on_exit)
            self._tick()
        self.window.lift()
        self._raise_view()

    def _raise_view(self):
        """Bring the 3D window to the front (Windows)."""
        if sys.platform != "win32":
            return
        try:
            handle = self.plotter.render_window.GetGenericWindowId()
            handle = int(str(handle).split("_")[1], 16) if "_" in str(handle) else int(handle)
            ctypes.windll.user32.SetForegroundWindow(ctypes.c_void_p(handle))
        except Exception:
            pass

    def _build_controls(self):
        self.window = tk.Toplevel(self.app.root)
        self.window.title(self.tr("view.title"))
        self.window.resizable(False, False)
        self.window.protocol("WM_DELETE_WINDOW", self.close)
        frame = ttk.Frame(self.window, padding=12)
        frame.pack()
        self.mode = tk.StringVar(self.window, "original")
        self.mode_buttons = {}
        for row, mode in enumerate(self.MODES):
            button = ttk.Radiobutton(
                frame, text=self.tr("view.mode." + mode), value=mode,
                variable=self.mode, command=self.refresh)
            button.grid(row=row, column=0, columnspan=2, sticky=tk.W, pady=2)
            self.mode_buttons[mode] = button
        ttk.Label(frame, text=self.tr("view.set")).grid(
            row=4, column=0, sticky=tk.W, pady=(10, 2))
        self.family = tk.StringVar(self.window, "")
        self.family_combo = ttk.Combobox(
            frame, textvariable=self.family, state="readonly", width=18)
        self.family_combo.grid(row=4, column=1, sticky=tk.EW, pady=(10, 2))
        ttk.Label(frame, text=self.tr("view.rest")).grid(
            row=5, column=0, sticky=tk.W, pady=2)
        self.rest_combo = ttk.Combobox(
            frame, state="readonly", width=18,
            values=[self.tr("view.rest." + rest) for rest in self.RESTS])
        self.rest_combo.current(0)
        self.rest_combo.grid(row=5, column=1, sticky=tk.EW, pady=2)
        for combo in (self.family_combo, self.rest_combo):
            combo.bind("<<ComboboxSelected>>", lambda _event: self.refresh())
        ttk.Label(frame, text=self.tr("view.point_size")).grid(
            row=6, column=0, sticky=tk.W, pady=2)
        self.point_size = tk.IntVar(self.window, 3)
        ttk.Spinbox(
            frame, from_=1, to=10, width=6, textvariable=self.point_size,
            state="readonly", command=self.refresh
        ).grid(row=6, column=1, sticky=tk.W, pady=2)
        self.show_facets = tk.BooleanVar(self.window, True)
        self.facets_check = ttk.Checkbutton(
            frame, text=self.tr("view.facets"), variable=self.show_facets,
            command=self.refresh)
        self.facets_check.grid(row=7, column=0, columnspan=2, sticky=tk.W, pady=2)
        buttons = ttk.Frame(frame)
        buttons.grid(row=8, column=0, columnspan=2, sticky=tk.EW, pady=(10, 0))
        ttk.Button(buttons, text=self.tr("view.reset"),
                   command=self.reset_camera).pack(side=tk.LEFT)
        ttk.Button(buttons, text=self.tr("view.save_image"),
                   command=self.save_image).pack(side=tk.LEFT, padx=(8, 0))
        self.note = ttk.Label(frame, foreground="#555555", wraplength=300)
        self.note.grid(row=9, column=0, columnspan=2, sticky=tk.W, pady=(8, 0))

    def _on_exit(self, *_args):
        self._closed = True

    def _tick(self):
        """Attend the 3D window from the event loop of the interface."""
        if self.window is None:
            return
        if self._closed:
            self.close()
            return
        self.plotter.iren.process_events()
        self.window.after(15, self._tick)

    def close(self):
        self._closed = True
        plotter, self.plotter = self.plotter, None
        window, self.window = self.window, None
        if plotter is not None:
            try:
                plotter.close()
            except Exception:
                pass
        if window is not None:
            window.destroy()

    # ------------------------------------------------------------- drawing
    def _update_controls(self):
        modes = self.available_modes()
        for mode, button in self.mode_buttons.items():
            button.configure(state=tk.NORMAL if mode in modes else tk.DISABLED)
        if self.mode.get() not in modes:
            self.mode.set("original")
        mode = self.mode.get()
        everything = self.tr("view.all")
        families = [str(value) for value in self._families()]
        values = ([everything] if mode == "sets" else []) + families
        self.family_combo.configure(
            values=values, state="readonly" if mode in ("sets", "clusters")
            else "disabled")
        if self.family.get() not in values:
            self.family.set(values[0] if values else "")
        self.rest_combo.configure(
            state="readonly" if mode in ("sets", "clusters") else "disabled")
        self.facets_check.configure(
            state=tk.NORMAL if self.facets is not None else tk.DISABLED)
        self.note.configure(text="" if self._sample is None else self.tr(
            "view.sample", shown=len(self._sample), total=self.cloud.size()))

    def refresh(self, reset_camera=False):
        if self.plotter is None:
            return
        import pyvista
        self._update_controls()
        cloud = self.cloud
        text = self.family.get()
        colours, visible = point_colours(
            self.mode.get(), base_colours(cloud),
            cloud.scalar("Discontinuity Set (DS)"),
            cloud.scalar("Cluster id (cl)"),
            int(text) if text.isdigit() else 0,
            self.RESTS[max(0, self.rest_combo.current())], self.orientation)
        if self._sample is not None:
            chosen = self._sample[visible[self._sample]]
        else:
            chosen = np.flatnonzero(visible)
        self.plotter.remove_actor("cloud", render=False)
        if len(chosen):
            data = pyvista.PolyData(cloud.points()[chosen].astype(np.float32))
            data["colours"] = colours[chosen]
            self.plotter.add_points(
                data, scalars="colours", rgb=True, name="cloud", render=False,
                point_size=self.point_size.get(), reset_camera=reset_camera,
                render_points_as_spheres=False)
        self._draw_facets(pyvista)
        self._draw_legend()
        if reset_camera:
            self.plotter.view_isometric(render=False)
        self.plotter.render()

    def _draw_facets(self, pyvista):
        self.plotter.remove_actor("facets", render=False)
        if self.facets is None or not self.show_facets.get():
            return
        triangles = self.facets["triangles"]
        text = self.family.get()
        if self.mode.get() in ("sets", "clusters") and text.isdigit():
            triangles = triangles[
                self.facets["family"][triangles[:, 0]] == int(text)]
        if not len(triangles):
            return
        faces = np.column_stack((np.full(len(triangles), 3), triangles))
        mesh = pyvista.PolyData(
            self.facets["vertices"].astype(np.float32), faces.ravel())
        mesh["colours"] = self._facet_colours()
        self.plotter.add_mesh(
            mesh, scalars="colours", rgb=True, name="facets", render=False,
            opacity=0.75, reset_camera=False, lighting=False)

    def _facet_colours(self):
        """Colour the facets like the points of the selected mode."""
        mode = self.mode.get()
        if mode == "sets":
            families = self._families()
            table = {i: family_colour(i, max(families)) for i in families}
            return np.array(
                [table.get(i, UNCLASSIFIED) for i in self.facets["family"]], dtype=np.uint8)
        if mode == "clusters":
            ids = np.maximum(self.facets["cluster"], 1) - 1
            return cluster_palette(int(ids.max()) + 1)[ids]
        return self.facets["rgb"]

    def _draw_legend(self):
        self.plotter.remove_legend(render=False)
        if self.mode.get() != "sets":
            return
        families = self._families()
        text = self.family.get()
        shown = [int(text)] if text.isdigit() else families
        self.plotter.add_legend(
            [["J{}".format(i), family_colour(i, max(families))] for i in shown],
            bcolor="white", face="circle",
            size=(0.1, min(0.6, 0.05 * len(shown) + 0.02)))

    def reset_camera(self):
        if self.plotter is not None:
            self.plotter.view_isometric()

    def save_image(self):
        path = filedialog.asksaveasfilename(
            parent=self.window, defaultextension=".png",
            filetypes=[("PNG", "*.png")], initialfile="dsepy-3d.png")
        if path:
            self.plotter.screenshot(path)
            self.app.log(self.tr("io.log.saved", path=path))
