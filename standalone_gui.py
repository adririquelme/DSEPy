# -*- coding: utf-8 -*-
"""Interface that DSEPy adds when it runs without CloudCompare.

It replaces what CloudCompare provides to the plugin: opening clouds,
calculating normals, showing the results in 3D and saving them.
"""

import os
import sys
import tkinter as tk
import webbrowser
from tkinter import filedialog, messagebox, ttk

import numpy as np

import cloud_io
import dse_host
import hough_normals
import standalone_cloud
from gui_progress import DSEProgressDialog
from viewer3d import CloudViewer

HOUGH_REFERENCES = (
    ("Boulch, A., & Marlet, R. (2012). Fast and robust normal estimation for "
     "point clouds with sharp features. Computer Graphics Forum, 31(5), 1765-1774.",
     "https://doi.org/10.1111/j.1467-8659.2012.03181.x"),
    ("Boulch, A., & Marlet, R. (2016). Deep learning for robust normal estimation "
     "in unstructured point clouds. Computer Graphics Forum, 35(5), 281-290.",
     "https://doi.org/10.1111/cgf.12983"),
)


class _StandaloneMixin:
    def _setup_standalone(self):
        """Adapt the interface once it has been built."""
        self.viewer = CloudViewer(self)
        self._viewer_state = None
        self.facets_mesh = None
        dse_host.pycc.GetInstance().listeners.append(self._on_entity_created)

        self.file_menu = tk.Menu(self.menu_bar, tearoff=0)
        self._file_menu_keys = (
            ("io.menu.open", self.open_cloud_file),
            ("io.menu.normals", self.open_hough_dialog),
            None,
            ("io.menu.save_cloud", self.open_save_dialog),
            ("io.menu.save_facets", self.save_facets),
            None,
            ("io.menu.exit", self._on_close),
        )
        for entry in self._file_menu_keys:
            if entry is None:
                self.file_menu.add_separator()
            else:
                self.file_menu.add_command(label=self.tr(entry[0]), command=entry[1])
        self.menu_bar.insert_cascade(0, label=self.tr("io.menu.file"), menu=self.file_menu)
        self.menu_bar.insert_command(
            1, label=self.tr("view.title"), command=lambda: self.viewer.show())
        for name in ("tools_menu_index", "language_menu_index", "about_menu_index"):
            setattr(self, name, getattr(self, name) + 2)

        self.btn_refresh_cloud.configure(command=self.open_cloud_file)
        try:
            icon = self._load_resized_icon_v030(
                os.path.join(self._icons_directory_v030(), "open_cloud.png"),
                box_size=30, canvas_size=34)
            self.btn_refresh_cloud.configure(image=icon)
            self.btn_refresh_cloud._dse_icon_image = icon
        except Exception as exc:
            self.log(self.tr("log.icon_warning", name="open_cloud", exc=exc))

        # Copies of the cloud are not needed: the 3D view shows the same.
        for name in ("chk_export_family_clouds", "chk_create_cluster_clouds"):
            getattr(self, name).pack_forget()
        self.export_family_clouds_var.set(0)
        self.create_cluster_clouds_var.set(0)

        self.standalone_buttons = []
        for block, mode in ((self.v030_block2, "sets"), (self.v030_block3, "clusters")):
            row = tk.Frame(block.master)
            row.pack(fill=tk.X, padx=10, pady=(0, 8))
            view = ttk.Button(
                row, text=self.tr("view.title"),
                command=lambda chosen=mode: self.viewer.show(chosen))
            save = ttk.Button(
                row, text=self.tr("io.menu.save_cloud"), command=self.open_save_dialog)
            view.pack(side=tk.LEFT)
            save.pack(side=tk.LEFT, padx=(8, 0))
            self.standalone_buttons.append((view, save))
        self._update_standalone_state()
        self.root.after(200, self._fit_window)

        paths = [arg for arg in sys.argv[1:] if os.path.isfile(arg)]
        if paths:
            self.root.after(400, lambda: self.open_cloud_file(paths[0]))

    def _fit_window(self):
        """Enlarge the window, if the screen allows it, to show each step whole."""
        panel = self.workflow_notebook.master
        missing = panel.winfo_reqheight() - panel.master.winfo_height()
        if missing <= 0:
            return
        width = self.root.winfo_width()
        height = min(self.root.winfo_height() + missing + 4,
                     self.root.winfo_screenheight() - 110)
        x = max(0, min(self.root.winfo_x(), self.root.winfo_screenwidth() - width))
        self.root.geometry("{}x{}+{}+{}".format(
            width, height, x,
            max(0, min(self.root.winfo_y(),
                       self.root.winfo_screenheight() - height - 90))))

    def _centre_dialog(self, dialog):
        """Place a dialog over the main window."""
        dialog.withdraw()
        dialog.update_idletasks()
        root = self.root
        x = root.winfo_rootx() + (root.winfo_width() - dialog.winfo_reqwidth()) // 2
        y = root.winfo_rooty() + (root.winfo_height() - dialog.winfo_reqheight()) // 3
        dialog.geometry("+{}+{}".format(max(0, x), max(0, y)))
        dialog.deiconify()

    def _update_standalone_state(self):
        """Enable the actions that have data and update the 3D view."""
        if not hasattr(self, "standalone_buttons"):
            return
        cloud = self._active_cloud
        has_sets = bool(
            cloud is not None and self._js_is_current()
            and cloud.scalar(cloud_io.DS_FIELD) is not None)
        has_clusters = has_sets and bool(self.cluster_planes_results)

        def state(enabled):
            return tk.NORMAL if enabled else tk.DISABLED

        self.file_menu.entryconfig(1, state=state(cloud is not None))
        self.file_menu.entryconfig(3, state=state(
            cloud is not None and (has_sets or cloud.hasNormals())))
        self.file_menu.entryconfig(4, state=state(self.facets_mesh is not None))
        self.menu_bar.entryconfig(1, state=state(cloud is not None))
        for (view, save), enabled in zip(
                self.standalone_buttons, (has_sets, has_clusters)):
            view.configure(state=state(enabled))
            save.configure(state=state(enabled))

        if not has_clusters and self.facets_mesh is not None:
            self.facets_mesh = self.viewer.facets = None
            self.file_menu.entryconfig(4, state=tk.DISABLED)
        current = (id(cloud), self.js_revision, id(self.cluster_planes_results))
        if current != self._viewer_state:
            self._viewer_state = current
            if self.viewer.is_open():
                self.viewer.refresh()

    # ---------------------------------------------------------------- open
    def open_cloud_file(self, path=None):
        path = path or filedialog.askopenfilename(
            parent=self.root, title=self.tr("io.menu.open"),
            filetypes=[
                (self.tr("io.type.clouds"), "*.ply *.txt *.csv *.xyz *.asc *.pts"),
                ("PLY", "*.ply"),
                (self.tr("io.type.text"), "*.txt *.csv *.xyz *.asc *.pts"),
                (self.tr("io.type.all"), "*.*")])
        if not path:
            return
        try:
            if os.path.splitext(path)[1].lower() == ".ply":
                layout = None
            else:
                layout = self._ask_text_layout(path)
                if layout is None:
                    return
            self.log(self.tr("io.log.opening", path=path))
            self.root.configure(cursor="watch")
            self.root.update_idletasks()
            try:
                cloud = (cloud_io.read_ply(path) if layout is None
                         else cloud_io.read_text(path, layout))
            finally:
                self.root.configure(cursor="")
        except cloud_io.CloudFormatError as exc:
            self._show_io_error(self.tr(exc.key, **exc.values))
            return
        except (OSError, ValueError, MemoryError, KeyError) as exc:
            self._show_io_error(self.tr("io.error.open", exc=exc))
            return
        self._adopt_cloud(cloud)

    def _show_io_error(self, text):
        self.log(text)
        messagebox.showerror(self.tx("Error"), text, parent=self.root)

    def _adopt_cloud(self, cloud):
        try:
            cloud.load_session()
        except (OSError, ValueError) as exc:
            self.log(self.tr("log.state_read_failed", exc=exc))
        dse_host.pycc.GetInstance().cloud = cloud
        self._reset_analysis_for_cloud_change()
        self._active_cloud = cloud
        self.facets_mesh = None
        self.viewer.set_cloud(cloud)
        self.log(self.tr("io.log.opened", name=cloud.getName(), count=cloud.size()))
        if cloud.scalar_names():
            self.log(self.tr("io.log.scalars", names=", ".join(cloud.scalar_names())))
        shift = cloud.getGlobalShift()
        if any(shift):
            self.log(self.tr(
                "io.log.shift", shift="({:.2f}, {:.2f}, {:.2f})".format(*shift)))
        self.check_cloud_and_update_workflow()
        if not self._has_normals() and messagebox.askyesno(
                self.tr("hough.title"), self.tr("hough.ask"), parent=self.root):
            self.open_hough_dialog()

    def _has_normals(self):
        import stereonet
        return stereonet.cloud_has_normals(self._active_cloud)

    def _ask_text_layout(self, path):
        """Let the user confirm the meaning of each column of a text file."""
        layout = cloud_io.inspect_text(path)
        dialog = tk.Toplevel(self.root)
        dialog.title(self.tr("io.columns.title"))
        dialog.transient(self.root)
        dialog.grab_set()
        ttk.Label(dialog, text=self.tr("io.columns.help"), wraplength=640).pack(
            anchor=tk.W, padx=12, pady=(12, 6))
        canvas = tk.Canvas(dialog, height=40, highlightthickness=0)
        scroll = ttk.Scrollbar(dialog, orient=tk.HORIZONTAL, command=canvas.xview)
        table = ttk.Frame(canvas)
        canvas.create_window((0, 0), window=table, anchor=tk.NW)
        canvas.configure(xscrollcommand=scroll.set)
        canvas.pack(fill=tk.BOTH, expand=True, padx=12)
        scroll.pack(fill=tk.X, padx=12)

        names = {"x": "X", "y": "Y", "z": "Z", "nx": "Nx", "ny": "Ny", "nz": "Nz",
                 "red": "R", "green": "G", "blue": "B",
                 "": self.tr("io.columns.scalar"),
                 "ignore": self.tr("io.columns.ignore")}
        roles = list(names)
        combos = []
        for column, (name, role) in enumerate(zip(layout["names"], layout["roles"])):
            ttk.Label(table, text=name).grid(row=0, column=column, padx=4)
            combo = ttk.Combobox(
                table, values=list(names.values()), state="readonly", width=10)
            combo.current(roles.index(role))
            combo.grid(row=1, column=column, padx=4, pady=4)
            combos.append(combo)
            for line, row in enumerate(layout["rows"]):
                ttk.Label(table, text=row[column] if column < len(row) else "").grid(
                    row=line + 2, column=column, padx=4)
        table.update_idletasks()
        canvas.configure(
            scrollregion=canvas.bbox(tk.ALL), height=table.winfo_reqheight(),
            width=min(900, table.winfo_reqwidth()))
        accepted = []

        def accept():
            chosen = [roles[combo.current()] for combo in combos]
            used = [role for role in chosen if role not in ("", "ignore")]
            if len(set(used)) != len(used) or not {"x", "y", "z"} <= set(used):
                messagebox.showerror(
                    self.tx("Error"), self.tr("io.columns.invalid"), parent=dialog)
                return
            layout["roles"] = chosen
            accepted.append(True)
            dialog.destroy()

        buttons = ttk.Frame(dialog)
        buttons.pack(pady=12)
        ttk.Button(buttons, text=self.tr("io.button.open"), command=accept).pack(
            side=tk.LEFT, padx=6)
        ttk.Button(buttons, text=self.tr("report.cancel"), command=dialog.destroy).pack(
            side=tk.LEFT, padx=6)
        self._centre_dialog(dialog)
        self.root.wait_window(dialog)
        return layout if accepted else None

    # ------------------------------------------------------------- normals
    def open_hough_dialog(self):
        cloud = self._active_cloud
        if cloud is None:
            return
        dialog = tk.Toplevel(self.root)
        dialog.title(self.tr("hough.title"))
        self.root.after_idle(lambda: self._centre_dialog(dialog))
        dialog.transient(self.root)
        dialog.resizable(False, False)
        frame = ttk.Frame(dialog, padding=14)
        frame.pack()
        ttk.Label(frame, text=self.tr("hough.help"), wraplength=460).grid(
            row=0, column=0, columnspan=2, sticky=tk.W, pady=(0, 8))
        fields = (
            ("hough.neighbours", hough_normals.DEFAULT_K, int, 3, 100000),
            ("hough.planes", hough_normals.DEFAULT_T, int, 10, 1000000),
            ("hough.n_phi", hough_normals.DEFAULT_N_PHI, int, 5, 1000),
            ("hough.rotations", hough_normals.DEFAULT_N_ROT, int, 1, 1000),
            ("hough.tolerance", hough_normals.DEFAULT_TOLERANCE_DEG, float, 0, 90),
            ("hough.seed", 0, int, 0, 2**31 - 1),
        )
        entries = []
        for row, (key, default, _kind, _low, _high) in enumerate(fields, 1):
            ttk.Label(frame, text=self.tr(key)).grid(
                row=row, column=0, sticky=tk.W, pady=3)
            entry = ttk.Entry(frame, width=12)
            entry.insert(0, "{:g}".format(default))
            entry.grid(row=row, column=1, sticky=tk.E, pady=3)
            entries.append(entry)
        ttk.Label(frame, text=self.tr("hough.credit"), wraplength=460).grid(
            row=20, column=0, columnspan=2, sticky=tk.W, pady=(10, 2))
        for number, (text, url) in enumerate(HOUGH_REFERENCES):
            link = tk.Label(frame, text=text, fg="#0b57d0", cursor="hand2",
                            wraplength=460, justify=tk.LEFT)
            link.grid(row=21 + number, column=0, columnspan=2, sticky=tk.W, pady=2)
            link.bind("<Button-1>", lambda _event, target=url: webbrowser.open(target))

        def calculate():
            try:
                values = [kind(entry.get()) for entry, (_k, _d, kind, _l, _h)
                          in zip(entries, fields)]
                if not all(low <= value <= high for value, (_k, _d, _t, low, high)
                           in zip(values, fields)):
                    raise ValueError
            except ValueError:
                messagebox.showerror(
                    self.tx("Error"), self.tx("Enter valid numeric parameters."),
                    parent=dialog)
                return
            dialog.destroy()
            self._calculate_hough_normals(cloud, values)

        ttk.Button(frame, text=self.tx("Calculate"), command=calculate).grid(
            row=30, column=0, columnspan=2, pady=(12, 0))

    def _calculate_hough_normals(self, cloud, values):
        neighbours, planes, n_phi, rotations, tolerance, seed = values
        dialog = DSEProgressDialog(
            self.root, title=self.tr("hough.title"), translator=self.tr)
        dialog.lbl_title.config(text=self.tr("hough.title"))
        self.log(self.tr(
            "hough.log.start", k=neighbours, t=planes, phi=n_phi, rot=rotations,
            tol="{:g}".format(tolerance), seed=seed))
        try:
            normals = hough_normals.estimate_normals(
                cloud.points(), neighbours, planes, n_phi, rotations, tolerance,
                seed, progress=lambda percent: dialog.update_progress(
                    percent, self.tr("hough.progress", percent="{:.0f}".format(percent))))
        except hough_normals.HoughCancelled:
            self.log(self.tr("hough.log.cancelled"))
            return
        except (ValueError, MemoryError) as exc:
            self._show_io_error(str(exc))
            return
        finally:
            dialog.close()
        cloud.setNormals(normals)
        cloud.normals_method = {
            "neighbours": neighbours, "planes": planes, "n_phi": n_phi,
            "rotations": rotations, "tolerance": tolerance, "seed": seed}
        # The previous poles and sets were calculated with other normals.
        self._reset_analysis_for_cloud_change()
        self._state_cloud_id = cloud.getUniqueID()
        self._active_cloud = cloud
        self.log(self.tr("hough.log.done", count=cloud.size()))
        for text, url in HOUGH_REFERENCES:
            self.log("  {} {}".format(text, url))
        self.check_cloud_and_update_workflow()
        self.workflow_notebook.select(self.step1_tab)

    # ------------------------------------------------------------- results
    def _on_entity_created(self, entity):
        """Show in 3D what the plugin would add to CloudCompare."""
        cloud = self._active_cloud
        if isinstance(entity, standalone_cloud.ccPointCloud):
            if entity.rgb is not None and entity.size() == cloud.size():
                self.viewer.orientation = entity.rgb
                self.viewer.show("orientation")
            return
        vertices, triangles, colours, families, clusters = [], [], [], [], []
        start = 0
        for group in entity.children:
            for mesh in group.children:
                if not isinstance(mesh, standalone_cloud.ccMesh):
                    continue
                points = mesh.vertices.points()
                vertices.append(points)
                triangles.append(np.asarray(mesh.triangles, dtype=np.int64) + start)
                colours.append(mesh.vertices.rgb)
                families.append(np.full(len(points), int(mesh.getMetaData("DSE_Family"))))
                clusters.append(np.full(len(points), int(mesh.getMetaData("DSE_Cluster"))))
                start += len(points)
        if not vertices:
            return
        self.facets_mesh = self.viewer.facets = {
            "vertices": np.concatenate(vertices),
            "triangles": np.concatenate(triangles),
            "rgb": np.concatenate(colours),
            "family": np.concatenate(families),
            "cluster": np.concatenate(clusters)}
        self._update_standalone_state()
        self.viewer.show()

    def _file_comments(self):
        shift = self._active_cloud.getGlobalShift()
        return ("Created by DSEPy {}".format(self.DSE_VERSION),
                "Global shift used in the calculation: {} {} {}".format(*shift))

    def open_save_dialog(self):
        cloud = self._active_cloud
        if cloud is None:
            return
        clusters = self.cluster_planes_results if self._js_is_current() else None
        has_sets = self._js_is_current() and cloud.scalar(cloud_io.DS_FIELD) is not None
        dialog = tk.Toplevel(self.root)
        dialog.title(self.tr("io.menu.save_cloud"))
        dialog.transient(self.root)
        dialog.resizable(False, False)
        frame = ttk.Frame(dialog, padding=14)
        frame.pack()
        key = ("io.save.clusters" if clusters else
               "io.save.sets" if has_sets else "io.save.normals")
        ttk.Label(frame, text=self.tr(key), wraplength=430).pack(anchor=tk.W)
        by_family = tk.BooleanVar(dialog, True)
        with_planes = tk.BooleanVar(dialog, False)
        if clusters:
            ttk.Checkbutton(
                frame, text=self.tr("io.save.by_family"), variable=by_family
            ).pack(anchor=tk.W, pady=(10, 2))
            ttk.Checkbutton(
                frame, text=self.tr("io.save.planes"), variable=with_planes
            ).pack(anchor=tk.W, pady=2)

        def save():
            path = filedialog.asksaveasfilename(
                parent=dialog, defaultextension=".ply",
                filetypes=[("PLY", "*.ply"), (self.tr("io.type.text"), "*.txt")],
                initialdir=os.path.dirname(os.path.abspath(cloud.path)) if cloud.path else None,
                initialfile=cloud.getName() + "_DSE.ply")
            if not path:
                return
            if cloud.path and os.path.abspath(path) == os.path.abspath(cloud.path):
                messagebox.showerror(
                    self.tx("Error"), self.tr("io.save.same_file"), parent=dialog)
                return
            dialog.configure(cursor="watch")
            dialog.update_idletasks()
            try:
                columns = cloud_io.export_columns(
                    cloud, clusters, by_family.get(), with_planes.get())
                if not has_sets:
                    columns = [c for c in columns if c[1] != "DS"]
                cloud_io.write_cloud(path, columns, self._file_comments())
            except (OSError, MemoryError) as exc:
                dialog.configure(cursor="")
                messagebox.showerror(
                    self.tx("Error"), self.tr("io.error.save", exc=exc), parent=dialog)
                return
            dialog.destroy()
            self.log(self.tr("io.log.saved", path=path))
            self.log(self.tr("io.log.fields", names=", ".join(
                name for kind, name, _ in columns if kind == "scalar") or "-"))

        buttons = ttk.Frame(frame)
        buttons.pack(pady=(14, 0))
        ttk.Button(buttons, text=self.tr("io.button.save"), command=save).pack(
            side=tk.LEFT, padx=6)
        ttk.Button(buttons, text=self.tr("report.cancel"), command=dialog.destroy).pack(
            side=tk.LEFT, padx=6)
        self._centre_dialog(dialog)

    def save_facets(self):
        if self.facets_mesh is None:
            return
        cloud = self._active_cloud
        path = filedialog.asksaveasfilename(
            parent=self.root, defaultextension=".ply", filetypes=[("PLY", "*.ply")],
            initialdir=os.path.dirname(os.path.abspath(cloud.path)) if cloud.path else None,
            initialfile=cloud.getName() + "_facets.ply")
        if not path:
            return
        mesh = self.facets_mesh
        try:
            cloud_io.write_ply_mesh(
                path, mesh["vertices"] - np.asarray(cloud.getGlobalShift()),
                mesh["triangles"], mesh["rgb"],
                (("DS", mesh["family"]), ("cl", mesh["cluster"])),
                self._file_comments())
        except OSError as exc:
            self._show_io_error(self.tr("io.error.save", exc=exc))
            return
        self.log(self.tr("io.log.saved", path=path))
