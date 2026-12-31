# -*- coding: utf-8 -*-
"""Check of the complete calculation without interface.

``DSEPy.exe --self-test`` runs it, to verify that the executable contains all
the libraries. The result is also written to ``self_test.txt``.
"""

import os
import tempfile
import traceback

import numpy as np


def synthetic_cloud(shift=(720000.0, 4250000.0, 300.0), noise=0.005):
    """Two sets of parallel planes: three 1 m apart and two 1.5 m apart.

    Returns global points, unit normals and the plane number of each point.
    """
    rng = np.random.default_rng(1)
    points, normals, labels = [], [], []
    for dipdir, dip, offsets in ((120, 60, (0, 1, 2)), (30, 80, (0, 1.5))):
        a, b = np.radians((dipdir, dip))
        normal = np.array([np.sin(a) * np.sin(b), np.cos(a) * np.sin(b), np.cos(b)])
        strike = np.array([np.cos(a), -np.sin(a), 0.0])
        for offset in offsets:
            u, v = rng.uniform(0, 4, (2, 1500, 1))
            points.append(
                u * strike + v * np.cross(normal, strike) + offset * normal
                + rng.normal(0, noise, (1500, 3)))
            normals.append(normal + rng.normal(0, 0.02, (1500, 3)))
            labels.append(np.full(1500, len(labels) + 1))
    points = np.concatenate(points)
    normals = np.concatenate(normals)
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    return points + np.asarray(shift), normals, np.concatenate(labels)


def classify(cloud, dbscan=True):
    """Run Steps 1 to 3 and return the planes of the clusters."""
    import stereonet
    x, y = stereonet.project_poles(cloud)
    grid = stereonet.compute_density_grid(x, y, grid_res=256, mindensity=1e-3)
    poles = stereonet.find_principal_poles(
        *grid, projection="Equal-angle", min_angle_deg=30, max_poles=5)
    stats, message = stereonet.classify_point_cloud_js(cloud, poles, 30.0)
    if stats is None:
        raise RuntimeError(message)
    result = stereonet.run_dse_cluster_analysis(
        cloud, poles, k_neighbor=5, k_sigma=2.0, merge_k_sigmas=1.5,
        minimum_cluster_size=100,
        clustering_method="DBSCAN" if dbscan else "HDBSCAN")
    return poles, result


def _check_icons():
    """Images need a window: skip the check on computers without a screen."""
    import tkinter
    from PIL import Image, ImageTk
    import dse_host
    try:
        root = tkinter.Tk()
    except tkinter.TclError:
        return
    root.withdraw()
    with Image.open(os.path.join(dse_host.resource_folder(), "icons", "add.png")) as icon:
        ImageTk.PhotoImage(icon, master=root)
    root.destroy()


def _check_plots():
    """The stereonets need the Tk backend of matplotlib."""
    import tkinter
    import matplotlib.pyplot as plt
    try:
        tkinter.Tk().destroy()
    except tkinter.TclError:
        return
    plt.switch_backend("TkAgg")
    figure = plt.figure()
    figure.canvas.draw()
    figure.show()
    plt.close(figure)


def run():
    lines = []
    try:
        import matplotlib
        matplotlib.use("Agg")
        import cloud_io
        import hough_normals
        import report_generator  # noqa: F401
        import spectral_clustering
        import pyvista

        points, normals, _ = synthetic_cloud()
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "cloud.ply")
            cloud_io.write_ply(path, [
                (name, points[:, i]) for i, name in enumerate("xyz")] + [
                (name, normals[:, i].astype(np.float32))
                for i, name in enumerate(("nx", "ny", "nz"))])
            cloud = cloud_io.read_ply(path)
        for dbscan in (True, False):
            _, result = classify(cloud, dbscan)
            planes = result[1]
            counts = {family: len(items) for family, items in planes.items()}
            lines.append("{}: clusters per set {}".format(
                "DBSCAN" if dbscan else "HDBSCAN", counts))
            assert sorted(counts.values()) == [2, 3], counts
        estimated = hough_normals.estimate_normals(cloud.points(), planes=200)
        angle = np.degrees(np.arccos(np.clip(
            np.abs((estimated * normals).sum(axis=1)), 0, 1)))
        lines.append("Hough normals: median error {:.1f} deg".format(np.median(angle)))
        assert np.median(angle) < 5.0
        spectral_clustering.cluster_normals(normals, k=2, max_samples=300)
        pyvista.PolyData(cloud.points().astype(np.float32))
        _check_icons()
        _check_plots()
        lines.append("OK")
        code = 0
    except Exception:
        lines.append(traceback.format_exc())
        code = 1
    text = "\n".join(lines)
    with open("self_test.txt", "w", encoding="utf-8") as stream:
        stream.write(text + "\n")
    print(text)
    return code
