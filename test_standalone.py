"""Tests of the standalone program: files, global shift, normals and 3D view."""
import numpy as np
import pytest

import cloud_io
import hough_normals
import self_test
import standalone_cloud
import viewer3d
from cloud_io import CL_FIELD, DS_FIELD


@pytest.fixture(scope="module")
def data():
    points, normals, _ = self_test.synthetic_cloud()
    return points, normals.astype(np.float32)


@pytest.fixture(scope="module")
def classified(data):
    points, normals = data
    cloud = _cloud(points, normals)
    _, (_, planes, _) = self_test.classify(cloud)
    return cloud, planes


def _cloud(points, normals, intensity=None):
    columns = [(axis, axis, points[:, i]) for i, axis in enumerate("xyz")]
    columns += [(n, n, normals[:, i]) for i, n in enumerate(("nx", "ny", "nz"))]
    if intensity is not None:
        columns.append((None, "Intensity", intensity))
    return cloud_io.build_cloud(columns, "test")


def _write_ply_text(path, points, normals, encoding):
    names = ["x", "y", "z", "nx", "ny", "nz", "red", "green", "blue", "scalar_Intensity"]
    kinds = ["double"] * 3 + ["float"] * 3 + ["uchar"] * 3 + ["float"]
    header = "ply\nformat {} 1.0\ncomment test\nelement vertex {}\n".format(
        encoding, len(points))
    header += "".join("property {} {}\n".format(k, n) for k, n in zip(kinds, names))
    header += "element face 0\nproperty list uchar int vertex_indices\nend_header\n"
    count = len(points)
    values = np.column_stack((points, normals, np.full((count, 3), (10, 20, 30)),
                              np.arange(count)))
    with open(path, "wb") as stream:
        stream.write(header.encode())
        if encoding == "ascii":
            np.savetxt(stream, values, fmt="%.10g")
        else:
            order = "<" if "little" in encoding else ">"
            types = np.dtype([(n, order + cloud_io._PLY_TYPES[k])
                              for k, n in zip(kinds, names)])
            rows = np.empty(count, dtype=types)
            for i, name in enumerate(names):
                rows[name] = values[:, i]
            rows.tofile(stream)


@pytest.mark.parametrize(
    "encoding", ("ascii", "binary_little_endian", "binary_big_endian"))
def test_read_ply(tmp_path, data, encoding):
    points, normals = data
    path = tmp_path / "cloud.ply"
    _write_ply_text(path, points, normals, encoding)
    cloud = cloud_io.read_ply(str(path))
    assert np.allclose(cloud.global_points(), points, atol=2e-3)
    assert np.allclose(cloud.normals(), normals, atol=1e-6)
    assert cloud.rgb[0].tolist() == [10, 20, 30]
    assert cloud.scalar_names() == ["Intensity"]
    assert cloud.scalar("Intensity")[7] == 7


@pytest.mark.parametrize("content, key", (
    (b"nothing", "io.error.not_ply"),
    (b"ply\nformat ascii 1.0\nelement vertex 1\nproperty float a\nend_header\n1\n",
     "io.error.no_xyz"),
    (b"ply\nformat binary_little_endian 1.0\nelement vertex 9\nproperty float x\n"
     b"property float y\nproperty float z\nend_header\n1234", "io.error.truncated"),
))
def test_wrong_ply_is_explained(tmp_path, content, key):
    path = tmp_path / "wrong.ply"
    path.write_bytes(content)
    with pytest.raises(cloud_io.CloudFormatError) as error:
        cloud_io.read_ply(str(path))
    assert error.value.key == key


@pytest.mark.parametrize("header, delimiter", (
    ("//X Y Z R G B Nx Ny Nz Intensity\n{}\n", " "),
    ("x,y,z,r,g,b,nx,ny,nz,Intensity\n", ","),
    ("X;Y;Z;R;G;B;Nx;Ny;Nz;Intensity\n", ";"),
))
def test_read_text_with_header(tmp_path, data, header, delimiter):
    points, normals = data
    path = tmp_path / "cloud.txt"
    rows = np.column_stack((points, np.full((len(points), 3), 90), normals,
                            np.arange(len(points))))
    with open(path, "w") as stream:
        stream.write(header.format(len(points)))
        np.savetxt(stream, rows, fmt="%.8f", delimiter=delimiter)
    layout = cloud_io.inspect_text(str(path))
    assert layout["roles"] == [
        "x", "y", "z", "red", "green", "blue", "nx", "ny", "nz", ""]
    cloud = cloud_io.read_text(str(path), layout)
    assert cloud.size() == len(points)
    assert np.allclose(cloud.global_points(), points, atol=1e-6)
    assert cloud.scalar_names() == ["Intensity"]


def test_text_without_header_finds_the_normals(tmp_path, data):
    points, normals = data
    path = tmp_path / "cloud.xyz"
    np.savetxt(path, np.column_stack((points, np.arange(len(points)), normals))[:50])
    assert cloud_io.inspect_text(str(path))["roles"] == [
        "x", "y", "z", "", "nx", "ny", "nz"]


def test_global_shift_keeps_the_precision(data):
    points, normals = data
    cloud = _cloud(points, normals)
    assert cloud.getGlobalShift() == (-720000.0, -4250000.0, 0.0)
    assert np.abs(cloud.points()).max() < 1000
    assert np.abs(cloud.global_points() - points).max() < 1e-8


def test_same_result_as_the_plugin(data, classified):
    """CloudCompare stores the shifted coordinates in single precision."""
    points, normals = data
    cloud, planes = classified
    plugin = _cloud(points, normals)
    plugin._points = plugin._points.astype(np.float32)
    _, (_, other, _) = self_test.classify(plugin)
    assert np.array_equal(cloud.scalar(DS_FIELD), plugin.scalar(DS_FIELD))
    assert np.array_equal(cloud.scalar(CL_FIELD), plugin.scalar(CL_FIELD))
    for family in planes:
        for cluster, plane in planes[family].items():
            assert plane["D"] == pytest.approx(other[family][cluster]["D"], abs=1e-4)


@pytest.mark.parametrize("extension", ("ply", "txt"))
def test_saved_cloud(tmp_path, data, classified, extension):
    points, _ = data
    cloud, planes = classified
    path = str(tmp_path / ("result." + extension))
    cloud_io.write_cloud(path, cloud_io.export_columns(cloud, planes))
    if extension == "ply":
        saved = cloud_io.read_ply(path)
    else:
        saved = cloud_io.read_text(path, cloud_io.inspect_text(path))
    assert np.allclose(saved.global_points(), points, atol=6e-5)
    ds, cl = cloud.scalar(DS_FIELD), cloud.scalar(CL_FIELD)
    assert np.array_equal(saved.scalar(DS_FIELD), ds)
    assert np.array_equal(saved.scalar(CL_FIELD), cl)
    for family in planes:
        assert np.array_equal(
            saved.scalar("cl_J{}".format(family)), np.where(ds == family, cl, 0))


def test_saved_planes_match_the_saved_coordinates(classified):
    cloud, planes = classified
    columns = {name: values for _, name, values in
               cloud_io.export_columns(cloud, planes)}
    coordinates = np.column_stack([columns[axis] for axis in "xyz"])
    normal = np.column_stack([columns[name] for name in "ABC"])
    distance = np.einsum("ij,ij->i", coordinates, normal) + columns["D"]
    local = np.einsum("ij,ij->i", cloud.points(), normal)
    ds, cl = cloud.scalar(DS_FIELD), cloud.scalar(CL_FIELD)
    for family in planes:
        for cluster, plane in planes[family].items():
            mask = (ds == family) & (cl == cluster)
            assert mask.any()
            assert np.allclose(distance[mask], local[mask] + plane["D"], atol=1e-6)


def test_only_sets_are_saved_without_clusters(classified):
    cloud, _ = classified
    names = [name for _, name, _ in cloud_io.export_columns(cloud)]
    assert names == ["x", "y", "z", "nx", "ny", "nz", "DS"]


def test_session_is_stored_next_to_the_cloud(tmp_path, data):
    cloud = _cloud(*data)
    cloud.path = str(tmp_path / "cloud.ply")
    cloud.setMetaData("DSE_State", "{}")
    again = _cloud(*data)
    again.path = cloud.path
    again.load_session()
    assert again.getMetaData("DSE_State") == "{}"


def test_facets_file(tmp_path):
    path = tmp_path / "facets.ply"
    vertices = np.array([[720000.0, 0, 0], [720001.0, 0, 0], [720000.0, 1, 0]])
    cloud_io.write_ply_mesh(
        str(path), vertices, np.array([[0, 1, 2]]),
        np.full((3, 3), 9, dtype=np.uint8), (("DS", np.ones(3)), ("cl", np.full(3, 4))))
    cloud = cloud_io.read_ply(str(path))
    assert np.array_equal(cloud.global_points(), vertices)
    assert cloud.scalar(CL_FIELD).tolist() == [4, 4, 4]
    assert path.read_bytes().endswith(bytes([3]) + np.arange(3, dtype="<i4").tobytes())


def test_hough_normals_are_correct_and_reproducible(data):
    points, normals = data
    local = points - points.mean(axis=0)
    first = hough_normals.estimate_normals(local, planes=200, workers=1)
    second = hough_normals.estimate_normals(local, planes=200, workers=3)
    assert np.array_equal(first, second)
    angle = np.degrees(np.arccos(np.clip(np.abs((first * normals).sum(1)), 0, 1)))
    assert np.median(angle) < 3.0


def test_hough_can_be_cancelled(data):
    with pytest.raises(hough_normals.HoughCancelled):
        hough_normals.estimate_normals(data[0] - data[0].mean(axis=0), planes=64,
                                       progress=lambda _percent: False)


def test_colours_of_the_3d_view():
    base = np.full((5, 3), 77, dtype=np.uint8)
    ds = np.array([0, 1, 1, 2, 2], dtype=np.float32)
    cl = np.array([0, 1, 0, 1, 2], dtype=np.float32)
    colours, visible = viewer3d.point_colours("sets", base, ds, cl)
    assert visible.all()
    assert colours[0].tolist() == [77, 77, 77]
    assert colours[1].tolist() == colours[2].tolist() != colours[3].tolist()
    colours, visible = viewer3d.point_colours("clusters", base, ds, cl, 2, "cloud")
    assert colours[:3].tolist() == base[:3].tolist()
    assert colours[3].tolist() != colours[4].tolist()
    _, visible = viewer3d.point_colours("clusters", base, ds, cl, 2, "hidden")
    assert visible.tolist() == [False, False, False, True, True]


def test_intensity_is_used_when_there_is_no_rgb(data):
    cloud = _cloud(*data, intensity=np.arange(len(data[0]), dtype=np.float32))
    colours = viewer3d.base_colours(cloud)
    assert colours[0, 0] < colours[-1, 0]
    assert isinstance(cloud, standalone_cloud.ccPointCloud)
