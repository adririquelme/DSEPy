# -*- coding: utf-8 -*-
"""Read and write point clouds and facets for the standalone program.

Supported formats: PLY (ASCII and binary) and text files with columns.
"""

import os
import re

import numpy as np

import standalone_cloud

DS_FIELD = "Discontinuity Set (DS)"
CL_FIELD = "Cluster id (cl)"
PLANE_FIELDS = ("A", "B", "C", "D", "sigma")

# CloudCompare also applies a shift when a coordinate is larger than this.
MAX_COORDINATE = 1.0e4

ROLES = ("x", "y", "z", "nx", "ny", "nz", "red", "green", "blue")

_PLY_TYPES = {
    "char": "i1", "int8": "i1", "uchar": "u1", "uint8": "u1",
    "short": "i2", "int16": "i2", "ushort": "u2", "uint16": "u2",
    "int": "i4", "int32": "i4", "uint": "u4", "uint32": "u4",
    "float": "f4", "float32": "f4", "double": "f8", "float64": "f8",
}

_ALIASES = {
    "x": "x", "y": "y", "z": "z", "//x": "x", "#x": "x",
    "nx": "nx", "ny": "ny", "nz": "nz",
    "normal_x": "nx", "normal_y": "ny", "normal_z": "nz",
    "normalx": "nx", "normaly": "ny", "normalz": "nz",
    "red": "red", "green": "green", "blue": "blue",
    "r": "red", "g": "green", "b": "blue",
    "diffuse_red": "red", "diffuse_green": "green", "diffuse_blue": "blue",
}


class CloudFormatError(ValueError):
    """The file cannot be read as a point cloud.

    ``key`` identifies the message that the interface must show.
    """

    def __init__(self, key, **values):
        super().__init__(key)
        self.key = key
        self.values = values


def role_of(name):
    """Return the meaning of a column or property, or None for a scalar."""
    text = name.strip().strip('"').lower()
    if text.startswith("scalar_"):
        # CloudCompare can export the normals as scalar fields.
        text = text[7:]
        return _ALIASES.get(text) if text in ("nx", "ny", "nz") else None
    return _ALIASES.get(text)


def scalar_name(name):
    """Return the name of a scalar field without the PLY prefix."""
    text = name.strip().strip('"')
    if text.lower().startswith("scalar_"):
        text = text[7:]
    simple = re.sub(r"[\s_]+", " ", text).strip().lower()
    if simple in ("ds", DS_FIELD.lower()):
        return DS_FIELD
    if simple in ("cl", CL_FIELD.lower()):
        return CL_FIELD
    return text


def suggested_shift(points):
    """Return the shift that keeps the coordinates small, as (x, y, z)."""
    shift = []
    for column in np.asarray(points, dtype=np.float64).T:
        centre = 0.5 * (float(column.min()) + float(column.max()))
        largest = max(abs(float(column.min())), abs(float(column.max())))
        shift.append(-round(centre / 100.0) * 100.0
                     if largest >= MAX_COORDINATE else 0.0)
    return tuple(value + 0.0 for value in shift)


def build_cloud(columns, name, path=None):
    """Create a cloud from a list of (role or None, scalar name, values)."""
    data, scalars = {}, []
    for role, label, values in columns:
        if role is None or role in data:
            scalars.append((label, values))
        else:
            data[role] = values
    if not all(axis in data for axis in "xyz"):
        raise CloudFormatError("io.error.no_xyz")
    points = np.column_stack([
        np.asarray(data[axis], dtype=np.float64) for axis in "xyz"])
    if not len(points):
        raise CloudFormatError("io.error.empty")
    if not np.isfinite(points).all():
        raise CloudFormatError("io.error.not_finite")

    shift = suggested_shift(points)
    points = points + np.asarray(shift)
    cloud = standalone_cloud.ccPointCloud(*points.T)
    cloud.setGlobalShift(*shift)
    cloud.setName(name)
    cloud.path = path
    if all(axis in data for axis in ("nx", "ny", "nz")):
        cloud.setNormals(np.column_stack([
            data["nx"], data["ny"], data["nz"]]))
    if all(channel in data for channel in ("red", "green", "blue")):
        rgb = np.column_stack([
            np.asarray(data[c], dtype=np.float64)
            for c in ("red", "green", "blue")])
        largest = np.nanmax(rgb)
        if largest <= 1.0 and np.asarray(data["red"]).dtype.kind == "f":
            rgb = rgb * 255.0
        elif largest > 255.0:
            rgb = rgb / 257.0
        cloud.setColors(np.clip(np.nan_to_num(rgb), 0, 255).round())
    for label, values in scalars:
        unique, number = label, 2
        while cloud.getScalarFieldIndexByName(unique) >= 0:
            unique, number = "{} ({})".format(label, number), number + 1
        field = cloud.getScalarField(cloud.addScalarField(unique))
        field.setValues(np.asarray(values, dtype=np.float32))
    return cloud


# --------------------------------------------------------------------- PLY

def _read_ply_header(stream):
    if stream.readline().strip() != b"ply":
        raise CloudFormatError("io.error.not_ply")
    encoding, elements = None, []
    while True:
        line = stream.readline()
        if not line:
            raise CloudFormatError("io.error.not_ply")
        words = line.decode("latin-1").split()
        if not words:
            continue
        if words[0] == "end_header":
            return encoding, elements
        if words[0] == "format":
            encoding = words[1]
        elif words[0] == "element":
            elements.append({"name": words[1], "count": int(words[2]),
                             "properties": [], "lists": False})
        elif words[0] == "property":
            if words[1] == "list":
                elements[-1]["lists"] = True
            else:
                elements[-1]["properties"].append(
                    (" ".join(words[2:]), _PLY_TYPES[words[1]]))


def read_ply(path):
    with open(path, "rb") as stream:
        encoding, elements = _read_ply_header(stream)
        order = {"binary_little_endian": "<", "binary_big_endian": ">",
                 "ascii": "="}.get(encoding)
        if order is None:
            raise CloudFormatError("io.error.not_ply")
        for element in elements:
            is_vertex = element["name"] == "vertex"
            if element["lists"]:
                # Lists have a variable size: their data cannot be skipped.
                raise CloudFormatError("io.error.ply_order")
            names = [name for name, _ in element["properties"]]
            types = np.dtype([
                ("f{}".format(i), order + kind)
                for i, (_, kind) in enumerate(element["properties"])])
            if encoding == "ascii":
                rows = np.loadtxt(
                    stream, dtype=np.float64, max_rows=element["count"], ndmin=2
                ) if element["count"] else np.empty((0, len(names)))
                values = [
                    rows[:, i].astype(kind)
                    for i, (_, kind) in enumerate(element["properties"])]
            else:
                rows = np.fromfile(stream, dtype=types, count=element["count"])
                values = [rows[field] for field in types.names or ()]
            if is_vertex:
                if len(rows) != element["count"]:
                    raise CloudFormatError("io.error.truncated")
                break
        else:
            raise CloudFormatError("io.error.no_xyz")
    name = os.path.splitext(os.path.basename(path))[0]
    return build_cloud(
        [(role_of(n), scalar_name(n), v) for n, v in zip(names, values)],
        name, path)


def write_ply(path, columns, comments=()):
    """Write a binary PLY from a list of (property name, values)."""
    kinds = {"f4": "float", "f8": "double", "u1": "uchar", "i4": "int"}
    header = ["ply", "format binary_little_endian 1.0"]
    header += ["comment " + text for text in comments]
    header.append("element vertex {}".format(len(columns[0][1])))
    types = []
    for name, values in columns:
        kind = np.asarray(values).dtype.str[1:]
        header.append("property {} {}".format(kinds[kind], name))
        types.append((name, "<" + kind))
    header.append("end_header")
    rows = np.empty(len(columns[0][1]), dtype=types)
    for name, values in columns:
        rows[name] = values
    with open(path, "wb") as stream:
        stream.write(("\n".join(header) + "\n").encode("ascii", "replace"))
        rows.tofile(stream)


def write_ply_mesh(path, vertices, triangles, rgb, scalars, comments=()):
    """Write the facets as a binary PLY mesh."""
    names = [("x", "<f8"), ("y", "<f8"), ("z", "<f8"),
             ("red", "u1"), ("green", "u1"), ("blue", "u1")]
    names += [("scalar_" + name, "<f4") for name, _ in scalars]
    rows = np.empty(len(vertices), dtype=names)
    for index, axis in enumerate("xyz"):
        rows[axis] = vertices[:, index]
    for index, channel in enumerate(("red", "green", "blue")):
        rows[channel] = rgb[:, index]
    for name, values in scalars:
        rows["scalar_" + name] = values
    faces = np.empty(len(triangles), dtype=[("n", "u1"), ("v", "<i4", (3,))])
    faces["n"] = 3
    faces["v"] = triangles
    header = ["ply", "format binary_little_endian 1.0"]
    header += ["comment " + text for text in comments]
    header.append("element vertex {}".format(len(rows)))
    kinds = {"<f8": "double", "<f4": "float", "u1": "uchar"}
    header += ["property {} {}".format(kinds[kind], name) for name, kind in names]
    header += ["element face {}".format(len(faces)),
               "property list uchar int vertex_indices", "end_header"]
    with open(path, "wb") as stream:
        stream.write(("\n".join(header) + "\n").encode("ascii", "replace"))
        rows.tofile(stream)
        faces.tofile(stream)


# -------------------------------------------------------------------- Text

def _split(line, delimiter):
    return [part.strip() for part in line.split(delimiter)] if delimiter \
        else line.split()


def _is_number(text):
    try:
        float(text)
        return True
    except ValueError:
        return False


def inspect_text(path, preview=5):
    """Guess the structure of a text file.

    Returns a dictionary with the delimiter, the lines to skip, the name of
    each column, its suggested role ("" for a scalar) and some rows.
    """
    with open(path, encoding="utf-8-sig", errors="replace") as stream:
        lines = [line.rstrip("\r\n") for _, line in zip(range(50), stream)]
    delimiter, first, header = None, None, None
    for number, line in enumerate(lines):
        if not line.strip():
            continue
        for candidate in (",", ";", "\t", None):
            parts = _split(line, candidate)
            while parts and parts[-1] == "":
                parts.pop()
            if len(parts) >= 3 and all(_is_number(part) for part in parts):
                delimiter, first = candidate, number
                break
        if first is not None:
            break
        if any(not _is_number(part) for part in line.replace(",", " ").split()):
            header = line
    if first is None:
        raise CloudFormatError("io.error.no_columns")
    rows = [_split(line, delimiter) for line in lines[first:first + preview]
            if line.strip()]
    count = len(parts)
    names = []
    if header:
        text = header.strip().lstrip("/#").strip()
        for candidate in dict.fromkeys((delimiter, ",", ";", "\t", None)):
            names = [name for name in _split(text, candidate) if name]
            if len(names) == count:
                break
    if len(names) == count:
        roles = [role_of(name) or "" for name in names]
    else:
        names = ["column {}".format(i + 1) for i in range(count)]
        roles = ["x", "y", "z"] + [""] * (count - 3)
        # Three consecutive columns that form unit vectors are the normals.
        try:
            values = np.array([row[:count] for row in rows], dtype=float)
            for start in range(3, count - 2):
                length = np.linalg.norm(values[:, start:start + 3], axis=1)
                if np.all(np.abs(length - 1.0) < 0.01):
                    roles[start:start + 3] = ["nx", "ny", "nz"]
                    break
        except ValueError:
            pass
    return {"delimiter": delimiter, "skip": first, "names": names,
            "roles": roles, "rows": rows}


def read_text(path, layout):
    """Read a text file with the layout of :func:`inspect_text`."""
    count = len(layout["names"])
    try:
        table = np.loadtxt(
            path, delimiter=layout["delimiter"], skiprows=layout["skip"],
            usecols=range(count), ndmin=2, encoding="utf-8-sig")
    except ValueError as exc:
        raise CloudFormatError("io.error.text", detail=str(exc)) from exc
    name = os.path.splitext(os.path.basename(path))[0]
    return build_cloud([
        (role or None, scalar_name(label), table[:, index])
        for index, (label, role) in enumerate(
            zip(layout["names"], layout["roles"])) if role != "ignore"],
        name, path)


def write_text(path, columns):
    """Write the columns separated by spaces, with their names first."""
    formats = {"f4": "%.7g", "f8": "%.12g", "u1": "%d", "i4": "%d"}
    chosen = ["%.4f" if name in ("X", "Y", "Z")
              else formats[np.asarray(values).dtype.str[1:]]
              for name, values in columns]
    rows = len(columns[0][1])
    with open(path, "w", encoding="utf-8", newline="\n") as stream:
        stream.write("//" + " ".join(name for name, _ in columns) + "\n")
        for start in range(0, rows, 200000):
            block = np.column_stack([
                np.asarray(values[start:start + 200000], dtype=np.float64)
                for _, values in columns])
            np.savetxt(stream, block, fmt=chosen)


# ------------------------------------------------------------------ Export

def export_columns(cloud, planes=None, by_family=True, with_planes=True):
    """Return the columns of the classified cloud as (kind, name, values).

    Coordinates are given in the reference system of the original file. ``planes``
    is the result of Step 3, ``{family: {cluster: plane}}``. The plane
    coefficients refer to the exported coordinates, so they are computed in
    double precision: D changes with the global shift.
    """
    points = cloud.global_points()
    columns = [("point", axis, points[:, i]) for i, axis in enumerate("xyz")]
    normals = cloud.normals()
    if normals is not None:
        columns += [("normal", name, normals[:, i])
                    for i, name in enumerate(("nx", "ny", "nz"))]
    if cloud.rgb is not None:
        columns += [("colour", name, cloud.rgb[:, i])
                    for i, name in enumerate(("red", "green", "blue"))]
    for name in cloud.scalar_names():
        # Fields calculated by DSEPy, here or before saving the opened file.
        if name not in (DS_FIELD, CL_FIELD) + PLANE_FIELDS and not re.fullmatch(
                r"cl_J\d+|[ABCD]_raw|Raw cluster id \(cl_raw\)", name):
            columns.append(("scalar", name, cloud.scalar(name)))

    ds = cloud.scalar(DS_FIELD)
    if ds is None:
        return columns
    columns.append(("scalar", "DS", ds))
    cl = cloud.scalar(CL_FIELD)
    if cl is None or planes is None:
        return columns
    columns.append(("scalar", "cl", cl))
    if by_family:
        for family in sorted(int(v) for v in np.unique(ds) if v > 0):
            columns.append((
                "scalar", "cl_J{}".format(family),
                np.where(ds == family, cl, 0).astype(np.float32)))
    if with_planes:
        shift = np.asarray(cloud.getGlobalShift())
        coefficients = np.zeros((cloud.size(), 4))
        largest = int(cl.max()) + 1
        code = ds.astype(np.int64) * largest + cl.astype(np.int64)
        code[(ds <= 0) | (cl <= 0)] = -1
        order = np.argsort(code, kind="stable")
        ordered = code[order]
        for family, clusters in planes.items():
            for cluster, plane in clusters.items():
                key = int(family) * largest + int(cluster)
                first, last = np.searchsorted(ordered, (key, key + 1))
                normal = np.asarray(plane["normal"], dtype=np.float64)
                coefficients[order[first:last], :3] = normal
                coefficients[order[first:last], 3] = plane["D"] + normal @ shift
        for index, name in enumerate("ABCD"):
            columns.append(("scalar", name, coefficients[:, index]))
        sigma = cloud.scalar("sigma")
        if sigma is not None:
            columns.append(("scalar", "sigma", sigma))
    return columns


def write_cloud(path, columns, comments=()):
    """Write the exported columns as PLY or text, according to the extension."""
    if os.path.splitext(path)[1].lower() == ".ply":
        write_ply(path, [
            ("scalar_" + re.sub(r"\s+", "_", name) if kind == "scalar" else name,
             values) for kind, name, values in columns], comments)
        return
    labels = {"x": "X", "y": "Y", "z": "Z", "nx": "Nx", "ny": "Ny", "nz": "Nz",
              "red": "R", "green": "G", "blue": "B"}
    write_text(path, [
        (labels[name] if kind != "scalar" else re.sub(r"\s+", "_", name), values)
        for kind, name, values in columns])
