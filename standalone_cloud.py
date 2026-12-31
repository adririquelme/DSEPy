# -*- coding: utf-8 -*-
"""In-memory replacement for the CloudCompare objects used by DSEPy.

Only the operations that DSEPy needs are included, with the names used by
``pycc``. Coordinates are stored in double precision after adding the global
shift (local = global + shift), as CloudCompare does.
"""

import itertools
import json
import os

import numpy as np

PointCoordinateType = np.float64
_ids = itertools.count(1)


class ccScalarField:
    def __init__(self, name, size):
        self.name = name
        self.values = np.zeros(size, dtype=np.float32)

    def getName(self):
        return self.name

    def setValue(self, index, value):
        self.values[index] = value

    def setValues(self, values):
        self.values[:] = values

    def asArray(self):
        return self.values

    def computeMinAndMax(self):
        pass

    def getColorScale(self):
        return None

    def setColorScale(self, _scale):
        pass


class ccHObject:
    def __init__(self, name=""):
        self._name = str(name)
        self._id = next(_ids)
        self._metadata = {}
        self.children = []

    def getName(self):
        return self._name

    def setName(self, name):
        self._name = str(name)

    def getUniqueID(self):
        return self._id

    def addChild(self, child):
        self.children.append(child)

    def setMetaData(self, key, value):
        self._metadata[key] = value

    def getMetaData(self, key):
        return self._metadata[key]

    def hasMetaData(self, key):
        return key in self._metadata

    def setEnabled(self, _enabled):
        pass

    def showColors(self, _show):
        pass

    def showNormals(self, _show):
        pass

    def notifyGeometryUpdate(self):
        pass


class ccPointCloud(ccHObject):
    def __init__(self, x, y, z):
        super().__init__("Cloud")
        self._points = np.column_stack((x, y, z)).astype(np.float64)
        self._normals = None
        self._fields = []
        self._shift = (0.0, 0.0, 0.0)
        self._scale = 1.0
        self.rgb = None
        self.path = None
        # Parameters of the Hough normals, when DSEPy calculated them.
        self.normals_method = None

    def size(self):
        return len(self._points)

    def points(self):
        return self._points

    def global_points(self):
        """Return the coordinates of the original file."""
        return self._points / self._scale - np.asarray(self._shift)

    def hasNormals(self):
        return self._normals is not None

    def normals(self):
        return self._normals

    def setNormals(self, normals):
        normals = np.asarray(normals, dtype=np.float32)
        if normals.shape != self._points.shape:
            raise ValueError("One normal per point is required.")
        self._normals = normals

    def setColors(self, rgb):
        self.rgb = np.array(rgb, dtype=np.uint8)

    def scalar_names(self):
        return [field.name for field in self._fields]

    def getScalarFieldIndexByName(self, name):
        for index, field in enumerate(self._fields):
            if field.name == name:
                return index
        return -1

    def addScalarField(self, name):
        self._fields.append(ccScalarField(name, self.size()))
        return len(self._fields) - 1

    def getScalarField(self, index):
        return self._fields[index]

    def scalar(self, name):
        """Return the values of a scalar field, or None."""
        index = self.getScalarFieldIndexByName(name)
        return None if index < 0 else self._fields[index].values

    def setCurrentScalarField(self, _index):
        pass

    def setCurrentDisplayedScalarField(self, _index):
        pass

    def showSF(self, _show):
        pass

    def showSFColorsScale(self, _show):
        pass

    def getGlobalShift(self):
        return self._shift

    def setGlobalShift(self, x, y, z):
        self._shift = (float(x), float(y), float(z))

    def getGlobalScale(self):
        return self._scale

    def setGlobalScale(self, scale):
        self._scale = float(scale)

    # The session (colour rotation and principal poles) is kept in a file next
    # to the cloud, because PLY and text files cannot store it.
    def session_path(self):
        return None if not self.path else self.path + ".dsepy.json"

    def setMetaData(self, key, value):
        super().setMetaData(key, value)
        path = self.session_path()
        if path:
            with open(path, "w", encoding="utf-8") as stream:
                json.dump(self._metadata, stream)

    def load_session(self):
        path = self.session_path()
        if path and os.path.isfile(path):
            with open(path, encoding="utf-8") as stream:
                self._metadata.update(json.load(stream))


class ccMesh(ccHObject):
    def __init__(self, vertices):
        super().__init__("Mesh")
        self.vertices = vertices
        self.triangles = []

    def size(self):
        return len(self.triangles)

    def addTriangle(self, first, second, third):
        self.triangles.append((first, second, third))


class ccPythonInstance:
    """Keep the open cloud and the objects created by DSEPy."""

    def __init__(self):
        self.cloud = None
        self.listeners = []

    def getSelectedEntities(self):
        return [] if self.cloud is None else [self.cloud]

    def addToDB(self, entity):
        for listener in self.listeners:
            listener(entity)

    def updateUI(self):
        pass

    def redrawAll(self):
        pass


_instance = ccPythonInstance()


def GetInstance():
    return _instance
