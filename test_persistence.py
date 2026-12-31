import numpy as np
import pytest

import stereonet

LENGTH_DIP = 4.0
LENGTH_STRIKE = 1.0


class ScalarField:
    def __init__(self, values):
        self._values = np.asarray(values, dtype=np.float32)

    def asArray(self):
        return self._values


class Cloud:
    def __init__(self, points, fields):
        self._points = np.asarray(points, dtype=np.float64)
        self._names = list(fields)
        self._fields = [ScalarField(values) for values in fields.values()]

    def points(self):
        return self._points

    def getScalarFieldIndexByName(self, name):
        return self._names.index(name) if name in self._names else -1

    def getScalarField(self, index):
        return self._fields[index]


def _rectangular_plane(dipdir, dip):
    """One plane of 4 (along dip) x 1 (along strike) with known orientation."""
    a, b = np.radians(dipdir), np.radians(dip)
    normal = np.array([np.sin(a) * np.sin(b), np.cos(a) * np.sin(b), np.cos(b)])
    dip_axis = np.array([np.sin(a) * np.cos(b), np.cos(a) * np.cos(b), -np.sin(b)])
    strike_axis = np.array([np.cos(a), -np.sin(a), 0.0])
    u, v = np.meshgrid(np.linspace(-0.5, 0.5, 21) * LENGTH_DIP,
                       np.linspace(-0.5, 0.5, 11) * LENGTH_STRIKE)
    points = u.reshape(-1, 1) * dip_axis + v.reshape(-1, 1) * strike_axis
    ones = np.ones(len(points))
    return Cloud(points, {
        "Discontinuity Set (DS)": ones, "Cluster id (cl)": ones,
        "A": ones * normal[0], "B": ones * normal[1], "C": ones * normal[2],
        "D": ones * 0.0,
    })


@pytest.mark.parametrize("dip", (1.0, 10.0, 20.0, 25.0, 27.0, 60.0, 90.0))
@pytest.mark.parametrize("dipdir", (0.0, 45.0, 90.0, 200.0))
def test_persistence_along_dip_and_strike(dipdir, dip):
    rows, _ = stereonet.analyze_persistence(_rectangular_plane(dipdir, dip))
    assert len(rows) == 1
    row = rows[0]
    assert row["p_dip"] == pytest.approx(LENGTH_DIP, abs=1e-3)
    assert row["p_strike"] == pytest.approx(LENGTH_STRIKE, abs=1e-3)
    assert row["p_max"] == pytest.approx(
        np.hypot(LENGTH_DIP, LENGTH_STRIKE), abs=1e-3)
    assert row["area"] == pytest.approx(LENGTH_DIP * LENGTH_STRIKE, abs=1e-3)


def test_horizontal_plane_has_finite_persistence():
    # Strike is undefined here; only the axis-independent values are checked.
    rows, _ = stereonet.analyze_persistence(_rectangular_plane(0.0, 0.0))
    assert np.isfinite([rows[0]["p_dip"], rows[0]["p_strike"]]).all()
    assert rows[0]["area"] == pytest.approx(LENGTH_DIP * LENGTH_STRIKE, abs=1e-3)
