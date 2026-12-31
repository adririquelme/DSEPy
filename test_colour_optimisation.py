import numpy as np
import pytest

import colour_optimisation as colour_opt
import stereonet

PROJECTIONS = ("Equal-angle", "Equal-area", "Equal-proportion")
COLOUR_SPACES = ("HSV", "CIELAB", "CIELCH", "CIELCHmod", "OKLCH", "HSLuv")
ROTATIONS = ([0.0, 0.0, 0.0], [30.0, 20.0, 10.0], [25.0, -15.0])


def _normals(count=500, seed=1):
    rng = np.random.default_rng(seed)
    normals = rng.normal(size=(count, 3))
    return normals / np.linalg.norm(normals, axis=1)[:, None]


def _step1_poles(normals, angles, projection):
    """Rotate and project the poles as Step 1 does in main_gui.py."""
    rotated = (colour_opt.rotation_matrix(angles) @ normals.T).T
    rotated[rotated[:, 2] < 0.0] *= -1.0
    dipdir, dip = stereonet.f_vnorm2clar_v02(rotated)
    return stereonet.f_clar2cart(dipdir, dip, projection=projection)


@pytest.mark.parametrize("projection", PROJECTIONS)
def test_pole_position_reads_the_plane_orientation(projection):
    # Plane 090/40: its pole plots on the 90=W side of the DSE stereonet.
    dipdir, dip = np.radians(90.0), np.radians(40.0)
    normal = [[np.sin(dipdir) * np.sin(dip), np.cos(dipdir) * np.sin(dip),
               np.cos(dip)]]
    x, y, _, _ = colour_opt.projected_poles_from_normals(
        normal, [0.0, 0.0, 0.0], projection=projection)
    assert x[0] < 0.0
    assert stereonet.f_cart2clar(x[0], y[0], projection) == pytest.approx(
        (90.0, 40.0))


@pytest.mark.parametrize("projection", PROJECTIONS)
@pytest.mark.parametrize("angles", ROTATIONS)
def test_pole_positions_match_step1(projection, angles):
    normals = _normals()
    x, y, _, valid = colour_opt.projected_poles_from_normals(
        normals, angles, projection=projection)
    expected_x, expected_y = _step1_poles(normals, angles, projection)
    assert valid.all()
    np.testing.assert_allclose(x, expected_x, atol=1e-9)
    np.testing.assert_allclose(y, expected_y, atol=1e-9)


@pytest.mark.parametrize("colour_space", COLOUR_SPACES)
def test_colours_match_step1(colour_space):
    normals = _normals()
    angles = [30.0, 20.0, 10.0]
    rgb, _ = colour_opt.colours_from_normals(
        normals, angles, colour_space=colour_space, lightness=80.0)
    x, y = _step1_poles(normals, angles, "Equal-angle")
    expected = colour_opt.colours_from_projected_poles(
        x, y, colour_space=colour_space, lightness=80.0)
    # One grey level of tolerance for floating-point rounding.
    assert np.abs(rgb.astype(int) - expected.astype(int)).max() <= 1
