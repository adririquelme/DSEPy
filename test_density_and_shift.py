import numpy as np
import pytest

import colour_optimisation as colour_opt
import stereonet
from gui_state import _StateMixin


class App(_StateMixin):
    """Step 1 state of the main window, without the graphical interface."""

    def __init__(self, normals, projection, space, angles):
        self.normals = normals
        self.selected_projection = projection
        self.cached_projection = projection
        self.cached_pole_space = space
        self.optimised_colour_rotation = colour_opt.rotation_matrix(angles)
        self.report_records = {}
        self.cached_density_grids = {
            "original": self._grid(np.eye(3)),
            "rotated": self._grid(self.optimised_colour_rotation)}
        self.cached_X, self.cached_Y, self.cached_Z = self.cached_density_grids[space]

    def _canonical_projection(self):
        return self.selected_projection

    def _rotated_projected_poles(self, _cloud, projection):
        return self._project(self.optimised_colour_rotation, projection)

    def _project(self, rotation, projection):
        dipdir, dip = stereonet.f_vnorm2clar_v02((rotation @ self.normals.T).T)
        return stereonet.f_clar2cart(dipdir, dip, projection=projection)

    def _grid(self, rotation):
        return stereonet.compute_density_grid(
            *self._project(rotation, self.cached_projection), grid_res=64)


def _app(space="original"):
    normal = np.array([0.6, 0.3, 0.74])
    noise = np.random.default_rng(1).normal(0, 0.04, (4000, 3))
    normals = normal + noise
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    return App(normals, "Equal-angle", space, [40.0, 30.0, 10.0])


def _family_orientation(app):
    dipdir, dip = stereonet.f_vnorm2clar_v02(app.normals.mean(axis=0))
    return float(dipdir[0]), float(dip[0])


@pytest.mark.parametrize("space", ("original", "rotated"))
def test_edited_pole_reads_the_density_of_its_grid(space):
    app = _app(space)
    app.selected_projection = "Equal-area"  # changed after the calculation
    assert app._pole_from_table(*_family_orientation(app), 1)["density"] > 50.0


def test_new_rotation_discards_and_recomputes_the_rotated_density():
    app = _app("rotated")
    app.optimised_colour_rotation = colour_opt.rotation_matrix([-60.0, -40.0, 80.0])
    app._invalidate_rotated_density()
    assert "rotated" not in app.cached_density_grids
    assert app.cached_pole_space == "original"
    app._ensure_rotated_density(None)
    app.cached_pole_space = "rotated"
    app.cached_X, app.cached_Y, app.cached_Z = app.cached_density_grids["rotated"]
    assert app._pole_from_table(*_family_orientation(app), 1)["density"] > 50.0


def test_derived_clouds_keep_the_global_shift():
    class Cloud:
        shift, scale = (0.0, 0.0, 0.0), 1.0

        def getGlobalShift(self):
            return self.shift

        def getGlobalScale(self):
            return self.scale

        def setGlobalShift(self, x, y, z):
            self.shift = (x, y, z)

        def setGlobalScale(self, scale):
            self.scale = scale

    source, target = Cloud(), Cloud()
    source.shift, source.scale = (-720000.0, -4250000.0, 0.0), 0.001
    _StateMixin._copy_global_shift(source, target)
    assert (target.shift, target.scale) == (source.shift, source.scale)
