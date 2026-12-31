import pytest

from gui_state import _StateMixin


class App(_StateMixin):
    def __init__(self, results, fixed):
        self.cluster_planes_results = results
        self.cluster_orientation_fixed = fixed


RESULTS = {1: {1: {"D": 0.0}}}


@pytest.mark.parametrize("results, fixed, has_js, has_cl, expected", (
    (RESULTS, True, True, True, True),
    (RESULTS, False, True, True, False),
    (None, True, True, True, False),
    (RESULTS, True, False, True, False),
    (RESULTS, True, True, False, False),
))
def test_spacing_and_persistence_require_fixed_orientation(
        results, fixed, has_js, has_cl, expected):
    assert App(results, fixed)._parallel_plane_tools_ready(
        has_js, has_cl) is expected
