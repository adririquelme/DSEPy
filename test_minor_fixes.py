"""Regression tests for cancellation, zero normals and other small fixes."""
from pathlib import Path

import numpy as np
import pytest

import report_generator
import spectral_clustering
import stereonet
from i18n import I18nManager, READY_LANGUAGES


class ScalarField:
    def __init__(self, values):
        self.values = np.asarray(values, dtype=np.float32)

    def asArray(self):
        return self.values


class Cloud:
    def __init__(self, normals, ds=None):
        self._normals = np.asarray(normals, dtype=float)
        self.ds = ds

    def size(self):
        return len(self._normals)

    def hasNormals(self):
        return True

    def normals(self):
        return self._normals

    def getScalarFieldIndexByName(self, _name):
        return -1 if self.ds is None else 0

    def getScalarField(self, _index):
        return ScalarField(self.ds)


POLES = [{"dipdir": 0.0, "dip": 0.0, "normal": [0.0, 0.0, 1.0]},
         {"dipdir": 90.0, "dip": 90.0, "normal": [1.0, 0.0, 0.0]}]


@pytest.mark.parametrize("stop_at", (10, 30, 70))
def test_cancelled_classification_does_not_write(monkeypatch, stop_at):
    written = []
    monkeypatch.setattr(stereonet, "write_scalar_field_cpp",
                        lambda *args: written.append(args))
    stats, message = stereonet.classify_point_cloud_js(
        Cloud([[0, 0, 1], [1, 0, 0]]), POLES,
        progress_callback=lambda percent, _text: percent < stop_at)
    assert stats is None
    assert message == stereonet._tr("cancel.user")
    assert written == []


def test_zero_normals_are_ignored():
    normals = [[0, 0, 1], [0, 0, 0], [np.nan, 0, 1], [1, 0, 0]]
    x, _ = stereonet.project_poles(Cloud(normals))
    assert len(x) == 2
    assert stereonet.valid_normal_mask(normals).tolist() == [True, False, False, True]
    x, _, ds = stereonet.project_poles_by_family(Cloud(normals, [1, 5, 6, 2]))
    assert len(x) == 2
    assert ds.tolist() == [1, 2]


@pytest.mark.parametrize("sets, expected", ((2, 0), (3, 1)))
def test_block_size_needs_three_sets(sets, expected):
    data = {
        "poles": [{"idx": i} for i in range(1, sets + 1)],
        "spacing": {"results": [
            {"family_id": i, "min": 0.1, "mean": 0.5, "std": 0.2}
            for i in range(1, sets + 1)]}}
    assert len(report_generator._block_groups(data)[2]) == expected


@pytest.mark.parametrize("language", READY_LANGUAGES)
def test_spectral_messages_are_translated(language):
    catalogs = I18nManager(str(Path(__file__).parent)).catalogs
    for key, text in spectral_clustering._MESSAGES.items():
        assert catalogs["en"][key] == text
        assert key in catalogs[language]
