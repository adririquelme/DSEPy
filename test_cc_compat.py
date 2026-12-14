import numpy as np
import pytest

from cc_compat import same_cloud, set_point_cloud_colors
from gui_config import _ConfigurationMixin


class Rgb:
    def __init__(self, red, green, blue):
        self.values = (red, green, blue)


class Cloud:
    def __init__(self, size):
        self._size = size

    def size(self):
        return self._size


def test_same_cloud_uses_cloudcompare_unique_id():
    class IdentifiedCloud:
        def __init__(self, unique_id):
            self.unique_id = unique_id

        def getUniqueID(self):
            return self.unique_id

    assert same_cloud(IdentifiedCloud(7), IdentifiedCloud(7))
    assert not same_cloud(IdentifiedCloud(7), IdentifiedCloud(8))


def test_dbscan_defaults_are_consistent(tmp_path):
    class I18n:
        @staticmethod
        def set_language(language):
            return language

    class Configuration(_ConfigurationMixin):
        i18n = I18n()

        def _settings_path(self):
            return str(tmp_path), str(tmp_path / "missing-settings.json")

    settings = Configuration()._load_method_settings()

    assert settings["k_neighbor"] == 5
    assert settings["k_sigma"] == 2.0
    assert settings["dbscan_minpts"] == 4
    assert settings["minimum_cluster_size"] == 100
    assert settings["merge_sigma"] == 1.5


def test_uses_set_colors_when_available():
    class SetColorsCloud(Cloud):
        def setColors(self, colors):
            self.colors_written = colors

    cloud = SetColorsCloud(2)
    colors = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.uint8)

    set_point_cloud_colors(cloud, colors)

    np.testing.assert_array_equal(cloud.colors_written, colors)


def test_writes_writable_color_buffer():
    class ColorBufferCloud(Cloud):
        def __init__(self, size):
            super().__init__(size)
            self.buffer = np.zeros((size, 4), dtype=np.uint8)

        def resizeTheRGBTable(self):
            pass

        def colors(self):
            return self.buffer

    cloud = ColorBufferCloud(2)
    colors = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.uint8)

    set_point_cloud_colors(cloud, colors)

    np.testing.assert_array_equal(
        cloud.buffer,
        np.array([[1, 2, 3, 255], [4, 5, 6, 255]], dtype=np.uint8),
    )


def test_uses_set_color_for_uniform_facet_vertices():
    class UniformCloud(Cloud):
        def setColor(self, color):
            self.color = color

    cloud = UniformCloud(3)
    colors = np.tile([10, 20, 30], (3, 1))

    set_point_cloud_colors(cloud, colors, rgb_type=Rgb)

    assert cloud.color.values == (10, 20, 30)


def test_does_not_use_uniform_set_color_for_mixed_colors():
    class UniformCloud(Cloud):
        def setColor(self, color):
            self.color = color

    cloud = UniformCloud(2)

    with pytest.raises(RuntimeError, match="Upgrade the CloudCompare Python Runtime"):
        set_point_cloud_colors(
            cloud,
            np.array([[10, 20, 30], [40, 50, 60]], dtype=np.uint8),
            rgb_type=Rgb,
        )
