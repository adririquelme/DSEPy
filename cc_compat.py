# -*- coding: utf-8 -*-

import numpy as np


def same_cloud(first, second):
    """Return whether two CloudCompare wrappers refer to the same entity."""
    if first is None or second is None:
        return first is second
    return first.getUniqueID() == second.getUniqueID()


def set_point_cloud_colors(cloud, rgb, rgb_type=None, pycc_path="(unknown location)"):
    """Assign per-point RGB values across CloudCompare Python API versions."""
    rgb = np.asarray(rgb, dtype=np.uint8)
    if rgb.ndim != 2 or rgb.shape[1] != 3:
        raise ValueError("Point colors must be an N x 3 RGB array.")
    if rgb.shape[0] != cloud.size():
        raise ValueError("The number of colors must match the number of points.")

    def write_color_buffer(color_buffer):
        if color_buffer is None:
            raise RuntimeError("CloudCompare did not create the RGB color table.")
        color_buffer = np.asarray(color_buffer)
        if (
            color_buffer.ndim != 2
            or color_buffer.shape[0] != rgb.shape[0]
            or color_buffer.shape[1] < 3
        ):
            raise RuntimeError("CloudCompare returned an incompatible RGB color table.")
        if not color_buffer.flags.writeable:
            raise RuntimeError("CloudCompare returned a read-only RGB color table.")
        color_buffer[:, :3] = rgb
        if color_buffer.shape[1] >= 4:
            color_buffer[:, 3] = 255

    set_colors = getattr(cloud, "setColors", None)
    if callable(set_colors):
        set_colors(np.ascontiguousarray(rgb))
        return

    resize_colors = getattr(cloud, "resizeTheRGBTable", None)
    get_colors = getattr(cloud, "colors", None)
    if callable(resize_colors) and callable(get_colors):
        resize_colors()
        write_color_buffer(get_colors())
        return

    colorize = getattr(cloud, "colorize", None)
    if callable(colorize) and callable(get_colors):
        colorize(1.0, 1.0, 1.0, 1.0)
        write_color_buffer(get_colors())
        colorize(1.0, 1.0, 1.0, 1.0)
        return

    set_point_color = getattr(cloud, "setPointColor", None)
    if callable(resize_colors) and callable(set_point_color) and rgb_type is not None:
        resize_colors()
        for index, (red, green, blue) in enumerate(rgb):
            set_point_color(
                index, rgb_type(int(red), int(green), int(blue))
            )
        return

    set_color = getattr(cloud, "setColor", None)
    if (
        callable(set_color)
        and rgb_type is not None
        and len(rgb) > 0
        and np.all(rgb == rgb[0])
    ):
        set_color(rgb_type(*(int(channel) for channel in rgb[0])))
        return

    available_color_methods = sorted(
        name for name in dir(cloud)
        if "color" in name.lower() or "rgb" in name.lower()
    )
    raise RuntimeError(
        "This CloudCompare Python Runtime does not expose a supported "
        "per-point color API. Available color-related methods: {}. "
        "pycc module: {}. Upgrade the CloudCompare Python Runtime to "
        "enable different colors for individual points."
        .format(
            ", ".join(available_color_methods) or "(none)",
            pycc_path
        )
    )
