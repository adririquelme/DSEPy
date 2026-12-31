# -*- coding: utf-8 -*-
"""Normal estimation with a Randomized Hough Transform.

NumPy adaptation of ``Normals.h`` by Alexandre Boulch and Renaud Marlet, as
distributed with the qHoughNormals plugin of CloudCompare. If you use these
normals, please cite:

    Boulch, A., & Marlet, R. (2012). Fast and robust normal estimation for
    point clouds with sharp features. Computer Graphics Forum, 31(5),
    1765-1774. https://doi.org/10.1111/j.1467-8659.2012.03181.x

    Boulch, A., & Marlet, R. (2016). Deep learning for robust normal
    estimation in unstructured point clouds. Computer Graphics Forum, 35(5),
    281-290. https://doi.org/10.1111/cgf.12983

The original code has the following license (MIT):

    Copyright (c) 2016 Alexandre Boulch and Renaud Marlet

    Permission is hereby granted, free of charge, to any person obtaining a
    copy of this software and associated documentation files (the "Software"),
    to deal in the Software without restriction, including without limitation
    the rights to use, copy, modify, merge, publish, distribute, sublicense,
    and/or sell copies of the Software, and to permit persons to whom the
    Software is furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in
    all copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
    THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
    FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
    DEALINGS IN THE SOFTWARE.

Differences from the original: points are processed in blocks, the statistical
stopping rule is evaluated after groups of triplets instead of after each one,
a fixed seed makes the result reproducible, and the density-sensitive sampling
is not included.
"""

import os
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

import numpy as np
from scipy.spatial import cKDTree

# Defaults of the CloudCompare plugin.
DEFAULT_K = 100
DEFAULT_T = 1000
DEFAULT_N_PHI = 15
DEFAULT_N_ROT = 5
DEFAULT_TOLERANCE_DEG = 90.0


class HoughCancelled(Exception):
    """Raised when the progress callback returns False."""


def _random_rotations(rng, count):
    """Return random rotation matrices with uniform Euler angles."""
    theta, phi, psi = rng.uniform(0.0, 2.0 * np.pi, (3, count))
    zero, one = np.zeros(count), np.ones(count)

    def matrix(*rows):
        return np.array(rows).transpose(2, 0, 1)

    about_x = matrix([one, zero, zero],
                     [zero, np.cos(theta), -np.sin(theta)],
                     [zero, np.sin(theta), np.cos(theta)])
    about_y = matrix([np.cos(phi), zero, np.sin(phi)],
                     [zero, one, zero],
                     [-np.sin(phi), zero, np.cos(phi)])
    about_z = matrix([np.cos(psi), -np.sin(psi), zero],
                     [np.sin(psi), np.cos(psi), zero],
                     [zero, zero, one])
    return (about_x @ about_y @ about_z).astype(np.float32)


def _random_triplets(rng, neighbours, count):
    """Return ``count`` triplets of different neighbour positions."""
    first = rng.integers(0, neighbours, count)
    second = (first + rng.integers(1, neighbours, count)) % neighbours
    third = rng.integers(0, neighbours - 2, count)
    low, high = np.minimum(first, second), np.maximum(first, second)
    third += third >= low
    third += third >= high
    return np.column_stack((first, second, third))


def _plane_normals(points, triplets):
    """Return the unit normal of each triplet, pointing to the origin."""
    p0 = points[:, triplets[:, 0]]
    u = points[:, triplets[:, 1]] - p0
    v = points[:, triplets[:, 2]] - p0
    normal = np.empty_like(p0)
    normal[..., 0] = u[..., 1] * v[..., 2] - u[..., 2] * v[..., 1]
    normal[..., 1] = u[..., 2] * v[..., 0] - u[..., 0] * v[..., 2]
    normal[..., 2] = u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]
    length = np.sqrt(np.einsum("ijk,ijk->ij", normal, normal))
    valid = length > 0.0
    length[~valid] = 1.0
    length[np.einsum("ijk,ijk->ij", normal, p0) > 0.0] *= -1.0
    return normal / length[..., None], valid


def _vote(normals, valid, n_phi):
    """Vote in the spherical accumulator; return the best bin of each point."""
    points, planes = normals.shape[:2]
    width = 2 * n_phi
    step = np.pi / n_phi
    phi = np.arccos(np.clip(normals[..., 2], -1.0, 1.0))
    row = np.minimum((phi / step + 0.5).astype(np.int32), n_phi)
    theta = np.arctan2(normals[..., 1], normals[..., 0])
    theta[theta < 0.0] += 2.0 * np.pi
    sines = np.sin(np.arange(n_phi + 1) * step).astype(np.float32)
    column = (theta * n_phi * sines[row] / np.pi + 0.5).astype(np.int32) % width
    column[(row == 0) | (row == n_phi)] = 0

    bins = column + row * width
    size = width * (n_phi + 1)
    flat = (bins + (np.arange(points) * size)[:, None])[valid]
    votes = np.bincount(flat, minlength=points * size).reshape(points, size)
    best = np.argmax(votes, axis=1)
    index = np.arange(points)
    first = votes[index, best] / planes

    # Second maximum, as in the original code: another row and another column.
    grid = votes.reshape(points, n_phi + 1, width).copy()
    grid[index, best // width] = 0
    grid[index, :, best % width] = 0
    second = grid.reshape(points, size).max(axis=1) / planes

    weights = ((bins == best[:, None]) & valid).astype(np.float32)
    total = np.einsum("ij,ijk->ik", weights, normals)
    return total, first, second


def _select_normal(normals, confidence, tolerance):
    """Group the normals of all the rotations and return the best group."""
    normals = normals.copy()
    normals[np.einsum("ijk,ik->ij", normals, normals[:, 0]) < 0.0] *= -1.0
    points, rotations = confidence.shape
    index = np.arange(points)
    free = np.ones((points, rotations), dtype=bool)
    best_score = np.full(points, -1.0)
    result = normals[:, 0].copy()
    for _ in range(rotations):
        if not free.any():
            break
        leader = np.argmax(np.where(free, confidence, -1.0), axis=1)
        cosine = np.einsum("ijk,ik->ij", normals, normals[index, leader])
        group = free & (cosine > np.cos(tolerance))
        group[index, leader] = free[index, leader]
        weight = np.where(group, confidence, 0.0)
        score = weight.sum(axis=1)
        better = score > best_score
        best_score[better] = score[better]
        result[better] = np.einsum("ij,ijk->ik", weight, normals)[better]
        free &= ~group
    length = np.linalg.norm(result, axis=1)
    length[length == 0.0] = 1.0
    return result / length[:, None]


def _stages(planes):
    """Group sizes after which the stopping rule is evaluated."""
    stages = []
    size = 64
    while size < planes:
        stages.append(size)
        size *= 3
    return stages + [planes]


def _estimate_block(points, triplets, rotations, first_index, planes, n_phi,
                    tolerance):
    count, turns = len(points), len(triplets) // planes
    normals = np.zeros((count, turns, 3), dtype=np.float32)
    confidence = np.zeros((count, turns), dtype=np.float32)
    for turn in range(turns):
        chosen = triplets[turn * planes:(turn + 1) * planes]
        matrices = rotations[(first_index + np.arange(count) + turn) % len(rotations)]
        active = np.arange(count)
        for size in _stages(planes):
            normal, valid = _plane_normals(points[active], chosen[:size])
            rotated = normal @ matrices[active].transpose(0, 2, 1)
            total, first, second = _vote(rotated, valid, n_phi)
            done = first - 2.0 / np.sqrt(size) > second
            if size == planes:
                done[:] = True
            rows = active[done]
            back = np.einsum("ij,ijk->ik", total[done], matrices[rows])
            length = np.linalg.norm(back, axis=1)
            length[length == 0.0] = 1.0
            normals[rows, turn] = back / length[:, None]
            confidence[rows, turn] = first[done]
            active = active[~done]
            if not len(active):
                break
    return _select_normal(normals, confidence, tolerance)


def estimate_normals(points, neighbours=DEFAULT_K, planes=DEFAULT_T,
                     n_phi=DEFAULT_N_PHI, rotations=DEFAULT_N_ROT,
                     tolerance_deg=DEFAULT_TOLERANCE_DEG, seed=0,
                     progress=None, workers=None, block=500):
    """Estimate the normal of every point.

    Args:
        points: Coordinates of shape (N, 3). Large coordinates must be shifted
            first, because single precision is used.
        neighbours: Size of the neighbourhood (K), including the point.
        planes: Maximum number of planes per rotation (T).
        n_phi: Steps of the accumulator.
        rotations: Number of random rotations of the accumulator.
        tolerance_deg: Angle used to group the normals of the rotations.
        seed: Seed of the random sampling.
        progress: Optional callback(percent); return False to cancel.
        workers: Number of threads, by default one per processor.
        block: Points per block.

    Returns:
        Unit normals of shape (N, 3), pointing towards the origin.
    """
    points = np.asarray(points, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("points must have shape (N, 3)")
    if not np.isfinite(points).all():
        raise ValueError("points must be finite")
    count = len(points)
    neighbours = min(int(neighbours), count)
    if neighbours < 3 or planes < 1 or n_phi < 2 or rotations < 1:
        raise ValueError("invalid Hough parameters")

    rng = np.random.default_rng(seed)
    matrices = _random_rotations(rng, rotations * 200)
    triplets = _random_triplets(rng, neighbours, rotations * planes)
    tolerance = np.radians(tolerance_deg)
    tree = cKDTree(points)
    # Neighbouring points in the same block improve the memory access.
    order = tree.indices
    result = np.empty((count, 3), dtype=np.float32)

    def run(start):
        rows = order[start:start + block]
        _, near = tree.query(points[rows], k=neighbours, workers=1)
        result[rows] = _estimate_block(
            points[near], triplets, matrices, start, planes, n_phi, tolerance)
        return len(rows)

    workers = workers or max(1, os.cpu_count() or 1)
    starts = iter(range(0, count, block))
    finished = 0
    with ThreadPoolExecutor(workers) as pool:
        pending = set()
        try:
            while True:
                for start in starts:
                    pending.add(pool.submit(run, start))
                    if len(pending) >= 2 * workers:
                        break
                if not pending:
                    return result
                done, pending = wait(pending, return_when=FIRST_COMPLETED)
                finished += sum(future.result() for future in done)
                if progress and progress(100.0 * finished / count) is False:
                    raise HoughCancelled()
        except BaseException:
            for future in pending:
                future.cancel()
            raise
