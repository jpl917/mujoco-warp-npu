"""Four-link visual proxy, in MuJoCo metres. Collision geometry is owned by MJCF."""

from __future__ import annotations

import math

import numpy as np


def workcell_mesh():
    vertices = []
    normals = []
    colors = []
    links = []
    triangles = []

    def vertex(p, n, material, body):
        vertices.append(p)
        normals.append(n)
        colors.append(material)
        links.append(body)

    def box(body, centre, half, material):
        for k in range(3):
            a, b = (k + 1) % 3, (k + 2) % 3
            for side in (-1, 1):
                base = len(vertices)
                for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                    offset = np.zeros(3)
                    offset[k], offset[a], offset[b] = side, i, j * side
                    normal = np.zeros(3)
                    normal[k] = side
                    vertex(np.asarray(centre) + offset * half, normal, material, body)
                triangles.extend([(base, base + 1, base + 2), (base, base + 2, base + 3)])

    steel = (0.48, 0.53, 0.59, 0.25)
    graphite = (0.047, 0.063, 0.078, 0.37)
    rubber = (0.013, 0.018, 0.021, 0.74)
    blue = (0.018, 0.145, 0.294, 0.28)
    box(0, (0, 0, 0.105), (0.115, 0.016, 0.015), graphite)
    box(0, (0, 0, 0.135), (0.046, 0.029, 0.019), steel)
    box(0, (0, 0, 0.155), (0.039, 0.026, 0.006), blue)
    box(0, (0, 0, 0.264), (0.022, 0.022, 0.104), graphite)
    box(0, (0, -0.0221, 0.266), (0.009, 0.0006, 0.102), steel)
    box(0, (0, -0.0295, 0.134), (0.027, 0.001, 0.011), graphite)
    box(0, (0, -0.031, 0.134), (0.011, 0.0006, 0.002), (0.10, 0.88, 0.52, -1.0))
    box(0, (0, -0.0165, 0.107), (0.109, 0.0008, 0.004), steel)
    for i, sign in [(1, 1), (2, -1)]:
        box(i, (0, 0, 0.073), (0.011, 0.017, 0.029), steel)
        box(i, (0, 0, 0), (0.010, 0.042, 0.052), graphite)
        box(i, (sign * 0.010, 0, 0), (0.002, 0.041, 0.050), rubber)
        box(i, (-sign * 0.010, 0, 0.001), (0.002, 0.037, 0.043), steel)
        box(i, (0, 0, 0.044), (0.0125, 0.0425, 0.005), blue)
        for h in (-0.032, 0.028):
            box(i, (0, -0.0425, h), (0.004, 0.0006, 0.004), steel)
            box(i, (0, -0.0432, h), (0.002, 0.0003, 0.002), rubber)
    # The sphere is a four-centimetre-radius physical object. Rotate it with its free joint.
    base = len(vertices)
    slices, rings = 20, 12
    for row in range(rings + 1):
        phi = math.pi * row / rings
        for col in range(slices):
            theta = 2 * math.pi * col / slices
            n = np.array(
                [math.sin(phi) * math.cos(theta), math.sin(phi) * math.sin(theta), math.cos(phi)]
            )
            vertex(0.04 * n, n, (0.94, 0.102, 0.009, 0.41), 3)
            if row:
                i = base + (row - 1) * slices + col
                j = base + (row - 1) * slices + (col + 1) % slices
                if row != 1:
                    triangles.append((i, i + slices, j))
                if row != rings:
                    triangles.append((j, i + slices, j + slices))
    if len(vertices) > 1024 or len(triangles) > 1024:
        raise ValueError("workcell exceeds the native G-buffer fast path")
    return tuple(
        np.ascontiguousarray(a, dtype=dt)
        for a, dt in zip(
            (vertices, normals, colors, links, triangles),
            (np.float32, np.float32, np.float32, np.int32, np.int32),
            strict=True,
        )
    )
