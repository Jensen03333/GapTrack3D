"""Constant-velocity filter for KITTI bottom-centred camera boxes, dt=1 frame."""

from __future__ import annotations

import math

import numpy as np

from .geometry import wrap
from .types import Box

# State order: x, y, z, yaw, length, width, height, vx, vy, vz.
F = np.eye(10)
F[:3, 7:] = np.eye(3)
H = np.eye(7, 10)
I = np.eye(10)
G = np.zeros((10, 3))
G[:3] = 0.5 * np.eye(3)
G[7:] = np.eye(3)
Q = G @ np.diag(np.square([0.12, 0.04, 0.18])) @ G.T
Q[3:7, 3:7] = np.diag(np.square([0.04, 0.03, 0.02, 0.02]))
R = np.diag(np.square([0.18, 0.14, 0.25, 0.12, 0.35, 0.16, 0.13]))
P0 = np.diag(np.square([0.30, 0.18, 0.40, 0.20, 0.40, 0.20, 0.20, 1.5, 0.25, 2.0]))
XZ = np.ix_([0, 2], [0, 2])
R_XZ = R[XZ]


def measurement(box: Box) -> np.ndarray:
    values = (box.x, box.y, box.z, box.yaw, box.l, box.w, box.h)
    if not all(map(math.isfinite, values)) or min(values[4:]) <= 0:
        raise ValueError("A 3D box needs finite values and positive dimensions")
    return np.array(values, dtype=float)


class ConstantVelocity:
    """One independently owned Gaussian per track; predictions can span empty frames."""

    __slots__ = ("x", "P")

    def __init__(self, box: Box):
        self.x = np.zeros(10)
        self.x[:7] = measurement(box)
        self.x[3] = wrap(self.x[3])
        self.P = P0.copy()

    def clone(self) -> ConstantVelocity:
        kf = object.__new__(ConstantVelocity)
        kf.x, kf.P = self.x.copy(), self.P.copy()
        return kf

    def box(self) -> Box:
        return Box(*self.x[:7].tolist())

    def predict(self) -> Box:
        self.x = F @ self.x
        p = F @ self.P @ F.T + Q
        self.P = 0.5 * (p + p.T)
        return self.box()

    def update(self, box: Box) -> Box:
        # This measurement sees only the first seven state elements. An oriented
        # rectangle has the same support when its heading is shifted by pi.
        residual = measurement(box) - self.x[:7]
        residual[3] = (residual[3] + math.pi / 2) % math.pi - math.pi / 2
        innovation_cov = self.P[:7, :7] + R
        gain = np.linalg.solve(innovation_cov, self.P[:7, :]).T
        self.x += gain @ residual
        self.x[3] = wrap(self.x[3])
        # Joseph form retains a symmetric positive semidefinite covariance.
        a = I - gain @ H
        p = a @ self.P @ a.T + gain @ R @ gain.T
        self.P = 0.5 * (p + p.T)
        return self.box()

    def mahalanobis2(self, box: Box) -> float:
        """Squared x-z innovation distance, including measurement noise."""
        v = np.array([box.x - self.x[0], box.z - self.x[2]])
        s = self.P[XZ] + R_XZ
        return float(v @ np.linalg.solve(s, v))
