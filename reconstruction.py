"""Tree reconstruction primitives.

Initial approach: trunk cylinder fitting. The segmentation model labels trunk
(wood) points; here we fit a right circular cylinder to them to recover a compact
structural descriptor (radius, height, axis) that downstream reconstruction can
build on.

Method (robust, closed-form, no iterative solver needed for a first pass):
  1. PCA on the centered trunk points -> the principal axis is the trunk's long
     axis (handles leaning trunks, not just perfectly vertical ones).
  2. Project points onto the plane perpendicular to that axis.
  3. Algebraic (Kasa) circle fit in that plane -> axis offset + radius.
  4. Height = extent of the points along the axis; quality = radial RMSE.
"""
from __future__ import annotations
import numpy as np


def fit_trunk_cylinder(points: np.ndarray, min_points: int = 20) -> dict | None:
    """Fit a cylinder to trunk points.

    points: (N,3) array of trunk point coordinates.
    Returns a dict with radius, height, axis, center, rmse, n_points, verticality,
    or None if there are too few / degenerate points.
    """
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[0] < min_points or pts.shape[1] != 3:
        return None

    centroid = pts.mean(axis=0)
    centered = pts - centroid

    # PCA via SVD: rows of Vt are eigenvectors, largest singular value first.
    try:
        _, s, Vt = np.linalg.svd(centered, full_matrices=False)
    except np.linalg.LinAlgError:
        return None
    if s[0] <= 1e-9:
        return None
    axis = Vt[0]                       # trunk long axis (unit vector)
    # Build an orthonormal basis (e1, e2) for the plane perpendicular to axis.
    ref = np.array([1.0, 0.0, 0.0]) if abs(axis[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = np.cross(axis, ref); e1 /= np.linalg.norm(e1)
    e2 = np.cross(axis, e1)

    # Coordinates along the axis and in the perpendicular plane.
    along = centered @ axis            # (N,)
    u = centered @ e1                  # (N,)
    v = centered @ e2                  # (N,)

    # Kasa circle fit: u^2 + v^2 = 2*uc*u + 2*vc*v + c,  r^2 = c + uc^2 + vc^2
    A = np.column_stack([2.0 * u, 2.0 * v, np.ones_like(u)])
    b = u * u + v * v
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    uc, vc, c = sol
    r2 = c + uc * uc + vc * vc
    if r2 <= 0:
        return None
    radius = float(np.sqrt(r2))

    # Radial fit quality.
    radial = np.sqrt((u - uc) ** 2 + (v - vc) ** 2)
    rmse = float(np.sqrt(np.mean((radial - radius) ** 2)))

    height = float(along.max() - along.min())
    # A point on the cylinder axis at mid-height (world coordinates).
    mid_along = 0.5 * (along.max() + along.min())
    center = centroid + uc * e1 + vc * e2 + mid_along * axis

    # How vertical the trunk is (1 = perfectly vertical). Useful sanity signal.
    verticality = float(abs(axis[2]))

    return {
        "radius": radius,
        "height": height,
        "axis": axis.tolist(),
        "center": center.tolist(),
        "rmse": rmse,
        "n_points": int(pts.shape[0]),
        "verticality": verticality,
        "radius_cv": float(rmse / radius) if radius > 0 else None,
    }