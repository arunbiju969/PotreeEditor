"""Step 1 of the new trunk-reconstruction method: flatten + find the dense part.

Given the trunk (wood) points of one tree:
  1. Estimate the trunk's long axis by PCA (same as before), then project every
     point onto the plane perpendicular to that axis -> a 2-D cloud of (u, v).
  2. Find the DENSEEST region in that 2-D cloud (where the trunk body itself is),
     using a binned density-grid + peak, without assuming the trunk is one circle.

This is deliberately separate from the Kasa circle fit: it answers "where is the
dense trunk mass in cross-section" so later steps of the new method can work from
the actual occupied region rather than a forced cylinder.
"""
from __future__ import annotations
import numpy as np


def _unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else v


def flatten_to_plane(points: np.ndarray, min_points: int = 20):
    """Project trunk points perpendicular to their PCA long axis.

    Returns None (degenerate) or a dict:
      axis   (3,)  unit long-axis vector
      e1,e2  (3,)  orthonormal plane basis
      u,v    (N,)  in-plane coordinates of each point
      along  (N,)  distance along the axis
      centroid (3,)
    """
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) < min_points:
        return None
    centroid = pts.mean(axis=0)
    centered = pts - centroid
    try:
        _, s, Vt = np.linalg.svd(centered, full_matrices=False)
    except np.linalg.LinAlgError:
        return None
    if s[0] <= 1e-9:
        return None
    axis = Vt[0]
    ref = np.array([1.0, 0.0, 0.0]) if abs(axis[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = _unit(np.cross(axis, ref))
    e2 = _unit(np.cross(axis, e1))
    return {
        "axis": axis,
        "e1": e1,
        "e2": e2,
        "centroid": centroid,
        "u": centered @ e1,
        "v": centered @ e2,
        "along": centered @ axis,
    }


def find_dense_part(flat: dict, grid_size: float = 0.05, sigma: float = 0.15,
                    percentile: float = 60.0):
    """Build a high-resolution density heatmap and locate the dense trunk mass.

    The heatmap is a fine 2-D density grid over (u, v): a large number of bins
    (small `grid_size`) with a Gaussian kernel so density resolves as a smooth
    field rather than point scatter. The dense part is the bulk cluster found by
    robust MAD outlier rejection, overlaid on that grid.

    Returns dict with grid (nv,nu), grid_origin, grid_size, densemax, mask, ...
    """
    u, v = flat["u"], flat["v"]
    if len(u) < 3:
        return None
    lo_u, hi_u = u.min(), u.max()
    lo_v, hi_v = v.min(), v.max()
    pad = 4 * grid_size
    u0 = lo_u - pad
    v0 = lo_v - pad
    nu = int(np.ceil((hi_u - lo_u + 2 * pad) / grid_size)) + 1
    nv = int(np.ceil((hi_v - lo_v + 2 * pad) / grid_size)) + 1
    nu = max(8, nu); nv = max(8, nv)

    # Histogram (grid density), clipped to bounds
    ui = np.clip(np.floor((u - u0) / grid_size).astype(np.int64), 0, nu - 1)
    vi = np.clip(np.floor((v - v0) / grid_size).astype(np.int64), 0, nv - 1)
    grid = np.zeros((nv, nu), dtype=np.float64)
    np.add.at(grid, (vi, ui), 1.0)

    # Gaussian smoothing (separable) — kernel width tied to sigma for a smooth
    # heatmap with good resolution.
    k = max(1, int(np.ceil(3.0 * sigma / grid_size)))
    xs = np.arange(-k, k + 1, dtype=np.float64)
    ker = np.exp(-0.5 * (xs / max(1e-9, sigma / grid_size)) ** 2)
    ker /= ker.sum()
    grid = np.apply_along_axis(lambda r: np.convolve(r, ker, mode="same"), 1, grid)
    grid = np.apply_along_axis(lambda c: np.convolve(c, ker, mode="same"), 0, grid)

    # Peak density for colour normalisation.
    densemax = float(grid.max()) if grid.size else 0.0
    if densemax <= 0:
        return None
    py, px = np.unravel_index(np.argmax(grid), grid.shape)

    # "Dense part" = the bulk cluster vs. sparse outliers, located by robust
    # MAD-based outlier rejection rather than a histogram peak. A clean circular
    # trunk is ~uniform around the ring, so a peak-relative density threshold
    # mislabels the ring edges as sparse; spatial distance to the robust center
    # is the correct notion of "belongs to the trunk body".
    orig_u, orig_v = flat["u"], flat["v"]
    u, v = orig_u.copy(), orig_v.copy()
    for _ in range(2):                       # 2-pass: center converges onto body
        cu, cv = float(np.median(u)), float(np.median(v))
        dist = np.sqrt((u - cu) ** 2 + (v - cv) ** 2)
        med = float(np.median(dist))
        mad = float(np.median(np.abs(dist - med)))
        keep = dist <= (med + 3.0 * 1.4826 * mad)   # 3-sigma MAD cutoff
        if not keep.any():
            break
        u, v = u[keep], v[keep]
    cu, cv = float(np.median(u)), float(np.median(v))
    dist = np.sqrt((orig_u - cu) ** 2 + (orig_v - cv) ** 2)
    med = float(np.median(dist))
    mad = float(np.median(np.abs(dist - med)))
    mask = dist <= (med + 3.0 * 1.4826 * mad)

    return {
        "mask": mask,
        "grid": grid,
        "peak_bin": (int(px), int(py)),
        "grid_origin": (float(u0), float(v0)),
        "grid_size": float(grid_size),
        "densemax": densemax,
        "u_bounds": (float(lo_u), float(hi_u)),
        "v_bounds": (float(lo_v), float(hi_v)),
        "n_total": int(len(orig_u)),
        "n_dense": int(mask.sum()),
    }


def dense_centroid(flat, dense):
    """Center of the dense region in the plane (u, v) and in world coordinates."""
    u = flat["u"][dense["mask"]]
    v = flat["v"][dense["mask"]]
    uc, vc = float(u.mean()), float(v.mean())
    world = flat["centroid"] + uc * flat["e1"] + vc * flat["e2"]
    return {"uc": uc, "vc": vc, "world": world}


def fit_slab_circle(u, v, min_points=6):
    """Fit a circle to a slab's dense cross-section points (Kasa algebraic).

    u, v: (N,) in-plane coordinates of the slab's dense points.
    Returns dict(uc, vc, radius, rmse) or None if degenerate.
    """
    u = np.asarray(u, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    if len(u) < min_points or len(v) < min_points:
        return None
    A = np.column_stack([2.0 * u, 2.0 * v, np.ones_like(u)])
    b = u * u + v * v
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    uc, vc, c = sol
    r2 = c + uc * uc + vc * vc
    if r2 <= 0:
        return None
    radius = float(np.sqrt(r2))
    radial = np.sqrt((u - uc) ** 2 + (v - vc) ** 2)
    rmse = float(np.sqrt(np.mean((radial - radius) ** 2)))
    return {"uc": float(uc), "vc": float(vc), "radius": radius, "rmse": rmse}


def circle_world_center(flat, circle):
    """Convert a slab circle's in-plane (uc, vc) center to world XYZ, at the
    slab's mid-height."""
    if circle is None:
        return None
    world_xy = flat["centroid"] + circle["uc"] * flat["e1"] + circle["vc"] * flat["e2"]
    return world_xy


def detect_branches(bands, lateral_thresh=0.2, radius_ratio=1.6):
    """Flag slabs affected by side branches.

    A clean bole's slab centers lie on a straight axis and its radius tapers
    smoothly. A side branch pulls a slab's centroid sideways and inflates its
    radius. We fit a line to the LOWER (clean) slab centers to get the bole axis
    (robust to lean), then flag a slab when its center deviates laterally beyond
    `lateral_thresh` (m) OR its radius exceeds `radius_ratio` x the bole radius.
    Adds 'lateral', 'radius_ratio', 'branch' to each band.
    """
    cb = [b for b in bands if b.get("circle_world")]
    if len(cb) < 3:
        for b in bands:
            b["lateral"] = 0.0; b["radius_ratio"] = 1.0; b["branch"] = False
        return bands
    # lower 40% of slabs = assumed clean bole
    k = max(3, int(len(cb) * 0.4))
    low = cb[:k]
    z = np.array([b["z_mid"] for b in low])
    cx = np.array([b["circle_world"]["center"][0] for b in low])
    cy = np.array([b["circle_world"]["center"][1] for b in low])
    # linear fit center(z)
    A = np.column_stack([z, np.ones_like(z)])
    solx = np.linalg.lstsq(A, cx, rcond=None)[0]
    soly = np.linalg.lstsq(A, cy, rcond=None)[0]
    base_r = float(np.median([b["circle_world"]["radius"] for b in low])) or 1e-6
    for b in bands:
        cw = b.get("circle_world")
        if not cw:
            b["lateral"] = 0.0; b["radius_ratio"] = 1.0; b["branch"] = False
            continue
        zz = b["z_mid"]
        px = solx[0] * zz + solx[1]
        py = soly[0] * zz + soly[1]
        lat = float(np.hypot(cw["center"][0] - px, cw["center"][1] - py))
        ratio = float(cw["radius"] / base_r)
        b["lateral"] = lat
        b["radius_ratio"] = ratio
        # A side branch adds width: flag on a radius spike, or on lateral drift
        # that ALSO widens the slab (ratio>1). A thin leaning tip drifts laterally
        # but shrinks, so it is not a branch.
        b["branch"] = bool(ratio > radius_ratio or (lat > lateral_thresh and ratio > 1.0))
        # Horizontal direction the branch leads (bole axis -> slab centroid).
        if lat > 1e-6:
            b["branch_dir"] = [float((cw["center"][0] - px) / lat),
                               float((cw["center"][1] - py) / lat), 0.0]
        else:
            b["branch_dir"] = [0.0, 0.0, 0.0]
    return bands


def slice_by_bands(points: np.ndarray, band=1.0, ground=0.0, grid_size=0.05,
                   axis=None, min_intensity=15000):
    """Build per-slab (non-overlapping) top-down density heatmaps.

    Each slab is [ground + k*band, ground + (k+1)*band] — ONLY the points inside
    that height interval, not cumulative. Returns a list of dicts, one per slab,
    from the ground up to the max Z. Each dict carries the down-trunk
    cross-section flatten + density grid for the points within that slab.

    Points whose intensity (4th column, if present) is below `min_intensity`
    are dropped before slicing/fitting (weak returns = noise/leaves).
    """
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or len(pts) < 3:
        return []
    # A non-positive band would make the slab loop below never terminate.
    band = max(0.05, float(band))
    if min_intensity and pts.shape[1] > 3:
        pts = pts[pts[:, 3] >= min_intensity]
        if len(pts) < 3:
            return []
    z = pts[:, 2]
    top = float(z.max())
    # Anchor slabs at the lowest point (or an explicit ground when given), so
    # points slightly below 0 relative to a normalized cloud are never dropped.
    if ground is None:
        ground = float(z.min())
    flat_all = flatten_to_plane(pts[:, :3])
    if flat_all is None:
        return []
    bands = []
    lo = ground - 1e-9
    while lo < top:
        hi = lo + band
        sel = (z >= lo) & (z < hi)      # slab, not cumulative
        if hi >= top:                    # final partial slab includes the last point
            sel = (z >= lo) & (z <= top + 1e-9)
        if int(sel.sum()) >= 3:
            sub = pts[sel]
            has_int = pts.shape[1] > 3
            inten = pts[sel, 3] if has_int else None
            centered = sub[:, :3] - flat_all["centroid"]
            u = centered @ flat_all["e1"]
            v = centered @ flat_all["e2"]
            along = centered @ flat_all["axis"]
            f = {
                "axis": flat_all["axis"], "e1": flat_all["e1"],
                "e2": flat_all["e2"], "centroid": flat_all["centroid"],
                "u": u, "v": v, "along": along,
            }
            dense = find_dense_part(f, grid_size=grid_size)
            cen = dense_centroid(f, dense) if dense else None
            # Fit a circle to the slab's dense points (in-plane u,v) and give its
            # world-space center at the slab's mid-height + radius.
            circle = None
            if dense is not None and dense["n_dense"] >= 6:
                du = f["u"][dense["mask"]]
                dv = f["v"][dense["mask"]]
                circle = fit_slab_circle(du, dv)
            z_mid = 0.5 * (lo + hi)
            circle_world = None
            if circle is not None:
                # Place the ring in the SAME perpendicular plane the 2D fit uses:
                # center = centroid + uc*e1 + vc*e2 + t_mid*axis, where t_mid is the
                # slab's mean along-axis coordinate. Using world z_mid here instead
                # would shift the ring out of the fit plane (the 3D/2D mismatch).
                t_mid = float(np.mean(along))
                wc = (flat_all["centroid"] + circle["uc"] * flat_all["e1"]
                      + circle["vc"] * flat_all["e2"] + t_mid * flat_all["axis"])
                circle_world = {
                    "center": [float(wc[0]), float(wc[1]), float(wc[2])],
                    "radius": circle["radius"],
                    "rmse": circle["rmse"],
                }
            bands.append({
                "lo": lo, "hi": hi,
                "z_mid": float(z_mid),
                "n": int(sel.sum()),
                "pts": sub.tolist(),
                "uv": np.column_stack([u, v]).tolist(),
                "int": inten.tolist() if inten is not None else None,
                "grid": dense["grid"].tolist() if dense else [],
                "nu": len(dense["grid"][0]) if dense else 0,
                "nv": len(dense["grid"]) if dense else 0,
                "grid_origin": list(dense["grid_origin"]) if dense else [0, 0],
                "grid_size": dense["grid_size"] if dense else grid_size,
                "densemax": dense["densemax"] if dense else 0,
                "mask": dense["mask"].tolist() if dense else [],
                "cen": {"uc": cen["uc"], "vc": cen["vc"]} if cen else None,
                "circle": circle,
                "circle_world": circle_world,
            })
        lo = hi
    return bands

def build_circle_stack(points: np.ndarray, band: float = 1.0,
                       rmin: float = 0.0, rmax: float = 1e9,
                       min_intensity: float = 0, grid_size: float = 0.05,
                       ground=None):
    """The shared trunk pipeline: intensity filter → slab slicing → branch
    detection → radius window.

    Single source of truth for the sequence that used to exist in three
    near-identical copies (CircleStackWorker, trunk_viewer._serve_points and
    the editor's reconstruction tab) — those drifted silently, so the fix is
    structural, not cosmetic.

    Returns ``(bands, filtered_points, axis)``:
      bands            per-slab dicts (slice_by_bands + detect_branches flags,
                       radius-filtered to [rmin, rmax]; slabs without a fitted
                       circle are kept so the caller can still show them)
      filtered_points  (N,3)/(N,4) after the intensity cut (N=0 when empty)
      axis             PCA long-axis as a list, or None for degenerate input
    ``bands`` is empty when the input is degenerate or no slab survived.
    """
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or len(pts) == 0:
        return [], pts, None
    if min_intensity and pts.shape[1] > 3:
        pts = pts[pts[:, 3] >= min_intensity]
    if len(pts) == 0:
        return [], pts, None
    # slice_by_bands clamps non-positive bands itself; keep the guard here too
    # so callers that log `band` see the same value that was used.
    band = max(0.05, float(band))
    bands = slice_by_bands(pts, band=band, ground=ground,
                           grid_size=grid_size, min_intensity=0)
    if not bands:
        return [], pts, None
    bands = detect_branches(bands)
    bands = [b for b in bands
             if not b.get("circle_world")
             or (rmin <= b["circle_world"]["radius"] <= rmax)]
    flat = flatten_to_plane(pts[:, :3])
    axis = [float(x) for x in flat["axis"]] if flat else None
    return bands, pts, axis
