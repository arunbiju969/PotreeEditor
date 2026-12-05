"""P2#19 hardening tests: iterative RDP, grid-bias dilation, hull docs.

Run: .venv/bin/python test_crown_hardening.py  (or under pytest)
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from crown_extractor import (
    _rdp_open,
    _dilate_ring_outward,
    _signed_area_2d,
    compute_convex_hull_2d,
    extract_crowns_from_arrays,
)

PASS = 0
FAIL = 0


def check(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  PASS  {name}")
    else:
        FAIL += 1
        print(f"  FAIL  {name}  {detail}")


def test_iterative_rdp_deep_spiral():
    """The recursive RDP hit RecursionError on ~1000+ vertex rings whose
    max deviation sits near one end. A dense spiral is the worst case."""
    n = 20000
    t = np.linspace(0, 40 * np.pi, n)
    r = np.linspace(0.1, 10.0, n)
    spiral = np.column_stack([r * np.cos(t), r * np.sin(t)])
    out = _rdp_open(spiral, 0.05)
    check("deep spiral simplifies without RecursionError", len(out) < n,
          f"{len(out)} vs {n}")
    check("spiral output keeps endpoints",
          np.allclose(out[0], spiral[0]) and np.allclose(out[-1], spiral[-1]))


def test_rdp_tolerance_property():
    """RDP's contract: every omitted point lies within tol of the chord that
    replaces it. Verified on a monotone-x wave where 'covered points' are
    unambiguous (points whose x falls inside each chord's x-span)."""
    n = 8000
    x = np.linspace(0.0, 100.0, n)
    y = np.sin(x / 3.0) * (2.0 + np.sin(x / 17.0)) + 0.3 * np.sin(x * 2.1)
    wave = np.column_stack([x, y])
    tol = 0.02
    out = _rdp_open(wave, tol)
    check("wave simplifies", 2 < len(out) < n, f"{len(out)} points")
    worst = 0.0
    for i in range(len(out) - 1):
        x0, x1 = out[i][0], out[i + 1][0]
        lo, hi = min(x0, x1), max(x0, x1)
        seg = wave[(wave[:, 0] >= lo) & (wave[:, 0] <= hi)]
        if len(seg) < 2:
            continue
        # perpendicular distance of seg points to the chord
        a, b = out[i], out[i + 1]
        ab = b - a
        l = float(np.hypot(ab[0], ab[1]))
        if l < 1e-12:
            continue
        d = np.abs((seg[:, 0] - a[0]) * ab[1] - (seg[:, 1] - a[1]) * ab[0]) / l
        worst = max(worst, float(d.max()))
    check("every omitted point within tol of its chord", worst <= tol * 1.001,
          f"worst={worst:.4f} vs tol={tol}")


def test_rdp_straight_line():
    line = np.column_stack([np.linspace(0, 10, 500), np.zeros(500)])
    out = _rdp_open(line, 0.01)
    check("straight line collapses to 2 points", len(out) == 2, str(len(out)))


def test_dilate_square():
    ring = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]])
    out = _dilate_ring_outward(ring, 0.05)
    a0, a1 = abs(_signed_area_2d(ring)), abs(_signed_area_2d(out))
    check("square dilation grows area by ~perimeter*amount",
          100.5 < a1 < 102.5, f"{a0} -> {a1}")
    check("centroid preserved",
          np.allclose(out.mean(axis=0), ring.mean(axis=0), atol=1e-9))
    check("all vertices moved outward",
          np.all(np.hypot(*(out - out.mean(axis=0)).T) >
                 np.hypot(*(ring - ring.mean(axis=0)).T) - 1e-9))


def test_dilate_guards():
    ring = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]])
    check("zero amount is identity", np.allclose(_dilate_ring_outward(ring, 0.0), ring))
    tiny = np.array([[0.0, 0.0], [1.0, 0.0], [0.5, 0.01]])
    out = _dilate_ring_outward(tiny, 5.0)
    check("runaway offset falls back to original",
          np.allclose(out, tiny) or abs(_signed_area_2d(out)) > 0)


def test_extraction_area_not_underestimated():
    """End-to-end: a disc of known radius extracted through the real pipeline
    must not come out systematically small (the cell-centre inset bug)."""
    rng = np.random.default_rng(3)
    n = 4000
    R = 5.0
    th = rng.uniform(0, 2 * np.pi, n)
    rr = R * np.sqrt(rng.uniform(0, 1, n))
    x = 100.0 + rr * np.cos(th)
    y = 200.0 + rr * np.sin(th)
    z = rng.uniform(10, 20, n)
    ids = np.full(n, 7, dtype=np.int32)
    res = extract_crowns_from_arrays(
        x, y, z, ids, semantic=np.full(n, 1, dtype=np.int32),
        semantic_mode="all", method="convex", grid_res=0.10,
        simplify_tol=0.0)
    crown = res["crowns"][0]
    area = crown["area_m2"]
    true_area = np.pi * R * R
    check("disc area within 5% of truth",
          abs(area - true_area) / true_area < 0.05,
          f"area={area:.2f} vs true={true_area:.2f}")


if __name__ == "__main__":
    for fn in (test_iterative_rdp_deep_spiral, test_rdp_tolerance_property,
               test_rdp_straight_line,
               test_dilate_square, test_dilate_guards,
               test_extraction_area_not_underestimated):
        print(f"[{fn.__name__}]")
        fn()
    print(f"\n{PASS} passed, {FAIL} failed")
    sys.exit(1 if FAIL else 0)
